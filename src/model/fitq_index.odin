package model

import "core:encoding/json"
import "core:mem"
import "core:strings"
import gguf "../gguf"
import quant "../quant"
import tensor "../tensor"

// Fitq_Entry_Kind selects which payload spans of a Fitq_Entry are populated.
Fitq_Entry_Kind :: enum u8 {
	Packed,
	Plain8,
	Int8row,
	Exact,
	Signs,
}

// Fitq_Entry describes one FITQ 2.0 logical tensor stored in a GGUF file.
// All payload slices borrow the mmap'd GGUF file. No CPU-specific state lives here.
Fitq_Entry :: struct {
	kind:       Fitq_Entry_Kind,
	code:       quant.Fitq_Code,
	n:          int,
	k:          int,
	unit:       f32,
	rot_in:     int,
	rot_out:    int,
	sign_in_id: int, // index into Fitq_Index.entries, or -1 if none
	// Borrowed payload spans (8-bit bytes in Plain8/Int8row are offset binary: u - 128).
	streams:    []u8,
	s_row:      []u8,
	out_signs:  []u8,
	u8_data:    []u8,
	scale:      []u8,
	data:       []u8,
	bits:       []u8,
	dtype:          tensor.DType,
	info:           ^gguf.Tensor, // primary payload tensor (streams, u8, data, or bits)
	info_s_row:     ^gguf.Tensor,
	info_out_signs: ^gguf.Tensor,
	info_scale:     ^gguf.Tensor,
}

// Fitq_Index holds parsed FITQ 2.0 manifest entries indexed by GGUF base name.
// JSON parse memory is freed before fitq_index_build returns.
Fitq_Index :: struct {
	allocator:     mem.Allocator,
	a8_block_size: int,
	entries:       []Fitq_Entry,
	by_name:       map[string]int,
}

Fitq_Index_Error :: enum {
	None,
	Not_Fitq,
	Invalid_Manifest,
	Invalid_Tensor_Map,
	Missing_Tensor_Data,
	Out_Of_Memory,
}

fitq_is_gguf :: proc(file: ^gguf.File) -> bool {
	if file == nil {
		return false
	}
	_, has_manifest := gguf.get_string(file, "fitq.manifest")
	_, has_map := gguf.get_string(file, "fitq.tensor_map")
	return has_manifest && has_map
}

fitq_code_from_string :: proc(s: string) -> (quant.Fitq_Code, bool) {
	for spec, code in quant.FITQ_SPECS {
		if spec.name == s {
			return code, true
		}
	}
	return .FQ0P5, false
}

// fitq_index_build parses `fitq.manifest` and `fitq.tensor_map` from `file`,
// resolves borrowed payload spans and shared `sign_in_id` indices, and frees
// all temporary JSON memory before returning. Records whose GGUF part tensor
// is absent from `file` (for example cold n-gram table shards) are skipped.
fitq_index_build :: proc(
	file: ^gguf.File,
	allocator := context.allocator,
	loc := #caller_location,
) -> (
	idx: Fitq_Index,
	err: Fitq_Index_Error,
) {
	if file == nil {
		return {}, .Not_Fitq
	}
	manifest_str, has_manifest := gguf.get_string(file, "fitq.manifest")
	tmap_str, has_map := gguf.get_string(file, "fitq.tensor_map")
	if !has_manifest || !has_map {
		return {}, .Not_Fitq
	}

	temp := context.temp_allocator
	manifest_val, m_err := json.parse(transmute([]u8)manifest_str, .JSON, false, temp)
	if m_err != .None {
		return {}, .Invalid_Manifest
	}
	defer json.destroy_value(manifest_val, temp)

	tmap_val, tm_err := json.parse(transmute([]u8)tmap_str, .JSON, false, temp)
	if tm_err != .None {
		return {}, .Invalid_Tensor_Map
	}
	defer json.destroy_value(tmap_val, temp)

	m_obj, m_ok := manifest_val.(json.Object)
	if !m_ok {
		return {}, .Invalid_Manifest
	}
	tm_obj, tm_ok := tmap_val.(json.Object)
	if !tm_ok {
		return {}, .Invalid_Tensor_Map
	}
	tensors_val, has_tensors := m_obj["tensors"]
	if !has_tensors {
		return {}, .Invalid_Manifest
	}
	tensors_obj, t_ok := tensors_val.(json.Object)
	if !t_ok {
		return {}, .Invalid_Manifest
	}

	a8_block_size := quant.FITQ_A8_DEFAULT_BLOCK_SIZE
	if meta_val, has_meta := m_obj["meta"]; has_meta {
		if meta_obj, ok := meta_val.(json.Object); ok {
			if bs_val, has_bs := meta_obj["a8_block_size"]; has_bs {
				if bs, bs_ok := fitq_json_int(bs_val); bs_ok && bs >= 16 && (bs & (bs - 1)) == 0 {
					a8_block_size = bs
				}
			}
		}
	}

	entries_dyn := make([dynamic]Fitq_Entry, 0, len(tensors_obj), temp)
	raw_to_id := make(map[string]int, len(tensors_obj), temp)
	sign_refs := make([dynamic]Fitq_Sign_Ref, 0, 256, temp)
	by_name := make(map[string]int, len(tensors_obj), allocator, loc)

	built_ok := false
	defer if !built_ok {
		for key in by_name {
			delete(key, allocator, loc)
		}
		delete(by_name)
	}

	for raw_name, rec_val in tensors_obj {
		rec, ok := rec_val.(json.Object)
		if !ok {
			return {}, .Invalid_Manifest
		}
		kind_str, kind_ok := fitq_json_string(rec, "kind")
		if !kind_ok {
			return {}, .Invalid_Manifest
		}
		parts_val, has_parts := rec["parts"]
		if !has_parts {
			continue
		}
		parts, p_ok := parts_val.(json.Object)
		if !p_ok {
			return {}, .Invalid_Manifest
		}

		entry := Fitq_Entry{sign_in_id = -1}
		base_name := ""
		skip := false

		switch kind_str {
		case "packed":
			entry.kind = .Packed
			code_str, c_ok := fitq_json_string(rec, "code")
			if !c_ok {
				return {}, .Invalid_Manifest
			}
			code, valid_code := fitq_code_from_string(code_str)
			if !valid_code {
				return {}, .Invalid_Manifest
			}
			entry.code = code
			n, k, s_ok := fitq_json_shape2(rec)
			if !s_ok {
				return {}, .Invalid_Manifest
			}
			entry.n = n
			entry.k = k
			unit, u_ok := fitq_json_f32(rec, "unit")
			if !u_ok {
				return {}, .Invalid_Manifest
			}
			entry.unit = unit
			entry.rot_in = fitq_json_int_or(rec, "rot_in", 1)
			entry.rot_out = fitq_json_int_or(rec, "rot_out", 1)

			streams_gguf, streams_bytes, streams_info, s_found := fitq_resolve_part_info(file, tm_obj, parts, "streams")
			if !s_found {
				skip = true
				break
			}
			_, srow_bytes, srow_info, sr_found := fitq_resolve_part_info(file, tm_obj, parts, "s_row")
			if !sr_found {
				skip = true
				break
			}
			if streams_bytes == nil || srow_bytes == nil {
				return {}, .Missing_Tensor_Data
			}
			entry.streams = streams_bytes
			entry.s_row = srow_bytes
			entry.info = streams_info
			entry.info_s_row = srow_info
			if entry.rot_out > 1 {
				_, os_bytes, os_info, os_found := fitq_resolve_part_info(file, tm_obj, parts, "out_signs")
				if !os_found {
					skip = true
					break
				}
				if os_bytes == nil {
					return {}, .Missing_Tensor_Data
				}
				entry.out_signs = os_bytes
				entry.info_out_signs = os_info
			}
			base_name = fitq_strip_suffix(streams_gguf, ".streams")

		case "plain8":
			entry.kind = .Plain8
			n, k, s_ok := fitq_json_shape2(rec)
			if !s_ok {
				return {}, .Invalid_Manifest
			}
			entry.n = n
			entry.k = k
			entry.rot_in = fitq_json_int_or(rec, "rot_in", 1)
			entry.rot_out = fitq_json_int_or(rec, "rot_out", 1)

			q_gguf, q_bytes, q_info, q_found := fitq_resolve_part_info(file, tm_obj, parts, "u8")
			if !q_found {
				skip = true
				break
			}
			_, srow_bytes, srow_info, sr_found := fitq_resolve_part_info(file, tm_obj, parts, "s_row")
			if !sr_found {
				skip = true
				break
			}
			if q_bytes == nil || srow_bytes == nil {
				return {}, .Missing_Tensor_Data
			}
			entry.u8_data = q_bytes
			entry.s_row = srow_bytes
			entry.info = q_info
			entry.info_s_row = srow_info
			if entry.rot_out > 1 {
				_, os_bytes, os_info, os_found := fitq_resolve_part_info(file, tm_obj, parts, "out_signs")
				if !os_found {
					skip = true
					break
				}
				if os_bytes == nil {
					return {}, .Missing_Tensor_Data
				}
				entry.out_signs = os_bytes
				entry.info_out_signs = os_info
			}
			base_name = fitq_strip_suffix(q_gguf, ".q")

		case "int8row":
			entry.kind = .Int8row
			n, k, s_ok := fitq_json_shape2(rec)
			if !s_ok {
				return {}, .Invalid_Manifest
			}
			entry.n = n
			entry.k = k
			q_gguf, q_bytes, q_info, q_found := fitq_resolve_part_info(file, tm_obj, parts, "u8")
			if !q_found {
				skip = true
				break
			}
			_, scale_bytes, scale_info, sc_found := fitq_resolve_part_info(file, tm_obj, parts, "scale")
			if !sc_found {
				skip = true
				break
			}
			if q_bytes == nil || scale_bytes == nil {
				return {}, .Missing_Tensor_Data
			}
			entry.u8_data = q_bytes
			entry.scale = scale_bytes
			entry.info = q_info
			entry.info_scale = scale_info
			base_name = fitq_strip_suffix(q_gguf, ".q")

		case "exact":
			entry.kind = .Exact
			data_gguf, data_bytes, data_info, d_found := fitq_resolve_part_info(file, tm_obj, parts, "data")
			if !d_found {
				skip = true
				break
			}
			if data_bytes == nil {
				return {}, .Missing_Tensor_Data
			}
			entry.data = data_bytes
			entry.info = data_info
			if dt, dt_ok := dtype_from_ggml(data_info.type); dt_ok {
				entry.dtype = dt
			}
			dims := gguf.tensor_dims(data_info)
			if len(dims) >= 1 {
				entry.k = int(dims[0])
				rows := u64(1)
				for d in dims[1:] {
					rows *= d
				}
				entry.n = int(rows)
			}
			base_name = data_gguf

		case "signs":
			entry.kind = .Signs
			bits_gguf, bits_bytes, bits_info, b_found := fitq_resolve_part_info(file, tm_obj, parts, "bits")
			if !b_found {
				skip = true
				break
			}
			if bits_bytes == nil {
				return {}, .Missing_Tensor_Data
			}
			entry.bits = bits_bytes
			entry.info = bits_info
			entry.n = fitq_json_int_or(rec, "n", len(bits_bytes) * 8)
			base_name = bits_gguf

		case:
			continue
		}

		if skip || len(base_name) == 0 {
			continue
		}

		id := len(entries_dyn)
		append(&entries_dyn, entry)
		raw_to_id[raw_name] = id
		if sign_key, has_sign := fitq_json_string(rec, "sign_in"); has_sign && len(sign_key) > 0 {
			append(&sign_refs, Fitq_Sign_Ref{entry_id = id, sign_key = sign_key})
		}
		if _, dup := by_name[base_name]; !dup {
			owned_key, clone_err := strings.clone(base_name, allocator, loc)
			if clone_err != nil {
				return {}, .Out_Of_Memory
			}
			by_name[owned_key] = id
		}
	}

	for ref in sign_refs {
		if sign_id, ok := raw_to_id[ref.sign_key]; ok {
			entries_dyn[ref.entry_id].sign_in_id = sign_id
		}
	}

	entries, alloc_err := make([]Fitq_Entry, len(entries_dyn), allocator, loc)
	if alloc_err != nil {
		return {}, .Out_Of_Memory
	}
	copy(entries, entries_dyn[:])

	built_ok = true
	return Fitq_Index{
		allocator     = allocator,
		a8_block_size = a8_block_size,
		entries       = entries,
		by_name       = by_name,
	}, .None
}

fitq_index_lookup :: proc(idx: ^Fitq_Index, name: string) -> (^Fitq_Entry, int, bool) {
	if idx == nil {
		return nil, -1, false
	}
	id, ok := idx.by_name[name]
	if !ok || id < 0 || id >= len(idx.entries) {
		return nil, -1, false
	}
	return &idx.entries[id], id, true
}

fitq_index_destroy :: proc(idx: ^Fitq_Index, loc := #caller_location) {
	if idx == nil {
		return
	}
	allocator := idx.allocator
	for key in idx.by_name {
		delete(key, allocator, loc)
	}
	delete(idx.by_name)
	delete(idx.entries, allocator, loc)
	idx^ = {}
}

@(private)
Fitq_Sign_Ref :: struct {
	entry_id: int,
	sign_key: string,
}

@(private)
fitq_resolve_part_info :: proc(
	file: ^gguf.File,
	tm: json.Object,
	parts: json.Object,
	part_name: string,
) -> (gguf_name: string, data: []u8, info: ^gguf.Tensor, found: bool) {
	raw_part, ok := fitq_json_string(parts, part_name)
	if !ok {
		return "", nil, nil, false
	}
	mapped, m_ok := fitq_json_string(tm, raw_part)
	if !m_ok {
		return "", nil, nil, false
	}
	t_info, t_found := gguf.find_tensor(file, mapped)
	if !t_found {
		return "", nil, nil, false
	}
	bytes, mapped_ok := gguf.tensor_bytes(file, t_info)
	if !mapped_ok {
		return mapped, nil, t_info, true
	}
	return mapped, bytes, t_info, true
}

@(private)
fitq_strip_suffix :: proc(s, suffix: string) -> string {
	if strings.has_suffix(s, suffix) {
		return s[:len(s) - len(suffix)]
	}
	return s
}

@(private)
fitq_json_string :: proc(obj: json.Object, key: string) -> (string, bool) {
	val, ok := obj[key]
	if !ok {
		return "", false
	}
	s, is_str := val.(json.String)
	return s, is_str
}

@(private)
fitq_json_int :: proc(val: json.Value) -> (int, bool) {
	#partial switch v in val {
	case json.Integer:
		return int(v), true
	case json.Float:
		return int(v), true
	}
	return 0, false
}

@(private)
fitq_json_int_or :: proc(obj: json.Object, key: string, fallback: int) -> int {
	val, ok := obj[key]
	if !ok {
		return fallback
	}
	n, n_ok := fitq_json_int(val)
	if !n_ok {
		return fallback
	}
	return n
}

@(private)
fitq_json_f32 :: proc(obj: json.Object, key: string) -> (f32, bool) {
	val, ok := obj[key]
	if !ok {
		return 0, false
	}
	#partial switch v in val {
	case json.Float:
		return f32(v), true
	case json.Integer:
		return f32(v), true
	}
	return 0, false
}

@(private)
fitq_json_shape2 :: proc(rec: json.Object) -> (n, k: int, ok: bool) {
	sv, has := rec["shape"]
	if !has {
		return 0, 0, false
	}
	arr, is_arr := sv.(json.Array)
	if !is_arr || len(arr) != 2 {
		return 0, 0, false
	}
	nv, n_ok := fitq_json_int(arr[0])
	kv, k_ok := fitq_json_int(arr[1])
	if !n_ok || !k_ok || nv <= 0 || kv <= 0 {
		return 0, 0, false
	}
	return nv, kv, true
}
