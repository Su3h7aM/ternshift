package model

import "core:encoding/json"
import "core:math"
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
	dtype:      tensor.DType,
	info:           ^gguf.Tensor, // primary payload tensor (streams, u8, data, or bits)
	info_s_row:     ^gguf.Tensor,
	info_out_signs: ^gguf.Tensor,
	info_scale:     ^gguf.Tensor,
}

// Fitq_Index holds parsed FITQ 2.0 manifest entries indexed by GGUF base name.
// JSON parse memory is freed before fitq_index_build returns.
// `a8_block_size` holds a power-of-two block size >= 16, `quant.FITQ_A8_DEFAULT_BLOCK_SIZE`
// when `meta.a8_block_size` is absent, or `quant.FITQ_A8_WHOLE_TOKEN` when it is null.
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

@(private)
fitq_pow2 :: proc "contextless" (v: int) -> bool {
	return v > 0 && (v & (v - 1)) == 0
}

// fitq_a8_block_size_from_meta resolves `meta.a8_block_size` strictly per FORMAT.md §4:
// absent -> 128, null -> whole-token, integer power of two >= 16 -> that size. Floats,
// booleans, strings and invalid integers are rejected.
@(private)
fitq_a8_block_size_from_meta :: proc(meta_val: json.Value) -> (int, bool) {
	if _, is_null := meta_val.(json.Null); is_null {
		return quant.FITQ_A8_WHOLE_TOKEN, true
	}
	bs, ok := fitq_json_int(meta_val)
	if !ok || bs < 16 || !fitq_pow2(bs) {
		return 0, false
	}
	return bs, true
}

// fitq_index_build parses `fitq.manifest` and `fitq.tensor_map` from `file`,
// resolves borrowed payload spans and shared `sign_in_id` indices, and frees
// all temporary JSON memory before returning. Records whose GGUF part tensor
// is absent from `file` (for example cold n-gram table shards) are skipped,
// but unknown tensor kinds and malformed manifest fields are refused.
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
	manifest_val, m_err := json.parse(transmute([]u8)manifest_str, .JSON, true, temp)
	if m_err != .None {
		return {}, .Invalid_Manifest
	}
	defer json.destroy_value(manifest_val, temp)

	tmap_val, tm_err := json.parse(transmute([]u8)tmap_str, .JSON, true, temp)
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

	if ver_val, has_ver := m_obj["version"]; has_ver {
		ver, v_ok := fitq_json_int(ver_val)
		if !v_ok || ver != 2 {
			return {}, .Invalid_Manifest
		}
	}
	if _, has_fmt := m_obj["format"]; has_fmt {
		fmt_s, f_ok := fitq_json_string(m_obj, "format")
		if !f_ok || fmt_s != "FITQ" {
			return {}, .Invalid_Manifest
		}
	}
	if to_val, has_to := m_obj["tile_order"]; has_to {
		to_s, to_ok := to_val.(json.String)
		if !to_ok || to_s != "input_major" {
			return {}, .Invalid_Manifest
		}
	}

	a8_block_size := quant.FITQ_A8_DEFAULT_BLOCK_SIZE
	if meta_val, has_meta := m_obj["meta"]; has_meta {
		meta_obj, ok := meta_val.(json.Object)
		if !ok {
			return {}, .Invalid_Manifest
		}
		// Ternshift implements no FITQ 2.0 required_features tokens, so any non-empty
		// list requests features this reader cannot execute.
		if rf_val, has_rf := meta_obj["required_features"]; has_rf {
			rf_arr, is_arr := rf_val.(json.Array)
			if !is_arr || len(rf_arr) != 0 {
				return {}, .Invalid_Manifest
			}
		}
		if opt_val, has_opt := meta_obj["optional_extensions"]; has_opt {
			if _, is_obj := opt_val.(json.Object); !is_obj {
				return {}, .Invalid_Manifest
			}
		}
		if bs_val, has_bs := meta_obj["a8_block_size"]; has_bs {
			bs, bs_ok := fitq_a8_block_size_from_meta(bs_val)
			if !bs_ok {
				return {}, .Invalid_Manifest
			}
			a8_block_size = bs
		}
	}

	entries_dyn := make([dynamic]Fitq_Entry, 0, len(tensors_obj), temp)
	raw_to_id := make(map[string]int, len(tensors_obj), temp)
	sign_refs := make([dynamic]Fitq_Sign_Ref, 0, 256, temp)
	sign_block_by_id := make(map[int]int, 256, temp)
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
		// `packedrow` and unknown kinds are refused even when their parts are not stored here.
		switch kind_str {
		case "packed", "plain8", "int8row", "exact", "signs":
		case:
			return {}, .Invalid_Manifest
		}
		parts_val, has_parts := rec["parts"]
		if !has_parts {
			return {}, .Invalid_Manifest
		}
		parts, p_ok := parts_val.(json.Object)
		if !p_ok {
			return {}, .Invalid_Manifest
		}

		entry := Fitq_Entry{sign_in_id = -1}
		base_name := ""
		skip := false
		sign_key := ""
		sign_block := 0
		has_sign_block := false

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
			if !s_ok || n % quant.FITQ_TILE_SIDE != 0 || k % quant.FITQ_TILE_SIDE != 0 {
				return {}, .Invalid_Manifest
			}
			entry.n = n
			entry.k = k
			unit, u_ok := fitq_json_f32(rec, "unit")
			if !u_ok || unit <= 0 || math.is_nan(unit) || math.is_inf(unit) {
				return {}, .Invalid_Manifest
			}
			entry.unit = unit
			rot_in, rot_out, sk, r_ok := fitq_json_matrix_rot(rec, n, k)
			if !r_ok {
				return {}, .Invalid_Manifest
			}
			entry.rot_in = rot_in
			entry.rot_out = rot_out
			sign_key = sk
			if to_val, has_to := rec["tile_order"]; has_to {
				to_s, to_ok := to_val.(json.String)
				if !to_ok || to_s != "input_major" {
					return {}, .Invalid_Manifest
				}
			}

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
			spec := quant.FITQ_SPECS[entry.code]
			expected_words := (n / quant.FITQ_TILE_SIDE) * (k / quant.FITQ_TILE_SIDE) * spec.words_per_tile
			if len(streams_bytes) < expected_words * size_of(u32) || !fitq_check_srow(srow_bytes, n) {
				return {}, .Invalid_Manifest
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
				if !fitq_check_sign_bits(os_bytes, n) {
					return {}, .Invalid_Manifest
				}
				entry.out_signs = os_bytes
				entry.info_out_signs = os_info
			}
			base_name = fitq_strip_suffix(streams_gguf, ".streams")

		case "plain8":
			entry.kind = .Plain8
			n, k, s_ok := fitq_json_shape2(rec)
			if !s_ok || n % quant.FITQ_TILE_SIDE != 0 || k % quant.FITQ_TILE_SIDE != 0 {
				return {}, .Invalid_Manifest
			}
			entry.n = n
			entry.k = k
			rot_in, rot_out, sk, r_ok := fitq_json_matrix_rot(rec, n, k)
			if !r_ok {
				return {}, .Invalid_Manifest
			}
			entry.rot_in = rot_in
			entry.rot_out = rot_out
			sign_key = sk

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
			if len(q_bytes) < n * k || !fitq_check_srow(srow_bytes, n) {
				return {}, .Invalid_Manifest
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
				if !fitq_check_sign_bits(os_bytes, n) {
					return {}, .Invalid_Manifest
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
			if len(q_bytes) < n * k || !fitq_check_scale_f16(scale_bytes, n) {
				return {}, .Invalid_Manifest
			}
			entry.u8_data = q_bytes
			entry.scale = scale_bytes
			entry.info = q_info
			entry.info_scale = scale_info
			base_name = fitq_strip_suffix(q_gguf, ".q")

		case "exact":
			entry.kind = .Exact
			dtype_str, dt_ok := fitq_json_string(rec, "dtype")
			if !dt_ok || dtype_str == "" {
				return {}, .Invalid_Manifest
			}
			if _, has_bf := rec["block_float"]; has_bf {
				// block_float changes exact values with a scale tensor; unsupported here.
				return {}, .Invalid_Manifest
			}
			data_gguf, data_bytes, data_info, d_found := fitq_resolve_part_info(file, tm_obj, parts, "data")
			if !d_found {
				skip = true
				break
			}
			if data_bytes == nil {
				return {}, .Missing_Tensor_Data
			}
			if dtype_str == "BOOL" {
				for b in data_bytes {
					if b > 1 {
						return {}, .Invalid_Manifest
					}
				}
			}
			entry.data = data_bytes
			entry.info = data_info
			if dt, ok_dt := dtype_from_ggml(data_info.type); ok_dt {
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
			n := len(bits_bytes) * 8
			if n_val, has_n := rec["n"]; has_n {
				nv, n_ok := fitq_json_int(n_val)
				if !n_ok || nv <= 0 {
					return {}, .Invalid_Manifest
				}
				n = nv
			}
			if !fitq_check_sign_bits(bits_bytes, n) {
				return {}, .Invalid_Manifest
			}
			if b_val, has_b := rec["block"]; has_b {
				bv, b_ok := fitq_json_int(b_val)
				if !b_ok || !fitq_pow2(bv) {
					return {}, .Invalid_Manifest
				}
				sign_block = bv
				has_sign_block = true
			}
			entry.bits = bits_bytes
			entry.info = bits_info
			entry.n = n
			base_name = bits_gguf
		}

		if skip || len(base_name) == 0 {
			continue
		}

		id := len(entries_dyn)
		append(&entries_dyn, entry)
		raw_to_id[raw_name] = id
		if len(sign_key) > 0 {
			append(&sign_refs, Fitq_Sign_Ref{entry_id = id, sign_key = sign_key})
		}
		if has_sign_block {
			sign_block_by_id[id] = sign_block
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
		sign_id, ok := raw_to_id[ref.sign_key]
		if !ok {
			return {}, .Invalid_Manifest
		}
		se := entries_dyn[sign_id]
		e := entries_dyn[ref.entry_id]
		if se.kind != .Signs || se.n != e.k {
			return {}, .Invalid_Manifest
		}
		if block, has_block := sign_block_by_id[sign_id]; has_block && block != e.rot_in {
			return {}, .Invalid_Manifest
		}
		entries_dyn[ref.entry_id].sign_in_id = sign_id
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

// fitq_json_int accepts only JSON integers, never JSON floats or booleans.
@(private)
fitq_json_int :: proc(val: json.Value) -> (int, bool) {
	#partial switch v in val {
	case json.Integer:
		return int(v), true
	}
	return 0, false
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

// fitq_json_matrix_rot validates power-of-two rotation divisors and the rule that
// `sign_in` is a non-empty reference iff `rot_in > 1` (and null/absent otherwise).
@(private)
fitq_json_matrix_rot :: proc(rec: json.Object, n, k: int) -> (rot_in, rot_out: int, sign_key: string, ok: bool) {
	rot_in = 1
	rot_out = 1
	if rv, has_r := rec["rot_in"]; has_r {
		v, v_ok := fitq_json_int(rv)
		if !v_ok {
			return 0, 0, "", false
		}
		rot_in = v
	}
	if rv, has_r := rec["rot_out"]; has_r {
		v, v_ok := fitq_json_int(rv)
		if !v_ok {
			return 0, 0, "", false
		}
		rot_out = v
	}
	if !fitq_pow2(rot_in) || k % rot_in != 0 || !fitq_pow2(rot_out) || n % rot_out != 0 {
		return 0, 0, "", false
	}
	if rot_in == 1 {
		if sv, has_s := rec["sign_in"]; has_s {
			if _, is_null := sv.(json.Null); !is_null {
				return 0, 0, "", false
			}
		}
		return rot_in, rot_out, "", true
	}
	sk, s_ok := fitq_json_string(rec, "sign_in")
	if !s_ok || sk == "" {
		return 0, 0, "", false
	}
	return rot_in, rot_out, sk, true
}

// fitq_check_srow checks that `s_row` holds `n` finite, non-zero normal FP32 scales.
@(private)
fitq_check_srow :: proc "contextless" (b: []u8, n: int) -> bool {
	if n <= 0 || len(b) < n * size_of(f32) {
		return false
	}
	for i in 0 ..< n {
		o := i * 4
		bits := u32(b[o]) | (u32(b[o + 1]) << 8) | (u32(b[o + 2]) << 16) | (u32(b[o + 3]) << 24)
		exp := (bits >> 23) & 0xFF
		if exp == 0 || exp == 0xFF {
			return false
		}
	}
	return true
}

// fitq_check_scale_f16 checks that `scale` holds `n` finite, non-zero FP16 scales.
@(private)
fitq_check_scale_f16 :: proc "contextless" (b: []u8, n: int) -> bool {
	if n <= 0 || len(b) < n * size_of(u16) {
		return false
	}
	for i in 0 ..< n {
		w := u16(b[2 * i]) | (u16(b[2 * i + 1]) << 8)
		if (w & 0x7FFF) == 0 || ((w >> 10) & 0x1F) == 0x1F {
			return false
		}
	}
	return true
}

// fitq_check_sign_bits checks LSB-first packed sign bytes: enough bytes for `n`
// signs and every unused bit beyond `n` is zero (FITQ 2.0 `unpack_signs`).
@(private)
fitq_check_sign_bits :: proc "contextless" (b: []u8, n: int) -> bool {
	if n <= 0 || n > len(b) * 8 {
		return false
	}
	full := n / 8
	if n % 8 != 0 {
		if (b[full] >> uint(n % 8)) != 0 {
			return false
		}
		full += 1
	}
	for by in b[full:] {
		if by != 0 {
			return false
		}
	}
	return true
}
