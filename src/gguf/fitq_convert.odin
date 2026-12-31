package gguf

import "core:encoding/json"
import "core:fmt"
import "core:mem"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strconv"
import "core:strings"

// Fitq_Convert_Options configures `fitq_convert_to_gguf`.
Fitq_Convert_Options :: struct {
	skip_vision: bool,
	skip_tables: bool,
	alignment:   u64,
	name:        string,
}

// Fitq_Convert_Result reports counts and sizes of a converted GGUF file.
Fitq_Convert_Result :: struct {
	tensor_count:  int,
	kv_count:      int,
	payload_bytes: u64,
	file_bytes:    u64,
}

@(private)
Fitq_Planned_Tensor :: struct {
	sf_name:    string,
	gguf_name:  string,
	shard_idx:  int,
	src_offset: u64,
	nbytes:     u64,
	type:       GGML_Type,
	dims:       [MAX_TENSOR_DIMS]u64,
	n_dims:     int,
}

@(private)
FITQ_STREAM_SCRATCH_BYTES :: 4 << 20

@(private)
read_file_bytes :: proc(path: string, allocator := context.allocator) -> ([]u8, Error) {
	f, open_err := os.open(path, {.Read})
	if open_err != nil {
		return nil, .Open_Failed
	}
	defer os.close(f)
	size, size_err := os.file_size(f)
	if size_err != nil || size < 0 {
		return nil, .Read_Failed
	}
	data, alloc_err := make([]u8, int(size), allocator)
	if alloc_err != nil {
		return nil, .Out_Of_Memory
	}
	pos := 0
	for pos < len(data) {
		n, read_err := os.read_at(f, data[pos:], i64(pos))
		if read_err != nil || n <= 0 {
			delete(data, allocator)
			return nil, .Read_Failed
		}
		pos += n
	}
	return data, .None
}

@(private)
read_safetensors_header :: proc(path: string, allocator := context.allocator) -> (data_start: u64, header_json: []u8, err: Error) {
	f, open_err := os.open(path, {.Read})
	if open_err != nil {
		return 0, nil, .Open_Failed
	}
	defer os.close(f)
	file_size, size_err := os.file_size(f)
	if size_err != nil || file_size < 8 {
		return 0, nil, .Truncated
	}
	len_buf: [8]u8
	if n, read_err := os.read_at(f, len_buf[:], 0); read_err != nil || n != 8 {
		return 0, nil, .Read_Failed
	}
	header_len: u64
	for i in 0 ..< 8 {
		header_len |= u64(len_buf[i]) << uint(i * 8)
	}
	if header_len == 0 || header_len > u64(file_size - 8) || header_len > (256 << 20) {
		return 0, nil, .Truncated
	}
	buf, alloc_err := make([]u8, int(header_len), allocator)
	if alloc_err != nil {
		return 0, nil, .Out_Of_Memory
	}
	pos := 0
	for pos < len(buf) {
		n, read_err := os.read_at(f, buf[pos:], i64(8 + pos))
		if read_err != nil || n <= 0 {
			delete(buf, allocator)
			return 0, nil, .Read_Failed
		}
		pos += n
	}
	return 8 + header_len, buf, .None
}

@(private)
fitq_sf_dtype_to_ggml :: proc(dtype: string) -> (GGML_Type, bool) {
	switch dtype {
	case "F32":
		return .F32, true
	case "F16":
		return .F16, true
	case "BF16":
		return .BF16, true
	case "F64":
		return .F64, true
	case "F8_E4M3":
		return .F8_E4M3, true
	case "I8", "U8", "BOOL":
		return .I8, true
	case "I16", "U16":
		return .I16, true
	case "I32", "U32":
		return .I32, true
	case "I64", "U64":
		return .I64, true
	}
	return .F32, false
}

@(private)
fitq_should_skip_tensor :: proc(name: string, opts: Fitq_Convert_Options) -> bool {
	if strings.has_prefix(name, "__fitq_pad_") || name == "__fitq_shard_pad" {
		return true
	}
	if opts.skip_vision {
		if strings.has_prefix(name, "model.visual.") ||
		   strings.has_prefix(name, "model.vision_tower.") ||
		   strings.has_prefix(name, "model.vision_adapter.") ||
		   strings.has_prefix(name, "model.vision_projection.") ||
		   strings.has_prefix(name, "VISION.") {
			return true
		}
	}
	if opts.skip_tables {
		if strings.contains(name, "ngram_embedding.shard_") {
			return true
		}
	}
	return false
}

@(private)
fitq_map_tensor_name :: proc(name: string, allocator: mem.Allocator) -> string {
	switch name {
	case "model.language_model.embed_tokens.weight.q":
		return strings.clone("token_embd.weight.q", allocator)
	case "model.language_model.embed_tokens.weight.scales":
		return strings.clone("token_embd.weight.scales", allocator)
	case "model.language_model.norm.weight":
		return strings.clone("output_norm.weight", allocator)
	case "HEAD.in.lm_head.signs":
		return strings.clone("output.in_signs", allocator)
	}
	if strings.has_prefix(name, "lm_head.weight.") {
		return fmt.aprintf("output.weight.%s", name[len("lm_head.weight."):], allocator = allocator)
	}
	if strings.has_prefix(name, "model.language_model.hyper_connection_mixer.") {
		rest := name[len("model.language_model.hyper_connection_mixer."):]
		return fmt.aprintf("output_hc.%s", rest, allocator = allocator)
	}
	if strings.has_prefix(name, "model.language_model.layers.") {
		rest := name[len("model.language_model.layers."):]
		if dot := strings.index_byte(rest, '.'); dot > 0 {
			if _, ok := strconv.parse_int(rest[:dot]); ok {
				return fmt.aprintf("blk.%s.%s", rest[:dot], rest[dot + 1:], allocator = allocator)
			}
		}
	}
	if strings.has_prefix(name, "L") {
		rest := name[1:]
		if dot := strings.index(rest, ".in."); dot > 0 {
			if _, ok := strconv.parse_int(rest[:dot]); ok {
				tail := rest[dot + 4:]
				if strings.has_suffix(tail, ".signs") {
					tail = tail[:len(tail) - len(".signs")]
				}
				return fmt.aprintf("blk.%s.%s.in_signs", rest[:dot], tail, allocator = allocator)
			}
		}
	}
	if strings.has_prefix(name, "MTP.in.") {
		tail := name[len("MTP.in."):]
		if strings.has_suffix(tail, ".signs") {
			tail = tail[:len(tail) - len(".signs")]
		}
		return fmt.aprintf("mtp.%s.in_signs", tail, allocator = allocator)
	}
	return strings.clone(name, allocator)
}

@(private)
json_escape_into :: proc(b: ^strings.Builder, s: string) {
	strings.write_byte(b, '"')
	for r in s {
		switch r {
		case '"':
			strings.write_string(b, `\"`)
		case '\\':
			strings.write_string(b, `\\`)
		case '\n':
			strings.write_string(b, `\n`)
		case '\r':
			strings.write_string(b, `\r`)
		case '\t':
			strings.write_string(b, `\t`)
		case:
			strings.write_rune(b, r)
		}
	}
	strings.write_byte(b, '"')
}

@(private)
json_val_u64 :: proc(val: json.Value) -> (u64, bool) {
	#partial switch v in val {
	case json.Integer:
		if v < 0 {
			return 0, false
		}
		return u64(v), true
	case json.Float:
		if v < 0 {
			return 0, false
		}
		return u64(v), true
	}
	return 0, false
}

@(private)
json_obj_u64 :: proc(obj: json.Object, key: string) -> (u64, bool) {
	val, ok := obj[key]
	if !ok {
		return 0, false
	}
	return json_val_u64(val)
}

@(private)
json_obj_f32 :: proc(obj: json.Object, key: string) -> (f32, bool) {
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
json_obj_string :: proc(obj: json.Object, key: string) -> (string, bool) {
	val, ok := obj[key]
	if !ok {
		return "", false
	}
	s, is_str := val.(json.String)
	return s, is_str
}

@(private)
append_text_config_kvs :: proc(kvs: ^[dynamic]Write_KV, arch: string, cfg_obj: json.Object, allocator: mem.Allocator) {
	tc := cfg_obj
	if sub, ok := cfg_obj["text_config"].(json.Object); ok {
		tc = sub
	}
	Int_Mapping :: struct {
		src: string,
		dst: string,
	}
	mappings := []Int_Mapping{
		{"num_hidden_layers", "block_count"},
		{"hidden_size", "embedding_length"},
		{"max_position_embeddings", "context_length"},
		{"num_attention_heads", "attention.head_count"},
		{"num_key_value_heads", "attention.head_count_kv"},
		{"head_dim", "attention.key_length"},
		{"head_dim", "attention.value_length"},
		{"num_experts", "expert_count"},
		{"num_experts_per_tok", "expert_used_count"},
		{"moe_intermediate_size", "expert_feed_forward_length"},
		{"shared_expert_intermediate_size", "expert_shared_feed_forward_length"},
		{"vocab_size", "vocab_size"},
	}
	for m in mappings {
		if v, ok := json_obj_u64(tc, m.src); ok && v <= u64(max(u32)) {
			append(kvs, Write_KV{
				key   = fmt.aprintf("%s.%s", arch, m.dst, allocator = allocator),
				value = u32(v),
			})
		}
	}
	if eps, ok := json_obj_f32(tc, "rms_norm_eps"); ok {
		append(kvs, Write_KV{
			key   = fmt.aprintf("%s.attention.layer_norm_rms_epsilon", arch, allocator = allocator),
			value = eps,
		})
	}
	if rope, ok := tc["rope_parameters"].(json.Object); ok {
		if theta, has_theta := json_obj_f32(rope, "rope_theta"); has_theta {
			append(kvs, Write_KV{
				key   = fmt.aprintf("%s.rope.freq_base", arch, allocator = allocator),
				value = theta,
			})
		}
	} else if theta, has_theta := json_obj_f32(tc, "rope_theta"); has_theta {
		append(kvs, Write_KV{
			key   = fmt.aprintf("%s.rope.freq_base", arch, allocator = allocator),
			value = theta,
		})
	}
}

@(private)
collect_shard_names :: proc(model_dir: string, manifest_obj: json.Object, allocator: mem.Allocator) -> ([dynamic]string, Error) {
	names := make([dynamic]string, allocator)
	if meta_obj, has_meta := manifest_obj["meta"].(json.Object); has_meta {
		if shards_arr, has_shards := meta_obj["shards"].(json.Array); has_shards && len(shards_arr) > 0 {
			for item in shards_arr {
				if obj, ok := item.(json.Object); ok {
					if fname, has_file := json_obj_string(obj, "file"); has_file && fname != "" {
						append(&names, strings.clone(fname, allocator))
					}
				}
			}
			if len(names) > 0 {
				return names, .None
			}
		}
	}
	single, _ := filepath.join([]string{model_dir, "model.safetensors"}, allocator)
	defer delete(single, allocator)
	if os.exists(single) {
		append(&names, strings.clone("model.safetensors", allocator))
		return names, .None
	}
	delete(names)
	return nil, .Missing_Shard
}

// fitq_convert_to_gguf converts a FITQ 2.0 safetensors directory into a GGUF v3
// file, streaming tensor payloads with a fixed 4 MiB buffer.
fitq_convert_to_gguf :: proc(
	model_dir: string,
	out_path: string,
	opts: Fitq_Convert_Options = {},
	allocator := context.allocator,
) -> (res: Fitq_Convert_Result, err: Error) {
	alignment := opts.alignment
	if alignment == 0 {
		alignment = DEFAULT_ALIGNMENT
	}

	manifest_path, _ := filepath.join([]string{model_dir, "fitq_manifest.json"}, allocator)
	defer delete(manifest_path, allocator)
	manifest_raw := read_file_bytes(manifest_path, allocator) or_return
	defer delete(manifest_raw, allocator)

	manifest_val, manifest_parse_err := json.parse(manifest_raw, allocator = allocator)
	if manifest_parse_err != nil {
		return {}, .Invalid_Argument
	}
	defer json.destroy_value(manifest_val, allocator)

	manifest_obj, manifest_is_obj := manifest_val.(json.Object)
	if !manifest_is_obj {
		return {}, .Invalid_Argument
	}
	fmt_str, has_fmt := json_obj_string(manifest_obj, "format")
	ver_u64, has_ver := json_obj_u64(manifest_obj, "version")
	tile_order, has_to := json_obj_string(manifest_obj, "tile_order")
	if !has_fmt || fmt_str != "FITQ" || !has_ver || ver_u64 != 2 || !has_to || tile_order != "input_major" {
		return {}, .Invalid_Argument
	}

	shard_names := collect_shard_names(model_dir, manifest_obj, allocator) or_return
	defer {
		for s in shard_names {
			delete(s, allocator)
		}
		delete(shard_names)
	}

	shard_data_starts := make([]u64, len(shard_names), allocator)
	defer delete(shard_data_starts, allocator)
	shard_present := make([]bool, len(shard_names), allocator)
	defer delete(shard_present, allocator)

	planned := make([dynamic]Fitq_Planned_Tensor, allocator)
	defer {
		for p in planned {
			delete(p.sf_name, allocator)
			delete(p.gguf_name, allocator)
		}
		delete(planned)
	}

	for sname, sidx in shard_names {
		spath, _ := filepath.join([]string{model_dir, sname}, allocator)
		defer delete(spath, allocator)
		if !os.exists(spath) {
			if opts.skip_tables || opts.skip_vision {
				continue
			}
			return {}, .Missing_Shard
		}
		data_start, hdr_bytes, hdr_err := read_safetensors_header(spath, allocator)
		if hdr_err != .None {
			return {}, hdr_err
		}
		defer delete(hdr_bytes, allocator)
		hdr_val, hdr_parse_err := json.parse(hdr_bytes, allocator = allocator)
		if hdr_parse_err != nil {
			return {}, .Invalid_Argument
		}
		defer json.destroy_value(hdr_val, allocator)
		hdr_obj, hdr_is_obj := hdr_val.(json.Object)
		if !hdr_is_obj {
			return {}, .Invalid_Argument
		}
		shard_present[sidx] = true
		shard_data_starts[sidx] = data_start

		for key, val in hdr_obj {
			if key == "__metadata__" || fitq_should_skip_tensor(key, opts) {
				continue
			}
			t_obj, t_is_obj := val.(json.Object)
			if !t_is_obj {
				return {}, .Invalid_Argument
			}
			dtype_str, has_dt := json_obj_string(t_obj, "dtype")
			ggml_t, dt_ok := fitq_sf_dtype_to_ggml(dtype_str)
			if !has_dt || !dt_ok {
				return {}, .Invalid_GGML_Type
			}
			shape_arr, has_shape := t_obj["shape"].(json.Array)
			if !has_shape || len(shape_arr) == 0 {
				return {}, .Too_Many_Dims
			}
			offsets_arr, has_off := t_obj["data_offsets"].(json.Array)
			if !has_off || len(offsets_arr) != 2 {
				return {}, .Bad_Tensor_Size
			}
			start_u, ok0 := json_val_u64(offsets_arr[0])
			end_u, ok1 := json_val_u64(offsets_arr[1])
			if !ok0 || !ok1 || end_u < start_u {
				return {}, .Bad_Tensor_Size
			}

			pt := Fitq_Planned_Tensor{
				sf_name    = strings.clone(key, allocator),
				gguf_name  = fitq_map_tensor_name(key, allocator),
				shard_idx  = sidx,
				src_offset = start_u,
				nbytes     = end_u - start_u,
				type       = ggml_t,
				n_dims     = min(len(shape_arr), MAX_TENSOR_DIMS),
			}
			// Reverse safetensors row-major shape to GGUF fastest-varying-first order.
			// Fold outermost dimensions when a tensor exceeds GGML_MAX_DIMS (4).
			for i in 0 ..< MAX_TENSOR_DIMS {
				pt.dims[i] = 1
			}
			for d_val, di in shape_arr {
				dim_u, dim_ok := json_val_u64(d_val)
				if !dim_ok || dim_u == 0 {
					delete(pt.sf_name, allocator)
					delete(pt.gguf_name, allocator)
					return {}, .Bad_Tensor_Size
				}
				dst_idx := min(len(shape_arr) - 1 - di, MAX_TENSOR_DIMS - 1)
				pt.dims[dst_idx] *= dim_u
			}
			append(&planned, pt)
		}
	}

	if len(planned) == 0 {
		return {}, .Invalid_Argument
	}

	// Sort by shard index then source offset so reads and writes are sequential.
	slice.sort_by(planned[:], proc(a, b: Fitq_Planned_Tensor) -> bool {
		if a.shard_idx != b.shard_idx {
			return a.shard_idx < b.shard_idx
		}
		return a.src_offset < b.src_offset
	})

	// Build compact fitq.tensor_map JSON string.
	map_builder := strings.builder_make(allocator)
	defer strings.builder_destroy(&map_builder)
	strings.write_byte(&map_builder, '{')
	for pt, i in planned {
		if i > 0 {
			strings.write_byte(&map_builder, ',')
		}
		json_escape_into(&map_builder, pt.sf_name)
		strings.write_byte(&map_builder, ':')
		json_escape_into(&map_builder, pt.gguf_name)
	}
	strings.write_byte(&map_builder, '}')
	tensor_map_str := strings.to_string(map_builder)

	arch := strings.clone("fitq", allocator)
	defer delete(arch, allocator)
	kvs := make([dynamic]Write_KV, allocator)
	defer {
		for kv in kvs {
			delete(kv.key, allocator)
			value_destroy(kv.value, allocator)
		}
		delete(kvs)
	}

	model_name := opts.name
	if model_name == "" {
		model_name = filepath.base(model_dir)
	}

	config_path, _ := filepath.join([]string{model_dir, "config.json"}, allocator)
	defer delete(config_path, allocator)
	if os.exists(config_path) {
		if cfg_bytes, cfg_err := read_file_bytes(config_path, allocator); cfg_err == .None {
			defer delete(cfg_bytes, allocator)
			if cfg_val, cfg_parse_err := json.parse(cfg_bytes, allocator = allocator); cfg_parse_err == nil {
				defer json.destroy_value(cfg_val, allocator)
				if cfg_obj, cfg_is_obj := cfg_val.(json.Object); cfg_is_obj {
					if mt, has_mt := json_obj_string(cfg_obj, "model_type"); has_mt && mt != "" {
						delete(arch, allocator)
						arch = strings.clone(mt, allocator)
					}
					append(&kvs, Write_KV{key = strings.clone("general.architecture", allocator), value = strings.clone(arch, allocator)})
					append(&kvs, Write_KV{key = strings.clone("general.name", allocator), value = strings.clone(model_name, allocator)})
					append(&kvs, Write_KV{key = strings.clone("general.alignment", allocator), value = alignment})
					append_text_config_kvs(&kvs, arch, cfg_obj, allocator)
				}
			}
		}
	}
	if len(kvs) == 0 {
		append(&kvs, Write_KV{key = strings.clone("general.architecture", allocator), value = strings.clone(arch, allocator)})
		append(&kvs, Write_KV{key = strings.clone("general.name", allocator), value = strings.clone(model_name, allocator)})
		append(&kvs, Write_KV{key = strings.clone("general.alignment", allocator), value = alignment})
	}

	append(&kvs, Write_KV{key = strings.clone("fitq.format", allocator), value = strings.clone(fmt_str, allocator)})
	append(&kvs, Write_KV{key = strings.clone("fitq.version", allocator), value = u32(ver_u64)})
	append(&kvs, Write_KV{key = strings.clone("fitq.tile_order", allocator), value = strings.clone(tile_order, allocator)})
	if meta_obj, has_meta := manifest_obj["meta"].(json.Object); has_meta {
		if a8, has_a8 := json_obj_u64(meta_obj, "a8_block_size"); has_a8 && a8 <= u64(max(u32)) {
			append(&kvs, Write_KV{key = strings.clone("fitq.a8_block_size", allocator), value = u32(a8)})
		}
	}
	append(&kvs, Write_KV{key = strings.clone("fitq.manifest", allocator), value = strings.clone(string(manifest_raw), allocator)})
	append(&kvs, Write_KV{key = strings.clone("fitq.tensor_map", allocator), value = strings.clone(tensor_map_str, allocator)})

	wtensors := make([]Write_Tensor, len(planned), allocator)
	defer delete(wtensors, allocator)
	for &pt, i in planned {
		wtensors[i] = Write_Tensor{
			name   = pt.gguf_name,
			dims   = pt.dims[:pt.n_dims],
			type   = pt.type,
			nbytes = pt.nbytes,
		}
	}

	w, w_err := writer_begin(out_path, kvs[:], wtensors, alignment, allocator)
	if w_err != .None {
		return {}, w_err
	}

	scratch, scratch_err := make([]u8, FITQ_STREAM_SCRATCH_BYTES, allocator)
	if scratch_err != nil {
		writer_abort(&w)
		return {}, .Out_Of_Memory
	}
	defer delete(scratch, allocator)

	cur_shard := -1
	src_file: ^os.File
	defer if src_file != nil {
		os.close(src_file)
	}

	for &pt, i in planned {
		if pt.shard_idx != cur_shard {
			if src_file != nil {
				os.close(src_file)
				src_file = nil
			}
			spath, _ := filepath.join([]string{model_dir, shard_names[pt.shard_idx]}, allocator)
			f, open_err := os.open(spath, {.Read})
			delete(spath, allocator)
			if open_err != nil {
				writer_abort(&w)
				return {}, .Open_Failed
			}
			src_file = f
			cur_shard = pt.shard_idx
		}
		if pad_err := writer_seek_pad(&w, wtensors[i].offset); pad_err != .None {
			writer_abort(&w)
			return {}, pad_err
		}
		src_off := shard_data_starts[pt.shard_idx] + pt.src_offset
		if copy_err := writer_copy_from(&w, src_file, i64(src_off), pt.nbytes, scratch); copy_err != .None {
			writer_abort(&w)
			return {}, copy_err
		}
	}

	payload_bytes := w.total_bytes
	file_bytes := w.data_offset + w.total_bytes
	if fin_err := writer_finish(&w); fin_err != .None {
		return {}, fin_err
	}

	return Fitq_Convert_Result{
		tensor_count  = len(planned),
		kv_count      = len(kvs),
		payload_bytes = payload_bytes,
		file_bytes    = file_bytes,
	}, .None
}
