package gguf

import "core:encoding/json"
import "core:encoding/base64"
import "core:fmt"
import "core:mem"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strconv"
import "core:strings"

// FITQ plain8 and int8row `q` tensors store offset-binary bytes (value = byte - 128).
// The converter keeps the bytes unchanged as GGML I8 and records `fitq.u8_encoding`.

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
	needs_ngram:   bool,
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
fitq_should_skip_tensor :: proc(name, role: string, opts: Fitq_Convert_Options) -> bool {
	if strings.has_prefix(name, "__fitq_pad_") || name == "__fitq_shard_pad" {
		return true
	}
	if opts.skip_vision {
		if role == "vision" ||
		   strings.has_prefix(name, "model.visual.") ||
		   strings.has_prefix(name, "model.vision_tower.") ||
		   strings.has_prefix(name, "model.vision_adapter.") ||
		   strings.has_prefix(name, "model.vision_projection.") ||
		   strings.has_prefix(name, "VISION.") {
			return true
		}
	}
	if opts.skip_tables && role == "table" {
		return true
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
json_obj_f64 :: proc(obj: json.Object, key: string) -> (f64, bool) {
	val, ok := obj[key]
	if !ok {
		return 0, false
	}
	#partial switch v in val {
	case json.Float:
		return f64(v), true
	case json.Integer:
		return f64(v), true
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
json_obj_bool :: proc(obj: json.Object, key: string) -> (bool, bool) {
	val, ok := obj[key]
	if !ok {
		return false, false
	}
	b, is_bool := val.(json.Boolean)
	return bool(b), is_bool
}

@(private)
json_value_id :: proc(val: json.Value) -> (u64, bool) {
	if id, ok := json_val_u64(val); ok {
		return id, true
	}
	if arr, ok := val.(json.Array); ok && len(arr) > 0 {
		return json_val_u64(arr[0])
	}
	return 0, false
}

@(private)
fitq_cfg_u64 :: proc(obj: json.Object, key: string) -> (u64, Error) {
	val, ok := json_obj_u64(obj, key)
	if !ok {
		return 0, .Invalid_Argument
	}
	return val, .None
}

@(private)
fitq_cfg_f32 :: proc(obj: json.Object, key: string) -> (f32, Error) {
	val, ok := json_obj_f32(obj, key)
	if !ok {
		return 0, .Invalid_Argument
	}
	return val, .None
}

@(private)
fitq_cfg_f64 :: proc(obj: json.Object, key: string) -> (f64, Error) {
	val, ok := json_obj_f64(obj, key)
	if !ok {
		return 0, .Invalid_Argument
	}
	return val, .None
}

@(private)
fitq_cfg_id :: proc(obj: json.Object, key: string) -> (u64, Error) {
	val, ok := obj[key]
	if !ok {
		return 0, .Invalid_Argument
	}
	id, valid := json_value_id(val)
	if !valid {
		return 0, .Invalid_Argument
	}
	return id, .None
}

@(private)
fitq_kv_key :: proc(arch, suffix: string, allocator: mem.Allocator) -> string {
	return fmt.aprintf("%s.%s", arch, suffix, allocator = allocator)
}

@(private)
fitq_append_u32_kv :: proc(
	kvs: ^[dynamic]Write_KV,
	arch, suffix: string,
	value: u64,
	allocator: mem.Allocator,
) -> Error {
	if value > u64(max(u32)) {
		return .Invalid_Argument
	}
	append(kvs, Write_KV{key = fitq_kv_key(arch, suffix, allocator), value = u32(value)})
	return .None
}

@(private)
fitq_append_f32_kv :: proc(
	kvs: ^[dynamic]Write_KV,
	arch, suffix: string,
	value: f32,
	allocator: mem.Allocator,
) {
	append(kvs, Write_KV{key = fitq_kv_key(arch, suffix, allocator), value = value})
}

@(private)
fitq_append_bool_kv :: proc(
	kvs: ^[dynamic]Write_KV,
	arch, suffix: string,
	value: bool,
	allocator: mem.Allocator,
) {
	append(kvs, Write_KV{key = fitq_kv_key(arch, suffix, allocator), value = value})
}

@(private)
fitq_append_i32_array_kv :: proc(
	kvs: ^[dynamic]Write_KV,
	arch, suffix: string,
	data: []i32,
	allocator: mem.Allocator,
) {
	append(kvs, Write_KV{
		key   = fitq_kv_key(arch, suffix, allocator),
		value = Array{elem = .I32, count = u64(len(data)), data = data},
	})
}

@(private)
fitq_append_u64_array_kv :: proc(
	kvs: ^[dynamic]Write_KV,
	arch, suffix: string,
	data: []u64,
	allocator: mem.Allocator,
) {
	append(kvs, Write_KV{
		key   = fitq_kv_key(arch, suffix, allocator),
		value = Array{elem = .U64, count = u64(len(data)), data = data},
	})
}

@(private)
fitq_append_bool_array_kv :: proc(
	kvs: ^[dynamic]Write_KV,
	arch, suffix: string,
	data: []bool,
	allocator: mem.Allocator,
) {
	append(kvs, Write_KV{
		key   = fitq_kv_key(arch, suffix, allocator),
		value = Array{elem = .Bool, count = u64(len(data)), data = data},
	})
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

// fitq_manifest_validate checks the manifest-level FITQ 2.0 rules that can be
// decided before reading shard payloads. Returns whether table tensors or
// offset-binary tensors are present.
fitq_manifest_validate :: proc(manifest_obj: json.Object) -> (has_tables: bool, has_offset_binary: bool, err: Error) {
	meta_obj, has_meta := manifest_obj["meta"].(json.Object)
	if !has_meta {
		return false, false, .Invalid_Argument
	}
	names_obj, has_names := meta_obj["names"].(json.Object)
	if !has_names {
		return false, false, .Invalid_Argument
	}
	for key in ([]string{"embedding", "experts", "head", "layers"}) {
		name, ok := json_obj_string(names_obj, key)
		if !ok || name == "" {
			return false, false, .Invalid_Argument
		}
	}
	partial, has_partial := meta_obj["partial"]
	if !has_partial {
		return false, false, .Invalid_Argument
	}
	if _, is_null := partial.(json.Null); !is_null {
		return false, false, .Invalid_Argument
	}
	if trim, has_trim := meta_obj["trim"]; has_trim {
		if _, is_null := trim.(json.Null); !is_null {
			return false, false, .Invalid_Argument
		}
	}
	if required, has_required := meta_obj["required_features"]; has_required {
		features, is_array := required.(json.Array)
		if !is_array || len(features) != 0 {
			return false, false, .Invalid_Argument
		}
	}
	if opt_ext, has_opt := meta_obj["optional_extensions"]; has_opt {
		if _, is_obj := opt_ext.(json.Object); !is_obj {
			return false, false, .Invalid_Argument
		}
	}
	if a8_val, has_a8 := meta_obj["a8_block_size"]; has_a8 {
		if _, is_null := a8_val.(json.Null); !is_null {
			bs, is_int := a8_val.(json.Integer)
			b := int(bs)
			if !is_int || b < 16 || (b & (b - 1)) != 0 {
				return false, false, .Invalid_Argument
			}
		}
	}
	if shards, has_shards := meta_obj["shards"].(json.Array); has_shards {
		for shard_val in shards {
			if shard, ok := shard_val.(json.Object); ok {
				if group, has_group := json_obj_string(shard, "group"); has_group && group == "tables" {
					has_tables = true
				}
			}
		}
	}
	tensors_obj, has_tensors := manifest_obj["tensors"].(json.Object)
	if !has_tensors {
		return false, false, .Invalid_Argument
	}
	for name, record_val in tensors_obj {
		record, ok := record_val.(json.Object)
		if !ok {
			return false, false, .Invalid_Argument
		}
		kind, has_kind := json_obj_string(record, "kind")
		if !has_kind {
			return false, false, .Invalid_Argument
		}
		switch kind {
		case "packed", "plain8", "int8row", "exact", "signs":
		case:
			// `packedrow` and unknown kinds are not supported by the GGUF layout.
			return false, false, .Invalid_Argument
		}
		if kind == "plain8" || kind == "int8row" {
			has_offset_binary = true
		}
		if code_val, has_code := record["code"]; has_code {
			code, is_string := code_val.(json.String)
			if !is_string {
				return false, false, .Invalid_Argument
			}
			switch code {
			case "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6":
				return false, false, .Invalid_Argument
			}
		}
		if strings.contains(name, "ngram_embedding.shard_") ||
		   name == "per_layer_token_embd.weight" {
			has_tables = true
		}
	}
	return has_tables, has_offset_binary, .None
}

@(private)
fitq_is_prime :: proc(value: u64) -> bool {
	if value < 2 {
		return false
	}
	if value % 2 == 0 {
		return value == 2
	}
	for divisor := u64(3); divisor <= value / divisor; divisor += 2 {
		if value % divisor == 0 {
			return false
		}
	}
	return true
}

@(private)
fitq_next_prime :: proc(value: u64) -> u64 {
	prime := value
	for {
		prime += 1
		if fitq_is_prime(prime) {
			return prime
		}
	}
}

@(private)
fitq_splitmix64 :: proc(value: u64) -> u64 {
	gamma :: u64(0x9E3779B97F4A7C15)
	m1 :: u64(0xBF58476D1CE4E5B9)
	m2 :: u64(0x94D049BB133111EB)
	v := value + gamma
	v = (v ~ (v >> 30)) * m1
	v = (v ~ (v >> 27)) * m2
	return v ~ (v >> 31)
}

@(private)
fitq_qwen4_config_kvs :: proc(
	kvs: ^[dynamic]Write_KV,
	arch: string,
	cfg_obj: json.Object,
	allocator: mem.Allocator,
) -> (err: Error) {
	tc := cfg_obj
	if sub, ok := cfg_obj["text_config"].(json.Object); ok {
		tc = sub
	}

	num_hidden := fitq_cfg_u64(tc, "num_hidden_layers") or_return
	mtp_layers := u64(0)
	if value, ok := json_obj_u64(tc, "mtp_num_hidden_layers"); ok {
		mtp_layers = value
	}
	block_count := num_hidden + mtp_layers
	if block_count == 0 || block_count > u64(max(u32)) {
		return .Invalid_Argument
	}
	context_length := fitq_cfg_u64(tc, "max_position_embeddings") or_return
	embedding_length := fitq_cfg_u64(tc, "hidden_size") or_return
	head_count := fitq_cfg_u64(tc, "num_attention_heads") or_return
	head_count_kv := fitq_cfg_u64(tc, "num_key_value_heads") or_return
	head_dim := fitq_cfg_u64(tc, "head_dim") or_return
	full_interval := fitq_cfg_u64(tc, "full_attention_interval") or_return
	rms_epsilon := fitq_cfg_f32(tc, "rms_norm_eps") or_return

	rope_obj: json.Object
	has_rope_obj := false
	if rope, ok := tc["rope_parameters"].(json.Object); ok {
		rope_obj = rope
		has_rope_obj = true
	}
	rope_theta := f32(0)
	has_rope_theta := false
	if has_rope_obj {
		rope_theta, has_rope_theta = json_obj_f32(rope_obj, "rope_theta")
	}
	if !has_rope_theta {
		var_theta, ok := json_obj_f32(tc, "rope_theta")
		if !ok {
			return .Invalid_Argument
		}
		rope_theta = var_theta
	}
	partial_factor := f64(0)
	if has_rope_obj {
		if value, ok := json_obj_f64(rope_obj, "partial_rotary_factor"); ok {
			partial_factor = value
		}
	}
	if partial_factor == 0 {
		value, ok := json_obj_f64(tc, "partial_rotary_factor")
		if !ok {
			return .Invalid_Argument
		}
		partial_factor = value
	}
	rope_dim_float := f64(head_dim) * partial_factor
	if partial_factor <= 0 || rope_dim_float <= 0 || rope_dim_float > f64(max(u32)) {
		return .Invalid_Argument
	}
	rope_dim := u64(rope_dim_float)
	if rope_dim == 0 || rope_dim % 2 != 0 {
		return .Invalid_Argument
	}

	sections := make([]i32, 4, allocator)
	defer if err != .None {
		delete(sections, allocator)
	}
	has_sections := false
	section_arr: json.Array
	if has_rope_obj {
		if value, ok := rope_obj["mrope_section"].(json.Array); ok {
			section_arr = value
			has_sections = true
		}
	}
	if !has_sections {
		if value, ok := tc["mrope_section"].(json.Array); ok {
			section_arr = value
			has_sections = true
		}
	}
	if has_sections {
		if len(section_arr) > len(sections) {
			return .Invalid_Argument
		}
		for value, index in section_arr {
			parsed, ok := json_val_u64(value)
			if !ok || parsed > u64(max(i32)) {
				return .Invalid_Argument
			}
			sections[index] = i32(parsed)
		}
	} else {
		sections[0] = i32(rope_dim / 2)
	}
	rotated := 0
	for section in sections {
		if section < 0 {
			return .Invalid_Argument
		}
		rotated += int(section) * 2
	}
	if u64(rotated) != rope_dim {
		return .Invalid_Argument
	}

	expert_count := fitq_cfg_u64(tc, "num_experts") or_return
	expert_used := fitq_cfg_u64(tc, "num_experts_per_tok") or_return
	expert_ff := fitq_cfg_u64(tc, "moe_intermediate_size") or_return
	shared_ff := fitq_cfg_u64(tc, "shared_expert_intermediate_size") or_return
	ssm_conv := fitq_cfg_u64(tc, "linear_conv_kernel_dim") or_return
	ssm_state := fitq_cfg_u64(tc, "linear_key_head_dim") or_return
	ssm_group := fitq_cfg_u64(tc, "linear_num_key_heads") or_return
	ssm_rank := fitq_cfg_u64(tc, "linear_num_value_heads") or_return
	ssm_value_dim := fitq_cfg_u64(tc, "linear_value_head_dim") or_return
	if ssm_value_dim != 0 && ssm_rank > ~u64(0) / ssm_value_dim {
		return .Invalid_Argument
	}
	ssm_inner := ssm_rank * ssm_value_dim
	hc_count := fitq_cfg_u64(tc, "hc_count") or_return
	hc_low_rank := fitq_cfg_u64(tc, "hc_lowrank") or_return
	indexer_heads := fitq_cfg_u64(tc, "indexer_n_heads") or_return
	indexer_key_length := fitq_cfg_u64(tc, "indexer_head_dim") or_return
	indexer_top_k := fitq_cfg_u64(tc, "indexer_budget") or_return
	indexer_compress_ratio := fitq_cfg_u64(tc, "indexer_compress_ratio") or_return
	ngram_size := fitq_cfg_u64(tc, "ngram_size") or_return
	heads_per_ngram := fitq_cfg_u64(tc, "heads_per_ngram") or_return
	ple_conv_kernel := fitq_cfg_u64(tc, "ple_conv_kernel_size") or_return
	ple_embed_dim := fitq_cfg_u64(tc, "ple_embed_dim") or_return
	vocab_size := fitq_cfg_u64(tc, "vocab_size") or_return
	ple_eos := fitq_cfg_id(tc, "eos_token_id") or_return
	image_val, has_image := cfg_obj["image_token_id"]
	if !has_image {
		image_val, has_image = tc["image_token_id"]
	}
	if !has_image {
		return .Invalid_Argument
	}
	ple_image, image_ok := json_value_id(image_val)
	if !image_ok {
		return .Invalid_Argument
	}
	ngram_vocab_base := u64(10000000)
	if value, ok := json_obj_u64(tc, "ngram_vocab_size_base"); ok {
		ngram_vocab_base = value
	}
	seed := u64(1234)
	if value, ok := json_obj_u64(tc, "seed"); ok {
		seed = value
	}
	if ngram_size < 2 || heads_per_ngram == 0 || heads_per_ngram > 16 ||
	   ple_conv_kernel == 0 || ple_embed_dim == 0 || vocab_size == 0 ||
	   ngram_vocab_base == 0 || indexer_compress_ratio > u64(max(i32)) {
		return .Invalid_Argument
	}
	ngram_heads := (ngram_size - 1) * heads_per_ngram
	embedding_per_layer := ple_embed_dim / ngram_heads
	if ngram_heads == 0 || embedding_per_layer == 0 || ple_embed_dim % ngram_heads != 0 {
		return .Invalid_Argument
	}
	ple_layer_ids_arr, has_ple_ids := tc["ple_layer_ids"].(json.Array)
	if !has_ple_ids || len(ple_layer_ids_arr) == 0 {
		return .Invalid_Argument
	}
	ple_count := u64(len(ple_layer_ids_arr))
	if ple_count > u64(max(int)) / max(ngram_size, ngram_heads) {
		return .Invalid_Argument
	}
	ple_layers := make([]i32, int(ple_count), allocator)
	defer if err != .None {
		delete(ple_layers, allocator)
	}
	for value, index in ple_layer_ids_arr {
		layer_id, ok := json_val_u64(value)
		if !ok || layer_id == 0 || layer_id > num_hidden {
			return .Invalid_Argument
		}
		ple_layers[index] = i32(layer_id - 1)
	}

	trunk_types: json.Array
	has_trunk_types := false
	if arr, ok := tc["layer_types"].(json.Array); ok {
		trunk_types = arr
		has_trunk_types = true
	}
	mtp_types: json.Array
	has_mtp_types := false
	if mtp_obj, ok := tc["mtp"].(json.Object); ok {
		if arr, types_ok := mtp_obj["layer_types"].(json.Array); types_ok {
			mtp_types = arr
			has_mtp_types = true
		}
	}
	recurrent := make([]bool, int(block_count), allocator)
	ratios := make([]i32, int(block_count), allocator)
	defer if err != .None {
		delete(recurrent, allocator)
		delete(ratios, allocator)
	}
	for i in 0 ..< int(num_hidden) {
		full := full_interval > 0 && (u64(i) + 1) % full_interval == 0
		if has_trunk_types {
			if i >= len(trunk_types) {
				return .Invalid_Argument
			}
			layer_type, ok := trunk_types[i].(json.String)
			if !ok {
				return .Invalid_Argument
			}
			switch layer_type {
			case "full_attention":
				full = true
			case "linear_attention":
				full = false
			case:
				return .Invalid_Argument
			}
		}
		recurrent[i] = !full
		ratios[i] = full ? i32(indexer_compress_ratio) : 0
	}
	for i in 0 ..< int(mtp_layers) {
		full := true
		if has_mtp_types {
			if i >= len(mtp_types) {
				return .Invalid_Argument
			}
			layer_type, ok := mtp_types[i].(json.String)
			if !ok {
				return .Invalid_Argument
			}
			switch layer_type {
			case "full_attention":
				full = true
			case "linear_attention":
				full = false
			case:
				return .Invalid_Argument
			}
		}
		index := int(num_hidden) + i
		recurrent[index] = !full
		ratios[index] = full ? i32(indexer_compress_ratio) : 0
	}

	layer_multipliers := make([]u64, int(ple_count * ngram_size), allocator)
	head_offsets := make([]u64, int(ple_count * ngram_heads), allocator)
	head_vocab_sizes := make([]u64, int(ple_count * ngram_heads), allocator)
	defer if err != .None {
		delete(layer_multipliers, allocator)
		delete(head_offsets, allocator)
		delete(head_vocab_sizes, allocator)
	}
	splitmix_gamma :: u64(0x9E3779B97F4A7C15)
	prime_base := u64(1) << 63
	half_bound := max(prime_base - 1, u64(1))
	half_bound = (half_bound / vocab_size) / 2
	if half_bound == 0 {
		half_bound = 1
	}
	for layer_index in 0 ..< int(ple_count) {
		base_seed := seed + 10007 * u64(layer_index)
		for index in 0 ..< int(ngram_size) {
			value := base_seed + splitmix_gamma * u64(index + 1)
			layer_multipliers[layer_index * int(ngram_size) + index] =
				2 * (fitq_splitmix64(value) % half_bound) + 1
		}
	}
	prime := ngram_vocab_base - 1
	for layer_index in 0 ..< int(ple_count) {
		offset := u64(0)
		for head in 0 ..< int(ngram_heads) {
			prime = fitq_next_prime(prime)
			at := layer_index * int(ngram_heads) + head
			head_offsets[at] = offset
			head_vocab_sizes[at] = prime
			offset += prime
		}
	}

	fitq_append_u32_kv(kvs, arch, "block_count", block_count, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "context_length", context_length, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "embedding_length", embedding_length, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "attention.head_count", head_count, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "attention.head_count_kv", head_count_kv, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "attention.key_length", head_dim, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "attention.value_length", head_dim, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "attention.indexer.head_count", indexer_heads, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "attention.indexer.key_length", indexer_key_length, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "attention.indexer.top_k", indexer_top_k, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "full_attention_interval", full_interval, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "rope.dimension_count", rope_dim, allocator) or_return
	fitq_append_f32_kv(kvs, arch, "rope.freq_base", rope_theta, allocator)
	fitq_append_i32_array_kv(kvs, arch, "rope.dimension_sections", sections, allocator)
	sections = nil
	fitq_append_f32_kv(kvs, arch, "attention.layer_norm_rms_epsilon", rms_epsilon, allocator)
	fitq_append_u32_kv(kvs, arch, "expert_count", expert_count, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "expert_used_count", expert_used, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "expert_feed_forward_length", expert_ff, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "expert_shared_feed_forward_length", shared_ff, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "ssm.conv_kernel", ssm_conv, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "ssm.state_size", ssm_state, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "ssm.group_count", ssm_group, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "ssm.time_step_rank", ssm_rank, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "ssm.inner_size", ssm_inner, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "hyper_connection.count", hc_count, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "hyper_connection.low_rank", hc_low_rank, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "ple.ngram_size", ngram_size, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "ple.heads_per_ngram", heads_per_ngram, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "ple.conv_kernel", ple_conv_kernel, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "ple.eos_token_id", ple_eos, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "ple.image_token_id", ple_image, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "embedding_length_per_layer_input", embedding_per_layer, allocator) or_return
	fitq_append_u32_kv(kvs, arch, "nextn_predict_layers", mtp_layers, allocator) or_return
	fitq_append_i32_array_kv(kvs, arch, "ple.layers", ple_layers, allocator)
	ple_layers = nil
	fitq_append_u64_array_kv(kvs, arch, "ple.layer_multipliers", layer_multipliers, allocator)
	layer_multipliers = nil
	fitq_append_u64_array_kv(kvs, arch, "ple.head_offsets", head_offsets, allocator)
	head_offsets = nil
	fitq_append_u64_array_kv(kvs, arch, "ple.head_vocab_sizes", head_vocab_sizes, allocator)
	head_vocab_sizes = nil
	fitq_append_i32_array_kv(kvs, arch, "attention.compress_ratios", ratios, allocator)
	ratios = nil
	fitq_append_bool_array_kv(kvs, arch, "attention.recurrent_layers", recurrent, allocator)
	recurrent = nil
	return .None
}

@(private)
Fitq_Tiktoken_Entry :: struct {
	raw:  []u8,
	rank: int,
}

@(private)
Fitq_Token_Arrays :: struct {
	tokens: [dynamic]string,
	types:  [dynamic]i32,
	filled: [dynamic]bool,
}

@(private)
fitq_bytes_string :: proc(data: []u8) -> string {
	if len(data) == 0 {
		return ""
	}
	return strings.string_from_ptr(&data[0], len(data))
}

@(private)
fitq_gpt2_rune :: proc(byte: u8) -> rune {
	if (byte >= 0x21 && byte <= 0x7e) ||
	   (byte >= 0xa1 && byte <= 0xac) ||
	   byte >= 0xae {
		return rune(byte)
	}
	if byte <= 0x20 {
		return rune(0x100 + int(byte))
	}
	if byte >= 0x7f && byte <= 0xa0 {
		return rune(0x121 + int(byte) - 0x7f)
	}
	return rune(0x143)
}

@(private)
fitq_gpt2_encode :: proc(data: []u8, allocator: mem.Allocator) -> string {
	builder := strings.builder_make(allocator)
	defer strings.builder_destroy(&builder)
	for byte in data {
		strings.write_rune(&builder, fitq_gpt2_rune(byte))
	}
	return strings.clone(strings.to_string(builder), allocator)
}

@(private)
fitq_token_arrays_destroy :: proc(a: ^Fitq_Token_Arrays, allocator: mem.Allocator) {
	for token in a.tokens {
		if token != "" {
			delete(token, allocator)
		}
	}
	delete(a.tokens)
	delete(a.types)
	delete(a.filled)
	a^ = {}
}

@(private)
fitq_token_arrays_ensure :: proc(a: ^Fitq_Token_Arrays, needed: int, allocator: mem.Allocator) -> Error {
	if needed <= len(a.tokens) {
		return .None
	}
	old_len := len(a.tokens)
	if resize(&a.tokens, needed) != nil ||
	   resize(&a.types, needed) != nil ||
	   resize(&a.filled, needed) != nil {
		return .Out_Of_Memory
	}
	for index in old_len ..< needed {
		a.tokens[index] = ""
		a.types[index] = i32(5)
		a.filled[index] = false
	}
	return .None
}

@(private)
fitq_token_store_base_owned :: proc(
	a: ^Fitq_Token_Arrays,
	id: int,
	content: string,
	allocator: mem.Allocator,
) -> Error {
	if id < 0 {
		delete(content, allocator)
		return .Invalid_Argument
	}
	if err := fitq_token_arrays_ensure(a, id + 1, allocator); err != .None {
		delete(content, allocator)
		return err
	}
	if a.filled[id] {
		delete(content, allocator)
		return .Invalid_Argument
	}
	a.tokens[id] = content
	a.types[id] = i32(1)
	a.filled[id] = true
	return .None
}

@(private)
fitq_token_store_base :: proc(
	a: ^Fitq_Token_Arrays,
	id: int,
	content: string,
	allocator: mem.Allocator,
) -> Error {
	return fitq_token_store_base_owned(a, id, strings.clone(content, allocator), allocator)
}

@(private)
fitq_token_store_added :: proc(
	a: ^Fitq_Token_Arrays,
	id: int,
	content: string,
	allocator: mem.Allocator,
) -> Error {
	if id < 0 {
		return .Invalid_Argument
	}
	if err := fitq_token_arrays_ensure(a, id + 1, allocator); err != .None {
		return err
	}
	if a.filled[id] {
		if a.tokens[id] == content {
			return .None
		}
		return .Invalid_Argument
	}
	a.tokens[id] = strings.clone(content, allocator)
	a.types[id] = i32(3)
	a.filled[id] = true
	return .None
}

@(private)
fitq_tiktoken_entries_destroy :: proc(entries: []Fitq_Tiktoken_Entry, allocator: mem.Allocator) {
	for entry in entries {
		delete(entry.raw, allocator)
	}
}

@(private)
fitq_parse_tiktoken_entries :: proc(
	data: []u8,
	allocator: mem.Allocator,
) -> (entries: [dynamic]Fitq_Tiktoken_Entry, max_rank: int, max_len: int, err: Error) {
	entries = make([dynamic]Fitq_Tiktoken_Entry, allocator)
	defer if err != .None {
		fitq_tiktoken_entries_destroy(entries[:], allocator)
		delete(entries)
	}
	position := 0
	for position < len(data) {
		line_start := position
		for position < len(data) && data[position] != '\n' {
			position += 1
		}
		line_end := position
		if position < len(data) && data[position] == '\n' {
			position += 1
		}
		for line_end > line_start && (data[line_end - 1] == '\r' ||
		     data[line_end - 1] == ' ' || data[line_end - 1] == '\t') {
			line_end -= 1
		}
		if line_end == line_start {
			continue
		}
		line := data[line_start:line_end]
		split := 0
		for split < len(line) && line[split] != ' ' && line[split] != '\t' {
			split += 1
		}
		if split == 0 || split == len(line) {
			err = .Invalid_Argument
			return
		}
		b64 := fitq_bytes_string(line[:split])
		rank_text := strings.trim_space(fitq_bytes_string(line[split:]))
		rank, rank_ok := strconv.parse_int(rank_text)
		if !rank_ok || rank < 0 {
			err = .Invalid_Argument
			return
		}
		raw, decode_err := base64.decode(b64, base64.DEC_TABLE, allocator)
		if decode_err != nil {
			err = .Invalid_Argument
			return
		}
		append(&entries, Fitq_Tiktoken_Entry{raw = raw, rank = rank})
		max_rank = max(max_rank, rank)
		max_len = max(max_len, len(raw))
	}
	if len(entries) == 0 {
		err = .Invalid_Argument
	}
	return
}

@(private)
fitq_derive_merges :: proc(
	entries: []Fitq_Tiktoken_Entry,
	tokens: []string,
	rank_by_raw: map[string]int,
	max_len: int,
	allocator: mem.Allocator,
) -> (merges: [dynamic]string, err: Error) {
	merges = make([dynamic]string, allocator)
	starts := make([]int, max_len, allocator)
	ends := make([]int, max_len, allocator)
	defer {
		delete(starts, allocator)
		delete(ends, allocator)
	}
	for entry in entries {
		raw := entry.raw
		if len(raw) <= 1 {
			continue
		}
		part_count := len(raw)
		for index in 0 ..< part_count {
			starts[index] = index
			ends[index] = index + 1
		}
		last_left_start, last_left_end := 0, 0
		last_right_start, last_right_end := 0, 0
		for part_count > 1 {
			best := -1
			best_rank := u64(max(u32)) + 1
			for index in 0 ..< part_count - 1 {
				candidate := fitq_bytes_string(raw[starts[index]:ends[index + 1]])
				pair_rank, found := rank_by_raw[candidate]
				if found && u64(pair_rank) < best_rank {
					best = index
					best_rank = u64(pair_rank)
				}
			}
			if best < 0 {
				break
			}
			last_left_start = starts[best]
			last_left_end = ends[best]
			last_right_start = starts[best + 1]
			last_right_end = ends[best + 1]
			ends[best] = ends[best + 1]
			for index := best + 1; index < part_count - 1; index += 1 {
				starts[index] = starts[index + 1]
				ends[index] = ends[index + 1]
			}
			part_count -= 1
		}
		if part_count != 1 || last_right_end <= last_right_start {
			continue
		}
		left_raw := fitq_bytes_string(raw[last_left_start:last_left_end])
		right_raw := fitq_bytes_string(raw[last_right_start:last_right_end])
		left_rank, left_ok := rank_by_raw[left_raw]
		right_rank, right_ok := rank_by_raw[right_raw]
		if !left_ok || !right_ok ||
		   left_rank < 0 || left_rank >= len(tokens) ||
		   right_rank < 0 || right_rank >= len(tokens) {
			err = .Invalid_Argument
			return
		}
		append(&merges, fmt.aprintf("%s %s", tokens[left_rank], tokens[right_rank], allocator = allocator))
	}
	return
}

@(private)
fitq_tokenizer_from_tiktoken :: proc(
	path: string,
	initial_size: int,
	a: ^Fitq_Token_Arrays,
	allocator: mem.Allocator,
) -> (merges: [dynamic]string, err: Error) {
	file_data := read_file_bytes(path, allocator) or_return
	defer delete(file_data, allocator)
	entries, max_rank, max_len, parse_err := fitq_parse_tiktoken_entries(file_data, allocator)
	if parse_err != .None {
		return nil, parse_err
	}
	defer {
		fitq_tiktoken_entries_destroy(entries[:], allocator)
		delete(entries)
	}
	slice.sort_by(entries[:], proc(x, y: Fitq_Tiktoken_Entry) -> bool {
		return x.rank < y.rank
	})
	for entry, index in entries {
		if index > 0 && entry.rank == entries[index - 1].rank {
			return nil, .Invalid_Argument
		}
	}
	size := max(initial_size, max_rank + 1)
	if size <= 0 {
		size = 1
	}
	if err = fitq_token_arrays_ensure(a, size, allocator); err != .None {
		return
	}
	rank_by_raw := make(map[string]int, len(entries), allocator)
	defer delete(rank_by_raw)
	for entry in entries {
		encoded := fitq_gpt2_encode(entry.raw, allocator)
		if store_err := fitq_token_store_base_owned(a, entry.rank, encoded, allocator); store_err != .None {
			return nil, store_err
		}
		key := fitq_bytes_string(entry.raw)
		if _, exists := rank_by_raw[key]; !exists {
			rank_by_raw[key] = entry.rank
		}
	}
	merges, err = fitq_derive_merges(entries[:], a.tokens[:], rank_by_raw, max_len, allocator)
	return
}

@(private)
fitq_tokenizer_from_json :: proc(
	path: string,
	initial_size: int,
	a: ^Fitq_Token_Arrays,
	allocator: mem.Allocator,
) -> (merges: [dynamic]string, err: Error) {
	file_data := read_file_bytes(path, allocator) or_return
	defer delete(file_data, allocator)
	root, parse_err := json.parse(file_data, allocator = allocator)
	if parse_err != nil {
		return nil, .Invalid_Argument
	}
	defer json.destroy_value(root, allocator)
	root_obj, root_ok := root.(json.Object)
	if !root_ok {
		return nil, .Invalid_Argument
	}
	model, model_ok := root_obj["model"].(json.Object)
	if !model_ok {
		return nil, .Invalid_Argument
	}
	vocab, vocab_ok := model["vocab"].(json.Object)
	if !vocab_ok {
		return nil, .Invalid_Argument
	}
	merges = make([dynamic]string, allocator)
	merges_arr, merges_ok := model["merges"].(json.Array)
	if !merges_ok {
		err = .Invalid_Argument
		return
	}
	for merge_val in merges_arr {
		merge, is_string := merge_val.(json.String)
		if !is_string {
			err = .Invalid_Argument
			return
		}
		append(&merges, strings.clone(string(merge), allocator))
	}
	if err = fitq_token_arrays_ensure(a, max(initial_size, 1), allocator); err != .None {
		return
	}
	for token, id_val in vocab {
		id, id_ok := json_val_u64(id_val)
		if !id_ok || id > u64(max(int)) {
			err = .Invalid_Argument
			return
		}
		if store_err := fitq_token_store_base(a, int(id), token, allocator); store_err != .None {
			err = store_err
			return
		}
	}
	if added_arr, has_added := root_obj["added_tokens"].(json.Array); has_added {
		for item in added_arr {
			added, item_ok := item.(json.Object)
			if !item_ok {
				err = .Invalid_Argument
				return
			}
			id, id_ok := json_obj_u64(added, "id")
			content, content_ok := json_obj_string(added, "content")
			if !id_ok || !content_ok || id > u64(max(int)) {
				err = .Invalid_Argument
				return
			}
			if store_err := fitq_token_store_added(a, int(id), content, allocator); store_err != .None {
				err = store_err
				return
			}
		}
	}
	return
}

@(private)
fitq_token_config_string :: proc(value: json.Value) -> (string, bool) {
	#partial switch v in value {
	case json.String:
		return string(v), true
	case json.Object:
		return json_obj_string(v, "content")
	}
	return "", false
}

@(private)
fitq_find_token_id :: proc(tokens: []string, content: string) -> (int, bool) {
	for token, index in tokens {
		if token == content {
			return index, true
		}
	}
	return 0, false
}

@(private)
fitq_qwen4_tokenizer_kvs :: proc(
	kvs: ^[dynamic]Write_KV,
	model_dir: string,
	vocab_size: u64,
	allocator: mem.Allocator,
) -> (err: Error) {
	tokenizer_json_path, _ := filepath.join([]string{model_dir, "tokenizer.json"}, allocator)
	defer delete(tokenizer_json_path, allocator)
	tiktoken_path, _ := filepath.join([]string{model_dir, "tiktoken.model"}, allocator)
	defer delete(tiktoken_path, allocator)
	tokenizer_config_path, _ := filepath.join([]string{model_dir, "tokenizer_config.json"}, allocator)
	defer delete(tokenizer_config_path, allocator)

	has_tokenizer_json := os.exists(tokenizer_json_path)
	has_tiktoken := os.exists(tiktoken_path)
	if !has_tokenizer_json && !has_tiktoken {
		return .None
	}

	tok_cfg_obj: json.Object
	tok_cfg_val: json.Value
	tok_cfg_data: []u8
	has_tok_cfg := false
	if os.exists(tokenizer_config_path) {
		tok_cfg_data = read_file_bytes(tokenizer_config_path, allocator) or_return
		cfg_val, cfg_parse_err := json.parse(tok_cfg_data, allocator = allocator)
		if cfg_parse_err != nil {
			delete(tok_cfg_data, allocator)
			return .Invalid_Argument
		}
		tok_cfg_val = cfg_val
		if obj, ok := cfg_val.(json.Object); ok {
			tok_cfg_obj = obj
			has_tok_cfg = true
		} else {
			delete(tok_cfg_data, allocator)
			json.destroy_value(cfg_val, allocator)
			return .Invalid_Argument
		}
	}
	defer if has_tok_cfg {
		delete(tok_cfg_data, allocator)
		json.destroy_value(tok_cfg_val, allocator)
	}

	tokens := Fitq_Token_Arrays{
		tokens = make([dynamic]string, allocator),
		types  = make([dynamic]i32, allocator),
		filled = make([dynamic]bool, allocator),
	}
	initial_size := int(max(vocab_size, u64(1)))
	if err = fitq_token_arrays_ensure(&tokens, initial_size, allocator); err != .None {
		return
	}
	merges: [dynamic]string
	defer if err != .None {
		fitq_token_arrays_destroy(&tokens, allocator)
		for merge in merges {
			delete(merge, allocator)
		}
		delete(merges)
	}
	if has_tokenizer_json {
		merges, err = fitq_tokenizer_from_json(tokenizer_json_path, initial_size, &tokens, allocator)
	} else {
		merges, err = fitq_tokenizer_from_tiktoken(tiktoken_path, initial_size, &tokens, allocator)
	}
	if err != .None {
		return
	}
	if has_tok_cfg {
		if decoder, has_decoder := tok_cfg_obj["added_tokens_decoder"].(json.Object); has_decoder {
			for id_text, token_val in decoder {
				id, id_ok := strconv.parse_int(id_text)
				content, content_ok := fitq_token_config_string(token_val)
				if !id_ok || id < 0 || !content_ok {
					return .Invalid_Argument
				}
				if store_err := fitq_token_store_added(&tokens, id, content, allocator); store_err != .None {
					return store_err
				}
			}
		}
	}
	for index in 0 ..< len(tokens.tokens) {
		if !tokens.filled[index] {
			tokens.tokens[index] = fmt.aprintf("[PAD%d]", index, allocator = allocator)
		}
	}

	eos_id := 0
	has_eos := false
	padding_id := 0
	has_padding := false
	bos_id := 0
	has_bos := false
	add_bos := false
	add_eos := false
	chat_template := ""
	has_chat_template := false
	if has_tok_cfg {
		if value, present := tok_cfg_obj["eos_token"]; present {
			if _, is_null := value.(json.Null); !is_null {
				content, content_ok := fitq_token_config_string(value)
				if !content_ok {
					return .Invalid_Argument
				}
				found_id, found := fitq_find_token_id(tokens.tokens[:], content)
				if !found {
					return .Invalid_Argument
				}
				eos_id = found_id
				has_eos = true
			}
		}
		if value, present := tok_cfg_obj["pad_token"]; present {
			if _, is_null := value.(json.Null); !is_null {
				content, content_ok := fitq_token_config_string(value)
				if !content_ok {
					return .Invalid_Argument
				}
				found_id, found := fitq_find_token_id(tokens.tokens[:], content)
				if !found {
					return .Invalid_Argument
				}
				padding_id = found_id
				has_padding = true
			}
		}
		if value, present := tok_cfg_obj["bos_token"]; present {
			if _, is_null := value.(json.Null); !is_null {
				content, content_ok := fitq_token_config_string(value)
				if !content_ok {
					return .Invalid_Argument
				}
				found_id, found := fitq_find_token_id(tokens.tokens[:], content)
				if !found {
					return .Invalid_Argument
				}
				bos_id = found_id
				has_bos = true
			}
		}
		if value, present := json_obj_bool(tok_cfg_obj, "add_bos_token"); present {
			add_bos = value
		}
		if value, present := json_obj_bool(tok_cfg_obj, "add_eos_token"); present {
			add_eos = value
		}
		if value, present := json_obj_string(tok_cfg_obj, "chat_template"); present {
			chat_template = value
			has_chat_template = true
		}
	}

	append(kvs, Write_KV{
		key   = strings.clone("tokenizer.ggml.model", allocator),
		value = strings.clone("gpt2", allocator),
	})
	append(kvs, Write_KV{
		key   = strings.clone("tokenizer.ggml.pre", allocator),
		value = strings.clone("qwen4", allocator),
	})
	final_tokens := make([]string, len(tokens.tokens), allocator)
	copy(final_tokens, tokens.tokens[:])
	final_types := make([]i32, len(tokens.types), allocator)
	copy(final_types, tokens.types[:])
	final_merges := make([]string, len(merges), allocator)
	copy(final_merges, merges[:])
	delete(tokens.tokens)
	delete(tokens.types)
	delete(tokens.filled)
	delete(merges)
	tokens = {}
	merges = nil
	append(kvs, Write_KV{
		key   = strings.clone("tokenizer.ggml.tokens", allocator),
		value = Array{elem = .String, count = u64(len(final_tokens)), data = final_tokens},
	})
	append(kvs, Write_KV{
		key   = strings.clone("tokenizer.ggml.token_type", allocator),
		value = Array{elem = .I32, count = u64(len(final_types)), data = final_types},
	})
	append(kvs, Write_KV{
		key   = strings.clone("tokenizer.ggml.merges", allocator),
		value = Array{elem = .String, count = u64(len(final_merges)), data = final_merges},
	})

	if has_eos {
		if u64(eos_id) > u64(max(u32)) {
			return .Invalid_Argument
		}
		append(kvs, Write_KV{
			key   = strings.clone("tokenizer.ggml.eos_token_id", allocator),
			value = u32(eos_id),
		})
	}
	if has_padding {
		if u64(padding_id) > u64(max(u32)) {
			return .Invalid_Argument
		}
		append(kvs, Write_KV{
			key   = strings.clone("tokenizer.ggml.padding_token_id", allocator),
			value = u32(padding_id),
		})
	}
	if has_bos {
		if u64(bos_id) > u64(max(u32)) {
			return .Invalid_Argument
		}
		append(kvs, Write_KV{
			key   = strings.clone("tokenizer.ggml.bos_token_id", allocator),
			value = u32(bos_id),
		})
	}
	append(kvs, Write_KV{
		key   = strings.clone("tokenizer.ggml.add_bos_token", allocator),
		value = add_bos,
	})
	append(kvs, Write_KV{
		key   = strings.clone("tokenizer.ggml.add_eos_token", allocator),
		value = add_eos,
	})
	if has_chat_template {
		append(kvs, Write_KV{
			key   = strings.clone("tokenizer.chat_template", allocator),
			value = strings.clone(chat_template, allocator),
		})
	}
	return .None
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

	manifest_val, manifest_parse_err := json.parse(manifest_raw, parse_integers = true, allocator = allocator)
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
	has_tables, has_offset_binary, manifest_err := fitq_manifest_validate(manifest_obj)
	if manifest_err != .None {
		return {}, manifest_err
	}

	shard_names := collect_shard_names(model_dir, manifest_obj, allocator) or_return
	defer {
		for s in shard_names {
			delete(s, allocator)
		}
		delete(shard_names)
	}
	part_roles := make(map[string]string, allocator)
	defer delete(part_roles)
	shard_has_records := make([]bool, len(shard_names), allocator)
	shard_required := make([]bool, len(shard_names), allocator)
	defer delete(shard_has_records)
	defer delete(shard_required)
	if tensors_obj, has_tensors := manifest_obj["tensors"].(json.Object); has_tensors {
		for _, record_val in tensors_obj {
			record, is_object := record_val.(json.Object)
			if !is_object {
				return {}, .Invalid_Argument
			}
			role, _ := json_obj_string(record, "role")
			if shard_val, has_shard := json_obj_u64(record, "shard"); has_shard &&
			   shard_val < u64(len(shard_names)) {
				shard_index := int(shard_val)
				shard_has_records[shard_index] = true
				skippable := (opts.skip_tables && role == "table") ||
				             (opts.skip_vision && role == "vision")
				if !skippable {
					shard_required[shard_index] = true
				}
			}
			if parts, has_parts := record["parts"].(json.Object); has_parts {
				for _, part_val in parts {
					if part_name, is_string := part_val.(json.String); is_string {
						part_roles[string(part_name)] = role
					}
				}
			}
		}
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
			required := !opts.skip_tables && !opts.skip_vision
			if (opts.skip_tables || opts.skip_vision) &&
			   sidx < len(shard_has_records) && shard_has_records[sidx] {
				required = shard_required[sidx]
			}
			if !required {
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
			role := ""
			if value, found := part_roles[key]; found {
				role = value
			}
			if key == "__metadata__" || fitq_should_skip_tensor(key, role, opts) {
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

	is_qwen4 := false
	vocab_size := u64(0)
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
						if strings.has_prefix(mt, "qwen4") {
							arch = strings.clone("qwen4exp", allocator)
							is_qwen4 = true
						} else {
							arch = strings.clone(mt, allocator)
						}
					}
					append(&kvs, Write_KV{key = strings.clone("general.architecture", allocator), value = strings.clone(arch, allocator)})
					append(&kvs, Write_KV{key = strings.clone("general.name", allocator), value = strings.clone(model_name, allocator)})
					append(&kvs, Write_KV{key = strings.clone("general.alignment", allocator), value = alignment})
					if is_qwen4 {
						tc := cfg_obj
						if sub, ok := cfg_obj["text_config"].(json.Object); ok {
							tc = sub
						}
						if value, ok := json_obj_u64(tc, "vocab_size"); ok {
							vocab_size = value
						}
						if cfg_kv_err := fitq_qwen4_config_kvs(&kvs, arch, cfg_obj, allocator); cfg_kv_err != .None {
							return {}, cfg_kv_err
						}
					} else {
						append_text_config_kvs(&kvs, arch, cfg_obj, allocator)
					}
				}
			}
		}
	}
	if len(kvs) == 0 {
		append(&kvs, Write_KV{key = strings.clone("general.architecture", allocator), value = strings.clone(arch, allocator)})
		append(&kvs, Write_KV{key = strings.clone("general.name", allocator), value = strings.clone(model_name, allocator)})
		append(&kvs, Write_KV{key = strings.clone("general.alignment", allocator), value = alignment})
	}
	if is_qwen4 {
		if tok_err := fitq_qwen4_tokenizer_kvs(&kvs, model_dir, vocab_size, allocator); tok_err != .None {
			return {}, tok_err
		}
	}

	append(&kvs, Write_KV{key = strings.clone("fitq.format", allocator), value = strings.clone(fmt_str, allocator)})
	append(&kvs, Write_KV{key = strings.clone("fitq.version", allocator), value = u32(ver_u64)})
	append(&kvs, Write_KV{key = strings.clone("fitq.tile_order", allocator), value = strings.clone(tile_order, allocator)})
	if meta_obj, has_meta := manifest_obj["meta"].(json.Object); has_meta {
		if a8, has_a8 := json_obj_u64(meta_obj, "a8_block_size"); has_a8 && a8 <= u64(max(u32)) {
			append(&kvs, Write_KV{key = strings.clone("fitq.a8_block_size", allocator), value = u32(a8)})
		}
	}
	if has_offset_binary {
		append(&kvs, Write_KV{
			key   = strings.clone("fitq.u8_encoding", allocator),
			value = strings.clone("offset_binary_u8_minus_128", allocator),
		})
	}
	needs_ngram := opts.skip_tables && has_tables
	if needs_ngram {
		total_tensors := len(planned) + 1
		if u64(total_tensors) > u64(max(i32)) {
			return {}, .Invalid_Argument
		}
		append(&kvs, Write_KV{key = strings.clone("split.no", allocator), value = u16(0)})
		append(&kvs, Write_KV{key = strings.clone("split.count", allocator), value = u16(2)})
		append(&kvs, Write_KV{key = strings.clone("split.tensors.count", allocator), value = i32(total_tensors)})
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
		needs_ngram   = needs_ngram,
	}, .None
}
