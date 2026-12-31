package model

import "core:fmt"
import "core:mem"
import "core:slice"
import "core:strings"
import gguf "../gguf"
import tensor "../tensor"
import tracy "../tracy"

// QWEN4_ARCHITECTURE_PREFIX is the family prefix of the `general.architecture`
// value these loaders accept. The concrete architecture tag is a Qwen4 release
// name, so the loader matches the family instead of one spike value.
QWEN4_ARCHITECTURE_PREFIX :: "qwen"

// QWEN4_TENSOR_COUNT is the number of tensors the observed two shard Qwen4
// model stores: 911 in shard 0 and the cold PLE table in shard 1.
QWEN4_TENSOR_COUNT :: 912

// QWEN4_TENSOR_COUNT_NO_MTP is the tensor count when `nextn_predict_layers == 0`
// (the 30-tensor MTP block `blk.40` is absent).
QWEN4_TENSOR_COUNT_NO_MTP :: 882

// QWEN4_TRUNK_BLOCK_COUNT is the trunk layer count. `blk.40` is the MTP block
// and is not part of the trunk.
QWEN4_TRUNK_BLOCK_COUNT :: 40

// QWEN4_PLE_TABLE_NAME is the per-layer embedding table. It is 18 GiB of
// IQ4_NL rows, lives in shard 1, and is never mapped: the L3 cache reads it.
QWEN4_PLE_TABLE_NAME :: "per_layer_token_embd.weight"

// QWEN4_PLE_ROW_BYTES is `128 IQ4_NL` values, i.e. `128 / 32 * 18` bytes.
QWEN4_PLE_ROW_BYTES :: 72

// QWEN4_MAX_TENSOR_DIMS is the deepest rank a Qwen4 weight may have. The routed
// expert tensors are the only rank 3 entries.
QWEN4_MAX_TENSOR_DIMS :: 3

// QWEN4_TENSOR_NAME_BYTES bounds the stack buffer used to format metadata keys
// and per-layer tensor names, so a malformed layer index never allocates.
QWEN4_TENSOR_NAME_BYTES :: 256

// Qwen4_Error is the closed set of failures from parsing a Qwen4 config or
// loading its weights. `None` means success.
Qwen4_Error :: enum {
	None,
	Out_Of_Memory,
	Unsupported_Architecture,
	Missing_Metadata,
	Invalid_Metadata,
	Missing_Tensor,
	Invalid_Tensor_Shape,
	Invalid_Tensor_Type,
	Unmapped_Tensor,
	Unexpected_Tensor_Count,
	Invalid_Cold_Tensor,
	Invalid_Argument,
}

// qwen4_error_string names a failure for diagnostics and CLI output.
qwen4_error_string :: proc(err: Qwen4_Error) -> string {
	switch err {
	case .None:
		return "no error"
	case .Out_Of_Memory:
		return "out of memory"
	case .Unsupported_Architecture:
		return "unsupported architecture"
	case .Missing_Metadata:
		return "missing metadata"
	case .Invalid_Metadata:
		return "invalid metadata"
	case .Missing_Tensor:
		return "missing tensor"
	case .Invalid_Tensor_Shape:
		return "invalid tensor shape"
	case .Invalid_Tensor_Type:
		return "invalid tensor type"
	case .Unmapped_Tensor:
		return "tensor not mapped"
	case .Unexpected_Tensor_Count:
		return "unexpected tensor count"
	case .Invalid_Cold_Tensor:
		return "invalid cold tensor"
	case .Invalid_Argument:
		return "invalid argument"
	}
	return "unknown error"
}

// Qwen4_Mtp_Mode selects whether the loader keeps the MTP block's tensor views.
// The block is always validated, so a skipped block can never hide a corrupt
// file; skipping only drops the views.
Qwen4_Mtp_Mode :: enum {
	// Validate keeps the MTP views in `Qwen4_Weights.mtp`.
	Validate,
	// Skip validates the MTP tensors and discards them.
	Skip,
}

// Qwen4_Load_Options tunes what the loader retains.
Qwen4_Load_Options :: struct {
	mtp: Qwen4_Mtp_Mode,
	cold_experts: bool,
}

@(private)
Qwen4_Load_State :: struct {
	count: int,
	mappings: [][]u8,
}

// Qwen4_Ple_Config is the per-layer embedding geometry. Every slice is owned by
// whoever parsed the config: `qwen4_config_destroy` releases them, and copies
// stored in `Qwen4_Weights` share them, so they must outlive every copy.
//
// `head_offsets` and `head_vocab_sizes` are parallel: hash head `h` owns rows
// `[head_offsets[h], head_offsets[h] + head_vocab_sizes[h])` of the table.
Qwen4_Ple_Config :: struct {
	layers:            []i32,
	ngram_size:        int,
	heads_per_ngram:   int,
	conv_kernel:       int,
	eos_token_id:      int,
	image_token_id:    int,
	embedding_length:  int,
	layer_multipliers: []u64,
	head_offsets:      []u64,
	head_vocab_sizes:  []u64,
}

// Qwen4_Hadamard_Sign_Mode selects where explicit Rademacher signs are applied
// around the normalized Sylvester-Walsh-Hadamard transform.
Qwen4_Hadamard_Sign_Mode :: enum u8 {
	Identity,
	Explicit,
	Explicit_Post,
}

// Qwen4_Hadamard_Signs holds the {-1.0, +1.0} sign vector for one input width.
Qwen4_Hadamard_Signs :: struct {
	width:  int,
	values: []f32,
}

// Qwen4_Hadamard stores parsed `prism.hadamard.*` activation-rotation metadata
// and per-layer flags for routed MoE projections.
Qwen4_Hadamard :: struct {
	enabled:       bool,
	block_size:    int,
	sign_mode:     Qwen4_Hadamard_Sign_Mode,
	signs:         []Qwen4_Hadamard_Signs,
	hadamard_gate: []bool,
	hadamard_up:   []bool,
	hadamard_down: []bool,
}

qwen4_hadamard_sign_mode_u32 :: proc "contextless" (h: ^Qwen4_Hadamard) -> u32 {
	if h == nil {
		return 0
	}
	switch h.sign_mode {
	case .Identity:
		return 0
	case .Explicit:
		return 1
	case .Explicit_Post:
		return 2
	}
	return 0
}

qwen4_hadamard_signs :: proc "contextless" (h: ^Qwen4_Hadamard, width: int) -> ([]f32, bool) {
	if h == nil || !h.enabled || h.sign_mode == .Identity {
		return nil, true
	}
	for entry in h.signs {
		if entry.width == width {
			return entry.values, true
		}
	}
	return nil, false
}

qwen4_hadamard_layer_gate :: proc "contextless" (h: ^Qwen4_Hadamard, layer: int) -> bool {
	return h != nil && h.enabled && layer >= 0 && layer < len(h.hadamard_gate) && h.hadamard_gate[layer]
}

qwen4_hadamard_layer_up :: proc "contextless" (h: ^Qwen4_Hadamard, layer: int) -> bool {
	return h != nil && h.enabled && layer >= 0 && layer < len(h.hadamard_up) && h.hadamard_up[layer]
}

qwen4_hadamard_layer_gate_up :: proc "contextless" (h: ^Qwen4_Hadamard, layer: int) -> bool {
	return qwen4_hadamard_layer_gate(h, layer) || qwen4_hadamard_layer_up(h, layer)
}

qwen4_hadamard_layer_down :: proc "contextless" (h: ^Qwen4_Hadamard, layer: int) -> bool {
	return h != nil && h.enabled && layer >= 0 && layer < len(h.hadamard_down) && h.hadamard_down[layer]
}

qwen4_hadamard_any_down :: proc "contextless" (h: ^Qwen4_Hadamard) -> bool {
	if h == nil || !h.enabled {
		return false
	}
	for flag in h.hadamard_down {
		if flag {
			return true
		}
	}
	return false
}

qwen4_hadamard_destroy :: proc(
	h: ^Qwen4_Hadamard,
	allocator := context.allocator,
	loc := #caller_location,
) {
	if h == nil {
		return
	}
	for entry in h.signs {
		delete(entry.values, allocator, loc)
	}
	delete(h.signs, allocator, loc)
	delete(h.hadamard_gate, allocator, loc)
	delete(h.hadamard_up, allocator, loc)
	delete(h.hadamard_down, allocator, loc)
	h^ = {}
}

// Qwen4_Config is the model geometry read from GGUF metadata.
//
// The zero value is valid and describes a model with no layers. The owned
// slices are listed on `Qwen4_Ple_Config` plus `recurrent_layers`,
// `compress_ratios`, and `hadamard`, with per-block arrays covering
// `block_count` (including the MTP block when present).
Qwen4_Config :: struct {
	block_count:              int,
	trunk_block_count:        int,
	nextn_predict_layers:     int,
	context_length:           int,
	embedding_length:         int,
	head_count:               int,
	head_count_kv:            int,
	key_length:               int,
	value_length:             int,
	rope_dim:                 int,
	rope_sections:            [4]int,
	rope_freq_base:           f32,
	rms_epsilon:              f32,
	expert_count:             int,
	expert_used_count:        int,
	expert_ff_len:            int,
	shared_ff_len:            int,
	ssm_conv_kernel:          int,
	ssm_state_size:           int,
	ssm_group_count:          int,
	ssm_time_step_rank:       int,
	ssm_inner_size:           int,
	recurrent_layers:         []bool,
	compress_ratios:          []i32,
	hc_count:                 int,
	hc_low_rank:              int,
	indexer_head_count:       int,
	indexer_key_length:       int,
	indexer_top_k:            int,
	ple:                      Qwen4_Ple_Config,
	full_attention_interval:  int,
	vocab_size:               int,
	hadamard:                 Qwen4_Hadamard,
}

// Qwen4_Block_Kind classifies a block by how it mixes tokens.
Qwen4_Block_Kind :: enum {
	// Recurrent is a Gated DeltaNet block: `attn_qkv_gate`, the SSM tensors and
	// a working conv history.
	Recurrent,
	// Full_Attention attends over the whole context and carries the QSA indexer.
	Full_Attention,
	// Mtp is the speculative `blk.40` block: full attention plus the `nextn`
	// head projections.
	Mtp,
}

// Cold_Tensor_Ref names a tensor this model never maps: the whole payload stays
// on disk and rows are read through `gguf.read_tensor_range` by `PLE_Cold_Cache`.
//
// `info` and `file` are borrowed, so the `gguf.File` must outlive the ref.
Cold_Tensor_Ref :: struct {
	file:      ^gguf.File,
	info:      ^gguf.Tensor,
	dtype:     tensor.DType,
	cols:      int,
	n_rows:    int,
	row_bytes: int,
}

// cold_tensor_ref_bytes is the encoded size of the whole cold tensor.
cold_tensor_ref_bytes :: proc(ref: Cold_Tensor_Ref) -> u64 {
	if ref.info == nil {
		return 0
	}
	return ref.info.nbytes
}

// Qwen4_Block_Weights holds every tensor of one block.
//
// View groups a block does not use stay empty: a recurrent block has no
// attention or indexer views, a full-attention block has no SSM views, and the
// six PLE views exist only on `blk.1`. Every view borrows the shard mapping and
// stays valid for as long as the `gguf.File` stays open.
Qwen4_Block_Weights :: struct {
	kind: Qwen4_Block_Kind,

	ffn_gate_inp:       Tensor_View,
	ffn_gate_inp_shexp: Tensor_View,
	ffn_gate_exps:      Tensor_View,
	ffn_up_exps:        Tensor_View,
	ffn_down_exps:      Tensor_View,
	cold_experts:       [3]Cold_Expert_Ref,
	ffn_gate_shexp:     Tensor_View,
	ffn_up_shexp:       Tensor_View,
	ffn_down_shexp:     Tensor_View,

	hc_attn_norm:        Tensor_View,
	hc_attn_down_inject: Tensor_View,
	hc_attn_up:          Tensor_View,
	hc_ffn_norm:         Tensor_View,
	hc_ffn_down_inject:  Tensor_View,
	hc_ffn_up:           Tensor_View,

	// Recurrent Gated DeltaNet.
	attn_qkv_gate:  Tensor_View,
	ssm_a:          Tensor_View,
	ssm_beta_alpha: Tensor_View,
	ssm_conv1d:     Tensor_View,
	ssm_dt_bias:    Tensor_View,
	ssm_norm:       Tensor_View,
	ssm_out:        Tensor_View,

	// Full attention and QSA indexer.
	attn_q:          Tensor_View,
	attn_k:          Tensor_View,
	attn_v:          Tensor_View,
	attn_output:     Tensor_View,
	attn_q_norm:     Tensor_View,
	attn_k_norm:     Tensor_View,
	indexer_q_proj:  Tensor_View,
	indexer_q_norm:  Tensor_View,
	indexer_k_proj:  Tensor_View,
	indexer_k_norm:  Tensor_View,

	// Per-layer embedding projections, present only on blocks listed in
	// `ple.layers`.
	ple_key:        Tensor_View,
	ple_value:      Tensor_View,
	ple_conv1d:     Tensor_View,
	ple_norm_key:   Tensor_View,
	ple_norm_query: Tensor_View,
	ple_norm_conv:  Tensor_View,

	// MTP head projections, present only on the last block.
	nextn_enorm:        Tensor_View,
	nextn_hnorm:        Tensor_View,
	nextn_eh_proj:      Tensor_View,
	nextn_hc_head_norm: Tensor_View,
	nextn_hc_head_down: Tensor_View,
	nextn_hc_head_up:   Tensor_View,

	// Per-layer FITQ 2.0 quantized weight references (nil for standard GGUF).
	fitq_experts:        []Fitq_Expert_Pair,
	fitq_ffn_gate_shexp: ^Fitq_Entry,
	fitq_ffn_up_shexp:   ^Fitq_Entry,
	fitq_ffn_down_shexp: ^Fitq_Entry,
	hc_attn_down:        Tensor_View,
	hc_attn_inject:      Tensor_View,
	hc_ffn_down:         Tensor_View,
	hc_ffn_inject:       Tensor_View,
	fitq_hc_attn_down:   ^Fitq_Entry,
	fitq_hc_attn_up:     ^Fitq_Entry,
	fitq_hc_ffn_down:    ^Fitq_Entry,
	fitq_hc_ffn_up:      ^Fitq_Entry,
	fitq_attn_qkv:       ^Fitq_Entry,
	fitq_attn_z:         ^Fitq_Entry,
	fitq_ssm_out:        ^Fitq_Entry,
	fitq_attn_q:         ^Fitq_Entry,
	fitq_attn_k:         ^Fitq_Entry,
	fitq_attn_v:         ^Fitq_Entry,
	fitq_attn_output:    ^Fitq_Entry,
	fitq_indexer_qk:     ^Fitq_Entry,
	fitq_ple_key:        ^Fitq_Entry,
	fitq_ple_value:      ^Fitq_Entry,

	has_ple:  bool,
	has_mtp:  bool,
}

// Qwen4_Weights is the full split-GGUF weight map: the config, the trunk blocks,
// the optional MTP block, the global tensors and the cold PLE table reference.
//
// Every `Tensor_View` borrows `file`, which must therefore stay open (and
// mapped, for the tensor views) for the lifetime of the weights. The cold PLE
// table is the exception: it is only a reference and reads go through
// `PLE_Cold_Cache`, so its shard may and should stay cold.
//
// `blocks`, `cfg` slices and the MTP views are the only state owned here;
// `qwen4_weights_destroy` releases them and never touches the file.
Qwen4_Weights :: struct {
	dense_mappings: [][]u8,
	allocator:      mem.Allocator,
	cfg:            Qwen4_Config,
	file:           ^gguf.File,
	blocks:         []Qwen4_Block_Weights,
	mtp:            Qwen4_Block_Weights,
	token_embd:     Tensor_View,
	output:         Tensor_View,
	output_hc_norm: Tensor_View,
	output_hc_down: Tensor_View,
	output_hc_up:   Tensor_View,
	ple_table:      Cold_Tensor_Ref,
	tensor_count:   int,
	mtp_loaded:     bool,
	// lora is the active adapter borrowed by the session, never owned here.
	lora:           ^LoRA_Adapter,
	// FITQ 2.0 state (active when is_fitq is true).
	is_fitq:        bool,
	fitq:           Fitq_Index,
	fitq_token_embd: ^Fitq_Entry,
	fitq_output:     ^Fitq_Entry,
	fitq_owned_f32: [dynamic][]f32,
}

// Dtype families a Qwen4 tensor may use. The observed UD-Q4_K_S file picks one
// member per tensor; wider files pick others, so families are accepted and the
// concrete dtype stays visible on the view.
@(rodata)
QWEN4_F32_DTYPES := [1]tensor.DType{.F32}

QWEN4_PROJECTION_DTYPES := qwen4_projection_dtypes()

@(private)
qwen4_matrix_dtype :: proc "contextless" (dtype: tensor.DType) -> bool {
	return dtype != .I32 && dtype != .U32
}

@(private)
qwen4_projection_dtypes :: proc "contextless" () -> (types: [len(tensor.DType)-2]tensor.DType) {
	count := 0
	for dtype in tensor.DType {
		if qwen4_matrix_dtype(dtype) {
			types[count] = dtype
			count += 1
		}
	}
	return
}

// qwen4_config_from_file parses every geometry key of a Qwen4 GGUF.
//
// The result owns its per-layer and PLE slices; release them with
// `qwen4_config_destroy`. On failure the zero config is returned and anything
// already allocated is released.
qwen4_config_from_file :: proc(
	file: ^gguf.File,
	allocator := context.allocator,
	loc := #caller_location,
) -> (
	cfg: Qwen4_Config,
	err: Qwen4_Error,
) {
	if file == nil {
		return {}, .Missing_Metadata
	}
	architecture, found := gguf.get_string(file, "general.architecture")
	if !found {
		return {}, .Missing_Metadata
	}
	if !strings.has_prefix(architecture, QWEN4_ARCHITECTURE_PREFIX) {
		return {}, .Unsupported_Architecture
	}

	built: Qwen4_Config
	defer if err != .None {
		qwen4_config_destroy(&built, allocator, loc)
	}

	key: [QWEN4_TENSOR_NAME_BYTES]u8

	ints := []struct {
		suffix: string,
		field:  ^int,
	}{
		{"block_count", &built.block_count},
		{"context_length", &built.context_length},
		{"embedding_length", &built.embedding_length},
		{"embedding_length_per_layer_input", &built.ple.embedding_length},
		{"attention.head_count", &built.head_count},
		{"attention.head_count_kv", &built.head_count_kv},
		{"attention.key_length", &built.key_length},
		{"attention.value_length", &built.value_length},
		{"attention.indexer.head_count", &built.indexer_head_count},
		{"attention.indexer.key_length", &built.indexer_key_length},
		{"attention.indexer.top_k", &built.indexer_top_k},
		{"full_attention_interval", &built.full_attention_interval},
		{"rope.dimension_count", &built.rope_dim},
		{"expert_count", &built.expert_count},
		{"expert_used_count", &built.expert_used_count},
		{"expert_feed_forward_length", &built.expert_ff_len},
		{"expert_shared_feed_forward_length", &built.shared_ff_len},
		{"ssm.conv_kernel", &built.ssm_conv_kernel},
		{"ssm.state_size", &built.ssm_state_size},
		{"ssm.group_count", &built.ssm_group_count},
		{"ssm.time_step_rank", &built.ssm_time_step_rank},
		{"ssm.inner_size", &built.ssm_inner_size},
		{"hyper_connection.count", &built.hc_count},
		{"hyper_connection.low_rank", &built.hc_low_rank},
		{"ple.ngram_size", &built.ple.ngram_size},
		{"ple.heads_per_ngram", &built.ple.heads_per_ngram},
		{"ple.conv_kernel", &built.ple.conv_kernel},
		{"ple.eos_token_id", &built.ple.eos_token_id},
		{"ple.image_token_id", &built.ple.image_token_id},
	}
	for entries in ints {
		if int_err := qwen4_meta_int_into(file, qwen4_key(key[:], architecture, entries.suffix), entries.field); int_err != .None {
			return {}, int_err
		}
	}
	nextn_key := qwen4_key(key[:], architecture, "nextn_predict_layers")
	if _, has_nextn := gguf.get_value(file, nextn_key); has_nextn {
		if int_err := qwen4_meta_int_into(file, nextn_key, &built.nextn_predict_layers); int_err != .None {
			return {}, int_err
		}
	}
	if err = qwen4_meta_f32_into(file, qwen4_key(key[:], architecture, "rope.freq_base"), &built.rope_freq_base); err != .None {
		return {}, err
	}
	if err = qwen4_meta_f32_into(file, qwen4_key(key[:], architecture, "attention.layer_norm_rms_epsilon"), &built.rms_epsilon); err != .None {
		return {}, err
	}

	sections, sections_ok := gguf.get_i32_array(file, qwen4_key(key[:], architecture, "rope.dimension_sections"))
	if !sections_ok {
		return {}, .Missing_Metadata
	}
	if len(sections) != len(built.rope_sections) {
		return {}, .Invalid_Metadata
	}
	for section, index in sections {
		if section < 0 {
			return {}, .Invalid_Metadata
		}
		built.rope_sections[index] = int(section)
	}

	recurrent, recurrent_ok := gguf.get_bool_array(file, qwen4_key(key[:], architecture, "attention.recurrent_layers"))
	if !recurrent_ok {
		return {}, .Missing_Metadata
	}
	recurrent_clone, recurrent_err := slice.clone(recurrent, allocator, loc)
	if recurrent_err != nil {
		return {}, .Out_Of_Memory
	}
	built.recurrent_layers = recurrent_clone

	ratios, ratios_ok := gguf.get_i32_array(file, qwen4_key(key[:], architecture, "attention.compress_ratios"))
	if !ratios_ok {
		return {}, .Missing_Metadata
	}
	ratios_clone, ratios_err := slice.clone(ratios, allocator, loc)
	if ratios_err != nil {
		return {}, .Out_Of_Memory
	}
	built.compress_ratios = ratios_clone

	ple_layers, ple_ok := gguf.get_i32_array(file, qwen4_key(key[:], architecture, "ple.layers"))
	if !ple_ok {
		return {}, .Missing_Metadata
	}
	ple_clone, ple_err := slice.clone(ple_layers, allocator, loc)
	if ple_err != nil {
		return {}, .Out_Of_Memory
	}
	built.ple.layers = ple_clone

	if err = qwen4_clone_u64_meta(file, qwen4_key(key[:], architecture, "ple.layer_multipliers"), &built.ple.layer_multipliers, allocator, loc); err != .None {
		return {}, err
	}
	if err = qwen4_clone_u64_meta(file, qwen4_key(key[:], architecture, "ple.head_offsets"), &built.ple.head_offsets, allocator, loc); err != .None {
		return {}, err
	}
	if err = qwen4_clone_u64_meta(file, qwen4_key(key[:], architecture, "ple.head_vocab_sizes"), &built.ple.head_vocab_sizes, allocator, loc); err != .None {
		return {}, err
	}

	if tokens, tokens_ok := gguf.get_string_array(file, "tokenizer.ggml.tokens"); tokens_ok {
		built.vocab_size = len(tokens)
	}
	built.trunk_block_count = built.block_count - built.nextn_predict_layers

	if err = qwen4_parse_hadamard(file, &built, allocator, loc); err != .None {
		return {}, err
	}
	if validate_err := qwen4_config_validate(&built); validate_err != .None {
		return {}, validate_err
	}
	return built, .None
}

@(private)
Qwen4_Hadamard_Target :: enum u8 {
	Gate,
	Up,
	Down,
}

@(private)
qwen4_parse_hadamard_weight_name :: proc(name: string, max_blocks: int) -> (layer: int, target: Qwen4_Hadamard_Target, ok: bool) {
	if !strings.has_prefix(name, "blk.") {
		return 0, .Gate, false
	}
	rest := name[len("blk."):]
	dot := strings.index_byte(rest, '.')
	if dot <= 0 || dot+1 >= len(rest) {
		return 0, .Gate, false
	}
	digits := rest[:dot]
	parsed := 0
	for ch in digits {
		if ch < '0' || ch > '9' {
			return 0, .Gate, false
		}
		if parsed > (max(int)-int(ch-'0'))/10 {
			return 0, .Gate, false
		}
		parsed = parsed*10 + int(ch-'0')
	}
	if parsed < 0 || parsed >= max_blocks {
		return 0, .Gate, false
	}
	suffix := rest[dot+1:]
	switch suffix {
	case "ffn_gate_exps.weight":
		return parsed, .Gate, true
	case "ffn_up_exps.weight":
		return parsed, .Up, true
	case "ffn_down_exps.weight":
		return parsed, .Down, true
	}
	return 0, .Gate, false
}

@(private)
qwen4_parse_hadamard :: proc(
	file: ^gguf.File,
	cfg: ^Qwen4_Config,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> (err: Qwen4_Error) {
	if _, present := gguf.get_value(file, "prism.hadamard.version"); !present {
		return .None
	}
	version := qwen4_meta_int(file, "prism.hadamard.version") or_return
	if version != 1 {
		return .Invalid_Metadata
	}
	block_size := qwen4_meta_int(file, "prism.hadamard.block_size") or_return
	if block_size < 2 || block_size > 1024 || (block_size & (block_size - 1)) != 0 {
		return .Invalid_Metadata
	}
	transform, transform_ok := gguf.get_string(file, "prism.hadamard.transform")
	if !transform_ok {
		if _, present := gguf.get_value(file, "prism.hadamard.transform"); present {
			return .Invalid_Metadata
		}
		return .Missing_Metadata
	}
	if transform != "normalized-sylvester-walsh-hadamard" {
		return .Invalid_Metadata
	}
	axis, axis_ok := gguf.get_string(file, "prism.hadamard.axis")
	if !axis_ok {
		if _, present := gguf.get_value(file, "prism.hadamard.axis"); present {
			return .Invalid_Metadata
		}
		return .Missing_Metadata
	}
	if axis != "input-last-dimension" {
		return .Invalid_Metadata
	}
	sign_mode_str, sign_mode_ok := gguf.get_string(file, "prism.hadamard.sign_mode")
	if !sign_mode_ok {
		if _, present := gguf.get_value(file, "prism.hadamard.sign_mode"); present {
			return .Invalid_Metadata
		}
		return .Missing_Metadata
	}
	sign_mode: Qwen4_Hadamard_Sign_Mode
	switch sign_mode_str {
	case "identity":
		sign_mode = .Identity
	case "explicit":
		sign_mode = .Explicit
	case "explicit-post":
		sign_mode = .Explicit_Post
	case:
		return .Invalid_Metadata
	}
	weight_names, names_ok := gguf.get_string_array(file, "prism.hadamard.weight_names")
	if !names_ok {
		if _, present := gguf.get_value(file, "prism.hadamard.weight_names"); present {
			return .Invalid_Metadata
		}
		return .Missing_Metadata
	}
	if cfg.block_count <= 0 {
		return .Invalid_Metadata
	}

	built: Qwen4_Hadamard
	built.block_size = block_size
	built.sign_mode = sign_mode
	defer if err != .None {
		qwen4_hadamard_destroy(&built, allocator, loc)
	}

	gate_flags, gate_err := make([]bool, cfg.block_count, allocator, loc)
	if gate_err != nil {
		return .Out_Of_Memory
	}
	built.hadamard_gate = gate_flags
	up_flags, up_err := make([]bool, cfg.block_count, allocator, loc)
	if up_err != nil {
		return .Out_Of_Memory
	}
	built.hadamard_up = up_flags
	down_flags, down_err := make([]bool, cfg.block_count, allocator, loc)
	if down_err != nil {
		return .Out_Of_Memory
	}
	built.hadamard_down = down_flags

	any_input := false
	any_down := false
	for name in weight_names {
		layer, target, ok := qwen4_parse_hadamard_weight_name(name, cfg.block_count)
		if !ok {
			return .Invalid_Metadata
		}
		switch target {
		case .Gate:
			built.hadamard_gate[layer] = true
			any_input = true
		case .Up:
			built.hadamard_up[layer] = true
			any_input = true
		case .Down:
			built.hadamard_down[layer] = true
			any_down = true
		}
	}
	if any_input && (cfg.embedding_length <= 0 || cfg.embedding_length % block_size != 0) {
		return .Invalid_Metadata
	}
	if any_down && (cfg.expert_ff_len <= 0 || cfg.expert_ff_len % block_size != 0) {
		return .Invalid_Metadata
	}

	if sign_mode != .Identity {
		widths, widths_ok := gguf.get_i32_array(file, "prism.hadamard.sign_widths")
		if !widths_ok {
			if _, present := gguf.get_value(file, "prism.hadamard.sign_widths"); present {
				return .Invalid_Metadata
			}
			return .Missing_Metadata
		}
		raw_signs, signs_ok := gguf.get_i32_array(file, "prism.hadamard.sign_values")
		if !signs_ok {
			if _, present := gguf.get_value(file, "prism.hadamard.sign_values"); present {
				return .Invalid_Metadata
			}
			return .Missing_Metadata
		}
		total := 0
		for w, idx in widths {
			if w <= 0 || int(w) % block_size != 0 {
				return .Invalid_Metadata
			}
			for prev in widths[:idx] {
				if prev == w {
					return .Invalid_Metadata
				}
			}
			if int(w) > max(int) - total {
				return .Invalid_Metadata
			}
			total += int(w)
		}
		if total != len(raw_signs) {
			return .Invalid_Metadata
		}
		entries, entries_err := make([]Qwen4_Hadamard_Signs, len(widths), allocator, loc)
		if entries_err != nil {
			return .Out_Of_Memory
		}
		built.signs = entries
		offset := 0
		for w, idx in widths {
			width := int(w)
			vals, vals_err := make([]f32, width, allocator, loc)
			if vals_err != nil {
				return .Out_Of_Memory
			}
			built.signs[idx] = {width = width, values = vals}
			for j in 0 ..< width {
				v := raw_signs[offset + j]
				if v != -1 && v != 1 {
					return .Invalid_Metadata
				}
				vals[j] = f32(v)
			}
			offset += width
		}
		built.enabled = len(weight_names) > 0
		if any_input {
			if _, ok := qwen4_hadamard_signs(&built, cfg.embedding_length); !ok {
				return .Invalid_Metadata
			}
		}
		if any_down {
			if _, ok := qwen4_hadamard_signs(&built, cfg.expert_ff_len); !ok {
				return .Invalid_Metadata
			}
		}
	} else {
		built.enabled = len(weight_names) > 0
	}

	cfg.hadamard = built
	return .None
}

// qwen4_config_validate rejects geometry the loader cannot honour: empty
// dimensions, per-block arrays that do not cover `block_count`, a RoPE split
// that does not add up, and a PLE head table that is not parallel.
qwen4_config_validate :: proc(cfg: ^Qwen4_Config) -> Qwen4_Error {
	if cfg == nil {
		return .Invalid_Metadata
	}
	if cfg.block_count <= 0 || cfg.trunk_block_count <= 0 || cfg.nextn_predict_layers < 0 {
		return .Invalid_Metadata
	}
	if cfg.embedding_length <= 0 || cfg.context_length <= 0 {
		return .Invalid_Metadata
	}
	if cfg.head_count <= 0 || cfg.head_count_kv <= 0 || cfg.head_count_kv > cfg.head_count {
		return .Invalid_Metadata
	}
	if cfg.key_length <= 0 || cfg.value_length <= 0 || cfg.head_count_kv * cfg.key_length > cfg.embedding_length {
		return .Invalid_Metadata
	}
	if cfg.rope_dim <= 0 || cfg.rope_dim % 2 != 0 {
		return .Invalid_Metadata
	}
	rotated := 0
	for sections in cfg.rope_sections {
		if sections < 0 {
			return .Invalid_Metadata
		}
		rotated += sections * 2
	}
	if rotated != cfg.rope_dim {
		return .Invalid_Metadata
	}
	if cfg.rope_freq_base <= 0 || cfg.rms_epsilon <= 0 {
		return .Invalid_Metadata
	}
	if cfg.expert_count <= 0 || cfg.expert_used_count <= 0 || cfg.expert_used_count > cfg.expert_count {
		return .Invalid_Metadata
	}
	if cfg.expert_ff_len <= 0 || cfg.shared_ff_len <= 0 {
		return .Invalid_Metadata
	}
	if cfg.ssm_conv_kernel <= 1 || cfg.ssm_state_size <= 0 || cfg.ssm_group_count <= 0 {
		return .Invalid_Metadata
	}
	if cfg.ssm_time_step_rank <= 0 || cfg.ssm_inner_size <= 0 {
		return .Invalid_Metadata
	}
	if cfg.hc_count <= 0 || cfg.hc_low_rank <= 0 {
		return .Invalid_Metadata
	}
	if cfg.indexer_head_count <= 0 || cfg.indexer_key_length <= 0 || cfg.indexer_top_k <= 0 {
		return .Invalid_Metadata
	}
	if cfg.full_attention_interval <= 0 {
		return .Invalid_Metadata
	}
	if len(cfg.recurrent_layers) != cfg.block_count {
		return .Invalid_Metadata
	}
	if len(cfg.compress_ratios) != cfg.block_count {
		return .Invalid_Metadata
	}
	if cfg.vocab_size <= 0 {
		return .Invalid_Metadata
	}

	ple := &cfg.ple
	if ple.ngram_size <= 0 || ple.heads_per_ngram <= 0 || ple.heads_per_ngram > 16 || ple.conv_kernel <= 1 {
		return .Invalid_Metadata
	}
	if ple.embedding_length <= 0 {
		return .Invalid_Metadata
	}
	if len(ple.layers) == 0 || len(ple.layer_multipliers) == 0 {
		return .Invalid_Metadata
	}
	if len(ple.head_offsets) != len(ple.head_vocab_sizes) || len(ple.head_offsets) == 0 {
		return .Invalid_Metadata
	}
	for layer in ple.layers {
		if layer < 0 || int(layer) >= cfg.trunk_block_count {
			return .Invalid_Metadata
		}
	}
	for vocab, head in ple.head_vocab_sizes {
		if vocab == 0 || ple.head_offsets[head] + vocab < ple.head_offsets[head] {
			return .Invalid_Metadata
		}
	}
	return .None
}

// qwen4_config_destroy releases the slices the config owns. A zero config and a
// second call are no-ops.
qwen4_config_destroy :: proc(
	cfg: ^Qwen4_Config,
	allocator := context.allocator,
	loc := #caller_location,
) {
	if cfg == nil {
		return
	}
	delete(cfg.recurrent_layers, allocator, loc)
	delete(cfg.compress_ratios, allocator, loc)
	ple := &cfg.ple
	delete(ple.layers, allocator, loc)
	delete(ple.layer_multipliers, allocator, loc)
	delete(ple.head_offsets, allocator, loc)
	delete(ple.head_vocab_sizes, allocator, loc)
	qwen4_hadamard_destroy(&cfg.hadamard, allocator, loc)
	cfg^ = {}
}

// qwen4_block_kind reads a block's kind: the blocks past the trunk are MTP, the
// trunk's recurrent flags pick Gated DeltaNet, the rest are full attention.
qwen4_block_kind :: proc(cfg: ^Qwen4_Config, layer: int) -> Qwen4_Block_Kind {
	ensure(cfg != nil, "config must not be nil")
	if layer >= cfg.trunk_block_count {
		return .Mtp
	}
	if layer < len(cfg.recurrent_layers) && cfg.recurrent_layers[layer] {
		return .Recurrent
	}
	return .Full_Attention
}

// expert_slice_bytes is the encoded size of one expert of a rank 3 tensor
// whose dims are `[cols, per_expert_rows, expert_count]`.
expert_slice_bytes :: proc(exps: Tensor_View) -> int {
	if exps.info == nil {
		return 0
	}
	dims := gguf.tensor_dims(exps.info)
	if len(dims) != 3 || dims[1] == 0 || dims[1] > u64(max(int)) {
		return 0
	}
	return int(dims[1]) * tensor_view_row_bytes(exps)
}

// expert_slice_count is the number of experts stored in a rank 3 tensor.
expert_slice_count :: proc(exps: Tensor_View) -> int {
	if exps.info == nil {
		return 0
	}
	dims := gguf.tensor_dims(exps.info)
	if len(dims) != 3 || dims[2] == 0 || dims[2] > u64(max(int)) {
		return 0
	}
	return int(dims[2])
}

// expert_slice returns the exact encoded bytes of expert `expert_idx` in a rank
// 3 MoE tensor such as `ffn_gate_exps` `[2048, 512, 256]` IQ4_XS.
//
// The slice borrows `exps.data` and is `512 * 1088` bytes for that shape. An
// out-of-range index, a non-rank-3 view or an empty view returns nil.
expert_slice :: proc(exps: Tensor_View, expert_idx: int) -> []u8 {
	count := expert_slice_count(exps)
	if count == 0 || expert_idx < 0 || expert_idx >= count {
		return nil
	}
	stride := expert_slice_bytes(exps)
	if stride == 0 {
		return nil
	}
	start := expert_idx * stride
	if start < 0 || start > len(exps.data) || stride > len(exps.data) - start {
		return nil
	}
	return exps.data[start:start + stride]
}

// qwen4_weights_load validates and maps all 912 tensors of a Qwen4 model split
// across two shards: the token embedding, the output projection and its stream
// mixer, the eleven trunk block tensors plus the shared-expert and router
// tensors of all 40 trunk blocks, the QSA indexer of the ten full-attention
// blocks, the PLE projections of the listed PLE layers, the MTP block, and the
// cold PLE table reference.
//
// Loading is strict: a missing tensor, a shape the spec does not allow, a dtype
// outside the accepted family, an unmapped tensor, a cold PLE table this loader
// cannot address, or a total tensor count that disagrees with the validated set
// fails the whole load, so nothing is half-initialized. On failure the zero
// weights are returned and any partial allocation is released.
qwen4_weights_load :: proc(
	file: ^gguf.File,
	options := Qwen4_Load_Options{},
	allocator := context.allocator,
	loc := #caller_location,
) -> (
	weights: Qwen4_Weights,
	err: Qwen4_Error,
) {
	zone := tracy.zone("load.qwen4_weights")
	trace_file_bytes(zone, file)
	if file == nil {
		return {}, .Missing_Tensor
	}
	built: Qwen4_Weights
	built.allocator = allocator
	built.file = file
	defer if err != .None {
		qwen4_weights_destroy(&built, loc)
	}

	cfg, cfg_err := qwen4_config_from_file(file, allocator, loc)
	if cfg_err != .None {
		return {}, cfg_err
	}
	built.cfg = cfg

	if fitq_is_gguf(file) {
		if fitq_err := qwen4_weights_load_fitq(file, &built, options, allocator, loc); fitq_err != .None {
			return {}, fitq_err
		}
		return built, .None
	}

	loaded: Qwen4_Load_State
	if options.cold_experts {
		for &shard in file.shards {
			gguf.enable_direct_io(&shard)
		}
		mappings, alloc_err := make([][]u8, gguf.tensor_count(file), allocator, loc)
		if alloc_err != nil {
			return {}, .Out_Of_Memory
		}
		built.dense_mappings = mappings
		loaded.mappings = mappings
	}
	emb := cfg.embedding_length

	built.token_embd = qwen4_top_tensor(file, &loaded, "token_embd.weight", 0, emb, QWEN4_PROJECTION_DTYPES[:]) or_return
	if built.token_embd.rows != cfg.vocab_size {
		return {}, .Invalid_Tensor_Shape
	}
	built.output = qwen4_top_tensor(file, &loaded, "output.weight", cfg.vocab_size, emb, QWEN4_PROJECTION_DTYPES[:]) or_return
	built.output_hc_norm = qwen4_top_tensor(file, &loaded, "output_hc_norm.weight", 1, cfg.hc_count * emb, QWEN4_F32_DTYPES[:]) or_return
	built.output_hc_down = qwen4_top_tensor(file, &loaded, "output_hc_down.weight", cfg.hc_low_rank, cfg.hc_count * emb, QWEN4_PROJECTION_DTYPES[:]) or_return
	built.output_hc_up = qwen4_top_tensor(file, &loaded, "output_hc_up.weight", cfg.hc_count * emb, cfg.hc_low_rank, QWEN4_PROJECTION_DTYPES[:]) or_return

	blocks, blocks_err := make([]Qwen4_Block_Weights, cfg.trunk_block_count, allocator, loc)
	if blocks_err != nil {
		return {}, .Out_Of_Memory
	}
	built.blocks = blocks
	for layer in 0 ..< cfg.trunk_block_count {
		if block_err := qwen4_load_block_state(file, &built.cfg, &loaded, layer, &built.blocks[layer]); block_err != .None {
			return {}, block_err
		}
	}

	has_mtp := cfg.nextn_predict_layers > 0
	if has_mtp {
		if err = qwen4_load_block_state(file, &built.cfg, &loaded, cfg.trunk_block_count, &built.mtp); err != .None {
			return {}, err
		}
		if options.mtp == .Validate {
			built.mtp_loaded = true
		} else {
			built.mtp = {}
		}
	}

	ple_table, ple_err := qwen4_cold_ref(
		file,
		QWEN4_PLE_TABLE_NAME,
		cfg.ple.embedding_length,
		0,
		&loaded.count,
	)
	if ple_err != .None {
		return {}, ple_err
	}
	if ple_table.cols != cfg.ple.embedding_length ||
	   ple_table.row_bytes != tensor.dtype_byte_size(ple_table.dtype, cfg.ple.embedding_length) {
		return {}, .Invalid_Cold_Tensor
	}
	built.ple_table = ple_table

	total := gguf.tensor_count(file)
	expected_count := QWEN4_TENSOR_COUNT if has_mtp else QWEN4_TENSOR_COUNT_NO_MTP
	if loaded.count != total || total != expected_count {
		return {}, .Unexpected_Tensor_Count
	}
	built.tensor_count = total
	return built, .None
}

// qwen4_weights_destroy releases the block table, the MTP views and the config
// slices. A zero `Qwen4_Weights` and a second call are no-ops.
qwen4_weights_destroy :: proc(weights: ^Qwen4_Weights, loc := #caller_location) {
	if weights == nil {
		return
	}
	allocator := weights.allocator
	when ODIN_OS == .Linux || ODIN_OS == .Darwin || ODIN_OS == .FreeBSD || ODIN_OS == .OpenBSD || ODIN_OS == .NetBSD {
		for mapping in weights.dense_mappings {
			gguf.unmap_read_only(mapping)
		}
	}
	delete(weights.dense_mappings, allocator, loc)
	if weights.is_fitq {
		for &block in weights.blocks {
			delete(block.fitq_experts, allocator, loc)
		}
		for buf in weights.fitq_owned_f32 {
			delete(buf, allocator, loc)
		}
		delete(weights.fitq_owned_f32)
		fitq_index_destroy(&weights.fitq, loc)
	}
	qwen4_config_destroy(&weights.cfg, allocator, loc)
	delete(weights.blocks, allocator, loc)
	weights^ = {}
}

// qwen4_load_block validates every tensor of one block, dispatching on its kind.
@(private)
qwen4_load_block :: proc(
	file: ^gguf.File,
	cfg: ^Qwen4_Config,
	loaded: ^int,
	layer: int,
	out: ^Qwen4_Block_Weights,
) -> Qwen4_Error {
	state := Qwen4_Load_State{count = loaded^}
	defer loaded^ = state.count
	return qwen4_load_block_state(file, cfg, &state, layer, out)
}

@(private)
qwen4_load_block_state :: proc(
	file: ^gguf.File,
	cfg: ^Qwen4_Config,
	loaded: ^Qwen4_Load_State,
	layer: int,
	out: ^Qwen4_Block_Weights,
) -> (err: Qwen4_Error) {
	out.kind = qwen4_block_kind(cfg, layer)
	qwen4_load_common_block(file, cfg, loaded, layer, out) or_return
	switch out.kind {
	case .Recurrent:
		qwen4_load_recurrent_block(file, cfg, loaded, layer, out) or_return
	case .Full_Attention:
		qwen4_load_full_block(file, cfg, loaded, layer, out) or_return
	case .Mtp:
		qwen4_load_full_block(file, cfg, loaded, layer, out) or_return
		qwen4_load_mtp_head(file, cfg, loaded, layer, out) or_return
		out.has_mtp = true
	}
	for ple_layer in cfg.ple.layers {
		if int(ple_layer) == layer {
			qwen4_load_ple_block(file, cfg, loaded, layer, out) or_return
			out.has_ple = true
		}
	}
	return .None
}

// qwen4_load_common_block validates the router, routed experts, shared expert
// and the four-stream mixer every block carries.
@(private)
qwen4_load_common_block :: proc(
	file: ^gguf.File,
	cfg: ^Qwen4_Config,
	loaded: ^Qwen4_Load_State,
	layer: int,
	out: ^Qwen4_Block_Weights,
) -> (err: Qwen4_Error) {
	exp := cfg.expert_count
	ff := cfg.expert_ff_len
	emb := cfg.embedding_length
	streams := cfg.hc_count * emb
	low_rank := cfg.hc_low_rank

	out.ffn_gate_inp = qwen4_block_tensor(file, layer, loaded, "ffn_gate_inp.weight", exp, emb, QWEN4_PROJECTION_DTYPES[:]) or_return
	out.ffn_gate_inp_shexp = qwen4_block_tensor(file, layer, loaded, "ffn_gate_inp_shexp.weight", 1, emb, QWEN4_F32_DTYPES[:]) or_return
	out.ffn_gate_exps = qwen4_block_tensor(file, layer, loaded, "ffn_gate_exps.weight", ff * exp, emb, QWEN4_PROJECTION_DTYPES[:], &out.cold_experts[0]) or_return
	out.ffn_up_exps = qwen4_block_tensor(file, layer, loaded, "ffn_up_exps.weight", ff * exp, emb, QWEN4_PROJECTION_DTYPES[:], &out.cold_experts[1]) or_return
	out.ffn_down_exps = qwen4_block_tensor(file, layer, loaded, "ffn_down_exps.weight", emb * exp, ff, QWEN4_PROJECTION_DTYPES[:], &out.cold_experts[2]) or_return
	if loaded.mappings != nil {
		for ref in out.cold_experts {
			if ref.expert_count != exp {
				return .Invalid_Tensor_Shape
			}
		}
	}
	out.ffn_gate_shexp = qwen4_block_tensor(file, layer, loaded, "ffn_gate_shexp.weight", cfg.shared_ff_len, emb, QWEN4_PROJECTION_DTYPES[:]) or_return
	out.ffn_up_shexp = qwen4_block_tensor(file, layer, loaded, "ffn_up_shexp.weight", cfg.shared_ff_len, emb, QWEN4_PROJECTION_DTYPES[:]) or_return
	out.ffn_down_shexp = qwen4_block_tensor(file, layer, loaded, "ffn_down_shexp.weight", emb, cfg.shared_ff_len, QWEN4_PROJECTION_DTYPES[:]) or_return

	out.hc_attn_norm = qwen4_block_tensor(file, layer, loaded, "hc_attn_norm.weight", 1, streams, QWEN4_F32_DTYPES[:]) or_return
	out.hc_attn_down_inject = qwen4_block_tensor(file, layer, loaded, "hc_attn_down_inject.weight", low_rank + cfg.hc_count, streams, QWEN4_PROJECTION_DTYPES[:]) or_return
	out.hc_attn_up = qwen4_block_tensor(file, layer, loaded, "hc_attn_up.weight", streams, low_rank, QWEN4_PROJECTION_DTYPES[:]) or_return
	out.hc_ffn_norm = qwen4_block_tensor(file, layer, loaded, "hc_ffn_norm.weight", 1, streams, QWEN4_F32_DTYPES[:]) or_return
	out.hc_ffn_down_inject = qwen4_block_tensor(file, layer, loaded, "hc_ffn_down_inject.weight", low_rank + cfg.hc_count, streams, QWEN4_PROJECTION_DTYPES[:]) or_return
	out.hc_ffn_up = qwen4_block_tensor(file, layer, loaded, "hc_ffn_up.weight", streams, low_rank, QWEN4_PROJECTION_DTYPES[:]) or_return
	return .None
}

// qwen4_load_recurrent_block validates the Gated DeltaNet projections and the
// recurrent state tensors of a recurrent block.
@(private)
qwen4_load_recurrent_block :: proc(
	file: ^gguf.File,
	cfg: ^Qwen4_Config,
	loaded: ^Qwen4_Load_State,
	layer: int,
	out: ^Qwen4_Block_Weights,
) -> (err: Qwen4_Error) {
	emb := cfg.embedding_length
	heads := cfg.head_count
	state := cfg.ssm_state_size
	qk_dim := 2 * heads * state
	value_dim := 2 * cfg.ssm_group_count * state
	conv_channels := 2 * cfg.ssm_inner_size

	out.attn_qkv_gate = qwen4_block_tensor(file, layer, loaded, "attn_qkv_gate.weight", qk_dim + 2 * value_dim, emb, QWEN4_PROJECTION_DTYPES[:]) or_return
	out.ssm_a = qwen4_block_tensor(file, layer, loaded, "ssm_a", 1, cfg.ssm_time_step_rank, QWEN4_F32_DTYPES[:]) or_return
	out.ssm_beta_alpha = qwen4_block_tensor(file, layer, loaded, "ssm_beta_alpha.weight", 2 * cfg.ssm_time_step_rank, emb, QWEN4_PROJECTION_DTYPES[:]) or_return
	out.ssm_conv1d = qwen4_block_tensor(file, layer, loaded, "ssm_conv1d.weight", conv_channels, cfg.ssm_conv_kernel, QWEN4_F32_DTYPES[:]) or_return
	out.ssm_dt_bias = qwen4_block_tensor(file, layer, loaded, "ssm_dt.bias", 1, cfg.ssm_time_step_rank, QWEN4_F32_DTYPES[:]) or_return
	out.ssm_norm = qwen4_block_tensor(file, layer, loaded, "ssm_norm.weight", 1, state, QWEN4_F32_DTYPES[:]) or_return
	out.ssm_out = qwen4_block_tensor(file, layer, loaded, "ssm_out.weight", emb, value_dim, QWEN4_PROJECTION_DTYPES[:]) or_return
	return .None
}

// qwen4_load_full_block validates the attention projections, head norms and QSA
// indexer tensors of a full-attention block.
@(private)
qwen4_load_full_block :: proc(
	file: ^gguf.File,
	cfg: ^Qwen4_Config,
	loaded: ^Qwen4_Load_State,
	layer: int,
	out: ^Qwen4_Block_Weights,
) -> (err: Qwen4_Error) {
	emb := cfg.embedding_length
	key_dim := cfg.key_length
	kv_dim := cfg.head_count_kv * key_dim
	q_dim := 2 * cfg.head_count * key_dim
	out_dim := cfg.head_count * key_dim
	indexer_dim := cfg.indexer_head_count * cfg.indexer_key_length

	out.attn_q = qwen4_block_tensor(file, layer, loaded, "attn_q.weight", q_dim, emb, QWEN4_PROJECTION_DTYPES[:]) or_return
	out.attn_k = qwen4_block_tensor(file, layer, loaded, "attn_k.weight", kv_dim, emb, QWEN4_PROJECTION_DTYPES[:]) or_return
	out.attn_v = qwen4_block_tensor(file, layer, loaded, "attn_v.weight", kv_dim, emb, QWEN4_PROJECTION_DTYPES[:]) or_return
	out.attn_output = qwen4_block_tensor(file, layer, loaded, "attn_output.weight", emb, out_dim, QWEN4_PROJECTION_DTYPES[:]) or_return
	out.attn_q_norm = qwen4_block_tensor(file, layer, loaded, "attn_q_norm.weight", 1, key_dim, QWEN4_F32_DTYPES[:]) or_return
	out.attn_k_norm = qwen4_block_tensor(file, layer, loaded, "attn_k_norm.weight", 1, key_dim, QWEN4_F32_DTYPES[:]) or_return
	out.indexer_q_proj = qwen4_block_tensor(file, layer, loaded, "indexer.q_proj.weight", indexer_dim, emb, QWEN4_PROJECTION_DTYPES[:]) or_return
	out.indexer_q_norm = qwen4_block_tensor(file, layer, loaded, "indexer.q_norm.weight", 1, cfg.indexer_key_length, QWEN4_F32_DTYPES[:]) or_return
	out.indexer_k_proj = qwen4_block_tensor(file, layer, loaded, "indexer.k_proj.weight", cfg.indexer_key_length, emb, QWEN4_PROJECTION_DTYPES[:]) or_return
	out.indexer_k_norm = qwen4_block_tensor(file, layer, loaded, "indexer.k_norm.weight", 1, cfg.indexer_key_length, QWEN4_F32_DTYPES[:]) or_return
	return .None
}

// qwen4_load_ple_block validates the six per-layer embedding projections a PLE
// layer carries. The projections never leave the block: they read the cold table
// through `PLE_Cold_Cache`.
@(private)
qwen4_load_ple_block :: proc(
	file: ^gguf.File,
	cfg: ^Qwen4_Config,
	loaded: ^Qwen4_Load_State,
	layer: int,
	out: ^Qwen4_Block_Weights,
) -> (err: Qwen4_Error) {
	emb := cfg.embedding_length
	streams := cfg.hc_count * emb

	out.ple_key = qwen4_block_tensor(file, layer, loaded, "ple_key.weight", streams, emb, QWEN4_PROJECTION_DTYPES[:]) or_return
	out.ple_value = qwen4_block_tensor(file, layer, loaded, "ple_value.weight", emb, emb, QWEN4_PROJECTION_DTYPES[:]) or_return
	out.ple_conv1d = qwen4_block_tensor(file, layer, loaded, "ple_conv1d.weight", streams, cfg.ple.conv_kernel, QWEN4_PROJECTION_DTYPES[:]) or_return
	out.ple_norm_key = qwen4_block_tensor(file, layer, loaded, "ple_norm_key.weight", 1, streams, QWEN4_F32_DTYPES[:]) or_return
	out.ple_norm_query = qwen4_block_tensor(file, layer, loaded, "ple_norm_query.weight", 1, streams, QWEN4_F32_DTYPES[:]) or_return
	out.ple_norm_conv = qwen4_block_tensor(file, layer, loaded, "ple_norm_conv.weight", 1, streams, QWEN4_F32_DTYPES[:]) or_return
	return .None
}

// qwen4_load_mtp_head validates the `nextn` projections of the MTP block.
@(private)
qwen4_load_mtp_head :: proc(
	file: ^gguf.File,
	cfg: ^Qwen4_Config,
	loaded: ^Qwen4_Load_State,
	layer: int,
	out: ^Qwen4_Block_Weights,
) -> (err: Qwen4_Error) {
	emb := cfg.embedding_length
	streams := cfg.hc_count * emb
	low_rank := cfg.hc_low_rank

	out.nextn_enorm = qwen4_block_tensor(file, layer, loaded, "nextn.enorm.weight", 1, emb, QWEN4_F32_DTYPES[:]) or_return
	out.nextn_hnorm = qwen4_block_tensor(file, layer, loaded, "nextn.hnorm.weight", 1, streams, QWEN4_F32_DTYPES[:]) or_return
	out.nextn_eh_proj = qwen4_block_tensor(file, layer, loaded, "nextn.eh_proj.weight", emb, 2 * emb, QWEN4_PROJECTION_DTYPES[:]) or_return
	out.nextn_hc_head_norm = qwen4_block_tensor(file, layer, loaded, "nextn.hc_head_norm.weight", 1, streams, QWEN4_F32_DTYPES[:]) or_return
	out.nextn_hc_head_down = qwen4_block_tensor(file, layer, loaded, "nextn.hc_head_down.weight", low_rank, streams, QWEN4_PROJECTION_DTYPES[:]) or_return
	out.nextn_hc_head_up = qwen4_block_tensor(file, layer, loaded, "nextn.hc_head_up.weight", streams, low_rank, QWEN4_PROJECTION_DTYPES[:]) or_return
	return .None
}

// qwen4_top_tensor maps and validates one global tensor. A `rows` of 0 lets the
// tensor define its own row count, as the token embedding does.
@(private)
qwen4_top_tensor :: proc(
	file: ^gguf.File,
	loaded: ^Qwen4_Load_State,
	name: string,
	rows, cols: int,
	dtypes: []tensor.DType,
) -> (Tensor_View, Qwen4_Error) {
	view, view_err := qwen4_require_view(file, name, loaded)
	if view_err != .None {
		return {}, view_err
	}
	if rows > 0 && view.rows != rows {
		return view, .Invalid_Tensor_Shape
	}
	if view.cols != cols {
		return view, .Invalid_Tensor_Shape
	}
	if shape_err := qwen4_expect_dtype(view, dtypes); shape_err != .None {
		return view, shape_err
	}
	loaded.count += 1
	return view, .None
}

// qwen4_block_tensor maps and validates one per-block tensor of an exact shape
// and dtype family.
@(private)
qwen4_block_tensor :: proc(
	file: ^gguf.File,
	layer: int,
	loaded: ^Qwen4_Load_State,
	suffix: string,
	rows, cols: int,
	dtypes: []tensor.DType,
	cold: ^Cold_Expert_Ref = nil,
) -> (Tensor_View, Qwen4_Error) {
	buf: [QWEN4_TENSOR_NAME_BYTES]u8
	name := fmt.bprintf(buf[:], "blk.%d.%s", layer, suffix)
	view, view_err := qwen4_require_view(file, name, loaded, cold)
	if view_err != .None {
		return {}, view_err
	}
	if view.rows != rows || view.cols != cols {
		return view, .Invalid_Tensor_Shape
	}
	if dtype_err := qwen4_expect_dtype(view, dtypes); dtype_err != .None {
		return view, dtype_err
	}
	loaded.count += 1
	return view, .None
}

// qwen4_require_view maps a tensor by name through the shared checked builder
// (rank `1..=QWEN4_MAX_TENSOR_DIMS`).
@(private)
qwen4_require_view :: proc(file: ^gguf.File, name: string, loaded: ^Qwen4_Load_State = nil, cold: ^Cold_Expert_Ref = nil) -> (Tensor_View, Qwen4_Error) {
	info, found := gguf.find_tensor(file, name)
	if !found {
		return {}, .Missing_Tensor
	}
	view: Tensor_View
	view_err: Tensor_View_Error
	if loaded != nil && loaded.mappings != nil {
		if cold != nil {
			view, view_err = tensor_view_cold_expert(file, info, cold)
		} else {
			if loaded.count >= len(loaded.mappings) {
				return {}, .Unexpected_Tensor_Count
			}
			view, view_err = tensor_view_selective(file, info, &loaded.mappings[loaded.count])
		}
	} else {
		view, view_err = tensor_view_build(file, info, QWEN4_MAX_TENSOR_DIMS)
	}
	switch view_err {
	case .None:
		return view, .None
	case .Invalid_Type:
		return {}, .Invalid_Tensor_Type
	case .Invalid_Shape:
		return {}, .Invalid_Tensor_Shape
	case .Unmapped:
		return {}, .Unmapped_Tensor
	}
	return {}, .Invalid_Tensor_Shape
}

// qwen4_expect_dtype reports whether the view's dtype belongs to the family the
// tensor is allowed to use.
@(private)
qwen4_expect_dtype :: proc(view: Tensor_View, dtypes: []tensor.DType) -> Qwen4_Error {
	if view.info == nil {
		return .Missing_Tensor
	}
	for dtype in dtypes {
		if view.dtype == dtype {
			return .None
		}
	}
	return .Invalid_Tensor_Type
}

// qwen4_cold_ref resolves a tensor that is never mapped. `rows` of 0 lets the
// tensor define its own row count, as the PLE table does.
//
// The ref is a pointer into the file's tensor table plus the geometry the cache
// needs, so no payload byte and no mapping is created here.
@(private)
qwen4_cold_ref :: proc(
	file: ^gguf.File,
	name: string,
	cols, rows: int,
	loaded: ^int,
) -> (Cold_Tensor_Ref, Qwen4_Error) {
	info, found := gguf.find_tensor(file, name)
	if !found {
		return {}, .Missing_Tensor
	}
	dtype, supported := dtype_from_ggml(info.type)
	if !supported || !qwen4_matrix_dtype(dtype) {
		return {}, .Invalid_Tensor_Type
	}
	dims := gguf.tensor_dims(info)
	if len(dims) != 2 {
		return {}, .Invalid_Tensor_Shape
	}
	if dims[0] == 0 || dims[0] > u64(max(int)) || dims[1] == 0 || dims[1] > u64(max(int)) {
		return {}, .Invalid_Tensor_Shape
	}
	if int(dims[0]) != cols || cols % tensor.dtype_block_elements(dtype) != 0 {
		return {}, .Invalid_Tensor_Shape
	}
	if rows > 0 && int(dims[1]) != rows {
		return {}, .Invalid_Tensor_Shape
	}
	row_bytes := tensor.dtype_byte_size(dtype, cols)
	if row_bytes <= 0 || u64(row_bytes) * dims[1] != info.nbytes {
		return {}, .Invalid_Tensor_Shape
	}
	loaded^ += 1
	return Cold_Tensor_Ref {
		file = file,
		info = info,
		dtype = dtype,
		cols = cols,
		n_rows = int(dims[1]),
		row_bytes = row_bytes,
	}, .None
}

// qwen4_view_bytes is the encoded size of one view's payload.
@(private)
qwen4_view_bytes :: proc(view: Tensor_View) -> u64 {
	return u64(len(view.data))
}

// qwen4_block_dense_bytes is the encoded size of every always-resident tensor of
// one block: the routed expert tensors are excluded because they live in the
// residency manager's slab cache.
qwen4_block_dense_bytes :: proc(block: ^Qwen4_Block_Weights) -> u64 {
	if block == nil {
		return 0
	}
	total: u64
	total += qwen4_view_bytes(block.ffn_gate_inp)
	total += qwen4_view_bytes(block.ffn_gate_inp_shexp)
	total += qwen4_view_bytes(block.ffn_gate_shexp)
	total += qwen4_view_bytes(block.ffn_up_shexp)
	total += qwen4_view_bytes(block.ffn_down_shexp)
	total += qwen4_view_bytes(block.hc_attn_norm)
	total += qwen4_view_bytes(block.hc_attn_down_inject)
	total += qwen4_view_bytes(block.hc_attn_up)
	total += qwen4_view_bytes(block.hc_ffn_norm)
	total += qwen4_view_bytes(block.hc_ffn_down_inject)
	total += qwen4_view_bytes(block.hc_ffn_up)
	total += qwen4_view_bytes(block.attn_qkv_gate)
	total += qwen4_view_bytes(block.ssm_a)
	total += qwen4_view_bytes(block.ssm_beta_alpha)
	total += qwen4_view_bytes(block.ssm_conv1d)
	total += qwen4_view_bytes(block.ssm_dt_bias)
	total += qwen4_view_bytes(block.ssm_norm)
	total += qwen4_view_bytes(block.ssm_out)
	total += qwen4_view_bytes(block.attn_q)
	total += qwen4_view_bytes(block.attn_k)
	total += qwen4_view_bytes(block.attn_v)
	total += qwen4_view_bytes(block.attn_output)
	total += qwen4_view_bytes(block.attn_q_norm)
	total += qwen4_view_bytes(block.attn_k_norm)
	total += qwen4_view_bytes(block.indexer_q_proj)
	total += qwen4_view_bytes(block.indexer_q_norm)
	total += qwen4_view_bytes(block.indexer_k_proj)
	total += qwen4_view_bytes(block.indexer_k_norm)
	total += qwen4_view_bytes(block.ple_key)
	total += qwen4_view_bytes(block.ple_value)
	total += qwen4_view_bytes(block.ple_conv1d)
	total += qwen4_view_bytes(block.ple_norm_key)
	total += qwen4_view_bytes(block.ple_norm_query)
	total += qwen4_view_bytes(block.ple_norm_conv)
	total += qwen4_view_bytes(block.nextn_enorm)
	total += qwen4_view_bytes(block.nextn_hnorm)
	total += qwen4_view_bytes(block.nextn_eh_proj)
	total += qwen4_view_bytes(block.nextn_hc_head_norm)
	total += qwen4_view_bytes(block.nextn_hc_head_down)
	total += qwen4_view_bytes(block.nextn_hc_head_up)
	return total
}

// qwen4_dense_bytes is the encoded size of every tensor that stays resident: the
// globals, every trunk block tensor except the routed experts, and the MTP block
// when it was retained. The cold PLE table is not counted: it never leaves L3.
qwen4_dense_bytes :: proc(weights: ^Qwen4_Weights) -> u64 {
	if weights == nil {
		return 0
	}
	total: u64
	total += qwen4_view_bytes(weights.token_embd)
	total += qwen4_view_bytes(weights.output)
	total += qwen4_view_bytes(weights.output_hc_norm)
	total += qwen4_view_bytes(weights.output_hc_down)
	total += qwen4_view_bytes(weights.output_hc_up)
	for &block in weights.blocks {
		total += qwen4_block_dense_bytes(&block)
	}
	if weights.mtp_loaded {
		total += qwen4_block_dense_bytes(&weights.mtp)
	}
	return total
}

// qwen4_block_expert_bytes is the encoded size of one routed expert of a block:
// its gate, up and down matrices together.
qwen4_block_expert_bytes :: proc(block: ^Qwen4_Block_Weights) -> u64 {
	if block == nil {
		return 0
	}
	return u64(expert_slice_bytes(block.ffn_gate_exps)) +
		u64(expert_slice_bytes(block.ffn_up_exps)) +
		u64(expert_slice_bytes(block.ffn_down_exps))
}

// qwen4_max_expert_bytes is the largest routed expert of the model, which sizes
// a uniform slab so every block's experts fit.
qwen4_max_expert_bytes :: proc(weights: ^Qwen4_Weights) -> u64 {
	if weights == nil {
		return 0
	}
	largest: u64
	for &block in weights.blocks {
		largest = max(largest, qwen4_block_expert_bytes(&block))
	}
	if weights.mtp_loaded {
		largest = max(largest, qwen4_block_expert_bytes(&weights.mtp))
	}
	return largest
}

// qwen4_total_experts is the global routed expert count: trunk blocks times the
// per-block expert count.
qwen4_total_experts :: proc(weights: ^Qwen4_Weights) -> int {
	if weights == nil {
		return 0
	}
	return weights.cfg.trunk_block_count * weights.cfg.expert_count
}

// qwen4_key formats one architecture scoped metadata key into `buf`.
@(private)
qwen4_key :: proc(buf: []u8, arch, suffix: string) -> string {
	return fmt.bprintf(buf, "%s.%s", arch, suffix)
}

// qwen4_meta_int reads one integer metadata key, mapping absence and a type
// mismatch onto distinct errors.
@(private)
qwen4_meta_int :: proc(file: ^gguf.File, key: string) -> (int, Qwen4_Error) {
	value, found := gguf.get_u64(file, key)
	if !found {
		if _, present := gguf.get_value(file, key); present {
			return 0, .Invalid_Metadata
		}
		return 0, .Missing_Metadata
	}
	if value > u64(max(int)) {
		return 0, .Invalid_Metadata
	}
	return int(value), .None
}

// qwen4_meta_int_into reads one integer metadata key into `dst`.
@(private)
qwen4_meta_int_into :: proc(file: ^gguf.File, key: string, dst: ^int) -> Qwen4_Error {
	value, err := qwen4_meta_int(file, key)
	if err != .None {
		return err
	}
	dst^ = value
	return .None
}

// qwen4_meta_f32 reads one floating point metadata key.
@(private)
qwen4_meta_f32 :: proc(file: ^gguf.File, key: string) -> (f32, Qwen4_Error) {
	value, found := gguf.get_f32(file, key)
	if !found {
		if _, present := gguf.get_value(file, key); present {
			return 0, .Invalid_Metadata
		}
		return 0, .Missing_Metadata
	}
	return value, .None
}

// qwen4_meta_f32_into reads one floating point metadata key into `dst`.
@(private)
qwen4_meta_f32_into :: proc(file: ^gguf.File, key: string, dst: ^f32) -> Qwen4_Error {
	value, err := qwen4_meta_f32(file, key)
	if err != .None {
		return err
	}
	dst^ = value
	return .None
}

// qwen4_clone_u64_meta clones an unsigned integer metadata array into `dst`.
@(private)
qwen4_clone_u64_meta :: proc(
	file: ^gguf.File,
	key: string,
	dst: ^[]u64,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> Qwen4_Error {
	values, found := gguf.get_u64_array(file, key)
	if !found {
		return .Missing_Metadata
	}
	cloned, clone_err := slice.clone(values, allocator, loc)
	if clone_err != nil {
		return .Out_Of_Memory
	}
	dst^ = cloned
	return .None
}
