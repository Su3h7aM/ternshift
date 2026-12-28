package model

import "core:fmt"
import "core:mem"
import "core:slice"
import "core:strings"
import cpu "../cpu"
import gguf "../gguf"
import tracy "../tracy"

// LFM3_ARCHITECTURE is the `general.architecture` value these loaders accept.
LFM3_ARCHITECTURE :: "lfm3"

// LFM3_MAX_TENSOR_DIMS is the rank this loader accepts: every LFM3 weight is a
// vector or a matrix, so a deeper tensor means the file is not LFM3.
LFM3_MAX_TENSOR_DIMS :: 2

// LFM3_TENSOR_NAME_BYTES bounds the stack buffer used to format a per-layer
// tensor name. The longest name LFM3 defines is 31 bytes; the margin keeps a
// malformed layer count from ever growing the buffer on the heap.
LFM3_TENSOR_NAME_BYTES :: 256

// LFM3_Error is the closed set of failures from parsing an LFM3 config or
// loading its weights. `None` means success.
LFM3_Error :: enum {
	None,
	Out_Of_Memory,
	Unsupported_Architecture,
	Missing_Metadata,
	Invalid_Metadata,
	Missing_Tensor,
	Invalid_Tensor_Shape,
	Invalid_Tensor_Type,
	Unmapped_Tensor,
}

// lfm3_error_string names a failure for diagnostics and CLI output.
lfm3_error_string :: proc(err: LFM3_Error) -> string {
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
	}
	return "unknown error"
}

// LFM3_Layer_Kind classifies a layer by how it mixes information across tokens.
LFM3_Layer_Kind :: enum {
	// ShortConv is a causal depthwise convolution over 3 * n_embd projections.
	ShortConv,
	// Full_Attn attends over the whole context with the 1e6 RoPE base.
	Full_Attn,
	// SWA_Attn attends inside a sliding window with the 1e4 RoPE base.
	SWA_Attn,
}

// LFM3_Calibration_Pair is one (raw, calibrated) knot of an optional decision
// calibration table.
LFM3_Calibration_Pair :: struct {
	raw:        f32,
	calibrated: f32,
}

// LFM3_Calibration_Table is one named piecewise-linear decision calibration
// table. The name and knots are owned by the config and released by
// `lfm3_config_destroy`.
LFM3_Calibration_Table :: struct {
	name:  string,
	knots: []LFM3_Calibration_Pair,
}

// LFM3_Config is the model geometry read from GGUF metadata.
//
// `head_count_kv` and `sliding_window_pattern` are owned by whoever parsed the
// config: `lfm3_config_destroy` releases them, and a copied config (as stored in
// `LFM3_Weights`) still points at the same slices, so they must outlive every
// copy. The zero value is valid and describes a model with no layers.
LFM3_Config :: struct {
	block_count:            int,
	context_length:         int,
	embedding_length:       int,
	feed_forward_length:    int,
	head_count:             int,
	// head_count_kv is per layer: zero selects ShortConv, nonzero is the KV head count.
	head_count_kv:          []i32,
	key_length:             int,
	value_length:           int,
	rope_dim:               int,
	rope_freq_base:         f32,
	rope_freq_base_swa:     f32,
	rms_epsilon:            f32,
	sliding_window:         int,
	// sliding_window_pattern is per layer: true selects SWA_Attn over Full_Attn.
	sliding_window_pattern: []bool,
	shortconv_l_cache:      int,
	// vocab_size is the token_embd row count, cross-checked against the tokenizer array.
	vocab_size:             int,
	// causal is `lfm3.attention.causal`; it defaults to true when absent and is
	// false for the d1 decision model.
	causal:                 bool,
	// decision_type is `lfm3.decision.type`, empty for a generative LFM3 file.
	// The string stays owned by the GGUF metadata file.
	decision_type:          string,
	// Per-type decision temperatures, default 1.
	decision_temperature_noul:   f32,
	decision_temperature_choice: f32,
	decision_temperature_score:  f32,
	// decision_calibration holds any `lfm3.decision.calibration.<name>` flat
	// [raw,cal,...] arrays. Owned by the config.
	decision_calibration:        []LFM3_Calibration_Table,
}

// lfm3_config_from_file parses and validates every geometry key of an LFM3 GGUF.
// The result owns its two per-layer slices; release them with
// `lfm3_config_destroy`. On failure the zero config is returned and anything
// already allocated is released.
lfm3_config_from_file :: proc(
	file: ^gguf.File,
	allocator := context.allocator,
	loc := #caller_location,
) -> (
	cfg: LFM3_Config,
	err: LFM3_Error,
) {
	if file == nil {
		return {}, .Missing_Metadata
	}
	architecture, found := gguf.get_string(file, "general.architecture")
	if !found {
		return {}, .Missing_Metadata
	}
	if architecture != LFM3_ARCHITECTURE {
		return {}, .Unsupported_Architecture
	}

	built: LFM3_Config
	built.causal = true
	built.decision_temperature_noul = 1
	built.decision_temperature_choice = 1
	built.decision_temperature_score = 1
	defer if err != .None {
		lfm3_config_destroy(&built, allocator)
	}

	if int_err := cfg_into(file, "lfm3.block_count", &built.block_count); int_err != .None {
		return {}, int_err
	}
	if int_err := cfg_into(file, "lfm3.context_length", &built.context_length); int_err != .None {
		return {}, int_err
	}
	if int_err := cfg_into(file, "lfm3.embedding_length", &built.embedding_length); int_err != .None {
		return {}, int_err
	}
	if int_err := cfg_into(file, "lfm3.feed_forward_length", &built.feed_forward_length); int_err != .None {
		return {}, int_err
	}
	if int_err := cfg_into(file, "lfm3.attention.head_count", &built.head_count); int_err != .None {
		return {}, int_err
	}
	if int_err := cfg_into(file, "lfm3.attention.key_length", &built.key_length); int_err != .None {
		return {}, int_err
	}
	if int_err := cfg_into(file, "lfm3.attention.value_length", &built.value_length); int_err != .None {
		return {}, int_err
	}
	if int_err := cfg_into(file, "lfm3.rope.dimension_count", &built.rope_dim); int_err != .None {
		return {}, int_err
	}
	if int_err := cfg_into(file, "lfm3.attention.sliding_window", &built.sliding_window); int_err != .None {
		return {}, int_err
	}
	if int_err := cfg_into(file, "lfm3.shortconv.l_cache", &built.shortconv_l_cache); int_err != .None {
		return {}, int_err
	}

	if float_err := cfg_f32_into(file, "lfm3.rope.freq_base", &built.rope_freq_base); float_err != .None {
		return {}, float_err
	}
	if float_err := cfg_f32_into(file, "lfm3.rope.freq_base_swa", &built.rope_freq_base_swa); float_err != .None {
		return {}, float_err
	}
	if float_err := cfg_f32_into(file, "lfm3.attention.layer_norm_rms_epsilon", &built.rms_epsilon); float_err != .None {
		return {}, float_err
	}

	kv_heads, kv_found := gguf.get_i32_array(file, "lfm3.attention.head_count_kv")
	if !kv_found {
		return {}, .Missing_Metadata
	}
	kv_clone, kv_err := slice.clone(kv_heads, allocator, loc)
	if kv_err != nil {
		return {}, .Out_Of_Memory
	}
	built.head_count_kv = kv_clone

	pattern, pattern_found := gguf.get_bool_array(file, "lfm3.attention.sliding_window_pattern")
	if !pattern_found {
		return {}, .Missing_Metadata
	}
	pattern_clone, pattern_err := slice.clone(pattern, allocator, loc)
	if pattern_err != nil {
		return {}, .Out_Of_Memory
	}
	built.sliding_window_pattern = pattern_clone

	if tokens, tokens_found := gguf.get_string_array(file, "tokenizer.ggml.tokens"); tokens_found {
		built.vocab_size = len(tokens)
	}

	if causal, causal_err := cfg_optional_bool(file, "lfm3.attention.causal", true); causal_err != .None {
		return {}, causal_err
	} else {
		built.causal = causal
	}
	if decision_type, type_found := gguf.get_string(file, "lfm3.decision.type"); type_found {
		built.decision_type = decision_type
	} else if _, present := gguf.get_value(file, "lfm3.decision.type"); present {
		return {}, .Invalid_Metadata
	}
	if value, temp_err := cfg_optional_f32(file, "lfm3.decision.temperature.noul", 1); temp_err != .None {
		return {}, temp_err
	} else {
		built.decision_temperature_noul = value
	}
	if value, temp_err := cfg_optional_f32(file, "lfm3.decision.temperature.choice", 1); temp_err != .None {
		return {}, temp_err
	} else {
		built.decision_temperature_choice = value
	}
	if value, temp_err := cfg_optional_f32(file, "lfm3.decision.temperature.score", 1); temp_err != .None {
		return {}, temp_err
	} else {
		built.decision_temperature_score = value
	}
	if calibration_err := parse_decision_calibration(file, &built, allocator); calibration_err != .None {
		return {}, calibration_err
	}

	if validate_err := lfm3_config_validate(&built); validate_err != .None {
		return {}, validate_err
	}
	return built, .None
}

// parse_decision_calibration reads every optional
// `lfm3.decision.calibration.<name>` flat float array into config tables.
@(private)
parse_decision_calibration :: proc(
	file: ^gguf.File,
	cfg: ^LFM3_Config,
	allocator: mem.Allocator,
) -> LFM3_Error {
	CALIBRATION_PREFIX :: "lfm3.decision.calibration."
	count := 0
	for kv in file.kvs {
		if !strings.has_prefix(kv.key, CALIBRATION_PREFIX) {
			continue
		}
		if len(kv.key) == len(CALIBRATION_PREFIX) {
			return .Invalid_Metadata
		}
		count += 1
	}
	if count == 0 {
		return .None
	}
	tables, table_err := make([]LFM3_Calibration_Table, count, allocator)
	if table_err != nil {
		return .Out_Of_Memory
	}
	cfg.decision_calibration = tables
	index := 0
	for kv in file.kvs {
		if !strings.has_prefix(kv.key, CALIBRATION_PREFIX) {
			continue
		}
		name := kv.key[len(CALIBRATION_PREFIX):]
		name_clone, name_err := strings.clone(name, allocator)
		if name_err != nil {
			return .Out_Of_Memory
		}
		table := &cfg.decision_calibration[index]
		index += 1
		table.name = name_clone
		array, is_array := kv.value.(gguf.Array)
		if !is_array {
			return .Invalid_Metadata
		}
		values: []f32
		converted := false
		switch data in array.data {
		case []f32:
			values = data
		case []f64:
			values = make([]f32, len(data), allocator)
			if values == nil && len(data) > 0 {
				return .Out_Of_Memory
			}
			converted = true
			for value, i in data {
				values[i] = f32(value)
			}
		case []u8, []i8, []u16, []i16, []u32, []i32, []bool, []string, []u64, []i64, []gguf.Array:
			return .Invalid_Metadata
		}
		if len(values) < 2 || len(values) % 2 != 0 {
			if converted {
				delete(values, allocator)
			}
			return .Invalid_Metadata
		}
		knots, knot_err := make([]LFM3_Calibration_Pair, len(values) / 2, allocator)
		if knot_err != nil {
			if converted {
				delete(values, allocator)
			}
			return .Out_Of_Memory
		}
		table.knots = knots
		for i in 0 ..< len(knots) {
			knots[i] = {raw = values[2 * i], calibrated = values[2 * i + 1]}
		}
		if converted {
			delete(values, allocator)
		}
	}
	return .None
}

// lfm3_config_validate rejects geometry the loader cannot honour: empty
// dimensions, per-layer arrays that do not cover `block_count`, and layer kinds
// outside the observed ShortConv/SWA/full-attention set.
lfm3_config_validate :: proc(cfg: ^LFM3_Config) -> LFM3_Error {
	if cfg == nil {
		return .Invalid_Metadata
	}
	if cfg.block_count <= 0 || cfg.embedding_length <= 0 || cfg.feed_forward_length <= 0 {
		return .Invalid_Metadata
	}
	if cfg.head_count <= 0 || cfg.key_length <= 0 || cfg.value_length <= 0 {
		return .Invalid_Metadata
	}
	if cfg.rope_dim <= 0 || cfg.rope_dim % 2 != 0 || cfg.rope_dim > cfg.key_length {
		return .Invalid_Metadata
	}
	if cfg.sliding_window <= 0 || cfg.shortconv_l_cache <= 1 {
		return .Invalid_Metadata
	}
	if cfg.rms_epsilon <= 0 || cfg.rope_freq_base <= 0 || cfg.rope_freq_base_swa <= 0 {
		return .Invalid_Metadata
	}
	if cfg.context_length <= 0 || cfg.vocab_size < 0 {
		return .Invalid_Metadata
	}
	for temperature in ([]f32{
		cfg.decision_temperature_noul,
		cfg.decision_temperature_choice,
		cfg.decision_temperature_score,
	}) {
		if temperature != 0 && (temperature < 0 || temperature != temperature) {
			return .Invalid_Metadata
		}
	}
	if len(cfg.head_count_kv) != cfg.block_count {
		return .Invalid_Metadata
	}
	if len(cfg.sliding_window_pattern) != cfg.block_count {
		return .Invalid_Metadata
	}
	for kv_heads in cfg.head_count_kv {
		if kv_heads < 0 || kv_heads > i32(cfg.head_count) {
			return .Invalid_Metadata
		}
	}
	return .None
}

// lfm3_config_destroy releases the per-layer slices the config owns. A zero
// config, and a second call, are no-ops.
lfm3_config_destroy :: proc(cfg: ^LFM3_Config, allocator := context.allocator) {
	if cfg == nil {
		return
	}
	delete(cfg.head_count_kv, allocator)
	delete(cfg.sliding_window_pattern, allocator)
	for table in cfg.decision_calibration {
		delete(table.name, allocator)
		delete(table.knots, allocator)
	}
	delete(cfg.decision_calibration, allocator)
	cfg^ = {}
}

// lfm3_layer_kind reads the layer kind from the metadata: `head_count_kv == 0`
// selects ShortConv, otherwise the sliding-window pattern splits the attention
// layers into SWA and full attention.
lfm3_layer_kind :: proc(cfg: ^LFM3_Config, layer: int) -> LFM3_Layer_Kind {
	ensure(cfg != nil, "config must not be nil")
	ensure(layer >= 0 && layer < len(cfg.head_count_kv), "layer index out of range")
	if cfg.head_count_kv[layer] == 0 {
		return .ShortConv
	}
	if layer < len(cfg.sliding_window_pattern) && cfg.sliding_window_pattern[layer] {
		return .SWA_Attn
	}
	return .Full_Attn
}

// lfm3_kv_dim is the per-layer key and value width: KV heads times the value
// head dimension. LFM3 sets key and value length to the same 128.
lfm3_kv_dim :: proc(cfg: ^LFM3_Config, layer: int) -> int {
	ensure(cfg != nil, "config must not be nil")
	ensure(layer >= 0 && layer < len(cfg.head_count_kv), "layer index out of range")
	return int(cfg.head_count_kv[layer]) * cfg.value_length
}

// LFM3_Fused_QKV_Plan is the row layout of one fused `blk.N.attn_qkv.weight`
// tensor: Q, K and V output rows stacked in llama.cpp order, all sharing `cols`
// input width.
LFM3_Fused_QKV_Plan :: struct {
	q_rows:  int,
	kv_rows: int,
	cols:    int,
}

// lfm3_fused_qkv_plan computes the slice geometry a fused QKV tensor must have
// for an attention layer. ShortConv layers and malformed geometry report false.
lfm3_fused_qkv_plan :: proc(cfg: ^LFM3_Config, layer: int) -> (plan: LFM3_Fused_QKV_Plan, ok: bool) {
	if cfg == nil || layer < 0 || layer >= cfg.block_count || layer >= len(cfg.head_count_kv) {
		return {}, false
	}
	kv_heads := int(cfg.head_count_kv[layer])
	if kv_heads <= 0 || cfg.embedding_length <= 0 || cfg.head_count <= 0 ||
	   cfg.key_length <= 0 || cfg.value_length <= 0 {
		return {}, false
	}
	if cfg.head_count > max(int)/cfg.key_length || kv_heads > max(int)/cfg.value_length {
		return {}, false
	}
	q_rows := cfg.head_count * cfg.key_length
	kv_rows := kv_heads * cfg.value_length
	if q_rows > max(int) - 2*kv_rows {
		return {}, false
	}
	return {q_rows = q_rows, kv_rows = kv_rows, cols = cfg.embedding_length}, true
}

// LFM3_Layer_Weights holds every tensor of one layer. Views of the mixer kind
// the layer does not use stay empty, and the two post norms are present only
// when the file stores them.
LFM3_Layer_Weights :: struct {
	kind:                    LFM3_Layer_Kind,
	attn_norm:               Tensor_View,
	post_attention_norm:     Tensor_View,
	ffn_norm:                Tensor_View,
	post_ffw_norm:           Tensor_View,
	ffn_gate:                Tensor_View,
	ffn_up:                  Tensor_View,
	ffn_down:                Tensor_View,
	shortconv_conv:          Tensor_View,
	// Tap-major copy of shortconv_conv, transposed once at load so a decode
	// step does not redo the transpose for the current layer.
	shortconv_conv_t:        []f32,
	shortconv_in_proj:       Tensor_View,
	shortconv_out_proj:      Tensor_View,
	// A fused `attn_qkv.weight` stores Q, K and V stacked by output row in
	// llama.cpp order. `attn_q`, `attn_k` and `attn_v` are row slices of that
	// tensor; the synthetic descriptors below keep the canonical per-slice
	// target names for LoRA lookup without changing the GGUF tensor table.
	attn_slice_info:         [3]gguf.Tensor,
	attn_slice_names:        [3][64]u8,
	attn_q:                  Tensor_View,
	attn_k:                  Tensor_View,
	attn_v:                  Tensor_View,
	attn_q_norm:             Tensor_View,
	attn_k_norm:             Tensor_View,
	attn_gate:               Tensor_View,
	attn_output:             Tensor_View,
	has_post_attention_norm: bool,
	has_post_ffw_norm:       bool,
}

// LFM3_Weights is the full LFM3 weight map: the config, the global tensors and
// one entry per layer.
//
// Every `Tensor_View` borrows `file`, so the file must stay open for the whole
// lifetime of the weights and must be opened in a mode that maps its payloads
// (`.Mmap` or `.Auto`), because a cold descriptor has no view to hand out.
// `layers`, the transposed ShortConv kernels and the config slices are the
// only allocations owned here; `lfm3_weights_destroy` releases them and never
// touches the file.
LFM3_Weights :: struct {
	allocator:   mem.Allocator,
	cfg:         LFM3_Config,
	file:        ^gguf.File,
	layers:      []LFM3_Layer_Weights,
	token_embd:  Tensor_View,
	// output is `token_embd` itself when the file ties the embeddings.
	output:      Tensor_View,
	output_norm: Tensor_View,
	// rope_freqs holds the partial-RoPE factor vector; it is empty for files
	// without one, which then rotate every dimension instead.
	rope_freqs:  Tensor_View,
	output_tied: bool,
	// lora is the active adapter borrowed by the session, never owned here.
	lora:        ^LoRA_Adapter,
}

// lfm3_weights_load validates and maps all 287 tensors of an LFM3 model: the
// token embedding, the tied or explicit output projection, the final norm, the
// optional partial-RoPE factors, and per layer the four norms, three FFN
// matrices, and either the three ShortConv projections or the seven attention
// tensors.
//
// Loading is strict: a missing tensor, a rank or shape the spec does not allow,
// or a dtype outside `dtype_from_ggml` fails the whole load, so nothing is
// half-initialized. On failure the zero weights are returned and any partial
// allocation is released.
lfm3_weights_load :: proc(
	file: ^gguf.File,
	allocator := context.allocator,
	loc := #caller_location,
) -> (
	weights: LFM3_Weights,
	err: LFM3_Error,
) {
	zone := tracy.zone("load.lfm3_weights")
	trace_file_bytes(zone, file)
	if file == nil {
		return {}, .Missing_Tensor
	}
	built: LFM3_Weights
	built.allocator = allocator
	built.file = file
	defer if err != .None {
		lfm3_weights_destroy(&built)
	}

	cfg, cfg_err := lfm3_config_from_file(file, allocator, loc)
	if cfg_err != .None {
		return {}, cfg_err
	}
	built.cfg = cfg

	embedding, embedding_err := top_matrix(file, "token_embd.weight", 0, cfg.embedding_length)
	if embedding_err != .None {
		return {}, embedding_err
	}
	if embedding.rows <= 0 {
		return {}, .Invalid_Tensor_Shape
	}
	if cfg.vocab_size != 0 && cfg.vocab_size != embedding.rows {
		return {}, .Invalid_Tensor_Shape
	}
	built.token_embd = embedding
	built.cfg.vocab_size = embedding.rows

	output, output_err := optional_view(file, "output.weight")
	if output_err != .None {
		return {}, output_err
	}
	if output.info != nil {
		if shape_err := expect_matrix(output, embedding.rows, cfg.embedding_length); shape_err != .None {
			return {}, shape_err
		}
		built.output = output
	} else {
		built.output = embedding
		built.output_tied = true
	}

	output_norm, norm_err := top_f32(file, "output_norm.weight", cfg.embedding_length)
	if norm_err != .None {
		return {}, norm_err
	}
	built.output_norm = output_norm

	rope_freqs, rope_err := optional_view(file, "rope_freqs.weight")
	if rope_err != .None {
		return {}, rope_err
	}
	if rope_freqs.info != nil {
		if shape_err := expect_vector(rope_freqs, cfg.rope_dim / 2); shape_err != .None {
			return {}, shape_err
		}
		if type_err := expect_float(rope_freqs); type_err != .None {
			return {}, type_err
		}
		built.rope_freqs = rope_freqs
	}

	layers, layers_err := make([]LFM3_Layer_Weights, cfg.block_count, allocator, loc)
	if layers_err != nil {
		return {}, .Out_Of_Memory
	}
	built.layers = layers
	for layer in 0 ..< cfg.block_count {
		layer_err := load_layer(file, &built.cfg, layer, &built.layers[layer], allocator)
		if layer_err != .None {
			return {}, layer_err
		}
	}
	return built, .None
}

// lfm3_weights_destroy releases the layer table and the owned config slices. A
// zero `LFM3_Weights`, and a second call, are no-ops.
lfm3_weights_destroy :: proc(weights: ^LFM3_Weights) {
	if weights == nil {
		return
	}
	allocator := weights.allocator
	for &layer in weights.layers {
		delete(layer.shortconv_conv_t, allocator)
	}
	lfm3_config_destroy(&weights.cfg, allocator)
	delete(weights.layers, allocator)
	weights^ = {}
}

// load_layer maps and validates every tensor of one layer.
@(private)
load_layer :: proc(
	file: ^gguf.File,
	cfg: ^LFM3_Config,
	layer: int,
	out: ^LFM3_Layer_Weights,
	allocator: mem.Allocator = context.allocator,
) -> (
	err: LFM3_Error,
) {
	emb := cfg.embedding_length
	ff := cfg.feed_forward_length
	out.kind = lfm3_layer_kind(cfg, layer)

	out.attn_norm = layer_f32(file, layer, "attn_norm.weight", emb) or_return
	out.ffn_norm = layer_f32(file, layer, "ffn_norm.weight", emb) or_return
	out.ffn_gate = layer_matrix(file, layer, "ffn_gate.weight", ff, emb) or_return
	out.ffn_up = layer_matrix(file, layer, "ffn_up.weight", ff, emb) or_return
	out.ffn_down = layer_matrix(file, layer, "ffn_down.weight", emb, ff) or_return

	post_attention, post_attention_err := optional_layer_view(file, layer, "post_attention_norm.weight")
	if post_attention_err != .None {
		return post_attention_err
	}
	if post_attention.info != nil {
		if shape_err := expect_vector(post_attention, emb); shape_err != .None {
			return shape_err
		}
		if type_err := expect_float(post_attention); type_err != .None {
			return type_err
		}
		out.post_attention_norm = post_attention
		out.has_post_attention_norm = true
	}

	post_ffw, post_ffw_err := optional_layer_view(file, layer, "post_ffw_norm.weight")
	if post_ffw_err != .None {
		return post_ffw_err
	}
	if post_ffw.info != nil {
		if shape_err := expect_vector(post_ffw, emb); shape_err != .None {
			return shape_err
		}
		if type_err := expect_float(post_ffw); type_err != .None {
			return type_err
		}
		out.post_ffw_norm = post_ffw
		out.has_post_ffw_norm = true
	}

	switch out.kind {
	case .ShortConv:
		// The kernel is one F32 row of taps per channel, so it is a matrix even
		// though it reads like a vector.
		kernel, kernel_err := layer_matrix(file, layer, "shortconv.conv.weight", emb, cfg.shortconv_l_cache)
		if kernel_err != .None {
			return kernel_err
		}
		if type_err := expect_float(kernel); type_err != .None {
			return type_err
		}
		out.shortconv_conv = kernel
		kernel_values, kernel_values_ok := tensor_view_f32(kernel)
		if !kernel_values_ok {
			return .Invalid_Tensor_Type
		}
		taps := make([]f32, cfg.shortconv_l_cache*emb, allocator)
		if taps == nil {
			return .Out_Of_Memory
		}
		out.shortconv_conv_t = taps
		cpu.shortconv_transpose_weight(taps, kernel_values, emb, cfg.shortconv_l_cache)
		out.shortconv_in_proj = layer_matrix(file, layer, "shortconv.in_proj.weight", 3 * emb, emb) or_return
		out.shortconv_out_proj = layer_matrix(file, layer, "shortconv.out_proj.weight", emb, emb) or_return
	case .Full_Attn, .SWA_Attn:
		kv_dim := lfm3_kv_dim(cfg, layer)
		q_dim := cfg.head_count * cfg.key_length
		if kv_dim <= 0 {
			return .Invalid_Metadata
		}
		fused, fused_err := lfm3_load_fused_attn_qkv(file, cfg, layer, q_dim, kv_dim, emb, out)
		if fused_err != .None {
			return fused_err
		}
		if !fused {
			out.attn_q = layer_matrix(file, layer, "attn_q.weight", q_dim, emb) or_return
			out.attn_k = layer_matrix(file, layer, "attn_k.weight", kv_dim, emb) or_return
			out.attn_v = layer_matrix(file, layer, "attn_v.weight", kv_dim, emb) or_return
		}
		out.attn_q_norm = layer_f32(file, layer, "attn_q_norm.weight", cfg.key_length) or_return
		out.attn_k_norm = layer_f32(file, layer, "attn_k_norm.weight", cfg.key_length) or_return
		out.attn_gate = layer_matrix(file, layer, "attn_gate.weight", cfg.head_count, emb) or_return
		out.attn_output = layer_matrix(file, layer, "attn_output.weight", emb, q_dim) or_return
	}
	return .None
}

// lfm3_load_fused_attn_qkv maps an optional `blk.N.attn_qkv.weight` into Q, K
// and V row slices. The fused tensor is laid out Q, K, V by row, matching
// llama.cpp `create_tensor_qkv`; each slice gets the canonical per-projection
// descriptor name so LoRA targets and diagnostics refer to `attn_q`, `attn_k`
// and `attn_v`. Returns false when the layer has no fused tensor, leaving the
// caller to load the separate matrices.
@(private)
lfm3_load_fused_attn_qkv :: proc(
	file: ^gguf.File,
	cfg: ^LFM3_Config,
	layer, q_rows, kv_rows, cols: int,
	out: ^LFM3_Layer_Weights,
) -> (
	fused: bool,
	err: LFM3_Error,
) {
	view, view_err := optional_layer_view(file, layer, "attn_qkv.weight")
	if view_err != .None {
		return false, view_err
	}
	if view.info == nil {
		return false, .None
	}
	total_rows := q_rows + 2*kv_rows
	if shape_err := expect_matrix(view, total_rows, cols); shape_err != .None {
		return false, shape_err
	}
	row_bytes := tensor_view_row_bytes(view)
	if row_bytes <= 0 || total_rows > max(int)/row_bytes || len(view.data) != total_rows*row_bytes {
		return false, .Invalid_Tensor_Shape
	}
	rows := [3]int{q_rows, kv_rows, kv_rows}
	suffixes := [3]string{"attn_q.weight", "attn_k.weight", "attn_v.weight"}
	cursor := 0
	for index in 0 ..< 3 {
		slice_rows := rows[index]
		bytes := slice_rows*row_bytes
		name := fmt.bprintf(
			out.attn_slice_names[index][:],
			"blk.%d.%s",
			layer,
			suffixes[index],
		)
		out.attn_slice_info[index] = gguf.Tensor {
			name   = name,
			dims   = {u64(cols), u64(slice_rows), 0, 0},
			n_dims = 2,
			type   = view.info.type,
			shard  = view.info.shard,
			nbytes = u64(bytes),
		}
		part := Tensor_View {
			info  = &out.attn_slice_info[index],
			data  = view.data[cursor:cursor + bytes],
			dtype = view.dtype,
			rows  = slice_rows,
			cols  = cols,
		}
		switch index {
		case 0:
			out.attn_q = part
		case 1:
			out.attn_k = part
		case 2:
			out.attn_v = part
		}
		cursor += bytes
	}
	return true, .None
}

// optional_view resolves a global tensor the spec allows to be absent. A
// present but unusable tensor is an error, not a missing one.
@(private)
optional_view :: proc(file: ^gguf.File, name: string) -> (Tensor_View, LFM3_Error) {
	info, found := gguf.find_tensor(file, name)
	if !found {
		return {}, .None
	}
	return tensor_view_of(file, info)
}

// optional_layer_view resolves a per-layer tensor the spec allows to be absent.
@(private)
optional_layer_view :: proc(file: ^gguf.File, layer: int, suffix: string) -> (Tensor_View, LFM3_Error) {
	buf: [LFM3_TENSOR_NAME_BYTES]u8
	name := fmt.bprintf(buf[:], "blk.%d.%s", layer, suffix)
	info, found := gguf.find_tensor(file, name)
	if !found {
		return {}, .None
	}
	return tensor_view_of(file, info)
}

// top_matrix maps one global matrix-shaped tensor. A `rows` of 0 means the
// tensor defines its own row count, as the token embedding does.
@(private)
top_matrix :: proc(file: ^gguf.File, name: string, rows, cols: int) -> (Tensor_View, LFM3_Error) {
	view, view_err := require_view(file, name)
	if view_err != .None {
		return {}, view_err
	}
	if rows > 0 {
		return view, expect_matrix(view, rows, cols)
	}
	if view.cols != cols {
		return view, .Invalid_Tensor_Shape
	}
	return view, .None
}

// top_f32 maps one global F32 vector.
@(private)
top_f32 :: proc(file: ^gguf.File, name: string, cols: int) -> (Tensor_View, LFM3_Error) {
	view, view_err := require_view(file, name)
	if view_err != .None {
		return {}, view_err
	}
	if shape_err := expect_vector(view, cols); shape_err != .None {
		return view, shape_err
	}
	return view, expect_float(view)
}

// require_view maps a tensor by name and fails when it is absent.
@(private)
require_view :: proc(file: ^gguf.File, name: string) -> (Tensor_View, LFM3_Error) {
	info, found := gguf.find_tensor(file, name)
	if !found {
		return {}, .Missing_Tensor
	}
	return tensor_view_of(file, info)
}

// layer_f32 maps one per-layer F32 vector.
@(private)
layer_f32 :: proc(
	file: ^gguf.File,
	layer: int,
	suffix: string,
	cols: int,
) -> (
	Tensor_View,
	LFM3_Error,
) {
	view, view_err := optional_layer_view(file, layer, suffix)
	if view_err != .None {
		return {}, view_err
	}
	if view.info == nil {
		return {}, .Missing_Tensor
	}
	if shape_err := expect_vector(view, cols); shape_err != .None {
		return view, shape_err
	}
	return view, expect_float(view)
}

// layer_matrix maps one per-layer matrix of any supported dtype.
@(private)
layer_matrix :: proc(
	file: ^gguf.File,
	layer: int,
	suffix: string,
	rows, cols: int,
) -> (
	Tensor_View,
	LFM3_Error,
) {
	view, view_err := optional_layer_view(file, layer, suffix)
	if view_err != .None {
		return {}, view_err
	}
	if view.info == nil {
		return {}, .Missing_Tensor
	}
	return view, expect_matrix(view, rows, cols)
}

// tensor_view_of builds a view from a tensor table entry through the shared
// checked builder.
@(private)
tensor_view_of :: proc(file: ^gguf.File, info: ^gguf.Tensor) -> (Tensor_View, LFM3_Error) {
	if info == nil {
		return {}, .Missing_Tensor
	}
	dtype, supported := dtype_from_ggml(info.type)
	if !supported || dtype == .I32 || dtype == .U32 {
		return {}, .Invalid_Tensor_Type
	}
	view, view_err := tensor_view_build(file, info, LFM3_MAX_TENSOR_DIMS)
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

// expect_matrix reports whether the view is a `rows` by `cols` matrix.
@(private)
expect_matrix :: proc(view: Tensor_View, rows, cols: int) -> LFM3_Error {
	if view.info == nil {
		return .Missing_Tensor
	}
	if view.rows != rows || view.cols != cols {
		return .Invalid_Tensor_Shape
	}
	return .None
}

// expect_vector reports whether the view is a single `cols` wide row.
@(private)
expect_vector :: proc(view: Tensor_View, cols: int) -> LFM3_Error {
	if view.info == nil {
		return .Missing_Tensor
	}
	if view.rows != 1 || view.cols != cols {
		return .Invalid_Tensor_Shape
	}
	return .None
}

// expect_float reports whether the view is plain F32, which every norm and the
// ShortConv kernel are.
@(private)
expect_float :: proc(view: Tensor_View) -> LFM3_Error {
	if view.dtype != .F32 {
		return .Invalid_Tensor_Type
	}
	return .None
}

// cfg_int reads one integer metadata key, mapping absence and a type mismatch
// onto distinct errors.
@(private)
cfg_int :: proc(file: ^gguf.File, key: string) -> (int, LFM3_Error) {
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

// cfg_into reads one integer metadata key into `dst`.
@(private)
cfg_into :: proc(file: ^gguf.File, key: string, dst: ^int) -> LFM3_Error {
	value, err := cfg_int(file, key)
	if err != .None {
		return err
	}
	dst^ = value
	return .None
}

// cfg_optional_bool reads a boolean metadata key, returning `fallback` when it
// is absent and failing when it is present with another type.
@(private)
cfg_optional_bool :: proc(file: ^gguf.File, key: string, fallback: bool) -> (bool, LFM3_Error) {
	value, found := gguf.get_bool(file, key)
	if !found {
		if _, present := gguf.get_value(file, key); present {
			return false, .Invalid_Metadata
		}
		return fallback, .None
	}
	return value, .None
}

// cfg_optional_f32 reads a floating point metadata key, returning `fallback`
// when it is absent and failing when it is present with another type.
@(private)
cfg_optional_f32 :: proc(file: ^gguf.File, key: string, fallback: f32) -> (f32, LFM3_Error) {
	value, found := gguf.get_f32(file, key)
	if !found {
		if _, present := gguf.get_value(file, key); present {
			return 0, .Invalid_Metadata
		}
		return fallback, .None
	}
	return value, .None
}

// cfg_f32 reads one floating point metadata key, mapping absence and a type
// mismatch onto distinct errors.
@(private)
cfg_f32 :: proc(file: ^gguf.File, key: string) -> (f32, LFM3_Error) {
	value, found := gguf.get_f32(file, key)
	if !found {
		if _, present := gguf.get_value(file, key); present {
			return 0, .Invalid_Metadata
		}
		return 0, .Missing_Metadata
	}
	return value, .None
}

// cfg_f32_into reads one floating point metadata key into `dst`.
@(private)
cfg_f32_into :: proc(file: ^gguf.File, key: string, dst: ^f32) -> LFM3_Error {
	value, err := cfg_f32(file, key)
	if err != .None {
		return err
	}
	dst^ = value
	return .None
}
