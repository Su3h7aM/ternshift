package model

import "core:fmt"
import "core:mem"
import gguf "../gguf"
import tracy "../tracy"

// DFLASH2_ARCHITECTURE is the `general.architecture` string shared by DFlash
// draft checkpoints. DFlash2 is distinguished from Inkling2's Markov DFlash by
// the presence of `dflash.selector_rank` (or `fc.weight`).
DFLASH2_ARCHITECTURE :: "dflash"

// DFLASH2_TENSOR_NAME_BYTES bounds the stack buffer used to format per-layer
// tensor names without heap allocation.
@(private)
DFLASH2_TENSOR_NAME_BYTES :: 128

// DFlash2_Config holds the metadata geometry of an LFM3-DFlash2 draft model.
// `target_layer_ids` stores 0-based target layer indices (converted from the
// 1-based `dflash.target_layers` GGUF array) and is owned by `DFlash2_Weights`.
DFlash2_Config :: struct {
	block_count:         int,
	context_length:      int,
	embedding_length:    int,
	feed_forward_length: int,
	head_count:          int,
	head_count_kv:       int,
	key_length:          int,
	value_length:        int,
	rms_epsilon:         f32,
	rope_freq_base:      f32,
	block_size:          int,
	conv_kernel_size:    int,
	conv_group_size:     int,
	selector_rank:       int,
	selector_top_k:      int,
	target_layer_ids:    []i32,
	mask_token_id:       i32,
	vocab_size:          int,
	target_layer_count:  int,
}

// DFlash2_Layer holds the 15 tensor views of one DFlash2 draft block, kept in
// their exact on-disk quantization format.
DFlash2_Layer :: struct {
	attn_norm:      Tensor_View,
	ffn_norm:       Tensor_View,
	attn_q:         Tensor_View,
	attn_k:         Tensor_View,
	attn_v:         Tensor_View,
	attn_output:    Tensor_View,
	attn_q_norm:    Tensor_View,
	attn_k_norm:    Tensor_View,
	ffn_gate:       Tensor_View,
	ffn_up:         Tensor_View,
	ffn_down:       Tensor_View,
	attn_conv_proj: Tensor_View,
	attn_conv_base: Tensor_View,
	ffn_conv_proj:  Tensor_View,
	ffn_conv_base:  Tensor_View,
}

// DFlash2_Weights maps all 81 tensors of an LFM3-DFlash2 draft GGUF while
// borrowing `token_embd` and `output` from the target `LFM3_Weights`.
//
// Every `Tensor_View` borrows the mapped GGUF shard in its native on-disk
// dtype (no requantization or downcasting). `layers` and `cfg.target_layer_ids`
// are the only owned allocations; release them with `dflash2_weights_destroy`.
DFlash2_Weights :: struct {
	allocator:            mem.Allocator,
	cfg:                  DFlash2_Config,
	file:                 ^gguf.File,
	layers:               []DFlash2_Layer,
	token_embd:           Tensor_View,
	output:               Tensor_View,
	fc:                   Tensor_View,
	hidden_norm:          Tensor_View, // enc.output_norm.weight
	norm:                 Tensor_View, // output_norm.weight
	selector_hidden:      Tensor_View,
	selector_predecessor: Tensor_View,
	selector_successor:   Tensor_View,
}

// dflash2_is_dflash2_gguf distinguishes LFM3-DFlash2 drafts from Inkling2's
// Markov DFlash drafts (both use `general.architecture == "dflash"`).
dflash2_is_dflash2_gguf :: proc(file: ^gguf.File) -> bool {
	if file == nil {
		return false
	}
	arch, ok := gguf.get_string(file, "general.architecture")
	if !ok || arch != DFLASH2_ARCHITECTURE {
		return false
	}
	if _, has_rank := gguf.get_value(file, "dflash.selector_rank"); has_rank {
		return true
	}
	_, has_fc := gguf.find_tensor(file, "fc.weight")
	return has_fc
}

// dflash2_weights_destroy releases the owned layer table and 0-based target
// layer index slice. A zero `DFlash2_Weights`, and a second call, are no-ops.
dflash2_weights_destroy :: proc(weights: ^DFlash2_Weights) {
	if weights == nil {
		return
	}
	allocator := weights.allocator
	delete(weights.cfg.target_layer_ids, allocator)
	delete(weights.layers, allocator)
	weights^ = {}
}

// dflash2_weights_load validates and maps an LFM3-DFlash2 draft GGUF against
// an already loaded target `LFM3_Weights`. It converts 1-based
// `dflash.target_layers` entries into 0-based `cfg.target_layer_ids`, checks
// every shape and metadata invariant, and keeps every weight in its native
// on-disk format. On failure it releases any partial allocations and returns
// a human-readable diagnostic in `failure`.
dflash2_weights_load :: proc(
	file: ^gguf.File,
	target: ^LFM3_Weights,
	allocator := context.allocator,
	loc := #caller_location,
) -> (
	weights: DFlash2_Weights,
	failure: string,
) {
	tracy.zone("load.dflash2_weights")
	if file == nil {
		return {}, "missing DFlash2 GGUF file"
	}
	if target == nil {
		return {}, "missing target LFM3 weights"
	}
	if !dflash2_is_dflash2_gguf(file) {
		return {}, "expected a DFlash2 GGUF (general.architecture=dflash with dflash.selector_rank or fc.weight)"
	}

	built: DFlash2_Weights
	built.allocator = allocator
	built.file = file
	built.token_embd = target.token_embd
	built.output = target.output
	defer if failure != "" {
		dflash2_weights_destroy(&built)
	}

	cfg := &built.cfg
	cfg.target_layer_count = target.cfg.block_count

	cfg.block_count, failure = dflash2_req_int(file, "dflash.block_count")
	if failure != "" {
		return {}, failure
	}
	cfg.context_length, failure = dflash2_req_int(file, "dflash.context_length")
	if failure != "" {
		return {}, failure
	}
	cfg.embedding_length, failure = dflash2_req_int(file, "dflash.embedding_length")
	if failure != "" {
		return {}, failure
	}
	cfg.feed_forward_length, failure = dflash2_req_int(file, "dflash.feed_forward_length")
	if failure != "" {
		return {}, failure
	}
	cfg.head_count, failure = dflash2_req_int(file, "dflash.attention.head_count")
	if failure != "" {
		return {}, failure
	}
	cfg.head_count_kv, failure = dflash2_req_int(file, "dflash.attention.head_count_kv")
	if failure != "" {
		return {}, failure
	}
	cfg.key_length, failure = dflash2_req_int(file, "dflash.attention.key_length")
	if failure != "" {
		return {}, failure
	}
	cfg.value_length, failure = dflash2_req_int(file, "dflash.attention.value_length")
	if failure != "" {
		return {}, failure
	}
	cfg.rms_epsilon, failure = dflash2_req_f32(file, "dflash.attention.layer_norm_rms_epsilon")
	if failure != "" {
		return {}, failure
	}
	cfg.rope_freq_base, failure = dflash2_req_f32(file, "dflash.rope.freq_base")
	if failure != "" {
		return {}, failure
	}
	cfg.block_size, failure = dflash2_req_int(file, "dflash.block_size")
	if failure != "" {
		return {}, failure
	}
	cfg.conv_kernel_size, failure = dflash2_req_int(file, "dflash.conv_kernel_size")
	if failure != "" {
		return {}, failure
	}
	cfg.conv_group_size, failure = dflash2_req_int(file, "dflash.conv_group_size")
	if failure != "" {
		return {}, failure
	}
	cfg.selector_rank, failure = dflash2_req_int(file, "dflash.selector_rank")
	if failure != "" {
		return {}, failure
	}
	cfg.selector_top_k, failure = dflash2_req_int(file, "dflash.selector_top_k")
	if failure != "" {
		return {}, failure
	}

	if cfg.block_count < 1 || cfg.block_count > 512 {
		return {}, fmt.tprintf("invalid dflash.block_count: %d", cfg.block_count)
	}
	if cfg.context_length < cfg.block_size {
		return {}, fmt.tprintf("invalid dflash.context_length: %d", cfg.context_length)
	}
	if cfg.embedding_length <= 0 || cfg.embedding_length != target.cfg.embedding_length {
		return {}, fmt.tprintf(
			"incompatible dflash.embedding_length %d (target %d)",
			cfg.embedding_length,
			target.cfg.embedding_length,
		)
	}
	if cfg.feed_forward_length <= 0 {
		return {}, fmt.tprintf("invalid dflash.feed_forward_length: %d", cfg.feed_forward_length)
	}
	if cfg.head_count < 1 || cfg.head_count_kv < 1 || cfg.head_count % cfg.head_count_kv != 0 {
		return {}, fmt.tprintf("invalid DFlash2 attention head counts %d/%d", cfg.head_count, cfg.head_count_kv)
	}
	if cfg.key_length < 2 || cfg.key_length % 2 != 0 || cfg.value_length < 1 {
		return {}, fmt.tprintf("invalid DFlash2 head dimensions %d/%d", cfg.key_length, cfg.value_length)
	}
	if cfg.rms_epsilon <= 0 || cfg.rope_freq_base <= 0 {
		return {}, "invalid DFlash2 rms_epsilon or rope.freq_base"
	}
	if cfg.block_size < 2 || cfg.block_size > DFLASH2_MAX_BLOCK {
		return {}, fmt.tprintf("invalid dflash.block_size %d (expected 2..%d)", cfg.block_size, DFLASH2_MAX_BLOCK)
	}
	if cfg.conv_kernel_size < 1 || cfg.conv_kernel_size > cfg.block_size {
		return {}, fmt.tprintf("invalid dflash.conv_kernel_size: %d", cfg.conv_kernel_size)
	}
	if cfg.conv_group_size < 1 || cfg.embedding_length % cfg.conv_group_size != 0 {
		return {}, fmt.tprintf(
			"dflash.conv_group_size %d must divide embedding_length %d",
			cfg.conv_group_size,
			cfg.embedding_length,
		)
	}
	if cfg.selector_rank < 1 {
		return {}, fmt.tprintf("invalid dflash.selector_rank: %d", cfg.selector_rank)
	}
	if cfg.selector_top_k < 1 || cfg.selector_top_k > DFLASH2_MAX_TOP_K {
		return {}, fmt.tprintf(
			"invalid dflash.selector_top_k %d (expected 1..%d)",
			cfg.selector_top_k,
			DFLASH2_MAX_TOP_K,
		)
	}

	raw_taps, taps_ok := dflash2_target_layers(file)
	if !taps_ok || len(raw_taps) == 0 {
		return {}, "missing or invalid dflash.target_layers"
	}
	if cfg.embedding_length > max(int) / len(raw_taps) {
		return {}, "dflash.target_layers overflows fc input width"
	}
	target_ids, ids_err := make([]i32, len(raw_taps), allocator, loc)
	if ids_err != nil {
		return {}, "cannot allocate DFlash2 target_layer_ids"
	}
	cfg.target_layer_ids = target_ids
	for raw_tap, i in raw_taps {
		zero_based := i64(raw_tap) - 1
		if zero_based < 0 || zero_based >= i64(target.cfg.block_count) {
			return {}, fmt.tprintf(
				"dflash.target_layers[%d]=%d maps to %d, outside 0..<%d",
				i,
				raw_tap,
				zero_based,
				target.cfg.block_count,
			)
		}
		target_ids[i] = i32(zero_based)
	}

	vocab := target.cfg.vocab_size
	if vocab <= 0 || target.token_embd.rows != vocab || target.output.rows != vocab {
		return {}, "incompatible target embedding/output vocabulary size"
	}
	if target.token_embd.cols != cfg.embedding_length || target.output.cols != cfg.embedding_length {
		return {}, "incompatible target embedding/output width"
	}
	cfg.vocab_size = vocab

	mask_id, mask_ok := dflash2_mask_token_id(file, target.file)
	if !mask_ok {
		return {}, "missing tokenizer.ggml.mask_token_id and target padding_token_id"
	}
	if mask_id < 0 || int(mask_id) >= vocab {
		return {}, fmt.tprintf("DFlash2 mask_token_id %d outside 0..<%d", mask_id, vocab)
	}
	cfg.mask_token_id = mask_id

	emb := cfg.embedding_length
	ff := cfg.feed_forward_length
	rank := cfg.selector_rank
	n_taps := len(cfg.target_layer_ids)
	q_dim := cfg.head_count * cfg.key_length
	kv_k_dim := cfg.head_count_kv * cfg.key_length
	kv_v_dim := cfg.head_count_kv * cfg.value_length
	attn_out_in := cfg.head_count * cfg.value_length
	conv_proj_dim := 2 * cfg.conv_kernel_size * (emb / cfg.conv_group_size)
	conv_base_elems := 2 * cfg.conv_kernel_size * emb

	built.fc, failure = dflash2_req_matrix(file, "fc.weight", emb, n_taps * emb)
	if failure != "" {
		return {}, failure
	}
	built.hidden_norm, failure = dflash2_req_vector(file, "enc.output_norm.weight", emb)
	if failure != "" {
		return {}, failure
	}
	built.norm, failure = dflash2_req_vector(file, "output_norm.weight", emb)
	if failure != "" {
		return {}, failure
	}
	built.selector_hidden, failure = dflash2_req_matrix(file, "selector_hidden.weight", rank, emb)
	if failure != "" {
		return {}, failure
	}
	built.selector_predecessor, failure = dflash2_req_matrix(file, "selector_predecessor.weight", vocab, rank)
	if failure != "" {
		return {}, failure
	}
	built.selector_successor, failure = dflash2_req_matrix(file, "selector_successor.weight", vocab, rank)
	if failure != "" {
		return {}, failure
	}

	layers, layers_err := make([]DFlash2_Layer, cfg.block_count, allocator, loc)
	if layers_err != nil {
		return {}, "cannot allocate DFlash2 layers"
	}
	built.layers = layers

	for &layer, i in layers {
		layer.attn_norm, failure = dflash2_req_layer_vector(file, i, "attn_norm.weight", emb)
		if failure != "" {
			return {}, failure
		}
		layer.ffn_norm, failure = dflash2_req_layer_vector(file, i, "ffn_norm.weight", emb)
		if failure != "" {
			return {}, failure
		}
		layer.attn_q, failure = dflash2_req_layer_matrix(file, i, "attn_q.weight", q_dim, emb)
		if failure != "" {
			return {}, failure
		}
		layer.attn_k, failure = dflash2_req_layer_matrix(file, i, "attn_k.weight", kv_k_dim, emb)
		if failure != "" {
			return {}, failure
		}
		layer.attn_v, failure = dflash2_req_layer_matrix(file, i, "attn_v.weight", kv_v_dim, emb)
		if failure != "" {
			return {}, failure
		}
		layer.attn_output, failure = dflash2_req_layer_matrix(file, i, "attn_output.weight", emb, attn_out_in)
		if failure != "" {
			return {}, failure
		}
		layer.attn_q_norm, failure = dflash2_req_layer_vector(file, i, "attn_q_norm.weight", cfg.key_length)
		if failure != "" {
			return {}, failure
		}
		layer.attn_k_norm, failure = dflash2_req_layer_vector(file, i, "attn_k_norm.weight", cfg.key_length)
		if failure != "" {
			return {}, failure
		}
		layer.ffn_gate, failure = dflash2_req_layer_matrix(file, i, "ffn_gate.weight", ff, emb)
		if failure != "" {
			return {}, failure
		}
		layer.ffn_up, failure = dflash2_req_layer_matrix(file, i, "ffn_up.weight", ff, emb)
		if failure != "" {
			return {}, failure
		}
		layer.ffn_down, failure = dflash2_req_layer_matrix(file, i, "ffn_down.weight", emb, ff)
		if failure != "" {
			return {}, failure
		}
		layer.attn_conv_proj, failure = dflash2_req_layer_matrix(file, i, "attn_conv_proj.weight", conv_proj_dim, emb)
		if failure != "" {
			return {}, failure
		}
		layer.attn_conv_base, failure = dflash2_req_layer_conv_base(file, i, "attn_conv_base", conv_base_elems)
		if failure != "" {
			return {}, failure
		}
		layer.ffn_conv_proj, failure = dflash2_req_layer_matrix(file, i, "ffn_conv_proj.weight", conv_proj_dim, emb)
		if failure != "" {
			return {}, failure
		}
		layer.ffn_conv_base, failure = dflash2_req_layer_conv_base(file, i, "ffn_conv_base", conv_base_elems)
		if failure != "" {
			return {}, failure
		}
	}

	return built, ""
}

@(private)
dflash2_req_int :: proc(file: ^gguf.File, key: string) -> (int, string) {
	value, ok := gguf.get_u64(file, key)
	if !ok || value > u64(max(int)) {
		return 0, fmt.tprintf("missing or invalid DFlash2 key %s", key)
	}
	return int(value), ""
}

@(private)
dflash2_req_f32 :: proc(file: ^gguf.File, key: string) -> (f32, string) {
	value, ok := gguf.get_f32(file, key)
	if !ok {
		return 0, fmt.tprintf("missing or invalid DFlash2 key %s", key)
	}
	return value, ""
}

@(private)
dflash2_target_layers :: proc(file: ^gguf.File) -> ([]i32, bool) {
	return gguf.get_i32_array(file, "dflash.target_layers")
}

@(private)
dflash2_mask_token_id :: proc(draft_file, target_file: ^gguf.File) -> (i32, bool) {
	if value, ok := gguf.get_u64(draft_file, "tokenizer.ggml.mask_token_id"); ok && value <= u64(max(i32)) {
		return i32(value), true
	}
	if target_file != nil {
		if value, ok := gguf.get_u64(target_file, "tokenizer.ggml.padding_token_id"); ok && value <= u64(max(i32)) {
			return i32(value), true
		}
	}
	return -1, false
}

@(private)
dflash2_req_matrix :: proc(file: ^gguf.File, name: string, rows, cols: int) -> (Tensor_View, string) {
	info, found := gguf.find_tensor(file, name)
	if !found {
		return {}, fmt.tprintf("missing DFlash2 tensor %s", name)
	}
	view, err := tensor_view_build(file, info, 4)
	if err != .None {
		return {}, fmt.tprintf("invalid DFlash2 tensor %s: %v", name, err)
	}
	if view.rows != rows || view.cols != cols {
		return {}, fmt.tprintf("DFlash2 tensor %s has shape [%d, %d], expected [%d, %d]", name, view.rows, view.cols, rows, cols)
	}
	return view, ""
}

@(private)
dflash2_req_vector :: proc(file: ^gguf.File, name: string, cols: int) -> (Tensor_View, string) {
	info, found := gguf.find_tensor(file, name)
	if !found {
		return {}, fmt.tprintf("missing DFlash2 tensor %s", name)
	}
	view, err := tensor_view_build(file, info, 4)
	if err != .None {
		return {}, fmt.tprintf("invalid DFlash2 tensor %s: %v", name, err)
	}
	if view.rows != 1 || view.cols != cols {
		return {}, fmt.tprintf("DFlash2 tensor %s has shape [%d, %d], expected [1, %d]", name, view.rows, view.cols, cols)
	}
	return view, ""
}

@(private)
dflash2_req_layer_matrix :: proc(file: ^gguf.File, layer: int, suffix: string, rows, cols: int) -> (Tensor_View, string) {
	buf: [DFLASH2_TENSOR_NAME_BYTES]u8
	name := fmt.bprintf(buf[:], "blk.%d.%s", layer, suffix)
	return dflash2_req_matrix(file, name, rows, cols)
}

@(private)
dflash2_req_layer_vector :: proc(file: ^gguf.File, layer: int, suffix: string, cols: int) -> (Tensor_View, string) {
	buf: [DFLASH2_TENSOR_NAME_BYTES]u8
	name := fmt.bprintf(buf[:], "blk.%d.%s", layer, suffix)
	return dflash2_req_vector(file, name, cols)
}

// dflash2_req_layer_conv_base checks both `blk.N.<base_name>` and
// `blk.N.<base_name>.weight` and accepts either 1D flat or 2D storage whose
// element count matches `expected_elems`.
@(private)
dflash2_req_layer_conv_base :: proc(
	file: ^gguf.File,
	layer: int,
	base_name: string,
	expected_elems: int,
) -> (
	Tensor_View,
	string,
) {
	buf: [DFLASH2_TENSOR_NAME_BYTES]u8
	bare_name := fmt.bprintf(buf[:], "blk.%d.%s", layer, base_name)
	info, found := gguf.find_tensor(file, bare_name)
	chosen := bare_name
	if !found {
		weight_name := fmt.bprintf(buf[:], "blk.%d.%s.weight", layer, base_name)
		info, found = gguf.find_tensor(file, weight_name)
		chosen = weight_name
	}
	if !found {
		return {}, fmt.tprintf("missing DFlash2 tensor blk.%d.%s (or .weight)", layer, base_name)
	}
	view, err := tensor_view_build(file, info, 4)
	if err != .None {
		return {}, fmt.tprintf("invalid DFlash2 tensor %s: %v", chosen, err)
	}
	if tensor_view_element_count(view) != expected_elems {
		return {}, fmt.tprintf(
			"DFlash2 tensor %s has %d elements, expected %d",
			chosen,
			tensor_view_element_count(view),
			expected_elems,
		)
	}
	return view, ""
}
