package model

import "core:testing"
import modeldir "../modeldir"
import gguf "../gguf"
import tensor "../tensor"

// Quant_Expectation records the quantized types that differ between the two
// observed files, per the "Weight types observed in Q4_K_S" section of the spec.
@(private)
Quant_Expectation :: struct {
	down_first:  tensor.DType,
	down_third:  tensor.DType,
	down_late:   tensor.DType,
	value_first: tensor.DType,
	value_late:  tensor.DType,
}

// Dtype_Case pairs an on-disk GGUF type with the host dtype it must map to.
@(private)
Dtype_Case :: struct {
	ggml:  gguf.GGML_Type,
	dtype: tensor.DType,
}

// LFM3_Q4_K_S_REL and LFM3_POLARIS_REL are the two LFM3 files, relative to
// TERNSHIFT_MODEL_DIR. Their tests skip with a SKIPPED line when a file is missing.
@(private)
LFM3_Q4_K_S_REL :: "LFM3-1.7B-BR-GGUF/LFM3-1.7B-BR-Q4_K_S.gguf"

@(private)
LFM3_POLARIS_REL :: "LFM3-1.7B-BR-GGUF/LFM3-1.7B-BR-Polaris-4K.gguf"

// LFM3_TENSOR_COUNT is every tensor the spec accounts for: 3 globals, ten per
// ShortConv layer and fourteen per attention layer.
@(private)
LFM3_TENSOR_COUNT :: 287

// LFM3_EXPECTED_SHORTCONV_LAYERS, LFM3_EXPECTED_FULL_LAYERS and
// LFM3_EXPECTED_SWA_LAYERS are the observed layer split of the 24 layer model.
@(private)
LFM3_EXPECTED_SHORTCONV_LAYERS :: 13

@(private)
LFM3_EXPECTED_FULL_LAYERS :: 6

@(private)
LFM3_EXPECTED_SWA_LAYERS :: 5

@(test)
test_lfm3_weights_q4_k_s :: proc(t: ^testing.T) {
	lfm3_q4_k_s_path := modeldir.resolve(LFM3_Q4_K_S_REL)
	if lfm3_q4_k_s_path == "" {
		return
	}
	check_lfm3_weights(t, lfm3_q4_k_s_path, {
		down_first  = .Q5_K,
		down_third  = .Q5_K,
		down_late   = .Q4_K,
		value_first = .Q5_K,
		value_late  = .Q4_K,
	})
}

@(test)
test_lfm3_weights_polaris :: proc(t: ^testing.T) {
	lfm3_polaris_path := modeldir.resolve(LFM3_POLARIS_REL)
	if lfm3_polaris_path == "" {
		return
	}
	check_lfm3_weights(t, lfm3_polaris_path, {
		down_first  = .Q6_K,
		down_third  = .Q4_K,
		down_late   = .Q4_K,
		value_first = .Q6_K,
		value_late  = .Q6_K,
	})
}

// check_lfm3_weights loads one real model and verifies the geometry, the layer
// split, the tied output projection, the partial-RoPE factors and the quantized
// types the file is known to use.
@(private)
check_lfm3_weights :: proc(t: ^testing.T, path: string, expected: Quant_Expectation) {
	file, open_err := gguf.open(path, .Mmap)
	if !testing.expectf(t, open_err == .None, "open %s: %v", path, open_err) {
		return
	}
	defer gguf.close(file)
	testing.expect_value(t, gguf.tensor_count(file), LFM3_TENSOR_COUNT)

	weights, load_err := lfm3_weights_load(file)
	if !testing.expectf(t, load_err == .None, "load %s: %s", path, lfm3_error_string(load_err)) {
		return
	}
	defer lfm3_weights_destroy(&weights)

	cfg := &weights.cfg
	testing.expect_value(t, cfg.block_count, 24)
	testing.expect_value(t, cfg.context_length, 262144)
	testing.expect_value(t, cfg.embedding_length, 2048)
	testing.expect_value(t, cfg.feed_forward_length, 7680)
	testing.expect_value(t, cfg.head_count, 16)
	testing.expect_value(t, cfg.key_length, 128)
	testing.expect_value(t, cfg.value_length, 128)
	testing.expect_value(t, cfg.rope_dim, 128)
	testing.expect_value(t, cfg.rope_freq_base, f32(1.0e6))
	testing.expect_value(t, cfg.rope_freq_base_swa, f32(1.0e4))
	testing.expect_value(t, cfg.rms_epsilon, f32(1.0e-5))
	testing.expect_value(t, cfg.sliding_window, 256)
	testing.expect_value(t, cfg.shortconv_l_cache, 7)
	testing.expect_value(t, cfg.vocab_size, 128000)
	testing.expect_value(t, len(cfg.head_count_kv), 24)
	testing.expect_value(t, len(cfg.sliding_window_pattern), 24)

	testing.expect_value(t, len(weights.layers), 24)
	shortconv, full, swa := 0, 0, 0
	for layer in 0 ..< cfg.block_count {
		view := &weights.layers[layer]
		switch lfm3_layer_kind(cfg, layer) {
		case .ShortConv:
			shortconv += 1
			testing.expect_value(t, view.kind, LFM3_Layer_Kind.ShortConv)
			testing.expect(t, view.attn_q.info == nil, "a ShortConv layer has no attention tensors")
			if !testing.expectf(t, view.shortconv_conv.info != nil, "layer %d has no ShortConv kernel", layer) {
				return
			}
		case .Full_Attn:
			full += 1
			testing.expect_value(t, view.kind, LFM3_Layer_Kind.Full_Attn)
			testing.expect(t, view.shortconv_conv.info == nil, "an attention layer has no ShortConv tensors")
			if !testing.expectf(t, view.attn_q.info != nil, "layer %d has no query projection", layer) {
				return
			}
		case .SWA_Attn:
			swa += 1
			testing.expect_value(t, view.kind, LFM3_Layer_Kind.SWA_Attn)
			testing.expect(t, view.shortconv_conv.info == nil, "an attention layer has no ShortConv tensors")
		}
		// Both post norms exist on every observed layer.
		testing.expect(t, view.has_post_attention_norm, "post attention norm is optional but present here")
		testing.expect(t, view.has_post_ffw_norm, "post FFN norm is optional but present here")
		testing.expect_value(t, view.attn_norm.rows, 1)
		testing.expect_value(t, view.attn_norm.cols, 2048)
		testing.expect_value(t, view.ffn_gate.rows, 7680)
		testing.expect_value(t, view.ffn_gate.cols, 2048)
		testing.expect_value(t, view.ffn_down.rows, 2048)
		testing.expect_value(t, view.ffn_down.cols, 7680)
	}
	testing.expect_value(t, shortconv, LFM3_EXPECTED_SHORTCONV_LAYERS)
	testing.expect_value(t, full, LFM3_EXPECTED_FULL_LAYERS)
	testing.expect_value(t, swa, LFM3_EXPECTED_SWA_LAYERS)

	// The 5 SWA layers are 4, 8, 12, 16 and 20, and ShortConv covers the even
	// index zero plus every odd index.
	testing.expect_value(t, lfm3_layer_kind(cfg, 0), LFM3_Layer_Kind.ShortConv)
	testing.expect_value(t, lfm3_layer_kind(cfg, 2), LFM3_Layer_Kind.Full_Attn)
	testing.expect_value(t, lfm3_layer_kind(cfg, 4), LFM3_Layer_Kind.SWA_Attn)
	testing.expect_value(t, lfm3_layer_kind(cfg, 20), LFM3_Layer_Kind.SWA_Attn)
	testing.expect_value(t, lfm3_layer_kind(cfg, 22), LFM3_Layer_Kind.Full_Attn)
	testing.expect_value(t, lfm3_layer_kind(cfg, 23), LFM3_Layer_Kind.ShortConv)

	// The output projection is tied to the token embedding.
	testing.expect(t, weights.output_tied, "this file must tie the output projection")
	testing.expect_value(t, weights.output.info, weights.token_embd.info)
	testing.expect_value(t, weights.output.rows, 128000)
	testing.expect_value(t, weights.output.cols, 2048)
	testing.expect_value(t, weights.token_embd.dtype, tensor.DType.Q6_K)
	testing.expect_value(t, len(weights.token_embd.data), 215040000)

	// ShortConv geometry: the kernel is seven F32 taps per channel, and the input
	// projection produces B, C and x in that order.
	kernel := weights.layers[0].shortconv_conv
	testing.expect_value(t, kernel.dtype, tensor.DType.F32)
	testing.expect_value(t, kernel.rows, 2048)
	testing.expect_value(t, kernel.cols, 7)
	testing.expect_value(t, len(kernel.data), 2048 * 7 * size_of(f32))
	in_proj := weights.layers[0].shortconv_in_proj
	testing.expect_value(t, in_proj.rows, 3 * 2048)
	testing.expect_value(t, in_proj.cols, 2048)
	testing.expect_value(t, in_proj.dtype, tensor.DType.Q4_K)

	// Attention geometry: 16 query heads of 128 and 4 KV heads of 128.
	attn := &weights.layers[2]
	testing.expect_value(t, attn.attn_q.rows, 16 * 128)
	testing.expect_value(t, attn.attn_k.rows, 4 * 128)
	testing.expect_value(t, attn.attn_v.rows, 4 * 128)
	testing.expect_value(t, attn.attn_gate.rows, 16)
	testing.expect_value(t, attn.attn_output.rows, 2048)
	testing.expect_value(t, attn.attn_output.cols, 16 * 128)
	testing.expect_value(t, attn.attn_q_norm.rows, 1)
	testing.expect_value(t, attn.attn_q_norm.cols, 128)
	testing.expect_value(t, attn.attn_k_norm.dtype, tensor.DType.F32)

	// The per-file quantization differences are exactly the ones observed.
	testing.expect_value(t, weights.layers[0].ffn_down.dtype, expected.down_first)
	testing.expect_value(t, weights.layers[2].ffn_down.dtype, expected.down_third)
	testing.expect_value(t, weights.layers[3].ffn_down.dtype, expected.down_late)
	testing.expect_value(t, weights.layers[2].attn_v.dtype, expected.value_first)
	testing.expect_value(t, weights.layers[10].attn_v.dtype, expected.value_late)
	testing.expect_value(t, weights.layers[2].ffn_gate.dtype, tensor.DType.Q4_K)
	testing.expect_value(t, weights.layers[2].attn_q.dtype, tensor.DType.Q4_K)

	// rope_freqs is the partial-RoPE factor vector: 32 ones then 32 poison
	// values, so only the first 64 of 128 dimensions rotate.
	factors, factors_ok := tensor_view_f32(weights.rope_freqs)
	if !testing.expect(t, factors_ok, "rope_freqs must be an F32 view") {
		return
	}
	testing.expect_value(t, len(factors), 64)
	for factor, index in factors {
		if index < 32 {
			testing.expect_value(t, factor, f32(1.0))
		} else {
			testing.expect_value(t, factor, f32(1.0e30))
		}
	}

	// A quantized row packs a whole number of blocks.
	testing.expect_value(t, tensor_view_row_bytes(in_proj), 2048 / 256 * 144)
	testing.expect_value(t, tensor_view_element_count(in_proj), 6144 * 2048)
}

@(test)
test_dtype_mapping :: proc(t: ^testing.T) {
	supported := []Dtype_Case{
		{.F32, .F32},
		{.F16, .F16},
		{.BF16, .BF16},
		{.Q8_0, .Q8_0},
		{.Q4_0, .Q4_0},
		{.Q4_1, .Q4_1},
		{.Q5_0, .Q5_0},
		{.Q5_1, .Q5_1},
		{.Q8_1, .Q8_1},
		{.Q2_K, .Q2_K},
		{.Q3_K, .Q3_K},
		{.Q4_K, .Q4_K},
		{.Q5_K, .Q5_K},
		{.Q6_K, .Q6_K},
		{.Q8_K, .Q8_K},
		{.IQ4_XS, .IQ4_XS},
		{.IQ4_NL, .IQ4_NL},
		{.IQ1_M, .IQ1_M},
		{.IQ1_S, .IQ1_S},
		{.IQ2_XXS, .IQ2_XXS},
		{.IQ2_XS, .IQ2_XS},
		{.IQ2_S, .IQ2_S},
		{.IQ3_XXS, .IQ3_XXS},
		{.IQ3_S, .IQ3_S},
		{.TQ1_0, .TQ1_0},
		{.TQ2_0, .TQ2_0},
		{.MXFP4, .MXFP4},
		{.NVFP4, .NVFP4},
		{.Q1_0, .Q1_0},
		{.Q2_0, .Q2_0},
		{.F8_E4M3, .F8_E4M3},
		{.I32, .I32},
	}
	for entry in supported {
		got, ok := dtype_from_ggml(entry.ggml)
		testing.expectf(t, ok, "%v must map to a dtype", entry.ggml)
		testing.expect_value(t, got, entry.dtype)
	}

	unsupported := []gguf.GGML_Type{.I8, .I16, .I64, .F64}
	for kind in unsupported {
		_, ok := dtype_from_ggml(kind)
		testing.expectf(t, !ok, "%v must be rejected", kind)
	}
}

@(test)
test_lfm3_tensor_view_weight_types :: proc(t: ^testing.T) {
	file: gguf.File
	info := gguf.Tensor{type = .I32, n_dims = 2, dims = {256, 1, 0, 0}}
	_, err := tensor_view_of(&file, &info)
	testing.expect_value(t, err, LFM3_Error.Invalid_Tensor_Type)
	info.type = .Q8_K
	_, err = tensor_view_of(&file, &info)
	testing.expect_value(t, err, LFM3_Error.Unmapped_Tensor)
}

@(test)
test_tensor_view_helpers :: proc(t: ^testing.T) {
	values := []f32{1, 2, 3, 4, 5, 6}
	bytes := (cast([^]u8)raw_data(values))[:len(values) * size_of(f32)]
	view := Tensor_View {
		data  = bytes,
		dtype = .F32,
		rows  = 2,
		cols  = 3,
	}
	testing.expect_value(t, tensor_view_element_count(view), 6)
	testing.expect_value(t, tensor_view_row_bytes(view), 3 * size_of(f32))

	floats, ok := tensor_view_f32(view)
	if !testing.expect(t, ok, "an F32 view must expose float words") {
		return
	}
	testing.expect_value(t, len(floats), 6)
	testing.expect_value(t, floats[5], f32(6))

	// A quantized payload has no float view, and a truncated F32 payload neither.
	quantized := view
	quantized.dtype = .Q6_K
	_, quantized_ok := tensor_view_f32(quantized)
	testing.expect(t, !quantized_ok, "a quantized view has no float words")
	truncated := view
	truncated.data = bytes[:len(bytes) - 1]
	_, truncated_ok := tensor_view_f32(truncated)
	testing.expect(t, !truncated_ok, "a rounded-down payload has no whole float words")
}

@(test)
test_config_validation :: proc(t: ^testing.T) {
	kv_heads := []i32{0, 4, 4}
	pattern := []bool{false, false, true}
	cfg := LFM3_Config {
		block_count            = 3,
		context_length         = 64,
		embedding_length       = 8,
		feed_forward_length    = 16,
		head_count             = 4,
		head_count_kv          = kv_heads,
		key_length             = 4,
		value_length           = 4,
		rope_dim               = 4,
		rope_freq_base         = 1.0e6,
		rope_freq_base_swa     = 1.0e4,
		rms_epsilon            = 1.0e-5,
		sliding_window         = 4,
		sliding_window_pattern = pattern,
		shortconv_l_cache      = 7,
		vocab_size             = 32,
	}
	testing.expect_value(t, lfm3_config_validate(&cfg), LFM3_Error.None)
	testing.expect_value(t, lfm3_layer_kind(&cfg, 0), LFM3_Layer_Kind.ShortConv)
	testing.expect_value(t, lfm3_layer_kind(&cfg, 1), LFM3_Layer_Kind.Full_Attn)
	testing.expect_value(t, lfm3_layer_kind(&cfg, 2), LFM3_Layer_Kind.SWA_Attn)
	testing.expect_value(t, lfm3_kv_dim(&cfg, 1), 16)

	// A per-layer array shorter than the layer count, an odd RoPE width, and a KV
	// head count above the query head count are all rejected.
	short_kv := cfg
	short_kv.head_count_kv = kv_heads[:2]
	testing.expect_value(t, lfm3_config_validate(&short_kv), LFM3_Error.Invalid_Metadata)

	odd_rope := cfg
	odd_rope.rope_dim = 3
	testing.expect_value(t, lfm3_config_validate(&odd_rope), LFM3_Error.Invalid_Metadata)

	wide_kv := cfg
	wide_kv.head_count_kv = []i32{0, 8, 8}
	testing.expect_value(t, lfm3_config_validate(&wide_kv), LFM3_Error.Invalid_Metadata)

	no_cache := cfg
	no_cache.shortconv_l_cache = 1
	testing.expect_value(t, lfm3_config_validate(&no_cache), LFM3_Error.Invalid_Metadata)

	testing.expect_value(t, lfm3_config_validate(nil), LFM3_Error.Invalid_Metadata)
}

@(test)
test_weights_load_rejects_cold_file :: proc(t: ^testing.T) {
	lfm3_q4_k_s_path := modeldir.resolve(LFM3_Q4_K_S_REL)
	if lfm3_q4_k_s_path == "" {
		return
	}
	// The geometry parses from a cold descriptor, but the tensor payloads have no
	// mapping to hand out, so loading must fail instead of returning empty views.
	file, open_err := gguf.open(lfm3_q4_k_s_path, .Cold_Fd)
	if !testing.expectf(t, open_err == .None, "open cold %s: %v", lfm3_q4_k_s_path, open_err) {
		return
	}
	defer gguf.close(file)

	_, load_err := lfm3_weights_load(file, context.allocator)
	testing.expect_value(t, load_err, LFM3_Error.Unmapped_Tensor)

	cfg, cfg_err := lfm3_config_from_file(file)
	if !testing.expectf(t, cfg_err == .None, "cold config parse: %s", lfm3_error_string(cfg_err)) {
		return
	}
	lfm3_config_destroy(&cfg)
}

@(private)
lfm3_test_kv_heads := [3]i32{0, 4, 4}

@(private)
lfm3_test_pattern := [3]bool{false, false, true}

// lfm3_test_file builds an in-memory metadata table with the mandatory LFM3
// geometry keys plus `extra`.
@(private)
lfm3_test_file :: proc(file: ^gguf.File, extra: []gguf.KV) {
	file.kv_index = make(map[string]int, context.temp_allocator)
	file.kvs = make([dynamic]gguf.KV, context.temp_allocator)
	file.tensor_index = make(map[string]u32, context.temp_allocator)
	file.tensors = make([dynamic]gguf.Tensor, context.temp_allocator)
	base := []gguf.KV{
		{"general.architecture", "lfm3"},
		{"lfm3.block_count", i32(3)},
		{"lfm3.context_length", i32(64)},
		{"lfm3.embedding_length", i32(8)},
		{"lfm3.feed_forward_length", i32(16)},
		{"lfm3.attention.head_count", i32(4)},
		{"lfm3.attention.key_length", i32(4)},
		{"lfm3.attention.value_length", i32(4)},
		{"lfm3.rope.dimension_count", i32(4)},
		{"lfm3.attention.sliding_window", i32(4)},
		{"lfm3.shortconv.l_cache", i32(7)},
		{"lfm3.rope.freq_base", f32(1.0e6)},
		{"lfm3.rope.freq_base_swa", f32(1.0e4)},
		{"lfm3.attention.layer_norm_rms_epsilon", f32(1.0e-5)},
		{"lfm3.attention.head_count_kv", gguf.Array{elem = .I32, count = 3, data = lfm3_test_kv_heads[:]}},
		{"lfm3.attention.sliding_window_pattern", gguf.Array{elem = .Bool, count = 3, data = lfm3_test_pattern[:]}},
	}
	for kv in base {
		file.kv_index[kv.key] = len(file.kvs)
		append(&file.kvs, kv)
	}
	for kv in extra {
		file.kv_index[kv.key] = len(file.kvs)
		append(&file.kvs, kv)
	}
}

@(test)
test_lfm3_config_decision_metadata :: proc(t: ^testing.T) {
	// A generative file omits the new keys: causal defaults to true, the decision
	// type is empty, temperatures default to one and there are no tables.
	file: gguf.File
	lfm3_test_file(&file, nil)
	plain, plain_err := lfm3_config_from_file(&file, context.temp_allocator)
	if !testing.expect_value(t, plain_err, LFM3_Error.None) {
		return
	}
	defer lfm3_config_destroy(&plain, context.temp_allocator)
	testing.expect(t, plain.causal, "generative LFM3 must default to causal")
	testing.expect_value(t, plain.decision_type, "")
	testing.expect_value(t, plain.decision_temperature_noul, f32(1))
	testing.expect_value(t, plain.decision_temperature_choice, f32(1))
	testing.expect_value(t, plain.decision_temperature_score, f32(1))
	testing.expect_value(t, len(plain.decision_calibration), 0)

	// d1 metadata sets causal=false, the decision type, per-type temperatures
	// and optional calibration tables.
	table_values := make([]f32, 6, context.temp_allocator)
	copy(table_values, []f32{0, 0.05, 0.25, 0.5, 1, 0.95})
	extra := []gguf.KV{
		{"lfm3.attention.causal", false},
		{"lfm3.decision.type", "lfm3-d1"},
		{"lfm3.decision.temperature.choice", f32(1.3373984)},
		{"lfm3.decision.temperature.noul", f32(1.3373984)},
		{"lfm3.decision.temperature.score", f32(1.3373984)},
		{"lfm3.decision.calibration.multiple", gguf.Array{elem = .F32, count = 6, data = table_values}},
	}
	lfm3_test_file(&file, extra)
	decoded, decoded_err := lfm3_config_from_file(&file, context.temp_allocator)
	if !testing.expect_value(t, decoded_err, LFM3_Error.None) {
		return
	}
	defer lfm3_config_destroy(&decoded, context.temp_allocator)
	testing.expect(t, !decoded.causal, "d1 must be non-causal")
	testing.expect_value(t, decoded.decision_type, "lfm3-d1")
	testing.expect_value(t, decoded.decision_temperature_noul, f32(1.3373984))
	testing.expect_value(t, decoded.decision_temperature_choice, f32(1.3373984))
	testing.expect_value(t, decoded.decision_temperature_score, f32(1.3373984))
	if !testing.expect_value(t, len(decoded.decision_calibration), 1) {
		return
	}
	table := decoded.decision_calibration[0]
	testing.expect_value(t, table.name, "multiple")
	testing.expect_value(t, len(table.knots), 3)
	testing.expect_value(t, table.knots[0], LFM3_Calibration_Pair{raw = 0, calibrated = 0.05})
	testing.expect_value(t, table.knots[2], LFM3_Calibration_Pair{raw = 1, calibrated = 0.95})

	// A calibration array with an odd count, a non-float array and a negative
	// temperature are invalid metadata.
	lfm3_test_file(&file, {{"lfm3.decision.calibration.bad", gguf.Array{elem = .F32, count = 3, data = make([]f32, 3, context.temp_allocator)}}})
	bad, bad_err := lfm3_config_from_file(&file, context.temp_allocator)
	lfm3_config_destroy(&bad, context.temp_allocator)
	testing.expect_value(t, bad_err, LFM3_Error.Invalid_Metadata)

	lfm3_test_file(&file, {{"lfm3.decision.calibration.bad", gguf.Array{elem = .I32, count = 2, data = make([]i32, 2, context.temp_allocator)}}})
	bad, bad_err = lfm3_config_from_file(&file, context.temp_allocator)
	lfm3_config_destroy(&bad, context.temp_allocator)
	testing.expect_value(t, bad_err, LFM3_Error.Invalid_Metadata)

	lfm3_test_file(&file, {{"lfm3.decision.temperature.noul", f32(-1)}})
	bad, bad_err = lfm3_config_from_file(&file, context.temp_allocator)
	lfm3_config_destroy(&bad, context.temp_allocator)
	testing.expect_value(t, bad_err, LFM3_Error.Invalid_Metadata)

	lfm3_test_file(&file, {{"lfm3.attention.causal", "no"}})
	bad, bad_err = lfm3_config_from_file(&file, context.temp_allocator)
	lfm3_config_destroy(&bad, context.temp_allocator)
	testing.expect_value(t, bad_err, LFM3_Error.Invalid_Metadata)
}

@(test)
test_lfm3_d1_config_from_model :: proc(t: ^testing.T) {
	path := modeldir.d1_path()
	if path == "" {
		return
	}
	file, open_err := gguf.open(path, .Cold_Fd)
	if !testing.expectf(t, open_err == .None, "open %s: %v", path, open_err) {
		return
	}
	defer gguf.close(file)
	cfg, cfg_err := lfm3_config_from_file(file)
	if !testing.expectf(t, cfg_err == .None, "parse d1 config: %s", lfm3_error_string(cfg_err)) {
		return
	}
	defer lfm3_config_destroy(&cfg)
	testing.expect(t, !cfg.causal, "d1 must set lfm3.attention.causal=false")
	testing.expect_value(t, cfg.decision_type, "lfm3-d1")
	testing.expect(t, cfg.decision_temperature_noul == f32(1.3373984098434448), "noul temperature")
	testing.expect(t, cfg.decision_temperature_choice == f32(1.3373984098434448), "choice temperature")
	testing.expect(t, cfg.decision_temperature_score == f32(1.3373984098434448), "score temperature")
	testing.expect_value(t, len(cfg.decision_calibration), 0)
}
