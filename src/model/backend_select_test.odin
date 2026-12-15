package model

import "core:strings"
import "core:testing"
import cpu "../cpu"
import gguf "../gguf"
import tensor "../tensor"

// The CPU legality table must match what the CPU kernels really accept, so a
// dtype added to one side cannot silently stay unselectable.
@(test)
test_weight_dtype_cpu_supported_matches_kernels :: proc(t: ^testing.T) {
	scratch: cpu.Scratch
	if !testing.expect_value(t, cpu.scratch_init(&scratch, 0), nil) {
		return
	}
	defer cpu.scratch_destroy(&scratch)
	for dtype in tensor.DType {
		err := cpu.mat_vec_prepare_pair(nil, dtype, dtype, &scratch)
		testing.expectf(
			t,
			(err == .None) == weight_dtype_cpu_supported(dtype),
			"dtype %s: kernels say %v, selection says %v",
			tensor.dtype_name(dtype),
			err,
			weight_dtype_cpu_supported(dtype),
		)
	}
}

// Fallback is only correct if the CPU runs everything the GPU kernels run.
@(test)
test_vulkan_dtypes_are_a_subset_of_cpu_dtypes :: proc(t: ^testing.T) {
	for dtype in tensor.DType {
		if lfm3_vk_dtype_supported(dtype) {
			testing.expectf(t, weight_dtype_cpu_supported(dtype), "%s has a Vulkan kernel but no CPU kernel", tensor.dtype_name(dtype))
		}
	}
}

@(private = "file")
Synthetic_Lfm3 :: struct {
	info:    gguf.Tensor,
	layers:  [2]LFM3_Layer_Weights,
	weights: LFM3_Weights,
}

// synthetic_lfm3 builds weights with a ShortConv layer and an attention layer
// whose matrices all share `dtype`. Nothing is mapped: only the dtype and the
// presence of each view matter to the selection.
@(private = "file")
synthetic_lfm3 :: proc(s: ^Synthetic_Lfm3, dtype: tensor.DType) {
	view := Tensor_View{info = &s.info, dtype = dtype}
	s.layers[0] = {
		kind               = .ShortConv,
		ffn_gate           = view,
		ffn_up             = view,
		ffn_down           = view,
		shortconv_in_proj  = view,
		shortconv_out_proj = view,
	}
	s.layers[1] = {
		kind        = .Full_Attn,
		ffn_gate    = view,
		ffn_up      = view,
		ffn_down    = view,
		attn_q      = view,
		attn_k      = view,
		attn_v      = view,
		attn_gate   = view,
		attn_output = view,
	}
	s.weights = {
		layers      = s.layers[:],
		token_embd  = view,
		output      = view,
		output_tied = true,
	}
}

@(test)
test_lfm3_vulkan_check_accepts_supported_quantizations :: proc(t: ^testing.T) {
	for dtype in tensor.DType {
		if dtype == .I32 || dtype == .U32 {
			continue
		}
		s: Synthetic_Lfm3
		synthetic_lfm3(&s, dtype)
		check := lfm3_vk_weights_check(&s.weights)
		testing.expectf(t, check.count == 0, "%s must run on Vulkan, got %s", tensor.dtype_name(dtype), backend_check_string(check))
		decision := lfm3_backend_select(&s.weights, .Auto)
		testing.expect_value(t, decision.backend, Backend.Vulkan)
		testing.expect(t, !decision.fallback)
		testing.expect_value(t, backend_decision_string(decision, .Auto), "")
	}
}

// The gap names the first blocking tensor in file order and counts the rest.
@(test)
test_lfm3_vulkan_check_reports_mixed_quantization :: proc(t: ^testing.T) {
	s: Synthetic_Lfm3
	synthetic_lfm3(&s, .Q4_K)
	s.layers[1].attn_v.dtype = .I32
	s.layers[1].ffn_down.dtype = .U32
	check := lfm3_vk_weights_check(&s.weights)
	testing.expect_value(t, check.count, 2)
	testing.expect_value(t, check.first.layer, 1)
	testing.expect_value(t, check.first.role, "ffn_down")
	testing.expect_value(t, check.first.dtype, tensor.DType.U32)
	testing.expect_value(t, backend_check_string(check), "layer 1 ffn_down is stored as U32, and 1 more")
}

@(test)
test_lfm3_untied_output_formats :: proc(t: ^testing.T) {
	s: Synthetic_Lfm3
	synthetic_lfm3(&s, .Q8_0)
	s.weights.token_embd.dtype = .IQ4_NL
	s.weights.output_tied = false
	s.weights.output.dtype = .F16
	s.layers[1].ffn_down.dtype = .Q5_K
	s.layers[0].ffn_up.dtype = .IQ3_XXS
	testing.expect_value(t, lfm3_backend_select(&s.weights, .Auto).backend, Backend.Vulkan)
	formats := lfm3_vk_formats(&s.weights)
	testing.expect(t, formats.matmul[.Q8_0] && formats.matmul[.F16] && formats.matmul[.IQ3_XXS])
	testing.expect(t, !formats.matmul[.IQ4_NL] && !formats.matmul[.Q4_K])
	testing.expect(t, formats.split[.Q5_K] && !formats.split[.Q8_0])
	s.weights.output.dtype = .I32
	testing.expect_value(t, lfm3_vk_weights_check(&s.weights).first.role, "output")
	s.weights.output_tied = true
	testing.expect(t, lfm3_vk_formats(&s.weights).matmul[.IQ4_NL])
}

@(test)
test_lfm3_vk_dense_formats :: proc(t: ^testing.T) {
	storage: [64]u8
	testing.expect_value(t, lfm3_vk_shader_name(storage[:], "gather", .Q8_0, "_indirect"), "gather_q8_0_indirect.spv")
	testing.expect_value(t, lfm3_vk_embed_values_per_block(.Q8_0), 32)
	testing.expect_value(t, lfm3_vk_embed_values_per_block(.F16), 32)
	testing.expect_value(t, lfm3_vk_embed_values_per_block(.F8_E4M3), 32)
	testing.expect_value(t, lfm3_vk_embed_values_per_block(.MXFP4), 32)
	testing.expect_value(t, lfm3_vk_embed_values_per_block(.NVFP4), 64)
	testing.expect_value(t, lfm3_vk_embed_values_per_block(.Q2_0), 64)
	testing.expect_value(t, lfm3_vk_embed_values_per_block(.Q1_0), 128)
	testing.expect_value(t, lfm3_vk_embed_values_per_block(.Q2_K), 256)
	testing.expect_value(t, VK_GEMV_M_SHADERS[.Q8_0].fixed[4 - 2], "gemv_q8_0_m4.spv")
	testing.expect_value(t, VK_GEMV_M_SHADERS[.TQ1_0].fixed[4 - 2], "")
	testing.expect_value(t, VK_GEMV_M_SHADERS[.Q6_K].variable, "lfm3_gemv_m_q6_k.spv")
	params, groups := lfm3_vk_dense_plan({dtype = .F32, rows = 16, cols = 1536})
	testing.expect_value(t, groups, u32(16))
	testing.expect_value(t, params.lanes_per_row_log2, u32(0))
	testing.expect_value(t, params.reserved[0], u32(1))
}

// A weight neither backend runs is reported for both, never silently converted.
@(test)
test_lfm3_backend_select_rejects_weights_no_backend_runs :: proc(t: ^testing.T) {
	s: Synthetic_Lfm3
	synthetic_lfm3(&s, .Q4_K)
	s.layers[0].ffn_up.dtype = .I32

	for request in Backend_Request {
		decision := lfm3_backend_select(&s.weights, request)
		testing.expect_value(t, decision.backend, Backend.None)
		testing.expect(t, !decision.fallback)
		testing.expect(t, backend_decision_string(decision, request) != "")
	}
	message := backend_decision_string(lfm3_backend_select(&s.weights, .Auto), .Auto)
	testing.expect(t, strings.contains(message, "neither backend"), message)
	testing.expect(t, strings.contains(message, "layer 0 ffn_up is stored as I32"), message)
}

@(test)
test_backend_select_from_checks_table :: proc(t: ^testing.T) {
	gap := Backend_Check{count = 1, first = {reason = .No_Kernel, layer = 3, role = "attn_q", dtype = .Q8_0}}
	cases := []struct {
		request:  Backend_Request,
		vulkan:   Backend_Check,
		cpu:      Backend_Check,
		backend:  Backend,
		fallback: bool,
	} {
		{.Auto, {}, {}, .Vulkan, false},
		{.Auto, gap, {}, .Cpu, true},
		{.Auto, {}, gap, .Vulkan, false},
		{.Auto, gap, gap, .None, false},
		{.Vulkan, {}, gap, .Vulkan, false},
		{.Vulkan, gap, {}, .None, false},
		{.Cpu, gap, {}, .Cpu, false},
		{.Cpu, {}, gap, .None, false},
	}
	for entry, index in cases {
		decision := backend_select_from_checks(entry.request, entry.vulkan, entry.cpu)
		testing.expectf(t, decision.backend == entry.backend, "case %d: backend %v, want %v", index, decision.backend, entry.backend)
		testing.expectf(t, decision.fallback == entry.fallback, "case %d: fallback %v, want %v", index, decision.fallback, entry.fallback)
	}
}

@(test)
test_qwen4_vk_expert_check_names_unsupported_dtype :: proc(t: ^testing.T) {
	info: gguf.Tensor
	view := Tensor_View{info = &info, dtype = .Q4_K}
	blocks: [2]Qwen4_Block_Weights
	for &block in blocks {
		block.ffn_gate_exps = view
		block.ffn_up_exps = view
		block.ffn_down_exps = view
	}
	weights := Qwen4_Weights{blocks = blocks[:]}
	weights.cfg.embedding_length = 2048
	weights.cfg.expert_ff_len = 512
	weights.cfg.expert_count = 64
	router := make([]u8, weights.cfg.expert_count*weights.cfg.embedding_length*size_of(f32))
	defer delete(router)
	for &block in blocks {
		block.ffn_gate_inp = {
			info = &info,
			dtype = .F32,
			rows = weights.cfg.expert_count,
			cols = weights.cfg.embedding_length,
			data = router,
		}
		block.ffn_gate_inp_shexp.dtype = .F32
	}
	executor := Qwen4_Vk_Hybrid_Executor{weights = &weights}
	testing.expect_value(t, qwen4_vk_expert_check(&weights).count, 0)

	blocks[1].ffn_up_exps.dtype = .Q8_0
	testing.expect(t, qwen4_vk_hybrid_weights_supported(&executor))
	testing.expect_value(t, qwen4_vk_expert_check(&weights).count, 0)

	for dtype in tensor.DType {
		blocks[1].ffn_up_exps.dtype = dtype
		supported := qwen4_vk_hybrid_weights_supported(&executor)
		testing.expect_value(t, qwen4_vk_expert_check(&weights).count == 0, supported)
	}
	blocks[1].ffn_up_exps.dtype = .I32
	check := qwen4_vk_expert_check(&weights)
	testing.expect_value(t, check.count, 1)
	testing.expect_value(t, check.first.layer, 1)
	testing.expect_value(t, check.first.role, "ffn_up_exps")
	testing.expect_value(
		t,
		backend_vulkan_blocked_string(check),
		"no Vulkan kernel for the stored weights (layer 1 ffn_up_exps is stored as I32)",
	)
}
