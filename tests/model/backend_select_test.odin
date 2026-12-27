package model

import "core:strings"
import "core:testing"
import gguf "../gguf"
import tensor "../tensor"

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
