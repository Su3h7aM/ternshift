package model

import gguf "../gguf"
import "core:fmt"
import "core:mem/virtual"
import "core:slice"

@(private)
lfm3_vk_parity_test_info: gguf.Tensor

// lfm3_vk_parity_test_init puts the synthetic model on the device, or skips. The
// upload reads only views that carry a GGUF descriptor and hands mapped pages
// back to the kernel (madvise over whole pages), so it gets private page-backed
// copies of the payloads with a stand-in descriptor and the heap stays intact.
@(private)
lfm3_vk_parity_test_init :: proc(ex: ^LFM3_Vk_Executor, m: ^Synthetic_Model) -> bool {
	copies: [dynamic][]u8
	defer {
		for bytes in copies {
			virtual.release(raw_data(bytes), uint(len(bytes)))
		}
		delete(copies)
	}
	own :: proc(copies: ^[dynamic][]u8, view: ^Tensor_View) {
		if view.data == nil {
			return
		}
		pages, err := virtual.reserve_and_commit(uint(len(view.data)))
		ensure(err == nil, "test weight copy")
		copy(pages, view.data)
		view.data = pages[:len(view.data)]
		view.info = &lfm3_vk_parity_test_info
		append(copies, pages)
	}
	weights := m.weights
	weights.layers = slice.clone(m.weights.layers)
	defer delete(weights.layers)
	own(&copies, &weights.token_embd)
	own(&copies, &weights.output)
	own(&copies, &weights.output_norm)
	for &layer in weights.layers {
		views := [?]^Tensor_View {
			&layer.attn_norm,
			&layer.post_attention_norm,
			&layer.ffn_norm,
			&layer.post_ffw_norm,
			&layer.ffn_gate,
			&layer.ffn_up,
			&layer.ffn_down,
			&layer.shortconv_conv,
			&layer.shortconv_in_proj,
			&layer.shortconv_out_proj,
			&layer.attn_q,
			&layer.attn_k,
			&layer.attn_v,
			&layer.attn_q_norm,
			&layer.attn_k_norm,
			&layer.attn_gate,
			&layer.attn_output,
		}
		for view in views {
			own(&copies, view)
		}
	}
	options := LFM3_Vk_Options {
		max_seq   = SYNTHETIC_CONTEXT,
		max_batch = LFM3_VK_GEMM_TILE,
	}
	if err := lfm3_vk_init(ex, &weights, options); err != .None {
		fmt.printfln("skipping device test: %s", lfm3_vk_error_string(err))
		return false
	}
	return true
}

// lfm3_vk_parity_test_worst is the largest absolute difference relative to the
// largest reference magnitude.
@(private)
lfm3_vk_parity_test_worst :: proc(got, want: []f32) -> f32 {
	worst, scale := f32(0), f32(1e-6)
	for value, index in want {
		worst = max(worst, abs(got[index] - value))
		scale = max(scale, abs(value))
	}
	return worst / scale
}
