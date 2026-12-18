package model

import gguf "../gguf"
import "core:fmt"
import "core:mem/virtual"
import "core:slice"
import "core:testing"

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

// The device forward runs the same f32 math as the CPU in another summation
// order. Layers 0 and 2 of the synthetic model have no post norms, so this
// also covers the fused residual norm's placeholder `post_w` binding, which a
// stray multiply turned into a 0.98 hidden cosine and a large logit error.
@(test)
test_lfm3_vk_cpu_parity_no_post_norm :: proc(t: ^testing.T) {
	m: Synthetic_Model
	if !synthetic_open(t, &m) {
		return
	}
	defer synthetic_close(&m)
	ex: LFM3_Vk_Executor
	if !lfm3_vk_parity_test_init(&ex, &m) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	tokens := SYNTHETIC_TOKENS
	want: [SYNTHETIC_VOCAB]f32
	copy(
		want[:],
		lfm3_forward_batch(&m.weights, &m.state_a, &m.scratch, &m.pool, tokens[:1], 0, true),
	)
	ids := [1]u32{u32(tokens[0])}
	got, err := lfm3_vk_forward_batch(&ex, ids[:], 0, true)
	if !testing.expectf(t, err == .None, "forward: %s", lfm3_vk_error_string(err)) {
		return
	}
	cosine := forward_test_cosine(got, want[:])
	worst := lfm3_vk_parity_test_worst(got, want[:])
	testing.expectf(
		t,
		cosine >= 0.99999 && worst <= 2e-3,
		"logits cosine %v worst %v",
		cosine,
		worst,
	)
}
