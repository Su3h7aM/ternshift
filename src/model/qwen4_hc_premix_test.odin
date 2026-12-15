package model

import "core:testing"
import tensor "../tensor"

@(private)
qwen4_hc_premix_test_set_head_dtype :: proc(fx: ^Qwen4_Vk_Hybrid_Fixture, dtype: tensor.DType, seed: u64) {
	shape := fx.shape
	hidden := shape.streams*shape.width
	rng := Qwen4_Vk_Hybrid_Rng{state = seed}
	fx.weights.output_hc_down = qwen4_vk_hybrid_fixture_tensor(&fx^, &rng, shape.low_rank, hidden, dtype, -0.1, 0.1)
	fx.weights.output_hc_up = qwen4_vk_hybrid_fixture_tensor(&fx^, &rng, hidden, shape.low_rank, dtype, -0.1, 0.1)
}

@(private)
qwen4_hc_premix_test_set_layer_dtype :: proc(fx: ^Qwen4_Vk_Hybrid_Fixture, dtype: tensor.DType, seed: u64) {
	shape := fx.shape
	hidden := shape.streams*shape.width
	rng := Qwen4_Vk_Hybrid_Rng{state = seed}
	for &block in fx.weights.blocks {
		block.hc_attn_down_inject = qwen4_vk_hybrid_fixture_tensor(&fx^, &rng, shape.low_rank+shape.streams, hidden, dtype, -0.1, 0.1)
		block.hc_attn_up = qwen4_vk_hybrid_fixture_tensor(&fx^, &rng, hidden, shape.low_rank, dtype, -0.1, 0.1)
		block.hc_ffn_down_inject = qwen4_vk_hybrid_fixture_tensor(&fx^, &rng, shape.low_rank+shape.streams, hidden, dtype, -0.1, 0.1)
		block.hc_ffn_up = qwen4_vk_hybrid_fixture_tensor(&fx^, &rng, hidden, shape.low_rank, dtype, -0.1, 0.1)
	}
}

// The fused HC pre-mix must reproduce the separate norm/down/SiLU/up/mix
// dispatch sequence bit for bit on the synthetic fixture: the fused kernels
// deliberately keep the standalone GEMV lane mapping and accumulation order,
// and rebuild the normalized activation with the same multiply order.
@(test)
test_qwen4_vk_hybrid_hc_premix_fused_matches_separate_bitwise :: proc(t: ^testing.T) {
	cases := [?]struct {
		layer: tensor.DType,
		head:  tensor.DType,
	}{
		{.Q8_0, .Q8_0},
		{.Q8_0, .BF16},
		{.BF16, .BF16},
		{.F32, .F32},
	}
	shape := QWEN4_VK_HYBRID_BATCH_SHAPE
	shape.low_rank = 256
	for tc, case_index in cases {
		fx: Qwen4_Vk_Hybrid_Fixture
		if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx, shape), "batch fixture must build") {
			return
		}
		if tc.layer != .Q8_0 {
			qwen4_hc_premix_test_set_layer_dtype(&fx, tc.layer, 0x4843_0000+u64(case_index)*16+1)
		}
		if tc.head != .Q8_0 {
			qwen4_hc_premix_test_set_head_dtype(&fx, tc.head, 0x4843_0000+u64(case_index)*16+2)
		}
		cfg := &fx.weights.cfg
		vocab := cfg.vocab_size
		hidden := fx.state.hidden
		tokens := [4]i32{3, 7, 11, 5}
		want_logits := make([]f32, len(tokens)*vocab)
		want_res := make([]f32, len(tokens)*hidden)
		got_logits := make([]f32, len(tokens)*vocab)
		got_res := make([]f32, len(tokens)*hidden)
		run_ok := true
		for fused in ([2]bool{false, true}) {
			executor: Qwen4_Vk_Hybrid_Executor
			if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
				qwen4_vk_hybrid_destroy(&executor)
				run_ok = false
				break
			}
			if !executor.trunk_enabled {
				qwen4_vk_hybrid_destroy(&executor)
				run_ok = false
				break
			}
			if fused {
				sets_ok := true
				for &layer in executor.layers {
					if layer.hc_attn.fused_prep == 0 || layer.hc_attn.fused_down == 0 || layer.hc_attn.fused_up == 0 ||
					   layer.hc_ffn.fused_prep == 0 || layer.hc_ffn.fused_down == 0 || layer.hc_ffn.fused_up == 0 {
						sets_ok = false
					}
				}
				if executor.head_hc.fused_prep == 0 || executor.head_hc.fused_down == 0 || executor.head_hc.fused_up == 0 {
					sets_ok = false
				}
				if !testing.expectf(t, sets_ok, "%v/%v fixture must enable the fused HC pre-mix sets", tc.layer, tc.head) {
					qwen4_vk_hybrid_destroy(&executor)
					run_ok = false
					break
				}
			} else {
				for &layer in executor.layers {
					layer.hc_attn.fused_prep = 0
					layer.hc_attn.fused_down = 0
					layer.hc_attn.fused_up = 0
					layer.hc_ffn.fused_prep = 0
					layer.hc_ffn.fused_down = 0
					layer.hc_ffn.fused_up = 0
				}
				executor.head_hc.fused_prep = 0
				executor.head_hc.fused_down = 0
				executor.head_hc.fused_up = 0
			}
			if !qwen4_vk_hybrid_test_make_resident(t, &executor) {
				qwen4_vk_hybrid_destroy(&executor)
				run_ok = false
				break
			}
			qwen4_state_reset(&fx.state)
			run_ok = true
			for token, index in tokens {
				logits, err := qwen4_vk_hybrid_forward_token(
					&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, token, index,
				)
				if !testing.expectf(t, err == .None, "%v/%v fused=%v token %d: %s",
					tc.layer, tc.head, fused, index, qwen4_vk_hybrid_error_string(err)) {
					run_ok = false
					break
				}
				dst_logits := want_logits if !fused else got_logits
				dst_res := want_res if !fused else got_res
				copy(dst_logits[index*vocab:][:vocab], logits)
				copy(dst_res[index*hidden:][:hidden], fx.state.res_hc[:hidden])
			}
			qwen4_vk_hybrid_destroy(&executor)
			if !run_ok {
				break
			}
		}
		if !run_ok {
			delete(want_logits)
			delete(want_res)
			delete(got_logits)
			delete(got_res)
			qwen4_vk_hybrid_fixture_destroy(&fx)
			continue
		}
		for value, index in got_logits {
			if !testing.expectf(t, transmute(u32)value == transmute(u32)want_logits[index],
				"%v/%v logit %d differs: fused %v separate %v", tc.layer, tc.head, index, value, want_logits[index]) {
				break
			}
		}
		for value, index in got_res {
			if !testing.expectf(t, transmute(u32)value == transmute(u32)want_res[index],
				"%v/%v residual %d differs: fused %v separate %v", tc.layer, tc.head, index, value, want_res[index]) {
				break
			}
		}
		delete(want_logits)
		delete(want_res)
		delete(got_logits)
		delete(got_res)
		qwen4_vk_hybrid_fixture_destroy(&fx)
	}
}
