package model

import "core:slice"
import "core:testing"
import modeldir "../modeldir"
import "../vk"

@(test)
test_lfm3_vk_attn_prefill_selection :: proc(t: ^testing.T) {
	ex: LFM3_Vk_Executor
	cfg := LFM3_Config{key_length = 128}

	testing.expect(t, !lfm3_vk_attn_prefill_ok(&ex, &cfg), "missing optional pipeline must use fallback")
	ex.pipes.attn_prefill.pipeline = 1
	testing.expect(t, lfm3_vk_attn_prefill_ok(&ex, &cfg), "loaded optional pipeline must be selected")

	cfg.key_length = LFM3_VK_ATTN_PREFILL_MAX_HEAD_DIM + 4
	testing.expect(t, !lfm3_vk_attn_prefill_ok(&ex, &cfg), "head above tiled limit must use fallback")
	cfg.key_length = 126
	testing.expect(t, !lfm3_vk_attn_prefill_ok(&ex, &cfg), "non-vector-aligned head must use fallback")
}

@(test)
test_lfm3_vk_balanced_prefill_plan :: proc(t: ^testing.T) {
	ex: LFM3_Vk_Executor
	ex.ctx.low_priority = true
	ex.cfg.embedding_length = 2048
	ex.cfg.feed_forward_length = 8192
	ex.cfg.head_count = 16
	ex.cfg.key_length = 128
	ex.cfg.value_length = 128
	ex.cfg.block_count = 2
	head_count_kv := [2]i32{0, 4}
	ex.cfg.head_count_kv = head_count_kv[:]
	testing.expect_value(t, lfm3_vk_prefill_rows(&ex, 512, 0, false), 64)
	testing.expect_value(t, lfm3_vk_prefill_rows(&ex, 512, 1984, false), 64)
	testing.expect_value(t, lfm3_vk_prefill_rows(&ex, 512, 8192, false), 32)
	budget := &ex.prefill_budgets[0]
	testing.expect_value(t, budget.policy.target_ns, u64(15_000_000))
	work := lfm3_vk_prefill_work(&ex.cfg, 2048, false)
	vk.submit_budget_observe(budget, work, 64, {96_000_000, 8, 16_000_000})
	testing.expect_value(t, lfm3_vk_prefill_rows(&ex, 512, 1984, false), 32)
	testing.expect_value(t, ex.prefill_budgets[1].work, vk.BALANCED_PREFILL_WORK)
	testing.expect_value(t, ex.prefill_budgets[1].policy.target_ns, u64(16_000_000))
	testing.expect_value(t, lfm3_vk_prefill_rows(&ex, 17, 0, false), 17)
	ex.ctx.caps.max_compute_workgroup_count[1] = 32
	testing.expect_value(t, lfm3_vk_prefill_rows(&ex, 512, 0, false), 32)
	testing.expect_value(t, lfm3_vk_prefill_slice_end(0, 10), 4)
	testing.expect_value(t, lfm3_vk_prefill_slice_end(4, 10), 8)
	testing.expect_value(t, lfm3_vk_prefill_slice_end(8, 10), 10)
}

@(test)
test_lfm3_vk_reset_reseeds_prefill :: proc(t: ^testing.T) {
	ex := LFM3_Vk_Executor{kernels_ready = true}
	ex.cfg.embedding_length = 2048
	ex.cfg.feed_forward_length = 8192
	testing.expect_value(t, lfm3_vk_prefill_rows(&ex, 512, 0, false), 512)
	ex.prefill_budgets[0].work = 1
	ex.prefill_budgets[1].work = 1
	testing.expect_value(t, lfm3_vk_reset(&ex), LFM3_Vk_Error.None)
	testing.expect_value(t, lfm3_vk_prefill_rows(&ex, 512, 0, true), 128)
	testing.expect_value(t, ex.prefill_budgets[1].work, vk.PERFORMANCE_PREFILL_WORK)
	testing.expect_value(t, ex.prefill_budgets[0].policy.target_ns, u64(45_000_000))
	ex.prefill_budgets[0].work = 1
	ex.ctx.low_priority = true
	testing.expect_value(t, lfm3_vk_prefill_rows(&ex, 512, 0, false), 64)
	testing.expect_value(t, ex.prefill_budgets[1].work, vk.BALANCED_PREFILL_WORK)
}

@(test)
test_lfm3_vk_prefill_gather_limit :: proc(t: ^testing.T) {
	ex: LFM3_Vk_Executor
	ex.cfg.embedding_length = 2048
	ex.cfg.feed_forward_length = 7680
	ex.ctx.caps.max_compute_workgroup_count[0] = 16_384
	ex.token_embd.dtype = .Q6_K
	testing.expect_value(t, lfm3_vk_prefill_rows(&ex, 512, 0, false), 512)
	ex.token_embd.dtype = .Q8_0
	testing.expect_value(t, lfm3_vk_prefill_rows(&ex, 512, 0, false), 256)
}

@(test)
test_lfm3_vk_wide_prefill_plan :: proc(t: ^testing.T) {
	ex: LFM3_Vk_Executor
	ex.cfg.embedding_length = 2048
	ex.cfg.feed_forward_length = 7680
	ex.cfg.head_count = 16
	ex.cfg.key_length = 128
	ex.cfg.value_length = 128
	ex.cfg.block_count = 1
	head_count_kv := [1]i32{4}
	ex.cfg.head_count_kv = head_count_kv[:]
	testing.expect_value(t, lfm3_vk_prefill_rows(&ex, 512, 0, false), 512)
	testing.expect_value(t, lfm3_vk_prefill_rows(&ex, 512, 1536, false), 512)
	testing.expect(t, lfm3_vk_prefill_rows(&ex, 512, 32_768, false) < 512)
	testing.expect(t, lfm3_vk_prefill_rows(&ex, 512, 0, true) < 512)
	budget := &ex.prefill_budgets[0]
	work := lfm3_vk_prefill_work(&ex.cfg, 512, false)
	vk.submit_budget_observe(budget, work, 512, {500_000_000, 12, 54_000_000})
	testing.expect_value(t, lfm3_vk_prefill_rows(&ex, 512, 512, false), 256)
	testing.expect_value(t, lfm3_vk_prefill_slice_end(4, 5, LFM3_VK_WIDE_PREFILL_LAYERS), 5)
	ex.ctx.low_priority = true
	testing.expect_value(t, lfm3_vk_prefill_rows(&ex, 512, 0, false), 64)
}

@(test)
test_lfm3_vk_wide_prefill_parity :: proc(t: ^testing.T) {
	lfm3_vk_q4_k_s_path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if lfm3_vk_q4_k_s_path == "" {
		return
	}
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_vk_q4_k_s_path, 512, 512, false) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	tokens: [512]u32
	for &token, index in tokens {
		token = LFM3_VK_PROMPT_C2[index % len(LFM3_VK_PROMPT_C2)]
	}
	logits, err := lfm3_vk_forward_batch(&ex, tokens[:], 0, true)
	if !testing.expect_value(t, err, LFM3_Vk_Error.None) {
		return
	}
	expected := slice.clone(logits)
	defer delete(expected)
	if !testing.expect_value(t, lfm3_vk_reset(&ex), LFM3_Vk_Error.None) {
		return
	}
	ex.ctx.low_priority = true
	logits, err = lfm3_vk_forward_batch(&ex, tokens[:], 0, true)
	if testing.expect_value(t, err, LFM3_Vk_Error.None) {
		vk_test_compare_logits(t, "Balanced vs Performance prefill", logits, expected, 0.999999, 0.002)
	}
}

@(test)
test_lfm3_vk_balanced_prefill_parity :: proc(t: ^testing.T) {
	lfm3_vk_q4_k_s_path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if lfm3_vk_q4_k_s_path == "" {
		return
	}
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_vk_q4_k_s_path, 64, LFM3_VK_GEMM_TILE, false) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	tokens: [64]u32
	for &token, index in tokens {
		token = LFM3_VK_PROMPT_C2[index % len(LFM3_VK_PROMPT_C2)]
	}
	reference, err := lfm3_vk_forward_batch(&ex, tokens[:], 0, true)
	if !testing.expect(t, err == .None) {
		return
	}
	expected := slice.clone(reference)
	defer delete(expected)
	if !testing.expect(t, lfm3_vk_reset(&ex) == .None) {
		return
	}
	ex.ctx.low_priority = true
	actual, balanced_err := lfm3_vk_forward_batch(&ex, tokens[:], 0, true)
	if !testing.expect(t, balanced_err == .None) {
		return
	}
	for value, index in actual {
		if !testing.expectf(t, transmute(u32)value == transmute(u32)expected[index], "logit %d differs", index) {
			break
		}
	}
}
