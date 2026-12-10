package model

import "core:testing"
import "../vk"

@(test)
test_qwen4_prefill_row_budgets :: proc(t: ^testing.T) {
	ratios := [?]i32{4}
	cfg := Qwen4_Config{
		embedding_length = 2048,
		head_count = 16,
		key_length = 256,
		value_length = 256,
		ssm_state_size = 128,
		ssm_inner_size = 4096,
		ssm_time_step_rank = 32,
		indexer_head_count = 4,
		indexer_key_length = 128,
		expert_ff_len = 512,
		expert_used_count = 8,
		vocab_size = 248320,
		compress_ratios = ratios[:],
	}
	ctx: vk.Compute_Context
	budget: vk.Submit_Budget
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, false, &budget), 1)
	budget.work = budget.class_max
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, false, &budget), 512)
	testing.expect(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 65536-512, false, &budget) < 512)
	ctx.low_priority = true
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, false, &budget), 1)
	budget.work = budget.class_max
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, false, &budget), 128)
	testing.expect(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 65536-512, false, &budget) < 128)
	score_budget: vk.Submit_Budget
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, true, &score_budget), 1)
	testing.expect_value(t, score_budget.class_max, vk.BALANCED_PREFILL_WORK)
	ctx.caps.max_compute_workgroup_count[1] = 64
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, false, &budget), 64)
}
