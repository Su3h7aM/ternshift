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
	startup_budget := QWEN4_PREFILL_STARTUP_WORK
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, false, startup_budget), 512)
	testing.expect(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 65536-512, false, startup_budget) < 512)
	testing.expect(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, true, startup_budget) < 16)
	testing.expect(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, false, 0) < 100)
	ctx.low_priority = true
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, false, startup_budget), 128)
	testing.expect(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 65536-512, false, startup_budget) < 128)
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, true, startup_budget), 1)
	ctx.caps.max_compute_workgroup_count[1] = 64
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, false, startup_budget), 64)
	ctx.caps.max_compute_workgroup_count[1] = 0
	ctx.low_priority = false

	work := qwen4_vk_hybrid_prefill_work(&cfg, 512, false, index_cost = 4) * 512
	budget := qwen4_vk_hybrid_prefill_budget_after_sample(startup_budget, work, 250_000_000)
	testing.expect_value(t, budget, work / 2)
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, false, budget), 256)
	testing.expect_value(t, qwen4_vk_hybrid_prefill_budget_after_sample(budget, work / 2, 60_000_000), budget)
	ctx.caps.max_compute_workgroup_count[1] = 64
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, false, startup_budget), 64)
}
