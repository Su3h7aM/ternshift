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
	budgets: [2]vk.Submit_Budget
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, false, &budgets), 512)
	testing.expect_value(t, budgets[0].work, QWEN4_PERFORMANCE_PREFILL_DISPATCH_WORK)
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, false, &budgets), 512)
	// Attention and indexer work per row grow with position, so a full
	// 2048-row Performance chunk shrinks near 64K.
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 2048, 0, false, &budgets), 2048)
	testing.expect(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 2048, 65536-2048, false, &budgets) < 2048)
	ctx.low_priority = true
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, false, &budgets), 128)
	testing.expect_value(t, budgets[0].work, QWEN4_BALANCED_PREFILL_DISPATCH_WORK)
	testing.expect(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 65536-512, false, &budgets) < 128)
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, true, &budgets), 2)
	testing.expect_value(t, budgets[1].work, vk.BALANCED_PREFILL_WORK)
	ctx.caps.max_compute_workgroup_count[1] = 64
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, false, &budgets), 64)
	ctx.low_priority = false
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 512, 0, true, &budgets), 4)
	testing.expect_value(t, budgets[0].work, QWEN4_PERFORMANCE_PREFILL_DISPATCH_WORK)

	plans := [?]struct{balanced: bool, tokens: int, chunks: []int}{
		{false, 92, {92}},
		{false, 505, {505}},
		{true, 92, {92}},
		{true, 505, {128, 128, 128, 121}},
	}
	ctx.caps.max_compute_workgroup_count[1] = 0
	for plan in plans {
		ctx.low_priority = plan.balanced
		budgets = {}
		offset := 0
		for want in plan.chunks {
			rows := qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, plan.tokens-offset, offset, false, &budgets)
			testing.expect_value(t, rows, want)
			offset += rows
			budget := &budgets[0]
			work := qwen4_vk_hybrid_prefill_work(&cfg, offset, false, index_cost = 4)
			vk.submit_budget_observe(budget, work, rows, {budget.policy.target_ns, 4, budget.policy.target_ns / 4})
		}
		testing.expect_value(t, offset, plan.tokens)
	}
}

@(test)
test_qwen4_prefill_restart_reseeds_budgets :: proc(t: ^testing.T) {
	weights: Qwen4_Weights
	state := Qwen4_State{max_seq = 32}
	batch: Qwen4_Vk_Hybrid_Batch
	executor := Qwen4_Vk_Hybrid_Executor{
		weights = &weights,
		batch = &batch,
		trunk_enabled = true,
		max_seq = state.max_seq,
		trunk_bind = {bound = true, state = &state, max_seq = state.max_seq},
	}
	qwen4_vk_hybrid_prefill_rows(&executor.ctx, &weights.cfg, 16, 0, false, &batch.prefill_budgets)
	batch.prefill_budgets[0].work = 1
	batch.prefill_budgets[1].work = 1
	qwen4_state_reset(&state)
	testing.expect_value(t, qwen4_vk_hybrid_bind_trunk(&executor, &state, true), Qwen4_Vk_Hybrid_Error.None)
	qwen4_vk_hybrid_prefill_rows(&executor.ctx, &weights.cfg, 16, 0, true, &batch.prefill_budgets)
	testing.expect_value(t, batch.prefill_budgets[0].work, QWEN4_PERFORMANCE_PREFILL_DISPATCH_WORK)
	testing.expect_value(t, batch.prefill_budgets[1].work, vk.PERFORMANCE_PREFILL_WORK)
}

// Performance allocates the full prefill chunk; Balanced keeps the small one
// and the smaller reserve, so it does not give up expert slabs for rows it
// never runs.
@(test)
test_qwen4_prefill_chunk_follows_profile :: proc(t: ^testing.T) {
	testing.expect_value(t, qwen4_vk_hybrid_batch_chunk_tokens(false), QWEN4_VK_HYBRID_BATCH_MAX_TOKENS)
	testing.expect_value(t, qwen4_vk_hybrid_batch_chunk_tokens(true), QWEN4_VK_HYBRID_BATCH_BALANCED_TOKENS)
	testing.expect(t, QWEN4_BALANCED_PREFILL_ROWS <= QWEN4_VK_HYBRID_BATCH_BALANCED_TOKENS)
	testing.expect_value(t, qwen4_vk_hybrid_batch_reserve_bytes(QWEN4_VK_HYBRID_BATCH_BALANCED_TOKENS), QWEN4_VK_HYBRID_BATCH_RESERVE_BYTES_PER_512)
	testing.expect_value(t, qwen4_vk_hybrid_batch_reserve_bytes(QWEN4_VK_HYBRID_BATCH_MAX_TOKENS), 4*QWEN4_VK_HYBRID_BATCH_RESERVE_BYTES_PER_512)
	performance: Qwen4_Vk_Hybrid_Executor
	balanced: Qwen4_Vk_Hybrid_Executor
	balanced.ctx.low_priority = true
	testing.expect_value(t, qwen4_vk_hybrid_prefill_chunk(&performance), 2048)
	testing.expect_value(t, qwen4_vk_hybrid_prefill_chunk(&balanced), 512)
}
