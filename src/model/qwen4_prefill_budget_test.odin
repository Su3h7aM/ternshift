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
	// QSA selection and attention are sliced along tokens, so a full
	// 2048-row Performance chunk stays full near 64K; the position-dependent
	// cost goes into the slice size instead.
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 2048, 0, false, &budgets), 2048)
	testing.expect_value(t, qwen4_vk_hybrid_prefill_rows(&ctx, &cfg, 2048, 65536-2048, false, &budgets), 2048)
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

// QSA slices shrink as the attended positions and index pools grow, never
// fall below one row, and the slice budget reacts to measured submissions.
@(test)
test_qwen4_qsa_slices_follow_position :: proc(t: ^testing.T) {
	work := QWEN4_QSA_SLICE_WORK_PERFORMANCE
	short := qwen4_vk_hybrid_qsa_slice_rows(work, 0, 2048, 4)
	mid := qwen4_vk_hybrid_qsa_slice_rows(work, 2048, 2048, 4)
	long := qwen4_vk_hybrid_qsa_slice_rows(work, 32768-2048, 2048, 4)
	testing.expectf(t, short > mid && mid > long && long >= 1, "slice rows %d, %d, %d", short, mid, long)
	testing.expect_value(t, qwen4_vk_hybrid_qsa_slice_rows(work, 0, 4, 4), 4)
	testing.expect_value(t, qwen4_vk_hybrid_qsa_slice_rows(1, 1 << 20, 2048, 4), 1)
	// The cost grows with position, so a slice at 32K costs no more than the
	// budget allows.
	testing.expect(t, u64(long)*qwen4_vk_hybrid_qsa_row_cost(32768, 4) <= work)

	policy := vk.submit_policy(false)
	batch := Qwen4_Vk_Hybrid_Batch{qsa_slice_work = work}
	qwen4_vk_hybrid_qsa_slice_observe(&batch, policy, work, 97_000_000)
	testing.expect(t, batch.qsa_slice_work < work/2)
	shrunk := batch.qsa_slice_work
	qwen4_vk_hybrid_qsa_slice_observe(&batch, policy, work, 30_000_000)
	testing.expect_value(t, batch.qsa_slice_work, shrunk)
	for _ in 0 ..< 32 {
		qwen4_vk_hybrid_qsa_slice_observe(&batch, policy, work, 10_000_000)
	}
	testing.expect_value(t, batch.qsa_slice_work, 2*work)
}

@(test)
test_qwen4_adaptive_slicing_guards :: proc(t: ^testing.T) {
	batch := Qwen4_Vk_Hybrid_Batch{max_tokens = 2048}

	// Dense/GDN split stays off under the ceiling, latches on above 150 ms,
	// holds through the dead band, and clears only below 25 ms.
	qwen4_vk_hybrid_batch_observe_dense_safety(&batch, 40_000_000)
	testing.expect(t, !batch.gdn_force_split)
	qwen4_vk_hybrid_batch_observe_dense_safety(&batch, 160_000_000)
	testing.expect(t, batch.gdn_force_split)
	qwen4_vk_hybrid_batch_observe_dense_safety(&batch, 40_000_000)
	testing.expect(t, batch.gdn_force_split)
	qwen4_vk_hybrid_batch_observe_dense_safety(&batch, 20_000_000)
	testing.expect(t, !batch.gdn_force_split)

	// Grouped MoE limits start at full Performance sizes, halve above 150 ms
	// down to the safety floor, hold in the dead band, and recover below 50 ms.
	wave_cap, max_tiles := qwen4_vk_hybrid_batch_grouped_limits(&batch, false)
	testing.expect_value(t, wave_cap, 2048)
	testing.expect_value(t, max_tiles, QWEN4_VK_HYBRID_GROUPED_MAX_TILES)
	bal_wave, bal_tiles := qwen4_vk_hybrid_batch_grouped_limits(&batch, true)
	testing.expect_value(t, bal_wave, 512)
	testing.expect_value(t, bal_tiles, 2048)
	qwen4_vk_hybrid_batch_observe_expert_safety(&batch, 180_000_000)
	wave_cap, max_tiles = qwen4_vk_hybrid_batch_grouped_limits(&batch, false)
	testing.expect_value(t, wave_cap, 1024)
	testing.expect_value(t, max_tiles, 4096)
	qwen4_vk_hybrid_batch_observe_expert_safety(&batch, 100_000_000)
	wave_cap, max_tiles = qwen4_vk_hybrid_batch_grouped_limits(&batch, false)
	testing.expect_value(t, wave_cap, 1024)
	testing.expect_value(t, max_tiles, 4096)
	for _ in 0 ..< 8 {
		qwen4_vk_hybrid_batch_observe_expert_safety(&batch, 200_000_000)
	}
	wave_cap, max_tiles = qwen4_vk_hybrid_batch_grouped_limits(&batch, false)
	testing.expect_value(t, wave_cap, QWEN4_VK_HYBRID_GROUPED_MIN_WAVE_ROWS)
	testing.expect_value(t, max_tiles, QWEN4_VK_HYBRID_GROUPED_MIN_MAX_TILES)
	for _ in 0 ..< 8 {
		qwen4_vk_hybrid_batch_observe_expert_safety(&batch, 20_000_000)
	}
	wave_cap, max_tiles = qwen4_vk_hybrid_batch_grouped_limits(&batch, false)
	testing.expect_value(t, wave_cap, 2048)
	testing.expect_value(t, max_tiles, QWEN4_VK_HYBRID_GROUPED_MAX_TILES)
}

@(test)
test_lfm3_tree_adaptive_slice_layers :: proc(t: ^testing.T) {
	ex := LFM3_Vk_Executor{cfg = {block_count = 16}}
	s: LFM3_Vk_Tree_State

	testing.expect_value(t, lfm3_vk_tree_slice_layers(&s, &ex, 0, 16), LFM3_VK_PERFORMANCE_PREFILL_LAYERS)
	testing.expect_value(t, lfm3_vk_tree_slice_layers(&s, &ex, 8192, 16), 4)
	testing.expect_value(t, lfm3_vk_tree_slice_layers(&s, &ex, 16384, 16), 2)

	lfm3_vk_tree_observe_slice(&s, 180_000_000)
	testing.expect_value(t, lfm3_vk_tree_slice_layers(&s, &ex, 0, 16), 4)
	lfm3_vk_tree_observe_slice(&s, 180_000_000)
	testing.expect_value(t, lfm3_vk_tree_slice_layers(&s, &ex, 0, 16), 2)
	lfm3_vk_tree_observe_slice(&s, 180_000_000)
	testing.expect_value(t, lfm3_vk_tree_slice_layers(&s, &ex, 0, 16), 1)
	lfm3_vk_tree_observe_slice(&s, 100_000_000)
	testing.expect_value(t, lfm3_vk_tree_slice_layers(&s, &ex, 0, 16), 1)
	for _ in 0 ..< 8 {
		lfm3_vk_tree_observe_slice(&s, 20_000_000)
	}
	testing.expect_value(t, lfm3_vk_tree_slice_layers(&s, &ex, 0, 16), LFM3_VK_PERFORMANCE_PREFILL_LAYERS)

	ex.ctx.low_priority = true
	testing.expect(t, lfm3_vk_tree_slice_layers(&s, &ex, 0, 16) <= vk.MAX_LAYERS_PER_SUBMIT)
}

// Small verify windows take the single-token GEMV for the formats whose
// GEMV-M measured slower than M single-token passes; larger windows and other
// formats keep GEMV-M or GEMM.
@(test)
test_qwen4_verify_prefers_per_token_gemv :: proc(t: ^testing.T) {
	testing.expect(t, qwen4_vk_hybrid_batch_prefer_per_token(.IQ4_XS, 2))
	testing.expect(t, qwen4_vk_hybrid_batch_prefer_per_token(.IQ4_XS, QWEN4_VK_HYBRID_BATCH_MAX_VERIFY))
	testing.expect(t, !qwen4_vk_hybrid_batch_prefer_per_token(.BF16, 2))
	testing.expect(t, qwen4_vk_hybrid_batch_prefer_per_token(.Q8_0, QWEN4_VK_HYBRID_BATCH_MAX_VERIFY))
	testing.expect(t, !qwen4_vk_hybrid_batch_prefer_per_token(.Q8_0, QWEN4_VK_HYBRID_BATCH_MAX_VERIFY+1))
	testing.expect(t, !qwen4_vk_hybrid_batch_prefer_per_token(.IQ4_XS, QWEN4_VK_HYBRID_BATCH_MAX_VERIFY+1))
	testing.expect(t, !qwen4_vk_hybrid_batch_prefer_per_token(.Q6_K, 2))
	testing.expect(t, !qwen4_vk_hybrid_batch_prefer_per_token(.Q5_K, 2))
	batch: Qwen4_Vk_Hybrid_Batch
	batch.gemv_m_fixed[.Q8_0][4].pipeline = 1
	batch.gemv_m_fixed[.IQ4_XS][3].pipeline = 1
	testing.expect(t, !qwen4_vk_hybrid_batch_prefer_per_token(.Q8_0, 4, &batch))
	testing.expect(t, qwen4_vk_hybrid_batch_prefer_per_token(.IQ4_XS, 3, &batch))
	testing.expect(t, qwen4_vk_hybrid_batch_prefer_per_token(.Q8_0, 3, &batch))
}

// BF16 router storage rounds to nearest even and keeps NaN a NaN.
@(test)
test_qwen4_router_bf16_rounding :: proc(t: ^testing.T) {
	testing.expect_value(t, qwen4_vk_hybrid_bf16_bits(1.0), u16(0x3f80))
	testing.expect_value(t, qwen4_vk_hybrid_bf16_bits(transmute(f32)u32(0x3f808000)), u16(0x3f80)) // tie to even
	testing.expect_value(t, qwen4_vk_hybrid_bf16_bits(transmute(f32)u32(0x3f818000)), u16(0x3f82)) // tie to even, up
	testing.expect_value(t, qwen4_vk_hybrid_bf16_bits(transmute(f32)u32(0x3f808001)), u16(0x3f81))
	testing.expect_value(t, qwen4_vk_hybrid_bf16_bits(-2.5), u16(0xc020))
	nan := qwen4_vk_hybrid_bf16_bits(transmute(f32)u32(0x7f800001))
	testing.expect(t, nan&0x7f80 == 0x7f80 && nan&0x7f != 0)
}

@(test)
test_qwen4_proactive_submission_guardrails :: proc(t: ^testing.T) {
	batch := Qwen4_Vk_Hybrid_Batch{max_tokens = 2048}

	// Dense/GDN layers split proactively at >= 1024 tokens in Performance mode
	// even before any reactive overrun, while smaller chunks stay un-split.
	testing.expect(t, !qwen4_vk_hybrid_batch_should_split_dense(&batch, 512, false))
	testing.expect(t, qwen4_vk_hybrid_batch_should_split_dense(&batch, 1024, false))
	testing.expect(t, qwen4_vk_hybrid_batch_should_split_dense(&batch, 2048, false))
	testing.expect(t, qwen4_vk_hybrid_batch_should_split_dense(&batch, 128, true))
	batch.gdn_force_split = true
	testing.expect(t, qwen4_vk_hybrid_batch_should_split_dense(&batch, 128, false))

	// Grouped MoE waves proactively cap distinct experts and padded rows so
	// high-fanout sparse buckets cannot pack 150 experts into one submission,
	// while well-packed dense waves stay intact.
	perf_buckets, perf_padded := qwen4_vk_hybrid_batch_grouped_wave_caps(false)
	bal_buckets, bal_padded := qwen4_vk_hybrid_batch_grouped_wave_caps(true)
	testing.expect_value(t, perf_buckets, QWEN4_VK_HYBRID_GROUPED_MAX_BUCKETS_PERF)
	testing.expect_value(t, perf_padded, QWEN4_VK_HYBRID_GROUPED_MAX_PADDED_ROWS_PERF)
	testing.expect_value(t, bal_buckets, QWEN4_VK_HYBRID_GROUPED_MAX_BUCKETS_BALANCED)
	testing.expect_value(t, bal_padded, QWEN4_VK_HYBRID_GROUPED_MAX_PADDED_ROWS_BALANCED)

	// 16 dense 128-row buckets fit in one Performance wave (2048 real & padded rows).
	g128, d128 := qwen4_vk_hybrid_batch_grouped_bucket_tiles(128, 512, 2048)
	testing.expect(t, qwen4_vk_hybrid_batch_grouped_wave_fits(
		15, 15*128, 15*128, 15*g128, 15*d128,
		128, 128, g128, d128,
		perf_buckets, 2048, perf_padded, QWEN4_VK_HYBRID_GROUPED_MAX_TILES,
	))
	// 32 dense 64-row buckets fit in one Performance wave.
	g64, d64 := qwen4_vk_hybrid_batch_grouped_bucket_tiles(64, 512, 2048)
	testing.expect(t, qwen4_vk_hybrid_batch_grouped_wave_fits(
		31, 31*64, 31*64, 31*g64, 31*d64,
		64, 64, g64, d64,
		perf_buckets, 2048, perf_padded, QWEN4_VK_HYBRID_GROUPED_MAX_TILES,
	))
	// Adding a 65th sparse 10-row bucket (each padded to 64 rows!) is blocked
	// proactively even though total real rows (650) << 2048 and tiles << 8192.
	g10, d10 := qwen4_vk_hybrid_batch_grouped_bucket_tiles(10, 512, 2048)
	testing.expect(t, qwen4_vk_hybrid_batch_grouped_wave_fits(
		32, 32*10, 32*64, 32*g10, 32*d10,
		10, 64, g10, d10,
		perf_buckets, 2048, perf_padded, QWEN4_VK_HYBRID_GROUPED_MAX_TILES,
	))
	testing.expect(t, qwen4_vk_hybrid_batch_grouped_wave_fits(
		63, 63*10, 63*64, 63*g10, 63*d10,
		10, 64, g10, d10,
		perf_buckets, 2048, perf_padded, QWEN4_VK_HYBRID_GROUPED_MAX_TILES,
	))
	testing.expect(t, !qwen4_vk_hybrid_batch_grouped_wave_fits(
		64, 64*10, 64*64, 64*g10, 64*d10,
		10, 64, g10, d10,
		perf_buckets, 2048, perf_padded, QWEN4_VK_HYBRID_GROUPED_MAX_TILES,
	))
	// Balanced blocks the 9th 10-row bucket (512 padded rows limit).
	testing.expect(t, !qwen4_vk_hybrid_batch_grouped_wave_fits(
		8, 8*10, 8*64, 8*g10, 8*d10,
		10, 64, g10, d10,
		bal_buckets, 512, bal_padded, 2048,
	))

	// Long-context QSA clamps an inflated 2x seed budget back to seed past 64K.
	seed := QWEN4_QSA_SLICE_WORK_PERFORMANCE
	testing.expect_value(t, qwen4_vk_hybrid_qsa_effective_slice_work(0, seed, 0, 2048), seed)
	testing.expect_value(t, qwen4_vk_hybrid_qsa_effective_slice_work(2*seed, seed, 0, 2048), 2*seed)
	testing.expect_value(t, qwen4_vk_hybrid_qsa_effective_slice_work(2*seed, seed, 256000-2048, 2048), seed)
	testing.expect_value(t, qwen4_vk_hybrid_qsa_effective_slice_work(seed/2, seed, 256000-2048, 2048), seed/2)
	rows_256k := qwen4_vk_hybrid_qsa_slice_rows(
		qwen4_vk_hybrid_qsa_effective_slice_work(2*seed, seed, 256000-2048, 2048),
		256000-2048, 2048, 4,
	)
	testing.expectf(t, rows_256k >= 1 && rows_256k <= 12, "256K QSA slice_rows=%d", rows_256k)
}

@(test)
test_qwen4_gemm_dense64_selection :: proc(t: ^testing.T) {
	testing.expect_value(t, qwen4_vk_hybrid_batch_gemm_family(false), "gemm")
	testing.expect_value(t, qwen4_vk_hybrid_batch_gemm_family(true), "gemm64")
	testing.expect_value(t, qwen4_vk_hybrid_batch_gemm_row_tile(false), 128)
	testing.expect_value(t, qwen4_vk_hybrid_batch_gemm_row_tile(true), 64)
	testing.expect_value(t, qwen4_matrix_shader(qwen4_vk_hybrid_batch_gemm_family(true), .Q8_0), "gemm64_q8_0.spv")
	testing.expect_value(t, qwen4_matrix_shader(qwen4_vk_hybrid_batch_gemm_family(false), .Q8_0), "gemm_q8_0.spv")
	testing.expect_value(t, qwen4_vk_hybrid_batch_ceil(2048, qwen4_vk_hybrid_batch_gemm_row_tile(true)), 32)
	testing.expect_value(t, qwen4_vk_hybrid_batch_ceil(2048, qwen4_vk_hybrid_batch_gemm_row_tile(false)), 16)

	testing.expect(t, qwen4_vk_hybrid_batch_gemm_is_dense64_pipe(true, "gemm64_q8_0.spv"))
	testing.expect(t, !qwen4_vk_hybrid_batch_gemm_is_dense64_pipe(true, "gemm_q8_0.spv"))
	testing.expect(t, !qwen4_vk_hybrid_batch_gemm_is_dense64_pipe(true, "gemm8_q8_0.spv"))
	testing.expect(t, !qwen4_vk_hybrid_batch_gemm_is_dense64_pipe(true, "gemm16_q8_0.spv"))
	testing.expect(t, !qwen4_vk_hybrid_batch_gemm_is_dense64_pipe(false, "gemm64_q8_0.spv"))
	testing.expect(t, !qwen4_vk_hybrid_batch_gemm_is_dense64_pipe(true, ""))

	variant, gx, gy := qwen4_vk_hybrid_batch_gemm_dispatch_plan(2048, 2048, 2048, true, true, true)
	testing.expect_value(t, variant, Qwen4_Vk_Hybrid_Gemm_Variant.Base)
	testing.expect_value(t, gx, u32(32))
	testing.expect_value(t, gy, u32(32))

	variant, gx, gy = qwen4_vk_hybrid_batch_gemm_dispatch_plan(2048, 2048, 2048, false, true, true)
	testing.expect_value(t, variant, Qwen4_Vk_Hybrid_Gemm_Variant.Base)
	testing.expect_value(t, gx, u32(16))
	testing.expect_value(t, gy, u32(32))

	variant, gx, gy = qwen4_vk_hybrid_batch_gemm_dispatch_plan(2048, 2048, 8, false, true, true)
	testing.expect_value(t, variant, Qwen4_Vk_Hybrid_Gemm_Variant.Small8)
	testing.expect_value(t, gx, u32(32))
	testing.expect_value(t, gy, u32(1))

	variant, gx, gy = qwen4_vk_hybrid_batch_gemm_dispatch_plan(2048, 2048, 8, true, true, true)
	testing.expect_value(t, variant, Qwen4_Vk_Hybrid_Gemm_Variant.Small8)
	testing.expect_value(t, gx, u32(32))
	testing.expect_value(t, gy, u32(1))

	variant, gx, gy = qwen4_vk_hybrid_batch_gemm_dispatch_plan(2048, 2048, 16, false, true, true)
	testing.expect_value(t, variant, Qwen4_Vk_Hybrid_Gemm_Variant.Small16)
	testing.expect_value(t, gx, u32(32))
	testing.expect_value(t, gy, u32(1))

	variant, gx, gy = qwen4_vk_hybrid_batch_gemm_dispatch_plan(2048, 2048, 16, true, true, true)
	testing.expect_value(t, variant, Qwen4_Vk_Hybrid_Gemm_Variant.Small16)
	testing.expect_value(t, gx, u32(32))
	testing.expect_value(t, gy, u32(1))

	variant, gx, gy = qwen4_vk_hybrid_batch_gemm_dispatch_plan(2048, 2048, 8, false, false, false)
	testing.expect_value(t, variant, Qwen4_Vk_Hybrid_Gemm_Variant.Base)
	testing.expect_value(t, gx, u32(16))
	testing.expect_value(t, gy, u32(1))

	variant, gx, gy = qwen4_vk_hybrid_batch_gemm_dispatch_plan(2048, 2048, 8, true, false, false)
	testing.expect_value(t, variant, Qwen4_Vk_Hybrid_Gemm_Variant.Base)
	testing.expect_value(t, gx, u32(32))
	testing.expect_value(t, gy, u32(1))
}

@(test)
test_qwen4_borrow_carve_underflow_guard :: proc(t: ^testing.T) {
	chunks := [?]vk.Buffer{{handle = 1, size = 1024}}
	slabs := [?]Qwen4_Vk_Hybrid_Slab{{chunk = 0}}
	sizes: [36]u64
	sizes[0] = 256
	// residual_row_bytes = 384 causes aligned base (512) to drop to 384, which
	// is not 256-byte aligned; the next step must clamp safely to 0 without
	// u64 underflow.
	windows, _, ok := qwen4_borrow_carve(chunks[:], slabs[:], sizes, 384, 768)
	testing.expect(t, ok)
	testing.expect_value(t, windows.buffers[0].base, u64(0))
	testing.expect_value(t, windows.buffers[0].size, u64(256))
	// Non-power-of-two row size larger than aligned base must also stay >= 0.
	windows, _, ok = qwen4_borrow_carve(chunks[:], slabs[:], sizes, 600, 768)
	testing.expect(t, ok)
	testing.expect_value(t, windows.buffers[0].base, u64(0))
}
