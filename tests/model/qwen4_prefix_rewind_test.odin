package model

import "core:testing"

// A branch restored from a snapshot at a position that is not an indexer pool
// boundary must match a clean prefill. The replay writes the KV and index rows
// at and after the snapshot and rebuilds the indexer pool that crosses the
// restored position.
@(test)
test_qwen4_vk_hybrid_branch_after_host_snapshot :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !qwen4_vk_hybrid_batch_fixture_init(&fx) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !qwen4_vk_hybrid_test_make_resident(t, &executor) {
		return
	}

	prompt := [?]i32{1, 2, 3, 5, 8, 13, 21, 34, 55, 4, 7, 11, 1, 8, 32, 17, 5, 20}
	branch := [?]i32{9, 12, 16, 19, 23, 27, 31, 35, 39, 43, 47, 51}
	split := 6
	vocab := fx.cfg.vocab_size
	got := make([]f32, vocab)
	defer delete(got)
	want := make([]f32, vocab)
	defer delete(want)

	qwen4_state_reset(&fx.state)
	if _, err := qwen4_vk_hybrid_forward_batch(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:split], 0, false,
	); !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	snap: Qwen4_Vk_Hybrid_Snapshot
	if !testing.expect_value(
		t, qwen4_vk_hybrid_snapshot_init(&snap, &executor, &fx.state, in_vram = false), Qwen4_Vk_Hybrid_Error.None,
	) {
		return
	}
	defer qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
	if !testing.expect_value(
		t, qwen4_vk_hybrid_snapshot_save(&executor, &fx.state, &snap), Qwen4_Vk_Hybrid_Error.None,
	) {
		return
	}
	saved_res := make([]f32, len(fx.state.res_hc))
	defer delete(saved_res)
	copy(saved_res, fx.state.res_hc)

	// Advance the state past the snapshot so the replay overwrites live rows.
	if _, err := qwen4_vk_hybrid_forward_batch(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[split:], split, false,
	); !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	if !testing.expect_value(
		t,
		qwen4_vk_hybrid_commit_or_rollback(
			&executor, &fx.state, &snap, snap.pos, 0, nil, &fx.scratch, &fx.pool,
		),
		Qwen4_Vk_Hybrid_Error.None,
	) || !testing.expect_value(t, fx.state.pos, split) {
		return
	}
	copy(fx.state.res_hc, saved_res)
	branch_logits, branch_err := qwen4_vk_hybrid_forward_batch(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, branch[:], split, true,
	)
	if !testing.expect_value(t, branch_err, Qwen4_Vk_Hybrid_Error.None) ||
	   !testing.expect(t, len(branch_logits) == vocab) {
		return
	}
	copy(got, branch_logits)

	qwen4_state_reset(&fx.state)
	if _, err := qwen4_vk_hybrid_forward_batch(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:split], 0, false,
	); !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	clean_logits, clean_err := qwen4_vk_hybrid_forward_batch(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, branch[:], split, true,
	)
	if !testing.expect_value(t, clean_err, Qwen4_Vk_Hybrid_Error.None) ||
	   !testing.expect(t, len(clean_logits) == vocab) {
		return
	}
	copy(want, clean_logits)
	qwen4_verify_expect_logits(t, got, want, len(branch), split)
}
