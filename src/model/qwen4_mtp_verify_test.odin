package model

import "core:mem"
import "core:testing"

@(test)
test_qwen4_mtp_greedy_prefix_and_rejection_positions :: proc(t: ^testing.T) {
	drafts := []i32{10, 11, 12}
	for reject_at in 0 ..= len(drafts) {
		targets := []i32{10, 11, 12, 99}
		if reject_at < len(drafts) {
			targets[reject_at] = 20+i32(reject_at)
		}
		result := qwen4_mtp_verify_greedy(drafts, targets, -1)
		want_accepted := reject_at
		want_committed := reject_at+1
		if reject_at == len(drafts) {
			want_accepted = len(drafts)
			want_committed = len(drafts)+1
		}
		testing.expect_value(t, result.accepted_count, want_accepted)
		testing.expect_value(t, result.committed_count, want_committed)
		testing.expect_value(t, result.commit_pos_delta, want_committed)
		testing.expect_value(t, result.rollback_needed, reject_at < len(drafts))
		if reject_at < len(drafts) {
			testing.expect_value(t, result.committed_tokens[reject_at], targets[reject_at])
		} else {
			testing.expect_value(t, result.committed_tokens[3], 99)
		}
	}
}

@(test)
test_qwen4_mtp_greedy_eos_stops_draft_and_bonus :: proc(t: ^testing.T) {
	draft_eos := []i32{4, 2, 8}
	targets := []i32{4, 2, 8, 9}
	result := qwen4_mtp_verify_greedy(draft_eos, targets, 2)
	testing.expect_value(t, result.accepted_count, 2)
	testing.expect_value(t, result.committed_count, 2)
	testing.expect_value(t, result.committed_tokens[1], 2)
	testing.expect(t, result.rollback_needed, "draft suffix after EOS must be rolled back")

	all_match := []i32{4, 5}
	bonus_eos := []i32{4, 5, 2}
	result = qwen4_mtp_verify_greedy(all_match, bonus_eos, 2)
	testing.expect_value(t, result.accepted_count, 2)
	testing.expect_value(t, result.committed_count, 3)
	testing.expect_value(t, result.committed_tokens[2], 2)
	testing.expect(t, !result.rollback_needed, "EOS bonus ends a fully accepted window")
}

@(test)
test_qwen4_mtp_sampled_without_drafts :: proc(t: ^testing.T) {
	rng: Sampler
	target := [3]f32{0, 0, 1}
	result := qwen4_mtp_verify_sampled(nil, nil, target[:], &rng, -1)
	testing.expect_value(t, result.accepted_count, 0)
	testing.expect_value(t, result.committed_count, 1)
	testing.expect_value(t, result.committed_tokens[0], 2)
	testing.expect_value(t, result.commit_pos_delta, 1)
	testing.expect(t, !result.rollback_needed)
}

@(test)
test_qwen4_mtp_sampled_rejection_residual_and_bonus :: proc(t: ^testing.T) {
	drafts := []i32{0, 0, 0}
	q := []f32{
		0.8, 0.2,
		0.8, 0.2,
		0.8, 0.2,
	}
	p := []f32{
		0.8, 0.2,
		0.8, 0.2,
		0.1, 0.9,
		0.0, 1.0,
	}
	// The rejected row's positive residual is [0, .7], which normalizes to [0, 1].
	residual_total := max(p[4]-q[4], 0) + max(p[5]-q[5], 0)
	testing.expect_value(t, residual_total, 0.7)
	residual_probability := max(p[5]-q[5], 0) / residual_total
	testing.expect_value(t, residual_probability, 1.0)

	rng, sampler_err := sampler_init({temp = 1, top_k = 0, top_p = 0, repeat_penalty = 1, seed = 17}, 2)
	testing.expect(t, sampler_err == nil, "sampler workspace allocation failed")
	defer sampler_destroy(&rng)
	result := qwen4_mtp_verify_sampled(drafts, q, p, &rng, -1)
	testing.expect_value(t, result.accepted_count, 2)
	testing.expect_value(t, result.committed_count, 3)
	testing.expect_value(t, result.committed_tokens[0], 0)
	testing.expect_value(t, result.committed_tokens[1], 0)
	testing.expect_value(t, result.committed_tokens[2], 1)
	testing.expect(t, result.rollback_needed, "rejection must discard the remaining draft suffix")

	accepted_drafts := []i32{0, 1}
	accepted_q := []f32{0.5, 0.5, 0.5, 0.5}
	accepted_p := []f32{0.5, 0.5, 0.5, 0.5, 0.0, 1.0}
	result = qwen4_mtp_verify_sampled(accepted_drafts, accepted_q, accepted_p, &rng, 1)
	testing.expect_value(t, result.accepted_count, 2)
	testing.expect_value(t, result.committed_count, 2)
	testing.expect_value(t, result.committed_tokens[1], 1)
	testing.expect(t, !result.rollback_needed, "accepted EOS draft stops before bonus sampling")

	accepted_drafts = []i32{0, 0}
	result = qwen4_mtp_verify_sampled(accepted_drafts, accepted_q, accepted_p, &rng, 1)
	testing.expect_value(t, result.accepted_count, 2)
	testing.expect_value(t, result.committed_count, 3)
	testing.expect_value(t, result.committed_tokens[2], 1)
	testing.expect(t, !result.rollback_needed, "EOS bonus follows a fully accepted window")
}

@(test)
test_qwen4_mtp_snapshot_capture_restore_and_no_step_allocations :: proc(t: ^testing.T) {
	state: Qwen4_State
	state.allocator = context.allocator
	state.pos = 6
	state.res_hc = make([]f32, 8)
	state.recurrent = make([]Qwen4_Recurrent_State, 1)
	state.recurrent[0].conv = make([]f32, 6)
	state.recurrent[0].state = make([]f32, 9)
	state.ple.conv_hist = make([]f32, 18)
	state.ple.history = {31, 32}
	defer {
		delete(state.res_hc)
		delete(state.recurrent[0].conv)
		delete(state.recurrent[0].state)
		delete(state.recurrent)
		delete(state.ple.conv_hist)
	}
	for i in 0 ..< len(state.res_hc) {
		state.res_hc[i] = f32(i)*0.25
	}
	for i in 0 ..< len(state.recurrent[0].conv) {
		state.recurrent[0].conv[i] = f32(i)*0.5
	}
	for i in 0 ..< len(state.recurrent[0].state) {
		state.recurrent[0].state[i] = f32(i)*1.25
	}
	for i in 0 ..< len(state.ple.conv_hist) {
		state.ple.conv_hist[i] = f32(i)*-0.125
	}

	tracking: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracking, context.allocator)
	defer mem.tracking_allocator_destroy(&tracking)
	tracker := mem.tracking_allocator(&tracking)
	snapshot, snapshot_err := qwen4_mtp_snapshot_init(&state, tracker)
	testing.expect(t, snapshot_err == nil, "snapshot allocation failed")
	defer qwen4_mtp_snapshot_destroy(&snapshot)
	qwen4_mtp_snapshot_capture(&snapshot, &state, 11)
	allocation_count := len(tracking.allocation_map)

	state.pos = 9
	for i in 0 ..< len(state.res_hc) {
		state.res_hc[i] = f32(9-i)
	}
	for i in 0 ..< len(state.recurrent[0].conv) {
		state.recurrent[0].conv[i] = f32(8-i)
	}
	for i in 0 ..< len(state.recurrent[0].state) {
		state.recurrent[0].state[i] = f32(9-i)
	}
	for i in 0 ..< len(state.ple.conv_hist) {
		state.ple.conv_hist[i] = f32(18-i)
	}
	state.ple.history = {90, 91}
	mtp_cursor := 15
	qwen4_mtp_snapshot_restore(&snapshot, &state, &mtp_cursor)
	testing.expect_value(t, state.pos, 6)
	testing.expect_value(t, mtp_cursor, 11)
	testing.expect_value(t, state.ple.history, [2]i32{31, 32})
	for i in 0 ..< len(state.res_hc) {
		testing.expect_value(t, state.res_hc[i], f32(i)*0.25)
	}
	for i in 0 ..< len(state.recurrent[0].conv) {
		testing.expect_value(t, state.recurrent[0].conv[i], f32(i)*0.5)
	}
	for i in 0 ..< len(state.recurrent[0].state) {
		testing.expect_value(t, state.recurrent[0].state[i], f32(i)*1.25)
	}
	for i in 0 ..< len(state.ple.conv_hist) {
		testing.expect_value(t, state.ple.conv_hist[i], f32(i)*-0.125)
	}

	before_step := len(tracking.allocation_map)
	previous_allocator := context.allocator
	context.allocator = tracker
	defer context.allocator = previous_allocator
	for _ in 0 ..< 16 {
		qwen4_mtp_snapshot_capture(&snapshot, &state, mtp_cursor)
		qwen4_mtp_snapshot_restore(&snapshot, &state, &mtp_cursor)
		_ = qwen4_mtp_verify_greedy([]i32{1}, []i32{1, 2}, -1)
	}
	testing.expect_value(t, len(tracking.allocation_map), before_step)
	testing.expect_value(t, before_step, allocation_count)
}
