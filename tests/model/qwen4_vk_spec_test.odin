package model

// Tests for Qwen4 Vulkan speculative decoding (QW4-I5).
//
//   - `test_qwen4_vk_spec_invalid_arguments` pins option validation and the
//     per-source statistics accounting without a device.
//   - `test_qwen4_vk_spec_synthetic_ngram_parity` runs by default on the
//     synthetic hybrid fixture: an n-gram speculative run must match pure
//     `M=1` greedy decoding token for token over a prompt the drafter
//     actually proposes on, accepts on and rejects on (so the snapshot
//     rollback path is exercised), and EOS truncation must cut the emission
//     at the EOS token. The GPU MTP drafter cannot init on the synthetic
//     fixture (its blocks are Q8_0 where blk.40 requires Q5_K/Q6_K), so MTP
//     drafting is exercised by the gated real-model test below.
//   - `test_qwen4_vk_spec_full` is gated behind
//     TERNSHIFT_TEST_QWEN4_SPEC_FULL=1 and must run once standalone under
//     `-o:speed -microarch:native` with ODIN_TEST_THREADS=1: on the real
//     35B it reports wall-clock tok/s, acceptance, E[L], VRAM delta and peak
//     RSS for combined n-gram+MTP and MTP-only shortlist configurations.

import "core:fmt"
import "core:slice"
import "core:testing"

@(test)
test_qwen4_spec_mtp_split_routes :: proc(t: ^testing.T) {
	state := Qwen4_Mtp_Vk_State{dims = {experts = 256, top_k_experts = 8}}
	gpu := &state.gpu
	gpu.active = 8
	gpu.bank = {count = 64, matrix_bytes = {16, 32, 48}, stride = 96}
	entries: [24]Qwen4_Vk_Hybrid_Batched_Entry
	weights: [8]f32
	heat: [256]u32
	gpu.entries.mapped = &entries[0]
	gpu.weights.mapped = &weights[0]
	gpu.heat_buffer.mapped = &heat[0]
	gpu.heat_count = 4
	for &value, index in state.route_logits[:256] {
		value = f32(index)
	}
	non_finite: bool
	testing.expect(t, qwen4_router_cpu_select_batch(
		state.route_logits[:256], state.route_ids[:8], state.route_weights[:8], 1, 256, 8, nil, &non_finite,
	))
	for &slot in gpu.slots {
		slot = max(u32)
	}
	testing.expect_value(t, qwen4_mtp_split_routes(&state), 8)
	testing.expect_value(t, gpu.hits, 0)
	gpu.slots[254] = 3
	gpu.slots[249] = 1
	testing.expect_value(t, qwen4_mtp_split_routes(&state), 6)
	testing.expect_value(t, gpu.hits, 2)
	testing.expect_value(t, state.route_refs[0].expert_id, 255)
	testing.expect_value(t, state.route_refs[0].weight, state.route_weights[0])
	testing.expect_value(t, state.route_refs[5].expert_id, 248)
	testing.expect_value(t, weights[0], state.route_weights[1])
	testing.expect_value(t, weights[1], state.route_weights[6])
	testing.expect_value(t, entries[0].down, u32(18))
	testing.expect_value(t, entries[2].down, u32(19))
	testing.expect_value(t, entries[5].down, u32(9))
	testing.expect_value(t, entries[5].slot, u32(1))
	testing.expect_value(t, heat[255], u32(2))
	for expert, rank in state.route_ids[:8] {
		gpu.slots[expert] = u32(rank)
	}
	testing.expect_value(t, qwen4_mtp_split_routes(&state), 0)
	testing.expect_value(t, gpu.hits, 8)
}

// qwen4_vk_spec_test_gate_warm feeds the gate its warm-up M=1 samples.
@(private = "file")
qwen4_vk_spec_test_gate_warm :: proc(gate: ^Qwen4_Vk_Spec_Gate, nanoseconds: f64) {
	for _ in 0 ..< QWEN4_VK_SPEC_GATE_M1_WARMUP {
		qwen4_vk_spec_gate_record_m1(gate, nanoseconds)
	}
}

// qwen4_vk_spec_test_gate_round runs one gate decision the way spec_round
// does: a paused step, a declined step that arms a pause, or a drafted round
// accepting `accept(k)` drafts at `cost(k)` nanoseconds. It returns the draft
// length used (0 for a plain step).
@(private = "file")
qwen4_vk_spec_test_gate_round :: proc(
	gate: ^Qwen4_Vk_Spec_Gate, max_draft: int, accepted: int, costs: []f64,
) -> int {
	if qwen4_vk_spec_gate_paused(gate) {
		qwen4_vk_spec_gate_consume_pause(gate)
		return 0
	}
	k := qwen4_vk_spec_gate_draft_len(gate, .Mtp, max_draft)
	if k == 0 {
		qwen4_vk_spec_gate_decline(gate)
		qwen4_vk_spec_gate_consume_pause(gate)
		return 0
	}
	qwen4_vk_spec_gate_record_round(gate, .Mtp, k, min(accepted, k), costs[k])
	return k
}

@(test)
test_qwen4_vk_spec_pair_learns_from_plain_steps :: proc(t: ^testing.T) {
	gate := Qwen4_Vk_Spec_Gate{enabled = true}
	qwen4_vk_spec_test_gate_warm(&gate, 30.0e6)
	// One slow first pair must not route the next ones to plain steps.
	qwen4_vk_spec_observe_mtp(&gate, 0.9, true, 90.0e6)
	testing.expect(t, !qwen4_vk_spec_skip_pair(&gate, 0.1))
	for _ in 1 ..< QWEN4_VK_SPEC_GATE_WINDOW_WARMUP {
		qwen4_vk_spec_observe_mtp(&gate, 0.9, true, 45.0e6)
	}
	testing.expect(t, qwen4_vk_spec_skip_pair(&gate, 0.1))
	qwen4_vk_spec_observe_mtp(&gate, 0.1, true, 0)
	testing.expect(t, !qwen4_vk_spec_skip_pair(&gate, 0.1))
	testing.expect_value(t, gate.mtp_verify_pair_ns, 45.0e6)
	for _ in 0 ..< 5 {
		qwen4_vk_spec_observe_mtp(&gate, 0.1, false, 45.0e6)
	}
	testing.expect(t, qwen4_vk_spec_skip_pair(&gate, 0.1))
	testing.expect(t, !qwen4_vk_spec_skip_pair(&gate, 0.9))
}

@(test)
test_qwen4_vk_spec_pair_keeps_exact_draft_cell :: proc(t: ^testing.T) {
	executor: Qwen4_Vk_Hybrid_Executor
	spec := Qwen4_Vk_Spec_State{
		executor = &executor, mtp_ready = true, seed_valid = true, hidden = 2,
		h_seed = []f32{3, 4}, catchup_h = []f32{0, 0}, mtp_first_prob = 0.1,
	}
	spec.mtp.gpu.active = 1
	spec.mtp.pos = 7
	spec.draft[0] = 23
	spec.gate.enabled = true
	testing.expect_value(t, qwen4_vk_spec_settle_m1(&spec, 17, 23, true, 32_000_000, 30_000_000), Qwen4_Vk_Spec_Error.None)
	testing.expect_value(t, spec.catchup_count, 0)
	testing.expect_value(t, spec.mtp.pos, 7)
	testing.expect_value(t, spec.gate.mtp_confidence[0][0].matches, 1)
	testing.expect_value(t, spec.gate.sources[.Mtp].accepted[0], 1)
	testing.expect_value(t, spec.gate.sources[.Mtp].proposed[1], 0)
	testing.expect_value(t, spec.gate.mtp_pair_extras, 0)
	testing.expect_value(t, spec.gate.mtp_pair_trials, 1)
	testing.expect_value(t, qwen4_vk_spec_gate_gain(&spec.gate, .Mtp, 1),
		f32(1.25*30_000_000/qwen4_vk_spec_gate_cost(&spec.gate, &spec.gate.sources[.Mtp], 1)))
	testing.expect_value(t, qwen4_vk_spec_gate_expected(&spec.gate.sources[.Mtp], 2), 2.3125)
	testing.expect_value(t, spec.gate.sources[.Mtp].cost_ns[2], 32.0e6)
	testing.expect_value(t, qwen4_vk_spec_settle_m1(&spec, 23, 29, false, 30_000_000, 30_000_000), Qwen4_Vk_Spec_Error.None)
	testing.expect_value(t, spec.catchup_count, 1)
	testing.expect_value(t, spec.catchup_tokens[0], 23)
	testing.expect(t, slice.equal(spec.catchup_h, spec.h_seed))
}

@(test)
test_qwen4_vk_spec_pair_accounting :: proc(t: ^testing.T) {
	spec: Qwen4_Vk_Spec_State
	spec.gate.enabled = true
	spec.draft[0] = 42
	stats := &spec.stats
	outcomes := []i32{42, 17}
	for next in outcomes {
		testing.expect_value(t, qwen4_vk_spec_settle_m1(&spec, 1, next, true, 32, 30), Qwen4_Vk_Spec_Error.None)
	}
	testing.expect_value(t, qwen4_vk_spec_mtp_verified(stats), 0)
	testing.expect_value(t, stats.rounds, 2)
	testing.expect_value(t, stats.fallback_steps, 0)
	testing.expect_value(t, stats.core.committed, 2)
	testing.expect_value(t, stats.core.accepted, 0)
	testing.expect_value(t, stats.mtp_skipped, 2)
	testing.expect_value(t, spec.gate.sources[.Mtp].accepted[0], QWEN4_VK_SPEC_GATE_DECAY)
	qwen4_vk_spec_record(stats, .Mtp, 2, spec_result(1, 33))
	testing.expect_value(t, stats.mtp_drafted, 4)
	testing.expect_value(t, stats.mtp_accepted, 1)
	testing.expect_value(t, qwen4_vk_spec_mtp_verified(stats), 2)
	testing.expect_value(t, stats.core.acceptance_rate, 0.25)
}

// A slow first sample does not close a depth, a depth that is really a loss
// costs little, and a closed depth opens again when its cost drops.
@(test)
test_qwen4_vk_spec_gate_retries_a_closed_depth :: proc(t: ^testing.T) {
	// Runs rounds that accept all drafts, but none in one round of 12 (or in
	// all but one of 4 when `poor`). Returns the rounds of each draft length
	// and the time for each token.
	run :: proc(gate: ^Qwen4_Vk_Spec_Gate, max_draft, rounds: int, costs: []f64, first_deep: f64 = 0, poor := false) -> (used: [4]int, per_token: f64) {
		tokens := 0
		for round in 0 ..< rounds {
			accepted := round%12 == 11 ? 0 : 3
			if poor {
				accepted = round%4 == 3 ? 3 : 0
			}
			costs := [4]f64{costs[0], costs[1], costs[2], costs[3]}
			if first_deep > 0 && used[2] == 0 {
				costs[2] = first_deep
			}
			k := qwen4_vk_spec_test_gate_round(gate, max_draft, accepted, costs[:])
			used[k] += 1
			tokens += 1 + min(accepted, k)
			per_token += costs[k]
		}
		return used, per_token/f64(tokens)
	}
	fast := []f64{34.7e6, 48.8e6, 57.0e6, 66.0e6}
	slow := []f64{34.7e6, 48.8e6, 120.0e6, 180.0e6}

	gate := Qwen4_Vk_Spec_Gate{enabled = true, backoff = 1}
	qwen4_vk_spec_test_gate_warm(&gate, fast[0])
	used, _ := run(&gate, 2, 100, fast, 120.0e6)
	testing.expectf(t, used[2] >= 90, "a slow first sample closed the depth: %v", used)

	loss := Qwen4_Vk_Spec_Gate{enabled = true, backoff = 1}
	pair := loss
	qwen4_vk_spec_test_gate_warm(&loss, slow[0])
	qwen4_vk_spec_test_gate_warm(&pair, slow[0])
	run(&loss, 3, 20, slow)
	run(&pair, 1, 20, slow)
	deep, per_token := run(&loss, 3, 640, slow)
	_, pair_per_token := run(&pair, 1, 640, slow)
	testing.expectf(t, deep[2] + deep[3] >= 1 && deep[2] + deep[3] <= 2*640/QWEN4_VK_SPEC_GATE_RETRY_ROUNDS, "retries %v", deep)
	testing.expectf(t, per_token < pair_per_token*1.02, "%v ns for each token, %v with one draft", per_token, pair_per_token)
	used, _ = run(&loss, 2, 200, fast)
	testing.expectf(t, used[2] >= 200-QWEN4_VK_SPEC_GATE_RETRY_ROUNDS-10, "the depth did not open again: %v", used)

	low := Qwen4_Vk_Spec_Gate{enabled = true, backoff = 1}
	qwen4_vk_spec_test_gate_warm(&low, slow[0])
	run(&low, 3, 40, slow, poor = true)
	used, _ = run(&low, 3, 640, slow, poor = true)
	testing.expectf(t, used[2] + used[3] <= 640/QWEN4_VK_SPEC_GATE_RETRY_ROUNDS, "retries with low acceptance: %v", used)
}

@(test)
test_qwen4_vk_spec_gate_backoff_and_reprobe :: proc(t: ^testing.T) {
	// No draft is ever accepted and a round costs 1.4 M=1 steps: after the
	// first probes the gate pauses 1, 2, 4, 8, 16, 16 steps, one probe between.
	loser := Qwen4_Vk_Spec_Gate{enabled = true, backoff = 1}
	qwen4_vk_spec_test_gate_warm(&loser, 1.0e6)
	costs := []f64{1.0e6, 1.4e6, 1.8e6, 2.2e6, 2.6e6}
	pattern: [dynamic]int
	defer delete(pattern)
	for _ in 0 ..< 80 {
		append(&pattern, qwen4_vk_spec_test_gate_round(&loser, 4, 0, costs))
	}
	// Run lengths of consecutive plain steps between drafted rounds.
	runs: [dynamic]int
	defer delete(runs)
	run := 0
	for k in pattern {
		if k == 0 {
			run += 1
		} else if run > 0 {
			append(&runs, run)
			run = 0
		}
	}
	want := []int{1, 2, 4, 8, 16, 16}
	if testing.expectf(t, len(runs) >= len(want), "pause runs %v", runs[:]) {
		testing.expectf(t, slice.equal(runs[:len(want)], want), "pause runs %v", runs[:])
	}
	testing.expect_value(t, loser.backoff, QWEN4_VK_SPEC_GATE_MAX_BACKOFF)

	// Recovery: probes that accept every draft at near-M=1 cost restore
	// drafting at the full length and reset the backoff.
	cheap := []f64{1.0e6, 1.1e6, 1.2e6, 1.3e6, 1.4e6}
	for _ in 0 ..< 64 {
		qwen4_vk_spec_test_gate_round(&loser, 4, 4, cheap)
	}
	testing.expect_value(t, loser.pause_left, 0)
	testing.expect_value(t, loser.backoff, 1)
	testing.expect_value(t, qwen4_vk_spec_gate_draft_len(&loser, .Mtp, 4), 4)

	// A disabled gate always drafts the maximum, however bad the samples.
	off := Qwen4_Vk_Spec_Gate{enabled = false, backoff = 1}
	qwen4_vk_spec_gate_record_m1(&off, 1.0e6)
	for _ in 0 ..< 8 {
		qwen4_vk_spec_gate_record_round(&off, .Mtp, 4, 0, 9.0e6)
	}
	testing.expect_value(t, qwen4_vk_spec_gate_paused(&off), false)
	testing.expect_value(t, qwen4_vk_spec_gate_draft_len(&off, .Mtp, 4), 4)
}

// The first three samples fold into their median, then the symmetric EMA
// takes over.
@(test)
test_qwen4_vk_spec_gate_median_cost :: proc(t: ^testing.T) {
	gate := Qwen4_Vk_Spec_Gate{enabled = true, backoff = 1}
	qwen4_vk_spec_test_gate_warm(&gate, 30_000_000)
	qwen4_vk_spec_gate_record_round(&gate, .Mtp, 1, 1, 100_000_000)
	qwen4_vk_spec_gate_record_round(&gate, .Mtp, 1, 1, 35_000_000)
	qwen4_vk_spec_gate_record_round(&gate, .Mtp, 1, 1, 40_000_000)
	testing.expect_value(t, gate.sources[.Mtp].cost_ns[2], 40_000_000)
	testing.expect_value(t, qwen4_vk_spec_gate_cost(&gate, &gate.sources[.Mtp], 1), 40_000_000)
	qwen4_vk_spec_gate_record_round(&gate, .Mtp, 1, 1, 50_000_000)
	testing.expect_value(t, gate.sources[.Mtp].cost_ns[2], 41_250_000)
}

// A failed probe waits 64, 128, 256, then 512 rounds, and is ready when the
// window age reaches that wait.
@(test)
test_qwen4_vk_spec_gate_probe_backoff :: proc(t: ^testing.T) {
	gate := Qwen4_Vk_Spec_Gate{enabled = true, backoff = 1}
	want := []int{64, 128, 256, 512, 512}
	for expected in want {
		qwen4_vk_spec_gate_probe_fail(&gate, 5)
		testing.expect_value(t, gate.probe_backoff[6], expected)
	}
	testing.expect(t, !qwen4_vk_spec_gate_probe_ready(&gate, 5))
	gate.sources[.Mtp].age[6] = 512
	testing.expect(t, qwen4_vk_spec_gate_probe_ready(&gate, 5))
}

// Reset drops the approved auto cap and its probe state, but keeps the cap of
// a fixed --mtp N.
@(test)
test_qwen4_vk_spec_reset_auto_cap :: proc(t: ^testing.T) {
	spec := Qwen4_Vk_Spec_State{
		auto_draft_limit = true,
		max_draft_mtp    = QWEN4_VK_SPEC_MAX_DRAFT_MTP,
		mtp_active_cap   = 9,
		auto_probe_depth = 10,
		adaptive_mtp_depth = 9,
		gate             = {enabled = true, backoff = 1},
	}
	qwen4_vk_spec_reset(&spec)
	testing.expect_value(t, spec.mtp_active_cap, QWEN4_VK_SPEC_DEFAULT_MTP_CAP)
	testing.expect_value(t, spec.adaptive_mtp_depth, spec.mtp_active_cap)
	testing.expect_value(t, spec.auto_probe_depth, 0)

	fixed := Qwen4_Vk_Spec_State{max_draft_mtp = 6, mtp_active_cap = 6}
	qwen4_vk_spec_reset(&fixed)
	testing.expect_value(t, fixed.mtp_active_cap, 6)
}

// Auto cap promotion needs three fresh full-window samples and a 1.05 gain
// over the best approved depth. A failed probe backs off; short chains do not
// count as samples.
@(test)
test_qwen4_vk_spec_auto_probe_controller :: proc(t: ^testing.T) {
	spec := Qwen4_Vk_Spec_State{
		auto_draft_limit = true,
		max_draft_mtp    = QWEN4_VK_SPEC_MAX_DRAFT_MTP,
		mtp_active_cap   = QWEN4_VK_SPEC_DEFAULT_MTP_CAP,
		gate             = {enabled = true, backoff = 1},
	}
	qwen4_vk_spec_test_gate_warm(&spec.gate, 30_000_000)
	qwen4_vk_spec_gate_record_round(&spec.gate, .Mtp, 4, 4, 34_000_000)
	limit := 4
	qwen4_vk_spec_auto_plan_probe(&spec, false, 15, 4, &limit)
	testing.expect_value(t, limit, 4)
	weak := spec
	for _ in 0 ..< 3 {
		qwen4_vk_spec_gate_record_round(&weak.gate, .Mtp, 4, 3, 34_000_000)
	}
	qwen4_vk_spec_auto_plan_probe(&weak, false, 15, 4, &limit)
	testing.expect_value(t, limit, 4)
	testing.expect_value(t, weak.auto_probe_depth, 0)
	for _ in 0 ..< 12 {
		qwen4_vk_spec_gate_record_round(&spec.gate, .Mtp, 4, 4, 34_000_000)
	}
	chosen := qwen4_vk_spec_gate_draft_len(&spec.gate, .Mtp, spec.mtp_active_cap)
	testing.expect_value(t, chosen, 4)
	mtp_cap := chosen
	qwen4_vk_spec_auto_plan_probe(&spec, false, 15, chosen, &mtp_cap)
	testing.expect_value(t, mtp_cap, 5)
	testing.expect_value(t, spec.auto_probe_depth, 5)
	for _ in 0 ..< QWEN4_VK_SPEC_GATE_PROBE_SAMPLES-1 {
		qwen4_vk_spec_gate_record_round(&spec.gate, .Mtp, 5, 5, 35_000_000)
		qwen4_vk_spec_auto_after_round(&spec, .Mtp, 5, chosen)
		testing.expect_value(t, spec.mtp_active_cap, 4)
	}
	qwen4_vk_spec_gate_record_round(&spec.gate, .Mtp, 5, 5, 35_000_000)
	qwen4_vk_spec_auto_after_round(&spec, .Mtp, 5, chosen)
	testing.expect_value(t, spec.mtp_active_cap, 5)
	testing.expect_value(t, spec.auto_probe_depth, 0)

	// A slow candidate does not promote and sets the 64-round wait.
	slow := Qwen4_Vk_Spec_State{
		auto_draft_limit = true,
		max_draft_mtp    = QWEN4_VK_SPEC_MAX_DRAFT_MTP,
		mtp_active_cap   = QWEN4_VK_SPEC_DEFAULT_MTP_CAP,
		gate             = {enabled = true, backoff = 1},
	}
	qwen4_vk_spec_test_gate_warm(&slow.gate, 30_000_000)
	for _ in 0 ..< 12 {
		qwen4_vk_spec_gate_record_round(&slow.gate, .Mtp, 4, 4, 34_000_000)
	}
	chosen = qwen4_vk_spec_gate_draft_len(&slow.gate, .Mtp, slow.mtp_active_cap)
	mtp_cap = chosen
	qwen4_vk_spec_auto_plan_probe(&slow, false, 15, chosen, &mtp_cap)
	cliff := slow
	qwen4_vk_spec_gate_record_round(&cliff.gate, .Mtp, 5, 5, 207_626_000)
	qwen4_vk_spec_auto_after_round(&cliff, .Mtp, 5, chosen)
	testing.expect_value(t, cliff.auto_probe_depth, 0)
	testing.expect_value(t, cliff.gate.probe_backoff[6], QWEN4_VK_SPEC_GATE_PROBE_BACKOFF_MAX)
	testing.expect(t, !qwen4_vk_spec_gate_probe_ready(&cliff.gate, 5))
	for _ in 0 ..< QWEN4_VK_SPEC_GATE_PROBE_SAMPLES {
		qwen4_vk_spec_gate_record_round(&slow.gate, .Mtp, 5, 0, 42_000_000)
		qwen4_vk_spec_auto_after_round(&slow, .Mtp, 5, chosen)
	}
	testing.expect_value(t, slow.mtp_active_cap, 4)
	testing.expect_value(t, slow.auto_probe_depth, 0)
	testing.expect_value(t, slow.gate.probe_backoff[6], 64)

	// Rounds whose chain stops before the candidate are not fresh samples.
	short := Qwen4_Vk_Spec_State{
		auto_draft_limit = true,
		max_draft_mtp    = QWEN4_VK_SPEC_MAX_DRAFT_MTP,
		mtp_active_cap   = QWEN4_VK_SPEC_DEFAULT_MTP_CAP,
		gate             = {enabled = true, backoff = 1},
	}
	qwen4_vk_spec_test_gate_warm(&short.gate, 30_000_000)
	for _ in 0 ..< 12 {
		qwen4_vk_spec_gate_record_round(&short.gate, .Mtp, 4, 4, 34_000_000)
	}
	chosen = qwen4_vk_spec_gate_draft_len(&short.gate, .Mtp, short.mtp_active_cap)
	mtp_cap = chosen
	qwen4_vk_spec_auto_plan_probe(&short, false, 15, chosen, &mtp_cap)
	for _ in 0 ..< QWEN4_VK_SPEC_GATE_PROBE_ATTEMPTS {
		qwen4_vk_spec_gate_record_round(&short.gate, .Mtp, 4, 4, 34_000_000)
		qwen4_vk_spec_auto_after_round(&short, .Mtp, 4, chosen)
	}
	testing.expect_value(t, short.mtp_active_cap, 4)
	testing.expect_value(t, short.auto_probe_depth, 0)
	testing.expect_value(t, short.gate.probe_backoff[6], 64)
}

// Sustained rounds below the approved cap lower it, including the plain M=1
// fallback after low acceptance.
@(test)
test_qwen4_vk_spec_auto_cap_shrink :: proc(t: ^testing.T) {
	shrink := Qwen4_Vk_Spec_State{
		auto_draft_limit = true,
		max_draft_mtp    = QWEN4_VK_SPEC_MAX_DRAFT_MTP,
		mtp_active_cap   = 4,
		gate             = {enabled = true, backoff = 1},
	}
	for round in 0 ..< QWEN4_VK_SPEC_GATE_AUTO_SHRINK_ROUNDS {
		qwen4_vk_spec_auto_after_round(&shrink, .Mtp, 2, 2)
		if round+1 < QWEN4_VK_SPEC_GATE_AUTO_SHRINK_ROUNDS {
			testing.expect_value(t, shrink.mtp_active_cap, 4)
		}
	}
	testing.expect_value(t, shrink.mtp_active_cap, 2)

	paused := Qwen4_Vk_Spec_State{
		auto_draft_limit = true,
		max_draft_mtp    = QWEN4_VK_SPEC_MAX_DRAFT_MTP,
		mtp_active_cap   = 4,
		gate             = {enabled = true, backoff = 1},
	}
	for _ in 0 ..< QWEN4_VK_SPEC_GATE_AUTO_SHRINK_ROUNDS {
		qwen4_vk_spec_auto_after_round(&paused, .None, 0, 0)
	}
	testing.expect_value(t, paused.mtp_active_cap, 1)
}

// Auto needs the SpecGate and does not combine with the simple adaptive depth
// controller. Fixed --mtp N still accepts --spec-gate=off.
@(test)
test_qwen4_vk_spec_auto_options :: proc(t: ^testing.T) {
	auto := Qwen4_Vk_Spec_Options{enable_mtp = true, auto_draft_limit = true}
	testing.expect(t, qwen4_vk_spec_options_valid(auto))
	auto.adaptive_depth = true
	testing.expect(t, !qwen4_vk_spec_options_valid(auto))
	auto.adaptive_depth = false
	auto.disable_adaptive_gate = true
	testing.expect(t, !qwen4_vk_spec_options_valid(auto))
	testing.expect(t, qwen4_vk_spec_options_valid(Qwen4_Vk_Spec_Options{
		enable_mtp = true, max_draft_mtp = 4, disable_adaptive_gate = true,
	}))
}

// qwen4_vk_spec_test_prefill resets the fixture state, feeds `prompt`
// through the sequential `M=1` driver and returns the greedy seed token.
@(private)
qwen4_vk_spec_test_prefill :: proc(
	t: ^testing.T,
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	prompt: []i32,
) -> (
	i32,
	bool,
) {
	qwen4_state_reset(&fx.state)
	logits, err := qwen4_vk_hybrid_forward_tokens(
		&fx.weights,
		&fx.state,
		&fx.scratch,
		&fx.pool,
		executor,
		prompt,
		0,
	)
	if !testing.expectf(t, err == .None, "spec prefill: %s", qwen4_vk_hybrid_error_string(err)) {
		return 0, false
	}
	return i32(qwen4_argmax(logits)), true
}

// qwen4_vk_spec_test_m1 runs plain single-token greedy steps from `seed`
// fed at `start_pos`.
@(private)
qwen4_vk_spec_test_m1 :: proc(
	t: ^testing.T,
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	seed: i32,
	start_pos: int,
	out: []i32,
) -> bool {
	token := seed
	for index in 0 ..< len(out) {
		logits, err := qwen4_vk_hybrid_forward_token(
			&fx.weights,
			&fx.state,
			&fx.scratch,
			&fx.pool,
			executor,
			token,
			start_pos + index,
		)
		if !testing.expectf(
			t,
			err == .None,
			"spec M=1 step %d: %s",
			index,
			qwen4_vk_hybrid_error_string(err),
		) {
			return false
		}
		token = i32(qwen4_argmax(logits))
		out[index] = token
	}
	return true
}

// qwen4_vk_spec_test_candidate builds the `trial`-th deterministic
// repetitive prompt: a short pattern repeated with a perturbed tail, which
// gives the n-gram drafter matches whose continuations the synthetic model
// may or may not follow.
@(private)
qwen4_vk_spec_test_candidate :: proc(trial: int, prompt: []i32) {
	state := u32(0x2545F491) + u32(trial) * 2654435761
	next := proc(s: ^u32) -> i32 {
		s^ = s^ * 1664525 + 1013904223
		return i32((s^ >> 8) % 63) + 1
	}
	period := 2 + trial % 3
	pattern: [4]i32
	for i in 0 ..< period {
		pattern[i] = next(&state)
	}
	for i in 0 ..< len(prompt) {
		if i < len(prompt) - 3 {
			prompt[i] = pattern[i % period]
		} else {
			prompt[i] = next(&state)
		}
	}
}

@(test)
test_qwen4_vk_spec_synthetic_ngram_parity :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx), "spec fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	spec: Qwen4_Vk_Spec_State
	init_err := qwen4_vk_spec_init(&spec, &executor, &fx.state, nil, {enable_ngram = true})
	if !testing.expectf(
		t,
		init_err == .None,
		"spec init: %s",
		qwen4_vk_spec_error_string(init_err),
	) {
		return
	}
	defer qwen4_vk_spec_destroy(&spec)
	testing.expect_value(t, spec.max_draft_ngram, QWEN4_VK_SPEC_MAX_DRAFT_NGRAM)
	testing.expect_value(t, spec.mtp_ready, false)
	testing.expect_value(t, qwen4_vk_spec_shared_output(&spec), false)

	DECODE :: 16
	prompt := make([]i32, 12)
	defer delete(prompt)
	reference := make([]i32, DECODE)
	defer delete(reference)
	got := make([]i32, DECODE)
	defer delete(got)
	found := false
	found_stats: Qwen4_Vk_Spec_Stats
	for trial in 0 ..< 40 {
		qwen4_vk_spec_test_candidate(trial, prompt)
		seed, ok := qwen4_vk_spec_test_prefill(t, &fx, &executor, prompt)
		if !ok {
			return
		}
		if !qwen4_vk_spec_test_m1(t, &fx, &executor, seed, len(prompt), reference) {
			return
		}
		spec_seed, spec_ok := qwen4_vk_spec_test_prefill(t, &fx, &executor, prompt)
		if !spec_ok {
			return
		}
		testing.expect_value(t, spec_seed, seed)
		generated, stats, gen_err := qwen4_vk_generate_speculative(
			&spec,
			&fx.state,
			&fx.scratch,
			&fx.pool,
			prompt,
			spec_seed,
			len(prompt),
			got,
		)
		if !testing.expectf(
			t,
			gen_err == .None,
			"candidate %d speculative: %s",
			trial,
			qwen4_vk_spec_error_string(gen_err),
		) {
			return
		}
		testing.expect_value(t, generated, DECODE)
		mismatches := 0
		for index in 0 ..< DECODE {
			if got[index] != reference[index] {
				mismatches += 1
			}
		}
		testing.expectf(
			t,
			mismatches == 0,
			"candidate %d diverged from M=1 at %d tokens",
			trial,
			mismatches,
		)
		if mismatches != 0 {
			return
		}
		if stats.core.drafted > 0 &&
		   stats.core.accepted > 0 &&
		   stats.core.accepted < stats.core.drafted {
			found = true
			found_stats = stats
			fmt.printf(
				"[qwen4-spec] synthetic candidate %d: drafted=%d accepted=%d steps=%d acceptance=%.3f E[L]=%.3f\n",
				trial,
				stats.core.drafted,
				stats.core.accepted,
				stats.core.steps,
				stats.core.acceptance_rate,
				stats.core.avg_tokens_per_step,
			)
			break
		}
	}
	testing.expectf(t, found, "no candidate exercised accept-plus-reject drafting")
	if !found {
		return
	}
	testing.expect_value(t, found_stats.ngram_drafted, found_stats.core.drafted)
	testing.expect_value(t, found_stats.ngram_accepted, found_stats.core.accepted)
	testing.expect_value(t, found_stats.mtp_drafted, 0)

	// EOS truncation: stop at the first stream token equal to reference[5].
	eos_token := reference[5]
	eos_index := 5
	for token, index in reference {
		if token == eos_token {
			eos_index = index
			break
		}
	}
	seed, ok := qwen4_vk_spec_test_prefill(t, &fx, &executor, prompt)
	if !ok {
		return
	}
	generated, _, eos_err := qwen4_vk_generate_speculative(
		&spec,
		&fx.state,
		&fx.scratch,
		&fx.pool,
		prompt,
		seed,
		len(prompt),
		got,
		eos_token,
	)
	testing.expectf(
		t,
		eos_err == .None,
		"speculative EOS run: %s",
		qwen4_vk_spec_error_string(eos_err),
	)
	testing.expect_value(t, generated, eos_index + 1)
	testing.expect_value(t, fx.state.pos, len(prompt)+generated)
	for index in 0 ..< generated {
		testing.expect_value(t, got[index], reference[index])
	}
	if generated > 0 {
		testing.expect_value(t, got[generated - 1], eos_token)
	}
}

// A cold first M=1 step must not seed the baseline: the gate keeps the
// minimum of the first samples, then averages.
@(test)
test_qwen4_spec_gate_m1_warmup_keeps_minimum :: proc(t: ^testing.T) {
	gate := Qwen4_Vk_Spec_Gate{enabled = true}
	qwen4_vk_spec_gate_record_m1(&gate, 50.0e6)
	qwen4_vk_spec_gate_record_m1(&gate, 30.0e6)
	qwen4_vk_spec_gate_record_m1(&gate, 31.0e6)
	testing.expect_value(t, gate.ema_m1_ns, 30.0e6)
	qwen4_vk_spec_gate_record_m1(&gate, 38.0e6)
	testing.expect(t, gate.ema_m1_ns > 30.0e6 && gate.ema_m1_ns < 31.5e6)
}

@(private = "file")
qwen4_vk_spec_test_extend_gate :: proc(
	accepted, proposed: f32,
	cost_three: f64,
) -> Qwen4_Vk_Spec_Gate {
	gate := Qwen4_Vk_Spec_Gate{enabled = true, backoff = 1}
	qwen4_vk_spec_test_gate_warm(&gate, 30.0e6)
	source := &gate.sources[.Mtp]
	source.proposed[0] = proposed
	source.accepted[0] = accepted
	source.proposed[1] = proposed
	source.accepted[1] = accepted
	source.samples[2] = QWEN4_VK_SPEC_GATE_WINDOW_WARMUP
	source.samples[3] = QWEN4_VK_SPEC_GATE_WINDOW_WARMUP
	source.age[2] = 0
	source.age[3] = 0
	source.cost_ns[2] = 30.0e6
	source.cost_ns[3] = cost_three
	return gate
}

// Stochastic draft acceptance is min(1, p/q), not q(token). The chain gate
// must use the measured conditional acceptance in that mode.
@(test)
test_qwen4_vk_spec_extend_chain_uses_acceptance_when_sampled :: proc(t: ^testing.T) {
	high := qwen4_vk_spec_test_extend_gate(7, 9, 36.0e6)
	low := qwen4_vk_spec_test_extend_gate(1, 9, 36.0e6)
	greedy_low := qwen4_vk_spec_test_extend_gate(1, 9, 30.9e6)
	sampled_prob := []f32{0.05}

	testing.expect(t, !qwen4_vk_spec_gate_extend_chain(&high, sampled_prob))
	testing.expect(t, qwen4_vk_spec_gate_extend_chain(&high, sampled_prob, sampled = true))
	testing.expect(t, !qwen4_vk_spec_gate_extend_chain(&low, sampled_prob, sampled = true))
	testing.expect(t, qwen4_vk_spec_gate_extend_chain(&greedy_low, []f32{0.95}))
	testing.expect(t, !qwen4_vk_spec_gate_extend_chain(&greedy_low, []f32{0.95}, sampled = true))
}

// Prompt tokens above the low-id base are pinned for the whole stream: a long
// generation cycling through new rare tokens evicts only ring entries, never
// the pinned prompt tokens, and the shortlist never repeats an id.
@(test)
test_qwen4_spec_shortlist_pins_prompt_tokens :: proc(t: ^testing.T) {
	vocab :: 256
	layout := qwen4_vk_spec_shortlist_layout(32)
	testing.expect_value(t, layout, Qwen4_Vk_Spec_Shortlist_Layout{24, 4, 4})
	shortlist: [32]u32
	seen: [(vocab+63)/64]u64
	ring: [4]u32
	spec := Qwen4_Vk_Spec_State{
		vocab = vocab, shortlist = shortlist[:], shortlist_seen = seen[:], shortlist_hist = ring[:],
		shortlist_base = layout.base, shortlist_pin_cap = layout.pins, shortlist_dirty = true,
	}
	qwen4_vk_spec_shortlist_fill_base(spec.shortlist, layout.base)
	// 5 is in the base; 200 repeats; 204 overflows the four pinned slots.
	qwen4_vk_spec_ingest(&spec, []i32{200, 5, 201, 200, 202, 203, 204}, pin = true)
	testing.expect_value(t, spec.shortlist_pin_n, 4)
	for token in 210 ..< 230 {
		qwen4_vk_spec_ingest(&spec, []i32{i32(token)})
	}
	ids := qwen4_vk_spec_shortlist_ids(&spec, 250)
	testing.expect_value(t, len(ids), 32)
	for id in 0 ..< 24 {
		testing.expectf(t, slice.contains(ids, u32(id)), "base id %d missing", id)
	}
	for token in ([]u32{200, 201, 202, 203, 227, 228, 229, 250}) {
		testing.expectf(t, slice.contains(ids, token), "token %d missing from %v", token, ids)
	}
	testing.expect(t, !slice.contains(ids, 204) && !slice.contains(ids, 226))
	sorted: [32]u32
	copy(sorted[:], ids)
	slice.sort(sorted[:])
	for index in 1 ..< len(sorted) {
		testing.expectf(t, sorted[index] != sorted[index-1], "duplicate id %d", sorted[index])
	}
	// A new stream drops the pins but keeps the base.
	qwen4_vk_spec_reset(&spec)
	ids = qwen4_vk_spec_shortlist_ids(&spec, 3)
	testing.expect_value(t, len(ids), 24)
	testing.expect(t, !slice.contains(ids, 200))
}
