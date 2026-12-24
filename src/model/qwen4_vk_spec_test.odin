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

import cpu "../cpu"
import gguf "../gguf"
import tensor "../tensor"
import tokenizer "../tokenizer"
import "base:intrinsics"
import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:strings"
import "core:testing"
import modeldir "../modeldir"
import "core:time"

@(test)
test_qwen4_spec_mtp_defaults :: proc(t: ^testing.T) {
	options := qwen4_mtp_options(2)
	testing.expect_value(t, options.mtp_shortlist_capacity, QWEN4_MTP_DEFAULT_SHORTLIST_CAPACITY)
	state := Qwen4_Mtp_Vk_State{dims = {width = 2048, ff = 512, experts = 256, top_k_experts = 8}}
	state.block.ffn_gate_exps.dtype = .Q4_K
	state.block.ffn_up_exps.dtype = .Q4_K
	state.block.ffn_down_exps.dtype = .Q4_K
	for count in ([?]int{options.mtp_gpu.resident_experts, 1, 256}) {
		options.mtp_gpu.resident_experts = count
		testing.expect_value(t, qwen4_mtp_gpu_configure(&state, options.mtp_gpu), Qwen4_Mtp_Vk_Error.None)
		testing.expect_value(t, state.gpu.active, 8)
		testing.expect_value(t, qwen4_mtp_hybrid(&state), count < 256)
	}
	testing.expect_value(t, qwen4_mtp_gpu_configure(&state, {resident_experts = 64, active_experts = 2}), Qwen4_Mtp_Vk_Error.None)
	testing.expect_value(t, state.gpu.active, 2)
	testing.expect(t, !qwen4_mtp_hybrid(&state))
}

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

@(test)
test_qwen4_vk_spec_invalid_arguments :: proc(t: ^testing.T) {
	spec: Qwen4_Vk_Spec_State
	state: Qwen4_State
	executor: Qwen4_Vk_Hybrid_Executor
	testing.expect_value(
		t,
		qwen4_vk_spec_init(nil, &executor, &state, nil),
		Qwen4_Vk_Spec_Error.Invalid_Argument,
	)
	testing.expect_value(
		t,
		qwen4_vk_spec_init(&spec, nil, &state, nil),
		Qwen4_Vk_Spec_Error.Invalid_Argument,
	)
	testing.expect_value(
		t,
		qwen4_vk_spec_init(&spec, &executor, nil, nil),
		Qwen4_Vk_Spec_Error.Invalid_Argument,
	)
	testing.expect_value(
		t,
		qwen4_vk_spec_init(&spec, &executor, &state, nil, {enable_mtp = true}),
		Qwen4_Vk_Spec_Error.Invalid_Argument,
	)
	testing.expect_value(
		t,
		qwen4_vk_spec_init(&spec, &executor, &state, nil, {enable_mtp = true, max_draft_mtp = 3}),
		Qwen4_Vk_Spec_Error.Invalid_Argument,
	)
	testing.expect_value(
		t,
		qwen4_vk_spec_init(
			&spec,
			&executor,
			&state,
			nil,
			{enable_ngram = true, max_draft_ngram = 5},
		),
		Qwen4_Vk_Spec_Error.Invalid_Argument,
	)
	testing.expect_value(t, spec.ready, false)
	qwen4_vk_spec_destroy(&spec)
	qwen4_vk_spec_destroy(&spec)

	out: [4]i32
	_, _, gen_err := qwen4_vk_generate_speculative(&spec, &state, nil, nil, nil, 0, 0, out[:])
	testing.expect_value(t, gen_err, Qwen4_Vk_Spec_Error.Invalid_Argument)
	testing.expect_value(t, qwen4_vk_spec_vram_delta_bytes(nil), u64(0))
	testing.expect_value(t, qwen4_vk_spec_shared_output(nil), false)

	stats: Qwen4_Vk_Spec_Stats
	qwen4_vk_spec_record(
		&stats,
		.Ngram,
		3,
		Spec_Verify_Result{accepted_count = 2, bonus_token = 9, committed_len = 3},
	)
	qwen4_vk_spec_record(
		&stats,
		.Mtp,
		2,
		Spec_Verify_Result{accepted_count = 0, bonus_token = 4, committed_len = 1},
	)
	qwen4_vk_spec_record(
		&stats,
		.None,
		0,
		Spec_Verify_Result{accepted_count = 0, bonus_token = 7, committed_len = 1},
	)
	testing.expect_value(t, stats.core.steps, 3)
	testing.expect_value(t, stats.core.drafted, 5)
	testing.expect_value(t, stats.core.accepted, 2)
	testing.expect_value(t, stats.core.committed, 5)
	testing.expectf(
		t,
		stats.core.acceptance_rate > 0.39 && stats.core.acceptance_rate < 0.41,
		"acceptance %.4f",
		stats.core.acceptance_rate,
	)
	testing.expectf(
		t,
		stats.core.avg_tokens_per_step > 1.66 && stats.core.avg_tokens_per_step < 1.67,
		"E[L] %.4f",
		stats.core.avg_tokens_per_step,
	)
	testing.expect_value(t, stats.ngram_steps, 1)
	testing.expect_value(t, stats.ngram_drafted, 3)
	testing.expect_value(t, stats.ngram_accepted, 2)
	testing.expect_value(t, stats.mtp_steps, 1)
	testing.expect_value(t, stats.mtp_drafted, 2)
	testing.expect_value(t, stats.mtp_accepted, 0)
	testing.expect_value(t, stats.fallback_steps, 1)
}

@(test)
test_qwen4_spec_adaptive_depth_follows_rejection :: proc(t: ^testing.T) {
	testing.expect_value(t, qwen4_vk_spec_adaptive_depth_next(0, 4), 1)
	testing.expect_value(t, qwen4_vk_spec_adaptive_depth_next(1, 4), 2)
	testing.expect_value(t, qwen4_vk_spec_adaptive_depth_next(2, 4), 3)
	testing.expect_value(t, qwen4_vk_spec_adaptive_depth_next(3, 4), 4)
	testing.expect_value(t, qwen4_vk_spec_adaptive_depth_next(4, 4), 4)
	testing.expect_value(t, qwen4_vk_spec_adaptive_depth_next(0, 1), 1)
	testing.expect_value(t, qwen4_vk_spec_adaptive_depth_next(0, 0), 0)
}

@(test)
test_qwen4_mtp_chain_acceptance :: proc(t: ^testing.T) {
	stats: Qwen4_Vk_Spec_Stats
	for accepted in ([3]int{4, 2, 0}) {
		qwen4_vk_spec_record(&stats, .Mtp, 4, spec_result(accepted, 7))
	}
	testing.expect_value(t, stats.mtp_proposed_at, [4]int{3, 3, 3, 3})
	testing.expect_value(t, stats.mtp_accepted_at, [4]int{2, 2, 1, 1})
	testing.expect_value(t, stats.core.committed, 9)
}

@(test)
test_qwen4_vk_spec_round_stops_at_either_token :: proc(t: ^testing.T) {
	drafts := [3]i32{7, 12, 19}
	stop_tokens := [2]i32{19, 12}
	result := qwen4_vk_spec_truncate(spec_result(3, 5), drafts[:], stop_tokens[:])
	testing.expect_value(t, result.accepted_count, 2)
	testing.expect_value(t, result.committed_len, 2)
	testing.expect_value(t, result.rollback_snapshot_index, 1)

	bonus_stop := spec_result(1, 12)
	testing.expect_value(t, qwen4_vk_spec_truncate(bonus_stop, drafts[:], stop_tokens[:]), bonus_stop)
	testing.expect_value(t, qwen4_vk_spec_truncate(spec_result(3, 5), drafts[:], nil), spec_result(3, 5))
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

// Regression for the 2026-12-10 GSQ MTP-3 run: 75% acceptance, M=1 at
// 41.5 ms, M=2 rounds at 57.3 ms and M=4 at 98 ms. Speculation pays at k=1
// (1.75 tokens for 1.38x the time), so the gate must keep drafting; the old
// asymmetric-EMA gate paused most steps here.
@(test)
test_qwen4_vk_spec_gate_keeps_paying_drafts :: proc(t: ^testing.T) {
	gate := Qwen4_Vk_Spec_Gate{enabled = true, backoff = 1}
	testing.expect_value(t, qwen4_vk_spec_gate_draft_len(&gate, .Mtp, 3), 0)
	qwen4_vk_spec_test_gate_warm(&gate, 41.5e6)
	costs := []f64{41.5e6, 57.3e6, 77.0e6, 98.0e6}
	paused, drafted := 0, 0
	for round in 0 ..< 400 {
		accepted := round % 4 == 3 ? 0 : 3
		if k := qwen4_vk_spec_test_gate_round(&gate, 3, accepted, costs); k == 0 {
			paused += 1
		} else {
			drafted += 1
		}
	}
	testing.expectf(t, paused <= 4, "paused %d of 400 rounds", paused)
	testing.expectf(t, gate.backoff == 1, "backoff %d", gate.backoff)
	alpha := qwen4_vk_spec_gate_acceptance(&gate.sources[.Mtp], 0)
	testing.expectf(t, alpha > 0.65 && alpha < 0.85, "position-0 acceptance %.3f", alpha)
}

@(test)
test_qwen4_vk_spec_pair_cost_and_confidence :: proc(t: ^testing.T) {
	gate := Qwen4_Vk_Spec_Gate{enabled = true}
	qwen4_vk_spec_test_gate_warm(&gate, 30.0e6)
	testing.expect(t, !qwen4_vk_spec_skip_pair(&gate, 0.1))
	qwen4_vk_spec_observe_mtp(&gate, 0.9, true, 42.0e6)
	testing.expect(t, qwen4_vk_spec_skip_pair(&gate, 0.1))
	testing.expect(t, !qwen4_vk_spec_skip_pair(&gate, 0.5))
	testing.expect(t, !qwen4_vk_spec_skip_pair(&gate, 1))
	testing.expect(t, !qwen4_vk_spec_skip_pair(&gate, -1))
	gate.probe = true
	testing.expect(t, !qwen4_vk_spec_skip_pair(&gate, 0.1))
	gate.probe = false
	gate.enabled = false
	testing.expect(t, !qwen4_vk_spec_skip_pair(&gate, 0.1))
	gate.enabled = true
	gate.mtp_verify_pair_ns = 29.0e6
	testing.expect(t, !qwen4_vk_spec_skip_pair(&gate, 0))
}

@(test)
test_qwen4_vk_spec_pair_learns_from_plain_steps :: proc(t: ^testing.T) {
	gate := Qwen4_Vk_Spec_Gate{enabled = true}
	qwen4_vk_spec_test_gate_warm(&gate, 30.0e6)
	qwen4_vk_spec_observe_mtp(&gate, 0.9, true, 45.0e6)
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
	testing.expect_value(t, qwen4_vk_spec_gate_gain(&spec.gate, .Mtp, 1), f32(1.25*30/32))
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
	testing.expect_value(t, stats.round_ns, 64)
	testing.expect_value(t, stats.mtp_skipped_trunk_ns, 60)
	testing.expect_value(t, stats.fallback_steps, 0)
	testing.expect_value(t, stats.core.committed, 2)
	testing.expect_value(t, stats.core.accepted, 0)
	summary := qwen4_vk_spec_round_summary(&spec, context.temp_allocator)
	testing.expect(t, strings.has_prefix(summary, "2 rounds, mean "))
	testing.expect(t, strings.contains(summary, "2 drafts routed to M=1"))
	testing.expect_value(t, spec.gate.sources[.Mtp].accepted[0], QWEN4_VK_SPEC_GATE_DECAY)
	qwen4_vk_spec_record(stats, .Mtp, 2, spec_result(1, 33))
	testing.expect_value(t, stats.mtp_drafted, 4)
	testing.expect_value(t, stats.mtp_accepted, 1)
	testing.expect_value(t, stats.mtp_proposed_at, [4]int{3, 1, 0, 0})
	testing.expect_value(t, qwen4_vk_spec_mtp_verified(stats), 2)
	testing.expect_value(t, stats.core.acceptance_rate, 0.25)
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

@(test)
test_qwen4_vk_spec_gate_accepted_probe_halves_backoff :: proc(t: ^testing.T) {
	gate := Qwen4_Vk_Spec_Gate{enabled = true, backoff = 1}
	qwen4_vk_spec_test_gate_warm(&gate, 30.15e6)
	costs := []f64{30.15e6, 45.45e6, 66.30e6, 85.0e6}

	// Early unlucky reject pauses 1 step and sets backoff to 2.
	testing.expect_value(t, qwen4_vk_spec_test_gate_round(&gate, 3, 0, costs), 1)
	testing.expect_value(t, qwen4_vk_spec_test_gate_round(&gate, 3, 0, costs), 0)
	testing.expect(t, gate.probe)
	testing.expect_value(t, gate.backoff, 2)

	// Probe accepts: backoff halves back to 1 instead of doubling to 4..16.
	testing.expect_value(t, qwen4_vk_spec_test_gate_round(&gate, 3, 1, costs), 1)
	testing.expect_value(t, gate.backoff, 1)

	// Even from max backoff, an accepted probe cuts the pause length in half.
	gate.backoff = QWEN4_VK_SPEC_GATE_MAX_BACKOFF
	gate.probe = true
	qwen4_vk_spec_gate_record_round(&gate, .Mtp, 1, 1, costs[1])
	testing.expect_value(t, gate.backoff, QWEN4_VK_SPEC_GATE_MAX_BACKOFF/2)
	testing.expect(t, !gate.probe)
}

// The draft length follows the measured costs: an expensive extra column
// keeps k=1, a cheap one lets a high-acceptance drafter go long.
@(test)
test_qwen4_vk_spec_gate_adapts_draft_length :: proc(t: ^testing.T) {
	gate := Qwen4_Vk_Spec_Gate{enabled = true, backoff = 1}
	qwen4_vk_spec_test_gate_warm(&gate, 10.0e6)
	source := &gate.sources[.Mtp]
	for index in 0 ..< QWEN4_VK_SPEC_MAX_DRAFT {
		source.proposed[index] = 20
		source.accepted[index] = 18
	}
	for window in 2 ..= QWEN4_VK_HYBRID_BATCH_MAX_VERIFY {
		source.cost_ns[window] = 10.0e6*(1 + 0.1*f64(window-1))
	}
	testing.expect_value(t, qwen4_vk_spec_gate_draft_len(&gate, .Mtp, 4), 4)
	testing.expect_value(t, qwen4_vk_spec_gate_draft_len(&gate, .Mtp, 2), 2)
	// The measured GSQ window costs (M=2..5 at 1.38, 2.0, 2.36, 2.8 M=1 steps)
	// with 74% acceptance: only k=1 beats plain decode by the most.
	measured := [?]f64{1.38, 2.0, 2.36, 2.8}
	for ratio, index in measured {
		source.cost_ns[index+2] = 10.0e6*ratio
	}
	for index in 0 ..< QWEN4_VK_SPEC_MAX_DRAFT {
		source.accepted[index] = 15
	}
	testing.expect_value(t, qwen4_vk_spec_gate_draft_len(&gate, .Mtp, 4), 1)
	// The n-gram drafter keeps its own model.
	testing.expect_value(t, qwen4_vk_spec_gate_draft_len(&gate, .Ngram, 4), 1)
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

@(private)
qwen4_vk_spec_full_enabled :: proc() -> bool {
	value, found := os.lookup_env("TERNSHIFT_TEST_QWEN4_SPEC_FULL", context.allocator)
	if !found {
		return false
	}
	defer delete(value)
	return value == "1"
}

// qwen4_vk_spec_full_case compares steady-state wall-clock decode rates.
@(private)
qwen4_vk_spec_full_case :: proc(
	t: ^testing.T,
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	spec: ^Qwen4_Vk_Spec_State,
	label: string,
	prompt: []i32,
	decode: int,
) -> bool {
	vocab := weights.cfg.vocab_size
	got := make([]i32, decode)
	defer delete(got)

	qwen4_state_reset(state)
	prefill_logits, prefill_err := qwen4_vk_hybrid_forward_batch(
		weights,
		state,
		scratch,
		pool,
		executor,
		prompt,
		0,
		true,
	)
	if !testing.expectf(
		t,
		prefill_err == .None,
		"%s Track A prefill: %s",
		label,
		qwen4_vk_hybrid_error_string(prefill_err),
	) {
		return false
	}
	seed := i32(qwen4_argmax(prefill_logits))
	testing.expectf(
		t,
		seed >= 0 && int(seed) < vocab,
		"%s seed %d outside vocabulary",
		label,
		seed,
	)
	m1_start := time.now()
	token := seed
	for index in 0 ..< decode {
		next, step_err := qwen4_vk_hybrid_forward_token_argmax(
			weights,
			state,
			scratch,
			pool,
			executor,
			token,
			len(prompt) + index,
		)
		if !testing.expectf(
			t,
			step_err == .None,
			"%s Track A step %d: %s",
			label,
			index,
			qwen4_vk_hybrid_error_string(step_err),
		) {
			return false
		}
		token = next
	}
	m1_seconds := time.duration_seconds(time.since(m1_start))

	qwen4_state_reset(state)
	prefill_logits, prefill_err = qwen4_vk_hybrid_forward_batch(
		weights,
		state,
		scratch,
		pool,
		executor,
		prompt,
		0,
		true,
	)
	if !testing.expectf(
		t,
		prefill_err == .None,
		"%s Track B prefill: %s",
		label,
		qwen4_vk_hybrid_error_string(prefill_err),
	) {
		return false
	}
	spec_seed := i32(qwen4_argmax(prefill_logits))
	testing.expect_value(t, spec_seed, seed)
	spec_start := time.now()
	generated, stats, gen_err := qwen4_vk_generate_speculative(
		spec,
		state,
		scratch,
		pool,
		prompt,
		spec_seed,
		len(prompt),
		got,
	)
	spec_seconds := time.duration_seconds(time.since(spec_start))
	if !testing.expectf(
		t,
		gen_err == .None,
		"%s Track B: %s",
		label,
		qwen4_vk_spec_error_string(gen_err),
	) {
		return false
	}
	if !testing.expect_value(t, generated, decode) {
		return false
	}
	m1_rate := f64(decode) / m1_seconds
	spec_rate := f64(generated) / spec_seconds
	fmt.printf(
		"[qwen4-spec] %s: M=1 %.1f tok/s | spec %.1f tok/s (%.2fx) | acceptance %.3f (%d/%d) | E[L] %.3f over %d steps (ngram %d/%d, mtp %d/%d, fallback %d)\n",
		label,
		m1_rate,
		spec_rate,
		spec_rate / m1_rate,
		stats.core.acceptance_rate,
		stats.core.accepted,
		stats.core.drafted,
		stats.core.avg_tokens_per_step,
		stats.core.steps,
		stats.ngram_accepted,
		stats.ngram_drafted,
		stats.mtp_accepted,
		stats.mtp_drafted,
		stats.fallback_steps,
	)
	return true
}

@(test)
test_qwen4_vk_spec_full :: proc(t: ^testing.T) {
	if !qwen4_vk_spec_full_enabled() {
		return
	}
	qwen4_full_model_path := modeldir.resolve(QWEN4_FULL_MODEL_REL)
	if qwen4_full_model_path == "" {
		testing.expectf(t, false, "full spec test model %s not found: set TERNSHIFT_MODEL_DIR", QWEN4_FULL_MODEL_REL)
		return
	}
	file, open_err := gguf.open(qwen4_full_model_path, .Auto)
	if !testing.expectf(t, open_err == .None, "open %s: %v", qwen4_full_model_path, open_err) {
		return
	}
	defer gguf.close(file)
	weights, load_err := qwen4_weights_load(file, {mtp = .Skip})
	if !testing.expectf(
		t,
		load_err == .None,
		"load trunk weights: %s",
		qwen4_error_string(load_err),
	) {
		return
	}
	defer qwen4_weights_destroy(&weights)
	mtp_weights, mtp_load_err := qwen4_mtp_weights_load(file, weights.cfg)
	if !testing.expectf(
		t,
		mtp_load_err == .None,
		"load blk.40 weights: %s",
		qwen4_error_string(mtp_load_err),
	) {
		return
	}
	defer qwen4_mtp_weights_destroy(&mtp_weights)
	tok, tok_err := load_tokenizer(file)
	if !testing.expectf(t, tok_err == .None, "load tokenizer: %v", tok_err) {
		return
	}
	defer tokenizer.destroy(&tok)

	state, state_err := qwen4_state_init(&weights, 1024)
	if !testing.expectf(t, state_err == .None, "state init: %s", qwen4_error_string(state_err)) {
		return
	}
	defer qwen4_state_destroy(&state)
	scratch: cpu.Scratch
	if scratch_err := cpu.scratch_init(&scratch, state.hidden); scratch_err != nil {
		testing.expect(t, false, "spec full scratch init failed")
		return
	}
	defer cpu.scratch_destroy(&scratch)
	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, 8); pool_err != tensor.Pool_Error.None {
		testing.expectf(t, false, "thread pool init: %v", pool_err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	executor: Qwen4_Vk_Hybrid_Executor
	init_err := qwen4_vk_hybrid_init(&executor, &weights, {profile = true})
	if init_err == .Vulkan || init_err == .Unsupported_Device {
		fmt.printf(
			"[qwen4-spec] skipping full run: %s (%v)\n",
			qwen4_vk_hybrid_error_string(init_err),
			executor.last_vk_error,
		)
		return
	}
	if !testing.expectf(
		t,
		init_err == .None,
		"hybrid init: %s",
		qwen4_vk_hybrid_error_string(init_err),
	) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	testing.expectf(t, executor.trunk_enabled, "35B model must enable the GPU trunk")
	if warmup_err := qwen4_vk_hybrid_warmup(&executor); warmup_err != .None {
		testing.expectf(t, false, "warmup: %s", qwen4_vk_hybrid_error_string(warmup_err))
		return
	}

	prose_text := "The harbour town kept its boats close to the shore in winter, because the north wind rolled in off the water most afternoons and pushed spray across the promenade. Marta walked the length of the pier each morning before opening her bakery, listening to gulls quarrel over the fishing crates, and she liked the hour when the light came pale through the mist and the whole street smelled of salt and warm bread. By nine the shutters were up and the first customers were asking after the day's loaf, while the ferryman made his slow knots between the moored hulls and the tide worried at the barnacled piles below."
	code_text := "fn total_price(items: []f32) -> f32 { sum := f32(0); for v in items { sum += v }; return sum }\nfn clamp_total(values: []f32, lo: f32, hi: f32) -> f32 { total := total_price(values); return min(max(total, lo), hi) }\nfn has_items(items: []f32) -> bool { return len(items) > 0 }\nfn average_price(items: []f32) -> f32 { if !has_items(items) { return 0 }; return total_price(items) / f32(len(items)) }\nfn discounted_total(items: []f32, rate: f32) -> f32 { return total_price(items) * (1.0 - rate) }\nfn total_with_tax(items: []f32, rate: f32) -> f32 { return discounted_total(items, rate) * 1.2 }\n"
	prose_ids, prose_enc_err := tokenizer.encode(&tok, prose_text, true)
	if !testing.expectf(t, prose_enc_err == .None, "encode prose: %v", prose_enc_err) {
		return
	}
	defer delete(prose_ids)
	code_ids, code_enc_err := tokenizer.encode(&tok, code_text, true)
	if !testing.expectf(t, code_enc_err == .None, "encode code: %v", code_enc_err) {
		return
	}
	defer delete(code_ids)
	prompts := [2]struct {
		label:  string,
		tokens: []i32,
	}{{"prose-open", prose_ids}, {"code-repetitive", code_ids}}
	for prompt_case in prompts {
		testing.expectf(
			t,
			len(prompt_case.tokens) > 16,
			"%s prompt too short: %d tokens",
			prompt_case.label,
			len(prompt_case.tokens),
		)
	}

	// Warmup/freeze pass: one sequential pass per prompt promotes the hot
	// experts into L1, then promotions freeze so the timed runs measure
	// steady state, not cold shard faults or mid-token uploads.
	for prompt_case in prompts {
		qwen4_state_reset(&state)
		if _, err := qwen4_vk_hybrid_forward_batch(
			&weights,
			&state,
			&scratch,
			&pool,
			&executor,
			prompt_case.tokens,
			0,
			true,
		);
		!testing.expectf(
			t,
			err == .None,
			"%s warmup prefill: %s",
			prompt_case.label,
			qwen4_vk_hybrid_error_string(err),
		) {
			return
		}
	}
	qwen4_vk_hybrid_set_freeze_promotions(&executor, true)

	vram_before := qwen4_vk_hybrid_vram_used_bytes()
	accounted_before := qwen4_vk_hybrid_vram_accounted_bytes(&executor)
	spec: Qwen4_Vk_Spec_State
	spec_err := qwen4_vk_spec_init(
		&spec,
		&executor,
		&state,
		&mtp_weights,
		{enable_ngram = true, enable_mtp = true, max_draft_ngram = 4, max_draft_mtp = 1},
		&pool,
	)
	if !testing.expectf(
		t,
		spec_err == .None,
		"spec init: %s (mtp=%v)",
		qwen4_vk_spec_error_string(spec_err),
		spec.last_mtp_err,
	) {
		return
	}
	defer qwen4_vk_spec_destroy(&spec)
	vram_delta := (f64(qwen4_vk_hybrid_vram_used_bytes()) - f64(vram_before)) / (1 << 20)
	accounted_delta :=
		(f64(qwen4_vk_hybrid_vram_accounted_bytes(&executor)) - f64(accounted_before)) / (1 << 20)
	fmt.printf(
		"[qwen4-spec] spec VRAM delta=%.1f MiB (driver), accounted delta=%.1f MiB, own accounting=%.1f MiB, shared_output=%v\n",
		vram_delta,
		accounted_delta,
		f64(qwen4_vk_spec_vram_delta_bytes(&spec)) / (1 << 20),
		qwen4_vk_spec_shared_output(&spec),
	)
	testing.expectf(
		t,
		vram_delta < 768.0,
		"spec VRAM delta %.1f MiB unexpectedly large",
		vram_delta,
	)

	DECODE :: 32
	for prompt_case in prompts {
		_ = qwen4_vk_spec_full_case(
			t,
			&weights,
			&state,
			&scratch,
			&pool,
			&executor,
			&spec,
			prompt_case.label,
			prompt_case.tokens,
			DECODE,
		)
	}

	// Compare the higher chained-draft caps with the same n-gram drafter.
	for max_mtp in 2 ..= 3 {
		qwen4_vk_spec_destroy(&spec)
		mtp_spec_err := qwen4_vk_spec_init(
			&spec,
			&executor,
			&state,
			&mtp_weights,
			{enable_ngram = true, enable_mtp = true, max_draft_ngram = 4, max_draft_mtp = max_mtp},
			&pool,
		)
		if !testing.expectf(
			t,
			mtp_spec_err == .None,
			"combined MTP K=%d spec init: %s (mtp=%v)",
			max_mtp,
			qwen4_vk_spec_error_string(mtp_spec_err),
			spec.last_mtp_err,
		) {
			return
		}
		for prompt_case in prompts {
			label := fmt.tprintf("%s-mtp-k%d", prompt_case.label, max_mtp)
			_ = qwen4_vk_spec_full_case(
				t,
				&weights,
				&state,
				&scratch,
				&pool,
				&executor,
				&spec,
				label,
				prompt_case.tokens,
				DECODE,
			)
		}
	}

	// MTP-only configuration: `K=2` chained drafts through a 16K shortlist,
	// n-gram disabled, so the blk.40 breakdown is exercised directly.
	qwen4_vk_spec_destroy(&spec)
	mtp_only_err := qwen4_vk_spec_init(
		&spec,
		&executor,
		&state,
		&mtp_weights,
		{enable_mtp = true, max_draft_mtp = 2, mtp_shortlist_capacity = 16384},
		&pool,
	)
	if !testing.expectf(
		t,
		mtp_only_err == .None,
		"mtp-only spec init: %s (mtp=%v)",
		qwen4_vk_spec_error_string(mtp_only_err),
		spec.last_mtp_err,
	) {
		return
	}
	defer qwen4_vk_spec_destroy(&spec)
	for prompt_case in prompts {
		label := fmt.tprintf("%s-mtp-only", prompt_case.label)
		_ = qwen4_vk_spec_full_case(
			t,
			&weights,
			&state,
			&scratch,
			&pool,
			&executor,
			&spec,
			label,
			prompt_case.tokens,
			DECODE,
		)
	}

	fmt.printf(
		"[qwen4-spec] peak RSS=%.1f MiB, driver VRAM delta since spec init=%.1f MiB\n",
		f64(qwen4_peak_rss_kib()) / 1024.0,
		(f64(qwen4_vk_hybrid_vram_used_bytes()) - f64(vram_before)) / (1 << 20),
	)
}

@(private)
qwen4_spec_quality_row :: proc(plain, verified: []f32, target: i32) -> (plain_loss, verified_loss, kld: f64) {
	plain_loss = cross_entropy_loss(plain, target)
	verified_loss = cross_entropy_loss(verified, target)
	plain_norm := plain_loss + f64(plain[target])
	verified_norm := verified_loss + f64(verified[target])
	for logit, index in plain {
		plain_log_p := f64(logit) - plain_norm
		verified_log_p := f64(verified[index]) - verified_norm
		kld += math.exp(plain_log_p) * (plain_log_p - verified_log_p)
	}
	return
}

@(test)
test_qwen4_spec_quality_row :: proc(t: ^testing.T) {
	plain := []f32{0, 0}
	shifted := []f32{100, 100}
	plain_loss, shifted_loss, shifted_kld := qwen4_spec_quality_row(plain, shifted, 0)
	testing.expect(t, abs(plain_loss - math.ln(2.0)) < 1.0e-12)
	testing.expect(t, abs(plain_loss - shifted_loss) < 1.0e-12)
	testing.expect(t, abs(shifted_kld) < 1.0e-12)
	biased := []f32{0, f32(math.ln(3.0))}
	_, biased_loss, biased_kld := qwen4_spec_quality_row(plain, biased, 0)
	testing.expect(t, abs(biased_loss - math.ln(4.0)) < 1.0e-7)
	testing.expect(t, abs(biased_kld - 0.5*math.ln(4.0/3.0)) < 1.0e-7)
}

@(private)
qwen4_spec_quality_case :: proc(
	t: ^testing.T,
	spec: ^Qwen4_Vk_Spec_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	label: string,
	tokens: []i32,
	window: int,
) -> bool {
	ROWS :: 32
	executor := spec.executor
	weights := executor.weights
	state := spec.state
	vocab := spec.vocab
	start := len(tokens) - ROWS - 1
	if !testing.expect(t, start > 0) {
		return false
	}
	reference := make([]f32, ROWS*vocab)
	defer delete(reference)
	verified := make([]f32, window*vocab)
	defer delete(verified)
	layers := len(executor.layers)
	top_k := weights.cfg.expert_used_count
	route_ids := make([]u32, layers*ROWS*top_k)
	defer delete(route_ids)
	route_flips := make([]int, layers*ROWS)
	defer delete(route_flips)
	route_recorded := make([]bool, layers*ROWS)
	defer delete(route_recorded)
	route_compared := make([]bool, layers*ROWS)
	defer delete(route_compared)
	trace := Qwen4_Route_Trace{
		ids = route_ids, flips = route_flips, recorded = route_recorded, compared = route_compared,
		rows = ROWS, layers = layers, top_k = top_k,
	}
	defer executor.route_trace = nil
	plain_ppl, verified_ppl: Perplexity_Acc
	agreement := 0
	kld: f64
	for batched in ([2]bool{false, true}) {
		qwen4_state_reset(state)
		_, prefix_err := qwen4_vk_hybrid_forward_batch(weights, state, scratch, pool, executor, tokens[:start], 0, false)
		if !testing.expectf(t, prefix_err == .None, "%s quality prefill: %v", label, prefix_err) {
			return false
		}
		if !batched {
			for row in 0 ..< ROWS {
				pos := start + row
				trace.row = row
				trace.record = true
				executor.route_trace = &trace
				logits, decode_err := qwen4_vk_hybrid_forward_token(weights, state, scratch, pool, executor, tokens[pos], pos)
				executor.route_trace = nil
				if !testing.expectf(t, decode_err == .None, "%s quality decode at %d: %v", label, pos, decode_err) {
					return false
				}
				copy(reference[row*vocab:][:vocab], logits)
			}
			continue
		}
		for row := 0; row < ROWS; row += window {
			pos := start + row
			count := min(window, ROWS-row)
			inputs := tokens[pos:][:count]
			trace.row = row
			trace.record = false
			executor.route_trace = &trace
			result, verify_err := qwen4_vk_hybrid_verify_batch(executor, state, inputs, verified, nil, scratch, pool, &spec.snap)
			executor.route_trace = nil
			if !testing.expectf(t, verify_err == .None, "%s quality verify at %d: %v", label, pos, verify_err) {
				return false
			}
			if count > 1 {
				commit_err := qwen4_vk_hybrid_commit_or_rollback(executor, state, &spec.snap, pos, count, inputs, scratch, pool)
				if !testing.expectf(t, commit_err == .None, "%s quality commit at %d: %v", label, pos, commit_err) {
					return false
				}
			}
			for offset in 0 ..< count {
				plain := reference[(row+offset)*vocab:][:vocab]
				batched_logits := verified[offset*vocab:][:vocab]
				plain_top := argmax(plain)
				verified_top := argmax(batched_logits)
				if !testing.expectf(t, plain_top >= 0 && verified_top >= 0 && result.tokens[offset] == verified_top,
					"%s quality argmax at %d: plain %d, verify row %d, device %d", label, pos+offset, plain_top, verified_top, result.tokens[offset]) {
					return false
				}
				agreement += int(plain_top == verified_top)
				plain_loss, verified_loss, row_kld := qwen4_spec_quality_row(plain, batched_logits, tokens[pos+offset+1])
				add(&plain_ppl, plain_loss)
				add(&verified_ppl, verified_loss)
				kld += row_kld
			}
		}
	}
	plain, batched := ppl(&plain_ppl), ppl(&verified_ppl)
	mean_kld := kld / f64(ROWS)
	fmt.printf("[qwen4-spec] %s teacher-forced M=%d: PPL %.4f -> %.4f (%+.2f%%), KL(plain || verify) %.6g nats/token, top-1 %d/%d\n",
		label, window, plain, batched, 100*(batched/plain-1), mean_kld, agreement, ROWS)
	total_flips, missing_routes := 0, 0
	for layer in 0 ..< layers {
		for row in 0 ..< ROWS {
			index := layer*ROWS+row
			if !route_recorded[index] || !route_compared[index] {
				missing_routes += 1
				fmt.printf("[qwen4-spec] %s router layer=%d token=%d unavailable\n", label, layer, row)
			} else if flips := route_flips[index]; flips > 0 {
				total_flips += flips
				fmt.printf("[qwen4-spec] %s router layer=%d token=%d flipped=%d/%d\n", label, layer, row, flips, top_k)
			}
		}
	}
	fmt.printf("[qwen4-spec] %s router flips=%d missing layer-tokens=%d\n", label, total_flips, missing_routes)
	return testing.expectf(t, plain >= 1 && batched >= 1 && !math.is_inf(plain) && !math.is_inf(batched) &&
		mean_kld >= -1.0e-12 && !math.is_inf(mean_kld), "%s invalid quality metrics", label)
}

// TERNSHIFT_TEST_QWEN4_BATCH_FULL=1 enables the 35B timing, state and quality
// checks. Run standalone with one test thread and `-o:speed -microarch:native`.
@(test)
test_qwen4_vk_prefill_verify_profiles_full :: proc(t: ^testing.T) {
	if !qwen4_vk_hybrid_batch_full_enabled() {
		return
	}
	qwen4_full_model_path := modeldir.resolve(QWEN4_FULL_MODEL_REL)
	if qwen4_full_model_path == "" {
		return
	}
	file, open_err := gguf.open(qwen4_full_model_path, .Auto)
	if !testing.expectf(t, open_err == .None, "open %s: %v", qwen4_full_model_path, open_err) {
		return
	}
	defer gguf.close(file)
	weights, load_err := qwen4_weights_load(file, {mtp = .Skip})
	if !testing.expectf(t, load_err == .None, "load weights: %s", qwen4_error_string(load_err)) {
		return
	}
	defer qwen4_weights_destroy(&weights)
	mtp_weights, mtp_load_err := qwen4_mtp_weights_load(file, weights.cfg)
	if !testing.expectf(t, mtp_load_err == .None, "load mtp weights: %s", qwen4_error_string(mtp_load_err)) {
		return
	}
	defer qwen4_mtp_weights_destroy(&mtp_weights)
	tok, tok_err := load_tokenizer(file)
	if !testing.expectf(t, tok_err == .None, "load tokenizer: %v", tok_err) {
		return
	}
	defer tokenizer.destroy(&tok)

	state, state_err := qwen4_state_init(&weights, 1024)
	if !testing.expectf(t, state_err == .None, "state init: %s", qwen4_error_string(state_err)) {
		return
	}
	defer qwen4_state_destroy(&state)
	scratch: cpu.Scratch
	if scratch_err := cpu.scratch_init(&scratch, state.hidden); scratch_err != nil {
		testing.expect(t, false, "profile scratch init failed")
		return
	}
	defer cpu.scratch_destroy(&scratch)

	prompt512 := make([]i32, 512)
	defer delete(prompt512)
	for &token, index in prompt512 {
		token = i32(3 + (index*37)%997)
	}
	prose_text := "The harbour town kept its boats close to the shore in winter, because the north wind rolled in off the water most afternoons and pushed spray across the promenade. Marta walked the length of the pier each morning before opening her bakery, listening to gulls quarrel over the fishing crates."
	code_text := "fn total_price(items: []f32) -> f32 { sum := f32(0); for v in items { sum += v }; return sum }\nfn clamp_total(values: []f32, lo: f32, hi: f32) -> f32 { total := total_price(values); return min(max(total, lo), hi) }\nfn average_price(items: []f32) -> f32 { if !has_items(items) { return 0 }; return total_price(items) / f32(len(items)) }\n"
	prose_ids, prose_err := tokenizer.encode(&tok, prose_text, true)
	if !testing.expectf(t, prose_err == .None, "encode prose: %v", prose_err) {
		return
	}
	defer delete(prose_ids)
	code_ids, code_err := tokenizer.encode(&tok, code_text, true)
	if !testing.expectf(t, code_err == .None, "encode code: %v", code_err) {
		return
	}
	defer delete(code_ids)

	snap_probe := linux_resource_snapshot_probe()
	for profile in ([2]Execution_Profile{.Balanced, .Performance}) {
		budget := os_profile_compute_budget(profile, snap_probe)
		threads := budget.threads
		if threads <= 0 {
			threads = 8
		}
		pool: tensor.Thread_Pool
		if pool_err := tensor.thread_pool_init(&pool, threads); pool_err != tensor.Pool_Error.None {
			testing.expectf(t, false, "%v: thread pool init: %v", profile, pool_err)
			return
		}
		defer tensor.thread_pool_destroy(&pool)
		executor: Qwen4_Vk_Hybrid_Executor
		init_err := qwen4_vk_hybrid_init(&executor, &weights, {
			profile = true, max_seq = state.max_seq, cpu_threads = threads,
			vram_total_bytes = budget.vram_budget_bytes, low_priority = budget.gpu.low_priority,
		})
		if init_err == .Vulkan || init_err == .Unsupported_Device {
			fmt.printf("[qwen4-profile] %v skipping: %s (%v)\n", profile, qwen4_vk_hybrid_error_string(init_err), executor.last_vk_error)
			continue
		}
		if !testing.expectf(t, init_err == .None, "%v hybrid init: %s", profile, qwen4_vk_hybrid_error_string(init_err)) {
			return
		}
		defer qwen4_vk_hybrid_destroy(&executor)
		testing.expectf(t, executor.trunk_enabled, "%v profile must enable the GPU trunk", profile)
		if warm_err := qwen4_vk_hybrid_warmup(&executor); warm_err != .None {
			testing.expectf(t, false, "%v warmup: %s", profile, qwen4_vk_hybrid_error_string(warm_err))
			return
		}
		// Warm L1 residency with one sequential M=1 pp128 pass, then freeze.
		qwen4_state_reset(&state)
		if _, warm_err := qwen4_vk_hybrid_forward_tokens(&weights, &state, &scratch, &pool, &executor, prompt512[:128], 0); warm_err != .None {
			testing.expectf(t, false, "%v pp128 warmup: %s", profile, qwen4_vk_hybrid_error_string(warm_err))
			return
		}
		qwen4_vk_hybrid_set_freeze_promotions(&executor, true)

		qwen4_state_reset(&state)
		pp128_start := time.now()
		pp128_logits, pp128_err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, prompt512[:128], 0, true)
		pp128_seconds := time.duration_seconds(time.since(pp128_start))
		if !testing.expectf(t, pp128_err == .None, "%v pp128: %s", profile, qwen4_vk_hybrid_error_string(pp128_err)) {
			return
		}
		next_tok := i32(qwen4_argmax(pp128_logits))
		tg_start := time.now()
		for step in 0 ..< 32 {
			next, step_err := qwen4_vk_hybrid_forward_token_argmax(&weights, &state, &scratch, &pool, &executor, next_tok, 128+step)
			if !testing.expectf(t, step_err == .None, "%v tg step %d: %s", profile, step, qwen4_vk_hybrid_error_string(step_err)) {
				return
			}
			next_tok = next
		}
		tg_seconds := time.duration_seconds(time.since(tg_start))

		qwen4_state_reset(&state)
		pp512_start := time.now()
		_, pp512_err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, prompt512, 0, true)
		pp512_seconds := time.duration_seconds(time.since(pp512_start))
		if !testing.expectf(t, pp512_err == .None, "%v pp512: %s", profile, qwen4_vk_hybrid_error_string(pp512_err)) {
			return
		}

		verify_ms, rollback_ms: [QWEN4_VK_HYBRID_BATCH_MAX_VERIFY]f64
		{
			snap: Qwen4_Vk_Hybrid_Snapshot
			if snap_err := qwen4_vk_hybrid_snapshot_init(&snap, &executor, &state); !testing.expectf(t, snap_err == .None, "%v snapshot init: %s", profile, qwen4_vk_hybrid_error_string(snap_err)) {
				return
			}
			defer qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
			vtoks := prompt512[128:132]
			next_after := prompt512[132]
			vocab := weights.cfg.vocab_size
			for accepted in ([3]int{1, 2, 4}) {
				rows := make([]f32, len(vtoks)*vocab)
				defer delete(rows)
				reference_rows := make([]f32, len(rows))
				defer delete(reference_rows)
				reference_next := make([]f32, vocab)
				defer delete(reference_next)
				for trial in 0 ..< 2 {
					qwen4_state_reset(&state)
					_, prefix_err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, prompt512[:128], 0, false)
					if !testing.expect_value(t, prefix_err, Qwen4_Vk_Hybrid_Error.None) {
						return
					}
					inputs := vtoks
					other_suffix: [4]i32
					if accepted < len(vtoks) && trial == 1 {
						copy(other_suffix[:], prompt512[200:204])
						copy(other_suffix[:accepted], vtoks[:accepted])
						inputs = other_suffix[:]
					}
					snapshot := &snap if accepted < len(vtoks) || trial == 1 else nil
					result, verify_err := qwen4_vk_hybrid_verify_batch(&executor, &state, inputs, rows, nil, &scratch, &pool, snapshot)
					if !testing.expect_value(t, verify_err, Qwen4_Vk_Hybrid_Error.None) {
						return
					}
					for index in 0 ..< accepted {
						row_argmax := argmax(rows[index*vocab:][:vocab])
						testing.expect(t, row_argmax >= 0)
						testing.expect_value(t, result.tokens[index], row_argmax)
					}
					if snapshot != nil {
						commit_err := qwen4_vk_hybrid_commit_or_rollback(&executor, &state, &snap, 128, accepted, inputs, &scratch, &pool)
						if !testing.expect_value(t, commit_err, Qwen4_Vk_Hybrid_Error.None) {
							return
						}
					}
					testing.expect_value(t, state.pos, 128+accepted)
					next, next_err := qwen4_vk_hybrid_forward_token(&weights, &state, &scratch, &pool, &executor, next_after, state.pos)
					if !testing.expect_value(t, next_err, Qwen4_Vk_Hybrid_Error.None) {
						return
					}
					testing.expect(t, argmax(next) >= 0)
					if trial == 0 {
						copy(reference_rows, rows)
						copy(reference_next, next)
					} else {
						end := accepted*vocab
						row_diff := qwen4_vk_hybrid_batch_max_diff(reference_rows[:end], rows[:end])
						next_diff := qwen4_vk_hybrid_batch_max_diff(reference_next, next)
						fmt.printf("[qwen4-profile] %v same-path accepted=%d row_diff=%g next_diff=%g\n", profile, accepted, row_diff, next_diff)
						testing.expectf(t, row_diff <= 1.0e-5 && next_diff <= 1.0e-5, "%v accepted=%d snapshot or suffix changed logits", profile, accepted)
					}
				}
			}
			for mcount in 1 ..= QWEN4_VK_HYBRID_BATCH_MAX_VERIFY {
				qwen4_state_reset(&state)
				if _, err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, prompt512[:128], 0, false); err != .None {
					testing.expectf(t, false, "%v verify timing prefix: %s", profile, qwen4_vk_hybrid_error_string(err))
					return
				}
				REPS :: 4
				verify_seconds, rollback_seconds: f64
				for _ in 0 ..< REPS {
					pos := state.pos
					inputs := prompt512[pos:][:mcount]
					start := time.now()
					if _, verify_err := qwen4_vk_hybrid_verify_batch(&executor, &state, inputs, nil, nil, &scratch, &pool, &snap); verify_err != .None {
						testing.expectf(t, false, "%v verify timing M=%d: %v", profile, mcount, verify_err)
						return
					}
					verify_seconds += time.duration_seconds(time.since(start))
					if mcount == 1 {
						continue
					}
					start = time.now()
					if commit_err := qwen4_vk_hybrid_commit_or_rollback(&executor, &state, &snap, pos, 1, inputs, &scratch, &pool); commit_err != .None {
						testing.expectf(t, false, "%v verify timing commit M=%d: %v", profile, mcount, commit_err)
						return
					}
					rollback_seconds += time.duration_seconds(time.since(start))
				}
				verify_ms[mcount-1] = verify_seconds/f64(REPS)*1000.0
				rollback_ms[mcount-1] = rollback_seconds/f64(REPS)*1000.0
			}
		}

		spec: Qwen4_Vk_Spec_State
		spec_err := qwen4_vk_spec_init(&spec, &executor, &state, &mtp_weights, {enable_ngram = true, enable_mtp = true, max_draft_ngram = 4, max_draft_mtp = 1}, &pool)
		if !testing.expectf(t, spec_err == .None, "%v spec init: %s", profile, qwen4_vk_spec_error_string(spec_err)) {
			return
		}
		defer qwen4_vk_spec_destroy(&spec)
		for fixture in ([2]struct {label: string, ids: []i32}{{"prose", prose_ids}, {"code", code_ids}}) {
			label := fmt.tprintf("%v-%s", profile, fixture.label)
			if !qwen4_vk_spec_full_case(t, &weights, &state, &scratch, &pool, &executor, &spec, label, fixture.ids, 32) {
				return
			}
			for window in 2 ..= QWEN4_VK_HYBRID_BATCH_MAX_VERIFY {
				if !qwen4_spec_quality_case(t, &spec, &scratch, &pool, label, fixture.ids, window) {
					return
				}
			}
		}

		pp128_rate := f64(0)
		if pp128_seconds > 0 {
			pp128_rate = 128.0/pp128_seconds
		}
		pp512_rate := f64(0)
		if pp512_seconds > 0 {
			pp512_rate = 512.0/pp512_seconds
		}
		tg_rate := f64(0)
		tg_ms := f64(0)
		if tg_seconds > 0 {
			tg_rate = 32.0/tg_seconds
			tg_ms = tg_seconds/32.0*1000.0
		}
		accounted := f64(qwen4_vk_hybrid_vram_accounted_bytes(&executor))/(1 << 20)
		fmt.printf(
			"[qwen4-profile] %v budget_vram=%.1f MiB threads=%d pp128=%.3f tok/s pp512=%.3f tok/s tg32(M1)=%.3f tok/s (%.3f ms/tok) M1-M5 verify=%v ms rollback=%v ms accounted=%.1f MiB\n",
			profile, f64(budget.vram_budget_bytes)/(1 << 20), threads, pp128_rate, pp512_rate, tg_rate, tg_ms, verify_ms, rollback_ms, accounted,
		)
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

// Regression for the inflated M=1 baseline (round 26 run 1: 38.4 ms against
// 27 ms plain): the gate must not draft, or arm a pause, before it has every
// warm-up sample, so a cold first step cannot become the baseline.
@(test)
test_qwen4_spec_gate_waits_for_m1_warmup :: proc(t: ^testing.T) {
	gate := Qwen4_Vk_Spec_Gate{enabled = true, backoff = 1}
	gate.sources[.Mtp].proposed[0] = 20
	gate.sources[.Mtp].accepted[0] = 20
	cold := []f64{48.0e6, 38.0e6, 27.0e6}
	for sample, index in cold {
		testing.expect_value(t, qwen4_vk_spec_gate_draft_len(&gate, .Mtp, 3), 0)
		qwen4_vk_spec_gate_decline(&gate)
		testing.expect_value(t, qwen4_vk_spec_gate_paused(&gate), false)
		testing.expect_value(t, gate.backoff, 1)
		qwen4_vk_spec_gate_record_m1(&gate, sample)
		testing.expect_value(t, gate.m1_samples, index+1)
	}
	testing.expect_value(t, gate.ema_m1_ns, 27.0e6)
	testing.expect(t, qwen4_vk_spec_gate_draft_len(&gate, .Mtp, 3) > 0)
}

// The MTP shortlist follows the stream: once the recent-token ring is full,
// each new distinct token above the base evicts the oldest, and evicted ids
// leave the shortlist.
@(test)
test_qwen4_spec_shortlist_ring_follows_recent_tokens :: proc(t: ^testing.T) {
	vocab :: 64
	shortlist: [8]u32
	seen: [(vocab+63)/64]u64
	ring: [4]u32
	spec := Qwen4_Vk_Spec_State{
		vocab = vocab, shortlist = shortlist[:], shortlist_seen = seen[:], shortlist_hist = ring[:],
		shortlist_base = 4, shortlist_dirty = true,
	}
	qwen4_vk_spec_shortlist_fill_base(spec.shortlist, spec.shortlist_base)
	qwen4_vk_spec_ingest(&spec, []i32{40, 41, 40, 2, 42, 43})
	ids := qwen4_vk_spec_shortlist_ids(&spec, 44)
	testing.expect_value(t, len(ids), 8)
	// Ring holds 41 42 43 44 (40 was evicted by 44); the base is 0, 1, 2, 3.
	for token in ([]u32{41, 42, 43, 44, 0, 1, 2, 3}) {
		testing.expectf(t, slice.contains(ids, token), "token %d missing from %v", token, ids)
	}
	testing.expect(t, !slice.contains(ids, 40))
	// Far past the ring capacity the newest tokens still enter.
	for token in 50 ..< 60 {
		qwen4_vk_spec_ingest(&spec, []i32{i32(token)})
	}
	ids = qwen4_vk_spec_shortlist_ids(&spec, -1)
	for token in ([]u32{56, 57, 58, 59}) {
		testing.expectf(t, slice.contains(ids, token), "token %d missing from %v", token, ids)
	}
	testing.expect(t, !slice.contains(ids, 44) && !slice.contains(ids, 55))
	testing.expect_value(t, spec.shortlist_hist_n, 4)
	set := 0
	for word in seen {
		set += int(intrinsics.count_ones(word))
	}
	testing.expect_value(t, set, 4)
}

@(test)
test_qwen4_spec_shortlist_layout_and_env :: proc(t: ^testing.T) {
	testing.expect_value(t, qwen4_vk_spec_shortlist_layout(32768), Qwen4_Vk_Spec_Shortlist_Layout{24576, 4096, 4096})
	testing.expect_value(t, qwen4_vk_spec_shortlist_layout(16384), Qwen4_Vk_Spec_Shortlist_Layout{12288, 2048, 2048})
	testing.expect_value(t, qwen4_vk_spec_shortlist_layout(65536), Qwen4_Vk_Spec_Shortlist_Layout{57344, 4096, 4096})
	testing.expect_value(t, qwen4_vk_spec_shortlist_layout(4), Qwen4_Vk_Spec_Shortlist_Layout{4, 0, 0})
	testing.expect_value(t, qwen4_vk_spec_shortlist_layout(0), Qwen4_Vk_Spec_Shortlist_Layout{})
	vocab :: 248320
	testing.expect_value(t, qwen4_vk_spec_parse_shortlist("24576", vocab), 24576)
	testing.expect_value(t, qwen4_vk_spec_parse_shortlist(" 16384\n", vocab), 16384)
	testing.expect_value(t, qwen4_vk_spec_parse_shortlist("", vocab), 0)
	testing.expect_value(t, qwen4_vk_spec_parse_shortlist("0", vocab), 0)
	testing.expect_value(t, qwen4_vk_spec_parse_shortlist("-8", vocab), 0)
	testing.expect_value(t, qwen4_vk_spec_parse_shortlist("16k", vocab), 0)
	testing.expect_value(t, qwen4_vk_spec_parse_shortlist("248320", vocab), 0)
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

// qwen4_vk_spec_test_conf_gate builds a warm gate with M=1 30 ms, M=2 34 ms,
// M=3 42 ms, position acceptance 0.7 and 0.8, and a position-0 calibration
// where top-1 probabilities near 1 match 90% of the time and those near 0
// match 20% of the time.
@(private = "file")
qwen4_vk_spec_test_conf_gate :: proc() -> Qwen4_Vk_Spec_Gate {
	gate := Qwen4_Vk_Spec_Gate{enabled = true, backoff = 1}
	qwen4_vk_spec_test_gate_warm(&gate, 30.0e6)
	source := &gate.sources[.Mtp]
	source.cost_ns[2] = 34.0e6
	source.cost_ns[3] = 42.0e6
	source.proposed[0], source.accepted[0] = 100, 70
	source.proposed[1], source.accepted[1] = 100, 80
	gate.mtp_confidence[0][QWEN4_VK_SPEC_CONFIDENCE_BINS-1] = {trials = 100, matches = 90}
	gate.mtp_confidence[0][0] = {trials = 100, matches = 20}
	return gate
}

@(test)
test_qwen4_spec_confidence_gates_chain_depth :: proc(t: ^testing.T) {
	gate := qwen4_vk_spec_test_conf_gate()
	testing.expect_value(t, qwen4_vk_spec_gate_draft_len(&gate, .Mtp, 2), 2)
	// Confident first draft: 2.62 tokens / 42 ms beats 1.90 / 34 ms.
	testing.expect(t, qwen4_vk_spec_gate_extend_chain(&gate, []f32{0.95}))
	// Uncertain first draft: 1.36 / 42 ms loses to 1.20 / 34 ms, stop at M=2.
	testing.expect(t, !qwen4_vk_spec_gate_extend_chain(&gate, []f32{0.1}))
	// No calibration samples: the head probability is its own prior.
	empty := qwen4_vk_spec_test_conf_gate()
	empty.mtp_confidence = {}
	testing.expect(t, qwen4_vk_spec_gate_extend_chain(&empty, []f32{0.9}))
	testing.expect(t, !qwen4_vk_spec_gate_extend_chain(&empty, []f32{0.05}))
	// A disabled, cold or already full chain never stops early.
	off := gate
	off.enabled = false
	testing.expect(t, qwen4_vk_spec_gate_extend_chain(&off, []f32{0.1}))
	cold := Qwen4_Vk_Spec_Gate{enabled = true, backoff = 1}
	testing.expect(t, qwen4_vk_spec_gate_extend_chain(&cold, []f32{0.1}))
	testing.expect(t, qwen4_vk_spec_gate_extend_chain(&gate, nil))
	full: [QWEN4_VK_SPEC_MAX_DRAFT_MTP]f32
	testing.expect(t, qwen4_vk_spec_gate_extend_chain(&gate, full[:]))
}

@(test)
test_qwen4_spec_confidence_calibrates_chain_positions :: proc(t: ^testing.T) {
	gate := Qwen4_Vk_Spec_Gate{enabled = true, backoff = 1}
	probs := []f32{0.9, 0.3, 0.8}
	// Draft 1 rejected: position 1 is observed as a miss, position 2 never ran.
	qwen4_vk_spec_observe_mtp_chain(&gate, probs, 1)
	testing.expect_value(t, gate.mtp_confidence[0][3].trials, 0)
	testing.expect_value(t, gate.mtp_confidence[1][1].trials, 1)
	testing.expect_value(t, gate.mtp_confidence[1][1].matches, 0)
	testing.expect_value(t, gate.mtp_confidence[2][3].trials, 0)
	// All accepted: both chained positions count as matches.
	qwen4_vk_spec_observe_mtp_chain(&gate, probs, 3)
	testing.expect_value(t, gate.mtp_confidence[1][1].matches, 1)
	testing.expect_value(t, gate.mtp_confidence[2][3].matches, 1)
	testing.expect_value(t, qwen4_vk_spec_mtp_match(&gate, 2, 0.8), f32((1+0.8)/(1+1)))
	// An out-of-range probability falls back to the position's acceptance.
	testing.expect_value(t, qwen4_vk_spec_mtp_match(&gate, 0, -1), f32(0.5))
}

@(test)
test_qwen4_spec_summary_reports_mtp_windows :: proc(t: ^testing.T) {
	spec: Qwen4_Vk_Spec_State
	st := &spec.stats
	st.rounds = 3
	st.draft_ns = 9_000_000
	st.mtp_draft_calls = 3
	st.mtp_conf_stops = 1
	st.mtp_window_rounds[2] = 1
	st.mtp_window_ns[2] = 30_000_000
	st.mtp_window_verify_ns[2] = 25_000_000
	st.mtp_window_rounds[3] = 1
	st.mtp_window_ns[3] = 45_000_000
	st.mtp_window_verify_ns[3] = 36_000_000
	st.mtp_proposed_at = {2, 1, 0, 0}
	st.mtp_accepted_at = {1, 1, 0, 0}
	summary := qwen4_vk_spec_round_summary(&spec, context.temp_allocator)
	testing.expectf(t, strings.contains(summary, "MTP 3 draft calls, 3.00 ms/draft, 1 confidence stops"), "%s", summary)
	testing.expectf(t, strings.contains(summary, "M=2 1 rounds 30.00 ms (verify 25.00)"), "%s", summary)
	testing.expectf(t, strings.contains(summary, "M=3 1 rounds 45.00 ms (verify 36.00)"), "%s", summary)
	testing.expectf(t, strings.contains(summary, "accepted by position 1/2 1/1"), "%s", summary)
}
