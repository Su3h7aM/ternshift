package model

// Host-only tests for the LFM3 draft-length governor. They need no device: the
// governor is pure arithmetic over measured step and round times, and the
// interesting behaviour is which draft length it picks and when it pauses.

import "core:testing"

@(test)
test_lfm3_spec_gate_disabled_drafts_the_cap :: proc(t: ^testing.T) {
	gate := Lfm3_Vk_Spec_Gate{}
	testing.expect_value(t, lfm3_vk_spec_gate_draft_len(&gate, 3), 3)
}

@(test)
test_lfm3_spec_gate_waits_for_an_m1_baseline :: proc(t: ^testing.T) {
	gate := Lfm3_Vk_Spec_Gate{enabled = true}
	testing.expect_value(t, lfm3_vk_spec_gate_draft_len(&gate, 4), 0)
	lfm3_vk_spec_gate_record_m1(&gate, 2e8)
	testing.expect_value(t, lfm3_vk_spec_gate_draft_len(&gate, 4), 0)
	lfm3_vk_spec_gate_record_m1(&gate, 1e8)
	testing.expect_value(t, lfm3_vk_spec_gate_draft_len(&gate, 4), 0)
	lfm3_vk_spec_gate_record_m1(&gate, 1e8)
	testing.expect_value(t, gate.ema_m1_ns, f64(1e8))
	if got := lfm3_vk_spec_gate_draft_len(&gate, 4); got != 1 {
		testing.expectf(t, false, "a cheap unmeasured verify should draft one token, got %d", got)
	}
}

// With no measured cost yet the governor extrapolates a column at 0.35x of an
// M=1 step, so one drafted token is expected to pay. Once a round is measured
// at more than E[L] x the M=1 step, drafting must stop.
@(test)
test_lfm3_spec_gate_stops_when_a_round_costs_more_than_it_emits :: proc(t: ^testing.T) {
	gate := Lfm3_Vk_Spec_Gate{enabled = true}
	for _ in 0 ..< LFM3_VK_SPEC_GATE_BASELINE_SAMPLES {
		lfm3_vk_spec_gate_record_m1(&gate, 1e8)
	}
	for _ in 0 ..< 24 {
		lfm3_vk_spec_gate_record_round(&gate, 1, 0, 2.4e8)
	}
	testing.expectf(
		t,
		lfm3_vk_spec_gate_draft_len(&gate, 4) == 0,
		"a 2.4x round emitting 1.2 tokens must not draft",
	)
	// The next round is still allowed to probe so the estimate stays current.
	gate.probe = true
	testing.expect_value(t, lfm3_vk_spec_gate_draft_len(&gate, 4), 1)
}

// A round that emits more tokens per unit time than plain decoding keeps
// drafting, and the governor prefers the wider window when it measures better.
@(test)
test_lfm3_spec_gate_prefers_the_paying_width :: proc(t: ^testing.T) {
	gate := Lfm3_Vk_Spec_Gate{enabled = true}
	for _ in 0 ..< LFM3_VK_SPEC_GATE_BASELINE_SAMPLES {
		lfm3_vk_spec_gate_record_m1(&gate, 1e8)
	}
	// One draft, almost always accepted, at 1.2x the M=1 step.
	for _ in 0 ..< 40 {
		lfm3_vk_spec_gate_record_round(&gate, 1, 1, 1.2e8)
	}
	testing.expectf(
		t,
		lfm3_vk_spec_gate_draft_len(&gate, 4) >= 1,
		"a 1.2x round emitting ~2 tokens must draft",
	)
	// Two drafts, both accepted, at 1.35x: E[2] is large enough to win.
	for _ in 0 ..< 40 {
		lfm3_vk_spec_gate_record_round(&gate, 2, 2, 1.35e8)
	}
	testing.expectf(
		t,
		lfm3_vk_spec_gate_draft_len(&gate, 4) >= 2,
		"a 1.35x round emitting ~3 tokens must widen",
	)
}

@(test)
test_lfm3_spec_gate_backoff_grows_and_bounds :: proc(t: ^testing.T) {
	gate := Lfm3_Vk_Spec_Gate{enabled = true}
	for _ in 0 ..< LFM3_VK_SPEC_GATE_BASELINE_SAMPLES {
		lfm3_vk_spec_gate_record_m1(&gate, 1e8)
	}
	for _ in 0 ..< 8 {
		lfm3_vk_spec_gate_decline(&gate)
		testing.expect(t, gate.pause_left <= LFM3_VK_SPEC_GATE_MAX_BACKOFF)
		testing.expect(t, gate.pause_left >= 1)
	}
	testing.expect_value(t, gate.backoff, LFM3_VK_SPEC_GATE_MAX_BACKOFF)
	testing.expect(t, lfm3_vk_spec_gate_paused(&gate))
	lfm3_vk_spec_gate_consume_pause(&gate, LFM3_VK_SPEC_GATE_MAX_BACKOFF - 1)
	testing.expect_value(t, lfm3_vk_spec_gate_draft_len(&gate, 4), 0)
	lfm3_vk_spec_gate_consume_pause(&gate, 8)
	testing.expect(t, !lfm3_vk_spec_gate_paused(&gate))
	testing.expect(t, gate.probe, "draining a pause must arm a probe")
}

@(test)
test_lfm3_spec_gate_counts_only_reached_positions :: proc(t: ^testing.T) {
	gate := Lfm3_Vk_Spec_Gate{enabled = true}
	lfm3_vk_spec_gate_record_round(&gate, 4, 1, 2e8)
	testing.expect_value(t, gate.proposed, [4]f32{1, 1, 0, 0})
	testing.expect_value(t, gate.accepted, [4]f32{1, 0, 0, 0})
}
