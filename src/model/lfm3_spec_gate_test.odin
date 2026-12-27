package model

// Host-only tests for the LFM3 draft-length governor. They need no device: the
// governor is pure arithmetic over measured step and round times, and the
// interesting behaviour is which draft length it picks and when it pauses.

import "core:testing"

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
