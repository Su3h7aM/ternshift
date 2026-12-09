package main

import "core:encoding/json"
import "core:strings"
import "core:testing"

@(test)
test_metrics_aggregates_by_phase_and_preserves_context_windows :: proc(t: ^testing.T) {
	capture: Run_Metrics
	capture.options = {enabled = true, json_path = "memory", window = 3}
	defer metrics_cleanup(&capture)
	metrics_add_step(&capture, .Prefill, 0, 0, {
		tokens = 2,
		wall_ns = 4_000_000,
		experts = {resident_hits = 3, resident_misses = 1, promotion_bytes = 1024},
		vulkan = {submits = 2, max_submission_ns = 2_000_000},
	})
	metrics_add_step(&capture, .Prefill, 2, 4_000_000, {
		tokens = 2,
		wall_ns = 8_000_000,
		experts = {resident_hits = 1, resident_misses = 3, promotion_bytes = 2048},
		vulkan = {submits = 1, max_submission_ns = 7_000_000},
	})
	metrics_add_step(&capture, .Decode, 4, 12_000_000, {
		tokens = 1,
		wall_ns = 20_000_000,
		experts = {resident_hits = 9, resident_misses = 1},
		vulkan = {
			submits = 3,
			fence_waits = 1,
			fence_wait_ns = 3_000_000_000,
			max_fence_wait_ns = 3_000_000_000,
			slow_fence_waits = 1,
			max_submission_ns = 15_000_000,
			slow_submissions = 1,
			max_dispatch_ns = 11_000_000,
		},
	})
	metrics_flush_window(&capture, .Decode)

	prefill := metrics_phase_summary(&capture.phase[.Prefill])
	decode := metrics_phase_summary(&capture.phase[.Decode])
	testing.expect_value(t, prefill.wall_ms_per_token, 3)
	testing.expect_value(t, prefill.submits_per_token, 0.75)
	testing.expect_value(t, prefill.gpu_expert_hit_rate, Maybe(f64)(0.5))
	testing.expect_value(t, prefill.totals.experts.promotion_bytes, 3072)
	testing.expect_value(t, prefill.totals.vulkan.max_submission_ns, 7_000_000)
	testing.expect_value(t, decode.wall_ms_per_token, 20)
	testing.expect_value(t, decode.gpu_expert_hit_rate, Maybe(f64)(0.9))
	testing.expect_value(t, decode.totals.vulkan.max_dispatch_ns, 11_000_000)

	responsiveness := metrics_responsiveness(&capture.phase[.Prefill], &capture.phase[.Decode])
	testing.expect_value(t, responsiveness.max_fence_wait_ms, Maybe(f64)(3000))
	testing.expect_value(t, responsiveness.slow_submissions, 1)
	testing.expect_value(t, responsiveness.slow_fence_waits, 1)
	if testing.expect_value(t, len(capture.windows), 2) {
		testing.expect_value(t, capture.windows[0].ctx_end, 4)
		testing.expect_value(t, capture.windows[0].wall_ns, 12_000_000)
		testing.expect_value(t, capture.windows[1].ctx_start, 4)
		testing.expect_value(t, capture.windows[1].tokens_per_second, 50)
	}
	if testing.expect_value(t, len(capture.steps), 3) {
		testing.expect_value(t, capture.steps[1].wall_ms_per_token, 4)
		testing.expect_value(t, capture.steps[2].phase, "decode")
	}
}

@(test)
test_metrics_json_reports_unavailable_latencies_as_null :: proc(t: ^testing.T) {
	payload, marshal_err := json.marshal(Metrics_Report{trace_events = []Trace_Event{{ph = "X"}}})
	if !testing.expect_value(t, marshal_err, nil) {
		return
	}
	defer delete(payload)
	testing.expect(t, strings.contains(string(payload), `"p99_ms":null`))
	testing.expect(t, strings.contains(string(payload), `"max_ms":null`))
	decoded: struct {
		responsiveness: Responsiveness_Metrics,
		trace_events: []Trace_Event `json:"traceEvents"`,
	}
	if !testing.expect_value(t, json.unmarshal(payload, &decoded), nil) {
		return
	}
	defer delete(decoded.trace_events)
	testing.expect_value(t, decoded.responsiveness.submission.p99_ms, nil)
	testing.expect_value(t, decoded.responsiveness.dispatch.max_ms, nil)
	if testing.expect_value(t, len(decoded.trace_events), 1) {
		testing.expect_value(t, decoded.trace_events[0].ph, "X")
		defer delete(decoded.trace_events[0].ph)
	}
}
