package main

import "core:encoding/json"
import "core:strings"
import "core:testing"
import vk "./vk"

@(test)
test_metrics_shader_capture_starts_with_empty_map :: proc(t: ^testing.T) {
	engine: Qwen4_Vk_Engine
	session := Session{engine = &engine}
	capture: Run_Metrics
	metrics_attach(&capture, &session, {enabled = true, profile_shaders = true})
	defer vk.metrics_destroy(capture.ctx, &capture.vulkan)
	defer metrics_cleanup(&capture)

	testing.expect_value(t, len(capture.vulkan.shaders), 0)
	start := metrics_step_begin(&session, .Prefill)
	testing.expect(t, capture.vulkan.profile_shaders)
	capture.vulkan.shaders["prefill"] = {}
	metrics_step_end(&session, .Prefill, start, 0, 1)
	_ = metrics_step_begin(&session, .Decode)
	testing.expect(t, capture.vulkan.profile_shaders)
	testing.expect_value(t, len(capture.vulkan.shaders), 0)
	testing.expect_value(t, len(capture.prefill_shader_timings), 1)
}

@(test)
test_metrics_shader_summary_uses_decode_tokens_and_read_coverage :: proc(t: ^testing.T) {
	shaders := make(map[string]vk.Shader_Timing)
	defer delete(shaders)
	shaders["projection"] = {4, 8_000_000, 64_000_000, 4}
	shaders["elementwise"] = {2, 2_000_000, 128, 1}
	rows := metrics_shader_summary(shaders, 2)
	defer delete(rows)
	if testing.expect_value(t, len(rows), 2) {
		testing.expect_value(t, rows[0].name, "projection")
		testing.expect_value(t, rows[0].samples, 4)
		testing.expect_value(t, rows[0].ms_per_token, 4)
		testing.expect_value(t, rows[0].read_bytes_per_token, Maybe(f64)(32_000_000))
		testing.expect_value(t, rows[0].read_gb_per_second, Maybe(f64)(8))
		testing.expect_value(t, rows[1].name, "elementwise")
		testing.expect_value(t, rows[1].read_bytes_per_token, nil)
		testing.expect_value(t, rows[1].read_gb_per_second, nil)
	}
}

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
			compute_gap_ns = 4_000_000,
			max_compute_gap_ns = 3_000_000,
			compute_gap_samples = 2,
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
	testing.expect_value(t, decode.compute_gap_ms_per_token, Maybe(f64)(4))
	testing.expect_value(t, decode.max_compute_gap_ms, Maybe(f64)(3))
	testing.expect_value(t, prefill.compute_gap_ms_per_token, nil)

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
