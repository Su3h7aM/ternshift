package vk

import "core:testing"
import "core:time"
import vulkan "vendor:vulkan"

@(test)
test_metrics_transfer_uses_host_time_with_cached_compute_pool :: proc(t: ^testing.T) {
	histogram: Latency_Histogram
	metrics := Metrics{submissions = &histogram}
	defer delete(metrics.slots)
	ctx := Compute_Context{metrics = &metrics, compute_timestamp_bits = 36, transfer_timestamp_bits = 64}
	buffer := vulkan.CommandBuffer(rawptr(&ctx))
	metrics_cmd_begin(&ctx, buffer, true, .SDMA)
	slot := metrics_slot(&metrics, buffer)
	testing.expect_value(t, slot.queries.pool, 0)
	slot.submitted_at = time.tick_now()
	metrics_cmd_end(&ctx, buffer)
	metrics_cmd_retire(&ctx, buffer)

	slot.queries = {pool = 1, valid = true, count = METRICS_QUERY_COUNT}
	metrics_cmd_begin(&ctx, buffer, true, .Promotion)
	slot.submitted_at = time.tick_now()
	metrics_cmd_end(&ctx, buffer)
	metrics_cmd_retire(&ctx, buffer)
	testing.expect_value(t, metrics.submission_phases[.SDMA].host_samples, 1)
	testing.expect_value(t, metrics.submission_phases[.Promotion].host_samples, 1)
	testing.expect_value(t, metrics.step.recorded_submissions, 2)
	testing.expect_value(t, metrics.step.timed_submissions, 0)
	testing.expect_value(t, metrics.step.compute_timeline_missing, 0)
	testing.expect_value(t, histogram.count, 0)
	testing.expect_value(t, slot.queries.pool, 1)
}

@(test)
test_metrics_compute_queue_keeps_timestamps_for_copies :: proc(t: ^testing.T) {
	ctx := Compute_Context{compute_timestamp_bits = 36}
	slot := Submission_Timing{phase = .SDMA}
	testing.expect_value(t, metrics_timestamp_bits(&ctx, &slot), 36)
	slot.transfer = true
	testing.expect_value(t, metrics_timestamp_bits(&ctx, &slot), 0)
}

@(test)
test_metrics_submission_phase_ceiling_and_prefill_chunk_count :: proc(t: ^testing.T) {
	histogram: Latency_Histogram
	metrics := Metrics{submissions = &histogram}
	defer delete(metrics.prefill_chunks)
	ctx := Compute_Context{metrics = &metrics, low_priority = true}
	metrics_submission_record(&ctx, .Experts, 33_000_000, false)
	metrics_submission_record(&ctx, .Experts, 33_000_001, true)
	metrics_submission_record(&ctx, .SDMA, 251_000_000, false)
	borrowed := Compute_Context{metrics = &metrics, submission_owner = &ctx}
	metrics_submission_record(&borrowed, .Route, 33_000_001, false)
	ctx.low_priority = false
	metrics_submission_record(&borrowed, .MTP, 100_000_000, false)
	testing.expect_value(t, metrics.submission_phases[.Experts].bins[4], 1)
	testing.expect_value(t, metrics.submission_phases[.Experts].bins[5], 1)
	testing.expect_value(t, metrics.submission_phases[.Experts].over_ceiling, 1)
	testing.expect_value(t, metrics.submission_phases[.Experts].host_samples, 1)
	testing.expect_value(t, metrics.submission_phases[.Experts].max_ns, 33_000_001)
	testing.expect_value(t, metrics.submission_phases[.SDMA].bins[8], 1)
	testing.expect_value(t, metrics.submission_phases[.Route].over_ceiling, 1)
	testing.expect_value(t, metrics.submission_phases[.MTP].over_ceiling, 0)

	metrics.step.submits = 8
	start := metrics_prefill_chunk_start(&ctx)
	metrics.step.submits = 11
	metrics_prefill_chunk_end(&ctx, start, 4)
	testing.expect_value(t, len(metrics.prefill_chunks), 1)
	testing.expect_value(t, metrics.prefill_chunks[0], Prefill_Chunk_Metrics{rows = 4, submits = 3})
}

@(test)
test_metrics_latency_merges_samples_and_keeps_exact_max :: proc(t: ^testing.T) {
	prefill, decode: Latency_Histogram
	testing.expect_value(t, latency_p99_ns(&prefill), 0)
	for _ in 0 ..< 98 {
		latency_record(&prefill, 1_000_000)
	}
	latency_record(&decode, 3_000_000)
	latency_record(&decode, 11_000_001)

	latency_merge(&prefill, &decode)
	p99 := latency_p99_ns(&prefill)
	testing.expect_value(t, prefill.count, 100)
	testing.expect(t, p99 >= 3_000_000 && p99 < 3_187_500)
	testing.expect_value(t, prefill.max_ns, 11_000_001)
	testing.expect_value(t, decode.count, 2)
}

@(test)
test_metrics_short_and_wrapped_timestamps :: proc(t: ^testing.T) {
	latency: Latency_Histogram
	latency_record(&latency, 0)
	latency_record(&latency, 15)
	latency_record(&latency, 16)
	testing.expect_value(t, latency_p99_ns(&latency), 16)
	testing.expect_value(t, tick_delta((1 << 36) - 10, 7, 36), 17)
	testing.expect_value(t, tick_delta(7, (1 << 36) - 10, 36), -17)
}

@(test)
test_metrics_overlapping_submissions_count_once :: proc(t: ^testing.T) {
	metrics: Metrics
	append(&metrics.compute_ranges, Tick_Range{15, 30}, Tick_Range{-1, 20}, Tick_Range{45, 50})
	defer delete(metrics.compute_ranges)
	ctx := Compute_Context{metrics = &metrics, timestamp_period_ns = 2}
	metrics.step.gpu_busy_ns = 4
	testing.expect_value(t, metrics_stop_step(&ctx).gpu_busy_ns, 76)
	testing.expect_value(t, metrics_stop_step(&ctx).gpu_busy_ns, 0)
}

@(test)
test_metrics_compute_gaps_join_steps_and_handle_wrap :: proc(t: ^testing.T) {
	metrics: Metrics
	defer delete(metrics.compute_ranges)
	ctx := Compute_Context{metrics = &metrics, timestamp_period_ns = 2, compute_timestamp_bits = 36}
	decode, prefill: Latency_Histogram
	wrap :: u64(1 << 36)

	metrics.submissions = &decode
	metrics.compute_origin = wrap - 8
	append(&metrics.compute_ranges, Tick_Range{3, 5}, Tick_Range{0, 6}, Tick_Range{10, 12})
	step := metrics_stop_step(&ctx)
	testing.expect_value(t, step.gpu_busy_ns, 16)
	testing.expect_value(t, step.compute_gap_ns, 8)
	testing.expect_value(t, step.max_compute_gap_ns, 8)
	testing.expect_value(t, step.compute_gap_samples, 2)

	metrics.submissions = &decode
	metrics.compute_origin = 10
	append(&metrics.compute_ranges, Tick_Range{0, 8}, Tick_Range{-2, 2})
	step = metrics_stop_step(&ctx)
	testing.expect_value(t, step.compute_gap_ns, 8)
	testing.expect_value(t, step.max_compute_gap_ns, 8)
	testing.expect_value(t, step.compute_gap_samples, 2)

	metrics.submissions = &prefill
	metrics.compute_origin = 32
	append(&metrics.compute_ranges, Tick_Range{0, 4})
	step = metrics_stop_step(&ctx)
	testing.expect_value(t, step.compute_gap_ns, 0)
	testing.expect_value(t, step.compute_gap_samples, 0)

	metrics.submissions = &prefill
	metrics.step.compute_timeline_missing = 1
	metrics.compute_origin = 45
	append(&metrics.compute_ranges, Tick_Range{0, 4})
	step = metrics_stop_step(&ctx)
	testing.expect_value(t, step.compute_gap_samples, 0)
	testing.expect_value(t, step.compute_timeline_missing, 1)

	metrics.submissions = &prefill
	metrics.compute_origin = 60
	append(&metrics.compute_ranges, Tick_Range{0, 4})
	step = metrics_stop_step(&ctx)
	testing.expect_value(t, step.compute_gap_samples, 0)
}
