package vk

import "core:testing"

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
