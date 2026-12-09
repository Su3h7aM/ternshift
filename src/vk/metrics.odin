package vk

import "core:fmt"
import "core:math/bits"
import "core:slice"
import "core:time"
import "vendor:vulkan"

SLOW_SUBMISSION_NS :: u64(8_000_000)
SLOW_FENCE_WAIT_NS :: u64(2_000_000_000)

Latency_Histogram :: struct {
	bins: [64][16]u64,
	count: u64,
	max_ns: u64,
}

@(private)
latency_record :: proc(histogram: ^Latency_Histogram, ns: u64) {
	octave := 0
	bin := int(ns & 15)
	if ns >= 16 {
		shift := 59 - int(bits.count_leading_zeros(ns))
		octave = shift + 1
		bin = int((ns >> uint(shift)) - 16)
	}
	histogram.bins[octave][bin] += 1
	histogram.count += 1
	histogram.max_ns = max(histogram.max_ns, ns)
}

latency_merge :: proc(dest, source: ^Latency_Histogram) {
	for &bins, octave in dest.bins {
		for &count, bin in bins {
			count += source.bins[octave][bin]
		}
	}
	dest.count += source.count
	dest.max_ns = max(dest.max_ns, source.max_ns)
}

latency_p99_ns :: proc(histogram: ^Latency_Histogram) -> u64 {
	rank := histogram.count - histogram.count/100
	if rank == 0 {
		return 0
	}
	for bins, exponent in histogram.bins {
		for count, bin in bins {
			if count >= rank {
				if exponent == 0 {
					return u64(bin)
				}
				upper := (u64(17+bin) << uint(exponent-1)) - 1
				return min(upper, histogram.max_ns)
			}
			rank -= count
		}
	}
	return histogram.max_ns
}

Step_Metrics :: struct {
	submits: u64,
	fence_waits: u64,
	fence_wait_ns: u64,
	max_fence_wait_ns: u64,
	slow_fence_waits: u64,
	gpu_busy_ns: u64,
	recorded_submissions: u64,
	timed_submissions: u64,
	timed_dispatches: u64,
	untimed_dispatches: u64,
	max_submission_ns: u64,
	max_dispatch_ns: u64,
	slow_submissions: u64,
	gpu_idle_for_cpu_ns: u64,
	gpu_idle_cpu_samples: u64,
	gpu_idle_cpu_missing: u64,
}

Metrics :: struct {
	step: Step_Metrics,
	submissions: ^Latency_Histogram,
	dispatches: ^Latency_Histogram,
	slots: [dynamic]Submission_Timing,
	scratch: [dynamic]u64,
	compute_ranges: [dynamic]Tick_Range,
	compute_origin: u64,
}

@(private)
Tick_Range :: struct {
	start, end: i64,
}

@(private)
Submission_Timing :: struct {
	buffer: vulkan.CommandBuffer,
	queries: Timestamp_Queries,
	dispatches: u32,
	transfer: bool,
	cpu_ended: bool,
	cpu_end_valid: bool,
	cpu_end_ticks: u64,
	cpu_deviation_ns: u64,
	cpu_ns: u64,
}

@(private)
METRICS_QUERY_COUNT :: 16_384
@(private)
METRICS_QUERY_RESET_BATCH :: 128

metrics_destroy :: proc(ctx: ^Compute_Context, metrics: ^Metrics) {
	ctx.metrics = nil
	for &slot in metrics.slots {
		destroy_timestamp_queries(ctx, &slot.queries)
	}
	delete(metrics.slots)
	delete(metrics.scratch)
	delete(metrics.compute_ranges)
	metrics^ = {}
}

metrics_stop_step :: proc(ctx: ^Compute_Context) -> Step_Metrics {
	metrics := ctx.metrics
	slice.sort_by(metrics.compute_ranges[:], proc(left, right: Tick_Range) -> bool {
		return left.start < right.start
	})
	range_end := min(i64)
	busy_ticks: u64
	for range in metrics.compute_ranges {
		if range.end > range_end {
			busy_ticks += u64(range.end - max(range_end, range.start))
			range_end = range.end
		}
	}
	metrics.step.gpu_busy_ns += ticks_to_ns(ctx, busy_ticks)
	step := metrics.step
	metrics.step = {}
	metrics.submissions = nil
	metrics.dispatches = nil
	clear(&metrics.compute_ranges)
	return step
}

@(private)
metrics_slot :: proc(metrics: ^Metrics, buffer: vulkan.CommandBuffer) -> ^Submission_Timing {
	for &slot in metrics.slots {
		if slot.buffer == buffer {
			return &slot
		}
	}
	return nil
}

@(private)
metrics_timestamp :: proc(buffer: vulkan.CommandBuffer, slot: ^Submission_Timing, index: u32, stage: vulkan.PipelineStageFlags) {
	vulkan.CmdWriteTimestamp(buffer, stage, slot.queries.pool, index)
}

metrics_cmd_begin :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer, transfer := false) {
	if ctx.metrics == nil || ctx.metrics.submissions == nil {
		return
	}
	metrics := ctx.metrics
	slot := metrics_slot(metrics, buffer)
	if slot == nil {
		slot = metrics_slot(metrics, nil)
	}
	if slot == nil {
		append(&metrics.slots, Submission_Timing{})
		slot = &metrics.slots[len(metrics.slots)-1]
	}
	queries := slot.queries
	if queries.pool == 0 &&
	   (transfer ? ctx.transfer_timestamp_bits : ctx.compute_timestamp_bits) > 0 {
		last_result := ctx.last_result
		queries, _ = create_timestamp_queries(ctx, METRICS_QUERY_COUNT)
		ctx.last_result = last_result
	}
	slot^ = {buffer = buffer, queries = queries, transfer = transfer}
	if queries.pool == 0 || (transfer ? ctx.transfer_timestamp_bits : ctx.compute_timestamp_bits) == 0 {
		return
	}
	vulkan.CmdResetQueryPool(buffer, queries.pool, 0, transfer ? 2 : METRICS_QUERY_RESET_BATCH)
	metrics_timestamp(buffer, slot, 0, {.TOP_OF_PIPE})
}

@(private)
metrics_dispatch_start :: proc(command: ^Command, slot: ^Submission_Timing) {
	index := 2 + slot.dispatches*2
	if index >= slot.queries.count {
		return
	}
	if index % METRICS_QUERY_RESET_BATCH == 0 {
		vulkan.CmdResetQueryPool(command.buffer, slot.queries.pool, index, METRICS_QUERY_RESET_BATCH)
	}
	metrics_timestamp(command.buffer, slot, index, {.COMPUTE_SHADER})
	vulkan.CmdPipelineBarrier(command.buffer, {.ALL_COMMANDS}, {.COMPUTE_SHADER}, {}, 0, nil, 0, nil, 0, nil)
}

@(private)
metrics_dispatch_end :: proc(command: ^Command, slot: ^Submission_Timing) {
	index := 3 + slot.dispatches*2
	if index < slot.queries.count {
		metrics_timestamp(command.buffer, slot, index, {.COMPUTE_SHADER})
	}
	slot.dispatches += 1
}

metrics_cmd_end :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
	if ctx.metrics != nil {
		if slot := metrics_slot(ctx.metrics, buffer); slot != nil && slot.queries.pool != 0 &&
		   (slot.transfer ? ctx.transfer_timestamp_bits : ctx.compute_timestamp_bits) > 0 {
			metrics_timestamp(buffer, slot, 1, {.BOTTOM_OF_PIPE})
		}
	}
}

metrics_cmd_discard :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
	if ctx.metrics != nil {
		if slot := metrics_slot(ctx.metrics, buffer); slot != nil {
			slot.buffer = nil
		}
	}
}

metrics_cpu_experts_end :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer, cpu_ns: u64) {
	if ctx.metrics == nil || ctx.metrics.submissions == nil || cpu_ns == 0 {
		return
	}
	if buffer == nil {
		ctx.metrics.step.gpu_idle_for_cpu_ns += cpu_ns
		ctx.metrics.step.gpu_idle_cpu_samples += 1
		return
	}
	slot := metrics_slot(ctx.metrics, buffer)
	if slot == nil {
		ctx.metrics.step.gpu_idle_cpu_missing += 1
		return
	}
	slot.cpu_ended = true
	slot.cpu_ns = cpu_ns
	if ctx.calibrated_timestamp != nil {
		info := vulkan.CalibratedTimestampInfoKHR {
			sType = .CALIBRATED_TIMESTAMP_INFO_KHR,
			timeDomain = .DEVICE,
		}
		slot.cpu_end_valid = ctx.calibrated_timestamp(
			ctx.device, 1, &info, &slot.cpu_end_ticks, &slot.cpu_deviation_ns,
		) == .SUCCESS
	}
}

@(private)
tick_delta :: proc(start, end: u64, valid_bits: u32) -> i64 {
	shift := 64 - valid_bits
	return i64((end - start) << shift) >> shift
}

@(private)
ticks_to_ns :: proc(ctx: ^Compute_Context, ticks: u64) -> u64 {
	return u64(f64(ticks) * f64(ctx.timestamp_period_ns))
}

metrics_cmd_retire :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
	metrics := ctx.metrics
	if metrics == nil {
		return
	}
	slot := metrics_slot(metrics, buffer)
	if slot == nil {
		return
	}
	defer slot.buffer = nil
	if metrics.submissions == nil {
		return
	}
	metrics.step.recorded_submissions += 1
	defer if slot.cpu_ended && !slot.cpu_end_valid {
		metrics.step.gpu_idle_cpu_missing += 1
	}
	metrics.step.untimed_dispatches += u64(slot.dispatches)
	valid_bits := slot.transfer ? ctx.transfer_timestamp_bits : ctx.compute_timestamp_bits
	if slot.queries.pool == 0 || valid_bits == 0 {
		slot.cpu_end_valid = false
		return
	}
	count := min(slot.queries.count, 2 + slot.dispatches*2)
	resize(&metrics.scratch, int(count))
	values := metrics.scratch[:]
	result := vulkan.GetQueryPoolResults(
		ctx.device, slot.queries.pool, 0, count, len(values)*size_of(u64),
		raw_data(values), size_of(u64), {._64},
	)
	if result != .SUCCESS {
		slot.cpu_end_valid = false
		return
	}
	duration := tick_delta(values[0], values[1], valid_bits)
	if duration < 0 {
		slot.cpu_end_valid = false
		return
	}
	ns := ticks_to_ns(ctx, u64(duration))
	latency_record(metrics.submissions, ns)
	metrics.step.timed_submissions += 1
	metrics.step.max_submission_ns = max(metrics.step.max_submission_ns, ns)
	metrics.step.slow_submissions += u64(ns > SLOW_SUBMISSION_NS)
	if slot.transfer || ctx.calibrated_timestamp == nil {
		metrics.step.gpu_busy_ns += ns
	} else {
		if len(metrics.compute_ranges) == 0 {
			metrics.compute_origin = values[0]
		}
		start := tick_delta(metrics.compute_origin, values[0], valid_bits)
		append(&metrics.compute_ranges, Tick_Range{start, start + duration})
	}
	for index := 2; index < len(values); index += 2 {
		ticks := tick_delta(values[index], values[index+1], valid_bits)
		if ticks < 0 {
			continue
		}
		dispatch_ns := ticks_to_ns(ctx, u64(ticks))
		latency_record(metrics.dispatches, dispatch_ns)
		metrics.step.max_dispatch_ns = max(metrics.step.max_dispatch_ns, dispatch_ns)
		metrics.step.timed_dispatches += 1
		metrics.step.untimed_dispatches -= 1
	}
	if slot.cpu_end_valid {
		gap := tick_delta(values[1], slot.cpu_end_ticks, valid_bits)
		gap_ns := ticks_to_ns(ctx, u64(max(gap, 0)))
		metrics.step.gpu_idle_for_cpu_ns += min(slot.cpu_ns, gap_ns - min(gap_ns, slot.cpu_deviation_ns))
		metrics.step.gpu_idle_cpu_samples += 1
	}
}

queue_submit :: proc(ctx: ^Compute_Context, queue: vulkan.Queue, info: ^vulkan.SubmitInfo, fence: vulkan.Fence) -> vulkan.Result {
	result := vulkan.QueueSubmit(queue, 1, info, fence)
	if ctx.metrics != nil && ctx.metrics.submissions != nil && result == .SUCCESS {
		ctx.metrics.step.submits += 1
	}
	return result
}

@(private)
wait_fences :: proc(ctx: ^Compute_Context, fence: ^vulkan.Fence, timeout_ns: u64) -> vulkan.Result {
	if ctx.metrics == nil || ctx.metrics.submissions == nil {
		return vulkan.WaitForFences(ctx.device, 1, fence, true, timeout_ns)
	}
	start := time.tick_now()
	result := vulkan.WaitForFences(ctx.device, 1, fence, true, timeout_ns)
	ns := u64(time.tick_since(start))
	step := &ctx.metrics.step
	step.fence_wait_ns += ns
	step.fence_waits += 1
	step.max_fence_wait_ns = max(step.max_fence_wait_ns, ns)
	if ns > SLOW_FENCE_WAIT_NS {
		step.slow_fence_waits += 1
		fmt.eprintfln("vk metrics WARNING   fence wait %.3f s exceeded 2 s   %v", f64(ns)/1e9, result)
	}
	return result
}
