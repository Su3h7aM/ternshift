package vk

import "core:fmt"
import "core:math/bits"
import "core:slice"
import "core:time"
import "vendor:vulkan"

SLOW_SUBMISSION_NS :: u64(8_000_000)
SLOW_FENCE_WAIT_NS :: u64(100_000_000)
SUBMISSION_HISTOGRAM_LIMITS_MS :: [8]u64{1, 4, 8, 16, 33, 50, 100, 250}

Submission_Phase :: enum {
	Dense,
	Experts,
	SDMA,
	Split,
	MTP,
	Promotion,
	Route,
	Prefill_Dense,
	Prefill_Experts,
}

@(private)
submission_phase_labels := [Submission_Phase]string{
	.Dense = "dense",
	.Experts = "experts",
	.SDMA = "SDMA",
	.Split = "split",
	.MTP = "MTP",
	.Promotion = "promotion",
	.Route = "route",
	.Prefill_Dense = "prefill-dense",
	.Prefill_Experts = "prefill-experts",
}

submission_phase_label :: proc(phase: Submission_Phase) -> string {
	return submission_phase_labels[phase]
}

Submission_Histogram :: struct {
	bins: [len(SUBMISSION_HISTOGRAM_LIMITS_MS)+1]u64,
	samples, host_samples, max_ns, over_ceiling: u64,
}

Prefill_Chunk_Metrics :: struct {
	rows: int,
	submits: u64,
	// Longest GPU submission in the chunk, and whether the timing feedback
	// shrank the row budget after it (zero/false when the caller does not
	// report them).
	max_submission_ns: u64,
	shrank: bool,
}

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
	compute_gap_ns: u64,
	max_compute_gap_ns: u64,
	compute_gap_samples: u64,
	compute_timeline_missing: u64,
	gpu_idle_for_cpu_ns: u64,
	gpu_idle_cpu_samples: u64,
	gpu_idle_cpu_missing: u64,
	expert_stream_bytes: u64,
}

Metrics :: struct {
	step: Step_Metrics,
	submissions: ^Latency_Histogram,
	dispatches: ^Latency_Histogram,
	profile_shaders: bool,
	shaders: map[string]Shader_Timing,
	slots: [dynamic]Submission_Timing,
	scratch: [dynamic]u64,
	compute_ranges: [dynamic]Tick_Range,
	compute_origin: u64,
	compute_phase: ^Latency_Histogram,
	previous_compute_end: Maybe(u64),
	submission_phases: [Submission_Phase]Submission_Histogram,
	prefill_chunks: [dynamic]Prefill_Chunk_Metrics,
}

Shader_Timing :: struct {
	samples: u64,
	duration_ns: u64,
	read_bytes: u64,
	read_samples: u64,
}

@(private)
Dispatch_Operands :: struct {
	name: string,
	read_bytes: u64,
}

@(private)
Tick_Range :: struct {
	start, end: i64,
}

@(private)
Submission_Timing :: struct {
	buffer: vulkan.CommandBuffer,
	queries: Timestamp_Queries,
	queries_dirty: u32,
	dispatches: u32,
	unprofiled_dispatches: u64,
	transfer: bool,
	phase: Submission_Phase,
	submitted_at: time.Tick,
	cpu_ended: bool,
	cpu_end_valid: bool,
	cpu_end_ticks: u64,
	cpu_deviation_ns: u64,
	cpu_ns: u64,
	operands: [dynamic]Dispatch_Operands,
}

@(private)
METRICS_QUERY_COUNT :: 16_384
@(private)
METRICS_QUERY_RESET_BATCH :: 128

metrics_destroy :: proc(ctx: ^Compute_Context, metrics: ^Metrics) {
	ctx.metrics = nil
	for &slot in metrics.slots {
		destroy_timestamp_queries(ctx, &slot.queries)
		delete(slot.operands)
	}
	delete(metrics.shaders)
	delete(metrics.slots)
	delete(metrics.scratch)
	delete(metrics.compute_ranges)
	delete(metrics.prefill_chunks)
	metrics^ = {}
}

metrics_prefill_chunk_start :: proc(ctx: ^Compute_Context) -> u64 {
	return ctx.metrics != nil ? ctx.metrics.step.submits : 0
}

metrics_prefill_chunk_end :: proc(ctx: ^Compute_Context, start: u64, rows: int, max_submission_ns: u64 = 0, shrank := false) {
	if ctx.metrics != nil && ctx.metrics.submissions != nil {
		append(&ctx.metrics.prefill_chunks, Prefill_Chunk_Metrics{rows, ctx.metrics.step.submits-start, max_submission_ns, shrank})
	}
}

@(private)
metrics_submission_record :: proc(ctx: ^Compute_Context, phase: Submission_Phase, ns: u64, host: bool) {
	histogram := &ctx.metrics.submission_phases[phase]
	bin := len(SUBMISSION_HISTOGRAM_LIMITS_MS)
	for bound, index in SUBMISSION_HISTOGRAM_LIMITS_MS {
		if ns <= bound * 1_000_000 {
			bin = index
			break
		}
	}
	histogram.bins[bin] += 1
	histogram.samples += 1
	histogram.host_samples += u64(host)
	histogram.max_ns = max(histogram.max_ns, ns)
	histogram.over_ceiling += u64(ns > submit_policy(submission_owner(ctx).low_priority).ceiling_ns)
}

metrics_stop_step :: proc(ctx: ^Compute_Context) -> Step_Metrics {
	metrics := ctx.metrics
	if metrics.compute_phase != metrics.submissions {
		metrics.previous_compute_end = nil
		metrics.compute_phase = metrics.submissions
	}
	slice.sort_by(metrics.compute_ranges[:], proc(left, right: Tick_Range) -> bool {
		return left.start < right.start
	})
	range_end := min(i64)
	busy_ticks: u64
	gap_ticks, max_gap_ticks, gap_samples: u64
	if len(metrics.compute_ranges) > 0 {
		if previous_end, ok := metrics.previous_compute_end.(u64); ok {
			first_start := metrics.compute_origin + u64(metrics.compute_ranges[0].start)
			gap_ticks = u64(max(0, tick_delta(previous_end, first_start, ctx.compute_timestamp_bits)))
			max_gap_ticks = gap_ticks
			gap_samples = 1
		}
	}
	for range, index in metrics.compute_ranges {
		if index > 0 {
			gap := u64(max(0, range.start - range_end))
			gap_ticks += gap
			max_gap_ticks = max(max_gap_ticks, gap)
			gap_samples += 1
		}
		if range.end > range_end {
			busy_ticks += u64(range.end - max(range_end, range.start))
			range_end = range.end
		}
	}
	metrics.step.gpu_busy_ns += ticks_to_ns(ctx, busy_ticks)
	if metrics.step.compute_timeline_missing > 0 {
		metrics.previous_compute_end = nil
	} else if len(metrics.compute_ranges) > 0 {
		metrics.previous_compute_end = metrics.compute_origin + u64(range_end)
		metrics.step.compute_gap_ns = ticks_to_ns(ctx, gap_ticks)
		metrics.step.max_compute_gap_ns = ticks_to_ns(ctx, max_gap_ticks)
		metrics.step.compute_gap_samples = gap_samples
	}
	step := metrics.step
	metrics.step = {}
	metrics.submissions = nil
	metrics.dispatches = nil
	metrics.profile_shaders = false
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

@(private)
metrics_timestamp_bits :: proc(ctx: ^Compute_Context, slot: ^Submission_Timing) -> u32 {
	return slot.transfer ? 0 : ctx.compute_timestamp_bits
}

metrics_cmd_begin :: proc(
	ctx: ^Compute_Context,
	buffer: vulkan.CommandBuffer,
	transfer := false,
	phase: Submission_Phase = .Dense,
) {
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
	queries_dirty := slot.queries_dirty
	operands := slot.operands
	clear(&operands)
	slot^ = {buffer = buffer, queries = queries, queries_dirty = queries_dirty, transfer = transfer, phase = phase, operands = operands}
	if metrics_timestamp_bits(ctx, slot) == 0 {
		return
	}
	if slot.queries.pool == 0 {
		last_result := ctx.last_result
		slot.queries, _ = create_timestamp_queries(ctx, METRICS_QUERY_COUNT)
		ctx.last_result = last_result
		if slot.queries.pool == 0 {
			return
		}
		slot.queries_dirty = 0
	}
	if host_query_reset_enabled(ctx) {
		if slot.queries_dirty > 0 {
			vulkan.ResetQueryPool(ctx.device, slot.queries.pool, 0, min(slot.queries_dirty, slot.queries.count))
			slot.queries_dirty = 0
		}
	} else {
		vulkan.CmdResetQueryPool(buffer, slot.queries.pool, 0, METRICS_QUERY_RESET_BATCH)
	}
	metrics_timestamp(buffer, slot, 0, {.TOP_OF_PIPE})
	slot.queries_dirty = max(slot.queries_dirty, 2)
}

// metrics_dispatch_slot returns the timing slot a dispatch records its
// timestamps into, or nil when it must not be timed. Inside a conditional
// block, and for indirect dispatches the caller marked, it counts the dispatch
// as untimed instead: timestamps, query resets and the serializing barrier
// there hang RADV on GFX8.
@(private)
metrics_dispatch_slot :: proc(command: ^Command, indirect: bool) -> ^Submission_Timing {
	if command.ctx == nil || command.ctx.metrics == nil {
		return nil
	}
	slot := metrics_slot(command.ctx.metrics, command.buffer)
	if slot != nil && (command.conditional_depth > 0 || indirect && command.skip_indirect_timestamps) {
		slot.unprofiled_dispatches += 1
		return nil
	}
	return slot
}

@(private)
metrics_dispatch_start :: proc(command: ^Command, slot: ^Submission_Timing, read_bytes: u64) {
	index := 2 + slot.dispatches*2
	if index + 1 >= slot.queries.count || command.conditional_depth > 0 || metrics_timestamp_bits(command.ctx, slot) == 0 {
		return
	}
	if command.ctx.metrics.profile_shaders {
		append(&slot.operands, Dispatch_Operands{command.profile_name, read_bytes})
	}
	if !host_query_reset_enabled(command.ctx) && index % METRICS_QUERY_RESET_BATCH == 0 {
		vulkan.CmdResetQueryPool(command.buffer, slot.queries.pool, index, METRICS_QUERY_RESET_BATCH)
	}
	metrics_timestamp(command.buffer, slot, index, {.COMPUTE_SHADER})
	slot.queries_dirty = max(slot.queries_dirty, index + 1)
	vulkan.CmdPipelineBarrier(command.buffer, {.ALL_COMMANDS}, {.COMPUTE_SHADER}, {}, 0, nil, 0, nil, 0, nil)
}

@(private)
metrics_dispatch_end :: proc(command: ^Command, slot: ^Submission_Timing) {
	if command.conditional_depth > 0 {
		return
	}
	index := 3 + slot.dispatches*2
	if index >= slot.queries.count || metrics_timestamp_bits(command.ctx, slot) == 0 {
		return
	}
	metrics_timestamp(command.buffer, slot, index, {.COMPUTE_SHADER})
	slot.queries_dirty = max(slot.queries_dirty, index + 1)
	slot.dispatches += 1
}

metrics_cmd_end :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
	if ctx.metrics != nil {
		if slot := metrics_slot(ctx.metrics, buffer); slot != nil && slot.queries.pool != 0 &&
		   metrics_timestamp_bits(ctx, slot) > 0 {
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

metrics_cpu_experts_end :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer, cpu_ns: u64, end: time.Tick = {}) {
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
		if slot.cpu_end_valid && end != {} && ctx.timestamp_period_ns > 0 {
			elapsed := max(time.tick_since(end), 0)
			slot.cpu_end_ticks -= u64(f64(elapsed) / f64(ctx.timestamp_period_ns))
		}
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
	defer {
		if host_query_reset_enabled(ctx) && !submission_wait_failed(ctx) &&
		   slot.queries.pool != 0 && metrics_timestamp_bits(ctx, slot) > 0 && slot.queries_dirty > 0 {
			vulkan.ResetQueryPool(ctx.device, slot.queries.pool, 0, min(slot.queries_dirty, slot.queries.count))
			slot.queries_dirty = 0
		}
		slot.buffer = nil
	}
	if metrics.submissions == nil {
		return
	}
	metrics.step.recorded_submissions += 1
	compute_timed := false
	gpu_timed := false
	defer if !gpu_timed && slot.submitted_at != {} {
		metrics_submission_record(ctx, slot.phase, u64(time.tick_since(slot.submitted_at)), true)
	}
	defer if !slot.transfer && !compute_timed {
		metrics.step.compute_timeline_missing += 1
	}
	defer if slot.cpu_ended && !slot.cpu_end_valid {
		metrics.step.gpu_idle_cpu_missing += 1
	}
	metrics.step.untimed_dispatches += u64(slot.dispatches) + slot.unprofiled_dispatches
	valid_bits := metrics_timestamp_bits(ctx, slot)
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
	gpu_timed = true
	submission_owner(ctx).last_submission_ns = ns
	metrics_submission_record(ctx, slot.phase, ns, false)
	latency_record(metrics.submissions, ns)
	metrics.step.timed_submissions += 1
	metrics.step.max_submission_ns = max(metrics.step.max_submission_ns, ns)
	metrics.step.slow_submissions += u64(ns > SLOW_SUBMISSION_NS)
	if ctx.calibrated_timestamp == nil {
		metrics.step.gpu_busy_ns += ns
	} else {
		if len(metrics.compute_ranges) == 0 {
			metrics.compute_origin = values[0]
		}
		start := tick_delta(metrics.compute_origin, values[0], valid_bits)
		append(&metrics.compute_ranges, Tick_Range{start, start + duration})
		compute_timed = true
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
		dispatch := (index - 2)/2
		if dispatch < len(slot.operands) {
			operands := slot.operands[dispatch]
			if operands.name != "" {
				timing := metrics.shaders[operands.name]
				timing.samples += 1
				timing.duration_ns += dispatch_ns
				timing.read_bytes += operands.read_bytes
				timing.read_samples += u64(operands.read_bytes != 0)
				metrics.shaders[operands.name] = timing
			}
		}
	}
	if slot.cpu_end_valid {
		gap := tick_delta(values[1], slot.cpu_end_ticks, valid_bits)
		gap_ns := ticks_to_ns(ctx, u64(max(gap, 0)))
		metrics.step.gpu_idle_for_cpu_ns += min(slot.cpu_ns, gap_ns - min(gap_ns, slot.cpu_deviation_ns))
		metrics.step.gpu_idle_cpu_samples += 1
	}
}

queue_submit :: proc(ctx: ^Compute_Context, queue: vulkan.Queue, info: ^vulkan.SubmitInfo, fence: vulkan.Fence) -> vulkan.Result {
	return queue_submit_batch(ctx, queue, slice.from_ptr(info, 1), fence)
}

@(private)
queue_submit_batch :: proc(
	ctx: ^Compute_Context,
	queue: vulkan.Queue,
	infos: []vulkan.SubmitInfo,
	fence: vulkan.Fence,
) -> vulkan.Result {
	acquire := &ctx.transfer_acquire
	if queue == ctx.queue && acquire.semaphore != 0 {
		stage: vulkan.PipelineStageFlags = {.COMPUTE_SHADER, .TRANSFER, .DRAW_INDIRECT}
		timeline := vulkan.TimelineSemaphoreSubmitInfo {
			sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO,
			waitSemaphoreValueCount = 1,
			pWaitSemaphoreValues = &acquire.value,
		}
		result: vulkan.Result
		if len(infos) > 0 && infos[0].waitSemaphoreCount == 0 && infos[0].signalSemaphoreCount == 0 && infos[0].pNext == nil {
			stack_submissions: [2]vulkan.SubmitInfo
			submissions := stack_submissions[:len(infos)] if len(infos) <= 2 else make([]vulkan.SubmitInfo, len(infos))
			defer if len(infos) > 2 {
				delete(submissions)
			}
			copy(submissions, infos)
			submissions[0].pNext = &timeline
			submissions[0].waitSemaphoreCount = 1
			submissions[0].pWaitSemaphores = &acquire.semaphore
			submissions[0].pWaitDstStageMask = &stage
			result = queue_submit_raw(ctx, queue, submissions, fence)
		} else {
			stack_submissions: [3]vulkan.SubmitInfo
			submissions := stack_submissions[:1+len(infos)] if len(infos) <= 2 else make([]vulkan.SubmitInfo, 1+len(infos))
			defer if len(infos) > 2 {
				delete(submissions)
			}
			submissions[0] = {
				sType = .SUBMIT_INFO,
				pNext = &timeline,
				waitSemaphoreCount = 1,
				pWaitSemaphores = &acquire.semaphore,
				pWaitDstStageMask = &stage,
			}
			copy(submissions[1:], infos)
			result = queue_submit_raw(ctx, queue, submissions, fence)
		}
		if result == .SUCCESS {
			acquire^ = {}
		}
		return result
	}
	return queue_submit_raw(ctx, queue, infos, fence)
}

@(private)
queue_submit_raw :: proc(
	ctx: ^Compute_Context,
	queue: vulkan.Queue,
	infos: []vulkan.SubmitInfo,
	fence: vulkan.Fence,
) -> vulkan.Result {
	status := submission_status(ctx)
	if status == .Device_Lost {
		return .ERROR_DEVICE_LOST
	}
	if status == .Submit_Timed_Out {
		return .TIMEOUT
	}
	if status != .None {
		return .ERROR_UNKNOWN
	}
	metrics_active := ctx.metrics != nil && ctx.metrics.submissions != nil
	guard_active := ctx.submit_guard.enabled && !ctx.submit_guard.in_chain && fence != 0
	started := (metrics_active || guard_active) ? time.tick_now() : time.Tick{}
	submission_log_prepare(ctx, infos)
	result := vulkan.QueueSubmit(queue, u32(len(infos)), raw_data(infos), fence)
	if result == .ERROR_DEVICE_LOST {
		submission_owner(ctx).device_lost = true
	}
	if result == .SUCCESS {
		submission_log_submitted(ctx, infos)
	}
	if guard_active && result == .SUCCESS {
		ctx.submit_guard.submit_start = started
	}
	if metrics_active {
		ctx.metrics.step.submits += 1
		if result == .SUCCESS {
			for &info in infos {
				for buffer in info.pCommandBuffers[:info.commandBufferCount] {
					if slot := metrics_slot(ctx.metrics, buffer); slot != nil {
						slot.submitted_at = started
					}
				}
			}
		}
	}
	return result
}

@(private)
wait_fences :: proc(ctx: ^Compute_Context, count: u32, fences: [^]vulkan.Fence, timeout_ns: u64) -> vulkan.Result {
	guard_active := ctx.submit_guard.enabled && !ctx.submit_guard.in_chain && ctx.submit_guard.submit_start != {}
	metrics_active := ctx.metrics != nil && ctx.metrics.submissions != nil
	if !metrics_active && !guard_active {
		return vulkan.WaitForFences(ctx.device, count, fences, true, timeout_ns)
	}
	start := time.tick_now()
	result := vulkan.WaitForFences(ctx.device, count, fences, true, timeout_ns)
	if guard_active {
		total_ns := u64(time.duration_nanoseconds(time.tick_since(ctx.submit_guard.submit_start)))
		ctx.submit_guard.submit_start = {}
		submit_guard_note(ctx, total_ns, "submit")
	}
	if !metrics_active {
		return result
	}
	ns := u64(time.tick_since(start))
	step := &ctx.metrics.step
	step.fence_wait_ns += ns
	step.fence_waits += 1
	step.max_fence_wait_ns = max(step.max_fence_wait_ns, ns)
	if ns > SLOW_FENCE_WAIT_NS {
		step.slow_fence_waits += 1
		fmt.eprintfln("vk metrics WARNING   fence wait %.3f ms exceeded %.0f ms   %v", f64(ns)/1e6, f64(SLOW_FENCE_WAIT_NS)/1e6, result)
	}
	return result
}
