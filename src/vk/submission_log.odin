package vk

import "vendor:vulkan"

// Query of the last timestamp on a transfer queue. RADV on GFX8 gives zero for
// it when the two results are less than 32 bytes apart. On the compute queue the
// two queries are adjacent, thus one call reads them.
@(private)
SUBMISSION_LAST_QUERY :: 4

// Submission_Slot holds the timestamps of one command buffer. A cached buffer
// keeps its slot, thus each new submission of the buffer gives a new sample.
@(private)
Submission_Slot :: struct {
	sample:     Submission_Sample,
	valid_bits: u32,
	label:      string,
	phase:      Submission_Phase,
	layer:      Maybe(int),
	// Submitted, and the result is not read.
	pending:    bool,
	// Submitted after the last query reset.
	dirty:      bool,
	// First command buffer of the same `SubmitInfo`, and the number of that batch.
	lead:       vulkan.CommandBuffer,
	batch:      u64,
}

// Submission_Batch keeps the start of a batch until all its members are settled.
// The caller can release or submit the first buffer again before that.
@(private)
Submission_Batch :: struct {
	start:   u64,
	started: bool,
	// Members with timestamps that are not settled.
	members: int,
}

// Submission_Log is in the context that owns the queue. When `timed` is set,
// every command buffer records two timestamps, and the log keeps the longest GPU
// duration. Set it before the first recording. It is off in normal use: the
// timestamps made Qwen4 decode, with about 80 submissions for each token, 14%
// slower on an RX 580.
Submission_Log :: struct {
	timed:       bool,
	// Label of the last recording that began.
	label:       string,
	slots:       map[vulkan.CommandBuffer]Submission_Slot,
	spare:       [dynamic]Timestamp_Queries,
	batches:     u64,
	open:        map[u64]Submission_Batch,
	submissions: u64,
	samples:     u64,
	longest:     Submission_Peak,
}

Submission_Peak :: struct {
	ns:    u64,
	label: string,
	phase: Submission_Phase,
	layer: Maybe(int),
}

Submission_Report :: struct {
	longest:   Submission_Peak,
	samples:   u64,
	// Submitted command buffers that gave no GPU duration.
	unsampled: u64,
}

// submission_sample_begin writes the first timestamp of a command buffer. Call
// it immediately after `BeginCommandBuffer`. `label` must be a static string.
submission_sample_begin :: proc(
	ctx: ^Compute_Context,
	buffer: vulkan.CommandBuffer,
	phase: Submission_Phase = .Dense,
	layer: Maybe(int) = nil,
	label := "",
	transfer := false,
) {
	log := &submission_owner(ctx).submission_log
	log.label = label
	if !log.timed || submission_status(ctx) != .None {
		return
	}
	valid_bits := transfer ? ctx.transfer_timestamp_bits : ctx.compute_timestamp_bits
	// A transfer-only queue cannot record `CmdResetQueryPool`.
	if valid_bits == 0 || (transfer ? !host_query_reset_enabled(ctx) : !ctx.caps.timestamp_supported) {
		submission_sample_release(ctx, buffer)
		return
	}
	slot, found := &log.slots[buffer]
	if found {
		submission_slot_settle(ctx, log, slot)
		submission_slot_clean(ctx, slot)
		if submission_status(ctx) != .None {
			return
		}
	} else {
		queries, spare := pop_safe(&log.spare)
		if !spare {
			last_result := ctx.last_result
			queries, _ = create_timestamp_queries(ctx, SUBMISSION_LAST_QUERY + 1, transfer)
			ctx.last_result = last_result
			if !queries.valid {
				return
			}
		}
		log.slots[buffer] = {sample = {queries = queries}}
		slot = &log.slots[buffer]
	}
	slot.valid_bits = valid_bits
	slot.label = label != "" ? label : submission_phase_label(phase)
	slot.phase = phase
	slot.layer = layer
	slot.sample.last_query = transfer ? SUBMISSION_LAST_QUERY : 1
	slot.sample.queries.host_reset = host_query_reset_enabled(ctx)
	command := Command{ctx = ctx, buffer = buffer}
	cmd_begin_submission_sample(&command, &slot.sample)
}

// submission_sample_end writes the last timestamp. Call it immediately before
// `EndCommandBuffer`, with no open conditional block.
submission_sample_end :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
	if slot, found := &submission_owner(ctx).submission_log.slots[buffer]; found && submission_status(ctx) == .None {
		command := Command{ctx = ctx, buffer = buffer}
		cmd_end_submission_sample(&command, &slot.sample)
	}
}

// submission_sample_retire reads the duration of a completed submission. It is
// optional: the next submission or recording of the buffer also reads it.
submission_sample_retire :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
	log := &submission_owner(ctx).submission_log
	if slot, found := &log.slots[buffer]; found {
		submission_slot_settle(ctx, log, slot)
	}
}

// submission_sample_release gives back the queries of a command buffer that the
// caller frees. Do not call it for a cached buffer: its recording uses them.
submission_sample_release :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
	gpu_trace_release(ctx, buffer)
	log := &submission_owner(ctx).submission_log
	slot, found := &log.slots[buffer]
	if !found || submission_wait_failed(ctx) {
		return
	}
	submission_slot_settle(ctx, log, slot)
	submission_slot_clean(ctx, slot)
	append(&log.spare, slot.sample.queries)
	delete_key(&log.slots, buffer)
}

// submission_report returns the longest submission since the context was made.
// Without `timed`, all submissions are unsampled.
// Wait for the queues first: a submission that still runs counts as unsampled.
submission_report :: proc(ctx: ^Compute_Context) -> Submission_Report {
	log := &submission_owner(ctx).submission_log
	for _, &slot in log.slots {
		submission_slot_settle(ctx, log, &slot, reset = false)
	}
	return {log.longest, log.samples, log.submissions - log.samples}
}

@(private)
submission_log_destroy :: proc(ctx: ^Compute_Context) {
	// A borrowed context is a copy that points to its owner.
	if ctx.submission_owner != nil {
		return
	}
	log := &ctx.submission_log
	if ctx.device != nil {
		for _, &slot in log.slots {
			destroy_timestamp_queries(ctx, &slot.sample.queries)
		}
		for &queries in log.spare {
			destroy_timestamp_queries(ctx, &queries)
		}
	}
	delete(log.slots)
	delete(log.spare)
	delete(log.open)
	log^ = {}
}

// Reads the results of the last submissions of these buffers and resets their
// queries. A buffer that is submitted again has completed, thus this is safe.
@(private)
submission_log_prepare :: proc(ctx: ^Compute_Context, infos: []vulkan.SubmitInfo) {
	log := &submission_owner(ctx).submission_log
	for info in infos {
		for buffer in info.pCommandBuffers[:info.commandBufferCount] {
			if slot, found := &log.slots[buffer]; found {
				submission_slot_settle(ctx, log, slot)
				submission_slot_clean(ctx, slot)
			}
		}
	}
}

@(private)
submission_log_submitted :: proc(ctx: ^Compute_Context, infos: []vulkan.SubmitInfo) {
	log := &submission_owner(ctx).submission_log
	for info in infos {
		log.batches += 1
		batch: Submission_Batch
		for buffer in info.pCommandBuffers[:info.commandBufferCount] {
			log.submissions += 1
			if slot, found := &log.slots[buffer]; found {
				slot.pending = true
				slot.dirty = true
				slot.sample.queries.host_reset = false
				slot.lead = info.pCommandBuffers[0]
				slot.batch = log.batches
				batch.members += 1
			}
		}
		if batch.members > 1 {
			log.open[log.batches] = batch
		}
	}
}

@(private)
submission_slot_clean :: proc(ctx: ^Compute_Context, slot: ^Submission_Slot) {
	if slot.dirty && host_query_reset_enabled(ctx) && submission_status(ctx) == .None {
		vulkan.ResetQueryPool(ctx.device, slot.sample.queries.pool, 0, slot.sample.queries.count)
		slot.dirty = false
	}
}

// The driver can run the buffers of one `SubmitInfo` as one job. Thus the
// duration of a buffer starts at the first buffer of its batch.
@(private)
submission_slot_settle :: proc(ctx: ^Compute_Context, log: ^Submission_Log, slot: ^Submission_Slot, reset := true) {
	if !slot.pending || submission_status(ctx) != .None {
		return
	}
	ticks, ok := collect_submission_sample(ctx, &slot.sample, slot.valid_bits, reset)
	slot.pending = !ok && !reset
	slot.dirty = !slot.sample.queries.host_reset
	if slot.pending {
		return
	}
	batch, batched := &log.open[slot.batch]
	defer if batched {
		batch.members -= 1
		if batch.members == 0 {
			delete_key(&log.open, slot.batch)
		}
	}
	// Two zeros are timestamps that the driver did not write.
	if !ok || ticks == {} || tick_delta(ticks[0], ticks[1], slot.valid_bits) < 0 {
		return
	}
	start := ticks[0]
	if batched {
		lead, found := &log.slots[slot.lead]
		if found && lead == slot {
			batch.start, batch.started = start, true
		} else {
			// This slot is still a member, thus `batch` stays valid.
			if found && lead.batch == slot.batch {
				submission_slot_settle(ctx, log, lead, reset)
			}
			if batch.started && tick_delta(batch.start, start, slot.valid_bits) > 0 {
				start = batch.start
			}
		}
	}
	ns := ticks_to_ns(ctx, u64(tick_delta(start, ticks[1], slot.valid_bits)))
	submission_owner(ctx).last_submission_ns = ns
	log.samples += 1
	if log.samples == 1 || ns > log.longest.ns {
		log.longest = {ns, slot.label, slot.phase, slot.layer}
	}
}
