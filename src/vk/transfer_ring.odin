package vk

import "core:mem"
import "core:slice"
import "vendor:vulkan"

TRANSFER_RING_SLOTS :: 3

@(private)
Timeline_Point :: struct {
	semaphore: vulkan.Semaphore,
	value: u64,
}

Transfer_Ring :: struct {
	queue: vulkan.Queue,
	pool: vulkan.CommandPool,
	timeline: vulkan.Semaphore,
	staging: Buffer,
	slot_bytes: u64,
	commands: [TRANSFER_RING_SLOTS]vulkan.CommandBuffer,
	tags: [TRANSFER_RING_SLOTS]int,
	layers: [TRANSFER_RING_SLOTS]Maybe(int),
	submitted, retired: u64,
	acquired: bool,
}

transfer_ring_init :: proc(ctx: ^Compute_Context, ring: ^Transfer_Ring, slot_bytes: u64) -> (err: Vk_Error) {
	if ctx.transfer_ring_owner != 0 || ring.timeline != 0 {
		return .Device_Unsupported
	}
	if !ctx.caps.timeline_semaphore {
		return .Device_Unsupported
	}
	if slot_bytes == 0 || slot_bytes%4 != 0 || slot_bytes > u64(max(int))/TRANSFER_RING_SLOTS {
		return .Invalid_Buffer_Size
	}
	ring.queue = ctx.queue
	ring.pool = ctx.command_pool
	if ctx.has_dedicated_transfer && ctx.transfer_queue != nil && ctx.transfer_family != ctx.compute_family {
		ring.queue = ctx.transfer_queue
		ring.pool = ctx.transfer_command_pool
	}
	defer if err != .None {
		transfer_ring_destroy(ctx, ring)
	}
	ring.staging, err = create_buffer(ctx, slot_bytes*TRANSFER_RING_SLOTS, .Staging_GTT, {.TRANSFER_SRC})
	if err != .None {
		if ctx.last_result == .ERROR_DEVICE_LOST {
			err = submission_error(ctx, ctx.last_result)
		}
		return
	}
	ring.timeline = create_timeline_semaphore(ctx) or_return
	info := vulkan.CommandBufferAllocateInfo {
		sType = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool = ring.pool,
		level = .PRIMARY,
		commandBufferCount = TRANSFER_RING_SLOTS,
	}
	result := vulkan.AllocateCommandBuffers(ctx.device, &info, &ring.commands[0])
	ctx.last_result = result
	if result != .SUCCESS {
		ring.commands = {}
		if result == .ERROR_DEVICE_LOST {
			return submission_error(ctx, result)
		}
		return .Command_Buffer_Create_Failed
	}
	ring.slot_bytes = slot_bytes
	ctx.transfer_ring_owner = ring.timeline
	return .None
}

transfer_ring_available :: proc(ring: ^Transfer_Ring) -> int {
	if ring.timeline == 0 {
		return 0
	}
	return TRANSFER_RING_SLOTS-int(ring.submitted-ring.retired)
}

transfer_ring_staging :: proc(ring: ^Transfer_Ring) -> rawptr {
	if transfer_ring_available(ring) == 0 {
		return nil
	}
	return mem.ptr_offset((^u8)(ring.staging.mapped), int(ring.submitted%TRANSFER_RING_SLOTS*ring.slot_bytes))
}

transfer_ring_submit :: proc(
	ctx: ^Compute_Context,
	ring: ^Transfer_Ring,
	dst: ^Buffer,
	offset: u64,
	tag: int,
	layer: Maybe(int) = nil,
	copy_bytes: u64 = 0,
) -> Vk_Error {
	bytes := copy_bytes == 0 ? ring.slot_bytes : copy_bytes
	if transfer_ring_available(ring) == 0 || dst.handle == 0 || offset > dst.size ||
	   bytes > ring.slot_bytes || bytes > dst.size-offset || (offset|bytes)%4 != 0 {
		return .Invalid_Buffer_Size
	}
	if err := submission_status(ctx); err != .None {
		return err
	}
	slot := ring.submitted%TRANSFER_RING_SLOTS
	command := &ring.commands[slot]
	if result := vulkan.ResetCommandBuffer(command^, {}); result != .SUCCESS {
		return submission_error(ctx, result)
	}
	begin := vulkan.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
	}
	if result := vulkan.BeginCommandBuffer(command^, &begin); result != .SUCCESS {
		return submission_error(ctx, result)
	}
	submission_sample_begin(ctx, command^, .Promotion, layer, transfer = ring.queue != ctx.queue)
	metrics_cmd_begin(ctx, command^, ring.queue != ctx.queue, .Promotion)
	region := vulkan.BufferCopy {
		srcOffset = vulkan.DeviceSize(slot*ring.slot_bytes),
		dstOffset = vulkan.DeviceSize(dst.base+offset),
		size = vulkan.DeviceSize(bytes),
	}
	vulkan.CmdCopyBuffer(command^, ring.staging.handle, dst.handle, 1, &region)
	submission_sample_end(ctx, command^)
	metrics_cmd_end(ctx, command^)
	if result := vulkan.EndCommandBuffer(command^); result != .SUCCESS {
		metrics_cmd_discard(ctx, command^)
		return submission_error(ctx, result)
	}
	value := ring.submitted+1
	timeline := vulkan.TimelineSemaphoreSubmitInfo {
		sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO,
		signalSemaphoreValueCount = 1,
		pSignalSemaphoreValues = &value,
	}
	info := vulkan.SubmitInfo {
		sType = .SUBMIT_INFO,
		pNext = &timeline,
		commandBufferCount = 1,
		pCommandBuffers = command,
		signalSemaphoreCount = 1,
		pSignalSemaphores = &ring.timeline,
	}
	if result := queue_submit_raw(ctx, ring.queue, slice.from_ptr(&info, 1), 0); result != .SUCCESS {
		metrics_cmd_discard(ctx, command^)
		return submission_error(ctx, result)
	}
	ring.tags[slot] = tag
	ring.layers[slot] = layer
	ring.submitted = value
	return .None
}

transfer_ring_poll :: proc(ctx: ^Compute_Context, ring: ^Transfer_Ring) -> (completed: u64, err: Vk_Error) {
	if ring.submitted == ring.retired {
		return ring.retired, .None
	}
	if err = submission_status(ctx); err != .None {
		return
	}
	if result := vulkan.GetSemaphoreCounterValue(ctx.device, ring.timeline, &completed); result != .SUCCESS {
		layer := ring.layers[(ring.submitted-1)%TRANSFER_RING_SLOTS]
		return 0, submission_wait_result(ctx, result, "promotion transfer poll", layer)
	}
	return completed, .None
}

transfer_ring_retire :: proc(ctx: ^Compute_Context, ring: ^Transfer_Ring, completed: u64) -> (tag: int, ok: bool) {
	if ring.retired >= min(completed, ring.submitted) {
		return 0, false
	}
	slot := ring.retired%TRANSFER_RING_SLOTS
	tag = ring.tags[slot]
	submission_sample_retire(ctx, ring.commands[slot])
	metrics_cmd_retire(ctx, ring.commands[slot])
	ring.retired += 1
	ctx.transfer_acquire = {ring.timeline, ring.retired}
	ring.acquired = true
	return tag, true
}

transfer_ring_wait :: proc(ctx: ^Compute_Context, ring: ^Transfer_Ring) -> Vk_Error {
	if ring.submitted == ring.retired {
		return .None
	}
	if ctx.device_lost {
		return .Device_Lost
	}
	layer := ring.layers[(ring.submitted-1)%TRANSFER_RING_SLOTS]
	return wait_timeline_semaphore(ctx, ring.timeline, ring.submitted, "promotion transfer", layer)
}

transfer_ring_destroy :: proc(ctx: ^Compute_Context, ring: ^Transfer_Ring) -> Vk_Error {
	if err := transfer_ring_wait(ctx, ring); err != .None && err != .Device_Lost {
		return err
	}
	if ring.acquired && !ctx.device_lost {
		if err := wait_queued_work(ctx, "promotion acquire drain"); err != .None && err != .Device_Lost {
			return err
		}
	}
	if submission_wait_failed(ctx) {
		return submission_owner(ctx).wait_error
	}
	for value in ring.retired ..< ring.submitted {
		command := ring.commands[value%TRANSFER_RING_SLOTS]
		if ctx.device_lost {
			metrics_cmd_discard(ctx, command)
		} else {
			metrics_cmd_retire(ctx, command)
		}
	}
	if ctx.transfer_acquire.semaphore == ring.timeline {
		ctx.transfer_acquire = {}
	}
	if ring.timeline != 0 && ctx.transfer_ring_owner == ring.timeline {
		ctx.transfer_ring_owner = 0
	}
	for command in ring.commands {
		submission_sample_release(ctx, command)
	}
	if ring.commands[0] != nil {
		vulkan.FreeCommandBuffers(ctx.device, ring.pool, TRANSFER_RING_SLOTS, &ring.commands[0])
	}
	if ring.timeline != 0 {
		vulkan.DestroySemaphore(ctx.device, ring.timeline, nil)
	}
	destroy_buffer(ctx, &ring.staging)
	ring^ = {}
	return .None
}

TRANSFER_STREAM_MAX_SLOTS :: 8

// Transfer_Stream is a bounded pinned-GTT staging ring with bidirectional
// timeline synchronization between the transfer queue and the compute queue.
// Unlike `Transfer_Ring`, it does not claim `ctx.transfer_ring_owner` or
// `ctx.transfer_acquire`: callers pass `transfer_timeline` and
// `compute_timeline` explicitly to `cmd_submit_reuse_sync` so transfer and
// compute submissions overlap across multiple device-local destination slots.
Transfer_Stream :: struct {
	queue:             vulkan.Queue,
	pool:              vulkan.CommandPool,
	transfer_timeline: vulkan.Semaphore,
	compute_timeline:  vulkan.Semaphore,
	staging:           Buffer,
	slot_bytes:        u64,
	slot_count:        int,
	commands:          [TRANSFER_STREAM_MAX_SLOTS]vulkan.CommandBuffer,
	slot_values:       [TRANSFER_STREAM_MAX_SLOTS]u64,
	slot_layers:       [TRANSFER_STREAM_MAX_SLOTS]Maybe(int),
	submitted:         u64,
	compute_submitted: u64,
	next_slot:         int,
	dedicated:         bool,
}

transfer_stream_active :: proc(stream: ^Transfer_Stream) -> bool {
	return stream != nil && stream.transfer_timeline != 0 && stream.compute_timeline != 0 && stream.slot_count > 0
}

transfer_stream_init :: proc(
	ctx: ^Compute_Context,
	stream: ^Transfer_Stream,
	slot_bytes: u64,
	slot_count: int,
) -> (err: Vk_Error) {
	if ctx == nil || stream == nil || stream.transfer_timeline != 0 || stream.compute_timeline != 0 {
		return .Device_Unsupported
	}
	if !ctx.caps.timeline_semaphore {
		return .Device_Unsupported
	}
	if slot_count < 1 || slot_count > TRANSFER_STREAM_MAX_SLOTS ||
	   slot_bytes == 0 || slot_bytes%4 != 0 || slot_bytes > u64(max(int))/u64(slot_count) {
		return .Invalid_Buffer_Size
	}
	stream.queue = ctx.queue
	stream.pool = ctx.command_pool
	stream.dedicated = false
	if ctx.has_dedicated_transfer && ctx.transfer_queue != nil && ctx.transfer_family != ctx.compute_family {
		stream.queue = ctx.transfer_queue
		stream.pool = ctx.transfer_command_pool
		stream.dedicated = true
	}
	defer if err != .None {
		transfer_stream_destroy(ctx, stream)
	}
	stream.staging, err = create_buffer(ctx, slot_bytes*u64(slot_count), .Staging_GTT, {.TRANSFER_SRC})
	if err != .None {
		if ctx.last_result == .ERROR_DEVICE_LOST {
			err = submission_error(ctx, ctx.last_result)
		}
		return
	}
	stream.transfer_timeline = create_timeline_semaphore(ctx) or_return
	stream.compute_timeline = create_timeline_semaphore(ctx) or_return
	info := vulkan.CommandBufferAllocateInfo {
		sType = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool = stream.pool,
		level = .PRIMARY,
		commandBufferCount = u32(slot_count),
	}
	result := vulkan.AllocateCommandBuffers(ctx.device, &info, &stream.commands[0])
	ctx.last_result = result
	if result != .SUCCESS {
		stream.commands = {}
		if result == .ERROR_DEVICE_LOST {
			return submission_error(ctx, result)
		}
		return .Command_Buffer_Create_Failed
	}
	stream.slot_bytes = slot_bytes
	stream.slot_count = slot_count
	return .None
}

// transfer_stream_acquire_slot_at returns the mapped host pointer for `slot`,
// waiting on `transfer_timeline` only if that slot's previous copy is still in
// flight on the transfer queue.
transfer_stream_acquire_slot_at :: proc(
	ctx: ^Compute_Context,
	stream: ^Transfer_Stream,
	slot: int,
) -> (mapped: rawptr, err: Vk_Error) {
	if !transfer_stream_active(stream) || ctx == nil {
		return nil, .Device_Unsupported
	}
	if slot < 0 || slot >= stream.slot_count {
		return nil, .Invalid_Buffer_Size
	}
	if err = submission_status(ctx); err != .None {
		return
	}
	needed := stream.slot_values[slot]
	if needed > 0 {
		completed: u64
		if result := vulkan.GetSemaphoreCounterValue(ctx.device, stream.transfer_timeline, &completed); result != .SUCCESS {
			return nil, submission_wait_result(ctx, result, "SDMA staging poll", stream.slot_layers[slot])
		}
		if completed < needed {
			if wait_err := wait_timeline_semaphore(ctx, stream.transfer_timeline, needed, "SDMA staging reuse", stream.slot_layers[slot]); wait_err != .None {
				return nil, wait_err
			}
		}
		metrics_cmd_retire(ctx, stream.commands[slot])
		stream.slot_values[slot] = 0
	}
	mapped = mem.ptr_offset((^u8)(stream.staging.mapped), int(u64(slot)*stream.slot_bytes))
	return mapped, .None
}

// transfer_stream_acquire_slot returns the next staging slot and its mapped
// host pointer, waiting on `transfer_timeline` only if that slot's previous
// copy is still in flight on the transfer queue.
transfer_stream_acquire_slot :: proc(
	ctx: ^Compute_Context,
	stream: ^Transfer_Stream,
) -> (slot: int, mapped: rawptr, err: Vk_Error) {
	if !transfer_stream_active(stream) || ctx == nil {
		return 0, nil, .Device_Unsupported
	}
	slot = stream.next_slot
	mapped, err = transfer_stream_acquire_slot_at(ctx, stream, slot)
	if err != .None {
		return 0, nil, err
	}
	return slot, mapped, .None
}

// transfer_stream_submit records and submits a single staging-to-device copy
// on the stream's queue. When `wait_compute_value > 0`, the transfer waits on
// `stream.compute_timeline >= wait_compute_value` before overwriting `dst`.
transfer_stream_submit :: proc(
	ctx: ^Compute_Context,
	stream: ^Transfer_Stream,
	slot: int,
	dst: ^Buffer,
	dst_offset: u64,
	copy_bytes: u64,
	wait_compute_value: u64 = 0,
	phase: Submission_Phase = .SDMA,
	layer: Maybe(int) = nil,
) -> (transfer_value: u64, err: Vk_Error) {
	if !transfer_stream_active(stream) || ctx == nil || slot < 0 || slot >= stream.slot_count ||
	   dst == nil || dst.handle == 0 || copy_bytes == 0 || copy_bytes > stream.slot_bytes ||
	   dst_offset > dst.size || copy_bytes > dst.size-dst_offset || (dst_offset|copy_bytes)%4 != 0 {
		return 0, .Invalid_Buffer_Size
	}
	if stream.slot_values[slot] != 0 || wait_compute_value > stream.compute_submitted {
		return 0, .Command_Record_Failed
	}
	if err = submission_status(ctx); err != .None {
		return
	}
	command := &stream.commands[slot]
	if result := vulkan.ResetCommandBuffer(command^, {}); result != .SUCCESS {
		return 0, submission_error(ctx, result)
	}
	begin := vulkan.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
	}
	if result := vulkan.BeginCommandBuffer(command^, &begin); result != .SUCCESS {
		return 0, submission_error(ctx, result)
	}
	submission_sample_begin(ctx, command^, phase, layer, transfer = stream.queue != ctx.queue)
	metrics_cmd_begin(ctx, command^, stream.queue != ctx.queue, phase)
	region := vulkan.BufferCopy {
		srcOffset = vulkan.DeviceSize(u64(slot)*stream.slot_bytes),
		dstOffset = vulkan.DeviceSize(dst.base+dst_offset),
		size = vulkan.DeviceSize(copy_bytes),
	}
	vulkan.CmdCopyBuffer(command^, stream.staging.handle, dst.handle, 1, &region)
	submission_sample_end(ctx, command^)
	metrics_cmd_end(ctx, command^)
	if result := vulkan.EndCommandBuffer(command^); result != .SUCCESS {
		metrics_cmd_discard(ctx, command^)
		return 0, submission_error(ctx, result)
	}
	signal_val := stream.submitted + 1
	wait_val := wait_compute_value
	wait_stage: vulkan.PipelineStageFlags = {.TRANSFER}
	timeline := vulkan.TimelineSemaphoreSubmitInfo {
		sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO,
		waitSemaphoreValueCount = wait_val > 0 ? 1 : 0,
		pWaitSemaphoreValues = wait_val > 0 ? &wait_val : nil,
		signalSemaphoreValueCount = 1,
		pSignalSemaphoreValues = &signal_val,
	}
	info := vulkan.SubmitInfo {
		sType = .SUBMIT_INFO,
		pNext = &timeline,
		waitSemaphoreCount = wait_val > 0 ? 1 : 0,
		pWaitSemaphores = wait_val > 0 ? &stream.compute_timeline : nil,
		pWaitDstStageMask = wait_val > 0 ? &wait_stage : nil,
		commandBufferCount = 1,
		pCommandBuffers = command,
		signalSemaphoreCount = 1,
		pSignalSemaphores = &stream.transfer_timeline,
	}
	if result := queue_submit_raw(ctx, stream.queue, slice.from_ptr(&info, 1), 0); result != .SUCCESS {
		metrics_cmd_discard(ctx, command^)
		return 0, submission_error(ctx, result)
	}
	stream.submitted = signal_val
	stream.slot_values[slot] = signal_val
	stream.slot_layers[slot] = layer
	stream.next_slot = (slot + 1) % stream.slot_count
	return signal_val, .None
}

transfer_stream_wait_all :: proc(ctx: ^Compute_Context, stream: ^Transfer_Stream) -> Vk_Error {
	if !transfer_stream_active(stream) || ctx == nil || stream.submitted == 0 {
		return .None
	}
	if ctx.device_lost {
		return .Device_Lost
	}
	if err := wait_timeline_semaphore(ctx, stream.transfer_timeline, stream.submitted, "SDMA transfer drain"); err != .None {
		return err
	}
	transfer_stream_retire(ctx, stream, stream.submitted)
	return .None
}

@(private)
transfer_stream_retire :: proc(ctx: ^Compute_Context, stream: ^Transfer_Stream, completed: u64) {
	for &value, slot in stream.slot_values[:stream.slot_count] {
		if value != 0 && value <= completed {
			submission_sample_retire(ctx, stream.commands[slot])
			metrics_cmd_retire(ctx, stream.commands[slot])
			value = 0
		}
	}
}

metrics_transfer_stream_retire :: proc(ctx: ^Compute_Context, stream: ^Transfer_Stream) {
	if ctx.metrics == nil || !transfer_stream_active(stream) || stream.submitted == 0 {
		return
	}
	completed: u64
	if vulkan.GetSemaphoreCounterValue(ctx.device, stream.transfer_timeline, &completed) == .SUCCESS {
		transfer_stream_retire(ctx, stream, completed)
	}
}

transfer_stream_destroy :: proc(ctx: ^Compute_Context, stream: ^Transfer_Stream) -> Vk_Error {
	if ctx == nil || stream == nil {
		return .None
	}
	if submission_wait_failed(ctx) {
		return submission_owner(ctx).wait_error
	}
	if stream.transfer_timeline != 0 && stream.submitted > 0 && !ctx.device_lost {
		if err := wait_timeline_semaphore(ctx, stream.transfer_timeline, stream.submitted, "SDMA transfer drain"); err != .None && err != .Device_Lost {
			return err
		}
	}
	if stream.compute_timeline != 0 && stream.compute_submitted > 0 && !ctx.device_lost {
		if err := wait_timeline_semaphore(ctx, stream.compute_timeline, stream.compute_submitted, "SDMA consumer drain"); err != .None && err != .Device_Lost {
			return err
		}
	}
	if !ctx.device_lost {
		transfer_stream_retire(ctx, stream, stream.submitted)
	} else {
		for command in stream.commands[:stream.slot_count] {
			metrics_cmd_discard(ctx, command)
		}
	}
	for command in stream.commands[:stream.slot_count] {
		submission_sample_release(ctx, command)
	}
	if stream.commands[0] != nil && stream.slot_count > 0 {
		vulkan.FreeCommandBuffers(ctx.device, stream.pool, u32(stream.slot_count), &stream.commands[0])
	}
	if stream.transfer_timeline != 0 {
		vulkan.DestroySemaphore(ctx.device, stream.transfer_timeline, nil)
	}
	if stream.compute_timeline != 0 {
		vulkan.DestroySemaphore(ctx.device, stream.compute_timeline, nil)
	}
	destroy_buffer(ctx, &stream.staging)
	stream^ = {}
	return .None
}
