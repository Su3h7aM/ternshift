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

transfer_ring_submit :: proc(ctx: ^Compute_Context, ring: ^Transfer_Ring, dst: ^Buffer, offset: u64, tag: int) -> Vk_Error {
	if transfer_ring_available(ring) == 0 || dst.handle == 0 || offset > dst.size ||
	   ring.slot_bytes > dst.size-offset || (offset|ring.slot_bytes)%4 != 0 {
		return .Invalid_Buffer_Size
	}
	if ctx.device_lost {
		return .Device_Lost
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
	region := vulkan.BufferCopy {
		srcOffset = vulkan.DeviceSize(slot*ring.slot_bytes),
		dstOffset = vulkan.DeviceSize(offset),
		size = vulkan.DeviceSize(ring.slot_bytes),
	}
	vulkan.CmdCopyBuffer(command^, ring.staging.handle, dst.handle, 1, &region)
	if result := vulkan.EndCommandBuffer(command^); result != .SUCCESS {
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
		return submission_error(ctx, result)
	}
	ring.tags[slot] = tag
	ring.submitted = value
	return .None
}

transfer_ring_poll :: proc(ctx: ^Compute_Context, ring: ^Transfer_Ring) -> (completed: u64, err: Vk_Error) {
	if ring.submitted == ring.retired {
		return ring.retired, .None
	}
	if result := vulkan.GetSemaphoreCounterValue(ctx.device, ring.timeline, &completed); result != .SUCCESS {
		return 0, submission_error(ctx, result)
	}
	return completed, .None
}

transfer_ring_retire :: proc(ctx: ^Compute_Context, ring: ^Transfer_Ring, completed: u64) -> (tag: int, ok: bool) {
	if ring.retired >= min(completed, ring.submitted) {
		return 0, false
	}
	tag = ring.tags[ring.retired%TRANSFER_RING_SLOTS]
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
	return wait_timeline_semaphore(ctx, ring.timeline, ring.submitted)
}

transfer_ring_destroy :: proc(ctx: ^Compute_Context, ring: ^Transfer_Ring) -> Vk_Error {
	if err := transfer_ring_wait(ctx, ring); err != .None && err != .Device_Lost {
		return err
	}
	if ring.acquired && !ctx.device_lost {
		if result := vulkan.QueueWaitIdle(ctx.queue); result != .SUCCESS && result != .ERROR_DEVICE_LOST {
			return submission_error(ctx, result)
		}
	}
	if ctx.transfer_acquire.semaphore == ring.timeline {
		ctx.transfer_acquire = {}
	}
	if ring.timeline != 0 && ctx.transfer_ring_owner == ring.timeline {
		ctx.transfer_ring_owner = 0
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
