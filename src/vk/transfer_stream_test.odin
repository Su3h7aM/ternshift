package vk

import "core:testing"
import "vendor:vulkan"

@(test)
transfer_stream_submit_retry :: proc(t: ^testing.T) {
	test_exclusive()
	reset, begin, end := vulkan.ResetCommandBuffer, vulkan.BeginCommandBuffer, vulkan.EndCommandBuffer
	copy_buffer, submit, wait := vulkan.CmdCopyBuffer, vulkan.QueueSubmit, vulkan.WaitSemaphores
	defer vulkan.ResetCommandBuffer, vulkan.BeginCommandBuffer, vulkan.EndCommandBuffer = reset, begin, end
	defer vulkan.CmdCopyBuffer, vulkan.QueueSubmit, vulkan.WaitSemaphores = copy_buffer, submit, wait
	vulkan.ResetCommandBuffer = proc "system" (_: vulkan.CommandBuffer, _: vulkan.CommandBufferResetFlags) -> vulkan.Result {
		return .SUCCESS
	}
	vulkan.BeginCommandBuffer = proc "system" (_: vulkan.CommandBuffer, _: ^vulkan.CommandBufferBeginInfo) -> vulkan.Result {
		return .SUCCESS
	}
	vulkan.EndCommandBuffer = proc "system" (_: vulkan.CommandBuffer) -> vulkan.Result {
		return .SUCCESS
	}
	vulkan.CmdCopyBuffer = proc "system" (_: vulkan.CommandBuffer, _: vulkan.Buffer, _: vulkan.Buffer, _: u32, _: [^]vulkan.BufferCopy) {}
	vulkan.QueueSubmit = proc "system" (_: vulkan.Queue, _: u32, _: [^]vulkan.SubmitInfo, _: vulkan.Fence) -> vulkan.Result {
		return .ERROR_OUT_OF_DEVICE_MEMORY
	}
	ctx: Compute_Context
	stream := Transfer_Stream{transfer_timeline = 1, compute_timeline = 2, slot_count = 2, slot_bytes = 4}
	dst := Buffer{handle = 3, size = 4}
	value, err := transfer_stream_submit(&ctx, &stream, 0, &dst, 0, 4)
	testing.expect(t, err == .Submit_Failed && value == 0)
	testing.expect(t, stream.submitted == 0 && stream.next_slot == 0 && stream.slot_values[0] == 0)
	vulkan.QueueSubmit = proc "system" (_: vulkan.Queue, _: u32, _: [^]vulkan.SubmitInfo, _: vulkan.Fence) -> vulkan.Result {
		return .SUCCESS
	}
	value, err = transfer_stream_submit(&ctx, &stream, 0, &dst, 0, 4)
	testing.expect(t, err == .None && value == 1)
	testing.expect(t, stream.submitted == 1 && stream.next_slot == 1 && stream.slot_values[0] == 1)
	vulkan.WaitSemaphores = proc "system" (_: vulkan.Device, _: ^vulkan.SemaphoreWaitInfo, _: u64) -> vulkan.Result {
		return .TIMEOUT
	}
	testing.expect_value(t, transfer_stream_wait_all(&ctx, &stream), Vk_Error.Submit_Timed_Out)
	vulkan.WaitSemaphores = nil
	testing.expect_value(t, transfer_stream_destroy(&ctx, &stream), Vk_Error.Submit_Timed_Out)
	testing.expect_value(t, stream.slot_values[0], u64(1))
}

@(test)
transfer_stream_fault_preserves_pending_slot :: proc(t: ^testing.T) {
	owner := Compute_Context{wait_error = .Submit_Timed_Out}
	ctx := Compute_Context{submission_owner = &owner}
	stream := Transfer_Stream{transfer_timeline = 1, compute_timeline = 2, slot_count = 2, submitted = 2}
	stream.slot_values[0] = 1
	stream.slot_values[1] = 2
	transfer_stream_retire(&ctx, &stream, 1)
	testing.expect_value(t, stream.slot_values[0], u64(0))
	stream.next_slot = 1
	for _ in 0 ..< 16 {
		_, mapped, err := transfer_stream_acquire_slot(&ctx, &stream)
		testing.expect(t, mapped == nil && err == .Submit_Timed_Out)
		testing.expect_value(t, transfer_stream_wait_all(&ctx, &stream), Vk_Error.Submit_Timed_Out)
		testing.expect_value(t, transfer_stream_destroy(&ctx, &stream), Vk_Error.Submit_Timed_Out)
		testing.expect_value(t, stream.slot_values[1], u64(2))
	}
	owner = Compute_Context{device_lost = true}
	testing.expect_value(t, transfer_stream_wait_all(&ctx, &stream), Vk_Error.Device_Lost)
	_, mapped, err := transfer_stream_acquire_slot(&ctx, &stream)
	testing.expect(t, mapped == nil && err == .Device_Lost)
}

@(test)
transfer_stream_guards_deadlock_and_in_flight_slot :: proc(t: ^testing.T) {
	test_exclusive()
	ctx: Compute_Context
	stream := Transfer_Stream{transfer_timeline = 1, compute_timeline = 2, slot_count = 2, slot_bytes = 4}
	dst := Buffer{handle = 3, size = 4}

	// Waiting on an unsubmitted compute timeline value would deadlock SDMA/GFX.
	value, err := transfer_stream_submit(&ctx, &stream, 0, &dst, 0, 4, wait_compute_value = 1)
	testing.expect(t, value == 0 && err == .Command_Record_Failed)
	testing.expect(t, stream.submitted == 0 && stream.next_slot == 0 && stream.slot_values[0] == 0)

	// Re-submitting a slot whose prior transfer has not been acquired/retired is rejected.
	stream.slot_values[0] = 5
	value, err = transfer_stream_submit(&ctx, &stream, 0, &dst, 0, 4)
	testing.expect(t, value == 0 && err == .Command_Record_Failed)
	testing.expect_value(t, stream.slot_values[0], u64(5))

	// Explicit slot acquisition bounds-checks slot and propagates counter poll failures.
	mapped, acq_err := transfer_stream_acquire_slot_at(&ctx, &stream, -1)
	testing.expect(t, mapped == nil && acq_err == .Invalid_Buffer_Size)
	mapped, acq_err = transfer_stream_acquire_slot_at(&ctx, &stream, 2)
	testing.expect(t, mapped == nil && acq_err == .Invalid_Buffer_Size)

	prev_counter := vulkan.GetSemaphoreCounterValue
	defer vulkan.GetSemaphoreCounterValue = prev_counter
	vulkan.GetSemaphoreCounterValue = proc "system" (_: vulkan.Device, _: vulkan.Semaphore, _: ^u64) -> vulkan.Result {
		return .ERROR_DEVICE_LOST
	}
	mapped, acq_err = transfer_stream_acquire_slot_at(&ctx, &stream, 0)
	testing.expect(t, mapped == nil && acq_err == .Device_Lost)
}
