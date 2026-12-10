package vk

import "core:fmt"
import "core:testing"
import "vendor:vulkan"

@(test)
transfer_ring_retires_in_order :: proc(t: ^testing.T) {
	ctx: Compute_Context
	ring := Transfer_Ring{timeline = 1, submitted = 3, tags = {12, 7, 9}}
	testing.expect_value(t, transfer_ring_available(&ring), 0)
	testing.expect(t, transfer_ring_staging(&ring) == nil)
	_, early := transfer_ring_retire(&ctx, &ring, 0)
	testing.expect(t, !early)
	testing.expect_value(t, ctx.transfer_acquire.value, u64(0))

	tag, ready := transfer_ring_retire(&ctx, &ring, 1)
	testing.expect(t, ready)
	testing.expect_value(t, tag, 12)
	testing.expect_value(t, transfer_ring_available(&ring), 1)
	testing.expect_value(t, ctx.transfer_acquire, Timeline_Point{1, 1})
	_, early = transfer_ring_retire(&ctx, &ring, 1)
	testing.expect(t, !early)

	ring.tags[0] = 21
	ring.submitted += 1
	expected_tags := [?]int{7, 9, 21}
	for expected in expected_tags {
		tag, ready = transfer_ring_retire(&ctx, &ring, 4)
		testing.expect(t, ready)
		testing.expect_value(t, tag, expected)
	}
	testing.expect_value(t, ctx.transfer_acquire, Timeline_Point{1, 4})
	testing.expect_value(t, transfer_ring_available(&ring), TRANSFER_RING_SLOTS)
}

@(test)
transfer_ring_disabled_lifecycle :: proc(t: ^testing.T) {
	ctx: Compute_Context
	ring: Transfer_Ring
	testing.expect_value(t, transfer_ring_init(&ctx, &ring, 4), Vk_Error.Device_Unsupported)
	completed, err := transfer_ring_poll(&ctx, &ring)
	testing.expect_value(t, err, Vk_Error.None)
	testing.expect_value(t, completed, u64(0))
	testing.expect_value(t, transfer_ring_available(&ring), 0)
	testing.expect_value(t, transfer_ring_destroy(&ctx, &ring), Vk_Error.None)
	testing.expect_value(t, transfer_ring_destroy(&ctx, &ring), Vk_Error.None)
}

@(test)
transfer_ring_rejects_second_owner :: proc(t: ^testing.T) {
	ctx := Compute_Context{transfer_ring_owner = 42, transfer_acquire = {42, 3}}
	second: Transfer_Ring
	testing.expect_value(t, transfer_ring_init(&ctx, &second, 4), Vk_Error.Device_Unsupported)
	testing.expect_value(t, transfer_ring_destroy(&ctx, &second), Vk_Error.None)
	testing.expect_value(t, ctx.transfer_ring_owner, vulkan.Semaphore(42))
	testing.expect_value(t, ctx.transfer_acquire, Timeline_Point{42, 3})
}

@(test)
transfer_ring_copies_and_drains :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping transfer ring copy: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	if !ctx.caps.timeline_semaphore {
		fmt.println("skipping transfer ring copy: timeline semaphores unavailable")
		return
	}
	transfer_ring_exercise_copy(t, &ctx)
	if ctx.has_dedicated_transfer {
		ctx.has_dedicated_transfer = false
		transfer_ring_exercise_copy(t, &ctx)
	}
}

@(private)
transfer_ring_exercise_copy :: proc(t: ^testing.T, ctx: ^Compute_Context) {
	payload := [?]u32{17, 23, 51, 99, 103}
	dst, dst_err := create_buffer(ctx, size_of(payload), .Device_Local)
	if !testing.expect_value(t, dst_err, Vk_Error.None) {
		return
	}
	defer destroy_buffer(ctx, &dst)
	readback, read_err := create_buffer(ctx, size_of(payload), .Readback, {.TRANSFER_DST})
	if !testing.expect_value(t, read_err, Vk_Error.None) {
		return
	}
	defer destroy_buffer(ctx, &readback)
	ring: Transfer_Ring
	ring_err := transfer_ring_init(ctx, &ring, size_of(u32))
	if ring_err == .Device_Unsupported {
		fmt.println("skipping transfer ring copy: coherent non-device-local memory unavailable")
		return
	}
	if !testing.expect_value(t, ring_err, Vk_Error.None) {
		return
	}
	defer testing.expect_value(t, transfer_ring_destroy(ctx, &ring), Vk_Error.None)
	expected_queue := ctx.has_dedicated_transfer ? ctx.transfer_queue : ctx.queue
	testing.expect(t, ring.queue == expected_queue)
	for value, index in payload {
		if transfer_ring_available(&ring) == 0 {
			if !testing.expect_value(t, transfer_ring_wait(ctx, &ring), Vk_Error.None) {
				return
			}
			completed, err := transfer_ring_poll(ctx, &ring)
			if !testing.expect_value(t, err, Vk_Error.None) {
				return
			}
			for expected in 0 ..< index {
				tag, ready := transfer_ring_retire(ctx, &ring, completed)
				testing.expect(t, ready)
				testing.expect_value(t, tag, expected)
			}
		}
		staging := (^u32)(transfer_ring_staging(&ring))
		if !testing.expect(t, staging != nil) {
			return
		}
		staging^ = value
		if !testing.expect_value(t, transfer_ring_submit(ctx, &ring, &dst, u64(index)*size_of(u32), index), Vk_Error.None) {
			return
		}
	}
	if !testing.expect_value(t, transfer_ring_wait(ctx, &ring), Vk_Error.None) {
		return
	}
	completed, err := transfer_ring_poll(ctx, &ring)
	if !testing.expect_value(t, err, Vk_Error.None) {
		return
	}
	for expected in TRANSFER_RING_SLOTS ..< len(payload) {
		tag, ready := transfer_ring_retire(ctx, &ring, completed)
		testing.expect(t, ready)
		testing.expect_value(t, tag, expected)
	}
	command, begin_err := cmd_begin(ctx)
	if !testing.expect_value(t, begin_err, Vk_Error.None) {
		return
	}
	region := vulkan.BufferCopy{size = size_of(payload)}
	vulkan.CmdCopyBuffer(command.buffer, dst.handle, readback.handle, 1, &region)
	cmd_barrier_host_read(&command)
	if !testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.None) {
		return
	}
	testing.expect_value(t, ((^type_of(payload))(readback.mapped))^, payload)

	testing.expect_value(t, transfer_ring_submit(ctx, &ring, &dst, 0, 0), Vk_Error.None)
	testing.expect_value(t, transfer_ring_destroy(ctx, &ring), Vk_Error.None)
	testing.expect_value(t, ring.timeline, vulkan.Semaphore(0))
	testing.expect_value(t, transfer_ring_available(&ring), 0)
}

@(test)
transfer_stream_disabled_lifecycle :: proc(t: ^testing.T) {
	ctx: Compute_Context
	stream: Transfer_Stream
	testing.expect_value(t, transfer_stream_init(&ctx, &stream, 4, 2), Vk_Error.Device_Unsupported)
	testing.expect(t, !transfer_stream_active(&stream))
	testing.expect_value(t, transfer_stream_wait_all(&ctx, &stream), Vk_Error.None)
	testing.expect_value(t, transfer_stream_destroy(&ctx, &stream), Vk_Error.None)
	testing.expect_value(t, transfer_stream_destroy(&ctx, &stream), Vk_Error.None)
}

@(test)
transfer_stream_overlap_and_fallback :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping transfer stream test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	if !ctx.caps.timeline_semaphore {
		fmt.println("skipping transfer stream test: timeline semaphores unavailable")
		return
	}
	transfer_stream_exercise_overlap(t, &ctx)
	if ctx.has_dedicated_transfer {
		ctx.has_dedicated_transfer = false
		transfer_stream_exercise_overlap(t, &ctx)
	}
}

@(private)
transfer_stream_exercise_overlap :: proc(t: ^testing.T, ctx: ^Compute_Context) {
	SCRATCH_SLOTS :: 2
	ITEMS :: 10
	scratch, scratch_err := create_buffer(ctx, SCRATCH_SLOTS*size_of(u32), .Device_Local)
	if !testing.expect_value(t, scratch_err, Vk_Error.None) {
		return
	}
	defer destroy_buffer(ctx, &scratch)
	readback, read_err := create_buffer(ctx, ITEMS*size_of(u32), .Readback, {.TRANSFER_DST})
	if !testing.expect_value(t, read_err, Vk_Error.None) {
		return
	}
	defer destroy_buffer(ctx, &readback)
	stream: Transfer_Stream
	init_err := transfer_stream_init(ctx, &stream, size_of(u32), 3)
	if init_err == .Device_Unsupported {
		fmt.println("skipping transfer stream test: coherent non-device-local memory unavailable")
		return
	}
	if !testing.expect_value(t, init_err, Vk_Error.None) {
		return
	}
	defer testing.expect_value(t, transfer_stream_destroy(ctx, &stream), Vk_Error.None)
	testing.expect_value(t, stream.dedicated, ctx.has_dedicated_transfer && ctx.transfer_queue != nil && ctx.transfer_family != ctx.compute_family)

	submits: [2]Command_Resources
	for &slot in submits {
		if !testing.expect_value(t, create_command_resources(ctx, &slot), Vk_Error.None) {
			return
		}
		defer destroy_command_resources(ctx, &slot)
	}
	defer for &slot in submits {
		_ = cmd_wait_reuse(ctx, &slot)
	}

	scratch_tval: [SCRATCH_SLOTS]u64
	for idx in 0 ..< SCRATCH_SLOTS {
		s_slot, ptr, acq_err := transfer_stream_acquire_slot(ctx, &stream)
		if !testing.expect_value(t, acq_err, Vk_Error.None) {
			return
		}
		(^u32)(ptr)^ = u32(100 + idx)
		tval, sub_err := transfer_stream_submit(ctx, &stream, s_slot, &scratch, u64(idx)*size_of(u32), size_of(u32), 0)
		if !testing.expect_value(t, sub_err, Vk_Error.None) {
			return
		}
		scratch_tval[idx] = tval
	}

	submit_idx := 0
	for idx in 0 ..< ITEMS {
		s := idx % SCRATCH_SLOTS
		slot := &submits[submit_idx]
		if slot.in_flight {
			if !testing.expect_value(t, cmd_wait_reuse(ctx, slot), Vk_Error.None) {
				return
			}
		}
		cmd, begin_err := cmd_begin_reuse(ctx, slot)
		if !testing.expect_value(t, begin_err, Vk_Error.None) {
			return
		}
		region := vulkan.BufferCopy{
			srcOffset = vulkan.DeviceSize(u64(s)*size_of(u32)),
			dstOffset = vulkan.DeviceSize(u64(idx)*size_of(u32)),
			size      = size_of(u32),
		}
		vulkan.CmdCopyBuffer(cmd.buffer, scratch.handle, readback.handle, 1, &region)
		cmd_barrier_host_read(&cmd)
		needs_sig := idx+SCRATCH_SLOTS < ITEMS
		sig_val := needs_sig ? (stream.compute_submitted + 1) : 0
		sig_sem := needs_sig ? stream.compute_timeline : 0
		if !testing.expect_value(t, cmd_end_and_submit_reuse_sync(ctx, &cmd, slot, stream.transfer_timeline, scratch_tval[s], sig_sem, sig_val), Vk_Error.None) {
			return
		}
		if needs_sig {
			stream.compute_submitted = sig_val
			next_idx := idx + SCRATCH_SLOTS
			s_slot, ptr, acq_err := transfer_stream_acquire_slot(ctx, &stream)
			if !testing.expect_value(t, acq_err, Vk_Error.None) {
				return
			}
			(^u32)(ptr)^ = u32(100 + next_idx)
			tval, sub_err := transfer_stream_submit(ctx, &stream, s_slot, &scratch, u64(s)*size_of(u32), size_of(u32), sig_val)
			if !testing.expect_value(t, sub_err, Vk_Error.None) {
				return
			}
			scratch_tval[s] = tval
		}
		submit_idx = 1 - submit_idx
	}

	for &slot in submits {
		if !testing.expect_value(t, cmd_wait_reuse(ctx, &slot), Vk_Error.None) {
			return
		}
	}
	if !testing.expect_value(t, transfer_stream_wait_all(ctx, &stream), Vk_Error.None) {
		return
	}
	got := (^[ITEMS]u32)(readback.mapped)^
	for idx in 0 ..< ITEMS {
		testing.expect_value(t, got[idx], u32(100 + idx))
	}
}
