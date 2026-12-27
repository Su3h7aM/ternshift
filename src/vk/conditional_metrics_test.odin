package vk

import "core:testing"
import vulkan "vendor:vulkan"

// These tests swap the recording entry points for counting stubs, so they
// check what a command buffer would contain without a device.

@(private = "file")
Recorded :: struct {
	timestamps, resets, barriers, dispatches, begins, ends: int,
}

@(private = "file")
recorded: Recorded

@(private = "file")
Saved_Procs :: struct {
	timestamp: vulkan.ProcCmdWriteTimestamp,
	reset: vulkan.ProcCmdResetQueryPool,
	barrier: vulkan.ProcCmdPipelineBarrier,
	dispatch: vulkan.ProcCmdDispatch,
	dispatch_indirect: vulkan.ProcCmdDispatchIndirect,
	begin: vulkan.ProcCmdBeginConditionalRenderingEXT,
	end: vulkan.ProcCmdEndConditionalRenderingEXT,
}

@(private = "file")
stub_recording :: proc() -> Saved_Procs {
	saved := Saved_Procs{
		vulkan.CmdWriteTimestamp, vulkan.CmdResetQueryPool, vulkan.CmdPipelineBarrier, vulkan.CmdDispatch,
		vulkan.CmdDispatchIndirect, vulkan.CmdBeginConditionalRenderingEXT, vulkan.CmdEndConditionalRenderingEXT,
	}
	recorded = {}
	vulkan.CmdWriteTimestamp = proc "system" (_: vulkan.CommandBuffer, _: vulkan.PipelineStageFlags, _: vulkan.QueryPool, _: u32) {
		recorded.timestamps += 1
	}
	vulkan.CmdResetQueryPool = proc "system" (_: vulkan.CommandBuffer, _: vulkan.QueryPool, _: u32, _: u32) {
		recorded.resets += 1
	}
	vulkan.CmdPipelineBarrier = proc "system" (_: vulkan.CommandBuffer, _, _: vulkan.PipelineStageFlags, _: vulkan.DependencyFlags,
		_: u32, _: [^]vulkan.MemoryBarrier, _: u32, _: [^]vulkan.BufferMemoryBarrier, _: u32, _: [^]vulkan.ImageMemoryBarrier) {
		recorded.barriers += 1
	}
	vulkan.CmdDispatch = proc "system" (_: vulkan.CommandBuffer, _, _, _: u32) {
		recorded.dispatches += 1
	}
	vulkan.CmdDispatchIndirect = proc "system" (_: vulkan.CommandBuffer, _: vulkan.Buffer, _: vulkan.DeviceSize) {
		recorded.dispatches += 1
	}
	vulkan.CmdBeginConditionalRenderingEXT = proc "system" (_: vulkan.CommandBuffer, _: ^vulkan.ConditionalRenderingBeginInfoEXT) {
		recorded.begins += 1
	}
	vulkan.CmdEndConditionalRenderingEXT = proc "system" (_: vulkan.CommandBuffer) {
		recorded.ends += 1
	}
	return saved
}

@(private = "file")
restore_recording :: proc(saved: Saved_Procs) {
	vulkan.CmdWriteTimestamp = saved.timestamp
	vulkan.CmdResetQueryPool = saved.reset
	vulkan.CmdPipelineBarrier = saved.barrier
	vulkan.CmdDispatch = saved.dispatch
	vulkan.CmdDispatchIndirect = saved.dispatch_indirect
	vulkan.CmdBeginConditionalRenderingEXT = saved.begin
	vulkan.CmdEndConditionalRenderingEXT = saved.end
}

@(test)
test_conditional_depth_tracks_begin_and_end :: proc(t: ^testing.T) {
	test_exclusive()
	saved := stub_recording()
	defer restore_recording(saved)
	predicate: Buffer
	command := Command{buffer = vulkan.CommandBuffer(rawptr(&predicate)), active = true}
	cmd_begin_conditional(&command, &predicate, 4)
	testing.expect_value(t, command.conditional_depth, 1)
	cmd_end_conditional(&command)
	testing.expect_value(t, command.conditional_depth, 0)
	testing.expect_value(t, recorded.begins, 1)
	testing.expect_value(t, recorded.ends, 1)

	// Ending a recording with an open block fails instead of producing an
	// invalid buffer.
	cmd_begin_conditional(&command, &predicate, 0)
	testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.Command_Record_Failed)
	testing.expect(t, command.active)
	cmd_close_conditional(&command)
	testing.expect_value(t, command.conditional_depth, 0)
	testing.expect_value(t, recorded.ends, 2)
}

@(test)
test_metrics_skip_timestamps_inside_conditional :: proc(t: ^testing.T) {
	test_exclusive()
	saved := stub_recording()
	defer restore_recording(saved)
	histogram: Latency_Histogram
	metrics := Metrics{submissions = &histogram}
	defer delete(metrics.slots)
	ctx := Compute_Context{metrics = &metrics, compute_timestamp_bits = 64}
	predicate, arguments: Buffer
	command := Command{ctx = &ctx, buffer = vulkan.CommandBuffer(rawptr(&predicate)), active = true}
	append(&metrics.slots, Submission_Timing{buffer = command.buffer, queries = {pool = 1, valid = true, count = METRICS_QUERY_COUNT}})
	slot := &metrics.slots[0]
	// Start at a query-reset boundary so the first dispatch also resets.
	slot.dispatches = (METRICS_QUERY_RESET_BATCH-2)/2

	// Outside a block a dispatch is bracketed by timestamps and the
	// serializing barrier, with a query reset at each batch boundary.
	cmd_dispatch(&command, 1)
	testing.expect_value(t, recorded, Recorded{timestamps = 2, resets = 1, barriers = 1, dispatches = 1})
	testing.expect_value(t, slot.dispatches, METRICS_QUERY_RESET_BATCH/2)

	recorded = {}
	cmd_begin_conditional(&command, &predicate, 0)
	cmd_dispatch(&command, 1)
	cmd_dispatch_indirect(&command, &arguments, 0)
	cmd_write_timestamp(&command, &slot.queries, 0)
	cmd_reset_timestamps(&command, &slot.queries)
	cmd_begin_submission_sample(&command, &Submission_Sample{queries = slot.queries})
	cmd_end_conditional(&command)
	testing.expect_value(t, recorded, Recorded{dispatches = 2, begins = 1, ends = 1})
	testing.expect_value(t, slot.dispatches, METRICS_QUERY_RESET_BATCH/2)
	testing.expect_value(t, slot.unprofiled_dispatches, 2)

	// Timing resumes after the block closes.
	recorded = {}
	cmd_dispatch_indirect(&command, &arguments, 0)
	testing.expect_value(t, recorded, Recorded{timestamps = 2, barriers = 1, dispatches = 1})
	testing.expect_value(t, slot.dispatches, METRICS_QUERY_RESET_BATCH/2+1)
}
