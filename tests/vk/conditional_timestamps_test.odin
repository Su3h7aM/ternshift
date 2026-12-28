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

// Measurements inside a conditional block hang RADV on GFX8.
@(test)
test_no_timestamps_inside_conditional :: proc(t: ^testing.T) {
	test_exclusive()
	saved := stub_recording()
	defer restore_recording(saved)
	ctx := Compute_Context{compute_timestamp_bits = 64}
	predicate, arguments: Buffer
	command := Command{ctx = &ctx, buffer = vulkan.CommandBuffer(rawptr(&predicate)), active = true}
	sample := Submission_Sample{queries = {pool = 1, valid = true, count = 2}}
	record :: proc(command: ^Command, sample: ^Submission_Sample, arguments: ^Buffer) {
		cmd_begin_submission_sample(command, sample)
		cmd_dispatch(command, 1)
		cmd_dispatch_indirect(command, arguments, 0)
		cmd_reset_timestamps(command, &sample.queries)
		cmd_end_submission_sample(command, sample)
	}

	cmd_begin_conditional(&command, &predicate, 0)
	record(&command, &sample, &arguments)
	cmd_end_conditional(&command)
	testing.expect_value(t, recorded, Recorded{dispatches = 2, begins = 1, ends = 1})

	// Outside the block the same calls measure, with no barrier.
	recorded = {}
	record(&command, &sample, &arguments)
	testing.expect_value(t, recorded, Recorded{timestamps = 2, resets = 2, dispatches = 2})
}
