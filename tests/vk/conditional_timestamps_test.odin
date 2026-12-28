package vk

import "../tracy"
import "core:fmt"
import "core:log"
import "core:os"
import "core:sync"
import "core:testing"
import vulkan "vendor:vulkan"

// These tests swap the Vulkan entry points for stubs that write one letter for
// each recorded command. They check what a command buffer would contain without
// a device: T timestamp, R query reset, B barrier, D dispatch, I indirect
// dispatch, F fill, and parentheses for a conditional block.

@(private = "file")
recorded: struct {
	text:  [256]u8,
	count: int,
	pools: u64,
}

@(private = "file")
note :: proc "contextless" (letter: u8) {
	if recorded.count < len(recorded.text) {
		recorded.text[recorded.count] = letter
		recorded.count += 1
	}
}

@(private = "file")
take_recorded :: proc() -> string {
	text := fmt.tprint(string(recorded.text[:recorded.count]))
	recorded.count = 0
	return text
}

@(private = "file")
Saved_Procs :: struct {
	timestamp: vulkan.ProcCmdWriteTimestamp,
	reset: vulkan.ProcCmdResetQueryPool,
	barrier: vulkan.ProcCmdPipelineBarrier,
	dispatch: vulkan.ProcCmdDispatch,
	dispatch_indirect: vulkan.ProcCmdDispatchIndirect,
	fill: vulkan.ProcCmdFillBuffer,
	begin: vulkan.ProcCmdBeginConditionalRenderingEXT,
	end: vulkan.ProcCmdEndConditionalRenderingEXT,
	reset_buffer: vulkan.ProcResetCommandBuffer,
	begin_buffer: vulkan.ProcBeginCommandBuffer,
	end_buffer: vulkan.ProcEndCommandBuffer,
	create_pool: vulkan.ProcCreateQueryPool,
	destroy_pool: vulkan.ProcDestroyQueryPool,
	host_reset: vulkan.ProcResetQueryPool,
}

@(private = "file")
stub_recording :: proc() -> Saved_Procs {
	saved := Saved_Procs{
		vulkan.CmdWriteTimestamp, vulkan.CmdResetQueryPool, vulkan.CmdPipelineBarrier, vulkan.CmdDispatch,
		vulkan.CmdDispatchIndirect, vulkan.CmdFillBuffer, vulkan.CmdBeginConditionalRenderingEXT, vulkan.CmdEndConditionalRenderingEXT,
		vulkan.ResetCommandBuffer, vulkan.BeginCommandBuffer, vulkan.EndCommandBuffer,
		vulkan.CreateQueryPool, vulkan.DestroyQueryPool, vulkan.ResetQueryPool,
	}
	recorded = {}
	vulkan.CmdWriteTimestamp = proc "system" (_: vulkan.CommandBuffer, _: vulkan.PipelineStageFlags, _: vulkan.QueryPool, _: u32) {
		note('T')
	}
	vulkan.CmdResetQueryPool = proc "system" (_: vulkan.CommandBuffer, _: vulkan.QueryPool, _: u32, _: u32) {
		note('R')
	}
	vulkan.CmdPipelineBarrier = proc "system" (_: vulkan.CommandBuffer, _, _: vulkan.PipelineStageFlags, _: vulkan.DependencyFlags,
		_: u32, _: [^]vulkan.MemoryBarrier, _: u32, _: [^]vulkan.BufferMemoryBarrier, _: u32, _: [^]vulkan.ImageMemoryBarrier) {
		note('B')
	}
	vulkan.CmdDispatch = proc "system" (_: vulkan.CommandBuffer, _, _, _: u32) {
		note('D')
	}
	vulkan.CmdDispatchIndirect = proc "system" (_: vulkan.CommandBuffer, _: vulkan.Buffer, _: vulkan.DeviceSize) {
		note('I')
	}
	vulkan.CmdFillBuffer = proc "system" (_: vulkan.CommandBuffer, _: vulkan.Buffer, _, _: vulkan.DeviceSize, _: u32) {
		note('F')
	}
	vulkan.CmdBeginConditionalRenderingEXT = proc "system" (_: vulkan.CommandBuffer, _: ^vulkan.ConditionalRenderingBeginInfoEXT) {
		note('(')
	}
	vulkan.CmdEndConditionalRenderingEXT = proc "system" (_: vulkan.CommandBuffer) {
		note(')')
	}
	vulkan.ResetCommandBuffer = proc "system" (_: vulkan.CommandBuffer, _: vulkan.CommandBufferResetFlags) -> vulkan.Result {
		return .SUCCESS
	}
	vulkan.BeginCommandBuffer = proc "system" (_: vulkan.CommandBuffer, _: ^vulkan.CommandBufferBeginInfo) -> vulkan.Result {
		return .SUCCESS
	}
	vulkan.EndCommandBuffer = proc "system" (_: vulkan.CommandBuffer) -> vulkan.Result {
		return .SUCCESS
	}
	vulkan.CreateQueryPool = proc "system" (_: vulkan.Device, _: ^vulkan.QueryPoolCreateInfo, _: ^vulkan.AllocationCallbacks, pool: ^vulkan.QueryPool) -> vulkan.Result {
		recorded.pools += 1
		pool^ = vulkan.QueryPool(recorded.pools)
		return .SUCCESS
	}
	vulkan.DestroyQueryPool = proc "system" (_: vulkan.Device, _: vulkan.QueryPool, _: ^vulkan.AllocationCallbacks) {}
	vulkan.ResetQueryPool = proc "system" (_: vulkan.Device, _: vulkan.QueryPool, _: u32, _: u32) {}
	return saved
}

@(private = "file")
restore_recording :: proc(saved: Saved_Procs) {
	vulkan.CmdWriteTimestamp = saved.timestamp
	vulkan.CmdResetQueryPool = saved.reset
	vulkan.CmdPipelineBarrier = saved.barrier
	vulkan.CmdDispatch = saved.dispatch
	vulkan.CmdDispatchIndirect = saved.dispatch_indirect
	vulkan.CmdFillBuffer = saved.fill
	vulkan.CmdBeginConditionalRenderingEXT = saved.begin
	vulkan.CmdEndConditionalRenderingEXT = saved.end
	vulkan.ResetCommandBuffer = saved.reset_buffer
	vulkan.BeginCommandBuffer = saved.begin_buffer
	vulkan.EndCommandBuffer = saved.end_buffer
	vulkan.CreateQueryPool = saved.create_pool
	vulkan.DestroyQueryPool = saved.destroy_pool
	vulkan.ResetQueryPool = saved.host_reset
}

// One hang was seen on RADV GFX8 with a query reset, a barrier and timestamps
// inside a conditional block. The measurements of the engine stay out of it.
@(test)
test_no_engine_measurements_inside_conditional :: proc(t: ^testing.T) {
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
	testing.expect_value(t, take_recorded(), "(DI)")

	// Outside the block the same calls measure, with no barrier.
	record(&command, &sample, &arguments)
	testing.expect_value(t, take_recorded(), "RTDIRT")
}

// A complete recording with all its measurements. The test compares the exact
// commands, thus one more write, reset or barrier at any position fails it, and
// a split of a conditional block too. In a block, the trace writes the two
// timestamps of each dispatch and fill, and nothing else. A
// normal build runs it without the Tracy hooks, and gpu_trace_records_safely
// runs it with them.
@(test)
test_recording_has_only_permitted_measurements :: proc(t: ^testing.T) {
	test_exclusive()
	saved := stub_recording()
	defer restore_recording(saved)
	ctx := Compute_Context{
		compute_timestamp_bits = 64, timestamp_period_ns = 1,
		caps = {timestamp_supported = true, host_query_reset = true},
	}
	ctx.device = vulkan.Device(rawptr(&ctx))
	defer submission_log_destroy(&ctx)
	defer gpu_trace_destroy(&ctx)
	buffer := Buffer{handle = 1, size = 64}
	slot := Command_Resources{buffer = vulkan.CommandBuffer(rawptr(&buffer)), fence = 1}

	// The second round is a new recording of the same buffer. The third does not time
	// submissions, as in normal use: a normal build then writes no timestamp.
	for timed in ([3]bool{true, true, false}) {
		ctx.submission_log.timed = timed
		if !timed {
			submission_sample_release(&ctx, slot.buffer)
		}
		edge := timed && tracy.ENABLED ? "TT" : timed || tracy.ENABLED ? "T" : ""
		command, err := cmd_begin_reuse(&ctx, &slot)
		testing.expect_value(t, err, Vk_Error.None)
		testing.expect_value(t, take_recorded(), edge)
		cmd_dispatch(&command, 1)
		testing.expect_value(t, take_recorded(), tracy.ENABLED ? "TDT" : "D")
		// The second block is as the first.
		for _ in 0 ..< 2 {
			cmd_begin_conditional(&command, &buffer, 0)
			cmd_dispatch(&command, 1)
			cmd_dispatch_indirect(&command, &buffer, 0)
			cmd_fill_buffer(&command, &buffer)
			cmd_dispatch(&command, 1)
			cmd_end_conditional(&command)
			testing.expect_value(t, take_recorded(), tracy.ENABLED ? "(TDTTITTFTTDT)" : "(DIFD)")
			cmd_dispatch_indirect(&command, &buffer, 0)
			testing.expect_value(t, take_recorded(), tracy.ENABLED ? "TIT" : "I")
			// The direct dispatch after it has its timestamps again.
			cmd_dispatch(&command, 1)
			testing.expect_value(t, take_recorded(), tracy.ENABLED ? "TDT" : "D")
		}
		testing.expect_value(t, cmd_end_reuse(&ctx, &command, &slot), Vk_Error.None)
		testing.expect_value(t, take_recorded(), edge)
	}
}

@(private = "file")
trace_check: struct {
	once:   sync.Once,
	passed: bool,
	output: string,
}

// gpu_trace_is_safe compiles this package with Tracy and runs the tests of this
// file that use no device. A test that records with Tracy on a real device calls
// it first and stops if it is false. It needs the client library of
// scripts/tracy-lib.
@(private)
gpu_trace_is_safe :: proc(t: ^testing.T) -> bool {
	sync.once_do(&trace_check.once, proc() {
		root :: #directory + "../../"
		dir, dir_err := os.make_directory_temp("", "ternshift-trace-safety-*", context.temp_allocator)
		if dir_err != nil {
			return
		}
		defer os.remove_all(dir)
		build := make([dynamic]string, context.temp_allocator)
		append(&build, "timeout", "300", "odin", "build", "src/vk", "-build-mode:test", "-debug",
			"-overlay:build/test-overlay.json", "-define:TERNSHIFT_TRACY=true", "-define:TERNSHIFT_RUNTIME_SHADERS=true",
			"-define:ODIN_TEST_FAIL_ON_BAD_MEMORY=true", "-define:ODIN_TEST_THREADS=1",
			"-define:ODIN_TEST_NAMES=test_no_engine_measurements_inside_conditional,test_recording_has_only_permitted_measurements",
			fmt.tprintf("-out:%s/program", dir))
		when .Address in ODIN_SANITIZER_FLAGS {
			append(&build, "-sanitize:address")
		}
		for command in ([2][]string{build[:], {"timeout", "60", fmt.tprintf("%s/program", dir)}}) {
			state, stdout, stderr, err := os.process_exec({command = command, working_dir = root}, context.temp_allocator)
			trace_check.passed = err == nil && state.success
			if !trace_check.passed {
				trace_check.output = fmt.aprintf("%v: %v %s %s", command, err, stdout, stderr, allocator = os.heap_allocator())
				return
			}
		}
	})
	return testing.expectf(t, trace_check.passed, "the offline check of the GPU trace failed: %s", trace_check.output)
}

@(test)
gpu_trace_records_safely :: proc(t: ^testing.T) {
	if tracy.ENABLED {
		return
	}
	if !os.exists(#directory + "../../build/tracy/libTracyClient.a") {
		log.info("not checked with Tracy: run scripts/tracy-lib first")
		return
	}
	gpu_trace_is_safe(t)
}
