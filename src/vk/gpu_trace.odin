package vk

import "../tracy"
import "vendor:vulkan"

// The trace hooks of the GPU, at each point in the life of a command buffer that
// a GPU profiler must know. gpu_trace_tracy.odin has the code; without
// -define:TERNSHIFT_TRACY=true the calls do not exist. A hook adds no barrier
// and changes no submission.

when !tracy.ENABLED {
	Gpu_Trace :: struct {}
}

when tracy.ENABLED {
	Pipeline_Executable_Features :: vulkan.PhysicalDevicePipelineExecutablePropertiesFeaturesKHR
} else {
	Pipeline_Executable_Features :: struct {}
}

// gpu_trace_begin starts the recording of `buffer`, immediately after
// `BeginCommandBuffer`. An earlier recording of the buffer is no longer valid.
@(disabled = !tracy.ENABLED)
gpu_trace_begin :: proc(
	ctx: ^Compute_Context,
	buffer: vulkan.CommandBuffer,
	queue: vulkan.Queue,
	phase: Submission_Phase = .Dense,
	layer: Maybe(int) = nil,
) {
	when tracy.ENABLED {
		trace_begin(ctx, buffer, queue, phase, layer)
	}
}

// gpu_trace_end is immediately before `EndCommandBuffer`, with no open
// conditional block.
@(disabled = !tracy.ENABLED)
gpu_trace_end :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
	when tracy.ENABLED {
		trace_end(ctx, buffer)
	}
}

// gpu_trace_retire tells that the last submission of `buffer` is complete.
// A cached buffer can be submitted again with no new recording.
@(disabled = !tracy.ENABLED)
gpu_trace_retire :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
	when tracy.ENABLED {
		trace_retire(ctx, buffer)
	}
}

// gpu_trace_release tells that the caller frees `buffer`.
@(private, disabled = !tracy.ENABLED)
gpu_trace_release :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
	when tracy.ENABLED {
		trace_release(ctx, buffer)
	}
}

// gpu_trace_prepare is immediately before `QueueSubmit`. A buffer that is
// submitted again has completed. It can find that the device is lost: examine
// submission_status after it.
@(private, disabled = !tracy.ENABLED)
gpu_trace_prepare :: proc(ctx: ^Compute_Context, infos: []vulkan.SubmitInfo) {
	when tracy.ENABLED {
		trace_prepare(ctx, infos)
	}
}

// gpu_trace_submitted is after a successful `QueueSubmit`. `zone` is the CPU
// zone of the submission.
@(private, disabled = !tracy.ENABLED)
gpu_trace_submitted :: proc(ctx: ^Compute_Context, queue: vulkan.Queue, infos: []vulkan.SubmitInfo, zone: tracy.Zone) {
	when tracy.ENABLED {
		trace_submitted(ctx, queue, infos, zone)
	}
}

// gpu_trace_destroy is after the queues are empty and before the device goes.
@(private, disabled = !tracy.ENABLED)
gpu_trace_destroy :: proc(ctx: ^Compute_Context) {
	when tracy.ENABLED {
		trace_destroy(ctx)
	}
}

// gpu_trace_zone_begin is immediately before a dispatch. `command` has the
// kernel name in `profile_name`. In a conditional block it writes the same two
// timestamps and nothing else: no query reset, no barrier and no split of the
// block (see `Command.conditional_depth`).
@(private, disabled = !tracy.ENABLED)
gpu_trace_zone_begin :: proc(command: ^Command, groups: [3]u32 = {}) {
	when tracy.ENABLED {
		trace_dispatch_begin(command, groups)
	}
}

@(private, disabled = !tracy.ENABLED)
gpu_trace_zone_end :: proc(command: ^Command) {
	when tracy.ENABLED {
		trace_dispatch_end(command)
	}
}

// gpu_trace_pipeline records the executable statistics of a compute pipeline.
@(private, disabled = !tracy.ENABLED)
gpu_trace_pipeline :: proc(ctx: ^Compute_Context, pipeline: vulkan.Pipeline, name: string) {
	when tracy.ENABLED {
		trace_pipeline(ctx, pipeline, name)
	}
}

// These hooks are outside a conditional block: before its begin and after its end.
// The trace marks the dispatches of a skipped block. For that, a mapped predicate
// must keep its value until gpu_trace_retire.
@(private, disabled = !tracy.ENABLED)
gpu_trace_conditional_begin :: proc(command: ^Command, predicate: ^Buffer, offset: u64) {
	when tracy.ENABLED {
		trace_conditional_begin(command, predicate, offset)
	}
}

@(private, disabled = !tracy.ENABLED)
gpu_trace_conditional_end :: proc(command: ^Command) {
	when tracy.ENABLED {
		trace_conditional_end(command)
	}
}

// cmd_trace_layer sets the layer of the GPU zones that `command` records after
// it. nil: no layer. Without a call, a zone has the layer of its command buffer,
// and each new recording starts with that layer again.
@(disabled = !tracy.ENABLED)
cmd_trace_layer :: proc(command: ^Command, layer: Maybe(int)) {
	when tracy.ENABLED {
		trace_layer(command, layer)
	}
}

// cmd_trace_phase sets the phase of the GPU zones that `command` records after
// it, for work that the submission phase does not tell. `name` must be static.
// An empty name gives the phase of the submission again, as does a new recording.
@(disabled = !tracy.ENABLED)
cmd_trace_phase :: proc(command: ^Command, name: string) {
	when tracy.ENABLED {
		trace_phase(command, name)
	}
}

// cmd_traced_phase is the name from cmd_trace_phase, for the buffer that continues
// the work of `command`. Empty: none, or the buffer is not traced.
cmd_traced_phase :: #force_inline proc(command: ^Command) -> string {
	when tracy.ENABLED {
		return trace_phase_name(command)
	} else {
		return ""
	}
}

// cmd_traced_dispatches is the number of dispatches in the recording of
// `command` until now. Zero: the buffer is not traced.
cmd_traced_dispatches :: #force_inline proc(command: ^Command) -> u32 {
	when tracy.ENABLED {
		return trace_dispatches(command)
	} else {
		return 0
	}
}

// cmd_describe_dispatch gives the shape of the next dispatch to its GPU zone.
// `bytes` is what the shader reads and writes in its buffers. For matrix kernels
// it is the stored weights only. `ctx` is the number of tokens in the KV cache that
// an attention dispatch reads. Zero: not known. The first call before a dispatch sets a value, a later one only adds.
@(disabled = !tracy.ENABLED)
cmd_describe_dispatch :: proc(command: ^Command, rows: u32 = 0, cols: u32 = 0, batch: u32 = 0, bytes: u64 = 0, ctx: u32 = 0) {
	when tracy.ENABLED {
		trace_describe(command, rows, cols, batch, bytes, ctx)
	}
}

// gpu_zone gives a GPU zone to the raw transfer commands (`CmdCopyBuffer`,
// `CmdUpdateBuffer`, `CmdFillBuffer`) recorded until the end of the scope. Put no
// dispatch in the scope: a dispatch has its own zone. `name` must be static.
// `bytes` is the size of the copy, zero when it is not known.
//
//	{
//		vk.gpu_zone(ctx, buffer, "copy", u64(region.size))
//		vulkan.CmdCopyBuffer(buffer, src, dst, 1, &region)
//	}
@(deferred_in = gpu_zone_end)
gpu_zone :: #force_inline proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer, name: string, bytes: u64 = 0) {
	when tracy.ENABLED {
		trace_transfer_begin(ctx, buffer, scoped_copy_name(name), bytes)
	}
}

@(private)
gpu_zone_end :: #force_inline proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer, name: string, bytes: u64) {
	when tracy.ENABLED {
		trace_transfer_end(ctx, buffer)
	}
}

// The value of a CPU zone: the layer, when there is one.
@(private)
zone_layer :: #force_inline proc "contextless" (layer: Maybe(int)) -> Maybe(u64) {
	index, known := layer.?
	return known ? u64(index) : nil
}

// A moment on the clock of a queue and on the clock of the host.
@(private)
Trace_Clock :: struct {
	ticks: i64,
	// Of time.tick_now. Zero: the clock is not known.
	ns:    i64,
}

// trace_unwrap gives the full tick value of `raw`, a timestamp with `valid_bits`
// that the queue wrote near the host time `ns`. The host time finds the number of
// wraps since `known`, thus the time between the two has no limit. The error of
// `ns` must be less than half a wrap. The first value starts one wrap above
// zero, so that an earlier time is not negative.
@(private)
trace_unwrap :: proc(known: Trace_Clock, ns: i64, raw: u64, valid_bits: u32, period_ns: f64) -> i64 {
	if known.ns == 0 {
		return i64(raw) + (valid_bits < 62 ? 1 << valid_bits : 0)
	}
	expected := known.ticks + i64(f64(ns - known.ns) / period_ns)
	return expected + tick_delta(u64(expected), raw, valid_bits)
}
