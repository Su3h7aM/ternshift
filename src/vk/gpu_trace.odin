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

// gpu_trace_discard tells that the caller will not wait for a result of
// `buffer`. It releases nothing: a cached buffer can be submitted later.
@(disabled = !tracy.ENABLED)
gpu_trace_discard :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
}

// gpu_trace_release tells that the caller frees `buffer`.
@(private, disabled = !tracy.ENABLED)
gpu_trace_release :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
	when tracy.ENABLED {
		trace_release(ctx, buffer)
	}
}

// gpu_trace_prepare is immediately before `QueueSubmit`. A buffer that is
// submitted again has completed.
@(private, disabled = !tracy.ENABLED)
gpu_trace_prepare :: proc(ctx: ^Compute_Context, infos: []vulkan.SubmitInfo) {
	when tracy.ENABLED {
		for info in infos {
			for buffer in info.pCommandBuffers[:info.commandBufferCount] {
				trace_retire(ctx, buffer)
			}
		}
	}
}

// gpu_trace_submitted is after a successful `QueueSubmit`. `zone` is the CPU
// zone of the submission.
@(private, disabled = !tracy.ENABLED)
gpu_trace_submitted :: proc(ctx: ^Compute_Context, infos: []vulkan.SubmitInfo, zone: tracy.Zone) {
	when tracy.ENABLED {
		trace_submitted(ctx, infos, zone)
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
// kernel name in `profile_name`. It records nothing while
// `command.conditional_depth` is positive (one hang was seen on RADV GFX8, the
// cause is not proven), or in an indirect dispatch with
// `command.skip_indirect_timestamps` (the reason is not known and not tested).
@(private, disabled = !tracy.ENABLED)
gpu_trace_zone_begin :: proc(command: ^Command, indirect := false) {
	when tracy.ENABLED {
		trace_dispatch_begin(command, indirect)
	}
}

@(private, disabled = !tracy.ENABLED)
gpu_trace_zone_end :: proc(command: ^Command, indirect := false) {
	when tracy.ENABLED {
		trace_dispatch_end(command, indirect)
	}
}

// One zone holds a complete conditional block. These hooks are outside the
// block: before its begin and after its end.
@(private, disabled = !tracy.ENABLED)
gpu_trace_conditional_begin :: proc(command: ^Command) {
	when tracy.ENABLED {
		trace_conditional_begin(command)
	}
}

@(private, disabled = !tracy.ENABLED)
gpu_trace_conditional_end :: proc(command: ^Command) {
	when tracy.ENABLED {
		trace_conditional_end(command)
	}
}

// gpu_zone gives a GPU zone to the raw transfer commands (`CmdCopyBuffer`,
// `CmdUpdateBuffer`, `CmdFillBuffer`) recorded until the end of the scope. Put no
// dispatch in the scope: a dispatch has its own zone. `name` must be static.
//
//	{
//		vk.gpu_zone(ctx, buffer, "copy")
//		vulkan.CmdCopyBuffer(buffer, src, dst, 1, &region)
//	}
@(deferred_in = gpu_zone_end)
gpu_zone :: #force_inline proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer, name: string) {
	when tracy.ENABLED {
		trace_transfer_begin(ctx, buffer, name)
	}
}

@(private)
gpu_zone_end :: #force_inline proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer, name: string) {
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
