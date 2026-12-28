package vk

import "vendor:vulkan"

// The trace hooks of the GPU. They are at each point in the life of a command
// buffer that a GPU profiler must know, and they are empty: a build without a
// profiler has no code for them. A hook must not add a barrier.

// gpu_trace_begin starts the recording of `buffer`, immediately after
// `BeginCommandBuffer`. An earlier recording of the buffer is no longer valid.
gpu_trace_begin :: #force_inline proc "contextless" (
	ctx: ^Compute_Context,
	buffer: vulkan.CommandBuffer,
	queue: vulkan.Queue,
	phase: Submission_Phase = .Dense,
	layer: Maybe(int) = nil,
) {
}

// gpu_trace_end is immediately before `EndCommandBuffer`, with no open
// conditional block.
gpu_trace_end :: #force_inline proc "contextless" (ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
}

// gpu_trace_retire tells that the last submission of `buffer` is complete.
// A cached buffer can be submitted again with no new recording.
gpu_trace_retire :: #force_inline proc "contextless" (ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
}

// gpu_trace_discard tells that the caller will not wait for a result of
// `buffer`. The recording of a cached buffer stays valid after it, and the
// buffer can be submitted later: do not release the queries that it uses.
gpu_trace_discard :: #force_inline proc "contextless" (ctx: ^Compute_Context, buffer: vulkan.CommandBuffer) {
}

// gpu_trace_zone_begin is immediately before a dispatch. `command` has the
// kernel name in `profile_name`. Timestamps, query resets and barriers hang RADV
// on GFX8 while `command.conditional_depth` is positive, and in an indirect
// dispatch with `command.skip_indirect_timestamps`: record nothing there.
// `read_bytes` is the size of the weights that the kernel reads, or zero.
gpu_trace_zone_begin :: #force_inline proc "contextless" (command: ^Command, indirect := false, read_bytes: u64 = 0) {
}

gpu_trace_zone_end :: #force_inline proc "contextless" (command: ^Command, indirect := false) {
}
