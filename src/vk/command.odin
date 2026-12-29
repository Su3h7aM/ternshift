package vk

import "base:intrinsics"
import "core:fmt"
import "core:os"
import "core:slice"
import "core:time"
import "../tracy"
import "vendor:vulkan"

// MAX_LAYERS_PER_SUBMIT bounds how many transformer/encoder layers a batched,
// prefill, or encoder command buffer should record before slicing.
MAX_LAYERS_PER_SUBMIT :: 4

// A primary command buffer being recorded. One Command is one submission: begin
// it, record work, then either end_and_submit or cancel it.
Command :: struct {
	ctx:    ^Compute_Context,
	buffer: vulkan.CommandBuffer,
	layout: vulkan.PipelineLayout,
	active: bool,
	layer_count: int,
	profile_name: string,
	// Open `cmd_begin_conditional` blocks. Record no query reset and no barrier
	// for a measurement while it is positive: one hang was seen on RADV GFX8 with
	// a reset, a barrier and timestamps inside conditional rendering. Which one
	// caused it is not proven. Only the trace (gpu_trace.odin) writes timestamps
	// there, and nothing else.
	conditional_depth: int,
	// Flight-recorder dispatch summary (populated when ctx.gpu_trace is true).
	trace_dispatches:     u32,
	trace_indirect_count: u32,
	trace_workgroups:     u64,
	trace_first_pipeline: string,
	trace_last_pipeline:  string,
}

// cmd_slice_layers computes a layer-slice size bounded by `preferred` and
// `MAX_LAYERS_PER_SUBMIT`, widening only when needed so `total_layers` fits
// within `max_slices` command buffers.
cmd_slice_layers :: proc(total_layers, preferred, max_slices: int) -> int {
	if total_layers <= 0 || max_slices <= 0 {
		return 1
	}
	cap := min(max(preferred, 1), MAX_LAYERS_PER_SUBMIT)
	minimum := (total_layers + max_slices - 1) / max_slices
	return max(cap, minimum)
}

// cmd_record_layer notes one layer recorded into `command`. A submission with too
// many layers can hang the GPU and the desktop with it. When a submission exceeds
// `cap` (default MAX_LAYERS_PER_SUBMIT), a test build fails the test and a debug
// build prints a warning.
cmd_record_layer :: proc(command: ^Command, cap := MAX_LAYERS_PER_SUBMIT, label := "") {
	if command == nil {
		return
	}
	command.layer_count += 1
	when ODIN_TEST {
		fmt.assertf(cap <= 0 || command.layer_count <= cap, "submit %q exceeded the layer cap (%d > %d)", label, command.layer_count, cap)
	} else when ODIN_DEBUG {
		if cap > 0 && command.layer_count == cap + 1 {
			fmt.eprintfln("vk: submit %q exceeded layer cap (%d > %d)", label, command.layer_count, cap)
		}
	}
}

// submit_guard_begin enables per-submission fence timing on `ctx`.
submit_guard_begin :: proc(ctx: ^Compute_Context) -> Vk_Error {
	if ctx == nil || ctx.device == nil {
		return .Device_Unsupported
	}
	if err := submission_status(ctx); err != .None {
		return err
	}
	submit_guard_end(ctx)
	fence_info := vulkan.FenceCreateInfo{sType = .FENCE_CREATE_INFO}
	fence: vulkan.Fence
	result := vulkan.CreateFence(ctx.device, &fence_info, nil, &fence)
	ctx.last_result = result
	if result != .SUCCESS {
		return .Submit_Failed
	}
	ctx.submit_guard = Submit_Guard{enabled = true, fence = fence}
	return .None
}

// submit_guard_reset clears recorded counters while keeping the guard active.
submit_guard_reset :: proc(ctx: ^Compute_Context) {
	if ctx == nil {
		return
	}
	ctx.submit_guard.submits = 0
	ctx.submit_guard.max_ns = 0
	ctx.submit_guard.max_label = ""
	ctx.submit_guard.submit_start = {}
}

// submit_guard_end disables per-submission timing and frees its fence.
submit_guard_end :: proc(ctx: ^Compute_Context) {
	if ctx == nil {
		return
	}
	if ctx.submit_guard.fence != 0 && ctx.device != nil {
		vulkan.DestroyFence(ctx.device, ctx.submit_guard.fence, nil)
	}
	ctx.submit_guard = {}
}

@(private)
submit_guard_note :: proc(ctx: ^Compute_Context, ns: u64, label: string) {
	ctx.submit_guard.submits += 1
	if ns > ctx.submit_guard.max_ns {
		ctx.submit_guard.max_ns = ns
		ctx.submit_guard.max_label = label
	}
}

// Allocates a one-shot command buffer and starts recording.
cmd_begin :: proc(ctx: ^Compute_Context) -> (command: Command, err: Vk_Error) {
	if err = submission_status(ctx); err != .None {
		return
	}
	allocate_info := vulkan.CommandBufferAllocateInfo {
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = ctx.command_pool,
		level              = .PRIMARY,
		commandBufferCount = 1,
	}
	result := vulkan.AllocateCommandBuffers(ctx.device, &allocate_info, &command.buffer)
	ctx.last_result = result
	if result != .SUCCESS {
		return {}, .Command_Buffer_Create_Failed
	}
	command.ctx = ctx

	begin_info := vulkan.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
		flags = {.ONE_TIME_SUBMIT},
	}
	result = vulkan.BeginCommandBuffer(command.buffer, &begin_info)
	ctx.last_result = result
	if result != .SUCCESS {
		vulkan.FreeCommandBuffers(ctx.device, ctx.command_pool, 1, &command.buffer)
		return {}, .Command_Record_Failed
	}
	command.active = true
	submission_sample_begin(ctx, command.buffer, label = "one-shot")
	gpu_trace_begin(ctx, command.buffer, ctx.queue)
	return command, .None
}

// Binds a compute pipeline and remembers its layout for later push constants
// and descriptor binds.
cmd_bind_pipeline :: proc(command: ^Command, pipeline: ^Compute_Pipeline) {
	vulkan.CmdBindPipeline(command.buffer, .COMPUTE, pipeline.pipeline)
	command.layout = pipeline.layout
	command.profile_name = pipeline.profile_name
}

// Points the pipeline's storage-buffer bindings at `buffers` (binding i gets
// buffers[i]) and binds the descriptor set.
cmd_bind_buffers :: proc(
	command: ^Command,
	set: vulkan.DescriptorSet,
	buffers: []^Buffer,
) -> Vk_Error {
	if err := update_descriptor_buffers(command.ctx, set, buffers); err != .None {
		return err
	}
	descriptor_set := set
	vulkan.CmdBindDescriptorSets(command.buffer, .COMPUTE, command.layout, 0, 1, &descriptor_set, 0, nil)
	return .None
}

cmd_push_descriptor_ranges :: proc(command: ^Command, pipeline: ^Compute_Pipeline, ranges: []Buffer_Range) -> Vk_Error {
	if !pipeline.push_descriptors || command.ctx.cmd_push_descriptor_set == nil {
		return .Device_Unsupported
	}
	if len(ranges) != pipeline.bindings {
		return .Invalid_Binding_Count
	}
	infos: [MAX_PIPELINE_BINDINGS]vulkan.DescriptorBufferInfo
	if err := prepare_descriptor_infos(command.ctx, ranges, infos[:len(ranges)]); err != .None {
		return err
	}
	write := vulkan.WriteDescriptorSet {
		sType           = .WRITE_DESCRIPTOR_SET,
		descriptorCount = u32(len(ranges)),
		descriptorType  = .STORAGE_BUFFER,
		pBufferInfo     = &infos[0],
	}
	command.ctx.cmd_push_descriptor_set(command.buffer, .COMPUTE, pipeline.layout, 0, 1, &write)
	return .None
}

// Uploads `size` bytes of push constants to the bound pipeline's layout.
cmd_push_constants :: proc(command: ^Command, pipeline: ^Compute_Pipeline, data: rawptr, size: u32) {
	ensure(size <= pipeline.push_constant_size, "push constant exceeds the pipeline range")
	vulkan.CmdPushConstants(command.buffer, pipeline.layout, {.COMPUTE}, 0, size, data)
}

// Dispatches `group_count_x * group_count_y * group_count_z` workgroups.
cmd_dispatch :: proc(
	command: ^Command,
	group_count_x: u32,
	group_count_y: u32 = 1,
	group_count_z: u32 = 1,
) {
	if command == nil || !command.active || (command.ctx != nil && submission_status(command.ctx) != .None) {
		return
	}
	gpu_trace_zone_begin(command, {group_count_x, group_count_y, group_count_z})
	marker := gpu_marker_begin(command, {group_count_x, group_count_y, group_count_z})
	vulkan.CmdDispatch(command.buffer, group_count_x, group_count_y, group_count_z)
	gpu_marker_end(command, marker)
	gpu_trace_zone_end(command)
	if command.ctx != nil {
		owner := submission_owner(command.ctx)
		if owner.gpu_trace {
			command.trace_dispatches += 1
			command.trace_workgroups += u64(group_count_x) * u64(group_count_y) * u64(group_count_z)
			if command.trace_first_pipeline == "" {
				command.trace_first_pipeline = command.profile_name
			}
			command.trace_last_pipeline = command.profile_name
		}
		if owner.gpu_sync_dispatches && command.conditional_depth == 0 {
			cmd_barrier_compute(command)
		}
	}
}

cmd_dispatch_indirect :: proc(command: ^Command, arguments: ^Buffer, offset: u64) {
	if command == nil || !command.active || (command.ctx != nil && submission_status(command.ctx) != .None) {
		return
	}
	gpu_trace_zone_begin(command)
	marker := gpu_marker_begin(command)
	vulkan.CmdDispatchIndirect(command.buffer, arguments.handle, vulkan.DeviceSize(arguments.base+offset))
	gpu_marker_end(command, marker)
	gpu_trace_zone_end(command)
	if command.ctx != nil {
		owner := submission_owner(command.ctx)
		if owner.gpu_trace {
			command.trace_dispatches += 1
			command.trace_indirect_count += 1
			if command.trace_first_pipeline == "" {
				command.trace_first_pipeline = command.profile_name
			}
			command.trace_last_pipeline = command.profile_name
		}
		if owner.gpu_sync_dispatches && command.conditional_depth == 0 {
			cmd_barrier_compute(command)
		}
	}
}

cmd_barrier_compute_to_indirect :: proc(command: ^Command) {
	barrier := vulkan.MemoryBarrier {
		sType = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_READ, .SHADER_WRITE, .TRANSFER_WRITE},
		dstAccessMask = {.INDIRECT_COMMAND_READ, .SHADER_READ, .SHADER_WRITE},
	}
	vulkan.CmdPipelineBarrier(
		command.buffer, {.COMPUTE_SHADER, .TRANSFER}, {.DRAW_INDIRECT, .COMPUTE_SHADER},
		{}, 1, &barrier, 0, nil, 0, nil,
	)
}

// Orders shader and host writes before a later conditional-rendering
// predicate read, so a predicate written by an earlier dispatch or by the host
// is visible when `cmd_begin_conditional` evaluates it.
cmd_barrier_to_conditional :: proc(command: ^Command) {
	barrier := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_WRITE, .HOST_WRITE},
		dstAccessMask = {.CONDITIONAL_RENDERING_READ_EXT},
	}
	vulkan.CmdPipelineBarrier(
		command.buffer, {.COMPUTE_SHADER, .HOST}, {.CONDITIONAL_RENDERING_EXT},
		{}, 1, &barrier, 0, nil, 0, nil,
	)
}

// cmd_begin_conditional predicates every following dispatch in this command
// buffer on the 32-bit word at `offset`: a zero word skips them. Transfers and
// barriers still execute. Requires `caps.conditional_rendering` and a buffer
// created with the CONDITIONAL_RENDERING_EXT usage. Vulkan forbids nesting,
// so every begin needs its `cmd_end_conditional` before the next one.
cmd_begin_conditional :: proc(command: ^Command, predicate: ^Buffer, offset: u64) {
	ensure(command.conditional_depth == 0, "conditional rendering is already active")
	gpu_trace_conditional_begin(command, predicate, offset)
	command.conditional_depth += 1
	info := vulkan.ConditionalRenderingBeginInfoEXT {
		sType  = .CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
		buffer = predicate.handle,
		offset = vulkan.DeviceSize(predicate.base+offset),
	}
	vulkan.CmdBeginConditionalRenderingEXT(command.buffer, &info)
}

cmd_end_conditional :: proc(command: ^Command) {
	ensure(command.conditional_depth > 0, "no conditional rendering to end")
	command.conditional_depth -= 1
	vulkan.CmdEndConditionalRenderingEXT(command.buffer)
	gpu_trace_conditional_end(command)
}

// Orders this dispatch's writes before the next dispatch's reads.
cmd_barrier_compute :: proc(command: ^Command) {
	barrier := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_WRITE},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	vulkan.CmdPipelineBarrier(
		command.buffer,
		{.COMPUTE_SHADER},
		{.COMPUTE_SHADER},
		{},
		1,
		&barrier,
		0,
		nil,
		0,
		nil,
	)
}

// Orders shader writes before the next dispatch's reads, scoped to the
// listed buffers. A barrier over buffers the next dispatch does not touch
// only forces the hardware through a full execution/memory fence for them;
// callers that know the producer/consumer pair should name the buffers
// instead of using the global form. Windows (a `Buffer_Range` into a buffer)
// are covered by naming the whole buffer. Nil and zero buffers are skipped;
// an empty list records no barrier.
cmd_barrier_compute_buffers :: proc(command: ^Command, buffers: []^Buffer) {
	cmd_barrier_buffers(
		command, buffers,
		{.SHADER_WRITE}, {.SHADER_READ, .SHADER_WRITE},
		{.COMPUTE_SHADER}, {.COMPUTE_SHADER},
	)
}

// Orders shader/transfer writes to the listed buffers before an indirect
// dispatch (or a shader read) of them, scoped like
// `cmd_barrier_compute_buffers`.
cmd_barrier_compute_to_indirect_buffers :: proc(command: ^Command, buffers: []^Buffer) {
	cmd_barrier_buffers(
		command, buffers,
		{.SHADER_READ, .SHADER_WRITE, .TRANSFER_WRITE}, {.INDIRECT_COMMAND_READ, .SHADER_READ, .SHADER_WRITE},
		{.COMPUTE_SHADER, .TRANSFER}, {.DRAW_INDIRECT, .COMPUTE_SHADER},
	)
}

// Records one pipeline barrier restricted to `buffers` (whole-buffer ranges).
cmd_barrier_buffers :: proc(
	command: ^Command,
	buffers: []^Buffer,
	src_access: vulkan.AccessFlags,
	dst_access: vulkan.AccessFlags,
	src_stage: vulkan.PipelineStageFlags,
	dst_stage: vulkan.PipelineStageFlags,
) {
	barriers: [16]vulkan.BufferMemoryBarrier
	count := 0
	flush := proc(command: ^Command, barriers: []vulkan.BufferMemoryBarrier, count: ^int, src_access, dst_access: vulkan.AccessFlags, src_stage, dst_stage: vulkan.PipelineStageFlags) {
		if count^ == 0 {
			return
		}
		vulkan.CmdPipelineBarrier(
			command.buffer, src_stage, dst_stage,
			{}, 0, nil, u32(count^), raw_data(barriers), 0, nil,
		)
		count^ = 0
	}
	for buffer in buffers {
		if buffer == nil || buffer.handle == 0 {
			continue
		}
		if count == len(barriers) {
			flush(command, barriers[:], &count, src_access, dst_access, src_stage, dst_stage)
		}
		barriers[count] = vulkan.BufferMemoryBarrier{
			sType               = .BUFFER_MEMORY_BARRIER,
			srcAccessMask       = src_access,
			dstAccessMask       = dst_access,
			srcQueueFamilyIndex = vulkan.QUEUE_FAMILY_IGNORED,
			dstQueueFamilyIndex = vulkan.QUEUE_FAMILY_IGNORED,
			buffer              = buffer.handle,
			offset              = 0,
			size                = vulkan.DeviceSize(vulkan.WHOLE_SIZE),
		}
		count += 1
	}
	flush(command, barriers[:], &count, src_access, dst_access, src_stage, dst_stage)
}

// Records a fill of `size` bytes at `offset` with the 32-bit pattern `value`.
// Offset and size must be multiples of four; a size of zero fills through the
// end of the buffer. The fill executes at the transfer stage, so callers order
// it before later reads with a barrier, as zero_buffer does.
cmd_fill_buffer :: proc(
	command: ^Command,
	buffer: ^Buffer,
	offset: u64 = 0,
	size: u64 = 0,
	value: u32 = 0,
) -> Vk_Error {
	ensure(offset%4 == 0 && size%4 == 0, "fill range must be 4-byte aligned")
	if offset > buffer.size || size > buffer.size - offset {
		return .Buffer_Too_Small
	}
	if offset == buffer.size {
		return .None
	}
	fill_size := vulkan.DeviceSize(buffer.size-offset)
	if size != 0 {
		fill_size = vulkan.DeviceSize(size)
	}
	gpu_zone(command.ctx, command.buffer, "fill", u64(fill_size))
	vulkan.CmdFillBuffer(command.buffer, buffer.handle, vulkan.DeviceSize(buffer.base+offset), fill_size, value)
	return .None
}

// Ends recording, submits to the compute queue and releases the command buffer
// once the submission is safe to retire.
cmd_end_and_submit :: proc(command: ^Command) -> Vk_Error {
	if !command.active || command.conditional_depth != 0 {
		return .Command_Record_Failed
	}
	ctx := command.ctx
	if err := submission_status(ctx); err != .None {
		command.active = false
		return err
	}
	submission_sample_end(ctx, command.buffer)
	gpu_trace_end(ctx, command.buffer)
	result := vulkan.EndCommandBuffer(command.buffer)
	ctx.last_result = result
	command.active = false
	defer submission_sample_release(ctx, command.buffer)
	if result != .SUCCESS {
		vulkan.FreeCommandBuffers(ctx.device, ctx.command_pool, 1, &command.buffer)
		return .Command_Record_Failed
	}
	trace_seq := trace_record_submit(
		ctx, "oneshot", nil, nil,
		command.trace_dispatches, command.trace_indirect_count, command.trace_workgroups,
		command.trace_first_pipeline, command.trace_last_pipeline, 0,
	)
	err := submit_and_wait(ctx, command.buffer, ctx.queue)
	if err == .None {
		trace_retire_submit(ctx, trace_seq)
	}
	if !submission_wait_failed(ctx) {
		vulkan.FreeCommandBuffers(ctx.device, ctx.command_pool, 1, &command.buffer)
	}
	return err
}

// Abandons a recording without submitting it, releasing the command buffer.
cmd_cancel :: proc(command: ^Command) {
	if command == nil || !command.active {
		return
	}
	submission_sample_release(command.ctx, command.buffer)
	vulkan.FreeCommandBuffers(
		command.ctx.device,
		command.ctx.command_pool,
		1,
		&command.buffer,
	)
	command.active = false
}

Submission_Phase :: enum {
	Dense,
	Experts,
	SDMA,
	Split,
	MTP,
	Promotion,
	Route,
	Prefill_Dense,
	Prefill_Experts,
}

@(private)
submission_phase_labels := [Submission_Phase]string{
	.Dense = "dense",
	.Experts = "experts",
	.SDMA = "SDMA",
	.Split = "split",
	.MTP = "MTP",
	.Promotion = "promotion",
	.Route = "route",
	.Prefill_Dense = "prefill-dense",
	.Prefill_Experts = "prefill-experts",
}

submission_phase_label :: proc(phase: Submission_Phase) -> string {
	return submission_phase_labels[phase]
}

// Command_Resources is a command buffer and the fence that guards it, owned by
// a caller that submits many command buffers in the same shape. The decode
// loops keep one set per submission slot and reset them per use, so a token
// does not allocate and free a command buffer and a fence for every submit.
// `reuse_count` counts the recordings, which lets a test prove the same objects
// were handed back instead of fresh ones.
Command_Resources :: struct {
	timing: ^Submission_Sample,
	layer: Maybe(int),
	phase: Submission_Phase,
	buffer:      vulkan.CommandBuffer,
	fence:       vulkan.Fence,
	in_flight:   bool,
	reuse_count: u64,
	trace_seq:            u64,
	lead_trace_seq:       u64,
	trace_dispatches:     u32,
	trace_indirect_count: u32,
	trace_workgroups:     u64,
	trace_first_pipeline: string,
	trace_last_pipeline:  string,
}

// create_command_resources allocates the reusable buffer and fence once. It is
// a no-op on a set that already owns them.
create_command_resources :: proc(
	ctx: ^Compute_Context,
	resources: ^Command_Resources,
) -> Vk_Error {
	if ctx == nil || resources == nil {
		return .Command_Buffer_Create_Failed
	}
	if err := submission_status(ctx); err != .None {
		return err
	}
	if resources.buffer == nil {
		allocate_info := vulkan.CommandBufferAllocateInfo {
			sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
			commandPool        = ctx.command_pool,
			level              = .PRIMARY,
			commandBufferCount = 1,
		}
		result := vulkan.AllocateCommandBuffers(ctx.device, &allocate_info, &resources.buffer)
		ctx.last_result = result
		if result != .SUCCESS {
			return .Command_Buffer_Create_Failed
		}
	}
	if resources.fence == 0 {
		fence_info := vulkan.FenceCreateInfo {
			sType = .FENCE_CREATE_INFO,
		}
		result := vulkan.CreateFence(ctx.device, &fence_info, nil, &resources.fence)
		ctx.last_result = result
		if result != .SUCCESS {
			return .Submit_Failed
		}
	}
	return .None
}

// Releases a reusable set after its last submission retires. A failed wait
// leaves the set owned by the caller. Safe on a zero set.
destroy_command_resources :: proc(ctx: ^Compute_Context, resources: ^Command_Resources) -> Vk_Error {
	if ctx == nil || resources == nil {
		return .None
	}
	if submission_wait_failed(ctx) {
		return submission_status(ctx)
	}
	if err := cmd_wait_reuse(ctx, resources); err != .None && err != .Device_Lost {
		return err
	}
	if resources.buffer != nil {
		submission_sample_release(ctx, resources.buffer)
		vulkan.FreeCommandBuffers(ctx.device, ctx.command_pool, 1, &resources.buffer)
	}
	if resources.fence != 0 {
		trace_clear_fence(ctx, resources.fence)
		vulkan.DestroyFence(ctx.device, resources.fence, nil)
	}
	resources^ = {}
	return .None
}

// cmd_begin_reuse waits for any outstanding submission before resetting the
// reusable buffer and starting a new recording.
cmd_begin_reuse :: proc(
	ctx: ^Compute_Context,
	resources: ^Command_Resources,
) -> (command: Command, err: Vk_Error) {
	if ctx == nil || resources == nil {
		return {}, .Command_Record_Failed
	}
	if err = submission_status(ctx); err != .None {
		return
	}
	if err = cmd_wait_reuse(ctx, resources); err != .None {
		return {}, err
	}
	if err = create_command_resources(ctx, resources); err != .None {
		return {}, err
	}
	result := vulkan.ResetCommandBuffer(resources.buffer, {})
	ctx.last_result = result
	if result != .SUCCESS {
		return {}, .Command_Record_Failed
	}
	// No ONE_TIME_SUBMIT: the buffer is re-recorded on every use, so the flag
	// would only make the driver drop the state it could reuse.
	begin_info := vulkan.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
	}
	result = vulkan.BeginCommandBuffer(resources.buffer, &begin_info)
	ctx.last_result = result
	if result != .SUCCESS {
		return {}, .Command_Record_Failed
	}
	resources.reuse_count += 1
	command.ctx = ctx
	command.buffer = resources.buffer
	command.active = true
	command.conditional_depth = 0
	submission_sample_begin(ctx, command.buffer, resources.phase, resources.layer)
	gpu_trace_begin(ctx, command.buffer, ctx.queue, resources.phase, resources.layer)
	if sample := resources.timing; sample != nil {
		cmd_begin_submission_sample(&command, sample)
	}
	return command, .None
}

// cmd_end_and_submit_reuse ends a recording and queues it on the compute queue
// behind the set's reused fence, without waiting. The caller observes it with
// `cmd_wait_reuse`.
cmd_end_and_submit_reuse :: proc(
	ctx: ^Compute_Context,
	command: ^Command,
	resources: ^Command_Resources,
) -> Vk_Error {
	if err := cmd_end_reuse(ctx, command, resources); err != .None {
		return err
	}
	return cmd_submit_reuse(ctx, resources)
}

// cmd_end_and_submit_reuse_sync ends a recording and submits it on the compute
// queue with optional timeline semaphore wait and signal points.
cmd_end_and_submit_reuse_sync :: proc(
	ctx: ^Compute_Context,
	command: ^Command,
	resources: ^Command_Resources,
	wait_semaphore: vulkan.Semaphore = 0,
	wait_value: u64 = 0,
	signal_semaphore: vulkan.Semaphore = 0,
	signal_value: u64 = 0,
) -> Vk_Error {
	if err := cmd_end_reuse(ctx, command, resources); err != .None {
		return err
	}
	return cmd_submit_reuse_sync(ctx, resources, wait_semaphore, wait_value, signal_semaphore, signal_value)
}

cmd_end_reuse :: proc(ctx: ^Compute_Context, command: ^Command, resources: ^Command_Resources) -> Vk_Error {
	if ctx == nil || command == nil || resources == nil || !command.active || command.conditional_depth != 0 ||
	   resources.fence == 0 || resources.in_flight || command.buffer != resources.buffer {
		return .Command_Record_Failed
	}
	if err := submission_status(ctx); err != .None {
		return err
	}
	if sample := resources.timing; sample != nil {
		cmd_end_submission_sample(command, sample)
	}
	submission_sample_end(ctx, command.buffer)
	gpu_trace_end(ctx, command.buffer)
	result := vulkan.EndCommandBuffer(command.buffer)
	ctx.last_result = result
	command.active = false
	if result != .SUCCESS {
		return .Command_Record_Failed
	}
	resources.trace_dispatches = command.trace_dispatches
	resources.trace_indirect_count = command.trace_indirect_count
	resources.trace_workgroups = command.trace_workgroups
	resources.trace_first_pipeline = command.trace_first_pipeline
	resources.trace_last_pipeline = command.trace_last_pipeline
	return .None
}

@(private)
should_sync_submit :: proc(ctx: ^Compute_Context, phase: Submission_Phase) -> bool {
	owner := submission_owner(ctx)
	return owner.gpu_sync_submits ||
		(owner.gpu_sync_prefill && (phase == .Split || phase == .Prefill_Dense || phase == .Prefill_Experts))
}

cmd_submit_reuse :: proc(
	ctx: ^Compute_Context,
	resources: ^Command_Resources,
	lead: ^Command_Resources = nil,
	ready: vulkan.Semaphore = 0,
	ready_value: u64 = 0,
) -> Vk_Error {
	if ctx == nil || resources == nil || resources.buffer == nil || resources.fence == 0 ||
	   resources.in_flight || (lead != nil && (lead.buffer == nil || lead.in_flight || ready == 0)) {
		return .Command_Record_Failed
	}
	if err := submission_status(ctx); err != .None {
		return err
	}
	result := vulkan.ResetFences(ctx.device, 1, &resources.fence)
	if result != .SUCCESS {
		if result == .ERROR_DEVICE_LOST || result == .TIMEOUT {
			log_submission_failure(ctx, result, submission_phase_label(resources.phase), resources.layer, resources.phase)
		}
		return submission_error(ctx, result)
	}
	submissions := [2]vulkan.SubmitInfo {
		{sType = .SUBMIT_INFO, commandBufferCount = 1, pCommandBuffers = &resources.buffer},
		{},
	}
	count := 1
	signal_value := ready_value
	signal_semaphore := ready
	timeline := vulkan.TimelineSemaphoreSubmitInfo {
		sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO,
		signalSemaphoreValueCount = 1,
		pSignalSemaphoreValues = &signal_value,
	}
	if lead != nil {
		submissions[1] = submissions[0]
		submissions[0].pNext = &timeline
		submissions[0].pCommandBuffers = &lead.buffer
		submissions[0].signalSemaphoreCount = 1
		submissions[0].pSignalSemaphores = &signal_semaphore
		count = 2
	}
	result = queue_submit_batch(ctx, ctx.queue, submissions[:count], resources.fence)
	ctx.last_result = result
	if result != .SUCCESS {
		if result == .ERROR_DEVICE_LOST || result == .TIMEOUT {
			log_submission_failure(ctx, result, submission_phase_label(resources.phase), resources.layer, resources.phase)
		}
		return submission_error(ctx, result)
	}
	resources.in_flight = true
	resources.lead_trace_seq = 0
	if lead != nil {
		lead.trace_seq = trace_record_submit(
			ctx, submission_phase_label(lead.phase), lead.phase, lead.layer,
			lead.trace_dispatches, lead.trace_indirect_count, lead.trace_workgroups,
			lead.trace_first_pipeline, lead.trace_last_pipeline, 0,
		)
		resources.lead_trace_seq = lead.trace_seq
	}
	resources.trace_seq = trace_record_submit(
		ctx, submission_phase_label(resources.phase), resources.phase, resources.layer,
		resources.trace_dispatches, resources.trace_indirect_count, resources.trace_workgroups,
		resources.trace_first_pipeline, resources.trace_last_pipeline, resources.fence,
	)
	if should_sync_submit(ctx, resources.phase) {
		return cmd_wait_reuse(ctx, resources)
	}
	return .None
}

// cmd_submit_reuse_chain queues `buffers` in order as one batch on the compute
// queue behind `last`'s fence. Only `last` is marked in flight; every buffer
// in the chain completes no later than it, so `cmd_wait_reuse(last)` covers
// the whole chain.
cmd_submit_reuse_chain :: proc(
	ctx: ^Compute_Context,
	buffers: []vulkan.CommandBuffer,
	last: ^Command_Resources,
) -> Vk_Error {
	if ctx == nil || last == nil || last.buffer == nil || last.fence == 0 || last.in_flight ||
	   len(buffers) == 0 || buffers[len(buffers)-1] != last.buffer {
		return .Command_Record_Failed
	}
	for buffer in buffers {
		if buffer == nil {
			return .Command_Record_Failed
		}
	}
	if err := submission_status(ctx); err != .None {
		return err
	}
	result := vulkan.ResetFences(ctx.device, 1, &last.fence)
	if result != .SUCCESS {
		if result == .ERROR_DEVICE_LOST || result == .TIMEOUT {
			log_submission_failure(ctx, result, submission_phase_label(last.phase), last.layer, last.phase)
		}
		return submission_error(ctx, result)
	}
	submission := [1]vulkan.SubmitInfo {
		{sType = .SUBMIT_INFO, commandBufferCount = u32(len(buffers)), pCommandBuffers = raw_data(buffers)},
	}
	result = queue_submit_batch(ctx, ctx.queue, submission[:], last.fence)
	ctx.last_result = result
	if result != .SUCCESS {
		if result == .ERROR_DEVICE_LOST || result == .TIMEOUT {
			log_submission_failure(ctx, result, submission_phase_label(last.phase), last.layer, last.phase)
		}
		return submission_error(ctx, result)
	}
	last.in_flight = true
	last.trace_seq = trace_record_submit(
		ctx, submission_phase_label(last.phase), last.phase, last.layer,
		last.trace_dispatches, last.trace_indirect_count, last.trace_workgroups,
		last.trace_first_pipeline, last.trace_last_pipeline, last.fence,
	)
	if should_sync_submit(ctx, last.phase) {
		return cmd_wait_reuse(ctx, last)
	}
	return .None
}

// cmd_submit_chain_wait queues `buffers` in order as one compute submission
// behind `fence` and waits for the whole chain. The caller records and ends the
// command buffers and owns `fence`; the fence is reset before submitting and
// after a successful wait.
cmd_submit_chain_wait :: proc(
	ctx: ^Compute_Context,
	buffers: []vulkan.CommandBuffer,
	fence: ^vulkan.Fence,
	label := "compute chain",
) -> Vk_Error {
	if ctx == nil || fence == nil || fence^ == 0 || len(buffers) == 0 {
		return .Command_Record_Failed
	}
	for buffer in buffers {
		if buffer == nil {
			return .Command_Record_Failed
		}
	}
	if err := submission_status(ctx); err != .None {
		return err
	}
	result := vulkan.ResetFences(ctx.device, 1, fence)
	ctx.last_result = result
	if result != .SUCCESS {
		if result == .ERROR_DEVICE_LOST || result == .TIMEOUT {
			log_submission_failure(ctx, result, label, nil, nil)
		}
		return submission_error(ctx, result)
	}
	// Queue each slice as its own short submission. The final slice carries the
	// fence, so one wait covers the ordered chain while the GPU scheduler sees
	// small jobs instead of one long submission. When submit_guard is enabled,
	// each slice is waited and timed individually to measure its real GPU cost.
	if ctx.submit_guard.enabled && ctx.submit_guard.fence != 0 {
		ctx.submit_guard.in_chain = true
		defer ctx.submit_guard.in_chain = false
		guard_fence := ctx.submit_guard.fence
		for index in 0 ..< len(buffers) {
			submitted := buffers[index]
			submission := [1]vulkan.SubmitInfo {
				{sType = .SUBMIT_INFO, commandBufferCount = 1, pCommandBuffers = &submitted},
			}
			result = vulkan.ResetFences(ctx.device, 1, &guard_fence)
			ctx.last_result = result
			if result != .SUCCESS {
				if result == .ERROR_DEVICE_LOST || result == .TIMEOUT {
					log_submission_failure(ctx, result, label, nil, nil)
				}
				return submission_error(ctx, result)
			}
			started := time.tick_now()
			result = queue_submit_batch(ctx, ctx.queue, submission[:], guard_fence)
			ctx.last_result = result
			if result != .SUCCESS {
				if result == .ERROR_DEVICE_LOST || result == .TIMEOUT {
					log_submission_failure(ctx, result, label, nil, nil)
				}
				return submission_error(ctx, result)
			}
			err := wait_for_submission(ctx, &guard_fence, label)
			elapsed := u64(time.duration_nanoseconds(time.tick_since(started)))
			submit_guard_note(ctx, elapsed, label)
			if err != .None {
				return err
			}
			result = vulkan.ResetFences(ctx.device, 1, &guard_fence)
			ctx.last_result = result
			if result != .SUCCESS {
				if result == .ERROR_DEVICE_LOST || result == .TIMEOUT {
					log_submission_failure(ctx, result, label, nil, nil)
				}
				return submission_error(ctx, result)
			}
		}
		return .None
	}
	for index in 0 ..< len(buffers) {
		submitted := buffers[index]
		submission := [1]vulkan.SubmitInfo {
			{sType = .SUBMIT_INFO, commandBufferCount = 1, pCommandBuffers = &submitted},
		}
		last := index == len(buffers) - 1
		result = queue_submit_batch(ctx, ctx.queue, submission[:], last ? fence^ : 0)
		ctx.last_result = result
		if result != .SUCCESS {
			if result == .ERROR_DEVICE_LOST || result == .TIMEOUT {
				log_submission_failure(ctx, result, label, nil, nil)
			}
			return submission_error(ctx, result)
		}
	}
	err := wait_for_submission(ctx, fence, label)
	if err == .None {
		result = vulkan.ResetFences(ctx.device, 1, fence)
		ctx.last_result = result
		if result != .SUCCESS {
			if result == .ERROR_DEVICE_LOST || result == .TIMEOUT {
				log_submission_failure(ctx, result, label, nil, nil)
			}
			return submission_error(ctx, result)
		}
	}
	return err
}

// cmd_submit_reuse_sync submits a recorded command buffer on the compute queue
// with optional timeline semaphore wait and signal points. Wait-stage covers
// compute and transfer so cross-queue uploads become visible before shaders or
// buffer copies read them.
cmd_submit_reuse_sync :: proc(
	ctx: ^Compute_Context,
	resources: ^Command_Resources,
	wait_semaphore: vulkan.Semaphore = 0,
	wait_value: u64 = 0,
	signal_semaphore: vulkan.Semaphore = 0,
	signal_value: u64 = 0,
) -> Vk_Error {
	if wait_semaphore == 0 && signal_semaphore == 0 {
		return cmd_submit_reuse(ctx, resources)
	}
	if ctx == nil || resources == nil || resources.buffer == nil || resources.fence == 0 ||
	   resources.in_flight || !ctx.caps.timeline_semaphore {
		return .Command_Record_Failed
	}
	if err := submission_status(ctx); err != .None {
		return err
	}
	result := vulkan.ResetFences(ctx.device, 1, &resources.fence)
	if result != .SUCCESS {
		if result == .ERROR_DEVICE_LOST || result == .TIMEOUT {
			log_submission_failure(ctx, result, submission_phase_label(resources.phase), resources.layer, resources.phase)
		}
		return submission_error(ctx, result)
	}
	wait_sem := wait_semaphore
	wait_val := wait_value
	signal_sem := signal_semaphore
	signal_val := signal_value
	wait_stage: vulkan.PipelineStageFlags = {.COMPUTE_SHADER, .TRANSFER, .DRAW_INDIRECT}
	timeline := vulkan.TimelineSemaphoreSubmitInfo {
		sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO,
		waitSemaphoreValueCount = wait_sem != 0 ? 1 : 0,
		pWaitSemaphoreValues = wait_sem != 0 ? &wait_val : nil,
		signalSemaphoreValueCount = signal_sem != 0 ? 1 : 0,
		pSignalSemaphoreValues = signal_sem != 0 ? &signal_val : nil,
	}
	info := vulkan.SubmitInfo {
		sType = .SUBMIT_INFO,
		pNext = &timeline,
		waitSemaphoreCount = wait_sem != 0 ? 1 : 0,
		pWaitSemaphores = wait_sem != 0 ? &wait_sem : nil,
		pWaitDstStageMask = wait_sem != 0 ? &wait_stage : nil,
		commandBufferCount = 1,
		pCommandBuffers = &resources.buffer,
		signalSemaphoreCount = signal_sem != 0 ? 1 : 0,
		pSignalSemaphores = signal_sem != 0 ? &signal_sem : nil,
	}
	infos := [1]vulkan.SubmitInfo{info}
	result = queue_submit_batch(ctx, ctx.queue, infos[:], resources.fence)
	ctx.last_result = result
	if result != .SUCCESS {
		if result == .ERROR_DEVICE_LOST || result == .TIMEOUT {
			log_submission_failure(ctx, result, submission_phase_label(resources.phase), resources.layer, resources.phase)
		}
		return submission_error(ctx, result)
	}
	resources.in_flight = true
	resources.trace_seq = trace_record_submit(
		ctx, submission_phase_label(resources.phase), resources.phase, resources.layer,
		resources.trace_dispatches, resources.trace_indirect_count, resources.trace_workgroups,
		resources.trace_first_pipeline, resources.trace_last_pipeline, resources.fence,
	)
	if should_sync_submit(ctx, resources.phase) {
		return cmd_wait_reuse(ctx, resources)
	}
	return .None
}

create_timeline_semaphore :: proc(ctx: ^Compute_Context) -> (semaphore: vulkan.Semaphore, err: Vk_Error) {
	if err = submission_status(ctx); err != .None {
		return
	}
	info := vulkan.SemaphoreTypeCreateInfo {
		sType = .SEMAPHORE_TYPE_CREATE_INFO,
		semaphoreType = .TIMELINE,
	}
	create_info := vulkan.SemaphoreCreateInfo {
		sType = .SEMAPHORE_CREATE_INFO,
		pNext = &info,
	}
	result := vulkan.CreateSemaphore(ctx.device, &create_info, nil, &semaphore)
	if result != .SUCCESS {
		return 0, submission_error(ctx, result)
	}
	return semaphore, .None
}

wait_timeline_semaphore :: proc(
	ctx: ^Compute_Context,
	semaphore: vulkan.Semaphore,
	value: u64,
	label: string = "timeline semaphore",
	layer: Maybe(int) = nil,
	spin_ns: u64 = 0,
) -> Vk_Error {
	if err := submission_status(ctx); err != .None {
		return err
	}
	tracy.zone("gpu.wait", zone_layer(layer))
	// A short poll first: for sub-millisecond waits the kernel wake-up of a
	// blocking wait is a large share of the round trip. Past `spin_ns` the
	// wait blocks as usual, so a long or hung submission costs no CPU.
	if spin_ns > 0 {
		start := time.tick_now()
		for {
			counter: u64
			if vulkan.GetSemaphoreCounterValue(ctx.device, semaphore, &counter) != .SUCCESS {
				break
			}
			if counter >= value {
				return .None
			}
			if u64(time.tick_since(start)) >= spin_ns {
				break
			}
			intrinsics.cpu_relax()
		}
	}
	wait_semaphore := semaphore
	wait_value := value
	info := vulkan.SemaphoreWaitInfo {
		sType = .SEMAPHORE_WAIT_INFO,
		semaphoreCount = 1,
		pSemaphores = &wait_semaphore,
		pValues = &wait_value,
	}
	timeout := submit_policy(submission_owner(ctx).low_priority).watchdog_ns
	result := vulkan.WaitSemaphores(ctx.device, &info, timeout)
	return submission_wait_result(ctx, result, label, layer)
}

// Waits up to the policy watchdog for the set's last submission. On timeout or a
// failed wait the caller retains the slot and all resources it references.
cmd_wait_reuse :: proc(ctx: ^Compute_Context, resources: ^Command_Resources) -> Vk_Error {
	if ctx == nil || resources == nil || !resources.in_flight {
		return .None
	}
	label := submission_phase_label(resources.phase)
	err := wait_for_submission(ctx, &resources.fence, label, resources.layer, resources.timing, resources.phase)
	if err == .None {
		trace_retire_submit(ctx, resources.trace_seq)
		if resources.lead_trace_seq != 0 {
			trace_retire_submit(ctx, resources.lead_trace_seq)
			resources.lead_trace_seq = 0
		}
		submission_sample_retire(ctx, resources.buffer)
		gpu_trace_retire(ctx, resources.buffer)
	}
	if err == .None || err == .Device_Lost {
		resources.in_flight = false
	}
	return err
}

// cmd_mark_retired marks a command slot whose submission was retired by a
// later fence on the same queue as no longer in flight, retiring its flight
// recorder entry.
cmd_mark_retired :: proc(ctx: ^Compute_Context, resources: ^Command_Resources) {
	if ctx == nil || resources == nil {
		return
	}
	resources.in_flight = false
	trace_retire_submit(ctx, resources.trace_seq)
	if resources.lead_trace_seq != 0 {
		trace_retire_submit(ctx, resources.lead_trace_seq)
		resources.lead_trace_seq = 0
	}
	submission_sample_retire(ctx, resources.buffer)
	gpu_trace_retire(ctx, resources.buffer)
}

// cmd_abandon_reuse ends a recording that will not be submitted so the buffer
// stays reusable. It never frees the buffer.
cmd_abandon_reuse :: proc(command: ^Command) {
	if command == nil || !command.active {
		return
	}
	cmd_close_conditional(command)
	vulkan.EndCommandBuffer(command.buffer)
	command.active = false
}

// cmd_close_conditional ends a conditional block an error path left open, so
// the buffer can be ended validly.
@(private)
cmd_close_conditional :: proc(command: ^Command) {
	if command.conditional_depth > 0 {
		vulkan.CmdEndConditionalRenderingEXT(command.buffer)
		command.conditional_depth = 0
	}
}

// GPU timestamp query pool used to time kernels.
Timestamp_Queries :: struct {
	pool:       vulkan.QueryPool,
	count:      u32,
	// False when the compute queue reports no timestamp support; reads then
	// return zero rather than lying.
	valid:      bool,
	// True when the pool has already been reset on the host and can be written
	// without recording vkCmdResetQueryPool.
	host_reset: bool,
}

@(private)
host_query_reset_enabled :: proc(ctx: ^Compute_Context) -> bool {
	return ctx != nil && ctx.caps.host_query_reset && vulkan.ResetQueryPool != nil
}

// Accumulates completed GPU timestamp samples through a reusable command slot.
Submission_Sample :: struct {
	queries: Timestamp_Queries,
	duration: Submission_Duration,
	// Query of the last timestamp. Zero selects query 1.
	last_query: u32,
}

cmd_begin_submission_sample :: proc(command: ^Command, sample: ^Submission_Sample) {
	if sample.queries.valid && command.conditional_depth == 0 {
		if !(command.ctx != nil && host_query_reset_enabled(command.ctx) && sample.queries.host_reset) {
			cmd_reset_timestamps(command, &sample.queries)
		}
		sample.queries.host_reset = false
		vulkan.CmdWriteTimestamp(command.buffer, {.TOP_OF_PIPE}, sample.queries.pool, 0)
	}
}

cmd_end_submission_sample :: proc(command: ^Command, sample: ^Submission_Sample) {
	if sample.queries.valid {
		cmd_write_timestamp(command, &sample.queries, max(sample.last_query, 1))
	}
}

@(private)
collect_submission_sample :: proc(
	ctx: ^Compute_Context,
	sample: ^Submission_Sample,
	valid_bits: u32,
	reset := true,
) -> (ticks: [2]u64, ok: bool) {
	if !sample.queries.valid {
		return
	}
	last := max(sample.last_query, 1)
	result := vulkan.GetQueryPoolResults(
		ctx.device, sample.queries.pool, 0, last == 1 ? 2 : 1, size_of(ticks), &ticks[0], size_of(u64), {._64},
	)
	if last > 1 && result == .SUCCESS {
		result = vulkan.GetQueryPoolResults(
			ctx.device, sample.queries.pool, last, 1, size_of(u64), &ticks[1], size_of(u64), {._64},
		)
	}
	if result == .ERROR_DEVICE_LOST {
		submission_error(ctx, result)
	}
	if reset && host_query_reset_enabled(ctx) && submission_status(ctx) == .None && sample.queries.pool != 0 {
		vulkan.ResetQueryPool(ctx.device, sample.queries.pool, 0, sample.queries.count)
		sample.queries.host_reset = true
	}
	if result != .SUCCESS {
		return
	}
	duration := timestamp_delta(ticks[0], ticks[1], valid_bits)
	duration_ns := ticks_to_ns(ctx, duration)
	sample.duration.gpu_ns += duration_ns
	sample.duration.submissions += 1
	sample.duration.max_gpu_ns = max(sample.duration.max_gpu_ns, duration_ns)
	submission_owner(ctx).last_submission_ns = duration_ns
	return ticks, true
}

// Creates a timestamp query pool when the selected queue supports timestamps.
create_timestamp_queries :: proc(
	ctx: ^Compute_Context,
	count: u32,
	transfer: bool = false,
) -> (queries: Timestamp_Queries, err: Vk_Error) {
	if count == 0 {
		return {}, .Invalid_Query_Count
	}
	queries.count = count
	if !(transfer ? ctx.transfer_timestamp_bits > 0 : ctx.caps.timestamp_supported) {
		return queries, .None
	}
	pool_info := vulkan.QueryPoolCreateInfo {
		sType      = .QUERY_POOL_CREATE_INFO,
		queryType  = .TIMESTAMP,
		queryCount = count,
	}
	result := vulkan.CreateQueryPool(ctx.device, &pool_info, nil, &queries.pool)
	ctx.last_result = result
	if result == .ERROR_DEVICE_LOST {
		return {}, submission_error(ctx, result)
	}
	if result != .SUCCESS {
		return {}, .Query_Pool_Create_Failed
	}
	if host_query_reset_enabled(ctx) {
		vulkan.ResetQueryPool(ctx.device, queries.pool, 0, count)
		queries.host_reset = true
	}
	queries.valid = true
	return queries, .None
}

// Destroys a timestamp query pool.
destroy_timestamp_queries :: proc(ctx: ^Compute_Context, queries: ^Timestamp_Queries) {
	if queries == nil || submission_wait_failed(ctx) {
		return
	}
	if queries.pool != 0 {
		vulkan.DestroyQueryPool(ctx.device, queries.pool, nil)
	}
	queries^ = {}
}

// Resets every slot so the pool can be recorded into again.
cmd_reset_timestamps :: proc(command: ^Command, queries: ^Timestamp_Queries) {
	if queries.valid && command.conditional_depth == 0 {
		if command.ctx != nil && host_query_reset_enabled(command.ctx) && queries.host_reset {
			return
		}
		vulkan.CmdResetQueryPool(command.buffer, queries.pool, 0, queries.count)
		queries.host_reset = false
	}
}

// Writes timestamp `index`, measuring when everything recorded so far has
// completed. Call once before and once after a dispatch for a kernel timing.
// Inside a conditional block it records nothing and the query stays unwritten.
cmd_write_timestamp :: proc(command: ^Command, queries: ^Timestamp_Queries, index: u32) {
	ensure(index < queries.count, "timestamp index out of range")
	if queries.valid && command.conditional_depth == 0 {
		queries.host_reset = false
		vulkan.CmdWriteTimestamp(command.buffer, {.BOTTOM_OF_PIPE}, queries.pool, index)
	}
}

// Reads one timestamp in GPU ticks. Returns zero when the queue cannot timestamp.
read_timestamp :: proc(
	ctx: ^Compute_Context,
	queries: Timestamp_Queries,
	index: u32,
) -> (ticks: u64, err: Vk_Error) {
	if !queries.valid {
		return 0, .None
	}
	ensure(index < queries.count, "timestamp index out of range")
	result := vulkan.GetQueryPoolResults(
		ctx.device,
		queries.pool,
		index,
		1,
		size_of(u64),
		&ticks,
		size_of(u64),
		{._64},
	)
	ctx.last_result = result
	if result == .ERROR_DEVICE_LOST {
		return 0, submission_error(ctx, result)
	}
	if result != .SUCCESS {
		return 0, .Query_Read_Failed
	}
	return ticks, .None
}

// Returns the nanoseconds between two timestamps, using the device's
// `timestamp_period_ns`.
elapsed_ns :: proc(
	ctx: ^Compute_Context,
	queries: Timestamp_Queries,
	begin_index: u32,
	end_index: u32,
) -> (nanoseconds: u64, err: Vk_Error) {
	begin_ticks, begin_err := read_timestamp(ctx, queries, begin_index)
	if begin_err != .None {
		return 0, begin_err
	}
	end_ticks, end_err := read_timestamp(ctx, queries, end_index)
	if end_err != .None {
		return 0, end_err
	}
	if !queries.valid {
		return 0, .None
	}
	ticks := timestamp_delta(begin_ticks, end_ticks, ctx.caps.timestamp_valid_bits)
	return u64(f64(ticks) * f64(ctx.timestamp_period_ns)), .None
}

@(private)
timestamp_delta :: proc(begin_ticks, end_ticks: u64, valid_bits: u32) -> u64 {
	if valid_bits == 0 {
		return 0
	}
	return (end_ticks - begin_ticks) & (~u64(0) >> (64 - valid_bits))
}

@(private)
tick_delta :: proc(start, end: u64, valid_bits: u32) -> i64 {
	shift := 64 - valid_bits
	return i64((end - start) << shift) >> shift
}

@(private)
ticks_to_ns :: proc(ctx: ^Compute_Context, ticks: u64) -> u64 {
	return u64(f64(ticks) * f64(ctx.timestamp_period_ns))
}

// submission_error records a failed result on the context that owns the queue. A
// device loss stays there: `submission_status` then refuses all later work.
// Every call that can return ERROR_DEVICE_LOST reports it here.
@(private)
submission_error :: proc(ctx: ^Compute_Context, result: vulkan.Result) -> Vk_Error {
	owner := submission_owner(ctx)
	ctx.last_result = result
	owner.last_result = result
	if result == .ERROR_DEVICE_LOST {
		owner.device_lost = true
		return .Device_Lost
	}
	if result == .TIMEOUT {
		owner.wait_error = .Submit_Timed_Out
		return .Submit_Timed_Out
	}
	return .Submit_Failed
}

@(private)
submission_owner :: proc(ctx: ^Compute_Context) -> ^Compute_Context {
	return ctx.submission_owner != nil ? ctx.submission_owner : ctx
}

submission_wait_failed :: proc(ctx: ^Compute_Context) -> bool {
	return submission_owner(ctx).wait_error != .None
}

submission_status :: proc(ctx: ^Compute_Context) -> Vk_Error {
	owner := submission_owner(ctx)
	if owner.device_lost {
		return .Device_Lost
	}
	return owner.wait_error
}

log_submission_failure :: proc(
	ctx: ^Compute_Context,
	result: vulkan.Result,
	label: string,
	layer: Maybe(int),
	phase: Maybe(Submission_Phase),
) {
	owner := submission_owner(ctx)
	policy := submit_policy(owner.low_priority)
	prio := owner.low_priority ? "low" : "high"
	phase_buf: [64]u8
	phase_str := ""
	if p, has_phase := phase.?; has_phase {
		phase_str = fmt.bprintf(phase_buf[:], ", phase=%s", submission_phase_label(p))
	}
	layer_buf: [32]u8
	layer_str := ""
	if index, known := layer.?; known {
		layer_str = fmt.bprintf(layer_buf[:], ", layer=%d", index)
	}
	vram_buf: [96]u8
	vram_str := ""
	if owner.physical_device != nil {
		budget := query_memory_budget(owner)
		if budget.device_local_size_bytes > 0 {
			vram_str = fmt.bprintf(
				vram_buf[:],
				", VRAM %.1f/%.1f MiB (total %.1f MiB)",
				f64(budget.device_local_usage_bytes)/(1024*1024),
				f64(budget.device_local_budget_bytes)/(1024*1024),
				f64(budget.device_local_size_bytes)/(1024*1024),
			)
		}
	}
	trace_logf(
		owner,
		"Vulkan %s wait failed (%v), prio=%s%s%s, last GPU submission %.3f ms (watchdog %.1f ms)%s",
		label, result, prio, phase_str, layer_str,
		f64(owner.last_submission_ns)/1e6, f64(policy.watchdog_ns)/1e6, vram_str,
	)
	trace_dump_recent(owner)
	gpu_markers_report(owner)
}

// trace_logf writes one line to stderr and, when TERNSHIFT_TRACE_FILE is open
// on `ctx`, appends and flushes it to disk so diagnostics survive GPU resets
// or hard reboots.
trace_logf :: proc(ctx: ^Compute_Context, format: string, args: ..any) {
	line := fmt.tprintf(format, ..args)
	fmt.eprintln(line)
	if ctx == nil {
		return
	}
	owner := submission_owner(ctx)
	if owner.trace_file != nil {
		fmt.fprintln(owner.trace_file, line)
		_ = os.flush(owner.trace_file)
	}
}

@(private)
trace_copy_name :: proc(dst: []u8, src: string) -> u8 {
	n := min(len(src), len(dst))
	if n > 0 {
		copy(dst[:n], transmute([]u8)src[:n])
	}
	return u8(n)
}

@(private)
trace_record_submit :: proc(
	ctx: ^Compute_Context,
	label: string,
	phase: Maybe(Submission_Phase),
	layer: Maybe(int),
	dispatches: u32,
	indirect_count: u32,
	workgroups: u64,
	first_pipeline: string,
	last_pipeline: string,
	fence: vulkan.Fence = 0,
) -> u64 {
	if ctx == nil {
		return 0
	}
	owner := submission_owner(ctx)
	owner.trace_seq += 1
	seq := owner.trace_seq
	slot := int((seq - 1) % SUBMIT_TRACE_CAPACITY)
	entry := Submit_Trace_Entry{
		seq            = seq,
		label          = label,
		phase          = phase,
		layer          = layer,
		dispatches     = dispatches,
		indirect_count = indirect_count,
		workgroups     = workgroups,
		fence          = fence,
		submit_tick    = time.tick_now(),
	}
	entry.first_len = trace_copy_name(entry.first_buf[:], first_pipeline)
	entry.last_len = trace_copy_name(entry.last_buf[:], last_pipeline)
	owner.trace_ring[slot] = entry
	return seq
}

@(private)
trace_retire_submit :: proc(ctx: ^Compute_Context, seq: u64) {
	if ctx == nil || seq == 0 {
		return
	}
	owner := submission_owner(ctx)
	slot := int((seq - 1) % SUBMIT_TRACE_CAPACITY)
	entry := &owner.trace_ring[slot]
	if entry.seq == seq && !entry.retired {
		entry.retired = true
		entry.elapsed_ns = u64(max(time.duration_nanoseconds(time.tick_since(entry.submit_tick)), 0))
	}
}

@(private)
trace_clear_fence :: proc(ctx: ^Compute_Context, fence: vulkan.Fence) {
	if ctx == nil || fence == 0 {
		return
	}
	owner := submission_owner(ctx)
	for &entry in owner.trace_ring {
		if entry.fence == fence {
			entry.fence = 0
		}
	}
}

@(private)
trace_dump_recent :: proc(owner: ^Compute_Context) {
	if owner == nil || owner.trace_seq == 0 {
		return
	}
	total := owner.trace_seq
	count := min(total, u64(SUBMIT_TRACE_CAPACITY))
	start := total - count + 1
	trace_logf(owner, "Vulkan GPU flight recorder (last %d of %d submissions):", count, total)
	for seq in start ..= total {
		entry := &owner.trace_ring[int((seq - 1) % SUBMIT_TRACE_CAPACITY)]
		if entry.seq != seq {
			continue
		}
		layer_buf: [24]u8
		layer_str := ""
		if idx, ok := entry.layer.?; ok {
			layer_str = fmt.bprintf(layer_buf[:], " layer=%d", idx)
		}
		state_buf: [48]u8
		state_str := ""
		if entry.retired {
			state_str = fmt.bprintf(state_buf[:], "RETIRED %.2f ms", f64(entry.elapsed_ns)/1e6)
		} else {
			age_ms := f64(max(time.duration_nanoseconds(time.tick_since(entry.submit_tick)), 0))/1e6
			fence_tag := "IN-FLIGHT"
			if entry.fence != 0 && owner.device != nil {
				#partial switch vulkan.GetFenceStatus(owner.device, entry.fence) {
				case .SUCCESS:
					fence_tag = "SIGNALED_UNOBSERVED"
				case .NOT_READY:
					fence_tag = "NOT_READY"
				case .ERROR_DEVICE_LOST:
					fence_tag = "DEVICE_LOST"
				}
			}
			state_str = fmt.bprintf(state_buf[:], "%s %.2f ms", fence_tag, age_ms)
		}
		first_name := string(entry.first_buf[:entry.first_len])
		last_name := string(entry.last_buf[:entry.last_len])
		if entry.dispatches > 0 {
			trace_logf(
				owner,
				"  #%d [%s] %s%s dispatches=%d indirect=%d wg=%d first=%s last=%s",
				entry.seq, state_str, entry.label, layer_str,
				entry.dispatches, entry.indirect_count, entry.workgroups,
				first_name, last_name,
			)
		} else {
			trace_logf(owner, "  #%d [%s] %s%s", entry.seq, state_str, entry.label, layer_str)
		}
	}
}

@(private)
submission_wait_result :: proc(
	ctx: ^Compute_Context,
	result: vulkan.Result,
	label: string,
	layer: Maybe(int),
	phase: Maybe(Submission_Phase) = nil,
) -> Vk_Error {
	ctx.last_result = result
	if result == .SUCCESS {
		return .None
	}
	owner := submission_owner(ctx)
	owner.last_submission_label = label
	owner.last_submission_layer = layer
	owner.last_submission_phase = phase
	err := submission_error(ctx, result)
	if err != .Device_Lost {
		owner.wait_error = err
	}
	log_submission_failure(ctx, result, label, layer, phase)
	if err == .Submit_Timed_Out && owner.on_submit_timeout != nil {
		owner.on_submit_timeout(submit_policy(owner.low_priority).watchdog_ns)
	}
	return err
}

wait_for_submission :: proc(
	ctx: ^Compute_Context,
	fence: ^vulkan.Fence,
	label: string = "compute submission",
	layer: Maybe(int) = nil,
	sample: ^Submission_Sample = nil,
	phase: Maybe(Submission_Phase) = nil,
) -> Vk_Error {
	err := wait_submission_fences(ctx, 1, fence, label, layer, phase)
	if err == .None {
		owner := submission_owner(ctx)
		owner.last_submission_label = label
		owner.last_submission_layer = layer
		owner.last_submission_phase = phase
		if sample != nil {
			collect_submission_sample(ctx, sample, ctx.compute_timestamp_bits)
		}
	}
	return err
}

@(private)
wait_submission_fences :: proc(
	ctx: ^Compute_Context,
	count: u32,
	fences: [^]vulkan.Fence,
	label: string,
	layer: Maybe(int),
	phase: Maybe(Submission_Phase) = nil,
) -> Vk_Error {
	if err := submission_status(ctx); err != .None {
		return err
	}
	timeout := submit_policy(submission_owner(ctx).low_priority).watchdog_ns
	result: vulkan.Result
	{
		tracy.zone("gpu.wait", zone_layer(layer))
		result = wait_fences(ctx, count, fences, timeout)
	}
	return submission_wait_result(ctx, result, label, layer, phase)
}

// A fence on an empty submission retires all earlier submissions on its queue.
// The fences share one wait deadline when both queues need to drain.
wait_queued_work :: proc(
	ctx: ^Compute_Context,
	label: string,
	include_transfer: bool = false,
	layer: Maybe(int) = nil,
) -> Vk_Error {
	if err := submission_status(ctx); err != .None {
		return err
	}
	queues := [2]vulkan.Queue{ctx.queue, ctx.transfer_queue}
	fences: [2]vulkan.Fence
	count := include_transfer && ctx.has_dedicated_transfer ? 2 : 1
	defer if !submission_wait_failed(ctx) {
		for fence in fences[:count] {
			if fence != 0 {
				vulkan.DestroyFence(ctx.device, fence, nil)
			}
		}
	}
	info := vulkan.FenceCreateInfo{sType = .FENCE_CREATE_INFO}
	for queue, index in queues[:count] {
		result := vulkan.CreateFence(ctx.device, &info, nil, &fences[index])
		if result == .SUCCESS {
			result = queue_submit_raw(ctx, queue, {}, fences[index])
		}
		if result != .SUCCESS {
			return submission_wait_result(ctx, result, label, layer)
		}
	}
	return wait_submission_fences(ctx, u32(count), &fences[0], label, layer)
}

// Submits one command buffer and retires it before returning.
@(private)
submit_and_wait :: proc(
	ctx: ^Compute_Context,
	command_buffer: vulkan.CommandBuffer,
	queue: vulkan.Queue,
) -> Vk_Error {
	if err := submission_status(ctx); err != .None {
		return err
	}
	fence_info := vulkan.FenceCreateInfo {
		sType = .FENCE_CREATE_INFO,
	}
	fence: vulkan.Fence
	result := vulkan.CreateFence(ctx.device, &fence_info, nil, &fence)
	if result != .SUCCESS {
		return submission_error(ctx, result)
	}
	defer if !submission_wait_failed(ctx) {
		vulkan.DestroyFence(ctx.device, fence, nil)
	}

	if queue != ctx.queue {
		err := submit_transfer_and_wait(ctx, command_buffer, &fence)
		if err == .None {
			gpu_trace_retire(ctx, command_buffer)
		}
		return err
	}

	submitted := command_buffer
	submit_info := vulkan.SubmitInfo {
		sType              = .SUBMIT_INFO,
		commandBufferCount = 1,
		pCommandBuffers    = &submitted,
	}
	result = queue_submit(ctx, queue, &submit_info, fence)
	if result != .SUCCESS {
		return submission_error(ctx, result)
	}

	err := wait_for_submission(ctx, &fence, "one-shot compute")
	if err == .None {
		gpu_trace_retire(ctx, command_buffer)
	}
	return err
}

// Semaphore dependencies carry visibility between the compute and transfer
// queues. The fence retires the final wait so neither semaphore is still in use.
@(private)
submit_transfer_and_wait :: proc(
	ctx: ^Compute_Context,
	command_buffer: vulkan.CommandBuffer,
	fence: ^vulkan.Fence,
) -> Vk_Error {
	if err := submission_status(ctx); err != .None {
		return err
	}
	semaphore_info := vulkan.SemaphoreCreateInfo{sType = .SEMAPHORE_CREATE_INFO}
	compute_done, transfer_done: vulkan.Semaphore
	result := vulkan.CreateSemaphore(ctx.device, &semaphore_info, nil, &compute_done)
	if result != .SUCCESS {
		return submission_error(ctx, result)
	}
	defer if !submission_wait_failed(ctx) {
		vulkan.DestroySemaphore(ctx.device, compute_done, nil)
	}
	result = vulkan.CreateSemaphore(ctx.device, &semaphore_info, nil, &transfer_done)
	if result != .SUCCESS {
		return submission_error(ctx, result)
	}
	defer if !submission_wait_failed(ctx) {
		vulkan.DestroySemaphore(ctx.device, transfer_done, nil)
	}

	submitted := command_buffer
	wait_stage: vulkan.PipelineStageFlags = {.ALL_COMMANDS}
	submissions := [3]vulkan.SubmitInfo {
		{
			sType                = .SUBMIT_INFO,
			signalSemaphoreCount = 1,
			pSignalSemaphores    = &compute_done,
		},
		{
			sType                = .SUBMIT_INFO,
			waitSemaphoreCount   = 1,
			pWaitSemaphores      = &compute_done,
			pWaitDstStageMask    = &wait_stage,
			commandBufferCount   = 1,
			pCommandBuffers      = &submitted,
			signalSemaphoreCount = 1,
			pSignalSemaphores    = &transfer_done,
		},
		{
			sType              = .SUBMIT_INFO,
			waitSemaphoreCount = 1,
			pWaitSemaphores    = &transfer_done,
			pWaitDstStageMask  = &wait_stage,
		},
	}
	result = queue_submit(ctx, ctx.queue, &submissions[0], 0)
	if result != .SUCCESS {
		if result == .ERROR_DEVICE_LOST || result == .TIMEOUT {
			log_submission_failure(ctx, result, "one-shot transfer", nil, .SDMA)
		}
		return submission_error(ctx, result)
	}
	result = queue_submit(ctx, ctx.transfer_queue, &submissions[1], 0)
	if result == .SUCCESS {
		result = queue_submit(ctx, ctx.queue, &submissions[2], fence^)
	}
	if result != .SUCCESS {
		if result != .ERROR_DEVICE_LOST && result != .TIMEOUT {
			if idle_err := wait_queued_work(ctx, "one-shot transfer drain", true); idle_err != .None {
				return idle_err
			}
		} else {
			log_submission_failure(ctx, result, "one-shot transfer", nil, .SDMA)
		}
		return submission_error(ctx, result)
	}
	return wait_for_submission(ctx, fence, "one-shot transfer", phase = .SDMA)
}

queue_submit :: proc(ctx: ^Compute_Context, queue: vulkan.Queue, info: ^vulkan.SubmitInfo, fence: vulkan.Fence) -> vulkan.Result {
	return queue_submit_batch(ctx, queue, slice.from_ptr(info, 1), fence)
}

@(private)
queue_submit_batch :: proc(
	ctx: ^Compute_Context,
	queue: vulkan.Queue,
	infos: []vulkan.SubmitInfo,
	fence: vulkan.Fence,
) -> vulkan.Result {
	acquire := &ctx.transfer_acquire
	if queue == ctx.queue && acquire.semaphore != 0 {
		stage: vulkan.PipelineStageFlags = {.COMPUTE_SHADER, .TRANSFER, .DRAW_INDIRECT}
		timeline := vulkan.TimelineSemaphoreSubmitInfo {
			sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO,
			waitSemaphoreValueCount = 1,
			pWaitSemaphoreValues = &acquire.value,
		}
		result: vulkan.Result
		if len(infos) > 0 && infos[0].waitSemaphoreCount == 0 && infos[0].signalSemaphoreCount == 0 && infos[0].pNext == nil {
			stack_submissions: [2]vulkan.SubmitInfo
			submissions := stack_submissions[:len(infos)] if len(infos) <= 2 else make([]vulkan.SubmitInfo, len(infos))
			defer if len(infos) > 2 {
				delete(submissions)
			}
			copy(submissions, infos)
			submissions[0].pNext = &timeline
			submissions[0].waitSemaphoreCount = 1
			submissions[0].pWaitSemaphores = &acquire.semaphore
			submissions[0].pWaitDstStageMask = &stage
			result = queue_submit_raw(ctx, queue, submissions, fence)
		} else {
			stack_submissions: [3]vulkan.SubmitInfo
			submissions := stack_submissions[:1+len(infos)] if len(infos) <= 2 else make([]vulkan.SubmitInfo, 1+len(infos))
			defer if len(infos) > 2 {
				delete(submissions)
			}
			submissions[0] = {
				sType = .SUBMIT_INFO,
				pNext = &timeline,
				waitSemaphoreCount = 1,
				pWaitSemaphores = &acquire.semaphore,
				pWaitDstStageMask = &stage,
			}
			copy(submissions[1:], infos)
			result = queue_submit_raw(ctx, queue, submissions, fence)
		}
		if result == .SUCCESS {
			acquire^ = {}
		}
		return result
	}
	return queue_submit_raw(ctx, queue, infos, fence)
}

@(private)
queue_submit_raw :: proc(
	ctx: ^Compute_Context,
	queue: vulkan.Queue,
	infos: []vulkan.SubmitInfo,
	fence: vulkan.Fence,
) -> vulkan.Result {
	refused :: proc(ctx: ^Compute_Context) -> vulkan.Result {
		#partial switch submission_status(ctx) {
		case .None:
			return .SUCCESS
		case .Device_Lost:
			return .ERROR_DEVICE_LOST
		case .Submit_Timed_Out:
			return .TIMEOUT
		}
		return .ERROR_UNKNOWN
	}
	if result := refused(ctx); result != .SUCCESS {
		return result
	}
	guard_active := ctx.submit_guard.enabled && !ctx.submit_guard.in_chain && fence != 0
	started := guard_active ? time.tick_now() : time.Tick{}
	submission_log_prepare(ctx, infos)
	gpu_trace_prepare(ctx, infos)
	// The reads of the earlier timestamps can find a lost device.
	if result := refused(ctx); result != .SUCCESS {
		return result
	}
	zone := tracy.zone("gpu.submit")
	result := vulkan.QueueSubmit(queue, u32(len(infos)), raw_data(infos), fence)
	if result == .ERROR_DEVICE_LOST {
		submission_owner(ctx).device_lost = true
	}
	if result == .SUCCESS {
		submission_log_submitted(ctx, infos)
		gpu_trace_submitted(ctx, queue, infos, zone)
		if guard_active {
			ctx.submit_guard.submit_start = started
		}
	}
	return result
}

@(private)
wait_fences :: proc(ctx: ^Compute_Context, count: u32, fences: [^]vulkan.Fence, timeout_ns: u64) -> vulkan.Result {
	result := vulkan.WaitForFences(ctx.device, count, fences, true, timeout_ns)
	if ctx.submit_guard.enabled && !ctx.submit_guard.in_chain && ctx.submit_guard.submit_start != {} {
		total_ns := u64(time.duration_nanoseconds(time.tick_since(ctx.submit_guard.submit_start)))
		ctx.submit_guard.submit_start = {}
		submit_guard_note(ctx, total_ns, "submit")
	}
	return result
}
