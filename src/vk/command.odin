package vk

import "vendor:vulkan"

// A primary command buffer being recorded. One Command is one submission: begin
// it, record work, then either end_and_submit or cancel it.
Command :: struct {
	ctx:    ^Compute_Context,
	buffer: vulkan.CommandBuffer,
	layout: vulkan.PipelineLayout,
	active: bool,
}

// Allocates a one-shot command buffer and starts recording.
cmd_begin :: proc(ctx: ^Compute_Context) -> (command: Command, err: Vk_Error) {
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
	return command, .None
}

// Binds a compute pipeline and remembers its layout for later push constants
// and descriptor binds.
cmd_bind_pipeline :: proc(command: ^Command, pipeline: ^Compute_Pipeline) {
	vulkan.CmdBindPipeline(command.buffer, .COMPUTE, pipeline.pipeline)
	command.layout = pipeline.layout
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
	vulkan.CmdDispatch(command.buffer, group_count_x, group_count_y, group_count_z)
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
	fill_size := vulkan.DeviceSize(vulkan.WHOLE_SIZE)
	if size != 0 {
		fill_size = vulkan.DeviceSize(size)
	}
	vulkan.CmdFillBuffer(command.buffer, buffer.handle, vulkan.DeviceSize(offset), fill_size, value)
	return .None
}

// Ends recording, submits to the compute queue and blocks until the GPU is done,
// then releases the command buffer. Returns a submit error if the fence times out.
cmd_end_and_submit :: proc(command: ^Command) -> Vk_Error {
	if !command.active {
		return .Command_Record_Failed
	}
	ctx := command.ctx
	result := vulkan.EndCommandBuffer(command.buffer)
	ctx.last_result = result
	command.active = false
	if result != .SUCCESS {
		vulkan.FreeCommandBuffers(ctx.device, ctx.command_pool, 1, &command.buffer)
		return .Command_Record_Failed
	}
	err := submit_and_wait(ctx, command.buffer, ctx.queue)
	vulkan.FreeCommandBuffers(ctx.device, ctx.command_pool, 1, &command.buffer)
	return err
}

// Abandons a recording without submitting it, releasing the command buffer.
cmd_cancel :: proc(command: ^Command) {
	if command == nil || !command.active {
		return
	}
	vulkan.FreeCommandBuffers(
		command.ctx.device,
		command.ctx.command_pool,
		1,
		&command.buffer,
	)
	command.active = false
}

// GPU timestamp query pool used to time kernels.
Timestamp_Queries :: struct {
	pool:  vulkan.QueryPool,
	count: u32,
	// False when the compute queue reports no timestamp support; reads then
	// return zero rather than lying.
	valid: bool,
}

// Creates a timestamp query pool with `count` slots on the compute queue.
create_timestamp_queries :: proc(
	ctx: ^Compute_Context,
	count: u32,
) -> (queries: Timestamp_Queries, err: Vk_Error) {
	if count == 0 {
		return {}, .Invalid_Query_Count
	}
	pool_info := vulkan.QueryPoolCreateInfo {
		sType      = .QUERY_POOL_CREATE_INFO,
		queryType  = .TIMESTAMP,
		queryCount = count,
	}
	result := vulkan.CreateQueryPool(ctx.device, &pool_info, nil, &queries.pool)
	ctx.last_result = result
	if result != .SUCCESS {
		return {}, .Query_Pool_Create_Failed
	}
	queries.count = count
	queries.valid = ctx.caps.timestamp_supported
	return queries, .None
}

// Destroys a timestamp query pool.
destroy_timestamp_queries :: proc(ctx: ^Compute_Context, queries: ^Timestamp_Queries) {
	if queries == nil {
		return
	}
	if queries.pool != 0 {
		vulkan.DestroyQueryPool(ctx.device, queries.pool, nil)
	}
	queries^ = {}
}

// Resets every slot so the pool can be recorded into again.
cmd_reset_timestamps :: proc(command: ^Command, queries: ^Timestamp_Queries) {
	vulkan.CmdResetQueryPool(command.buffer, queries.pool, 0, queries.count)
}

// Writes timestamp `index`, measuring when everything recorded so far has
// completed. Call once before and once after a dispatch for a kernel timing.
cmd_write_timestamp :: proc(command: ^Command, queries: ^Timestamp_Queries, index: u32) {
	ensure(index < queries.count, "timestamp index out of range")
	vulkan.CmdWriteTimestamp(command.buffer, {.BOTTOM_OF_PIPE}, queries.pool, index)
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
		{._64, .WAIT},
	)
	ctx.last_result = result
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
	if end_ticks <= begin_ticks {
		return 0, .None
	}
	ticks := end_ticks - begin_ticks
	return u64(f64(ticks) * f64(ctx.timestamp_period_ns)), .None
}

// Submits one command buffer to `queue` and waits for the result. Blocking, with
// SUBMIT_TIMEOUT_NS as the upper bound.
@(private)
submit_and_wait :: proc(
	ctx: ^Compute_Context,
	command_buffer: vulkan.CommandBuffer,
	queue: vulkan.Queue,
) -> Vk_Error {
	fence_info := vulkan.FenceCreateInfo {
		sType = .FENCE_CREATE_INFO,
	}
	fence: vulkan.Fence
	result := vulkan.CreateFence(ctx.device, &fence_info, nil, &fence)
	ctx.last_result = result
	if result != .SUCCESS {
		return .Submit_Failed
	}
	defer vulkan.DestroyFence(ctx.device, fence, nil)

	submitted := command_buffer
	submit_info := vulkan.SubmitInfo {
		sType              = .SUBMIT_INFO,
		commandBufferCount = 1,
		pCommandBuffers    = &submitted,
	}
	result = vulkan.QueueSubmit(queue, 1, &submit_info, fence)
	ctx.last_result = result
	if result != .SUCCESS {
		return .Submit_Failed
	}

	result = vulkan.WaitForFences(ctx.device, 1, &fence, true, SUBMIT_TIMEOUT_NS)
	ctx.last_result = result
	if result != .SUCCESS {
		return .Submit_Failed
	}
	return .None
}
