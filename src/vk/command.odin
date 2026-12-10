package vk

import "vendor:vulkan"

// A primary command buffer being recorded. One Command is one submission: begin
// it, record work, then either end_and_submit or cancel it.
Command :: struct {
	ctx:    ^Compute_Context,
	buffer: vulkan.CommandBuffer,
	layout: vulkan.PipelineLayout,
	active: bool,
	profile_name: string,
	skip_indirect_timestamps: bool,
}

// Allocates a one-shot command buffer and starts recording.
cmd_begin :: proc(ctx: ^Compute_Context) -> (command: Command, err: Vk_Error) {
	if ctx.device_lost {
		return {}, .Device_Lost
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
	metrics_cmd_begin(ctx, command.buffer)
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
	read_bytes: u64 = 0,
) {
	if command.ctx != nil && command.ctx.metrics != nil {
		if slot := metrics_slot(command.ctx.metrics, command.buffer); slot != nil {
			metrics_dispatch_start(command, slot, read_bytes)
			vulkan.CmdDispatch(command.buffer, group_count_x, group_count_y, group_count_z)
			metrics_dispatch_end(command, slot)
			return
		}
	}
	vulkan.CmdDispatch(command.buffer, group_count_x, group_count_y, group_count_z)
}

cmd_dispatch_indirect :: proc(command: ^Command, arguments: ^Buffer, offset: u64) {
	if command.ctx != nil && command.ctx.metrics != nil {
		if slot := metrics_slot(command.ctx.metrics, command.buffer); slot != nil {
			if command.skip_indirect_timestamps {
				slot.unprofiled_indirect_dispatches += 1
				vulkan.CmdDispatchIndirect(command.buffer, arguments.handle, vulkan.DeviceSize(offset))
				return
			}
			metrics_dispatch_start(command, slot, 0)
			vulkan.CmdDispatchIndirect(command.buffer, arguments.handle, vulkan.DeviceSize(offset))
			metrics_dispatch_end(command, slot)
			return
		}
	}
	vulkan.CmdDispatchIndirect(command.buffer, arguments.handle, vulkan.DeviceSize(offset))
}

cmd_barrier_compute_to_indirect :: proc(command: ^Command) {
	barrier := vulkan.MemoryBarrier {
		sType = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_WRITE, .TRANSFER_WRITE},
		dstAccessMask = {.INDIRECT_COMMAND_READ, .SHADER_READ},
	}
	vulkan.CmdPipelineBarrier(
		command.buffer, {.COMPUTE_SHADER, .TRANSFER}, {.DRAW_INDIRECT, .COMPUTE_SHADER},
		{}, 1, &barrier, 0, nil, 0, nil,
	)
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

// Ends recording, submits to the compute queue and releases the command buffer
// after the submission is safe to retire, including when the fence times out.
cmd_end_and_submit :: proc(command: ^Command) -> Vk_Error {
	if !command.active {
		return .Command_Record_Failed
	}
	ctx := command.ctx
	metrics_cmd_end(ctx, command.buffer)
	result := vulkan.EndCommandBuffer(command.buffer)
	ctx.last_result = result
	command.active = false
	defer metrics_cmd_discard(ctx, command.buffer)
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
	metrics_cmd_discard(command.ctx, command.buffer)
	vulkan.FreeCommandBuffers(
		command.ctx.device,
		command.ctx.command_pool,
		1,
		&command.buffer,
	)
	command.active = false
}

// Command_Resources is a command buffer and the fence that guards it, owned by
// a caller that submits many command buffers in the same shape. The decode
// loops keep one set per submission slot and reset them per use, so a token
// does not allocate and free a command buffer and a fence for every submit.
// `reuse_count` counts the recordings, which lets a test prove the same objects
// were handed back instead of fresh ones.
Command_Resources :: struct {
	timing: ^Submission_Sample,
	buffer:      vulkan.CommandBuffer,
	fence:       vulkan.Fence,
	in_flight:   bool,
	reuse_count: u64,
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
	if err := cmd_wait_reuse(ctx, resources); err != .None && err != .Device_Lost {
		return err
	}
	if resources.buffer != nil {
		vulkan.FreeCommandBuffers(ctx.device, ctx.command_pool, 1, &resources.buffer)
	}
	if resources.fence != 0 {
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
	if ctx.device_lost {
		return {}, .Device_Lost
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
	metrics_cmd_begin(ctx, command.buffer)
	if sample := resources.timing; sample != nil {
		cmd_reset_timestamps(&command, &sample.queries)
		vulkan.CmdWriteTimestamp(command.buffer, {.TOP_OF_PIPE}, sample.queries.pool, 0)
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
	if ctx == nil || command == nil || resources == nil || !command.active ||
	   resources.fence == 0 || resources.in_flight || command.buffer != resources.buffer {
		return .Command_Record_Failed
	}
	if ctx.device_lost {
		return .Device_Lost
	}
	if sample := resources.timing; sample != nil {
		cmd_write_timestamp(command, &sample.queries, 1)
	}
	metrics_cmd_end(ctx, command.buffer)
	result := vulkan.EndCommandBuffer(command.buffer)
	ctx.last_result = result
	command.active = false
	if result != .SUCCESS {
		metrics_cmd_discard(ctx, command.buffer)
		return .Command_Record_Failed
	}
	return .None
}

cmd_submit_reuse :: proc(
	ctx: ^Compute_Context,
	resources: ^Command_Resources,
	lead: ^Command_Resources = nil,
	ready: vulkan.Semaphore = 0,
	ready_value: u64 = 0,
) -> Vk_Error {
	if ctx == nil || resources == nil || resources.buffer == nil || resources.fence == 0 ||
	   resources.in_flight || (lead != nil && (lead.in_flight || ready == 0)) {
		return .Command_Record_Failed
	}
	if ctx.device_lost {
		return .Device_Lost
	}
	result := vulkan.ResetFences(ctx.device, 1, &resources.fence)
	if result != .SUCCESS {
		metrics_cmd_discard(ctx, resources.buffer)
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
		metrics_cmd_discard(ctx, resources.buffer)
		if lead != nil {
			metrics_cmd_discard(ctx, lead.buffer)
		}
		return submission_error(ctx, result)
	}
	resources.in_flight = true
	return .None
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
	if ctx.device_lost {
		return .Device_Lost
	}
	result := vulkan.ResetFences(ctx.device, 1, &resources.fence)
	if result != .SUCCESS {
		metrics_cmd_discard(ctx, resources.buffer)
		return submission_error(ctx, result)
	}
	wait_sem := wait_semaphore
	wait_val := wait_value
	signal_sem := signal_semaphore
	signal_val := signal_value
	wait_stage: vulkan.PipelineStageFlags = {.COMPUTE_SHADER, .TRANSFER}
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
		metrics_cmd_discard(ctx, resources.buffer)
		return submission_error(ctx, result)
	}
	resources.in_flight = true
	return .None
}

create_timeline_semaphore :: proc(ctx: ^Compute_Context) -> (semaphore: vulkan.Semaphore, err: Vk_Error) {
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

wait_timeline_semaphore :: proc(ctx: ^Compute_Context, semaphore: vulkan.Semaphore, value: u64) -> Vk_Error {
	wait_semaphore := semaphore
	wait_value := value
	info := vulkan.SemaphoreWaitInfo {
		sType = .SEMAPHORE_WAIT_INFO,
		semaphoreCount = 1,
		pSemaphores = &wait_semaphore,
		pValues = &wait_value,
	}
	timeout := ctx.low_priority ? BALANCED_SUBMIT_TIMEOUT_NS : SUBMIT_TIMEOUT_NS
	result := vulkan.WaitSemaphores(ctx.device, &info, timeout)
	if result == .SUCCESS {
		return .None
	}
	if result == .TIMEOUT && ctx.on_submit_timeout != nil {
		ctx.on_submit_timeout(timeout)
	}
	return submission_error(ctx, result)
}

// Waits up to SUBMIT_TIMEOUT_NS for the set's last submission. On timeout or a
// failed wait the caller retains the slot and all resources it references.
cmd_wait_reuse :: proc(ctx: ^Compute_Context, resources: ^Command_Resources) -> Vk_Error {
	if ctx == nil || resources == nil || !resources.in_flight {
		return .None
	}
	err := wait_for_submission(ctx, &resources.fence)
	if err == .None {
		metrics_cmd_retire(ctx, resources.buffer)
		if sample := resources.timing; sample != nil {
			collect_submission_sample(ctx, sample)
		}
	}
	if err == .None || err == .Device_Lost {
		resources.in_flight = false
	}
	return err
}

// cmd_abandon_reuse ends a recording that will not be submitted so the buffer
// stays reusable. It never frees the buffer.
cmd_abandon_reuse :: proc(command: ^Command) {
	if command == nil || !command.active {
		return
	}
	metrics_cmd_discard(command.ctx, command.buffer)
	vulkan.EndCommandBuffer(command.buffer)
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

// Measures the longest completed submission through a reusable command slot.
Submission_Sample :: struct {
	queries: Timestamp_Queries,
	max_ns: u64,
}

@(private)
collect_submission_sample :: proc(ctx: ^Compute_Context, sample: ^Submission_Sample) {
	ticks: [2]u64
	result := vulkan.GetQueryPoolResults(
		ctx.device, sample.queries.pool, 0, 2, size_of(ticks), &ticks[0], size_of(u64), {._64},
	)
	if result == .SUCCESS {
		duration := tick_delta(ticks[0], ticks[1], ctx.compute_timestamp_bits)
		sample.max_ns = max(sample.max_ns, ticks_to_ns(ctx, u64(max(duration, 0))))
	}
}

// Creates a timestamp query pool with `count` slots on the compute queue.
create_timestamp_queries :: proc(
	ctx: ^Compute_Context,
	count: u32,
) -> (queries: Timestamp_Queries, err: Vk_Error) {
	if count == 0 {
		return {}, .Invalid_Query_Count
	}
	queries.count = count
	if !ctx.caps.timestamp_supported {
		return queries, .None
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
	queries.valid = true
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
	if queries.valid {
		vulkan.CmdResetQueryPool(command.buffer, queries.pool, 0, queries.count)
	}
}

// Writes timestamp `index`, measuring when everything recorded so far has
// completed. Call once before and once after a dispatch for a kernel timing.
cmd_write_timestamp :: proc(command: ^Command, queries: ^Timestamp_Queries, index: u32) {
	ensure(index < queries.count, "timestamp index out of range")
	if queries.valid {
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
submission_error :: proc(ctx: ^Compute_Context, result: vulkan.Result) -> Vk_Error {
	ctx.last_result = result
	if result == .ERROR_DEVICE_LOST {
		ctx.device_lost = true
		return .Device_Lost
	}
	if result == .TIMEOUT {
		return .Submit_Timed_Out
	}
	return .Submit_Failed
}

// Drains the device for cleanup of outstanding work.
wait_device_idle :: proc(ctx: ^Compute_Context) -> Vk_Error {
	if ctx.device_lost {
		return .Device_Lost
	}
	result := vulkan.DeviceWaitIdle(ctx.device)
	ctx.last_result = result
	if result == .SUCCESS {
		return .None
	}
	return submission_error(ctx, result)
}

wait_for_submission :: proc(ctx: ^Compute_Context, fence: ^vulkan.Fence) -> Vk_Error {
	if ctx.device_lost {
		return .Device_Lost
	}
	timeout := ctx.low_priority ? BALANCED_SUBMIT_TIMEOUT_NS : SUBMIT_TIMEOUT_NS
	result := wait_fences(ctx, fence, timeout)
	ctx.last_result = result
	if result == .TIMEOUT && ctx.on_submit_timeout != nil {
		ctx.on_submit_timeout(timeout)
	}
	if result == .SUCCESS {
		return .None
	}
	return submission_error(ctx, result)
}

// One-shot callers immediately release their transient resources. Drain the
// device on an unsuccessful wait before handing control back to those callers.
@(private)
wait_for_one_shot :: proc(ctx: ^Compute_Context, fence: ^vulkan.Fence) -> Vk_Error {
	err := wait_for_submission(ctx, fence)
	if err == .None || err == .Device_Lost {
		return err
	}
	wait_result := ctx.last_result
	if idle_err := wait_device_idle(ctx); idle_err != .None {
		return idle_err
	}
	ctx.last_result = wait_result
	return err
}

// Submits one command buffer and retires it before returning.
@(private)
submit_and_wait :: proc(
	ctx: ^Compute_Context,
	command_buffer: vulkan.CommandBuffer,
	queue: vulkan.Queue,
) -> Vk_Error {
	if ctx.device_lost {
		return .Device_Lost
	}
	fence_info := vulkan.FenceCreateInfo {
		sType = .FENCE_CREATE_INFO,
	}
	fence: vulkan.Fence
	result := vulkan.CreateFence(ctx.device, &fence_info, nil, &fence)
	if result != .SUCCESS {
		return submission_error(ctx, result)
	}
	defer vulkan.DestroyFence(ctx.device, fence, nil)

	if queue != ctx.queue {
		err := submit_transfer_and_wait(ctx, command_buffer, &fence)
		if err == .None {
			metrics_cmd_retire(ctx, command_buffer)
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

	err := wait_for_one_shot(ctx, &fence)
	if err == .None {
		metrics_cmd_retire(ctx, command_buffer)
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
	semaphore_info := vulkan.SemaphoreCreateInfo{sType = .SEMAPHORE_CREATE_INFO}
	compute_done, transfer_done: vulkan.Semaphore
	result := vulkan.CreateSemaphore(ctx.device, &semaphore_info, nil, &compute_done)
	if result != .SUCCESS {
		return submission_error(ctx, result)
	}
	defer vulkan.DestroySemaphore(ctx.device, compute_done, nil)
	result = vulkan.CreateSemaphore(ctx.device, &semaphore_info, nil, &transfer_done)
	if result != .SUCCESS {
		return submission_error(ctx, result)
	}
	defer vulkan.DestroySemaphore(ctx.device, transfer_done, nil)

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
		return submission_error(ctx, result)
	}
	result = queue_submit(ctx, ctx.transfer_queue, &submissions[1], 0)
	if result == .SUCCESS {
		result = queue_submit(ctx, ctx.queue, &submissions[2], fence^)
	}
	if result != .SUCCESS {
		if result != .ERROR_DEVICE_LOST {
			if idle_err := wait_device_idle(ctx); idle_err != .None {
				return idle_err
			}
		}
		return submission_error(ctx, result)
	}
	return wait_for_one_shot(ctx, fence)
}
