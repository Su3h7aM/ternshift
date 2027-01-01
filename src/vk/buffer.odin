package vk

import "core:mem"
import "core:sync"
import "vendor:vulkan"

VRAM_Usage :: struct {
	vram_allocated_bytes:  u64,
	vram_peak_bytes:       u64,
	vram_hard_limit_bytes: u64,
}

@(private)
ledger: VRAM_Usage
@(private)
ledger_mutex: sync.Mutex

vram_usage :: proc() -> VRAM_Usage {
	sync.mutex_lock(&ledger_mutex)
	defer sync.mutex_unlock(&ledger_mutex)
	return ledger
}

set_vram_limit :: proc(limit: u64) {
	sync.mutex_lock(&ledger_mutex)
	defer sync.mutex_unlock(&ledger_mutex)
	ledger.vram_hard_limit_bytes = limit
}

vram_remaining :: proc(usage: VRAM_Usage) -> u64 {
	limit := usage.vram_hard_limit_bytes
	return limit == 0 ? max(u64) : limit - min(limit, usage.vram_allocated_bytes)
}

@(private)
ledger_add :: proc(usage: ^VRAM_Usage, bytes: u64) {
	usage.vram_allocated_bytes += bytes
	usage.vram_peak_bytes = max(usage.vram_peak_bytes, usage.vram_allocated_bytes)
}

@(private)
ledger_release :: proc(usage: ^VRAM_Usage, bytes: u64) {
	assert(bytes <= usage.vram_allocated_bytes)
	usage.vram_allocated_bytes -= bytes
}

allocate_buffer_memory :: proc(ctx: ^Compute_Context, buffer: ^Buffer, info: ^vulkan.MemoryAllocateInfo) -> vulkan.Result {
	heap := ctx.memory_properties.memoryTypes[info.memoryTypeIndex].heapIndex
	if .DEVICE_LOCAL not_in ctx.memory_properties.memoryHeaps[heap].flags {
		result := vulkan.AllocateMemory(ctx.device, info, nil, &buffer.memory)
		if result == .SUCCESS {
			mem_trace_alloc(buffer, u64(info.allocationSize), .Host_Visible)
		}
		return result
	}
	sync.mutex_lock(&ledger_mutex)
	defer sync.mutex_unlock(&ledger_mutex)
	bytes := u64(info.allocationSize)
	if bytes > vram_remaining(ledger) {
		return .ERROR_OUT_OF_DEVICE_MEMORY
	}
	result := vulkan.AllocateMemory(ctx.device, info, nil, &buffer.memory)
	if result == .SUCCESS {
		buffer.vram_bytes = bytes
		ledger_add(&ledger, bytes)
		ctx.vram_allocated_bytes += bytes
		mem_trace_alloc(buffer, bytes, .Vram)
	}
	return result
}

free_buffer_memory :: proc(ctx: ^Compute_Context, buffer: ^Buffer) {
	// Before FreeMemory: another thread can get the same handle after it.
	mem_trace_free(buffer)
	vulkan.FreeMemory(ctx.device, buffer.memory, nil)
	if buffer.vram_bytes > 0 {
		sync.mutex_lock(&ledger_mutex)
		ledger_release(&ledger, buffer.vram_bytes)
		ctx.vram_allocated_bytes -= buffer.vram_bytes
		sync.mutex_unlock(&ledger_mutex)
	}
}

// Where a buffer's memory lives.
Buffer_Kind :: enum u8 {
	// Device-local VRAM; not host accessible.
	Device_Local,
	// Host-visible memory that the device can also use directly (small weights,
	// read-back results).
	Host_Visible,
	// Host-visible bounce buffer used only for transfers.
	Staging,
	// Host-visible buffer the host reads results from. Prefers HOST_CACHED
	// memory, which makes CPU reads fast, and falls back to uncached coherent
	// memory. Writers must record `cmd_barrier_host_read` before the host reads.
	Readback,
	Staging_GTT,
	// System memory that only the device uses: no VRAM, and never mapped, so
	// transfers work as for Device_Local. Requires `device_gtt_supported`.
	Device_GTT,
	// Small host-written tables the device reads often: prefers memory that
	// is both device-local and host-visible (the BAR heap), so the GPU reads
	// VRAM and the host writes without a copy. Falls back to any host-visible
	// coherent memory.
	Device_Mapped,
}

// A Vulkan buffer plus its bound memory. `mapped` is non-nil exactly when the
// memory is persistently mapped, which is true for every kind except Device_Local and Device_GTT.
Buffer :: struct {
	base:   u64,
	handle: vulkan.Buffer,
	memory: vulkan.DeviceMemory,
	size:   u64,
	kind:   Buffer_Kind,
	mapped: rawptr,
	// Property flags of the memory type the allocation landed in.
	memory_flags: vulkan.MemoryPropertyFlags,
	vram_bytes: u64,
	// Of mem_trace.odin. It has no size without tracy.
	trace: Buffer_Trace,
}

// Direction of a staged host/device transfer.
@(private)
Transfer_Direction :: enum u8 {
	Upload,
	Download,
}

// Creates and binds a buffer. `usage` defaults to a storage buffer that can be
// copied in both directions.
//
// Device_Local refuses host access; Host_Visible and Staging are mapped for the
// lifetime of the buffer so uploads and downloads are plain memcpy.
create_buffer :: proc(
	ctx: ^Compute_Context,
	size: u64,
	kind: Buffer_Kind,
	usage: vulkan.BufferUsageFlags = {.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST},
) -> (buffer: Buffer, err: Vk_Error) {
	if size == 0 {
		return {}, .Invalid_Buffer_Size
	}

	// Only buffers that move through the dedicated transfer queue are shared
	// between families; compute-only buffers stay EXCLUSIVE.
	transfer_shared := usage & {.TRANSFER_SRC, .TRANSFER_DST} != {}
	queue_families: [2]u32
	family_count: u32 = 0
	if ctx.has_dedicated_transfer && transfer_shared {
		queue_families[0] = ctx.compute_family
		queue_families[1] = ctx.transfer_family
		family_count = 2
	}

	buffer_info := vulkan.BufferCreateInfo {
		sType                 = .BUFFER_CREATE_INFO,
		size                  = vulkan.DeviceSize(size),
		usage                 = usage,
		sharingMode           = family_count > 1 ? .CONCURRENT : .EXCLUSIVE,
		queueFamilyIndexCount = family_count,
		pQueueFamilyIndices   = family_count > 0 ? &queue_families[0] : nil,
	}
	result := vulkan.CreateBuffer(ctx.device, &buffer_info, nil, &buffer.handle)
	ctx.last_result = result
	if result != .SUCCESS {
		return {}, .Buffer_Create_Failed
	}
	buffer.size = size
	buffer.kind = kind

	requirements: vulkan.MemoryRequirements
	vulkan.GetBufferMemoryRequirements(ctx.device, buffer.handle, &requirements)

	allocate_info := vulkan.MemoryAllocateInfo {
		sType           = .MEMORY_ALLOCATE_INFO,
		allocationSize  = requirements.size,
	}
	type_bits := requirements.memoryTypeBits
	result = .SUCCESS
	for {
		memory_type, found := select_memory_type(&ctx.memory_properties, type_bits, u64(requirements.size), kind)
		if !found {
			vulkan.DestroyBuffer(ctx.device, buffer.handle, nil)
			return {}, result == .SUCCESS ? .Device_Unsupported : .Memory_Allocate_Failed
		}
		allocate_info.memoryTypeIndex = memory_type
		result = allocate_buffer_memory(ctx, &buffer, &allocate_info)
		ctx.last_result = result
		if result != .ERROR_OUT_OF_DEVICE_MEMORY {
			buffer.memory_flags = ctx.memory_properties.memoryTypes[memory_type].propertyFlags
			break
		}
		type_bits &= ~(u32(1) << memory_type)
	}
	if result != .SUCCESS {
		vulkan.DestroyBuffer(ctx.device, buffer.handle, nil)
		return {}, .Memory_Allocate_Failed
	}

	result = vulkan.BindBufferMemory(ctx.device, buffer.handle, buffer.memory, 0)
	ctx.last_result = result
	if result != .SUCCESS {
		free_buffer_memory(ctx, &buffer)
		vulkan.DestroyBuffer(ctx.device, buffer.handle, nil)
		return {}, .Memory_Allocate_Failed
	}

	if kind != .Device_Local && kind != .Device_GTT {
		result = vulkan.MapMemory(ctx.device, buffer.memory, 0, vulkan.DeviceSize(vulkan.WHOLE_SIZE), {}, &buffer.mapped)
		ctx.last_result = result
		if result != .SUCCESS {
			free_buffer_memory(ctx, &buffer)
			vulkan.DestroyBuffer(ctx.device, buffer.handle, nil)
			return {}, .Memory_Map_Failed
		}
	}
	return buffer, .None
}

// Unmaps, frees and destroys a buffer. Consuming a zeroed buffer is a no-op.
destroy_buffer :: proc(ctx: ^Compute_Context, buffer: ^Buffer) {
	if buffer == nil || buffer.base != 0 || buffer.handle == 0 || submission_wait_failed(ctx) {
		return
	}
	if buffer.mapped != nil {
		vulkan.UnmapMemory(ctx.device, buffer.memory)
	}
	vulkan.DestroyBuffer(ctx.device, buffer.handle, nil)
	free_buffer_memory(ctx, buffer)
	buffer^ = {}
}

// Copies `src` into the start of `buffer`. Host-visible buffers are written
// directly; Device_Local buffers go through a staging buffer and a blocking
// transfer submission.
upload_bytes :: proc(ctx: ^Compute_Context, buffer: ^Buffer, src: []u8) -> Vk_Error {
	if len(src) == 0 {
		return .None
	}
	if u64(len(src)) > buffer.size {
		return .Buffer_Too_Small
	}
	if buffer.mapped != nil {
		mem.copy(buffer.mapped, raw_data(src), len(src))
		return .None
	}
	return staged_transfer(ctx, buffer, src, .Upload)
}

// Reads the start of `buffer` into `dst`. Mirrors upload_bytes.
download_bytes :: proc(ctx: ^Compute_Context, buffer: ^Buffer, dst: []u8) -> Vk_Error {
	if len(dst) == 0 {
		return .None
	}
	if u64(len(dst)) > buffer.size {
		return .Buffer_Too_Small
	}
	if buffer.mapped != nil {
		mem.copy(raw_data(dst), buffer.mapped, len(dst))
		return .None
	}
	return staged_transfer(ctx, buffer, dst, .Download)
}

// Records and blocks on a buffer-to-buffer copy between `src_offset` and
// `dst_offset`, in bounded chunks so no single submission moves more than
// TRANSFER_CHUNK_BYTES. Uses the dedicated transfer queue when the device
// has one.
copy_buffer :: proc(
	ctx: ^Compute_Context,
	dst: ^Buffer,
	src: ^Buffer,
	size: u64,
	dst_offset: u64 = 0,
	src_offset: u64 = 0,
) -> Vk_Error {
	done: u64 = 0
	for done < size {
		chunk := transfer_chunk_bytes(size - done)
		if err := copy_buffer_range(ctx, dst, src, chunk, dst_offset + done, src_offset + done); err != .None {
			return err
		}
		done += chunk
	}
	return .None
}

@(private)
Buffer_Copy :: struct {
	dst, src:               ^Buffer,
	dst_offset, src_offset: u64,
	size:                   u64,
}

@(private)
copy_buffer_range :: proc(
	ctx: ^Compute_Context,
	dst: ^Buffer,
	src: ^Buffer,
	size: u64,
	dst_offset: u64 = 0,
	src_offset: u64 = 0,
) -> Vk_Error {
	if size == 0 {
		return .None
	}
	return copy_buffer_regions(ctx, {{dst, src, dst_offset, src_offset, size}})
}

// copy_buffer_regions records all `copies` in one submission and waits for it. The
// caller keeps their total at or below TRANSFER_CHUNK_BYTES.
@(private)
copy_buffer_regions :: proc(ctx: ^Compute_Context, copies: []Buffer_Copy) -> Vk_Error {
	to_host := false
	for copy in copies {
		if copy.src_offset > copy.src.size || copy.size > copy.src.size - copy.src_offset ||
		   copy.dst_offset > copy.dst.size || copy.size > copy.dst.size - copy.dst_offset {
			return .Buffer_Too_Small
		}
		to_host ||= copy.dst.mapped != nil
	}
	if err := submission_status(ctx); err != .None {
		return err
	}

	pool := ctx.command_pool
	queue := ctx.queue
	if ctx.has_dedicated_transfer {
		pool = ctx.transfer_command_pool
		queue = ctx.transfer_queue
	}

	allocate_info := vulkan.CommandBufferAllocateInfo {
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = pool,
		level              = .PRIMARY,
		commandBufferCount = 1,
	}
	command: vulkan.CommandBuffer
	result := vulkan.AllocateCommandBuffers(ctx.device, &allocate_info, &command)
	ctx.last_result = result
	if result != .SUCCESS {
		return .Command_Buffer_Create_Failed
	}
	defer if !submission_wait_failed(ctx) {
		vulkan.FreeCommandBuffers(ctx.device, pool, 1, &command)
	}

	begin_info := vulkan.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
		flags = {.ONE_TIME_SUBMIT},
	}
	result = vulkan.BeginCommandBuffer(command, &begin_info)
	ctx.last_result = result
	if result != .SUCCESS {
		return .Command_Record_Failed
	}
	submission_sample_begin(ctx, command, ctx.has_dedicated_transfer ? .SDMA : .Dense, label = "one-shot-copy", transfer = ctx.has_dedicated_transfer)
	defer submission_sample_release(ctx, command)
	gpu_trace_begin(ctx, command, queue, ctx.has_dedicated_transfer ? .SDMA : .Dense)

	before := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.MEMORY_WRITE},
		dstAccessMask = {.TRANSFER_READ, .TRANSFER_WRITE},
	}
	vulkan.CmdPipelineBarrier(command, {.ALL_COMMANDS}, {.TRANSFER}, {}, 1, &before, 0, nil, 0, nil)

	for copy in copies {
		region := vulkan.BufferCopy {
			srcOffset = vulkan.DeviceSize(copy.src.base+copy.src_offset),
			dstOffset = vulkan.DeviceSize(copy.dst.base+copy.dst_offset),
			size      = vulkan.DeviceSize(copy.size),
		}
		gpu_zone(ctx, command, transfer_name(copy.dst, copy.src), copy.size)
		vulkan.CmdCopyBuffer(command, copy.src.handle, copy.dst.handle, 1, &region)
	}

	if !ctx.has_dedicated_transfer {
		after := vulkan.MemoryBarrier {
			sType         = .MEMORY_BARRIER,
			srcAccessMask = {.TRANSFER_WRITE},
			dstAccessMask = {.MEMORY_READ, .MEMORY_WRITE},
		}
		vulkan.CmdPipelineBarrier(command, {.TRANSFER}, {.ALL_COMMANDS}, {}, 1, &after, 0, nil, 0, nil)
	}
	if to_host {
		record_host_read_barrier(command, {.TRANSFER}, {.TRANSFER_WRITE})
	}

	submission_sample_end(ctx, command)
	gpu_trace_end(ctx, command)
	result = vulkan.EndCommandBuffer(command)
	ctx.last_result = result
	if result != .SUCCESS {
		return .Command_Record_Failed
	}
	return submit_and_wait(ctx, command, queue)
}

// read_ranges copies `ranges` of device buffers, one after the other, into `dst`.
// `staging` is a mapped buffer of the caller. Each submission moves at most
// TRANSFER_CHUNK_BYTES, whatever the number of ranges.
read_ranges :: proc(ctx: ^Compute_Context, staging: ^Buffer, ranges: []Buffer_Range, dst: []u8) -> Vk_Error {
	return transfer_ranges(ctx, staging, ranges, dst, .Download)
}

// write_ranges is the inverse of read_ranges.
write_ranges :: proc(ctx: ^Compute_Context, staging: ^Buffer, ranges: []Buffer_Range, src: []u8) -> Vk_Error {
	return transfer_ranges(ctx, staging, ranges, src, .Upload)
}

@(private)
TRANSFER_RANGES_PER_SUBMIT :: 128

@(private)
transfer_ranges :: proc(
	ctx: ^Compute_Context, staging: ^Buffer, ranges: []Buffer_Range, bytes: []u8, direction: Transfer_Direction,
) -> Vk_Error {
	if staging == nil || staging.mapped == nil {
		return .Invalid_Buffer_Size
	}
	total: u64
	for range in ranges {
		total += range.size
	}
	if total != u64(len(bytes)) {
		return .Buffer_Too_Small
	}
	capacity := transfer_chunk_bytes(staging.size)
	copies: [TRANSFER_RANGES_PER_SUBMIT]Buffer_Copy
	index, done, moved := 0, u64(0), u64(0)
	for index < len(ranges) {
		count, filled := 0, u64(0)
		for index < len(ranges) && count < len(copies) && filled < capacity {
			range := ranges[index]
			size := min(range.size-done, capacity-filled)
			if size > 0 {
				copies[count] = {staging, range.buffer, filled, range.offset+done, size}
				if direction == .Upload {
					copies[count] = {range.buffer, staging, range.offset+done, filled, size}
				}
				count += 1
			}
			filled += size
			done += size
			if done == range.size {
				index += 1
				done = 0
			}
		}
		if filled == 0 {
			break
		}
		part := bytes[moved:][:filled]
		if direction == .Upload {
			mem.copy_non_overlapping(staging.mapped, raw_data(part), len(part))
		}
		copy_buffer_regions(ctx, copies[:count]) or_return
		if direction == .Download {
			mem.copy_non_overlapping(raw_data(part), staging.mapped, len(part))
		}
		trace_host_copy_bytes(filled)
		moved += filled
	}
	return .None
}

// Makes compute and transfer writes visible to host reads after submission completes.
cmd_barrier_host_read :: proc(command: ^Command) {
	record_host_read_barrier(command.buffer, {.COMPUTE_SHADER, .TRANSFER}, {.SHADER_WRITE, .TRANSFER_WRITE})
}

@(private)
record_host_read_barrier :: proc(
	command: vulkan.CommandBuffer,
	stages: vulkan.PipelineStageFlags,
	writes: vulkan.AccessFlags,
) {
	barrier := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = writes,
		dstAccessMask = {.HOST_READ},
	}
	vulkan.CmdPipelineBarrier(command, stages, {.HOST}, {}, 1, &barrier, 0, nil, 0, nil)
}

// Zeroes `size` bytes of `buffer` from `offset`; a size of zero runs to the end
// of the buffer. Offset and size must be multiples of four. Mapped buffers are
// cleared with memset. Device_Local buffers are cleared on the GPU in bounded
// one-shot submissions, so no staging buffer is needed and no single fill
// submission sweeps the whole buffer.
zero_buffer :: proc(
	ctx: ^Compute_Context,
	buffer: ^Buffer,
	offset: u64 = 0,
	size: u64 = 0,
) -> Vk_Error {
	ensure(offset%4 == 0 && size%4 == 0, "zero range must be 4-byte aligned")
	if offset > buffer.size || size > buffer.size - offset {
		return .Buffer_Too_Small
	}
	if buffer.mapped != nil {
		length := size == 0 ? buffer.size - offset : size
		mem.zero(rawptr(uintptr(buffer.mapped) + uintptr(offset)), int(length))
		return .None
	}
	length := size == 0 ? buffer.size - offset : size
	done: u64 = 0
	for done < length {
		chunk := transfer_chunk_bytes(length - done)
		if err := zero_buffer_range(ctx, buffer, offset + done, chunk); err != .None {
			return err
		}
		done += chunk
	}
	return .None
}

@(private)
zero_buffer_range :: proc(
	ctx: ^Compute_Context,
	buffer: ^Buffer,
	offset: u64,
	size: u64,
) -> Vk_Error {
	command, begin_err := cmd_begin(ctx)
	if begin_err != .None {
		return begin_err
	}
	before := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.MEMORY_WRITE},
		dstAccessMask = {.TRANSFER_WRITE},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.ALL_COMMANDS}, {.TRANSFER}, {}, 1, &before, 0, nil, 0, nil)
	if fill_err := cmd_fill_buffer(&command, buffer, offset, size); fill_err != .None {
		cmd_cancel(&command)
		return fill_err
	}
	after := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.TRANSFER_WRITE},
		dstAccessMask = {.MEMORY_READ, .SHADER_READ, .SHADER_WRITE},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.TRANSFER}, {.ALL_COMMANDS}, {}, 1, &after, 0, nil, 0, nil)
	return cmd_end_and_submit(&command)
}

@(private)
select_memory_type :: proc(
	memory: ^vulkan.PhysicalDeviceMemoryProperties,
	type_bits: u32,
	size: u64,
	kind: Buffer_Kind,
) -> (memory_type: u32, found: bool) {
	required: vulkan.MemoryPropertyFlags = {.HOST_VISIBLE, .HOST_COHERENT}
	if kind == .Device_Local {
		required = {.DEVICE_LOCAL}
	}
	best_score := -1
	best_heap_size: u64
	for index in 0 ..< memory.memoryTypeCount {
		if type_bits & (u32(1) << index) == 0 {
			continue
		}
		candidate := memory.memoryTypes[index]
		flags := candidate.propertyFlags
		heap_size := u64(memory.memoryHeaps[candidate.heapIndex].size)
		if !(required <= flags) || size > heap_size ||
		   ((kind == .Staging_GTT || kind == .Device_GTT) && .DEVICE_LOCAL in flags) {
			continue
		}
		score := 0
		switch kind {
		case .Device_Local:
			score = int(.HOST_VISIBLE not_in flags)
		case .Host_Visible, .Staging, .Staging_GTT:
			score = int(.DEVICE_LOCAL not_in flags)
		case .Device_GTT:
			// The device reads cached host memory slower: it must snoop.
			score = int(.HOST_CACHED not_in flags)
		case .Readback:
			score = 2 * int(.HOST_CACHED in flags) + int(.DEVICE_LOCAL not_in flags)
		case .Device_Mapped:
			// The BAR heap is the small host-visible part of VRAM. A larger
			// buffer lands in system memory through the BAR aperture and pays
			// the PCIe round trip on each cache-line write, so prefer a
			// device-local host-visible type when it can hold the buffer and
			// a plain host-visible type otherwise.
			score = int(.DEVICE_LOCAL in flags)*2 + int(.HOST_CACHED not_in flags)
		}
		if score > best_score || (score == best_score && heap_size > best_heap_size) {
			memory_type = index
			best_score = score
			best_heap_size = heap_size
		}
	}
	return memory_type, best_score >= 0
}

// Moves `bytes` through a staging buffer for a device-local target.
@(private)
staged_transfer :: proc(
	ctx: ^Compute_Context,
	target: ^Buffer,
	bytes: []u8,
	direction: Transfer_Direction,
) -> Vk_Error {
	staging_usage: vulkan.BufferUsageFlags
	switch direction {
	case .Upload:
		staging_usage = {.TRANSFER_SRC}
	case .Download:
		staging_usage = {.TRANSFER_DST}
	}
	staging, create_err := create_buffer(ctx, u64(len(bytes)), .Staging, staging_usage)
	if create_err != .None {
		return create_err
	}
	defer destroy_buffer(ctx, &staging)

	switch direction {
	case .Upload:
		mem.copy(staging.mapped, raw_data(bytes), len(bytes))
		return copy_buffer(ctx, target, &staging, u64(len(bytes)))
	case .Download:
		if err := copy_buffer(ctx, &staging, target, u64(len(bytes))); err != .None {
			return err
		}
		mem.copy(raw_data(bytes), staging.mapped, len(bytes))
		return .None
	}
	return .None
}
