package vk

import "../tracy"
import "core:mem"
import "vendor:vulkan"

// SPARSE_BLOCK_BYTES is the unit in which a sparse buffer gains and loses
// memory: small enough to follow memory pressure closely, large enough to keep
// the allocation count low and the page-table entries big.
SPARSE_BLOCK_BYTES :: u64(32) << 20

// Sparse_Buffer is a buffer whose address range is fixed while the memory
// behind it comes and goes block by block. Descriptors and recorded commands
// stay valid across every change. The shaders must never touch an unbacked
// block. Requires `caps.sparse_buffers`.
Sparse_Buffer :: struct {
	using buffer: Buffer,
	block_bytes:  u64,
	memory_type:  u32,
	// blocks[i].memory is zero while the block is unbacked.
	blocks:       []Buffer,
	backed_bytes: u64,
}

create_sparse_buffer :: proc(
	ctx: ^Compute_Context,
	size: u64,
	allocator := context.allocator,
	block_bytes: u64 = SPARSE_BLOCK_BYTES,
) -> (sparse: Sparse_Buffer, err: Vk_Error) {
	if size == 0 || block_bytes == 0 {
		return {}, .Invalid_Buffer_Size
	}
	if !ctx.caps.sparse_buffers {
		return {}, .Device_Unsupported
	}
	requirements: vulkan.MemoryRequirements
	sparse.handle, requirements = create_sparse_handle(ctx, size) or_return
	alignment := max(u64(requirements.alignment), 1)
	sparse.block_bytes = (block_bytes+alignment-1)/alignment*alignment
	sparse.size = u64(requirements.size)
	sparse.kind = .Device_Local
	found: bool
	sparse.memory_type, found = select_memory_type(&ctx.memory_properties, requirements.memoryTypeBits, sparse.block_bytes, .Device_Local)
	blocks, alloc_err := make([]Buffer, int((sparse.size+sparse.block_bytes-1)/sparse.block_bytes), allocator)
	if !found || alloc_err != nil {
		delete(blocks, allocator)
		vulkan.DestroyBuffer(ctx.device, sparse.handle, nil)
		return {}, found ? .Memory_Allocate_Failed : .Device_Unsupported
	}
	sparse.blocks = blocks
	when tracy.ENABLED {
		sparse.trace.use = mem_current_use
	}
	return sparse, .None
}

@(private)
create_sparse_handle :: proc(ctx: ^Compute_Context, size: u64) -> (handle: vulkan.Buffer, requirements: vulkan.MemoryRequirements, err: Vk_Error) {
	families := [2]u32{ctx.compute_family, ctx.transfer_family}
	shared := ctx.has_dedicated_transfer
	info := vulkan.BufferCreateInfo {
		sType                 = .BUFFER_CREATE_INFO,
		flags                 = {.SPARSE_BINDING, .SPARSE_RESIDENCY},
		size                  = vulkan.DeviceSize(size),
		usage                 = {.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST},
		sharingMode           = shared ? .CONCURRENT : .EXCLUSIVE,
		queueFamilyIndexCount = shared ? 2 : 0,
		pQueueFamilyIndices   = shared ? &families[0] : nil,
	}
	ctx.last_result = vulkan.CreateBuffer(ctx.device, &info, nil, &handle)
	if ctx.last_result != .SUCCESS {
		return 0, {}, .Buffer_Create_Failed
	}
	vulkan.GetBufferMemoryRequirements(ctx.device, handle, &requirements)
	return handle, requirements, .None
}

// SPARSE_MAX_ALIGNMENT is the largest page that `create_unbacked_buffer` accepts.
SPARSE_MAX_ALIGNMENT :: u64(64) << 10

// device_gtt_supported reports whether storage buffers, and sparse ones when the
// device has them, can have system memory of the kind Device_GTT. The memory
// types of a buffer depend only on its flags and usage, so one probe is enough.
device_gtt_supported :: proc(ctx: ^Compute_Context) -> bool {
	probe, err := create_buffer(ctx, SPARSE_MAX_ALIGNMENT, .Device_GTT)
	if err != .None {
		return false
	}
	destroy_buffer(ctx, &probe)
	if !ctx.caps.sparse_buffers {
		return true
	}
	handle, requirements, sparse_err := create_sparse_handle(ctx, SPARSE_MAX_ALIGNMENT)
	if sparse_err != .None {
		return false
	}
	vulkan.DestroyBuffer(ctx.device, handle, nil)
	_, found := select_memory_type(&ctx.memory_properties, requirements.memoryTypeBits, SPARSE_MAX_ALIGNMENT, .Device_GTT)
	return found
}

// create_unbacked_buffer makes a device buffer with a fixed address range and no
// memory. `back_ranges` puts memory of `kind`, which is Device_Local or
// Device_GTT, behind parts of it; offsets and sizes must be
// multiples of SPARSE_MAX_ALIGNMENT. Free it with `destroy_buffer`.
create_unbacked_buffer :: proc(ctx: ^Compute_Context, size: u64, kind := Buffer_Kind.Device_Local) -> (buffer: Buffer, err: Vk_Error) {
	ensure(kind == .Device_Local || kind == .Device_GTT, "an unbacked buffer cannot be mapped")
	if size == 0 || size%SPARSE_MAX_ALIGNMENT != 0 {
		return {}, .Invalid_Buffer_Size
	}
	if !ctx.caps.sparse_buffers {
		return {}, .Device_Unsupported
	}
	requirements: vulkan.MemoryRequirements
	buffer.handle, requirements = create_sparse_handle(ctx, size) or_return
	if SPARSE_MAX_ALIGNMENT%max(u64(requirements.alignment), 1) != 0 {
		vulkan.DestroyBuffer(ctx.device, buffer.handle, nil)
		return {}, .Device_Unsupported
	}
	buffer.size = size
	buffer.kind = kind
	return buffer, .None
}

Backed_Range :: struct {
	buffer:       ^Buffer,
	offset, size: u64,
}

// back_ranges allocates one block of memory and puts it behind `ranges`, in
// order. All their buffers must have the same kind. One block for many ranges keeps the number of allocations low, because
// the kernel visits each of them at each submission.
back_ranges :: proc(ctx: ^Compute_Context, ranges: []Backed_Range) -> (block: Buffer, err: Vk_Error) {
	total: u64
	for range in ranges {
		ensure(range.buffer.kind == ranges[0].buffer.kind, "one block has one kind of memory")
		total += range.size
	}
	if total == 0 {
		return {}, .Invalid_Buffer_Size
	}
	submission_status(ctx) or_return
	requirements: vulkan.MemoryRequirements
	vulkan.GetBufferMemoryRequirements(ctx.device, ranges[0].buffer.handle, &requirements)
	memory_type, found := select_memory_type(&ctx.memory_properties, requirements.memoryTypeBits, total, ranges[0].buffer.kind)
	if !found {
		return {}, .Device_Unsupported
	}
	allocate := vulkan.MemoryAllocateInfo {
		sType           = .MEMORY_ALLOCATE_INFO,
		allocationSize  = vulkan.DeviceSize(total),
		memoryTypeIndex = memory_type,
	}
	when tracy.ENABLED {
		block.trace.use = mem_current_use
	}
	ctx.last_result = allocate_buffer_memory(ctx, &block, &allocate)
	if ctx.last_result != .SUCCESS {
		return {}, .Memory_Allocate_Failed
	}
	block.size = total
	block.kind = ranges[0].buffer.kind
	if err = bind_ranges(ctx, ranges, block.memory); err != .None {
		// free_backing keeps the memory when a page may still point at it.
		free_backing(ctx, &block)
		return {}, err
	}
	return block, .None
}

// unback_ranges takes `block` away from the `ranges` that it backs and frees it.
// The GPU must have finished with them.
unback_ranges :: proc(ctx: ^Compute_Context, ranges: []Backed_Range, block: ^Buffer) -> Vk_Error {
	submission_status(ctx) or_return
	bind_ranges(ctx, ranges, 0) or_return
	free_backing(ctx, block)
	return .None
}

// free_backing frees a block whose buffers are destroyed or no longer use it.
free_backing :: proc(ctx: ^Compute_Context, block: ^Buffer) {
	if block.memory == 0 || submission_wait_failed(ctx) {
		return
	}
	free_buffer_memory(ctx, block)
	block^ = {}
}

@(private)
bind_ranges :: proc(ctx: ^Compute_Context, ranges: []Backed_Range, memory: vulkan.DeviceMemory) -> Vk_Error {
	binds := make([]vulkan.SparseMemoryBind, len(ranges), context.temp_allocator)
	infos := make([]vulkan.SparseBufferMemoryBindInfo, len(ranges), context.temp_allocator)
	offset: u64
	for range, index in ranges {
		binds[index] = {
			resourceOffset = vulkan.DeviceSize(range.offset),
			size           = vulkan.DeviceSize(range.size),
			memory         = memory,
			memoryOffset   = memory == 0 ? 0 : vulkan.DeviceSize(offset),
		}
		infos[index] = {buffer = range.buffer.handle, bindCount = 1, pBinds = &binds[index]}
		offset += range.size
	}
	return sparse_submit(ctx, infos)
}

// sparse_block_size is the bytes block `index` covers; the last one is short.
sparse_block_size :: proc(sparse: ^Sparse_Buffer, index: int) -> u64 {
	return min(sparse.block_bytes, sparse.size-u64(index)*sparse.block_bytes)
}

// sparse_set_backed gives memory to the listed blocks, or takes it away, and
// waits for the change. Blocks already in the wanted state are skipped. When
// memory runs out while backing, the blocks that got some stay backed and the
// error is returned. The GPU must have finished with blocks that lose memory.
sparse_set_backed :: proc(ctx: ^Compute_Context, sparse: ^Sparse_Buffer, indices: []int, backed: bool) -> Vk_Error {
	if err := submission_status(ctx); err != .None {
		return err
	}
	binds := make([dynamic]vulkan.SparseMemoryBind, 0, len(indices), context.temp_allocator)
	changed := make([dynamic]int, 0, len(indices), context.temp_allocator)
	alloc_err := Vk_Error.None
	for index in indices {
		block := &sparse.blocks[index]
		if (block.memory != 0) == backed {
			continue
		}
		if backed {
			allocate := vulkan.MemoryAllocateInfo {
				sType           = .MEMORY_ALLOCATE_INFO,
				allocationSize  = vulkan.DeviceSize(sparse_block_size(sparse, index)),
				memoryTypeIndex = sparse.memory_type,
			}
			when tracy.ENABLED {
				mem_use(sparse.trace.use)
			}
			ctx.last_result = allocate_buffer_memory(ctx, block, &allocate)
			if ctx.last_result != .SUCCESS {
				block^ = {}
				alloc_err = .Memory_Allocate_Failed
				break
			}
		}
		append(&binds, vulkan.SparseMemoryBind {
			resourceOffset = vulkan.DeviceSize(u64(index)*sparse.block_bytes),
			size           = vulkan.DeviceSize(sparse_block_size(sparse, index)),
			memory         = backed ? block.memory : 0,
		})
		append(&changed, index)
	}
	if len(binds) == 0 {
		return alloc_err
	}
	if err := sparse_bind(ctx, sparse, binds[:]); err != .None {
		// Unbound memory is only freed when no page may still point at it.
		if backed && err != .Device_Lost && err != .Submit_Timed_Out {
			for index in changed {
				free_buffer_memory(ctx, &sparse.blocks[index])
				sparse.blocks[index] = {}
			}
		}
		return err
	}
	for index in changed {
		size := sparse_block_size(sparse, index)
		if backed {
			sparse.backed_bytes += size
			continue
		}
		sparse.backed_bytes -= size
		free_buffer_memory(ctx, &sparse.blocks[index])
		sparse.blocks[index] = {}
	}
	return alloc_err
}

@(private)
sparse_bind :: proc(ctx: ^Compute_Context, sparse: ^Sparse_Buffer, binds: []vulkan.SparseMemoryBind) -> Vk_Error {
	buffer_bind := vulkan.SparseBufferMemoryBindInfo {
		buffer    = sparse.handle,
		bindCount = u32(len(binds)),
		pBinds    = raw_data(binds),
	}
	return sparse_submit(ctx, {buffer_bind})
}

// sparse_submit runs the binds and waits for them.
@(private)
sparse_submit :: proc(ctx: ^Compute_Context, buffers: []vulkan.SparseBufferMemoryBindInfo) -> Vk_Error {
	fence_info := vulkan.FenceCreateInfo{sType = .FENCE_CREATE_INFO}
	fence: vulkan.Fence
	ctx.last_result = vulkan.CreateFence(ctx.device, &fence_info, nil, &fence)
	if ctx.last_result != .SUCCESS {
		return .Command_Buffer_Create_Failed
	}
	info := vulkan.BindSparseInfo {
		sType           = .BIND_SPARSE_INFO,
		bufferBindCount = u32(len(buffers)),
		pBufferBinds    = raw_data(buffers),
	}
	result := vulkan.QueueBindSparse(ctx.queue, 1, &info, fence)
	ctx.last_result = result
	if result != .SUCCESS {
		vulkan.DestroyFence(ctx.device, fence, nil)
		return submission_error(ctx, result)
	}
	err := wait_for_submission(ctx, &fence, "sparse bind")
	if err == .None {
		vulkan.DestroyFence(ctx.device, fence, nil)
	}
	return err
}

destroy_sparse_buffer :: proc(ctx: ^Compute_Context, sparse: ^Sparse_Buffer, allocator: mem.Allocator) {
	if sparse.handle == 0 || submission_wait_failed(ctx) {
		return
	}
	vulkan.DestroyBuffer(ctx.device, sparse.handle, nil)
	for &block in sparse.blocks {
		if block.memory != 0 {
			free_buffer_memory(ctx, &block)
		}
	}
	delete(sparse.blocks, allocator)
	sparse^ = {}
}
