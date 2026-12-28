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
	ctx.last_result = vulkan.CreateBuffer(ctx.device, &info, nil, &sparse.handle)
	if ctx.last_result != .SUCCESS {
		return {}, .Buffer_Create_Failed
	}
	requirements: vulkan.MemoryRequirements
	vulkan.GetBufferMemoryRequirements(ctx.device, sparse.handle, &requirements)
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
	fence_info := vulkan.FenceCreateInfo{sType = .FENCE_CREATE_INFO}
	fence: vulkan.Fence
	ctx.last_result = vulkan.CreateFence(ctx.device, &fence_info, nil, &fence)
	if ctx.last_result != .SUCCESS {
		return .Command_Buffer_Create_Failed
	}
	buffer_bind := vulkan.SparseBufferMemoryBindInfo {
		buffer    = sparse.handle,
		bindCount = u32(len(binds)),
		pBinds    = raw_data(binds),
	}
	info := vulkan.BindSparseInfo {
		sType           = .BIND_SPARSE_INFO,
		bufferBindCount = 1,
		pBufferBinds    = &buffer_bind,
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
