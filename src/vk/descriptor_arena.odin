package vk

import "vendor:vulkan"

// A resettable descriptor pool for storage-buffer sets. Model executors create
// one arena per decode/prefill scope, bind buffers with one call per dispatch
// and reset the whole arena instead of freeing sets one by one.
Descriptor_Arena :: struct {
	pool:         vulkan.DescriptorPool,
	max_sets:     u32,
	max_buffers:  u32,
	sets_used:    u32,
	buffers_used: u32,
}

// Creates an arena able to hand out `max_sets` sets and `max_buffers` storage
// buffer bindings in total between resets.
descriptor_arena_create :: proc(
	ctx: ^Compute_Context,
	max_sets: u32,
	max_buffers: u32,
) -> (arena: Descriptor_Arena, err: Vk_Error) {
	if max_sets == 0 || max_buffers == 0 {
		return {}, .Invalid_Binding_Count
	}
	pool_size := vulkan.DescriptorPoolSize {
		type            = .STORAGE_BUFFER,
		descriptorCount = max_buffers,
	}
	info := vulkan.DescriptorPoolCreateInfo {
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		maxSets       = max_sets,
		poolSizeCount = 1,
		pPoolSizes    = &pool_size,
	}
	result := vulkan.CreateDescriptorPool(ctx.device, &info, nil, &arena.pool)
	ctx.last_result = result
	if result != .SUCCESS {
		return {}, .Descriptor_Pool_Create_Failed
	}
	arena.max_sets = max_sets
	arena.max_buffers = max_buffers
	return arena, .None
}

descriptor_arena_destroy :: proc(ctx: ^Compute_Context, arena: ^Descriptor_Arena) {
	if arena == nil || submission_wait_failed(ctx) {
		return
	}
	if arena.pool != 0 {
		vulkan.DestroyDescriptorPool(ctx.device, arena.pool, nil)
	}
	arena^ = {}
}

// Invalidates every set handed out so far. The GPU must be done with them.
descriptor_arena_reset :: proc(ctx: ^Compute_Context, arena: ^Descriptor_Arena) -> Vk_Error {
	result := vulkan.ResetDescriptorPool(ctx.device, arena.pool, {})
	ctx.last_result = result
	if result != .SUCCESS {
		return .Descriptor_Pool_Create_Failed
	}
	arena.sets_used = 0
	arena.buffers_used = 0
	return .None
}

// Allocates one set shaped by `pipeline`. Fails with `Descriptor_Set_Allocate_Failed`
// when the arena's set or binding budget is spent, without touching the pool.
descriptor_arena_allocate :: proc(
	ctx: ^Compute_Context,
	arena: ^Descriptor_Arena,
	pipeline: ^Compute_Pipeline,
) -> (set: vulkan.DescriptorSet, err: Vk_Error) {
	if pipeline.push_descriptors || arena.sets_used >= arena.max_sets || arena.buffers_used + u32(pipeline.bindings) > arena.max_buffers {
		return {}, .Descriptor_Set_Allocate_Failed
	}
	allocate_info := vulkan.DescriptorSetAllocateInfo {
		sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
		descriptorPool     = arena.pool,
		descriptorSetCount = 1,
		pSetLayouts        = &pipeline.descriptor_set_layout,
	}
	result := vulkan.AllocateDescriptorSets(ctx.device, &allocate_info, &set)
	ctx.last_result = result
	if result != .SUCCESS {
		return {}, .Descriptor_Set_Allocate_Failed
	}
	arena.sets_used += 1
	arena.buffers_used += u32(pipeline.bindings)
	return set, .None
}

// Allocates a set for `pipeline` and binds `buffers[i]` to binding `i`.
// The buffer count must match the pipeline's binding count.
descriptor_arena_bind :: proc(
	ctx: ^Compute_Context,
	arena: ^Descriptor_Arena,
	pipeline: ^Compute_Pipeline,
	buffers: []^Buffer,
) -> (set: vulkan.DescriptorSet, err: Vk_Error) {
	if len(buffers) != pipeline.bindings {
		return {}, .Invalid_Binding_Count
	}
	set = descriptor_arena_allocate(ctx, arena, pipeline) or_return
	update_descriptor_buffers(ctx, set, buffers) or_return
	return set, .None
}

// Like `descriptor_arena_bind`, for sub-buffer windows.
descriptor_arena_bind_ranges :: proc(
	ctx: ^Compute_Context,
	arena: ^Descriptor_Arena,
	pipeline: ^Compute_Pipeline,
	ranges: []Buffer_Range,
) -> (set: vulkan.DescriptorSet, err: Vk_Error) {
	if len(ranges) != pipeline.bindings {
		return {}, .Invalid_Binding_Count
	}
	set = descriptor_arena_allocate(ctx, arena, pipeline) or_return
	update_descriptor_ranges(ctx, set, ranges) or_return
	return set, .None
}
