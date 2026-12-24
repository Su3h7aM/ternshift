package model

import "core:mem"
import "core:slice"

@(private)
Qwen4_Slab_Layout :: struct {
	slab_stride:   u64,
	gate_capacity: u64,
	up_capacity:   u64,
	down_capacity: u64,
	up_offset:     u64,
	down_offset:   u64,
}

@(private)
Qwen4_Slab_Class :: struct {
	using layout: Qwen4_Slab_Layout,
	layers, first, count, next, bias: int,
}

@(private)
Qwen4_Slab_Packing :: struct {
	blocks: []Qwen4_Block_Weights,
	alignment: u64,
	limit, per_chunk: int,
}

@(private)
qwen4_slab_init :: proc(
	manager: ^Residency_Manager, packing: Qwen4_Slab_Packing, available: u64, loc := #caller_location,
	profile: ^Residency_Profile = nil,
) -> Qwen4_Error {
	if len(packing.blocks) != manager.layer_count || packing.per_chunk <= 0 || packing.alignment < 16 {
		return .Invalid_Argument
	}
	classes, class_err := make([dynamic]Qwen4_Slab_Class, 0, manager.layer_count, manager.allocator, loc)
	if class_err != nil {
		return .Out_Of_Memory
	}
	manager.pools = classes
	layers, layer_err := make([]^Qwen4_Slab_Class, manager.layer_count, manager.allocator, loc)
	if layer_err != nil {
		return .Out_Of_Memory
	}
	manager.layer_pools = layers
	for &block, layer in packing.blocks {
		layout := qwen4_slab_layout(
			u64(qwen4_vk_hybrid_gpu_expert_slice_bytes(block.ffn_gate_exps)),
			u64(qwen4_vk_hybrid_gpu_expert_slice_bytes(block.ffn_up_exps)),
			u64(qwen4_vk_hybrid_gpu_expert_slice_bytes(block.ffn_down_exps)),
			packing.alignment,
		)
		index := 0
		for index < len(manager.pools) && manager.pools[index].layout != layout {
			index += 1
		}
		if index == len(manager.pools) {
			append(&manager.pools, Qwen4_Slab_Class{layout = layout})
		}
		manager.pools[index].layers += 1
		layers[layer] = &manager.pools[index]
	}
	manager.total_slabs, manager.pool_chunks = qwen4_slab_partition(
		manager.pools[:], manager.layer_count, manager.expert_count, packing.limit, packing.per_chunk, available,
		profile, layers,
	)
	return .None
}

@(private)
qwen4_slab_layout :: proc(gate, up, down, alignment: u64) -> Qwen4_Slab_Layout {
	gate_size := qwen4_vk_hybrid_align_up(gate+QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES, alignment)
	up_size := qwen4_vk_hybrid_align_up(up+QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES, alignment)
	down_size := qwen4_vk_hybrid_align_up(down+QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES, alignment)
	return {gate_size+up_size+down_size, gate_size, up_size, down_size, gate_size, gate_size+up_size}
}

@(private)
qwen4_slab_partition :: proc(
	classes: []Qwen4_Slab_Class, layer_count, experts, limit, per_chunk: int, budget: u64,
	profile: ^Residency_Profile = nil, layer_pools: []^Qwen4_Slab_Class = nil,
) -> (total, chunks: int) {
	round_bytes: u64
	for pool in classes {
		round_bytes += u64(pool.layers)*pool.slab_stride
	}
	capacity := layer_count*experts
	if limit > 0 {
		capacity = min(capacity, limit)
	}
	rounds := min(capacity/layer_count, int(budget/round_bytes))
	floor := RESIDENCY_DECODE_SLABS_PER_LAYER_FLOOR
	ranked: []Expert_Heat
	if len(classes) > 1 && rounds >= floor && experts > floor && len(layer_pools) == layer_count &&
	   profile != nil && profile.layer_count == layer_count && profile.expert_count == experts &&
	   len(profile.scores) == layer_count*experts {
		ranked = residency_profile_marginals(profile, floor)
	}
	defer if ranked != nil {
		delete(ranked)
	}
	if len(ranked) > 0 {
		rounds = floor
	}
	available := budget-u64(rounds)*round_bytes
	total = rounds*layer_count
	for &pool in classes {
		pool.count = rounds*pool.layers
	}
	for candidate in ranked {
		if total == capacity || candidate.score == 0 {
			break
		}
		pool := layer_pools[candidate.layer]
		if pool.slab_stride <= available {
			pool.count += 1
			available -= pool.slab_stride
			total += 1
		}
	}
	for total < capacity {
		best := -1
		for pool, index in classes {
			if pool.slab_stride > available || pool.count >= pool.layers*experts {
				continue
			}
			if best < 0 || (pool.count+1)*classes[best].layers < (classes[best].count+1)*pool.layers {
				best = index
			}
		}
		if best < 0 {
			break
		}
		classes[best].count += 1
		available -= classes[best].slab_stride
		total += 1
	}
	first := 0
	for &pool in classes {
		pool.first = first
		pool.next = first
		pool.bias = chunks*per_chunk-first
		chunks += (pool.count+per_chunk-1)/per_chunk
		first += pool.count
	}
	return
}

@(private)
qwen4_layer_slab :: #force_inline proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer: int) -> ^Qwen4_Slab_Layout {
	if len(executor.residency.layer_pools) == 0 {
		return &executor.scratch_layout
	}
	return &executor.residency.layer_pools[layer].layout
}

@(private)
qwen4_slab_pool :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, slab: int) -> Qwen4_Slab_Class {
	for pool in executor.residency.pools {
		if slab < pool.first+pool.count {
			return pool
		}
	}
	return {layout = executor.scratch_layout, count = executor.residency.total_slabs}
}

@(private)
qwen4_slab_bias :: proc(manager: ^Residency_Manager, layer: int) -> int {
	return len(manager.pools) == 0 ? 0 : manager.layer_pools[layer].bias
}

@(private)
qwen4_slab_snapshot :: proc(manager: ^Residency_Manager, mapped: rawptr) {
	slabs := manager.slab_for_expert
	if len(manager.layer_pools) == 0 {
		mem.copy(mapped, raw_data(slabs), len(slabs)*size_of(i32))
		return
	}
	dst := slice.from_ptr((^i32)(mapped), len(slabs))
	for pool, layer in manager.layer_pools {
		start := layer*manager.expert_count
		for slab, expert in slabs[start:][:manager.expert_count] {
			dst[start+expert] = slab < 0 ? slab : slab+i32(pool.bias)
		}
	}
}
