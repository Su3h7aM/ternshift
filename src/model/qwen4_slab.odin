package model

import "core:math"
import "core:mem"
import "core:slice"

// QWEN4_SLAB_CLASS_BYTES rounds slot sizes into classes when a model has
// experts of different sizes. A single-size model keeps its exact record size.
@(private)
QWEN4_SLAB_CLASS_BYTES :: u64(64 << 10)

// Qwen4_Expert_Part is one byte range of an expert record.
@(private)
Qwen4_Expert_Part :: struct {
	offset: u64,
	size:   u64,
}

// Qwen4_Expert_Record describes one routed expert's slot layout. A FITQ
// loader fills `gate_up` and `down` with `fused_gate_up = true`, or `gate`,
// `up` and `down` with `fused_gate_up = false`. `total` is the real record
// length to copy. `qwen4_slab_init` fills `stride` and `class`.
@(private)
Qwen4_Expert_Record :: struct {
	fused_gate_up: bool,
	gate:          Qwen4_Expert_Part,
	up:            Qwen4_Expert_Part,
	gate_up:       Qwen4_Expert_Part,
	down:          Qwen4_Expert_Part,
	total:         u64,
	stride:        u64,
	class:         int,
}

@(private)
Qwen4_Slab_Layout :: struct {
	slab_stride:      u64,
	fused_gate_up:    bool,
	gate_offset:      u64,
	up_offset:        u64,
	down_offset:      u64,
	gate_up_offset:   u64,
	gate_capacity:    u64,
	up_capacity:      u64,
	down_capacity:    u64,
	gate_up_capacity: u64,
}

@(private)
Qwen4_Slab_Class :: struct {
	stride:   u64,
	sample:   Qwen4_Expert_Record,
	first:    int,
	capacity: int,
	count:    int,
	next:     int,
	bias:     int,
	layers:   int,
	chunks:   int,
}

@(private)
Qwen4_Slab_Packing :: struct {
	records:    []Qwen4_Expert_Record,
	alignment:  u64,
	limit:      int,
	per_chunk:  int,
	expandable: bool,
}

// qwen4_expert_records_from_weights builds the record table of a GGUF model.
// Every expert of one block has the same separated gate, up and down layout.
@(private)
qwen4_expert_records_from_weights :: proc(
	weights: ^Qwen4_Weights, alignment: u64, allocator := context.allocator, loc := #caller_location,
) -> (records: []Qwen4_Expert_Record, err: Qwen4_Error) {
	if weights == nil || weights.cfg.trunk_block_count <= 0 || weights.cfg.expert_count <= 0 {
		return nil, .Invalid_Argument
	}
	experts := weights.cfg.trunk_block_count*weights.cfg.expert_count
	result, alloc_err := make([]Qwen4_Expert_Record, experts, allocator, loc)
	if alloc_err != nil {
		return nil, .Out_Of_Memory
	}
	for &block, layer in weights.blocks[:weights.cfg.trunk_block_count] {
		gate := u64(qwen4_vk_hybrid_gpu_expert_slice_bytes(block.ffn_gate_exps))
		up := u64(qwen4_vk_hybrid_gpu_expert_slice_bytes(block.ffn_up_exps))
		down := u64(qwen4_vk_hybrid_gpu_expert_slice_bytes(block.ffn_down_exps))
		if gate == 0 || up == 0 || down == 0 {
			delete(result, allocator, loc)
			return nil, .Invalid_Tensor_Shape
		}
		layout := qwen4_slab_layout(gate, up, down, alignment)
		record := Qwen4_Expert_Record {
			gate = {offset = layout.gate_offset, size = layout.gate_capacity},
			up   = {offset = layout.up_offset, size = layout.up_capacity},
			down = {offset = layout.down_offset, size = layout.down_capacity},
			total = layout.slab_stride,
		}
		for expert in 0 ..< weights.cfg.expert_count {
			result[layer*weights.cfg.expert_count+expert] = record
		}
	}
	return result, .None
}

@(private)
qwen4_slab_init :: proc(
	manager: ^Residency_Manager, packing: Qwen4_Slab_Packing, available: u64, loc := #caller_location,
	profile: ^Residency_Profile = nil,
) -> Qwen4_Error {
	if len(packing.records) != manager.layer_count*manager.expert_count || packing.per_chunk <= 0 ||
	   packing.alignment < 16 {
		return .Invalid_Argument
	}
	records := packing.records
	for &record in records {
		if !qwen4_record_valid(record) {
			return .Invalid_Argument
		}
		record.class = -1
		record.stride = 0
	}
	mixed_layer := false
	for layer in 0 ..< manager.layer_count {
		first := &records[layer*manager.expert_count]
		for expert in 1 ..< manager.expert_count {
			if !qwen4_record_equal(first^, records[layer*manager.expert_count+expert]) {
				mixed_layer = true
				break
			}
		}
		if mixed_layer {
			break
		}
	}
	manager.records = records
	manager.variable_sizes = mixed_layer
	classes, class_err := make([dynamic]Qwen4_Slab_Class, 0, 1, manager.allocator, loc)
	if class_err != nil {
		return .Out_Of_Memory
	}
	manager.pools = classes
	last_layer: [dynamic]int
	defer delete(last_layer)
	for &record, index in records {
		stride := record.total
		if mixed_layer {
			stride = qwen4_slab_round(record.total)
		}
		record.stride = stride
		class := -1
		for pool, candidate in manager.pools {
			if mixed_layer ? pool.stride == stride : qwen4_record_equal(pool.sample, record) {
				class = candidate
				break
			}
		}
		if class < 0 {
			class = len(manager.pools)
			append(&manager.pools, Qwen4_Slab_Class{stride = stride, sample = record})
			append(&last_layer, -1)
		}
		record.class = class
		manager.pools[class].capacity += 1
		layer := index/manager.expert_count
		if last_layer[class] != layer {
			manager.pools[class].layers += 1
			last_layer[class] = layer
		}
	}
	total := qwen4_slab_allocate(
		manager.pools[:], records, manager.layer_count, manager.expert_count, packing.limit, available, profile,
		mixed_layer,
	)
	if !packing.expandable {
		for &pool in manager.pools {
			pool.capacity = pool.count
		}
	}
	first := 0
	chunk_first := 0
	capacity_total := 0
	for &pool in manager.pools {
		pool.first = first
		pool.next = first
		pool.chunks = (pool.capacity+packing.per_chunk-1)/packing.per_chunk
		pool.bias = chunk_first*packing.per_chunk-first
		chunk_first += pool.chunks
		first += pool.capacity
		capacity_total += pool.capacity
	}
	manager.total_capacity = capacity_total
	manager.total_slabs = total
	manager.pool_chunks = chunk_first
	manager.slabs_per_chunk = packing.per_chunk
	layer_layouts, layout_err := make([]Qwen4_Slab_Layout, manager.layer_count, manager.allocator, loc)
	if layout_err != nil {
		return .Out_Of_Memory
	}
	manager.layer_layouts = layer_layouts
	layer_class, class_err2 := make([]i32, manager.layer_count, manager.allocator, loc)
	if class_err2 != nil {
		return .Out_Of_Memory
	}
	manager.layer_class = layer_class
	layer_pools, pools_err := make([]^Qwen4_Slab_Class, manager.layer_count, manager.allocator, loc)
	if pools_err != nil {
		return .Out_Of_Memory
	}
	manager.layer_pools = layer_pools
	for layer in 0 ..< manager.layer_count {
		first_record := &records[layer*manager.expert_count]
		uniform := true
		for expert in 1 ..< manager.expert_count {
			if !qwen4_record_equal(first_record^, records[layer*manager.expert_count+expert]) {
				uniform = false
				break
			}
		}
		manager.layer_layouts[layer] = qwen4_record_layout(first_record^)
		manager.layer_class[layer] = i32(first_record.class) if uniform else i32(-1)
		manager.layer_pools[layer] = &manager.pools[first_record.class]
	}
	manager.warm_start = profile != nil && len(profile.scores) == len(records)
	return .None
}

@(private)
qwen4_slab_round :: proc(total: u64) -> u64 {
	return qwen4_vk_hybrid_align_up(total, QWEN4_SLAB_CLASS_BYTES)
}

@(private)
qwen4_record_valid :: proc(record: Qwen4_Expert_Record) -> bool {
	if record.total == 0 || record.total%4 != 0 || record.total > u64(max(int)) {
		return false
	}
	if record.fused_gate_up {
		return qwen4_part_valid(record.gate_up, record.total) && qwen4_part_valid(record.down, record.total)
	}
	return qwen4_part_valid(record.gate, record.total) &&
	       qwen4_part_valid(record.up, record.total) &&
	       qwen4_part_valid(record.down, record.total)
}

@(private)
qwen4_part_valid :: proc(part: Qwen4_Expert_Part, total: u64) -> bool {
	return part.size > 0 && part.offset%16 == 0 && part.offset <= total && part.size <= total-part.offset
}

@(private)
qwen4_record_equal :: proc(a, b: Qwen4_Expert_Record) -> bool {
	return a.fused_gate_up == b.fused_gate_up && a.gate == b.gate && a.up == b.up &&
	       a.gate_up == b.gate_up && a.down == b.down && a.total == b.total
}

@(private)
qwen4_record_layout :: proc(record: Qwen4_Expert_Record) -> Qwen4_Slab_Layout {
	if record.fused_gate_up {
		return {
			slab_stride      = record.stride,
			fused_gate_up    = true,
			gate_up_offset   = record.gate_up.offset,
			gate_up_capacity = record.gate_up.size,
			down_offset      = record.down.offset,
			down_capacity    = record.down.size,
		}
	}
	return {
		slab_stride   = record.stride,
		gate_offset   = record.gate.offset,
		gate_capacity = record.gate.size,
		up_offset     = record.up.offset,
		up_capacity   = record.up.size,
		down_offset   = record.down.offset,
		down_capacity = record.down.size,
	}
}

@(private)
qwen4_slab_layout :: proc(gate, up, down, alignment: u64) -> Qwen4_Slab_Layout {
	gate_size := qwen4_vk_hybrid_align_up(gate+QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES, alignment)
	up_size := qwen4_vk_hybrid_align_up(up+QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES, alignment)
	down_size := qwen4_vk_hybrid_align_up(down+QWEN4_VK_HYBRID_WEIGHT_TAIL_BYTES, alignment)
	return {
		slab_stride   = gate_size+up_size+down_size,
		gate_offset   = 0,
		gate_capacity = gate_size,
		up_offset     = gate_size,
		up_capacity   = up_size,
		down_offset   = gate_size+up_size,
		down_capacity = down_size,
	}
}

@(private)
Qwen4_Slab_Rank :: struct {
	index:          int,
	layer:          int,
	expert:         int,
	score:          f32,
	stride:         u64,
	layer_selected: int,
}

@(private)
qwen4_slab_allocate :: proc(
	classes: []Qwen4_Slab_Class, records: []Qwen4_Expert_Record,
	layer_count, experts, limit: int, budget: u64, profile: ^Residency_Profile = nil,
	by_bytes := false,
) -> (total: int) {
	capacity := layer_count*experts
	if limit > 0 {
		capacity = min(capacity, limit)
	}
	for &pool in classes {
		pool.count = 0
	}
	if profile != nil && len(profile.scores) == len(records) && profile.layer_count == layer_count &&
	   profile.expert_count == experts && len(classes) > 1 {
		valid := true
		for value in profile.scores {
			if math.is_nan(value) || math.is_inf(value) || value < 0 {
				valid = false
				break
			}
		}
		if valid && qwen4_slab_allocate_ranked(classes, records, layer_count, experts, capacity, budget, profile, by_bytes) {
			for pool in classes {
				total += pool.count
			}
			return
		}
		for &pool in classes {
			pool.count = 0
		}
	}
	round_bytes: u64
	for pool in classes {
		round_bytes = saturating_add(round_bytes, u64(pool.layers)*pool.stride)
	}
	rounds := 0
	if round_bytes > 0 && budget >= round_bytes {
		rounds = min(capacity/layer_count, int(budget/round_bytes))
	}
	available := budget
	for &pool in classes {
		count := min(rounds*pool.layers, pool.capacity)
		count = min(count, capacity-total)
		fit := int(available/pool.stride) if pool.stride > 0 else 0
		if count > fit {
			count = fit
		}
		pool.count = count
		available -= u64(count)*pool.stride
		total += count
	}
	for total < capacity {
		best := -1
		for pool, index in classes {
			if pool.stride > available || pool.count >= pool.capacity {
				continue
			}
			if best < 0 ||
			   (pool.count+1)*classes[best].layers < (classes[best].count+1)*pool.layers {
				best = index
			}
		}
		if best < 0 {
			break
		}
		classes[best].count += 1
		available -= classes[best].stride
		total += 1
	}
	return
}

@(private)
qwen4_slab_allocate_ranked :: proc(
	classes: []Qwen4_Slab_Class, records: []Qwen4_Expert_Record,
	layer_count, experts, capacity: int, budget: u64, profile: ^Residency_Profile,
	by_bytes: bool,
) -> (ok: bool) {
	floor := min(RESIDENCY_DECODE_SLABS_PER_LAYER_FLOOR, capacity/layer_count)
	floor = min(floor, experts)
	selected := make([]bool, len(records), context.temp_allocator)
	row := make([]Qwen4_Slab_Rank, experts, context.temp_allocator)
	layer_selected := make([]int, layer_count, context.temp_allocator)
	remaining := budget
	total := 0
	for layer in 0 ..< layer_count {
		base := layer*experts
		for expert in 0 ..< experts {
			row[expert] = {base+expert, layer, expert, profile.scores[base+expert], records[base+expert].stride, 0}
		}
		slice.sort_by(row, proc(left, right: Qwen4_Slab_Rank) -> bool {
			if left.score != right.score {
				return left.score > right.score
			}
			return left.expert < right.expert
		})
		for entry in row[:floor] {
			class := records[entry.index].class
			if class < 0 || classes[class].count >= classes[class].capacity ||
			   classes[class].stride > remaining || total >= capacity {
				return false
			}
			remaining -= classes[class].stride
			classes[class].count += 1
			selected[entry.index] = true
			layer_selected[layer] += 1
			total += 1
		}
	}
	candidates: [dynamic]Qwen4_Slab_Rank
	defer delete(candidates)
	for index in 0 ..< len(records) {
		if selected[index] || profile.scores[index] <= 0 {
			continue
		}
		layer := index/experts
		rank_stride := records[index].stride if by_bytes else 1
		append(&candidates, {index, layer, index%experts, profile.scores[index], rank_stride, layer_selected[layer]})
	}
	slice.sort_by(candidates[:], proc(left, right: Qwen4_Slab_Rank) -> bool {
		left_ratio := f64(left.score)/f64(left.stride)
		right_ratio := f64(right.score)/f64(right.stride)
		if left_ratio != right_ratio {
			return left_ratio > right_ratio
		}
		if left.layer_selected != right.layer_selected {
			return left.layer_selected < right.layer_selected
		}
		return left.index < right.index
	})
	for entry in candidates {
		if total == capacity {
			break
		}
		class := records[entry.index].class
		if classes[class].count >= classes[class].capacity || classes[class].stride > remaining {
			continue
		}
		remaining -= classes[class].stride
		classes[class].count += 1
		selected[entry.index] = true
		total += 1
	}
	return true
}

@(private)
qwen4_layer_slab :: #force_inline proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer: int) -> ^Qwen4_Slab_Layout {
	manager := &executor.residency
	if len(manager.records) == 0 || manager.layer_class == nil || layer < 0 || layer >= len(manager.layer_class) ||
	   manager.layer_class[layer] < 0 {
		return &executor.scratch_layout
	}
	return &manager.layer_layouts[layer]
}

@(private)
qwen4_layer_uniform :: proc(manager: ^Residency_Manager, layer: int) -> bool {
	if len(manager.records) == 0 {
		return true
	}
	return manager.layer_class != nil && layer >= 0 && layer < len(manager.layer_class) && manager.layer_class[layer] >= 0
}

@(private)
qwen4_expert_record :: proc(manager: ^Residency_Manager, layer, expert: int) -> ^Qwen4_Expert_Record {
	return &manager.records[layer*manager.expert_count+expert]
}

@(private)
qwen4_slab_class_of :: proc(manager: ^Residency_Manager, slab: int) -> int {
	for pool, index in manager.pools {
		if slab >= pool.first && slab < pool.first+pool.capacity {
			return index
		}
	}
	return -1
}

@(private)
qwen4_slab_stride :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, slab: int) -> u64 {
	if len(executor.residency.pools) == 0 {
		return executor.scratch_layout.slab_stride
	}
	if class := qwen4_slab_class_of(&executor.residency, slab); class >= 0 {
		return executor.residency.pools[class].stride
	}
	return executor.scratch_layout.slab_stride
}

@(private)
qwen4_slab_pool :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, slab: int) -> Qwen4_Slab_Class {
	if len(executor.residency.pools) == 0 {
		return {stride = executor.scratch_layout.slab_stride, count = executor.residency.total_slabs}
	}
	if class := qwen4_slab_class_of(&executor.residency, slab); class >= 0 {
		return executor.residency.pools[class]
	}
	return executor.residency.pools[len(executor.residency.pools)-1]
}

@(private)
qwen4_slab_layout_for :: proc(manager: ^Residency_Manager, slab: int) -> Qwen4_Slab_Layout {
	if len(manager.pools) == 0 {
		return manager.layer_layouts != nil && len(manager.layer_layouts) > 0 ? manager.layer_layouts[0] : {}
	}
	class := qwen4_slab_class_of(manager, slab)
	if class < 0 {
		return {}
	}
	if slab < len(manager.slabs) && manager.slabs[slab].occupant {
		slab_data := manager.slabs[slab]
		record := &manager.records[int(slab_data.layer)*manager.expert_count+int(slab_data.expert)]
		return qwen4_record_layout(record^)
	}
	for record in manager.records {
		if record.class == class {
			return qwen4_record_layout(record)
		}
	}
	return {slab_stride = manager.pools[class].stride}
}

@(private)
qwen4_slab_bias :: proc(manager: ^Residency_Manager, layer: int) -> int {
	if len(manager.records) == 0 || manager.layer_class == nil || layer < 0 || layer >= len(manager.layer_class) {
		return 0
	}
	class := int(manager.layer_class[layer])
	if class >= 0 && class < len(manager.pools) {
		return manager.pools[class].bias
	}
	return 0
}

// qwen4_slab_layer_chunks returns the half-open range of slab chunks that can
// hold slabs of `layer`. A slab layout class maps its slabs to its own chunk
// range; without slab classes every layer can use every chunk.
qwen4_slab_layer_chunks :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer: int) -> (first, count: int) {
	per_chunk := qwen4_vk_hybrid_slabs_per_chunk(executor)
	if len(executor.residency.layer_pools) == 0 {
		if len(executor.slab_pool) > 0 {
			return 0, len(executor.slab_pool)
		}
		capacity := len(executor.residency.slabs)
		if capacity <= 0 {
			capacity = executor.residency.total_slabs
		}
		return 0, max(1, (capacity+per_chunk-1)/per_chunk)
	}
	pool := executor.residency.layer_pools[layer]
	first = (pool.first+pool.bias)/per_chunk
	count = max(1, pool.chunks)
	return
}

@(private)
qwen4_slab_snapshot :: proc(manager: ^Residency_Manager, mapped: rawptr) {
	slabs := manager.slab_for_expert
	if len(manager.records) == 0 {
		mem.copy(mapped, raw_data(slabs), len(slabs)*size_of(i32))
		return
	}
	dst := slice.from_ptr((^i32)(mapped), len(slabs))
	for slab, index in slabs {
		if slab < 0 {
			dst[index] = slab
			continue
		}
		class := manager.records[index].class
		dst[index] = slab+i32(manager.pools[class].bias)
	}
}
