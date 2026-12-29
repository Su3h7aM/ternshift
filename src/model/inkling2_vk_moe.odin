package model

import "core:slice"
import "../tracy"
import "../vk"

@(private)
ink_vk_copy_rows :: proc(engine: ^Inkling2_Vk_Engine, dst, src: ^vk.Buffer, rows: int) -> vk.Vk_Error {
	width := u32(engine.weights.cfg.width)
	zero := engine.zero
	return ink_vk_dispatch(engine, "block_mix.spv", {zero, src, zero, zero, dst},
		{width, 0, 4, 0, 0, 0, 0, 0, width, 0, 0, 0, 0, 0, width, 0, 0}, 1, rows)
}

@(private)
ink_vk_layer_route :: proc(engine: ^Inkling2_Vk_Engine, visit: int) -> vk.Vk_Error {
	cfg := &engine.weights.cfg
	slot := &engine.slots[visit]
	physical, repeat := slot.physical, slot.repeat
	if cfg.core_end > cfg.core_start && physical == cfg.core_start {
		if repeat {
			ink_vk_copy_rows(engine, engine.bank, engine.blocks, engine.tokens*engine.block_rows) or_return
			ink_vk_copy_rows(engine, engine.tail, engine.cur, engine.tokens) or_return
			ink_vk_copy_rows(engine, engine.cur, engine.prelude, engine.tokens) or_return
		} else {
			ink_vk_copy_rows(engine, engine.prelude, engine.cur, engine.tokens) or_return
		}
	}
	vk.cmd_trace_layer(&engine.command, physical)
	ink_vk_capture(engine, visit, engine.cur)
	layer := &engine.weights.layers[physical]
	rows := (physical+cfg.block_size-1)/cfg.block_size
	store := physical%cfg.block_size == 0
	ink_vk_attention(engine, layer, slot, rows, repeat, store) or_return
	ink_vk_input(engine, layer, rows+int(store), 3, repeat, false) or_return
	return ink_vk_route(engine, visit)
}

@(private)
ink_vk_decode_layers :: proc(engine: ^Inkling2_Vk_Engine, first: int, capture, score, greedy: bool) -> (completed: int, err: vk.Vk_Error) {
	conditional := engine.ctx.caps.conditional_rendering && !capture
	used := engine.weights.layers[engine.slots[first].physical].used
	stride := 2+3*used
	ready := slice.from_ptr((^u32)(engine.ready.mapped), engine.visits+1)
	chain := clamp(engine.decode_chain, INKLING2_VK_DECODE_CHAIN_MIN, ink_vk_decode_chain_limit(engine))
	stop := min(first+chain, engine.visits)
	slice.fill(ready[first+1:stop+1], 0)
	recorded := first
	host_check := -1
	for visit in first..<stop {
		slot := &engine.slots[visit]
		physical := slot.physical
		if engine.weights.layers[physical].used != used {
			break
		}
		if conditional && visit > first {
			vk.cmd_barrier_to_conditional(&engine.command)
			vk.cmd_begin_conditional(&engine.command, engine.ready, u64(visit)*4)
		}
		ink_vk_layer_route(engine, visit) or_return
		if conditional && visit > first {
			vk.cmd_end_conditional(&engine.command)
		}
		recorded += 1
		cache := &engine.cache[physical]
		if cache.buffer == nil || !conditional && !ink_vk_layer_full_resident(cache) {
			host_check = visit
			break
		}
		if conditional {
			vk.cmd_barrier_to_conditional(&engine.command)
			vk.cmd_begin_conditional(&engine.command, engine.ready, u64(visit+1)*4)
		}
		ink_vk_resident(engine, physical, slot) or_return
		if recorded == engine.visits {
			ink_vk_output(engine, score, greedy, false, capture) or_return
		}
		if conditional {
			vk.cmd_end_conditional(&engine.command)
		}
	}
	engine.decode_timing.duration = {}
	ink_vk_submit(engine) or_return
	vk.submit_budget_observe(&engine.decode_budget, 1, recorded-first, engine.decode_timing.duration)
	results := slice.from_ptr((^u32)(engine.routes.mapped), recorded*stride)
	for visit in first..<recorded {
		target := &engine.slots[visit]
		physical := target.physical
		result := results[visit*stride:][:stride]
		if result[1] != 1 || result[0] > u32(used) {
			return 0, .Missing_Expert_Route
		}
		hits := engine.cache[physical].hits
		if engine.host.position%int(RESIDENCY_DECAY_INTERVAL) == 0 {
			for &value in hits {
				value = (value+1)/2
			}
		}
		for id in result[2+2*used:] {
			if int(id) >= len(hits) {
				return 0, .Invalid_Expert_Index
			}
			hits[id] += 1
		}
		engine.total_routes += u64(used)
		engine.resident_hits += u64(used)-u64(result[0])
		completed += 1
		if result[0] > 0 {
			engine.decode_chain = clamp((chain+completed+2)/2, INKLING2_VK_DECODE_CHAIN_MIN, INKLING2_VK_DECODE_CHAIN)
			ink_vk_stage_routes(engine, visit, update_heat = false) or_return
			return
		}
		if visit == host_check {
			ink_vk_begin(engine) or_return
			ink_vk_resident(engine, physical, target) or_return
			return
		}
	}
	if host_check < 0 && completed == chain {
		engine.decode_chain = min(chain*2, INKLING2_VK_DECODE_CHAIN)
	}
	if recorded < engine.visits {
		ink_vk_begin(engine) or_return
	}
	return
}

// ink_vk_decode_chain_limit is the most visits one decode submission may chain
// under the submit policy of the run's priority. The budget counts work in layer visits and starts at the full
// chain; GPU timings above the target shrink it.
@(private)
ink_vk_decode_chain_limit :: proc(engine: ^Inkling2_Vk_Engine) -> int {
	budget := &engine.decode_budget
	policy := vk.submit_policy(engine.ctx.low_priority)
	if budget.class_max == 0 || budget.policy != policy {
		budget^ = vk.submit_budget_init(policy, INKLING2_VK_DECODE_CHAIN, INKLING2_VK_DECODE_CHAIN)
	}
	return ink_vk_chain_from_budget(budget^)
}

@(private)
ink_vk_chain_from_budget :: proc(budget: vk.Submit_Budget) -> int {
	return max(INKLING2_VK_DECODE_CHAIN_MIN, vk.submit_budget_rows(budget, INKLING2_VK_DECODE_CHAIN, 0, 1))
}

@(private)
ink_vk_tile_stride :: proc(layer: ^Inkling2_Layer, cfg: ^Inkling2_Config) -> int {
	routes := INKLING2_VK_PREFILL_CHUNK*layer.used
	return (2*cfg.experts+routes/64)*((max(2*layer.hidden, cfg.width)+127)/128)
}

@(private)
ink_vk_situ :: proc(engine: ^Inkling2_Vk_Engine, layer: ^Inkling2_Layer, ids: ^vk.Buffer, offset, rows: int) -> vk.Vk_Error {
	cfg := &engine.weights.cfg
	hidden := u32(layer.hidden)
	flags := u32(layer.gate_up_scale.rows > 0)+2*u32(layer.down_scale.rows > 0)
	return ink_vk_dispatch(engine, "situ.spv",
		{engine.gate_up, engine.activated, ids, ink_vk_weight(engine, layer.gate_up_scale), ink_vk_weight(engine, layer.down_scale)},
		{hidden, 2*hidden, hidden, u32(offset), flags, transmute(u32)cfg.beta, transmute(u32)cfg.linear_beta}, (layer.hidden+63)/64, rows)
}

@(private)
ink_vk_route :: proc(engine: ^Inkling2_Vk_Engine, visit: int) -> vk.Vk_Error {
	cfg := &engine.weights.cfg
	physical := engine.slots[visit].physical
	layer := &engine.weights.layers[physical]
	cache := &engine.cache[physical]
	ink_vk_project(engine, engine.router, layer.router, engine.branch) or_return
	zero := engine.zero
	slabs := u32(max(2, len(cache.owners)))
	name := engine.tokens == 1 ? "moe_route_sigmoid_fused.spv" : "moe_route_sigmoid_batch.spv"
	return ink_vk_dispatch(engine, name,
		{engine.router, engine.ids, engine.probs, zero, zero, zero, engine.residency, engine.plans, engine.indirect,
		 engine.meta, engine.routes, engine.ready, ink_vk_weight(engine, layer.bias)},
		{u32(cfg.experts), u32(layer.used), transmute(u32)cfg.scale, 0, 0, 0, u32(visit), 1, slabs,
		 u32(cache.stride/16), 0, u32(cache.down_offset/16), qwen4_vk_plan_reciprocal(slabs),
		 u32((2*layer.hidden+3)/4), u32((cfg.width+3)/4), 1}, engine.tokens)
}

@(private)
ink_vk_expert_rows :: proc(engine: ^Inkling2_Vk_Engine, layer: ^Inkling2_Layer, buffer: ^vk.Buffer,
	count: int, down, indirect: bool) -> vk.Vk_Error {
	view := down ? layer.down : layer.gate_up
	rows := down ? engine.weights.cfg.width : 2*layer.hidden
	name := down ? engine.expert[view.dtype] : engine.expert_rows[view.dtype]
	input := down ? engine.activated : engine.branch
	output := down ? engine.down : engine.gate_up
	when tracy.ENABLED {
		vk.cmd_describe_dispatch(&engine.command, u32(rows), u32(view.cols), 0,
			u64(count)*u64(expert_slice_bytes(view)))
	}
	return ink_vk_dispatch(engine, name, {buffer, input, output, engine.plans},
		{u32(rows), u32(view.cols), 0, u32(view.cols), 6, u32(rows)}, (rows+3)/4, count,
		indirect_offset = indirect ? 12*int(down) : -1)
}

@(private)
ink_vk_resident :: proc(engine: ^Inkling2_Vk_Engine, physical: int, slot: ^Inkling2_Vk_Slot) -> vk.Vk_Error {
	layer := &engine.weights.layers[physical]
	width := engine.weights.cfg.width
	buffer := engine.cache[physical].buffer
	zero := engine.zero
	vk.cmd_trace_layer(&engine.command, physical)
	vk.cmd_barrier_compute_to_indirect(&engine.command)
	ink_vk_expert_rows(engine, layer, buffer, layer.used, false, true) or_return
	ink_vk_situ(engine, layer, engine.ids, 0, layer.used) or_return
	ink_vk_expert_rows(engine, layer, buffer, layer.used, true, true) or_return
	ink_vk_dispatch(engine, "moe_combine_no_shared.spv", {engine.down, engine.meta, zero, zero, zero, engine.result},
		{u32(width), u32(layer.used), 0, 0}, (width+63)/64) or_return
	return ink_vk_conv(engine, layer, slot, 3, engine.result, 2)
}

@(private)
ink_vk_wave :: proc(engine: ^Inkling2_Vk_Engine, physical: int, buffer: ^vk.Buffer, locations: []i32,
	ids: []u32, counts: []int, previous, output_buffer: ^vk.Buffer) -> vk.Vk_Error {
	cfg := &engine.weights.cfg
	layer := &engine.weights.layers[physical]
	cache := &engine.cache[physical]
	rows := 0
	for location, expert in locations {
		if location >= 0 {
			rows += counts[expert]
		}
	}
	if rows == 0 {
		return .None
	}
	ink_vk_drain(engine) or_return
	ink_vk_begin(engine) or_return
	// Small batches (e.g. DSpark 8-token verify) average 1-2 tokens per active
	// expert; 64-token gemm_grouped tiles waste >95% compute vs gemv_expert.
	grouped := ink_vk_grouped_batch(engine, layer)
	if !grouped {
		plans := slice.from_ptr((^[5]u32)(engine.plans.mapped), rows)
		position := 0
		for location, expert in locations {
			if location < 0 || counts[expert] == 0 {
				continue
			}
			base := int(location)*cache.stride
			for id, route in ids {
				if int(id) == expert {
					plans[position] = {u32(base/16), 0, u32((base+cache.down_offset)/16), u32(position), u32(route/layer.used)}
					position += 1
				}
			}
		}
	}
	copy(slice.from_ptr((^i32)(engine.wave.mapped), cfg.experts), locations)
	engine.bucket_pending = true
	when tracy.ENABLED {
		active := 0
		for location, expert in locations {
			if location >= 0 && counts[expert] > 0 {
				active += 1
			}
		}
		return ink_vk_batch_experts(engine, physical, buffer, rows, grouped, previous, output_buffer,
			active_experts = active)
	}
	return ink_vk_batch_experts(engine, physical, buffer, rows, grouped, previous, output_buffer)
}

@(private)
ink_vk_grouped_batch :: proc(engine: ^Inkling2_Vk_Engine, layer: ^Inkling2_Layer) -> bool {
	return engine.tokens > DFLASH_BLOCK && engine.weights.cfg.width%32 == 0 && layer.hidden%32 == 0
}

@(private)
ink_vk_batch_experts :: proc(engine: ^Inkling2_Vk_Engine, physical: int, buffer: ^vk.Buffer, rows: int,
	grouped: bool, previous, output_buffer: ^vk.Buffer, visit := -1, active_experts := 0) -> vk.Vk_Error {
	cfg := &engine.weights.cfg
	layer := &engine.weights.layers[physical]
	cache := &engine.cache[physical]
	residency := visit >= 0 ? engine.residency : engine.wave
	index := u32(max(0, visit))
	stride := u32(ink_vk_tile_stride(layer, cfg))
	small_table := u32(0)
	if grouped && engine.grouped16[layer.gate_up.dtype] != "" && layer.gate_up.cols%256 == 0 {
		small_table = 2*stride
	}
	small_down_table := u32(0)
	if grouped && engine.grouped16[layer.down.dtype] != "" &&
	   (layer.down.cols%256 == 0 || (layer.down.dtype == .IQ4_NL && layer.down.cols%128 == 0)) {
		small_down_table = 3*stride
	}
	slabs := u32(max(2, int(buffer.size)/cache.stride))
	ids, offset := engine.sorted, engine.tokens*layer.used
	vk.cmd_trace_layer(&engine.command, physical)
	if visit >= 0 && !grouped {
		ink_vk_dispatch(engine, "moe_plan_batch.spv",
			{engine.ids, engine.probs, residency, engine.plans, engine.indirect, engine.meta, engine.bucket},
			{index, u32(cfg.experts), u32(layer.used), 1, slabs, u32(cache.stride/16), 0, u32(cache.down_offset/16),
			 u32((2*layer.hidden+3)/4), u32((cfg.width+3)/4), qwen4_vk_plan_reciprocal(slabs),
			 u32(engine.tokens), 2, qwen4_vk_plan_reciprocal(u32(layer.used))}, 1) or_return
		ids, offset = engine.ids, 0
	} else {
		ink_vk_dispatch(engine, "moe_bucket.spv",
			{engine.ids, engine.probs, residency, engine.tiles, engine.row_ids, engine.sorted, engine.meta, engine.indirect, engine.bucket},
			{index, u32(cfg.experts), u32(layer.used), u32(engine.tokens), 1, slabs, qwen4_vk_plan_reciprocal(slabs),
			 u32(cache.stride), 0, u32(cache.down_offset), u32((2*layer.hidden+127)/128), u32((cfg.width+127)/128),
			 stride, stride, 2, qwen4_vk_plan_reciprocal(u32(layer.used)), small_table, small_down_table}, 1) or_return
	}
	if grouped || visit >= 0 {
		vk.cmd_barrier_compute_to_indirect(&engine.command)
	}
	for view, stage in ([2]Tensor_View{layer.gate_up, layer.down}) {
		if stage == 1 {
			ink_vk_situ(engine, layer, ids, offset, rows) or_return
		}
		if grouped {
			input := stage == 0 ? engine.branch : engine.activated
			output := stage == 0 ? engine.gate_up : engine.down
			width := stage == 0 ? 2*layer.hidden : cfg.width
			// With all experts in VRAM the host does not know the active set: no bytes.
			when tracy.ENABLED {
				vk.cmd_describe_dispatch(&engine.command, u32(width), u32(view.cols), 0,
					u64(active_experts)*u64(expert_slice_bytes(view)))
			}
			stage_small := stage == 0 ? small_table : small_down_table
			use_small := stage_small != 0
			ink_vk_dispatch(engine, engine.grouped[view.dtype], {buffer, input, output, engine.tiles, engine.row_ids},
				{u32(width), u32(view.cols), u32(stage)*stride, 0, 0}, 1, indirect_offset = 12*stage, barrier = !use_small) or_return
			if use_small {
				when tracy.ENABLED {
					vk.cmd_describe_dispatch(&engine.command, u32(width), u32(view.cols), 0, 0)
				}
				ink_vk_dispatch(engine, engine.grouped16[view.dtype], {buffer, input, output, engine.tiles, engine.row_ids},
					{u32(width), u32(view.cols), stage_small, 0, 0}, 1, indirect_offset = stage == 0 ? 28 : 40) or_return
			}
		} else {
			ink_vk_expert_rows(engine, layer, buffer, rows, stage == 1, visit >= 0) or_return
		}
	}
	zero := engine.zero
	return ink_vk_dispatch(engine, "moe_combine_batch_no_shared.spv",
		{engine.down, engine.meta, zero, zero, previous, output_buffer},
		{u32(cfg.width), u32(engine.tokens), u32(layer.used), u32(previous != zero)}, (cfg.width+63)/64, engine.tokens)
}

@(private)
ink_vk_stage_routes :: proc(engine: ^Inkling2_Vk_Engine, visit: int, update_heat := true) -> vk.Vk_Error {
	slot := &engine.slots[visit]
	physical := slot.physical
	cache := &engine.cache[physical]
	layer := &engine.weights.layers[physical]
	experts := engine.weights.cfg.experts
	ids := slice.from_ptr((^u32)(engine.ids.mapped), engine.tokens*layer.used)
	counts: [256]int
	for id in ids {
		if id == max(u32) {
			return .Missing_Expert_Route
		}
		if int(id) >= experts {
			return .Invalid_Expert_Index
		}
		counts[id] += 1
		if update_heat {
			cache.hits[id] += 1
		}
	}
	if update_heat && engine.host.position%int(RESIDENCY_DECAY_INTERVAL) < engine.tokens {
		for &hits in cache.hits {
			hits = (hits+1)/2
		}
	}
	residency := slice.from_ptr((^i32)(engine.residency.mapped), engine.visits*experts)
	mirror := residency[visit*experts:][:experts]
	when tracy.ENABLED {
		if engine.tokens > 1 {
			ink_trace_chunk_routes += u64(len(ids))
			for count, id in counts[:experts] {
				if count > 0 && mirror[id] >= 0 {
					ink_trace_chunk_hits += u64(count)
				}
			}
		}
	}
	changed := false
	misses: [256]int
	missing, resident := 0, 0
	for count, id in counts[:experts] {
		if count == 0 {
			continue
		}
		if mirror[id] < 0 {
			victim := -1
			lowest := cache.hits[id]
			for owner, index in cache.owners {
				if owner == 0 {
					victim = index
					break
				}
				if counts[owner-1] == 0 && cache.hits[owner-1] < lowest {
					victim, lowest = index, cache.hits[owner-1]
				}
			}
			if victim < 0 {
				misses[missing] = id
				missing += 1
				continue
			}
			ink_vk_stage(engine, physical, id, victim*cache.stride, cache.buffer) or_return
			if owner := cache.owners[victim]; owner != 0 {
				mirror[owner-1] = -1
				when tracy.ENABLED {
					engine.expert_evictions += 1
				}
			}
			when tracy.ENABLED {
				engine.expert_fills += 1
			}
			cache.owners[victim] = id+1
			mirror[id] = i32(victim)
			changed = true
		}
		resident += count
	}
	if changed {
		for other, index in engine.slots {
			if other.physical == physical && index != visit {
				copy(residency[index*experts:][:experts], mirror)
			}
		}
	}
	previous, output := engine.zero, engine.result
	if resident > 0 {
		ink_vk_wave(engine, physical, cache.buffer, mirror, ids, counts[:], previous, output) or_return
	}
	limit := int(engine.stream.size)/cache.stride
	for start := 0; start < missing; start += limit {
		if resident > 0 || start > 0 {
			ink_vk_submit(engine, wait = start > 0) or_return
			previous = output
			output = previous == engine.result ? engine.mixed : engine.result
		}
		locations: [256]i32
		slice.fill(locations[:], -1)
		for id, index in misses[start:min(missing, start+limit)] {
			if err := ink_vk_stage(engine, physical, id, index*cache.stride, engine.stream); err != .None {
				ink_vk_wait(engine) or_return
				return err
			}
			locations[id] = i32(index)
		}
		ink_vk_wave(engine, physical, engine.stream, locations[:experts], ids, counts[:], previous, output) or_return
	}
	return ink_vk_conv(engine, layer, slot, 3, output, 2)
}
