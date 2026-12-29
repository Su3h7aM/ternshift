package model

import "core:fmt"
import "core:math"
import "core:slice"
import "vendor:vulkan"
import "../cpu"
import tracy "../tracy"
import "../vk"

@(private)
ink_vk_begin :: proc(engine: ^Inkling2_Vk_Engine) -> vk.Vk_Error {
	ink_vk_wait(engine) or_return
	// The GPU uses no set now, and `command` is the only buffer that holds them.
	if ink_vk_sets_low(engine, engine.set_margin) {
		vk.descriptor_arena_reset(&engine.ctx, &engine.arena) or_return
		clear(&engine.sets)
		engine.set_resets += 1
	}
	engine.command = vk.cmd_begin_reuse(&engine.ctx, &engine.resources) or_return
	when tracy.ENABLED {
		vk.cmd_trace_phase(&engine.command, engine.trace_phase)
	}
	engine.bucket_pending = false
	engine.batch_first, engine.batch_end = 0, 0
	return .None
}

@(private)
ink_vk_sets_low :: proc(engine: ^Inkling2_Vk_Engine, sets: u32) -> bool {
	arena := &engine.arena
	return arena.max_sets-arena.sets_used < sets || arena.max_buffers-arena.buffers_used < 13*sets
}

@(private)
ink_vk_wait :: proc(engine: ^Inkling2_Vk_Engine) -> vk.Vk_Error {
	if !engine.resources.in_flight {
		return .None
	}
	ink_vk_wait_labeled(&engine.ctx, &engine.resources, "inkling2") or_return
	if engine.bucket_pending && slice.from_ptr((^u32)(engine.bucket.mapped), 2)[1] != 1 {
		return .Missing_Expert_Route
	}
	if engine.batch_end > 0 {
		headers := slice.from_ptr((^[2]u32)(engine.bucket.mapped), engine.batch_end)
		for header in headers[engine.batch_first:] {
			if header[0] != 0 || header[1] != 1 {
				return .Missing_Expert_Route
			}
		}
		vk.submit_budget_observe(ink_vk_batch_budget(engine), u64(engine.tokens),
			engine.batch_end-engine.batch_first, engine.decode_timing.duration)
	}
	return .None
}

@(private)
ink_vk_wait_labeled :: proc(ctx: ^vk.Compute_Context, resources: ^vk.Command_Resources, label: string) -> vk.Vk_Error {
	err := vk.wait_for_submission(ctx, &resources.fence, label, resources.layer, resources.timing)
	if err == .None {
		vk.gpu_trace_retire(ctx, resources.buffer)
	}
	if err == .None || err == .Device_Lost {
		resources.in_flight = false
	}
	return err
}

@(private)
ink_vk_submit :: proc(engine: ^Inkling2_Vk_Engine, wait := true) -> vk.Vk_Error {
	if engine.batch_end > 0 {
		engine.decode_timing.duration = {}
	}
	vk.cmd_barrier_host_read(&engine.command)
	vk.cmd_end_and_submit_reuse(&engine.ctx, &engine.command, &engine.resources) or_return
	if wait {
		return ink_vk_wait(engine)
	}
	return .None
}

@(private)
ink_vk_cmd_barrier :: proc(command: ^vk.Command) {
	barrier := vulkan.MemoryBarrier{
		sType = .MEMORY_BARRIER, srcAccessMask = {.MEMORY_WRITE}, dstAccessMask = {.MEMORY_READ, .MEMORY_WRITE},
	}
	stages := vulkan.PipelineStageFlags{.COMPUTE_SHADER, .TRANSFER}
	vulkan.CmdPipelineBarrier(command.buffer, stages, stages, {}, 1, &barrier, 0, nil, 0, nil)
}

@(private)
ink_vk_barrier :: proc(engine: ^Inkling2_Vk_Engine) {
	ink_vk_cmd_barrier(&engine.command)
}

@(private)
ink_vk_cmd_copy :: proc(command: ^vk.Command, dst, src: ^vk.Buffer, count: int, to := 0, from := 0) {
	if count > 0 {
		region := vulkan.BufferCopy{
			srcOffset = vulkan.DeviceSize(4*from), dstOffset = vulkan.DeviceSize(4*to), size = vulkan.DeviceSize(4*count),
		}
		{
			vk.copy_scope(dst.mapped != nil ? "copy.activation_readback" : "copy.activation")
			vk.gpu_zone(command.ctx, command.buffer, "copy", u64(region.size))
			vulkan.CmdCopyBuffer(command.buffer, src.handle, dst.handle, 1, &region)
		}
	}
}

@(private)
ink_vk_copy :: proc(engine: ^Inkling2_Vk_Engine, dst, src: ^vk.Buffer, count: int, to := 0, from := 0) {
	ink_vk_cmd_copy(&engine.command, dst, src, count, to, from)
}

@(private)
ink_vk_weight :: proc(engine: ^Inkling2_Vk_Engine, view: Tensor_View) -> ^vk.Buffer {
	if len(view.data) == 0 {
		return engine.zero
	}
	return engine.uploaded[raw_data(view.data)]
}

@(private)
ink_vk_cmd_dispatch :: proc(ctx: ^vk.Compute_Context, arena: ^vk.Descriptor_Arena, command: ^vk.Command,
	pipeline: ^vk.Compute_Pipeline, buffers: []^vk.Buffer, params: []u32, groups: int, rows := 1,
	indirect: ^vk.Buffer = nil, indirect_offset := -1, barrier := true, depth := 1,
	sets: ^map[Inkling2_Vk_Set]vulkan.DescriptorSet = nil) -> vk.Vk_Error {
	limits := ctx.caps.max_compute_workgroup_count
	if groups < 1 || rows < 1 || depth < 1 || groups > int(limits[0]) || rows > int(limits[1]) || depth > int(limits[2]) {
		return .Device_Unsupported
	}
	if len(buffers) != pipeline.bindings {
		return .Invalid_Binding_Count
	}
	key := Inkling2_Vk_Set{bindings = len(buffers)}
	copy(key.buffers[:], buffers)
	set: vulkan.DescriptorSet
	if sets != nil {
		set = sets[key]
	}
	if set == 0 {
		set = vk.descriptor_arena_bind(ctx, arena, pipeline, buffers) or_return
		if sets != nil {
			sets[key] = set
		}
	}
	vk.cmd_bind_pipeline(command, pipeline)
	lfm3_vk_bind_set(command, set)
	vk.cmd_push_constants(command, pipeline, raw_data(params), u32(4*len(params)))
	if indirect_offset >= 0 {
		vk.cmd_dispatch_indirect(command, indirect, u64(indirect_offset))
	} else {
		vk.cmd_dispatch(command, u32(groups), u32(rows), u32(depth))
	}
	if barrier {
		vk.cmd_barrier_compute(command)
	}
	return .None
}

@(private)
ink_vk_dispatch :: proc(engine: ^Inkling2_Vk_Engine, name: string, buffers: []^vk.Buffer, params: []u32,
	groups: int, rows := 1, indirect_offset := -1, barrier := true, depth := 1) -> vk.Vk_Error {
	err := ink_vk_cmd_dispatch(&engine.ctx, &engine.arena, &engine.command, &engine.pipes[name],
		buffers, params, groups, rows, engine.indirect, indirect_offset, barrier, depth, &engine.sets)
	if err != .None && err != .Device_Unsupported {
		fmt.eprintfln("Inkling2: binding %s at position %d failed (%v)", name, engine.host.position, err)
	}
	return err
}

// ink_vk_describe gives the shape of the next dispatch, `rows` rows of the
// matrix `view`, to its GPU zone.
@(private, disabled = !tracy.ENABLED)
ink_vk_describe :: proc(command: ^vk.Command, view: Tensor_View, rows, batch: int) {
	bytes := len(view.data) / max(view.rows, 1) * rows
	vk.cmd_describe_dispatch(command, u32(rows), u32(view.cols), u32(batch), u64(bytes))
}

@(private)
ink_vk_gemv_m :: proc(engine: ^Inkling2_Vk_Engine, view: Tensor_View) -> string {
	if engine.tokens < 2 || engine.tokens > 9 || view.cols%32 != 0 {
		return ""
	}
	if view.dtype != .F32 && engine.tokens <= DFLASH_VK_GEMV_M_MAX {
		if shader := engine.gemv_m[view.dtype][engine.tokens-2]; shader != "" {
			return shader
		}
	}
	return engine.gemv_m_var[view.dtype]
}

@(private)
ink_vk_project :: proc(engine: ^Inkling2_Vk_Engine, dst: ^vk.Buffer, view: Tensor_View, src: ^vk.Buffer,
	output_rows := 0, barrier := true) -> vk.Vk_Error {
	rows := output_rows > 0 ? output_rows : view.rows
	cols := view.cols
	buffers := []^vk.Buffer{ink_vk_weight(engine, view), src, dst}
	if engine.tokens > 1 && cols%32 == 0 {
		if view.dtype == .F32 && rows <= 128 && cols >= 512 && engine.tokens <= 8 {
			ink_vk_describe(&engine.command, view, rows, engine.tokens)
			return ink_vk_dispatch(engine, "gemv_split_f32_m.spv", buffers,
				{u32(rows), u32(cols), 0, 6, u32(engine.tokens), 0}, rows, barrier = barrier)
		}
		if shader := ink_vk_gemv_m(engine, view); shader != "" {
			params, groups := lfm3_vk_dense_plan({dtype = view.dtype, rows = rows, cols = cols})
			ink_vk_describe(&engine.command, view, rows, engine.tokens)
			return ink_vk_dispatch(engine, shader, buffers,
				{u32(rows), u32(cols), 0, params.lanes_per_row_log2, u32(engine.tokens), 0}, int(groups), barrier = barrier)
		}
		groups, tiles := lfm3_vk_gemm_groups(rows, engine.tokens)
		splits := u32(1)
		if barrier && engine.tokens > vk.GEMM_SMALL_MAX_TOKENS {
			split_room := int(dst.size) / (4 * rows * engine.tokens)
			splits = vk.gemm_splits(int(groups * tiles), cols, split_room)
		}
		ink_vk_describe(&engine.command, view, rows, engine.tokens)
		ink_vk_dispatch(engine, engine.gemm[view.dtype], buffers,
			{u32(rows), u32(cols), u32(engine.tokens), 0, 0}, int(groups), int(tiles),
			barrier = barrier || splits > 1, depth = int(splits)) or_return
		if splits > 1 {
			return ink_vk_dispatch(engine, "gemm_merge.spv", buffers,
				{u32(rows), u32(cols), u32(engine.tokens), splits, 0},
				(rows*engine.tokens + vk.GEMM_MERGE_VALUES - 1) / vk.GEMM_MERGE_VALUES, barrier = barrier)
		}
		return .None
	}
	params, groups := lfm3_vk_dense_plan({dtype = view.dtype, rows = rows, cols = max(32, cols)})
	name := engine.gemv[view.dtype]
	if engine.tokens == 1 && engine.gemv_split[view.dtype] != "" && lfm3_vk_gemv_wants_split(rows, cols) {
		if view.dtype == .F32 && rows <= 128 {
			params = {n = u32(rows), k = u32(cols), lanes_per_row_log2 = 6, reserved = {1, 0}}
			groups = u32(rows)
			name = "gemv_split_f32_r1.spv"
		} else {
			params, groups = lfm3_vk_gemv_split_plan(rows, cols)
			name = engine.gemv_split[view.dtype]
		}
	}
	if engine.tokens == 1 {
		ink_vk_describe(&engine.command, view, rows, 1)
		return ink_vk_dispatch(engine, name, buffers,
			{u32(rows), u32(cols), 0, params.lanes_per_row_log2, params.reserved[0], 0}, int(groups), barrier = barrier)
	}
	for token in 0..<engine.tokens {
		if token > 0 {
			ink_vk_barrier(engine)
			ink_vk_copy(engine, engine.single, src, cols, 0, token*cols)
			ink_vk_barrier(engine)
			buffers[1] = engine.single
		}
		ink_vk_describe(&engine.command, view, rows, 1)
		ink_vk_dispatch(engine, name, buffers,
			{u32(rows), u32(cols), u32(rows*token), params.lanes_per_row_log2, params.reserved[0], 0}, int(groups)) or_return
	}
	return .None
}

@(private)
ink_vk_mix :: proc(engine: ^Inkling2_Vk_Engine, dst, blocks, current: ^vk.Buffer, query, norm: Tensor_View,
	rows, query_row, flags: int, offset := 0, pair: ^vk.Buffer = nil, pair_offset := 0, barrier := true) -> vk.Vk_Error {
	cfg := &engine.weights.cfg
	width := u32(cfg.width)
	params := []u32{width, u32(rows), u32(flags), transmute(u32)cfg.epsilon, transmute(u32)f32(1e-6),
		u32(offset)*width, u32(engine.block_rows)*width, 0, width, u32(query_row)*width, 0, 0, 0, 0, width, 0, u32(pair_offset)}
	if pair != nil {
		return ink_vk_dispatch(engine, "block_mix_pair.spv",
			{blocks, current, ink_vk_weight(engine, query), ink_vk_weight(engine, norm), dst, pair},
			params, 1, engine.tokens, barrier = barrier)
	}
	return ink_vk_dispatch(engine, "block_mix.spv",
		{blocks, current, ink_vk_weight(engine, query), ink_vk_weight(engine, norm), dst},
		params, 1, engine.tokens, barrier = barrier)
}

@(private)
ink_vk_input :: proc(engine: ^Inkling2_Vk_Engine, layer: ^Inkling2_Layer, rows, branch: int, repeat, store: bool) -> vk.Vk_Error {
	cfg := &engine.weights.cfg
	query := branch == 3 ? layer.ffn_query : layer.attn_query
	norm := branch == 3 ? layer.ffn_norm : layer.norm[branch]
	flags := 1+2*int(store)+4*int(query.rows == 0)+8*int(!repeat)
	if !repeat {
		return ink_vk_mix(engine, engine.branch, engine.blocks, engine.cur, query, norm,
			rows, query.rows > 1 ? branch : 0, flags)
	}
	width := u32(cfg.width)
	// Fuse loop_ctrl_concat into both independent mixes and overlap them.
	ink_vk_mix(engine, engine.mixed, engine.blocks, engine.cur, query, norm,
		rows, query.rows > 1 ? branch : 0, flags|16, pair = engine.pair, pair_offset = 0, barrier = false) or_return
	first := cfg.core_start/cfg.block_size+1
	ink_vk_mix(engine, engine.message, engine.bank, engine.tail, layer.msg_query, {},
		cfg.core_end/cfg.block_size-first, branch, 1|16, first, pair = engine.pair, pair_offset = cfg.width) or_return
	params := []u32{width, 1, transmute(u32)cfg.epsilon, transmute(u32)f32(1e-6), width, width, 2*width, width, width, 0}
	buffers := []^vk.Buffer{engine.mixed, engine.message, engine.pair, engine.gain, engine.forget, ink_vk_weight(engine, norm), engine.branch}
	ctrl := &layer.ctrl[branch]
	ink_vk_project(engine, engine.rank, ctrl.down, engine.pair) or_return
	ink_vk_project(engine, engine.gain, ctrl.gain, engine.rank, barrier = false) or_return
	ink_vk_project(engine, engine.forget, ctrl.forget, engine.rank) or_return
	return ink_vk_dispatch(engine, "loop_ctrl_apply.spv", buffers, params, engine.tokens)
}

@(private)
ink_vk_conv :: proc(engine: ^Inkling2_Vk_Engine, layer: ^Inkling2_Layer, slot: ^Inkling2_Vk_Slot,
	branch: int, values: ^vk.Buffer, mode: int, barrier := true) -> vk.Vk_Error {
	length := engine.weights.cfg.conv
	history := slot.history[branch]
	weight := layer.conv[branch]
	channels := weight.rows
	dim := branch < 2 && !layer.swa ? layer.dim : 0
	width := u32(channels)
	vk.cmd_describe_dispatch(&engine.command, u32(channels), u32(length), u32(engine.tokens), u64(len(weight.data)))
	return ink_vk_dispatch(engine, "conv_causal.spv",
		{values, ink_vk_weight(engine, weight), engine.taps, history, engine.cur},
		{width, u32(engine.tokens), u32(length), u32(dim), u32(mode), 0, width, 0, u32(length*layer.kv_heads), 0, width,
			u32(engine.host.position), INKLING2_ROLLBACK_DEPTH},
		(channels+63)/64, barrier = barrier)
}

@(private)
ink_vk_split_attention :: proc(layer: ^Inkling2_Layer, tokens, visible: int) -> bool {
	return layer.dim == 128 && layer.heads == 3*layer.kv_heads &&
	       (tokens == 1 || tokens <= DFLASH_BLOCK && visible >= 512)
}

@(private)
ink_vk_attention :: proc(engine: ^Inkling2_Vk_Engine, layer: ^Inkling2_Layer, slot: ^Inkling2_Vk_Slot,
	rows: int, repeat, store: bool) -> vk.Vk_Error {
	cfg := &engine.weights.cfg
	ink_vk_input(engine, layer, rows, 0, repeat, store) or_return
	shared_kv := layer.swa && !repeat
	ink_vk_project(engine, engine.query, layer.qkv[0], engine.branch, barrier = false) or_return
	ink_vk_project(engine, engine.rel_input, layer.rel, engine.branch, barrier = false) or_return
	ink_vk_project(engine, engine.sinks, layer.sink, engine.branch, barrier = false) or_return
	ink_vk_project(engine, engine.gate, layer.gate, engine.branch, barrier = !shared_kv) or_return
	if shared_kv {
		ink_vk_project(engine, engine.key, layer.qkv[1], engine.branch, barrier = false) or_return
		ink_vk_project(engine, engine.value, layer.qkv[2], engine.branch) or_return
		ink_vk_conv(engine, layer, slot, 0, engine.key, 0, barrier = false) or_return
		ink_vk_conv(engine, layer, slot, 1, engine.value, 0) or_return
	} else {
		for dst, index in ([2]^vk.Buffer{engine.key, engine.value}) {
			ink_vk_input(engine, layer, rows, index+1, repeat, false) or_return
			ink_vk_project(engine, dst, layer.qkv[index+1], engine.branch, barrier = layer.swa) or_return
			if !layer.swa {
				ink_vk_project(engine, engine.taps, layer.conv_proj[index], engine.branch) or_return
			}
			ink_vk_conv(engine, layer, slot, index, dst, 0) or_return
		}
	}
	buffers := []^vk.Buffer{engine.query, engine.key, engine.value, engine.rel_input, ink_vk_weight(engine, layer.q_clip),
		ink_vk_weight(engine, layer.rel_clip), slot.keys, slot.values, engine.relative}
	window := layer.swa ? cfg.window : 0
	mask := layer.swa ? u32(slot.capacity-1) : 0
	params := []u32{u32(engine.tokens), u32(layer.heads), u32(layer.kv_heads), u32(layer.dim), u32(cfg.relative),
		u32(layer.rel_bias.rows), u32(engine.host.position), u32(slot.capacity), u32(window), u32(engine.cache_type_k), u32(engine.cache_type_v), u32(!layer.swa),
		transmute(u32)cfg.qk_clip, transmute(u32)cfg.rel_clip, transmute(u32)cfg.epsilon, transmute(u32)cfg.alpha, transmute(u32)f32(cfg.floor), mask}
	ink_vk_dispatch(engine, engine.prep, buffers, params, engine.tokens*(2*layer.heads+layer.kv_heads)) or_return
	queries := engine.tokens*layer.heads
	ink_vk_describe(&engine.command, layer.rel_bias, layer.rel_bias.rows, queries)
	if queries <= 64 && cfg.relative == 16 && (cfg.relative+31)&~31 == 32 && layer.rel_bias.cols == 16 {
		ink_vk_dispatch(engine, "attn_rel_bias16.spv", {ink_vk_weight(engine, layer.rel_bias), engine.relative, engine.rel_table},
			{u32(layer.rel_bias.rows), 32, u32(queries), 0}, (layer.rel_bias.rows+31)/32) or_return
	} else {
		groups, tiles := lfm3_vk_gemm_groups(layer.rel_bias.rows, queries)
		ink_vk_dispatch(engine, engine.gemm[.F32], {ink_vk_weight(engine, layer.rel_bias), engine.relative, engine.rel_table},
			{u32(layer.rel_bias.rows), u32((cfg.relative+31)&~31), u32(queries), 0, 0}, int(groups), int(tiles)) or_return
	}
	attn := Lfm3_Vk_Attn_Params{
		n_tokens = u32(engine.tokens), n_head = u32(layer.heads), n_head_kv = u32(layer.kv_heads), head_dim = u32(layer.dim),
		start_pos = u32(engine.host.position), swa_window = u32(window), has_gate = 1, kv_ring_mask = mask,
		kv_type_k = u32(engine.cache_type_k), kv_type_v = u32(engine.cache_type_v),
		scale = 1/math.sqrt(f32(layer.dim)), rel_rows = u32(layer.rel_bias.rows),
	}
	words := slice.from_ptr((^u32)(&attn), 18)
	visible := min(engine.host.position+engine.tokens, layer.swa ? window : slot.capacity)
	if ink_vk_split_attention(layer, engine.tokens, visible) {
		splits := vk_attn_split_count(&engine.ctx.caps, visible, layer.kv_heads)
		attn.splits = u32(splits)
		zero := engine.zero
		bindings := []^vk.Buffer{engine.query, engine.attended, slot.keys, slot.values, engine.gate, engine.split_partials,
			zero, zero, zero, zero, zero, engine.sinks, engine.rel_table}
		ink_vk_dispatch(engine, engine.split, bindings, words, layer.kv_heads, splits, depth = engine.tokens) or_return
		ink_vk_dispatch(engine, "attn_gqa_merge_rel.spv", bindings, words, layer.heads, 8, depth = engine.tokens) or_return
	} else {
		name := engine.prefill
		if layer.dim == 128 && engine.cache_type_k == .F16 && engine.cache_type_v == .F16 {
			name = "attn_gqa_prefill_rel_dim128.spv"
		}
		ink_vk_dispatch(engine, name, {engine.query, engine.attended, slot.keys, slot.values, engine.gate, engine.sinks, engine.rel_table},
			words, int(lfm3_vk_attn_prefill_groups(attn))) or_return
	}
	ink_vk_project(engine, engine.result, layer.output, engine.attended) or_return
	return ink_vk_conv(engine, layer, slot, 2, engine.result, store ? 1 : 2)
}

@(private)
ink_vk_drain :: proc(engine: ^Inkling2_Vk_Engine) -> vk.Vk_Error {
	ring := &engine.ring
	if ring.submitted == ring.retired {
		return .None
	}
	vk.transfer_ring_wait(&engine.ctx, ring) or_return
	for ring.retired < ring.submitted {
		vk.transfer_ring_retire(&engine.ctx, ring, ring.submitted)
	}
	return .None
}

@(private)
ink_vk_stage :: proc(engine: ^Inkling2_Vk_Engine, physical, id, offset: int, dst: ^vk.Buffer) -> vk.Vk_Error {
	ring := &engine.ring
	if vk.transfer_ring_available(ring) == 0 {
		completed := vk.transfer_ring_poll(&engine.ctx, ring) or_return
		if completed == ring.retired {
			ink_vk_drain(engine) or_return
		} else {
			for ring.retired < completed {
				vk.transfer_ring_retire(&engine.ctx, ring, completed)
			}
		}
	}
	layer := &engine.weights.layers[physical]
	cache := &engine.cache[physical]
	staging := slice.from_ptr((^u8)(vk.transfer_ring_staging(ring)), cache.stride)
	for view, index in ([2]Tensor_View{layer.gate_up, layer.down}) {
		ink_vk_pack(staging[index*cache.down_offset:], view, engine.weights.cfg.experts, id) or_return
	}
	err := vk.transfer_ring_submit(&engine.ctx, ring, dst, u64(offset), id, physical, u64(cache.stride))
	if err != .None {
		fmt.eprintfln("Inkling2: layer %d expert %d transfer failed (%v), offset %d, bytes %d, capacity %d",
			physical, id, err, offset, cache.stride, dst.size)
	}
	return err
}

inkling2_vk_reset :: proc(engine: ^Inkling2_Vk_Engine) -> vk.Vk_Error {
	ink_vk_begin(engine) or_return
	defer vk.cmd_abandon_reuse(&engine.command)
	for &slot in engine.slots {
		vk.cmd_trace_layer(&engine.command, slot.physical)
		for history in slot.history {
			vk.cmd_fill_buffer(&engine.command, history) or_return
		}
	}
	ink_vk_barrier(engine)
	ink_vk_submit(engine) or_return
	if engine.dflash_ready {
		dflash_vk_reset(&engine.dflash) or_return
	}
	ink_vk_reset_batch_budgets(engine)
	engine.decode_chain = min(INKLING2_VK_DECODE_CHAIN_INIT, engine.visits)
	engine.host.position = 0
	engine.host.oldest_snapshot = 0
	engine.host.image_end_pos = 0
	return .None
}

inkling2_vk_rollback :: proc(engine: ^Inkling2_Vk_Engine, position: int) -> vk.Vk_Error {
	host := &engine.host
	if position < host.image_end_pos || position > host.position {
		return .Invalid_Buffer_Size
	}
	if position == host.position {
		return .None
	}
	if position < host.oldest_snapshot {
		if host.image_end_pos > 0 {
			return .Invalid_Buffer_Size
		}
		tap := host.tap
		host.tap = nil
		defer host.tap = tap
		inkling2_vk_reset(engine) or_return
		_, err := inkling2_vk_forward(engine, host.tokens[:position], 0, false)
		return err
	}
	ink_vk_begin(engine) or_return
	defer vk.cmd_abandon_reuse(&engine.command)
	ink_vk_barrier(engine)
	for &slot in engine.slots {
		vk.cmd_trace_layer(&engine.command, slot.physical)
		for history in slot.history {
			count := int(history.size)/4/(1+INKLING2_ROLLBACK_DEPTH)
			ink_vk_copy(engine, history, history, count, 0, (1+position%INKLING2_ROLLBACK_DEPTH)*count)
		}
	}
	ink_vk_barrier(engine)
	ink_vk_submit(engine, wait = false) or_return
	host.position = position
	return .None
}

@(private)
ink_vk_capture :: proc(engine: ^Inkling2_Vk_Engine, visit: int, src: ^vk.Buffer) {
	if engine.host.tap == nil && engine.host.draft == nil && !engine.dflash_ready {
		return
	}
	for target, index in engine.tap_visits {
		if target == visit {
			ink_vk_barrier(engine)
			count := engine.tokens*engine.weights.cfg.width
			ink_vk_copy(engine, engine.captures, src, count, count*index)
			ink_vk_barrier(engine)
		}
	}
}

@(private)
ink_vk_read_taps :: proc(engine: ^Inkling2_Vk_Engine) {
	host := &engine.host
	width := engine.weights.cfg.width
	values := slice.from_ptr((^f32)(engine.captures.mapped), engine.tokens*width*len(engine.tap_visits))
	for token in 0..<engine.tokens {
		for visit, index in engine.tap_visits {
			if visit < 0 || visit > engine.visits {
				continue
			}
			row := values[(index*engine.tokens+token)*width:][:width]
			if host.tap != nil {
				host.tap(host.tap_user, host.position+token, visit, row)
			}
			if host.draft != nil {
				dflash_capture(host.draft, visit, row)
			}
		}
		if host.draft != nil {
			dflash_inject(host.draft, host.position+token)
		}
	}
}

@(private)
ink_vk_reset_batch_budgets :: proc(engine: ^Inkling2_Vk_Engine) {
	// Keep learned conservative GPU timings across session/bench resets; only
	// clamp work back down to the safe initial seed if it had grown above it.
	if engine.verify_budget.class_max > 0 {
		engine.verify_budget.work = min(engine.verify_budget.work, u64(2*DFLASH_BLOCK))
	}
	if engine.prefill_budget.class_max > 0 {
		engine.prefill_budget.work = min(engine.prefill_budget.work, u64(INKLING2_VK_PREFILL_CHUNK))
	}
}

@(private)
ink_vk_batch_budget :: proc(engine: ^Inkling2_Vk_Engine) -> ^vk.Submit_Budget {
	return engine.tokens <= DFLASH_BLOCK ? &engine.verify_budget : &engine.prefill_budget
}

@(private)
ink_vk_batch_limit :: proc(engine: ^Inkling2_Vk_Engine) -> int {
	verify := engine.tokens <= DFLASH_BLOCK
	budget := ink_vk_batch_budget(engine)
	policy := vk.submit_policy(engine.ctx.low_priority)
	max_visits := min(engine.visits, verify ? INKLING2_VK_VERIFY_CHAIN : INKLING2_VK_PREFILL_CHAIN)
	if budget.class_max == 0 || budget.policy != policy {
		width := verify ? DFLASH_BLOCK : INKLING2_VK_PREFILL_CHUNK
		seed := verify ? u64(2*DFLASH_BLOCK) : u64(INKLING2_VK_PREFILL_CHUNK)
		budget^ = vk.submit_budget_init(policy, seed, u64(max_visits*width))
	}
	if budget.work < 2*u64(engine.tokens) {
		return 1
	}
	return min(max_visits, vk.submit_budget_rows(budget^, max_visits, 0, u64(engine.tokens)))
}

@(private)
ink_vk_batch_layer :: proc(engine: ^Inkling2_Vk_Engine, visit: int) -> vk.Vk_Error {
	slot := &engine.slots[visit]
	cache := &engine.cache[slot.physical]
	layer := &engine.weights.layers[slot.physical]
	cfg := &engine.weights.cfg
	// The output can follow this layer in the same recording.
	sets := u32(64+ink_vk_batch_sets(engine.tokens, cfg.width%32 == 0, !slot.repeat || cfg.rank%32 == 0, layer.output.cols%32 == 0))
	limit := ink_vk_batch_limit(engine)
	resident := ink_vk_layer_full_resident(cache)
	if engine.batch_end > 0 && (!resident || engine.batch_end-engine.batch_first >= limit ||
	   ink_vk_sets_low(engine, sets)) {
		ink_vk_submit(engine) or_return
		ink_vk_begin(engine) or_return
	}
	ink_vk_layer_route(engine, visit) or_return
	if !resident {
		ink_vk_submit(engine) or_return
		return ink_vk_stage_routes(engine, visit)
	}
	when tracy.ENABLED {
		if engine.tokens > 1 {
			routes := u64(engine.tokens*layer.used)
			ink_trace_chunk_routes += routes
			ink_trace_chunk_hits += routes
		}
	}
	if engine.batch_end == 0 {
		engine.batch_first = visit
	}
	engine.batch_end = visit+1
	ink_vk_batch_experts(engine, slot.physical, cache.buffer, engine.tokens*layer.used,
		ink_vk_grouped_batch(engine, layer), engine.zero, engine.result, visit) or_return
	return ink_vk_conv(engine, layer, slot, 3, engine.result, 2)
}

@(private)
ink_vk_chunk :: #force_inline proc(engine: ^Inkling2_Vk_Engine, tokens: []i32, score: bool, greedy := false, last_only := false, images: []f32 = nil) -> vk.Vk_Error {
	tracy.zone("inkling2.step", u64(engine.host.position))
	defer ink_vk_trace_experts(engine, len(tokens), len(tokens) > 1 && last_only)
	defer vk.mem_sample(&engine.ctx)
	// Every token-sized buffer, the expert tile table and the indirect
	// dispatch counts the GPU writes are sized for one prefill chunk.
	if len(tokens) < 1 || len(tokens) > INKLING2_VK_PREFILL_CHUNK {
		return .Invalid_Buffer_Size
	}
	weights := engine.weights
	cfg := &weights.cfg
	engine.tokens = len(tokens)
	count := len(tokens)*cfg.width
	embedding := slice.from_ptr((^f32)(engine.embedding.mapped), count)
	{
		tracy.zone("inkling2.embed")
		if images != nil {
			copy(embedding, images)
		} else {
			for token, index in tokens {
				cpu.embed_row(weights.embedding.data, weights.embedding.dtype, int(token), cfg.width, embedding[index*cfg.width:][:cfg.width])
			}
		}
	}
	ink_vk_begin(engine) or_return
	defer vk.cmd_abandon_reuse(&engine.command)
	if images != nil {
		ink_vk_copy(engine, engine.cur, engine.embedding, count)
		ink_vk_barrier(engine)
	} else {
		ink_vk_dispatch(engine, "norm_rms.spv",
			{engine.embedding, engine.zero, ink_vk_weight(engine, weights.embedding_norm), engine.cur},
			{u32(cfg.width), 0, 0, transmute(u32)cfg.epsilon}, len(tokens)) or_return
	}
	return ink_vk_chunk_embedded(engine, tokens, score, greedy, last_only)
}

@(private)
ink_vk_chunk_embedded :: proc(engine: ^Inkling2_Vk_Engine, tokens: []i32, score, greedy, last_only: bool) -> vk.Vk_Error {
	tracy.zone("inkling2.record")
	capture := engine.host.tap != nil || engine.host.draft != nil || engine.dflash_ready
	{
		tracy.zone("inkling2.layers")
		for visit := 0; visit < engine.visits; {
			if engine.tokens == 1 {
				completed := ink_vk_decode_layers(engine, visit, capture, score, greedy) or_return
				visit += completed
			} else {
				ink_vk_batch_layer(engine, visit) or_return
				visit += 1
			}
		}
	}
	injected := false
	if engine.command.active {
		{
			tracy.zone("inkling2.output")
			ink_vk_output(engine, score, greedy, last_only, capture) or_return
			if capture && engine.dflash_ready {
				tracy.zone("inkling2.capture")
				dflash_vk_inject_cmd(&engine.dflash, &engine.command, engine.captures, engine.host.position, len(tokens)) or_return
				injected = true
			}
		}
		{
			tracy.zone("inkling2.submit")
			ink_vk_submit(engine) or_return
		}
	}
	if capture {
		{
			tracy.zone("inkling2.capture")
			if engine.dflash_ready && !injected {
				dflash_vk_inject(&engine.dflash, engine.captures, engine.host.position, len(tokens)) or_return
			}
			if engine.host.tap != nil || (engine.host.draft != nil && !engine.dflash_ready) {
				ink_vk_read_taps(engine)
			}
		}
	}
	host := &engine.host
	copy(host.tokens[host.position:], tokens)
	host.position += len(tokens)
	host.oldest_snapshot = max(host.oldest_snapshot, host.position-INKLING2_ROLLBACK_DEPTH)
	return .None
}

@(private)
ink_vk_output :: proc(engine: ^Inkling2_Vk_Engine, score, greedy, last_only, capture: bool) -> vk.Vk_Error {
	weights := engine.weights
	cfg := &weights.cfg
	logits := engine.logits
	tokens := engine.tokens
	vk.cmd_trace_layer(&engine.command, nil)
	if score || capture {
		ink_vk_mix(engine, engine.branch, engine.blocks, engine.cur, weights.output_query, weights.output_norm,
			engine.block_rows, 0, 9) or_return
		ink_vk_capture(engine, engine.visits, engine.branch)
	}
	if score {
		vocab := cfg.n_vocab_unpadded
		source := engine.branch
		if last_only && tokens > 1 {
			ink_vk_barrier(engine)
			ink_vk_copy(engine, engine.single, source, cfg.width, 0, (tokens-1)*cfg.width)
			ink_vk_barrier(engine)
			source = engine.single
			engine.tokens = 1
		}
		ink_vk_project(engine, logits, weights.output, source, vocab) or_return
		ink_vk_dispatch(engine, "softcap.spv", {logits},
			{u32(vocab), u32(vocab), transmute(u32)cfg.cap}, (vocab+63)/64, engine.tokens) or_return
		if greedy {
			groups := (vocab+1023)/1024
			ink_vk_dispatch(engine, "argmax_partial.spv", {logits, engine.partials},
				{u32(vocab), u32(groups), 0, 0}, groups, engine.tokens) or_return
		} else {
			ink_vk_barrier(engine)
			ink_vk_copy(engine, engine.readback, logits, vocab*engine.tokens)
		}
		engine.tokens = tokens
	}
	return .None
}

inkling2_vk_forward_multimodal :: proc(engine: ^Inkling2_Vk_Engine, input: Multimodal_Input, compute_logits := true) -> (logits: []f32, err: vk.Vk_Error) {
	if engine == nil {
		return nil, .Invalid_Buffer_Size
	}
	host := &engine.host
	tokens, valid := inkling2_multimodal_tokens(engine.weights, host, input)
	if !valid {
		return nil, .Invalid_Buffer_Size
	}
	width := engine.weights.cfg.width
	cursor := 0
	for span in input.embed_spans {
		if cursor < span.start {
			_, err = inkling2_vk_forward(engine, tokens[cursor:span.start], host.position, false)
			if err != .None {
				return nil, err
			}
		}
		cursor = span.start
		for cursor < span.start+span.count {
			end := min(cursor+INKLING2_VK_PREFILL_CHUNK, span.start+span.count)
			rows := span.rows[(cursor-span.start)*width:(end-span.start)*width]
			score := compute_logits && end == len(tokens)
			ink_vk_chunk(engine, tokens[cursor:end], score, last_only = true, images = rows) or_return
			host.image_end_pos = host.position
			if score {
				logits = slice.from_ptr((^f32)(engine.readback.mapped), engine.weights.cfg.n_vocab_unpadded)
			}
			cursor = end
		}
	}
	if cursor < len(tokens) {
		return inkling2_vk_forward(engine, tokens[cursor:], host.position, compute_logits)
	}
	return
}

inkling2_vk_forward :: proc(engine: ^Inkling2_Vk_Engine, tokens: []i32, start: int, last := true, all: []f32 = nil) -> (logits: []f32, err: vk.Vk_Error) {
	vocab := engine.weights.cfg.n_vocab_unpadded
	if start < 0 || start > engine.host.position || len(tokens) > len(engine.host.tokens)-start ||
	   (all != nil && len(all)/vocab < len(tokens)) {
		return nil, .Invalid_Buffer_Size
	}
	for token in tokens {
		if token < 0 || int(token) >= vocab {
			return nil, .Invalid_Buffer_Size
		}
	}
	inkling2_vk_rollback(engine, start) or_return
	chunk := all == nil ? INKLING2_VK_PREFILL_CHUNK : DFLASH_BLOCK
	for first := 0; first < len(tokens); first += chunk {
		end := min(first+chunk, len(tokens))
		score := all != nil || last && end == len(tokens)
		ink_vk_chunk(engine, tokens[first:end], score, last_only = all == nil) or_return
		if score {
			rows := slice.from_ptr((^f32)(engine.readback.mapped), (all == nil ? 1 : end-first)*vocab)
			if all != nil {
				tracy.zone("inkling2.logits_copy")
				copy(all[first*vocab:], rows)
				logits = all[(end-1)*vocab:][:vocab]
			} else {
				logits = rows[len(rows)-vocab:]
			}
		}
	}
	return
}

@(private)
ink_vk_winner :: proc(engine: ^Inkling2_Vk_Engine, row: int) -> i32 {
	stride := 2*((engine.weights.cfg.n_vocab_unpadded+1023)/1024)
	partials := slice.from_ptr((^u32)(engine.partials.mapped), stride*engine.tokens)
	winner, _ := qwen4_argmax_partials(partials[row*stride:][:stride])
	return winner
}

inkling2_vk_greedy :: proc(engine: ^Inkling2_Vk_Engine, token: i32, position: int) -> (next: i32, err: vk.Vk_Error) {
	if token < 0 || int(token) >= engine.weights.cfg.n_vocab_unpadded || position >= len(engine.host.tokens) {
		return -1, .Invalid_Buffer_Size
	}
	inkling2_vk_rollback(engine, position) or_return
	ink_vk_chunk(engine, []i32{token}, true, true) or_return
	return ink_vk_winner(engine, 0), .None
}
