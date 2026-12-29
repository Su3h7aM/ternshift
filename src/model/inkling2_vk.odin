package model

import "../tracy"
import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"
import "vendor:vulkan"
import "../cpu"
import "../quant"
import "../tensor"
import "../vk"

INKLING2_VK_PREFILL_CHUNK :: 256
// Most layer visits one decode submission chains. Each visit adds routing,
// attention and resident-expert dispatches, so a long chain is one long GPU
// submission; `decode_budget` shortens it further when timings exceed the
// priority's target.
INKLING2_VK_DECODE_CHAIN :: 16
INKLING2_VK_DECODE_CHAIN_MIN :: 4
INKLING2_VK_DECODE_CHAIN_INIT :: 6
// Hard upper bounds on chained full-resident visits per submission so neither
// verify nor prefill can ever build a long GPU submission near the watchdog.
INKLING2_VK_VERIFY_CHAIN :: 4
INKLING2_VK_PREFILL_CHAIN :: 4
#assert(DFLASH_BLOCK <= INKLING2_ROLLBACK_DEPTH)

Inkling2_Vk_Slot :: struct {
	keys, values: ^vk.Buffer,
	history: [4]^vk.Buffer,
	capacity: int,
	physical: int,
	repeat: bool,
}

// Inkling2_Vk_Set is the buffers of one descriptor set. The set layout of a
// pipeline is only its number of storage buffers, so pipelines with the same
// number share a set. No buffer of a key is freed while the engine lives.
Inkling2_Vk_Set :: struct {
	bindings: int,
	buffers: [13]^vk.Buffer,
}

Inkling2_Vk_Cache :: struct {
	buffer: ^vk.Buffer,
	stride, down_offset: int,
	owners: []int,
	hits: []u32,
}

Inkling2_Vk_Engine :: struct {
	ctx: vk.Compute_Context,
	weights: ^Inkling2_Weights,
	host: Inkling2_State,
	command: vk.Command,
	resources: vk.Command_Resources,
	bucket_pending: bool,
	batch_first, batch_end: int,
	// Phase of the GPU zones in a Tracy build. Empty: the submission phase.
	trace_phase: string,
	prefill_budget, verify_budget: vk.Submit_Budget,
	// A set of `arena` is written one time and used again until the arena is
	// reset. `ink_vk_begin` resets it when fewer than `set_margin` sets, the
	// most one recording can add, are free.
	arena: vk.Descriptor_Arena,
	sets: map[Inkling2_Vk_Set]vulkan.DescriptorSet,
	set_margin: u32,
	set_resets: u64,
	ring: vk.Transfer_Ring,
	buffers: [dynamic]^vk.Buffer,
	uploaded: map[rawptr]^vk.Buffer,
	pipes: map[string]vk.Compute_Pipeline,
	gemv, gemv_split, gemm, expert, expert_rows, grouped, grouped16: [tensor.DType]string,
	expert_g: [tensor.DType][3]string,
	gemv_m: [tensor.DType][4]string,
	gemv_m_var: [tensor.DType]string,
	cache_type_k, cache_type_v: quant.KV_Cache_Type,
	prep, prefill, split: string,
	rel_input, rel_table, split_partials: ^vk.Buffer,
	budget, allocated, dense_bytes, state_bytes, stream_bytes, expert_bytes: u64,
	slots: []Inkling2_Vk_Slot,
	cache: []Inkling2_Vk_Cache,
	stream, zero, embedding, cur, prelude, blocks, bank, tail: ^vk.Buffer,
	branch, mixed, message, pair, rank, gain, forget, result: ^vk.Buffer,
	query, key, value, relative, sinks, gate, taps, attended: ^vk.Buffer,
	router, ids, probs, meta, plans, gate_up, activated, down: ^vk.Buffer,
	residency, wave, indirect, ready, routes, bucket, tiles, sorted, row_ids: ^vk.Buffer,
	resident_hits, total_routes: u64,
	// Slab fills and evictions of the expert cache. Only a Tracy build counts them.
	expert_fills, expert_evictions: u64,
	expert_trace: Expert_Trace,
	logits, readback, partials, captures, single: ^vk.Buffer,
	tap_visits: [4]int,
	dflash: DFlash_Vk_Engine,
	dflash_ready: bool,
	tokens, block_rows, visits, decode_chain: int,
	// Times every submission on `resources`; the decode chain feeds it to
	// `decode_budget` in units of layer visits.
	decode_timing: vk.Submission_Sample,
	decode_budget: vk.Submit_Budget,
}

@(private)
ink_vk_destroy_pipes_and_buffers :: proc(ctx: ^vk.Compute_Context, pipes: ^map[string]vk.Compute_Pipeline,
	buffers: ^[dynamic]^vk.Buffer, uploaded: ^map[rawptr]^vk.Buffer) {
	for name, pipeline in pipes^ {
		local := pipeline
		vk.destroy_compute_pipeline(ctx, &local)
		delete(name)
	}
	delete(pipes^)
	for buffer in buffers^ {
		vk.destroy_buffer(ctx, buffer)
		free(buffer)
	}
	delete(buffers^)
	delete(uploaded^)
}

inkling2_vk_destroy :: proc(engine: ^Inkling2_Vk_Engine) {
	// Trunk work in flight reads the draft's captures and writes buffers the
	// draft shares, so it must finish before either side is destroyed.
	_ = ink_vk_wait(engine)
	vk.cmd_abandon_reuse(&engine.command)
	if engine.dflash_ready {
		dflash_vk_destroy(&engine.dflash)
		engine.dflash_ready = false
	}
	vk.destroy_command_resources(&engine.ctx, &engine.resources)
	vk.destroy_timestamp_queries(&engine.ctx, &engine.decode_timing.queries)
	vk.transfer_ring_destroy(&engine.ctx, &engine.ring)
	vk.descriptor_arena_destroy(&engine.ctx, &engine.arena)
	delete(engine.sets)
	ink_vk_destroy_pipes_and_buffers(&engine.ctx, &engine.pipes, &engine.buffers, &engine.uploaded)
	for cache in engine.cache {
		delete(cache.owners)
		delete(cache.hits)
	}
	delete(engine.cache)
	delete(engine.slots)
	delete(engine.host.tokens)
	delete(engine.host.cur)
	delete(engine.host.logits)
	tensor.thread_pool_destroy(&engine.host.pool)
	vk.vk_destroy(&engine.ctx)
	engine^ = {}
}

@(private)
ink_vk_alloc_buffer :: proc(ctx: ^vk.Compute_Context, buffers: ^[dynamic]^vk.Buffer, allocated: ^u64, budget: u64,
	size: int, kind: vk.Buffer_Kind = .Device_Local,
	usage: vulkan.BufferUsageFlags = {.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST}) -> (^vk.Buffer, vk.Vk_Error) {
	bytes := u64((size+3)&~3)
	if size <= 0 || bytes > u64(ctx.caps.max_storage_buffer_range) {
		return nil, .Invalid_Buffer_Size
	}
	if budget > 0 && bytes > budget-allocated^ {
		return nil, .Memory_Allocate_Failed
	}
	buffer := new(vk.Buffer)
	err: vk.Vk_Error
	buffer^, err = vk.create_buffer(ctx, bytes, kind, usage)
	if err != .None {
		free(buffer)
		return nil, err
	}
	append(buffers, buffer)
	allocated^ += bytes
	return buffer, .None
}

@(private)
ink_vk_buffer :: proc(engine: ^Inkling2_Vk_Engine, size: int, kind: vk.Buffer_Kind = .Device_Local,
	usage: vulkan.BufferUsageFlags = {.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST}) -> (^vk.Buffer, vk.Vk_Error) {
	return ink_vk_alloc_buffer(&engine.ctx, &engine.buffers, &engine.allocated, engine.budget, size, kind, usage)
}

@(private)
ink_vk_alias :: proc(engine: ^Inkling2_Vk_Engine, candidate: ^vk.Buffer, size: int) -> (^vk.Buffer, vk.Vk_Error) {
	bytes := u64((size+3)&~3)
	if candidate != nil && size > 0 && candidate.size >= bytes {
		return candidate, .None
	}
	return ink_vk_buffer(engine, size)
}

@(private)
ink_vk_ensure_pipeline :: proc(ctx: ^vk.Compute_Context, pipes: ^map[string]vk.Compute_Pipeline,
	name: string, bindings, words: int) -> (key: string, err: vk.Vk_Error) {
	for existing in pipes^ {
		if existing == name {
			return existing, .None
		}
	}
	pipeline := vk.create_compute_pipeline(ctx, name, bindings, u32(words*4)) or_return
	key = strings.clone(name)
	pipes[key] = pipeline
	return key, .None
}

@(private)
ink_vk_pipeline :: proc(engine: ^Inkling2_Vk_Engine, name: string, bindings, words: int) -> (key: string, err: vk.Vk_Error) {
	return ink_vk_ensure_pipeline(&engine.ctx, &engine.pipes, name, bindings, words)
}

@(private)
ink_vk_payload_size :: proc(view: Tensor_View, parts: int) -> (int, vk.Vk_Error) {
	if parts <= 0 || len(view.data)%parts != 0 {
		return 0, .Invalid_Buffer_Size
	}
	size := len(view.data)/parts
	if view.dtype == .Q8_0 {
		padded, ok := quant.q8_0_gpu_byte_size(size)
		if !ok {
			return 0, .Invalid_Buffer_Size
		}
		return padded, .None
	}
	return size, .None
}

@(private)
ink_vk_pack :: proc(dst: []u8, view: Tensor_View, parts, index: int) -> vk.Vk_Error {
	size := ink_vk_payload_size(view, parts) or_return
	if len(dst) < size {
		return .Buffer_Too_Small
	}
	raw := len(view.data)/parts
	src := view.data[index*raw:][:raw]
	if view.dtype == .Q8_0 {
		if !quant.repack_q8_0_for_gpu_into(dst[:size], src) {
			return .Invalid_Buffer_Size
		}
	} else {
		copy(dst, src)
	}
	return .None
}

@(private)
ink_vk_upload_view :: proc(ctx: ^vk.Compute_Context, buffers: ^[dynamic]^vk.Buffer, allocated: ^u64, budget: u64,
	uploaded: ^map[rawptr]^vk.Buffer, view: Tensor_View, dense, relative: bool) -> vk.Vk_Error {
	tracy.zone("load.upload_tensor")
	key := rawptr(raw_data(view.data))
	if key in uploaded^ {
		return .None
	}
	dtype := view.dtype
	data := view.data
	expanded: []f32
	defer delete(expanded)
	packed: []u8
	defer delete(packed)
	if dense && dtype == .Q8_0 {
		size := ink_vk_payload_size(view, 1) or_return
		packed = make([]u8, size)
		ink_vk_pack(packed, view, 1, 0) or_return
		data = packed
	} else if !dense && (dtype != .F32 || relative && view.cols%32 != 0) {
		if dtype != .BF16 && dtype != .F16 && dtype != .F32 {
			return .Device_Unsupported
		}
		stride := relative ? (view.cols+31)&~31 : view.cols
		expanded = make([]f32, view.rows*stride)
		for row in 0..<view.rows {
			cpu.embed_row(data, dtype, row, view.cols, expanded[row*stride:][:view.cols])
		}
		data = slice.to_bytes(expanded)
	}
	buffer := ink_vk_alloc_buffer(ctx, buffers, allocated, budget, len(data)+16) or_return
	uploaded[key] = buffer
	return vk.upload_bytes(ctx, buffer, data)
}

@(private)
ink_vk_upload :: proc(engine: ^Inkling2_Vk_Engine, view: Tensor_View, dense := false, expert := false, relative := false) -> vk.Vk_Error {
	if len(view.data) == 0 {
		return .None
	}
	dtype := view.dtype
	name: [96]u8
	if dense && view.cols%(dtype == .F32 ? 4 : dtype == .BF16 ? 8 : 32) != 0 {
		return .Device_Unsupported
	}
	if expert {
		if engine.expert[dtype] == "" {
			engine.expert[dtype] = ink_vk_pipeline(engine, lfm3_vk_shader_name(name[:], "gemv_expert", dtype, "_down"), 4, 6) or_return
			engine.expert_rows[dtype] = ink_vk_pipeline(engine, lfm3_vk_shader_name(name[:], "gemv_expert", dtype, "_rows"), 4, 6) or_return
			engine.grouped[dtype] = ink_vk_pipeline(engine, lfm3_vk_shader_name(name[:], "gemm_grouped", dtype), 5, 5) or_return
			for cols in 2..=4 {
				suffix := cols == 2 ? "_g2" : cols == 3 ? "_g3" : "_g4"
				if key, err := ink_vk_pipeline(engine, lfm3_vk_shader_name(name[:], "gemv_expert", dtype, suffix), 4, 6); err == .None {
					engine.expert_g[dtype][cols-2] = key
				} else if err != .Shader_Not_Found {
					return err
				}
			}
			if key, err := ink_vk_pipeline(engine, lfm3_vk_shader_name(name[:], "gemm_grouped16", dtype), 5, 5); err == .None {
				engine.grouped16[dtype] = key
			} else if err != .Shader_Not_Found {
				return err
			}
		}
		return .None
	}
	if dense && engine.gemv[dtype] == "" {
		engine.gemv[dtype] = ink_vk_pipeline(engine, lfm3_vk_shader_name(name[:], "gemv", dtype), 3, 6) or_return
		engine.gemm[dtype] = ink_vk_pipeline(engine, lfm3_vk_shader_name(name[:], "gemm", dtype), 3, 5) or_return
		if shader := VK_GEMV_M_SHADERS[dtype].variable; shader != "" {
			key, err := ink_vk_pipeline(engine, shader, 3, 6)
			if err == .None {
				engine.gemv_m_var[dtype] = key
			} else if err != .Shader_Not_Found {
				return err
			}
		}
		if dtype != .F32 {
			for shader, index in VK_GEMV_M_SHADERS[dtype].fixed {
				if shader == "" {
					continue
				}
				key, err := ink_vk_pipeline(engine, shader, 3, 6)
				if err == .Shader_Not_Found {
					continue
				}
				if err != .None {
					return err
				}
				engine.gemv_m[dtype][index] = key
			}
		}
	}
	split_formats :: bit_set[tensor.DType]{.Q4_K, .Q5_K, .Q6_K, .Q8_0, .BF16, .F32, .IQ4_XS}
	if dense && engine.gemv_split[dtype] == "" && dtype in split_formats &&
	   lfm3_vk_gemv_wants_split(view.rows, view.cols) {
		engine.gemv_split[dtype] = ink_vk_pipeline(engine, lfm3_vk_shader_name(name[:], "gemv_split", dtype), 3, 6) or_return
	}
	return ink_vk_upload_view(&engine.ctx, &engine.buffers, &engine.allocated, engine.budget, &engine.uploaded, view, dense, relative)
}

@(private)
ink_vk_weights :: proc(engine: ^Inkling2_Vk_Engine) -> vk.Vk_Error {
	vk.copy_scope("copy.weights_upload")
	vk.mem_use(.Weights)
	tracy.zone("load.vk_weights")
	weights := engine.weights
	for view in ([3]Tensor_View{weights.embedding_norm, weights.output_norm, weights.output_query}) {
		ink_vk_upload(engine, view) or_return
	}
	ink_vk_upload(engine, weights.output, true) or_return
	for &layer in weights.layers {
		for view in layer.norm {
			ink_vk_upload(engine, view) or_return
		}
		for view in layer.conv {
			ink_vk_upload(engine, view) or_return
		}
		ink_vk_upload(engine, layer.rel_bias, relative = true) or_return
		for view in ([?]Tensor_View{layer.q_clip, layer.rel_clip, layer.attn_query, layer.ffn_query,
			layer.ffn_norm, layer.msg_query, layer.bias, layer.gate_up_scale, layer.down_scale}) {
			ink_vk_upload(engine, view) or_return
		}
		for view in ([?]Tensor_View{layer.qkv[0], layer.qkv[1], layer.qkv[2], layer.conv_proj[0], layer.conv_proj[1],
			layer.gate, layer.output, layer.sink, layer.rel, layer.router}) {
			ink_vk_upload(engine, view, true) or_return
		}
		for ctrl in layer.ctrl {
			for view in ([3]Tensor_View{ctrl.down, ctrl.gain, ctrl.forget}) {
				ink_vk_upload(engine, view, true) or_return
			}
		}
		ink_vk_upload(engine, layer.gate_up, true, true) or_return
		ink_vk_upload(engine, layer.down, true, true) or_return
	}
	if engine.gemm[.F32] == "" {
		engine.gemm[.F32] = ink_vk_pipeline(engine, "gemm_f32.spv", 3, 5) or_return
	}
	engine.dense_bytes = engine.allocated
	return .None
}

@(private)
ink_vk_visit :: proc(cfg: ^Inkling2_Config, visit: int) -> (physical: int, repeat: bool) {
	core := cfg.core_end-cfg.core_start
	if core == 0 || visit < cfg.core_end {
		return visit, false
	}
	if visit < cfg.core_start+core*cfg.passes {
		return cfg.core_start+(visit-cfg.core_start)%core, true
	}
	return visit-core*(cfg.passes-1), false
}

@(private)
ink_vk_swa_capacity :: proc(capacity, window: int) -> int {
	return math.next_power_of_two(min(capacity, window+max(INKLING2_VK_PREFILL_CHUNK-1, INKLING2_ROLLBACK_DEPTH)))
}

@(private)
ink_vk_state :: proc(engine: ^Inkling2_Vk_Engine, capacity: int) -> vk.Vk_Error {
	vk.mem_use(.Kv)
	tracy.zone("load.vk_state")
	weights := engine.weights
	cfg := &weights.cfg
	width := cfg.width
	physical := len(weights.layers)
	core := cfg.core_end-cfg.core_start
	engine.visits = physical+(cfg.passes-1)*core
	engine.block_rows = (physical+cfg.block_size-1)/cfg.block_size
	engine.slots = make([]Inkling2_Vk_Slot, engine.visits)
	max_query, max_heads, max_kv, hidden, used := 0, 0, 0, 0, 0
	table, split_words, tile_stride := 0, 1, 0
	for &slot, index in engine.slots {
		slot.physical, slot.repeat = ink_vk_visit(cfg, index)
		layer := &weights.layers[slot.physical]
		kv := layer.kv_heads*layer.dim
		max_query = max(max_query, layer.heads*layer.dim)
		max_heads = max(max_heads, layer.heads)
		max_kv = max(max_kv, kv)
		hidden = max(hidden, layer.hidden)
		used = max(used, layer.used)
		table = max(table, layer.heads*layer.rel_bias.rows)
		tile_stride = max(tile_stride, ink_vk_tile_stride(layer, cfg))
		slot.capacity = capacity
		if layer.swa {
			slot.capacity = ink_vk_swa_capacity(capacity, cfg.window)
		}
		if layer.dim == 128 && layer.heads == 3*layer.kv_heads {
			splits := vk_attn_split_count(&engine.ctx.caps, capacity, layer.kv_heads)
			split_words = max(split_words, min(capacity, DFLASH_BLOCK)*layer.heads*splits*130)
		}
		slot.keys = ink_vk_buffer(engine, slot.capacity*quant.kv_device_row_bytes(engine.cache_type_k, kv)) or_return
		slot.values = ink_vk_buffer(engine, slot.capacity*quant.kv_device_row_bytes(engine.cache_type_v, kv)) or_return
		for &history, branch in slot.history {
			channels := branch < 2 ? kv : width
			history = ink_vk_buffer(engine, 4*channels*(cfg.conv-1)*(1+INKLING2_ROLLBACK_DEPTH)) or_return
		}
	}
	Buffer :: struct {dst: ^^vk.Buffer, count: int}
	buffers := [?]Buffer{
		{&engine.rel_input, max_heads*cfg.relative},
		{&engine.zero, max(width, cfg.experts)}, {&engine.cur, width}, {&engine.prelude, width},
		{&engine.blocks, width*engine.block_rows}, {&engine.bank, width*engine.block_rows}, {&engine.tail, width},
		{&engine.branch, width}, {&engine.mixed, width},
		{&engine.gain, width}, {&engine.forget, width}, {&engine.result, width},
		{&engine.key, max_kv}, {&engine.value, max_kv}, {&engine.relative, max_heads*((cfg.relative+31)&~31)},
		{&engine.sinks, max_heads}, {&engine.gate, max_query},
		{&engine.gate_up, used*hidden*2},
		{&engine.activated, used*hidden}, {&engine.down, used*width},
		{&engine.row_ids, 2*used},
	}
	for buffer in buffers {
		buffer.dst^ = ink_vk_buffer(engine, 4*INKLING2_VK_PREFILL_CHUNK*buffer.count) or_return
	}
	// Small dense GEMMs split columns across z copies before gemm_merge adds them.
	for buffer in ([?]Buffer{
		{&engine.rank, max(1, cfg.rank)},
		{&engine.router, cfg.experts},
		{&engine.taps, max_heads*cfg.conv},
	}) {
		split_tokens := vk.gemm_split_tokens(buffer.count, INKLING2_VK_PREFILL_CHUNK)
		buffer.dst^ = ink_vk_buffer(engine, 4*split_tokens*buffer.count) or_return
	}
	// Alias attention/controller scratch whose lifetimes never overlap MoE or each other.
	engine.rel_table = ink_vk_alias(engine, engine.gate_up, 4*INKLING2_VK_PREFILL_CHUNK*table) or_return
	engine.pair = ink_vk_alias(engine, engine.gate_up, 4*INKLING2_VK_PREFILL_CHUNK*2*width) or_return
	engine.attended = ink_vk_alias(engine, engine.activated, 4*INKLING2_VK_PREFILL_CHUNK*max_query) or_return
	engine.message = ink_vk_alias(engine, engine.activated, 4*INKLING2_VK_PREFILL_CHUNK*width) or_return
	engine.query = ink_vk_alias(engine, engine.down, 4*INKLING2_VK_PREFILL_CHUNK*max_query) or_return
	logit_count := DFLASH_BLOCK*cfg.n_vocab_unpadded
	engine.logits = ink_vk_alias(engine, engine.gate_up, 4*logit_count) or_return
	for buffer in ([?]Buffer{{&engine.single, max(2*width, cfg.rank, max_query)},
		{&engine.split_partials, split_words}, {&engine.tiles, 32*tile_stride}}) {
		buffer.dst^ = ink_vk_buffer(engine, 4*buffer.count) or_return
	}
	engine.indirect = ink_vk_buffer(engine, 13*4, .Device_Local, {.STORAGE_BUFFER, .INDIRECT_BUFFER}) or_return
	usage := vulkan.BufferUsageFlags{.STORAGE_BUFFER}
	if engine.ctx.caps.conditional_rendering {
		usage += {.CONDITIONAL_RENDERING_EXT}
	}
	engine.ready = ink_vk_buffer(engine, 4*(engine.visits+1), .Host_Visible, usage) or_return
	engine.plans = ink_vk_buffer(engine, 4*5*used*INKLING2_VK_PREFILL_CHUNK, .Device_Mapped) or_return
	engine.meta = ink_vk_buffer(engine, 4*2*used*INKLING2_VK_PREFILL_CHUNK, .Device_Mapped) or_return
	engine.sorted = ink_vk_buffer(engine, 4*2*used*INKLING2_VK_PREFILL_CHUNK, .Device_Mapped) or_return
	for buffer in ([?]Buffer{{&engine.embedding, width*INKLING2_VK_PREFILL_CHUNK}, {&engine.ids, used*INKLING2_VK_PREFILL_CHUNK},
		{&engine.probs, used*INKLING2_VK_PREFILL_CHUNK},
		{&engine.residency, engine.visits*cfg.experts}, {&engine.wave, cfg.experts},
		{&engine.routes, engine.visits*(2+3*used)}, {&engine.bucket, 2*engine.visits+4*used*INKLING2_VK_PREFILL_CHUNK},
		{&engine.readback, logit_count}, {&engine.partials, DFLASH_BLOCK*2*((cfg.n_vocab_unpadded+1023)/1024)},
		{&engine.captures, 4*width*INKLING2_VK_PREFILL_CHUNK}}) {
		buffer.dst^ = ink_vk_buffer(engine, 4*buffer.count, .Readback) or_return
	}
	slice.fill(slice.from_ptr((^i32)(engine.residency.mapped), engine.visits*cfg.experts), -1)
	vk.zero_buffer(&engine.ctx, engine.zero) or_return
	engine.state_bytes = engine.allocated-engine.dense_bytes
	return .None
}

// ink_vk_batch_sets is the most sets one layer of a batch can add.
@(private)
ink_vk_batch_sets :: proc(tokens: int, aligned_width, aligned_rank, aligned_output: bool) -> int {
	per_token := 0
	if !aligned_width {
		per_token += 13
	}
	if !aligned_rank {
		per_token += 4*2
	}
	if !aligned_output {
		per_token += 1
	}
	return 64+per_token*tokens
}

@(private)
ink_vk_expert_slots :: proc(cfg: ^Inkling2_Config, caches: []Inkling2_Vk_Cache, budget: u64, max_range: int, slots: []int) {
	remaining := budget
	slice.fill(slots, 0)
	for {
		before := remaining
		for pass in 0..<max(1, cfg.passes) {
			for cache, index in caches {
				if pass > 0 && (index < cfg.core_start || index >= cfg.core_end) {
					continue
				}
				if slots[index] < min(cfg.experts, max_range/cache.stride) && u64(cache.stride) <= remaining {
					slots[index] += 1
					remaining -= u64(cache.stride)
				}
			}
		}
		if remaining == before {
			break
		}
	}
}

@(private)
ink_vk_layer_full_resident :: proc(cache: ^Inkling2_Vk_Cache) -> bool {
	return len(cache.hits) > 0 && len(cache.owners) == len(cache.hits)
}

@(private)
ink_vk_residency :: proc(engine: ^Inkling2_Vk_Engine) -> vk.Vk_Error {
	vk.mem_use(.Expert_Slabs)
	tracy.zone("load.vk_experts")
	weights := engine.weights
	experts := weights.cfg.experts
	engine.cache = make([]Inkling2_Vk_Cache, len(weights.layers))
	max_stride, stream_size := 0, 0
	for &cache, index in engine.cache {
		layer := &weights.layers[index]
		gate_up := ink_vk_payload_size(layer.gate_up, experts) or_return
		down := ink_vk_payload_size(layer.down, experts) or_return
		cache.down_offset = (gate_up+15)&~15
		cache.stride = (cache.down_offset+down+31)&~15
		max_stride = max(max_stride, cache.stride)
		stream_size = max(stream_size, min(experts, 32)*cache.stride)
		cache.hits = make([]u32, experts)
	}
	if engine.allocated >= engine.budget {
		return .Memory_Allocate_Failed
	}
	stream_size = min(stream_size, int(engine.ctx.caps.max_storage_buffer_range), int(engine.budget-engine.allocated)&~15)
	if stream_size < max_stride {
		return .Invalid_Buffer_Size
	}
	engine.stream = ink_vk_buffer(engine, stream_size) or_return
	engine.stream_bytes = u64(stream_size)
	vk.transfer_ring_init(&engine.ctx, &engine.ring, u64(max_stride)) or_return
	cfg := &weights.cfg
	counts := make([]int, len(engine.cache))
	defer delete(counts)
	ink_vk_expert_slots(cfg, engine.cache, engine.budget-engine.allocated, int(engine.ctx.caps.max_storage_buffer_range), counts)
	loop_slots, outer_slots := 0, 0
	for &cache, index in engine.cache {
		slots := counts[index]
		if cfg.core_start <= index && index < cfg.core_end {
			loop_slots += slots
		} else {
			outer_slots += slots
		}
		if slots > 0 {
			cache.buffer = ink_vk_buffer(engine, slots*cache.stride) or_return
			cache.owners = make([]int, slots)
			engine.expert_bytes += cache.buffer.size
		}
		if ink_vk_layer_full_resident(&cache) {
			for &owner, id in cache.owners {
				ink_vk_stage(engine, index, id, id*cache.stride, cache.buffer) or_return
				owner = id+1
			}
		}
	}
	ink_vk_drain(engine) or_return
	residency := slice.from_ptr((^i32)(engine.residency.mapped), engine.visits*experts)
	for slot, visit in engine.slots {
		if ink_vk_layer_full_resident(&engine.cache[slot.physical]) {
			for id in 0..<experts {
				residency[visit*experts+id] = i32(id)
			}
		}
	}
	core := cfg.core_end-cfg.core_start
	fmt.eprintfln("Inkling2: expert slots, core %d/%d, outer %d/%d (%d MiB)",
		loop_slots, core*experts, outer_slots, (len(engine.cache)-core)*experts, engine.expert_bytes>>20)
	return .None
}

inkling2_vk_init :: proc(engine: ^Inkling2_Vk_Engine, weights: ^Inkling2_Weights, capacity: int,
	budget: u64 = 0, low_priority := false, threads := 1, on_submit_timeout: proc(timeout_ns: u64) -> ! = nil,
	cache_type_k: quant.KV_Cache_Type = .Auto, cache_type_v: quant.KV_Cache_Type = .Auto,
	draft: ^DFlash_Weights = nil) -> (err: vk.Vk_Error) {
	if capacity < 1 || capacity > weights.cfg.context_length ||
	   inkling2_backend_select(.Vulkan, weights, nil, cache_type_k, cache_type_v).backend != .Vulkan {
		return .Device_Unsupported
	}
	vk.vk_init_with_options(&engine.ctx, {low_priority = low_priority, on_submit_timeout = on_submit_timeout}) or_return
	defer if err != .None {
		inkling2_vk_destroy(engine)
	}
	if inkling2_backend_select(.Vulkan, weights, &engine.ctx.caps, cache_type_k, cache_type_v).backend != .Vulkan {
		return .Device_Unsupported
	}
	memory := vk.query_memory_budget(&engine.ctx)
	available := memory.device_local_budget_bytes-min(memory.device_local_usage_bytes, memory.device_local_budget_bytes)
	limit := min(available, budget)
	if budget == 0 {
		snapshot := Linux_Resource_Snapshot{vram_total_bytes = memory.device_local_size_bytes, vram_used_bytes = memory.device_local_usage_bytes}
		limit = min(available, os_resource_compute_budget(low_priority ? .Low : .High, snapshot).vram_budget_bytes)
	}
	if limit <= RESIDENCY_HEADROOM_BYTES {
		return .Memory_Allocate_Failed
	}
	engine.budget = limit-RESIDENCY_HEADROOM_BYTES
	engine.weights = weights
	engine.pipes = make(map[string]vk.Compute_Pipeline)
	engine.uploaded = make(map[rawptr]^vk.Buffer)
	engine.tap_visits = {-1, -1, -1, -1}
	// Timing is best effort: without timestamps the budget keeps its seed.
	engine.decode_timing.queries, _ = vk.create_timestamp_queries(&engine.ctx, 2)
	engine.resources.timing = &engine.decode_timing
	engine.host.tokens = make([]i32, capacity)
	engine.host.cur = make([]f32, weights.cfg.width)
	engine.host.logits = make([]f32, weights.cfg.n_vocab_unpadded)
	if tensor.thread_pool_init(&engine.host.pool, threads) != .None {
		return .Memory_Allocate_Failed
	}
	engine.cache_type_k = inkling2_vk_cache_type(cache_type_k)
	engine.cache_type_v = inkling2_vk_cache_type(cache_type_v)
	engine.prep, engine.prefill, engine.split = "attn_rel_prep.spv", "attn_gqa_prefill_rel.spv", "attn_gqa_split_rel_gqa3.spv"
	if engine.cache_type_k != .F16 || engine.cache_type_v != .F16 {
		engine.prep, engine.prefill, engine.split = "attn_rel_prep_typed.spv", "attn_gqa_prefill_rel_typed.spv", "attn_gqa_split_rel_gqa3_typed.spv"
	}
	margin := 64*(INKLING2_VK_DECODE_CHAIN+1)
	for layer in weights.layers {
		margin = max(margin, ink_vk_batch_sets(INKLING2_VK_PREFILL_CHUNK, weights.cfg.width%32 == 0,
			weights.cfg.rank%32 == 0, layer.output.cols%32 == 0))
	}
	// And the output, or the end of an expert wave, in the same recording.
	engine.set_margin = u32(margin+64)
	// Inkling-2-Mini uses at most 21 sets for each visit in prefill, decode,
	// DSpark and image runs, so a reset is rare.
	core := weights.cfg.core_end-weights.cfg.core_start
	sets := engine.set_margin+u32(48*(len(weights.layers)+(weights.cfg.passes-1)*core))
	engine.arena = vk.descriptor_arena_create(&engine.ctx, sets, 13*sets) or_return
	Spec :: struct {name: string, bindings, words: int}
	for spec in ([?]Spec{
		{"block_mix.spv", 5, 17}, {"block_mix_pair.spv", 6, 17}, {"loop_ctrl_concat.spv", 7, 10}, {"loop_ctrl_apply.spv", 7, 10},
		{"conv_causal.spv", 5, 13}, {engine.prep, 9, 18}, {"attn_rel_bias16.spv", 3, 4}, {engine.prefill, 7, 18}, {"attn_gqa_prefill_rel_dim128.spv", 7, 18},
		{engine.split, 13, 18}, {"attn_gqa_merge_rel.spv", 13, 18},
		{"moe_bucket.spv", 9, 18}, {"moe_plan_batch.spv", 7, 14},
		{"moe_route_sigmoid_fused.spv", 13, 16}, {"moe_combine_no_shared.spv", 6, 4},
		{"moe_route_sigmoid_batch.spv", 13, 16}, {"situ.spv", 5, 7}, {"moe_combine_batch_no_shared.spv", 6, 4},
		{"softcap.spv", 1, 3}, {"norm_rms.spv", 4, 4}, {"argmax_partial.spv", 2, 4}, {"gemm_merge.spv", 3, 5},
		{"gemv_split_f32_r1.spv", 3, 6}, {"gemv_split_f32_m.spv", 3, 6},
	}) {
		_ = ink_vk_pipeline(engine, spec.name, spec.bindings, spec.words) or_return
	}
	ink_vk_weights(engine) or_return
	ink_vk_state(engine, capacity) or_return
	if draft != nil {
		if len(draft.target_layers) > len(engine.tap_visits) {
			return .Device_Unsupported
		}
		for &visit, index in engine.tap_visits {
			visit = index < len(draft.target_layers) ? int(draft.target_layers[index]) : -1
		}
		dflash_vram := dflash_vk_init(&engine.dflash, &engine.ctx, draft, ink_vk_weight(engine, weights.output), capacity, engine.logits) or_return
		engine.dflash_ready = true
		engine.allocated += dflash_vram
		engine.state_bytes += dflash_vram
	}
	ink_vk_residency(engine) or_return
	return inkling2_vk_reset(engine)
}
