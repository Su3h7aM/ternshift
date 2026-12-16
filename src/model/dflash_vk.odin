package model

import "core:math"
import "core:slice"
import "core:strings"
import "vendor:vulkan"
import "../cpu"
import "../quant"
import "../tensor"
import "../vk"

// DFLASH_VK_CHUNK is the most trunk positions one dflash_vk_inject takes: the
// Inkling2 Vulkan prefill chunk, so one trunk submission feeds one inject.
DFLASH_VK_CHUNK :: INKLING2_VK_PREFILL_CHUNK

// DFLASH_VK_CONTEXTS is the length of the ring of mixed trunk contexts. The
// Markov head of a round at position p reads the context of p-1, and the trunk
// rolls back at most INKLING2_ROLLBACK_DEPTH positions.
DFLASH_VK_CONTEXTS :: INKLING2_ROLLBACK_DEPTH+1

// DFlash_Vk_Cache is the F16 key and value cache of one draft layer. A sliding
// window layer keeps a power-of-two ring of `rows` (mask rows-1) when that is
// smaller than the whole context; any other layer has one row per position
// (mask 0).
DFlash_Vk_Cache :: struct {
	keys, values: ^vk.Buffer,
	rows, mask: int,
}

// DFlash_Vk_Engine runs the DFlash block-diffusion draft and its Markov head
// on the trunk's Vulkan device. It shares the trunk's Compute_Context and LM
// head buffer and reads the trunk's tapped hidden rows straight from a GPU
// buffer, so a round moves only the anchor embedding in and the drafted token
// ids out. The caller tracks positions: inject every trunk position once
// (again after a rollback overwrites it) before drafting past it.
DFlash_Vk_Engine :: struct {
	ctx: ^vk.Compute_Context,
	weights: ^DFlash_Weights,
	command: vk.Command,
	arena: vk.Descriptor_Arena,
	buffers: [dynamic]^vk.Buffer,
	uploaded: map[rawptr]^vk.Buffer,
	pipes: map[string]vk.Compute_Pipeline,
	gemv, gemm: [tensor.DType]string,
	gather: string,
	caches: []DFlash_Vk_Cache,
	// mixed holds one tap mix per row of `mixes`: row 0 is the Markov context,
	// row 1+i the context keys and values of layer i.
	mixed: []^vk.Buffer,
	output, zero, stage, masks, mixes, mix_norms, contexts: ^vk.Buffer,
	hidden, sum, normed, query, key, value, attended, gate, up, logits: ^vk.Buffer,
	joint, chunks, markov, prev, scores, partials, tokens: ^vk.Buffer,
	capacity, groups: int,
	vram_bytes: u64,
}

dflash_vk_destroy :: proc(engine: ^DFlash_Vk_Engine) {
	if engine.ctx == nil {
		engine^ = {}
		return
	}
	vk.cmd_cancel(&engine.command)
	vk.descriptor_arena_destroy(engine.ctx, &engine.arena)
	for name, pipeline in engine.pipes {
		local := pipeline
		vk.destroy_compute_pipeline(engine.ctx, &local)
		delete(name)
	}
	delete(engine.pipes)
	for buffer in engine.buffers {
		vk.destroy_buffer(engine.ctx, buffer)
		free(buffer)
	}
	delete(engine.buffers)
	delete(engine.uploaded)
	delete(engine.caches)
	delete(engine.mixed)
	engine^ = {}
}

@(private)
dfv_buffer :: proc(engine: ^DFlash_Vk_Engine, size: int, kind: vk.Buffer_Kind = .Device_Local) -> (^vk.Buffer, vk.Vk_Error) {
	bytes := u64((size+3)&~3)
	if size <= 0 || bytes > u64(engine.ctx.caps.max_storage_buffer_range) {
		return nil, .Invalid_Buffer_Size
	}
	buffer := new(vk.Buffer)
	err: vk.Vk_Error
	buffer^, err = vk.create_buffer(engine.ctx, bytes, kind)
	if err != .None {
		free(buffer)
		return nil, err
	}
	append(&engine.buffers, buffer)
	engine.vram_bytes += bytes
	return buffer, .None
}

@(private)
dfv_pipeline :: proc(engine: ^DFlash_Vk_Engine, name: string, bindings, words: int) -> (key: string, err: vk.Vk_Error) {
	for existing in engine.pipes {
		if existing == name {
			return existing, .None
		}
	}
	pipeline := vk.create_compute_pipeline(engine.ctx, name, bindings, u32(words*4)) or_return
	key = strings.clone(name)
	pipeline.profile_name = key
	engine.pipes[key] = pipeline
	return key, .None
}

// dfv_upload stores a matrix in the layout the gemv, gemm and gather kernels
// read (Q8_0 repacked to 36-byte blocks, other formats as stored) and a vector
// as f32. It registers the gemv and gemm pipelines of a matrix format.
@(private)
dfv_upload :: proc(engine: ^DFlash_Vk_Engine, view: Tensor_View, dense: bool) -> vk.Vk_Error {
	if len(view.data) == 0 {
		return dense ? .Device_Unsupported : .None
	}
	dtype := view.dtype
	name: [96]u8
	if dense {
		if view.cols%32 != 0 {
			return .Device_Unsupported
		}
		if engine.gemv[dtype] == "" {
			engine.gemv[dtype] = dfv_pipeline(engine, lfm3_vk_shader_name(name[:], "gemv", dtype), 3, 6) or_return
			engine.gemm[dtype] = dfv_pipeline(engine, lfm3_vk_shader_name(name[:], "gemm", dtype), 3, 5) or_return
		}
	}
	key := rawptr(raw_data(view.data))
	if key in engine.uploaded {
		return .None
	}
	data := view.data
	packed: []u8
	defer delete(packed)
	expanded: []f32
	defer delete(expanded)
	if dense && dtype == .Q8_0 {
		size := ink_vk_payload_size(view, 1) or_return
		packed = make([]u8, size)
		ink_vk_pack(packed, view, 1, 0) or_return
		data = packed
	} else if !dense && dtype != .F32 {
		if dtype != .BF16 && dtype != .F16 {
			return .Device_Unsupported
		}
		expanded = make([]f32, view.rows*view.cols)
		for row in 0..<view.rows {
			cpu.embed_row(view.data, dtype, row, view.cols, expanded[row*view.cols:][:view.cols])
		}
		data = slice.to_bytes(expanded)
	}
	buffer := dfv_buffer(engine, len(data)+16) or_return
	engine.uploaded[key] = buffer
	return vk.upload_bytes(engine.ctx, buffer, data)
}

@(private)
dfv_weight :: proc(engine: ^DFlash_Vk_Engine, view: Tensor_View) -> ^vk.Buffer {
	if len(view.data) == 0 {
		return engine.zero
	}
	return engine.uploaded[raw_data(view.data)]
}

// dfv_upload_rows uploads f32 rows: each source view is decoded to `cols` f32
// values and stored at row `index`.
@(private)
dfv_upload_rows :: proc(engine: ^DFlash_Vk_Engine, dst: ^^vk.Buffer, views: []Tensor_View, cols: int) -> vk.Vk_Error {
	values := make([]f32, len(views)*cols)
	defer delete(values)
	for view, index in views {
		row := values[index*cols:][:cols]
		if view.cols != cols || view.rows < 1 {
			return .Device_Unsupported
		}
		cpu.embed_row(view.data, view.dtype, 0, cols, row)
	}
	dst^ = dfv_buffer(engine, 4*len(values)) or_return
	return vk.upload_bytes(engine.ctx, dst^, slice.to_bytes(values))
}

@(private)
dfv_weights :: proc(engine: ^DFlash_Vk_Engine, output: ^vk.Buffer) -> vk.Vk_Error {
	weights := engine.weights
	for &layer in weights.layers {
		for view in ([?]Tensor_View{layer.ctx_key, layer.ctx_value, layer.query, layer.key, layer.value,
			layer.output, layer.gate, layer.up, layer.down}) {
			dfv_upload(engine, view, true) or_return
		}
		for view in ([?]Tensor_View{layer.ctx_key_norm, layer.norm, layer.query_norm, layer.key_norm, layer.ffn_norm}) {
			dfv_upload(engine, view, false) or_return
		}
	}
	for view in ([?]Tensor_View{weights.joint, weights.w1, weights.w2}) {
		dfv_upload(engine, view, true) or_return
	}
	for view in ([?]Tensor_View{weights.embedding_norm, weights.output_norm, weights.joint_bias, weights.bias}) {
		dfv_upload(engine, view, false) or_return
	}
	engine.output = output
	if output == nil {
		dfv_upload(engine, weights.output, true) or_return
		engine.output = dfv_weight(engine, weights.output)
	} else {
		name: [96]u8
		dtype := weights.output.dtype
		if engine.gemm[dtype] == "" {
			engine.gemv[dtype] = dfv_pipeline(engine, lfm3_vk_shader_name(name[:], "gemv", dtype), 3, 6) or_return
			engine.gemm[dtype] = dfv_pipeline(engine, lfm3_vk_shader_name(name[:], "gemm", dtype), 3, 5) or_return
		}
	}
	name: [96]u8
	engine.gather = dfv_pipeline(engine, lfm3_vk_shader_name(name[:], "gather", weights.w1.dtype, "_indirect"), 4, 3) or_return
	masks := make([]Tensor_View, DFLASH_BLOCK-1)
	defer delete(masks)
	for &mask, slot in masks {
		row := tensor_view_row_bytes(weights.masks)
		mask = {dtype = weights.masks.dtype, data = weights.masks.data[slot*row:][:row], rows = 1, cols = weights.width}
	}
	dfv_upload_rows(engine, &engine.masks, masks, weights.width) or_return
	count := len(weights.layers)+1
	mixes := make([]Tensor_View, count)
	defer delete(mixes)
	norms := make([]Tensor_View, count)
	defer delete(norms)
	mixes[0], norms[0] = weights.mix, weights.ctx_norm
	for &layer, index in weights.layers {
		mixes[index+1], norms[index+1] = layer.mix, layer.ctx_norm
	}
	dfv_upload_rows(engine, &engine.mixes, mixes, len(weights.target_layers)) or_return
	return dfv_upload_rows(engine, &engine.mix_norms, norms, weights.width)
}

@(private)
dfv_state :: proc(engine: ^DFlash_Vk_Engine) -> vk.Vk_Error {
	weights := engine.weights
	width, rank, vocab := weights.width, weights.rank, weights.vocab
	query, kv := weights.heads*weights.dim, weights.kv_heads*weights.dim
	engine.caches = make([]DFlash_Vk_Cache, len(weights.layers))
	full := engine.capacity+DFLASH_BLOCK
	for &cache, index in engine.caches {
		cache.rows = full
		if weights.layers[index].swa {
			ring := math.next_power_of_two(weights.window+DFLASH_VK_CHUNK)
			if ring < full {
				cache.rows, cache.mask = ring, ring-1
			}
		}
		cache.keys = dfv_buffer(engine, cache.rows*quant.kv_device_row_bytes(.F16, kv)) or_return
		cache.values = dfv_buffer(engine, cache.rows*quant.kv_device_row_bytes(.F16, kv)) or_return
	}
	engine.mixed = make([]^vk.Buffer, len(weights.layers)+1)
	for &mixed in engine.mixed {
		mixed = dfv_buffer(engine, 4*DFLASH_VK_CHUNK*width) or_return
	}
	engine.groups = (vocab+1023)/1024
	Buffer :: struct {dst: ^^vk.Buffer, count: int}
	for buffer in ([?]Buffer{
		{&engine.zero, max(width, query, vocab)}, {&engine.contexts, DFLASH_VK_CONTEXTS*width},
		{&engine.hidden, DFLASH_BLOCK*width}, {&engine.sum, DFLASH_BLOCK*width}, {&engine.normed, DFLASH_BLOCK*width},
		{&engine.query, DFLASH_BLOCK*query}, {&engine.key, DFLASH_VK_CHUNK*kv}, {&engine.value, DFLASH_VK_CHUNK*kv},
		{&engine.attended, DFLASH_BLOCK*query}, {&engine.gate, DFLASH_BLOCK*weights.hidden}, {&engine.up, DFLASH_BLOCK*weights.hidden},
		{&engine.logits, DFLASH_BLOCK*vocab}, {&engine.joint, 2*(rank+width)}, {&engine.chunks, 3*rank},
		{&engine.markov, rank}, {&engine.prev, rank}, {&engine.scores, vocab}, {&engine.partials, 2*engine.groups},
	}) {
		buffer.dst^ = dfv_buffer(engine, 4*buffer.count) or_return
	}
	engine.stage = dfv_buffer(engine, 4*(width+rank), .Device_Mapped) or_return
	engine.tokens = dfv_buffer(engine, 4*DFLASH_BLOCK, .Readback) or_return
	return vk.zero_buffer(engine.ctx, engine.zero)
}

// dflash_vk_init uploads the draft (every DFlash tensor; Q8_0 repacked for the
// GPU, vectors as f32), allocates its F16 KV cache, contexts and scratch, and
// loads its kernels on `ctx`, the trunk's device. `output` is the trunk's
// uploaded LM head (weights.output in the trunk's dense layout); with nil the
// engine uploads its own copy. `capacity` is the trunk's context capacity.
// It returns the VRAM the draft allocated, without the shared LM head.
dflash_vk_init :: proc(engine: ^DFlash_Vk_Engine, ctx: ^vk.Compute_Context, weights: ^DFlash_Weights,
	output: ^vk.Buffer, capacity: int) -> (vram_bytes: u64, err: vk.Vk_Error) {
	width, dim := weights.width, weights.dim
	if ctx == nil || capacity < 1 || capacity > weights.context_length || len(weights.layers) == 0 ||
	   len(weights.target_layers) == 0 || width%4 != 0 || dim%4 != 0 || dim > 128 || weights.output.cols != width ||
	   weights.rank%lfm3_vk_embed_values_per_block(weights.w1.dtype) != 0 || weights.masks.rows < DFLASH_BLOCK-1 {
		return 0, .Device_Unsupported
	}
	engine^ = {ctx = ctx, weights = weights, capacity = capacity}
	defer if err != .None {
		dflash_vk_destroy(engine)
	}
	engine.pipes = make(map[string]vk.Compute_Pipeline)
	engine.uploaded = make(map[rawptr]^vk.Buffer)
	sets := u32(max(512, 45+12*len(weights.layers)))
	engine.arena = vk.descriptor_arena_create(ctx, sets, sets*8) or_return
	Spec :: struct {name: string, bindings, words: int}
	for spec in ([?]Spec{
		{"dflash_tap_mix.spv", 4, 5}, {"dflash_markov_gate.spv", 4, 1}, {"dflash_logit_mix.spv", 3, 4},
		{"qk_norm_rope.spv", 8, 12}, {"attn_gqa_prefill_block.spv", 7, 18}, {"norm_rms.spv", 4, 4},
		{"swiglu.spv", 3, 1}, {"argmax_partial.spv", 2, 4},
	}) {
		_ = dfv_pipeline(engine, spec.name, spec.bindings, spec.words) or_return
	}
	dfv_weights(engine, output) or_return
	dfv_state(engine) or_return
	dflash_vk_reset(engine) or_return
	return engine.vram_bytes, .None
}

@(private)
dfv_begin :: proc(engine: ^DFlash_Vk_Engine) -> vk.Vk_Error {
	vk.descriptor_arena_reset(engine.ctx, &engine.arena) or_return
	engine.command = vk.cmd_begin(engine.ctx) or_return
	return .None
}

@(private)
dfv_submit :: proc(engine: ^DFlash_Vk_Engine) -> vk.Vk_Error {
	vk.cmd_barrier_host_read(&engine.command)
	return vk.cmd_end_and_submit(&engine.command)
}

@(private)
dfv_barrier :: proc(engine: ^DFlash_Vk_Engine) {
	barrier := vulkan.MemoryBarrier{
		sType = .MEMORY_BARRIER, srcAccessMask = {.MEMORY_WRITE}, dstAccessMask = {.MEMORY_READ, .MEMORY_WRITE},
	}
	vulkan.CmdPipelineBarrier(engine.command.buffer, {.ALL_COMMANDS}, {.ALL_COMMANDS}, {}, 1, &barrier, 0, nil, 0, nil)
}

// dfv_copy copies `count` f32 values; offsets count f32 values too. The caller
// places barriers around a group of copies.
@(private)
dfv_copy :: proc(engine: ^DFlash_Vk_Engine, dst, src: ^vk.Buffer, count: int, to := 0, from := 0) {
	region := vulkan.BufferCopy{
		srcOffset = vulkan.DeviceSize(4*from), dstOffset = vulkan.DeviceSize(4*to), size = vulkan.DeviceSize(4*count),
	}
	vulkan.CmdCopyBuffer(engine.command.buffer, src.handle, dst.handle, 1, &region)
}

@(private)
dfv_dispatch :: proc(engine: ^DFlash_Vk_Engine, name: string, buffers: []^vk.Buffer, params: []u32, groups: int) -> vk.Vk_Error {
	pipeline := &engine.pipes[name]
	if groups < 1 || groups > int(engine.ctx.caps.max_compute_workgroup_count[0]) {
		return .Device_Unsupported
	}
	set := vk.descriptor_arena_bind(engine.ctx, &engine.arena, pipeline, buffers) or_return
	command := &engine.command
	vk.cmd_bind_pipeline(command, pipeline)
	lfm3_vk_bind_set(command, set)
	vk.cmd_push_constants(command, pipeline, raw_data(params), u32(4*len(params)))
	vk.cmd_dispatch(command, u32(groups), 1)
	vk.cmd_barrier_compute(command)
	return .None
}

// dfv_project runs dst[token] = view[:rows] . src[token] for `tokens` rows:
// one gemv for a single row, else one gemm.
@(private)
dfv_project :: proc(engine: ^DFlash_Vk_Engine, dst: ^vk.Buffer, view: Tensor_View, src: ^vk.Buffer,
	tokens: int, rows := 0, weight: ^vk.Buffer = nil) -> vk.Vk_Error {
	rows := rows > 0 ? rows : view.rows
	buffers := []^vk.Buffer{weight != nil ? weight : dfv_weight(engine, view), src, dst}
	if tokens > 1 {
		groups, tiles := lfm3_vk_gemm_groups(rows, tokens)
		if int(tiles) > int(engine.ctx.caps.max_compute_workgroup_count[1]) {
			return .Device_Unsupported
		}
		pipeline := &engine.pipes[engine.gemm[view.dtype]]
		set := vk.descriptor_arena_bind(engine.ctx, &engine.arena, pipeline, buffers) or_return
		params := [5]u32{u32(rows), u32(view.cols), u32(tokens), 0, 0}
		command := &engine.command
		vk.cmd_bind_pipeline(command, pipeline)
		lfm3_vk_bind_set(command, set)
		vk.cmd_push_constants(command, pipeline, &params, size_of(params))
		vk.cmd_dispatch(command, groups, tiles)
		vk.cmd_barrier_compute(command)
		return .None
	}
	params, groups := lfm3_vk_dense_plan({dtype = view.dtype, rows = rows, cols = view.cols})
	return dfv_dispatch(engine, engine.gemv[view.dtype], buffers,
		{u32(rows), u32(view.cols), 0, params.lanes_per_row_log2, params.reserved[0], 0}, int(groups))
}

// dfv_norm runs norm_rms over `rows` rows of the width: out = RMSNorm(sub) *
// weight, or with `residual` sub = sub + residual first and kept in sub.
@(private)
dfv_norm :: proc(engine: ^DFlash_Vk_Engine, sub, residual, out: ^vk.Buffer, weight: Tensor_View, rows: int) -> vk.Vk_Error {
	weights := engine.weights
	add := u32(residual != nil)
	return dfv_dispatch(engine, "norm_rms.spv",
		{sub, residual != nil ? residual : engine.zero, dfv_weight(engine, weight), out},
		{u32(weights.width), add, add, transmute(u32)weights.epsilon}, rows)
}

// dfv_store normalizes and rotates `tokens` rows of `heads` query heads in
// engine.query (none with heads 0) and of the KV heads in engine.key, and
// stores the keys and engine.value in layer `index`'s cache at `position`.
@(private)
dfv_store :: proc(engine: ^DFlash_Vk_Engine, index, position, tokens, heads: int, query_norm, key_norm: Tensor_View) -> vk.Vk_Error {
	weights := engine.weights
	cache := &engine.caches[index]
	query := heads > 0 ? engine.query : engine.zero
	dim := u32(weights.dim)
	f16 := u32(quant.KV_Cache_Type.F16)
	return dfv_dispatch(engine, "qk_norm_rope.spv",
		{query, engine.key, engine.value, dfv_weight(engine, query_norm), dfv_weight(engine, key_norm), engine.zero,
		 cache.keys, cache.values},
		{u32(tokens), u32(heads), u32(weights.kv_heads), dim, dim, u32(position), 0, f16, f16, u32(cache.mask),
		 transmute(u32)weights.base, transmute(u32)weights.epsilon},
		tokens*(heads+weights.kv_heads))
}

dflash_vk_reset :: proc(engine: ^DFlash_Vk_Engine) -> vk.Vk_Error {
	dfv_begin(engine) or_return
	defer vk.cmd_cancel(&engine.command)
	for cache in engine.caches {
		vk.cmd_fill_buffer(&engine.command, cache.keys) or_return
		vk.cmd_fill_buffer(&engine.command, cache.values) or_return
	}
	vk.cmd_fill_buffer(&engine.command, engine.contexts) or_return
	dfv_barrier(engine)
	return dfv_submit(engine)
}

// dflash_vk_inject feeds the draft the trunk's taps for positions position ..<
// position+tokens. `taps` holds len(weights.target_layers) blocks of `tokens`
// rows of width f32 values, in target_layers order (the trunk's capture
// buffer). It stores each position's context keys and values in every layer
// and keeps the mixed contexts of the last DFLASH_VK_CONTEXTS positions.
dflash_vk_inject :: proc(engine: ^DFlash_Vk_Engine, taps: ^vk.Buffer, position: int, tokens := 1) -> vk.Vk_Error {
	weights := engine.weights
	width := weights.width
	count := len(weights.target_layers)
	if taps == nil || tokens < 1 || tokens > DFLASH_VK_CHUNK || position < 0 || position+tokens > engine.capacity ||
	   taps.size < u64(4*count*tokens*width) {
		return .Invalid_Buffer_Size
	}
	dfv_begin(engine) or_return
	defer vk.cmd_cancel(&engine.command)
	for mixed, row in engine.mixed {
		dfv_dispatch(engine, "dflash_tap_mix.spv", {taps, engine.mixes, engine.mix_norms, mixed},
			{u32(width), u32(tokens), u32(count), u32(row), transmute(u32)weights.epsilon}, tokens) or_return
	}
	dfv_barrier(engine)
	for token in max(0, tokens-DFLASH_VK_CONTEXTS)..<tokens {
		dfv_copy(engine, engine.contexts, engine.mixed[0], width, (position+token)%DFLASH_VK_CONTEXTS*width, token*width)
	}
	for &layer, index in weights.layers {
		dfv_project(engine, engine.key, layer.ctx_key, engine.mixed[index+1], tokens) or_return
		dfv_project(engine, engine.value, layer.ctx_value, engine.mixed[index+1], tokens) or_return
		dfv_store(engine, index, position, tokens, 0, {}, layer.ctx_key_norm) or_return
	}
	dfv_barrier(engine)
	return dfv_submit(engine)
}

// dfv_block runs the draft layers over the block [anchor, mask_1 .. mask_7]
// at positions position ..< position+DFLASH_BLOCK and leaves the output-normed
// rows in engine.normed. engine.stage holds the anchor's raw embedding.
@(private)
dfv_block :: proc(engine: ^DFlash_Vk_Engine, position: int) -> vk.Vk_Error {
	weights := engine.weights
	width := weights.width
	hidden, sum := engine.hidden, engine.sum
	dfv_norm(engine, engine.stage, nil, hidden, weights.embedding_norm, 1) or_return
	dfv_barrier(engine)
	dfv_copy(engine, hidden, engine.masks, (DFLASH_BLOCK-1)*width, width)
	dfv_barrier(engine)
	dfv_norm(engine, hidden, nil, engine.normed, weights.layers[0].norm, DFLASH_BLOCK) or_return
	f16 := u32(quant.KV_Cache_Type.F16)
	for &layer, index in weights.layers {
		dfv_project(engine, engine.query, layer.query, engine.normed, DFLASH_BLOCK) or_return
		dfv_project(engine, engine.key, layer.key, engine.normed, DFLASH_BLOCK) or_return
		dfv_project(engine, engine.value, layer.value, engine.normed, DFLASH_BLOCK) or_return
		dfv_store(engine, index, position, DFLASH_BLOCK, weights.heads, layer.query_norm, layer.key_norm) or_return
		cache := &engine.caches[index]
		attn := Lfm3_Vk_Attn_Params{
			n_tokens = DFLASH_BLOCK, n_head = u32(weights.heads), n_head_kv = u32(weights.kv_heads), head_dim = u32(weights.dim),
			start_pos = u32(position), swa_window = layer.swa ? u32(weights.window) : 0, kv_type_k = f16, kv_type_v = f16,
			kv_ring_mask = u32(cache.mask), scale = 1/math.sqrt(f32(weights.dim)),
		}
		zero := engine.zero
		dfv_dispatch(engine, "attn_gqa_prefill_block.spv",
			{engine.query, engine.attended, cache.keys, cache.values, zero, zero, zero},
			slice.from_ptr((^u32)(&attn), size_of(attn)/4), weights.heads*((DFLASH_BLOCK+31)/32)) or_return
		dfv_project(engine, sum, layer.output, engine.attended, DFLASH_BLOCK) or_return
		dfv_norm(engine, sum, hidden, engine.normed, layer.ffn_norm, DFLASH_BLOCK) or_return
		dfv_project(engine, engine.gate, layer.gate, engine.normed, DFLASH_BLOCK) or_return
		dfv_project(engine, engine.up, layer.up, engine.normed, DFLASH_BLOCK) or_return
		count := DFLASH_BLOCK*weights.hidden
		dfv_dispatch(engine, "swiglu.spv", {engine.gate, engine.up, engine.gate}, {u32(count)}, (count+63)/64) or_return
		dfv_project(engine, hidden, layer.down, engine.gate, DFLASH_BLOCK) or_return
		next := index+1 < len(weights.layers) ? weights.layers[index+1].norm : weights.output_norm
		dfv_norm(engine, hidden, sum, engine.normed, next, DFLASH_BLOCK) or_return
	}
	return .None
}

// dfv_markov records `steps` Markov head steps. Step s reads block row s, the
// previous token's markov_w1 row in engine.prev (the anchor's for step 1) and
// the recurrent state, and writes its greedy token to engine.tokens[s] and
// that token's markov_w1 row to engine.prev.
@(private)
dfv_markov :: proc(engine: ^DFlash_Vk_Engine, position, steps: int) -> vk.Vk_Error {
	weights := engine.weights
	width, rank, vocab := weights.width, weights.rank, weights.vocab
	dfv_project(engine, engine.logits, weights.output, engine.normed, DFLASH_BLOCK, vocab, engine.output) or_return
	dfv_barrier(engine)
	vk.cmd_fill_buffer(&engine.command, engine.joint, 0, u64(4*rank)) or_return
	dfv_copy(engine, engine.joint, engine.stage, rank, rank, width)
	dfv_copy(engine, engine.joint, engine.contexts, width, 2*rank+width, (position-1)%DFLASH_VK_CONTEXTS*width)
	has_bias := u32(weights.bias.rows > 0)
	for step in 1..=steps {
		dfv_barrier(engine)
		dfv_copy(engine, engine.joint, engine.normed, width, 2*rank, step*width)
		dfv_barrier(engine)
		dfv_project(engine, engine.chunks, weights.joint, engine.joint, 1) or_return
		dfv_dispatch(engine, "dflash_markov_gate.spv",
			{engine.chunks, dfv_weight(engine, weights.joint_bias), engine.joint, engine.markov}, {u32(rank)}, (rank+63)/64) or_return
		dfv_project(engine, engine.scores, weights.w2, engine.markov, 1, vocab) or_return
		dfv_dispatch(engine, "dflash_logit_mix.spv", {engine.logits, dfv_weight(engine, weights.bias), engine.scores},
			{u32(vocab), u32(step), has_bias, transmute(u32)weights.cap}, (vocab+63)/64) or_return
		dfv_dispatch(engine, "argmax_partial.spv", {engine.scores, engine.partials},
			{u32(vocab), u32(engine.groups), 0, 0}, engine.groups) or_return
		dfv_dispatch(engine, engine.gather, {dfv_weight(engine, weights.w1), engine.partials, engine.prev, engine.tokens},
			{u32(rank), u32(engine.groups), u32(step)}, rank/lfm3_vk_embed_values_per_block(weights.w1.dtype)) or_return
		dfv_barrier(engine)
		dfv_copy(engine, engine.joint, engine.prev, rank, rank)
	}
	return .None
}

// dflash_vk_draft drafts len(out_tokens) (1 ..< DFLASH_BLOCK) tokens after
// `anchor`, the token at trunk position `position`: one block pass over the
// draft layers, then that many Markov steps, in one submission. The trunk
// positions before `position` must be injected. It reads back only the
// drafted token ids.
dflash_vk_draft :: proc(engine: ^DFlash_Vk_Engine, anchor: i32, position: int, out_tokens: []i32) -> vk.Vk_Error {
	weights := engine.weights
	steps := len(out_tokens)
	if steps < 1 || steps >= DFLASH_BLOCK || position < 1 || position > engine.capacity || anchor < 0 || int(anchor) >= weights.vocab {
		return .Invalid_Buffer_Size
	}
	width, rank := weights.width, weights.rank
	stage := slice.from_ptr((^f32)(engine.stage.mapped), width+rank)
	cpu.embed_row(weights.embedding.data, weights.embedding.dtype, int(anchor), width, stage[:width])
	cpu.embed_row(weights.w1.data, weights.w1.dtype, int(anchor), rank, stage[width:])
	dfv_begin(engine) or_return
	defer vk.cmd_cancel(&engine.command)
	dfv_block(engine, position) or_return
	dfv_markov(engine, position, steps) or_return
	dfv_submit(engine) or_return
	ids := slice.from_ptr((^i32)(engine.tokens.mapped), DFLASH_BLOCK)
	copy(out_tokens, ids[1:][:steps])
	return .None
}
