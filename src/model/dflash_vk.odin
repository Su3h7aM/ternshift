package model

import "../tracy"
import "core:math"
import "core:slice"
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

// DFLASH_VK_GEMV_M_MAX is the widest projection that takes a fixed-width
// multi-column GEMV (gemv_<format>_m2 .. _m5) instead of the 64-column GEMM:
// the same bound the LFM3 and Qwen4 verify passes use.
@(private)
DFLASH_VK_GEMV_M_MAX :: 5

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
	resources: vk.Command_Resources,
	arena: vk.Descriptor_Arena,
	buffers: [dynamic]^vk.Buffer,
	uploaded: map[rawptr]^vk.Buffer,
	pipes: map[string]vk.Compute_Pipeline,
	gemv, gemm: [tensor.DType]string,
	gemv_m: [tensor.DType][DFLASH_VK_GEMV_M_MAX+1]string,
	gemv_m_var: [tensor.DType]string,
	gather: string,
	caches: []DFlash_Vk_Cache,
	output, zero, stage, masks, mixes, mix_norms, contexts, mixed: ^vk.Buffer,
	hidden, sum, normed, query, key, value, attended, gate, up, logits: ^vk.Buffer,
	joint, chunks, markov, prev, scores, partials, tokens: ^vk.Buffer,
	capacity, groups: int,
	vram_bytes, weight_bytes, kv_bytes: u64,
}

dflash_vk_destroy :: proc(engine: ^DFlash_Vk_Engine) {
	if engine.ctx == nil {
		engine^ = {}
		return
	}
	if engine.resources.in_flight {
		_ = ink_vk_wait_labeled(engine.ctx, &engine.resources, "dflash")
	}
	vk.cmd_abandon_reuse(&engine.command)
	vk.destroy_command_resources(engine.ctx, &engine.resources)
	vk.descriptor_arena_destroy(engine.ctx, &engine.arena)
	ink_vk_destroy_pipes_and_buffers(engine.ctx, &engine.pipes, &engine.buffers, &engine.uploaded)
	delete(engine.caches)
	engine^ = {}
}

@(private)
dfv_buffer :: proc(engine: ^DFlash_Vk_Engine, size: int, kind: vk.Buffer_Kind = .Device_Local) -> (^vk.Buffer, vk.Vk_Error) {
	return ink_vk_alloc_buffer(engine.ctx, &engine.buffers, &engine.vram_bytes, 0, size, kind)
}

@(private)
dfv_pipeline :: proc(engine: ^DFlash_Vk_Engine, name: string, bindings, words: int) -> (key: string, err: vk.Vk_Error) {
	return ink_vk_ensure_pipeline(engine.ctx, &engine.pipes, name, bindings, words)
}

// dfv_kernels registers the projection pipelines of a matrix format: gemv for
// one row, the fixed-width multi-column gemv for 2 ..= DFLASH_VK_GEMV_M_MAX
// rows where the format has one (F32 keeps its own gemv plan and uses the
// GEMM), and the GEMM for wider batches.
@(private)
dfv_kernels :: proc(engine: ^DFlash_Vk_Engine, dtype: tensor.DType) -> vk.Vk_Error {
	if engine.gemm[dtype] != "" {
		return .None
	}
	name: [96]u8
	engine.gemv[dtype] = dfv_pipeline(engine, lfm3_vk_shader_name(name[:], "gemv", dtype), 3, 6) or_return
	engine.gemm[dtype] = dfv_pipeline(engine, lfm3_vk_shader_name(name[:], "gemm", dtype), 3, 5) or_return
	if dtype == .F32 {
		return .None
	}
	if shader := VK_GEMV_M_SHADERS[dtype].variable; shader != "" {
		key, err := dfv_pipeline(engine, shader, 3, 6)
		if err == .None {
			engine.gemv_m_var[dtype] = key
		} else if err != .Shader_Not_Found {
			return err
		}
	}
	for shader, index in VK_GEMV_M_SHADERS[dtype].fixed {
		if shader != "" {
			engine.gemv_m[dtype][index+2] = dfv_pipeline(engine, shader, 3, 6) or_return
		}
	}
	return .None
}

// dfv_upload stores a matrix in the layout the gemv, gemm and gather kernels
// read (Q8_0 repacked to 36-byte blocks, other formats as stored) and a vector
// as f32. It registers the projection pipelines of a matrix format.
@(private)
dfv_upload :: proc(engine: ^DFlash_Vk_Engine, view: Tensor_View, dense: bool) -> vk.Vk_Error {
	if len(view.data) == 0 {
		return dense ? .Device_Unsupported : .None
	}
	if dense {
		if view.cols%32 != 0 {
			return .Device_Unsupported
		}
		dfv_kernels(engine, view.dtype) or_return
	}
	return ink_vk_upload_view(engine.ctx, &engine.buffers, &engine.vram_bytes, 0, &engine.uploaded, view, dense, false)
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
		dfv_kernels(engine, weights.output.dtype) or_return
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
dfv_state :: proc(engine: ^DFlash_Vk_Engine, trunk_logits: ^vk.Buffer) -> vk.Vk_Error {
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
	engine.kv_bytes = engine.vram_bytes-engine.weight_bytes
	engine.mixed = dfv_buffer(engine, 4*DFLASH_VK_CHUNK*width) or_return
	logit_bytes := 4*(DFLASH_BLOCK-1)*vocab
	if trunk_logits != nil && trunk_logits.size >= u64(logit_bytes) {
		engine.logits = trunk_logits
	} else {
		engine.logits = dfv_buffer(engine, logit_bytes) or_return
	}
	engine.scores = engine.mixed
	if engine.scores.size < u64(4*vocab) {
		engine.scores = dfv_buffer(engine, 4*vocab) or_return
	}
	engine.groups = (vocab+1023)/1024
	Buffer :: struct {dst: ^^vk.Buffer, count: int}
	for buffer in ([?]Buffer{
		{&engine.zero, max(width, query, vocab)}, {&engine.contexts, DFLASH_VK_CONTEXTS*width},
		{&engine.hidden, DFLASH_BLOCK*width}, {&engine.sum, DFLASH_BLOCK*width}, {&engine.normed, DFLASH_BLOCK*width},
		{&engine.query, DFLASH_BLOCK*query}, {&engine.key, DFLASH_VK_CHUNK*kv}, {&engine.value, DFLASH_VK_CHUNK*kv},
		{&engine.attended, DFLASH_BLOCK*query}, {&engine.gate, DFLASH_BLOCK*weights.hidden}, {&engine.up, DFLASH_BLOCK*weights.hidden},
		{&engine.joint, 2*(rank+width)}, {&engine.chunks, 3*rank},
		{&engine.markov, rank}, {&engine.prev, rank}, {&engine.partials, 2*engine.groups},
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
// The Markov pass runs between trunk submissions and can borrow trunk_logits
// and the inject-only mixed rows. Only buffers owned by the draft are counted.
dflash_vk_init :: proc(engine: ^DFlash_Vk_Engine, ctx: ^vk.Compute_Context, weights: ^DFlash_Weights,
	output: ^vk.Buffer, capacity: int, trunk_logits: ^vk.Buffer = nil) -> (vram_bytes: u64, err: vk.Vk_Error) {
	vk.copy_scope("copy.weights_upload")
	vk.mem_use(.Drafter)
	tracy.zone("load.dflash_vk")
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
	engine.weight_bytes = engine.vram_bytes
	dfv_state(engine, trunk_logits) or_return
	dflash_vk_reset(engine) or_return
	return engine.vram_bytes, .None
}

@(private)
dfv_begin :: proc(engine: ^DFlash_Vk_Engine) -> vk.Vk_Error {
	if engine.resources.in_flight {
		ink_vk_wait_labeled(engine.ctx, &engine.resources, "dflash") or_return
	}
	vk.descriptor_arena_reset(engine.ctx, &engine.arena) or_return
	engine.command = vk.cmd_begin_reuse(engine.ctx, &engine.resources) or_return
	vk.cmd_trace_phase(&engine.command, "draft")
	return .None
}

@(private)
dfv_submit :: proc(engine: ^DFlash_Vk_Engine) -> vk.Vk_Error {
	vk.cmd_barrier_host_read(&engine.command)
	vk.cmd_end_and_submit_reuse(engine.ctx, &engine.command, &engine.resources) or_return
	return ink_vk_wait_labeled(engine.ctx, &engine.resources, "dflash")
}

@(private)
dfv_dispatch :: proc(engine: ^DFlash_Vk_Engine, command: ^vk.Command, name: string, buffers: []^vk.Buffer,
	params: []u32, groups: int, rows := 1, barrier := true) -> vk.Vk_Error {
	return ink_vk_cmd_dispatch(engine.ctx, &engine.arena, command, &engine.pipes[name],
		buffers, params, groups, rows, barrier = barrier)
}

// dfv_project runs dst[token] = view[:rows] . src[token] for `tokens` rows:
// one gemv for a single row, one fixed-width multi-column gemv (which reads
// the weights once for every row) up to DFLASH_VK_GEMV_M_MAX rows where the
// format has one, else one gemm.
@(private)
dfv_project :: proc(engine: ^DFlash_Vk_Engine, command: ^vk.Command, dst: ^vk.Buffer, view: Tensor_View, src: ^vk.Buffer,
	tokens: int, rows := 0, weight: ^vk.Buffer = nil, barrier := true) -> vk.Vk_Error {
	rows := rows > 0 ? rows : view.rows
	buffers := []^vk.Buffer{weight != nil ? weight : dfv_weight(engine, view), src, dst}
	if tokens > 1 && tokens <= 9 && view.dtype != .F32 {
		shader := tokens <= DFLASH_VK_GEMV_M_MAX ? engine.gemv_m[view.dtype][tokens] : ""
		if shader == "" && view.dtype != .Q8_0 {
			shader = engine.gemv_m_var[view.dtype]
		}
		if shader != "" {
			params, groups := lfm3_vk_dense_plan({dtype = view.dtype, rows = rows, cols = view.cols})
			ink_vk_describe(command, view, rows, tokens)
			return dfv_dispatch(engine, command, shader, buffers,
				{u32(rows), u32(view.cols), 0, params.lanes_per_row_log2, u32(tokens), 0}, int(groups), barrier = barrier)
		}
	}
	if tokens > 1 {
		groups, tiles := lfm3_vk_gemm_groups(rows, tokens)
		ink_vk_describe(command, view, rows, tokens)
		return dfv_dispatch(engine, command, engine.gemm[view.dtype], buffers,
			{u32(rows), u32(view.cols), u32(tokens), 0, 0}, int(groups), int(tiles), barrier = barrier)
	}
	params, groups := lfm3_vk_dense_plan({dtype = view.dtype, rows = rows, cols = view.cols})
	ink_vk_describe(command, view, rows, tokens)
	return dfv_dispatch(engine, command, engine.gemv[view.dtype], buffers,
		{u32(rows), u32(view.cols), 0, params.lanes_per_row_log2, params.reserved[0], 0}, int(groups), barrier = barrier)
}

// dfv_norm runs norm_rms over `rows` rows of the width: out = RMSNorm(sub) *
// weight, or with `residual` sub = sub + residual first and kept in sub.
@(private)
dfv_norm :: proc(engine: ^DFlash_Vk_Engine, sub, residual, out: ^vk.Buffer, weight: Tensor_View, rows: int) -> vk.Vk_Error {
	weights := engine.weights
	add := u32(residual != nil)
	return dfv_dispatch(engine, &engine.command, "norm_rms.spv",
		{sub, residual != nil ? residual : engine.zero, dfv_weight(engine, weight), out},
		{u32(weights.width), add, add, transmute(u32)weights.epsilon}, rows)
}

// dfv_store normalizes and rotates `tokens` rows of `heads` query heads in
// engine.query (none with heads 0) and of the KV heads in engine.key, and
// stores the keys and engine.value in layer `index`'s cache at `position`.
@(private)
dfv_store :: proc(engine: ^DFlash_Vk_Engine, command: ^vk.Command, index, position, tokens, heads: int, query_norm, key_norm: Tensor_View) -> vk.Vk_Error {
	weights := engine.weights
	cache := &engine.caches[index]
	query := heads > 0 ? engine.query : engine.zero
	dim := u32(weights.dim)
	f16 := u32(quant.KV_Cache_Type.F16)
	return dfv_dispatch(engine, command, "qk_norm_rope.spv",
		{query, engine.key, engine.value, dfv_weight(engine, query_norm), dfv_weight(engine, key_norm), engine.zero,
		 cache.keys, cache.values},
		{u32(tokens), u32(heads), u32(weights.kv_heads), dim, dim, u32(position), 0, f16, f16, u32(cache.mask),
		 transmute(u32)weights.base, transmute(u32)weights.epsilon},
		tokens*(heads+weights.kv_heads))
}

dflash_vk_reset :: proc(engine: ^DFlash_Vk_Engine) -> vk.Vk_Error {
	dfv_begin(engine) or_return
	defer vk.cmd_abandon_reuse(&engine.command)
	for cache, index in engine.caches {
		vk.cmd_trace_layer(&engine.command, index)
		vk.cmd_fill_buffer(&engine.command, cache.keys) or_return
		vk.cmd_fill_buffer(&engine.command, cache.values) or_return
	}
	vk.cmd_trace_layer(&engine.command, nil)
	vk.cmd_fill_buffer(&engine.command, engine.contexts) or_return
	ink_vk_cmd_barrier(&engine.command)
	return dfv_submit(engine)
}

// dflash_vk_inject_cmd records the tap mix and context K/V projections into an
// open command buffer (used by Inkling2 to fuse inject into the trunk's final
// submission). The caller must submit and wait before the next draft or inject.
@(private)
dflash_vk_inject_cmd :: proc(engine: ^DFlash_Vk_Engine, command: ^vk.Command, taps: ^vk.Buffer, position: int, tokens := 1) -> vk.Vk_Error {
	weights := engine.weights
	width := weights.width
	count := len(weights.target_layers)
	if taps == nil || tokens < 1 || tokens > DFLASH_VK_CHUNK || position < 0 || position+tokens > engine.capacity ||
	   taps.size < u64(4*count*tokens*width) {
		return .Invalid_Buffer_Size
	}
	if command != &engine.command {
		vk.descriptor_arena_reset(engine.ctx, &engine.arena) or_return
	}
	vk.cmd_trace_phase(command, "draft")
	vk.cmd_trace_layer(command, nil)
	dfv_dispatch(engine, command, "dflash_tap_mix.spv", {taps, engine.mixes, engine.mix_norms, engine.mixed},
		{u32(width), u32(tokens), u32(count), 0, transmute(u32)weights.epsilon}, tokens) or_return
	ink_vk_cmd_barrier(command)
	for token in max(0, tokens-DFLASH_VK_CONTEXTS)..<tokens {
		ink_vk_cmd_copy(command, engine.contexts, engine.mixed, width, (position+token)%DFLASH_VK_CONTEXTS*width, token*width)
	}
	ink_vk_cmd_barrier(command)
	for &layer, index in weights.layers {
		vk.cmd_trace_layer(command, index)
		dfv_dispatch(engine, command, "dflash_tap_mix.spv", {taps, engine.mixes, engine.mix_norms, engine.mixed},
			{u32(width), u32(tokens), u32(count), u32(index+1), transmute(u32)weights.epsilon}, tokens) or_return
		dfv_project(engine, command, engine.key, layer.ctx_key, engine.mixed, tokens, barrier = false) or_return
		dfv_project(engine, command, engine.value, layer.ctx_value, engine.mixed, tokens) or_return
		dfv_store(engine, command, index, position, tokens, 0, {}, layer.ctx_key_norm) or_return
	}
	vk.cmd_trace_layer(command, nil)
	vk.cmd_trace_phase(command, "")
	return .None
}

// dflash_vk_inject feeds the draft the trunk's taps for positions position ..<
// position+tokens. `taps` holds len(weights.target_layers) blocks of `tokens`
// rows of width f32 values, in target_layers order (the trunk's capture
// buffer). It stores each position's context keys and values in every layer
// and keeps the mixed contexts of the last DFLASH_VK_CONTEXTS positions.
dflash_vk_inject :: proc(engine: ^DFlash_Vk_Engine, taps: ^vk.Buffer, position: int, tokens := 1) -> vk.Vk_Error {
	dfv_begin(engine) or_return
	defer vk.cmd_abandon_reuse(&engine.command)
	dflash_vk_inject_cmd(engine, &engine.command, taps, position, tokens) or_return
	ink_vk_cmd_barrier(&engine.command)
	return dfv_submit(engine)
}

// dfv_block runs the draft layers over the block [anchor, mask_1 .. mask_7]
// at positions position ..< position+DFLASH_BLOCK and leaves the output-normed
// rows in engine.normed. engine.stage holds the anchor's raw embedding.
@(private)
dfv_block :: proc(engine: ^DFlash_Vk_Engine, position: int) -> vk.Vk_Error {
	weights := engine.weights
	width := weights.width
	command := &engine.command
	hidden, sum := engine.hidden, engine.sum
	dfv_norm(engine, engine.stage, nil, hidden, weights.embedding_norm, 1) or_return
	ink_vk_cmd_barrier(command)
	ink_vk_cmd_copy(command, hidden, engine.masks, (DFLASH_BLOCK-1)*width, width)
	ink_vk_cmd_barrier(command)
	dfv_norm(engine, hidden, nil, engine.normed, weights.layers[0].norm, DFLASH_BLOCK) or_return
	f16 := u32(quant.KV_Cache_Type.F16)
	for &layer, index in weights.layers {
		vk.cmd_trace_layer(command, index)
		dfv_project(engine, command, engine.query, layer.query, engine.normed, DFLASH_BLOCK, barrier = false) or_return
		dfv_project(engine, command, engine.key, layer.key, engine.normed, DFLASH_BLOCK, barrier = false) or_return
		dfv_project(engine, command, engine.value, layer.value, engine.normed, DFLASH_BLOCK) or_return
		dfv_store(engine, command, index, position, DFLASH_BLOCK, weights.heads, layer.query_norm, layer.key_norm) or_return
		cache := &engine.caches[index]
		attn := Lfm3_Vk_Attn_Params{
			n_tokens = DFLASH_BLOCK, n_head = u32(weights.heads), n_head_kv = u32(weights.kv_heads), head_dim = u32(weights.dim),
			start_pos = u32(position), swa_window = layer.swa ? u32(weights.window) : 0, kv_type_k = f16, kv_type_v = f16,
			kv_ring_mask = u32(cache.mask), scale = 1/math.sqrt(f32(weights.dim)),
		}
		zero := engine.zero
		dfv_dispatch(engine, command, "attn_gqa_prefill_block.spv",
			{engine.query, engine.attended, cache.keys, cache.values, zero, zero, zero},
			slice.from_ptr((^u32)(&attn), size_of(attn)/4), weights.heads*((DFLASH_BLOCK+31)/32)) or_return
		dfv_project(engine, command, sum, layer.output, engine.attended, DFLASH_BLOCK) or_return
		dfv_norm(engine, sum, hidden, engine.normed, layer.ffn_norm, DFLASH_BLOCK) or_return
		dfv_project(engine, command, engine.gate, layer.gate, engine.normed, DFLASH_BLOCK, barrier = false) or_return
		dfv_project(engine, command, engine.up, layer.up, engine.normed, DFLASH_BLOCK) or_return
		count := DFLASH_BLOCK*weights.hidden
		dfv_dispatch(engine, command, "swiglu.spv", {engine.gate, engine.up, engine.gate}, {u32(count)}, (count+63)/64) or_return
		dfv_project(engine, command, hidden, layer.down, engine.gate, DFLASH_BLOCK) or_return
		next := index+1 < len(weights.layers) ? weights.layers[index+1].norm : weights.output_norm
		dfv_norm(engine, hidden, sum, engine.normed, next, DFLASH_BLOCK) or_return
	}
	vk.cmd_trace_layer(command, nil)
	return .None
}

// dfv_markov records `steps` Markov head steps. Step s reads block row s, the
// previous token's markov_w1 row in engine.prev (the anchor's for step 1) and
// the recurrent state, and writes its greedy token to engine.tokens[s] and
// that token's markov_w1 row to engine.prev. Only block rows 1 ..= steps go
// through the LM head: the anchor row's logits are never sampled (DFlash
// weights load only without dflash.sample_from_anchor) and a shorter draft
// samples fewer rows. engine.logits row s-1 holds block row s.
@(private)
dfv_markov :: proc(engine: ^DFlash_Vk_Engine, position, steps: int) -> vk.Vk_Error {
	weights := engine.weights
	width, rank, vocab := weights.width, weights.rank, weights.vocab
	command := &engine.command
	// engine.sum is free after the block pass; it packs the sampled rows.
	// Flush dfv_block's final compute norm before the transfer copy reads normed and overwrites sum.
	ink_vk_cmd_barrier(command)
	ink_vk_cmd_copy(command, engine.sum, engine.normed, steps*width, 0, width)
	ink_vk_cmd_barrier(command)
	dfv_project(engine, command, engine.logits, weights.output, engine.sum, steps, vocab, engine.output) or_return
	ink_vk_cmd_barrier(command)
	vk.cmd_fill_buffer(command, engine.joint, 0, u64(4*rank)) or_return
	ink_vk_cmd_copy(command, engine.joint, engine.stage, rank, rank, width)
	ink_vk_cmd_copy(command, engine.joint, engine.contexts, width, 2*rank+width, (position-1)%DFLASH_VK_CONTEXTS*width)
	has_bias := u32(weights.bias.rows > 0)
	for step in 1..=steps {
		ink_vk_cmd_barrier(command)
		ink_vk_cmd_copy(command, engine.joint, engine.normed, width, 2*rank, step*width)
		ink_vk_cmd_barrier(command)
		dfv_project(engine, command, engine.chunks, weights.joint, engine.joint, 1) or_return
		dfv_dispatch(engine, command, "dflash_markov_gate.spv",
			{engine.chunks, dfv_weight(engine, weights.joint_bias), engine.joint, engine.markov}, {u32(rank)}, (rank+63)/64) or_return
		dfv_project(engine, command, engine.scores, weights.w2, engine.markov, 1, vocab) or_return
		dfv_dispatch(engine, command, "dflash_logit_mix.spv", {engine.logits, dfv_weight(engine, weights.bias), engine.scores},
			{u32(vocab), u32(step-1), has_bias, transmute(u32)weights.cap}, (vocab+63)/64) or_return
		dfv_dispatch(engine, command, "argmax_partial.spv", {engine.scores, engine.partials},
			{u32(vocab), u32(engine.groups), 0, 0}, engine.groups) or_return
		dfv_dispatch(engine, command, engine.gather, {dfv_weight(engine, weights.w1), engine.partials, engine.prev, engine.tokens},
			{u32(rank), u32(engine.groups), u32(step)}, rank/lfm3_vk_embed_values_per_block(weights.w1.dtype)) or_return
		ink_vk_cmd_barrier(command)
		ink_vk_cmd_copy(command, engine.joint, engine.prev, rank, rank)
	}
	return .None
}

// dflash_vk_draft drafts len(out_tokens) (1 ..< DFLASH_BLOCK) tokens after
// `anchor`, the token at trunk position `position`: one block pass over the
// draft layers, then that many LM head rows and Markov steps, in one
// submission. The block pass always runs all DFLASH_BLOCK rows, so a shorter
// draft is the prefix of a longer one (see dflash_draft). The trunk positions
// before `position` must be injected. It reads back only the drafted token ids.
dflash_vk_draft :: proc(engine: ^DFlash_Vk_Engine, anchor: i32, position: int, out_tokens: []i32) -> vk.Vk_Error {
	tracy.zone("dflash.draft")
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
	defer vk.cmd_abandon_reuse(&engine.command)
	dfv_block(engine, position) or_return
	dfv_markov(engine, position, steps) or_return
	dfv_submit(engine) or_return
	ids := slice.from_ptr((^i32)(engine.tokens.mapped), DFLASH_BLOCK)
	copy(out_tokens, ids[1:][:steps])
	return .None
}
