package model

import "core:math"
import "core:slice"
import "vendor:vulkan"
import "../cpu"
import "../quant"
import "../tensor"
import tracy "../tracy"
import "../vk"

// DFLASH2_VK_INJECT_CHUNK bounds the number of trunk positions projected per
// submission inside `dflash2_vk_inject`, keeping GPU submissions short.
DFLASH2_VK_INJECT_CHUNK :: 64

// DFLASH2_TOP16_GROUPS bounds the number of workgroups per row launched by
// `dflash2_top16_lse_partial.spv`.
DFLASH2_TOP16_GROUPS :: 32

DFLASH2_VK_ATTN_MAX_SPLITS :: 32
DFLASH2_VK_ATTN_SPLIT_MIN_KEYS :: 512
DFLASH2_VK_ATTN_SPLIT_TARGET_WGS :: 384
DFLASH2_VK_ATTN_SPLIT_KEYS_PER_WG :: 256

// DFlash2_Vk_Cache holds the F16 key and value cache of one DFlash2 draft
// layer with `max_seq + block_size` contiguous rows (no sliding-window ring).
DFlash2_Vk_Cache :: struct {
	keys, values: ^vk.Buffer,
	rows:         int,
}

// DFlash2_Vk_Conv_Base stores the dequantized F32 dynamic-conv base weights
// (`[2][2][emb]`) for both sublayers of one DFlash2 draft block.
DFlash2_Vk_Conv_Base :: struct {
	attn: ^vk.Buffer,
	ffn:  ^vk.Buffer,
}

// DFlash2_Vk_Engine executes the LFM3-DFlash2 block-16 draft model on a
// borrowed Vulkan `Compute_Context`.
//
// Matrix weights stay in their exact on-disk quantization format (Q8_0 is
// repacked into the 36-byte GPU block layout, matching `dflash_vk.odin`).
// The target LM head is borrowed from the caller without duplication or
// requantization; `token_embd`, `selector_predecessor`, and
// `selector_successor` stay on CPU and are read directly from `weights`.
DFlash2_Vk_Engine :: struct {
	ctx:                  ^vk.Compute_Context,
	weights:              ^DFlash2_Weights,
	target_output_buf:    vk.Buffer,
	target_output_offset: u64,
	target_output_size:   u64,
	target_output_dtype:  tensor.DType,

	command:     vk.Command,
	resources:   [2]vk.Command_Resources,
	active_slot: int,
	arena:       vk.Descriptor_Arena,

	buffers:       [dynamic]^vk.Buffer,
	uploaded:      map[rawptr]^vk.Buffer,
	pipes:            map[string]vk.Compute_Pipeline,
	dyn_conv_pipe:     vk.Compute_Pipeline,
	top16_lse_pipe:    vk.Compute_Pipeline,
	attn_block_shader: string,
	attn_block_dim128: bool,
	gemv, gemm:        [tensor.DType]string,
	gemm64:           [tensor.DType]string,
	gemm8, gemm16:    [tensor.DType]string,
	gemm8_gate_up:    [tensor.DType]string,
	gemm16_gate_up:   [tensor.DType]string,
	// K-split projections recorded since the last dflash2_vk_matmul_barrier.
	gemm_merges:      [8]DFlash2_Vk_Gemm_Merge,
	gemm_merge_count: int,
	gemv_m:           [tensor.DType][DFLASH_VK_GEMV_M_MAX + 1]string,
	gemv_m_lds:       [tensor.DType][DFLASH_VK_GEMV_M_MAX + 1]string,

	caches:     []DFlash2_Vk_Cache,
	conv_bases: []DFlash2_Vk_Conv_Base,

	// Scratch and staging buffers (owned in `buffers`).
	zero:            ^vk.Buffer,
	taps_chunk:      ^vk.Buffer,
	mixed:           ^vk.Buffer,
	mixed_norm:      ^vk.Buffer,
	stage:           ^vk.Buffer,
	hidden:          ^vk.Buffer,
	x:               ^vk.Buffer,
	x_conv:          ^vk.Buffer,
	normed:          ^vk.Buffer,
	kc:              ^vk.Buffer,
	query:           ^vk.Buffer,
	key:             ^vk.Buffer,
	value:           ^vk.Buffer,
	attended:        ^vk.Buffer,
	attn_partials:   ^vk.Buffer,
	gate:            ^vk.Buffer,
	up:              ^vk.Buffer,
	hp:              ^vk.Buffer,
	logits:          ^vk.Buffer,
	hp_readback:     ^vk.Buffer,
	top16_readback:  ^vk.Buffer,

	max_seq:           int,
	conv_dim:          int,
	vram_bytes:        u64,
	weight_bytes:      u64,
	kv_bytes:          u64,
	mask_prepopulated: bool,
}

// dflash2_vk_init uploads all DFlash2 draft weights (preserving native matrix
// quantization, dequantizing norms and conv bases to F32), allocates the draft
// F16 KV cache (`max_seq + block_size` rows per layer) and activation scratch,
// and loads all required Vulkan compute pipelines on the borrowed `ctx`.
//
// `target_output_offset` and `target_output_size` allow borrowing a slice of
// an arena buffer (such as `LFM3_Vk_Executor.weight_buffer`) without copying
// the LM head. Leaving them at 0 borrows the whole `target_output_buf`.
dflash2_vk_init :: proc(
	ctx: ^vk.Compute_Context,
	weights: ^DFlash2_Weights,
	target_output_buf: vk.Buffer,
	target_output_dtype: tensor.DType,
	max_seq: int,
	target_output_offset: u64 = 0,
	target_output_size: u64 = 0,
) -> (
	eng: DFlash2_Vk_Engine,
	ok: bool,
) {
	tracy.zone("load.dflash2_vk")
	if ctx == nil || ctx.device == nil || weights == nil || target_output_buf.handle == 0 || max_seq < 1 {
		return {}, false
	}
	cfg := &weights.cfg
	emb := cfg.embedding_length
	block_size := cfg.block_size
	pred_tokens := block_size - 1
	head_dim := cfg.key_length
	if len(weights.layers) == 0 ||
	   len(cfg.target_layer_ids) == 0 ||
	   block_size < 2 ||
	   block_size > DFLASH2_MAX_BLOCK ||
	   pred_tokens < 1 ||
	   emb <= 0 ||
	   emb % 4 != 0 ||
	   head_dim <= 0 ||
	   head_dim != cfg.value_length ||
	   head_dim % 4 != 0 ||
	   head_dim > LFM3_VK_ATTN_PREFILL_MAX_HEAD_DIM ||
	   cfg.conv_group_size <= 0 ||
	   emb % cfg.conv_group_size != 0 ||
	   cfg.selector_rank <= 0 ||
	   cfg.vocab_size <= 0 {
		return {}, false
	}

	align := max(ctx.caps.min_storage_buffer_offset_alignment, 16)
	out_size := target_output_size
	if out_size == 0 {
		if target_output_offset >= target_output_buf.size {
			return {}, false
		}
		out_size = target_output_buf.size - target_output_offset
	}
	if target_output_offset % align != 0 || target_output_offset > target_output_buf.size || out_size > target_output_buf.size - target_output_offset {
		return {}, false
	}
	expected_out_bytes := u64(cfg.vocab_size) * u64(tensor.dtype_byte_size(target_output_dtype, emb))
	if expected_out_bytes == 0 || out_size < expected_out_bytes {
		return {}, false
	}
	if !dflash2_vk_dense_aligned(target_output_dtype, emb) {
		return {}, false
	}

	conv_groups := emb / cfg.conv_group_size
	// `dflash2_dyn_conv.spv` implements 2-tap dynamic conv with layout [tokens][side=2][tap=2][groups].
	if cfg.conv_kernel_size != 2 {
		return {}, false
	}

	eng = DFlash2_Vk_Engine {
		ctx                  = ctx,
		weights              = weights,
		target_output_buf    = target_output_buf,
		target_output_offset = target_output_offset,
		target_output_size   = out_size,
		target_output_dtype  = target_output_dtype,
		max_seq              = max_seq,
		conv_dim             = 4 * conv_groups,
	}
	defer if !ok {
		dflash2_vk_destroy(&eng)
	}

	eng.pipes = make(map[string]vk.Compute_Pipeline)
	eng.uploaded = make(map[rawptr]^vk.Buffer)

	sets := u32(max(512, 64 + 24 * len(weights.layers)))
	arena, arena_err := vk.descriptor_arena_create(ctx, sets, sets * 8)
	if arena_err != .None {
		return {}, false
	}
	eng.arena = arena

	dyn_conv_pipe, dyn_conv_err := vk.create_dflash2_dyn_conv_pipeline(ctx)
	if dyn_conv_err != .None {
		return {}, false
	}
	eng.dyn_conv_pipe = dyn_conv_pipe

	top16_pipe, top16_err := vk.create_dflash2_top16_lse_pipeline(ctx)
	if top16_err != .None {
		return {}, false
	}
	eng.top16_lse_pipe = top16_pipe

	Spec :: struct {
		name:     string,
		bindings: int,
		words:    int,
	}
	for spec in ([?]Spec{
		{"norm_rms.spv", 4, 4},
		{"qk_norm_rope.spv", 8, 12},
		{"swiglu.spv", 3, 1},
		{"gemm_merge.spv", 3, 5},
	}) {
		if _, err := dflash2_vk_pipeline(&eng, spec.name, spec.bindings, spec.words); err != .None {
			return {}, false
		}
	}

	eng.attn_block_shader = "attn_gqa_prefill_block.spv"
	if cfg.key_length == 128 && ctx.caps.max_compute_shared_memory_size >= 49152 {
		if _, err := dflash2_vk_pipeline(&eng, "attn_gqa_prefill_block_dim128.spv", 7, 18); err == .None {
			eng.attn_block_shader = "attn_gqa_prefill_block_dim128.spv"
			eng.attn_block_dim128 = true
		}
	}
	if !eng.attn_block_dim128 {
		if _, err := dflash2_vk_pipeline(&eng, "attn_gqa_prefill_block.spv", 7, 18); err != .None {
			return {}, false
		}
	}
	if cfg.key_length == 128 {
		if _, err := dflash2_vk_pipeline(&eng, "attn_gqa_merge.spv", 6, 18); err != .None {
			return {}, false
		}
	}

	if err := dflash2_vk_upload_weights(&eng); err != .None {
		return {}, false
	}
	eng.weight_bytes = eng.vram_bytes

	if err := dflash2_vk_alloc_state(&eng); err != .None {
		return {}, false
	}

	if int(cfg.mask_token_id) >= 0 && int(cfg.mask_token_id) < cfg.vocab_size && len(weights.token_embd.data) > 0 {
		stage := slice.from_ptr((^f32)(eng.stage.mapped), block_size * emb)
		emb_view := weights.token_embd
		cpu.embed_row(emb_view.data, emb_view.dtype, int(cfg.mask_token_id), emb, stage[emb:][:emb])
		for row in 2 ..< block_size {
			copy(stage[row * emb:][:emb], stage[emb:][:emb])
		}
		eng.mask_prepopulated = true
	}

	if !dflash2_vk_reset(&eng) {
		return {}, false
	}
	return eng, true
}

// dflash2_vk_destroy releases every Vulkan object and host slice owned by
// `eng`. Borrowed `ctx`, `weights`, and `target_output_buf` are untouched.
// A nil pointer, zero value, or repeated call is a no-op.
dflash2_vk_destroy :: proc(eng: ^DFlash2_Vk_Engine) {
	if eng == nil {
		return
	}
	if eng.ctx != nil && eng.ctx.device != nil {
		_ = dflash2_vk_wait_all(eng)
		vk.cmd_abandon_reuse(&eng.command)
		for &res in eng.resources {
			vk.destroy_command_resources(eng.ctx, &res)
		}
		vk.descriptor_arena_destroy(eng.ctx, &eng.arena)
		vk.destroy_compute_pipeline(eng.ctx, &eng.dyn_conv_pipe)
		vk.destroy_compute_pipeline(eng.ctx, &eng.top16_lse_pipe)
		ink_vk_destroy_pipes_and_buffers(eng.ctx, &eng.pipes, &eng.buffers, &eng.uploaded)
	}
	delete(eng.caches)
	delete(eng.conv_bases)
	eng^ = {}
}

// dflash2_vk_reset zeroes all draft layer KV cache buffers on the GPU.
// Uses a scoped transfer barrier and submits asynchronously on the shared queue
// (FIFO order guarantees visibility to subsequent inject/draft dispatches).
dflash2_vk_reset :: proc(eng: ^DFlash2_Vk_Engine) -> bool {
	if eng == nil || eng.ctx == nil || eng.ctx.device == nil {
		return false
	}
	if dflash2_vk_begin(eng) != .None {
		return false
	}
	defer vk.cmd_abandon_reuse(&eng.command)
	for cache, layer_idx in eng.caches {
		vk.cmd_trace_layer(&eng.command, layer_idx)
		if vk.cmd_fill_buffer(&eng.command, cache.keys) != .None {
			return false
		}
		if vk.cmd_fill_buffer(&eng.command, cache.values) != .None {
			return false
		}
	}
	vk.cmd_trace_layer(&eng.command, nil)
	dflash2_vk_barrier_transfer_to_compute(&eng.command, {.SHADER_READ, .SHADER_WRITE})
	return dflash2_vk_submit(eng, host_read = false, wait = false) == .None
}

// dflash2_vk_record_inject records one inject chunk (`tokens <= DFLASH2_VK_INJECT_CHUNK`)
// into `cmd` without submitting or waiting, allowing callers such as
// `lfm3_vk_tree_commit` to fuse commit and inject into a single submission.
//
// `taps_buf` is a `.Device_Local` f32 buffer laid out token-major as
// `[tokens][num_taps * emb]`, starting at token `src_offset`.
// When `reset_arena` is true, waits for any in-flight `eng.resources` work
// before resetting `eng.arena`.
dflash2_vk_record_inject :: proc(
	eng: ^DFlash2_Vk_Engine,
	cmd: ^vk.Command,
	taps_buf: vk.Buffer,
	pos: int,
	tokens: int,
	src_offset: int = 0,
	reset_arena := true,
) -> bool {
	if eng == nil || cmd == nil || eng.ctx == nil || eng.weights == nil || taps_buf.handle == 0 {
		return false
	}
	cfg := &eng.weights.cfg
	emb := cfg.embedding_length
	n_taps := len(cfg.target_layer_ids)
	taps_stride_floats := n_taps * emb
	if tokens < 1 || tokens > DFLASH2_VK_INJECT_CHUNK || src_offset < 0 || pos < 0 || pos + tokens > eng.max_seq {
		return false
	}
	needed_bytes := u64(src_offset + tokens) * u64(taps_stride_floats) * size_of(f32)
	if taps_buf.size < needed_bytes {
		return false
	}

	if reset_arena {
		if dflash2_vk_wait_all(eng) != .None {
			return false
		}
		if vk.descriptor_arena_reset(eng.ctx, &eng.arena) != .None {
			return false
		}
	}

	align := max(eng.ctx.caps.min_storage_buffer_offset_alignment, 16)
	taps_local := taps_buf
	chunk_floats := tokens * taps_stride_floats
	src_byte_offset := u64(src_offset) * u64(taps_stride_floats) * size_of(f32)
	chunk_bytes := u64(chunk_floats) * size_of(f32)

	taps_range: vk.Buffer_Range
	if src_byte_offset % align == 0 {
		taps_range = vk.Buffer_Range {
			buffer = &taps_local,
			offset = src_byte_offset,
			size   = chunk_bytes,
		}
	} else {
		if eng.taps_chunk == nil {
			return false
		}
		ink_vk_cmd_copy(cmd, eng.taps_chunk, &taps_local, chunk_floats, 0, src_offset * taps_stride_floats)
		dflash2_vk_barrier_transfer_to_compute(cmd, {.SHADER_READ})
		taps_range = vk.Buffer_Range {
			buffer = eng.taps_chunk,
			offset = 0,
			size   = chunk_bytes,
		}
	}

	vk.cmd_trace_layer(cmd, nil)
	// 1. ctx = fc(taps) -> [tokens, emb]
	if dflash2_vk_project_range_cmd(eng, cmd, eng.mixed, eng.weights.fc, taps_range, tokens) != .None {
		return false
	}
	// 2. ctx = rms_norm(ctx, enc.output_norm) -> [tokens, emb]
	if dflash2_vk_norm_cmd(eng, cmd, eng.mixed, eng.mixed_norm, eng.weights.hidden_norm, tokens) != .None {
		return false
	}
	// 3. Per-layer K/V projections + k_norm + RoPE stored at [pos ..< pos+tokens].
	for &layer, layer_idx in eng.weights.layers {
		vk.cmd_trace_layer(cmd, layer_idx)
		if dflash2_vk_project_cmd(eng, cmd, eng.key, layer.attn_k, eng.mixed_norm, tokens, barrier = false) != .None {
			return false
		}
		if dflash2_vk_project_cmd(eng, cmd, eng.value, layer.attn_v, eng.mixed_norm, tokens, barrier = true) != .None {
			return false
		}
		if dflash2_vk_store_kv_cmd(eng, cmd, layer_idx, pos, tokens, 0, {}, layer.attn_k_norm, barrier = layer_idx + 1 < len(eng.weights.layers)) != .None {
			return false
		}
	}
	vk.cmd_trace_layer(cmd, nil)
	return true
}

// dflash2_vk_inject projects target hidden-state taps for `tokens` consecutive
// positions starting at `pos` into every draft layer's KV cache.
//
// `taps_buf` is a `.Device_Local` f32 buffer laid out token-major as
// `[tokens][num_taps * emb]`, with the target layer taps concatenated per
// token. Inputs wider than `DFLASH2_VK_INJECT_CHUNK` are processed in chunks.
// Passing `wait = false` leaves the final chunk in flight on the shared queue.
dflash2_vk_inject :: proc(eng: ^DFlash2_Vk_Engine, taps_buf: vk.Buffer, pos: int, tokens: int, wait := true) -> bool {
	if eng == nil || eng.ctx == nil || eng.weights == nil || taps_buf.handle == 0 {
		return false
	}
	cfg := &eng.weights.cfg
	n_taps := len(cfg.target_layer_ids)
	taps_stride_floats := n_taps * cfg.embedding_length
	if tokens < 1 || pos < 0 || pos + tokens > eng.max_seq {
		return false
	}
	needed_bytes := u64(tokens) * u64(taps_stride_floats) * size_of(f32)
	if taps_buf.size < needed_bytes {
		return false
	}

	for offset := 0; offset < tokens; offset += DFLASH2_VK_INJECT_CHUNK {
		chunk := min(DFLASH2_VK_INJECT_CHUNK, tokens - offset)
		has_more := offset + chunk < tokens
		if dflash2_vk_begin(eng) != .None {
			return false
		}
		defer vk.cmd_abandon_reuse(&eng.command)

		if !dflash2_vk_record_inject(eng, &eng.command, taps_buf, pos + offset, chunk, offset, reset_arena = false) {
			return false
		}
		if dflash2_vk_submit(eng, host_read = false, wait = has_more || wait) != .None {
			return false
		}
	}
	return true
}

// dflash2_vk_draft_slice_layers bounds layers per draft submission to
// `vk.MAX_LAYERS_PER_SUBMIT` so GPU submissions stay short.
@(private)
dflash2_vk_draft_slice_layers :: proc(total_layers: int) -> int {
	if total_layers <= 0 {
		return 1
	}
	return vk.cmd_slice_layers(total_layers, vk.MAX_LAYERS_PER_SUBMIT, total_layers)
}

// dflash2_vk_draft_rows is the number of block rows a draft of `pred_rows`
// predictions runs: the smallest small-M GEMM width that holds them and the
// anchor. A tree of n nodes never reads past prediction n. On LFM3-1.7B, 8 rows
// accept as many tokens as the 16 the model was trained with (4.30 against 4.03
// per round greedy, 3.91 against 3.70 at temperature 0.9 over three seeds) and
// draft in 5.8 ms instead of 7.3 on an RX 580.
@(private)
dflash2_vk_draft_rows :: proc(block_size, pred_rows: int) -> int {
	return pred_rows + 1 <= 8 ? min(block_size, 8) : block_size
}

// dflash2_vk_draft runs one DFlash2 block pass over `[anchor_token, mask, ...]`
// at positions `pos ..< pos + rows` (see dflash2_vk_draft_rows), reads back the
// selector hidden projections and top logits of up to `max_nodes` predictions,
// and builds the top-scoring draft tree.
dflash2_vk_draft :: proc(
	eng: ^DFlash2_Vk_Engine,
	anchor_token: i32,
	pos: int,
	max_nodes: int,
	out_tree: ^DFlash2_Tree,
) -> bool {
	tracy.zone("dflash2.draft")
	if eng == nil || eng.ctx == nil || eng.weights == nil || out_tree == nil {
		return false
	}
	cfg := &eng.weights.cfg
	emb := cfg.embedding_length
	ff := cfg.feed_forward_length
	pred_tokens := cfg.block_size - 1
	if anchor_token < 0 || int(anchor_token) >= cfg.vocab_size {
		return false
	}
	if int(cfg.mask_token_id) < 0 || int(cfg.mask_token_id) >= cfg.vocab_size {
		return false
	}
	if pos < 0 || pos > eng.max_seq {
		return false
	}
	pred_rows := min(pred_tokens, max_nodes)
	block_size := dflash2_vk_draft_rows(cfg.block_size, pred_rows)
	if pred_rows <= 0 {
		empty: DFlash2_Lattice
		dflash2_build_tree(&empty, anchor_token, nil, 0, out_tree)
		return true
	}

	// 1. Embed anchor_token into row 0 (mask rows 1..<block_size are pre-populated at init).
	stage := slice.from_ptr((^f32)(eng.stage.mapped), block_size * emb)
	emb_view := eng.weights.token_embd
	cpu.embed_row(emb_view.data, emb_view.dtype, int(anchor_token), emb, stage[:emb])
	if !eng.mask_prepopulated {
		for row in 1 ..< block_size {
			cpu.embed_row(emb_view.data, emb_view.dtype, int(cfg.mask_token_id), emb, stage[row * emb:][:emb])
		}
	}

	if dflash2_vk_begin(eng) != .None {
		return false
	}
	defer {
		vk.cmd_abandon_reuse(&eng.command)
		_ = dflash2_vk_wait_all(eng)
	}

	ink_vk_cmd_copy(&eng.command, eng.hidden, eng.stage, block_size * emb)
	dflash2_vk_barrier_transfer_to_compute(&eng.command, {.SHADER_READ})

	// 2. Run all DFlash2 draft layers over the full block (bidirectional attention inside the block).
	// Slice layers by `vk.MAX_LAYERS_PER_SUBMIT` with double-buffered async submits so
	// submissions stay short without stalling the host between slices.
	slice_layers := dflash2_vk_draft_slice_layers(len(eng.weights.layers))
	f16 := u32(quant.KV_Cache_Type.F16)
	attn_groups := cfg.head_count * ((block_size + 31) / 32)
	if eng.attn_block_dim128 {
		ganged, rows := vk.attn_dim128_tile(u32(cfg.head_count), u32(cfg.head_count_kv), u32(block_size))
		attn_groups = cfg.head_count / int(ganged) * ((block_size + int(rows) - 1) / int(rows))
	}
	visible := pos + block_size
	attn_splits := 1
	if eng.attn_partials != nil && visible >= DFLASH2_VK_ATTN_SPLIT_MIN_KEYS {
		max_splits := min(
			DFLASH2_VK_ATTN_MAX_SPLITS,
			max(1, DFLASH2_VK_ATTN_SPLIT_TARGET_WGS / max(attn_groups, 1)),
			int(eng.ctx.caps.max_compute_workgroup_count[1]),
		)
		attn_splits = clamp((visible + DFLASH2_VK_ATTN_SPLIT_KEYS_PER_WG - 1) / DFLASH2_VK_ATTN_SPLIT_KEYS_PER_WG, 1, max_splits)
	}
	swiglu_count := block_size * ff
	for &layer, layer_idx in eng.weights.layers {
		if layer_idx > 0 && layer_idx % slice_layers == 0 {
			if dflash2_vk_advance_slice(eng) != .None {
				return false
			}
		}
		vk.cmd_record_layer(&eng.command, slice_layers, "dflash2_draft")
		vk.cmd_trace_layer(&eng.command, layer_idx)
		conv_base := eng.conv_bases[layer_idx]
		cache := &eng.caches[layer_idx]

		// Attention sublayer with grouped dynamic conv (side 0 pre, side 1 post + residual into hidden).
		if dflash2_vk_norm(eng, eng.hidden, eng.x, layer.attn_norm, block_size) != .None {
			return false
		}
		if dflash2_vk_project(eng, eng.kc, layer.attn_conv_proj, eng.x, block_size) != .None {
			return false
		}
		if dflash2_vk_dyn_conv(eng, eng.x, eng.kc, conv_base.attn, eng.x_conv, block_size, 0, 0) != .None {
			return false
		}
		if dflash2_vk_project(eng, eng.query, layer.attn_q, eng.x_conv, block_size, barrier = false) != .None {
			return false
		}
		if dflash2_vk_project(eng, eng.key, layer.attn_k, eng.x_conv, block_size, barrier = false) != .None {
			return false
		}
		if dflash2_vk_project(eng, eng.value, layer.attn_v, eng.x_conv, block_size, barrier = true) != .None {
			return false
		}
		if dflash2_vk_store_kv(eng, layer_idx, pos, block_size, cfg.head_count, layer.attn_q_norm, layer.attn_k_norm) != .None {
			return false
		}

		attn_params := Lfm3_Vk_Attn_Params {
			n_tokens     = u32(block_size),
			n_head       = u32(cfg.head_count),
			n_head_kv    = u32(cfg.head_count_kv),
			head_dim     = u32(cfg.key_length),
			start_pos    = u32(pos),
			swa_window   = 0,
			kv_type_k    = f16,
			kv_type_v    = f16,
			kv_ring_mask = 0,
			scale        = 1 / math.sqrt(f32(cfg.key_length)),
		}
		if attn_splits > 1 {
			attn_params.splits = u32(attn_splits)
			if ink_vk_cmd_dispatch(
				eng.ctx,
				&eng.arena,
				&eng.command,
				&eng.pipes[eng.attn_block_shader],
				{eng.query, eng.attn_partials, cache.keys, cache.values, eng.zero, eng.zero, eng.zero},
				slice.from_ptr((^u32)(&attn_params), size_of(attn_params) / 4),
				attn_groups,
				rows = attn_splits,
			) != .None {
				return false
			}
			if ink_vk_cmd_dispatch(
				eng.ctx,
				&eng.arena,
				&eng.command,
				&eng.pipes["attn_gqa_merge.spv"],
				{eng.zero, eng.attended, eng.zero, eng.zero, eng.zero, eng.attn_partials},
				slice.from_ptr((^u32)(&attn_params), size_of(attn_params) / 4),
				cfg.head_count,
				rows = 8,
				depth = block_size,
			) != .None {
				return false
			}
		} else {
			if ink_vk_cmd_dispatch(
				eng.ctx,
				&eng.arena,
				&eng.command,
				&eng.pipes[eng.attn_block_shader],
				{eng.query, eng.attended, cache.keys, cache.values, eng.zero, eng.zero, eng.zero},
				slice.from_ptr((^u32)(&attn_params), size_of(attn_params) / 4),
				attn_groups,
			) != .None {
				return false
			}
		}

		if dflash2_vk_project(eng, eng.x, layer.attn_output, eng.attended, block_size) != .None {
			return false
		}
		if dflash2_vk_dyn_conv(eng, eng.x, eng.kc, conv_base.attn, eng.hidden, block_size, 1, 1) != .None {
			return false
		}

		// FFN sublayer with grouped dynamic conv (side 0 pre, side 1 post + residual into hidden).
		if dflash2_vk_norm(eng, eng.hidden, eng.x, layer.ffn_norm, block_size) != .None {
			return false
		}
		if dflash2_vk_project(eng, eng.kc, layer.ffn_conv_proj, eng.x, block_size) != .None {
			return false
		}
		if dflash2_vk_dyn_conv(eng, eng.x, eng.kc, conv_base.ffn, eng.x_conv, block_size, 0, 0) != .None {
			return false
		}
		fused_gu, gu_err := dflash2_vk_gate_up(eng, eng.gate, layer.ffn_gate, layer.ffn_up, eng.x_conv, block_size)
		if gu_err != .None {
			return false
		}
		if !fused_gu {
			if dflash2_vk_project(eng, eng.gate, layer.ffn_gate, eng.x_conv, block_size, barrier = false) != .None {
				return false
			}
			if dflash2_vk_project(eng, eng.up, layer.ffn_up, eng.x_conv, block_size, barrier = true) != .None {
				return false
			}
			if ink_vk_cmd_dispatch(
				eng.ctx,
				&eng.arena,
				&eng.command,
				&eng.pipes["swiglu.spv"],
				{eng.gate, eng.up, eng.gate},
				{u32(swiglu_count)},
				(swiglu_count + 63) / 64,
			) != .None {
				return false
			}
		}
		if dflash2_vk_project(eng, eng.x, layer.ffn_down, eng.gate, block_size) != .None {
			return false
		}
		if dflash2_vk_dyn_conv(eng, eng.x, eng.kc, conv_base.ffn, eng.hidden, block_size, 1, 1) != .None {
			return false
		}
	}

	vk.cmd_trace_layer(&eng.command, nil)

	// 3. Final RMSNorm on predicted rows 1 ..= pred_rows (skip copy when emb*4 is aligned).
	hidden_pred_offset := u64(emb) * size_of(f32)
	pred_emb_bytes := u64(pred_rows * emb) * size_of(f32)
	align := max(eng.ctx.caps.min_storage_buffer_offset_alignment, 16)
	if hidden_pred_offset % align == 0 {
		norm_ranges := [4]vk.Buffer_Range{
			{buffer = eng.hidden, offset = hidden_pred_offset, size = pred_emb_bytes},
			{buffer = eng.zero, offset = 0, size = eng.zero.size},
			{buffer = dflash2_vk_weight(eng, eng.weights.norm), offset = 0, size = dflash2_vk_weight(eng, eng.weights.norm).size},
			{buffer = eng.normed, offset = 0, size = pred_emb_bytes},
		}
		norm_params := [4]u32{u32(emb), 0, 0, transmute(u32)cfg.rms_epsilon}
		if dflash2_vk_dispatch_ranges(eng, &eng.pipes["norm_rms.spv"], norm_ranges[:], norm_params[:], pred_rows) != .None {
			return false
		}
	} else {
		ink_vk_cmd_barrier(&eng.command)
		ink_vk_cmd_copy(&eng.command, eng.x, eng.hidden, pred_rows * emb, 0, emb)
		ink_vk_cmd_barrier(&eng.command)
		if dflash2_vk_norm(eng, eng.x, eng.normed, eng.weights.norm, pred_rows) != .None {
			return false
		}
	}

	// 4. Selector hidden projection ([pred_rows, selector_rank]).
	if dflash2_vk_project(eng, eng.hp, eng.weights.selector_hidden, eng.normed, pred_rows, barrier = false) != .None {
		return false
	}
	// 5. Full-vocab logits using borrowed target LM head ([pred_rows, vocab_size]).
	target_range := vk.Buffer_Range {
		buffer = &eng.target_output_buf,
		offset = eng.target_output_offset,
		size   = eng.target_output_size,
	}
	vk.cmd_describe_dispatch(&eng.command, bytes = u64(eng.target_output_size))
	if dflash2_vk_project_raw(
		eng,
		eng.logits,
		target_range,
		eng.target_output_dtype,
		cfg.vocab_size,
		emb,
		vk.Buffer_Range{buffer = eng.normed, offset = 0, size = pred_emb_bytes},
		pred_rows,
		barrier = false,
	) != .None {
		return false
	}

	// 6. Copy hp to readback and reduce logits to per-chunk top-K + (max, sum_exp) on GPU.
	if dflash2_vk_matmul_barrier(eng, &eng.command) != .None {
		return false
	}
	dflash2_vk_barrier_compute_to_read_and_transfer(&eng.command)
	k_eff := clamp(cfg.selector_top_k, 1, min(DFLASH2_MAX_TOP_K, cfg.vocab_size))
	top16_groups := clamp((cfg.vocab_size + 255) / 256, 1, DFLASH2_TOP16_GROUPS)
	ink_vk_cmd_copy(&eng.command, eng.hp_readback, eng.hp, pred_rows * cfg.selector_rank)
	top16_ranges := [2]vk.Buffer_Range{
		{buffer = eng.logits, offset = 0, size = u64(pred_rows * cfg.vocab_size) * size_of(f32)},
		{buffer = eng.top16_readback, offset = 0, size = u64(pred_rows * top16_groups * vk.DFLASH2_TOP16_STRIDE) * size_of([2]u32)},
	}
	top16_params := [4]u32{u32(cfg.vocab_size), u32(top16_groups), u32(k_eff), 0}
	if dflash2_vk_dispatch_ranges(
		eng,
		&eng.top16_lse_pipe,
		top16_ranges[:],
		top16_params[:],
		top16_groups,
		rows = pred_rows,
		barrier = false,
	) != .None {
		return false
	}
	if dflash2_vk_submit(eng, host_read = true, wait = true) != .None {
		return false
	}

	// 7. Merge per-chunk top-K + LSE partials on CPU, then build lattice and tree.
	hp_host := slice.from_ptr((^f32)(eng.hp_readback.mapped), pred_rows * cfg.selector_rank)
	partials := slice.from_ptr((^[2]u32)(eng.top16_readback.mapped), pred_rows * top16_groups * vk.DFLASH2_TOP16_STRIDE)
	cand: [DFLASH2_MAX_PRED][DFLASH2_MAX_TOP_K]i32
	cu: [DFLASH2_MAX_PRED][DFLASH2_MAX_TOP_K]f32
	lse_all: [DFLASH2_MAX_PRED]f64
	dflash2_vk_merge_top16(partials, pred_rows, top16_groups, k_eff, cand[:pred_rows], cu[:pred_rows], lse_all[:pred_rows])

	lattice: DFlash2_Lattice
	dflash2_build_lattice_from_top_k(
		cand[:pred_rows],
		cu[:pred_rows],
		lse_all[:pred_rows],
		hp_host,
		eng.weights.selector_predecessor,
		eng.weights.selector_successor,
		nil,
		anchor_token,
		pred_rows,
		k_eff,
		cfg.selector_rank,
		&lattice,
	)
	dflash2_build_tree(&lattice, anchor_token, nil, max_nodes, out_tree)
	return true
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

@(private)
dflash2_vk_dense_aligned :: proc(dtype: tensor.DType, cols: int) -> bool {
	if cols <= 0 {
		return false
	}
	if dtype == .F32 {
		return cols % 4 == 0
	}
	if dtype == .BF16 {
		return cols % 8 == 0
	}
	return cols % 32 == 0
}

@(private)
dflash2_vk_buffer :: proc(
	eng: ^DFlash2_Vk_Engine,
	size: int,
	kind: vk.Buffer_Kind = .Device_Local,
) -> (^vk.Buffer, vk.Vk_Error) {
	return ink_vk_alloc_buffer(eng.ctx, &eng.buffers, &eng.vram_bytes, 0, size, kind)
}

@(private)
dflash2_vk_pipeline :: proc(
	eng: ^DFlash2_Vk_Engine,
	name: string,
	bindings, words: int,
) -> (key: string, err: vk.Vk_Error) {
	return ink_vk_ensure_pipeline(eng.ctx, &eng.pipes, name, bindings, words)
}

@(private)
dflash2_vk_merge_top16 :: proc(
	partials: [][2]u32,
	pred_rows: int,
	groups: int,
	k_eff: int,
	cand: [][DFLASH2_MAX_TOP_K]i32,
	cu: [][DFLASH2_MAX_TOP_K]f32,
	lse_all: []f64,
) {
	for k in 0 ..< pred_rows {
		kept := 0
		peak := math.NEG_INF_F64
		for g in 0 ..< groups {
			base := (k * groups + g) * vk.DFLASH2_TOP16_STRIDE
			hdr := partials[base]
			g_sum := f64(transmute(f32)hdr[1])
			if g_sum > 0 {
				g_max := f64(transmute(f32)hdr[0])
				if g_max > peak {
					peak = g_max
				}
			}
			for r in 0 ..< k_eff {
				entry := partials[base + 1 + r]
				key := entry[0]
				idx := entry[1]
				if key == 0 || idx == 0xffffffff {
					break
				}
				logit := dflash2_key_to_f32(key)
				tok := i32(idx)
				pos := -1
				if kept < k_eff {
					pos = kept
					kept += 1
				} else {
					last := kept - 1
					if logit < cu[k][last] || (logit == cu[k][last] && tok >= cand[k][last]) {
						continue
					}
					pos = last
				}
				for pos > 0 {
					prev := pos - 1
					if logit > cu[k][prev] || (logit == cu[k][prev] && tok < cand[k][prev]) {
						cu[k][pos] = cu[k][prev]
						cand[k][pos] = cand[k][prev]
						pos = prev
					} else {
						break
					}
				}
				cu[k][pos] = logit
				cand[k][pos] = tok
			}
		}
		for i in kept ..< k_eff {
			cand[k][i] = 0
			cu[k][i] = math.NEG_INF_F32
		}
		if math.is_inf(peak, -1) {
			lse_all[k] = math.NEG_INF_F64
		} else {
			total: f64 = 0
			for g in 0 ..< groups {
				hdr := partials[(k * groups + g) * vk.DFLASH2_TOP16_STRIDE]
				g_sum := f64(transmute(f32)hdr[1])
				if g_sum <= 0 {
					continue
				}
				g_max := f64(transmute(f32)hdr[0])
				total += g_sum * math.exp(g_max - peak)
			}
			lse_all[k] = peak + math.ln(total)
		}
	}
}

@(private)
dflash2_vk_kernels :: proc(eng: ^DFlash2_Vk_Engine, dtype: tensor.DType) -> vk.Vk_Error {
	if eng.gemm[dtype] != "" {
		return .None
	}
	name: [96]u8
	suffix := dtype == .Q4_K || dtype == .Q5_K ? "_reuse_header" : ""
	eng.gemv[dtype] = dflash2_vk_pipeline(eng, lfm3_vk_shader_name(name[:], "gemv", dtype), 3, 6) or_return
	eng.gemm[dtype] = dflash2_vk_pipeline(eng, lfm3_vk_shader_name(name[:], "gemm", dtype, suffix), 3, 5) or_return
	eng.gemm64[dtype] = dflash2_vk_pipeline(eng, lfm3_vk_shader_name(name[:], "gemm64", dtype, suffix), 3, 5) or_return
	#partial switch dtype {
	case .Q4_K, .Q5_K, .Q6_K, .Q4_0, .Q8_0:
		eng.gemm8[dtype] = dflash2_vk_pipeline(eng, lfm3_vk_shader_name(name[:], "gemm8", dtype), 3, 5) or_return
		eng.gemm16[dtype] = dflash2_vk_pipeline(eng, lfm3_vk_shader_name(name[:], "gemm16", dtype), 3, 5) or_return
		eng.gemm8_gate_up[dtype] = dflash2_vk_pipeline(eng, lfm3_vk_shader_name(name[:], "gemm8_gate_up", dtype), 4, 5) or_return
		eng.gemm16_gate_up[dtype] = dflash2_vk_pipeline(eng, lfm3_vk_shader_name(name[:], "gemm16_gate_up", dtype), 4, 5) or_return
	}
	if dtype == .F32 {
		return .None
	}
	for shader, index in VK_GEMV_M_SHADERS[dtype].fixed {
		if shader != "" {
			eng.gemv_m[dtype][index + 2] = dflash2_vk_pipeline(eng, shader, 3, 6) or_return
		}
	}
	for shader, index in VK_GEMV_M_LDS[dtype] {
		if shader != "" {
			if key, lds_err := dflash2_vk_pipeline(eng, shader, 3, 6); lds_err == .None {
				eng.gemv_m_lds[dtype][index + 2] = key
			}
		}
	}
	return .None
}

@(private)
dflash2_vk_upload :: proc(eng: ^DFlash2_Vk_Engine, view: Tensor_View, dense: bool) -> vk.Vk_Error {
	if len(view.data) == 0 {
		return .Device_Unsupported
	}
	if dense {
		if !dflash2_vk_dense_aligned(view.dtype, view.cols) {
			return .Device_Unsupported
		}
		dflash2_vk_kernels(eng, view.dtype) or_return
	}
	return ink_vk_upload_view(eng.ctx, &eng.buffers, &eng.vram_bytes, 0, &eng.uploaded, view, dense, false)
}

@(private)
dflash2_vk_weight :: proc(eng: ^DFlash2_Vk_Engine, view: Tensor_View) -> ^vk.Buffer {
	if len(view.data) == 0 {
		return eng.zero
	}
	return eng.uploaded[raw_data(view.data)]
}

// dflash2_vk_upload_conv_base dequantizes a tiny conv base tensor (F32/BF16/F16)
// into an F32 `[2][2][emb]` GPU buffer matching `dflash2_dyn_conv.spv`.
@(private)
dflash2_vk_upload_conv_base :: proc(eng: ^DFlash2_Vk_Engine, view: Tensor_View) -> (buf: ^vk.Buffer, err: vk.Vk_Error) {
	if len(view.data) == 0 || (view.dtype != .F32 && view.dtype != .BF16 && view.dtype != .F16) {
		return nil, .Device_Unsupported
	}
	emb := eng.weights.cfg.embedding_length
	group_size := eng.weights.cfg.conv_group_size
	groups := emb / group_size
	count := tensor_view_element_count(view)

	raw := make([]f32, count)
	defer delete(raw)
	for row in 0 ..< view.rows {
		cpu.embed_row(view.data, view.dtype, row, view.cols, raw[row * view.cols:][:view.cols])
	}

	upload_slice: []f32
	expanded: []f32
	defer delete(expanded)
	if count == 4 * emb {
		upload_slice = raw
	} else if count == 4 * groups {
		// Grouped base [2][2][groups] -> broadcast across group_size channels for dyn_conv.
		expanded = make([]f32, 4 * emb)
		for st in 0 ..< 4 {
			src := raw[st * groups:][:groups]
			dst := expanded[st * emb:][:emb]
			for g in 0 ..< groups {
				v := src[g]
				for j in 0 ..< group_size {
					dst[g * group_size + j] = v
				}
			}
		}
		upload_slice = expanded
	} else {
		return nil, .Invalid_Buffer_Size
	}

	buf = dflash2_vk_buffer(eng, len(upload_slice) * size_of(f32)) or_return
	vk.upload_bytes(eng.ctx, buf, slice.to_bytes(upload_slice)) or_return
	return buf, .None
}

@(private)
dflash2_vk_upload_weights :: proc(eng: ^DFlash2_Vk_Engine) -> vk.Vk_Error {
	vk.copy_scope("copy.weights_upload")
	w := eng.weights
	dflash2_vk_kernels(eng, eng.target_output_dtype) or_return

	for view in ([?]Tensor_View{w.fc, w.selector_hidden}) {
		dflash2_vk_upload(eng, view, true) or_return
	}
	for view in ([?]Tensor_View{w.hidden_norm, w.norm}) {
		dflash2_vk_upload(eng, view, false) or_return
	}

	eng.conv_bases = make([]DFlash2_Vk_Conv_Base, len(w.layers))
	for &layer, i in w.layers {
		for view in ([?]Tensor_View{
			layer.attn_q,
			layer.attn_k,
			layer.attn_v,
			layer.attn_output,
			layer.ffn_gate,
			layer.ffn_up,
			layer.ffn_down,
			layer.attn_conv_proj,
			layer.ffn_conv_proj,
		}) {
			dflash2_vk_upload(eng, view, true) or_return
		}
		for view in ([?]Tensor_View{layer.attn_norm, layer.ffn_norm, layer.attn_q_norm, layer.attn_k_norm}) {
			dflash2_vk_upload(eng, view, false) or_return
		}
		eng.conv_bases[i].attn = dflash2_vk_upload_conv_base(eng, layer.attn_conv_base) or_return
		eng.conv_bases[i].ffn = dflash2_vk_upload_conv_base(eng, layer.ffn_conv_base) or_return
	}
	return .None
}

@(private)
dflash2_vk_alloc_state :: proc(eng: ^DFlash2_Vk_Engine) -> vk.Vk_Error {
	cfg := &eng.weights.cfg
	emb := cfg.embedding_length
	ff := cfg.feed_forward_length
	block_size := cfg.block_size
	pred_tokens := block_size - 1
	q_dim := cfg.head_count * cfg.key_length
	kv_dim := cfg.head_count_kv * cfg.key_length
	n_taps := len(cfg.target_layer_ids)
	rank := cfg.selector_rank
	vocab := cfg.vocab_size

	cache_rows := eng.max_seq + block_size
	eng.caches = make([]DFlash2_Vk_Cache, len(eng.weights.layers))
	kv_before := eng.vram_bytes
	for &cache in eng.caches {
		cache.rows = cache_rows
		cache.keys = dflash2_vk_buffer(eng, cache_rows * quant.kv_device_row_bytes(.F16, kv_dim)) or_return
		cache.values = dflash2_vk_buffer(eng, cache_rows * quant.kv_device_row_bytes(.F16, kv_dim)) or_return
	}
	eng.kv_bytes = eng.vram_bytes - kv_before

	kv_scratch_tokens := max(DFLASH2_VK_INJECT_CHUNK, block_size)
	Buffer_Spec :: struct {
		dst:   ^^vk.Buffer,
		count: int,
	}
	for spec in ([?]Buffer_Spec{
		{&eng.zero, max(emb, q_dim, kv_dim, vocab)},
		{&eng.taps_chunk, DFLASH2_VK_INJECT_CHUNK * n_taps * emb},
		{&eng.mixed, DFLASH2_VK_INJECT_CHUNK * emb},
		{&eng.mixed_norm, DFLASH2_VK_INJECT_CHUNK * emb},
		{&eng.hidden, block_size * emb},
		{&eng.x, vk.GEMM_SMALL_MAX_SPLITS * block_size * emb},
		{&eng.x_conv, block_size * emb},
		{&eng.normed, pred_tokens * emb},
		{&eng.kc, vk.GEMM_SMALL_MAX_SPLITS * block_size * eng.conv_dim},
		{&eng.query, vk.GEMM_SMALL_MAX_SPLITS * block_size * q_dim},
		{&eng.key, vk.GEMM_SMALL_MAX_SPLITS * kv_scratch_tokens * kv_dim},
		{&eng.value, vk.GEMM_SMALL_MAX_SPLITS * kv_scratch_tokens * kv_dim},
		{&eng.attended, block_size * q_dim},
		{&eng.gate, block_size * ff},
		{&eng.up, block_size * ff},
		{&eng.hp, pred_tokens * rank},
		{&eng.logits, pred_tokens * vocab},
	}) {
		spec.dst^ = dflash2_vk_buffer(eng, spec.count * size_of(f32)) or_return
	}

	if cfg.key_length == 128 {
		partials_count := block_size * cfg.head_count * DFLASH2_VK_ATTN_MAX_SPLITS * (128 + 2)
		eng.attn_partials = dflash2_vk_buffer(eng, partials_count * size_of(f32)) or_return
	}

	eng.stage = dflash2_vk_buffer(eng, block_size * emb * size_of(f32), .Device_Mapped) or_return
	eng.hp_readback = dflash2_vk_buffer(eng, pred_tokens * rank * size_of(f32), .Readback) or_return
	top16_bytes := pred_tokens * DFLASH2_TOP16_GROUPS * vk.DFLASH2_TOP16_STRIDE * size_of([2]u32)
	eng.top16_readback = dflash2_vk_buffer(eng, top16_bytes, .Readback) or_return
	return vk.zero_buffer(eng.ctx, eng.zero)
}

@(private)
dflash2_vk_wait_all :: proc(eng: ^DFlash2_Vk_Engine) -> vk.Vk_Error {
	first_err: vk.Vk_Error
	for &res in eng.resources {
		if res.in_flight {
			if err := ink_vk_wait_labeled(eng.ctx, &res, "dflash2"); err != .None && first_err == .None {
				first_err = err
			}
		}
	}
	return first_err
}

@(private)
dflash2_vk_barrier_transfer_to_compute :: proc(cmd: ^vk.Command, dst_access: vulkan.AccessFlags) {
	barrier := vulkan.MemoryBarrier{
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.TRANSFER_WRITE},
		dstAccessMask = dst_access,
	}
	vulkan.CmdPipelineBarrier(cmd.buffer, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &barrier, 0, nil, 0, nil)
}

@(private)
dflash2_vk_barrier_compute_to_read_and_transfer :: proc(cmd: ^vk.Command) {
	barrier := vulkan.MemoryBarrier{
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_WRITE},
		dstAccessMask = {.SHADER_READ, .TRANSFER_READ},
	}
	vulkan.CmdPipelineBarrier(cmd.buffer, {.COMPUTE_SHADER}, {.COMPUTE_SHADER, .TRANSFER}, {}, 1, &barrier, 0, nil, 0, nil)
}

@(private)
dflash2_vk_begin :: proc(eng: ^DFlash2_Vk_Engine) -> vk.Vk_Error {
	dflash2_vk_wait_all(eng) or_return
	vk.descriptor_arena_reset(eng.ctx, &eng.arena) or_return
	eng.gemm_merge_count = 0 // a recording that failed may have left some
	eng.command = vk.cmd_begin_reuse(eng.ctx, &eng.resources[eng.active_slot]) or_return
	vk.cmd_trace_phase(&eng.command, "draft")
	return .None
}

@(private)
dflash2_vk_advance_slice :: proc(eng: ^DFlash2_Vk_Engine) -> vk.Vk_Error {
	slot := eng.active_slot
	vk.cmd_end_and_submit_reuse(eng.ctx, &eng.command, &eng.resources[slot]) or_return
	next_slot := slot ~ 1
	eng.active_slot = next_slot
	if eng.resources[next_slot].in_flight {
		ink_vk_wait_labeled(eng.ctx, &eng.resources[next_slot], "dflash2") or_return
	}
	eng.command = vk.cmd_begin_reuse(eng.ctx, &eng.resources[next_slot]) or_return
	vk.cmd_trace_phase(&eng.command, "draft")
	return .None
}

@(private)
dflash2_vk_submit :: proc(eng: ^DFlash2_Vk_Engine, host_read := true, wait := true) -> vk.Vk_Error {
	if host_read {
		vk.cmd_barrier_host_read(&eng.command)
	}
	slot := eng.active_slot
	vk.cmd_end_and_submit_reuse(eng.ctx, &eng.command, &eng.resources[slot]) or_return
	eng.active_slot = slot ~ 1
	if wait {
		return dflash2_vk_wait_all(eng)
	}
	return .None
}

@(private)
dflash2_vk_dispatch_ranges_cmd :: proc(
	eng: ^DFlash2_Vk_Engine,
	cmd: ^vk.Command,
	pipeline: ^vk.Compute_Pipeline,
	ranges: []vk.Buffer_Range,
	params: []u32,
	groups: int,
	rows := 1,
	barrier := true,
	splits := 1,
) -> vk.Vk_Error {
	limits := eng.ctx.caps.max_compute_workgroup_count
	if groups < 1 || rows < 1 || splits < 1 || groups > int(limits[0]) || rows > int(limits[1]) || splits > int(limits[2]) {
		return .Device_Unsupported
	}
	set := vk.descriptor_arena_bind_ranges(eng.ctx, &eng.arena, pipeline, ranges) or_return
	vk.cmd_bind_pipeline(cmd, pipeline)
	lfm3_vk_bind_set(cmd, set)
	vk.cmd_push_constants(cmd, pipeline, raw_data(params), u32(4 * len(params)))
	vk.cmd_dispatch(cmd, u32(groups), u32(rows), u32(splits))
	if barrier {
		vk.cmd_barrier_compute(cmd)
	}
	return .None
}

@(private)
dflash2_vk_dispatch_ranges :: proc(
	eng: ^DFlash2_Vk_Engine,
	pipeline: ^vk.Compute_Pipeline,
	ranges: []vk.Buffer_Range,
	params: []u32,
	groups: int,
	rows := 1,
	barrier := true,
) -> vk.Vk_Error {
	return dflash2_vk_dispatch_ranges_cmd(eng, &eng.command, pipeline, ranges, params, groups, rows, barrier)
}

// DFlash2_Vk_Gemm_Merge is a K-split GEMM whose partial outputs still need adding.
DFlash2_Vk_Gemm_Merge :: struct {
	output: vk.Buffer_Range,
	params: [5]u32,
}

// dflash2_vk_matmul_barrier ends a group of projections: a compute barrier, plus
// the merges of the K-split ones and a second barrier when there are any.
@(private)
dflash2_vk_matmul_barrier :: proc(eng: ^DFlash2_Vk_Engine, cmd: ^vk.Command) -> vk.Vk_Error {
	vk.cmd_barrier_compute(cmd)
	if eng.gemm_merge_count == 0 {
		return .None
	}
	defer eng.gemm_merge_count = 0
	for &merge in eng.gemm_merges[:eng.gemm_merge_count] {
		count := int(merge.params[0] * merge.params[2])
		ranges := [3]vk.Buffer_Range{merge.output, merge.output, merge.output}
		groups := (count + vk.GEMM_MERGE_VALUES - 1) / vk.GEMM_MERGE_VALUES
		dflash2_vk_dispatch_ranges_cmd(eng, cmd, &eng.pipes["gemm_merge.spv"], ranges[:], merge.params[:], groups, barrier = false) or_return
	}
	vk.cmd_barrier_compute(cmd)
	return .None
}

@(private)
dflash2_vk_project_raw_cmd :: proc(
	eng: ^DFlash2_Vk_Engine,
	cmd: ^vk.Command,
	dst: ^vk.Buffer,
	weight: vk.Buffer_Range,
	dtype: tensor.DType,
	rows, cols: int,
	src: vk.Buffer_Range,
	tokens: int,
	barrier := true,
) -> vk.Vk_Error {
	ranges := [3]vk.Buffer_Range{
		weight,
		src,
		{buffer = dst, offset = 0, size = u64(tokens * rows) * size_of(f32)},
	}
	vk.cmd_describe_dispatch(cmd, u32(rows), u32(cols), u32(tokens))
	if tokens > DFLASH_VK_GEMV_M_MAX || (tokens > 1 && eng.gemv_m[dtype][tokens] == "") {
		groups, tiles := lfm3_vk_gemm_groups(rows, tokens)
		params := [5]u32{u32(rows), u32(cols), u32(tokens), 0, 0}
		small := tokens <= 8 ? eng.gemm8[dtype] : eng.gemm16[dtype]
		if cols % 256 == 0 && tokens >= 6 && tokens <= vk.GEMM_SMALL_MAX_TOKENS && small != "" {
			output_bytes := ranges[2].size
			x, y, z := vk.gemm_small_plan(rows, cols, tokens, false, int(dst.size / output_bytes))
			ranges[2].size = u64(z) * output_bytes
			dflash2_vk_dispatch_ranges_cmd(eng, cmd, &eng.pipes[small], ranges[:], params[:], int(x), int(y), barrier = false, splits = int(z)) or_return
			if z > 1 {
				params[3] = z
				ensure(eng.gemm_merge_count < len(eng.gemm_merges), "too many K-split projections before a barrier")
				eng.gemm_merges[eng.gemm_merge_count] = {{buffer = dst, offset = 0, size = u64(z) * output_bytes}, params}
				eng.gemm_merge_count += 1
			}
			return barrier ? dflash2_vk_matmul_barrier(eng, cmd) : .None
		}
		if eng.gemm64[dtype] != "" && u64(groups) * u64(tiles) < LFM3_VK_GEMM_SMALL_MAX_GROUPS {
			groups = u32((rows + LFM3_VK_GEMM_SMALL_ROWS - 1) / LFM3_VK_GEMM_SMALL_ROWS)
			dflash2_vk_dispatch_ranges_cmd(eng, cmd, &eng.pipes[eng.gemm64[dtype]], ranges[:], params[:], int(groups), int(tiles), barrier = false) or_return
			return barrier ? dflash2_vk_matmul_barrier(eng, cmd) : .None
		}
		dflash2_vk_dispatch_ranges_cmd(eng, cmd, &eng.pipes[eng.gemm[dtype]], ranges[:], params[:], int(groups), int(tiles), barrier = false) or_return
		return barrier ? dflash2_vk_matmul_barrier(eng, cmd) : .None
	}
	plan, groups := lfm3_vk_dense_plan({dtype = dtype, rows = rows, cols = cols})
	if tokens > 1 {
		params := [6]u32{u32(rows), u32(cols), 0, plan.lanes_per_row_log2, u32(tokens), 0}
		if cols % 256 == 0 && rows >= 1024 && eng.gemv_m_lds[dtype][tokens] != "" {
			lds_groups := u32((rows + VK_GEMV_M_LDS_ROWS - 1) / VK_GEMV_M_LDS_ROWS)
			dflash2_vk_dispatch_ranges_cmd(eng, cmd, &eng.pipes[eng.gemv_m_lds[dtype][tokens]], ranges[:], params[:], int(lds_groups), barrier = false) or_return
			return barrier ? dflash2_vk_matmul_barrier(eng, cmd) : .None
		}
		dflash2_vk_dispatch_ranges_cmd(eng, cmd, &eng.pipes[eng.gemv_m[dtype][tokens]], ranges[:], params[:], int(groups), barrier = false) or_return
		return barrier ? dflash2_vk_matmul_barrier(eng, cmd) : .None
	}
	params := [6]u32{u32(rows), u32(cols), 0, plan.lanes_per_row_log2, plan.reserved[0], 0}
	dflash2_vk_dispatch_ranges_cmd(eng, cmd, &eng.pipes[eng.gemv[dtype]], ranges[:], params[:], int(groups), barrier = false) or_return
	return barrier ? dflash2_vk_matmul_barrier(eng, cmd) : .None
}

@(private)
dflash2_vk_project_raw :: proc(
	eng: ^DFlash2_Vk_Engine,
	dst: ^vk.Buffer,
	weight: vk.Buffer_Range,
	dtype: tensor.DType,
	rows, cols: int,
	src: vk.Buffer_Range,
	tokens: int,
	barrier := true,
) -> vk.Vk_Error {
	return dflash2_vk_project_raw_cmd(eng, &eng.command, dst, weight, dtype, rows, cols, src, tokens, barrier)
}

@(private)
dflash2_vk_project_range_cmd :: proc(
	eng: ^DFlash2_Vk_Engine,
	cmd: ^vk.Command,
	dst: ^vk.Buffer,
	view: Tensor_View,
	src: vk.Buffer_Range,
	tokens: int,
	barrier := true,
) -> vk.Vk_Error {
	wbuf := dflash2_vk_weight(eng, view)
	vk.cmd_describe_dispatch(cmd, bytes = u64(len(view.data)))
	return dflash2_vk_project_raw_cmd(
		eng,
		cmd,
		dst,
		{buffer = wbuf, offset = 0, size = wbuf.size},
		view.dtype,
		view.rows,
		view.cols,
		src,
		tokens,
		barrier = barrier,
	)
}

@(private)
dflash2_vk_project_cmd :: proc(
	eng: ^DFlash2_Vk_Engine,
	cmd: ^vk.Command,
	dst: ^vk.Buffer,
	view: Tensor_View,
	src: ^vk.Buffer,
	tokens: int,
	barrier := true,
) -> vk.Vk_Error {
	return dflash2_vk_project_range_cmd(
		eng,
		cmd,
		dst,
		view,
		{buffer = src, offset = 0, size = src.size},
		tokens,
		barrier = barrier,
	)
}

@(private)
dflash2_vk_gate_up :: proc(
	eng: ^DFlash2_Vk_Engine,
	dst: ^vk.Buffer,
	gate_view, up_view: Tensor_View,
	src: ^vk.Buffer,
	tokens: int,
	barrier := true,
) -> (handled: bool, err: vk.Vk_Error) {
	if tokens < 6 || tokens > 32 ||
	   gate_view.dtype != up_view.dtype ||
	   gate_view.rows != up_view.rows ||
	   gate_view.cols != up_view.cols ||
	   gate_view.cols % 256 != 0 {
		return false, .None
	}
	dtype := gate_view.dtype
	key := tokens <= 8 ? eng.gemm8_gate_up[dtype] : eng.gemm16_gate_up[dtype]
	if key == "" {
		return false, .None
	}
	gate_buf := dflash2_vk_weight(eng, gate_view)
	up_buf := dflash2_vk_weight(eng, up_view)
	ranges := [4]vk.Buffer_Range{
		{buffer = gate_buf, offset = 0, size = gate_buf.size},
		{buffer = up_buf, offset = 0, size = up_buf.size},
		{buffer = src, offset = 0, size = src.size},
		{buffer = dst, offset = 0, size = u64(tokens * gate_view.rows) * size_of(f32)},
	}
	vk.cmd_describe_dispatch(&eng.command, u32(gate_view.rows), u32(gate_view.cols), u32(tokens), u64(len(gate_view.data) + len(up_view.data)))
	params := [5]u32{u32(gate_view.rows), u32(gate_view.cols), u32(tokens), 0, 0}
	groups_x, groups_y, _ := vk.gemm_small_plan(gate_view.rows, gate_view.cols, tokens, true)
	err = dflash2_vk_dispatch_ranges_cmd(eng, &eng.command, &eng.pipes[key], ranges[:], params[:], int(groups_x), int(groups_y), barrier = barrier)
	return true, err
}

@(private)
dflash2_vk_project :: proc(
	eng: ^DFlash2_Vk_Engine,
	dst: ^vk.Buffer,
	view: Tensor_View,
	src: ^vk.Buffer,
	tokens: int,
	barrier := true,
) -> vk.Vk_Error {
	return dflash2_vk_project_cmd(eng, &eng.command, dst, view, src, tokens, barrier)
}

@(private)
dflash2_vk_norm_cmd :: proc(
	eng: ^DFlash2_Vk_Engine,
	cmd: ^vk.Command,
	src, dst: ^vk.Buffer,
	weight: Tensor_View,
	rows: int,
) -> vk.Vk_Error {
	cfg := &eng.weights.cfg
	return ink_vk_cmd_dispatch(
		eng.ctx,
		&eng.arena,
		cmd,
		&eng.pipes["norm_rms.spv"],
		{src, eng.zero, dflash2_vk_weight(eng, weight), dst},
		{u32(cfg.embedding_length), 0, 0, transmute(u32)cfg.rms_epsilon},
		rows,
	)
}

@(private)
dflash2_vk_norm :: proc(
	eng: ^DFlash2_Vk_Engine,
	src, dst: ^vk.Buffer,
	weight: Tensor_View,
	rows: int,
) -> vk.Vk_Error {
	return dflash2_vk_norm_cmd(eng, &eng.command, src, dst, weight, rows)
}

@(private)
dflash2_vk_dyn_conv :: proc(
	eng: ^DFlash2_Vk_Engine,
	x_buf, kc_buf, base_buf, out_buf: ^vk.Buffer,
	tokens: int,
	side: u32,
	add_residual: u32,
) -> vk.Vk_Error {
	cfg := &eng.weights.cfg
	params := vk.DFlash2_Dyn_Conv_Params {
		tokens       = u32(tokens),
		width        = u32(cfg.embedding_length),
		group_size   = u32(cfg.conv_group_size),
		side         = side,
		add_residual = add_residual,
	}
	return ink_vk_cmd_dispatch(
		eng.ctx,
		&eng.arena,
		&eng.command,
		&eng.dyn_conv_pipe,
		{x_buf, kc_buf, base_buf, out_buf},
		{params.tokens, params.width, params.group_size, params.side, params.add_residual},
		(cfg.embedding_length + 63) / 64,
		tokens,
	)
}

@(private)
dflash2_vk_store_kv_cmd :: proc(
	eng: ^DFlash2_Vk_Engine,
	cmd: ^vk.Command,
	layer_idx, pos, tokens, heads: int,
	q_norm, k_norm: Tensor_View,
	barrier := true,
) -> vk.Vk_Error {
	cfg := &eng.weights.cfg
	cache := &eng.caches[layer_idx]
	query_buf := heads > 0 ? eng.query : eng.zero
	dim := u32(cfg.key_length)
	f16 := u32(quant.KV_Cache_Type.F16)
	return ink_vk_cmd_dispatch(
		eng.ctx,
		&eng.arena,
		cmd,
		&eng.pipes["qk_norm_rope.spv"],
		{
			query_buf,
			eng.key,
			eng.value,
			dflash2_vk_weight(eng, q_norm),
			dflash2_vk_weight(eng, k_norm),
			eng.zero,
			cache.keys,
			cache.values,
		},
		{
			u32(tokens),
			u32(heads),
			u32(cfg.head_count_kv),
			dim,
			dim,
			u32(pos),
			0,
			f16,
			f16,
			0,
			transmute(u32)cfg.rope_freq_base,
			transmute(u32)cfg.rms_epsilon,
		},
		tokens * (heads + cfg.head_count_kv),
		barrier = barrier,
	)
}

@(private)
dflash2_vk_store_kv :: proc(
	eng: ^DFlash2_Vk_Engine,
	layer_idx, pos, tokens, heads: int,
	q_norm, k_norm: Tensor_View,
) -> vk.Vk_Error {
	return dflash2_vk_store_kv_cmd(eng, &eng.command, layer_idx, pos, tokens, heads, q_norm, k_norm)
}
