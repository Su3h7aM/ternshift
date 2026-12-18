package model

// LFM3-Audio speech-output engine on Vulkan: the depthformer (MaskGIT code
// head) and the LiquidCodec speech decoder on device, using the shared LFM3
// matmul, norm, attention, ShortConv and activation kernels.
//
// The executor borrows the caller's Vulkan compute context and the loaded
// mmproj/depthformer weights. Matrices stay in their stored GGUF dtype (Q8_0
// is repacked to the GPU block layout on upload, vectors are f32). Depthformer
// passes run all 12 codebook rows through the shared GEMM/attention kernels in
// one submission and only publish the 12 x 2017 logits rows; sampling stays on
// the host so the MT19937 stream and repetition-penalty rule are identical to
// the CPU path. The codec runs all eight blocks over a chunk of STFT positions
// in one submission, carrying ShortConv history and the F32 attention cache
// across chunks. Activations and descriptor sets are pre-allocated; a pass
// records into one reusable command buffer and allocates nothing on the host.

import "core:math"
import "core:mem"
import "core:slice"
import "../cpu"
import "../mmproj"
import "../quant"
import "../tensor"
import "../vk"

// LFM3A_VK_CODEC_CHUNK_FRAMES is the most codec frames one submission decodes.
// Eight frames are 48 STFT positions, inside a single 64-token GEMM tile.
LFM3A_VK_CODEC_CHUNK_FRAMES :: 8
// LFM3A_VK_CODEC_MAX_POS is the attention position capacity of one decoder
// stream (6 STFT positions per 80 ms codec frame; 2048 covers 340 frames).
LFM3A_VK_CODEC_MAX_POS :: 2048

// LFM3A_Vk_Depth_Block is the device copy of one depthformer block's weight
// pointers. Matrices are looked up in the engine weight map; the vectors are
// uploaded as f32.
LFM3A_Vk_Depth_Block :: struct {
	ln1, ln2:                     ^vk.Buffer,
	attn_q, attn_k, attn_v:       ^vk.Buffer,
	attn_out, attn_gate:          ^vk.Buffer,
	q_norm, k_norm:               ^vk.Buffer,
	ffn_gate, ffn_up, ffn_down:   ^vk.Buffer,
}

// LFM3A_Vk_Codec_Block mirrors one LiquidCodec block's device weights.
LFM3A_Vk_Codec_Block :: struct {
	is_conv:                       bool,
	ln1, ln2:                      ^vk.Buffer,
	attn_post_norm, ffn_post_norm: ^vk.Buffer,
	conv_pw1, conv_pw2, conv_dw:  ^vk.Buffer,
	attn_q, attn_k, attn_v:        ^vk.Buffer,
	attn_out, attn_gate:           ^vk.Buffer,
	q_norm, k_norm:                ^vk.Buffer,
	ffn_gate, ffn_up, ffn_down:    ^vk.Buffer,
}

// LFM3A_Vk_Engine owns the device buffers, pipelines and stream state of the
// speech generator. The Vulkan context and the mmproj/depthformer weights are
// borrowed and must outlive it. It is not safe for concurrent use.
LFM3A_Vk_Engine :: struct {
	ctx:        ^vk.Compute_Context,
	allocator:  mem.Allocator,
	projector:  ^mmproj.Projector,
	depth:      ^mmproj.LFM3A_Depth,
	command:    vk.Command,
	resources:  vk.Command_Resources,
	arena:      vk.Descriptor_Arena,
	buffers:    [dynamic]^vk.Buffer,
	uploaded:   map[rawptr]^vk.Buffer,
	pipes:      map[string]vk.Compute_Pipeline,
	gemv_ready: [tensor.DType]bool,
	zero:       ^vk.Buffer,
	binding_align: u64,
	vram_bytes: u64,
	ready:      bool,

	// Depthformer device weights.
	depth_blocks:    []LFM3A_Vk_Depth_Block,
	proj_in:         ^vk.Buffer,
	output_norm:     ^vk.Buffer,
	head_norm:       ^vk.Buffer,
	embd_table:      ^vk.Buffer,
	embd_stride:     int,
	embd_row_bytes:  int,
	embd_sentinel:   int,

	// Depthformer scratch.
	d_x, d_h:  ^vk.Buffer,
	d_ffn_a, d_ffn_b: ^vk.Buffer,
	d_q, d_k, d_v:    ^vk.Buffer,
	d_mix, d_gate:    ^vk.Buffer,
	d_emb:            ^vk.Buffer,
	d_logits:         ^vk.Buffer,
	d_hidden:         ^vk.Buffer,
	d_indices:        ^vk.Buffer,
	d_bias_mask:      ^vk.Buffer,
	d_scopes:         ^vk.Buffer,
	d_kcache:         ^vk.Buffer,
	d_vcache:         ^vk.Buffer,
	d_logits_host:    ^vk.Buffer,

	// Codec device weights.
	codec_blocks:       []LFM3A_Vk_Codec_Block,
	output_norm_codec:  ^vk.Buffer,
	out_proj:           ^vk.Buffer,
	out_proj_b:         ^vk.Buffer,

	// Codec scratch and stream state.
	c_x, c_h, c_mix, c_bcx:         ^vk.Buffer,
	c_gate, c_up:                   ^vk.Buffer,
	c_q, c_k, c_v, c_gate_logits:   ^vk.Buffer,
	c_polar:                        ^vk.Buffer,
	c_polar_host:                   ^vk.Buffer,
	c_input_stage:                  ^vk.Buffer,
	c_conv_state:                   ^vk.Buffer,
	c_k_cache, c_v_cache:           [mmproj.LFM3A_CODEC_LAYER]^vk.Buffer,
	c_pos:                          int,
	codec_scratch:                  cpu.Scratch,
	codec_q, codec_z, codec_proj:   []f32,
	codec_polar_capacity:           int,
	codec_tokens_capacity:          int,
	codec_frames_capacity:          int,
}

@(private)
lfm3a_vk_mat_view :: proc(mat: cpu.Mat_Weight) -> Tensor_View {
	return Tensor_View{dtype = mat.dtype, data = mat.data, rows = mat.rows, cols = mat.cols}
}

@(private)
lfm3a_vk_vec_view :: proc(vec: []f32) -> Tensor_View {
	return Tensor_View{dtype = .F32, data = slice.to_bytes(vec), rows = 1, cols = len(vec)}
}

@(private)
lfm3a_vk_pipe :: proc(ex: ^LFM3A_Vk_Engine, name: string, bindings, words: int) -> vk.Vk_Error {
	_, err := ink_vk_ensure_pipeline(ex.ctx, &ex.pipes, name, bindings, words)
	return err
}

@(private)
lfm3a_vk_ensure_dtype :: proc(ex: ^LFM3A_Vk_Engine, dtype: tensor.DType) -> vk.Vk_Error {
	if ex.gemv_ready[dtype] {
		return .None
	}
	name: [96]u8
	gemv_name := lfm3_vk_shader_name(name[:], "gemv", dtype)
	if err := lfm3a_vk_pipe(ex, gemv_name, 3, 6); err != .None {
		return err
	}
	gemm_name := lfm3_vk_shader_name(name[:], "gemm", dtype)
	if err := lfm3a_vk_pipe(ex, gemm_name, 3, 5); err != .None {
		return err
	}
	ex.gemv_ready[dtype] = true
	return .None
}

@(private)
lfm3a_vk_upload_mat :: proc(ex: ^LFM3A_Vk_Engine, mat: cpu.Mat_Weight) -> vk.Vk_Error {
	if len(mat.data) == 0 {
		return .None
	}
	if err := lfm3a_vk_ensure_dtype(ex, mat.dtype); err != .None {
		return err
	}
	return ink_vk_upload_view(ex.ctx, &ex.buffers, &ex.vram_bytes, 0, &ex.uploaded,
		lfm3a_vk_mat_view(mat), true, false)
}

@(private)
lfm3a_vk_upload_vec :: proc(ex: ^LFM3A_Vk_Engine, vec: []f32) -> vk.Vk_Error {
	if len(vec) == 0 {
		return .None
	}
	return ink_vk_upload_view(ex.ctx, &ex.buffers, &ex.vram_bytes, 0, &ex.uploaded,
		lfm3a_vk_vec_view(vec), false, false)
}

@(private)
lfm3a_vk_mat_buf :: proc(ex: ^LFM3A_Vk_Engine, mat: cpu.Mat_Weight) -> ^vk.Buffer {
	if len(mat.data) == 0 {
		return ex.zero
	}
	return ex.uploaded[rawptr(raw_data(mat.data))]
}

@(private)
lfm3a_vk_vec_buf :: proc(ex: ^LFM3A_Vk_Engine, vec: []f32) -> ^vk.Buffer {
	if len(vec) == 0 {
		return ex.zero
	}
	return ex.uploaded[rawptr(raw_data(vec))]
}

@(private)
lfm3a_vk_alloc :: proc(ex: ^LFM3A_Vk_Engine, size: int, kind := vk.Buffer_Kind.Device_Local) -> (buf: ^vk.Buffer, err: vk.Vk_Error) {
	return ink_vk_alloc_buffer(ex.ctx, &ex.buffers, &ex.vram_bytes, 0, size, kind)
}

@(private)
lfm3a_vk_alloc_f32 :: proc(ex: ^LFM3A_Vk_Engine, count: int, kind := vk.Buffer_Kind.Device_Local) -> (buf: ^vk.Buffer, err: vk.Vk_Error) {
	return lfm3a_vk_alloc(ex, count*size_of(f32), kind)
}

@(private)
lfm3a_vk_range :: proc(buf: ^vk.Buffer, offset := u64(0), size := u64(0)) -> vk.Buffer_Range {
	return vk.Buffer_Range{buffer = buf, offset = offset, size = size}
}

@(private)
lfm3a_vk_dispatch :: proc(
	ex: ^LFM3A_Vk_Engine,
	command: ^vk.Command,
	name: string,
	ranges: []vk.Buffer_Range,
	params: rawptr,
	params_size: u32,
	groups_x: int, groups_y := 1,
	barrier := true,
) -> vk.Vk_Error {
	pipeline := &ex.pipes[name]
	if pipeline == nil || pipeline.pipeline == 0 {
		return .Pipeline_Create_Failed
	}
	limits := ex.ctx.caps.max_compute_workgroup_count
	if groups_x < 1 || groups_y < 1 {
		return .Device_Unsupported
	}
	if u32(groups_x) > limits[0] || u32(groups_y) > limits[1] {
		return .Device_Unsupported
	}
	set, bind_err := vk.descriptor_arena_bind_ranges(ex.ctx, &ex.arena, pipeline, ranges)
	if bind_err != .None {
		return bind_err
	}
	vk.cmd_bind_pipeline(command, pipeline)
	lfm3_vk_bind_set(command, set)
	vk.cmd_push_constants(command, pipeline, params, params_size)
	vk.cmd_dispatch(command, u32(groups_x), u32(groups_y))
	if barrier {
		vk.cmd_barrier_compute(command)
	}
	return .None
}

@(private)
lfm3a_vk_begin :: proc(ex: ^LFM3A_Vk_Engine) -> vk.Vk_Error {
	if ex.resources.in_flight {
		ink_vk_wait_labeled(ex.ctx, &ex.resources, "lfm3a") or_return
	}
	vk.descriptor_arena_reset(ex.ctx, &ex.arena) or_return
	ex.command = vk.cmd_begin_reuse(ex.ctx, &ex.resources) or_return
	return .None
}

@(private)
lfm3a_vk_submit :: proc(ex: ^LFM3A_Vk_Engine) -> vk.Vk_Error {
	vk.cmd_barrier_host_read(&ex.command)
	vk.cmd_end_and_submit_reuse(ex.ctx, &ex.command, &ex.resources) or_return
	return ink_vk_wait_labeled(ex.ctx, &ex.resources, "lfm3a")
}

@(private)
lfm3a_vk_norm :: proc(
	ex: ^LFM3A_Vk_Engine,
	sub: vk.Buffer_Range,
	weight: vk.Buffer_Range,
	out: vk.Buffer_Range,
	rows, width: int,
	eps: f32,
	barrier := true,
) -> vk.Vk_Error {
	params := Lfm3_Vk_Rms_Params{n = u32(width), has_residual = 0, write_residual = 0, eps = eps}
	ranges := [4]vk.Buffer_Range{sub, lfm3a_vk_range(ex.zero), weight, out}
	return lfm3a_vk_dispatch(ex, &ex.command, "norm_rms.spv", ranges[:],
		&params, size_of(params), rows, barrier = barrier)
}

@(private)
lfm3a_vk_vec_add :: proc(
	ex: ^LFM3A_Vk_Engine,
	a, b, out: ^vk.Buffer,
	count: int,
	barrier := true,
) -> vk.Vk_Error {
	params := Lfm3_Vk_Count_Params{count = u32(count)}
	ranges := [3]vk.Buffer_Range{lfm3a_vk_range(a), lfm3a_vk_range(b), lfm3a_vk_range(out)}
	return lfm3a_vk_dispatch(ex, &ex.command, "vec_add.spv", ranges[:],
		&params, size_of(params), (count + 63)/64, barrier = barrier)
}

@(private)
lfm3a_vk_quant_act :: proc(ex: ^LFM3A_Vk_Engine, buf: ^vk.Buffer, count: int, barrier := true) -> vk.Vk_Error {
	if count <= 0 || count%32 != 0 {
		return .Invalid_Buffer_Size
	}
	params := Lfm3_Vk_Count_Params{count = u32(count)}
	ranges := [1]vk.Buffer_Range{lfm3a_vk_range(buf)}
	return lfm3a_vk_dispatch(ex, &ex.command, "act_quant.spv", ranges[:],
		&params, size_of(params), (count + 31)/32, barrier = barrier)
}

@(private)
lfm3a_vk_swiglu :: proc(ex: ^LFM3A_Vk_Engine, gate, up, out: ^vk.Buffer, count: int, barrier := true) -> vk.Vk_Error {
	params := Lfm3_Vk_Count_Params{count = u32(count)}
	ranges := [3]vk.Buffer_Range{lfm3a_vk_range(gate), lfm3a_vk_range(up), lfm3a_vk_range(out)}
	return lfm3a_vk_dispatch(ex, &ex.command, "swiglu.spv", ranges[:],
		&params, size_of(params), (count + 63)/64, barrier = barrier)
}

@(private)
lfm3a_vk_shortconv :: proc(
	ex: ^LFM3A_Vk_Engine,
	bcx: ^vk.Buffer,
	state: vk.Buffer_Range,
	weight: ^vk.Buffer,
	out: ^vk.Buffer,
	tokens, d_inner, l_cache: int,
) -> vk.Vk_Error {
	params := Lfm3_Vk_Conv_Params{n_tokens = u32(tokens), d_inner = u32(d_inner), l_cache = u32(l_cache)}
	ranges := [4]vk.Buffer_Range{lfm3a_vk_range(bcx), state, lfm3a_vk_range(weight), lfm3a_vk_range(out)}
	return lfm3a_vk_dispatch(ex, &ex.command, "shortconv.spv", ranges[:],
		&params, size_of(params), (d_inner + 63)/64)
}

@(private)
lfm3a_vk_project :: proc(
	ex: ^LFM3A_Vk_Engine,
	dst: ^vk.Buffer,
	weight: ^vk.Buffer,
	src: ^vk.Buffer,
	rows, cols, tokens: int,
	dtype: tensor.DType,
	barrier := true,
) -> vk.Vk_Error {
	name_buf: [96]u8
	if tokens == 1 {
		params, groups := lfm3_vk_dense_plan(Gpu_Tensor{dtype = dtype, rows = rows, cols = cols})
		ranges := [3]vk.Buffer_Range{lfm3a_vk_range(weight), lfm3a_vk_range(src), lfm3a_vk_range(dst)}
		name := lfm3_vk_shader_name(name_buf[:], "gemv", dtype)
		return lfm3a_vk_dispatch(ex, &ex.command, name, ranges[:],
			&params, size_of(params), int(groups), barrier = barrier)
	}
	params := vk.Gemm_Params{rows = u32(rows), cols = u32(cols), tokens = u32(tokens)}
	groups_x, groups_y := lfm3_vk_gemm_groups(rows, tokens)
	ranges := [3]vk.Buffer_Range{lfm3a_vk_range(weight), lfm3a_vk_range(src), lfm3a_vk_range(dst)}
	name := lfm3_vk_shader_name(name_buf[:], "gemm", dtype)
	return lfm3a_vk_dispatch(ex, &ex.command, name, ranges[:],
		&params, size_of(params), int(groups_x), int(groups_y), barrier = barrier)
}

@(private)
lfm3a_vk_qk_rope :: proc(
	ex: ^LFM3A_Vk_Engine,
	q, k, v: ^vk.Buffer,
	q_norm, k_norm: ^vk.Buffer,
	kcache, vcache: ^vk.Buffer,
	tokens, n_head, n_head_kv, head_dim, rot, pos_base: int,
	eps, base: f32,
) -> vk.Vk_Error {
	params := Lfm3_Vk_Qk_Params{
		n_tokens = u32(tokens), n_head = u32(n_head), n_head_kv = u32(n_head_kv),
		head_dim = u32(head_dim), n_rot = u32(rot), pos_base = u32(pos_base),
		has_factors = 0, kv_type_k = u32(quant.KV_Cache_Type.F32),
		kv_type_v = u32(quant.KV_Cache_Type.F32), kv_ring_mask = 0,
		freq_base = base, eps = eps,
	}
	ranges := [8]vk.Buffer_Range{
		lfm3a_vk_range(q), lfm3a_vk_range(k), lfm3a_vk_range(v),
		lfm3a_vk_range(q_norm), lfm3a_vk_range(k_norm), lfm3a_vk_range(ex.zero),
		lfm3a_vk_range(kcache), lfm3a_vk_range(vcache),
	}
	return lfm3a_vk_dispatch(ex, &ex.command, "qk_norm_rope_typed.spv", ranges[:],
		&params, size_of(params), tokens*(n_head + n_head_kv))
}

@(private)
lfm3a_vk_attn_params :: proc(
	tokens, n_head, n_head_kv, head_dim, start_pos, swa_window: int,
	gate: bool,
) -> Lfm3_Vk_Attn_Params {
	return Lfm3_Vk_Attn_Params{
		n_tokens = u32(tokens), n_head = u32(n_head), n_head_kv = u32(n_head_kv),
		head_dim = u32(head_dim), start_pos = u32(start_pos), swa_window = u32(swa_window),
		has_gate = gate ? 1 : 0, kv_type_k = u32(quant.KV_Cache_Type.F32),
		kv_type_v = u32(quant.KV_Cache_Type.F32), kv_ring_mask = 0,
		scale = 1.0/math.sqrt_f32(f32(head_dim)),
	}
}

@(private)
lfm3a_vk_attn_prefill :: proc(
	ex: ^LFM3A_Vk_Engine,
	q, out, kcache, vcache, gate: ^vk.Buffer,
	tokens, n_head, n_head_kv, head_dim, start_pos, swa_window: int,
	use_gate: bool,
) -> vk.Vk_Error {
	params := lfm3a_vk_attn_params(tokens, n_head, n_head_kv, head_dim, start_pos, swa_window, use_gate)
	ranges := [5]vk.Buffer_Range{
		lfm3a_vk_range(q), lfm3a_vk_range(out), lfm3a_vk_range(kcache),
		lfm3a_vk_range(vcache), lfm3a_vk_range(gate),
	}
	groups := n_head*((tokens + 31)/32)
	return lfm3a_vk_dispatch(ex, &ex.command, "attn_gqa_prefill_typed.spv", ranges[:],
		&params, size_of(params), groups)
}

@(private)
lfm3a_vk_attn_block_scope :: proc(
	ex: ^LFM3A_Vk_Engine,
	q, out, kcache, vcache, gate, scopes: ^vk.Buffer,
	tokens, n_head, n_head_kv, head_dim: int,
) -> vk.Vk_Error {
	params := lfm3a_vk_attn_params(tokens, n_head, n_head_kv, head_dim, 0, 0, true)
	ranges := [8]vk.Buffer_Range{
		lfm3a_vk_range(q), lfm3a_vk_range(out), lfm3a_vk_range(kcache),
		lfm3a_vk_range(vcache), lfm3a_vk_range(gate), lfm3a_vk_range(ex.zero),
		lfm3a_vk_range(ex.zero), lfm3a_vk_range(scopes),
	}
	groups := n_head*((tokens + 31)/32)
	return lfm3a_vk_dispatch(ex, &ex.command, "attn_gqa_prefill_scope_typed.spv", ranges[:],
		&params, size_of(params), groups)
}

// lfm3a_vk_upload_embd packs the depthformer codebook table with each codebook
// starting at a descriptor-aligned row boundary and one zero sentinel row at the
// end. Keeping the table contiguous lets the shared embedding gather read any
// codebook row by index while the logits GEMV binds each codebook's slice at an
// aligned offset.
@(private)
lfm3a_vk_upload_embd :: proc(ex: ^LFM3A_Vk_Engine, depth: ^mmproj.LFM3A_Depth) -> vk.Vk_Error {
	mat := depth.embd
	if len(mat.data) == 0 || depth.n_cb <= 0 || depth.n_vocab <= 0 || depth.n_embd <= 0 {
		return .Invalid_Buffer_Size
	}
	view := lfm3a_vk_mat_view(mat)
	raw_row := len(mat.data)/(depth.n_cb*depth.n_vocab)
	row_bytes := raw_row
	if mat.dtype == .Q8_0 {
		size, ok := quant.q8_0_gpu_byte_size(raw_row)
		if !ok {
			return .Invalid_Buffer_Size
		}
		row_bytes = size
	} else if mat.dtype == .F32 || mat.dtype == .BF16 || mat.dtype == .F16 {
		row_bytes = raw_row
	} else {
		return .Device_Unsupported
	}
	// Choose a codebook stride in whole rows that satisfies the descriptor
	// offset alignment.
	stride := depth.n_vocab
	align := max(ex.binding_align, 16)
	for (u64(stride)*u64(row_bytes))%align != 0 {
		stride += 1
		if stride > depth.n_vocab + 4096 {
			return .Device_Unsupported
		}
	}
	ex.embd_stride = stride
	ex.embd_row_bytes = row_bytes
	ex.embd_sentinel = depth.n_cb*stride
	total := u64(depth.n_cb*stride + 1)*u64(row_bytes)
	host := make([]u8, int(total), ex.allocator)
	if host == nil {
		return .Memory_Allocate_Failed
	}
	defer delete(host, ex.allocator)
	mem.zero(raw_data(host), len(host))
	cb_bytes := int((u64(depth.n_vocab)*u64(row_bytes)))
	for cb in 0 ..< depth.n_cb {
		dst := host[cb*int(u64(stride)*u64(row_bytes)):][:cb_bytes]
		if err := ink_vk_pack(dst, view, depth.n_cb, cb); err != .None {
			return err
		}
	}
	buf, err := lfm3a_vk_alloc(ex, int(total))
	if err != .None {
		return err
	}
	ex.embd_table = buf
	ex.embd_table.size = total
	return vk.upload_bytes(ex.ctx, buf, host)
}

@(private)
lfm3a_vk_upload_depth :: proc(ex: ^LFM3A_Vk_Engine, depth: ^mmproj.LFM3A_Depth) -> vk.Vk_Error {
	// Matrices used through the projection helpers.
	if err := lfm3a_vk_upload_mat(ex, depth.proj_in); err != .None { return err }
	if err := lfm3a_vk_upload_vec(ex, depth.output_norm); err != .None { return err }
	if err := lfm3a_vk_upload_vec(ex, depth.head_norm); err != .None { return err }
	if err := lfm3a_vk_upload_embd(ex, depth); err != .None { return err }
	ex.proj_in = lfm3a_vk_mat_buf(ex, depth.proj_in)
	ex.output_norm = lfm3a_vk_vec_buf(ex, depth.output_norm)
	ex.head_norm = lfm3a_vk_vec_buf(ex, depth.head_norm)
	blocks := make([]LFM3A_Vk_Depth_Block, len(depth.blocks), ex.allocator)
	if blocks == nil { return .Memory_Allocate_Failed }
	ex.depth_blocks = blocks
	for &src, i in depth.blocks {
		dst := &ex.depth_blocks[i]
		for pair in ([?]struct{mat: cpu.Mat_Weight, out: ^^vk.Buffer}{
			{src.attn_q, &dst.attn_q}, {src.attn_k, &dst.attn_k}, {src.attn_v, &dst.attn_v},
			{src.attn_out, &dst.attn_out}, {src.attn_gate, &dst.attn_gate},
			{src.ffn_gate, &dst.ffn_gate}, {src.ffn_up, &dst.ffn_up}, {src.ffn_down, &dst.ffn_down},
		}) {
			if err := lfm3a_vk_upload_mat(ex, pair.mat); err != .None { return err }
			pair.out^ = lfm3a_vk_mat_buf(ex, pair.mat)
		}
		for pair in ([?]struct{vec: []f32, out: ^^vk.Buffer}{
			{src.ln1, &dst.ln1}, {src.ln2, &dst.ln2}, {src.q_norm, &dst.q_norm}, {src.k_norm, &dst.k_norm},
		}) {
			if err := lfm3a_vk_upload_vec(ex, pair.vec); err != .None { return err }
			pair.out^ = lfm3a_vk_vec_buf(ex, pair.vec)
		}
	}
	// The table upload path needs the gather pipeline for the stored dtype.
	gather_name: [96]u8
	g := lfm3_vk_shader_name(gather_name[:], "gather", depth.embd.dtype)
	return lfm3a_vk_pipe(ex, g, 3, 2)
}

@(private)
lfm3a_vk_upload_codec :: proc(ex: ^LFM3A_Vk_Engine) -> vk.Vk_Error {
	w := &ex.projector.lfm3a_codec
	if w.blocks == nil {
		return .Device_Unsupported
	}
	if err := lfm3a_vk_upload_vec(ex, w.output_norm); err != .None { return err }
	if err := lfm3a_vk_upload_mat(ex, w.out_proj); err != .None { return err }
	if err := lfm3a_vk_upload_vec(ex, w.out_proj_b); err != .None { return err }
	ex.output_norm_codec = lfm3a_vk_vec_buf(ex, w.output_norm)
	ex.out_proj = lfm3a_vk_mat_buf(ex, w.out_proj)
	ex.out_proj_b = lfm3a_vk_vec_buf(ex, w.out_proj_b)
	blocks := make([]LFM3A_Vk_Codec_Block, len(w.blocks), ex.allocator)
	if blocks == nil { return .Memory_Allocate_Failed }
	ex.codec_blocks = blocks
	for &src, i in w.blocks {
		dst := &ex.codec_blocks[i]
		dst.is_conv = src.is_conv
		for pair in ([?]struct{mat: cpu.Mat_Weight, out: ^^vk.Buffer}{
			{src.conv_pw1, &dst.conv_pw1}, {src.conv_pw2, &dst.conv_pw2},
			{src.attn_q, &dst.attn_q}, {src.attn_k, &dst.attn_k}, {src.attn_v, &dst.attn_v},
			{src.attn_out, &dst.attn_out}, {src.attn_gate, &dst.attn_gate},
			{src.ffn_gate, &dst.ffn_gate}, {src.ffn_up, &dst.ffn_up}, {src.ffn_down, &dst.ffn_down},
		}) {
			if err := lfm3a_vk_upload_mat(ex, pair.mat); err != .None { return err }
			pair.out^ = lfm3a_vk_mat_buf(ex, pair.mat)
		}
		for pair in ([?]struct{vec: []f32, out: ^^vk.Buffer}{
			{src.ln1, &dst.ln1}, {src.ln2, &dst.ln2},
			{src.attn_post_norm, &dst.attn_post_norm}, {src.ffn_post_norm, &dst.ffn_post_norm},
			{src.conv_dw, &dst.conv_dw}, {src.q_norm, &dst.q_norm}, {src.k_norm, &dst.k_norm},
		}) {
			if err := lfm3a_vk_upload_vec(ex, pair.vec); err != .None { return err }
			pair.out^ = lfm3a_vk_vec_buf(ex, pair.vec)
		}
	}
	return .None
}

// lfm3a_vk_init uploads the depthformer and codec weights into `ex` and
// allocates every activation, cache and descriptor an execution needs. `ctx`
// is borrowed; destroy the engine before the context.
lfm3a_vk_init :: proc(
	ex: ^LFM3A_Vk_Engine,
	ctx: ^vk.Compute_Context,
	projector: ^mmproj.Projector,
	depth: ^mmproj.LFM3A_Depth,
	allocator := context.allocator,
) -> (err: vk.Vk_Error) {
	if ex == nil || ctx == nil || projector == nil || depth == nil ||
	   projector.lfm3a_codec.blocks == nil || depth.blocks == nil || depth.n_llm <= 0 {
		return .Device_Unsupported
	}
	ex^ = {
		ctx = ctx,
		allocator = allocator,
		projector = projector,
		depth = depth,
		binding_align = max(u64(ctx.caps.min_storage_buffer_offset_alignment), 16),
	}
	defer if err != .None {
		lfm3a_vk_destroy(ex)
	}
	ex.pipes = make(map[string]vk.Compute_Pipeline)
	ex.uploaded = make(map[rawptr]^vk.Buffer)
	arena, arena_err := vk.descriptor_arena_create(ctx, 1024, 8192)
	if arena_err != .None {
		return arena_err
	}
	ex.arena = arena
	zero, zero_err := lfm3a_vk_alloc(ex, 16, .Device_Local)
	if zero_err != .None {
		return zero_err
	}
	ex.zero = zero
	if zerr := vk.zero_buffer(ctx, zero); zerr != .None {
		return zerr
	}
	// Shared pipelines used by both stacks.
	for spec in ([?]struct{name: string, bindings, words: int}{
		{"norm_rms.spv", 4, 4}, {"swiglu.spv", 3, 1}, {"vec_add.spv", 3, 1},
		{"shortconv.spv", 4, 3}, {"qk_norm_rope_typed.spv", 8, 12},
		{"attn_gqa_prefill_typed.spv", 5, 18}, {"attn_gqa_prefill_scope_typed.spv", 8, 18},
		{"act_quant.spv", 1, 1},
	}) {
		if perr := lfm3a_vk_pipe(ex, spec.name, spec.bindings, spec.words); perr != .None {
			return perr
		}
	}
	if derr := lfm3a_vk_upload_depth(ex, depth); derr != .None {
		return derr
	}
	if cerr := lfm3a_vk_upload_codec(ex); cerr != .None {
		return cerr
	}

	// Depthformer activations (12 codebook rows).
	cb := depth.n_cb
	for pair in ([?]struct{out: ^^vk.Buffer, count: int}{
		{&ex.d_x, cb*depth.n_embd}, {&ex.d_h, cb*depth.n_embd},
		{&ex.d_ffn_a, cb*depth.n_ff}, {&ex.d_ffn_b, cb*depth.n_ff}, {&ex.d_q, cb*depth.n_embd},
		{&ex.d_k, cb*depth.n_head_kv*depth.head_dim}, {&ex.d_v, cb*depth.n_head_kv*depth.head_dim},
		{&ex.d_mix, cb*depth.n_embd}, {&ex.d_gate, cb*depth.n_head},
		{&ex.d_emb, cb*depth.n_embd}, {&ex.d_logits, cb*depth.n_vocab},
	}) {
		b, berr := lfm3a_vk_alloc_f32(ex, pair.count)
		if berr != .None { return berr }
		pair.out^ = b
	}
	host_specs := [?]struct{buf: ^^vk.Buffer, count: int, kind: vk.Buffer_Kind}{
		{&ex.d_hidden, depth.n_llm, .Device_Mapped},
		{&ex.d_indices, cb, .Device_Mapped},
		{&ex.d_bias_mask, cb*depth.n_embd, .Device_Mapped},
		{&ex.d_scopes, cb, .Device_Mapped},
		{&ex.d_logits_host, cb*depth.n_vocab, .Readback},
	}
	for spec in host_specs {
		b, berr := lfm3a_vk_alloc_f32(ex, spec.count, spec.kind)
		if berr != .None { return berr }
		spec.buf^ = b
	}
	// Scopes are all 1: every codebook row sees every other row.
	scopes := slice.from_ptr((^u32)(ex.d_scopes.mapped), cb)
	slice.fill(scopes, 1)
	// Depthformer K/V cache holds 12 F32 rows of kv_dim values.
	kv_dim := depth.n_head_kv*depth.head_dim
	kv_bytes := cb*kv_dim*size_of(f32)
	for pair in ([?]struct{buf: ^^vk.Buffer}{
		{&ex.d_kcache}, {&ex.d_vcache},
	}) {
		b, berr := lfm3a_vk_alloc(ex, kv_bytes)
		if berr != .None { return berr }
		pair.buf^ = b
		if zerr := vk.zero_buffer(ctx, b); zerr != .None { return zerr }
	}

	// Codec activations, sized for one chunk.
	ex.codec_frames_capacity = LFM3A_VK_CODEC_CHUNK_FRAMES
	ex.codec_tokens_capacity = ex.codec_frames_capacity * mmproj.LFM3A_CODEC_FRAME_STACK
	ex.codec_polar_capacity = ex.codec_tokens_capacity*2*mmproj.ISTFT_BINS
	tokens := ex.codec_tokens_capacity
	n := mmproj.LFM3A_CODEC_EMBD
	for pair in ([?]struct{out: ^^vk.Buffer, count: int}{
		{&ex.c_x, tokens*n}, {&ex.c_h, tokens*n}, {&ex.c_mix, tokens*n},
		{&ex.c_bcx, tokens*3*n}, {&ex.c_gate, tokens*mmproj.LFM3A_CODEC_FF},
		{&ex.c_up, tokens*mmproj.LFM3A_CODEC_FF}, {&ex.c_q, tokens*n},
		{&ex.c_k, tokens*mmproj.LFM3A_CODEC_KV_DIM}, {&ex.c_v, tokens*mmproj.LFM3A_CODEC_KV_DIM},
		{&ex.c_gate_logits, tokens*mmproj.LFM3A_CODEC_N_HEAD},
		{&ex.c_polar, ex.codec_polar_capacity},
	}) {
		b, berr := lfm3a_vk_alloc_f32(ex, pair.count)
		if berr != .None { return berr }
		pair.out^ = b
	}

	// Streaming codec state: ShortConv taps and one F32 K/V cache per attention layer.
	conv_count := len(projector.lfm3a_codec.blocks)*(mmproj.LFM3A_CODEC_L_CACHE - 1)*n
	conv_buf, conv_err := lfm3a_vk_alloc_f32(ex, conv_count)
	if conv_err != .None { return conv_err }
	ex.c_conv_state = conv_buf
	for &block, i in projector.lfm3a_codec.blocks {
		if block.is_conv {
			continue
		}
		bytes := LFM3A_VK_CODEC_MAX_POS*quant.kv_device_row_bytes(.F32, mmproj.LFM3A_CODEC_KV_DIM)
		kb, kerr := lfm3a_vk_alloc(ex, bytes)
		if kerr != .None { return kerr }
		vb, verr := lfm3a_vk_alloc(ex, bytes)
		if verr != .None { return verr }
		ex.c_k_cache[i] = kb
		ex.c_v_cache[i] = vb
		if zerr := vk.zero_buffer(ctx, kb); zerr != .None { return zerr }
		if zerr := vk.zero_buffer(ctx, vb); zerr != .None { return zerr }
	}
	input_stage, input_err := lfm3a_vk_alloc_f32(ex, tokens*n, .Host_Visible)
	if input_err != .None { return input_err }
	ex.c_input_stage = input_stage
	polar_host, polar_err := lfm3a_vk_alloc_f32(ex, ex.codec_polar_capacity, .Readback)
	if polar_err != .None { return polar_err }
	ex.c_polar_host = polar_host

	// Host scratch for the codec input projection and sampling helpers.
	if serr := cpu.scratch_init(&ex.codec_scratch, n, ex.codec_frames_capacity, ex.allocator); serr != nil {
		return .Memory_Allocate_Failed
	}
	q_buf, q_err := make([]f32, ex.codec_frames_capacity*mmproj.LFM3A_CODEC_CODEBOOKS*mmproj.FSQ_LEVELS, ex.allocator)
	if q_err != nil { return .Memory_Allocate_Failed }
	ex.codec_q = q_buf
	z_buf, z_err := make([]f32, ex.codec_frames_capacity*256, ex.allocator)
	if z_err != nil { return .Memory_Allocate_Failed }
	ex.codec_z = z_buf
	proj_buf, p_err := make([]f32, ex.codec_frames_capacity*n, ex.allocator)
	if p_err != nil { return .Memory_Allocate_Failed }
	ex.codec_proj = proj_buf
	ex.ready = true
	return .None
}

// lfm3a_vk_destroy releases every device object the engine owns. It does not
// destroy the borrowed context or weights. A zero engine destroys cleanly.
lfm3a_vk_destroy :: proc(ex: ^LFM3A_Vk_Engine) {
	if ex == nil {
		return
	}
	if ex.ctx != nil && ex.ctx.device != nil {
		if ex.resources.in_flight {
			_ = ink_vk_wait_labeled(ex.ctx, &ex.resources, "lfm3a")
		}
		vk.cmd_abandon_reuse(&ex.command)
		vk.destroy_command_resources(ex.ctx, &ex.resources)
		vk.descriptor_arena_destroy(ex.ctx, &ex.arena)
		ink_vk_destroy_pipes_and_buffers(ex.ctx, &ex.pipes, &ex.buffers, &ex.uploaded)
	}
	delete(ex.depth_blocks, ex.allocator)
	delete(ex.codec_blocks, ex.allocator)
	delete(ex.codec_q, ex.allocator)
	delete(ex.codec_z, ex.allocator)
	delete(ex.codec_proj, ex.allocator)
	if ex.codec_scratch.max_cols != 0 {
		cpu.scratch_destroy(&ex.codec_scratch)
	}
	ex^ = {}
}

// ---------------------------------------------------------------------------
// Depthformer execution
// ---------------------------------------------------------------------------

@(private)
lfm3a_vk_prepare_depth_inputs :: proc(ex: ^LFM3A_Vk_Engine, hidden: []f32, codes: []i32) -> vk.Vk_Error {
	d := ex.depth
	if d == nil || len(hidden) != d.n_llm || len(codes) != d.n_cb {
		return .Invalid_Buffer_Size
	}
	mem.copy(ex.d_hidden.mapped, raw_data(hidden), len(hidden)*size_of(f32))
	indices := slice.from_ptr((^u32)(ex.d_indices.mapped), d.n_cb)
	bias := slice.from_ptr((^f32)(ex.d_bias_mask.mapped), d.n_cb*d.n_embd)
	for code, i in codes {
		row := bias[i*d.n_embd:][:d.n_embd]
		copy(row, d.proj_in_b[i*d.n_embd:][:d.n_embd])
		if code >= 0 {
			if int(code) >= d.n_vocab {
				return .Invalid_Buffer_Size
			}
			indices[i] = u32(i*ex.embd_stride + int(code))
		} else {
			indices[i] = u32(ex.embd_sentinel)
			cpu.vec_add(row, row, d.mask_embd[:d.n_embd])
		}
	}
	return .None
}

@(private)
lfm3a_vk_depth_gather_emb :: proc(ex: ^LFM3A_Vk_Engine) -> vk.Vk_Error {
	d := ex.depth
	name_buf: [96]u8
	name := lfm3_vk_shader_name(name_buf[:], "gather", d.embd.dtype)
	params := Lfm3_Vk_Embed_Params{n_tokens = u32(d.n_cb), n_embd = u32(d.n_embd)}
	ranges := [3]vk.Buffer_Range{
		lfm3a_vk_range(ex.embd_table), lfm3a_vk_range(ex.d_indices), lfm3a_vk_range(ex.d_emb),
	}
	values := lfm3_vk_embed_values_per_block(d.embd.dtype)
	groups := d.n_cb*((d.n_embd + values - 1)/values)
	return lfm3a_vk_dispatch(ex, &ex.command, name, ranges[:], &params, size_of(params), groups)
}

@(private)
lfm3a_vk_depth_head_row :: proc(ex: ^LFM3A_Vk_Engine, codebook: int) -> vk.Vk_Error {
	d := ex.depth
	n := d.n_embd
	off := u64(codebook)*u64(n)*size_of(f32)
	params := Lfm3_Vk_Rms_Params{n = u32(n), has_residual = 0, write_residual = 0, eps = d.eps}
	ranges := [4]vk.Buffer_Range{
		lfm3a_vk_range(ex.d_x, off, u64(n)*size_of(f32)),
		lfm3a_vk_range(ex.zero),
		lfm3a_vk_range(ex.head_norm, off, u64(n)*size_of(f32)),
		lfm3a_vk_range(ex.d_x, off, u64(n)*size_of(f32)),
	}
	return lfm3a_vk_dispatch(ex, &ex.command, "norm_rms.spv", ranges[:],
		&params, size_of(params), 1, barrier = false)
}

@(private)
lfm3a_vk_depth_logits_row :: proc(ex: ^LFM3A_Vk_Engine, codebook: int) -> vk.Vk_Error {
	d := ex.depth
	n, vocab := d.n_embd, d.n_vocab
	woff := u64(codebook)*u64(ex.embd_stride)*u64(ex.embd_row_bytes)
	xoff := u64(codebook)*u64(n)*size_of(f32)
	params, groups := lfm3_vk_dense_plan(Gpu_Tensor{dtype = d.embd.dtype, rows = vocab, cols = n})
	params.output_offset = u32(codebook*vocab)
	ranges := [3]vk.Buffer_Range{
		lfm3a_vk_range(ex.embd_table, woff, u64(vocab)*u64(ex.embd_row_bytes)),
		lfm3a_vk_range(ex.d_x, xoff, u64(n)*size_of(f32)),
		lfm3a_vk_range(ex.d_logits),
	}
	name_buf: [96]u8
	name := lfm3_vk_shader_name(name_buf[:], "gemv", d.embd.dtype)
	return lfm3a_vk_dispatch(ex, &ex.command, name, ranges[:],
		&params, size_of(params), int(groups), barrier = false)
}

// lfm3a_vk_depth_pass_submit runs one teacher-forced depthformer pass on the
// device and waits. The readback buffer `d_logits_host` then holds `[12][2017]`
// logits, codebook-major. Called by `lfm3a_vk_depth_logits` and the MaskGIT
// sampler.
lfm3a_vk_depth_pass_submit :: proc(ex: ^LFM3A_Vk_Engine, hidden: []f32, codes: []i32, selected: []int = nil) -> (err: vk.Vk_Error) {
	if ex == nil || !ex.ready {
		return .Device_Unsupported
	}
	if prep_err := lfm3a_vk_prepare_depth_inputs(ex, hidden, codes); prep_err != .None {
		return prep_err
	}
	d := ex.depth
	cb, n, n_ff := d.n_cb, d.n_embd, d.n_ff
	n_head, n_head_kv, head_dim := d.n_head, d.n_head_kv, d.head_dim
	kv_dim := n_head_kv*head_dim
	lfm3a_vk_begin(ex) or_return
	defer if err != .None {
		vk.cmd_abandon_reuse(&ex.command)
	}

	// proj_in(hidden) + bias_mask + selected embedding or mask row. The CPU
	// reference quantizes each Q8_0 projection's activation rows to the Q8_0
	// grid; rounding activations in place before the projection matches it.
	if d.proj_in.dtype == .Q8_0 {
		if qerr := lfm3a_vk_quant_act(ex, ex.d_hidden, d.n_llm); qerr != .None { return qerr }
	}
	if perr := lfm3a_vk_project(ex, ex.d_x, ex.proj_in, ex.d_hidden,
		cb*n, d.n_llm, 1, d.proj_in.dtype, barrier = true); perr != .None { return perr }
	if verr := lfm3a_vk_vec_add(ex, ex.d_x, ex.d_bias_mask, ex.d_x, cb*n); verr != .None { return verr }
	if gerr := lfm3a_vk_depth_gather_emb(ex); gerr != .None { return gerr }
	if verr := lfm3a_vk_vec_add(ex, ex.d_x, ex.d_emb, ex.d_x, cb*n); verr != .None { return verr }

	for &db, i in ex.depth_blocks {
		sb := &d.blocks[i]
		if nerr := lfm3a_vk_norm(ex, lfm3a_vk_range(ex.d_x), lfm3a_vk_range(db.ln1),
			lfm3a_vk_range(ex.d_h), cb, n, d.eps); nerr != .None { return nerr }
		if sb.attn_q.dtype == .Q8_0 && sb.attn_k.dtype == .Q8_0 && sb.attn_v.dtype == .Q8_0 && sb.attn_gate.dtype == .Q8_0 {
			if qerr := lfm3a_vk_quant_act(ex, ex.d_h, cb*n); qerr != .None { return qerr }
		}
		if perr := lfm3a_vk_project(ex, ex.d_q, db.attn_q, ex.d_h, n, n, cb, sb.attn_q.dtype, barrier = false); perr != .None { return perr }
		if perr := lfm3a_vk_project(ex, ex.d_k, db.attn_k, ex.d_h, kv_dim, n, cb, sb.attn_k.dtype, barrier = false); perr != .None { return perr }
		if perr := lfm3a_vk_project(ex, ex.d_v, db.attn_v, ex.d_h, kv_dim, n, cb, sb.attn_v.dtype, barrier = false); perr != .None { return perr }
		if perr := lfm3a_vk_project(ex, ex.d_gate, db.attn_gate, ex.d_h, n_head, n, cb, sb.attn_gate.dtype, barrier = true); perr != .None { return perr }
		if qerr := lfm3a_vk_qk_rope(ex, ex.d_q, ex.d_k, ex.d_v, db.q_norm, db.k_norm,
			ex.d_kcache, ex.d_vcache, cb, n_head, n_head_kv, head_dim, head_dim, 0, d.eps, 1e6); qerr != .None { return qerr }
		if aerr := lfm3a_vk_attn_block_scope(ex, ex.d_q, ex.d_mix, ex.d_kcache, ex.d_vcache,
			ex.d_gate, ex.d_scopes, cb, n_head, n_head_kv, head_dim); aerr != .None { return aerr }
		if sb.attn_out.dtype == .Q8_0 {
			if qerr := lfm3a_vk_quant_act(ex, ex.d_mix, cb*n); qerr != .None { return qerr }
		}
		if perr := lfm3a_vk_project(ex, ex.d_h, db.attn_out, ex.d_mix, n, n, cb, sb.attn_out.dtype, barrier = true); perr != .None { return perr }
		if verr := lfm3a_vk_vec_add(ex, ex.d_x, ex.d_h, ex.d_x, cb*n); verr != .None { return verr }
		if nerr := lfm3a_vk_norm(ex, lfm3a_vk_range(ex.d_x), lfm3a_vk_range(db.ln2),
			lfm3a_vk_range(ex.d_h), cb, n, d.eps); nerr != .None { return nerr }
		if sb.ffn_gate.dtype == .Q8_0 && sb.ffn_up.dtype == .Q8_0 {
			if qerr := lfm3a_vk_quant_act(ex, ex.d_h, cb*n); qerr != .None { return qerr }
		}
		if perr := lfm3a_vk_project(ex, ex.d_ffn_a, db.ffn_gate, ex.d_h, n_ff, n, cb, sb.ffn_gate.dtype, barrier = false); perr != .None { return perr }
		if perr := lfm3a_vk_project(ex, ex.d_ffn_b, db.ffn_up, ex.d_h, n_ff, n, cb, sb.ffn_up.dtype, barrier = true); perr != .None { return perr }
		if serr := lfm3a_vk_swiglu(ex, ex.d_ffn_a, ex.d_ffn_b, ex.d_ffn_a, cb*n_ff); serr != .None { return serr }
		if sb.ffn_down.dtype == .Q8_0 {
			if qerr := lfm3a_vk_quant_act(ex, ex.d_ffn_a, cb*n_ff); qerr != .None { return qerr }
		}
		if perr := lfm3a_vk_project(ex, ex.d_h, db.ffn_down, ex.d_ffn_a, n, n_ff, cb, sb.ffn_down.dtype, barrier = true); perr != .None { return perr }
		if verr := lfm3a_vk_vec_add(ex, ex.d_x, ex.d_h, ex.d_x, cb*n); verr != .None { return verr }
	}

	if nerr := lfm3a_vk_norm(ex, lfm3a_vk_range(ex.d_x), lfm3a_vk_range(ex.output_norm),
		lfm3a_vk_range(ex.d_x), cb, n, d.eps); nerr != .None { return nerr }
	for i in 0 ..< cb {
		if herr := lfm3a_vk_depth_head_row(ex, i); herr != .None { return herr }
	}
	vk.cmd_barrier_compute(&ex.command)
	if d.embd.dtype == .Q8_0 {
		if qerr := lfm3a_vk_quant_act(ex, ex.d_x, cb*n); qerr != .None { return qerr }
	}
	for i in 0 ..< cb {
		if lerr := lfm3a_vk_depth_logits_row(ex, i); lerr != .None { return lerr }
	}
	vk.cmd_barrier_compute(&ex.command)
	ink_vk_cmd_barrier(&ex.command)
	if len(selected) == 0 {
		ink_vk_cmd_copy(&ex.command, ex.d_logits_host, ex.d_logits, cb*d.n_vocab)
	} else {
		for codebook, slot in selected {
			ink_vk_cmd_copy(&ex.command, ex.d_logits_host, ex.d_logits, d.n_vocab,
				slot*d.n_vocab, codebook*d.n_vocab)
		}
	}
	return lfm3a_vk_submit(ex)
}

// lfm3a_vk_depth_logits runs one teacher-forced depthformer pass and copies
// all `n_cb * n_vocab` logits (codebook-major) to `logits`.
lfm3a_vk_depth_logits :: proc(
	ex: ^LFM3A_Vk_Engine,
	hidden: []f32,
	codes: []i32,
	logits: []f32,
) -> vk.Vk_Error {
	if ex == nil || ex.depth == nil || !ex.ready {
		return .Device_Unsupported
	}
	count := ex.depth.n_cb*ex.depth.n_vocab
	if len(logits) != count {
		return .Invalid_Buffer_Size
	}
	if err := lfm3a_vk_depth_pass_submit(ex, hidden, codes); err != .None {
		return err
	}
	src := slice.from_ptr((^f32)(ex.d_logits_host.mapped), count)
	copy(logits, src)
	return .None
}

// lfm3a_vk_depth_sample_frame samples one MaskGIT frame on the depthformer
// device path. The reveal order, repetition penalty, random draws, EOS rule and
// feedback sum are the CPU path's exact rules; only the three logits passes run
// on device.
lfm3a_vk_depth_sample_frame :: proc(
	ex: ^LFM3A_Vk_Engine,
	rng: ^mmproj.MT19937,
	sampling: mmproj.LFM3A_Depth_Sampling,
	hidden: []f32,
	hist: []i32,
	codes: []i32,
	feedback: []f32,
	feedback_on_eos := false,
) -> (is_eos: bool, err: vk.Vk_Error) {
	if ex == nil || !ex.ready || rng == nil || ex.depth == nil ||
	   len(codes) != ex.depth.n_cb || len(hist)%ex.depth.n_cb != 0 {
		return false, .Invalid_Buffer_Size
	}
	d := ex.depth
	order: [mmproj.LFM3A_DEPTH_CODEBOOKS]int
	for i in 0 ..< len(order) {
		order[i] = i
	}
	mmproj.mt19937_shuffle(rng, order[:])
	slice.fill(codes, -1)
	// Each pass samples four codebooks. Only those four logits rows are copied
	// back to the host staging buffer, packed at slots 0 ..< 4.
	logits := slice.from_ptr((^f32)(ex.d_logits_host.mapped), d.n_cb*d.n_vocab)
	k := 0
	for n_pick in mmproj.LFM3A_DEPTH_SCHEDULE {
		selected := order[k:][:n_pick]
		if perr := lfm3a_vk_depth_pass_submit(ex, hidden, codes, selected); perr != .None {
			return false, perr
		}
		for i, slot in selected {
			l := logits[slot*d.n_vocab:][:d.n_vocab]
			mmproj.lfm3a_depth_rep_penalty(l, hist, d.n_cb, i,
				sampling.penalty_repeat, sampling.penalty_last_n)
			codes[i] = mmproj.lfm3a_depth_sample(rng, l, sampling.temp, sampling.top_k)
		}
		k += n_pick
	}
	eos := mmproj.lfm3a_depth_eos(d)
	is_eos = slice.contains(codes, eos)
	if is_eos {
		slice.fill(codes, eos)
		if !feedback_on_eos {
			return true, .None
		}
	}
	if feedback != nil {
		if ferr := mmproj.lfm3a_depth_feedback(d, codes, feedback); ferr != mmproj.Error.None {
			return is_eos, .Device_Unsupported
		}
	}
	return is_eos, .None
}

// ---------------------------------------------------------------------------
// Codec execution
// ---------------------------------------------------------------------------

@(private)
lfm3a_vk_codec_prelude :: proc(ex: ^LFM3A_Vk_Engine, codes: []i32, n_frames: int) -> vk.Vk_Error {
	w := &ex.projector.lfm3a_codec
	n := mmproj.LFM3A_CODEC_EMBD
	if n_frames <= 0 || len(codes) != n_frames*mmproj.LFM3A_CODEC_CODEBOOKS || n_frames > ex.codec_frames_capacity {
		return .Invalid_Buffer_Size
	}
	for code, index in codes {
		if code < 0 || int(code) >= mmproj.FSQ_N_CODES {
			return .Invalid_Buffer_Size
		}
		dst := ex.codec_q[index*mmproj.FSQ_LEVELS:][:mmproj.FSQ_LEVELS]
		src := w.fsq_codebook[int(code)*mmproj.FSQ_LEVELS:][:mmproj.FSQ_LEVELS]
		copy(dst, src)
	}
	q_count := n_frames*mmproj.LFM3A_CODEC_CODEBOOKS*mmproj.FSQ_LEVELS
	z_count := n_frames*256
	proj_count := n_frames*n
	if cpu.mat_mul(ex.codec_z[:z_count], w.quant_out, ex.codec_q[:q_count], n_frames, &ex.codec_scratch) != .None {
		return .Device_Unsupported
	}
	for frame in 0 ..< n_frames {
		row := ex.codec_z[frame*256:][:256]
		cpu.vec_add(row, row, w.quant_out_b[:256])
	}
	if cpu.mat_mul(ex.codec_proj[:proj_count], w.in_proj, ex.codec_z[:z_count], n_frames, &ex.codec_scratch) != .None {
		return .Device_Unsupported
	}
	for frame in 0 ..< n_frames {
		row := ex.codec_proj[frame*n:][:n]
		cpu.vec_add(row, row, w.in_proj_b[:n])
	}
	stage := slice.from_ptr((^f32)(ex.c_input_stage.mapped), ex.codec_tokens_capacity*n)
	for frame in 0 ..< n_frames {
		src := ex.codec_proj[frame*n:][:n]
		for t in 0 ..< mmproj.LFM3A_CODEC_FRAME_STACK {
			copy(stage[(frame*mmproj.LFM3A_CODEC_FRAME_STACK + t)*n:][:n], src)
		}
	}
	return .None
}

// lfm3a_vk_codec_submit decodes one chunk of at most
// `LFM3A_VK_CODEC_CHUNK_FRAMES` frames through all eight blocks in a single
// submission, carrying ShortConv history and attention K/V state at `c_pos`.
@(private)
lfm3a_vk_codec_submit :: proc(ex: ^LFM3A_Vk_Engine, codes: []i32, polar_out: []f32) -> (err: vk.Vk_Error) {
	w := &ex.projector.lfm3a_codec
	n := mmproj.LFM3A_CODEC_EMBD
	n_ff := mmproj.LFM3A_CODEC_FF
	n_head := mmproj.LFM3A_CODEC_N_HEAD
	n_head_kv := mmproj.LFM3A_CODEC_N_HEAD_KV
	head_dim := mmproj.LFM3A_CODEC_HEAD_DIM
	kv_dim := mmproj.LFM3A_CODEC_KV_DIM
	frames := len(codes)/mmproj.LFM3A_CODEC_CODEBOOKS
	tokens := frames*mmproj.LFM3A_CODEC_FRAME_STACK
	if ex.c_pos < 0 || ex.c_pos + tokens > LFM3A_VK_CODEC_MAX_POS {
		return .Buffer_Too_Small
	}
	if prelude_err := lfm3a_vk_codec_prelude(ex, codes, frames); prelude_err != .None {
		return prelude_err
	}
	lfm3a_vk_begin(ex) or_return
	defer if err != .None {
		vk.cmd_abandon_reuse(&ex.command)
	}

	// Upload the chunk input into the device activation buffer.
	ink_vk_cmd_copy(&ex.command, ex.c_x, ex.c_input_stage, tokens*n)
	ink_vk_cmd_barrier(&ex.command)

	base_pos := ex.c_pos
	for &sb, il in w.blocks {
		db := &ex.codec_blocks[il]
		if nerr := lfm3a_vk_norm(ex, lfm3a_vk_range(ex.c_x), lfm3a_vk_range(db.ln1),
			lfm3a_vk_range(ex.c_h), tokens, n, mmproj.LFM3A_CODEC_EPS); nerr != .None { return nerr }
		if db.is_conv {
			if sb.conv_pw1.dtype == .Q8_0 {
				if qerr := lfm3a_vk_quant_act(ex, ex.c_h, tokens*n); qerr != .None { return qerr }
			}
			if perr := lfm3a_vk_project(ex, ex.c_bcx, db.conv_pw1, ex.c_h, 3*n, n, tokens, sb.conv_pw1.dtype, barrier = true); perr != .None { return perr }
			state_off := u64(il*(mmproj.LFM3A_CODEC_L_CACHE - 1)*n)*size_of(f32)
			state_bytes := u64((mmproj.LFM3A_CODEC_L_CACHE - 1)*n)*size_of(f32)
			if cerr := lfm3a_vk_shortconv(ex, ex.c_bcx,
				lfm3a_vk_range(ex.c_conv_state, state_off, state_bytes), db.conv_dw,
				ex.c_mix, tokens, n, mmproj.LFM3A_CODEC_L_CACHE); cerr != .None { return cerr }
			if sb.conv_pw2.dtype == .Q8_0 {
				if qerr := lfm3a_vk_quant_act(ex, ex.c_mix, tokens*n); qerr != .None { return qerr }
			}
			if perr := lfm3a_vk_project(ex, ex.c_h, db.conv_pw2, ex.c_mix, n, n, tokens, sb.conv_pw2.dtype, barrier = true); perr != .None { return perr }
		} else {
			if sb.attn_q.dtype == .Q8_0 && sb.attn_k.dtype == .Q8_0 && sb.attn_v.dtype == .Q8_0 && sb.attn_gate.dtype == .Q8_0 {
				if qerr := lfm3a_vk_quant_act(ex, ex.c_h, tokens*n); qerr != .None { return qerr }
			}
			if perr := lfm3a_vk_project(ex, ex.c_q, db.attn_q, ex.c_h, n, n, tokens, sb.attn_q.dtype, barrier = false); perr != .None { return perr }
			if perr := lfm3a_vk_project(ex, ex.c_k, db.attn_k, ex.c_h, kv_dim, n, tokens, sb.attn_k.dtype, barrier = false); perr != .None { return perr }
			if perr := lfm3a_vk_project(ex, ex.c_v, db.attn_v, ex.c_h, kv_dim, n, tokens, sb.attn_v.dtype, barrier = false); perr != .None { return perr }
			if perr := lfm3a_vk_project(ex, ex.c_gate_logits, db.attn_gate, ex.c_h, n_head, n, tokens, sb.attn_gate.dtype, barrier = true); perr != .None { return perr }
			if qerr := lfm3a_vk_qk_rope(ex, ex.c_q, ex.c_k, ex.c_v, db.q_norm, db.k_norm,
				ex.c_k_cache[il], ex.c_v_cache[il], tokens, n_head, n_head_kv, head_dim, head_dim,
				base_pos, mmproj.LFM3A_CODEC_EPS, 1e6); qerr != .None { return qerr }
			if aerr := lfm3a_vk_attn_prefill(ex, ex.c_q, ex.c_mix, ex.c_k_cache[il], ex.c_v_cache[il],
				ex.c_gate_logits, tokens, n_head, n_head_kv, head_dim, base_pos,
				mmproj.LFM3A_CODEC_SWA, true); aerr != .None { return aerr }
			if sb.attn_out.dtype == .Q8_0 {
				if qerr := lfm3a_vk_quant_act(ex, ex.c_mix, tokens*n); qerr != .None { return qerr }
			}
			if perr := lfm3a_vk_project(ex, ex.c_h, db.attn_out, ex.c_mix, n, n, tokens, sb.attn_out.dtype, barrier = true); perr != .None { return perr }
		}
		if nerr := lfm3a_vk_norm(ex, lfm3a_vk_range(ex.c_h), lfm3a_vk_range(db.attn_post_norm),
			lfm3a_vk_range(ex.c_h), tokens, n, mmproj.LFM3A_CODEC_EPS); nerr != .None { return nerr }
		if verr := lfm3a_vk_vec_add(ex, ex.c_x, ex.c_h, ex.c_x, tokens*n); verr != .None { return verr }
		if nerr := lfm3a_vk_norm(ex, lfm3a_vk_range(ex.c_x), lfm3a_vk_range(db.ln2),
			lfm3a_vk_range(ex.c_h), tokens, n, mmproj.LFM3A_CODEC_EPS); nerr != .None { return nerr }
		if sb.ffn_gate.dtype == .Q8_0 && sb.ffn_up.dtype == .Q8_0 {
			if qerr := lfm3a_vk_quant_act(ex, ex.c_h, tokens*n); qerr != .None { return qerr }
		}
		if perr := lfm3a_vk_project(ex, ex.c_gate, db.ffn_gate, ex.c_h, n_ff, n, tokens, sb.ffn_gate.dtype, barrier = false); perr != .None { return perr }
		if perr := lfm3a_vk_project(ex, ex.c_up, db.ffn_up, ex.c_h, n_ff, n, tokens, sb.ffn_up.dtype, barrier = true); perr != .None { return perr }
		if serr := lfm3a_vk_swiglu(ex, ex.c_gate, ex.c_up, ex.c_gate, tokens*n_ff); serr != .None { return serr }
		if sb.ffn_down.dtype == .Q8_0 {
			if qerr := lfm3a_vk_quant_act(ex, ex.c_gate, tokens*n_ff); qerr != .None { return qerr }
		}
		if perr := lfm3a_vk_project(ex, ex.c_h, db.ffn_down, ex.c_gate, n, n_ff, tokens, sb.ffn_down.dtype, barrier = true); perr != .None { return perr }
		if nerr := lfm3a_vk_norm(ex, lfm3a_vk_range(ex.c_h), lfm3a_vk_range(db.ffn_post_norm),
			lfm3a_vk_range(ex.c_h), tokens, n, mmproj.LFM3A_CODEC_EPS); nerr != .None { return nerr }
		if verr := lfm3a_vk_vec_add(ex, ex.c_x, ex.c_h, ex.c_x, tokens*n); verr != .None { return verr }
	}
	if nerr := lfm3a_vk_norm(ex, lfm3a_vk_range(ex.c_x), lfm3a_vk_range(ex.output_norm_codec),
		lfm3a_vk_range(ex.c_x), tokens, n, mmproj.LFM3A_CODEC_EPS); nerr != .None { return nerr }
	if w.out_proj.dtype == .Q8_0 {
		if qerr := lfm3a_vk_quant_act(ex, ex.c_x, tokens*n); qerr != .None { return qerr }
	}
	if perr := lfm3a_vk_project(ex, ex.c_polar, ex.out_proj, ex.c_x,
		2*mmproj.ISTFT_BINS, n, tokens, w.out_proj.dtype, barrier = true); perr != .None { return perr }
	ink_vk_cmd_barrier(&ex.command)
	ink_vk_cmd_copy(&ex.command, ex.c_polar_host, ex.c_polar, tokens*2*mmproj.ISTFT_BINS)
	if serr := lfm3a_vk_submit(ex); serr != .None {
		return serr
	}
	// The codec's out_proj bias is added on the host copy out, preserving the
	// CPU `row += bias` order. The host reads only this chunk's polar frames.
	src := slice.from_ptr((^f32)(ex.c_polar_host.mapped), tokens*2*mmproj.ISTFT_BINS)
	for t in 0 ..< tokens {
		row := src[t*2*mmproj.ISTFT_BINS:][:2*mmproj.ISTFT_BINS]
		dst := polar_out[t*2*mmproj.ISTFT_BINS:][:2*mmproj.ISTFT_BINS]
		copy(dst, row)
		cpu.vec_add(dst, dst, w.out_proj_b[:2*mmproj.ISTFT_BINS])
	}
	ex.c_pos += tokens
	return .None
}

// lfm3a_vk_codec_reset clears the codec stream state (ShortConv history and
// attention position counter) for a new utterance.
lfm3a_vk_codec_reset :: proc(ex: ^LFM3A_Vk_Engine) -> vk.Vk_Error {
	if ex == nil || !ex.ready {
		return .Device_Unsupported
	}
	if ex.resources.in_flight {
		ink_vk_wait_labeled(ex.ctx, &ex.resources, "lfm3a") or_return
	}
	ex.c_pos = 0
	return vk.zero_buffer(ex.ctx, ex.c_conv_state)
}

// lfm3a_vk_codec_chunk decodes `codes` (frame-major, 12 FSQ codes per frame)
// through the GPU codec, carrying stream state from earlier chunks, and writes
// the frame-major polar STFT output to `polar_out` (`n_frames*6*2*ISTFT_BINS`
// floats). `polar_out` is the caller's slice; no allocation occurs.
lfm3a_vk_codec_chunk :: proc(ex: ^LFM3A_Vk_Engine, codes: []i32, polar_out: []f32) -> vk.Vk_Error {
	if ex == nil || ex.projector == nil || !ex.ready || len(codes) == 0 ||
	   len(codes)%mmproj.LFM3A_CODEC_CODEBOOKS != 0 {
		return .Invalid_Buffer_Size
	}
	frames := len(codes)/mmproj.LFM3A_CODEC_CODEBOOKS
	per_frame_polar := mmproj.LFM3A_CODEC_FRAME_STACK*2*mmproj.ISTFT_BINS
	if len(polar_out) != frames*per_frame_polar {
		return .Invalid_Buffer_Size
	}
	for offset := 0; offset < frames; {
		count := min(ex.codec_frames_capacity, frames - offset)
		code_slice := codes[offset*mmproj.LFM3A_CODEC_CODEBOOKS:][:count*mmproj.LFM3A_CODEC_CODEBOOKS]
		polar_slice := polar_out[offset*per_frame_polar:][:count*per_frame_polar]
		if err := lfm3a_vk_codec_submit(ex, code_slice, polar_slice); err != .None {
			return err
		}
		offset += count
	}
	return .None
}

// lfm3a_vk_codec_polar resets the codec state and decodes `codes` to
// frame-major polar STFT frames owned by `allocator`.
lfm3a_vk_codec_polar :: proc(
	ex: ^LFM3A_Vk_Engine,
	codes: []i32,
	allocator := context.allocator,
) -> (polar: []f32, err: vk.Vk_Error) {
	if ex == nil || ex.projector == nil || !ex.ready || len(codes) == 0 ||
	   len(codes)%mmproj.LFM3A_CODEC_CODEBOOKS != 0 {
		return nil, .Invalid_Buffer_Size
	}
	frames := len(codes)/mmproj.LFM3A_CODEC_CODEBOOKS
	count := frames*mmproj.LFM3A_CODEC_FRAME_STACK*2*mmproj.ISTFT_BINS
	result, alloc_err := make([]f32, count, allocator)
	if alloc_err != nil {
		return nil, .Memory_Allocate_Failed
	}
	if rerr := lfm3a_vk_codec_reset(ex); rerr != .None {
		delete(result, allocator)
		return nil, rerr
	}
	if derr := lfm3a_vk_codec_chunk(ex, codes, result); derr != .None {
		delete(result, allocator)
		return nil, derr
	}
	return result, .None
}
