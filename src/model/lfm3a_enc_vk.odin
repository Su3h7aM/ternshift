package model

import "core:math"
import "core:mem"
import "core:slice"
import cpu "../cpu"
import mmproj "../mmproj"
import quant "../quant"
import tensor "../tensor"
import vk "../vk"
import vulkan "vendor:vulkan"

// LFM3-Audio input encoder on Vulkan, attached to an `LFM3_Vk_Executor` so its
// projected 2048-wide rows stay in device memory and feed the LLM prefill's
// multimodal overlay without a host round trip. The downsampler's 3x3 stages
// use the shared `conv2d` kernel, its 1x1 stages the existing F32 GEMM, and the
// 17-layer LFM stack reuses the LFM3 norm/residual/ShortConv/QK-norm+RoPE/GQA
// prefill/SwiGLU/GEMM kernels parameterized by width (768, 8 Q / 4 KV heads,
// head dim 96, window 32).

LFM3A_VK_MAX_FRAMES :: 3000
LFM3A_VK_MAX_T1 :: (LFM3A_VK_MAX_FRAMES + 1)/2
LFM3A_VK_MAX_T2 :: (LFM3A_VK_MAX_FRAMES + 3)/4
LFM3A_VK_MAX_T3 :: (LFM3A_VK_MAX_FRAMES + 7)/8
// Rounded up to the GEMM tile so tail reads stay inside the activation arena.
LFM3A_VK_MAX_ROWS :: (LFM3A_VK_MAX_T3 + 63)/64*64
LFM3A_VK_CONV_CH :: 256
// Audio attention cache: a power-of-two ring large enough for a full
// downsampler chunk plus the 32-row sliding window, so chunked encoding can
// carry its KV history across pieces.
LFM3A_VK_KV_ROWS :: 512
LFM3A_VK_KV_RING_MASK :: u32(LFM3A_VK_KV_ROWS - 1)
// Minimum device output rows for the projected encoder rows (2048 rows is
// enough for 12 minutes of audio, or any context that fits typical sessions).
LFM3A_VK_MIN_EMB_ROWS :: 2048

@(private)
A_Tensor :: struct {
	offset: u64,
	bytes:  u64,
	rows:   int,
	cols:   int,
	dtype:  tensor.DType,
}

@(private)
LFM3A_Vk_Transpose_Params :: struct #packed {
	batch: u32,
	rows:  u32,
	cols:  u32,
}

#assert(size_of(LFM3A_Vk_Transpose_Params) == 12)

@(private)
LFM3A_Vk_Pipelines :: struct {
	conv2d:       vk.Compute_Pipeline,
	elementwise:  vk.Compute_Pipeline,
	layernorm:    vk.Compute_Pipeline,
	transpose:    vk.Compute_Pipeline,
	qk_norm:      vk.Compute_Pipeline,
	attn_prefill: vk.Compute_Pipeline,
}

@(private)
LFM3A_Vk_Block :: struct {
	is_conv:     bool,
	ln1:         A_Tensor,
	ln2:         A_Tensor,
	conv_pw1:    A_Tensor,
	conv_pw2:    A_Tensor,
	conv_dw:     A_Tensor,
	attn_q:      A_Tensor,
	attn_k:      A_Tensor,
	attn_v:      A_Tensor,
	attn_out:    A_Tensor,
	q_norm:      A_Tensor,
	k_norm:      A_Tensor,
	ffn_gate:    A_Tensor,
	ffn_up:      A_Tensor,
	ffn_down:    A_Tensor,
	conv_state:  u64,
	k_cache:     A_Tensor,
	v_cache:     A_Tensor,
	n_head_kv:   int,
	ds_ln1:      vulkan.DescriptorSet,
	ds_res_mid:  vulkan.DescriptorSet,
	ds_res_tail: vulkan.DescriptorSet,
	ds_in_proj:  vulkan.DescriptorSet,
	ds_conv:     vulkan.DescriptorSet,
	ds_out_proj: vulkan.DescriptorSet,
	ds_q:        vulkan.DescriptorSet,
	ds_k:        vulkan.DescriptorSet,
	ds_v:        vulkan.DescriptorSet,
	ds_qk:       vulkan.DescriptorSet,
	ds_attn:     vulkan.DescriptorSet,
	ds_attn_out: vulkan.DescriptorSet,
	ds_gate:     vulkan.DescriptorSet,
	ds_up:       vulkan.DescriptorSet,
	ds_swiglu:   vulkan.DescriptorSet,
	ds_down:     vulkan.DescriptorSet,
}

// LFM3A_Vk_State is the device encoder attached to `LFM3_Vk_Executor`.
@(private)
LFM3A_Vk_State :: struct {
	ready:        bool,
	n_layer:      int,
	n_embd:       int,
	n_ff:         int,
	n_head:       int,
	n_head_kv:    int,
	head_dim:     int,
	kv_dim:       int,
	window_size:  int,
	eps:          f32,
	l_cache:      int,
	ch:           int,
	hidden:       int,
	proj_dim:     int,
	proj_eps:     f32,
	n_rows:       int,
	emb_rows:     int,

	weight_buffer: vk.Buffer,
	act_buffer:    vk.Buffer,
	state_buffer:  vk.Buffer,
	conv_buffer:   vk.Buffer,
	mel_buffer:    vk.Buffer,
	emb_buffer:    vk.Buffer,
	weight_bytes:  u64,
	act_bytes:     u64,
	state_bytes:   u64,
	conv_bytes:    u64,
	mel_bytes:     u64,
	emb_bytes:     u64,

	blocks: []LFM3A_Vk_Block,
	pipes:  LFM3A_Vk_Pipelines,

	conv_w: [7]A_Tensor,
	conv_b: [7]A_Tensor,
	pre_out:   A_Tensor,
	pre_out_b: A_Tensor,
	post_ln:   A_Tensor,
	mm0_w:     A_Tensor,
	mm0_b:     A_Tensor,
	mm1:       A_Tensor,
	mm1_b:     A_Tensor,
	mm3:       A_Tensor,
	mm3_b:     A_Tensor,

	// Activation arena views (offsets in act_buffer).
	s0, d1, s1, d2, s2, flat: A_Tensor,
	mel_t:                    A_Tensor,
	x, x_tmp, h, m, h2, m2:  A_Tensor,
	q, k, v, attn_out:       A_Tensor,
	bcx, gate, up, buf, mid: A_Tensor,

	// Host-visible streaming states in conv_buffer.
	left0, left1, left2: A_Tensor,

	ds_conv0, ds_silu0, ds_conv2, ds_gemm3, ds_bias3: vulkan.DescriptorSet,
	ds_conv5, ds_gemm6, ds_bias6, ds_transpose:       vulkan.DescriptorSet,
	ds_transpose_mel:                                 vulkan.DescriptorSet,
	ds_pre_out, ds_bias_pre:                          vulkan.DescriptorSet,
	ds_post_ln, ds_proj_ln, ds_mm1, ds_mm1_bias:      vulkan.DescriptorSet,
	ds_mm3, ds_mm3_bias:                              vulkan.DescriptorSet,
}

@(private)
lfm3a_vk_ws :: proc(a: ^LFM3A_Vk_State, t: A_Tensor) -> vk.Buffer_Range {
	return {buffer = &a.weight_buffer, offset = t.offset, size = max(t.bytes, 4)}
}

@(private)
lfm3a_vk_as :: proc(a: ^LFM3A_Vk_State, t: A_Tensor) -> vk.Buffer_Range {
	return {buffer = &a.act_buffer, offset = t.offset, size = max(t.bytes, 4)}
}

@(private)
lfm3a_vk_ss :: proc(a: ^LFM3A_Vk_State, offset, size: u64) -> vk.Buffer_Range {
	return {buffer = &a.state_buffer, offset = offset, size = max(size, 4)}
}

@(private)
lfm3a_vk_cs :: proc(a: ^LFM3A_Vk_State, offset, size: u64) -> vk.Buffer_Range {
	return {buffer = &a.conv_buffer, offset = offset, size = max(size, 4)}
}

@(private)
lfm3a_vk_ms :: proc(a: ^LFM3A_Vk_State) -> vk.Buffer_Range {
	return {buffer = &a.mel_buffer, offset = 0, size = a.mel_bytes}
}

@(private)
lfm3a_vk_es :: proc(a: ^LFM3A_Vk_State, offset: u64 = 0) -> vk.Buffer_Range {
	return {buffer = &a.emb_buffer, offset = offset, size = max(a.emb_bytes - offset, u64(4))}
}

@(private)
lfm3a_vk_make_set :: proc(
	ex: ^LFM3_Vk_Executor,
	pipeline: ^vk.Compute_Pipeline,
	parts: []vk.Buffer_Range,
	out: ^vulkan.DescriptorSet,
) -> LFM3_Vk_Error {
	set, err := lfm3_vk_make_set(ex, pipeline, parts)
	if err != .None {
		return err
	}
	out^ = set
	return .None
}

@(private)
lfm3a_vk_weight_slot :: proc(
	slots: ^[dynamic]Tensor_Slot,
	cursor: ^u64,
	data: []u8,
	rows, cols: int,
	dtype: tensor.DType,
	out: ^A_Tensor,
) {
	if len(data) == 0 {
		return
	}
	gpu: Gpu_Tensor
	lfm3_vk_assign_slot(slots, cursor, data, rows, cols, dtype, &gpu, false)
	out^ = A_Tensor{offset = gpu.offset, bytes = gpu.bytes, rows = gpu.rows, cols = gpu.cols, dtype = gpu.dtype}
}

@(private)
lfm3a_vk_assign_vec :: proc(
	slots: ^[dynamic]Tensor_Slot,
	cursor: ^u64,
	data: []f32,
	out: ^A_Tensor,
) {
	if len(data) == 0 {
		return
	}
	lfm3a_vk_weight_slot(slots, cursor, slice.to_bytes(data), 1, len(data), .F32, out)
}

@(private)
LFM3A_Mat :: struct {
	data:  []u8,
	dtype: tensor.DType,
	rows:  int,
	cols:  int,
}

@(private)
lfm3a_vk_mat :: proc(
	slots: ^[dynamic]Tensor_Slot,
	cursor: ^u64,
	m: LFM3A_Mat,
	out: ^A_Tensor,
) -> bool {
	if m.rows <= 0 || m.cols <= 0 || len(m.data) == 0 {
		return false
	}
	lfm3a_vk_weight_slot(slots, cursor, m.data, m.rows, m.cols, m.dtype, out)
	return true
}

@(private)
lfm3a_vk_upload_slot :: proc(
	ctx: ^vk.Compute_Context,
	target: ^vk.Buffer,
	staging: ^vk.Buffer,
	slot: Tensor_Slot,
) -> bool {
	if len(slot.data) == 0 {
		return true
	}
	if staging.mapped == nil {
		return false
	}
	if slot.dtype == .Q8_0 {
		_, ok := quant.q8_0_gpu_byte_size(len(slot.data))
		if !ok {
			return false
		}
		per_chunk := int(staging.size) / quant.Q8_0_GPU_BLOCK_BYTES
		if per_chunk <= 0 {
			return false
		}
		blocks := len(slot.data) / size_of(quant.Block_Q8_0)
		raw_stride := size_of(quant.Block_Q8_0)
		for first := 0; first < blocks; first += per_chunk {
			count := min(per_chunk, blocks - first)
			src := slot.data[first * raw_stride:(first + count) * raw_stride]
			dst := slice.from_ptr((^u8)(staging.mapped), count * quant.Q8_0_GPU_BLOCK_BYTES)
			if !quant.repack_q8_0_for_gpu_into(dst, src) {
				return false
			}
			if vk.copy_buffer(ctx, target, staging, u64(count * quant.Q8_0_GPU_BLOCK_BYTES),
				slot.offset + u64(first * quant.Q8_0_GPU_BLOCK_BYTES), 0) != .None {
				return false
			}
		}
		return true
	}
	src := slot.data
	written := u64(0)
	for len(src) > 0 {
		size := min(len(src), int(staging.size))
		mem.copy(staging.mapped, raw_data(src), size)
		if vk.copy_buffer(ctx, target, staging, u64(size), slot.offset + written, 0) != .None {
			return false
		}
		src = src[size:]
		written += u64(size)
	}
	return true
}

@(private)
lfm3a_vk_load_pipe :: proc(
	ex: ^LFM3_Vk_Executor,
	name: string,
	bindings: int,
	push_size: u32,
	out: ^vk.Compute_Pipeline,
) -> LFM3_Vk_Error {
	return lfm3_vk_load_pipeline(ex, name, bindings, push_size, out)
}

@(private)
lfm3a_vk_create_pipelines :: proc(ex: ^LFM3_Vk_Executor, a: ^LFM3A_Vk_State) -> LFM3_Vk_Error {
	lfm3a_vk_load_pipe(ex, "conv2d.spv", 5, size_of(Conv2d_Vk_Params), &a.pipes.conv2d) or_return
	lfm3a_vk_load_pipe(ex, "elementwise.spv", 3, size_of(Elementwise_Vk_Params), &a.pipes.elementwise) or_return
	lfm3a_vk_load_pipe(ex, "layernorm.spv", 4, size_of(Layernorm_Vk_Params), &a.pipes.layernorm) or_return
	lfm3a_vk_load_pipe(ex, "transpose2d.spv", 2, size_of(LFM3A_Vk_Transpose_Params), &a.pipes.transpose) or_return
	lfm3a_vk_load_pipe(ex, "qk_norm_rope.spv", 8, size_of(Lfm3_Vk_Qk_Params), &a.pipes.qk_norm) or_return
	lfm3a_vk_load_pipe(ex, "attn_gqa_prefill.spv", 5, size_of(Lfm3_Vk_Attn_Params), &a.pipes.attn_prefill) or_return
	return .None
}

@(private)
lfm3a_vk_load_gemm_pipelines :: proc(ex: ^LFM3_Vk_Executor, used: ^[tensor.DType]bool) -> LFM3_Vk_Error {
	for is_used, dtype in used {
		if !is_used {
			continue
		}
		kernel, supported := lfm3_vk_kernel(dtype)
		if !supported {
			return .Unsupported_Quant
		}
		if ex.pipes.gemm[kernel].pipeline != 0 {
			continue
		}
		name_buf: [96]u8
		suffix := dtype == .Q4_K || dtype == .Q5_K ? "_reuse_header" : ""
		name := lfm3_vk_shader_name(name_buf[:], "gemm", dtype, suffix)
		err := lfm3a_vk_load_pipe(ex, name, 3, size_of(vk.Gemm_Params), &ex.pipes.gemm[kernel])
		if err == .Shader_Missing {
			return .Unsupported_Quant
		}
		if err != .None {
			return err
		}
	}
	return .None
}

@(private)
lfm3a_vk_gemm_pipe :: proc(ex: ^LFM3_Vk_Executor, dtype: tensor.DType) -> (pipeline: ^vk.Compute_Pipeline, err: LFM3_Vk_Error) {
	kernel, supported := lfm3_vk_kernel(dtype)
	if !supported {
		return nil, .Unsupported_Quant
	}
	pipeline = lfm3_vk_gemm_pipeline(ex, kernel)
	if pipeline == nil || pipeline.pipeline == 0 {
		return nil, .Unsupported_Quant
	}
	return pipeline, .None
}

@(private)
lfm3a_vk_alloc_act :: proc(cursor: ^u64, rows, cols: int) -> A_Tensor {
	bytes := u64(rows) * u64(cols) * u64(size_of(f32))
	cursor^ = lfm3_vk_align_up(cursor^, 256)
	offset := cursor^
	cursor^ += lfm3_vk_align_up(bytes, 256)
	return A_Tensor{offset = offset, bytes = bytes, rows = rows, cols = cols, dtype = .F32}
}

@(private)
lfm3a_vk_conv_params :: proc(
	in_h, in_w, cin, cout, groups, kh, kw, stride_h, stride_w, pad_top, pad_left, out_h, out_w: int,
) -> Conv2d_Vk_Params {
	return {
		in_h     = u32(in_h),
		in_w     = u32(in_w),
		cin      = u32(cin),
		cout     = u32(cout),
		groups   = u32(groups),
		kh       = u32(kh),
		kw       = u32(kw),
		stride_h = u32(stride_h),
		stride_w = u32(stride_w),
		pad_top  = u32(pad_top),
		pad_left = u32(pad_left),
		out_h            = u32(out_h),
		out_w            = u32(out_w),
		has_prev         = 1,
		has_bias         = 1,
		weight_col_major = 0,
	}
}

@(private)
lfm3a_vk_matmul :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	weight: A_Tensor,
	tokens: int,
) -> LFM3_Vk_Error {
	pipeline := lfm3a_vk_gemm_pipe(ex, weight.dtype) or_return
	params := vk.Gemm_Params{rows = u32(weight.rows), cols = u32(weight.cols), tokens = u32(tokens)}
	gx, gy := lfm3_vk_gemm_groups(weight.rows, tokens)
	vk.cmd_bind_pipeline(command, pipeline)
	lfm3_vk_bind_set(command, set)
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	vk.cmd_dispatch(command, gx, gy, read_bytes = u64(gy) * weight.bytes)
	return .None
}

@(private)
lfm3a_vk_dispatch_conv :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	params: Conv2d_Vk_Params,
) {
	local := params
	vk.cmd_bind_pipeline(command, &ex.audio.pipes.conv2d)
	lfm3_vk_bind_set(command, set)
	vk.cmd_push_constants(command, &ex.audio.pipes.conv2d, &local, size_of(local))
	total := local.out_h * local.out_w * local.cout
	vk.cmd_dispatch(command, (total + 63)/64)
}

@(private)
lfm3a_vk_dispatch_elem :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	params: Elementwise_Vk_Params,
) {
	local := params
	vk.cmd_bind_pipeline(command, &ex.audio.pipes.elementwise)
	lfm3_vk_bind_set(command, set)
	vk.cmd_push_constants(command, &ex.audio.pipes.elementwise, &local, size_of(local))
	vk.cmd_dispatch(command, (local.count + 255)/256)
}

@(private)
lfm3a_vk_dispatch_unary :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	op: Elementwise_Op,
	count: int,
) {
	lfm3a_vk_dispatch_elem(ex, command, set, Elementwise_Vk_Params{
		count = u32(count), op = u32(op),
	})
}

@(private)
lfm3a_vk_dispatch_bias :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	count, width: int,
) {
	w := u32(width)
	lfm3a_vk_dispatch_elem(ex, command, set, Elementwise_Vk_Params{
		count      = u32(count),
		width      = w,
		op         = u32(Elementwise_Op.Add),
		a_stride   = w,
		b_stride   = 0,
		out_stride = w,
	})
}

@(private)
lfm3a_vk_build_descriptors :: proc(ex: ^LFM3_Vk_Executor, a: ^LFM3A_Vk_State) -> LFM3_Vk_Error {
	emb := a.n_embd
	rms := &ex.pipes.rms_norm
	res := &ex.pipes.res_norm
	shortconv := &ex.pipes.shortconv

	// Downsampler descriptors.
	tparts_mel := [?]vk.Buffer_Range{lfm3a_vk_ms(a), lfm3a_vk_as(a, a.mel_t)}
	lfm3a_vk_make_set(ex, &a.pipes.transpose, tparts_mel[:], &a.ds_transpose_mel) or_return
	parts0 := [?]vk.Buffer_Range{
		lfm3a_vk_as(a, a.mel_t), lfm3a_vk_ws(a, a.conv_w[0]), lfm3a_vk_ws(a, a.conv_b[0]),
		lfm3a_vk_as(a, a.s0), lfm3a_vk_cs(a, a.left0.offset, a.left0.bytes),
	}
	lfm3a_vk_make_set(ex, &a.pipes.conv2d, parts0[:], &a.ds_conv0) or_return

	sparts0 := [?]vk.Buffer_Range{lfm3a_vk_as(a, a.s0), lfm3a_vk_as(a, a.s0), lfm3a_vk_as(a, a.s0)}
	lfm3a_vk_make_set(ex, &a.pipes.elementwise, sparts0[:], &a.ds_silu0) or_return

	parts2 := [?]vk.Buffer_Range{
		lfm3a_vk_as(a, a.s0), lfm3a_vk_ws(a, a.conv_w[2]), lfm3a_vk_ws(a, a.conv_b[2]),
		lfm3a_vk_as(a, a.d1), lfm3a_vk_cs(a, a.left1.offset, a.left1.bytes),
	}
	lfm3a_vk_make_set(ex, &a.pipes.conv2d, parts2[:], &a.ds_conv2) or_return

	gparts3 := [?]vk.Buffer_Range{lfm3a_vk_ws(a, a.conv_w[3]), lfm3a_vk_as(a, a.d1), lfm3a_vk_as(a, a.s1)}
	lfm3a_vk_make_set(ex, lfm3a_vk_gemm_pipe(ex, a.conv_w[3].dtype) or_return, gparts3[:], &a.ds_gemm3) or_return

	bparts3 := [?]vk.Buffer_Range{lfm3a_vk_as(a, a.s1), lfm3a_vk_ws(a, a.conv_b[3]), lfm3a_vk_as(a, a.s1)}
	lfm3a_vk_make_set(ex, &a.pipes.elementwise, bparts3[:], &a.ds_bias3) or_return

	parts5 := [?]vk.Buffer_Range{
		lfm3a_vk_as(a, a.s1), lfm3a_vk_ws(a, a.conv_w[5]), lfm3a_vk_ws(a, a.conv_b[5]),
		lfm3a_vk_as(a, a.d2), lfm3a_vk_cs(a, a.left2.offset, a.left2.bytes),
	}
	lfm3a_vk_make_set(ex, &a.pipes.conv2d, parts5[:], &a.ds_conv5) or_return

	gparts6 := [?]vk.Buffer_Range{lfm3a_vk_ws(a, a.conv_w[6]), lfm3a_vk_as(a, a.d2), lfm3a_vk_as(a, a.s2)}
	lfm3a_vk_make_set(ex, lfm3a_vk_gemm_pipe(ex, a.conv_w[6].dtype) or_return, gparts6[:], &a.ds_gemm6) or_return

	bparts6 := [?]vk.Buffer_Range{lfm3a_vk_as(a, a.s2), lfm3a_vk_ws(a, a.conv_b[6]), lfm3a_vk_as(a, a.s2)}
	lfm3a_vk_make_set(ex, &a.pipes.elementwise, bparts6[:], &a.ds_bias6) or_return

	tparts := [?]vk.Buffer_Range{lfm3a_vk_as(a, a.s2), lfm3a_vk_as(a, a.flat)}
	lfm3a_vk_make_set(ex, &a.pipes.transpose, tparts[:], &a.ds_transpose) or_return

	pparts := [?]vk.Buffer_Range{lfm3a_vk_ws(a, a.pre_out), lfm3a_vk_as(a, a.flat), lfm3a_vk_as(a, a.x)}
	lfm3a_vk_make_set(ex, lfm3a_vk_gemm_pipe(ex, a.pre_out.dtype) or_return, pparts[:], &a.ds_pre_out) or_return

	pbparts := [?]vk.Buffer_Range{lfm3a_vk_as(a, a.x), lfm3a_vk_ws(a, a.pre_out_b), lfm3a_vk_as(a, a.x)}
	lfm3a_vk_make_set(ex, &a.pipes.elementwise, pbparts[:], &a.ds_bias_pre) or_return

	// Projector.
	post_parts := [?]vk.Buffer_Range{
		lfm3a_vk_as(a, a.x), lfm3a_vk_as(a, a.x), lfm3a_vk_ws(a, a.post_ln), lfm3a_vk_as(a, a.x),
	}
	lfm3a_vk_make_set(ex, rms, post_parts[:], &a.ds_post_ln) or_return

	ln_parts := [?]vk.Buffer_Range{
		lfm3a_vk_as(a, a.x), lfm3a_vk_ws(a, a.mm0_w), lfm3a_vk_ws(a, a.mm0_b), lfm3a_vk_as(a, a.x),
	}
	lfm3a_vk_make_set(ex, &a.pipes.layernorm, ln_parts[:], &a.ds_proj_ln) or_return

	mm1_parts := [?]vk.Buffer_Range{lfm3a_vk_ws(a, a.mm1), lfm3a_vk_as(a, a.x), lfm3a_vk_as(a, a.mid)}
	lfm3a_vk_make_set(ex, lfm3a_vk_gemm_pipe(ex, a.mm1.dtype) or_return, mm1_parts[:], &a.ds_mm1) or_return

	mm1b_parts := [?]vk.Buffer_Range{lfm3a_vk_as(a, a.mid), lfm3a_vk_ws(a, a.mm1_b), lfm3a_vk_as(a, a.mid)}
	lfm3a_vk_make_set(ex, &a.pipes.elementwise, mm1b_parts[:], &a.ds_mm1_bias) or_return

	mm3_parts := [?]vk.Buffer_Range{lfm3a_vk_ws(a, a.mm3), lfm3a_vk_as(a, a.mid), lfm3a_vk_es(a)}
	lfm3a_vk_make_set(ex, lfm3a_vk_gemm_pipe(ex, a.mm3.dtype) or_return, mm3_parts[:], &a.ds_mm3) or_return

	mm3b_parts := [?]vk.Buffer_Range{lfm3a_vk_es(a), lfm3a_vk_ws(a, a.mm3_b), lfm3a_vk_es(a)}
	lfm3a_vk_make_set(ex, &a.pipes.elementwise, mm3b_parts[:], &a.ds_mm3_bias) or_return

	// LFM stack.
	for layer_index in 0 ..< a.n_layer {
		b := &a.blocks[layer_index]
		if layer_index == 0 {
			// h = rms_norm(x, ln1); later layers get h from the previous res_tail.
			ln1_parts := [?]vk.Buffer_Range{
				lfm3a_vk_as(a, a.x), lfm3a_vk_as(a, a.h), lfm3a_vk_ws(a, b.ln1), lfm3a_vk_as(a, a.h),
			}
			lfm3a_vk_make_set(ex, rms, ln1_parts[:], &b.ds_ln1) or_return
		}
		// x = m + x; h2 = rms_norm(x, ln2)
		res_mid := [?]vk.Buffer_Range{
			lfm3a_vk_as(a, a.m), lfm3a_vk_as(a, a.x), lfm3a_vk_ws(a, b.ln1),
			lfm3a_vk_ws(a, b.ln2), lfm3a_vk_as(a, a.x_tmp), lfm3a_vk_as(a, a.h2),
		}
		lfm3a_vk_make_set(ex, res, res_mid[:], &b.ds_res_mid) or_return
		// x = m2 + x; h = rms_norm(x, next ln1) unless last.
		next_ln := b.ln1
		if layer_index + 1 < a.n_layer {
			next_ln = a.blocks[layer_index + 1].ln1
		}
		res_tail := [?]vk.Buffer_Range{
			lfm3a_vk_as(a, a.m2), lfm3a_vk_as(a, a.x_tmp), lfm3a_vk_ws(a, b.ln1),
			lfm3a_vk_ws(a, next_ln), lfm3a_vk_as(a, a.x), lfm3a_vk_as(a, a.h),
		}
		lfm3a_vk_make_set(ex, res, res_tail[:], &b.ds_res_tail) or_return

		if b.is_conv {
			in_parts := [?]vk.Buffer_Range{lfm3a_vk_ws(a, b.conv_pw1), lfm3a_vk_as(a, a.h), lfm3a_vk_as(a, a.bcx)}
			lfm3a_vk_make_set(ex, lfm3a_vk_gemm_pipe(ex, b.conv_pw1.dtype) or_return, in_parts[:], &b.ds_in_proj) or_return
			conv_state_bytes := u64(a.l_cache - 1) * u64(emb) * u64(size_of(f32))
			conv_parts := [?]vk.Buffer_Range{
				lfm3a_vk_as(a, a.bcx), lfm3a_vk_cs(a, b.conv_state, conv_state_bytes),
				lfm3a_vk_ws(a, b.conv_dw), lfm3a_vk_as(a, a.q),
			}
			lfm3a_vk_make_set(ex, shortconv, conv_parts[:], &b.ds_conv) or_return
			out_parts := [?]vk.Buffer_Range{lfm3a_vk_ws(a, b.conv_pw2), lfm3a_vk_as(a, a.q), lfm3a_vk_as(a, a.m)}
			lfm3a_vk_make_set(ex, lfm3a_vk_gemm_pipe(ex, b.conv_pw2.dtype) or_return, out_parts[:], &b.ds_out_proj) or_return
		} else {
			q_parts := [?]vk.Buffer_Range{lfm3a_vk_ws(a, b.attn_q), lfm3a_vk_as(a, a.h), lfm3a_vk_as(a, a.q)}
			lfm3a_vk_make_set(ex, lfm3a_vk_gemm_pipe(ex, b.attn_q.dtype) or_return, q_parts[:], &b.ds_q) or_return
			k_parts := [?]vk.Buffer_Range{lfm3a_vk_ws(a, b.attn_k), lfm3a_vk_as(a, a.h), lfm3a_vk_as(a, a.k)}
			lfm3a_vk_make_set(ex, lfm3a_vk_gemm_pipe(ex, b.attn_k.dtype) or_return, k_parts[:], &b.ds_k) or_return
			v_parts := [?]vk.Buffer_Range{lfm3a_vk_ws(a, b.attn_v), lfm3a_vk_as(a, a.h), lfm3a_vk_as(a, a.v)}
			lfm3a_vk_make_set(ex, lfm3a_vk_gemm_pipe(ex, b.attn_v.dtype) or_return, v_parts[:], &b.ds_v) or_return

			qk_parts := [?]vk.Buffer_Range{
				lfm3a_vk_as(a, a.q), lfm3a_vk_as(a, a.k), lfm3a_vk_as(a, a.v),
				lfm3a_vk_ws(a, b.q_norm), lfm3a_vk_ws(a, b.k_norm), lfm3a_vk_as(a, a.q),
				lfm3a_vk_ss(a, b.k_cache.offset, b.k_cache.bytes), lfm3a_vk_ss(a, b.v_cache.offset, b.v_cache.bytes),
			}
			lfm3a_vk_make_set(ex, &a.pipes.qk_norm, qk_parts[:], &b.ds_qk) or_return

			attn_parts := [?]vk.Buffer_Range{
				lfm3a_vk_as(a, a.q), lfm3a_vk_as(a, a.attn_out),
				lfm3a_vk_ss(a, b.k_cache.offset, b.k_cache.bytes), lfm3a_vk_ss(a, b.v_cache.offset, b.v_cache.bytes),
				lfm3a_vk_as(a, a.q),
			}
			lfm3a_vk_make_set(ex, &a.pipes.attn_prefill, attn_parts[:], &b.ds_attn) or_return

			ao_parts := [?]vk.Buffer_Range{lfm3a_vk_ws(a, b.attn_out), lfm3a_vk_as(a, a.attn_out), lfm3a_vk_as(a, a.m)}
			lfm3a_vk_make_set(ex, lfm3a_vk_gemm_pipe(ex, b.attn_out.dtype) or_return, ao_parts[:], &b.ds_attn_out) or_return
		}

		// FFN gate/up/down.
		gate_parts := [?]vk.Buffer_Range{lfm3a_vk_ws(a, b.ffn_gate), lfm3a_vk_as(a, a.h2), lfm3a_vk_as(a, a.gate)}
		lfm3a_vk_make_set(ex, lfm3a_vk_gemm_pipe(ex, b.ffn_gate.dtype) or_return, gate_parts[:], &b.ds_gate) or_return
		up_parts := [?]vk.Buffer_Range{lfm3a_vk_ws(a, b.ffn_up), lfm3a_vk_as(a, a.h2), lfm3a_vk_as(a, a.up)}
		lfm3a_vk_make_set(ex, lfm3a_vk_gemm_pipe(ex, b.ffn_up.dtype) or_return, up_parts[:], &b.ds_up) or_return
		sw_parts := [?]vk.Buffer_Range{lfm3a_vk_as(a, a.gate), lfm3a_vk_as(a, a.up), lfm3a_vk_as(a, a.buf)}
		lfm3a_vk_make_set(ex, &a.pipes.elementwise, sw_parts[:], &b.ds_swiglu) or_return
		down_parts := [?]vk.Buffer_Range{lfm3a_vk_ws(a, b.ffn_down), lfm3a_vk_as(a, a.buf), lfm3a_vk_as(a, a.m2)}
		lfm3a_vk_make_set(ex, lfm3a_vk_gemm_pipe(ex, b.ffn_down.dtype) or_return, down_parts[:], &b.ds_down) or_return
	}
	return .None
}

@(private)
lfm3a_vk_upload_weights :: proc(ex: ^LFM3_Vk_Executor, a: ^LFM3A_Vk_State, p: ^mmproj.Projector) -> LFM3_Vk_Error {
	w := &p.lfm3a
	slots := make([dynamic]Tensor_Slot, 0, 160, ex.allocator)
	defer delete(slots)
	used: [tensor.DType]bool
	cursor := u64(0)

	for index in ([5]int{0, 2, 3, 5, 6}) {
		if index == 3 || index == 6 {
			used[.F32] = true
			lfm3a_vk_weight_slot(&slots, &cursor, slice.to_bytes(w.conv_w[index]), a.ch, a.ch, .F32, &a.conv_w[index])
		} else {
			lfm3a_vk_assign_vec(&slots, &cursor, w.conv_w[index], &a.conv_w[index])
		}
		lfm3a_vk_assign_vec(&slots, &cursor, w.conv_b[index], &a.conv_b[index])
	}
	if !lfm3a_vk_mat(&slots, &cursor, LFM3A_Mat{data = w.pre_out.data, dtype = w.pre_out.dtype, rows = w.pre_out.rows, cols = w.pre_out.cols}, &a.pre_out) {
		return .Weights_Load
	}
	used[w.pre_out.dtype] = true
	lfm3a_vk_assign_vec(&slots, &cursor, w.pre_out_b, &a.pre_out_b)
	lfm3a_vk_assign_vec(&slots, &cursor, w.post_ln, &a.post_ln)
	lfm3a_vk_assign_vec(&slots, &cursor, w.mm0_w, &a.mm0_w)
	lfm3a_vk_assign_vec(&slots, &cursor, w.mm0_b, &a.mm0_b)
	if !lfm3a_vk_mat(&slots, &cursor, LFM3A_Mat{data = w.mm1.data, dtype = w.mm1.dtype, rows = w.mm1.rows, cols = w.mm1.cols}, &a.mm1) ||
	   !lfm3a_vk_mat(&slots, &cursor, LFM3A_Mat{data = w.mm3.data, dtype = w.mm3.dtype, rows = w.mm3.rows, cols = w.mm3.cols}, &a.mm3) {
		return .Weights_Load
	}
	used[w.mm1.dtype] = true
	used[w.mm3.dtype] = true
	lfm3a_vk_assign_vec(&slots, &cursor, w.mm1_b, &a.mm1_b)
	lfm3a_vk_assign_vec(&slots, &cursor, w.mm3_b, &a.mm3_b)

	a.blocks = make([]LFM3A_Vk_Block, a.n_layer, ex.allocator)
	if a.blocks == nil {
		return .Out_Of_Memory
	}
	conv_cursor := u64(0)
	// Left columns of the three stride-2 stages in the host-visible state buffer.
	a.left0 = A_Tensor{offset = 0, bytes = u64(mmproj.MEL_BINS) * 4, dtype = .F32}
	a.left1 = A_Tensor{offset = lfm3_vk_align_up(a.left0.bytes, 256), bytes = u64(mmproj.MEL_BINS/2) * u64(LFM3A_VK_CONV_CH) * 4, dtype = .F32}
	a.left2 = A_Tensor{offset = lfm3_vk_align_up(a.left1.offset + a.left1.bytes, 256), bytes = u64(mmproj.MEL_BINS/4) * u64(LFM3A_VK_CONV_CH) * 4, dtype = .F32}
	conv_cursor = lfm3_vk_align_up(a.left2.offset + a.left2.bytes, 256)
	kv_cursor := u64(0)
	for i in 0 ..< a.n_layer {
		src := &w.blocks[i]
		b := &a.blocks[i]
		b.is_conv = src.is_conv
		lfm3a_vk_assign_vec(&slots, &cursor, src.ln1, &b.ln1)
		lfm3a_vk_assign_vec(&slots, &cursor, src.ln2, &b.ln2)
		mat_of :: proc(m: cpu.Mat_Weight) -> LFM3A_Mat {
			return LFM3A_Mat{data = m.data, dtype = m.dtype, rows = m.rows, cols = m.cols}
		}
		if !lfm3a_vk_mat(&slots, &cursor, mat_of(src.ffn_gate), &b.ffn_gate) ||
		   !lfm3a_vk_mat(&slots, &cursor, mat_of(src.ffn_up), &b.ffn_up) ||
		   !lfm3a_vk_mat(&slots, &cursor, mat_of(src.ffn_down), &b.ffn_down) {
			return .Weights_Load
		}
		used[src.ffn_gate.dtype] = true
		used[src.ffn_up.dtype] = true
		used[src.ffn_down.dtype] = true
		if src.is_conv {
			if !lfm3a_vk_mat(&slots, &cursor, mat_of(src.conv_pw1), &b.conv_pw1) ||
			   !lfm3a_vk_mat(&slots, &cursor, mat_of(src.conv_pw2), &b.conv_pw2) {
				return .Weights_Load
			}
			used[src.conv_pw1.dtype] = true
			used[src.conv_pw2.dtype] = true
			lfm3a_vk_assign_vec(&slots, &cursor, src.conv_dw, &b.conv_dw)
			b.conv_state = conv_cursor
			conv_cursor = lfm3_vk_align_up(conv_cursor + u64(a.l_cache - 1) * u64(a.n_embd) * u64(size_of(f32)), 256)
		} else {
			if !lfm3a_vk_mat(&slots, &cursor, mat_of(src.attn_q), &b.attn_q) ||
			   !lfm3a_vk_mat(&slots, &cursor, mat_of(src.attn_k), &b.attn_k) ||
			   !lfm3a_vk_mat(&slots, &cursor, mat_of(src.attn_v), &b.attn_v) ||
			   !lfm3a_vk_mat(&slots, &cursor, mat_of(src.attn_out), &b.attn_out) {
				return .Weights_Load
			}
			used[src.attn_q.dtype] = true
			used[src.attn_k.dtype] = true
			used[src.attn_v.dtype] = true
			used[src.attn_out.dtype] = true
			lfm3a_vk_assign_vec(&slots, &cursor, src.q_norm, &b.q_norm)
			lfm3a_vk_assign_vec(&slots, &cursor, src.k_norm, &b.k_norm)
			b.n_head_kv = a.n_head_kv
			row_bytes := u64(a.kv_dim) * 2
			kv_cursor = lfm3_vk_align_up(kv_cursor, 256)
			b.k_cache = A_Tensor{offset = kv_cursor, bytes = u64(LFM3A_VK_KV_ROWS) * row_bytes, rows = LFM3A_VK_KV_ROWS, cols = a.kv_dim, dtype = .F16}
			kv_cursor += b.k_cache.bytes
			kv_cursor = lfm3_vk_align_up(kv_cursor, 256)
			b.v_cache = A_Tensor{offset = kv_cursor, bytes = u64(LFM3A_VK_KV_ROWS) * row_bytes, rows = LFM3A_VK_KV_ROWS, cols = a.kv_dim, dtype = .F16}
			kv_cursor += b.v_cache.bytes
		}
	}

	lfm3a_vk_load_gemm_pipelines(ex, &used) or_return

	a.weight_bytes = lfm3_vk_align_up(cursor, 256)
	a.conv_bytes = lfm3_vk_align_up(conv_cursor, 256)
	a.state_bytes = lfm3_vk_align_up(kv_cursor, 256)
	weight_buf, w_err := vk.create_buffer(&ex.ctx, a.weight_bytes, .Device_Local)
	if w_err != .None {
		return .Buffer_Failed
	}
	a.weight_buffer = weight_buf
	staging, st_err := vk.create_buffer(&ex.ctx, u64(LFM3_VK_STAGING_BYTES), .Staging)
	if st_err != .None {
		return .Buffer_Failed
	}
	defer vk.destroy_buffer(&ex.ctx, &staging)
	for slot in slots {
		if !lfm3a_vk_upload_slot(&ex.ctx, &a.weight_buffer, &staging, slot) {
			return .Transfer_Failed
		}
	}
	return .None
}

@(private)
lfm3a_vk_alloc_activations :: proc(ex: ^LFM3_Vk_Executor, a: ^LFM3A_Vk_State) -> LFM3_Vk_Error {
	em := a.n_embd
	ff := a.n_ff
	ch := a.ch
	cursor := u64(0)
	// Downsampler stages reuse two arenas: A holds s0, then s1, then s2;
	// B holds the transposed mel, then d1, d2 and the flattened rows.
	a.s0 = lfm3a_vk_alloc_act(&cursor, LFM3A_VK_MAX_T1 * (mmproj.MEL_BINS/2), ch)
	a.s1 = A_Tensor{offset = a.s0.offset, bytes = u64(LFM3A_VK_MAX_T2 * (mmproj.MEL_BINS/4)) * u64(ch) * 4, rows = LFM3A_VK_MAX_T2 * (mmproj.MEL_BINS/4), cols = ch, dtype = .F32}
	a.s2 = A_Tensor{offset = a.s0.offset, bytes = u64(LFM3A_VK_MAX_T3 * (mmproj.MEL_BINS/8)) * u64(ch) * 4, rows = LFM3A_VK_MAX_T3 * (mmproj.MEL_BINS/8), cols = ch, dtype = .F32}
	a.d1 = lfm3a_vk_alloc_act(&cursor, LFM3A_VK_MAX_T2 * (mmproj.MEL_BINS/4), ch)
	a.d2 = A_Tensor{offset = a.d1.offset, bytes = u64(LFM3A_VK_MAX_T3 * (mmproj.MEL_BINS/8)) * u64(ch) * 4, rows = LFM3A_VK_MAX_T3 * (mmproj.MEL_BINS/8), cols = ch, dtype = .F32}
	a.flat = A_Tensor{offset = a.d1.offset, bytes = u64(LFM3A_VK_MAX_T3) * u64(ch * (mmproj.MEL_BINS/8)) * 4, rows = LFM3A_VK_MAX_T3, cols = ch * (mmproj.MEL_BINS/8), dtype = .F32}
	a.mel_t = A_Tensor{offset = a.d1.offset, bytes = u64(LFM3A_VK_MAX_FRAMES) * u64(mmproj.MEL_BINS) * 4, rows = LFM3A_VK_MAX_FRAMES, cols = mmproj.MEL_BINS, dtype = .F32}
	a.x = lfm3a_vk_alloc_act(&cursor, LFM3A_VK_MAX_ROWS, em)
	a.x_tmp = lfm3a_vk_alloc_act(&cursor, LFM3A_VK_MAX_ROWS, em)
	a.h = lfm3a_vk_alloc_act(&cursor, LFM3A_VK_MAX_ROWS, em)
	a.m = lfm3a_vk_alloc_act(&cursor, LFM3A_VK_MAX_ROWS, em)
	a.h2 = lfm3a_vk_alloc_act(&cursor, LFM3A_VK_MAX_ROWS, em)
	a.m2 = lfm3a_vk_alloc_act(&cursor, LFM3A_VK_MAX_ROWS, em)
	a.q = lfm3a_vk_alloc_act(&cursor, LFM3A_VK_MAX_ROWS, em)
	a.k = lfm3a_vk_alloc_act(&cursor, LFM3A_VK_MAX_ROWS, a.kv_dim)
	a.v = lfm3a_vk_alloc_act(&cursor, LFM3A_VK_MAX_ROWS, a.kv_dim)
	a.attn_out = lfm3a_vk_alloc_act(&cursor, LFM3A_VK_MAX_ROWS, em)
	a.bcx = lfm3a_vk_alloc_act(&cursor, LFM3A_VK_MAX_ROWS, 3 * em)
	a.gate = lfm3a_vk_alloc_act(&cursor, LFM3A_VK_MAX_ROWS, ff)
	a.up = lfm3a_vk_alloc_act(&cursor, LFM3A_VK_MAX_ROWS, ff)
	a.buf = lfm3a_vk_alloc_act(&cursor, LFM3A_VK_MAX_ROWS, ff)
	a.mid = lfm3a_vk_alloc_act(&cursor, LFM3A_VK_MAX_ROWS, a.hidden)
	a.act_bytes = lfm3_vk_align_up(cursor, 256)
	act_buf, act_err := vk.create_buffer(&ex.ctx, a.act_bytes, .Device_Local)
	if act_err != .None {
		return .Buffer_Failed
	}
	a.act_buffer = act_buf

	state_buf, s_err := vk.create_buffer(&ex.ctx, max(a.state_bytes, u64(16)), .Device_Local)
	if s_err != .None {
		return .Buffer_Failed
	}
	a.state_buffer = state_buf

	conv_buf, c_err := vk.create_buffer(&ex.ctx, a.conv_bytes, .Host_Visible)
	if c_err != .None {
		return .Buffer_Failed
	}
	a.conv_buffer = conv_buf

	a.mel_bytes = u64(LFM3A_VK_MAX_FRAMES) * u64(mmproj.MEL_BINS) * u64(size_of(f32))
	mel_buf, m_err := vk.create_buffer(&ex.ctx, a.mel_bytes, .Host_Visible)
	if m_err != .None {
		return .Buffer_Failed
	}
	a.mel_buffer = mel_buf

	a.emb_rows = max(ex.max_seq, LFM3A_VK_MIN_EMB_ROWS)
	a.emb_bytes = u64(a.emb_rows) * u64(a.proj_dim) * u64(size_of(f32))
	emb_buf, e_err := vk.create_buffer(&ex.ctx, a.emb_bytes, .Device_Local)
	if e_err != .None {
		return .Buffer_Failed
	}
	a.emb_buffer = emb_buf
	if vk.zero_buffer(&ex.ctx, &a.act_buffer) != .None ||
	   vk.zero_buffer(&ex.ctx, &a.state_buffer) != .None ||
	   vk.zero_buffer(&ex.ctx, &a.emb_buffer) != .None {
		return .Transfer_Failed
	}
	return .None
}

// lfm3a_vk_init_audio attaches the LFM3-Audio encoder to an initialized LFM3
// Vulkan executor. Re-initializing releases the previous encoder first.
lfm3a_vk_init_audio :: proc(ex: ^LFM3_Vk_Executor, projector: ^mmproj.Projector) -> LFM3_Vk_Error {
	if ex == nil || !ex.kernels_ready || projector == nil || .Audio not_in projector.modalities ||
	   projector.audio.projector_type != .LFM3A || projector.lfm3a.blocks == nil {
		return .Invalid_Argument
	}
	lfm3a_enc_vk_destroy(ex)
	a := &ex.audio
	cfg := &projector.audio
	a.n_layer = cfg.n_layer
	a.n_embd = cfg.n_embd
	a.n_ff = cfg.n_ff
	a.n_head = cfg.n_head
	a.n_head_kv = cfg.n_head_kv
	a.head_dim = cfg.n_embd / max(cfg.n_head, 1)
	a.kv_dim = a.head_dim * a.n_head_kv
	a.window_size = cfg.window_size
	a.eps = cfg.eps
	a.l_cache = projector.lfm3a.l_cache
	// conv_dw comes from the loaded block; the rest of the geometry is fixed.
	a.ch = projector.lfm3a.n_ch
	a.hidden = projector.lfm3a.mm1.rows
	a.proj_dim = projector.lfm3a.mm3.rows
	a.proj_eps = f32(1e-5)
	if a.n_layer <= 0 || a.n_embd <= 0 || a.n_ff <= 0 || a.n_head <= 0 || a.n_head_kv <= 0 ||
	   a.n_head%a.n_head_kv != 0 || a.n_embd%a.n_head != 0 || a.n_embd%4 != 0 ||
	   a.head_dim%2 != 0 || a.head_dim > 128 || a.window_size <= 0 || a.l_cache <= 1 ||
	   a.n_layer != len(projector.lfm3a.blocks) || a.hidden <= 0 || a.proj_dim <= 0 ||
	   a.ch != LFM3A_VK_CONV_CH || a.ch <= 0 || a.n_embd%32 != 0 || a.n_ff%32 != 0 ||
	   a.hidden%32 != 0 || a.proj_dim%32 != 0 ||
	   projector.lfm3a.pre_out.cols != a.ch*(mmproj.MEL_BINS/8) {
		return .Invalid_Argument
	}
	if err := lfm3a_vk_create_pipelines(ex, a); err != .None {
		lfm3a_enc_vk_destroy(ex)
		return err
	}
	if err := lfm3a_vk_upload_weights(ex, a, projector); err != .None {
		lfm3a_enc_vk_destroy(ex)
		return err
	}
	if err := lfm3a_vk_alloc_activations(ex, a); err != .None {
		lfm3a_enc_vk_destroy(ex)
		return err
	}
	if err := lfm3a_vk_build_descriptors(ex, a); err != .None {
		lfm3a_enc_vk_destroy(ex)
		return err
	}
	a.ready = true
	return .None
}

@(private)
lfm3a_enc_vk_destroy :: proc(ex: ^LFM3_Vk_Executor) {
	a := &ex.audio
	if a.pipes.conv2d.pipeline != 0 {
		vk.destroy_compute_pipeline(&ex.ctx, &a.pipes.conv2d)
		vk.destroy_compute_pipeline(&ex.ctx, &a.pipes.elementwise)
		vk.destroy_compute_pipeline(&ex.ctx, &a.pipes.layernorm)
		vk.destroy_compute_pipeline(&ex.ctx, &a.pipes.transpose)
		vk.destroy_compute_pipeline(&ex.ctx, &a.pipes.qk_norm)
		vk.destroy_compute_pipeline(&ex.ctx, &a.pipes.attn_prefill)
	}
	if ex.ctx.device != nil {
		vk.destroy_buffer(&ex.ctx, &a.weight_buffer)
		vk.destroy_buffer(&ex.ctx, &a.act_buffer)
		vk.destroy_buffer(&ex.ctx, &a.state_buffer)
		vk.destroy_buffer(&ex.ctx, &a.conv_buffer)
		vk.destroy_buffer(&ex.ctx, &a.mel_buffer)
		vk.destroy_buffer(&ex.ctx, &a.emb_buffer)
	}
	delete(a.blocks, ex.allocator)
	a.blocks = nil
	a.ready = false
}

@(private)
lfm3a_vk_layer_dispatch :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	layer_index: int,
	n_rows: int,
	pos_base: int,
) -> LFM3_Vk_Error {
	a := &ex.audio
	b := &a.blocks[layer_index]
	if layer_index == 0 {
		// h = rms_norm(x, ln1); later layers get h from the previous res_tail.
		params_rms := Lfm3_Vk_Rms_Params{n = u32(a.n_embd), eps = a.eps}
		vk.cmd_bind_pipeline(command, &ex.pipes.rms_norm)
		lfm3_vk_bind_set(command, b.ds_ln1)
		vk.cmd_push_constants(command, &ex.pipes.rms_norm, &params_rms, size_of(params_rms))
		vk.cmd_dispatch(command, u32(n_rows))
		vk.cmd_barrier_compute(command)
	}

	if b.is_conv {
		lfm3a_vk_matmul(ex, command, b.ds_in_proj, b.conv_pw1, n_rows) or_return
		vk.cmd_barrier_compute(command)
		conv_params := Lfm3_Vk_Conv_Params{
			n_tokens = u32(n_rows), d_inner = u32(a.n_embd), l_cache = u32(a.l_cache),
		}
		vk.cmd_bind_pipeline(command, &ex.pipes.shortconv)
		lfm3_vk_bind_set(command, b.ds_conv)
		vk.cmd_push_constants(command, &ex.pipes.shortconv, &conv_params, size_of(conv_params))
		vk.cmd_dispatch(command, u32((a.n_embd + 63)/64))
		vk.cmd_barrier_compute(command)
		lfm3a_vk_matmul(ex, command, b.ds_out_proj, b.conv_pw2, n_rows) or_return
		vk.cmd_barrier_compute(command)
	} else {
		lfm3a_vk_matmul(ex, command, b.ds_q, b.attn_q, n_rows) or_return
		lfm3a_vk_matmul(ex, command, b.ds_k, b.attn_k, n_rows) or_return
		lfm3a_vk_matmul(ex, command, b.ds_v, b.attn_v, n_rows) or_return
		vk.cmd_barrier_compute(command)

		qk_params := Lfm3_Vk_Qk_Params{
			n_tokens = u32(n_rows), n_head = u32(a.n_head), n_head_kv = u32(b.n_head_kv),
			head_dim = u32(a.head_dim), n_rot = u32(a.head_dim), pos_base = u32(pos_base), has_factors = 0,
			kv_type_k = u32(quant.KV_Cache_Type.F16), kv_type_v = u32(quant.KV_Cache_Type.F16),
			kv_ring_mask = LFM3A_VK_KV_RING_MASK, freq_base = 1.0e6, eps = a.eps,
		}
		vk.cmd_bind_pipeline(command, &a.pipes.qk_norm)
		lfm3_vk_bind_set(command, b.ds_qk)
		vk.cmd_push_constants(command, &a.pipes.qk_norm, &qk_params, size_of(qk_params))
		vk.cmd_dispatch(command, u32(n_rows * (a.n_head + b.n_head_kv)))
		vk.cmd_barrier_compute(command)

		attn_params := Lfm3_Vk_Attn_Params{
			n_tokens = u32(n_rows), n_head = u32(a.n_head), n_head_kv = u32(b.n_head_kv),
			head_dim = u32(a.head_dim), start_pos = u32(pos_base), swa_window = u32(a.window_size),
			has_gate = 0, kv_type_k = u32(quant.KV_Cache_Type.F16), kv_type_v = u32(quant.KV_Cache_Type.F16),
			kv_ring_mask = LFM3A_VK_KV_RING_MASK, scale = 1.0 / math.sqrt_f32(f32(a.head_dim)), n_rot = u32(a.head_dim),
			fused = 0, has_factors = 0, freq_base = 1.0e6, eps = a.eps, splits = 0, rel_rows = 0,
		}
		vk.cmd_bind_pipeline(command, &a.pipes.attn_prefill)
		lfm3_vk_bind_set(command, b.ds_attn)
		vk.cmd_push_constants(command, &a.pipes.attn_prefill, &attn_params, size_of(attn_params))
		groups := lfm3_vk_attn_prefill_groups(attn_params, false)
		kv_bytes := u64(min(n_rows, a.window_size)) * u64(a.kv_dim) * 2
		vk.cmd_dispatch(command, groups, 1, 1, read_bytes = 2 * kv_bytes)
		vk.cmd_barrier_compute(command)

		lfm3a_vk_matmul(ex, command, b.ds_attn_out, b.attn_out, n_rows) or_return
		vk.cmd_barrier_compute(command)
	}

	// x = mixer + x; h2 = rms_norm(x, ln2)
	res_mid := Lfm3_Vk_Res_Params{
		n = u32(a.n_embd), has_post = 0, has_next = 1, eps = a.eps,
	}
	vk.cmd_bind_pipeline(command, &ex.pipes.res_norm)
	lfm3_vk_bind_set(command, b.ds_res_mid)
	vk.cmd_push_constants(command, &ex.pipes.res_norm, &res_mid, size_of(res_mid))
	vk.cmd_dispatch(command, u32(n_rows))
	vk.cmd_barrier_compute(command)

	lfm3a_vk_matmul(ex, command, b.ds_gate, b.ffn_gate, n_rows) or_return
	lfm3a_vk_matmul(ex, command, b.ds_up, b.ffn_up, n_rows) or_return
	vk.cmd_barrier_compute(command)

	sw_params := Elementwise_Vk_Params{count = u32(n_rows * a.n_ff), op = u32(Elementwise_Op.SwiGLU)}
	vk.cmd_bind_pipeline(command, &a.pipes.elementwise)
	lfm3_vk_bind_set(command, b.ds_swiglu)
	vk.cmd_push_constants(command, &a.pipes.elementwise, &sw_params, size_of(sw_params))
	vk.cmd_dispatch(command, (sw_params.count + 255)/256)
	vk.cmd_barrier_compute(command)

	lfm3a_vk_matmul(ex, command, b.ds_down, b.ffn_down, n_rows) or_return
	vk.cmd_barrier_compute(command)

	// x = down + x; h = rms_norm(x, next ln1) unless last layer.
	has_next: u32 = 1 if layer_index + 1 < a.n_layer else 0
	res_tail := Lfm3_Vk_Res_Params{
		n = u32(a.n_embd), has_post = 0, has_next = has_next, eps = a.eps,
	}
	vk.cmd_bind_pipeline(command, &ex.pipes.res_norm)
	lfm3_vk_bind_set(command, b.ds_res_tail)
	vk.cmd_push_constants(command, &ex.pipes.res_norm, &res_tail, size_of(res_tail))
	vk.cmd_dispatch(command, u32(n_rows))
	vk.cmd_barrier_compute(command)
	return .None
}

@(private)
lfm3a_vk_set_output_row :: proc(ex: ^LFM3_Vk_Executor, a: ^LFM3A_Vk_State, row: int) -> LFM3_Vk_Error {
	offset := u64(row) * u64(a.proj_dim) * u64(size_of(f32))
	if offset >= a.emb_bytes {
		return .Sequence_Too_Long
	}
	emb := lfm3a_vk_es(a, offset)
	mm3_parts := [?]vk.Buffer_Range{lfm3a_vk_ws(a, a.mm3), lfm3a_vk_as(a, a.mid), emb}
	if err := vk.update_descriptor_ranges(&ex.ctx, a.ds_mm3, mm3_parts[:]); err != .None {
		return .Descriptor_Failed
	}
	mm3b_parts := [?]vk.Buffer_Range{emb, lfm3a_vk_ws(a, a.mm3_b), emb}
	if err := vk.update_descriptor_ranges(&ex.ctx, a.ds_mm3_bias, mm3b_parts[:]); err != .None {
		return .Descriptor_Failed
	}
	return .None
}

// lfm3a_vk_save_left_row copies one downsampler input row into its
// host-visible streaming left-column buffer for the next mel chunk.
@(private)
lfm3a_vk_save_left_row :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	a: ^LFM3A_Vk_State,
	src_offset: u64,
	dst: A_Tensor,
) {
	pre := vulkan.MemoryBarrier{
		sType = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_WRITE},
		dstAccessMask = {.TRANSFER_READ},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.COMPUTE_SHADER}, {.TRANSFER}, {}, 1, &pre, 0, nil, 0, nil)
	copy := vulkan.BufferCopy{
		srcOffset = vulkan.DeviceSize(src_offset),
		dstOffset = vulkan.DeviceSize(dst.offset),
		size      = vulkan.DeviceSize(dst.bytes),
	}
	vulkan.CmdCopyBuffer(command.buffer, a.act_buffer.handle, a.conv_buffer.handle, 1, &copy)
	post := vulkan.MemoryBarrier{
		sType = .MEMORY_BARRIER,
		srcAccessMask = {.TRANSFER_WRITE},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &post, 0, nil, 0, nil)
}

// lfm3a_vk_encode_mel_device runs the encoder on a caller-owned log-mel
// spectrogram laid out `mel[band*frames + frame]` and leaves `rows` projected
// rows in the executor's device embedding buffer at `row_offset`. Downsampler
// pieces carry their left columns and the LFM stack carries ShortConv and
// attention state across them, matching `mmproj.lfm3a_encode_mel`.
lfm3a_vk_encode_mel_device :: proc(
	ex: ^LFM3_Vk_Executor,
	mel: []f32,
	frames: int,
	row_offset := 0,
) -> (rows: int, err: LFM3_Vk_Error) {
	if ex == nil || !ex.kernels_ready || !ex.audio.ready {
		return 0, .Invalid_Argument
	}
	a := &ex.audio
	if frames <= 0 || len(mel) != frames * mmproj.MEL_BINS || row_offset < 0 {
		return 0, .Invalid_Argument
	}
	total_rows := lfm3a_vk_output_rows(frames)
	if total_rows <= 0 || row_offset + total_rows > a.emb_rows {
		return 0, .Sequence_Too_Long
	}
	// Upload each chunk band-major and transpose to time-major on the GPU.
	if a.mel_buffer.mapped == nil || a.conv_buffer.mapped == nil {
		return 0, .Transfer_Failed
	}
	// A fresh clip starts with zero downsampler left columns and ShortConv
	// histories. Chunks keep the state buffers between submissions.
	mem.set(a.conv_buffer.mapped, 0, int(a.conv_bytes))
	left0 := slice.from_ptr((^f32)(a.conv_buffer.mapped), mmproj.MEL_BINS)

	rows_done := 0
	for off := 0; off < frames; off += LFM3A_VK_MAX_FRAMES {
		cur := min(LFM3A_VK_MAX_FRAMES, frames - off)
		t1 := (cur + 1)/2
		t2 := (cur + 3)/4
		t3 := (cur + 7)/8
		n_rows := lfm3a_vk_output_rows(cur)
		mel_dst := slice.from_ptr((^f32)(a.mel_buffer.mapped), cur * mmproj.MEL_BINS)
		for f in 0 ..< mmproj.MEL_BINS {
			copy(mel_dst[f*cur:][:cur], mel[f*frames + off:][:cur])
		}
		if set_err := lfm3a_vk_set_output_row(ex, a, row_offset + rows_done); set_err != .None {
			return 0, set_err
		}
		// Slice each 3000-frame chunk into short command buffers:
		// downsampler, bounded layer slices, and projector, chained behind one
		// fence wait so the GPU scheduler sees short submissions.
		max_layer_slices := LFM3_VK_PASS_SLICE_MAX - 2
		slice_layers := ex.ctx.low_priority ? LFM3_VK_BALANCED_GENERATION_LAYERS : LFM3_VK_PERFORMANCE_PASS_LAYERS
		minimum := (a.n_layer + max_layer_slices - 1) / max_layer_slices
		slice_layers = max(slice_layers, minimum)
		submitted: [LFM3_VK_PASS_SLICE_MAX]vulkan.CommandBuffer
		ended := 0
		record_failed: LFM3_Vk_Error = .None
		abort_cmd :: proc(ex: ^LFM3_Vk_Executor, command: ^vk.Command) {
			if command.active {
				vk.metrics_cmd_discard(&ex.ctx, command.buffer)
				_ = vulkan.ResetCommandBuffer(command.buffer, {})
				command.active = false
			}
		}

		// Slice 0: mel transpose + downsampler + pre_out.
		down_cmd, down_err := lfm3_vk_pass_cmd_begin(ex, ended)
		if down_err != .None {
			return 0, down_err
		}
		// Host writes to the mel/left buffers must be visible before the first
		// dispatch reads them.
		host_barrier := vulkan.MemoryBarrier{
			sType = .MEMORY_BARRIER,
			srcAccessMask = {.HOST_WRITE},
			dstAccessMask = {.SHADER_READ},
		}
		vulkan.CmdPipelineBarrier(down_cmd.buffer, {.HOST}, {.COMPUTE_SHADER}, {}, 1, &host_barrier, 0, nil, 0, nil)

		tp_mel := LFM3A_Vk_Transpose_Params{batch = 1, rows = mmproj.MEL_BINS, cols = u32(cur)}
		vk.cmd_bind_pipeline(&down_cmd, &a.pipes.transpose)
		lfm3_vk_bind_set(&down_cmd, a.ds_transpose_mel)
		vk.cmd_push_constants(&down_cmd, &a.pipes.transpose, &tp_mel, size_of(tp_mel))
		vk.cmd_dispatch(&down_cmd, (u32(cur * mmproj.MEL_BINS) + 63)/64)
		vk.cmd_barrier_compute(&down_cmd)

		// Downsampler.
		lfm3a_vk_dispatch_conv(ex, &down_cmd, a.ds_conv0,
			lfm3a_vk_conv_params(cur, mmproj.MEL_BINS, 1, a.ch, 1, 3, 3, 2, 2, 1, 1, t1, mmproj.MEL_BINS/2))
		vk.cmd_barrier_compute(&down_cmd)
		lfm3a_vk_dispatch_unary(ex, &down_cmd, a.ds_silu0, .Silu, t1*(mmproj.MEL_BINS/2)*a.ch)
		vk.cmd_barrier_compute(&down_cmd)

		lfm3a_vk_dispatch_conv(ex, &down_cmd, a.ds_conv2,
			lfm3a_vk_conv_params(t1, mmproj.MEL_BINS/2, a.ch, a.ch, a.ch, 3, 3, 2, 2, 1, 1, t2, mmproj.MEL_BINS/4))
		vk.cmd_barrier_compute(&down_cmd)
		if off + cur < frames {
			lfm3a_vk_save_left_row(ex, &down_cmd, a, a.s0.offset + u64(t1 - 1)*u64(a.left1.bytes), a.left1)
		}
		if merr := lfm3a_vk_matmul(ex, &down_cmd, a.ds_gemm3, a.conv_w[3], t2*(mmproj.MEL_BINS/4)); merr != .None {
			abort_cmd(ex, &down_cmd)
			return 0, merr
		}
		vk.cmd_barrier_compute(&down_cmd)
		lfm3a_vk_dispatch_elem(ex, &down_cmd, a.ds_bias3, Elementwise_Vk_Params{
			count = u32(t2*(mmproj.MEL_BINS/4)*a.ch), width = u32(a.ch),
			op = u32(Elementwise_Op.AddSilu), a_stride = u32(a.ch), out_stride = u32(a.ch),
		})
		vk.cmd_barrier_compute(&down_cmd)

		lfm3a_vk_dispatch_conv(ex, &down_cmd, a.ds_conv5,
			lfm3a_vk_conv_params(t2, mmproj.MEL_BINS/4, a.ch, a.ch, a.ch, 3, 3, 2, 2, 1, 1, t3, mmproj.MEL_BINS/8))
		vk.cmd_barrier_compute(&down_cmd)
		if off + cur < frames {
			lfm3a_vk_save_left_row(ex, &down_cmd, a, a.s1.offset + u64(t2 - 1)*u64(a.left2.bytes), a.left2)
		}
		if merr := lfm3a_vk_matmul(ex, &down_cmd, a.ds_gemm6, a.conv_w[6], t3*(mmproj.MEL_BINS/8)); merr != .None {
			abort_cmd(ex, &down_cmd)
			return 0, merr
		}
		vk.cmd_barrier_compute(&down_cmd)
		lfm3a_vk_dispatch_elem(ex, &down_cmd, a.ds_bias6, Elementwise_Vk_Params{
			count = u32(t3*(mmproj.MEL_BINS/8)*a.ch), width = u32(a.ch),
			op = u32(Elementwise_Op.AddSilu), a_stride = u32(a.ch), out_stride = u32(a.ch),
		})
		vk.cmd_barrier_compute(&down_cmd)

		// Flatten [t][16][256] -> [t][4096] by transposing each time slice.
		tp := LFM3A_Vk_Transpose_Params{batch = u32(t3), rows = mmproj.MEL_BINS/8, cols = u32(a.ch)}
		vk.cmd_bind_pipeline(&down_cmd, &a.pipes.transpose)
		lfm3_vk_bind_set(&down_cmd, a.ds_transpose)
		vk.cmd_push_constants(&down_cmd, &a.pipes.transpose, &tp, size_of(tp))
		vk.cmd_dispatch(&down_cmd, (u32(t3*(mmproj.MEL_BINS/8)*a.ch) + 63)/64)
		vk.cmd_barrier_compute(&down_cmd)

		if merr := lfm3a_vk_matmul(ex, &down_cmd, a.ds_pre_out, a.pre_out, t3); merr != .None {
			abort_cmd(ex, &down_cmd)
			return 0, merr
		}
		vk.cmd_barrier_compute(&down_cmd)
		lfm3a_vk_dispatch_bias(ex, &down_cmd, a.ds_bias_pre, t3*a.n_embd, a.n_embd)
		vk.cmd_barrier_compute(&down_cmd)
		if end_err := lfm3_vk_pass_cmd_end(ex, &down_cmd); end_err != .None {
			return 0, end_err
		}
		submitted[ended] = down_cmd.buffer
		ended += 1

		// LFM stack slices, carrying position and KV state.
		for first_layer := 0; first_layer < a.n_layer; first_layer += slice_layers {
			end_layer := min(first_layer + slice_layers, a.n_layer)
			layer_cmd, layer_cmd_err := lfm3_vk_pass_cmd_begin(ex, ended)
			if layer_cmd_err != .None {
				record_failed = layer_cmd_err
				break
			}
			for layer in first_layer ..< end_layer {
				if lerr := lfm3a_vk_layer_dispatch(ex, &layer_cmd, layer, n_rows, rows_done); lerr != .None {
					abort_cmd(ex, &layer_cmd)
					record_failed = lerr
					break
				}
			}
			if record_failed != .None {
				break
			}
			if end_err := lfm3_vk_pass_cmd_end(ex, &layer_cmd); end_err != .None {
				record_failed = end_err
				break
			}
			submitted[ended] = layer_cmd.buffer
			ended += 1
		}

		// Final slice: projector (post_ln RMSNorm -> LayerNorm -> Linear -> GELU -> Linear).
		if record_failed == .None {
			proj_cmd, proj_cmd_err := lfm3_vk_pass_cmd_begin(ex, ended)
			if proj_cmd_err != .None {
				record_failed = proj_cmd_err
			} else {
				post_rms := Lfm3_Vk_Rms_Params{n = u32(a.n_embd), eps = a.eps}
				vk.cmd_bind_pipeline(&proj_cmd, &ex.pipes.rms_norm)
				lfm3_vk_bind_set(&proj_cmd, a.ds_post_ln)
				vk.cmd_push_constants(&proj_cmd, &ex.pipes.rms_norm, &post_rms, size_of(post_rms))
				vk.cmd_dispatch(&proj_cmd, u32(n_rows))
				vk.cmd_barrier_compute(&proj_cmd)

				ln := Layernorm_Vk_Params{n = u32(a.n_embd), has_bias = 1, eps = a.proj_eps}
				vk.cmd_bind_pipeline(&proj_cmd, &a.pipes.layernorm)
				lfm3_vk_bind_set(&proj_cmd, a.ds_proj_ln)
				vk.cmd_push_constants(&proj_cmd, &a.pipes.layernorm, &ln, size_of(ln))
				vk.cmd_dispatch(&proj_cmd, u32(n_rows))
				vk.cmd_barrier_compute(&proj_cmd)

				if merr := lfm3a_vk_matmul(ex, &proj_cmd, a.ds_mm1, a.mm1, n_rows); merr != .None {
					abort_cmd(ex, &proj_cmd)
					record_failed = merr
				} else {
					vk.cmd_barrier_compute(&proj_cmd)
					lfm3a_vk_dispatch_elem(ex, &proj_cmd, a.ds_mm1_bias, Elementwise_Vk_Params{
						count = u32(n_rows*a.hidden), width = u32(a.hidden),
						op = u32(Elementwise_Op.AddGeluErf), a_stride = u32(a.hidden), out_stride = u32(a.hidden),
					})
					vk.cmd_barrier_compute(&proj_cmd)
					if merr2 := lfm3a_vk_matmul(ex, &proj_cmd, a.ds_mm3, a.mm3, n_rows); merr2 != .None {
						abort_cmd(ex, &proj_cmd)
						record_failed = merr2
					} else {
						vk.cmd_barrier_compute(&proj_cmd)
						lfm3a_vk_dispatch_bias(ex, &proj_cmd, a.ds_mm3_bias, n_rows*a.proj_dim, a.proj_dim)
						vk.cmd_barrier_compute(&proj_cmd)
						if end_err := lfm3_vk_pass_cmd_end(ex, &proj_cmd); end_err != .None {
							record_failed = end_err
						} else {
							submitted[ended] = proj_cmd.buffer
							ended += 1
						}
					}
				}
			}
		}

		if record_failed != .None {
			for buffer in submitted[:ended] {
				vk.metrics_cmd_discard(&ex.ctx, buffer)
			}
			return 0, record_failed
		}
		if submit_err := vk.cmd_submit_chain_wait(
			&ex.ctx,
			submitted[:ended],
			&ex.pass_fence,
			"LFM3 audio encoder",
		); submit_err != .None {
			ex.submission_failed = true
			return 0, .Submit_Failed
		}
		for buffer in submitted[:ended] {
			vk.metrics_cmd_retire(&ex.ctx, buffer)
		}
		rows_done += n_rows
		if off + cur < frames {
			last := off + cur - 1
			for f in 0 ..< mmproj.MEL_BINS {
				left0[f] = mel[f*frames + last]
			}
		}
	}
	a.n_rows = row_offset + total_rows
	return total_rows, .None
}

@(private)
lfm3a_vk_output_rows :: proc(frames: int) -> int {
	if frames <= 0 {
		return 0
	}
	t1 := (frames + 1)/2
	t2 := (t1 + 1)/2
	return (t2 + 1)/2
}

// lfm3a_vk_ready reports whether the executor has a usable audio encoder.
lfm3a_vk_ready :: proc(ex: ^LFM3_Vk_Executor) -> bool {
	return ex != nil && ex.audio.ready
}

// lfm3a_vk_last_rows is the projected row count left by the last device encode.
lfm3a_vk_last_rows :: proc(ex: ^LFM3_Vk_Executor) -> int {
	return ex != nil && ex.audio.ready ? ex.audio.n_rows : 0
}

// lfm3a_vk_embedding_buffer exposes the device-local embedding buffer as a
// raw pointer for an `Embedding_Span.device_buffer` device span.
lfm3a_vk_embedding_buffer :: proc(ex: ^LFM3_Vk_Executor) -> rawptr {
	if ex == nil || !ex.audio.ready {
		return nil
	}
	return rawptr(&ex.audio.emb_buffer)
}

// lfm3a_vk_download_embeddings copies the most recent encode's rows to host
// memory (tests and diagnostics only; the inference path keeps them on device).
lfm3a_vk_download_embeddings :: proc(
	ex: ^LFM3_Vk_Executor,
	allocator := context.allocator,
) -> (embeddings: []f32, rows: int, err: LFM3_Vk_Error) {
	if ex == nil || !ex.audio.ready || ex.audio.n_rows <= 0 {
		return nil, 0, .Invalid_Argument
	}
	a := &ex.audio
	rows = a.n_rows
	count := rows * a.proj_dim
	out, alloc_err := make([]f32, count, allocator)
	if alloc_err != nil {
		return nil, 0, .Out_Of_Memory
	}
	if vk.download_bytes(&ex.ctx, &a.emb_buffer, slice.to_bytes(out)) != .None {
		delete(out, allocator)
		return nil, 0, .Transfer_Failed
	}
	return out, rows, .None
}

// lfm3a_vk_encode_audio_device computes the mel frontend on the host pool and
// leaves the projected rows in device memory.
lfm3a_vk_encode_audio_device :: proc(
	ex: ^LFM3_Vk_Executor,
	projector: ^mmproj.Projector,
	samples: []f32,
	row_offset := 0,
) -> (rows: int, err: LFM3_Vk_Error) {
	if projector == nil || ex == nil || !ex.audio.ready {
		return 0, .Invalid_Argument
	}
	frames := mmproj.mel_frame_count(len(samples))
	if frames <= 0 {
		return 0, .Invalid_Argument
	}
	mel, alloc_err := make([]f32, frames*mmproj.MEL_BINS, context.temp_allocator)
	if alloc_err != nil {
		return 0, .Out_Of_Memory
	}
	if !mmproj.lfm3_audio_mel_pooled(samples, mel, projector.pool) {
		return 0, .Invalid_Argument
	}
	return lfm3a_vk_encode_mel_device(ex, mel, frames, row_offset)
}

