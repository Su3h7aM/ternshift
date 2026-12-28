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
import tracy "../tracy"
import "../vk"
import vulkan "vendor:vulkan"

// LFM3A_VK_CODEC_CHUNK_FRAMES is the most codec frames one submission decodes.
// Five frames are 30 STFT positions, inside a single 64-token GEMM tile and
// small enough that the 30-position sliding window plus the chunk stays inside
// the 64-row attention ring.
LFM3A_VK_CODEC_CHUNK_FRAMES :: 5
// LFM3A_VK_CODEC_KV_RING is the power-of-two K/V ring of each attention layer:
// the 30-position sliding window only needs the newest rows, so the stream runs
// without a position limit.
LFM3A_VK_CODEC_KV_RING :: 64
LFM3A_VK_CODEC_KV_RING_MASK :: LFM3A_VK_CODEC_KV_RING - 1

// LFM3A_Vk_Depth_Block is the device copy of one depthformer block's weights
// inside `LFM3A_Vk_Engine.weight_buffer`.
LFM3A_Vk_Depth_Block :: struct {
	ln1, ln2:                     Gpu_Tensor,
	attn_q, attn_k, attn_v:       Gpu_Tensor,
	attn_out, attn_gate:          Gpu_Tensor,
	q_norm, k_norm:               Gpu_Tensor,
	ffn_gate, ffn_up, ffn_down:   Gpu_Tensor,
}

// LFM3A_Vk_Codec_Block mirrors one LiquidCodec block's device weights inside
// `LFM3A_Vk_Engine.weight_buffer`.
LFM3A_Vk_Codec_Block :: struct {
	is_conv:                       bool,
	ln1, ln2:                      Gpu_Tensor,
	attn_post_norm, ffn_post_norm: Gpu_Tensor,
	conv_pw1, conv_pw2, conv_dw:   Gpu_Tensor,
	attn_q, attn_k, attn_v:        Gpu_Tensor,
	attn_out, attn_gate:           Gpu_Tensor,
	q_norm, k_norm:                Gpu_Tensor,
	ffn_gate, ffn_up, ffn_down:    Gpu_Tensor,
}

LFM3A_Vk_Depth_Block_Sets :: struct {
	mid, tail:                                    vulkan.DescriptorSet,
	q, k, v, gate, attn_out:                      vulkan.DescriptorSet,
	qk, attn:                                     vulkan.DescriptorSet,
	ffn_gate, ffn_up, ffn_down:                   vulkan.DescriptorSet,
}

LFM3A_Vk_Depth_Sets :: struct {
	proj, bias_add, gather, emb_add, ln1_first:   vulkan.DescriptorSet,
	quant_hidden, quant_h, quant_mix, quant_ffn:  vulkan.DescriptorSet,
	quant_x:                                      vulkan.DescriptorSet,
	swiglu:                                       vulkan.DescriptorSet,
	head_norm, logits:                            [mmproj.LFM3A_DEPTH_CODEBOOKS]vulkan.DescriptorSet,
	blocks:                                       []LFM3A_Vk_Depth_Block_Sets,
}

LFM3A_Vk_Codec_Block_Sets :: struct {
	mid, tail:                                    vulkan.DescriptorSet,
	conv, conv_pw1, conv_pw2:                     vulkan.DescriptorSet,
	q, k, v, gate, attn_out, qk, attn:            vulkan.DescriptorSet,
	ffn_gate, ffn_up, ffn_down:                   vulkan.DescriptorSet,
}

LFM3A_Vk_Codec_Sets :: struct {
	ln1_first, swiglu, out_proj, out_bias:        vulkan.DescriptorSet,
	quant_h, quant_mix, quant_gate, quant_x:      vulkan.DescriptorSet,
	blocks:                                       []LFM3A_Vk_Codec_Block_Sets,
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
	codec_chain_buffers: [LFM3_VK_PASS_SLICE_MAX]vulkan.CommandBuffer,
	codec_chain_fence:   vulkan.Fence,
	arena:      vk.Descriptor_Arena,
	buffers:    [dynamic]^vk.Buffer,
	weight_buffer: vk.Buffer,
	weight_bytes:  u64,
	pipes:      map[string]vk.Compute_Pipeline,
	gemv_ready: [tensor.DType]bool,
	zero:       ^vk.Buffer,
	binding_align: u64,
	vram_bytes: u64,
	ready:      bool,

	// Depthformer device weights.
	depth_blocks:    []LFM3A_Vk_Depth_Block,
	proj_in:         Gpu_Tensor,
	output_norm:     Gpu_Tensor,
	head_norm:       Gpu_Tensor,
	embd_table:      Gpu_Tensor,
	embd_stride:     int,
	embd_row_bytes:  int,
	embd_sentinel:   int,

	// Depthformer scratch.
	d_x, d_h:  ^vk.Buffer,
	d_ffn_a, d_ffn_b: ^vk.Buffer,
	d_q, d_k, d_v:    ^vk.Buffer,
	d_mix, d_gate:    ^vk.Buffer,
	d_emb:            ^vk.Buffer,
	d_proj:           ^vk.Buffer,
	d_res:            ^vk.Buffer,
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
	output_norm_codec:  Gpu_Tensor,
	out_proj:           Gpu_Tensor,
	out_proj_b:         Gpu_Tensor,

	// Codec scratch and stream state.
	c_x, c_h, c_mix, c_bcx:         ^vk.Buffer,
	c_res:                          ^vk.Buffer,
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
	// Prebuilt descriptor sets; static bindings never change after init.
	depth_sets:                     LFM3A_Vk_Depth_Sets,
	codec_sets:                     LFM3A_Vk_Codec_Sets,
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
lfm3a_vk_assign_mat :: proc(
	ex: ^LFM3A_Vk_Engine,
	slots: ^[dynamic]Tensor_Slot,
	cursor: ^u64,
	mat: cpu.Mat_Weight,
	out: ^Gpu_Tensor,
) -> vk.Vk_Error {
	if len(mat.data) == 0 {
		out^ = {}
		return .None
	}
	if err := lfm3a_vk_ensure_dtype(ex, mat.dtype); err != .None {
		return err
	}
	lfm3_vk_assign_slot(slots, cursor, mat.data, mat.rows, mat.cols, mat.dtype, out, false)
	return .None
}

@(private)
lfm3a_vk_assign_f32 :: proc(
	slots: ^[dynamic]Tensor_Slot,
	cursor: ^u64,
	vec: []f32,
	out: ^Gpu_Tensor,
) {
	if len(vec) == 0 {
		out^ = {}
		return
	}
	lfm3_vk_assign_slot(slots, cursor, slice.to_bytes(vec), 1, len(vec), .F32, out, false)
}

@(private)
lfm3a_vk_wrange :: proc(ex: ^LFM3A_Vk_Engine, t: Gpu_Tensor, offset := u64(0), size := u64(0)) -> vk.Buffer_Range {
	if t.bytes == 0 {
		return vk.Buffer_Range{buffer = ex.zero}
	}
	return vk.Buffer_Range{
		buffer = &ex.weight_buffer,
		offset = t.offset + offset,
		size   = size != 0 ? size : max(t.bytes - offset, 4),
	}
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
lfm3a_vk_begin :: proc(ex: ^LFM3A_Vk_Engine) -> vk.Vk_Error {
	if ex.resources.in_flight {
		ink_vk_wait_labeled(ex.ctx, &ex.resources, "lfm3a") or_return
	}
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
lfm3a_vk_static_set :: proc(
	ex: ^LFM3A_Vk_Engine,
	name: string,
	ranges: []vk.Buffer_Range,
) -> (set: vulkan.DescriptorSet, err: vk.Vk_Error) {
	pipeline := &ex.pipes[name]
	if pipeline == nil || pipeline.pipeline == 0 {
		return {}, .Pipeline_Create_Failed
	}
	set, err = vk.descriptor_arena_allocate(ex.ctx, &ex.arena, pipeline)
	if err != .None {
		return {}, err
	}
	if err = vk.update_descriptor_ranges(ex.ctx, set, ranges); err != .None {
		return {}, err
	}
	return set, .None
}

@(private)
lfm3a_vk_dispatch_set :: proc(
	ex: ^LFM3A_Vk_Engine,
	command: ^vk.Command,
	name: string,
	set: vulkan.DescriptorSet,
	params: rawptr,
	params_size: u32,
	groups_x: int,
	groups_y := 1,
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
lfm3a_vk_norm_dispatch :: proc(
	ex: ^LFM3A_Vk_Engine,
	set: vulkan.DescriptorSet,
	rows, width: int,
	eps: f32,
	barrier := true,
) -> vk.Vk_Error {
	params := Lfm3_Vk_Rms_Params{n = u32(width), has_residual = 0, write_residual = 0, eps = eps}
	return lfm3a_vk_dispatch_set(ex, &ex.command, "norm_rms.spv", set,
		&params, size_of(params), rows, barrier = barrier)
}

@(private)
lfm3a_vk_res_dispatch :: proc(
	ex: ^LFM3A_Vk_Engine,
	set: vulkan.DescriptorSet,
	rows, width: int,
	has_post, has_next: bool,
	eps: f32,
	barrier := true,
) -> vk.Vk_Error {
	params := Lfm3_Vk_Res_Params{
		n = u32(width), has_post = has_post ? 1 : 0, has_next = has_next ? 1 : 0, eps = eps,
	}
	return lfm3a_vk_dispatch_set(ex, &ex.command, "norm_residual.spv", set,
		&params, size_of(params), rows, barrier = barrier)
}

@(private)
lfm3a_vk_elem_dispatch :: proc(
	ex: ^LFM3A_Vk_Engine,
	set: vulkan.DescriptorSet,
	params: Elementwise_Vk_Params,
	barrier := true,
) -> vk.Vk_Error {
	local := params
	return lfm3a_vk_dispatch_set(ex, &ex.command, "elementwise.spv", set,
		&local, size_of(local), (int(local.count) + 255)/256, barrier = barrier)
}

@(private)
lfm3a_vk_vec_add_dispatch :: proc(
	ex: ^LFM3A_Vk_Engine,
	set: vulkan.DescriptorSet,
	count: int,
	barrier := true,
) -> vk.Vk_Error {
	return lfm3a_vk_elem_dispatch(ex, set, Elementwise_Vk_Params{
		count = u32(count), op = u32(Elementwise_Op.Add),
	}, barrier = barrier)
}

@(private)
lfm3a_vk_quant_dispatch :: proc(
	ex: ^LFM3A_Vk_Engine,
	set: vulkan.DescriptorSet,
	count: int,
	barrier := true,
) -> vk.Vk_Error {
	if count <= 0 || count%32 != 0 {
		return .Invalid_Buffer_Size
	}
	params := Lfm3_Vk_Count_Params{count = u32(count)}
	return lfm3a_vk_dispatch_set(ex, &ex.command, "act_quant.spv", set,
		&params, size_of(params), (count + 31)/32, barrier = barrier)
}

@(private)
lfm3a_vk_swiglu_dispatch :: proc(
	ex: ^LFM3A_Vk_Engine,
	set: vulkan.DescriptorSet,
	count: int,
	barrier := true,
) -> vk.Vk_Error {
	return lfm3a_vk_elem_dispatch(ex, set, Elementwise_Vk_Params{
		count = u32(count), op = u32(Elementwise_Op.SwiGLU),
	}, barrier = barrier)
}

@(private)
lfm3a_vk_shortconv_dispatch :: proc(
	ex: ^LFM3A_Vk_Engine,
	set: vulkan.DescriptorSet,
	tokens, d_inner, l_cache: int,
) -> vk.Vk_Error {
	params := Lfm3_Vk_Conv_Params{n_tokens = u32(tokens), d_inner = u32(d_inner), l_cache = u32(l_cache)}
	return lfm3a_vk_dispatch_set(ex, &ex.command, "shortconv.spv", set,
		&params, size_of(params), (d_inner + 63)/64)
}

@(private)
lfm3a_vk_gemm_shader :: proc(buf: []u8, rows, cols, tokens: int, dtype: tensor.DType) -> string {
	_ = rows
	_ = cols
	_ = tokens
	return lfm3_vk_shader_name(buf, "gemm", dtype)
}

@(private)
lfm3a_vk_gemv_shader :: proc(buf: []u8, dtype: tensor.DType) -> string {
	return lfm3_vk_shader_name(buf, "gemv", dtype)
}

@(private)
lfm3a_vk_gemm_dispatch :: proc(
	ex: ^LFM3A_Vk_Engine,
	set: vulkan.DescriptorSet,
	rows, cols, tokens: int,
	dtype: tensor.DType,
	barrier := true,
) -> vk.Vk_Error {
	name_buf: [96]u8
	name := lfm3a_vk_gemm_shader(name_buf[:], rows, cols, tokens, dtype)
	params := vk.Gemm_Params{rows = u32(rows), cols = u32(cols), tokens = u32(tokens)}
	groups_x, groups_y := lfm3_vk_gemm_groups(rows, tokens)
	vk.cmd_describe_dispatch(&ex.command, u32(rows), u32(cols), u32(tokens))
	return lfm3a_vk_dispatch_set(ex, &ex.command, name, set,
		&params, size_of(params), int(groups_x), int(groups_y), barrier = barrier)
}

@(private)
lfm3a_vk_qk_params :: proc(
	tokens, n_head, n_head_kv, head_dim, rot, pos_base: int,
	ring_mask: u32,
	eps, base: f32,
) -> Lfm3_Vk_Qk_Params {
	return Lfm3_Vk_Qk_Params{
		n_tokens = u32(tokens), n_head = u32(n_head), n_head_kv = u32(n_head_kv),
		head_dim = u32(head_dim), n_rot = u32(rot), pos_base = u32(pos_base),
		has_factors = 0, kv_type_k = u32(quant.KV_Cache_Type.F32),
		kv_type_v = u32(quant.KV_Cache_Type.F32), kv_ring_mask = ring_mask,
		freq_base = base, eps = eps,
	}
}

@(private)
lfm3a_vk_qk_dispatch :: proc(
	ex: ^LFM3A_Vk_Engine,
	set: vulkan.DescriptorSet,
	tokens, n_head, n_head_kv, head_dim, rot, pos_base: int,
	ring_mask: u32,
	eps, base: f32,
	barrier := true,
) -> vk.Vk_Error {
	params := lfm3a_vk_qk_params(tokens, n_head, n_head_kv, head_dim, rot, pos_base, ring_mask, eps, base)
	return lfm3a_vk_dispatch_set(ex, &ex.command, "qk_norm_rope_typed.spv", set,
		&params, size_of(params), tokens*(n_head + n_head_kv), barrier = barrier)
}

@(private)
lfm3a_vk_attn_dispatch :: proc(
	ex: ^LFM3A_Vk_Engine,
	set: vulkan.DescriptorSet,
	scope: bool,
	tokens, n_head, n_head_kv, head_dim, start_pos, swa_window: int,
	ring_mask: u32,
) -> vk.Vk_Error {
	params := Lfm3_Vk_Attn_Params{
		n_tokens = u32(tokens), n_head = u32(n_head), n_head_kv = u32(n_head_kv),
		head_dim = u32(head_dim), start_pos = u32(start_pos), swa_window = u32(swa_window),
		has_gate = 1, kv_type_k = u32(quant.KV_Cache_Type.F32),
		kv_type_v = u32(quant.KV_Cache_Type.F32), kv_ring_mask = ring_mask,
		scale = 1.0/math.sqrt_f32(f32(head_dim)),
	}
	name := "attn_gqa_prefill_scope_typed.spv" if scope else "attn_gqa_prefill_typed.spv"
	groups := n_head*((tokens + 31)/32)
	return lfm3a_vk_dispatch_set(ex, &ex.command, name, set,
		&params, size_of(params), groups)
}

// lfm3a_vk_pack_embd reserves an aligned slice of the weight arena for the
// depthformer codebook table and returns its packed host bytes (with each
// codebook on a descriptor-aligned row boundary and one zero sentinel row at
// the end). Keeping the table contiguous lets the shared embedding gather read
// any codebook row by index while the logits GEMV binds each codebook's slice
// at an aligned offset.
@(private)
lfm3a_vk_pack_embd :: proc(
	ex: ^LFM3A_Vk_Engine,
	depth: ^mmproj.LFM3A_Depth,
	cursor: ^u64,
) -> (packed: []u8, err: vk.Vk_Error) {
	mat := depth.embd
	if len(mat.data) == 0 || depth.n_cb <= 0 || depth.n_vocab <= 0 || depth.n_embd <= 0 {
		return nil, .Invalid_Buffer_Size
	}
	view := lfm3a_vk_mat_view(mat)
	raw_row := len(mat.data)/(depth.n_cb*depth.n_vocab)
	row_bytes := raw_row
	if mat.dtype == .Q8_0 {
		size, ok := quant.q8_0_gpu_byte_size(raw_row)
		if !ok {
			return nil, .Invalid_Buffer_Size
		}
		row_bytes = size
	} else if mat.dtype == .F32 || mat.dtype == .BF16 || mat.dtype == .F16 {
		row_bytes = raw_row
	} else {
		return nil, .Device_Unsupported
	}
	// Choose a codebook stride in whole rows that satisfies the descriptor
	// offset alignment.
	stride := depth.n_vocab
	align := max(ex.binding_align, 16)
	for (u64(stride)*u64(row_bytes))%align != 0 {
		stride += 1
		if stride > depth.n_vocab + 4096 {
			return nil, .Device_Unsupported
		}
	}
	ex.embd_stride = stride
	ex.embd_row_bytes = row_bytes
	ex.embd_sentinel = depth.n_cb*stride
	total := u64(depth.n_cb*stride + 1)*u64(row_bytes)
	host := make([]u8, int(total), ex.allocator)
	if host == nil {
		return nil, .Memory_Allocate_Failed
	}
	mem.zero(raw_data(host), len(host))
	cb_bytes := int(u64(depth.n_vocab)*u64(row_bytes))
	for cb in 0 ..< depth.n_cb {
		dst := host[cb*int(u64(stride)*u64(row_bytes)):][:cb_bytes]
		if perr := ink_vk_pack(dst, view, depth.n_cb, cb); perr != .None {
			delete(host, ex.allocator)
			return nil, perr
		}
	}
	cursor^ = lfm3_vk_align_up(cursor^, max(ex.binding_align, LFM3_VK_WEIGHT_ALIGN))
	offset := cursor^
	cursor^ += lfm3_vk_align_up(total, 16)
	ex.embd_table = Gpu_Tensor{
		offset = offset,
		bytes  = total,
		rows   = depth.n_cb*stride + 1,
		cols   = depth.n_embd,
		dtype  = mat.dtype,
		space  = .Weights,
	}
	return host, .None
}

@(private)
lfm3a_vk_assign_depth :: proc(
	ex: ^LFM3A_Vk_Engine,
	depth: ^mmproj.LFM3A_Depth,
	slots: ^[dynamic]Tensor_Slot,
	cursor: ^u64,
) -> (embd_host: []u8, err: vk.Vk_Error) {
	if err = lfm3a_vk_assign_mat(ex, slots, cursor, depth.proj_in, &ex.proj_in); err != .None { return }
	lfm3a_vk_assign_f32(slots, cursor, depth.output_norm, &ex.output_norm)
	lfm3a_vk_assign_f32(slots, cursor, depth.head_norm, &ex.head_norm)
	embd_host, err = lfm3a_vk_pack_embd(ex, depth, cursor)
	if err != .None { return }
	blocks := make([]LFM3A_Vk_Depth_Block, len(depth.blocks), ex.allocator)
	if blocks == nil {
		delete(embd_host, ex.allocator)
		return nil, .Memory_Allocate_Failed
	}
	ex.depth_blocks = blocks
	for &src, i in depth.blocks {
		dst := &ex.depth_blocks[i]
		for pair in ([?]struct{mat: cpu.Mat_Weight, out: ^Gpu_Tensor}{
			{src.attn_q, &dst.attn_q}, {src.attn_k, &dst.attn_k}, {src.attn_v, &dst.attn_v},
			{src.attn_out, &dst.attn_out}, {src.attn_gate, &dst.attn_gate},
			{src.ffn_gate, &dst.ffn_gate}, {src.ffn_up, &dst.ffn_up}, {src.ffn_down, &dst.ffn_down},
		}) {
			if err = lfm3a_vk_assign_mat(ex, slots, cursor, pair.mat, pair.out); err != .None {
				delete(embd_host, ex.allocator)
				return nil, err
			}
		}
		for pair in ([?]struct{vec: []f32, out: ^Gpu_Tensor}{
			{src.ln1, &dst.ln1}, {src.ln2, &dst.ln2}, {src.q_norm, &dst.q_norm}, {src.k_norm, &dst.k_norm},
		}) {
			lfm3a_vk_assign_f32(slots, cursor, pair.vec, pair.out)
		}
	}
	// The table upload path needs the gather pipeline for the stored dtype.
	gather_name: [96]u8
	g := lfm3_vk_shader_name(gather_name[:], "gather", depth.embd.dtype)
	if err = lfm3a_vk_pipe(ex, g, 3, 2); err != .None {
		delete(embd_host, ex.allocator)
		return nil, err
	}
	return embd_host, .None
}

@(private)
lfm3a_vk_assign_codec :: proc(
	ex: ^LFM3A_Vk_Engine,
	slots: ^[dynamic]Tensor_Slot,
	cursor: ^u64,
) -> (err: vk.Vk_Error) {
	w := &ex.projector.lfm3a_codec
	if w.blocks == nil {
		return .Device_Unsupported
	}
	lfm3a_vk_assign_f32(slots, cursor, w.output_norm, &ex.output_norm_codec)
	if err = lfm3a_vk_assign_mat(ex, slots, cursor, w.out_proj, &ex.out_proj); err != .None { return }
	lfm3a_vk_assign_f32(slots, cursor, w.out_proj_b, &ex.out_proj_b)
	blocks := make([]LFM3A_Vk_Codec_Block, len(w.blocks), ex.allocator)
	if blocks == nil { return .Memory_Allocate_Failed }
	ex.codec_blocks = blocks
	for &src, i in w.blocks {
		dst := &ex.codec_blocks[i]
		dst.is_conv = src.is_conv
		for pair in ([?]struct{mat: cpu.Mat_Weight, out: ^Gpu_Tensor}{
			{src.conv_pw1, &dst.conv_pw1}, {src.conv_pw2, &dst.conv_pw2},
			{src.attn_q, &dst.attn_q}, {src.attn_k, &dst.attn_k}, {src.attn_v, &dst.attn_v},
			{src.attn_out, &dst.attn_out}, {src.attn_gate, &dst.attn_gate},
			{src.ffn_gate, &dst.ffn_gate}, {src.ffn_up, &dst.ffn_up}, {src.ffn_down, &dst.ffn_down},
		}) {
			if err = lfm3a_vk_assign_mat(ex, slots, cursor, pair.mat, pair.out); err != .None { return }
		}
		for pair in ([?]struct{vec: []f32, out: ^Gpu_Tensor}{
			{src.ln1, &dst.ln1}, {src.ln2, &dst.ln2},
			{src.attn_post_norm, &dst.attn_post_norm}, {src.ffn_post_norm, &dst.ffn_post_norm},
			{src.conv_dw, &dst.conv_dw}, {src.q_norm, &dst.q_norm}, {src.k_norm, &dst.k_norm},
		}) {
			lfm3a_vk_assign_f32(slots, cursor, pair.vec, pair.out)
		}
	}
	return .None
}

@(private)
lfm3a_vk_upload_speech_weights :: proc(ex: ^LFM3A_Vk_Engine, depth: ^mmproj.LFM3A_Depth) -> vk.Vk_Error {
	vk.copy_scope("copy.weights_upload")
	slots := make([dynamic]Tensor_Slot, 0, 256, ex.allocator)
	defer delete(slots)
	cursor := u64(0)
	embd_host, derr := lfm3a_vk_assign_depth(ex, depth, &slots, &cursor)
	if derr != .None {
		return derr
	}
	defer delete(embd_host, ex.allocator)
	if cerr := lfm3a_vk_assign_codec(ex, &slots, &cursor); cerr != .None {
		return cerr
	}
	ex.weight_bytes = lfm3_vk_align_up(cursor, max(ex.binding_align, LFM3_VK_WEIGHT_ALIGN))
	weight_buf, werr := vk.create_buffer(ex.ctx, ex.weight_bytes, .Device_Local)
	if werr != .None {
		return werr
	}
	ex.weight_buffer = weight_buf
	ex.vram_bytes += ex.weight_bytes
	staging, serr := vk.create_buffer(ex.ctx, u64(VISION_VK_STAGING_BYTES), .Staging)
	if serr != .None {
		return serr
	}
	defer vk.destroy_buffer(ex.ctx, &staging)
	for slot in slots {
		if uerr := lfm3_vk_upload_slot_to(ex.ctx, &ex.weight_buffer, &staging, slot); uerr != .None {
			return .Device_Unsupported if uerr == .Unsupported_Quant else .Submit_Failed
		}
	}
	// Copy pre-packed depthformer embedding table into its reserved arena range.
	src := embd_host
	written := u64(0)
	for len(src) > 0 {
		size := min(len(src), int(staging.size))
		mem.copy(staging.mapped, raw_data(src), size)
		if copy_err := vk.copy_buffer(ex.ctx, &ex.weight_buffer, &staging, u64(size), ex.embd_table.offset + written, 0); copy_err != .None {
			return copy_err
		}
		src = src[size:]
		written += u64(size)
	}
	return .None
}

@(private)
lfm3a_vk_build_sets :: proc(ex: ^LFM3A_Vk_Engine) -> (err: vk.Vk_Error) {
	d := ex.depth
	cb := d.n_cb
	n := d.n_embd
	zero := lfm3a_vk_range(ex.zero)
	mk :: proc(ex: ^LFM3A_Vk_Engine, name: string, ranges: []vk.Buffer_Range) -> (vulkan.DescriptorSet, vk.Vk_Error) {
		return lfm3a_vk_static_set(ex, name, ranges)
	}
	if err = lfm3a_vk_ensure_dtype(ex, d.embd.dtype); err != .None { return }
	name_buf: [96]u8
	ds := &ex.depth_sets
	{
		proj_name := lfm3_vk_shader_name(name_buf[:], "gemv", d.proj_in.dtype)
		ranges := [3]vk.Buffer_Range{lfm3a_vk_wrange(ex, ex.proj_in), lfm3a_vk_range(ex.d_hidden), lfm3a_vk_range(ex.d_proj)}
		ds.proj, err = mk(ex, proj_name, ranges[:]); if err != .None { return }
		bias_ranges := [3]vk.Buffer_Range{lfm3a_vk_range(ex.d_proj), lfm3a_vk_range(ex.d_bias_mask), lfm3a_vk_range(ex.d_x)}
		ds.bias_add, err = mk(ex, "elementwise.spv", bias_ranges[:]); if err != .None { return }
		gather_ranges := [3]vk.Buffer_Range{lfm3a_vk_wrange(ex, ex.embd_table), lfm3a_vk_range(ex.d_indices), lfm3a_vk_range(ex.d_emb)}
		gather_name := lfm3_vk_shader_name(name_buf[:], "gather", d.embd.dtype)
		ds.gather, err = mk(ex, gather_name, gather_ranges[:]); if err != .None { return }
		emb_ranges := [3]vk.Buffer_Range{lfm3a_vk_range(ex.d_x), lfm3a_vk_range(ex.d_emb), lfm3a_vk_range(ex.d_x)}
		ds.emb_add, err = mk(ex, "elementwise.spv", emb_ranges[:]); if err != .None { return }
		ln_ranges := [4]vk.Buffer_Range{lfm3a_vk_range(ex.d_x), zero, lfm3a_vk_wrange(ex, ex.depth_blocks[0].ln1), lfm3a_vk_range(ex.d_h)}
		ds.ln1_first, err = mk(ex, "norm_rms.spv", ln_ranges[:]); if err != .None { return }
		for pair in ([?]struct{buf: ^vk.Buffer, out: ^vulkan.DescriptorSet}{
			{ex.d_hidden, &ds.quant_hidden}, {ex.d_h, &ds.quant_h}, {ex.d_mix, &ds.quant_mix},
			{ex.d_ffn_a, &ds.quant_ffn}, {ex.d_x, &ds.quant_x},
		}) {
			ranges := [1]vk.Buffer_Range{lfm3a_vk_range(pair.buf)}
			pair.out^, err = mk(ex, "act_quant.spv", ranges[:]); if err != .None { return }
		}
		sw_ranges := [3]vk.Buffer_Range{lfm3a_vk_range(ex.d_ffn_a), lfm3a_vk_range(ex.d_ffn_b), lfm3a_vk_range(ex.d_ffn_a)}
		ds.swiglu, err = mk(ex, "elementwise.spv", sw_ranges[:]); if err != .None { return }
	}
	ds.blocks = make([]LFM3A_Vk_Depth_Block_Sets, len(ex.depth_blocks), ex.allocator)
	if ds.blocks == nil { return .Memory_Allocate_Failed }
	for &bs, i in ds.blocks {
		db := &ex.depth_blocks[i]
		sb := &d.blocks[i]
		mid_ranges := [6]vk.Buffer_Range{
			lfm3a_vk_range(ex.d_h), lfm3a_vk_range(ex.d_x), zero,
			lfm3a_vk_wrange(ex, db.ln2), lfm3a_vk_range(ex.d_res), lfm3a_vk_range(ex.d_h),
		}
		bs.mid, err = mk(ex, "norm_residual.spv", mid_ranges[:]); if err != .None { return }
		next_norm := i + 1 < len(ex.depth_blocks) ? ex.depth_blocks[i + 1].ln1 : ex.output_norm
		tail_ranges := [6]vk.Buffer_Range{
			lfm3a_vk_range(ex.d_h), lfm3a_vk_range(ex.d_res), zero,
			lfm3a_vk_wrange(ex, next_norm), lfm3a_vk_range(ex.d_x), lfm3a_vk_range(ex.d_h),
		}
		bs.tail, err = mk(ex, "norm_residual.spv", tail_ranges[:]); if err != .None { return }
		for pair in ([?]struct{mat: cpu.Mat_Weight, weight: Gpu_Tensor, src: ^vk.Buffer, dst: ^vk.Buffer, out: ^vulkan.DescriptorSet}{
			{sb.attn_q, db.attn_q, ex.d_h, ex.d_q, &bs.q},
			{sb.attn_k, db.attn_k, ex.d_h, ex.d_k, &bs.k},
			{sb.attn_v, db.attn_v, ex.d_h, ex.d_v, &bs.v},
			{sb.attn_gate, db.attn_gate, ex.d_h, ex.d_gate, &bs.gate},
			{sb.attn_out, db.attn_out, ex.d_mix, ex.d_h, &bs.attn_out},
			{sb.ffn_gate, db.ffn_gate, ex.d_h, ex.d_ffn_a, &bs.ffn_gate},
			{sb.ffn_up, db.ffn_up, ex.d_h, ex.d_ffn_b, &bs.ffn_up},
			{sb.ffn_down, db.ffn_down, ex.d_ffn_a, ex.d_h, &bs.ffn_down},
		}) {
			gemm_name := lfm3_vk_shader_name(name_buf[:], "gemm", pair.mat.dtype)
			ranges := [3]vk.Buffer_Range{lfm3a_vk_wrange(ex, pair.weight), lfm3a_vk_range(pair.src), lfm3a_vk_range(pair.dst)}
			pair.out^, err = mk(ex, gemm_name, ranges[:]); if err != .None { return }
		}
		qk_ranges := [8]vk.Buffer_Range{
			lfm3a_vk_range(ex.d_q), lfm3a_vk_range(ex.d_k), lfm3a_vk_range(ex.d_v),
			lfm3a_vk_wrange(ex, db.q_norm), lfm3a_vk_wrange(ex, db.k_norm), zero,
			lfm3a_vk_range(ex.d_kcache), lfm3a_vk_range(ex.d_vcache),
		}
		bs.qk, err = mk(ex, "qk_norm_rope_typed.spv", qk_ranges[:]); if err != .None { return }
		attn_ranges := [8]vk.Buffer_Range{
			lfm3a_vk_range(ex.d_q), lfm3a_vk_range(ex.d_mix),
			lfm3a_vk_range(ex.d_kcache), lfm3a_vk_range(ex.d_vcache),
			lfm3a_vk_range(ex.d_gate), zero, zero, lfm3a_vk_range(ex.d_scopes),
		}
		bs.attn, err = mk(ex, "attn_gqa_prefill_scope_typed.spv", attn_ranges[:]); if err != .None { return }
	}
	for i in 0 ..< cb {
		xoff := u64(i)*u64(n)*size_of(f32)
		nr := [4]vk.Buffer_Range{
			lfm3a_vk_range(ex.d_h, xoff, u64(n)*size_of(f32)), zero,
			lfm3a_vk_wrange(ex, ex.head_norm, xoff, u64(n)*size_of(f32)),
			lfm3a_vk_range(ex.d_x, xoff, u64(n)*size_of(f32)),
		}
		ds.head_norm[i], err = mk(ex, "norm_rms.spv", nr[:]); if err != .None { return }
		woff := u64(i)*u64(ex.embd_stride)*u64(ex.embd_row_bytes)
		lr := [3]vk.Buffer_Range{
			lfm3a_vk_wrange(ex, ex.embd_table, woff, u64(d.n_vocab)*u64(ex.embd_row_bytes)),
			lfm3a_vk_range(ex.d_x, xoff, u64(n)*size_of(f32)),
			lfm3a_vk_range(ex.d_logits),
		}
		logits_name := lfm3_vk_shader_name(name_buf[:], "gemv", d.embd.dtype)
		ds.logits[i], err = mk(ex, logits_name, lr[:]); if err != .None { return }
	}

	// Codec sets.
	w := &ex.projector.lfm3a_codec
	cn := mmproj.LFM3A_CODEC_EMBD
	cs := &ex.codec_sets
	{
		ln_ranges := [4]vk.Buffer_Range{
			lfm3a_vk_range(ex.c_x), zero, lfm3a_vk_wrange(ex, ex.codec_blocks[0].ln1), lfm3a_vk_range(ex.c_h),
		}
		cs.ln1_first, err = mk(ex, "norm_rms.spv", ln_ranges[:]); if err != .None { return }
		for pair in ([?]struct{buf: ^vk.Buffer, out: ^vulkan.DescriptorSet}{
			{ex.c_h, &cs.quant_h}, {ex.c_mix, &cs.quant_mix},
			{ex.c_gate, &cs.quant_gate}, {ex.c_x, &cs.quant_x},
		}) {
			ranges := [1]vk.Buffer_Range{lfm3a_vk_range(pair.buf)}
			pair.out^, err = mk(ex, "act_quant.spv", ranges[:]); if err != .None { return }
		}
		sw_ranges := [3]vk.Buffer_Range{lfm3a_vk_range(ex.c_gate), lfm3a_vk_range(ex.c_up), lfm3a_vk_range(ex.c_gate)}
		cs.swiglu, err = mk(ex, "elementwise.spv", sw_ranges[:]); if err != .None { return }
		op_name := lfm3_vk_shader_name(name_buf[:], "gemm", w.out_proj.dtype)
		op_ranges := [3]vk.Buffer_Range{lfm3a_vk_wrange(ex, ex.out_proj), lfm3a_vk_range(ex.c_x), lfm3a_vk_range(ex.c_polar)}
		cs.out_proj, err = mk(ex, op_name, op_ranges[:]); if err != .None { return }
		ob_ranges := [3]vk.Buffer_Range{lfm3a_vk_range(ex.c_polar), lfm3a_vk_wrange(ex, ex.out_proj_b), lfm3a_vk_range(ex.c_polar)}
		cs.out_bias, err = mk(ex, "elementwise.spv", ob_ranges[:]); if err != .None { return }
	}
	cs.blocks = make([]LFM3A_Vk_Codec_Block_Sets, len(ex.codec_blocks), ex.allocator)
	if cs.blocks == nil { return .Memory_Allocate_Failed }
	for &bs, il in cs.blocks {
		sb := &w.blocks[il]
		db := &ex.codec_blocks[il]
		mid_ranges := [6]vk.Buffer_Range{
			lfm3a_vk_range(ex.c_h), lfm3a_vk_range(ex.c_x), lfm3a_vk_wrange(ex, db.attn_post_norm),
			lfm3a_vk_wrange(ex, db.ln2), lfm3a_vk_range(ex.c_res), lfm3a_vk_range(ex.c_h),
		}
		bs.mid, err = mk(ex, "norm_residual.spv", mid_ranges[:]); if err != .None { return }
		next_norm := il + 1 < len(ex.codec_blocks) ? ex.codec_blocks[il + 1].ln1 : ex.output_norm_codec
		next_out := il + 1 < len(ex.codec_blocks) ? ex.c_h : ex.c_x
		tail_ranges := [6]vk.Buffer_Range{
			lfm3a_vk_range(ex.c_h), lfm3a_vk_range(ex.c_res), lfm3a_vk_wrange(ex, db.ffn_post_norm),
			lfm3a_vk_wrange(ex, next_norm), lfm3a_vk_range(ex.c_x), lfm3a_vk_range(next_out),
		}
		bs.tail, err = mk(ex, "norm_residual.spv", tail_ranges[:]); if err != .None { return }
		if sb.is_conv {
			state_off := u64(il*(mmproj.LFM3A_CODEC_L_CACHE - 1)*cn)*size_of(f32)
			state_bytes := u64((mmproj.LFM3A_CODEC_L_CACHE - 1)*cn)*size_of(f32)
			conv_ranges := [4]vk.Buffer_Range{
				lfm3a_vk_range(ex.c_bcx),
				lfm3a_vk_range(ex.c_conv_state, state_off, state_bytes),
				lfm3a_vk_wrange(ex, db.conv_dw), lfm3a_vk_range(ex.c_mix),
			}
			bs.conv, err = mk(ex, "shortconv.spv", conv_ranges[:]); if err != .None { return }
			pw1_name := lfm3_vk_shader_name(name_buf[:], "gemm", sb.conv_pw1.dtype)
			pw1_ranges := [3]vk.Buffer_Range{lfm3a_vk_wrange(ex, db.conv_pw1), lfm3a_vk_range(ex.c_h), lfm3a_vk_range(ex.c_bcx)}
			bs.conv_pw1, err = mk(ex, pw1_name, pw1_ranges[:]); if err != .None { return }
			pw2_name := lfm3_vk_shader_name(name_buf[:], "gemm", sb.conv_pw2.dtype)
			pw2_ranges := [3]vk.Buffer_Range{lfm3a_vk_wrange(ex, db.conv_pw2), lfm3a_vk_range(ex.c_mix), lfm3a_vk_range(ex.c_h)}
			bs.conv_pw2, err = mk(ex, pw2_name, pw2_ranges[:]); if err != .None { return }
		} else {
			for pair in ([?]struct{mat: cpu.Mat_Weight, weight: Gpu_Tensor, src: ^vk.Buffer, dst: ^vk.Buffer, out: ^vulkan.DescriptorSet}{
				{sb.attn_q, db.attn_q, ex.c_h, ex.c_q, &bs.q},
				{sb.attn_k, db.attn_k, ex.c_h, ex.c_k, &bs.k},
				{sb.attn_v, db.attn_v, ex.c_h, ex.c_v, &bs.v},
				{sb.attn_gate, db.attn_gate, ex.c_h, ex.c_gate_logits, &bs.gate},
				{sb.attn_out, db.attn_out, ex.c_mix, ex.c_h, &bs.attn_out},
			}) {
				gemm_name := lfm3_vk_shader_name(name_buf[:], "gemm", pair.mat.dtype)
				ranges := [3]vk.Buffer_Range{lfm3a_vk_wrange(ex, pair.weight), lfm3a_vk_range(pair.src), lfm3a_vk_range(pair.dst)}
				pair.out^, err = mk(ex, gemm_name, ranges[:]); if err != .None { return }
			}
			qk_ranges := [8]vk.Buffer_Range{
				lfm3a_vk_range(ex.c_q), lfm3a_vk_range(ex.c_k), lfm3a_vk_range(ex.c_v),
				lfm3a_vk_wrange(ex, db.q_norm), lfm3a_vk_wrange(ex, db.k_norm), zero,
				lfm3a_vk_range(ex.c_k_cache[il]), lfm3a_vk_range(ex.c_v_cache[il]),
			}
			bs.qk, err = mk(ex, "qk_norm_rope_typed.spv", qk_ranges[:]); if err != .None { return }
			attn_ranges := [5]vk.Buffer_Range{
				lfm3a_vk_range(ex.c_q), lfm3a_vk_range(ex.c_mix),
				lfm3a_vk_range(ex.c_k_cache[il]), lfm3a_vk_range(ex.c_v_cache[il]),
				lfm3a_vk_range(ex.c_gate_logits),
			}
			bs.attn, err = mk(ex, "attn_gqa_prefill_typed.spv", attn_ranges[:]); if err != .None { return }
		}
		for pair in ([?]struct{mat: cpu.Mat_Weight, weight: Gpu_Tensor, src: ^vk.Buffer, dst: ^vk.Buffer, out: ^vulkan.DescriptorSet}{
			{sb.ffn_gate, db.ffn_gate, ex.c_h, ex.c_gate, &bs.ffn_gate},
			{sb.ffn_up, db.ffn_up, ex.c_h, ex.c_up, &bs.ffn_up},
			{sb.ffn_down, db.ffn_down, ex.c_gate, ex.c_h, &bs.ffn_down},
		}) {
			gemm_name := lfm3_vk_shader_name(name_buf[:], "gemm", pair.mat.dtype)
			ranges := [3]vk.Buffer_Range{lfm3a_vk_wrange(ex, pair.weight), lfm3a_vk_range(pair.src), lfm3a_vk_range(pair.dst)}
			pair.out^, err = mk(ex, gemm_name, ranges[:]); if err != .None { return }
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
	tracy.zone("load.speech_vk")
	if ex == nil || ctx == nil || projector == nil || depth == nil ||
	   projector.lfm3a_codec.blocks == nil || depth.blocks == nil || depth.n_llm <= 0 {
		return .Device_Unsupported
	}
	// Every buffer record and map made below belongs to this engine and must
	// use its allocator, not a caller's short-lived arena.
	context.allocator = allocator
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
		{"norm_rms.spv", 4, size_of(Lfm3_Vk_Rms_Params)},
		{"norm_residual.spv", 6, size_of(Lfm3_Vk_Res_Params)/4},
		{"shortconv.spv", 4, 3}, {"qk_norm_rope_typed.spv", 8, 12},
		{"attn_gqa_prefill_typed.spv", 5, 18}, {"attn_gqa_prefill_scope_typed.spv", 8, 18},
		{"act_quant.spv", 1, 1}, {"elementwise.spv", 3, size_of(Elementwise_Vk_Params)/4},
	}) {
		if perr := lfm3a_vk_pipe(ex, spec.name, spec.bindings, spec.words); perr != .None {
			return perr
		}
	}
	if werr := lfm3a_vk_upload_speech_weights(ex, depth); werr != .None {
		return werr
	}

	// Depthformer activations (12 codebook rows).
	cb := depth.n_cb
	for pair in ([?]struct{out: ^^vk.Buffer, count: int}{
		{&ex.d_x, cb*depth.n_embd}, {&ex.d_h, cb*depth.n_embd},
		{&ex.d_ffn_a, cb*depth.n_ff}, {&ex.d_ffn_b, cb*depth.n_ff}, {&ex.d_q, cb*depth.n_embd},
		{&ex.d_k, cb*depth.n_head_kv*depth.head_dim}, {&ex.d_v, cb*depth.n_head_kv*depth.head_dim},
		{&ex.d_mix, cb*depth.n_embd}, {&ex.d_gate, cb*depth.n_head},
		{&ex.d_emb, cb*depth.n_embd}, {&ex.d_proj, cb*depth.n_embd}, {&ex.d_res, cb*depth.n_embd},
		{&ex.d_logits, cb*depth.n_vocab},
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
		{&ex.c_x, tokens*n}, {&ex.c_h, tokens*n}, {&ex.c_mix, tokens*n}, {&ex.c_res, tokens*n},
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
		bytes := LFM3A_VK_CODEC_KV_RING*quant.kv_device_row_bytes(.F32, mmproj.LFM3A_CODEC_KV_DIM)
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

	// Host scratch for the tiny codec input projection (F32 activations match
	// the CPU reference; gemm_q8_0.spv uses Q8 activation quantization).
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

	alloc_info := vulkan.CommandBufferAllocateInfo{
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = ctx.command_pool,
		level              = .PRIMARY,
		commandBufferCount = u32(len(ex.codec_chain_buffers)),
	}
	if result := vulkan.AllocateCommandBuffers(ctx.device, &alloc_info, &ex.codec_chain_buffers[0]); result != .SUCCESS {
		ctx.last_result = result
		return .Command_Buffer_Create_Failed
	}
	fence_info := vulkan.FenceCreateInfo{sType = .FENCE_CREATE_INFO}
	if result := vulkan.CreateFence(ctx.device, &fence_info, nil, &ex.codec_chain_fence); result != .SUCCESS {
		ctx.last_result = result
		return .Submit_Failed
	}

	if serr := lfm3a_vk_build_sets(ex); serr != .None {
		return serr
	}
	ex.ready = true
	return .None
}

// lfm3a_vk_destroy releases every device object the engine owns. It does not
// destroy the borrowed context or weights. A zero engine destroys cleanly.
lfm3a_vk_destroy :: proc(ex: ^LFM3A_Vk_Engine) {
	if ex == nil {
		return
	}
	// Records, maps and arenas were made with the engine allocator in init.
	// (A context assignment is block scoped, so it cannot sit inside an if.)
	context.allocator = ex.allocator.procedure != nil ? ex.allocator : context.allocator
	if ex.ctx != nil && ex.ctx.device != nil {
		if ex.resources.in_flight {
			_ = ink_vk_wait_labeled(ex.ctx, &ex.resources, "lfm3a")
		}
		vk.cmd_abandon_reuse(&ex.command)
		vk.destroy_command_resources(ex.ctx, &ex.resources)
		if ex.codec_chain_fence != 0 {
			vulkan.DestroyFence(ex.ctx.device, ex.codec_chain_fence, nil)
		}
		if ex.codec_chain_buffers[0] != nil {
			for buffer in ex.codec_chain_buffers {
				if buffer != nil {
					vk.submission_sample_release(ex.ctx, buffer)
				}
			}
			vulkan.FreeCommandBuffers(ex.ctx.device, ex.ctx.command_pool, u32(len(ex.codec_chain_buffers)), &ex.codec_chain_buffers[0])
		}
		vk.descriptor_arena_destroy(ex.ctx, &ex.arena)
		vk.destroy_buffer(ex.ctx, &ex.weight_buffer)
		for name, pipeline in ex.pipes {
			local := pipeline
			vk.destroy_compute_pipeline(ex.ctx, &local)
			delete(name)
		}
		delete(ex.pipes)
		for buffer in ex.buffers {
			vk.destroy_buffer(ex.ctx, buffer)
			free(buffer)
		}
		delete(ex.buffers)
	}
	delete(ex.depth_blocks, ex.allocator)
	delete(ex.codec_blocks, ex.allocator)
	delete(ex.depth_sets.blocks, ex.allocator)
	delete(ex.codec_sets.blocks, ex.allocator)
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
lfm3a_vk_depth_pass_submit :: proc(
	ex: ^LFM3A_Vk_Engine,
	hidden: []f32,
	codes: []i32,
	selected: []int = nil,
	project := true,
) -> (err: vk.Vk_Error) {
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
	ds := &ex.depth_sets
	lfm3a_vk_begin(ex) or_return
	vk.cmd_trace_phase(&ex.command, "depth")
	defer if err != .None {
		vk.cmd_abandon_reuse(&ex.command)
	}

	if project {
		if d.proj_in.dtype == .Q8_0 {
			if qerr := lfm3a_vk_quant_dispatch(ex, ds.quant_hidden, d.n_llm); qerr != .None { return qerr }
		}
		name_buf: [96]u8
		name := lfm3_vk_shader_name(name_buf[:], "gemv", d.proj_in.dtype)
		params, groups := lfm3_vk_dense_plan(Gpu_Tensor{dtype = d.proj_in.dtype, rows = cb*n, cols = d.n_llm})
		vk.cmd_describe_dispatch(&ex.command, u32(cb*n), u32(d.n_llm), 1, u64(len(d.proj_in.data)))
		if derr := lfm3a_vk_dispatch_set(ex, &ex.command, name, ds.proj,
			&params, size_of(params), int(groups)); derr != .None { return derr }
	}
	if verr := lfm3a_vk_vec_add_dispatch(ex, ds.bias_add, cb*n); verr != .None { return verr }
	{
		gather_name_buf: [96]u8
		gather_name := lfm3_vk_shader_name(gather_name_buf[:], "gather", d.embd.dtype)
		params := Lfm3_Vk_Embed_Params{n_tokens = u32(cb), n_embd = u32(n)}
		values := lfm3_vk_embed_values_per_block(d.embd.dtype)
		groups := cb*((n + values - 1)/values)
		if gerr := lfm3a_vk_dispatch_set(ex, &ex.command, gather_name, ds.gather,
			&params, size_of(params), groups); gerr != .None { return gerr }
	}
	if verr := lfm3a_vk_vec_add_dispatch(ex, ds.emb_add, cb*n); verr != .None { return verr }
	if nerr := lfm3a_vk_norm_dispatch(ex, ds.ln1_first, cb, n, d.eps); nerr != .None { return nerr }

	for &bs, i in ds.blocks {
		vk.cmd_record_layer(&ex.command, label = "depthformer")
		vk.cmd_trace_layer(&ex.command, i)
		sb := &d.blocks[i]
		db := &ex.depth_blocks[i]
		if sb.attn_q.dtype == .Q8_0 && sb.attn_k.dtype == .Q8_0 && sb.attn_v.dtype == .Q8_0 && sb.attn_gate.dtype == .Q8_0 {
			if qerr := lfm3a_vk_quant_dispatch(ex, ds.quant_h, cb*n); qerr != .None { return qerr }
		}
		vk.cmd_describe_dispatch(&ex.command, bytes = u64(len(sb.attn_q.data)))
		if perr := lfm3a_vk_gemm_dispatch(ex, bs.q, n, n, cb, sb.attn_q.dtype, barrier = false); perr != .None { return perr }
		vk.cmd_describe_dispatch(&ex.command, bytes = u64(len(sb.attn_k.data)))
		if perr := lfm3a_vk_gemm_dispatch(ex, bs.k, kv_dim, n, cb, sb.attn_k.dtype, barrier = false); perr != .None { return perr }
		vk.cmd_describe_dispatch(&ex.command, bytes = u64(len(sb.attn_v.data)))
		if perr := lfm3a_vk_gemm_dispatch(ex, bs.v, kv_dim, n, cb, sb.attn_v.dtype, barrier = false); perr != .None { return perr }
		vk.cmd_describe_dispatch(&ex.command, bytes = u64(len(sb.attn_gate.data)))
		if perr := lfm3a_vk_gemm_dispatch(ex, bs.gate, n_head, n, cb, sb.attn_gate.dtype, barrier = true); perr != .None { return perr }
		if qerr := lfm3a_vk_qk_dispatch(ex, bs.qk, cb, n_head, n_head_kv, head_dim, head_dim, 0, 0, d.eps, 1e6); qerr != .None { return qerr }
		if aerr := lfm3a_vk_attn_dispatch(ex, bs.attn, true, cb, n_head, n_head_kv, head_dim, 0, 0, 0); aerr != .None { return aerr }
		if sb.attn_out.dtype == .Q8_0 {
			if qerr := lfm3a_vk_quant_dispatch(ex, ds.quant_mix, cb*n); qerr != .None { return qerr }
		}
		vk.cmd_describe_dispatch(&ex.command, bytes = u64(len(sb.attn_out.data)))
		if perr := lfm3a_vk_gemm_dispatch(ex, bs.attn_out, n, n, cb, sb.attn_out.dtype, barrier = true); perr != .None { return perr }
		if rerr := lfm3a_vk_res_dispatch(ex, bs.mid, cb, n, false, true, d.eps); rerr != .None { return rerr }

		if sb.ffn_gate.dtype == .Q8_0 && sb.ffn_up.dtype == .Q8_0 {
			if qerr := lfm3a_vk_quant_dispatch(ex, ds.quant_h, cb*n); qerr != .None { return qerr }
		}
		vk.cmd_describe_dispatch(&ex.command, bytes = u64(len(sb.ffn_gate.data)))
		if perr := lfm3a_vk_gemm_dispatch(ex, bs.ffn_gate, n_ff, n, cb, sb.ffn_gate.dtype, barrier = false); perr != .None { return perr }
		vk.cmd_describe_dispatch(&ex.command, bytes = u64(len(sb.ffn_up.data)))
		if perr := lfm3a_vk_gemm_dispatch(ex, bs.ffn_up, n_ff, n, cb, sb.ffn_up.dtype, barrier = true); perr != .None { return perr }
		if serr := lfm3a_vk_swiglu_dispatch(ex, ds.swiglu, cb*n_ff); serr != .None { return serr }
		if sb.ffn_down.dtype == .Q8_0 {
			if qerr := lfm3a_vk_quant_dispatch(ex, ds.quant_ffn, cb*n_ff); qerr != .None { return qerr }
		}
		vk.cmd_describe_dispatch(&ex.command, bytes = u64(len(sb.ffn_down.data)))
		if perr := lfm3a_vk_gemm_dispatch(ex, bs.ffn_down, n, n_ff, cb, sb.ffn_down.dtype, barrier = true); perr != .None { return perr }
		if rerr := lfm3a_vk_res_dispatch(ex, bs.tail, cb, n, false, true, d.eps); rerr != .None { return rerr }
		_ = db
	}
	vk.cmd_trace_layer(&ex.command, nil)

	picked: [mmproj.LFM3A_DEPTH_CODEBOOKS]bool
	if len(selected) > 0 {
		for s in selected {
			if s >= 0 && s < cb {
				picked[s] = true
			}
		}
	} else {
		for i in 0 ..< cb {
			picked[i] = true
		}
	}
	for i in 0 ..< cb {
		if !picked[i] {
			continue
		}
		if herr := lfm3a_vk_norm_dispatch(ex, ds.head_norm[i], 1, n, d.eps, barrier = false); herr != .None { return herr }
	}
	vk.cmd_barrier_compute(&ex.command)
	if d.embd.dtype == .Q8_0 {
		if qerr := lfm3a_vk_quant_dispatch(ex, ds.quant_x, cb*n); qerr != .None { return qerr }
	}
	for i in 0 ..< cb {
		if !picked[i] {
			continue
		}
		name_buf: [96]u8
		name := lfm3_vk_shader_name(name_buf[:], "gemv", d.embd.dtype)
		params, groups := lfm3_vk_dense_plan(Gpu_Tensor{dtype = d.embd.dtype, rows = d.n_vocab, cols = n})
		params.output_offset = u32(i*d.n_vocab)
		vk.cmd_describe_dispatch(&ex.command, u32(d.n_vocab), u32(n), 1, u64(len(d.embd.data)))
		if lerr := lfm3a_vk_dispatch_set(ex, &ex.command, name, ds.logits[i],
			&params, size_of(params), int(groups), barrier = false); lerr != .None { return lerr }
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
	tracy.zone("lfm3a.logits_copy")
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
	tracy.zone("lfm3a.depth_frame")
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
	for n_pick, pass_index in mmproj.LFM3A_DEPTH_SCHEDULE {
		selected := order[k:][:n_pick]
		if perr := lfm3a_vk_depth_pass_submit(ex, hidden, codes, selected, pass_index == 0); perr != .None {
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
// `LFM3A_VK_CODEC_CHUNK_FRAMES` frames through bounded layer slices chained
// behind one final fence wait, carrying ShortConv history and the
// ring-buffered attention state at `c_pos`.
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
	if ex.c_pos < 0 || u64(ex.c_pos) + u64(tokens) > u64(1 << 31) {
		return .Buffer_Too_Small
	}
	tracy.zone("lfm3a.codec")
	if prelude_err := lfm3a_vk_codec_prelude(ex, codes, frames); prelude_err != .None {
		return prelude_err
	}
	if ex.resources.in_flight {
		ink_vk_wait_labeled(ex.ctx, &ex.resources, "lfm3a") or_return
	}
	ds := &ex.codec_sets
	base_pos := ex.c_pos
	width := 2*mmproj.ISTFT_BINS
	slice_layers := vk.cmd_slice_layers(len(ds.blocks), vk.MAX_LAYERS_PER_SUBMIT, LFM3_VK_PASS_SLICE_MAX)
	submitted: [LFM3_VK_PASS_SLICE_MAX]vulkan.CommandBuffer
	ended := 0
	saved_cmd := ex.command
	defer {
		ex.command = saved_cmd
	}
	abort_slice :: proc(ex: ^LFM3A_Vk_Engine) {
		if ex.command.active {
			_ = vulkan.ResetCommandBuffer(ex.command.buffer, {})
			ex.command.active = false
		}
	}
	record_failed: vk.Vk_Error = .None
	for first_layer := 0; first_layer < len(ds.blocks); first_layer += slice_layers {
		end_layer := min(first_layer + slice_layers, len(ds.blocks))
		buffer := ex.codec_chain_buffers[ended]
		if result := vulkan.ResetCommandBuffer(buffer, {}); result != .SUCCESS {
			ex.ctx.last_result = result
			record_failed = .Command_Record_Failed
			break
		}
		begin_info := vulkan.CommandBufferBeginInfo{sType = .COMMAND_BUFFER_BEGIN_INFO}
		if result := vulkan.BeginCommandBuffer(buffer, &begin_info); result != .SUCCESS {
			ex.ctx.last_result = result
			record_failed = .Command_Record_Failed
			break
		}
		vk.submission_sample_begin(ex.ctx, buffer, .Split, first_layer, "codec")
		vk.gpu_trace_begin(ex.ctx, buffer, ex.ctx.queue, .Split, first_layer)
		ex.command = vk.Command{ctx = ex.ctx, buffer = buffer, active = true}
		vk.cmd_trace_phase(&ex.command, "codec")
		vk.cmd_trace_layer(&ex.command, nil)

		if first_layer == 0 {
			ink_vk_cmd_copy(&ex.command, ex.c_x, ex.c_input_stage, tokens*n)
			ink_vk_cmd_barrier(&ex.command)
			if nerr := lfm3a_vk_norm_dispatch(ex, ds.ln1_first, tokens, n, mmproj.LFM3A_CODEC_EPS); nerr != .None {
				abort_slice(ex)
				record_failed = nerr
				break
			}
		}
		for il in first_layer ..< end_layer {
			bs := &ds.blocks[il]
			sb := &w.blocks[il]
			vk.cmd_record_layer(&ex.command, label = "codec")
			vk.cmd_trace_layer(&ex.command, il)
			if sb.is_conv {
				if sb.conv_pw1.dtype == .Q8_0 {
					if qerr := lfm3a_vk_quant_dispatch(ex, ds.quant_h, tokens*n); qerr != .None { abort_slice(ex); record_failed = qerr; break }
				}
				vk.cmd_describe_dispatch(&ex.command, bytes = u64(len(sb.conv_pw1.data)))
				if perr := lfm3a_vk_gemm_dispatch(ex, bs.conv_pw1, 3*n, n, tokens, sb.conv_pw1.dtype, barrier = true); perr != .None { abort_slice(ex); record_failed = perr; break }
				if cerr := lfm3a_vk_shortconv_dispatch(ex, bs.conv, tokens, n, mmproj.LFM3A_CODEC_L_CACHE); cerr != .None { abort_slice(ex); record_failed = cerr; break }
				if sb.conv_pw2.dtype == .Q8_0 {
					if qerr := lfm3a_vk_quant_dispatch(ex, ds.quant_mix, tokens*n); qerr != .None { abort_slice(ex); record_failed = qerr; break }
				}
				vk.cmd_describe_dispatch(&ex.command, bytes = u64(len(sb.conv_pw2.data)))
				if perr := lfm3a_vk_gemm_dispatch(ex, bs.conv_pw2, n, n, tokens, sb.conv_pw2.dtype, barrier = true); perr != .None { abort_slice(ex); record_failed = perr; break }
			} else {
				if sb.attn_q.dtype == .Q8_0 && sb.attn_k.dtype == .Q8_0 && sb.attn_v.dtype == .Q8_0 && sb.attn_gate.dtype == .Q8_0 {
					if qerr := lfm3a_vk_quant_dispatch(ex, ds.quant_h, tokens*n); qerr != .None { abort_slice(ex); record_failed = qerr; break }
				}
				vk.cmd_describe_dispatch(&ex.command, bytes = u64(len(sb.attn_q.data)))
				if perr := lfm3a_vk_gemm_dispatch(ex, bs.q, n, n, tokens, sb.attn_q.dtype, barrier = false); perr != .None { abort_slice(ex); record_failed = perr; break }
				vk.cmd_describe_dispatch(&ex.command, bytes = u64(len(sb.attn_k.data)))
				if perr := lfm3a_vk_gemm_dispatch(ex, bs.k, kv_dim, n, tokens, sb.attn_k.dtype, barrier = false); perr != .None { abort_slice(ex); record_failed = perr; break }
				vk.cmd_describe_dispatch(&ex.command, bytes = u64(len(sb.attn_v.data)))
				if perr := lfm3a_vk_gemm_dispatch(ex, bs.v, kv_dim, n, tokens, sb.attn_v.dtype, barrier = false); perr != .None { abort_slice(ex); record_failed = perr; break }
				vk.cmd_describe_dispatch(&ex.command, bytes = u64(len(sb.attn_gate.data)))
				if perr := lfm3a_vk_gemm_dispatch(ex, bs.gate, n_head, n, tokens, sb.attn_gate.dtype, barrier = true); perr != .None { abort_slice(ex); record_failed = perr; break }
				if qerr := lfm3a_vk_qk_dispatch(ex, bs.qk, tokens, n_head, n_head_kv, head_dim, head_dim,
					base_pos, LFM3A_VK_CODEC_KV_RING_MASK, mmproj.LFM3A_CODEC_EPS, 1e6); qerr != .None { abort_slice(ex); record_failed = qerr; break }
				if aerr := lfm3a_vk_attn_dispatch(ex, bs.attn, false, tokens, n_head, n_head_kv, head_dim,
					base_pos, mmproj.LFM3A_CODEC_SWA, LFM3A_VK_CODEC_KV_RING_MASK); aerr != .None { abort_slice(ex); record_failed = aerr; break }
				if sb.attn_out.dtype == .Q8_0 {
					if qerr := lfm3a_vk_quant_dispatch(ex, ds.quant_mix, tokens*n); qerr != .None { abort_slice(ex); record_failed = qerr; break }
				}
				vk.cmd_describe_dispatch(&ex.command, bytes = u64(len(sb.attn_out.data)))
				if perr := lfm3a_vk_gemm_dispatch(ex, bs.attn_out, n, n, tokens, sb.attn_out.dtype, barrier = true); perr != .None { abort_slice(ex); record_failed = perr; break }
			}
			if rerr := lfm3a_vk_res_dispatch(ex, bs.mid, tokens, n, true, true, mmproj.LFM3A_CODEC_EPS); rerr != .None { abort_slice(ex); record_failed = rerr; break }
			if sb.ffn_gate.dtype == .Q8_0 && sb.ffn_up.dtype == .Q8_0 {
				if qerr := lfm3a_vk_quant_dispatch(ex, ds.quant_h, tokens*n); qerr != .None { abort_slice(ex); record_failed = qerr; break }
			}
			vk.cmd_describe_dispatch(&ex.command, bytes = u64(len(sb.ffn_gate.data)))
			if perr := lfm3a_vk_gemm_dispatch(ex, bs.ffn_gate, n_ff, n, tokens, sb.ffn_gate.dtype, barrier = false); perr != .None { abort_slice(ex); record_failed = perr; break }
			vk.cmd_describe_dispatch(&ex.command, bytes = u64(len(sb.ffn_up.data)))
			if perr := lfm3a_vk_gemm_dispatch(ex, bs.ffn_up, n_ff, n, tokens, sb.ffn_up.dtype, barrier = true); perr != .None { abort_slice(ex); record_failed = perr; break }
			if serr := lfm3a_vk_swiglu_dispatch(ex, ds.swiglu, tokens*n_ff); serr != .None { abort_slice(ex); record_failed = serr; break }
			if sb.ffn_down.dtype == .Q8_0 {
				if qerr := lfm3a_vk_quant_dispatch(ex, ds.quant_gate, tokens*n_ff); qerr != .None { abort_slice(ex); record_failed = qerr; break }
			}
			vk.cmd_describe_dispatch(&ex.command, bytes = u64(len(sb.ffn_down.data)))
			if perr := lfm3a_vk_gemm_dispatch(ex, bs.ffn_down, n, n_ff, tokens, sb.ffn_down.dtype, barrier = true); perr != .None { abort_slice(ex); record_failed = perr; break }
			if rerr := lfm3a_vk_res_dispatch(ex, bs.tail, tokens, n, true, true, mmproj.LFM3A_CODEC_EPS); rerr != .None { abort_slice(ex); record_failed = rerr; break }
		}
		if record_failed != .None {
			break
		}
		vk.cmd_trace_layer(&ex.command, nil)
		if end_layer == len(ds.blocks) {
			if w.out_proj.dtype == .Q8_0 {
				if qerr := lfm3a_vk_quant_dispatch(ex, ds.quant_x, tokens*n); qerr != .None { abort_slice(ex); record_failed = qerr; break }
			}
			vk.cmd_describe_dispatch(&ex.command, bytes = u64(len(w.out_proj.data)))
			if perr := lfm3a_vk_gemm_dispatch(ex, ds.out_proj, width, n, tokens, w.out_proj.dtype, barrier = true); perr != .None { abort_slice(ex); record_failed = perr; break }
			bias_params := Elementwise_Vk_Params{
				count = u32(tokens*width), width = u32(width), op = u32(Elementwise_Op.Add),
				a_stride = u32(width), b_stride = 0, out_stride = u32(width),
			}
			if berr := lfm3a_vk_dispatch_set(ex, &ex.command, "elementwise.spv", ds.out_bias,
				&bias_params, size_of(bias_params), (tokens*width + 255)/256); berr != .None { abort_slice(ex); record_failed = berr; break }
			ink_vk_cmd_barrier(&ex.command)
			ink_vk_cmd_copy(&ex.command, ex.c_polar_host, ex.c_polar, tokens*width)
			vk.cmd_barrier_host_read(&ex.command)
		}
		vk.submission_sample_end(ex.ctx, ex.command.buffer)
		vk.gpu_trace_end(ex.ctx, ex.command.buffer)
		result := vulkan.EndCommandBuffer(ex.command.buffer)
		ex.command.active = false
		ex.ctx.last_result = result
		if result != .SUCCESS {
			record_failed = .Command_Record_Failed
			break
		}
		submitted[ended] = buffer
		ended += 1
	}
	if record_failed != .None {
		return record_failed
	}
	if serr := vk.cmd_submit_chain_wait(ex.ctx, submitted[:ended], &ex.codec_chain_fence, "lfm3a codec"); serr != .None {
		return serr
	}
	for buffer in submitted[:ended] {
		vk.gpu_trace_retire(ex.ctx, buffer)
	}
	{
		tracy.zone("lfm3a.readback")
		mem.copy(raw_data(polar_out), ex.c_polar_host.mapped, tokens*width*size_of(f32))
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
