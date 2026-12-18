package model

// Vulkan vision encoder for `lfm3vl` projectors.
//
// The encoder reuses the shared Bento kernels (gemm per stored weight format,
// norm_rms, attn_gqa Block/F32, LayerNorm, depthwise conv2d, axial 2D RoPE,
// elementwise and spatial merge) and runs on the LFM3 Vulkan executor's device
// context. Its weights stay in their stored format in one device-local arena;
// activations live in a reusable device arena sized for the largest picture
// seen so far. The projected embeddings are written into a per-image
// device-local buffer so the LFM3 multimodal overlay can copy them straight
// into `x_a` without a host readback.

import "core:fmt"
import "core:math"
import "core:mem"
import "core:strings"
import "vendor:vulkan"
import cpu "../cpu"
import mmproj "../mmproj"
import quant "../quant"
import tensor "../tensor"
import vk "../vk"

VISION_VK_DEFAULT_PATCH_TOKENS :: 2048
VISION_VK_WEIGHT_ALIGN :: 256
VISION_VK_WEIGHT_TAIL :: 16
VISION_VK_STAGING_BYTES :: 16 << 20
VISION_VK_DESCRIPTOR_SETS :: 2048
VISION_VK_DESCRIPTOR_BUFFERS :: 8192

Vision_Layernorm_Params :: struct #packed {
	n:        u32,
	has_bias: u32,
	eps:      f32,
}
Vision_Rope2d_Params :: struct #packed {
	tokens:    u32,
	heads:     u32,
	head_dim:  u32,
	grid_w:    u32,
	has_norm:  u32,
	reserved:  u32,
	eps:       f32,
	freq_base: f32,
}
Vision_Conv2d_Params :: struct #packed {
	channels: u32,
	gh:       u32,
	gw:       u32,
	ksize:    u32,
	pad:      u32,
}
Vision_Elementwise_Params :: struct #packed {
	count:      u32,
	width:      u32,
	op:         u32,
	a_stride:   u32,
	b_stride:   u32,
	out_stride: u32,
	a_offset:   u32,
	b_offset:   u32,
	out_offset: u32,
}
Vision_SpatialMerge_Params :: struct #packed {
	gh:     u32,
	gw:     u32,
	merge:  u32,
	n_embd: u32,
}

#assert(size_of(Vision_Layernorm_Params) == 12)
#assert(size_of(Vision_Rope2d_Params) == 32)
#assert(size_of(Vision_Conv2d_Params) == 20)
#assert(size_of(Vision_Elementwise_Params) == 36)
#assert(size_of(Vision_SpatialMerge_Params) == 16)

Vision_Op :: enum u32 {
	Add,
	Mul,
	SwiGLU,
	GeluErf,
	GeluTanh,
}

Vision_Vk_Pipelines :: struct {
	rms_norm:      vk.Compute_Pipeline,
	layernorm:     vk.Compute_Pipeline,
	rope2d:        vk.Compute_Pipeline,
	conv2d:        vk.Compute_Pipeline,
	elementwise:   vk.Compute_Pipeline,
	spatial_merge: vk.Compute_Pipeline,
	attn:          vk.Compute_Pipeline,
}

Vision_Vk_Weights :: struct {
	patch_w0:    Gpu_Tensor,
	patch_w1:    Gpu_Tensor,
	has_w1:      bool,
	embd_norm:   Gpu_Tensor,
	mm_norm_w:   Gpu_Tensor,
	mm_norm_b:   Gpu_Tensor,
	mm0:         Gpu_Tensor,
	mm0_b:       Gpu_Tensor,
	mm2:         Gpu_Tensor,
	mm2_b:       Gpu_Tensor,
}

Vision_Vk_Block :: struct {
	is_conv:          bool,
	ln1:              Gpu_Tensor,
	ln2:              Gpu_Tensor,
	conv_in:          Gpu_Tensor,
	conv_spatial:     Gpu_Tensor,
	has_conv_spatial: bool,
	conv_out:         Gpu_Tensor,
	attn_q:           Gpu_Tensor,
	attn_k:           Gpu_Tensor,
	attn_v:           Gpu_Tensor,
	attn_out:         Gpu_Tensor,
	q_norm:           Gpu_Tensor,
	k_norm:           Gpu_Tensor,
	has_q_norm:       bool,
	has_k_norm:       bool,
	ffn_gate:         Gpu_Tensor,
	ffn_up:           Gpu_Tensor,
	ffn_down:         Gpu_Tensor,
}

Vision_Vk_Layout :: struct {
	patches: Gpu_Tensor,
	x:       Gpu_Tensor,
	h:       Gpu_Tensor,
	tmp:     Gpu_Tensor,
	q:       Gpu_Tensor,
	k:       Gpu_Tensor,
	v:       Gpu_Tensor,
	wide:    Gpu_Tensor,
	gate:    Gpu_Tensor,
	ffn:     Gpu_Tensor,
	merged:  Gpu_Tensor,
	mid:     Gpu_Tensor,
}

Vision_Vk :: struct {
	ctx:               ^vk.Compute_Context,
	allocator:         mem.Allocator,
	ready:             bool,

	n_embd:   int,
	n_ff:     int,
	n_head:   int,
	n_head_kv: int,
	head_dim: int,
	n_kv:     int,
	patch_size: int,
	merge:    int,
	hidden:   int,
	proj:     int,
	eps:      f32,
	theta:    f32,
	patch_cols: int,

	weight_buffer: vk.Buffer,
	weight_bytes:  u64,
	act_buffer:    vk.Buffer,
	act_bytes:     u64,
	cap_tokens:    int,
	layout:        Vision_Vk_Layout,
	patches_staging: vk.Buffer,
	binding_alignment: u64,

	weights: Vision_Vk_Weights,
	blocks:  []Vision_Vk_Block,

	pipes:      Vision_Vk_Pipelines,
	gemm_pipes: [tensor.DType]vk.Compute_Pipeline,
	descriptors: vk.Descriptor_Arena,
	cmd:        vk.Command_Resources,
}

Vision_Vk_Output :: struct {
	buffer:   vk.Buffer,
	bytes:    u64,
	n_tokens: int,
	n_embd:   int,
	grid_h:   int,
	grid_w:   int,
}

// vision_vk_error_string names a vision-encoder failure.
vision_vk_error_string :: proc(err: LFM3_Vk_Error) -> string {
	return lfm3_vk_error_string(err)
}

@(private)
vision_vk_load_pipeline :: proc(
	v: ^Vision_Vk,
	name: string,
	bindings: int,
	push_size: u32,
	out: ^vk.Compute_Pipeline,
) -> LFM3_Vk_Error {
	shader, shader_err := vk.load_shader(name, v.allocator, v.ctx)
	if shader_err != .None {
		return .Shader_Missing
	}
	defer vk.destroy_shader(&shader, v.allocator)
	pipeline, pipeline_err := vk.create_compute_pipeline(v.ctx, shader, bindings, push_size)
	if pipeline_err != .None {
		return .Pipeline_Failed
	}
	pipeline.profile_name = name
	out^ = pipeline
	return .None
}

@(private)
vision_vk_assign_matrix :: proc(
	v: ^Vision_Vk,
	slots: ^[dynamic]Tensor_Slot,
	cursor: ^u64,
	weight: cpu.Mat_Weight,
	used: ^[tensor.DType]bool,
	out: ^Gpu_Tensor,
) {
	if len(weight.data) == 0 {
		return
	}
	used[weight.dtype] = true
	lfm3_vk_assign_slot(slots, cursor, weight.data, weight.rows, weight.cols, weight.dtype, out, false)
}

@(private)
vision_vk_assign_vector :: proc(
	slots: ^[dynamic]Tensor_Slot,
	cursor: ^u64,
	values: []f32,
	cols: int,
	out: ^Gpu_Tensor,
) {
	if len(values) == 0 {
		return
	}
	lfm3_vk_assign_slot(slots, cursor, mem.slice_to_bytes(values), 1, cols, .F32, out, false)
}

@(private)
vision_vk_upload_weights :: proc(v: ^Vision_Vk, slots: []Tensor_Slot) -> LFM3_Vk_Error {
	staging, staging_err := vk.create_buffer(v.ctx, u64(VISION_VK_STAGING_BYTES), .Staging)
	if staging_err != .None {
		return .Buffer_Failed
	}
	defer vk.destroy_buffer(v.ctx, &staging)
	for slot in slots {
		if len(slot.data) == 0 {
			continue
		}
		if slot.dtype == .Q8_0 {
			if _, ok := quant.q8_0_gpu_byte_size(len(slot.data)); !ok {
				return .Transfer_Failed
			}
			per_chunk := int(staging.size) / quant.Q8_0_GPU_BLOCK_BYTES
			if per_chunk <= 0 {
				return .Transfer_Failed
			}
			blocks := len(slot.data) / size_of(quant.Block_Q8_0)
			raw_stride := size_of(quant.Block_Q8_0)
			for first := 0; first < blocks; first += per_chunk {
				count := min(per_chunk, blocks - first)
				src := slot.data[first*raw_stride:(first+count)*raw_stride]
				dst := (cast([^]u8)staging.mapped)[:count*quant.Q8_0_GPU_BLOCK_BYTES]
				if !quant.repack_q8_0_for_gpu_into(dst, src) {
					return .Transfer_Failed
				}
				if vk.copy_buffer(
					v.ctx,
					&v.weight_buffer,
					&staging,
					u64(count*quant.Q8_0_GPU_BLOCK_BYTES),
					slot.offset+u64(first*quant.Q8_0_GPU_BLOCK_BYTES),
					0,
				) != .None {
					return .Transfer_Failed
				}
			}
			continue
		}
		src := slot.data
		written := u64(0)
		for len(src) > 0 {
			size := min(len(src), int(staging.size))
			mem.copy(staging.mapped, raw_data(src), size)
			if vk.copy_buffer(v.ctx, &v.weight_buffer, &staging, u64(size), slot.offset+written, 0) != .None {
				return .Transfer_Failed
			}
			src = src[size:]
			written += u64(size)
		}
	}
	return .None
}

@(private)
vision_vk_alloc_region :: proc(v: ^Vision_Vk, cursor: ^u64, rows, cols: int) -> Gpu_Tensor {
	cursor^ = lfm3_vk_align_up(cursor^, v.binding_alignment)
	bytes := u64(rows) * u64(cols) * size_of(f32)
	region := Gpu_Tensor {
		offset = cursor^,
		bytes  = max(bytes, 16),
		rows   = rows,
		cols   = cols,
		dtype  = .F32,
		space  = .Acts,
	}
	cursor^ += region.bytes
	cursor^ = lfm3_vk_align_up(cursor^, v.binding_alignment)
	return region
}

@(private)
vision_vk_compute_layout :: proc(v: ^Vision_Vk, cap: int) -> Vision_Vk_Layout {
	cursor := u64(0)
	n := v.n_embd
	merged_rows := cap / (v.merge*v.merge)
	layout: Vision_Vk_Layout
	layout.patches = vision_vk_alloc_region(v, &cursor, cap, v.patch_cols)
	layout.x = vision_vk_alloc_region(v, &cursor, cap, n)
	layout.h = vision_vk_alloc_region(v, &cursor, cap, n)
	layout.tmp = vision_vk_alloc_region(v, &cursor, cap, n)
	layout.q = vision_vk_alloc_region(v, &cursor, cap, n)
	layout.k = vision_vk_alloc_region(v, &cursor, cap, v.n_kv)
	layout.v = vision_vk_alloc_region(v, &cursor, cap, v.n_kv)
	layout.wide = vision_vk_alloc_region(v, &cursor, cap, max(3*n, v.n_ff))
	layout.gate = vision_vk_alloc_region(v, &cursor, cap, v.n_ff)
	layout.ffn = vision_vk_alloc_region(v, &cursor, cap, v.n_ff)
	layout.merged = vision_vk_alloc_region(v, &cursor, merged_rows, n*v.merge*v.merge)
	layout.mid = vision_vk_alloc_region(v, &cursor, merged_rows, v.hidden)
	return layout
}

@(private)
vision_vk_ensure_capacity :: proc(v: ^Vision_Vk, needed: int) -> LFM3_Vk_Error {
	if needed <= v.cap_tokens && v.act_buffer.handle != 0 {
		return .None
	}
	new_cap := max(needed, max(v.cap_tokens*2, 256))
	new_cap = (new_cap + 63) / 64 * 64
	layout := vision_vk_compute_layout(v, new_cap)
	bytes := layout.mid.offset + layout.mid.bytes
	act, act_err := vk.create_buffer(v.ctx, bytes, .Device_Local)
	if act_err != .None {
		return .Buffer_Failed
	}
	staging_size := u64(new_cap) * u64(v.patch_cols) * size_of(f32)
	patch_staging, staging_err := vk.create_buffer(v.ctx, staging_size, .Host_Visible)
	if staging_err != .None {
		vk.destroy_buffer(v.ctx, &act)
		return .Buffer_Failed
	}
	vk.destroy_buffer(v.ctx, &v.act_buffer)
	vk.destroy_buffer(v.ctx, &v.patches_staging)
	v.act_buffer = act
	v.act_bytes = bytes
	v.layout = layout
	v.patches_staging = patch_staging
	v.cap_tokens = new_cap
	return .None
}

// vision_vk_init uploads an `lfm3vl` projector's weights to the device behind
// `ctx` and builds its pipelines, activation arena and descriptor pool. The
// context stays borrowed; destroy the encoder before the context.
vision_vk_init :: proc(
	v: ^Vision_Vk,
	ctx: ^vk.Compute_Context,
	projector: ^mmproj.Projector,
	initial_tokens := VISION_VK_DEFAULT_PATCH_TOKENS,
	allocator := context.allocator,
) -> (err: LFM3_Vk_Error) {
	if v == nil || ctx == nil || projector == nil || .Vision not_in projector.modalities ||
	   projector.vision.projector_type != .LFM3VL || projector.lfm3vl.blocks == nil {
		return .Invalid_Argument
	}
	v^ = {}
	defer if err != .None {
		vision_vk_destroy(v)
	}
	v.ctx = ctx
	v.allocator = allocator
	cfg := projector.vision
	w := &projector.lfm3vl
	if cfg.n_embd <= 0 || cfg.n_ff <= 0 || cfg.n_head <= 0 || cfg.n_head_kv <= 0 ||
	   cfg.n_embd % cfg.n_head != 0 || cfg.n_head % cfg.n_head_kv != 0 || cfg.spatial_merge_size <= 0 {
		return .Invalid_Argument
	}
	v.n_embd = cfg.n_embd
	v.n_ff = cfg.n_ff
	v.n_head = cfg.n_head
	v.n_head_kv = cfg.n_head_kv
	v.head_dim = cfg.n_embd / cfg.n_head
	v.n_kv = cfg.n_head_kv * v.head_dim
	v.patch_size = cfg.patch_size
	v.merge = cfg.spatial_merge_size
	v.patch_cols = 3*cfg.patch_size*cfg.patch_size
	v.eps = cfg.eps
	v.theta = mmproj.LFM3VL_ROPE_THETA
	v.hidden = w.mm0.rows
	v.proj = w.mm2.rows
	if v.head_dim <= 0 || v.head_dim > 256 || v.head_dim % 4 != 0 || v.patch_cols <= 0 || v.merge != 2 {
		return .Invalid_Argument
	}
	v.binding_alignment = max(ctx.caps.min_storage_buffer_offset_alignment, 16)

	// Descriptor pool and reusable submission resources.
	arena, arena_err := vk.descriptor_arena_create(ctx, VISION_VK_DESCRIPTOR_SETS, VISION_VK_DESCRIPTOR_BUFFERS)
	if arena_err != .None {
		return .Descriptor_Failed
	}
	v.descriptors = arena
	if cmd_err := vk.create_command_resources(ctx, &v.cmd); cmd_err != .None {
		vision_vk_destroy(v)
		return .Submit_Failed
	}

	// Pipelines: all shared kernels.
	vision_vk_load_pipeline(v, "norm_rms.spv", 4, size_of(Lfm3_Vk_Rms_Params), &v.pipes.rms_norm) or_return
	vision_vk_load_pipeline(v, "layernorm.spv", 4, size_of(Vision_Layernorm_Params), &v.pipes.layernorm) or_return
	vision_vk_load_pipeline(v, "rope2d.spv", 2, size_of(Vision_Rope2d_Params), &v.pipes.rope2d) or_return
	vision_vk_load_pipeline(v, "conv2d.spv", 3, size_of(Vision_Conv2d_Params), &v.pipes.conv2d) or_return
	vision_vk_load_pipeline(v, "elementwise.spv", 3, size_of(Vision_Elementwise_Params), &v.pipes.elementwise) or_return
	vision_vk_load_pipeline(v, "spatial_merge.spv", 2, size_of(Vision_SpatialMerge_Params), &v.pipes.spatial_merge) or_return
	vision_vk_load_pipeline(v, "attn_gqa_prefill_block_f32.spv", 5, size_of(Lfm3_Vk_Attn_Params), &v.pipes.attn) or_return

	slots := make([dynamic]Tensor_Slot, 0, 256, allocator)
	defer delete(slots)
	used: [tensor.DType]bool
	cursor := u64(0)
	vision_vk_assign_matrix(v, &slots, &cursor, w.patch_w0, &used, &v.weights.patch_w0)
	if w.has_patch_w1 {
		vision_vk_assign_matrix(v, &slots, &cursor, w.patch_w1, &used, &v.weights.patch_w1)
		v.weights.has_w1 = true
	}
	vision_vk_assign_vector(&slots, &cursor, w.embd_norm_w, v.n_embd, &v.weights.embd_norm)
	vision_vk_assign_vector(&slots, &cursor, w.mm_norm_w, v.n_embd, &v.weights.mm_norm_w)
	vision_vk_assign_vector(&slots, &cursor, w.mm_norm_b, v.n_embd, &v.weights.mm_norm_b)
	vision_vk_assign_matrix(v, &slots, &cursor, w.mm0, &used, &v.weights.mm0)
	vision_vk_assign_vector(&slots, &cursor, w.mm0_b, w.mm0.rows, &v.weights.mm0_b)
	vision_vk_assign_matrix(v, &slots, &cursor, w.mm2, &used, &v.weights.mm2)
	vision_vk_assign_vector(&slots, &cursor, w.mm2_b, w.mm2.rows, &v.weights.mm2_b)

	blocks := make([]Vision_Vk_Block, len(w.blocks), allocator)
	if blocks == nil {
		vision_vk_destroy(v)
		return .Out_Of_Memory
	}
	v.blocks = blocks
	for &src, i in w.blocks {
		dst := &v.blocks[i]
		dst.is_conv = src.is_conv
		vision_vk_assign_vector(&slots, &cursor, src.ln1_w, v.n_embd, &dst.ln1)
		vision_vk_assign_vector(&slots, &cursor, src.ln2_w, v.n_embd, &dst.ln2)
		if src.is_conv {
			vision_vk_assign_matrix(v, &slots, &cursor, src.conv_in, &used, &dst.conv_in)
			if len(src.conv_spatial) > 0 {
				vision_vk_assign_vector(&slots, &cursor, src.conv_spatial, 9*v.n_embd, &dst.conv_spatial)
				dst.has_conv_spatial = true
			}
			vision_vk_assign_matrix(v, &slots, &cursor, src.conv_out, &used, &dst.conv_out)
		} else {
			vision_vk_assign_matrix(v, &slots, &cursor, src.attn_q, &used, &dst.attn_q)
			vision_vk_assign_matrix(v, &slots, &cursor, src.attn_k, &used, &dst.attn_k)
			vision_vk_assign_matrix(v, &slots, &cursor, src.attn_v, &used, &dst.attn_v)
			vision_vk_assign_matrix(v, &slots, &cursor, src.attn_out, &used, &dst.attn_out)
			if len(src.q_norm) > 0 {
				vision_vk_assign_vector(&slots, &cursor, src.q_norm, v.head_dim, &dst.q_norm)
				dst.has_q_norm = true
			}
			if len(src.k_norm) > 0 {
				vision_vk_assign_vector(&slots, &cursor, src.k_norm, v.head_dim, &dst.k_norm)
				dst.has_k_norm = true
			}
		}
		vision_vk_assign_matrix(v, &slots, &cursor, src.ffn_gate, &used, &dst.ffn_gate)
		vision_vk_assign_matrix(v, &slots, &cursor, src.ffn_up, &used, &dst.ffn_up)
		vision_vk_assign_matrix(v, &slots, &cursor, src.ffn_down, &used, &dst.ffn_down)
	}

	for is_used, dtype in used {
		if !is_used {
			continue
		}
		lower := strings.to_lower(tensor.dtype_name(dtype), context.temp_allocator)
		name := fmt.tprintf("gemm_%s.spv", lower)
		vision_vk_load_pipeline(v, name, 3, size_of(vk.Gemm_Params), &v.gemm_pipes[dtype]) or_return
	}

	v.weight_bytes = lfm3_vk_align_up(cursor, 16)
	weight_buffer, weight_err := vk.create_buffer(ctx, v.weight_bytes, .Device_Local)
	if weight_err != .None {
		vision_vk_destroy(v)
		return .Buffer_Failed
	}
	v.weight_buffer = weight_buffer
	vision_vk_upload_weights(v, slots[:]) or_return

	initial := max(initial_tokens, 256)
	vision_vk_ensure_capacity(v, initial) or_return
	v.ready = true
	return .None
}

// vision_vk_destroy releases the encoder's device objects. A zeroed encoder
// and a second call are no-ops.
vision_vk_destroy :: proc(v: ^Vision_Vk) {
	if v == nil {
		return
	}
	if v.ctx != nil {
		ctx := v.ctx
		vk.destroy_compute_pipeline(ctx, &v.pipes.rms_norm)
		vk.destroy_compute_pipeline(ctx, &v.pipes.layernorm)
		vk.destroy_compute_pipeline(ctx, &v.pipes.rope2d)
		vk.destroy_compute_pipeline(ctx, &v.pipes.conv2d)
		vk.destroy_compute_pipeline(ctx, &v.pipes.elementwise)
		vk.destroy_compute_pipeline(ctx, &v.pipes.spatial_merge)
		vk.destroy_compute_pipeline(ctx, &v.pipes.attn)
		for &pipeline in v.gemm_pipes {
			vk.destroy_compute_pipeline(ctx, &pipeline)
		}
		vk.descriptor_arena_destroy(ctx, &v.descriptors)
		vk.destroy_buffer(ctx, &v.weight_buffer)
		vk.destroy_buffer(ctx, &v.act_buffer)
		vk.destroy_buffer(ctx, &v.patches_staging)
		_ = vk.destroy_command_resources(ctx, &v.cmd)
	}
	delete(v.blocks, v.allocator)
	v^ = {}
}

// vision_vk_output_destroy releases the projected embedding device buffer.
vision_vk_output_destroy :: proc(v: ^Vision_Vk, out: ^Vision_Vk_Output) {
	if out == nil {
		return
	}
	if v != nil && v.ctx != nil && out.buffer.handle != 0 {
		vk.destroy_buffer(v.ctx, &out.buffer)
	}
	out^ = {}
}

// vision_vk_output_span builds the device embedding span that injects `out`
// into the LFM3 multimodal overlay with no host copy.
vision_vk_output_span :: proc(out: ^Vision_Vk_Output, start, count: int) -> Embedding_Span {
	return Embedding_Span {
		start        = start,
		count        = count,
		rows         = nil,
		device_buffer = rawptr(&out.buffer),
		device_offset = 0,
	}
}

@(private)
vision_vk_range :: proc(v: ^Vision_Vk, t: Gpu_Tensor) -> vk.Buffer_Range {
	buffer: ^vk.Buffer
	if t.space == .Acts {
		buffer = &v.act_buffer
	} else {
		buffer = &v.weight_buffer
	}
	return vk.Buffer_Range{buffer = buffer, offset = t.offset, size = t.bytes}
}

@(private)
vision_vk_bind :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	pipeline: ^vk.Compute_Pipeline,
	parts: []vk.Buffer_Range,
) -> LFM3_Vk_Error {
	if pipeline.pipeline == 0 {
		return .Shader_Missing
	}
	set, set_err := vk.descriptor_arena_allocate(v.ctx, &v.descriptors, pipeline)
	if set_err != .None {
		return .Descriptor_Failed
	}
	if update_err := vk.update_descriptor_ranges(v.ctx, set, parts); update_err != .None {
		return .Descriptor_Failed
	}
	vk.cmd_bind_pipeline(command, pipeline)
	lfm3_vk_bind_set(command, set)
	return .None
}

@(private)
vision_vk_gemm_ranges :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	weight: Gpu_Tensor,
	input: vk.Buffer_Range,
	output: vk.Buffer_Range,
	tokens: int,
) -> LFM3_Vk_Error {
	pipeline := &v.gemm_pipes[weight.dtype]
	parts := [3]vk.Buffer_Range{vision_vk_range(v, weight), input, output}
	vision_vk_bind(v, command, pipeline, parts[:]) or_return
	params := vk.Gemm_Params {
		rows   = u32(weight.rows),
		cols   = u32(weight.cols),
		tokens = u32(tokens),
	}
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	gx := u32((weight.rows + LFM3_VK_GEMM_ROWS - 1) / LFM3_VK_GEMM_ROWS)
	gy := u32((tokens + LFM3_VK_GEMM_TILE - 1) / LFM3_VK_GEMM_TILE)
	vk.cmd_dispatch(command, gx, gy, 1, read_bytes = u64(gy) * weight.bytes)
	return .None
}

@(private)
vision_vk_gemm :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	weight: Gpu_Tensor,
	input: Gpu_Tensor,
	output: Gpu_Tensor,
	tokens: int,
) -> LFM3_Vk_Error {
	return vision_vk_gemm_ranges(
		v, command, weight, vision_vk_range(v, input), vision_vk_range(v, output), tokens,
	)
}

@(private)
vision_vk_norm_rms :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	x: Gpu_Tensor,
	weight: Gpu_Tensor,
	out: Gpu_Tensor,
	rows, cols: int,
) -> LFM3_Vk_Error {
	xr := vision_vk_range(v, x)
	wr := vision_vk_range(v, weight)
	or := vision_vk_range(v, out)
	parts := [4]vk.Buffer_Range{xr, xr, wr, or}
	vision_vk_bind(v, command, &v.pipes.rms_norm, parts[:]) or_return
	params := Lfm3_Vk_Rms_Params{n = u32(cols), eps = v.eps}
	vk.cmd_push_constants(command, &v.pipes.rms_norm, &params, size_of(params))
	vk.cmd_dispatch(command, u32(rows))
	return .None
}

@(private)
vision_vk_layernorm :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	x, weight, bias, out: Gpu_Tensor,
	rows, cols: int,
	has_bias: bool,
	eps: f32,
) -> LFM3_Vk_Error {
	bias_range := vision_vk_range(v, bias)
	if !has_bias {
		bias_range = vision_vk_range(v, x)
	}
	parts := [4]vk.Buffer_Range{
		vision_vk_range(v, x), vision_vk_range(v, weight), bias_range, vision_vk_range(v, out),
	}
	vision_vk_bind(v, command, &v.pipes.layernorm, parts[:]) or_return
	params := Vision_Layernorm_Params{n = u32(cols), has_bias = has_bias ? 1 : 0, eps = eps}
	vk.cmd_push_constants(command, &v.pipes.layernorm, &params, size_of(params))
	vk.cmd_dispatch(command, u32(rows))
	return .None
}

@(private)
vision_vk_rope2d :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	data: Gpu_Tensor,
	weight: Gpu_Tensor,
	has_norm: bool,
	tokens, heads, grid_w: int,
) -> LFM3_Vk_Error {
	wr := vision_vk_range(v, weight)
	if !has_norm {
		wr = vision_vk_range(v, data)
	}
	parts := [2]vk.Buffer_Range{vision_vk_range(v, data), wr}
	vision_vk_bind(v, command, &v.pipes.rope2d, parts[:]) or_return
	params := Vision_Rope2d_Params {
		tokens   = u32(tokens),
		heads    = u32(heads),
		head_dim = u32(v.head_dim),
		grid_w   = u32(grid_w),
		has_norm = has_norm ? 1 : 0,
		eps      = v.eps,
		freq_base = v.theta,
	}
	vk.cmd_push_constants(command, &v.pipes.rope2d, &params, size_of(params))
	vk.cmd_dispatch(command, u32(tokens))
	return .None
}

@(private)
vision_vk_conv2d :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	src, dst, kernel: Gpu_Tensor,
	channels, gh, gw: int,
) -> LFM3_Vk_Error {
	parts := [3]vk.Buffer_Range{
		vision_vk_range(v, src), vision_vk_range(v, dst), vision_vk_range(v, kernel),
	}
	vision_vk_bind(v, command, &v.pipes.conv2d, parts[:]) or_return
	params := Vision_Conv2d_Params {
		channels = u32(channels), gh = u32(gh), gw = u32(gw), ksize = 3, pad = 1,
	}
	vk.cmd_push_constants(command, &v.pipes.conv2d, &params, size_of(params))
	vk.cmd_dispatch(command, u32((channels + 63) / 64), u32(gh*gw))
	return .None
}

@(private)
vision_vk_elementwise :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	a, b, out: Gpu_Tensor,
	count: int,
	params: Vision_Elementwise_Params,
) -> LFM3_Vk_Error {
	parts := [3]vk.Buffer_Range{
		vision_vk_range(v, a), vision_vk_range(v, b), vision_vk_range(v, out),
	}
	vision_vk_bind(v, command, &v.pipes.elementwise, parts[:]) or_return
	p := params
	p.count = u32(count)
	vk.cmd_push_constants(command, &v.pipes.elementwise, &p, size_of(p))
	vk.cmd_dispatch(command, u32((count + 255) / 256))
	return .None
}

@(private)
vision_vk_spatial_merge :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	src, dst: Gpu_Tensor,
	gh, gw, n_embd: int,
) -> LFM3_Vk_Error {
	parts := [2]vk.Buffer_Range{vision_vk_range(v, src), vision_vk_range(v, dst)}
	vision_vk_bind(v, command, &v.pipes.spatial_merge, parts[:]) or_return
	params := Vision_SpatialMerge_Params {
		gh = u32(gh), gw = u32(gw), merge = u32(v.merge), n_embd = u32(n_embd),
	}
	vk.cmd_push_constants(command, &v.pipes.spatial_merge, &params, size_of(params))
	vk.cmd_dispatch(command, u32((gh/v.merge)*(gw/v.merge)))
	return .None
}

@(private)
vision_vk_attn :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	q, k, vv, out: Gpu_Tensor,
	n_tokens: int,
) -> LFM3_Vk_Error {
	parts := [5]vk.Buffer_Range{
		vision_vk_range(v, q), vision_vk_range(v, out), vision_vk_range(v, k),
		vision_vk_range(v, vv), vision_vk_range(v, q),
	}
	vision_vk_bind(v, command, &v.pipes.attn, parts[:]) or_return
	params := Lfm3_Vk_Attn_Params {
		n_tokens  = u32(n_tokens),
		n_head    = u32(v.n_head),
		n_head_kv = u32(v.n_head_kv),
		head_dim  = u32(v.head_dim),
		scale     = 1.0 / math.sqrt_f32(f32(v.head_dim)),
	}
	vk.cmd_push_constants(command, &v.pipes.attn, &params, size_of(params))
	groups := u32(v.n_head * ((n_tokens + LFM3_VK_ATTN_PREFILL_TILE - 1) / LFM3_VK_ATTN_PREFILL_TILE))
	vk.cmd_dispatch(command, groups, 1, 1)
	return .None
}

@(private)
vision_vk_flat :: proc(
	op: Vision_Op,
	count: int,
) -> Vision_Elementwise_Params {
	return Vision_Elementwise_Params{op = u32(op), count = u32(count)}
}

@(private)
vision_vk_strided :: proc(
	op: Vision_Op,
	count, width: int,
	a_stride, b_stride, out_stride: int,
	a_offset, b_offset, out_offset: int,
) -> Vision_Elementwise_Params {
	return Vision_Elementwise_Params {
		count      = u32(count),
		width      = u32(width),
		op         = u32(op),
		a_stride   = u32(a_stride),
		b_stride   = u32(b_stride),
		out_stride = u32(out_stride),
		a_offset   = u32(a_offset),
		b_offset   = u32(b_offset),
		out_offset = u32(out_offset),
	}
}

@(private)
vision_vk_record_encoder :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	out_range: vk.Buffer_Range,
	n_tok, gh, gw: int,
) -> LFM3_Vk_Error {
	l := &v.layout
	n := v.n_embd
	ff := v.n_ff
	merge := v.merge
	n_merged := (gh/merge)*(gw/merge)
	barrier := proc(command: ^vk.Command) {
		vk.cmd_barrier_compute(command)
	}

	// Patch embed: both temporal slices when present, then embedding RMSNorm.
	vision_vk_gemm(v, command, v.weights.patch_w0, l.patches, l.x, n_tok) or_return
	if v.weights.has_w1 {
		vision_vk_gemm(v, command, v.weights.patch_w1, l.patches, l.tmp, n_tok) or_return
		barrier(command)
		vision_vk_elementwise(v, command, l.x, l.tmp, l.x, n_tok*n, vision_vk_flat(.Add, n_tok*n)) or_return
	}
	barrier(command)
	vision_vk_norm_rms(v, command, l.x, v.weights.embd_norm, l.x, n_tok, n) or_return
	barrier(command)

	for &b in v.blocks {
		vision_vk_norm_rms(v, command, l.x, b.ln1, l.h, n_tok, n) or_return
		barrier(command)
		if b.is_conv {
			vision_vk_gemm(v, command, b.conv_in, l.h, l.wide, n_tok) or_return
			barrier(command)
			// first * third -> tmp
			vision_vk_elementwise(
				v, command, l.wide, l.wide, l.tmp, n_tok*n,
				vision_vk_strided(.Mul, n_tok*n, n, 3*n, 3*n, n, 0, 2*n, 0),
			) or_return
			barrier(command)
			conv_src := l.tmp
			if b.has_conv_spatial {
				vision_vk_conv2d(v, command, l.tmp, l.q, b.conv_spatial, n, gh, gw) or_return
				barrier(command)
				conv_src = l.q
			}
			// middle * conv -> tmp
			vision_vk_elementwise(
				v, command, l.wide, conv_src, l.tmp, n_tok*n,
				vision_vk_strided(.Mul, n_tok*n, n, 3*n, n, n, n, 0, 0),
			) or_return
			barrier(command)
			vision_vk_gemm(v, command, b.conv_out, l.tmp, l.h, n_tok) or_return
		} else {
			vision_vk_gemm(v, command, b.attn_q, l.h, l.q, n_tok) or_return
			vision_vk_gemm(v, command, b.attn_k, l.h, l.k, n_tok) or_return
			vision_vk_gemm(v, command, b.attn_v, l.h, l.v, n_tok) or_return
			barrier(command)
			vision_vk_rope2d(v, command, l.q, b.q_norm, b.has_q_norm, n_tok, v.n_head, gw) or_return
			vision_vk_rope2d(v, command, l.k, b.k_norm, b.has_k_norm, n_tok, v.n_head_kv, gw) or_return
			barrier(command)
			vision_vk_attn(v, command, l.q, l.k, l.v, l.tmp, n_tok) or_return
			barrier(command)
			vision_vk_gemm(v, command, b.attn_out, l.tmp, l.h, n_tok) or_return
		}
		barrier(command)
		// x += mixer
		vision_vk_elementwise(v, command, l.x, l.h, l.x, n_tok*n, vision_vk_flat(.Add, n_tok*n)) or_return
		barrier(command)

		vision_vk_norm_rms(v, command, l.x, b.ln2, l.h, n_tok, n) or_return
		barrier(command)
		vision_vk_gemm(v, command, b.ffn_gate, l.h, l.gate, n_tok) or_return
		vision_vk_gemm(v, command, b.ffn_up, l.h, l.ffn, n_tok) or_return
		barrier(command)
		vision_vk_elementwise(v, command, l.gate, l.ffn, l.ffn, n_tok*ff, vision_vk_flat(.SwiGLU, n_tok*ff)) or_return
		barrier(command)
		vision_vk_gemm(v, command, b.ffn_down, l.ffn, l.h, n_tok) or_return
		barrier(command)
		vision_vk_elementwise(v, command, l.x, l.h, l.x, n_tok*n, vision_vk_flat(.Add, n_tok*n)) or_return
		barrier(command)
	}

	// Projector: LayerNorm, 2x2 merge, mm.0, GELU, mm.2.
	vision_vk_layernorm(
		v, command, l.x, v.weights.mm_norm_w, v.weights.mm_norm_b, l.x,
		n_tok, n, true, mmproj.LFM3VL_PROJ_NORM_EPS,
	) or_return
	barrier(command)
	vision_vk_spatial_merge(v, command, l.x, l.merged, gh, gw, n) or_return
	barrier(command)
	vision_vk_gemm(v, command, v.weights.mm0, l.merged, l.mid, n_merged) or_return
	barrier(command)
	if v.weights.mm0_b.bytes > 0 {
		hidden := v.weights.mm0.rows
		vision_vk_elementwise(
			v, command, l.mid, v.weights.mm0_b, l.mid, n_merged*hidden,
			vision_vk_strided(.Add, n_merged*hidden, hidden, hidden, 0, hidden, 0, 0, 0),
		) or_return
		barrier(command)
	}
	vision_vk_elementwise(v, command, l.mid, l.mid, l.mid, n_merged*v.hidden, vision_vk_flat(.GeluErf, n_merged*v.hidden)) or_return
	barrier(command)
	vision_vk_gemm_ranges(v, command, v.weights.mm2, vision_vk_range(v, l.mid), out_range, n_merged) or_return
	if v.weights.mm2_b.bytes > 0 {
		barrier(command)
		// out buffer bias add
		proj := v.proj
		parts := [3]vk.Buffer_Range{out_range, vision_vk_range(v, v.weights.mm2_b), out_range}
		vision_vk_bind(v, command, &v.pipes.elementwise, parts[:]) or_return
		p := vision_vk_strided(.Add, n_merged*proj, proj, proj, 0, proj, 0, 0, 0)
		vk.cmd_push_constants(command, &v.pipes.elementwise, &p, size_of(p))
		vk.cmd_dispatch(command, u32((n_merged*proj + 255) / 256))
	}
	vk.cmd_barrier_compute(command)
	return .None
}

// vision_vk_encode runs one picture through the Vulkan ViT and returns the
// projected embeddings in a new device-local buffer. Release the result with
// `vision_vk_output_destroy`.
vision_vk_encode :: proc(
	v: ^Vision_Vk,
	projector: ^mmproj.Projector,
	img: mmproj.Image_RGB,
) -> (out: Vision_Vk_Output, err: LFM3_Vk_Error) {
	if v == nil || !v.ready || v.ctx == nil || projector == nil {
		return {}, .Invalid_Argument
	}
	patches, gh, gw, prep_err := mmproj.lfm3vl_prepare_patches(projector, img, context.allocator)
	if prep_err != .None {
		return {}, .Invalid_Argument
	}
	n_tok := gh*gw
	n_merged := (gh/v.merge)*(gw/v.merge)
	patch_floats := len(patches)
	defer delete(patches)

	vision_vk_ensure_capacity(v, n_tok) or_return
	if arena_err := vk.descriptor_arena_reset(v.ctx, &v.descriptors); arena_err != .None {
		return {}, .Descriptor_Failed
	}
	out_bytes := u64(n_merged) * u64(v.proj) * size_of(f32)
	out_buffer, buffer_err := vk.create_buffer(v.ctx, out_bytes, .Device_Local)
	if buffer_err != .None {
		return {}, .Buffer_Failed
	}
	out = Vision_Vk_Output {
		buffer   = out_buffer,
		bytes    = out_bytes,
		n_tokens = n_merged,
		n_embd   = v.proj,
		grid_h   = gh / v.merge,
		grid_w   = gw / v.merge,
	}
	defer if err != .None {
		vision_vk_output_destroy(v, &out)
	}

	if v.patches_staging.mapped == nil || u64(patch_floats)*size_of(f32) > v.patches_staging.size {
		err = .Buffer_Failed
		return
	}
	mem.copy(v.patches_staging.mapped, raw_data(patches), patch_floats*size_of(f32))

	command, cmd_err := vk.cmd_begin_reuse(v.ctx, &v.cmd)
	if cmd_err != .None {
		err = .Submit_Failed
		return
	}
	host_to_transfer := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.HOST_WRITE},
		dstAccessMask = {.TRANSFER_READ},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.HOST}, {.TRANSFER}, {}, 1, &host_to_transfer, 0, nil, 0, nil)
	copy := vulkan.BufferCopy {
		srcOffset = 0,
		dstOffset = vulkan.DeviceSize(v.layout.patches.offset),
		size      = vulkan.DeviceSize(u64(patch_floats) * size_of(f32)),
	}
	vulkan.CmdCopyBuffer(command.buffer, v.patches_staging.handle, v.act_buffer.handle, 1, &copy)
	transfer_to_compute := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.TRANSFER_WRITE},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &transfer_to_compute, 0, nil, 0, nil)

	out_range := vk.Buffer_Range{buffer = &out.buffer, offset = 0, size = out_bytes}
	rec_err := vision_vk_record_encoder(v, &command, out_range, n_tok, gh, gw)
	if rec_err != .None {
		vk.cmd_abandon_reuse(&command)
		err = rec_err
		return
	}
	if end_err := vk.cmd_end_and_submit_reuse(v.ctx, &command, &v.cmd); end_err != .None {
		err = .Submit_Failed
		return
	}
	if wait_err := vk.cmd_wait_reuse(v.ctx, &v.cmd); wait_err != .None {
		err = .Submit_Failed
		return
	}
	return out, .None
}
