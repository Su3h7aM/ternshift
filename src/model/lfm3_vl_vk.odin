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
VISION_VK_BALANCED_BLOCKS :: 4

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
Vision_SpatialMerge_Params :: struct #packed {
	gh:     u32,
	gw:     u32,
	merge:  u32,
	n_embd: u32,
}

#assert(size_of(Vision_Rope2d_Params) == 32)
#assert(size_of(Vision_SpatialMerge_Params) == 16)

Vision_Vk_Pipelines :: struct {
	rms_norm:      vk.Compute_Pipeline,
	res_norm:      vk.Compute_Pipeline,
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
	ds_ln1:           vulkan.DescriptorSet,
	ds_conv_in:       vulkan.DescriptorSet,
	ds_mul1:          vulkan.DescriptorSet,
	ds_conv_spatial:  vulkan.DescriptorSet,
	ds_mul2:          vulkan.DescriptorSet,
	ds_conv_out:      vulkan.DescriptorSet,
	ds_q:             vulkan.DescriptorSet,
	ds_k:             vulkan.DescriptorSet,
	ds_v:             vulkan.DescriptorSet,
	ds_rope_q:        vulkan.DescriptorSet,
	ds_rope_k:        vulkan.DescriptorSet,
	ds_attn:          vulkan.DescriptorSet,
	ds_attn_out:      vulkan.DescriptorSet,
	ds_res_mid:       vulkan.DescriptorSet,
	ds_res_tail:      vulkan.DescriptorSet,
	ds_gate:          vulkan.DescriptorSet,
	ds_up:            vulkan.DescriptorSet,
	ds_swiglu:        vulkan.DescriptorSet,
	ds_down:          vulkan.DescriptorSet,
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

Vision_Vk_Out_Slot :: struct {
	buffer:   vk.Buffer,
	bytes:    u64,
	in_use:   bool,
	ds_mm2:   vulkan.DescriptorSet,
	ds_bias:  vulkan.DescriptorSet,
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
	descriptors:   vk.Descriptor_Arena,
	chain_buffers: [LFM3_VK_PASS_SLICE_MAX]vulkan.CommandBuffer,
	chain_fence:   vulkan.Fence,
	ds_patch0:     vulkan.DescriptorSet,
	ds_patch1:   vulkan.DescriptorSet,
	ds_patch_add: vulkan.DescriptorSet,
	ds_embd_norm: vulkan.DescriptorSet,
	ds_layernorm: vulkan.DescriptorSet,
	ds_spatial_merge: vulkan.DescriptorSet,
	ds_mm0: vulkan.DescriptorSet,
	ds_mm0_bias_gelu: vulkan.DescriptorSet,
	out_slots: [dynamic]^Vision_Vk_Out_Slot,
}

Vision_Vk_Output :: struct {
	slot:     rawptr,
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
vision_vk_make_set :: proc(
	v: ^Vision_Vk,
	pipeline: ^vk.Compute_Pipeline,
	parts: []vk.Buffer_Range,
) -> (set: vulkan.DescriptorSet, err: LFM3_Vk_Error) {
	if pipeline.pipeline == 0 {
		return {}, .Shader_Missing
	}
	vk_err: vk.Vk_Error
	set, vk_err = vk.descriptor_arena_allocate(v.ctx, &v.descriptors, pipeline)
	if vk_err != .None {
		return {}, .Descriptor_Failed
	}
	if vk_err = vk.update_descriptor_ranges(v.ctx, set, parts); vk_err != .None {
		return {}, .Descriptor_Failed
	}
	return set, .None
}

@(private)
vision_vk_build_out_slot :: proc(v: ^Vision_Vk, slot: ^Vision_Vk_Out_Slot) -> LFM3_Vk_Error {
	out_range := vk.Buffer_Range{buffer = &slot.buffer, offset = 0, size = slot.bytes}
	parts := [3]vk.Buffer_Range{
		vision_vk_range(v, v.weights.mm2), vision_vk_range(v, v.layout.mid), out_range,
	}
	slot.ds_mm2 = vision_vk_make_set(v, &v.gemm_pipes[v.weights.mm2.dtype], parts[:]) or_return
	bias_range := out_range
	if v.weights.mm2_b.bytes > 0 {
		bias_range = vision_vk_range(v, v.weights.mm2_b)
	}
	bparts := [3]vk.Buffer_Range{out_range, bias_range, out_range}
	slot.ds_bias = vision_vk_make_set(v, &v.pipes.elementwise, bparts[:]) or_return
	return .None
}

@(private)
vision_vk_build_descriptors :: proc(v: ^Vision_Vk) -> LFM3_Vk_Error {
	l := &v.layout
	w := &v.weights

	parts_patch0 := [3]vk.Buffer_Range{
		vision_vk_range(v, w.patch_w0), vision_vk_range(v, l.patches), vision_vk_range(v, l.x),
	}
	v.ds_patch0 = vision_vk_make_set(v, &v.gemm_pipes[w.patch_w0.dtype], parts_patch0[:]) or_return
	if w.has_w1 {
		parts_patch1 := [3]vk.Buffer_Range{
			vision_vk_range(v, w.patch_w1), vision_vk_range(v, l.patches), vision_vk_range(v, l.tmp),
		}
		v.ds_patch1 = vision_vk_make_set(v, &v.gemm_pipes[w.patch_w1.dtype], parts_patch1[:]) or_return
	}
	parts_patch_add := [3]vk.Buffer_Range{
		vision_vk_range(v, l.x), vision_vk_range(v, l.tmp), vision_vk_range(v, l.x),
	}
	v.ds_patch_add = vision_vk_make_set(v, &v.pipes.elementwise, parts_patch_add[:]) or_return
	parts_embd := [4]vk.Buffer_Range{
		vision_vk_range(v, l.x), vision_vk_range(v, l.x),
		vision_vk_range(v, w.embd_norm), vision_vk_range(v, l.x),
	}
	v.ds_embd_norm = vision_vk_make_set(v, &v.pipes.rms_norm, parts_embd[:]) or_return

	parts_ln := [4]vk.Buffer_Range{
		vision_vk_range(v, l.x), vision_vk_range(v, w.mm_norm_w),
		vision_vk_range(v, w.mm_norm_b), vision_vk_range(v, l.x),
	}
	v.ds_layernorm = vision_vk_make_set(v, &v.pipes.layernorm, parts_ln[:]) or_return
	parts_merge := [2]vk.Buffer_Range{vision_vk_range(v, l.x), vision_vk_range(v, l.merged)}
	v.ds_spatial_merge = vision_vk_make_set(v, &v.pipes.spatial_merge, parts_merge[:]) or_return
	parts_mm0 := [3]vk.Buffer_Range{
		vision_vk_range(v, w.mm0), vision_vk_range(v, l.merged), vision_vk_range(v, l.mid),
	}
	v.ds_mm0 = vision_vk_make_set(v, &v.gemm_pipes[w.mm0.dtype], parts_mm0[:]) or_return
	mm0_b := l.mid
	if w.mm0_b.bytes > 0 {
		mm0_b = w.mm0_b
	}
	parts_mm0_bias := [3]vk.Buffer_Range{
		vision_vk_range(v, l.mid), vision_vk_range(v, mm0_b), vision_vk_range(v, l.mid),
	}
	v.ds_mm0_bias_gelu = vision_vk_make_set(v, &v.pipes.elementwise, parts_mm0_bias[:]) or_return

	for &b, index in v.blocks {
		if index == 0 {
			ln1_parts := [4]vk.Buffer_Range{
				vision_vk_range(v, l.x), vision_vk_range(v, l.x),
				vision_vk_range(v, b.ln1), vision_vk_range(v, l.h),
			}
			b.ds_ln1 = vision_vk_make_set(v, &v.pipes.rms_norm, ln1_parts[:]) or_return
		}
		if b.is_conv {
			p := [3]vk.Buffer_Range{
				vision_vk_range(v, b.conv_in), vision_vk_range(v, l.h), vision_vk_range(v, l.wide),
			}
			b.ds_conv_in = vision_vk_make_set(v, &v.gemm_pipes[b.conv_in.dtype], p[:]) or_return
			mul1 := [3]vk.Buffer_Range{
				vision_vk_range(v, l.wide), vision_vk_range(v, l.wide), vision_vk_range(v, l.tmp),
			}
			b.ds_mul1 = vision_vk_make_set(v, &v.pipes.elementwise, mul1[:]) or_return
			if b.has_conv_spatial {
				sp := [5]vk.Buffer_Range{
					vision_vk_range(v, l.tmp), vision_vk_range(v, b.conv_spatial),
					vision_vk_range(v, l.tmp), vision_vk_range(v, l.q), vision_vk_range(v, l.tmp),
				}
				b.ds_conv_spatial = vision_vk_make_set(v, &v.pipes.conv2d, sp[:]) or_return
			}
			conv_src := l.tmp
			if b.has_conv_spatial {
				conv_src = l.q
			}
			mul2 := [3]vk.Buffer_Range{
				vision_vk_range(v, l.wide), vision_vk_range(v, conv_src), vision_vk_range(v, l.tmp),
			}
			b.ds_mul2 = vision_vk_make_set(v, &v.pipes.elementwise, mul2[:]) or_return
			outp := [3]vk.Buffer_Range{
				vision_vk_range(v, b.conv_out), vision_vk_range(v, l.tmp), vision_vk_range(v, l.h),
			}
			b.ds_conv_out = vision_vk_make_set(v, &v.gemm_pipes[b.conv_out.dtype], outp[:]) or_return
		} else {
			qparts := [3]vk.Buffer_Range{
				vision_vk_range(v, b.attn_q), vision_vk_range(v, l.h), vision_vk_range(v, l.q),
			}
			b.ds_q = vision_vk_make_set(v, &v.gemm_pipes[b.attn_q.dtype], qparts[:]) or_return
			kparts := [3]vk.Buffer_Range{
				vision_vk_range(v, b.attn_k), vision_vk_range(v, l.h), vision_vk_range(v, l.k),
			}
			b.ds_k = vision_vk_make_set(v, &v.gemm_pipes[b.attn_k.dtype], kparts[:]) or_return
			vparts := [3]vk.Buffer_Range{
				vision_vk_range(v, b.attn_v), vision_vk_range(v, l.h), vision_vk_range(v, l.v),
			}
			b.ds_v = vision_vk_make_set(v, &v.gemm_pipes[b.attn_v.dtype], vparts[:]) or_return
			q_norm := l.q
			if b.has_q_norm {
				q_norm = b.q_norm
			}
			fq := [2]vk.Buffer_Range{vision_vk_range(v, l.q), vision_vk_range(v, q_norm)}
			b.ds_rope_q = vision_vk_make_set(v, &v.pipes.rope2d, fq[:]) or_return
			k_norm := l.k
			if b.has_k_norm {
				k_norm = b.k_norm
			}
			fk := [2]vk.Buffer_Range{vision_vk_range(v, l.k), vision_vk_range(v, k_norm)}
			b.ds_rope_k = vision_vk_make_set(v, &v.pipes.rope2d, fk[:]) or_return
			ap := [5]vk.Buffer_Range{
				vision_vk_range(v, l.q), vision_vk_range(v, l.tmp), vision_vk_range(v, l.k),
				vision_vk_range(v, l.v), vision_vk_range(v, l.q),
			}
			b.ds_attn = vision_vk_make_set(v, &v.pipes.attn, ap[:]) or_return
			ao := [3]vk.Buffer_Range{
				vision_vk_range(v, b.attn_out), vision_vk_range(v, l.tmp), vision_vk_range(v, l.h),
			}
			b.ds_attn_out = vision_vk_make_set(v, &v.gemm_pipes[b.attn_out.dtype], ao[:]) or_return
		}
		res_mid := [6]vk.Buffer_Range{
			vision_vk_range(v, l.h), vision_vk_range(v, l.x), vision_vk_range(v, l.x),
			vision_vk_range(v, b.ln2), vision_vk_range(v, l.tmp), vision_vk_range(v, l.h),
		}
		b.ds_res_mid = vision_vk_make_set(v, &v.pipes.res_norm, res_mid[:]) or_return
		next_ln := b.ln1
		if index + 1 < len(v.blocks) {
			next_ln = v.blocks[index + 1].ln1
		}
		res_tail := [6]vk.Buffer_Range{
			vision_vk_range(v, l.q), vision_vk_range(v, l.tmp), vision_vk_range(v, l.x),
			vision_vk_range(v, next_ln), vision_vk_range(v, l.x), vision_vk_range(v, l.h),
		}
		b.ds_res_tail = vision_vk_make_set(v, &v.pipes.res_norm, res_tail[:]) or_return
		gate := [3]vk.Buffer_Range{
			vision_vk_range(v, b.ffn_gate), vision_vk_range(v, l.h), vision_vk_range(v, l.gate),
		}
		b.ds_gate = vision_vk_make_set(v, &v.gemm_pipes[b.ffn_gate.dtype], gate[:]) or_return
		up := [3]vk.Buffer_Range{
			vision_vk_range(v, b.ffn_up), vision_vk_range(v, l.h), vision_vk_range(v, l.ffn),
		}
		b.ds_up = vision_vk_make_set(v, &v.gemm_pipes[b.ffn_up.dtype], up[:]) or_return
		sw := [3]vk.Buffer_Range{
			vision_vk_range(v, l.gate), vision_vk_range(v, l.ffn), vision_vk_range(v, l.ffn),
		}
		b.ds_swiglu = vision_vk_make_set(v, &v.pipes.elementwise, sw[:]) or_return
		down := [3]vk.Buffer_Range{
			vision_vk_range(v, b.ffn_down), vision_vk_range(v, l.ffn), vision_vk_range(v, l.q),
		}
		b.ds_down = vision_vk_make_set(v, &v.gemm_pipes[b.ffn_down.dtype], down[:]) or_return
	}
	for slot in v.out_slots {
		vision_vk_build_out_slot(v, slot) or_return
	}
	return .None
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
	if reset_err := vk.descriptor_arena_reset(v.ctx, &v.descriptors); reset_err != .None {
		vk.destroy_buffer(v.ctx, &act)
		vk.destroy_buffer(v.ctx, &patch_staging)
		return .Descriptor_Failed
	}
	vk.destroy_buffer(v.ctx, &v.act_buffer)
	vk.destroy_buffer(v.ctx, &v.patches_staging)
	v.act_buffer = act
	v.act_bytes = bytes
	v.layout = layout
	v.patches_staging = patch_staging
	v.cap_tokens = new_cap
	vision_vk_build_descriptors(v) or_return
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
	alloc_info := vulkan.CommandBufferAllocateInfo {
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = ctx.command_pool,
		level              = .PRIMARY,
		commandBufferCount = u32(len(v.chain_buffers)),
	}
	if result := vulkan.AllocateCommandBuffers(ctx.device, &alloc_info, &v.chain_buffers[0]); result != .SUCCESS {
		ctx.last_result = result
		return .Submit_Failed
	}
	fence_info := vulkan.FenceCreateInfo {
		sType = .FENCE_CREATE_INFO,
	}
	if result := vulkan.CreateFence(ctx.device, &fence_info, nil, &v.chain_fence); result != .SUCCESS {
		ctx.last_result = result
		return .Submit_Failed
	}

	// Pipelines: all shared kernels.
	vision_vk_load_pipeline(v, "norm_rms.spv", 4, size_of(Lfm3_Vk_Rms_Params), &v.pipes.rms_norm) or_return
	vision_vk_load_pipeline(v, "norm_residual.spv", 6, size_of(Lfm3_Vk_Res_Params), &v.pipes.res_norm) or_return
	vision_vk_load_pipeline(v, "layernorm.spv", 4, size_of(Layernorm_Vk_Params), &v.pipes.layernorm) or_return
	vision_vk_load_pipeline(v, "rope2d.spv", 2, size_of(Vision_Rope2d_Params), &v.pipes.rope2d) or_return
	vision_vk_load_pipeline(v, "conv2d.spv", 5, size_of(Conv2d_Vk_Params), &v.pipes.conv2d) or_return
	vision_vk_load_pipeline(v, "elementwise.spv", 3, size_of(Elementwise_Vk_Params), &v.pipes.elementwise) or_return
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

	v.out_slots = make([dynamic]^Vision_Vk_Out_Slot, 0, 2, allocator)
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
		vk.destroy_compute_pipeline(ctx, &v.pipes.res_norm)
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
		for slot in v.out_slots {
			vk.destroy_buffer(ctx, &slot.buffer)
			free(slot, v.allocator)
		}
		if v.chain_fence != 0 {
			vulkan.DestroyFence(ctx.device, v.chain_fence, nil)
		}
		if v.chain_buffers[0] != nil {
			vulkan.FreeCommandBuffers(ctx.device, ctx.command_pool, u32(len(v.chain_buffers)), &v.chain_buffers[0])
		}
	}
	delete(v.out_slots)
	delete(v.blocks, v.allocator)
	v^ = {}
}

// vision_vk_output_destroy returns the projected embedding slot to the
// encoder's reuse pool.
vision_vk_output_destroy :: proc(v: ^Vision_Vk, out: ^Vision_Vk_Output) {
	if out == nil {
		return
	}
	if out.slot != nil {
		slot := (^Vision_Vk_Out_Slot)(out.slot)
		slot.in_use = false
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
vision_vk_use :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	pipeline: ^vk.Compute_Pipeline,
	set: vulkan.DescriptorSet,
) -> LFM3_Vk_Error {
	if pipeline.pipeline == 0 {
		return .Shader_Missing
	}
	vk.cmd_bind_pipeline(command, pipeline)
	lfm3_vk_bind_set(command, set)
	return .None
}

@(private)
vision_vk_gemm_set :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	weight: Gpu_Tensor,
	set: vulkan.DescriptorSet,
	tokens: int,
) -> LFM3_Vk_Error {
	pipeline := &v.gemm_pipes[weight.dtype]
	vision_vk_use(v, command, pipeline, set) or_return
	params := vk.Gemm_Params{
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
vision_vk_norm_rms_set :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	rows, cols: int,
) -> LFM3_Vk_Error {
	pipeline := &v.pipes.rms_norm
	vision_vk_use(v, command, pipeline, set) or_return
	params := Lfm3_Vk_Rms_Params{n = u32(cols), eps = v.eps}
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	vk.cmd_dispatch(command, u32(rows))
	return .None
}

@(private)
vision_vk_res_norm_set :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	rows: int,
	has_next: bool,
) -> LFM3_Vk_Error {
	pipeline := &v.pipes.res_norm
	vision_vk_use(v, command, pipeline, set) or_return
	params := Lfm3_Vk_Res_Params{
		n        = u32(v.n_embd),
		has_post = 0,
		has_next = has_next ? 1 : 0,
		eps      = v.eps,
	}
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	vk.cmd_dispatch(command, u32(rows))
	return .None
}

@(private)
vision_vk_layernorm_set :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	rows, cols: int,
	has_bias: bool,
	eps: f32,
) -> LFM3_Vk_Error {
	pipeline := &v.pipes.layernorm
	vision_vk_use(v, command, pipeline, set) or_return
	params := Layernorm_Vk_Params{n = u32(cols), has_bias = has_bias ? 1 : 0, eps = eps}
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	vk.cmd_dispatch(command, u32(rows))
	return .None
}

@(private)
vision_vk_rope2d_set :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	has_norm: bool,
	tokens, heads, grid_w: int,
) -> LFM3_Vk_Error {
	pipeline := &v.pipes.rope2d
	vision_vk_use(v, command, pipeline, set) or_return
	params := Vision_Rope2d_Params {
		tokens    = u32(tokens),
		heads     = u32(heads),
		head_dim  = u32(v.head_dim),
		grid_w    = u32(grid_w),
		has_norm  = has_norm ? 1 : 0,
		eps       = v.eps,
		freq_base = v.theta,
	}
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	vk.cmd_dispatch(command, u32(tokens))
	return .None
}

@(private)
vision_vk_conv2d_set :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	channels, gh, gw: int,
) -> LFM3_Vk_Error {
	pipeline := &v.pipes.conv2d
	vision_vk_use(v, command, pipeline, set) or_return
	params := Conv2d_Vk_Params {
		in_h = u32(gh), in_w = u32(gw), cin = u32(channels), cout = u32(channels),
		groups = u32(channels), kh = 3, kw = 3, stride_h = 1, stride_w = 1,
		pad_top = 1, pad_left = 1, out_h = u32(gh), out_w = u32(gw),
		has_prev = 0, has_bias = 0, weight_col_major = 1,
	}
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	vk.cmd_dispatch(command, u32((gh*gw*channels + 63) / 64))
	return .None
}

@(private)
vision_vk_elementwise_set :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	params: Elementwise_Vk_Params,
) -> LFM3_Vk_Error {
	pipeline := &v.pipes.elementwise
	vision_vk_use(v, command, pipeline, set) or_return
	p := params
	vk.cmd_push_constants(command, pipeline, &p, size_of(p))
	vk.cmd_dispatch(command, u32((int(p.count) + 255) / 256))
	return .None
}

@(private)
vision_vk_spatial_merge_set :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	gh, gw, n_embd: int,
) -> LFM3_Vk_Error {
	pipeline := &v.pipes.spatial_merge
	vision_vk_use(v, command, pipeline, set) or_return
	params := Vision_SpatialMerge_Params {
		gh = u32(gh), gw = u32(gw), merge = u32(v.merge), n_embd = u32(n_embd),
	}
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	vk.cmd_dispatch(command, u32((gh/v.merge)*(gw/v.merge)))
	return .None
}

@(private)
vision_vk_attn_set :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	n_tokens: int,
) -> LFM3_Vk_Error {
	pipeline := &v.pipes.attn
	vision_vk_use(v, command, pipeline, set) or_return
	params := Lfm3_Vk_Attn_Params {
		n_tokens  = u32(n_tokens),
		n_head    = u32(v.n_head),
		n_head_kv = u32(v.n_head_kv),
		head_dim  = u32(v.head_dim),
		scale     = 1.0 / math.sqrt_f32(f32(v.head_dim)),
	}
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	groups := u32(v.n_head * ((n_tokens + LFM3_VK_ATTN_PREFILL_TILE - 1) / LFM3_VK_ATTN_PREFILL_TILE))
	vk.cmd_dispatch(command, groups, 1, 1)
	return .None
}

@(private)
vision_vk_flat :: proc(
	op: Elementwise_Op,
	count: int,
) -> Elementwise_Vk_Params {
	return Elementwise_Vk_Params{op = u32(op), count = u32(count)}
}

@(private)
vision_vk_strided :: proc(
	op: Elementwise_Op,
	count, width: int,
	a_stride, b_stride, out_stride: int,
	a_offset, b_offset, out_offset: int,
) -> Elementwise_Vk_Params {
	return Elementwise_Vk_Params {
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
vision_vk_record_patch :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	n_tok: int,
) -> LFM3_Vk_Error {
	n := v.n_embd
	vision_vk_gemm_set(v, command, v.weights.patch_w0, v.ds_patch0, n_tok) or_return
	if v.weights.has_w1 {
		vision_vk_gemm_set(v, command, v.weights.patch_w1, v.ds_patch1, n_tok) or_return
		vk.cmd_barrier_compute(command)
		vision_vk_elementwise_set(
			v, command, v.ds_patch_add, vision_vk_flat(.Add, n_tok*n),
		) or_return
	}
	vk.cmd_barrier_compute(command)
	vision_vk_norm_rms_set(v, command, v.ds_embd_norm, n_tok, n) or_return
	vk.cmd_barrier_compute(command)
	return .None
}

@(private)
vision_vk_record_block :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	block_index, n_tok, gh, gw: int,
) -> LFM3_Vk_Error {
	b := &v.blocks[block_index]
	n := v.n_embd
	ff := v.n_ff

	if block_index == 0 {
		vision_vk_norm_rms_set(v, command, b.ds_ln1, n_tok, n) or_return
		vk.cmd_barrier_compute(command)
	}
	if b.is_conv {
		vision_vk_gemm_set(v, command, b.conv_in, b.ds_conv_in, n_tok) or_return
		vk.cmd_barrier_compute(command)
		vision_vk_elementwise_set(
			v, command, b.ds_mul1,
			vision_vk_strided(.Mul, n_tok*n, n, 3*n, 3*n, n, 0, 2*n, 0),
		) or_return
		vk.cmd_barrier_compute(command)
		if b.has_conv_spatial {
			vision_vk_conv2d_set(v, command, b.ds_conv_spatial, n, gh, gw) or_return
			vk.cmd_barrier_compute(command)
		}
		vision_vk_elementwise_set(
			v, command, b.ds_mul2,
			vision_vk_strided(.Mul, n_tok*n, n, 3*n, n, n, n, 0, 0),
		) or_return
		vk.cmd_barrier_compute(command)
		vision_vk_gemm_set(v, command, b.conv_out, b.ds_conv_out, n_tok) or_return
		vk.cmd_barrier_compute(command)
	} else {
		vision_vk_gemm_set(v, command, b.attn_q, b.ds_q, n_tok) or_return
		vision_vk_gemm_set(v, command, b.attn_k, b.ds_k, n_tok) or_return
		vision_vk_gemm_set(v, command, b.attn_v, b.ds_v, n_tok) or_return
		vk.cmd_barrier_compute(command)
		vision_vk_rope2d_set(v, command, b.ds_rope_q, b.has_q_norm, n_tok, v.n_head, gw) or_return
		vision_vk_rope2d_set(v, command, b.ds_rope_k, b.has_k_norm, n_tok, v.n_head_kv, gw) or_return
		vk.cmd_barrier_compute(command)
		vision_vk_attn_set(v, command, b.ds_attn, n_tok) or_return
		vk.cmd_barrier_compute(command)
		vision_vk_gemm_set(v, command, b.attn_out, b.ds_attn_out, n_tok) or_return
		vk.cmd_barrier_compute(command)
	}
	vision_vk_res_norm_set(v, command, b.ds_res_mid, n_tok, true) or_return
	vk.cmd_barrier_compute(command)
	vision_vk_gemm_set(v, command, b.ffn_gate, b.ds_gate, n_tok) or_return
	vision_vk_gemm_set(v, command, b.ffn_up, b.ds_up, n_tok) or_return
	vk.cmd_barrier_compute(command)
	vision_vk_elementwise_set(
		v, command, b.ds_swiglu, vision_vk_flat(.SwiGLU, n_tok*ff),
	) or_return
	vk.cmd_barrier_compute(command)
	vision_vk_gemm_set(v, command, b.ffn_down, b.ds_down, n_tok) or_return
	vk.cmd_barrier_compute(command)
	vision_vk_res_norm_set(
		v, command, b.ds_res_tail, n_tok, block_index + 1 < len(v.blocks),
	) or_return
	vk.cmd_barrier_compute(command)
	return .None
}

@(private)
vision_vk_record_projector :: proc(
	v: ^Vision_Vk,
	command: ^vk.Command,
	slot: ^Vision_Vk_Out_Slot,
	n_tok, gh, gw: int,
) -> LFM3_Vk_Error {
	merge := v.merge
	n_merged := (gh/merge)*(gw/merge)
	vision_vk_layernorm_set(
		v, command, v.ds_layernorm, n_tok, v.n_embd, true, mmproj.LFM3VL_PROJ_NORM_EPS,
	) or_return
	vk.cmd_barrier_compute(command)
	vision_vk_spatial_merge_set(v, command, v.ds_spatial_merge, gh, gw, v.n_embd) or_return
	vk.cmd_barrier_compute(command)
	vision_vk_gemm_set(v, command, v.weights.mm0, v.ds_mm0, n_merged) or_return
	vk.cmd_barrier_compute(command)
	hidden := v.weights.mm0.rows
	gelu := vision_vk_strided(.AddGeluErf, n_merged*hidden, hidden, hidden, 0, hidden, 0, 0, 0)
	if v.weights.mm0_b.bytes == 0 {
		gelu.op = u32(Elementwise_Op.GeluErf)
	}
	vision_vk_elementwise_set(v, command, v.ds_mm0_bias_gelu, gelu) or_return
	vk.cmd_barrier_compute(command)
	vision_vk_gemm_set(v, command, v.weights.mm2, slot.ds_mm2, n_merged) or_return
	vk.cmd_barrier_compute(command)
	if v.weights.mm2_b.bytes > 0 {
		proj := v.proj
		vision_vk_elementwise_set(
			v, command, slot.ds_bias,
			vision_vk_strided(.Add, n_merged*proj, proj, proj, 0, proj, 0, 0, 0),
		) or_return
	}
	vk.cmd_barrier_compute(command)
	return .None
}

@(private)
vision_vk_acquire_out_slot :: proc(v: ^Vision_Vk, bytes: u64) -> (slot: ^Vision_Vk_Out_Slot, err: LFM3_Vk_Error) {
	for slot_candidate in v.out_slots {
		if slot_candidate.in_use {
			continue
		}
		if slot_candidate.bytes >= bytes {
			slot_candidate.in_use = true
			return slot_candidate, .None
		}
		vk.destroy_buffer(v.ctx, &slot_candidate.buffer)
		buf, buf_err := vk.create_buffer(v.ctx, bytes, .Device_Local)
		if buf_err != .None {
			return nil, .Buffer_Failed
		}
		slot_candidate.buffer = buf
		slot_candidate.bytes = bytes
		vision_vk_build_out_slot(v, slot_candidate) or_return
		slot_candidate.in_use = true
		return slot_candidate, .None
	}
	slot = new(Vision_Vk_Out_Slot, v.allocator)
	if slot == nil {
		return nil, .Out_Of_Memory
	}
	buf, buf_err := vk.create_buffer(v.ctx, bytes, .Device_Local)
	if buf_err != .None {
		free(slot, v.allocator)
		return nil, .Buffer_Failed
	}
	slot.buffer = buf
	slot.bytes = bytes
	if _, append_err := append(&v.out_slots, slot); append_err != nil {
		vk.destroy_buffer(v.ctx, &buf)
		free(slot, v.allocator)
		return nil, .Out_Of_Memory
	}
	if build_err := vision_vk_build_out_slot(v, slot); build_err != .None {
		pop(&v.out_slots)
		vk.destroy_buffer(v.ctx, &buf)
		free(slot, v.allocator)
		return nil, build_err
	}
	slot.in_use = true
	return slot, .None
}

@(private)
vision_vk_chain_begin :: proc(v: ^Vision_Vk, index: int) -> (command: vk.Command, err: LFM3_Vk_Error) {
	if index < 0 || index >= len(v.chain_buffers) || v.chain_buffers[index] == nil {
		return {}, .Submit_Failed
	}
	buffer := v.chain_buffers[index]
	if result := vulkan.ResetCommandBuffer(buffer, {}); result != .SUCCESS {
		v.ctx.last_result = result
		return {}, .Submit_Failed
	}
	begin_info := vulkan.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
	}
	if result := vulkan.BeginCommandBuffer(buffer, &begin_info); result != .SUCCESS {
		v.ctx.last_result = result
		return {}, .Submit_Failed
	}
	vk.metrics_cmd_begin(v.ctx, buffer, phase = .Split)
	return vk.Command{ctx = v.ctx, buffer = buffer, active = true}, .None
}

@(private)
vision_vk_chain_end :: proc(v: ^Vision_Vk, command: ^vk.Command) -> LFM3_Vk_Error {
	vk.metrics_cmd_end(v.ctx, command.buffer)
	result := vulkan.EndCommandBuffer(command.buffer)
	command.active = false
	v.ctx.last_result = result
	if result != .SUCCESS {
		return .Submit_Failed
	}
	return .None
}

@(private)
vision_vk_chain_abort :: proc(v: ^Vision_Vk, command: ^vk.Command) {
	if command.active {
		vk.metrics_cmd_discard(v.ctx, command.buffer)
		_ = vulkan.ResetCommandBuffer(command.buffer, {})
		command.active = false
	}
}

// vision_vk_encode runs one picture through the Vulkan ViT and returns the
// projected embeddings in a pooled device-local buffer. Release the result with
// `vision_vk_output_destroy` to return the buffer to the pool.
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
	out_bytes := u64(n_merged) * u64(v.proj) * size_of(f32)
	slot, slot_err := vision_vk_acquire_out_slot(v, out_bytes)
	if slot_err != .None {
		return {}, slot_err
	}
	out = Vision_Vk_Output {
		slot     = rawptr(slot),
		buffer   = slot.buffer,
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

	// Always slice into short command buffers (patch, 4-block slices, projector)
	// and submit the chain behind one final fence wait so neither Performance
	// submits all blocks at once nor Balanced stalls on a fence per slice.
	max_block_slices := LFM3_VK_PASS_SLICE_MAX - 2
	slice_blocks := VISION_VK_BALANCED_BLOCKS
	minimum := (len(v.blocks) + max_block_slices - 1) / max_block_slices
	slice_blocks = max(slice_blocks, minimum)
	submitted: [LFM3_VK_PASS_SLICE_MAX]vulkan.CommandBuffer
	ended := 0

	command, cmd_err := vision_vk_chain_begin(v, ended)
	if cmd_err != .None {
		err = cmd_err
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

	rec_err := vision_vk_record_patch(v, &command, n_tok)
	if rec_err != .None {
		vision_vk_chain_abort(v, &command)
		err = rec_err
		return
	}
	if end_err := vision_vk_chain_end(v, &command); end_err != .None {
		err = end_err
		return
	}
	submitted[ended] = command.buffer
	ended += 1

	for start := 0; start < len(v.blocks); start += slice_blocks {
		command, cmd_err = vision_vk_chain_begin(v, ended)
		if cmd_err != .None {
			rec_err = cmd_err
			break
		}
		end := min(start + slice_blocks, len(v.blocks))
		for block_index in start ..< end {
			rec_err = vision_vk_record_block(v, &command, block_index, n_tok, gh, gw)
			if rec_err != .None {
				vision_vk_chain_abort(v, &command)
				break
			}
		}
		if rec_err != .None {
			break
		}
		if end_err := vision_vk_chain_end(v, &command); end_err != .None {
			rec_err = end_err
			break
		}
		submitted[ended] = command.buffer
		ended += 1
	}

	if rec_err == .None {
		command, cmd_err = vision_vk_chain_begin(v, ended)
		if cmd_err != .None {
			rec_err = cmd_err
		} else {
			rec_err = vision_vk_record_projector(v, &command, slot, n_tok, gh, gw)
			if rec_err != .None {
				vision_vk_chain_abort(v, &command)
			} else if end_err := vision_vk_chain_end(v, &command); end_err != .None {
				rec_err = end_err
			} else {
				submitted[ended] = command.buffer
				ended += 1
			}
		}
	}

	if rec_err != .None {
		for buffer in submitted[:ended] {
			vk.metrics_cmd_discard(v.ctx, buffer)
		}
		err = rec_err
		return
	}
	if submit_err := vk.cmd_submit_chain_wait(v.ctx, submitted[:ended], &v.chain_fence, "vision"); submit_err != .None {
		err = .Submit_Failed
		return
	}
	for buffer in submitted[:ended] {
		vk.metrics_cmd_retire(v.ctx, buffer)
	}
	return
}
