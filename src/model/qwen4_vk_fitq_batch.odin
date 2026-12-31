package model

import "core:mem"
import quant "../quant"
import vk "../vk"

// Qwen4_Vk_Fitq_Batch owns the multi-row FITQ 2.0 compute pipelines and
// device-local scratch buffers used by batched prefill.
Qwen4_Vk_Fitq_Batch :: struct {
	allocator: mem.Allocator,
	max_rows:  int,
	max_k:     int,
	max_n:     int,

	gemm:          [quant.Fitq_Code]vk.Compute_Pipeline,
	gemm_ok:       [quant.Fitq_Code]bool,
	gemm16:        [quant.Fitq_Code]vk.Compute_Pipeline,
	gemm16_ok:     [quant.Fitq_Code]bool,
	gemm8:         [quant.Fitq_Code]vk.Compute_Pipeline,
	gemm8_ok:      [quant.Fitq_Code]bool,
	gemm4:         [quant.Fitq_Code]vk.Compute_Pipeline,
	gemm4_ok:      [quant.Fitq_Code]bool,
	plain8:        vk.Compute_Pipeline,
	plain8_ok:     bool,
	rotate_m:      vk.Compute_Pipeline,
	rotate_m_ok:   bool,
	unrotate_m:    vk.Compute_Pipeline,
	unrotate_m_ok: bool,

	// Reusable scratch buffers for packed A8 and rotated/unrotated rows.
	a_q:      vk.Buffer, // [max_rows * max_k] u8
	a_scales: vk.Buffer, // [max_rows * (max_k / 128)] f32
	a_sums:   vk.Buffer, // [max_rows * (max_k / 128)] i32
	rot:      vk.Buffer, // [max_rows * max_k] f32
	y:        vk.Buffer, // [max_rows * max_n] f32
}

qwen4_vk_fitq_batch_destroy :: proc(ctx: ^vk.Compute_Context, fb: ^Qwen4_Vk_Fitq_Batch) {
	if fb == nil {
		return
	}
	for code in quant.Fitq_Code {
		if fb.gemm_ok[code] {
			vk.destroy_compute_pipeline(ctx, &fb.gemm[code])
		}
		if fb.gemm16_ok[code] {
			vk.destroy_compute_pipeline(ctx, &fb.gemm16[code])
		}
		if fb.gemm8_ok[code] {
			vk.destroy_compute_pipeline(ctx, &fb.gemm8[code])
		}
		if fb.gemm4_ok[code] {
			vk.destroy_compute_pipeline(ctx, &fb.gemm4[code])
		}
	}
	if fb.plain8_ok {
		vk.destroy_compute_pipeline(ctx, &fb.plain8)
	}
	if fb.rotate_m_ok {
		vk.destroy_compute_pipeline(ctx, &fb.rotate_m)
	}
	if fb.unrotate_m_ok {
		vk.destroy_compute_pipeline(ctx, &fb.unrotate_m)
	}
	vk.destroy_buffer(ctx, &fb.a_q)
	vk.destroy_buffer(ctx, &fb.a_scales)
	vk.destroy_buffer(ctx, &fb.a_sums)
	vk.destroy_buffer(ctx, &fb.rot)
	vk.destroy_buffer(ctx, &fb.y)
	alloc := fb.allocator
	fb^ = {}
	if alloc.procedure != nil {
		free(fb, alloc)
	}
}

// qwen4_vk_fitq_batch_alloc_scratch allocates reusable scratch buffers for up to
// `rows` activations of width `k` and output width `n`. Call before command
// recording; never call while a command buffer referencing `fb` is open.
qwen4_vk_fitq_batch_alloc_scratch :: proc(
	ctx: ^vk.Compute_Context,
	fb: ^Qwen4_Vk_Fitq_Batch,
	rows, k, n: int,
) -> Qwen4_Vk_Hybrid_Error {
	if rows <= 0 || k <= 0 || n <= 0 {
		return .Invalid_Argument
	}
	if fb.a_q.handle != 0 && rows <= fb.max_rows && k <= fb.max_k && n <= fb.max_n {
		return .None
	}
	need_rows := max(fb.max_rows, rows)
	need_k := max(fb.max_k, k)
	need_n := max(fb.max_n, n)
	aq_bytes := u64(need_rows) * u64(need_k)
	blocks := u64((need_k + 127) / 128)
	as_bytes := u64(need_rows) * blocks * size_of(f32)
	am_bytes := u64(need_rows) * blocks * size_of(i32)
	rot_bytes := u64(need_rows) * u64(need_k) * size_of(f32)
	y_bytes := u64(need_rows) * u64(need_n) * size_of(f32)

	recreate := proc(ctx: ^vk.Compute_Context, buf: ^vk.Buffer, bytes: u64) -> Qwen4_Vk_Hybrid_Error {
		if buf.size >= bytes && buf.handle != 0 {
			return .None
		}
		if buf.handle != 0 {
			vk.destroy_buffer(ctx, buf)
		}
		next, err := vk.create_buffer(ctx, bytes, .Device_Local)
		if err != .None {
			return .Vulkan
		}
		buf^ = next
		return .None
	}

	recreate(ctx, &fb.a_q, aq_bytes) or_return
	recreate(ctx, &fb.a_scales, as_bytes) or_return
	recreate(ctx, &fb.a_sums, am_bytes) or_return
	recreate(ctx, &fb.rot, rot_bytes) or_return
	recreate(ctx, &fb.y, y_bytes) or_return
	fb.max_rows = need_rows
	fb.max_k = need_k
	fb.max_n = need_n
	return .None
}

@(private)
qwen4_vk_fitq_batch_check_scratch :: proc(
	fb: ^Qwen4_Vk_Fitq_Batch,
	rows, k, n: int,
) -> Qwen4_Vk_Hybrid_Error {
	if fb == nil || fb.a_q.handle == 0 {
		return .Invalid_Argument
	}
	if rows > fb.max_rows || k > fb.max_k || n > fb.max_n {
		return .Invalid_Argument
	}
	return .None
}

@(private)
qwen4_vk_fitq_batch_ensure_gemm :: proc(
	ctx: ^vk.Compute_Context,
	fb: ^Qwen4_Vk_Fitq_Batch,
	code: quant.Fitq_Code,
	tokens: int,
) -> (
	pipeline: ^vk.Compute_Pipeline,
	tier: int,
	err: vk.Vk_Error,
) {
	if tokens <= vk.FITQ_MULTI_SMALL_MAX_TOKENS {
		if !fb.gemm4_ok[code] {
			p := vk.create_fitq_multi_small_pipeline(ctx, code) or_return
			fb.gemm4[code] = p
			fb.gemm4_ok[code] = true
		}
		return &fb.gemm4[code], 4, .None
	}
	if tokens <= vk.FITQ_MULTI_SMALL8_MAX_TOKENS {
		if !fb.gemm8_ok[code] {
			p := vk.create_fitq_multi_small8_pipeline(ctx, code) or_return
			fb.gemm8[code] = p
			fb.gemm8_ok[code] = true
		}
		return &fb.gemm8[code], 8, .None
	}
	if tokens <= vk.FITQ_MULTI_SMALL16_MAX_TOKENS {
		if !fb.gemm16_ok[code] {
			p := vk.create_fitq_multi_small16_pipeline(ctx, code) or_return
			fb.gemm16[code] = p
			fb.gemm16_ok[code] = true
		}
		return &fb.gemm16[code], 16, .None
	}
	if !fb.gemm_ok[code] {
		p := vk.create_fitq_multi_pipeline(ctx, code) or_return
		fb.gemm[code] = p
		fb.gemm_ok[code] = true
	}
	return &fb.gemm[code], 64, .None
}

@(private)
qwen4_vk_fitq_batch_ensure_plain8 :: proc(ctx: ^vk.Compute_Context, fb: ^Qwen4_Vk_Fitq_Batch) -> (pipeline: ^vk.Compute_Pipeline, err: vk.Vk_Error) {
	if !fb.plain8_ok {
		p := vk.create_fitq_plain8_multi_pipeline(ctx) or_return
		fb.plain8 = p
		fb.plain8_ok = true
	}
	return &fb.plain8, .None
}

@(private)
qwen4_vk_fitq_batch_ensure_rotate :: proc(ctx: ^vk.Compute_Context, fb: ^Qwen4_Vk_Fitq_Batch) -> (pipeline: ^vk.Compute_Pipeline, err: vk.Vk_Error) {
	if !fb.rotate_m_ok {
		p := vk.create_fitq_rotate_m_pipeline(ctx) or_return
		fb.rotate_m = p
		fb.rotate_m_ok = true
	}
	return &fb.rotate_m, .None
}

@(private)
qwen4_vk_fitq_batch_ensure_unrotate :: proc(ctx: ^vk.Compute_Context, fb: ^Qwen4_Vk_Fitq_Batch) -> (pipeline: ^vk.Compute_Pipeline, err: vk.Vk_Error) {
	if !fb.unrotate_m_ok {
		p := vk.create_fitq_unrotate_m_pipeline(ctx) or_return
		fb.unrotate_m = p
		fb.unrotate_m_ok = true
	}
	return &fb.unrotate_m, .None
}

// Qwen4_Vk_Fitq_Perm selects an optional block-128 V-head permutation for
// multi-row rotation or unrotation.
Qwen4_Vk_Fitq_Perm :: struct {
	heads:  u32,
	stride: u32,
	start:  u32,
}

// qwen4_vk_fitq_batch_quantize_rows rotates (if `rot_in > 1`) and A8-quantizes
// `rows` activations of width `k` into `fb`'s shared A8 scratch buffers.
// Scratch (`a_q`, `a_scales`, `a_sums`, `rot`) is shared across calls, so the
// caller must insert a compute barrier before any call that overwrites it.
// Requires `qwen4_vk_fitq_batch_alloc_scratch` before recording.
qwen4_vk_fitq_batch_quantize_rows :: proc(
	ctx: ^vk.Compute_Context,
	command: ^vk.Command,
	rt: ^vk.Fitq_Runtime,
	fb: ^Qwen4_Vk_Fitq_Batch,
	src_r: vk.Buffer_Range,
	in_signs_packed: vk.Buffer_Range,
	k, rows, rot_in, block_size: int,
	perm: Qwen4_Vk_Fitq_Perm = {},
) -> Qwen4_Vk_Hybrid_Error {
	if rows <= 0 || k <= 0 || k % block_size != 0 {
		return .Invalid_Argument
	}
	qwen4_vk_fitq_batch_check_scratch(fb, rows, k, 0) or_return
	nb := k / block_size
	aq_r := vk.Buffer_Range{buffer = &fb.a_q, size = u64(rows) * u64(k)}
	as_r := vk.Buffer_Range{buffer = &fb.a_scales, size = u64(rows) * u64(nb) * size_of(f32)}
	am_r := vk.Buffer_Range{buffer = &fb.a_sums, size = u64(rows) * u64(nb) * size_of(i32)}

	if rot_in > 1 && perm.heads != 0 {
		rot_pipe, r_err := qwen4_vk_fitq_batch_ensure_rotate(ctx, fb)
		if r_err != .None {
			return .Vulkan
		}
		rot_r := vk.Buffer_Range{buffer = &fb.rot, size = u64(rows) * u64(k) * size_of(f32)}
		if err := vk.cmd_fitq_rotate_m(
			command, rot_pipe, src_r, in_signs_packed, rot_r,
			k, rows, perm.heads, perm.stride, perm.start,
		); err != .None {
			return .Vulkan
		}
		qwen4_vk_fitq_barrier_bufs(command, {&fb.rot})
		if err := vk.cmd_fitq_quantize_a8(
			command, rt, rot_r, aq_r, as_r, am_r, k * rows, block_size,
		); err != .None {
			return .Vulkan
		}
	} else if rot_in > 1 {
		if err := vk.cmd_fitq_rotate_quantize_a8(
			command, rt, src_r, in_signs_packed, aq_r, as_r, am_r, k, rows,
		); err != .None {
			return .Vulkan
		}
	} else {
		if err := vk.cmd_fitq_quantize_a8(
			command, rt, src_r, aq_r, as_r, am_r, k * rows, block_size,
		); err != .None {
			return .Vulkan
		}
	}
	qwen4_vk_fitq_barrier_bufs(command, {&fb.a_q, &fb.a_scales, &fb.a_sums})
	return .None
}

// qwen4_vk_fitq_batch_gemm_packed dispatches the packed-code FITQ GEMM for
// `rows` pre-quantized activations stored in `fb.a_q/a_scales/a_sums`, and
// unrotates into `dst_r` when `rot_out > 1`. Scratch (`y`) is shared across
// calls; insert a compute barrier before reusing `fb` if `rot_out > 1`.
// Requires `qwen4_vk_fitq_batch_alloc_scratch` before recording.
qwen4_vk_fitq_batch_gemm_packed :: proc(
	ctx: ^vk.Compute_Context,
	command: ^vk.Command,
	fb: ^Qwen4_Vk_Fitq_Batch,
	ref: Qwen4_Vk_Fitq_Ref,
	dst_r: vk.Buffer_Range,
	rows, block_size: int,
	weight_offset: int = 0,
	out_offset: int = 0,
	scale: f32 = 1.0,
	accumulate: bool = false,
	perm_out: Qwen4_Vk_Fitq_Perm = {},
) -> Qwen4_Vk_Hybrid_Error {
	n := ref.n
	k := ref.k
	if rows <= 0 || n <= 0 || k <= 0 {
		return .Invalid_Argument
	}
	qwen4_vk_fitq_batch_check_scratch(fb, rows, k, n) or_return
	nb := k / block_size
	aq_r := vk.Buffer_Range{buffer = &fb.a_q, size = u64(rows) * u64(k)}
	as_r := vk.Buffer_Range{buffer = &fb.a_scales, size = u64(rows) * u64(nb) * size_of(f32)}
	am_r := vk.Buffer_Range{buffer = &fb.a_sums, size = u64(rows) * u64(nb) * size_of(i32)}

	need_unrot := ref.rot_out > 1
	y_r := vk.Buffer_Range{buffer = &fb.y, size = u64(rows) * u64(n) * size_of(f32)} if need_unrot else dst_r
	y_off := 0 if need_unrot else out_offset

	pipe, tier, p_err := qwen4_vk_fitq_batch_ensure_gemm(ctx, fb, ref.code, rows)
	if p_err != .None {
		return .Vulkan
	}
	spec := quant.FITQ_SPECS[ref.code]
	ranges := [vk.FITQ_MULTI_BINDING_COUNT]vk.Buffer_Range{
		ref.weights_range, ref.s_row_range, aq_r, as_r, am_r, y_r,
	}
	params: vk.Fitq_Multi_Params
	plan: vk.Fitq_Multi_Plan
	vk_err: vk.Vk_Error
	switch tier {
	case 4:
		params, plan = vk.fitq_multi_small_params(n, k, block_size, rows, y_off, weight_offset, ref.unit, spec.centre)
		vk_err = vk.cmd_fitq_multi_small(command, pipe, ref.code, ranges[:], params, plan)
	case 8:
		params, plan = vk.fitq_multi_small8_params(n, k, block_size, rows, y_off, weight_offset, ref.unit, spec.centre)
		vk_err = vk.cmd_fitq_multi_small8(command, pipe, ref.code, ranges[:], params, plan)
	case 16:
		params, plan = vk.fitq_multi_small16_params(n, k, block_size, rows, y_off, weight_offset, ref.unit, spec.centre)
		vk_err = vk.cmd_fitq_multi_small16(command, pipe, ref.code, ranges[:], params, plan)
	case:
		params, plan = vk.fitq_multi_params(n, k, block_size, rows, y_off, weight_offset, ref.unit, spec.centre)
		vk_err = vk.cmd_fitq_multi(command, pipe, ref.code, ranges[:], params, plan)
	}
	if vk_err != .None {
		return .Vulkan
	}
	if need_unrot {
		qwen4_vk_fitq_barrier_bufs(command, {&fb.y})
		unrot_pipe, u_err := qwen4_vk_fitq_batch_ensure_unrotate(ctx, fb)
		if u_err != .None {
			return .Vulkan
		}
		out_target := dst_r
		if out_offset > 0 {
			out_target.offset += u64(out_offset) * size_of(f32)
			out_target.size -= u64(out_offset) * size_of(f32)
		}
		if err := vk.cmd_fitq_unrotate_m(
			command, unrot_pipe, y_r, ref.out_signs_packed, out_target,
			n, rows, scale, accumulate, perm_out.heads, perm_out.stride, perm_out.start,
		); err != .None {
			return .Vulkan
		}
	}
	return .None
}

// qwen4_vk_fitq_batch_project_rows projects `rows` FP32 activations through
// one FITQ matrix (`Packed` or `Plain8`), handling optional input rotation,
// A8 quantization, GEMM tier selection, and optional output unrotation.
// Scratch (`a_q`, `a_scales`, `a_sums`, `rot`, `y`) is shared across calls;
// insert a compute barrier between consecutive calls on the same `fb`.
// Requires `qwen4_vk_fitq_batch_alloc_scratch` before recording.
qwen4_vk_fitq_batch_project_rows :: proc(
	ctx: ^vk.Compute_Context,
	command: ^vk.Command,
	rt: ^vk.Fitq_Runtime,
	fb: ^Qwen4_Vk_Fitq_Batch,
	ref: Qwen4_Vk_Fitq_Ref,
	src_r, dst_r: vk.Buffer_Range,
	rows, block_size: int,
	out_offset: int = 0,
	scale: f32 = 1.0,
	accumulate: bool = false,
	perm_in: Qwen4_Vk_Fitq_Perm = {},
	perm_out: Qwen4_Vk_Fitq_Perm = {},
) -> Qwen4_Vk_Hybrid_Error {
	n := ref.n
	k := ref.k
	if rows <= 0 || n <= 0 || k <= 0 {
		return .Invalid_Argument
	}
	qwen4_vk_fitq_batch_check_scratch(fb, rows, k, n) or_return

	if ref.kind == .Plain8 {
		act_r := src_r
		if ref.rot_in > 1 {
			rot_pipe, r_err := qwen4_vk_fitq_batch_ensure_rotate(ctx, fb)
			if r_err != .None {
				return .Vulkan
			}
			rot_r := vk.Buffer_Range{buffer = &fb.rot, size = u64(rows) * u64(k) * size_of(f32)}
			if err := vk.cmd_fitq_rotate_m(
				command, rot_pipe, src_r, ref.in_signs_packed, rot_r,
				k, rows, perm_in.heads, perm_in.stride, perm_in.start,
			); err != .None {
				return .Vulkan
			}
			qwen4_vk_fitq_barrier_bufs(command, {&fb.rot})
			act_r = rot_r
		}
		need_unrot := ref.rot_out > 1
		y_r := vk.Buffer_Range{buffer = &fb.y, size = u64(rows) * u64(n) * size_of(f32)} if need_unrot else dst_r
		y_off := 0 if need_unrot else out_offset
		p8_pipe, p_err := qwen4_vk_fitq_batch_ensure_plain8(ctx, fb)
		if p_err != .None {
			return .Vulkan
		}
		if err := vk.cmd_fitq_plain8_multi(
			command, p8_pipe, ref.weights_range, ref.s_row_range, act_r, y_r,
			n, k, rows, y_off,
		); err != .None {
			return .Vulkan
		}
		if need_unrot {
			qwen4_vk_fitq_barrier_bufs(command, {&fb.y})
			unrot_pipe, u_err := qwen4_vk_fitq_batch_ensure_unrotate(ctx, fb)
			if u_err != .None {
				return .Vulkan
			}
			out_target := dst_r
			if out_offset > 0 {
				out_target.offset += u64(out_offset) * size_of(f32)
				out_target.size -= u64(out_offset) * size_of(f32)
			}
			if err := vk.cmd_fitq_unrotate_m(
				command, unrot_pipe, y_r, ref.out_signs_packed, out_target,
				n, rows, scale, accumulate, perm_out.heads, perm_out.stride, perm_out.start,
			); err != .None {
				return .Vulkan
			}
		}
		return .None
	}

	qwen4_vk_fitq_batch_quantize_rows(
		ctx, command, rt, fb, src_r, ref.in_signs_packed, k, rows, ref.rot_in, block_size, perm_in,
	) or_return
	return qwen4_vk_fitq_batch_gemm_packed(
		ctx, command, fb, ref, dst_r, rows, block_size, 0, out_offset, scale, accumulate, perm_out,
	)
}
