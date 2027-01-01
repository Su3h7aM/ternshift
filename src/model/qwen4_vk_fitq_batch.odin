package model

import "core:mem"
import "vendor:vulkan"
import quant "../quant"
import vk "../vk"

// Qwen4_Vk_Fitq_Batch owns the multi-row FITQ 2.0 compute pipelines and
// device-local scratch buffers used by batched prefill.
Qwen4_Vk_Fitq_Batch :: struct {
	allocator: mem.Allocator,
	max_rows:  int,
	max_k:     int,
	max_n:     int,
	row_align: int, // rows between buckets of a wave start at a multiple of this

	gemm:          [quant.Fitq_Code]vk.Compute_Pipeline,
	gemm_ok:       [quant.Fitq_Code]bool,
	gemm16:        [quant.Fitq_Code]vk.Compute_Pipeline,
	gemm16_ok:     [quant.Fitq_Code]bool,
	gemm8:         [quant.Fitq_Code]vk.Compute_Pipeline,
	gemm8_ok:      [quant.Fitq_Code]bool,
	gemm4:         [quant.Fitq_Code]vk.Compute_Pipeline,
	gemm4_ok:      [quant.Fitq_Code]bool,
	gemm16_row:    [quant.Fitq_Code]vk.Compute_Pipeline,
	gemm16_row_ok: [quant.Fitq_Code]bool,
	gemm8_row:     [quant.Fitq_Code]vk.Compute_Pipeline,
	gemm8_row_ok:  [quant.Fitq_Code]bool,
	gemm4_row:     [quant.Fitq_Code]vk.Compute_Pipeline,
	gemm4_row_ok:  [quant.Fitq_Code]bool,
	plain8:          vk.Compute_Pipeline,
	plain8_ok:       bool,
	plain8_small:    vk.Compute_Pipeline,
	plain8_small_ok: bool,
	rotate_m:      vk.Compute_Pipeline,
	rotate_m_ok:   bool,
	unrotate_m:          vk.Compute_Pipeline,
	unrotate_m_ok:       bool,
	unrotate_grouped:    vk.Compute_Pipeline,
	unrotate_grouped_ok: bool,
	gather:        vk.Compute_Pipeline,
	gather_ok:     bool,
	swiglu:        vk.Compute_Pipeline,
	swiglu_ok:     bool,

	// Reusable scratch buffers for packed A8 and rotated/unrotated rows.
	a_q:      vk.Buffer, // [max_rows * max_k] u8
	a_scales: vk.Buffer, // [max_rows * (max_k / 128)] f32
	a_sums:   vk.Buffer, // [max_rows * (max_k / 128)] i32
	rot:      vk.Buffer, // [max_rows * max_k] f32
	y:        vk.Buffer, // [max_rows * max_n] f32
	// Dense staging buffers for split GDN qkv/z and QSA indexer qk outputs.
	gdn_qkv:  vk.Buffer, // [max_rows * (2*qk_dim + v_dim)] f32
	gdn_z:    vk.Buffer, // [max_rows * v_dim] f32
	idx_qk:   vk.Buffer, // [max_rows * (idx_heads*idx_dim + idx_dim)] f32
	// MoE batch scratch (shared A8 pre-rotation, gate_up raw, signs of all experts).
	moe_aq_all:        vk.Buffer, // [max_rows * width] u8
	moe_as_all:        vk.Buffer, // [max_rows * (width / 128)] f32
	moe_am_all:        vk.Buffer, // [max_rows * (width / 128)] i32
	moe_gu_out:        vk.Buffer, // [max_rows * 2 * ff] f32
	moe_unrot_groups:  vk.Buffer, // [QWEN4_VK_HYBRID_GROUPED_MAX_BUCKETS_HIGH] Fitq_Unrotate_Group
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
		if fb.gemm16_row_ok[code] {
			vk.destroy_compute_pipeline(ctx, &fb.gemm16_row[code])
		}
		if fb.gemm8_row_ok[code] {
			vk.destroy_compute_pipeline(ctx, &fb.gemm8_row[code])
		}
		if fb.gemm4_row_ok[code] {
			vk.destroy_compute_pipeline(ctx, &fb.gemm4_row[code])
		}
	}
	if fb.plain8_ok {
		vk.destroy_compute_pipeline(ctx, &fb.plain8)
	}
	if fb.plain8_small_ok {
		vk.destroy_compute_pipeline(ctx, &fb.plain8_small)
	}
	if fb.rotate_m_ok {
		vk.destroy_compute_pipeline(ctx, &fb.rotate_m)
	}
	if fb.unrotate_m_ok {
		vk.destroy_compute_pipeline(ctx, &fb.unrotate_m)
	}
	if fb.unrotate_grouped_ok {
		vk.destroy_compute_pipeline(ctx, &fb.unrotate_grouped)
	}
	if fb.gather_ok {
		vk.destroy_compute_pipeline(ctx, &fb.gather)
	}
	if fb.swiglu_ok {
		vk.destroy_compute_pipeline(ctx, &fb.swiglu)
	}
	vk.destroy_buffer(ctx, &fb.a_q)
	vk.destroy_buffer(ctx, &fb.a_scales)
	vk.destroy_buffer(ctx, &fb.a_sums)
	vk.destroy_buffer(ctx, &fb.rot)
	vk.destroy_buffer(ctx, &fb.y)
	vk.destroy_buffer(ctx, &fb.gdn_qkv)
	vk.destroy_buffer(ctx, &fb.gdn_z)
	vk.destroy_buffer(ctx, &fb.idx_qk)
	vk.destroy_buffer(ctx, &fb.moe_aq_all)
	vk.destroy_buffer(ctx, &fb.moe_as_all)
	vk.destroy_buffer(ctx, &fb.moe_am_all)
	vk.destroy_buffer(ctx, &fb.moe_gu_out)
	vk.destroy_buffer(ctx, &fb.moe_unrot_groups)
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
	// Scale buffers hold one block per 16 elements so block sizes >= 16 always fit.
	blocks := u64((need_k + 15) / 16)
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
	n, tokens: int,
) -> (
	pipeline: ^vk.Compute_Pipeline,
	tier: int,
	row: bool,
	err: vk.Vk_Error,
) {
	row = vk.fitq_multi_small_row_recommended(code, n, tokens)
	if tokens <= vk.FITQ_MULTI_SMALL_MAX_TOKENS {
		if row {
			if !fb.gemm4_row_ok[code] {
				p := vk.create_fitq_multi_small_row_pipeline(ctx, code) or_return
				fb.gemm4_row[code] = p
				fb.gemm4_row_ok[code] = true
			}
			return &fb.gemm4_row[code], 4, true, .None
		}
		if !fb.gemm4_ok[code] {
			p := vk.create_fitq_multi_small_pipeline(ctx, code) or_return
			fb.gemm4[code] = p
			fb.gemm4_ok[code] = true
		}
		return &fb.gemm4[code], 4, false, .None
	}
	if tokens <= vk.FITQ_MULTI_SMALL8_MAX_TOKENS {
		if row {
			if !fb.gemm8_row_ok[code] {
				p := vk.create_fitq_multi_small8_row_pipeline(ctx, code) or_return
				fb.gemm8_row[code] = p
				fb.gemm8_row_ok[code] = true
			}
			return &fb.gemm8_row[code], 8, true, .None
		}
		if !fb.gemm8_ok[code] {
			p := vk.create_fitq_multi_small8_pipeline(ctx, code) or_return
			fb.gemm8[code] = p
			fb.gemm8_ok[code] = true
		}
		return &fb.gemm8[code], 8, false, .None
	}
	if tokens <= vk.FITQ_MULTI_SMALL16_MAX_TOKENS {
		if row {
			if !fb.gemm16_row_ok[code] {
				p := vk.create_fitq_multi_small16_row_pipeline(ctx, code) or_return
				fb.gemm16_row[code] = p
				fb.gemm16_row_ok[code] = true
			}
			return &fb.gemm16_row[code], 16, true, .None
		}
		if !fb.gemm16_ok[code] {
			p := vk.create_fitq_multi_small16_pipeline(ctx, code) or_return
			fb.gemm16[code] = p
			fb.gemm16_ok[code] = true
		}
		return &fb.gemm16[code], 16, false, .None
	}
	if !fb.gemm_ok[code] {
		p := vk.create_fitq_multi_pipeline(ctx, code) or_return
		fb.gemm[code] = p
		fb.gemm_ok[code] = true
	}
	return &fb.gemm[code], 64, false, .None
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
qwen4_vk_fitq_batch_ensure_plain8_small :: proc(ctx: ^vk.Compute_Context, fb: ^Qwen4_Vk_Fitq_Batch) -> (pipeline: ^vk.Compute_Pipeline, err: vk.Vk_Error) {
	if !fb.plain8_small_ok {
		p := vk.create_fitq_plain8_small_pipeline(ctx) or_return
		fb.plain8_small = p
		fb.plain8_small_ok = true
	}
	return &fb.plain8_small, .None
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

@(private)
qwen4_vk_fitq_batch_ensure_unrotate_grouped :: proc(ctx: ^vk.Compute_Context, fb: ^Qwen4_Vk_Fitq_Batch) -> (pipeline: ^vk.Compute_Pipeline, err: vk.Vk_Error) {
	if !fb.unrotate_grouped_ok {
		p := vk.create_fitq_unrotate_grouped_pipeline(ctx) or_return
		fb.unrotate_grouped = p
		fb.unrotate_grouped_ok = true
	}
	return &fb.unrotate_grouped, .None
}

@(private)
qwen4_vk_fitq_batch_ensure_gather :: proc(ctx: ^vk.Compute_Context, fb: ^Qwen4_Vk_Fitq_Batch) -> (pipeline: ^vk.Compute_Pipeline, err: vk.Vk_Error) {
	if !fb.gather_ok {
		p := vk.create_fitq_gather_rows_pipeline(ctx) or_return
		fb.gather = p
		fb.gather_ok = true
	}
	return &fb.gather, .None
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
	in_signs_f32: vk.Buffer_Range = {},
) -> Qwen4_Vk_Hybrid_Error {
	bs := quant.fitq_a8_effective_block_size(k, block_size)
	if rows <= 0 || k <= 0 || (block_size <= 0 && block_size != quant.FITQ_A8_WHOLE_TOKEN) || k % bs != 0 {
		return .Invalid_Argument
	}
	qwen4_vk_fitq_batch_check_scratch(fb, rows, k, 0) or_return
	nb := k / bs
	aq_r := vk.Buffer_Range{buffer = &fb.a_q, size = u64(rows) * u64(k)}
	as_r := vk.Buffer_Range{buffer = &fb.a_scales, size = u64(rows) * u64(nb) * size_of(f32)}
	am_r := vk.Buffer_Range{buffer = &fb.a_sums, size = u64(rows) * u64(nb) * size_of(i32)}
	rot_r := vk.Buffer_Range{buffer = &fb.rot, size = u64(rows) * u64(k) * size_of(f32)}

	if rot_in == 128 && bs == 128 && perm.heads == 0 {
		// Fused rotate-quantize is strictly block-128 in rotation and A8 blocks.
		if err := vk.cmd_fitq_rotate_quantize_a8(
			command, rt, src_r, in_signs_packed, aq_r, as_r, am_r, k, rows,
		); err != .None {
			return .Vulkan
		}
	} else if rot_in == 128 {
		rot_pipe, r_err := qwen4_vk_fitq_batch_ensure_rotate(ctx, fb)
		if r_err != .None {
			return .Vulkan
		}
		if err := vk.cmd_fitq_rotate_m(
			command, rot_pipe, src_r, in_signs_packed, rot_r,
			k, rows, perm.heads, perm.stride, perm.start,
		); err != .None {
			return .Vulkan
		}
		qwen4_vk_fitq_barrier_bufs(command, {&fb.rot})
		if err := vk.cmd_fitq_quantize_a8_blocks(
			command, rt, rot_r, aq_r, as_r, am_r, k * rows, bs,
		); err != .None {
			return .Vulkan
		}
	} else if rot_in > 1 {
		if in_signs_f32.buffer == nil {
			return .Invalid_Argument
		}
		// Generic block-size rotation reads f32 signs (`hadamard_block`).
		if err := vk.cmd_fitq_rotate_in(command, rt, src_r, rot_r, in_signs_f32, k, rot_in, rows); err != .None {
			return .Vulkan
		}
		qwen4_vk_fitq_barrier_bufs(command, {&fb.rot})
		if err := vk.cmd_fitq_quantize_a8_blocks(
			command, rt, rot_r, aq_r, as_r, am_r, k * rows, bs,
		); err != .None {
			return .Vulkan
		}
	} else {
		if err := vk.cmd_fitq_quantize_a8_blocks(
			command, rt, src_r, aq_r, as_r, am_r, k * rows, bs,
		); err != .None {
			return .Vulkan
		}
	}
	qwen4_vk_fitq_barrier_bufs(command, {&fb.a_q, &fb.a_scales, &fb.a_sums})
	return .None
}

// qwen4_vk_fitq_batch_record_gemm dispatches the packed-code FITQ GEMM for `rows`
// quantized activations, which start at row `first_row` of `fb.a_q/a_scales/a_sums`.
// It writes rotated rows to `dst_r`.
qwen4_vk_fitq_batch_record_gemm :: proc(
	ctx: ^vk.Compute_Context,
	command: ^vk.Command,
	fb: ^Qwen4_Vk_Fitq_Batch,
	ref: Qwen4_Vk_Fitq_Ref,
	dst_r: vk.Buffer_Range,
	rows, first_row, block_size: int,
	out_offset := 0,
	input: ^[3]vk.Buffer_Range = nil, // values, scales and sums that are not in the scratch
) -> Qwen4_Vk_Hybrid_Error {
	if rows <= 0 || first_row < 0 || ref.n <= 0 || ref.k <= 0 {
		return .Invalid_Argument
	}
	qwen4_vk_fitq_batch_check_scratch(fb, first_row + rows, ref.k, 0) or_return
	pipe, tier, row, p_err := qwen4_vk_fitq_batch_ensure_gemm(ctx, fb, ref.code, ref.n, rows)
	if p_err != .None {
		return .Vulkan
	}
	spec := quant.FITQ_SPECS[ref.code]
	aq_r, as_r, am_r := qwen4_vk_fitq_batch_a8_ranges(fb, ref.k, rows, first_row, block_size)
	if input != nil {
		aq_r, as_r, am_r = input[0], input[1], input[2]
	}
	ranges := [vk.FITQ_MULTI_BINDING_COUNT]vk.Buffer_Range{ref.weights_range, ref.s_row_range, aq_r, as_r, am_r, dst_r}
	params: vk.Fitq_Multi_Params
	plan: vk.Fitq_Multi_Plan
	vk_err: vk.Vk_Error
	switch tier {
	case 4:
		if row {
			params, plan = vk.fitq_multi_small_row_params(
				ref.n, ref.k, block_size, rows, out_offset, 0, ref.unit, spec.centre)
		} else {
			params, plan = vk.fitq_multi_small_params(
				ref.n, ref.k, block_size, rows, out_offset, 0, ref.unit, spec.centre)
		}
		vk_err = vk.cmd_fitq_multi_small(command, pipe, ref.code, ranges[:], params, plan)
	case 8:
		if row {
			params, plan = vk.fitq_multi_small8_row_params(
				ref.n, ref.k, block_size, rows, out_offset, 0, ref.unit, spec.centre)
		} else {
			params, plan = vk.fitq_multi_small8_params(
				ref.n, ref.k, block_size, rows, out_offset, 0, ref.unit, spec.centre)
		}
		vk_err = vk.cmd_fitq_multi_small8(command, pipe, ref.code, ranges[:], params, plan)
	case 16:
		if row {
			params, plan = vk.fitq_multi_small16_row_params(
				ref.n, ref.k, block_size, rows, out_offset, 0, ref.unit, spec.centre)
		} else {
			params, plan = vk.fitq_multi_small16_params(
				ref.n, ref.k, block_size, rows, out_offset, 0, ref.unit, spec.centre)
		}
		vk_err = vk.cmd_fitq_multi_small16(command, pipe, ref.code, ranges[:], params, plan)
	case:
		params, plan = vk.fitq_multi_params(ref.n, ref.k, block_size, rows, out_offset, 0, ref.unit, spec.centre)
		vk_err = vk.cmd_fitq_multi(command, pipe, ref.code, ranges[:], params, plan)
	}
	return .None if vk_err == .None else .Vulkan
}

@(private)
qwen4_vk_fitq_batch_a8_ranges :: proc(
	fb: ^Qwen4_Vk_Fitq_Batch, k, rows, first_row, block_size: int,
) -> (values, scales, sums: vk.Buffer_Range) {
	bs := quant.fitq_a8_effective_block_size(k, block_size)
	blocks := u64(k / bs) * size_of(f32)
	#assert(size_of(f32) == size_of(i32))
	values = {buffer = &fb.a_q, offset = u64(first_row) * u64(k), size = u64(rows) * u64(k)}
	scales = {buffer = &fb.a_scales, offset = u64(first_row) * blocks, size = u64(rows) * blocks}
	sums = {buffer = &fb.a_sums, offset = u64(first_row) * blocks, size = u64(rows) * blocks}
	return
}

// qwen4_vk_fitq_batch_gemm_packed runs the GEMM for the first `rows` quantized rows
// and removes the output rotation when `rot_out > 1`. Scratch (`y`) is shared across
// calls; insert a compute barrier before reusing `fb` if `rot_out > 1`.
// Requires `qwen4_vk_fitq_batch_alloc_scratch` before recording.
qwen4_vk_fitq_batch_gemm_packed :: proc(
	ctx: ^vk.Compute_Context,
	command: ^vk.Command,
	fb: ^Qwen4_Vk_Fitq_Batch,
	ref: Qwen4_Vk_Fitq_Ref,
	dst_r: vk.Buffer_Range,
	rows, block_size: int,
	out_offset: int = 0,
	scale: f32 = 1.0,
	accumulate: bool = false,
	perm_out: Qwen4_Vk_Fitq_Perm = {},
	out_stride := 0,
) -> Qwen4_Vk_Hybrid_Error {
	if ref.rot_out <= 1 {
		return qwen4_vk_fitq_batch_record_gemm(ctx, command, fb, ref, dst_r, rows, 0, block_size, out_offset)
	}
	qwen4_vk_fitq_batch_check_scratch(fb, rows, ref.k, ref.n) or_return
	y_r := vk.Buffer_Range{buffer = &fb.y, size = u64(rows) * u64(ref.n) * size_of(f32)}
	qwen4_vk_fitq_batch_record_gemm(ctx, command, fb, ref, y_r, rows, 0, block_size) or_return
	qwen4_vk_fitq_barrier_bufs(command, {&fb.y})
	out_target := dst_r
	if out_offset > 0 {
		out_target.offset += u64(out_offset) * size_of(f32)
		out_target.size -= u64(out_offset) * size_of(f32)
	}
	return qwen4_vk_fitq_batch_record_unrotate(ctx, command, fb, ref, y_r, out_target, rows, scale, accumulate, perm_out, out_stride)
}

@(private)
qwen4_vk_fitq_batch_record_unrotate :: proc(
	ctx: ^vk.Compute_Context,
	command: ^vk.Command,
	fb: ^Qwen4_Vk_Fitq_Batch,
	ref: Qwen4_Vk_Fitq_Ref,
	src_r, dst_r: vk.Buffer_Range,
	rows: int,
	scale: f32 = 1.0,
	accumulate := false,
	perm: Qwen4_Vk_Fitq_Perm = {},
	out_stride := 0,
) -> Qwen4_Vk_Hybrid_Error {
	pipe, p_err := qwen4_vk_fitq_batch_ensure_unrotate(ctx, fb)
	if p_err != .None {
		return .Vulkan
	}
	if err := vk.cmd_fitq_unrotate_m(
		command, pipe, src_r, ref.out_signs_packed, dst_r,
		ref.n, rows, scale, accumulate, perm.heads, perm.stride, perm.start, out_stride,
	); err != .None {
		return .Vulkan
	}
	return .None
}

// qwen4_vk_fitq_batch_strided tells if the last step of a projection is the block-128
// unrotation, which can leave a gap between its output rows.
@(private)
qwen4_vk_fitq_batch_strided :: proc(ref: Qwen4_Vk_Fitq_Ref, block_size: int) -> bool {
	return ref.rot_out == 128 && (ref.kind == .Plain8 ||
		ref.rot_in > 1 && quant.fitq_a8_effective_block_size(ref.k, block_size) == 128)
}

// qwen4_vk_fitq_batch_project_rows projects `rows` FP32 activations through
// one FITQ matrix (`Packed` or `Plain8`), handling optional input rotation,
// A8 quantization, GEMM tier selection, and optional output unrotation.
// Scratch (`a_q`, `a_scales`, `a_sums`, `rot`, `y`) is shared across calls;
// insert a compute barrier between consecutive calls on the same `fb`.
// Requires `qwen4_vk_fitq_batch_alloc_scratch` before recording. With `input_ready`,
// the scratch already holds the quantized input. `out_stride` needs a projection that
// qwen4_vk_fitq_batch_strided accepts.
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
	input_ready := false,
	out_stride := 0,
) -> Qwen4_Vk_Hybrid_Error {
	if out_stride != 0 && !qwen4_vk_fitq_batch_strided(ref, block_size) {
		return .Invalid_Argument
	}
	n := ref.n
	k := ref.k
	if rows <= 0 || n <= 0 || k <= 0 {
		return .Invalid_Argument
	}
	bs := quant.fitq_a8_effective_block_size(k, block_size)
	qwen4_vk_fitq_batch_check_scratch(fb, rows, k, n if ref.rot_out > 1 else 0) or_return

	if ref.kind == .Plain8 {
		act_r := src_r
		if ref.rot_in > 1 {
			rot_r := vk.Buffer_Range{buffer = &fb.rot, size = u64(rows) * u64(k) * size_of(f32)}
			if !input_ready {
				if ref.rot_in == 128 || perm_in.heads != 0 {
					rot_pipe, r_err := qwen4_vk_fitq_batch_ensure_rotate(ctx, fb)
					if r_err != .None {
						return .Vulkan
					}
					if err := vk.cmd_fitq_rotate_m(
						command, rot_pipe, src_r, ref.in_signs_packed, rot_r,
						k, rows, perm_in.heads, perm_in.stride, perm_in.start,
					); err != .None {
						return .Vulkan
					}
				} else {
					if err := vk.cmd_fitq_rotate_in(command, rt, src_r, rot_r, ref.in_signs, k, ref.rot_in, rows); err != .None {
						return .Vulkan
					}
				}
				qwen4_vk_fitq_barrier_bufs(command, {&fb.rot})
			}
			act_r = rot_r
		}
		need_unrot := ref.rot_out > 1
		y_r := vk.Buffer_Range{buffer = &fb.y, size = u64(rows) * u64(n) * size_of(f32)} if need_unrot else dst_r
		y_off := 0 if need_unrot else out_offset
		p8_pipe: ^vk.Compute_Pipeline
		p8_small: ^vk.Compute_Pipeline
		p_err: vk.Vk_Error
		if rows <= vk.FITQ_PLAIN8_SMALL_MAX_TOKENS {
			p8_small, p_err = qwen4_vk_fitq_batch_ensure_plain8_small(ctx, fb)
			p8_pipe = p8_small
		} else {
			p8_pipe, p_err = qwen4_vk_fitq_batch_ensure_plain8(ctx, fb)
		}
		if p_err != .None {
			return .Vulkan
		}
		if err := vk.cmd_fitq_plain8_multi(
			command, p8_pipe, ref.weights_range, ref.s_row_range, act_r, y_r,
			n, k, rows, y_off, p8_small,
		); err != .None {
			return .Vulkan
		}
		if need_unrot {
			qwen4_vk_fitq_barrier_bufs(command, {&fb.y})
			out_target := dst_r
			if out_offset > 0 {
				out_target.offset += u64(out_offset) * size_of(f32)
				out_target.size -= u64(out_offset) * size_of(f32)
			}
			if ref.rot_out != 128 {
				if err := vk.cmd_fitq_rotate_out(command, rt, y_r, out_target, ref.out_signs, n, ref.rot_out, rows); err != .None {
					return .Vulkan
				}
				return .None
			}
			return qwen4_vk_fitq_batch_record_unrotate(ctx, command, fb, ref, y_r, out_target, rows, scale, accumulate, perm_out, out_stride)
		}
		return .None
	}

	if ref.rot_in <= 1 {
		// Unrotated packed matrices run in A16 without touching the A8 scratch.
		qwen4_vk_fitq_batch_check_scratch(fb, rows, k, ref.n) or_return
		if ref.rot_out <= 1 {
			spec := quant.FITQ_SPECS[ref.code]
			if err := vk.cmd_fitq_gemm_a16(
				command, rt, ref.code, ref.weights_range, ref.s_row_range, src_r, dst_r,
				n, k, rows, out_offset, ref.unit, spec.centre,
			); err != .None {
				return .Vulkan
			}
			return .None
		}
		y_r := vk.Buffer_Range{buffer = &fb.y, size = u64(rows) * u64(n) * size_of(f32)}
		out_target := dst_r
		if out_offset > 0 {
			out_target.offset += u64(out_offset) * size_of(f32)
			out_target.size -= u64(out_offset) * size_of(f32)
		}
		spec := quant.FITQ_SPECS[ref.code]
		if err := vk.cmd_fitq_gemm_a16(
			command, rt, ref.code, ref.weights_range, ref.s_row_range, src_r, y_r,
			n, k, rows, 0, ref.unit, spec.centre,
		); err != .None {
			return .Vulkan
		}
		qwen4_vk_fitq_barrier_bufs(command, {&fb.y})
		if ref.rot_out == 128 && (perm_out.heads != 0 || scale != 1.0 || accumulate) {
			return qwen4_vk_fitq_batch_record_unrotate(ctx, command, fb, ref, y_r, out_target, rows, scale, accumulate, perm_out)
		}
		if err := vk.cmd_fitq_rotate_out(command, rt, y_r, out_target, ref.out_signs, n, ref.rot_out, rows); err != .None {
			return .Vulkan
		}
		qwen4_vk_fitq_barrier_bufs(command, {out_target.buffer})
		return .None
	}

	if bs != 128 {
		// Non-128 A8 blocks quantize through batch_quantize_rows, expand back to FP32,
		// and multiply with the A16 GEMM (GEMM/GEMV A8 kernels expect 128-wide blocks
		// or power-of-two widths).
		rot_r := vk.Buffer_Range{buffer = &fb.rot, size = u64(rows * k) * size_of(f32)}
		if !input_ready {
			qwen4_vk_fitq_batch_quantize_rows(
				ctx, command, rt, fb, src_r, ref.in_signs_packed, k, rows, ref.rot_in, block_size, perm_in, ref.in_signs,
			) or_return
			if err := vk.cmd_fitq_dequantize_a8(
				command, rt,
				vk.Buffer_Range{buffer = &fb.a_q, size = u64(rows * k)},
				vk.Buffer_Range{buffer = &fb.a_scales, size = u64(rows * (k / bs)) * size_of(f32)},
				rot_r, rows * k, bs,
			); err != .None {
				return .Vulkan
			}
			vk.cmd_barrier_compute(command)
		}
		spec := quant.FITQ_SPECS[ref.code]
		if ref.rot_out <= 1 {
			out_target := dst_r
			if out_offset > 0 {
				out_target.offset += u64(out_offset) * size_of(f32)
			}
			if err := vk.cmd_fitq_gemm_a16(
				command, rt, ref.code, ref.weights_range, ref.s_row_range, rot_r, out_target,
				n, k, rows, 0, ref.unit, spec.centre,
			); err != .None {
				return .Vulkan
			}
			qwen4_vk_fitq_barrier_bufs(command, {out_target.buffer})
			return .None
		}
		y_r := vk.Buffer_Range{buffer = &fb.y, size = u64(rows * n) * size_of(f32)}
		if err := vk.cmd_fitq_gemm_a16(
			command, rt, ref.code, ref.weights_range, ref.s_row_range, rot_r, y_r,
			n, k, rows, 0, ref.unit, spec.centre,
		); err != .None {
			return .Vulkan
		}
		qwen4_vk_fitq_barrier_bufs(command, {&fb.y})
		out_target := dst_r
		if out_offset > 0 {
			out_target.offset += u64(out_offset) * size_of(f32)
		}
		if ref.rot_out == 128 {
			err := qwen4_vk_fitq_batch_record_unrotate(ctx, command, fb, ref, y_r, out_target, rows, scale, accumulate, perm_out)
			qwen4_vk_fitq_barrier_bufs(command, {out_target.buffer})
			return err
		}
		if err := vk.cmd_fitq_rotate_out(command, rt, y_r, out_target, ref.out_signs, n, ref.rot_out, rows); err != .None {
			return .Vulkan
		}
		vk.cmd_barrier_compute(command)
		return .None
	}
	if !input_ready {
		qwen4_vk_fitq_batch_quantize_rows(
			ctx, command, rt, fb, src_r, ref.in_signs_packed, k, rows, ref.rot_in, block_size, perm_in, ref.in_signs,
		) or_return
	}
	if ref.rot_out > 1 && ref.rot_out != 128 {
		// Dense unrotation shaders are block-128 only; use generic Hadamard unrotation.
		y_r := vk.Buffer_Range{buffer = &fb.y, size = u64(rows) * u64(n) * size_of(f32)}
		out_target := dst_r
		if out_offset > 0 {
			out_target.offset += u64(out_offset) * size_of(f32)
			out_target.size -= u64(out_offset) * size_of(f32)
		}
		qwen4_vk_fitq_batch_record_gemm(ctx, command, fb, ref, y_r, rows, 0, bs) or_return
		qwen4_vk_fitq_barrier_bufs(command, {&fb.y})
		if err := vk.cmd_fitq_rotate_out(command, rt, y_r, out_target, ref.out_signs, n, ref.rot_out, rows); err != .None {
			return .Vulkan
		}
		qwen4_vk_fitq_barrier_bufs(command, {out_target.buffer})
		return .None
	}
	return qwen4_vk_fitq_batch_gemm_packed(
		ctx, command, fb, ref, dst_r, rows, bs, out_offset, scale, accumulate, perm_out, out_stride,
	)
}

// qwen4_vk_fitq_batch_alloc_dense sizes the scratch and split-output staging
// buffers for one FITQ batch executor before recording starts.
qwen4_vk_fitq_batch_alloc_dense :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	max_tokens: int,
) -> Qwen4_Vk_Hybrid_Error {
	if executor == nil || executor.fitq_vk == nil || batch == nil || max_tokens <= 0 {
		return .Invalid_Argument
	}
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	hidden := cfg.hc_count * width
	qk_dim := cfg.head_count * cfg.ssm_state_size
	v_dim := cfg.ssm_time_step_rank * cfg.ssm_state_size
	q_dim := cfg.head_count * cfg.key_length
	idx_q := cfg.indexer_head_count * cfg.indexer_key_length
	idx_k := cfg.indexer_key_length
	ple_in := 2 * cfg.ple.heads_per_ngram * cfg.ple.embedding_length if cfg.ple.embedding_length > 0 else 0
	max_k := max(hidden, max(v_dim, max(q_dim, max(cfg.expert_ff_len, ple_in))))
	max_n := max(hidden, max(2*qk_dim+v_dim, max(2*q_dim, max(2*cfg.expert_ff_len, idx_q+idx_k))))
	if batch.fitq_batch == nil {
		fb, alloc_err := new(Qwen4_Vk_Fitq_Batch, executor.allocator)
		if alloc_err != nil {
			return .Out_Of_Memory
		}
		fb.allocator = executor.allocator
		batch.fitq_batch = fb
	}
	fb := batch.fitq_batch
	// The shortest scratch row is the scales of one down input.
	shortest := quant.fitq_a8_effective_block_size(cfg.expert_ff_len, executor.fitq_vk.a8_block_size) * size_of(f32)
	fb.row_align = qwen4_vk_hybrid_batch_ceil(max(int(executor.ctx.caps.min_storage_buffer_offset_alignment), 1), shortest)
	scratch_rows := max_tokens + QWEN4_VK_HYBRID_GROUPED_MAX_BUCKETS_HIGH*(fb.row_align-1)
	qwen4_vk_fitq_batch_alloc_scratch(&executor.ctx, fb, scratch_rows, max_k, max_n) or_return
	ensure_buf := proc(ctx: ^vk.Compute_Context, buf: ^vk.Buffer, bytes: u64) -> Qwen4_Vk_Hybrid_Error {
		if bytes == 0 || (buf.handle != 0 && buf.size >= bytes) {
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
	ensure_buf(&executor.ctx, &fb.gdn_qkv, u64(max_tokens) * u64(2*qk_dim+v_dim) * size_of(f32)) or_return
	ensure_buf(&executor.ctx, &fb.gdn_z, u64(max_tokens) * u64(v_dim) * size_of(f32)) or_return
	ensure_buf(&executor.ctx, &fb.idx_qk, u64(max_tokens) * u64(idx_q+idx_k) * size_of(f32)) or_return

	// A verify window has the rotated outputs of all projections of a stage at one time.
	stage_n := max(2*qk_dim + 2*v_dim, 2*q_dim + 2*cfg.head_count_kv*cfg.key_length + idx_q + idx_k, 2*cfg.shared_ff_len, width)
	ensure_buf(&executor.ctx, &fb.y, u64(min(max_tokens, vk.FITQ_DENSE_MAX_WINDOW) * stage_n) * size_of(f32)) or_return

	ff := cfg.expert_ff_len
	ensure_buf(&executor.ctx, &fb.moe_aq_all, u64(max_tokens) * u64(width)) or_return
	ensure_buf(&executor.ctx, &fb.moe_as_all, u64(max_tokens) * u64((width+127)/128) * size_of(f32)) or_return
	ensure_buf(&executor.ctx, &fb.moe_am_all, u64(max_tokens) * u64((width+127)/128) * size_of(i32)) or_return
	ensure_buf(&executor.ctx, &fb.moe_gu_out, u64(scratch_rows) * u64(2*ff) * size_of(f32)) or_return
	ensure_buf(&executor.ctx, &fb.moe_unrot_groups, u64(QWEN4_VK_HYBRID_GROUPED_MAX_BUCKETS_HIGH) * size_of(vk.Fitq_Unrotate_Group)) or_return
	return .None
}

@(private)
qwen4_vk_fitq_batch_ensure_swiglu :: proc(ctx: ^vk.Compute_Context, fb: ^Qwen4_Vk_Fitq_Batch) -> (pipeline: ^vk.Compute_Pipeline, err: vk.Vk_Error) {
	if !fb.swiglu_ok {
		shader := vk.load_shader(vk.FITQ_MOE_SWIGLU_SHADER, ctx = ctx) or_return
		defer vk.destroy_shader(&shader)
		p := vk.create_compute_pipeline(ctx, shader, vk.FITQ_MOE_SWIGLU_BINDINGS, u32(size_of(vk.Fitq_Swiglu_A8_Params)), push_descriptors = true) or_return
		fb.swiglu = p
		fb.swiglu_ok = true
	}
	return &fb.swiglu, .None
}

// qwen4_vk_fitq_batch_same_input reports whether `ref` can reuse the rotated
// (and, for packed block-128 matrices, A8-quantized) input left in scratch by
// `before`.
@(private)
qwen4_vk_fitq_batch_same_input :: proc(before, ref: ^Qwen4_Vk_Fitq_Ref) -> bool {
	if before == nil || ref == nil || before.kind != ref.kind {
		return false
	}
	if before.rot_in <= 1 || ref.rot_in <= 1 || before.k != ref.k || before.rot_in != ref.rot_in {
		return false
	}
	if ref.rot_in == 128 {
		return before.in_signs_packed == ref.in_signs_packed
	}
	return before.in_signs == ref.in_signs
}

// qwen4_vk_fitq_batch_barrier_rw scopes a compute-to-compute memory barrier
// (SHADER_WRITE -> SHADER_READ | SHADER_WRITE) to the given buffers.
@(private)
qwen4_vk_fitq_batch_barrier_rw :: proc(command: ^vk.Command, bufs: []^vk.Buffer) {
	vk.cmd_barrier_buffers(
		command, bufs,
		{.SHADER_WRITE}, {.SHADER_READ, .SHADER_WRITE},
		{.COMPUTE_SHADER}, {.COMPUTE_SHADER},
	)
}

// qwen4_vk_fitq_batch_project runs one dense projection of `layer` for `tokens` rows
// when the model stores it in FITQ. It returns false for all other projections. FITQ
// keeps Q, K, V and the gate of a GDN layer in two matrices, and Q and K of the
// indexer in one, so these cases move rows between the layouts.
@(private)
qwen4_vk_fitq_batch_project :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer: int,
	target: Qwen4_LoRA_Target,
	act, out: ^vk.Buffer,
	tokens: int,
) -> (done: bool, err: Qwen4_Vk_Hybrid_Error) {
	fv := executor.fitq_vk
	if fv == nil || layer < 0 {
		return
	}
	if qwen4_vk_fitq_window(executor, tokens) {
		done = qwen4_vk_fitq_record_window_project(executor, batch, command, layer, target, act, out, tokens) or_return
		if done {
			return
		}
	}
	cfg := &executor.weights.cfg
	fl := &fv.layers[layer]
	fb := batch.fitq_batch
	v_heads := Qwen4_Vk_Fitq_Perm{heads = u32(cfg.head_count), stride = u32(cfg.ssm_time_step_rank / cfg.head_count)}
	dst := out
	ref, before: ^Qwen4_Vk_Fitq_Ref // `before` left its quantized input in the scratch.
	perm_in, perm_out: Qwen4_Vk_Fitq_Perm
	stride := 0
	#partial switch target {
	case .Hc_Attn_Down:   ref = &fl.hc_attn_down
	case .Hc_Attn_Up:     ref = &fl.hc_attn_up
	case .Hc_Ffn_Down:    ref = &fl.hc_ffn_down
	case .Hc_Ffn_Up:      ref = &fl.hc_ffn_up
	case .Attn_Q:         ref = &fl.attn_q
	case .Attn_K:         ref, before = &fl.attn_k, &fl.attn_q
	case .Attn_V:         ref, before = &fl.attn_v, &fl.attn_q
	case .Attn_Output:    ref = &fl.attn_output
	case .Ple_Key:        ref = &fl.ple_key
	case .Ple_Value:      ref, before = &fl.ple_value, &fl.ple_key
	case .Ffn_Gate_Shexp: ref = &fl.sh_gate
	case .Ffn_Up_Shexp:   ref, before = &fl.sh_up, &fl.sh_gate
	case .Ffn_Down_Shexp: ref = &fl.sh_down
	case .Ssm_Out:
		ref, perm_in = &fl.ssm_out, v_heads
	case .Attn_Qkv_Gate:
		ref, dst, perm_out = &fl.attn_qkv, &fb.gdn_qkv, v_heads
		perm_out.start = u32(2 * cfg.head_count * cfg.ssm_state_size / 128)
		if qwen4_vk_fitq_batch_strided(fl.attn_qkv, fv.a8_block_size) && qwen4_vk_fitq_batch_strided(fl.attn_z, fv.a8_block_size) {
			// Both matrices write their columns of the joined rows.
			dst, stride = out, fl.attn_qkv.n + fl.attn_z.n
		}
	case .Indexer_Q:
		ref, before, dst = &fl.indexer_qk, &fl.attn_q, &fb.idx_qk
	case .Indexer_K:
		return true, .None // Indexer_Q made these rows.
	case:
		return
	}

	record :: proc(
		executor: ^Qwen4_Vk_Hybrid_Executor, fb: ^Qwen4_Vk_Fitq_Batch, command: ^vk.Command,
		ref, before: ^Qwen4_Vk_Fitq_Ref, act, dst: ^vk.Buffer, tokens: int, perm_in, perm_out: Qwen4_Vk_Fitq_Perm,
		first := 0, stride := 0, // column and row distance of `dst`
	) -> Qwen4_Vk_Hybrid_Error {
		fv := executor.fitq_vk
		same_input := qwen4_vk_fitq_batch_same_input(before, ref)
		act_r := vk.Buffer_Range{buffer = act, size = u64(tokens * ref.k) * size_of(f32)}
		dst_r := vk.Buffer_Range{
			buffer = dst, offset = u64(first) * size_of(f32),
			size   = u64((tokens-1)*(stride if stride > 0 else ref.n) + ref.n) * size_of(f32),
		}
		qwen4_vk_fitq_batch_project_rows(
			&executor.ctx, command, &fv.rt, fb, ref^, act_r, dst_r, tokens, fv.a8_block_size,
			perm_in = perm_in, perm_out = perm_out, input_ready = same_input, out_stride = stride,
		) or_return
		vk.cmd_barrier_compute(command) // The next projection uses the same scratch.
		return .None
	}
	record(executor, fb, command, ref, before, act, dst, tokens, perm_in, perm_out, stride = stride) or_return
	#partial switch target {
	case .Attn_Qkv_Gate:
		if stride > 0 {
			record(executor, fb, command, &fl.attn_z, ref, act, out, tokens, {}, v_heads, first = ref.n, stride = stride) or_return
			return true, .None
		}
		record(executor, fb, command, &fl.attn_z, ref, act, &fb.gdn_z, tokens, {}, v_heads) or_return
		row := ref.n + fl.attn_z.n
		qwen4_vk_fitq_batch_copy_columns(command, dst, out, tokens, ref.n, 0, row, 0, ref.n, barrier_before = false, barrier_after = false)
		qwen4_vk_fitq_batch_copy_columns(command, &fb.gdn_z, out, tokens, fl.attn_z.n, 0, row, ref.n, fl.attn_z.n, barrier_before = false, barrier_after = true)
	case .Indexer_Q:
		q := cfg.indexer_head_count * cfg.indexer_key_length
		qwen4_vk_fitq_batch_copy_columns(command, dst, out, tokens, ref.n, 0, q, 0, q, barrier_before = false, barrier_after = false)
		qwen4_vk_fitq_batch_copy_columns(command, dst, &batch.idx_k_b, tokens, ref.n, q, ref.n-q, 0, ref.n-q, barrier_before = false, barrier_after = true)
	}
	return true, .None
}

// qwen4_vk_fitq_batch_copy_columns copies `count` columns of each row between two
// f32 matrices. The strides and the first columns are in elements.
@(private)
qwen4_vk_fitq_batch_copy_columns :: proc(
	command: ^vk.Command, src, dst: ^vk.Buffer, rows, src_stride, src_first, dst_stride, dst_first, count: int,
	barrier_before := true, barrier_after := true,
) {
	regions: [QWEN4_VK_HYBRID_BATCH_MAX_TOKENS]vulkan.BufferCopy = ---
	for row in 0 ..< rows {
		regions[row] = {
			vulkan.DeviceSize(src.base + u64(row*src_stride+src_first)*size_of(f32)),
			vulkan.DeviceSize(dst.base + u64(row*dst_stride+dst_first)*size_of(f32)),
			vulkan.DeviceSize(count * size_of(f32)),
		}
	}
	if barrier_before {
		qwen4_vk_fitq_barrier_bufs(command, {src})
	}
	vk.gpu_zone(command.ctx, command.buffer, "copy.activation", u64(rows * count * size_of(f32)))
	vulkan.CmdCopyBuffer(command.buffer, src.handle, dst.handle, u32(rows), &regions[0])
	if barrier_after {
		qwen4_vk_fitq_barrier_bufs(command, {dst})
	}
}

// qwen4_vk_fitq_batch_record_expert_input rotates and quantizes the FFN rows for the
// experts. The gate_up matrices of all experts of a layer use one input rotation.
qwen4_vk_fitq_batch_record_expert_input :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer, tokens: int,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	fv := executor.fitq_vk
	fb := batch.fitq_batch
	width := cfg.embedding_length
	blocks := tokens * width / fv.a8_block_size
	// The expert input buffer of the MoE plan is block-128 by contract.
	if fv.a8_block_size != 128 {
		return .Invalid_Argument
	}
	if err := vk.cmd_fitq_rotate_quantize_a8(
		command, &fv.rt,
		{buffer = &batch.ffn_mixed_b, size = u64(tokens * width) * size_of(f32)},
		fv.pool.meta[layer*cfg.expert_count].gu_in_signs,
		{buffer = &fb.moe_aq_all, size = u64(tokens * width)},
		{buffer = &fb.moe_as_all, size = u64(blocks) * size_of(f32)},
		{buffer = &fb.moe_am_all, size = u64(blocks) * size_of(i32)},
		width, tokens,
	); err != .None {
		return .Vulkan
	}
	qwen4_vk_fitq_batch_barrier_rw(command, {&fb.moe_aq_all, &fb.moe_as_all, &fb.moe_am_all})
	return .None
}

// qwen4_vk_fitq_batch_record_wave runs the buckets of a wave together, one stage after
// the other: gather, gate and up, SwiGLU, down, unrotate. Each bucket has its own rows
// in the scratch buffers, so only the stages need barriers. The experts are in the pool,
// or in the offload scratch when `offloaded`.
qwen4_vk_fitq_batch_record_wave :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer: int,
	wave: []Qwen4_Vk_Hybrid_Grouped_Entry,
	offloaded: bool,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	fv := executor.fitq_vk
	fb := batch.fitq_batch
	ctx := &executor.ctx
	width := cfg.embedding_length
	ff := cfg.expert_ff_len
	bs := quant.fitq_a8_effective_block_size(width, fv.a8_block_size)
	row_bytes := u64(width) * size_of(f32)
	gate_up_bytes := u64(2*ff) * size_of(f32)
	swiglu, pipe_err := qwen4_vk_fitq_batch_ensure_swiglu(ctx, fb)
	if pipe_err != .None {
		return .Vulkan
	}

	Bucket :: struct {
		em:                  ^Qwen4_Vk_Fitq_Expert_Meta,
		weights:             ^vk.Buffer,
		offset:              u64,
		flat, first, count:  int,
		output:              u64,
	}
	buckets: [QWEN4_VK_HYBRID_GROUPED_MAX_BUCKETS_HIGH]Bucket = ---
	if len(wave) > len(buckets) {
		return .Invalid_Argument
	}
	rows := 0
	for entry, index in wave {
		flat := layer*cfg.expert_count + int(entry.bucket.expert_id)
		buckets[index] = {
			em      = &fv.pool.meta[flat],
			weights = &batch.offload_scratch if offloaded else &fv.pool.arena_chunks[entry.chunk],
			offset  = entry.offset,
			flat    = flat,
			first   = rows,
			count   = int(entry.bucket.count),
			output  = u64(entry.gpu_offset) * row_bytes,
		}
		// The first row of a bucket is also the offset of its descriptors.
		rows = qwen4_vk_hybrid_batch_ceil(rows + int(entry.bucket.count), fb.row_align) * fb.row_align
	}
	if rows == 0 || rows > fb.max_rows {
		return .Invalid_Argument
	}
	active := buckets[:len(wave)]

	// The wave before this one can still use the scratch rows.
	qwen4_vk_fitq_batch_barrier_rw(command, {&fb.a_q, &fb.a_scales, &fb.a_sums})
	gather, gather_err := qwen4_vk_fitq_batch_ensure_gather(ctx, fb)
	if gather_err != .None {
		return .Vulkan
	}
	gathers: [QWEN4_VK_HYBRID_GROUPED_MAX_BUCKETS_HIGH]vk.Fitq_Gather_Bucket = ---
	for entry, index in wave {
		// `row_ids_b` has the token of each route entry of the layer.
		gathers[index] = {int(entry.bucket.offset), active[index].first, active[index].count}
	}
	if err := vk.cmd_fitq_gather_rows(
		command, gather, {buffer = &batch.row_ids_b},
		{{buffer = &fb.moe_aq_all}, {buffer = &fb.moe_as_all}, {buffer = &fb.moe_am_all}},
		{{buffer = &fb.a_q}, {buffer = &fb.a_scales}, {buffer = &fb.a_sums}},
		width, bs, gathers[:len(wave)],
	); err != .None {
		return .Vulkan
	}
	qwen4_vk_fitq_batch_barrier_rw(command, {&fb.a_q, &fb.a_scales, &fb.a_sums})

	for b in active {
		em := b.em
		gate_up := Qwen4_Vk_Fitq_Ref{
			kind = .Packed, code = em.gu_code, n = 2 * ff, k = width, unit = em.gu_unit,
			weights_range = {buffer = b.weights, offset = b.offset + em.gu_streams_off, size = em.gu_streams_size},
			s_row_range   = {buffer = b.weights, offset = b.offset + em.gu_srow_off, size = em.gu_srow_size},
		}
		out_r := vk.Buffer_Range{buffer = &fb.moe_gu_out, offset = u64(b.first) * gate_up_bytes, size = u64(b.count) * gate_up_bytes}
		qwen4_vk_fitq_batch_record_gemm(ctx, command, fb, gate_up, out_r, b.count, b.first, bs) or_return
	}
	qwen4_vk_fitq_batch_barrier_rw(command, {&fb.moe_gu_out, &fb.a_q, &fb.a_scales, &fb.a_sums})

	sign_range :: proc(pool: ^Qwen4_Vk_Fitq_Pool, buffer: ^vk.Buffer, flat: int) -> vk.Buffer_Range {
		stride := buffer.size / u64(len(pool.meta))
		return {buffer = buffer, offset = u64(flat) * stride, size = stride}
	}
	// This stage removes the rotation of gate and up, and rotates and quantizes for down.
	vk.cmd_bind_pipeline(command, swiglu)
	params := vk.Fitq_Swiglu_A8_Params{hidden = u32(ff), experts = 1, gate_splits = 1}
	vk.cmd_push_constants(command, swiglu, &params, size_of(params))
	for b in active {
		aq_r, as_r, am_r := qwen4_vk_fitq_batch_a8_ranges(fb, ff, b.count, b.first, bs)
		ranges := [6]vk.Buffer_Range{
			{buffer = &fb.moe_gu_out, offset = u64(b.first) * gate_up_bytes, size = u64(b.count) * gate_up_bytes},
			sign_range(&fv.pool, &fv.pool.moe_gu_os, b.flat),
			sign_range(&fv.pool, &fv.pool.moe_dn_is, b.flat),
			aq_r, as_r, am_r,
		}
		if err := vk.cmd_push_descriptor_ranges(command, swiglu, ranges[:]); err != .None {
			return .Vulkan
		}
		vk.cmd_dispatch(command, u32(ff / 128), 1, u32(b.count))
	}
	qwen4_vk_fitq_batch_barrier_rw(command, {&fb.a_q, &fb.a_scales, &fb.a_sums})

	down_ref :: proc(pool: ^Qwen4_Vk_Fitq_Pool, b: Bucket, width, ff: int) -> Qwen4_Vk_Fitq_Ref {
		return {
			kind = .Packed, code = b.em.dn_code, n = width, k = ff, unit = b.em.dn_unit,
			weights_range    = {buffer = b.weights, offset = b.offset + b.em.dn_streams_off, size = b.em.dn_streams_size},
			s_row_range      = {buffer = b.weights, offset = b.offset + b.em.dn_srow_off, size = b.em.dn_srow_size},
			out_signs_packed = sign_range(pool, &pool.moe_dn_os, b.flat),
		}
	}
	use_grouped_unrot := len(active) > 1 && fb.moe_unrot_groups.handle != 0 && width % 128 == 0
	unrot_groups: [QWEN4_VK_HYBRID_GROUPED_MAX_BUCKETS_HIGH]vk.Fitq_Unrotate_Group = ---
	unrot_total_rows := 0
	if use_grouped_unrot {
		for b, index in active {
			unrot_total_rows += b.count
			unrot_groups[index] = {
				in_row   = u32(b.first),
				out_row  = u32(wave[index].gpu_offset),
				sign_row = u32(b.flat),
				end_row  = u32(unrot_total_rows),
			}
		}
		update_bytes := u64(len(active)) * size_of(vk.Fitq_Unrotate_Group)
		vk.cmd_barrier_buffers(command, {&fb.moe_unrot_groups}, {}, {.TRANSFER_WRITE}, {.COMPUTE_SHADER}, {.TRANSFER})
		vk.gpu_zone(command.ctx, command.buffer, "update", update_bytes)
		vulkan.CmdUpdateBuffer(
			command.buffer, fb.moe_unrot_groups.handle,
			vulkan.DeviceSize(fb.moe_unrot_groups.base),
			vulkan.DeviceSize(update_bytes),
			&unrot_groups[0],
		)
	}
	for b in active {
		y_r := vk.Buffer_Range{buffer = &fb.y, offset = u64(b.first) * row_bytes, size = u64(b.count) * row_bytes}
		qwen4_vk_fitq_batch_record_gemm(ctx, command, fb, down_ref(&fv.pool, b, width, ff), y_r, b.count, b.first, bs) or_return
	}
	qwen4_vk_fitq_batch_barrier_rw(command, {&fb.y})
	if use_grouped_unrot {
		grouped_pipe, g_err := qwen4_vk_fitq_batch_ensure_unrotate_grouped(ctx, fb)
		if g_err != .None {
			return .Vulkan
		}
		vk.cmd_barrier_buffers(command, {&fb.moe_unrot_groups}, {.TRANSFER_WRITE}, {.SHADER_READ}, {.TRANSFER}, {.COMPUTE_SHADER})
		if err := vk.cmd_fitq_unrotate_grouped(
			command, grouped_pipe,
			{buffer = &fb.y},
			{buffer = &fv.pool.moe_dn_os},
			{buffer = &batch.moe_out_b},
			{buffer = &fb.moe_unrot_groups, size = u64(len(active)) * size_of(vk.Fitq_Unrotate_Group)},
			width, unrot_total_rows, len(active),
		); err != .None {
			return .Vulkan
		}
	} else {
		for b in active {
			y_r := vk.Buffer_Range{buffer = &fb.y, offset = u64(b.first) * row_bytes, size = u64(b.count) * row_bytes}
			out_r := vk.Buffer_Range{buffer = &batch.moe_out_b, offset = b.output, size = u64(b.count) * row_bytes}
			qwen4_vk_fitq_batch_record_unrotate(ctx, command, fb, down_ref(&fv.pool, b, width, ff), y_r, out_r, b.count) or_return
		}
	}
	qwen4_vk_fitq_batch_barrier_rw(command, {&batch.moe_out_b, &fb.y})
	executor.counters.prefill_grouped_gemm_rows += u64(rows)
	return .None
}

// qwen4_vk_fitq_batch_record_output projects the mixed head rows to logits: all
// `tokens` rows to `logits_b`, or the last row to `logits_buf`.
qwen4_vk_fitq_batch_record_output :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	tokens: int,
	all_rows: bool,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	fv := executor.fitq_vk
	rows := all_rows ? tokens : 1
	row_bytes := u64(cfg.embedding_length) * size_of(f32)
	head_r := vk.Buffer_Range{buffer = &batch.head_b, offset = u64(tokens-rows) * row_bytes, size = u64(rows) * row_bytes}
	out_r := vk.Buffer_Range{
		buffer = &batch.logits_b if all_rows else &executor.trunk_buffers.logits_buf,
		size   = u64(rows * cfg.vocab_size) * size_of(f32),
	}
	return qwen4_vk_fitq_batch_project_rows(
		&executor.ctx, command, &fv.rt, batch.fitq_batch, fv.output, head_r, out_r, rows, fv.a8_block_size,
	)
}

// The parity test sets these to give the batch path the routes of the token loop.
@(private)
fitq_batch_force_route_ids: []i32
@(private)
fitq_batch_force_route_weights: []f32
@(private)
fitq_batch_force_route_stride_tok: int
@(private)
fitq_single_route_hook: proc(layer, pos: int, ids: []u32, weights: []f32)

@(private)
fitq_batch_force_routes :: proc(batch: ^Qwen4_Vk_Hybrid_Batch, layer, start_pos, tokens, top_k: int) {
	if fitq_batch_force_route_ids == nil {
		return
	}
	from := (layer*fitq_batch_force_route_stride_tok + start_pos) * top_k
	copy(batch.route_ids[:tokens*top_k], fitq_batch_force_route_ids[from:])
	copy(batch.route_weights[:tokens*top_k], fitq_batch_force_route_weights[from:])
}
