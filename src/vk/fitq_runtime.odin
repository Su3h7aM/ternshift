package vk

import "vendor:vulkan"
import "../quant"

FITQ_QUANTIZE_A8_SHADER :: "fitq_quantize_a8.spv"
FITQ_ROW_I8_SHADER :: "fitq_gemv_row_i8.spv"
FITQ_ROTATE_QUANTIZE_A8_SHADER :: "fitq_rotate_quantize_a8.spv"

FITQ_QUANTIZE_A8_BINDINGS :: 4
FITQ_ROW_I8_BINDINGS :: 4
FITQ_ROTATE_QUANTIZE_A8_BINDINGS :: 5
FITQ_ROW_I8_ROWS_PER_WORKGROUP :: 8

// Fitq_Quantize_Params mirrors `Params` in `fitq_quantize_a8.bento`.
Fitq_Quantize_Params :: struct #packed {
	k:            u32,
	a8_block_size: u32,
}

#assert(size_of(Fitq_Quantize_Params) == 8)

// Fitq_Row_I8_Params mirrors `Params` in `fitq_gemv_row_i8.bento`.
Fitq_Row_I8_Params :: struct #packed {
	n:          u32,
	k:          u32,
	out_offset: u32,
	scale_f16:  u32,
	reserved:   u32,
	reserved2:  u32,
}

#assert(size_of(Fitq_Row_I8_Params) == 24)

// Fitq_Rotate_Quantize_Params mirrors `Params` in `fitq_rotate_quantize_a8.bento`.
Fitq_Rotate_Quantize_Params :: struct #packed {
	k:         u32,
	rows:      u32,
	reserved:  u32,
	reserved2: u32,
}

#assert(size_of(Fitq_Rotate_Quantize_Params) == 16)

// Fitq_Runtime lazily owns the FITQ 2.0 push-descriptor compute pipelines
// shared by the A8 quantizer, the 15 packed-code GEMV kernels, the shared
// 8-bit row GEMV, and the Hadamard rotation kernel.
Fitq_Runtime :: struct {
	ctx:       ^Compute_Context,
	gemv:      [quant.Fitq_Code]Compute_Pipeline,
	gemv_ok:   [quant.Fitq_Code]bool,
	gemv_batch: [quant.Fitq_Code]Compute_Pipeline,
	gemv_batch_ok: [quant.Fitq_Code]bool,
	gemv_shortlist:    [quant.Fitq_Code]Compute_Pipeline,
	gemv_shortlist_ok: [quant.Fitq_Code]bool,
	quant:     Compute_Pipeline,
	quant_ok:  bool,
	row_i8:    Compute_Pipeline,
	row_i8_ok: bool,
	rotate:       Compute_Pipeline,
	rotate_ok:    bool,
	rotate_quant: Compute_Pipeline,
	rotate_quant_ok: bool,
	swiglu:       Compute_Pipeline,
	swiglu_ok:    bool,
	combine:      Compute_Pipeline,
	combine_ok:   bool,
}

// fitq_runtime_init prepares an empty runtime bound to `ctx`.
fitq_runtime_init :: proc(rt: ^Fitq_Runtime, ctx: ^Compute_Context) {
	rt^ = {}
	rt.ctx = ctx
}

// fitq_runtime_destroy destroys every pipeline the runtime created.
fitq_runtime_destroy :: proc(rt: ^Fitq_Runtime, ctx: ^Compute_Context) {
	if rt == nil {
		return
	}
	for code in quant.Fitq_Code {
		if rt.gemv_ok[code] {
			destroy_compute_pipeline(ctx, &rt.gemv[code])
			rt.gemv_ok[code] = false
		}
		if rt.gemv_batch_ok[code] {
			destroy_compute_pipeline(ctx, &rt.gemv_batch[code])
			rt.gemv_batch_ok[code] = false
		}
		if rt.gemv_shortlist_ok[code] {
			destroy_compute_pipeline(ctx, &rt.gemv_shortlist[code])
			rt.gemv_shortlist_ok[code] = false
		}
	}
	if rt.quant_ok {
		destroy_compute_pipeline(ctx, &rt.quant)
		rt.quant_ok = false
	}
	if rt.row_i8_ok {
		destroy_compute_pipeline(ctx, &rt.row_i8)
		rt.row_i8_ok = false
	}
	if rt.rotate_ok {
		destroy_compute_pipeline(ctx, &rt.rotate)
		rt.rotate_ok = false
	}
	if rt.rotate_quant_ok {
		destroy_compute_pipeline(ctx, &rt.rotate_quant)
		rt.rotate_quant_ok = false
	}
	if rt.swiglu_ok {
		destroy_compute_pipeline(ctx, &rt.swiglu)
		rt.swiglu_ok = false
	}
	if rt.combine_ok {
		destroy_compute_pipeline(ctx, &rt.combine)
		rt.combine_ok = false
	}
	rt^ = {}
}

@(private)
fitq_runtime_create_push_pipeline :: proc(
	rt: ^Fitq_Runtime,
	shader_name: string,
	bindings: int,
	push_size: u32,
) -> (
	pipeline: Compute_Pipeline,
	err: Vk_Error,
) {
	shader := load_shader(shader_name, ctx = rt.ctx) or_return
	defer destroy_shader(&shader)
	p := create_compute_pipeline(rt.ctx, shader, bindings, push_size, push_descriptors = true) or_return
	if !p.push_descriptors {
		destroy_compute_pipeline(rt.ctx, &p)
		return {}, .Device_Unsupported
	}
	return p, .None
}

@(private)
fitq_runtime_ensure_gemv :: proc(
	rt: ^Fitq_Runtime,
	code: quant.Fitq_Code,
) -> (
	pipeline: ^Compute_Pipeline,
	err: Vk_Error,
) {
	if !rt.gemv_ok[code] {
		p, create_err := fitq_runtime_create_push_pipeline(
			rt, fitq_gemv_shader_name(code), FITQ_GEMV_BINDING_COUNT, u32(size_of(Fitq_Gemv_Params)),
		)
		if create_err != .None {
			return nil, create_err
		}
		rt.gemv[code] = p
		rt.gemv_ok[code] = true
	}
	return &rt.gemv[code], .None
}

@(private)
fitq_runtime_ensure_quant :: proc(
	rt: ^Fitq_Runtime,
) -> (
	pipeline: ^Compute_Pipeline,
	err: Vk_Error,
) {
	if !rt.quant_ok {
		p, create_err := fitq_runtime_create_push_pipeline(
			rt, FITQ_QUANTIZE_A8_SHADER, FITQ_QUANTIZE_A8_BINDINGS, u32(size_of(Fitq_Quantize_Params)),
		)
		if create_err != .None {
			return nil, create_err
		}
		rt.quant = p
		rt.quant_ok = true
	}
	return &rt.quant, .None
}

@(private)
fitq_runtime_ensure_row_i8 :: proc(
	rt: ^Fitq_Runtime,
) -> (
	pipeline: ^Compute_Pipeline,
	err: Vk_Error,
) {
	if !rt.row_i8_ok {
		p, create_err := fitq_runtime_create_push_pipeline(
			rt, FITQ_ROW_I8_SHADER, FITQ_ROW_I8_BINDINGS, u32(size_of(Fitq_Row_I8_Params)),
		)
		if create_err != .None {
			return nil, create_err
		}
		rt.row_i8 = p
		rt.row_i8_ok = true
	}
	return &rt.row_i8, .None
}

@(private)
fitq_runtime_ensure_rotate :: proc(
	rt: ^Fitq_Runtime,
) -> (
	pipeline: ^Compute_Pipeline,
	err: Vk_Error,
) {
	if !rt.rotate_ok {
		p, create_err := create_fitq_rotate_pipeline(rt.ctx)
		if create_err != .None {
			return nil, create_err
		}
		if !p.push_descriptors {
			destroy_compute_pipeline(rt.ctx, &p)
			return nil, .Device_Unsupported
		}
		rt.rotate = p
		rt.rotate_ok = true
	}
	return &rt.rotate, .None
}

@(private)
fitq_runtime_ensure_rotate_quantize :: proc(
	rt: ^Fitq_Runtime,
) -> (
	pipeline: ^Compute_Pipeline,
	err: Vk_Error,
) {
	if !rt.rotate_quant_ok {
		p, create_err := fitq_runtime_create_push_pipeline(
			rt, FITQ_ROTATE_QUANTIZE_A8_SHADER, FITQ_ROTATE_QUANTIZE_A8_BINDINGS,
			u32(size_of(Fitq_Rotate_Quantize_Params)),
		)
		if create_err != .None {
			return nil, create_err
		}
		rt.rotate_quant = p
		rt.rotate_quant_ok = true
	}
	return &rt.rotate_quant, .None
}

@(private)
fitq_runtime_apply_rotate :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	src, dst, signs: Buffer_Range,
	rows, width, block_size: int,
	signs_after: bool,
) -> Vk_Error {
	pipeline, err := fitq_runtime_ensure_rotate(rt)
	if err != .None {
		return err
	}
	cmd_bind_pipeline(command, pipeline)
	ranges := [3]Buffer_Range{src, dst, signs}
	if push_err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); push_err != .None {
		return push_err
	}
	params := Hadamard_Params {
		rows       = u32(rows),
		width      = u32(width),
		block_size = u32(block_size),
		sign_mode  = signs_after ? 2 : 1,
	}
	cmd_push_constants(command, pipeline, &params, size_of(params))
	cmd_dispatch(command, u32(width / block_size), u32(rows), 1)
	return .None
}

// cmd_fitq_rotate_in applies the input Hadamard rotation when `rot_in > 1`.
cmd_fitq_rotate_in :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	x_range, scratch_rot_range, in_signs_range: Buffer_Range,
	k, rot_in: int,
) -> Vk_Error {
	if rot_in <= 1 {
		return .None
	}
	return fitq_runtime_apply_rotate(command, rt, x_range, scratch_rot_range, in_signs_range, 1, k, rot_in, false)
}

// cmd_fitq_rotate_out applies the output unrotation when `rot_out > 1`.
cmd_fitq_rotate_out :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	src_range, out_range, out_signs_range: Buffer_Range,
	n, rot_out: int,
) -> Vk_Error {
	if rot_out <= 1 {
		return .None
	}
	return fitq_runtime_apply_rotate(command, rt, src_range, out_range, out_signs_range, 1, n, rot_out, true)
}

// cmd_fitq_quantize_a8 records one block-A8 quantization dispatch for `k`
// FP32 activation elements. The descriptor base is the range offset; the
// shader writes `a_q[a_range.offset...]` in its own address space.
cmd_fitq_quantize_a8 :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	x_range, a_q_range, a_scales_range, a_sums_range: Buffer_Range,
	k, block_size: int,
) -> Vk_Error {
	ensure(k > 0 && block_size > 0 && k % block_size == 0 && block_size % 4 == 0, "invalid FITQ A8 shape")
	pipeline, err := fitq_runtime_ensure_quant(rt)
	if err != .None {
		return err
	}
	cmd_bind_pipeline(command, pipeline)
	ranges := [4]Buffer_Range{x_range, a_q_range, a_scales_range, a_sums_range}
	if push_err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); push_err != .None {
		return push_err
	}
	params := Fitq_Quantize_Params {
		k             = u32(k),
		a8_block_size = u32(block_size),
	}
	cmd_push_constants(command, pipeline, &params, size_of(params))
	n_blocks := u32(k / block_size)
	cmd_dispatch(command, (n_blocks + 1) / 2)
	return .None
}

// cmd_fitq_rotate_quantize_a8 records one fused block-128 rotation and A8
// quantization dispatch for `rows` activation rows. `signs_range` holds the
// packed LSB-first sign bitvector (`ceil(k / 32)` u32 words). It records no
// barrier.
cmd_fitq_rotate_quantize_a8 :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	x_range, signs_range, a_q_range, a_scales_range, a_sums_range: Buffer_Range,
	k, rows: int,
) -> Vk_Error {
	ensure(k > 0 && rows > 0 && k % 128 == 0, "invalid fused FITQ rotate-quantize shape")
	pipeline, err := fitq_runtime_ensure_rotate_quantize(rt)
	if err != .None {
		return err
	}
	cmd_bind_pipeline(command, pipeline)
	ranges := [5]Buffer_Range{x_range, signs_range, a_q_range, a_scales_range, a_sums_range}
	if push_err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); push_err != .None {
		return push_err
	}
	params := Fitq_Rotate_Quantize_Params {
		k    = u32(k),
		rows = u32(rows),
	}
	cmd_push_constants(command, pipeline, &params, size_of(params))
	cmd_dispatch(command, u32(k / 128), u32(rows), 1)
	return .None
}

fitq_gemv_shortlist_supported :: proc(code: quant.Fitq_Code) -> bool {
	#partial switch code {
	case .FQ3P5, .FQ4, .FQ4P5, .FQ5:
		return true
	}
	return false
}

@(private)
fitq_gemv_shortlist_shader_name :: proc(code: quant.Fitq_Code) -> string {
	#partial switch code {
	case .FQ3P5: return "fitq_gemv_shortlist_fq3p5.spv"
	case .FQ4:   return "fitq_gemv_shortlist_fq4.spv"
	case .FQ4P5: return "fitq_gemv_shortlist_fq4p5.spv"
	case .FQ5:   return "fitq_gemv_shortlist_fq5.spv"
	}
	return ""
}

@(private)
fitq_runtime_ensure_gemv_shortlist :: proc(
	rt: ^Fitq_Runtime,
	code: quant.Fitq_Code,
) -> (
	pipeline: ^Compute_Pipeline,
	err: Vk_Error,
) {
	name := fitq_gemv_shortlist_shader_name(code)
	if name == "" {
		return nil, .Device_Unsupported
	}
	if !rt.gemv_shortlist_ok[code] {
		p, create_err := fitq_runtime_create_push_pipeline(
			rt, name, FITQ_GEMV_BINDING_COUNT + 1, u32(size_of(Fitq_Gemv_Params)),
		)
		if create_err != .None {
			return nil, create_err
		}
		rt.gemv_shortlist[code] = p
		rt.gemv_shortlist_ok[code] = true
	}
	return &rt.gemv_shortlist[code], .None
}

@(private)
fitq_runtime_dispatch_gemv_shortlist :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	code: quant.Fitq_Code,
	streams_range, s_row_range, a_q_range, a_scales_range, a_sums_range, out_range, tile_ids_range: Buffer_Range,
	n, k, block_size, out_offset, tile_count: int,
	unit, centre: f32,
) -> Vk_Error {
	pipeline, err := fitq_runtime_ensure_gemv_shortlist(rt, code)
	if err != .None {
		return err
	}
	cmd_bind_pipeline(command, pipeline)
	ranges := [7]Buffer_Range{streams_range, s_row_range, a_q_range, a_scales_range, a_sums_range, out_range, tile_ids_range}
	if push_err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); push_err != .None {
		return push_err
	}
	params, _ := fitq_gemv_params(code, n, k, block_size, out_offset, unit, centre)
	params.reserved = u32(tile_count)
	groups := u32((tile_count + 3) / 4)
	cmd_fitq_gemv(command, pipeline, code, params, groups)
	return .None
}

@(private)
fitq_runtime_dispatch_gemv :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	code: quant.Fitq_Code,
	streams_range, s_row_range, a_q_range, a_scales_range, a_sums_range, out_range: Buffer_Range,
	n, k, block_size, out_offset: int,
	unit, centre: f32,
) -> Vk_Error {
	pipeline, err := fitq_runtime_ensure_gemv(rt, code)
	if err != .None {
		return err
	}
	cmd_bind_pipeline(command, pipeline)
	ranges := [6]Buffer_Range{streams_range, s_row_range, a_q_range, a_scales_range, a_sums_range, out_range}
	if push_err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); push_err != .None {
		return push_err
	}
	params, groups := fitq_gemv_params(code, n, k, block_size, out_offset, unit, centre)
	cmd_fitq_gemv(command, pipeline, code, params, groups)
	return .None
}

// cmd_fitq_gemv_a8 records one packed-code GEMV dispatch from an activation
// that is already quantized. It records no barrier.
cmd_fitq_gemv_a8 :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	code: quant.Fitq_Code,
	streams_range, s_row_range, a_q_range, a_scales_range, a_sums_range, out_range: Buffer_Range,
	n, k, block_size, out_offset: int,
	unit, centre: f32,
) -> Vk_Error {
	return fitq_runtime_dispatch_gemv(
		command, rt, code, streams_range, s_row_range, a_q_range, a_scales_range, a_sums_range,
		out_range, n, k, block_size, out_offset, unit, centre,
	)
}

@(private)
fitq_runtime_range_or :: proc(range: Buffer_Range, fallback: Buffer_Range) -> Buffer_Range {
	if range.buffer == nil || range.buffer.handle == 0 {
		return fallback
	}
	return range
}

@(private)
fitq_runtime_barrier_range :: proc(command: ^Command, range: Buffer_Range) {
	if range.buffer == nil || range.buffer.handle == 0 {
		return
	}
	size := range.size
	if size == 0 {
		size = range.buffer.size - range.offset
	}
	barrier := vulkan.BufferMemoryBarrier {
		sType               = .BUFFER_MEMORY_BARRIER,
		srcAccessMask       = {.SHADER_READ, .SHADER_WRITE},
		dstAccessMask       = {.SHADER_READ, .SHADER_WRITE},
		srcQueueFamilyIndex = vulkan.QUEUE_FAMILY_IGNORED,
		dstQueueFamilyIndex = vulkan.QUEUE_FAMILY_IGNORED,
		buffer              = range.buffer.handle,
		offset              = vulkan.DeviceSize(range.offset),
		size                = vulkan.DeviceSize(size),
	}
	vulkan.CmdPipelineBarrier(
		command.buffer, {.COMPUTE_SHADER}, {.COMPUTE_SHADER},
		{}, 0, nil, 1, &barrier, 0, nil,
	)
}

// cmd_fitq_linear records a full FITQ 2.0 linear pass:
// optional rotate in -> A8 quantize -> packed GEMV -> optional rotate out.
// Ranges carry all buffer offsets. The helper places barriers between stages
// and before its output becomes visible.
cmd_fitq_linear :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	code: quant.Fitq_Code,
	streams_range, s_row_range, in_signs_range, out_signs_range: Buffer_Range,
	x_range, scratch_rot_range, a_q_range, a_scales_range, a_sums_range: Buffer_Range,
	out_range, scratch_out_range: Buffer_Range,
	n, k, block_size, rot_in, rot_out: int,
	unit, centre: f32,
) -> Vk_Error {
	if rot_in > 1 && rot_in == 128 && block_size == 128 {
		if err := cmd_fitq_rotate_quantize_a8(command, rt, x_range, in_signs_range, a_q_range, a_scales_range, a_sums_range, k, 1); err != .None {
			return err
		}
	} else {
		src := x_range
		if rot_in > 1 {
			if err := cmd_fitq_rotate_in(command, rt, x_range, scratch_rot_range, in_signs_range, k, rot_in); err != .None {
				return err
			}
			fitq_runtime_barrier_range(command, scratch_rot_range)
			src = scratch_rot_range
		}
		if err := cmd_fitq_quantize_a8(command, rt, src, a_q_range, a_scales_range, a_sums_range, k, block_size); err != .None {
			return err
		}
	}
	fitq_runtime_barrier_range(command, a_q_range)
	fitq_runtime_barrier_range(command, a_scales_range)
	fitq_runtime_barrier_range(command, a_sums_range)
	dst := out_range
	if rot_out > 1 {
		dst = scratch_out_range
	}
	if err := fitq_runtime_dispatch_gemv(
		command, rt, code, streams_range, s_row_range, a_q_range, a_scales_range, a_sums_range,
		dst, n, k, block_size, 0, unit, centre,
	); err != .None {
		return err
	}
	if rot_out > 1 {
		fitq_runtime_barrier_range(command, scratch_out_range)
		if err := cmd_fitq_rotate_out(command, rt, scratch_out_range, out_range, out_signs_range, n, rot_out); err != .None {
			return err
		}
	}
	fitq_runtime_barrier_range(command, out_range)
	return .None
}

// cmd_fitq_row_i8_gemv records the shared 8-bit row GEMV for `plain8` (F32 row
// scales) and `int8row` (F16 row scales) in A16 FP32. It records no barrier.
cmd_fitq_row_i8_gemv :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	weights_range, row_scales_range, x_range, out_range: Buffer_Range,
	n, k, out_offset: int,
	scale_f16: bool,
) -> Vk_Error {
	pipeline, err := fitq_runtime_ensure_row_i8(rt)
	if err != .None {
		return err
	}
	cmd_bind_pipeline(command, pipeline)
	ranges := [4]Buffer_Range{weights_range, row_scales_range, x_range, out_range}
	if push_err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); push_err != .None {
		return push_err
	}
	params := Fitq_Row_I8_Params {
		n          = u32(n),
		k          = u32(k),
		out_offset = u32(out_offset),
		scale_f16  = scale_f16 ? u32(1) : u32(0),
	}
	cmd_push_constants(command, pipeline, &params, size_of(params))
	cmd_dispatch(command, u32((n + FITQ_ROW_I8_ROWS_PER_WORKGROUP - 1) / FITQ_ROW_I8_ROWS_PER_WORKGROUP))
	return .None
}

// cmd_fitq_row_i8_linear records a full plain8 or int8row linear pass in A16
// FP32: optional rotate in -> row GEMV -> optional rotate out. The helper
// places barriers between stages and before its output becomes visible.
cmd_fitq_row_i8_linear :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	weights_range, row_scales_range, in_signs_range, out_signs_range: Buffer_Range,
	x_range, scratch_rot_range, out_range, scratch_out_range: Buffer_Range,
	n, k, rot_in, rot_out: int,
	scale_f16: bool,
) -> Vk_Error {
	src_x := x_range
	if rot_in > 1 {
		if err := cmd_fitq_rotate_in(command, rt, x_range, scratch_rot_range, in_signs_range, k, rot_in); err != .None {
			return err
		}
		fitq_runtime_barrier_range(command, scratch_rot_range)
		src_x = scratch_rot_range
	}
	dst := out_range
	if rot_out > 1 {
		dst = scratch_out_range
	}
	if err := cmd_fitq_row_i8_gemv(
		command, rt, weights_range, row_scales_range, src_x, dst, n, k, 0, scale_f16,
	); err != .None {
		return err
	}
	if rot_out > 1 {
		fitq_runtime_barrier_range(command, scratch_out_range)
		if err := cmd_fitq_rotate_out(command, rt, scratch_out_range, out_range, out_signs_range, n, rot_out); err != .None {
			return err
		}
	}
	fitq_runtime_barrier_range(command, out_range)
	return .None
}
