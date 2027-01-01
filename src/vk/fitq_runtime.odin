package vk

import "vendor:vulkan"
import "../quant"

FITQ_QUANTIZE_A8_SHADER :: "fitq_quantize_a8.spv"
FITQ_QUANTIZE_A8_GENERIC_SHADER :: "fitq_quantize_a8_generic.spv"
FITQ_DEQUANTIZE_A8_SHADER :: "fitq_dequantize_a8.spv"
FITQ_ROW_I8_SHADER :: "fitq_gemv_row_i8.spv"
FITQ_ROTATE_QUANTIZE_A8_SHADER :: "fitq_rotate_quantize_a8.spv"

FITQ_QUANTIZE_A8_BINDINGS :: 4
FITQ_DEQUANTIZE_A8_BINDINGS :: 3
FITQ_ROW_I8_BINDINGS :: 4
FITQ_ROTATE_QUANTIZE_A8_BINDINGS :: 5
FITQ_ROW_I8_ROWS_PER_WORKGROUP :: 8
FITQ_GEMM_A16_BINDINGS         :: 4
FITQ_GEMM_A16_ROWS_PER_WORKGROUP :: 64

@(rodata)
fitq_gemm_a16_shaders := [quant.Fitq_Code]string{
	.FQ0P5  = "fitq_gemm_a16_fq0p5.spv",
	.FQ0P75 = "fitq_gemm_a16_fq0p75.spv",
	.FQ1    = "fitq_gemm_a16_fq1.spv",
	.FQ1P25 = "fitq_gemm_a16_fq1p25.spv",
	.FQ1P5  = "fitq_gemm_a16_fq1p5.spv",
	.FQ1P75 = "fitq_gemm_a16_fq1p75.spv",
	.FQ2    = "fitq_gemm_a16_fq2.spv",
	.FQ2P5  = "fitq_gemm_a16_fq2p5.spv",
	.FQ3    = "fitq_gemm_a16_fq3.spv",
	.FQ3P5  = "fitq_gemm_a16_fq3p5.spv",
	.FQ4    = "fitq_gemm_a16_fq4.spv",
	.FQ4P5  = "fitq_gemm_a16_fq4p5.spv",
	.FQ5    = "fitq_gemm_a16_fq5.spv",
	.FQ5P5  = "fitq_gemm_a16_fq5p5.spv",
	.FQ6    = "fitq_gemm_a16_fq6.spv",
}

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
	gemv_a16:      [quant.Fitq_Code]Compute_Pipeline,
	gemv_a16_ok:   [quant.Fitq_Code]bool,
	quant:     Compute_Pipeline,
	quant_ok:  bool,
	quant_gen:    Compute_Pipeline,
	quant_gen_ok: bool,
	quant_deq:    Compute_Pipeline,
	quant_deq_ok: bool,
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

// fitq_runtime_warm creates every pipeline this runtime can hold, so the
// shared pipeline cache compiles their shaders at load instead of during a
// decode or verify step.
fitq_runtime_warm :: proc(rt: ^Fitq_Runtime) {
	if rt == nil || rt.ctx == nil {
		return
	}
	for code in quant.Fitq_Code {
		_, _ = fitq_runtime_ensure_gemv(rt, code)
		_, _ = fitq_runtime_ensure_gemv_a16(rt, code)
		if fitq_moe_batch_supported(code) {
			_, _ = fitq_runtime_ensure_gemv_batch(rt, code)
		}
		if fitq_gemv_shortlist_supported(code) {
			_, _ = fitq_runtime_ensure_gemv_shortlist(rt, code)
		}
	}
	_, _ = fitq_runtime_ensure_quant(rt)
	_, _ = fitq_runtime_ensure_quant_gen(rt)
	_, _ = fitq_runtime_ensure_quant_deq(rt)
	_, _ = fitq_runtime_ensure_row_i8(rt)
	_, _ = fitq_runtime_ensure_rotate(rt)
	_, _ = fitq_runtime_ensure_rotate_quantize(rt)
	_, _ = fitq_runtime_ensure_swiglu(rt)
	_, _ = fitq_runtime_ensure_combine(rt)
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
		if rt.gemv_a16_ok[code] {
			destroy_compute_pipeline(ctx, &rt.gemv_a16[code])
			rt.gemv_a16_ok[code] = false
		}
	}
	if rt.quant_ok {
		destroy_compute_pipeline(ctx, &rt.quant)
		rt.quant_ok = false
	}
	if rt.quant_gen_ok {
		destroy_compute_pipeline(ctx, &rt.quant_gen)
		rt.quant_gen_ok = false
	}
	if rt.quant_deq_ok {
		destroy_compute_pipeline(ctx, &rt.quant_deq)
		rt.quant_deq_ok = false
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
	rows := 1,
) -> Vk_Error {
	if rot_in <= 1 || rows <= 0 {
		return .None
	}
	return fitq_runtime_apply_rotate(command, rt, x_range, scratch_rot_range, in_signs_range, rows, k, rot_in, false)
}

// cmd_fitq_rotate_out applies the output unrotation when `rot_out > 1`.
cmd_fitq_rotate_out :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	src_range, out_range, out_signs_range: Buffer_Range,
	n, rot_out: int,
	rows := 1,
) -> Vk_Error {
	if rot_out <= 1 || rows <= 0 {
		return .None
	}
	return fitq_runtime_apply_rotate(command, rt, src_range, out_range, out_signs_range, rows, n, rot_out, true)
}

// cmd_fitq_quantize_a8 records one block-A8 quantization dispatch for `k`
// FP32 activation elements. `block_size` is the requested block width:
// `FITQ_A8_WHOLE_TOKEN` uses `k` elements per block and `0` uses the default of 128.
// `bs` passed to cmd_fitq_quantize_a8_blocks is already effective.
cmd_fitq_quantize_a8 :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	x_range, a_q_range, a_scales_range, a_sums_range: Buffer_Range,
	k, block_size: int,
) -> Vk_Error {
	bs := quant.fitq_a8_effective_block_size(k, block_size)
	return cmd_fitq_quantize_a8_blocks(command, rt, x_range, a_q_range, a_scales_range, a_sums_range, k, bs)
}

// cmd_fitq_quantize_a8_blocks records A8 quantization with an already effective
// block width `bs`. `bs` must divide `k` and be a multiple of 4. Block width 128
// uses the fast two-blocks-per-workgroup shader; other widths use the generic
// one-block-per-workgroup shader.
cmd_fitq_quantize_a8_blocks :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	x_range, a_q_range, a_scales_range, a_sums_range: Buffer_Range,
	k, bs: int,
) -> Vk_Error {
	ensure(k > 0 && bs > 0 && k % bs == 0 && bs % 4 == 0, "invalid FITQ A8 shape")
	if bs != 128 {
		pipeline, err := fitq_runtime_ensure_quant_gen(rt)
		if err != .None {
			return err
		}
		cmd_bind_pipeline(command, pipeline)
		ranges := [4]Buffer_Range{x_range, a_q_range, a_scales_range, a_sums_range}
		if push_err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); push_err != .None {
			return push_err
		}
		params := Fitq_Quantize_Params{k = u32(k), a8_block_size = u32(bs)}
		cmd_push_constants(command, pipeline, &params, size_of(params))
		cmd_dispatch(command, u32(k / bs), 1, 1)
		return .None
	}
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
		a8_block_size = u32(bs),
	}
	cmd_push_constants(command, pipeline, &params, size_of(params))
	n_blocks := u32(k / bs)
	cmd_dispatch(command, (n_blocks + 1) / 2)
	return .None
}

@(private)
fitq_runtime_ensure_quant_gen :: proc(rt: ^Fitq_Runtime) -> (^Compute_Pipeline, Vk_Error) {
	if !rt.quant_gen_ok {
		p, err := fitq_runtime_create_push_pipeline(
			rt, FITQ_QUANTIZE_A8_GENERIC_SHADER, FITQ_QUANTIZE_A8_BINDINGS, u32(size_of(Fitq_Quantize_Params)),
		)
		if err != .None {
			return nil, err
		}
		rt.quant_gen = p
		rt.quant_gen_ok = true
	}
	return &rt.quant_gen, .None
}

@(private)
fitq_runtime_ensure_quant_deq :: proc(rt: ^Fitq_Runtime) -> (^Compute_Pipeline, Vk_Error) {
	if !rt.quant_deq_ok {
		p, err := fitq_runtime_create_push_pipeline(
			rt, FITQ_DEQUANTIZE_A8_SHADER, FITQ_DEQUANTIZE_A8_BINDINGS, u32(size_of(Fitq_Quantize_Params)),
		)
		if err != .None {
			return nil, err
		}
		rt.quant_deq = p
		rt.quant_deq_ok = true
	}
	return &rt.quant_deq, .None
}

// cmd_fitq_dequantize_a8 expands block-A8 codes and scales back into `total_elems`
// FP32 activations in `x_deq_range`. It serves generic non-128 A8 execution where
// activations run through the shared A16 packed GEMM. It records no barrier.
cmd_fitq_dequantize_a8 :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	a_q_range, a_scales_range, x_deq_range: Buffer_Range,
	total_elems, block_size: int,
) -> Vk_Error {
	ensure(total_elems > 0 && total_elems % 4 == 0 && block_size >= 4, "invalid FITQ A8 dequantize shape")
	pipeline, err := fitq_runtime_ensure_quant_deq(rt)
	if err != .None {
		return err
	}
	cmd_bind_pipeline(command, pipeline)
	ranges := [FITQ_DEQUANTIZE_A8_BINDINGS]Buffer_Range{a_q_range, a_scales_range, x_deq_range}
	if push_err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); push_err != .None {
		return push_err
	}
	params := Fitq_Quantize_Params{k = u32(total_elems), a8_block_size = u32(block_size)}
	cmd_push_constants(command, pipeline, &params, size_of(params))
	words := u32(total_elems / 4)
	cmd_dispatch(command, (words + 63) / 64)
	return .None
}

// cmd_fitq_rotate_quantize_a8 records one fused block-128 rotation and block-128
// A8 quantization dispatch for `rows` activation rows. Callers may only enter
// when `rot_in == 128` and `block_size == 128`. `signs_range` holds packed u32
// sign bits (`ceil(k / 32)` words). It records no barrier.
cmd_fitq_rotate_quantize_a8 :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	x_range, signs_range, a_q_range, a_scales_range, a_sums_range: Buffer_Range,
	k, rows: int,
) -> Vk_Error {
	if k <= 0 || rows <= 0 || k % 128 != 0 {
		return .Invalid_Buffer_Size
	}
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
	bs := quant.fitq_a8_effective_block_size(k, block_size)
	return fitq_runtime_dispatch_gemv(
		command, rt, code, streams_range, s_row_range, a_q_range, a_scales_range, a_sums_range,
		out_range, n, k, bs, out_offset, unit, centre,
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
// Matrices with `rot_in <= 1` run in A16 (`cmd_fitq_gemm_a16`) with no A8 quantization.
// Ranges carry all buffer offsets. The helper places barriers between stages
// and before its output becomes visible.
cmd_fitq_linear :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	code: quant.Fitq_Code,
	streams_range, s_row_range, in_signs_range, in_signs_f32_range, out_signs_range: Buffer_Range,
	x_range, scratch_rot_range, a_q_range, a_scales_range, a_sums_range: Buffer_Range,
	out_range, scratch_out_range: Buffer_Range,
	n, k, block_size, rot_in, rot_out: int,
	unit, centre: f32,
) -> Vk_Error {
	if rot_in <= 1 {
		return cmd_fitq_packed_a16_out(
			command, rt, code, streams_range, s_row_range, out_signs_range,
			x_range, out_range, scratch_out_range, n, k, rot_out, 1, unit, centre,
		)
	}
	bs := quant.fitq_a8_effective_block_size(k, block_size)
	if bs != 128 {
		// Non-128 A8 blocks: quantize with block width `bs`, expand back to FP32, and
		// multiply with the shared A16 GEMM. GEMV A8 shaders assume 128-wide blocks.
		if err := cmd_fitq_rotate_in(command, rt, x_range, scratch_rot_range, in_signs_f32_range, k, rot_in); err != .None {
			return err
		}
		fitq_runtime_barrier_range(command, scratch_rot_range)
		if err := cmd_fitq_quantize_a8_blocks(command, rt, scratch_rot_range, a_q_range, a_scales_range, a_sums_range, k, bs); err != .None {
			return err
		}
		fitq_runtime_barrier_range(command, a_q_range)
		fitq_runtime_barrier_range(command, a_scales_range)
		if err := cmd_fitq_dequantize_a8(command, rt, a_q_range, a_scales_range, scratch_rot_range, k, bs); err != .None {
			return err
		}
		fitq_runtime_barrier_range(command, scratch_rot_range)
		dst := out_range if rot_out <= 1 else scratch_out_range
		if err := cmd_fitq_gemm_a16(command, rt, code, streams_range, s_row_range, scratch_rot_range, dst, n, k, 1, 0, unit, centre); err != .None {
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
	if rot_in == 128 {
		if err := cmd_fitq_rotate_quantize_a8(command, rt, x_range, in_signs_range, a_q_range, a_scales_range, a_sums_range, k, 1); err != .None {
			return err
		}
	} else {
		if err := cmd_fitq_rotate_in(command, rt, x_range, scratch_rot_range, in_signs_f32_range, k, rot_in); err != .None {
			return err
		}
		fitq_runtime_barrier_range(command, scratch_rot_range)
		if err := cmd_fitq_quantize_a8_blocks(command, rt, scratch_rot_range, a_q_range, a_scales_range, a_sums_range, k, 128); err != .None {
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
		dst, n, k, 128, 0, unit, centre,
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

@(private)
fitq_runtime_ensure_gemv_a16 :: proc(
	rt: ^Fitq_Runtime,
	code: quant.Fitq_Code,
) -> (
	pipeline: ^Compute_Pipeline,
	err: Vk_Error,
) {
	if !rt.gemv_a16_ok[code] {
		p, create_err := fitq_runtime_create_push_pipeline(
			rt, fitq_gemm_a16_shaders[code], FITQ_GEMM_A16_BINDINGS, u32(size_of(Fitq_Multi_Params)),
		)
		if create_err != .None {
			return nil, create_err
		}
		rt.gemv_a16[code] = p
		rt.gemv_a16_ok[code] = true
	}
	return &rt.gemv_a16[code], .None
}

// cmd_fitq_gemm_a16 records a packed-code A16 (FP32 activation) GEMM from
// dequantized weights `(q - centre) * unit * s_row` for `rows` token rows.
// It records no barrier.
cmd_fitq_gemm_a16 :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	code: quant.Fitq_Code,
	streams_range, s_row_range, x_range, out_range: Buffer_Range,
	n, k, rows, out_offset: int,
	unit, centre: f32,
) -> Vk_Error {
	if n <= 0 || n % quant.FITQ_TILE_SIDE != 0 || k <= 0 || k % quant.FITQ_TILE_SIDE != 0 || rows <= 0 || out_offset < 0 {
		return .Invalid_Buffer_Size
	}
	pipeline, err := fitq_runtime_ensure_gemv_a16(rt, code)
	if err != .None {
		return err
	}
	cmd_bind_pipeline(command, pipeline)
	ranges := [FITQ_GEMM_A16_BINDINGS]Buffer_Range{streams_range, s_row_range, x_range, out_range}
	if push_err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); push_err != .None {
		return push_err
	}
	params := Fitq_Multi_Params{
		n          = u32(n),
		k          = u32(k),
		tokens     = u32(rows),
		unit       = unit,
		centre     = centre,
		out_offset = u32(out_offset),
	}
	cmd_push_constants(command, pipeline, &params, size_of(params))
	cmd_dispatch(
		command,
		u32((n + FITQ_GEMM_A16_ROWS_PER_WORKGROUP - 1) / FITQ_GEMM_A16_ROWS_PER_WORKGROUP),
		u32(rows),
		1,
	)
	return .None
}

// cmd_fitq_packed_a16_out records an A16 packed projection for `rows` rows plus
// optional generic output unrotation when `rot_out > 1`. It places barriers
// between stages and before the output becomes visible.
cmd_fitq_packed_a16_out :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	code: quant.Fitq_Code,
	streams_range, s_row_range, out_signs_range: Buffer_Range,
	x_range, out_range, scratch_out_range: Buffer_Range,
	n, k, rot_out, rows: int,
	unit, centre: f32,
) -> Vk_Error {
	dst := out_range
	if rot_out > 1 {
		dst = scratch_out_range
	}
	if err := cmd_fitq_gemm_a16(command, rt, code, streams_range, s_row_range, x_range, dst, n, k, rows, 0, unit, centre); err != .None {
		return err
	}
	if rot_out > 1 {
		fitq_runtime_barrier_range(command, scratch_out_range)
		if err := cmd_fitq_rotate_out(command, rt, scratch_out_range, out_range, out_signs_range, n, rot_out, rows); err != .None {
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

FITQ_UNROTATE_GROUPED_SHADER   :: "fitq_dense_unrotate_grouped.spv"
FITQ_UNROTATE_GROUPED_BINDINGS :: 4

// Fitq_Unrotate_Group mirrors `Group` in `fitq_dense_unrotate.bento`.
Fitq_Unrotate_Group :: struct #packed {
	in_row:   u32,
	out_row:  u32,
	sign_row: u32,
	end_row:  u32,
}

#assert(size_of(Fitq_Unrotate_Group) == 16)

// Fitq_Unrotate_Grouped_Params mirrors `GroupedParams` in `fitq_dense_unrotate.bento`.
Fitq_Unrotate_Grouped_Params :: struct #packed {
	width:      u32,
	total_rows: u32,
	num_groups: u32,
	scale:      f32,
}

#assert(size_of(Fitq_Unrotate_Grouped_Params) == 16)

create_fitq_unrotate_grouped_pipeline :: proc(ctx: ^Compute_Context) -> (pipeline: Compute_Pipeline, err: Vk_Error) {
	shader := load_shader(FITQ_UNROTATE_GROUPED_SHADER, ctx = ctx) or_return
	defer destroy_shader(&shader)
	return create_loaded_compute_pipeline(ctx, shader, FITQ_UNROTATE_GROUPED_BINDINGS, size_of(Fitq_Unrotate_Grouped_Params), true)
}

// cmd_fitq_unrotate_grouped records one grouped block-128 Hadamard unrotation
// dispatch across buckets that share `input`, `signs`, and `out`. `groups` holds
// `num_groups` entries sorted by strictly increasing `end_row` with the last
// `end_row == total_rows`. It records no barrier.
cmd_fitq_unrotate_grouped :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	input, signs, out, groups: Buffer_Range,
	width, total_rows, num_groups: int,
	scale: f32 = 1.0,
) -> Vk_Error {
	if width <= 0 || width % 128 != 0 || total_rows <= 0 || num_groups <= 0 {
		return .Invalid_Buffer_Size
	}
	ranges := [FITQ_UNROTATE_GROUPED_BINDINGS]Buffer_Range{input, signs, out, groups}
	for range in ranges {
		if _, ok := fitq_range_bytes(range); !ok {
			return .Invalid_Buffer_Size
		}
	}
	groups_size, _ := fitq_range_bytes(groups)
	if groups_size < u64(num_groups) * size_of(Fitq_Unrotate_Group) {
		return .Buffer_Too_Small
	}
	cmd_bind_pipeline(command, pipeline)
	if err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); err != .None {
		return err
	}
	params := Fitq_Unrotate_Grouped_Params{
		width      = u32(width),
		total_rows = u32(total_rows),
		num_groups = u32(num_groups),
		scale      = scale,
	}
	cmd_push_constants(command, pipeline, &params, size_of(params))
	blocks := u32(width / 128)
	cmd_dispatch(command, (blocks + 1) / 2, u32(total_rows), 1)
	return .None
}
