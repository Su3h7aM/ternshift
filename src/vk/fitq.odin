package vk

import "../quant"
import "vendor:vulkan"

FITQ_GEMV_BINDING_COUNT :: 6

FITQ_FQ1P75_WORKGROUP_INVOCATIONS :: 256
FITQ_FQ1P75_ROWS_PER_WORKGROUP :: 64

FITQ_FQ2_WORKGROUP_INVOCATIONS :: 256
FITQ_FQ2_ROWS_PER_WORKGROUP :: 64

FITQ_FQ2P5_WORKGROUP_INVOCATIONS :: 64
FITQ_FQ2P5_ROWS_PER_WORKGROUP :: 16

FITQ_FQ3_WORKGROUP_INVOCATIONS :: 256
FITQ_FQ3_ROWS_PER_WORKGROUP :: 64

FITQ_FQ3P5_WORKGROUP_INVOCATIONS :: 256
FITQ_FQ3P5_ROWS_PER_WORKGROUP :: 64

FITQ_FQ4_WORKGROUP_INVOCATIONS :: 256
FITQ_FQ4_ROWS_PER_WORKGROUP :: 64

FITQ_FQ4P5_WORKGROUP_INVOCATIONS :: 256
FITQ_FQ4P5_ROWS_PER_WORKGROUP :: 64

FITQ_FQ5_WORKGROUP_INVOCATIONS :: 512
FITQ_FQ5_ROWS_PER_WORKGROUP :: 64

FITQ_FQ5P5_WORKGROUP_INVOCATIONS :: 512
FITQ_FQ5P5_ROWS_PER_WORKGROUP :: 64

FITQ_FQ6_WORKGROUP_INVOCATIONS :: 1024
FITQ_FQ6_ROWS_PER_WORKGROUP :: 64

FITQ_BATCH_D_ROWS_PER_WORKGROUP :: 64

// Fitq_Gemv_Params matches `Params` in every `fitq_gemv_*.bento` kernel.
// `reserved` stays 0; fq1p75 uses it as a runtime zero for its funnel shifts.
Fitq_Gemv_Params :: struct {
	n:             u32,
	k:             u32,
	a8_block_size: u32,
	unit:          f32,
	centre:        f32,
	out_offset:    u32,
	reserved:      u32,
}

#assert(size_of(Fitq_Gemv_Params) == 28)

// fitq_gemv_plan_fq1p75 returns the workgroup count for the fq1p75 GEMV kernel.
// One 256-lane workgroup covers four 16-row n-tiles (64 rows).
fitq_gemv_plan_fq1p75 :: proc(
	n, k, block_size: int,
) -> (
	groups: u32,
) {
	ensure(n > 0 && k > 0 && block_size > 0 && k % block_size == 0, "invalid fq1p75 GEMV shape")
	ensure(n % quant.FITQ_TILE_SIDE == 0, "fq1p75 n must be a multiple of 16")
	return u32((n + FITQ_FQ1P75_ROWS_PER_WORKGROUP - 1) / FITQ_FQ1P75_ROWS_PER_WORKGROUP)
}

// fitq_gemv_fq1p75_params builds the push constants and workgroup count for an
// fq1p75 GEMV dispatch.
fitq_gemv_fq1p75_params :: proc(
	n, k, block_size, out_offset: int,
	unit, centre: f32,
) -> (
	params: Fitq_Gemv_Params,
	groups: u32,
) {
	g := fitq_gemv_plan_fq1p75(n, k, block_size)
	params = Fitq_Gemv_Params {
		n             = u32(n),
		k             = u32(k),
		a8_block_size = u32(block_size),
		unit          = unit,
		centre        = centre,
		out_offset    = u32(out_offset),
	}
	return params, g
}

// fitq_gemv_plan_fq2 returns the workgroup count for the fq2 GEMV kernel. One
// 256-lane workgroup covers four 16-row n-tiles (64 rows).
fitq_gemv_plan_fq2 :: proc(
	n, k, block_size: int,
) -> (
	groups: u32,
) {
	ensure(n > 0 && k > 0 && block_size > 0 && k % block_size == 0, "invalid fq2 GEMV shape")
	ensure(n % quant.FITQ_TILE_SIDE == 0, "fq2 n must be a multiple of 16")
	return u32((n + FITQ_FQ2_ROWS_PER_WORKGROUP - 1) / FITQ_FQ2_ROWS_PER_WORKGROUP)
}

// fitq_gemv_fq2_params builds the push constants and workgroup count for an
// fq2 GEMV dispatch.
fitq_gemv_fq2_params :: proc(
	n, k, block_size, out_offset: int,
	unit, centre: f32,
) -> (
	params: Fitq_Gemv_Params,
	groups: u32,
) {
	g := fitq_gemv_plan_fq2(n, k, block_size)
	params = Fitq_Gemv_Params {
		n             = u32(n),
		k             = u32(k),
		a8_block_size = u32(block_size),
		unit          = unit,
		centre        = centre,
		out_offset    = u32(out_offset),
	}
	return params, g
}

// fitq_gemv_plan_fq2p5 returns the workgroup count for the fq2p5 GEMV kernel.
// One 64-lane workgroup covers one 16-row n-tile, so the grid is ceil(n / 16).
fitq_gemv_plan_fq2p5 :: proc(
	n, k, block_size: int,
) -> (
	groups: u32,
) {
	ensure(n > 0 && k > 0 && block_size > 0 && k % block_size == 0, "invalid fq2p5 GEMV shape")
	ensure(n % quant.FITQ_TILE_SIDE == 0, "fq2p5 n must be a multiple of 16")
	return u32((n + FITQ_FQ2P5_ROWS_PER_WORKGROUP - 1) / FITQ_FQ2P5_ROWS_PER_WORKGROUP)
}

// fitq_gemv_fq2p5_params builds the push constants and workgroup count for an
// fq2p5 GEMV dispatch.
fitq_gemv_fq2p5_params :: proc(
	n, k, block_size, out_offset: int,
	unit, centre: f32,
) -> (
	params: Fitq_Gemv_Params,
	groups: u32,
) {
	g := fitq_gemv_plan_fq2p5(n, k, block_size)
	params = Fitq_Gemv_Params {
		n             = u32(n),
		k             = u32(k),
		a8_block_size = u32(block_size),
		unit          = unit,
		centre        = centre,
		out_offset    = u32(out_offset),
	}
	return params, g
}

// fitq_gemv_plan_fq3 returns the workgroup count for the fq3 GEMV kernel. One
// 256-lane workgroup covers four 16-row n-tiles (64 rows), so the grid is
// ceil(n / 64).
fitq_gemv_plan_fq3 :: proc(
	n, k, block_size: int,
) -> (
	groups: u32,
) {
	ensure(n > 0 && k > 0 && block_size > 0 && k % block_size == 0, "invalid fq3 GEMV shape")
	ensure(n % quant.FITQ_TILE_SIDE == 0, "fq3 n must be a multiple of 16")
	return u32((n + FITQ_FQ3_ROWS_PER_WORKGROUP - 1) / FITQ_FQ3_ROWS_PER_WORKGROUP)
}

// fitq_gemv_fq3_params builds the push constants and workgroup count for an
// fq3 GEMV dispatch.
fitq_gemv_fq3_params :: proc(
	n, k, block_size, out_offset: int,
	unit, centre: f32,
) -> (
	params: Fitq_Gemv_Params,
	groups: u32,
) {
	g := fitq_gemv_plan_fq3(n, k, block_size)
	params = Fitq_Gemv_Params {
		n             = u32(n),
		k             = u32(k),
		a8_block_size = u32(block_size),
		unit          = unit,
		centre        = centre,
		out_offset    = u32(out_offset),
	}
	return params, g
}

// fitq_gemv_plan_fq3p5 returns the workgroup count for the fq3p5 GEMV kernel.
fitq_gemv_plan_fq3p5 :: proc(n, k, block_size: int) -> (groups: u32) {
	ensure(n > 0 && k > 0 && block_size > 0 && k % block_size == 0, "invalid fq3p5 GEMV shape")
	ensure(n % quant.FITQ_TILE_SIDE == 0, "fq3p5 n must be a multiple of 16")
	return u32((n + FITQ_FQ3P5_ROWS_PER_WORKGROUP - 1) / FITQ_FQ3P5_ROWS_PER_WORKGROUP)
}

fitq_gemv_fq3p5_params :: proc(
	n, k, block_size, out_offset: int,
	unit, centre: f32,
) -> (
	params: Fitq_Gemv_Params,
	groups: u32,
) {
	g := fitq_gemv_plan_fq3p5(n, k, block_size)
	params = Fitq_Gemv_Params {
		n             = u32(n),
		k             = u32(k),
		a8_block_size = u32(block_size),
		unit          = unit,
		centre        = centre,
		out_offset    = u32(out_offset),
	}
	return params, g
}

// fitq_gemv_plan_fq4 returns the workgroup count for the fq4 GEMV kernel.
fitq_gemv_plan_fq4 :: proc(n, k, block_size: int) -> (groups: u32) {
	ensure(n > 0 && k > 0 && block_size > 0 && k % block_size == 0, "invalid fq4 GEMV shape")
	ensure(n % quant.FITQ_TILE_SIDE == 0, "fq4 n must be a multiple of 16")
	return u32((n + FITQ_FQ4_ROWS_PER_WORKGROUP - 1) / FITQ_FQ4_ROWS_PER_WORKGROUP)
}

fitq_gemv_fq4_params :: proc(
	n, k, block_size, out_offset: int,
	unit, centre: f32,
) -> (
	params: Fitq_Gemv_Params,
	groups: u32,
) {
	g := fitq_gemv_plan_fq4(n, k, block_size)
	params = Fitq_Gemv_Params {
		n             = u32(n),
		k             = u32(k),
		a8_block_size = u32(block_size),
		unit          = unit,
		centre        = centre,
		out_offset    = u32(out_offset),
	}
	return params, g
}

// fitq_gemv_plan_fq4p5 returns the workgroup count for the fq4p5 GEMV kernel.
fitq_gemv_plan_fq4p5 :: proc(n, k, block_size: int) -> (groups: u32) {
	ensure(n > 0 && k > 0 && block_size > 0 && k % block_size == 0, "invalid fq4p5 GEMV shape")
	ensure(n % quant.FITQ_TILE_SIDE == 0, "fq4p5 n must be a multiple of 16")
	return u32((n + FITQ_FQ4P5_ROWS_PER_WORKGROUP - 1) / FITQ_FQ4P5_ROWS_PER_WORKGROUP)
}

fitq_gemv_fq4p5_params :: proc(
	n, k, block_size, out_offset: int,
	unit, centre: f32,
) -> (
	params: Fitq_Gemv_Params,
	groups: u32,
) {
	g := fitq_gemv_plan_fq4p5(n, k, block_size)
	params = Fitq_Gemv_Params {
		n             = u32(n),
		k             = u32(k),
		a8_block_size = u32(block_size),
		unit          = unit,
		centre        = centre,
		out_offset    = u32(out_offset),
	}
	return params, g
}

// fitq_gemv_plan_batch_d returns the workgroup count for the Batch D GEMV
// kernels (`fq1p5`, `fq1p25`, `fq1`, `fq0p75`, `fq0p5`). One 256-lane
// workgroup covers four 16-row n-tiles (64 rows).
fitq_gemv_plan_batch_d :: proc(n, k, block_size: int) -> (groups: u32) {
	ensure(n > 0 && k > 0 && block_size > 0 && k % block_size == 0, "invalid FITQ GEMV shape")
	ensure(n % quant.FITQ_TILE_SIDE == 0, "FITQ n must be a multiple of 16")
	return u32((n + FITQ_BATCH_D_ROWS_PER_WORKGROUP - 1) / FITQ_BATCH_D_ROWS_PER_WORKGROUP)
}

fitq_gemv_batch_d_params :: proc(
	n, k, block_size, out_offset: int,
	unit, centre: f32,
) -> (
	params: Fitq_Gemv_Params,
	groups: u32,
) {
	g := fitq_gemv_plan_batch_d(n, k, block_size)
	params = Fitq_Gemv_Params {
		n             = u32(n),
		k             = u32(k),
		a8_block_size = u32(block_size),
		unit          = unit,
		centre        = centre,
		out_offset    = u32(out_offset),
	}
	return params, g
}

// fitq_gemv_shader_name returns the SPIR-V shader filename for a FITQ 2.0 code.
fitq_gemv_shader_name :: proc(code: quant.Fitq_Code) -> string {
	switch code {
	case .FQ0P5:  return "fitq_gemv_fq0p5.spv"
	case .FQ0P75: return "fitq_gemv_fq0p75.spv"
	case .FQ1:    return "fitq_gemv_fq1.spv"
	case .FQ1P25: return "fitq_gemv_fq1p25.spv"
	case .FQ1P5:  return "fitq_gemv_fq1p5.spv"
	case .FQ1P75: return "fitq_gemv_fq1p75.spv"
	case .FQ2:    return "fitq_gemv_fq2.spv"
	case .FQ2P5:  return "fitq_gemv_fq2p5.spv"
	case .FQ3:    return "fitq_gemv_fq3.spv"
	case .FQ3P5:  return "fitq_gemv_fq3p5.spv"
	case .FQ4:    return "fitq_gemv_fq4.spv"
	case .FQ4P5:  return "fitq_gemv_fq4p5.spv"
	case .FQ5:    return "fitq_gemv_fq5.spv"
	case .FQ5P5:  return "fitq_gemv_fq5p5.spv"
	case .FQ6:    return "fitq_gemv_fq6.spv"
	}
	return "fitq_gemv_fq3.spv"
}

// fitq_gemv_rows_per_workgroup returns how many output rows one workgroup
// covers for a FITQ 2.0 GEMV kernel.
fitq_gemv_rows_per_workgroup :: proc(code: quant.Fitq_Code) -> u32 {
	if code == .FQ2P5 {
		return FITQ_FQ2P5_ROWS_PER_WORKGROUP
	}
	return 64
}

// fitq_gemv_params builds the push constants and workgroup count for any
// FITQ 2.0 GEMV kernel.
fitq_gemv_params :: proc(
	code: quant.Fitq_Code,
	n, k, block_size, out_offset: int,
	unit, centre: f32,
) -> (
	params: Fitq_Gemv_Params,
	groups: u32,
) {
	ensure(n > 0 && k > 0 && block_size > 0 && k % block_size == 0, "invalid FITQ GEMV shape")
	ensure(n % quant.FITQ_TILE_SIDE == 0, "FITQ n must be a multiple of 16")
	rpw := int(fitq_gemv_rows_per_workgroup(code))
	groups = u32((n + rpw - 1) / rpw)
	params = Fitq_Gemv_Params {
		n             = u32(n),
		k             = u32(k),
		a8_block_size = u32(block_size),
		unit          = unit,
		centre        = centre,
		out_offset    = u32(out_offset),
	}
	return params, groups
}

// cmd_fitq_gemv pushes parameters and dispatches any FITQ 2.0 GEMV kernel.
cmd_fitq_gemv :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	code: quant.Fitq_Code,
	params: Fitq_Gemv_Params,
	groups: u32 = 0,
) {
	p := params
	cmd_push_constants(command, pipeline, &p, size_of(p))
	rpw := fitq_gemv_rows_per_workgroup(code)
	g := groups if groups > 0 else (params.n + rpw - 1) / rpw
	cmd_dispatch(command, g)
}

// create_fitq_gemv_pipeline loads a FITQ GEMV shader (`fitq_gemv_*.spv`) and
// builds its compute pipeline and descriptor set.
create_fitq_gemv_pipeline :: proc(
	ctx: ^Compute_Context,
	shader_name: string = "fitq_gemv_fq3.spv",
) -> (
	pipeline: Compute_Pipeline,
	set: vulkan.DescriptorSet,
	err: Vk_Error,
) {
	shader := load_shader(shader_name, ctx = ctx) or_return
	defer destroy_shader(&shader)

	pipeline = create_compute_pipeline(ctx, shader, FITQ_GEMV_BINDING_COUNT, size_of(Fitq_Gemv_Params)) or_return
	set, err = allocate_descriptor_set(ctx, &pipeline)
	if err != .None {
		destroy_compute_pipeline(ctx, &pipeline)
		return {}, {}, err
	}
	return pipeline, set, .None
}

// cmd_fitq_gemv_fq1p75 pushes parameters and dispatches one 256-lane workgroup
// per four 16-row n-tiles.
cmd_fitq_gemv_fq1p75 :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	params: Fitq_Gemv_Params,
	groups: u32 = 0,
) {
	p := params
	cmd_push_constants(command, pipeline, &p, size_of(p))
	g := groups if groups > 0 else (params.n + FITQ_FQ1P75_ROWS_PER_WORKGROUP - 1) / FITQ_FQ1P75_ROWS_PER_WORKGROUP
	cmd_dispatch(command, g)
}

// cmd_fitq_gemv_fq2 pushes parameters and dispatches one 256-lane workgroup per
// four 16-row n-tiles.
cmd_fitq_gemv_fq2 :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	params: Fitq_Gemv_Params,
	groups: u32 = 0,
) {
	p := params
	cmd_push_constants(command, pipeline, &p, size_of(p))
	g := groups if groups > 0 else (params.n + FITQ_FQ2_ROWS_PER_WORKGROUP - 1) / FITQ_FQ2_ROWS_PER_WORKGROUP
	cmd_dispatch(command, g)
}

// cmd_fitq_gemv_fq2p5 pushes parameters and dispatches one 64-lane workgroup
// per 16-row n-tile.
cmd_fitq_gemv_fq2p5 :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	params: Fitq_Gemv_Params,
	groups: u32 = 0,
) {
	p := params
	cmd_push_constants(command, pipeline, &p, size_of(p))
	g := groups if groups > 0 else (params.n + FITQ_FQ2P5_ROWS_PER_WORKGROUP - 1) / FITQ_FQ2P5_ROWS_PER_WORKGROUP
	cmd_dispatch(command, g)
}

// cmd_fitq_gemv_fq3 pushes parameters and dispatches one 256-lane workgroup
// per four 16-row n-tiles.
cmd_fitq_gemv_fq3 :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	params: Fitq_Gemv_Params,
	groups: u32 = 0,
) {
	p := params
	cmd_push_constants(command, pipeline, &p, size_of(p))
	g := groups if groups > 0 else (params.n + FITQ_FQ3_ROWS_PER_WORKGROUP - 1) / FITQ_FQ3_ROWS_PER_WORKGROUP
	cmd_dispatch(command, g)
}

// cmd_fitq_gemv_fq3p5 pushes parameters and dispatches one 256-lane workgroup
// per four 16-row n-tiles.
cmd_fitq_gemv_fq3p5 :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	params: Fitq_Gemv_Params,
	groups: u32 = 0,
) {
	cmd_fitq_gemv(command, pipeline, .FQ3P5, params, groups)
}

cmd_fitq_gemv_fq4 :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	params: Fitq_Gemv_Params,
	groups: u32 = 0,
) {
	cmd_fitq_gemv(command, pipeline, .FQ4, params, groups)
}

cmd_fitq_gemv_fq4p5 :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	params: Fitq_Gemv_Params,
	groups: u32 = 0,
) {
	cmd_fitq_gemv(command, pipeline, .FQ4P5, params, groups)
}

// fitq_gemv_plan_fq5 returns the workgroup count for the fq5 GEMV kernel.
fitq_gemv_plan_fq5 :: proc(n, k, block_size: int) -> (groups: u32) {
	ensure(n > 0 && k > 0 && block_size > 0 && k % block_size == 0, "invalid fq5 GEMV shape")
	ensure(n % quant.FITQ_TILE_SIDE == 0, "fq5 n must be a multiple of 16")
	return u32((n + FITQ_FQ5_ROWS_PER_WORKGROUP - 1) / FITQ_FQ5_ROWS_PER_WORKGROUP)
}

fitq_gemv_fq5_params :: proc(
	n, k, block_size, out_offset: int,
	unit, centre: f32,
) -> (
	params: Fitq_Gemv_Params,
	groups: u32,
) {
	return fitq_gemv_params(.FQ5, n, k, block_size, out_offset, unit, centre)
}

cmd_fitq_gemv_fq5 :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	params: Fitq_Gemv_Params,
	groups: u32 = 0,
) {
	cmd_fitq_gemv(command, pipeline, .FQ5, params, groups)
}

fitq_gemv_plan_fq5p5 :: proc(n, k, block_size: int) -> (groups: u32) {
	ensure(n > 0 && k > 0 && block_size > 0 && k % block_size == 0, "invalid fq5p5 GEMV shape")
	ensure(n % quant.FITQ_TILE_SIDE == 0, "fq5p5 n must be a multiple of 16")
	return u32((n + FITQ_FQ5P5_ROWS_PER_WORKGROUP - 1) / FITQ_FQ5P5_ROWS_PER_WORKGROUP)
}

fitq_gemv_fq5p5_params :: proc(
	n, k, block_size, out_offset: int,
	unit, centre: f32,
) -> (
	params: Fitq_Gemv_Params,
	groups: u32,
) {
	return fitq_gemv_params(.FQ5P5, n, k, block_size, out_offset, unit, centre)
}

cmd_fitq_gemv_fq5p5 :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	params: Fitq_Gemv_Params,
	groups: u32 = 0,
) {
	cmd_fitq_gemv(command, pipeline, .FQ5P5, params, groups)
}

fitq_gemv_plan_fq6 :: proc(n, k, block_size: int) -> (groups: u32) {
	ensure(n > 0 && k > 0 && block_size > 0 && k % block_size == 0, "invalid fq6 GEMV shape")
	ensure(n % quant.FITQ_TILE_SIDE == 0, "fq6 n must be a multiple of 16")
	return u32((n + FITQ_FQ6_ROWS_PER_WORKGROUP - 1) / FITQ_FQ6_ROWS_PER_WORKGROUP)
}

fitq_gemv_fq6_params :: proc(
	n, k, block_size, out_offset: int,
	unit, centre: f32,
) -> (
	params: Fitq_Gemv_Params,
	groups: u32,
) {
	return fitq_gemv_params(.FQ6, n, k, block_size, out_offset, unit, centre)
}

cmd_fitq_gemv_fq6 :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	params: Fitq_Gemv_Params,
	groups: u32 = 0,
) {
	cmd_fitq_gemv(command, pipeline, .FQ6, params, groups)
}

cmd_fitq_gemv_batch_d :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	params: Fitq_Gemv_Params,
	groups: u32 = 0,
) {
	cmd_fitq_gemv(command, pipeline, .FQ1P5, params, groups)
}
// fitq_unpack_signs_host expands an LSB-first packed FITQ sign bitvector into
// f32 +1/-1 values for the shared Hadamard rotation shader.
fitq_unpack_signs_host :: proc "contextless" (bits: []u32, dst: []f32) {
	for i in 0 ..< len(dst) {
		dst[i] = quant.fitq_sign_bit_to_f32(bits, i)
	}
}

// fitq_rotate_apply applies the existing normalized Hadamard shader to `src`,
// writing `dst`. `push_descriptors` pipelines create no descriptor set; use
// `create_fitq_rotate_pipeline` with them.
fitq_rotate_apply :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	src, dst, signs: ^Buffer,
	rows, width, block_size: int,
	signs_after: bool,
) -> Vk_Error {
	ensure(pipeline.push_descriptors, "fitq_rotate_apply needs a push-descriptor pipeline")
	cmd_bind_pipeline(command, pipeline)
	byte_len := u64(rows * width) * size_of(f32)
	ranges := [3]Buffer_Range{
		{buffer = src, offset = 0, size = byte_len},
		{buffer = dst, offset = 0, size = byte_len},
		{buffer = signs, offset = 0, size = u64(width) * size_of(f32)},
	}
	if err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); err != .None {
		return err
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

// create_fitq_rotate_pipeline builds the push-descriptor Hadamard pipeline used
// for FITQ 2.0 input rotation and output unrotation.
create_fitq_rotate_pipeline :: proc(ctx: ^Compute_Context) -> (Compute_Pipeline, Vk_Error) {
	return create_hadamard_block_pipeline(ctx, push_descriptors = true)
}
