package vk

import "../quant"
import "vendor:vulkan"

FITQ_GEMV_BINDING_COUNT :: 6

FITQ_FQ2P5_WORKGROUP_INVOCATIONS :: 64
FITQ_FQ2P5_ROWS_PER_WORKGROUP :: 16

FITQ_FQ3_WORKGROUP_INVOCATIONS :: 256
FITQ_FQ3_ROWS_PER_WORKGROUP :: 64

// Fitq_Gemv_Params matches `Params` in `fitq_gemv_fq2p5.bento` and
// `fitq_gemv_fq3.bento`.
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

// create_fitq_gemv_pipeline loads a FITQ GEMV shader (`fitq_gemv_fq2p5.spv` or
// `fitq_gemv_fq3.spv`) and builds its compute pipeline and descriptor set.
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
