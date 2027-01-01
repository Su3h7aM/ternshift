package vk

import "../quant"

FITQ_MULTI_BINDING_COUNT :: 6
FITQ_MULTI_ROWS_PER_WORKGROUP :: 64
FITQ_MULTI_TOKENS_PER_WORKGROUP :: 64
FITQ_MULTI_SMALL_MAX_TOKENS :: 4
FITQ_MULTI_SMALL8_MAX_TOKENS :: 8
FITQ_MULTI_SMALL16_MAX_TOKENS :: 16
FITQ_MULTI_SMALL_ROW_ROWS :: 16

// Bounds at which the 16-row small kernels beat the 64-row kernels on the
// RX 580. The 16-row grid has four times more workgroups, which helps small
// row counts, while its repeated activation staging loses on large ones.
FITQ_MULTI_ROW4_MAX_N :: 8192
FITQ_MULTI_ROW8_MAX_N :: 2048
FITQ_MULTI_ROW16_MAX_N :: 1024
FITQ_MULTI_ROW16_SINGLE_MAX_N :: 4096

// Fitq_Multi_Params matches `Params` in `shaders/kernels/fitq_gemm.bento`.
// `out_offset` is in output f32 elements; `weight_offset` is in u32 stream
// words. `reserved` stays 0 and is a runtime zero for fq1p75.
Fitq_Multi_Params :: struct {
	n:             u32,
	k:             u32,
	a8_block_size: u32,
	tokens:        u32,
	unit:          f32,
	centre:        f32,
	out_offset:    u32,
	weight_offset: u32,
	reserved:      u32,
}

#assert(size_of(Fitq_Multi_Params) == 36)

Fitq_Multi_Plan :: struct {
	x: u32,
	y: u32,
}

@(rodata)
fitq_multi_gemm_shaders := [quant.Fitq_Code]string{
	.FQ0P5  = "fitq_gemm_fq0p5.spv",
	.FQ0P75 = "fitq_gemm_fq0p75.spv",
	.FQ1    = "fitq_gemm_fq1.spv",
	.FQ1P25 = "fitq_gemm_fq1p25.spv",
	.FQ1P5  = "fitq_gemm_fq1p5.spv",
	.FQ1P75 = "fitq_gemm_fq1p75.spv",
	.FQ2    = "fitq_gemm_fq2.spv",
	.FQ2P5  = "fitq_gemm_fq2p5.spv",
	.FQ3    = "fitq_gemm_fq3.spv",
	.FQ3P5  = "fitq_gemm_fq3p5.spv",
	.FQ4    = "fitq_gemm_fq4.spv",
	.FQ4P5  = "fitq_gemm_fq4p5.spv",
	.FQ5    = "fitq_gemm_fq5.spv",
	.FQ5P5  = "fitq_gemm_fq5p5.spv",
	.FQ6    = "fitq_gemm_fq6.spv",
}

@(rodata)
fitq_multi_small_shaders := [quant.Fitq_Code]string{
	.FQ0P5  = "fitq_gemv_m_fq0p5.spv",
	.FQ0P75 = "fitq_gemv_m_fq0p75.spv",
	.FQ1    = "fitq_gemv_m_fq1.spv",
	.FQ1P25 = "fitq_gemv_m_fq1p25.spv",
	.FQ1P5  = "fitq_gemv_m_fq1p5.spv",
	.FQ1P75 = "fitq_gemv_m_fq1p75.spv",
	.FQ2    = "fitq_gemv_m_fq2.spv",
	.FQ2P5  = "fitq_gemv_m_fq2p5.spv",
	.FQ3    = "fitq_gemv_m_fq3.spv",
	.FQ3P5  = "fitq_gemv_m_fq3p5.spv",
	.FQ4    = "fitq_gemv_m_fq4.spv",
	.FQ4P5  = "fitq_gemv_m_fq4p5.spv",
	.FQ5    = "fitq_gemv_m_fq5.spv",
	.FQ5P5  = "fitq_gemv_m_fq5p5.spv",
	.FQ6    = "fitq_gemv_m_fq6.spv",
}

@(rodata)
fitq_multi_small8_shaders := [quant.Fitq_Code]string{
	.FQ0P5  = "fitq_gemm_m8_fq0p5.spv",
	.FQ0P75 = "fitq_gemm_m8_fq0p75.spv",
	.FQ1    = "fitq_gemm_m8_fq1.spv",
	.FQ1P25 = "fitq_gemm_m8_fq1p25.spv",
	.FQ1P5  = "fitq_gemm_m8_fq1p5.spv",
	.FQ1P75 = "fitq_gemm_m8_fq1p75.spv",
	.FQ2    = "fitq_gemm_m8_fq2.spv",
	.FQ2P5  = "fitq_gemm_m8_fq2p5.spv",
	.FQ3    = "fitq_gemm_m8_fq3.spv",
	.FQ3P5  = "fitq_gemm_m8_fq3p5.spv",
	.FQ4    = "fitq_gemm_m8_fq4.spv",
	.FQ4P5  = "fitq_gemm_m8_fq4p5.spv",
	.FQ5    = "fitq_gemm_m8_fq5.spv",
	.FQ5P5  = "fitq_gemm_m8_fq5p5.spv",
	.FQ6    = "fitq_gemm_m8_fq6.spv",
}

@(rodata)
fitq_multi_small16_shaders := [quant.Fitq_Code]string{
	.FQ0P5  = "fitq_gemm_m16_fq0p5.spv",
	.FQ0P75 = "fitq_gemm_m16_fq0p75.spv",
	.FQ1    = "fitq_gemm_m16_fq1.spv",
	.FQ1P25 = "fitq_gemm_m16_fq1p25.spv",
	.FQ1P5  = "fitq_gemm_m16_fq1p5.spv",
	.FQ1P75 = "fitq_gemm_m16_fq1p75.spv",
	.FQ2    = "fitq_gemm_m16_fq2.spv",
	.FQ2P5  = "fitq_gemm_m16_fq2p5.spv",
	.FQ3    = "fitq_gemm_m16_fq3.spv",
	.FQ3P5  = "fitq_gemm_m16_fq3p5.spv",
	.FQ4    = "fitq_gemm_m16_fq4.spv",
	.FQ4P5  = "fitq_gemm_m16_fq4p5.spv",
	.FQ5    = "fitq_gemm_m16_fq5.spv",
	.FQ5P5  = "fitq_gemm_m16_fq5p5.spv",
	.FQ6    = "fitq_gemm_m16_fq6.spv",
}

@(rodata)
fitq_multi_small_row_shaders := [quant.Fitq_Code]string{
	.FQ0P5  = "fitq_gemm_r4_fq0p5.spv",
	.FQ0P75 = "fitq_gemm_r4_fq0p75.spv",
	.FQ1    = "fitq_gemm_r4_fq1.spv",
	.FQ1P25 = "fitq_gemm_r4_fq1p25.spv",
	.FQ1P5  = "fitq_gemm_r4_fq1p5.spv",
	.FQ1P75 = "fitq_gemm_r4_fq1p75.spv",
	.FQ2    = "fitq_gemm_r4_fq2.spv",
	.FQ2P5  = "fitq_gemm_r4_fq2p5.spv",
	.FQ3    = "fitq_gemm_r4_fq3.spv",
	.FQ3P5  = "fitq_gemm_r4_fq3p5.spv",
	.FQ4    = "fitq_gemm_r4_fq4.spv",
	.FQ4P5  = "fitq_gemm_r4_fq4p5.spv",
	.FQ5    = "fitq_gemm_r4_fq5.spv",
	.FQ5P5  = "fitq_gemm_r4_fq5p5.spv",
	.FQ6    = "fitq_gemm_r4_fq6.spv",
}

@(rodata)
fitq_multi_small8_row_shaders := [quant.Fitq_Code]string{
	.FQ0P5  = "fitq_gemm_r8_fq0p5.spv",
	.FQ0P75 = "fitq_gemm_r8_fq0p75.spv",
	.FQ1    = "fitq_gemm_r8_fq1.spv",
	.FQ1P25 = "fitq_gemm_r8_fq1p25.spv",
	.FQ1P5  = "fitq_gemm_r8_fq1p5.spv",
	.FQ1P75 = "fitq_gemm_r8_fq1p75.spv",
	.FQ2    = "fitq_gemm_r8_fq2.spv",
	.FQ2P5  = "fitq_gemm_r8_fq2p5.spv",
	.FQ3    = "fitq_gemm_r8_fq3.spv",
	.FQ3P5  = "fitq_gemm_r8_fq3p5.spv",
	.FQ4    = "fitq_gemm_r8_fq4.spv",
	.FQ4P5  = "fitq_gemm_r8_fq4p5.spv",
	.FQ5    = "fitq_gemm_r8_fq5.spv",
	.FQ5P5  = "fitq_gemm_r8_fq5p5.spv",
	.FQ6    = "fitq_gemm_r8_fq6.spv",
}

@(rodata)
fitq_multi_small16_row_shaders := [quant.Fitq_Code]string{
	.FQ0P5  = "fitq_gemm_r16_fq0p5.spv",
	.FQ0P75 = "fitq_gemm_r16_fq0p75.spv",
	.FQ1    = "fitq_gemm_r16_fq1.spv",
	.FQ1P25 = "fitq_gemm_r16_fq1p25.spv",
	.FQ1P5  = "fitq_gemm_r16_fq1p5.spv",
	.FQ1P75 = "fitq_gemm_r16_fq1p75.spv",
	.FQ2    = "fitq_gemm_r16_fq2.spv",
	.FQ2P5  = "fitq_gemm_r16_fq2p5.spv",
	.FQ3    = "fitq_gemm_r16_fq3.spv",
	.FQ3P5  = "fitq_gemm_r16_fq3p5.spv",
	.FQ4    = "fitq_gemm_r16_fq4.spv",
	.FQ4P5  = "fitq_gemm_r16_fq4p5.spv",
	.FQ5    = "fitq_gemm_r16_fq5.spv",
	.FQ5P5  = "fitq_gemm_r16_fq5p5.spv",
	.FQ6    = "fitq_gemm_r16_fq6.spv",
}

fitq_multi_gemm_shader_name :: proc(code: quant.Fitq_Code) -> string {
	return fitq_multi_gemm_shaders[code]
}

fitq_multi_small_shader_name :: proc(code: quant.Fitq_Code) -> string {
	return fitq_multi_small_shaders[code]
}

fitq_multi_small16_shader_name :: proc(code: quant.Fitq_Code) -> string {
	return fitq_multi_small16_shaders[code]
}

fitq_multi_small8_shader_name :: proc(code: quant.Fitq_Code) -> string {
	return fitq_multi_small8_shaders[code]
}

fitq_multi_small_row_shader_name :: proc(code: quant.Fitq_Code) -> string {
	return fitq_multi_small_row_shaders[code]
}

fitq_multi_small8_row_shader_name :: proc(code: quant.Fitq_Code) -> string {
	return fitq_multi_small8_row_shaders[code]
}

fitq_multi_small16_row_shader_name :: proc(code: quant.Fitq_Code) -> string {
	return fitq_multi_small16_row_shaders[code]
}

@(private)
fitq_multi_check_shape :: proc(n, k, block_size, tokens: int) {
	ensure(n > 0 && n % quant.FITQ_TILE_SIDE == 0, "FITQ multi n must be a positive multiple of 16")
	ensure(k > 0 && k % quant.FITQ_TILE_SIDE == 0, "FITQ multi k must be a positive multiple of 16")
	ensure(block_size >= quant.FITQ_TILE_SIDE && block_size % quant.FITQ_TILE_SIDE == 0,
		"FITQ multi block size must be a multiple of 16")
	ensure((block_size & (block_size - 1)) == 0, "FITQ multi block size must be a power of two")
	ensure(k % block_size == 0, "FITQ multi k must be a multiple of block size")
	ensure(tokens > 0, "FITQ multi tokens must be positive")
}

fitq_multi_plan :: proc(n, k, block_size, tokens: int) -> (plan: Fitq_Multi_Plan) {
	fitq_multi_check_shape(n, k, block_size, tokens)
	plan = Fitq_Multi_Plan {
		x = u32((n + FITQ_MULTI_ROWS_PER_WORKGROUP - 1) / FITQ_MULTI_ROWS_PER_WORKGROUP),
		y = u32((tokens + FITQ_MULTI_TOKENS_PER_WORKGROUP - 1) / FITQ_MULTI_TOKENS_PER_WORKGROUP),
	}
	return
}

fitq_multi_small_plan :: proc(n, k, block_size, tokens: int) -> (plan: Fitq_Multi_Plan) {
	fitq_multi_check_shape(n, k, block_size, tokens)
	ensure(tokens <= FITQ_MULTI_SMALL_MAX_TOKENS, "FITQ small-M supports at most 4 tokens")
	plan = Fitq_Multi_Plan {
		x = u32((n + FITQ_MULTI_ROWS_PER_WORKGROUP - 1) / FITQ_MULTI_ROWS_PER_WORKGROUP),
		y = 1,
	}
	return
}

// fitq_multi_small8_plan sizes one small-row prefill dispatch of 1 to 8 token
// columns.
fitq_multi_small8_plan :: proc(n, k, block_size, tokens: int) -> (plan: Fitq_Multi_Plan) {
	fitq_multi_check_shape(n, k, block_size, tokens)
	ensure(tokens <= FITQ_MULTI_SMALL8_MAX_TOKENS,
		"FITQ small-M8 supports at most 8 tokens")
	plan = Fitq_Multi_Plan {
		x = u32((n + FITQ_MULTI_ROWS_PER_WORKGROUP - 1) / FITQ_MULTI_ROWS_PER_WORKGROUP),
		y = 1,
	}
	return
}

// fitq_multi_small_row_plan sizes a small-row dispatch with 16 rows in each
// workgroup for 1 to 4 token columns.
fitq_multi_small_row_plan :: proc(n, k, block_size, tokens: int) -> (plan: Fitq_Multi_Plan) {
	fitq_multi_check_shape(n, k, block_size, tokens)
	ensure(tokens <= FITQ_MULTI_SMALL_MAX_TOKENS, "FITQ small-row supports at most 4 tokens")
	plan = Fitq_Multi_Plan {
		x = u32((n + FITQ_MULTI_SMALL_ROW_ROWS - 1) / FITQ_MULTI_SMALL_ROW_ROWS),
		y = 1,
	}
	return
}

fitq_multi_small8_row_plan :: proc(n, k, block_size, tokens: int) -> (plan: Fitq_Multi_Plan) {
	fitq_multi_check_shape(n, k, block_size, tokens)
	ensure(tokens <= FITQ_MULTI_SMALL8_MAX_TOKENS, "FITQ small8-row supports at most 8 tokens")
	plan = Fitq_Multi_Plan {
		x = u32((n + FITQ_MULTI_SMALL_ROW_ROWS - 1) / FITQ_MULTI_SMALL_ROW_ROWS),
		y = 1,
	}
	return
}

fitq_multi_small16_row_plan :: proc(n, k, block_size, tokens: int) -> (plan: Fitq_Multi_Plan) {
	fitq_multi_check_shape(n, k, block_size, tokens)
	ensure(tokens <= FITQ_MULTI_SMALL16_MAX_TOKENS, "FITQ small16-row supports at most 16 tokens")
	plan = Fitq_Multi_Plan {
		x = u32((n + FITQ_MULTI_SMALL_ROW_ROWS - 1) / FITQ_MULTI_SMALL_ROW_ROWS),
		y = 1,
	}
	return
}

// fitq_multi_small16_plan sizes one small-row prefill dispatch of 1 to 16 token
// columns. Use it for expert buckets that have few token rows.
fitq_multi_small16_plan :: proc(n, k, block_size, tokens: int) -> (plan: Fitq_Multi_Plan) {
	fitq_multi_check_shape(n, k, block_size, tokens)
	ensure(tokens <= FITQ_MULTI_SMALL16_MAX_TOKENS,
		"FITQ small-M16 supports at most 16 tokens")
	plan = Fitq_Multi_Plan {
		x = u32((n + FITQ_MULTI_ROWS_PER_WORKGROUP - 1) / FITQ_MULTI_ROWS_PER_WORKGROUP),
		y = 1,
	}
	return
}

// fitq_multi_pair_code reports whether the small kernels decode two rows at a
// time for this code when the token tile is larger than 4.
fitq_multi_pair_code :: proc(code: quant.Fitq_Code) -> bool {
	switch code {
	case .FQ2P5, .FQ3P5, .FQ4, .FQ4P5, .FQ5, .FQ5P5, .FQ6:
		return true
	case .FQ0P5, .FQ0P75, .FQ1, .FQ1P25, .FQ1P5, .FQ1P75, .FQ2, .FQ3:
		return false
	}
	return false
}

// fitq_multi_small_row_recommended reports whether the 16-row small kernel is
// faster than the 64-row one for this code, row count and token count.
fitq_multi_small_row_recommended :: proc(code: quant.Fitq_Code, n, tokens: int) -> bool {
	if tokens <= FITQ_MULTI_SMALL_MAX_TOKENS {
		return n <= FITQ_MULTI_ROW4_MAX_N
	}
	if tokens <= FITQ_MULTI_SMALL8_MAX_TOKENS {
		return n <= FITQ_MULTI_ROW8_MAX_N
	}
	if tokens <= FITQ_MULTI_SMALL16_MAX_TOKENS {
		if n <= FITQ_MULTI_ROW16_MAX_N {
			return true
		}
		return n <= FITQ_MULTI_ROW16_SINGLE_MAX_N && !fitq_multi_pair_code(code)
	}
	return false
}

fitq_multi_params :: proc(
	n, k, block_size, tokens, out_offset, weight_offset: int,
	unit, centre: f32,
) -> (
	params: Fitq_Multi_Params,
	plan: Fitq_Multi_Plan,
) {
	ensure(out_offset >= 0 && weight_offset >= 0, "FITQ multi offsets must be non-negative")
	plan = fitq_multi_plan(n, k, block_size, tokens)
	params = Fitq_Multi_Params {
		n             = u32(n),
		k             = u32(k),
		a8_block_size = u32(block_size),
		tokens        = u32(tokens),
		unit          = unit,
		centre        = centre,
		out_offset    = u32(out_offset),
		weight_offset = u32(weight_offset),
	}
	return
}

fitq_multi_small_params :: proc(
	n, k, block_size, tokens, out_offset, weight_offset: int,
	unit, centre: f32,
) -> (
	params: Fitq_Multi_Params,
	plan: Fitq_Multi_Plan,
) {
	ensure(out_offset >= 0 && weight_offset >= 0, "FITQ multi offsets must be non-negative")
	plan = fitq_multi_small_plan(n, k, block_size, tokens)
	params = Fitq_Multi_Params {
		n             = u32(n),
		k             = u32(k),
		a8_block_size = u32(block_size),
		tokens        = u32(tokens),
		unit          = unit,
		centre        = centre,
		out_offset    = u32(out_offset),
		weight_offset = u32(weight_offset),
	}
	return
}

fitq_multi_small16_params :: proc(
	n, k, block_size, tokens, out_offset, weight_offset: int,
	unit, centre: f32,
) -> (
	params: Fitq_Multi_Params,
	plan: Fitq_Multi_Plan,
) {
	ensure(out_offset >= 0 && weight_offset >= 0, "FITQ multi offsets must be non-negative")
	plan = fitq_multi_small16_plan(n, k, block_size, tokens)
	params = Fitq_Multi_Params {
		n             = u32(n),
		k             = u32(k),
		a8_block_size = u32(block_size),
		tokens        = u32(tokens),
		unit          = unit,
		centre        = centre,
		out_offset    = u32(out_offset),
		weight_offset = u32(weight_offset),
	}
	return
}

fitq_multi_small8_params :: proc(
	n, k, block_size, tokens, out_offset, weight_offset: int,
	unit, centre: f32,
) -> (
	params: Fitq_Multi_Params,
	plan: Fitq_Multi_Plan,
) {
	ensure(out_offset >= 0 && weight_offset >= 0, "FITQ multi offsets must be non-negative")
	plan = fitq_multi_small8_plan(n, k, block_size, tokens)
	params = Fitq_Multi_Params {
		n             = u32(n),
		k             = u32(k),
		a8_block_size = u32(block_size),
		tokens        = u32(tokens),
		unit          = unit,
		centre        = centre,
		out_offset    = u32(out_offset),
		weight_offset = u32(weight_offset),
	}
	return
}

fitq_multi_small_row_params :: proc(
	n, k, block_size, tokens, out_offset, weight_offset: int,
	unit, centre: f32,
) -> (
	params: Fitq_Multi_Params,
	plan: Fitq_Multi_Plan,
) {
	ensure(out_offset >= 0 && weight_offset >= 0, "FITQ multi offsets must be non-negative")
	plan = fitq_multi_small_row_plan(n, k, block_size, tokens)
	params = Fitq_Multi_Params {
		n             = u32(n),
		k             = u32(k),
		a8_block_size = u32(block_size),
		tokens        = u32(tokens),
		unit          = unit,
		centre        = centre,
		out_offset    = u32(out_offset),
		weight_offset = u32(weight_offset),
	}
	return
}

fitq_multi_small8_row_params :: proc(
	n, k, block_size, tokens, out_offset, weight_offset: int,
	unit, centre: f32,
) -> (
	params: Fitq_Multi_Params,
	plan: Fitq_Multi_Plan,
) {
	ensure(out_offset >= 0 && weight_offset >= 0, "FITQ multi offsets must be non-negative")
	plan = fitq_multi_small8_row_plan(n, k, block_size, tokens)
	params = Fitq_Multi_Params {
		n             = u32(n),
		k             = u32(k),
		a8_block_size = u32(block_size),
		tokens        = u32(tokens),
		unit          = unit,
		centre        = centre,
		out_offset    = u32(out_offset),
		weight_offset = u32(weight_offset),
	}
	return
}

fitq_multi_small16_row_params :: proc(
	n, k, block_size, tokens, out_offset, weight_offset: int,
	unit, centre: f32,
) -> (
	params: Fitq_Multi_Params,
	plan: Fitq_Multi_Plan,
) {
	ensure(out_offset >= 0 && weight_offset >= 0, "FITQ multi offsets must be non-negative")
	plan = fitq_multi_small16_row_plan(n, k, block_size, tokens)
	params = Fitq_Multi_Params {
		n             = u32(n),
		k             = u32(k),
		a8_block_size = u32(block_size),
		tokens        = u32(tokens),
		unit          = unit,
		centre        = centre,
		out_offset    = u32(out_offset),
		weight_offset = u32(weight_offset),
	}
	return
}

create_fitq_multi_pipeline :: proc(
	ctx: ^Compute_Context,
	code: quant.Fitq_Code,
) -> (
	pipeline: Compute_Pipeline,
	err: Vk_Error,
) {
	shader := load_shader(fitq_multi_gemm_shader_name(code), ctx = ctx) or_return
	defer destroy_shader(&shader)
	return create_loaded_compute_pipeline(
		ctx, shader, FITQ_MULTI_BINDING_COUNT, size_of(Fitq_Multi_Params), true)
}

create_fitq_multi_small_pipeline :: proc(
	ctx: ^Compute_Context,
	code: quant.Fitq_Code,
) -> (
	pipeline: Compute_Pipeline,
	err: Vk_Error,
) {
	shader := load_shader(fitq_multi_small_shader_name(code), ctx = ctx) or_return
	defer destroy_shader(&shader)
	return create_loaded_compute_pipeline(
		ctx, shader, FITQ_MULTI_BINDING_COUNT, size_of(Fitq_Multi_Params), true)
}

create_fitq_multi_small16_pipeline :: proc(
	ctx: ^Compute_Context,
	code: quant.Fitq_Code,
) -> (
	pipeline: Compute_Pipeline,
	err: Vk_Error,
) {
	shader := load_shader(fitq_multi_small16_shader_name(code), ctx = ctx) or_return
	defer destroy_shader(&shader)
	return create_loaded_compute_pipeline(
		ctx, shader, FITQ_MULTI_BINDING_COUNT, size_of(Fitq_Multi_Params), true)
}

create_fitq_multi_small8_pipeline :: proc(
	ctx: ^Compute_Context,
	code: quant.Fitq_Code,
) -> (
	pipeline: Compute_Pipeline,
	err: Vk_Error,
) {
	shader := load_shader(fitq_multi_small8_shader_name(code), ctx = ctx) or_return
	defer destroy_shader(&shader)
	return create_loaded_compute_pipeline(
		ctx, shader, FITQ_MULTI_BINDING_COUNT, size_of(Fitq_Multi_Params), true)
}

create_fitq_multi_small_row_pipeline :: proc(
	ctx: ^Compute_Context,
	code: quant.Fitq_Code,
) -> (
	pipeline: Compute_Pipeline,
	err: Vk_Error,
) {
	shader := load_shader(fitq_multi_small_row_shader_name(code), ctx = ctx) or_return
	defer destroy_shader(&shader)
	return create_loaded_compute_pipeline(
		ctx, shader, FITQ_MULTI_BINDING_COUNT, size_of(Fitq_Multi_Params), true)
}

create_fitq_multi_small8_row_pipeline :: proc(
	ctx: ^Compute_Context,
	code: quant.Fitq_Code,
) -> (
	pipeline: Compute_Pipeline,
	err: Vk_Error,
) {
	shader := load_shader(fitq_multi_small8_row_shader_name(code), ctx = ctx) or_return
	defer destroy_shader(&shader)
	return create_loaded_compute_pipeline(
		ctx, shader, FITQ_MULTI_BINDING_COUNT, size_of(Fitq_Multi_Params), true)
}

create_fitq_multi_small16_row_pipeline :: proc(
	ctx: ^Compute_Context,
	code: quant.Fitq_Code,
) -> (
	pipeline: Compute_Pipeline,
	err: Vk_Error,
) {
	shader := load_shader(fitq_multi_small16_row_shader_name(code), ctx = ctx) or_return
	defer destroy_shader(&shader)
	return create_loaded_compute_pipeline(
		ctx, shader, FITQ_MULTI_BINDING_COUNT, size_of(Fitq_Multi_Params), true)
}

@(private)
fitq_range_bytes :: proc(range: Buffer_Range) -> (size: u64, ok: bool) {
	if range.buffer == nil || range.offset >= range.buffer.size {
		return 0, false
	}
	size = range.size if range.size > 0 else range.buffer.size - range.offset
	if size > range.buffer.size - range.offset {
		return 0, false
	}
	return size, true
}

@(private)
fitq_multi_validate_ranges :: proc(
	code: quant.Fitq_Code,
	params: Fitq_Multi_Params,
	ranges: []Buffer_Range,
) -> Vk_Error {
	if len(ranges) != FITQ_MULTI_BINDING_COUNT {
		return .Invalid_Binding_Count
	}
	n := u64(params.n)
	k := u64(params.k)
	tokens := u64(params.tokens)
	block := u64(params.a8_block_size)
	if n == 0 || k == 0 || tokens == 0 || block == 0 || n % 16 != 0 || k % 16 != 0 ||
	   block % 16 != 0 || k % block != 0 || (block & (block - 1)) != 0 {
		return .Invalid_Buffer_Size
	}
	words := u64(quant.FITQ_SPECS[code].words_per_tile)
	n_tiles := n / 16
	k_tiles := k / 16
	n_blocks := k / block
	weight_words := u64(params.weight_offset) + k_tiles * n_tiles * words
	out_end := u64(params.out_offset) + tokens * n
	x_words := tokens * (k / 4)
	if weight_words > u64(max(u32)) || out_end > u64(max(u32)) || x_words > u64(max(u32)) {
		return .Invalid_Buffer_Size
	}
	need := [FITQ_MULTI_BINDING_COUNT]u64{
		weight_words * 4,
		n * 4,
		tokens * k,
		tokens * n_blocks * 4,
		tokens * n_blocks * 4,
		out_end * 4,
	}
	for range, index in ranges {
		size, ok := fitq_range_bytes(range)
		if !ok {
			return .Invalid_Buffer_Size
		}
		if size < need[index] {
			return .Buffer_Too_Small
		}
	}
	return .None
}

@(private)
cmd_fitq_multi_record :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	code: quant.Fitq_Code,
	ranges: []Buffer_Range,
	params: Fitq_Multi_Params,
	plan: Fitq_Multi_Plan,
) -> Vk_Error {
	if err := fitq_multi_validate_ranges(code, params, ranges); err != .None {
		return err
	}
	if plan.x == 0 || plan.y == 0 {
		return .Invalid_Binding_Count
	}
	cmd_bind_pipeline(command, pipeline)
	if err := cmd_push_descriptor_ranges(command, pipeline, ranges); err != .None {
		return err
	}
	local := params
	cmd_push_constants(command, pipeline, &local, size_of(local))
	spec := quant.FITQ_SPECS[code]
	weight_bytes := u64(params.n/16) * u64(params.k/16) * u64(spec.words_per_tile) * size_of(u32) +
		u64(params.n) * size_of(f32)
	cmd_describe_dispatch(
		command, rows = params.n, cols = params.k,
		batch = fitq_multi_trace_batch(params.tokens, plan.y), bytes = weight_bytes,
	)
	cmd_dispatch(command, plan.x, plan.y, 1)
	return .None
}

// fitq_multi_trace_batch bounds the distinct `batch` values of expert GEMMs so a
// prefill does not use up the Tracy source locations. Large dispatches report
// the padded token tile count that the grid computes. Small tiers report `tokens`.
fitq_multi_trace_batch :: proc(tokens, plan_y: u32) -> u32 {
	if tokens <= FITQ_MULTI_SMALL16_MAX_TOKENS && plan_y == 1 {
		return tokens
	}
	return plan_y * FITQ_MULTI_TOKENS_PER_WORKGROUP
}

// cmd_fitq_multi records one prefill dispatch of up to 64 token columns.
cmd_fitq_multi :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	code: quant.Fitq_Code,
	ranges: []Buffer_Range,
	params: Fitq_Multi_Params,
	plan: Fitq_Multi_Plan,
) -> Vk_Error {
	return cmd_fitq_multi_record(command, pipeline, code, ranges, params, plan)
}

// cmd_fitq_multi_small records one small-M dispatch of at most 4 token columns.
cmd_fitq_multi_small :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	code: quant.Fitq_Code,
	ranges: []Buffer_Range,
	params: Fitq_Multi_Params,
	plan: Fitq_Multi_Plan,
) -> Vk_Error {
	if params.tokens > FITQ_MULTI_SMALL_MAX_TOKENS || plan.y != 1 {
		return .Invalid_Buffer_Size
	}
	return cmd_fitq_multi_record(command, pipeline, code, ranges, params, plan)
}

// cmd_fitq_multi_small8 records one small-row dispatch of at most 8 token
// columns.
cmd_fitq_multi_small8 :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	code: quant.Fitq_Code,
	ranges: []Buffer_Range,
	params: Fitq_Multi_Params,
	plan: Fitq_Multi_Plan,
) -> Vk_Error {
	if params.tokens > FITQ_MULTI_SMALL8_MAX_TOKENS || plan.y != 1 {
		return .Invalid_Buffer_Size
	}
	return cmd_fitq_multi_record(command, pipeline, code, ranges, params, plan)
}

// cmd_fitq_multi_small16 records one small-row prefill dispatch of at most 16
// token columns.
cmd_fitq_multi_small16 :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	code: quant.Fitq_Code,
	ranges: []Buffer_Range,
	params: Fitq_Multi_Params,
	plan: Fitq_Multi_Plan,
) -> Vk_Error {
	if params.tokens > FITQ_MULTI_SMALL16_MAX_TOKENS || plan.y != 1 {
		return .Invalid_Buffer_Size
	}
	return cmd_fitq_multi_record(command, pipeline, code, ranges, params, plan)
}

FITQ_PLAIN8_MULTI_SHADER :: "fitq_gemm_plain8.spv"
FITQ_PLAIN8_SMALL_SHADER :: "fitq_gemm_plain8_small.spv"
FITQ_PLAIN8_SMALL_MAX_TOKENS :: 4
FITQ_PLAIN8_MULTI_BINDINGS :: 4
FITQ_ROTATE_M_SHADER :: "fitq_dense_rotate.spv"
FITQ_ROTATE_M_BINDINGS :: 3
FITQ_UNROTATE_M_SHADER :: "fitq_dense_unrotate.spv"
FITQ_UNROTATE_M_BINDINGS :: 3
FITQ_GATHER_ROWS_SHADER :: "fitq_gather_rows.spv"
FITQ_GATHER_ROWS_BINDINGS :: 7

// Fitq_Plain8_Multi_Params mirrors `Params` in `fitq_gemm_plain8.bento`.
Fitq_Plain8_Multi_Params :: struct #packed {
	n:          u32,
	k:          u32,
	tokens:     u32,
	out_offset: u32,
	reserved:   u32,
	reserved2:  u32,
}

#assert(size_of(Fitq_Plain8_Multi_Params) == 24)

// Fitq_Rotate_M_Params mirrors `Params` in `fitq_dense_rotate.bento`.
Fitq_Rotate_M_Params :: struct #packed {
	k:           u32,
	rows:        u32,
	perm_heads:  u32,
	perm_stride: u32,
	perm_start:  u32,
	reserved:    u32,
}

#assert(size_of(Fitq_Rotate_M_Params) == 24)

// Fitq_Unrotate_M_Params mirrors `Params` in `fitq_dense_unrotate.bento`.
Fitq_Unrotate_M_Params :: struct #packed {
	width:       u32,
	num_rows:    u32,
	scale:       f32,
	mode:        u32,
	perm_heads:  u32,
	perm_stride: u32,
	perm_start:  u32,
	out_stride:  u32,
}

#assert(size_of(Fitq_Unrotate_M_Params) == 32)

// Fitq_Gather_Rows_Params mirrors `Params` in `fitq_gather_rows.bento`.
Fitq_Gather_Rows_Params :: struct #packed {
	first_id:   u32,
	row_words:  u32,
	row_blocks: u32,
}

#assert(size_of(Fitq_Gather_Rows_Params) == 12)

create_fitq_gather_rows_pipeline :: proc(ctx: ^Compute_Context) -> (pipeline: Compute_Pipeline, err: Vk_Error) {
	shader := load_shader(FITQ_GATHER_ROWS_SHADER, ctx = ctx) or_return
	defer destroy_shader(&shader)
	return create_loaded_compute_pipeline(ctx, shader, FITQ_GATHER_ROWS_BINDINGS, size_of(Fitq_Gather_Rows_Params), true)
}

// Fitq_Gather_Bucket gives the rows of one bucket: `count` source rows from
// `row_ids[first_id]`, which go to consecutive rows from `first_row`.
Fitq_Gather_Bucket :: struct {
	first_id, first_row, count: int,
}

// cmd_fitq_gather_rows copies the A8 rows (values, scales, sums) of the buckets
// with one dispatch for each. The buckets write different rows, and each binds only
// its own, so their offsets must have the storage buffer alignment. It records no barrier.
cmd_fitq_gather_rows :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	row_ids: Buffer_Range,
	src, dst: [3]Buffer_Range,
	k, block_size: int,
	buckets: []Fitq_Gather_Bucket,
) -> Vk_Error {
	if k <= 0 || k % 4 != 0 || block_size <= 0 || k % block_size != 0 {
		return .Invalid_Buffer_Size
	}
	ids_size, ids_ok := fitq_range_bytes(row_ids)
	if !ids_ok {
		return .Invalid_Buffer_Size
	}
	row_bytes := [3]u64{u64(k), u64(k/block_size) * size_of(f32), u64(k/block_size) * size_of(i32)}
	for bucket in buckets {
		if bucket.count <= 0 || bucket.first_id < 0 || bucket.first_row < 0 {
			return .Invalid_Buffer_Size
		}
		if u64(bucket.first_id + bucket.count) * size_of(u32) > ids_size {
			return .Buffer_Too_Small
		}
		for range, i in dst {
			size, ok := fitq_range_bytes(range)
			if !ok || u64(bucket.first_row + bucket.count) * row_bytes[i] > size {
				return .Buffer_Too_Small
			}
		}
	}
	cmd_bind_pipeline(command, pipeline)
	for bucket in buckets {
		ranges := [FITQ_GATHER_ROWS_BINDINGS]Buffer_Range{0 = row_ids, 1 = src[0], 2 = src[1], 3 = src[2]}
		for range, i in dst {
			ranges[4+i] = {
				buffer = range.buffer, offset = range.offset + u64(bucket.first_row) * row_bytes[i],
				size   = u64(bucket.count) * row_bytes[i],
			}
		}
		cmd_push_descriptor_ranges(command, pipeline, ranges[:]) or_return
		params := Fitq_Gather_Rows_Params{
			first_id   = u32(bucket.first_id),
			row_words  = u32(k / 4),
			row_blocks = u32(k / block_size),
		}
		cmd_push_constants(command, pipeline, &params, size_of(params))
		cmd_describe_dispatch(command, bytes = 2 * u64(bucket.count) * (row_bytes[0] + row_bytes[1] + row_bytes[2]))
		cmd_dispatch(command, u32(bucket.count))
	}
	return .None
}

create_fitq_plain8_multi_pipeline :: proc(ctx: ^Compute_Context) -> (pipeline: Compute_Pipeline, err: Vk_Error) {
	shader := load_shader(FITQ_PLAIN8_MULTI_SHADER, ctx = ctx) or_return
	defer destroy_shader(&shader)
	return create_loaded_compute_pipeline(ctx, shader, FITQ_PLAIN8_MULTI_BINDINGS, size_of(Fitq_Plain8_Multi_Params), true)
}

create_fitq_plain8_small_pipeline :: proc(ctx: ^Compute_Context) -> (pipeline: Compute_Pipeline, err: Vk_Error) {
	shader := load_shader(FITQ_PLAIN8_SMALL_SHADER, ctx = ctx) or_return
	defer destroy_shader(&shader)
	return create_loaded_compute_pipeline(ctx, shader, FITQ_PLAIN8_MULTI_BINDINGS, size_of(Fitq_Plain8_Multi_Params), true)
}

create_fitq_rotate_m_pipeline :: proc(ctx: ^Compute_Context) -> (pipeline: Compute_Pipeline, err: Vk_Error) {
	shader := load_shader(FITQ_ROTATE_M_SHADER, ctx = ctx) or_return
	defer destroy_shader(&shader)
	return create_loaded_compute_pipeline(ctx, shader, FITQ_ROTATE_M_BINDINGS, size_of(Fitq_Rotate_M_Params), true)
}

create_fitq_unrotate_m_pipeline :: proc(ctx: ^Compute_Context) -> (pipeline: Compute_Pipeline, err: Vk_Error) {
	shader := load_shader(FITQ_UNROTATE_M_SHADER, ctx = ctx) or_return
	defer destroy_shader(&shader)
	return create_loaded_compute_pipeline(ctx, shader, FITQ_UNROTATE_M_BINDINGS, size_of(Fitq_Unrotate_M_Params), true)
}

// cmd_fitq_plain8_multi records one multi-column offset-binary u8 GEMM
// dispatch for `tokens` FP32 activation rows. When `small_pipeline` is given
// and `tokens <= FITQ_PLAIN8_SMALL_MAX_TOKENS`, it dispatches the 32x4 small-M
// variant. It records no barrier.
cmd_fitq_plain8_multi :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	weights, row_scales, x, out: Buffer_Range,
	n, k, tokens, out_offset: int,
	small_pipeline: ^Compute_Pipeline = nil,
) -> Vk_Error {
	if n <= 0 || k <= 0 || k % 128 != 0 || tokens <= 0 || out_offset < 0 {
		return .Invalid_Buffer_Size
	}
	ranges := [FITQ_PLAIN8_MULTI_BINDINGS]Buffer_Range{weights, row_scales, x, out}
	need := [FITQ_PLAIN8_MULTI_BINDINGS]u64{
		u64(n) * u64(k),
		u64(n) * size_of(f32),
		u64(tokens) * u64(k) * size_of(f32),
		(u64(out_offset) + u64(tokens) * u64(n)) * size_of(f32),
	}
	for range, i in ranges {
		size, ok := fitq_range_bytes(range)
		if !ok {
			return .Invalid_Buffer_Size
		}
		if size < need[i] {
			return .Buffer_Too_Small
		}
	}
	use_small := small_pipeline != nil && tokens <= FITQ_PLAIN8_SMALL_MAX_TOKENS
	active := small_pipeline if use_small else pipeline
	cmd_bind_pipeline(command, active)
	if err := cmd_push_descriptor_ranges(command, active, ranges[:]); err != .None {
		return err
	}
	params := Fitq_Plain8_Multi_Params{
		n          = u32(n),
		k          = u32(k),
		tokens     = u32(tokens),
		out_offset = u32(out_offset),
	}
	cmd_push_constants(command, active, &params, size_of(params))
	cmd_describe_dispatch(
		command, rows = u32(n), cols = u32(k),
		batch = fitq_multi_trace_batch(u32(tokens), u32((tokens+63)/64)),
		bytes = u64(n)*u64(k) + u64(n)*size_of(f32),
	)
	if use_small {
		cmd_dispatch(command, u32((n + 31) / 32), u32((tokens + 3) / 4), 1)
	} else {
		cmd_dispatch(command, u32((n + 15) / 16), u32((tokens + 15) / 16), 1)
	}
	return .None
}

// cmd_fitq_rotate_m records a multi-row block-128 Hadamard input rotation with
// packed u32 pre-signs and optional V-head permutation. It records no barrier.
cmd_fitq_rotate_m :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	x, signs, out: Buffer_Range,
	k, rows: int,
	perm_heads: u32 = 0,
	perm_stride: u32 = 0,
	perm_start: u32 = 0,
) -> Vk_Error {
	if k <= 0 || k % 128 != 0 || rows <= 0 {
		return .Invalid_Buffer_Size
	}
	ranges := [FITQ_ROTATE_M_BINDINGS]Buffer_Range{x, signs, out}
	need := [FITQ_ROTATE_M_BINDINGS]u64{
		u64(rows) * u64(k) * size_of(f32),
		u64((k + 31) / 32) * size_of(u32),
		u64(rows) * u64(k) * size_of(f32),
	}
	for range, i in ranges {
		size, ok := fitq_range_bytes(range)
		if !ok {
			return .Invalid_Buffer_Size
		}
		if size < need[i] {
			return .Buffer_Too_Small
		}
	}
	cmd_bind_pipeline(command, pipeline)
	if err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); err != .None {
		return err
	}
	params := Fitq_Rotate_M_Params{
		k           = u32(k),
		rows        = u32(rows),
		perm_heads  = perm_heads,
		perm_stride = perm_stride,
		perm_start  = perm_start,
	}
	cmd_push_constants(command, pipeline, &params, size_of(params))
	blocks := u32(k / 128)
	cmd_dispatch(command, (blocks + 1) / 2, u32(rows), 1)
	return .None
}

// cmd_fitq_unrotate_m records a multi-row block-128 Hadamard unrotation with
// packed u32 post-signs, optional accumulation (`accumulate`), and optional
// V-head permutation. Output rows are `out_stride` values apart (0: `width`). It records
// no barrier.
cmd_fitq_unrotate_m :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	input, signs, out: Buffer_Range,
	width, rows: int,
	scale: f32 = 1.0,
	accumulate: bool = false,
	perm_heads: u32 = 0,
	perm_stride: u32 = 0,
	perm_start: u32 = 0,
	out_stride := 0,
) -> Vk_Error {
	if (out_stride > 0 && out_stride < width) || width <= 0 || width % 128 != 0 || rows <= 0 {
		return .Invalid_Buffer_Size
	}
	ranges := [FITQ_UNROTATE_M_BINDINGS]Buffer_Range{input, signs, out}
	need := [FITQ_UNROTATE_M_BINDINGS]u64{
		u64(rows) * u64(width) * size_of(f32),
		u64((width + 31) / 32) * size_of(u32),
		(u64(rows - 1) * u64(out_stride if out_stride > 0 else width) + u64(width)) * size_of(f32),
	}
	for range, i in ranges {
		size, ok := fitq_range_bytes(range)
		if !ok {
			return .Invalid_Buffer_Size
		}
		if size < need[i] {
			return .Buffer_Too_Small
		}
	}
	cmd_bind_pipeline(command, pipeline)
	if err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); err != .None {
		return err
	}
	params := Fitq_Unrotate_M_Params{
		width       = u32(width),
		num_rows    = u32(rows),
		scale       = scale,
		mode        = 1 if accumulate else 0,
		perm_heads  = perm_heads,
		perm_stride = perm_stride,
		perm_start  = perm_start,
		out_stride  = u32(out_stride),
	}
	cmd_push_constants(command, pipeline, &params, size_of(params))
	blocks := u32(width / 128)
	cmd_dispatch(command, (blocks + 1) / 2, u32(rows), 1)
	return .None
}

