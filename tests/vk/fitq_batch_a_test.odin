package vk

import "core:math"
import "core:mem"
import "core:testing"
import "vendor:vulkan"
import "../quant"

@(private)
run_fitq_batch :: proc(t: ^testing.T, codes: []quant.Fitq_Code, shapes: [][3]int) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)
	for code in codes {
		shader := fitq_gemv_shader_name(code)
		pipeline, set, err := create_fitq_gemv_pipeline(&ctx, shader)
		if !testing.expectf(t, err == .None, "%s pipeline: %s", shader, vk_error_string(err)) {
			continue
		}
		defer destroy_compute_pipeline(&ctx, &pipeline)
		for shape in shapes {
			run_fitq_batch_case(t, &ctx, &pipeline, set, code, shape[0], shape[1], shape[2])
		}
	}
}

@(private)
run_fitq_batch_case :: proc(
	t: ^testing.T, ctx: ^Compute_Context, pipeline: ^Compute_Pipeline, set: vulkan.DescriptorSet,
	code: quant.Fitq_Code, n, k, block_size: int,
) {
	spec := quant.FITQ_SPECS[code]
	n_tiles := n / quant.FITQ_TILE_SIDE
	k_tiles := k / quant.FITQ_TILE_SIDE
	n_blocks := k / block_size
	streams := make([]u32, k_tiles * n_tiles * spec.words_per_tile)
	defer delete(streams)
	seed := u32(0x13579BDF + n * 31 + k)
	high := code == .FQ5 || code == .FQ5P5 || code == .FQ6
	#partial switch code {
	case .FQ3P5, .FQ4, .FQ4P5: seed += u32(int(code) * 131)
	case .FQ5, .FQ5P5, .FQ6: seed = u32(0x2468ACE1 + n * 13 + k * 7 + int(code) * 101)
	case .FQ1P5, .FQ1P25, .FQ1, .FQ0P75, .FQ0P5: seed += u32(int(code) * 977)
	}
	for &w in streams {
		seed = seed * 1664525 + 1013904223
		w = seed
	}
	s_row := make([]f32, n)
	defer delete(s_row)
	for r in 0 ..< n {
		s_row[r] = 0.05 + f32((r * 5) % 17) * (f32(0.006) if high else f32(0.01))
	}
	unit := spec.default_unit
	mat := quant.Fitq_Matrix {
		code          = code,
		n             = n,
		k             = k,
		unit          = unit,
		rot_in        = 1,
		rot_out       = 1,
		a8_block_size = block_size,
		streams       = streams,
		s_row         = s_row,
	}
	x := make([]f32, k)
	defer delete(x)
	for i in 0 ..< k {
		x[i] = math.sin(f32(i) * 0.19) * 0.7 if high else math.sin(f32(i) * 0.21) * 3.0
	}
	a_q := make([]i8, k)
	defer delete(a_q)
	a_blocks := make([]quant.Fitq_A8_Block, n_blocks)
	defer delete(a_blocks)
	quant.fitq_quantize_a8(x, a_q, a_blocks, block_size)
	a_scales := make([]f32, n_blocks)
	defer delete(a_scales)
	a_sums := make([]i32, n_blocks)
	defer delete(a_sums)
	for b in 0 ..< n_blocks {
		a_scales[b] = a_blocks[b].scale
		a_sums[b] = a_blocks[b].sum
	}
	y_cpu := make([]f32, n)
	defer delete(y_cpu)
	#partial switch code {
	case .FQ3P5, .FQ4, .FQ4P5, .FQ5, .FQ5P5, .FQ6:
		quant.fitq_matvec_a8_ref(&mat, a_q, a_blocks, block_size, y_cpu)
	case:
		quant.fitq_matvec_generic_a8_ref(&mat, a_q, a_blocks, block_size, y_cpu)
	}
	y_gpu := make([]f32, n)
	defer delete(y_gpu)
	data := [6][]u8{
		mem.slice_to_bytes(streams), mem.slice_to_bytes(s_row), mem.slice_to_bytes(a_q),
		mem.slice_to_bytes(a_scales), mem.slice_to_bytes(a_sums), mem.slice_to_bytes(y_gpu),
	}
	buffers: [6]Buffer
	bindings: [6]^Buffer
	defer for buffer in bindings {
		if buffer != nil { destroy_buffer(ctx, buffer) }
	}
	for bytes, index in data {
		buffer, err := create_buffer(ctx, u64(len(bytes)), .Device_Local)
		if !testing.expect_value(t, err, Vk_Error.None) { return }
		buffers[index] = buffer
		bindings[index] = &buffers[index]
		if index < len(data)-1 && !testing.expect_value(t, upload_bytes(ctx, bindings[index], bytes), Vk_Error.None) {
			return
		}
	}

	params: Fitq_Gemv_Params
	groups: u32
	#partial switch code {
	case .FQ1P75:
		params, groups = fitq_gemv_fq1p75_params(n, k, block_size, 0, unit, spec.centre)
	case .FQ2:
		params, groups = fitq_gemv_fq2_params(n, k, block_size, 0, unit, spec.centre)
	case .FQ3P5: params, groups = fitq_gemv_fq3p5_params(n, k, block_size, 0, unit, spec.centre)
	case .FQ4: params, groups = fitq_gemv_fq4_params(n, k, block_size, 0, unit, spec.centre)
	case .FQ4P5: params, groups = fitq_gemv_fq4p5_params(n, k, block_size, 0, unit, spec.centre)
	case .FQ5: params, groups = fitq_gemv_fq5_params(n, k, block_size, 0, unit, spec.centre)
	case .FQ5P5: params, groups = fitq_gemv_fq5p5_params(n, k, block_size, 0, unit, spec.centre)
	case .FQ6: params, groups = fitq_gemv_fq6_params(n, k, block_size, 0, unit, spec.centre)
	case: params, groups = fitq_gemv_batch_d_params(n, k, block_size, 0, unit, spec.centre)
	}
	cmd, cmd_err := cmd_begin(ctx)
	testing.expect(t, cmd_err == .None)
	cmd_bind_pipeline(&cmd, pipeline)
	bind_err := cmd_bind_buffers(&cmd, set, bindings[:])
	testing.expect(t, bind_err == .None)
	#partial switch code {
	case .FQ1P75:
		cmd_fitq_gemv_fq1p75(&cmd, pipeline, params, groups)
	case .FQ2:
		cmd_fitq_gemv_fq2(&cmd, pipeline, params, groups)
	case .FQ3P5: cmd_fitq_gemv_fq3p5(&cmd, pipeline, params, groups)
	case .FQ4: cmd_fitq_gemv_fq4(&cmd, pipeline, params, groups)
	case .FQ4P5: cmd_fitq_gemv_fq4p5(&cmd, pipeline, params, groups)
	case .FQ5: cmd_fitq_gemv_fq5(&cmd, pipeline, params, groups)
	case .FQ5P5: cmd_fitq_gemv_fq5p5(&cmd, pipeline, params, groups)
	case .FQ6: cmd_fitq_gemv_fq6(&cmd, pipeline, params, groups)
	case: cmd_fitq_gemv_batch_d(&cmd, pipeline, params, groups)
	}
	submit_err := cmd_end_and_submit(&cmd)
	testing.expect(t, submit_err == .None)

	dl_err := download_bytes(ctx, bindings[5], data[5])
	testing.expect(t, dl_err == .None)

	max_err := f32(0)
	for r in 0 ..< n {
		err := math.abs(y_gpu[r] - y_cpu[r])
		if err > max_err {
			max_err = err
		}
		tol := f32(1e-4) * (1.0 + math.abs(y_cpu[r]))
		testing.expectf(t, err <= tol, "%s (%dx%d) row %d GPU/CPU mismatch: gpu=%f cpu=%f", spec.name, n, k, r, y_gpu[r], y_cpu[r])
	}
	if !high {
		testing.expectf(t, max_err < 1e-4, "%s (%dx%d) max_err=%e", spec.name, n, k, max_err)
	}
}

@(test)
test_fitq_gemv_batch_a_vk_parity :: proc(t: ^testing.T) {
	run_fitq_batch(t, {.FQ1P75, .FQ2}, {{64, 512, 128}, {16, 2048, 128}})
}
