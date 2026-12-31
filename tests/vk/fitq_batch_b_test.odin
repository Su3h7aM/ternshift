package vk

import "core:math"
import "core:mem"
import "core:testing"
import "../quant"

@(private)
fitq_batch_b_shader :: proc(code: quant.Fitq_Code) -> string {
	#partial switch code {
	case .FQ3P5: return "fitq_gemv_fq3p5.spv"
	case .FQ4: return "fitq_gemv_fq4.spv"
	case .FQ4P5: return "fitq_gemv_fq4p5.spv"
	}
	return "fitq_gemv_fq3.spv"
}

@(private)
run_fitq_batch_b_vk_case :: proc(t: ^testing.T, code: quant.Fitq_Code, n, k, block_size: int) {
	spec := quant.FITQ_SPECS[code]
	n_tiles := n / quant.FITQ_TILE_SIDE
	k_tiles := k / quant.FITQ_TILE_SIDE
	n_blocks := k / block_size
	streams := make([]u32, k_tiles * n_tiles * spec.words_per_tile)
	defer delete(streams)
	seed := u32(0x13579BDF + int(code) * 131 + n * 31 + k)
	for &w in streams {
		seed = seed * 1664525 + 1013904223
		w = seed
	}
	s_row := make([]f32, n)
	defer delete(s_row)
	for r in 0 ..< n {
		s_row[r] = 0.05 + f32((r * 5) % 17) * 0.01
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
		x[i] = math.sin(f32(i) * 0.21) * 3.0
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
	quant.fitq_matvec_a8_ref(&mat, a_q, a_blocks, block_size, y_cpu)

	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)

	shader_name := fitq_batch_b_shader(code)
	pipeline, set, pipe_err := create_fitq_gemv_pipeline(&ctx, shader_name)
	testing.expectf(t, pipe_err == .None, "create_fitq_gemv_pipeline(%s): %s", shader_name, vk_error_string(pipe_err))
	if pipe_err != .None {
		return
	}
	defer destroy_compute_pipeline(&ctx, &pipeline)

	streams_buf, _ := create_buffer(&ctx, u64(len(streams) * 4), .Device_Local)
	s_row_buf, _ := create_buffer(&ctx, u64(len(s_row) * 4), .Device_Local)
	a_q_buf, _ := create_buffer(&ctx, u64(len(a_q)), .Device_Local)
	a_scales_buf, _ := create_buffer(&ctx, u64(len(a_scales) * 4), .Device_Local)
	a_sums_buf, _ := create_buffer(&ctx, u64(len(a_sums) * 4), .Device_Local)
	out_buf, _ := create_buffer(&ctx, u64(n * 4), .Device_Local)
	defer destroy_buffer(&ctx, &streams_buf)
	defer destroy_buffer(&ctx, &s_row_buf)
	defer destroy_buffer(&ctx, &a_q_buf)
	defer destroy_buffer(&ctx, &a_scales_buf)
	defer destroy_buffer(&ctx, &a_sums_buf)
	defer destroy_buffer(&ctx, &out_buf)

	upload_bytes(&ctx, &streams_buf, mem.slice_to_bytes(streams))
	upload_bytes(&ctx, &s_row_buf, mem.slice_to_bytes(s_row))
	upload_bytes(&ctx, &a_q_buf, mem.slice_to_bytes(a_q))
	upload_bytes(&ctx, &a_scales_buf, mem.slice_to_bytes(a_scales))
	upload_bytes(&ctx, &a_sums_buf, mem.slice_to_bytes(a_sums))

	params: Fitq_Gemv_Params
	groups: u32
	#partial switch code {
	case .FQ3P5:
		params, groups = fitq_gemv_fq3p5_params(n, k, block_size, 0, unit, spec.centre)
	case .FQ4:
		params, groups = fitq_gemv_fq4_params(n, k, block_size, 0, unit, spec.centre)
	case .FQ4P5:
		params, groups = fitq_gemv_fq4p5_params(n, k, block_size, 0, unit, spec.centre)
	}

	cmd, cmd_err := cmd_begin(&ctx)
	testing.expect(t, cmd_err == .None)
	cmd_bind_pipeline(&cmd, &pipeline)
	bufs := [6]^Buffer{&streams_buf, &s_row_buf, &a_q_buf, &a_scales_buf, &a_sums_buf, &out_buf}
	bind_err := cmd_bind_buffers(&cmd, set, bufs[:])
	testing.expect(t, bind_err == .None)
	#partial switch code {
	case .FQ3P5: cmd_fitq_gemv_fq3p5(&cmd, &pipeline, params, groups)
	case .FQ4: cmd_fitq_gemv_fq4(&cmd, &pipeline, params, groups)
	case .FQ4P5: cmd_fitq_gemv_fq4p5(&cmd, &pipeline, params, groups)
	}
	submit_err := cmd_end_and_submit(&cmd)
	testing.expect(t, submit_err == .None)

	y_gpu := make([]f32, n)
	defer delete(y_gpu)
	dl_err := download_bytes(&ctx, &out_buf, mem.slice_to_bytes(y_gpu))
	testing.expect(t, dl_err == .None)

	max_err := f32(0)
	for r in 0 ..< n {
		diff := math.abs(y_gpu[r] - y_cpu[r])
		if diff > max_err {
			max_err = diff
		}
	}
	testing.expectf(t, max_err < 1e-4, "%s (%dx%d) max_err=%e", spec.name, n, k, max_err)
}

@(test)
test_fitq_gemv_fq3p5_vk_parity :: proc(t: ^testing.T) {
	run_fitq_batch_b_vk_case(t, .FQ3P5, 32, 256, 128)
	run_fitq_batch_b_vk_case(t, .FQ3P5, 64, 512, 128)
	run_fitq_batch_b_vk_case(t, .FQ3P5, 16, 2048, 128)
}

@(test)
test_fitq_gemv_fq4_vk_parity :: proc(t: ^testing.T) {
	run_fitq_batch_b_vk_case(t, .FQ4, 32, 256, 128)
	run_fitq_batch_b_vk_case(t, .FQ4, 64, 512, 128)
	run_fitq_batch_b_vk_case(t, .FQ4, 16, 2048, 128)
}

@(test)
test_fitq_gemv_fq4p5_vk_parity :: proc(t: ^testing.T) {
	run_fitq_batch_b_vk_case(t, .FQ4P5, 32, 256, 128)
	run_fitq_batch_b_vk_case(t, .FQ4P5, 64, 512, 128)
	run_fitq_batch_b_vk_case(t, .FQ4P5, 16, 2048, 128)
}
