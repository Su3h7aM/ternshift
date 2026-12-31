package vk

import "core:math"
import "core:mem"
import "core:testing"
import "../quant"

@(private)
run_fitq_fq3_vk_case :: proc(t: ^testing.T, n, k, block_size: int) {
	n_tiles := n / quant.FITQ_TILE_SIDE
	k_tiles := k / quant.FITQ_TILE_SIDE
	n_blocks := k / block_size
	streams := make([]u32, k_tiles * n_tiles * 24)
	defer delete(streams)
	seed := u32(0x13579BDF + n * 31 + k)
	for &w in streams {
		seed = seed * 1664525 + 1013904223
		w = seed
	}
	s_row := make([]f32, n)
	defer delete(s_row)
	for r in 0 ..< n {
		s_row[r] = 0.05 + f32((r * 5) % 17) * 0.01
	}
	unit := f32(0.14904826879501343)
	mat := quant.Fitq_Matrix {
		code          = .FQ3,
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
	quant.fitq_matvec_fq3_a8_ref(&mat, a_q, a_blocks, block_size, y_cpu)

	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)

	pipeline, set, pipe_err := create_fitq_gemv_pipeline(&ctx)
	testing.expectf(t, pipe_err == .None, "create_fitq_gemv_pipeline: %s", vk_error_string(pipe_err))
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

	params, groups := fitq_gemv_fq3_params(n, k, block_size, 0, unit, 19.0)
	cmd, cmd_err := cmd_begin(&ctx)
	testing.expect(t, cmd_err == .None)
	cmd_bind_pipeline(&cmd, &pipeline)
	bufs := [6]^Buffer{&streams_buf, &s_row_buf, &a_q_buf, &a_scales_buf, &a_sums_buf, &out_buf}
	bind_err := cmd_bind_buffers(&cmd, set, bufs[:])
	testing.expect(t, bind_err == .None)
	cmd_fitq_gemv_fq3(&cmd, &pipeline, params, groups)
	submit_err := cmd_end_and_submit(&cmd)
	testing.expect(t, submit_err == .None)

	y_gpu := make([]f32, n)
	defer delete(y_gpu)
	dl_err := download_bytes(&ctx, &out_buf, mem.slice_to_bytes(y_gpu))
	testing.expect(t, dl_err == .None)

	for r in 0 ..< n {
		tol := f32(1e-4) * (1.0 + math.abs(y_cpu[r]))
		testing.expectf(t, math.abs(y_gpu[r] - y_cpu[r]) <= tol, "(%dx%d) row %d GPU/CPU mismatch: gpu=%f cpu=%f", n, k, r, y_gpu[r], y_cpu[r])
	}
}

@(test)
test_fitq_gemv_fq3_vk_parity :: proc(t: ^testing.T) {
	// k=512 exercises 4-way k-splitting; k=2048 exercises the 16-way split used
	// by wide projections on the RX 580.
	run_fitq_fq3_vk_case(t, 64, 512, 128)
	run_fitq_fq3_vk_case(t, 16, 2048, 128)
}

@(test)
test_fitq_rotate_vk_parity :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)
	if !ctx.caps.push_descriptor || ctx.cmd_push_descriptor_set == nil {
		return
	}

	width :: 256
	rows :: 2
	block_size :: 128
	pipeline, pipe_err := create_fitq_rotate_pipeline(&ctx)
	testing.expectf(t, pipe_err == .None, "create_fitq_rotate_pipeline: %s", vk_error_string(pipe_err))
	if pipe_err != .None {
		return
	}
	defer destroy_compute_pipeline(&ctx, &pipeline)

	src := make([]f32, rows * width)
	defer delete(src)
	dst := make([]f32, rows * width)
	defer delete(dst)
	signs := make([]f32, width)
	defer delete(signs)
	for &value, i in src {
		value = math.sin(f32(i) * 0.07)
	}
	for &value, i in signs {
		value = (i % 5 == 0) ? -1.0 : 1.0
	}

	// Reference normalized FWHT with pre-signs, matching fitq_rotate_in.
	want := make([]f32, rows * width)
	defer delete(want)
	copy(want, src)
	for r in 0 ..< rows {
		for c in 0 ..< width {
			if signs[c] < 0 {
				want[r * width + c] = -want[r * width + c]
			}
		}
		for base in 0 ..< width / block_size {
			start := r * width + base * block_size
			for span := 1; span < block_size; span <<= 1 {
				step := span << 1
				for b in 0 ..< block_size / step {
					for j in 0 ..< span {
						a := want[start + b * step + j]
						bb := want[start + b * step + j + span]
						want[start + b * step + j] = a + bb
						want[start + b * step + j + span] = a - bb
					}
				}
			}
			scale := 1.0 / math.sqrt(f32(block_size))
			for i in 0 ..< block_size {
				want[start + i] *= scale
			}
		}
	}

	src_buf, _ := create_buffer(&ctx, u64(len(src) * 4), .Device_Local)
	dst_buf, _ := create_buffer(&ctx, u64(len(dst) * 4), .Device_Local)
	signs_buf, _ := create_buffer(&ctx, u64(len(signs) * 4), .Device_Local)
	defer destroy_buffer(&ctx, &src_buf)
	defer destroy_buffer(&ctx, &dst_buf)
	defer destroy_buffer(&ctx, &signs_buf)
	upload_bytes(&ctx, &src_buf, mem.slice_to_bytes(src))
	upload_bytes(&ctx, &signs_buf, mem.slice_to_bytes(signs))

	cmd, cmd_err := cmd_begin(&ctx)
	testing.expect(t, cmd_err == .None)
	rot_err := fitq_rotate_apply(&cmd, &pipeline, &src_buf, &dst_buf, &signs_buf, rows, width, block_size, false)
	testing.expectf(t, rot_err == .None, "fitq_rotate_apply: %s", vk_error_string(rot_err))
	submit_err := cmd_end_and_submit(&cmd)
	testing.expect(t, submit_err == .None)
	got := make([]f32, rows * width)
	defer delete(got)
	dl_err := download_bytes(&ctx, &dst_buf, mem.slice_to_bytes(got))
	testing.expect(t, dl_err == .None)
	for i in 0 ..< len(got) {
		tol := f32(1e-4) * (1.0 + math.abs(want[i]))
		testing.expectf(t, math.abs(got[i] - want[i]) <= tol, "index %d: got %f want %f", i, got[i], want[i])
	}
}
