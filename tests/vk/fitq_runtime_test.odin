package vk

import "core:math"
import "core:mem"
import "core:slice"
import "core:testing"
import "../cpu"
import "../quant"

fitq_full_range :: proc(buf: ^Buffer) -> Buffer_Range {
	return Buffer_Range{buffer = buf}
}

fitq_runtime_test_signs :: proc(bits: []u32, dst: []f32) {
	for i in 0 ..< len(dst) {
		dst[i] = quant.fitq_sign_bit_to_f32(bits, i)
	}
}

@(test)
test_fitq_quantize_a8_vk_parity :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)

	rt: Fitq_Runtime
	fitq_runtime_init(&rt, &ctx)
	defer fitq_runtime_destroy(&rt, &ctx)

	block_size :: 128
	for k in ([3]int{512, 2048, 4096}) {
		x := make([]f32, k)
		defer delete(x)
		for i in 0 ..< k {
			x[i] = math.sin(f32(i) * 0.37) * 11.0
		}
		for i in 128 ..< 256 {
			x[i] = 0
		}
		for i in 0 ..< 128 {
			x[256 + i] = 0
		}
		x[256 + 0] = 127.0
		x[256 + 1] = 0.5
		x[256 + 2] = 1.5
		x[256 + 3] = 2.5
		x[256 + 4] = -0.5
		x[256 + 5] = -1.5
		x[256 + 6] = -2.5
		x[256 + 7] = -127.0
		for i in 0 ..< 128 {
			x[384 + i] = 0
		}
		x[384 + 0] = 127.0
		x[384 + 1] = -127.0
		x[384 + 2] = 126.99999
		x[384 + 3] = -126.99999
		x[384 + 4] = 0.49999997
		x[384 + 5] = -0.49999997

		n_blocks := k / block_size
		cpu_q := make([]i8, k)
		defer delete(cpu_q)
		cpu_blocks := make([]quant.Fitq_A8_Block, n_blocks)
		defer delete(cpu_blocks)
		quant.fitq_quantize_a8(x, cpu_q, cpu_blocks, block_size)

		want_q := make([]u32, k / 4)
		defer delete(want_q)
		for w in 0 ..< k / 4 {
			want_q[w] = (u32(u8(cpu_q[w * 4 + 0])) & 0xFF) |
				((u32(u8(cpu_q[w * 4 + 1])) & 0xFF) << 8) |
				((u32(u8(cpu_q[w * 4 + 2])) & 0xFF) << 16) |
				((u32(u8(cpu_q[w * 4 + 3])) & 0xFF) << 24)
		}

		x_buf, _ := create_buffer(&ctx, u64(k * size_of(f32)), .Device_Local)
		aq_buf, _ := create_buffer(&ctx, u64(k), .Device_Local)
		sc_buf, _ := create_buffer(&ctx, u64(n_blocks * size_of(f32)), .Device_Local)
		sum_buf, _ := create_buffer(&ctx, u64(n_blocks * size_of(i32)), .Device_Local)
		defer destroy_buffer(&ctx, &x_buf)
		defer destroy_buffer(&ctx, &aq_buf)
		defer destroy_buffer(&ctx, &sc_buf)
		defer destroy_buffer(&ctx, &sum_buf)
		upload_bytes(&ctx, &x_buf, mem.slice_to_bytes(x))

		cmd, cmd_err := cmd_begin(&ctx)
		testing.expectf(t, cmd_err == .None, "cmd_begin: %s", vk_error_string(cmd_err))
		q_err := cmd_fitq_quantize_a8(
			&cmd, &rt, fitq_full_range(&x_buf), fitq_full_range(&aq_buf),
			fitq_full_range(&sc_buf), fitq_full_range(&sum_buf), k, block_size,
		)
		testing.expectf(t, q_err == .None, "cmd_fitq_quantize_a8: %s", vk_error_string(q_err))
		testing.expectf(t, cmd_end_and_submit(&cmd) == .None, "submit failed")

		got_q := make([]u32, k / 4)
		defer delete(got_q)
		got_scales := make([]f32, n_blocks)
		defer delete(got_scales)
		got_sums := make([]i32, n_blocks)
		defer delete(got_sums)
		testing.expect(t, download_bytes(&ctx, &aq_buf, mem.slice_to_bytes(got_q)) == .None)
		testing.expect(t, download_bytes(&ctx, &sc_buf, mem.slice_to_bytes(got_scales)) == .None)
		testing.expect(t, download_bytes(&ctx, &sum_buf, mem.slice_to_bytes(got_sums)) == .None)

		q_mismatches := 0
		for w in 0 ..< k / 4 {
			if got_q[w] != want_q[w] {
				q_mismatches += 1
			}
		}
		testing.expectf(t, q_mismatches == 0, "k=%d: %d a_q words differ", k, q_mismatches)
		for b in 0 ..< n_blocks {
			testing.expectf(t, got_sums[b] == cpu_blocks[b].sum, "k=%d block %d sum: gpu=%d cpu=%d", k, b, got_sums[b], cpu_blocks[b].sum)
			tol := f32(1e-5) * (1.0 + math.abs(cpu_blocks[b].scale))
			testing.expectf(t, math.abs(got_scales[b] - cpu_blocks[b].scale) <= tol, "k=%d block %d scale: gpu=%e cpu=%e", k, b, got_scales[b], cpu_blocks[b].scale)
		}
	}
}

@(private)
run_fitq_linear_case :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	rt: ^Fitq_Runtime,
	code: quant.Fitq_Code,
	rot_in, rot_out: int,
	block_size: int = 128,
	k: int = 256,
) {
	n :: 128
	bs := quant.fitq_a8_effective_block_size(k, block_size)
	n_tiles := n / quant.FITQ_TILE_SIDE
	k_tiles := k / quant.FITQ_TILE_SIDE
	n_blocks := k / bs
	spec := quant.FITQ_SPECS[code]

	streams := make([]u32, k_tiles * n_tiles * spec.words_per_tile)
	defer delete(streams)
	seed := u32(0x13579BDF + int(code) * 101 + rot_in * 7 + rot_out * 13)
	for &w in streams {
		seed = seed * 1664525 + 1013904223
		w = seed
	}
	s_row := make([]f32, n)
	defer delete(s_row)
	for r in 0 ..< n {
		s_row[r] = 0.05 + f32((r * 5) % 17) * 0.01
	}
	x := make([]f32, k)
	defer delete(x)
	for i in 0 ..< k {
		x[i] = math.sin(f32(i) * 0.21) * 3.0
	}

	in_bits := make([]u32, (k + 31) / 32)
	out_bits := make([]u32, (n + 31) / 32)
	in_signs := make([]f32, k)
	out_signs := make([]f32, n)
	defer delete(in_bits)
	defer delete(out_bits)
	defer delete(in_signs)
	defer delete(out_signs)
	for &w, i in in_bits {
		w = u32(0xA5A50000 + i * 0x01010101)
	}
	for &w, i in out_bits {
		w = u32(0x5A5A0000 + i * 0x03030303)
	}
	if rot_in > 1 {
		fitq_runtime_test_signs(in_bits, in_signs)
	}
	if rot_out > 1 {
		fitq_runtime_test_signs(out_bits, out_signs)
	}

	mat := quant.Fitq_Matrix {
		code          = code,
		n             = n,
		k             = k,
		unit          = spec.default_unit,
		rot_in        = rot_in,
		rot_out       = rot_out,
		a8_block_size = block_size,
		streams       = streams,
		s_row         = s_row,
		sign_in       = in_bits,
		out_signs     = out_bits,
	}

	x_rot := make([]f32, k)
	defer delete(x_rot)
	a_q := make([]i8, k)
	defer delete(a_q)
	a_blocks := make([]quant.Fitq_A8_Block, n_blocks)
	defer delete(a_blocks)
	y_cpu := make([]f32, n)
	defer delete(y_cpu)
	y_rot := make([]f32, n)
	defer delete(y_rot)
	sign_scratch := make([]f32, max(k, n))
	defer delete(sign_scratch)
	cpu.fitq_gemv(&mat, x, y_cpu, x_rot, a_q, a_blocks, y_rot, sign_scratch)

	streams_buf, _ := create_buffer(ctx, u64(len(streams) * 4), .Device_Local)
	s_row_buf, _ := create_buffer(ctx, u64(len(s_row) * 4), .Device_Local)
	x_buf, _ := create_buffer(ctx, u64(k * 4), .Device_Local)
	scratch_rot_buf, _ := create_buffer(ctx, u64(k * 4), .Device_Local)
	aq_buf, _ := create_buffer(ctx, u64(k), .Device_Local)
	asc_buf, _ := create_buffer(ctx, u64(n_blocks * 4), .Device_Local)
	asum_buf, _ := create_buffer(ctx, u64(n_blocks * 4), .Device_Local)
	out_buf, _ := create_buffer(ctx, u64(n * 4), .Device_Local)
	scratch_out_buf, _ := create_buffer(ctx, u64(n * 4), .Device_Local)
	in_signs_buf, _ := create_buffer(ctx, u64(k * 4), .Device_Local)
	in_bits_buf, _ := create_buffer(ctx, u64(len(in_bits) * 4), .Device_Local)
	out_signs_buf, _ := create_buffer(ctx, u64(n * 4), .Device_Local)
	defer destroy_buffer(ctx, &streams_buf)
	defer destroy_buffer(ctx, &s_row_buf)
	defer destroy_buffer(ctx, &x_buf)
	defer destroy_buffer(ctx, &scratch_rot_buf)
	defer destroy_buffer(ctx, &aq_buf)
	defer destroy_buffer(ctx, &asc_buf)
	defer destroy_buffer(ctx, &asum_buf)
	defer destroy_buffer(ctx, &out_buf)
	defer destroy_buffer(ctx, &scratch_out_buf)
	defer destroy_buffer(ctx, &in_signs_buf)
	defer destroy_buffer(ctx, &in_bits_buf)
	defer destroy_buffer(ctx, &out_signs_buf)

	upload_bytes(ctx, &streams_buf, mem.slice_to_bytes(streams))
	upload_bytes(ctx, &s_row_buf, mem.slice_to_bytes(s_row))
	upload_bytes(ctx, &x_buf, mem.slice_to_bytes(x))
	if rot_in > 1 {
		upload_bytes(ctx, &in_signs_buf, mem.slice_to_bytes(in_signs))
		upload_bytes(ctx, &in_bits_buf, mem.slice_to_bytes(in_bits))
	}
	if rot_out > 1 {
		upload_bytes(ctx, &out_signs_buf, mem.slice_to_bytes(out_signs))
	}

	cmd, cmd_err := cmd_begin(ctx)
	testing.expectf(t, cmd_err == .None, "cmd_begin: %s", vk_error_string(cmd_err))
	in_signs_range := fitq_full_range(&in_signs_buf)
	if rot_in == 128 && bs == 128 {
		in_signs_range = fitq_full_range(&in_bits_buf)
	}
	err := cmd_fitq_linear(
		&cmd, rt, code,
		fitq_full_range(&streams_buf), fitq_full_range(&s_row_buf),
		in_signs_range, fitq_full_range(&in_signs_buf), fitq_full_range(&out_signs_buf),
		fitq_full_range(&x_buf), fitq_full_range(&scratch_rot_buf),
		fitq_full_range(&aq_buf), fitq_full_range(&asc_buf), fitq_full_range(&asum_buf),
		fitq_full_range(&out_buf), fitq_full_range(&scratch_out_buf),
		n, k, block_size, rot_in, rot_out, spec.default_unit, spec.centre,
	)
	testing.expectf(t, err == .None, "cmd_fitq_linear %s rot=%d/%d: %s", spec.name, rot_in, rot_out, vk_error_string(err))
	testing.expectf(t, cmd_end_and_submit(&cmd) == .None, "submit failed")

	y_gpu := make([]f32, n)
	defer delete(y_gpu)
	testing.expect(t, download_bytes(ctx, &out_buf, mem.slice_to_bytes(y_gpu)) == .None)
	for r in 0 ..< n {
		tol := f32(1e-4) * (1.0 + math.abs(y_cpu[r]))
		testing.expectf(t, math.abs(y_gpu[r] - y_cpu[r]) <= tol, "%s rot=%d/%d row %d: gpu=%e cpu=%e", spec.name, rot_in, rot_out, r, y_gpu[r], y_cpu[r])
	}
}

@(test)
test_fitq_linear_vk_parity :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)

	rt: Fitq_Runtime
	fitq_runtime_init(&rt, &ctx)
	defer fitq_runtime_destroy(&rt, &ctx)

	codes := [?]quant.Fitq_Code{.FQ0P5, .FQ1P75, .FQ2, .FQ2P5, .FQ3, .FQ3P5, .FQ4, .FQ5, .FQ6}
	for code in codes {
		run_fitq_linear_case(t, &ctx, &rt, code, 1, 1)
		run_fitq_linear_case(t, &ctx, &rt, code, 128, 128)
	}
}

@(test)
test_fitq_linear_non128_block_and_rot_vk :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)

	rt: Fitq_Runtime
	fitq_runtime_init(&rt, &ctx)
	defer fitq_runtime_destroy(&rt, &ctx)

	// Non-128 A8 blocks and non-128 rotations must use the generic rotate and quantize path.
	run_fitq_linear_case(t, &ctx, &rt, .FQ4, 64, 64, 64, 256)
	run_fitq_linear_case(t, &ctx, &rt, .FQ2P5, 128, 128, 64, 256)
	run_fitq_linear_case(t, &ctx, &rt, .FQ3, 16, 1, 32, 256)
	// Whole-token A8 over a non-power-of-two width.
	run_fitq_linear_case(t, &ctx, &rt, .FQ5, 128, 32, quant.FITQ_A8_WHOLE_TOKEN, 384)
	// Unrotated packed matrix runs in A16 with output rotation.
	run_fitq_linear_case(t, &ctx, &rt, .FQ6, 1, 64, 64, 256)
}

@(test)
test_fitq_row_i8_vk_parity :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)

	rt: Fitq_Runtime
	fitq_runtime_init(&rt, &ctx)
	defer fitq_runtime_destroy(&rt, &ctx)

	n :: 64
	k :: 256
	weights := make([]u8, n * k)
	defer delete(weights)
	seed := u32(0x2468ACE1)
	for &b in weights {
		seed = seed * 1664525 + 1013904223
		b = u8(seed >> 24)
	}
	weights[0] = 0
	weights[1] = 128
	weights[2] = 255

	s_row := make([]f32, n)
	defer delete(s_row)
	s_f16 := make([]u16, n)
	defer delete(s_f16)
	for r in 0 ..< n {
		s_row[r] = 0.01 + f32(r % 13) * 0.004
		s_f16[r] = quant.f32_to_f16(s_row[r])
	}
	x := make([]f32, k)
	defer delete(x)
	for i in 0 ..< k {
		x[i] = math.sin(f32(i) * 0.17) * 2.5
	}

	y_f32_cpu := make([]f32, n)
	defer delete(y_f32_cpu)
	y_f16_cpu := make([]f32, n)
	defer delete(y_f16_cpu)
	for r in 0 ..< n {
		acc: f32
		for c in 0 ..< k {
			acc += f32(i32(weights[r * k + c]) - 128) * x[c]
		}
		y_f32_cpu[r] = s_row[r] * acc
		y_f16_cpu[r] = quant.f16_to_f32(s_f16[r]) * acc
	}

	w_buf, _ := create_buffer(&ctx, u64(len(weights)), .Device_Local)
	srow_buf, _ := create_buffer(&ctx, u64(len(s_row) * 4), .Device_Local)
	sf16_buf, _ := create_buffer(&ctx, u64(len(s_f16) * 2), .Device_Local)
	x_buf, _ := create_buffer(&ctx, u64(k * 4), .Device_Local)
	out_buf, _ := create_buffer(&ctx, u64(n * 4), .Device_Local)
	defer destroy_buffer(&ctx, &w_buf)
	defer destroy_buffer(&ctx, &srow_buf)
	defer destroy_buffer(&ctx, &sf16_buf)
	defer destroy_buffer(&ctx, &x_buf)
	defer destroy_buffer(&ctx, &out_buf)
	upload_bytes(&ctx, &w_buf, mem.slice_to_bytes(weights))
	upload_bytes(&ctx, &srow_buf, mem.slice_to_bytes(s_row))
	upload_bytes(&ctx, &sf16_buf, mem.slice_to_bytes(s_f16))
	upload_bytes(&ctx, &x_buf, mem.slice_to_bytes(x))

	cmd, cmd_err := cmd_begin(&ctx)
	testing.expectf(t, cmd_err == .None, "cmd_begin: %s", vk_error_string(cmd_err))
	err := cmd_fitq_row_i8_gemv(
		&cmd, &rt, fitq_full_range(&w_buf), fitq_full_range(&srow_buf),
		fitq_full_range(&x_buf), fitq_full_range(&out_buf),
		n, k, 0, false,
	)
	testing.expectf(t, err == .None, "row_i8 F32 gemv: %s", vk_error_string(err))
	testing.expect(t, cmd_end_and_submit(&cmd) == .None)
	got := make([]f32, n)
	defer delete(got)
	testing.expect(t, download_bytes(&ctx, &out_buf, mem.slice_to_bytes(got)) == .None)
	for r in 0 ..< n {
		tol := f32(1e-4) * (1.0 + math.abs(y_f32_cpu[r]))
		testing.expectf(t, math.abs(got[r] - y_f32_cpu[r]) <= tol, "row_i8 F32 row %d: gpu=%e cpu=%e", r, got[r], y_f32_cpu[r])
	}

	cmd2, cmd2_err := cmd_begin(&ctx)
	testing.expectf(t, cmd2_err == .None, "cmd_begin: %s", vk_error_string(cmd2_err))
	err2 := cmd_fitq_row_i8_gemv(
		&cmd2, &rt, fitq_full_range(&w_buf), fitq_full_range(&sf16_buf),
		fitq_full_range(&x_buf), fitq_full_range(&out_buf),
		n, k, 0, true,
	)
	testing.expectf(t, err2 == .None, "row_i8 F16 gemv: %s", vk_error_string(err2))
	testing.expect(t, cmd_end_and_submit(&cmd2) == .None)
	testing.expect(t, download_bytes(&ctx, &out_buf, mem.slice_to_bytes(got)) == .None)
	for r in 0 ..< n {
		tol := f32(1e-4) * (1.0 + math.abs(y_f16_cpu[r]))
		testing.expectf(t, math.abs(got[r] - y_f16_cpu[r]) <= tol, "row_i8 F16 row %d: gpu=%e cpu=%e", r, got[r], y_f16_cpu[r])
	}
}

@(test)
test_fitq_plain8_rotated_vk_parity :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)

	rt: Fitq_Runtime
	fitq_runtime_init(&rt, &ctx)
	defer fitq_runtime_destroy(&rt, &ctx)

	n :: 128
	k :: 256
	weights := make([]u8, n * k)
	defer delete(weights)
	seed := u32(0x9E3779B9)
	for &b in weights {
		seed = seed * 1664525 + 1013904223
		b = u8(seed >> 24)
	}
	s_row := make([]f32, n)
	defer delete(s_row)
	for r in 0 ..< n {
		s_row[r] = 0.02 + f32((r * 3) % 11) * 0.005
	}
	x := make([]f32, k)
	defer delete(x)
	for i in 0 ..< k {
		x[i] = math.sin(f32(i) * 0.13) * 2.0
	}
	in_bits := make([]u32, (k + 31) / 32)
	out_bits := make([]u32, (n + 31) / 32)
	defer delete(in_bits)
	defer delete(out_bits)
	for &w, i in in_bits {
		w = u32(0x12340000 + i * 0x01010101)
	}
	for &w, i in out_bits {
		w = u32(0x56780000 + i * 0x03030303)
	}
	in_signs := make([]f32, k)
	out_signs := make([]f32, n)
	defer delete(in_signs)
	defer delete(out_signs)
	fitq_runtime_test_signs(in_bits, in_signs)
	fitq_runtime_test_signs(out_bits, out_signs)

	x_rot := make([]f32, k)
	defer delete(x_rot)
	sign_scratch := make([]f32, max(k, n))
	defer delete(sign_scratch)
	cpu.fitq_rotate_in(x_rot, x, k, 128, in_bits, sign_scratch)
	y_rot := make([]f32, n)
	defer delete(y_rot)
	for r in 0 ..< n {
		acc: f32
		for c in 0 ..< k {
			acc += f32(i32(weights[r * k + c]) - 128) * x_rot[c]
		}
		y_rot[r] = s_row[r] * acc
	}
	y_cpu := make([]f32, n)
	defer delete(y_cpu)
	cpu.fitq_unrotate_out(y_cpu, y_rot, n, 128, out_bits, sign_scratch)

	w_buf, _ := create_buffer(&ctx, u64(len(weights)), .Device_Local)
	srow_buf, _ := create_buffer(&ctx, u64(len(s_row) * 4), .Device_Local)
	x_buf, _ := create_buffer(&ctx, u64(k * 4), .Device_Local)
	scratch_rot_buf, _ := create_buffer(&ctx, u64(k * 4), .Device_Local)
	out_buf, _ := create_buffer(&ctx, u64(n * 4), .Device_Local)
	scratch_out_buf, _ := create_buffer(&ctx, u64(n * 4), .Device_Local)
	in_signs_buf, _ := create_buffer(&ctx, u64(k * 4), .Device_Local)
	out_signs_buf, _ := create_buffer(&ctx, u64(n * 4), .Device_Local)
	defer destroy_buffer(&ctx, &w_buf)
	defer destroy_buffer(&ctx, &srow_buf)
	defer destroy_buffer(&ctx, &x_buf)
	defer destroy_buffer(&ctx, &scratch_rot_buf)
	defer destroy_buffer(&ctx, &out_buf)
	defer destroy_buffer(&ctx, &scratch_out_buf)
	defer destroy_buffer(&ctx, &in_signs_buf)
	defer destroy_buffer(&ctx, &out_signs_buf)
	upload_bytes(&ctx, &w_buf, mem.slice_to_bytes(weights))
	upload_bytes(&ctx, &srow_buf, mem.slice_to_bytes(s_row))
	upload_bytes(&ctx, &x_buf, mem.slice_to_bytes(x))
	upload_bytes(&ctx, &in_signs_buf, mem.slice_to_bytes(in_signs))
	upload_bytes(&ctx, &out_signs_buf, mem.slice_to_bytes(out_signs))

	cmd, cmd_err := cmd_begin(&ctx)
	testing.expectf(t, cmd_err == .None, "cmd_begin: %s", vk_error_string(cmd_err))
	err := cmd_fitq_row_i8_linear(
		&cmd, &rt, fitq_full_range(&w_buf), fitq_full_range(&srow_buf),
		fitq_full_range(&in_signs_buf), fitq_full_range(&out_signs_buf),
		fitq_full_range(&x_buf), fitq_full_range(&scratch_rot_buf),
		fitq_full_range(&out_buf), fitq_full_range(&scratch_out_buf),
		n, k, 128, 128, false,
	)
	testing.expectf(t, err == .None, "cmd_fitq_row_i8_linear: %s", vk_error_string(err))
	testing.expectf(t, cmd_end_and_submit(&cmd) == .None, "submit failed")
	got := make([]f32, n)
	defer delete(got)
	testing.expect(t, download_bytes(&ctx, &out_buf, mem.slice_to_bytes(got)) == .None)
	for r in 0 ..< n {
		tol := f32(1e-4) * (1.0 + math.abs(y_cpu[r]))
		testing.expectf(t, math.abs(got[r] - y_cpu[r]) <= tol, "plain8 row %d: gpu=%e cpu=%e", r, got[r], y_cpu[r])
	}
}

@(private)
fitq_slab_layout :: proc(sizes: []u64, align: u64) -> (offsets: []u64, total: u64) {
	offsets = make([]u64, len(sizes))
	total = 0
	for size, i in sizes {
		total = (total + align - 1) / align * align
		offsets[i] = total
		total += size
	}
	total = (total + align - 1) / align * align
	return offsets, total
}

@(test)
test_fitq_grouped_gemv_and_linears_vk_parity :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)

	rt: Fitq_Runtime
	fitq_runtime_init(&rt, &ctx)
	defer fitq_runtime_destroy(&rt, &ctx)

	n :: 128
	k :: 256
	block_size :: 128
	n_blocks := k / block_size
	n_tiles := n / quant.FITQ_TILE_SIDE
	k_tiles := k / quant.FITQ_TILE_SIDE
	code :: quant.Fitq_Code.FQ2
	spec := quant.FITQ_SPECS[code]
	align := max(ctx.caps.min_storage_buffer_offset_alignment, u64(16))
	out_bytes := n * 4

	in_bits := make([]u32, (k + 31) / 32)
	defer delete(in_bits)
	in_signs := make([]f32, k)
	defer delete(in_signs)
	for &w, i in in_bits {
		w = u32(0xBEEF0000 + i * 0x05050505)
	}
	fitq_runtime_test_signs(in_bits, in_signs)

	streams_list: [3][]u32
	srow_list: [3][]f32
	y_cpu: [3][]f32
	defer {
		for ci in 0 ..< 3 {
			delete(streams_list[ci])
			delete(srow_list[ci])
			delete(y_cpu[ci])
		}
	}
	for ci in 0 ..< 3 {
		streams_list[ci] = make([]u32, k_tiles * n_tiles * spec.words_per_tile)
		seed := u32(0x11112222 + ci * 97)
		for &w in streams_list[ci] {
			seed = seed * 1664525 + 1013904223
			w = seed
		}
		srow_list[ci] = make([]f32, n)
		for &v, r in srow_list[ci] {
			v = 0.04 + f32((r * 7 + ci * 3) % 13) * 0.01
		}
		y_cpu[ci] = make([]f32, n)
	}

	x := make([]f32, k)
	defer delete(x)
	for i in 0 ..< k {
		x[i] = math.sin(f32(i) * 0.31) * 2.25
	}
	for ci in 0 ..< 3 {
		mat := quant.Fitq_Matrix {
			code          = code,
			n             = n,
			k             = k,
			unit          = spec.default_unit,
			rot_in        = 128,
			rot_out       = 1,
			a8_block_size = block_size,
			streams       = streams_list[ci],
			s_row         = srow_list[ci],
			sign_in       = in_bits,
		}
		x_rot := make([]f32, k)
		defer delete(x_rot)
		a_q := make([]i8, k)
		defer delete(a_q)
		a_blocks := make([]quant.Fitq_A8_Block, n_blocks)
		defer delete(a_blocks)
		sign_scratch := make([]f32, max(k, n))
		defer delete(sign_scratch)
		cpu.fitq_gemv(&mat, x, y_cpu[ci], x_rot, a_q, a_blocks, nil, sign_scratch)
	}

	// Part A: three GEMVs of the same code share one quantized activation.
	// Every real buffer range is a nonzero aligned window in one slab.
	parts_a := make([][]u8, 7 + 3 * 3)
	sizes_a := make([]u64, len(parts_a))
	defer delete(parts_a)
	defer delete(sizes_a)
	dummy := [1]u8{0}
	parts_a[0] = dummy[:]
	parts_a[1] = mem.slice_to_bytes(x)
	parts_a[2] = mem.slice_to_bytes(in_signs)
	parts_a[3] = make([]u8, k * 4)
	parts_a[4] = make([]u8, k)
	parts_a[5] = make([]u8, n_blocks * 4)
	parts_a[6] = make([]u8, n_blocks * 4)
	defer {
		delete(parts_a[3])
		delete(parts_a[4])
		delete(parts_a[5])
		delete(parts_a[6])
	}
	for ci in 0 ..< 3 {
		parts_a[7 + ci * 3 + 0] = mem.slice_to_bytes(streams_list[ci])
		parts_a[7 + ci * 3 + 1] = mem.slice_to_bytes(srow_list[ci])
		parts_a[7 + ci * 3 + 2] = make([]u8, out_bytes)
		defer delete(parts_a[7 + ci * 3 + 2])
	}
	for part, i in parts_a {
		sizes_a[i] = u64(len(part))
	}
	offsets_a, total_a := fitq_slab_layout(sizes_a[:], align)
	defer delete(offsets_a)
	slab_a := make([]u8, int(total_a))
	defer delete(slab_a)
	for part, i in parts_a {
		copy(slab_a[int(offsets_a[i]):], part)
	}
	slab_a_buf, _ := create_buffer(&ctx, total_a, .Device_Local)
	defer destroy_buffer(&ctx, &slab_a_buf)
	upload_bytes(&ctx, &slab_a_buf, slab_a)
	ranges_a := make([]Buffer_Range, len(parts_a))
	defer delete(ranges_a)
	for i in 0 ..< len(ranges_a) {
		ranges_a[i] = Buffer_Range{buffer = &slab_a_buf, offset = offsets_a[i], size = sizes_a[i]}
	}

	cmd, cmd_err := cmd_begin(&ctx)
	testing.expectf(t, cmd_err == .None, "cmd_begin: %s", vk_error_string(cmd_err))
	err := cmd_fitq_rotate_in(&cmd, &rt, ranges_a[1], ranges_a[3], ranges_a[2], k, 128)
	testing.expectf(t, err == .None, "rotate_in: %s", vk_error_string(err))
	bufs_a := [1]^Buffer{&slab_a_buf}
	cmd_barrier_compute_buffers(&cmd, bufs_a[:])
	err = cmd_fitq_quantize_a8(&cmd, &rt, ranges_a[3], ranges_a[4], ranges_a[5], ranges_a[6], k, block_size)
	testing.expectf(t, err == .None, "quantize_a8: %s", vk_error_string(err))
	cmd_barrier_compute_buffers(&cmd, bufs_a[:])
	for ci in 0 ..< 3 {
		err = cmd_fitq_gemv_a8(
			&cmd, &rt, code,
			ranges_a[7 + ci * 3 + 0], ranges_a[7 + ci * 3 + 1],
			ranges_a[4], ranges_a[5], ranges_a[6], ranges_a[7 + ci * 3 + 2],
			n, k, block_size, 0, spec.default_unit, spec.centre,
		)
		testing.expectf(t, err == .None, "grouped gemv %d: %s", ci, vk_error_string(err))
	}
	cmd_barrier_compute_buffers(&cmd, bufs_a[:])
	testing.expectf(t, cmd_end_and_submit(&cmd) == .None, "submit A failed")
	got_slab_a := make([]u8, int(total_a))
	defer delete(got_slab_a)
	testing.expect(t, download_bytes(&ctx, &slab_a_buf, got_slab_a) == .None)
	got_f32_a := slice.reinterpret([]f32, got_slab_a)
	for ci in 0 ..< 3 {
		out_word_off := int(offsets_a[7 + ci * 3 + 2] / 4)
		for r in 0 ..< n {
			want := y_cpu[ci][r]
			got := got_f32_a[out_word_off + r]
			tol := f32(1e-4) * (1.0 + math.abs(want))
			testing.expectf(t, math.abs(got - want) <= tol, "grouped gemv %d row %d: gpu=%e cpu=%e", ci, r, got, want)
		}
	}

	// Part B: two rotated linears with the same code run one after another.
	fields :: 11
	parts_b := make([][]u8, 1 + 2 * fields)
	sizes_b := make([]u64, len(parts_b))
	defer delete(parts_b)
	defer delete(sizes_b)
	parts_b[0] = dummy[:]
	x_b := [2][]f32{}
	in_b := [2][]f32{}
	in_bits_b := [2][]u32{}
	out_s_b := [2][]f32{}
	y_b_cpu := [2][]f32{}
	defer {
		for ci in 0 ..< 2 {
			delete(x_b[ci])
			delete(in_b[ci])
			delete(in_bits_b[ci])
			delete(out_s_b[ci])
			delete(y_b_cpu[ci])
		}
	}
	for ci in 0 ..< 2 {
		x_b[ci] = make([]f32, k)
		for &v, i in x_b[ci] {
			v = math.sin(f32(i + ci * 17) * 0.23) * 1.75
		}
		bits_in := make([]u32, (k + 31) / 32)
		bits_out := make([]u32, (n + 31) / 32)
		for &w, i in bits_in {
			w = u32(0x12340000 + i * 0x01010101 + ci * 0x55)
		}
		for &w, i in bits_out {
			w = u32(0x56780000 + i * 0x03030303 + ci * 0x77)
		}
		in_bits_b[ci] = bits_in
		in_b[ci] = make([]f32, k)
		out_s_b[ci] = make([]f32, n)
		fitq_runtime_test_signs(bits_in, in_b[ci])
		fitq_runtime_test_signs(bits_out, out_s_b[ci])
		y_b_cpu[ci] = make([]f32, n)
		mat := quant.Fitq_Matrix {
			code          = code,
			n             = n,
			k             = k,
			unit          = spec.default_unit,
			rot_in        = 128,
			rot_out       = 128,
			a8_block_size = block_size,
			streams       = streams_list[ci],
			s_row         = srow_list[ci],
			sign_in       = bits_in,
			out_signs     = bits_out,
		}
		x_rot := make([]f32, k)
		defer delete(x_rot)
		a_q := make([]i8, k)
		defer delete(a_q)
		a_blocks := make([]quant.Fitq_A8_Block, n_blocks)
		defer delete(a_blocks)
		y_rot := make([]f32, n)
		defer delete(y_rot)
		sign_scratch := make([]f32, max(k, n))
		defer delete(sign_scratch)
		cpu.fitq_gemv(&mat, x_b[ci], y_b_cpu[ci], x_rot, a_q, a_blocks, y_rot, sign_scratch)
		delete(bits_out)
		base := 1 + ci * fields
		parts_b[base + 0] = mem.slice_to_bytes(streams_list[ci])
		parts_b[base + 1] = mem.slice_to_bytes(srow_list[ci])
		parts_b[base + 2] = mem.slice_to_bytes(x_b[ci])
		parts_b[base + 3] = mem.slice_to_bytes(in_bits_b[ci])
		parts_b[base + 4] = mem.slice_to_bytes(out_s_b[ci])
		parts_b[base + 5] = make([]u8, out_bytes)
		parts_b[base + 6] = make([]u8, k * 4)
		parts_b[base + 7] = make([]u8, k)
		parts_b[base + 8] = make([]u8, n_blocks * 4)
		parts_b[base + 9] = make([]u8, n_blocks * 4)
		parts_b[base + 10] = make([]u8, out_bytes)
		defer {
			delete(parts_b[base + 5])
			delete(parts_b[base + 6])
			delete(parts_b[base + 7])
			delete(parts_b[base + 8])
			delete(parts_b[base + 9])
			delete(parts_b[base + 10])
		}
	}
	for part, i in parts_b {
		sizes_b[i] = u64(len(part))
	}
	offsets_b, total_b := fitq_slab_layout(sizes_b[:], align)
	defer delete(offsets_b)
	slab_b := make([]u8, int(total_b))
	defer delete(slab_b)
	for part, i in parts_b {
		copy(slab_b[int(offsets_b[i]):], part)
	}
	slab_b_buf, _ := create_buffer(&ctx, total_b, .Device_Local)
	defer destroy_buffer(&ctx, &slab_b_buf)
	upload_bytes(&ctx, &slab_b_buf, slab_b)
	ranges_b := make([]Buffer_Range, len(parts_b))
	defer delete(ranges_b)
	for i in 0 ..< len(ranges_b) {
		ranges_b[i] = Buffer_Range{buffer = &slab_b_buf, offset = offsets_b[i], size = sizes_b[i]}
	}

	cmd_b, cmd_b_err := cmd_begin(&ctx)
	testing.expectf(t, cmd_b_err == .None, "cmd_begin: %s", vk_error_string(cmd_b_err))
	for ci in 0 ..< 2 {
		base := 1 + ci * fields
		err = cmd_fitq_linear(
			&cmd_b, &rt, code,
			ranges_b[base + 0], ranges_b[base + 1], ranges_b[base + 3], ranges_b[base + 2], ranges_b[base + 4],
			ranges_b[base + 2], ranges_b[base + 6],
			ranges_b[base + 7], ranges_b[base + 8], ranges_b[base + 9],
			ranges_b[base + 5], ranges_b[base + 10],
			n, k, block_size, 128, 128, spec.default_unit, spec.centre,
		)
		testing.expectf(t, err == .None, "rotated linear %d: %s", ci, vk_error_string(err))
	}
	testing.expectf(t, cmd_end_and_submit(&cmd_b) == .None, "submit B failed")
	got_slab_b := make([]u8, int(total_b))
	defer delete(got_slab_b)
	testing.expect(t, download_bytes(&ctx, &slab_b_buf, got_slab_b) == .None)
	got_f32_b := slice.reinterpret([]f32, got_slab_b)
	for ci in 0 ..< 2 {
		out_word_off := int(offsets_b[1 + ci * fields + 5] / 4)
		for r in 0 ..< n {
			want := y_b_cpu[ci][r]
			got := got_f32_b[out_word_off + r]
			tol := f32(1e-4) * (1.0 + math.abs(want))
			testing.expectf(t, math.abs(got - want) <= tol, "rotated linear %d row %d: gpu=%e cpu=%e", ci, r, got, want)
		}
	}
}

@(test)
test_fitq_rotate_quantize_a8_rows_vk_parity :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)

	rt: Fitq_Runtime
	fitq_runtime_init(&rt, &ctx)
	defer fitq_runtime_destroy(&rt, &ctx)

	rows :: 2
	k :: 256
	block_size :: 128
	n_blocks := k / block_size
	x := make([]f32, rows * k)
	defer delete(x)
	for &v, i in x {
		v = math.sin(f32(i) * 0.19) * 2.75
	}
	sign_bits := make([]u32, (k + 31) / 32)
	defer delete(sign_bits)
	for &w, i in sign_bits {
		w = u32(0xCAFE0000 + i * 0x07070707)
	}

	x_buf, _ := create_buffer(&ctx, u64(len(x) * 4), .Device_Local)
	signs_buf, _ := create_buffer(&ctx, u64(len(sign_bits) * 4), .Device_Local)
	aq_buf, _ := create_buffer(&ctx, u64(rows * k), .Device_Local)
	asc_buf, _ := create_buffer(&ctx, u64(rows * n_blocks * 4), .Device_Local)
	asum_buf, _ := create_buffer(&ctx, u64(rows * n_blocks * 4), .Device_Local)
	defer destroy_buffer(&ctx, &x_buf)
	defer destroy_buffer(&ctx, &signs_buf)
	defer destroy_buffer(&ctx, &aq_buf)
	defer destroy_buffer(&ctx, &asc_buf)
	defer destroy_buffer(&ctx, &asum_buf)
	upload_bytes(&ctx, &x_buf, mem.slice_to_bytes(x))
	upload_bytes(&ctx, &signs_buf, mem.slice_to_bytes(sign_bits))

	cmd, cmd_err := cmd_begin(&ctx)
	testing.expectf(t, cmd_err == .None, "cmd_begin: %s", vk_error_string(cmd_err))
	err := cmd_fitq_rotate_quantize_a8(
		&cmd, &rt, fitq_full_range(&x_buf), fitq_full_range(&signs_buf),
		fitq_full_range(&aq_buf), fitq_full_range(&asc_buf), fitq_full_range(&asum_buf),
		k, rows,
	)
	testing.expectf(t, err == .None, "fused rotate+quantize: %s", vk_error_string(err))
	testing.expect(t, cmd_end_and_submit(&cmd) == .None)
	got_q := make([]u32, rows * k / 4)
	defer delete(got_q)
	got_scales := make([]f32, rows * n_blocks)
	defer delete(got_scales)
	got_sums := make([]i32, rows * n_blocks)
	defer delete(got_sums)
	testing.expect(t, download_bytes(&ctx, &aq_buf, mem.slice_to_bytes(got_q)) == .None)
	testing.expect(t, download_bytes(&ctx, &asc_buf, mem.slice_to_bytes(got_scales)) == .None)
	testing.expect(t, download_bytes(&ctx, &asum_buf, mem.slice_to_bytes(got_sums)) == .None)

	x_rot := make([]f32, k)
	defer delete(x_rot)
	cpu_q := make([]i8, k)
	defer delete(cpu_q)
	cpu_blocks := make([]quant.Fitq_A8_Block, n_blocks)
	defer delete(cpu_blocks)
	scratch := make([]f32, k)
	defer delete(scratch)
	for row in 0 ..< rows {
		cpu.fitq_rotate_in(x_rot, x[row * k:(row + 1) * k], k, 128, sign_bits, scratch)
		quant.fitq_quantize_a8(x_rot, cpu_q, cpu_blocks, block_size)
		for w in 0 ..< k / 4 {
			want := (u32(u8(cpu_q[w * 4 + 0])) & 0xFF) |
				((u32(u8(cpu_q[w * 4 + 1])) & 0xFF) << 8) |
				((u32(u8(cpu_q[w * 4 + 2])) & 0xFF) << 16) |
				((u32(u8(cpu_q[w * 4 + 3])) & 0xFF) << 24)
			got := got_q[row * (k / 4) + w]
			testing.expectf(t, got == want, "fused row %d word %d: gpu=%08x cpu=%08x", row, w, got, want)
		}
		for b in 0 ..< n_blocks {
			idx := row * n_blocks + b
			testing.expectf(t, got_sums[idx] == cpu_blocks[b].sum, "fused row %d block %d sum: gpu=%d cpu=%d", row, b, got_sums[idx], cpu_blocks[b].sum)
			tol := f32(1e-5) * (1.0 + math.abs(cpu_blocks[b].scale))
			testing.expectf(t, math.abs(got_scales[idx] - cpu_blocks[b].scale) <= tol, "fused row %d block %d scale: gpu=%e cpu=%e", row, b, got_scales[idx], cpu_blocks[b].scale)
		}
	}
}

@(test)
test_fitq_plain8_small_vk_parity :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)
	if !ctx.caps.push_descriptor || ctx.cmd_push_descriptor_set == nil {
		return
	}

	plain8_pipe, p_err := create_fitq_plain8_multi_pipeline(&ctx)
	testing.expectf(t, p_err == .None, "plain8 pipeline: %s", vk_error_string(p_err))
	if p_err != .None {
		return
	}
	defer destroy_compute_pipeline(&ctx, &plain8_pipe)

	small_pipe, s_err := create_fitq_plain8_small_pipeline(&ctx)
	testing.expectf(t, s_err == .None, "plain8 small pipeline: %s", vk_error_string(s_err))
	if s_err != .None {
		return
	}
	defer destroy_compute_pipeline(&ctx, &small_pipe)

	out_off :: 7
	shapes := [3][3]int{
		{128, 256, 1},
		{132, 384, 3},
		{256, 512, 4},
	}
	for shape in shapes {
		n, k, tokens := shape[0], shape[1], shape[2]
		weights := make([]u8, n * k)
		scales := make([]f32, n)
		x := make([]f32, tokens * k)
		ref := make([]f32, tokens * n)
		got := make([]f32, out_off + tokens * n)
		defer delete(weights)
		defer delete(scales)
		defer delete(x)
		defer delete(ref)
		defer delete(got)

		state := u32(0x7F4A7C15 + n * 17 + k + tokens)
		for &w in weights {
			state = state * 1664525 + 1013904223
			w = u8((state >> 24) & 0xFF)
		}
		for &s, i in scales {
			s = 0.015 + f32((i * 5) % 11) * 0.004
		}
		for &v, i in x {
			v = math.sin(f32(i) * 0.19) * 0.75 + math.cos(f32(i) * 0.07) * 0.25
		}
		for tok in 0 ..< tokens {
			for row in 0 ..< n {
				acc: f32 = 0.0
				wbase := row * k
				xbase := tok * k
				for col in 0 ..< k {
					acc += (f32(weights[wbase + col]) - 128.0) * x[xbase + col]
				}
				ref[tok * n + row] = scales[row] * acc
			}
		}

		w_buf, _ := create_buffer(&ctx, u64(len(weights)), .Device_Local)
		s_buf, _ := create_buffer(&ctx, u64(len(scales) * 4), .Device_Local)
		x_buf, _ := create_buffer(&ctx, u64(len(x) * 4), .Device_Local)
		o_buf, _ := create_buffer(&ctx, u64(len(got) * 4), .Device_Local)
		defer destroy_buffer(&ctx, &w_buf)
		defer destroy_buffer(&ctx, &s_buf)
		defer destroy_buffer(&ctx, &x_buf)
		defer destroy_buffer(&ctx, &o_buf)
		testing.expect(t, upload_bytes(&ctx, &w_buf, weights) == .None)
		testing.expect(t, upload_bytes(&ctx, &s_buf, slice.reinterpret([]u8, scales)) == .None)
		testing.expect(t, upload_bytes(&ctx, &x_buf, slice.reinterpret([]u8, x)) == .None)
		testing.expect(t, upload_bytes(&ctx, &o_buf, slice.reinterpret([]u8, got)) == .None)

		cmd, cmd_err := cmd_begin(&ctx)
		testing.expect(t, cmd_err == .None)
		d_err := cmd_fitq_plain8_multi(
			&cmd, &plain8_pipe,
			Buffer_Range{buffer = &w_buf, size = u64(len(weights))},
			Buffer_Range{buffer = &s_buf, size = u64(len(scales) * 4)},
			Buffer_Range{buffer = &x_buf, size = u64(len(x) * 4)},
			Buffer_Range{buffer = &o_buf, size = u64(len(got) * 4)},
			n, k, tokens, out_off, &small_pipe,
		)
		testing.expectf(t, d_err == .None, "plain8 small %dx%d t=%d: %s", n, k, tokens, vk_error_string(d_err))
		testing.expect(t, cmd_end_and_submit(&cmd) == .None)
		testing.expect(t, download_bytes(&ctx, &o_buf, slice.reinterpret([]u8, got)) == .None)
		for prefix in got[:out_off] {
			testing.expectf(t, prefix == 0.0, "plain8 small wrote prefix before out_offset")
		}
		for v, i in ref {
			e := math.abs(got[out_off + i] - v)
			tol := f32(2e-3) * (1.0 + math.abs(v))
			testing.expectf(t, e <= tol, "plain8 small %dx%d t=%d idx=%d: gpu=%f cpu=%f", n, k, tokens, i, got[out_off + i], v)
			if e > tol {
				break
			}
		}
	}
}

@(test)
test_fitq_unrotate_grouped_vk_parity :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)
	if !ctx.caps.push_descriptor || ctx.cmd_push_descriptor_set == nil {
		return
	}

	unrot_pipe, u_err := create_fitq_unrotate_m_pipeline(&ctx)
	testing.expectf(t, u_err == .None, "unrotate_m pipeline: %s", vk_error_string(u_err))
	if u_err != .None {
		return
	}
	defer destroy_compute_pipeline(&ctx, &unrot_pipe)

	grouped_pipe, g_err := create_fitq_unrotate_grouped_pipeline(&ctx)
	testing.expectf(t, g_err == .None, "unrotate_grouped pipeline: %s", vk_error_string(g_err))
	if g_err != .None {
		return
	}
	defer destroy_compute_pipeline(&ctx, &grouped_pipe)

	width :: 256
	total_in_rows :: 14
	total_out_rows :: 9
	sign_rows :: 6
	sign_words_per_row :: width / 32

	groups := [3]Fitq_Unrotate_Group{
		{in_row = 0, out_row = 3, sign_row = 5, end_row = 2},
		{in_row = 5, out_row = 0, sign_row = 1, end_row = 5},
		{in_row = 10, out_row = 5, sign_row = 3, end_row = 9},
	}

	input := make([]f32, total_in_rows * width)
	signs := make([]u32, sign_rows * sign_words_per_row)
	got_grouped := make([]f32, total_out_rows * width)
	got_single := make([]f32, total_out_rows * width)
	defer delete(input)
	defer delete(signs)
	defer delete(got_grouped)
	defer delete(got_single)

	for &v, i in input {
		v = math.sin(f32(i) * 0.17) * 2.5 + math.cos(f32(i) * 0.09) * 0.75
	}
	seed := u32(0x41B2C3D4)
	for &w in signs {
		seed = seed * 1664525 + 1013904223
		w = seed
	}

	in_buf, _ := create_buffer(&ctx, u64(len(input) * size_of(f32)), .Device_Local)
	s_buf, _ := create_buffer(&ctx, u64(len(signs) * size_of(u32)), .Device_Local)
	og_buf, _ := create_buffer(&ctx, u64(len(got_grouped) * size_of(f32)), .Device_Local)
	os_buf, _ := create_buffer(&ctx, u64(len(got_single) * size_of(f32)), .Device_Local)
	gr_buf, _ := create_buffer(&ctx, u64(len(groups) * size_of(Fitq_Unrotate_Group)), .Device_Local)
	defer destroy_buffer(&ctx, &in_buf)
	defer destroy_buffer(&ctx, &s_buf)
	defer destroy_buffer(&ctx, &og_buf)
	defer destroy_buffer(&ctx, &os_buf)
	defer destroy_buffer(&ctx, &gr_buf)

	testing.expect(t, upload_bytes(&ctx, &in_buf, mem.slice_to_bytes(input)) == .None)
	testing.expect(t, upload_bytes(&ctx, &s_buf, mem.slice_to_bytes(signs)) == .None)
	testing.expect(t, upload_bytes(&ctx, &gr_buf, mem.slice_to_bytes(groups[:])) == .None)

	cmd, cmd_err := cmd_begin(&ctx)
	testing.expect(t, cmd_err == .None)
	testing.expect(t, cmd_fitq_unrotate_grouped(
		&cmd, &grouped_pipe,
		fitq_full_range(&in_buf), fitq_full_range(&s_buf),
		fitq_full_range(&og_buf), fitq_full_range(&gr_buf),
		width, total_out_rows, len(groups),
	) == .None)
	prev_end: u32 = 0
	row_bytes := u64(width * size_of(f32))
	sign_bytes := u64(sign_words_per_row * size_of(u32))
	for g in groups {
		count := int(g.end_row - prev_end)
		prev_end = g.end_row
		testing.expect(t, cmd_fitq_unrotate_m(
			&cmd, &unrot_pipe,
			Buffer_Range{buffer = &in_buf, offset = u64(g.in_row) * row_bytes, size = u64(count) * row_bytes},
			Buffer_Range{buffer = &s_buf, offset = u64(g.sign_row) * sign_bytes, size = sign_bytes},
			Buffer_Range{buffer = &os_buf, offset = u64(g.out_row) * row_bytes, size = u64(count) * row_bytes},
			width, count,
		) == .None)
	}
	testing.expect(t, cmd_end_and_submit(&cmd) == .None)
	testing.expect(t, download_bytes(&ctx, &og_buf, mem.slice_to_bytes(got_grouped)) == .None)
	testing.expect(t, download_bytes(&ctx, &os_buf, mem.slice_to_bytes(got_single)) == .None)

	for i in 0 ..< len(got_single) {
		tol := f32(1e-5) * (1.0 + math.abs(got_single[i]))
		testing.expectf(t, math.abs(got_grouped[i] - got_single[i]) <= tol, "grouped unrotate idx=%d: got=%e want=%e", i, got_grouped[i], got_single[i])
	}
}
