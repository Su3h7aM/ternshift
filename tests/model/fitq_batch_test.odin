package model

import "core:math"
import "core:slice"
import "core:testing"
import cpu "../cpu"
import quant "../quant"
import vk "../vk"

@(test)
test_fitq_batch_project_rows_matches_single :: proc(t: ^testing.T) {
	ctx: vk.Compute_Context
	if vk.vk_init(&ctx) != .None {
		return
	}
	defer vk.vk_destroy(&ctx)
	if !ctx.caps.push_descriptor || ctx.cmd_push_descriptor_set == nil {
		return
	}

	n :: 128
	k :: 256
	n_big :: 256
	bs :: 128
	max_rows :: 20
	out_off :: 16
	code :: quant.Fitq_Code.FQ3
	spec := quant.FITQ_SPECS[code]

	n_tiles := n / quant.FITQ_TILE_SIDE
	k_tiles := k / quant.FITQ_TILE_SIDE
	streams := make([]u32, k_tiles * n_tiles * spec.words_per_tile)
	streams_big := make([]u32, k_tiles * (n_big / quant.FITQ_TILE_SIDE) * spec.words_per_tile)
	p8_weights := make([]u8, n * k)
	s_row := make([]f32, n_big)
	in_bits := make([]u32, k / 32)
	in_f32 := make([]f32, k)
	out_bits := make([]u32, n_big / 32)
	out_f32 := make([]f32, n_big)
	x := make([]f32, max_rows * k)
	got_batch := make([]f32, out_off + max_rows * n_big)
	got_single := make([]f32, max_rows * n_big)
	defer delete(streams)
	defer delete(streams_big)
	defer delete(p8_weights)
	defer delete(s_row)
	defer delete(in_bits)
	defer delete(in_f32)
	defer delete(out_bits)
	defer delete(out_f32)
	defer delete(x)
	defer delete(got_batch)
	defer delete(got_single)

	state: u32 = 0x51F7A23B
	for &w in streams {
		state = state * 1664525 + 1013904223
		w = state
	}
	for &w in streams_big {
		state = state * 1664525 + 1013904223
		w = state
	}
	for &w in p8_weights {
		state = state * 1664525 + 1013904223
		w = u8((state >> 24) & 0xFF)
	}
	for &s, i in s_row {
		s = 0.04 + f32((i * 3) % 11) * 0.008
	}
	for &w, i in in_bits {
		w = u32(0x13572468) ~ (u32(i) * 0x09080706)
	}
	for i in 0 ..< k {
		bit := (in_bits[i >> 5] >> u32(i & 31)) & 1
		in_f32[i] = -1.0 if bit != 0 else 1.0
	}
	for &w, i in out_bits {
		w = u32(0x24681357) ~ (u32(i) * 0x05040302)
	}
	for i in 0 ..< n_big {
		bit := (out_bits[i >> 5] >> u32(i & 31)) & 1
		out_f32[i] = -1.0 if bit != 0 else 1.0
	}
	for &v, i in x {
		v = math.sin(f32(i) * 0.11) * 0.8 + math.cos(f32(i) * 0.07) * 0.4
	}

	w_buf, _ := vk.create_buffer(&ctx, u64(len(streams) * 4), .Device_Local)
	wb_buf, _ := vk.create_buffer(&ctx, u64(len(streams_big) * 4), .Device_Local)
	p8_buf, _ := vk.create_buffer(&ctx, u64(len(p8_weights)), .Device_Local)
	s_buf, _ := vk.create_buffer(&ctx, u64(len(s_row) * 4), .Device_Local)
	in_b_buf, _ := vk.create_buffer(&ctx, u64(len(in_bits) * 4), .Device_Local)
	in_f_buf, _ := vk.create_buffer(&ctx, u64(len(in_f32) * 4), .Device_Local)
	out_b_buf, _ := vk.create_buffer(&ctx, u64(len(out_bits) * 4), .Device_Local)
	out_f_buf, _ := vk.create_buffer(&ctx, u64(len(out_f32) * 4), .Device_Local)
	x_buf, _ := vk.create_buffer(&ctx, u64(len(x) * 4), .Device_Local)
	batch_out, _ := vk.create_buffer(&ctx, u64(len(got_batch) * 4), .Device_Local)
	single_out, _ := vk.create_buffer(&ctx, u64(len(got_single) * 4), .Device_Local)
	defer vk.destroy_buffer(&ctx, &w_buf)
	defer vk.destroy_buffer(&ctx, &wb_buf)
	defer vk.destroy_buffer(&ctx, &p8_buf)
	defer vk.destroy_buffer(&ctx, &s_buf)
	defer vk.destroy_buffer(&ctx, &in_b_buf)
	defer vk.destroy_buffer(&ctx, &in_f_buf)
	defer vk.destroy_buffer(&ctx, &out_b_buf)
	defer vk.destroy_buffer(&ctx, &out_f_buf)
	defer vk.destroy_buffer(&ctx, &x_buf)
	defer vk.destroy_buffer(&ctx, &batch_out)
	defer vk.destroy_buffer(&ctx, &single_out)

	testing.expect(t, vk.upload_bytes(&ctx, &w_buf, slice.reinterpret([]u8, streams)) == .None)
	testing.expect(t, vk.upload_bytes(&ctx, &wb_buf, slice.reinterpret([]u8, streams_big)) == .None)
	testing.expect(t, vk.upload_bytes(&ctx, &p8_buf, p8_weights) == .None)
	testing.expect(t, vk.upload_bytes(&ctx, &s_buf, slice.reinterpret([]u8, s_row)) == .None)
	testing.expect(t, vk.upload_bytes(&ctx, &in_b_buf, slice.reinterpret([]u8, in_bits)) == .None)
	testing.expect(t, vk.upload_bytes(&ctx, &in_f_buf, slice.reinterpret([]u8, in_f32)) == .None)
	testing.expect(t, vk.upload_bytes(&ctx, &out_b_buf, slice.reinterpret([]u8, out_bits)) == .None)
	testing.expect(t, vk.upload_bytes(&ctx, &out_f_buf, slice.reinterpret([]u8, out_f32)) == .None)
	testing.expect(t, vk.upload_bytes(&ctx, &x_buf, slice.reinterpret([]u8, x)) == .None)

	fv: Qwen4_Vk_Fitq
	fv.a8_block_size = bs
	vk.fitq_runtime_init(&fv.rt, &ctx)
	defer vk.fitq_runtime_destroy(&fv.rt, &ctx)
	fv.a_q_buf, _ = vk.create_buffer(&ctx, u64(k), .Device_Local)
	fv.a_scales_buf, _ = vk.create_buffer(&ctx, u64((k / bs) * 4), .Device_Local)
	fv.a_sums_buf, _ = vk.create_buffer(&ctx, u64((k / bs) * 4), .Device_Local)
	fv.rot_buf, _ = vk.create_buffer(&ctx, u64(k * 4), .Device_Local)
	fv.y_buf, _ = vk.create_buffer(&ctx, u64(n_big * 4), .Device_Local)
	defer vk.destroy_buffer(&ctx, &fv.a_q_buf)
	defer vk.destroy_buffer(&ctx, &fv.a_scales_buf)
	defer vk.destroy_buffer(&ctx, &fv.a_sums_buf)
	defer vk.destroy_buffer(&ctx, &fv.rot_buf)
	defer vk.destroy_buffer(&ctx, &fv.y_buf)

	fb := new(Qwen4_Vk_Fitq_Batch)
	fb.allocator = context.allocator
	defer qwen4_vk_fitq_batch_destroy(&ctx, fb)
	// Undersized check must fail before recording without reallocating.
	testing.expect(t, qwen4_vk_fitq_batch_alloc_scratch(&ctx, fb, max_rows, k, n_big) == .None)
	testing.expect(t, qwen4_vk_fitq_batch_check_scratch(fb, max_rows + 1, k, n_big) != .None)
	testing.expect(t, qwen4_vk_fitq_batch_check_scratch(fb, max_rows, k, n_big + 1) != .None)

	ref_small := Qwen4_Vk_Fitq_Ref{
		kind             = .Packed,
		code             = code,
		n                = n,
		k                = k,
		unit             = spec.default_unit,
		rot_in           = 128,
		rot_out          = 128,
		weights_range    = vk.Buffer_Range{buffer = &w_buf, size = u64(len(streams) * 4)},
		s_row_range      = vk.Buffer_Range{buffer = &s_buf, size = u64(n * 4)},
		in_signs         = vk.Buffer_Range{buffer = &in_b_buf, size = u64(len(in_bits) * 4)},
		out_signs        = vk.Buffer_Range{buffer = &out_f_buf, size = u64(n * 4)},
		in_signs_packed  = vk.Buffer_Range{buffer = &in_b_buf, size = u64(len(in_bits) * 4)},
		out_signs_packed = vk.Buffer_Range{buffer = &out_b_buf, size = u64((n / 32) * 4)},
	}
	ref_big := ref_small
	ref_big.n = n_big
	ref_big.weights_range = vk.Buffer_Range{buffer = &wb_buf, size = u64(len(streams_big) * 4)}
	ref_big.s_row_range = vk.Buffer_Range{buffer = &s_buf, size = u64(n_big * 4)}
	ref_big.out_signs = vk.Buffer_Range{buffer = &out_f_buf, size = u64(n_big * 4)}
	ref_big.out_signs_packed = vk.Buffer_Range{buffer = &out_b_buf, size = u64(len(out_bits) * 4)}

	ref_p8 := Qwen4_Vk_Fitq_Ref{
		kind             = .Plain8,
		n                = n,
		k                = k,
		rot_in           = 128,
		rot_out          = 128,
		weights_range    = vk.Buffer_Range{buffer = &p8_buf, size = u64(len(p8_weights))},
		s_row_range      = vk.Buffer_Range{buffer = &s_buf, size = u64(n * 4)},
		in_signs         = vk.Buffer_Range{buffer = &in_f_buf, size = u64(len(in_f32) * 4)},
		out_signs        = vk.Buffer_Range{buffer = &out_f_buf, size = u64(n * 4)},
		in_signs_packed  = vk.Buffer_Range{buffer = &in_b_buf, size = u64(len(in_bits) * 4)},
		out_signs_packed = vk.Buffer_Range{buffer = &out_b_buf, size = u64((n / 32) * 4)},
	}

	// Tier 8 (5 rows), tier 16 (12 rows), tier 64 (20 rows) + growing matrix in one command.
	for rows in ([?]int{5, 12, 20}) {
		cmd, cmd_err := vk.cmd_begin(&ctx)
		testing.expect(t, cmd_err == .None)
		xr := vk.Buffer_Range{buffer = &x_buf, size = u64(rows * k * 4)}
		br := vk.Buffer_Range{buffer = &batch_out, size = u64((out_off + rows * n_big) * 4)}
		testing.expect(t, qwen4_vk_fitq_batch_project_rows(&ctx, &cmd, &fv.rt, fb, ref_small, xr, br, rows, bs, out_off) == .None)
		vk.cmd_barrier_compute_buffers(&cmd, {&fb.a_q, &fb.a_scales, &fb.a_sums, &fb.rot, &fb.y})
		testing.expect(t, qwen4_vk_fitq_batch_project_rows(&ctx, &cmd, &fv.rt, fb, ref_big, xr, br, rows, bs, out_off) == .None)
		for r in 0 ..< rows {
			testing.expect(t, qwen4_vk_fitq_record_dense_proj(&cmd, qwen4_vk_fitq_projection_state(&fv), ref_big, &x_buf, u64(r * k * 4), &single_out, u64(r * n_big * 4)) == .None)
			vk.cmd_barrier_compute_buffers(&cmd, {&fv.a_q_buf, &fv.a_scales_buf, &fv.a_sums_buf, &fv.y_buf})
		}
		testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
		testing.expect(t, vk.download_bytes(&ctx, &batch_out, slice.reinterpret([]u8, got_batch)) == .None)
		testing.expect(t, vk.download_bytes(&ctx, &single_out, slice.reinterpret([]u8, got_single)) == .None)
		for i in 0 ..< rows * n_big {
			v := got_single[i]
			tol := f32(2e-3) * (1.0 + math.abs(v))
			testing.expectf(t, math.abs(got_batch[out_off+i] - v) <= tol,
				"tier rows=%d idx=%d: batch=%f single=%f", rows, i, got_batch[out_off+i], v)
		}
	}

	// Plain8 parity with non-zero out_offset and rot_in=rot_out=128.
	{
		rows :: 5
		cmd, cmd_err := vk.cmd_begin(&ctx)
		testing.expect(t, cmd_err == .None)
		xr := vk.Buffer_Range{buffer = &x_buf, size = u64(rows * k * 4)}
		br := vk.Buffer_Range{buffer = &batch_out, size = u64((out_off + rows * n) * 4)}
		testing.expect(t, qwen4_vk_fitq_batch_project_rows(&ctx, &cmd, &fv.rt, fb, ref_p8, xr, br, rows, bs, out_off) == .None)
		for r in 0 ..< rows {
			testing.expect(t, qwen4_vk_fitq_record_dense_proj(&cmd, qwen4_vk_fitq_projection_state(&fv), ref_p8, &x_buf, u64(r * k * 4), &single_out, u64(r * n * 4)) == .None)
			vk.cmd_barrier_compute_buffers(&cmd, {&fv.rot_buf, &fv.y_buf})
		}
		testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
		testing.expect(t, vk.download_bytes(&ctx, &batch_out, slice.reinterpret([]u8, got_batch)) == .None)
		testing.expect(t, vk.download_bytes(&ctx, &single_out, slice.reinterpret([]u8, got_single)) == .None)
		for i in 0 ..< rows * n {
			v := got_single[i]
			tol := f32(2e-3) * (1.0 + math.abs(v))
			testing.expectf(t, math.abs(got_batch[out_off+i] - v) <= tol,
				"plain8 idx=%d: batch=%f single=%f", i, got_batch[out_off+i], v)
		}
	}

	// V-head permutation at input (k=256 -> 2 blocks) and output (n_big=256 -> 2 blocks).
	{
		rows :: 5
		perm := Qwen4_Vk_Fitq_Perm{heads = 2, stride = 1, start = 0}
		cmd, cmd_err := vk.cmd_begin(&ctx)
		testing.expect(t, cmd_err == .None)
		xr := vk.Buffer_Range{buffer = &x_buf, size = u64(rows * k * 4)}
		br := vk.Buffer_Range{buffer = &batch_out, size = u64((out_off + rows * n_big) * 4)}
		testing.expect(t, qwen4_vk_fitq_batch_project_rows(&ctx, &cmd, &fv.rt, fb, ref_big, xr, br, rows, bs, out_off, 1.0, false, perm, perm) == .None)
		testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
		testing.expect(t, vk.download_bytes(&ctx, &batch_out, slice.reinterpret([]u8, got_batch)) == .None)
		// Sanity: output must be finite.
		for i in 0 ..< rows * n_big {
			testing.expect(t, !math.is_nan(got_batch[out_off+i]) && !math.is_inf(got_batch[out_off+i]))
		}
	}
}

@(test)
test_fitq_batch_project_rows_non128_and_a16 :: proc(t: ^testing.T) {
	ctx: vk.Compute_Context
	if vk.vk_init(&ctx) != .None {
		return
	}
	defer vk.vk_destroy(&ctx)
	if !ctx.caps.push_descriptor || ctx.cmd_push_descriptor_set == nil {
		return
	}

	n :: 128
	k :: 256
	rows :: 4
	code :: quant.Fitq_Code.FQ4
	spec := quant.FITQ_SPECS[code]

	cases := []struct {
		name:    string,
		rot_in:  int,
		rot_out: int,
		bs:      int,
		gap:     int, // values between the output rows
	}{
		{"rot64_bs64", 64, 64, 64, 0},
		{"rot128_bs64", 128, 128, 64, 0},
		{"rot128_bs16", 128, 1, 16, 0},
		{"rot1_a16", 1, 1, 128, 0},
		{"whole_token", 128, 32, quant.FITQ_A8_WHOLE_TOKEN, 0},
		{"whole_token_ro1", 128, 1, quant.FITQ_A8_WHOLE_TOKEN, 0},
		{"rot128_strided", 128, 128, 128, 64},
		{"whole_token_pow2", 128, 32, quant.FITQ_A8_WHOLE_TOKEN, 0},
	}
	for c in cases {
		eff_k := k
		if c.name == "whole_token" || c.name == "whole_token_ro1" {
			eff_k = 384
		}
		n_tiles := n / quant.FITQ_TILE_SIDE
		k_tiles := eff_k / quant.FITQ_TILE_SIDE
		streams := make([]u32, k_tiles * n_tiles * spec.words_per_tile)
		s_row := make([]f32, n)
		in_bits := make([]u32, (eff_k + 31) / 32)
		in_f32 := make([]f32, eff_k)
		out_bits := make([]u32, (n + 31) / 32)
		out_f32 := make([]f32, n)
		x := make([]f32, rows * eff_k)
		stride := n + c.gap
		got := make([]f32, rows * stride)
		want := make([]f32, rows * n)
		defer delete(streams)
		defer delete(s_row)
		defer delete(in_bits)
		defer delete(in_f32)
		defer delete(out_bits)
		defer delete(out_f32)
		defer delete(x)
		defer delete(got)
		defer delete(want)

		seed := u32(0x22334455 + c.rot_in * 7 + c.bs * 13)
		for &w in streams {
			seed = seed * 1664525 + 1013904223
			w = seed
		}
		for i in 0 ..< n {
			s_row[i] = 0.03 + f32(i % 11) * 0.004
		}
		for i in 0 ..< len(in_bits) {
			in_bits[i] = 0xA5A5_5A5A ~ u32(i * 0x01010101)
		}
		for i in 0 ..< eff_k {
			in_f32[i] = quant.fitq_sign_bit_to_f32(in_bits, i)
		}
		out_bits[0] = 0x12345678
		for i in 0 ..< n {
			out_f32[i] = quant.fitq_sign_bit_to_f32(out_bits, i)
		}
		for i in 0 ..< len(x) {
			x[i] = math.sin(f32(i) * 0.23) * 1.5
		}

		mat := quant.Fitq_Matrix{
			code = code, n = n, k = eff_k, unit = spec.default_unit,
			rot_in = c.rot_in, rot_out = c.rot_out, a8_block_size = c.bs,
			streams = streams, s_row = s_row, sign_in = in_bits, out_signs = out_bits,
		}
		bs_eff := quant.fitq_a8_effective_block_size(eff_k, c.bs)
		x_rot := make([]f32, eff_k)
		aq := make([]i8, eff_k)
		ab := make([]quant.Fitq_A8_Block, eff_k / bs_eff)
		y_rot := make([]f32, n)
		scratch := make([]f32, max(eff_k, n))
		testing.expect(t, quant.fitq_valid_matrix(&mat))
		for r in 0 ..< rows {
			cpu.fitq_gemv(&mat, x[r*eff_k:(r+1)*eff_k], want[r*n:(r+1)*n], x_rot, aq, ab, y_rot, scratch)
		}
		delete(x_rot)
		delete(aq)
		delete(ab)
		delete(y_rot)
		delete(scratch)

		w_buf, _ := vk.create_buffer(&ctx, u64(len(streams) * 4), .Device_Local)
		s_buf, _ := vk.create_buffer(&ctx, u64(len(s_row) * 4), .Device_Local)
		ib_buf, _ := vk.create_buffer(&ctx, u64(len(in_bits) * 4), .Device_Local)
		if_buf, _ := vk.create_buffer(&ctx, u64(len(in_f32) * 4), .Device_Local)
		ob_buf, _ := vk.create_buffer(&ctx, u64(len(out_bits) * 4), .Device_Local)
		of_buf, _ := vk.create_buffer(&ctx, u64(len(out_f32) * 4), .Device_Local)
		x_buf, _ := vk.create_buffer(&ctx, u64(len(x) * 4), .Device_Local)
		o_buf, _ := vk.create_buffer(&ctx, u64(len(got) * 4), .Device_Local)
		defer vk.destroy_buffer(&ctx, &w_buf)
		defer vk.destroy_buffer(&ctx, &s_buf)
		defer vk.destroy_buffer(&ctx, &ib_buf)
		defer vk.destroy_buffer(&ctx, &if_buf)
		defer vk.destroy_buffer(&ctx, &ob_buf)
		defer vk.destroy_buffer(&ctx, &of_buf)
		defer vk.destroy_buffer(&ctx, &x_buf)
		defer vk.destroy_buffer(&ctx, &o_buf)

		vk.upload_bytes(&ctx, &w_buf, slice.reinterpret([]u8, streams))
		vk.upload_bytes(&ctx, &s_buf, slice.reinterpret([]u8, s_row))
		vk.upload_bytes(&ctx, &ib_buf, slice.reinterpret([]u8, in_bits))
		vk.upload_bytes(&ctx, &if_buf, slice.reinterpret([]u8, in_f32))
		vk.upload_bytes(&ctx, &ob_buf, slice.reinterpret([]u8, out_bits))
		vk.upload_bytes(&ctx, &of_buf, slice.reinterpret([]u8, out_f32))
		vk.upload_bytes(&ctx, &x_buf, slice.reinterpret([]u8, x))

		rt: vk.Fitq_Runtime
		vk.fitq_runtime_init(&rt, &ctx)
		defer vk.fitq_runtime_destroy(&rt, &ctx)
		fb := new(Qwen4_Vk_Fitq_Batch, context.allocator)
		fb.allocator = context.allocator
		defer qwen4_vk_fitq_batch_destroy(&ctx, fb)
		testing.expect_value(t, qwen4_vk_fitq_batch_alloc_scratch(&ctx, fb, rows, eff_k, n), Qwen4_Vk_Hybrid_Error.None)

		ref := Qwen4_Vk_Fitq_Ref{
			kind = .Packed, code = code, n = n, k = eff_k, unit = spec.default_unit,
			rot_in = c.rot_in, rot_out = c.rot_out,
			weights_range = {buffer = &w_buf, size = u64(len(streams) * 4)},
			s_row_range = {buffer = &s_buf, size = u64(len(s_row) * 4)},
			in_signs = {buffer = &if_buf, size = u64(len(in_f32) * 4)},
			out_signs = {buffer = &of_buf, size = u64(len(out_f32) * 4)},
			in_signs_packed = {buffer = &ib_buf, size = u64(len(in_bits) * 4)},
			out_signs_packed = {buffer = &ob_buf, size = u64(len(out_bits) * 4)},
		}
		cmd, cmd_err := vk.cmd_begin(&ctx)
		testing.expect_value(t, cmd_err, vk.Vk_Error.None)
		err := qwen4_vk_fitq_batch_project_rows(
			&ctx, &cmd, &rt, fb, ref,
			{buffer = &x_buf, size = u64(len(x) * 4)},
			{buffer = &o_buf, size = u64(len(got) * 4)},
			rows, c.bs, out_stride = stride if c.gap > 0 else 0,
		)
		testing.expectf(t, err == .None, "%s project_rows err: %v", c.name, err)
		testing.expect_value(t, vk.cmd_end_and_submit(&cmd), vk.Vk_Error.None)
		testing.expect_value(t, vk.download_bytes(&ctx, &o_buf, slice.reinterpret([]u8, got)), vk.Vk_Error.None)
		for i in 0 ..< rows * n {
			tol := f32(3e-3) * (1.0 + math.abs(want[i]))
			if c.rot_in <= 1 {
				tol = f32(2e-4) * (1.0 + math.abs(want[i]))
			}
			value := got[i/n*stride + i%n]
			testing.expectf(t, math.abs(value - want[i]) <= tol, "%s elem %d: gpu=%f cpu=%f", c.name, i, value, want[i])
		}
	}
}

@(test)
test_fitq_batch_same_input_checks :: proc(t: ^testing.T) {
	b1: vk.Buffer
	b2: vk.Buffer
	base := Qwen4_Vk_Fitq_Ref{
		kind            = .Packed,
		k               = 256,
		rot_in          = 128,
		in_signs        = {buffer = &b1, size = 1024},
		in_signs_packed = {buffer = &b1, size = 32},
	}
	same_packed := base
	testing.expect(t, qwen4_vk_fitq_batch_same_input(&base, &same_packed))

	diff_kind := base
	diff_kind.kind = .Plain8
	testing.expect(t, !qwen4_vk_fitq_batch_same_input(&base, &diff_kind))

	p8_a := diff_kind
	p8_b := diff_kind
	testing.expect(t, qwen4_vk_fitq_batch_same_input(&p8_a, &p8_b))

	diff_packed_signs := base
	diff_packed_signs.in_signs_packed = {buffer = &b2, size = 32}
	testing.expect(t, !qwen4_vk_fitq_batch_same_input(&base, &diff_packed_signs))

	r64_a := base
	r64_a.rot_in = 64
	r64_b := r64_a
	testing.expect(t, qwen4_vk_fitq_batch_same_input(&r64_a, &r64_b))

	r64_diff := r64_a
	r64_diff.in_signs = {buffer = &b2, size = 1024}
	testing.expect(t, !qwen4_vk_fitq_batch_same_input(&r64_a, &r64_diff))
}
