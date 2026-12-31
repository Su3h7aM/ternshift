package model

import "core:math"
import "core:slice"
import "core:testing"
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
	bs :: 128
	rows :: 5
	code :: quant.Fitq_Code.FQ3
	spec := quant.FITQ_SPECS[code]

	n_tiles := n / quant.FITQ_TILE_SIDE
	k_tiles := k / quant.FITQ_TILE_SIDE
	streams := make([]u32, k_tiles * n_tiles * spec.words_per_tile)
	s_row := make([]f32, n)
	in_bits := make([]u32, k / 32)
	out_bits := make([]u32, n / 32)
	out_f32 := make([]f32, n)
	x := make([]f32, rows * k)
	got_batch := make([]f32, rows * n)
	got_single := make([]f32, rows * n)
	defer delete(streams)
	defer delete(s_row)
	defer delete(in_bits)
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
	for &s, i in s_row {
		s = 0.04 + f32((i * 3) % 11) * 0.008
	}
	for &w, i in in_bits {
		w = u32(0x13572468) ~ (u32(i) * 0x09080706)
	}
	for &w, i in out_bits {
		w = u32(0x24681357) ~ (u32(i) * 0x05040302)
	}
	for i in 0 ..< n {
		bit := (out_bits[i >> 5] >> u32(i & 31)) & 1
		out_f32[i] = -1.0 if bit != 0 else 1.0
	}
	for &v, i in x {
		v = math.sin(f32(i) * 0.11) * 0.8 + math.cos(f32(i) * 0.07) * 0.4
	}

	w_buf, _ := vk.create_buffer(&ctx, u64(len(streams) * 4), .Device_Local)
	s_buf, _ := vk.create_buffer(&ctx, u64(len(s_row) * 4), .Device_Local)
	in_b_buf, _ := vk.create_buffer(&ctx, u64(len(in_bits) * 4), .Device_Local)
	out_b_buf, _ := vk.create_buffer(&ctx, u64(len(out_bits) * 4), .Device_Local)
	out_f_buf, _ := vk.create_buffer(&ctx, u64(len(out_f32) * 4), .Device_Local)
	x_buf, _ := vk.create_buffer(&ctx, u64(len(x) * 4), .Device_Local)
	batch_out, _ := vk.create_buffer(&ctx, u64(len(got_batch) * 4), .Device_Local)
	single_out, _ := vk.create_buffer(&ctx, u64(len(got_single) * 4), .Device_Local)
	defer vk.destroy_buffer(&ctx, &w_buf)
	defer vk.destroy_buffer(&ctx, &s_buf)
	defer vk.destroy_buffer(&ctx, &in_b_buf)
	defer vk.destroy_buffer(&ctx, &out_b_buf)
	defer vk.destroy_buffer(&ctx, &out_f_buf)
	defer vk.destroy_buffer(&ctx, &x_buf)
	defer vk.destroy_buffer(&ctx, &batch_out)
	defer vk.destroy_buffer(&ctx, &single_out)

	testing.expect(t, vk.upload_bytes(&ctx, &w_buf, slice.reinterpret([]u8, streams)) == .None)
	testing.expect(t, vk.upload_bytes(&ctx, &s_buf, slice.reinterpret([]u8, s_row)) == .None)
	testing.expect(t, vk.upload_bytes(&ctx, &in_b_buf, slice.reinterpret([]u8, in_bits)) == .None)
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
	fv.y_buf, _ = vk.create_buffer(&ctx, u64(n * 4), .Device_Local)
	defer vk.destroy_buffer(&ctx, &fv.a_q_buf)
	defer vk.destroy_buffer(&ctx, &fv.a_scales_buf)
	defer vk.destroy_buffer(&ctx, &fv.a_sums_buf)
	defer vk.destroy_buffer(&ctx, &fv.y_buf)

	fb := new(Qwen4_Vk_Fitq_Batch)
	fb.allocator = context.allocator
	defer qwen4_vk_fitq_batch_destroy(&ctx, fb)

	ref := Qwen4_Vk_Fitq_Ref{
		kind             = .Packed,
		code             = code,
		n                = n,
		k                = k,
		unit             = spec.default_unit,
		rot_in           = 128,
		rot_out          = 128,
		weights_range    = vk.Buffer_Range{buffer = &w_buf, size = u64(len(streams) * 4)},
		s_row_range      = vk.Buffer_Range{buffer = &s_buf, size = u64(len(s_row) * 4)},
		in_signs         = vk.Buffer_Range{buffer = &in_b_buf, size = u64(len(in_bits) * 4)},
		out_signs        = vk.Buffer_Range{buffer = &out_f_buf, size = u64(len(out_f32) * 4)},
		in_signs_packed  = vk.Buffer_Range{buffer = &in_b_buf, size = u64(len(in_bits) * 4)},
		out_signs_packed = vk.Buffer_Range{buffer = &out_b_buf, size = u64(len(out_bits) * 4)},
	}

	cmd, cmd_err := vk.cmd_begin(&ctx)
	testing.expect(t, cmd_err == .None)
	err_b := qwen4_vk_fitq_batch_project_rows(
		&ctx, &cmd, &fv.rt, fb, ref,
		vk.Buffer_Range{buffer = &x_buf, size = u64(len(x) * 4)},
		vk.Buffer_Range{buffer = &batch_out, size = u64(len(got_batch) * 4)},
		rows, bs,
	)
	testing.expectf(t, err_b == .None, "batch project: %v", err_b)
	for r in 0 ..< rows {
		err_s := qwen4_vk_fitq_record_dense_proj(
			&cmd, &fv, ref,
			&x_buf, u64(r * k * size_of(f32)),
			&single_out, u64(r * n * size_of(f32)),
		)
		testing.expectf(t, err_s == .None, "single project row %d: %v", r, err_s)
		vk.cmd_barrier_compute_buffers(&cmd, {&fv.a_q_buf, &fv.a_scales_buf, &fv.a_sums_buf, &fv.y_buf})
	}
	testing.expect(t, vk.cmd_end_and_submit(&cmd) == .None)
	testing.expect(t, vk.download_bytes(&ctx, &batch_out, slice.reinterpret([]u8, got_batch)) == .None)
	testing.expect(t, vk.download_bytes(&ctx, &single_out, slice.reinterpret([]u8, got_single)) == .None)

	for v, i in got_single {
		tol := f32(2e-3) * (1.0 + math.abs(v))
		testing.expectf(t, math.abs(got_batch[i] - v) <= tol,
			"packed idx %d: batch=%f single=%f", i, got_batch[i], v)
	}
}
