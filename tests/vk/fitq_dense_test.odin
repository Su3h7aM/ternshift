package vk

import "core:math"
import "core:mem"
import "core:testing"
import "../cpu"
import "../quant"

FD_Matrix :: struct {
	mat:            quant.Fitq_Matrix,
	streams:        []u32,
	s_row:          []f32,
	in_bits:        []u32,
	out_bits:       []u32,
	streams_buf:    Buffer,
	s_row_buf:      Buffer,
	in_signs_buf:   Buffer,
	out_signs_buf:  Buffer,
}

fd_range :: proc(buffer: ^Buffer) -> Buffer_Range {
	return Buffer_Range{buffer = buffer}
}

fd_upload_words :: proc(ctx: ^Compute_Context, words: []u32) -> Buffer {
	buffer, _ := create_buffer(ctx, u64(len(words) * 4), .Device_Local)
	upload_bytes(ctx, &buffer, mem.slice_to_bytes(words))
	return buffer
}

fd_upload_f32 :: proc(ctx: ^Compute_Context, values: []f32) -> Buffer {
	buffer, _ := create_buffer(ctx, u64(len(values) * 4), .Device_Local)
	upload_bytes(ctx, &buffer, mem.slice_to_bytes(values))
	return buffer
}

fd_upload_bytes :: proc(ctx: ^Compute_Context, values: []u8) -> Buffer {
	buffer, _ := create_buffer(ctx, u64(len(values)), .Device_Local)
	upload_bytes(ctx, &buffer, values)
	return buffer
}

fd_alloc :: proc(ctx: ^Compute_Context, bytes: int) -> Buffer {
	buffer, _ := create_buffer(ctx, u64(bytes), .Device_Local)
	return buffer
}

fd_download_f32 :: proc(t: ^testing.T, ctx: ^Compute_Context, buffer: ^Buffer, n: int) -> []f32 {
	values := make([]f32, n)
	err := download_bytes(ctx, buffer, mem.slice_to_bytes(values))
	testing.expectf(t, err == .None, "download_bytes: %s", vk_error_string(err))
	return values
}

fd_fill :: proc(dst: []f32, seed: u32) {
	state := seed
	for &value in dst {
		state = state * 1664525 + 1013904223
		value = (f32(state >> 16) / 32768.0 - 1.0) * 0.75
	}
}

fd_bits :: proc(n, seed: int) -> []u32 {
	bits := make([]u32, max(1, (n + 31) / 32))
	state := u32(seed)
	for &word in bits {
		state = state * 1664525 + 1013904223
		word = state
	}
	return bits
}

fd_in_bits :: proc(k: int) -> []u32 {
	bits := make([]u32, (k + 31) / 32)
	for &word, index in bits {
		word = u32(0xA5A50000) ~ u32(index * 0x01010101)
	}
	return bits
}

fd_bf16_words :: proc(values: []f32) -> ([]u32, []f32) {
	words := make([]u32, (len(values) + 1) / 2)
	decoded := make([]f32, len(values))
	for value, index in values {
		raw := quant.f32_to_bf16(value)
		if (index & 1) == 0 {
			words[index >> 1] |= u32(raw)
		} else {
			words[index >> 1] |= u32(raw) << 16
		}
		decoded[index] = quant.bf16_to_f32(raw)
	}
	return words, decoded
}

fd_matrix_init :: proc(
	ctx: ^Compute_Context,
	code: quant.Fitq_Code,
	n, k, rot_in, rot_out: int,
	seed: u32,
) -> FD_Matrix {
	spec := quant.FITQ_SPECS[code]
	n_tiles := n / quant.FITQ_TILE_SIDE
	k_tiles := k / quant.FITQ_TILE_SIDE
	fm := FD_Matrix{}
	fm.streams = make([]u32, k_tiles * n_tiles * spec.words_per_tile)
	state := seed
	for &word in fm.streams {
		state = state * 1664525 + 1013904223
		word = state
	}
	fm.s_row = make([]f32, n)
	for &value, row in fm.s_row {
		value = 0.04 + f32((row * 5) % 17) * 0.003
	}
	fm.in_bits = rot_in > 1 ? fd_in_bits(k) : make([]u32, 1)
	fm.out_bits = rot_out > 1 ? fd_bits(n, int(seed) + 7) : make([]u32, 1)
	fm.mat = quant.Fitq_Matrix {
		code          = code,
		n             = n,
		k             = k,
		unit          = spec.default_unit,
		rot_in        = rot_in,
		rot_out       = rot_out,
		a8_block_size = 128,
		streams       = fm.streams,
		s_row         = fm.s_row,
		sign_in       = rot_in > 1 ? fm.in_bits : nil,
		out_signs     = rot_out > 1 ? fm.out_bits : nil,
	}
	fm.streams_buf = fd_upload_words(ctx, fm.streams)
	fm.s_row_buf = fd_upload_f32(ctx, fm.s_row)
	fm.in_signs_buf = fd_upload_words(ctx, fm.in_bits)
	fm.out_signs_buf = fd_upload_words(ctx, fm.out_bits)
	return fm
}

fd_matrix_destroy :: proc(ctx: ^Compute_Context, fm: ^FD_Matrix) {
	destroy_buffer(ctx, &fm.streams_buf)
	destroy_buffer(ctx, &fm.s_row_buf)
	destroy_buffer(ctx, &fm.in_signs_buf)
	destroy_buffer(ctx, &fm.out_signs_buf)
	delete(fm.streams)
	delete(fm.s_row)
	delete(fm.in_bits)
	delete(fm.out_bits)
}

fd_gemv_ref :: proc(mat: ^quant.Fitq_Matrix, x: []f32, y: []f32) {
	n_blocks := mat.k / 128
	x_rot := make([]f32, mat.k)
	defer delete(x_rot)
	a_q := make([]i8, mat.k)
	defer delete(a_q)
	a_blocks := make([]quant.Fitq_A8_Block, n_blocks)
	defer delete(a_blocks)
	y_rot := make([]f32, mat.n)
	defer delete(y_rot)
	sign_scratch := make([]f32, max(mat.k, mat.n))
	defer delete(sign_scratch)
	cpu.fitq_gemv(mat, x, y, x_rot, a_q, a_blocks, y_rot, sign_scratch)
}

fd_plain8_ref :: proc(
	weights: []u8,
	scales: []f32,
	x: []f32,
	y: []f32,
	n, k: int,
) {
	for row in 0 ..< n {
		sum: f64
		for col in 0 ..< k {
			sum += f64(f32(weights[row * k + col]) - 128.0) * f64(x[col])
		}
		y[row] = f32(sum) * scales[row]
	}
}

fd_expect_close :: proc(t: ^testing.T, label: string, got, want: []f32, rel: f32 = 5e-4) {
	testing.expect_value(t, len(got), len(want))
	for value, index in want {
		tol := rel * max(1.0, math.abs(value))
		if math.abs(got[index] - value) > tol {
			testing.expectf(t, false, "%s[%d]: gpu=%e cpu=%e", label, index, got[index], value)
			return
		}
	}
	testing.expect(t, true)
}

fd_sigmoid :: proc(value: f64) -> f64 {
	return 1.0 / (1.0 + math.exp(-value))
}

fd_silu :: proc(value: f64) -> f64 {
	return value * fd_sigmoid(value)
}

fd_signs_f32 :: proc(bits: []u32, n: int) -> []f32 {
	signs := make([]f32, n)
	for index in 0 ..< n {
		signs[index] = quant.fitq_sign_bit_to_f32(bits, index)
	}
	return signs
}

@(test)
fitq_dense_hc_matches_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)
	rt: Fitq_Dense_Runtime
	fitq_dense_runtime_init(&rt, &ctx)
	defer fitq_dense_runtime_destroy(&rt, &ctx)

	streams :: 4
	width :: 256
	hidden :: streams * width
	low_rank :: 256
	eps :: f32(1e-5)
	inv_streams :: 1.0 / 4.0

	residual_values := make([]f32, hidden)
	defer delete(residual_values)
	fd_fill(residual_values, 11)
	norm_raw := make([]f32, hidden)
	defer delete(norm_raw)
	fd_fill(norm_raw, 12)
	norm_words, norm_weight := fd_bf16_words(norm_raw)
	defer delete(norm_words)
	defer delete(norm_weight)
	inject_raw := make([]f32, 4 * hidden)
	defer delete(inject_raw)
	fd_fill(inject_raw, 13)
	inject_words, inject_weight := fd_bf16_words(inject_raw)
	defer delete(inject_words)
	defer delete(inject_weight)

	down_q := make([]u8, low_rank * hidden)
	defer delete(down_q)
	for &value, index in down_q {
		value = u8((index * 73 + 19) & 0xFF)
	}
	down_scales := make([]f32, low_rank)
	defer delete(down_scales)
	for &value, row in down_scales {
		value = 0.02 + f32(row % 13) * 0.002
	}
	up_q := make([]u8, hidden * low_rank)
	defer delete(up_q)
	for &value, index in up_q {
		value = u8((index * 37 + 11) & 0xFF)
	}
	up_scales := make([]f32, hidden)
	defer delete(up_scales)
	for &value, row in up_scales {
		value = 0.03 + f32(row % 11) * 0.001
	}
	down_in_bits := fd_bits(hidden, 21)
	defer delete(down_in_bits)
	down_out_bits := fd_bits(low_rank, 22)
	defer delete(down_out_bits)
	up_in_bits := fd_bits(low_rank, 23)
	defer delete(up_in_bits)
	up_out_bits := fd_bits(hidden, 24)
	defer delete(up_out_bits)

	// The residual before the inject: the mixer must add the block output first.
	block_output := make([]f32, width)
	defer delete(block_output)
	fd_fill(block_output, 14)
	last_logits := [streams]f32{-1.5, 0.25, 0, 2}
	before := make([]f32, hidden)
	defer delete(before)
	for &value, index in before {
		value = residual_values[index] - block_output[index % width] * 2 / (1 + math.exp(-last_logits[index / width]))
	}
	residual_buf := fd_upload_f32(&ctx, before)
	// It keeps the output rotation of its projection, and the mixer removes it.
	block_bits := fd_bits(width, 25)
	defer delete(block_bits)
	next_bits := fd_bits(width, 26)
	defer delete(next_bits)
	block_scratch: [width]f32
	block_raw := make([]f32, width)
	defer delete(block_raw)
	cpu.fitq_rotate_in(block_raw, block_output, width, 128, block_bits, block_scratch[:])
	block_buf := fd_upload_f32(&ctx, block_raw)
	block_signs_buf := fd_upload_words(&ctx, block_bits)
	defer destroy_buffer(&ctx, &block_signs_buf)
	next_signs_buf := fd_upload_words(&ctx, next_bits)
	defer destroy_buffer(&ctx, &next_signs_buf)
	a_q_buf := fd_alloc(&ctx, width)
	defer destroy_buffer(&ctx, &a_q_buf)
	a_scales_buf := fd_alloc(&ctx, width / 128 * 4)
	defer destroy_buffer(&ctx, &a_scales_buf)
	a_sums_buf := fd_alloc(&ctx, width / 128 * 4)
	defer destroy_buffer(&ctx, &a_sums_buf)
	defer destroy_buffer(&ctx, &block_buf)
	norm_buf := fd_upload_words(&ctx, norm_words)
	inject_buf := fd_upload_words(&ctx, inject_words)
	down_w_buf := fd_upload_bytes(&ctx, down_q)
	down_s_buf := fd_upload_f32(&ctx, down_scales)
	down_in_buf := fd_upload_words(&ctx, down_in_bits)
	down_out_buf := fd_upload_words(&ctx, down_out_bits)
	up_w_buf := fd_upload_bytes(&ctx, up_q)
	up_s_buf := fd_upload_f32(&ctx, up_scales)
	up_in_buf := fd_upload_words(&ctx, up_in_bits)
	up_out_buf := fd_upload_words(&ctx, up_out_bits)
	normed_buf := fd_alloc(&ctx, hidden * 4)
	x_down_buf := fd_alloc(&ctx, hidden * 4)
	down_partials_buf := fd_alloc(&ctx, streams * low_rank * 4)
	up_raw_buf := fd_alloc(&ctx, hidden * 4)
	mixed_buf := fd_alloc(&ctx, width * 4)
	logits_buf := fd_upload_f32(&ctx, last_logits[:])
	defer destroy_buffer(&ctx, &residual_buf)
	defer destroy_buffer(&ctx, &norm_buf)
	defer destroy_buffer(&ctx, &inject_buf)
	defer destroy_buffer(&ctx, &down_w_buf)
	defer destroy_buffer(&ctx, &down_s_buf)
	defer destroy_buffer(&ctx, &down_in_buf)
	defer destroy_buffer(&ctx, &down_out_buf)
	defer destroy_buffer(&ctx, &up_w_buf)
	defer destroy_buffer(&ctx, &up_s_buf)
	defer destroy_buffer(&ctx, &up_in_buf)
	defer destroy_buffer(&ctx, &up_out_buf)
	defer destroy_buffer(&ctx, &normed_buf)
	defer destroy_buffer(&ctx, &x_down_buf)
	defer destroy_buffer(&ctx, &down_partials_buf)
	defer destroy_buffer(&ctx, &up_raw_buf)
	defer destroy_buffer(&ctx, &mixed_buf)
	defer destroy_buffer(&ctx, &logits_buf)

	cmd, cmd_err := cmd_begin(&ctx)
	testing.expect_value(t, cmd_err, .None)
	params := Fitq_Dense_HC_Params {
		streams         = streams,
		width           = width,
		low_rank        = low_rank,
		eps             = eps,
		residual        = fd_range(&residual_buf),
		norm_weight     = fd_range(&norm_buf),
		down_weights    = fd_range(&down_w_buf),
		down_scales     = fd_range(&down_s_buf),
		down_in_signs   = fd_range(&down_in_buf),
		down_out_signs  = fd_range(&down_out_buf),
		block_inject    = fd_range(&inject_buf),
		up_weights      = fd_range(&up_w_buf),
		up_scales       = fd_range(&up_s_buf),
		up_in_signs     = fd_range(&up_in_buf),
		up_out_signs    = fd_range(&up_out_buf),
		normed          = fd_range(&normed_buf),
		x_down_rot      = fd_range(&x_down_buf),
		down_partials   = fd_range(&down_partials_buf),
		up_raw          = fd_range(&up_raw_buf),
		mixed_out       = fd_range(&mixed_buf),
		inject_logits   = fd_range(&logits_buf),
		block_output    = fd_range(&block_buf),
		block_signs     = fd_range(&block_signs_buf),
		next_signs      = fd_range(&next_signs_buf),
		a_q             = fd_range(&a_q_buf),
		a_scales        = fd_range(&a_scales_buf),
		a_sums          = fd_range(&a_sums_buf),
	}
	err := cmd_fitq_dense_hc(&cmd, &rt, params)
	testing.expectf(t, err == .None, "cmd_fitq_dense_hc: %s", vk_error_string(err))
	testing.expect_value(t, cmd_end_and_submit(&cmd), .None)
	got_mixed := fd_download_f32(t, &ctx, &mixed_buf, width)
	defer delete(got_mixed)
	got_logits := fd_download_f32(t, &ctx, &logits_buf, streams)
	defer delete(got_logits)

	normed: [hidden]f64
	want_logits: [streams]f64
	for stream in 0 ..< streams {
		squares: f64
		for channel in 0 ..< width {
			index := stream * width + channel
			value := f64(residual_values[index])
			squares += value * value
		}
		inv := 1.0 / math.sqrt(squares / width + f64(eps))
		for channel in 0 ..< width {
			index := stream * width + channel
			normed[index] = f64(residual_values[index]) * inv * f64(norm_weight[index])
		}
	}
	for row in 0 ..< 4 {
		sum: f64
		for col in 0 ..< hidden {
			sum += normed[col] * f64(inject_weight[row * hidden + col])
		}
		want_logits[row] = sum * inv_streams
	}
	down_in_signs := fd_signs_f32(down_in_bits, hidden)
	defer delete(down_in_signs)
	down_out_signs := fd_signs_f32(down_out_bits, low_rank)
	defer delete(down_out_signs)
	up_in_signs := fd_signs_f32(up_in_bits, low_rank)
	defer delete(up_in_signs)
	up_out_signs := fd_signs_f32(up_out_bits, hidden)
	defer delete(up_out_signs)
	sign_scratch := make([]f32, max(hidden, low_rank))
	defer delete(sign_scratch)
	normed64 := make([]f32, hidden)
	defer delete(normed64)
	for value, index in normed {
		normed64[index] = f32(value)
	}
	x_down := make([]f32, hidden)
	defer delete(x_down)
	cpu.fitq_rotate_in(x_down, normed64, hidden, 128, down_in_bits, sign_scratch)
	down_raw := make([]f32, low_rank)
	defer delete(down_raw)
	fd_plain8_ref(down_q, down_scales, x_down, down_raw, low_rank, hidden)
	down_unrot := make([]f32, low_rank)
	defer delete(down_unrot)
	cpu.fitq_unrotate_out(down_unrot, down_raw, low_rank, 128, down_out_bits, sign_scratch)
	mid := make([]f32, low_rank)
	defer delete(mid)
	for value, index in down_unrot {
		mid[index] = f32(fd_silu(f64(value) * inv_streams))
	}
	x_up := make([]f32, low_rank)
	defer delete(x_up)
	cpu.fitq_rotate_in(x_up, mid, low_rank, 128, up_in_bits, sign_scratch)
	up_raw := make([]f32, hidden)
	defer delete(up_raw)
	fd_plain8_ref(up_q, up_scales, x_up, up_raw, hidden, low_rank)
	up_unrot := make([]f32, hidden)
	defer delete(up_unrot)
	cpu.fitq_unrotate_out(up_unrot, up_raw, hidden, 128, up_out_bits, sign_scratch)
	want_mixed := make([]f32, width)
	defer delete(want_mixed)
	for channel in 0 ..< width {
		sum: f64
		for stream in 0 ..< streams {
			index := stream * width + channel
			sum += normed[index] * fd_sigmoid(f64(up_unrot[index]))
		}
		want_mixed[channel] = f32(sum * inv_streams)
	}
	// The mixer also gives the next projections their rotated A8 input.
	got_q := make([]i8, width)
	defer delete(got_q)
	testing.expect_value(t, download_bytes(&ctx, &a_q_buf, mem.slice_to_bytes(got_q)), .None)
	got_scales := fd_download_f32(t, &ctx, &a_scales_buf, width / 128)
	defer delete(got_scales)
	got_sums: [width / 128]i32
	testing.expect_value(t, download_bytes(&ctx, &a_sums_buf, mem.slice_to_bytes(got_sums[:])), .None)
	want_rot := make([]f32, width)
	defer delete(want_rot)
	cpu.fitq_rotate_in(want_rot, want_mixed, width, 128, next_bits, sign_scratch)
	sums: [width / 128]i32
	for value, index in want_rot {
		scale := got_scales[index / 128]
		sums[index / 128] += i32(got_q[index])
		testing.expectf(t, math.abs(f32(got_q[index]) * scale - value) <= 0.51 * scale + 1e-3, "A8 input %d: %v for %v", index, f32(got_q[index]) * scale, value)
	}
	testing.expect_value(t, got_sums, sums)
	want_logits32 := make([]f32, streams)
	defer delete(want_logits32)
	for value, index in want_logits {
		want_logits32[index] = f32(value)
	}
	fd_expect_close(t, "hc inject logits", got_logits, want_logits32)
	fd_expect_close(t, "hc mixed", got_mixed, want_mixed)

	// Each row of a window must be equal to the same row alone.
	rows :: FITQ_DENSE_MAX_WINDOW
	sizes := [?]int{hidden, width, streams, hidden, hidden, low_rank, hidden, width, width / 4, width / 128, width / 128}
	values: [len(sizes)][]f32
	defer for value in values { delete(value) }
	for size, index in sizes {
		values[index] = make([]f32, rows * size)
		if index < 3 {
			fd_fill(values[index], u32(40 + index))
		}
	}
	bind :: proc(params: ^Fitq_Dense_HC_Params, buffers: []Buffer) {
		targets := [?]^Buffer_Range{
			&params.residual, &params.block_output, &params.inject_logits, &params.normed, &params.x_down_rot,
			&params.down_partials, &params.up_raw, &params.mixed_out, &params.a_q, &params.a_scales, &params.a_sums,
		}
		for target, index in targets {
			target^ = fd_range(&buffers[index])
		}
	}
	for tokens in 2 ..= rows {
		window: [len(sizes)]Buffer
		defer for &buffer in window { destroy_buffer(&ctx, &buffer) }
		for size, index in sizes {
			window[index] = fd_upload_f32(&ctx, values[index][:tokens * size])
		}
		bind(&params, window[:])
		params.tokens = tokens
		cmd, cmd_err = cmd_begin(&ctx)
		testing.expect_value(t, cmd_err, .None)
		testing.expect_value(t, cmd_fitq_dense_hc(&cmd, &rt, params), .None)
		testing.expect_value(t, cmd_end_and_submit(&cmd), .None)
		for row in 0 ..< tokens {
			single: [len(sizes)]Buffer
			defer for &buffer in single { destroy_buffer(&ctx, &buffer) }
			for size, index in sizes {
				single[index] = fd_upload_f32(&ctx, values[index][row * size:][:size])
			}
			bind(&params, single[:])
			params.tokens = 1
			cmd, cmd_err = cmd_begin(&ctx)
			testing.expect_value(t, cmd_err, .None)
			testing.expect_value(t, cmd_fitq_dense_hc(&cmd, &rt, params), .None)
			testing.expect_value(t, cmd_end_and_submit(&cmd), .None)
			for output in ([?]struct{name: string, index: int}{{"residual", 0}, {"logits", 2}, {"mixed", 7}, {"A8 scales", 9}}) {
				size := sizes[output.index]
				got := fd_download_f32(t, &ctx, &window[output.index], tokens * size)
				defer delete(got)
				want := fd_download_f32(t, &ctx, &single[output.index], size)
				defer delete(want)
				fd_expect_close(t, output.name, got[row * size:][:size], want)
			}
		}
	}
}

@(test)
fitq_dense_gdn_matches_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)
	rt: Fitq_Dense_Runtime
	fitq_dense_runtime_init(&rt, &ctx)
	defer fitq_dense_runtime_destroy(&rt, &ctx)

	width :: 128
	num_k :: 4
	heads :: 2
	head_dim :: 128
	qk_dim :: num_k * head_dim
	v_dim :: num_k * heads * head_dim
	qkv_rows :: 2 * qk_dim + v_dim
	out_rows :: width

	qkv := fd_matrix_init(&ctx, .FQ4, qkv_rows, width, 128, 128, 31)
	defer fd_matrix_destroy(&ctx, &qkv)
	z := fd_matrix_init(&ctx, .FQ4, v_dim, width, 128, 128, 32)
	defer fd_matrix_destroy(&ctx, &z)
	out_proj := fd_matrix_init(&ctx, .FQ6, out_rows, v_dim, 128, 128, 33)
	defer fd_matrix_destroy(&ctx, &out_proj)

	x_values := make([]f32, width)
	defer delete(x_values)
	fd_fill(x_values, 41)
	x_buf := fd_upload_f32(&ctx, x_values)
	defer destroy_buffer(&ctx, &x_buf)
	gdn_values := make([]f32, v_dim)
	defer delete(gdn_values)
	fd_fill(gdn_values, 42)
	gdn_buf := fd_upload_f32(&ctx, gdn_values)
	defer destroy_buffer(&ctx, &gdn_buf)
	a_q_buf := fd_alloc(&ctx, width)
	a_scales_buf := fd_alloc(&ctx, (width / 128) * 4)
	a_sums_buf := fd_alloc(&ctx, (width / 128) * 4)
	out_a_q_buf := fd_alloc(&ctx, v_dim)
	out_scales_buf := fd_alloc(&ctx, (v_dim / 128) * 4)
	out_sums_buf := fd_alloc(&ctx, (v_dim / 128) * 4)
	qkv_raw_buf := fd_alloc(&ctx, qkv_rows * 4)
	qkv_out_buf := fd_alloc(&ctx, qkv_rows * 4)
	z_raw_buf := fd_alloc(&ctx, v_dim * 4)
	z_out_buf := fd_alloc(&ctx, v_dim * 4)
	out_raw_buf := fd_alloc(&ctx, out_rows * 4)
	out_buf := fd_alloc(&ctx, out_rows * 4)
	defer destroy_buffer(&ctx, &a_q_buf)
	defer destroy_buffer(&ctx, &a_scales_buf)
	defer destroy_buffer(&ctx, &a_sums_buf)
	defer destroy_buffer(&ctx, &out_a_q_buf)
	defer destroy_buffer(&ctx, &out_scales_buf)
	defer destroy_buffer(&ctx, &out_sums_buf)
	defer destroy_buffer(&ctx, &qkv_raw_buf)
	defer destroy_buffer(&ctx, &qkv_out_buf)
	defer destroy_buffer(&ctx, &z_raw_buf)
	defer destroy_buffer(&ctx, &z_out_buf)
	defer destroy_buffer(&ctx, &out_raw_buf)
	defer destroy_buffer(&ctx, &out_buf)

	cmd, cmd_err := cmd_begin(&ctx)
	testing.expect_value(t, cmd_err, .None)
	in_err := cmd_fitq_dense_gdn_in(&cmd, &rt, Fitq_Dense_GDN_In_Params {
		width       = width,
		qk_dim      = qk_dim,
		v_dim       = v_dim,
		num_k_heads = num_k,
		v_per_k     = heads,
		head_dim    = head_dim,
		x           = fd_range(&x_buf),
		in_signs    = fd_range(&qkv.in_signs_buf),
		a_q         = fd_range(&a_q_buf),
		a_scales    = fd_range(&a_scales_buf),
		a_sums      = fd_range(&a_sums_buf),
		qkv = {
			mat = {
				code = qkv.mat.code, n = qkv.mat.n, k = qkv.mat.k,
				unit = qkv.mat.unit, centre = quant.FITQ_SPECS[qkv.mat.code].centre,
				streams = fd_range(&qkv.streams_buf), s_row = fd_range(&qkv.s_row_buf),
			},
			raw = fd_range(&qkv_raw_buf), out = fd_range(&qkv_out_buf),
			out_signs = fd_range(&qkv.out_signs_buf), scale = 1.0,
		},
		z = {
			mat = {
				code = z.mat.code, n = z.mat.n, k = z.mat.k,
				unit = z.mat.unit, centre = quant.FITQ_SPECS[z.mat.code].centre,
				streams = fd_range(&z.streams_buf), s_row = fd_range(&z.s_row_buf),
			},
			raw = fd_range(&z_raw_buf), out = fd_range(&z_out_buf),
			out_signs = fd_range(&z.out_signs_buf), scale = 1.0,
		},
	})
	testing.expectf(t, in_err == .None, "cmd_fitq_dense_gdn_in: %s", vk_error_string(in_err))
	out_err := cmd_fitq_dense_gdn_out(&cmd, &rt, Fitq_Dense_GDN_Out_Params {
		width       = width,
		v_dim       = v_dim,
		num_k_heads = num_k,
		v_per_k     = heads,
		head_dim    = head_dim,
		x           = fd_range(&gdn_buf),
		in_signs    = fd_range(&out_proj.in_signs_buf),
		a_q         = fd_range(&out_a_q_buf),
		a_scales    = fd_range(&out_scales_buf),
		a_sums      = fd_range(&out_sums_buf),
		proj = {
			mat = {
				code = out_proj.mat.code, n = out_proj.mat.n, k = out_proj.mat.k,
				unit = out_proj.mat.unit, centre = quant.FITQ_SPECS[out_proj.mat.code].centre,
				streams = fd_range(&out_proj.streams_buf), s_row = fd_range(&out_proj.s_row_buf),
			},
			raw = fd_range(&out_raw_buf), out = fd_range(&out_buf),
			out_signs = fd_range(&out_proj.out_signs_buf), scale = 1.0,
		},
	})
	testing.expectf(t, out_err == .None, "cmd_fitq_dense_gdn_out: %s", vk_error_string(out_err))
	testing.expect_value(t, cmd_end_and_submit(&cmd), .None)

	got_qkv := fd_download_f32(t, &ctx, &qkv_out_buf, qkv_rows)
	defer delete(got_qkv)
	got_z := fd_download_f32(t, &ctx, &z_out_buf, v_dim)
	defer delete(got_z)
	got_out := fd_download_f32(t, &ctx, &out_buf, out_rows)
	defer delete(got_out)

	want_qkv := make([]f32, qkv_rows)
	defer delete(want_qkv)
	fd_gemv_ref(&qkv.mat, x_values, want_qkv)
	tiled_qkv := make([]f32, qkv_rows)
	defer delete(tiled_qkv)
	copy(tiled_qkv[:2 * qk_dim], want_qkv[:2 * qk_dim])
	for k_head in 0 ..< num_k {
		for v_head in 0 ..< heads {
			grouped := 2 * qk_dim + (k_head * heads + v_head) * head_dim
			tiled := 2 * qk_dim + (v_head * num_k + k_head) * head_dim
			copy(tiled_qkv[tiled:tiled + head_dim], want_qkv[grouped:grouped + head_dim])
		}
	}
	want_z := make([]f32, v_dim)
	defer delete(want_z)
	fd_gemv_ref(&z.mat, x_values, want_z)
	tiled_z := make([]f32, v_dim)
	defer delete(tiled_z)
	for k_head in 0 ..< num_k {
		for v_head in 0 ..< heads {
			grouped := (k_head * heads + v_head) * head_dim
			tiled := (v_head * num_k + k_head) * head_dim
			copy(tiled_z[tiled:tiled + head_dim], want_z[grouped:grouped + head_dim])
		}
	}
	grouped_input := make([]f32, v_dim)
	defer delete(grouped_input)
	for k_head in 0 ..< num_k {
		for v_head in 0 ..< heads {
			grouped := (k_head * heads + v_head) * head_dim
			tiled := (v_head * num_k + k_head) * head_dim
			copy(grouped_input[grouped:grouped + head_dim], gdn_values[tiled:tiled + head_dim])
		}
	}
	want_out := make([]f32, out_rows)
	defer delete(want_out)
	fd_gemv_ref(&out_proj.mat, grouped_input, want_out)
	fd_expect_close(t, "gdn qkv", got_qkv, tiled_qkv)
	fd_expect_close(t, "gdn z", got_z, tiled_z)
	fd_expect_close(t, "gdn out", got_out, want_out)
}

@(test)
fitq_dense_attention_and_head_match_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)
	rt: Fitq_Dense_Runtime
	fitq_dense_runtime_init(&rt, &ctx)
	defer fitq_dense_runtime_destroy(&rt, &ctx)

	width :: 128
	rows_list := [4]int{256, 128, 128, 256}
	projs: [4]FD_Matrix
	for code, index in ([4]quant.Fitq_Code{.FQ5, .FQ5, .FQ5, .FQ5}) {
		projs[index] = fd_matrix_init(&ctx, code, rows_list[index], width, 128, 128, u32(51 + index))
	}
	defer for &proj in projs { fd_matrix_destroy(&ctx, &proj) }
	out_proj := fd_matrix_init(&ctx, .FQ6, width, 256, 128, 128, 56)
	defer fd_matrix_destroy(&ctx, &out_proj)
	head := fd_matrix_init(&ctx, .FQ5, 256, width, 128, 1, 57)
	defer fd_matrix_destroy(&ctx, &head)

	x_values := make([]f32, width)
	defer delete(x_values)
	fd_fill(x_values, 61)
	x_buf := fd_upload_f32(&ctx, x_values)
	defer destroy_buffer(&ctx, &x_buf)
	attn_values := make([]f32, 256)
	defer delete(attn_values)
	fd_fill(attn_values, 62)
	attn_buf := fd_upload_f32(&ctx, attn_values)
	defer destroy_buffer(&ctx, &attn_buf)
	attn_raw_buf := fd_alloc(&ctx, width * 4)
	attn_out_buf := fd_alloc(&ctx, width * 4)
	plain8_weights := make([]u8, width * 256)
	defer delete(plain8_weights)
	for &value, index in plain8_weights {
		value = u8((index * 41 + 7) & 0xFF)
	}
	plain8_scales := make([]f32, width)
	defer delete(plain8_scales)
	for &value, row in plain8_scales {
		value = 0.02 + f32(row % 19) * 0.001
	}
	plain8_w_buf := fd_upload_bytes(&ctx, plain8_weights)
	plain8_s_buf := fd_upload_f32(&ctx, plain8_scales)
	plain_xrot_buf := fd_alloc(&ctx, 256 * 4)
	plain_raw_buf := fd_alloc(&ctx, width * 4)
	plain_out_buf := fd_alloc(&ctx, width * 4)
	defer destroy_buffer(&ctx, &attn_raw_buf)
	defer destroy_buffer(&ctx, &attn_out_buf)
	defer destroy_buffer(&ctx, &plain8_w_buf)
	defer destroy_buffer(&ctx, &plain8_s_buf)
	defer destroy_buffer(&ctx, &plain_xrot_buf)
	defer destroy_buffer(&ctx, &plain_raw_buf)
	defer destroy_buffer(&ctx, &plain_out_buf)
	a_q_buf := fd_alloc(&ctx, width)
	a_scales_buf := fd_alloc(&ctx, 4)
	a_sums_buf := fd_alloc(&ctx, 4)
	out_aq_buf := fd_alloc(&ctx, 256)
	out_scales_buf := fd_alloc(&ctx, 8)
	out_sums_buf := fd_alloc(&ctx, 8)
	defer destroy_buffer(&ctx, &a_q_buf)
	defer destroy_buffer(&ctx, &a_scales_buf)
	defer destroy_buffer(&ctx, &a_sums_buf)
	defer destroy_buffer(&ctx, &out_aq_buf)
	defer destroy_buffer(&ctx, &out_scales_buf)
	defer destroy_buffer(&ctx, &out_sums_buf)

	projections: [4]Fitq_Dense_Projection
	raw_bufs, out_bufs: [4]Buffer
	want: [4][]f32
	defer for &buffer in raw_bufs { destroy_buffer(&ctx, &buffer) }
	defer for &buffer in out_bufs { destroy_buffer(&ctx, &buffer) }
	defer for values in want { delete(values) }
	for index in 0 ..< len(projs) {
		raw_bufs[index] = fd_alloc(&ctx, rows_list[index] * 4)
		out_bufs[index] = fd_alloc(&ctx, rows_list[index] * 4)
		projections[index] = {
			mat = {
				code = projs[index].mat.code, n = projs[index].mat.n, k = projs[index].mat.k,
				unit = projs[index].mat.unit, centre = quant.FITQ_SPECS[projs[index].mat.code].centre,
				streams = fd_range(&projs[index].streams_buf), s_row = fd_range(&projs[index].s_row_buf),
			},
			raw = fd_range(&raw_bufs[index]), out = fd_range(&out_bufs[index]),
			out_signs = fd_range(&projs[index].out_signs_buf), scale = 1.0,
		}
		want[index] = make([]f32, rows_list[index])
		fd_gemv_ref(&projs[index].mat, x_values, want[index])
	}

	cmd, cmd_err := cmd_begin(&ctx)
	testing.expect_value(t, cmd_err, .None)
	in_err := cmd_fitq_dense_attention_in(&cmd, &rt, Fitq_Dense_Attention_In_Params {
		width       = width,
		x           = fd_range(&x_buf),
		in_signs    = fd_range(&projs[0].in_signs_buf),
		a_q         = fd_range(&a_q_buf),
		a_scales    = fd_range(&a_scales_buf),
		a_sums      = fd_range(&a_sums_buf),
		projections = projections[:],
	})
	testing.expectf(t, in_err == .None, "cmd_fitq_dense_attention_in: %s", vk_error_string(in_err))
	out_err := cmd_fitq_dense_attention_out(&cmd, &rt, Fitq_Dense_Attention_Out_Params {
		input_dim = 256,
		x         = fd_range(&attn_buf),
		in_signs  = fd_range(&out_proj.in_signs_buf),
		a_q       = fd_range(&out_aq_buf),
		a_scales  = fd_range(&out_scales_buf),
		a_sums    = fd_range(&out_sums_buf),
		proj = {
			mat = {
				code = out_proj.mat.code, n = out_proj.mat.n, k = out_proj.mat.k,
				unit = out_proj.mat.unit, centre = quant.FITQ_SPECS[out_proj.mat.code].centre,
				streams = fd_range(&out_proj.streams_buf), s_row = fd_range(&out_proj.s_row_buf),
			},
			raw = fd_range(&attn_raw_buf), out = fd_range(&attn_out_buf),
			out_signs = fd_range(&out_proj.out_signs_buf), scale = 1.0,
		},
	})
	testing.expectf(t, out_err == .None, "cmd_fitq_dense_attention_out: %s", vk_error_string(out_err))
	plain_err := cmd_fitq_dense_attention_out(&cmd, &rt, Fitq_Dense_Attention_Out_Params {
		input_dim = 256,
		x         = fd_range(&attn_buf),
		in_signs  = fd_range(&out_proj.in_signs_buf),
		a_q       = fd_range(&out_aq_buf),
		a_scales  = fd_range(&out_scales_buf),
		a_sums    = fd_range(&out_sums_buf),
		x_rot     = fd_range(&plain_xrot_buf),
		proj = {
			mat = {
				code = .FQ6, n = width, k = 256, unit = 0.0, centre = 0.0,
				streams = fd_range(&plain8_w_buf), s_row = fd_range(&plain8_s_buf),
			},
			plain8 = true,
			weights = fd_range(&plain8_w_buf),
			scales = fd_range(&plain8_s_buf),
			raw = fd_range(&plain_raw_buf), out = fd_range(&plain_out_buf),
			out_signs = fd_range(&out_proj.out_signs_buf), scale = 1.0,
		},
	})
	testing.expectf(t, plain_err == .None, "cmd_fitq_dense_attention_out(plain8): %s", vk_error_string(plain_err))
	head_out_buf := fd_alloc(&ctx, 256 * 4)
	defer destroy_buffer(&ctx, &head_out_buf)
	head_in_buf := fd_alloc(&ctx, width)
	defer destroy_buffer(&ctx, &head_in_buf)
	head_scales_buf := fd_alloc(&ctx, 4)
	defer destroy_buffer(&ctx, &head_scales_buf)
	head_sums_buf := fd_alloc(&ctx, 4)
	defer destroy_buffer(&ctx, &head_sums_buf)
	head_err := cmd_fitq_dense_head(&cmd, &rt, Fitq_Dense_Head_Params {
		width    = width,
		x        = fd_range(&x_buf),
		in_signs = fd_range(&head.in_signs_buf),
		a_q      = fd_range(&head_in_buf),
		a_scales = fd_range(&head_scales_buf),
		a_sums   = fd_range(&head_sums_buf),
		proj = {
			code = head.mat.code, n = head.mat.n, k = head.mat.k,
			unit = head.mat.unit, centre = quant.FITQ_SPECS[head.mat.code].centre,
			streams = fd_range(&head.streams_buf), s_row = fd_range(&head.s_row_buf),
		},
		out = fd_range(&head_out_buf),
	})
	testing.expectf(t, head_err == .None, "cmd_fitq_dense_head: %s", vk_error_string(head_err))
	testing.expect_value(t, cmd_end_and_submit(&cmd), .None)

	for index in 0 ..< 4 {
		got := fd_download_f32(t, &ctx, &out_bufs[index], rows_list[index])
		defer delete(got)
		label := index == 0 ? "attention q" : index == 1 ? "attention k" : index == 2 ? "attention v" : "attention indexer"
		fd_expect_close(t, label, got, want[index])
	}
	got_attn_out := fd_download_f32(t, &ctx, &attn_out_buf, width)
	defer delete(got_attn_out)
	want_attn_out := make([]f32, width)
	defer delete(want_attn_out)
	fd_gemv_ref(&out_proj.mat, attn_values, want_attn_out)
	fd_expect_close(t, "attention out", got_attn_out, want_attn_out)
	got_plain_out := fd_download_f32(t, &ctx, &plain_out_buf, width)
	defer delete(got_plain_out)
	sign_scratch := make([]f32, 256)
	defer delete(sign_scratch)
	rotated_plain := make([]f32, 256)
	defer delete(rotated_plain)
	cpu.fitq_rotate_in(rotated_plain, attn_values, 256, 128, out_proj.in_bits, sign_scratch)
	plain_raw := make([]f32, width)
	defer delete(plain_raw)
	fd_plain8_ref(plain8_weights, plain8_scales, rotated_plain, plain_raw, width, 256)
	want_plain_out := make([]f32, width)
	defer delete(want_plain_out)
	cpu.fitq_unrotate_out(want_plain_out, plain_raw, width, 128, out_proj.out_bits, sign_scratch)
	fd_expect_close(t, "attention out plain8", got_plain_out, want_plain_out)
	got_head := fd_download_f32(t, &ctx, &head_out_buf, 256)
	defer delete(got_head)
	want_head := make([]f32, 256)
	defer delete(want_head)
	fd_gemv_ref(&head.mat, x_values, want_head)
	fd_expect_close(t, "head", got_head, want_head)
}

// The shared expert has aligned signs, with a gap between its gate and its up.
@(test)
fitq_swiglu_separate_up_signs :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)
	rt: Fitq_Runtime
	fitq_runtime_init(&rt, &ctx)
	defer fitq_runtime_destroy(&rt, &ctx)

	HIDDEN :: 512
	WORDS :: HIDDEN / 32
	GAP :: 64 // words from the gate signs to the up signs
	values := make([]f32, 2 * HIDDEN)
	defer delete(values)
	fd_fill(values, 71)
	joined := fd_bits(2 * HIDDEN, 72)
	defer delete(joined)
	apart: [GAP + WORDS]u32
	copy(apart[:WORDS], joined[:WORDS])
	copy(apart[GAP:], joined[WORDS:])
	down := fd_in_bits(HIDDEN)
	defer delete(down)
	x := fd_upload_f32(&ctx, values)
	defer destroy_buffer(&ctx, &x)
	down_signs := fd_upload_words(&ctx, down)
	defer destroy_buffer(&ctx, &down_signs)
	signs := [2]Buffer{fd_upload_words(&ctx, joined), fd_upload_words(&ctx, apart[:])}
	defer for &buffer in signs { destroy_buffer(&ctx, &buffer) }
	results: [2][3][]f32
	defer for result in results { for part in result { delete(part) } }
	for &buffer, index in signs {
		out := [3]Buffer{fd_alloc(&ctx, HIDDEN), fd_alloc(&ctx, HIDDEN / 32), fd_alloc(&ctx, HIDDEN / 32)}
		defer for &part in out { destroy_buffer(&ctx, &part) }
		cmd, cmd_err := cmd_begin(&ctx)
		testing.expect_value(t, cmd_err, .None)
		testing.expect_value(t, cmd_fitq_swiglu_a8(
			&cmd, &rt, fd_range(&x), fd_range(&buffer), fd_range(&down_signs),
			fd_range(&out[0]), fd_range(&out[1]), fd_range(&out[2]), HIDDEN, 1, 1, up_signs = index * GAP * 32,
		), .None)
		testing.expect_value(t, cmd_end_and_submit(&cmd), .None)
		for &part, i in out {
			results[index][i] = fd_download_f32(t, &ctx, &part, HIDDEN / 4 if i == 0 else HIDDEN / 128)
		}
	}
	// Bits, because the values are packed integers.
	for part in 0 ..< 3 {
		for value, i in results[0][part] {
			testing.expect_value(t, transmute(u32)results[1][part][i], transmute(u32)value)
		}
	}
}
