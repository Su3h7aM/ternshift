package cpu

import "core:math"
import "core:testing"
import "../quant"

@(private)
avx_fill :: proc(buf: []u32, seed: ^u32) {
	for &w in buf {
		seed^ = seed^ * 1664525 + 1013904223
		w = seed^
	}
}

@(private)
avx_packed_scalar_ref :: proc(
	mat: ^quant.Fitq_Matrix,
	x: []f32,
	y: []f32,
	x_rot: []f32,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
	y_rot: []f32,
	sign_scratch: []f32,
) {
	n_blocks := mat.k / 128
	fitq_rotate_in(x_rot, x, mat.k, mat.rot_in, mat.sign_in, sign_scratch)
	quant.fitq_quantize_a8(x_rot[:mat.k], a_q[:mat.k], a_blocks[:n_blocks], 128)
	quant.fitq_matvec_generic_a8_ref(mat, a_q[:mat.k], a_blocks[:n_blocks], 128, y_rot)
	fitq_unrotate_out(y, y_rot, mat.n, mat.rot_out, mat.out_signs, sign_scratch)
}

@(private)
avx_plain8_scalar_ref :: proc(
	plain: ^Fitq_Plain8,
	x: []f32,
	y: []f32,
	x_rot: []f32,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
	y_rot: []f32,
	sign_scratch: []f32,
) {
	n_blocks := plain.k / 128
	fitq_rotate_in(x_rot, x, plain.k, plain.rot_in, plain.sign_in, sign_scratch)
	quant.fitq_quantize_a8(x_rot[:plain.k], a_q[:plain.k], a_blocks[:n_blocks], 128)
	for r in 0 ..< plain.n {
		wd: f32
		for b in 0 ..< n_blocks {
			acc: i32
			for c in 0 ..< 128 {
				acc += (i32(plain.q[r * plain.k + b * 128 + c]) - 128) * i32(a_q[b * 128 + c])
			}
			wd += a_blocks[b].scale * f32(acc)
		}
		y_rot[r] = plain.s_row[r] * wd
	}
	fitq_unrotate_out(y, y_rot, plain.n, plain.rot_out, plain.out_signs, sign_scratch)
}

@(test)
test_fitq_avx2_all_codes_and_plain8 :: proc(t: ^testing.T) {
	if !fitq_avx2_available() {
		return
	}
	n :: 32
	k :: 256
	block_size :: 128
	n_blocks := k / block_size
	n_tokens :: 2
	n_tiles := n / 16
	k_tiles := k / 16

	seed := u32(0x1234ABCD)
	x := make([]f32, n_tokens * k)
	defer delete(x)
	for &v, i in x {
		v = math.sin(f32(i) * 0.17) * 1.9 + math.cos(f32(i) * 0.03)
	}
	sign_in := make([]u32, (k + 31) / 32)
	defer delete(sign_in)
	avx_fill(sign_in, &seed)
	out_signs := make([]u32, (n + 31) / 32)
	defer delete(out_signs)
	avx_fill(out_signs, &seed)

	x_rot := make([]f32, n_tokens * k)
	defer delete(x_rot)
	a_q := make([]i8, n_tokens * k)
	defer delete(a_q)
	a_blocks := make([]quant.Fitq_A8_Block, n_tokens * n_blocks)
	defer delete(a_blocks)
	y := make([]f32, n_tokens * n)
	defer delete(y)
	y_partial := make([]f32, n_tokens * n)
	defer delete(y_partial)
	y_ref := make([]f32, n_tokens * n)
	defer delete(y_ref)
	y_rot := make([]f32, n)
	defer delete(y_rot)
	sign_scratch := make([]f32, max(n, k))
	defer delete(sign_scratch)
	rq := make([]i8, k)
	defer delete(rq)
	rblocks := make([]quant.Fitq_A8_Block, n_blocks)
	defer delete(rblocks)
	xr := make([]f32, k)
	defer delete(xr)

	for code in quant.Fitq_Code {
		spec := quant.FITQ_SPECS[code]
		streams := make([]u32, k_tiles * n_tiles * spec.words_per_tile)
		avx_fill(streams, &seed)
		s_row := make([]f32, n)
		for &s in s_row {
			s = 0.03 + f32(seed & 31) * 0.004
			seed = seed * 1664525 + 1013904223
		}
		mat := quant.Fitq_Matrix {
			code          = code,
			n             = n,
			k             = k,
			unit          = spec.default_unit,
			rot_in        = 128,
			rot_out       = 32,
			a8_block_size = block_size,
			streams       = streams,
			s_row         = s_row,
			sign_in       = sign_in,
			out_signs     = out_signs,
		}
		for ti in 0 ..< n_tokens {
			avx_packed_scalar_ref(
				&mat, x[ti * k:(ti + 1) * k], y_ref[ti * n:(ti + 1) * n],
				xr, rq, rblocks, y_rot, sign_scratch,
			)
		}
		testing.expect(t, fitq_avx2_prepare(
			x, n_tokens, k, block_size, mat.rot_in, sign_in, x_rot, a_q, a_blocks,
		))
		testing.expect(t, fitq_avx2_gemv_tiles(
			&mat, a_q, a_blocks, n_tokens, block_size, 0, 16, y,
		))
		testing.expect(t, fitq_avx2_gemv_tiles(
			&mat, a_q, a_blocks, n_tokens, block_size, 16, 32, y,
		))
		testing.expect(t, fitq_avx2_finish(y, n_tokens, n, mat.rot_out, out_signs))
		testing.expect(t, fitq_avx2_prepare(
			x, n_tokens, k, block_size, mat.rot_in, sign_in, x_rot, a_q, a_blocks,
		))
		testing.expect(t, fitq_avx2_gemv_tiles(
			&mat, a_q, a_blocks, n_tokens, block_size, 0, 32, y_partial,
		))
		testing.expect(t, fitq_avx2_finish(y_partial, n_tokens, n, mat.rot_out, out_signs))
		for i in 0 ..< n_tokens * n {
			tol := f32(1e-5) * (1.0 + math.abs(y_ref[i]))
			testing.expectf(t, math.abs(y_partial[i] - y_ref[i]) <= tol,
				"%s i %d: got %f want %f", spec.name, i, y_partial[i], y_ref[i])
			testing.expect_value(t, y[i], y_partial[i])
		}
		// Single-token path uses the fused per-code tile kernel.
		avx_packed_scalar_ref(
			&mat, x[:k], y_ref[:n], xr, rq, rblocks, y_rot, sign_scratch,
		)
		testing.expect(t, fitq_avx2_prepare(
			x[:k], 1, k, block_size, mat.rot_in, sign_in, x_rot, a_q, a_blocks,
		))
		testing.expect(t, fitq_avx2_gemv_tiles(
			&mat, a_q, a_blocks, 1, block_size, 0, n, y,
		))
		testing.expect(t, fitq_avx2_finish(y[:n], 1, n, mat.rot_out, out_signs))
		for i in 0 ..< n {
			tol := f32(1e-5) * (1.0 + math.abs(y_ref[i]))
			testing.expectf(t, math.abs(y[i] - y_ref[i]) <= tol,
				"%s 1tok i %d: got %f want %f", spec.name, i, y[i], y_ref[i])
		}
		delete(streams)
		delete(s_row)
	}

	plain_q := make([]u8, n * k)
	defer delete(plain_q)
	for &v in plain_q {
		seed = seed * 1664525 + 1013904223
		v = u8(seed >> 24)
	}
	s_row := make([]f32, n)
	defer delete(s_row)
	for &s in s_row {
		seed = seed * 1664525 + 1013904223
		s = 0.02 + f32(seed & 15) * 0.005
	}
	plain := Fitq_Plain8 {
		n         = n,
		k         = k,
		s_row     = s_row,
		rot_in    = 128,
		rot_out   = 32,
		sign_in   = sign_in,
		out_signs = out_signs,
		q         = plain_q,
	}
	for ti in 0 ..< n_tokens {
		avx_plain8_scalar_ref(
			&plain, x[ti * k:(ti + 1) * k], y_ref[ti * n:(ti + 1) * n],
			xr, rq, rblocks, y_rot, sign_scratch,
		)
	}
	testing.expect(t, fitq_avx2_prepare(x, n_tokens, k, block_size, plain.rot_in, sign_in, x_rot, a_q, a_blocks))
	y_avx := make([]f32, n_tokens * n)
	defer delete(y_avx)
	testing.expect(t, fitq_avx2_plain8_gemv_tiles(&plain, a_q, a_blocks, n_tokens, block_size, 0, 16, y_avx))
	testing.expect(t, fitq_avx2_plain8_gemv_tiles(&plain, a_q, a_blocks, n_tokens, block_size, 16, 32, y_avx))
	testing.expect(t, fitq_avx2_finish(y_avx, n_tokens, n, plain.rot_out, out_signs))
	for i in 0 ..< n_tokens * n {
		tol := f32(1e-5) * (1.0 + math.abs(y_ref[i]))
		testing.expectf(t, math.abs(y_avx[i] - y_ref[i]) <= tol,
			"plain8 i %d: got %f want %f", i, y_avx[i], y_ref[i])
	}
	avx_plain8_scalar_ref(&plain, x[:k], y_ref[:n], xr, rq, rblocks, y_rot, sign_scratch)
	testing.expect(t, fitq_avx2_prepare(x[:k], 1, k, block_size, plain.rot_in, sign_in, x_rot, a_q, a_blocks))
	testing.expect(t, fitq_avx2_plain8_gemv_tiles(&plain, a_q, a_blocks, 1, block_size, 0, n, y_avx[:n]))
	testing.expect(t, fitq_avx2_finish(y_avx[:n], 1, n, plain.rot_out, out_signs))
	for i in 0 ..< n {
		tol := f32(1e-5) * (1.0 + math.abs(y_ref[i]))
		testing.expectf(t, math.abs(y_avx[i] - y_ref[i]) <= tol,
			"plain8 1tok i %d: got %f want %f", i, y_avx[i], y_ref[i])
	}
}

@(test)
test_fitq_avx2_quantize_and_rotate :: proc(t: ^testing.T) {
	if !fitq_avx2_available() {
		return
	}
	k :: 256
	seed := u32(0x55AA1234)
	x := make([]f32, k)
	defer delete(x)
	for &v, i in x {
		v = math.cos(f32(i) * 0.21) * 2.3
	}
	x[0] = 127.0
	x[1] = 0.5
	x[2] = 1.5
	x[3] = 2.5
	x[4] = 3.5
	x[5] = -0.5
	x[6] = -1.5
	x[7] = -2.5
	x[8] = 126.5
	x[9] = -126.5
	x[10] = 1e-9
	x[11] = -1e-9
	for i in k / 2 ..< k {
		x[i] = 0
	}
	signs := make([]u32, k / 32)
	defer delete(signs)
	avx_fill(signs, &seed)
	q_ref := make([]i8, k)
	defer delete(q_ref)
	blocks_ref := make([]quant.Fitq_A8_Block, k / 128)
	defer delete(blocks_ref)
	quant.fitq_quantize_a8(x, q_ref, blocks_ref, 128)
	q_avx := make([]i8, k)
	defer delete(q_avx)
	blocks_avx := make([]quant.Fitq_A8_Block, k / 128)
	defer delete(blocks_avx)
	testing.expect(t, fitq_avx2_quantize_a8(x, q_avx, blocks_avx, 128))
	for i in 0 ..< k {
		testing.expect_value(t, q_avx[i], q_ref[i])
	}
	for b in 0 ..< k / 128 {
		testing.expect_value(t, blocks_avx[b], blocks_ref[b])
	}
	rot_ref := make([]f32, k)
	defer delete(rot_ref)
	rot_avx := make([]f32, k)
	defer delete(rot_avx)
	scratch := make([]f32, k)
	defer delete(scratch)
	fitq_rotate_in(rot_ref, x, k, 128, signs, scratch)
	testing.expect(t, fitq_avx2_rotate_in(rot_avx, x, 1, k, 128, signs))
	for i in 0 ..< k {
		tol := f32(1e-5) * (1.0 + math.abs(rot_ref[i]))
		testing.expectf(t, math.abs(rot_avx[i] - rot_ref[i]) <= tol, "rotate %d", i)
	}
	back_ref := make([]f32, k)
	defer delete(back_ref)
	back_avx := make([]f32, k)
	defer delete(back_avx)
	fitq_unrotate_out(back_ref, rot_ref, k, 128, signs, scratch)
	testing.expect(t, fitq_avx2_unrotate_out(back_avx, rot_avx, 1, k, 128, signs))
	for i in 0 ..< k {
		tol := f32(1e-5) * (1.0 + math.abs(back_ref[i]))
		testing.expectf(t, math.abs(back_avx[i] - back_ref[i]) <= tol, "unrotate %d", i)
	}
}
