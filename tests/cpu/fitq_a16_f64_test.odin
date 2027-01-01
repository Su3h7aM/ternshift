package cpu

import "core:math"
import "core:testing"
import "../quant"

@(private)
make_fitq_test_matrix :: proc(n, k, rot_in, rot_out, bs: int) -> quant.Fitq_Matrix {
	spec := quant.FITQ_SPECS[.FQ4]
	streams := make([]u32, (k / quant.FITQ_TILE_SIDE) * (n / quant.FITQ_TILE_SIDE) * spec.words_per_tile)
	seed := u32(0x31415926 + k + n)
	for &w in streams {
		seed = seed * 1664525 + 1013904223
		w = seed
	}
	s_row := make([]f32, n)
	for i in 0 ..< n {
		s_row[i] = 0.02 + f32((i * 3) % 13) * 0.003
	}
	sign_in := make([]u32, (k + 31) / 32)
	out_signs := make([]u32, (n + 31) / 32)
	for i in 0 ..< len(sign_in) {
		sign_in[i] = 0xA5A5_5A5A ~ u32(i * 0x01010101)
	}
	for i in 0 ..< len(out_signs) {
		out_signs[i] = 0x5A5A_A5A5 ~ u32(i * 0x03030303)
	}
	return quant.Fitq_Matrix{
		code          = .FQ4,
		n             = n,
		k             = k,
		unit          = spec.default_unit,
		rot_in        = rot_in,
		rot_out       = rot_out,
		a8_block_size = bs,
		streams       = streams,
		s_row         = s_row,
		sign_in       = sign_in,
		out_signs     = out_signs,
	}
}

@(private)
free_fitq_test_matrix :: proc(mat: ^quant.Fitq_Matrix) {
	delete(mat.streams)
	delete(mat.s_row)
	delete(mat.sign_in)
	delete(mat.out_signs)
}

@(private)
decode_fitq_weights :: proc(mat: ^quant.Fitq_Matrix, dst: []f32) {
	spec := quant.FITQ_SPECS[mat.code]
	n_tiles := mat.n / quant.FITQ_TILE_SIDE
	k_tiles := mat.k / quant.FITQ_TILE_SIDE
	tile_q: [quant.FITQ_TILE_ELEMENTS]u8
	for kt in 0 ..< k_tiles {
		for nt in 0 ..< n_tiles {
			off := quant.fitq_tile_offset(kt, nt, n_tiles, spec.words_per_tile)
			quant.fitq_decode_tile(mat.code, mat.streams[off:off + spec.words_per_tile], &tile_q)
			for rl in 0 ..< 16 {
				for c in 0 ..< 16 {
					r := nt * 16 + rl
					col := kt * 16 + c
					dst[r * mat.k + col] = ((f32(tile_q[rl * 16 + c]) - spec.centre) * mat.unit) * mat.s_row[r]
				}
			}
		}
	}
}

@(test)
test_fitq_gemv_rot_in_one_uses_a16 :: proc(t: ^testing.T) {
	n :: 64
	k :: 256
	for rot_out in ([]int{1, 64}) {
		mat := make_fitq_test_matrix(n, k, 1, rot_out, 128)
		defer free_fitq_test_matrix(&mat)

		w := make([]f32, n * k)
		defer delete(w)
		decode_fitq_weights(&mat, w)

		x := make([]f32, k)
		defer delete(x)
		for i in 0 ..< k {
			// Fine steps around 1 LSB of an INT8 block: A8 rounding loses these differences.
			x[i] = math.sin(f32(i) * 0.37) * 2.0 + 0.003 * f32(i % 7 - 3)
		}

		y := make([]f32, n)
		defer delete(y)
		y_rot := make([]f32, n)
		defer delete(y_rot)
		sign_scratch := make([]f32, max(k, n))
		defer delete(sign_scratch)
		// A16 never touches x_rot, a_q or a_blocks, so they can be nil.
		fitq_gemv(&mat, x, y, nil, nil, nil, y_rot, sign_scratch)

		ref := make([]f32, n)
		defer delete(ref)
		for r in 0 ..< n {
			acc: f64
			for c in 0 ..< k {
				acc += f64(w[r * k + c]) * f64(x[c])
			}
			ref[r] = f32(acc)
		}
		if rot_out > 1 {
			signs := make([]f32, n)
			defer delete(signs)
			for i in 0 ..< n {
				signs[i] = quant.fitq_sign_bit_to_f32(mat.out_signs, i)
			}
			tmp := make([]f32, n)
			defer delete(tmp)
			hadamard_apply(tmp, ref, n, rot_out, signs, true)
			copy(ref, tmp)
		}
		for r in 0 ..< n {
			tol := f32(1e-4) * (1.0 + math.abs(ref[r]))
			testing.expectf(t, math.abs(y[r] - ref[r]) <= tol, "rot_out=%d row %d: got %f want %f", rot_out, r, y[r], ref[r])
		}
	}
}

@(test)
test_fitq_gemv_whole_token_and_small_blocks :: proc(t: ^testing.T) {
	n :: 64
	k :: 384
	for bs in ([]int{quant.FITQ_A8_WHOLE_TOKEN, 32}) {
		mat := make_fitq_test_matrix(n, k, 128, 1, bs)
		defer free_fitq_test_matrix(&mat)

		x := make([]f32, k)
		defer delete(x)
		for i in 0 ..< k {
			x[i] = math.cos(f32(i) * 0.19) * 2.5
		}
		eff_bs := quant.fitq_a8_effective_block_size(k, bs)
		nb := k / eff_bs
		x_rot := make([]f32, k)
		defer delete(x_rot)
		aq := make([]i8, k)
		defer delete(aq)
		blocks := make([]quant.Fitq_A8_Block, nb)
		defer delete(blocks)
		sign_scratch := make([]f32, max(k, n))
		defer delete(sign_scratch)

		got := make([]f32, n)
		defer delete(got)
		fitq_gemv(&mat, x, got, x_rot, aq, blocks, nil, sign_scratch)

		fitq_rotate_in(x_rot, x, k, mat.rot_in, mat.sign_in, sign_scratch)
		quant.fitq_quantize_a8(x_rot, aq, blocks, eff_bs)
		want := make([]f32, n)
		defer delete(want)
		quant.fitq_matvec_a8_ref(&mat, aq, blocks, eff_bs, want)
		for r in 0 ..< n {
			tol := f32(2e-3) * (1.0 + math.abs(want[r]))
			testing.expectf(t, math.abs(got[r] - want[r]) <= tol, "bs=%d row %d: got %f want %f", eff_bs, r, got[r], want[r])
		}
	}
}

@(private)
sylvester_hadamard_f64 :: proc(size: int) -> []f64 {
	h := make([]f64, size * size)
	h[0] = 1.0
	for span := 1; span < size; span *= 2 {
		for r in 0 ..< span {
			for c in 0 ..< span {
				v := h[r * size + c]
				h[r * size + c + span] = v
				h[(r + span) * size + c] = v
				h[(r + span) * size + c + span] = -v
			}
		}
	}
	scale := 1.0 / math.sqrt_f64(f64(size))
	for &v in h {
		v *= scale
	}
	return h
}

@(test)
test_fitq_unrotate_weight_f64_matches_dense_reference :: proc(t: ^testing.T) {
	n :: 64
	k :: 128
	rot_in :: 64
	rot_out :: 32

	mat := make_fitq_test_matrix(n, k, rot_in, rot_out, 128)
	defer free_fitq_test_matrix(&mat)
	src := make([]f32, n * k)
	defer delete(src)
	seed := u32(0x7F4A7C15)
	for &v in src {
		seed = seed * 1664525 + 1013904223
		v = f32(i32(seed >> 8) % 2000) * 0.001 - 1.0
	}

	// Build U = H_in * diag(s_in) and V^T = diag(s_out) * H_out in FP64.
	hin := sylvester_hadamard_f64(rot_in)
	defer delete(hin)
	hout := sylvester_hadamard_f64(rot_out)
	defer delete(hout)
	u_mat := make([]f64, k * k)
	defer delete(u_mat)
	vt_mat := make([]f64, n * n)
	defer delete(vt_mat)
	for b0 := 0; b0 < k; b0 += rot_in {
		for i in 0 ..< rot_in {
			for j in 0 ..< rot_in {
				sin := f64(quant.fitq_sign_bit_to_f32(mat.sign_in, b0 + j))
				u_mat[(b0 + i) * k + (b0 + j)] = hin[i * rot_in + j] * sin
			}
		}
	}
	for b0 := 0; b0 < n; b0 += rot_out {
		for i in 0 ..< rot_out {
			sout := f64(quant.fitq_sign_bit_to_f32(mat.out_signs, b0 + i))
			for j in 0 ..< rot_out {
				vt_mat[(b0 + i) * n + (b0 + j)] = sout * hout[i * rot_out + j]
			}
		}
	}

	tmp := make([]f64, n * k)
	defer delete(tmp)
	for r in 0 ..< n {
		for c in 0 ..< k {
			acc: f64
			for j in 0 ..< k {
				acc += f64(src[r * k + j]) * u_mat[j * k + c]
			}
			tmp[r * k + c] = acc
		}
	}
	ref := make([]f64, n * k)
	defer delete(ref)
	for r in 0 ..< n {
		for c in 0 ..< k {
			acc: f64
			for j in 0 ..< n {
				acc += vt_mat[r * n + j] * tmp[j * k + c]
			}
			ref[r * k + c] = acc
		}
	}

	got64 := make([]f32, n * k)
	defer delete(got64)
	fitq_unrotate_weight_f64(got64, src, n, k, rot_in, rot_out, mat.sign_in, mat.out_signs)

	// FP32 row-then-column unrotation for comparison of precision.
	got32 := make([]f32, n * k)
	defer delete(got32)
	row_f32 := make([]f32, max(k, n))
	defer delete(row_f32)
	sin_f32 := make([]f32, k)
	defer delete(sin_f32)
	sout_f32 := make([]f32, n)
	defer delete(sout_f32)
	for i in 0 ..< k {
		sin_f32[i] = quant.fitq_sign_bit_to_f32(mat.sign_in, i)
	}
	for i in 0 ..< n {
		sout_f32[i] = quant.fitq_sign_bit_to_f32(mat.out_signs, i)
	}
	for r in 0 ..< n {
		hadamard_apply(row_f32[:k], src[r*k:(r+1)*k], k, rot_in, sin_f32, true)
		copy(got32[r*k:(r+1)*k], row_f32[:k])
	}
	col_in := make([]f32, n)
	defer delete(col_in)
	col_out := make([]f32, n)
	defer delete(col_out)
	for c in 0 ..< k {
		for r in 0 ..< n {
			col_in[r] = got32[r * k + c]
		}
		hadamard_apply(col_out, col_in, n, rot_out, sout_f32, true)
		for r in 0 ..< n {
			got32[r * k + c] = col_out[r]
		}
	}

	max_err64 := f32(0)
	max_err32 := f32(0)
	for i in 0 ..< n * k {
		r := f32(ref[i])
		max_err64 = max(max_err64, math.abs(got64[i] - r))
		max_err32 = max(max_err32, math.abs(got32[i] - r))
	}
	testing.expectf(t, max_err64 <= 5e-6, "FP64 unrotation error %e too large", max_err64)
	testing.expectf(t, max_err64 < max_err32, "FP64 error %e must beat FP32 error %e", max_err64, max_err32)
}
