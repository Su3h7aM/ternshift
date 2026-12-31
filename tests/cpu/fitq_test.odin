package cpu

import "core:math"
import "core:testing"
import "../quant"

@(test)
test_fitq_gemv_fq2p5_with_hadamard_rotation :: proc(t: ^testing.T) {
	n :: 32
	k :: 256
	n_tiles := n / quant.FITQ_TILE_SIDE
	k_tiles := k / quant.FITQ_TILE_SIDE
	streams := make([]u32, k_tiles * n_tiles * 20)
	defer delete(streams)
	seed := u32(0xCAFEBABE)
	for &w in streams {
		seed = seed * 1664525 + 1013904223
		w = seed
	}
	s_row := make([]f32, n)
	defer delete(s_row)
	for r in 0 ..< n {
		s_row[r] = 0.04 + f32(r) * 0.005
	}
	sign_in := make([]u32, (k + 31) / 32)
	defer delete(sign_in)
	for &w, i in sign_in {
		w = 0xA55A3CC3 ~ u32(i * 0x1F1F1F1F)
	}
	out_signs := make([]u32, (n + 31) / 32)
	defer delete(out_signs)
	out_signs[0] = 0x96695AA5

	mat := quant.Fitq_Matrix {
		code          = .FQ2P5,
		n             = n,
		k             = k,
		unit          = quant.FITQ_SPECS[.FQ2P5].default_unit,
		rot_in        = 128,
		rot_out       = 32,
		a8_block_size = 128,
		streams       = streams,
		s_row         = s_row,
		sign_in       = sign_in,
		out_signs     = out_signs,
	}

	x := make([]f32, k)
	defer delete(x)
	for i in 0 ..< k {
		x[i] = math.cos(f32(i) * 0.13) * 1.7
	}

	x_rot := make([]f32, k)
	defer delete(x_rot)
	a_q := make([]i8, k)
	defer delete(a_q)
	a_blocks := make([]quant.Fitq_A8_Block, k / 128)
	defer delete(a_blocks)
	y := make([]f32, n)
	defer delete(y)
	y_rot := make([]f32, n)
	defer delete(y_rot)
	sign_scratch := make([]f32, max(n, k))
	defer delete(sign_scratch)

	fitq_gemv_fq2p5(&mat, x, y, x_rot, a_q, a_blocks, y_rot, sign_scratch)

	// Reference: rotate x, quantize A8, compute W_tilde * a directly, unrotate y.
	q_row := make([]u8, k)
	defer delete(q_row)
	y_ref_rot := make([]f32, n)
	defer delete(y_ref_rot)
	for r in 0 ..< n {
		quant.fitq_decode_row_fq2p5(&mat, r, q_row)
		acc: f32
		for c in 0 ..< k {
			blk := c / 128
			w_val := ((f32(q_row[c]) - 22.5) * mat.unit) * s_row[r]
			a_val := a_blocks[blk].scale * f32(a_q[c])
			acc += w_val * a_val
		}
		y_ref_rot[r] = acc
	}
	y_ref := make([]f32, n)
	defer delete(y_ref)
	fitq_unrotate_out(y_ref, y_ref_rot, n, mat.rot_out, mat.out_signs, sign_scratch)

	for r in 0 ..< n {
		tol := f32(1e-4) * (1.0 + math.abs(y_ref[r]))
		testing.expectf(t, math.abs(y[r] - y_ref[r]) <= tol, "row %d mismatch: got %f want %f", r, y[r], y_ref[r])
	}
}
