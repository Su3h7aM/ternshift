package cpu

import "../quant"

// FITQ 2.0 rotation and CPU reference kernels.

// fitq_unpack_signs writes an LSB-first packed sign bitvector (`bit 1 = -1.0`)
// into `dst`.
fitq_unpack_signs :: proc "contextless" (bits: []u32, dst: []f32) {
	for i in 0 ..< len(dst) {
		dst[i] = quant.fitq_sign_bit_to_f32(bits, i)
	}
}

// fitq_rotate_in applies `U_in(x) = H_{rot_in} diag(s_in) x / sqrt(rot_in)`.
fitq_rotate_in :: proc(
	dst, src: []f32,
	k, rot_in: int,
	sign_in: []u32,
	sign_scratch: []f32,
) {
	assert(len(src) >= k && len(dst) >= k)
	if rot_in <= 1 {
		copy(dst[:k], src[:k])
		return
	}
	assert(len(sign_in) >= (k + 31) / 32 && len(sign_scratch) >= k)
	fitq_unpack_signs(sign_in, sign_scratch[:k])
	hadamard_apply(dst[:k], src[:k], k, rot_in, sign_scratch[:k], signs_after = false)
}

// fitq_unrotate_out applies `V_out^T(y) = diag(s_out) H_{rot_out} y / sqrt(rot_out)`.
fitq_unrotate_out :: proc(
	dst, src: []f32,
	n, rot_out: int,
	out_signs: []u32,
	sign_scratch: []f32,
) {
	assert(len(src) >= n && len(dst) >= n)
	if rot_out <= 1 {
		if raw_data(dst) != raw_data(src) {
			copy(dst[:n], src[:n])
		}
		return
	}
	assert(len(out_signs) >= (n + 31) / 32 && len(sign_scratch) >= n)
	fitq_unpack_signs(out_signs, sign_scratch[:n])
	hadamard_apply(dst[:n], src[:n], n, rot_out, sign_scratch[:n], signs_after = true)
}

// fitq_gemv runs the full CPU reference path for one token of a FITQ 2.0
// matrix: input rotation, block-A8 quantization, input-major tile decode and
// dot with the factored-centre epilogue, then output unrotation. All scratch
// buffers are caller-owned.
fitq_gemv :: proc(
	mat: ^quant.Fitq_Matrix,
	x: []f32,
	y: []f32,
	x_rot: []f32,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
	y_rot: []f32 = nil,
	sign_scratch: []f32 = nil,
) {
	assert(quant.fitq_valid_matrix(mat))
	assert(len(x) >= mat.k && len(y) >= mat.n)

	// FORMAT.md §4: matrices with `rot_in == 1` execute in A16 (no input rotation, no A8).
	if mat.rot_in <= 1 {
		out_buf := y[:mat.n]
		if mat.rot_out > 1 {
			assert(len(y_rot) >= mat.n)
			out_buf = y_rot[:mat.n]
		}
		quant.fitq_matvec_a16(mat, x[:mat.k], out_buf)
		if mat.rot_out > 1 {
			fitq_unrotate_out(y, out_buf, mat.n, mat.rot_out, mat.out_signs, sign_scratch)
		}
		return
	}

	when ODIN_ARCH == .amd64 {
		if fitq_avx2_available() &&
			fitq_avx2_gemv_full(mat, x, y, x_rot, a_q, a_blocks, y_rot, sign_scratch) {
			return
		}
	}

	rotated_x := x[:mat.k]
	if mat.rot_in > 1 {
		assert(len(x_rot) >= mat.k)
		fitq_rotate_in(x_rot, x, mat.k, mat.rot_in, mat.sign_in, sign_scratch)
		rotated_x = x_rot[:mat.k]
	}

	block_size := quant.fitq_a8_effective_block_size(mat.k, mat.a8_block_size)
	n_blocks := mat.k / block_size
	assert(len(a_q) >= mat.k && len(a_blocks) >= n_blocks)
	quant.fitq_quantize_a8(rotated_x, a_q[:mat.k], a_blocks[:n_blocks], block_size)

	out_buf := y[:mat.n]
	if mat.rot_out > 1 {
		assert(len(y_rot) >= mat.n)
		out_buf = y_rot[:mat.n]
	}

	quant.fitq_matvec_a8_ref(mat, a_q[:mat.k], a_blocks[:n_blocks], block_size, out_buf)

	if mat.rot_out > 1 {
		fitq_unrotate_out(y, out_buf, mat.n, mat.rot_out, mat.out_signs, sign_scratch)
	}
}

// fitq_gemv_rows runs the FITQ 2.0 path for `n_tokens` activation rows in `x`
// and writes `y` in row-major `[n_tokens, n]` order. The work buffers are
// caller-owned and sized for one token.
fitq_gemv_rows :: proc(
	mat: ^quant.Fitq_Matrix,
	x: []f32,
	y: []f32,
	n_tokens: int,
	x_rot: []f32,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
	work: []f32,
	sign_scratch: []f32,
) {
	assert(n_tokens >= 0 && len(x) >= n_tokens*mat.k && len(y) >= n_tokens*mat.n)
	assert(len(work) >= mat.n)
	for token in 0 ..< n_tokens {
		xt := x[token*mat.k:(token+1)*mat.k]
		yt := y[token*mat.n:(token+1)*mat.n]
		fitq_gemv(mat, xt, yt, x_rot, a_q, a_blocks, work[:mat.n], sign_scratch)
	}
}

// fitq_gemv_fq1p75 runs the full CPU reference path for FITQ 2.0 `fq1p75`.
fitq_gemv_fq1p75 :: proc(
	mat: ^quant.Fitq_Matrix,
	x: []f32,
	y: []f32,
	x_rot: []f32,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
	y_rot: []f32 = nil,
	sign_scratch: []f32 = nil,
) {
	assert(mat != nil && mat.code == .FQ1P75)
	fitq_gemv(mat, x, y, x_rot, a_q, a_blocks, y_rot, sign_scratch)
}

// fitq_gemv_fq2 runs the full CPU reference path for FITQ 2.0 `fq2`.
fitq_gemv_fq2 :: proc(
	mat: ^quant.Fitq_Matrix,
	x: []f32,
	y: []f32,
	x_rot: []f32,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
	y_rot: []f32 = nil,
	sign_scratch: []f32 = nil,
) {
	assert(mat != nil && mat.code == .FQ2)
	fitq_gemv(mat, x, y, x_rot, a_q, a_blocks, y_rot, sign_scratch)
}

// fitq_gemv_fq2p5 runs the full CPU reference path for FITQ 2.0 `fq2p5`.
fitq_gemv_fq2p5 :: proc(
	mat: ^quant.Fitq_Matrix,
	x: []f32,
	y: []f32,
	x_rot: []f32,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
	y_rot: []f32 = nil,
	sign_scratch: []f32 = nil,
) {
	assert(mat != nil && mat.code == .FQ2P5)
	fitq_gemv(mat, x, y, x_rot, a_q, a_blocks, y_rot, sign_scratch)
}

// fitq_gemv_fq3 runs the full CPU reference path for FITQ 2.0 `fq3`.
fitq_gemv_fq3 :: proc(
	mat: ^quant.Fitq_Matrix,
	x: []f32,
	y: []f32,
	x_rot: []f32,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
	y_rot: []f32 = nil,
	sign_scratch: []f32 = nil,
) {
	assert(mat != nil && mat.code == .FQ3)
	fitq_gemv(mat, x, y, x_rot, a_q, a_blocks, y_rot, sign_scratch)
}

// fitq_gemv_fq3_rows runs the fq3 path for `n_tokens` activation rows.
fitq_gemv_fq3_rows :: proc(
	mat: ^quant.Fitq_Matrix,
	x: []f32,
	y: []f32,
	n_tokens: int,
	x_rot: []f32,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
	work: []f32,
	sign_scratch: []f32,
) {
	assert(mat != nil && mat.code == .FQ3)
	fitq_gemv_rows(mat, x, y, n_tokens, x_rot, a_q, a_blocks, work, sign_scratch)
}
