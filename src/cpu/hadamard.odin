package cpu

import "core:math"
import "../quant"

// hadamard_apply applies the normalized Sylvester-Walsh-Hadamard transform to
// every contiguous `block_size` slice along each row of `width` elements.
//
// `dst` may alias `src` for an in-place transform. When `len(signs) > 0`:
//   - `signs_after == false` (`explicit`): multiply by `signs` before FWHT.
//   - `signs_after == true` (`explicit-post`): multiply by `signs` after FWHT.
// When `len(signs) == 0` (`identity`): apply the normalized FWHT only.
hadamard_apply :: proc(
	dst, src: []f32,
	width, block_size: int,
	signs: []f32,
	signs_after: bool,
) {
	assert(width > 0, "hadamard_apply requires width > 0")
	assert(block_size >= 1 && (block_size & (block_size - 1)) == 0, "hadamard_apply requires power-of-two block_size >= 1")
	assert(width % block_size == 0, "hadamard_apply requires width divisible by block_size")
	assert(len(src) % width == 0, "hadamard_apply requires len(src) divisible by width")
	assert(len(dst) >= len(src), "hadamard_apply dst is shorter than src")
	has_signs := len(signs) > 0
	assert(!has_signs || len(signs) >= width, "hadamard_apply signs is shorter than width")

	scale := 1.0 / math.sqrt_f32(f32(block_size))
	rows := len(src) / width
	for row in 0 ..< rows {
		row_base := row * width
		for col := 0; col < width; col += block_size {
			s := src[row_base + col:][:block_size]
			d := dst[row_base + col:][:block_size]
			if has_signs && !signs_after {
				row_signs := signs[col:][:block_size]
				for i in 0 ..< block_size {
					d[i] = s[i] * row_signs[i]
				}
			} else if raw_data(d) != raw_data(s) {
				copy(d, s)
			}

			for span := 1; span < block_size; span <<= 1 {
				step := span << 1
				for base := 0; base < block_size; base += step {
					for j in 0 ..< span {
						a := d[base + j]
						b := d[base + j + span]
						d[base + j] = a + b
						d[base + j + span] = a - b
					}
				}
			}

			if has_signs && signs_after {
				row_signs := signs[col:][:block_size]
				for i in 0 ..< block_size {
					d[i] = d[i] * scale * row_signs[i]
				}
			} else {
				for i in 0 ..< block_size {
					d[i] *= scale
				}
			}
		}
	}
}

// hadamard_apply_f64 is the FP64 form of `hadamard_apply` for original-basis weight
// restoration. Activation serving keeps the FP32 `hadamard_apply`.
hadamard_apply_f64 :: proc(
	dst, src: []f64,
	width, block_size: int,
	signs: []f64,
	signs_after: bool,
) {
	assert(width > 0)
	assert(block_size >= 1 && (block_size & (block_size - 1)) == 0)
	assert(width % block_size == 0)
	assert(len(src) % width == 0 && len(dst) >= len(src))
	has_signs := len(signs) > 0
	assert(!has_signs || len(signs) >= width)

	scale := 1.0 / math.sqrt_f64(f64(block_size))
	rows := len(src) / width
	for row in 0 ..< rows {
		row_base := row * width
		for col := 0; col < width; col += block_size {
			s := src[row_base + col:][:block_size]
			d := dst[row_base + col:][:block_size]
			if has_signs && !signs_after {
				row_signs := signs[col:][:block_size]
				for i in 0 ..< block_size {
					d[i] = s[i] * row_signs[i]
				}
			} else if raw_data(d) != raw_data(s) {
				copy(d, s)
			}

			for span := 1; span < block_size; span <<= 1 {
				step := span << 1
				for base := 0; base < block_size; base += step {
					for j in 0 ..< span {
						a := d[base + j]
						b := d[base + j + span]
						d[base + j] = a + b
						d[base + j + span] = a - b
					}
				}
			}

			if has_signs && signs_after {
				row_signs := signs[col:][:block_size]
				for i in 0 ..< block_size {
					d[i] = d[i] * scale * row_signs[i]
				}
			} else {
				for i in 0 ..< block_size {
					d[i] *= scale
				}
			}
		}
	}
}

// fitq_unrotate_weight_f64 restores original-basis weights `W = V^T W_rot U` from
// row-major rotated-basis weights `W_rot` `[n, k]`. All Hadamard butterflies run in
// FP64 with post-multiplied ±1 signs and scale `1 / sqrt(rot)`, and round to FP32 once.
// The normal activation serving path stays in `fitq_unrotate_out` (FP32).
fitq_unrotate_weight_f64 :: proc(
	dst, src: []f32,
	n, k, rot_in, rot_out: int,
	sign_in, out_signs: []u32,
) {
	assert(n > 0 && k > 0 && len(src) >= n * k && len(dst) >= n * k)
	assert(rot_in >= 1 && (rot_in & (rot_in - 1)) == 0 && k % rot_in == 0)
	assert(rot_out >= 1 && (rot_out & (rot_out - 1)) == 0 && n % rot_out == 0)
	if rot_in > 1 {
		assert(len(sign_in) >= (k + 31) / 32)
	}
	if rot_out > 1 {
		assert(len(out_signs) >= (n + 31) / 32)
	}

	// Stage 1: each row `w` becomes `w @ U` via U.inv on the row (signs after FWHT).
	rows_u := make([]f64, n * k)
	defer delete(rows_u)
	row_buf := make([]f64, max(k, n))
	defer delete(row_buf)
	sin_f64 := make([]f64, k)
	defer delete(sin_f64)
	sout_f64 := make([]f64, n)
	defer delete(sout_f64)
	if rot_in > 1 {
		for i in 0 ..< k {
			sin_f64[i] = f64(quant.fitq_sign_bit_to_f32(sign_in, i))
		}
	}
	if rot_out > 1 {
		for i in 0 ..< n {
			sout_f64[i] = f64(quant.fitq_sign_bit_to_f32(out_signs, i))
		}
	}

	for r in 0 ..< n {
		row := row_buf[:k]
		for c in 0 ..< k {
			row[c] = f64(src[r * k + c])
		}
		if rot_in > 1 {
			hadamard_apply_f64(row, row, k, rot_in, sin_f64, true)
		}
		copy(rows_u[r * k:(r + 1) * k], row)
	}

	// Stage 2: multiply `rows_u` on the left by V^T (column-wise U.inv-style pass).
	col_out := row_buf[:n]
	col_in := make([]f64, n)
	defer delete(col_in)
	for c in 0 ..< k {
		for r in 0 ..< n {
			col_in[r] = rows_u[r * k + c]
		}
		if rot_out > 1 {
			hadamard_apply_f64(col_out, col_in, n, rot_out, sout_f64, true)
		} else {
			copy(col_out, col_in)
		}
		for r in 0 ..< n {
			dst[r * k + c] = f32(col_out[r])
		}
	}
}
