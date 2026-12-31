package cpu

import "core:math"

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
