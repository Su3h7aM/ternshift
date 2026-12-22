package cpu

import "core:math"
import "core:testing"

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
	assert(block_size >= 2 && (block_size & (block_size - 1)) == 0, "hadamard_apply requires power-of-two block_size >= 2")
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

@(test)
test_hadamard_involution_and_sign_modes :: proc(t: ^testing.T) {
	block_size :: 512
	width :: 1024
	rows :: 2
	n :: rows * width

	src := make([]f32, n)
	defer delete(src)
	signs := make([]f32, width)
	defer delete(signs)
	fill_random(src, 13)
	for &s, i in signs {
		s = -1.0 if (i*7 + 3) % 5 < 2 else 1.0
	}

	tmp := make([]f32, n)
	defer delete(tmp)
	out := make([]f32, n)
	defer delete(out)

	// Identity: H(H(x)) == x (out-of-place and in-place).
	hadamard_apply(tmp, src, width, block_size, nil, false)
	hadamard_apply(out, tmp, width, block_size, nil, false)
	expect_close(t, out, src, 1e-5, "hadamard identity involution")
	hadamard_apply(tmp, tmp, width, block_size, nil, false)
	expect_close(t, tmp, src, 1e-5, "hadamard identity in-place")

	// Explicit (H * D) followed by explicit-post (D * H) is the identity,
	// and explicit differs from explicit-post for non-constant signs.
	pre := make([]f32, n)
	defer delete(pre)
	post := make([]f32, n)
	defer delete(post)
	hadamard_apply(pre, src, width, block_size, signs, false)
	hadamard_apply(post, src, width, block_size, signs, true)

	diff_found := false
	for i in 0 ..< n {
		if math.abs(pre[i] - post[i]) > 1e-3 {
			diff_found = true
			break
		}
	}
	testing.expect(t, diff_found, "explicit and explicit-post must differ for non-constant signs")

	hadamard_apply(out, pre, width, block_size, signs, true)
	expect_close(t, out, src, 1e-5, "hadamard D*H(H*D(x)) == x")
	hadamard_apply(post, post, width, block_size, signs, false)
	expect_close(t, post, src, 1e-5, "hadamard H*D(D*H(x)) == x in-place")
}
