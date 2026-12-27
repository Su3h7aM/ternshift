package cpu

import "core:math"
import "core:testing"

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
