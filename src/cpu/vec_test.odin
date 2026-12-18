package cpu

import "core:math"
import "core:testing"

@(private)
rms_norm_scalar_ref :: proc(dst, src, weight: []f32, eps: f32) {
	sum := f32(0)
	for value in src {
		sum += value*value
	}
	scale := 1.0/math.sqrt_f32(sum/f32(len(src)) + eps)
	for value, i in src {
		dst[i] = value*scale*weight[i]
	}
}

@(test)
rms_norm_matches_scalar_reference :: proc(t: ^testing.T) {
	n :: 37
	src := make([]f32, n)
	defer delete(src)
	weight := make([]f32, n)
	defer delete(weight)
	fill_random(src, 7)
	fill_random(weight, 11)
	// Avoid a near-zero RMS dominating the comparison with a tiny denominator.
	for &value in src {
		value += 0.25
	}

	want := make([]f32, n)
	defer delete(want)
	rms_norm_scalar_ref(want, src, weight, 1e-5)

	got := make([]f32, n)
	defer delete(got)
	rms_norm(got, src, weight, 1e-5)
	expect_close(t, got, want, 1e-5, "rms_norm")
}

@(test)
rms_norm_is_safe_when_dst_aliases_src :: proc(t: ^testing.T) {
	n :: 64
	original := make([]f32, n)
	defer delete(original)
	weight := make([]f32, n)
	defer delete(weight)
	fill_random(original, 3)
	fill_random(weight, 5)
	for &value in original {
		value += 1.0
	}

	want := make([]f32, n)
	defer delete(want)
	rms_norm_scalar_ref(want, original, weight, 1e-5)

	in_place := make([]f32, n)
	defer delete(in_place)
	copy(in_place, original)
	rms_norm(in_place, in_place, weight, 1e-5)
	expect_close(t, in_place, want, 1e-5, "rms_norm alias")
}

@(test)
rms_norm_heads_matches_per_head_reference :: proc(t: ^testing.T) {
	n_heads :: 5
	head_dim :: 16
	n := n_heads*head_dim
	x := make([]f32, n)
	defer delete(x)
	weight := make([]f32, head_dim)
	defer delete(weight)
	fill_random(x, 19)
	fill_random(weight, 23)
	for &value in x {
		value += 0.5
	}

	want := make([]f32, n)
	defer delete(want)
	for h in 0..<n_heads {
		base := h*head_dim
		rms_norm_scalar_ref(
			want[base:base+head_dim],
			x[base:base+head_dim],
			weight,
			1e-5,
		)
	}

	got := make([]f32, n)
	defer delete(got)
	copy(got, x)
	rms_norm_heads(got, weight, n_heads, head_dim, 1e-5)
	expect_close(t, got, want, 1e-5, "rms_norm_heads")
}

@(private)
rope_scalar_ref :: proc(
	x: []f32,
	pos, n_heads, head_dim, n_rot: int,
	freq_base: f32,
	freq_factors: []f32,
) {
	half := n_rot/2
	for h in 0..<n_heads {
		base := h*head_dim
		for j in 0..<half {
			theta := f32(pos)*math.pow_f32(freq_base, -2.0*f32(j)/f32(n_rot))
			if freq_factors != nil {
				theta /= freq_factors[j]
			}
			c := math.cos_f32(theta)
			s := math.sin_f32(theta)
			x0 := x[base+j]
			x1 := x[base+half+j]
			x[base+j] = x0*c - x1*s
			x[base+half+j] = x0*s + x1*c
		}
	}
}

@(test)
rope_neox_matches_scalar_reference :: proc(t: ^testing.T) {
	n_heads :: 3
	head_dim :: 8
	n_rot :: 8
	n := n_heads*head_dim
	original := make([]f32, n)
	defer delete(original)
	fill_random(original, 31)

	got := make([]f32, n)
	defer delete(got)
	copy(got, original)
	want := make([]f32, n)
	defer delete(want)
	copy(want, original)
	rope_scalar_ref(want, 5, n_heads, head_dim, n_rot, 1e6, nil)
	rope_neox_heads(got, 5, n_heads, head_dim, n_rot, 1e6)
	expect_close(t, got, want, 1e-6, "rope_neox plain")
}

@(test)
rope_neox_applies_freq_factors :: proc(t: ^testing.T) {
	n_heads :: 2
	head_dim :: 8
	n_rot :: 8
	half :: n_rot/2
	n := n_heads*head_dim
	original := make([]f32, n)
	defer delete(original)
	fill_random(original, 37)

	factors := make([]f32, half)
	defer delete(factors)
	for &factor, i in factors {
		factor = 1.0 + f32(i)*0.5
	}

	got := make([]f32, n)
	defer delete(got)
	copy(got, original)
	want := make([]f32, n)
	defer delete(want)
	copy(want, original)
	rope_scalar_ref(want, 9, n_heads, head_dim, n_rot, 1e4, factors)
	rope_neox_heads(got, 9, n_heads, head_dim, n_rot, 1e4, factors)
	expect_close(t, got, want, 1e-6, "rope_neox factors")

	// A factor of 1e30 must make the pair an identity, which is how partial
	// RoPE checkpoints mask the tail of the rotation.
	big_factors := make([]f32, half)
	defer delete(big_factors)
	for &factor in big_factors {
		factor = 1e30
	}
	identity := make([]f32, n)
	defer delete(identity)
	copy(identity, original)
	rope_neox_heads(identity, 123, n_heads, head_dim, n_rot, 1e6, big_factors)
	expect_close(t, identity, original, 1e-6, "rope_neox masked pairs")
}

@(test)
rope_neox_leaves_partial_rotation_tail_alone :: proc(t: ^testing.T) {
	n_heads :: 2
	head_dim :: 8
	n_rot :: 4
	n := n_heads*head_dim
	original := make([]f32, n)
	defer delete(original)
	fill_random(original, 41)

	got := make([]f32, n)
	defer delete(got)
	copy(got, original)
	want := make([]f32, n)
	defer delete(want)
	copy(want, original)
	rope_scalar_ref(want, 3, n_heads, head_dim, n_rot, 1e6, nil)
	rope_neox_heads(got, 3, n_heads, head_dim, n_rot, 1e6)
	expect_close(t, got, want, 1e-6, "rope_neox partial")
	for h in 0..<n_heads {
		base := h*head_dim
		expect_exact(
			t,
			got[base+n_rot:base+head_dim],
			original[base+n_rot:base+head_dim],
			"rope_neox untouched tail",
		)
	}
}

@(test)
swiglu_matches_silu_times_up :: proc(t: ^testing.T) {
	n :: 29
	gate := make([]f32, n)
	defer delete(gate)
	up := make([]f32, n)
	defer delete(up)
	fill_random(gate, 43)
	fill_random(up, 47)
	gate_copy := make([]f32, n)
	defer delete(gate_copy)
	copy(gate_copy, gate)

	want := make([]f32, n)
	defer delete(want)
	for i in 0..<n {
		want[i] = silu(gate_copy[i])*up[i]
	}

	got := make([]f32, n)
	defer delete(got)
	swiglu(got, gate, up)
	expect_exact(t, gate, gate_copy, "swiglu does not mutate gate")
	expect_exact(t, got, want, "swiglu")
	swiglu_simd(got, gate, up)
	expect_close(t, got, want, 1e-6, "swiglu_simd")
}

@(test)
vec_add_supports_aliasing :: proc(t: ^testing.T) {
	n :: 33
	a := make([]f32, n)
	defer delete(a)
	b := make([]f32, n)
	defer delete(b)
	fill_random(a, 53)
	fill_random(b, 59)
	want := make([]f32, n)
	defer delete(want)
	for i in 0..<n {
		want[i] = a[i] + b[i]
	}

	got := make([]f32, n)
	defer delete(got)
	vec_add(got, a, b)
	expect_exact(t, got, want, "vec_add")

	copy(got, a)
	vec_add(got, got, b)
	expect_exact(t, got, want, "vec_add dst aliases a")

	copy(got, b)
	vec_add(got, a, got)
	expect_exact(t, got, want, "vec_add dst aliases b")
}

@(test)
sigmoid_mul_heads_matches_reference :: proc(t: ^testing.T) {
	n_heads :: 4
	head_dim :: 7
	n := n_heads*head_dim
	x := make([]f32, n)
	defer delete(x)
	gate := make([]f32, n_heads)
	defer delete(gate)
	fill_random(x, 61)
	fill_random(gate, 67)

	got := make([]f32, n)
	defer delete(got)
	copy(got, x)
	sigmoid_mul_heads(got, gate, n_heads, head_dim)
	for h in 0..<n_heads {
		g := 1.0/(1.0 + math.exp_f32(-gate[h]))
		for d in 0..<head_dim {
			want := x[h*head_dim+d]*g
			index := h*head_dim+d
			testing.expectf(
				t,
				math.abs(got[index]-want) < 1e-6,
				"sigmoid_mul_heads index %d got %v want %v",
				index,
				got[index],
				want,
			)
		}
	}
}

@(test)
vec_dot_and_axpy_match_scalar :: proc(t: ^testing.T) {
	n :: 37
	a := make([]f32, n)
	defer delete(a)
	b := make([]f32, n)
	defer delete(b)
	fill_random(a, 71)
	fill_random(b, 73)
	want_dot := f32(0)
	want_out := make([]f32, n)
	defer delete(want_out)
	for i in 0..<n {
		want_dot += a[i] * b[i]
		want_out[i] = a[i] - 0.5*b[i]
	}
	testing.expectf(t, math.abs(vec_dot(a, b)-want_dot) < 1e-5, "vec_dot got %v want %v", vec_dot(a, b), want_dot)
	got := make([]f32, n)
	defer delete(got)
	copy(got, a)
	vec_axpy(got, b, -0.5)
	expect_close(t, got, want_out, 1e-6, "vec_axpy")
}

@(test)
exp_max_inplace_matches_math_exp :: proc(t: ^testing.T) {
	n :: 37
	src := make([]f32, n)
	defer delete(src)
	fill_random(src, 79)
	for i in 0..<n {
		src[i] *= 8
	}
	values := make([]f32, n)
	defer delete(values)
	copy(values, src)
	peak := src[0]
	for v in src[1:] {
		peak = max(peak, v)
	}
	want_sum := f32(0)
	want := make([]f32, n)
	defer delete(want)
	for i in 0..<n {
		want[i] = math.exp_f32(src[i]-peak)
		want_sum += want[i]
	}
	got_sum := exp_max_inplace(values)
	testing.expectf(t, math.abs(got_sum - want_sum) < 1e-4*want_sum, "exp_max sum %v want %v", got_sum, want_sum)
	expect_close(t, values, want, 1e-5, "exp_max values")
}

@(test)
depthwise_conv3x3_matches_scalar :: proc(t: ^testing.T) {
	gh, gw, channels :: 4, 5, 9
	count := gh * gw * channels
	src := make([]f32, count)
	defer delete(src)
	kernel := make([]f32, 9*channels)
	defer delete(kernel)
	fill_random(src, 83)
	fill_random(kernel, 89)
	want := make([]f32, count)
	defer delete(want)
	for y in 0..<gh {
		for x in 0..<gw {
			for c in 0..<channels {
				acc := f32(0)
				for ky in 0..<3 {
					sy := y + ky - 1
					if sy < 0 || sy >= gh {
						continue
					}
					for kx in 0..<3 {
						sx := x + kx - 1
						if sx < 0 || sx >= gw {
							continue
						}
						tap := ky*3 + kx
						acc += kernel[c*9+tap] * src[(sy*gw+sx)*channels+c]
					}
				}
				want[(y*gw+x)*channels+c] = acc
			}
		}
	}
	got := make([]f32, count)
	defer delete(got)
	depthwise_conv3x3(got, src, kernel, gh, gw, channels)
	expect_close(t, got, want, 1e-5, "depthwise_conv3x3")
}

@(test)
vec_f64_accumulation_matches_scalar :: proc(t: ^testing.T) {
	n :: 19
	src := make([]f32, n)
	defer delete(src)
	fill_random(src, 53)
	acc := make([]f64, n)
	defer delete(acc)
	for _ in 0 ..< 5 {
		vec_add_f64_from_f32(acc, src)
	}
	want: [n]f64
	for _ in 0 ..< 5 {
		for value, i in src {
			want[i] += f64(value)
		}
	}
	for value, i in acc {
		testing.expect_value(t, value, want[i])
	}
	out := make([]f32, n)
	defer delete(out)
	vec_f64_to_f32(out, acc[:])
	for value, i in out {
		testing.expect_value(t, value, f32(want[i]))
	}
}
