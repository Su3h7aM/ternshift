package cpu

import "core:math"
import "core:simd"

// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------

// Root-mean-square normalization: `dst[i] = src[i] * w[i] / sqrt(mean(src^2) + eps)`.
//
// The normalized prefix is `len(weight)` elements. `dst` may alias `src`
// because the reciprocal RMS is computed before the first write.
rms_norm :: proc(dst, src, weight: []f32, eps: f32) {
	n := len(weight)
	assert(n > 0, "rms_norm needs at least one element")
	assert(len(src) >= n, "src is shorter than the weight vector")
	assert(len(dst) >= n, "dst is shorter than the weight vector")

	sum := f32(0)
	i := 0
	acc: simd.f32x4
	for ; i+4 <= n; i += 4 {
		v := simd.from_slice(simd.f32x4, src[i:])
		acc += v*v
	}
	sum += simd.reduce_add_bisect(acc)
	for ; i < n; i += 1 {
		sum += src[i]*src[i]
	}

	scale := 1.0/math.sqrt_f32(sum/f32(n) + eps)

	i = 0
	scale_vec := simd.f32x4(scale)
	for ; i+4 <= n; i += 4 {
		v := simd.from_slice(simd.f32x4, src[i:])
		w := simd.from_slice(simd.f32x4, weight[i:])
		out := simd.to_array(v*scale_vec*w)
		dst[i+0] = out[0]
		dst[i+1] = out[1]
		dst[i+2] = out[2]
		dst[i+3] = out[3]
	}
	for ; i < n; i += 1 {
		dst[i] = src[i]*scale*weight[i]
	}
}

// Per-head RMSNorm used by LFM3 `attn_q_norm` / `attn_k_norm`: normalizes each
// contiguous `head_dim` slice of `x` in place with one shared weight vector of
// length `head_dim`.
rms_norm_heads :: proc(x, weight: []f32, n_heads, head_dim: int, eps: f32) {
	assert(len(x) >= n_heads*head_dim, "x is shorter than n_heads * head_dim")
	assert(len(weight) >= head_dim, "weight is shorter than head_dim")
	for h in 0..<n_heads {
		base := h*head_dim
		rms_norm(x[base:base+head_dim], x[base:base+head_dim], weight[:head_dim], eps)
	}
}

// ---------------------------------------------------------------------------
// Element-wise activations
// ---------------------------------------------------------------------------

// SiLU: `x * sigmoid(x)`.
silu :: proc "contextless" (x: f32) -> f32 {
	return x/(1.0 + math.exp_f32(-x))
}

// Sigmoid: `1 / (1 + exp(-x))`.
sigmoid :: proc "contextless" (x: f32) -> f32 {
	return 1.0/(1.0 + math.exp_f32(-x))
}

// SwiGLU: `dst[i] = silu(gate[i]) * up[i]`.
//
// `dst` may alias `gate` or `up` because each destination element is written
// only after its inputs were read.
swiglu :: proc(dst, gate, up: []f32) {
	n := min(len(dst), min(len(gate), len(up)))
	for i in 0..<n {
		dst[i] = silu(gate[i])*up[i]
	}
}

// `dst[i] = a[i] + b[i]`; `dst` may alias `a` or `b`.
vec_add :: proc(dst, a, b: []f32) {
	n := min(len(dst), min(len(a), len(b)))
	i := 0
	for ; i+4 <= n; i += 4 {
		av := simd.from_slice(simd.f32x4, a[i:])
		bv := simd.from_slice(simd.f32x4, b[i:])
		out := simd.to_array(av + bv)
		dst[i+0] = out[0]
		dst[i+1] = out[1]
		dst[i+2] = out[2]
		dst[i+3] = out[3]
	}
	for ; i < n; i += 1 {
		dst[i] = a[i] + b[i]
	}
}

// Applies the LFM3 attention gate in place: multiplies every element of head
// `h` in `x` by `sigmoid(gate_logits[h])`. `x` holds `n_heads * head_dim`
// elements and `gate_logits` holds `n_heads`.
sigmoid_mul_heads :: proc(x, gate_logits: []f32, n_heads, head_dim: int) {
	assert(len(x) >= n_heads*head_dim, "x is shorter than n_heads * head_dim")
	assert(len(gate_logits) >= n_heads, "gate_logits is shorter than n_heads")
	for h in 0..<n_heads {
		g := sigmoid(gate_logits[h])
		g_vec := simd.f32x4(g)
		base := h*head_dim
		d := 0
		for ; d+4 <= head_dim; d += 4 {
			v := simd.from_slice(simd.f32x4, x[base+d:])
			out := simd.to_array(v*g_vec)
			x[base+d+0] = out[0]
			x[base+d+1] = out[1]
			x[base+d+2] = out[2]
			x[base+d+3] = out[3]
		}
		for ; d < head_dim; d += 1 {
			x[base+d] *= g
		}
	}
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------

// NEOX rotary position embedding, matching llama.cpp `LLAMA_ROPE_TYPE_NEOX`.
//
// For each head, pair `(i0, i0 + half)` of the first `n_rot` dimensions is
// rotated with `theta = pos * freq_base^(-2*i0/n_rot) / freq_factors[i0]`, where
// `half = n_rot / 2`. Dimensions past `n_rot` are left untouched, which is what
// partial-RoPE checkpoints expect.
//
// `freq_factors` is the optional `rope_freqs.weight` table (length n_rot/2).
// `x` holds `n_heads * head_dim` elements.
rope_neox_heads :: proc(
	x: []f32,
	pos: int,
	n_heads, head_dim, n_rot: int,
	freq_base: f32,
	freq_factors: []f32 = nil,
) {
	assert(len(x) >= n_heads*head_dim, "x is shorter than n_heads * head_dim")
	assert(n_rot >= 0 && n_rot <= head_dim, "n_rot must be within one head")
	assert(n_rot%2 == 0, "n_rot must be even")
	assert(
		freq_factors == nil || len(freq_factors) >= n_rot/2,
		"freq_factors must cover n_rot/2 pairs",
	)

	half := n_rot/2
	if half == 0 {
		return
	}
	pos_f := f32(pos)
	rot_f := f32(n_rot)
	for j in 0..<half {
		theta := pos_f*math.pow_f32(freq_base, -2.0*f32(j)/rot_f)
		if freq_factors != nil {
			theta /= freq_factors[j]
		}
		c := math.cos_f32(theta)
		s := math.sin_f32(theta)
		for h in 0..<n_heads {
			base := h*head_dim
			x0 := x[base+j]
			x1 := x[base+half+j]
			x[base+j] = x0*c - x1*s
			x[base+half+j] = x0*s + x1*c
		}
	}
}
