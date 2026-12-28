package cpu

import "core:math"
import "core:simd"
import tensor "../tensor"
import "../tracy"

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
	acc: simd.f32x8
	for ; i+8 <= n; i += 8 {
		v := simd.from_slice(simd.f32x8, src[i:])
		acc += v*v
	}
	sum += simd.reduce_add_bisect(acc)
	for ; i < n; i += 1 {
		sum += src[i]*src[i]
	}

	scale := 1.0/math.sqrt_f32(sum/f32(n) + eps)

	i = 0
	scale_vec := simd.f32x8(scale)
	for ; i+8 <= n; i += 8 {
		v := simd.from_slice(simd.f32x8, src[i:])
		w := simd.from_slice(simd.f32x8, weight[i:])
		out := simd.to_array(v*scale_vec*w)
		for lane in 0..<8 {
			dst[i+lane] = out[lane]
		}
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

// Fast SIMD exp for four f32 lanes. Range reduction to r in [-ln2/2, ln2/2]
// with a degree-6 polynomial and an exponent built from the rounded power of
// two; max relative error is below 2e-7 over the clamped domain.
@(private)
exp4 :: proc(x: simd.f32x4) -> simd.f32x4 {
	LOG2E :: 1.4426950408889634
	LN2 :: 0.6931471805599453
	MAGIC :: 12582912.0 // 1.5 * 2^23
	MAGIC_BITS :: u32(0x4B400000)
	xc := simd.clamp(x, simd.f32x4(-80.0), simd.f32x4(80.0))
	n := simd.nearest(xc * simd.f32x4(LOG2E))
	r := xc - n * simd.f32x4(LN2)
	p := (((((simd.f32x4(1.0 / 720.0) * r + simd.f32x4(1.0 / 120.0)) * r +
		simd.f32x4(1.0 / 24.0)) * r + simd.f32x4(1.0 / 6.0)) * r +
		simd.f32x4(0.5)) * r + simd.f32x4(1.0)) * r + simd.f32x4(1.0)
	bits := simd.to_bits(n + simd.f32x4(MAGIC))
	shift := simd.u32x4{23, 23, 23, 23}
	exp_bits := simd.shl(
		bits - simd.u32x4{MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS} + simd.u32x4{127, 127, 127, 127},
		shift,
	)
	return transmute(simd.f32x4)exp_bits * p
}

// Eight-lane form of exp4 for serial row kernels.
@(private)
exp8 :: proc(x: simd.f32x8) -> simd.f32x8 {
	LOG2E :: 1.4426950408889634
	LN2 :: 0.6931471805599453
	MAGIC :: 12582912.0
	MAGIC_BITS :: u32(0x4B400000)
	xc := simd.clamp(x, simd.f32x8(-80.0), simd.f32x8(80.0))
	n := simd.nearest(xc * simd.f32x8(LOG2E))
	r := xc - n * simd.f32x8(LN2)
	p := (((((simd.f32x8(1.0 / 720.0) * r + simd.f32x8(1.0 / 120.0)) * r +
		simd.f32x8(1.0 / 24.0)) * r + simd.f32x8(1.0 / 6.0)) * r +
		simd.f32x8(0.5)) * r + simd.f32x8(1.0)) * r + simd.f32x8(1.0)
	bits := simd.to_bits(n + simd.f32x8(MAGIC))
	shift := simd.u32x8{23, 23, 23, 23, 23, 23, 23, 23}
	exp_bits := simd.shl(
		bits - simd.u32x8{MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS, MAGIC_BITS} +
			simd.u32x8{127, 127, 127, 127, 127, 127, 127, 127},
		shift,
	)
	return transmute(simd.f32x8)exp_bits * p
}

// Dot product of two f32 slices.
vec_dot :: proc(a, b: []f32) -> f32 {
	n := min(len(a), len(b))
	i := 0
	sum := f32(0)
	when AVX2_KERNELS {
		acc8 := simd.f32x8(0)
		for ; i+8 <= n; i += 8 {
			av := simd.from_slice(simd.f32x8, a[i:])
			bv := simd.from_slice(simd.f32x8, b[i:])
			acc8 += av * bv
		}
		sum += simd.reduce_add_bisect(acc8)
	}
	acc := simd.f32x4(0)
	for ; i+4 <= n; i += 4 {
		av := simd.from_slice(simd.f32x4, a[i:])
		bv := simd.from_slice(simd.f32x4, b[i:])
		acc += av * bv
	}
	sum += simd.reduce_add_bisect(acc)
	for ; i < n; i += 1 {
		sum += a[i] * b[i]
	}
	return sum
}

// dst[i] += scale * src[i].
vec_axpy :: proc(dst, src: []f32, scale: f32) {
	n := min(len(dst), len(src))
	i := 0
	when AVX2_KERNELS {
		sv8 := simd.f32x8(scale)
		for ; i+8 <= n; i += 8 {
			dv := simd.from_slice(simd.f32x8, dst[i:])
			xv := simd.from_slice(simd.f32x8, src[i:])
			out := simd.to_array(dv + xv * sv8)
			#unroll for lane in 0..<8 {
				dst[i+lane] = out[lane]
			}
		}
	}
	sv := simd.f32x4(scale)
	for ; i+4 <= n; i += 4 {
		dv := simd.from_slice(simd.f32x4, dst[i:])
		xv := simd.from_slice(simd.f32x4, src[i:])
		out := simd.to_array(dv + xv * sv)
		dst[i+0] = out[0]
		dst[i+1] = out[1]
		dst[i+2] = out[2]
		dst[i+3] = out[3]
	}
	for ; i < n; i += 1 {
		dst[i] += src[i] * scale
	}
}

// v[i] = exp(v[i] - max(v)) in place, returning the sum of the exponentials.
exp_max_inplace :: proc(v: []f32) -> f32 {
	n := len(v)
	if n == 0 {
		return 0
	}
	peak := v[0]
	for value in v[1:] {
		peak = max(peak, value)
	}
	total := f32(0)
	peakv := simd.f32x4(peak)
	acc := simd.f32x4(0)
	i := 0
	for ; i+4 <= n; i += 4 {
		e := exp4(simd.from_slice(simd.f32x4, v[i:]) - peakv)
		acc += e
		out := simd.to_array(e)
		v[i+0] = out[0]
		v[i+1] = out[1]
		v[i+2] = out[2]
		v[i+3] = out[3]
	}
	total = simd.reduce_add_bisect(acc)
	for ; i < n; i += 1 {
		e := math.exp_f32(v[i] - peak)
		v[i] = e
		total += e
	}
	return total
}

// SwiGLU: `dst[i] = silu(gate[i]) * up[i]`.
//
// `dst` may alias `gate` or `up` because each destination element is written
// only after its inputs were read. This exact scalar path is what the golden
// CPU model and speech codec depend on; `swiglu_simd` is the vectorized form
// for vision encoders and other latency-sensitive callers.
swiglu :: proc(dst, gate, up: []f32) {
	n := min(len(dst), min(len(gate), len(up)))
	i := 0
	for ; i+4 <= n; i += 4 {
		g := simd.from_slice(simd.f32x4, gate[i:])
		u := simd.from_slice(simd.f32x4, up[i:])
		ga := simd.to_array(g)
		ua := simd.to_array(u)
		out := simd.f32x4{
			silu(ga[0])*ua[0],
			silu(ga[1])*ua[1],
			silu(ga[2])*ua[2],
			silu(ga[3])*ua[3],
		}
		oa := simd.to_array(out)
		dst[i+0] = oa[0]
		dst[i+1] = oa[1]
		dst[i+2] = oa[2]
		dst[i+3] = oa[3]
	}
	for ; i < n; i += 1 {
		dst[i] = silu(gate[i])*up[i]
	}
}

// swiglu_simd is the vectorized SwiGLU with a fast exp approximation; its
// maximum relative error is below 1e-6. `dst` may alias `gate` or `up`.
swiglu_simd :: proc(dst, gate, up: []f32) {
	n := min(len(dst), min(len(gate), len(up)))
	one := simd.f32x8(1.0)
	i := 0
	for ; i+8 <= n; i += 8 {
		g := simd.from_slice(simd.f32x8, gate[i:])
		u := simd.from_slice(simd.f32x8, up[i:])
		sig := one / (one + exp8(-g))
		out := simd.to_array(g * sig * u)
		for lane in 0..<8 {
			dst[i+lane] = out[lane]
		}
	}
	for ; i < n; i += 1 {
		dst[i] = silu(gate[i]) * up[i]
	}
}

// Depthwise 3x3 cross-correlation with zero padding over a `gh x gw` grid of
// `n`-channel pixels. `kernel` is channel-major `[n][3][3]`.
depthwise_conv3x3 :: proc(dst, src, kernel: []f32, gh, gw, n: int) {
	assert(len(dst) >= gh*gw*n && len(src) >= gh*gw*n && len(kernel) >= 9*n)
	when AVX2_KERNELS {
		zero := simd.f32x8(0)
		c := 0
		for ; c+8 <= n; c += 8 {
			weights: [9]simd.f32x8
			for tap in 0..<9 {
				weights[tap] = simd.f32x8{
					kernel[(c+0)*9 + tap], kernel[(c+1)*9 + tap],
					kernel[(c+2)*9 + tap], kernel[(c+3)*9 + tap],
					kernel[(c+4)*9 + tap], kernel[(c+5)*9 + tap],
					kernel[(c+6)*9 + tap], kernel[(c+7)*9 + tap],
				}
			}
			for y in 0..<gh {
				for x in 0..<gw {
					acc := zero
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
							row := simd.from_slice(simd.f32x8, src[(sy*gw + sx)*n + c:])
							acc += weights[ky*3 + kx] * row
						}
					}
					out := simd.to_array(acc)
					base := (y*gw + x)*n + c
					#unroll for lane in 0..<8 {
						dst[base+lane] = out[lane]
					}
				}
			}
		}
		for ; c < n; c += 1 {
			for y in 0..<gh {
				for x in 0..<gw {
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
							acc += kernel[c*9 + tap]*src[(sy*gw + sx)*n + c]
						}
					}
					dst[(y*gw + x)*n + c] = acc
				}
			}
		}
	} else {
		zero := simd.f32x4(0)
		c := 0
		for ; c+4 <= n; c += 4 {
			for y in 0..<gh {
				for x in 0..<gw {
					acc := zero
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
							row := simd.from_slice(simd.f32x4, src[(sy*gw + sx)*n + c:])
							w := simd.f32x4 {
								kernel[(c+0)*9 + tap], kernel[(c+1)*9 + tap],
								kernel[(c+2)*9 + tap], kernel[(c+3)*9 + tap],
							}
							acc += w * row
						}
					}
					out := simd.to_array(acc)
					base := (y*gw + x)*n + c
					dst[base+0] = out[0]
					dst[base+1] = out[1]
					dst[base+2] = out[2]
					dst[base+3] = out[3]
				}
			}
		}
		for ; c < n; c += 1 {
			for y in 0..<gh {
				for x in 0..<gw {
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
							acc += kernel[c*9 + tap]*src[(sy*gw + sx)*n + c]
						}
					}
					dst[(y*gw + x)*n + c] = acc
				}
			}
		}
	}
}
// `dst[i] = a[i] + b[i]`; `dst` may alias `a` or `b`.
vec_add :: proc(dst, a, b: []f32) {
	n := min(len(dst), min(len(a), len(b)))
	i := 0
	for ; i+8 <= n; i += 8 {
		av := simd.from_slice(simd.f32x8, a[i:])
		bv := simd.from_slice(simd.f32x8, b[i:])
		out := simd.to_array(av + bv)
		for lane in 0..<8 {
			dst[i+lane] = out[lane]
		}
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
		g8 := simd.f32x8(g)
		for ; d+8 <= head_dim; d += 8 {
			v := simd.from_slice(simd.f32x8, x[base+d:])
			out := simd.to_array(v*g8)
			for lane in 0..<8 {
				x[base+d+lane] = out[lane]
			}
		}
		for ; d + 4 <= head_dim; d += 4 {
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

// `acc[i] += f64(src[i])`, four lanes at a time, for a fixed-point-style
// accumulation such as the speech feedback embedding sum. `acc` and `src` may
// have different lengths; the shorter one bounds the update.
vec_add_f64_from_f32 :: proc(acc: []f64, src: []f32) {
	n := min(len(acc), len(src))
	i := 0
	for ; i+4 <= n; i += 4 {
		a := simd.f64x4{acc[i], acc[i+1], acc[i+2], acc[i+3]}
		v := simd.f64x4{f64(src[i]), f64(src[i+1]), f64(src[i+2]), f64(src[i+3])}
		out := simd.to_array(a + v)
		acc[i+0] = out[0]
		acc[i+1] = out[1]
		acc[i+2] = out[2]
		acc[i+3] = out[3]
	}
	for ; i < n; i += 1 {
		acc[i] += f64(src[i])
	}
}

// Converts `src` f64 values to f32 four at a time.
vec_f64_to_f32 :: proc(dst: []f32, src: []f64) {
	n := min(len(dst), len(src))
	i := 0
	for ; i+4 <= n; i += 4 {
		v := simd.f64x4{src[i], src[i+1], src[i+2], src[i+3]}
		va := simd.to_array(v)
		dst[i+0] = f32(va[0])
		dst[i+1] = f32(va[1])
		dst[i+2] = f32(va[2])
		dst[i+3] = f32(va[3])
	}
	for ; i < n; i += 1 {
		dst[i] = f32(src[i])
	}
}

// In-place SiLU over `x`. Each vector lane uses the scalar exp; the loop is
// unrolled by four so the compiler keeps the lanes independent.
silu_inplace_range :: proc(x: []f32) {
	one := simd.f32x4(1.0)
	i := 0
	for ; i+4 <= len(x); i += 4 {
		v := simd.from_slice(simd.f32x4, x[i:])
		out := simd.to_array(v/(one + exp4(-v)))
		x[i+0] = out[0]
		x[i+1] = out[1]
		x[i+2] = out[2]
		x[i+3] = out[3]
	}
	for ; i < len(x); i += 1 {
		v := x[i]
		x[i] = silu(v)
	}
}

silu_inplace :: proc(x: []f32) {
	silu_inplace_range(x)
}

@(private)
Silu_Job :: struct {
	x:        []f32,
	per_item: int,
}

@(private)
silu_pool_body :: proc(start, end, _: int, data: rawptr) {
	job := (^Silu_Job)(data)
	for item in start..<end {
		lo := item*job.per_item
		hi := min(lo + job.per_item, len(job.x))
		silu_inplace_range(job.x[lo:hi])
	}
}

silu_inplace_pooled :: proc(x: []f32, pool: ^tensor.Thread_Pool) {
	tracy.zone("cpu.silu_pooled")
	ITEM :: 1024
	items := (len(x) + ITEM - 1)/ITEM
	if pool == nil || pool.num_threads <= 1 || items < pool.num_threads*2 {
		silu_inplace_range(x)
		return
	}
	job := Silu_Job{x = x, per_item = ITEM}
	tensor.parallel_for(pool, items, rawptr(&job), silu_pool_body)
}

// dst[i] += src[i], vectorized.
vec_add_inplace :: proc(dst, src: []f32) {
	n := min(len(dst), len(src))
	i := 0
	for ; i+4 <= n; i += 4 {
		a := simd.from_slice(simd.f32x4, dst[i:])
		b := simd.from_slice(simd.f32x4, src[i:])
		out := simd.to_array(a + b)
		dst[i+0] = out[0]
		dst[i+1] = out[1]
		dst[i+2] = out[2]
		dst[i+3] = out[3]
	}
	for ; i < n; i += 1 {
		dst[i] += src[i]
	}
}

// dst[i] += bias[i % width], vectorized over whole rows.
bias_add_inplace :: proc(dst, bias: []f32) {
	width := len(bias)
	if width == 0 {
		return
	}
	for row := 0; row+width <= len(dst); row += width {
		vec_add_inplace(dst[row:row+width], bias)
	}
}

// In-place exact GELU using the f64 erf; kept scalar for the rare projector
// path, where it is not hot.
gelu_erf_inplace :: proc(x: []f32) {
	for &v in x {
		v = f32(0.5*f64(v)*(1 + math.erf(f64(v)/math.SQRT_TWO)))
	}
}

// Vectorized GELU(erf) with the Abramowitz-Stegun 7.1.26 erf approximation
// (max error about 1.5e-7 before the fast exp) for encoder projectors.
gelu_erf_simd_inplace :: proc(x: []f32) {
	one := simd.f32x4(1.0)
	half := simd.f32x4(0.5)
	inv_sqrt2 := simd.f32x4(0.7071067811865476)
	i := 0
	for ; i+4 <= len(x); i += 4 {
		v := simd.from_slice(simd.f32x4, x[i:])
		z := v * inv_sqrt2
		az := simd.abs(z)
		t := one / (one + simd.f32x4(0.3275911)*az)
		poly := ((((simd.f32x4(1.061405429)*t + simd.f32x4(-1.453152027))*t +
			simd.f32x4(1.421413741))*t + simd.f32x4(-0.284496736))*t +
			simd.f32x4(0.254829592))*t
		erf_abs := one - poly*exp4(-(az*az))
		e := simd.copysign(erf_abs, z)
		out := simd.to_array(half*v*(one + e))
		x[i+0] = out[0]
		x[i+1] = out[1]
		x[i+2] = out[2]
		x[i+3] = out[3]
	}
	for ; i < len(x); i += 1 {
		v := x[i]
		x[i] = f32(0.5*f64(v)*(1 + math.erf(f64(v)/math.SQRT_TWO)))
	}
}
