package cpu

import "core:simd"

// LFM3 short convolution ("ShortConv"), a causal depthwise conv1d with a
// persistent state buffer.
//
// GGML stores the kernel as `shortconv.conv.weight` of shape `{l_cache, d_inner}`
// (channel-major: `weight[ch*l_cache + tap]`). The hot kernels here want the
// transposed, tap-major layout `[l_cache][d_inner]` so one `#simd` group can
// spread across channels; shortconv_transpose_weight converts once at load
// time. `d_conv = l_cache - 1` state taps are carried between tokens.
//
// Layout contract (all kernels and tests follow it):
//
//	conv_state   [d_conv][d_inner], conv_state[tap*d_inner + ch]
//	             tap 0 is the oldest sample, tap d_conv-1 the newest.
//	conv_weight  [l_cache][d_inner], conv_weight[tap*d_inner + ch]
//	bcx          [3*d_inner] = B (0..d), C (d..2d), x (2d..3d), as produced
//	             by LFM3 shortconv.in_proj.
//	out          [d_inner], out[ch] = C[ch] * conv1d(B[ch]*x[ch])[ch].
//
// Tap l_cache-1 (index d_conv) is the current input, matching
// `ggml_ssm_conv`'s `y[ch] = Σ_{i0=0..6} s[i0+t][ch] * cw[i0][ch]`.

// Transposes a channel-major GGML kernel `src[ch*l_cache + tap]` into the
// tap-major `dst[tap*d_inner + ch]` layout the ShortConv kernels consume.
shortconv_transpose_weight :: proc(dst, src: []f32, d_inner, l_cache: int) {
	assert(d_inner >= 0 && l_cache > 0, "invalid ShortConv dimensions")
	assert(len(src) >= d_inner*l_cache, "src is too short")
	assert(len(dst) >= d_inner*l_cache, "dst is too short")
	for ch in 0..<d_inner {
		for tap in 0..<l_cache {
			dst[tap*d_inner+ch] = src[ch*l_cache+tap]
		}
	}
}

// Advances the ShortConv state by one token and writes `out`.
//
// `conv_state` is `[d_conv][d_inner]` and is updated in place: the oldest tap is
// dropped and `B*x` is pushed as the newest. `conv_weight` is tap-major
// `[l_cache][d_inner]` (see the header contract).
shortconv_step :: proc(
	conv_state: []f32,
	conv_weight: []f32,
	bcx: []f32,
	out: []f32,
	d_inner, l_cache: int,
) {
	assert(l_cache >= 1, "l_cache must cover at least the current tap")
	d_conv := l_cache - 1
	assert(len(conv_state) >= d_conv*d_inner, "conv_state is too short")
	assert(len(conv_weight) >= l_cache*d_inner, "conv_weight is too short")
	assert(len(bcx) >= 3*d_inner, "bcx is too short")
	assert(len(out) >= d_inner, "out is too short")

	ch := 0
	for ; ch+8 <= d_inner; ch += 8 {
		b := simd.from_slice(simd.f32x8, bcx[ch:])
		c := simd.from_slice(simd.f32x8, bcx[d_inner+ch:])
		x := simd.from_slice(simd.f32x8, bcx[2*d_inner+ch:])
		bx := b*x
		// Sum oldest tap first like ggml_ssm_conv, current tap last, so the
		// rounding matches llama.cpp for the same weights and state.
		acc := simd.f32x8(0)
		for tap in 0..<d_conv {
			state := simd.from_slice(simd.f32x8, conv_state[tap*d_inner+ch:])
			weight := simd.from_slice(simd.f32x8, conv_weight[tap*d_inner+ch:])
			acc += state*weight
		}
		acc += bx*simd.from_slice(simd.f32x8, conv_weight[d_conv*d_inner+ch:])
		result := simd.to_array(acc*c)
		for lane in 0..<8 {
			out[ch+lane] = result[lane]
		}
	}
	for ; ch+4 <= d_inner; ch += 4 {
		b := simd.from_slice(simd.f32x4, bcx[ch:])
		c := simd.from_slice(simd.f32x4, bcx[d_inner+ch:])
		x := simd.from_slice(simd.f32x4, bcx[2*d_inner+ch:])
		bx := b*x
		acc := simd.f32x4(0)
		for tap in 0..<d_conv {
			state := simd.from_slice(simd.f32x4, conv_state[tap*d_inner+ch:])
			weight := simd.from_slice(simd.f32x4, conv_weight[tap*d_inner+ch:])
			acc += state*weight
		}
		acc += bx*simd.from_slice(simd.f32x4, conv_weight[d_conv*d_inner+ch:])
		result := simd.to_array(acc*c)
		out[ch+0] = result[0]
		out[ch+1] = result[1]
		out[ch+2] = result[2]
		out[ch+3] = result[3]
	}
	for ; ch < d_inner; ch += 1 {
		bx := bcx[ch]*bcx[2*d_inner+ch]
		acc := f32(0)
		for tap in 0..<d_conv {
			acc += conv_state[tap*d_inner+ch]*conv_weight[tap*d_inner+ch]
		}
		acc += bx*conv_weight[d_conv*d_inner+ch]
		out[ch] = acc*bcx[d_inner+ch]
	}

	// Shift the window one tap and append the current sample. The copy goes from
	// a higher tap to a lower one and is done row by row in increasing tap order,
	// so every load still sees the pre-shift value (an explicit memmove).
	if d_conv > 1 {
		for tap in 0..<d_conv-1 {
			src_row := (tap+1)*d_inner
			dst_row := tap*d_inner
			ch_inner := 0
			for ; ch_inner+4 <= d_inner; ch_inner += 4 {
				shifted := simd.to_array(
					simd.from_slice(simd.f32x4, conv_state[src_row+ch_inner:]),
				)
				conv_state[dst_row+ch_inner+0] = shifted[0]
				conv_state[dst_row+ch_inner+1] = shifted[1]
				conv_state[dst_row+ch_inner+2] = shifted[2]
				conv_state[dst_row+ch_inner+3] = shifted[3]
			}
			for ; ch_inner < d_inner; ch_inner += 1 {
				conv_state[dst_row+ch_inner] = conv_state[src_row+ch_inner]
			}
		}
	}
	if d_conv > 0 {
		ch = 0
		for ; ch+4 <= d_inner; ch += 4 {
			b := simd.from_slice(simd.f32x4, bcx[ch:])
			x := simd.from_slice(simd.f32x4, bcx[2*d_inner+ch:])
			pushed := simd.to_array(b*x)
			base := (d_conv-1)*d_inner + ch
			conv_state[base+0] = pushed[0]
			conv_state[base+1] = pushed[1]
			conv_state[base+2] = pushed[2]
			conv_state[base+3] = pushed[3]
		}
		for ; ch < d_inner; ch += 1 {
			conv_state[(d_conv-1)*d_inner+ch] = bcx[ch]*bcx[2*d_inner+ch]
		}
	}
}

// Runs `n_tokens` consecutive ShortConv steps over `bcx` (`[n_tokens][3*d_inner]`)
// and writes `out` (`[n_tokens][d_inner]`), carrying state between tokens.
// Allocates nothing.
shortconv_prefill :: proc(
	conv_state: []f32,
	conv_weight: []f32,
	bcx: []f32,
	out: []f32,
	n_tokens, d_inner, l_cache: int,
) {
	assert(n_tokens >= 0, "n_tokens must be non-negative")
	assert(len(bcx) >= n_tokens*3*d_inner, "bcx is too short")
	assert(len(out) >= n_tokens*d_inner, "out is too short")
	for t in 0..<n_tokens {
		shortconv_step(
			conv_state,
			conv_weight,
			bcx[t*3*d_inner:(t+1)*3*d_inner],
			out[t*d_inner:(t+1)*d_inner],
			d_inner,
			l_cache,
		)
	}
}
