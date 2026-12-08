#+build amd64
package cpu

import "base:intrinsics"
import "core:simd/x86"
import "../quant"

// Zen 3 vector kernels for the fused quantized products and the activation
// quantizers.
//
// Every procedure here declares the target features it needs, so the compiler
// may emit VEX/FMA encodings without a per-call check; the whole file is also
// wrapped in `when AVX2_KERNELS` (see quant_dot.odin), which means a build
// without `-microarch:native` never references these symbols and falls back to
// the portable kernels instead. That keeps `odin test src/cpu` free of illegal
// instructions on any target while the measured release build gets the full
// AVX2 path.
//
// Weight rows are addressed by one base pointer each, so a partial tile can
// repeat the last real row instead of reading past the payload. All vector
// loads are unaligned: GGUF blocks are packed and the activation buffers only
// guarantee element alignment.

@(private = "file")
VEC_FEATURES :: "sse2,sse3,ssse3,sse4.1,avx,avx2,fma,f16c"

when AVX2_KERNELS {
	// -----------------------------------------------------------------------
	// Shared helpers
	// -----------------------------------------------------------------------

	// Lane-wise sums. The add tree is fixed so every kernel that reduces a
	// block accumulator produces the same bits, whatever its row/token tile.
	@(private = "file", enable_target_feature = VEC_FEATURES)
	hsum_f32x8 :: #force_inline proc "c" (v: x86.__m256) -> f32 {
		a := transmute([8]f32)v
		return ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]))
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	hsum_i32x4 :: #force_inline proc "c" (v: x86.__m128i) -> i32 {
		a := transmute([4]i32)v
		return (a[0] + a[2]) + (a[1] + a[3])
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	vmax_f32x8 :: #force_inline proc "c" (v: x86.__m256) -> f32 {
		a := transmute([8]f32)v
		return max(max(max(a[0], a[4]), max(a[1], a[5])), max(max(a[2], a[6]), max(a[3], a[7])))
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	vmin_f32x8 :: #force_inline proc "c" (v: x86.__m256) -> f32 {
		a := transmute([8]f32)v
		return min(min(min(a[0], a[4]), min(a[1], a[5])), min(min(a[2], a[6]), min(a[3], a[7])))
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	load_u8x32 :: #force_inline proc "c" (p: rawptr) -> x86.__m256i {
		return x86._mm256_loadu_si256(cast(^x86.__m256i)p)
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	load_u8x16 :: #force_inline proc "c" (p: rawptr) -> x86.__m128i {
		return x86._mm_loadu_si128(cast(^x86.__m128i)p)
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	load_f32x8 :: #force_inline proc "c" (p: rawptr) -> x86.__m256 {
		return x86._mm256_loadu_ps(cast(^f32)p)
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	load_f16x8 :: #force_inline proc "c" (p: rawptr) -> x86.__m256 {
		return x86._mm256_cvtph_ps(x86._mm_loadu_si128(cast(^x86.__m128i)p))
	}

	// Expands the 12 packed q4_K/q5_K scale bytes into 8 unsigned scales and 8
	// unsigned minimums, matching quant.get_scale_min_k4.
	@(private = "file", enable_target_feature = VEC_FEATURES)
	decode_k_scales :: #force_inline proc "c" (scales: [^]u8) -> x86.__m256i {
		KMASK1 :: 0x3f3f3f3f
		KMASK2 :: 0x0f0f0f0f
		KMASK3 :: 0x03030303

		u0 := intrinsics.unaligned_load(cast(^u32)&scales[0])
		u1 := intrinsics.unaligned_load(cast(^u32)&scales[4])
		u2 := intrinsics.unaligned_load(cast(^u32)&scales[8])
		u3 := ((u2 >> 4) & KMASK2) | (((u1 >> 6) & KMASK3) << 4)
		aux := u1 & KMASK1
		u1 = (u2 & KMASK2) | (((u0 >> 6) & KMASK3) << 4)
		u2 = aux
		u0 &= KMASK1
		return x86._mm256_cvtepu8_epi16(x86._mm_set_epi32(i32(u3), i32(u2), i32(u1), i32(u0)))
	}

	// The 32-value activation sub block sums of one q8_K block, as 8 i16 lanes.
	@(private = "file", enable_target_feature = VEC_FEATURES)
	q8_k_sub_sums :: #force_inline proc "c" (y: ^quant.Block_Q8_K) -> x86.__m128i {
		sums := load_u8x32(&y.bsums[0])
		return x86._mm_hadd_epi16(
			x86._mm256_castsi256_si128(sums),
			x86._mm256_extracti128_si256(sums, 1),
		)
	}

	// -----------------------------------------------------------------------
	// Q4_K . Q8_K
	// -----------------------------------------------------------------------

	// `scales_dup` holds the eight unsigned block scales in both 128-bit lanes,
	// so one `vpshufb` with a byte pair per lane broadcasts a single scale to all
	// sixteen i16 lanes. That keeps the scale out of the stack in the inner loop.
	@(private = "file", enable_target_feature = VEC_FEATURES)
	scale_pair :: #force_inline proc "c" (
		scales_dup: x86.__m256i,
		j: int,
	) -> (lo: x86.__m256i, hi: x86.__m256i) {
		// Scale 2j occupies bytes 4j and 4j+1 of the i16 lane array, so a shuffle
		// mask of that byte pair repeated gives the broadcast.
		first := 4*j
		lo = x86._mm256_shuffle_epi8(scales_dup, x86._mm256_set1_epi16(i16(first*257 + 256)))
		hi = x86._mm256_shuffle_epi8(scales_dup, x86._mm256_set1_epi16(i16((first+2)*257 + 256)))
		return
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	q4k_row_block :: #force_inline proc "c" (
		acc: ^x86.__m256,
		mins: ^f32,
		w: ^quant.Block_Q4_K,
		y: ^quant.Block_Q8_K,
		scales_dup: x86.__m256i,
		mins16: x86.__m128i,
		q8s: x86.__m128i,
	) #no_bounds_check {
		d := quant.f16_to_f32(w.d)*y.d
		dmin := -quant.f16_to_f32(w.dmin)*y.d
		mins^ += dmin*f32(hsum_i32x4(x86._mm_madd_epi16(mins16, q8s)))

		m4 := x86._mm256_set1_epi8(0x0f)
		sumi := x86._mm256_setzero_si256()
		for j in 0..<quant.QK_K/64 {
			q4bits := load_u8x32(&w.qs[32*j])
			q4l := x86._mm256_and_si256(q4bits, m4)
			q4h := x86._mm256_and_si256(x86._mm256_srli_epi16(q4bits, 4), m4)

			scale_l, scale_h := scale_pair(scales_dup, j)

			p := x86._mm256_maddubs_epi16(q4l, load_u8x32(&y.qs[64*j]))
			sumi = x86._mm256_add_epi32(sumi, x86._mm256_madd_epi16(scale_l, p))
			p = x86._mm256_maddubs_epi16(q4h, load_u8x32(&y.qs[64*j+32]))
			sumi = x86._mm256_add_epi32(sumi, x86._mm256_madd_epi16(scale_h, p))
		}
		acc^ = x86._mm256_fmadd_ps(x86._mm256_set1_ps(d), x86._mm256_cvtepi32_ps(sumi), acc^)
	}

	// Four weight rows against `TL` activation rows. `out[r*TL + t]` receives
	// the result of row `r` for token `t`.
	@(enable_target_feature = VEC_FEATURES)
	dot_q4_k_avx2 :: proc "c" (
		w: [4][^]quant.Block_Q4_K,
		nb: int,
		ys: [$TL][^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		acc: [4][TL]x86.__m256
		mins: [4][TL]f32
		q8s: [TL]x86.__m128i

		for bi in 0..<nb {
			for t in 0..<TL {
				q8s[t] = q8_k_sub_sums(ys[t][bi:])
			}
			for r in 0..<4 {
				decoded := decode_k_scales(&w[r][bi].scales[0])
				scales_dup := x86._mm256_broadcastsi128_si256(x86._mm256_castsi256_si128(decoded))
				mins16 := x86._mm256_extracti128_si256(decoded, 1)
				for t in 0..<TL {
					q4k_row_block(&acc[r][t], &mins[r][t], &w[r][bi], &ys[t][bi], scales_dup, mins16, q8s[t])
				}
			}
		}
		for r in 0..<4 {
			for t in 0..<TL {
				out[r*TL+t] = hsum_f32x8(acc[r][t]) + mins[r][t]
			}
		}
	}

	// -----------------------------------------------------------------------
	// Q5_K . Q8_K
	// -----------------------------------------------------------------------

	@(private = "file", enable_target_feature = VEC_FEATURES)
	q5k_row_block :: #force_inline proc "c" (
		acc: ^x86.__m256,
		mins: ^f32,
		w: ^quant.Block_Q5_K,
		y: ^quant.Block_Q8_K,
		scales_dup: x86.__m256i,
		mins16: x86.__m128i,
		q8s: x86.__m128i,
	) #no_bounds_check {
		d := quant.f16_to_f32(w.d)*y.d
		dmin := -quant.f16_to_f32(w.dmin)*y.d
		mins^ += dmin*f32(hsum_i32x4(x86._mm_madd_epi16(mins16, q8s)))

		m4 := x86._mm256_set1_epi8(0x0f)
		hbits := load_u8x32(&w.qh[0])
		sumi := x86._mm256_setzero_si256()
		for j in 0..<quant.QK_K/64 {
			q5bits := load_u8x32(&w.qs[32*j])

			// Bit 2j of `qh` extends the low nibble and bit 2j+1 the high one.
			lo_bit := i32(2*j)
			mask_l := x86._mm256_set1_epi8(i8(u8(1) << u8(lo_bit)))
			mask_h := x86._mm256_set1_epi8(i8(u8(2) << u8(lo_bit)))
			q5h_l := x86._mm256_slli_epi16(
				x86._mm256_srl_epi16(x86._mm256_and_si256(hbits, mask_l), x86._mm_cvtsi32_si128(lo_bit)),
				4,
			)
			q5h_h := x86._mm256_slli_epi16(
				x86._mm256_srl_epi16(x86._mm256_and_si256(hbits, mask_h), x86._mm_cvtsi32_si128(lo_bit+1)),
				4,
			)
			q5l := x86._mm256_add_epi8(x86._mm256_and_si256(q5bits, m4), q5h_l)
			q5h := x86._mm256_add_epi8(
				x86._mm256_and_si256(x86._mm256_srli_epi16(q5bits, 4), m4),
				q5h_h,
			)

			scale_l, scale_h := scale_pair(scales_dup, j)

			p := x86._mm256_maddubs_epi16(q5l, load_u8x32(&y.qs[64*j]))
			sumi = x86._mm256_add_epi32(sumi, x86._mm256_madd_epi16(scale_l, p))
			p = x86._mm256_maddubs_epi16(q5h, load_u8x32(&y.qs[64*j+32]))
			sumi = x86._mm256_add_epi32(sumi, x86._mm256_madd_epi16(scale_h, p))
		}
		acc^ = x86._mm256_fmadd_ps(x86._mm256_set1_ps(d), x86._mm256_cvtepi32_ps(sumi), acc^)
	}

	@(enable_target_feature = VEC_FEATURES)
	dot_q5_k_avx2 :: proc "c" (
		w: [4][^]quant.Block_Q5_K,
		nb: int,
		ys: [$TL][^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		acc: [4][TL]x86.__m256
		mins: [4][TL]f32
		q8s: [TL]x86.__m128i

		for bi in 0..<nb {
			for t in 0..<TL {
				q8s[t] = q8_k_sub_sums(ys[t][bi:])
			}
			for r in 0..<4 {
				decoded := decode_k_scales(&w[r][bi].scales[0])
				scales_dup := x86._mm256_broadcastsi128_si256(x86._mm256_castsi256_si128(decoded))
				mins16 := x86._mm256_extracti128_si256(decoded, 1)
				for t in 0..<TL {
					q5k_row_block(&acc[r][t], &mins[r][t], &w[r][bi], &ys[t][bi], scales_dup, mins16, q8s[t])
				}
			}
		}
		for r in 0..<4 {
			for t in 0..<TL {
				out[r*TL+t] = hsum_f32x8(acc[r][t]) + mins[r][t]
			}
		}
	}

	// -----------------------------------------------------------------------
	// Q6_K . Q8_K
	// -----------------------------------------------------------------------

	// Multiplies the 16 pair sums of one 32-value group by the two 16-value
	// scales that cover it.
	@(private = "file", enable_target_feature = VEC_FEATURES)
	q6k_scale :: #force_inline proc "c" (p: x86.__m256i, lo, hi: i16) -> x86.__m256i {
		lo_vec := x86._mm256_set1_epi16(lo)
		hi_vec := x86._mm256_set1_epi16(hi)
		return x86._mm256_madd_epi16(x86._mm256_blend_epi32(lo_vec, hi_vec, 0xf0), p)
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	q6k_row_block :: #force_inline proc "c" (
		acc: ^x86.__m256,
		w: ^quant.Block_Q6_K,
		y: ^quant.Block_Q8_K,
		q8sclsub: x86.__m256i,
	) #no_bounds_check {
		m3 := x86._mm256_set1_epi8(0x03)
		m12 := x86._mm256_set1_epi8(0x0c)
		m48 := x86._mm256_set1_epi8(0x30)
		mc0 := x86._mm256_set1_epi8(-64)
		m15 := x86._mm256_set1_epi8(0x0f)

		sumi := x86._mm256_setzero_si256()
		for half in 0..<quant.QK_K/128 {
			q4bits1 := load_u8x32(&w.ql[64*half])
			q4bits2 := load_u8x32(&w.ql[64*half+32])
			q4bits_h := load_u8x32(&w.qh[32*half])

			q4_0 := x86._mm256_or_si256(
				x86._mm256_and_si256(q4bits1, m15),
				x86._mm256_slli_epi16(x86._mm256_and_si256(q4bits_h, m3), 4),
			)
			q4_1 := x86._mm256_or_si256(
				x86._mm256_and_si256(q4bits2, m15),
				x86._mm256_slli_epi16(x86._mm256_and_si256(q4bits_h, m12), 2),
			)
			q4_2 := x86._mm256_or_si256(
				x86._mm256_and_si256(x86._mm256_srli_epi16(q4bits1, 4), m15),
				x86._mm256_and_si256(q4bits_h, m48),
			)
			q4_3 := x86._mm256_or_si256(
				x86._mm256_and_si256(x86._mm256_srli_epi16(q4bits2, 4), m15),
				x86._mm256_srli_epi16(x86._mm256_and_si256(q4bits_h, mc0), 2),
			)

			p0 := x86._mm256_maddubs_epi16(q4_0, load_u8x32(&y.qs[128*half+0]))
			p1 := x86._mm256_maddubs_epi16(q4_1, load_u8x32(&y.qs[128*half+32]))
			p2 := x86._mm256_maddubs_epi16(q4_2, load_u8x32(&y.qs[128*half+64]))
			p3 := x86._mm256_maddubs_epi16(q4_3, load_u8x32(&y.qs[128*half+96]))

			sc := 8*half
			sumi = x86._mm256_add_epi32(sumi, q6k_scale(p0, i16(w.scales[sc+0]), i16(w.scales[sc+1])))
			sumi = x86._mm256_add_epi32(sumi, q6k_scale(p1, i16(w.scales[sc+2]), i16(w.scales[sc+3])))
			sumi = x86._mm256_add_epi32(sumi, q6k_scale(p2, i16(w.scales[sc+4]), i16(w.scales[sc+5])))
			sumi = x86._mm256_add_epi32(sumi, q6k_scale(p3, i16(w.scales[sc+6]), i16(w.scales[sc+7])))
		}

		// The stored quants are biased by 32, so subtract 32 * Σ scale * bsum.
		sumi = x86._mm256_sub_epi32(sumi, q8sclsub)
		d := quant.f16_to_f32(w.d)*y.d
		acc^ = x86._mm256_fmadd_ps(x86._mm256_set1_ps(d), x86._mm256_cvtepi32_ps(sumi), acc^)
	}

	@(enable_target_feature = VEC_FEATURES)
	dot_q6_k_avx2 :: proc "c" (
		w: [4][^]quant.Block_Q6_K,
		nb: int,
		ys: [$TL][^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		acc: [4][TL]x86.__m256
		q8sums: [TL]x86.__m256i

		for bi in 0..<nb {
			for t in 0..<TL {
				q8sums[t] = load_u8x32(&ys[t][bi].bsums[0])
			}
			for r in 0..<4 {
				scales16 := x86._mm256_cvtepi8_epi16(load_u8x16(&w[r][bi].scales[0]))
				for t in 0..<TL {
					q8sclsub := x86._mm256_slli_epi32(x86._mm256_madd_epi16(q8sums[t], scales16), 5)
					q6k_row_block(&acc[r][t], &w[r][bi], &ys[t][bi], q8sclsub)
				}
			}
		}
		for r in 0..<4 {
			for t in 0..<TL {
				out[r*TL+t] = hsum_f32x8(acc[r][t])
			}
		}
	}

	// -----------------------------------------------------------------------
	// IQ4_XS . Q8_K and IQ4_NL . Q8_0
	// -----------------------------------------------------------------------

	// Expands 16 packed nibble bytes into the 32 codebook values they encode,
	// low nibbles in the first half of the result.
	@(private = "file", enable_target_feature = VEC_FEATURES)
	iq4_nibbles :: #force_inline proc "c" (values: x86.__m128i, qs: x86.__m128i) -> x86.__m256i {
		m4 := x86._mm_set1_epi8(0x0f)
		lo := x86._mm_shuffle_epi8(values, x86._mm_and_si128(qs, m4))
		hi := x86._mm_shuffle_epi8(values, x86._mm_and_si128(x86._mm_srli_epi16(qs, 4), m4))
		return x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(lo), hi, 1)
	}

	// Signed byte pairs through the sign trick, so the signed codebook entries
	// multiply correctly; `maddubs` needs the first operand unsigned.
	@(private = "file", enable_target_feature = VEC_FEATURES)
	mul_add_i8 :: #force_inline proc "c" (a, b: x86.__m256i) -> x86.__m256i {
		ax := x86._mm256_sign_epi8(a, a)
		sb := x86._mm256_sign_epi8(b, a)
		return x86._mm256_maddubs_epi16(ax, sb)
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	iq4_xs_block :: #force_inline proc "c" (
		acc: ^x86.__m256,
		w: ^quant.Block_IQ4_XS,
		y: ^quant.Block_Q8_K,
		values: x86.__m128i,
	) #no_bounds_check {
		sh := w.scales_h
		sumi := x86._mm256_setzero_si256()
		for ib in 0..<quant.QK_K/64 {
			p16_1 := mul_add_i8(iq4_nibbles(values, load_u8x16(&w.qs[32*ib])), load_u8x32(&y.qs[64*ib]))
			p16_2 := mul_add_i8(iq4_nibbles(values, load_u8x16(&w.qs[32*ib+16])), load_u8x32(&y.qs[64*ib+32]))

			ls1 := i16(((w.scales_l[ib] & 0x0f) | u8((sh << 4) & 0x30))) - 32
			ls2 := i16(((w.scales_l[ib] >> 4) | u8((sh << 2) & 0x30))) - 32
			sh >>= 4
			sumi = x86._mm256_add_epi32(sumi, x86._mm256_madd_epi16(x86._mm256_set1_epi16(ls1), p16_1))
			sumi = x86._mm256_add_epi32(sumi, x86._mm256_madd_epi16(x86._mm256_set1_epi16(ls2), p16_2))
		}
		d := quant.f16_to_f32(w.d)*y.d
		acc^ = x86._mm256_fmadd_ps(x86._mm256_set1_ps(d), x86._mm256_cvtepi32_ps(sumi), acc^)
	}

	@(enable_target_feature = VEC_FEATURES)
	dot_iq4_xs_avx2 :: proc "c" (
		w: [4][^]quant.Block_IQ4_XS,
		nb: int,
		ys: [$TL][^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		acc: [4][TL]x86.__m256
		values := load_u8x16(&quant.KVALUES_IQ4NL[0])
		for bi in 0..<nb {
			for r in 0..<4 {
				for t in 0..<TL {
					iq4_xs_block(&acc[r][t], &w[r][bi], &ys[t][bi], values)
				}
			}
		}
		for r in 0..<4 {
			for t in 0..<TL {
				out[r*TL+t] = hsum_f32x8(acc[r][t])
			}
		}
	}

	@(enable_target_feature = VEC_FEATURES)
	dot_iq4_nl_avx2 :: proc "c" (
		w: [4][^]quant.Block_IQ4_NL,
		nb: int,
		ys: [$TL][^]quant.Block_Q8_0,
		out: [^]f32,
	) #no_bounds_check {
		acc: [4][TL]x86.__m256
		values := load_u8x16(&quant.KVALUES_IQ4NL[0])
		ones := x86._mm256_set1_epi16(1)
		for bi in 0..<nb {
			for r in 0..<4 {
				for t in 0..<TL {
					q4b := iq4_nibbles(values, load_u8x16(&w[r][bi].qs[0]))
					p := mul_add_i8(q4b, load_u8x32(&ys[t][bi].qs[0]))
					sumi := x86._mm256_madd_epi16(ones, p)
					d := quant.f16_to_f32(w[r][bi].d)*quant.f16_to_f32(ys[t][bi].d)
					acc[r][t] = x86._mm256_fmadd_ps(
						x86._mm256_set1_ps(d),
						x86._mm256_cvtepi32_ps(sumi),
						acc[r][t],
					)
				}
			}
		}
		for r in 0..<4 {
			for t in 0..<TL {
				out[r*TL+t] = hsum_f32x8(acc[r][t])
			}
		}
	}

	// -----------------------------------------------------------------------
	// Q8_0 . Q8_0
	// -----------------------------------------------------------------------

	@(enable_target_feature = VEC_FEATURES)
	dot_q8_0_avx2 :: proc "c" (
		w: [4][^]quant.Block_Q8_0,
		nb: int,
		ys: [$TL][^]quant.Block_Q8_0,
		out: [^]f32,
	) #no_bounds_check {
		acc: [4][TL]x86.__m256
		ones := x86._mm256_set1_epi16(1)
		for bi in 0..<nb {
			for r in 0..<4 {
				for t in 0..<TL {
					q := mul_add_i8(load_u8x32(&w[r][bi].qs[0]), load_u8x32(&ys[t][bi].qs[0]))
					sumi := x86._mm256_madd_epi16(ones, q)
					d := quant.f16_to_f32(w[r][bi].d)*quant.f16_to_f32(ys[t][bi].d)
					acc[r][t] = x86._mm256_fmadd_ps(
						x86._mm256_set1_ps(d),
						x86._mm256_cvtepi32_ps(sumi),
						acc[r][t],
					)
				}
			}
		}
		for r in 0..<4 {
			for t in 0..<TL {
				out[r*TL+t] = hsum_f32x8(acc[r][t])
			}
		}
	}

	// -----------------------------------------------------------------------
	// F32 / F16 / BF16 . F32
	// -----------------------------------------------------------------------

	@(enable_target_feature = VEC_FEATURES)
	dot_f32_avx2 :: proc "c" (
		w: [4][^]f32,
		n: int,
		xs: [$TL][^]f32,
		out: [^]f32,
	) #no_bounds_check {
		acc: [4][TL]x86.__m256
		nv := n - n%8
		for i in 0..<nv/8 {
			idx := i*8
			for t in 0..<TL {
				xv := load_f32x8(xs[t][idx:])
				for r in 0..<4 {
					acc[r][t] = x86._mm256_fmadd_ps(load_f32x8(w[r][idx:]), xv, acc[r][t])
				}
			}
		}
		val: [4][TL]f32
		for r in 0..<4 {
			for t in 0..<TL {
				val[r][t] = hsum_f32x8(acc[r][t])
			}
		}
		for k in nv..<n {
			for t in 0..<TL {
				for r in 0..<4 {
					val[r][t] += w[r][k]*xs[t][k]
				}
			}
		}
		for r in 0..<4 {
			for t in 0..<TL {
				out[r*TL+t] = val[r][t]
			}
		}
	}

	@(enable_target_feature = VEC_FEATURES)
	dot_f16_avx2 :: proc "c" (
		w: [4][^]u16,
		n: int,
		xs: [$TL][^]f32,
		out: [^]f32,
	) #no_bounds_check {
		acc: [4][TL]x86.__m256
		nv := n - n%8
		for i in 0..<nv/8 {
			idx := i*8
			for t in 0..<TL {
				xv := load_f32x8(xs[t][idx:])
				for r in 0..<4 {
					wv := load_f16x8(w[r][idx:])
					acc[r][t] = x86._mm256_fmadd_ps(wv, xv, acc[r][t])
				}
			}
		}
		val: [4][TL]f32
		for r in 0..<4 {
			for t in 0..<TL {
				val[r][t] = hsum_f32x8(acc[r][t])
			}
		}
		for k in nv..<n {
			for t in 0..<TL {
				for r in 0..<4 {
					val[r][t] += quant.f16_to_f32(w[r][k])*xs[t][k]
				}
			}
		}
		for r in 0..<4 {
			for t in 0..<TL {
				out[r*TL+t] = val[r][t]
			}
		}
	}

	@(enable_target_feature = VEC_FEATURES)
	dot_bf16_avx2 :: proc "c" (
		w: [4][^]u16,
		n: int,
		xs: [$TL][^]f32,
		out: [^]f32,
	) #no_bounds_check {
		acc: [4][TL]x86.__m256
		nv := n - n%8
		for i in 0..<nv/8 {
			idx := i*8
			for t in 0..<TL {
				xv := load_f32x8(xs[t][idx:])
				for r in 0..<4 {
					bits := x86._mm256_slli_epi32(
						x86._mm256_cvtepu16_epi32(load_u8x16(w[r][idx:])),
						16,
					)
					acc[r][t] = x86._mm256_fmadd_ps(x86._mm256_castsi256_ps(bits), xv, acc[r][t])
				}
			}
		}
		val: [4][TL]f32
		for r in 0..<4 {
			for t in 0..<TL {
				val[r][t] = hsum_f32x8(acc[r][t])
			}
		}
		for k in nv..<n {
			for t in 0..<TL {
				for r in 0..<4 {
					val[r][t] += quant.bf16_to_f32(w[r][k])*xs[t][k]
				}
			}
		}
		for r in 0..<4 {
			for t in 0..<TL {
				out[r*TL+t] = val[r][t]
			}
		}
	}

	// -----------------------------------------------------------------------
	// Activation quantization
	// -----------------------------------------------------------------------

	// Packs 32 ascending i32 lanes into 32 i8 lanes.
	@(private = "file", enable_target_feature = VEC_FEATURES)
	pack_i32x32 :: #force_inline proc "c" (q0, q1, q2, q3: x86.__m256i) -> x86.__m256i {
		packed := x86._mm256_packs_epi16(
			x86._mm256_packs_epi32(q0, q1),
			x86._mm256_packs_epi32(q2, q3),
		)
		// `packs` fills each 128-bit lane independently, so the quads land in
		// 0,8,16,24 / 4,12,20,28 order and need one cross-lane fixup.
		return x86._mm256_permutevar8x32_epi32(packed, x86._mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7))
	}

	// Scales 32 ascending f32 lanes by `inv`, rounds and clamps to [-127, 127].
	@(private = "file", enable_target_feature = VEC_FEATURES)
	quantize_i8x32 :: #force_inline proc "c" (p: [^]f32, inv: x86.__m256) -> x86.__m256i {
		lo := x86._mm256_set1_epi32(-127)
		hi := x86._mm256_set1_epi32(127)
		q: [4]x86.__m256i
		for i in 0..<4 {
			v := x86._mm256_mul_ps(load_f32x8(p[8*i:]), inv)
			q[i] = x86._mm256_max_epi32(x86._mm256_min_epi32(x86._mm256_cvtps_epi32(v), hi), lo)
		}
		return pack_i32x32(q[0], q[1], q[2], q[3])
	}

	// `q8_0` blocks are 32 activation elements with one f16 scale each.
	@(enable_target_feature = VEC_FEATURES)
	quantize_row_q8_0_avx2 :: proc "c" (src: []f32, dst: []quant.Block_Q8_0) #no_bounds_check {
		abs_mask := x86._mm256_castsi256_ps(x86._mm256_set1_epi32(0x7fffffff))
		for &block, block_index in dst {
			p := raw_data(src)[block_index*quant.QK8_0:]
			amax := x86._mm256_setzero_ps()
			for i in 0..<quant.QK8_0/8 {
				amax = x86._mm256_max_ps(amax, x86._mm256_and_ps(load_f32x8(p[8*i:]), abs_mask))
			}
			max_abs := vmax_f32x8(amax)
			d := f32(0)
			inv := f32(0)
			if max_abs != 0 {
				d = max_abs/127.0
				inv = 127.0/max_abs
			}
			block.d = quant.f32_to_f16(d)
			x86._mm256_storeu_si256(
				cast(^x86.__m256i)&block.qs[0],
				quantize_i8x32(p, x86._mm256_set1_ps(inv)),
			)
		}
	}

	// `q8_K` blocks are 256 activation elements with one f32 scale and the sum
	// of every 16-value group, which q4_K/q5_K/q6_K fold into their minimum and
	// bias terms.
	@(enable_target_feature = VEC_FEATURES)
	quantize_row_q8_k_avx2 :: proc "c" (src: []f32, dst: []quant.Block_Q8_K) #no_bounds_check {
		zero := x86._mm256_setzero_si256()
		ones8 := x86._mm256_set1_epi8(1)
		ones16 := x86._mm256_set1_epi16(1)
		for &block, block_index in dst {
			p := raw_data(src)[block_index*quant.QK_K:]

			vmax := x86._mm256_setzero_ps()
			vmin := x86._mm256_setzero_ps()
			for i in 0..<quant.QK_K/8 {
				v := load_f32x8(p[8*i:])
				vmax = x86._mm256_max_ps(vmax, v)
				vmin = x86._mm256_min_ps(vmin, v)
			}
			// The scale is anchored on the largest magnitude value; its sign only
			// flips both `d` and every quant, which cancels in every dot product.
			max_signed := vmax_f32x8(vmax)
			min_signed := vmin_f32x8(vmin)
			if -min_signed > max_signed {
				max_signed = min_signed
			}
			if max_signed == 0 {
				block.d = 0
				for i in 0..<quant.QK_K/32 {
					x86._mm256_storeu_si256(cast(^x86.__m256i)&block.qs[32*i], zero)
				}
				for &s in block.bsums {
					s = 0
				}
				continue
			}

			iscale := -127.0/max_signed
			block.d = 1.0/iscale
			inv := x86._mm256_set1_ps(iscale)
			for i in 0..<quant.QK_K/32 {
				q := quantize_i8x32(p[32*i:], inv)
				x86._mm256_storeu_si256(cast(^x86.__m256i)&block.qs[32*i], q)

				// 16-value sums: bytes to pairs, pairs to quads, then two
				// `hadd` steps fold each 128-bit half into one quad.
				quads := x86._mm256_madd_epi16(x86._mm256_maddubs_epi16(ones8, q), ones16)
				partial := x86._mm256_hadd_epi32(quads, quads)
				sums := transmute([8]i32)x86._mm256_hadd_epi32(partial, partial)
				block.bsums[2*i+0] = i16(sums[0])
				block.bsums[2*i+1] = i16(sums[4])
			}
		}
	}
} else {
	// The file is compiled on every amd64 target, so the imports still have to be
	// referenced when the vector features are absent. This type is compile-time
	// only and never emitted.
	@(private = "file")
	AVX2_KERNELS_UNAVAILABLE :: struct {
		vectors: x86.__m256i,
		blocks:  quant.Block_Q8_K,
	}
}
