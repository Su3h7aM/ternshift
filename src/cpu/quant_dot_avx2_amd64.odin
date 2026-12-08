#+build amd64
package cpu

import "base:intrinsics"
import "core:math"
import "core:simd/x86"
import "../quant"

// Zen 3 vector kernels for the fused quantized products, the attention inner
// loops and the activation quantizers.
//
// Every procedure here declares the target features it needs, so the compiler
// may emit VEX/FMA encodings without a per-call check; the whole file is also
// wrapped in `when AVX2_KERNELS` (see quant_dot.odin), which means a build
// without `-microarch:native` never references these symbols and falls back to
// the portable kernels instead. That keeps `odin test src/cpu` free of illegal
// instructions on any target while the measured release build gets the full
// AVX2 path.
//
// The matrix kernels are register blocked over tokens: one weight block is
// unpacked once and multiplied against `NR` quantized activation rows, so the
// nibble masks, scale broadcasts and (for q5_K) the fifth-bit extraction are
// amortized over the whole token group. `NR` is chosen per dtype to keep every
// live accumulator in a YMM register; the four-row tile the callers hand over is
// swept one row at a time, which also keeps the weight stream contiguous (the
// rows of a tile are adjacent in the payload).
//
// Weight rows are addressed by one base pointer each, so a partial tile can
// repeat the last real row instead of reading past the payload. All vector
// loads are unaligned: GGUF blocks are packed and the activation buffers only
// guarantee element alignment.

@(private = "file")
VEC_FEATURES :: "sse2,ssse3,sse4.1,avx,avx2,fma,f16c"

// The softmax passes start below every real logit. Kept outside the feature gate
// so `core:math` is referenced on targets that do not emit the kernels.
@(private = "file")
NEG_INF_F32 :: -math.INF_F32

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

	// Pulls a weight block that the kernel will need a few iterations later into
	// L1. The rows of a tile are adjacent, so a read past the end of one row only
	// touches the next row's payload; at the very end of the matrix it is a
	// harmless hint on an address the process already owns.
	@(private = "file", enable_target_feature = VEC_FEATURES)
	prefetch_block :: #force_inline proc "c" (p: rawptr) {
		intrinsics.prefetch_read_data(p, 3)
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

	// `scales_dup` holds the eight unsigned block scales in both 128-bit lanes,
	// so one `vpshufb` with a byte pair per lane broadcasts a single scale to all
	// sixteen i16 lanes. The masks are a small read-only table so the inner loop
	// spends one load instead of rebuilding the byte pattern from the loop index.
	@(rodata, private = "file")
	SCALE_SHUFFLE_MASKS := [8][32]u8 {
		{0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1},
		{2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3},
		{4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5},
		{6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7},
		{8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9},
		{10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11},
		{12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13},
		{14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15},
	}

	// q5_K extends each nibble with one bit of `qh`: bit 2j for the low half and
	// bit 2j+1 for the high half of the 32-value group. The eight per-byte masks
	// are constant, so the inner loop loads them instead of shifting a 1 into
	// place for every group.
	@(rodata, private = "file")
	Q5_HIGH_MASKS := [8][32]u8 {
		{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
		{4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4},
		{16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16},
		{64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64},
		{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2},
		{8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8},
		{32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32},
		{128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128},
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	scale_pair :: #force_inline proc "c" (
		scales_dup: x86.__m256i,
		s: int,
	) -> (lo: x86.__m256i, hi: x86.__m256i) {
		lo = x86._mm256_shuffle_epi8(scales_dup, load_u8x32(&SCALE_SHUFFLE_MASKS[s][0]))
		hi = x86._mm256_shuffle_epi8(scales_dup, load_u8x32(&SCALE_SHUFFLE_MASKS[s+1][0]))
		return
	}

	// -----------------------------------------------------------------------
	// Q4_K . Q8_K
	// -----------------------------------------------------------------------

	// One weight row against `NR` activation rows. `out[t]` receives the result
	// for token `t`.
	@(private = "file", enable_target_feature = VEC_FEATURES)
	q4k_row_n :: proc "c" (
		w: [^]quant.Block_Q4_K,
		nb: int,
		nj: int,
		ys: [$NR][^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		m4 := x86._mm256_set1_epi8(0x0f)
		acc: [NR]x86.__m256
		mins: [NR]f32
		for bi in 0..<nb {
			when NR == 1 {
				// Decode streams whole rows from DRAM; a deeper lookahead keeps the
				// memory system busy while the kernel works on the current block.
				prefetch_block(rawptr(&w[bi+16]))
			} else {
				prefetch_block(rawptr(&w[bi+4]))
			}
			wb := &w[bi]
			decoded := decode_k_scales(&wb.scales[0])
			scales_dup := x86._mm256_broadcastsi128_si256(x86._mm256_castsi256_si128(decoded))
			mins16 := x86._mm256_extracti128_si256(decoded, 1)
			d := quant.f16_to_f32(wb.d)
			dmin := -quant.f16_to_f32(wb.dmin)
			sumi: [NR]x86.__m256i
			#unroll for t in 0..<NR {
				y := &ys[t][bi]
				q8s := q8_k_sub_sums(y)
				mins[t] += dmin*y.d*f32(hsum_i32x4(x86._mm_madd_epi16(mins16, q8s)))
			}
			for j in 0..<nj {
				q4bits := load_u8x32(&wb.qs[32*j])
				q4l := x86._mm256_and_si256(q4bits, m4)
				q4h := x86._mm256_and_si256(x86._mm256_srli_epi16(q4bits, 4), m4)
				scale_l, scale_h := scale_pair(scales_dup, 2*j)
				#unroll for t in 0..<NR {
					y := &ys[t][bi]
					p := x86._mm256_maddubs_epi16(q4l, load_u8x32(&y.qs[64*j]))
					sumi[t] = x86._mm256_add_epi32(sumi[t], x86._mm256_madd_epi16(scale_l, p))
					p = x86._mm256_maddubs_epi16(q4h, load_u8x32(&y.qs[64*j+32]))
					sumi[t] = x86._mm256_add_epi32(sumi[t], x86._mm256_madd_epi16(scale_h, p))
				}
			}
			#unroll for t in 0..<NR {
				acc[t] = x86._mm256_fmadd_ps(
					x86._mm256_set1_ps(d*ys[t][bi].d),
					x86._mm256_cvtepi32_ps(sumi[t]),
					acc[t],
				)
			}
		}
		#unroll for t in 0..<NR {
			out[t] = hsum_f32x8(acc[t]) + mins[t]
		}
	}

	@(enable_target_feature = VEC_FEATURES)
	dot_q4_k_avx2 :: proc "c" (
		w: [4][^]quant.Block_Q4_K,
		nb: int,
		ys: [$TL][^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		when TL == 1 {
			one: [1][^]quant.Block_Q8_K = {ys[0]}
			for r in 0..<4 {
				q4k_row_n(w[r], nb, quant.QK_K/64, one, &out[r])
			}
		} else when TL == 2 {
			for r in 0..<4 {
				q4k_row_n(w[r], nb, quant.QK_K/64, ys, &out[r*TL])
			}
		} else {
			group: [4][^]quant.Block_Q8_K
			for r in 0..<4 {
				for t0 := 0; t0 < TL; t0 += 4 {
					n := min(4, TL-t0)
					for i in 0..<4 {
						group[i] = ys[t0 + min(i, n-1)]
					}
					res: [4]f32
					q4k_row_n(w[r], nb, quant.QK_K/64, group, &res[0])
					for i in 0..<n {
						out[r*TL+t0+i] = res[i]
					}
				}
			}
		}
	}

	// -----------------------------------------------------------------------
	// Q5_K . Q8_K
	// -----------------------------------------------------------------------

	@(private = "file", enable_target_feature = VEC_FEATURES)
	q5k_row_n :: proc "c" (
		w: [^]quant.Block_Q5_K,
		nb: int,
		nj: int,
		ys: [$NR][^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		m4 := x86._mm256_set1_epi8(0x0f)
		acc: [NR]x86.__m256
		mins: [NR]f32
		for bi in 0..<nb {
			when NR == 1 {
				// Decode streams whole rows from DRAM; a deeper lookahead keeps the
				// memory system busy while the kernel works on the current block.
				prefetch_block(rawptr(&w[bi+16]))
			} else {
				prefetch_block(rawptr(&w[bi+4]))
			}
			wb := &w[bi]
			decoded := decode_k_scales(&wb.scales[0])
			scales_dup := x86._mm256_broadcastsi128_si256(x86._mm256_castsi256_si128(decoded))
			mins16 := x86._mm256_extracti128_si256(decoded, 1)
			d := quant.f16_to_f32(wb.d)
			dmin := -quant.f16_to_f32(wb.dmin)
			hbits := load_u8x32(&wb.qh[0])
			sumi: [NR]x86.__m256i
			#unroll for t in 0..<NR {
				y := &ys[t][bi]
				q8s := q8_k_sub_sums(y)
				mins[t] += dmin*y.d*f32(hsum_i32x4(x86._mm_madd_epi16(mins16, q8s)))
			}
			for j in 0..<nj {
				q5bits := load_u8x32(&wb.qs[32*j])

				// Bit 2j of `qh` extends the low nibble and bit 2j+1 the high one.
				mask_l := load_u8x32(&Q5_HIGH_MASKS[j][0])
				mask_h := load_u8x32(&Q5_HIGH_MASKS[4+j][0])
				shift := x86._mm_cvtsi32_si128(i32(2*j))
				q5h_l := x86._mm256_slli_epi16(
					x86._mm256_srl_epi16(x86._mm256_and_si256(hbits, mask_l), shift),
					4,
				)
				q5h_h := x86._mm256_slli_epi16(
					x86._mm256_srl_epi16(
						x86._mm256_and_si256(hbits, mask_h),
						x86._mm_cvtsi32_si128(i32(2*j+1)),
					),
					4,
				)
				q5l := x86._mm256_add_epi8(x86._mm256_and_si256(q5bits, m4), q5h_l)
				q5h := x86._mm256_add_epi8(
					x86._mm256_and_si256(x86._mm256_srli_epi16(q5bits, 4), m4),
					q5h_h,
				)

				scale_l, scale_h := scale_pair(scales_dup, 2*j)
				#unroll for t in 0..<NR {
					y := &ys[t][bi]
					p := x86._mm256_maddubs_epi16(q5l, load_u8x32(&y.qs[64*j]))
					sumi[t] = x86._mm256_add_epi32(sumi[t], x86._mm256_madd_epi16(scale_l, p))
					p = x86._mm256_maddubs_epi16(q5h, load_u8x32(&y.qs[64*j+32]))
					sumi[t] = x86._mm256_add_epi32(sumi[t], x86._mm256_madd_epi16(scale_h, p))
				}
			}
			#unroll for t in 0..<NR {
				acc[t] = x86._mm256_fmadd_ps(
					x86._mm256_set1_ps(d*ys[t][bi].d),
					x86._mm256_cvtepi32_ps(sumi[t]),
					acc[t],
				)
			}
		}
		#unroll for t in 0..<NR {
			out[t] = hsum_f32x8(acc[t]) + mins[t]
		}
	}

	@(enable_target_feature = VEC_FEATURES)
	dot_q5_k_avx2 :: proc "c" (
		w: [4][^]quant.Block_Q5_K,
		nb: int,
		ys: [$TL][^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		when TL == 1 {
			one: [1][^]quant.Block_Q8_K = {ys[0]}
			for r in 0..<4 {
				q5k_row_n(w[r], nb, quant.QK_K/64, one, &out[r])
			}
		} else when TL == 2 {
			for r in 0..<4 {
				q5k_row_n(w[r], nb, quant.QK_K/64, ys, &out[r*TL])
			}
		} else {
			group: [4][^]quant.Block_Q8_K
			for r in 0..<4 {
				for t0 := 0; t0 < TL; t0 += 4 {
					n := min(4, TL-t0)
					for i in 0..<4 {
						group[i] = ys[t0 + min(i, n-1)]
					}
					res: [4]f32
					q5k_row_n(w[r], nb, quant.QK_K/64, group, &res[0])
					for i in 0..<n {
						out[r*TL+t0+i] = res[i]
					}
				}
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
	q6k_row_n :: proc "c" (
		w: [^]quant.Block_Q6_K,
		nb: int,
		nh: int,
		ys: [$NR][^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		m3 := x86._mm256_set1_epi8(0x03)
		m12 := x86._mm256_set1_epi8(0x0c)
		m48 := x86._mm256_set1_epi8(0x30)
		mc0 := x86._mm256_set1_epi8(-64)
		m15 := x86._mm256_set1_epi8(0x0f)
		acc: [NR]x86.__m256
		for bi in 0..<nb {
			when NR == 1 {
				// Decode streams whole rows from DRAM; a deeper lookahead keeps the
				// memory system busy while the kernel works on the current block.
				prefetch_block(rawptr(&w[bi+16]))
			} else {
				prefetch_block(rawptr(&w[bi+4]))
			}
			wb := &w[bi]
			scales16 := x86._mm256_cvtepi8_epi16(load_u8x16(&wb.scales[0]))
			sumi: [NR]x86.__m256i
			for half in 0..<nh {
				q4bits1 := load_u8x32(&wb.ql[64*half])
				q4bits2 := load_u8x32(&wb.ql[64*half+32])
				q4bits_h := load_u8x32(&wb.qh[32*half])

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

				sc := 8*half
				#unroll for t in 0..<NR {
					y := &ys[t][bi]
					p0 := x86._mm256_maddubs_epi16(q4_0, load_u8x32(&y.qs[128*half+0]))
					p1 := x86._mm256_maddubs_epi16(q4_1, load_u8x32(&y.qs[128*half+32]))
					p2 := x86._mm256_maddubs_epi16(q4_2, load_u8x32(&y.qs[128*half+64]))
					p3 := x86._mm256_maddubs_epi16(q4_3, load_u8x32(&y.qs[128*half+96]))
					sumi[t] = x86._mm256_add_epi32(
						sumi[t],
						q6k_scale(p0, i16(wb.scales[sc+0]), i16(wb.scales[sc+1])),
					)
					sumi[t] = x86._mm256_add_epi32(
						sumi[t],
						q6k_scale(p1, i16(wb.scales[sc+2]), i16(wb.scales[sc+3])),
					)
					sumi[t] = x86._mm256_add_epi32(
						sumi[t],
						q6k_scale(p2, i16(wb.scales[sc+4]), i16(wb.scales[sc+5])),
					)
					sumi[t] = x86._mm256_add_epi32(
						sumi[t],
						q6k_scale(p3, i16(wb.scales[sc+6]), i16(wb.scales[sc+7])),
					)
				}
			}
			d := quant.f16_to_f32(wb.d)
			#unroll for t in 0..<NR {
				// The stored quants are biased by 32, so subtract 32 * Σ scale * bsum.
				q8sums := load_u8x32(&ys[t][bi].bsums[0])
				sub := x86._mm256_slli_epi32(x86._mm256_madd_epi16(q8sums, scales16), 5)
				s := x86._mm256_sub_epi32(sumi[t], sub)
				acc[t] = x86._mm256_fmadd_ps(
					x86._mm256_set1_ps(d*ys[t][bi].d),
					x86._mm256_cvtepi32_ps(s),
					acc[t],
				)
			}
		}
		#unroll for t in 0..<NR {
			out[t] = hsum_f32x8(acc[t])
		}
	}

	@(enable_target_feature = VEC_FEATURES)
	dot_q6_k_avx2 :: proc "c" (
		w: [4][^]quant.Block_Q6_K,
		nb: int,
		ys: [$TL][^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		when TL == 1 {
			one: [1][^]quant.Block_Q8_K = {ys[0]}
			for r in 0..<4 {
				q6k_row_n(w[r], nb, quant.QK_K/128, one, &out[r])
			}
		} else when TL == 2 {
			for r in 0..<4 {
				q6k_row_n(w[r], nb, quant.QK_K/128, ys, &out[r*TL])
			}
		} else {
			// The q6_K unpack needs more live temporaries, so two tokens per pass
			// keeps the accumulators in registers; the weight block is re-read from
			// L1 for the second pair.
			group: [2][^]quant.Block_Q8_K
			for r in 0..<4 {
				for t0 := 0; t0 < TL; t0 += 2 {
					n := min(2, TL-t0)
					for i in 0..<2 {
						group[i] = ys[t0 + min(i, n-1)]
					}
					res: [2]f32
					q6k_row_n(w[r], nb, quant.QK_K/128, group, &res[0])
					for i in 0..<n {
						out[r*TL+t0+i] = res[i]
					}
				}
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
	iq4_xs_row_n :: proc "c" (
		w: [^]quant.Block_IQ4_XS,
		nb: int,
		nib: int,
		ys: [$NR][^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		values := load_u8x16(&quant.KVALUES_IQ4NL[0])
		acc: [NR]x86.__m256
		for bi in 0..<nb {
			when NR == 1 {
				// Decode streams whole rows from DRAM; a deeper lookahead keeps the
				// memory system busy while the kernel works on the current block.
				prefetch_block(rawptr(&w[bi+16]))
			} else {
				prefetch_block(rawptr(&w[bi+4]))
			}
			wb := &w[bi]
			d := quant.f16_to_f32(wb.d)
			sumi: [NR]x86.__m256i
			sh := wb.scales_h
			for ib in 0..<nib {
				b0 := iq4_nibbles(values, load_u8x16(&wb.qs[32*ib]))
				b1 := iq4_nibbles(values, load_u8x16(&wb.qs[32*ib+16]))

				ls1 := i16(((wb.scales_l[ib] & 0x0f) | u8((sh << 4) & 0x30))) - 32
				ls2 := i16(((wb.scales_l[ib] >> 4) | u8((sh << 2) & 0x30))) - 32
				sh >>= 4
				s1 := x86._mm256_set1_epi16(ls1)
				s2 := x86._mm256_set1_epi16(ls2)
				#unroll for t in 0..<NR {
					y := &ys[t][bi]
					p16_1 := mul_add_i8(b0, load_u8x32(&y.qs[64*ib]))
					p16_2 := mul_add_i8(b1, load_u8x32(&y.qs[64*ib+32]))
					sumi[t] = x86._mm256_add_epi32(sumi[t], x86._mm256_madd_epi16(s1, p16_1))
					sumi[t] = x86._mm256_add_epi32(sumi[t], x86._mm256_madd_epi16(s2, p16_2))
				}
			}
			#unroll for t in 0..<NR {
				acc[t] = x86._mm256_fmadd_ps(
					x86._mm256_set1_ps(d*ys[t][bi].d),
					x86._mm256_cvtepi32_ps(sumi[t]),
					acc[t],
				)
			}
		}
		#unroll for t in 0..<NR {
			out[t] = hsum_f32x8(acc[t])
		}
	}

	@(enable_target_feature = VEC_FEATURES)
	dot_iq4_xs_avx2 :: proc "c" (
		w: [4][^]quant.Block_IQ4_XS,
		nb: int,
		ys: [$TL][^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		when TL == 1 {
			one: [1][^]quant.Block_Q8_K = {ys[0]}
			for r in 0..<4 {
				iq4_xs_row_n(w[r], nb, quant.QK_K/64, one, &out[r])
			}
		} else when TL == 2 {
			for r in 0..<4 {
				iq4_xs_row_n(w[r], nb, quant.QK_K/64, ys, &out[r*TL])
			}
		} else {
			group: [4][^]quant.Block_Q8_K
			for r in 0..<4 {
				for t0 := 0; t0 < TL; t0 += 4 {
					n := min(4, TL-t0)
					for i in 0..<4 {
						group[i] = ys[t0 + min(i, n-1)]
					}
					res: [4]f32
					iq4_xs_row_n(w[r], nb, quant.QK_K/64, group, &res[0])
					for i in 0..<n {
						out[r*TL+t0+i] = res[i]
					}
				}
			}
		}
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	iq4_nl_row_n :: #force_inline proc "c" (
		w: [^]quant.Block_IQ4_NL,
		nb: int,
		ys: [$NR][^]quant.Block_Q8_0,
		out: [^]f32,
	) #no_bounds_check {
		values := load_u8x16(&quant.KVALUES_IQ4NL[0])
		ones := x86._mm256_set1_epi16(1)
		acc: [NR]x86.__m256
		for bi in 0..<nb {
			when NR == 1 {
				// Decode streams whole rows from DRAM; a deeper lookahead keeps the
				// memory system busy while the kernel works on the current block.
				prefetch_block(rawptr(&w[bi+16]))
			} else {
				prefetch_block(rawptr(&w[bi+4]))
			}
			wb := &w[bi]
			q4b := iq4_nibbles(values, load_u8x16(&wb.qs[0]))
			d := quant.f16_to_f32(wb.d)
			sumi: [NR]x86.__m256i
			#unroll for t in 0..<NR {
				y := &ys[t][bi]
				p := mul_add_i8(q4b, load_u8x32(&y.qs[0]))
				sumi[t] = x86._mm256_madd_epi16(ones, p)
			}
			#unroll for t in 0..<NR {
				acc[t] = x86._mm256_fmadd_ps(
					x86._mm256_set1_ps(d*quant.f16_to_f32(ys[t][bi].d)),
					x86._mm256_cvtepi32_ps(sumi[t]),
					acc[t],
				)
			}
		}
		#unroll for t in 0..<NR {
			out[t] = hsum_f32x8(acc[t])
		}
	}

	@(enable_target_feature = VEC_FEATURES)
	dot_iq4_nl_avx2 :: proc "c" (
		w: [4][^]quant.Block_IQ4_NL,
		nb: int,
		ys: [$TL][^]quant.Block_Q8_0,
		out: [^]f32,
	) #no_bounds_check {
		when TL == 1 {
			one: [1][^]quant.Block_Q8_0 = {ys[0]}
			for r in 0..<4 {
				iq4_nl_row_n(w[r], nb, one, &out[r])
			}
		} else when TL == 2 {
			for r in 0..<4 {
				iq4_nl_row_n(w[r], nb, ys, &out[r*TL])
			}
		} else {
			group: [4][^]quant.Block_Q8_0
			for r in 0..<4 {
				for t0 := 0; t0 < TL; t0 += 4 {
					n := min(4, TL-t0)
					for i in 0..<4 {
						group[i] = ys[t0 + min(i, n-1)]
					}
					res: [4]f32
					iq4_nl_row_n(w[r], nb, group, &res[0])
					for i in 0..<n {
						out[r*TL+t0+i] = res[i]
					}
				}
			}
		}
	}

	// -----------------------------------------------------------------------
	// Q8_0 . Q8_0
	// -----------------------------------------------------------------------

	@(private = "file", enable_target_feature = VEC_FEATURES)
	q8_0_row_n :: #force_inline proc "c" (
		w: [^]quant.Block_Q8_0,
		nb: int,
		ys: [$NR][^]quant.Block_Q8_0,
		out: [^]f32,
	) #no_bounds_check {
		ones := x86._mm256_set1_epi16(1)
		acc: [NR]x86.__m256
		for bi in 0..<nb {
			when NR == 1 {
				// Decode streams whole rows from DRAM; a deeper lookahead keeps the
				// memory system busy while the kernel works on the current block.
				prefetch_block(rawptr(&w[bi+16]))
			} else {
				prefetch_block(rawptr(&w[bi+4]))
			}
			wb := &w[bi]
			q := load_u8x32(&wb.qs[0])
			d := quant.f16_to_f32(wb.d)
			sumi: [NR]x86.__m256i
			#unroll for t in 0..<NR {
				p := mul_add_i8(q, load_u8x32(&ys[t][bi].qs[0]))
				sumi[t] = x86._mm256_madd_epi16(ones, p)
			}
			#unroll for t in 0..<NR {
				acc[t] = x86._mm256_fmadd_ps(
					x86._mm256_set1_ps(d*quant.f16_to_f32(ys[t][bi].d)),
					x86._mm256_cvtepi32_ps(sumi[t]),
					acc[t],
				)
			}
		}
		#unroll for t in 0..<NR {
			out[t] = hsum_f32x8(acc[t])
		}
	}

	@(enable_target_feature = VEC_FEATURES)
	dot_q8_0_avx2 :: proc "c" (
		w: [4][^]quant.Block_Q8_0,
		nb: int,
		ys: [$TL][^]quant.Block_Q8_0,
		out: [^]f32,
	) #no_bounds_check {
		when TL == 1 {
			one: [1][^]quant.Block_Q8_0 = {ys[0]}
			for r in 0..<4 {
				q8_0_row_n(w[r], nb, one, &out[r])
			}
		} else when TL == 2 {
			for r in 0..<4 {
				q8_0_row_n(w[r], nb, ys, &out[r*TL])
			}
		} else {
			group: [4][^]quant.Block_Q8_0
			for r in 0..<4 {
				for t0 := 0; t0 < TL; t0 += 4 {
					n := min(4, TL-t0)
					for i in 0..<4 {
						group[i] = ys[t0 + min(i, n-1)]
					}
					res: [4]f32
					q8_0_row_n(w[r], nb, group, &res[0])
					for i in 0..<n {
						out[r*TL+t0+i] = res[i]
					}
				}
			}
		}
	}

	// -----------------------------------------------------------------------
	// F32 / F16 / BF16 . F32
	// -----------------------------------------------------------------------

	@(private = "file", enable_target_feature = VEC_FEATURES)
	f32_row_n :: #force_inline proc "c" (
		w: [^]f32,
		n: int,
		xs: [$NR][^]f32,
		out: [^]f32,
	) #no_bounds_check {
		nv := n - n%8
		acc: [NR]x86.__m256
		for i in 0..<nv/8 {
			idx := i*8
			wv := load_f32x8(w[idx:])
			#unroll for t in 0..<NR {
				acc[t] = x86._mm256_fmadd_ps(wv, load_f32x8(xs[t][idx:]), acc[t])
			}
		}
		val: [NR]f32
		#unroll for t in 0..<NR {
			val[t] = hsum_f32x8(acc[t])
		}
		for k in nv..<n {
			#unroll for t in 0..<NR {
				val[t] += w[k]*xs[t][k]
			}
		}
		#unroll for t in 0..<NR {
			out[t] = val[t]
		}
	}

	@(enable_target_feature = VEC_FEATURES)
	dot_f32_avx2 :: proc "c" (
		w: [4][^]f32,
		n: int,
		xs: [$TL][^]f32,
		out: [^]f32,
	) #no_bounds_check {
		for r in 0..<4 {
			f32_row_n(w[r], n, xs, &out[r*TL])
		}
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	f16_row_n :: #force_inline proc "c" (
		w: [^]u16,
		n: int,
		xs: [$NR][^]f32,
		out: [^]f32,
	) #no_bounds_check {
		nv := n - n%8
		acc: [NR]x86.__m256
		for i in 0..<nv/8 {
			idx := i*8
			wv := load_f16x8(w[idx:])
			#unroll for t in 0..<NR {
				acc[t] = x86._mm256_fmadd_ps(wv, load_f32x8(xs[t][idx:]), acc[t])
			}
		}
		val: [NR]f32
		#unroll for t in 0..<NR {
			val[t] = hsum_f32x8(acc[t])
		}
		for k in nv..<n {
			#unroll for t in 0..<NR {
				val[t] += quant.f16_to_f32(w[k])*xs[t][k]
			}
		}
		#unroll for t in 0..<NR {
			out[t] = val[t]
		}
	}

	@(enable_target_feature = VEC_FEATURES)
	dot_f16_avx2 :: proc "c" (
		w: [4][^]u16,
		n: int,
		xs: [$TL][^]f32,
		out: [^]f32,
	) #no_bounds_check {
		for r in 0..<4 {
			f16_row_n(w[r], n, xs, &out[r*TL])
		}
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	bf16_row_n :: #force_inline proc "c" (
		w: [^]u16,
		n: int,
		xs: [$NR][^]f32,
		out: [^]f32,
	) #no_bounds_check {
		nv := n - n%8
		acc: [NR]x86.__m256
		for i in 0..<nv/8 {
			idx := i*8
			bits := x86._mm256_slli_epi32(
				x86._mm256_cvtepu16_epi32(load_u8x16(w[idx:])),
				16,
			)
			wv := x86._mm256_castsi256_ps(bits)
			#unroll for t in 0..<NR {
				acc[t] = x86._mm256_fmadd_ps(wv, load_f32x8(xs[t][idx:]), acc[t])
			}
		}
		val: [NR]f32
		#unroll for t in 0..<NR {
			val[t] = hsum_f32x8(acc[t])
		}
		for k in nv..<n {
			#unroll for t in 0..<NR {
				val[t] += quant.bf16_to_f32(w[k])*xs[t][k]
			}
		}
		#unroll for t in 0..<NR {
			out[t] = val[t]
		}
	}

	@(enable_target_feature = VEC_FEATURES)
	dot_bf16_avx2 :: proc "c" (
		w: [4][^]u16,
		n: int,
		xs: [$TL][^]f32,
		out: [^]f32,
	) #no_bounds_check {
		for r in 0..<4 {
			bf16_row_n(w[r], n, xs, &out[r*TL])
		}
	}

	// -----------------------------------------------------------------------
	// Attention inner loops
	// -----------------------------------------------------------------------

	// Q·K for one query head: four vector accumulator chains plus a scalar tail,
	// with the same reduction tree for the F32 and F16 cache variants.
	@(private = "file", enable_target_feature = VEC_FEATURES)
	head_dot_f32 :: #force_inline proc "c" (
		q: [^]f32,
		k: [^]f32,
		n: int,
	) -> f32 #no_bounds_check {
		nv := n - n%8
		a0 := x86._mm256_setzero_ps()
		a1 := x86._mm256_setzero_ps()
		a2 := x86._mm256_setzero_ps()
		a3 := x86._mm256_setzero_ps()
		i := 0
		for ; i+32 <= nv; i += 32 {
			a0 = x86._mm256_fmadd_ps(load_f32x8(q[i:]), load_f32x8(k[i:]), a0)
			a1 = x86._mm256_fmadd_ps(load_f32x8(q[i+8:]), load_f32x8(k[i+8:]), a1)
			a2 = x86._mm256_fmadd_ps(load_f32x8(q[i+16:]), load_f32x8(k[i+16:]), a2)
			a3 = x86._mm256_fmadd_ps(load_f32x8(q[i+24:]), load_f32x8(k[i+24:]), a3)
		}
		for ; i < nv; i += 8 {
			a0 = x86._mm256_fmadd_ps(load_f32x8(q[i:]), load_f32x8(k[i:]), a0)
		}
		sum := hsum_f32x8(x86._mm256_add_ps(x86._mm256_add_ps(a0, a1), x86._mm256_add_ps(a2, a3)))
		for ; i < n; i += 1 {
			sum += q[i]*k[i]
		}
		return sum
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	head_dot_f16 :: #force_inline proc "c" (
		q: [^]f32,
		k: [^]u16,
		n: int,
	) -> f32 #no_bounds_check {
		nv := n - n%8
		a0 := x86._mm256_setzero_ps()
		a1 := x86._mm256_setzero_ps()
		a2 := x86._mm256_setzero_ps()
		a3 := x86._mm256_setzero_ps()
		i := 0
		for ; i+32 <= nv; i += 32 {
			a0 = x86._mm256_fmadd_ps(load_f32x8(q[i:]), load_f16x8(k[i:]), a0)
			a1 = x86._mm256_fmadd_ps(load_f32x8(q[i+8:]), load_f16x8(k[i+8:]), a1)
			a2 = x86._mm256_fmadd_ps(load_f32x8(q[i+16:]), load_f16x8(k[i+16:]), a2)
			a3 = x86._mm256_fmadd_ps(load_f32x8(q[i+24:]), load_f16x8(k[i+24:]), a3)
		}
		for ; i < nv; i += 8 {
			a0 = x86._mm256_fmadd_ps(load_f32x8(q[i:]), load_f16x8(k[i:]), a0)
		}
		sum := hsum_f32x8(x86._mm256_add_ps(x86._mm256_add_ps(a0, a1), x86._mm256_add_ps(a2, a3)))
		for ; i < n; i += 1 {
			sum += q[i]*quant.f16_to_f32(k[i])
		}
		return sum
	}

	// Attention for one (token, head) pair against a F32 or F16 KV cache.
	// `k_cache`/`v_cache` are typed views over the full cache, indexed by absolute
	// position. The two-pass softmax (max first, then normalize) is kept so no
	// per-key logit buffer is needed.
	@(enable_target_feature = VEC_FEATURES)
	attention_head_f32_avx2 :: proc "c" (
		out_head, q_head: []f32,
		k_cache, v_cache: []f32,
		kv_dim, head_dim, kv_head, first_key, last_key: int,
		scale: f32,
	) #no_bounds_check {
		k_off := kv_head*head_dim
		nv := head_dim - head_dim%8

		max_score := NEG_INF_F32
		for key_pos in first_key..=last_key {
			row := key_pos*kv_dim + k_off
			score := head_dot_f32(raw_data(q_head), &k_cache[row], head_dim)*scale
			if score > max_score {
				max_score = score
			}
		}

		zero := x86._mm256_setzero_ps()
		for i in 0..<nv/8 {
			x86._mm256_storeu_ps(&out_head[i*8], zero)
		}
		for d in nv..<head_dim {
			out_head[d] = 0
		}
		sum := f32(0)
		for key_pos in first_key..=last_key {
			k_row := key_pos*kv_dim + k_off
			v_row := k_row
			weight := math.exp_f32(head_dot_f32(raw_data(q_head), &k_cache[k_row], head_dim)*scale - max_score)
			sum += weight
			w := x86._mm256_set1_ps(weight)
			for i in 0..<nv/8 {
				x86._mm256_storeu_ps(
					&out_head[i*8],
					x86._mm256_fmadd_ps(w, load_f32x8(&v_cache[v_row+i*8]), load_f32x8(&out_head[i*8])),
				)
			}
			for d in nv..<head_dim {
				out_head[d] += weight*v_cache[v_row+d]
			}
		}
		inv := 1.0/sum
		iv := x86._mm256_set1_ps(inv)
		for i in 0..<nv/8 {
			x86._mm256_storeu_ps(&out_head[i*8], x86._mm256_mul_ps(load_f32x8(&out_head[i*8]), iv))
		}
		for d in nv..<head_dim {
			out_head[d] *= inv
		}
	}

	@(enable_target_feature = VEC_FEATURES)
	attention_head_f16_avx2 :: proc "c" (
		out_head, q_head: []f32,
		k_cache, v_cache: []u16,
		kv_dim, head_dim, kv_head, first_key, last_key: int,
		scale: f32,
	) #no_bounds_check {
		k_off := kv_head*head_dim
		nv := head_dim - head_dim%8

		max_score := NEG_INF_F32
		for key_pos in first_key..=last_key {
			row := key_pos*kv_dim + k_off
			score := head_dot_f16(raw_data(q_head), &k_cache[row], head_dim)*scale
			if score > max_score {
				max_score = score
			}
		}

		zero := x86._mm256_setzero_ps()
		for i in 0..<nv/8 {
			x86._mm256_storeu_ps(&out_head[i*8], zero)
		}
		for d in nv..<head_dim {
			out_head[d] = 0
		}
		sum := f32(0)
		for key_pos in first_key..=last_key {
			k_row := key_pos*kv_dim + k_off
			v_row := k_row
			weight := math.exp_f32(head_dot_f16(raw_data(q_head), &k_cache[k_row], head_dim)*scale - max_score)
			sum += weight
			w := x86._mm256_set1_ps(weight)
			for i in 0..<nv/8 {
				x86._mm256_storeu_ps(
					&out_head[i*8],
					x86._mm256_fmadd_ps(w, load_f16x8(&v_cache[v_row+i*8]), load_f32x8(&out_head[i*8])),
				)
			}
			for d in nv..<head_dim {
				out_head[d] += weight*quant.f16_to_f32(v_cache[v_row+d])
			}
		}
		inv := 1.0/sum
		iv := x86._mm256_set1_ps(inv)
		for i in 0..<nv/8 {
			x86._mm256_storeu_ps(&out_head[i*8], x86._mm256_mul_ps(load_f32x8(&out_head[i*8]), iv))
		}
		for d in nv..<head_dim {
			out_head[d] *= inv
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
