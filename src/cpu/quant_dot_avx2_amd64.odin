#+build amd64
package cpu

import "base:intrinsics"
import "core:simd/x86"
import "../quant"

// Zen 3 vector kernels for the fused quantized products and activation quantizers.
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
// live accumulator in a YMM register. Single-token Q8_K products instead share
// each activation vector across four weight rows.
//
// Weight rows are addressed by one base pointer each, so a partial tile can
// repeat the last real row instead of reading past the payload. All vector
// loads are unaligned: GGUF blocks are packed and the activation buffers only
// guarantee element alignment.

@(private)
VEC_FEATURES :: "sse,sse2,ssse3,sse4.1,avx,avx2,fma,f16c"

when AVX2_KERNELS {
	// -----------------------------------------------------------------------
	// Shared helpers
	// -----------------------------------------------------------------------

	// Lane-wise sums matching ggml's hsum_float_8 order. The add tree is fixed
	// so every kernel that reduces a block accumulator produces the same bits,
	// whatever its row/token tile.
	@(private = "file", enable_target_feature = VEC_FEATURES)
	hsum_f32x8 :: #force_inline proc "c" (v: x86.__m256) -> f32 {
		a := transmute([8]f32)v
		return ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]))
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	hsum_i32x4 :: #force_inline proc "c" (v: x86.__m128i) -> i32 {
		a := transmute([4]i32)v
		return (a[0] + a[2]) + (a[1] + a[3])
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	hsum_f32x4 :: #force_inline proc "c" (v: x86.__m128) -> f32 {
		a := transmute([4]f32)v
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

	@(private, enable_target_feature = VEC_FEATURES)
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

	// Unpacks the 12 packed q4_K/q5_K scale bytes into 8 scale bytes (in GPRs)
	// and 8 unsigned minimums (as i16 lanes in an XMM register), matching
	// quant.get_scale_min_k4 without the vector broadcast/shuffle overhead.
	@(private = "file", enable_target_feature = VEC_FEATURES)
	decode_k_scales_gpr :: #force_inline proc "c" (scales: [^]u8) -> (sc64: u64, mins16: x86.__m128i) {
		KMASK1 :: 0x3f3f3f3f
		KMASK2 :: 0x0f0f0f0f
		KMASK3 :: 0x03030303
		u0 := intrinsics.unaligned_load(cast(^u32)&scales[0])
		u1 := intrinsics.unaligned_load(cast(^u32)&scales[4])
		u2 := intrinsics.unaligned_load(cast(^u32)&scales[8])
		s_hi := (u2 & KMASK2) | (((u0 >> 6) & KMASK3) << 4)
		m_hi := ((u2 >> 4) & KMASK2) | (((u1 >> 6) & KMASK3) << 4)
		sc64 = u64(u0 & KMASK1) | (u64(s_hi) << 32)
		mins16 = x86._mm_cvtepu8_epi16(x86._mm_set_epi32(0, 0, i32(m_hi), i32(u1 & KMASK1)))
		return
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
	@(private, enable_target_feature = VEC_FEATURES)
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

	@(private = "file", enable_target_feature = VEC_FEATURES)
	q8k_decode_rows :: #force_inline proc "c" (
		w: [4][^]$W,
		nb: int,
		y: [^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		acc: [4]x86.__m256
		when W == quant.Block_Q4_K || W == quant.Block_Q5_K {
			mins: [4]f32
		}
		for bi in 0..<nb {
			if bi+16 < nb {
				#unroll for row in 0..<4 {
					prefetch_block(rawptr(&w[row][bi+16]))
				}
			}
			yb := &y[bi]
			sums: [4]x86.__m256i
			when W == quant.Block_Q4_K || W == quant.Block_Q5_K {
				scales: [4]x86.__m128i
				y_sums := q8_k_sub_sums(yb)
				#unroll for row in 0..<4 {
					wb := &w[row][bi]
					decoded := decode_k_scales(&wb.scales[0])
					scales[row] = x86._mm256_castsi256_si128(decoded)
					mins16 := x86._mm256_extracti128_si256(decoded, 1)
					mins[row] += -quant.f16_to_f32(wb.dmin)*yb.d*f32(hsum_i32x4(x86._mm_madd_epi16(mins16, y_sums)))
				}
				#unroll for pair in 0..<quant.QK_K/64 {
					y_lo := load_u8x32(&yb.qs[64*pair])
					y_hi := load_u8x32(&yb.qs[64*pair+32])
					mask := x86._mm256_set1_epi8(0x0f)
					#unroll for row in 0..<4 {
						wb := &w[row][bi]
						bits := load_u8x32(&wb.qs[32*pair])
						lo := x86._mm256_and_si256(bits, mask)
						hi := x86._mm256_and_si256(x86._mm256_srli_epi16(bits, 4), mask)
						when W == quant.Block_Q5_K {
							high_bits := load_u8x32(&wb.qh[0])
							switch pair {
							case 0: high_bits = x86._mm256_slli_epi16(high_bits, 4)
							case 1: high_bits = x86._mm256_slli_epi16(high_bits, 2)
							case 3: high_bits = x86._mm256_srli_epi16(high_bits, 2)
							}
							fifth_bit := x86._mm256_set1_epi8(16)
							lo = x86._mm256_or_si256(lo, x86._mm256_and_si256(high_bits, fifth_bit))
							hi = x86._mm256_or_si256(hi, x86._mm256_and_si256(x86._mm256_srli_epi16(high_bits, 1), fifth_bit))
						}
						scale_lo, scale_hi := scale_pair(x86._mm256_broadcastsi128_si256(scales[row]), 2*pair)
						sum_lo := x86._mm256_madd_epi16(scale_lo, x86._mm256_maddubs_epi16(lo, y_lo))
						sum_hi := x86._mm256_madd_epi16(scale_hi, x86._mm256_maddubs_epi16(hi, y_hi))
						sums[row] = x86._mm256_add_epi32(sums[row], x86._mm256_add_epi32(sum_lo, sum_hi))
					}
				}
			} else when W == quant.Block_Q6_K {
				for group in 0..<quant.QK_K/32 {
					y_group := load_u8x32(&yb.qs[32*group])
					ql_offset := 64*(group/4) + 32*(group%2)
					qh_offset := 32*(group/4)
					lo_shift := x86._mm_cvtsi32_si128(i32(4*((group/2)%2)))
					hi_shift := x86._mm_cvtsi32_si128(i32(2*(group%4)))
					#unroll for row in 0..<4 {
						wb := &w[row][bi]
						lo := x86._mm256_srl_epi16(load_u8x32(&wb.ql[ql_offset]), lo_shift)
						hi := x86._mm256_srl_epi16(load_u8x32(&wb.qh[qh_offset]), hi_shift)
						bits := x86._mm256_or_si256(
							x86._mm256_and_si256(lo, x86._mm256_set1_epi8(15)),
							x86._mm256_slli_epi16(x86._mm256_and_si256(hi, x86._mm256_set1_epi8(3)), 4),
						)
						scales := x86._mm256_cvtepi8_epi16(load_u8x16(&wb.scales[0]))
						sums[row] = x86._mm256_add_epi32(sums[row], q6k_scale(
							x86._mm256_maddubs_epi16(bits, y_group), scales, group,
						))
					}
				}
				y_sums := load_u8x32(&yb.bsums[0])
				#unroll for row in 0..<4 {
					scales := x86._mm256_cvtepi8_epi16(load_u8x16(&w[row][bi].scales[0]))
					bias := x86._mm256_slli_epi32(x86._mm256_madd_epi16(y_sums, scales), 5)
					sums[row] = x86._mm256_sub_epi32(sums[row], bias)
				}
			} else when W == quant.Block_IQ4_XS {
				values := load_u8x16(&quant.KVALUES_IQ4NL[0])
				for group in 0..<quant.QK_K/32 {
					y_group := load_u8x32(&yb.qs[32*group])
					#unroll for row in 0..<4 {
						wb := &w[row][bi]
						bits := iq4_nibbles(values, load_u8x16(&wb.qs[16*group]))
						low := (wb.scales_l[group/2] >> uint(4*(group%2))) & 15
						high := u8((wb.scales_h >> uint(2*group)) & 3)
						scale := x86._mm256_set1_epi16(i16(low | (high << 4)) - 32)
						sums[row] = x86._mm256_add_epi32(sums[row], x86._mm256_madd_epi16(
							scale, mul_add_i8(bits, y_group),
						))
					}
				}
			}
			#unroll for row in 0..<4 {
				acc[row] = x86._mm256_fmadd_ps(
					x86._mm256_set1_ps(quant.f16_to_f32(w[row][bi].d)*yb.d),
					x86._mm256_cvtepi32_ps(sums[row]),
					acc[row],
				)
			}
		}
		#unroll for row in 0..<4 {
			out[row] = hsum_f32x8(acc[row])
			when W == quant.Block_Q4_K || W == quant.Block_Q5_K {
				out[row] += mins[row]
			}
		}
	}

	// -----------------------------------------------------------------------
	@(private = "file", enable_target_feature = VEC_FEATURES)
	q3k_scales :: #force_inline proc "c" (packed: [^]u8) -> x86.__m128i {
		low := intrinsics.unaligned_load(cast(^u32)&packed[0])
		mid := intrinsics.unaligned_load(cast(^u32)&packed[4])
		high := intrinsics.unaligned_load(cast(^u32)&packed[8])
		values := x86._mm_set_epi32(
			i32(((mid >> 4) & 0x0f0f0f0f) | ((high >> 2) & 0x30303030)),
			i32(((low >> 4) & 0x0f0f0f0f) | (high & 0x30303030)),
			i32((mid & 0x0f0f0f0f) | ((high << 2) & 0x30303030)),
			i32((low & 0x0f0f0f0f) | ((high << 4) & 0x30303030)),
		)
		return x86._mm_sub_epi8(values, x86._mm_set1_epi8(32))
	}

	@(private, enable_target_feature = VEC_FEATURES)
	low_bit_tile :: proc "c" (
		weights: [$ROWS][^]$Weight,
		nb: int,
		acts: [$TOKENS][^]$Activation,
		out: [^]f32,
	) #no_bounds_check {
		when Weight == quant.Block_Q2_0 {
			acc: [ROWS][TOKENS]x86.__m256
			shifts := x86._mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)
			mask3 := x86._mm256_set1_epi32(3)
			one32 := x86._mm256_set1_epi32(1)
			for block in 0..<nb {
				#unroll for row in 0..<ROWS {
					weight := &weights[row][block]
					scale := x86._mm256_set1_ps(quant.f16_to_f32(weight.d))
					#unroll for group in 0..<8 {
						bits := intrinsics.unaligned_load(cast(^u16)&weight.qs[group*2])
						codes := x86._mm256_srlv_epi32(x86._mm256_set1_epi32(i32(bits)), shifts)
						values := x86._mm256_sub_epi32(x86._mm256_and_si256(codes, mask3), one32)
						decoded := x86._mm256_mul_ps(x86._mm256_cvtepi32_ps(values), scale)
						#unroll for token in 0..<TOKENS {
							input := load_f32x8(&acts[token][block*64+group*8])
							acc[row][token] = x86._mm256_fmadd_ps(decoded, input, acc[row][token])
						}
					}
				}
			}
			#unroll for row in 0..<ROWS {
				#unroll for token in 0..<TOKENS {
					out[row*TOKENS+token] = hsum_f32x8(acc[row][token])
				}
			}
		} else {
			acc: [ROWS][TOKENS]x86.__m256
			mask3 := x86._mm256_set1_epi8(3)
			for block in 0..<nb {
				#unroll for row in 0..<ROWS {
					weight := &weights[row][block]
					scale := quant.f16_to_f32(weight.d)
					when Weight == quant.Block_Q2_K {
						packed := load_u8x16(&weight.scales[0])
						scales := x86._mm_and_si128(packed, x86._mm_set1_epi8(15))
						mins := x86._mm256_srli_epi16(x86._mm256_cvtepu8_epi16(packed), 4)
						min_scale := -quant.f16_to_f32(weight.dmin)
					} else {
						scales := q3k_scales(&weight.scales[0])
					}
					paired := x86._mm_shuffle_epi8(scales, x86._mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15))
					lanes := x86._mm256_cvtepi8_epi16(paired)
					sums: [TOKENS]x86.__m256i
					for group in 0..<8 {
						packed_bits := load_u8x32(&weight.qs[0 if group < 4 else 32])
						shifted: x86.__m256i
						switch group % 4 {
						case 0:
							shifted = packed_bits
						case 1:
							shifted = x86._mm256_srli_epi16(packed_bits, 2)
						case 2:
							shifted = x86._mm256_srli_epi16(packed_bits, 4)
						case 3:
							shifted = x86._mm256_srli_epi16(packed_bits, 6)
						}
						codes := x86._mm256_and_si256(shifted, mask3)
						when Weight == quant.Block_Q3_K {
							high := load_u8x32(&weight.hmask[0])
							mask := x86._mm256_set1_epi8(transmute(i8)u8(1<<uint(group)))
							negative := x86._mm256_cmpeq_epi8(x86._mm256_and_si256(high, mask), x86._mm256_setzero_si256())
							bias := x86._mm256_and_si256(negative, x86._mm256_set1_epi8(4))
						}
						factors := x86._mm256_shuffle_epi8(lanes, load_u8x32(&SCALE_SHUFFLE_MASKS[group][0]))
						#unroll for token in 0..<TOKENS {
							input := load_u8x32(&acts[token][block].qs[32*group])
							pairs := x86._mm256_maddubs_epi16(codes, input)
							when Weight == quant.Block_Q3_K {
								pairs = x86._mm256_sub_epi16(pairs, x86._mm256_maddubs_epi16(bias, input))
							}
							sums[token] = x86._mm256_add_epi32(sums[token], x86._mm256_madd_epi16(factors, pairs))
						}
					}
					#unroll for token in 0..<TOKENS {
						act := &acts[token][block]
						when Weight == quant.Block_Q2_K {
							offsets := x86._mm256_madd_epi16(mins, load_u8x32(&act.bsums[0]))
							acc[row][token] = x86._mm256_fmadd_ps(x86._mm256_set1_ps(min_scale*act.d), x86._mm256_cvtepi32_ps(offsets), acc[row][token])
						}
						acc[row][token] = x86._mm256_fmadd_ps(x86._mm256_set1_ps(scale*act.d), x86._mm256_cvtepi32_ps(sums[token]), acc[row][token])
					}
				}
			}
			#unroll for row in 0..<ROWS {
				#unroll for token in 0..<TOKENS {
					out[row*TOKENS+token] = hsum_f32x8(acc[row][token])
				}
			}
		}
	}

	@(enable_target_feature = VEC_FEATURES)
	dot_low_bit_avx2 :: proc "c" (
		weights: [4][^]$Weight,
		nb: int,
		acts: [$TL][^]$Activation,
		out: [^]f32,
	) {
		when TL == 1 {
			// Stream one weight row at a time to avoid 4-row YMM spills and
			// keep hardware prefetching linear across blocks.
			for row in 0..<4 {
				low_bit_tile([1][^]Weight{weights[row]}, nb, acts, &out[row])
			}
		} else {
			NR :: min(TL, 8)
			for row in 0..<4 {
				for start := 0; start < TL; start += NR {
					group: [NR][^]Activation
					#unroll for token in 0..<NR {
						group[token] = acts[start+token]
					}
					low_bit_tile([1][^]Weight{weights[row]}, nb, group, &out[row*TL+start])
				}
			}
		}
	}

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
		min_acc: [NR]x86.__m128
		for bi in 0..<nb {
			wb := &w[bi]
			sc64, mins16 := decode_k_scales_gpr(&wb.scales[0])
			d := quant.f16_to_f32(wb.d)
			dmin := -quant.f16_to_f32(wb.dmin)
			sumi: [NR]x86.__m256i
			#unroll for t in 0..<NR {
				y := &ys[t][bi]
				q8s := q8_k_sub_sums(y)
				prod := x86._mm_madd_epi16(mins16, q8s)
				min_acc[t] = x86._mm_fmadd_ps(
					x86._mm_set1_ps(dmin*y.d),
					x86._mm_cvtepi32_ps(prod),
					min_acc[t],
				)
			}
			when NR == 1 {
				// Issue all four qs loads upfront when decoding one token.
				qs := [4]x86.__m256i{
					load_u8x32(&wb.qs[0]),
					load_u8x32(&wb.qs[32]),
					load_u8x32(&wb.qs[64]),
					load_u8x32(&wb.qs[96]),
				}
				y := &ys[0][bi]
				#unroll for j in 0..<4 {
					q4bits := qs[j]
					q4l := x86._mm256_and_si256(q4bits, m4)
					q4h := x86._mm256_and_si256(x86._mm256_srli_epi16(q4bits, 4), m4)
					scale_l := x86._mm256_set1_epi16(i16((sc64 >> uint(16*j)) & 0xff))
					scale_h := x86._mm256_set1_epi16(i16((sc64 >> uint(16*j+8)) & 0xff))
					pl := x86._mm256_madd_epi16(scale_l, x86._mm256_maddubs_epi16(q4l, load_u8x32(&y.qs[64*j])))
					ph := x86._mm256_madd_epi16(scale_h, x86._mm256_maddubs_epi16(q4h, load_u8x32(&y.qs[64*j+32])))
					sumi[0] = x86._mm256_add_epi32(sumi[0], x86._mm256_add_epi32(pl, ph))
				}
			} else {
				for j in 0..<nj {
					q4bits := load_u8x32(&wb.qs[32*j])
					q4l := x86._mm256_and_si256(q4bits, m4)
					scale_l := x86._mm256_set1_epi16(i16((sc64 >> uint(16*j)) & 0xff))
					#unroll for t in 0..<NR {
						p := x86._mm256_maddubs_epi16(q4l, load_u8x32(&ys[t][bi].qs[64*j]))
						sumi[t] = x86._mm256_add_epi32(sumi[t], x86._mm256_madd_epi16(scale_l, p))
					}
					q4h := x86._mm256_and_si256(x86._mm256_srli_epi16(q4bits, 4), m4)
					scale_h := x86._mm256_set1_epi16(i16((sc64 >> uint(16*j+8)) & 0xff))
					#unroll for t in 0..<NR {
						p := x86._mm256_maddubs_epi16(q4h, load_u8x32(&ys[t][bi].qs[64*j+32]))
						sumi[t] = x86._mm256_add_epi32(sumi[t], x86._mm256_madd_epi16(scale_h, p))
					}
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
			out[t] = hsum_f32x8(acc[t]) + hsum_f32x4(min_acc[t])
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
			for r in 0..<4 {
				q4k_row_n(w[r], nb, quant.QK_K/64, ys, &out[r])
			}
		} else when TL == 2 || TL == 3 || TL == 4 || TL == 8 {
			for r in 0..<4 {
				q4k_row_n(w[r], nb, quant.QK_K/64, ys, &out[r*TL])
			}
		} else {
			group: [8][^]quant.Block_Q8_K
			for r in 0..<4 {
				for t0 := 0; t0 < TL; t0 += 8 {
					n := min(8, TL-t0)
					for i in 0..<8 {
						group[i] = ys[t0 + min(i, n-1)]
					}
					res: [8]f32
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
		fifth := x86._mm256_set1_epi8(16)
		acc: [NR]x86.__m256
		min_acc: [NR]x86.__m128
		for bi in 0..<nb {
			wb := &w[bi]
			sc64, mins16 := decode_k_scales_gpr(&wb.scales[0])
			d := quant.f16_to_f32(wb.d)
			dmin := -quant.f16_to_f32(wb.dmin)
			sumi: [NR]x86.__m256i
			#unroll for t in 0..<NR {
				y := &ys[t][bi]
				q8s := q8_k_sub_sums(y)
				prod := x86._mm_madd_epi16(mins16, q8s)
				min_acc[t] = x86._mm_fmadd_ps(
					x86._mm_set1_ps(dmin*y.d),
					x86._mm_cvtepi32_ps(prod),
					min_acc[t],
				)
			}
			hbits := load_u8x32(&wb.qh[0])
			for j in 0..<nj {
				hb: x86.__m256i
				switch j {
				case 0: hb = x86._mm256_slli_epi16(hbits, 4)
				case 1: hb = x86._mm256_slli_epi16(hbits, 2)
				case 2: hb = hbits
				case:   hb = x86._mm256_srli_epi16(hbits, 2)
				}
				q5bits := load_u8x32(&wb.qs[32*j])
				q5l := x86._mm256_or_si256(x86._mm256_and_si256(q5bits, m4), x86._mm256_and_si256(hb, fifth))
				scale_l := x86._mm256_set1_epi16(i16((sc64 >> uint(16*j)) & 0xff))
				#unroll for t in 0..<NR {
					p := x86._mm256_maddubs_epi16(q5l, load_u8x32(&ys[t][bi].qs[64*j]))
					sumi[t] = x86._mm256_add_epi32(sumi[t], x86._mm256_madd_epi16(scale_l, p))
				}
				q5h := x86._mm256_or_si256(
					x86._mm256_and_si256(x86._mm256_srli_epi16(q5bits, 4), m4),
					x86._mm256_and_si256(x86._mm256_srli_epi16(hb, 1), fifth),
				)
				scale_h := x86._mm256_set1_epi16(i16((sc64 >> uint(16*j+8)) & 0xff))
				#unroll for t in 0..<NR {
					p := x86._mm256_maddubs_epi16(q5h, load_u8x32(&ys[t][bi].qs[64*j+32]))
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
			out[t] = hsum_f32x8(acc[t]) + hsum_f32x4(min_acc[t])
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
			for r in 0..<4 {
				q5k_row_n(w[r], nb, quant.QK_K/64, ys, &out[r])
			}
		} else when TL == 2 || TL == 3 || TL == 4 || TL == 8 {
			for r in 0..<4 {
				q5k_row_n(w[r], nb, quant.QK_K/64, ys, &out[r*TL])
			}
		} else {
			group: [8][^]quant.Block_Q8_K
			for r in 0..<4 {
				for t0 := 0; t0 < TL; t0 += 8 {
					n := min(8, TL-t0)
					for i in 0..<8 {
						group[i] = ys[t0 + min(i, n-1)]
					}
					res: [8]f32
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
	q6k_scale :: #force_inline proc "c" (p, scales: x86.__m256i, group: int, shuffle: x86.__m256i) -> x86.__m256i {
		pair := x86._mm256_permutevar8x32_epi32(scales, x86._mm256_set1_epi32(i32(group)))
		return x86._mm256_madd_epi16(x86._mm256_shuffle_epi8(pair, shuffle), p)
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
		shuffle := x86._mm256_set_m128i(x86._mm_set1_epi16(0x0302), x86._mm_set1_epi16(0x0100))
		acc: [NR]x86.__m256
		for bi in 0..<nb {
			wb := &w[bi]
			scales16 := x86._mm256_cvtepi8_epi16(load_u8x16(&wb.scales[0]))
			sumi: [NR]x86.__m256i
			for half in 0..<nh {
				group := 4*half
				q4bits1 := load_u8x32(&wb.ql[64*half])
				q4bits_h := load_u8x32(&wb.qh[32*half])
				q4_0 := x86._mm256_or_si256(
					x86._mm256_and_si256(q4bits1, m15),
					x86._mm256_slli_epi16(x86._mm256_and_si256(q4bits_h, m3), 4),
				)
				sc0 := x86._mm256_shuffle_epi8(x86._mm256_permutevar8x32_epi32(scales16, x86._mm256_set1_epi32(i32(group))), shuffle)
				#unroll for t in 0..<NR {
					p0 := x86._mm256_maddubs_epi16(q4_0, load_u8x32(&ys[t][bi].qs[128*half+0]))
					sumi[t] = x86._mm256_add_epi32(sumi[t], x86._mm256_madd_epi16(sc0, p0))
				}
				q4_2 := x86._mm256_or_si256(
					x86._mm256_and_si256(x86._mm256_srli_epi16(q4bits1, 4), m15),
					x86._mm256_and_si256(q4bits_h, m48),
				)
				sc2 := x86._mm256_shuffle_epi8(x86._mm256_permutevar8x32_epi32(scales16, x86._mm256_set1_epi32(i32(group+2))), shuffle)
				#unroll for t in 0..<NR {
					p2 := x86._mm256_maddubs_epi16(q4_2, load_u8x32(&ys[t][bi].qs[128*half+64]))
					sumi[t] = x86._mm256_add_epi32(sumi[t], x86._mm256_madd_epi16(sc2, p2))
				}
				q4bits2 := load_u8x32(&wb.ql[64*half+32])
				q4_1 := x86._mm256_or_si256(
					x86._mm256_and_si256(q4bits2, m15),
					x86._mm256_slli_epi16(x86._mm256_and_si256(q4bits_h, m12), 2),
				)
				sc1 := x86._mm256_shuffle_epi8(x86._mm256_permutevar8x32_epi32(scales16, x86._mm256_set1_epi32(i32(group+1))), shuffle)
				#unroll for t in 0..<NR {
					p1 := x86._mm256_maddubs_epi16(q4_1, load_u8x32(&ys[t][bi].qs[128*half+32]))
					sumi[t] = x86._mm256_add_epi32(sumi[t], x86._mm256_madd_epi16(sc1, p1))
				}
				q4_3 := x86._mm256_or_si256(
					x86._mm256_and_si256(x86._mm256_srli_epi16(q4bits2, 4), m15),
					x86._mm256_srli_epi16(x86._mm256_and_si256(q4bits_h, mc0), 2),
				)
				sc3 := x86._mm256_shuffle_epi8(x86._mm256_permutevar8x32_epi32(scales16, x86._mm256_set1_epi32(i32(group+3))), shuffle)
				#unroll for t in 0..<NR {
					p3 := x86._mm256_maddubs_epi16(q4_3, load_u8x32(&ys[t][bi].qs[128*half+96]))
					sumi[t] = x86._mm256_add_epi32(sumi[t], x86._mm256_madd_epi16(sc3, p3))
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
			for r in 0..<4 {
				q6k_row_n(w[r], nb, quant.QK_K/128, ys, &out[r])
			}
		} else when TL == 2 || TL == 3 || TL == 4 || TL == 8 {
			for r in 0..<4 {
				q6k_row_n(w[r], nb, quant.QK_K/128, ys, &out[r*TL])
			}
		} else {
			group: [8][^]quant.Block_Q8_K
			for r in 0..<4 {
				for t0 := 0; t0 < TL; t0 += 8 {
					n := min(8, TL-t0)
					for i in 0..<8 {
						group[i] = ys[t0 + min(i, n-1)]
					}
					res: [8]f32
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
	@(private, enable_target_feature = VEC_FEATURES)
	mul_add_i8 :: #force_inline proc "c" (a, b: x86.__m256i) -> x86.__m256i {
		ax := x86._mm256_sign_epi8(a, a)
		sb := x86._mm256_sign_epi8(b, a)
		return x86._mm256_maddubs_epi16(ax, sb)
	}

	@(private, enable_target_feature = VEC_FEATURES)
	iq_apply_signs :: #force_inline proc "c" (
		grid: x86.__m256i,
		flags: i32,
		sign_bits, sign_bytes: x86.__m256i,
	) -> x86.__m256i {
		signs := x86._mm256_shuffle_epi8(x86._mm256_set1_epi32(flags), sign_bytes)
		negate := x86._mm256_cmpeq_epi8(x86._mm256_and_si256(signs, sign_bits), sign_bits)
		return x86._mm256_sub_epi8(x86._mm256_xor_si256(grid, negate), negate)
	}

	@(private = "file")
	iq_sign_lanes := iq_expand_signs()

	@(private = "file")
	iq_expand_signs :: proc "contextless" () -> (lanes: [128]i64) {
		for flags, code in quant.KSIGNS_IQ2XS {
			signs: [8]i8
			for &sign, bit in signs {
				sign = -1 if flags & (1 << u8(bit)) != 0 else 1
			}
			lanes[code] = transmute(i64)signs
		}
		return
	}

	@(private, enable_target_feature = VEC_FEATURES)
	iq_code_signs :: #force_inline proc "c" (codes: u32) -> x86.__m256i {
		return x86._mm256_setr_epi64x(
			iq_sign_lanes[codes & 127],
			iq_sign_lanes[(codes >> 7) & 127],
			iq_sign_lanes[(codes >> 14) & 127],
			iq_sign_lanes[(codes >> 21) & 127],
		)
	}

	@(private, enable_target_feature = VEC_FEATURES)
	iq3xxs_grid_scalar :: #force_inline proc "c" (qs: []u8) -> x86.__m256i #no_bounds_check {
		// Scalar L1 loads avoid Zen 3's microcoded vpgatherdd (~55% faster).
		g := &quant.IQ3XXS_GRID
		q := intrinsics.unaligned_load(cast(^u64)raw_data(qs))
		return x86._mm256_setr_epi32(
			i32(g[q & 0xff]),
			i32(g[(q >> 8) & 0xff]),
			i32(g[(q >> 16) & 0xff]),
			i32(g[(q >> 24) & 0xff]),
			i32(g[(q >> 32) & 0xff]),
			i32(g[(q >> 40) & 0xff]),
			i32(g[(q >> 48) & 0xff]),
			i32(g[q >> 56]),
		)
	}

	@(private, enable_target_feature = VEC_FEATURES)
	iq3s_grid_scalar :: #force_inline proc "c" (qs: []u8, qh_byte: u8) -> x86.__m256i #no_bounds_check {
		g := &quant.IQ3S_GRID
		qh := u32(qh_byte)
		return x86._mm256_setr_epi32(
			i32(g[u32(qs[0]) | ((qh << 8) & 256)]),
			i32(g[u32(qs[1]) | ((qh << 7) & 256)]),
			i32(g[u32(qs[2]) | ((qh << 6) & 256)]),
			i32(g[u32(qs[3]) | ((qh << 5) & 256)]),
			i32(g[u32(qs[4]) | ((qh << 4) & 256)]),
			i32(g[u32(qs[5]) | ((qh << 3) & 256)]),
			i32(g[u32(qs[6]) | ((qh << 2) & 256)]),
			i32(g[u32(qs[7]) | ((qh << 1) & 256)]),
		)
	}

	@(private, enable_target_feature = VEC_FEATURES)
	iq_unpack_group :: #force_inline proc "c" (
		block: ^$W,
		group: int,
		sign_bits, sign_bytes: x86.__m256i,
	) -> (signed_grid, scales: x86.__m256i) #no_bounds_check {
		when W == quant.Block_IQ2_XXS {
			base := group*4
			indices := intrinsics.unaligned_load(cast(^u32)&block.qs[base])
			sign_scales := intrinsics.unaligned_load(cast(^u32)&block.qs[base+2])
			grids: [4]u64
			#unroll for part in 0..<4 {
				grids[part] = quant.IQ2XXS_GRID[(indices >> u32(8*part)) & 255]
			}
			grid := x86._mm256_setr_epi64x(
				i64(grids[0]),
				i64(grids[1]),
				i64(grids[2]),
				i64(grids[3]),
			)
			signed_grid = x86._mm256_sign_epi8(grid, iq_code_signs(sign_scales))
			scales = x86._mm256_set1_epi16(i16(1 + 2*(sign_scales >> 28)))
		} else when W == quant.Block_IQ2_XS {
			grids: [4]u64
			signs: [4]i64
			#unroll for part in 0..<4 {
				value := block.qs[group*4+part]
				grids[part] = quant.IQ2XS_GRID[value & 511]
				signs[part] = iq_sign_lanes[value >> 9]
			}
			grid := x86._mm256_setr_epi64x(
				i64(grids[0]),
				i64(grids[1]),
				i64(grids[2]),
				i64(grids[3]),
			)
			signed_grid = x86._mm256_sign_epi8(grid, x86._mm256_setr_epi64x(signs[0], signs[1], signs[2], signs[3]))
			scale := block.scales[group]
			lo := x86._mm_set1_epi16(i16(1 + 2*(scale & 15)))
			hi := x86._mm_set1_epi16(i16(1 + 2*(scale >> 4)))
			scales = x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(lo), hi, 1)
		} else when W == quant.Block_IQ2_S {
			high := u32(block.qh[group])
			base := group*4
			grid := x86._mm256_setr_epi64x(
				i64(quant.IQ2S_GRID[u32(block.qs[base]) | ((high << 8) & 0x300)]),
				i64(quant.IQ2S_GRID[u32(block.qs[base+1]) | ((high << 6) & 0x300)]),
				i64(quant.IQ2S_GRID[u32(block.qs[base+2]) | ((high << 4) & 0x300)]),
				i64(quant.IQ2S_GRID[u32(block.qs[base+3]) | ((high << 2) & 0x300)]),
			)
			flags := intrinsics.unaligned_load(cast(^i32)&block.qs[quant.QK_K/8+base])
			signed_grid = iq_apply_signs(grid, flags, sign_bits, sign_bytes)
			scale := block.scales[group]
			lo := x86._mm_set1_epi16(i16(1 + 2*(scale & 15)))
			hi := x86._mm_set1_epi16(i16(1 + 2*(scale >> 4)))
			scales = x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(lo), hi, 1)
		} else when W == quant.Block_IQ3_XXS {
			grid := iq3xxs_grid_scalar(block.qs[group*8:])
			aux32 := intrinsics.unaligned_load(cast(^u32)&block.qs[quant.QK_K/4+group*4])
			signed_grid = x86._mm256_sign_epi8(grid, iq_code_signs(aux32))
			scales = x86._mm256_set1_epi16(i16(1 + 2*(aux32 >> 28)))
		} else when W == quant.Block_IQ3_S {
			grid := iq3s_grid_scalar(block.qs[group*8:], block.qh[group])
			flags := intrinsics.unaligned_load(cast(^i32)&block.signs[group*4])
			signed_grid = iq_apply_signs(grid, flags, sign_bits, sign_bytes)
			scale := (block.scales[group/2] >> u8(4*(group%2))) & 15
			scales = x86._mm256_set1_epi16(i16(2*scale + 1))
		} else {
			#panic("unsupported IQ block")
		}
		return
	}

	// Unpacks one IQ group and folds the activation's sign into the grid so
	// callers can hoist abs(yq) and yq < 0 across paired output rows. Preserves
	// exact results for all i8 activations including -128 (abs_y is unsigned 128
	// and grid entries never exceed 62).
	@(private = "file", enable_target_feature = VEC_FEATURES)
	iq_unpack_group_for_act :: #force_inline proc "c" (
		block: ^$W,
		group: int,
		yq, y_neg: x86.__m256i,
		sign_bits, sign_bytes: x86.__m256i,
	) -> (signed_grid, scales: x86.__m256i) #no_bounds_check {
		when W == quant.Block_IQ2_XXS {
			base := group*4
			indices := intrinsics.unaligned_load(cast(^u32)&block.qs[base])
			sign_scales := intrinsics.unaligned_load(cast(^u32)&block.qs[base+2])
			grids: [4]u64
			#unroll for part in 0..<4 {
				grids[part] = quant.IQ2XXS_GRID[(indices >> u32(8*part)) & 255]
			}
			grid := x86._mm256_setr_epi64x(
				i64(grids[0]),
				i64(grids[1]),
				i64(grids[2]),
				i64(grids[3]),
			)
			signed_grid = x86._mm256_sign_epi8(grid, x86._mm256_sign_epi8(iq_code_signs(sign_scales), yq))
			scales = x86._mm256_set1_epi16(i16(1 + 2*(sign_scales >> 28)))
		} else when W == quant.Block_IQ2_XS {
			grids: [4]u64
			signs: [4]i64
			#unroll for part in 0..<4 {
				value := block.qs[group*4+part]
				grids[part] = quant.IQ2XS_GRID[value & 511]
				signs[part] = iq_sign_lanes[value >> 9]
			}
			grid := x86._mm256_setr_epi64x(
				i64(grids[0]),
				i64(grids[1]),
				i64(grids[2]),
				i64(grids[3]),
			)
			sign_vec := x86._mm256_setr_epi64x(signs[0], signs[1], signs[2], signs[3])
			signed_grid = x86._mm256_sign_epi8(grid, x86._mm256_sign_epi8(sign_vec, yq))
			scale := block.scales[group]
			lo := x86._mm_set1_epi16(i16(1 + 2*(scale & 15)))
			hi := x86._mm_set1_epi16(i16(1 + 2*(scale >> 4)))
			scales = x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(lo), hi, 1)
		} else when W == quant.Block_IQ2_S {
			high := u32(block.qh[group])
			base := group*4
			grid := x86._mm256_setr_epi64x(
				i64(quant.IQ2S_GRID[u32(block.qs[base]) | ((high << 8) & 0x300)]),
				i64(quant.IQ2S_GRID[u32(block.qs[base+1]) | ((high << 6) & 0x300)]),
				i64(quant.IQ2S_GRID[u32(block.qs[base+2]) | ((high << 4) & 0x300)]),
				i64(quant.IQ2S_GRID[u32(block.qs[base+3]) | ((high << 2) & 0x300)]),
			)
			flags := intrinsics.unaligned_load(cast(^i32)&block.qs[quant.QK_K/8+base])
			signs := x86._mm256_shuffle_epi8(x86._mm256_set1_epi32(flags), sign_bytes)
			neg := x86._mm256_xor_si256(x86._mm256_cmpeq_epi8(x86._mm256_and_si256(signs, sign_bits), sign_bits), y_neg)
			signed_grid = x86._mm256_sub_epi8(x86._mm256_xor_si256(grid, neg), neg)
			scale := block.scales[group]
			lo := x86._mm_set1_epi16(i16(1 + 2*(scale & 15)))
			hi := x86._mm_set1_epi16(i16(1 + 2*(scale >> 4)))
			scales = x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(lo), hi, 1)
		} else when W == quant.Block_IQ3_XXS {
			grid := iq3xxs_grid_scalar(block.qs[group*8:])
			aux32 := intrinsics.unaligned_load(cast(^u32)&block.qs[quant.QK_K/4+group*4])
			// Fold yq's sign into the sign vector so it executes in parallel with grid loads.
			signed_for_act := x86._mm256_sign_epi8(iq_code_signs(aux32), yq)
			signed_grid = x86._mm256_sign_epi8(grid, signed_for_act)
			scales = x86._mm256_set1_epi16(i16(1 + 2*(aux32 >> 28)))
		} else when W == quant.Block_IQ3_S {
			grid := iq3s_grid_scalar(block.qs[group*8:], block.qh[group])
			flags := intrinsics.unaligned_load(cast(^i32)&block.signs[group*4])
			signs := x86._mm256_shuffle_epi8(x86._mm256_set1_epi32(flags), sign_bytes)
			neg := x86._mm256_xor_si256(x86._mm256_cmpeq_epi8(x86._mm256_and_si256(signs, sign_bits), sign_bits), y_neg)
			signed_grid = x86._mm256_sub_epi8(x86._mm256_xor_si256(grid, neg), neg)
			scale := (block.scales[group/2] >> u8(4*(group%2))) & 15
			scales = x86._mm256_set1_epi16(i16(2*scale + 1))
		} else {
			#panic("unsupported IQ block")
		}
		return
	}

	@(private = "file")
	iq_row_scale :: #force_inline proc "contextless" ($W: typeid) -> f32 {
		when W == quant.Block_IQ2_XXS || W == quant.Block_IQ2_XS || W == quant.Block_IQ2_S {
			return 0.125
		} else when W == quant.Block_IQ3_XXS {
			return 0.25
		} else when W == quant.Block_IQ3_S {
			return 1
		} else {
			#panic("unsupported IQ block")
		}
	}

	@(private, enable_target_feature = VEC_FEATURES)
	dot_iq_q8_k_avx2 :: proc(weights: []$W, acts: []quant.Block_Q8_K) -> f32 {
		assert(len(weights) == len(acts))
		sum: f32
		dot_iq_multi_avx2([1][^]W{raw_data(weights)}, len(weights), [1][^]quant.Block_Q8_K{raw_data(acts)}, &sum)
		return sum
	}

	@(private, enable_target_feature = VEC_FEATURES)
	dot_iq_multi_avx2 :: proc(
		weights: [$Rows][^]$W,
		nb: int,
		acts: [$TL][^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		sign_bits := x86._mm256_set1_epi64x(transmute(i64)u64(0x8040201008040201)) when (W == quant.Block_IQ2_S || W == quant.Block_IQ3_S) else x86.__m256i{}
		sign_bytes := x86._mm256_setr_epi64x(0, 0x0101010101010101, 0x0202020202020202, 0x0303030303030303) when (W == quant.Block_IQ2_S || W == quant.Block_IQ3_S) else x86.__m256i{}
		when TL == 1 && Rows >= 2 && Rows%2 == 0 {
			// Single-token decode: pair 2 output rows per pass to share each
			// activation load and abs(y) without spilling YMM registers on AVX2.
			zero := x86._mm256_setzero_si256()
			for r0 := 0; r0 < Rows; r0 += 2 {
				sums: [2]x86.__m256
				for bi in 0..<nb {
					if bi+4 < nb {
						#unroll for k in 0..<2 {
							prefetch_block(rawptr(&weights[r0+k][bi+4]))
						}
					}
					yb := &acts[0][bi]
					acc: [2]x86.__m256i
					for group in 0..<quant.QK_K/32 {
						yq := load_u8x32(&yb.qs[group*32])
						abs_y := x86._mm256_sign_epi8(yq, yq)
						y_neg := x86._mm256_cmpgt_epi8(zero, yq) when (W == quant.Block_IQ2_S || W == quant.Block_IQ3_S) else zero
						#unroll for k in 0..<2 {
							block := &weights[r0+k][bi]
							signed_grid, scales := iq_unpack_group_for_act(block, group, yq, y_neg, sign_bits, sign_bytes)
							pairs := x86._mm256_maddubs_epi16(abs_y, signed_grid)
							acc[k] = x86._mm256_add_epi32(acc[k], x86._mm256_madd_epi16(pairs, scales))
						}
					}
					yd := yb.d
					#unroll for k in 0..<2 {
						scale := x86._mm256_set1_ps(quant.f16_to_f32(weights[r0+k][bi].d)*yd)
						sums[k] = x86._mm256_fmadd_ps(x86._mm256_cvtepi32_ps(acc[k]), scale, sums[k])
					}
				}
				#unroll for k in 0..<2 {
					out[r0+k] = iq_row_scale(W)*hsum_f32x8(sums[k])
				}
			}
			return
		}
		// Up to 8 activation rows share one grid/sign unpack. TL=8 is the Qwen4
		// prefill tile; narrower tiles (including TL=3 for MTP verify) keep
		// their exact token width with zero padding.
		Lanes :: min(TL, 8)
		for row in 0..<Rows {
			for start := 0; start < TL; start += Lanes {
				sums: [Lanes]x86.__m256
				for bi in 0..<nb {
					if bi+4 < nb {
						prefetch_block(rawptr(&weights[row][bi+4]))
					}
					block := &weights[row][bi]
					d := quant.f16_to_f32(block.d)
					acc: [Lanes]x86.__m256i
					for group in 0..<quant.QK_K/32 {
						signed_grid, scales := iq_unpack_group(block, group, sign_bits, sign_bytes)
						#unroll for lane in 0..<Lanes {
							pairs := mul_add_i8(load_u8x32(&acts[start+lane][bi].qs[group*32]), signed_grid)
							acc[lane] = x86._mm256_add_epi32(acc[lane], x86._mm256_madd_epi16(pairs, scales))
						}
					}
					#unroll for lane in 0..<Lanes {
						scale := x86._mm256_set1_ps(d*acts[start+lane][bi].d)
						sums[lane] = x86._mm256_fmadd_ps(x86._mm256_cvtepi32_ps(acc[lane]), scale, sums[lane])
					}
				}
				#unroll for lane in 0..<Lanes {
					out[row*TL+start+lane] = iq_row_scale(W)*hsum_f32x8(sums[lane])
				}
			}
		}
	}

	@(private, enable_target_feature = VEC_FEATURES)
	dot_iq2_xs_q8_k_avx2 :: proc(weights: []$W, acts: []quant.Block_Q8_K) -> f32 {
		return dot_iq_q8_k_avx2(weights, acts)
	}

	@(private, enable_target_feature = VEC_FEATURES)
	dot_iq2_s_q8_k_avx2 :: proc(weights: []quant.Block_IQ2_S, acts: []quant.Block_Q8_K) -> f32 {
		return dot_iq_q8_k_avx2(weights, acts)
	}

	@(private, enable_target_feature = VEC_FEATURES)
	dot_iq3_xxs_q8_k_avx2 :: proc(weights: []quant.Block_IQ3_XXS, acts: []quant.Block_Q8_K) -> f32 {
		return dot_iq_q8_k_avx2(weights, acts)
	}

	@(private, enable_target_feature = VEC_FEATURES)
	dot_iq3_s_q8_k_avx2 :: proc(weights: []quant.Block_IQ3_S, acts: []quant.Block_Q8_K) -> f32 {
		return dot_iq_q8_k_avx2(weights, acts)
	}

	@(private, enable_target_feature = VEC_FEATURES)
	dot_iq3_s_multi_avx2 :: proc(
		weights: [4][^]quant.Block_IQ3_S,
		nb: int,
		acts: [$TL][^]quant.Block_Q8_K,
		out: [^]f32,
	) {
		dot_iq_multi_avx2(weights, nb, acts, out)
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	iq1_m_block_scales :: #force_inline proc "c" (block: ^quant.Block_IQ1_M) -> (d: f32, sc: [4]u16) {
		sc = intrinsics.unaligned_load(cast(^[4]u16)&block.scales[0])
		d_u16 := (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000)
		d = quant.f16_to_f32(d_u16)
		return
	}

	// Fuses 8*grid + delta into signed i8 bytes in [-9, 9] so callers can fold
	// y's sign into the weight vector and hoist abs(y) across paired rows.
	// Exact for all i8 activations including -128 (9*128 = 1152, pair <= 2304).
	@(private = "file", enable_target_feature = VEC_FEATURES)
	iq1_m_group_fused :: #force_inline proc "c" (
		b: ^quant.Block_IQ1_M,
		g: int,
		yq, abs_y, mask_f8, sm, sb, ones8: x86.__m256i,
	) -> x86.__m256i #no_bounds_check {
		qh01 := u32(intrinsics.unaligned_load(cast(^u16)&b.qh[2*g]))
		qs4 := intrinsics.unaligned_load(cast(^u32)&b.qs[4*g])
		qh0 := qh01 & 0xff
		qh1 := qh01 >> 8
		g_tbl := &quant.IQ1S_GRID
		grid := x86._mm256_setr_epi64x(
			i64(g_tbl[(qs4 & 0xff) | ((qh0 << 8) & 0x700)]),
			i64(g_tbl[((qs4 >> 8) & 0xff) | ((qh0 << 4) & 0x700)]),
			i64(g_tbl[((qs4 >> 16) & 0xff) | ((qh1 << 8) & 0x700)]),
			i64(g_tbl[(qs4 >> 24) | ((qh1 << 4) & 0x700)]),
		)
		is_neg := x86._mm256_cmpeq_epi8(
			x86._mm256_and_si256(x86._mm256_shuffle_epi8(x86._mm256_set1_epi16(i16(qh01)), sb), sm),
			sm,
		)
		dv := x86._mm256_or_si256(is_neg, ones8)
		w8 := x86._mm256_add_epi8(x86._mm256_and_si256(x86._mm256_slli_epi16(grid, 3), mask_f8), dv)
		sc_w := u32(intrinsics.unaligned_load(cast(^u16)&b.scales[2*(g/2)]))
		if g & 1 != 0 {
			sc_w >>= 6
		}
		lo := x86._mm_set1_epi16(i16(2*(sc_w & 7) + 1))
		hi := x86._mm_set1_epi16(i16(2*((sc_w >> 3) & 7) + 1))
		scales := x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(lo), hi, 1)
		return x86._mm256_madd_epi16(x86._mm256_maddubs_epi16(abs_y, x86._mm256_sign_epi8(w8, yq)), scales)
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	iq1_m_unpack_fused :: #force_inline proc "c" (
		b: ^quant.Block_IQ1_M,
		g: int,
		mask_f8, sm, sb, ones8: x86.__m256i,
	) -> (w8, scales: x86.__m256i) #no_bounds_check {
		qh01 := u32(intrinsics.unaligned_load(cast(^u16)&b.qh[2*g]))
		qs4 := intrinsics.unaligned_load(cast(^u32)&b.qs[4*g])
		qh0 := qh01 & 0xff
		qh1 := qh01 >> 8
		g_tbl := &quant.IQ1S_GRID
		grid := x86._mm256_setr_epi64x(
			i64(g_tbl[(qs4 & 0xff) | ((qh0 << 8) & 0x700)]),
			i64(g_tbl[((qs4 >> 8) & 0xff) | ((qh0 << 4) & 0x700)]),
			i64(g_tbl[((qs4 >> 16) & 0xff) | ((qh1 << 8) & 0x700)]),
			i64(g_tbl[(qs4 >> 24) | ((qh1 << 4) & 0x700)]),
		)
		is_neg := x86._mm256_cmpeq_epi8(
			x86._mm256_and_si256(x86._mm256_shuffle_epi8(x86._mm256_set1_epi16(i16(qh01)), sb), sm),
			sm,
		)
		dv := x86._mm256_or_si256(is_neg, ones8)
		w8 = x86._mm256_add_epi8(x86._mm256_and_si256(x86._mm256_slli_epi16(grid, 3), mask_f8), dv)
		sc_w := u32(intrinsics.unaligned_load(cast(^u16)&b.scales[2*(g/2)]))
		if g & 1 != 0 {
			sc_w >>= 6
		}
		lo := x86._mm_set1_epi16(i16(2*(sc_w & 7) + 1))
		hi := x86._mm_set1_epi16(i16(2*((sc_w >> 3) & 7) + 1))
		scales = x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(lo), hi, 1)
		return
	}

	@(private, enable_target_feature = VEC_FEATURES)
	dot_iq1_m_q8_k_avx2 :: proc(weights: []quant.Block_IQ1_M, acts: []quant.Block_Q8_K) -> f32 #no_bounds_check {
		assert(len(weights) == len(acts))
		mask_f8 := x86._mm256_set1_epi8(transmute(i8)u8(0xf8))
		ones8 := x86._mm256_set1_epi8(1)
		sm := x86._mm256_setr_epi64x(0x0808080808080808, transmute(i64)u64(0x8080808080808080), 0x0808080808080808, transmute(i64)u64(0x8080808080808080))
		sb := x86._mm256_setr_epi64x(0, 0, 0x0101010101010101, 0x0101010101010101)
		sum: f32
		for &block, index in weights {
			act := &acts[index]
			acc := x86._mm256_setzero_si256()
			for group in 0..<quant.QK_K/32 {
				yq := load_u8x32(&act.qs[group*32])
				abs_y := x86._mm256_sign_epi8(yq, yq)
				acc = x86._mm256_add_epi32(acc, iq1_m_group_fused(&block, group, yq, abs_y, mask_f8, sm, sb, ones8))
			}
			d, _ := iq1_m_block_scales(&block)
			halves := x86._mm_add_epi32(x86._mm256_castsi256_si128(acc), x86._mm256_extracti128_si256(acc, 1))
			sum += (d*act.d)*(quant.IQ1M_DELTA*f32(hsum_i32x4(halves)))
		}
		return sum
	}

	@(private, enable_target_feature = VEC_FEATURES)
	dot_iq1_m_decode_4row :: proc(
		weights: [4][^]quant.Block_IQ1_M,
		nb: int,
		act_base: [^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		mask_f8 := x86._mm256_set1_epi8(transmute(i8)u8(0xf8))
		ones8 := x86._mm256_set1_epi8(1)
		sm := x86._mm256_setr_epi64x(0x0808080808080808, transmute(i64)u64(0x8080808080808080), 0x0808080808080808, transmute(i64)u64(0x8080808080808080))
		sb := x86._mm256_setr_epi64x(0, 0, 0x0101010101010101, 0x0101010101010101)
		for r0 := 0; r0 < 4; r0 += 2 {
			sum0, sum1: f32
			w0 := weights[r0]
			w1 := weights[r0+1]
			for bi in 0..<nb {
				act := &act_base[bi]
				a0 := x86._mm256_setzero_si256()
				a1 := x86._mm256_setzero_si256()
				for group in 0..<quant.QK_K/32 {
					yq := load_u8x32(&act.qs[group*32])
					abs_y := x86._mm256_sign_epi8(yq, yq)
					a0 = x86._mm256_add_epi32(a0, iq1_m_group_fused(&w0[bi], group, yq, abs_y, mask_f8, sm, sb, ones8))
					a1 = x86._mm256_add_epi32(a1, iq1_m_group_fused(&w1[bi], group, yq, abs_y, mask_f8, sm, sb, ones8))
				}
				yd := act.d
				d0, _ := iq1_m_block_scales(&w0[bi])
				d1, _ := iq1_m_block_scales(&w1[bi])
				h0 := x86._mm_add_epi32(x86._mm256_castsi256_si128(a0), x86._mm256_extracti128_si256(a0, 1))
				h1 := x86._mm_add_epi32(x86._mm256_castsi256_si128(a1), x86._mm256_extracti128_si256(a1, 1))
				sum0 += (d0*yd)*(quant.IQ1M_DELTA*f32(hsum_i32x4(h0)))
				sum1 += (d1*yd)*(quant.IQ1M_DELTA*f32(hsum_i32x4(h1)))
			}
			out[r0] = sum0
			out[r0+1] = sum1
		}
	}

	@(private, enable_target_feature = VEC_FEATURES)
	dot_iq1_m_multi_avx2 :: proc(
		weights: [4][^]quant.Block_IQ1_M,
		nb: int,
		acts: [$TL][^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		when TL == 1 {
			dot_iq1_m_decode_4row(weights, nb, acts[0], out)
			return
		}
		mask_f8 := x86._mm256_set1_epi8(transmute(i8)u8(0xf8))
		ones8 := x86._mm256_set1_epi8(1)
		sm := x86._mm256_setr_epi64x(0x0808080808080808, transmute(i64)u64(0x8080808080808080), 0x0808080808080808, transmute(i64)u64(0x8080808080808080))
		sb := x86._mm256_setr_epi64x(0, 0, 0x0101010101010101, 0x0101010101010101)
		Lanes :: min(TL, 8)
		for row in 0..<4 {
			for start := 0; start < TL; start += Lanes {
				sums: [Lanes]f32
				for bi in 0..<nb {
					if bi+4 < nb {
						prefetch_block(rawptr(&weights[row][bi+4]))
					}
					block := &weights[row][bi]
					d, _ := iq1_m_block_scales(block)
					acc: [Lanes]x86.__m256i
					for group in 0..<quant.QK_K/32 {
						w8, scales := iq1_m_unpack_fused(block, group, mask_f8, sm, sb, ones8)
						#unroll for lane in 0..<Lanes {
							yq := load_u8x32(&acts[start+lane][bi].qs[group*32])
							abs_y := x86._mm256_sign_epi8(yq, yq)
							pairs := x86._mm256_maddubs_epi16(abs_y, x86._mm256_sign_epi8(w8, yq))
							acc[lane] = x86._mm256_add_epi32(acc[lane], x86._mm256_madd_epi16(pairs, scales))
						}
					}
					#unroll for lane in 0..<Lanes {
						halves := x86._mm_add_epi32(x86._mm256_castsi256_si128(acc[lane]), x86._mm256_extracti128_si256(acc[lane], 1))
						sums[lane] += (d*acts[start+lane][bi].d)*(quant.IQ1M_DELTA*f32(hsum_i32x4(halves)))
					}
				}
				#unroll for lane in 0..<Lanes {
					out[row*TL+start+lane] = sums[lane]
				}
			}
		}
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	iq1_s_group_fused :: #force_inline proc "c" (
		b: ^quant.Block_IQ1_S,
		g: int,
		yq, abs_y, mask_f8: x86.__m256i,
	) -> x86.__m256i #no_bounds_check {
		qh := u32(b.qh[g])
		qs4 := intrinsics.unaligned_load(cast(^u32)&b.qs[4*g])
		g_tbl := &quant.IQ1S_GRID
		grid := x86._mm256_setr_epi64x(
			i64(g_tbl[(qs4 & 0xff) | ((qh << 8) & 0x700)]),
			i64(g_tbl[((qs4 >> 8) & 0xff) | ((qh << 5) & 0x700)]),
			i64(g_tbl[((qs4 >> 16) & 0xff) | ((qh << 2) & 0x700)]),
			i64(g_tbl[(qs4 >> 24) | ((qh >> 1) & 0x700)]),
		)
		dv := x86._mm256_set1_epi8(-1 if (qh & 0x8000) != 0 else 1)
		w8 := x86._mm256_add_epi8(x86._mm256_and_si256(x86._mm256_slli_epi16(grid, 3), mask_f8), dv)
		sc := x86._mm256_set1_epi16(i16(2*((qh >> 12) & 7) + 1))
		return x86._mm256_madd_epi16(x86._mm256_maddubs_epi16(abs_y, x86._mm256_sign_epi8(w8, yq)), sc)
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	iq1_s_unpack_fused :: #force_inline proc "c" (
		b: ^quant.Block_IQ1_S,
		g: int,
		mask_f8: x86.__m256i,
	) -> (w8, scales: x86.__m256i) #no_bounds_check {
		qh := u32(b.qh[g])
		qs4 := intrinsics.unaligned_load(cast(^u32)&b.qs[4*g])
		g_tbl := &quant.IQ1S_GRID
		grid := x86._mm256_setr_epi64x(
			i64(g_tbl[(qs4 & 0xff) | ((qh << 8) & 0x700)]),
			i64(g_tbl[((qs4 >> 8) & 0xff) | ((qh << 5) & 0x700)]),
			i64(g_tbl[((qs4 >> 16) & 0xff) | ((qh << 2) & 0x700)]),
			i64(g_tbl[(qs4 >> 24) | ((qh >> 1) & 0x700)]),
		)
		dv := x86._mm256_set1_epi8(-1 if (qh & 0x8000) != 0 else 1)
		w8 = x86._mm256_add_epi8(x86._mm256_and_si256(x86._mm256_slli_epi16(grid, 3), mask_f8), dv)
		scales = x86._mm256_set1_epi16(i16(2*((qh >> 12) & 7) + 1))
		return
	}

	@(private, enable_target_feature = VEC_FEATURES)
	dot_iq1_s_q8_k_avx2 :: proc(weights: []quant.Block_IQ1_S, acts: []quant.Block_Q8_K) -> f32 #no_bounds_check {
		assert(len(weights) == len(acts))
		mask_f8 := x86._mm256_set1_epi8(transmute(i8)u8(0xf8))
		sum: f32
		for &block, index in weights {
			act := &acts[index]
			d := quant.f16_to_f32(block.d)
			acc := x86._mm256_setzero_si256()
			for group in 0..<quant.QK_K/32 {
				yq := load_u8x32(&act.qs[group*32])
				abs_y := x86._mm256_sign_epi8(yq, yq)
				acc = x86._mm256_add_epi32(acc, iq1_s_group_fused(&block, group, yq, abs_y, mask_f8))
			}
			halves := x86._mm_add_epi32(x86._mm256_castsi256_si128(acc), x86._mm256_extracti128_si256(acc, 1))
			sum += (d*act.d)*(quant.IQ1S_DELTA*f32(hsum_i32x4(halves)))
		}
		return sum
	}

	@(private, enable_target_feature = VEC_FEATURES)
	dot_iq1_s_decode_4row :: proc(
		weights: [4][^]quant.Block_IQ1_S,
		nb: int,
		act_base: [^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		// Pair 2 rows (instead of 4) to avoid spilling YMM accumulators on AVX2.
		mask_f8 := x86._mm256_set1_epi8(transmute(i8)u8(0xf8))
		for r0 := 0; r0 < 4; r0 += 2 {
			sum0, sum1: f32
			w0 := weights[r0]
			w1 := weights[r0+1]
			for bi in 0..<nb {
				act := &act_base[bi]
				a0 := x86._mm256_setzero_si256()
				a1 := x86._mm256_setzero_si256()
				for group in 0..<quant.QK_K/32 {
					yq := load_u8x32(&act.qs[group*32])
					abs_y := x86._mm256_sign_epi8(yq, yq)
					a0 = x86._mm256_add_epi32(a0, iq1_s_group_fused(&w0[bi], group, yq, abs_y, mask_f8))
					a1 = x86._mm256_add_epi32(a1, iq1_s_group_fused(&w1[bi], group, yq, abs_y, mask_f8))
				}
				yd := act.d
				h0 := x86._mm_add_epi32(x86._mm256_castsi256_si128(a0), x86._mm256_extracti128_si256(a0, 1))
				h1 := x86._mm_add_epi32(x86._mm256_castsi256_si128(a1), x86._mm256_extracti128_si256(a1, 1))
				sum0 += (quant.f16_to_f32(w0[bi].d)*yd)*(quant.IQ1S_DELTA*f32(hsum_i32x4(h0)))
				sum1 += (quant.f16_to_f32(w1[bi].d)*yd)*(quant.IQ1S_DELTA*f32(hsum_i32x4(h1)))
			}
			out[r0] = sum0
			out[r0+1] = sum1
		}
	}

	@(private, enable_target_feature = VEC_FEATURES)
	dot_iq1_s_multi_avx2 :: proc(
		weights: [4][^]quant.Block_IQ1_S,
		nb: int,
		acts: [$TL][^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		when TL == 1 {
			dot_iq1_s_decode_4row(weights, nb, acts[0], out)
			return
		}
		mask_f8 := x86._mm256_set1_epi8(transmute(i8)u8(0xf8))
		Lanes :: min(TL, 8)
		for row in 0..<4 {
			for start := 0; start < TL; start += Lanes {
				sums: [Lanes]f32
				for bi in 0..<nb {
					if bi+4 < nb {
						prefetch_block(rawptr(&weights[row][bi+4]))
					}
					block := &weights[row][bi]
					d := quant.f16_to_f32(block.d)
					acc: [Lanes]x86.__m256i
					for group in 0..<quant.QK_K/32 {
						w8, scales := iq1_s_unpack_fused(block, group, mask_f8)
						#unroll for lane in 0..<Lanes {
							yq := load_u8x32(&acts[start+lane][bi].qs[group*32])
							abs_y := x86._mm256_sign_epi8(yq, yq)
							pairs := x86._mm256_maddubs_epi16(abs_y, x86._mm256_sign_epi8(w8, yq))
							acc[lane] = x86._mm256_add_epi32(acc[lane], x86._mm256_madd_epi16(pairs, scales))
						}
					}
					#unroll for lane in 0..<Lanes {
						halves := x86._mm_add_epi32(x86._mm256_castsi256_si128(acc[lane]), x86._mm256_extracti128_si256(acc[lane], 1))
						sums[lane] += (d*acts[start+lane][bi].d)*(quant.IQ1S_DELTA*f32(hsum_i32x4(halves)))
					}
				}
				#unroll for lane in 0..<Lanes {
					out[row*TL+start+lane] = sums[lane]
				}
			}
		}
	}

	// Decodes two 32-element IQ4_XS groups in one 256-bit vpshufb pass.
	// `ayl`/`ayh` hold |y| for [g0_lo, g1_lo] and [g0_hi, g1_hi] matching the
	// nibble layout of `qs[32*pair:]`; the block-level permute folds `sum_l`
	// and `sum_h` back to the exact per-lane sums of `q8k_decode_rows`.
	@(private = "file", enable_target_feature = VEC_FEATURES)
	iq4_xs_pair_256 :: #force_inline proc "c" (
		qs: x86.__m256i,
		values, m4, sc: x86.__m256i,
		yl, yh, ayl, ayh: x86.__m256i,
	) -> (lo_acc, hi_acc: x86.__m256i) {
		bl := x86._mm256_shuffle_epi8(values, x86._mm256_and_si256(qs, m4))
		bh := x86._mm256_shuffle_epi8(values, x86._mm256_and_si256(x86._mm256_srli_epi16(qs, 4), m4))
		pl := x86._mm256_maddubs_epi16(ayl, x86._mm256_sign_epi8(bl, yl))
		ph := x86._mm256_maddubs_epi16(ayh, x86._mm256_sign_epi8(bh, yh))
		return x86._mm256_madd_epi16(sc, pl), x86._mm256_madd_epi16(sc, ph)
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	iq4_xs_decode_4row :: proc "c" (
		w: [4][^]quant.Block_IQ4_XS,
		nb: int,
		y: [^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		values := x86._mm256_broadcastsi128_si256(load_u8x16(&quant.KVALUES_IQ4NL[0]))
		m4 := x86._mm256_set1_epi8(0x0f)
		for r0 := 0; r0 < 4; r0 += 2 {
			acc: [2]x86.__m256
			for bi in 0..<nb {
				if bi+4 < nb {
					#unroll for k in 0..<2 {
						prefetch_block(rawptr(&w[r0+k][bi+4]))
					}
				}
				yb := &y[bi]
				sum_l: [2]x86.__m256i
				sum_h: [2]x86.__m256i
				sh: [2]u16
				#unroll for k in 0..<2 {
					sh[k] = w[r0+k][bi].scales_h
				}
				#unroll for pair in 0..<4 {
					y0 := load_u8x32(&yb.qs[64*pair])
					y1 := load_u8x32(&yb.qs[64*pair+32])
					yl := x86._mm256_permute2x128_si256(y0, y1, 0x20)
					yh := x86._mm256_permute2x128_si256(y0, y1, 0x31)
					ayl := x86._mm256_sign_epi8(yl, yl)
					ayh := x86._mm256_sign_epi8(yh, yh)
					#unroll for k in 0..<2 {
						wb := &w[r0+k][bi]
						sl := wb.scales_l[pair]
						sr := sh[k]
						s0 := x86._mm_set1_epi16(i16((sl & 0x0f) | u8((sr << 4) & 0x30)) - 32)
						s1 := x86._mm_set1_epi16(i16((sl >> 4) | u8((sr << 2) & 0x30)) - 32)
						sh[k] = sr >> 4
						sc := x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(s0), s1, 1)
						lo, hi := iq4_xs_pair_256(load_u8x32(&wb.qs[32*pair]), values, m4, sc, yl, yh, ayl, ayh)
						sum_l[k] = x86._mm256_add_epi32(sum_l[k], lo)
						sum_h[k] = x86._mm256_add_epi32(sum_h[k], hi)
					}
				}
				yd := yb.d
				#unroll for k in 0..<2 {
					g0 := x86._mm256_permute2x128_si256(sum_l[k], sum_h[k], 0x20)
					g1 := x86._mm256_permute2x128_si256(sum_l[k], sum_h[k], 0x31)
					acc[k] = x86._mm256_fmadd_ps(
						x86._mm256_set1_ps(quant.f16_to_f32(w[r0+k][bi].d)*yd),
						x86._mm256_cvtepi32_ps(x86._mm256_add_epi32(g0, g1)),
						acc[k],
					)
				}
			}
			#unroll for k in 0..<2 {
				out[r0+k] = hsum_f32x8(acc[k])
			}
		}
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	iq4_xs_row_n :: proc "c" (
		w: [^]quant.Block_IQ4_XS,
		nb: int,
		ys: [$NR][^]quant.Block_Q8_K,
		out: [^]f32,
	) #no_bounds_check {
		values128 := load_u8x16(&quant.KVALUES_IQ4NL[0])
		acc: [NR]x86.__m256
		for bi in 0..<nb {
			wb := &w[bi]
			d := quant.f16_to_f32(wb.d)
			sh := wb.scales_h
			sumi: [NR]x86.__m256i
			for group in 0..<8 {
				bits := iq4_nibbles(values128, load_u8x16(&wb.qs[16*group]))
				low := (wb.scales_l[group/2] >> u8(4*(group%2))) & 15
				high := u8((sh >> u16(2*group)) & 3)
				scale := x86._mm256_set1_epi16(i16(low | (high << 4)) - 32)
				#unroll for t in 0..<NR {
					yq := load_u8x32(&ys[t][bi].qs[32*group])
					ay := x86._mm256_sign_epi8(yq, yq)
					p := x86._mm256_maddubs_epi16(ay, x86._mm256_sign_epi8(bits, yq))
					sumi[t] = x86._mm256_add_epi32(sumi[t], x86._mm256_madd_epi16(scale, p))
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
			iq4_xs_decode_4row(w, nb, ys[0], out)
		} else when TL == 2 || TL == 3 || TL == 4 || TL == 8 {
			for r in 0..<4 {
				iq4_xs_row_n(w[r], nb, ys, &out[r*TL])
			}
		} else {
			group: [8][^]quant.Block_Q8_K
			for r in 0..<4 {
				for t0 := 0; t0 < TL; t0 += 8 {
					n := min(8, TL-t0)
					for i in 0..<8 {
						group[i] = ys[t0 + min(i, n-1)]
					}
					res: [8]f32
					iq4_xs_row_n(w[r], nb, group, &res[0])
					for i in 0..<n {
						out[r*TL+t0+i] = res[i]
					}
				}
			}
		}
	}

	// Single-token decode for IQ4_NL: pairs two output rows and two blocks per
	// pass using 256-bit vpshufb, hoisting abs(y) across both rows.
	@(private = "file", enable_target_feature = VEC_FEATURES)
	iq4_nl_decode_4row :: proc "c" (
		w: [4][^]quant.Block_IQ4_NL,
		nb: int,
		y: [^]quant.Block_Q8_0,
		out: [^]f32,
	) #no_bounds_check {
		values128 := load_u8x16(&quant.KVALUES_IQ4NL[0])
		values := x86._mm256_broadcastsi128_si256(values128)
		m4 := x86._mm256_set1_epi8(0x0f)
		ones := x86._mm256_set1_epi16(1)
		for r0 := 0; r0 < 4; r0 += 2 {
			a0 := x86._mm256_setzero_ps()
			a1 := x86._mm256_setzero_ps()
			w0 := w[r0]
			w1 := w[r0+1]
			bi := 0
			for ; bi+1 < nb; bi += 2 {
				y0 := load_u8x32(&y[bi].qs[0])
				y1 := load_u8x32(&y[bi+1].qs[0])
				yl := x86._mm256_permute2x128_si256(y0, y1, 0x20)
				yh := x86._mm256_permute2x128_si256(y0, y1, 0x31)
				ayl := x86._mm256_sign_epi8(yl, yl)
				ayh := x86._mm256_sign_epi8(yh, yh)
				yd0 := quant.f16_to_f32(y[bi].d)
				yd1 := quant.f16_to_f32(y[bi+1].d)
				{
					qs := x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(load_u8x16(&w0[bi].qs[0])), load_u8x16(&w0[bi+1].qs[0]), 1)
					bl := x86._mm256_shuffle_epi8(values, x86._mm256_and_si256(qs, m4))
					bh := x86._mm256_shuffle_epi8(values, x86._mm256_and_si256(x86._mm256_srli_epi16(qs, 4), m4))
					pl := x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(ayl, x86._mm256_sign_epi8(bl, yl)))
					ph := x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(ayh, x86._mm256_sign_epi8(bh, yh)))
					d0 := quant.f16_to_f32(w0[bi].d)*yd0
					d1 := quant.f16_to_f32(w0[bi+1].d)*yd1
					a0 = x86._mm256_fmadd_ps(x86._mm256_set_m128(x86._mm_set1_ps(d1), x86._mm_set1_ps(d0)), x86._mm256_cvtepi32_ps(x86._mm256_add_epi32(pl, ph)), a0)
				}
				{
					qs := x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(load_u8x16(&w1[bi].qs[0])), load_u8x16(&w1[bi+1].qs[0]), 1)
					bl := x86._mm256_shuffle_epi8(values, x86._mm256_and_si256(qs, m4))
					bh := x86._mm256_shuffle_epi8(values, x86._mm256_and_si256(x86._mm256_srli_epi16(qs, 4), m4))
					pl := x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(ayl, x86._mm256_sign_epi8(bl, yl)))
					ph := x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(ayh, x86._mm256_sign_epi8(bh, yh)))
					d0 := quant.f16_to_f32(w1[bi].d)*yd0
					d1 := quant.f16_to_f32(w1[bi+1].d)*yd1
					a1 = x86._mm256_fmadd_ps(x86._mm256_set_m128(x86._mm_set1_ps(d1), x86._mm_set1_ps(d0)), x86._mm256_cvtepi32_ps(x86._mm256_add_epi32(pl, ph)), a1)
				}
			}
			for ; bi < nb; bi += 1 {
				yq := load_u8x32(&y[bi].qs[0])
				abs_y := x86._mm256_sign_epi8(yq, yq)
				yd := quant.f16_to_f32(y[bi].d)
				q0 := iq4_nibbles(values128, load_u8x16(&w0[bi].qs[0]))
				s0 := x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(abs_y, x86._mm256_sign_epi8(q0, yq)))
				a0 = x86._mm256_fmadd_ps(x86._mm256_set1_ps(quant.f16_to_f32(w0[bi].d)*yd), x86._mm256_cvtepi32_ps(s0), a0)
				q1 := iq4_nibbles(values128, load_u8x16(&w1[bi].qs[0]))
				s1 := x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(abs_y, x86._mm256_sign_epi8(q1, yq)))
				a1 = x86._mm256_fmadd_ps(x86._mm256_set1_ps(quant.f16_to_f32(w1[bi].d)*yd), x86._mm256_cvtepi32_ps(s1), a1)
			}
			out[r0] = hsum_f32x8(a0)
			out[r0+1] = hsum_f32x8(a1)
		}
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	iq4_nl_2row_n :: proc "c" (
		w0, w1: [^]quant.Block_IQ4_NL,
		nb: int,
		ys: [$NR][^]quant.Block_Q8_0,
		out0, out1: [^]f32,
	) #no_bounds_check {
		values128 := load_u8x16(&quant.KVALUES_IQ4NL[0])
		values := x86._mm256_broadcastsi128_si256(values128)
		m4 := x86._mm256_set1_epi8(0x0f)
		ones := x86._mm256_set1_epi16(1)
		acc0: [NR]x86.__m256
		acc1: [NR]x86.__m256
		bi := 0
		for ; bi+1 < nb; bi += 2 {
			qs0 := x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(load_u8x16(&w0[bi].qs[0])), load_u8x16(&w0[bi+1].qs[0]), 1)
			bl0 := x86._mm256_shuffle_epi8(values, x86._mm256_and_si256(qs0, m4))
			bh0 := x86._mm256_shuffle_epi8(values, x86._mm256_and_si256(x86._mm256_srli_epi16(qs0, 4), m4))
			qs1 := x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(load_u8x16(&w1[bi].qs[0])), load_u8x16(&w1[bi+1].qs[0]), 1)
			bl1 := x86._mm256_shuffle_epi8(values, x86._mm256_and_si256(qs1, m4))
			bh1 := x86._mm256_shuffle_epi8(values, x86._mm256_and_si256(x86._mm256_srli_epi16(qs1, 4), m4))
			wd00 := quant.f16_to_f32(w0[bi].d)
			wd01 := quant.f16_to_f32(w0[bi+1].d)
			wd10 := quant.f16_to_f32(w1[bi].d)
			wd11 := quant.f16_to_f32(w1[bi+1].d)
			#unroll for t in 0..<NR {
				y := ys[t]
				y0 := load_u8x32(&y[bi].qs[0])
				y1 := load_u8x32(&y[bi+1].qs[0])
				yl := x86._mm256_permute2x128_si256(y0, y1, 0x20)
				yh := x86._mm256_permute2x128_si256(y0, y1, 0x31)
				ayl := x86._mm256_sign_epi8(yl, yl)
				ayh := x86._mm256_sign_epi8(yh, yh)
				yd0 := quant.f16_to_f32(y[bi].d)
				yd1 := quant.f16_to_f32(y[bi+1].d)
				pl0 := x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(ayl, x86._mm256_sign_epi8(bl0, yl)))
				ph0 := x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(ayh, x86._mm256_sign_epi8(bh0, yh)))
				acc0[t] = x86._mm256_fmadd_ps(
					x86._mm256_set_m128(x86._mm_set1_ps(wd01*yd1), x86._mm_set1_ps(wd00*yd0)),
					x86._mm256_cvtepi32_ps(x86._mm256_add_epi32(pl0, ph0)),
					acc0[t],
				)
				pl1 := x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(ayl, x86._mm256_sign_epi8(bl1, yl)))
				ph1 := x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(ayh, x86._mm256_sign_epi8(bh1, yh)))
				acc1[t] = x86._mm256_fmadd_ps(
					x86._mm256_set_m128(x86._mm_set1_ps(wd11*yd1), x86._mm_set1_ps(wd10*yd0)),
					x86._mm256_cvtepi32_ps(x86._mm256_add_epi32(pl1, ph1)),
					acc1[t],
				)
			}
		}
		for ; bi < nb; bi += 1 {
			q0 := iq4_nibbles(values128, load_u8x16(&w0[bi].qs[0]))
			q1 := iq4_nibbles(values128, load_u8x16(&w1[bi].qs[0]))
			wd0 := quant.f16_to_f32(w0[bi].d)
			wd1 := quant.f16_to_f32(w1[bi].d)
			#unroll for t in 0..<NR {
				y := &ys[t][bi]
				yq := load_u8x32(&y.qs[0])
				ay := x86._mm256_sign_epi8(yq, yq)
				yd := quant.f16_to_f32(y.d)
				s0 := x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(ay, x86._mm256_sign_epi8(q0, yq)))
				acc0[t] = x86._mm256_fmadd_ps(x86._mm256_set1_ps(wd0*yd), x86._mm256_cvtepi32_ps(s0), acc0[t])
				s1 := x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(ay, x86._mm256_sign_epi8(q1, yq)))
				acc1[t] = x86._mm256_fmadd_ps(x86._mm256_set1_ps(wd1*yd), x86._mm256_cvtepi32_ps(s1), acc1[t])
			}
		}
		#unroll for t in 0..<NR {
			out0[t] = hsum_f32x8(acc0[t])
			out1[t] = hsum_f32x8(acc1[t])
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
			iq4_nl_decode_4row(w, nb, ys[0], out)
		} else when TL == 2 || TL == 3 || TL == 4 {
			for r0 := 0; r0 < 4; r0 += 2 {
				iq4_nl_2row_n(w[r0], w[r0+1], nb, ys, &out[r0*TL], &out[(r0+1)*TL])
			}
		} else {
			group: [4][^]quant.Block_Q8_0
			for r0 := 0; r0 < 4; r0 += 2 {
				for t0 := 0; t0 < TL; t0 += 4 {
					n := min(4, TL-t0)
					for i in 0..<4 {
						group[i] = ys[t0 + min(i, n-1)]
					}
					res0, res1: [4]f32
					iq4_nl_2row_n(w[r0], w[r0+1], nb, group, &res0[0], &res1[0])
					for i in 0..<n {
						out[r0*TL+t0+i] = res0[i]
						out[(r0+1)*TL+t0+i] = res1[i]
					}
				}
			}
		}
	}

	// -----------------------------------------------------------------------
	// Q4_0 / Q4_1 . Q8_0
	// -----------------------------------------------------------------------

	@(private = "file", enable_target_feature = VEC_FEATURES)
	q4_0_decode_4row :: proc "c" (
		w: [4][^]quant.Block_Q4_0,
		nb: int,
		y: [^]quant.Block_Q8_0,
		out: [^]f32,
	) #no_bounds_check {
		m4 := x86._mm256_set1_epi8(0x0f)
		m4_128 := x86._mm_set1_epi8(0x0f)
		ones := x86._mm256_set1_epi16(1)
		ones8 := x86._mm256_set1_epi8(1)
		for r0 := 0; r0 < 4; r0 += 2 {
			a0 := x86._mm256_setzero_ps()
			a1 := x86._mm256_setzero_ps()
			w0 := w[r0]
			w1 := w[r0+1]
			bi := 0
			for ; bi+1 < nb; bi += 2 {
				y0 := load_u8x32(&y[bi].qs[0])
				y1 := load_u8x32(&y[bi+1].qs[0])
				yl := x86._mm256_permute2x128_si256(y0, y1, 0x20)
				yh := x86._mm256_permute2x128_si256(y0, y1, 0x31)
				// Unsigned 0..15 nibbles allow maddubs directly; 8*sum(y) is shared across rows.
				ysum := x86._mm256_slli_epi32(
					x86._mm256_madd_epi16(ones, x86._mm256_add_epi16(
						x86._mm256_maddubs_epi16(ones8, yl),
						x86._mm256_maddubs_epi16(ones8, yh),
					)),
					3,
				)
				yd0 := quant.f16_to_f32(y[bi].d)
				yd1 := quant.f16_to_f32(y[bi+1].d)
				{
					qs := x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(load_u8x16(&w0[bi].qs[0])), load_u8x16(&w0[bi+1].qs[0]), 1)
					pl := x86._mm256_maddubs_epi16(x86._mm256_and_si256(qs, m4), yl)
					ph := x86._mm256_maddubs_epi16(x86._mm256_and_si256(x86._mm256_srli_epi16(qs, 4), m4), yh)
					s := x86._mm256_sub_epi32(x86._mm256_madd_epi16(ones, x86._mm256_add_epi16(pl, ph)), ysum)
					d0 := quant.f16_to_f32(w0[bi].d)*yd0
					d1 := quant.f16_to_f32(w0[bi+1].d)*yd1
					a0 = x86._mm256_fmadd_ps(x86._mm256_set_m128(x86._mm_set1_ps(d1), x86._mm_set1_ps(d0)), x86._mm256_cvtepi32_ps(s), a0)
				}
				{
					qs := x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(load_u8x16(&w1[bi].qs[0])), load_u8x16(&w1[bi+1].qs[0]), 1)
					pl := x86._mm256_maddubs_epi16(x86._mm256_and_si256(qs, m4), yl)
					ph := x86._mm256_maddubs_epi16(x86._mm256_and_si256(x86._mm256_srli_epi16(qs, 4), m4), yh)
					s := x86._mm256_sub_epi32(x86._mm256_madd_epi16(ones, x86._mm256_add_epi16(pl, ph)), ysum)
					d0 := quant.f16_to_f32(w1[bi].d)*yd0
					d1 := quant.f16_to_f32(w1[bi+1].d)*yd1
					a1 = x86._mm256_fmadd_ps(x86._mm256_set_m128(x86._mm_set1_ps(d1), x86._mm_set1_ps(d0)), x86._mm256_cvtepi32_ps(s), a1)
				}
			}
			for ; bi < nb; bi += 1 {
				yq := load_u8x32(&y[bi].qs[0])
				yd := quant.f16_to_f32(y[bi].d)
				ysum := x86._mm256_slli_epi32(x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(ones8, yq)), 3)
				{
					raw := load_u8x16(&w0[bi].qs[0])
					q := x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(x86._mm_and_si128(raw, m4_128)), x86._mm_and_si128(x86._mm_srli_epi16(raw, 4), m4_128), 1)
					s := x86._mm256_sub_epi32(x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(q, yq)), ysum)
					a0 = x86._mm256_fmadd_ps(x86._mm256_set1_ps(quant.f16_to_f32(w0[bi].d)*yd), x86._mm256_cvtepi32_ps(s), a0)
				}
				{
					raw := load_u8x16(&w1[bi].qs[0])
					q := x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(x86._mm_and_si128(raw, m4_128)), x86._mm_and_si128(x86._mm_srli_epi16(raw, 4), m4_128), 1)
					s := x86._mm256_sub_epi32(x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(q, yq)), ysum)
					a1 = x86._mm256_fmadd_ps(x86._mm256_set1_ps(quant.f16_to_f32(w1[bi].d)*yd), x86._mm256_cvtepi32_ps(s), a1)
				}
			}
			out[r0] = hsum_f32x8(a0)
			out[r0+1] = hsum_f32x8(a1)
		}
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	q4_0_4row_2t :: proc "c" (
		w: [4][^]quant.Block_Q4_0,
		nb: int,
		ys: [2][^]quant.Block_Q8_0,
		out: [^]f32,
		stride: int,
	) #no_bounds_check {
		m4 := x86._mm256_set1_epi8(0x0f)
		m4_128 := x86._mm_set1_epi8(0x0f)
		ones := x86._mm256_set1_epi16(1)
		ones8 := x86._mm256_set1_epi8(1)
		acc: [4][2]x86.__m256
		bi := 0
		for ; bi+1 < nb; bi += 2 {
			ql: [4]x86.__m256i
			qh: [4]x86.__m256i
			wd0: [4]f32
			wd1: [4]f32
			#unroll for r in 0..<4 {
				qs := x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(load_u8x16(&w[r][bi].qs[0])), load_u8x16(&w[r][bi+1].qs[0]), 1)
				ql[r] = x86._mm256_and_si256(qs, m4)
				qh[r] = x86._mm256_and_si256(x86._mm256_srli_epi16(qs, 4), m4)
				wd0[r] = quant.f16_to_f32(w[r][bi].d)
				wd1[r] = quant.f16_to_f32(w[r][bi+1].d)
			}
			#unroll for t in 0..<2 {
				y := ys[t]
				y0 := load_u8x32(&y[bi].qs[0])
				y1 := load_u8x32(&y[bi+1].qs[0])
				yl := x86._mm256_permute2x128_si256(y0, y1, 0x20)
				yh := x86._mm256_permute2x128_si256(y0, y1, 0x31)
				ysum := x86._mm256_slli_epi32(
					x86._mm256_madd_epi16(ones, x86._mm256_add_epi16(
						x86._mm256_maddubs_epi16(ones8, yl),
						x86._mm256_maddubs_epi16(ones8, yh),
					)),
					3,
				)
				yd0 := quant.f16_to_f32(y[bi].d)
				yd1 := quant.f16_to_f32(y[bi+1].d)
				#unroll for r in 0..<4 {
					s := x86._mm256_sub_epi32(
						x86._mm256_madd_epi16(ones, x86._mm256_add_epi16(
							x86._mm256_maddubs_epi16(ql[r], yl),
							x86._mm256_maddubs_epi16(qh[r], yh),
						)),
						ysum,
					)
					acc[r][t] = x86._mm256_fmadd_ps(x86._mm256_set_m128(x86._mm_set1_ps(wd1[r]*yd1), x86._mm_set1_ps(wd0[r]*yd0)), x86._mm256_cvtepi32_ps(s), acc[r][t])
				}
			}
		}
		for ; bi < nb; bi += 1 {
			q: [4]x86.__m256i
			wd: [4]f32
			#unroll for r in 0..<4 {
				raw := load_u8x16(&w[r][bi].qs[0])
				q[r] = x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(x86._mm_and_si128(raw, m4_128)), x86._mm_and_si128(x86._mm_srli_epi16(raw, 4), m4_128), 1)
				wd[r] = quant.f16_to_f32(w[r][bi].d)
			}
			#unroll for t in 0..<2 {
				y := &ys[t][bi]
				yq := load_u8x32(&y.qs[0])
				yd := quant.f16_to_f32(y.d)
				ysum := x86._mm256_slli_epi32(x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(ones8, yq)), 3)
				#unroll for r in 0..<4 {
					s := x86._mm256_sub_epi32(x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(q[r], yq)), ysum)
					acc[r][t] = x86._mm256_fmadd_ps(x86._mm256_set1_ps(wd[r]*yd), x86._mm256_cvtepi32_ps(s), acc[r][t])
				}
			}
		}
		#unroll for r in 0..<4 {
			#unroll for t in 0..<2 {
				out[r*stride+t] = hsum_f32x8(acc[r][t])
			}
		}
	}

	@(enable_target_feature = VEC_FEATURES)
	dot_q4_0_avx2 :: proc "c" (
		w: [4][^]quant.Block_Q4_0,
		nb: int,
		ys: [$TL][^]quant.Block_Q8_0,
		out: [^]f32,
	) #no_bounds_check {
		when TL == 1 {
			q4_0_decode_4row(w, nb, ys[0], out)
		} else when TL == 3 {
			group := [2][^]quant.Block_Q8_0{ys[0], ys[1]}
			q4_0_4row_2t(w, nb, group, &out[0], TL)
			tail: [4]f32
			q4_0_decode_4row(w, nb, ys[2], &tail[0])
			for r in 0..<4 {
				out[r*TL+2] = tail[r]
			}
		} else {
			#assert(TL % 2 == 0)
			for t0 := 0; t0 < TL; t0 += 2 {
				group := [2][^]quant.Block_Q8_0{ys[t0], ys[t0+1]}
				q4_0_4row_2t(w, nb, group, &out[t0], TL)
			}
		}
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	q4_1_decode_4row :: proc "c" (
		w: [4][^]quant.Block_Q4_1,
		nb: int,
		y: [^]quant.Block_Q8_0,
		out: [^]f32,
	) #no_bounds_check {
		m4 := x86._mm256_set1_epi8(0x0f)
		m4_128 := x86._mm_set1_epi8(0x0f)
		ones := x86._mm256_set1_epi16(1)
		ones8 := x86._mm256_set1_epi8(1)
		for r0 := 0; r0 < 4; r0 += 2 {
			a0 := x86._mm256_setzero_ps()
			a1 := x86._mm256_setzero_ps()
			w0 := w[r0]
			w1 := w[r0+1]
			bi := 0
			for ; bi+1 < nb; bi += 2 {
				y0 := load_u8x32(&y[bi].qs[0])
				y1 := load_u8x32(&y[bi+1].qs[0])
				yl := x86._mm256_permute2x128_si256(y0, y1, 0x20)
				yh := x86._mm256_permute2x128_si256(y0, y1, 0x31)
				ysum_f := x86._mm256_cvtepi32_ps(x86._mm256_madd_epi16(ones, x86._mm256_add_epi16(
					x86._mm256_maddubs_epi16(ones8, yl),
					x86._mm256_maddubs_epi16(ones8, yh),
				)))
				yd0 := quant.f16_to_f32(y[bi].d)
				yd1 := quant.f16_to_f32(y[bi+1].d)
				{
					qs := x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(load_u8x16(&w0[bi].qs[0])), load_u8x16(&w0[bi+1].qs[0]), 1)
					pl := x86._mm256_maddubs_epi16(x86._mm256_and_si256(qs, m4), yl)
					ph := x86._mm256_maddubs_epi16(x86._mm256_and_si256(x86._mm256_srli_epi16(qs, 4), m4), yh)
					s := x86._mm256_cvtepi32_ps(x86._mm256_madd_epi16(ones, x86._mm256_add_epi16(pl, ph)))
					d0 := quant.f16_to_f32(w0[bi].d)*yd0
					d1 := quant.f16_to_f32(w0[bi+1].d)*yd1
					m0 := quant.f16_to_f32(w0[bi].m)*yd0
					m1 := quant.f16_to_f32(w0[bi+1].m)*yd1
					a0 = x86._mm256_fmadd_ps(x86._mm256_set_m128(x86._mm_set1_ps(d1), x86._mm_set1_ps(d0)), s, a0)
					a0 = x86._mm256_fmadd_ps(x86._mm256_set_m128(x86._mm_set1_ps(m1), x86._mm_set1_ps(m0)), ysum_f, a0)
				}
				{
					qs := x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(load_u8x16(&w1[bi].qs[0])), load_u8x16(&w1[bi+1].qs[0]), 1)
					pl := x86._mm256_maddubs_epi16(x86._mm256_and_si256(qs, m4), yl)
					ph := x86._mm256_maddubs_epi16(x86._mm256_and_si256(x86._mm256_srli_epi16(qs, 4), m4), yh)
					s := x86._mm256_cvtepi32_ps(x86._mm256_madd_epi16(ones, x86._mm256_add_epi16(pl, ph)))
					d0 := quant.f16_to_f32(w1[bi].d)*yd0
					d1 := quant.f16_to_f32(w1[bi+1].d)*yd1
					m0 := quant.f16_to_f32(w1[bi].m)*yd0
					m1 := quant.f16_to_f32(w1[bi+1].m)*yd1
					a1 = x86._mm256_fmadd_ps(x86._mm256_set_m128(x86._mm_set1_ps(d1), x86._mm_set1_ps(d0)), s, a1)
					a1 = x86._mm256_fmadd_ps(x86._mm256_set_m128(x86._mm_set1_ps(m1), x86._mm_set1_ps(m0)), ysum_f, a1)
				}
			}
			for ; bi < nb; bi += 1 {
				yq := load_u8x32(&y[bi].qs[0])
				yd := quant.f16_to_f32(y[bi].d)
				ysum_f := x86._mm256_cvtepi32_ps(x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(ones8, yq)))
				{
					raw := load_u8x16(&w0[bi].qs[0])
					q := x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(x86._mm_and_si128(raw, m4_128)), x86._mm_and_si128(x86._mm_srli_epi16(raw, 4), m4_128), 1)
					s := x86._mm256_cvtepi32_ps(x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(q, yq)))
					a0 = x86._mm256_fmadd_ps(x86._mm256_set1_ps(quant.f16_to_f32(w0[bi].d)*yd), s, a0)
					a0 = x86._mm256_fmadd_ps(x86._mm256_set1_ps(quant.f16_to_f32(w0[bi].m)*yd), ysum_f, a0)
				}
				{
					raw := load_u8x16(&w1[bi].qs[0])
					q := x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(x86._mm_and_si128(raw, m4_128)), x86._mm_and_si128(x86._mm_srli_epi16(raw, 4), m4_128), 1)
					s := x86._mm256_cvtepi32_ps(x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(q, yq)))
					a1 = x86._mm256_fmadd_ps(x86._mm256_set1_ps(quant.f16_to_f32(w1[bi].d)*yd), s, a1)
					a1 = x86._mm256_fmadd_ps(x86._mm256_set1_ps(quant.f16_to_f32(w1[bi].m)*yd), ysum_f, a1)
				}
			}
			out[r0] = hsum_f32x8(a0)
			out[r0+1] = hsum_f32x8(a1)
		}
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	q4_1_4row_2t :: proc "c" (
		w: [4][^]quant.Block_Q4_1,
		nb: int,
		ys: [2][^]quant.Block_Q8_0,
		out: [^]f32,
		stride: int,
	) #no_bounds_check {
		m4 := x86._mm256_set1_epi8(0x0f)
		m4_128 := x86._mm_set1_epi8(0x0f)
		ones := x86._mm256_set1_epi16(1)
		ones8 := x86._mm256_set1_epi8(1)
		acc: [4][2]x86.__m256
		bi := 0
		for ; bi+1 < nb; bi += 2 {
			ql: [4]x86.__m256i
			qh: [4]x86.__m256i
			wd0: [4]f32
			wd1: [4]f32
			wm0: [4]f32
			wm1: [4]f32
			#unroll for r in 0..<4 {
				qs := x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(load_u8x16(&w[r][bi].qs[0])), load_u8x16(&w[r][bi+1].qs[0]), 1)
				ql[r] = x86._mm256_and_si256(qs, m4)
				qh[r] = x86._mm256_and_si256(x86._mm256_srli_epi16(qs, 4), m4)
				wd0[r] = quant.f16_to_f32(w[r][bi].d)
				wd1[r] = quant.f16_to_f32(w[r][bi+1].d)
				wm0[r] = quant.f16_to_f32(w[r][bi].m)
				wm1[r] = quant.f16_to_f32(w[r][bi+1].m)
			}
			#unroll for t in 0..<2 {
				y := ys[t]
				y0 := load_u8x32(&y[bi].qs[0])
				y1 := load_u8x32(&y[bi+1].qs[0])
				yl := x86._mm256_permute2x128_si256(y0, y1, 0x20)
				yh := x86._mm256_permute2x128_si256(y0, y1, 0x31)
				ysum_f := x86._mm256_cvtepi32_ps(x86._mm256_madd_epi16(ones, x86._mm256_add_epi16(
					x86._mm256_maddubs_epi16(ones8, yl),
					x86._mm256_maddubs_epi16(ones8, yh),
				)))
				yd0 := quant.f16_to_f32(y[bi].d)
				yd1 := quant.f16_to_f32(y[bi+1].d)
				#unroll for r in 0..<4 {
					s := x86._mm256_cvtepi32_ps(x86._mm256_madd_epi16(ones, x86._mm256_add_epi16(
						x86._mm256_maddubs_epi16(ql[r], yl),
						x86._mm256_maddubs_epi16(qh[r], yh),
					)))
					acc[r][t] = x86._mm256_fmadd_ps(x86._mm256_set_m128(x86._mm_set1_ps(wd1[r]*yd1), x86._mm_set1_ps(wd0[r]*yd0)), s, acc[r][t])
					acc[r][t] = x86._mm256_fmadd_ps(x86._mm256_set_m128(x86._mm_set1_ps(wm1[r]*yd1), x86._mm_set1_ps(wm0[r]*yd0)), ysum_f, acc[r][t])
				}
			}
		}
		for ; bi < nb; bi += 1 {
			q: [4]x86.__m256i
			wd: [4]f32
			wm: [4]f32
			#unroll for r in 0..<4 {
				raw := load_u8x16(&w[r][bi].qs[0])
				q[r] = x86._mm256_inserti128_si256(x86._mm256_castsi128_si256(x86._mm_and_si128(raw, m4_128)), x86._mm_and_si128(x86._mm_srli_epi16(raw, 4), m4_128), 1)
				wd[r] = quant.f16_to_f32(w[r][bi].d)
				wm[r] = quant.f16_to_f32(w[r][bi].m)
			}
			#unroll for t in 0..<2 {
				y := &ys[t][bi]
				yq := load_u8x32(&y.qs[0])
				yd := quant.f16_to_f32(y.d)
				ysum_f := x86._mm256_cvtepi32_ps(x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(ones8, yq)))
				#unroll for r in 0..<4 {
					s := x86._mm256_cvtepi32_ps(x86._mm256_madd_epi16(ones, x86._mm256_maddubs_epi16(q[r], yq)))
					acc[r][t] = x86._mm256_fmadd_ps(x86._mm256_set1_ps(wd[r]*yd), s, acc[r][t])
					acc[r][t] = x86._mm256_fmadd_ps(x86._mm256_set1_ps(wm[r]*yd), ysum_f, acc[r][t])
				}
			}
		}
		#unroll for r in 0..<4 {
			#unroll for t in 0..<2 {
				out[r*stride+t] = hsum_f32x8(acc[r][t])
			}
		}
	}

	@(enable_target_feature = VEC_FEATURES)
	dot_q4_1_avx2 :: proc "c" (
		w: [4][^]quant.Block_Q4_1,
		nb: int,
		ys: [$TL][^]quant.Block_Q8_0,
		out: [^]f32,
	) #no_bounds_check {
		when TL == 1 {
			q4_1_decode_4row(w, nb, ys[0], out)
		} else when TL == 3 {
			group := [2][^]quant.Block_Q8_0{ys[0], ys[1]}
			q4_1_4row_2t(w, nb, group, &out[0], TL)
			tail: [4]f32
			q4_1_decode_4row(w, nb, ys[2], &tail[0])
			for r in 0..<4 {
				out[r*TL+2] = tail[r]
			}
		} else {
			#assert(TL % 2 == 0)
			for t0 := 0; t0 < TL; t0 += 2 {
				group := [2][^]quant.Block_Q8_0{ys[t0], ys[t0+1]}
				q4_1_4row_2t(w, nb, group, &out[t0], TL)
			}
		}
	}

	// -----------------------------------------------------------------------
	// Q8_0 . Q8_0
	// -----------------------------------------------------------------------

	// Pairs two output rows per pass in single-token decode to share each
	// activation block load and f16 scale conversion without register spills.
	@(private = "file", enable_target_feature = VEC_FEATURES)
	q8_0_decode_4row :: proc "c" (
		w: [4][^]quant.Block_Q8_0,
		nb: int,
		y: [^]quant.Block_Q8_0,
		out: [^]f32,
	) #no_bounds_check {
		ones := x86._mm256_set1_epi16(1)
		for r0 := 0; r0 < 4; r0 += 2 {
			a0 := x86._mm256_setzero_ps()
			a1 := x86._mm256_setzero_ps()
			w0 := w[r0]
			w1 := w[r0+1]
			for bi in 0..<nb {
				if bi+16 < nb {
					prefetch_block(rawptr(&w0[bi+16]))
					prefetch_block(rawptr(&w1[bi+16]))
				}
				yq := load_u8x32(&y[bi].qs[0])
				yd := quant.f16_to_f32(y[bi].d)
				s0 := x86._mm256_madd_epi16(ones, mul_add_i8(load_u8x32(&w0[bi].qs[0]), yq))
				s1 := x86._mm256_madd_epi16(ones, mul_add_i8(load_u8x32(&w1[bi].qs[0]), yq))
				a0 = x86._mm256_fmadd_ps(x86._mm256_set1_ps(quant.f16_to_f32(w0[bi].d)*yd), x86._mm256_cvtepi32_ps(s0), a0)
				a1 = x86._mm256_fmadd_ps(x86._mm256_set1_ps(quant.f16_to_f32(w1[bi].d)*yd), x86._mm256_cvtepi32_ps(s1), a1)
			}
			out[r0] = hsum_f32x8(a0)
			out[r0+1] = hsum_f32x8(a1)
		}
	}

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
				}
			wb := &w[bi]
			q := load_u8x32(&wb.qs[0])
			abs_q := x86._mm256_sign_epi8(q, q)
			d := quant.f16_to_f32(wb.d)
			sumi: [NR]x86.__m256i
			#unroll for t in 0..<NR {
				p := x86._mm256_maddubs_epi16(abs_q, x86._mm256_sign_epi8(load_u8x32(&ys[t][bi].qs[0]), q))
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
			q8_0_decode_4row(w, nb, ys[0], out)
		} else when TL == 2 || TL == 3 || TL == 4 || TL == 8 {
			for r in 0..<4 {
				q8_0_row_n(w[r], nb, ys, &out[r*TL])
			}
		} else {
			group: [8][^]quant.Block_Q8_0
			for r in 0..<4 {
				for t0 := 0; t0 < TL; t0 += 8 {
					n := min(8, TL-t0)
					for i in 0..<8 {
						group[i] = ys[t0 + min(i, n-1)]
					}
					res: [8]f32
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
