#+build amd64
package cpu

import "base:intrinsics"
import "core:math"
import "core:simd/x86"
import "core:sys/info"
import "../quant"

@(private)
FITQ_VEC_FEATURES :: "sse,sse2,ssse3,sse4.1,avx,avx2,fma"

// Reports whether the AVX2 FITQ kernels can run on this machine.
fitq_avx2_available :: proc "contextless" () -> bool {
	features := info.cpu_features()
	return .avx2 in features && .fma in features && .sse41 in features && .ssse3 in features
}

@(private = "file")
FITQ_HIGH_MASK :: u32(0x80808080)

@(private = "file", rodata)
FITQ_W10_X := [2][32]u8{
	{
		7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 11, 4, 5, 6,
		10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11, 14, 15, 8, 9,
	},
	{
		5, 6, 7, 0, 4, 5, 6, 7, 11, 4, 5, 6, 9, 10, 11, 4,
		8, 9, 10, 11, 15, 8, 9, 10, 14, 15, 8, 9, 12, 13, 14, 15,
	},
}

@(private = "file", rodata)
FITQ_W10_Y := [2][32]u8{
	{
		128, 128, 128, 6, 128, 128, 128, 5, 128, 128, 128, 4, 128, 128, 128, 128,
		128, 128, 128, 9, 128, 128, 128, 8, 128, 128, 128, 15, 128, 128, 128, 128,
	},
	{
		128, 128, 128, 4, 128, 128, 128, 11, 128, 128, 128, 10, 128, 128, 128, 128,
		128, 128, 128, 15, 128, 128, 128, 14, 128, 128, 128, 13, 128, 128, 128, 128,
	},
}

@(private = "file", rodata)
FITQ_W6_X := [2][32]u8{
	{
		7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7,
		4, 5, 6, 7, 11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4,
	},
	{
		5, 6, 7, 0, 4, 5, 6, 7, 11, 4, 5, 6, 10, 11, 4, 5,
		10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11, 15, 8, 9, 10,
	},
}

@(private = "file", rodata)
FITQ_W6_Y := [2][32]u8{
	{
		128, 128, 128, 6, 128, 128, 128, 5, 128, 128, 128, 4, 128, 128, 128, 128,
		128, 128, 128, 11, 128, 128, 128, 10, 128, 128, 128, 9, 128, 128, 128, 128,
	},
	{
		128, 128, 128, 4, 128, 128, 128, 11, 128, 128, 128, 10, 128, 128, 128, 128,
		128, 128, 128, 9, 128, 128, 128, 8, 128, 128, 128, 15, 128, 128, 128, 128,
	},
}
@(private = "file", rodata)
FITQ_W7_X := [4][32]u8{
	{
		0, 1, 2, 3, 7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0,
		4, 5, 6, 7, 11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4,
	},
	{
		7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7,
		11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11,
	},
	{
		6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7, 11, 4, 5, 6,
		10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11, 15, 8, 9, 10,
	},
	{
		5, 6, 7, 0, 4, 5, 6, 7, 11, 4, 5, 6, 10, 11, 4, 5,
		9, 10, 11, 4, 8, 9, 10, 11, 15, 8, 9, 10, 14, 15, 8, 9,
	},
}

@(private = "file", rodata)
FITQ_W7_Y := [4][32]u8{
	{
		128, 128, 128, 7, 128, 128, 128, 6, 128, 128, 128, 5, 128, 128, 128, 4,
		128, 128, 128, 11, 128, 128, 128, 10, 128, 128, 128, 9, 128, 128, 128, 128,
	},
	{
		128, 128, 128, 6, 128, 128, 128, 5, 128, 128, 128, 4, 128, 128, 128, 11,
		128, 128, 128, 10, 128, 128, 128, 9, 128, 128, 128, 8, 128, 128, 128, 128,
	},
	{
		128, 128, 128, 5, 128, 128, 128, 4, 128, 128, 128, 11, 128, 128, 128, 10,
		128, 128, 128, 9, 128, 128, 128, 8, 128, 128, 128, 15, 128, 128, 128, 128,
	},
	{
		128, 128, 128, 4, 128, 128, 128, 11, 128, 128, 128, 10, 128, 128, 128, 9,
		128, 128, 128, 8, 128, 128, 128, 15, 128, 128, 128, 14, 128, 128, 128, 128,
	},
}
@(private = "file", rodata)
FITQ_V8_8_X := [32]u8{
	7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7,
	11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11,
}

@(private = "file", rodata)
FITQ_V8_12_X := [32]u8{
	7, 0, 1, 2, 5, 6, 7, 0, 4, 5, 6, 7, 10, 11, 4, 5,
	9, 10, 11, 4, 15, 8, 9, 10, 14, 15, 8, 9, 12, 13, 14, 15,
}

@(private = "file", rodata)
FITQ_V8_12_Y := [32]u8{
	128, 128, 128, 6, 128, 128, 128, 128, 128, 128, 128, 11, 128, 128, 128, 128,
	128, 128, 128, 8, 128, 128, 128, 128, 128, 128, 128, 13, 128, 128, 128, 128,
}

// Extracts one L-bit MSB-first circular window from `words[0..nw]`.
@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx_window :: #force_inline proc "c" (words: [^]u32, nw, step, ks_c, l: int) -> u32 #no_bounds_check {
	total_bits := nw * 32
	s0 := ((step + 1) * ks_c - l) % total_bits
	if s0 < 0 {
		s0 += total_bits
	}
	j := s0 >> 5
	off := uint(s0 & 31)
	res: u32
	if off == 0 {
		res = words[j]
	} else {
		res = (words[j] << off) | (words[(j + 1) % nw] >> (32 - off))
	}
	if l < 32 {
		res >>= uint(32 - l)
	}
	return res
}

@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx_fine :: #force_inline proc "c" (fine: [^]u32, step, f_bits: int) -> u32 #no_bounds_check {
	switch f_bits {
	case 1:
		return (fine[step >> 3] >> uint(step & 7)) & 0x01010101
	case 2:
		return (fine[step >> 2] >> uint(2 * (step & 3))) & 0x03030303
	case 3:
		g := step >> 3
		s := step & 7
		u0 := fine[3 * g]
		u1 := fine[3 * g + 1]
		u2 := fine[3 * g + 2] if s >= 4 else 0
		switch s {
		case 0:
			return u0 & 0x07070707
		case 1:
			return (u0 >> 3) & 0x07070707
		case 2:
			return u1 & 0x07070707
		case 3:
			return (u1 >> 3) & 0x07070707
		case 4:
			return u2 & 0x07070707
		case 5:
			return (u2 >> 3) & 0x07070707
		case 6:
			return ((u0 >> 6) & 0x03030303) | ((u1 >> 4) & 0x04040404)
		case:
			return ((u1 >> 7) & 0x01010101) | ((u2 >> 5) & 0x06060606)
		}
	case 4:
		return (fine[step >> 1] >> uint(4 * (step & 1))) & 0x0F0F0F0F
	}
	return 0
}

@(private = "file")
FITQ_MAX_GROUPS :: 8

@(private = "file")
Fitq_Decode_Meta :: struct {
	lane_ks: x86.__m256i,
	k0:      x86.__m256i,
	k1:      x86.__m256i,
}

@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx_build_meta :: proc "c" (code: quant.Fitq_Code, meta: ^Fitq_Decode_Meta) #no_bounds_check {
	spec := quant.FITQ_SPECS[code]
	ks := spec.ks_c
	meta.lane_ks = x86._mm256_setr_epi32(
		0, i32(ks), i32(2 * ks), i32(3 * ks),
		i32(4 * ks), i32(5 * ks), i32(6 * ks), i32(7 * ks),
	)
	meta.k0 = x86._mm256_setr_epi32(
		cast(i32)quant.FITQ_K0[0], cast(i32)quant.FITQ_K0[1],
		cast(i32)quant.FITQ_K0[2], cast(i32)quant.FITQ_K0[3],
		cast(i32)quant.FITQ_K0[0], cast(i32)quant.FITQ_K0[1],
		cast(i32)quant.FITQ_K0[2], cast(i32)quant.FITQ_K0[3],
	)
	meta.k1 = x86._mm256_setr_epi32(
		cast(i32)quant.FITQ_K1[0], cast(i32)quant.FITQ_K1[1],
		cast(i32)quant.FITQ_K1[2], cast(i32)quant.FITQ_K1[3],
		cast(i32)quant.FITQ_K1[0], cast(i32)quant.FITQ_K1[1],
		cast(i32)quant.FITQ_K1[2], cast(i32)quant.FITQ_K1[3],
	)
}

// Decodes one group of eight V4 steps (two rows = 32 bytes) into a YMM.
@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx_v4_codes :: #force_inline proc "c" (
	spec: quant.Fitq_Spec,
	a, b: x86.__m256i,
	g: int,
	fine: [^]u32,
) -> x86.__m256i {
	m0f := x86._mm256_set1_epi32(0x0F0F0F0F)
	cw: x86.__m256i
	#partial switch spec.family {
	case .U4_V8, .V16_LIN, .V16_TERN:
		cw = x86._mm256_setzero_si256()
	case .Q2:
		lo := x86._mm256_and_si256(a, m0f)
		hi := x86._mm256_and_si256(x86._mm256_srli_epi16(a, 4), m0f)
		cw = x86._mm256_add_epi32(lo, hi)
	case .Q3:
		lo := x86._mm256_and_si256(a, m0f)
		hi := x86._mm256_and_si256(x86._mm256_srli_epi16(a, 4), m0f)
		cw = x86._mm256_add_epi32(
			x86._mm256_add_epi32(lo, hi),
			x86._mm256_and_si256(b, m0f),
		)
	case .Q4:
		lo := x86._mm256_and_si256(a, m0f)
		hi := x86._mm256_and_si256(x86._mm256_srli_epi16(a, 4), m0f)
		blo := x86._mm256_and_si256(b, m0f)
		bhi := x86._mm256_and_si256(x86._mm256_srli_epi16(b, 4), m0f)
		cw = x86._mm256_add_epi32(
			x86._mm256_add_epi32(lo, hi),
			x86._mm256_add_epi32(blo, bhi),
		)
	}
	if spec.f_bits == 0 {
		return cw
	}
	fw: x86.__m256i
	switch spec.f_bits {
	case 1:
		fw = x86._mm256_and_si256(
			x86._mm256_srlv_epi32(
				x86._mm256_set1_epi32(cast(i32)fine[g]),
				x86._mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
			),
			x86._mm256_set1_epi32(0x01010101),
		)
	case 2:
		wvec := x86._mm256_set1_epi64x(
			cast(i64)(u64(fine[2 * g]) | (u64(fine[2 * g + 1]) << 32)),
		)
		wvec = x86._mm256_permutevar8x32_epi32(
			wvec,
			x86._mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1),
		)
		fw = x86._mm256_and_si256(
			x86._mm256_srlv_epi32(
				wvec,
				x86._mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6),
			),
			x86._mm256_set1_epi32(0x03030303),
		)
	case 3:
		fw = x86._mm256_setr_epi32(
			cast(i32)fitq_avx_fine(fine, g * 8 + 0, 3),
			cast(i32)fitq_avx_fine(fine, g * 8 + 1, 3),
			cast(i32)fitq_avx_fine(fine, g * 8 + 2, 3),
			cast(i32)fitq_avx_fine(fine, g * 8 + 3, 3),
			cast(i32)fitq_avx_fine(fine, g * 8 + 4, 3),
			cast(i32)fitq_avx_fine(fine, g * 8 + 5, 3),
			cast(i32)fitq_avx_fine(fine, g * 8 + 6, 3),
			cast(i32)fitq_avx_fine(fine, g * 8 + 7, 3),
		)
	case:
		four := x86._mm_loadu_si128(cast(^x86.__m128i)&fine[4 * g])
		w128 := x86._mm256_inserti128_si256(
			x86._mm256_castsi128_si256(four), four, 1,
		)
		wvec := x86._mm256_permutevar8x32_epi32(
			w128,
			x86._mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3),
		)
		fw = x86._mm256_and_si256(
			x86._mm256_srlv_epi32(
				wvec,
				x86._mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4),
			),
			x86._mm256_set1_epi32(0x0F0F0F0F),
		)
	}
	lo := x86._mm256_unpacklo_epi8(cw, fw)
	hi := x86._mm256_unpackhi_epi8(cw, fw)
	lo16 := x86._mm256_maddubs_epi16(lo, coef_vec(spec))
	hi16 := x86._mm256_maddubs_epi16(hi, coef_vec(spec))
	return x86._mm256_packus_epi16(lo16, hi16)
}

@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
coef_vec :: #force_inline proc "c" (spec: quant.Fitq_Spec) -> x86.__m256i {
	return x86._mm256_set1_epi16(cast(i16)(u16(spec.sc) | (u16(spec.delta) << 8)))
}

@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx_k0_vec :: #force_inline proc "c" () -> x86.__m256i {
	return x86._mm256_setr_epi32(
		cast(i32)quant.FITQ_K0[0], cast(i32)quant.FITQ_K0[1],
		cast(i32)quant.FITQ_K0[2], cast(i32)quant.FITQ_K0[3],
		cast(i32)quant.FITQ_K0[0], cast(i32)quant.FITQ_K0[1],
		cast(i32)quant.FITQ_K0[2], cast(i32)quant.FITQ_K0[3],
	)
}

@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx_k1_vec :: #force_inline proc "c" () -> x86.__m256i {
	return x86._mm256_setr_epi32(
		cast(i32)quant.FITQ_K1[0], cast(i32)quant.FITQ_K1[1],
		cast(i32)quant.FITQ_K1[2], cast(i32)quant.FITQ_K1[3],
		cast(i32)quant.FITQ_K1[0], cast(i32)quant.FITQ_K1[1],
		cast(i32)quant.FITQ_K1[2], cast(i32)quant.FITQ_K1[3],
	)
}

// Compile-time specialized V4 tile decode+dot for one token.
@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx_v4_tile_dot :: #force_inline proc "c" (
	$code: quant.Fitq_Code,
	$KS: int,
	$L: int,
	$NW: int,
	$SC: i16,
	$DELTA: i16,
	words: [^]u32,
	a16: [^]i8,
	vecs: ^[8]x86.__m256i,
) #no_bounds_check {
	nw := NW
	fine := words[nw:]
	_ = fine
	BYTE_WINDOW :: KS == 8 && L == 32
	W10 :: KS == 10 && L == 32 && NW == 20
	W6 :: KS == 6 && L == 24 && NW == 12
	W7 :: KS == 7 && L == 32 && NW == 14
	act128 := x86._mm_loadu_si128(cast(^x86.__m128i)a16)
	act := x86._mm256_broadcastsi128_si256(act128)
	ones := x86._mm256_set1_epi16(1)
	neg := x86._mm256_set1_epi8(transmute(i8)u8(0x80))
	_ = neg
	m0f := x86._mm256_set1_epi32(0x0F0F0F0F)
	k0v := fitq_avx_k0_vec()
	k1v := fitq_avx_k1_vec()
	HIGH :: code == .FQ5 || code == .FQ5P5 || code == .FQ6
	MLOW := x86._mm_setr_epi8(11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11)
	MHIGH := x86._mm_setr_epi8(15, 8, 9, 10, 14, 15, 8, 9, 13, 14, 15, 8, 12, 13, 14, 15)
	BMASK := x86._mm256_set_m128i(MHIGH, MLOW)
	_ = BMASK

	rvec: x86.__m256i
	svec: x86.__m256i
	_ = rvec
	_ = svec
	when W10 {
		rvec = x86._mm256_setr_epi32(2, 4, 6, 0, 2, 4, 6, 0)
		svec = x86._mm256_setr_epi32(30, 28, 26, 32, 30, 28, 26, 32)
	} else when W6 {
		rvec = x86._mm256_setr_epi32(6, 4, 2, 0, 6, 4, 2, 0)
		svec = x86._mm256_setr_epi32(26, 28, 30, 32, 26, 28, 30, 32)
	} else when W7 {
		rvec = x86._mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0)
		svec = x86._mm256_setr_epi32(25, 26, 27, 28, 29, 30, 31, 32)
	}
	xms: [4]x86.__m256i
	yms: [4]x86.__m256i
	_ = xms
	_ = yms
	when W10 {
		xms[0] = x86._mm256_loadu_si256(cast(^x86.__m256i)&FITQ_W10_X[0][0])
		xms[1] = x86._mm256_loadu_si256(cast(^x86.__m256i)&FITQ_W10_X[1][0])
		yms[0] = x86._mm256_loadu_si256(cast(^x86.__m256i)&FITQ_W10_Y[0][0])
		yms[1] = x86._mm256_loadu_si256(cast(^x86.__m256i)&FITQ_W10_Y[1][0])
	} else when W6 {
		xms[0] = x86._mm256_loadu_si256(cast(^x86.__m256i)&FITQ_W6_X[0][0])
		xms[1] = x86._mm256_loadu_si256(cast(^x86.__m256i)&FITQ_W6_X[1][0])
		yms[0] = x86._mm256_loadu_si256(cast(^x86.__m256i)&FITQ_W6_Y[0][0])
		yms[1] = x86._mm256_loadu_si256(cast(^x86.__m256i)&FITQ_W6_Y[1][0])
	} else when W7 {
		for pi0 in 0 ..< 4 {
			xms[pi0] = x86._mm256_loadu_si256(cast(^x86.__m256i)&FITQ_W7_X[pi0][0])
			yms[pi0] = x86._mm256_loadu_si256(cast(^x86.__m256i)&FITQ_W7_Y[pi0][0])
		}
	}
	#unroll for g in 0 ..< 8 {
		st: x86.__m256i
		when !BYTE_WINDOW {
			chunk: x86.__m128i
			when W7 {
				if g == 0 {
					v0 := x86._mm_loadu_si128(cast(^x86.__m128i)&words[0])
					vtail := x86._mm_loadu_si128(cast(^x86.__m128i)&words[nw - 4])
					chunk = x86._mm_alignr_epi8(v0, vtail, 12)
				} else if g == 7 {
					v := x86._mm_loadu_si128(cast(^x86.__m128i)&words[nw - 4])
					chunk = x86._mm_srli_si128(v, 4)
				} else {
					chunk = x86._mm_loadu_si128(cast(^x86.__m128i)&words[(7 * g - 4) >> 2])
				}
			} else when W10 {
				if g == 0 {
					v0 := x86._mm_loadu_si128(cast(^x86.__m128i)&words[0])
					vtail := x86._mm_loadu_si128(cast(^x86.__m128i)&words[nw - 4])
					chunk = x86._mm_alignr_epi8(v0, vtail, 12)
				} else {
					chunk = x86._mm_loadu_si128(cast(^x86.__m128i)&words[(10 * g - 3) >> 2])
				}
			} else {
				if g == 0 {
					v0 := x86._mm_loadu_si128(cast(^x86.__m128i)&words[0])
					vtail := x86._mm_loadu_si128(cast(^x86.__m128i)&words[nw - 4])
					chunk = x86._mm_alignr_epi8(v0, vtail, 12)
				} else if g == 7 {
					v0 := x86._mm_loadu_si128(cast(^x86.__m128i)&words[0])
					vtail := x86._mm_loadu_si128(cast(^x86.__m128i)&words[nw - 4])
					chunk = x86._mm_alignr_epi8(v0, vtail, 4)
				} else {
					chunk = x86._mm_loadu_si128(cast(^x86.__m128i)&words[(6 * g - 3) >> 2])
				}
			}
			bcast := x86._mm256_broadcastsi128_si256(chunk)
			pi := g & 1
			when W7 {
				pi = (3 * g) & 3
			}
			xm := xms[pi]
			ym := yms[pi]
			xv := x86._mm256_shuffle_epi8(bcast, xm)
			yv := x86._mm256_shuffle_epi8(bcast, ym)
			st = x86._mm256_or_si256(
				x86._mm256_sllv_epi32(xv, rvec),
				x86._mm256_srlv_epi32(yv, svec),
			)
		} else {
			when NW == 16 {
				v16: x86.__m128i
				if g == 0 {
					v16 = x86._mm_setr_epi32(
						cast(i32)words[nw - 2], cast(i32)words[nw - 1],
						cast(i32)words[0], cast(i32)words[1],
					)
				} else {
					v16 = x86._mm_loadu_si128(cast(^x86.__m128i)&words[2 * g - 2])
				}
				st = x86._mm256_shuffle_epi8(x86._mm256_broadcastsi128_si256(v16), BMASK)
			}
		}
		when code == .FQ3P5 || code == .FQ5P5 {
			st = x86._mm256_srli_epi32(st, 8)
		}
		a := x86._mm256_mullo_epi32(st, k0v)
		b := x86._mm256_mullo_epi32(st, k1v)
		_ = b

		cw: x86.__m256i
		when code == .FQ1P75 || code == .FQ3 || code == .FQ3P5 {
			lo := x86._mm256_and_si256(a, m0f)
			hi := x86._mm256_and_si256(x86._mm256_srli_epi16(a, 4), m0f)
			cw = x86._mm256_add_epi32(lo, hi)
		} else when code == .FQ6 {
			lo := x86._mm256_and_si256(a, m0f)
			hi := x86._mm256_and_si256(x86._mm256_srli_epi16(a, 4), m0f)
			blo := x86._mm256_and_si256(b, m0f)
			bhi := x86._mm256_and_si256(x86._mm256_srli_epi16(b, 4), m0f)
			cw = x86._mm256_add_epi32(
				x86._mm256_add_epi32(lo, hi),
				x86._mm256_add_epi32(blo, bhi),
			)
		} else {
			lo := x86._mm256_and_si256(a, m0f)
			hi := x86._mm256_and_si256(x86._mm256_srli_epi16(a, 4), m0f)
			cw = x86._mm256_add_epi32(
				x86._mm256_add_epi32(lo, hi),
				x86._mm256_and_si256(b, m0f),
			)
		}

		out: x86.__m256i
		when code == .FQ1P75 || code == .FQ2 || code == .FQ2P5 {
			out = cw
		} else {
			fw: x86.__m256i
			when code == .FQ3 {
				fw = x86._mm256_and_si256(
					x86._mm256_srlv_epi32(
						x86._mm256_set1_epi32(cast(i32)fine[g]),
						x86._mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
					),
					x86._mm256_set1_epi32(0x01010101),
				)
			} else when code == .FQ3P5 || code == .FQ4 || code == .FQ4P5 {
				wvec := x86._mm256_set1_epi64x(
					cast(i64)(u64(fine[2 * g]) | (u64(fine[2 * g + 1]) << 32)),
				)
				wvec = x86._mm256_permutevar8x32_epi32(
					wvec, x86._mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1),
				)
				fw = x86._mm256_and_si256(
					x86._mm256_srlv_epi32(
						wvec, x86._mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6),
					),
					x86._mm256_set1_epi32(0x03030303),
				)
			} else when code == .FQ5 {
				fw = x86._mm256_setr_epi32(
					cast(i32)fitq_avx_fine(fine, g * 8 + 0, 3),
					cast(i32)fitq_avx_fine(fine, g * 8 + 1, 3),
					cast(i32)fitq_avx_fine(fine, g * 8 + 2, 3),
					cast(i32)fitq_avx_fine(fine, g * 8 + 3, 3),
					cast(i32)fitq_avx_fine(fine, g * 8 + 4, 3),
					cast(i32)fitq_avx_fine(fine, g * 8 + 5, 3),
					cast(i32)fitq_avx_fine(fine, g * 8 + 6, 3),
					cast(i32)fitq_avx_fine(fine, g * 8 + 7, 3),
				)
			} else {
				four := x86._mm_loadu_si128(cast(^x86.__m128i)&fine[4 * g])
				w128 := x86._mm256_inserti128_si256(
					x86._mm256_castsi128_si256(four), four, 1,
				)
				wvec := x86._mm256_permutevar8x32_epi32(
					w128, x86._mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3),
				)
				fw = x86._mm256_and_si256(
					x86._mm256_srlv_epi32(
						wvec, x86._mm256_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4),
					),
					x86._mm256_set1_epi32(0x0F0F0F0F),
				)
			}
			coef := x86._mm256_set1_epi16(cast(i16)(u16(SC) | (u16(DELTA) << 8)))
			flo := x86._mm256_unpacklo_epi8(cw, fw)
			fhi := x86._mm256_unpackhi_epi8(cw, fw)
			flo16 := x86._mm256_maddubs_epi16(flo, coef)
			fhi16 := x86._mm256_maddubs_epi16(fhi, coef)
			out = x86._mm256_packus_epi16(flo16, fhi16)
		}

		prod: x86.__m256i
		when HIGH {
			ws := x86._mm256_xor_si256(out, neg)
			wa := x86._mm256_abs_epi8(ws)
			as := x86._mm256_sign_epi8(act, ws)
			prod = x86._mm256_maddubs_epi16(wa, as)
		} else {
			prod = x86._mm256_maddubs_epi16(out, act)
		}
		s := x86._mm256_madd_epi16(prod, ones)
		vecs[g] = x86._mm256_add_epi32(vecs[g], s)
	}
}

@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx_v8_tile_dot :: #force_inline proc "c" (
	$code: quant.Fitq_Code,
	$KS: int,
	$NW: int,
	words: [^]u32,
	a16: [^]i8,
	vecs: ^[4]x86.__m256i,
) #no_bounds_check {
	_ = KS
	act128 := x86._mm_loadu_si128(cast(^x86.__m128i)a16)
	act0 := x86._mm256_broadcastsi128_si256(x86._mm_shuffle_epi32(act128, 0x88))
	act1 := x86._mm256_broadcastsi128_si256(x86._mm_shuffle_epi32(act128, 0xDD))
	ones := x86._mm256_set1_epi16(1)
	m0f := x86._mm256_set1_epi32(0x0F0F0F0F)
	k0v := fitq_avx_k0_vec()
	k1v := fitq_avx_k1_vec()
	rvec: x86.__m256i
	svec: x86.__m256i
	xm: x86.__m256i
	ym: x86.__m256i
	_ = k1v
	_ = rvec
	_ = svec
	_ = xm
	_ = ym
	when code == .FQ1 {
		xm = x86._mm256_loadu_si256(cast(^x86.__m256i)&FITQ_V8_8_X[0])
	} else when code == .FQ1P25 {
		// Masks are selected per group below.
	} else {
		xm = x86._mm256_loadu_si256(cast(^x86.__m256i)&FITQ_V8_12_X[0])
		ym = x86._mm256_loadu_si256(cast(^x86.__m256i)&FITQ_V8_12_Y[0])
		rvec = x86._mm256_setr_epi32(4, 0, 4, 0, 4, 0, 4, 0)
		svec = x86._mm256_setr_epi32(28, 32, 28, 32, 28, 32, 28, 32)
	}
	when code == .FQ1P25 {
		rvec = x86._mm256_setr_epi32(2, 4, 6, 0, 2, 4, 6, 0)
		svec = x86._mm256_setr_epi32(30, 28, 26, 32, 30, 28, 26, 32)
	}
	xms: [2]x86.__m256i
	yms: [2]x86.__m256i
	_ = xms
	_ = yms
	when code == .FQ1P25 {
		xms[0] = x86._mm256_loadu_si256(cast(^x86.__m256i)&FITQ_W10_X[0][0])
		xms[1] = x86._mm256_loadu_si256(cast(^x86.__m256i)&FITQ_W10_X[1][0])
		yms[0] = x86._mm256_loadu_si256(cast(^x86.__m256i)&FITQ_W10_Y[0][0])
		yms[1] = x86._mm256_loadu_si256(cast(^x86.__m256i)&FITQ_W10_Y[1][0])
	}
	#unroll for g in 0 ..< 4 {
		chunk: x86.__m128i
		st: x86.__m256i
		when code == .FQ1 {
			if g == 0 {
				v0 := x86._mm_loadu_si128(cast(^x86.__m128i)&words[0])
				vtail := x86._mm_loadu_si128(cast(^x86.__m128i)&words[NW - 4])
				chunk = x86._mm_alignr_epi8(v0, vtail, 12)
			} else if g == 3 {
				v := x86._mm_loadu_si128(cast(^x86.__m128i)&words[NW - 4])
				chunk = x86._mm_srli_si128(v, 4)
			} else {
				chunk = x86._mm_loadu_si128(cast(^x86.__m128i)&words[(8 * g - 3) >> 2])
			}
			bcast := x86._mm256_broadcastsi128_si256(chunk)
			st = x86._mm256_shuffle_epi8(bcast, xm)
		} else {
			when code == .FQ1P25 {
				if g == 0 {
					v0 := x86._mm_loadu_si128(cast(^x86.__m128i)&words[0])
					vtail := x86._mm_loadu_si128(cast(^x86.__m128i)&words[NW - 4])
					chunk = x86._mm_alignr_epi8(v0, vtail, 12)
				} else {
					chunk = x86._mm_loadu_si128(cast(^x86.__m128i)&words[(10 * g - 3) >> 2])
				}
			} else {
				if g == 0 {
					v0 := x86._mm_loadu_si128(cast(^x86.__m128i)&words[0])
					vtail := x86._mm_loadu_si128(cast(^x86.__m128i)&words[NW - 4])
					chunk = x86._mm_alignr_epi8(v0, vtail, 12)
				} else {
					chunk = x86._mm_loadu_si128(cast(^x86.__m128i)&words[(12 * g - 3) >> 2])
				}
			}
			bcast := x86._mm256_broadcastsi128_si256(chunk)
			xmask: x86.__m256i
			ymask: x86.__m256i
			when code == .FQ1P25 {
				pi := g & 1
				xmask = xms[pi]
				ymask = yms[pi]
			} else {
				xmask = xm
				ymask = ym
			}
			xv := x86._mm256_shuffle_epi8(bcast, xmask)
			yv := x86._mm256_shuffle_epi8(bcast, ymask)
			st = x86._mm256_or_si256(
				x86._mm256_sllv_epi32(xv, rvec),
				x86._mm256_srlv_epi32(yv, svec),
			)
		}
		a := x86._mm256_mullo_epi32(st, k0v)
		c0: x86.__m256i
		c1: x86.__m256i
		when code == .FQ1 {
			c0 = x86._mm256_and_si256(a, m0f)
			c1 = x86._mm256_and_si256(x86._mm256_srli_epi16(a, 4), m0f)
		} else {
			b := x86._mm256_mullo_epi32(st, k1v)
			c0 = x86._mm256_add_epi32(
				x86._mm256_and_si256(a, m0f),
				x86._mm256_and_si256(x86._mm256_srli_epi16(a, 4), m0f),
			)
			c1 = x86._mm256_add_epi32(
				x86._mm256_and_si256(b, m0f),
				x86._mm256_and_si256(x86._mm256_srli_epi16(b, 4), m0f),
			)
		}
		p0 := x86._mm256_maddubs_epi16(c0, act0)
		p1 := x86._mm256_maddubs_epi16(c1, act1)
		s := x86._mm256_madd_epi16(x86._mm256_add_epi16(p0, p1), ones)
		vecs[g] = x86._mm256_add_epi32(vecs[g], s)
	}
	_ = KS
}

@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx_v8_block :: proc "c" (
	$code: quant.Fitq_Code,
	$KS: int,
	$NW: int,
	streams: [^]u32,
	n_tiles, words_per_tile, k_tile_base, tiles_per_block, n_tile: int,
	a_q: [^]i8,
	acc: ^[16]i32,
) #no_bounds_check {
	vs: [4]x86.__m256i
	#unroll for g in 0 ..< 4 {
		vs[g] = x86._mm256_setzero_si256()
	}
	for lt in 0 ..< tiles_per_block {
		k_tile := k_tile_base + lt
		off := (k_tile * n_tiles + n_tile) * words_per_tile
		fitq_avx_v8_tile_dot(code, KS, NW, &streams[off], &a_q[k_tile * 16], &vs)
	}
	#unroll for g in 0 ..< 4 {
		arr := transmute([8]i32)vs[g]
		acc[4 * g + 0] += arr[0] + arr[1]
		acc[4 * g + 1] += arr[2] + arr[3]
		acc[4 * g + 2] += arr[4] + arr[5]
		acc[4 * g + 3] += arr[6] + arr[7]
	}
}

// Runs one A8 block (128 columns) of V4 tiles for a single token into acc.
@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx_v4_block :: proc "c" (
	$code: quant.Fitq_Code,
	$KS: int,
	$L: int,
	$NW: int,
	$SC: i16,
	$DELTA: i16,
	streams: [^]u32,
	n_tiles, words_per_tile, k_tile_base, tiles_per_block, n_tile: int,
	a_q: [^]i8,
	acc: ^[16]i32,
) #no_bounds_check {
	vs: [8]x86.__m256i
	#unroll for p in 0 ..< 8 {
		vs[p] = x86._mm256_setzero_si256()
	}
	for lt in 0 ..< tiles_per_block {
		k_tile := k_tile_base + lt
		off := (k_tile * n_tiles + n_tile) * words_per_tile
		fitq_avx_v4_tile_dot(
			code, KS, L, NW, SC, DELTA, &streams[off], &a_q[k_tile * 16], &vs,
		)
	}
	#unroll for p in 0 ..< 8 {
		fitq_avx_fold_acc(vs[p], &acc[p * 2])
	}
}

// Decodes one 16x16 tile of any packed code into 16 row-major rows of 16
// unsigned codes. Eight steps decode in one YMM register.
@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx_decode_tile :: proc "c" (
	code: quant.Fitq_Code,
	words: [^]u32,
	dst: [^]u8,
	meta: ^Fitq_Decode_Meta,
) #no_bounds_check {
	spec := quant.FITQ_SPECS[code]
	nw := spec.coarse_words
	fine := words[nw:]
	quads_per_step := spec.v / 4
	n_steps := quant.FITQ_TILE_ELEMENTS / spec.v
	n_groups := n_steps / 8

	buf: [32]u32
	buf[0] = words[nw - 1]
	pairs := nw >> 1
	for i in 0 ..< pairs {
		q := intrinsics.unaligned_load(cast(^u64)&words[2 * i])
		intrinsics.unaligned_store(cast(^u64)&buf[1 + 2 * i], q)
	}
	if nw & 1 != 0 {
		buf[nw] = words[nw - 1]
	}
	buf[nw + 1] = words[0]
	buf[nw + 2] = words[1] if nw > 1 else words[0]

	m0f := x86._mm256_set1_epi32(0x0F0F0F0F)
	m03 := x86._mm256_set1_epi32(0x03030303)
	m55 := x86._mm256_set1_epi32(0x55555555)
	zero := x86._mm256_setzero_si256()
	one32 := x86._mm256_set1_epi32(1)
	c31 := x86._mm256_set1_epi32(31)
	c32 := x86._mm256_set1_epi32(32)
	lane_ks := meta.lane_ks
	p_base := spec.ks_c - spec.l + 32
	p_stride := 8 * spec.ks_c

	for g in 0 ..< n_groups {
		wb := p_base >> 5
		r0 := i32(p_base & 31)
		pv := x86._mm256_add_epi32(x86._mm256_set1_epi32(r0), lane_ks)
		idx0 := x86._mm256_srli_epi32(pv, 5)
		idx1 := x86._mm256_add_epi32(idx0, one32)
		offv := x86._mm256_and_si256(pv, c31)
		offcv := x86._mm256_sub_epi32(c32, offv)
		w8 := x86._mm256_loadu_si256(cast(^x86.__m256i)&buf[wb])
		w0 := x86._mm256_permutevar8x32_epi32(w8, idx0)
		w1 := x86._mm256_permutevar8x32_epi32(w8, idx1)
		st := x86._mm256_or_si256(
			x86._mm256_sllv_epi32(w0, offv),
			x86._mm256_srlv_epi32(w1, offcv),
		)
		if spec.l < 32 {
			st = x86._mm256_srli_epi32(st, 8)
		}
		a := x86._mm256_mullo_epi32(st, meta.k0)
		b := x86._mm256_mullo_epi32(st, meta.k1)

		if spec.v == 4 {
			out := fitq_avx_v4_codes(spec, a, b, g, fine)
			x86._mm256_storeu_si256(cast(^x86.__m256i)&dst[g * 32], out)
		} else if spec.v == 8 {
			// Each group of 8 steps is 4 rows; each step has two 4-byte quads.
			c0, c1: x86.__m256i
			#partial switch spec.family {
			case .U4_V8:
				c0 = x86._mm256_and_si256(a, m0f)
				c1 = x86._mm256_and_si256(x86._mm256_srli_epi16(a, 4), m0f)
			case .Q2:
				lo := x86._mm256_and_si256(a, m0f)
				hi := x86._mm256_and_si256(x86._mm256_srli_epi16(a, 4), m0f)
				c0 = x86._mm256_add_epi32(lo, hi)
				lo_b := x86._mm256_and_si256(b, m0f)
				hi_b := x86._mm256_and_si256(x86._mm256_srli_epi16(b, 4), m0f)
				c1 = x86._mm256_add_epi32(lo_b, hi_b)
			case:
				c0 = zero
				c1 = zero
			}
			ul := x86._mm256_unpacklo_epi32(c0, c1)
			uh := x86._mm256_unpackhi_epi32(c0, c1)
			b0 := g * 64
			x86._mm_storeu_si128(cast(^x86.__m128i)&dst[b0 + 0], x86._mm256_castsi256_si128(ul))
			x86._mm_storeu_si128(cast(^x86.__m128i)&dst[b0 + 16], x86._mm256_castsi256_si128(uh))
			x86._mm_storeu_si128(cast(^x86.__m128i)&dst[b0 + 32], x86._mm256_extracti128_si256(ul, 1))
			x86._mm_storeu_si128(cast(^x86.__m128i)&dst[b0 + 48], x86._mm256_extracti128_si256(uh, 1))
		} else {
			// V16: one step is one row; transpose 4 quad registers into 8 rows.
			q: [4]x86.__m256i
			#partial switch spec.family {
			case .V16_LIN:
				q[0] = x86._mm256_and_si256(a, m03)
				q[1] = x86._mm256_and_si256(x86._mm256_srli_epi32(a, 2), m03)
				q[2] = x86._mm256_and_si256(x86._mm256_srli_epi32(a, 4), m03)
				q[3] = x86._mm256_and_si256(x86._mm256_srli_epi32(a, 6), m03)
			case .V16_TERN:
				s := x86._mm256_sub_epi32(a, x86._mm256_and_si256(x86._mm256_srli_epi32(a, 1), m55))
				q[0] = x86._mm256_and_si256(s, m03)
				q[1] = x86._mm256_and_si256(x86._mm256_srli_epi32(s, 2), m03)
				q[2] = x86._mm256_and_si256(x86._mm256_srli_epi32(s, 4), m03)
				q[3] = x86._mm256_and_si256(x86._mm256_srli_epi32(s, 6), m03)
			case:
				for qi in 0 ..< 4 {
					q[qi] = zero
				}
			}
			t0 := x86._mm256_unpacklo_epi32(q[0], q[1])
			t1 := x86._mm256_unpackhi_epi32(q[0], q[1])
			t2 := x86._mm256_unpacklo_epi32(q[2], q[3])
			t3 := x86._mm256_unpackhi_epi32(q[2], q[3])
			u0 := x86._mm256_unpacklo_epi64(t0, t2)
			u1 := x86._mm256_unpackhi_epi64(t0, t2)
			u2 := x86._mm256_unpacklo_epi64(t1, t3)
			u3 := x86._mm256_unpackhi_epi64(t1, t3)
			base := g * 128
			x86._mm_storeu_si128(cast(^x86.__m128i)&dst[base + 0], x86._mm256_castsi256_si128(u0))
			x86._mm_storeu_si128(cast(^x86.__m128i)&dst[base + 16], x86._mm256_castsi256_si128(u1))
			x86._mm_storeu_si128(cast(^x86.__m128i)&dst[base + 32], x86._mm256_castsi256_si128(u2))
			x86._mm_storeu_si128(cast(^x86.__m128i)&dst[base + 48], x86._mm256_castsi256_si128(u3))
			x86._mm_storeu_si128(cast(^x86.__m128i)&dst[base + 64], x86._mm256_extracti128_si256(u0, 1))
			x86._mm_storeu_si128(cast(^x86.__m128i)&dst[base + 80], x86._mm256_extracti128_si256(u1, 1))
			x86._mm_storeu_si128(cast(^x86.__m128i)&dst[base + 96], x86._mm256_extracti128_si256(u2, 1))
			x86._mm_storeu_si128(cast(^x86.__m128i)&dst[base + 112], x86._mm256_extracti128_si256(u3, 1))
		}
		_ = quads_per_step
		p_base += p_stride
	}
}

// Adds one decoded tile's integer dots against `a16` to `acc[0..8)` row pairs.
// For codes above 127, `q` is lowered to `q - 128` before the dot; the caller
// restores the exact unsigned dot with `128 * sum_a`.
@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx_tile_dot :: #force_inline proc "c" (
	tile: [^]u8,
	a16: [^]i8,
	acc: ^[8]x86.__m256i,
	high: bool,
) #no_bounds_check {
	act128 := x86._mm_loadu_si128(cast(^x86.__m128i)a16)
	act := x86._mm256_broadcastsi128_si256(act128)
	ones := x86._mm256_set1_epi16(1)
	neg := x86._mm256_set1_epi8(transmute(i8)u8(0x80))
	#unroll for p in 0 ..< 8 {
		w := x86._mm256_loadu_si256(cast(^x86.__m256i)&tile[p * 32])
		prod: x86.__m256i
		if high {
			ws := x86._mm256_xor_si256(w, neg)
			wa := x86._mm256_abs_epi8(ws)
			as := x86._mm256_sign_epi8(act, ws)
			prod = x86._mm256_maddubs_epi16(wa, as)
		} else {
			prod = x86._mm256_maddubs_epi16(w, act)
		}
		s := x86._mm256_madd_epi16(prod, ones)
		acc[p] = x86._mm256_add_epi32(acc[p], s)
	}
}

@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx_fold_acc :: #force_inline proc "c" (v: x86.__m256i, dst: [^]i32) #no_bounds_check {
	arr := transmute([8]i32)v
	dst[0] += (arr[0] + arr[1]) + (arr[2] + arr[3])
	dst[1] += (arr[4] + arr[5]) + (arr[6] + arr[7])
}

// Copies one 16x16 `plain8` block (row-major `[n, k]`) into a tile buffer.
@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx_load_plain8_tile :: #force_inline proc "c" (
	q: [^]u8,
	k, row_base, col_base: int,
	dst: [^]u8,
) #no_bounds_check {
	for r in 0 ..< 16 {
		src := &q[(row_base + r) * k + col_base]
		d := &dst[r * 16]
		x86._mm_storeu_si128(cast(^x86.__m128i)d, x86._mm_loadu_si128(cast(^x86.__m128i)src))
	}
}

@(private = "file")
Fitq_Avx_Kernel :: struct {
	high:           bool,
	plain8:         bool,
	code:           quant.Fitq_Code,
	n, k:           int,
	unit:           f32,
	centre:         f32,
	streams:        [^]u32,
	plain_q:        [^]u8,
	s_row:          []f32,
	words_per_tile: int,
	n_tiles:        int,
}

// Multiplies the packed or plain8 matrix over output rows `[row_start, row_end)`
// for `n_tokens` prepared activation rows. `a_q` is `[n_tokens, k]` and
// `a_blocks` is `[n_tokens, n_blocks]`.
@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx_gemv_kernel :: proc "c" (
	kern: Fitq_Avx_Kernel,
	a_q: [^]i8,
	a_blocks: [^]quant.Fitq_A8_Block,
	n_tokens, block_size, row_start, row_end: int,
	y: [^]f32,
) #no_bounds_check {
	FITQ_GROUP :: 8
	tiles_per_block := block_size / 16
	n_blocks := kern.k / block_size
	tile_start := row_start / 16
	tile_end := row_end / 16
	meta: Fitq_Decode_Meta
	spec := quant.FITQ_SPECS[kern.code]
	if !kern.plain8 {
		fitq_avx_build_meta(kern.code, &meta)
	}

	centre_term: [FITQ_GROUP]f32
	wd: [FITQ_GROUP][16]f32
	acc: [FITQ_GROUP][16]i32
	accvec: [FITQ_GROUP][8]x86.__m256i
	vecs: [8]x86.__m256i
	tile_q: [256]u8

	for n_tile in tile_start ..< tile_end {
		row_base := n_tile * 16
		for t0 := 0; t0 < n_tokens; t0 += FITQ_GROUP {
			n_tok := min(FITQ_GROUP, n_tokens - t0)
			for ti in 0 ..< n_tok {
				sum_a := f32(0)
				for b in 0 ..< n_blocks {
					blk := a_blocks[(t0 + ti) * n_blocks + b]
					sum_a += blk.scale * f32(blk.sum)
				}
				centre_term[ti] = kern.centre * sum_a
				for r in 0 ..< 16 {
					wd[ti][r] = 0
				}
			}
			for b in 0 ..< n_blocks {
				for ti in 0 ..< n_tok {
					for r in 0 ..< 16 {
						acc[ti][r] = 0
					}
				}
				if n_tok == 1 {
					if !kern.plain8 && spec.v == 4 {
						#partial switch kern.code {
						case .FQ1P75:
							fitq_avx_v4_block(.FQ1P75, 7, 32, 14, 1, 0, kern.streams, kern.n_tiles, kern.words_per_tile, b * tiles_per_block, tiles_per_block, n_tile, &a_q[t0 * kern.k], &acc[0])
						case .FQ2:
							fitq_avx_v4_block(.FQ2, 8, 32, 16, 1, 0, kern.streams, kern.n_tiles, kern.words_per_tile, b * tiles_per_block, tiles_per_block, n_tile, &a_q[t0 * kern.k], &acc[0])
						case .FQ2P5:
							fitq_avx_v4_block(.FQ2P5, 10, 32, 20, 1, 0, kern.streams, kern.n_tiles, kern.words_per_tile, b * tiles_per_block, tiles_per_block, n_tile, &a_q[t0 * kern.k], &acc[0])
						case .FQ3:
							fitq_avx_v4_block(.FQ3, 8, 32, 16, 1, 8, kern.streams, kern.n_tiles, kern.words_per_tile, b * tiles_per_block, tiles_per_block, n_tile, &a_q[t0 * kern.k], &acc[0])
						case .FQ3P5:
							fitq_avx_v4_block(.FQ3P5, 6, 24, 12, 1, 4, kern.streams, kern.n_tiles, kern.words_per_tile, b * tiles_per_block, tiles_per_block, n_tile, &a_q[t0 * kern.k], &acc[0])
						case .FQ4:
							fitq_avx_v4_block(.FQ4, 8, 32, 16, 1, 4, kern.streams, kern.n_tiles, kern.words_per_tile, b * tiles_per_block, tiles_per_block, n_tile, &a_q[t0 * kern.k], &acc[0])
						case .FQ4P5:
							fitq_avx_v4_block(.FQ4P5, 10, 32, 20, 1, 4, kern.streams, kern.n_tiles, kern.words_per_tile, b * tiles_per_block, tiles_per_block, n_tile, &a_q[t0 * kern.k], &acc[0])
						case .FQ5:
							fitq_avx_v4_block(.FQ5, 8, 32, 16, 4, 7, kern.streams, kern.n_tiles, kern.words_per_tile, b * tiles_per_block, tiles_per_block, n_tile, &a_q[t0 * kern.k], &acc[0])
						case .FQ5P5:
							fitq_avx_v4_block(.FQ5P5, 6, 24, 12, 3, 4, kern.streams, kern.n_tiles, kern.words_per_tile, b * tiles_per_block, tiles_per_block, n_tile, &a_q[t0 * kern.k], &acc[0])
						case .FQ6:
							fitq_avx_v4_block(.FQ6, 8, 32, 16, 3, 4, kern.streams, kern.n_tiles, kern.words_per_tile, b * tiles_per_block, tiles_per_block, n_tile, &a_q[t0 * kern.k], &acc[0])
						}
					} else if !kern.plain8 && spec.v == 8 {
						#partial switch kern.code {
						case .FQ1:
							fitq_avx_v8_block(.FQ1, 8, 8, kern.streams, kern.n_tiles, kern.words_per_tile, b * tiles_per_block, tiles_per_block, n_tile, &a_q[t0 * kern.k], &acc[0])
						case .FQ1P25:
							fitq_avx_v8_block(.FQ1P25, 10, 10, kern.streams, kern.n_tiles, kern.words_per_tile, b * tiles_per_block, tiles_per_block, n_tile, &a_q[t0 * kern.k], &acc[0])
						case .FQ1P5:
							fitq_avx_v8_block(.FQ1P5, 12, 12, kern.streams, kern.n_tiles, kern.words_per_tile, b * tiles_per_block, tiles_per_block, n_tile, &a_q[t0 * kern.k], &acc[0])
						}
					} else {
						for p in 0 ..< 8 {
							vecs[p] = x86._mm256_setzero_si256()
						}
						for lt in 0 ..< tiles_per_block {
							col_base := (b * tiles_per_block + lt) * 16
							if kern.plain8 {
								fitq_avx_load_plain8_tile(kern.plain_q, kern.k, row_base, col_base, &tile_q[0])
								fitq_avx_tile_dot(&tile_q[0], &a_q[t0 * kern.k + col_base], &vecs, kern.high)
							} else {
								off := ((b * tiles_per_block + lt) * kern.n_tiles + n_tile) * kern.words_per_tile
								fitq_avx_decode_tile(kern.code, &kern.streams[off], &tile_q[0], &meta)
								fitq_avx_tile_dot(&tile_q[0], &a_q[t0 * kern.k + col_base], &vecs, kern.high)
							}
						}
						for p in 0 ..< 8 {
							fitq_avx_fold_acc(vecs[p], &acc[0][p * 2])
						}
					}
				} else {
					for ti in 0 ..< n_tok {
						for p in 0 ..< 8 {
							accvec[ti][p] = x86._mm256_setzero_si256()
						}
					}
					for lt in 0 ..< tiles_per_block {
						col_base := (b * tiles_per_block + lt) * 16
						if kern.plain8 {
							fitq_avx_load_plain8_tile(kern.plain_q, kern.k, row_base, col_base, &tile_q[0])
						} else {
							off := ((b * tiles_per_block + lt) * kern.n_tiles + n_tile) * kern.words_per_tile
							fitq_avx_decode_tile(kern.code, &kern.streams[off], &tile_q[0], &meta)
						}
						for ti in 0 ..< n_tok {
							fitq_avx_tile_dot(
								&tile_q[0],
								&a_q[(t0 + ti) * kern.k + col_base],
								&accvec[ti],
								kern.high,
							)
						}
					}
					for ti in 0 ..< n_tok {
						for p in 0 ..< 8 {
							fitq_avx_fold_acc(accvec[ti][p], &acc[ti][p * 2])
						}
					}
				}
				for ti in 0 ..< n_tok {
					correction: i32
					if kern.high {
						correction = 128 * a_blocks[(t0 + ti) * n_blocks + b].sum
					}
					sc := a_blocks[(t0 + ti) * n_blocks + b].scale
					for r in 0 ..< 16 {
						wd[ti][r] += sc * f32(acc[ti][r] + correction)
					}
				}
			}
			for ti in 0 ..< n_tok {
				for r in 0 ..< 16 {
					row := row_base + r
					y[(t0 + ti) * kern.n + row] =
						kern.s_row[row] * kern.unit * (wd[ti][r] - centre_term[ti])
				}
			}
		}
	}
}

// ---------------------------------------------------------------------------
// A8 quantizer
// ---------------------------------------------------------------------------

@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx_max_f32x8 :: #force_inline proc "c" (v: x86.__m256) -> f32 {
	a := transmute([8]f32)v
	m := a[0]
	for i in 1 ..< 8 {
		if a[i] > m {
			m = a[i]
		}
	}
	return m
}

@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx_quantize_a8_proc :: proc "c" (
	src: [^]f32,
	dst_q: [^]i8,
	dst_blocks: [^]quant.Fitq_A8_Block,
	block_size, n_blocks: int,
) #no_bounds_check {
	abs_mask := x86._mm256_castsi256_ps(x86._mm256_set1_epi32(0x7fffffff))
	lo := x86._mm256_set1_epi32(-127)
	hi := x86._mm256_set1_epi32(127)
	for b in 0 ..< n_blocks {
		base := b * block_size
		amax_v := x86._mm256_setzero_ps()
		for i := 0; i < block_size; i += 8 {
			v := x86._mm256_and_ps(x86._mm256_loadu_ps(&src[base + i]), abs_mask)
			amax_v = x86._mm256_max_ps(amax_v, v)
		}
		amax := fitq_avx_max_f32x8(amax_v)
		if amax < quant.FITQ_A8_FLOOR {
			amax = quant.FITQ_A8_FLOOR
		}
		s_inv := f32(127.0) / amax
		scale := amax / f32(127.0)
		inv := x86._mm256_set1_ps(s_inv)
		sumv := x86._mm256_setzero_si256()
		i := 0
		for ; i + 8 <= block_size; i += 8 {
			v := x86._mm256_mul_ps(x86._mm256_loadu_ps(&src[base + i]), inv)
			q := x86._mm256_cvtps_epi32(v)
			q = x86._mm256_max_epi32(x86._mm256_min_epi32(q, hi), lo)
			sumv = x86._mm256_add_epi32(sumv, q)
			lo128 := x86._mm256_castsi256_si128(q)
			hi128 := x86._mm256_extracti128_si256(q, 1)
			p16 := x86._mm_packs_epi32(lo128, hi128)
			p8 := x86._mm_packs_epi16(p16, p16)
			x86._mm_storel_epi64(cast(^x86.__m128i)&dst_q[base + i], p8)
		}
		sums := transmute([8]i32)sumv
		sa: i32
		for s in sums {
			sa += s
		}
		dst_blocks[b] = {scale = scale, sum = sa}
	}
}

// ---------------------------------------------------------------------------
// Hadamard rotation with signs
// ---------------------------------------------------------------------------

@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx_apply_signs8 :: #force_inline proc "c" (v: x86.__m256, bits: [^]u32, idx: int) -> x86.__m256 #no_bounds_check {
	word := bits[idx >> 5]
	b := (word >> uint(idx & 31)) & 0xFF
	bcast := x86._mm256_set1_epi32(cast(i32)b)
	lane_bits := x86._mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128)
	t := x86._mm256_and_si256(bcast, lane_bits)
	zero := x86._mm256_setzero_si256()
	all := x86._mm256_set1_epi32(-1)
	set := x86._mm256_xor_si256(x86._mm256_cmpeq_epi32(t, zero), all)
	signbit := x86._mm256_set1_epi32(transmute(i32)u32(0x80000000))
	mask := x86._mm256_and_si256(set, signbit)
	return x86._mm256_xor_ps(v, x86._mm256_castsi256_ps(mask))
}

// Applies block-diagonal normalized Sylvester-Hadamard with signs to each row
// of `src` (`n_rows` rows of `width`). `dst` may alias `src`. Signs go before
// the transform if `signs_before` is true, else with the final scale.
@(private = "file", enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx_rotate_rows :: proc "c" (
	dst, src: [^]f32,
	n_rows, width, block: int,
	signs: [^]u32,
	signs_before: bool,
) #no_bounds_check {
	if block <= 1 {
		if dst != src {
			for i in 0 ..< n_rows * width {
				dst[i] = src[i]
			}
		}
		return
	}
	scale := f32(1.0) / math.sqrt_f32(f32(block))
	if block < 8 {
		tmp: [8]f32
		for row in 0 ..< n_rows {
			base := row * width
			for col := 0; col < width; col += block {
				for i in 0 ..< block {
					x := src[base + col + i]
					if signs_before {
						sb := (signs[(col + i) >> 5] >> uint((col + i) & 31)) & 1
						if sb != 0 {
							x = -x
						}
					}
					tmp[i] = x
				}
				for span := 1; span < block; span <<= 1 {
					step := span << 1
					for b2 := 0; b2 < block; b2 += step {
						for j in 0 ..< span {
							a := tmp[b2 + j]
							b := tmp[b2 + j + span]
							tmp[b2 + j] = a + b
							tmp[b2 + j + span] = a - b
						}
					}
				}
				for i in 0 ..< block {
					x := tmp[i] * scale
					if !signs_before {
						sb := (signs[(col + i) >> 5] >> uint((col + i) & 31)) & 1
						if sb != 0 {
							x = -x
						}
					}
					dst[base + col + i] = x
				}
			}
		}
		return
	}

	for row in 0 ..< n_rows {
		base := row * width
		for col := 0; col < width; col += block {
			p := base + col
			if signs_before {
				for i := 0; i < block; i += 8 {
					v := x86._mm256_loadu_ps(&src[p + i])
					v = fitq_avx_apply_signs8(v, signs, col + i)
					x86._mm256_storeu_ps(&dst[p + i], v)
				}
			} else if dst != src {
				for i := 0; i < block; i += 8 {
					x86._mm256_storeu_ps(&dst[p + i], x86._mm256_loadu_ps(&src[p + i]))
				}
			}
			for i := 0; i < block; i += 8 {
				v := x86._mm256_loadu_ps(&dst[p + i])
				sw1 := x86._mm256_shuffle_ps(v, v, 0xB1)
				t1 := x86._mm256_add_ps(v, sw1)
				u1 := x86._mm256_sub_ps(sw1, v)
				v = x86._mm256_blend_ps(t1, u1, 0xAA)
				sw2 := x86._mm256_shuffle_ps(v, v, 0x4E)
				t2 := x86._mm256_add_ps(v, sw2)
				u2 := x86._mm256_sub_ps(sw2, v)
				v = x86._mm256_blend_ps(t2, u2, 0xCC)
				sw4 := x86._mm256_permute2f128_ps(v, v, 0x01)
				t4 := x86._mm256_add_ps(v, sw4)
				u4 := x86._mm256_sub_ps(v, sw4)
				v = x86._mm256_permute2f128_ps(t4, u4, 0x20)
				x86._mm256_storeu_ps(&dst[p + i], v)
			}
			span := 8
			for span < block {
				step := span << 1
				for b2 := 0; b2 < block; b2 += step {
					for j := 0; j < span; j += 8 {
						a := x86._mm256_loadu_ps(&dst[p + b2 + j])
						b := x86._mm256_loadu_ps(&dst[p + b2 + j + span])
						x86._mm256_storeu_ps(&dst[p + b2 + j], x86._mm256_add_ps(a, b))
						x86._mm256_storeu_ps(&dst[p + b2 + j + span], x86._mm256_sub_ps(a, b))
					}
				}
				span <<= 1
			}
			scale_v := x86._mm256_set1_ps(scale)
			for i := 0; i < block; i += 8 {
				v := x86._mm256_mul_ps(x86._mm256_loadu_ps(&dst[p + i]), scale_v)
				if !signs_before {
					v = fitq_avx_apply_signs8(v, signs, col + i)
				}
				x86._mm256_storeu_ps(&dst[p + i], v)
			}
		}
	}
}

// ---------------------------------------------------------------------------
// Public split API: prepare, GEMV over a tile-row range, finish.
// ---------------------------------------------------------------------------

// Rotates and quantizes `n_tokens` input rows `[n_tokens, k]`. When
// `rot_in > 1`, `x_rot` holds `[n_tokens, k]` scratch. Returns false when AVX2
// is unavailable, so the caller can use the scalar path.
@(enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx2_prepare :: proc(
	x: []f32,
	n_tokens, k, block_size, rot_in: int,
	sign_in: []u32,
	x_rot: []f32,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
) -> bool {
	if !fitq_avx2_available() {
		return false
	}
	assert(n_tokens >= 0 && k > 0)
	assert(rot_in <= 1 || (rot_in > 0 && (rot_in & (rot_in - 1)) == 0 && k % rot_in == 0))
	assert(len(x) >= n_tokens * k)
	n_blocks := k / block_size
	assert(k % block_size == 0 && block_size >= 16)
	assert(len(a_q) >= n_tokens * k)
	assert(len(a_blocks) >= n_tokens * n_blocks)
	if rot_in > 1 {
		assert(len(x_rot) >= n_tokens * k)
		assert(len(sign_in) >= (k + 31) / 32)
	}
	xp := raw_data(x)
	xrp := raw_data(x_rot)
	for t in 0 ..< n_tokens {
		src := &xp[t * k]
		if rot_in > 1 {
			fitq_avx_rotate_rows(&xrp[t * k], src, 1, k, rot_in, raw_data(sign_in), true)
		}
		aqp := raw_data(a_q)
		abp := raw_data(a_blocks)
		fitq_avx_quantize_a8_proc(
			src if rot_in <= 1 else &xrp[t * k],
			&aqp[t * k],
			&abp[t * n_blocks],
			block_size,
			n_blocks,
		)
	}
	return true
}

// Multiplies one prepared packed matrix over tile rows `[row_start, row_end)`.
// `y` is `[n_tokens, mat.n]` row-major.
@(enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx2_gemv_tiles :: proc(
	mat: ^quant.Fitq_Matrix,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
	n_tokens, block_size, row_start, row_end: int,
	y: []f32,
) -> bool {
	if !fitq_avx2_available() {
		return false
	}
	assert(quant.fitq_valid_matrix(mat))
	assert(block_size >= 16 && (block_size & (block_size - 1)) == 0)
	assert(mat.k % block_size == 0 && mat.n % 16 == 0 && mat.k % 16 == 0)
	assert(n_tokens >= 0 && row_start >= 0 && row_end >= row_start && row_end <= mat.n)
	assert(row_start % 16 == 0 && row_end % 16 == 0)
	n_blocks := mat.k / block_size
	assert(len(a_q) >= n_tokens * mat.k)
	assert(len(a_blocks) >= n_tokens * n_blocks)
	assert(len(y) >= n_tokens * mat.n)
	spec := quant.FITQ_SPECS[mat.code]
	kern := Fitq_Avx_Kernel {
		high           = spec.q_max > 127,
		plain8         = false,
		code           = mat.code,
		n              = mat.n,
		k              = mat.k,
		unit           = mat.unit,
		centre         = spec.centre,
		streams        = raw_data(mat.streams),
		plain_q        = nil,
		s_row          = mat.s_row,
		words_per_tile = spec.words_per_tile,
		n_tiles        = mat.n / 16,
	}
	fitq_avx_gemv_kernel(
		kern,
		raw_data(a_q),
		raw_data(a_blocks),
		n_tokens,
		block_size,
		row_start,
		row_end,
		raw_data(y),
	)
	return true
}

// Multiplies one prepared row-major `plain8` matrix over tile rows
// `[row_start, row_end)`. `y` is `[n_tokens, plain.n]` row-major.
@(enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx2_plain8_gemv_tiles :: proc(
	plain: ^Fitq_Plain8,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
	n_tokens, block_size, row_start, row_end: int,
	y: []f32,
) -> bool {
	if !fitq_avx2_available() {
		return false
	}
	assert(plain != nil && plain.n > 0 && plain.k > 0 && plain.n % 16 == 0 && plain.k % 16 == 0)
	assert(len(plain.q) >= plain.n * plain.k && len(plain.s_row) >= plain.n)
	assert(block_size >= 16 && (block_size & (block_size - 1)) == 0)
	assert(plain.k % block_size == 0)
	assert(n_tokens >= 0 && row_start >= 0 && row_end >= row_start && row_end <= plain.n)
	assert(row_start % 16 == 0 && row_end % 16 == 0)
	n_blocks := plain.k / block_size
	assert(len(a_q) >= n_tokens * plain.k)
	assert(len(a_blocks) >= n_tokens * n_blocks)
	assert(len(y) >= n_tokens * plain.n)
	kern := Fitq_Avx_Kernel {
		high           = true,
		plain8         = true,
		code           = .FQ2P5,
		n              = plain.n,
		k              = plain.k,
		unit           = 1.0,
		centre         = 128.0,
		streams        = nil,
		plain_q        = raw_data(plain.q),
		s_row          = plain.s_row,
		words_per_tile = 0,
		n_tiles        = plain.n / 16,
	}
	fitq_avx_gemv_kernel(
		kern,
		raw_data(a_q),
		raw_data(a_blocks),
		n_tokens,
		block_size,
		row_start,
		row_end,
		raw_data(y),
	)
	return true
}

// Applies `V^T(y) = diag(s_out) H_{rot_out} y / sqrt(rot_out)` in place to
// `n_tokens` rows of `y`.
@(enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx2_finish :: proc(
	y: []f32,
	n_tokens, n, rot_out: int,
	out_signs: []u32,
) -> bool {
	if !fitq_avx2_available() {
		return false
	}
	assert(n_tokens >= 0 && n > 0 && len(y) >= n_tokens * n)
	assert(rot_out <= 1 || (rot_out > 0 && (rot_out & (rot_out - 1)) == 0 && n % rot_out == 0))
	if rot_out <= 1 {
		return true
	}
	assert(len(out_signs) >= (n + 31) / 32)
	yp := raw_data(y)
	for t in 0 ..< n_tokens {
		fitq_avx_rotate_rows(&yp[t * n], &yp[t * n], 1, n, rot_out, raw_data(out_signs), false)
	}
	return true
}

// Full path for one token, matching the scalar `fitq_gemv` buffers. Returns
// false when AVX2 is unavailable or a buffer is missing.
@(enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx2_gemv_full :: proc(
	mat: ^quant.Fitq_Matrix,
	x: []f32,
	y: []f32,
	x_rot: []f32,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
	y_rot: []f32 = nil,
	sign_scratch: []f32 = nil,
) -> bool {
	_ = sign_scratch
	if !fitq_avx2_available() {
		return false
	}
	assert(quant.fitq_valid_matrix(mat) && len(x) >= mat.k && len(y) >= mat.n)
	block_size := quant.fitq_a8_effective_block_size(mat.k, mat.a8_block_size)
	n_blocks := mat.k / block_size
	assert(len(a_q) >= mat.k && len(a_blocks) >= n_blocks)
	if mat.rot_in > 1 {
		assert(len(x_rot) >= mat.k && len(mat.sign_in) >= (mat.k + 31) / 32)
	}
	if !fitq_avx2_prepare(
		x[:mat.k], 1, mat.k, block_size, mat.rot_in, mat.sign_in,
		x_rot, a_q[:mat.k], a_blocks[:n_blocks],
	) {
		return false
	}
	out := y
	if mat.rot_out > 1 {
		if len(y_rot) < mat.n {
			return false
		}
		out = y_rot
	}
	fitq_avx2_gemv_tiles(
		mat, a_q[:mat.k], a_blocks[:n_blocks], 1, block_size, 0, mat.n, out[:mat.n],
	)
	fitq_avx2_finish(out[:mat.n], 1, mat.n, mat.rot_out, mat.out_signs)
	if mat.rot_out > 1 {
		copy(y[:mat.n], out[:mat.n])
	}
	return true
}

// Rotates `n_tokens` rows by `U_in = H_{rot_in} diag(s_in) / sqrt(rot_in)`.
@(enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx2_rotate_in :: proc(
	dst, src: []f32,
	n_tokens, k, rot_in: int,
	sign_in: []u32,
) -> bool {
	if !fitq_avx2_available() {
		return false
	}
	assert(n_tokens >= 0 && k > 0 && len(dst) >= n_tokens * k && len(src) >= n_tokens * k)
	assert(rot_in <= 1 || (rot_in > 0 && (rot_in & (rot_in - 1)) == 0 && k % rot_in == 0))
	if rot_in <= 1 {
		if raw_data(dst) != raw_data(src) {
			copy(dst[:n_tokens * k], src[:n_tokens * k])
		}
		return true
	}
	assert(len(sign_in) >= (k + 31) / 32)
	fitq_avx_rotate_rows(raw_data(dst), raw_data(src), n_tokens, k, rot_in, raw_data(sign_in), true)
	return true
}

// Rotates `n_tokens` rows by `V_out^T = diag(s_out) H_{rot_out} / sqrt(rot_out)`.
@(enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx2_unrotate_out :: proc(
	dst, src: []f32,
	n_tokens, n, rot_out: int,
	out_signs: []u32,
) -> bool {
	if !fitq_avx2_available() {
		return false
	}
	assert(n_tokens >= 0 && n > 0 && len(dst) >= n_tokens * n && len(src) >= n_tokens * n)
	assert(rot_out <= 1 || (rot_out > 0 && (rot_out & (rot_out - 1)) == 0 && n % rot_out == 0))
	if rot_out <= 1 {
		if raw_data(dst) != raw_data(src) {
			copy(dst[:n_tokens * n], src[:n_tokens * n])
		}
		return true
	}
	assert(len(out_signs) >= (n + 31) / 32)
	fitq_avx_rotate_rows(raw_data(dst), raw_data(src), n_tokens, n, rot_out, raw_data(out_signs), false)
	return true
}

// Quantizes `n_blocks` contiguous activation blocks with FITQ 2.0 A8 rules.
@(enable_target_feature = FITQ_VEC_FEATURES)
fitq_avx2_quantize_a8 :: proc(
	src: []f32,
	dst_q: []i8,
	dst_blocks: []quant.Fitq_A8_Block,
	block_size: int,
) -> bool {
	if !fitq_avx2_available() {
		return false
	}
	assert(block_size >= 16 && (block_size & (block_size - 1)) == 0)
	assert(len(src) % block_size == 0)
	n_blocks := len(src) / block_size
	assert(len(dst_q) >= len(src) && len(dst_blocks) >= n_blocks)
	fitq_avx_quantize_a8_proc(raw_data(src), raw_data(dst_q), raw_data(dst_blocks), block_size, n_blocks)
	return true
}
