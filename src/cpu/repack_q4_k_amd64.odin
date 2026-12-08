#+build amd64
package cpu

import "core:simd/x86"
import "../quant"

// AVX2 kernel for the interleaved Q4_K layout in repack_q4_k.odin.
//
// One call covers eight rows of a group against `NT` activation rows (4 or 1).
// For each row the record's nibbles are loaded once per 32-value chunk and
// shared by all `NT` tokens, so the mask and shift work is amortized over the
// token tile. Per (row, block, token) the integer work is two `vpmaddubsw` and
// two `vpmaddwd` per chunk; the `vpmaddwd` applies the sub-block scale. The float
// fold is one FMA per block. The minimum term uses the activation's pairwise
// `bsums` sub-block sums, computed with one `vphaddw`.
//
// The kernels carry `enable_target_feature`, so this file compiles in every amd64
// build. Only the dispatcher in repack_q4_k.odin calls them, and only when
// AVX2_KERNELS is set, so builds without `-microarch:native` never execute them.

@(private = "file")
REPACK_FEATURES :: "sse,sse2,ssse3,sse4.1,avx,avx2,fma,f16c"

@(private = "file", enable_target_feature = REPACK_FEATURES)
repack_load_m256i :: #force_inline proc "c" (p: rawptr) -> x86.__m256i {
	return x86._mm256_loadu_si256(cast(^x86.__m256i)p)
}

@(private = "file", enable_target_feature = REPACK_FEATURES)
repack_load_m128i :: #force_inline proc "c" (p: rawptr) -> x86.__m128i {
	return x86._mm_loadu_si128(cast(^x86.__m128i)p)
}

// Same fixed add order as the quant_dot_avx2 reductions.
@(private = "file", enable_target_feature = REPACK_FEATURES)
repack_hsum_f32x8 :: #force_inline proc "c" (v: x86.__m256) -> f32 {
	a := transmute([8]f32)v
	return ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]))
}

@(private = "file", enable_target_feature = REPACK_FEATURES)
repack_hsum_f32x4 :: #force_inline proc "c" (v: x86.__m128) -> f32 {
	a := transmute([4]f32)v
	return (a[0] + a[2]) + (a[1] + a[3])
}

@(private, enable_target_feature = REPACK_FEATURES)
repack_tile_avx2 :: proc "c" (
	ys: [$NT][^]quant.Block_Q8_K,
	blocks: [^]Repacked_Q4_K_Block,
	nb: int,
	res: ^[REPACK_Q4_K_ROWS][NT]f32,
) #no_bounds_check {
	m4 := x86._mm256_set1_epi8(0x0f)
	for r in 0..<REPACK_Q4_K_ROWS {
		acc: [NT]x86.__m256
		mins: [NT]x86.__m128
		for bi in 0..<nb {
			wb := &blocks[bi]
			d := quant.f16_to_f32(wb.d[r])
			dmin := quant.f16_to_f32(wb.dmin[r])
			mn := repack_load_m128i(&wb.mins[r][0])
			sumi: [NT]x86.__m256i
			for j in 0..<REPACK_Q4_K_CHUNKS {
				q4bits := repack_load_m256i(&wb.qs[j][r][0])
				q4l := x86._mm256_and_si256(q4bits, m4)
				q4h := x86._mm256_and_si256(x86._mm256_srli_epi16(q4bits, 4), m4)
				sc_l := x86._mm256_set1_epi16(wb.scales[r][2*j])
				sc_h := x86._mm256_set1_epi16(wb.scales[r][2*j+1])
				#unroll for t in 0..<NT {
					y := &ys[t][bi]
					p := x86._mm256_maddubs_epi16(q4l, repack_load_m256i(&y.qs[64*j]))
					sumi[t] = x86._mm256_add_epi32(sumi[t], x86._mm256_madd_epi16(sc_l, p))
					p = x86._mm256_maddubs_epi16(q4h, repack_load_m256i(&y.qs[64*j+32]))
					sumi[t] = x86._mm256_add_epi32(sumi[t], x86._mm256_madd_epi16(sc_h, p))
				}
			}
			#unroll for t in 0..<NT {
				y := &ys[t][bi]
				acc[t] = x86._mm256_fmadd_ps(
					x86._mm256_set1_ps(d*y.d),
					x86._mm256_cvtepi32_ps(sumi[t]),
					acc[t],
				)
				sub := x86._mm_hadd_epi16(
					repack_load_m128i(&y.bsums[0]),
					repack_load_m128i(&y.bsums[8]),
				)
				mins[t] = x86._mm_fmadd_ps(
					x86._mm_set1_ps(-dmin*y.d),
					x86._mm_cvtepi32_ps(x86._mm_madd_epi16(mn, sub)),
					mins[t],
				)
			}
		}
		#unroll for t in 0..<NT {
			res[r][t] = repack_hsum_f32x8(acc[t]) + repack_hsum_f32x4(mins[t])
		}
	}
}

