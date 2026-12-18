#+build amd64
package cpu

import "../quant"
import "base:intrinsics"
import "core:simd/x86"

when AVX2_KERNELS {
	@(private)
	PACKED_K_BLOCKS :: 32

	@(private = "file")
	Packed_K :: struct {
		codes:          [8][8]x86.__m256i,
		scales:         [16][8]i32,
		mins:           [4][8][2]i16,
		scale, minimum: [8]f32,
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	transpose_words :: #force_inline proc(input: [8]x86.__m256i) -> (output: [8]x86.__m256i) {
		pairs, quads: [8]x86.__m256i
		#unroll for pair in 0 ..< 4 {
			pairs[2 * pair] = x86._mm256_unpacklo_epi32(input[2 * pair], input[2 * pair + 1])
			pairs[2 * pair + 1] = x86._mm256_unpackhi_epi32(input[2 * pair], input[2 * pair + 1])
		}
		#unroll for half in 0 ..< 2 {
			#unroll for pair in 0 ..< 2 {
				base := 4 * half
				quads[base + 2 * pair] = x86._mm256_unpacklo_epi64(
					pairs[base + pair],
					pairs[base + pair + 2],
				)
				quads[base + 2 * pair + 1] = x86._mm256_unpackhi_epi64(
					pairs[base + pair],
					pairs[base + pair + 2],
				)
			}
		}
		#unroll for part in 0 ..< 4 {
			output[part] = x86._mm256_permute2x128_si256(quads[part], quads[part + 4], 0x20)
			output[part + 4] = x86._mm256_permute2x128_si256(quads[part], quads[part + 4], 0x31)
		}
		return
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	pack_k_rows :: proc(packed: []Packed_K, weights: [^]$Weight) {
		for &block, index in packed {
			sources: [8]^Weight
			when Weight == quant.Block_Q5_K {
				high: [8]x86.__m256i
			}
			for lane in 0 ..< 8 {
				source := &weights[lane * len(packed) + index]
				sources[lane] = source
				when Weight == quant.Block_Q5_K {
					high[lane] = x86._mm256_loadu_si256(cast(^x86.__m256i)&source.qh[0])
				}
				block.scale[lane] = quant.f16_to_f32(source.d)
				when Weight == quant.Block_Q6_K {
					for scale, group in source.scales {
						block.scales[group][lane] = i32(u32(u16(i16(scale))) * 0x10001)
					}
				} else {
					block.minimum[lane] = -quant.f16_to_f32(source.dmin)
					#unroll for group in 0 ..< 8 {
						scale, minimum := quant.get_scale_min_k4(group, source.scales)
						block.scales[group][lane] = scale * 0x10001
						block.mins[group / 2][lane][group % 2] = i16(minimum)
					}
				}
			}
			when Weight == quant.Block_Q5_K {
				high = transpose_words(high)
			}
			mask := x86._mm256_set1_epi8(15)
			when Weight == quant.Block_Q6_K {
				for group in 0 ..< 8 {
					words: [8]x86.__m256i
					#unroll for lane in 0 ..< 8 {
						source := sources[lane]
						low := x86._mm256_loadu_si256(
							cast(^x86.__m256i)&source.ql[group / 4 * 64 + group % 2 * 32],
						)
						high := x86._mm256_loadu_si256(
							cast(^x86.__m256i)&source.qh[group / 4 * 32],
						)
						if group % 4 >= 2 {
							low = x86._mm256_srli_epi16(low, 4)
						}
						high = x86._mm256_srl_epi16(
							high,
							x86._mm_cvtsi32_si128(i32(group % 4 * 2)),
						)
						words[lane] = x86._mm256_or_si256(
							x86._mm256_and_si256(low, mask),
							x86._mm256_slli_epi16(
								x86._mm256_and_si256(high, x86._mm256_set1_epi8(3)),
								4,
							),
						)
					}
					block.codes[group] = transpose_words(words)
				}
			} else {
				for pair in 0 ..< 4 {
					words: [8]x86.__m256i
					#unroll for lane in 0 ..< 8 {
						words[lane] = x86._mm256_loadu_si256(
							cast(^x86.__m256i)&sources[lane].qs[32 * pair],
						)
					}
					words = transpose_words(words)
					#unroll for part in 0 ..< 8 {
						low := x86._mm256_and_si256(words[part], mask)
						upper := x86._mm256_and_si256(x86._mm256_srli_epi16(words[part], 4), mask)
						when Weight == quant.Block_Q5_K {
							bit := x86._mm256_set1_epi8(16)
							low = x86._mm256_or_si256(
								low,
								x86._mm256_and_si256(x86._mm256_slli_epi16(high[part], 4), bit),
							)
							upper = x86._mm256_or_si256(
								upper,
								x86._mm256_and_si256(x86._mm256_slli_epi16(high[part], 3), bit),
							)
							high[part] = x86._mm256_srli_epi16(high[part], 2)
						}
						block.codes[2 * pair][part] = low
						block.codes[2 * pair + 1][part] = upper
					}
				}
			}
		}
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	packed_k_products :: #force_inline proc(
		block: ^Packed_K,
		acts: [^]quant.Block_Q8_K,
		stride, group, start: int,
		$Parts: int,
	) -> (
		products: [4]x86.__m256i,
	) {
		#unroll for part in 0 ..< Parts {
			codes := block.codes[group][start + part]
			#unroll for token in 0 ..< 4 {
				word := intrinsics.unaligned_load(
					cast(^i32)&acts[token * stride].qs[group * 32 + 4 * (start + part)],
				)
				pairs := x86._mm256_maddubs_epi16(codes, x86._mm256_set1_epi32(word))
				products[token] = x86._mm256_add_epi16(products[token], pairs)
			}
		}
		return
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	packed_k_tile :: proc(
		packed: []Packed_K,
		acts: [^]quant.Block_Q8_K,
		dst: []f32,
		rows: int,
		$Weight: typeid,
	) {
		acc, correction: [4]x86.__m256
		for &block, index in packed {
			sums: [4]x86.__m256i
			for group in 0 ..< 8 {
				Parts ::
					8 when Weight ==
					quant.Block_Q4_K else (2 when Weight == quant.Block_Q6_K else 4)
				#unroll for pass in 0 ..< (8 / Parts) {
					products := packed_k_products(
						&block,
						cast([^]quant.Block_Q8_K)&acts[index],
						len(packed),
						group,
						pass * Parts,
						Parts,
					)
					sub := group * 2 + pass / 2 when Weight == quant.Block_Q6_K else group
					factor := x86._mm256_loadu_si256(cast(^x86.__m256i)&block.scales[sub])
					#unroll for token in 0 ..< 4 {
						if Weight == quant.Block_Q6_K && pass % 2 == 0 {
							total := acts[index + token * len(packed)].bsums[sub]
							offset := x86._mm256_madd_epi16(factor, x86._mm256_set1_epi16(total))
							sums[token] = x86._mm256_sub_epi32(
								sums[token],
								x86._mm256_slli_epi32(offset, 4),
							)
						}
						sums[token] = x86._mm256_add_epi32(
							sums[token],
							x86._mm256_madd_epi16(products[token], factor),
						)
					}
				}
			}
			#unroll for token in 0 ..< 4 {
				act := &acts[index + token * len(packed)]
				scale := x86._mm256_set1_ps(act.d)
				products := x86._mm256_mul_ps(scale, transmute(x86.__m256)block.scale)
				acc[token] = x86._mm256_fmadd_ps(
					products,
					x86._mm256_cvtepi32_ps(sums[token]),
					acc[token],
				)
				when Weight != quant.Block_Q6_K {
					pairs := transmute([4]i32)q8_k_sub_sums(act)
					offset := x86._mm256_setzero_si256()
					#unroll for pair in 0 ..< 4 {
						minimum := x86._mm256_loadu_si256(cast(^x86.__m256i)&block.mins[pair])
						offset = x86._mm256_add_epi32(
							offset,
							x86._mm256_madd_epi16(minimum, x86._mm256_set1_epi32(pairs[pair])),
						)
					}
					bias := x86._mm256_mul_ps(scale, transmute(x86.__m256)block.minimum)
					correction[token] = x86._mm256_fmadd_ps(
						bias,
						x86._mm256_cvtepi32_ps(offset),
						correction[token],
					)
				}
			}
		}
		#unroll for token in 0 ..< 4 {
			acc[token] = x86._mm256_add_ps(acc[token], correction[token])
			x86._mm256_storeu_ps(&dst[token * rows], acc[token])
		}
	}

	@(private)
	packed_k_rows :: proc(
		job: ^Mat_Mul_Job,
		weight: Mat_Weight,
		dst: []f32,
		row: int,
		$Weight: typeid,
	) {
		buffer: [PACKED_K_BLOCKS]Packed_K = ---
		packed := buffer[:job.blocks_k]
		pack_k_rows(packed, cast([^]Weight)&weight.data[row * job.blocks_k * size_of(Weight)])
		for token := 0; token < job.n_tokens; token += 4 {
			first := min(token, job.n_tokens - 4)
			packed_k_tile(
				packed,
				cast([^]quant.Block_Q8_K)&job.q8_k[first * job.blocks_k],
				dst[first * weight.rows + row:],
				weight.rows,
				Weight,
			)
		}
	}
} else {
	@(private = "file")
	Packed_K_Unavailable :: struct {
		vectors: x86.__m256i,
		blocks:  quant.Block_Q8_K,
	}
}
