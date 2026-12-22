#+build amd64
package cpu

import "../quant"
import "base:intrinsics"
import "core:simd/x86"

when AVX2_KERNELS {
	@(private)
	PACKED_K_BLOCKS :: 32
	// Q8_0 blocks are 32 elements, so the same 8192-column ceiling gives 256
	// blocks per packed panel.
	@(private)
	PACKED_Q8_BLOCKS :: 256

	@(private = "file")
	Packed_K :: struct {
		codes:          [8][8]x86.__m256i,
		scales:         [16][8]i32,
		mins:           [8][8][2]i16,
		scale, minimum: [8]f32,
	}

	@(private = "file")
	Packed_Q8 :: struct {
		// codes[part] holds the 4-byte (part) slice of each of eight rows,
		// one row per 32-bit lane, as signed i8 weights.
		codes: [8]x86.__m256i,
		scale: [8]f32,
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
			when Weight == quant.Block_Q5_K || Weight == quant.Block_Q3_K {
				high: [8]x86.__m256i
			}
			for lane in 0 ..< 8 {
				source := &weights[lane * len(packed) + index]
				sources[lane] = source
				when Weight == quant.Block_Q5_K {
					high[lane] = x86._mm256_loadu_si256(cast(^x86.__m256i)&source.qh[0])
				} else when Weight == quant.Block_Q3_K {
					high[lane] = x86._mm256_loadu_si256(cast(^x86.__m256i)&source.hmask[0])
				}
				block.scale[lane] = quant.f16_to_f32(source.d)
				when Weight == quant.Block_Q6_K {
					for scale, group in source.scales {
						block.scales[group][lane] = i32(u32(u16(i16(scale))) * 0x10001)
					}
				} else when Weight == quant.Block_Q2_K {
					block.minimum[lane] = -quant.f16_to_f32(source.dmin)
					#unroll for sub in 0 ..< 16 {
						packed_scale := source.scales[sub]
						block.scales[sub][lane] = i32(packed_scale & 0x0f) * 0x10001
						block.mins[sub / 2][lane][sub % 2] = i16(packed_scale >> 4)
					}
				} else when Weight == quant.Block_Q3_K {
					#unroll for sub in 0 ..< 16 {
						low := (source.scales[sub % 8] >> u8(4 * (sub / 8))) & 15
						high_s := (source.scales[8 + sub % 4] >> u8(2 * (sub / 4))) & 3
						scale := i16(i32(low | (high_s << 4)) - 32)
						block.scales[sub][lane] = i32(u32(u16(scale)) * 0x10001)
					}
				} else when Weight == quant.Block_IQ4_XS {
					#unroll for group in 0 ..< 8 {
						low := (source.scales_l[group / 2] >> u8(4 * (group % 2))) & 0x0f
						high_s := u8((source.scales_h >> u16(2 * group)) & 0x03)
						scale := i16(i32(low | (high_s << 4)) - 32)
						block.scales[group][lane] = i32(u32(u16(scale)) * 0x10001)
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
			when Weight == quant.Block_Q5_K || Weight == quant.Block_Q3_K {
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
			} else when Weight == quant.Block_Q2_K {
				mask2 := x86._mm256_set1_epi8(3)
				for half in 0 ..< 2 {
					words: [8]x86.__m256i
					#unroll for lane in 0 ..< 8 {
						words[lane] = x86._mm256_loadu_si256(
							cast(^x86.__m256i)&sources[lane].qs[32 * half],
						)
					}
					words = transpose_words(words)
					#unroll for part in 0 ..< 8 {
						w := words[part]
						block.codes[half * 4 + 0][part] = x86._mm256_and_si256(w, mask2)
						block.codes[half * 4 + 1][part] = x86._mm256_and_si256(
							x86._mm256_srli_epi16(w, 2),
							mask2,
						)
						block.codes[half * 4 + 2][part] = x86._mm256_and_si256(
							x86._mm256_srli_epi16(w, 4),
							mask2,
						)
						block.codes[half * 4 + 3][part] = x86._mm256_and_si256(
							x86._mm256_srli_epi16(w, 6),
							mask2,
						)
					}
				}
			} else when Weight == quant.Block_Q3_K {
				mask2 := x86._mm256_set1_epi8(3)
				bit2 := x86._mm256_set1_epi8(4)
				for half in 0 ..< 2 {
					words: [8]x86.__m256i
					#unroll for lane in 0 ..< 8 {
						words[lane] = x86._mm256_loadu_si256(
							cast(^x86.__m256i)&sources[lane].qs[32 * half],
						)
					}
					words = transpose_words(words)
					#unroll for part in 0 ..< 8 {
						w := words[part]
						h := high[part]
						block.codes[half * 4 + 0][part] = x86._mm256_or_si256(
							x86._mm256_and_si256(w, mask2),
							x86._mm256_and_si256(x86._mm256_slli_epi16(h, 2), bit2),
						)
						block.codes[half * 4 + 1][part] = x86._mm256_or_si256(
							x86._mm256_and_si256(x86._mm256_srli_epi16(w, 2), mask2),
							x86._mm256_and_si256(x86._mm256_slli_epi16(h, 1), bit2),
						)
						block.codes[half * 4 + 2][part] = x86._mm256_or_si256(
							x86._mm256_and_si256(x86._mm256_srli_epi16(w, 4), mask2),
							x86._mm256_and_si256(h, bit2),
						)
						block.codes[half * 4 + 3][part] = x86._mm256_or_si256(
							x86._mm256_and_si256(x86._mm256_srli_epi16(w, 6), mask2),
							x86._mm256_and_si256(x86._mm256_srli_epi16(h, 1), bit2),
						)
						high[part] = x86._mm256_srli_epi16(h, 4)
					}
				}
			} else when Weight == quant.Block_IQ4_XS {
				lut := x86._mm256_broadcastsi128_si256(
					x86._mm_loadu_si128(cast(^x86.__m128i)&quant.KVALUES_IQ4NL[0]),
				)
				for pair in 0 ..< 4 {
					words: [8]x86.__m256i
					#unroll for lane in 0 ..< 8 {
						words[lane] = x86._mm256_loadu_si256(
							cast(^x86.__m256i)&sources[lane].qs[32 * pair],
						)
					}
					words = transpose_words(words)
					#unroll for part in 0 ..< 4 {
						low_word := words[part]
						high_word := words[part + 4]
						block.codes[2 * pair][part] = x86._mm256_shuffle_epi8(
							lut,
							x86._mm256_and_si256(low_word, mask),
						)
						block.codes[2 * pair][part + 4] = x86._mm256_shuffle_epi8(
							lut,
							x86._mm256_and_si256(x86._mm256_srli_epi16(low_word, 4), mask),
						)
						block.codes[2 * pair + 1][part] = x86._mm256_shuffle_epi8(
							lut,
							x86._mm256_and_si256(high_word, mask),
						)
						block.codes[2 * pair + 1][part + 4] = x86._mm256_shuffle_epi8(
							lut,
							x86._mm256_and_si256(x86._mm256_srli_epi16(high_word, 4), mask),
						)
					}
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

	@(private = "file")
	unpack_ptq1_0_trits :: proc(source: ^quant.Block_PTQ1_0, dst: ^[quant.QK_PTQ1]i8) {
		pow3 := [5]u8{1, 3, 9, 27, 81}
		o := 0
		#unroll for nn in 0 ..< 5 {
			pow := pow3[nn]
			for m in 0 ..< 16 {
				v := source.qs[m] * pow
				dst[o] = i8((u16(v) * 3) >> 8) - 1
				o += 1
			}
		}
		#unroll for nn in 0 ..< 5 {
			pow := pow3[nn]
			for m in 0 ..< 8 {
				v := source.qs[16 + m] * pow
				dst[o] = i8((u16(v) * 3) >> 8) - 1
				o += 1
			}
		}
		#unroll for nn in 0 ..< 4 {
			pow := pow3[nn]
			for h in 0 ..< 2 {
				v := source.qh[h] * pow
				dst[o] = i8((u16(v) * 3) >> 8) - 1
				o += 1
			}
		}
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	pack_q8_rows :: proc(packed: []Packed_Q8, weights: [^]$Weight) {
		when Weight == quant.Block_PTQ1_0 {
			n_blocks := len(packed) / 4
			trits: [8][quant.QK_PTQ1]i8 = ---
			for bi in 0 ..< n_blocks {
				scale: [8]f32
				for lane in 0 ..< 8 {
					source := &weights[lane * n_blocks + bi]
					unpack_ptq1_0_trits(source, &trits[lane])
					scale[lane] = quant.f16_to_f32(source.d)
				}
				#unroll for sub in 0 ..< 4 {
					words: [8]x86.__m256i
					#unroll for lane in 0 ..< 8 {
						words[lane] = x86._mm256_loadu_si256(
							cast(^x86.__m256i)&trits[lane][sub * 32],
						)
					}
					packed[bi * 4 + sub].codes = transpose_words(words)
					packed[bi * 4 + sub].scale = scale
				}
			}
		} else {
			when Weight == quant.Block_Q4_0 {
				m4 := x86._mm_set1_epi8(0x0f)
				eight := x86._mm_set1_epi8(8)
			} else when Weight == quant.Block_IQ4_NL {
				m4 := x86._mm_set1_epi8(0x0f)
				lut := x86._mm_loadu_si128(cast(^x86.__m128i)&quant.KVALUES_IQ4NL[0])
			}
			for &block, index in packed {
				words: [8]x86.__m256i
				scale: [8]f32
				for lane in 0 ..< 8 {
					source := &weights[lane * len(packed) + index]
					when Weight == quant.Block_Q8_0 {
						words[lane] = x86._mm256_loadu_si256(cast(^x86.__m256i)&source.qs[0])
					} else when Weight == quant.Block_Q4_0 {
						raw := x86._mm_loadu_si128(cast(^x86.__m128i)&source.qs[0])
						lo := x86._mm_sub_epi8(x86._mm_and_si128(raw, m4), eight)
						hi := x86._mm_sub_epi8(
							x86._mm_and_si128(x86._mm_srli_epi16(raw, 4), m4),
							eight,
						)
						words[lane] = x86._mm256_inserti128_si256(
							x86._mm256_castsi128_si256(lo),
							hi,
							1,
						)
					} else when Weight == quant.Block_IQ4_NL {
						raw := x86._mm_loadu_si128(cast(^x86.__m128i)&source.qs[0])
						lo := x86._mm_shuffle_epi8(lut, x86._mm_and_si128(raw, m4))
						hi := x86._mm_shuffle_epi8(
							lut,
							x86._mm_and_si128(x86._mm_srli_epi16(raw, 4), m4),
						)
						words[lane] = x86._mm256_inserti128_si256(
							x86._mm256_castsi128_si256(lo),
							hi,
							1,
						)
					}
					scale[lane] = quant.f16_to_f32(source.d)
				}
				block.codes = transpose_words(words)
				block.scale = scale
			}
		}
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	packed_store_tiles :: #force_inline proc(
		acc: [4]x86.__m256,
		dst: []f32,
		rows: int,
		fuse_swiglu: bool,
		skip: int,
	) {
		if !fuse_swiglu {
			#unroll for token in 0 ..< 4 {
				x86._mm256_storeu_ps(&dst[token * rows], acc[token])
			}
			return
		}
		#unroll for token in 0 ..< 4 {
			if token >= skip {
				g := x86._mm256_loadu_ps(&dst[token * rows])
				ga := transmute([8]f32)g
				ua := transmute([8]f32)acc[token]
				out: [8]f32
				#unroll for lane in 0 ..< 8 {
					out[lane] = silu(ga[lane]) * ua[lane]
				}
				x86._mm256_storeu_ps(&dst[token * rows], transmute(x86.__m256)out)
			}
		}
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	packed_q8_tile :: proc(
		packed: []Packed_Q8,
		acts: [^]quant.Block_Q8_0,
		dst: []f32,
		rows: int,
		fuse_swiglu := false,
		skip := 0,
	) {
		ones16 := x86._mm256_set1_epi16(1)
		acc: [4]x86.__m256
		zero := x86._mm256_setzero_ps()
		#unroll for token in 0 ..< 4 {
			acc[token] = zero
		}
		for &block, index in packed {
			sums: [4]x86.__m256i
			#unroll for token in 0 ..< 4 {
				sums[token] = x86._mm256_setzero_si256()
			}
			#unroll for part in 0 ..< 8 {
				codes := block.codes[part]
				abs_codes := x86._mm256_sign_epi8(codes, codes)
				#unroll for token in 0 ..< 4 {
					word := intrinsics.unaligned_load(
						cast(^i32)&acts[token * len(packed) + index].qs[part * 4],
					)
					signed_act := x86._mm256_sign_epi8(x86._mm256_set1_epi32(word), codes)
					pairs := x86._mm256_maddubs_epi16(abs_codes, signed_act)
					sums[token] = x86._mm256_add_epi32(
						sums[token],
						x86._mm256_madd_epi16(pairs, ones16),
					)
				}
			}
			scale_vec := x86._mm256_loadu_ps(&block.scale[0])
			#unroll for token in 0 ..< 4 {
				act := &acts[token * len(packed) + index]
				d := quant.f16_to_f32(act.d)
				scale := x86._mm256_mul_ps(scale_vec, x86._mm256_set1_ps(d))
				acc[token] = x86._mm256_fmadd_ps(
					scale,
					x86._mm256_cvtepi32_ps(sums[token]),
					acc[token],
				)
			}
		}
		packed_store_tiles(acc, dst, rows, fuse_swiglu, skip)
	}

	@(private)
	packed_q8_rows :: proc(
		job: ^Mat_Mul_Job,
		weight: Mat_Weight,
		dst: []f32,
		row: int,
		$Weight: typeid,
		fuse_swiglu := false,
	) {
		buffer: [PACKED_Q8_BLOCKS]Packed_Q8 = ---
		packed := buffer[:job.blocks_q8_0]
		blocks_w := job.blocks_q8_0 / 4 when Weight == quant.Block_PTQ1_0 else job.blocks_q8_0
		pack_q8_rows(packed, cast([^]Weight)&weight.data[row * blocks_w * size_of(Weight)])
		for token := 0; token < job.n_tokens; token += 4 {
			first := min(token, job.n_tokens - 4)
			packed_q8_tile(
				packed,
				cast([^]quant.Block_Q8_0)&job.q8_0[first * job.blocks_q8_0],
				dst[first * weight.rows + row:],
				weight.rows,
				fuse_swiglu,
				token - first,
			)
		}
	}

	@(private = "file", enable_target_feature = VEC_FEATURES)
	packed_k_products :: #force_inline proc(
		block: ^Packed_K,
		acts: [^]quant.Block_Q8_K,
		stride, group, start: int,
		$Parts: int,
		$Weight: typeid,
	) -> (
		products: [4]x86.__m256i,
	) {
		#unroll for part in 0 ..< Parts {
			codes := block.codes[group][start + part]
			when Weight == quant.Block_IQ4_XS {
				abs_codes := x86._mm256_sign_epi8(codes, codes)
			}
			#unroll for token in 0 ..< 4 {
				word := intrinsics.unaligned_load(
					cast(^i32)&acts[token * stride].qs[group * 32 + 4 * (start + part)],
				)
				when Weight == quant.Block_IQ4_XS {
					signed_act := x86._mm256_sign_epi8(x86._mm256_set1_epi32(word), codes)
					products[token] = x86._mm256_maddubs_epi16(abs_codes, signed_act)
				} else {
					pairs := x86._mm256_maddubs_epi16(codes, x86._mm256_set1_epi32(word))
					products[token] = x86._mm256_add_epi16(products[token], pairs)
				}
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
		fuse_swiglu := false,
		skip := 0,
	) {
		acc, correction: [4]x86.__m256
		for &block, index in packed {
			sums: [4]x86.__m256i
			for group in 0 ..< 8 {
				Parts ::
					8 when Weight ==
					quant.Block_Q4_K else (2 when Weight == quant.Block_Q6_K else (1 when Weight == quant.Block_IQ4_XS else 4))
				#unroll for pass in 0 ..< (8 / Parts) {
					products := packed_k_products(
						&block,
						cast([^]quant.Block_Q8_K)&acts[index],
						len(packed),
						group,
						pass * Parts,
						Parts,
						Weight,
					)
					sub :=
						group * 2 +
						pass / 2 when Weight ==
						quant.Block_Q6_K else (group * 2 + pass when Weight == quant.Block_Q2_K || Weight == quant.Block_Q3_K else group)
					factor := x86._mm256_loadu_si256(cast(^x86.__m256i)&block.scales[sub])
					#unroll for token in 0 ..< 4 {
						when Weight == quant.Block_Q6_K {
							if pass % 2 == 0 {
								total := acts[index + token * len(packed)].bsums[sub]
								offset := x86._mm256_madd_epi16(
									factor,
									x86._mm256_set1_epi16(total),
								)
								sums[token] = x86._mm256_sub_epi32(
									sums[token],
									x86._mm256_slli_epi32(offset, 4),
								)
							}
						} else when Weight == quant.Block_Q3_K {
							total := acts[index + token * len(packed)].bsums[sub]
							offset := x86._mm256_madd_epi16(factor, x86._mm256_set1_epi16(total))
							sums[token] = x86._mm256_sub_epi32(
								sums[token],
								x86._mm256_slli_epi32(offset, 1),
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
				when Weight == quant.Block_Q2_K {
					pairs := intrinsics.unaligned_load(cast(^[8]i32)&act.bsums[0])
					offset := x86._mm256_setzero_si256()
					#unroll for pair in 0 ..< 8 {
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
				} else when Weight == quant.Block_Q4_K || Weight == quant.Block_Q5_K {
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
			when Weight == quant.Block_Q2_K || Weight == quant.Block_Q4_K || Weight == quant.Block_Q5_K {
				acc[token] = x86._mm256_add_ps(acc[token], correction[token])
			}
		}
		packed_store_tiles(acc, dst, rows, fuse_swiglu, skip)
	}

	@(private)
	packed_k_rows :: proc(
		job: ^Mat_Mul_Job,
		weight: Mat_Weight,
		dst: []f32,
		row: int,
		$Weight: typeid,
		fuse_swiglu := false,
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
				fuse_swiglu,
				token - first,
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
