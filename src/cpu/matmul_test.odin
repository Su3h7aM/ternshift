package cpu

import "core:slice"
import "core:testing"
import "../quant"
import "../tensor"

@(test)
legacy_row_dot :: proc(t: ^testing.T) {
	small: [2]quant.Block_Q8_0
	large: [2]quant.Block_Q8_K
	for index in 0..<2 {
		small[index].d = quant.f32_to_f16(f32(index+1)*0.125)
		large[index].d = f32(index+1)*0.03125
		for &code, lane in large[index].qs {
			code = i8((lane*37+index*11)%256-128)
			large[index].bsums[lane/16] += i16(code)
		}
		copy(small[index].qs[:], large[index].qs[:])
	}
	formats := []tensor.DType{.Q4_0, .Q4_1, .Q5_0, .Q5_1, .Q8_1, .Q2_K, .Q3_K}
	for dtype in formats {
		cols := 2*tensor.dtype_block_elements(dtype)
		data := make([]u8, 2*tensor.dtype_block_bytes(dtype))
		defer delete(data)
		for &byte, index in data {
			byte = u8(0x30+index%13)
		}
		weights, acts: [2*quant.QK_K]f32
		embed_row(data, dtype, 0, cols, weights[:cols])
		if cols == 2*quant.QK8_0 {
			decode_blocks(slice.to_bytes(small[:]), acts[:cols], quant.dequantize_q8_0)
		} else {
			decode_blocks(slice.to_bytes(large[:]), acts[:cols], quant.dequantize_q8_k)
		}
		weight := Mat_Weight{data = data, dtype = dtype, rows = 1, cols = cols}
		got := row_dot(weight, len(data), 0, nil, large[:], small[:])
		if AVX2_KERNELS && (dtype == .Q2_K || dtype == .Q3_K) {
			want: f64
			for lane in 0..<cols {
				want += f64(weights[lane])*f64(acts[lane])
			}
			testing.expectf(t, abs(f64(got)-want) <= 1e-6*abs(want), "%v got %v want %v", dtype, got, want)
			continue
		}
		testing.expect_value(t, got, quant.vec_dot_f32_ref(weights[:cols], acts[:cols]))
	}
}

@(test)
packed_weight_rows :: proc(t: ^testing.T) {
	Fixture :: struct {
		dtype: tensor.DType,
		width, size, scale_offset, code_offset, lane: int,
		code: u8,
		expected: f32,
	}
	fixtures := []Fixture{
		{.Q1_0, 128, 18, 0, 17, 127, 128, 1},
		{.Q2_0, 64, 18, 0, 17, 63, 192, 2},
		{.TQ1_0, 256, 54, 52, 51, 255, 253, 1},
		{.TQ2_0, 256, 66, 64, 63, 255, 128, 1},
		{.MXFP4, 32, 17, 0, 16, 31, 0xf0, -6},
		{.NVFP4, 64, 36, 3, 35, 63, 0x70, 6},
		{.F8_E4M3, 1, 1, 0, 0, 0, 0xfe, -448},
		{.Q8_K, 256, 292, 0, 259, 255, 253, -3},
		{.Q8_1, 32, 36, 0, 35, 31, 2, 2},
	}
	scratch: Scratch
	testing.expect_value(t, scratch_init(&scratch, 512, 2), nil)
	defer scratch_destroy(&scratch)
	for fixture in fixtures {
		testing.expect(t, weight_dtype_supported(fixture.dtype))
		testing.expect_value(t, tensor.dtype_block_bytes(fixture.dtype), fixture.size)
		testing.expect_value(t, tensor.dtype_block_elements(fixture.dtype), fixture.width)
		cols := 256 + fixture.width
		row_size := cols/fixture.width*fixture.size
		data := make([]u8, 2*row_size)
		defer delete(data)
		block := data[len(data)-fixture.size:]
		#partial switch fixture.dtype {
		case .MXFP4: block[0] = 127
		case .NVFP4: block[3] = 56
		case .F8_E4M3:
		case .Q8_K: block[2], block[3] = 128, 63
		case: block[fixture.scale_offset+1] = 60
		}
		block[fixture.code_offset] = fixture.code
		values: [512]f32
		embed_row(data, fixture.dtype, 1, cols, values[:])
		testing.expect_value(t, values[256+fixture.lane], fixture.expected)
		acts: [1024]f32
		acts[256+fixture.lane] = 127
		acts[cols+256+fixture.lane] = -127
		weight := Mat_Weight{data = data, dtype = fixture.dtype, rows = 2, cols = cols}
		output: [4]f32
		testing.expect_value(t, mat_mul(output[:], weight, acts[:], 2, &scratch), .None)
		testing.expect_value(t, output[1], 127*fixture.expected)
		testing.expect_value(t, output[3], -127*fixture.expected)
	}
}

@(test)
iq2_xs_xxs_signed_grid_dot :: proc(t: ^testing.T) {
	when AVX2_KERNELS {
		xs: [3]quant.Block_IQ2_XS
		xxs: [3]quant.Block_IQ2_XXS
		acts: [3]quant.Block_Q8_K
		for &act, bi in acts {
			act.d = f32(bi+1)*0.03125
			for &value, channel in act.qs {
				value = i8((channel*37+bi*11)%256-128)
			}
			xs[bi].d = quant.f32_to_f16(f32(bi+1)*0.125)
			xxs[bi].d = xs[bi].d
		}
		for iteration in 0..<512 {
			for bi in 0..<len(acts) {
				for group in 0..<quant.QK_K/32 {
					indices: u32
					sign_scales := u32((iteration+group+bi)%16) << 28
					for part in 0..<4 {
						grid := (iteration+group*13+part*71+bi*29)%512
						sign := (iteration+group*17+part*31+bi*7)%128
						xs[bi].qs[group*4+part] = u16(grid | (sign << 9))
						indices |= u32(grid & 255) << u32(part*8)
						sign_scales |= u32(sign) << u32(part*7)
					}
					xs[bi].scales[group] = u8((iteration+group*41+bi*19)%256)
					xxs[bi].qs[group*4] = u16(indices & 0xffff)
					xxs[bi].qs[group*4+1] = u16(indices >> 16)
					xxs[bi].qs[group*4+2] = u16(sign_scales & 0xffff)
					xxs[bi].qs[group*4+3] = u16(sign_scales >> 16)
				}
			}
			testing.expect_value(t, dot_iq2_xs_q8_k_avx2(xs[:], acts[:]), dot_iq2_xs_q8_k(xs[:], acts[:]))
			testing.expect_value(t, dot_iq2_xs_q8_k_avx2(xxs[:], acts[:]), dot_iq2_xxs_q8_k(xxs[:], acts[:]))
		}
	}
}

@(test)
iq2_s_signed_grid_dot :: proc(t: ^testing.T) {
	when AVX2_KERNELS {
		blocks: [3]quant.Block_IQ2_S
		acts: [3]quant.Block_Q8_K
		for &block, index in blocks {
			block.d = quant.f32_to_f16(0.125*f32(index+1))
			acts[index].d = 0.03125
			for &value, channel in acts[index].qs {
				value = i8(channel-128)
			}
			for &value, group in block.qs {
				value = u8((group*37+index*13)%256)
			}
			for &value, group in block.qh {
				value = u8((group*73+index*47)%256)
			}
			for &value, group in block.scales {
				value = u8((group*41+index*19)%256)
			}
		}
		for mask in 0..<256 {
			for &block in blocks {
				for group in 0..<quant.QK_K/8 {
					block.qs[quant.QK_K/8+group] = u8((mask+group)%256)
				}
			}
			testing.expect_value(t, dot_iq2_s_q8_k_avx2(blocks[:], acts[:]), dot_iq2_s_q8_k(blocks[:], acts[:]))
		}
	}
}

@(test)
iq3_s_multi_activation_dot :: proc(t: ^testing.T) {
	when AVX2_KERNELS {
		weights: [4][3]quant.Block_IQ3_S
		activations: [8][3]quant.Block_Q8_K
		weight_ptrs: [4][^]quant.Block_IQ3_S
		act_ptrs: [8][^]quant.Block_Q8_K
		for &row, row_index in weights {
			weight_ptrs[row_index] = &row[0]
			for &block, block_index in row {
				block.d = quant.f32_to_f16(f32(row_index+block_index+1)*0.125)
				for &value, index in block.qs {
					value = u8((index*37+row_index*19+block_index)%256)
				}
				for &value, index in block.qh {
					value = u8((index*73+row_index*47+block_index)%256)
				}
				for &value, index in block.signs {
					value = u8((index*41+row_index*17+block_index)%256)
				}
				for &value, index in block.scales {
					value = u8((index*31+row_index*59+block_index)%256)
				}
			}
		}
		for &row, lane in activations {
			act_ptrs[lane] = &row[0]
			for &block, bi in row {
				block.d = f32(lane+bi+1)*0.03125
				for &value, index in block.qs {
					value = i8((index*37+lane*11+bi)%256-128)
				}
			}
		}
		out: [4][8]f32
		dot_iq3_s_multi_avx2(weight_ptrs, 3, act_ptrs, &out[0][0])
		for row in 0..<4 {
			for lane in 0..<8 {
				testing.expect_value(t, out[row][lane], dot_iq3_s_q8_k(weights[row][:], activations[lane][:]))
			}
		}
		for width in 2..=4 {
			if width == 3 {
				continue
			}
			result: [32]f32
			if width == 2 {
				dot_iq3_s_multi_avx2(weight_ptrs, 3, [2][^]quant.Block_Q8_K{act_ptrs[0], act_ptrs[1]}, &result[0])
			} else {
				dot_iq3_s_multi_avx2(weight_ptrs, 3, [4][^]quant.Block_Q8_K{act_ptrs[0], act_ptrs[1], act_ptrs[2], act_ptrs[3]}, &result[0])
			}
			for row in 0..<4 {
				for lane in 0..<width {
					testing.expect_value(t, result[row*width+lane], out[row][lane])
				}
			}
		}
	}
}

@(test)
iq3_s_signed_grid_dot :: proc(t: ^testing.T) {
	when AVX2_KERNELS {
		blocks: [2]quant.Block_IQ3_S
		acts: [2]quant.Block_Q8_K
		for &block, index in blocks {
			block.d = quant.f32_to_f16(0.125)
			acts[index].d = 0.03125
			for &value, channel in acts[index].qs {
				value = i8(channel-128)
			}
			for &value, group in block.qs {
				value = u8(group*37+index)
			}
			for &value, group in block.qh {
				value = u8(group*31+index)
			}
			for &value, group in block.scales {
				value = u8(group*41+index)
			}
		}
		for mask in 0 ..< 256 {
			for &block in blocks {
				for &value, group in block.signs {
					value = u8(mask+group)
				}
			}
			testing.expect_value(t, dot_iq3_s_q8_k_avx2(blocks[:], acts[:]), dot_iq3_s_q8_k(blocks[:], acts[:]))
		}
	}
}

@(test)
iq3_xxs_prepared_partial_tiles :: proc(t: ^testing.T) {
	Rows :: 7
	Tokens :: 17
	Cols :: 2*quant.QK_K
	blocks: [Rows*2]quant.Block_IQ3_XXS
	for &block, index in blocks {
		block.d = quant.f32_to_f16(f32(index+1)*0.03125)
		for &value, offset in block.qs {
			value = u8((index*71 + offset*37)%256)
		}
	}
	weight := Mat_Weight{slice.reinterpret([]u8, blocks[:]), .IQ3_XXS, Rows, Cols}
	weight_pair, reference := make_test_weight(.Q8_0, Rows, Cols)
	defer delete(weight_pair.data)
	defer delete(reference)
	scratch: Scratch
	testing.expect(t, scratch_init(&scratch, Cols, Tokens) == nil)
	defer scratch_destroy(&scratch)
	single: Scratch
	testing.expect_value(t, scratch_init(&single, Cols), nil)
	defer scratch_destroy(&single)
	input: [Tokens*Cols]f32
	fill_random(input[:], 197)
	testing.expect_value(t, mat_mul_prepare_rows(input[:], Tokens, Cols, weight.dtype, weight_pair.dtype, &scratch), .None)
	want_b: [Tokens*Rows]f32
	for token in 0..<Tokens {
		err := mat_vec(want_b[token*Rows:][:Rows], weight_pair, input[token*Cols:][:Cols], &single)
		testing.expect_value(t, err, .None)
	}
	for count in 1..=Tokens {
		output, output_a, output_b: [Tokens*Rows]f32
		input_rows := input[:count*Cols]
		mat_mul_prepared(output[:count*Rows], weight, input_rows, count, &scratch)
		mat_mul_pair_prepared(output_a[:count*Rows], output_b[:count*Rows], weight, weight_pair, input_rows, count, &scratch)
		for token in 0..<count {
			acts_k := scratch.q8_k[token*2:][:2]
			for row in 0..<Rows {
				want := dot_iq3_xxs_q8_k(blocks[row*2:][:2], acts_k)
				index := token*Rows+row
				testing.expectf(t, abs(output[index]-want) <= 2e-4 + 1e-6*abs(want), "got %v, want %v", output[index], want)
				testing.expect_value(t, output_a[index], output[index])
				testing.expect_value(t, output_b[index], want_b[index])
			}
		}
	}
}

@(test)
iq3_xxs_signed_grid_dot :: proc(t: ^testing.T) {
	when AVX2_KERNELS {
		blocks: [3]quant.Block_IQ3_XXS
		acts: [3]quant.Block_Q8_K
		for &act, bi in acts {
			act.d = f32(bi+1)*0.03125
			for &value, channel in act.qs {
				value = i8((channel*37+bi*11)%256 - 128)
			}
			blocks[bi].d = quant.f32_to_f16(f32(bi+1)*0.125)
		}
		// Edge case: extreme -128/+127 activations with all-zero and all-ones payloads.
		edge_acts: [2]quant.Block_Q8_K
		edge_blocks: [2]quant.Block_IQ3_XXS
		edge_acts[0].d = 0.0625
		edge_acts[1].d = -0.03125
		edge_blocks[0].d = quant.f32_to_f16(0.25)
		edge_blocks[1].d = quant.f32_to_f16(-0.125)
		for channel in 0..<quant.QK_K {
			edge_acts[0].qs[channel] = -128
			edge_acts[1].qs[channel] = 127 if channel%2 == 0 else -128
		}
		for i in 0..<len(edge_blocks[1].qs) {
			edge_blocks[1].qs[i] = 0xff
		}
		testing.expect_value(t, dot_iq3_xxs_q8_k_avx2(edge_blocks[:], edge_acts[:]), dot_iq3_xxs_q8_k(edge_blocks[:], edge_acts[:]))

		for iteration in 0..<256 {
			for bi in 0..<len(acts) {
				for group in 0..<quant.QK_K/32 {
					for part in 0..<8 {
						blocks[bi].qs[group*8+part] = u8((iteration+group*13+part*29+bi*7)%256)
					}
					aux32 := u32((iteration+group+bi)%16) << 28
					for part in 0..<4 {
						sign := u32((iteration+group*17+part*31+bi*5)%128)
						aux32 |= sign << u32(part*7)
					}
					sbase := quant.QK_K/4 + group*4
					blocks[bi].qs[sbase+0] = u8(aux32 & 0xff)
					blocks[bi].qs[sbase+1] = u8((aux32 >> 8) & 0xff)
					blocks[bi].qs[sbase+2] = u8((aux32 >> 16) & 0xff)
					blocks[bi].qs[sbase+3] = u8((aux32 >> 24) & 0xff)
				}
			}
			testing.expect_value(t, dot_iq3_xxs_q8_k_avx2(blocks[:], acts[:]), dot_iq3_xxs_q8_k(blocks[:], acts[:]))
		}
	}
}

@(test)
iq1_s_signed_grid_dot :: proc(t: ^testing.T) {
	when AVX2_KERNELS {
		// Edge case: -128 activations against -1/+1/0 grid entries and all delta/scale extremes.
		edge_blocks: [3]quant.Block_IQ1_S
		edge_acts: [3]quant.Block_Q8_K
		edge_acts[0].d = 0.0625
		edge_acts[1].d = -0.03125
		edge_acts[2].d = 0.125
		for i in 0..<quant.QK_K {
			edge_acts[0].qs[i] = -128
			edge_acts[1].qs[i] = 127 if (i & 1) == 0 else -128
			edge_acts[2].qs[i] = i8((i*29)%256 - 128)
		}
		edge_blocks[0].d = quant.f32_to_f16(0.25)
		edge_blocks[1].d = quant.f32_to_f16(-0.125)
		edge_blocks[2].d = quant.f32_to_f16(0.0)
		for i in 0..<len(edge_blocks[0].qh) {
			edge_blocks[0].qh[i] = 0xf000 // negative delta, scale 7, high index 0
			edge_blocks[1].qh[i] = 0x0fff // positive delta, scale 0, high index 7
			edge_blocks[2].qh[i] = u16(0x8000 | ((i & 7) << 12) | ((i*173) & 0x0fff))
		}
		for i in 0..<len(edge_blocks[1].qs) {
			edge_blocks[1].qs[i] = 0xff
			edge_blocks[2].qs[i] = u8((i*41 + 9) & 0xff)
		}
		testing.expect_value(t, dot_iq1_s_q8_k_avx2(edge_blocks[:], edge_acts[:]), dot_iq1_s_q8_k(edge_blocks[:], edge_acts[:]))

		// Sweep all 2048 IQ1S_GRID entries, delta combinations, and sub-scales.
		blocks: [3]quant.Block_IQ1_S
		acts: [3]quant.Block_Q8_K
		for &act, bi in acts {
			act.d = f32(bi+1)*0.03125
			for i in 0..<quant.QK_K {
				act.qs[i] = i8((i*37 + bi*53)%256 - 128)
			}
		}
		for iteration in 0..<64 {
			for bi in 0..<3 {
				blocks[bi].d = quant.f32_to_f16(f32((iteration%7)-3)*0.0625 + 0.03125*f32(bi+1))
				for group in 0..<8 {
					qh: u16
					for l in 0..<4 {
						idx := (iteration*32 + group*4 + l + bi*7) % 2048
						blocks[bi].qs[4*group+l] = u8(idx & 0xff)
						qh |= u16((idx >> 8) & 7) << u16(3*l)
					}
					sc := u16((iteration + group*5 + bi*3) % 8)
					qh |= sc << 12
					if ((iteration + group + bi) & 1) != 0 {
						qh |= 0x8000
					}
					blocks[bi].qh[group] = qh
				}
			}
			testing.expect_value(t, dot_iq1_s_q8_k_avx2(blocks[:], acts[:]), dot_iq1_s_q8_k(blocks[:], acts[:]))
		}
	}
}

@(test)
iq1_m_signed_grid_dot :: proc(t: ^testing.T) {
	when AVX2_KERNELS {
		pack_iq1_m_scales :: proc(d_val: f32, sub_scales: [16]u16) -> [8]u8 {
			d_u16 := quant.f32_to_f16(d_val)
			sc: [4]u16
			for k in 0..<4 {
				lo := (sub_scales[4*k+0] & 7) | ((sub_scales[4*k+1] & 7) << 3)
				hi := (sub_scales[4*k+2] & 7) | ((sub_scales[4*k+3] & 7) << 3)
				d_nib := (d_u16 >> u16(4*k)) & 0x000f
				sc[k] = lo | (hi << 6) | (d_nib << 12)
			}
			out: [8]u8
			for k in 0..<4 {
				out[2*k+0] = u8(sc[k] & 0xff)
				out[2*k+1] = u8(sc[k] >> 8)
			}
			return out
		}

		// Edge case: -128 activations against -1/+1/0 grid entries and all delta/scale extremes.
		edge_blocks: [3]quant.Block_IQ1_M
		edge_acts: [3]quant.Block_Q8_K
		edge_acts[0].d = 0.0625
		edge_acts[1].d = -0.03125
		edge_acts[2].d = 0.125
		for channel in 0..<quant.QK_K {
			edge_acts[0].qs[channel] = -128
			edge_acts[1].qs[channel] = 127
			edge_acts[2].qs[channel] = -128 if channel%3 == 0 else (127 if channel%3 == 1 else 0)
		}
		all_zero := [16]u16{}
		all_seven := [16]u16{7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7}
		alt_scales := [16]u16{0, 7, 1, 6, 2, 5, 3, 4, 7, 0, 6, 1, 5, 2, 4, 3}
		edge_blocks[0].scales = pack_iq1_m_scales(0.25, all_seven)
		edge_blocks[1].scales = pack_iq1_m_scales(-0.125, all_zero)
		edge_blocks[2].scales = pack_iq1_m_scales(0.0, alt_scales)
		for i in 0..<len(edge_blocks[0].qh) {
			edge_blocks[0].qh[i] = 0x88 // all negative deltas, high index 0 (grid 0 = all -1)
			edge_blocks[1].qh[i] = 0x77 // all positive deltas, max high index 7
			edge_blocks[2].qh[i] = 0x8f
		}
		for i in 0..<len(edge_blocks[1].qs) {
			edge_blocks[1].qs[i] = 0xff
		}
		testing.expect_value(t, dot_iq1_m_q8_k_avx2(edge_blocks[:], edge_acts[:]), dot_iq1_m_q8_k(edge_blocks[:], edge_acts[:]))

		// Sweep all 2048 IQ1S_GRID entries, delta combinations, and sub-scales.
		blocks: [3]quant.Block_IQ1_M
		acts: [3]quant.Block_Q8_K
		for &act, bi in acts {
			act.d = f32(bi+1)*0.03125
			for &value, channel in act.qs {
				value = i8((channel*37+bi*11)%256 - 128)
			}
		}
		for iteration in 0..<256 {
			for bi in 0..<len(acts) {
				for i in 0..<len(blocks[bi].qs) {
					blocks[bi].qs[i] = u8((iteration+i*17+bi*29)%256)
				}
				for i in 0..<len(blocks[bi].qh) {
					blocks[bi].qh[i] = u8((iteration*3+i*23+bi*41)%256)
				}
				sub: [16]u16
				for k in 0..<16 {
					sub[k] = u16((iteration+k*5+bi*3)%8)
				}
				d_val := f32((iteration%7)-3)*0.0625 + 0.03125*f32(bi+1)
				blocks[bi].scales = pack_iq1_m_scales(d_val, sub)
			}
			testing.expect_value(t, dot_iq1_m_q8_k_avx2(blocks[:], acts[:]), dot_iq1_m_q8_k(blocks[:], acts[:]))
		}
	}
}

@(test)
iq_lowbit_multi_activation_dot :: proc(t: ^testing.T) {
	when AVX2_KERNELS {
		activations: [8][3]quant.Block_Q8_K
		act_ptrs: [8][^]quant.Block_Q8_K
		for &row, lane in activations {
			act_ptrs[lane] = &row[0]
			for &block, bi in row {
				block.d = f32(u32(1) << u32(lane))*0.03125
				for &value, index in block.qs {
					value = i8((index*37+lane*11+bi*5)%256 - 128)
				}
			}
		}
		act2 := [2][^]quant.Block_Q8_K{act_ptrs[0], act_ptrs[1]}
		act4 := [4][^]quant.Block_Q8_K{act_ptrs[0], act_ptrs[1], act_ptrs[2], act_ptrs[3]}

		// IQ2_XXS
		{
			weights: [4][3]quant.Block_IQ2_XXS
			wptrs: [4][^]quant.Block_IQ2_XXS
			for &row, r in weights {
				wptrs[r] = &row[0]
				for &b, bi in row {
					b.d = quant.f32_to_f16(f32(r+bi+1)*0.125)
					for &v, i in b.qs {
						v = u16((i*257+r*131+bi*53)&0xffff)
					}
				}
			}
			out8: [4][8]f32
			out4: [4][4]f32
			out2: [4][2]f32
			dot_iq_multi_avx2(wptrs, 3, act_ptrs, &out8[0][0])
			dot_iq_multi_avx2(wptrs, 3, act4, &out4[0][0])
			dot_iq_multi_avx2(wptrs, 3, act2, &out2[0][0])
			for r in 0..<4 {
				for l in 0..<8 {
					want := dot_iq2_xxs_q8_k(weights[r][:], activations[l][:])
					testing.expect_value(t, out8[r][l], want)
					if l < 4 {
						testing.expect_value(t, out4[r][l], want)
					}
					if l < 2 {
						testing.expect_value(t, out2[r][l], want)
					}
				}
			}
		}

		// IQ2_XS
		{
			weights: [4][3]quant.Block_IQ2_XS
			wptrs: [4][^]quant.Block_IQ2_XS
			for &row, r in weights {
				wptrs[r] = &row[0]
				for &b, bi in row {
					b.d = quant.f32_to_f16(f32(r+bi+1)*0.125)
					for &v, i in b.qs {
						v = u16((i*311+r*97+bi*43)&0xffff)
					}
					for &v, i in b.scales {
						v = u8((i*41+r*19+bi*7)%256)
					}
				}
			}
			out8: [4][8]f32
			out4: [4][4]f32
			out2: [4][2]f32
			dot_iq_multi_avx2(wptrs, 3, act_ptrs, &out8[0][0])
			dot_iq_multi_avx2(wptrs, 3, act4, &out4[0][0])
			dot_iq_multi_avx2(wptrs, 3, act2, &out2[0][0])
			for r in 0..<4 {
				for l in 0..<8 {
					want := dot_iq2_xs_q8_k(weights[r][:], activations[l][:])
					testing.expect_value(t, out8[r][l], want)
					if l < 4 {
						testing.expect_value(t, out4[r][l], want)
					}
					if l < 2 {
						testing.expect_value(t, out2[r][l], want)
					}
				}
			}
		}

		// IQ2_S
		{
			weights: [4][3]quant.Block_IQ2_S
			wptrs: [4][^]quant.Block_IQ2_S
			for &row, r in weights {
				wptrs[r] = &row[0]
				for &b, bi in row {
					b.d = quant.f32_to_f16(f32(r+bi+1)*0.125)
					for &v, i in b.qs {
						v = u8((i*37+r*19+bi*13)%256)
					}
					for &v, i in b.qh {
						v = u8((i*73+r*47+bi*11)%256)
					}
					for &v, i in b.scales {
						v = u8((i*41+r*23+bi*5)%256)
					}
				}
			}
			out8: [4][8]f32
			out4: [4][4]f32
			out2: [4][2]f32
			dot_iq_multi_avx2(wptrs, 3, act_ptrs, &out8[0][0])
			dot_iq_multi_avx2(wptrs, 3, act4, &out4[0][0])
			dot_iq_multi_avx2(wptrs, 3, act2, &out2[0][0])
			for r in 0..<4 {
				for l in 0..<8 {
					want := dot_iq2_s_q8_k(weights[r][:], activations[l][:])
					testing.expect_value(t, out8[r][l], want)
					if l < 4 {
						testing.expect_value(t, out4[r][l], want)
					}
					if l < 2 {
						testing.expect_value(t, out2[r][l], want)
					}
				}
			}
		}

		// IQ3_XXS
		{
			weights: [4][3]quant.Block_IQ3_XXS
			wptrs: [4][^]quant.Block_IQ3_XXS
			for &row, r in weights {
				wptrs[r] = &row[0]
				for &b, bi in row {
					b.d = quant.f32_to_f16(f32(r+bi+1)*0.125)
					for &v, i in b.qs {
						v = u8((i*43+r*29+bi*17)%256)
					}
				}
			}
			out8: [4][8]f32
			out4: [4][4]f32
			out2: [4][2]f32
			dot_iq_multi_avx2(wptrs, 3, act_ptrs, &out8[0][0])
			dot_iq_multi_avx2(wptrs, 3, act4, &out4[0][0])
			dot_iq_multi_avx2(wptrs, 3, act2, &out2[0][0])
			for r in 0..<4 {
				for l in 0..<8 {
					want := dot_iq3_xxs_q8_k(weights[r][:], activations[l][:])
					testing.expect_value(t, out8[r][l], want)
					if l < 4 {
						testing.expect_value(t, out4[r][l], want)
					}
					if l < 2 {
						testing.expect_value(t, out2[r][l], want)
					}
				}
			}
		}

		// IQ1_S
		{
			weights: [4][3]quant.Block_IQ1_S
			wptrs: [4][^]quant.Block_IQ1_S
			for &row, r in weights {
				wptrs[r] = &row[0]
				for &b, bi in row {
					b.d = quant.f32_to_f16(0.02 + 0.01*f32(r+bi))
					for i in 0..<32 {
						b.qs[i] = u8((r*67 + bi*31 + i*37 + 13) & 0xff)
					}
					for i in 0..<8 {
						b.qh[i] = u16((r*251 + bi*97 + i*193 + 7) & 0xffff)
					}
				}
			}
			out8: [4][8]f32
			out4: [4][4]f32
			out2: [4][2]f32
			dot_iq1_s_multi_avx2(wptrs, 3, act_ptrs, &out8[0][0])
			dot_iq1_s_multi_avx2(wptrs, 3, act4, &out4[0][0])
			dot_iq1_s_multi_avx2(wptrs, 3, act2, &out2[0][0])
			for r in 0..<4 {
				for l in 0..<8 {
					want := dot_iq1_s_q8_k(weights[r][:], activations[l][:])
					testing.expect_value(t, out8[r][l], want)
					if l < 4 {
						testing.expect_value(t, out4[r][l], want)
					}
					if l < 2 {
						testing.expect_value(t, out2[r][l], want)
					}
				}
			}
		}

		// IQ1_M
		{
			weights: [4][3]quant.Block_IQ1_M
			wptrs: [4][^]quant.Block_IQ1_M
			for &row, r in weights {
				wptrs[r] = &row[0]
				for &b, bi in row {
					for &v, i in b.qs {
						v = u8((i*31+r*17+bi*13)%256)
					}
					for &v, i in b.qh {
						v = u8((i*53+r*23+bi*7)%256)
					}
					d_u16 := quant.f32_to_f16(f32(r+bi+1)*0.0625)
					for k in 0..<4 {
						word := u16(((r*13+bi*19+k*29)&0x0fff) | (int((d_u16>>u16(4*k))&0x000f) << 12))
						b.scales[2*k+0] = u8(word & 0xff)
						b.scales[2*k+1] = u8(word >> 8)
					}
				}
			}
			out8: [4][8]f32
			out4: [4][4]f32
			out2: [4][2]f32
			dot_iq1_m_multi_avx2(wptrs, 3, act_ptrs, &out8[0][0])
			dot_iq1_m_multi_avx2(wptrs, 3, act4, &out4[0][0])
			dot_iq1_m_multi_avx2(wptrs, 3, act2, &out2[0][0])
			for r in 0..<4 {
				for l in 0..<8 {
					want := dot_iq1_m_q8_k(weights[r][:], activations[l][:])
					testing.expect_value(t, out8[r][l], want)
					if l < 4 {
						testing.expect_value(t, out4[r][l], want)
					}
					if l < 2 {
						testing.expect_value(t, out2[r][l], want)
					}
				}
			}
		}
	}
}

// ---------------------------------------------------------------------------
// Deterministic weight builders for every supported dtype
// ---------------------------------------------------------------------------

@(private)
make_f32_weight :: proc(rows, cols: int) -> ([]u8, []f32) {
	values := make([]f32, rows*cols)
	defer delete(values)
	fill_random(values, 181)
	reference := make([]f32, rows*cols)
	copy(reference, values)
	return pack_bytes(values), reference
}

@(private)
make_f16_weight :: proc(rows, cols: int) -> ([]u8, []f32) {
	values := make([]f32, rows*cols)
	defer delete(values)
	fill_random(values, 191)
	units := make([]u16, rows*cols)
	defer delete(units)
	for value, i in values {
		units[i] = quant.f32_to_f16(value)
	}
	reference := make([]f32, rows*cols)
	quant.dequantize_row_f16(units, reference)
	return pack_bytes(units), reference
}

@(private)
make_bf16_weight :: proc(rows, cols: int) -> ([]u8, []f32) {
	values := make([]f32, rows*cols)
	defer delete(values)
	fill_random(values, 193)
	units := make([]u16, rows*cols)
	defer delete(units)
	for value, i in values {
		units[i] = quant.f32_to_bf16(value)
	}
	reference := make([]f32, rows*cols)
	quant.dequantize_row_bf16(units, reference)
	return pack_bytes(units), reference
}

@(private)
make_q8_0_weight :: proc(rows, cols: int) -> ([]u8, []f32) {
	blocks_per_row := cols/quant.QK8_0
	blocks := make([]quant.Block_Q8_0, rows*blocks_per_row)
	defer delete(blocks)
	for &block, i in blocks {
		block.d = quant.f32_to_f16(0.02)
		for j in 0..<quant.QK8_0 {
			block.qs[j] = i8(i32((i*31+j*17)%255) - 127)
		}
	}
	bytes := pack_bytes(blocks)
	reference := make([]f32, rows*cols)
	quant.dequantize_row_q8_0(slice.reinterpret([]quant.Block_Q8_0, bytes), reference)
	return bytes, reference
}

@(private)
make_q4_k_weight :: proc(rows, cols: int) -> ([]u8, []f32) {
	blocks_per_row := cols/quant.QK_K
	blocks := make([]quant.Block_Q4_K, rows*blocks_per_row)
	defer delete(blocks)
	for &block, i in blocks {
		block.d = quant.f32_to_f16(0.05)
		block.dmin = quant.f32_to_f16(0.01)
		for j in 0..<quant.K_SCALE_SIZE {
			block.scales[j] = u8((i*37+j*13)%256)
		}
		for j in 0..<quant.QK_K/2 {
			block.qs[j] = u8((i*53+j*29)%256)
		}
	}
	bytes := pack_bytes(blocks)
	reference := make([]f32, rows*cols)
	quant.dequantize_row_q4_k(slice.reinterpret([]quant.Block_Q4_K, bytes), reference)
	return bytes, reference
}

@(private)
make_q5_k_weight :: proc(rows, cols: int) -> ([]u8, []f32) {
	blocks_per_row := cols/quant.QK_K
	blocks := make([]quant.Block_Q5_K, rows*blocks_per_row)
	defer delete(blocks)
	for &block, i in blocks {
		block.d = quant.f32_to_f16(0.04)
		block.dmin = quant.f32_to_f16(0.008)
		for j in 0..<quant.K_SCALE_SIZE {
			block.scales[j] = u8((i*41+j*19)%256)
		}
		for j in 0..<quant.QK_K/8 {
			block.qh[j] = u8((i*61+j*7)%256)
		}
		for j in 0..<quant.QK_K/2 {
			block.qs[j] = u8((i*59+j*23)%256)
		}
	}
	bytes := pack_bytes(blocks)
	reference := make([]f32, rows*cols)
	quant.dequantize_row_q5_k(slice.reinterpret([]quant.Block_Q5_K, bytes), reference)
	return bytes, reference
}

@(private)
make_q6_k_weight :: proc(rows, cols: int) -> ([]u8, []f32) {
	blocks_per_row := cols/quant.QK_K
	blocks := make([]quant.Block_Q6_K, rows*blocks_per_row)
	defer delete(blocks)
	for &block, i in blocks {
		block.d = quant.f32_to_f16(0.03)
		for j in 0..<quant.QK_K/2 {
			block.ql[j] = u8((i*67+j*31)%256)
		}
		for j in 0..<quant.QK_K/4 {
			block.qh[j] = u8((i*71+j*37)%256)
		}
		for j in 0..<quant.QK_K/16 {
			block.scales[j] = i8(i32((i*7+j*11)%41) - 20)
		}
	}
	bytes := pack_bytes(blocks)
	reference := make([]f32, rows*cols)
	quant.dequantize_row_q6_k(slice.reinterpret([]quant.Block_Q6_K, bytes), reference)
	return bytes, reference
}

@(private)
make_iq4_xs_weight :: proc(rows, cols: int) -> ([]u8, []f32) {
	blocks_per_row := cols/quant.QK_K
	blocks := make([]quant.Block_IQ4_XS, rows*blocks_per_row)
	defer delete(blocks)
	for &block, i in blocks {
		block.d = quant.f32_to_f16(0.02)
		block.scales_h = u16((i*0x1234 + 0x4321) & 0xffff)
		for j in 0..<quant.QK_K/64 {
			block.scales_l[j] = u8((i*43+j*17)%256)
		}
		for j in 0..<quant.QK_K/2 {
			block.qs[j] = u8((i*73+j*41)%256)
		}
	}
	bytes := pack_bytes(blocks)
	reference := make([]f32, rows*cols)
	quant.dequantize_row_iq4_xs(slice.reinterpret([]quant.Block_IQ4_XS, bytes), reference)
	return bytes, reference
}

@(private)
make_iq4_nl_weight :: proc(rows, cols: int) -> ([]u8, []f32) {
	blocks_per_row := cols/quant.QK4_NL
	blocks := make([]quant.Block_IQ4_NL, rows*blocks_per_row)
	defer delete(blocks)
	for &block, i in blocks {
		block.d = quant.f32_to_f16(0.03)
		for j in 0..<quant.QK4_NL/2 {
			block.qs[j] = u8((i*79+j*47)%256)
		}
	}
	bytes := pack_bytes(blocks)
	reference := make([]f32, rows*cols)
	quant.dequantize_row_iq4_nl(slice.reinterpret([]quant.Block_IQ4_NL, bytes), reference)
	return bytes, reference
}

@(private)
make_iq_bytes_weight :: proc(dtype: tensor.DType, rows, cols: int) -> ([]u8, []f32) {
	row_bytes := tensor.dtype_byte_size(dtype, cols)
	block_bytes := tensor.dtype_block_bytes(dtype)
	n_blocks := (rows*cols)/quant.QK_K
	bytes := make([]u8, rows*row_bytes)
	for bi in 0..<n_blocks {
		base := bi*block_bytes
		if dtype == .IQ1_M {
			for j in 0..<32 {
				bytes[base+j] = u8((bi*31+j*37+13)%256)
			}
			for j in 0..<16 {
				bytes[base+32+j] = u8((bi*19+j*53+7)%256)
			}
			// Pack f16 scale d = 0.03125 (0x2800) into the top nibbles of the 4 u16 words.
			sc := [4]u16{
				u16((bi*17+0x0123)&0x0fff),
				u16((bi*23+0x0456)&0x0fff),
				u16(0x8000 | ((bi*29+0x0789)&0x0fff)),
				u16(0x2000 | ((bi*31+0x0abc)&0x0fff)),
			}
			for k in 0..<4 {
				bytes[base+48+2*k+0] = u8(sc[k] & 0xff)
				bytes[base+48+2*k+1] = u8(sc[k] >> 8)
			}
		} else {
			d := quant.f32_to_f16(0.02 + 0.005*f32(bi%5))
			bytes[base+0] = u8(d & 0xff)
			bytes[base+1] = u8(d >> 8)
			for j in 2..<block_bytes {
				bytes[base+j] = u8((bi*41+j*37+19)%256)
			}
		}
	}
	reference := make([]f32, rows*cols)
	#partial switch dtype {
	case .IQ2_XXS:
		quant.dequantize_row_iq2_xxs(slice.reinterpret([]quant.Block_IQ2_XXS, bytes), reference)
	case .IQ2_XS:
		quant.dequantize_row_iq2_xs(slice.reinterpret([]quant.Block_IQ2_XS, bytes), reference)
	case .IQ2_S:
		quant.dequantize_row_iq2_s(slice.reinterpret([]quant.Block_IQ2_S, bytes), reference)
	case .IQ3_XXS:
		quant.dequantize_row_iq3_xxs(slice.reinterpret([]quant.Block_IQ3_XXS, bytes), reference)
	case .IQ3_S:
		quant.dequantize_row_iq3_s(slice.reinterpret([]quant.Block_IQ3_S, bytes), reference)
	case .IQ1_S:
		quant.dequantize_row_iq1_s(slice.reinterpret([]quant.Block_IQ1_S, bytes), reference)
	case .IQ1_M:
		quant.dequantize_row_iq1_m(slice.reinterpret([]quant.Block_IQ1_M, bytes), reference)
	}
	return bytes, reference
}

@(private)
make_test_weight :: proc(dtype: tensor.DType, rows, cols: int) -> (Mat_Weight, []f32) {
	bytes: []u8
	reference: []f32
	#partial switch dtype {
	case .F32:
		bytes, reference = make_f32_weight(rows, cols)
	case .F16:
		bytes, reference = make_f16_weight(rows, cols)
	case .BF16:
		bytes, reference = make_bf16_weight(rows, cols)
	case .Q8_0:
		bytes, reference = make_q8_0_weight(rows, cols)
	case .Q4_K:
		bytes, reference = make_q4_k_weight(rows, cols)
	case .Q5_K:
		bytes, reference = make_q5_k_weight(rows, cols)
	case .Q6_K:
		bytes, reference = make_q6_k_weight(rows, cols)
	case .IQ4_XS:
		bytes, reference = make_iq4_xs_weight(rows, cols)
	case .IQ4_NL:
		bytes, reference = make_iq4_nl_weight(rows, cols)
	case .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S, .IQ1_S, .IQ1_M:
		bytes, reference = make_iq_bytes_weight(dtype, rows, cols)
	case .Q8_K, .I32, .U32:
		panic("no test weight builder for this dtype")
	}
	return Mat_Weight{data = bytes, dtype = dtype, rows = rows, cols = cols}, reference
}

// Dequantizes the activation encoding a given weight dtype consumes, so the
// oracle uses exactly the values the kernel sees.
@(private)
activation_reference :: proc(dtype: tensor.DType, x: []f32) -> []f32 {
	cols := len(x)
	kind, _ := activation_kind(dtype)
	switch kind {
	case .Q8_K:
		blocks := make([]quant.Block_Q8_K, cols/quant.QK_K)
		defer delete(blocks)
		quant.quantize_row_q8_k(x, blocks)
		reference := make([]f32, cols)
		quant.dequantize_row_q8_k(blocks, reference)
		return reference
	case .Q8_0:
		blocks := make([]quant.Block_Q8_0, cols/quant.QK8_0)
		defer delete(blocks)
		quant.quantize_row_q8_0(x, blocks)
		reference := make([]f32, cols)
		quant.dequantize_row_q8_0(blocks, reference)
		return reference
	case .None:
		reference := make([]f32, cols)
		copy(reference, x)
		return reference
	}
	return nil
}

@(private)
dot_reference :: proc(weights, acts: []f32) -> f32 {
	sum: f64
	for k in 0..<len(acts) {
		sum += f64(weights[k])*f64(acts[k])
	}
	return f32(sum)
}

// ---------------------------------------------------------------------------
// mat_vec / mat_mul / mat_vec_pair / embed_row
// ---------------------------------------------------------------------------

@(test)
mat_vec_matches_dequantized_reference_for_every_dtype :: proc(t: ^testing.T) {
	rows :: 5
	cols :: 512
	x := make([]f32, cols)
	defer delete(x)
	fill_random(x, 197)

	scratch: Scratch
	err := scratch_init(&scratch, cols, 1)
	testing.expect_value(t, err, nil)
	defer scratch_destroy(&scratch)

	got := make([]f32, rows)
	defer delete(got)
	want := make([]f32, rows)
	defer delete(want)

	for dtype in TEST_DTYPES {
		weight, reference := make_test_weight(dtype, rows, cols)
		acts := activation_reference(dtype, x)
		for n in 0..<rows {
			want[n] = dot_reference(reference[n*cols:(n+1)*cols], acts)
		}
		mat_vec(got, weight, x, &scratch)
		expect_close(t, got, want, 2e-3, tensor.dtype_name(dtype))
		delete(reference)
		delete(acts)
		delete(weight.data)
	}
}

@(test)
mat_mul_matches_row_by_row_mat_vec :: proc(t: ^testing.T) {
	rows :: 6
	cols :: 512
	max_tokens :: 9
	x := make([]f32, max_tokens*cols)
	defer delete(x)
	fill_random(x, 199)

	scratch: Scratch
	err := scratch_init(&scratch, cols, max_tokens)
	testing.expect_value(t, err, nil)
	defer scratch_destroy(&scratch)

	want := make([]f32, rows)
	defer delete(want)
	for dtype in TEST_DTYPES {
		weight, reference := make_test_weight(dtype, rows, cols)
		defer delete(reference)
		defer delete(weight.data)

		got := make([]f32, max_tokens*rows)
		defer delete(got)
		for n_tokens in 1..=max_tokens {
			mat_mul(got, weight, x, n_tokens, &scratch)
			for token in 0..<n_tokens {
				mat_vec(want, weight, x[token*cols:(token+1)*cols], &scratch)
				expect_exact(t, got[token*rows:(token+1)*rows], want, "mat_mul vs mat_vec row")
			}
		}
	}
}

@(test)
mat_mul_paired_maximum_codes_do_not_overflow :: proc(t: ^testing.T) {
	rows :: 16
	cols :: quant.QK_K
	tokens :: 129
	low: [rows]quant.Block_Q4_K
	high: [rows]quant.Block_Q5_K
	for row in 0..<rows {
		low[row].d = quant.f32_to_f16(1)
		high[row].d = low[row].d
		low[row].scales = {0 = 63}
		high[row].scales = low[row].scales
		for &value in low[row].qs {
			value = 255
		}
		high[row].qs = low[row].qs
		for &value in high[row].qh {
			value = 255
		}
	}
	weight := Mat_Weight{slice.reinterpret([]u8, low[:]), .Q4_K, rows, cols}
	pair := Mat_Weight{slice.reinterpret([]u8, high[:]), .Q5_K, rows, cols}
	scratch: Scratch
	testing.expect_value(t, scratch_init(&scratch, cols, tokens), nil)
	defer scratch_destroy(&scratch)
	input: [tokens*cols]f32
	for &block in scratch.q8_k[:tokens] {
		block.d = 1
		for &value in block.qs {
			value = -128
		}
		for &value in block.bsums {
			value = -2048
		}
	}
	first, second: [rows*tokens]f32
	mat_mul_pair_prepared(first[:], second[:], weight, pair, input[:], tokens, &scratch)
	for index in 0..<len(first) {
		testing.expect_value(t, first[index], -128*32*15*63)
		testing.expect_value(t, second[index], -128*32*31*63)
	}
}

@(test)
mat_mul_q6_k_signed_scales_at_panel_threshold :: proc(t: ^testing.T) {
	rows :: 8
	tokens :: 16
	blocks: [rows]quant.Block_Q6_K
	for &block, row in blocks {
		block.d = quant.f32_to_f16(1)
		for &scale, group in block.scales {
			scale = -128 if (group+row)%2 == 0 else 127
		}
		for &value in block.ql {
			value = 255
		}
		for &value in block.qh {
			value = 255
		}
	}
	scratch: Scratch
	testing.expect_value(t, scratch_init(&scratch, quant.QK_K, tokens), nil)
	defer scratch_destroy(&scratch)
	input: [tokens*quant.QK_K]f32
	for &value, index in input {
		value = 128 if index/16%2 == 0 else -64
	}
	weight := Mat_Weight{slice.reinterpret([]u8, blocks[:]), .Q6_K, rows, quant.QK_K}
	got: [rows*tokens]f32
	want: [rows]f32
	testing.expect_value(t, mat_mul(got[:], weight, input[:], tokens, &scratch), nil)
	testing.expect_value(t, mat_vec(want[:], weight, input[:quant.QK_K], &scratch), nil)
	for value, index in got {
		testing.expect_value(t, value, want[index%rows])
	}
}

@(test)
mat_mul_full_panel_and_tail_match_mat_vec :: proc(t: ^testing.T) {
	rows :: 136
	cols :: 512
	tokens :: 131
	input := make([]f32, tokens*cols)
	defer delete(input)
	fill_random(input, 221)
	output := make([]f32, tokens*rows)
	defer delete(output)
	expected: [rows]f32
	scratch: Scratch
	testing.expect_value(t, scratch_init(&scratch, cols, tokens), nil)
	defer scratch_destroy(&scratch)
	pool: tensor.Thread_Pool
	testing.expect_value(t, tensor.thread_pool_init(&pool, 3), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)
	formats := []tensor.DType{.Q4_K, .Q5_K, .Q6_K, .Q8_0}
	for dtype in formats {
		weight, reference := make_test_weight(dtype, rows, cols)
		defer delete(reference)
		defer delete(weight.data)
		testing.expect_value(t, mat_mul(output, weight, input, tokens, &scratch, &pool), nil)
		for token in 0..<tokens {
			testing.expect_value(t, mat_vec(expected[:], weight, input[token*cols:][:cols], &scratch), nil)
			expect_close(t, output[token*rows:][:rows], expected[:], 2e-4, tensor.dtype_name(dtype))
		}
	}
}

@(test)
mat_mul_threaded_matches_inline :: proc(t: ^testing.T) {
	rows :: 7
	cols :: 512
	n_tokens :: 9
	x := make([]f32, n_tokens*cols)
	defer delete(x)
	fill_random(x, 211)

	scratch: Scratch
	err := scratch_init(&scratch, cols, n_tokens)
	testing.expect_value(t, err, nil)
	defer scratch_destroy(&scratch)

	pool: tensor.Thread_Pool
	pool_err := tensor.thread_pool_init(&pool, 8)
	testing.expect_value(t, pool_err, tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)

	for dtype in TEST_DTYPES {
		weight, reference := make_test_weight(dtype, rows, cols)
		defer delete(reference)
		defer delete(weight.data)

		inline := make([]f32, n_tokens*rows)
		defer delete(inline)
		mat_mul(inline, weight, x, n_tokens, &scratch)

		threaded := make([]f32, n_tokens*rows)
		defer delete(threaded)
		mat_mul(threaded, weight, x, n_tokens, &scratch, &pool)

		expect_exact(t, threaded, inline, "threaded mat_mul")
	}
}

@(test)
mat_vec_pair_shares_one_quantized_input :: proc(t: ^testing.T) {
	rows :: 6
	cols :: 512
	x := make([]f32, cols)
	defer delete(x)
	fill_random(x, 223)

	scratch: Scratch
	err := scratch_init(&scratch, cols, 1)
	testing.expect_value(t, err, nil)
	defer scratch_destroy(&scratch)

	gate, gate_ref := make_test_weight(.Q4_K, rows, cols)
	defer delete(gate_ref)
	defer delete(gate.data)
	up, up_ref := make_test_weight(.Q8_0, rows, cols)
	defer delete(up_ref)
	defer delete(up.data)

	gate_out := make([]f32, rows)
	defer delete(gate_out)
	up_out := make([]f32, rows)
	defer delete(up_out)
	mat_vec_pair(gate_out, up_out, gate, up, x, &scratch)

	want_gate := make([]f32, rows)
	defer delete(want_gate)
	want_up := make([]f32, rows)
	defer delete(want_up)
	mat_vec(want_gate, gate, x, &scratch)
	mat_vec(want_up, up, x, &scratch)
	expect_exact(t, gate_out, want_gate, "mat_vec_pair gate")
	expect_exact(t, up_out, want_up, "mat_vec_pair up")
}

@(test)
mat_mul_pair_matches_separate :: proc(t: ^testing.T) {
	rows :: 7
	cols :: 512
	max_tokens :: 9
	x := make([]f32, max_tokens*cols)
	defer delete(x)
	fill_random(x, 224)
	scratch: Scratch
	testing.expect_value(t, scratch_init(&scratch, cols, max_tokens), nil)
	defer scratch_destroy(&scratch)
	gate, gate_ref := make_test_weight(.Q4_K, rows, cols)
	defer delete(gate_ref)
	defer delete(gate.data)
	up, up_ref := make_test_weight(.Q8_0, rows, cols)
	defer delete(up_ref)
	defer delete(up.data)
	gate_out := make([]f32, max_tokens*rows)
	defer delete(gate_out)
	up_out := make([]f32, max_tokens*rows)
	defer delete(up_out)
	want_gate := make([]f32, max_tokens*rows)
	defer delete(want_gate)
	want_up := make([]f32, max_tokens*rows)
	defer delete(want_up)
	for tokens in 2..=max_tokens {
		mat_mul(want_gate, gate, x, tokens, &scratch)
		mat_mul(want_up, up, x, tokens, &scratch)
		testing.expect_value(t, mat_mul_prepare_rows(x, tokens, cols, gate.dtype, up.dtype, &scratch), Matmul_Error.None)
		mat_mul_pair_prepared(gate_out, up_out, gate, up, x, tokens, &scratch)
		expect_exact(t, gate_out[:tokens*rows], want_gate[:tokens*rows], "paired gate")
		expect_exact(t, up_out[:tokens*rows], want_up[:tokens*rows], "paired up")
	}
}

@(test)
mat_mul_mixed_iq_pair_threaded_ragged_tokens :: proc(t: ^testing.T) {
	rows :: 173
	cols :: 4*quant.QK_K
	max_tokens :: 17
	input: [max_tokens*cols]f32
	fill_random(input[:], 225)

	scratch: Scratch
	if !testing.expect_value(t, scratch_init(&scratch, cols, max_tokens), nil) {
		return
	}
	defer scratch_destroy(&scratch)
	pool: tensor.Thread_Pool
	if !testing.expect_value(t, tensor.thread_pool_init(&pool, 2), tensor.Pool_Error.None) {
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	gate, gate_ref := make_test_weight(.IQ3_S, rows, cols)
	defer delete(gate_ref)
	defer delete(gate.data)
	up, up_ref := make_test_weight(.IQ2_S, rows, cols)
	defer delete(up_ref)
	defer delete(up.data)
	want_gate, want_up: [max_tokens*rows]f32
	for token in 0..<max_tokens {
		acts := activation_reference(gate.dtype, input[token*cols:][:cols])
		defer delete(acts)
		for row in 0..<rows {
			want_gate[token*rows+row] = dot_reference(gate_ref[row*cols:][:cols], acts)
			want_up[token*rows+row] = dot_reference(up_ref[row*cols:][:cols], acts)
		}
	}

	row_tiles := (rows + MAT_ROWS_PER_TILE-1)/MAT_ROWS_PER_TILE
	for tokens in ([3]int{9, 11, max_tokens}) {
		token_tiles := (tokens + MAT_TOKENS_PER_TILE-1)/MAT_TOKENS_PER_TILE
		streamed := (len(gate.data) + len(up.data))*token_tiles
		if !testing.expect(t, pool_can_parallelize(&pool, row_tiles*token_tiles, streamed)) {
			return
		}
		x := input[:tokens*cols]
		if !testing.expect_value(t, mat_mul_prepare_rows(x, tokens, cols, gate.dtype, up.dtype, &scratch), Matmul_Error.None) {
			return
		}
		got_gate, got_up: [max_tokens*rows]f32
		mat_mul_pair_prepared(got_gate[:tokens*rows], got_up[:tokens*rows], gate, up, x, tokens, &scratch, &pool)
		expect_close(t, got_gate[:tokens*rows], want_gate[:tokens*rows], 2e-4, "threaded IQ3_S")
		expect_close(t, got_up[:tokens*rows], want_up[:tokens*rows], 2e-4, "threaded IQ2_S")
	}
}

@(test)
embed_row_dequantizes_every_dtype :: proc(t: ^testing.T) {
	rows :: 4
	cols :: 512
	dst := make([]f32, cols)
	defer delete(dst)
	for dtype in TEST_DTYPES {
		weight, reference := make_test_weight(dtype, rows, cols)
		defer delete(reference)
		defer delete(weight.data)
		for row in 0..<rows {
			embed_row(weight.data, dtype, row, cols, dst)
			expect_exact(
				t,
				dst,
				reference[row*cols:(row+1)*cols],
				"embed_row",
			)
		}
	}
}

// A weight dtype the kernels cannot read must come back as an error, not an
// abort, and must leave the destination alone.
@(test)
unsupported_weight_dtype_returns_an_error :: proc(t: ^testing.T) {
	rows :: 4
	cols :: 256
	x := make([]f32, cols)
	defer delete(x)
	fill_random(x, 227)

	scratch: Scratch
	err := scratch_init(&scratch, cols, 1)
	testing.expect_value(t, err, nil)
	defer scratch_destroy(&scratch)

	row_bytes := tensor.dtype_byte_size(.I32, cols)
	data := make([]u8, rows*row_bytes)
	defer delete(data)

	dst := make([]f32, rows)
	defer delete(dst)

	for dtype in ([]tensor.DType{.I32, .U32}) {
		weight := Mat_Weight{data = data, dtype = dtype, rows = rows, cols = cols}
		for i in 0..<rows {
			dst[i] = 7
		}

		testing.expect_value(t, mat_vec(dst, weight, x, &scratch), Matmul_Error.Unsupported_Dtype)
		testing.expect_value(t, mat_mul(dst, weight, x, 1, &scratch), Matmul_Error.Unsupported_Dtype)
		testing.expect_value(
			t,
			mat_vec_pair(dst, dst, weight, weight, x, &scratch),
			Matmul_Error.Unsupported_Dtype,
		)
		for i in 0..<rows {
			testing.expect_value(t, dst[i], f32(7))
		}
	}

	supported := Mat_Weight{data = data, dtype = .F32, rows = rows, cols = cols}
	testing.expect_value(t, mat_vec(dst, supported, x, &scratch), Matmul_Error.None)
}

@(test)
packed_k_and_q8_expanded_formats_match_row_dot :: proc(t: ^testing.T) {
	rows :: 16
	cols :: 512
	max_tokens :: 64
	make_bytes_weight :: proc(dtype: tensor.DType, rows, cols: int) -> Mat_Weight {
		row_bytes := tensor.dtype_byte_size(dtype, cols)
		block_bytes := tensor.dtype_block_bytes(dtype)
		n_blocks := (rows*cols)/tensor.dtype_block_elements(dtype)
		data := make([]u8, rows*row_bytes)
		for bi in 0..<n_blocks {
			base := bi*block_bytes
			for j in 0..<block_bytes {
				data[base+j] = u8((bi*73 + j*41 + 19) % 256)
			}
			d := quant.f32_to_f16(0.015 + 0.004*f32(bi%7))
			d_off := 0
			#partial switch dtype {
			case .Q2_K:
				d_off = 80
				dmin := quant.f32_to_f16(0.01 + 0.003*f32(bi%5))
				data[base+82] = u8(dmin & 0xff)
				data[base+83] = u8(dmin >> 8)
			case .Q3_K:
				d_off = 108
			case .PTQ1_0:
				d_off = 26
			}
			data[base+d_off] = u8(d & 0xff)
			data[base+d_off+1] = u8(d >> 8)
		}
		return Mat_Weight{data = data, dtype = dtype, rows = rows, cols = cols}
	}

	input := make([]f32, max_tokens*cols)
	defer delete(input)
	fill_random(input, 313)

	scratch: Scratch
	testing.expect_value(t, scratch_init(&scratch, cols, max_tokens), nil)
	defer scratch_destroy(&scratch)

	output := make([]f32, max_tokens*rows)
	defer delete(output)
	output_pair := make([]f32, max_tokens*rows)
	defer delete(output_pair)

	formats := []tensor.DType{.Q2_K, .Q3_K, .IQ4_XS, .Q4_0, .IQ4_NL, .PTQ1_0}
	weights: [6]Mat_Weight
	for dtype, i in formats {
		weights[i] = make_bytes_weight(dtype, rows, cols)
	}
	defer {
		for w in weights {
			delete(w.data)
		}
	}

	for tokens in ([3]int{16, 20, 64}) {
		x := input[:tokens*cols]
		for weight in weights {
			testing.expect_value(t, mat_mul(output[:tokens*rows], weight, x, tokens, &scratch), .None)
			row_bytes := weight_row_bytes(weight)
			for token in 0..<tokens {
				act := x[token*cols:][:cols]
				q8_k := scratch.q8_k[token*2:][:2]
				q8_0 := scratch.q8_0[token*16:][:16]
				for row in 0..<rows {
					want := row_dot(weight, row_bytes, row, act, q8_k, q8_0)
					got := output[token*rows+row]
					tol := f32(2e-4 + 1e-5*abs(want))
					testing.expectf(
						t,
						abs(got-want) <= tol,
						"%v tokens=%d row=%d tok=%d got=%v want=%v",
						weight.dtype, tokens, row, token, got, want,
					)
				}
			}
		}
		// Verify paired dst_pair != nil for Packed_Q8 formats (mixed dtypes).
		pairs := [][2]Mat_Weight{
			{weights[3], weights[4]}, // Q4_0 + IQ4_NL
			{weights[4], weights[5]}, // IQ4_NL + PTQ1_0
			{weights[0], weights[2]}, // Q2_K + IQ4_XS
		}
		for pair in pairs {
			wa, wb := pair[0], pair[1]
			testing.expect_value(t, mat_mul_prepare_rows(x, tokens, cols, wa.dtype, wb.dtype, &scratch), .None)
			mat_mul_pair_prepared(output[:tokens*rows], output_pair[:tokens*rows], wa, wb, x, tokens, &scratch)
			rb_a, rb_b := weight_row_bytes(wa), weight_row_bytes(wb)
			for token in 0..<tokens {
				act := x[token*cols:][:cols]
				q8_k := scratch.q8_k[token*2:][:2]
				q8_0 := scratch.q8_0[token*16:][:16]
				for row in 0..<rows {
					want_a := row_dot(wa, rb_a, row, act, q8_k, q8_0)
					want_b := row_dot(wb, rb_b, row, act, q8_k, q8_0)
					got_a := output[token*rows+row]
					got_b := output_pair[token*rows+row]
					testing.expectf(t, abs(got_a-want_a) <= 2e-4 + 1e-5*abs(want_a), "pair %v got=%v want=%v", wa.dtype, got_a, want_a)
					testing.expectf(t, abs(got_b-want_b) <= 2e-4 + 1e-5*abs(want_b), "pair %v got=%v want=%v", wb.dtype, got_b, want_b)
				}
			}
		}
	}
}

@(test)
ptq1_lanes_and_fused_swiglu_parity :: proc(t: ^testing.T) {
	rows :: 16
	cols :: 256
	max_tokens :: 17
	n_blocks :: cols / quant.QK_PTQ1
	x := make([]f32, max_tokens*cols)
	defer delete(x)
	fill_random(x, 229)

	scratch: Scratch
	testing.expect_value(t, scratch_init(&scratch, cols, max_tokens), nil)
	defer scratch_destroy(&scratch)

	p0_blocks := make([]quant.Block_PTQ1_0, rows*n_blocks)
	defer delete(p0_blocks)
	ps_blocks := make([]quant.Block_PTQ1_S, rows*n_blocks)
	defer delete(ps_blocks)
	for i in 0..<rows*n_blocks {
		d := quant.f32_to_f16(f32(i%5 + 1) * 0.125)
		qs: [24]u8
		for j in 0..<24 {
			qs[j] = u8((i*37 + j*53 + 11) % 243)
		}
		qh := [2]u8{u8((i*19 + 7) % 81), u8((i*29 + 13) % 81)}
		st: [8]u8
		for j in 0..<8 {
			st[j] = u8((i*41 + j*73 + 5) & 0xff)
		}
		p0_blocks[i] = {d = d, qs = qs, qh = qh}
		ps_blocks[i] = {d = d, qs = qs, qh = qh, st = st}
	}
	w_p0 := Mat_Weight{data = slice.reinterpret([]u8, p0_blocks), dtype = .PTQ1_0, rows = rows, cols = cols}
	w_ps := Mat_Weight{data = slice.reinterpret([]u8, ps_blocks), dtype = .PTQ1_S, rows = rows, cols = cols}

	// 1. Multi-token PTQ1_0 and PTQ1_S (TL = 1, 2, 4, 8) match mat_vec exactly.
	for w in ([2]Mat_Weight{w_p0, w_ps}) {
		got := make([]f32, max_tokens*rows)
		defer delete(got)
		want := make([]f32, rows)
		defer delete(want)
		for tokens in ([]int{1, 2, 3, 4, 7, 8, 9}) {
			testing.expect_value(t, mat_mul(got[:tokens*rows], w, x[:tokens*cols], tokens, &scratch), Matmul_Error.None)
			for tok in 0..<tokens {
				testing.expect_value(t, mat_vec(want, w, x[tok*cols:][:cols], &scratch), Matmul_Error.None)
				expect_exact(t, got[tok*rows:][:rows], want, tensor.dtype_name(w.dtype))
			}
		}
	}

	// 2. Fused gate+up+SwiGLU matches mat_mul_pair_prepared + swiglu across
	// packed_k (overlapping tail n_tokens=17), packed_q8 (n_tokens=17), and
	// mat_mul_tiles (PTQ1_0/PTQ1_S, n_tokens=5).
	Case :: struct {
		g, u:   Mat_Weight,
		tokens: int,
	}
	g_k, g_k_ref := make_test_weight(.Q4_K, rows, cols)
	defer delete(g_k_ref)
	defer delete(g_k.data)
	u_k, u_k_ref := make_test_weight(.Q5_K, rows, cols)
	defer delete(u_k_ref)
	defer delete(u_k.data)
	g_q8, g_q8_ref := make_test_weight(.Q8_0, rows, cols)
	defer delete(g_q8_ref)
	defer delete(g_q8.data)
	u_q8, u_q8_ref := make_test_weight(.Q8_0, rows, cols)
	defer delete(u_q8_ref)
	defer delete(u_q8.data)

	cases := [3]Case{
		{g_k, u_k, 17},
		{g_q8, u_q8, 17},
		{w_p0, w_ps, 5},
	}
	for c in cases {
		gate_buf := make([]f32, c.tokens*rows)
		defer delete(gate_buf)
		up_buf := make([]f32, c.tokens*rows)
		defer delete(up_buf)
		want := make([]f32, c.tokens*rows)
		defer delete(want)
		got := make([]f32, c.tokens*rows)
		defer delete(got)
		testing.expect_value(t, mat_mul_prepare_rows(x[:c.tokens*cols], c.tokens, cols, c.g.dtype, c.u.dtype, &scratch), Matmul_Error.None)
		mat_mul_pair_prepared(gate_buf, up_buf, c.g, c.u, x[:c.tokens*cols], c.tokens, &scratch)
		swiglu(want, gate_buf, up_buf)
		mat_mul_swiglu_prepared(got, c.g, c.u, x[:c.tokens*cols], c.tokens, &scratch)
		expect_exact(t, got, want, "mat_mul_swiglu_prepared")

		// Single-token fused path.
		mat_vec_pair_prepared(gate_buf[:rows], up_buf[:rows], c.g, c.u, x[:cols], &scratch)
		swiglu(want[:rows], gate_buf[:rows], up_buf[:rows])
		mat_vec_swiglu_prepared(got[:rows], c.g, c.u, x[:cols], &scratch)
		expect_exact(t, got[:rows], want[:rows], "mat_vec_swiglu_prepared")
	}
}

@(test)
avx2_decode_edge_and_parity :: proc(t: ^testing.T) {
	when AVX2_KERNELS {
		// Edge activations include -128 across every lane and mixed patterns.
		for nb in ([]int{1, 2, 3, 4, 5}) {
			// Q4_0 and Q4_1 (tests both paired 256-bit path and odd-block tail)
			acts := make([]quant.Block_Q8_0, nb)
			defer delete(acts)
			for &a, bi in acts {
				a.d = quant.f32_to_f16(f32(bi+1)*0.03125)
				for &q, j in a.qs {
					switch bi % 3 {
					case 0: q = -128
					case 1: q = 127 if (j & 1) == 0 else -128
					case:   q = i8((j*37 + bi*11)%256 - 128)
					}
				}
			}

			// Q4_0
			{
				w := make([]quant.Block_Q4_0, 4*nb)
				defer delete(w)
				for &b, i in w {
					b.d = quant.f32_to_f16(f32((i%5)+1)*0.0625)
					for &q, j in b.qs {
						q = u8((i*29 + j*17) & 0xff)
					}
				}
				wptrs := [4][^]quant.Block_Q4_0{&w[0], &w[nb], &w[2*nb], &w[3*nb]}
				act1 := [1][^]quant.Block_Q8_0{raw_data(acts)}
				act2 := [2][^]quant.Block_Q8_0{raw_data(acts), raw_data(acts)}
				act4 := [4][^]quant.Block_Q8_0{raw_data(acts), raw_data(acts), raw_data(acts), raw_data(acts)}
				act8 := [8][^]quant.Block_Q8_0{raw_data(acts), raw_data(acts), raw_data(acts), raw_data(acts), raw_data(acts), raw_data(acts), raw_data(acts), raw_data(acts)}
				out1: [4]f32
				out2: [8]f32
				out4: [16]f32
				out8: [32]f32
				dot_q4_0_avx2(wptrs, nb, act1, &out1[0])
				dot_q4_0_avx2(wptrs, nb, act2, &out2[0])
				dot_q4_0_avx2(wptrs, nb, act4, &out4[0])
				dot_q4_0_avx2(wptrs, nb, act8, &out8[0])
				for r in 0..<4 {
					want := f64(0)
					for bi in 0..<nb {
						vals := quant.dequantize_q4_0(w[r*nb+bi])
						yd := f64(quant.f16_to_f32(acts[bi].d))
						for j in 0..<quant.QK8_0 {
							want += f64(vals[j])*yd*f64(acts[bi].qs[j])
						}
					}
					testing.expectf(t, abs(f64(out1[r])-want) <= 1e-4 + 1e-5*abs(want), "Q4_0 TL=1 nb=%d r=%d got=%v want=%v", nb, r, out1[r], want)
					testing.expectf(t, abs(f64(out2[r*2])-want) <= 1e-4 + 1e-5*abs(want), "Q4_0 TL=2 nb=%d r=%d got=%v want=%v", nb, r, out2[r*2], want)
					testing.expectf(t, abs(f64(out4[r*4])-want) <= 1e-4 + 1e-5*abs(want), "Q4_0 TL=4 nb=%d r=%d got=%v want=%v", nb, r, out4[r*4], want)
					for l in 0..<8 { testing.expect_value(t, out8[r*8+l], out1[r]) }
				}
			}

			// Q4_1
			{
				w := make([]quant.Block_Q4_1, 4*nb)
				defer delete(w)
				for &b, i in w {
					b.d = quant.f32_to_f16(f32((i%5)+1)*0.0625)
					b.m = quant.f32_to_f16(f32((i%7)-3)*0.03125)
					for &q, j in b.qs {
						q = u8((i*31 + j*19) & 0xff)
					}
				}
				wptrs := [4][^]quant.Block_Q4_1{&w[0], &w[nb], &w[2*nb], &w[3*nb]}
				act1 := [1][^]quant.Block_Q8_0{raw_data(acts)}
				act2 := [2][^]quant.Block_Q8_0{raw_data(acts), raw_data(acts)}
				act4 := [4][^]quant.Block_Q8_0{raw_data(acts), raw_data(acts), raw_data(acts), raw_data(acts)}
				act8 := [8][^]quant.Block_Q8_0{raw_data(acts), raw_data(acts), raw_data(acts), raw_data(acts), raw_data(acts), raw_data(acts), raw_data(acts), raw_data(acts)}
				out1: [4]f32
				out2: [8]f32
				out4: [16]f32
				out8: [32]f32
				dot_q4_1_avx2(wptrs, nb, act1, &out1[0])
				dot_q4_1_avx2(wptrs, nb, act2, &out2[0])
				dot_q4_1_avx2(wptrs, nb, act4, &out4[0])
				dot_q4_1_avx2(wptrs, nb, act8, &out8[0])
				for r in 0..<4 {
					want := f64(0)
					for bi in 0..<nb {
						vals := quant.dequantize_q4_1(w[r*nb+bi])
						yd := f64(quant.f16_to_f32(acts[bi].d))
						for j in 0..<quant.QK8_0 {
							want += f64(vals[j])*yd*f64(acts[bi].qs[j])
						}
					}
					testing.expectf(t, abs(f64(out1[r])-want) <= 1e-4 + 1e-5*abs(want), "Q4_1 TL=1 nb=%d r=%d got=%v want=%v", nb, r, out1[r], want)
					testing.expectf(t, abs(f64(out2[r*2])-want) <= 1e-4 + 1e-5*abs(want), "Q4_1 TL=2 nb=%d r=%d got=%v want=%v", nb, r, out2[r*2], want)
					testing.expectf(t, abs(f64(out4[r*4])-want) <= 1e-4 + 1e-5*abs(want), "Q4_1 TL=4 nb=%d r=%d got=%v want=%v", nb, r, out4[r*4], want)
					for l in 0..<8 { testing.expect_value(t, out8[r*8+l], out1[r]) }
				}
			}

			// IQ4_NL (including odd nb tail and -128 edge activations)
			{
				w := make([]quant.Block_IQ4_NL, 4*nb)
				defer delete(w)
				for &b, i in w {
					b.d = quant.f32_to_f16(f32((i%5)+1)*0.03125)
					for &q, j in b.qs {
						q = u8((i*41 + j*23) & 0xff)
					}
				}
				wptrs := [4][^]quant.Block_IQ4_NL{&w[0], &w[nb], &w[2*nb], &w[3*nb]}
				act1 := [1][^]quant.Block_Q8_0{raw_data(acts)}
				act4 := [4][^]quant.Block_Q8_0{raw_data(acts), raw_data(acts), raw_data(acts), raw_data(acts)}
				act8 := [8][^]quant.Block_Q8_0{raw_data(acts), raw_data(acts), raw_data(acts), raw_data(acts), raw_data(acts), raw_data(acts), raw_data(acts), raw_data(acts)}
				out1: [4]f32
				out4: [16]f32
				out8: [32]f32
				dot_iq4_nl_avx2(wptrs, nb, act1, &out1[0])
				dot_iq4_nl_avx2(wptrs, nb, act4, &out4[0])
				dot_iq4_nl_avx2(wptrs, nb, act8, &out8[0])
				for r in 0..<4 {
					want := dot_iq4_nl_q8_0(w[r*nb:][:nb], acts)
					testing.expectf(t, abs(f64(out1[r])-f64(want)) <= 1e-4 + 1e-5*abs(f64(want)), "IQ4_NL TL=1 nb=%d r=%d got=%v want=%v", nb, r, out1[r], want)
					for l in 0..<4 { testing.expect_value(t, out4[r*4+l], out1[r]) }
					for l in 0..<8 { testing.expect_value(t, out8[r*8+l], out1[r]) }
				}
			}
		}

		// IQ1_S and IQ1_M TL=1 4-row decode bit-exact against portable dot with -128 activations.
		{
			NB :: 3
			acts: [NB]quant.Block_Q8_K
			acts[0].d = 0.0625
			acts[1].d = -0.03125
			acts[2].d = 0.125
			for i in 0..<quant.QK_K {
				acts[0].qs[i] = -128
				acts[1].qs[i] = 127 if (i & 1) == 0 else -128
				acts[2].qs[i] = i8((i*29)%256 - 128)
			}
			act1 := [1][^]quant.Block_Q8_K{&acts[0]}

			// IQ1_S
			{
				w: [4][NB]quant.Block_IQ1_S
				wptrs: [4][^]quant.Block_IQ1_S
				for &row, r in w {
					wptrs[r] = &row[0]
					for &b, bi in row {
						b.d = quant.f32_to_f16(f32(r+bi+1)*0.03125)
						for i in 0..<len(b.qs) {
							b.qs[i] = u8((r*67 + bi*31 + i*37) & 0xff)
						}
						for i in 0..<len(b.qh) {
							b.qh[i] = u16((r*251 + bi*97 + i*193) & 0xffff)
						}
					}
				}
				out: [4]f32
				dot_iq1_s_multi_avx2(wptrs, NB, act1, &out[0])
				for r in 0..<4 {
					testing.expect_value(t, out[r], dot_iq1_s_q8_k(w[r][:], acts[:]))
				}
			}

			// IQ1_M
			{
				w: [4][NB]quant.Block_IQ1_M
				wptrs: [4][^]quant.Block_IQ1_M
				for &row, r in w {
					wptrs[r] = &row[0]
					for &b, bi in row {
						for &v, i in b.qs {
							v = u8((i*31 + r*17 + bi*13) % 256)
						}
						for &v, i in b.qh {
							v = u8((i*53 + r*23 + bi*7) % 256)
						}
						d_u16 := quant.f32_to_f16(f32(r+bi+1)*0.0625)
						for k in 0..<4 {
							word := u16(((r*13 + bi*19 + k*29) & 0x0fff) | (int((d_u16 >> u16(4*k)) & 0x000f) << 12))
							b.scales[2*k+0] = u8(word & 0xff)
							b.scales[2*k+1] = u8(word >> 8)
						}
					}
				}
				out: [4]f32
				dot_iq1_m_multi_avx2(wptrs, NB, act1, &out[0])
				for r in 0..<4 {
					testing.expect_value(t, out[r], dot_iq1_m_q8_k(w[r][:], acts[:]))
				}
			}

			// Q4_K, Q5_K, Q6_K TL=1 parity against portable kernels with -128 activations.
			for &a, bi in acts {
				for j in 0..<len(a.bsums) {
					s: i16
					for k in 0..<16 {
						s += i16(a.qs[j*16+k])
					}
					a.bsums[j] = s
				}
			}
			{
				w: [4][NB]quant.Block_Q4_K
				wptrs: [4][^]quant.Block_Q4_K
				for &row, r in w {
					wptrs[r] = &row[0]
					for &b, bi in row {
						b.d = quant.f32_to_f16(f32(r+bi+1)*0.03125)
						b.dmin = quant.f32_to_f16(f32(r+bi+1)*0.015625)
						for &v, i in b.scales { v = u8((r*23 + bi*17 + i*13) % 256) }
						for &v, i in b.qs { v = u8((r*41 + bi*29 + i*19) % 256) }
					}
				}
				out: [4]f32
				dot_q4_k_avx2(wptrs, NB, act1, &out[0])
				for r in 0..<4 {
					want := dot_q4_k_q8_k(w[r][:], acts[:])
					testing.expectf(t, abs(f64(out[r])-f64(want)) <= 1e-4 + 1e-5*abs(f64(want)), "Q4_K TL=1 r=%d got=%v want=%v", r, out[r], want)
				}
			}
			{
				w: [4][NB]quant.Block_Q5_K
				wptrs: [4][^]quant.Block_Q5_K
				for &row, r in w {
					wptrs[r] = &row[0]
					for &b, bi in row {
						b.d = quant.f32_to_f16(f32(r+bi+1)*0.03125)
						b.dmin = quant.f32_to_f16(f32(r+bi+1)*0.015625)
						for &v, i in b.scales { v = u8((r*23 + bi*17 + i*13) % 256) }
						for &v, i in b.qh { v = u8((r*37 + bi*11 + i*7) % 256) }
						for &v, i in b.qs { v = u8((r*41 + bi*29 + i*19) % 256) }
					}
				}
				out: [4]f32
				dot_q5_k_avx2(wptrs, NB, act1, &out[0])
				for r in 0..<4 {
					want := dot_q5_k_q8_k(w[r][:], acts[:])
					testing.expectf(t, abs(f64(out[r])-f64(want)) <= 1e-4 + 1e-5*abs(f64(want)), "Q5_K TL=1 r=%d got=%v want=%v", r, out[r], want)
				}
			}
			{
				w: [4][NB]quant.Block_Q6_K
				wptrs: [4][^]quant.Block_Q6_K
				for &row, r in w {
					wptrs[r] = &row[0]
					for &b, bi in row {
						b.d = quant.f32_to_f16(f32(r+bi+1)*0.03125)
						for &v, i in b.ql { v = u8((r*41 + bi*29 + i*19) % 256) }
						for &v, i in b.qh { v = u8((r*37 + bi*11 + i*7) % 256) }
						for &v, i in b.scales { v = i8((r*13 + bi*7 + i*5)%256 - 128) }
					}
				}
				out: [4]f32
				dot_q6_k_avx2(wptrs, NB, act1, &out[0])
				for r in 0..<4 {
					want := dot_q6_k_q8_k(w[r][:], acts[:])
					testing.expectf(t, abs(f64(out[r])-f64(want)) <= 1e-4 + 1e-5*abs(f64(want)), "Q6_K TL=1 r=%d got=%v want=%v", r, out[r], want)
				}
			}

			// Multi-token TL=4 and TL=8 exact parity with TL=1 on -128 edge activations.
			{
				act4: [4][^]quant.Block_Q8_K
				act8: [8][^]quant.Block_Q8_K
				for i in 0..<4 { act4[i] = &acts[0] }
				for i in 0..<8 { act8[i] = &acts[0] }

				// IQ1_S TL=4 / TL=8
				{
					w: [4][NB]quant.Block_IQ1_S
					wptrs: [4][^]quant.Block_IQ1_S
					for &row, r in w {
						wptrs[r] = &row[0]
						for &b, bi in row {
							b.d = quant.f32_to_f16(f32(r+bi+1)*0.03125)
							for i in 0..<len(b.qs) { b.qs[i] = u8((r*67 + bi*31 + i*37) & 0xff) }
							for i in 0..<len(b.qh) { b.qh[i] = u16((r*251 + bi*97 + i*193) & 0xffff) }
						}
					}
					o1: [4]f32
					o4: [16]f32
					o8: [32]f32
					dot_iq1_s_multi_avx2(wptrs, NB, act1, &o1[0])
					dot_iq1_s_multi_avx2(wptrs, NB, act4, &o4[0])
					dot_iq1_s_multi_avx2(wptrs, NB, act8, &o8[0])
					for r in 0..<4 {
						for l in 0..<4 { testing.expect_value(t, o4[r*4+l], o1[r]) }
						for l in 0..<8 { testing.expect_value(t, o8[r*8+l], o1[r]) }
					}
				}
				// IQ1_M TL=4 / TL=8
				{
					w: [4][NB]quant.Block_IQ1_M
					wptrs: [4][^]quant.Block_IQ1_M
					for &row, r in w {
						wptrs[r] = &row[0]
						for &b, bi in row {
							for &v, i in b.qs { v = u8((i*31 + r*17 + bi*13) % 256) }
							for &v, i in b.qh { v = u8((i*53 + r*23 + bi*7) % 256) }
							d_u16 := quant.f32_to_f16(f32(r+bi+1)*0.0625)
							for k in 0..<4 {
								word := u16(((r*13 + bi*19 + k*29) & 0x0fff) | (int((d_u16 >> u16(4*k)) & 0x000f) << 12))
								b.scales[2*k+0] = u8(word & 0xff)
								b.scales[2*k+1] = u8(word >> 8)
							}
						}
					}
					o1: [4]f32
					o4: [16]f32
					o8: [32]f32
					dot_iq1_m_multi_avx2(wptrs, NB, act1, &o1[0])
					dot_iq1_m_multi_avx2(wptrs, NB, act4, &o4[0])
					dot_iq1_m_multi_avx2(wptrs, NB, act8, &o8[0])
					for r in 0..<4 {
						for l in 0..<4 { testing.expect_value(t, o4[r*4+l], o1[r]) }
						for l in 0..<8 { testing.expect_value(t, o8[r*8+l], o1[r]) }
					}
				}
				// IQ4_XS TL=4 / TL=8
				{
					w: [4][NB]quant.Block_IQ4_XS
					wptrs: [4][^]quant.Block_IQ4_XS
					for &row, r in w {
						wptrs[r] = &row[0]
						for &b, bi in row {
							b.d = quant.f32_to_f16(f32(r+bi+1)*0.03125)
							b.scales_h = u16((r*0x1234 + bi*0x0456 + 0x4321) & 0xffff)
							for &v, i in b.scales_l { v = u8((r*43 + bi*17 + i*31) % 256) }
							for &v, i in b.qs { v = u8((r*73 + bi*41 + i*19) % 256) }
						}
					}
					o1: [4]f32
					o4: [16]f32
					o8: [32]f32
					dot_iq4_xs_avx2(wptrs, NB, act1, &o1[0])
					dot_iq4_xs_avx2(wptrs, NB, act4, &o4[0])
					dot_iq4_xs_avx2(wptrs, NB, act8, &o8[0])
					for r in 0..<4 {
						for l in 0..<4 { testing.expect_value(t, o4[r*4+l], o1[r]) }
						for l in 0..<8 { testing.expect_value(t, o8[r*8+l], o1[r]) }
					}
				}
				// Q4_K TL=4 / TL=8
				{
					w: [4][NB]quant.Block_Q4_K
					wptrs: [4][^]quant.Block_Q4_K
					for &row, r in w {
						wptrs[r] = &row[0]
						for &b, bi in row {
							b.d = quant.f32_to_f16(f32(r+bi+1)*0.03125)
							b.dmin = quant.f32_to_f16(f32(r+bi+1)*0.015625)
							for &v, i in b.scales { v = u8((r*23 + bi*17 + i*13) % 256) }
							for &v, i in b.qs { v = u8((r*41 + bi*29 + i*19) % 256) }
						}
					}
					o1: [4]f32
					o4: [16]f32
					o8: [32]f32
					dot_q4_k_avx2(wptrs, NB, act1, &o1[0])
					dot_q4_k_avx2(wptrs, NB, act4, &o4[0])
					dot_q4_k_avx2(wptrs, NB, act8, &o8[0])
					for r in 0..<4 {
						for l in 0..<4 { testing.expect_value(t, o4[r*4+l], o1[r]) }
						for l in 0..<8 { testing.expect_value(t, o8[r*8+l], o1[r]) }
					}
				}
				// Q5_K TL=4 / TL=8
				{
					w: [4][NB]quant.Block_Q5_K
					wptrs: [4][^]quant.Block_Q5_K
					for &row, r in w {
						wptrs[r] = &row[0]
						for &b, bi in row {
							b.d = quant.f32_to_f16(f32(r+bi+1)*0.03125)
							b.dmin = quant.f32_to_f16(f32(r+bi+1)*0.015625)
							for &v, i in b.scales { v = u8((r*23 + bi*17 + i*13) % 256) }
							for &v, i in b.qh { v = u8((r*37 + bi*11 + i*7) % 256) }
							for &v, i in b.qs { v = u8((r*41 + bi*29 + i*19) % 256) }
						}
					}
					o1: [4]f32
					o4: [16]f32
					o8: [32]f32
					dot_q5_k_avx2(wptrs, NB, act1, &o1[0])
					dot_q5_k_avx2(wptrs, NB, act4, &o4[0])
					dot_q5_k_avx2(wptrs, NB, act8, &o8[0])
					for r in 0..<4 {
						for l in 0..<4 { testing.expect_value(t, o4[r*4+l], o1[r]) }
						for l in 0..<8 { testing.expect_value(t, o8[r*8+l], o1[r]) }
					}
				}
				// Q6_K TL=4 / TL=8
				{
					w: [4][NB]quant.Block_Q6_K
					wptrs: [4][^]quant.Block_Q6_K
					for &row, r in w {
						wptrs[r] = &row[0]
						for &b, bi in row {
							b.d = quant.f32_to_f16(f32(r+bi+1)*0.03125)
							for &v, i in b.ql { v = u8((r*41 + bi*29 + i*19) % 256) }
							for &v, i in b.qh { v = u8((r*37 + bi*11 + i*7) % 256) }
							for &v, i in b.scales { v = i8((r*13 + bi*7 + i*5)%256 - 128) }
						}
					}
					o1: [4]f32
					o4: [16]f32
					o8: [32]f32
					dot_q6_k_avx2(wptrs, NB, act1, &o1[0])
					dot_q6_k_avx2(wptrs, NB, act4, &o4[0])
					dot_q6_k_avx2(wptrs, NB, act8, &o8[0])
					for r in 0..<4 {
						for l in 0..<4 { testing.expect_value(t, o4[r*4+l], o1[r]) }
						for l in 0..<8 { testing.expect_value(t, o8[r*8+l], o1[r]) }
					}
				}
				// Q2_K / Q3_K TL=4 / TL=8
				{
					w: [4][NB]quant.Block_Q2_K
					wptrs: [4][^]quant.Block_Q2_K
					for &row, r in w {
						wptrs[r] = &row[0]
						for &b, bi in row {
							b.d = quant.f32_to_f16(f32(r+bi+1)*0.03125)
							b.dmin = quant.f32_to_f16(f32(r+bi+1)*0.015625)
							for &v, i in b.scales { v = u8((r*23 + bi*17 + i*13) % 256) }
							for &v, i in b.qs { v = u8((r*41 + bi*29 + i*19) % 256) }
						}
					}
					o1: [4]f32
					o4: [16]f32
					o8: [32]f32
					dot_low_bit_avx2(wptrs, NB, act1, &o1[0])
					dot_low_bit_avx2(wptrs, NB, act4, &o4[0])
					dot_low_bit_avx2(wptrs, NB, act8, &o8[0])
					for r in 0..<4 {
						for l in 0..<4 { testing.expect_value(t, o4[r*4+l], o1[r]) }
						for l in 0..<8 { testing.expect_value(t, o8[r*8+l], o1[r]) }
					}
				}
				{
					w: [4][NB]quant.Block_Q3_K
					wptrs: [4][^]quant.Block_Q3_K
					for &row, r in w {
						wptrs[r] = &row[0]
						for &b, bi in row {
							b.d = quant.f32_to_f16(f32(r+bi+1)*0.03125)
							for &v, i in b.hmask { v = u8((r*37 + bi*11 + i*7) % 256) }
							for &v, i in b.scales { v = u8((r*23 + bi*17 + i*13) % 256) }
							for &v, i in b.qs { v = u8((r*41 + bi*29 + i*19) % 256) }
						}
					}
					o1: [4]f32
					o4: [16]f32
					o8: [32]f32
					dot_low_bit_avx2(wptrs, NB, act1, &o1[0])
					dot_low_bit_avx2(wptrs, NB, act4, &o4[0])
					dot_low_bit_avx2(wptrs, NB, act8, &o8[0])
					for r in 0..<4 {
						for l in 0..<4 { testing.expect_value(t, o4[r*4+l], o1[r]) }
						for l in 0..<8 { testing.expect_value(t, o8[r*8+l], o1[r]) }
					}
				}
			}
		}
	}
}

@(test)
packed_iq_matches_scalar_edge_and_multi :: proc(t: ^testing.T) {
	when AVX2_KERNELS {
		ROWS :: 16
		COLS :: 2 * quant.QK_K
		NB :: 2
		check_iq :: proc(
			t: ^testing.T,
			$W: typeid,
			dtype: tensor.DType,
			scalar: proc(w: []W, a: []quant.Block_Q8_K) -> f32,
		) {
			blocks: [ROWS * NB]W
			for &b, i in blocks {
				bytes := ([^]u8)(&b)[:size_of(W)]
				for &v, j in bytes {
					v = u8((i*73 + j*41 + 19) % 256)
				}
				b.d = quant.f32_to_f16(f32((i%7)+1)*0.03125)
			}
			weight := Mat_Weight{data = slice.reinterpret([]u8, blocks[:]), dtype = dtype, rows = ROWS, cols = COLS}
			for tokens in ([]int{8, 9, 16, 17}) {
				scratch: Scratch
				testing.expect_value(t, scratch_init(&scratch, COLS, tokens), nil)
				defer scratch_destroy(&scratch)
				for tok in 0..<tokens {
					for bi in 0..<NB {
						act := &scratch.q8_k[tok*NB+bi]
						act.d = f32((tok%5)+1)*0.015625
						for g in 0..<16 {
							sum: i32
							for j in 0..<16 {
								idx := g*16 + j
								val: i8
								if tok == 0 {
									val = -128
								} else if tok == 1 {
									val = 127 if idx%2 == 0 else -128
								} else {
									val = i8((idx*37 + tok*17 + bi*13)%256 - 128)
								}
								act.qs[idx] = val
								sum += i32(val)
							}
							act.bsums[g] = i16(sum)
						}
					}
				}
				out := make([]f32, tokens*ROWS)
				defer delete(out)
				dummy_x := make([]f32, tokens*COLS)
				defer delete(dummy_x)
				mat_mul_prepared(out, weight, dummy_x, tokens, &scratch)
				for tok in 0..<tokens {
					acts := scratch.q8_k[tok*NB:][:NB]
					for r in 0..<ROWS {
						got := out[tok*ROWS+r]
						want := scalar(blocks[r*NB:][:NB], acts)
						testing.expectf(t, abs(got-want) <= 1e-4 + 1e-5*abs(want), "%v tok=%d row=%d got %v want %v", tensor.dtype_name(dtype), tok, r, got, want)
					}
				}
			}
		}
		check_iq(t, quant.Block_IQ2_XXS, .IQ2_XXS, dot_iq2_xxs_q8_k)
		check_iq(t, quant.Block_IQ2_XS, .IQ2_XS, dot_iq2_xs_q8_k)
		check_iq(t, quant.Block_IQ2_S, .IQ2_S, dot_iq2_s_q8_k)
		check_iq(t, quant.Block_IQ3_XXS, .IQ3_XXS, dot_iq3_xxs_q8_k)
		check_iq(t, quant.Block_IQ3_S, .IQ3_S, dot_iq3_s_q8_k)
	}
}

@(test)
packed_q4_0_and_iq4_xs_edge_minus_128 :: proc(t: ^testing.T) {
	when AVX2_KERNELS {
		ROWS :: 16
		COLS :: 2 * quant.QK_K
		TOKENS :: 17
		dummy_x := make([]f32, TOKENS*COLS)
		defer delete(dummy_x)
		scratch: Scratch
		testing.expect_value(t, scratch_init(&scratch, COLS, TOKENS), nil)
		defer scratch_destroy(&scratch)

		// Populate extreme -128/+127 Q8_0 and Q8_K activations directly.
		nb0 := COLS / quant.QK8_0
		for tok in 0..<TOKENS {
			for bi in 0..<nb0 {
				act := &scratch.q8_0[tok*nb0+bi]
				act.d = quant.f32_to_f16(f32((tok%5)+1)*0.03125)
				for j in 0..<quant.QK8_0 {
					if tok == 0 {
						act.qs[j] = -128
					} else if tok == 1 {
						act.qs[j] = 127 if j%2 == 0 else -128
					} else {
						act.qs[j] = i8((j*29 + tok*19 + bi*7)%256 - 128)
					}
				}
			}
		}
		nbk := COLS / quant.QK_K
		for tok in 0..<TOKENS {
			for bi in 0..<nbk {
				act := &scratch.q8_k[tok*nbk+bi]
				act.d = f32((tok%5)+1)*0.015625
				for g in 0..<16 {
					sum: i32
					for j in 0..<16 {
						idx := g*16 + j
						val: i8
						if tok == 0 {
							val = -128
						} else if tok == 1 {
							val = 127 if idx%2 == 0 else -128
						} else {
							val = i8((idx*37 + tok*17 + bi*13)%256 - 128)
						}
						act.qs[idx] = val
						sum += i32(val)
					}
					act.bsums[g] = i16(sum)
				}
			}
		}

		// Q4_0 packed (+8 unsigned + ysums)
		{
			blocks: [ROWS * 16]quant.Block_Q4_0
			for &b, i in blocks {
				b.d = quant.f32_to_f16(f32((i%7)+1)*0.03125)
				for &q, j in b.qs { q = u8((i*31 + j*17) % 256) }
			}
			w := Mat_Weight{data = slice.reinterpret([]u8, blocks[:]), dtype = .Q4_0, rows = ROWS, cols = COLS}
			out := make([]f32, TOKENS*ROWS)
			defer delete(out)
			mat_mul_prepared(out, w, dummy_x, TOKENS, &scratch)
			for tok in 0..<TOKENS {
				acts := scratch.q8_0[tok*nb0:][:nb0]
				for r in 0..<ROWS {
					want := dot_decoded_q8(w.data[r*nb0*size_of(quant.Block_Q4_0):][:nb0*size_of(quant.Block_Q4_0)], acts, quant.dequantize_q4_0)
					testing.expectf(t, abs(out[tok*ROWS+r]-want) <= 1e-4 + 1e-5*abs(want), "Q4_0 tok=%d row=%d got %v want %v", tok, r, out[tok*ROWS+r], want)
				}
			}
		}

		// IQ4_XS packed (-128 edge safety)
		{
			blocks: [ROWS * 2]quant.Block_IQ4_XS
			for &b, i in blocks {
				b.d = quant.f32_to_f16(f32((i%5)+1)*0.03125)
				b.scales_h = u16((i*0x3175 + 0x1234) & 0xffff)
				for &s, j in b.scales_l { s = u8((i*41 + j*19) % 256) }
				for &q, j in b.qs { q = u8((i*53 + j*29) % 256) }
			}
			w := Mat_Weight{data = slice.reinterpret([]u8, blocks[:]), dtype = .IQ4_XS, rows = ROWS, cols = COLS}
			out := make([]f32, TOKENS*ROWS)
			defer delete(out)
			mat_mul_prepared(out, w, dummy_x, TOKENS, &scratch)
			for tok in 0..<TOKENS {
				acts := scratch.q8_k[tok*nbk:][:nbk]
				for r in 0..<ROWS {
					want := dot_iq4_xs_q8_k(blocks[r*nbk:][:nbk], acts)
					testing.expectf(t, abs(out[tok*ROWS+r]-want) <= 1e-4 + 1e-5*abs(want), "IQ4_XS tok=%d row=%d got %v want %v", tok, r, out[tok*ROWS+r], want)
				}
			}
		}
	}
}

@(test)
tl3_matches_tl1_across_quant_formats :: proc(t: ^testing.T) {
	when AVX2_KERNELS {
		COLS :: 2 * quant.QK_K
		ROWS :: 4
		scratch: Scratch
		testing.expect_value(t, scratch_init(&scratch, COLS, 3), nil)
		defer scratch_destroy(&scratch)
		x := make([]f32, 3*COLS)
		defer delete(x)
		fill_random(x, 733)
		for dt in ([]tensor.DType{
			.Q2_K, .Q3_K, .Q4_K, .Q5_K, .Q6_K,
			.IQ4_XS, .IQ4_NL, .Q4_0, .Q4_1, .Q8_0,
			.IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S,
			.IQ1_S, .IQ1_M,
		}) {
			row_bytes := tensor.dtype_byte_size(dt, COLS)
			data := make([]u8, ROWS*row_bytes)
			for &b, i in data { b = u8((i*109 + (i/17)*37 + 13) % 256) }
			// Set finite f16 scales so byte-pattern payloads never produce NaN.
			#partial switch dt {
			case .Q2_K:
				for &b, i in slice.reinterpret([]quant.Block_Q2_K, data) {
					b.d = quant.f32_to_f16(f32((i%5)+1)*0.03125); b.dmin = quant.f32_to_f16(0.015625)
				}
			case .Q4_K:
				for &b, i in slice.reinterpret([]quant.Block_Q4_K, data) {
					b.d = quant.f32_to_f16(f32((i%5)+1)*0.03125); b.dmin = quant.f32_to_f16(0.015625)
				}
			case .Q5_K:
				for &b, i in slice.reinterpret([]quant.Block_Q5_K, data) {
					b.d = quant.f32_to_f16(f32((i%5)+1)*0.03125); b.dmin = quant.f32_to_f16(0.015625)
				}
			case .Q3_K:
				for &b, i in slice.reinterpret([]quant.Block_Q3_K, data) { b.d = quant.f32_to_f16(f32((i%5)+1)*0.03125) }
			case .Q6_K:
				for &b, i in slice.reinterpret([]quant.Block_Q6_K, data) { b.d = quant.f32_to_f16(f32((i%5)+1)*0.03125) }
			case .IQ4_XS:
				for &b, i in slice.reinterpret([]quant.Block_IQ4_XS, data) { b.d = quant.f32_to_f16(f32((i%5)+1)*0.03125) }
			case .IQ4_NL:
				for &b, i in slice.reinterpret([]quant.Block_IQ4_NL, data) { b.d = quant.f32_to_f16(f32((i%5)+1)*0.03125) }
			case .Q4_0:
				for &b, i in slice.reinterpret([]quant.Block_Q4_0, data) { b.d = quant.f32_to_f16(f32((i%5)+1)*0.03125) }
			case .Q4_1:
				for &b, i in slice.reinterpret([]quant.Block_Q4_1, data) {
					b.d = quant.f32_to_f16(f32((i%5)+1)*0.03125); b.m = quant.f32_to_f16(0.015625)
				}
			case .Q8_0:
				for &b, i in slice.reinterpret([]quant.Block_Q8_0, data) { b.d = quant.f32_to_f16(f32((i%5)+1)*0.03125) }
			case .IQ2_XXS:
				for &b, i in slice.reinterpret([]quant.Block_IQ2_XXS, data) { b.d = quant.f32_to_f16(f32((i%5)+1)*0.03125) }
			case .IQ2_XS:
				for &b, i in slice.reinterpret([]quant.Block_IQ2_XS, data) { b.d = quant.f32_to_f16(f32((i%5)+1)*0.03125) }
			case .IQ2_S:
				for &b, i in slice.reinterpret([]quant.Block_IQ2_S, data) { b.d = quant.f32_to_f16(f32((i%5)+1)*0.03125) }
			case .IQ3_XXS:
				for &b, i in slice.reinterpret([]quant.Block_IQ3_XXS, data) { b.d = quant.f32_to_f16(f32((i%5)+1)*0.03125) }
			case .IQ3_S:
				for &b, i in slice.reinterpret([]quant.Block_IQ3_S, data) { b.d = quant.f32_to_f16(f32((i%5)+1)*0.03125) }
			case .IQ1_S:
				for &b, i in slice.reinterpret([]quant.Block_IQ1_S, data) { b.d = quant.f32_to_f16(f32((i%5)+1)*0.03125) }
			}
			w := Mat_Weight{data = data, dtype = dt, rows = ROWS, cols = COLS}
			mat_mul_prepare_rows(x, 3, COLS, dt, dt, &scratch)
			out3: [3*ROWS]f32
			out1: [ROWS]f32
			mat_mul_prepared(out3[:], w, x, 3, &scratch)
			for tok in 0..<3 {
				blocks_k := tensor.dtype_block_count(.Q8_K, COLS)
				blocks_q8_0 := tensor.dtype_block_count(.Q8_0, COLS)
				rs := Scratch{
					max_cols = COLS, max_rows = 1,
					q8_k = scratch.q8_k[tok*blocks_k:][:blocks_k],
					q8_0 = scratch.q8_0[tok*blocks_q8_0:][:blocks_q8_0],
				}
				mat_mul_prepared(out1[:], w, x[tok*COLS:][:COLS], 1, &rs)
				expect_exact(t, out3[tok*ROWS:][:ROWS], out1[:], tensor.dtype_name(dt))
			}
			delete(data)
		}
	}
}
