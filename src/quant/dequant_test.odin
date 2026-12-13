package quant

import "core:math"
import "core:testing"

pack_test_scales_k4 :: proc(scales, mins: [8]u8) -> [K_SCALE_SIZE]u8 {
	packed: [K_SCALE_SIZE]u8
	for i in 0..<4 {
		packed[i] = (scales[i] & 0x3f) | ((scales[i+4] >> 4) << 6)
		packed[i+4] = (mins[i] & 0x3f) | ((mins[i+4] >> 4) << 6)
		packed[i+8] = (scales[i+4] & 0x0f) | ((mins[i+4] & 0x0f) << 4)
	}
	return packed
}

@(test)
test_block_layouts :: proc(t: ^testing.T) {
	testing.expect_value(t, size_of(Block_Q8_0), 34)
	testing.expect_value(t, offset_of(Block_Q8_0, qs), 2)
	testing.expect_value(t, size_of(Block_Q4_K), 144)
	testing.expect_value(t, offset_of(Block_Q4_K, qs), 16)
	testing.expect_value(t, size_of(Block_Q4_0), 18)
	testing.expect_value(t, size_of(Block_Q4_1), 20)
	testing.expect_value(t, size_of(Block_Q5_0), 22)
	testing.expect_value(t, size_of(Block_Q5_1), 24)
	testing.expect_value(t, size_of(Block_Q8_1), 36)
	testing.expect_value(t, size_of(Block_Q2_K), 84)
	testing.expect_value(t, size_of(Block_Q3_K), 110)
	testing.expect_value(t, size_of(Block_Q5_K), 176)
	testing.expect_value(t, offset_of(Block_Q5_K, qs), 48)
	testing.expect_value(t, size_of(Block_Q6_K), 210)
	testing.expect_value(t, offset_of(Block_Q6_K, d), 208)
	testing.expect_value(t, size_of(Block_Q8_K), 292)
	testing.expect_value(t, offset_of(Block_Q8_K, bsums), 260)
	testing.expect_value(t, size_of(Block_IQ4_NL), 18)
	testing.expect_value(t, offset_of(Block_IQ4_NL, qs), 2)
	testing.expect_value(t, size_of(Block_IQ4_XS), 136)
	testing.expect_value(t, offset_of(Block_IQ4_XS, qs), 8)
}

@(test)
test_low_bit_k_planes :: proc(t: ^testing.T) {
	q2 := Block_Q2_K{d = f32_to_f16(0.5), dmin = f32_to_f16(2)}
	q2.scales[0], q2.scales[2], q2.scales[15] = 0x12, 0x04, 0x23
	q2.qs[0], q2.qs[63] = 0x09, 0xc0
	values2 := dequantize_q2_k(q2)
	testing.expect_value(t, values2[0], -1)
	testing.expect_value(t, values2[32], 4)
	testing.expect_value(t, values2[255], 0.5)

	q3 := Block_Q3_K{d = f32_to_f16(0.5)}
	q3.scales[0], q3.scales[8] = 14, 1
	q3.scales[7], q3.scales[11] = 0x30, 0x80
	q3.qs[0], q3.qs[62], q3.qs[63] = 1, 0x80, 0x80
	q3.hmask[31] = 0x80
	values3 := dequantize_q3_k(q3)
	testing.expect_value(t, values3[0], 3)
	testing.expect_value(t, values3[254], -3)
	testing.expect_value(t, values3[255], 3)
}

@(test)
test_legacy_dequantization :: proc(t: ^testing.T) {
	q4 := Block_Q4_0{d = f32_to_f16(0.5)}
	q4.qs[0] = 0x10
	v4 := dequantize_q4_0(q4)
	testing.expect_value(t, v4[0], -4.0)
	testing.expect_value(t, v4[16], -3.5)

	q5 := Block_Q5_1{d = f32_to_f16(0.5), m = f32_to_f16(1.0), qh = 1}
	q5.qs[0] = 0x01
	v5 := dequantize_q5_1(q5)
	testing.expect_value(t, v5[0], 9.5)
	testing.expect_value(t, v5[16], 1.0)

	q8 := Block_Q8_1{d = f32_to_f16(0.25), sum = f32_to_f16(1.0)}
	q8.qs[0] = 4
	testing.expect_value(t, dequantize_q8_1(q8)[0], 1.0)
}

@(test)
test_float_bit_conversions :: proc(t: ^testing.T) {
	testing.expect_value(t, f16_to_f32(0x0000), 0.0)
	testing.expect_value(t, f16_to_f32(0x8000), -0.0)
	testing.expect_value(t, f16_to_f32(0x0001), f32(5.960464477539063e-8))
	testing.expect_value(t, f16_to_f32(0x03ff), f32(6.097555160522461e-5))
	testing.expect_value(t, f16_to_f32(0x0400), f32(6.103515625e-5))
	testing.expect_value(t, f16_to_f32(0x7bff), 65504.0)
	testing.expect(t, math.is_inf(f16_to_f32(0x7c00)))
	testing.expect(t, f16_to_f32(0xfc00) < 0)
	testing.expect(t, math.is_inf(f16_to_f32(0xfc00)))
	testing.expect(t, math.is_nan(f16_to_f32(0x7e00)))
	testing.expect_value(t, f32_to_f16(1.0), 0x3c00)
	testing.expect_value(t, f32_to_f16(-0.0), 0x8000)
	testing.expect_value(t, f32_to_f16(f16_to_f32(0x0001)), 0x0001)
	testing.expect_value(t, f32_to_f16(transmute(f32)u32(0x7f800000)), 0x7c00)
	testing.expect_value(t, f32_to_f16(transmute(f32)u32(0xff800000)), 0xfc00)
	testing.expect_value(t, f32_to_bf16(1.0), 0x3f80)
	testing.expect_value(t, bf16_to_f32(0x0001), f32(9.183549615799121e-41))
	testing.expect(t, math.is_inf(bf16_to_f32(0x7f80)))
	testing.expect(t, math.is_nan(bf16_to_f32(0x7fc1)))
	testing.expect_value(t, f32_to_bf16(transmute(f32)u32(0x7f800000)), 0x7f80)
}

@(test)
test_k4_scale_unpacking_and_q4_dequantization :: proc(t: ^testing.T) {
	scales: [8]u8
	mins: [8]u8
	for i in 0..<8 {
		scales[i] = u8(i + 1)
		mins[i] = u8(i + 9)
	}
	packed := pack_test_scales_k4(scales, mins)
	for i in 0..<8 {
		scale, min := get_scale_min_k4(i, packed)
		testing.expect_value(t, scale, i32(scales[i]))
		testing.expect_value(t, min, i32(mins[i]))
	}

	block := Block_Q4_K{
		d      = f32_to_f16(0.5),
		dmin   = f32_to_f16(0.25),
		scales = packed,
	}
	for i in 0..<len(block.qs) {
		block.qs[i] = 0x21
	}
	dequantized := dequantize_q4_k(block)
	for group in 0..<8 {
		chunk := group / 2
		lane := group % 2
		scale := f32(scales[group])
		min := f32(mins[group])
		q := f32(lane + 1)
		base := chunk*64 + lane*32
		expected := 0.5*scale*q - 0.25*min
		for i in 0..<32 {
			testing.expect_value(t, dequantized[base+i], expected)
		}
	}
}

@(test)
test_q5_and_q6_dequantization :: proc(t: ^testing.T) {
	scales: [8]u8
	mins: [8]u8
	for i in 0..<8 {
		scales[i] = u8(i + 1)
		mins[i] = u8(i + 9)
	}
	packed := pack_test_scales_k4(scales, mins)
	q5 := Block_Q5_K{d=f32_to_f16(0.5), dmin=f32_to_f16(0.25), scales=packed}
	for i in 0..<32 {
		q5.qh[i] = 0xff
	}
	q5_values := dequantize_q5_k(q5)
	for group in 0..<8 {
		chunk := group / 2
		lane := group % 2
		base := chunk*64 + lane*32
		expected := 0.5*f32(scales[group])*16 - 0.25*f32(mins[group])
		for i in 0..<32 {
			testing.expect_value(t, q5_values[base+i], expected)
		}
	}

	q6 := Block_Q6_K{d=f32_to_f16(0.5)}
	for i in 0..<16 {
		q6.scales[i] = i8(i + 1)
	}
	q6_values := dequantize_q6_k(q6)
	for half in 0..<2 {
		for group in 0..<4 {
			for i in 0..<32 {
				base := half*128 + group*32 + i
				scale_index := half*8 + group*2 + i/16
				expected := -16.0 * f32(q6.scales[scale_index])
				testing.expect_value(t, q6_values[base], expected)
			}
		}
	}
}

@(test)
test_iq4_tables_and_scales :: proc(t: ^testing.T) {
	iq4 := Block_IQ4_NL{d=f32_to_f16(1.0)}
	for i in 0..<16 {
		iq4.qs[i] = u8(i) | (u8(15-i) << 4)
	}
	values := dequantize_iq4_nl(iq4)
	for i in 0..<16 {
		testing.expect_value(t, values[i], f32(KVALUES_IQ4NL[i]))
		testing.expect_value(t, values[i+16], f32(KVALUES_IQ4NL[15-i]))
	}

	ixs := Block_IQ4_XS{d=f32_to_f16(0.5)}
	for ib in 0..<8 {
		ls := u8(16 + ib)
		ixs.scales_l[ib/2] |= (ls & 0x0f) << u8(4*(ib%2))
		ixs.scales_h |= u16((ls >> 4) & 0x03) << u16(2*ib)
		for j in 0..<16 {
			ixs.qs[ib*16+j] = 0x88
		}
	}
	ixs_values := dequantize_iq4_xs(ixs)
	for ib in 0..<8 {
		expected := 0.5 * f32(i32(16+ib)-32)
		for j in 0..<32 {
			testing.expect_value(t, ixs_values[ib*32+j], expected)
		}
	}
}

@(test)
test_row_dequantization :: proc(t: ^testing.T) {
	f32_in := [3]f32{1.0, -2.0, 0.5}
	f32_out: [3]f32
	dequantize_row_f32(f32_in[:], f32_out[:])
	for i in 0..<len(f32_in) {
		testing.expect_value(t, f32_out[i], f32_in[i])
	}
	f16_in := [3]u16{f32_to_f16(1.0), f32_to_f16(-2.0), 0x0001}
	f16_out: [3]f32
	dequantize_row_f16(f16_in[:], f16_out[:])
	testing.expect_value(t, f16_out[0], 1.0)
	testing.expect_value(t, f16_out[1], -2.0)
	testing.expect_value(t, f16_out[2], f16_to_f32(0x0001))
	bf16_in := [3]u16{f32_to_bf16(1.0), f32_to_bf16(-2.0), 0x0001}
	bf16_out: [3]f32
	dequantize_row_bf16(bf16_in[:], bf16_out[:])
	testing.expect_value(t, bf16_out[0], 1.0)
	testing.expect_value(t, bf16_out[1], -2.0)
	testing.expect_value(t, bf16_out[2], bf16_to_f32(0x0001))

	q8 := Block_Q8_0{d=f32_to_f16(0.5)}
	q8.qs[0] = -4
	q8.qs[1] = 6
	q8_row := [1]Block_Q8_0{q8}
	q8_out: [QK8_0]f32
	dequantize_row_q8_0(q8_row[:], q8_out[:])
	testing.expect_value(t, q8_out[0], -2.0)
	testing.expect_value(t, q8_out[1], 3.0)

	q8k := Block_Q8_K{d=0.25}
	q8k.qs[0] = -8
	q8k_row := [1]Block_Q8_K{q8k}
	q8k_out: [QK_K]f32
	dequantize_row_q8_k(q8k_row[:], q8k_out[:])
	testing.expect_value(t, q8k_out[0], -2.0)
}

@(test)
test_iq_dequant_matches_ggml_golden :: proc(t: ^testing.T) {
	fill_standard :: proc(dst: []u8) {
		dst[0] = 0x00
		dst[1] = 0x38 // f16(0.5)
		for j in 2..<len(dst) {
			dst[j] = u8((j*37 + 19) & 0xff)
		}
	}
	weighted_sum :: proc(vals: []f32) -> f32 {
		sum: f32
		for v, i in vals {
			sum += v * f32((i%17) - 8) * 0.125
		}
		return sum
	}
	expect_vals :: proc(t: ^testing.T, name: string, vals: []f32, s0, s1, s7, s31, s128, s255, wsum: f32) {
		testing.expectf(t, vals[0] == s0, "%s[0]: got %f want %f", name, vals[0], s0)
		testing.expectf(t, vals[1] == s1, "%s[1]: got %f want %f", name, vals[1], s1)
		testing.expectf(t, vals[7] == s7, "%s[7]: got %f want %f", name, vals[7], s7)
		testing.expectf(t, vals[31] == s31, "%s[31]: got %f want %f", name, vals[31], s31)
		testing.expectf(t, vals[128] == s128, "%s[128]: got %f want %f", name, vals[128], s128)
		testing.expectf(t, vals[255] == s255, "%s[255]: got %f want %f", name, vals[255], s255)
		got_sum := weighted_sum(vals)
		testing.expectf(t, got_sum == wsum, "%s wsum: got %f want %f", name, got_sum, wsum)
	}

	b_iq2_xxs: Block_IQ2_XXS
	fill_standard((cast([^]u8)&b_iq2_xxs)[:size_of(b_iq2_xxs)])
	v_iq2_xxs := dequantize_iq2_xxs(b_iq2_xxs)
	expect_vals(t, "IQ2_XXS", v_iq2_xxs[:], -20.3125, 34.9375, 6.5, -20.3125, -0.5, 40.3125, -497.265625)

	b_iq2_xs: Block_IQ2_XS
	fill_standard((cast([^]u8)&b_iq2_xs)[:size_of(b_iq2_xs)])
	v_iq2_xs := dequantize_iq2_xs(b_iq2_xs)
	expect_vals(t, "IQ2_XS", v_iq2_xs[:], -13.5, 13.5, 13.5, 9.5, -8.0625, 10.5, -306.203125)

	b_iq2_s: Block_IQ2_S
	fill_standard((cast([^]u8)&b_iq2_s)[:size_of(b_iq2_s)])
	v_iq2_s := dequantize_iq2_s(b_iq2_s)
	expect_vals(t, "IQ2_S", v_iq2_s[:], -17.1875, 17.1875, -5.5, 39.0625, -29.6875, 39.0625, -31.9375)

	b_iq3_xxs: Block_IQ3_XXS
	fill_standard((cast([^]u8)&b_iq3_xxs)[:size_of(b_iq3_xxs)])
	v_iq3_xxs := dequantize_iq3_xxs(b_iq3_xxs)
	expect_vals(t, "IQ3_XXS", v_iq3_xxs[:], -1.5, 7.75, 2.5, -1.5, -27.5, 7.5, -386.84375)

	b_iq3_s: Block_IQ3_S
	fill_standard((cast([^]u8)&b_iq3_s)[:size_of(b_iq3_s)])
	v_iq3_s := dequantize_iq3_s(b_iq3_s)
	expect_vals(t, "IQ3_S", v_iq3_s[:], -27.5, 16.5, -16.5, 49.5, -77.5, 121.5, -173.0)

	b_iq1_s: Block_IQ1_S
	fill_standard((cast([^]u8)&b_iq1_s)[:size_of(b_iq1_s)])
	v_iq1_s := dequantize_iq1_s(b_iq1_s)
	expect_vals(t, "IQ1_S", v_iq1_s[:], 0.3125, 0.3125, 0.3125, -2.1875, 0.5625, 0.3125, -31.53125)

	b_iq1_m: Block_IQ1_M
	for j in 0..<32 {
		b_iq1_m.qs[j] = u8((j*37 + 13) & 0xff)
	}
	for j in 0..<16 {
		b_iq1_m.qh[j] = u8((j*53 + 7) & 0xff)
	}
	sc := [4]u16{0x0123, 0x0456, 0x8789, 0x3abc}
	for k in 0..<4 {
		b_iq1_m.scales[2*k+0] = u8(sc[k] & 0xff)
		b_iq1_m.scales[2*k+1] = u8(sc[k] >> 8)
	}
	v_iq1_m := dequantize_iq1_m(b_iq1_m)
	expect_vals(t, "IQ1_M", v_iq1_m[:], 3.9375, -3.0625, 3.9375, 0.5625, 1.3125, 0.6875, -11.46875)
}
