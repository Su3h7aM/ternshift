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
