package quant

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
