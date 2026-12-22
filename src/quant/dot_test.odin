package quant

import "core:math"
import "core:testing"

expect_dot_close :: proc(t: ^testing.T, got, expected: f32) {
	error := math.abs(got - expected)
	scale := math.max(math.abs(got), math.abs(expected))
	testing.expect(t, error < 1e-5 || (scale > 0 && error/scale < 1e-4))
}

make_dot_activations :: proc() -> [QK_K]f32 {
	x: [QK_K]f32
	for i in 0..<QK_K {
		x[i] = f32((i*37)%127-63)/127.0
	}
	for block in 0..<QK_K/QK8_0 {
		x[block*QK8_0] = 1.0
		x[block*QK8_0+1] = -1.0
	}
	return x
}

@(test)
test_activation_quantizers :: proc(t: ^testing.T) {
	zeros_32: [QK8_0]f32
	zero_q8_0: [1]Block_Q8_0
	quantize_row_q8_0(zeros_32[:], zero_q8_0[:])
	testing.expect_value(t, zero_q8_0[0].d, 0)
	for q in zero_q8_0[0].qs {
		testing.expect_value(t, q, 0)
	}
	zeros_256: [QK_K]f32
	zero_q8_k: [1]Block_Q8_K
	quantize_row_q8_k(zeros_256[:], zero_q8_k[:])
	testing.expect_value(t, zero_q8_k[0].d, 0.0)
	for q in zero_q8_k[0].qs {
		testing.expect_value(t, q, 0)
	}
	for sum in zero_q8_k[0].bsums {
		testing.expect_value(t, sum, 0)
	}

	x := make_dot_activations()
	q8_0: [QK_K/QK8_0]Block_Q8_0
	quantize_row_q8_0(x[:], q8_0[:])
	for block in q8_0 {
		testing.expect_value(t, block.d, f32_to_f16(f32(1.0/127.0)))
		testing.expect_value(t, block.qs[0], 127)
		testing.expect_value(t, block.qs[1], -127)
	}

	q8_k: [1]Block_Q8_K
	quantize_row_q8_k(x[:], q8_k[:])
	testing.expect_value(t, q8_k[0].d, f32(-1.0/127.0))
	testing.expect_value(t, q8_k[0].qs[0], -127)
	testing.expect_value(t, q8_k[0].qs[1], 127)
	for group in 0..<QK_K/16 {
		sum: i16
		for i in 0..<16 {
			sum += i16(q8_k[0].qs[group*16+i])
		}
		testing.expect_value(t, q8_k[0].bsums[group], sum)
	}

	negative: [QK_K]f32
	negative[0] = -1.0
	negative_q8_k: [1]Block_Q8_K
	quantize_row_q8_k(negative[:], negative_q8_k[:])
	testing.expect_value(t, negative_q8_k[0].d, f32(1.0/127.0))
	testing.expect_value(t, negative_q8_k[0].qs[0], -127)
}

@(test)
test_float_vec_dots :: proc(t: ^testing.T) {
	f32_weights: [67]f32
	activations: [67]f32
	f16_weights: [67]u16
	bf16_weights: [67]u16
	for i in 0..<67 {
		activations[i] = f32(i%11-5)/8.0
		f32_weights[i] = f32(i%7-3)/4.0
		f16_weights[i] = f32_to_f16(f32_weights[i])
		bf16_weights[i] = f32_to_bf16(f32_weights[i])
	}
	expect_dot_close(t, vec_dot_f32(f32_weights[:], activations[:]), vec_dot_f32_ref(f32_weights[:], activations[:]))
	expect_dot_close(t, vec_dot_f16_f32(f16_weights[:], activations[:]), vec_dot_f16_f32_ref(f16_weights[:], activations[:]))
	expect_dot_close(t, vec_dot_bf16_f32(bf16_weights[:], activations[:]), vec_dot_bf16_f32_ref(bf16_weights[:], activations[:]))
	zeros: [8]f32
	testing.expect_value(t, vec_dot_f32(zeros[:], zeros[:]), 0.0)
	testing.expect_value(t, vec_dot_f32_ref(zeros[:], zeros[:]), 0.0)
}

@(test)
test_q8_0_dot_and_f32_convenience :: proc(t: ^testing.T) {
	x := make_dot_activations()
	weights: [QK_K/QK8_0]Block_Q8_0
	for b in 0..<len(weights) {
		weights[b].d = f32_to_f16(0.25)
		for i in 0..<QK8_0 {
			weights[b].qs[i] = i8((i*7+b*3)%31-15)
		}
	}
	activations: [QK_K/QK8_0]Block_Q8_0
	quantize_row_q8_0(x[:], activations[:])
	got := vec_dot_q8_0_q8_0(weights[:], activations[:])
	expect_dot_close(t, got, vec_dot_q8_0_q8_0_ref(weights[:], activations[:]))
	expect_dot_close(t, vec_dot_q8_0_f32(weights[:], x[:]), got)
	dequantized: [QK_K]f32
	dequantize_row_q8_0(weights[:], dequantized[:])
	expect_dot_close(t, got, dot_f32_scalar_raw(dequantized[:], x[:]))
}

@(test)
test_k_format_dot_kernels :: proc(t: ^testing.T) {
	x := make_dot_activations()
	q8_k: [1]Block_Q8_K
	quantize_row_q8_k(x[:], q8_k[:])
	scales: [8]u8
	mins: [8]u8
	for i in 0..<8 {
		scales[i] = u8(i+1)
		mins[i] = u8(i+9)
	}
	packed := pack_test_scales_k4(scales, mins)
	q4 := [1]Block_Q4_K{Block_Q4_K{d=f32_to_f16(0.75), dmin=f32_to_f16(0.25), scales=packed}}
	q5 := [1]Block_Q5_K{Block_Q5_K{d=f32_to_f16(0.75), dmin=f32_to_f16(0.25), scales=packed}}
	q6 := [1]Block_Q6_K{Block_Q6_K{d=f32_to_f16(0.5)}}
	for i in 0..<len(q4[0].qs) {
		q4[0].qs[i] = u8((i*29)&0xff)
		q5[0].qs[i] = u8((i*17)&0xff)
	}
	for i in 0..<len(q5[0].qh) {
		q5[0].qh[i] = u8(i*13)
	}
	for i in 0..<len(q6[0].ql) {
		q6[0].ql[i] = u8(i*23)
	}
	for i in 0..<len(q6[0].qh) {
		q6[0].qh[i] = u8(i*31)
	}
	for i in 0..<len(q6[0].scales) {
		q6[0].scales[i] = i8(i-8)
	}
	expect_dot_close(t, vec_dot_q4_k_q8_k(q4[:], q8_k[:]), vec_dot_q4_k_q8_k_ref(q4[:], q8_k[:]))
	expect_dot_close(t, vec_dot_q5_k_q8_k(q5[:], q8_k[:]), vec_dot_q5_k_q8_k_ref(q5[:], q8_k[:]))
	expect_dot_close(t, vec_dot_q6_k_q8_k(q6[:], q8_k[:]), vec_dot_q6_k_q8_k_ref(q6[:], q8_k[:]))

	wd := dequantize_q4_k(q4[0])
	xd := dequantize_q8_k(q8_k[0])
	expect_dot_close(t, vec_dot_q4_k_q8_k(q4[:], q8_k[:]), dot_f32_scalar_raw(wd[:], xd[:]))
	expect_dot_close(t, vec_dot_q4_k_q8_k(q4[:], q8_k[:]), dot_f32_scalar_raw(wd[:], x[:]))
	expect_dot_close(t, vec_dot_q4_k_f32(q4[:], x[:]), vec_dot_q4_k_q8_k(q4[:], q8_k[:]))
	expect_dot_close(t, vec_dot_q5_k_f32(q5[:], x[:]), vec_dot_q5_k_q8_k(q5[:], q8_k[:]))
	expect_dot_close(t, vec_dot_q6_k_f32(q6[:], x[:]), vec_dot_q6_k_q8_k(q6[:], q8_k[:]))
	q5_dequantized := dequantize_q5_k(q5[0])
	q6_dequantized := dequantize_q6_k(q6[0])
	expect_dot_close(t, vec_dot_q5_k_q8_k(q5[:], q8_k[:]), dot_f32_scalar_raw(q5_dequantized[:], x[:]))
	expect_dot_close(t, vec_dot_q6_k_q8_k(q6[:], q8_k[:]), dot_f32_scalar_raw(q6_dequantized[:], x[:]))
}

@(test)
test_iq4_dot_kernels :: proc(t: ^testing.T) {
	x := make_dot_activations()
	q8_k: [1]Block_Q8_K
	quantize_row_q8_k(x[:], q8_k[:])
	ixs := [1]Block_IQ4_XS{Block_IQ4_XS{d=f32_to_f16(0.5)}}
	for ib in 0..<8 {
		ls := u8(16+ib)
		ixs[0].scales_l[ib/2] |= (ls&0x0f) << u8(4*(ib%2))
		ixs[0].scales_h |= u16((ls>>4)&0x03) << u16(2*ib)
		for j in 0..<16 {
			ixs[0].qs[ib*16+j] = u8((ib*5+j*3)&0xff)
		}
	}
	expect_dot_close(t, vec_dot_iq4_xs_q8_k(ixs[:], q8_k[:]), vec_dot_iq4_xs_q8_k_ref(ixs[:], q8_k[:]))
	expect_dot_close(t, vec_dot_iq4_xs_f32(ixs[:], x[:]), vec_dot_iq4_xs_q8_k(ixs[:], q8_k[:]))
	ixs_dequantized := dequantize_iq4_xs(ixs[0])
	expect_dot_close(t, vec_dot_iq4_xs_q8_k(ixs[:], q8_k[:]), dot_f32_scalar_raw(ixs_dequantized[:], x[:]))

	iq4: [QK_K/QK4_NL]Block_IQ4_NL
	for b in 0..<len(iq4) {
		iq4[b].d = f32_to_f16(0.75)
		for j in 0..<len(iq4[b].qs) {
			iq4[b].qs[j] = u8((j*7+b*11)&0xff)
		}
	}
	q8_0: [QK_K/QK8_0]Block_Q8_0
	quantize_row_q8_0(x[:], q8_0[:])
	expect_dot_close(t, vec_dot_iq4_nl_q8_0(iq4[:], q8_0[:]), vec_dot_iq4_nl_q8_0_ref(iq4[:], q8_0[:]))
	expect_dot_close(t, vec_dot_iq4_nl_f32(iq4[:], x[:]), vec_dot_iq4_nl_q8_0(iq4[:], q8_0[:]))
	dequantized: [QK_K]f32
	dequantize_row_iq4_nl(iq4[:], dequantized[:])
	expect_dot_close(t, vec_dot_iq4_nl_q8_0(iq4[:], q8_0[:]), dot_f32_scalar_raw(dequantized[:], x[:]))
}

@(test)
test_iq_lowbit_dot_kernels :: proc(t: ^testing.T) {
	fill_std :: proc(dst: []u8) {
		dst[0] = 0x00
		dst[1] = 0x38
		for j in 2..<len(dst) {
			dst[j] = u8((j*37 + 19) & 0xff)
		}
	}
	x := make_dot_activations()
	q8_k: [1]Block_Q8_K
	quantize_row_q8_k(x[:], q8_k[:])

	b2xxs: [1]Block_IQ2_XXS
	fill_std((cast([^]u8)&b2xxs[0])[:size_of(Block_IQ2_XXS)])
	expect_dot_close(t, vec_dot_iq2_xxs_q8_k(b2xxs[:], q8_k[:]), vec_dot_iq2_xxs_q8_k_ref(b2xxs[:], q8_k[:]))
	expect_dot_close(t, vec_dot_iq2_xxs_f32(b2xxs[:], x[:]), vec_dot_iq2_xxs_q8_k(b2xxs[:], q8_k[:]))

	b2xs: [1]Block_IQ2_XS
	fill_std((cast([^]u8)&b2xs[0])[:size_of(Block_IQ2_XS)])
	expect_dot_close(t, vec_dot_iq2_xs_q8_k(b2xs[:], q8_k[:]), vec_dot_iq2_xs_q8_k_ref(b2xs[:], q8_k[:]))
	expect_dot_close(t, vec_dot_iq2_xs_f32(b2xs[:], x[:]), vec_dot_iq2_xs_q8_k(b2xs[:], q8_k[:]))

	b2s: [1]Block_IQ2_S
	fill_std((cast([^]u8)&b2s[0])[:size_of(Block_IQ2_S)])
	expect_dot_close(t, vec_dot_iq2_s_q8_k(b2s[:], q8_k[:]), vec_dot_iq2_s_q8_k_ref(b2s[:], q8_k[:]))
	expect_dot_close(t, vec_dot_iq2_s_f32(b2s[:], x[:]), vec_dot_iq2_s_q8_k(b2s[:], q8_k[:]))

	b3xxs: [1]Block_IQ3_XXS
	fill_std((cast([^]u8)&b3xxs[0])[:size_of(Block_IQ3_XXS)])
	expect_dot_close(t, vec_dot_iq3_xxs_q8_k(b3xxs[:], q8_k[:]), vec_dot_iq3_xxs_q8_k_ref(b3xxs[:], q8_k[:]))
	expect_dot_close(t, vec_dot_iq3_xxs_f32(b3xxs[:], x[:]), vec_dot_iq3_xxs_q8_k(b3xxs[:], q8_k[:]))

	b3s: [1]Block_IQ3_S
	fill_std((cast([^]u8)&b3s[0])[:size_of(Block_IQ3_S)])
	expect_dot_close(t, vec_dot_iq3_s_q8_k(b3s[:], q8_k[:]), vec_dot_iq3_s_q8_k_ref(b3s[:], q8_k[:]))
	expect_dot_close(t, vec_dot_iq3_s_f32(b3s[:], x[:]), vec_dot_iq3_s_q8_k(b3s[:], q8_k[:]))

	b1s: [1]Block_IQ1_S
	fill_std((cast([^]u8)&b1s[0])[:size_of(Block_IQ1_S)])
	expect_dot_close(t, vec_dot_iq1_s_q8_k(b1s[:], q8_k[:]), vec_dot_iq1_s_q8_k_ref(b1s[:], q8_k[:]))
	expect_dot_close(t, vec_dot_iq1_s_f32(b1s[:], x[:]), vec_dot_iq1_s_q8_k(b1s[:], q8_k[:]))

	b1m: [1]Block_IQ1_M
	for j in 0..<32 {
		b1m[0].qs[j] = u8((j*37 + 13) & 0xff)
	}
	for j in 0..<16 {
		b1m[0].qh[j] = u8((j*53 + 7) & 0xff)
	}
	sc := [4]u16{0x0123, 0x0456, 0x8789, 0x3abc}
	for k in 0..<4 {
		b1m[0].scales[2*k+0] = u8(sc[k] & 0xff)
		b1m[0].scales[2*k+1] = u8(sc[k] >> 8)
	}
	expect_dot_close(t, vec_dot_iq1_m_q8_k(b1m[:], q8_k[:]), vec_dot_iq1_m_q8_k_ref(b1m[:], q8_k[:]))
	expect_dot_close(t, vec_dot_iq1_m_f32(b1m[:], x[:]), vec_dot_iq1_m_q8_k(b1m[:], q8_k[:]))
}

@(test)
test_ptq1_dequant_and_dot_parity :: proc(t: ^testing.T) {
	testing.expect_value(t, size_of(Block_PTQ1_0), 28)
	testing.expect_value(t, size_of(Block_PTQ1_S), 36)

	// Verify exact trit unpacking order across all 3 stages: qs[0..15], qs[16..23], qh[0..1].
	order_b := Block_PTQ1_0{d = f32_to_f16(1.0)}
	for i in 0..<24 {
		order_b.qs[i] = u8((i*29 + 17) & 0xff)
	}
	order_b.qh[0] = 0x5d
	order_b.qh[1] = 0xb2
	order_vals := dequantize_ptq1_0(order_b)
	pow3 := [5]u8{1, 3, 9, 27, 81}
	idx := 0
	for nn in 0..<5 {
		for m in 0..<16 {
			want := f32(i8((u16(order_b.qs[m]*pow3[nn])*3)>>8) - 1)
			testing.expect_value(t, order_vals[idx], want)
			idx += 1
		}
	}
	for nn in 0..<5 {
		for m in 0..<8 {
			want := f32(i8((u16(order_b.qs[16+m]*pow3[nn])*3)>>8) - 1)
			testing.expect_value(t, order_vals[idx], want)
			idx += 1
		}
	}
	for nn in 0..<4 {
		for h in 0..<2 {
			want := f32(i8((u16(order_b.qh[h]*pow3[nn])*3)>>8) - 1)
			testing.expect_value(t, order_vals[idx], want)
			idx += 1
		}
	}
	testing.expect_value(t, idx, QK_PTQ1)

	// Verify PTQ1_S_STEP_TABLE scaling for all 4 codes x used = 0..4 (20 groups = elements 0..79).
	find_5trit_byte :: proc(trits: [5]i8) -> u8 {
		pow3_local := [5]u8{1, 3, 9, 27, 81}
		for candidate in 0..<256 {
			b := u8(candidate)
			match := true
			for nn in 0..<5 {
				t_val := i8((u16(b*pow3_local[nn])*3)>>8) - 1
				if t_val != trits[nn] {
					match = false
					break
				}
			}
			if match {
				return b
			}
		}
		unreachable()
	}

	desired: [128]i8
	step_b := Block_PTQ1_S{d = f32_to_f16(0.5)}
	for code in 0..<4 {
		for used in 0..<5 {
			g := code*5 + used
			step_b.st[g>>2] |= u8(code) << u32(2*(g&3))
			for e in 0..<used {
				desired[4*g+e] = e%2 == 0 ? 1 : -1
			}
		}
	}
	for m in 0..<16 {
		trits := [5]i8{desired[m], desired[16+m], desired[32+m], desired[48+m], desired[64+m]}
		step_b.qs[m] = find_5trit_byte(trits)
	}
	step_vals := dequantize_ptq1_s(step_b)
	for code in 0..<4 {
		for used in 0..<5 {
			g := code*5 + used
			scale := 0.5 * PTQ1_S_STEP_TABLE[5*code+used]
			for e in 0..<4 {
				testing.expect_value(t, step_vals[4*g+e], scale*f32(desired[4*g+e]))
			}
		}
	}

	// Verify vec_dot_ptq1_0 and vec_dot_ptq1_s parity against f32 reference dot over 2 blocks.
	x := make_dot_activations()
	w0 := [2]Block_PTQ1_0{
		order_b,
		{d = f32_to_f16(-0.75), qs = order_b.qs, qh = order_b.qh},
	}
	w0_deq: [QK_K]f32
	dequantize_row_ptq1_0(w0[:], w0_deq[:])
	expect_dot_close(t, vec_dot_ptq1_0(w0[:], x[:]), dot_f32_scalar_raw(w0_deq[:], x[:]))

	ws_second := step_b
	ws_second.d = f32_to_f16(0.25)
	for i in 0..<8 {
		ws_second.st[i] = u8((i*73 + 19) & 0xff)
	}
	for i in 16..<24 {
		ws_second.qs[i] = u8((i*41 + 7) & 0xff)
	}
	ws_second.qh = {0x93, 0x2c}
	ws := [2]Block_PTQ1_S{step_b, ws_second}
	ws_deq: [QK_K]f32
	dequantize_row_ptq1_s(ws[:], ws_deq[:])
	expect_dot_close(t, vec_dot_ptq1_s(ws[:], x[:]), dot_f32_scalar_raw(ws_deq[:], x[:]))

	// Verify Q8_0 SIMD dot kernels match dequantized Q8_0 dot tightly and f32 dot within Q8_0 tolerance.
	x_q8_0: [QK_K/QK8_0]Block_Q8_0
	quantize_row_q8_0(x[:], x_q8_0[:])
	x_q8_deq: [QK_K]f32
	dequantize_row_q8_0(x_q8_0[:], x_q8_deq[:])

	got_p0_q8 := vec_dot_ptq1_0_q8_0(w0[:], x_q8_0[:])
	ref_p0_q8 := dot_f32_scalar_raw(w0_deq[:], x_q8_deq[:])
	ref_p0_f32 := dot_f32_scalar_raw(w0_deq[:], x[:])
	expect_dot_close(t, got_p0_q8, ref_p0_q8)
	err_p0 := math.abs(got_p0_q8 - ref_p0_f32)
	testing.expect(t, err_p0 < 1e-3 || err_p0/math.abs(ref_p0_f32) < 1e-2)

	got_ps_q8 := vec_dot_ptq1_s_q8_0(ws[:], x_q8_0[:])
	ref_ps_q8 := dot_f32_scalar_raw(ws_deq[:], x_q8_deq[:])
	ref_ps_f32 := dot_f32_scalar_raw(ws_deq[:], x[:])
	expect_dot_close(t, got_ps_q8, ref_ps_q8)
	err_ps := math.abs(got_ps_q8 - ref_ps_f32)
	testing.expect(t, err_ps < 1e-3 || err_ps/math.abs(ref_ps_f32) < 1e-2)
}
