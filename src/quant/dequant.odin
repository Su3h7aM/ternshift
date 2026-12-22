package quant

get_scale_min_k4 :: proc(j: int, scales: [K_SCALE_SIZE]u8) -> (scale, min: i32) {
	if j < 4 {
		return i32(scales[j]&0x3f), i32(scales[j+4]&0x3f)
	}
	return i32((scales[j+4]&0x0f)|((scales[j-4]>>6)<<4)),
		i32((scales[j+4]>>4)|((scales[j]>>6)<<4))
}

dequantize_q8_0 :: proc(block: Block_Q8_0) -> [QK8_0]f32 {
	dst: [QK8_0]f32
	d := f16_to_f32(block.d)
	for i in 0..<QK8_0 {
		dst[i] = d*f32(block.qs[i])
	}
	return dst
}

dequantize_q4_0 :: proc(block: Block_Q4_0) -> [QK8_0]f32 {
	dst: [QK8_0]f32
	d := f16_to_f32(block.d)
	for i in 0..<QK8_0/2 {
		dst[i] = d*f32(i32(block.qs[i]&0x0f)-8)
		dst[i+16] = d*f32(i32(block.qs[i]>>4)-8)
	}
	return dst
}

dequantize_q4_1 :: proc(block: Block_Q4_1) -> [QK8_0]f32 {
	dst: [QK8_0]f32
	d, m := f16_to_f32(block.d), f16_to_f32(block.m)
	for i in 0..<QK8_0/2 {
		dst[i] = d*f32(block.qs[i]&0x0f)+m
		dst[i+16] = d*f32(block.qs[i]>>4)+m
	}
	return dst
}

dequantize_q5_0 :: proc(block: Block_Q5_0) -> [QK8_0]f32 {
	dst: [QK8_0]f32
	d := f16_to_f32(block.d)
	for i in 0..<QK8_0/2 {
		lo, hi := i32(block.qs[i]&0x0f), i32(block.qs[i]>>4)
		if block.qh&(u32(1)<<u32(i)) != 0 { lo += 16 }
		if block.qh&(u32(1)<<u32(i+16)) != 0 { hi += 16 }
		dst[i], dst[i+16] = d*f32(lo-16), d*f32(hi-16)
	}
	return dst
}

dequantize_q5_1 :: proc(block: Block_Q5_1) -> [QK8_0]f32 {
	dst: [QK8_0]f32
	d, m := f16_to_f32(block.d), f16_to_f32(block.m)
	for i in 0..<QK8_0/2 {
		lo, hi := i32(block.qs[i]&0x0f), i32(block.qs[i]>>4)
		if block.qh&(u32(1)<<u32(i)) != 0 { lo += 16 }
		if block.qh&(u32(1)<<u32(i+16)) != 0 { hi += 16 }
		dst[i], dst[i+16] = d*f32(lo)+m, d*f32(hi)+m
	}
	return dst
}

dequantize_q1_0 :: proc(block: Block_Q1_0) -> [128]f32 {
	dst: [128]f32
	scale := f16_to_f32(block.d)
	for &value, index in dst {
		value = block.qs[index/8] & (1 << uint(index%8)) != 0 ? scale : -scale
	}
	return dst
}

dequantize_q2_0 :: proc(block: Block_Q2_0) -> [64]f32 {
	dst: [64]f32
	scale := f16_to_f32(block.d)
	for &value, index in dst {
		code := (block.qs[index/4] >> uint(2*(index%4))) & 3
		value = (f32(code)-1)*scale
	}
	return dst
}

dequantize_tq1_0 :: proc(block: Block_TQ1_0) -> [QK_K]f32 {
	dst: [QK_K]f32
	scale := f16_to_f32(block.d)
	offset := 0
	qs, qh := block.qs, block.qh
	groups := [3][]u8{qs[:32], qs[32:], qh[:]}
	for group in groups {
		power := u8(1)
		for _ in 0..<(len(group) == 4 ? 4 : 5) {
			for packed in group {
				digit := (u16(packed*power)*3) >> 8
				dst[offset] = (f32(digit)-1)*scale
				offset += 1
			}
			power *= 3
		}
	}
	return dst
}

dequantize_tq2_0 :: proc(block: Block_TQ2_0) -> [QK_K]f32 {
	dst: [QK_K]f32
	scale := f16_to_f32(block.d)
	for &value, index in dst {
		packed := block.qs[(index/128)*32 + index%32]
		code := (packed >> uint(2*((index/32)%4))) & 3
		value = (f32(code)-1)*scale
	}
	return dst
}

@(rodata, private)
PTQ1_POW3 := [5]u8{1, 3, 9, 27, 81}

// Per-(code, used) step multipliers for PTQ1_S (4 codes x 0..4 non-zero trits per 4-weight group).
@(rodata)
PTQ1_S_STEP_TABLE := [20]f32{
	5.212848e-01, 5.212848e-01, 6.6149724e-01, 7.236136e-01, 7.606424e-01,
	8.9164203e-01, 8.9164203e-01, 9.2337936e-01, 9.374395e-01, 9.4582105e-01,
	1.310256e+00, 1.310256e+00, 1.2193841e+00, 1.1791264e+00, 1.155128e+00,
	1.8389428e+00, 1.8389428e+00, 1.5932221e+00, 1.4843639e+00, 1.4194714e+00,
}

@(private)
unpack_ptq1_trits :: proc(qs: [24]u8, qh: [2]u8) -> [QK_PTQ1]i8 {
	q: [QK_PTQ1]i8
	o := 0
	for nn in 0..<5 {
		for m in 0..<16 {
			v := qs[m] * PTQ1_POW3[nn]
			xi := (u16(v) * 3) >> 8
			q[o] = i8(xi) - 1
			o += 1
		}
	}
	for nn in 0..<5 {
		for m in 0..<8 {
			v := qs[16 + m] * PTQ1_POW3[nn]
			xi := (u16(v) * 3) >> 8
			q[o] = i8(xi) - 1
			o += 1
		}
	}
	for nn in 0..<4 {
		for h in 0..<2 {
			v := qh[h] * PTQ1_POW3[nn]
			xi := (u16(v) * 3) >> 8
			q[o] = i8(xi) - 1
			o += 1
		}
	}
	assert(o == QK_PTQ1)
	return q
}

dequantize_ptq1_0 :: proc(block: Block_PTQ1_0) -> [QK_PTQ1]f32 {
	dst: [QK_PTQ1]f32
	q := unpack_ptq1_trits(block.qs, block.qh)
	scale := f16_to_f32(block.d)
	for e in 0..<QK_PTQ1 {
		dst[e] = scale * f32(q[e])
	}
	return dst
}

dequantize_ptq1_s :: proc(block: Block_PTQ1_S) -> [QK_PTQ1]f32 {
	dst: [QK_PTQ1]f32
	q := unpack_ptq1_trits(block.qs, block.qh)
	d := f16_to_f32(block.d)
	for g in 0..<32 {
		code := int((block.st[g >> 2] >> u32(2 * (g & 3))) & 3)
		used := 0
		for e in 0..<4 {
			if q[4*g + e] != 0 {
				used += 1
			}
		}
		scale := d * PTQ1_S_STEP_TABLE[5*code + used]
		for e in 0..<4 {
			dst[4*g + e] = scale * f32(q[4*g + e])
		}
	}
	return dst
}

@(private)
e4m3_magnitude :: proc(bits: u8) -> f32 {
	exponent := u32(bits >> 3) & 15
	mantissa := u32(bits & 7)
	if exponent == 0 {
		return f32(mantissa)/512
	}
	return transmute(f32)(((exponent+120) << 23) | (mantissa << 20))
}

f8_e4m3_to_f32 :: proc(bits: u8) -> f32 {
	if bits & 127 == 127 {
		return transmute(f32)u32(0x7fc00000)
	}
	magnitude := e4m3_magnitude(bits)
	return bits & 128 != 0 ? -magnitude : magnitude
}

@(private)
decode_fp4 :: proc(packed: []u8, half_scale: f32, dst: []f32) {
	levels := [16]f32{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
	for pair, index in packed {
		dst[index] = levels[pair & 15]*half_scale
		dst[index+len(packed)] = levels[pair >> 4]*half_scale
	}
}

dequantize_mxfp4 :: proc(block: Block_MXFP4) -> [32]f32 {
	dst: [32]f32
	exponent := u32(block.exponent)
	bits := exponent < 2 ? u32(0x00200000) << exponent : (exponent-1) << 23
	qs := block.qs
	decode_fp4(qs[:], transmute(f32)bits, dst[:])
	return dst
}

dequantize_nvfp4 :: proc(block: Block_NVFP4) -> [64]f32 {
	dst: [64]f32
	qs := block.qs
	for bits, group in block.scales {
		scale := bits == 127 ? f32(0) : e4m3_magnitude(bits)
		decode_fp4(qs[group*8:][:8], scale*0.5, dst[group*16:][:16])
	}
	return dst
}

dequantize_q8_1 :: proc(block: Block_Q8_1) -> [QK8_0]f32 {
	dst: [QK8_0]f32
	d := f16_to_f32(block.d)
	for i in 0..<QK8_0 {
		dst[i] = d*f32(block.qs[i])
	}
	return dst
}

dequantize_q2_k :: proc(block: Block_Q2_K) -> [QK_K]f32 {
	dst: [QK_K]f32
	d, dmin := f16_to_f32(block.d), f16_to_f32(block.dmin)
	for index in 0..<QK_K {
		scale := block.scales[index/16]
		packed := block.qs[index/128*32+index%32]
		value := (packed >> u8(index/32%4*2)) & 3
		dst[index] = d*f32(scale&15)*f32(value)-dmin*f32(scale>>4)
	}
	return dst
}

dequantize_q3_k :: proc(block: Block_Q3_K) -> [QK_K]f32 {
	dst: [QK_K]f32
	d := f16_to_f32(block.d)
	for group in 0..<16 {
		low := (block.scales[group%8] >> u8(4*(group/8)))&15
		high := (block.scales[8+group%4] >> u8(2*(group/4)))&3
		scale := f32(i32(low | (high<<4))-32)
		base := group*16
		for index in base..<base+16 {
			lane := index%32
			packed := block.qs[group/8*32+lane]
			value := i32((packed >> u8(2*(group/2%4)))&3)
			if block.hmask[lane]&(u8(1)<<u8(group/2)) == 0 {
				value -= 4
			}
			dst[index] = d*scale*f32(value)
		}
	}
	return dst
}

dequantize_q4_k :: proc(block: Block_Q4_K) -> [QK_K]f32 {
	dst: [QK_K]f32
	d := f16_to_f32(block.d)
	dmin := f16_to_f32(block.dmin)
	for chunk in 0..<4 {
		scale0, min0 := get_scale_min_k4(chunk*2, block.scales)
		scale1, min1 := get_scale_min_k4(chunk*2+1, block.scales)
		qbase := chunk*32
		ybase := chunk*64
		for i in 0..<32 {
			q := block.qs[qbase+i]
			dst[ybase+i] = d*f32(scale0)*f32(q&0x0f)-dmin*f32(min0)
			dst[ybase+i+32] = d*f32(scale1)*f32(q>>4)-dmin*f32(min1)
		}
	}
	return dst
}

dequantize_q5_k :: proc(block: Block_Q5_K) -> [QK_K]f32 {
	dst: [QK_K]f32
	d := f16_to_f32(block.d)
	dmin := f16_to_f32(block.dmin)
	for chunk in 0..<4 {
		scale0, min0 := get_scale_min_k4(chunk*2, block.scales)
		scale1, min1 := get_scale_min_k4(chunk*2+1, block.scales)
		qbase := chunk*32
		ybase := chunk*64
		high0 := u8(1) << u8(2*chunk)
		high1 := u8(2) << u8(2*chunk)
		for i in 0..<32 {
			q := block.qs[qbase+i]
			high := block.qh[i]
			q0 := i32(q&0x0f)
			q1 := i32(q>>4)
			if high&high0 != 0 {
				q0 += 16
			}
			if high&high1 != 0 {
				q1 += 16
			}
			dst[ybase+i] = d*f32(scale0)*f32(q0)-dmin*f32(min0)
			dst[ybase+i+32] = d*f32(scale1)*f32(q1)-dmin*f32(min1)
		}
	}
	return dst
}

dequantize_q6_k :: proc(block: Block_Q6_K) -> [QK_K]f32 {
	dst: [QK_K]f32
	d := f16_to_f32(block.d)
	for half in 0..<2 {
		qlbase := half*64
		qhbase := half*32
		scbase := half*8
		ybase := half*128
		for l in 0..<32 {
			is := l/16
			ql0 := block.ql[qlbase+l]
			ql1 := block.ql[qlbase+l+32]
			qh := block.qh[qhbase+l]
			q1 := i32((ql0&0x0f)|((qh&0x03)<<4))-32
			q2 := i32((ql1&0x0f)|(((qh>>2)&0x03)<<4))-32
			q3 := i32((ql0>>4)|(((qh>>4)&0x03)<<4))-32
			q4 := i32((ql1>>4)|(((qh>>6)&0x03)<<4))-32
			dst[ybase+l] = d*f32(block.scales[scbase+is])*f32(q1)
			dst[ybase+l+32] = d*f32(block.scales[scbase+is+2])*f32(q2)
			dst[ybase+l+64] = d*f32(block.scales[scbase+is+4])*f32(q3)
			dst[ybase+l+96] = d*f32(block.scales[scbase+is+6])*f32(q4)
		}
	}
	return dst
}

dequantize_q8_k :: proc(block: Block_Q8_K) -> [QK_K]f32 {
	dst: [QK_K]f32
	for i in 0..<QK_K {
		dst[i] = block.d*f32(block.qs[i])
	}
	return dst
}

dequantize_iq4_nl :: proc(block: Block_IQ4_NL) -> [QK4_NL]f32 {
	dst: [QK4_NL]f32
	d := f16_to_f32(block.d)
	for i in 0..<QK4_NL/2 {
		q := block.qs[i]
		dst[i] = d*f32(KVALUES_IQ4NL[q&0x0f])
		dst[i+QK4_NL/2] = d*f32(KVALUES_IQ4NL[q>>4])
	}
	return dst
}

dequantize_iq4_xs :: proc(block: Block_IQ4_XS) -> [QK_K]f32 {
	dst: [QK_K]f32
	d := f16_to_f32(block.d)
	for ib in 0..<8 {
		ls := ((block.scales_l[ib/2]>>(u8(4*(ib%2))))&0x0f)|u8(((block.scales_h>>(u16(2*ib)))&0x03)<<4)
		dl := d*f32(i32(ls)-32)
		qbase := ib*16
		ybase := ib*32
		for j in 0..<16 {
			q := block.qs[qbase+j]
			dst[ybase+j] = dl*f32(KVALUES_IQ4NL[q&0x0f])
			dst[ybase+j+16] = dl*f32(KVALUES_IQ4NL[q>>4])
		}
	}
	return dst
}

dequantize_iq2_xxs :: proc(block: Block_IQ2_XXS) -> [QK_K]f32 {
	dst: [QK_K]f32
	d := f16_to_f32(block.d)
	for ib32 in 0..<QK_K/32 {
		aux0 := u32(block.qs[4*ib32+0]) | (u32(block.qs[4*ib32+1]) << 16)
		aux1 := u32(block.qs[4*ib32+2]) | (u32(block.qs[4*ib32+3]) << 16)
		db := d*(0.5 + f32(aux1>>28))*0.25
		for l in 0..<4 {
			grid := IQ2XXS_GRID[(aux0>>u32(8*l))&0xff]
			signs := KSIGNS_IQ2XS[(aux1>>u32(7*l))&127]
			ybase := ib32*32 + l*8
			for j in 0..<8 {
				g := f32(u8((grid>>u64(8*j))&0xff))
				dst[ybase+j] = db*g*(signs&KMASK_IQ2XS[j] != 0 ? -1.0 : 1.0)
			}
		}
	}
	return dst
}

dequantize_iq2_xs :: proc(block: Block_IQ2_XS) -> [QK_K]f32 {
	dst: [QK_K]f32
	d := f16_to_f32(block.d)
	for ib32 in 0..<QK_K/32 {
		db := [2]f32{
			d*(0.5 + f32(block.scales[ib32]&0x0f))*0.25,
			d*(0.5 + f32(block.scales[ib32]>>4))*0.25,
		}
		for l in 0..<4 {
			q := block.qs[4*ib32+l]
			grid := IQ2XS_GRID[q&511]
			signs := KSIGNS_IQ2XS[q>>9]
			dl := db[l/2]
			ybase := ib32*32 + l*8
			for j in 0..<8 {
				g := f32(u8((grid>>u64(8*j))&0xff))
				dst[ybase+j] = dl*g*(signs&KMASK_IQ2XS[j] != 0 ? -1.0 : 1.0)
			}
		}
	}
	return dst
}

dequantize_iq2_s :: proc(block: Block_IQ2_S) -> [QK_K]f32 {
	dst: [QK_K]f32
	d := f16_to_f32(block.d)
	for ib32 in 0..<QK_K/32 {
		db := [2]f32{
			d*(0.5 + f32(block.scales[ib32]&0x0f))*0.25,
			d*(0.5 + f32(block.scales[ib32]>>4))*0.25,
		}
		qh := u32(block.qh[ib32])
		for l in 0..<4 {
			dl := db[l/2]
			gidx := u32(block.qs[4*ib32+l]) | ((qh << u32(8-2*l)) & 0x300)
			grid := IQ2S_GRID[gidx]
			signs := block.qs[QK_K/8+4*ib32+l]
			ybase := ib32*32 + l*8
			for j in 0..<8 {
				g := f32(u8((grid>>u64(8*j))&0xff))
				dst[ybase+j] = dl*g*(signs&KMASK_IQ2XS[j] != 0 ? -1.0 : 1.0)
			}
		}
	}
	return dst
}

dequantize_iq3_xxs :: proc(block: Block_IQ3_XXS) -> [QK_K]f32 {
	dst: [QK_K]f32
	d := f16_to_f32(block.d)
	for ib32 in 0..<QK_K/32 {
		sbase := QK_K/4 + 4*ib32
		aux32 := u32(block.qs[sbase+0]) |
			(u32(block.qs[sbase+1]) << 8) |
			(u32(block.qs[sbase+2]) << 16) |
			(u32(block.qs[sbase+3]) << 24)
		db := d*(0.5 + f32(aux32>>28))*0.5
		for l in 0..<4 {
			signs := KSIGNS_IQ2XS[(aux32>>u32(7*l))&127]
			grid1 := IQ3XXS_GRID[block.qs[8*ib32+2*l+0]]
			grid2 := IQ3XXS_GRID[block.qs[8*ib32+2*l+1]]
			ybase := ib32*32 + l*8
			for j in 0..<4 {
				g1 := f32(u8((grid1>>u32(8*j))&0xff))
				g2 := f32(u8((grid2>>u32(8*j))&0xff))
				dst[ybase+j+0] = db*g1*(signs&KMASK_IQ2XS[j+0] != 0 ? -1.0 : 1.0)
				dst[ybase+j+4] = db*g2*(signs&KMASK_IQ2XS[j+4] != 0 ? -1.0 : 1.0)
			}
		}
	}
	return dst
}

dequantize_iq3_s :: proc(block: Block_IQ3_S) -> [QK_K]f32 {
	dst: [QK_K]f32
	d := f16_to_f32(block.d)
	for ib32 in 0..<QK_K/32 {
		sc_byte := block.scales[ib32/2]
		sc := (sc_byte & 0x0f) if ib32%2 == 0 else (sc_byte >> 4)
		db := d*f32(1 + 2*int(sc))
		qh := u32(block.qh[ib32])
		for l in 0..<4 {
			g1 := IQ3S_GRID[u32(block.qs[8*ib32+2*l+0]) | ((qh << u32(8-2*l)) & 256)]
			g2 := IQ3S_GRID[u32(block.qs[8*ib32+2*l+1]) | ((qh << u32(7-2*l)) & 256)]
			signs := block.signs[4*ib32+l]
			ybase := ib32*32 + l*8
			for j in 0..<4 {
				v1 := f32(u8((g1>>u32(8*j))&0xff))
				v2 := f32(u8((g2>>u32(8*j))&0xff))
				dst[ybase+j+0] = db*v1*(signs&KMASK_IQ2XS[j+0] != 0 ? -1.0 : 1.0)
				dst[ybase+j+4] = db*v2*(signs&KMASK_IQ2XS[j+4] != 0 ? -1.0 : 1.0)
			}
		}
	}
	return dst
}

dequantize_iq1_s :: proc(block: Block_IQ1_S) -> [QK_K]f32 {
	dst: [QK_K]f32
	d := f16_to_f32(block.d)
	for ib in 0..<8 {
		qh := block.qh[ib]
		dl := d * f32(2*((qh >> 12) & 7) + 1)
		delta := -IQ1S_DELTA if (qh & 0x8000) != 0 else IQ1S_DELTA
		qs_base := ib * 4
		for l in 0..<4 {
			idx := u16(block.qs[qs_base+l]) | (((qh >> u16(3*l)) & 7) << 8)
			grid := IQ1S_GRID[idx]
			ybase := ib*32 + l*8
			for j in 0..<8 {
				g := i8(u8((grid >> u64(8*j)) & 0xff))
				dst[ybase+j] = dl * (f32(g) + delta)
			}
		}
	}
	return dst
}

dequantize_iq1_m :: proc(block: Block_IQ1_M) -> [QK_K]f32 {
	dst: [QK_K]f32
	sc: [4]u16
	for k in 0..<4 {
		sc[k] = u16(block.scales[2*k+0]) | (u16(block.scales[2*k+1]) << 8)
	}
	d_u16 := (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000)
	d := f16_to_f32(d_u16)
	for ib in 0..<QK_K/32 {
		sc_w := sc[ib/2]
		dl1 := d*f32(2*int((sc_w>>u16(6*(ib%2)+0))&0x7) + 1)
		dl2 := d*f32(2*int((sc_w>>u16(6*(ib%2)+3))&0x7) + 1)
		qh0 := block.qh[2*ib+0]
		qh1 := block.qh[2*ib+1]
		idx := [4]u32{
			u32(block.qs[4*ib+0]) | ((u32(qh0) << 8) & 0x700),
			u32(block.qs[4*ib+1]) | ((u32(qh0) << 4) & 0x700),
			u32(block.qs[4*ib+2]) | ((u32(qh1) << 8) & 0x700),
			u32(block.qs[4*ib+3]) | ((u32(qh1) << 4) & 0x700),
		}
		delta := [4]f32{
			qh0&0x08 != 0 ? -IQ1M_DELTA : IQ1M_DELTA,
			qh0&0x80 != 0 ? -IQ1M_DELTA : IQ1M_DELTA,
			qh1&0x08 != 0 ? -IQ1M_DELTA : IQ1M_DELTA,
			qh1&0x80 != 0 ? -IQ1M_DELTA : IQ1M_DELTA,
		}
		for l in 0..<4 {
			dl := dl1 if l < 2 else dl2
			grid := IQ1S_GRID[idx[l]]
			ybase := ib*32 + l*8
			for j in 0..<8 {
				g := i8(u8((grid>>u64(8*j))&0xff))
				dst[ybase+j] = dl*(f32(g) + delta[l])
			}
		}
	}
	return dst
}

dequantize_row_f32 :: proc(src, dst: []f32) {
	assert(len(src) == len(dst))
	copy(dst, src)
}

dequantize_row_f16 :: proc(src: []u16, dst: []f32) {
	assert(len(src) == len(dst))
	for value, i in src {
		dst[i] = f16_to_f32(value)
	}
}

dequantize_row_bf16 :: proc(src: []u16, dst: []f32) {
	assert(len(src) == len(dst))
	for value, i in src {
		dst[i] = bf16_to_f32(value)
	}
}

dequantize_row_q8_0 :: proc(src: []Block_Q8_0, dst: []f32) {
	assert(len(dst) == len(src)*QK8_0)
	for block, i in src {
		values := dequantize_q8_0(block)
		copy(dst[i*QK8_0:], values[:])
	}
}

dequantize_row_q4_k :: proc(src: []Block_Q4_K, dst: []f32) {
	assert(len(dst) == len(src)*QK_K)
	for block, i in src {
		values := dequantize_q4_k(block)
		copy(dst[i*QK_K:], values[:])
	}
}

dequantize_row_q5_k :: proc(src: []Block_Q5_K, dst: []f32) {
	assert(len(dst) == len(src)*QK_K)
	for block, i in src {
		values := dequantize_q5_k(block)
		copy(dst[i*QK_K:], values[:])
	}
}

dequantize_row_q6_k :: proc(src: []Block_Q6_K, dst: []f32) {
	assert(len(dst) == len(src)*QK_K)
	for block, i in src {
		values := dequantize_q6_k(block)
		copy(dst[i*QK_K:], values[:])
	}
}

dequantize_row_q8_k :: proc(src: []Block_Q8_K, dst: []f32) {
	assert(len(dst) == len(src)*QK_K)
	for block, i in src {
		values := dequantize_q8_k(block)
		copy(dst[i*QK_K:], values[:])
	}
}

dequantize_row_iq4_nl :: proc(src: []Block_IQ4_NL, dst: []f32) {
	assert(len(dst) == len(src)*QK4_NL)
	for block, i in src {
		values := dequantize_iq4_nl(block)
		copy(dst[i*QK4_NL:], values[:])
	}
}

dequantize_row_iq4_xs :: proc(src: []Block_IQ4_XS, dst: []f32) {
	assert(len(dst) == len(src)*QK_K)
	for block, i in src {
		values := dequantize_iq4_xs(block)
		copy(dst[i*QK_K:], values[:])
	}
}

dequantize_row_iq2_xxs :: proc(src: []Block_IQ2_XXS, dst: []f32) {
	assert(len(dst) == len(src)*QK_K)
	for block, i in src {
		values := dequantize_iq2_xxs(block)
		copy(dst[i*QK_K:], values[:])
	}
}

dequantize_row_iq2_xs :: proc(src: []Block_IQ2_XS, dst: []f32) {
	assert(len(dst) == len(src)*QK_K)
	for block, i in src {
		values := dequantize_iq2_xs(block)
		copy(dst[i*QK_K:], values[:])
	}
}

dequantize_row_iq2_s :: proc(src: []Block_IQ2_S, dst: []f32) {
	assert(len(dst) == len(src)*QK_K)
	for block, i in src {
		values := dequantize_iq2_s(block)
		copy(dst[i*QK_K:], values[:])
	}
}

dequantize_row_iq3_xxs :: proc(src: []Block_IQ3_XXS, dst: []f32) {
	assert(len(dst) == len(src)*QK_K)
	for block, i in src {
		values := dequantize_iq3_xxs(block)
		copy(dst[i*QK_K:], values[:])
	}
}

dequantize_row_iq3_s :: proc(src: []Block_IQ3_S, dst: []f32) {
	assert(len(dst) == len(src)*QK_K)
	for block, i in src {
		values := dequantize_iq3_s(block)
		copy(dst[i*QK_K:], values[:])
	}
}

dequantize_row_iq1_s :: proc(src: []Block_IQ1_S, dst: []f32) {
	assert(len(dst) == len(src)*QK_K)
	for block, i in src {
		values := dequantize_iq1_s(block)
		copy(dst[i*QK_K:], values[:])
	}
}

dequantize_row_iq1_m :: proc(src: []Block_IQ1_M, dst: []f32) {
	assert(len(dst) == len(src)*QK_K)
	for block, i in src {
		values := dequantize_iq1_m(block)
		copy(dst[i*QK_K:], values[:])
	}
}

dequantize_row_ptq1_0 :: proc(src: []Block_PTQ1_0, dst: []f32) {
	assert(len(dst) == len(src)*QK_PTQ1)
	for block, i in src {
		values := dequantize_ptq1_0(block)
		copy(dst[i*QK_PTQ1:], values[:])
	}
}

dequantize_row_ptq1_s :: proc(src: []Block_PTQ1_S, dst: []f32) {
	assert(len(dst) == len(src)*QK_PTQ1)
	for block, i in src {
		values := dequantize_ptq1_s(block)
		copy(dst[i*QK_PTQ1:], values[:])
	}
}
