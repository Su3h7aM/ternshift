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
