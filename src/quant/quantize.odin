package quant

import "core:math"

quantize_row_q8_0 :: proc(src: []f32, dst: []Block_Q8_0) {
	assert(len(src) == len(dst)*QK8_0)
	for &block, block_index in dst {
		base := block_index*QK8_0
		amax: f32
		for i in 0..<QK8_0 {
			magnitude := math.abs(src[base+i])
			if magnitude > amax {
				amax = magnitude
			}
		}
		d := f32(0)
		if amax != 0 {
			d = amax/127.0
		}
		block.d = f32_to_f16(d)
		for i in 0..<QK8_0 {
			q: i32
			if d != 0 {
				q = i32(math.round_f32(src[base+i]/d))
			}
			block.qs[i] = i8(q)
		}
	}
}

quantize_row_q8_k :: proc(src: []f32, dst: []Block_Q8_K) {
	assert(len(src) == len(dst)*QK_K)
	for &block, block_index in dst {
		base := block_index*QK_K
		amax: f32
		max_signed: f32
		for i in 0..<QK_K {
			value := src[base+i]
			magnitude := math.abs(value)
			if magnitude > amax {
				amax = magnitude
				max_signed = value
			}
		}
		if amax == 0 {
			block.d = 0
			for i in 0..<QK_K {
				block.qs[i] = 0
			}
			for i in 0..<QK_K/16 {
				block.bsums[i] = 0
			}
			continue
		}

		iscale := -127.0/max_signed
		block.d = 1.0/iscale
		for i in 0..<QK_K {
			q := i32(math.round_f32(iscale*src[base+i]))
			if q > 127 {
				q = 127
			}
			if q < -127 {
				q = -127
			}
			block.qs[i] = i8(q)
		}
		for group in 0..<QK_K/16 {
			sum: i16
			for i in 0..<16 {
				sum += i16(block.qs[group*16+i])
			}
			block.bsums[group] = sum
		}
	}
}
