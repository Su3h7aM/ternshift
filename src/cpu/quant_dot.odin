package cpu

import "base:intrinsics"
import "core:slice"
import "../quant"

// Fused quantized dot products used by the matmul kernels.
//
// Each kernel walks whole GGML blocks once: it extracts the quantized weights
// directly, pairs them with the already-quantized activations, and applies the
// per-block scales. That avoids materializing a dequantized copy of the weight
// row (a full f32 block is 1 KiB for every 256-element K-block) and keeps the
// activation block hot across every output row that shares it.
//
// These portable kernels are the fallback and the reference the AVX2 tile
// kernels in quant_dot_avx2_amd64.odin are checked against. Most kernels fold
// per-block integer sums in block order; low-bit AVX2 tiles (Q2_K, Q3_K, Q2_0)
// accumulate across 8 f32 lanes and sum at the end, matching the reference
// within f32 rounding tolerance while staying bit-identical between single-row
// and four-row tiles.
@(private)
AVX2_KERNELS :: ODIN_ARCH == .amd64 &&
	intrinsics.has_target_feature("avx2") &&
	intrinsics.has_target_feature("fma") &&
	intrinsics.has_target_feature("f16c")

@(private)
dot_decoded_q8 :: proc(
	data: []u8,
	acts: []$Activation,
	$decode: proc(block: $Block) -> [$Width]f32,
) -> f32 {
	weights := slice.reinterpret([]Block, data)
	assert(len(weights) == len(acts))
	sum: f32
	for &act, index in acts {
		#assert(Width == len(act.qs))
		values := decode(weights[index])
		scale: f32
		when Activation == quant.Block_Q8_0 {
			scale = quant.f16_to_f32(act.d)
		} else {
			scale = act.d
		}
		for value, lane in values {
			sum += value*(scale*f32(act.qs[lane]))
		}
	}
	return sum
}

@(private)
dot_low_bit :: proc(data: []u8, acts: []$Activation, $decode: proc(block: $Weight) -> [$Width]f32) -> f32 {
	weights := slice.reinterpret([]Weight, data)
	when Activation == f32 {
		assert(len(weights)*Width == len(acts))
	} else {
		assert(len(weights) == len(acts))
	}
	when AVX2_KERNELS {
		result: f32
		low_bit_tile([1][^]Weight{raw_data(weights)}, len(weights), [1][^]Activation{raw_data(acts)}, &result)
		return result
	} else {
		return dot_decoded_q8(data, acts, decode)
	}
}

// Q4_K · Q8_K. Value formula:
//
//	sum = d*w.d * Σ_j sc_j * Σ q4*q8  -  dmin*w.d * Σ_j m_j * bsum_j
//
// The integer dot runs in i32, which cannot overflow for 256-element blocks
// (max |q4*q8| = 15*127).
@(private)
dot_q4_k_q8_k :: proc(weights: []quant.Block_Q4_K, acts: []quant.Block_Q8_K) -> f32 {
	assert(len(weights) == len(acts), "weight and activation block counts differ")
	sum := f32(0)
	for bi in 0..<len(weights) {
		wb := &weights[bi]
		yb := &acts[bi]
		d := quant.f16_to_f32(wb.d)*yb.d
		dmin := quant.f16_to_f32(wb.dmin)*yb.d
		acc := f32(0)
		sumi: i32
		for c in 0..<4 {
			scale0, min0 := quant.get_scale_min_k4(c*2, wb.scales)
			scale1, min1 := quant.get_scale_min_k4(c*2+1, wb.scales)
			qbase := c*32
			ybase := c*64
			acc0, acc1: i32
			for l in 0..<32 {
				q := wb.qs[qbase+l]
				acc0 += i32(q&0x0f)*i32(yb.qs[ybase+l])
				acc1 += i32(q>>4)*i32(yb.qs[ybase+32+l])
			}
			acc += f32(scale0)*f32(acc0) + f32(scale1)*f32(acc1)
			// Each 32-element sub-block spans two 16-element bsums groups.
			min_sum0 := i32(yb.bsums[4*c+0]) + i32(yb.bsums[4*c+1])
			min_sum1 := i32(yb.bsums[4*c+2]) + i32(yb.bsums[4*c+3])
			sumi += min0*min_sum0 + min1*min_sum1
		}
		sum += d*acc - dmin*f32(sumi)
	}
	return sum
}

// Q5_K · Q8_K: like Q4_K with a fifth bit per value taken from `qh`.
@(private)
dot_q5_k_q8_k :: proc(weights: []quant.Block_Q5_K, acts: []quant.Block_Q8_K) -> f32 {
	assert(len(weights) == len(acts), "weight and activation block counts differ")
	sum := f32(0)
	for bi in 0..<len(weights) {
		wb := &weights[bi]
		yb := &acts[bi]
		d := quant.f16_to_f32(wb.d)*yb.d
		dmin := quant.f16_to_f32(wb.dmin)*yb.d
		acc := f32(0)
		sumi: i32
		for c in 0..<4 {
			scale0, min0 := quant.get_scale_min_k4(c*2, wb.scales)
			scale1, min1 := quant.get_scale_min_k4(c*2+1, wb.scales)
			high0 := u8(1) << u8(2*c)
			high1 := u8(2) << u8(2*c)
			qbase := c*32
			ybase := c*64
			acc0, acc1: i32
			for l in 0..<32 {
				q := wb.qs[qbase+l]
				high := wb.qh[l]
				q0 := i32(q&0x0f)
				q1 := i32(q>>4)
				if high&high0 != 0 {
					q0 += 16
				}
				if high&high1 != 0 {
					q1 += 16
				}
				acc0 += q0*i32(yb.qs[ybase+l])
				acc1 += q1*i32(yb.qs[ybase+32+l])
			}
			acc += f32(scale0)*f32(acc0) + f32(scale1)*f32(acc1)
			min_sum0 := i32(yb.bsums[4*c+0]) + i32(yb.bsums[4*c+1])
			min_sum1 := i32(yb.bsums[4*c+2]) + i32(yb.bsums[4*c+3])
			sumi += min0*min_sum0 + min1*min_sum1
		}
		sum += d*acc - dmin*f32(sumi)
	}
	return sum
}

// Q6_K · Q8_K: 6-bit values biased by 32, one signed scale per 16 elements and
// no minimum term.
@(private)
dot_q6_k_q8_k :: proc(weights: []quant.Block_Q6_K, acts: []quant.Block_Q8_K) -> f32 {
	assert(len(weights) == len(acts), "weight and activation block counts differ")
	sum := f32(0)
	for bi in 0..<len(weights) {
		wb := &weights[bi]
		yb := &acts[bi]
		d := quant.f16_to_f32(wb.d)*yb.d
		acc := f32(0)
		for half in 0..<2 {
			qlbase := half*64
			qhbase := half*32
			scbase := half*8
			ybase := half*128
			for l in 0..<32 {
				is := l/16
				ql0 := wb.ql[qlbase+l]
				ql1 := wb.ql[qlbase+l+32]
				qh := wb.qh[qhbase+l]
				q1 := i32((ql0&0x0f)|((qh&0x03)<<4)) - 32
				q2 := i32((ql1&0x0f)|(((qh>>2)&0x03)<<4)) - 32
				q3 := i32((ql0>>4)|(((qh>>4)&0x03)<<4)) - 32
				q4 := i32((ql1>>4)|(((qh>>6)&0x03)<<4)) - 32
				acc += f32(wb.scales[scbase+is+0])*f32(q1*i32(yb.qs[ybase+l]))
				acc += f32(wb.scales[scbase+is+2])*f32(q2*i32(yb.qs[ybase+l+32]))
				acc += f32(wb.scales[scbase+is+4])*f32(q3*i32(yb.qs[ybase+l+64]))
				acc += f32(wb.scales[scbase+is+6])*f32(q4*i32(yb.qs[ybase+l+96]))
			}
		}
		sum += d*acc
	}
	return sum
}

// Q8_0 · Q8_0: one f16 scale per 32-element block.
@(private)
dot_q8_0_q8_0 :: proc(weights: []quant.Block_Q8_0, acts: []quant.Block_Q8_0) -> f32 {
	assert(len(weights) == len(acts), "weight and activation block counts differ")
	sum := f32(0)
	for bi in 0..<len(weights) {
		wb := &weights[bi]
		yb := &acts[bi]
		acc: i32
		for i in 0..<quant.QK8_0 {
			acc += i32(wb.qs[i])*i32(yb.qs[i])
		}
		sum += quant.f16_to_f32(wb.d)*quant.f16_to_f32(yb.d)*f32(acc)
	}
	return sum
}

// IQ4_XS · Q8_K: non-linear 4-bit codebook with a per-32-element scale.
@(private)
dot_iq4_xs_q8_k :: proc(weights: []quant.Block_IQ4_XS, acts: []quant.Block_Q8_K) -> f32 {
	assert(len(weights) == len(acts), "weight and activation block counts differ")
	sum := f32(0)
	for bi in 0..<len(weights) {
		wb := &weights[bi]
		yb := &acts[bi]
		d := quant.f16_to_f32(wb.d)*yb.d
		acc := f32(0)
		for ib in 0..<8 {
			ls :=
				((wb.scales_l[ib/2] >> u8(4*(ib%2))) & 0x0f) |
				u8(((wb.scales_h >> u16(2*ib)) & 0x03) << 4)
			dl := f32(i32(ls) - 32)
			qbase := ib*16
			ybase := ib*32
			dot: i32
			for j in 0..<16 {
				q := wb.qs[qbase+j]
				dot += i32(quant.KVALUES_IQ4NL[q&0x0f])*i32(yb.qs[ybase+j])
				dot += i32(quant.KVALUES_IQ4NL[q>>4])*i32(yb.qs[ybase+16+j])
			}
			acc += dl*f32(dot)
		}
		sum += d*acc
	}
	return sum
}

// IQ4_NL · Q8_0: 32-element blocks, two non-linear 4-bit values per byte.
@(private)
dot_iq4_nl_q8_0 :: proc(weights: []quant.Block_IQ4_NL, acts: []quant.Block_Q8_0) -> f32 {
	assert(len(weights) == len(acts), "weight and activation block counts differ")
	sum := f32(0)
	for bi in 0..<len(weights) {
		wb := &weights[bi]
		yb := &acts[bi]
		dot: i32
		for j in 0..<quant.QK4_NL/2 {
			q := wb.qs[j]
			dot += i32(quant.KVALUES_IQ4NL[q&0x0f])*i32(yb.qs[j])
			dot += i32(quant.KVALUES_IQ4NL[q>>4])*i32(yb.qs[quant.QK4_NL/2+j])
		}
		sum += quant.f16_to_f32(wb.d)*quant.f16_to_f32(yb.d)*f32(dot)
	}
	return sum
}

// IQ2_XXS · Q8_K: 256-element blocks, 2.0625 bpw codebook dot product.
@(private)
dot_iq2_xxs_q8_k :: proc(weights: []quant.Block_IQ2_XXS, acts: []quant.Block_Q8_K) -> f32 {
	assert(len(weights) == len(acts), "weight and activation block counts differ")
	sum := f32(0)
	for bi in 0..<len(weights) {
		wb := &weights[bi]
		yb := &acts[bi]
		d := quant.f16_to_f32(wb.d)*yb.d
		bsum: i32
		for ib32 in 0..<quant.QK_K/32 {
			aux0 := u32(wb.qs[4*ib32+0]) | (u32(wb.qs[4*ib32+1]) << 16)
			aux1 := u32(wb.qs[4*ib32+2]) | (u32(wb.qs[4*ib32+3]) << 16)
			ls := i32(2*(aux1>>28) + 1)
			sumi: i32
			for l in 0..<4 {
				grid := quant.IQ2XXS_GRID[(aux0>>u32(8*l))&0xff]
				signs := quant.KSIGNS_IQ2XS[(aux1>>u32(7*l))&127]
				ybase := ib32*32 + l*8
				for j in 0..<8 {
					prod := i32(u8((grid>>u64(8*j))&0xff))*i32(yb.qs[ybase+j])
					sumi += -prod if signs&quant.KMASK_IQ2XS[j] != 0 else prod
				}
			}
			bsum += sumi*ls
		}
		sum += d*f32(bsum)
	}
	return 0.125*sum
}

// IQ2_XS · Q8_K: 256-element blocks, 2.3125 bpw codebook dot product.
@(private)
dot_iq2_xs_q8_k :: proc(weights: []quant.Block_IQ2_XS, acts: []quant.Block_Q8_K) -> f32 {
	assert(len(weights) == len(acts), "weight and activation block counts differ")
	sum := f32(0)
	for bi in 0..<len(weights) {
		wb := &weights[bi]
		yb := &acts[bi]
		d := quant.f16_to_f32(wb.d)*yb.d
		bsum: i32
		for ib32 in 0..<quant.QK_K/32 {
			ls1 := i32(2*(wb.scales[ib32]&0x0f) + 1)
			ls2 := i32(2*(wb.scales[ib32]>>4) + 1)
			sumi1, sumi2: i32
			for l in 0..<2 {
				q := wb.qs[4*ib32+l]
				grid := quant.IQ2XS_GRID[q&511]
				signs := quant.KSIGNS_IQ2XS[q>>9]
				ybase := ib32*32 + l*8
				for j in 0..<8 {
					prod := i32(u8((grid>>u64(8*j))&0xff))*i32(yb.qs[ybase+j])
					sumi1 += -prod if signs&quant.KMASK_IQ2XS[j] != 0 else prod
				}
			}
			for l in 2..<4 {
				q := wb.qs[4*ib32+l]
				grid := quant.IQ2XS_GRID[q&511]
				signs := quant.KSIGNS_IQ2XS[q>>9]
				ybase := ib32*32 + l*8
				for j in 0..<8 {
					prod := i32(u8((grid>>u64(8*j))&0xff))*i32(yb.qs[ybase+j])
					sumi2 += -prod if signs&quant.KMASK_IQ2XS[j] != 0 else prod
				}
			}
			bsum += sumi1*ls1 + sumi2*ls2
		}
		sum += d*f32(bsum)
	}
	return 0.125*sum
}

// IQ2_S · Q8_K: 256-element blocks, 2.5625 bpw codebook dot product.
@(private)
dot_iq2_s_q8_k :: proc(weights: []quant.Block_IQ2_S, acts: []quant.Block_Q8_K) -> f32 {
	assert(len(weights) == len(acts), "weight and activation block counts differ")
	sum := f32(0)
	for bi in 0..<len(weights) {
		wb := &weights[bi]
		yb := &acts[bi]
		d := quant.f16_to_f32(wb.d)*yb.d
		bsum: i32
		for ib32 in 0..<quant.QK_K/32 {
			ls1 := i32(1 + 2*(wb.scales[ib32]&0x0f))
			ls2 := i32(1 + 2*(wb.scales[ib32]>>4))
			qh := u32(wb.qh[ib32])
			sumi1, sumi2: i32
			for l in 0..<2 {
				gidx := u32(wb.qs[4*ib32+l]) | ((qh << u32(8-2*l)) & 0x300)
				grid := quant.IQ2S_GRID[gidx]
				signs := wb.qs[quant.QK_K/8+4*ib32+l]
				ybase := ib32*32 + l*8
				for j in 0..<8 {
					prod := i32(u8((grid>>u64(8*j))&0xff))*i32(yb.qs[ybase+j])
					sumi1 += -prod if signs&quant.KMASK_IQ2XS[j] != 0 else prod
				}
			}
			for l in 2..<4 {
				gidx := u32(wb.qs[4*ib32+l]) | ((qh << u32(8-2*l)) & 0x300)
				grid := quant.IQ2S_GRID[gidx]
				signs := wb.qs[quant.QK_K/8+4*ib32+l]
				ybase := ib32*32 + l*8
				for j in 0..<8 {
					prod := i32(u8((grid>>u64(8*j))&0xff))*i32(yb.qs[ybase+j])
					sumi2 += -prod if signs&quant.KMASK_IQ2XS[j] != 0 else prod
				}
			}
			bsum += ls1*sumi1 + ls2*sumi2
		}
		sum += d*f32(bsum)
	}
	return 0.125*sum
}

// IQ3_XXS · Q8_K: 256-element blocks, 3.0625 bpw codebook dot product.
@(private)
dot_iq3_xxs_q8_k :: proc(weights: []quant.Block_IQ3_XXS, acts: []quant.Block_Q8_K) -> f32 {
	assert(len(weights) == len(acts), "weight and activation block counts differ")
	sum := f32(0)
	for bi in 0..<len(weights) {
		wb := &weights[bi]
		yb := &acts[bi]
		d := quant.f16_to_f32(wb.d)*yb.d
		bsum: i32
		for ib32 in 0..<quant.QK_K/32 {
			sbase := quant.QK_K/4 + 4*ib32
			aux32 := u32(wb.qs[sbase+0]) |
				(u32(wb.qs[sbase+1]) << 8) |
				(u32(wb.qs[sbase+2]) << 16) |
				(u32(wb.qs[sbase+3]) << 24)
			ls := i32(2*(aux32>>28) + 1)
			sumi: i32
			for l in 0..<4 {
				grid1 := quant.IQ3XXS_GRID[wb.qs[8*ib32+2*l+0]]
				grid2 := quant.IQ3XXS_GRID[wb.qs[8*ib32+2*l+1]]
				signs := quant.KSIGNS_IQ2XS[(aux32>>u32(7*l))&127]
				ybase := ib32*32 + l*8
				for j in 0..<4 {
					p1 := i32(u8((grid1>>u32(8*j))&0xff))*i32(yb.qs[ybase+j+0])
					p2 := i32(u8((grid2>>u32(8*j))&0xff))*i32(yb.qs[ybase+j+4])
					sumi += -p1 if signs&quant.KMASK_IQ2XS[j+0] != 0 else p1
					sumi += -p2 if signs&quant.KMASK_IQ2XS[j+4] != 0 else p2
				}
			}
			bsum += sumi*ls
		}
		sum += d*f32(bsum)
	}
	return 0.25*sum
}

// IQ3_S · Q8_K: 256-element blocks, 3.4375 bpw codebook dot product.
@(private)
dot_iq3_s_q8_k :: proc(weights: []quant.Block_IQ3_S, acts: []quant.Block_Q8_K) -> f32 {
	assert(len(weights) == len(acts), "weight and activation block counts differ")
	sum := f32(0)
	for bi in 0..<len(weights) {
		wb := &weights[bi]
		yb := &acts[bi]
		d := quant.f16_to_f32(wb.d)*yb.d
		bsum: i32
		for ib32 in 0..<quant.QK_K/32 {
			sc_byte := wb.scales[ib32/2]
			sc := (sc_byte & 0x0f) if ib32%2 == 0 else (sc_byte >> 4)
			ls := i32(2*int(sc) + 1)
			qh := u32(wb.qh[ib32])
			sumi: i32
			for l in 0..<4 {
				grid1 := quant.IQ3S_GRID[u32(wb.qs[8*ib32+2*l+0]) | ((qh << u32(8-2*l)) & 256)]
				grid2 := quant.IQ3S_GRID[u32(wb.qs[8*ib32+2*l+1]) | ((qh << u32(7-2*l)) & 256)]
				signs := wb.signs[4*ib32+l]
				ybase := ib32*32 + l*8
				for j in 0..<4 {
					p1 := i32(u8((grid1>>u32(8*j))&0xff))*i32(yb.qs[ybase+j+0])
					p2 := i32(u8((grid2>>u32(8*j))&0xff))*i32(yb.qs[ybase+j+4])
					sumi += -p1 if signs&quant.KMASK_IQ2XS[j+0] != 0 else p1
					sumi += -p2 if signs&quant.KMASK_IQ2XS[j+4] != 0 else p2
				}
			}
			bsum += sumi*ls
		}
		sum += d*f32(bsum)
	}
	return sum
}

// IQ1_S · Q8_K: 256-element blocks, 1.5625 bpw codebook dot product.
@(private)
dot_iq1_s_q8_k :: proc(weights: []quant.Block_IQ1_S, acts: []quant.Block_Q8_K) -> f32 {
	assert(len(weights) == len(acts), "weight and activation block counts differ")
	sum := f32(0)
	for bi in 0..<len(weights) {
		wb := &weights[bi]
		yb := &acts[bi]
		d := quant.f16_to_f32(wb.d)*yb.d
		sumi1, sumi2: i32
		for ib in 0..<quant.QK_K/32 {
			qh := wb.qh[ib]
			ls := i32(2*((qh >> 12) & 7) + 1)
			delta := i32(-1) if (qh & 0x8000) != 0 else i32(1)
			lsum1, lsum2: i32
			for l in 0..<4 {
				gidx := u32(wb.qs[4*ib+l]) | (((u32(qh) >> u32(3*l)) & 7) << 8)
				grid := quant.IQ1S_GRID[gidx]
				ybase := ib*32 + l*8
				for j in 0..<8 {
					q8 := i32(yb.qs[ybase+j])
					g := i32(i8(u8((grid >> u64(8*j)) & 0xff)))
					lsum1 += q8*g
					lsum2 += q8
				}
			}
			sumi1 += ls*lsum1
			sumi2 += ls*delta*lsum2
		}
		sum += d*(f32(sumi1) + quant.IQ1S_DELTA*f32(sumi2))
	}
	return sum
}

// IQ1_M · Q8_K: 256-element blocks, 1.75 bpw codebook dot product.
@(private)
dot_iq1_m_q8_k :: proc(weights: []quant.Block_IQ1_M, acts: []quant.Block_Q8_K) -> f32 {
	assert(len(weights) == len(acts), "weight and activation block counts differ")
	sum := f32(0)
	for bi in 0..<len(weights) {
		wb := &weights[bi]
		yb := &acts[bi]
		sc: [4]u16
		for k in 0..<4 {
			sc[k] = u16(wb.scales[2*k+0]) | (u16(wb.scales[2*k+1]) << 8)
		}
		d_u16 := (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000)
		d := quant.f16_to_f32(d_u16)*yb.d
		sumi1, sumi2: i32
		for ib in 0..<quant.QK_K/32 {
			qh0 := wb.qh[2*ib+0]
			qh1 := wb.qh[2*ib+1]
			delta := [4]i32{
				qh0&0x08 != 0 ? -1 : 1,
				qh0&0x80 != 0 ? -1 : 1,
				qh1&0x08 != 0 ? -1 : 1,
				qh1&0x80 != 0 ? -1 : 1,
			}
			sum1, sum2: [2]i32
			for l in 0..<4 {
				qh := wb.qh[2*ib+l/2]
				gidx := u32(wb.qs[4*ib+l]) | ((u32(qh) << u32(8-4*(l%2))) & 0x700)
				grid := quant.IQ1S_GRID[gidx]
				ybase := ib*32 + l*8
				lsum1, lsum2: i32
				for j in 0..<8 {
					q8 := i32(yb.qs[ybase+j])
					g := i32(i8(u8((grid>>u64(8*j))&0xff)))
					lsum1 += q8*g
					lsum2 += q8
				}
				sum1[l/2] += lsum1
				sum2[l/2] += lsum2*delta[l]
			}
			sc_w := sc[ib/2]
			ls1 := i32(2*((sc_w>>u16(6*(ib%2)+0))&0x7) + 1)
			ls2 := i32(2*((sc_w>>u16(6*(ib%2)+3))&0x7) + 1)
			sumi1 += sum1[0]*ls1 + sum1[1]*ls2
			sumi2 += sum2[0]*ls1 + sum2[1]*ls2
		}
		sum += d*(f32(sumi1) + quant.IQ1M_DELTA*f32(sumi2))
	}
	return sum
}

// Activation quantizers. The AVX2 versions compute a bit-identical encoding to
// the portable ones apart from rounding near an exact .5 boundary, and every
// consumer here quantizes through the same entry point, so a decode pass and a
// prefill pass still agree bit for bit.
@(private)
quantize_row_q8_k_fast :: proc(src: []f32, dst: []quant.Block_Q8_K) {
	when AVX2_KERNELS {
		quantize_row_q8_k_avx2(src, dst)
	} else {
		quant.quantize_row_q8_k(src, dst)
	}
}

@(private)
quantize_row_q8_0_fast :: proc(src: []f32, dst: []quant.Block_Q8_0) {
	when AVX2_KERNELS {
		quantize_row_q8_0_avx2(src, dst)
	} else {
		quant.quantize_row_q8_0(src, dst)
	}
}
