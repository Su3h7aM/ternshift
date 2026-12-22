package quant

import "core:simd"

@(private)
dot_f32_scalar_raw :: proc(a, b: []f32) -> f32 {
	assert(len(a) == len(b))
	sum: f32
	for i in 0..<len(a) {
		sum += a[i]*b[i]
	}
	return sum
}

@(private)
dot_f32_simd_raw :: proc(a, b: []f32) -> f32 {
	assert(len(a) == len(b))
	acc: simd.f32x4
	i := 0
	for ; i+4 <= len(a); i += 4 {
		av: simd.f32x4 = {a[i], a[i+1], a[i+2], a[i+3]}
		bv: simd.f32x4 = {b[i], b[i+1], b[i+2], b[i+3]}
		acc += av*bv
	}
	sum := simd.reduce_add_bisect(acc)
	for ; i < len(a); i += 1 {
		sum += a[i]*b[i]
	}
	return sum
}

vec_dot_f32_ref :: proc(a, b: []f32) -> f32 {
	return dot_f32_scalar_raw(a, b)
}

vec_dot_f32 :: proc(a, b: []f32) -> f32 {
	return dot_f32_simd_raw(a, b)
}

vec_dot_f16_f32_ref :: proc(weights: []u16, activations: []f32) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for value, i in weights {
		sum += f16_to_f32(value)*activations[i]
	}
	return sum
}

vec_dot_f16_f32 :: proc(weights: []u16, activations: []f32) -> f32 {
	assert(len(weights) == len(activations))
	acc: simd.f32x4
	i := 0
	for ; i+4 <= len(weights); i += 4 {
		wv: simd.f32x4 = {
			f16_to_f32(weights[i]),
			f16_to_f32(weights[i+1]),
			f16_to_f32(weights[i+2]),
			f16_to_f32(weights[i+3]),
		}
		xv: simd.f32x4 = {activations[i], activations[i+1], activations[i+2], activations[i+3]}
		acc += wv*xv
	}
	sum := simd.reduce_add_bisect(acc)
	for ; i < len(weights); i += 1 {
		sum += f16_to_f32(weights[i])*activations[i]
	}
	return sum
}

vec_dot_bf16_f32_ref :: proc(weights: []u16, activations: []f32) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for value, i in weights {
		sum += bf16_to_f32(value)*activations[i]
	}
	return sum
}

vec_dot_bf16_f32 :: proc(weights: []u16, activations: []f32) -> f32 {
	assert(len(weights) == len(activations))
	acc: simd.f32x4
	i := 0
	for ; i+4 <= len(weights); i += 4 {
		wv: simd.f32x4 = {
			bf16_to_f32(weights[i]),
			bf16_to_f32(weights[i+1]),
			bf16_to_f32(weights[i+2]),
			bf16_to_f32(weights[i+3]),
		}
		xv: simd.f32x4 = {activations[i], activations[i+1], activations[i+2], activations[i+3]}
		acc += wv*xv
	}
	sum := simd.reduce_add_bisect(acc)
	for ; i < len(weights); i += 1 {
		sum += bf16_to_f32(weights[i])*activations[i]
	}
	return sum
}

vec_dot_q8_0_q8_0_ref :: proc(weights, activations: []Block_Q8_0) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_q8_0(weights[i])
		x := dequantize_q8_0(activations[i])
		sum += dot_f32_scalar_raw(w[:], x[:])
	}
	return sum
}

vec_dot_q8_0_q8_0 :: proc(weights, activations: []Block_Q8_0) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_q8_0(weights[i])
		x := dequantize_q8_0(activations[i])
		sum += dot_f32_simd_raw(w[:], x[:])
	}
	return sum
}

vec_dot_q4_k_q8_k_ref :: proc(weights: []Block_Q4_K, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_q4_k(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_scalar_raw(w[:], x[:])
	}
	return sum
}

vec_dot_q4_k_q8_k :: proc(weights: []Block_Q4_K, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_q4_k(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_simd_raw(w[:], x[:])
	}
	return sum
}

vec_dot_q5_k_q8_k_ref :: proc(weights: []Block_Q5_K, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_q5_k(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_scalar_raw(w[:], x[:])
	}
	return sum
}

vec_dot_q5_k_q8_k :: proc(weights: []Block_Q5_K, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_q5_k(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_simd_raw(w[:], x[:])
	}
	return sum
}

vec_dot_q6_k_q8_k_ref :: proc(weights: []Block_Q6_K, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_q6_k(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_scalar_raw(w[:], x[:])
	}
	return sum
}

vec_dot_q6_k_q8_k :: proc(weights: []Block_Q6_K, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_q6_k(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_simd_raw(w[:], x[:])
	}
	return sum
}

vec_dot_iq4_xs_q8_k_ref :: proc(weights: []Block_IQ4_XS, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_iq4_xs(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_scalar_raw(w[:], x[:])
	}
	return sum
}

vec_dot_iq4_xs_q8_k :: proc(weights: []Block_IQ4_XS, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_iq4_xs(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_simd_raw(w[:], x[:])
	}
	return sum
}

vec_dot_iq4_nl_q8_0_ref :: proc(weights: []Block_IQ4_NL, activations: []Block_Q8_0) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_iq4_nl(weights[i])
		x := dequantize_q8_0(activations[i])
		sum += dot_f32_scalar_raw(w[:], x[:])
	}
	return sum
}

vec_dot_iq4_nl_q8_0 :: proc(weights: []Block_IQ4_NL, activations: []Block_Q8_0) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_iq4_nl(weights[i])
		x := dequantize_q8_0(activations[i])
		sum += dot_f32_simd_raw(w[:], x[:])
	}
	return sum
}

vec_dot_iq2_xxs_q8_k_ref :: proc(weights: []Block_IQ2_XXS, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_iq2_xxs(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_scalar_raw(w[:], x[:])
	}
	return sum
}

vec_dot_iq2_xxs_q8_k :: proc(weights: []Block_IQ2_XXS, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_iq2_xxs(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_simd_raw(w[:], x[:])
	}
	return sum
}

vec_dot_iq2_xs_q8_k_ref :: proc(weights: []Block_IQ2_XS, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_iq2_xs(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_scalar_raw(w[:], x[:])
	}
	return sum
}

vec_dot_iq2_xs_q8_k :: proc(weights: []Block_IQ2_XS, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_iq2_xs(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_simd_raw(w[:], x[:])
	}
	return sum
}

vec_dot_iq2_s_q8_k_ref :: proc(weights: []Block_IQ2_S, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_iq2_s(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_scalar_raw(w[:], x[:])
	}
	return sum
}

vec_dot_iq2_s_q8_k :: proc(weights: []Block_IQ2_S, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_iq2_s(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_simd_raw(w[:], x[:])
	}
	return sum
}

vec_dot_iq3_xxs_q8_k_ref :: proc(weights: []Block_IQ3_XXS, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_iq3_xxs(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_scalar_raw(w[:], x[:])
	}
	return sum
}

vec_dot_iq3_xxs_q8_k :: proc(weights: []Block_IQ3_XXS, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_iq3_xxs(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_simd_raw(w[:], x[:])
	}
	return sum
}

vec_dot_iq3_s_q8_k_ref :: proc(weights: []Block_IQ3_S, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_iq3_s(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_scalar_raw(w[:], x[:])
	}
	return sum
}

vec_dot_iq3_s_q8_k :: proc(weights: []Block_IQ3_S, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_iq3_s(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_simd_raw(w[:], x[:])
	}
	return sum
}

vec_dot_iq1_s_q8_k_ref :: proc(weights: []Block_IQ1_S, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_iq1_s(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_scalar_raw(w[:], x[:])
	}
	return sum
}

vec_dot_iq1_s_q8_k :: proc(weights: []Block_IQ1_S, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_iq1_s(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_simd_raw(w[:], x[:])
	}
	return sum
}

vec_dot_iq1_m_q8_k_ref :: proc(weights: []Block_IQ1_M, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_iq1_m(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_scalar_raw(w[:], x[:])
	}
	return sum
}

vec_dot_iq1_m_q8_k :: proc(weights: []Block_IQ1_M, activations: []Block_Q8_K) -> f32 {
	assert(len(weights) == len(activations))
	sum: f32
	for i in 0..<len(weights) {
		w := dequantize_iq1_m(weights[i])
		x := dequantize_q8_k(activations[i])
		sum += dot_f32_simd_raw(w[:], x[:])
	}
	return sum
}

@(private)
quantize_q8_0_block :: proc(src: []f32) -> Block_Q8_0 {
	assert(len(src) == QK8_0)
	dst: [1]Block_Q8_0
	quantize_row_q8_0(src, dst[:])
	return dst[0]
}

@(private)
quantize_q8_k_block :: proc(src: []f32) -> Block_Q8_K {
	assert(len(src) == QK_K)
	dst: [1]Block_Q8_K
	quantize_row_q8_k(src, dst[:])
	return dst[0]
}

vec_dot_q8_0_f32 :: proc(weights: []Block_Q8_0, activations: []f32) -> f32 {
	assert(len(activations) == len(weights)*QK8_0)
	sum: f32
	for i in 0..<len(weights) {
		x := quantize_q8_0_block(activations[i*QK8_0:(i+1)*QK8_0])
		w := weights[i:i+1]
		x_row := [1]Block_Q8_0{x}
		sum += vec_dot_q8_0_q8_0(w, x_row[:])
	}
	return sum
}

vec_dot_q4_k_f32 :: proc(weights: []Block_Q4_K, activations: []f32) -> f32 {
	assert(len(activations) == len(weights)*QK_K)
	sum: f32
	for i in 0..<len(weights) {
		x := quantize_q8_k_block(activations[i*QK_K:(i+1)*QK_K])
		w := weights[i:i+1]
		x_row := [1]Block_Q8_K{x}
		sum += vec_dot_q4_k_q8_k(w, x_row[:])
	}
	return sum
}

vec_dot_q5_k_f32 :: proc(weights: []Block_Q5_K, activations: []f32) -> f32 {
	assert(len(activations) == len(weights)*QK_K)
	sum: f32
	for i in 0..<len(weights) {
		x := quantize_q8_k_block(activations[i*QK_K:(i+1)*QK_K])
		w := weights[i:i+1]
		x_row := [1]Block_Q8_K{x}
		sum += vec_dot_q5_k_q8_k(w, x_row[:])
	}
	return sum
}

vec_dot_q6_k_f32 :: proc(weights: []Block_Q6_K, activations: []f32) -> f32 {
	assert(len(activations) == len(weights)*QK_K)
	sum: f32
	for i in 0..<len(weights) {
		x := quantize_q8_k_block(activations[i*QK_K:(i+1)*QK_K])
		w := weights[i:i+1]
		x_row := [1]Block_Q8_K{x}
		sum += vec_dot_q6_k_q8_k(w, x_row[:])
	}
	return sum
}

vec_dot_iq4_xs_f32 :: proc(weights: []Block_IQ4_XS, activations: []f32) -> f32 {
	assert(len(activations) == len(weights)*QK_K)
	sum: f32
	for i in 0..<len(weights) {
		x := quantize_q8_k_block(activations[i*QK_K:(i+1)*QK_K])
		w := weights[i:i+1]
		x_row := [1]Block_Q8_K{x}
		sum += vec_dot_iq4_xs_q8_k(w, x_row[:])
	}
	return sum
}

vec_dot_iq4_nl_f32 :: proc(weights: []Block_IQ4_NL, activations: []f32) -> f32 {
	assert(len(activations) == len(weights)*QK4_NL)
	sum: f32
	for i in 0..<len(weights) {
		x := quantize_q8_0_block(activations[i*QK4_NL:(i+1)*QK4_NL])
		w := weights[i:i+1]
		x_row := [1]Block_Q8_0{x}
		sum += vec_dot_iq4_nl_q8_0(w, x_row[:])
	}
	return sum
}

vec_dot_iq2_xxs_f32 :: proc(weights: []Block_IQ2_XXS, activations: []f32) -> f32 {
	assert(len(activations) == len(weights)*QK_K)
	sum: f32
	for i in 0..<len(weights) {
		x := quantize_q8_k_block(activations[i*QK_K:(i+1)*QK_K])
		w := weights[i:i+1]
		x_row := [1]Block_Q8_K{x}
		sum += vec_dot_iq2_xxs_q8_k(w, x_row[:])
	}
	return sum
}

vec_dot_iq2_xs_f32 :: proc(weights: []Block_IQ2_XS, activations: []f32) -> f32 {
	assert(len(activations) == len(weights)*QK_K)
	sum: f32
	for i in 0..<len(weights) {
		x := quantize_q8_k_block(activations[i*QK_K:(i+1)*QK_K])
		w := weights[i:i+1]
		x_row := [1]Block_Q8_K{x}
		sum += vec_dot_iq2_xs_q8_k(w, x_row[:])
	}
	return sum
}

vec_dot_iq2_s_f32 :: proc(weights: []Block_IQ2_S, activations: []f32) -> f32 {
	assert(len(activations) == len(weights)*QK_K)
	sum: f32
	for i in 0..<len(weights) {
		x := quantize_q8_k_block(activations[i*QK_K:(i+1)*QK_K])
		w := weights[i:i+1]
		x_row := [1]Block_Q8_K{x}
		sum += vec_dot_iq2_s_q8_k(w, x_row[:])
	}
	return sum
}

vec_dot_iq3_xxs_f32 :: proc(weights: []Block_IQ3_XXS, activations: []f32) -> f32 {
	assert(len(activations) == len(weights)*QK_K)
	sum: f32
	for i in 0..<len(weights) {
		x := quantize_q8_k_block(activations[i*QK_K:(i+1)*QK_K])
		w := weights[i:i+1]
		x_row := [1]Block_Q8_K{x}
		sum += vec_dot_iq3_xxs_q8_k(w, x_row[:])
	}
	return sum
}

vec_dot_iq3_s_f32 :: proc(weights: []Block_IQ3_S, activations: []f32) -> f32 {
	assert(len(activations) == len(weights)*QK_K)
	sum: f32
	for i in 0..<len(weights) {
		x := quantize_q8_k_block(activations[i*QK_K:(i+1)*QK_K])
		w := weights[i:i+1]
		x_row := [1]Block_Q8_K{x}
		sum += vec_dot_iq3_s_q8_k(w, x_row[:])
	}
	return sum
}

vec_dot_iq1_s_f32 :: proc(weights: []Block_IQ1_S, activations: []f32) -> f32 {
	assert(len(activations) == len(weights)*QK_K)
	sum: f32
	for i in 0..<len(weights) {
		x := quantize_q8_k_block(activations[i*QK_K:(i+1)*QK_K])
		w := weights[i:i+1]
		x_row := [1]Block_Q8_K{x}
		sum += vec_dot_iq1_s_q8_k(w, x_row[:])
	}
	return sum
}

vec_dot_iq1_m_f32 :: proc(weights: []Block_IQ1_M, activations: []f32) -> f32 {
	assert(len(activations) == len(weights)*QK_K)
	sum: f32
	for i in 0..<len(weights) {
		x := quantize_q8_k_block(activations[i*QK_K:(i+1)*QK_K])
		w := weights[i:i+1]
		x_row := [1]Block_Q8_K{x}
		sum += vec_dot_iq1_m_q8_k(w, x_row[:])
	}
	return sum
}

vec_dot_ptq1_0 :: proc(weights: []Block_PTQ1_0, activations: []f32) -> f32 {
	assert(len(activations) == len(weights)*QK_PTQ1)
	total: f32
	for block, bi in weights {
		q := unpack_ptq1_trits(block.qs, block.qh)
		x := activations[bi*QK_PTQ1:(bi+1)*QK_PTQ1]
		acc: f32
		for e in 0..<QK_PTQ1 {
			if q[e] > 0 {
				acc += x[e]
			} else if q[e] < 0 {
				acc -= x[e]
			}
		}
		total += f16_to_f32(block.d) * acc
	}
	return total
}

vec_dot_ptq1_s :: proc(weights: []Block_PTQ1_S, activations: []f32) -> f32 {
	assert(len(activations) == len(weights)*QK_PTQ1)
	total: f32
	for block, bi in weights {
		q := unpack_ptq1_trits(block.qs, block.qh)
		x := activations[bi*QK_PTQ1:(bi+1)*QK_PTQ1]
		d := f16_to_f32(block.d)
		block_sum: f32
		for g in 0..<32 {
			code := int((block.st[g >> 2] >> u32(2 * (g & 3))) & 3)
			used := 0
			group_acc: f32
			base := 4 * g
			for e in 0..<4 {
				qv := q[base + e]
				if qv != 0 {
					used += 1
					group_acc += qv > 0 ? x[base + e] : -x[base + e]
				}
			}
			if used != 0 {
				block_sum += PTQ1_S_STEP_TABLE[5*code + used] * group_acc
			}
		}
		total += d * block_sum
	}
	return total
}
