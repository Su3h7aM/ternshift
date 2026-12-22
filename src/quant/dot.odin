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

@(private)
ptq1_load_u16_from_u8 :: #force_inline proc(src: []u8, $LANES: int) -> #simd[LANES]u16 {
	arr: [LANES]u16
	#unroll for i in 0..<LANES {
		arr[i] = u16(src[i])
	}
	return simd.from_array(arr)
}

@(private)
ptq1_load_i16_from_i8 :: #force_inline proc(src: []i8, $LANES: int) -> #simd[LANES]i16 {
	arr: [LANES]i16
	#unroll for i in 0..<LANES {
		arr[i] = i16(src[i])
	}
	return simd.from_array(arr)
}

@(private)
ptq1_step_chunk_q8_0 :: #force_inline proc(
	xi: #simd[$LANES]u16,
	ys: []i8,
	st: [8]u8,
	group_base: int,
) -> (sum: f32) where LANES == 16 || LANES == 8 {
	trit := transmute(#simd[LANES]i16)(xi) - 1
	prod := trit * ptq1_load_i16_from_i8(ys, LANES)
	sg := simd.sums_of_n(prod, 4)
	zeros := simd.sums_of_n(xi & 1, 4)
	#unroll for k in 0..<(LANES/4) {
		g := group_base + k
		code := int((st[g >> 2] >> u32(2 * (g & 3))) & 3)
		used := 4 - int(simd.extract(zeros, k))
		sum += PTQ1_S_STEP_TABLE[5*code + used] * f32(simd.extract(sg, k))
	}
	return sum
}

@(private)
ptq1_prod_i16 :: #force_inline proc(
	xi: #simd[$LANES]u16,
	ys: []i8,
) -> #simd[LANES]i16 where LANES == 16 || LANES == 8 {
	trit := transmute(#simd[LANES]i16)(xi) - 1
	return trit * ptq1_load_i16_from_i8(ys, LANES)
}

// Shared SIMD dot product for one 128-element PTQ1_0 or PTQ1_S block against
// four Q8_0 activation blocks (128 i8 values). Avoids f32 dequantization by
// decoding trits and multiplying against Q8_0 activations in integer SIMD.
ptq1_dot_block_q8_0 :: #force_inline proc(
	qs: [24]u8,
	qh: [2]u8,
	d: u16,
	st: [8]u8,
	$HAS_STEPS: bool,
	yb: []Block_Q8_0,
) -> f32 {
	assert(len(yb) == 4)
	qs_local := qs
	d0 := f16_to_f32(d)

	// Stage 1: qs[0..15] -> 5x16 = 80 elements (yb[0], yb[1], yb[2][0..15]).
	v16 := ptq1_load_u16_from_u8(qs_local[:16], 16)
	// Stage 2: qs[16..23] -> 5x8 = 40 elements (yb[2][16..31], yb[3][0..23]).
	v8 := ptq1_load_u16_from_u8(qs_local[16:24], 8)
	// Stage 3: qh[0..1] -> 8 elements (yb[3][24..31]).
	qh0 := u16(qh[0])
	qh1 := u16(qh[1])
	qv := (simd.u16x8{qh0, qh1, qh0, qh1, qh0, qh1, qh0, qh1} * simd.u16x8{1, 1, 3, 3, 9, 9, 27, 27}) & 255
	xi_h := simd.shr(qv * 3, 8)

	when HAS_STEPS {
		acc0, acc1, acc2, acc3: f32

		#unroll for nn in 0..<5 {
			v3 := v16 * 3
			xi := simd.shr(v3, 8)
			v16 = v3 & 255
			ys := yb[nn >> 1].qs[(nn & 1) * 16:][:16]
			s := ptq1_step_chunk_q8_0(xi, ys, st, nn * 4)
			if nn < 2 {
				acc0 += s
			} else if nn < 4 {
				acc1 += s
			} else {
				acc2 += s
			}
		}

		#unroll for nn in 0..<5 {
			v3 := v8 * 3
			xi := simd.shr(v3, 8)
			v8 = v3 & 255
			e := 80 + nn * 8
			ys := yb[e >> 5].qs[e & 31:][:8]
			s := ptq1_step_chunk_q8_0(xi, ys, st, e >> 2)
			if nn < 2 {
				acc2 += s
			} else {
				acc3 += s
			}
		}

		acc3 += ptq1_step_chunk_q8_0(xi_h, yb[3].qs[24:32], st, 30)

		total := acc0 * f16_to_f32(yb[0].d)
		total += acc1 * f16_to_f32(yb[1].d)
		total += acc2 * f16_to_f32(yb[2].d)
		total += acc3 * f16_to_f32(yb[3].d)
		return d0 * total
	} else {
		sum0, sum1, sum2_hi: simd.i16x16
		sum2_lo, sum3: simd.i16x8

		#unroll for nn in 0..<5 {
			v3 := v16 * 3
			xi := simd.shr(v3, 8)
			v16 = v3 & 255
			ys := yb[nn >> 1].qs[(nn & 1) * 16:][:16]
			p := ptq1_prod_i16(xi, ys)
			if nn < 2 {
				sum0 += p
			} else if nn < 4 {
				sum1 += p
			} else {
				sum2_hi = p
			}
		}

		#unroll for nn in 0..<5 {
			v3 := v8 * 3
			xi := simd.shr(v3, 8)
			v8 = v3 & 255
			e := 80 + nn * 8
			ys := yb[e >> 5].qs[e & 31:][:8]
			p := ptq1_prod_i16(xi, ys)
			if nn < 2 {
				sum2_lo += p
			} else {
				sum3 += p
			}
		}

		sum3 += ptq1_prod_i16(xi_h, yb[3].qs[24:32])

		i0 := i32(simd.reduce_add_bisect(sum0))
		i1 := i32(simd.reduce_add_bisect(sum1))
		i2 := i32(simd.reduce_add_bisect(sum2_hi)) + i32(simd.reduce_add_bisect(sum2_lo))
		i3 := i32(simd.reduce_add_bisect(sum3))

		total := f32(i0) * f16_to_f32(yb[0].d)
		total += f32(i1) * f16_to_f32(yb[1].d)
		total += f32(i2) * f16_to_f32(yb[2].d)
		total += f32(i3) * f16_to_f32(yb[3].d)
		return d0 * total
	}
}

vec_dot_ptq1_0_q8_0 :: proc(weights: []Block_PTQ1_0, activations: []Block_Q8_0) -> f32 {
	assert(len(activations) == len(weights)*4)
	total: f32
	for &block, bi in weights {
		total += ptq1_dot_block_q8_0(block.qs, block.qh, block.d, {}, false, activations[bi*4:][:4])
	}
	return total
}

vec_dot_ptq1_s_q8_0 :: proc(weights: []Block_PTQ1_S, activations: []Block_Q8_0) -> f32 {
	assert(len(activations) == len(weights)*4)
	total: f32
	for &block, bi in weights {
		total += ptq1_dot_block_q8_0(block.qs, block.qh, block.d, block.st, true, activations[bi*4:][:4])
	}
	return total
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
