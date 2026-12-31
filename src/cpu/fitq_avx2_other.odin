#+build !amd64

package cpu

import "../quant"

fitq_avx2_available :: proc "contextless" () -> bool {
	return false
}

fitq_avx2_prepare :: proc(
	x: []f32,
	n_tokens, k, block_size, rot_in: int,
	sign_in: []u32,
	x_rot: []f32,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
) -> bool {
	return false
}

fitq_avx2_gemv_tiles :: proc(
	mat: ^quant.Fitq_Matrix,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
	n_tokens, block_size, row_start, row_end: int,
	y: []f32,
) -> bool {
	return false
}

fitq_avx2_plain8_gemv_tiles :: proc(
	plain: ^Fitq_Plain8,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
	n_tokens, block_size, row_start, row_end: int,
	y: []f32,
) -> bool {
	return false
}

fitq_avx2_finish :: proc(
	y: []f32,
	n_tokens, n, rot_out: int,
	out_signs: []u32,
) -> bool {
	return false
}

fitq_avx2_gemv_full :: proc(
	mat: ^quant.Fitq_Matrix,
	x: []f32,
	y: []f32,
	x_rot: []f32,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
	y_rot: []f32 = nil,
	sign_scratch: []f32 = nil,
) -> bool {
	return false
}

fitq_avx2_rotate_in :: proc(
	dst, src: []f32,
	n_tokens, k, rot_in: int,
	sign_in: []u32,
) -> bool {
	return false
}

fitq_avx2_unrotate_out :: proc(
	dst, src: []f32,
	n_tokens, n, rot_out: int,
	out_signs: []u32,
) -> bool {
	return false
}

fitq_avx2_quantize_a8 :: proc(
	src: []f32,
	dst_q: []i8,
	dst_blocks: []quant.Fitq_A8_Block,
	block_size: int,
) -> bool {
	return false
}
