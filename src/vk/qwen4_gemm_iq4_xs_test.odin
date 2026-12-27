package vk

import "../quant"

qwen4_gemm_iq4_xs_fill_weights :: proc(weights: []quant.Block_IQ4_XS) {
	for &block, i in weights {
		block.d = quant.f32_to_f16(0.000244140625 + f32(i % 5) * 0.0000152587890625)
		block.scales_h = u16((i * 0x1b3d) & 0xffff)
		for &scale, j in block.scales_l {
			scale = u8((i*7 + j*13 + 21) & 0xff)
		}
		for &q, j in block.qs {
			q = u8((i*31 + j*17 + 0x6d) & 0xff)
		}
	}
}
