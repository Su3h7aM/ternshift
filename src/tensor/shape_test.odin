package tensor

import "core:testing"

@(test)
tensor_byte_size_follows_dtype_blocks :: proc(t: ^testing.T) {
	tensor := Tensor_Desc {
		dtype = .Q6_K,
		shape = shape_of(4, 256, 8),
		tier  = .L1_Vram,
	}
	testing.expect_value(t, tensor_element_count(tensor), 8192)
	testing.expect_value(t, tensor_byte_size(tensor), 32 * 210)

	plain := Tensor_Desc {
		dtype = .F32,
		shape = shape_of(4096),
		tier  = .L2_Ram,
	}
	testing.expect_value(t, tensor_byte_size(plain), 16_384)
}
