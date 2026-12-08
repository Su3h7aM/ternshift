package tensor

import "core:testing"

@(test)
shape_counts_elements_and_strides :: proc(t: ^testing.T) {
	shape := shape_of(2, 3, 4)
	testing.expect_value(t, shape_element_count(shape), 24)

	strides := shape_strides(shape)
	testing.expect_value(t, strides.ndims, 3)
	testing.expect_value(t, strides.values[0], 12)
	testing.expect_value(t, strides.values[1], 4)
	testing.expect_value(t, strides.values[2], 1)
	testing.expect_value(t, shape_stride(shape, 0), 12)
	testing.expect_value(t, shape_stride(shape, 1), 4)
	testing.expect_value(t, shape_stride(shape, 2), 1)
}

@(test)
shape_rank_zero_is_a_scalar :: proc(t: ^testing.T) {
	testing.expect_value(t, shape_element_count(shape_of()), 1)
	testing.expect_value(t, shape_element_count(shape_of(1)), 1)
}

@(test)
shape_with_zero_dimension_is_empty :: proc(t: ^testing.T) {
	testing.expect_value(t, shape_element_count(shape_of(0, 8)), 0)
	testing.expect_value(t, shape_element_count(shape_of(4, 0, 2)), 0)
}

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
