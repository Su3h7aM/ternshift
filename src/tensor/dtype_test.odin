package tensor

import "core:testing"

@(test)
dtype_block_layouts_match_ggml_sizes :: proc(t: ^testing.T) {
	testing.expect_value(t, dtype_block_elements(.F32), 1)
	testing.expect_value(t, dtype_block_bytes(.F32), 4)
	testing.expect_value(t, dtype_block_elements(.F16), 1)
	testing.expect_value(t, dtype_block_bytes(.F16), 2)
	testing.expect_value(t, dtype_block_elements(.Q8_0), 32)
	testing.expect_value(t, dtype_block_bytes(.Q8_0), 34)
	testing.expect_value(t, dtype_block_elements(.Q4_K), 256)
	testing.expect_value(t, dtype_block_bytes(.Q4_K), 144)
	testing.expect_value(t, dtype_block_bytes(.Q5_K), 176)
	testing.expect_value(t, dtype_block_bytes(.Q6_K), 210)
	testing.expect_value(t, dtype_block_bytes(.Q8_K), 292)
	testing.expect_value(t, dtype_block_bytes(.IQ4_XS), 136)
	testing.expect_value(t, dtype_block_bytes(.IQ4_NL), 18)
	testing.expect_value(t, dtype_block_bytes(.IQ2_XXS), 66)
	testing.expect_value(t, dtype_block_bytes(.IQ2_XS), 74)
	testing.expect_value(t, dtype_block_bytes(.IQ2_S), 82)
	testing.expect_value(t, dtype_block_bytes(.IQ3_XXS), 98)
	testing.expect_value(t, dtype_block_bytes(.IQ3_S), 110)
	testing.expect_value(t, dtype_block_bytes(.IQ1_S), 50)
	testing.expect_value(t, dtype_block_bytes(.IQ1_M), 56)
}

@(test)
dtype_every_type_has_a_layout :: proc(t: ^testing.T) {
	for dtype in DType {
		block := dtype_block(dtype)
		testing.expectf(
			t,
			block.elements > 0 && block.bytes > 0,
			"%v has an empty block layout",
			dtype,
		)
		testing.expectf(t, len(dtype_name(dtype)) > 0, "%v has no name", dtype)
	}
}

@(test)
dtype_quantization_is_derived_from_block_size :: proc(t: ^testing.T) {
	testing.expect(t, !dtype_is_quantized(.F32))
	testing.expect(t, !dtype_is_quantized(.I32))
	testing.expect(t, dtype_is_quantized(.Q4_K))
	testing.expect(t, dtype_is_quantized(.IQ4_NL))

	element_bytes, plain := dtype_element_bytes(.BF16)
	testing.expect_value(t, element_bytes, 2)
	testing.expect(t, plain)

	_, quantized_plain := dtype_element_bytes(.Q6_K)
	testing.expect(t, !quantized_plain)
}

@(test)
dtype_byte_sizes_pack_whole_blocks :: proc(t: ^testing.T) {
	testing.expect_value(t, dtype_byte_size(.F32, 4096), 16_384)
	testing.expect_value(t, dtype_byte_size(.Q4_K, 256 * 4), 144 * 4)
	testing.expect_value(t, dtype_block_count(.Q8_0, 32), 1)
	testing.expect_value(t, dtype_block_count(.Q8_0, 33), 2)
	// Padding is explicit so callers can never silently overflow a buffer.
	testing.expect_value(t, dtype_padded_byte_size(.Q8_0, 33), 34 * 2)
}
