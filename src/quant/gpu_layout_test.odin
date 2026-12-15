package quant

import "core:testing"

@(test)
q8_0_gpu_byte_size_whole_blocks :: proc(t: ^testing.T) {
	size, ok := q8_0_gpu_byte_size(0)
	testing.expect(t, ok && size == 0)
	size, ok = q8_0_gpu_byte_size(34 * 3)
	testing.expect(t, ok && size == 36 * 3)
	_, ok = q8_0_gpu_byte_size(35)
	testing.expect(t, !ok)
	_, ok = q8_0_gpu_byte_size(-34)
	testing.expect(t, !ok)
}

@(test)
q8_0_gpu_repack_decodes_exactly :: proc(t: ^testing.T) {
	blocks: [3]Block_Q8_0
	for &block, index in blocks {
		block.d = f32_to_f16(0.125 * f32(index + 1))
		for element in 0 ..< QK8_0 {
			block.qs[element] = i8(element * 7 + index * 31 - 100)
		}
	}
	gpu, ok := repack_q8_0_blocks_for_gpu(blocks[:])
	testing.expect(t, ok)
	defer delete(gpu)
	testing.expect_value(t, len(gpu), 3 * Q8_0_GPU_BLOCK_BYTES)
	for &block, index in blocks {
		want := dequantize_q8_0(block)
		base := index * Q8_0_GPU_BLOCK_BYTES
		testing.expect_value(t, gpu[base + 2], u8(0))
		testing.expect_value(t, gpu[base + 3], u8(0))
		testing.expect_value(t, u16(gpu[base]) | u16(gpu[base + 1]) << 8, block.d)
		scale := f16_to_f32(block.d)
		for element in 0 ..< QK8_0 {
			got := scale * f32(i8(gpu[base + 4 + element]))
			testing.expectf(t, got == want[element], "block %v[%v]: got %v want %v", index, element, got, want[element])
		}
	}
}

@(test)
q8_0_gpu_repack_rejects_bad_sizes :: proc(t: ^testing.T) {
	bad_src: [35]u8
	good_src: [34]u8
	_, ok := repack_q8_0_for_gpu(bad_src[:])
	testing.expect(t, !ok)
	dst: [36]u8
	testing.expect(t, !repack_q8_0_for_gpu_into(dst[:], bad_src[:]))
	testing.expect(t, !repack_q8_0_for_gpu_into(dst[:35], good_src[:]))
}
