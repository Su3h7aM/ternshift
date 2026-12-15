package quant

import "core:mem"

// GPU Q8_0 layout: the device-side repack of the 34-byte GGUF Q8_0 block.
//
// One GPU block is 36 bytes: the fp16 scale (2 bytes, exactly the bits the
// GGUF block stores), 2 pad bytes, then the 32 signed payload bytes. Every
// block starts on a 4-byte word boundary, so a kernel reads the scale from
// the low half of the block's first word and each payload word directly,
// with no cross-word funnel. The decoded values are exactly the GGUF ones:
// payload bytes and scale bits are copied verbatim and only padding is
// added. The CPU/GGUF layout stays 34 bytes; this layout exists only in
// device buffers built by the Vulkan upload paths.
//
// Q8_0_GPU_BLOCK_BYTES must match Q8_0_BLOCK_BYTES in
// shaders/lib/quant_decode.bento.
Q8_0_GPU_BLOCK_BYTES :: 36

// q8_0_gpu_byte_size is the repacked size of a raw Q8_0 payload of
// `raw_len` bytes. The second result is false when `raw_len` is not a
// whole number of 34-byte blocks.
q8_0_gpu_byte_size :: proc(raw_len: int) -> (int, bool) {
	if raw_len < 0 || raw_len % size_of(Block_Q8_0) != 0 {
		return 0, false
	}
	return raw_len / size_of(Block_Q8_0) * Q8_0_GPU_BLOCK_BYTES, true
}

// repack_q8_0_for_gpu_into writes the GPU layout of the raw Q8_0 payload
// `src` into `dst`, which must be exactly q8_0_gpu_byte_size(len(src))
// bytes. The pad bytes of every block are zero. The second result is
// false and `dst` is left untouched when either length is wrong.
repack_q8_0_for_gpu_into :: proc(dst, src: []u8) -> bool {
	want, ok := q8_0_gpu_byte_size(len(src))
	if !ok || len(dst) != want {
		return false
	}
	raw := size_of(Block_Q8_0)
	for base := 0; base < len(src); base += raw {
		block := dst[base / raw * Q8_0_GPU_BLOCK_BYTES:]
		copy(block, src[base:base + 2])
		block[2] = 0
		block[3] = 0
		copy(block[4:], src[base + 2:base + raw])
	}
	return true
}

// repack_q8_0_for_gpu allocates and returns the GPU layout of the raw
// Q8_0 payload `src`. The second result is false (and nothing is
// allocated) when `src` is not a whole number of blocks.
repack_q8_0_for_gpu :: proc(src: []u8, allocator := context.allocator) -> ([]u8, bool) {
	want, ok := q8_0_gpu_byte_size(len(src))
	if !ok {
		return nil, false
	}
	dst, alloc_err := make([]u8, want, allocator)
	if alloc_err != nil {
		return nil, false
	}
	if !repack_q8_0_for_gpu_into(dst, src) {
		delete(dst, allocator)
		return nil, false
	}
	return dst, true
}

// repack_q8_0_blocks_for_gpu allocates and returns the GPU layout of the
// given 34-byte Q8_0 blocks.
repack_q8_0_blocks_for_gpu :: proc(blocks: []Block_Q8_0, allocator := context.allocator) -> ([]u8, bool) {
	return repack_q8_0_for_gpu(mem.slice_to_bytes(blocks), allocator)
}
