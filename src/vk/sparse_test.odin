package vk

import "core:fmt"
import "core:slice"
import "core:testing"

// Memory comes and goes under a fixed handle; what stays backed keeps its
// contents, on both the compute and the transfer queue.
@(test)
sparse_buffer_blocks_come_and_go :: proc(t: ^testing.T) {
	// It compares the VRAM counter of the whole process.
	test_exclusive()
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	if !ctx.caps.sparse_buffers {
		fmt.println("skipping sparse buffer test: not supported by this queue")
		return
	}
	BLOCK :: u64(1) << 20
	before := vram_usage().vram_allocated_bytes
	sparse, err := create_sparse_buffer(&ctx, 3*BLOCK+4096, block_bytes = BLOCK)
	if !testing.expect_value(t, err, Vk_Error.None) {
		return
	}
	defer destroy_sparse_buffer(&ctx, &sparse, context.allocator)
	testing.expect_value(t, len(sparse.blocks), 4)
	testing.expect_value(t, vram_usage().vram_allocated_bytes, before)
	handle := sparse.handle
	testing.expect_value(t, sparse_set_backed(&ctx, &sparse, {0, 2, 3}, true), Vk_Error.None)
	testing.expect_value(t, sparse.backed_bytes, 2*BLOCK+sparse_block_size(&sparse, 3))
	testing.expect_value(t, vram_usage().vram_allocated_bytes, before+sparse.backed_bytes)

	pattern := make([]u8, int(BLOCK))
	defer delete(pattern)
	for &value, index in pattern {
		value = u8(index*7 + index>>9)
	}
	staging, staging_err := create_buffer(&ctx, BLOCK, .Readback)
	if !testing.expect_value(t, staging_err, Vk_Error.None) {
		return
	}
	defer destroy_buffer(&ctx, &staging)
	got := slice.from_ptr((^u8)(staging.mapped), int(BLOCK))
	copy(got, pattern)
	testing.expect_value(t, copy_buffer(&ctx, &sparse.buffer, &staging, BLOCK, 2*BLOCK), Vk_Error.None)
	testing.expect_value(t, sparse_set_backed(&ctx, &sparse, {0}, false), Vk_Error.None)
	testing.expect_value(t, sparse_set_backed(&ctx, &sparse, {1}, true), Vk_Error.None)
	slice.zero(got)
	testing.expect_value(t, copy_buffer(&ctx, &staging, &sparse.buffer, BLOCK, 0, 2*BLOCK), Vk_Error.None)
	testing.expect(t, slice.equal(got, pattern), "a backed block lost its contents")
	testing.expect_value(t, sparse.handle, handle)
	testing.expect(t, sparse.blocks[0].memory == 0 && sparse.blocks[1].memory != 0)
}
