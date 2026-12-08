package cpu

import "core:mem"
import "../quant"
import "../tensor"

// Reusable per-token workspace for the quantized kernels.
//
// The buffers are sized for `max_rows` activation rows of `max_cols` elements
// each, which lets one Scratch serve both decode (one row) and prefill (up to
// `max_rows` rows) without allocating inside a forward pass.
//
// Scratch owns its slices; destroy it with scratch_destroy. It is safe to share
// between threads because each matmul pass assigns every worker a disjoint
// row range, but a single Scratch must not be used by two concurrent forward
// passes.
Scratch :: struct {
	// Q8_K activations, `max_rows * ceil(max_cols / QK_K)` blocks.
	q8_k: []quant.Block_Q8_K,
	// Q8_0 activations, `max_rows * ceil(max_cols / QK8_0)` blocks.
	q8_0: []quant.Block_Q8_0,
	// F32 scratch rows, `max_rows * max_cols` elements.
	f32:      []f32,
	max_cols: int,
	max_rows: int,
	allocator: mem.Allocator,
}

// Allocates the quantization and F32 workspaces for `max_rows` rows of
// `max_cols` elements. Memory comes from `allocator`, which scratch_destroy
// reuses. Re-initializing an already initialized Scratch releases the old
// buffers first.
//
// `max_cols` is rounded up to whole quant blocks; kernels that need more than
// the configured size assert. On failure the Scratch is left zeroed.
scratch_init :: proc(
	scratch: ^Scratch,
	max_cols: int,
	max_rows := 1,
	allocator := context.allocator,
	loc := #caller_location,
) -> (err: mem.Allocator_Error) {
	ensure(scratch != nil, "scratch must not be nil")
	ensure(max_cols >= 0, "max_cols must be non-negative")
	ensure(max_rows >= 1, "max_rows must be at least one")

	scratch_destroy(scratch)
	scratch.allocator = allocator
	scratch.max_cols = max_cols
	scratch.max_rows = max_rows

	blocks_k := tensor.dtype_block_count(.Q8_K, max_cols)
	blocks_q8_0 := tensor.dtype_block_count(.Q8_0, max_cols)

	scratch.q8_k, err = make([]quant.Block_Q8_K, blocks_k*max_rows, allocator, loc)
	if err != nil {
		scratch_destroy(scratch)
		return
	}
	scratch.q8_0, err = make([]quant.Block_Q8_0, blocks_q8_0*max_rows, allocator, loc)
	if err != nil {
		scratch_destroy(scratch)
		return
	}
	scratch.f32, err = make([]f32, max_cols*max_rows, allocator, loc)
	if err != nil {
		scratch_destroy(scratch)
		return
	}
	return nil
}

// Releases every buffer and zeroes the Scratch. Destroying a zero value is a
// no-op.
scratch_destroy :: proc(scratch: ^Scratch) {
	if scratch == nil {
		return
	}
	allocator := scratch.allocator
	delete(scratch.q8_k, allocator)
	delete(scratch.q8_0, allocator)
	delete(scratch.f32, allocator)
	scratch^ = {}
}
