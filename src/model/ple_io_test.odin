package model

import "core:testing"

@(test)
test_ple_io_window_recovery :: proc(t: ^testing.T) {
	file, table, path, opened := ple_batch_setup(t, "ternshift_ple_io_window.gguf")
	if !opened {
		delete(path)
		return
	}
	defer ple_batch_teardown(file, path)
	table.cols /= 2
	table.row_bytes /= 2
	table.n_rows *= 2
	tokens: [80]i32
	for &token, index in tokens {
		token = i32(table.n_rows - 1 - index)
	}
	want, got: [len(tokens) * 64]f32
	if !ple_batch_reference(t, table, tokens[:], want[:]) {
		return
	}
	cache: PLE_Cold_Cache
	if !testing.expect(t, ple_cold_cache_init(&cache, table, 3 * table.row_bytes) == .None) {
		return
	}
	defer ple_cold_cache_destroy(&cache)
	scratch: Qwen4_Ple_Batch_Scratch
	if !testing.expect(t, qwen4_ple_batch_init(&scratch, len(tokens)) == .None) {
		return
	}
	defer qwen4_ple_batch_destroy(&scratch)

	shifted := table.info^
	shifted.offset += 1
	cache.table.info = &shifted
	_, _, reads, ok := qwen4_ple_batch_fetch(&cache, &scratch, tokens[:], got[:])
	testing.expect(t, !ok)
	testing.expect_value(t, reads, PLE_IO_DEPTH)
	testing.expect_value(t, cache.misses, u64(PLE_IO_DEPTH))
	cache.table.info = table.info
	for pass in 0 ..< 2 {
		when ODIN_OS == .Linux {
			if pass == 1 {
				ple_io_ring_destroy(&scratch.io.async)
			}
		}
		ple_cold_cache_destroy(&cache)
		if !testing.expect(t, ple_cold_cache_init(&cache, table, 3 * table.row_bytes) == .None) {
			return
		}
		_, _, reads, ok = qwen4_ple_batch_fetch(&cache, &scratch, tokens[:], got[:])
		testing.expect(t, ok)
		testing.expect_value(t, reads, len(tokens))
		testing.expect(t, ple_batch_expect_bits(t, got[:], want[:]))
		testing.expect_value(t, cache.evictions, u64(len(tokens) - 3))
		testing.expect_value(t, cache.slots[cache.lru_head].row, i64(tokens[0]))
	}
}
