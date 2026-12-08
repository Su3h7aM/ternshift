package model

import "core:mem"
import cpu "../cpu"
import tensor "../tensor"

// Qwen4_Ple_Batch_Pair binds one batch element to the PLE table row it needs.
//
// `row_id` is a resolved row index (see `qwen4_ple_batch_fetch`), and
// `token_idx` is the element's position in the caller's batch, i.e. the row of
// `out_embeddings` its embedding lands in.
Qwen4_Ple_Batch_Pair :: struct {
	row_id:    int,
	token_idx: int,
}

// Qwen4_Ple_Batch_Scratch is the reusable workspace of one
// `qwen4_ple_batch_fetch` call, allocated once for `max_tokens` elements.
//
// Every array is sized `max_tokens` and reused in place, so a fetch allocates
// nothing: `pairs` records each element's `(row_id, token_idx)`, `unique_rows`
// holds the deduplicated row ids in ascending order after a fetch,
// `unique_resident` marks which of those rows were already in the cache when
// the fetch started, and `miss_rows` records the unique missing rows in the
// order they were loaded from disk (strictly ascending). The zero value is
// valid and holds nothing; `qwen4_ple_batch_destroy` releases it.
Qwen4_Ple_Batch_Scratch :: struct {
	allocator:       mem.Allocator,
	max_tokens:      int,
	pairs:           []Qwen4_Ple_Batch_Pair,
	unique_rows:     []i32,
	unique_resident: []bool,
	miss_rows:       []i32,
}

// qwen4_ple_batch_init allocates the scratch arrays for batches of at most
// `max_tokens` elements. A non-positive bound is `.Invalid_Argument`; on
// failure the scratch is left zeroed.
qwen4_ple_batch_init :: proc(
	scratch: ^Qwen4_Ple_Batch_Scratch,
	max_tokens: int,
	allocator := context.allocator,
	loc := #caller_location,
) -> (err: Qwen4_Error) {
	if scratch == nil {
		return .Invalid_Argument
	}
	scratch^ = {}
	if max_tokens <= 0 {
		return .Invalid_Argument
	}

	built: Qwen4_Ple_Batch_Scratch
	built.allocator = allocator
	built.max_tokens = max_tokens
	defer if err != .None {
		qwen4_ple_batch_destroy(&built)
	}

	pairs, pairs_err := make([]Qwen4_Ple_Batch_Pair, max_tokens, allocator, loc)
	if pairs_err != nil {
		return .Out_Of_Memory
	}
	built.pairs = pairs
	unique, unique_err := make([]i32, max_tokens, allocator, loc)
	if unique_err != nil {
		return .Out_Of_Memory
	}
	built.unique_rows = unique
	resident, resident_err := make([]bool, max_tokens, allocator, loc)
	if resident_err != nil {
		return .Out_Of_Memory
	}
	built.unique_resident = resident
	misses, misses_err := make([]i32, max_tokens, allocator, loc)
	if misses_err != nil {
		return .Out_Of_Memory
	}
	built.miss_rows = misses

	scratch^ = built
	return .None
}

// qwen4_ple_batch_destroy releases every scratch array. A zero scratch and a
// second call are no-ops.
qwen4_ple_batch_destroy :: proc(scratch: ^Qwen4_Ple_Batch_Scratch, loc := #caller_location) {
	if scratch == nil {
		return
	}
	allocator := scratch.allocator
	delete(scratch.pairs, allocator, loc)
	delete(scratch.unique_rows, allocator, loc)
	delete(scratch.unique_resident, allocator, loc)
	delete(scratch.miss_rows, allocator, loc)
	scratch^ = {}
}

// qwen4_ple_batch_fetch resolves the PLE embeddings of a whole batch in one
// deduplicated, offset-sorted pass over `cache`, writing element `t` to
// `out_embeddings[t * ple_dim : (t + 1) * ple_dim]` in the caller's order,
// where `ple_dim` is the table width (`cache.table.cols`, 128 for the observed
// model). It allocates nothing: all bookkeeping reuses `scratch`.
//
// Each element of `tokens` is a resolved PLE row index: the value
// `ple_cold_cache_row` would take. Prefill callers hash each token and its
// predecessors into row indices first, exactly as `qwen4_ple_apply` does with
// `cpu.qwen4_ple_hash_token`, then flatten those rows into one batch. Bounds
// match `ple_cold_cache_row`: a row outside `[0, cache.table.n_rows)` fails
// the whole fetch before any disk read happens.
//
// Resident rows are served first; the unique missing rows are then loaded
// exactly once each, in strictly ascending row order, so the `pread`s walk
// the cold shard monotonically instead of jumping with token order. Each
// row's embedding is copied into `out_embeddings` the moment it is resolved,
// so when the unique rows outnumber the cache slots the already-served rows
// may be evicted freely: the load proceeds in cache-sized ascending passes
// with no re-reads and no thrashing, and every element still gets its exact
// embedding. On success `unique_rows` is the number of distinct rows in the
// batch, `cache_hits` the number of those distinct rows already resident when
// the fetch started, and `disk_reads` the number of rows read from disk
// (`unique_rows - cache_hits`); the loaded rows in ascending order are left
// in `scratch.miss_rows[:disk_reads]`. An empty batch succeeds with zeroes.
qwen4_ple_batch_fetch :: proc(
	cache: ^PLE_Cold_Cache,
	scratch: ^Qwen4_Ple_Batch_Scratch,
	tokens: []i32,
	out_embeddings: []f32,
) -> (unique_rows: int, cache_hits: int, disk_reads: int, ok: bool) {
	if cache == nil || scratch == nil {
		return 0, 0, 0, false
	}
	if len(tokens) == 0 {
		return 0, 0, 0, true
	}
	ple_dim := cache.table.cols
	if len(tokens) > scratch.max_tokens || len(scratch.pairs) < len(tokens) ||
	   len(scratch.unique_rows) < len(tokens) || len(scratch.unique_resident) < len(tokens) ||
	   len(scratch.miss_rows) < len(tokens) {
		return 0, 0, 0, false
	}
	if cache.table.file == nil || cache.table.info == nil || cache.table.dtype != tensor.DType.IQ4_NL ||
	   ple_dim <= 0 || ple_dim % QWEN4_PLE_ROW_BLOCK != 0 ||
	   cache.table.row_bytes <= 0 || cache.row_bytes != cache.table.row_bytes ||
	   cache.table.row_bytes != tensor.dtype_byte_size(cache.table.dtype, ple_dim) ||
	   len(cache.slots) == 0 || len(cache.buckets) == 0 {
		return 0, 0, 0, false
	}
	if len(tokens) > max(int) / ple_dim || len(out_embeddings) < len(tokens) * ple_dim {
		return 0, 0, 0, false
	}
	for token in tokens {
		if token < 0 || int(token) >= cache.table.n_rows {
			return 0, 0, 0, false
		}
	}

	count := len(tokens)
	for token, index in tokens {
		scratch.pairs[index] = Qwen4_Ple_Batch_Pair{row_id = int(token), token_idx = index}
		scratch.unique_rows[index] = token
	}
	qwen4_ple_batch_sort_i32(scratch.unique_rows[:count])
	unique := 0
	for index in 0 ..< count {
		row := scratch.unique_rows[index]
		if unique == 0 || scratch.unique_rows[unique - 1] != row {
			scratch.unique_rows[unique] = row
			unique += 1
		}
	}
	unique_rows = unique
	for index in 0 ..< unique {
		scratch.unique_resident[index] = qwen4_ple_batch_cache_resident(cache, int(scratch.unique_rows[index]))
	}

	// Serve the resident rows first. Looking a row up through the cache counts
	// the hit and touches its LRU links exactly like a per-token lookup would.
	for index in 0 ..< unique {
		if !scratch.unique_resident[index] {
			continue
		}
		row := int(scratch.unique_rows[index])
		data, hit_ok := ple_cold_cache_row(cache, row)
		if !hit_ok {
			return unique_rows, cache_hits, disk_reads, false
		}
		qwen4_ple_batch_write_row(scratch, count, row, data, out_embeddings, ple_dim)
		cache_hits += 1
	}

	// Load each unique miss once, in ascending passes of at most one cacheful
	// of rows. Writes land in `out_embeddings` immediately, so a pass may evict
	// anything (resident rows included) without losing resolved embeddings.
	pass_rows := len(cache.slots)
	for pass_start := 0; pass_start < unique; pass_start += pass_rows {
		pass_end := min(pass_start + pass_rows, unique)
		for index in pass_start ..< pass_end {
			if scratch.unique_resident[index] {
				continue
			}
			row := int(scratch.unique_rows[index])
			data, load_ok := ple_cold_cache_row(cache, row)
			if !load_ok {
				return unique_rows, cache_hits, disk_reads, false
			}
			qwen4_ple_batch_write_row(scratch, count, row, data, out_embeddings, ple_dim)
			scratch.miss_rows[disk_reads] = i32(row)
			disk_reads += 1
		}
	}
	return unique_rows, cache_hits, disk_reads, true
}

// qwen4_ple_batch_cache_resident reports whether `row` currently occupies a
// cache slot, walking the same hash bucket as `ple_cold_cache_row` but leaving
// the LRU links and the hit/miss counters untouched. It loads nothing.
@(private)
qwen4_ple_batch_cache_resident :: proc(cache: ^PLE_Cold_Cache, row: int) -> bool {
	if cache == nil || row < 0 || len(cache.buckets) == 0 || len(cache.slots) == 0 {
		return false
	}
	bucket := u64(row) & cache.bucket_mask
	index := cache.buckets[bucket]
	for index >= 0 {
		if int(index) >= len(cache.slots) {
			return false
		}
		slot := &cache.slots[index]
		if slot.row == i64(row) {
			return true
		}
		index = slot.hash_next
	}
	return false
}

// qwen4_ple_batch_write_row dequantizes one resolved row into every batch
// element that asked for it. It runs while the row bytes are still resident,
// so a later eviction cannot change what was copied out.
@(private)
qwen4_ple_batch_write_row :: proc(
	scratch: ^Qwen4_Ple_Batch_Scratch,
	count: int,
	row_id: int,
	row_data: []u8,
	out_embeddings: []f32,
	ple_dim: int,
) {
	dummy := [1]u32{0}
	for index in 0 ..< count {
		pair := &scratch.pairs[index]
		if pair.row_id != row_id {
			continue
		}
		base := pair.token_idx * ple_dim
		cpu.qwen4_ple_embed_rows_iq4_nl(out_embeddings[base:base + ple_dim], row_data, dummy[:], 1, ple_dim)
	}
}

// qwen4_ple_batch_sort_i32 sorts `values` in place by insertion. Batches are
// at most a few hundred rows, so the quadratic sort costs less than the disk
// reads it saves and, unlike a generic sort helper, cannot allocate.
@(private)
qwen4_ple_batch_sort_i32 :: proc(values: []i32) {
	for index in 1 ..< len(values) {
		value := values[index]
		cursor := index
		for cursor > 0 && values[cursor - 1] > value {
			values[cursor] = values[cursor - 1]
			cursor -= 1
		}
		values[cursor] = value
	}
}
