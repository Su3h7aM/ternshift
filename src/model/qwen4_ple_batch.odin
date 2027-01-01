package model

@(require) import "core:fmt"
import "core:mem"
import "core:slice"
import cpu "../cpu"
import tensor "../tensor"
import tracy "../tracy"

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
// The arrays are sized `max_tokens` and reused in place. The I/O window
// grows lazily with row width. `pairs` records each element's `(row_id, token_idx)`, `unique_rows`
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
	group_starts:    []int,
	unique_resident: []bool,
	miss_rows:       []i32,
	io:              Ple_IO,
	prefetch:        Ple_Prefetch,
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
	group_starts, group_err := make([]int, max_tokens, allocator, loc)
	if group_err != nil {
		return .Out_Of_Memory
	}
	built.group_starts = group_starts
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
	raw, raw_err := make([]u8, min(max_tokens, PLE_IO_DEPTH) * QWEN4_PLE_ROW_BYTES, allocator, loc)
	if raw_err != nil {
		return .Out_Of_Memory
	}
	built.io.raw = raw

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
	ple_prefetch_destroy(scratch)
	ple_io_destroy(&scratch.io, allocator)
	delete(scratch.pairs, allocator, loc)
	delete(scratch.unique_rows, allocator, loc)
	delete(scratch.group_starts, allocator, loc)
	delete(scratch.unique_resident, allocator, loc)
	delete(scratch.miss_rows, allocator, loc)
	scratch^ = {}
}

qwen4_ple_fetch_rows :: proc(
	cache: ^PLE_Cold_Cache,
	scratch: ^Qwen4_Ple_Batch_Scratch,
	rows: []u32,
	out_embeddings: []f32,
	pool: ^tensor.Thread_Pool = nil,
) -> bool {
	if scratch == nil || len(rows) > len(scratch.miss_rows) {
		return false
	}
	tokens := scratch.miss_rows[:len(rows)]
	for row, index in rows {
		tokens[index] = i32(row)
	}
	_, _, _, ok := qwen4_ple_batch_fetch(cache, scratch, tokens, out_embeddings, pool)
	return ok
}

// qwen4_ple_batch_fetch resolves the PLE embeddings of a whole batch in one
// deduplicated, offset-sorted pass over `cache`, writing element `t` to
// `out_embeddings[t * ple_dim : (t + 1) * ple_dim]` in the caller's order,
// where `ple_dim` is the table width (`cache.table.cols`, 128 for the observed
// model). All bookkeeping reuses `scratch`.
//
// Each element of `tokens` is a resolved PLE row index: the value
// `ple_cold_cache_row` would take. Prefill callers hash each token and its
// predecessors into row indices first, exactly as `qwen4_ple_apply` does with
// `cpu.qwen4_ple_hash_token`, then flatten those rows into one batch. Bounds
// match `ple_cold_cache_row`: a row outside `[0, cache.table.n_rows)` fails
// the whole fetch before any disk read happens.
//
// Resident rows are served first; the unique missing rows are then loaded
// in ascending windows, with completions committed in row order. Each
// row's embedding is copied into `out_embeddings` the moment it is resolved,
// so when the unique rows outnumber the cache slots the already-served rows
// may be evicted freely: the load proceeds in ascending order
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
	pool: ^tensor.Thread_Pool = nil,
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
	   len(scratch.group_starts) < len(tokens) ||
	   len(scratch.miss_rows) < len(tokens) {
		return 0, 0, 0, false
	}
	table_dtype := cache.table.dtype
	if cache.table.file == nil || cache.table.info == nil || !qwen4_matrix_dtype(table_dtype) ||
	   ple_dim <= 0 || ple_dim % tensor.dtype_block_elements(table_dtype) != 0 ||
	   cache.table.row_bytes <= 0 || cache.row_bytes != cache.table.row_bytes ||
	   cache.table.row_bytes != tensor.dtype_byte_size(table_dtype, ple_dim) ||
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

	ple_cold_cache_begin_step(cache)
	count := len(tokens)
	pairs := scratch.pairs[:count]
	for token, index in tokens {
		pairs[index] = {row_id = int(token), token_idx = index}
	}
	slice.sort_by(pairs, proc(left, right: Qwen4_Ple_Batch_Pair) -> bool {
		return left.row_id < right.row_id
	})
	for pair, index in pairs {
		if index == 0 || pairs[index-1].row_id != pair.row_id {
			scratch.unique_rows[unique_rows] = i32(pair.row_id)
			scratch.group_starts[unique_rows] = index
			scratch.unique_resident[unique_rows] = qwen4_ple_batch_cache_resident(cache, pair.row_id)
			unique_rows += 1
		}
	}

	groups := scratch.group_starts[:unique_rows]
	for index in 0 ..< unique_rows {
		if !scratch.unique_resident[index] {
			continue
		}
		data, hit := ple_cold_cache_row(cache, int(scratch.unique_rows[index]))
		if !hit {
			return unique_rows, cache_hits, 0, false
		}
		group := ple_batch_group(pairs, groups, index)
		qwen4_ple_batch_write_row(group, data, table_dtype, out_embeddings, ple_dim)
		cache_hits += 1
	}

	job := &scratch.prefetch
	ple_prefetch_wait(job)
	defer {
		job.count = 0
		job.done_count = 0
	}
	prefetched := job.count > 0 && job.ok && job.done_count >= job.count &&
		job.table.file == cache.table.file &&
		job.table.info == cache.table.info && job.table.row_bytes == cache.row_bytes
	indices: [PLE_IO_DEPTH]int
	slots: [PLE_IO_DEPTH]int
	cursor := 0
	for disk_reads < unique_rows - cache_hits {
		size := min(PLE_IO_DEPTH, unique_rows - cache_hits - disk_reads)
		rows := scratch.miss_rows[disk_reads:disk_reads + size]
		for &row, slot in rows {
			for scratch.unique_resident[cursor] {
				cursor += 1
			}
			indices[slot] = cursor
			row = scratch.unique_rows[cursor]
			cursor += 1
		}
		raw := job.data
		covered := prefetched
		if covered {
			for row, slot in rows {
				picked := ple_prefetch_lookup(job, row)
				if picked < 0 {
					covered = false
					break
				}
				slots[slot] = picked
			}
			if covered {
				for row, slot in rows {
					start := slots[slot] * cache.row_bytes
					data := raw[start:start + cache.row_bytes]
					ple_batch_insert(cache, row, data)
					group := ple_batch_group(pairs, groups, indices[slot])
					qwen4_ple_batch_write_row(group, data, table_dtype, out_embeddings, ple_dim)
				}
				disk_reads += size
				continue
			}
		}
		wait_zone := tracy.zone("tier.wait")
		ok_read := ple_io_read(scratch, cache.table, rows, pool)
		when tracy.ENABLED {
			text: [192]u8
			tracy.zone_text(
				wait_zone,
				fmt.bprintf(
					text[:],
					"move=SSD->RAM purpose=ple_row mechanism=%s label=",
					scratch.io.last_mechanism,
				),
			)
		}
		_ = wait_zone
		if !ok_read {
			return unique_rows, cache_hits, disk_reads, false
		}
		raw = scratch.io.raw
		for row, slot in rows {
			start := slot * cache.row_bytes
			data := raw[start:start + cache.row_bytes]
			ple_batch_insert(cache, row, data)
			group := ple_batch_group(pairs, groups, indices[slot])
			qwen4_ple_batch_write_row(group, data, table_dtype, out_embeddings, ple_dim)
		}
		disk_reads += size
	}
	return unique_rows, cache_hits, disk_reads, true
}

// qwen4_ple_warm_rows loads the persisted hot rows into the cold PLE cache
// before the first token. It admits at most one row per cache slot, reads in
// ascending chunks through the batched read path, and does not count the warm
// load as decode misses. A row outside the table is skipped. The return value
// is the number of rows admitted.
qwen4_ple_warm_rows :: proc(cache: ^PLE_Cold_Cache, rows: []Tier_Heat_Row) -> int {
	tracy.zone("qwen4.ple_warm")
	if cache == nil || len(rows) == 0 || len(cache.slots) == 0 || cache.table.file == nil ||
	   cache.table.info == nil || cache.row_bytes <= 0 || cache.table.row_bytes != cache.row_bytes ||
	   len(cache.buckets) == 0 {
		return 0
	}
	count := min(len(rows), len(cache.slots))
	if count > max(int) / size_of(i32) {
		return 0
	}
	ordered, alloc_err := make([]i32, count, context.temp_allocator)
	if alloc_err != nil {
		return 0
	}
	defer delete(ordered, context.temp_allocator)
	for entry, index in rows[:count] {
		if entry.row >= u64(cache.table.n_rows) {
			ordered[index] = -1
		} else {
			ordered[index] = i32(entry.row)
		}
	}
	slice.sort(ordered)
	scratch: Qwen4_Ple_Batch_Scratch
	if init_err := qwen4_ple_batch_init(&scratch, PLE_IO_DEPTH); init_err != .None {
		return 0
	}
	defer qwen4_ple_batch_destroy(&scratch)
	admitted := 0
	for start := 0; start < len(ordered); start += PLE_IO_DEPTH {
		end := min(start + PLE_IO_DEPTH, len(ordered))
		batch := ordered[start:end]
		valid := 0
		for row in batch {
			if row >= 0 {
				batch[valid] = row
				valid += 1
			}
		}
		if valid == 0 {
			continue
		}
		batch = batch[:valid]
		if !ple_io_read(&scratch, cache.table, batch) {
			break
		}
		for row, slot in batch {
			first := slot * cache.row_bytes
			if ple_cold_cache_admit(cache, i64(row), scratch.io.raw[first:first + cache.row_bytes], count_stats = false) {
				admitted += 1
			}
		}
	}
	return admitted
}

@(private)
ple_batch_group :: proc(pairs: []Qwen4_Ple_Batch_Pair, starts: []int, index: int) -> []Qwen4_Ple_Batch_Pair {
	end := index + 1 < len(starts) ? starts[index + 1] : len(pairs)
	return pairs[starts[index]:end]
}

@(private)
ple_batch_insert :: proc(cache: ^PLE_Cold_Cache, row: i32, data: []u8) {
	_ = ple_cold_cache_admit(cache, i64(row), data)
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
	pairs: []Qwen4_Ple_Batch_Pair,
	row_data: []u8,
	dtype: tensor.DType,
	out_embeddings: []f32,
	ple_dim: int,
) {
	first := pairs[0].token_idx * ple_dim
	embedding := out_embeddings[first:first + ple_dim]
	row := [1]u32{0}
	cpu.qwen4_ple_embed_rows(embedding, row_data, dtype, row[:], 1, ple_dim)
	for pair in pairs[1:] {
		base := pair.token_idx * ple_dim
		copy(out_embeddings[base:base + ple_dim], embedding)
	}
}
