package model

import "core:mem"
import "core:os"
import "core:path/filepath"
import "core:testing"
import cpu "../cpu"
import gguf "../gguf"
import tensor "../tensor"

// ple_batch_rows is the row count of the synthetic cold PLE table the batch
// tests build: enough rows that out-of-order and repeated ids stay interesting
// while the file itself stays tiny.
@(private)
PLE_BATCH_TEST_ROWS :: 64

@(test)
test_qwen4_ple_fetch_rows :: proc(t: ^testing.T) {
	file, table, path, opened := ple_batch_setup(t, "ternshift_ple_decode.gguf")
	if !opened {
		delete(path)
		return
	}
	defer ple_batch_teardown(file, path)
	rows := [16]u32{32, 3, 1, 2, 3, 9, 11, 10, 31, 32, 40, 42, 43, 41, 60, 1}
	tokens: [len(rows)]i32
	for row, index in rows {
		tokens[index] = i32(row)
	}
	want, got: [len(rows) * 128]f32
	if !ple_batch_reference(t, table, tokens[:], want[:]) {
		return
	}
	cache: PLE_Cold_Cache
	if !testing.expect(t, ple_cold_cache_init(&cache, table, len(rows) * table.row_bytes) == .None) {
		return
	}
	defer ple_cold_cache_destroy(&cache)
	scratch: Qwen4_Ple_Batch_Scratch
	if !testing.expect(t, qwen4_ple_batch_init(&scratch, len(rows)) == .None) {
		return
	}
	defer qwen4_ple_batch_destroy(&scratch)
	pool: tensor.Thread_Pool
	if !testing.expect(t, tensor.thread_pool_init(&pool, 2) == .None) {
		return
	}
	defer tensor.thread_pool_destroy(&pool)
	when ODIN_OS == .Linux {
		ple_io_ring_destroy(&scratch.io.async)
	}
	_, hit := ple_cold_cache_row(&cache, 9)
	testing.expect(t, hit)
	testing.expect(t, qwen4_ple_fetch_rows(&cache, &scratch, rows[:], got[:], &pool))
	testing.expect(t, ple_batch_expect_bits(t, got[:], want[:]))
	testing.expect_value(t, cache.misses, u64(13))
	testing.expect_value(t, cache.hits, u64(1))
	for row, index in ([?]i32{1, 2, 3, 10, 11, 31, 32, 40, 41, 42, 43, 60}) {
		testing.expect_value(t, scratch.miss_rows[index], row)
	}
}

// ple_batch_put_u32 appends one little-endian u32 to a synthetic GGUF image.
@(private)
ple_batch_put_u32 :: proc(data: ^[dynamic]u8, value: u32) {
	for shift in 0 ..< 4 {
		append(data, u8(value >> (8 * u32(shift))))
	}
}

// ple_batch_put_u64 appends one little-endian u64 to a synthetic GGUF image.
@(private)
ple_batch_put_u64 :: proc(data: ^[dynamic]u8, value: u64) {
	for shift in 0 ..< 8 {
		append(data, u8(value >> (8 * u32(shift))))
	}
}

// ple_batch_put_text appends one GGUF length-prefixed string.
@(private)
ple_batch_put_text :: proc(data: ^[dynamic]u8, text: string) {
	ple_batch_put_u64(data, u64(len(text)))
	for index in 0 ..< len(text) {
		append(data, text[index])
	}
}

// ple_batch_build_image builds a one-tensor GGUF holding `rows` IQ4_NL rows of
// `QWEN4_PLE_ROW_BYTES` bytes. Every block carries scale 1.0 (f16 bits
// `0x3c00`) and a row-dependent nibble pattern, so rows dequantize to finite,
// pairwise distinct embeddings.
@(private)
ple_batch_build_image :: proc(rows: int) -> [dynamic]u8 {
	data: [dynamic]u8
	for symbol in gguf.GGUF_MAGIC {
		append(&data, u8(symbol))
	}
	ple_batch_put_u32(&data, 3)
	ple_batch_put_u64(&data, 1)
	ple_batch_put_u64(&data, 0)
	ple_batch_put_text(&data, QWEN4_PLE_TABLE_NAME)
	ple_batch_put_u32(&data, 2)
	ple_batch_put_u64(&data, 128)
	ple_batch_put_u64(&data, u64(rows))
	ple_batch_put_u32(&data, u32(gguf.GGML_Type.IQ4_NL))
	ple_batch_put_u64(&data, 0)
	for len(data) % int(gguf.DEFAULT_ALIGNMENT) != 0 {
		append(&data, 0)
	}
	for row in 0 ..< rows {
		for block in 0 ..< QWEN4_PLE_ROW_BYTES / 18 {
			append(&data, 0x00, 0x3c)
			for index in 0 ..< 16 {
				append(&data, u8((row * 13 + block * 29 + index * 7) % 256))
			}
		}
	}
	return data
}

// ple_batch_setup writes the synthetic table to a temp file, opens it cold and
// resolves its `Cold_Tensor_Ref`. The caller owns `path` and must close the
// file, remove the path and delete the string.
@(private)
ple_batch_setup :: proc(t: ^testing.T, name: string) -> (file: ^gguf.File, table: Cold_Tensor_Ref, path: string, ok: bool) {
	dir, dir_err := os.temp_directory(context.allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return nil, {}, "", false
	}
	defer delete(dir, context.allocator)
	joined, join_err := filepath.join([]string{dir, name}, context.allocator)
	if !testing.expectf(t, join_err == nil, "join temp path: %v", join_err) {
		return nil, {}, "", false
	}
	path = joined

	image := ple_batch_build_image(PLE_BATCH_TEST_ROWS)
	defer delete(image)
	if !testing.expectf(t, os.write_entire_file(path, image[:]) == nil, "write synthetic PLE gguf") {
		return nil, {}, path, false
	}
	opened, open_err := gguf.open(path, .Cold_Fd)
	if !testing.expectf(t, open_err == .None, "open synthetic PLE gguf: %v", open_err) {
		return nil, {}, path, false
	}
	info, found := gguf.find_tensor(opened, QWEN4_PLE_TABLE_NAME)
	if !testing.expect(t, found, "synthetic PLE tensor must be present") {
		gguf.close(opened)
		return nil, {}, path, false
	}
	table = Cold_Tensor_Ref{
		file      = opened,
		info      = info,
		dtype     = .IQ4_NL,
		cols      = 128,
		n_rows    = PLE_BATCH_TEST_ROWS,
		row_bytes = QWEN4_PLE_ROW_BYTES,
	}
	return opened, table, path, true
}

// ple_batch_teardown closes a synthetic table and removes its temp file.
@(private)
ple_batch_teardown :: proc(file: ^gguf.File, path: string) {
	gguf.close(file)
	os.remove(path)
	delete(path, context.allocator)
}

// ple_batch_reference resolves a batch the slow way, one token at a time
// through `ple_cold_cache_row` and the same IQ4_NL dequantizer the forward
// path uses, into `out`.
@(private)
ple_batch_reference :: proc(t: ^testing.T, table: Cold_Tensor_Ref, tokens: []i32, out: []f32) -> bool {
	cache: PLE_Cold_Cache
	if init_err := ple_cold_cache_init(&cache, table, table.n_rows * table.row_bytes); !testing.expectf(t, init_err == .None, "reference cache init: %s", qwen4_error_string(init_err)) {
		return false
	}
	defer ple_cold_cache_destroy(&cache)
	dummy := [1]u32{0}
	for token, index in tokens {
		data, row_ok := ple_cold_cache_row(&cache, int(token))
		if !testing.expectf(t, row_ok, "reference row %d must read", token) {
			return false
		}
		base := index * table.cols
		cpu.qwen4_ple_embed_rows_iq4_nl(out[base:base + table.cols], data, dummy[:], 1, table.cols)
	}
	return true
}

// ple_batch_expect_bits requires two f32 buffers to agree bit for bit.
@(private)
ple_batch_expect_bits :: proc(t: ^testing.T, got, want: []f32) -> bool {
	if !testing.expect_value(t, len(got), len(want)) {
		return false
	}
	for index in 0 ..< len(got) {
		if transmute(u32)got[index] != transmute(u32)want[index] {
			return testing.expectf(t, false, "embedding %d differs: got %v want %v", index, got[index], want[index])
		}
	}
	return true
}

@(test)
test_qwen4_ple_batch_parity_dedup_overflow :: proc(t: ^testing.T) {
	file, table, path, setup_ok := ple_batch_setup(t, "ternshift_ple_batch_parity.gguf")
	if !setup_ok {
		defer delete(path, context.allocator)
		return
	}
	defer ple_batch_teardown(file, path)
	// The synthetic table must satisfy the real geometry the batch relies on.
	testing.expect_value(t, table.row_bytes, QWEN4_PLE_ROW_BYTES)
	testing.expect_value(t, table.cols, 128)

	// Repeated tokens, out of order: five unique rows across ten elements.
	tokens := []i32{40, 7, 40, 13, 7, 55, 13, 40, 2, 55}
	want := make([]f32, len(tokens) * table.cols)
	defer delete(want)
	if !ple_batch_reference(t, table, tokens, want[:]) {
		return
	}

	// A two-row cache against five unique rows forces the overflow path.
	cache: PLE_Cold_Cache
	if init_err := ple_cold_cache_init(&cache, table, 2 * QWEN4_PLE_ROW_BYTES); !testing.expectf(t, init_err == .None, "cache init: %s", qwen4_error_string(init_err)) {
		return
	}
	defer ple_cold_cache_destroy(&cache)
	testing.expect_value(t, ple_cold_cache_rows(&cache), 2)

	scratch: Qwen4_Ple_Batch_Scratch
	if init_err := qwen4_ple_batch_init(&scratch, 16); !testing.expectf(t, init_err == .None, "scratch init: %s", qwen4_error_string(init_err)) {
		return
	}
	defer qwen4_ple_batch_destroy(&scratch)

	got := make([]f32, len(tokens) * table.cols)
	defer delete(got)
	for &value in got {
		value = -999
	}
	unique, hits, reads, fetch_ok := qwen4_ple_batch_fetch(&cache, &scratch, tokens, got)
	testing.expect(t, fetch_ok, "batch fetch must succeed")
	testing.expect_value(t, unique, 5)
	testing.expect_value(t, hits, 0)
	testing.expect_value(t, reads, 5)
	testing.expect(t, reads < len(tokens), "deduplication must read fewer rows than tokens")
	testing.expect_value(t, cache.misses, u64(5))
	testing.expect_value(t, cache.disk_bytes_read, u64(5 * QWEN4_PLE_ROW_BYTES))
	// Misses were loaded once each in strictly ascending row order.
	want_reads := []i32{2, 7, 13, 40, 55}
	for index in 0 ..< reads {
		testing.expect_value(t, scratch.miss_rows[index], want_reads[index])
	}
	for index in 1 ..< reads {
		testing.expect(t, scratch.miss_rows[index - 1] < scratch.miss_rows[index], "disk reads must ascend")
	}
	// The sorted unique workspace is exactly the deduplicated batch.
	for index in 0 ..< unique {
		testing.expect_value(t, scratch.unique_rows[index], want_reads[index])
	}
	testing.expect(t, ple_batch_expect_bits(t, got, want), "batch embeddings must match the per-token reference bit for bit")

	// Warm re-fetch: the two-row cache still holds the last two loaded rows
	// (40 and 55), so only the other three unique rows go to disk, and the
	// output is still exact despite the evictions that causes.
	for &value in got {
		value = -999
	}
	unique, hits, reads, fetch_ok = qwen4_ple_batch_fetch(&cache, &scratch, tokens, got)
	testing.expect(t, fetch_ok, "warm batch fetch must succeed")
	testing.expect_value(t, unique, 5)
	testing.expect_value(t, hits, 2)
	testing.expect_value(t, reads, 3)
	testing.expect_value(t, cache.hits, u64(2))
	testing.expect_value(t, cache.misses, u64(8))
	want_warm := []i32{2, 7, 13}
	for index in 0 ..< reads {
		testing.expect_value(t, scratch.miss_rows[index], want_warm[index])
	}
	testing.expect(t, ple_batch_expect_bits(t, got, want), "warm batch embeddings must stay bit-exact")

	duplicates := []i32{55, 55, 55, 55, 55, 55, 55, 55, 55, 55}
	unique, hits, reads, fetch_ok = qwen4_ple_batch_fetch(&cache, &scratch, duplicates, got)
	testing.expect(t, fetch_ok)
	testing.expect_value(t, unique, 1)
	testing.expect_value(t, hits, 0)
	testing.expect_value(t, reads, 1)
	if ple_batch_reference(t, table, duplicates, want) {
		testing.expect(t, ple_batch_expect_bits(t, got, want))
	}
}

@(test)
test_qwen4_ple_batch_zero_alloc_and_bounds :: proc(t: ^testing.T) {
	file, table, path, setup_ok := ple_batch_setup(t, "ternshift_ple_batch_zero_alloc.gguf")
	if !setup_ok {
		defer delete(path, context.allocator)
		return
	}
	defer ple_batch_teardown(file, path)

	cache: PLE_Cold_Cache
	if init_err := ple_cold_cache_init(&cache, table, 8 * QWEN4_PLE_ROW_BYTES); !testing.expectf(t, init_err == .None, "cache init: %s", qwen4_error_string(init_err)) {
		return
	}
	defer ple_cold_cache_destroy(&cache)

	scratch: Qwen4_Ple_Batch_Scratch
	if init_err := qwen4_ple_batch_init(&scratch, 16); !testing.expectf(t, init_err == .None, "scratch init: %s", qwen4_error_string(init_err)) {
		return
	}
	defer qwen4_ple_batch_destroy(&scratch)

	tokens := []i32{9, 3, 9, 41, 3, 9}
	got := make([]f32, len(tokens) * table.cols)
	defer delete(got)

	// A whole fetch, cold misses included, must not allocate once the scratch
	// and the cache exist.
	tracker: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracker, context.allocator)
	previous := context.allocator
	context.allocator = mem.tracking_allocator(&tracker)
	unique, hits, reads, fetch_ok := qwen4_ple_batch_fetch(&cache, &scratch, tokens, got)
	allocations := tracker.total_allocation_count
	tracked := len(tracker.allocation_map)
	context.allocator = previous
	mem.tracking_allocator_destroy(&tracker)
	testing.expect(t, fetch_ok, "tracked batch fetch must succeed")
	testing.expect_value(t, unique, 3)
	testing.expect_value(t, hits, 0)
	testing.expect_value(t, reads, 3)
	testing.expect_value(t, allocations, 0)
	testing.expect_value(t, tracked, 0)

	// Bounds and misuse fail before any disk read is issued.
	misses_before := cache.misses
	_, _, _, ok_negative := qwen4_ple_batch_fetch(&cache, &scratch, []i32{3, -1}, got)
	testing.expect(t, !ok_negative, "a negative row must fail")
	_, _, _, ok_past_end := qwen4_ple_batch_fetch(&cache, &scratch, []i32{PLE_BATCH_TEST_ROWS}, got)
	testing.expect(t, !ok_past_end, "a row past the table must fail")
	_, _, _, ok_short_out := qwen4_ple_batch_fetch(&cache, &scratch, tokens, got[:10])
	testing.expect(t, !ok_short_out, "a short output buffer must fail")
	big_tokens := make([]i32, 17)
	defer delete(big_tokens)
	big_out := make([]f32, 17 * table.cols)
	defer delete(big_out)
	_, _, _, ok_too_big := qwen4_ple_batch_fetch(&cache, &scratch, big_tokens, big_out)
	testing.expect(t, !ok_too_big, "a batch over the scratch bound must fail")
	testing.expect_value(t, cache.misses, misses_before)

	// An empty batch is a successful no-op, and an unusable scratch refuses.
	empty_unique, empty_hits, empty_reads, empty_ok := qwen4_ple_batch_fetch(&cache, &scratch, nil, nil)
	testing.expect(t, empty_ok, "an empty batch must succeed")
	testing.expect_value(t, empty_unique, 0)
	testing.expect_value(t, empty_hits, 0)
	testing.expect_value(t, empty_reads, 0)

	bad_scratch: Qwen4_Ple_Batch_Scratch
	testing.expect_value(t, qwen4_ple_batch_init(&bad_scratch, 0), Qwen4_Error.Invalid_Argument)
	qwen4_ple_batch_destroy(&bad_scratch)
	qwen4_ple_batch_destroy(&bad_scratch)
}

@(test)
test_qwen4_ple_batch_matrix_tables :: proc(t: ^testing.T) {
	for kind in gguf.GGML_Type {
		dtype, supported := dtype_from_ggml(kind)
		if supported && dtype != .I32 && dtype != .U32 {
			ple_batch_check_matrix_table(t, kind, dtype)
		}
	}
}

@(private)
ple_batch_check_matrix_table :: proc(t: ^testing.T, kind: gguf.GGML_Type, dtype: tensor.DType) {
	dir, dir_err := os.temp_directory(context.allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return
	}
	defer delete(dir, context.allocator)
	path, join_err := filepath.join([]string{dir, "ternshift_ple_batch_matrix.gguf"}, context.allocator)
	if !testing.expectf(t, join_err == nil, "join temp path: %v", join_err) {
		return
	}
	defer delete(path, context.allocator)

	rows :: 32
	cols :: 256
	row_bytes := tensor.dtype_byte_size(dtype, cols)
	image: [dynamic]u8
	defer delete(image)
	for symbol in gguf.GGUF_MAGIC {
		append(&image, u8(symbol))
	}
	ple_batch_put_u32(&image, 3)
	ple_batch_put_u64(&image, 1)
	ple_batch_put_u64(&image, 0)
	ple_batch_put_text(&image, QWEN4_PLE_TABLE_NAME)
	ple_batch_put_u32(&image, 2)
	ple_batch_put_u64(&image, cols)
	ple_batch_put_u64(&image, rows)
	ple_batch_put_u32(&image, u32(kind))
	ple_batch_put_u64(&image, 0)
	for len(image) % int(gguf.DEFAULT_ALIGNMENT) != 0 {
		append(&image, 0)
	}
	for row in 0 ..< rows {
		for idx in 0 ..< row_bytes {
			append(&image, u8((row * 11 + idx * 5) % 64))
		}
	}
	if !testing.expectf(t, os.write_entire_file(path, image[:]) == nil, "write synthetic %v PLE gguf", kind) {
		return
	}
	defer os.remove(path)

	opened, open_err := gguf.open(path, .Cold_Fd)
	if !testing.expectf(t, open_err == .None, "open synthetic %v PLE gguf: %v", kind, open_err) {
		return
	}
	defer gguf.close(opened)

	loaded := 0
	table, ref_err := qwen4_cold_ref(opened, QWEN4_PLE_TABLE_NAME, cols, 0, &loaded)
	if !testing.expectf(t, ref_err == .None, "qwen4_cold_ref %v: %s", kind, qwen4_error_string(ref_err)) {
		return
	}
	testing.expect_value(t, table.dtype, dtype)
	testing.expect_value(t, table.row_bytes, row_bytes)
	testing.expect_value(t, loaded, 1)

	cache: PLE_Cold_Cache
	if init_err := ple_cold_cache_init(&cache, table, 4 * row_bytes); !testing.expectf(t, init_err == .None, "cache init: %s", qwen4_error_string(init_err)) {
		return
	}
	defer ple_cold_cache_destroy(&cache)

	scratch: Qwen4_Ple_Batch_Scratch
	if init_err := qwen4_ple_batch_init(&scratch, 8); !testing.expectf(t, init_err == .None, "scratch init: %s", qwen4_error_string(init_err)) {
		return
	}
	defer qwen4_ple_batch_destroy(&scratch)

	tokens := []i32{19, 2, 19, 31, 0, 2}
	got := make([]f32, len(tokens) * cols)
	defer delete(got)
	unique, hits, reads, fetch_ok := qwen4_ple_batch_fetch(&cache, &scratch, tokens, got)
	testing.expectf(t, fetch_ok, "%v batch fetch must succeed", kind)
	testing.expect_value(t, unique, 4)
	testing.expect_value(t, hits, 0)
	testing.expect_value(t, reads, 4)
	testing.expect_value(t, cache.disk_bytes_read, u64(4 * row_bytes))

	want := make([]f32, cols)
	defer delete(want)
	raw_row := make([]u8, row_bytes)
	defer delete(raw_row)
	for tok, idx in tokens {
		n, rerr := gguf.read_tensor_range(opened, table.info, u64(tok) * u64(row_bytes), raw_row)
		testing.expectf(t, rerr == .None && n == row_bytes, "direct read row %d", tok)
		cpu.embed_row(raw_row, dtype, 0, cols, want)
		testing.expectf(t, ple_batch_expect_bits(t, got[idx*cols:(idx+1)*cols], want), "%v PLE row must match embed_row", kind)
	}
	if tensor.dtype_block_elements(dtype) > 1 {
		table.info.dims[0] = cols - 1
		_, shape_err := qwen4_cold_ref(opened, QWEN4_PLE_TABLE_NAME, cols - 1, 0, &loaded)
		testing.expect_value(t, shape_err, Qwen4_Error.Invalid_Tensor_Shape)
		testing.expect_value(t, loaded, 1)
	}
}

@(test)
test_qwen4_ple_batch_bf16_table :: proc(t: ^testing.T) {
	dir, dir_err := os.temp_directory(context.allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return
	}
	defer delete(dir, context.allocator)
	path, join_err := filepath.join([]string{dir, "ternshift_ple_batch_bf16.gguf"}, context.allocator)
	if !testing.expectf(t, join_err == nil, "join temp path: %v", join_err) {
		return
	}
	defer delete(path, context.allocator)

	rows :: 32
	// Intentionally not a multiple of 32 to verify BF16 needs no quantized block alignment.
	cols :: 48
	row_bytes :: cols * 2
	image: [dynamic]u8
	defer delete(image)
	for symbol in gguf.GGUF_MAGIC {
		append(&image, u8(symbol))
	}
	ple_batch_put_u32(&image, 3)
	ple_batch_put_u64(&image, 1)
	ple_batch_put_u64(&image, 0)
	ple_batch_put_text(&image, QWEN4_PLE_TABLE_NAME)
	ple_batch_put_u32(&image, 2)
	ple_batch_put_u64(&image, cols)
	ple_batch_put_u64(&image, rows)
	ple_batch_put_u32(&image, u32(gguf.GGML_Type.BF16))
	ple_batch_put_u64(&image, 0)
	for len(image) % int(gguf.DEFAULT_ALIGNMENT) != 0 {
		append(&image, 0)
	}

	f32_ref := make([]f32, rows * cols)
	defer delete(f32_ref)
	for row in 0 ..< rows {
		for col in 0 ..< cols {
			val := f32((row * 13 + col * 7) % 97 - 48) * 0.25
			bits := transmute(u32)val & 0xFFFF0000
			f32_ref[row*cols + col] = transmute(f32)bits
			bf16 := u16(bits >> 16)
			append(&image, u8(bf16 & 0xFF), u8(bf16 >> 8))
		}
	}
	if !testing.expectf(t, os.write_entire_file(path, image[:]) == nil, "write synthetic BF16 PLE gguf") {
		return
	}
	defer os.remove(path)

	opened, open_err := gguf.open(path, .Cold_Fd)
	if !testing.expectf(t, open_err == .None, "open synthetic BF16 PLE gguf: %v", open_err) {
		return
	}
	defer gguf.close(opened)

	loaded := 0
	table, ref_err := qwen4_cold_ref(opened, QWEN4_PLE_TABLE_NAME, cols, 0, &loaded)
	if !testing.expectf(t, ref_err == .None, "qwen4_cold_ref BF16: %s", qwen4_error_string(ref_err)) {
		return
	}
	testing.expect_value(t, table.dtype, tensor.DType.BF16)
	testing.expect_value(t, table.row_bytes, row_bytes)
	testing.expect_value(t, loaded, 1)

	cache: PLE_Cold_Cache
	if init_err := ple_cold_cache_init(&cache, table, 4 * row_bytes); !testing.expectf(t, init_err == .None, "cache init: %s", qwen4_error_string(init_err)) {
		return
	}
	defer ple_cold_cache_destroy(&cache)

	scratch: Qwen4_Ple_Batch_Scratch
	if init_err := qwen4_ple_batch_init(&scratch, 8); !testing.expectf(t, init_err == .None, "scratch init: %s", qwen4_error_string(init_err)) {
		return
	}
	defer qwen4_ple_batch_destroy(&scratch)

	tokens := []i32{19, 2, 19, 31, 0, 2}
	got := make([]f32, len(tokens) * cols)
	defer delete(got)
	unique, hits, reads, fetch_ok := qwen4_ple_batch_fetch(&cache, &scratch, tokens, got)
	testing.expect(t, fetch_ok, "BF16 batch fetch must succeed")
	testing.expect_value(t, unique, 4)
	testing.expect_value(t, hits, 0)
	testing.expect_value(t, reads, 4)
	testing.expect_value(t, cache.disk_bytes_read, u64(4 * row_bytes))

	for tok, idx in tokens {
		row := int(tok)
		testing.expect(
			t,
			ple_batch_expect_bits(t, got[idx*cols:(idx+1)*cols], f32_ref[row*cols:(row+1)*cols]),
			"BF16 PLE batch row must match F32 reference",
		)
	}

	// Second fetch on warm rows hits cache and matches direct cold-cache embed lookup.
	hit_tokens := []i32{2, 31}
	hit_got := make([]f32, len(hit_tokens) * cols)
	defer delete(hit_got)
	u2, h2, r2, ok2 := qwen4_ple_batch_fetch(&cache, &scratch, hit_tokens, hit_got)
	testing.expect(t, ok2, "BF16 warm batch fetch must succeed")
	testing.expect_value(t, u2, 2)
	testing.expect_value(t, h2, 2)
	testing.expect_value(t, r2, 0)

	single := make([]f32, cols)
	defer delete(single)
	dummy := [1]u32{0}
	for tok, idx in hit_tokens {
		row := int(tok)
		row_data, row_ok := ple_cold_cache_row(&cache, row)
		testing.expect(t, row_ok, "BF16 cold cache row must succeed")
		cpu.qwen4_ple_embed_rows(single, row_data, .BF16, dummy[:], 1, cols)
		testing.expect(t, ple_batch_expect_bits(t, single, f32_ref[row*cols:(row+1)*cols]), "BF16 single row must match F32 reference")
		testing.expect(t, ple_batch_expect_bits(t, hit_got[idx*cols:(idx+1)*cols], f32_ref[row*cols:(row+1)*cols]), "BF16 warm row must match F32 reference")
	}
}
