package gguf

import "core:bytes"
import "core:mem"
import "core:os"
import "core:path/filepath"
import "core:testing"

@(test)
selective_cold_read :: proc(t: ^testing.T) {
	file, err := os.create_temp_file("", "ternshift-cold-*")
	if !testing.expect(t, err == nil) {
		return
	}
	defer os.close(file)
	defer os.remove(os.name(file))
	data: [65536 + 4173]u8
	for &value, index in data {
		value = u8(index * 17 + index / 251)
	}
	written, write_err := os.write(file, data[:])
	if !testing.expect(t, write_err == nil && written == len(data)) {
		return
	}
	shard, open_err := shard_open(os.name(file), .Cold_Fd, 0, context.allocator)
	if !testing.expect(t, open_err == .None) {
		return
	}
	defer shard_destroy(&shard, context.allocator)
	testing.expect(t, shard.direct_fd == nil && len(shard.mapped) == 0)
	when ODIN_OS == .Linux || ODIN_OS == .Darwin || ODIN_OS == .FreeBSD || ODIN_OS == .OpenBSD || ODIN_OS == .NetBSD {
		view, map_err := map_shard_range(&shard, 65536, 4096)
		defer unmap_read_only(view)
		testing.expect(t, map_err == .None && bytes.equal(view, data[65536:65536 + 4096]))
		_, bounds_err := map_shard_range(&shard, 65536, 8192)
		testing.expect(t, bounds_err == .Tensor_Out_Of_Bounds)
	}
	storage: [16384]u8
	bounce := (cast([^]u8)mem.align_forward(&storage[0], 4096))[:12288]
	expected: [4180]u8
	count, read_err := os.read_at(file, expected[:], 65529)
	testing.expect(t, read_err == nil && count == len(expected))
	for direct in ([]bool{false, true}) {
		if direct && enable_direct_io(&shard) {
			_, small_err := cold_read_aligned(&shard, 65529, len(expected), bounce[:8192])
			testing.expect(t, small_err == .Invalid_Argument)
		}
		actual, range_err := cold_read_aligned(&shard, 65529, len(expected), bounce)
		testing.expect(t, range_err == .None && bytes.equal(actual, expected[:]))
	}
	_, read_bounds_err := cold_read_aligned(&shard, shard.size, 1, bounce)
	testing.expect(t, read_bounds_err == .Tensor_Out_Of_Bounds)
}

// SPLIT_FIRST_NAME and SPLIT_SECOND_NAME follow the split shard convention.
@(private)
SPLIT_FIRST_NAME :: "ternshift_gguf_split-00001-of-00002.gguf"
@(private)
SPLIT_SECOND_NAME :: "ternshift_gguf_split-00002-of-00002.gguf"

// Writer builds synthetic GGUF bytes for tests.
@(private)
Writer :: struct {
	data: [dynamic]u8,
}

@(private)
w_le :: proc(w: ^Writer, value: u64, size: int) {
	for byte_index in 0 ..< size {
		append(&w.data, u8(value >> (8 * u32(byte_index))))
	}
}

@(private)
w_u8 :: proc(w: ^Writer, value: u8) {
	append(&w.data, value)
}

@(private)
w_bool :: proc(w: ^Writer, value: bool) {
	append(&w.data, value ? 1 : 0)
}

@(private)
w_u32 :: proc(w: ^Writer, value: u32) {
	w_le(w, u64(value), 4)
}

@(private)
w_i32 :: proc(w: ^Writer, value: i32) {
	w_le(w, u64(u32(value)), 4)
}

@(private)
w_u64 :: proc(w: ^Writer, value: u64) {
	w_le(w, value, 8)
}

@(private)
w_i64 :: proc(w: ^Writer, value: i64) {
	w_le(w, u64(value), 8)
}

@(private)
w_f32 :: proc(w: ^Writer, value: f32) {
	// GGUF stores IEEE-754 little-endian bits; transmute keeps the payload exact.
	w_u32(w, transmute(u32)value)
}

@(private)
w_f64 :: proc(w: ^Writer, value: f64) {
	w_u64(w, transmute(u64)value)
}

@(private)
w_text :: proc(w: ^Writer, text: string) {
	w_u64(w, u64(len(text)))
	for index in 0 ..< len(text) {
		append(&w.data, text[index])
	}
}

@(private)
w_magic :: proc(w: ^Writer, magic: string) {
	for index in 0 ..< len(magic) {
		append(&w.data, magic[index])
	}
}

@(private)
w_pad_to :: proc(w: ^Writer, offset: u64) {
	for u64(len(w.data)) < offset {
		append(&w.data, 0)
	}
}

@(private)
w_kv_u8 :: proc(w: ^Writer, key: string, value: u8) {
	w_text(w, key)
	w_u32(w, u32(Value_Type.U8))
	w_u8(w, value)
}

@(private)
w_kv_u32 :: proc(w: ^Writer, key: string, value: u32) {
	w_text(w, key)
	w_u32(w, u32(Value_Type.U32))
	w_u32(w, value)
}

@(private)
w_kv_i32 :: proc(w: ^Writer, key: string, value: i32) {
	w_text(w, key)
	w_u32(w, u32(Value_Type.I32))
	w_i32(w, value)
}

@(private)
w_kv_u64 :: proc(w: ^Writer, key: string, value: u64) {
	w_text(w, key)
	w_u32(w, u32(Value_Type.U64))
	w_u64(w, value)
}

@(private)
w_kv_i64 :: proc(w: ^Writer, key: string, value: i64) {
	w_text(w, key)
	w_u32(w, u32(Value_Type.I64))
	w_i64(w, value)
}

@(private)
w_kv_f32 :: proc(w: ^Writer, key: string, value: f32) {
	w_text(w, key)
	w_u32(w, u32(Value_Type.F32))
	w_f32(w, value)
}

@(private)
w_kv_f64 :: proc(w: ^Writer, key: string, value: f64) {
	w_text(w, key)
	w_u32(w, u32(Value_Type.F64))
	w_f64(w, value)
}

@(private)
w_kv_bool :: proc(w: ^Writer, key: string, value: bool) {
	w_text(w, key)
	w_u32(w, u32(Value_Type.Bool))
	w_bool(w, value)
}

@(private)
w_kv_string :: proc(w: ^Writer, key: string, value: string) {
	w_text(w, key)
	w_u32(w, u32(Value_Type.String))
	w_text(w, value)
}

// w_array_header writes the tag and length of one ARRAY value.
@(private)
w_array_header :: proc(w: ^Writer, element: Value_Type, count: u64) {
	w_u32(w, u32(Value_Type.Array))
	w_u32(w, u32(element))
	w_u64(w, count)
}

// w_nested_array_header writes an ARRAY element's own type and length. Nested
// arrays repeat only those two fields; the value tag belongs to the KV entry.
@(private)
w_nested_array_header :: proc(w: ^Writer, element: Value_Type, count: u64) {
	w_u32(w, u32(element))
	w_u64(w, count)
}

@(private)
w_tensor_header :: proc(w: ^Writer, name: string, dims: []u64, kind: GGML_Type, offset: u64) {
	w_text(w, name)
	w_u32(w, u32(len(dims)))
	for dim in dims {
		w_u64(w, dim)
	}
	w_u32(w, u32(kind))
	w_u64(w, offset)
}

// fill_payload writes a deterministic byte pattern so tests can recompute it.
@(private)
fill_payload :: proc(dst: []u8, seed: u8) {
	for value, index in dst {
		dst[index] = u8((int(value) * 37 + int(seed)) % 251)
	}
}

@(private)
f32_payload_value :: proc(index: u8) -> f32 {
	return f32(index) + 0.5
}

// build_synthetic_single builds a complete single-file GGUF model.
// `alignment` of 0 omits `general.alignment` to exercise the spec default.
@(private)
build_synthetic_single :: proc(
	version: u32,
	alignment: u32,
) -> (w: Writer, header_end: u64, data_offset: u64) {
	// Three tensors: one plain float block, one half block and one Q4_K block.
	kv_count := u32(15)
	if alignment != 0 {
		kv_count += 1
	}
	w_magic(&w, GGUF_MAGIC)
	w_u32(&w, version)
	w_u64(&w, 3)
	w_u64(&w, u64(kv_count))

	if alignment != 0 {
		w_kv_u32(&w, "general.alignment", alignment)
	}
	w_kv_string(&w, "general.architecture", "synthetic")
	w_kv_u8(&w, "test.u8", 200)
	w_kv_i32(&w, "test.i32", -5)
	w_kv_u32(&w, "test.u32", 7)
	w_kv_u64(&w, "test.u64", 1 << 40)
	w_kv_i64(&w, "test.i64", -1_000_000_000_000)
	w_kv_f32(&w, "test.f32", 1.5)
	w_kv_f64(&w, "test.f64", 2.25)
	w_kv_bool(&w, "test.bool", true)

	w_text(&w, "test.flags")
	w_array_header(&w, .Bool, 3)
	w_bool(&w, true)
	w_bool(&w, false)
	w_bool(&w, true)

	w_text(&w, "test.counts")
	w_array_header(&w, .I32, 5)
	for value in ([]i32{3, 1, 4, 1, 5}) {
		w_i32(&w, value)
	}

	w_text(&w, "test.ids")
	w_array_header(&w, .U64, 3)
	for value in ([]u64{1, 2, 3}) {
		w_u64(&w, value)
	}

	w_text(&w, "test.weights")
	w_array_header(&w, .F32, 2)
	w_f32(&w, 0.5)
	w_f32(&w, 0.25)

	w_text(&w, "test.tokens")
	w_array_header(&w, .String, 3)
	for token in ([]string{"alpha", "beta", "gamma"}) {
		w_text(&w, token)
	}

	w_text(&w, "test.nested")
	w_array_header(&w, .Array, 2)
	w_nested_array_header(&w, .I32, 2)
	w_i32(&w, 1)
	w_i32(&w, 2)
	w_nested_array_header(&w, .I32, 1)
	w_i32(&w, 3)

	w_tensor_header(&w, "w.f32", []u64{4}, .F32, 0)
	w_tensor_header(&w, "w.f16", []u64{2, 3}, .F16, 64)
	w_tensor_header(&w, "w.q4k", []u64{256}, .Q4_K, 128)

	header_end = u64(len(w.data))
	resolved := DEFAULT_ALIGNMENT
	if alignment != 0 {
		resolved = u64(alignment)
	}
	data_offset = align_up(header_end, resolved)
	w_pad_to(&w, data_offset)

	floats: [16]u8
	for &value, index in floats {
		bits := transmute(u32)f32_payload_value(u8(index / 4))
		value = u8(bits >> (8 * u32(index % 4)))
	}
	append(&w.data, ..floats[:])

	w_pad_to(&w, data_offset + 64)
	halfs: [12]u8
	fill_payload(halfs[:], 3)
	append(&w.data, ..halfs[:])

	w_pad_to(&w, data_offset + 128)
	blocks: [144]u8
	fill_payload(blocks[:], 9)
	append(&w.data, ..blocks[:])
	return
}

// build_split_shard builds one shard of a two-shard synthetic model.
@(private)
build_split_shard :: proc(
	index: u32,
	count: u32,
	tensor_name: string,
	dims: []u64,
	kind: GGML_Type,
	declared_tensors: u64,
	payload: []u8,
	architecture := "",
) -> (w: Writer, data_offset: u64) {
	kv_count := u32(2)
	if declared_tensors != 0 {
		kv_count += 1
	}
	if architecture != "" {
		kv_count += 1
	}
	w_magic(&w, GGUF_MAGIC)
	w_u32(&w, 3)
	w_u64(&w, 1)
	w_u64(&w, u64(kv_count))
	w_kv_u32(&w, "split.no", index)
	w_kv_u32(&w, "split.count", count)
	if declared_tensors != 0 {
		w_kv_u64(&w, "split.tensors.count", declared_tensors)
	}
	if architecture != "" {
		w_kv_string(&w, "general.architecture", architecture)
	}
	w_tensor_header(&w, tensor_name, dims, kind, 0)

	data_offset = align_up(u64(len(w.data)), DEFAULT_ALIGNMENT)
	w_pad_to(&w, data_offset)
	append(&w.data, ..payload)
	return
}

// new_temp_path returns an owned path inside the system temp directory.
@(private)
new_temp_path :: proc(t: ^testing.T, name: string) -> (path: string, ok: bool) {
	dir, dir_err := os.temp_directory(context.allocator)
	if !testing.expectf(t, dir_err == nil, "temp directory: %v", dir_err) {
		return "", false
	}
	defer delete(dir, context.allocator)
	joined, join_err := filepath.join([]string{dir, name}, context.allocator)
	if !testing.expectf(t, join_err == nil, "join temp path: %v", join_err) {
		return "", false
	}
	return joined, true
}

@(private)
Error_Case :: struct {
	name:     string,
	expected: Error,
	data:     []u8,
}

@(private)
append_case :: proc(cases: ^[dynamic]Error_Case, name: string, expected: Error, w: ^Writer) {
	data, alloc_err := make([]u8, len(w.data), context.allocator)
	if alloc_err == nil {
		copy(data, w.data[:])
		append(cases, Error_Case{name = name, expected = expected, data = data})
	}
	delete(w.data)
}

@(test)
test_parse_errors :: proc(t: ^testing.T) {
	cases: [dynamic]Error_Case
	defer {
		for &entry in cases {
			delete(entry.data, context.allocator)
		}
		delete(cases)
	}

	valid, _, _ := build_synthetic_single(3, 64)
	defer delete(valid.data)

	bad_magic: Writer
	w_magic(&bad_magic, "GGUX")
	w_u32(&bad_magic, 3)
	w_u64(&bad_magic, 0)
	w_u64(&bad_magic, 0)
	append_case(&cases, "bad_magic", .Bad_Magic, &bad_magic)

	bad_version: Writer
	w_magic(&bad_version, GGUF_MAGIC)
	w_u32(&bad_version, 1)
	w_u64(&bad_version, 0)
	w_u64(&bad_version, 0)
	append_case(&cases, "bad_version", .Unsupported_Version, &bad_version)

	for value, index in ([]u32{3, 0}) {
		name := index == 0 ? "alignment_not_power_of_two" : "alignment_zero"
		bad_alignment: Writer
		w_magic(&bad_alignment, GGUF_MAGIC)
		w_u32(&bad_alignment, 3)
		w_u64(&bad_alignment, 0)
		w_u64(&bad_alignment, 1)
		w_kv_u32(&bad_alignment, "general.alignment", value)
		append_case(&cases, name, .Bad_Alignment, &bad_alignment)
	}

	bad_value_type: Writer
	w_magic(&bad_value_type, GGUF_MAGIC)
	w_u32(&bad_value_type, 3)
	w_u64(&bad_value_type, 0)
	w_u64(&bad_value_type, 1)
	w_text(&bad_value_type, "unknown")
	w_u32(&bad_value_type, 42)
	append_case(&cases, "invalid_value_type", .Invalid_Value_Type, &bad_value_type)

	bad_ggml_type: Writer
	w_magic(&bad_ggml_type, GGUF_MAGIC)
	w_u32(&bad_ggml_type, 3)
	w_u64(&bad_ggml_type, 1)
	w_u64(&bad_ggml_type, 0)
	w_tensor_header(&bad_ggml_type, "removed", []u64{256}, GGML_Type(4), 0)
	append_case(&cases, "invalid_ggml_type", .Invalid_GGML_Type, &bad_ggml_type)

	too_many_dims: Writer
	w_magic(&too_many_dims, GGUF_MAGIC)
	w_u32(&too_many_dims, 3)
	w_u64(&too_many_dims, 1)
	w_u64(&too_many_dims, 0)
	w_text(&too_many_dims, "deep")
	w_u32(&too_many_dims, 5)
	for _ in 0 ..< 5 {
		w_u64(&too_many_dims, 1)
	}
	w_u32(&too_many_dims, u32(GGML_Type.F32))
	w_u64(&too_many_dims, 0)
	append_case(&cases, "too_many_dims", .Too_Many_Dims, &too_many_dims)

	tensor_out_of_bounds: Writer
	w_magic(&tensor_out_of_bounds, GGUF_MAGIC)
	w_u32(&tensor_out_of_bounds, 3)
	w_u64(&tensor_out_of_bounds, 1)
	w_u64(&tensor_out_of_bounds, 0)
	w_tensor_header(&tensor_out_of_bounds, "missing_payload", []u64{4}, .F32, 0)
	w_pad_to(&tensor_out_of_bounds, align_up(u64(len(tensor_out_of_bounds.data)), DEFAULT_ALIGNMENT))
	append_case(&cases, "tensor_out_of_bounds", .Tensor_Out_Of_Bounds, &tensor_out_of_bounds)

	append_case(&cases, "truncated_header", .Truncated, &Writer{data = clone_slice(valid.data[:10])})
	append_case(&cases, "truncated_payload", .Tensor_Out_Of_Bounds, &Writer{data = clone_slice(valid.data[:len(valid.data) - 1])})

	for entry in cases {
		path, path_ok := new_temp_path(t, "ternshift_gguf_error.gguf")
		if !path_ok {
			return
		}
		wrote := os.write_entire_file(path, entry.data)
		if !testing.expectf(t, wrote == nil, "%s: write temp file", entry.name) {
			delete(path, context.allocator)
			continue
		}

		file, err := open(path, .Cold_Fd)
		if err == .None {
			close(file)
		}
		testing.expectf(t, err == entry.expected, "%s: expected %v, got %v", entry.name, entry.expected, err)
		os.remove(path)
		delete(path, context.allocator)
	}
}

// clone_slice copies bytes so an Error_Case can own a truncated prefix.
@(private)
clone_slice :: proc(data: []u8) -> [dynamic]u8 {
	cloned: [dynamic]u8
	append(&cloned, ..data)
	return cloned
}

@(test)
test_split_file :: proc(t: ^testing.T) {
	first_path, first_ok := new_temp_path(t, SPLIT_FIRST_NAME)
	second_path, second_ok := new_temp_path(t, SPLIT_SECOND_NAME)
	if !first_ok || !second_ok {
		if first_ok {
			delete(first_path, context.allocator)
		}
		if second_ok {
			delete(second_path, context.allocator)
		}
		return
	}
	defer delete(first_path, context.allocator)
	defer delete(second_path, context.allocator)
	defer os.remove(first_path)
	defer os.remove(second_path)

	first_payload: [16]u8
	fill_payload(first_payload[:], 1)
	second_payload: [4]u8
	fill_payload(second_payload[:], 2)

	first, first_offset := build_split_shard(0, 2, "a.weight", []u64{4}, .F32, 0, first_payload[:])
	defer delete(first.data)
	second, second_offset := build_split_shard(1, 2, "b.weight", []u64{2}, .F16, 2, second_payload[:])
	defer delete(second.data)

	if !testing.expect(t, first_offset != second_offset) {
		return
	}
	testing.expectf(t, os.write_entire_file(first_path, first.data[:]) == nil, "write first shard")
	testing.expectf(t, os.write_entire_file(second_path, second.data[:]) == nil, "write second shard")

	file, err := open(first_path, .Cold_Fd)
	if !testing.expectf(t, err == .None, "open split model: %v", err) {
		return
	}
	defer close(file)

	testing.expect_value(t, shard_count(file), 2)
	testing.expect_value(t, tensor_count(file), 2)
	testing.expect_value(t, file.split_count, u32(2))
	testing.expect_value(t, file.shards[0].data_offset, first_offset)
	testing.expect_value(t, file.shards[1].data_offset, second_offset)

	first_tensor, first_found := find_tensor(file, "a.weight")
	testing.expect(t, first_found)
	testing.expect_value(t, first_tensor.shard, u32(0))

	second_tensor, second_found := find_tensor(file, "b.weight")
	testing.expect(t, second_found)
	testing.expect_value(t, second_tensor.shard, u32(1))
	testing.expect_value(t, second_tensor.offset, u64(0))

	read: [4]u8
	copied, read_err := read_tensor_range(file, second_tensor, 0, read[:])
	testing.expect_value(t, read_err, Error.None)
	testing.expect_value(t, copied, 4)
	testing.expect(t, bytes.equal(read[:], second_payload[:]), "shard 1 payload must come from its own data_offset")

	// Opening any shard of the split resolves the whole model.
	from_second, second_err := open(second_path, .Cold_Fd)
	if !testing.expectf(t, second_err == .None, "open from second shard: %v", second_err) {
		return
	}
	defer close(from_second)
	testing.expect_value(t, shard_count(from_second), 2)
	testing.expect_value(t, tensor_count(from_second), 2)
	testing.expect_value(t, from_second.shards[0].path, first_path)

	// A split shard opened alone is missing its siblings.
	single, single_err := open_split([]string{first_path}, .Cold_Fd)
	if single_err == .None {
		close(single)
	}
	testing.expect_value(t, single_err, Error.Missing_Shard)
}

@(test)
test_companion_shard_validation :: proc(t: ^testing.T) {
	trunk_path, trunk_ok := new_temp_path(t, "ternshift_gguf_trunk.gguf")
	companion_path, companion_ok := new_temp_path(t, "ternshift_gguf_ngram.gguf")
	if !trunk_ok || !companion_ok {
		if trunk_ok {
			delete(trunk_path, context.allocator)
		}
		if companion_ok {
			delete(companion_path, context.allocator)
		}
		return
	}
	defer delete(trunk_path, context.allocator)
	defer delete(companion_path, context.allocator)
	defer os.remove(trunk_path)
	defer os.remove(companion_path)

	trunk_payload: [16]u8
	fill_payload(trunk_payload[:], 1)
	companion_payload: [64]u8
	fill_payload(companion_payload[:], 2)

	{
		trunk, _ := build_split_shard(0, 2, "trunk.weight", []u64{4}, .F32, 2, trunk_payload[:])
		defer delete(trunk.data)
		companion, _ := build_split_shard(
			1,
			2,
			"per_layer_token_embd.weight",
			[]u64{2, 2},
			.F16,
			99,
			companion_payload[:],
		)
		defer delete(companion.data)
		testing.expectf(t, os.write_entire_file(trunk_path, trunk.data[:]) == nil, "write trunk")
		testing.expectf(t, os.write_entire_file(companion_path, companion.data[:]) == nil, "write companion")

		file, err := open_split_with_companion(
			trunk_path,
			companion_path,
			"per_layer_token_embd.weight",
			.Cold_Fd,
		)
		if testing.expectf(t, err == .None, "open companion with different count: %v", err) {
			testing.expect_value(t, shard_count(file), 2)
			testing.expect_value(t, tensor_count(file), 2)
			testing.expect_value(t, file.declared_tensors, u64(2))
			close(file)
		}
	}

	{
		companion, _ := build_split_shard(
			1,
			2,
			"other.weight",
			[]u64{2, 2},
			.F16,
			99,
			companion_payload[:],
		)
		defer delete(companion.data)
		testing.expectf(t, os.write_entire_file(companion_path, companion.data[:]) == nil, "write wrong name")
		file, err := open_split_with_companion(
			trunk_path,
			companion_path,
			"per_layer_token_embd.weight",
			.Cold_Fd,
		)
		if file != nil {
			close(file)
		}
		testing.expect_value(t, err, Error.Invalid_Companion_Tensor)
	}

	{
		two: Writer
		defer delete(two.data)
		w_magic(&two, GGUF_MAGIC)
		w_u32(&two, 3)
		w_u64(&two, 2)
		w_u64(&two, 3)
		w_kv_u32(&two, "split.no", 1)
		w_kv_u32(&two, "split.count", 2)
		w_kv_u64(&two, "split.tensors.count", 99)
		w_tensor_header(&two, "per_layer_token_embd.weight", []u64{2}, .F16, 0)
		w_tensor_header(&two, "extra.weight", []u64{2}, .F16, 32)
		data_offset := align_up(u64(len(two.data)), DEFAULT_ALIGNMENT)
		w_pad_to(&two, data_offset)
		append(&two.data, ..companion_payload[:])
		testing.expectf(t, os.write_entire_file(companion_path, two.data[:]) == nil, "write two tensors")
		file, err := open_split_with_companion(
			trunk_path,
			companion_path,
			"per_layer_token_embd.weight",
			.Cold_Fd,
		)
		if file != nil {
			close(file)
		}
		testing.expect_value(t, err, Error.Invalid_Companion_Tensor)
	}

	{
		trunk, _ := build_split_shard(0, 2, "trunk.weight", []u64{4}, .F32, 3, trunk_payload[:])
		defer delete(trunk.data)
		companion, _ := build_split_shard(
			1,
			2,
			"per_layer_token_embd.weight",
			[]u64{2, 2},
			.F16,
			99,
			companion_payload[:],
		)
		defer delete(companion.data)
		testing.expectf(t, os.write_entire_file(trunk_path, trunk.data[:]) == nil, "write wrong trunk count")
		testing.expectf(t, os.write_entire_file(companion_path, companion.data[:]) == nil, "write trunk count companion")
		file, err := open_split_with_companion(
			trunk_path,
			companion_path,
			"per_layer_token_embd.weight",
			.Cold_Fd,
		)
		if file != nil {
			close(file)
		}
		testing.expect_value(t, err, Error.Shard_Mismatch)
	}
}

// open_bytes writes `data` to a temp file and opens it with `allocator`.
@(private)
open_bytes :: proc(
	t: ^testing.T,
	name: string,
	data: []u8,
	allocator: mem.Allocator,
) -> (file: ^File, err: Error, ok: bool) {
	path, path_ok := new_temp_path(t, name)
	if !path_ok {
		return nil, .None, false
	}
	defer delete(path, context.allocator)
	defer os.remove(path)
	if !testing.expectf(t, os.write_entire_file(path, data) == nil, "write %s", name) {
		return nil, .None, false
	}
	file, err = open(path, .Cold_Fd, allocator)
	return file, err, true
}

@(test)
test_tensor_dim_overflow :: proc(t: ^testing.T) {
	huge := Tensor {
		n_dims = 3,
		type   = .F32,
	}
	huge.dims[0] = 1 << 40
	huge.dims[1] = 1 << 40
	huge.dims[2] = 2
	_, count_ok := tensor_element_count(&huge)
	testing.expect(t, !count_ok, "element count overflow must be reported")
	_, nbytes_ok := tensor_nbytes(&huge)
	testing.expect(t, !nbytes_ok, "overflowing tensor must not get a size")

	// Count fits but the byte size does not.
	wide := Tensor {
		n_dims = 1,
		type   = .F64,
	}
	wide.dims[0] = 1 << 62
	_, wide_ok := tensor_nbytes(&wide)
	testing.expect(t, !wide_ok, "byte size overflow must be reported")

	// Blocks are validated per row, not on the total element count.
	rows := Tensor {
		n_dims = 2,
		type   = .Q4_K,
	}
	rows.dims[0] = 128
	rows.dims[1] = 2
	_, rows_ok := tensor_nbytes(&rows)
	testing.expect(t, !rows_ok, "256 total elements still leave rows of half a block")
}

@(test)
test_truncated_metadata_is_bounded :: proc(t: ^testing.T) {
	// Declares a million kv pairs in a 24 byte file.
	w: Writer
	defer delete(w.data)
	w_magic(&w, GGUF_MAGIC)
	w_u32(&w, 3)
	w_u64(&w, 0)
	w_u64(&w, MAX_METADATA_ENTRIES)
	file, err, ok := open_bytes(t, "ternshift_gguf_trunc_kv.gguf", w.data[:], context.allocator)
	if ok {
		testing.expect_value(t, err, Error.Truncated)
		testing.expect(t, file == nil)
	}

	// Declares a 2^28 element array with no data behind it.
	a: Writer
	defer delete(a.data)
	w_magic(&a, GGUF_MAGIC)
	w_u32(&a, 3)
	w_u64(&a, 0)
	w_u64(&a, 1)
	w_text(&a, "huge")
	w_array_header(&a, .String, MAX_ARRAY_LEN)
	arr_file, arr_err, arr_ok := open_bytes(t, "ternshift_gguf_trunc_arr.gguf", a.data[:], context.allocator)
	if arr_ok {
		testing.expect_value(t, arr_err, Error.Truncated)
		testing.expect(t, arr_file == nil)
	}
}
