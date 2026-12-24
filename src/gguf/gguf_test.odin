package gguf

import "core:bytes"
import "core:fmt"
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

@(test)
test_synthetic_single_file :: proc(t: ^testing.T) {
	path, path_ok := new_temp_path(t, "ternshift_gguf_single.gguf")
	if !path_ok {
		return
	}
	defer delete(path, context.allocator)
	defer os.remove(path)

	w, header_end, expected_offset := build_synthetic_single(3, 64)
	defer delete(w.data)
	if !testing.expectf(t, os.write_entire_file(path, w.data[:]) == nil, "write synthetic gguf") {
		return
	}
	if !testing.expectf(t, expected_offset % 64 == 0, "builder alignment") {
		return
	}

	file, err := open(path, .Cold_Fd)
	if !testing.expectf(t, err == .None, "open synthetic gguf: %v", err) {
		return
	}
	defer close(file)

	testing.expect_value(t, file.version, u32(3))
	testing.expect_value(t, file.alignment, u64(64))
	testing.expect_value(t, shard_count(file), 1)
	testing.expect_value(t, tensor_count(file), 3)
	testing.expect_value(t, file.shards[0].data_offset, expected_offset)
	testing.expect(t, expected_offset >= header_end)
	testing.expect(t, !is_mapped(file, 0), "cold shard must not be mapped")

	architecture, arch_ok := get_string(file, "general.architecture")
	testing.expect(t, arch_ok)
	testing.expect_value(t, architecture, "synthetic")

	u8_value, u8_ok := get_u8(file, "test.u8")
	testing.expect(t, u8_ok)
	testing.expect_value(t, u8_value, u8(200))

	i32_value, i32_ok := get_i32(file, "test.i32")
	testing.expect(t, i32_ok)
	testing.expect_value(t, i32_value, i32(-5))

	u32_value, u32_ok := get_u32(file, "test.u32")
	testing.expect(t, u32_ok)
	testing.expect_value(t, u32_value, u32(7))

	u64_value, u64_ok := get_u64(file, "test.u64")
	testing.expect(t, u64_ok)
	testing.expect_value(t, u64_value, u64(1) << 40)

	i64_value, i64_ok := get_i64(file, "test.i64")
	testing.expect(t, i64_ok)
	testing.expect_value(t, i64_value, i64(-1_000_000_000_000))

	f32_value, f32_ok := get_f32(file, "test.f32")
	testing.expect(t, f32_ok)
	testing.expect_value(t, f32_value, f32(1.5))

	f64_value, f64_ok := get_f64(file, "test.f64")
	testing.expect(t, f64_ok)
	testing.expect_value(t, f64_value, f64(2.25))

	bool_value, bool_ok := get_bool(file, "test.bool")
	testing.expect(t, bool_ok)
	testing.expect(t, bool_value)

	flags, flags_ok := get_bool_array(file, "test.flags")
	testing.expect(t, flags_ok)
	testing.expect_value(t, len(flags), 3)
	testing.expect_value(t, flags[0], true)
	testing.expect_value(t, flags[1], false)
	testing.expect_value(t, flags[2], true)

	counts, counts_ok := get_i32_array(file, "test.counts")
	testing.expect(t, counts_ok)
	testing.expect_value(t, len(counts), 5)
	testing.expect_value(t, counts[2], i32(4))

	ids, ids_ok := get_u64_array(file, "test.ids")
	testing.expect(t, ids_ok)
	testing.expect_value(t, len(ids), 3)
	testing.expect_value(t, ids[2], u64(3))

	weights, weights_ok := get_f32_array(file, "test.weights")
	testing.expect(t, weights_ok)
	testing.expect_value(t, len(weights), 2)
	testing.expect_value(t, weights[0], f32(0.5))

	tokens, tokens_ok := get_string_array(file, "test.tokens")
	testing.expect(t, tokens_ok)
	testing.expect_value(t, len(tokens), 3)
	testing.expect_value(t, tokens[0], "alpha")
	testing.expect_value(t, tokens[2], "gamma")

	nested, nested_ok := get_array(file, "test.nested")
	testing.expect(t, nested_ok)
	testing.expect_value(t, nested.elem, Value_Type.Array)
	testing.expect_value(t, nested.count, u64(2))
	if outer, is_arrays := nested.data.([]Array); testing.expect(t, is_arrays) {
		testing.expect_value(t, len(outer), 2)
		testing.expect_value(t, outer[0].count, u64(2))
		if inner, is_ints := outer[0].data.([]i32); testing.expect(t, is_ints) {
			testing.expect_value(t, len(inner), 2)
			testing.expect_value(t, inner[1], i32(2))
		}
	}

	_, missing_ok := get_u32(file, "test.absent")
	testing.expect(t, !missing_ok, "absent key must not resolve")

	f32_tensor, f32_found := find_tensor(file, "w.f32")
	testing.expect(t, f32_found)
	testing.expect_value(t, f32_tensor.type, GGML_Type.F32)
	testing.expect_value(t, f32_tensor.nbytes, u64(16))
	testing.expect_value(t, f32_tensor.shard, u32(0))
	testing.expect_value(t, len(tensor_dims(f32_tensor)), 1)

	f16_tensor, f16_found := find_tensor(file, "w.f16")
	testing.expect(t, f16_found)
	testing.expect_value(t, f16_tensor.nbytes, u64(12))
	testing.expect_value(t, len(tensor_dims(f16_tensor)), 2)

	q4k_tensor, q4k_found := find_tensor(file, "w.q4k")
	testing.expect(t, q4k_found)
	testing.expect_value(t, q4k_tensor.type, GGML_Type.Q4_K)
	testing.expect_value(t, q4k_tensor.nbytes, u64(144))

	expected_floats: [16]u8
	for &value, index in expected_floats {
		bits := transmute(u32)f32_payload_value(u8(index / 4))
		value = u8(bits >> (8 * u32(index % 4)))
	}
	read: [16]u8
	copied, read_err := read_tensor_range(file, f32_tensor, 0, read[:])
	testing.expect_value(t, read_err, Error.None)
	testing.expect_value(t, copied, 16)
	testing.expect(t, bytes.equal(read[:], expected_floats[:]))

	_, view_ok := tensor_bytes(file, f32_tensor)
	testing.expect(t, !view_ok, "cold shard has no tensor view")

	_, beyond_err := read_tensor_range(file, f32_tensor, 8, read[:])
	testing.expect_value(t, beyond_err, Error.Tensor_Out_Of_Bounds)

	mapped, mapped_err := open(path, .Mmap)
	if !testing.expectf(t, mapped_err == .None, "open mapped: %v", mapped_err) {
		return
	}
	defer close(mapped)
	testing.expect(t, is_mapped(mapped, 0))
	mapped_tensor, mapped_found := find_tensor(mapped, "w.f32")
	testing.expect(t, mapped_found)
	view, view_found := tensor_bytes(mapped, mapped_tensor)
	if testing.expect(t, view_found) {
		testing.expect(t, bytes.equal(view, expected_floats[:]))
	}
}

@(test)
test_alignment_default :: proc(t: ^testing.T) {
	path, path_ok := new_temp_path(t, "ternshift_gguf_default_alignment.gguf")
	if !path_ok {
		return
	}
	defer delete(path, context.allocator)
	defer os.remove(path)

	w, header_end, expected_offset := build_synthetic_single(3, 0)
	defer delete(w.data)
	if !testing.expectf(t, os.write_entire_file(path, w.data[:]) == nil, "write default alignment gguf") {
		return
	}

	file, err := open(path, .Cold_Fd)
	if !testing.expectf(t, err == .None, "open default alignment gguf: %v", err) {
		return
	}
	defer close(file)

	testing.expect_value(t, file.alignment, DEFAULT_ALIGNMENT)
	testing.expect_value(t, file.shards[0].data_offset, expected_offset)
	testing.expect_value(t, expected_offset % DEFAULT_ALIGNMENT, u64(0))
	testing.expect(t, expected_offset >= header_end)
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
test_v2_file :: proc(t: ^testing.T) {
	path, path_ok := new_temp_path(t, "ternshift_gguf_v2.gguf")
	if !path_ok {
		return
	}
	defer delete(path, context.allocator)
	defer os.remove(path)

	w, _, expected_offset := build_synthetic_single(2, 0)
	defer delete(w.data)
	if !testing.expectf(t, os.write_entire_file(path, w.data[:]) == nil, "write v2 gguf") {
		return
	}

	file, err := open(path, .Cold_Fd)
	if !testing.expectf(t, err == .None, "open v2 gguf: %v", err) {
		return
	}
	defer close(file)

	testing.expect_value(t, file.version, u32(2))
	testing.expect_value(t, file.alignment, DEFAULT_ALIGNMENT)
	testing.expect_value(t, file.shards[0].data_offset, expected_offset)
	testing.expect_value(t, tensor_count(file), 3)
	tokens, tokens_ok := get_string_array(file, "test.tokens")
	testing.expect(t, tokens_ok)
	testing.expect_value(t, len(tokens), 3)

	unsupported: Writer
	defer delete(unsupported.data)
	w_magic(&unsupported, GGUF_MAGIC)
	w_u32(&unsupported, 4)
	w_u64(&unsupported, 0)
	w_u64(&unsupported, 0)
	testing.expectf(t, os.write_entire_file(path, unsupported.data[:]) == nil, "write v4 gguf")
	rejected, rejected_err := open(path, .Cold_Fd)
	if rejected_err == .None {
		close(rejected)
	}
	testing.expect_value(t, rejected_err, Error.Unsupported_Version)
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
test_explicit_ngram_shard :: proc(t: ^testing.T) {
	dir, dir_err := os.make_directory_temp("", "ternshift-gguf-ngram-*", context.allocator)
	if !testing.expectf(t, dir_err == nil, "create temp directory: %v", dir_err) {
		return
	}
	defer delete(dir)
	defer os.remove_all(dir)
	table_dir := fmt.tprintf("%s/tables", dir)
	if !testing.expect(t, os.make_directory(table_dir) == nil) {
		return
	}

	trunk := fmt.tprintf("%s/trunk-00001-of-00002.gguf", dir)
	conventional := fmt.tprintf("%s/trunk-00002-of-00002.gguf", dir)
	explicit := fmt.tprintf("%s/unrelated.gguf", table_dir)
	table_name :: "per_layer_token_embd.weight"
	trunk_data, _ := build_split_shard(0, 2, "a.weight", []u64{1}, .F32, 2, []u8{0, 0, 0, 0}, "qwen4exp")
	defer delete(trunk_data.data)
	sibling, _ := build_split_shard(1, 2, "b.weight", []u64{1}, .F32, 2, []u8{0, 0, 0, 0})
	defer delete(sibling.data)
	if !testing.expect(t, os.write_entire_file(trunk, trunk_data.data[:]) == nil) ||
	   !testing.expect(t, os.write_entire_file(conventional, sibling.data[:]) == nil) {
		return
	}
	auto, auto_err := open(trunk, .Cold_Fd)
	if !testing.expect_value(t, auto_err, Error.None) {
		return
	}
	defer close(auto)
	_, auto_found := find_tensor(auto, "b.weight")
	testing.expect(t, auto_found)

	_, missing_err := open_split_with_companion(trunk, explicit, table_name, .Cold_Fd)
	testing.expect_value(t, missing_err, Error.Open_Failed)
	cases := [?]struct {
		index, count: u32,
		name:         string,
		dims:         []u64,
		total:        u64,
		architecture: string,
		err:          Error,
	}{
		{1, 2, table_name, {1, 2}, 2, "", .None},
		{1, 2, table_name, {1, 2}, 0, "qwen4exp", .None},
		{0, 2, table_name, {1, 2}, 2, "", .Shard_Mismatch},
		{1, 3, table_name, {1, 2}, 2, "", .Shard_Mismatch},
		{1, 2, table_name, {1, 2}, 3, "", .Shard_Mismatch},
		{1, 2, table_name, {1, 2}, 2, "other", .Shard_Mismatch},
		{1, 2, "wrong.weight", {1, 2}, 2, "", .Invalid_Companion_Tensor},
		{1, 2, table_name, {2}, 2, "", .Invalid_Companion_Tensor},
	}
	payload := []u8{1, 2, 3, 4, 5, 6, 7, 8}
	for test_case in cases {
		data, _ := build_split_shard(test_case.index, test_case.count, test_case.name, test_case.dims,
			.F32, test_case.total, payload, test_case.architecture)
		defer delete(data.data)
		if !testing.expect(t, os.write_entire_file(explicit, data.data[:]) == nil) {
			return
		}
		file, err := open_split_with_companion(trunk, explicit, table_name, .Cold_Fd)
		defer close(file)
		testing.expect_value(t, err, test_case.err)
		if err != .None {
			testing.expect(t, file == nil)
			continue
		}
		table, found := find_tensor(file, table_name)
		if !testing.expect(t, found) {
			continue
		}
		testing.expect_value(t, table.shard, u32(1))
		readback: [8]u8
		copied, read_err := read_tensor_range(file, table, 0, readback[:])
		testing.expect_value(t, read_err, Error.None)
		testing.expect_value(t, copied, len(readback))
		testing.expect(t, bytes.equal(readback[:], payload))
	}
}

@(test)
test_split_paths :: proc(t: ^testing.T) {
	pattern, found := split_pattern_from_path("models/gemma-00001-of-00003.gguf")
	if !testing.expect(t, found) {
		return
	}
	testing.expect_value(t, pattern.dir, "models")
	testing.expect_value(t, pattern.prefix, "gemma")
	testing.expect_value(t, pattern.index, u32(1))
	testing.expect_value(t, pattern.count, u32(3))
	testing.expect_value(t, pattern.index_width, 5)
	testing.expect_value(t, pattern.count_width, 5)

	path, path_err := split_path(pattern, 2, context.allocator)
	if testing.expectf(t, path_err == .None, "split path: %v", path_err) {
		testing.expect_value(t, path, "models/gemma-00003-of-00003.gguf")
		delete(path, context.allocator)
	}

	last_pattern, last_found := split_pattern_from_path("gemma-00007-of-00012.gguf")
	if testing.expect(t, last_found) {
		last_path, last_err := split_path(last_pattern, 11, context.allocator)
		if testing.expectf(t, last_err == .None, "last split path: %v", last_err) {
			testing.expect_value(t, last_path, "gemma-00012-of-00012.gguf")
			delete(last_path, context.allocator)
		}
	}

	_, plain := split_pattern_from_path("gemma.gguf")
	testing.expect(t, !plain, "a plain model file is not a split shard")
	_, nonsense := split_pattern_from_path("gemma-00001-of-00000.gguf")
	testing.expect(t, !nonsense, "a zero shard count is not a split shard")
}

@(test)
test_type_traits :: proc(t: ^testing.T) {
	Cases :: struct {
		kind:   GGML_Type,
		block:  u64,
		bytes:  u64,
	}

	cases := []Cases {
		{GGML_Type.F32, 1, 4},
		{GGML_Type.F16, 1, 2},
		{GGML_Type.Q4_0, 32, 18},
		{GGML_Type.Q8_0, 32, 34},
		{GGML_Type.Q4_K, 256, 144},
		{GGML_Type.Q6_K, 256, 210},
		{GGML_Type.IQ4_NL, 32, 18},
		{GGML_Type.IQ4_XS, 256, 136},
		{GGML_Type.BF16, 1, 2},
		{GGML_Type.TQ1_0, 256, 54},
		{GGML_Type.TQ2_0, 256, 66},
		{GGML_Type.MXFP4, 32, 17},
		{GGML_Type.NVFP4, 64, 36},
		{GGML_Type.Q1_0, 128, 18},
		{GGML_Type.Q2_0, 64, 18},
		{GGML_Type.F8_E4M3, 1, 1},
		{GGML_Type.Q8_1, 32, 36},
		{GGML_Type.Q8_K, 256, 292},
	}
	for entry in cases {
		decoded, valid := ggml_type_from_raw(u32(entry.kind))
		testing.expect(t, valid)
		testing.expect_value(t, decoded, entry.kind)
		testing.expect_value(t, type_block_size(entry.kind), entry.block)
		testing.expect_value(t, type_byte_size(entry.kind), entry.bytes)
	}

	tensor := Tensor {
		n_dims = 2,
		type   = .Q4_K,
	}
	tensor.dims[0] = 512
	tensor.dims[1] = 3
	nbytes, ok := tensor_nbytes(&tensor)
	testing.expect(t, ok)
	testing.expect_value(t, nbytes, u64(864))
	elements, elements_ok := tensor_element_count(&tensor)
	testing.expect(t, elements_ok)
	testing.expect_value(t, elements, u64(1536))

	misaligned := Tensor {
		n_dims = 1,
		type   = .Q4_K,
	}
	misaligned.dims[0] = 100
	_, misaligned_ok := tensor_nbytes(&misaligned)
	testing.expect(t, !misaligned_ok, "a partial block is not a valid tensor size")
}

@(test)
test_choose_mode :: proc(t: ^testing.T) {
	testing.expect_value(t, choose_mode(.Auto, 1 << 30, 1), Open_Mode.Mmap)
	testing.expect_value(t, choose_mode(.Auto, AUTO_MMAP_LIMIT, 1), Open_Mode.Mmap)
	testing.expect_value(t, choose_mode(.Auto, AUTO_MMAP_LIMIT + 1, 1), Open_Mode.Cold_Fd)
	testing.expect_value(t, choose_mode(.Auto, 22 << 30, 0), Open_Mode.Mmap)
	testing.expect_value(t, choose_mode(.Mmap, 30 << 30, 3), Open_Mode.Mmap)
	testing.expect_value(t, choose_mode(.Cold_Fd, 1024, 0), Open_Mode.Cold_Fd)
}

@(test)
test_advice_for :: proc(t: ^testing.T) {
	testing.expect_value(t, advice_for(.Mmap), Access_Advice.Default)
	testing.expect_value(t, advice_for(.Cold_Fd), Access_Advice.Random)
	testing.expect_value(t, advice_for(.Auto), Access_Advice.Default)

	// Auto resolves to the mapped mode for shard 0 and small shards, and to the
	// cold pread mode for the large PLE shard 2. Only that cold shard gets RANDOM.
	testing.expect_value(t, advice_for(choose_mode(.Auto, 22 << 30, 0)), Access_Advice.Default)
	testing.expect_value(t, advice_for(choose_mode(.Auto, AUTO_MMAP_LIMIT, 1)), Access_Advice.Default)
	testing.expect_value(t, advice_for(choose_mode(.Auto, 22 << 30, 2)), Access_Advice.Random)
}

@(test)
test_shard_open_access_modes :: proc(t: ^testing.T) {
	path, path_ok := new_temp_path(t, "ternshift_gguf_advise.gguf")
	if !path_ok {
		return
	}
	defer delete(path, context.allocator)
	defer os.remove(path)

	w, _, _ := build_synthetic_single(3, 64)
	defer delete(w.data)
	if !testing.expectf(t, os.write_entire_file(path, w.data[:]) == nil, "write advise gguf") {
		return
	}

	cold, cold_err := shard_open(path, .Cold_Fd, 0, context.allocator)
	if testing.expectf(t, cold_err == .None, "open cold shard: %v", cold_err) {
		testing.expect(t, len(cold.mapped) == 0, "cold shard must not be mapped")
		testing.expect_value(t, cold.size, u64(len(w.data)))
		shard_destroy(&cold, context.allocator)
	}

	mapped, mapped_err := shard_open(path, .Mmap, 0, context.allocator)
	if testing.expectf(t, mapped_err == .None, "open mapped shard: %v", mapped_err) {
		testing.expect_value(t, len(mapped.mapped), len(w.data))
		shard_destroy(&mapped, context.allocator)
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

@(test)
test_unaligned_tensor_offset :: proc(t: ^testing.T) {
	w: Writer
	defer delete(w.data)
	w_magic(&w, GGUF_MAGIC)
	w_u32(&w, 3)
	w_u64(&w, 1)
	w_u64(&w, 0)
	w_tensor_header(&w, "w", []u64{4}, .F32, 16)
	w_pad_to(&w, align_up(u64(len(w.data)), DEFAULT_ALIGNMENT) + 64)
	file, err, ok := open_bytes(t, "ternshift_gguf_bad_offset.gguf", w.data[:], context.allocator)
	if ok {
		testing.expect_value(t, err, Error.Bad_Alignment)
		testing.expect(t, file == nil)
	}
}

@(test)
test_custom_allocator_close :: proc(t: ^testing.T) {
	w, _, _ := build_synthetic_single(3, 64)
	defer delete(w.data)

	track: mem.Tracking_Allocator
	mem.tracking_allocator_init(&track, context.allocator)
	defer mem.tracking_allocator_destroy(&track)

	file, err, ok := open_bytes(t, "ternshift_gguf_alloc.gguf", w.data[:], mem.tracking_allocator(&track))
	if ok && testing.expectf(t, err == .None, "open: %v", err) {
		// Growth after open must also stay on the file's allocator.
		close(file)
	}
	testing.expect_value(t, len(track.allocation_map), 0)
	testing.expect_value(t, len(track.bad_free_array), 0)
}
