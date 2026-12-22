package gguf

import "base:intrinsics"
import "core:mem"

// GGUF_MAGIC is the four byte signature that starts every GGUF shard.
GGUF_MAGIC :: "GGUF"

// GGUF_SUFFIX is the extension every shard file carries.
GGUF_SUFFIX :: ".gguf"

// DEFAULT_ALIGNMENT is the alignment used when `general.alignment` is absent.
DEFAULT_ALIGNMENT :: u64(32)

// MAX_TENSOR_DIMS is ggml's GGML_MAX_DIMS. GGUF stores dims fastest varying first.
MAX_TENSOR_DIMS :: 4

// AUTO_MMAP_LIMIT is the largest shard `.Auto` maps instead of opening cold:
// 8 GiB. Shard 0 is always mapped because metadata lookups hit it constantly.
AUTO_MMAP_LIMIT :: u64(8) << 30

// MAX_METADATA_ENTRIES bounds `n_kv` and `n_tensors` so a corrupt header cannot
// request unbounded allocations before any data is validated.
MAX_METADATA_ENTRIES :: u64(1 << 20)

// MAX_ARRAY_LEN bounds one metadata array. `tokenizer.ggml.tokens` for a 248k
// vocabulary is five orders of magnitude below this.
MAX_ARRAY_LEN :: u64(1 << 28)

// MAX_NESTING_DEPTH bounds recursive ARRAY-of-ARRAY values.
MAX_NESTING_DEPTH :: 8

// Error is the closed set of failures from opening or reading a GGUF file.
// Allocation failures surface as `.Out_Of_Memory`.
Error :: enum {
	None,
	Open_Failed,
	Read_Failed,
	Truncated,
	Bad_Magic,
	Unsupported_Version,
	Bad_Alignment,
	Invalid_Value_Type,
	Invalid_GGML_Type,
	Too_Many_Dims,
	Too_Many_Entries,
	Bad_Tensor_Size,
	Tensor_Out_Of_Bounds,
	Bad_Split_Path,
	Shard_Mismatch,
	Missing_Shard,
	Invalid_Argument,
	Out_Of_Memory,
	Unsupported,
	Invalid_Companion_Tensor,
}

// Open_Mode selects how tensor payloads are reached.
//
// `.Mmap` maps the shard read-only and faults pages in on demand, keeping the
// kernel's sequential readahead; `.Cold_Fd` keeps the file descriptor only, so
// not one byte of virtual mapping is created, every read goes through `pread`,
// and readahead is disabled. `.Auto` maps shards at or below `AUTO_MMAP_LIMIT`
// and shard 0, and opens everything else cold.
Open_Mode :: enum {
	Auto,
	Mmap,
	Cold_Fd,
}

// Value_Type is the on-disk metadata value tag.
Value_Type :: enum u32 {
	U8     = 0,
	I8     = 1,
	U16    = 2,
	I16    = 3,
	U32    = 4,
	I32    = 5,
	F32    = 6,
	Bool   = 7,
	String = 8,
	Array  = 9,
	U64    = 10,
	I64    = 11,
	F64    = 12,
}

// GGML_Type is the on-disk tensor type id. The ids mirror ggml.h exactly,
// including the holes left by removed formats: 4 and 5 (Q4_2/Q4_3) and 31..38
// (the interleaved Q4_0_x_y and IQ4_NL_x_y variants) are not representable and
// are rejected while parsing.
GGML_Type :: enum u32 {
	F32     = 0,
	F16     = 1,
	Q4_0    = 2,
	Q4_1    = 3,
	Q5_0    = 6,
	Q5_1    = 7,
	Q8_0    = 8,
	Q8_1    = 9,
	Q2_K    = 10,
	Q3_K    = 11,
	Q4_K    = 12,
	Q5_K    = 13,
	Q6_K    = 14,
	Q8_K    = 15,
	IQ2_XXS = 16,
	IQ2_XS  = 17,
	IQ3_XXS = 18,
	IQ1_S   = 19,
	IQ4_NL  = 20,
	IQ3_S   = 21,
	IQ2_S   = 22,
	IQ4_XS  = 23,
	I8      = 24,
	I16     = 25,
	I32     = 26,
	I64     = 27,
	F64     = 28,
	IQ1_M   = 29,
	BF16    = 30,
	TQ1_0   = 34,
	TQ2_0   = 35,
	MXFP4   = 39,
	NVFP4   = 40,
	Q1_0    = 41,
	Q2_0    = 42,
	F8_E4M3 = 43,
	PTQ1_0  = 143,
	PTQ1_S  = 146,
}

// Type_Traits is the number of elements covered by one block and the number of
// bytes that block occupies on disk.
Type_Traits :: struct {
	block: u64,
	bytes: u64,
}

// Tensor describes one tensor as stored on disk. `offset` is relative to the
// payload start of `shard`, never to the start of the file, and `nbytes` is the
// encoded size of the whole tensor.
Tensor :: struct {
	name:   string,
	dims:   [MAX_TENSOR_DIMS]u64,
	n_dims: u32,
	type:   GGML_Type,
	offset: u64,
	nbytes: u64,
	shard:  u32,
}

// KV is one metadata pair. Both `key` and any string inside `value` are owned
// by the `File` that produced it and are released by `close`.
KV :: struct {
	key:   string,
	value: Value,
}

// Array is one GGUF ARRAY value. `count` matches the length of the populated
// `data` member, and `elem` names that member's element type.
Array :: struct {
	elem:  Value_Type,
	count: u64,
	data:  Array_Data,
}

// Array_Data holds homogeneous arrays. GGUF arrays share one element type, so a
// typed slice keeps metadata access allocation free. ARRAY-of-ARRAY recurses.
Array_Data :: union {
	[]u8,
	[]i8,
	[]u16,
	[]i16,
	[]u32,
	[]i32,
	[]f32,
	[]bool,
	[]string,
	[]u64,
	[]i64,
	[]f64,
	[]Array,
}

// Value is one metadata value. ARRAY is nested through `Array`.
Value :: union {
	u8,
	i8,
	u16,
	i16,
	u32,
	i32,
	f32,
	bool,
	string,
	u64,
	i64,
	f64,
	Array,
}

// align_up rounds `value` up to the next multiple of `alignment`.
@(private)
align_up :: proc(value, alignment: u64) -> u64 {
	ensure(alignment > 0)
	rem := value % alignment
	if rem == 0 {
		return value
	}
	return value + (alignment - rem)
}

// value_type_from_raw validates an on-disk value tag.
@(private)
value_type_from_raw :: proc(raw: u32) -> (Value_Type, bool) {
	switch raw {
	case 0..=12:
		return Value_Type(raw), true
	case:
		return .U8, false
	}
}

// ggml_type_from_raw validates an on-disk tensor type tag against the real
// ggml ids, so removed formats are rejected instead of misdecoded.
@(private)
ggml_type_from_raw :: proc(raw: u32) -> (GGML_Type, bool) {
	switch raw {
	case 0..=3, 6..=30, 34, 35, 39..=43, 143, 146:
		return GGML_Type(raw), true
	}
	return .F32, false
}

// type_traits returns the block layout of `t`. Every quantization block is a
// whole number of elements and a whole number of bytes.
@(private)
type_traits :: proc(t: GGML_Type) -> Type_Traits {
	switch t {
	case .F32:
		return {1, 4}
	case .F16, .BF16, .I16:
		return {1, 2}
	case .F64, .I64:
		return {1, 8}
	case .I8, .F8_E4M3:
		return {1, 1}
	case .I32:
		return {1, 4}
	case .Q4_0, .IQ4_NL:
		return {32, 18}
	case .Q4_1:
		return {32, 20}
	case .Q5_0:
		return {32, 22}
	case .Q5_1:
		return {32, 24}
	case .Q8_0:
		return {32, 34}
	case .Q8_1:
		return {32, 36}
	case .NVFP4:
		return {64, 36}
	case .Q1_0:
		return {128, 18}
	case .Q2_0:
		return {64, 18}
	case .MXFP4:
		return {32, 17}
	case .Q2_K:
		return {256, 84}
	case .Q3_K:
		return {256, 110}
	case .Q4_K:
		return {256, 144}
	case .Q5_K:
		return {256, 176}
	case .Q6_K:
		return {256, 210}
	case .Q8_K:
		return {256, 292}
	case .IQ2_XXS:
		return {256, 66}
	case .IQ2_XS:
		return {256, 74}
	case .IQ3_XXS:
		return {256, 98}
	case .IQ1_S:
		return {256, 50}
	case .IQ3_S:
		return {256, 110}
	case .IQ2_S:
		return {256, 82}
	case .IQ4_XS:
		return {256, 136}
	case .IQ1_M:
		return {256, 56}
	case .TQ1_0:
		return {256, 54}
	case .TQ2_0:
		return {256, 66}
	case .PTQ1_0:
		return {128, 28}
	case .PTQ1_S:
		return {128, 36}
	}
	unreachable()
}

// type_block_size is the number of elements encoded by one block of `t`.
type_block_size :: proc(t: GGML_Type) -> u64 {
	return type_traits(t).block
}

// type_byte_size is the number of bytes one block of `t` occupies on disk.
type_byte_size :: proc(t: GGML_Type) -> u64 {
	return type_traits(t).bytes
}

// tensor_dims is a view of the tensor's dimensions; it borrows `t`.
tensor_dims :: proc(t: ^Tensor) -> []u64 {
	ensure(int(t.n_dims) <= MAX_TENSOR_DIMS)
	return t.dims[:int(t.n_dims)]
}

// tensor_element_count is the product of the tensor dimensions. It reports
// false when the product overflows u64, never a wrapped or zero count.
tensor_element_count :: proc(t: ^Tensor) -> (count: u64, ok: bool) {
	count = 1
	for d in tensor_dims(t) {
		next, overflowed := intrinsics.overflow_mul(count, d)
		if overflowed {
			return 0, false
		}
		count = next
	}
	return count, true
}

// tensor_nbytes is the encoded size of the tensor in bytes. It reports false
// when the size overflows u64 or when a row (dims[0]) is not a whole number of
// quantized blocks.
tensor_nbytes :: proc(t: ^Tensor) -> (nbytes: u64, ok: bool) {
	block := type_block_size(t.type)
	if block == 0 || t.n_dims == 0 || t.dims[0] % block != 0 {
		return 0, false
	}
	count := tensor_element_count(t) or_return
	bytes, overflowed := intrinsics.overflow_mul(count / block, type_byte_size(t.type))
	if overflowed {
		return 0, false
	}
	return bytes, true
}

// value_destroy releases the memory owned by `v` through `allocator`.
@(private)
value_destroy :: proc(v: Value, allocator: mem.Allocator) {
	#partial switch x in v {
	case string:
		delete(x, allocator)
	case Array:
		array_destroy(x, allocator)
	}
}

// array_destroy releases every owned element of `a` and the element storage.
@(private)
array_destroy :: proc(a: Array, allocator: mem.Allocator) {
	#partial switch d in a.data {
	case []u8:
		delete(d, allocator)
	case []i8:
		delete(d, allocator)
	case []u16:
		delete(d, allocator)
	case []i16:
		delete(d, allocator)
	case []u32:
		delete(d, allocator)
	case []i32:
		delete(d, allocator)
	case []f32:
		delete(d, allocator)
	case []u64:
		delete(d, allocator)
	case []i64:
		delete(d, allocator)
	case []f64:
		delete(d, allocator)
	case []bool:
		delete(d, allocator)
	case []string:
		for s in d {
			delete(s, allocator)
		}
		delete(d, allocator)
	case []Array:
		for element in d {
			array_destroy(element, allocator)
		}
		delete(d, allocator)
	}
}
