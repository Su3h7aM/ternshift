package gguf

import "base:intrinsics"
import "core:mem"
import "core:os"

// Write_KV is one metadata pair written to a GGUF file.
Write_KV :: struct {
	key:   string,
	value: Value,
}

// Write_Tensor describes one tensor entry written to a GGUF file.
// `writer_begin` fills `offset` and validates `nbytes`.
Write_Tensor :: struct {
	name:   string,
	dims:   []u64,
	type:   GGML_Type,
	nbytes: u64,
	offset: u64,
}

// Stream_Writer streams a GGUF v3 file to disk without holding tensor payloads in RAM.
Stream_Writer :: struct {
	file:        ^os.File,
	alignment:   u64,
	data_offset: u64,
	cursor:      u64,
	total_bytes: u64,
	buf:         [dynamic]u8,
	allocator:   mem.Allocator,
}

@(private)
writer_write_all :: proc(file: ^os.File, data: []u8) -> Error {
	written := 0
	for written < len(data) {
		n, err := os.write(file, data[written:])
		if err != nil || n <= 0 {
			return .Read_Failed
		}
		written += n
	}
	return .None
}

@(private)
buf_u8 :: proc(buf: ^[dynamic]u8, v: u8) {
	append(buf, v)
}

@(private)
buf_u16 :: proc(buf: ^[dynamic]u8, v: u16) {
	b: [2]u8
	b[0] = u8(v)
	b[1] = u8(v >> 8)
	append(buf, ..b[:])
}

@(private)
buf_u32 :: proc(buf: ^[dynamic]u8, v: u32) {
	b: [4]u8
	b[0] = u8(v)
	b[1] = u8(v >> 8)
	b[2] = u8(v >> 16)
	b[3] = u8(v >> 24)
	append(buf, ..b[:])
}

@(private)
buf_u64 :: proc(buf: ^[dynamic]u8, v: u64) {
	b: [8]u8
	for i in 0 ..< 8 {
		b[i] = u8(v >> uint(i * 8))
	}
	append(buf, ..b[:])
}

@(private)
buf_string :: proc(buf: ^[dynamic]u8, s: string) {
	buf_u64(buf, u64(len(s)))
	append(buf, ..transmute([]u8)s)
}

@(private)
buf_value_type :: proc(v: Value) -> Value_Type {
	switch _ in v {
	case u8:
		return .U8
	case i8:
		return .I8
	case u16:
		return .U16
	case i16:
		return .I16
	case u32:
		return .U32
	case i32:
		return .I32
	case f32:
		return .F32
	case bool:
		return .Bool
	case string:
		return .String
	case u64:
		return .U64
	case i64:
		return .I64
	case f64:
		return .F64
	case Array:
		return .Array
	}
	return .U8
}

@(private)
buf_array :: proc(buf: ^[dynamic]u8, a: Array, depth: int) -> Error {
	if depth >= MAX_NESTING_DEPTH {
		return .Too_Many_Entries
	}
	buf_u32(buf, u32(a.elem))
	switch d in a.data {
	case []u8:
		buf_u64(buf, u64(len(d)))
		append(buf, ..d)
	case []i8:
		buf_u64(buf, u64(len(d)))
		append(buf, ..mem.slice_to_bytes(d))
	case []u16:
		buf_u64(buf, u64(len(d)))
		for x in d {
			buf_u16(buf, x)
		}
	case []i16:
		buf_u64(buf, u64(len(d)))
		for x in d {
			buf_u16(buf, u16(x))
		}
	case []u32:
		buf_u64(buf, u64(len(d)))
		for x in d {
			buf_u32(buf, x)
		}
	case []i32:
		buf_u64(buf, u64(len(d)))
		for x in d {
			buf_u32(buf, u32(x))
		}
	case []f32:
		buf_u64(buf, u64(len(d)))
		for x in d {
			buf_u32(buf, transmute(u32)x)
		}
	case []bool:
		buf_u64(buf, u64(len(d)))
		for x in d {
			buf_u8(buf, 1 if x else 0)
		}
	case []string:
		buf_u64(buf, u64(len(d)))
		for x in d {
			buf_string(buf, x)
		}
	case []u64:
		buf_u64(buf, u64(len(d)))
		for x in d {
			buf_u64(buf, x)
		}
	case []i64:
		buf_u64(buf, u64(len(d)))
		for x in d {
			buf_u64(buf, u64(x))
		}
	case []f64:
		buf_u64(buf, u64(len(d)))
		for x in d {
			buf_u64(buf, transmute(u64)x)
		}
	case []Array:
		buf_u64(buf, u64(len(d)))
		for sub in d {
			if err := buf_array(buf, sub, depth + 1); err != .None {
				return err
			}
		}
	case:
		buf_u64(buf, 0)
	}
	return .None
}

@(private)
buf_value :: proc(buf: ^[dynamic]u8, v: Value) -> Error {
	switch x in v {
	case u8:
		buf_u8(buf, x)
	case i8:
		buf_u8(buf, u8(x))
	case u16:
		buf_u16(buf, x)
	case i16:
		buf_u16(buf, u16(x))
	case u32:
		buf_u32(buf, x)
	case i32:
		buf_u32(buf, u32(x))
	case f32:
		buf_u32(buf, transmute(u32)x)
	case bool:
		buf_u8(buf, 1 if x else 0)
	case string:
		buf_string(buf, x)
	case u64:
		buf_u64(buf, x)
	case i64:
		buf_u64(buf, u64(x))
	case f64:
		buf_u64(buf, transmute(u64)x)
	case Array:
		return buf_array(buf, x, 0)
	}
	return .None
}

@(private)
write_zeros :: proc(file: ^os.File, count: u64) -> Error {
	if count == 0 {
		return .None
	}
	zeros: [4096]u8
	rem := count
	for rem > 0 {
		chunk := min(rem, u64(len(zeros)))
		if err := writer_write_all(file, zeros[:chunk]); err != .None {
			return err
		}
		rem -= chunk
	}
	return .None
}

// writer_begin validates metadata and tensor descriptors, assigns aligned
// offsets in `tensors`, creates `path`, and writes the GGUF v3 header.
writer_begin :: proc(
	path: string,
	kvs: []Write_KV,
	tensors: []Write_Tensor,
	alignment: u64 = DEFAULT_ALIGNMENT,
	allocator := context.allocator,
) -> (w: Stream_Writer, err: Error) {
	if path == "" || alignment == 0 || alignment > u64(1 << 20) || (alignment & (alignment - 1)) != 0 {
		return {}, .Bad_Alignment
	}
	if u64(len(kvs)) > MAX_METADATA_ENTRIES || u64(len(tensors)) > MAX_METADATA_ENTRIES {
		return {}, .Too_Many_Entries
	}

	offset: u64
	for &t in tensors {
		if len(t.dims) == 0 || len(t.dims) > MAX_TENSOR_DIMS {
			return {}, .Too_Many_Dims
		}
		probe := Tensor{
			n_dims = u32(len(t.dims)),
			type   = t.type,
		}
		for d, i in t.dims {
			if d == 0 {
				return {}, .Bad_Tensor_Size
			}
			probe.dims[i] = d
		}
		nbytes, ok := tensor_nbytes(&probe)
		if !ok {
			return {}, .Bad_Tensor_Size
		}
		if t.nbytes != 0 && t.nbytes != nbytes {
			return {}, .Bad_Tensor_Size
		}
		aligned_off := align_up(offset, alignment)
		next, overflowed := intrinsics.overflow_add(aligned_off, nbytes)
		if overflowed {
			return {}, .Bad_Tensor_Size
		}
		t.nbytes = nbytes
		t.offset = aligned_off
		offset = next
	}

	buf := make([dynamic]u8, 0, 4096, allocator)
	defer if err != .None {
		delete(buf)
	}
	append(&buf, ..transmute([]u8)string(GGUF_MAGIC))
	buf_u32(&buf, 3)
	buf_u64(&buf, u64(len(tensors)))
	buf_u64(&buf, u64(len(kvs)))

	for kv in kvs {
		buf_string(&buf, kv.key)
		buf_u32(&buf, u32(buf_value_type(kv.value)))
		if err = buf_value(&buf, kv.value); err != .None {
			return {}, err
		}
	}

	for t in tensors {
		buf_string(&buf, t.name)
		buf_u32(&buf, u32(len(t.dims)))
		for d in t.dims {
			buf_u64(&buf, d)
		}
		buf_u32(&buf, u32(t.type))
		buf_u64(&buf, t.offset)
	}

	data_offset := align_up(u64(len(buf)), alignment)
	pad := data_offset - u64(len(buf))

	file, open_err := os.open(path, {.Write, .Create, .Trunc}, os.Permissions_Default_File)
	if open_err != nil {
		return {}, .Open_Failed
	}
	if err = writer_write_all(file, buf[:]); err != .None {
		os.close(file)
		return {}, err
	}
	if err = write_zeros(file, pad); err != .None {
		os.close(file)
		return {}, err
	}

	delete(buf)
	return Stream_Writer{
		file        = file,
		alignment   = alignment,
		data_offset = data_offset,
		cursor      = 0,
		total_bytes = offset,
		allocator   = allocator,
	}, .None
}

// writer_seek_pad writes zero bytes until `w.cursor == target_offset`.
writer_seek_pad :: proc(w: ^Stream_Writer, target_offset: u64) -> Error {
	if w == nil || w.file == nil {
		return .Invalid_Argument
	}
	if target_offset < w.cursor {
		return .Bad_Alignment
	}
	pad := target_offset - w.cursor
	if pad > 0 {
		if err := write_zeros(w.file, pad); err != .None {
			return err
		}
		w.cursor = target_offset
	}
	return .None
}

// writer_write_bytes appends raw tensor payload bytes.
writer_write_bytes :: proc(w: ^Stream_Writer, data: []u8) -> Error {
	if w == nil || w.file == nil {
		return .Invalid_Argument
	}
	if len(data) == 0 {
		return .None
	}
	if err := writer_write_all(w.file, data); err != .None {
		return err
	}
	w.cursor += u64(len(data))
	return .None
}

// writer_copy_from streams `nbytes` from `src` at `src_offset` using `scratch`.
writer_copy_from :: proc(
	w: ^Stream_Writer,
	src: ^os.File,
	src_offset: i64,
	nbytes: u64,
	scratch: []u8,
) -> Error {
	if w == nil || w.file == nil || src == nil || len(scratch) == 0 || src_offset < 0 {
		return .Invalid_Argument
	}
	rem := nbytes
	pos := src_offset
	for rem > 0 {
		want := int(min(rem, u64(len(scratch))))
		got := 0
		for got < want {
			n, read_err := os.read_at(src, scratch[got:want], pos + i64(got))
			if read_err != nil || n <= 0 {
				return .Read_Failed
			}
			got += n
		}
		if err := writer_write_all(w.file, scratch[:want]); err != .None {
			return err
		}
		rem -= u64(want)
		pos += i64(want)
		w.cursor += u64(want)
	}
	return .None
}

// writer_finish validates the final payload cursor and closes the file.
writer_finish :: proc(w: ^Stream_Writer) -> Error {
	if w == nil || w.file == nil {
		return .Invalid_Argument
	}
	defer {
		os.close(w.file)
		w.file = nil
	}
	if w.cursor != w.total_bytes {
		return .Truncated
	}
	return .None
}

// writer_abort closes the underlying file on failure.
writer_abort :: proc(w: ^Stream_Writer) {
	if w == nil || w.file == nil {
		return
	}
	os.close(w.file)
	w.file = nil
}
