package gguf

import "core:encoding/endian"
import "core:mem"
import "core:os"
import "core:strings"

// READER_WINDOW is the pread window a header parse moves through. Headers are
// read strictly sequentially, so each refill costs one `pread` and no tensor
// payload byte is ever touched: the reader stops at the payload start.
READER_WINDOW :: 1 << 20

// Reader is a buffered sequential reader over a shard. It never maps anything,
// so it works identically for `.Cold_Fd` and `.Mmap` shards.
@(private)
Reader :: struct {
	file:  ^os.File,
	alloc: mem.Allocator,
	buf:   []u8,
	start: u64, // file offset of buf[0]
	used:  int, // bytes of buf holding file data
	at:    int, // cursor inside buf
	limit: u64, // file size
}

@(private)
reader_init :: proc(r: ^Reader, file: ^os.File, limit: u64, allocator: mem.Allocator) -> Error {
	buf, err := make([]u8, READER_WINDOW, allocator)
	if err != nil {
		return .Out_Of_Memory
	}
	r^ = Reader {
		file  = file,
		alloc = allocator,
		buf   = buf,
		limit = limit,
	}
	return .None
}

@(private)
reader_destroy :: proc(r: ^Reader) {
	delete(r.buf, r.alloc)
	r^ = {}
}

// reader_tell is the absolute file offset of the read cursor.
@(private)
reader_tell :: proc(r: ^Reader) -> u64 {
	return r.start + u64(r.at)
}

// reader_fill guarantees `need` readable bytes at the cursor.
@(private)
reader_fill :: proc(r: ^Reader, need: int) -> Error {
	if need <= 0 {
		return .None
	}
	if r.used - r.at >= need {
		return .None
	}
	if need > len(r.buf) {
		size := READER_WINDOW
		for size < need {
			if size > max(int) / 2 {
				return .Out_Of_Memory
			}
			size <<= 1
		}
		buf, err := make([]u8, size, r.alloc)
		if err != nil {
			return .Out_Of_Memory
		}
		copy(buf, r.buf[:r.used])
		delete(r.buf, r.alloc)
		r.buf = buf
	}
	if r.at > 0 {
		left := r.used - r.at
		copy(r.buf[:left], r.buf[r.at:r.used])
		r.start += u64(r.at)
		r.used = left
		r.at = 0
	}
	for r.used < need {
		n, _ := os.read_at(r.file, r.buf[r.used:], i64(r.start + u64(r.used)))
		if n <= 0 {
			return .Truncated
		}
		r.used += n
	}
	return .None
}

// reader_view returns a view of the next `n` bytes and advances the cursor. The
// view borrows the reader buffer and dies at the next reader call.
@(private)
reader_view :: proc(r: ^Reader, n: int) -> ([]u8, Error) {
	if n < 0 {
		return nil, .Truncated
	}
	if n == 0 {
		return nil, .None
	}
	if err := reader_fill(r, n); err != .None {
		return nil, err
	}
	view := r.buf[r.at:r.at + n]
	r.at += n
	return view, .None
}

// reader_string reads a GGUF string (u64 length + raw bytes) and clones it.
@(private)
reader_string :: proc(r: ^Reader, allocator: mem.Allocator) -> (string, Error) {
	length, err := reader_u64(r)
	if err != .None {
		return "", err
	}
	tell := reader_tell(r)
	if tell > r.limit || length > r.limit - tell {
		return "", .Truncated
	}
	view, verr := reader_view(r, int(length))
	if verr != .None {
		return "", verr
	}
	cloned, cerr := strings.clone(string(view), allocator)
	if cerr != nil {
		return "", .Out_Of_Memory
	}
	return cloned, .None
}

@(private)
reader_u8 :: proc(r: ^Reader) -> (u8, Error) {
	view, err := reader_view(r, 1)
	if err != .None {
		return 0, err
	}
	return view[0], .None
}

@(private)
reader_i8 :: proc(r: ^Reader) -> (i8, Error) {
	v, err := reader_u8(r)
	return i8(v), err
}

@(private)
reader_bool :: proc(r: ^Reader) -> (bool, Error) {
	v, err := reader_u8(r)
	return v != 0, err
}

@(private)
reader_u16 :: proc(r: ^Reader) -> (u16, Error) {
	view, err := reader_view(r, 2)
	if err != .None {
		return 0, err
	}
	v, _ := endian.get_u16(view, .Little)
	return v, .None
}

@(private)
reader_i16 :: proc(r: ^Reader) -> (i16, Error) {
	view, err := reader_view(r, 2)
	if err != .None {
		return 0, err
	}
	v, _ := endian.get_i16(view, .Little)
	return v, .None
}

@(private)
reader_u32 :: proc(r: ^Reader) -> (u32, Error) {
	view, err := reader_view(r, 4)
	if err != .None {
		return 0, err
	}
	v, _ := endian.get_u32(view, .Little)
	return v, .None
}

@(private)
reader_i32 :: proc(r: ^Reader) -> (i32, Error) {
	view, err := reader_view(r, 4)
	if err != .None {
		return 0, err
	}
	v, _ := endian.get_i32(view, .Little)
	return v, .None
}

@(private)
reader_u64 :: proc(r: ^Reader) -> (u64, Error) {
	view, err := reader_view(r, 8)
	if err != .None {
		return 0, err
	}
	v, _ := endian.get_u64(view, .Little)
	return v, .None
}

@(private)
reader_i64 :: proc(r: ^Reader) -> (i64, Error) {
	view, err := reader_view(r, 8)
	if err != .None {
		return 0, err
	}
	v, _ := endian.get_i64(view, .Little)
	return v, .None
}

@(private)
reader_f32 :: proc(r: ^Reader) -> (f32, Error) {
	view, err := reader_view(r, 4)
	if err != .None {
		return 0, err
	}
	v, _ := endian.get_f32(view, .Little)
	return v, .None
}

@(private)
reader_f64 :: proc(r: ^Reader) -> (f64, Error) {
	view, err := reader_view(r, 8)
	if err != .None {
		return 0, err
	}
	v, _ := endian.get_f64(view, .Little)
	return v, .None
}

// read_typed_array decodes `n` values through `read` into one allocation.
@(private)
read_typed_array :: proc(
	r: ^Reader,
	n: int,
	allocator: mem.Allocator,
	read: proc(^Reader) -> ($T, Error),
) -> ([]T, Error) {
	out, err := make([]T, n, allocator)
	if err != nil {
		return nil, .Out_Of_Memory
	}
	for i in 0 ..< n {
		value, verr := read(r)
		if verr != .None {
			delete(out, allocator)
			return nil, verr
		}
		out[i] = value
	}
	return out, .None
}
