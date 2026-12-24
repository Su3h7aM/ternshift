package gguf

import "core:fmt"
import "core:mem"
import "core:os"
import "core:path/filepath"
import "core:strings"

// Shard is one GGUF file: either a whole model or one part of a split model.
// `mapped` is empty for cold shards, and `data_offset` is where that shard's tensor
// payload begins, so tensor offsets must always be added to it.
Shard :: struct {
	path:        string,
	file:        ^os.File,
	direct_fd:   ^os.File,
	direct_align: int,
	size:        u64,
	mapped:      []u8,
	data_offset: u64,
	version:     u32,
	alignment:   u64,
	split_no:    u32,
	split_count: u32,
	n_tensors:   u32,
}

enable_direct_io :: proc(shard: ^Shard) -> bool {
	if shard.direct_fd != nil {
		return true
	}
	when ODIN_OS == .Linux {
		if shard.file == nil {
			return false
		}
		name: [64]u8
		path := fmt.bprintf(name[:], "/proc/self/fd/%d", os.fd(shard.file))
		shard.direct_fd = open_direct(cstring(raw_data(path)), shard.path)
		if shard.direct_fd != nil {
			shard.direct_align = 4096
			return true
		}
	}
	return false
}

// choose_mode resolves `.Auto` per shard: shard 0 is mapped because metadata
// lookups hit it constantly, and so is any shard small enough to stay in page
// cache. Larger shards stay cold descriptors so no mapping is ever created.
@(private)
choose_mode :: proc(mode: Open_Mode, size: u64, split_no: u32) -> Open_Mode {
	if mode != .Auto {
		return mode
	}
	if split_no == 0 || size <= AUTO_MMAP_LIMIT {
		return .Mmap
	}
	return .Cold_Fd
}

// Access_Advice is the kernel readahead hint a shard's descriptor gets.
// `.Default` keeps the kernel's sequential readahead, which is what a mapped
// shard needs: its faults are the only prefetch signal. `.Random` disables it
// for a cold shard whose payload is pread at scattered tensor offsets.
Access_Advice :: enum {
	Default,
	Random,
}

// advice_for decides the advice from the resolved open mode. `.Auto` must be
// narrowed with choose_mode first; it gets the mapped shard's default.
@(private)
advice_for :: proc(mode: Open_Mode) -> Access_Advice {
	switch mode {
	case .Cold_Fd:
		return .Random
	case .Mmap, .Auto:
		return .Default
	}
	return .Default
}

// shard_open opens `path` and, when the mode calls for it, creates a lazily
// faulted read-only mapping. No payload page is ever touched here.
@(private)
shard_open :: proc(
	path: string,
	mode: Open_Mode,
	split_no: u32,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> (shard: Shard, err: Error) {
	file, open_err := os.open(path, {.Read})
	if open_err != nil {
		return {}, .Open_Failed
	}
	size, size_err := os.file_size(file)
	if size_err != nil || size < 0 {
		os.close(file)
		return {}, .Open_Failed
	}
	cloned, clone_err := strings.clone(path, allocator, loc)
	if clone_err != nil {
		os.close(file)
		return {}, .Out_Of_Memory
	}
	shard = {
		path     = cloned,
		file     = file,
		size     = u64(size),
		split_no = split_no,
	}
	effective := choose_mode(mode, shard.size, split_no)
	if advice_for(effective) == .Random {
		advise_random_access(file)
	}
	if effective == .Mmap {
		mapped, map_err := map_read_only(file, shard.size)
		if map_err != .None && mode != .Auto {
			shard_destroy(&shard, allocator)
			return {}, map_err
		}
		shard.mapped = mapped
	}
	return shard, .None
}

// shard_destroy unmaps, closes and releases the shard path.
@(private)
shard_destroy :: proc(shard: ^Shard, allocator: mem.Allocator) {
	unmap_read_only(shard.mapped)
	if shard.direct_fd != nil {
		os.close(shard.direct_fd)
	}
	if shard.file != nil {
		os.close(shard.file)
	}
	delete(shard.path, allocator)
	shard^ = {}
}

// split_pattern is the `-NNNNN-of-MMMMM.gguf` convention plus its borrows of
// the original path.
@(private)
Split_Pattern :: struct {
	dir:         string,
	prefix:      string,
	index_width: int,
	count_width: int,
	index:       u32,
	count:       u32,
}

// split_pattern_from_path parses the shard numbering convention used by every
// split GGUF writer. It borrows `path`.
@(private)
split_pattern_from_path :: proc(path: string) -> (pattern: Split_Pattern, ok: bool) {
	base := filepath.base(path)
	if !strings.has_suffix(base, GGUF_SUFFIX) || len(base) <= len(GGUF_SUFFIX) {
		return {}, false
	}
	stem := base[:len(base) - len(GGUF_SUFFIX)]
	of_at := strings.last_index(stem, "-of-")
	if of_at < 0 {
		return {}, false
	}
	count, count_width, count_ok := parse_digits(stem[of_at + len("-of-"):])
	if !count_ok || count == 0 || count > u32(MAX_METADATA_ENTRIES) {
		return {}, false
	}
	head := stem[:of_at]
	index_at := strings.last_index_byte(head, '-')
	if index_at < 0 {
		return {}, false
	}
	index, index_width, index_ok := parse_digits(head[index_at + 1:])
	if !index_ok || index == 0 || index > count {
		return {}, false
	}
	pattern = Split_Pattern {
		dir         = filepath.dir(path),
		prefix      = head[:index_at],
		index_width = index_width,
		count_width = count_width,
		index       = index,
		count       = count,
	}
	return pattern, true
}

// split_path returns the path of shard `index` (0 based) for this pattern.
@(private)
split_path :: proc(
	pattern: Split_Pattern,
	index: u32,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> (path: string, err: Error) {
	length := len(pattern.prefix) + 1 + pattern.index_width + len("-of-") + pattern.count_width + len(GGUF_SUFFIX)
	if pattern.dir != "" && pattern.dir != "." {
		length += len(pattern.dir) + 1
	}

	builder: strings.Builder
	if _, init_err := strings.builder_init(&builder, allocator, loc); init_err != nil {
		return "", .Out_Of_Memory
	}
	// The capacity is exact, so every write below is allocation free.
	if grow_err := strings.builder_grow(&builder, length); grow_err != nil {
		strings.builder_destroy(&builder)
		return "", .Out_Of_Memory
	}
	if pattern.dir != "" && pattern.dir != "." {
		strings.write_string(&builder, pattern.dir)
		strings.write_byte(&builder, '/')
	}
	strings.write_string(&builder, pattern.prefix)
	strings.write_byte(&builder, '-')
	write_zero_padded(&builder, index + 1, pattern.index_width)
	strings.write_string(&builder, "-of-")
	write_zero_padded(&builder, pattern.count, pattern.count_width)
	strings.write_string(&builder, GGUF_SUFFIX)
	return strings.to_string(builder), .None
}

// resolve_split_paths builds every shard path of a split model from any one of
// its shards. The returned slice and every string in it are owned by the caller.
@(private)
resolve_split_paths :: proc(
	path: string,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> (paths: []string, ok: bool) {
	pattern, pattern_ok := split_pattern_from_path(path)
	if !pattern_ok {
		return nil, false
	}
	built, alloc_err := make([]string, int(pattern.count), allocator, loc)
	if alloc_err != nil {
		return nil, false
	}
	for index in 0 ..< int(pattern.count) {
		shard_path, path_err := split_path(pattern, u32(index), allocator, loc)
		if path_err != .None {
			for previous in built[:index] {
				delete(previous, allocator)
			}
			delete(built, allocator)
			return nil, false
		}
		built[index] = shard_path
	}
	return built, true
}

// parse_digits reads a decimal field and reports its written width.
@(private)
parse_digits :: proc(text: string) -> (value: u32, width: int, ok: bool) {
	if len(text) == 0 || len(text) > 9 {
		return 0, 0, false
	}
	parsed: u32 = 0
	for ch in text {
		if ch < '0' || ch > '9' {
			return 0, 0, false
		}
		parsed = parsed * 10 + u32(ch - '0')
	}
	return parsed, len(text), true
}

// write_zero_padded appends `value` as decimal, left padded with zeros.
@(private)
write_zero_padded :: proc(builder: ^strings.Builder, value: u32, width: int) {
	digits: [16]u8
	text := fmt.bprintf(digits[:], "%d", i64(value))
	if padding := width - len(text); padding > 0 {
		for _ in 0 ..< padding {
			strings.write_byte(builder, '0')
		}
	}
	strings.write_string(builder, text)
}
