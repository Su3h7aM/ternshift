package gguf

import "core:mem"
import "core:os"
import "core:strings"
import tracy "../tracy"

cold_read_aligned :: proc(shard: ^Shard, offset: u64, size: int, bounce: []u8) -> ([]u8, Error) {
	if size < 0 || size > len(bounce) {
		return nil, .Invalid_Argument
	}
	if offset > shard.size || u64(size) > shard.size - offset {
		return nil, .Tensor_Out_Of_Bounds
	}
	if size == 0 {
		return nil, .None
	}
	if shard.direct_fd != nil {
		mask := u64(shard.direct_align - 1)
		prefix := offset & mask
		end := prefix + u64(size)
		span := (end + mask) &~ mask
		if span > u64(len(bounce)) || u64(uintptr(raw_data(bounce))) & mask != 0 {
			return nil, .Invalid_Argument
		}
		count, _ := os.read_at(shard.direct_fd, bounce[:span], i64(offset - prefix))
		if count >= int(end) {
			return bounce[prefix:end], .None
		}
	}
	count, err := os.read_at(shard.file, bounce[:size], i64(offset))
	if err != nil || count != size {
		return nil, .Read_Failed
	}
	return bounce[:size], .None
}

// File is a parsed GGUF model: every shard, the metadata table and the tensor
// table of the whole model, not just of shard 0. All memory it owns is released
// by `close`, which also frees the `File` itself.
File :: struct {
	allocator:        mem.Allocator,
	path:             string,
	version:          u32,
	alignment:        u64,
	split_count:      u32,
	declared_tensors: u64,
	shards:           [dynamic]Shard,
	kvs:              [dynamic]KV,
	kv_index:         map[string]int,
	tensors:          [dynamic]Tensor,
	tensor_index:     map[string]u32,
}

// Header is the parsed content of one shard, before it is merged into a `File`.
@(private)
Header :: struct {
	kvs:              [dynamic]KV,
	tensors:          []Tensor,
	version:          u32,
	alignment:        u64,
	data_offset:      u64,
	split_no:         u32,
	split_count:      u32,
	declared_tensors: u64,
}

// open opens a GGUF model, single or split. Split models are detected from the
// `-NNNNN-of-MMMMM.gguf` naming convention and every sibling shard is opened
// with the same mode.
//
// The returned file owns everything; release it with `close`.
open :: proc(
	path: string,
	mode := Open_Mode.Auto,
	allocator := context.allocator,
	loc := #caller_location,
) -> (file: ^File, err: Error) {
	paths, is_split := resolve_split_paths(path, allocator, loc)
	if !is_split {
		return open_split([]string{path}, mode, allocator, loc)
	}
	defer {
		for shard_path in paths {
			delete(shard_path, allocator)
		}
		delete(paths, allocator)
	}
	return open_split(paths, mode, allocator, loc)
}

// open_split opens a split model from explicit shard paths, in shard order with
// shard 00001 first. Every shard's `split.no` and `split.count` are checked
// against its position, so passing the shards out of order fails loudly.
open_split :: proc(
	paths: []string,
	mode := Open_Mode.Auto,
	allocator := context.allocator,
	loc := #caller_location,
) -> (file: ^File, err: Error) {
	return open_split_files(paths, mode, "", allocator, loc)
}

open_split_with_companion :: proc(
	trunk_path, companion_path, companion_tensor: string,
	mode := Open_Mode.Auto,
	allocator := context.allocator,
	loc := #caller_location,
) -> (file: ^File, err: Error) {
	if trunk_path == "" || companion_path == "" || companion_tensor == "" {
		return nil, .Invalid_Argument
	}
	return open_split_files([]string{trunk_path, companion_path}, mode, companion_tensor, allocator, loc)
}

// open_metadata opens only the first shard of a model, cold. It does not need
// the other shards or the companion file to be present, so the tensor table and
// the payload can be incomplete: use the result to read metadata.
open_metadata :: proc(
	path: string,
	allocator := context.allocator,
	loc := #caller_location,
) -> (file: ^File, err: Error) {
	first := path
	paths, is_split := resolve_split_paths(path, allocator, loc)
	defer if is_split {
		for shard_path in paths {
			delete(shard_path, allocator)
		}
		delete(paths, allocator)
	}
	if is_split {
		first = paths[0]
	}
	created := file_new(allocator, loc) or_return
	if load_err := load_shard(created, first, .Cold_Fd, 0, ANY_SPLIT_COUNT, "", loc); load_err != .None {
		close(created)
		return nil, load_err
	}
	return created, .None
}

// ANY_SPLIT_COUNT makes `load_shard` accept a shard of a split of any size.
@(private)
ANY_SPLIT_COUNT :: u32(0)

@(private)
file_new :: proc(allocator: mem.Allocator, loc := #caller_location) -> (file: ^File, err: Error) {
	created, alloc_err := new(File, allocator, loc)
	if alloc_err != nil {
		return nil, .Out_Of_Memory
	}
	created.allocator = allocator
	created.alignment = DEFAULT_ALIGNMENT
	created.split_count = 1
	created.shards = make([dynamic]Shard, allocator, loc)
	created.kvs = make([dynamic]KV, allocator, loc)
	created.tensors = make([dynamic]Tensor, allocator, loc)
	created.kv_index = make(map[string]int, allocator, loc)
	created.tensor_index = make(map[string]u32, allocator, loc)
	return created, .None
}

@(private)
open_split_files :: proc(
	paths: []string,
	mode: Open_Mode,
	companion_tensor: string,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> (file: ^File, err: Error) {
	tracy.zone("io.gguf_open")
	if len(paths) == 0 {
		return nil, .Invalid_Argument
	}
	created := file_new(allocator, loc) or_return
	if populate_err := populate_file(created, paths, mode, companion_tensor, loc); populate_err != .None {
		close(created)
		return nil, populate_err
	}
	return created, .None
}

// populate_file loads every shard into the freshly allocated `file`. On error
// the caller still owns `file` and releases it with `close`.
@(private)
populate_file :: proc(
	file: ^File,
	paths: []string,
	mode: Open_Mode,
	companion_tensor: string,
	loc := #caller_location,
) -> Error {
	first_path, clone_err := strings.clone(paths[0], file.allocator, loc)
	if clone_err != nil {
		return .Out_Of_Memory
	}
	file.path = first_path

	expected := u32(len(paths))
	for path, index in paths {
		if load_err := load_shard(file, path, mode, u32(index), expected, companion_tensor, loc); load_err != .None {
			return load_err
		}
	}
	if u32(len(file.shards)) != file.split_count {
		return .Missing_Shard
	}
	if file.declared_tensors != 0 && file.declared_tensors != u64(len(file.tensors)) {
		return .Shard_Mismatch
	}
	return .None
}

// close unmaps every shard, closes every descriptor, frees all metadata and
// tensor names, and frees `file` itself. A nil file is a no-op.
close :: proc(file: ^File) {
	if file == nil {
		return
	}
	allocator := file.allocator
	destroy_file_contents(file)
	free(file, allocator)
}

@(private)
destroy_file_contents :: proc(file: ^File) {
	allocator := file.allocator
	for kv in file.kvs {
		delete(kv.key, allocator)
		value_destroy(kv.value, allocator)
	}
	delete(file.kvs)
	delete(file.kv_index)
	for tensor in file.tensors {
		delete(tensor.name, allocator)
	}
	delete(file.tensors)
	delete(file.tensor_index)
	for &shard in file.shards {
		shard_destroy(&shard, allocator)
	}
	delete(file.shards)
	delete(file.path, allocator)
	file^ = {}
}

// shard_count is the number of files this model spans.
shard_count :: proc(file: ^File) -> int {
	return len(file.shards)
}

// tensor_count is the number of tensors across every shard.
tensor_count :: proc(file: ^File) -> int {
	return len(file.tensors)
}

// is_mapped reports whether shard `index` is memory mapped. A cold shard has no
// mapping at all and every read goes through `pread`.
is_mapped :: proc(file: ^File, index: int) -> bool {
	if index < 0 || index >= len(file.shards) {
		return false
	}
	return len(file.shards[index].mapped) > 0
}

// shard_for_range returns the index of the mapped shard whose address range
// fully contains `data`, or -1 when no mapped shard owns it. Cold shards have
// no mapping and never match; a range straddling two shards matches neither.
shard_for_range :: proc(file: ^File, data: []u8) -> int {
	if file == nil || len(data) == 0 {
		return -1
	}
	start := uintptr(raw_data(data))
	end := start + uintptr(len(data))
	for shard, index in file.shards {
		if len(shard.mapped) == 0 {
			continue
		}
		base := uintptr(raw_data(shard.mapped))
		if start >= base && end <= base + uintptr(len(shard.mapped)) {
			return index
		}
	}
	return -1
}

// find_tensor looks a tensor up by name in O(1). The result points into the
// file's tensor table and stays valid until `close`.
find_tensor :: proc(file: ^File, name: string) -> (^Tensor, bool) {
	index, found := file.tensor_index[name]
	if !found {
		return nil, false
	}
	return &file.tensors[int(index)], true
}

// tensor_bytes returns the whole encoded tensor as a read-only view. It only
// succeeds for a memory mapped shard; a cold tensor must be read with
// `read_tensor_range`. The view borrows the shard mapping.
tensor_bytes :: proc(file: ^File, tensor: ^Tensor) -> ([]u8, bool) {
	if tensor == nil || int(tensor.shard) >= len(file.shards) {
		return nil, false
	}
	shard := &file.shards[tensor.shard]
	if len(shard.mapped) == 0 {
		return nil, false
	}
	start := shard.data_offset + tensor.offset
	if start > u64(len(shard.mapped)) || tensor.nbytes > u64(len(shard.mapped)) - start {
		return nil, false
	}
	return shard.mapped[int(start):int(start + tensor.nbytes)], true
}

// read_tensor_range copies `len(dst)` bytes of `tensor` starting at
// `rel_byte_offset` into `dst` and reports how many bytes were copied.
//
// Mapped shards copy straight out of the mapping; cold shards use `pread`, so a
// 20 GiB shard can be read without ever creating a mapping for it.
read_tensor_range :: proc(
	file: ^File,
	tensor: ^Tensor,
	rel_byte_offset: u64,
	dst: []u8,
) -> (read: int, err: Error) {
	if tensor == nil || int(tensor.shard) >= len(file.shards) {
		return 0, .Invalid_Argument
	}
	if rel_byte_offset > tensor.nbytes {
		return 0, .Tensor_Out_Of_Bounds
	}
	length := u64(len(dst))
	if length > tensor.nbytes - rel_byte_offset {
		return 0, .Tensor_Out_Of_Bounds
	}
	if len(dst) == 0 {
		return 0, .None
	}
	shard := &file.shards[tensor.shard]
	start := shard.data_offset + tensor.offset + rel_byte_offset
	if len(shard.mapped) > 0 {
		if start > u64(len(shard.mapped)) || length > u64(len(shard.mapped)) - start {
			return 0, .Tensor_Out_Of_Bounds
		}
		copy(dst, shard.mapped[int(start):int(start + length)])
		return len(dst), .None
	}
	if start > u64(max(i64)) || length > u64(max(i64)) - start {
		return 0, .Tensor_Out_Of_Bounds
	}
	copied: int
	for copied < len(dst) {
		n, read_err := os.read_at(shard.file, dst[copied:], i64(start) + i64(copied))
		if n > 0 {
			copied += n
			continue
		}
		// No progress: EOF or a hard error. EINTR is retried inside read_at.
		_ = read_err
		return copied, .Read_Failed
	}
	return copied, .None
}

// load_shard opens, parses and merges one shard into `file`.
@(private)
load_shard :: proc(
	file: ^File,
	path: string,
	mode: Open_Mode,
	index: u32,
	expected: u32,
	companion_tensor: string,
	loc := #caller_location,
) -> (err: Error) {
	shard := shard_open(path, mode, index, file.allocator, loc) or_return
	defer if err != .None {
		shard_destroy(&shard, file.allocator)
	}
	header := parse_shard(&shard, file.allocator, loc) or_return
	defer if err != .None {
		header_destroy(&header, file.allocator)
	}

	if companion_tensor != "" {
		if err = validate_companion_shard(file, &header, index, expected, companion_tensor); err != .None {
			return err
		}
	}
	if expected != ANY_SPLIT_COUNT {
		if header.split_count > expected {
			return .Missing_Shard
		}
		if header.split_count != 0 && header.split_count != expected {
			return .Shard_Mismatch
		}
	}
	if index == 0 {
		if header.split_no != 0 {
			return .Shard_Mismatch
		}
		file.version = header.version
		file.alignment = header.alignment
		if header.split_count > 0 {
			file.split_count = header.split_count
		}
	} else {
		if header.version != file.version || header.alignment != file.alignment {
			return .Shard_Mismatch
		}
		if header.split_no != index {
			return .Shard_Mismatch
		}
	}
	if header.declared_tensors != 0 {
		if companion_tensor == "" || index == 0 {
			file.declared_tensors = header.declared_tensors
		}
	}
	if len(file.shards) != int(index) {
		return .Shard_Mismatch
	}

	// Reserve everything the merge appends so it cannot fail half way and leave
	// the file and the header sharing ownership of the same strings.
	if reserve(&file.shards, len(file.shards) + 1) != nil ||
	   reserve(&file.kvs, len(file.kvs) + len(header.kvs)) != nil ||
	   reserve(&file.tensors, len(file.tensors) + len(header.tensors)) != nil ||
	   reserve(&file.kv_index, len(file.kvs) + len(header.kvs)) != nil ||
	   reserve(&file.tensor_index, len(file.tensors) + len(header.tensors)) != nil {
		return .Out_Of_Memory
	}

	shard.version = header.version
	shard.alignment = header.alignment
	shard.data_offset = header.data_offset
	shard.split_no = header.split_no
	shard.split_count = header.split_count
	shard.n_tensors = u32(len(header.tensors))
	append(&file.shards, shard)
	merge_header(file, &header, index)
	return .None
}

@(private)
validate_companion_shard :: proc(
	file: ^File,
	header: ^Header,
	index, expected: u32,
	companion_tensor: string,
) -> Error {
	_, has_split_no := header_lookup(header, "split.no")
	if !has_split_no || header.split_no != index || header.split_count != expected {
		return .Shard_Mismatch
	}
	if _, has_total := header_lookup(header, "split.tensors.count"); has_total && header.declared_tensors == 0 {
		return .Shard_Mismatch
	}
	if index == 0 {
		trunk_total := u64(len(header.tensors)) + 1
		if header.declared_tensors != 0 && header.declared_tensors != trunk_total {
			return .Shard_Mismatch
		}
		for tensor in header.tensors {
			if tensor.name == companion_tensor {
				return .Invalid_Companion_Tensor
			}
		}
		return .None
	}

	if companion_arch, present := header_lookup(header, "general.architecture"); present {
		architecture, valid := companion_arch.value.(string)
		trunk_arch, found := get_string(file, "general.architecture")
		if !valid || !found || architecture != trunk_arch {
			return .Shard_Mismatch
		}
	}
	if len(header.tensors) != 1 || header.tensors[0].name != companion_tensor ||
	   header.tensors[0].n_dims != 2 {
		return .Invalid_Companion_Tensor
	}
	total := u64(file.shards[0].n_tensors) + 1
	if u64(len(file.tensors)) + 1 != total ||
	   (file.declared_tensors != 0 && file.declared_tensors != total) {
		return .Shard_Mismatch
	}
	return .None
}

// merge_header moves the header's owned strings into the file. The header is
// left empty, so `header_destroy` becomes a no-op after a successful merge.
@(private)
merge_header :: proc(file: ^File, header: ^Header, index: u32) {
	for kv in header.kvs {
		if _, exists := file.kv_index[kv.key]; exists {
			delete(kv.key, file.allocator)
			value_destroy(kv.value, file.allocator)
			continue
		}
		append(&file.kvs, kv)
		file.kv_index[kv.key] = len(file.kvs) - 1
	}
	delete(header.kvs)
	header.kvs = nil

	for tensor in header.tensors {
		if _, exists := file.tensor_index[tensor.name]; exists {
			delete(tensor.name, file.allocator)
			continue
		}
		moved := tensor
		moved.shard = index
		append(&file.tensors, moved)
		file.tensor_index[moved.name] = u32(len(file.tensors) - 1)
	}
	delete(header.tensors, file.allocator)
	header.tensors = nil
}

@(private)
header_destroy :: proc(header: ^Header, allocator: mem.Allocator) {
	for kv in header.kvs {
		delete(kv.key, allocator)
		value_destroy(kv.value, allocator)
	}
	delete(header.kvs)
	for tensor in header.tensors {
		delete(tensor.name, allocator)
	}
	delete(header.tensors, allocator)
	header^ = {}
}

@(private)
header_lookup :: proc(header: ^Header, key: string) -> (^KV, bool) {
	for index in 0 ..< len(header.kvs) {
		if header.kvs[index].key == key {
			return &header.kvs[index], true
		}
	}
	return nil, false
}

// parse_shard reads a shard header through the buffered pread reader. It stops
// at the payload offset, so no tensor page is ever touched.
@(private)
parse_shard :: proc(
	shard: ^Shard,
	allocator: mem.Allocator,
	loc := #caller_location,
) -> (header: Header, err: Error) {
	reader: Reader
	if err = reader_init(&reader, shard.file, shard.size, allocator); err != .None {
		return
	}
	defer reader_destroy(&reader)
	defer if err != .None {
		header_destroy(&header, allocator)
	}
	header.alignment = DEFAULT_ALIGNMENT

	magic, magic_err := reader_view(&reader, len(GGUF_MAGIC))
	if magic_err != .None {
		return header, magic_err
	}
	if string(magic) != GGUF_MAGIC {
		return header, .Bad_Magic
	}
	version, version_err := reader_u32(&reader)
	if version_err != .None {
		return header, version_err
	}
	if version != 2 && version != 3 {
		return header, .Unsupported_Version
	}
	header.version = version

	declared_tensors, tensor_err := reader_u64(&reader)
	if tensor_err != .None {
		return header, tensor_err
	}
	declared_kvs, kv_err := reader_u64(&reader)
	if kv_err != .None {
		return header, kv_err
	}
	if declared_tensors > MAX_METADATA_ENTRIES || declared_kvs > MAX_METADATA_ENTRIES {
		return header, .Too_Many_Entries
	}
	// Each entry has a minimum on-disk size, so a header that declares more
	// than the file can hold is rejected before anything is allocated.
	header_rest := shard.size - min(shard.size, reader_tell(&reader))
	if declared_kvs > header_rest / MIN_KV_BYTES ||
	   declared_tensors > (header_rest - declared_kvs * MIN_KV_BYTES) / MIN_TENSOR_BYTES {
		return header, .Truncated
	}

	kvs, kvs_err := make([dynamic]KV, 0, int(declared_kvs), allocator, loc)
	if kvs_err != nil {
		return header, .Out_Of_Memory
	}
	header.kvs = kvs
	for _ in 0 ..< int(declared_kvs) {
		key, key_err := reader_string(&reader, allocator)
		if key_err != .None {
			return header, key_err
		}
		raw_type, type_err := reader_u32(&reader)
		if type_err != .None {
			delete(key, allocator)
			return header, type_err
		}
		value_type, type_ok := value_type_from_raw(raw_type)
		if !type_ok {
			delete(key, allocator)
			return header, .Invalid_Value_Type
		}
		value, value_err := parse_value(&reader, value_type, 0, allocator)
		if value_err != .None {
			delete(key, allocator)
			return header, value_err
		}
		append(&header.kvs, KV{key = key, value = value})
	}

	if kv, found := header_lookup(&header, "general.alignment"); found {
		alignment, alignment_ok := value_u64(kv.value)
		if !alignment_ok || alignment == 0 || alignment > u64(1 << 20) || alignment & (alignment - 1) != 0 {
			return header, .Bad_Alignment
		}
		header.alignment = alignment
	}

	tensors, tensors_err := make([]Tensor, int(declared_tensors), allocator, loc)
	if tensors_err != nil {
		return header, .Out_Of_Memory
	}
	header.tensors = tensors
	for index in 0 ..< int(declared_tensors) {
		tensor := &header.tensors[index]
		name, name_err := reader_string(&reader, allocator)
		if name_err != .None {
			return header, name_err
		}
		tensor.name = name
		dims, dims_err := reader_u32(&reader)
		if dims_err != .None {
			return header, dims_err
		}
		if dims == 0 || dims > MAX_TENSOR_DIMS {
			return header, .Too_Many_Dims
		}
		tensor.n_dims = dims
		for dim in 0 ..< int(dims) {
			extent, extent_err := reader_u64(&reader)
			if extent_err != .None {
				return header, extent_err
			}
			tensor.dims[dim] = extent
		}
		raw_kind, kind_err := reader_u32(&reader)
		if kind_err != .None {
			return header, kind_err
		}
		kind, kind_ok := ggml_type_from_raw(raw_kind)
		if !kind_ok {
			return header, .Invalid_GGML_Type
		}
		tensor.type = kind
		offset, offset_err := reader_u64(&reader)
		if offset_err != .None {
			return header, offset_err
		}
		tensor.offset = offset
		nbytes, nbytes_ok := tensor_nbytes(tensor)
		if !nbytes_ok {
			return header, .Bad_Tensor_Size
		}
		tensor.nbytes = nbytes
	}

	header.data_offset = align_up(reader_tell(&reader), header.alignment)
	if header.data_offset > shard.size {
		return header, .Truncated
	}
	payload := shard.size - header.data_offset
	for tensor in header.tensors {
		if tensor.offset % header.alignment != 0 {
			return header, .Bad_Alignment
		}
		if tensor.offset > payload || tensor.nbytes > payload - tensor.offset {
			return header, .Tensor_Out_Of_Bounds
		}
	}

	if kv, found := header_lookup(&header, "split.no"); found {
		split_no, ok := value_u64(kv.value)
		if !ok || split_no > u64(max(u32)) {
			return header, .Shard_Mismatch
		}
		header.split_no = u32(split_no)
	}
	if kv, found := header_lookup(&header, "split.count"); found {
		split_count, ok := value_u64(kv.value)
		if !ok || split_count == 0 || split_count > u64(max(u32)) {
			return header, .Shard_Mismatch
		}
		header.split_count = u32(split_count)
	}
	if kv, found := header_lookup(&header, "split.tensors.count"); found {
		declared, ok := value_u64(kv.value)
		if !ok {
			return header, .Shard_Mismatch
		}
		header.declared_tensors = declared
	}
	return header, .None
}

// parse_value decodes one metadata value, recursing for ARRAY.
@(private)
parse_value :: proc(
	reader: ^Reader,
	value_type: Value_Type,
	depth: int,
	allocator: mem.Allocator,
) -> (Value, Error) {
	switch value_type {
	case .U8:
		value, err := reader_u8(reader)
		return Value(value), err
	case .I8:
		value, err := reader_i8(reader)
		return Value(value), err
	case .U16:
		value, err := reader_u16(reader)
		return Value(value), err
	case .I16:
		value, err := reader_i16(reader)
		return Value(value), err
	case .U32:
		value, err := reader_u32(reader)
		return Value(value), err
	case .I32:
		value, err := reader_i32(reader)
		return Value(value), err
	case .F32:
		value, err := reader_f32(reader)
		return Value(value), err
	case .Bool:
		value, err := reader_bool(reader)
		return Value(value), err
	case .String:
		value, err := reader_string(reader, allocator)
		return Value(value), err
	case .U64:
		value, err := reader_u64(reader)
		return Value(value), err
	case .I64:
		value, err := reader_i64(reader)
		return Value(value), err
	case .F64:
		value, err := reader_f64(reader)
		return Value(value), err
	case .Array:
		array, err := parse_array(reader, depth, allocator)
		return Value(array), err
	}
	unreachable()
}

// MIN_KV_BYTES is the smallest on-disk metadata pair: key length, empty key,
// value tag and a one byte value.
@(private)
MIN_KV_BYTES :: u64(8 + 4 + 1)

// MIN_TENSOR_BYTES is the smallest on-disk tensor entry: name length, dim
// count, one dim, type and offset.
@(private)
MIN_TENSOR_BYTES :: u64(8 + 4 + 8 + 4 + 8)

// min_element_bytes is the smallest on-disk size of one array element.
@(private)
min_element_bytes :: proc(t: Value_Type) -> u64 {
	switch t {
	case .U8, .I8, .Bool:
		return 1
	case .U16, .I16:
		return 2
	case .U32, .I32, .F32:
		return 4
	case .U64, .I64, .F64, .String:
		return 8
	case .Array:
		return 12
	}
	unreachable()
}

// parse_array decodes the element type and length of an ARRAY, then its data.
@(private)
parse_array :: proc(reader: ^Reader, depth: int, allocator: mem.Allocator) -> (Array, Error) {
	if depth >= MAX_NESTING_DEPTH {
		return {}, .Too_Many_Entries
	}
	raw_type, type_err := reader_u32(reader)
	if type_err != .None {
		return {}, type_err
	}
	element_type, type_ok := value_type_from_raw(raw_type)
	if !type_ok {
		return {}, .Invalid_Value_Type
	}
	count, count_err := reader_u64(reader)
	if count_err != .None {
		return {}, count_err
	}
	if count > MAX_ARRAY_LEN {
		return {}, .Too_Many_Entries
	}
	tell := reader_tell(reader)
	remaining := reader.limit - min(reader.limit, tell)
	if count > remaining / min_element_bytes(element_type) {
		return {}, .Truncated
	}
	data, data_err := parse_array_data(reader, element_type, int(count), depth + 1, allocator)
	if data_err != .None {
		return {}, data_err
	}
	return Array{elem = element_type, count = count, data = data}, .None
}

// parse_array_data allocates one typed slice per array, which keeps later
// metadata lookups allocation free.
@(private)
parse_array_data :: proc(
	reader: ^Reader,
	element_type: Value_Type,
	count: int,
	depth: int,
	allocator: mem.Allocator,
) -> (Array_Data, Error) {
	switch element_type {
	case .U8:
		values, err := read_typed_array(reader, count, allocator, reader_u8)
		return Array_Data(values), err
	case .I8:
		values, err := read_typed_array(reader, count, allocator, reader_i8)
		return Array_Data(values), err
	case .U16:
		values, err := read_typed_array(reader, count, allocator, reader_u16)
		return Array_Data(values), err
	case .I16:
		values, err := read_typed_array(reader, count, allocator, reader_i16)
		return Array_Data(values), err
	case .U32:
		values, err := read_typed_array(reader, count, allocator, reader_u32)
		return Array_Data(values), err
	case .I32:
		values, err := read_typed_array(reader, count, allocator, reader_i32)
		return Array_Data(values), err
	case .F32:
		values, err := read_typed_array(reader, count, allocator, reader_f32)
		return Array_Data(values), err
	case .Bool:
		values, err := read_typed_array(reader, count, allocator, reader_bool)
		return Array_Data(values), err
	case .U64:
		values, err := read_typed_array(reader, count, allocator, reader_u64)
		return Array_Data(values), err
	case .I64:
		values, err := read_typed_array(reader, count, allocator, reader_i64)
		return Array_Data(values), err
	case .F64:
		values, err := read_typed_array(reader, count, allocator, reader_f64)
		return Array_Data(values), err
	case .String:
		values, alloc_err := make([]string, count, allocator)
		if alloc_err != nil {
			return {}, .Out_Of_Memory
		}
		for index in 0 ..< count {
			value, err := reader_string(reader, allocator)
			if err != .None {
				for previous in values[:index] {
					delete(previous, allocator)
				}
				delete(values, allocator)
				return {}, err
			}
			values[index] = value
		}
		return Array_Data(values), .None
	case .Array:
		values, alloc_err := make([]Array, count, allocator)
		if alloc_err != nil {
			return {}, .Out_Of_Memory
		}
		for index in 0 ..< count {
			value, err := parse_array(reader, depth, allocator)
			if err != .None {
				for previous in values[:index] {
					array_destroy(previous, allocator)
				}
				delete(values, allocator)
				return {}, err
			}
			values[index] = value
		}
		return Array_Data(values), .None
	}
	unreachable()
}
