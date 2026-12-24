package model

import gguf "../gguf"
import tensor "../tensor"

// Shared checked GGUF tensor views used by every model family loader.

// Tensor_View is one tensor's payload as stored in the GGUF file.
//
// `data` borrows the shard mapping, so the view lives exactly as long as the
// `gguf.File` it came from. `cols` is the fastest-varying (innermost) dimension
// and `rows` is the product of the remaining dimensions, matching GGUF's
// dimension order and row-major storage; a vector is a single row. `info`
// points into the file's tensor table.
Tensor_View :: struct {
	info:  ^gguf.Tensor,
	data:  []u8,
	dtype: tensor.DType,
	rows:  int,
	cols:  int,
}

// tensor_view_element_count is the number of logical elements the view holds.
tensor_view_element_count :: proc(view: Tensor_View) -> int {
	return view.rows * view.cols
}

// tensor_view_row_bytes is the encoded byte size of one row. Quantized rows are
// a whole number of blocks, which view construction already validated.
tensor_view_row_bytes :: proc(view: Tensor_View) -> int {
	return tensor.dtype_byte_size(view.dtype, view.cols)
}

// tensor_view_f32 exposes an F32 payload as float words.
//
// WARNING: this is unsafe because it reinterprets `data` as f32. GGUF payloads
// are aligned to `general.alignment` (32 bytes by default) and a tensor starts at
// a block-aligned offset inside the payload, so an F32 payload is always
// f32-aligned; only F32 views whose byte length is a whole number of words are
// accepted, and the result borrows `view.data`.
tensor_view_f32 :: proc(view: Tensor_View) -> ([]f32, bool) {
	if view.dtype != .F32 || len(view.data) == 0 || len(view.data) % size_of(f32) != 0 {
		return nil, false
	}
	count := len(view.data) / size_of(f32)
	return (cast([^]f32)raw_data(view.data))[:count], true
}

// dtype_from_ggml maps an on-disk GGUF tensor type onto the shared tensor dtype
// set. Types the host storage layer cannot represent report false.
dtype_from_ggml :: proc(kind: gguf.GGML_Type) -> (tensor.DType, bool) {
	#partial switch kind {
	case .F32:
		return .F32, true
	case .F16:
		return .F16, true
	case .BF16:
		return .BF16, true
	case .Q8_0:
		return .Q8_0, true
	case .Q4_0:
		return .Q4_0, true
	case .Q4_1:
		return .Q4_1, true
	case .Q5_0:
		return .Q5_0, true
	case .Q5_1:
		return .Q5_1, true
	case .Q8_1:
		return .Q8_1, true
	case .Q2_K:
		return .Q2_K, true
	case .Q3_K:
		return .Q3_K, true
	case .Q4_K:
		return .Q4_K, true
	case .Q5_K:
		return .Q5_K, true
	case .Q6_K:
		return .Q6_K, true
	case .Q8_K:
		return .Q8_K, true
	case .IQ4_XS:
		return .IQ4_XS, true
	case .IQ4_NL:
		return .IQ4_NL, true
	case .IQ2_XXS:
		return .IQ2_XXS, true
	case .IQ2_XS:
		return .IQ2_XS, true
	case .IQ2_S:
		return .IQ2_S, true
	case .IQ3_XXS:
		return .IQ3_XXS, true
	case .IQ3_S:
		return .IQ3_S, true
	case .IQ1_S:
		return .IQ1_S, true
	case .IQ1_M:
		return .IQ1_M, true
	case .I32:
		return .I32, true
	case .TQ1_0:
		return .TQ1_0, true
	case .TQ2_0:
		return .TQ2_0, true
	case .MXFP4:
		return .MXFP4, true
	case .NVFP4:
		return .NVFP4, true
	case .Q1_0:
		return .Q1_0, true
	case .Q2_0:
		return .Q2_0, true
	case .F8_E4M3:
		return .F8_E4M3, true
	case .PTQ1_0:
		return .PTQ1_0, true
	case .PTQ1_S:
		return .PTQ1_S, true
	case:
		return .F32, false
	}
}

// Tensor_View_Error is the closed set of failures from building a Tensor_View.
// Each model family maps these onto its own error enum.
Tensor_View_Error :: enum {
	None,
	Invalid_Type,
	Invalid_Shape,
	Unmapped,
}

// tensor_view_build validates a tensor table entry and maps its payload. It
// rejects an unsupported dtype, a rank outside `1..=max_dims`, a zero or
// overflowing extent, a row that is not a whole number of quantized blocks, an
// unmapped payload, or a byte size that disagrees with the dtype's block layout.
@(private)
tensor_view_build :: proc(file: ^gguf.File, info: ^gguf.Tensor, max_dims: int) -> (result: Tensor_View, failure: Tensor_View_Error) {
	ensure(file != nil, "file must not be nil")
	view, expected_bytes := tensor_view_layout(info, max_dims) or_return
	data, mapped := gguf.tensor_bytes(file, info)
	if !mapped {
		return {}, .Unmapped
	}
	if len(data) != expected_bytes {
		return {}, .Invalid_Shape
	}
	view.data = data
	return view, .None
}

@(private)
tensor_view_layout :: proc(info: ^gguf.Tensor, max_dims: int) -> (Tensor_View, int, Tensor_View_Error) {
	ensure(info != nil, "tensor info must not be nil")
	dtype, supported := dtype_from_ggml(info.type)
	if !supported {
		return {}, 0, .Invalid_Type
	}
	if int(info.n_dims) > len(info.dims) {
		return {}, 0, .Invalid_Shape
	}
	dims := gguf.tensor_dims(info)
	if len(dims) == 0 || len(dims) > max_dims {
		return {}, 0, .Invalid_Shape
	}
	if dims[0] == 0 || dims[0] > u64(max(int)) {
		return {}, 0, .Invalid_Shape
	}
	cols := int(dims[0])
	rows := 1
	for dim in dims[1:] {
		if dim == 0 || dim > u64(max(int)) || rows > max(int) / int(dim) {
			return {}, 0, .Invalid_Shape
		}
		rows *= int(dim)
	}
	if cols % tensor.dtype_block_elements(dtype) != 0 || rows > max(int) / cols {
		return {}, 0, .Invalid_Shape
	}
	blocks := rows * cols / tensor.dtype_block_elements(dtype)
	block_bytes := tensor.dtype_block_bytes(dtype)
	if blocks > max(int) / block_bytes {
		return {}, 0, .Invalid_Shape
	}
	return Tensor_View{info = info, dtype = dtype, rows = rows, cols = cols}, blocks * block_bytes, .None
}

@(private)
tensor_view_selective :: proc(file: ^gguf.File, info: ^gguf.Tensor, mapping: ^[]u8) -> (result: Tensor_View, failure: Tensor_View_Error) {
	view, expected_bytes := tensor_view_layout(info, 3) or_return
	if info.nbytes != u64(expected_bytes) {
		return {}, .Invalid_Shape
	}
	if data, mapped := gguf.tensor_bytes(file, info); mapped {
		view.data = data
		return view, .None
	}
	when ODIN_OS == .Linux || ODIN_OS == .Darwin || ODIN_OS == .FreeBSD || ODIN_OS == .OpenBSD || ODIN_OS == .NetBSD {
		if int(info.shard) >= len(file.shards) {
			return {}, .Unmapped
		}
		shard := &file.shards[info.shard]
		if shard.file == nil || shard.data_offset > shard.size || info.offset > shard.size - shard.data_offset {
			return {}, .Unmapped
		}
		start := shard.data_offset + info.offset
		prefix := start % 65536
		data, err := gguf.map_shard_range(shard, start - prefix, prefix + info.nbytes)
		if err == .None {
			mapping^ = data
			view.data = data[prefix:]
			return view, .None
		}
	}
	return {}, .Unmapped
}

@(private)
tensor_view_cold_expert :: proc(file: ^gguf.File, info: ^gguf.Tensor, ref: ^Cold_Expert_Ref) -> (result: Tensor_View, failure: Tensor_View_Error) {
	view, expected_bytes := tensor_view_layout(info, 3) or_return
	if info.n_dims != 3 || info.nbytes != u64(expected_bytes) || int(info.shard) >= len(file.shards) {
		return {}, .Invalid_Shape
	}
	shard := &file.shards[info.shard]
	if shard.data_offset > shard.size || info.offset > shard.size - shard.data_offset ||
	   info.nbytes > shard.size - shard.data_offset - info.offset {
		return {}, .Invalid_Shape
	}
	ref^ = {
		file = file, shard = info.shard, tensor_offset = shard.data_offset + info.offset,
		expert_count = int(info.dims[2]), expert_bytes = info.nbytes / info.dims[2],
		dtype = view.dtype, rows = int(info.dims[1]), cols = view.cols,
	}
	return view, .None
}
