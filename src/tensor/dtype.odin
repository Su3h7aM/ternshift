package tensor

import "../quant"

// Numeric/logical element type of a tensor payload.
DType :: enum u8 {
	F32,
	F16,
	BF16,
	Q8_0,
	Q4_0,
	Q4_1,
	Q5_0,
	Q5_1,
	Q8_1,
	Q2_K,
	Q3_K,
	Q4_K,
	Q5_K,
	Q6_K,
	Q8_K,
	IQ4_XS,
	IQ4_NL,
	IQ2_XXS,
	IQ2_XS,
	IQ2_S,
	IQ3_XXS,
	IQ3_S,
	IQ1_S,
	IQ1_M,
	I32,
	U32,
	TQ1_0,
	TQ2_0,
	MXFP4,
	NVFP4,
	Q1_0,
	Q2_0,
	F8_E4M3,
	PTQ1_0,
	PTQ1_S,
	FQ0P5,
	FQ0P75,
	FQ1,
	FQ1P25,
	FQ1P5,
	FQ1P75,
	FQ2,
	FQ2P5,
	FQ3,
	FQ3P5,
	FQ4,
	FQ4P5,
	FQ5,
	FQ5P5,
	FQ6,
}

// Tier a tensor is resident in.
Tier :: enum u8 {
	L1_Vram,
	L2_Ram,
	L3_Disk,
}

// Physical layout of one block. Unquantized types store a single element per
// block, so the block helpers below apply to every DType uniformly.
DType_Block :: struct {
	// Elements packed into one block.
	elements: int,
	// Bytes one block occupies.
	bytes: int,
}

// ggml-compatible block layouts: `elements` is the block size in elements,
// `bytes` is `sizeof(block_<type>)`.
@(private)
DTYPE_BLOCK_LAYOUTS :: [DType]DType_Block {
	.F32    = {elements = 1, bytes = 4},
	.F16    = {elements = 1, bytes = 2},
	.BF16   = {elements = 1, bytes = 2},
	.Q8_0   = {elements = 32, bytes = 34},
	.Q4_0   = {elements = 32, bytes = 18},
	.Q4_1   = {elements = 32, bytes = 20},
	.Q5_0   = {elements = 32, bytes = 22},
	.Q5_1   = {elements = 32, bytes = 24},
	.Q8_1   = {32, size_of(quant.Block_Q8_1)},
	.TQ1_0  = {256, size_of(quant.Block_TQ1_0)},
	.TQ2_0  = {256, size_of(quant.Block_TQ2_0)},
	.MXFP4  = {32, size_of(quant.Block_MXFP4)},
	.NVFP4  = {64, size_of(quant.Block_NVFP4)},
	.Q1_0   = {128, size_of(quant.Block_Q1_0)},
	.Q2_0   = {64, size_of(quant.Block_Q2_0)},
	.F8_E4M3 = {1, 1},
	.PTQ1_0  = {128, size_of(quant.Block_PTQ1_0)},
	.PTQ1_S  = {128, size_of(quant.Block_PTQ1_S)},
	.FQ0P5   = {quant.FITQ_TILE_ELEMENTS, quant.FITQ_FQ0P5_TILE_BYTES},
	.FQ0P75  = {quant.FITQ_TILE_ELEMENTS, quant.FITQ_FQ0P75_TILE_BYTES},
	.FQ1     = {quant.FITQ_TILE_ELEMENTS, quant.FITQ_FQ1_TILE_BYTES},
	.FQ1P25  = {quant.FITQ_TILE_ELEMENTS, quant.FITQ_FQ1P25_TILE_BYTES},
	.FQ1P5   = {quant.FITQ_TILE_ELEMENTS, quant.FITQ_FQ1P5_TILE_BYTES},
	.FQ1P75  = {quant.FITQ_TILE_ELEMENTS, quant.FITQ_FQ1P75_TILE_BYTES},
	.FQ2     = {quant.FITQ_TILE_ELEMENTS, quant.FITQ_FQ2_TILE_BYTES},
	.FQ2P5   = {quant.FITQ_TILE_ELEMENTS, quant.FITQ_FQ2P5_TILE_BYTES},
	.FQ3     = {quant.FITQ_TILE_ELEMENTS, quant.FITQ_FQ3_TILE_BYTES},
	.FQ3P5   = {quant.FITQ_TILE_ELEMENTS, quant.FITQ_FQ3P5_TILE_BYTES},
	.FQ4     = {quant.FITQ_TILE_ELEMENTS, quant.FITQ_FQ4_TILE_BYTES},
	.FQ4P5   = {quant.FITQ_TILE_ELEMENTS, quant.FITQ_FQ4P5_TILE_BYTES},
	.FQ5     = {quant.FITQ_TILE_ELEMENTS, quant.FITQ_FQ5_TILE_BYTES},
	.FQ5P5   = {quant.FITQ_TILE_ELEMENTS, quant.FITQ_FQ5P5_TILE_BYTES},
	.FQ6     = {quant.FITQ_TILE_ELEMENTS, quant.FITQ_FQ6_TILE_BYTES},
	.Q2_K   = {elements = 256, bytes = 84},
	.Q3_K   = {elements = 256, bytes = 110},
	.Q4_K   = {elements = 256, bytes = 144},
	.Q5_K   = {elements = 256, bytes = 176},
	.Q6_K   = {elements = 256, bytes = 210},
	.Q8_K   = {elements = 256, bytes = 292},
	.IQ4_XS  = {elements = 256, bytes = 136},
	.IQ4_NL  = {elements = 32, bytes = 18},
	.IQ2_XXS = {elements = 256, bytes = 66},
	.IQ2_XS  = {elements = 256, bytes = 74},
	.IQ2_S   = {elements = 256, bytes = 82},
	.IQ3_XXS = {elements = 256, bytes = 98},
	.IQ3_S   = {elements = 256, bytes = 110},
	.IQ1_S   = {elements = 256, bytes = 50},
	.IQ1_M   = {elements = 256, bytes = 56},
	.I32     = {elements = 1, bytes = 4},
	.U32     = {elements = 1, bytes = 4},
}

#assert(DTYPE_BLOCK_LAYOUTS[.Q8_0].elements == quant.QK8_0 && DTYPE_BLOCK_LAYOUTS[.Q8_0].bytes == size_of(quant.Block_Q8_0))
#assert(DTYPE_BLOCK_LAYOUTS[.Q4_K].elements == quant.QK_K && DTYPE_BLOCK_LAYOUTS[.Q4_K].bytes == size_of(quant.Block_Q4_K))
#assert(DTYPE_BLOCK_LAYOUTS[.Q5_K].elements == quant.QK_K && DTYPE_BLOCK_LAYOUTS[.Q5_K].bytes == size_of(quant.Block_Q5_K))
#assert(DTYPE_BLOCK_LAYOUTS[.Q6_K].elements == quant.QK_K && DTYPE_BLOCK_LAYOUTS[.Q6_K].bytes == size_of(quant.Block_Q6_K))
#assert(DTYPE_BLOCK_LAYOUTS[.Q8_K].elements == quant.QK_K && DTYPE_BLOCK_LAYOUTS[.Q8_K].bytes == size_of(quant.Block_Q8_K))
#assert(DTYPE_BLOCK_LAYOUTS[.IQ4_XS].elements == quant.QK_K && DTYPE_BLOCK_LAYOUTS[.IQ4_XS].bytes == size_of(quant.Block_IQ4_XS))
#assert(DTYPE_BLOCK_LAYOUTS[.IQ4_NL].elements == quant.QK4_NL && DTYPE_BLOCK_LAYOUTS[.IQ4_NL].bytes == size_of(quant.Block_IQ4_NL))
#assert(DTYPE_BLOCK_LAYOUTS[.IQ2_XXS].elements == quant.QK_K && DTYPE_BLOCK_LAYOUTS[.IQ2_XXS].bytes == size_of(quant.Block_IQ2_XXS))
#assert(DTYPE_BLOCK_LAYOUTS[.IQ2_XS].elements == quant.QK_K && DTYPE_BLOCK_LAYOUTS[.IQ2_XS].bytes == size_of(quant.Block_IQ2_XS))
#assert(DTYPE_BLOCK_LAYOUTS[.IQ2_S].elements == quant.QK_K && DTYPE_BLOCK_LAYOUTS[.IQ2_S].bytes == size_of(quant.Block_IQ2_S))
#assert(DTYPE_BLOCK_LAYOUTS[.IQ3_XXS].elements == quant.QK_K && DTYPE_BLOCK_LAYOUTS[.IQ3_XXS].bytes == size_of(quant.Block_IQ3_XXS))
#assert(DTYPE_BLOCK_LAYOUTS[.IQ3_S].elements == quant.QK_K && DTYPE_BLOCK_LAYOUTS[.IQ3_S].bytes == size_of(quant.Block_IQ3_S))
#assert(DTYPE_BLOCK_LAYOUTS[.IQ1_S].elements == quant.QK_K && DTYPE_BLOCK_LAYOUTS[.IQ1_S].bytes == size_of(quant.Block_IQ1_S))
#assert(DTYPE_BLOCK_LAYOUTS[.IQ1_M].elements == quant.QK_K && DTYPE_BLOCK_LAYOUTS[.IQ1_M].bytes == size_of(quant.Block_IQ1_M))
#assert(DTYPE_BLOCK_LAYOUTS[.PTQ1_0].elements == quant.QK_PTQ1 && DTYPE_BLOCK_LAYOUTS[.PTQ1_0].bytes == size_of(quant.Block_PTQ1_0))
#assert(DTYPE_BLOCK_LAYOUTS[.PTQ1_S].elements == quant.QK_PTQ1 && DTYPE_BLOCK_LAYOUTS[.PTQ1_S].bytes == size_of(quant.Block_PTQ1_S))
#assert(DTYPE_BLOCK_LAYOUTS[.FQ2P5].elements == quant.FITQ_TILE_ELEMENTS && DTYPE_BLOCK_LAYOUTS[.FQ2P5].bytes == quant.FITQ_FQ2P5_TILE_BYTES)
#assert(DTYPE_BLOCK_LAYOUTS[.FQ3].elements == quant.FITQ_TILE_ELEMENTS && DTYPE_BLOCK_LAYOUTS[.FQ3].bytes == quant.FITQ_FQ3_TILE_BYTES)

@(rodata)
DTYPE_BLOCKS := DTYPE_BLOCK_LAYOUTS

// Returns the short, stable name used in diagnostics and serialized metadata.
dtype_name :: proc(dtype: DType) -> string {
	switch dtype {
	case .F32:
		return "F32"
	case .F16:
		return "F16"
	case .BF16:
		return "BF16"
	case .Q8_0:
		return "Q8_0"
	case .Q4_0:
		return "Q4_0"
	case .Q4_1:
		return "Q4_1"
	case .Q5_0:
		return "Q5_0"
	case .Q5_1:
		return "Q5_1"
	case .Q8_1:
		return "Q8_1"
	case .Q2_K:
		return "Q2_K"
	case .Q3_K:
		return "Q3_K"
	case .Q4_K:
		return "Q4_K"
	case .Q5_K:
		return "Q5_K"
	case .Q6_K:
		return "Q6_K"
	case .Q8_K:
		return "Q8_K"
	case .IQ4_XS:
		return "IQ4_XS"
	case .IQ4_NL:
		return "IQ4_NL"
	case .IQ2_XXS:
		return "IQ2_XXS"
	case .IQ2_XS:
		return "IQ2_XS"
	case .IQ2_S:
		return "IQ2_S"
	case .IQ3_XXS:
		return "IQ3_XXS"
	case .IQ3_S:
		return "IQ3_S"
	case .IQ1_S:
		return "IQ1_S"
	case .IQ1_M:
		return "IQ1_M"
	case .I32:
		return "I32"
	case .U32:
		return "U32"
	case .TQ1_0:
		return "TQ1_0"
	case .TQ2_0:
		return "TQ2_0"
	case .MXFP4:
		return "MXFP4"
	case .NVFP4:
		return "NVFP4"
	case .Q1_0:
		return "Q1_0"
	case .Q2_0:
		return "Q2_0"
	case .F8_E4M3:
		return "F8_E4M3"
	case .PTQ1_0:
		return "PTQ1_0"
	case .PTQ1_S:
		return "PTQ1_S"
	case .FQ0P5:
		return "FQ0P5"
	case .FQ0P75:
		return "FQ0P75"
	case .FQ1:
		return "FQ1"
	case .FQ1P25:
		return "FQ1P25"
	case .FQ1P5:
		return "FQ1P5"
	case .FQ1P75:
		return "FQ1P75"
	case .FQ2:
		return "FQ2"
	case .FQ2P5:
		return "FQ2P5"
	case .FQ3:
		return "FQ3"
	case .FQ3P5:
		return "FQ3P5"
	case .FQ4:
		return "FQ4"
	case .FQ4P5:
		return "FQ4P5"
	case .FQ5:
		return "FQ5"
	case .FQ5P5:
		return "FQ5P5"
	case .FQ6:
		return "FQ6"
	}
	return "unknown"
}

// dtype_fitq_code maps a FITQ 2.0 DType to its `quant.Fitq_Code`.
dtype_fitq_code :: proc "contextless" (dtype: DType) -> (quant.Fitq_Code, bool) {
	#partial switch dtype {
	case .FQ0P5:  return .FQ0P5, true
	case .FQ0P75: return .FQ0P75, true
	case .FQ1:    return .FQ1, true
	case .FQ1P25: return .FQ1P25, true
	case .FQ1P5:  return .FQ1P5, true
	case .FQ1P75: return .FQ1P75, true
	case .FQ2:    return .FQ2, true
	case .FQ2P5:  return .FQ2P5, true
	case .FQ3:    return .FQ3, true
	case .FQ3P5:  return .FQ3P5, true
	case .FQ4:    return .FQ4, true
	case .FQ4P5:  return .FQ4P5, true
	case .FQ5:    return .FQ5, true
	case .FQ5P5:  return .FQ5P5, true
	case .FQ6:    return .FQ6, true
	}
	return .FQ0P5, false
}

// dtype_is_fitq reports whether `dtype` is a FITQ 2.0 packed-tile format.
dtype_is_fitq :: proc "contextless" (dtype: DType) -> bool {
	_, ok := dtype_fitq_code(dtype)
	return ok
}

// Returns the block layout of `dtype`.
dtype_block :: proc(dtype: DType) -> DType_Block {
	return DTYPE_BLOCKS[dtype]
}

// Returns how many elements one block of `dtype` holds.
dtype_block_elements :: proc(dtype: DType) -> int {
	return DTYPE_BLOCKS[dtype].elements
}

// Returns how many bytes one block of `dtype` occupies.
dtype_block_bytes :: proc(dtype: DType) -> int {
	return DTYPE_BLOCKS[dtype].bytes
}

// Reports whether `dtype` packs more than one element per block.
dtype_is_quantized :: proc(dtype: DType) -> bool {
	return DTYPE_BLOCKS[dtype].elements > 1
}

// Returns the size of one element in bytes. The second result is false for
// quantized types, whose elements have no independent byte size.
dtype_element_bytes :: proc(dtype: DType) -> (bytes: int, ok: bool) {
	block := DTYPE_BLOCKS[dtype]
	if block.elements != 1 {
		return 0, false
	}
	return block.bytes, true
}

// Returns the number of whole blocks needed for `element_count` elements.
dtype_block_count :: proc(dtype: DType, element_count: int) -> int {
	ensure(element_count >= 0, "element_count must be non-negative")
	return (element_count + dtype_block_elements(dtype) - 1) / dtype_block_elements(dtype)
}

// Returns the exact byte size of `element_count` elements. Panics when the
// count is not a whole number of blocks, because such a tensor cannot be
// stored without silent padding.
dtype_byte_size :: proc(dtype: DType, element_count: int) -> int {
	block := DTYPE_BLOCKS[dtype]
	ensure(element_count >= 0, "element_count must be non-negative")
	ensure(
		element_count % block.elements == 0,
		"element count must be a whole number of blocks for this dtype",
	)
	return (element_count / block.elements) * block.bytes
}

// Returns the byte size of `element_count` elements rounded up to whole blocks.
dtype_padded_byte_size :: proc(dtype: DType, element_count: int) -> int {
	return dtype_block_count(dtype, element_count) * dtype_block_bytes(dtype)
}
