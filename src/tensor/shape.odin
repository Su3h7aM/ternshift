package tensor

// Maximum rank a Shape can describe. Four covers the ranks used by transformer
// weights (vector, matrix, expert stack, batch) without storing rank data on
// the heap.
MAX_DIMS :: 4

// Row-major tensor shape. A rank-0 Shape is a scalar with one element.
Shape :: struct {
	dims:  [MAX_DIMS]int,
	ndims: int,
}

// Builds a Shape from up to MAX_DIMS non-negative dimensions.
shape_of :: proc(dims: ..int) -> Shape {
	ensure(len(dims) <= MAX_DIMS, "Shape supports at most MAX_DIMS dimensions")
	shape := Shape {
		ndims = len(dims),
	}
	for dim, axis in dims {
		ensure(dim >= 0, "Shape dimensions must be non-negative")
		shape.dims[axis] = dim
	}
	return shape
}

// Returns the total number of elements a Shape addresses. A rank-0 Shape holds
// one element; any zero dimension makes the Shape empty.
shape_element_count :: proc(shape: Shape) -> int {
	ensure(shape.ndims >= 0 && shape.ndims <= MAX_DIMS, "Shape rank out of range")
	if shape.ndims == 0 {
		return 1
	}
	count := 1
	for axis in 0 ..< shape.ndims {
		count *= shape.dims[axis]
	}
	return count
}

// Strides in elements, row-major, innermost dimension first.
Shape_Strides :: struct {
	values: [MAX_DIMS]int,
	ndims:  int,
}

// Returns row-major (C order) element strides for `shape`.
shape_strides :: proc(shape: Shape) -> Shape_Strides {
	ensure(shape.ndims >= 0 && shape.ndims <= MAX_DIMS, "Shape rank out of range")
	strides := Shape_Strides {
		ndims = shape.ndims,
	}
	stride := 1
	for axis := shape.ndims - 1; axis >= 0; axis -= 1 {
		strides.values[axis] = stride
		stride *= shape.dims[axis]
	}
	return strides
}

// Returns the row-major element stride of one axis.
shape_stride :: proc(shape: Shape, axis: int) -> int {
	ensure(axis >= 0 && axis < shape.ndims, "axis out of range")
	stride := 1
	for inner := axis + 1; inner < shape.ndims; inner += 1 {
		stride *= shape.dims[inner]
	}
	return stride
}

// A tensor as stored: element type, shape, and the tier holding its bytes.
Tensor_Desc :: struct {
	dtype:       DType,
	shape:       Shape,
	tier:        Tier,
	byte_offset: int,
}

// Returns the element count of `tensor`.
tensor_element_count :: proc(tensor: Tensor_Desc) -> int {
	return shape_element_count(tensor.shape)
}

// Returns the byte span of `tensor`, excluding any preceding offset.
tensor_byte_size :: proc(tensor: Tensor_Desc) -> int {
	return dtype_byte_size(tensor.dtype, tensor_element_count(tensor))
}
