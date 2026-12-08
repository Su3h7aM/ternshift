package cpu

import "core:slice"
import "../quant"
import "../tensor"

// A weight matrix stored row-major in its native GGML layout.
//
// `data` holds `rows * dtype_byte_size(dtype, cols)` little-endian bytes, i.e.
// exactly the byte range of a GGUF tensor payload, so the loader can point it
// straight at the mmap. The base address must satisfy the natural alignment of
// the element type for F32/F16/BF16 (4/2/2 bytes); quantized blocks are packed
// and may be byte-aligned.
Mat_Weight :: struct {
	data:  []u8,
	dtype: tensor.DType,
	rows:  int,
	cols:  int,
}

// Number of output rows a single work tile computes. Two rows share one loaded
// activation block, which keeps the quantized input hot in L1 while still
// giving the pool thousands of independent tiles at real model sizes.
@(private)
MAT_ROWS_PER_TILE :: 2

// Which activation format a weight type consumes.
@(private)
Activation_Kind :: enum u8 {
	None,
	Q8_0,
	Q8_K,
}

@(private)
activation_kind :: proc(dtype: tensor.DType) -> Activation_Kind {
	switch dtype {
	case .F32, .F16, .BF16:
		return .None
	case .Q8_0, .IQ4_NL:
		return .Q8_0
	case .Q4_K, .Q5_K, .Q6_K, .IQ4_XS:
		return .Q8_K
	case .Q8_K, .I32, .U32:
		panic("cpu: unsupported weight dtype")
	}
	return .None
}

@(private)
weight_row_bytes :: proc(weight: Mat_Weight) -> int {
	return tensor.dtype_byte_size(weight.dtype, weight.cols)
}

@(private)
validate_weight :: proc(weight: Mat_Weight) {
	ensure(weight.rows >= 0, "weight rows must be non-negative")
	ensure(weight.cols >= 0, "weight cols must be non-negative")
	assert(
		len(weight.data) >= weight.rows*weight_row_bytes(weight),
		"weight payload is shorter than rows * row_bytes",
	)
	align := tensor.dtype_block_elements(weight.dtype) == 1 ? tensor.dtype_block_bytes(weight.dtype) : 1
	assert(
		uintptr(raw_data(weight.data)) % uintptr(align) == 0,
		"weight base address is not naturally aligned for its dtype",
	)
}

// Dot product of one weight row against the matching activation encoding.
@(private)
row_dot :: proc(
	weight: Mat_Weight,
	row_bytes: int,
	row: int,
	act: []f32,
	q8_k: []quant.Block_Q8_K,
	q8_0: []quant.Block_Q8_0,
) -> f32 {
	offset := row*row_bytes
	data := weight.data[offset:offset+row_bytes]
	switch weight.dtype {
	case .F32:
		weights := slice.reinterpret([]f32, data)
		return quant.vec_dot_f32(weights, act)
	case .F16:
		weights := slice.reinterpret([]u16, data)
		return quant.vec_dot_f16_f32(weights, act)
	case .BF16:
		weights := slice.reinterpret([]u16, data)
		return quant.vec_dot_bf16_f32(weights, act)
	case .Q8_0:
		blocks := slice.reinterpret([]quant.Block_Q8_0, data)
		return dot_q8_0_q8_0(blocks, q8_0)
	case .Q4_K:
		blocks := slice.reinterpret([]quant.Block_Q4_K, data)
		return dot_q4_k_q8_k(blocks, q8_k)
	case .Q5_K:
		blocks := slice.reinterpret([]quant.Block_Q5_K, data)
		return dot_q5_k_q8_k(blocks, q8_k)
	case .Q6_K:
		blocks := slice.reinterpret([]quant.Block_Q6_K, data)
		return dot_q6_k_q8_k(blocks, q8_k)
	case .IQ4_XS:
		blocks := slice.reinterpret([]quant.Block_IQ4_XS, data)
		return dot_iq4_xs_q8_k(blocks, q8_k)
	case .IQ4_NL:
		blocks := slice.reinterpret([]quant.Block_IQ4_NL, data)
		return dot_iq4_nl_q8_0(blocks, q8_0)
	case .Q8_K, .I32, .U32:
		panic("cpu: unsupported weight dtype")
	}
	return 0
}

// Shared matmul state. One tile index maps to (activation row, output-row tile),
// so tiles are independent and every destination element is written once.
@(private)
Mat_Mul_Job :: struct {
	dst:           []f32,
	x:             []f32,
	weight:        Mat_Weight,
	q8_k:          []quant.Block_Q8_K,
	q8_0:          []quant.Block_Q8_0,
	cols:          int,
	row_bytes:     int,
	blocks_k:      int,
	blocks_q8_0:   int,
	tiles_per_row: int,
}

@(private)
mat_mul_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Mat_Mul_Job)(user_data)
	rows := job.weight.rows
	cols := job.cols
	for tile in start..<end {
		m := tile/job.tiles_per_row
		n0 := (tile%job.tiles_per_row)*MAT_ROWS_PER_TILE
		n1 := min(n0+MAT_ROWS_PER_TILE, rows)
		act := job.x[m*cols:(m+1)*cols]
		q8_k := job.q8_k[m*job.blocks_k:(m+1)*job.blocks_k]
		q8_0 := job.q8_0[m*job.blocks_q8_0:(m+1)*job.blocks_q8_0]
		base := m*rows
		for n in n0..<n1 {
			job.dst[base+n] = row_dot(job.weight, job.row_bytes, n, act, q8_k, q8_0)
		}
	}
}

@(private)
Quantize_Job :: struct {
	x:          []f32,
	q8_k:       []quant.Block_Q8_K,
	q8_0:       []quant.Block_Q8_0,
	cols:       int,
	blocks_k:   int,
	blocks_q8_0: int,
	kind:       Activation_Kind,
}

@(private)
quantize_rows_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Quantize_Job)(user_data)
	for row in start..<end {
		src := job.x[row*job.cols:(row+1)*job.cols]
		switch job.kind {
		case .Q8_K:
			dst := job.q8_k[row*job.blocks_k:(row+1)*job.blocks_k]
			quant.quantize_row_q8_k(src, dst)
		case .Q8_0:
			dst := job.q8_0[row*job.blocks_q8_0:(row+1)*job.blocks_q8_0]
			quant.quantize_row_q8_0(src, dst)
		case .None:
			return
		}
	}
}

// Quantizes `rows` activation rows into the scratch buffers for `kind`. A single
// row runs inline; prefill batches spread the rows over the pool.
@(private)
quantize_activations :: proc(
	job: ^Quantize_Job,
	pool: ^tensor.Thread_Pool,
	rows: int,
) {
	if rows <= 0 || job.kind == .None {
		return
	}
	if rows == 1 || pool == nil {
		quantize_rows_body(0, rows, 0, rawptr(job))
		return
	}
	tensor.parallel_for(pool, rows, rawptr(job), quantize_rows_body)
}

// Multiplies `weight` by `n_tokens` row-major activation rows stacked in `x`
// (`x[t*cols + k]`) and writes `dst[t*rows + n]`.
//
// The activation rows are quantized once per call into `scratch`, then every
// output-row tile is computed by a pool worker; a tile streams the weight rows
// and reuses the quantized input from cache. Allocates nothing.
//
// `scratch` must be initialized with max_cols >= weight.cols and max_rows >=
// n_tokens. A nil pool runs everything on the calling thread.
mat_mul :: proc(
	dst: []f32,
	weight: Mat_Weight,
	x: []f32,
	n_tokens: int,
	scratch: ^Scratch,
	pool: ^tensor.Thread_Pool = nil,
) {
	validate_weight(weight)
	assert(scratch != nil, "scratch must not be nil")
	assert(n_tokens >= 0, "n_tokens must be non-negative")
	if n_tokens == 0 || weight.rows == 0 || weight.cols == 0 {
		return
	}
	cols := weight.cols
	assert(len(dst) >= n_tokens*weight.rows, "dst is too small")
	assert(len(x) >= n_tokens*cols, "x is too small")
	assert(scratch.max_cols >= cols, "scratch was sized for fewer columns")
	assert(scratch.max_rows >= n_tokens, "scratch was sized for fewer rows")

	blocks_k := tensor.dtype_block_count(.Q8_K, cols)
	blocks_q8_0 := tensor.dtype_block_count(.Q8_0, cols)
	kind := activation_kind(weight.dtype)

	if kind != .None {
		assert(blocks_k*n_tokens <= len(scratch.q8_k), "scratch Q8_K buffer is too small")
		assert(
			blocks_q8_0*n_tokens <= len(scratch.q8_0),
			"scratch Q8_0 buffer is too small",
		)
	}

	qjob := Quantize_Job {
		x          = x,
		q8_k       = scratch.q8_k,
		q8_0       = scratch.q8_0,
		cols       = cols,
		blocks_k   = blocks_k,
		blocks_q8_0 = blocks_q8_0,
		kind       = kind,
	}
	quantize_activations(&qjob, pool, n_tokens)

	tiles_per_row := (weight.rows + MAT_ROWS_PER_TILE - 1)/MAT_ROWS_PER_TILE
	job := Mat_Mul_Job {
		dst           = dst,
		x             = x,
		weight        = weight,
		q8_k          = scratch.q8_k,
		q8_0          = scratch.q8_0,
		cols          = cols,
		row_bytes     = weight_row_bytes(weight),
		blocks_k      = blocks_k,
		blocks_q8_0   = blocks_q8_0,
		tiles_per_row = tiles_per_row,
	}
	tensor.parallel_for(pool, n_tokens*tiles_per_row, rawptr(&job), mat_mul_body)
}

// Quantized matrix-vector product: `dst[n] = dot(weight_row[n], x)`.
//
// Equivalent to mat_mul with one token, with the activation vector quantized
// exactly once. Allocates nothing.
mat_vec :: proc(
	dst: []f32,
	weight: Mat_Weight,
	x: []f32,
	scratch: ^Scratch,
	pool: ^tensor.Thread_Pool = nil,
) {
	assert(len(dst) >= weight.rows, "dst is too small")
	assert(len(x) >= weight.cols, "x is too short")
	mat_mul(dst, weight, x, 1, scratch, pool)
}

@(private)
Mat_Pair_Job :: struct {
	dst_a:         []f32,
	dst_b:         []f32,
	x:             []f32,
	weight_a:      Mat_Weight,
	weight_b:      Mat_Weight,
	q8_k:          []quant.Block_Q8_K,
	q8_0:          []quant.Block_Q8_0,
	cols:          int,
	row_bytes_a: int,
	row_bytes_b: int,
}

@(private)
mat_pair_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Mat_Pair_Job)(user_data)
	rows := job.weight_a.rows
	act := job.x[:job.cols]
	for tile in start..<end {
		n0 := tile*MAT_ROWS_PER_TILE
		n1 := min(n0+MAT_ROWS_PER_TILE, rows)
		for n in n0..<n1 {
			job.dst_a[n] = row_dot(job.weight_a, job.row_bytes_a, n, act, job.q8_k, job.q8_0)
			job.dst_b[n] = row_dot(job.weight_b, job.row_bytes_b, n, act, job.q8_k, job.q8_0)
		}
	}
}

// Fused pair of matrix-vector products against the same activation vector:
// `dst_a = weight_a @ x`, `dst_b = weight_b @ x`, with the input quantized once.
//
// This is the LFM3 FFN gate/up shape: both projections share the same input, so
// quantizing it once and running the two row dots back to back halves the
// quantization work and keeps the activation block hot. Both weights must have
// the same shape. Allocates nothing.
mat_vec_pair :: proc(
	dst_a, dst_b: []f32,
	weight_a, weight_b: Mat_Weight,
	x: []f32,
	scratch: ^Scratch,
	pool: ^tensor.Thread_Pool = nil,
) {
	validate_weight(weight_a)
	validate_weight(weight_b)
	assert(scratch != nil, "scratch must not be nil")
	assert(
		weight_a.rows == weight_b.rows && weight_a.cols == weight_b.cols,
		"paired weights must have the same shape",
	)
	if weight_a.rows == 0 || weight_a.cols == 0 {
		return
	}
	cols := weight_a.cols
	assert(len(dst_a) >= weight_a.rows, "dst_a is too small")
	assert(len(dst_b) >= weight_b.rows, "dst_b is too small")
	assert(len(x) >= cols, "x is too short")
	assert(scratch.max_cols >= cols, "scratch was sized for fewer columns")
	assert(scratch.max_rows >= 1, "scratch must have at least one row")

	kind_a := activation_kind(weight_a.dtype)
	kind_b := activation_kind(weight_b.dtype)
	blocks_k := tensor.dtype_block_count(.Q8_K, cols)
	blocks_q8_0 := tensor.dtype_block_count(.Q8_0, cols)
	need_k := kind_a == .Q8_K || kind_b == .Q8_K
	need_q8_0 := kind_a == .Q8_0 || kind_b == .Q8_0

	if need_k {
		assert(blocks_k <= len(scratch.q8_k), "scratch Q8_K buffer is too small")
		quant.quantize_row_q8_k(x[:cols], scratch.q8_k[:blocks_k])
	}
	if need_q8_0 {
		assert(blocks_q8_0 <= len(scratch.q8_0), "scratch Q8_0 buffer is too small")
		quant.quantize_row_q8_0(x[:cols], scratch.q8_0[:blocks_q8_0])
	}

	tiles_per_row := (weight_a.rows + MAT_ROWS_PER_TILE - 1)/MAT_ROWS_PER_TILE
	job := Mat_Pair_Job {
		dst_a         = dst_a,
		dst_b         = dst_b,
		x             = x,
		weight_a      = weight_a,
		weight_b      = weight_b,
		q8_k          = scratch.q8_k[:blocks_k],
		q8_0          = scratch.q8_0[:blocks_q8_0],
		cols          = cols,
		row_bytes_a = weight_row_bytes(weight_a),
		row_bytes_b = weight_row_bytes(weight_b),
	}
	tensor.parallel_for(pool, tiles_per_row, rawptr(&job), mat_pair_body)
}

// Dequantizes one row of a weight matrix into `dst[:cols]`, the embedding-table
// lookup used for token ids. Handles every weight dtype the matmul kernels
// accept. Allocates nothing.
embed_row :: proc(
	weight_bytes: []u8,
	dtype: tensor.DType,
	row_idx, cols: int,
	dst: []f32,
) {
	ensure(row_idx >= 0, "row_idx must be non-negative")
	ensure(cols >= 0, "cols must be non-negative")
	assert(len(dst) >= cols, "dst is too small for cols")
	if cols == 0 {
		return
	}
	row_bytes := tensor.dtype_byte_size(dtype, cols)
	offset := row_idx*row_bytes
	assert(
		offset + row_bytes <= len(weight_bytes),
		"embedding row is outside the weight payload",
	)
	data := weight_bytes[offset:offset+row_bytes]

	switch dtype {
	case .F32:
		source := slice.reinterpret([]f32, data)
		copy(dst[:cols], source)
	case .F16:
		source := slice.reinterpret([]u16, data)
		quant.dequantize_row_f16(source, dst[:cols])
	case .BF16:
		source := slice.reinterpret([]u16, data)
		quant.dequantize_row_bf16(source, dst[:cols])
	case .Q8_0:
		blocks := slice.reinterpret([]quant.Block_Q8_0, data)
		for block, i in blocks {
			values := quant.dequantize_q8_0(block)
			copy(dst[i*quant.QK8_0:], values[:])
		}
	case .Q4_K:
		blocks := slice.reinterpret([]quant.Block_Q4_K, data)
		for block, i in blocks {
			values := quant.dequantize_q4_k(block)
			copy(dst[i*quant.QK_K:], values[:])
		}
	case .Q5_K:
		blocks := slice.reinterpret([]quant.Block_Q5_K, data)
		for block, i in blocks {
			values := quant.dequantize_q5_k(block)
			copy(dst[i*quant.QK_K:], values[:])
		}
	case .Q6_K:
		blocks := slice.reinterpret([]quant.Block_Q6_K, data)
		for block, i in blocks {
			values := quant.dequantize_q6_k(block)
			copy(dst[i*quant.QK_K:], values[:])
		}
	case .IQ4_XS:
		blocks := slice.reinterpret([]quant.Block_IQ4_XS, data)
		for block, i in blocks {
			values := quant.dequantize_iq4_xs(block)
			copy(dst[i*quant.QK_K:], values[:])
		}
	case .IQ4_NL:
		blocks := slice.reinterpret([]quant.Block_IQ4_NL, data)
		for block, i in blocks {
			values := quant.dequantize_iq4_nl(block)
			copy(dst[i*quant.QK4_NL:], values[:])
		}
	case .Q8_K, .I32, .U32:
		panic("cpu: unsupported embedding dtype")
	}
}
