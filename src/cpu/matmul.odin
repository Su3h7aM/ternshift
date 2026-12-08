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

// Output rows a single work tile computes. Four rows share one loaded
// activation block, which is what keeps the quantized input in L1 and gives the
// pool four independent accumulator chains per block instead of one.
@(private)
MAT_ROWS_PER_TILE :: 4

// Activation rows a single work tile computes. Prefill tiles sweep eight tokens
// per weight pass, so each weight block is unpacked once and reused across the
// whole group; decode uses one. This is the widest group that still fits one
// accumulator per token in the YMM register file.
@(private)
MAT_TOKENS_PER_TILE :: 8

// Waking every helper costs a semaphore post and a wait, a few microseconds of
// handshake. Below this much streamed weight data that handshake is a
// significant fraction of the scan (measured crossover on an 8-thread Zen 3 is
// between 147 KiB and 288 KiB of Q4_K), so the pool is skipped and the calling
// thread does the whole matrix.
@(private)
MIN_PARALLEL_BYTES :: 1 << 18

// Which activation format a weight type consumes.
@(private)
Activation_Kind :: enum u8 {
	None,
	Q8_0,
	Q8_K,
}

// Why a matrix product could not run. Callers get this instead of an abort.
Matmul_Error :: enum u8 {
	None,
	Unsupported_Dtype,
}

@(private)
activation_kind :: proc(dtype: tensor.DType) -> (Activation_Kind, Matmul_Error) {
	switch dtype {
	case .F32, .F16, .BF16:
		return .None, .None
	case .Q8_0, .IQ4_NL:
		return .Q8_0, .None
	case .Q4_K, .Q5_K, .Q6_K, .IQ4_XS:
		return .Q8_K, .None
	case .Q8_K, .I32, .U32:
		return .None, .Unsupported_Dtype
	}
	return .None, .None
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

// Start offset of the four weight rows of the tile that begins at `n0`. Rows
// past the end repeat the last real row: the arithmetic stays valid and nothing
// is read outside the payload, and the caller only stores the rows that exist.
@(private)
row_group_offsets :: proc(rows, row_bytes, n0: int) -> [4]int {
	return {
		min(n0+0, rows-1)*row_bytes,
		min(n0+1, rows-1)*row_bytes,
		min(n0+2, rows-1)*row_bytes,
		min(n0+3, rows-1)*row_bytes,
	}
}

// Computes weight rows `n0 .. n0+4` against one activation row into `out[0..4]`.
//
// With the AVX2 target features available this is a single four-row tile
// kernel; otherwise it falls back to four portable row dots.
@(private)
dot_row_group :: proc(
	weight: Mat_Weight,
	row_bytes: int,
	n0: int,
	act: []f32,
	q8_k: []quant.Block_Q8_K,
	q8_0: []quant.Block_Q8_0,
	out: ^[4]f32,
) {
	rows := weight.rows

	when AVX2_KERNELS {
		offs := row_group_offsets(rows, row_bytes, n0)
		base := raw_data(weight.data)
		switch weight.dtype {
		case .F32:
			dot_f32_avx2(
				[4][^]f32{cast([^]f32)(base[offs[0]:]), cast([^]f32)(base[offs[1]:]), cast([^]f32)(base[offs[2]:]), cast([^]f32)(base[offs[3]:])},
				weight.cols,
				[1][^]f32{raw_data(act)},
				&out[0],
			)
			return
		case .F16:
			dot_f16_avx2(
				[4][^]u16{cast([^]u16)(base[offs[0]:]), cast([^]u16)(base[offs[1]:]), cast([^]u16)(base[offs[2]:]), cast([^]u16)(base[offs[3]:])},
				weight.cols,
				[1][^]f32{raw_data(act)},
				&out[0],
			)
			return
		case .BF16:
			dot_bf16_avx2(
				[4][^]u16{cast([^]u16)(base[offs[0]:]), cast([^]u16)(base[offs[1]:]), cast([^]u16)(base[offs[2]:]), cast([^]u16)(base[offs[3]:])},
				weight.cols,
				[1][^]f32{raw_data(act)},
				&out[0],
			)
			return
		case .Q8_0:
			dot_q8_0_avx2(
				[4][^]quant.Block_Q8_0 {
					cast([^]quant.Block_Q8_0)(base[offs[0]:]),
					cast([^]quant.Block_Q8_0)(base[offs[1]:]),
					cast([^]quant.Block_Q8_0)(base[offs[2]:]),
					cast([^]quant.Block_Q8_0)(base[offs[3]:]),
				},
				len(q8_0),
				[1][^]quant.Block_Q8_0{raw_data(q8_0)},
				&out[0],
			)
			return
		case .Q4_K:
			dot_q4_k_avx2(
				[4][^]quant.Block_Q4_K {
					cast([^]quant.Block_Q4_K)(base[offs[0]:]),
					cast([^]quant.Block_Q4_K)(base[offs[1]:]),
					cast([^]quant.Block_Q4_K)(base[offs[2]:]),
					cast([^]quant.Block_Q4_K)(base[offs[3]:]),
				},
				len(q8_k),
				[1][^]quant.Block_Q8_K{raw_data(q8_k)},
				&out[0],
			)
			return
		case .Q5_K:
			dot_q5_k_avx2(
				[4][^]quant.Block_Q5_K {
					cast([^]quant.Block_Q5_K)(base[offs[0]:]),
					cast([^]quant.Block_Q5_K)(base[offs[1]:]),
					cast([^]quant.Block_Q5_K)(base[offs[2]:]),
					cast([^]quant.Block_Q5_K)(base[offs[3]:]),
				},
				len(q8_k),
				[1][^]quant.Block_Q8_K{raw_data(q8_k)},
				&out[0],
			)
			return
		case .Q6_K:
			dot_q6_k_avx2(
				[4][^]quant.Block_Q6_K {
					cast([^]quant.Block_Q6_K)(base[offs[0]:]),
					cast([^]quant.Block_Q6_K)(base[offs[1]:]),
					cast([^]quant.Block_Q6_K)(base[offs[2]:]),
					cast([^]quant.Block_Q6_K)(base[offs[3]:]),
				},
				len(q8_k),
				[1][^]quant.Block_Q8_K{raw_data(q8_k)},
				&out[0],
			)
			return
		case .IQ4_XS:
			dot_iq4_xs_avx2(
				[4][^]quant.Block_IQ4_XS {
					cast([^]quant.Block_IQ4_XS)(base[offs[0]:]),
					cast([^]quant.Block_IQ4_XS)(base[offs[1]:]),
					cast([^]quant.Block_IQ4_XS)(base[offs[2]:]),
					cast([^]quant.Block_IQ4_XS)(base[offs[3]:]),
				},
				len(q8_k),
				[1][^]quant.Block_Q8_K{raw_data(q8_k)},
				&out[0],
			)
			return
		case .IQ4_NL:
			dot_iq4_nl_avx2(
				[4][^]quant.Block_IQ4_NL {
					cast([^]quant.Block_IQ4_NL)(base[offs[0]:]),
					cast([^]quant.Block_IQ4_NL)(base[offs[1]:]),
					cast([^]quant.Block_IQ4_NL)(base[offs[2]:]),
					cast([^]quant.Block_IQ4_NL)(base[offs[3]:]),
				},
				len(q8_0),
				[1][^]quant.Block_Q8_0{raw_data(q8_0)},
				&out[0],
			)
			return
		case .Q8_K, .I32, .U32:
			panic("cpu: unsupported weight dtype")
		}
	}

	for r in 0..<4 {
		out[r] = row_dot(weight, row_bytes, min(n0+r, rows-1), act, q8_k, q8_0)
	}
}

// Same as dot_row_group, but for eight activation rows at once. Rows past the
// end of the activation batch repeat the last real one, which is how an odd
// token count is padded; the caller only stores the lanes that exist.
@(private)
dot_row_group_x8 :: proc(
	weight: Mat_Weight,
	row_bytes: int,
	n0: int,
	acts: [8][]f32,
	q8_k: [8][]quant.Block_Q8_K,
	q8_0: [8][]quant.Block_Q8_0,
	out: ^[4][8]f32,
) {
	rows := weight.rows

	when AVX2_KERNELS {
		offs := row_group_offsets(rows, row_bytes, n0)
		base := raw_data(weight.data)
		switch weight.dtype {
		case .F32:
			dot_f32_avx2(
				[4][^]f32{cast([^]f32)(base[offs[0]:]), cast([^]f32)(base[offs[1]:]), cast([^]f32)(base[offs[2]:]), cast([^]f32)(base[offs[3]:])},
				weight.cols,
				[8][^]f32{raw_data(acts[0]), raw_data(acts[1]), raw_data(acts[2]), raw_data(acts[3]), raw_data(acts[4]), raw_data(acts[5]), raw_data(acts[6]), raw_data(acts[7])},
				&out[0][0],
			)
			return
		case .F16:
			dot_f16_avx2(
				[4][^]u16{cast([^]u16)(base[offs[0]:]), cast([^]u16)(base[offs[1]:]), cast([^]u16)(base[offs[2]:]), cast([^]u16)(base[offs[3]:])},
				weight.cols,
				[8][^]f32{raw_data(acts[0]), raw_data(acts[1]), raw_data(acts[2]), raw_data(acts[3]), raw_data(acts[4]), raw_data(acts[5]), raw_data(acts[6]), raw_data(acts[7])},
				&out[0][0],
			)
			return
		case .BF16:
			dot_bf16_avx2(
				[4][^]u16{cast([^]u16)(base[offs[0]:]), cast([^]u16)(base[offs[1]:]), cast([^]u16)(base[offs[2]:]), cast([^]u16)(base[offs[3]:])},
				weight.cols,
				[8][^]f32{raw_data(acts[0]), raw_data(acts[1]), raw_data(acts[2]), raw_data(acts[3]), raw_data(acts[4]), raw_data(acts[5]), raw_data(acts[6]), raw_data(acts[7])},
				&out[0][0],
			)
			return
		case .Q8_0:
			dot_q8_0_avx2(
				[4][^]quant.Block_Q8_0 {
					cast([^]quant.Block_Q8_0)(base[offs[0]:]),
					cast([^]quant.Block_Q8_0)(base[offs[1]:]),
					cast([^]quant.Block_Q8_0)(base[offs[2]:]),
					cast([^]quant.Block_Q8_0)(base[offs[3]:]),
				},
				len(q8_0[0]),
				[8][^]quant.Block_Q8_0{raw_data(q8_0[0]), raw_data(q8_0[1]), raw_data(q8_0[2]), raw_data(q8_0[3]), raw_data(q8_0[4]), raw_data(q8_0[5]), raw_data(q8_0[6]), raw_data(q8_0[7])},
				&out[0][0],
			)
			return
		case .Q4_K:
			dot_q4_k_avx2(
				[4][^]quant.Block_Q4_K {
					cast([^]quant.Block_Q4_K)(base[offs[0]:]),
					cast([^]quant.Block_Q4_K)(base[offs[1]:]),
					cast([^]quant.Block_Q4_K)(base[offs[2]:]),
					cast([^]quant.Block_Q4_K)(base[offs[3]:]),
				},
				len(q8_k[0]),
				[8][^]quant.Block_Q8_K{raw_data(q8_k[0]), raw_data(q8_k[1]), raw_data(q8_k[2]), raw_data(q8_k[3]), raw_data(q8_k[4]), raw_data(q8_k[5]), raw_data(q8_k[6]), raw_data(q8_k[7])},
				&out[0][0],
			)
			return
		case .Q5_K:
			dot_q5_k_avx2(
				[4][^]quant.Block_Q5_K {
					cast([^]quant.Block_Q5_K)(base[offs[0]:]),
					cast([^]quant.Block_Q5_K)(base[offs[1]:]),
					cast([^]quant.Block_Q5_K)(base[offs[2]:]),
					cast([^]quant.Block_Q5_K)(base[offs[3]:]),
				},
				len(q8_k[0]),
				[8][^]quant.Block_Q8_K{raw_data(q8_k[0]), raw_data(q8_k[1]), raw_data(q8_k[2]), raw_data(q8_k[3]), raw_data(q8_k[4]), raw_data(q8_k[5]), raw_data(q8_k[6]), raw_data(q8_k[7])},
				&out[0][0],
			)
			return
		case .Q6_K:
			dot_q6_k_avx2(
				[4][^]quant.Block_Q6_K {
					cast([^]quant.Block_Q6_K)(base[offs[0]:]),
					cast([^]quant.Block_Q6_K)(base[offs[1]:]),
					cast([^]quant.Block_Q6_K)(base[offs[2]:]),
					cast([^]quant.Block_Q6_K)(base[offs[3]:]),
				},
				len(q8_k[0]),
				[8][^]quant.Block_Q8_K{raw_data(q8_k[0]), raw_data(q8_k[1]), raw_data(q8_k[2]), raw_data(q8_k[3]), raw_data(q8_k[4]), raw_data(q8_k[5]), raw_data(q8_k[6]), raw_data(q8_k[7])},
				&out[0][0],
			)
			return
		case .IQ4_XS:
			dot_iq4_xs_avx2(
				[4][^]quant.Block_IQ4_XS {
					cast([^]quant.Block_IQ4_XS)(base[offs[0]:]),
					cast([^]quant.Block_IQ4_XS)(base[offs[1]:]),
					cast([^]quant.Block_IQ4_XS)(base[offs[2]:]),
					cast([^]quant.Block_IQ4_XS)(base[offs[3]:]),
				},
				len(q8_k[0]),
				[8][^]quant.Block_Q8_K{raw_data(q8_k[0]), raw_data(q8_k[1]), raw_data(q8_k[2]), raw_data(q8_k[3]), raw_data(q8_k[4]), raw_data(q8_k[5]), raw_data(q8_k[6]), raw_data(q8_k[7])},
				&out[0][0],
			)
			return
		case .IQ4_NL:
			dot_iq4_nl_avx2(
				[4][^]quant.Block_IQ4_NL {
					cast([^]quant.Block_IQ4_NL)(base[offs[0]:]),
					cast([^]quant.Block_IQ4_NL)(base[offs[1]:]),
					cast([^]quant.Block_IQ4_NL)(base[offs[2]:]),
					cast([^]quant.Block_IQ4_NL)(base[offs[3]:]),
				},
				len(q8_0[0]),
				[8][^]quant.Block_Q8_0{raw_data(q8_0[0]), raw_data(q8_0[1]), raw_data(q8_0[2]), raw_data(q8_0[3]), raw_data(q8_0[4]), raw_data(q8_0[5]), raw_data(q8_0[6]), raw_data(q8_0[7])},
				&out[0][0],
			)
			return
		case .Q8_K, .I32, .U32:
			panic("cpu: unsupported weight dtype")
		}
	}

	for t in 0..<8 {
		for r in 0..<4 {
			out[r][t] = row_dot(weight, row_bytes, min(n0+r, rows-1), acts[t], q8_k[t], q8_0[t])
		}
	}
}

// Shared matmul state. One tile index maps to (token tile, output-row tile), so
// tiles are independent and every destination element is written once.
@(private)
Mat_Mul_Job :: struct {
	dst:             []f32,
	x:               []f32,
	weight:          Mat_Weight,
	q8_k:            []quant.Block_Q8_K,
	q8_0:            []quant.Block_Q8_0,
	cols:            int,
	row_bytes:       int,
	blocks_k:        int,
	blocks_q8_0:     int,
	n_tokens:        int,
	tokens_per_tile: int,
	row_tiles:       int,
}

@(private)
mat_mul_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Mat_Mul_Job)(user_data)
	rows := job.weight.rows
	for tile in start..<end {
		row_tile := tile%job.row_tiles
		token_tile := tile/job.row_tiles
		n0 := row_tile*MAT_ROWS_PER_TILE
		m0 := token_tile*job.tokens_per_tile
		count := min(MAT_ROWS_PER_TILE, rows-n0)

		if job.tokens_per_tile == 1 {
			act := job.x[m0*job.cols:(m0+1)*job.cols]
			q8_k := job.q8_k[m0*job.blocks_k:(m0+1)*job.blocks_k]
			q8_0 := job.q8_0[m0*job.blocks_q8_0:(m0+1)*job.blocks_q8_0]
			out: [4]f32
			dot_row_group(job.weight, job.row_bytes, n0, act, q8_k, q8_0, &out)
			base := m0*rows + n0
			for r in 0..<count {
				job.dst[base+r] = out[r]
			}
		} else {
			acts: [8][]f32
			q8_k: [8][]quant.Block_Q8_K
			q8_0: [8][]quant.Block_Q8_0
			lane_count := min(MAT_TOKENS_PER_TILE, job.n_tokens-m0)
			for lane in 0..<MAT_TOKENS_PER_TILE {
				// Past the last token the group repeats it: the arithmetic stays
				// valid and the duplicate results are simply not stored.
				m := m0 + min(lane, lane_count-1)
				acts[lane] = job.x[m*job.cols:(m+1)*job.cols]
				q8_k[lane] = job.q8_k[m*job.blocks_k:(m+1)*job.blocks_k]
				q8_0[lane] = job.q8_0[m*job.blocks_q8_0:(m+1)*job.blocks_q8_0]
			}
			out: [4][8]f32
			dot_row_group_x8(job.weight, job.row_bytes, n0, acts, q8_k, q8_0, &out)
			for lane in 0..<lane_count {
				base := (m0+lane)*rows + n0
				for r in 0..<count {
					job.dst[base+r] = out[r][lane]
				}
			}
		}
	}
}

@(private)
Quantize_Job :: struct {
	x:           []f32,
	q8_k:        []quant.Block_Q8_K,
	q8_0:        []quant.Block_Q8_0,
	cols:        int,
	blocks_k:    int,
	blocks_q8_0: int,
	kind:        Activation_Kind,
}

@(private)
quantize_rows_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Quantize_Job)(user_data)
	for row in start..<end {
		src := job.x[row*job.cols:(row+1)*job.cols]
		switch job.kind {
		case .Q8_K:
			dst := job.q8_k[row*job.blocks_k:(row+1)*job.blocks_k]
			quantize_row_q8_k_fast(src, dst)
		case .Q8_0:
			dst := job.q8_0[row*job.blocks_q8_0:(row+1)*job.blocks_q8_0]
			quantize_row_q8_0_fast(src, dst)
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
	if rows == 1 || !pool_can_parallelize(pool, rows, rows*job.cols*size_of(f32)) {
		quantize_rows_body(0, rows, 0, rawptr(job))
		return
	}
	tensor.parallel_for(pool, rows, rawptr(job), quantize_rows_body)
}

// True when a dispatch is worth its wake-up cost: the pool must exist, there
// must be enough tiles to keep every worker busy, and the payload must be big
// enough that the handshake is not the dominant term.
@(private)
pool_can_parallelize :: proc(pool: ^tensor.Thread_Pool, tiles, streamed_bytes: int) -> bool {
	if pool == nil || pool.num_threads <= 1 || len(pool.workers) == 0 {
		return false
	}
	if tiles < pool.num_threads {
		return false
	}
	return streamed_bytes >= MIN_PARALLEL_BYTES
}

// Multiplies `weight` by `n_tokens` row-major activation rows stacked in `x`
// (`x[t*cols + k]`) and writes `dst[t*rows + n]`.
//
// The activation rows are quantized once per call into `scratch`, then the
// output is computed in tiles of four weight rows, each tile shared across a
// group of eight activation rows, and the tiles are spread over the pool. Every
// output element is an independent accumulation over whole blocks, so the
// result does not depend on the tile shape or on the thread count.
//
// `scratch` must be initialized with max_cols >= weight.cols and max_rows >=
// n_tokens. A nil pool runs everything on the calling thread. Allocates
// nothing.
//
// Returns .Unsupported_Dtype, leaving `dst` untouched, when the kernels have no
// path for `weight.dtype`.
mat_mul :: proc(
	dst: []f32,
	weight: Mat_Weight,
	x: []f32,
	n_tokens: int,
	scratch: ^Scratch,
	pool: ^tensor.Thread_Pool = nil,
) -> Matmul_Error {
	validate_weight(weight)
	assert(scratch != nil, "scratch must not be nil")
	assert(n_tokens >= 0, "n_tokens must be non-negative")
	if n_tokens == 0 || weight.rows == 0 || weight.cols == 0 {
		return .None
	}
	kind, kind_err := activation_kind(weight.dtype)
	if kind_err != .None {
		return kind_err
	}
	cols := weight.cols
	assert(len(dst) >= n_tokens*weight.rows, "dst is too small")
	assert(len(x) >= n_tokens*cols, "x is too small")
	assert(scratch.max_cols >= cols, "scratch was sized for fewer columns")
	assert(scratch.max_rows >= n_tokens, "scratch was sized for fewer rows")

	blocks_k := tensor.dtype_block_count(.Q8_K, cols)
	blocks_q8_0 := tensor.dtype_block_count(.Q8_0, cols)

	if kind != .None {
		assert(blocks_k*n_tokens <= len(scratch.q8_k), "scratch Q8_K buffer is too small")
		assert(
			blocks_q8_0*n_tokens <= len(scratch.q8_0),
			"scratch Q8_0 buffer is too small",
		)
	}

	qjob := Quantize_Job {
		x           = x,
		q8_k        = scratch.q8_k,
		q8_0        = scratch.q8_0,
		cols        = cols,
		blocks_k    = blocks_k,
		blocks_q8_0 = blocks_q8_0,
		kind        = kind,
	}
	quantize_activations(&qjob, pool, n_tokens)

	tokens_per_tile := n_tokens > 1 ? MAT_TOKENS_PER_TILE : 1
	row_tiles := (weight.rows + MAT_ROWS_PER_TILE - 1)/MAT_ROWS_PER_TILE
	job := Mat_Mul_Job {
		dst             = dst,
		x               = x,
		weight          = weight,
		q8_k            = scratch.q8_k,
		q8_0            = scratch.q8_0,
		cols            = cols,
		row_bytes       = weight_row_bytes(weight),
		blocks_k        = blocks_k,
		blocks_q8_0     = blocks_q8_0,
		n_tokens        = n_tokens,
		tokens_per_tile = tokens_per_tile,
		row_tiles       = row_tiles,
	}
	tiles := row_tiles*((n_tokens + tokens_per_tile - 1)/tokens_per_tile)
	streamed := weight.rows*job.row_bytes*((n_tokens + tokens_per_tile - 1)/tokens_per_tile)
	if pool_can_parallelize(pool, tiles, streamed) {
		tensor.parallel_for(pool, tiles, rawptr(&job), mat_mul_body)
	} else {
		mat_mul_body(0, tiles, 0, rawptr(&job))
	}
	return .None
}

// Quantized matrix-vector product: `dst[n] = dot(weight_row[n], x)`.
//
// Equivalent to mat_mul with one token, with the activation vector quantized
// exactly once. Allocates nothing. Returns the same error mat_mul does.
mat_vec :: proc(
	dst: []f32,
	weight: Mat_Weight,
	x: []f32,
	scratch: ^Scratch,
	pool: ^tensor.Thread_Pool = nil,
) -> Matmul_Error {
	assert(len(dst) >= weight.rows, "dst is too small")
	assert(len(x) >= weight.cols, "x is too short")
	return mat_mul(dst, weight, x, 1, scratch, pool)
}

@(private)
Mat_Pair_Job :: struct {
	dst_a:       []f32,
	dst_b:       []f32,
	x:           []f32,
	weight_a:    Mat_Weight,
	weight_b:    Mat_Weight,
	q8_k:        []quant.Block_Q8_K,
	q8_0:        []quant.Block_Q8_0,
	cols:        int,
	row_bytes_a: int,
	row_bytes_b: int,
	row_tiles:   int,
}

@(private)
mat_pair_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Mat_Pair_Job)(user_data)
	rows := job.weight_a.rows
	act := job.x[:job.cols]
	for tile in start..<end {
		n0 := tile*MAT_ROWS_PER_TILE
		count := min(MAT_ROWS_PER_TILE, rows-n0)
		out_a: [4]f32
		out_b: [4]f32
		// Both projections read the same activation blocks, so running them back
		// to back keeps the quantized input in L1 for the second matrix.
		dot_row_group(job.weight_a, job.row_bytes_a, n0, act, job.q8_k, job.q8_0, &out_a)
		dot_row_group(job.weight_b, job.row_bytes_b, n0, act, job.q8_k, job.q8_0, &out_b)
		for r in 0..<count {
			job.dst_a[n0+r] = out_a[r]
			job.dst_b[n0+r] = out_b[r]
		}
	}
}

// Fused pair of matrix-vector products against the same activation vector:
// `dst_a = weight_a @ x`, `dst_b = weight_b @ x`, with the input quantized once.
//
// This is the LFM3 FFN gate/up shape: both projections share the same input, so
// quantizing it once and running the two row groups back to back halves the
// quantization work and keeps the activation block hot. Both weights must have
// the same shape. Allocates nothing.
//
// Returns .Unsupported_Dtype, leaving both destinations untouched, when either
// weight uses a dtype the kernels have no path for.
mat_vec_pair :: proc(
	dst_a, dst_b: []f32,
	weight_a, weight_b: Mat_Weight,
	x: []f32,
	scratch: ^Scratch,
	pool: ^tensor.Thread_Pool = nil,
) -> Matmul_Error {
	validate_weight(weight_a)
	validate_weight(weight_b)
	assert(scratch != nil, "scratch must not be nil")
	assert(
		weight_a.rows == weight_b.rows && weight_a.cols == weight_b.cols,
		"paired weights must have the same shape",
	)
	if weight_a.rows == 0 || weight_a.cols == 0 {
		return .None
	}
	kind_a, err_a := activation_kind(weight_a.dtype)
	if err_a != .None {
		return err_a
	}
	kind_b, err_b := activation_kind(weight_b.dtype)
	if err_b != .None {
		return err_b
	}
	cols := weight_a.cols
	assert(len(dst_a) >= weight_a.rows, "dst_a is too small")
	assert(len(dst_b) >= weight_b.rows, "dst_b is too small")
	assert(len(x) >= cols, "x is too short")
	assert(scratch.max_cols >= cols, "scratch was sized for fewer columns")
	assert(scratch.max_rows >= 1, "scratch must have at least one row")

	blocks_k := tensor.dtype_block_count(.Q8_K, cols)
	blocks_q8_0 := tensor.dtype_block_count(.Q8_0, cols)
	need_k := kind_a == .Q8_K || kind_b == .Q8_K
	need_q8_0 := kind_a == .Q8_0 || kind_b == .Q8_0

	if need_k {
		assert(blocks_k <= len(scratch.q8_k), "scratch Q8_K buffer is too small")
		quantize_row_q8_k_fast(x[:cols], scratch.q8_k[:blocks_k])
	}
	if need_q8_0 {
		assert(blocks_q8_0 <= len(scratch.q8_0), "scratch Q8_0 buffer is too small")
		quantize_row_q8_0_fast(x[:cols], scratch.q8_0[:blocks_q8_0])
	}

	row_tiles := (weight_a.rows + MAT_ROWS_PER_TILE - 1)/MAT_ROWS_PER_TILE
	job := Mat_Pair_Job {
		dst_a        = dst_a,
		dst_b        = dst_b,
		x            = x,
		weight_a     = weight_a,
		weight_b     = weight_b,
		q8_k         = scratch.q8_k[:blocks_k],
		q8_0         = scratch.q8_0[:blocks_q8_0],
		cols         = cols,
		row_bytes_a  = weight_row_bytes(weight_a),
		row_bytes_b  = weight_row_bytes(weight_b),
		row_tiles    = row_tiles,
	}
	streamed := weight_a.rows*(job.row_bytes_a + job.row_bytes_b)
	if pool_can_parallelize(pool, row_tiles, streamed) {
		tensor.parallel_for(pool, row_tiles, rawptr(&job), mat_pair_body)
	} else {
		mat_pair_body(0, row_tiles, 0, rawptr(&job))
	}
	return .None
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
