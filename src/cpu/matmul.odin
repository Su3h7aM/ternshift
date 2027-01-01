package cpu

import "base:intrinsics"
import "core:slice"
import "../quant"
import "../tensor"
import "../tracy"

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
	// FITQ packed matrices keep their tile stream, row scales, unit and
	// rotations here; other dtypes leave it nil.
	fitq:  ^quant.Fitq_Matrix,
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

activation_kind :: proc(dtype: tensor.DType) -> (Activation_Kind, Matmul_Error) {
	if tensor.dtype_is_fitq(dtype) {
		return .None, .None
	}
	#partial switch dtype {
	case .F32, .F16, .BF16, .F8_E4M3, .TQ1_0, .TQ2_0, .MXFP4, .NVFP4, .Q1_0, .Q2_0, .Q8_K:
		return .None, .None
	case .Q4_0, .Q4_1, .Q5_0, .Q5_1, .Q8_0, .Q8_1, .IQ4_NL, .PTQ1_0, .PTQ1_S:
		return .Q8_0, .None
	case .Q2_K, .Q3_K, .Q4_K, .Q5_K, .Q6_K, .IQ4_XS, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S, .IQ1_S, .IQ1_M:
		return .Q8_K, .None
	case .I32, .U32:
		return .None, .Unsupported_Dtype
	}
	return .None, .None
}

weight_dtype_supported :: proc(dtype: tensor.DType) -> bool {
	_, err := activation_kind(dtype)
	return err == .None
}

// weight_dtype_path reports whether the CPU kernels use the portable or the
// AVX2 accelerated path for a non-FITQ weight dtype.
weight_dtype_path :: proc(dtype: tensor.DType) -> (accelerated: bool, ok: bool) {
	if !weight_dtype_supported(dtype) {
		return false, false
	}
	if tensor.dtype_is_fitq(dtype) {
		return fitq_avx2_available(), true
	}
	if !AVX2_KERNELS {
		return false, true
	}
	#partial switch dtype {
	case .F32, .F16, .BF16, .Q4_0, .Q4_1, .Q5_0, .Q5_1, .Q8_0, .Q2_0,
	     .Q2_K, .Q3_K, .Q4_K, .Q5_K, .Q6_K, .IQ4_XS, .IQ4_NL,
	     .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S, .IQ1_S, .IQ1_M:
		return true, true
	}
	return false, true
}

@(private)
weight_row_bytes :: proc(weight: Mat_Weight) -> int {
	return tensor.dtype_byte_size(weight.dtype, weight.cols)
}

@(private)
validate_weight :: proc(weight: Mat_Weight) {
	ensure(weight.rows >= 0, "weight rows must be non-negative")
	ensure(weight.cols >= 0, "weight cols must be non-negative")
	if expected_code, is_fitq := tensor.dtype_fitq_code(weight.dtype); is_fitq {
		ensure(weight.fitq != nil, "FITQ weight needs a fitq matrix")
		ensure(weight.fitq.n == weight.rows && weight.fitq.k == weight.cols, "FITQ weight shape mismatch")
		ensure(quant.fitq_valid_matrix(weight.fitq) && weight.fitq.code == expected_code, "FITQ matrix metadata is invalid")
		return
	}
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
	case .Q4_0:
		return dot_decoded_q8(data, q8_0, quant.dequantize_q4_0)
	case .Q4_1:
		return dot_decoded_q8(data, q8_0, quant.dequantize_q4_1)
	case .Q5_0:
		return dot_decoded_q8(data, q8_0, quant.dequantize_q5_0)
	case .Q5_1:
		return dot_decoded_q8(data, q8_0, quant.dequantize_q5_1)
	case .Q8_1:
		return dot_decoded_q8(data, q8_0, quant.dequantize_q8_1)
	case .Q2_K:
		return dot_low_bit(data, q8_k, quant.dequantize_q2_k)
	case .Q3_K:
		return dot_low_bit(data, q8_k, quant.dequantize_q3_k)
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
	case .IQ2_XXS:
		blocks := slice.reinterpret([]quant.Block_IQ2_XXS, data)
		when AVX2_KERNELS {
			return dot_iq2_xs_q8_k_avx2(blocks, q8_k)
		}
		return dot_iq2_xxs_q8_k(blocks, q8_k)
	case .IQ2_XS:
		blocks := slice.reinterpret([]quant.Block_IQ2_XS, data)
		when AVX2_KERNELS {
			return dot_iq2_xs_q8_k_avx2(blocks, q8_k)
		}
		return dot_iq2_xs_q8_k(blocks, q8_k)
	case .IQ2_S:
		blocks := slice.reinterpret([]quant.Block_IQ2_S, data)
		when AVX2_KERNELS {
			return dot_iq2_s_q8_k_avx2(blocks, q8_k)
		}
		return dot_iq2_s_q8_k(blocks, q8_k)
	case .IQ3_XXS:
		blocks := slice.reinterpret([]quant.Block_IQ3_XXS, data)
		when AVX2_KERNELS {
			return dot_iq3_xxs_q8_k_avx2(blocks, q8_k)
		}
		return dot_iq3_xxs_q8_k(blocks, q8_k)
	case .IQ3_S:
		blocks := slice.reinterpret([]quant.Block_IQ3_S, data)
		when AVX2_KERNELS {
			return dot_iq3_s_q8_k_avx2(blocks, q8_k)
		}
		return dot_iq3_s_q8_k(blocks, q8_k)
	case .IQ1_S:
		blocks := slice.reinterpret([]quant.Block_IQ1_S, data)
		when AVX2_KERNELS {
			return dot_iq1_s_q8_k_avx2(blocks, q8_k)
		}
		return dot_iq1_s_q8_k(blocks, q8_k)
	case .IQ1_M:
		blocks := slice.reinterpret([]quant.Block_IQ1_M, data)
		when AVX2_KERNELS {
			return dot_iq1_m_q8_k_avx2(blocks, q8_k)
		}
		return dot_iq1_m_q8_k(blocks, q8_k)
	case .PTQ1_0:
		blocks := slice.reinterpret([]quant.Block_PTQ1_0, data)
		return quant.vec_dot_ptq1_0_q8_0(blocks, q8_0)
	case .PTQ1_S:
		blocks := slice.reinterpret([]quant.Block_PTQ1_S, data)
		return quant.vec_dot_ptq1_s_q8_0(blocks, q8_0)
	case .FQ0P5, .FQ0P75, .FQ1, .FQ1P25, .FQ1P5, .FQ1P75, .FQ2, .FQ2P5, .FQ3, .FQ3P5, .FQ4, .FQ4P5, .FQ5, .FQ5P5, .FQ6:
		panic("cpu: use fitq_gemv for FITQ weights")
	case .F8_E4M3, .TQ1_0, .TQ2_0, .MXFP4, .NVFP4, .Q1_0, .Q2_0, .Q8_K:
		when AVX2_KERNELS {
			if weight.dtype == .Q2_0 {
				return dot_low_bit(data, act, quant.dequantize_q2_0)
			}
		}
		values: [quant.QK_K]f32
		sum := f32(0)
		for start := 0; start < weight.cols; start += len(values) {
			count := min(len(values), weight.cols-start)
			embed_row(data, weight.dtype, 0, count, values[:count])
			sum += quant.vec_dot_f32(values[:count], act[start:][:count])
			data = data[tensor.dtype_byte_size(weight.dtype, count):]
		}
		return sum
	case .I32, .U32:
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

@(private)
mat_tile_weight_rows :: proc(base: [^]u8, offsets: [MAT_ROWS_PER_TILE]int, $T: typeid) -> [MAT_ROWS_PER_TILE][^]T {
	rows: [MAT_ROWS_PER_TILE][^]T
	#unroll for row in 0..<MAT_ROWS_PER_TILE {
		rows[row] = cast([^]T)(base[offsets[row]:])
	}
	return rows
}

@(private)
dot_ptq1_row_group :: proc(
	rows: [MAT_ROWS_PER_TILE][^]$Block,
	n_blocks: int,
	q8_0: [$TL][]quant.Block_Q8_0,
	out: ^[MAT_ROWS_PER_TILE][TL]f32,
) {
	out^ = {}
	for bi in 0..<n_blocks {
		#unroll for row in 0..<MAT_ROWS_PER_TILE {
			wb := rows[row][bi]
			when TL <= 4 {
				when Block == quant.Block_PTQ1_S {
					res := quant.ptq1_dot_block_q8_0_lanes(wb.qs, wb.qh, wb.d, wb.st, true, q8_0, bi)
				} else {
					res := quant.ptq1_dot_block_q8_0_lanes(wb.qs, wb.qh, wb.d, {}, false, q8_0, bi)
				}
				#unroll for lane in 0..<TL {
					out[row][lane] += res[lane]
				}
			} else {
				#unroll for chunk in 0..<(TL/4) {
					base := chunk * 4
					sub: [4][]quant.Block_Q8_0
					#unroll for k in 0..<4 {
						sub[k] = q8_0[base+k]
					}
					when Block == quant.Block_PTQ1_S {
						res := quant.ptq1_dot_block_q8_0_lanes(wb.qs, wb.qh, wb.d, wb.st, true, sub, bi)
					} else {
						res := quant.ptq1_dot_block_q8_0_lanes(wb.qs, wb.qh, wb.d, {}, false, sub, bi)
					}
					#unroll for k in 0..<4 {
						out[row][base+k] += res[k]
					}
				}
			}
		}
	}
}

// Computes four weight rows against TL activation rows. The caller pads
// incomplete tiles by repeating the last live row or token.
@(private)
dot_row_group :: proc(
	weight: Mat_Weight,
	row_bytes, n0: int,
	acts: [$TL][]f32,
	q8_k: [TL][]quant.Block_Q8_K,
	q8_0: [TL][]quant.Block_Q8_0,
	out: ^[MAT_ROWS_PER_TILE][TL]f32,
) {
	offsets := row_group_offsets(weight.rows, row_bytes, n0)
	base := raw_data(weight.data)
	#partial switch weight.dtype {
	case .PTQ1_0:
		dot_ptq1_row_group(mat_tile_weight_rows(base, offsets, quant.Block_PTQ1_0), len(q8_0[0])/4, q8_0, out)
		return
	case .PTQ1_S:
		dot_ptq1_row_group(mat_tile_weight_rows(base, offsets, quant.Block_PTQ1_S), len(q8_0[0])/4, q8_0, out)
		return
	}
	when AVX2_KERNELS {
		act_ptrs: [TL][^]f32
		k_ptrs: [TL][^]quant.Block_Q8_K
		q8_ptrs: [TL][^]quant.Block_Q8_0
		#unroll for lane in 0..<TL {
			act_ptrs[lane] = raw_data(acts[lane])
			k_ptrs[lane] = raw_data(q8_k[lane])
			q8_ptrs[lane] = raw_data(q8_0[lane])
		}
		dst := &out[0][0]
		switch weight.dtype {
		case .F32:
			dot_f32_avx2(mat_tile_weight_rows(base, offsets, f32), weight.cols, act_ptrs, dst)
		case .F16:
			dot_f16_avx2(mat_tile_weight_rows(base, offsets, u16), weight.cols, act_ptrs, dst)
		case .BF16:
			dot_bf16_avx2(mat_tile_weight_rows(base, offsets, u16), weight.cols, act_ptrs, dst)
		case .Q4_0:
			dot_nibble_avx2(mat_tile_weight_rows(base, offsets, quant.Block_Q4_0), len(q8_0[0]), q8_ptrs, dst)
		case .Q4_1:
			dot_nibble_avx2(mat_tile_weight_rows(base, offsets, quant.Block_Q4_1), len(q8_0[0]), q8_ptrs, dst)
		case .Q5_0:
			dot_nibble_avx2(mat_tile_weight_rows(base, offsets, quant.Block_Q5_0), len(q8_0[0]), q8_ptrs, dst)
		case .Q5_1:
			dot_nibble_avx2(mat_tile_weight_rows(base, offsets, quant.Block_Q5_1), len(q8_0[0]), q8_ptrs, dst)
		case .Q8_0:
			dot_q8_0_avx2(mat_tile_weight_rows(base, offsets, quant.Block_Q8_0), len(q8_0[0]), q8_ptrs, dst)
		case .Q2_0:
			assert(weight.cols%64 == 0)
			dot_low_bit_avx2(mat_tile_weight_rows(base, offsets, quant.Block_Q2_0), weight.cols/64, act_ptrs, dst)
		case .Q2_K:
			dot_low_bit_avx2(mat_tile_weight_rows(base, offsets, quant.Block_Q2_K), len(q8_k[0]), k_ptrs, dst)
		case .Q3_K:
			dot_low_bit_avx2(mat_tile_weight_rows(base, offsets, quant.Block_Q3_K), len(q8_k[0]), k_ptrs, dst)
		case .Q4_K:
			dot_q4_k_avx2(mat_tile_weight_rows(base, offsets, quant.Block_Q4_K), len(q8_k[0]), k_ptrs, dst)
		case .Q5_K:
			dot_q5_k_avx2(mat_tile_weight_rows(base, offsets, quant.Block_Q5_K), len(q8_k[0]), k_ptrs, dst)
		case .Q6_K:
			dot_q6_k_avx2(mat_tile_weight_rows(base, offsets, quant.Block_Q6_K), len(q8_k[0]), k_ptrs, dst)
		case .IQ4_XS:
			dot_iq4_xs_avx2(mat_tile_weight_rows(base, offsets, quant.Block_IQ4_XS), len(q8_k[0]), k_ptrs, dst)
		case .IQ4_NL:
			dot_iq4_nl_avx2(mat_tile_weight_rows(base, offsets, quant.Block_IQ4_NL), len(q8_0[0]), q8_ptrs, dst)
		case .IQ2_XXS:
			dot_iq_multi_avx2(mat_tile_weight_rows(base, offsets, quant.Block_IQ2_XXS), len(q8_k[0]), k_ptrs, dst)
		case .IQ2_XS:
			dot_iq_multi_avx2(mat_tile_weight_rows(base, offsets, quant.Block_IQ2_XS), len(q8_k[0]), k_ptrs, dst)
		case .IQ2_S:
			dot_iq_multi_avx2(mat_tile_weight_rows(base, offsets, quant.Block_IQ2_S), len(q8_k[0]), k_ptrs, dst)
		case .IQ3_XXS:
			dot_iq_multi_avx2(mat_tile_weight_rows(base, offsets, quant.Block_IQ3_XXS), len(q8_k[0]), k_ptrs, dst)
		case .IQ3_S:
			dot_iq_multi_avx2(mat_tile_weight_rows(base, offsets, quant.Block_IQ3_S), len(q8_k[0]), k_ptrs, dst)
		case .IQ1_S:
			dot_iq1_s_multi_avx2(mat_tile_weight_rows(base, offsets, quant.Block_IQ1_S), len(q8_k[0]), k_ptrs, dst)
		case .IQ1_M:
			dot_iq1_m_multi_avx2(mat_tile_weight_rows(base, offsets, quant.Block_IQ1_M), len(q8_k[0]), k_ptrs, dst)
		case .Q8_1,
		     .F8_E4M3, .TQ1_0, .TQ2_0, .MXFP4, .NVFP4, .Q1_0, .Q8_K:
			for lane in 0..<TL {
				for row in 0..<MAT_ROWS_PER_TILE {
					out[row][lane] = row_dot(weight, row_bytes, min(n0+row, weight.rows-1), acts[lane], q8_k[lane], q8_0[lane])
				}
			}
		case .PTQ1_0, .PTQ1_S:
			unreachable()
		case .FQ0P5, .FQ0P75, .FQ1, .FQ1P25, .FQ1P5, .FQ1P75, .FQ2, .FQ2P5, .FQ3, .FQ3P5, .FQ4, .FQ4P5, .FQ5, .FQ5P5, .FQ6:
			panic("cpu: use fitq_gemv for FITQ weights")
		case .I32, .U32:
			panic("cpu: unsupported weight dtype")
		}
	} else {
		for lane in 0..<TL {
			for row in 0..<MAT_ROWS_PER_TILE {
				out[row][lane] = row_dot(weight, row_bytes, min(n0+row, weight.rows-1), acts[lane], q8_k[lane], q8_0[lane])
			}
		}
	}
}

// Shared matmul state. One tile index maps to (token tile, output-row tile), so
// tiles are independent and every destination element is written once.
@(private)
Mat_Mul_Job :: struct {
	dst:            []f32,
	dst_pair:       []f32,
	x:              []f32,
	weight:         Mat_Weight,
	weight_pair:    Mat_Weight,
	q8_k:           []quant.Block_Q8_K,
	q8_0:           []quant.Block_Q8_0,
	cols:           int,
	row_bytes:      int,
	row_bytes_pair: int,
	blocks_k:       int,
	blocks_q8_0:    int,
	n_tokens:       int,
	row_tiles:      int,
	full_token_tiles: int,
	full_tiles:       int,
	// Pool width for this dispatch (1 when the caller runs it inline) and the
	// shared tile cursors the workers advance to claim their next chunk.
	threads:        int,
	next_full:      i32,
	next_tail:      i32,
	fuse_swiglu:    bool,
}

@(private)
job_has_pair :: #force_inline proc(job: ^Mat_Mul_Job) -> bool {
	return job.dst_pair != nil || job.fuse_swiglu
}

@(private)
TILE_CHUNK :: 4

@(private)
mat_mul_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Mat_Mul_Job)(user_data)
	total_tiles := job.row_tiles*((job.n_tokens + MAT_TOKENS_PER_TILE - 1)/MAT_TOKENS_PER_TILE)
	full_end := job.full_tiles
	if job.threads > 1 {
		for {
			base := int(intrinsics.atomic_add_explicit(&job.next_full, TILE_CHUNK, .Relaxed))
			if base >= full_end {
				break
			}
			mat_mul_tiles(job, base, min(base+TILE_CHUNK, full_end), MAT_TOKENS_PER_TILE)
		}
		for {
			base := int(intrinsics.atomic_add_explicit(&job.next_tail, TILE_CHUNK, .Relaxed))
			if base >= total_tiles {
				break
			}
			tail_end := min(base+TILE_CHUNK, total_tiles)
			switch job.n_tokens%MAT_TOKENS_PER_TILE {
			case 1: mat_mul_tiles(job, base, tail_end, 1)
			case 2: mat_mul_tiles(job, base, tail_end, 2)
			case 3: mat_mul_tiles(job, base, tail_end, 3)
			case 4: mat_mul_tiles(job, base, tail_end, 4)
			case 5, 6, 7: mat_mul_tiles(job, base, tail_end, MAT_TOKENS_PER_TILE)
			case: unreachable()
			}
		}
		return
	}
	if start < full_end {
		mat_mul_tiles(job, start, min(end, full_end), MAT_TOKENS_PER_TILE)
	}
	if full_end == end {
		return
	}
	tail_start := max(start, full_end)
	switch job.n_tokens%MAT_TOKENS_PER_TILE {
	case 1: mat_mul_tiles(job, tail_start, end, 1)
	case 2: mat_mul_tiles(job, tail_start, end, 2)
	case 3: mat_mul_tiles(job, tail_start, end, 3)
	case 4: mat_mul_tiles(job, tail_start, end, 4)
	case 5, 6, 7: mat_mul_tiles(job, tail_start, end, MAT_TOKENS_PER_TILE)
	case: unreachable()
	}
}

@(private)
mat_mul_tiles :: proc(job: ^Mat_Mul_Job, start, end: int, $TL: int) {
	rows := job.weight.rows
	for tile in start..<end {
		n0, m0: int
		if tile < job.full_tiles {
			n0 = (tile/job.full_token_tiles)*MAT_ROWS_PER_TILE
			m0 = (tile%job.full_token_tiles)*MAT_TOKENS_PER_TILE
		} else {
			n0 = (tile-job.full_tiles)*MAT_ROWS_PER_TILE
			m0 = job.full_token_tiles*MAT_TOKENS_PER_TILE
		}
		count := min(MAT_ROWS_PER_TILE, rows-n0)
		lane_count := min(TL, job.n_tokens-m0)
		acts: [TL][]f32
		q8_k: [TL][]quant.Block_Q8_K
		q8_0: [TL][]quant.Block_Q8_0
		#unroll for lane in 0..<TL {
			token := m0 + min(lane, lane_count-1)
			acts[lane] = job.x[token*job.cols:][:job.cols]
			q8_k[lane] = job.q8_k[token*job.blocks_k:][:job.blocks_k]
			q8_0[lane] = job.q8_0[token*job.blocks_q8_0:][:job.blocks_q8_0]
		}
		out: [MAT_ROWS_PER_TILE][TL]f32
		dot_row_group(job.weight, job.row_bytes, n0, acts, q8_k, q8_0, &out)
		if job_has_pair(job) {
			out_pair: [MAT_ROWS_PER_TILE][TL]f32
			dot_row_group(job.weight_pair, job.row_bytes_pair, n0, acts, q8_k, q8_0, &out_pair)
			for lane in 0..<lane_count {
				base := (m0+lane)*rows + n0
				for row in 0..<count {
					if job.fuse_swiglu {
						job.dst[base+row] = silu(out[row][lane]) * out_pair[row][lane]
					} else {
						job.dst[base+row] = out[row][lane]
						job.dst_pair[base+row] = out_pair[row][lane]
					}
				}
			}
		} else {
			for lane in 0..<lane_count {
				base := (m0+lane)*rows + n0
				for row in 0..<count {
					job.dst[base+row] = out[row][lane]
				}
			}
		}
	}
}

when AVX2_KERNELS {
	@(private = "file")
	Packed_Job :: struct {
		mat:          ^Mat_Mul_Job,
		ysums:        []i32,
		exact_neg128: bool,
		next:         int,
	}

	@(private)
	is_packed_iq_dtype :: proc(dtype: tensor.DType) -> bool {
		return dtype == .IQ2_XXS || dtype == .IQ2_XS || dtype == .IQ2_S || dtype == .IQ3_XXS || dtype == .IQ3_S
	}

	@(private)
	is_packed_k_dtype :: proc(dtype: tensor.DType) -> bool {
		return dtype == .Q2_K || dtype == .Q3_K || dtype == .Q4_K || dtype == .Q5_K || dtype == .Q6_K || dtype == .IQ4_XS || is_packed_iq_dtype(dtype)
	}

	@(private)
	is_packed_q8_dtype :: proc(dtype: tensor.DType) -> bool {
		return dtype == .Q8_0 || dtype == .Q4_0 || dtype == .IQ4_NL || dtype == .PTQ1_0
	}

	@(private = "file")
	packed_k_body :: proc(_: int, _: int, _: int, data: rawptr) {
		work := cast(^Packed_Job)data
		job := work.mat
		sides := 2 if job_has_pair(job) else 1
		for {
			row := intrinsics.atomic_add_explicit(&work.next, 8, .Relaxed)
			if row >= job.weight.rows {
				return
			}
			for side in 0..<sides {
				weight := job.weight if side == 0 else job.weight_pair
				dst := job.dst if side == 0 || job.fuse_swiglu else job.dst_pair
				fuse := job.fuse_swiglu && side == 1
				#partial switch weight.dtype {
				case .Q2_K:
					packed_k_rows(job, weight, dst, row, quant.Block_Q2_K, fuse)
				case .Q3_K:
					packed_k_rows(job, weight, dst, row, quant.Block_Q3_K, fuse)
				case .Q4_K:
					packed_k_rows(job, weight, dst, row, quant.Block_Q4_K, fuse)
				case .Q5_K:
					packed_k_rows(job, weight, dst, row, quant.Block_Q5_K, fuse)
				case .Q6_K:
					packed_k_rows(job, weight, dst, row, quant.Block_Q6_K, fuse)
				case .IQ4_XS:
					packed_k_rows(job, weight, dst, row, quant.Block_IQ4_XS, fuse, work.exact_neg128)
				case .IQ2_XXS:
					packed_k_rows(job, weight, dst, row, quant.Block_IQ2_XXS, fuse)
				case .IQ2_XS:
					packed_k_rows(job, weight, dst, row, quant.Block_IQ2_XS, fuse)
				case .IQ2_S:
					packed_k_rows(job, weight, dst, row, quant.Block_IQ2_S, fuse)
				case .IQ3_XXS:
					packed_k_rows(job, weight, dst, row, quant.Block_IQ3_XXS, fuse)
				case .IQ3_S:
					packed_k_rows(job, weight, dst, row, quant.Block_IQ3_S, fuse)
				case:
					unreachable()
				}
			}
		}
	}

	@(private = "file")
	packed_k_dispatch :: proc(job: ^Mat_Mul_Job, pool: ^tensor.Thread_Pool) {
		work := Packed_Job{mat = job}
		need_iq4_xs := job.weight.dtype == .IQ4_XS || (job_has_pair(job) && job.weight_pair.dtype == .IQ4_XS)
		if need_iq4_xs {
			work.exact_neg128 = q8_k_has_minus_128(job.q8_k[:job.n_tokens*job.blocks_k])
		}
		tensor.parallel_for(pool, job.weight.rows/8, rawptr(&work), packed_k_body)
	}

	@(private = "file")
	packed_q8_body :: proc(_: int, _: int, _: int, data: rawptr) {
		work := cast(^Packed_Job)data
		job := work.mat
		sides := 2 if job_has_pair(job) else 1
		for {
			row := intrinsics.atomic_add_explicit(&work.next, 8, .Relaxed)
			if row >= job.weight.rows {
				return
			}
			for side in 0..<sides {
				weight := job.weight if side == 0 else job.weight_pair
				dst := job.dst if side == 0 || job.fuse_swiglu else job.dst_pair
				fuse := job.fuse_swiglu && side == 1
				#partial switch weight.dtype {
				case .Q8_0:
					packed_q8_rows(job, weight, dst, row, quant.Block_Q8_0, nil, fuse)
				case .Q4_0:
					packed_q8_rows(job, weight, dst, row, quant.Block_Q4_0, work.ysums, fuse)
				case .IQ4_NL:
					packed_q8_rows(job, weight, dst, row, quant.Block_IQ4_NL, nil, fuse)
				case .PTQ1_0:
					packed_q8_rows(job, weight, dst, row, quant.Block_PTQ1_0, nil, fuse)
				case:
					unreachable()
				}
			}
		}
	}

	@(private = "file")
	packed_q8_dispatch :: proc(job: ^Mat_Mul_Job, pool: ^tensor.Thread_Pool) {
		MAX_YSUMS :: 32768
		work := Packed_Job{mat = job}
		need_ysums := job.weight.dtype == .Q4_0 || (job_has_pair(job) && job.weight_pair.dtype == .Q4_0)
		ysums_buf: [MAX_YSUMS]i32 = ---
		if need_ysums && job.n_tokens*job.blocks_q8_0 <= MAX_YSUMS {
			n := job.n_tokens * job.blocks_q8_0
			compute_q8_0_ysums(job.q8_0[:n], ysums_buf[:n])
			work.ysums = ysums_buf[:n]
		}
		tensor.parallel_for(pool, job.weight.rows/8, rawptr(&work), packed_q8_body)
	}
}

@(private)
mat_mul_dispatch :: proc(job: ^Mat_Mul_Job, pool: ^tensor.Thread_Pool) {
	when AVX2_KERNELS {
		min_k_tokens := 8 if is_packed_iq_dtype(job.weight.dtype) && (!job_has_pair(job) || is_packed_iq_dtype(job.weight_pair.dtype)) else 16
		if job.n_tokens >= min_k_tokens && job.weight.rows%8 == 0 && job.blocks_k <= PACKED_K_BLOCKS &&
		   is_packed_k_dtype(job.weight.dtype) &&
		   (!job_has_pair(job) || is_packed_k_dtype(job.weight_pair.dtype)) {
			packed_k_dispatch(job, pool)
			return
		}
		if job.n_tokens >= 16 && job.weight.rows%8 == 0 && job.blocks_q8_0 <= PACKED_Q8_BLOCKS &&
		   is_packed_q8_dtype(job.weight.dtype) &&
		   (!job_has_pair(job) || is_packed_q8_dtype(job.weight_pair.dtype)) {
			packed_q8_dispatch(job, pool)
			return
		}
	}
	token_tiles := (job.n_tokens + MAT_TOKENS_PER_TILE - 1)/MAT_TOKENS_PER_TILE
	tiles := job.row_tiles*token_tiles
	streamed := job.weight.rows*(job.row_bytes + job.row_bytes_pair)*token_tiles
	// Weight low-GB/s IQ formats by compute intensity so 512x2048 IQ1_S/IQ1_M
	// still parallelize across cores instead of sitting on one thread.
	if job.weight.dtype == .IQ1_S || job.weight.dtype == .IQ1_M ||
	   (job_has_pair(job) && (job.weight_pair.dtype == .IQ1_S || job.weight_pair.dtype == .IQ1_M)) {
		streamed *= 4
	}
	if pool_can_parallelize(pool, tiles, streamed) {
		job.threads = pool.num_threads
		job.next_full = 0
		job.next_tail = i32(job.full_tiles)
		tensor.parallel_for(pool, tiles, rawptr(job), mat_mul_body)
	} else {
		job.threads = 1
		mat_mul_body(0, tiles, 0, rawptr(job))
	}
}

@(private)
mat_mul_pair_impl :: proc(
	dst_a, dst_b: []f32,
	weight_a, weight_b: Mat_Weight,
	x: []f32,
	n_tokens: int,
	scratch: ^Scratch,
	pool: ^tensor.Thread_Pool,
	fuse_swiglu: bool,
) {
	assert(weight_a.rows == weight_b.rows && weight_a.cols == weight_b.cols)
	if n_tokens == 0 || weight_a.rows == 0 || weight_a.cols == 0 {
		return
	}
	assert(len(dst_a) >= n_tokens*weight_a.rows)
	if !fuse_swiglu {
		assert(len(dst_b) >= n_tokens*weight_a.rows)
	}
	cols := weight_a.cols
	job := Mat_Mul_Job {
		dst = dst_a, dst_pair = dst_b, x = x, weight = weight_a, weight_pair = weight_b,
		q8_k = scratch.q8_k, q8_0 = scratch.q8_0, cols = cols,
		row_bytes = weight_row_bytes(weight_a),
		row_bytes_pair = weight_row_bytes(weight_b),
		blocks_k = tensor.dtype_block_count(.Q8_K, cols),
		blocks_q8_0 = tensor.dtype_block_count(.Q8_0, cols),
		n_tokens = n_tokens, row_tiles = (weight_a.rows + MAT_ROWS_PER_TILE - 1)/MAT_ROWS_PER_TILE,
		full_token_tiles = n_tokens/MAT_TOKENS_PER_TILE,
		full_tiles = (n_tokens/MAT_TOKENS_PER_TILE)*((weight_a.rows + MAT_ROWS_PER_TILE - 1)/MAT_ROWS_PER_TILE),
		fuse_swiglu = fuse_swiglu,
	}
	mat_mul_dispatch(&job, pool)
}

mat_mul_pair_prepared :: proc(
	dst_a, dst_b: []f32,
	weight_a, weight_b: Mat_Weight,
	x: []f32,
	n_tokens: int,
	scratch: ^Scratch,
	pool: ^tensor.Thread_Pool = nil,
) {
	mat_mul_pair_impl(dst_a, dst_b, weight_a, weight_b, x, n_tokens, scratch, pool, false)
}

// Fused gate + up + SwiGLU using pre-encoded activations in `scratch`:
// `dst_swiglu[t*rows + n] = silu(dot(gate[n], x[t])) * dot(up[n], x[t])`.
mat_mul_swiglu_prepared :: proc(
	dst_swiglu: []f32,
	gate, up: Mat_Weight,
	x: []f32,
	n_tokens: int,
	scratch: ^Scratch,
	pool: ^tensor.Thread_Pool = nil,
) {
	mat_mul_pair_impl(dst_swiglu, nil, gate, up, x, n_tokens, scratch, pool, true)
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
// group of up to eight activation rows, and the tiles are spread over the pool. Every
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
	tracy.zone("cpu.mat_mul")
	validate_weight(weight)
	assert(scratch != nil, "scratch must not be nil")
	assert(n_tokens >= 0, "n_tokens must be non-negative")
	if n_tokens == 0 || weight.rows == 0 || weight.cols == 0 {
		return .None
	}
	if tensor.dtype_is_fitq(weight.dtype) {
		assert(weight.fitq != nil, "FITQ weight needs a fitq matrix")
		assert(len(dst) >= n_tokens*weight.rows, "dst is too small")
		assert(len(x) >= n_tokens*weight.cols, "x is too small")
		assert(scratch != nil, "scratch must not be nil")
		block_size := quant.fitq_a8_effective_block_size(weight.cols, weight.fitq.a8_block_size)
		n_blocks := weight.cols / block_size
		assert(len(scratch.fitq_a_q) >= weight.cols, "scratch FITQ activation buffer is too small")
		assert(len(scratch.fitq_blocks) >= n_blocks, "scratch FITQ block buffer is too small")
		assert(len(scratch.fitq_rot) >= max(weight.cols, weight.rows), "scratch FITQ rotation buffer is too small")
		assert(len(scratch.fitq_y_rot) >= weight.rows, "scratch FITQ output buffer is too small")
		fitq_gemv_rows(
			weight.fitq,
			x,
			dst,
			n_tokens,
			scratch.fitq_rot[:weight.cols],
			scratch.fitq_a_q[:weight.cols],
			scratch.fitq_blocks[:n_blocks],
			scratch.fitq_y_rot[:weight.rows],
			scratch.fitq_rot[:max(weight.cols, weight.rows)],
		)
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
	mat_mul_prepared(dst, weight, x, n_tokens, scratch, pool)
	return .None
}

// Encodes `n_tokens` activation rows into `scratch` for up to two weight
// dtypes so subsequent `mat_mul_prepared` or per-row `mat_vec_pair_prepared`
// calls can reuse the quantized activations across experts without re-encoding.
mat_mul_prepare_rows :: proc(
	x: []f32,
	n_tokens, cols: int,
	dtype_a, dtype_b: tensor.DType,
	scratch: ^Scratch,
	pool: ^tensor.Thread_Pool = nil,
) -> Matmul_Error {
	if n_tokens <= 0 || cols <= 0 {
		return .None
	}
	kind_a, err_a := activation_kind(dtype_a)
	if err_a != .None {
		return err_a
	}
	kind_b, err_b := activation_kind(dtype_b)
	if err_b != .None {
		return err_b
	}
	assert(scratch != nil, "scratch must not be nil")
	assert(len(x) >= n_tokens*cols, "x is too short")
	assert(scratch.max_cols >= cols, "scratch was sized for fewer columns")
	assert(scratch.max_rows >= n_tokens, "scratch was sized for fewer rows")

	blocks_k := tensor.dtype_block_count(.Q8_K, cols)
	blocks_q8_0 := tensor.dtype_block_count(.Q8_0, cols)
	if kind_a == .Q8_K || kind_b == .Q8_K {
		assert(blocks_k*n_tokens <= len(scratch.q8_k), "scratch Q8_K buffer is too small")
		qjob := Quantize_Job {
			x = x, q8_k = scratch.q8_k, q8_0 = scratch.q8_0,
			cols = cols, blocks_k = blocks_k, blocks_q8_0 = blocks_q8_0, kind = .Q8_K,
		}
		quantize_activations(&qjob, pool, n_tokens)
	}
	if kind_a == .Q8_0 || kind_b == .Q8_0 {
		assert(blocks_q8_0*n_tokens <= len(scratch.q8_0), "scratch Q8_0 buffer is too small")
		qjob := Quantize_Job {
			x = x, q8_k = scratch.q8_k, q8_0 = scratch.q8_0,
			cols = cols, blocks_k = blocks_k, blocks_q8_0 = blocks_q8_0, kind = .Q8_0,
		}
		quantize_activations(&qjob, pool, n_tokens)
	}
	return .None
}

// Multiplies `weight` by `n_tokens` rows whose quantized activations were
// already populated in `scratch` by `mat_mul_prepare_rows` (or gathered from it).
mat_mul_prepared :: proc(
	dst: []f32,
	weight: Mat_Weight,
	x: []f32,
	n_tokens: int,
	scratch: ^Scratch,
	pool: ^tensor.Thread_Pool = nil,
) {
	tracy.zone("cpu.mat_mul_prepared")
	if n_tokens == 0 || weight.rows == 0 || weight.cols == 0 {
		return
	}
	if tensor.dtype_is_fitq(weight.dtype) {
		assert(weight.fitq != nil, "FITQ weight needs a fitq matrix")
		block_size := quant.fitq_a8_effective_block_size(weight.cols, weight.fitq.a8_block_size)
		n_blocks := weight.cols / block_size
		fitq_gemv_rows(
			weight.fitq,
			x,
			dst,
			n_tokens,
			scratch.fitq_rot[:weight.cols],
			scratch.fitq_a_q[:weight.cols],
			scratch.fitq_blocks[:n_blocks],
			scratch.fitq_y_rot[:weight.rows],
			scratch.fitq_rot[:max(weight.cols, weight.rows)],
		)
		return
	}
	cols := weight.cols
	blocks_k := tensor.dtype_block_count(.Q8_K, cols)
	blocks_q8_0 := tensor.dtype_block_count(.Q8_0, cols)
	job := Mat_Mul_Job {
		dst         = dst,
		x           = x,
		weight      = weight,
		q8_k        = scratch.q8_k,
		q8_0        = scratch.q8_0,
		cols        = cols,
		row_bytes   = weight_row_bytes(weight),
		blocks_k    = blocks_k,
		blocks_q8_0 = blocks_q8_0,
		n_tokens    = n_tokens,
		row_tiles   = (weight.rows + MAT_ROWS_PER_TILE - 1)/MAT_ROWS_PER_TILE,
		full_token_tiles = n_tokens/MAT_TOKENS_PER_TILE,
		full_tiles = (n_tokens/MAT_TOKENS_PER_TILE)*((weight.rows + MAT_ROWS_PER_TILE - 1)/MAT_ROWS_PER_TILE),
	}
	mat_mul_dispatch(&job, pool)
}

@(private)
MAT_VEC_GROUP_MAX :: 4

@(private)
Mat_Vec_Group_Job :: struct {
	weights:   [MAT_VEC_GROUP_MAX]Mat_Weight,
	dsts:      [MAT_VEC_GROUP_MAX][]f32,
	row_bytes: [MAT_VEC_GROUP_MAX]int,
	tiles:     [MAT_VEC_GROUP_MAX]int,
	count:     int,
	x:         []f32,
	q8_k:      []quant.Block_Q8_K,
	q8_0:      []quant.Block_Q8_0,
	cols:      int,
	threads:   int,
	next:      i32,
}

@(private)
mat_vec_group_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Mat_Vec_Group_Job)(user_data)
	acts := [1][]f32{job.x[:job.cols]}
	q8_k := [1][]quant.Block_Q8_K{job.q8_k}
	q8_0 := [1][]quant.Block_Q8_0{job.q8_0}
	if job.threads > 1 {
		for {
			base := int(intrinsics.atomic_add_explicit(&job.next, TILE_CHUNK, .Relaxed))
			total := 0
			for w in 0..<job.count {
				total += job.tiles[w]
			}
			if base >= total {
				break
			}
			stop := min(base+TILE_CHUNK, total)
			for t in base..<stop {
				g := t
				seg := 0
				for seg < job.count && g >= job.tiles[seg] {
					g -= job.tiles[seg]
					seg += 1
				}
				if seg >= job.count {
					break
				}
				weight := job.weights[seg]
				n0 := g*MAT_ROWS_PER_TILE
				count := min(MAT_ROWS_PER_TILE, weight.rows-n0)
				out: [MAT_ROWS_PER_TILE][1]f32
				dot_row_group(weight, job.row_bytes[seg], n0, acts, q8_k, q8_0, &out)
				for r in 0..<count {
					job.dsts[seg][n0+r] = out[r][0]
				}
			}
		}
		return
	}
	for t in start..<end {
		g := t
		seg := 0
		for seg < job.count && g >= job.tiles[seg] {
			g -= job.tiles[seg]
			seg += 1
		}
		if seg >= job.count {
			break
		}
		weight := job.weights[seg]
		n0 := g*MAT_ROWS_PER_TILE
		count := min(MAT_ROWS_PER_TILE, weight.rows-n0)
		out: [MAT_ROWS_PER_TILE][1]f32
		dot_row_group(weight, job.row_bytes[seg], n0, acts, q8_k, q8_0, &out)
		for r in 0..<count {
			job.dsts[seg][n0+r] = out[r][0]
		}
	}
}

// Four matrix-vector products that share the same input vector. The
// activation is quantized once and the tiles of all four projections share one
// pool dispatch, which is the LFM3 attention q/k/v/gate shape.
mat_vec4 :: proc(
	dst0, dst1, dst2, dst3: []f32,
	weight0, weight1, weight2, weight3: Mat_Weight,
	x: []f32,
	scratch: ^Scratch,
	pool: ^tensor.Thread_Pool = nil,
) -> Matmul_Error {
	weights := [MAT_VEC_GROUP_MAX]Mat_Weight{weight0, weight1, weight2, weight3}
	dsts := [MAT_VEC_GROUP_MAX][]f32{dst0, dst1, dst2, dst3}
	validate_weight(weight0)
	validate_weight(weight1)
	validate_weight(weight2)
	validate_weight(weight3)
	assert(scratch != nil, "scratch must not be nil")
	cols := weight0.cols
	assert(len(x) >= cols, "x is too short")
	blocks_k := tensor.dtype_block_count(.Q8_K, cols)
	blocks_q8_0 := tensor.dtype_block_count(.Q8_0, cols)
	assert(scratch.max_cols >= cols, "scratch was sized for fewer columns")
	assert(scratch.max_rows >= 1, "scratch must have at least one row")
	need_k := false
	need_q8_0 := false
	for w, i in weights {
		assert(w.cols == cols, "grouped weights must share the input width")
		assert(len(dsts[i]) >= w.rows, "destination is too small")
		kind, err := activation_kind(w.dtype)
		if err != .None {
			return err
		}
		if kind == .Q8_K {
			need_k = true
		} else if kind == .Q8_0 {
			need_q8_0 = true
		}
	}
	if cols == 0 {
		return .None
	}
	if need_k {
		assert(blocks_k <= len(scratch.q8_k), "scratch Q8_K buffer is too small")
		quantize_row_q8_k_fast(x, scratch.q8_k[:blocks_k])
	}
	if need_q8_0 {
		assert(blocks_q8_0 <= len(scratch.q8_0), "scratch Q8_0 buffer is too small")
		quantize_row_q8_0_fast(x, scratch.q8_0[:blocks_q8_0])
	}
	job := Mat_Vec_Group_Job {
		weights = weights,
		dsts = dsts,
		count = MAT_VEC_GROUP_MAX,
		x = x,
		q8_k = scratch.q8_k[:blocks_k],
		q8_0 = scratch.q8_0[:blocks_q8_0],
		cols = cols,
	}
	total_tiles := 0
	streamed := 0
	for w, i in weights {
		job.row_bytes[i] = weight_row_bytes(w)
		job.tiles[i] = (w.rows + MAT_ROWS_PER_TILE - 1)/MAT_ROWS_PER_TILE
		total_tiles += job.tiles[i]
		streamed += w.rows*job.row_bytes[i]
	}
	if total_tiles == 0 {
		return .None
	}
	if pool_can_parallelize(pool, total_tiles, streamed) {
		job.threads = pool.num_threads
		job.next = 0
		tensor.parallel_for(pool, total_tiles, rawptr(&job), mat_vec_group_body)
	} else {
		job.threads = 1
		mat_vec_group_body(0, total_tiles, 0, rawptr(&job))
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
	tracy.zone("cpu.mat_vec")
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
	threads:     int,
	next_a:      i32,
	next_b:      i32,
	fuse_swiglu: bool,
}

@(private)
mat_pair_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Mat_Pair_Job)(user_data)
	rows := job.weight_a.rows
	acts := [1][]f32{job.x[:job.cols]}
	q8_k := [1][]quant.Block_Q8_K{job.q8_k}
	q8_0 := [1][]quant.Block_Q8_0{job.q8_0}
	if job.fuse_swiglu {
		if job.threads > 1 {
			for {
				base := int(intrinsics.atomic_add_explicit(&job.next_a, TILE_CHUNK, .Relaxed))
				if base >= job.row_tiles {
					break
				}
				stop := min(base+TILE_CHUNK, job.row_tiles)
				for tile in base..<stop {
					n0 := tile*MAT_ROWS_PER_TILE
					count := min(MAT_ROWS_PER_TILE, rows-n0)
					out_a, out_b: [MAT_ROWS_PER_TILE][1]f32
					dot_row_group(job.weight_a, job.row_bytes_a, n0, acts, q8_k, q8_0, &out_a)
					dot_row_group(job.weight_b, job.row_bytes_b, n0, acts, q8_k, q8_0, &out_b)
					for r in 0..<count {
						job.dst_a[n0+r] = silu(out_a[r][0]) * out_b[r][0]
					}
				}
			}
			return
		}
		for tile in start..<end {
			n0 := tile*MAT_ROWS_PER_TILE
			count := min(MAT_ROWS_PER_TILE, rows-n0)
			out_a, out_b: [MAT_ROWS_PER_TILE][1]f32
			dot_row_group(job.weight_a, job.row_bytes_a, n0, acts, q8_k, q8_0, &out_a)
			dot_row_group(job.weight_b, job.row_bytes_b, n0, acts, q8_k, q8_0, &out_b)
			for r in 0..<count {
				job.dst_a[n0+r] = silu(out_a[r][0]) * out_b[r][0]
			}
		}
		return
	}
	// Each matrix is swept in its own pass so every worker streams one weight
	// buffer contiguously instead of jumping between the two payloads every
	// four rows. The quantized activation stays in scratch and L1 either way.
	for pass in 0..<2 {
		weight := job.weight_a if pass == 0 else job.weight_b
		dst := job.dst_a if pass == 0 else job.dst_b
		row_bytes := job.row_bytes_a if pass == 0 else job.row_bytes_b
		if job.threads > 1 {
			cursor := &job.next_a if pass == 0 else &job.next_b
			for {
				base := int(intrinsics.atomic_add_explicit(cursor, TILE_CHUNK, .Relaxed))
				if base >= job.row_tiles {
					break
				}
				stop := min(base+TILE_CHUNK, job.row_tiles)
				for tile in base..<stop {
					n0 := tile*MAT_ROWS_PER_TILE
					count := min(MAT_ROWS_PER_TILE, rows-n0)
					out: [MAT_ROWS_PER_TILE][1]f32
					dot_row_group(weight, row_bytes, n0, acts, q8_k, q8_0, &out)
					for r in 0..<count {
						dst[n0+r] = out[r][0]
					}
				}
			}
			continue
		}
		for tile in start..<end {
			n0 := tile*MAT_ROWS_PER_TILE
			count := min(MAT_ROWS_PER_TILE, rows-n0)
			out: [MAT_ROWS_PER_TILE][1]f32
			dot_row_group(weight, row_bytes, n0, acts, q8_k, q8_0, &out)
			for r in 0..<count {
				dst[n0+r] = out[r][0]
			}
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
	tracy.zone("cpu.mat_vec_pair")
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
	cols := weight_a.cols
	assert(len(x) >= cols, "x is too short")
	err := mat_vec_prepare_pair(x[:cols], weight_a.dtype, weight_b.dtype, scratch)
	if err != .None {
		return err
	}
	mat_vec_pair_prepared(dst_a, dst_b, weight_a, weight_b, x, scratch, pool)
	return .None
}

// Encodes one activation row for both weight dtypes. The resulting scratch
// can be shared read-only across projections with the same input and dtypes.
mat_vec_prepare_pair :: proc(x: []f32, dtype_a, dtype_b: tensor.DType, scratch: ^Scratch) -> Matmul_Error {
	kind_a, err_a := activation_kind(dtype_a)
	if err_a != .None {
		return err_a
	}
	kind_b, err_b := activation_kind(dtype_b)
	if err_b != .None {
		return err_b
	}
	cols := len(x)
	assert(scratch.max_cols >= cols, "scratch was sized for fewer columns")
	assert(scratch.max_rows >= 1, "scratch must have at least one row")

	blocks_k := tensor.dtype_block_count(.Q8_K, cols)
	blocks_q8_0 := tensor.dtype_block_count(.Q8_0, cols)

	if kind_a == .Q8_K || kind_b == .Q8_K {
		assert(blocks_k <= len(scratch.q8_k), "scratch Q8_K buffer is too small")
		quantize_row_q8_k_fast(x, scratch.q8_k[:blocks_k])
	}
	if kind_a == .Q8_0 || kind_b == .Q8_0 {
		assert(blocks_q8_0 <= len(scratch.q8_0), "scratch Q8_0 buffer is too small")
		quantize_row_q8_0_fast(x, scratch.q8_0[:blocks_q8_0])
	}
	return .None
}

@(private)
mat_vec_pair_impl :: proc(
	dst_a, dst_b: []f32,
	weight_a, weight_b: Mat_Weight,
	x: []f32,
	scratch: ^Scratch,
	pool: ^tensor.Thread_Pool,
	fuse_swiglu: bool,
) {
	assert(weight_a.rows == weight_b.rows && weight_a.cols == weight_b.cols, "paired weights must have the same shape")
	assert(len(dst_a) >= weight_a.rows, "paired destination is too small")
	if !fuse_swiglu {
		assert(len(dst_b) >= weight_a.rows, "paired destination is too small")
	}
	cols := weight_a.cols
	blocks_k := tensor.dtype_block_count(.Q8_K, cols)
	blocks_q8_0 := tensor.dtype_block_count(.Q8_0, cols)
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
		fuse_swiglu  = fuse_swiglu,
	}
	streamed := weight_a.rows*(job.row_bytes_a + job.row_bytes_b)
	if pool_can_parallelize(pool, row_tiles, streamed) {
		job.threads = pool.num_threads
		job.next_a = 0
		job.next_b = 0
		tensor.parallel_for(pool, row_tiles, rawptr(&job), mat_pair_body)
	} else {
		job.threads = 1
		mat_pair_body(0, row_tiles, 0, rawptr(&job))
	}
}

// Multiplies equally shaped matrices using a matching mat_vec_prepare_pair
// result. The caller owns the weights and can reuse the read-only scratch.
mat_vec_pair_prepared :: proc(
	dst_a, dst_b: []f32,
	weight_a, weight_b: Mat_Weight,
	x: []f32,
	scratch: ^Scratch,
	pool: ^tensor.Thread_Pool = nil,
) {
	mat_vec_pair_impl(dst_a, dst_b, weight_a, weight_b, x, scratch, pool, false)
}

// Fused gate + up + SwiGLU matrix-vector product using a matching
// mat_vec_prepare_pair result: `dst_swiglu[n] = silu(dot(gate[n], x)) * dot(up[n], x)`.
mat_vec_swiglu_prepared :: proc(
	dst_swiglu: []f32,
	gate, up: Mat_Weight,
	x: []f32,
	scratch: ^Scratch,
	pool: ^tensor.Thread_Pool = nil,
) {
	mat_vec_pair_impl(dst_swiglu, nil, gate, up, x, scratch, pool, true)
}

@(private)
decode_blocks :: proc(data: []u8, dst: []f32, decode: proc(block: $Block) -> [$Width]f32) {
	for block, index in slice.reinterpret([]Block, data) {
		values := decode(block)
		copy(dst[index*Width:], values[:])
	}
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
	case .Q4_0:
		blocks := slice.reinterpret([]quant.Block_Q4_0, data)
		for block, i in blocks {
			values := quant.dequantize_q4_0(block)
			copy(dst[i*quant.QK8_0:], values[:])
		}
	case .Q4_1:
		blocks := slice.reinterpret([]quant.Block_Q4_1, data)
		for block, i in blocks {
			values := quant.dequantize_q4_1(block)
			copy(dst[i*quant.QK8_0:], values[:])
		}
	case .Q5_0:
		blocks := slice.reinterpret([]quant.Block_Q5_0, data)
		for block, i in blocks {
			values := quant.dequantize_q5_0(block)
			copy(dst[i*quant.QK8_0:], values[:])
		}
	case .Q5_1:
		blocks := slice.reinterpret([]quant.Block_Q5_1, data)
		for block, i in blocks {
			values := quant.dequantize_q5_1(block)
			copy(dst[i*quant.QK8_0:], values[:])
		}
	case .Q8_1:
		blocks := slice.reinterpret([]quant.Block_Q8_1, data)
		for block, i in blocks {
			values := quant.dequantize_q8_1(block)
			copy(dst[i*quant.QK8_0:], values[:])
		}
	case .Q2_K:
		blocks := slice.reinterpret([]quant.Block_Q2_K, data)
		for block, i in blocks {
			values := quant.dequantize_q2_k(block)
			copy(dst[i*quant.QK_K:], values[:])
		}
	case .Q3_K:
		blocks := slice.reinterpret([]quant.Block_Q3_K, data)
		for block, i in blocks {
			values := quant.dequantize_q3_k(block)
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
	case .IQ2_XXS:
		blocks := slice.reinterpret([]quant.Block_IQ2_XXS, data)
		for block, i in blocks {
			values := quant.dequantize_iq2_xxs(block)
			copy(dst[i*quant.QK_K:], values[:])
		}
	case .IQ2_XS:
		blocks := slice.reinterpret([]quant.Block_IQ2_XS, data)
		for block, i in blocks {
			values := quant.dequantize_iq2_xs(block)
			copy(dst[i*quant.QK_K:], values[:])
		}
	case .IQ2_S:
		blocks := slice.reinterpret([]quant.Block_IQ2_S, data)
		for block, i in blocks {
			values := quant.dequantize_iq2_s(block)
			copy(dst[i*quant.QK_K:], values[:])
		}
	case .IQ3_XXS:
		blocks := slice.reinterpret([]quant.Block_IQ3_XXS, data)
		for block, i in blocks {
			values := quant.dequantize_iq3_xxs(block)
			copy(dst[i*quant.QK_K:], values[:])
		}
	case .IQ3_S:
		blocks := slice.reinterpret([]quant.Block_IQ3_S, data)
		for block, i in blocks {
			values := quant.dequantize_iq3_s(block)
			copy(dst[i*quant.QK_K:], values[:])
		}
	case .IQ1_S:
		blocks := slice.reinterpret([]quant.Block_IQ1_S, data)
		for block, i in blocks {
			values := quant.dequantize_iq1_s(block)
			copy(dst[i*quant.QK_K:], values[:])
		}
	case .IQ1_M:
		blocks := slice.reinterpret([]quant.Block_IQ1_M, data)
		for block, i in blocks {
			values := quant.dequantize_iq1_m(block)
			copy(dst[i*quant.QK_K:], values[:])
		}
	case .F8_E4M3:
		for bits, index in data {
			dst[index] = quant.f8_e4m3_to_f32(bits)
		}
	case .Q8_K:
		quant.dequantize_row_q8_k(slice.reinterpret([]quant.Block_Q8_K, data), dst[:cols])
	case .Q1_0:
		decode_blocks(data, dst, quant.dequantize_q1_0)
	case .Q2_0:
		decode_blocks(data, dst, quant.dequantize_q2_0)
	case .TQ1_0:
		decode_blocks(data, dst, quant.dequantize_tq1_0)
	case .TQ2_0:
		decode_blocks(data, dst, quant.dequantize_tq2_0)
	case .PTQ1_0:
		decode_blocks(data, dst, quant.dequantize_ptq1_0)
	case .PTQ1_S:
		decode_blocks(data, dst, quant.dequantize_ptq1_s)
	case .FQ0P5, .FQ0P75, .FQ1, .FQ1P25, .FQ1P5, .FQ1P75, .FQ2, .FQ2P5, .FQ3, .FQ3P5, .FQ4, .FQ4P5, .FQ5, .FQ5P5, .FQ6:
		panic("cpu: use fitq_decode_row for FITQ weights")
	case .MXFP4:
		decode_blocks(data, dst, quant.dequantize_mxfp4)
	case .NVFP4:
		decode_blocks(data, dst, quant.dequantize_nvfp4)
	case .I32, .U32:
		panic("cpu: unsupported embedding dtype")
	}
}
