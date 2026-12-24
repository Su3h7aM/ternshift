package cpu

import "core:fmt"
import "core:mem"
import "core:slice"
import "core:testing"
import "core:time"
import "../quant"
import "../tensor"

// Verification and timing for the quantized matmul kernels.
//
// The correctness cases check a dequantized f64 reference and require exact
// agreement across thread counts. Packed tiles can round differently from
// single-token passes. The timed cases print GB/s and GFLOP/s for the shapes the CPU
// backend actually runs; they are skipped in `-debug` builds, where the numbers
// would say nothing about the optimized code.

// ---------------------------------------------------------------------------
// Deterministic weight builders
// ---------------------------------------------------------------------------

// Builds a weight payload directly, without the f32 staging buffer the test
// builders need: the timed cases go up to 128000x2048 and a dequantized copy of
// that would be a gigabyte.
@(private)
make_bench_weight :: proc(dtype: tensor.DType, rows, cols: int) -> Mat_Weight {
	row_bytes := tensor.dtype_byte_size(dtype, cols)
	data := make([]u8, rows*row_bytes)
	#partial switch dtype {
	case .Q4_K:
		for &block, i in slice.reinterpret([]quant.Block_Q4_K, data) {
			block.d = quant.f32_to_f16(0.05)
			block.dmin = quant.f32_to_f16(0.01)
			for j in 0..<quant.K_SCALE_SIZE {
				block.scales[j] = u8((i*37+j*13)%256)
			}
			for j in 0..<quant.QK_K/2 {
				block.qs[j] = u8((i*53+j*29)%256)
			}
		}
	case .Q5_K:
		for &block, i in slice.reinterpret([]quant.Block_Q5_K, data) {
			block.d = quant.f32_to_f16(0.04)
			block.dmin = quant.f32_to_f16(0.008)
			for j in 0..<quant.K_SCALE_SIZE {
				block.scales[j] = u8((i*41+j*19)%256)
			}
			for j in 0..<quant.QK_K/8 {
				block.qh[j] = u8((i*61+j*7)%256)
			}
			for j in 0..<quant.QK_K/2 {
				block.qs[j] = u8((i*59+j*23)%256)
			}
		}
	case .Q6_K:
		for &block, i in slice.reinterpret([]quant.Block_Q6_K, data) {
			block.d = quant.f32_to_f16(0.03)
			for j in 0..<quant.QK_K/2 {
				block.ql[j] = u8((i*67+j*31)%256)
			}
			for j in 0..<quant.QK_K/4 {
				block.qh[j] = u8((i*71+j*37)%256)
			}
			for j in 0..<quant.QK_K/16 {
				block.scales[j] = i8(i32((i*7+j*11)%41) - 20)
			}
		}
	case .IQ4_XS:
		for &block, i in slice.reinterpret([]quant.Block_IQ4_XS, data) {
			block.d = quant.f32_to_f16(0.02)
			block.scales_h = u16((i*0x1234 + 0x4321) & 0xffff)
			for j in 0..<quant.QK_K/64 {
				block.scales_l[j] = u8((i*43+j*17)%256)
			}
			for j in 0..<quant.QK_K/2 {
				block.qs[j] = u8((i*73+j*41)%256)
			}
		}
	case .Q8_0:
		for &block, i in slice.reinterpret([]quant.Block_Q8_0, data) {
			block.d = quant.f32_to_f16(0.02)
			for j in 0..<quant.QK8_0 {
				block.qs[j] = i8(i32((i*31+j*17)%255) - 127)
			}
		}
	case .F32, .F16, .BF16, .IQ4_NL, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S, .IQ1_S, .IQ1_M, .Q8_K, .I32, .U32:
		panic("cpu: no benchmark weight builder for this dtype")
	}
	return Mat_Weight{data = data, dtype = dtype, rows = rows, cols = cols}
}

// Dequantizes the activation encoding a dtype consumes, using exactly the
// quantizer the kernels call, so the reference isolates the summation order.
@(private)
bench_activation_reference :: proc(dtype: tensor.DType, x: []f32) -> []f32 {
	cols := len(x)
	kind, _ := activation_kind(dtype)
	switch kind {
	case .Q8_K:
		blocks := make([]quant.Block_Q8_K, cols/quant.QK_K)
		defer delete(blocks)
		quantize_row_q8_k_fast(x, blocks)
		reference := make([]f32, cols)
		quant.dequantize_row_q8_k(blocks, reference)
		return reference
	case .Q8_0:
		blocks := make([]quant.Block_Q8_0, cols/quant.QK8_0)
		defer delete(blocks)
		quantize_row_q8_0_fast(x, blocks)
		reference := make([]f32, cols)
		quant.dequantize_row_q8_0(blocks, reference)
		return reference
	case .None:
		reference := make([]f32, cols)
		copy(reference, x)
		return reference
	}
	return nil
}

// Largest absolute and scale-relative deviation between a result and the
// dequantized reference, accumulated in f64 so the reference itself is exact.
@(private)
max_deviation :: proc(got, want: []f32) -> (abs_err: f32, rel_err: f32) {
	for i in 0..<len(want) {
		diff := f32(abs(f64(got[i]) - f64(want[i])))
		abs_err = max(abs_err, diff)
		rel_err = max(rel_err, diff/max(1.0, abs(want[i])))
	}
	return
}

// ---------------------------------------------------------------------------
// Equivalence with the dequantized reference
// ---------------------------------------------------------------------------

@(test)
quantized_mat_mul_matches_dequantized_reference :: proc(t: ^testing.T) {
	cols :: 512
	cases := []struct {
		rows:   int,
		tokens: int,
	} {
		{1, 1},
		{3, 1},
		{5, 1},
		{7, 1},
		{9, 1},
		{5, 3},
		{7, 7},
		{9, 17},
		{13, 64},
	}
	x := make([]f32, 64*cols)
	defer delete(x)
	fill_random(x, 307)

	pool: tensor.Thread_Pool
	testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)

	for dtype in TEST_DTYPES {
		for c in cases {
			scratch: Scratch
			testing.expect_value(t, scratch_init(&scratch, cols, c.tokens), nil)
			weight, reference := make_test_weight(dtype, c.rows, cols)
			got := make([]f32, c.tokens*c.rows)
			want := make([]f32, c.tokens*c.rows)

			mat_mul(got, weight, x, c.tokens, &scratch, &pool)
			for token in 0..<c.tokens {
				acts := bench_activation_reference(dtype, x[token*cols:(token+1)*cols])
				for n in 0..<c.rows {
					sum: f64
					for k in 0..<cols {
						sum += f64(reference[n*cols+k])*f64(acts[k])
					}
					want[token*c.rows+n] = f32(sum)
				}
				delete(acts)
			}

			abs_err, rel_err := max_deviation(got, want)
			testing.expectf(
				t,
				abs_err < 1e-4 || rel_err < 1e-4,
				"%v rows=%d tokens=%d: max_abs_err %v max_rel_err %v",
				tensor.dtype_name(dtype),
				c.rows,
				c.tokens,
				abs_err,
				rel_err,
			)

			delete(want)
			delete(got)
			delete(reference)
			delete(weight.data)
			scratch_destroy(&scratch)
		}
	}
}

@(test)
tiled_mat_mul_matches_mat_vec :: proc(t: ^testing.T) {
	cols :: 512
	x := make([]f32, 64*cols)
	defer delete(x)
	fill_random(x, 311)

	pool: tensor.Thread_Pool
	testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)

	for dtype in TEST_DTYPES {
		for rows in ([]int{1, 2, 3, 5, 7, 9, 16}) {
			for tokens in ([]int{1, 2, 3, 7, 17, 64}) {
				scratch: Scratch
				testing.expect_value(t, scratch_init(&scratch, cols, tokens), nil)
				weight, reference := make_test_weight(dtype, rows, cols)
				inline := make([]f32, tokens*rows)
				threaded := make([]f32, tokens*rows)
				want := make([]f32, rows)

				mat_mul(inline, weight, x, tokens, &scratch)
				mat_mul(threaded, weight, x, tokens, &scratch, &pool)
				expect_exact(t, threaded, inline, "threaded vs inline mat_mul")
				for token in 0..<tokens {
					mat_vec(want, weight, x[token*cols:(token+1)*cols], &scratch)
					when AVX2_KERNELS {
						if rows%8 == 0 &&
						   ((tokens >= 16 && (is_packed_k_dtype(dtype) || is_packed_q8_dtype(dtype))) ||
						    (tokens >= 8 && is_packed_iq_dtype(dtype))) {
							expect_close(t, inline[token*rows:][:rows], want, 2e-4, "packed mat_mul vs mat_vec")
							continue
						}
					}
					expect_exact(
						t,
						inline[token*rows:(token+1)*rows],
						want,
						"tiled mat_mul vs mat_vec",
					)
				}

				delete(want)
				delete(threaded)
				delete(inline)
				delete(reference)
				delete(weight.data)
				scratch_destroy(&scratch)
			}
		}
	}
}

// The four-row tiles must also be exact against the portable single-row kernels
// that mat_vec_pair shares one quantized input between.
@(test)
mat_vec_pair_is_bit_identical_to_mat_vec :: proc(t: ^testing.T) {
	cols :: 512
	x := make([]f32, cols)
	defer delete(x)
	fill_random(x, 313)

	pool: tensor.Thread_Pool
	testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)

	for rows in ([]int{1, 2, 3, 5, 7, 9, 16}) {
		scratch: Scratch
		testing.expect_value(t, scratch_init(&scratch, cols, 1), nil)
		gate, gate_ref := make_test_weight(.Q4_K, rows, cols)
		up, up_ref := make_test_weight(.Q8_0, rows, cols)

		gate_out := make([]f32, rows)
		up_out := make([]f32, rows)
		want_gate := make([]f32, rows)
		want_up := make([]f32, rows)
		mat_vec_pair(gate_out, up_out, gate, up, x, &scratch, &pool)
		mat_vec(want_gate, gate, x, &scratch)
		mat_vec(want_up, up, x, &scratch)
		expect_exact(t, gate_out, want_gate, "mat_vec_pair gate")
		expect_exact(t, up_out, want_up, "mat_vec_pair up")

		delete(want_up)
		delete(want_gate)
		delete(up_out)
		delete(gate_out)
		delete(up_ref)
		delete(up.data)
		delete(gate_ref)
		delete(gate.data)
		scratch_destroy(&scratch)
	}
}

// ---------------------------------------------------------------------------
// Allocation check
// ---------------------------------------------------------------------------

@(test)
tiled_matmul_allocates_nothing :: proc(t: ^testing.T) {
	cols :: 2048
	rows :: 2048
	tokens :: 3

	x := make([]f32, tokens*cols)
	defer delete(x)
	fill_random(x, 317)
	out := make([]f32, tokens*rows)
	defer delete(out)
	row := make([]f32, rows)
	defer delete(row)

	weight := make_bench_weight(.Q4_K, rows, cols)
	defer delete(weight.data)
	weight_b := make_bench_weight(.Q8_0, rows, cols)
	defer delete(weight_b.data)

	scratch: Scratch
	testing.expect_value(t, scratch_init(&scratch, cols, tokens), nil)
	defer scratch_destroy(&scratch)

	pool: tensor.Thread_Pool
	testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)

	// Warm up the pool handshake before tracking.
	mat_mul(out, weight, x, tokens, &scratch, &pool)
	mat_vec(row, weight, x, &scratch, &pool)
	mat_vec_pair(row, row, weight, weight_b, x[:cols], &scratch, &pool)

	track: mem.Tracking_Allocator
	mem.tracking_allocator_init(&track, context.allocator)
	defer mem.tracking_allocator_destroy(&track)
	previous_allocator := context.allocator
	context.allocator = mem.tracking_allocator(&track)

	mat_mul(out, weight, x, tokens, &scratch, &pool)
	mat_vec(row, weight, x, &scratch, &pool)
	mat_vec_pair(row, row, weight, weight_b, x[:cols], &scratch, &pool)

	context.allocator = previous_allocator
	testing.expectf(
		t,
		track.total_allocation_count == 0,
		"matmul pass made %d allocations",
		track.total_allocation_count,
	)
}

// ---------------------------------------------------------------------------
// Timed cases
// ---------------------------------------------------------------------------

@(private)
Bench_Case :: struct {
	name:   string,
	dtype:  tensor.DType,
	rows:   int,
	cols:   int,
	tokens: int,
	iters:  int,
}

@(private)
run_bench_cases :: proc(t: ^testing.T, cases: []Bench_Case) {
	pool: tensor.Thread_Pool
	testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)

	fmt.printfln(
		"%-10s %6s %6s %7s %8s %9s %9s %9s",
		"dtype",
		"rows",
		"tokens",
		"iters",
		"ms",
		"GB/s",
		"GFLOP/s",
		"weight_MiB",
	)
	for c in cases {
		weight := make_bench_weight(c.dtype, c.rows, c.cols)
		scratch: Scratch
		testing.expect_value(t, scratch_init(&scratch, c.cols, c.tokens), nil)
		x := make([]f32, c.tokens*c.cols)
		dst := make([]f32, c.tokens*c.rows)
		fill_random(x, 331)

		// One untimed pass warms the pool and pulls the weight into L3.
		mat_mul(dst, weight, x, c.tokens, &scratch, &pool)

		best := time.Duration(max(time.Duration))
		for _ in 0..<c.iters {
			start := time.tick_now()
			mat_mul(dst, weight, x, c.tokens, &scratch, &pool)
			elapsed := time.tick_since(start)
			best = min(best, elapsed)
		}

		seconds := time.duration_seconds(best)
		weight_bytes := f64(c.rows)*f64(tensor.dtype_byte_size(c.dtype, c.cols))
		flops := 2.0*f64(c.rows)*f64(c.cols)*f64(c.tokens)
		fmt.printfln(
			"%-10s %6d %6d %7d %8.3f %9.2f %9.2f %9.1f",
			tensor.dtype_name(c.dtype),
			c.rows,
			c.tokens,
			c.iters,
			seconds*1e3,
			weight_bytes/seconds/1e9,
			flops/seconds/1e9,
			weight_bytes/(1 << 20),
		)

		delete(dst)
		delete(x)
		scratch_destroy(&scratch)
		delete(weight.data)
	}
}

@(test)
quantized_matmul_throughput :: proc(t: ^testing.T) {
	if ODIN_DEBUG {
		// Timings from an unoptimized build say nothing; the same shapes run
		// under `-o:speed -microarch:native`.
		return
	}
	cases := []Bench_Case {
		{"q4_k", .Q4_K, 7680, 2048, 1, 30},
		{"q4_k", .Q4_K, 7680, 2048, 512, 5},
		{"q5_k", .Q5_K, 2048, 7680, 1, 30},
		{"q5_k", .Q5_K, 2048, 7680, 512, 5},
		{"q6_k", .Q6_K, 128000, 2048, 1, 5},
		{"iq4_xs", .IQ4_XS, 512, 2048, 1, 200},
		{"iq4_xs", .IQ4_XS, 512, 2048, 64, 50},
		{"q8_0", .Q8_0, 4096, 2048, 1, 30},
	}
	fmt.printfln("--- 8 threads, weight bytes streamed once per token tile ---")
	run_bench_cases(t, cases)
}

// The pool path only runs above the dispatch threshold, so the odd-row and
// odd-token tails are exercised on a matrix large enough to spread over the
// workers: 513 rows is 128 full four-row tiles plus a one-row tail.
@(test)
large_tiled_mat_mul_handles_ragged_tiles :: proc(t: ^testing.T) {
	cols :: 2048
	rows :: 513
	tokens :: 11
	x := make([]f32, tokens*cols)
	defer delete(x)
	fill_random(x, 337)

	pool: tensor.Thread_Pool
	testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)

	scratch: Scratch
	testing.expect_value(t, scratch_init(&scratch, cols, tokens), nil)
	defer scratch_destroy(&scratch)

	for dtype in ([]tensor.DType{.Q4_K, .Q5_K, .Q6_K, .Q8_0, .F32}) {
		weight, reference := make_test_weight(dtype, rows, cols)
		threaded := make([]f32, tokens*rows)
		inline := make([]f32, tokens*rows)
		want := make([]f32, rows)

		mat_mul(threaded, weight, x, tokens, &scratch, &pool)
		mat_mul(inline, weight, x, tokens, &scratch)
		expect_exact(t, threaded, inline, "large threaded mat_mul")
		for token in 0..<tokens {
			mat_vec(want, weight, x[token*cols:(token+1)*cols], &scratch)
			expect_exact(
				t,
				threaded[token*rows:(token+1)*rows],
				want,
				"large tiled mat_mul vs mat_vec",
			)
		}

		delete(want)
		delete(inline)
		delete(threaded)
		delete(reference)
		delete(weight.data)
	}
}
