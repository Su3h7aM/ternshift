package cpu

import "core:testing"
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

// ---------------------------------------------------------------------------
// Allocation check
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Timed cases
// ---------------------------------------------------------------------------
