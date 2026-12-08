package cpu

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:testing"
import "core:time"
import "../quant"
import "../tensor"

@(private)
REPACK_TEST_SIDECAR_PATH :: "/tmp/ternshift_repack_q4_k_test.tsrepack"

// Random but valid Q4_K payload. d and dmin stay in a small positive range so the
// f16 values are finite, and every scale, minimum and nibble byte is exercised.
@(private)
repack_test_q4_k_bytes :: proc(rows, cols: int, seed: u32) -> []u8 {
	blocks_per_row := cols/quant.QK_K
	bytes := make([]u8, rows*blocks_per_row*size_of(quant.Block_Q4_K))
	blocks := slice.reinterpret([]quant.Block_Q4_K, bytes)
	state := seed
	for &block in blocks {
		state = state*1664525 + 1013904223
		block.d = quant.f32_to_f16(0.001 + 0.05*f32(state>>24)/255.0)
		state = state*1664525 + 1013904223
		block.dmin = quant.f32_to_f16(0.001 + 0.05*f32(state>>24)/255.0)
		for &value in block.scales {
			state = state*1664525 + 1013904223
			value = u8(state >> 24)
		}
		for &value in block.qs {
			state = state*1664525 + 1013904223
			value = u8(state >> 24)
		}
	}
	return bytes
}

// Largest absolute difference, relative to the largest reference magnitude.
@(private)
repack_test_max_rel_err :: proc(got, want: []f32) -> f32 {
	scale := f32(0)
	for value in want {
		scale = max(scale, math.abs(value))
	}
	scale = max(scale, f32(1e-6))
	worst := f32(0)
	for i in 0..<len(want) {
		worst = max(worst, math.abs(got[i]-want[i]))
	}
	return worst/scale
}

@(test)
repack_q4_k_matches_mat_mul :: proc(t: ^testing.T) {
	cases := [?][3]int{{64, 512, 1}, {64, 512, 7}, {64, 512, 32}, {256, 2048, 16}, {256, 2048, 5}}
	for c in cases {
		rows, cols, tokens := c[0], c[1], c[2]
		nb := cols/quant.QK_K

		raw := repack_test_q4_k_bytes(rows, cols, u32(1000 + rows + cols + tokens))
		defer delete(raw)
		weight := Mat_Weight{data = raw, dtype = .Q4_K, rows = rows, cols = cols}

		x := make([]f32, tokens*cols)
		defer delete(x)
		fill_random(x, u32(77 + tokens))

		want := make([]f32, tokens*rows)
		defer delete(want)
		scratch: Scratch
		testing.expect_value(t, scratch_init(&scratch, cols, tokens), nil)
		mat_mul(want, weight, x, tokens, &scratch)
		scratch_destroy(&scratch)

		repacked, err := repack_q4_k_from_raw(raw, rows, cols)
		testing.expect_value(t, err, Repack_Error.None)
		defer repacked_q4_k_destroy(&repacked)

		xq := make([]quant.Block_Q8_K, tokens*nb)
		defer delete(xq)
		repack_quantize_rows(x, tokens, cols, xq)

		got := make([]f32, tokens*rows)
		defer delete(got)
		mat_mul_q4_k_repacked(got, repacked, xq, tokens)

		portable := make([]f32, tokens*rows)
		defer delete(portable)
		mat_mul_q4_k_repacked_portable(portable, repacked, xq, tokens)

		err_rel := repack_test_max_rel_err(got, want)
		testing.expectf(
			t,
			err_rel <= 1e-4,
			"rows=%d cols=%d tokens=%d: max_rel_err %v > 1e-4",
			rows,
			cols,
			tokens,
			err_rel,
		)
		err_portable := repack_test_max_rel_err(portable, want)
		testing.expectf(
			t,
			err_portable <= 1e-4,
			"portable rows=%d cols=%d tokens=%d: max_rel_err %v > 1e-4",
			rows,
			cols,
			tokens,
			err_portable,
		)
		testing.expectf(
			t,
			repack_test_max_rel_err(got, portable) <= 1e-5,
			"rows=%d cols=%d tokens=%d: avx2 and portable kernels disagree",
			rows,
			cols,
			tokens,
		)
	}
}

@(test)
repack_q4_k_threaded_matches_inline :: proc(t: ^testing.T) {
	rows, cols, tokens := 256, 2048, 13
	raw := repack_test_q4_k_bytes(rows, cols, 4242)
	defer delete(raw)
	repacked, err := repack_q4_k_from_raw(raw, rows, cols)
	testing.expect_value(t, err, Repack_Error.None)
	defer repacked_q4_k_destroy(&repacked)

	x := make([]f32, tokens*cols)
	defer delete(x)
	fill_random(x, 9)
	xq := make([]quant.Block_Q8_K, tokens*cols/quant.QK_K)
	defer delete(xq)
	repack_quantize_rows(x, tokens, cols, xq)

	inline_out := make([]f32, tokens*rows)
	defer delete(inline_out)
	mat_mul_q4_k_repacked(inline_out, repacked, xq, tokens)

	pool: tensor.Thread_Pool
	testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)

	threaded := make([]f32, tokens*rows)
	defer delete(threaded)
	mat_mul_q4_k_repacked(threaded, repacked, xq, tokens, &pool)
	expect_exact(t, threaded, inline_out, "threaded repacked matmul")
}

@(test)
repack_q4_k_rejects_bad_shapes :: proc(t: ^testing.T) {
	raw := repack_test_q4_k_bytes(8, 256, 5)
	defer delete(raw)

	_, err_rows := repack_q4_k_from_raw(raw, 7, 256)
	testing.expect_value(t, err_rows, Repack_Error.Invalid_Shape)

	_, err_cols := repack_q4_k_from_raw(raw, 8, 100)
	testing.expect_value(t, err_cols, Repack_Error.Invalid_Shape)

	_, err_size := repack_q4_k_from_raw(raw[:len(raw)-144], 8, 256)
	testing.expect_value(t, err_size, Repack_Error.Bad_Source_Size)
}

@(test)
repack_q4_k_sidecar_mmap_roundtrip :: proc(t: ^testing.T) {
	rows, cols, tokens := 64, 512, 3
	raw := repack_test_q4_k_bytes(rows, cols, 31337)
	defer delete(raw)
	built, err := repack_q4_k_from_raw(raw, rows, cols)
	testing.expect_value(t, err, Repack_Error.None)
	defer repacked_q4_k_destroy(&built)

	source_size := u64(len(raw))
	source_mtime: i64 = 1_767_225_600_123_456_789
	testing.expect_value(
		t,
		repack_sidecar_write(REPACK_TEST_SIDECAR_PATH, built, source_size, source_mtime),
		Repack_Error.None,
	)
	defer os.remove(REPACK_TEST_SIDECAR_PATH)

	mapped, open_err := repack_sidecar_mmap_open(REPACK_TEST_SIDECAR_PATH, source_size, source_mtime)
	testing.expect_value(t, open_err, Repack_Error.None)
	defer repacked_q4_k_destroy(&mapped)
	testing.expect(t, mapped.mapping != nil, "sidecar records should alias a mapping")
	testing.expect_value(t, mapped.rows, rows)
	testing.expect_value(t, mapped.cols, cols)
	testing.expect(
		t,
		slice.equal(slice.reinterpret([]u8, built.blocks), slice.reinterpret([]u8, mapped.blocks)),
		"sidecar records differ from the built records",
	)

	x := make([]f32, tokens*cols)
	defer delete(x)
	fill_random(x, 123)
	xq := make([]quant.Block_Q8_K, tokens*cols/quant.QK_K)
	defer delete(xq)
	repack_quantize_rows(x, tokens, cols, xq)
	from_heap := make([]f32, tokens*rows)
	defer delete(from_heap)
	from_map := make([]f32, tokens*rows)
	defer delete(from_map)
	mat_mul_q4_k_repacked(from_heap, built, xq, tokens)
	mat_mul_q4_k_repacked(from_map, mapped, xq, tokens)
	expect_exact(t, from_map, from_heap, "mapped sidecar matmul")

	_, stale_size := repack_sidecar_mmap_open(REPACK_TEST_SIDECAR_PATH, source_size+1, source_mtime)
	testing.expect_value(t, stale_size, Repack_Error.Bad_Sidecar)
	_, stale_mtime := repack_sidecar_mmap_open(REPACK_TEST_SIDECAR_PATH, source_size, source_mtime+1)
	testing.expect_value(t, stale_mtime, Repack_Error.Bad_Sidecar)
}

// Compares the interleaved kernel with cpu.mat_mul on the decode and prefill shapes
// of a 7680 x 2048 Q4_K matrix. Skipped in -debug builds, where the numbers mean
// nothing. Run with -o:speed -microarch:native -no-bounds-check.
@(test)
repack_q4_k_prefill_throughput :: proc(t: ^testing.T) {
	if ODIN_DEBUG {
		return
	}
	rows, cols :: 7680, 2048
	pool: tensor.Thread_Pool
	testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)

	raw_weight := make_bench_weight(.Q4_K, rows, cols)
	defer delete(raw_weight.data)
	repacked, err := repack_q4_k_from_raw(raw_weight.data, rows, cols)
	testing.expect_value(t, err, Repack_Error.None)
	defer repacked_q4_k_destroy(&repacked)

	fmt.printfln(
		"%-16s %6s %8s %9s %9s %9s",
		"kernel",
		"tokens",
		"ms",
		"GB/s",
		"GFLOP/s",
		"max_rel",
	)
	for tokens in ([2]int{512, 1}) {
		iters := tokens == 1 ? 50 : 5
		x := make([]f32, tokens*cols)
		defer delete(x)
		fill_random(x, 331)
		xq := make([]quant.Block_Q8_K, tokens*cols/quant.QK_K)
		defer delete(xq)
		want := make([]f32, tokens*rows)
		defer delete(want)
		got := make([]f32, tokens*rows)
		defer delete(got)

		scratch: Scratch
		testing.expect_value(t, scratch_init(&scratch, cols, tokens), nil)
		defer scratch_destroy(&scratch)

		mat_mul(want, raw_weight, x, tokens, &scratch, &pool)
		best_cpu := time.Duration(max(time.Duration))
		for _ in 0..<iters {
			start := time.tick_now()
			mat_mul(want, raw_weight, x, tokens, &scratch, &pool)
			best_cpu = min(best_cpu, time.tick_since(start))
		}

		repack_quantize_rows(x, tokens, cols, xq, &pool)
		mat_mul_q4_k_repacked(got, repacked, xq, tokens, &pool)
		best_repack := time.Duration(max(time.Duration))
		for _ in 0..<iters {
			start := time.tick_now()
			repack_quantize_rows(x, tokens, cols, xq, &pool)
			mat_mul_q4_k_repacked(got, repacked, xq, tokens, &pool)
			best_repack = min(best_repack, time.tick_since(start))
		}

		flops := 2.0*f64(rows)*f64(cols)*f64(tokens)
		raw_bytes := f64(len(raw_weight.data))
		repack_bytes := f64(len(repacked.blocks)*size_of(Repacked_Q4_K_Block))
		err_rel := repack_test_max_rel_err(got, want)
		testing.expectf(t, err_rel <= 1e-4, "bench parity max_rel_err %v > 1e-4", err_rel)

		s_cpu := time.duration_seconds(best_cpu)
		s_repack := time.duration_seconds(best_repack)
		fmt.printfln(
			"%-16s %6d %8.3f %9.2f %9.2f %9s",
			"cpu.mat_mul",
			tokens,
			s_cpu*1e3,
			raw_bytes/s_cpu/1e9,
			flops/s_cpu/1e9,
			"-",
		)
		fmt.printfln(
			"%-16s %6d %8.3f %9.2f %9.2f %9.2e",
			"q4_k_8x repacked",
			tokens,
			s_repack*1e3,
			repack_bytes/s_repack/1e9,
			flops/s_repack/1e9,
			err_rel,
		)
	}
}
