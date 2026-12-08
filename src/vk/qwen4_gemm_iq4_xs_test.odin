package vk

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import "../cpu"
import "../quant"

Qwen4_GEMM_IQ4_XS_Params :: struct #packed {
	rows:   u32,
	cols:   u32,
	tokens: u32,
}

QWEN4_GEMM_IQ4_XS_ROWS_PER_GROUP :: 128
QWEN4_GEMM_IQ4_XS_TOKENS_PER_GROUP :: 64
QWEN4_GEMM_IQ4_XS_WARMUP_DISPATCHES :: 8
QWEN4_GEMM_IQ4_XS_BENCH_DISPATCHES :: 8
QWEN4_GEMM_IQ4_XS_BENCH_PASSES :: 3

qwen4_gemm_iq4_xs_dispatch :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	rows, cols, tokens: int,
) {
	params := Qwen4_GEMM_IQ4_XS_Params{u32(rows), u32(cols), u32(tokens)}
	cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	cmd_dispatch(
		command,
		u32((rows + QWEN4_GEMM_IQ4_XS_ROWS_PER_GROUP - 1) / QWEN4_GEMM_IQ4_XS_ROWS_PER_GROUP),
		u32((tokens + QWEN4_GEMM_IQ4_XS_TOKENS_PER_GROUP - 1) / QWEN4_GEMM_IQ4_XS_TOKENS_PER_GROUP),
	)
}

qwen4_gemm_iq4_xs_fill_weights :: proc(weights: []quant.Block_IQ4_XS) {
	for &block, i in weights {
		block.d = quant.f32_to_f16(0.000244140625 + f32(i % 5) * 0.0000152587890625)
		block.scales_h = u16((i * 0x1b3d) & 0xffff)
		for &scale, j in block.scales_l {
			scale = u8((i*7 + j*13 + 21) & 0xff)
		}
		for &q, j in block.qs {
			q = u8((i*31 + j*17 + 0x6d) & 0xff)
		}
	}
}

qwen4_gemm_iq4_xs_case :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Qwen4_Test_Pipeline,
	weights: []u8,
	x: []f32,
	want: []f32,
	rows, cols, tokens: int,
) {
	weight_buffer, weight_ok := qwen4_upload_raw(t, ctx, weights, GEMV_WEIGHT_TAIL_BYTES)
	if !weight_ok {
		return
	}
	defer destroy_buffer(ctx, &weight_buffer)
	x_buffer, x_ok := qwen4_upload_f32(t, ctx, x)
	if !x_ok {
		return
	}
	defer destroy_buffer(ctx, &x_buffer)
	y_buffer, y_ok := qwen4_buffer_create(t, ctx, u64(tokens*rows*size_of(f32)), .Device_Local)
	if !y_ok {
		return
	}
	defer destroy_buffer(ctx, &y_buffer)

	command, command_err := cmd_begin(ctx)
	if command_err != .None {
		testing.expectf(t, false, "IQ4_XS GEMM cmd_begin: %s", vk_error_string(command_err))
		return
	}
	cmd_bind_pipeline(&command, &pipeline.pipeline)
	if bind_err := cmd_bind_buffers(&command, pipeline.set, []^Buffer{&weight_buffer, &x_buffer, &y_buffer}); bind_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "IQ4_XS GEMM bind: %s", vk_error_string(bind_err))
		return
	}
	qwen4_gemm_iq4_xs_dispatch(&command, &pipeline.pipeline, rows, cols, tokens)
	if submit_err := cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "IQ4_XS GEMM submit: %s", vk_error_string(submit_err))
		return
	}

	got, got_ok := qwen4_download_f32(t, ctx, &y_buffer, tokens*rows)
	if !got_ok {
		return
	}
	defer delete(got)
	max_rel_error: f32
	worst := 0
	for value, i in got {
		rel_error := math.abs(value-want[i]) / math.max(math.abs(want[i]), 1.0)
		if rel_error > max_rel_error {
			max_rel_error = rel_error
			worst = i
		}
	}
	fmt.printfln("IQ4_XS GEMM %dx%d T=%d: max_rel_err=%v at %d", rows, cols, tokens, max_rel_error, worst)
	testing.expectf(
		t,
		max_rel_error <= 1e-4,
		"IQ4_XS GEMM %dx%d T=%d max_rel_err=%v at %d (got %v, want %v)",
		rows,
		cols,
		tokens,
		max_rel_error,
		worst,
		got[worst],
		want[worst],
	)
}

qwen4_gemm_iq4_xs_benchmark :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Qwen4_Test_Pipeline,
	weights: []u8,
	rows, cols, tokens: int,
) {
	weight_buffer, weight_ok := qwen4_upload_raw(t, ctx, weights, GEMV_WEIGHT_TAIL_BYTES)
	if !weight_ok {
		return
	}
	defer destroy_buffer(ctx, &weight_buffer)
	x := make([]f32, tokens*cols)
	defer delete(x)
	qwen4_fill_activations(x)
	x_buffer, x_ok := qwen4_upload_f32(t, ctx, x)
	if !x_ok {
		return
	}
	defer destroy_buffer(ctx, &x_buffer)
	y_buffer, y_ok := qwen4_buffer_create(t, ctx, u64(tokens*rows*size_of(f32)), .Device_Local)
	if !y_ok {
		return
	}
	defer destroy_buffer(ctx, &y_buffer)
	queries, query_err := create_timestamp_queries(ctx, u32(2*QWEN4_GEMM_IQ4_XS_BENCH_PASSES))
	if query_err != .None {
		testing.expectf(t, false, "IQ4_XS GEMM timestamp pool: %s", vk_error_string(query_err))
		return
	}
	defer destroy_timestamp_queries(ctx, &queries)
	if !queries.valid {
		fmt.printfln("IQ4_XS GEMM %dx%d T=%d: timestamps unavailable", rows, cols, tokens)
		return
	}

	command, command_err := cmd_begin(ctx)
	if command_err != .None {
		testing.expectf(t, false, "IQ4_XS GEMM benchmark cmd_begin: %s", vk_error_string(command_err))
		return
	}
	cmd_reset_timestamps(&command, &queries)
	cmd_bind_pipeline(&command, &pipeline.pipeline)
	if bind_err := cmd_bind_buffers(&command, pipeline.set, []^Buffer{&weight_buffer, &x_buffer, &y_buffer}); bind_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "IQ4_XS GEMM benchmark bind: %s", vk_error_string(bind_err))
		return
	}
	for _ in 0..<QWEN4_GEMM_IQ4_XS_WARMUP_DISPATCHES {
		qwen4_gemm_iq4_xs_dispatch(&command, &pipeline.pipeline, rows, cols, tokens)
	}
	for pass in 0..<QWEN4_GEMM_IQ4_XS_BENCH_PASSES {
		cmd_write_timestamp(&command, &queries, u32(2*pass))
		for _ in 0..<QWEN4_GEMM_IQ4_XS_BENCH_DISPATCHES {
			qwen4_gemm_iq4_xs_dispatch(&command, &pipeline.pipeline, rows, cols, tokens)
		}
		cmd_write_timestamp(&command, &queries, u32(2*pass+1))
	}
	if submit_err := cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "IQ4_XS GEMM benchmark submit: %s", vk_error_string(submit_err))
		return
	}

	best_ns := u64(0)
	for pass in 0..<QWEN4_GEMM_IQ4_XS_BENCH_PASSES {
		elapsed, elapsed_err := elapsed_ns(ctx, queries, u32(2*pass), u32(2*pass+1))
		if elapsed_err != .None {
			testing.expectf(t, false, "IQ4_XS GEMM timestamp read: %s", vk_error_string(elapsed_err))
			return
		}
		if elapsed > 0 && (best_ns == 0 || elapsed < best_ns) {
			best_ns = elapsed
		}
	}
	testing.expectf(t, best_ns > 0, "IQ4_XS GEMM %dx%d T=%d needs positive GPU duration", rows, cols, tokens)
	if best_ns == 0 {
		return
	}
	ms := f64(best_ns) / f64(QWEN4_GEMM_IQ4_XS_BENCH_DISPATCHES) / 1.0e6
	tflops := 2.0 * f64(rows) * f64(cols) * f64(tokens) * f64(QWEN4_GEMM_IQ4_XS_BENCH_DISPATCHES) / (f64(best_ns) * 1000.0)
	fmt.printfln("IQ4_XS GEMM %dx%d T=%d: %.3f ms, %.3f TFLOP/s", rows, cols, tokens, ms, tflops)
}

@(test)
qwen4_gemm_iq4_xs_matches_cpu_for_prefill_tails :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping IQ4_XS GEMM correctness: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	if ctx.caps.subgroup_size != 64 {
		fmt.printfln("skipping Wave64 IQ4_XS GEMM on subgroup size %d", ctx.caps.subgroup_size)
		return
	}
	pipeline, ok := qwen4_pipeline_create(t, &ctx, "qwen4_gemm_iq4_xs.spv", 3, u32(size_of(Qwen4_GEMM_IQ4_XS_Params)))
	if !ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)

	shapes := [4]struct{ rows, cols: int }{
		{512, 2048},
		{2048, 512},
		{4096, 2048},
		{513, 2048},
	}
	token_counts := [5]int{1, 4, 16, 64, 128}
	for shape in shapes {
		blocks := make([]quant.Block_IQ4_XS, shape.rows*shape.cols/quant.QK_K)
		qwen4_gemm_iq4_xs_fill_weights(blocks)
		weight_bytes := slice.to_bytes(blocks)
		decoded := make([]f32, shape.rows*shape.cols)
		quant.dequantize_row_iq4_xs(blocks, decoded)
		weight := cpu.Mat_Weight{data = slice.to_bytes(decoded), dtype = .F32, rows = shape.rows, cols = shape.cols}
		for tokens in token_counts {
			x := make([]f32, tokens*shape.cols)
			qwen4_fill_activations(x)
			want := make([]f32, tokens*shape.rows)
			scratch: cpu.Scratch
			if scratch_err := cpu.scratch_init(&scratch, shape.cols, tokens); scratch_err != nil {
				testing.expectf(t, false, "IQ4_XS GEMM cpu scratch: %v", scratch_err)
				delete(x)
				delete(want)
				delete(decoded)
				delete(blocks)
				return
			}
			cpu.mat_mul(want, weight, x, tokens, &scratch)
			cpu.scratch_destroy(&scratch)
			qwen4_gemm_iq4_xs_case(t, &ctx, &pipeline, weight_bytes, x, want, shape.rows, shape.cols, tokens)
			delete(want)
			delete(x)
		}
		delete(decoded)
		delete(blocks)
	}
}

@(test)
qwen4_gemm_iq4_xs_timestamp_benchmark :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping IQ4_XS GEMM benchmark: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	if ctx.caps.subgroup_size != 64 {
		fmt.printfln("skipping Wave64 IQ4_XS GEMM benchmark on subgroup size %d", ctx.caps.subgroup_size)
		return
	}
	fmt.printfln("IQ4_XS GEMM benchmark device: %s", device_name(&ctx))
	pipeline, ok := qwen4_pipeline_create(t, &ctx, "qwen4_gemm_iq4_xs.spv", 3, u32(size_of(Qwen4_GEMM_IQ4_XS_Params)))
	if !ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)

	benchmark_shapes := [2]struct{ rows, cols: int }{{512, 2048}, {4096, 2048}}
	benchmark_tokens := [5]int{4, 16, 64, 128, 512}
	for shape, i in benchmark_shapes {
		blocks := make([]quant.Block_IQ4_XS, shape.rows*shape.cols/quant.QK_K)
		qwen4_gemm_iq4_xs_fill_weights(blocks)
		for tokens, j in benchmark_tokens {
			if (i == 0 && j < 3) || (i == 1 && j >= 3) {
				qwen4_gemm_iq4_xs_benchmark(t, &ctx, &pipeline, slice.to_bytes(blocks), shape.rows, shape.cols, tokens)
			}
		}
		delete(blocks)
	}
}
