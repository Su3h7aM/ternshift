package vk

import "core:fmt"
import "core:math"
import "core:os"
import "core:slice"
import "core:testing"
import "../cpu"
import "../quant"
import "../tensor"

QWEN4_GEMM_Q8_0_ROWS_PER_GROUP :: 128
QWEN4_GEMM_Q8_0_TOKENS_PER_GROUP :: 64

// gemm_reference_pool_init threads the CPU reference products, which dominate
// the GEMM parity tests. Pooled mat_mul output is identical to the inline one
// (cpu.mat_mul_threaded_matches_inline).
gemm_reference_pool_init :: proc(t: ^testing.T, pool: ^tensor.Thread_Pool) {
	err := tensor.thread_pool_init(pool, clamp(os.get_processor_core_count(), 1, 16))
	testing.expect_value(t, err, tensor.Pool_Error.None)
}

qwen4_gemm_q8_0_dispatch :: proc(
	command: ^Command,
	pipeline: ^Compute_Pipeline,
	rows, cols, tokens: int,
) {
	params := Gemm_Params{rows = u32(rows), cols = u32(cols), tokens = u32(tokens)}
	cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	cmd_dispatch(
		command,
		u32((rows + QWEN4_GEMM_Q8_0_ROWS_PER_GROUP - 1) / QWEN4_GEMM_Q8_0_ROWS_PER_GROUP),
		u32((tokens + QWEN4_GEMM_Q8_0_TOKENS_PER_GROUP - 1) / QWEN4_GEMM_Q8_0_TOKENS_PER_GROUP),
	)
}

qwen4_gemm_q8_0_case :: proc(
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
		testing.expectf(t, false, "Q8_0 GEMM cmd_begin: %s", vk_error_string(command_err))
		return
	}
	cmd_bind_pipeline(&command, &pipeline.pipeline)
	if bind_err := cmd_bind_buffers(
		&command,
		pipeline.set,
		[]^Buffer{&weight_buffer, &x_buffer, &y_buffer},
	); bind_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "Q8_0 GEMM bind: %s", vk_error_string(bind_err))
		return
	}
	qwen4_gemm_q8_0_dispatch(&command, &pipeline.pipeline, rows, cols, tokens)
	if submit_err := cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "Q8_0 GEMM submit: %s", vk_error_string(submit_err))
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
	fmt.printfln("Q8_0 GEMM %dx%d T=%d: max_rel_err=%v at %d", rows, cols, tokens, max_rel_error, worst)
	testing.expectf(
		t,
		max_rel_error <= 1e-4,
		"Q8_0 GEMM %dx%d T=%d max_rel_err=%v at %d (got %v, want %v)",
		rows,
		cols,
		tokens,
		max_rel_error,
		worst,
		got[worst],
		want[worst],
	)
}

@(test)
qwen4_gemm_q8_0_matches_cpu_for_prefill_tails :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Q8_0 GEMM correctness: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	pipeline, ok := qwen4_pipeline_create(
		t,
		&ctx,
		"gemm_q8_0.spv",
		3,
		u32(size_of(Gemm_Params)),
	)
	if !ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)

	pool: tensor.Thread_Pool
	gemm_reference_pool_init(t, &pool)
	defer tensor.thread_pool_destroy(&pool)
	shapes := [3]struct{ rows, cols: int }{
		{4096, 2048},
		{2048, 4096},
		{513, 2048},
	}
	token_counts := [4]int{1, 4, 17, 128}
	for shape in shapes {
		blocks := make([]quant.Block_Q8_0, shape.rows*shape.cols/quant.QK8_0)
		qwen4_fill_q8_weights(blocks)
		weight_bytes := qwen4_gpu_q8_bytes(t, blocks)
		decoded := make([]f32, shape.rows*shape.cols)
		quant.dequantize_row_q8_0(blocks, decoded)
		weight := cpu.Mat_Weight{
			data  = slice.to_bytes(decoded),
			dtype = .F32,
			rows  = shape.rows,
			cols  = shape.cols,
		}
		for tokens in token_counts {
			x := make([]f32, tokens*shape.cols)
			qwen4_fill_activations(x)
			want := make([]f32, tokens*shape.rows)
			scratch: cpu.Scratch
			if scratch_err := cpu.scratch_init(&scratch, shape.cols, tokens); scratch_err != nil {
				testing.expectf(t, false, "Q8_0 GEMM cpu scratch: %v", scratch_err)
				delete(x)
				delete(want)
				delete(decoded)
				delete(weight_bytes)
				delete(blocks)
				return
			}
			cpu.mat_mul(want, weight, x, tokens, &scratch, &pool)
			cpu.scratch_destroy(&scratch)
			qwen4_gemm_q8_0_case(
				t,
				&ctx,
				&pipeline,
				weight_bytes,
				x,
				want,
				shape.rows,
				shape.cols,
				tokens,
			)
			delete(want)
			delete(x)
		}
		delete(decoded)
		delete(weight_bytes)
		delete(blocks)
	}
}
