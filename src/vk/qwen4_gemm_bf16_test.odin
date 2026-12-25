package vk

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import "../cpu"
import "../quant"
import "../tensor"

QWEN4_GEMM_BF16_ROWS_PER_GROUP :: 128
QWEN4_GEMM_BF16_TOKENS_PER_GROUP :: 64

qwen4_gemm_bf16_dispatch :: proc(command: ^Command, pipeline: ^Compute_Pipeline, rows, cols, tokens: int) {
	params := Gemm_Params{rows = u32(rows), cols = u32(cols), tokens = u32(tokens)}
	cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	cmd_dispatch(
		command,
		u32((rows + QWEN4_GEMM_BF16_ROWS_PER_GROUP - 1) / QWEN4_GEMM_BF16_ROWS_PER_GROUP),
		u32((tokens + QWEN4_GEMM_BF16_TOKENS_PER_GROUP - 1) / QWEN4_GEMM_BF16_TOKENS_PER_GROUP),
	)
}

qwen4_gemm_bf16_case :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Qwen4_Test_Pipeline,
	weights: []u8,
	x, want: []f32,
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
		testing.expectf(t, false, "BF16 GEMM cmd_begin: %s", vk_error_string(command_err))
		return
	}
	cmd_bind_pipeline(&command, &pipeline.pipeline)
	if bind_err := cmd_bind_buffers(&command, pipeline.set, []^Buffer{&weight_buffer, &x_buffer, &y_buffer}); bind_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "BF16 GEMM bind: %s", vk_error_string(bind_err))
		return
	}
	qwen4_gemm_bf16_dispatch(&command, &pipeline.pipeline, rows, cols, tokens)
	if submit_err := cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "BF16 GEMM submit: %s", vk_error_string(submit_err))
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
	fmt.printfln("BF16 GEMM %dx%d T=%d: max_rel_err=%v at %d", rows, cols, tokens, max_rel_error, worst)
	testing.expectf(t, max_rel_error <= 1e-4, "BF16 GEMM %dx%d T=%d max_rel_err=%v at %d", rows, cols, tokens, max_rel_error, worst)
}

@(test)
qwen4_gemm_bf16_matches_cpu_for_prefill_tails :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping BF16 GEMM correctness: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	pipeline, ok := qwen4_pipeline_create(t, &ctx, "gemm_bf16.spv", 3, u32(size_of(Gemm_Params)))
	if !ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)
	pool: tensor.Thread_Pool
	gemm_reference_pool_init(t, &pool)
	defer tensor.thread_pool_destroy(&pool)
	shapes := [3]struct{ rows, cols: int }{{4096, 2048}, {2048, 4096}, {513, 2048}}
	token_counts := [4]int{1, 4, 17, 128}
	for shape in shapes {
		bf16 := make([]u16, shape.rows*shape.cols)
		qwen4_fill_bf16_weights(bf16)
		weight_bytes := slice.to_bytes(bf16)
		decoded := make([]f32, len(bf16))
		for value, i in bf16 {
			decoded[i] = quant.bf16_to_f32(value)
		}
		weight := cpu.Mat_Weight{data = slice.to_bytes(decoded), dtype = .F32, rows = shape.rows, cols = shape.cols}
		for tokens in token_counts {
			x := make([]f32, tokens*shape.cols)
			qwen4_fill_activations(x)
			want := make([]f32, tokens*shape.rows)
			scratch: cpu.Scratch
			if scratch_err := cpu.scratch_init(&scratch, shape.cols, tokens); scratch_err != nil {
				testing.expectf(t, false, "BF16 GEMM cpu scratch: %v", scratch_err)
				delete(x)
				delete(want)
				return
			}
			cpu.mat_mul(want, weight, x, tokens, &scratch, &pool)
			cpu.scratch_destroy(&scratch)
			qwen4_gemm_bf16_case(t, &ctx, &pipeline, weight_bytes, x, want, shape.rows, shape.cols, tokens)
			delete(want)
			delete(x)
		}
		delete(decoded)
		delete(bf16)
	}
}
