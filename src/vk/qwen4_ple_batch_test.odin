package vk

// Parity and benchmark tests for the batched Wave64 PLE shader
// (shaders/qwen4_ple_batch.comp): T causal tokens through
// cpu.qwen4_ple_gate_values plus cpu.qwen4_ple_finish run sequentially
// token-by-token is the reference. The batch shader must reproduce it
// within 1e-5 max_rel_err, copy the pre-window history into the snapshot
// buffer bit-exactly when snapshot_enabled is set (MTP rollback image),
// and leave the final nine-column history at the post-batch state.

import "core:fmt"
import "core:math"
import "core:testing"
import "../cpu"

Qwen4_PLE_Batch_Params :: struct #packed {
	operation:         u32,
	streams:           u32,
	width:             u32,
	kernel_size:       u32,
	dilation:          u32,
	tokens:            u32,
	snapshot_enabled:  u32,
	eps:               f32,
}

#assert(size_of(Qwen4_PLE_Batch_Params) == 32)

QWEN4_PLE_BATCH_TOLERANCE :: f32(1.0e-5)
QWEN4_PLE_BATCH_PASSES :: 3
QWEN4_PLE_BATCH_REPS :: 20
QWEN4_PLE_BATCH_SENTINEL :: f32(777.0)

qwen4_ple_batch_expect_close :: proc(t: ^testing.T, got, want: []f32, label: string) {
	if len(got) != len(want) {
		testing.expectf(t, false, "%s: got %d values, want %d", label, len(got), len(want))
		return
	}
	max_abs_error: f32
	max_rel_error: f32
	worst := 0
	for i in 0..<len(want) {
		abs_error := math.abs(got[i] - want[i])
		// Floor the relative scale at 1.0, as in the GEMM parity helpers:
		// near-zero outputs arise from cancellation, and a 1e-3 floor would
		// fail on ~1e-8 absolute rounding noise alone.
		rel_error := abs_error / math.max(math.abs(want[i]), 1.0)
		max_abs_error = math.max(max_abs_error, abs_error)
		if rel_error > max_rel_error {
			max_rel_error = rel_error
			worst = i
		}
	}
	fmt.printfln("%s: max_abs_err=%v max_rel_err=%v at %d", label, max_abs_error, max_rel_error, worst)
	testing.expectf(
		t,
		max_rel_error <= QWEN4_PLE_BATCH_TOLERANCE,
		"%s: max_rel_err=%v at %d exceeds %v (got %v, want %v)",
		label,
		max_rel_error,
		worst,
		QWEN4_PLE_BATCH_TOLERANCE,
		got[worst],
		want[worst],
	)
}

qwen4_ple_batch_expect_exact :: proc(t: ^testing.T, got, want: []f32, label: string) {
	if len(got) != len(want) {
		testing.expectf(t, false, "%s: got %d values, want %d", label, len(got), len(want))
		return
	}
	mismatches := 0
	worst := 0
	for i in 0..<len(want) {
		if got[i] != want[i] {
			if mismatches == 0 {
				worst = i
			}
			mismatches += 1
		}
	}
	fmt.printfln("%s: exact mismatches=%d", label, mismatches)
	testing.expectf(
		t,
		mismatches == 0,
		"%s: %d exact mismatches, first at %d (got %v, want %v)",
		label,
		mismatches,
		worst,
		got[worst],
		want[worst],
	)
}

qwen4_ple_batch_record :: proc(
	command: ^Command,
	pipeline: ^Qwen4_Test_Pipeline,
	params: ^Qwen4_PLE_Batch_Params,
	tokens: int,
) {
	for operation in 0..<4 {
		params.operation = u32(operation)
		cmd_push_constants(command, &pipeline.pipeline, params, u32(size_of(params^)))
		cmd_dispatch(command, params.streams, u32(tokens))
		cmd_barrier_compute(command)
	}
}

qwen4_ple_batch_run_case :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Qwen4_Test_Pipeline,
	tokens: int,
	snapshot_mode: u32,
	seed: u32,
) {
	streams :: 4
	width :: 128
	flat_width := streams * width
	kernel_size :: 4
	dilation :: 3
	history := (kernel_size - 1) * dilation
	eps :: f32(1e-5)

	hidden := make([]f32, tokens*flat_width)
	defer delete(hidden)
	qwen4_fill_random(hidden, seed, 0.25)
	query := make([]f32, tokens*flat_width)
	defer delete(query)
	qwen4_fill_random(query, seed+1, 0.25)
	value := make([]f32, tokens*width)
	defer delete(value)
	qwen4_fill_random(value, seed+2, 0.2)
	key_norm_weight := make([]f32, flat_width)
	defer delete(key_norm_weight)
	query_norm_weight := make([]f32, flat_width)
	defer delete(query_norm_weight)
	ple_norm_weight := make([]f32, flat_width)
	defer delete(ple_norm_weight)
	for i in 0..<flat_width {
		key_norm_weight[i] = 0.9 + f32(i%7)*0.025
		query_norm_weight[i] = 0.95 + f32(i%5)*0.02
		ple_norm_weight[i] = 0.85 + f32(i%9)*0.03
	}
	conv_weight := make([]f32, flat_width*kernel_size)
	defer delete(conv_weight)
	qwen4_fill_random(conv_weight, seed+3, 0.05)
	conv_state_initial := make([]f32, history*flat_width)
	defer delete(conv_state_initial)
	qwen4_fill_random(conv_state_initial, seed+4, 0.08)

	// Sequential M=1 CPU reference over the whole batch. The finishing
	// step mutates conv_state_expected in place, exactly as the shader's
	// operation 3 must leave it after token T-1.
	gated_expected := make([]f32, tokens*flat_width)
	defer delete(gated_expected)
	gates_expected := make([]f32, tokens*streams)
	defer delete(gates_expected)
	expected := make([]f32, tokens*flat_width)
	defer delete(expected)
	conv_state_expected := make([]f32, len(conv_state_initial))
	defer delete(conv_state_expected)
	copy(conv_state_expected, conv_state_initial)
	history_elems := len(conv_state_initial)
	snapshot_rows := tokens-1 if snapshot_mode == 2 else 1
	prefix_histories := make([]f32, snapshot_rows*history_elems)
	defer delete(prefix_histories)
	key_scratch := make([]f32, flat_width)
	defer delete(key_scratch)
	query_scratch := make([]f32, flat_width)
	defer delete(query_scratch)
	finish_norm_scratch := make([]f32, flat_width)
	defer delete(finish_norm_scratch)
	conv_scratch := make([]f32, flat_width)
	defer delete(conv_scratch)
	for token in 0..<tokens {
		hidden_token := hidden[token*flat_width:(token + 1)*flat_width]
		query_token := query[token*flat_width:(token + 1)*flat_width]
		value_token := value[token*width:(token + 1)*width]
		gated_token := gated_expected[token*flat_width:(token + 1)*flat_width]
		gates_token := gates_expected[token*streams:(token + 1)*streams]
		output_token := expected[token*flat_width:(token + 1)*flat_width]
		cpu.qwen4_ple_gate_values(
			gated_token,
			gates_token,
			hidden_token,
			query_token,
			value_token,
			key_norm_weight,
			query_norm_weight,
			key_scratch,
			query_scratch,
			streams,
			width,
			eps,
		)
		cpu.qwen4_ple_finish(
			output_token,
			hidden_token,
			gated_token,
			conv_state_expected,
			conv_weight,
			ple_norm_weight,
			finish_norm_scratch,
			conv_scratch,
			streams,
			width,
			kernel_size,
			dilation,
			eps,
		)
		if snapshot_mode == 2 && token+1 < tokens {
			copy(prefix_histories[token*history_elems:][:history_elems], conv_state_expected)
		}
	}

	hidden_buffer, hidden_ok := qwen4_upload_f32(t, ctx, hidden)
	if !hidden_ok {
		return
	}
	defer destroy_buffer(ctx, &hidden_buffer)
	query_buffer, query_ok := qwen4_upload_f32(t, ctx, query)
	if !query_ok {
		return
	}
	defer destroy_buffer(ctx, &query_buffer)
	value_buffer, value_ok := qwen4_upload_f32(t, ctx, value)
	if !value_ok {
		return
	}
	defer destroy_buffer(ctx, &value_buffer)
	key_norm_buffer, key_norm_ok := qwen4_upload_f32(t, ctx, key_norm_weight)
	if !key_norm_ok {
		return
	}
	defer destroy_buffer(ctx, &key_norm_buffer)
	query_norm_buffer, query_norm_ok := qwen4_upload_f32(t, ctx, query_norm_weight)
	if !query_norm_ok {
		return
	}
	defer destroy_buffer(ctx, &query_norm_buffer)
	zeros_gated := make([]f32, tokens*flat_width)
	defer delete(zeros_gated)
	gated_buffer, gated_ok := qwen4_upload_f32(t, ctx, zeros_gated)
	if !gated_ok {
		return
	}
	defer destroy_buffer(ctx, &gated_buffer)
	zeros_gates := make([]f32, tokens*streams)
	defer delete(zeros_gates)
	gates_buffer, gates_ok := qwen4_upload_f32(t, ctx, zeros_gates)
	if !gates_ok {
		return
	}
	defer destroy_buffer(ctx, &gates_buffer)
	ple_norm_buffer, ple_norm_ok := qwen4_upload_f32(t, ctx, ple_norm_weight)
	if !ple_norm_ok {
		return
	}
	defer destroy_buffer(ctx, &ple_norm_buffer)
	conv_weight_buffer, conv_weight_ok := qwen4_upload_f32(t, ctx, conv_weight)
	if !conv_weight_ok {
		return
	}
	defer destroy_buffer(ctx, &conv_weight_buffer)
	conv_state_buffer, conv_state_ok := qwen4_upload_f32(t, ctx, conv_state_initial)
	if !conv_state_ok {
		return
	}
	defer destroy_buffer(ctx, &conv_state_buffer)
	zeros_output := make([]f32, tokens*flat_width)
	defer delete(zeros_output)
	output_buffer, output_ok := qwen4_upload_f32(t, ctx, zeros_output)
	if !output_ok {
		return
	}
	defer destroy_buffer(ctx, &output_buffer)
	zeros_normalized := make([]f32, tokens*flat_width)
	defer delete(zeros_normalized)
	normalized_buffer, normalized_ok := qwen4_upload_f32(t, ctx, zeros_normalized)
	if !normalized_ok {
		return
	}
	defer destroy_buffer(ctx, &normalized_buffer)
	snapshot_sentinel := make([]f32, snapshot_rows*history_elems)
	defer delete(snapshot_sentinel)
	for &entry in snapshot_sentinel {
		entry = QWEN4_PLE_BATCH_SENTINEL
	}
	snapshot_buffer, snapshot_ok := qwen4_upload_f32(t, ctx, snapshot_sentinel)
	if !snapshot_ok {
		return
	}
	defer destroy_buffer(ctx, &snapshot_buffer)

	buffers := []^Buffer{
		&hidden_buffer,
		&query_buffer,
		&value_buffer,
		&key_norm_buffer,
		&query_norm_buffer,
		&gated_buffer,
		&gates_buffer,
		&ple_norm_buffer,
		&conv_weight_buffer,
		&conv_state_buffer,
		&output_buffer,
		&normalized_buffer,
		&snapshot_buffer,
	}
	params := Qwen4_PLE_Batch_Params{
		streams          = streams,
		width            = width,
		kernel_size      = kernel_size,
		dilation         = dilation,
		tokens           = u32(tokens),
		snapshot_enabled = snapshot_mode,
		eps              = eps,
	}
	command, command_err := cmd_begin(ctx)
	if command_err != .None {
		testing.expectf(t, false, "PLE batch cmd_begin: %s", vk_error_string(command_err))
		return
	}
	cmd_bind_pipeline(&command, &pipeline.pipeline)
	if bind_err := cmd_bind_buffers(&command, pipeline.set, buffers); bind_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "PLE batch bind: %s", vk_error_string(bind_err))
		return
	}
	qwen4_ple_batch_record(&command, pipeline, &params, tokens)
	if err := cmd_end_and_submit(&command); err != .None {
		testing.expectf(t, false, "PLE batch dispatch: %s", vk_error_string(err))
		return
	}

	// fmt.aprintf labels are deleted by the defers below, including on
	// the early-return downloads that fail.
	gated_label := fmt.aprintf("PLE batch T=%d snapshot=%v gated", tokens, snapshot_mode)
	defer delete(gated_label)
	gates_label := fmt.aprintf("PLE batch T=%d snapshot=%v gates", tokens, snapshot_mode)
	defer delete(gates_label)
	output_label := fmt.aprintf("PLE batch T=%d snapshot=%v output", tokens, snapshot_mode)
	defer delete(output_label)
	history_label := fmt.aprintf("PLE batch T=%d snapshot=%v final history", tokens, snapshot_mode)
	defer delete(history_label)
	snapshot_label := fmt.aprintf("PLE batch T=%d snapshot=%v snapshot", tokens, snapshot_mode)
	defer delete(snapshot_label)

	gated_got, gated_got_ok := qwen4_download_f32(t, ctx, &gated_buffer, tokens*flat_width)
	if !gated_got_ok {
		return
	}
	defer delete(gated_got)
	qwen4_ple_batch_expect_close(t, gated_got, gated_expected, gated_label)
	gates_got, gates_got_ok := qwen4_download_f32(t, ctx, &gates_buffer, tokens*streams)
	if !gates_got_ok {
		return
	}
	defer delete(gates_got)
	qwen4_ple_batch_expect_close(t, gates_got, gates_expected, gates_label)
	got, got_ok := qwen4_download_f32(t, ctx, &output_buffer, tokens*flat_width)
	if !got_ok {
		return
	}
	defer delete(got)
	qwen4_ple_batch_expect_close(t, got, expected, output_label)
	conv_state_got, conv_state_got_ok := qwen4_download_f32(t, ctx, &conv_state_buffer, len(conv_state_expected))
	if !conv_state_got_ok {
		return
	}
	defer delete(conv_state_got)
	qwen4_ple_batch_expect_close(t, conv_state_got, conv_state_expected, history_label)
	snapshot_got, snapshot_got_ok := qwen4_download_f32(t, ctx, &snapshot_buffer, len(snapshot_sentinel))
	if !snapshot_got_ok {
		return
	}
	defer delete(snapshot_got)
	switch snapshot_mode {
	case 1:
		// The snapshot is a pure copy of the pre-window history, so the
		// match must be bit-exact; restoring it rolls back the batch.
		qwen4_ple_batch_expect_exact(t, snapshot_got, conv_state_initial, snapshot_label)
	case 2:
		qwen4_ple_batch_expect_close(t, snapshot_got, prefix_histories, snapshot_label)
	case:
		qwen4_ple_batch_expect_exact(t, snapshot_got, snapshot_sentinel, snapshot_label)
	}
}

qwen4_ple_batch_benchmark :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Qwen4_Test_Pipeline,
	tokens: int,
	seed: u32,
) -> f64 {
	// Benchmark at the production width (2048); parity uses 128 above.
	streams :: 4
	width :: 2048
	flat_width := streams * width
	kernel_size :: 4
	dilation :: 3
	history := (kernel_size - 1) * dilation
	eps :: f32(1e-5)

	hidden := make([]f32, tokens*flat_width)
	defer delete(hidden)
	qwen4_fill_random(hidden, seed, 0.25)
	query := make([]f32, tokens*flat_width)
	defer delete(query)
	qwen4_fill_random(query, seed+1, 0.25)
	value := make([]f32, tokens*width)
	defer delete(value)
	qwen4_fill_random(value, seed+2, 0.2)
	key_norm_weight := make([]f32, flat_width)
	defer delete(key_norm_weight)
	query_norm_weight := make([]f32, flat_width)
	defer delete(query_norm_weight)
	ple_norm_weight := make([]f32, flat_width)
	defer delete(ple_norm_weight)
	for i in 0..<flat_width {
		key_norm_weight[i] = 0.9 + f32(i%7)*0.025
		query_norm_weight[i] = 0.95 + f32(i%5)*0.02
		ple_norm_weight[i] = 0.85 + f32(i%9)*0.03
	}
	conv_weight := make([]f32, flat_width*kernel_size)
	defer delete(conv_weight)
	qwen4_fill_random(conv_weight, seed+3, 0.05)
	conv_state_initial := make([]f32, history*flat_width)
	defer delete(conv_state_initial)
	qwen4_fill_random(conv_state_initial, seed+4, 0.08)

	hidden_buffer, hidden_ok := qwen4_upload_f32(t, ctx, hidden)
	if !hidden_ok {
		return 0
	}
	defer destroy_buffer(ctx, &hidden_buffer)
	query_buffer, query_ok := qwen4_upload_f32(t, ctx, query)
	if !query_ok {
		return 0
	}
	defer destroy_buffer(ctx, &query_buffer)
	value_buffer, value_ok := qwen4_upload_f32(t, ctx, value)
	if !value_ok {
		return 0
	}
	defer destroy_buffer(ctx, &value_buffer)
	key_norm_buffer, key_norm_ok := qwen4_upload_f32(t, ctx, key_norm_weight)
	if !key_norm_ok {
		return 0
	}
	defer destroy_buffer(ctx, &key_norm_buffer)
	query_norm_buffer, query_norm_ok := qwen4_upload_f32(t, ctx, query_norm_weight)
	if !query_norm_ok {
		return 0
	}
	defer destroy_buffer(ctx, &query_norm_buffer)
	zeros_gated := make([]f32, tokens*flat_width)
	defer delete(zeros_gated)
	gated_buffer, gated_ok := qwen4_upload_f32(t, ctx, zeros_gated)
	if !gated_ok {
		return 0
	}
	defer destroy_buffer(ctx, &gated_buffer)
	zeros_gates := make([]f32, tokens*streams)
	defer delete(zeros_gates)
	gates_buffer, gates_ok := qwen4_upload_f32(t, ctx, zeros_gates)
	if !gates_ok {
		return 0
	}
	defer destroy_buffer(ctx, &gates_buffer)
	ple_norm_buffer, ple_norm_ok := qwen4_upload_f32(t, ctx, ple_norm_weight)
	if !ple_norm_ok {
		return 0
	}
	defer destroy_buffer(ctx, &ple_norm_buffer)
	conv_weight_buffer, conv_weight_ok := qwen4_upload_f32(t, ctx, conv_weight)
	if !conv_weight_ok {
		return 0
	}
	defer destroy_buffer(ctx, &conv_weight_buffer)
	conv_state_buffer, conv_state_ok := qwen4_upload_f32(t, ctx, conv_state_initial)
	if !conv_state_ok {
		return 0
	}
	defer destroy_buffer(ctx, &conv_state_buffer)
	zeros_output := make([]f32, tokens*flat_width)
	defer delete(zeros_output)
	output_buffer, output_ok := qwen4_upload_f32(t, ctx, zeros_output)
	if !output_ok {
		return 0
	}
	defer destroy_buffer(ctx, &output_buffer)
	zeros_normalized := make([]f32, tokens*flat_width)
	defer delete(zeros_normalized)
	normalized_buffer, normalized_ok := qwen4_upload_f32(t, ctx, zeros_normalized)
	if !normalized_ok {
		return 0
	}
	defer destroy_buffer(ctx, &normalized_buffer)
	zeros_snapshot := make([]f32, history*flat_width)
	defer delete(zeros_snapshot)
	snapshot_buffer, snapshot_ok := qwen4_upload_f32(t, ctx, zeros_snapshot)
	if !snapshot_ok {
		return 0
	}
	defer destroy_buffer(ctx, &snapshot_buffer)

	buffers := []^Buffer{
		&hidden_buffer,
		&query_buffer,
		&value_buffer,
		&key_norm_buffer,
		&query_norm_buffer,
		&gated_buffer,
		&gates_buffer,
		&ple_norm_buffer,
		&conv_weight_buffer,
		&conv_state_buffer,
		&output_buffer,
		&normalized_buffer,
		&snapshot_buffer,
	}
	queries, query_err := create_timestamp_queries(ctx, u32(2*QWEN4_PLE_BATCH_PASSES))
	if query_err != .None {
		testing.expectf(t, false, "PLE batch timestamp pool: %s", vk_error_string(query_err))
		return 0
	}
	defer destroy_timestamp_queries(ctx, &queries)

	command, command_err := cmd_begin(ctx)
	if command_err != .None {
		testing.expectf(t, false, "PLE batch bench cmd_begin: %s", vk_error_string(command_err))
		return 0
	}
	cmd_reset_timestamps(&command, &queries)
	cmd_bind_pipeline(&command, &pipeline.pipeline)
	if bind_err := cmd_bind_buffers(&command, pipeline.set, buffers); bind_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "PLE batch bench bind: %s", vk_error_string(bind_err))
		return 0
	}
	params := Qwen4_PLE_Batch_Params{
		streams          = streams,
		width            = width,
		kernel_size      = kernel_size,
		dilation         = dilation,
		tokens           = u32(tokens),
		snapshot_enabled = 1,
		eps              = eps,
	}
	qwen4_ple_batch_record(&command, pipeline, &params, tokens)
	for pass in 0..<QWEN4_PLE_BATCH_PASSES {
		cmd_write_timestamp(&command, &queries, u32(2*pass))
		for _ in 0..<QWEN4_PLE_BATCH_REPS {
			qwen4_ple_batch_record(&command, pipeline, &params, tokens)
		}
		cmd_write_timestamp(&command, &queries, u32(2*pass + 1))
	}
	if submit_err := cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "PLE batch bench submit: %s", vk_error_string(submit_err))
		return 0
	}
	best_us: f64
	for pass in 0..<QWEN4_PLE_BATCH_PASSES {
		elapsed, elapsed_err := elapsed_ns(ctx, queries, u32(2*pass), u32(2*pass+1))
		if elapsed_err != .None {
			testing.expectf(t, false, "PLE batch timestamp read: %s", vk_error_string(elapsed_err))
			return 0
		}
		if elapsed > 0 {
			per_batch_us := f64(elapsed) / f64(QWEN4_PLE_BATCH_REPS) / 1.0e3
			if best_us == 0 || per_batch_us < best_us {
				best_us = per_batch_us
			}
		}
	}
	testing.expect(t, best_us > 0, "PLE batch benchmark needs a positive GPU duration")
	fmt.printfln("PLE batch T=%d: %v us (best of %d passes x %d reps)", tokens, best_us, QWEN4_PLE_BATCH_PASSES, QWEN4_PLE_BATCH_REPS)
	return best_us
}

@(test)
qwen4_ple_batch_matches_sequential_m1_on_rx580 :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 PLE batch GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	fmt.printfln("Qwen4 PLE batch device: %s, subgroup size %d", device_name(&ctx), ctx.caps.subgroup_size)
	pipeline, pipeline_ok := qwen4_pipeline_create(t, &ctx, "qwen4_ple_batch.spv", 13, u32(size_of(Qwen4_PLE_Batch_Params)))
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)
	qwen4_ple_batch_run_case(t, &ctx, &pipeline, 1, 1, 0x8401)
	qwen4_ple_batch_run_case(t, &ctx, &pipeline, 4, 1, 0x8402)
	qwen4_ple_batch_run_case(t, &ctx, &pipeline, 64, 1, 0x8403)
	qwen4_ple_batch_run_case(t, &ctx, &pipeline, 4, 0, 0x8404)
	qwen4_ple_batch_run_case(t, &ctx, &pipeline, 5, 2, 0x8405)
}

@(test)
qwen4_ple_batch_benchmark_on_rx580 :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 PLE batch benchmark: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	pipeline, pipeline_ok := qwen4_pipeline_create(t, &ctx, "qwen4_ple_batch.spv", 13, u32(size_of(Qwen4_PLE_Batch_Params)))
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)
	us1 := qwen4_ple_batch_benchmark(t, &ctx, &pipeline, 1, 0x8501)
	us4 := qwen4_ple_batch_benchmark(t, &ctx, &pipeline, 4, 0x8502)
	us128 := qwen4_ple_batch_benchmark(t, &ctx, &pipeline, 128, 0x8503)
	fmt.printfln("PLE batch RX580: T=1 %v us, T=4 %v us, T=128 %v us", us1, us4, us128)
	testing.expect(t, us1 > 0 && us4 > 0 && us128 > 0, "PLE batch benchmarks need positive durations")
}
