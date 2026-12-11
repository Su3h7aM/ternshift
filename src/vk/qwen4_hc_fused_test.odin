package vk

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import "../cpu"

Qwen4_HC_Fused_Params :: struct #packed {
	mode:     u32,
	streams:  u32,
	width:    u32,
	low_rank: u32,
	eps:      f32,
}

#assert(size_of(Qwen4_HC_Fused_Params) == 20)

qwen4_hc_fused_max_rel_error :: proc(got, want: []f32) -> f32 {
	if len(got) != len(want) {
		return 1e30
	}
	maximum: f32
	for i in 0..<len(want) {
		scale := math.max(math.abs(want[i]), 1e-3)
		maximum = math.max(maximum, math.abs(got[i]-want[i])/scale)
	}
	return maximum
}

qwen4_hc_fused_expect_close :: proc(t: ^testing.T, got, want: []f32, label: string) {
	rel := qwen4_hc_fused_max_rel_error(got, want)
	fmt.printfln("%s max_rel_err=%v", label, rel)
	testing.expectf(t, rel <= 1e-5, "%s max_rel_err=%v exceeds 1e-5", label, rel)
}

qwen4_hc_fused_dispatch :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Qwen4_Test_Pipeline,
	buffers: []^Buffer,
	params: Qwen4_HC_Fused_Params,
	tokens: int,
) -> bool {
	push := params
	tiles := (params.width+255)/256 if tokens == 1 && (params.mode == 1 || params.mode == 2) else 1
	return qwen4_dispatch_single(
		t,
		ctx,
		pipeline,
		buffers,
		&push,
		u32(size_of(push)),
		u32(tokens),
		tiles,
	)
}

@(test)
qwen4_hc_inject_norm_matches_separate_dispatches_bitwise :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 injection and normalization parity: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	streams :: 4
	width :: 130
	hidden :: streams * width
	eps :: f32(1e-5)
	inject, inject_ok := qwen4_pipeline_create(t, &ctx, "hc_fused.spv", 9, u32(size_of(Qwen4_HC_Fused_Params)))
	if !inject_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &inject)
	norm, norm_ok := qwen4_pipeline_create(t, &ctx, "hc.spv", 9, u32(size_of(Qwen4_HC_Params)))
	if !norm_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &norm)

	residual, scaled_weight, unscaled_weight, zero: [hidden]f32
	input: [width]f32
	logits := [streams]f32{-3, -0.25, 0.25, 2}
	qwen4_fill_random(residual[:], 0x816e, 0.4)
	qwen4_fill_random(input[:], 0x9307, 0.5)
	qwen4_fill_random(scaled_weight[:], 0x7441, 0.25)
	qwen4_fill_random(unscaled_weight[:], 0x43ae, 1.0)
	initial := [9][]f32{
		residual[:], scaled_weight[:], unscaled_weight[:],
		zero[:], zero[:], zero[:], zero[:], logits[:], input[:],
	}
	storage: [9]Buffer
	defer {
		for &buffer in storage {
			destroy_buffer(&ctx, &buffer)
		}
	}
	buffers: [9]^Buffer
	for values, index in initial {
		buffer, ok := qwen4_upload_f32(t, &ctx, values)
		if !ok {
			return
		}
		storage[index] = buffer
		buffers[index] = &storage[index]
	}
	reference, begin_err := cmd_begin(&ctx)
	if !testing.expect_value(t, begin_err, Vk_Error.None) {
		return
	}
	defer cmd_cancel(&reference)
	inject_params := Qwen4_HC_Fused_Params{mode = 1, streams = streams, width = width}
	cmd_bind_pipeline(&reference, &inject.pipeline)
	if !testing.expect_value(t, cmd_bind_buffers(&reference, inject.set, buffers[:]), Vk_Error.None) {
		return
	}
	cmd_push_constants(&reference, &inject.pipeline, &inject_params, u32(size_of(inject_params)))
	cmd_dispatch(&reference, 1)
	cmd_barrier_compute(&reference)

	params := Qwen4_HC_Params{operation = 6, streams = streams, width = width, eps = eps}
	cmd_bind_pipeline(&reference, &norm.pipeline)
	if !testing.expect_value(t, cmd_bind_buffers(&reference, norm.set, buffers[:]), Vk_Error.None) {
		return
	}
	cmd_push_constants(&reference, &norm.pipeline, &params, u32(size_of(params)))
	cmd_dispatch(&reference, streams)
	if !testing.expect_value(t, cmd_end_and_submit(&reference), Vk_Error.None) {
		return
	}
	outputs := [?]int{0, 4, 5}
	expected: [len(outputs)][hidden]u32
	for binding, index in outputs {
		if !testing.expect_value(t, download_bytes(&ctx, buffers[binding], slice.to_bytes(expected[index][:])), Vk_Error.None) {
			return
		}
	}
	if !testing.expect_value(t, upload_bytes(&ctx, buffers[0], slice.to_bytes(residual[:])), Vk_Error.None) {
		return
	}
	params.operation = 7
	if !qwen4_dispatch_single(t, &ctx, &norm, buffers[:], &params, u32(size_of(params)), streams) {
		return
	}
	for binding, index in outputs {
		got: [hidden]u32
		if !testing.expect_value(t, download_bytes(&ctx, buffers[binding], slice.to_bytes(got[:])), Vk_Error.None) {
			return
		}
		testing.expectf(t, got == expected[index], "HC injection and normalization differ at binding %d", binding)
	}
}

@(test)
qwen4_hc_fused_modes_match_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 fused HC parity: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	pipeline, ok := qwen4_pipeline_create(t, &ctx, "hc_fused.spv", 9, u32(size_of(Qwen4_HC_Fused_Params)))
	if !ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)

	streams :: 4
	width :: 270
	low_rank :: 8
	flat_width :: streams * width
	eps := f32(1e-5)
	parity_sizes := [4]int{1, 4, 17, 128}
	for tokens in parity_sizes {
		residual := make([]f32, tokens*flat_width)
		defer delete(residual)
		for &value, i in residual { value = 0.2 + f32(i%17)*0.00390625 }
		norm := make([]f32, flat_width)
		defer delete(norm)
		for &value, i in norm {
			value = 0.85 + f32(i%11)*0.015625
		}
		down_values := make([]f32, (low_rank+streams)*flat_width)
		defer delete(down_values)
		for &value, i in down_values { value = 0.001 + f32(i%7)*0.000125 }
		up_values := make([]f32, flat_width*low_rank)
		defer delete(up_values)
		for &value, i in up_values { value = 0.001 + f32(i%5)*0.00025 }
		input := make([]f32, tokens*width)
		defer delete(input)
		for &value, i in input { value = 0.1 + f32(i%19)*0.0078125 }

		mixed_expected := make([]f32, tokens*width)
		defer delete(mixed_expected)
		inject_expected := make([]f32, tokens*streams)
		defer delete(inject_expected)
		normed := make([]f32, flat_width)
		defer delete(normed)
		projection := make([]f32, low_rank+streams)
		defer delete(projection)
		gate := make([]f32, flat_width)
		defer delete(gate)
		mat_scratch: cpu.Scratch
		if err := cpu.scratch_init(&mat_scratch, flat_width); err != nil {
			testing.expectf(t, false, "HC scratch_init: %v", err)
			return
		}
		defer cpu.scratch_destroy(&mat_scratch)
		weights := cpu.Qwen4_HC_Weights{
			norm = norm,
			down_inject = cpu.Mat_Weight{
				data = slice.to_bytes(down_values), dtype = .F32,
				rows = low_rank+streams, cols = flat_width,
			},
			up = cpu.Mat_Weight{data = slice.to_bytes(up_values), dtype = .F32, rows = flat_width, cols = low_rank},
			width = width, streams = streams, low_rank = low_rank, eps = eps,
		}
		work := cpu.Qwen4_HC_Scratch{normed = normed, projection = projection, gate = gate}
		for token in 0..<tokens {
			cpu.qwen4_hc_mix(
				mixed_expected[token*width:], inject_expected[token*streams:],
				residual[token*flat_width:], weights, work, &mat_scratch,
			)
		}

		h_buffer, h_ok := qwen4_upload_f32(t, &ctx, residual)
		if !h_ok { return }
		defer destroy_buffer(&ctx, &h_buffer)
		norm_buffer, norm_ok := qwen4_upload_f32(t, &ctx, norm)
		if !norm_ok { return }
		defer destroy_buffer(&ctx, &norm_buffer)
		down_buffer, down_ok := qwen4_upload_f32(t, &ctx, down_values)
		if !down_ok { return }
		defer destroy_buffer(&ctx, &down_buffer)
		up_buffer, up_ok := qwen4_upload_f32(t, &ctx, up_values)
		if !up_ok { return }
		defer destroy_buffer(&ctx, &up_buffer)
		normed_buffer, normed_ok := qwen4_buffer_create(t, &ctx, u64(tokens*flat_width*size_of(f32)), .Device_Local)
		if !normed_ok { return }
		defer destroy_buffer(&ctx, &normed_buffer)
		projection_buffer, projection_ok := qwen4_buffer_create(t, &ctx, u64(tokens*(low_rank+streams)*size_of(f32)), .Device_Local)
		if !projection_ok { return }
		defer destroy_buffer(&ctx, &projection_buffer)
		zero_x := make([]f32, tokens*width)
		defer delete(zero_x)
		x_buffer, x_ok := qwen4_upload_f32(t, &ctx, zero_x)
		if !x_ok { return }
		defer destroy_buffer(&ctx, &x_buffer)
		zero_state := make([]f32, tokens*streams)
		defer delete(zero_state)
		state_buffer, state_ok := qwen4_upload_f32(t, &ctx, zero_state)
		if !state_ok { return }
		defer destroy_buffer(&ctx, &state_buffer)
		input_buffer, input_ok := qwen4_upload_f32(t, &ctx, input)
		if !input_ok { return }
		defer destroy_buffer(&ctx, &input_buffer)
		buffers := []^Buffer{
			&h_buffer, &norm_buffer, &down_buffer, &up_buffer, &normed_buffer,
			&projection_buffer, &x_buffer, &state_buffer, &input_buffer,
		}

		pre := Qwen4_HC_Fused_Params{mode = 0, streams = streams, width = width, low_rank = low_rank, eps = eps}
		if !qwen4_hc_fused_dispatch(t, &ctx, &pipeline, buffers, pre, tokens) { return }
		mixed_got, mixed_ok := qwen4_download_f32(t, &ctx, &x_buffer, tokens*width)
		if !mixed_ok { return }
		defer delete(mixed_got)
		qwen4_hc_fused_expect_close(t, mixed_got, mixed_expected, fmt.tprintf("pre_mix x_in M=%d", tokens))
		inject_got, inject_ok := qwen4_download_f32(t, &ctx, &state_buffer, tokens*streams)
		if !inject_ok { return }
		defer delete(inject_got)
		qwen4_hc_fused_expect_close(t, inject_got, inject_expected, fmt.tprintf("pre_mix state M=%d", tokens))

		residual_expected := make([]f32, len(residual))
		defer delete(residual_expected)
		copy(residual_expected, residual)
		for token in 0..<tokens {
			cpu.qwen4_hc_inject(
				residual_expected[token*flat_width:], input[token*width:],
				inject_expected[token*streams:], streams, width,
			)
		}
		post := Qwen4_HC_Fused_Params{mode = 1, streams = streams, width = width, low_rank = low_rank, eps = eps}
		if !qwen4_hc_fused_dispatch(t, &ctx, &pipeline, buffers, post, tokens) { return }
		h_got, h_got_ok := qwen4_download_f32(t, &ctx, &h_buffer, len(residual))
		if !h_got_ok { return }
		defer delete(h_got)
		qwen4_hc_fused_expect_close(t, h_got, residual_expected, fmt.tprintf("post_mix H M=%d", tokens))

		expanded_expected := make([]f32, tokens*flat_width)
		defer delete(expanded_expected)
		for token in 0..<tokens {
			for stream in 0..<streams {
				copy(expanded_expected[token*flat_width+stream*width:], input[token*width:])
			}
		}
		expand := Qwen4_HC_Fused_Params{mode = 2, streams = streams, width = width, low_rank = low_rank, eps = eps}
		if !qwen4_hc_fused_dispatch(t, &ctx, &pipeline, buffers, expand, tokens) { return }
		expanded_got, expanded_ok := qwen4_download_f32(t, &ctx, &h_buffer, len(expanded_expected))
		if !expanded_ok { return }
		defer delete(expanded_got)
		qwen4_hc_fused_expect_close(t, expanded_got, expanded_expected, fmt.tprintf("expand M=%d", tokens))

		collapsed_expected := make([]f32, tokens*width)
		defer delete(collapsed_expected)
		for token in 0..<tokens {
			cpu.qwen4_hc_collapse(collapsed_expected[token*width:], expanded_expected[token*flat_width:], streams, width)
		}
		collapse := Qwen4_HC_Fused_Params{mode = 3, streams = streams, width = width, low_rank = low_rank, eps = eps}
		if !qwen4_hc_fused_dispatch(t, &ctx, &pipeline, buffers, collapse, tokens) { return }
		collapsed_got, collapsed_ok := qwen4_download_f32(t, &ctx, &x_buffer, tokens*width)
		if !collapsed_ok { return }
		defer delete(collapsed_got)
		qwen4_hc_fused_expect_close(t, collapsed_got, collapsed_expected, fmt.tprintf("collapse M=%d", tokens))
	}
}

@(test)
qwen4_hc_fused_80_transition_gpu_timing :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 fused HC timing: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	if device_name(&ctx) != "AMD Radeon RX 580 Series (RADV POLARIS10)" || ctx.caps.subgroup_size != 64 {
		fmt.printfln("skipping RX 580 timing on %s (subgroup %d)", device_name(&ctx), ctx.caps.subgroup_size)
		return
	}
	pipeline, ok := qwen4_pipeline_create(t, &ctx, "hc_fused.spv", 9, u32(size_of(Qwen4_HC_Fused_Params)))
	if !ok { return }
	defer qwen4_pipeline_destroy(&ctx, &pipeline)
	queries, query_err := create_timestamp_queries(&ctx, 3)
	if query_err != .None {
		testing.expectf(t, false, "HC timestamp pool: %s", vk_error_string(query_err))
		return
	}
	defer destroy_timestamp_queries(&ctx, &queries)

	// Use the Qwen4 layer dimensions and weights; each timed pair is one pre/post
	// mixer transition, repeated for the 40 trunk layers.
	streams :: 4
	width :: 2048
	low_rank :: 256
	flat_width :: streams*width
	rows := low_rank + streams
	benchmark_sizes := [3]int{1, 4, 128}
	for tokens in benchmark_sizes {
		h_values := make([]f32, tokens*flat_width)
		defer delete(h_values)
		qwen4_fill_random(h_values, u32(0x9500+tokens), 0.1)
		h, h_ok := qwen4_upload_f32(t, &ctx, h_values)
		if !h_ok { return }
		norm_data := make([]f32, flat_width)
		defer delete(norm_data)
		for &value in norm_data { value = 1.0 }
		norm, norm_ok := qwen4_upload_f32(t, &ctx, norm_data)
		if !norm_ok { destroy_buffer(&ctx, &h); return }
		defer destroy_buffer(&ctx, &norm)
		down_data := make([]f32, rows*flat_width)
		defer delete(down_data)
		qwen4_fill_random(down_data, 0x9510, 0.0001)
		down, down_ok := qwen4_upload_f32(t, &ctx, down_data)
		if !down_ok { destroy_buffer(&ctx, &h); return }
		defer destroy_buffer(&ctx, &down)
		up_data := make([]f32, flat_width*low_rank)
		defer delete(up_data)
		qwen4_fill_random(up_data, 0x9511, 0.0001)
		up, up_ok := qwen4_upload_f32(t, &ctx, up_data)
		if !up_ok { destroy_buffer(&ctx, &h); return }
		defer destroy_buffer(&ctx, &up)
		work, work_ok := qwen4_buffer_create(t, &ctx, u64(tokens*flat_width*size_of(f32)), .Device_Local)
		if !work_ok { destroy_buffer(&ctx, &h); return }
		defer destroy_buffer(&ctx, &work)
		proj, proj_ok := qwen4_buffer_create(t, &ctx, u64(tokens*rows*size_of(f32)), .Device_Local)
		if !proj_ok { destroy_buffer(&ctx, &h); return }
		defer destroy_buffer(&ctx, &proj)
		x, x_ok := qwen4_buffer_create(t, &ctx, u64(tokens*width*size_of(f32)), .Device_Local)
		if !x_ok { destroy_buffer(&ctx, &h); return }
		defer destroy_buffer(&ctx, &x)
		state, state_ok := qwen4_buffer_create(t, &ctx, u64(tokens*streams*size_of(f32)), .Device_Local)
		if !state_ok { destroy_buffer(&ctx, &h); return }
		defer destroy_buffer(&ctx, &state)
		input_values := make([]f32, tokens*width)
		defer delete(input_values)
		qwen4_fill_random(input_values, u32(0x9501+tokens), 0.1)
		input, input_ok := qwen4_upload_f32(t, &ctx, input_values)
		if !input_ok { destroy_buffer(&ctx, &h); return }
		defer destroy_buffer(&ctx, &input)
		buffers := []^Buffer{&h, &norm, &down, &up, &work, &proj, &x, &state, &input}
		command, command_err := cmd_begin(&ctx)
		if command_err != .None {
			testing.expectf(t, false, "HC timing cmd_begin: %s", vk_error_string(command_err))
			destroy_buffer(&ctx, &h)
			return
		}
		cmd_reset_timestamps(&command, &queries)
		cmd_bind_pipeline(&command, &pipeline.pipeline)
		if bind_err := cmd_bind_buffers(&command, pipeline.set, buffers); bind_err != .None {
			cmd_cancel(&command)
			testing.expectf(t, false, "HC timing bind: %s", vk_error_string(bind_err))
			destroy_buffer(&ctx, &h)
			return
		}
		cmd_write_timestamp(&command, &queries, 0)
		// Warm the clocks out of the idle DPM state before measuring, otherwise
		// the first transitions run at the lowest memory and shader clocks.
		for transition in 0..<20 {
			warm_pre := Qwen4_HC_Fused_Params{mode = 0, streams = streams, width = width, low_rank = low_rank, eps = 1e-5}
			cmd_push_constants(&command, &pipeline.pipeline, &warm_pre, u32(size_of(warm_pre)))
			cmd_dispatch(&command, u32(tokens))
			cmd_barrier_compute(&command)
			warm_post := Qwen4_HC_Fused_Params{mode = 1, streams = streams, width = width, low_rank = low_rank, eps = 1e-5}
			cmd_push_constants(&command, &pipeline.pipeline, &warm_post, u32(size_of(warm_post)))
			cmd_dispatch(&command, u32(tokens))
			if transition+1 < 20 { cmd_barrier_compute(&command) }
		}
		cmd_write_timestamp(&command, &queries, 1)
		for transition in 0..<40 {
			pre := Qwen4_HC_Fused_Params{mode = 0, streams = streams, width = width, low_rank = low_rank, eps = 1e-5}
			cmd_push_constants(&command, &pipeline.pipeline, &pre, u32(size_of(pre)))
			cmd_dispatch(&command, u32(tokens))
			cmd_barrier_compute(&command)
			post := Qwen4_HC_Fused_Params{mode = 1, streams = streams, width = width, low_rank = low_rank, eps = 1e-5}
			cmd_push_constants(&command, &pipeline.pipeline, &post, u32(size_of(post)))
			cmd_dispatch(&command, u32(tokens))
			if transition+1 < 40 { cmd_barrier_compute(&command) }
		}
		cmd_write_timestamp(&command, &queries, 2)
		if err := cmd_end_and_submit(&command); err != .None {
			testing.expectf(t, false, "HC timing submit: %s", vk_error_string(err))
			destroy_buffer(&ctx, &h)
			return
		}
		elapsed, elapsed_err := elapsed_ns(&ctx, queries, 1, 2)
		if elapsed_err != .None {
			testing.expectf(t, false, "HC timing read: %s", vk_error_string(elapsed_err))
			destroy_buffer(&ctx, &h)
			return
		}
		fmt.printfln(
			"Qwen4 fused HC 80 transitions M=%d: %.3f ms (%.2f us per dispatch)",
			tokens,
			f64(elapsed)/1e6,
			f64(elapsed)/1e3/80.0,
		)
		destroy_buffer(&ctx, &h)
	}
}
