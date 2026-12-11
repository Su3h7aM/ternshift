package vk

import "core:fmt"
import "core:testing"

// Runs one HC norm operation over (streams, tokens) workgroups with `shader`
// and returns residual, normed and projection afterwards.
@(private = "file")
run_hc_norm_op :: proc(
	t: ^testing.T, ctx: ^Compute_Context, shader: string, params: Qwen4_HC_Params, tokens: int,
	residual, norm, down, inject, expand: []f32,
) -> (out_residual, out_normed, out_projection: []f32, ok: bool) {
	pipeline, pipeline_ok := qwen4_pipeline_create(t, ctx, shader, 9, u32(size_of(Qwen4_HC_Params)))
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(ctx, &pipeline)
	flat := len(residual)
	zeros := make([]f32, flat)
	defer delete(zeros)
	one := []f32{0}
	inputs := [9][]f32{residual, norm, down, one, zeros, zeros, one, inject, expand}
	buffers: [9]Buffer
	uploaded := 0
	defer for &buffer in buffers[:uploaded] {
		destroy_buffer(ctx, &buffer)
	}
	for values, index in inputs {
		buffer, upload_ok := qwen4_upload_f32(t, ctx, values)
		if !upload_ok {
			return
		}
		buffers[index] = buffer
		uploaded += 1
	}
	bound: [9]^Buffer
	for &buffer, index in buffers {
		bound[index] = &buffer
	}
	command, command_err := cmd_begin(ctx)
	if !testing.expect_value(t, command_err, Vk_Error.None) {
		return
	}
	cmd_bind_pipeline(&command, &pipeline.pipeline)
	if bind_err := cmd_bind_buffers(&command, pipeline.set, bound[:]); bind_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "HC norm bind: %s", vk_error_string(bind_err))
		return
	}
	push := params
	cmd_push_constants(&command, &pipeline.pipeline, &push, u32(size_of(push)))
	cmd_dispatch(&command, params.streams, u32(tokens))
	if err := cmd_end_and_submit(&command); !testing.expect_value(t, err, Vk_Error.None) {
		return
	}
	r_ok, n_ok, p_ok: bool
	out_residual, r_ok = qwen4_download_f32(t, ctx, &buffers[0], flat)
	out_normed, n_ok = qwen4_download_f32(t, ctx, &buffers[4], flat)
	out_projection, p_ok = qwen4_download_f32(t, ctx, &buffers[5], flat)
	ok = r_ok && n_ok && p_ok
	return
}

// The 256-thread `qwen4_hc_norm` kernel must reproduce the 64-thread
// `qwen4_hc` norm operations (0, 6, 7, 8) on a full-size 4 x 2048 row, two
// tokens deep.
@(test)
test_qwen4_hc_norm_matches_hc :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	streams :: 4
	width :: 2048
	tokens :: 2
	flat :: streams * width
	residual := make([]f32, tokens*flat)
	defer delete(residual)
	qwen4_fill_random(residual, 0x9101, 0.4)
	norm := make([]f32, flat)
	defer delete(norm)
	qwen4_fill_random(norm, 0x9102, 0.2)
	for &value in norm {
		value += 1
	}
	down := make([]f32, flat)
	defer delete(down)
	qwen4_fill_random(down, 0x9103, 0.5)
	inject := []f32{0.3, -1.2, 2.0, 0}
	expand := make([]f32, tokens*width)
	defer delete(expand)
	qwen4_fill_random(expand, 0x9104, 0.7)

	for op in ([]u32{0, 6, 7, 8}) {
		params := Qwen4_HC_Params{operation = op, streams = streams, width = width, low_rank = 1, eps = 1e-6}
		// Op 0 normalizes token 0 only; the others run every token.
		op_tokens := op == 0 ? 1 : tokens
		want_r, want_n, want_p, want_ok := run_hc_norm_op(t, &ctx, "qwen4_hc.spv", params, op_tokens, residual, norm, down, inject, expand)
		defer delete(want_r)
		defer delete(want_n)
		defer delete(want_p)
		got_r, got_n, got_p, got_ok := run_hc_norm_op(t, &ctx, "qwen4_hc_norm.spv", params, op_tokens, residual, norm, down, inject, expand)
		defer delete(got_r)
		defer delete(got_n)
		defer delete(got_p)
		if !want_ok || !got_ok {
			return
		}
		qwen4_expect_close(t, got_r, want_r, fmt.tprintf("op %d residual", op))
		qwen4_expect_close(t, got_n, want_n, fmt.tprintf("op %d normed", op))
		qwen4_expect_close(t, got_p, want_p, fmt.tprintf("op %d projection", op))
	}
}
