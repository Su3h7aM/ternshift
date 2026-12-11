package model

// CPU-reference parity for the final RMSNorm and Q6_K LM head on the real
// (128000, 2048) head and a ragged (1027, 2048) shape.

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import "vendor:vulkan"
import "../quant"
import "../vk"

LFM3_LMHEAD_COLS :: 2048
LFM3_LMHEAD_EPS :: f32(1.0e-5)

@(private)
Lmhead_Rms_Params :: struct #packed {
	n:              u32,
	has_residual:   u32,
	write_residual: u32,
	eps:            f32,
}

#assert(size_of(Lmhead_Rms_Params) == 16)

@(private)
Lmhead_Harness :: struct {
	ctx:       vk.Compute_Context,
	rms:       vk.Compute_Pipeline,
	gemv:      vk.Compute_Pipeline,
	rms_set:   vulkan.DescriptorSet,
	gemv_set:  vulkan.DescriptorSet,
}

@(private)
lmhead_destroy :: proc(h: ^Lmhead_Harness) {
	if h.ctx.device == nil {
		return
	}
	vk.destroy_compute_pipeline(&h.ctx, &h.rms)
	vk.destroy_compute_pipeline(&h.ctx, &h.gemv)
	vk.vk_destroy(&h.ctx)
}

@(private)
lmhead_pipeline :: proc(
	t: ^testing.T,
	ctx: ^vk.Compute_Context,
	shader_name: string,
	bindings: int,
	push_size: u32,
) -> (pipeline: vk.Compute_Pipeline, set: vulkan.DescriptorSet, ok: bool) {
	shader, shader_err := vk.load_shader(shader_name, ctx = ctx)
	if shader_err != .None {
		fmt.printfln("skipping LM head test: %s (%s); run `mise run shaders` first", shader_name, vk.vk_error_string(shader_err))
		return {}, {}, false
	}
	defer vk.destroy_shader(&shader)

	created, pipeline_err := vk.create_compute_pipeline(ctx, shader, bindings, push_size)
	testing.expectf(t, pipeline_err == .None, "%s pipeline: %s", shader_name, vk.vk_error_string(pipeline_err))
	if pipeline_err != .None {
		return {}, {}, false
	}
	allocated, set_err := vk.allocate_descriptor_set(ctx, &created)
	testing.expectf(t, set_err == .None, "%s descriptor set: %s", shader_name, vk.vk_error_string(set_err))
	if set_err != .None {
		vk.destroy_compute_pipeline(ctx, &created)
		return {}, {}, false
	}
	return created, allocated, true
}

@(private)
lmhead_begin :: proc(t: ^testing.T, h: ^Lmhead_Harness) -> bool {
	if err := vk.vk_init(&h.ctx); err != .None {
		fmt.printfln("skipping LM head GPU test: %s", vk.vk_error_string(err))
		return false
	}
	rms, rms_set, rms_ok := lmhead_pipeline(t, &h.ctx, "lfm3_rms_norm.spv", 4, size_of(Lmhead_Rms_Params))
	if !rms_ok {
		lmhead_destroy(h)
		return false
	}
	h.rms = rms
	h.rms_set = rms_set
	gemv, gemv_set, gemv_ok := lmhead_pipeline(t, &h.ctx, "gemv_q6_k.spv", 3, size_of(Lfm3_Vk_Gemv_Params))
	if !gemv_ok {
		lmhead_destroy(h)
		return false
	}
	h.gemv = gemv
	h.gemv_set = gemv_set
	return true
}

@(private)
lmhead_upload_bytes :: proc(
	t: ^testing.T,
	ctx: ^vk.Compute_Context,
	bytes: []u8,
	tail_bytes: int,
	label: string,
) -> (buffer: vk.Buffer, ok: bool) {
	created, create_err := vk.create_buffer(ctx, u64(len(bytes) + tail_bytes), .Device_Local)
	testing.expectf(t, create_err == .None, "%s buffer: %s", label, vk.vk_error_string(create_err))
	if create_err != .None {
		return {}, false
	}
	if err := vk.upload_bytes(ctx, &created, bytes); err != .None {
		testing.expectf(t, false, "%s upload: %s", label, vk.vk_error_string(err))
		vk.destroy_buffer(ctx, &created)
		return {}, false
	}
	return created, true
}

@(private)
lmhead_upload_f32 :: proc(
	t: ^testing.T,
	ctx: ^vk.Compute_Context,
	values: []f32,
	label: string,
) -> (vk.Buffer, bool) {
	return lmhead_upload_bytes(t, ctx, slice.to_bytes(values), 0, label)
}

@(private)
lmhead_create_logits :: proc(
	t: ^testing.T,
	ctx: ^vk.Compute_Context,
	rows: int,
	label: string,
) -> (buffer: vk.Buffer, ok: bool) {
	created, create_err := vk.create_buffer(ctx, u64(rows) * size_of(f32), .Device_Local)
	testing.expectf(t, create_err == .None, "%s buffer: %s", label, vk.vk_error_string(create_err))
	if create_err != .None {
		return {}, false
	}
	return created, true
}

@(private)
lmhead_download_f32 :: proc(
	t: ^testing.T,
	ctx: ^vk.Compute_Context,
	buffer: ^vk.Buffer,
	count: int,
	label: string,
) -> (values: []f32, ok: bool) {
	values = make([]f32, count)
	if err := vk.download_bytes(ctx, buffer, slice.to_bytes(values)); err != .None {
		testing.expectf(t, false, "%s download: %s", label, vk.vk_error_string(err))
		delete(values)
		return nil, false
	}
	return values, true
}

@(private)
lmhead_run_separate :: proc(
	t: ^testing.T,
	h: ^Lmhead_Harness,
	weights, x, norm_w, x_norm, y: ^vk.Buffer,
	rows: int,
) -> bool {
	command, command_err := vk.cmd_begin(&h.ctx)
	testing.expectf(t, command_err == .None, "separate command buffer: %s", vk.vk_error_string(command_err))
	if command_err != .None {
		return false
	}
	// Residual binding is unused (has_residual = 0) but must point at a buffer.
	vk.cmd_bind_pipeline(&command, &h.rms)
	if bind_err := vk.cmd_bind_buffers(&command, h.rms_set, []^vk.Buffer{x, x, norm_w, x_norm}); bind_err != .None {
		vk.cmd_cancel(&command)
		testing.expectf(t, false, "rms_norm descriptor bind: %s", vk.vk_error_string(bind_err))
		return false
	}
	rms_params := Lmhead_Rms_Params{n = LFM3_LMHEAD_COLS, eps = LFM3_LMHEAD_EPS}
	vk.cmd_push_constants(&command, &h.rms, &rms_params, size_of(rms_params))
	vk.cmd_dispatch(&command, 1)
	vk.cmd_barrier_compute(&command)

	vk.cmd_bind_pipeline(&command, &h.gemv)
	if bind_err := vk.cmd_bind_buffers(&command, h.gemv_set, []^vk.Buffer{weights, x_norm, y}); bind_err != .None {
		vk.cmd_cancel(&command)
		testing.expectf(t, false, "gemv descriptor bind: %s", vk.vk_error_string(bind_err))
		return false
	}
	gemv_params, groups := lfm3_vk_gemv_plan(rows, LFM3_LMHEAD_COLS, LFM3_VK_GEMV_ROWS_PER_LANE)
	vk.cmd_push_constants(&command, &h.gemv, &gemv_params, size_of(gemv_params))
	vk.cmd_dispatch(&command, groups)
	if submit_err := vk.cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "separate submit: %s", vk.vk_error_string(submit_err))
		return false
	}
	return true
}

@(private)
lmhead_make_hidden :: proc(cols: int) -> []f32 {
	x := make([]f32, cols)
	for &value, index in x {
		value = f32((index * 37 + 11) % 127) / 63.5 - 1.0
	}
	return x
}

@(private)
lmhead_make_norm_weight :: proc(cols: int) -> []f32 {
	weight := make([]f32, cols)
	for &value, index in weight {
		value = 0.75 + f32((index * 13) % 29) / 58.0
	}
	return weight
}

// lmhead_normalize is the CPU RMSNorm the separate GPU path also computes.
@(private)
lmhead_normalized :: proc(x, norm_w: []f32) -> []f32 {
	sum_sq := f32(0)
	for value in x {
		sum_sq += value * value
	}
	scale := 1.0 / math.sqrt_f32(sum_sq / f32(len(x)) + LFM3_LMHEAD_EPS)
	out := make([]f32, len(x))
	for &value, index in out {
		value = x[index] * scale * norm_w[index]
	}
	return out
}

@(private)
lmhead_reference :: proc(weights: []quant.Block_Q6_K, x_norm: []f32, rows: int) -> []f32 {
	blocks_per_row := LFM3_LMHEAD_COLS / quant.QK_K
	expected := make([]f32, rows)
	for row in 0 ..< rows {
		sum := f32(0)
		for block in 0 ..< blocks_per_row {
			values := quant.dequantize_q6_k(weights[row * blocks_per_row + block])
			base := block * quant.QK_K
			for index in 0 ..< quant.QK_K {
				sum += values[index] * x_norm[base + index]
			}
		}
		expected[row] = sum
	}
	return expected
}

@(private)
lmhead_check :: proc(t: ^testing.T, got, want: []f32, label: string) {
	max_abs: f32
	max_rel: f32
	for value, index in got {
		abs_error := math.abs(value - want[index])
		rel_error := abs_error / math.max(math.abs(want[index]), 1.0)
		max_abs = math.max(max_abs, abs_error)
		max_rel = math.max(max_rel, rel_error)
	}
	got_argmax := argmax(got)
	want_argmax := argmax(want)
	fmt.printfln(
		"%s: max abs error %v, max relative error %v, argmax got %d want %d",
		label,
		max_abs,
		max_rel,
		got_argmax,
		want_argmax,
	)
	testing.expectf(t, max_rel <= 1e-4, "%s max relative error %v", label, max_rel)
	testing.expectf(t, got_argmax == want_argmax, "%s argmax %d, want %d", label, got_argmax, want_argmax)
}

@(private)
lmhead_run_parity_shape :: proc(t: ^testing.T, h: ^Lmhead_Harness, rows: int) {
	cols := LFM3_LMHEAD_COLS
	blocks_per_row := cols / quant.QK_K
	weights := make([]quant.Block_Q6_K, rows * blocks_per_row)
	defer delete(weights)
	vk_test_fill_q6(weights)

	x := lmhead_make_hidden(cols)
	defer delete(x)
	norm_w := lmhead_make_norm_weight(cols)
	defer delete(norm_w)
	x_norm := lmhead_normalized(x, norm_w)
	defer delete(x_norm)
	expected := lmhead_reference(weights, x_norm, rows)
	defer delete(expected)

	weight_bytes := slice.to_bytes(weights)
	weights_buffer, weights_ok := lmhead_upload_bytes(t, &h.ctx, weight_bytes, LFM3_VK_WEIGHT_TAIL_BYTES, "lmhead weights")
	if !weights_ok {
		return
	}
	defer vk.destroy_buffer(&h.ctx, &weights_buffer)
	x_buffer, x_ok := lmhead_upload_f32(t, &h.ctx, x, "lmhead hidden")
	if !x_ok {
		return
	}
	defer vk.destroy_buffer(&h.ctx, &x_buffer)
	norm_buffer, norm_ok := lmhead_upload_f32(t, &h.ctx, norm_w, "lmhead norm weight")
	if !norm_ok {
		return
	}
	defer vk.destroy_buffer(&h.ctx, &norm_buffer)
	x_norm_buffer, x_norm_ok := lmhead_upload_f32(t, &h.ctx, x_norm, "lmhead normalized scratch")
	if !x_norm_ok {
		return
	}
	defer vk.destroy_buffer(&h.ctx, &x_norm_buffer)
	y_separate, separate_ok := lmhead_create_logits(t, &h.ctx, rows, "lmhead separate output")
	if !separate_ok {
		return
	}
	defer vk.destroy_buffer(&h.ctx, &y_separate)

	if !lmhead_run_separate(t, h, &weights_buffer, &x_buffer, &norm_buffer, &x_norm_buffer, &y_separate, rows) {
		return
	}
	separate, separate_got_ok := lmhead_download_f32(t, &h.ctx, &y_separate, rows, "lmhead separate output")
	if !separate_got_ok {
		return
	}
	defer delete(separate)

	lmhead_check(t, separate, expected, fmt.tprintf("lmhead %dx%d separate vs cpu", rows, cols))
}

@(test)
test_lfm3_vk_lmhead_q6_k_parity :: proc(t: ^testing.T) {
	harness: Lmhead_Harness
	if !lmhead_begin(t, &harness) {
		return
	}
	defer lmhead_destroy(&harness)

	lmhead_run_parity_shape(t, &harness, 1027)
	lmhead_run_parity_shape(t, &harness, 128000)
}

