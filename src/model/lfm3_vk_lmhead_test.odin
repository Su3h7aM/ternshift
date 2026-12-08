package model

// Parity and RX 580 timestamp benchmarks for the fused final-RMSNorm + Q6_K LM
// head kernel (`shaders/lfm3_lmhead_q6_k.comp`) against the separate
// `lfm3_rms_norm` + `gemv_q6_k` dispatch pair it replaces, plus a CPU
// dequantizer reference, on the real (128000, 2048) head and a ragged
// (1027, 2048) shape. The kernels are Wave64 kernels, so every test skips
// cleanly when the GPU or the compiled shaders are missing.

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import "vendor:vulkan"
import "../quant"
import "../vk"

// The fused kernel folds the norm into a 2048-float LDS row, so these are the
// only widths it accepts. ROWS_PER_LANE and LMHEAD_WAVES must match
// ROWS_PER_LANE and the launch geometry in the shader; GEMV_ROWS_PER_LANE
// instead matches ROWS_PER_LANE in the separate `gemv_q6_k.comp` path.
LFM3_LMHEAD_COLS :: 2048
LFM3_LMHEAD_ROWS_PER_LANE :: 8
LFM3_LMHEAD_WAVES :: 4
LFM3_LMHEAD_GEMV_ROWS_PER_LANE :: 4
LFM3_LMHEAD_EPS :: f32(1.0e-5)

LFM3_LMHEAD_WARMUP_DISPATCHES :: 400
LFM3_LMHEAD_BENCH_DISPATCHES :: 50
LFM3_LMHEAD_BENCH_PASSES :: 3

@(private)
Lmhead_Params :: struct #packed {
	rows: u32,
	cols: u32,
	eps:  f32,
}

@(private)
Lmhead_Rms_Params :: struct #packed {
	n:              u32,
	has_residual:   u32,
	write_residual: u32,
	eps:            f32,
}

#assert(size_of(Lmhead_Params) == 12)
#assert(size_of(Lmhead_Rms_Params) == 16)

@(private)
Lmhead_Harness :: struct {
	ctx:       vk.Compute_Context,
	fused:     vk.Compute_Pipeline,
	rms:       vk.Compute_Pipeline,
	gemv:      vk.Compute_Pipeline,
	fused_set: vulkan.DescriptorSet,
	rms_set:   vulkan.DescriptorSet,
	gemv_set:  vulkan.DescriptorSet,
}

@(private)
lmhead_destroy :: proc(h: ^Lmhead_Harness) {
	if h.ctx.device == nil {
		return
	}
	vk.destroy_compute_pipeline(&h.ctx, &h.fused)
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
	shader, shader_err := vk.load_shader(shader_name)
	if shader_err != .None {
		fmt.printfln("skipping LM head test: %s (%s); run `mise run shaders` first", shader_name, vk.vk_error_string(shader_err))
		return {}, {}, false
	}
	defer vk.destroy_shader(&shader)

	created, pipeline_err := vk.create_compute_pipeline(ctx, shader.words, bindings, push_size)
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
	if h.ctx.caps.subgroup_size != 64 {
		fmt.printfln("skipping LM head GPU test: subgroup size is not 64")
		vk.vk_destroy(&h.ctx)
		return false
	}
	fused, fused_set, fused_ok := lmhead_pipeline(t, &h.ctx, "lfm3_lmhead_q6_k.spv", 4, size_of(Lmhead_Params))
	if !fused_ok {
		lmhead_destroy(h)
		return false
	}
	h.fused = fused
	h.fused_set = fused_set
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
lmhead_fused_groups :: proc(rows: int) -> u32 {
	per_workgroup := LFM3_LMHEAD_WAVES * LFM3_LMHEAD_ROWS_PER_LANE
	return u32((rows + per_workgroup - 1) / per_workgroup)
}

@(private)
lmhead_run_fused :: proc(
	t: ^testing.T,
	h: ^Lmhead_Harness,
	weights, x, norm_w, y: ^vk.Buffer,
	rows: int,
) -> bool {
	command, command_err := vk.cmd_begin(&h.ctx)
	testing.expectf(t, command_err == .None, "fused command buffer: %s", vk.vk_error_string(command_err))
	if command_err != .None {
		return false
	}
	vk.cmd_bind_pipeline(&command, &h.fused)
	if bind_err := vk.cmd_bind_buffers(&command, h.fused_set, []^vk.Buffer{weights, x, norm_w, y}); bind_err != .None {
		vk.cmd_cancel(&command)
		testing.expectf(t, false, "fused descriptor bind: %s", vk.vk_error_string(bind_err))
		return false
	}
	params := Lmhead_Params{rows = u32(rows), cols = LFM3_LMHEAD_COLS, eps = LFM3_LMHEAD_EPS}
	vk.cmd_push_constants(&command, &h.fused, &params, size_of(params))
	vk.cmd_dispatch(&command, lmhead_fused_groups(rows))
	if submit_err := vk.cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "fused submit: %s", vk.vk_error_string(submit_err))
		return false
	}
	return true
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
	gemv_params, groups := lfm3_vk_gemv_plan(rows, LFM3_LMHEAD_COLS, LFM3_LMHEAD_GEMV_ROWS_PER_LANE)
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
	y_fused, fused_ok := lmhead_create_logits(t, &h.ctx, rows, "lmhead fused output")
	if !fused_ok {
		return
	}
	defer vk.destroy_buffer(&h.ctx, &y_fused)
	y_separate, separate_ok := lmhead_create_logits(t, &h.ctx, rows, "lmhead separate output")
	if !separate_ok {
		return
	}
	defer vk.destroy_buffer(&h.ctx, &y_separate)

	if !lmhead_run_fused(t, h, &weights_buffer, &x_buffer, &norm_buffer, &y_fused, rows) {
		return
	}
	fused, fused_got_ok := lmhead_download_f32(t, &h.ctx, &y_fused, rows, "lmhead fused output")
	if !fused_got_ok {
		return
	}
	defer delete(fused)
	if !lmhead_run_separate(t, h, &weights_buffer, &x_buffer, &norm_buffer, &x_norm_buffer, &y_separate, rows) {
		return
	}
	separate, separate_got_ok := lmhead_download_f32(t, &h.ctx, &y_separate, rows, "lmhead separate output")
	if !separate_got_ok {
		return
	}
	defer delete(separate)

	lmhead_check(t, fused, expected, fmt.tprintf("lmhead %dx%d fused vs cpu", rows, cols))
	lmhead_check(t, fused, separate, fmt.tprintf("lmhead %dx%d fused vs separate", rows, cols))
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

// lmhead_record_rep records one benchmark repetition: the fused dispatch, or
// the separate norm + barrier + GEMV pair (the barrier the fused kernel
// removes). Returns false when a descriptor bind fails.
@(private)
lmhead_record_rep :: proc(
	h: ^Lmhead_Harness,
	command: ^vk.Command,
	fused_path: bool,
	weights, x, norm_w, x_norm, y: ^vk.Buffer,
	rows: int,
) -> bool {
	if fused_path {
		vk.cmd_bind_pipeline(command, &h.fused)
		if bind_err := vk.cmd_bind_buffers(command, h.fused_set, []^vk.Buffer{weights, x, norm_w, y}); bind_err != .None {
			return false
		}
		params := Lmhead_Params{rows = u32(rows), cols = LFM3_LMHEAD_COLS, eps = LFM3_LMHEAD_EPS}
		vk.cmd_push_constants(command, &h.fused, &params, size_of(params))
		vk.cmd_dispatch(command, lmhead_fused_groups(rows))
	} else {
		vk.cmd_bind_pipeline(command, &h.rms)
		if bind_err := vk.cmd_bind_buffers(command, h.rms_set, []^vk.Buffer{x, x, norm_w, x_norm}); bind_err != .None {
			return false
		}
		rms_params := Lmhead_Rms_Params{n = LFM3_LMHEAD_COLS, eps = LFM3_LMHEAD_EPS}
		vk.cmd_push_constants(command, &h.rms, &rms_params, size_of(rms_params))
		vk.cmd_dispatch(command, 1)
		vk.cmd_barrier_compute(command)
		vk.cmd_bind_pipeline(command, &h.gemv)
		if bind_err := vk.cmd_bind_buffers(command, h.gemv_set, []^vk.Buffer{weights, x_norm, y}); bind_err != .None {
			return false
		}
		gemv_params, groups := lfm3_vk_gemv_plan(rows, LFM3_LMHEAD_COLS, LFM3_LMHEAD_GEMV_ROWS_PER_LANE)
		vk.cmd_push_constants(command, &h.gemv, &gemv_params, size_of(gemv_params))
		vk.cmd_dispatch(command, groups)
	}
	// No trailing barrier between repetitions: like the src/vk GEMV bench,
	// reps run back to back so the timestamp measures the kernel stream, not
	// a repeated drain-and-ramp. The norm -> GEMV barrier inside the separate
	// path stays, because removing it is the point of the fused kernel.
	return true
}

// lmhead_bench_path times `fused` (one dispatch) or the separate norm + GEMV
// pair (with the barrier between them that the executor graph pays) on the
// full (128000, 2048) head inside one submission: 400 warm-up dispatches to
// leave the idle DPM state, then timestamped passes. Returns milliseconds per
// dispatch from the fastest pass.
@(private)
lmhead_bench_path :: proc(
	t: ^testing.T,
	h: ^Lmhead_Harness,
	fused_path: bool,
	weights, x, norm_w, x_norm, y: ^vk.Buffer,
	rows: int,
) -> (ms_per_dispatch: f64, ok: bool) {
	queries, query_err := vk.create_timestamp_queries(&h.ctx, 2 * LFM3_LMHEAD_BENCH_PASSES)
	testing.expectf(t, query_err == .None, "lmhead benchmark timestamps: %s", vk.vk_error_string(query_err))
	if query_err != .None {
		return 0, false
	}
	defer vk.destroy_timestamp_queries(&h.ctx, &queries)

	command, command_err := vk.cmd_begin(&h.ctx)
	testing.expectf(t, command_err == .None, "lmhead benchmark command buffer: %s", vk.vk_error_string(command_err))
	if command_err != .None {
		return 0, false
	}
	vk.cmd_reset_timestamps(&command, &queries)

	for _ in 0 ..< LFM3_LMHEAD_WARMUP_DISPATCHES {
		if !lmhead_record_rep(h, &command, fused_path, weights, x, norm_w, x_norm, y, rows) {
			vk.cmd_cancel(&command)
			testing.expectf(t, false, "lmhead benchmark warmup descriptor bind failed")
			return 0, false
		}
	}
	for pass in 0 ..< LFM3_LMHEAD_BENCH_PASSES {
		vk.cmd_write_timestamp(&command, &queries, u32(2 * pass))
		for _ in 0 ..< LFM3_LMHEAD_BENCH_DISPATCHES {
			if !lmhead_record_rep(h, &command, fused_path, weights, x, norm_w, x_norm, y, rows) {
				vk.cmd_cancel(&command)
				testing.expectf(t, false, "lmhead benchmark descriptor bind failed")
				return 0, false
			}
		}
		vk.cmd_write_timestamp(&command, &queries, u32(2 * pass + 1))
	}
	if submit_err := vk.cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "lmhead benchmark submit: %s", vk.vk_error_string(submit_err))
		return 0, false
	}

	best_ns: u64
	for pass in 0 ..< LFM3_LMHEAD_BENCH_PASSES {
		pass_ns, pass_err := vk.elapsed_ns(&h.ctx, queries, u32(2 * pass), u32(2 * pass + 1))
		testing.expectf(t, pass_err == .None, "lmhead benchmark timestamps: %s", vk.vk_error_string(pass_err))
		if pass_err != .None {
			return 0, false
		}
		// A cold DPM state can still be settling during the first pass, so the
		// fastest pass is the steady-state clock.
		if best_ns == 0 || pass_ns < best_ns {
			best_ns = pass_ns
		}
	}
	testing.expect(t, best_ns > 0, "LM head benchmark must have a positive GPU duration")
	if best_ns == 0 {
		return 0, false
	}
	return f64(best_ns) / 1_000_000.0 / f64(LFM3_LMHEAD_BENCH_DISPATCHES), true
}

@(test)
test_lfm3_vk_lmhead_q6_k_bench :: proc(t: ^testing.T) {
	harness: Lmhead_Harness
	if !lmhead_begin(t, &harness) {
		return
	}
	defer lmhead_destroy(&harness)

	rows := 128000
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

	weight_bytes := slice.to_bytes(weights)
	weights_buffer, weights_ok := lmhead_upload_bytes(t, &harness.ctx, weight_bytes, LFM3_VK_WEIGHT_TAIL_BYTES, "lmhead weights")
	if !weights_ok {
		return
	}
	defer vk.destroy_buffer(&harness.ctx, &weights_buffer)
	x_buffer, x_ok := lmhead_upload_f32(t, &harness.ctx, x, "lmhead hidden")
	if !x_ok {
		return
	}
	defer vk.destroy_buffer(&harness.ctx, &x_buffer)
	norm_buffer, norm_ok := lmhead_upload_f32(t, &harness.ctx, norm_w, "lmhead norm weight")
	if !norm_ok {
		return
	}
	defer vk.destroy_buffer(&harness.ctx, &norm_buffer)
	x_norm_buffer, x_norm_ok := lmhead_upload_f32(t, &harness.ctx, x_norm, "lmhead normalized scratch")
	if !x_norm_ok {
		return
	}
	defer vk.destroy_buffer(&harness.ctx, &x_norm_buffer)
	y_buffer, y_ok := lmhead_create_logits(t, &harness.ctx, rows, "lmhead benchmark output")
	if !y_ok {
		return
	}
	defer vk.destroy_buffer(&harness.ctx, &y_buffer)

	separate_ms, separate_ok := lmhead_bench_path(t, &harness, false, &weights_buffer, &x_buffer, &norm_buffer, &x_norm_buffer, &y_buffer, rows)
	if !separate_ok {
		return
	}
	fused_ms, fused_ok := lmhead_bench_path(t, &harness, true, &weights_buffer, &x_buffer, &norm_buffer, &x_norm_buffer, &y_buffer, rows)
	if !fused_ok {
		return
	}
	weight_gb := f64(len(weight_bytes)) / 1.0e9
	separate_gb_s := weight_gb / (separate_ms / 1000.0)
	fused_gb_s := weight_gb / (fused_ms / 1000.0)
	fmt.printfln(
		"lmhead %dx%d separate rms_norm+gemv_q6_k: %v ms, %v GB/s",
		rows,
		cols,
		separate_ms,
		separate_gb_s,
	)
	fmt.printfln(
		"lmhead %dx%d fused lfm3_lmhead_q6_k:      %v ms, %v GB/s",
		rows,
		cols,
		fused_ms,
		fused_gb_s,
	)
	// The 0.98 ms / 208 GB/s target for this shape is printed in the lines
	// above; the regression guard is that fusion beats the separate pair it
	// replaces (norm dispatch + barrier + GEMV) on the same clock.
	testing.expectf(t, fused_ms < separate_ms, "fused lmhead %v ms must beat separate %v ms", fused_ms, separate_ms)
}
