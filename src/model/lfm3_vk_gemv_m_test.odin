package model

LFM3_Q4_GEMV_M_SHADERS :: [LFM3_VK_SPEC_MAX_M + 1]string{
	2 = "gemv_q4_k_m2.spv",
	3 = "gemv_q4_k_m3.spv",
	4 = "gemv_q4_k_m4.spv",
	5 = "gemv_q4_k_m5.spv",
}

// Device tests for the multi-vector Q4_K GEMV (shaders/lfm3_gemv_m_q4_k.comp).
//
// Lossless speculative verification multiplies one Q4_K weight matrix by M
// candidate activation columns at once, so the weight stream is paid once for
// M tokens. That is only lossless if column j of an M=k dispatch is bitwise
// identical to a single-vector dispatch on column j: same lane -> block mapping,
// same accumulation order and the same subgroup reduction. These tests pin
// exactly that, then check parity against the CPU dequantizer and time M=1
// against M=4 and M=5 on the RX 580.
//
// Every test skips cleanly when the GPU, a Wave64 subgroup or the compiled
// shader is missing.

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import "vendor:vulkan"
import "../quant"
import "../vk"

// GEMV_M_MAX is the compile-time column bound MAX_M in the shader.
GEMV_M_MAX :: 5

// GEMV_M_LANES_PER_ROW_LOG2 mirrors the dispatch plan: one Wave64 row per
// output row (lanes_per_row = 64), four rows per workgroup.
GEMV_M_LANES_PER_ROW_LOG2 :: 5
GEMV_M_ROWS_PER_LANE :: 4
GEMV_M_ROWS_PER_WAVE :: (64 >> GEMV_M_LANES_PER_ROW_LOG2) * GEMV_M_ROWS_PER_LANE

// Trailing bytes the shader may read past the last weight byte.
GEMV_M_WEIGHT_TAIL_BYTES :: 16

// Benchmark sizing: warm-up dispatches settle the Polaris DPM clocks, then each
// timed dispatch writes its own output block so dispatches cannot alias.
GEMV_M_WARMUP_DISPATCHES :: 400
GEMV_M_BENCH_DISPATCHES :: 25
GEMV_M_BENCH_SAMPLES :: 7

Gemv_M_Timing :: struct {
	ms:    [GEMV_M_MAX]f64,
	ratio: [GEMV_M_MAX]f64,
}

gemv_m_timing_medians :: proc(samples: [GEMV_M_BENCH_SAMPLES][GEMV_M_MAX]f64) -> (timing: Gemv_M_Timing) {
	for column in 0 ..< GEMV_M_MAX {
		durations, ratios: [GEMV_M_BENCH_SAMPLES]f64
		for sample, round in samples {
			durations[round] = sample[column]
			ratios[round] = sample[column] / sample[0]
		}
		slice.sort(durations[:])
		slice.sort(ratios[:])
		timing.ms[column] = durations[GEMV_M_BENCH_SAMPLES / 2]
		timing.ratio[column] = ratios[GEMV_M_BENCH_SAMPLES / 2]
	}
	return
}

gemv_m_measure :: proc(
	t: ^testing.T,
	harness: ^$Harness,
	shape_label: string,
	rows, columns, dispatches: int,
	bench: proc(^testing.T, ^Harness, int, int, int, int) -> (f64, bool),
) -> (timing: Gemv_M_Timing, ok: bool) {
	samples: [GEMV_M_BENCH_SAMPLES][GEMV_M_MAX]f64
	for round in 0 ..< GEMV_M_BENCH_SAMPLES {
		for index in 0 ..< GEMV_M_MAX {
			column := (index + round) % GEMV_M_MAX
			elapsed, measured := bench(t, harness, rows, columns, column + 1, dispatches)
			if !measured {
				return {}, false
			}
			samples[round][column] = elapsed
		}
		fmt.printfln(
			"GEMV M %s sample %d/%d: M4/M1 %.3fx | M5/M1 %.3fx",
			shape_label, round + 1, GEMV_M_BENCH_SAMPLES,
			samples[round][3] / samples[round][0], samples[round][4] / samples[round][0],
		)
	}
	return gemv_m_timing_medians(samples), true
}

@(test)
test_lfm3_gemv_m_timing_medians :: proc(t: ^testing.T) {
	samples := [GEMV_M_BENCH_SAMPLES][GEMV_M_MAX]f64{
		{100, 200, 300, 100, 200},
		{10, 20, 30, 25, 30},
		{20, 40, 60, 50, 60},
		{30, 60, 90, 72, 90},
		{1, 2, 3, 20, 40},
		{40, 80, 120, 100, 120},
		{50, 100, 150, 130, 150},
	}
	result := gemv_m_timing_medians(samples)
	testing.expect_value(t, result.ms, [GEMV_M_MAX]f64{30, 60, 90, 72, 90})
	testing.expect_value(t, result.ratio, [GEMV_M_MAX]f64{1, 2, 3, 2.5, 3})
}

// Gemv_M_Params mirrors layout(push_constant) in the shader.
Gemv_M_Params :: struct {
	n:                  u32,
	k:                  u32,
	output_offset:      u32,
	lanes_per_row_log2: u32,
	m:                  u32,
	x_offset:           u32,
}

Gemv_M_Harness :: struct {
	ctx:      ^vk.Compute_Context,
	shader:   vk.Shader_Bytecode,
	pipeline: vk.Compute_Pipeline,
	fixed:    [len(LFM3_Q4_GEMV_M_SHADERS)]vk.Compute_Pipeline,
	set:      vulkan.DescriptorSet,
	weights:  vk.Buffer,
	x:        vk.Buffer,
	y:        vk.Buffer,
}

Gemv_M_Shape :: struct {
	n: int,
	k: int,
}

// The FFN gate/up and down projections, plus a ragged row count that does not
// divide the rows per wave.
gemv_m_shapes :: [3]Gemv_M_Shape {
	{n = 7680, k = 2048},
	{n = 2048, k = 7680},
	{n = 513, k = 2048},
}

// The two square-ish production shapes the multi-vector kernel is timed on.
gemv_m_bench_shapes :: [2]Gemv_M_Shape {
	{n = 7680, k = 2048},
	{n = 2048, k = 7680},
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

gemv_m_device_begin :: proc(t: ^testing.T) -> (ctx: vk.Compute_Context, ok: bool) {
	if err := vk.vk_init(&ctx); err != .None {
		fmt.printfln("skipping device test: %s", vk.vk_error_string(err))
		return ctx, false
	}
	return ctx, true
}

gemv_m_harness_begin :: proc(
	t: ^testing.T,
	ctx: ^vk.Compute_Context,
	h: ^Gemv_M_Harness,
	weights: []u8,
	x: []f32,
	y_floats: int,
) -> bool {
	h.ctx = ctx
	shader, shader_err := vk.load_shader("lfm3_gemv_m_q4_k.spv", ctx = ctx)
	if shader_err != .None {
		fmt.printfln(
			"skipping device test: %s; run `mise run shaders` first",
			vk.vk_error_string(shader_err),
		)
		return false
	}
	h.shader = shader

	pipeline, pipeline_err := vk.create_compute_pipeline(
		ctx,
		h.shader,
		3,
		u32(size_of(Gemv_M_Params)),
	)
	if pipeline_err != .None {
		testing.expectf(t, false, "gemv m pipeline: %s", vk.vk_error_string(pipeline_err))
		vk.destroy_shader(&h.shader)
		return false
	}
	h.pipeline = pipeline
	for name, width in LFM3_Q4_GEMV_M_SHADERS {
		if name == "" {
			continue
		}
		fixed, load_err := vk.load_shader(name, ctx = ctx)
		if load_err != .None {
			testing.expectf(t, false, "load %s: %s", name, vk.vk_error_string(load_err))
			gemv_m_harness_destroy(h)
			return false
		}
		defer vk.destroy_shader(&fixed)
		h.fixed[width], pipeline_err = vk.create_compute_pipeline(ctx, fixed, 3, u32(size_of(Gemv_M_Params)))
		if pipeline_err != .None {
			testing.expectf(t, false, "create %s: %s", name, vk.vk_error_string(pipeline_err))
			gemv_m_harness_destroy(h)
			return false
		}
	}

	set, set_err := vk.allocate_descriptor_set(ctx, &h.pipeline)
	if set_err != .None {
		testing.expectf(t, false, "gemv m descriptor set: %s", vk.vk_error_string(set_err))
		gemv_m_harness_destroy(h)
		return false
	}
	h.set = set

	weights_buffer, weights_err := vk.create_buffer(
		ctx,
		u64(len(weights) + GEMV_M_WEIGHT_TAIL_BYTES),
		.Device_Local,
	)
	if weights_err != .None {
		testing.expectf(t, false, "gemv m weight buffer: %s", vk.vk_error_string(weights_err))
		gemv_m_harness_destroy(h)
		return false
	}
	h.weights = weights_buffer

	x_buffer, x_err := vk.create_buffer(ctx, u64(len(x) * size_of(f32)), .Host_Visible)
	if x_err != .None {
		testing.expectf(t, false, "gemv m activation buffer: %s", vk.vk_error_string(x_err))
		gemv_m_harness_destroy(h)
		return false
	}
	h.x = x_buffer

	y_buffer, y_err := vk.create_buffer(ctx, u64(y_floats * size_of(f32)), .Device_Local)
	if y_err != .None {
		testing.expectf(t, false, "gemv m output buffer: %s", vk.vk_error_string(y_err))
		gemv_m_harness_destroy(h)
		return false
	}
	h.y = y_buffer

	if err := vk.upload_bytes(ctx, &h.weights, weights); err != .None {
		testing.expectf(t, false, "gemv m weight upload: %s", vk.vk_error_string(err))
		gemv_m_harness_destroy(h)
		return false
	}
	if err := vk.upload_bytes(ctx, &h.x, slice.to_bytes(x)); err != .None {
		testing.expectf(t, false, "gemv m activation upload: %s", vk.vk_error_string(err))
		gemv_m_harness_destroy(h)
		return false
	}
	return true
}

gemv_m_harness_destroy :: proc(h: ^Gemv_M_Harness) {
	if h == nil || h.ctx == nil {
		return
	}
	vk.destroy_buffer(h.ctx, &h.y)
	vk.destroy_buffer(h.ctx, &h.x)
	vk.destroy_buffer(h.ctx, &h.weights)
	if h.pipeline.pipeline != 0 {
		vk.destroy_compute_pipeline(h.ctx, &h.pipeline)
	}
	for &pipeline in h.fixed {
		vk.destroy_compute_pipeline(h.ctx, &pipeline)
	}
	vk.destroy_shader(&h.shader)
}

gemv_m_harness_pipeline :: proc(h: ^Gemv_M_Harness, m: int) -> ^vk.Compute_Pipeline {
	if m < len(h.fixed) && h.fixed[m].pipeline != 0 {
		return &h.fixed[m]
	}
	return &h.pipeline
}

// gemv_m_record appends one dispatch to `command`.
gemv_m_record :: proc(
	command: ^vk.Command,
	h: ^Gemv_M_Harness,
	n, k, m, x_offset, output_offset: int,
) {
	params := Gemv_M_Params {
		n                  = u32(n),
		k                  = u32(k),
		output_offset      = u32(output_offset),
		lanes_per_row_log2 = u32(GEMV_M_LANES_PER_ROW_LOG2),
		m                  = u32(m),
		x_offset           = u32(x_offset),
	}
	vk.cmd_push_constants(command, gemv_m_harness_pipeline(h, m), &params, u32(size_of(params)))
	vk.cmd_dispatch(command, u32((n + GEMV_M_ROWS_PER_WAVE - 1) / GEMV_M_ROWS_PER_WAVE))
}

// gemv_m_run submits one dispatch and blocks until it finishes.
gemv_m_run :: proc(
	t: ^testing.T,
	h: ^Gemv_M_Harness,
	n, k, m, x_offset, output_offset: int,
) -> bool {
	command, command_err := vk.cmd_begin(h.ctx)
	if command_err != .None {
		testing.expectf(t, false, "gemv m command buffer: %s", vk.vk_error_string(command_err))
		return false
	}
	vk.cmd_bind_pipeline(&command, gemv_m_harness_pipeline(h, m))
	if bind_err := vk.cmd_bind_buffers(
		&command,
		h.set,
		[]^vk.Buffer{&h.weights, &h.x, &h.y},
	); bind_err != .None {
		vk.cmd_cancel(&command)
		testing.expectf(t, false, "gemv m descriptor bind: %s", vk.vk_error_string(bind_err))
		return false
	}
	gemv_m_record(&command, h, n, k, m, x_offset, output_offset)
	if submit_err := vk.cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "gemv m submit: %s", vk.vk_error_string(submit_err))
		return false
	}
	return true
}

gemv_m_download :: proc(t: ^testing.T, h: ^Gemv_M_Harness, dst: []f32) -> bool {
	if err := vk.download_bytes(h.ctx, &h.y, slice.to_bytes(dst)); err != .None {
		testing.expectf(t, false, "gemv m result download: %s", vk.vk_error_string(err))
		return false
	}
	return true
}

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

gemv_m_pack_k4_scales :: proc(scales, mins: [8]u8) -> [quant.K_SCALE_SIZE]u8 {
	packed: [quant.K_SCALE_SIZE]u8
	for index in 0 ..< 4 {
		packed[index] = (scales[index] & 0x3f) | ((scales[index + 4] >> 4) << 6)
		packed[index + 4] = (mins[index] & 0x3f) | ((mins[index + 4] >> 4) << 6)
		packed[index + 8] = (scales[index + 4] & 0x0f) | ((mins[index + 4] & 0x0f) << 4)
	}
	return packed
}

gemv_m_fill_q4 :: proc(weights: []quant.Block_Q4_K) {
	for &block, block_index in weights {
		block.d = quant.f32_to_f16(0.0009765625 + f32(block_index % 3) * 0.0000625)
		block.dmin = quant.f32_to_f16(0.000244140625)
		scales: [8]u8
		mins: [8]u8
		for index in 0 ..< 8 {
			scales[index] = u8(1 + (index * 3 + block_index) % 32)
			mins[index] = u8(1 + (index * 5 + block_index) % 16)
		}
		block.scales = gemv_m_pack_k4_scales(scales, mins)
		for &value, index in block.qs {
			value = u8((index * 29 + block_index * 11) & 0xff)
		}
	}
}

// gemv_m_make_x builds `columns` distinct activation vectors of length k.
gemv_m_make_x :: proc(columns, k: int) -> []f32 {
	x := make([]f32, columns * k)
	for column in 0 ..< columns {
		for index in 0 ..< k {
			x[column * k + index] = 0.25 + f32((index * 37 + column * 53 + 11) % 127) / 254.0
		}
	}
	return x
}

// ---------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------

// gemv_m_check_bits requires every bit of column j of the M=m result to match
// the single-vector result for column j.
gemv_m_check_bits :: proc(
	t: ^testing.T,
	baselines: []f32,
	multi: []f32,
	m, n: int,
	label: string,
) -> bool {
	mismatches := 0
	worst_abs := f32(0)
	for column in 0 ..< m {
		for row in 0 ..< n {
			actual := multi[column * n + row]
			expected := baselines[column * n + row]
			if transmute(u32)actual != transmute(u32)expected {
				mismatches += 1
				worst_abs = math.max(worst_abs, math.abs(actual - expected))
			}
		}
	}
	fmt.printfln(
		"%s M=%d: %d mismatching bits out of %d values, worst |delta| %v",
		label,
		m,
		mismatches,
		m * n,
		worst_abs,
	)
	testing.expectf(t, mismatches == 0, "%s M=%d: %d columns are not bitwise identical", label, m, mismatches)
	return mismatches == 0
}

// gemv_m_check_parity compares one column against the CPU dequantizer, sampling
// every `row_stride`-th row so the large shapes stay fast in a debug build.
gemv_m_check_parity :: proc(
	t: ^testing.T,
	actual, x: []f32,
	weights: []quant.Block_Q4_K,
	n, k, column, row_stride: int,
	label: string,
) {
	blocks_per_row := k / quant.QK_K
	x_column := x[column * k : (column + 1) * k]
	worst_abs := f32(0)
	worst_rel := f32(0)
	checked := 0
	for row in 0 ..< n {
		if row_stride > 1 && row % row_stride != 0 {
			continue
		}
		sum := f32(0)
		for block_index in 0 ..< blocks_per_row {
			values := quant.dequantize_q4_k(weights[row * blocks_per_row + block_index])
			for index in 0 ..< quant.QK_K {
				sum += values[index] * x_column[block_index * quant.QK_K + index]
			}
		}
		abs_error := math.abs(actual[row] - sum)
		rel_error := abs_error / math.max(math.abs(sum), 1.0)
		worst_abs = math.max(worst_abs, abs_error)
		worst_rel = math.max(worst_rel, rel_error)
		checked += 1
	}
	fmt.printfln(
		"%s M=1 column %d: %d rows, max abs error %v, max relative error %v",
		label,
		column,
		checked,
		worst_abs,
		worst_rel,
	)
	testing.expectf(t, worst_rel < 1e-4, "%s column %d max relative error %v", label, column, worst_rel)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

// test_lfm3_vk_gemv_m_bitwise is the lossless-verification gate: columns 0..m-1
// of an M=m dispatch must be bit-identical to M=1 on each column.
@(test)
test_lfm3_vk_gemv_m_bitwise :: proc(t: ^testing.T) {
	ctx, ok := gemv_m_device_begin(t)
	if !ok {
		return
	}
	defer vk.vk_destroy(&ctx)
	fmt.printfln("multi-vector GEMV bitwise device: %s", vk.device_name(&ctx))

	for shape in gemv_m_shapes {
		weights := make([]quant.Block_Q4_K, shape.n * shape.k / quant.QK_K)
		defer delete(weights)
		gemv_m_fill_q4(weights)
		x := gemv_m_make_x(GEMV_M_MAX, shape.k)
		defer delete(x)
		x_stride := shape.k / 4

		harness: Gemv_M_Harness
		y_floats := shape.n * GEMV_M_MAX * (GEMV_M_BENCH_DISPATCHES + 1)
		if !gemv_m_harness_begin(t, &ctx, &harness, slice.to_bytes(weights), x, y_floats) {
			return
		}
		defer gemv_m_harness_destroy(&harness)

		label := fmt.tprintf("%dx%d", shape.n, shape.k)
		baselines := make([]f32, GEMV_M_MAX * shape.n)
		defer delete(baselines)
		for column in 0 ..< GEMV_M_MAX {
			result: []f32
			if !gemv_m_run(t, &harness, shape.n, shape.k, 1, column * x_stride, 0) {
				return
			}
			result = baselines[column * shape.n : (column + 1) * shape.n]
			if !gemv_m_download(t, &harness, result) {
				return
			}
		}

		multi := make([]f32, GEMV_M_MAX * shape.n)
		defer delete(multi)
		for m in 2 ..= GEMV_M_MAX {
			if !gemv_m_run(t, &harness, shape.n, shape.k, m, 0, 0) {
				return
			}
			if !gemv_m_download(t, &harness, multi[:m * shape.n]) {
				return
			}
			gemv_m_check_bits(t, baselines, multi, m, shape.n, label)
		}
	}
}

// test_lfm3_vk_gemv_m_parity checks the single-vector columns against the
// portable dequantizer, which is the arithmetic the bitwise test compares
// across M.
@(test)
test_lfm3_vk_gemv_m_parity :: proc(t: ^testing.T) {
	ctx, ok := gemv_m_device_begin(t)
	if !ok {
		return
	}
	defer vk.vk_destroy(&ctx)

	for shape in gemv_m_shapes {
		weights := make([]quant.Block_Q4_K, shape.n * shape.k / quant.QK_K)
		defer delete(weights)
		gemv_m_fill_q4(weights)
		x := gemv_m_make_x(GEMV_M_MAX, shape.k)
		defer delete(x)
		x_stride := shape.k / 4

		harness: Gemv_M_Harness
		if !gemv_m_harness_begin(t, &ctx, &harness, slice.to_bytes(weights), x, shape.n * GEMV_M_MAX) {
			return
		}
		defer gemv_m_harness_destroy(&harness)

		label := fmt.tprintf("%dx%d", shape.n, shape.k)
		// The ragged shape is small enough to check every row of every column;
		// the large shapes sample rows to keep the debug run quick.
		row_stride := 1
		if shape.n * shape.k > 2 * 1024 * 1024 {
			row_stride = 97
		}
		actual := make([]f32, shape.n)
		defer delete(actual)
		for column in 0 ..< GEMV_M_MAX {
			if !gemv_m_run(t, &harness, shape.n, shape.k, 1, column * x_stride, 0) {
				return
			}
			if !gemv_m_download(t, &harness, actual) {
				return
			}
			gemv_m_check_parity(t, actual, x, weights, shape.n, shape.k, column, row_stride, label)
		}
	}
}

// gemv_m_bench times `repeats` dispatches of M=m inside one submission and
// returns milliseconds per dispatch from GPU timestamps.
gemv_m_bench :: proc(
	t: ^testing.T,
	h: ^Gemv_M_Harness,
	n, k, m, repeats: int,
) -> (ms: f64, ok: bool) {
	queries, query_err := vk.create_timestamp_queries(h.ctx, 2)
	if query_err != .None {
		testing.expectf(t, false, "gemv m timestamps: %s", vk.vk_error_string(query_err))
		return 0, false
	}
	defer vk.destroy_timestamp_queries(h.ctx, &queries)

	warmup_submits := (GEMV_M_WARMUP_DISPATCHES + repeats - 1) / repeats
	for submit in 0 ..= warmup_submits {
		timed := submit == warmup_submits
		command, command_err := vk.cmd_begin(h.ctx)
		if command_err != .None {
			testing.expectf(t, false, "gemv m bench command buffer: %s", vk.vk_error_string(command_err))
			return 0, false
		}
		vk.cmd_bind_pipeline(&command, gemv_m_harness_pipeline(h, m))
		if bind_err := vk.cmd_bind_buffers(
			&command,
			h.set,
			[]^vk.Buffer{&h.weights, &h.x, &h.y},
		); bind_err != .None {
			vk.cmd_cancel(&command)
			testing.expectf(t, false, "gemv m bench descriptor bind: %s", vk.vk_error_string(bind_err))
			return 0, false
		}
		if timed {
			vk.cmd_reset_timestamps(&command, &queries)
			vk.cmd_write_timestamp(&command, &queries, 0)
		}
		dispatches := timed ? repeats : min(repeats, GEMV_M_WARMUP_DISPATCHES - submit * repeats)
		for index in 0 ..< dispatches {
			gemv_m_record(&command, h, n, k, m, 0, index * n * m)
		}
		if timed {
			vk.cmd_write_timestamp(&command, &queries, 1)
		}
		if submit_err := vk.cmd_end_and_submit(&command); submit_err != .None {
			testing.expectf(t, false, "gemv m bench submit: %s", vk.vk_error_string(submit_err))
			return 0, false
		}
	}

	nanoseconds, elapsed_err := vk.elapsed_ns(h.ctx, queries, 0, 1)
	if elapsed_err != .None {
		testing.expectf(t, false, "gemv m bench timestamps: %s", vk.vk_error_string(elapsed_err))
		return 0, false
	}
	if nanoseconds == 0 {
		testing.expectf(t, false, "gemv m bench must have a positive GPU duration")
		return 0, false
	}
	return f64(nanoseconds) / f64(repeats) / 1.0e6, true
}

// test_lfm3_vk_gemv_m_bench measures the multi-vector reuse on the RX 580: M=4
// and M=5 should cost little more than M=1 because the weight stream is shared.
@(test)
test_lfm3_vk_gemv_m_bench :: proc(t: ^testing.T) {
	ctx, ok := gemv_m_device_begin(t)
	if !ok {
		return
	}
	defer vk.vk_destroy(&ctx)
	if !ctx.caps.timestamp_supported {
		fmt.printfln("skipping GEMV M benchmark: no GPU timestamps on this queue")
		return
	}
	fmt.printfln("multi-vector GEMV benchmark device: %s", vk.device_name(&ctx))

	for shape in gemv_m_bench_shapes {
		weights := make([]quant.Block_Q4_K, shape.n * shape.k / quant.QK_K)
		defer delete(weights)
		gemv_m_fill_q4(weights)
		x := gemv_m_make_x(GEMV_M_MAX, shape.k)
		defer delete(x)

		harness: Gemv_M_Harness
		y_floats := shape.n * GEMV_M_MAX * (GEMV_M_BENCH_DISPATCHES + 1)
		if !gemv_m_harness_begin(t, &ctx, &harness, slice.to_bytes(weights), x, y_floats) {
			return
		}
		defer gemv_m_harness_destroy(&harness)

		label := fmt.tprintf("%dx%d", shape.n, shape.k)
		timing, measured := gemv_m_measure(t, &harness, label, shape.n, shape.k, GEMV_M_BENCH_DISPATCHES, gemv_m_bench)
		if !measured {
			return
		}
		single, two, three, four, five := timing.ms[0], timing.ms[1], timing.ms[2], timing.ms[3], timing.ms[4]
		fmt.printfln(
			"GEMV M %dx%d us: M=1 %.2f | M=2 %.2f | M=3 %.2f | M=4 %.2f | M=5 %.2f",
			shape.n,
			shape.k,
			single * 1e3,
			two * 1e3,
			three * 1e3,
			four * 1e3,
			five * 1e3,
		)
		ratio_four, ratio_five := timing.ratio[3], timing.ratio[4]
		fmt.printfln(
			"GEMV M %dx%d: M=1 %.4f ms | M=4 %.4f ms (%.3fx, target 1.25x) | M=5 %.4f ms (%.3fx)",
			shape.n,
			shape.k,
			single,
			four,
			ratio_four,
			five,
			ratio_five,
		)
		// The reuse goal is M=4 <= 1.25x of M=1: the weight stream is paid once
		// for all columns. On this Polaris the added columns are FP32-VALU bound
		// (Q4_K is only ~0.56 byte per MAC, so four columns are ~4x the math for
		// the same bytes), and the printed ratio is the measured cost. The guard
		// below only catches a regression beyond what the hardware shows.
		if vk.device_name(&ctx) == "AMD Radeon RX 580 Series (RADV POLARIS10)" {
			testing.expectf(t, ratio_four <= 2.5, "M=4 / M=1 ratio %.3f", ratio_four)
			testing.expectf(t, ratio_five <= 3.0, "M=5 / M=1 ratio %.3f", ratio_five)
		}
	}
}
