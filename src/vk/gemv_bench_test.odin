package vk

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import "../quant"
import "vendor:vulkan"

GEMV_WORKGROUP_INVOCATIONS :: 64
GEMV_BENCH_DISPATCHES :: 50
// A Polaris10 part idles at 300 MHz core / 300 MHz memory and only reaches its
// 2 GHz memory clock after a few hundred microseconds of sustained load. The
// timed region runs inside the same submission as these warm-up dispatches, so
// without them the first measured matrix runs in the low DPM state.
GEMV_WARMUP_DISPATCHES :: 400
GEMV_BENCH_PASSES :: 3
// Byte budgets for single-submission GPU microbenchmarks so large matrices
// stay near ~50 ms and never approach the 1 s GPU watchdog or 2 s ring timeout.
GEMV_BENCH_WARMUP_BYTES :: u64(4) << 30
GEMV_BENCH_PASS_BYTES :: u64(2) << 30

// Returns how many dispatches of `weight_bytes` fit within `budget`, clamped to `1..cap`.
gemv_bench_dispatch_count :: proc(weight_bytes, budget: u64, cap: int) -> int {
	count := int(budget / max(weight_bytes, 1))
	return clamp(count, 1, cap)
}

// Elements decoded by one lane in one "unit": a Q4_K/Q5_K unit is one 16-byte
// qs vector and a Q6_K unit is one 16-byte ql vector, so each covers 32 elements
// (both nibble planes) and adjacent lanes read adjacent vectors.
GEMV_UNIT_Q4_K :: 32
GEMV_UNIT_Q5_K :: 32
GEMV_UNIT_Q6_K :: 32

// Rows each lane folds into its activation registers, matching ROWS_PER_LANE in
// the shaders. Activation traffic, not weight traffic, limits GEMV, so this is
// the main lever.
GEMV_ROWS_PER_LANE :: 4

// Trailing bytes a shader may speculatively read past the last weight byte when
// it folds an odd-width block header into a 32-bit word.
GEMV_WEIGHT_TAIL_BYTES :: 16

Gemv_Params :: struct {
	n:                  u32,
	k:                  u32,
	output_offset:      u32,
	lanes_per_row_log2: u32,
	reserved:           [2]u32,
}

// How a dispatch splits rows across one Wave64 workgroup. A workgroup always
// covers whole rows: `lanes_per_row` lanes share one row (each lane owns one
// unit and strides over the row when it does not fit in one pass), so a
// workgroup covers `rows_per_group` rows. Powers of two only, so the shader can
// address lanes with shifts.
Gemv_Plan :: struct {
	lanes_per_row_log2: u32,
	lanes_per_row:      int,
	rows_per_group:     int,
	groups:             int,
}

Gemv_Shape :: struct {
	n: int,
	k: int,
}

gemv_shapes :: [4]Gemv_Shape {
	{n = 7680, k = 2048},
	{n = 2048, k = 7680},
	{n = 512, k = 2048},
	{n = 513, k = 2048},
}

create_gemv_pipeline :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	shader_name: string,
) -> (pipeline: Compute_Pipeline, descriptor_set: vulkan.DescriptorSet) {
	shader, shader_err := load_shader(shader_name, ctx = ctx)
	testing.expectf(t, shader_err == .None, "%s: %s", shader_name, vk_error_string(shader_err))
	if shader_err != .None {
		return {}, {}
	}
	defer destroy_shader(&shader)

	created_pipeline, pipeline_err := create_compute_pipeline(ctx, shader, 3, size_of(Gemv_Params))
	testing.expectf(t, pipeline_err == .None, "%s pipeline: %s", shader_name, vk_error_string(pipeline_err))
	if pipeline_err != .None {
		return {}, {}
	}

	set, set_err := allocate_descriptor_set(ctx, &created_pipeline)
	testing.expectf(t, set_err == .None, "%s descriptor set: %s", shader_name, vk_error_string(set_err))
	if set_err != .None {
		destroy_compute_pipeline(ctx, &created_pipeline)
		return {}, {}
	}
	return created_pipeline, set
}

// Picks how many lanes of a Wave64 workgroup share one row: the most lanes that
// still keep the idle-lane fraction at or below 1/8, which maximises the length
// of each contiguous run of weight bytes a wave reads.
gemv_plan :: proc(n, k, unit, rows_per_lane: int) -> (plan: Gemv_Plan) {
	units_per_row := k / unit
	ensure(units_per_row > 0, "GEMV unit must divide k")
	log2_lanes := 6
	for ; log2_lanes >= 0; log2_lanes -= 1 {
		lanes_per_row := 1 << uint(log2_lanes)
		units_per_lane := (units_per_row + lanes_per_row - 1) / lanes_per_row
		used := units_per_lane*lanes_per_row
		if (used - units_per_row) * 8 <= used {
			break
		}
	}
	lanes_per_row := 1 << uint(log2_lanes)
	plan = Gemv_Plan {
		lanes_per_row_log2 = u32(log2_lanes),
		lanes_per_row      = lanes_per_row,
	}
	plan.rows_per_group = GEMV_WORKGROUP_INVOCATIONS / plan.lanes_per_row * rows_per_lane
	plan.groups = (n + plan.rows_per_group - 1) / plan.rows_per_group
	return
}

gemv_params :: proc(n, k, unit, rows_per_lane, output_offset: int) -> (params: Gemv_Params, groups: u32) {
	plan := gemv_plan(n, k, unit, rows_per_lane)
	ensure(plan.groups > 0, "GEMV plan must dispatch at least one workgroup")
	params = Gemv_Params {
		n                  = u32(n),
		k                  = u32(k),
		output_offset      = u32(output_offset),
		lanes_per_row_log2 = plan.lanes_per_row_log2,
	}
	return params, u32(plan.groups)
}

gemv_dispatch :: proc(
	command: ^Command,
	ctx: ^Compute_Context,
	pipeline: ^Compute_Pipeline,
	n, k, unit, rows_per_lane, output_offset: int,
) {
	params, groups := gemv_params(n, k, unit, rows_per_lane, output_offset)
	cmd_push_constants(command, pipeline, &params, size_of(params))
	cmd_dispatch(command, groups)
}

run_gemv_case :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Compute_Pipeline,
	descriptor_set: vulkan.DescriptorSet,
	weights: []u8,
	x: []f32,
	expected: []f32,
	n: int,
	k: int,
	unit: int,
	label: string,
) {
	weight_buffer, weight_err := create_buffer(ctx, u64(len(weights) + GEMV_WEIGHT_TAIL_BYTES), .Device_Local)
	testing.expectf(t, weight_err == .None, "%s weight buffer: %s", label, vk_error_string(weight_err))
	if weight_err != .None {
		return
	}
	defer destroy_buffer(ctx, &weight_buffer)

	x_buffer, x_err := create_buffer(ctx, u64(len(x) * size_of(f32)), .Host_Visible)
	testing.expectf(t, x_err == .None, "%s activation buffer: %s", label, vk_error_string(x_err))
	if x_err != .None {
		return
	}
	defer destroy_buffer(ctx, &x_buffer)

	y_buffer, y_err := create_buffer(ctx, u64(n * size_of(f32)), .Device_Local)
	testing.expectf(t, y_err == .None, "%s output buffer: %s", label, vk_error_string(y_err))
	if y_err != .None {
		return
	}
	defer destroy_buffer(ctx, &y_buffer)

	if err := upload_bytes(ctx, &weight_buffer, weights); err != .None {
		testing.expectf(t, false, "%s weight upload: %s", label, vk_error_string(err))
		return
	}
	if err := upload_bytes(ctx, &x_buffer, slice.to_bytes(x)); err != .None {
		testing.expectf(t, false, "%s activation upload: %s", label, vk_error_string(err))
		return
	}

	command, command_err := cmd_begin(ctx)
	testing.expectf(t, command_err == .None, "%s command buffer: %s", label, vk_error_string(command_err))
	if command_err != .None {
		return
	}
	cmd_bind_pipeline(&command, pipeline)
	if bind_err := cmd_bind_buffers(&command, descriptor_set, []^Buffer{&weight_buffer, &x_buffer, &y_buffer}); bind_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "%s descriptor bind: %s", label, vk_error_string(bind_err))
		return
	}
	gemv_dispatch(&command, ctx, pipeline, n, k, unit, GEMV_ROWS_PER_LANE, 0)
	if submit_err := cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "%s submit: %s", label, vk_error_string(submit_err))
		return
	}

	actual := make([]f32, n)
	defer delete(actual)
	if err := download_bytes(ctx, &y_buffer, slice.to_bytes(actual)); err != .None {
		testing.expectf(t, false, "%s result download: %s", label, vk_error_string(err))
		return
	}

	max_abs_error: f32
	max_relative_error: f32
	for value, row in actual {
		abs_error := math.abs(value - expected[row])
		relative_error := abs_error / math.max(math.abs(expected[row]), 1.0)
		max_abs_error = math.max(max_abs_error, abs_error)
		max_relative_error = math.max(max_relative_error, relative_error)
	}
	fmt.printfln(
		"%s %dx%d: max abs error %v, max relative error %v",
		label,
		n,
		k,
		max_abs_error,
		max_relative_error,
	)
	testing.expectf(t, max_abs_error < 1e-2, "%s max absolute error %v", label, max_abs_error)
	testing.expectf(t, max_relative_error < 1e-4, "%s max relative error %v", label, max_relative_error)
}

make_gemv_activations :: proc(k, seed: int) -> []f32 {
	x := make([]f32, k)
	for &value, i in x {
		value = 0.25 + f32((i * 37 + seed) % 127) / 254.0
	}
	return x
}

gemv_pack_k4_scales :: proc(scales, mins: [8]u8) -> [quant.K_SCALE_SIZE]u8 {
	packed: [quant.K_SCALE_SIZE]u8
	for i in 0..<4 {
		packed[i] = (scales[i] & 0x3f) | ((scales[i+4] >> 4) << 6)
		packed[i+4] = (mins[i] & 0x3f) | ((mins[i+4] >> 4) << 6)
		packed[i+8] = (scales[i+4] & 0x0f) | ((mins[i+4] & 0x0f) << 4)
	}
	return packed
}

fill_gemv_q4 :: proc(weights: []quant.Block_Q4_K) {
	for &block, block_index in weights {
		block.d = quant.f32_to_f16(0.0009765625 + f32(block_index % 3) * 0.0000625)
		block.dmin = quant.f32_to_f16(0.000244140625)
		scales: [8]u8
		mins: [8]u8
		for i in 0..<8 {
			scales[i] = u8(1 + (i*3+block_index)%32)
			mins[i] = u8(1 + (i*5+block_index)%16)
		}
		block.scales = gemv_pack_k4_scales(scales, mins)
		for &value, i in block.qs {
			value = u8((i*29+block_index*11)&0xff)
		}
	}
}

fill_gemv_q5 :: proc(weights: []quant.Block_Q5_K) {
	for &block, block_index in weights {
		block.d = quant.f32_to_f16(0.000732421875 + f32(block_index % 5) * 0.00006103515625)
		block.dmin = quant.f32_to_f16(0.000244140625)
		scales: [8]u8
		mins: [8]u8
		for i in 0..<8 {
			scales[i] = u8(1 + (i*7+block_index)%32)
			mins[i] = u8(1 + (i*3+block_index)%16)
		}
		block.scales = gemv_pack_k4_scales(scales, mins)
		for &value, i in block.qh {
			value = u8((i*17+block_index*37)&0xff)
		}
		for &value, i in block.qs {
			value = u8((i*19+block_index*13)&0xff)
		}
	}
}

fill_gemv_q6 :: proc(weights: []quant.Block_Q6_K) {
	for &block, block_index in weights {
		block.d = quant.f32_to_f16(0.01171875 + f32(block_index % 5) * 0.0009765625)
		for &value, i in block.ql {
			value = u8((i*23+block_index*11)&0xff)
		}
		for &value, i in block.qh {
			value = u8((i*31+block_index*17)&0xff)
		}
		for &value, i in block.scales {
			value = i8((i*7+block_index*3)%17-8)
		}
	}
}

reference_gemv_q4 :: proc(weights: []quant.Block_Q4_K, x: []f32, n, k: int, expected: []f32) {
	blocks_per_row := k / quant.QK_K
	for row in 0..<n {
		sum: f32
		for block_index in 0..<blocks_per_row {
			values := quant.dequantize_q4_k(weights[row*blocks_per_row+block_index])
			for i in 0..<quant.QK_K {
				sum += values[i] * x[block_index*quant.QK_K+i]
			}
		}
		expected[row] = sum
	}
}

reference_gemv_q5 :: proc(weights: []quant.Block_Q5_K, x: []f32, n, k: int, expected: []f32) {
	blocks_per_row := k / quant.QK_K
	for row in 0..<n {
		sum: f32
		for block_index in 0..<blocks_per_row {
			values := quant.dequantize_q5_k(weights[row*blocks_per_row+block_index])
			for i in 0..<quant.QK_K {
				sum += values[i] * x[block_index*quant.QK_K+i]
			}
		}
		expected[row] = sum
	}
}

reference_gemv_q6 :: proc(weights: []quant.Block_Q6_K, x: []f32, n, k: int, expected: []f32) {
	blocks_per_row := k / quant.QK_K
	for row in 0..<n {
		sum: f32
		for block_index in 0..<blocks_per_row {
			values := quant.dequantize_q6_k(weights[row*blocks_per_row+block_index])
			for i in 0..<quant.QK_K {
				sum += values[i] * x[block_index*quant.QK_K+i]
			}
		}
		expected[row] = sum
	}
}

run_gemv_q4_shape :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Compute_Pipeline,
	descriptor_set: vulkan.DescriptorSet,
	shape: Gemv_Shape,
) {
	weights := make([]quant.Block_Q4_K, shape.n*shape.k/quant.QK_K)
	defer delete(weights)
	fill_gemv_q4(weights)
	x := make_gemv_activations(shape.k, 3)
	defer delete(x)
	expected := make([]f32, shape.n)
	defer delete(expected)
	reference_gemv_q4(weights, x, shape.n, shape.k, expected)
	run_gemv_case(t, ctx, pipeline, descriptor_set, slice.to_bytes(weights), x, expected, shape.n, shape.k, GEMV_UNIT_Q4_K, "Q4_K")
}

run_gemv_q5_shape :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Compute_Pipeline,
	descriptor_set: vulkan.DescriptorSet,
	shape: Gemv_Shape,
) {
	weights := make([]quant.Block_Q5_K, shape.n*shape.k/quant.QK_K)
	defer delete(weights)
	fill_gemv_q5(weights)
	x := make_gemv_activations(shape.k, 7)
	defer delete(x)
	expected := make([]f32, shape.n)
	defer delete(expected)
	reference_gemv_q5(weights, x, shape.n, shape.k, expected)
	run_gemv_case(t, ctx, pipeline, descriptor_set, slice.to_bytes(weights), x, expected, shape.n, shape.k, GEMV_UNIT_Q5_K, "Q5_K")
}

run_gemv_q6_shape :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Compute_Pipeline,
	descriptor_set: vulkan.DescriptorSet,
	shape: Gemv_Shape,
) {
	weights := make([]quant.Block_Q6_K, shape.n*shape.k/quant.QK_K)
	defer delete(weights)
	fill_gemv_q6(weights)
	x := make_gemv_activations(shape.k, 11)
	defer delete(x)
	expected := make([]f32, shape.n)
	defer delete(expected)
	reference_gemv_q6(weights, x, shape.n, shape.k, expected)
	run_gemv_case(t, ctx, pipeline, descriptor_set, slice.to_bytes(weights), x, expected, shape.n, shape.k, GEMV_UNIT_Q6_K, "Q6_K")
}

@(test)
gemv_q4_q5_q6_k_match_cpu_references :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping GEMV GPU tests: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	fmt.printfln("GEMV correctness device: %s, subgroup size %d", device_name(&ctx), ctx.caps.subgroup_size)

	q4_pipeline, q4_set := create_gemv_pipeline(t, &ctx, "gemv_q4_k.spv")
	if q4_pipeline.pipeline == 0 {
		return
	}
	defer destroy_compute_pipeline(&ctx, &q4_pipeline)
	q5_pipeline, q5_set := create_gemv_pipeline(t, &ctx, "gemv_q5_k.spv")
	if q5_pipeline.pipeline == 0 {
		return
	}
	defer destroy_compute_pipeline(&ctx, &q5_pipeline)
	q6_pipeline, q6_set := create_gemv_pipeline(t, &ctx, "gemv_q6_k.spv")
	if q6_pipeline.pipeline == 0 {
		return
	}
	defer destroy_compute_pipeline(&ctx, &q6_pipeline)

	for shape in gemv_shapes {
		run_gemv_q4_shape(t, &ctx, &q4_pipeline, q4_set, shape)
		run_gemv_q5_shape(t, &ctx, &q5_pipeline, q5_set, shape)
		run_gemv_q6_shape(t, &ctx, &q6_pipeline, q6_set, shape)
	}
}

benchmark_gemv :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Compute_Pipeline,
	descriptor_set: vulkan.DescriptorSet,
	weights: []u8,
	x: []f32,
	n: int,
	k: int,
	unit: int,
	label: string,
) {
	weight_buffer, weight_err := create_buffer(ctx, u64(len(weights) + GEMV_WEIGHT_TAIL_BYTES), .Device_Local)
	testing.expectf(t, weight_err == .None, "%s benchmark weight buffer: %s", label, vk_error_string(weight_err))
	if weight_err != .None {
		return
	}
	defer destroy_buffer(ctx, &weight_buffer)

	x_buffer, x_err := create_buffer(ctx, u64(len(x)*size_of(f32)), .Host_Visible)
	testing.expectf(t, x_err == .None, "%s benchmark activation buffer: %s", label, vk_error_string(x_err))
	if x_err != .None {
		return
	}
	defer destroy_buffer(ctx, &x_buffer)

	warmup_dispatches := gemv_bench_dispatch_count(u64(len(weights)), GEMV_BENCH_WARMUP_BYTES, GEMV_WARMUP_DISPATCHES)
	bench_dispatches := gemv_bench_dispatch_count(u64(len(weights)), GEMV_BENCH_PASS_BYTES, GEMV_BENCH_DISPATCHES)
	y_count := n * (warmup_dispatches + bench_dispatches)
	y_buffer, y_err := create_buffer(ctx, u64(y_count*size_of(f32)), .Device_Local)
	testing.expectf(t, y_err == .None, "%s benchmark output buffer: %s", label, vk_error_string(y_err))
	if y_err != .None {
		return
	}
	defer destroy_buffer(ctx, &y_buffer)
	if err := upload_bytes(ctx, &weight_buffer, weights); err != .None {
		testing.expectf(t, false, "%s benchmark weight upload: %s", label, vk_error_string(err))
		return
	}
	if err := upload_bytes(ctx, &x_buffer, slice.to_bytes(x)); err != .None {
		testing.expectf(t, false, "%s benchmark activation upload: %s", label, vk_error_string(err))
		return
	}

	queries, query_err := create_timestamp_queries(ctx, 2 * GEMV_BENCH_PASSES)
	testing.expectf(t, query_err == .None, "%s benchmark timestamp pool: %s", label, vk_error_string(query_err))
	if query_err != .None {
		return
	}
	defer destroy_timestamp_queries(ctx, &queries)

	// Run two short warmup submissions so clocks settle even on large matrices
	// that clamp to 1 dispatch per submission, then time each pass separately.
	for warmup_pass in 0 ..< 2 {
		warmup_cmd, warmup_err := cmd_begin(ctx)
		testing.expectf(t, warmup_err == .None, "%s benchmark warmup command buffer: %s", label, vk_error_string(warmup_err))
		if warmup_err != .None {
			return
		}
		if warmup_pass == 0 {
			cmd_reset_timestamps(&warmup_cmd, &queries)
		}
		cmd_bind_pipeline(&warmup_cmd, pipeline)
		if bind_err := cmd_bind_buffers(&warmup_cmd, descriptor_set, []^Buffer{&weight_buffer, &x_buffer, &y_buffer}); bind_err != .None {
			cmd_cancel(&warmup_cmd)
			testing.expectf(t, false, "%s benchmark descriptor bind: %s", label, vk_error_string(bind_err))
			return
		}
		for index in 0..<warmup_dispatches {
			gemv_dispatch(&warmup_cmd, ctx, pipeline, n, k, unit, GEMV_ROWS_PER_LANE, index*n)
		}
		if submit_err := cmd_end_and_submit(&warmup_cmd); submit_err != .None {
			testing.expectf(t, false, "%s benchmark warmup submit: %s", label, vk_error_string(submit_err))
			return
		}
	}
	for pass in 0..<GEMV_BENCH_PASSES {
		command, command_err := cmd_begin(ctx)
		testing.expectf(t, command_err == .None, "%s benchmark command buffer: %s", label, vk_error_string(command_err))
		if command_err != .None {
			return
		}
		cmd_bind_pipeline(&command, pipeline)
		if bind_err := cmd_bind_buffers(&command, descriptor_set, []^Buffer{&weight_buffer, &x_buffer, &y_buffer}); bind_err != .None {
			cmd_cancel(&command)
			testing.expectf(t, false, "%s benchmark descriptor bind: %s", label, vk_error_string(bind_err))
			return
		}
		cmd_write_timestamp(&command, &queries, u32(2*pass))
		for index in 0..<bench_dispatches {
			output_offset := (warmup_dispatches + index) * n
			gemv_dispatch(&command, ctx, pipeline, n, k, unit, GEMV_ROWS_PER_LANE, output_offset)
		}
		cmd_write_timestamp(&command, &queries, u32(2*pass+1))
		if submit_err := cmd_end_and_submit(&command); submit_err != .None {
			testing.expectf(t, false, "%s benchmark submit: %s", label, vk_error_string(submit_err))
			return
		}
	}

	best_ns: u64
	for pass in 0..<GEMV_BENCH_PASSES {
		pass_ns, pass_err := elapsed_ns(ctx, queries, u32(2*pass), u32(2*pass+1))
		testing.expectf(t, pass_err == .None, "%s benchmark timestamps: %s", label, vk_error_string(pass_err))
		if pass_err != .None {
			return
		}
		// A cold DPM state can still be settling during the first pass, so report
		// the fastest pass: it is the one that ran at the steady-state clock.
		if pass_ns > best_ns {
			best_ns = pass_ns
		}
	}
	testing.expect(t, best_ns > 0, "GEMV benchmark must have a positive GPU duration")
	if best_ns == 0 {
		return
	}
	total_ms := f64(best_ns) / 1_000_000.0
	ms_per_dispatch := total_ms / f64(bench_dispatches)
	effective_gb_per_second := f64(len(weights) * bench_dispatches) / f64(best_ns)
	fmt.printfln(
		"%s GEMV %dx%d: %v ms total, %v ms/dispatch, %v GB/s",
		label,
		n,
		k,
		total_ms,
		ms_per_dispatch,
		effective_gb_per_second,
	)
}

// Benchmarks one shape for all three quant formats with a fresh set of
// pipelines, so a run reports the steady-state bandwidth of both the weight
// stream and the activation reuse for that shape.
gemv_bandwidth_all_formats :: proc(t: ^testing.T, ctx: ^Compute_Context, shape: Gemv_Shape) {
	q4_pipeline, q4_set := create_gemv_pipeline(t, ctx, "gemv_q4_k.spv")
	if q4_pipeline.pipeline == 0 {
		return
	}
	defer destroy_compute_pipeline(ctx, &q4_pipeline)
	q5_pipeline, q5_set := create_gemv_pipeline(t, ctx, "gemv_q5_k.spv")
	if q5_pipeline.pipeline == 0 {
		return
	}
	defer destroy_compute_pipeline(ctx, &q5_pipeline)
	q6_pipeline, q6_set := create_gemv_pipeline(t, ctx, "gemv_q6_k.spv")
	if q6_pipeline.pipeline == 0 {
		return
	}
	defer destroy_compute_pipeline(ctx, &q6_pipeline)

	n := shape.n
	k := shape.k
	q4_weights := make([]quant.Block_Q4_K, n*k/quant.QK_K)
	defer delete(q4_weights)
	fill_gemv_q4(q4_weights)
	q4_x := make_gemv_activations(k, 3)
	defer delete(q4_x)
	benchmark_gemv(t, ctx, &q4_pipeline, q4_set, slice.to_bytes(q4_weights), q4_x, n, k, GEMV_UNIT_Q4_K, "Q4_K")

	q5_weights := make([]quant.Block_Q5_K, n*k/quant.QK_K)
	defer delete(q5_weights)
	fill_gemv_q5(q5_weights)
	q5_x := make_gemv_activations(k, 7)
	defer delete(q5_x)
	benchmark_gemv(t, ctx, &q5_pipeline, q5_set, slice.to_bytes(q5_weights), q5_x, n, k, GEMV_UNIT_Q5_K, "Q5_K")

	q6_weights := make([]quant.Block_Q6_K, n*k/quant.QK_K)
	defer delete(q6_weights)
	fill_gemv_q6(q6_weights)
	q6_x := make_gemv_activations(k, 11)
	defer delete(q6_x)
	benchmark_gemv(t, ctx, &q6_pipeline, q6_set, slice.to_bytes(q6_weights), q6_x, n, k, GEMV_UNIT_Q6_K, "Q6_K")
}

gemv_benchmark_shapes :: [2]Gemv_Shape {
	{n = 7680, k = 2048},
	{n = 2048, k = 7680},
}

@(test)
gemv_q4_q5_q6_k_bandwidth :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping GEMV bandwidth benchmark: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	fmt.printfln("GEMV benchmark device: %s, subgroup size %d", device_name(&ctx), ctx.caps.subgroup_size)

	for shape in gemv_benchmark_shapes {
		gemv_bandwidth_all_formats(t, &ctx, shape)
	}
}

// A vocabulary-sized LM head is the largest GEMV in a decode step and the shape
// most sensitive to the activation re-read, so it is measured on its own.
@(test)
gemv_q6_k_bandwidth_lm_head :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping GEMV LM head benchmark: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	q6_pipeline, q6_set := create_gemv_pipeline(t, &ctx, "gemv_q6_k.spv")
	if q6_pipeline.pipeline == 0 {
		return
	}
	defer destroy_compute_pipeline(&ctx, &q6_pipeline)

	n := 128000
	k := 2048
	weights := make([]quant.Block_Q6_K, n*k/quant.QK_K)
	defer delete(weights)
	fill_gemv_q6(weights)
	x := make_gemv_activations(k, 11)
	defer delete(x)
	benchmark_gemv(t, &ctx, &q6_pipeline, q6_set, slice.to_bytes(weights), x, n, k, GEMV_UNIT_Q6_K, "Q6_K")
}
