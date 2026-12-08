package vk

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import "../quant"
import "vendor:vulkan"

GEMV_WORKGROUP_INVOCATIONS :: 64
GEMV_BENCH_DISPATCHES :: 50
GEMV_WARMUP_DISPATCHES :: 5

Gemv_Params :: struct {
	n:             u32,
	k:             u32,
	output_offset: u32,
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
	shader, shader_err := load_shader(shader_name)
	testing.expectf(t, shader_err == .None, "%s: %s", shader_name, vk_error_string(shader_err))
	if shader_err != .None {
		return {}, {}
	}
	defer destroy_shader(&shader)

	created_pipeline, pipeline_err := create_compute_pipeline(ctx, shader.words, 3, size_of(Gemv_Params))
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

gemv_rows_per_workgroup :: proc(ctx: ^Compute_Context) -> int {
	if ctx.caps.subgroup_size == 0 || u32(GEMV_WORKGROUP_INVOCATIONS) % ctx.caps.subgroup_size != 0 {
		return 0
	}
	return GEMV_WORKGROUP_INVOCATIONS / int(ctx.caps.subgroup_size)
}

gemv_dispatch_rows :: proc(command: ^Command, ctx: ^Compute_Context, n: int) {
	rows_per_workgroup := gemv_rows_per_workgroup(ctx)
	ensure(rows_per_workgroup > 0, "subgroup size must divide the GEMV workgroup size")
	group_count := (n + rows_per_workgroup - 1) / rows_per_workgroup
	cmd_dispatch(command, u32(group_count))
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
	label: string,
) {
	weight_buffer, weight_err := create_buffer(ctx, u64(len(weights)), .Device_Local)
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
	params := Gemv_Params{n = u32(n), k = u32(k)}
	cmd_push_constants(&command, pipeline, &params, size_of(params))
	gemv_dispatch_rows(&command, ctx, n)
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
	run_gemv_case(t, ctx, pipeline, descriptor_set, slice.to_bytes(weights), x, expected, shape.n, shape.k, "Q4_K")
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
	run_gemv_case(t, ctx, pipeline, descriptor_set, slice.to_bytes(weights), x, expected, shape.n, shape.k, "Q5_K")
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
	run_gemv_case(t, ctx, pipeline, descriptor_set, slice.to_bytes(weights), x, expected, shape.n, shape.k, "Q6_K")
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
	testing.expect_value(t, ctx.caps.subgroup_size, u32(64))
	if gemv_rows_per_workgroup(&ctx) == 0 {
		return
	}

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
	label: string,
) {
	weight_buffer, weight_err := create_buffer(ctx, u64(len(weights)), .Device_Local)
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

	output_count := n * (GEMV_WARMUP_DISPATCHES + GEMV_BENCH_DISPATCHES)
	y_buffer, y_err := create_buffer(ctx, u64(output_count*size_of(f32)), .Device_Local)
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

	queries, query_err := create_timestamp_queries(ctx, 2)
	testing.expectf(t, query_err == .None, "%s benchmark timestamp pool: %s", label, vk_error_string(query_err))
	if query_err != .None {
		return
	}
	defer destroy_timestamp_queries(ctx, &queries)

	command, command_err := cmd_begin(ctx)
	testing.expectf(t, command_err == .None, "%s benchmark command buffer: %s", label, vk_error_string(command_err))
	if command_err != .None {
		return
	}
	cmd_reset_timestamps(&command, &queries)
	cmd_bind_pipeline(&command, pipeline)
	if bind_err := cmd_bind_buffers(&command, descriptor_set, []^Buffer{&weight_buffer, &x_buffer, &y_buffer}); bind_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "%s benchmark descriptor bind: %s", label, vk_error_string(bind_err))
		return
	}
	for index in 0..<GEMV_WARMUP_DISPATCHES {
		params := Gemv_Params{n = u32(n), k = u32(k), output_offset = u32(index*n)}
		cmd_push_constants(&command, pipeline, &params, size_of(params))
		gemv_dispatch_rows(&command, ctx, n)
	}
	cmd_write_timestamp(&command, &queries, 0)
	for index in 0..<GEMV_BENCH_DISPATCHES {
		output_offset := (GEMV_WARMUP_DISPATCHES + index) * n
		params := Gemv_Params{n = u32(n), k = u32(k), output_offset = u32(output_offset)}
		cmd_push_constants(&command, pipeline, &params, size_of(params))
		gemv_dispatch_rows(&command, ctx, n)
	}
	cmd_write_timestamp(&command, &queries, 1)
	if submit_err := cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "%s benchmark submit: %s", label, vk_error_string(submit_err))
		return
	}

	elapsed_ns, elapsed_err := elapsed_ns(ctx, queries, 0, 1)
	testing.expectf(t, elapsed_err == .None, "%s benchmark timestamps: %s", label, vk_error_string(elapsed_err))
	testing.expect(t, elapsed_ns > 0, "GEMV benchmark must have a positive GPU duration")
	if elapsed_err != .None || elapsed_ns == 0 {
		return
	}
	total_ms := f64(elapsed_ns) / 1_000_000.0
	ms_per_dispatch := total_ms / f64(GEMV_BENCH_DISPATCHES)
	effective_gb_per_second := f64(len(weights) * GEMV_BENCH_DISPATCHES) / f64(elapsed_ns)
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

@(test)
gemv_q4_q5_q6_k_bandwidth_7680x2048 :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping GEMV bandwidth benchmark: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	fmt.printfln("GEMV benchmark device: %s, subgroup size %d", device_name(&ctx), ctx.caps.subgroup_size)
	testing.expect_value(t, ctx.caps.subgroup_size, u32(64))
	if gemv_rows_per_workgroup(&ctx) == 0 {
		return
	}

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

	n := 7680
	k := 2048
	q4_weights := make([]quant.Block_Q4_K, n*k/quant.QK_K)
	defer delete(q4_weights)
	fill_gemv_q4(q4_weights)
	q4_x := make_gemv_activations(k, 3)
	defer delete(q4_x)
	benchmark_gemv(t, &ctx, &q4_pipeline, q4_set, slice.to_bytes(q4_weights), q4_x, n, k, "Q4_K")

	q5_weights := make([]quant.Block_Q5_K, n*k/quant.QK_K)
	defer delete(q5_weights)
	fill_gemv_q5(q5_weights)
	q5_x := make_gemv_activations(k, 7)
	defer delete(q5_x)
	benchmark_gemv(t, &ctx, &q5_pipeline, q5_set, slice.to_bytes(q5_weights), q5_x, n, k, "Q5_K")

	q6_weights := make([]quant.Block_Q6_K, n*k/quant.QK_K)
	defer delete(q6_weights)
	fill_gemv_q6(q6_weights)
	q6_x := make_gemv_activations(k, 11)
	defer delete(q6_x)
	benchmark_gemv(t, &ctx, &q6_pipeline, q6_set, slice.to_bytes(q6_weights), q6_x, n, k, "Q6_K")
}
