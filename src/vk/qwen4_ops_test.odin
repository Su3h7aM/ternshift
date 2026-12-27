package vk

import "core:fmt"
import "core:math"
import "core:slice"
import "core:mem"
import "core:testing"
import "vendor:vulkan"
import "../cpu"
import "../quant"

// Push-constant layouts mirror the Qwen4 shader interfaces.
Qwen4_HC_Params :: struct #packed {
	operation: u32,
	streams:   u32,
	width:     u32,
	low_rank:  u32,
	eps:       f32,
}

Qwen4_MoE_Params :: struct #packed {
	experts:      u32,
	top_k:        u32,
	renorm_floor: f32,
}

#assert(size_of(Qwen4_HC_Params) == 20)
#assert(size_of(Qwen4_MoE_Params) == 12)

Qwen4_Test_Pipeline :: struct {
	pipeline: Compute_Pipeline,
	set:      vulkan.DescriptorSet,
}

qwen4_pipeline_create :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	shader_name: string,
	bindings: int,
	push_size: u32,
	features: []Bento_Feature = nil,
) -> (result: Qwen4_Test_Pipeline, ok: bool) {
	shader, shader_err := load_shader(shader_name, ctx = ctx, extra_features = features)
	if shader_err != .None {
		testing.expectf(t, false, "%s: %s; run `mise run shaders` first", shader_name, vk_error_string(shader_err))
		return {}, false
	}
	defer destroy_shader(&shader)

	pipeline, pipeline_err := create_compute_pipeline(ctx, shader, bindings, push_size)
	if pipeline_err != .None {
		testing.expectf(t, false, "%s pipeline: %s", shader_name, vk_error_string(pipeline_err))
		return {}, false
	}
	set, set_err := allocate_descriptor_set(ctx, &pipeline)
	if set_err != .None {
		testing.expectf(t, false, "%s descriptor set: %s", shader_name, vk_error_string(set_err))
		destroy_compute_pipeline(ctx, &pipeline)
		return {}, false
	}
	return Qwen4_Test_Pipeline{pipeline = pipeline, set = set}, true
}

qwen4_pipeline_destroy :: proc(ctx: ^Compute_Context, pipeline: ^Qwen4_Test_Pipeline) {
	destroy_compute_pipeline(ctx, &pipeline.pipeline)
	pipeline^ = {}
}

qwen4_buffer_create :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	size: u64,
	kind: Buffer_Kind,
) -> (buffer: Buffer, ok: bool) {
	created, err := create_buffer(ctx, size, kind)
	if err != .None {
		testing.expectf(t, false, "create_buffer (%d bytes): %s", size, vk_error_string(err))
		return {}, false
	}
	return created, true
}

qwen4_upload_raw :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	bytes: []u8,
	extra_bytes: int = 0,
) -> (buffer: Buffer, ok: bool) {
	buffer, ok = qwen4_buffer_create(t, ctx, u64(len(bytes) + extra_bytes), .Device_Local)
	if !ok {
		return {}, false
	}
	if err := upload_bytes(ctx, &buffer, bytes); err != .None {
		testing.expectf(t, false, "upload_bytes: %s", vk_error_string(err))
		destroy_buffer(ctx, &buffer)
		return {}, false
	}
	return buffer, true
}

qwen4_upload_f32 :: proc(t: ^testing.T, ctx: ^Compute_Context, values: []f32) -> (buffer: Buffer, ok: bool) {
	return qwen4_upload_raw(t, ctx, slice.to_bytes(values))
}

qwen4_download_f32 :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	buffer: ^Buffer,
	count: int,
) -> (values: []f32, ok: bool) {
	values = make([]f32, count)
	if err := download_bytes(ctx, buffer, slice.to_bytes(values)); err != .None {
		testing.expectf(t, false, "download_bytes: %s", vk_error_string(err))
		delete(values)
		return nil, false
	}
	return values, true
}

qwen4_dispatch_single :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Qwen4_Test_Pipeline,
	buffers: []^Buffer,
	push: rawptr,
	push_size: u32,
	groups_x: u32,
	groups_y: u32 = 1,
	groups_z: u32 = 1,
) -> bool {
	command, command_err := cmd_begin(ctx)
	if command_err != .None {
		testing.expectf(t, false, "cmd_begin: %s", vk_error_string(command_err))
		return false
	}
	cmd_bind_pipeline(&command, &pipeline.pipeline)
	if bind_err := cmd_bind_buffers(&command, pipeline.set, buffers); bind_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "cmd_bind_buffers: %s", vk_error_string(bind_err))
		return false
	}
	cmd_push_constants(&command, &pipeline.pipeline, push, push_size)
	cmd_dispatch(&command, groups_x, groups_y, groups_z)
	if err := cmd_end_and_submit(&command); err != .None {
		testing.expectf(t, false, "compute dispatch: %s", vk_error_string(err))
		return false
	}
	return true
}

qwen4_expect_close :: proc(t: ^testing.T, got, want: []f32, label: string) {
	if len(got) != len(want) {
		testing.expectf(t, false, "%s: got %d values, want %d", label, len(got), len(want))
		return
	}
	max_abs_error: f32
	max_rel_error: f32
	worst := 0
	for i in 0..<len(want) {
		abs_error := math.abs(got[i] - want[i])
		rel_scale := math.max(math.abs(want[i]), 1e-3)
		rel_error := abs_error / rel_scale
		if abs_error > max_abs_error {
			max_abs_error = abs_error
			worst = i
		}
		max_rel_error = math.max(max_rel_error, rel_error)
	}
	fmt.printfln("%s: max_abs_err=%v max_rel_err=%v at %d", label, max_abs_error, max_rel_error, worst)
	testing.expectf(
		t,
		max_abs_error < 1e-4 && max_rel_error < 1e-4,
		"%s mismatch at %d: got %v want %v; max_abs_err=%v max_rel_err=%v",
		label,
		worst,
		got[worst],
		want[worst],
		max_abs_error,
		max_rel_error,
	)
}

qwen4_rand :: proc(state: ^u32) -> f32 {
	state^ = state^ * u32(1664525) + u32(1013904223)
	return f32(state^ >> 8) * (2.0 / f32(1 << 24)) - 1.0
}

qwen4_fill_random :: proc(values: []f32, seed: u32, scale: f32 = 1.0) {
	state := seed
	for &value in values {
		value = qwen4_rand(&state) * scale
	}
}

// ---------------------------------------------------------------------------
// Wave64 GEMV kernels and steady-state bandwidth
// ---------------------------------------------------------------------------

qwen4_reference_gemv_q8_0 :: proc(weights: []quant.Block_Q8_0, x, expected: []f32, n, k: int) {
	blocks_per_row := k / quant.QK8_0
	for row in 0..<n {
		sum := f32(0)
		for block in 0..<blocks_per_row {
			decoded := quant.dequantize_q8_0(weights[row*blocks_per_row+block])
			for i in 0..<quant.QK8_0 {
				sum += decoded[i] * x[block*quant.QK8_0+i]
			}
		}
		expected[row] = sum
	}
}

qwen4_reference_gemv_iq4_xs :: proc(weights: []quant.Block_IQ4_XS, x, expected: []f32, n, k: int) {
	blocks_per_row := k / quant.QK_K
	for row in 0..<n {
		sum := f32(0)
		for block in 0..<blocks_per_row {
			decoded := quant.dequantize_iq4_xs(weights[row*blocks_per_row+block])
			for i in 0..<quant.QK_K {
				sum += decoded[i] * x[block*quant.QK_K+i]
			}
		}
		expected[row] = sum
	}
}

qwen4_reference_gemv_bf16 :: proc(weights: []u16, x, expected: []f32, n, k: int) {
	for row in 0..<n {
		sum := f32(0)
		for i in 0..<k {
			sum += quant.bf16_to_f32(weights[row*k+i]) * x[i]
		}
		expected[row] = sum
	}
}

qwen4_gemv_case :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Qwen4_Test_Pipeline,
	weights: []u8,
	x: []f32,
	expected: []f32,
	n, k, unit: int,
	label: string,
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
	output_buffer, output_ok := qwen4_buffer_create(t, ctx, u64(n*size_of(f32)), .Device_Local)
	if !output_ok {
		return
	}
	defer destroy_buffer(ctx, &output_buffer)

	command, command_err := cmd_begin(ctx)
	if command_err != .None {
		testing.expectf(t, false, "%s cmd_begin: %s", label, vk_error_string(command_err))
		return
	}
	cmd_bind_pipeline(&command, &pipeline.pipeline)
	if bind_err := cmd_bind_buffers(
		&command,
		pipeline.set,
		[]^Buffer{&weight_buffer, &x_buffer, &output_buffer},
	); bind_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "%s bind: %s", label, vk_error_string(bind_err))
		return
	}
	gemv_dispatch(&command, ctx, &pipeline.pipeline, n, k, unit, GEMV_ROWS_PER_LANE, 0)
	if err := cmd_end_and_submit(&command); err != .None {
		testing.expectf(t, false, "%s submit: %s", label, vk_error_string(err))
		return
	}
	actual, actual_ok := qwen4_download_f32(t, ctx, &output_buffer, n)
	if !actual_ok {
		return
	}
	defer delete(actual)
	qwen4_expect_close(t, actual, expected, label)
}

qwen4_benchmark_gemv :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Qwen4_Test_Pipeline,
	weights: []u8,
	x: []f32,
	n, k, unit: int,
	label: string,
) -> f64 {
	weight_buffer, weight_ok := qwen4_upload_raw(t, ctx, weights, GEMV_WEIGHT_TAIL_BYTES)
	if !weight_ok {
		return 0
	}
	defer destroy_buffer(ctx, &weight_buffer)
	x_buffer, x_ok := qwen4_upload_f32(t, ctx, x)
	if !x_ok {
		return 0
	}
	defer destroy_buffer(ctx, &x_buffer)
	warmup_dispatches := gemv_bench_dispatch_count(u64(len(weights)), GEMV_BENCH_WARMUP_BYTES, GEMV_WARMUP_DISPATCHES)
	bench_dispatches := gemv_bench_dispatch_count(u64(len(weights)), GEMV_BENCH_PASS_BYTES, GEMV_BENCH_DISPATCHES)
	output_count := n * (warmup_dispatches + bench_dispatches)
	output_buffer, output_ok := qwen4_buffer_create(t, ctx, u64(output_count*size_of(f32)), .Device_Local)
	if !output_ok {
		return 0
	}
	defer destroy_buffer(ctx, &output_buffer)
	queries, query_err := create_timestamp_queries(ctx, u32(2*GEMV_BENCH_PASSES))
	if query_err != .None {
		testing.expectf(t, false, "%s timestamp pool: %s", label, vk_error_string(query_err))
		return 0
	}
	defer destroy_timestamp_queries(ctx, &queries)

	for warmup_pass in 0 ..< 2 {
		command, command_err := cmd_begin(ctx)
		if command_err != .None {
			testing.expectf(t, false, "%s cmd_begin: %s", label, vk_error_string(command_err))
			return 0
		}
		if warmup_pass == 0 {
			cmd_reset_timestamps(&command, &queries)
		}
		cmd_bind_pipeline(&command, &pipeline.pipeline)
		if bind_err := cmd_bind_buffers(
			&command,
			pipeline.set,
			[]^Buffer{&weight_buffer, &x_buffer, &output_buffer},
		); bind_err != .None {
			cmd_cancel(&command)
			testing.expectf(t, false, "%s bind: %s", label, vk_error_string(bind_err))
			return 0
		}
		for index in 0..<warmup_dispatches {
			gemv_dispatch(&command, ctx, &pipeline.pipeline, n, k, unit, GEMV_ROWS_PER_LANE, index*n)
		}
		if err := cmd_end_and_submit(&command); err != .None {
			testing.expectf(t, false, "%s warmup submit: %s", label, vk_error_string(err))
			return 0
		}
	}
	for pass in 0..<GEMV_BENCH_PASSES {
		pass_cmd, pass_err := cmd_begin(ctx)
		if pass_err != .None {
			testing.expectf(t, false, "%s command: %s", label, vk_error_string(pass_err))
			return 0
		}
		cmd_bind_pipeline(&pass_cmd, &pipeline.pipeline)
		if bind_err := cmd_bind_buffers(
			&pass_cmd,
			pipeline.set,
			[]^Buffer{&weight_buffer, &x_buffer, &output_buffer},
		); bind_err != .None {
			cmd_cancel(&pass_cmd)
			testing.expectf(t, false, "%s bind: %s", label, vk_error_string(bind_err))
			return 0
		}
		cmd_write_timestamp(&pass_cmd, &queries, u32(2*pass))
		for index in 0..<bench_dispatches {
			gemv_dispatch(
				&pass_cmd,
				ctx,
				&pipeline.pipeline,
				n,
				k,
				unit,
				GEMV_ROWS_PER_LANE,
				(warmup_dispatches+index)*n,
			)
		}
		cmd_write_timestamp(&pass_cmd, &queries, u32(2*pass+1))
		if err := cmd_end_and_submit(&pass_cmd); err != .None {
			testing.expectf(t, false, "%s submit: %s", label, vk_error_string(err))
			return 0
		}
	}

	best_ns := u64(0)
	for pass in 0..<GEMV_BENCH_PASSES {
		elapsed, elapsed_err := elapsed_ns(ctx, queries, u32(2*pass), u32(2*pass+1))
		if elapsed_err != .None {
			testing.expectf(t, false, "%s timestamp read: %s", label, vk_error_string(elapsed_err))
			return 0
		}
		if elapsed > 0 && (best_ns == 0 || elapsed < best_ns) {
			best_ns = elapsed
		}
	}
	testing.expectf(t, best_ns > 0, "%s needs positive GPU duration", label)
	if best_ns == 0 {
		return 0
	}
	gb_per_second := f64(len(weights) * bench_dispatches) / f64(best_ns)
	fmt.printfln("%s %dx%d: %v GB/s after %d warmup dispatches", label, n, k, gb_per_second, warmup_dispatches)
	return gb_per_second
}

qwen4_fill_activations :: proc(x: []f32) {
	for &value, i in x {
		value = 0.2 + f32(i % 11) * 0.00390625
	}
}

qwen4_fill_q8_weights :: proc(weights: []quant.Block_Q8_0) {
	for &block, block_index in weights {
		block.d = quant.f32_to_f16(0.00390625 + f32(block_index % 3) * 0.000244140625)
		for &value, i in block.qs {
			value = i8(1 + (i*7+block_index*3)%31)
		}
	}
}

// qwen4_gpu_q8_bytes repacks 34-byte host Q8_0 blocks into the 36-byte GPU
// layout the device kernels read. The caller owns the result.
qwen4_gpu_q8_bytes :: proc(t: ^testing.T, weights: []quant.Block_Q8_0) -> []u8 {
	gpu, ok := quant.repack_q8_0_blocks_for_gpu(weights)
	testing.expect(t, ok, "Q8_0 GPU repack needs whole blocks")
	return gpu
}

qwen4_fill_iq4_xs_weights :: proc(weights: []quant.Block_IQ4_XS) {
	for &block, block_index in weights {
		block.d = quant.f32_to_f16(0.0009765625)
		for sub_block in 0..<8 {
			scale := u8(33 + (sub_block+block_index)%8)
			block.scales_l[sub_block/2] |= (scale & 0x0f) << u8((sub_block & 1) * 4)
			block.scales_h |= u16((scale >> 4) & 0x03) << u16(sub_block * 2)
		}
		for &value, i in block.qs {
			low := u8(8 + (i+block_index)%8)
			high := u8(8 + (i*3+block_index)%8)
			value = low | (high << 4)
		}
	}
}

qwen4_fill_bf16_weights :: proc(weights: []u16) {
	for &value, i in weights {
		value = quant.f32_to_bf16(0.05 + f32(i % 13) * 0.001953125)
	}
}

qwen4_run_gemv_correctness :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	q8_pipeline, iq4_pipeline, bf16_pipeline: ^Qwen4_Test_Pipeline,
) {
	n :: 7
	k :: 2048
	x := make([]f32, k)
	defer delete(x)
	qwen4_fill_activations(x)
	expected := make([]f32, n)
	defer delete(expected)

	q8 := make([]quant.Block_Q8_0, n*k/quant.QK8_0)
	defer delete(q8)
	qwen4_fill_q8_weights(q8)
	qwen4_reference_gemv_q8_0(q8, x, expected, n, k)
	q8_gpu := qwen4_gpu_q8_bytes(t, q8)
	defer delete(q8_gpu)
	qwen4_gemv_case(t, ctx, q8_pipeline, q8_gpu, x, expected, n, k, 32, "Q8_0 GEMV")

	iq4 := make([]quant.Block_IQ4_XS, n*k/quant.QK_K)
	defer delete(iq4)
	qwen4_fill_iq4_xs_weights(iq4)
	qwen4_reference_gemv_iq4_xs(iq4, x, expected, n, k)
	qwen4_gemv_case(t, ctx, iq4_pipeline, slice.to_bytes(iq4), x, expected, n, k, 32, "IQ4_XS GEMV")

	bf16 := make([]u16, n*k)
	defer delete(bf16)
	qwen4_fill_bf16_weights(bf16)
	qwen4_reference_gemv_bf16(bf16, x, expected, n, k)
	qwen4_gemv_case(t, ctx, bf16_pipeline, slice.to_bytes(bf16), x, expected, n, k, 8, "BF16 GEMV")
}

qwen4_benchmark_shapes :: [2]Gemv_Shape {
	{n = 7680, k = 2048},
	{n = 2048, k = 8192},
}

qwen4_benchmark_q8_shape :: proc(t: ^testing.T, ctx: ^Compute_Context, pipeline: ^Qwen4_Test_Pipeline, shape: Gemv_Shape) -> f64 {
	weights := make([]quant.Block_Q8_0, shape.n*shape.k/quant.QK8_0)
	defer delete(weights)
	qwen4_fill_q8_weights(weights)
	x := make([]f32, shape.k)
	defer delete(x)
	qwen4_fill_activations(x)
	gpu_weights := qwen4_gpu_q8_bytes(t, weights)
	defer delete(gpu_weights)
	return qwen4_benchmark_gemv(t, ctx, pipeline, gpu_weights, x, shape.n, shape.k, 32, "Q8_0 GEMV")
}

qwen4_benchmark_iq4_shape :: proc(t: ^testing.T, ctx: ^Compute_Context, pipeline: ^Qwen4_Test_Pipeline, shape: Gemv_Shape) -> f64 {
	weights := make([]quant.Block_IQ4_XS, shape.n*shape.k/quant.QK_K)
	defer delete(weights)
	qwen4_fill_iq4_xs_weights(weights)
	x := make([]f32, shape.k)
	defer delete(x)
	qwen4_fill_activations(x)
	return qwen4_benchmark_gemv(t, ctx, pipeline, slice.to_bytes(weights), x, shape.n, shape.k, 32, "IQ4_XS GEMV")
}

qwen4_benchmark_bf16_shape :: proc(t: ^testing.T, ctx: ^Compute_Context, pipeline: ^Qwen4_Test_Pipeline, shape: Gemv_Shape) -> f64 {
	weights := make([]u16, shape.n*shape.k)
	defer delete(weights)
	qwen4_fill_bf16_weights(weights)
	x := make([]f32, shape.k)
	defer delete(x)
	qwen4_fill_activations(x)
	return qwen4_benchmark_gemv(t, ctx, pipeline, slice.to_bytes(weights), x, shape.n, shape.k, 8, "BF16 GEMV")
}

@(test)
qwen4_gemv_q8_0_half_blocks_match_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Q8_0 GEMV GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	pipeline, ok := qwen4_pipeline_create(t, &ctx, "gemv_q8_0.spv", 3, u32(size_of(Gemv_Params)))
	if !ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)

	ROWS :: 7
	block_counts := [5]int{1, 3, 64, 65, 256}
	for blocks in block_counts {
		cols := blocks * quant.QK8_0
		weights := make([]quant.Block_Q8_0, ROWS*blocks)
		defer delete(weights)
		qwen4_fill_q8_weights(weights)
		for &block, index in weights {
			for &value, offset in block.qs {
				value = i8((index*17 + offset*31)%256 - 128)
			}
		}
		input := make([]f32, cols)
		defer delete(input)
		for &value, index in input {
			value = f32(index%23 - 11) / 16
		}
		expected: [ROWS]f32
		qwen4_reference_gemv_q8_0(weights, input, expected[:], ROWS, cols)
		gpu_weights := qwen4_gpu_q8_bytes(t, weights)
		defer delete(gpu_weights)
		qwen4_gemv_case(t, &ctx, &pipeline, gpu_weights, input, expected[:], ROWS, cols, quant.QK8_0, "Q8_0 half blocks")
	}
}

@(test)
qwen4_gemv_formats_match_cpu_and_reach_bandwidth_target :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 GEMV GPU tests: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	fmt.printfln("Qwen4 GEMV device: %s, subgroup size %d", device_name(&ctx), ctx.caps.subgroup_size)
	q8_pipeline, q8_ok := qwen4_pipeline_create(t, &ctx, "gemv_q8_0.spv", 3, u32(size_of(Gemv_Params)))
	if !q8_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &q8_pipeline)
	iq4_pipeline, iq4_ok := qwen4_pipeline_create(t, &ctx, "gemv_iq4_xs.spv", 3, u32(size_of(Gemv_Params)))
	if !iq4_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &iq4_pipeline)
	bf16_pipeline, bf16_ok := qwen4_pipeline_create(t, &ctx, "gemv_bf16.spv", 3, u32(size_of(Gemv_Params)))
	if !bf16_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &bf16_pipeline)

	qwen4_run_gemv_correctness(t, &ctx, &q8_pipeline, &iq4_pipeline, &bf16_pipeline)
	if device_name(&ctx) != "AMD Radeon RX 580 Series (RADV POLARIS10)" {
		return
	}
	for shape in qwen4_benchmark_shapes {
		q8_bandwidth := qwen4_benchmark_q8_shape(t, &ctx, &q8_pipeline, shape)
		iq4_bandwidth := qwen4_benchmark_iq4_shape(t, &ctx, &iq4_pipeline, shape)
		bf16_bandwidth := qwen4_benchmark_bf16_shape(t, &ctx, &bf16_pipeline, shape)
		testing.expectf(t, q8_bandwidth >= 175.0, "Q8_0 %dx%d reached %v GB/s; target is 175 GB/s", shape.n, shape.k, q8_bandwidth)
		testing.expectf(t, iq4_bandwidth >= 175.0, "IQ4_XS %dx%d reached %v GB/s; target is 175 GB/s", shape.n, shape.k, iq4_bandwidth)
		testing.expectf(t, bf16_bandwidth >= 175.0, "BF16 %dx%d reached %v GB/s; target is 175 GB/s", shape.n, shape.k, bf16_bandwidth)
	}
}

@(test)
qwen4_iq_lowbit_gemv_shaders_match_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 IQ GEMV GPU tests: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	Case :: struct {
		name:        string,
		shader:      string,
		block_bytes: int,
		is_iq1_m:    bool,
	}
	cases := [7]Case{
		{"IQ2_XXS", "gemv_iq2_xxs.spv", size_of(quant.Block_IQ2_XXS), false},
		{"IQ2_XS",  "gemv_iq2_xs.spv",  size_of(quant.Block_IQ2_XS),  false},
		{"IQ2_S",   "gemv_iq2_s.spv",   size_of(quant.Block_IQ2_S),   false},
		{"IQ3_XXS", "gemv_iq3_xxs.spv", size_of(quant.Block_IQ3_XXS), false},
		{"IQ3_S",   "gemv_iq3_s.spv",   size_of(quant.Block_IQ3_S),   false},
		{"IQ1_S",   "gemv_iq1_s.spv",   size_of(quant.Block_IQ1_S),   false},
		{"IQ1_M",   "gemv_iq1_m.spv",   size_of(quant.Block_IQ1_M),   true},
	}
	shapes := [2][2]int{{7, 2048}, {13, 512}}
	for entry in cases {
		pipeline, ok := qwen4_pipeline_create(t, &ctx, entry.shader, 3, u32(size_of(Gemv_Params)))
		if !ok {
			return
		}
		defer qwen4_pipeline_destroy(&ctx, &pipeline)
		for shape in shapes {
			n := shape[0]
			k := shape[1]
			blocks_per_row := k / quant.QK_K
			total_blocks := n * blocks_per_row
			raw := make([]u8, total_blocks * entry.block_bytes)
			defer delete(raw)
			for bi in 0 ..< total_blocks {
				base := bi * entry.block_bytes
				if entry.is_iq1_m {
					for j in 0 ..< 32 {
						raw[base+j] = u8((bi*31 + j*37 + 13) & 0xff)
					}
					for j in 0 ..< 16 {
						raw[base+32+j] = u8((bi*19 + j*53 + 7) & 0xff)
					}
					sc := [4]u16{
						u16((bi*17 + 0x0123) & 0x0fff),
						u16((bi*23 + 0x0456) & 0x0fff),
						u16(0x8000 | ((bi*29 + 0x0789) & 0x0fff)),
						u16(0x2000 | ((bi*31 + 0x0abc) & 0x0fff)),
					}
					for s_idx in 0 ..< 4 {
						raw[base+48+2*s_idx+0] = u8(sc[s_idx] & 0xff)
						raw[base+48+2*s_idx+1] = u8(sc[s_idx] >> 8)
					}
				} else {
					d := quant.f32_to_f16(0.015625 + 0.00390625 * f32(bi % 5))
					raw[base+0] = u8(d & 0xff)
					raw[base+1] = u8(d >> 8)
					for j in 2 ..< entry.block_bytes {
						raw[base+j] = u8((bi*41 + j*37 + 19) & 0xff)
					}
				}
			}
			x := make([]f32, k)
			defer delete(x)
			qwen4_fill_random(x, 0x9100 + u32(k), 0.5)
			expected := make([]f32, n)
			defer delete(expected)
			deq := make([]f32, n * k)
			defer delete(deq)
			switch entry.name {
			case "IQ2_XXS":
				quant.dequantize_row_iq2_xxs(slice.reinterpret([]quant.Block_IQ2_XXS, raw), deq)
			case "IQ2_XS":
				quant.dequantize_row_iq2_xs(slice.reinterpret([]quant.Block_IQ2_XS, raw), deq)
			case "IQ2_S":
				quant.dequantize_row_iq2_s(slice.reinterpret([]quant.Block_IQ2_S, raw), deq)
			case "IQ3_XXS":
				quant.dequantize_row_iq3_xxs(slice.reinterpret([]quant.Block_IQ3_XXS, raw), deq)
			case "IQ3_S":
				quant.dequantize_row_iq3_s(slice.reinterpret([]quant.Block_IQ3_S, raw), deq)
			case "IQ1_S":
				quant.dequantize_row_iq1_s(slice.reinterpret([]quant.Block_IQ1_S, raw), deq)
			case "IQ1_M":
				quant.dequantize_row_iq1_m(slice.reinterpret([]quant.Block_IQ1_M, raw), deq)
			}
			for row in 0 ..< n {
				sum: f32
				for col in 0 ..< k {
					sum += deq[row*k+col] * x[col]
				}
				expected[row] = sum
			}
			qwen4_gemv_case(t, &ctx, &pipeline, raw, x, expected, n, k, 256, entry.name)
		}
	}
}

Qwen4_Test_Expert_Entry :: struct {
	gate:      u32,
	up:        u32,
	down:      u32,
	slot:      u32,
	input_row: u32,
}

Qwen4_Test_Down_Params :: struct {
	n:                  u32,
	k:                  u32,
	table_base:         u32,
	act_stride:         u32,
	lanes_per_row_log2: u32,
	out_stride:         u32,
}

@(test)
qwen4_expert_down_q4_k_q5_k_matches_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("Skipping expert down test. Vulkan initialization failed (%s).", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	n :: 7
	k :: 768
	act_stride :: k + 4
	out_stride :: n + 5
	table_base :: 1
	slots :: [?]int{2, 0, 1}
	blocks_per_expert :: n * (k / quant.QK_K)
	slab_offset :: 48
	sentinel :: -12345.0
	params := Qwen4_Test_Down_Params{
		n = n, k = k, table_base = table_base, act_stride = act_stride,
		lanes_per_row_log2 = 3, out_stride = out_stride,
	}
	activations: [len(slots) * act_stride]f32
	qwen4_fill_random(activations[:], 0x4375, 0.5)
	input_buf, input_ok := qwen4_upload_f32(t, &ctx, activations[:])
	if !input_ok {
		return
	}
	defer destroy_buffer(&ctx, &input_buf)

	formats :: [?]string{"q4_k", "q5_k"}
	suffixes :: [?]string{"", "_portable"}
	for format in formats {
		block_bytes := format == "q4_k" ? size_of(quant.Block_Q4_K) : size_of(quant.Block_Q5_K)
		expert_bytes := blocks_per_expert * block_bytes
		slab := make([]u8, slab_offset + len(slots) * expert_bytes)
		defer delete(slab)
		weights := slab[slab_offset:]
		if format == "q4_k" {
			fill_gemv_q4(slice.reinterpret([]quant.Block_Q4_K, weights))
		} else {
			fill_gemv_q5(slice.reinterpret([]quant.Block_Q5_K, weights))
		}
		entries: [table_base + len(slots)]Qwen4_Test_Expert_Entry
		initial: [len(slots) * out_stride]f32
		slice.fill(initial[:], f32(sentinel))
		want := initial
		for slot, expert in slots {
			offset := slab_offset + expert * expert_bytes
			entries[table_base + expert] = {down = u32(offset / 16), slot = u32(slot)}
			raw := slab[offset:offset + expert_bytes]
			input := activations[slot * act_stride:][:k]
			output := want[slot * out_stride:][:n]
			if format == "q4_k" {
				reference_gemv_q4(slice.reinterpret([]quant.Block_Q4_K, raw), input, n, k, output)
			} else {
				reference_gemv_q5(slice.reinterpret([]quant.Block_Q5_K, raw), input, n, k, output)
			}
		}
		weight_buf, weight_ok := qwen4_upload_raw(t, &ctx, slab, GEMV_WEIGHT_TAIL_BYTES)
		if !weight_ok {
			return
		}
		defer destroy_buffer(&ctx, &weight_buf)
		table_buf, table_ok := qwen4_upload_raw(t, &ctx, slice.to_bytes(entries[:]))
		if !table_ok {
			return
		}
		defer destroy_buffer(&ctx, &table_buf)

		for suffix in suffixes {
			name := fmt.tprintf("gemv_expert_%s_down%s.spv", format, suffix)
			pipeline, ok := qwen4_pipeline_create(t, &ctx, name, 4, size_of(params))
			if !ok {
				continue
			}
			defer qwen4_pipeline_destroy(&ctx, &pipeline)
			out_buf, out_ok := qwen4_upload_f32(t, &ctx, initial[:])
			if !out_ok {
				return
			}
			defer destroy_buffer(&ctx, &out_buf)
			buffers := []^Buffer{&weight_buf, &input_buf, &out_buf, &table_buf}
			if !qwen4_dispatch_single(t, &ctx, &pipeline, buffers, &params, size_of(params), 1, len(slots)) {
				continue
			}
			got, downloaded := qwen4_download_f32(t, &ctx, &out_buf, len(want))
			defer delete(got)
			if !downloaded {
				continue
			}
			for expected, index in want {
				tolerance := index % out_stride < n ? 1e-4 * max(1.0, math.abs(expected)) : 0
				testing.expectf(t, math.abs(got[index] - expected) <= tolerance,
					"%s output[%d] got %v, expected %v", name, index, got[index], expected)
			}
		}
	}
}

@(test)
qwen4_moe_batched_iq1_s_matches_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 batched IQ1_S MoE GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	Gate_Up_Params :: struct {
		n:                   u32,
		k:                   u32,
		table_base:          u32,
		out_stride:          u32,
		lanes_per_row_log2:  u32,
		format:              u32,
	}

	align16 :: proc(n: int) -> int {
		return (n + 15) & ~int(15)
	}
	fill_iq1_s_blocks :: proc(dst: []u8, seed: int) {
		block_bytes :: size_of(quant.Block_IQ1_S)
		n_blocks := len(dst) / block_bytes
		for bi in 0 ..< n_blocks {
			base := bi * block_bytes
			d := quant.f32_to_f16(0.015625 + 0.00390625 * f32((bi + seed) % 5))
			dst[base+0] = u8(d & 0xff)
			dst[base+1] = u8(d >> 8)
			for j in 2 ..< block_bytes {
				dst[base+j] = u8(((bi+seed)*41 + j*37 + 19) & 0xff)
			}
		}
	}

	hidden :: 512
	inter :: 256
	experts :: 2
	tokens :: 2

	gate_bytes := inter * (hidden / quant.QK_K) * size_of(quant.Block_IQ1_S)
	down_bytes := hidden * (inter / quant.QK_K) * size_of(quant.Block_IQ1_S)
	gate_stride := align16(gate_bytes)
	down_stride := align16(down_bytes)
	slab_bytes := experts * (2 * gate_stride + down_stride)
	slab := make([]u8, slab_bytes)
	defer delete(slab)

	entries := [experts]Qwen4_Test_Expert_Entry{}
	for e in 0 ..< experts {
		base := e * (2 * gate_stride + down_stride)
		gate_off := base
		up_off := base + gate_stride
		down_off := base + 2 * gate_stride
		fill_iq1_s_blocks(slab[gate_off:gate_off+gate_bytes], e*100+1)
		fill_iq1_s_blocks(slab[up_off:up_off+gate_bytes], e*100+37)
		fill_iq1_s_blocks(slab[down_off:down_off+down_bytes], e*100+73)
		entries[e] = Qwen4_Test_Expert_Entry{
			gate      = u32(gate_off / 16),
			up        = u32(up_off / 16),
			down      = u32(down_off / 16),
			slot      = u32(e),
			input_row = u32(e % tokens),
		}
	}

	x := make([]f32, tokens * hidden)
	defer delete(x)
	qwen4_fill_random(x, 0x7151, 0.5)

	want_mid := make([]f32, experts * inter)
	defer delete(want_mid)
	want_out := make([]f32, experts * hidden)
	defer delete(want_out)

	gate_deq := make([]f32, inter * hidden)
	defer delete(gate_deq)
	up_deq := make([]f32, inter * hidden)
	defer delete(up_deq)
	down_deq := make([]f32, hidden * inter)
	defer delete(down_deq)

	for e in 0 ..< experts {
		gate_off := int(entries[e].gate) * 16
		up_off := int(entries[e].up) * 16
		down_off := int(entries[e].down) * 16
		quant.dequantize_row_iq1_s(slice.reinterpret([]quant.Block_IQ1_S, slab[gate_off:gate_off+gate_bytes]), gate_deq)
		quant.dequantize_row_iq1_s(slice.reinterpret([]quant.Block_IQ1_S, slab[up_off:up_off+gate_bytes]), up_deq)
		quant.dequantize_row_iq1_s(slice.reinterpret([]quant.Block_IQ1_S, slab[down_off:down_off+down_bytes]), down_deq)
		in_row := x[int(entries[e].input_row)*hidden : (int(entries[e].input_row)+1)*hidden]
		for row in 0 ..< inter {
			g_sum, u_sum: f32
			for col in 0 ..< hidden {
				g_sum += gate_deq[row*hidden+col] * in_row[col]
				u_sum += up_deq[row*hidden+col] * in_row[col]
			}
			want_mid[e*inter+row] = (g_sum / (1.0 + math.exp(-g_sum))) * u_sum
		}
		mid_row := want_mid[e*inter : (e+1)*inter]
		for row in 0 ..< hidden {
			sum: f32
			for col in 0 ..< inter {
				sum += down_deq[row*inter+col] * mid_row[col]
			}
			want_out[e*hidden+row] = sum
		}
	}

	gate_up_pipe, gu_ok := qwen4_pipeline_create(t, &ctx, "gemv_expert_iq1_s_gate_up.spv", 4, u32(size_of(Gate_Up_Params)))
	if !gu_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &gate_up_pipe)
	down_pipe, dn_ok := qwen4_pipeline_create(t, &ctx, "gemv_expert_iq1_s_down.spv", 4, u32(size_of(Qwen4_Test_Down_Params)))
	if !dn_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &down_pipe)

	weight_buf, w_ok := qwen4_upload_raw(t, &ctx, slab, GEMV_WEIGHT_TAIL_BYTES)
	x_buf, x_ok := qwen4_upload_f32(t, &ctx, x)
	table_buf, tbl_ok := qwen4_upload_raw(t, &ctx, slice.bytes_from_ptr(&entries[0], size_of(entries)), 0)
	mid_buf, mid_ok := qwen4_buffer_create(t, &ctx, u64(len(want_mid) * size_of(f32)), .Device_Local)
	out_buf, out_ok := qwen4_buffer_create(t, &ctx, u64(len(want_out) * size_of(f32)), .Device_Local)
	defer if w_ok { destroy_buffer(&ctx, &weight_buf) }
	defer if x_ok { destroy_buffer(&ctx, &x_buf) }
	defer if tbl_ok { destroy_buffer(&ctx, &table_buf) }
	defer if mid_ok { destroy_buffer(&ctx, &mid_buf) }
	defer if out_ok { destroy_buffer(&ctx, &out_buf) }
	if !w_ok || !x_ok || !tbl_ok || !mid_ok || !out_ok {
		return
	}

	lanes_log2 := u32(3) // 8 lanes/row -> 32 rows/workgroup
	rows_per_wg := (64 >> lanes_log2) * 4

	command, err := cmd_begin(&ctx)
	if !testing.expect(t, err == .None, "batched IQ1_S cmd_begin failed") {
		return
	}
	cmd_bind_pipeline(&command, &gate_up_pipe.pipeline)
	if !testing.expect(t, cmd_bind_buffers(&command, gate_up_pipe.set, []^Buffer{&weight_buf, &x_buf, &mid_buf, &table_buf}) == .None, "gate_up bind failed") {
		cmd_cancel(&command)
		return
	}
	gu_params := Gate_Up_Params{
		n                  = inter,
		k                  = hidden,
		table_base         = 0,
		out_stride         = inter,
		lanes_per_row_log2 = lanes_log2,
		format             = 0,
	}
	cmd_push_constants(&command, &gate_up_pipe.pipeline, &gu_params, u32(size_of(gu_params)))
	cmd_dispatch(&command, u32((inter + int(rows_per_wg) - 1) / int(rows_per_wg)), experts, 1)
	cmd_barrier_compute(&command)

	cmd_bind_pipeline(&command, &down_pipe.pipeline)
	if !testing.expect(t, cmd_bind_buffers(&command, down_pipe.set, []^Buffer{&weight_buf, &mid_buf, &out_buf, &table_buf}) == .None, "down bind failed") {
		cmd_cancel(&command)
		return
	}
	dn_params := Qwen4_Test_Down_Params{
		n                  = hidden,
		k                  = inter,
		table_base         = 0,
		act_stride         = inter,
		lanes_per_row_log2 = lanes_log2,
		out_stride         = hidden,
	}
	cmd_push_constants(&command, &down_pipe.pipeline, &dn_params, u32(size_of(dn_params)))
	cmd_dispatch(&command, u32((hidden + int(rows_per_wg) - 1) / int(rows_per_wg)), experts, 1)
	if !testing.expect(t, cmd_end_and_submit(&command) == .None, "batched IQ1_S submit failed") {
		return
	}

	got_mid, mid_dl_ok := qwen4_download_f32(t, &ctx, &mid_buf, len(want_mid))
	defer delete(got_mid)
	got_out, out_dl_ok := qwen4_download_f32(t, &ctx, &out_buf, len(want_out))
	defer delete(got_out)
	if !mid_dl_ok || !out_dl_ok {
		return
	}
	for i in 0 ..< len(want_mid) {
		testing.expectf(
			t,
			math.abs(got_mid[i] - want_mid[i]) <= 1e-4 * max(1.0, math.abs(want_mid[i])),
			"batched IQ1_S gate_up[%d]: got %v want %v",
			i, got_mid[i], want_mid[i],
		)
	}
	for i in 0 ..< len(want_out) {
		testing.expectf(
			t,
			math.abs(got_out[i] - want_out[i]) <= 1e-4 * max(1.0, math.abs(want_out[i])),
			"batched IQ1_S down[%d]: got %v want %v",
			i, got_out[i], want_out[i],
		)
	}
}

// ---------------------------------------------------------------------------
// Four-stream Hyper-Connections
// ---------------------------------------------------------------------------

@(test)
qwen4_hc_stages_match_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 HC GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	streams :: 4
	width :: 32
	low_rank :: 256
	flat_width :: streams * width
	eps :: f32(1e-5)
	residual := make([]f32, flat_width)
	defer delete(residual)
	qwen4_fill_random(residual, 0x8101, 0.4)
	norm := make([]f32, flat_width)
	defer delete(norm)
	for &value, i in norm {
		value = 0.9 + f32(i%9)*0.025
	}
	down_values := make([]f32, (low_rank+streams)*flat_width)
	defer delete(down_values)
	qwen4_fill_random(down_values, 0x8102, 0.003)
	up_values := make([]f32, flat_width*low_rank)
	defer delete(up_values)
	qwen4_fill_random(up_values, 0x8103, 0.001)
	weights := cpu.Qwen4_HC_Weights{
		norm        = norm,
		down_inject = cpu.Mat_Weight{data = slice.to_bytes(down_values), dtype = .F32, rows = low_rank+streams, cols = flat_width},
		up          = cpu.Mat_Weight{data = slice.to_bytes(up_values), dtype = .F32, rows = flat_width, cols = low_rank},
		width       = width,
		streams     = streams,
		low_rank    = low_rank,
		eps         = eps,
	}
	normed_expected := make([]f32, flat_width)
	defer delete(normed_expected)
	projection_expected := make([]f32, low_rank+streams)
	defer delete(projection_expected)
	gate_scratch := make([]f32, flat_width)
	defer delete(gate_scratch)
	mixed_expected := make([]f32, width)
	defer delete(mixed_expected)
	inject_expected := make([]f32, streams)
	defer delete(inject_expected)
	mat_scratch: cpu.Scratch
	if err := cpu.scratch_init(&mat_scratch, low_rank); err != nil {
		testing.expectf(t, false, "HC scratch_init: %v", err)
		return
	}
	defer cpu.scratch_destroy(&mat_scratch)
	work := cpu.Qwen4_HC_Scratch{normed = normed_expected, projection = projection_expected, gate = gate_scratch}
	cpu.qwen4_hc_mix(mixed_expected, inject_expected, residual, weights, work, &mat_scratch)
	residual_after_inject := make([]f32, flat_width)
	defer delete(residual_after_inject)
	copy(residual_after_inject, residual)
	cpu.qwen4_hc_inject(residual_after_inject, mixed_expected, inject_expected, streams, width)
	expand_input := make([]f32, width)
	defer delete(expand_input)
	qwen4_fill_random(expand_input, 0x8104, 0.5)
	expanded_expected := make([]f32, flat_width)
	defer delete(expanded_expected)
	for stream in 0..<streams {
		copy(expanded_expected[stream*width:], expand_input)
	}

	pipeline, pipeline_ok := qwen4_pipeline_create(t, &ctx, "hc.spv", 9, u32(size_of(Qwen4_HC_Params)))
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)
	residual_buffer, residual_ok := qwen4_upload_f32(t, &ctx, residual)
	if !residual_ok {
		return
	}
	defer destroy_buffer(&ctx, &residual_buffer)
	norm_buffer, norm_ok := qwen4_upload_f32(t, &ctx, norm)
	if !norm_ok {
		return
	}
	defer destroy_buffer(&ctx, &norm_buffer)
	down_buffer, down_ok := qwen4_upload_f32(t, &ctx, down_values)
	if !down_ok {
		return
	}
	defer destroy_buffer(&ctx, &down_buffer)
	up_buffer, up_ok := qwen4_upload_f32(t, &ctx, up_values)
	if !up_ok {
		return
	}
	defer destroy_buffer(&ctx, &up_buffer)
	zero_flat := make([]f32, flat_width)
	defer delete(zero_flat)
	normed_buffer, normed_ok := qwen4_upload_f32(t, &ctx, zero_flat)
	if !normed_ok {
		return
	}
	defer destroy_buffer(&ctx, &normed_buffer)
	zero_projection := make([]f32, low_rank+streams)
	defer delete(zero_projection)
	projection_buffer, projection_ok := qwen4_upload_f32(t, &ctx, zero_projection)
	if !projection_ok {
		return
	}
	defer destroy_buffer(&ctx, &projection_buffer)
	zero_mixer := make([]f32, width)
	defer delete(zero_mixer)
	mixer_buffer, mixer_ok := qwen4_upload_f32(t, &ctx, zero_mixer)
	if !mixer_ok {
		return
	}
	defer destroy_buffer(&ctx, &mixer_buffer)
	zero_inject := make([]f32, streams)
	defer delete(zero_inject)
	inject_buffer, inject_ok := qwen4_upload_f32(t, &ctx, zero_inject)
	if !inject_ok {
		return
	}
	defer destroy_buffer(&ctx, &inject_buffer)
	expand_buffer, expand_ok := qwen4_upload_f32(t, &ctx, expand_input)
	if !expand_ok {
		return
	}
	defer destroy_buffer(&ctx, &expand_buffer)
	buffers := []^Buffer{
		&residual_buffer,
		&norm_buffer,
		&down_buffer,
		&up_buffer,
		&normed_buffer,
		&projection_buffer,
		&mixer_buffer,
		&inject_buffer,
		&expand_buffer,
	}
	stages := [4]Qwen4_HC_Params{
		{operation = 0, streams = streams, width = width, low_rank = low_rank, eps = eps},
		{operation = 1, streams = streams, width = width, low_rank = low_rank, eps = eps},
		{operation = 2, streams = streams, width = width, low_rank = low_rank, eps = eps},
		{operation = 3, streams = streams, width = width, low_rank = low_rank, eps = eps},
	}
	groups := [4]u32{streams, low_rank+streams, u32((width+63)/64), u32((flat_width+63)/64)}
	command, command_err := cmd_begin(&ctx)
	if command_err != .None {
		testing.expectf(t, false, "HC cmd_begin: %s", vk_error_string(command_err))
		return
	}
	cmd_bind_pipeline(&command, &pipeline.pipeline)
	if bind_err := cmd_bind_buffers(&command, pipeline.set, buffers); bind_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "HC bind: %s", vk_error_string(bind_err))
		return
	}
	for i in 0..<len(stages) {
		cmd_push_constants(&command, &pipeline.pipeline, &stages[i], u32(size_of(stages[i])))
		cmd_dispatch(&command, groups[i])
		if i+1 < len(stages) {
			cmd_barrier_compute(&command)
		}
	}
	if err := cmd_end_and_submit(&command); err != .None {
		testing.expectf(t, false, "HC dispatch: %s", vk_error_string(err))
		return
	}

	normed_got, normed_got_ok := qwen4_download_f32(t, &ctx, &normed_buffer, flat_width)
	if !normed_got_ok {
		return
	}
	defer delete(normed_got)
	qwen4_expect_close(t, normed_got, normed_expected, "HC stream RMSNorm")
	projection_got, projection_got_ok := qwen4_download_f32(t, &ctx, &projection_buffer, low_rank+streams)
	if !projection_got_ok {
		return
	}
	defer delete(projection_got)
	qwen4_expect_close(t, projection_got, projection_expected, "HC down/inject projection")
	inject_got, inject_got_ok := qwen4_download_f32(t, &ctx, &inject_buffer, streams)
	if !inject_got_ok {
		return
	}
	defer delete(inject_got)
	qwen4_expect_close(t, inject_got, inject_expected, "HC injection logits")
	mixer_got, mixer_got_ok := qwen4_download_f32(t, &ctx, &mixer_buffer, width)
	if !mixer_got_ok {
		return
	}
	defer delete(mixer_got)
	qwen4_expect_close(t, mixer_got, mixed_expected, "HC up projection and stream mix")
	residual_got, residual_got_ok := qwen4_download_f32(t, &ctx, &residual_buffer, flat_width)
	if !residual_got_ok {
		return
	}
	defer delete(residual_got)
	qwen4_expect_close(t, residual_got, residual_after_inject, "HC residual injection")

	expand_params := Qwen4_HC_Params{operation = 4, streams = streams, width = width, low_rank = low_rank, eps = eps}
	if !qwen4_dispatch_single(
		t,
		&ctx,
		&pipeline,
		buffers,
		&expand_params,
		u32(size_of(expand_params)),
	u32((flat_width+63)/64),
	) {
		return
	}
	expanded_got, expanded_got_ok := qwen4_download_f32(t, &ctx, &residual_buffer, flat_width)
	if !expanded_got_ok {
		return
	}
	defer delete(expanded_got)
	qwen4_expect_close(t, expanded_got, expanded_expected, "HC expand")

	// Operation 5 is operation 2 over a whole token-major buffer. Its batch
	// set binds the ones row as the one-rank projection, so the gate logit is
	// gate[t, row] * 1.0 and the mix is bit-identical to the per-token
	// operation-2 loop the batched prefill used before.
	tokens :: 4
	normed_batch := make([]f32, tokens*flat_width)
	defer delete(normed_batch)
	qwen4_fill_random(normed_batch, 0x8105, 0.25)
	gate_batch := make([]f32, tokens*flat_width)
	defer delete(gate_batch)
	for &value, i in gate_batch {
		value = 0.5 + f32(i%9)*0.2
	}
	ones_batch := make([]f32, tokens)
	defer delete(ones_batch)
	for &value in ones_batch {
		value = 1.0
	}
	want_batch := make([]f32, tokens*width)
	defer delete(want_batch)
	for token in 0..<tokens {
		for channel in 0..<width {
			sum: f32
			for stream in 0..<streams {
				row := stream*width + channel
				logit := gate_batch[token*flat_width+row]
				sum += normed_batch[token*flat_width+row] * (1.0/(1.0+math.exp(-logit)))
			}
			want_batch[token*width+channel] = sum / f32(streams)
		}
	}
	normed_batch_buffer, normed_batch_ok := qwen4_upload_f32(t, &ctx, normed_batch)
	if !normed_batch_ok {
		return
	}
	defer destroy_buffer(&ctx, &normed_batch_buffer)
	gate_batch_buffer, gate_batch_ok := qwen4_upload_f32(t, &ctx, gate_batch)
	if !gate_batch_ok {
		return
	}
	defer destroy_buffer(&ctx, &gate_batch_buffer)
	projection_batch_buffer, projection_batch_ok := qwen4_upload_f32(t, &ctx, ones_batch)
	if !projection_batch_ok {
		return
	}
	defer destroy_buffer(&ctx, &projection_batch_buffer)
	zero_out := make([]f32, tokens*width)
	defer delete(zero_out)
	mixer_batch_buffer, mixer_batch_ok := qwen4_upload_f32(t, &ctx, zero_out)
	if !mixer_batch_ok {
		return
	}
	defer destroy_buffer(&ctx, &mixer_batch_buffer)
	batch_buffers := []^Buffer{
		&residual_buffer, &norm_buffer, &down_buffer, &gate_batch_buffer,
		&normed_batch_buffer, &projection_batch_buffer, &mixer_batch_buffer,
		&inject_buffer, &expand_buffer,
	}
	command5, command5_err := cmd_begin(&ctx)
	if command5_err != .None {
		testing.expectf(t, false, "HC op5 cmd_begin: %s", vk_error_string(command5_err))
		return
	}
	cmd_bind_pipeline(&command5, &pipeline.pipeline)
	if bind_err := cmd_bind_buffers(&command5, pipeline.set, batch_buffers); bind_err != .None {
		cmd_cancel(&command5)
		testing.expectf(t, false, "HC op5 bind: %s", vk_error_string(bind_err))
		return
	}
	op5_params := Qwen4_HC_Params{operation = 5, streams = streams, width = width, low_rank = 1, eps = eps}
	cmd_push_constants(&command5, &pipeline.pipeline, &op5_params, u32(size_of(op5_params)))
	cmd_dispatch(&command5, u32((width+63)/64), tokens)
	if err := cmd_end_and_submit(&command5); err != .None {
		testing.expectf(t, false, "HC op5 dispatch: %s", vk_error_string(err))
		return
	}
	got_batch, got_batch_ok := qwen4_download_f32(t, &ctx, &mixer_batch_buffer, tokens*width)
	if !got_batch_ok {
		return
	}
	defer delete(got_batch)
	qwen4_expect_close(t, got_batch, want_batch, "HC op5 token mix")
	_ = mem.compare
}

// ---------------------------------------------------------------------------
// Gated DeltaNet recurrent step
// ---------------------------------------------------------------------------

@(test)
qwen4_gdn_convolution_recurrence_and_gate_match_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 GDN GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	n_qk_heads :: 16
	n_v_heads :: 32
	head_dim :: 128
	kernel_size :: 4
	channels := 2*n_qk_heads*head_dim + 2*n_v_heads*head_dim
	eps :: f32(1e-5)
	conv_input := make([]f32, channels)
	defer delete(conv_input)
	qwen4_fill_random(conv_input, 0x8201, 0.15)
	conv_state_initial := make([]f32, (kernel_size-1)*channels)
	defer delete(conv_state_initial)
	qwen4_fill_random(conv_state_initial, 0x8202, 0.05)
	conv_state_expected := make([]f32, len(conv_state_initial))
	defer delete(conv_state_expected)
	copy(conv_state_expected, conv_state_initial)
	conv_weight := make([]f32, channels*kernel_size)
	defer delete(conv_weight)
	qwen4_fill_random(conv_weight, 0x8203, 0.08)
	conv_output := make([]f32, channels)
	defer delete(conv_output)
	cpu.qwen4_gdn_conv_step(conv_output, conv_state_expected, conv_weight, conv_input, channels, kernel_size)

	q := make([]f32, n_qk_heads*head_dim)
	defer delete(q)
	k := make([]f32, n_qk_heads*head_dim)
	defer delete(k)
	v := make([]f32, n_v_heads*head_dim)
	defer delete(v)
	gate := make([]f32, n_v_heads*head_dim)
	defer delete(gate)
	cpu.qwen4_gdn_split_qkv_gate(q, k, v, gate, conv_output, n_qk_heads, n_v_heads, head_dim)
	cpu.qwen4_gdn_l2_norm_heads(q, n_qk_heads, head_dim, eps)
	cpu.qwen4_gdn_l2_norm_heads(k, n_qk_heads, head_dim, eps)
	beta_alpha := make([]f32, 2*n_v_heads)
	defer delete(beta_alpha)
	qwen4_fill_random(beta_alpha, 0x8204, 0.4)
	ssm_a := make([]f32, n_v_heads)
	defer delete(ssm_a)
	dt_bias := make([]f32, n_v_heads)
	defer delete(dt_bias)
	for i in 0..<n_v_heads {
		ssm_a[i] = -0.3 - f32(i%5)*0.05
		dt_bias[i] = f32(i%7-3) * 0.02
	}
	beta := make([]f32, n_v_heads)
	defer delete(beta)
	decay := make([]f32, n_v_heads)
	defer delete(decay)
	cpu.qwen4_gdn_compute_gates(beta, decay, beta_alpha, ssm_a, dt_bias)
	recurrent_state_initial := make([]f32, n_v_heads*head_dim*head_dim)
	defer delete(recurrent_state_initial)
	qwen4_fill_random(recurrent_state_initial, 0x8205, 0.012)
	recurrent_state_expected := make([]f32, len(recurrent_state_initial))
	defer delete(recurrent_state_expected)
	copy(recurrent_state_expected, recurrent_state_initial)
	recurrent_output := make([]f32, n_v_heads*head_dim)
	defer delete(recurrent_output)
	cpu.qwen4_gdn_recurrent_step(
		recurrent_output,
		recurrent_state_expected,
		q,
		k,
		v,
		decay,
		beta,
		n_qk_heads,
		n_v_heads,
		head_dim,
	)
	norm_weight := make([]f32, head_dim)
	defer delete(norm_weight)
	for &value, i in norm_weight {
		value = 0.9 + f32(i%11)*0.02
	}
	expected := make([]f32, n_v_heads*head_dim)
	defer delete(expected)
	cpu.qwen4_gdn_norm_gate(expected, recurrent_output, gate, norm_weight, n_v_heads, head_dim, eps)

	pipeline, pipeline_ok := qwen4_pipeline_create(t, &ctx, "gdn_reference.spv", 10, u32(size_of(Qwen4_GDN_Trunk_Params)))
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)
	conv_input_buffer, input_ok := qwen4_upload_f32(t, &ctx, conv_input)
	if !input_ok {
		return
	}
	defer destroy_buffer(&ctx, &conv_input_buffer)
	conv_state_buffer, conv_state_ok := qwen4_upload_f32(t, &ctx, conv_state_initial)
	if !conv_state_ok {
		return
	}
	defer destroy_buffer(&ctx, &conv_state_buffer)
	conv_weight_buffer, conv_weight_ok := qwen4_upload_f32(t, &ctx, conv_weight)
	if !conv_weight_ok {
		return
	}
	defer destroy_buffer(&ctx, &conv_weight_buffer)
	beta_alpha_buffer, beta_alpha_ok := qwen4_upload_f32(t, &ctx, beta_alpha)
	if !beta_alpha_ok {
		return
	}
	defer destroy_buffer(&ctx, &beta_alpha_buffer)
	ssm_a_buffer, ssm_a_ok := qwen4_upload_f32(t, &ctx, ssm_a)
	if !ssm_a_ok {
		return
	}
	defer destroy_buffer(&ctx, &ssm_a_buffer)
	dt_bias_buffer, dt_bias_ok := qwen4_upload_f32(t, &ctx, dt_bias)
	if !dt_bias_ok {
		return
	}
	defer destroy_buffer(&ctx, &dt_bias_buffer)
	recurrent_state_buffer, recurrent_state_ok := qwen4_upload_f32(t, &ctx, recurrent_state_initial)
	if !recurrent_state_ok {
		return
	}
	defer destroy_buffer(&ctx, &recurrent_state_buffer)
	norm_weight_buffer, norm_weight_ok := qwen4_upload_f32(t, &ctx, norm_weight)
	if !norm_weight_ok {
		return
	}
	defer destroy_buffer(&ctx, &norm_weight_buffer)
	zeros := make([]f32, n_v_heads*head_dim)
	defer delete(zeros)
	output_buffer, output_ok := qwen4_upload_f32(t, &ctx, zeros)
	if !output_ok {
		return
	}
	defer destroy_buffer(&ctx, &output_buffer)
	buffers := []^Buffer{
		&conv_input_buffer,
		&conv_state_buffer,
		&conv_weight_buffer,
		&beta_alpha_buffer,
		&ssm_a_buffer,
		&dt_bias_buffer,
		&recurrent_state_buffer,
		&norm_weight_buffer,
		&output_buffer,
		&output_buffer,
	}
	params := Qwen4_GDN_Trunk_Params{
		n_qk_heads = n_qk_heads,
		n_v_heads = n_v_heads,
		head_dim = head_dim,
		kernel_size = kernel_size,
		n_tokens = 1,
		eps = eps,
	}
	if !qwen4_dispatch_single(t, &ctx, &pipeline, buffers, &params, u32(size_of(params)), n_qk_heads) {
		return
	}
	got, got_ok := qwen4_download_f32(t, &ctx, &output_buffer, len(expected))
	if !got_ok {
		return
	}
	defer delete(got)
	qwen4_expect_close(t, got, expected, "GDN recurrent output, norm and Z gate")
	conv_state_got, conv_state_got_ok := qwen4_download_f32(t, &ctx, &conv_state_buffer, len(conv_state_expected))
	if !conv_state_got_ok {
		return
	}
	defer delete(conv_state_got)
	qwen4_expect_close(t, conv_state_got, conv_state_expected, "GDN convolution history shift")
	recurrent_state_got, recurrent_state_got_ok := qwen4_download_f32(
		t,
		&ctx,
		&recurrent_state_buffer,
		len(recurrent_state_expected),
	)
	if !recurrent_state_got_ok {
		return
	}
	defer delete(recurrent_state_got)
	qwen4_expect_close(t, recurrent_state_got, recurrent_state_expected, "GDN recurrent state update")
}

// ---------------------------------------------------------------------------
// PLE signed-sqrt gating and dilated convolution
// ---------------------------------------------------------------------------

@(test)
qwen4_ple_gate_and_conv_match_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 PLE GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	streams :: 4
	width :: 128
	flat_width := streams * width
	kernel_size :: 4
	dilation :: 3
	eps :: f32(1e-5)
	hidden := make([]f32, flat_width)
	defer delete(hidden)
	query := make([]f32, flat_width)
	defer delete(query)
	value := make([]f32, width)
	defer delete(value)
	qwen4_fill_random(hidden, 0x8301, 0.25)
	qwen4_fill_random(query, 0x8302, 0.25)
	qwen4_fill_random(value, 0x8303, 0.2)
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
	qwen4_fill_random(conv_weight, 0x8304, 0.05)
	conv_state_initial := make([]f32, (kernel_size-1)*dilation*flat_width)
	defer delete(conv_state_initial)
	qwen4_fill_random(conv_state_initial, 0x8305, 0.08)
	key_scratch := make([]f32, flat_width)
	defer delete(key_scratch)
	query_scratch := make([]f32, flat_width)
	defer delete(query_scratch)
	gated_expected := make([]f32, flat_width)
	defer delete(gated_expected)
	gates_expected := make([]f32, streams)
	defer delete(gates_expected)
	cpu.qwen4_ple_gate_values(
		gated_expected,
		gates_expected,
		hidden,
		query,
		value,
		key_norm_weight,
		query_norm_weight,
		key_scratch,
		query_scratch,
		streams,
		width,
		eps,
	)
	conv_state_expected := make([]f32, len(conv_state_initial))
	defer delete(conv_state_expected)
	copy(conv_state_expected, conv_state_initial)
	finish_norm_scratch := make([]f32, flat_width)
	defer delete(finish_norm_scratch)
	conv_scratch := make([]f32, flat_width)
	defer delete(conv_scratch)
	expected := make([]f32, flat_width)
	defer delete(expected)
	cpu.qwen4_ple_finish(
		expected,
		hidden,
		gated_expected,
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

	pipeline, pipeline_ok := qwen4_pipeline_create(t, &ctx, "ple.spv", 13, u32(size_of(Qwen4_PLE_Batch_Params)))
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)
	hidden_buffer, hidden_ok := qwen4_upload_f32(t, &ctx, hidden)
	if !hidden_ok {
		return
	}
	defer destroy_buffer(&ctx, &hidden_buffer)
	query_buffer, query_ok := qwen4_upload_f32(t, &ctx, query)
	if !query_ok {
		return
	}
	defer destroy_buffer(&ctx, &query_buffer)
	value_buffer, value_ok := qwen4_upload_f32(t, &ctx, value)
	if !value_ok {
		return
	}
	defer destroy_buffer(&ctx, &value_buffer)
	key_norm_buffer, key_norm_ok := qwen4_upload_f32(t, &ctx, key_norm_weight)
	if !key_norm_ok {
		return
	}
	defer destroy_buffer(&ctx, &key_norm_buffer)
	query_norm_buffer, query_norm_ok := qwen4_upload_f32(t, &ctx, query_norm_weight)
	if !query_norm_ok {
		return
	}
	defer destroy_buffer(&ctx, &query_norm_buffer)
	zero_gated := make([]f32, flat_width)
	defer delete(zero_gated)
	gated_buffer, gated_ok := qwen4_upload_f32(t, &ctx, zero_gated)
	if !gated_ok {
		return
	}
	defer destroy_buffer(&ctx, &gated_buffer)
	zero_gates := make([]f32, streams)
	defer delete(zero_gates)
	gates_buffer, gates_ok := qwen4_upload_f32(t, &ctx, zero_gates)
	if !gates_ok {
		return
	}
	defer destroy_buffer(&ctx, &gates_buffer)
	ple_norm_buffer, ple_norm_ok := qwen4_upload_f32(t, &ctx, ple_norm_weight)
	if !ple_norm_ok {
		return
	}
	defer destroy_buffer(&ctx, &ple_norm_buffer)
	conv_weight_buffer, conv_weight_ok := qwen4_upload_f32(t, &ctx, conv_weight)
	if !conv_weight_ok {
		return
	}
	defer destroy_buffer(&ctx, &conv_weight_buffer)
	conv_state_buffer, conv_state_ok := qwen4_upload_f32(t, &ctx, conv_state_initial)
	if !conv_state_ok {
		return
	}
	defer destroy_buffer(&ctx, &conv_state_buffer)
	zero_output := make([]f32, flat_width)
	defer delete(zero_output)
	output_buffer, output_ok := qwen4_upload_f32(t, &ctx, zero_output)
	if !output_ok {
		return
	}
	defer destroy_buffer(&ctx, &output_buffer)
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
		&output_buffer,
		&output_buffer,
	}
	params := Qwen4_PLE_Batch_Params{
		operation = 4, streams = streams, width = width, kernel_size = kernel_size, dilation = dilation,
		tokens = 1, eps = eps,
	}
	if !qwen4_dispatch_single(t, &ctx, &pipeline, buffers, &params, u32(size_of(params)), streams) {
		return
	}
	gated_got, gated_got_ok := qwen4_download_f32(t, &ctx, &gated_buffer, flat_width)
	if !gated_got_ok {
		return
	}
	defer delete(gated_got)
	qwen4_expect_close(t, gated_got, gated_expected, "PLE signed-sqrt sigmoid gate")
	gates_got, gates_got_ok := qwen4_download_f32(t, &ctx, &gates_buffer, streams)
	if !gates_got_ok {
		return
	}
	defer delete(gates_got)
	qwen4_expect_close(t, gates_got, gates_expected, "PLE stream gates")
	got, got_ok := qwen4_download_f32(t, &ctx, &output_buffer, flat_width)
	if !got_ok {
		return
	}
	defer delete(got)
	qwen4_expect_close(t, got, expected, "PLE norm, dilated convolution and triple residual")
	conv_state_got, conv_state_got_ok := qwen4_download_f32(t, &ctx, &conv_state_buffer, len(conv_state_expected))
	if !conv_state_got_ok {
		return
	}
	defer delete(conv_state_got)
	qwen4_expect_close(t, conv_state_got, conv_state_expected, "PLE nine-column history shift")
}

// ---------------------------------------------------------------------------
// Full-softmax top-8 MoE routing
// ---------------------------------------------------------------------------

@(test)
qwen4_moe_route_matches_cpu_exact_ids_and_weights :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 MoE GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	experts :: 256
	top_k :: 8
	logits := make([]f32, experts)
	defer delete(logits)
	for &value, i in logits {
		value = f32(i) * 0.01
	}
	tied_experts := [?]int{1, 63, 64, 255}
	for expert in tied_experts {
		logits[expert] = 3
	}
	selected_expected := make([]int, top_k)
	defer delete(selected_expected)
	weights_expected := make([]f32, top_k)
	defer delete(weights_expected)
	probabilities := make([]f32, experts)
	defer delete(probabilities)
	cpu.qwen4_moe_route(selected_expected, weights_expected, logits, probabilities)

	pipeline, pipeline_ok := qwen4_pipeline_create(t, &ctx, "moe_route_single.spv", 3, u32(size_of(Qwen4_MoE_Params)))
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)
	logits_buffer, logits_ok := qwen4_upload_f32(t, &ctx, logits)
	if !logits_ok {
		return
	}
	defer destroy_buffer(&ctx, &logits_buffer)
	zero_ids := make([]u32, top_k)
	defer delete(zero_ids)
	ids_buffer, ids_ok := qwen4_upload_raw(t, &ctx, slice.to_bytes(zero_ids))
	if !ids_ok {
		return
	}
	defer destroy_buffer(&ctx, &ids_buffer)
	zero_weights := make([]f32, top_k)
	defer delete(zero_weights)
	weights_buffer, weights_ok := qwen4_upload_f32(t, &ctx, zero_weights)
	if !weights_ok {
		return
	}
	defer destroy_buffer(&ctx, &weights_buffer)
	buffers := []^Buffer{&logits_buffer, &ids_buffer, &weights_buffer}
	params := Qwen4_MoE_Params{
		experts = experts,
		top_k = top_k,
		renorm_floor = cpu.QWEN4_MOE_RENORM_FLOOR,
	}
	if !qwen4_dispatch_single(t, &ctx, &pipeline, buffers, &params, u32(size_of(params)), 1) {
		return
	}
	ids_got_bytes := make([]u8, top_k*size_of(u32))
	defer delete(ids_got_bytes)
	if err := download_bytes(&ctx, &ids_buffer, ids_got_bytes); err != .None {
		testing.expectf(t, false, "MoE ID download: %s", vk_error_string(err))
		return
	}
	ids_got := slice.reinterpret([]u32, ids_got_bytes)
	for i in 0..<top_k {
		testing.expectf(t, int(ids_got[i]) == selected_expected[i], "MoE ID[%d]=%d, want %d", i, ids_got[i], selected_expected[i])
	}
	weights_got, weights_got_ok := qwen4_download_f32(t, &ctx, &weights_buffer, top_k)
	if !weights_got_ok {
		return
	}
	defer delete(weights_got)
	qwen4_expect_close(t, weights_got, weights_expected, "MoE selected softmax weights")
}

@(test)
qwen4_moe_route_rejects_nonfinite_rows :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 MoE GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	params := Qwen4_MoE_Params{experts = 2, top_k = 2, renorm_floor = cpu.QWEN4_MOE_RENORM_FLOOR}
	pipeline, ok := qwen4_pipeline_create(t, &ctx, "moe_route_batch.spv", 3, size_of(params))
	if !ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)
	logits := [?]f32{0, 0, 1, math.INF_F32, -math.INF_F32, 1, 1, transmute(f32)u32(0x7fc00000)}
	ids: [len(logits)]u32
	weights: [len(logits)]f32
	data := [?][]u8{slice.to_bytes(logits[:]), slice.to_bytes(ids[:]), slice.to_bytes(weights[:])}
	buffers: [len(data)]Buffer
	binds: [len(data)]^Buffer
	uploaded_count := 0
	defer for &buffer in buffers[:uploaded_count] {
		destroy_buffer(&ctx, &buffer)
	}
	for bytes, index in data {
		buffer, uploaded := qwen4_upload_raw(t, &ctx, bytes)
		if !uploaded {
			return
		}
		buffers[index] = buffer
		binds[index] = &buffers[index]
		uploaded_count += 1
	}
	if !qwen4_dispatch_single(t, &ctx, &pipeline, binds[:], &params, size_of(params), len(logits)/2) {
		return
	}
	for index in 1 ..< len(data) {
		testing.expect_value(t, download_bytes(&ctx, binds[index], data[index]), Vk_Error.None)
	}
	for id, index in ids {
		testing.expect_value(t, id, u32(index) if index < 2 else max(u32))
		testing.expect_value(t, weights[index], f32(0.5) if index < 2 else f32(0))
	}
}

@(test)
moe_resident_route_keeps_rank_and_heat_independent :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping resident route GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	params := [6]u32{67, 2, 7, 3, 2, 3}
	pipeline, pipeline_ok := qwen4_pipeline_create(t, &ctx, "moe_route_resident.spv", 6, size_of(params))
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)
	logits: [68]f32
	resident: [67]u32
	for &slot in resident {
		slot = max(u32)
	}
	logits[67] = -0.5
	resident[1], resident[64], resident[66] = 4, 2, 3
	entries: [6][5]u32
	weights: [2]f32
	gate: [1]f32
	heat: [68]u32
	heat[67] = max(u32)
	heat[64] = 8
	data := [?][]u8{
		slice.to_bytes(logits[:]), slice.to_bytes(resident[:]), slice.to_bytes(entries[:]),
		slice.to_bytes(weights[:]), slice.to_bytes(gate[:]), slice.to_bytes(heat[:]),
	}
	buffers: [len(data)]Buffer
	binds: [len(data)]^Buffer
	uploaded := 0
	defer for &buffer in buffers[:uploaded] {
		destroy_buffer(&ctx, &buffer)
	}
	for values, index in data {
		buffer, ok := qwen4_upload_raw(t, &ctx, values)
		if !ok {
			return
		}
		buffers[index] = buffer
		binds[index] = &buffers[index]
		uploaded += 1
	}
	if !qwen4_dispatch_single(t, &ctx, &pipeline, binds[:], &params, size_of(params), 1) {
		return
	}
	for output in 2 ..< len(data) {
		if !testing.expect_value(t, download_bytes(&ctx, binds[output], data[output]), Vk_Error.None) {
			return
		}
	}
	testing.expect_value(t, entries, [6][5]u32{
		{0, 0, 48, 0, 0}, {0, 0, 24, 1, 0},
		{0, 0, 55, 0, 0}, {0, 0, 31, 1, 0},
		{0, 0, 58, 0, 0}, {0, 0, 34, 1, 0},
	})
	testing.expect_value(t, weights, [2]f32{0.5, 0.5})
	testing.expect_value(t, gate[0], f32(-0.5))
	for count, expert in heat {
		expected: u32
		switch expert {
		case 0, 1, 2:
			expected = 1
		case 64:
			expected = 8
		}
		testing.expect_value(t, count, expected)
	}
	previous := heat
	previous[67] = max(u32)
	invalid := [3]f32{math.QNAN_F32, -math.INF_F32, math.INF_F32}
	for expert, index in ([3]int{64, 65, 67}) {
		logits[expert] = invalid[index]
		if !testing.expect_value(t, upload_bytes(&ctx, binds[0], data[0]), Vk_Error.None) ||
		   !qwen4_dispatch_single(t, &ctx, &pipeline, binds[:], &params, size_of(params), 1) {
			return
		}
		for output in 2 ..< len(data) {
			if !testing.expect_value(t, download_bytes(&ctx, binds[output], data[output]), Vk_Error.None) {
				return
			}
		}
		testing.expect_value(t, heat, previous)
		testing.expect_value(t, weights, [2]f32{})
		testing.expect_value(t, gate[0], f32(0))
		testing.expect_value(t, entries, [6][5]u32{
			{0, 0, 0, 0, 0}, {0, 0, 0, 1, 0},
			{0, 0, 7, 0, 0}, {0, 0, 7, 1, 0},
			{0, 0, 10, 0, 0}, {0, 0, 10, 1, 0},
		})
		logits[expert] = 0
	}
}

@(test)
moe_batch_plan_preserves_order_across_tiles :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping MoE plan GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	top_k :: 7
	tokens :: 10
	routes :: top_k * tokens
	chunks :: 2
	entries_width :: 5
	readback_stride :: 2 + 4*routes
	reciprocal_3 :: (1 << 32)/3
	reciprocal_k :: (1 << 32)/top_k
	params := [14]u32{1, 5, top_k, chunks, 3, 64, 4, 8, 9, 11, reciprocal_3, tokens, readback_stride, reciprocal_k}
	pipeline, pipeline_ok := qwen4_pipeline_create(t, &ctx, "moe_plan_batch.spv", 7, size_of(params))
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)

	ids: [routes]u32
	weights: [routes]u32
	for &expert, index in ids {
		expert = u32(index % 5)
		weights[index] = transmute(u32)(f32(index) / routes)
	}
	ids[routes-1] = 5
	residency := [10]i32{-1, -1, -1, -1, -1, 4, -1, 0, 3, 2}
	entries: [chunks][routes][entries_width]u32
	dispatches: [chunks][6]u32
	combine: [routes][2]u32
	readback: [2][readback_stride]u32
	data := [?][]u8{
		slice.to_bytes(ids[:]), slice.to_bytes(weights[:]), slice.to_bytes(residency[:]),
		slice.to_bytes(entries[:]), slice.to_bytes(dispatches[:]), slice.to_bytes(combine[:]), slice.to_bytes(readback[:]),
	}
	buffers: [len(data)]Buffer
	binds: [len(data)]^Buffer
	uploaded := 0
	defer for &buffer in buffers[:uploaded] {
		destroy_buffer(&ctx, &buffer)
	}
	for values, index in data {
		buffer, ok := qwen4_upload_raw(t, &ctx, values)
		if !ok {
			return
		}
		buffers[index] = buffer
		binds[index] = &buffers[index]
		uploaded += 1
	}
	if !qwen4_dispatch_single(t, &ctx, &pipeline, binds[:], &params, size_of(params), 1) {
		return
	}
	for output in 3 ..< len(data) {
		if !testing.expect_value(t, download_bytes(&ctx, binds[output], data[output]), Vk_Error.None) {
			return
		}
	}
	gpu_count, cpu_count: u32
	entries_per_chunk: [chunks]u32
	for expert, index in ids {
		testing.expect_value(t, readback[1][2+3*routes+index], expert)
		if expert >= 5 {
			testing.expect_value(t, combine[index], [2]u32{weights[index], max(u32)})
			continue
		}
		slab := residency[5+expert]
		if slab < 0 {
			base := 2 + 3*cpu_count
			testing.expect_value(t, combine[index], [2]u32{weights[index], max(u32)})
			testing.expect_value(t, readback[1][base], u32(index))
			testing.expect_value(t, readback[1][base+1], expert)
			testing.expect_value(t, readback[1][base+2], weights[index])
			cpu_count += 1
			continue
		}
		chunk := int(slab / 3)
		offset := u32(slab % 3) * 64
		entry := entries_per_chunk[chunk]
		testing.expect_value(t, entries[chunk][entry], [entries_width]u32{offset, offset+4, offset+8, gpu_count, u32(index/top_k)})
		testing.expect_value(t, combine[index], [2]u32{weights[index], gpu_count})
		entries_per_chunk[chunk] += 1
		gpu_count += 1
	}
	for count, chunk in entries_per_chunk {
		testing.expect_value(t, dispatches[chunk], [6]u32{9, count, 1, 11, count, 1})
	}
	testing.expect_value(t, readback[1][0], cpu_count)
	testing.expect_value(t, readback[1][1], u32(0))
	testing.expect_value(t, readback[0], [readback_stride]u32{})
}
