package vk

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import "../quant"
import "vendor:vulkan"

// Output slots one Wave64 workgroup computes. Must match ROWS_PER_LANE in
// shaders/qwen4_lmhead_shortlist_q6_k.comp.
SHORTLIST_SLOTS_PER_WAVE :: 4
SHORTLIST_Q6_SHADER :: "gemv_indexed_q6_k.spv"
SHORTLIST_COLS :: 2048
SHORTLIST_PARITY_ROWS :: 65536
// Qwen4-35B-A3B output.weight rows (248,320 x 2048 Q6_K, about 417 MiB).
SHORTLIST_QWEN4_ROWS :: 248320
SHORTLIST_BYTES_PER_ROW :: (SHORTLIST_COLS / quant.QK_K) * size_of(quant.Block_Q6_K)
SHORTLIST_GUARD_SLOTS :: 8
SHORTLIST_GUARD_VALUE :: f32(-12345.5)

Shortlist_Params :: struct {
	shortlist_len: u32,
	cols:          u32,
	reserved:      [4]u32,
}

create_shortlist_pipeline :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
) -> (pipeline: Compute_Pipeline, descriptor_set: vulkan.DescriptorSet) {
	shader, shader_err := load_shader(SHORTLIST_Q6_SHADER, ctx = ctx)
	testing.expectf(t, shader_err == .None, "%s: %s", SHORTLIST_Q6_SHADER, vk_error_string(shader_err))
	if shader_err != .None {
		return {}, {}
	}
	defer destroy_shader(&shader)

	created_pipeline, pipeline_err := create_compute_pipeline(ctx, shader, 4, size_of(Shortlist_Params))
	testing.expectf(t, pipeline_err == .None, "%s pipeline: %s", SHORTLIST_Q6_SHADER, vk_error_string(pipeline_err))
	if pipeline_err != .None {
		return {}, {}
	}

	set, set_err := allocate_descriptor_set(ctx, &created_pipeline)
	testing.expectf(t, set_err == .None, "%s descriptor set: %s", SHORTLIST_Q6_SHADER, vk_error_string(set_err))
	if set_err != .None {
		destroy_compute_pipeline(ctx, &created_pipeline)
		return {}, {}
	}
	return created_pipeline, set
}

// Fills `ids` with a deterministic shuffle of the first len(ids) vocabulary
// rows. The multiplier is odd, so over a power-of-two row count the map is a
// bijection and the ids are distinct.
shortlist_fill_ids :: proc(ids: []u32, rows: int) {
	for &id, i in ids {
		id = u32((u64(i) * 2654435761 + 40503) % u64(rows))
	}
}

// CPU reference for only the selected rows, so the parity test does not
// dequantize the whole table. Accumulates in f64: a sequential f32 sum over
// 2048 terms is itself off by about 2e-5 relative, which would hide the kernel's
// error.
shortlist_reference_q6 :: proc(weights: []quant.Block_Q6_K, x: []f32, ids: []u32, expected: []f32) {
	blocks_per_row := SHORTLIST_COLS / quant.QK_K
	for id, slot in ids {
		sum: f64
		for block_index in 0 ..< blocks_per_row {
			values := quant.dequantize_q6_k(weights[int(id) * blocks_per_row + block_index])
			for i in 0 ..< quant.QK_K {
				sum += f64(values[i]) * f64(x[block_index * quant.QK_K + i])
			}
		}
		expected[slot] = f32(sum)
	}
}

shortlist_groups :: proc(shortlist_len: u32) -> u32 {
	return (shortlist_len + SHORTLIST_SLOTS_PER_WAVE - 1) / SHORTLIST_SLOTS_PER_WAVE
}

// Records one shortlist dispatch into `command`. Buffers are bound in the order
// weights, activations, ids, output.
shortlist_record :: proc(
	command: ^Command,
	ctx: ^Compute_Context,
	pipeline: ^Compute_Pipeline,
	descriptor_set: vulkan.DescriptorSet,
	weights, x, ids, output: ^Buffer,
	shortlist_len: u32,
) -> Vk_Error {
	cmd_bind_pipeline(command, pipeline)
	buffers := [4]^Buffer{weights, x, output, ids}
	if bind_err := cmd_bind_buffers(command, descriptor_set, buffers[:]); bind_err != .None {
		return bind_err
	}
	params := Shortlist_Params {
		shortlist_len = shortlist_len,
		cols          = SHORTLIST_COLS,
	}
	cmd_push_constants(command, pipeline, &params, size_of(params))
	cmd_dispatch(command, shortlist_groups(shortlist_len))
	return .None
}

shortlist_max_relative_error :: proc(actual, expected: []f32) -> f32 {
	max_relative_error: f32
	for value, index in actual {
		abs_error := math.abs(value - expected[index])
		relative_error := abs_error / math.max(math.abs(expected[index]), 1.0)
		max_relative_error = math.max(max_relative_error, relative_error)
	}
	return max_relative_error
}

// Checks that the shortlist output matches the full gemv_q6_k rows named by the
// ids and the CPU reference, and that the guard slots past shortlist_len were
// never written.
shortlist_check_case :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	shortlist_len: int,
	full_y: []f32,
	weights: []quant.Block_Q6_K,
	x: []f32,
	shortlist_ids: []u32,
	shortlist_out: ^Buffer,
) {
	label := fmt.tprintf("shortlist %d", shortlist_len)
	actual_all := make([]f32, shortlist_len + SHORTLIST_GUARD_SLOTS)
	defer delete(actual_all)
	if err := download_bytes(ctx, shortlist_out, slice.to_bytes(actual_all)); err != .None {
		testing.expectf(t, false, "%s result download: %s", label, vk_error_string(err))
		return
	}
	actual := actual_all[:shortlist_len]
	for guard in actual_all[shortlist_len:] {
		testing.expectf(t, guard == SHORTLIST_GUARD_VALUE, "%s wrote past shortlist_len: %v", label, guard)
	}

	gpu_expected := make([]f32, shortlist_len)
	defer delete(gpu_expected)
	for id, slot in shortlist_ids[:shortlist_len] {
		gpu_expected[slot] = full_y[id]
	}
	gpu_error := shortlist_max_relative_error(actual, gpu_expected)

	cpu_expected := make([]f32, shortlist_len)
	defer delete(cpu_expected)
	shortlist_reference_q6(weights, x, shortlist_ids[:shortlist_len], cpu_expected)
	cpu_error := shortlist_max_relative_error(actual, cpu_expected)

	fmt.printfln("%s: max rel err vs gemv_q6_k %v, vs CPU reference %v", label, gpu_error, cpu_error)
	testing.expectf(t, gpu_error <= 1e-5, "%s max relative error vs gemv_q6_k %v", label, gpu_error)
	testing.expectf(t, cpu_error <= 1e-5, "%s max relative error vs CPU reference %v", label, cpu_error)
}

@(test)
qwen4_lmhead_shortlist_q6_k_matches_full_gemv :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping shortlist LM head parity test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	fmt.printfln("shortlist LM head device: %s, subgroup size %d", device_name(&ctx), ctx.caps.subgroup_size)

	full_pipeline, full_set := create_gemv_pipeline(t, &ctx, "gemv_q6_k.spv")
	if full_pipeline.pipeline == 0 {
		return
	}
	defer destroy_compute_pipeline(&ctx, &full_pipeline)
	shortlist_pipeline, shortlist_set := create_shortlist_pipeline(t, &ctx)
	if shortlist_pipeline.pipeline == 0 {
		return
	}
	defer destroy_compute_pipeline(&ctx, &shortlist_pipeline)

	weights := make([]quant.Block_Q6_K, SHORTLIST_PARITY_ROWS * SHORTLIST_COLS / quant.QK_K)
	defer delete(weights)
	fill_gemv_q6(weights)
	x := make_gemv_activations(SHORTLIST_COLS, 11)
	defer delete(x)

	weight_buffer, weight_err := create_buffer(&ctx, u64(len(weights) * size_of(quant.Block_Q6_K) + GEMV_WEIGHT_TAIL_BYTES), .Device_Local)
	testing.expectf(t, weight_err == .None, "parity weight buffer: %s", vk_error_string(weight_err))
	if weight_err != .None {
		return
	}
	defer destroy_buffer(&ctx, &weight_buffer)
	if err := upload_bytes(&ctx, &weight_buffer, slice.to_bytes(weights)); err != .None {
		testing.expectf(t, false, "parity weight upload: %s", vk_error_string(err))
		return
	}

	x_buffer, x_err := create_buffer(&ctx, u64(len(x) * size_of(f32)), .Host_Visible)
	testing.expectf(t, x_err == .None, "parity activation buffer: %s", vk_error_string(x_err))
	if x_err != .None {
		return
	}
	defer destroy_buffer(&ctx, &x_buffer)
	if err := upload_bytes(&ctx, &x_buffer, slice.to_bytes(x)); err != .None {
		testing.expectf(t, false, "parity activation upload: %s", vk_error_string(err))
		return
	}

	// Full gemv_q6_k over every row, the reference the shortlist must match.
	full_y := make([]f32, SHORTLIST_PARITY_ROWS)
	defer delete(full_y)
	full_y_buffer, full_y_err := create_buffer(&ctx, u64(len(full_y) * size_of(f32)), .Device_Local)
	testing.expectf(t, full_y_err == .None, "parity full output buffer: %s", vk_error_string(full_y_err))
	if full_y_err != .None {
		return
	}
	defer destroy_buffer(&ctx, &full_y_buffer)
	{
		command, command_err := cmd_begin(&ctx)
		testing.expectf(t, command_err == .None, "parity full command buffer: %s", vk_error_string(command_err))
		if command_err != .None {
			return
		}
		cmd_bind_pipeline(&command, &full_pipeline)
		buffers := [3]^Buffer{&weight_buffer, &x_buffer, &full_y_buffer}
		if bind_err := cmd_bind_buffers(&command, full_set, buffers[:]); bind_err != .None {
			cmd_cancel(&command)
			testing.expectf(t, false, "parity full descriptor bind: %s", vk_error_string(bind_err))
			return
		}
		gemv_dispatch(&command, &ctx, &full_pipeline, SHORTLIST_PARITY_ROWS, SHORTLIST_COLS, GEMV_UNIT_Q6_K, GEMV_ROWS_PER_LANE, 0)
		if submit_err := cmd_end_and_submit(&command); submit_err != .None {
			testing.expectf(t, false, "parity full submit: %s", vk_error_string(submit_err))
			return
		}
	}
	if err := download_bytes(&ctx, &full_y_buffer, slice.to_bytes(full_y)); err != .None {
		testing.expectf(t, false, "parity full result download: %s", vk_error_string(err))
		return
	}

	for shortlist_len in ([3]int{17, 1024, 32768}) {
		ids := make([]u32, shortlist_len)
		defer delete(ids)
		shortlist_fill_ids(ids, SHORTLIST_PARITY_ROWS)

		ids_buffer, ids_err := create_buffer(&ctx, u64(len(ids) * size_of(u32)), .Host_Visible)
		testing.expectf(t, ids_err == .None, "shortlist ids buffer: %s", vk_error_string(ids_err))
		if ids_err != .None {
			return
		}
		defer destroy_buffer(&ctx, &ids_buffer)
		if err := upload_bytes(&ctx, &ids_buffer, slice.to_bytes(ids)); err != .None {
			testing.expectf(t, false, "shortlist ids upload: %s", vk_error_string(err))
			return
		}

		guard := make([]f32, shortlist_len + SHORTLIST_GUARD_SLOTS)
		defer delete(guard)
		for &value in guard {
			value = SHORTLIST_GUARD_VALUE
		}
		out_buffer, out_err := create_buffer(&ctx, u64(len(guard) * size_of(f32)), .Host_Visible)
		testing.expectf(t, out_err == .None, "shortlist output buffer: %s", vk_error_string(out_err))
		if out_err != .None {
			return
		}
		defer destroy_buffer(&ctx, &out_buffer)
		if err := upload_bytes(&ctx, &out_buffer, slice.to_bytes(guard)); err != .None {
			testing.expectf(t, false, "shortlist output init: %s", vk_error_string(err))
			return
		}

		command, command_err := cmd_begin(&ctx)
		testing.expectf(t, command_err == .None, "shortlist command buffer: %s", vk_error_string(command_err))
		if command_err != .None {
			return
		}
		if record_err := shortlist_record(&command, &ctx, &shortlist_pipeline, shortlist_set, &weight_buffer, &x_buffer, &ids_buffer, &out_buffer, u32(shortlist_len)); record_err != .None {
			cmd_cancel(&command)
			testing.expectf(t, false, "shortlist descriptor bind: %s", vk_error_string(record_err))
			return
		}
		if submit_err := cmd_end_and_submit(&command); submit_err != .None {
			testing.expectf(t, false, "shortlist submit: %s", vk_error_string(submit_err))
			return
		}

		shortlist_check_case(t, &ctx, shortlist_len, full_y, weights, x, ids, &out_buffer)
	}
}

// SHORTLIST_WARMUP_BYTES and SHORTLIST_PASS_BYTES bound the weight traffic of
// the single timed submission. The full 248,320-row head reads ~0.42 GB per
// dispatch, so the generic 400 + 3×50 dispatch schedule ran for over a second
// in one submission and tripped the 1 s GPU watchdog. These budgets keep the
// whole submission near 50 ms at Polaris bandwidth (estimate) while still
// lifting the memory clock out of its idle state before the timed passes.
SHORTLIST_WARMUP_BYTES :: u64(4) << 30
SHORTLIST_PASS_BYTES :: u64(2) << 30

// shortlist_dispatch_count returns how many dispatches of `weight_bytes`
// fit in `budget`, between 4 and `cap`.
shortlist_dispatch_count :: proc(weight_bytes, budget: u64, cap: int) -> int {
	count := int(budget / max(weight_bytes, 1))
	return clamp(count, 4, cap)
}

// Times `groups` workgroups of `pipeline` with the same warm-up and pass
// structure as benchmark_gemv, reporting the fastest pass. Dispatch counts
// are sized from `weight_bytes` so the submission stays short. Every dispatch
// writes the same output buffer, which is benign here: all writes carry the
// same values, and only the timing matters.
shortlist_time_dispatches :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline: ^Compute_Pipeline,
	descriptor_set: vulkan.DescriptorSet,
	buffers: []^Buffer,
	params: rawptr,
	params_size: u32,
	groups: u32,
	weight_bytes: u64,
	label: string,
) {
	queries, query_err := create_timestamp_queries(ctx, 2 * GEMV_BENCH_PASSES)
	testing.expectf(t, query_err == .None, "%s timestamp pool: %s", label, vk_error_string(query_err))
	if query_err != .None {
		return
	}
	defer destroy_timestamp_queries(ctx, &queries)

	command, command_err := cmd_begin(ctx)
	testing.expectf(t, command_err == .None, "%s command buffer: %s", label, vk_error_string(command_err))
	if command_err != .None {
		return
	}
	cmd_reset_timestamps(&command, &queries)
	cmd_bind_pipeline(&command, pipeline)
	if bind_err := cmd_bind_buffers(&command, descriptor_set, buffers); bind_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "%s descriptor bind: %s", label, vk_error_string(bind_err))
		return
	}
	cmd_push_constants(&command, pipeline, params, params_size)
	warmup := shortlist_dispatch_count(weight_bytes, SHORTLIST_WARMUP_BYTES, GEMV_WARMUP_DISPATCHES)
	per_pass := shortlist_dispatch_count(weight_bytes, SHORTLIST_PASS_BYTES, GEMV_BENCH_DISPATCHES)
	for _ in 0 ..< warmup {
		cmd_dispatch(&command, groups)
	}
	for pass in 0 ..< GEMV_BENCH_PASSES {
		cmd_write_timestamp(&command, &queries, u32(2 * pass))
		for _ in 0 ..< per_pass {
			cmd_dispatch(&command, groups)
		}
		cmd_write_timestamp(&command, &queries, u32(2 * pass + 1))
	}
	if submit_err := cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "%s submit: %s", label, vk_error_string(submit_err))
		return
	}

	best_ns: u64
	for pass in 0 ..< GEMV_BENCH_PASSES {
		pass_ns, pass_err := elapsed_ns(ctx, queries, u32(2 * pass), u32(2 * pass + 1))
		testing.expectf(t, pass_err == .None, "%s timestamps: %s", label, vk_error_string(pass_err))
		if pass_err != .None {
			return
		}
		if pass_ns > best_ns {
			best_ns = pass_ns
		}
	}
	testing.expect(t, best_ns > 0, "shortlist benchmark must have a positive GPU duration")
	if best_ns == 0 {
		return
	}
	total_ms := f64(best_ns) / 1_000_000.0
	ms_per_dispatch := total_ms / f64(per_pass)
	gb_per_second := f64(weight_bytes * u64(per_pass)) / f64(best_ns)
	fmt.printfln("%s: %v ms/dispatch, %v GB/s", label, ms_per_dispatch, gb_per_second)
}

// Qwen4 LM head on RX 580: full gemv_q6_k over all 248,320 rows against the
// shortlist kernel at 32768 and 16384 rows, on the same resident table.
@(test)
qwen4_lmhead_shortlist_q6_k_bandwidth :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping shortlist LM head benchmark: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	full_pipeline, full_set := create_gemv_pipeline(t, &ctx, "gemv_q6_k.spv")
	if full_pipeline.pipeline == 0 {
		return
	}
	defer destroy_compute_pipeline(&ctx, &full_pipeline)
	shortlist_pipeline, shortlist_set := create_shortlist_pipeline(t, &ctx)
	if shortlist_pipeline.pipeline == 0 {
		return
	}
	defer destroy_compute_pipeline(&ctx, &shortlist_pipeline)

	weights := make([]quant.Block_Q6_K, SHORTLIST_QWEN4_ROWS * SHORTLIST_COLS / quant.QK_K)
	defer delete(weights)
	fill_gemv_q6(weights)
	x := make_gemv_activations(SHORTLIST_COLS, 11)
	defer delete(x)

	weight_bytes := u64(len(weights) * size_of(quant.Block_Q6_K))
	weight_buffer, weight_err := create_buffer(&ctx, weight_bytes + GEMV_WEIGHT_TAIL_BYTES, .Device_Local)
	testing.expectf(t, weight_err == .None, "bench weight buffer: %s", vk_error_string(weight_err))
	if weight_err != .None {
		return
	}
	defer destroy_buffer(&ctx, &weight_buffer)
	if err := upload_bytes(&ctx, &weight_buffer, slice.to_bytes(weights)); err != .None {
		testing.expectf(t, false, "bench weight upload: %s", vk_error_string(err))
		return
	}

	x_buffer, x_err := create_buffer(&ctx, u64(len(x) * size_of(f32)), .Host_Visible)
	testing.expectf(t, x_err == .None, "bench activation buffer: %s", vk_error_string(x_err))
	if x_err != .None {
		return
	}
	defer destroy_buffer(&ctx, &x_buffer)
	if err := upload_bytes(&ctx, &x_buffer, slice.to_bytes(x)); err != .None {
		testing.expectf(t, false, "bench activation upload: %s", vk_error_string(err))
		return
	}

	full_y_buffer, full_y_err := create_buffer(&ctx, u64(SHORTLIST_QWEN4_ROWS * size_of(f32)), .Device_Local)
	testing.expectf(t, full_y_err == .None, "bench full output buffer: %s", vk_error_string(full_y_err))
	if full_y_err != .None {
		return
	}
	defer destroy_buffer(&ctx, &full_y_buffer)

	full_params, full_groups := gemv_params(SHORTLIST_QWEN4_ROWS, SHORTLIST_COLS, GEMV_UNIT_Q6_K, GEMV_ROWS_PER_LANE, 0)
	full_buffers := [3]^Buffer{&weight_buffer, &x_buffer, &full_y_buffer}
	shortlist_time_dispatches(
		t,
		&ctx,
		&full_pipeline,
		full_set,
		full_buffers[:],
		&full_params,
		size_of(full_params),
		full_groups,
		weight_bytes,
		"full gemv_q6_k 248320 rows",
	)

	max_len := 32768
	ids := make([]u32, max_len)
	defer delete(ids)
	shortlist_fill_ids(ids, SHORTLIST_QWEN4_ROWS)
	ids_buffer, ids_err := create_buffer(&ctx, u64(len(ids) * size_of(u32)), .Host_Visible)
	testing.expectf(t, ids_err == .None, "bench ids buffer: %s", vk_error_string(ids_err))
	if ids_err != .None {
		return
	}
	defer destroy_buffer(&ctx, &ids_buffer)
	if err := upload_bytes(&ctx, &ids_buffer, slice.to_bytes(ids)); err != .None {
		testing.expectf(t, false, "bench ids upload: %s", vk_error_string(err))
		return
	}

	shortlist_y_buffer, shortlist_y_err := create_buffer(&ctx, u64(max_len * size_of(f32)), .Device_Local)
	testing.expectf(t, shortlist_y_err == .None, "bench shortlist output buffer: %s", vk_error_string(shortlist_y_err))
	if shortlist_y_err != .None {
		return
	}
	defer destroy_buffer(&ctx, &shortlist_y_buffer)

	for shortlist_len in ([2]u32{32768, 16384}) {
		params := Shortlist_Params {
			shortlist_len = shortlist_len,
			cols          = SHORTLIST_COLS,
		}
		buffers := [4]^Buffer{&weight_buffer, &x_buffer, &shortlist_y_buffer, &ids_buffer}
		label := fmt.tprintf("shortlist %d rows", shortlist_len)
		shortlist_time_dispatches(
			t,
			&ctx,
			&shortlist_pipeline,
			shortlist_set,
			buffers[:],
			&params,
			size_of(params),
			shortlist_groups(shortlist_len),
			u64(shortlist_len) * SHORTLIST_BYTES_PER_ROW,
			label,
		)
	}
}
