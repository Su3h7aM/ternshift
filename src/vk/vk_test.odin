package vk

import "core:fmt"
import "core:slice"
import "core:testing"
import "vendor:vulkan"

// Matches local_size_x in shaders/vec_add.comp.
VEC_ADD_LOCAL_SIZE :: 64

// Runs the vec_add compute shader end to end on the real GPU: upload inputs,
// dispatch, measure with GPU timestamps, read the result back and compare.
@(private)
run_vec_add :: proc(t: ^testing.T, item_count: int) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	fmt.printfln(
		"device: %s (api %d.%d, driver %d.%d.%d)",
		device_name(&ctx),
		vulkan.API_VERSION_MAJOR(ctx.caps.api_version),
		vulkan.API_VERSION_MINOR(ctx.caps.api_version),
		vulkan.VERSION_MAJOR(ctx.caps.driver_version),
		vulkan.VERSION_MINOR(ctx.caps.driver_version),
		vulkan.VERSION_PATCH(ctx.caps.driver_version),
	)
	fmt.printfln(
		"subgroup size %d, dot4x8 signed %v, dot4x8 mixed signedness %v, timestamp period %.2f ns",
		ctx.caps.subgroup_size,
		ctx.caps.integer_dot_product_4x8_signed_accelerated,
		ctx.caps.integer_dot_product_4x8_mixed_signedness_accelerated,
		ctx.timestamp_period_ns,
	)

	// GCN4 (Polaris) is wave64: every wavefront has 64 lanes.
	testing.expect_value(t, ctx.caps.subgroup_size, u32(64))
	testing.expect(t, ctx.caps.max_compute_workgroup_invocations >= 64)
	testing.expect(t, ctx.caps.timestamp_supported)
	testing.expect(t, ctx.timestamp_period_ns > 0)

	budget := query_memory_budget(&ctx)
	testing.expect(t, budget.device_local_budget_bytes > 0, "VRAM budget must be reported")
	fmt.printfln(
		"vram budget %d MiB, usage %d MiB, heaps %d",
		budget.device_local_budget_bytes >> 20,
		budget.device_local_usage_bytes >> 20,
		budget.heap_count,
	)

	shader, shader_err := load_shader("vec_add.spv")
	if shader_err != .None {
		fmt.printfln(
			"skipping GPU test: %s; run `mise run shaders` first",
			vk_error_string(shader_err),
		)
		return
	}
	defer destroy_shader(&shader)

	pipeline, pipeline_err := create_compute_pipeline(&ctx, shader.words, 3, size_of(u32))
	testing.expect_value(t, pipeline_err, Vk_Error.None)
	if pipeline_err != .None {
		return
	}
	defer destroy_compute_pipeline(&ctx, &pipeline)

	descriptor_set, set_err := allocate_descriptor_set(&ctx, &pipeline)
	testing.expect_value(t, set_err, Vk_Error.None)
	if set_err != .None {
		return
	}

	input_a := make([]f32, item_count)
	defer delete(input_a)
	input_b := make([]f32, item_count)
	defer delete(input_b)
	expected := make([]f32, item_count)
	defer delete(expected)
	result := make([]f32, item_count)
	defer delete(result)

	zeros := make([]f32, item_count)
	defer delete(zeros)
	for index in 0 ..< item_count {
		// Small integers are exact in f32, so the comparison can be exact.
		input_a[index] = f32(index)
		input_b[index] = f32(index * 2)
		expected[index] = f32(index * 3)
	}

	buffer_size := u64(item_count * size_of(f32))
	buffer_a, err_a := create_buffer(&ctx, buffer_size, .Device_Local)
	testing.expect_value(t, err_a, Vk_Error.None)
	if err_a != .None {
		return
	}
	defer destroy_buffer(&ctx, &buffer_a)

	buffer_b, err_b := create_buffer(&ctx, buffer_size, .Device_Local)
	testing.expect_value(t, err_b, Vk_Error.None)
	if err_b != .None {
		return
	}
	defer destroy_buffer(&ctx, &buffer_b)

	buffer_c, err_c := create_buffer(&ctx, buffer_size, .Device_Local)
	testing.expect_value(t, err_c, Vk_Error.None)
	if err_c != .None {
		return
	}
	defer destroy_buffer(&ctx, &buffer_c)

	upload_errors := [3]Vk_Error {
		upload_bytes(&ctx, &buffer_a, slice.to_bytes(input_a)),
		upload_bytes(&ctx, &buffer_b, slice.to_bytes(input_b)),
		upload_bytes(&ctx, &buffer_c, slice.to_bytes(zeros)),
	}
	for upload_err, index in upload_errors {
		testing.expectf(t, upload_err == .None, "upload %d failed: %s", index, vk_error_string(upload_err))
		if upload_err != .None {
			return
		}
	}

	queries, query_err := create_timestamp_queries(&ctx, 2)
	testing.expect_value(t, query_err, Vk_Error.None)
	if query_err != .None {
		return
	}
	defer destroy_timestamp_queries(&ctx, &queries)

	constant_count := u32(item_count)
	command, command_err := cmd_begin(&ctx)
	testing.expect_value(t, command_err, Vk_Error.None)
	if command_err != .None {
		return
	}

	cmd_reset_timestamps(&command, &queries)
	cmd_write_timestamp(&command, &queries, 0)
	cmd_bind_pipeline(&command, &pipeline)
	bind_err := cmd_bind_buffers(
		&command,
		descriptor_set,
		[]^Buffer{&buffer_a, &buffer_b, &buffer_c},
	)
	if bind_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "descriptor bind failed: %s", vk_error_string(bind_err))
		return
	}
	cmd_push_constants(&command, &pipeline, &constant_count, size_of(constant_count))
	group_count := u32((item_count + VEC_ADD_LOCAL_SIZE - 1) / VEC_ADD_LOCAL_SIZE)
	cmd_dispatch(&command, group_count)
	cmd_barrier_compute(&command)
	cmd_write_timestamp(&command, &queries, 1)

	submit_err := cmd_end_and_submit(&command)
	testing.expect_value(t, submit_err, Vk_Error.None)
	if submit_err != .None {
		return
	}

	begin_ticks, begin_err := read_timestamp(&ctx, queries, 0)
	end_ticks, end_err := read_timestamp(&ctx, queries, 1)
	elapsed, elapsed_err := elapsed_ns(&ctx, queries, 0, 1)
	testing.expect_value(t, begin_err, Vk_Error.None)
	testing.expect_value(t, end_err, Vk_Error.None)
	testing.expect(t, begin_ticks > 0, "GPU timestamps must advance")
	testing.expect(t, end_ticks > begin_ticks)
	testing.expect_value(t, elapsed_err, Vk_Error.None)
	testing.expect(t, elapsed > 0, "kernel elapsed time must be positive")
	fmt.printfln(
		"vec_add %d f32 in %d workgroups: %d ticks, %d ns",
		item_count,
		group_count,
		end_ticks - begin_ticks,
		elapsed,
	)

	download_err := download_bytes(&ctx, &buffer_c, slice.to_bytes(result))
	testing.expect_value(t, download_err, Vk_Error.None)
	if download_err != .None {
		return
	}

	for index in 0 ..< item_count {
		if result[index] != expected[index] {
			testing.expectf(
				t,
				false,
				"c[%d] = %v, want %v",
				index,
				result[index],
				expected[index],
			)
			return
		}
	}
}

@(test)
vec_add_4096_f32_on_gpu :: proc(t: ^testing.T) {
	run_vec_add(t, 4096)
}

@(test)
vec_add_handles_a_partial_final_workgroup :: proc(t: ^testing.T) {
	run_vec_add(t, 100)
}

@(test)
host_visible_buffer_round_trips :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	invalid, invalid_err := create_buffer(&ctx, 0, .Device_Local)
	testing.expect_value(t, invalid_err, Vk_Error.Invalid_Buffer_Size)
	testing.expect(t, invalid.handle == 0)

	buffer, create_err := create_buffer(&ctx, 64, .Host_Visible)
	testing.expect_value(t, create_err, Vk_Error.None)
	if create_err != .None {
		return
	}
	defer destroy_buffer(&ctx, &buffer)
	testing.expect(t, buffer.mapped != nil, "host-visible buffers must be mapped")

	payload: [16]u32
	for &value, index in payload {
		value = u32(index) * 7
	}
	testing.expect_value(t, upload_bytes(&ctx, &buffer, slice.to_bytes(payload[:])), Vk_Error.None)

	readback: [16]u32
	testing.expect_value(t, download_bytes(&ctx, &buffer, slice.to_bytes(readback[:])), Vk_Error.None)
	testing.expect_value(t, readback, payload)

	// A copy larger than the buffer must be refused instead of overflowing.
	oversized: [128]u8
	testing.expect_value(t, upload_bytes(&ctx, &buffer, oversized[:]), Vk_Error.Buffer_Too_Small)
}

@(test)
load_shader_reports_missing_files :: proc(t: ^testing.T) {
	shader, err := load_shader("definitely_not_a_shader.spv")
	testing.expect_value(t, err, Vk_Error.Shader_Not_Found)
	testing.expect(t, shader.bytes == nil)
	testing.expect(t, shader.words == nil)
}

@(test)
vk_library_reports_errors :: proc(t: ^testing.T) {
	testing.expect_value(t, vk_error_string(.None), "ok")
	testing.expect_value(t, vk_error_string(.Device_Unsupported), "device lacks required capabilities")
	testing.expect_value(t, vk_result_string(.SUCCESS), "VK_SUCCESS")
	testing.expect_value(t, vk_result_string(.ERROR_DEVICE_LOST), "VK_ERROR_DEVICE_LOST")
}

@(test)
destroy_is_safe_on_a_zeroed_context :: proc(t: ^testing.T) {
	ctx: Compute_Context
	vk_destroy(&ctx)
	vk_destroy(nil)
	testing.expect(t, ctx.instance == nil)
	testing.expect(t, ctx.device == nil)
}
