package vk

import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"
import "core:testing"
import "vendor:vulkan"

VEC_ADD_LOCAL_SIZE :: 64

// Runs the vec_add compute shader end to end on the real GPU: upload inputs,
// dispatch, measure with GPU timestamps, read the result back and compare.
@(private)
run_vec_add :: proc(t: ^testing.T, item_count: int, push_descriptors: bool = false) {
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

	testing.expect(t, ctx.caps.max_compute_workgroup_invocations >= 64)
	testing.expect(t, ctx.timestamp_period_ns > 0)

	budget := query_memory_budget(&ctx)
	testing.expect(t, budget.device_local_budget_bytes > 0, "VRAM budget must be reported")
	fmt.printfln(
		"vram budget %d MiB, usage %d MiB, heaps %d",
		budget.device_local_budget_bytes >> 20,
		budget.device_local_usage_bytes >> 20,
		budget.heap_count,
	)

	shader_ctx := push_descriptors ? &ctx : nil
	shader, shader_err := load_shader("vec_add.spv", ctx = shader_ctx)
	if shader_err != .None {
		fmt.printfln(
			"skipping GPU test: %s; run `mise run shaders` first",
			vk_error_string(shader_err),
		)
		return
	}
	defer destroy_shader(&shader)

	pipeline, pipeline_err := create_compute_pipeline(&ctx, shader.words, 3, size_of(u32), push_descriptors)
	testing.expect_value(t, pipeline_err, Vk_Error.None)
	if pipeline_err != .None {
		return
	}
	defer destroy_compute_pipeline(&ctx, &pipeline)

	testing.expect_value(t, pipeline.push_descriptors, push_descriptors && ctx.caps.push_descriptor && ctx.caps.max_push_descriptors >= 3)
	descriptor_set: vulkan.DescriptorSet
	if !pipeline.push_descriptors {
		set, set_err := allocate_descriptor_set(&ctx, &pipeline)
		if !testing.expect_value(t, set_err, Vk_Error.None) {
			return
		}
		descriptor_set = set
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
	bind_err: Vk_Error
	if pipeline.push_descriptors {
		ranges := [3]Buffer_Range{{buffer = &buffer_a}, {buffer = &buffer_b}, {buffer = &buffer_c}}
		bind_err = cmd_push_descriptor_ranges(&command, &pipeline, ranges[:])
	} else {
		bind_err = cmd_bind_buffers(&command, descriptor_set, {&buffer_a, &buffer_b, &buffer_c})
	}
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
vec_add_with_push_descriptors :: proc(t: ^testing.T) {
	run_vec_add(t, 4096, push_descriptors = true)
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

when RUNTIME_SHADERS && #config(TERNSHIFT_VALIDATE_SHADERS, false) {
	@(test)
	validate_embedded_shaders :: proc(t: ^testing.T) {
		dir := os.get_env("SHADERS_OUT", context.temp_allocator)
		stamp, stamp_err := os.read_entire_file(shader_path_for(dir, ".stamp"), context.temp_allocator)
		if !testing.expect(t, stamp_err == nil) {
			return
		}
		target := strings.trim_space(string(stamp))
		flags := precompiled_shader_flags(target)
		count := 0
		for asset in bundle {
			if !strings.has_suffix(asset.name, ".recipe") {
				continue
			}
			name := strings.trim_suffix(asset.name, ".recipe")
			bytes, err := compile_shader(name, string(asset.data[65:]), target, flags, context.allocator)
			defer delete(bytes)
			reference, read_err := os.read_entire_file(shader_path_for(dir, name), context.allocator)
			defer delete(reference)
			if !testing.expectf(t, err == .None && read_err == nil && slice.equal(bytes, reference), "Vulkan %s mismatch: %s", target, name) {
				return
			}
			count += 1
		}
		testing.expect(t, count > 0)
		fmt.printfln("Vulkan %s: %d embedded shaders matched validated CLI output", target, count)
	}
}

@(test)
runtime_shader_caches_by_target_and_recipe :: proc(t: ^testing.T) {
	when !RUNTIME_SHADERS {
		return
	}
	home, ok := make_cache_home(t)
	if !ok {
		return
	}
	defer delete(home)
	defer os.remove_all(home)
	ctx := Compute_Context{
		pipeline_cache_path = shader_path_for(home, "pipeline.bin"),
		caps = {
			max_compute_workgroup_invocations = 256,
			max_compute_workgroup_size = {256, 256, 64},
			max_compute_shared_memory_size = INFERENCE_MIN_SHARED_MEMORY,
			variable_pointers_storage_buffer = true,
		},
	}
	first, err := load_shader("vec_add.spv", ctx = &ctx)
	if !testing.expect_value(t, err, Vk_Error.None) {
		return
	}
	defer destroy_shader(&first)
	properties := shader_properties(first.words)
	testing.expect_value(t, string(properties.entry), "elementwise")
	testing.expect_value(t, properties.push_bytes, u32(4))
	reference, reference_err := load_shader("vec_add.spv")
	defer destroy_shader(&reference)
	testing.expect_value(t, reference_err, Vk_Error.None)
	testing.expect(t, slice.equal(first.bytes, reference.bytes))
	digest := string(shader_asset("vec_add.spv.recipe")[:64])
	path := shader_path_for(home, fmt.tprintf("shaders/1.2-00000003-%s.bin", digest))
	testing.expect(t, os.exists(path))
	cached, cache_err := load_shader("vec_add.spv", ctx = &ctx)
	defer destroy_shader(&cached)
	testing.expect_value(t, cache_err, Vk_Error.None)
	testing.expect(t, slice.equal(first.bytes, cached.bytes))
	damaged, read_err := os.read_entire_file(path, context.temp_allocator)
	if !testing.expect(t, read_err == nil && len(damaged) > 28) {
		return
	}
	damaged[len(damaged) - 1] ~= 1
	testing.expect(t, os.write_entire_file(path, damaged) == nil)
	repaired, repair_err := load_shader("vec_add.spv", ctx = &ctx)
	defer destroy_shader(&repaired)
	testing.expect_value(t, repair_err, Vk_Error.None)
	testing.expect(t, slice.equal(first.bytes, repaired.bytes))
	ctx.caps.effective_api_version = vulkan.API_VERSION_1_3
	changed, changed_err := load_shader("vec_add.spv", ctx = &ctx)
	defer destroy_shader(&changed)
	testing.expect_value(t, changed_err, Vk_Error.None)
	testing.expect(t, os.exists(shader_path_for(home, fmt.tprintf("shaders/1.3-00000003-%s.bin", digest))))
	ctx.caps.shader_integer_dot_product = true
	dot, dot_err := load_shader("vec_add.spv", ctx = &ctx)
	defer destroy_shader(&dot)
	testing.expect_value(t, dot_err, Vk_Error.None)
	testing.expect(t, os.exists(shader_path_for(home, fmt.tprintf("shaders/1.3-00000013-%s.bin", digest))))
}

@(test)
shader_target_and_enabled_features_are_independent :: proc(t: ^testing.T) {
	caps := Device_Caps{
		effective_api_version = vulkan.API_VERSION_1_4,
		shader_float_controls2 = true,
		shader_signed_zero_inf_nan_preserve_float32 = true,
		shader_zero_initialize_workgroup_memory = true,
		maintenance4 = true,
		scalar_block_layout = true,
		shader_subgroup_rotate = true,
		subgroup_supported_stages = {.COMPUTE},
		subgroup_supported_operations = {.ROTATE},
	}
	testing.expect_value(t, shader_target(&caps), "1.4")
	flags := Bento_Gen_Flags{
		.Opt, .Math_Contract, .Vk_Scalar_Block_Layout, .Vk_Subgroup_Rotate,
		.Vk_Float_Controls2, .Vk_Signed_Zero_Inf_Nan_Preserve, .Vk_Maintenance4, .Vk_Zero_Init_Workgroup_Memory,
	}
	testing.expect_value(t, shader_gen_flags(&caps), flags)
	testing.expect(t, !supports_precompiled_target(&caps, "1.3"))
	caps.shader_integer_dot_product = true
	testing.expect_value(t, shader_gen_flags(&caps), flags + {.Vk_Integer_Dot_Product})
	testing.expect(t, supports_precompiled_target(&caps, "1.4"))
	caps.subgroup_supported_operations = {}
	testing.expect(t, .Vk_Subgroup_Rotate not_in shader_gen_flags(&caps))
	testing.expect_value(t, shader_target(&caps), "1.4")
	caps = {}
	caps.effective_api_version = vulkan.API_VERSION_1_3
	testing.expect_value(t, shader_target(&caps), "1.3")
	caps.effective_api_version = vulkan.API_VERSION_1_2
	testing.expect_value(t, shader_target(&caps), "1.2")
	testing.expect_value(t, shader_gen_flags(&caps), Bento_Gen_Flags{.Opt, .Math_Contract})
}

@(test)
shader_directory_resolution_is_ordered :: proc(t: ^testing.T) {
	testing.expect_value(t, resolve_shader_directory({
		environment = "/override",
		executable_shaders = "/exe/shaders",
		executable_build = "/exe/build/shaders",
		source_build = "/source/build/shaders",
	}), "/override")
	testing.expect_value(t, resolve_shader_directory({
		executable_shaders = "/exe/shaders",
		executable_build = "/exe/build/shaders",
		source_build = "/source/build/shaders",
	}), "/exe/shaders")
	testing.expect_value(t, resolve_shader_directory({
		executable_build = "/exe/build/shaders",
		source_build = "/source/build/shaders",
	}), "/exe/build/shaders")
	testing.expect_value(t, resolve_shader_directory({source_build = "/source/build/shaders"}), "/source/build/shaders")
}

@(test)
load_shader_reports_missing_files :: proc(t: ^testing.T) {
	shader, err := load_shader("definitely_not_a_shader.spv")
	testing.expect_value(t, err, Vk_Error.Shader_Not_Found)
	testing.expect(t, shader.bytes == nil)
	testing.expect(t, shader.words == nil)
	testing.expect_value(t, shader_path_for("/shader-dir", "missing.spv"), "/shader-dir/missing.spv")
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

@(test)
vulkan_requires_core_api_1_2 :: proc(t: ^testing.T) {
	testing.expect(t, !supports_required_api_version(vulkan.MAKE_API_VERSION(0, 1, 1, 999)))
	testing.expect(t, supports_required_api_version(vulkan.API_VERSION_1_2))
	testing.expect(t, supports_required_api_version(vulkan.API_VERSION_1_3))
	testing.expect(t, supports_required_api_version(vulkan.API_VERSION_1_4))
	testing.expect(t, !supports_required_api_version(vulkan.MAKE_API_VERSION(1, 1, 3, 0)))
}

@(test)
device_extension_lookup_reads_past_128_entries :: proc(t: ^testing.T) {
	test_exclusive()
	enumerate := vulkan.EnumerateDeviceExtensionProperties
	defer vulkan.EnumerateDeviceExtensionProperties = enumerate
	vulkan.EnumerateDeviceExtensionProperties = proc "system" (
		_: vulkan.PhysicalDevice, _: cstring, count: ^u32, properties: [^]vulkan.ExtensionProperties,
	) -> vulkan.Result {
		if properties == nil {
			count^ = 129
			return .SUCCESS
		}
		if count^ < 129 {
			return .INCOMPLETE
		}
		for value, index in "VK_EXT_memory_budget" {
			properties[128].extensionName[index] = u8(value)
		}
		return .SUCCESS
	}
	testing.expect(t, device_extension_supported(nil, "VK_EXT_memory_budget"))
	testing.expect(t, !device_extension_supported(nil, "VK_KHR_global_priority"))
}

@(test)
reusable_submission_retains_timeout_and_handles_device_loss :: proc(t: ^testing.T) {
	test_exclusive()
	wait_for_fences := vulkan.WaitForFences
	queue_submit_fn := vulkan.QueueSubmit
	defer vulkan.WaitForFences = wait_for_fences
	defer vulkan.QueueSubmit = queue_submit_fn
	vulkan.QueueSubmit = nil
	vulkan.WaitForFences = proc "system" (
		_: vulkan.Device, _: u32, _: [^]vulkan.Fence, _: b32, _: u64,
	) -> vulkan.Result {
		return .TIMEOUT
	}
	ctx: Compute_Context
	slot := Command_Resources{fence = 1, in_flight = true}
	testing.expect_value(t, cmd_wait_reuse(&ctx, &slot), Vk_Error.Submit_Timed_Out)
	testing.expect_value(t, ctx.last_result, vulkan.Result.TIMEOUT)
	testing.expect(t, slot.in_flight)
	testing.expect_value(t, slot.fence, vulkan.Fence(1))
	testing.expect_value(t, destroy_command_resources(&ctx, &slot), Vk_Error.Submit_Timed_Out)
	testing.expect_value(t, ctx.last_result, vulkan.Result.TIMEOUT)
	testing.expect_value(t, wait_queued_work(&ctx, "test drain"), Vk_Error.Submit_Timed_Out)
	testing.expect_value(t, queue_submit_raw(&ctx, nil, {}, 0), vulkan.Result.TIMEOUT)
	testing.expect(t, slot.in_flight)
	testing.expect_value(t, slot.fence, vulkan.Fence(1))

	vulkan.WaitForFences = proc "system" (
		_: vulkan.Device, _: u32, _: [^]vulkan.Fence, _: b32, _: u64,
	) -> vulkan.Result {
		return .SUCCESS
	}
	testing.expect_value(t, cmd_wait_reuse(&ctx, &slot), Vk_Error.Submit_Timed_Out)
	testing.expect(t, slot.in_flight)
	ctx = {}
	testing.expect_value(t, cmd_wait_reuse(&ctx, &slot), Vk_Error.None)
	testing.expect(t, !slot.in_flight)

	slot.in_flight = true
	vulkan.WaitForFences = proc "system" (
		_: vulkan.Device, _: u32, _: [^]vulkan.Fence, _: b32, _: u64,
	) -> vulkan.Result {
		return .ERROR_DEVICE_LOST
	}
	testing.expect_value(t, cmd_wait_reuse(&ctx, &slot), Vk_Error.Device_Lost)
	testing.expect(t, ctx.device_lost)
	testing.expect(t, !slot.in_flight)
}

@(test)
compute_family_prefers_timestamps_then_universal :: proc(t: ^testing.T) {
	timed_compute := vulkan.QueueFamilyProperties{queueCount = 1, queueFlags = {.COMPUTE}, timestampValidBits = 32}
	timed_graphics := timed_compute
	timed_graphics.queueFlags += {.GRAPHICS}
	untimed_graphics := timed_graphics
	untimed_graphics.timestampValidBits = 0
	untimed_compute := timed_compute
	untimed_compute.timestampValidBits = 0
	testing.expect_value(t, compute_family_score(timed_compute), 7)
	testing.expect_value(t, compute_family_score(timed_graphics), 5)
	testing.expect_value(t, compute_family_score(untimed_compute), 3)
	testing.expect_value(t, compute_family_score(untimed_graphics), 1)
	testing.expect_value(t, compute_family_score(timed_graphics, prefer_async = false), 7)
	testing.expect_value(t, compute_family_score(timed_compute, prefer_async = false), 5)
	testing.expect_value(t, compute_family_score(untimed_graphics, prefer_async = false), 3)
	testing.expect_value(t, compute_family_score(untimed_compute, prefer_async = false), 1)
	testing.expect_value(t, compute_family_score({queueCount = 1, queueFlags = {.TRANSFER}}), -1)
	testing.expect_value(t, compute_family_score({queueFlags = {.COMPUTE}}), -1)

	kind, ok := queue_kind_parse("compute")
	testing.expect(t, ok)
	testing.expect_value(t, kind, Queue_Kind.Compute)
	kind, ok = queue_kind_parse("graphics")
	testing.expect(t, ok)
	testing.expect_value(t, kind, Queue_Kind.Graphics)
	_, ok = queue_kind_parse("invalid")
	testing.expect(t, !ok)
}

@(test)
timeline_timeout_stops_borrowed_and_owner_submissions :: proc(t: ^testing.T) {
	test_exclusive()
	wait_semaphores := vulkan.WaitSemaphores
	defer vulkan.WaitSemaphores = wait_semaphores
	vulkan.WaitSemaphores = proc "system" (
		_: vulkan.Device, info: ^vulkan.SemaphoreWaitInfo, timeout: u64,
	) -> vulkan.Result {
		if info.semaphoreCount != 1 || info.pValues[0] != 5 || timeout != 1_000_000_000 {
			return .ERROR_UNKNOWN
		}
		return .TIMEOUT
	}
	owner: Compute_Context
	borrowed := Compute_Context{submission_owner = &owner}
	testing.expect_value(t, wait_timeline_semaphore(&borrowed, 1, 5, "test transfer", 3), Vk_Error.Submit_Timed_Out)
	testing.expect_value(t, submission_status(&owner), Vk_Error.Submit_Timed_Out)
	vulkan.WaitSemaphores = nil
	testing.expect_value(t, wait_timeline_semaphore(&owner, 1, 5), Vk_Error.Submit_Timed_Out)
	testing.expect_value(t, queue_submit_raw(&borrowed, nil, {}, 0), vulkan.Result.TIMEOUT)
}

@(test)
queued_work_waits_for_both_fences_under_one_deadline :: proc(t: ^testing.T) {
	test_exclusive()
	create_fence := vulkan.CreateFence
	destroy_fence := vulkan.DestroyFence
	queue_submit_fn := vulkan.QueueSubmit
	wait_for_fences := vulkan.WaitForFences
	defer vulkan.CreateFence = create_fence
	defer vulkan.DestroyFence = destroy_fence
	defer vulkan.QueueSubmit = queue_submit_fn
	defer vulkan.WaitForFences = wait_for_fences
	vulkan.CreateFence = proc "system" (
		_: vulkan.Device, _: ^vulkan.FenceCreateInfo, _: ^vulkan.AllocationCallbacks, fence: ^vulkan.Fence,
	) -> vulkan.Result {
		fence^ = vulkan.Fence(uintptr(fence))
		return .SUCCESS
	}
	vulkan.DestroyFence = proc "system" (_: vulkan.Device, _: vulkan.Fence, _: ^vulkan.AllocationCallbacks) {}
	vulkan.QueueSubmit = proc "system" (
		_: vulkan.Queue, count: u32, _: [^]vulkan.SubmitInfo, fence: vulkan.Fence,
	) -> vulkan.Result {
		return count == 0 && fence != 0 ? .SUCCESS : .ERROR_UNKNOWN
	}
	vulkan.WaitForFences = proc "system" (
		_: vulkan.Device, count: u32, fences: [^]vulkan.Fence, wait_all: b32, timeout: u64,
	) -> vulkan.Result {
		return count == 2 && fences[0] != fences[1] && wait_all && timeout == 1_000_000_000 ? .SUCCESS : .ERROR_UNKNOWN
	}
	ctx := Compute_Context{has_dedicated_transfer = true}
	testing.expect_value(t, wait_queued_work(&ctx, "test drain", true), Vk_Error.None)

	vulkan.WaitForFences = proc "system" (
		_: vulkan.Device, count: u32, _: [^]vulkan.Fence, wait_all: b32, timeout: u64,
	) -> vulkan.Result {
		return count == 2 && wait_all && timeout == 1_000_000_000 ? .TIMEOUT : .ERROR_UNKNOWN
	}
	ctx.device = cast(vulkan.Device)&ctx
	ctx.queue = cast(vulkan.Queue)&ctx
	testing.expect_value(t, vk_destroy(&ctx), Vk_Error.Submit_Timed_Out)
	testing.expect(t, ctx.device != nil)
	testing.expect_value(t, submission_status(&ctx), Vk_Error.Submit_Timed_Out)
}

@(test)
transfer_retirement_poll_failure_stops_owner_and_borrower :: proc(t: ^testing.T) {
	test_exclusive()
	get_counter := vulkan.GetSemaphoreCounterValue
	defer vulkan.GetSemaphoreCounterValue = get_counter
	vulkan.GetSemaphoreCounterValue = proc "system" (_: vulkan.Device, _: vulkan.Semaphore, _: ^u64) -> vulkan.Result {
		return .ERROR_OUT_OF_HOST_MEMORY
	}
	owner: Compute_Context
	borrowed := Compute_Context{submission_owner = &owner}
	ring := Transfer_Ring{timeline = 1, submitted = 1}
	_, err := transfer_ring_poll(&borrowed, &ring)
	testing.expect_value(t, err, Vk_Error.Submit_Failed)
	testing.expect_value(t, submission_status(&owner), Vk_Error.Submit_Failed)
	testing.expect_value(t, transfer_ring_destroy(&borrowed, &ring), Vk_Error.Submit_Failed)
	testing.expect_value(t, ring.timeline, vulkan.Semaphore(1))
	stream := Transfer_Stream{transfer_timeline = 2}
	testing.expect_value(t, transfer_stream_destroy(&borrowed, &stream), Vk_Error.Submit_Failed)
	testing.expect_value(t, stream.transfer_timeline, vulkan.Semaphore(2))
}

@(test)
submission_sample_accumulates_only_gpu_timestamps :: proc(t: ^testing.T) {
	test_exclusive()
	query_results := vulkan.GetQueryPoolResults
	defer vulkan.GetQueryPoolResults = query_results
	vulkan.GetQueryPoolResults = proc "system" (
		_: vulkan.Device, _: vulkan.QueryPool, _: u32, count: u32,
		_: int, data: rawptr, _: vulkan.DeviceSize, flags: vulkan.QueryResultFlags,
	) -> vulkan.Result {
		if count != 2 || flags != {._64} {
			return .NOT_READY
		}
		ticks := ([^]u64)(data)
		ticks[0] = 252
		ticks[1] = 4
		return .SUCCESS
	}
	ctx := Compute_Context{compute_timestamp_bits = 8, timestamp_period_ns = 2}
	sample := Submission_Sample{queries = {valid = true}}
	collect_submission_sample(&ctx, &sample)
	collect_submission_sample(&ctx, &sample)
	testing.expect_value(t, sample.duration, Submission_Duration{32, 2, 16})
	testing.expect_value(t, ctx.last_submission_ns, 16)
	sample.queries.valid = false
	vulkan.GetQueryPoolResults = nil
	collect_submission_sample(&ctx, &sample)
	testing.expect_value(t, sample.duration, Submission_Duration{32, 2, 16})
	testing.expect_value(t, ctx.last_submission_ns, 16)
}

@(test)
copy_buffer_rejects_overflowing_ranges :: proc(t: ^testing.T) {
	buffer := Buffer{size = 16}
	testing.expect_value(t, copy_buffer(nil, &buffer, &buffer, 8, max(u64) - 3), Vk_Error.Buffer_Too_Small)
	testing.expect_value(t, copy_buffer(nil, &buffer, &buffer, 8, 0, max(u64) - 3), Vk_Error.Buffer_Too_Small)
	testing.expect_value(t, copy_buffer(nil, &buffer, &buffer, max(u64), 4, 4), Vk_Error.Buffer_Too_Small)
}

@(test)
copy_and_zero_buffer_cross_chunk_bounds :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	// One chunk plus a tail: the copy and the fill must both cross the
	// TRANSFER_CHUNK_BYTES boundary and land every byte.
	bytes := TRANSFER_CHUNK_BYTES + 16
	src, src_ok := qwen4_buffer_create(t, &ctx, bytes, .Device_Local)
	if !src_ok {
		return
	}
	defer destroy_buffer(&ctx, &src)
	dst, dst_ok := qwen4_buffer_create(t, &ctx, bytes, .Device_Local)
	if !dst_ok {
		return
	}
	defer destroy_buffer(&ctx, &dst)

	pattern := make([]u8, int(bytes))
	defer delete(pattern)
	for &byte, index in pattern {
		byte = u8(index)
	}
	if !testing.expect_value(t, upload_bytes(&ctx, &src, pattern), Vk_Error.None) {
		return
	}
	if !testing.expect_value(t, upload_bytes(&ctx, &dst, pattern), Vk_Error.None) {
		return
	}
	if !testing.expect_value(t, copy_buffer(&ctx, &dst, &src, bytes - 8, 8, 0), Vk_Error.None) {
		return
	}
	got := make([]u8, int(bytes))
	defer delete(got)
	if !testing.expect_value(t, download_bytes(&ctx, &dst, got), Vk_Error.None) {
		return
	}
	testing.expect(t, slice.equal(got[:8], pattern[:8]))
	testing.expect(t, slice.equal(got[8:], pattern[:bytes - 8]))

	if !testing.expect_value(t, zero_buffer(&ctx, &dst, 0, bytes), Vk_Error.None) {
		return
	}
	if !testing.expect_value(t, download_bytes(&ctx, &dst, got), Vk_Error.None) {
		return
	}
	zeros := make([]u8, int(bytes))
	defer delete(zeros)
	testing.expect(t, slice.equal(got, zeros))
}

@(test)
argmax_ignores_nonfinite_logits_and_breaks_ties_by_index :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping argmax GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	logits: [3][320]u32
	for &row in logits {
		for &value in row {
			value = 0xff80_0000
		}
	}
	logits[0][0], logits[0][1], logits[0][3] = 0x7fc0_0000, 0x7f80_0000, 0xbf80_0000
	logits[1][0], logits[1][1], logits[1][3] = 0x7fc0_0000, 0x7f80_0000, 0xffc0_0000
	logits[2][30], logits[2][256] = 0x3f80_0000, 0x3f80_0000
	input, input_ok := qwen4_buffer_create(t, &ctx, size_of(logits), .Host_Visible)
	if !input_ok {
		return
	}
	defer destroy_buffer(&ctx, &input)
	partials := [3][2]u32{{1, 1}, {1, 1}, {1, 1}}
	output, output_ok := qwen4_buffer_create(t, &ctx, size_of(partials), .Host_Visible)
	if !output_ok {
		return
	}
	defer destroy_buffer(&ctx, &output)
	if !testing.expect_value(t, upload_bytes(&ctx, &input, slice.to_bytes(logits[:])), Vk_Error.None) ||
		!testing.expect_value(t, upload_bytes(&ctx, &output, slice.to_bytes(partials[:])), Vk_Error.None) {
		return
	}
	params := [4]u32{len(logits[0]), 1, 0, 0}
	pipeline, pipeline_ok := qwen4_pipeline_create(t, &ctx, "argmax_partial.spv", 2, size_of(params))
	if !pipeline_ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &pipeline)
	command, begin_err := cmd_begin(&ctx)
	if !testing.expect_value(t, begin_err, Vk_Error.None) {
		return
	}
	defer cmd_cancel(&command)
	cmd_bind_pipeline(&command, &pipeline.pipeline)
	if !testing.expect_value(t, cmd_bind_buffers(&command, pipeline.set, {&input, &output}), Vk_Error.None) {
		return
	}
	for row in 0 ..< len(logits) {
		params[3] = u32(row)
		cmd_push_constants(&command, &pipeline.pipeline, &params, size_of(params))
		cmd_dispatch(&command, 1)
	}
	cmd_barrier_host_read(&command)
	if testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.None) {
		testing.expect_value(t, download_bytes(&ctx, &output, slice.to_bytes(partials[:])), Vk_Error.None)
		testing.expect_value(t, partials, [3][2]u32{{0x407f_ffff, 3}, {0, 0}, {0xbf80_0000, 30}})
	}
}

@(test)
zero_buffer_clears_mapped_and_device_local_ranges :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	for kind in ([2]Buffer_Kind{.Host_Visible, .Device_Local}) {
		buffer, create_err := create_buffer(&ctx, 64, kind)
		if !testing.expectf(t, create_err == .None, "create %v buffer: %s", kind, vk_error_string(create_err)) {
			continue
		}

		pattern: [16]u32
		for &value, index in pattern {
			value = 0x1000_0000 + u32(index)
		}
		testing.expect_value(t, upload_bytes(&ctx, &buffer, slice.to_bytes(pattern[:])), Vk_Error.None)

		testing.expect_value(t, zero_buffer(&ctx, &buffer, 16, 32), Vk_Error.None)
		partial: [16]u32
		testing.expect_value(t, download_bytes(&ctx, &buffer, slice.to_bytes(partial[:])), Vk_Error.None)
		want := pattern
		for index in 4 ..< 12 {
			want[index] = 0
		}
		testing.expect_value(t, partial, want)

		testing.expect_value(t, zero_buffer(&ctx, &buffer), Vk_Error.None)
		cleared: [16]u32
		testing.expect_value(t, download_bytes(&ctx, &buffer, slice.to_bytes(cleared[:])), Vk_Error.None)
		testing.expect_value(t, cleared, [16]u32{})

		testing.expect_value(t, zero_buffer(&ctx, &buffer, 60, 8), Vk_Error.Buffer_Too_Small)
		destroy_buffer(&ctx, &buffer)
	}
}

@(test)
cmd_fill_buffer_writes_the_requested_words :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	buffer, create_err := create_buffer(&ctx, 32, .Device_Local)
	if !testing.expectf(t, create_err == .None, "create buffer: %s", vk_error_string(create_err)) {
		return
	}
	defer destroy_buffer(&ctx, &buffer)

	base: [8]u32
	for &value in base {
		value = 0x1111_1111
	}
	testing.expect_value(t, upload_bytes(&ctx, &buffer, slice.to_bytes(base[:])), Vk_Error.None)

	command, command_err := cmd_begin(&ctx)
	if !testing.expectf(t, command_err == .None, "begin fill: %s", vk_error_string(command_err)) {
		return
	}
	middle_err := cmd_fill_buffer(&command, &buffer, 8, 16, 0xdead_beef)
	// A zero size fills through the end of the buffer.
	tail_err := cmd_fill_buffer(&command, &buffer, 24, 0, 0x0bad_f00d)
	if middle_err != .None || tail_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "record fills: %s, %s", vk_error_string(middle_err), vk_error_string(tail_err))
		return
	}
	testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.None)

	readback: [8]u32
	testing.expect_value(t, download_bytes(&ctx, &buffer, slice.to_bytes(readback[:])), Vk_Error.None)
	want := [8]u32{0x1111_1111, 0x1111_1111, 0xdead_beef, 0xdead_beef, 0xdead_beef, 0xdead_beef, 0x0bad_f00d, 0x0bad_f00d}
	testing.expect_value(t, readback, want)
}

// Saved_Env remembers an environment variable so a test can put it back.
@(private)
Saved_Env :: struct {
	key:   string,
	value: string,
	found: bool,
}

@(private)
set_test_env :: proc(key, value: string) -> Saved_Env {
	previous, found := os.lookup_env(key, context.allocator)
	os.set_env(key, value)
	return Saved_Env{key = key, value = previous, found = found}
}

@(private)
restore_test_env :: proc(saved: Saved_Env) {
	if saved.found {
		os.set_env(saved.key, saved.value)
		delete(saved.value)
		return
	}
	os.unset_env(saved.key)
}

// make_cache_home creates an empty directory to use as XDG_CACHE_HOME. The caller
// removes it with os.remove_all.
@(private)
make_cache_home :: proc(t: ^testing.T) -> (dir: string, ok: bool) {
	temp, temp_err := os.temp_directory(context.allocator)
	if !testing.expectf(t, temp_err == nil, "temp directory: %v", temp_err) {
		return "", false
	}
	defer delete(temp)
	made, made_err := os.make_directory_temp(temp, "ternshift-vk-cache-", context.allocator)
	if !testing.expectf(t, made_err == nil, "cache home: %v", made_err) {
		return "", false
	}
	return made, true
}

@(private)
load_test_shader :: proc() -> (bytecode: Shader_Bytecode, ok: bool) {
	loaded, err := load_shader("vec_add.spv")
	if err != .None {
		fmt.printfln("skipping pipeline cache test: %s; run `mise run shaders` first", vk_error_string(err))
		return {}, false
	}
	return loaded, true
}

// build_pipeline_once creates and destroys the vec_add pipeline, leaving the
// context with compiled work for the cache to keep.
@(private)
build_pipeline_once :: proc(t: ^testing.T, ctx: ^Compute_Context, spirv: []u32) {
	pipeline, err := create_compute_pipeline(ctx, spirv, 3, size_of(u32))
	testing.expect_value(t, err, Vk_Error.None)
	if err == .None {
		destroy_compute_pipeline(ctx, &pipeline)
	}
}

@(test)
pipeline_cache_persists_and_is_not_rewritten_when_unchanged :: proc(t: ^testing.T) {
	test_exclusive()
	shader, shader_ok := load_test_shader()
	if !shader_ok {
		return
	}
	defer destroy_shader(&shader)

	cache_home, home_ok := make_cache_home(t)
	if !home_ok {
		return
	}
	defer delete(cache_home)
	defer os.remove_all(cache_home)
	xdg := set_test_env("XDG_CACHE_HOME", cache_home)
	defer restore_test_env(xdg)
	disk := set_test_env("TERNSHIFT_NO_DISK_CACHE", "")
	defer restore_test_env(disk)

	first: Compute_Context
	if err := vk_init(&first); err != .None {
		fmt.printfln("skipping GPU test: %s", vk_error_string(err))
		return
	}
	testing.expect(t, !first.disk_cache_disabled)
	testing.expect_value(t, first.pipeline_cache_size, 0)
	cache_path := strings.clone(first.pipeline_cache_path)
	defer delete(cache_path)
	build_pipeline_once(t, &first, shader.words)
	testing.expect_value(t, first.pipelines_created, 1)
	vk_destroy(&first)

	testing.expect(t, os.exists(cache_path), "the first run must write the cache")
	written, written_ok := read_pipeline_cache_file(cache_path)
	if !testing.expect(t, written_ok, "the written cache must be readable") {
		return
	}
	defer delete(written)
	written_time, time_err := os.last_write_time_by_name(cache_path)
	testing.expectf(t, time_err == nil, "cache mtime: %v", time_err)

	second: Compute_Context
	if err := vk_init(&second); err != .None {
		testing.expectf(t, false, "reload cache: %s", vk_error_string(err))
		return
	}
	testing.expect_value(t, second.pipeline_cache_size, len(written))
	testing.expect_value(t, second.pipeline_cache_hash, fnv1a_64(written))
	build_pipeline_once(t, &second, shader.words)
	vk_destroy(&second)

	reloaded_time, _ := os.last_write_time_by_name(cache_path)
	testing.expect(t, reloaded_time == written_time, "an unchanged cache must not be rewritten")
	reread, reread_ok := read_pipeline_cache_file(cache_path)
	defer if reread_ok {
		delete(reread)
	}
	testing.expect(t, reread_ok && slice.equal(reread, written), "an unchanged cache must keep its bytes")
}

@(test)
disabled_disk_cache_writes_nothing :: proc(t: ^testing.T) {
	test_exclusive()
	shader, shader_ok := load_test_shader()
	if !shader_ok {
		return
	}
	defer destroy_shader(&shader)

	cache_home, home_ok := make_cache_home(t)
	if !home_ok {
		return
	}
	defer delete(cache_home)
	defer os.remove_all(cache_home)
	xdg := set_test_env("XDG_CACHE_HOME", cache_home)
	defer restore_test_env(xdg)
	disk := set_test_env("TERNSHIFT_NO_DISK_CACHE", "1")
	defer restore_test_env(disk)

	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping GPU test: %s", vk_error_string(err))
		return
	}
	testing.expect(t, ctx.disk_cache_disabled)
	testing.expect_value(t, len(ctx.pipeline_cache_path), 0)
	build_pipeline_once(t, &ctx, shader.words)
	vk_destroy(&ctx)

	ternshift_dir, dir_err := filepath.join({cache_home, "ternshift"}, context.temp_allocator)
	testing.expect(t, dir_err == nil, "join cache directory")
	testing.expect(t, !os.exists(ternshift_dir), "a disabled cache must not create files")
}

@(test)
corrupt_pipeline_cache_is_replaced_after_a_build :: proc(t: ^testing.T) {
	test_exclusive()
	shader, shader_ok := load_test_shader()
	if !shader_ok {
		return
	}
	defer destroy_shader(&shader)

	cache_home, home_ok := make_cache_home(t)
	if !home_ok {
		return
	}
	defer delete(cache_home)
	defer os.remove_all(cache_home)
	xdg := set_test_env("XDG_CACHE_HOME", cache_home)
	defer restore_test_env(xdg)
	disk := set_test_env("TERNSHIFT_NO_DISK_CACHE", "")
	defer restore_test_env(disk)

	probe: Compute_Context
	if err := vk_init(&probe); err != .None {
		fmt.printfln("skipping GPU test: %s", vk_error_string(err))
		return
	}
	cache_path := strings.clone(probe.pipeline_cache_path)
	defer delete(cache_path)
	vk_destroy(&probe)

	cache_dir := filepath.dir(cache_path)
	testing.expect(t, os.make_directory_all(cache_dir) == nil, "cache directory must be creatable")
	garbage: [256]u8
	for &value in garbage {
		value = 0x5a
	}
	testing.expect(t, os.write_entire_file(cache_path, garbage[:]) == nil, "write corrupt cache")

	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		testing.expectf(t, false, "init with corrupt cache: %s", vk_error_string(err))
		return
	}
	build_pipeline_once(t, &ctx, shader.words)
	vk_destroy(&ctx)

	repaired, repaired_ok := read_pipeline_cache_file(cache_path)
	defer if repaired_ok {
		delete(repaired)
	}
	testing.expect(t, repaired_ok && !slice.equal(repaired, garbage[:]), "a corrupt cache must be replaced by the driver's data")
}

// A Readback buffer is mapped, prefers cached host memory and round-trips bytes.
@(test)
readback_buffer_is_mapped_and_round_trips :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if init_err := vk_init(&ctx); init_err != .None {
		return
	}
	defer vk_destroy(&ctx)

	buffer, create_err := create_buffer(&ctx, 64, .Readback)
	testing.expect_value(t, create_err, Vk_Error.None)
	if create_err != .None {
		return
	}
	defer destroy_buffer(&ctx, &buffer)
	testing.expect(t, buffer.mapped != nil, "readback buffers must be mapped")
	testing.expect_value(t, buffer.kind, Buffer_Kind.Readback)

	payload: [16]u32
	for &value, index in payload {
		value = u32(index) + 3
	}
	testing.expect_value(t, upload_bytes(&ctx, &buffer, slice.to_bytes(payload[:])), Vk_Error.None)
	out: [16]u32
	testing.expect_value(t, download_bytes(&ctx, &buffer, slice.to_bytes(out[:])), Vk_Error.None)
	testing.expect_value(t, out, payload)
}

@(test)
gemv_plan_rounds_up_and_checks_limits :: proc(t: ^testing.T) {
	limits := [3]u32{65535, 65535, 65535}
	plan, err := gemv_plan_make(100, 8, 3, limits)
	testing.expect_value(t, err, Gemv_Plan_Error.None)
	testing.expect_value(t, plan.groups, [3]u32{13, 3, 1})

	plan, err = gemv_plan_make(128, 8, 1, limits)
	testing.expect_value(t, err, Gemv_Plan_Error.None)
	testing.expect_value(t, plan.groups[0], u32(16))

	_, err = gemv_plan_make(0, 8, 1, limits)
	testing.expect_value(t, err, Gemv_Plan_Error.Invalid_Shape)
	_, err = gemv_plan_make(8, 0, 1, limits)
	testing.expect_value(t, err, Gemv_Plan_Error.Invalid_Shape)
	_, err = gemv_plan_make(8, 8, 0, limits)
	testing.expect_value(t, err, Gemv_Plan_Error.Invalid_Shape)

	_, err = gemv_plan_make(65536, 1, 1, limits)
	testing.expect_value(t, err, Gemv_Plan_Error.Grid_Exceeds_Limit)
	_, err = gemv_plan_make(8, 1, 65536, limits)
	testing.expect_value(t, err, Gemv_Plan_Error.Grid_Exceeds_Limit)
	_, err = gemv_plan_make(max(u32), 1, 1, limits)
	testing.expect_value(t, err, Gemv_Plan_Error.Grid_Exceeds_Limit)
	plan, err = gemv_plan_make(max(u32), 2, 1, {max(u32), 1, 1})
	testing.expect_value(t, err, Gemv_Plan_Error.None)
	testing.expect_value(t, plan.groups[0], u32(1 << 31))
}

@(test)
buffer_range_resolution_is_validated :: proc(t: ^testing.T) {
	buffer := Buffer {
		handle = 1,
		size   = 1024,
	}
	size, err := resolve_buffer_range({buffer = &buffer}, {})
	testing.expect_value(t, err, Vk_Error.None)
	testing.expect_value(t, size, u64(1024))

	caps := Device_Caps{max_storage_buffer_range = 4096, min_storage_buffer_offset_alignment = 256}
	size, err = resolve_buffer_range({buffer = &buffer, offset = 256}, caps)
	testing.expect_value(t, err, Vk_Error.None)
	testing.expect_value(t, size, u64(768))

	caps.max_storage_buffer_range = 128
	size, err = resolve_buffer_range({buffer = &buffer, offset = 256, size = 128}, caps)
	testing.expect_value(t, err, Vk_Error.None)
	testing.expect_value(t, size, u64(128))

	_, err = resolve_buffer_range({buffer = &buffer, offset = 8, size = 128}, caps)
	testing.expect_value(t, err, Vk_Error.Misaligned_Buffer_Offset)
	_, err = resolve_buffer_range({buffer = &buffer}, caps)
	testing.expect_value(t, err, Vk_Error.Buffer_Too_Small)
	_, err = resolve_buffer_range({buffer = &buffer, offset = 1024}, {})
	testing.expect_value(t, err, Vk_Error.Buffer_Too_Small)
	_, err = resolve_buffer_range({buffer = &buffer, offset = 512, size = 1024}, {})
	testing.expect_value(t, err, Vk_Error.Buffer_Too_Small)
	_, err = resolve_buffer_range({buffer = nil}, {})
	testing.expect_value(t, err, Vk_Error.Invalid_Buffer_Size)
}

@(test)
descriptor_arena_binds_and_resets_on_gpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	shader, shader_err := load_shader("vec_add.spv")
	if shader_err != .None {
		fmt.printfln("skipping GPU test: %s; run `mise run shaders` first", vk_error_string(shader_err))
		return
	}
	defer destroy_shader(&shader)
	pipeline, pipeline_err := create_compute_pipeline(&ctx, shader.words, 3, 4)
	if !testing.expect_value(t, pipeline_err, Vk_Error.None) {
		return
	}
	defer destroy_compute_pipeline(&ctx, &pipeline)

	arena, arena_err := descriptor_arena_create(&ctx, 2, 6)
	if !testing.expect_value(t, arena_err, Vk_Error.None) {
		return
	}
	defer descriptor_arena_destroy(&ctx, &arena)

	buffers: [3]Buffer
	pointers: [3]^Buffer
	for &buffer, index in buffers {
		err: Vk_Error
		buffer, err = create_buffer(&ctx, 256, .Device_Local)
		if !testing.expect_value(t, err, Vk_Error.None) {
			return
		}
		pointers[index] = &buffer
	}
	defer for &buffer in buffers {
		destroy_buffer(&ctx, &buffer)
	}

	_, bind_err := descriptor_arena_bind(&ctx, &arena, &pipeline, pointers[:2])
	testing.expect_value(t, bind_err, Vk_Error.Invalid_Binding_Count)

	for _ in 0 ..< 2 {
		_, bind_err = descriptor_arena_bind(&ctx, &arena, &pipeline, pointers[:])
		testing.expect_value(t, bind_err, Vk_Error.None)
	}
	_, bind_err = descriptor_arena_bind(&ctx, &arena, &pipeline, pointers[:])
	testing.expect_value(t, bind_err, Vk_Error.Descriptor_Set_Allocate_Failed)

	testing.expect_value(t, descriptor_arena_reset(&ctx, &arena), Vk_Error.None)
	testing.expect_value(t, arena.sets_used, u32(0))
	_, bind_err = descriptor_arena_bind(&ctx, &arena, &pipeline, pointers[:])
	testing.expect_value(t, bind_err, Vk_Error.None)
}

// A buffer-scoped barrier must publish the named buffers exactly like the
// global one: dispatch into C, scoped-barrier on C, then dispatch C+C into C.
@(test)
scoped_compute_barrier_publishes_named_buffers :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	shader, shader_err := load_shader("vec_add.spv")
	if shader_err != .None {
		fmt.printfln("skipping GPU test: %s; run `mise run shaders` first", vk_error_string(shader_err))
		return
	}
	defer destroy_shader(&shader)
	pipeline, pipeline_err := create_compute_pipeline(&ctx, shader.words, 3, 4)
	if !testing.expect_value(t, pipeline_err, Vk_Error.None) {
		return
	}
	defer destroy_compute_pipeline(&ctx, &pipeline)
	if !pipeline.push_descriptors {
		fmt.println("skipping scoped barrier test: push descriptors unavailable")
		return
	}

	buffers: [3]Buffer
	for &buffer in buffers {
		buffer_err: Vk_Error
		buffer, buffer_err = create_buffer(&ctx, 256, .Device_Local)
		if !testing.expect_value(t, buffer_err, Vk_Error.None) {
			return
		}
	}
	defer for &buffer in buffers {
		destroy_buffer(&ctx, &buffer)
	}
	ones := [64]f32{}
	for &value in ones {
		value = 1
	}
	for &buf in buffers[:2] {
		if err := upload_bytes(&ctx, &buf, slice.to_bytes(ones[:])); err != .None {
			testing.expectf(t, false, "upload: %s", vk_error_string(err))
			return
		}
	}
	zeros := [64]f32{}
	if err := upload_bytes(&ctx, &buffers[2], slice.to_bytes(zeros[:])); err != .None {
		testing.expectf(t, false, "upload: %s", vk_error_string(err))
		return
	}

	command, command_err := cmd_begin(&ctx)
	if !testing.expect_value(t, command_err, Vk_Error.None) {
		return
	}
	defer cmd_cancel(&command)
	count := u32(64)
	cmd_bind_pipeline(&command, &pipeline)
	ranges := [3]Buffer_Range{{buffer = &buffers[0]}, {buffer = &buffers[1]}, {buffer = &buffers[2]}}
	if err := cmd_push_descriptor_ranges(&command, &pipeline, ranges[:]); err != .None {
		testing.expectf(t, false, "push descriptors: %s", vk_error_string(err))
		return
	}
	cmd_push_constants(&command, &pipeline, &count, size_of(count))
	cmd_dispatch(&command, 1)
	cmd_barrier_compute_buffers(&command, {&buffers[2]})
	ranges = {{buffer = &buffers[2]}, {buffer = &buffers[2]}, {buffer = &buffers[2]}}
	if err := cmd_push_descriptor_ranges(&command, &pipeline, ranges[:]); err != .None {
		testing.expectf(t, false, "push descriptors: %s", vk_error_string(err))
		return
	}
	cmd_push_constants(&command, &pipeline, &count, size_of(count))
	cmd_dispatch(&command, 1)
	if err := cmd_end_and_submit(&command); err != .None {
		testing.expectf(t, false, "submit: %s", vk_error_string(err))
		return
	}
	result: [64]f32
	if err := download_bytes(&ctx, &buffers[2], slice.to_bytes(result[:])); err != .None {
		testing.expectf(t, false, "download: %s", vk_error_string(err))
		return
	}
	for value in result {
		if value != 4 {
			testing.expectf(t, false, "scoped barrier chain: got %v, want 4", value)
			return
		}
	}
}

@(test)
intern_name_outlives_its_source :: proc(t: ^testing.T) {
	buffer := [8]u8{0 = 'a', 1 = 'b', 2 = 'c'}
	first := intern_name(string(buffer[:3]))
	again := intern_name("abc")
	buffer[0] = 'x'
	testing.expect_value(t, first, "abc")
	testing.expect(t, raw_data(first) == raw_data(again))
}
