package vk

import "core:os"
import "core:slice"
import "core:testing"
import "vendor:vulkan"

@(test)
runtime_shader_specializes_one_recipe_per_width :: proc(t: ^testing.T) {
	when !RUNTIME_SHADERS {
		return
	}
	home, ok := make_cache_home(t)
	if !ok {
		return
	}
	defer delete(home)
	defer os.remove_all(home)
	ctx := Compute_Context{pipeline_cache_path = shader_path_for(home, "pipeline.bin")}
	ctx.caps = {
		subgroup_size_control = true,
		compute_full_subgroups = true,
		subgroup_supported_stages = {.COMPUTE},
		subgroup_supported_operations = {.BASIC, .ARITHMETIC, .SHUFFLE},
		required_subgroup_size_stages = {.COMPUTE},
		min_subgroup_size = 8,
		max_compute_workgroup_subgroups = 8,
		max_compute_workgroup_invocations = 256,
		max_compute_workgroup_size = {256, 256, 64},
		max_compute_shared_memory_size = INFERENCE_MIN_SHARED_MEMORY,
		variable_pointers_storage_buffer = true,
	}
	recipe, recipe_err := shader_recipe("gemv_q4_k.spv")
	if !testing.expect_value(t, recipe_err, Vk_Error.None) {
		return
	}
	for item, index in ([?]struct {size: u32, width, name: string}{
		{32, "W32", "gemv_q4_k_subgroup.spv"},
		{16, "W16", "gemv_q4_k_subgroup.spv"},
		{64, "W64", "gemv_q4_k.spv"},
		{8, "Runtime", "gemv_q4_k_subgroup.spv"},
		{0, "", "gemv_q4_k_portable.spv"},
	}) {
		ctx.caps.max_subgroup_size = item.size
		ctx.caps.compute_full_subgroups = item.size != 0
		variant, width, err := runtime_shader_variant(&ctx.caps, recipe.body)
		testing.expect_value(t, err, Vk_Error.None)
		testing.expect_value(t, width, item.width)
		testing.expect_value(t, variant_name("gemv_q4_k.spv", variant), item.name)
		shader, load_err := load_shader("gemv_q4_k.spv", ctx = &ctx)
		defer destroy_shader(&shader)
		testing.expect_value(t, load_err, Vk_Error.None)
		testing.expect_value(t, shader.required_subgroup, item.size)
		testing.expect_value(t, shader.full_subgroups, item.size != 0)
		entries, glob_err := os.glob(shader_path_for(home, "shaders/*.bin"), context.temp_allocator)
		testing.expect(t, glob_err == nil)
		testing.expect_value(t, len(entries), index + 1)
	}
}

@(test)
shader_variant_uses_supported_subgroup_width :: proc(t: ^testing.T) {
	ops := vulkan.SubgroupFeatureFlags{.BASIC, .ARITHMETIC}
	shader := Shader_Properties{workgroup_x = 64, subgroup_operations = ops}
	caps := Device_Caps{
		subgroup_size = 64,
		subgroup_supported_stages = {.COMPUTE},
		subgroup_supported_operations = ops,
		max_compute_workgroup_invocations = 256,
		max_compute_workgroup_size = {256, 256, 64},
		max_compute_shared_memory_size = 32 * 1024,
	}
	testing.expect_value(t, choose_shader_variant(&caps, "lfm3_rms_norm.spv", shader),
		Shader_Variant{portable = true})

	caps.subgroup_size_control = true
	caps.compute_full_subgroups = true
	caps.min_subgroup_size = 64
	caps.max_subgroup_size = 64
	testing.expect_value(t, choose_shader_variant(&caps, "lfm3_rms_norm.spv", shader),
		Shader_Variant{full_subgroups = true})

	caps.subgroup_size = 32
	testing.expect_value(t, choose_shader_variant(&caps, "lfm3_rms_norm.spv", shader),
		Shader_Variant{portable = true})
	caps.required_subgroup_size_stages = {.COMPUTE}
	caps.min_subgroup_size = 32
	caps.max_subgroup_size = 64
	caps.max_compute_workgroup_subgroups = 4
	testing.expect_value(t, choose_shader_variant(&caps, "lfm3_rms_norm.spv", shader),
		Shader_Variant{required_subgroup = 64, full_subgroups = true})

	shader.workgroup_x = 512
	testing.expect_value(t, choose_shader_variant(&caps, "lfm3_fused_res_norm.spv", shader),
		Shader_Variant{portable = true})
	caps.max_compute_workgroup_size[0] = 128
	testing.expect_value(t, choose_shader_variant(&caps, "lfm3_fused_res_norm.spv", shader),
		Shader_Variant{portable = true})

	shader.workgroup_x = 64
	caps.subgroup_supported_operations = {.BASIC}
	testing.expect_value(t, choose_shader_variant(&caps, "lfm3_rms_norm.spv", shader),
		Shader_Variant{portable = true})

	caps.subgroup_supported_operations = {.BASIC, .ARITHMETIC, .SHUFFLE}
	caps.max_subgroup_size = 32
	caps.compute_full_subgroups = true
	testing.expect_value(t, choose_shader_variant(&caps, "lfm3_rms_norm.spv", shader),
		Shader_Variant{portable = true, native_reductions = true, full_subgroups = true, required_subgroup = 32})
	caps.compute_full_subgroups = false
	testing.expect_value(t, choose_shader_variant(&caps, "lfm3_rms_norm.spv", shader),
		Shader_Variant{portable = true})
}

@(test)
shader_variant_checks_shared_memory_and_descriptor_range :: proc(t: ^testing.T) {
	caps := Device_Caps{
		subgroup_size = 64,
		subgroup_supported_stages = {.COMPUTE},
		subgroup_supported_operations = {.BASIC, .ARITHMETIC, .SHUFFLE, .CLUSTERED},
		subgroup_size_control = true,
		compute_full_subgroups = true,
		required_subgroup_size_stages = {.COMPUTE},
		min_subgroup_size = 64,
		max_subgroup_size = 64,
		max_compute_workgroup_subgroups = 8,
		max_compute_workgroup_invocations = 512,
		max_compute_workgroup_size = {512, 512, 64},
		max_compute_shared_memory_size = 32 * 1024,
		max_per_stage_storage_buffers = 16,
		max_descriptor_set_storage_buffers = 16,
		max_storage_buffer_range = 128 * 1024 * 1024,
	}
	shader := Shader_Properties{
		workgroup_x         = 128,
		subgroup_operations = {.BASIC, .ARITHMETIC, .SHUFFLE, .CLUSTERED},
		shared_memory_bytes = 36_608,
	}
	testing.expect(t, choose_shader_variant(&caps, "attn_gqa_prefill.spv", shader).portable)
	caps.max_compute_shared_memory_size = 48 * 1024
	testing.expect(t, !choose_shader_variant(&caps, "attn_gqa_prefill.spv", shader).portable)
	testing.expect_value(t, inference_device_issue(&caps), "")
	testing.expect(t, inference_device_issue(&caps, 256 * 1024 * 1024) != "")
	caps.max_per_stage_storage_buffers = 15
	testing.expect(t, inference_device_issue(&caps) != "")

	// Verify SPIR-V reflection extracts real workgroup_x and shared_memory_bytes from compiled Bento .spv.
	if spv, err := load_shader("attn_gqa_prefill.spv"); err == .None {
		defer destroy_shader(&spv)
		props := shader_properties(spv.words)
		testing.expect_value(t, props.workgroup_x, u32(512))
		testing.expect(t, props.shared_memory_bytes > 32 * 1024 && props.shared_memory_bytes <= 48 * 1024)
	}
}

@(test)
load_shader_denies_shared_memory_below_reflected_boundary :: proc(t: ^testing.T) {
	portable, err := load_shader("attn_gqa_prefill_values_portable.spv")
	if !testing.expect_value(t, err, Vk_Error.None) {
		return
	}
	defer destroy_shader(&portable)
	required := shader_properties(portable.words).shared_memory_bytes
	if !testing.expect(t, required > INFERENCE_MIN_SHARED_MEMORY) {
		return
	}

	ctx: Compute_Context
	ctx.caps.max_compute_workgroup_invocations = 512
	ctx.caps.max_compute_workgroup_size = {512, 512, 64}
	ctx.caps.max_compute_shared_memory_size = required
	ctx.caps.variable_pointers_storage_buffer = true
	at_boundary, boundary_err := load_shader("attn_gqa_prefill_values.spv", ctx = &ctx)
	defer destroy_shader(&at_boundary)
	testing.expect_value(t, boundary_err, Vk_Error.None)
	testing.expect_value(t, shader_properties(at_boundary.words).shared_memory_bytes, required)

	ctx.caps.max_compute_shared_memory_size = required - 1
	denied, denied_err := load_shader("attn_gqa_prefill_values.spv", ctx = &ctx)
	defer destroy_shader(&denied)
	testing.expect_value(t, denied_err, Vk_Error.Device_Unsupported)
	testing.expect(t, denied.bytes == nil && denied.words == nil)
}

@(test)
gdn_fallbacks_fit_minimum_shared_memory :: proc(t: ^testing.T) {
	for name in ([]string{
		"gdn_verify_portable.spv", "gdn_verify_subgroup.spv",
		"gdn_reference_portable.spv", "gdn_reference_subgroup.spv",
	}) {
		shader, err := load_shader(name)
		if !testing.expectf(t, err == .None, "%s: %s", name, vk_error_string(err)) {
			continue
		}
		defer destroy_shader(&shader)
		shared := shader_properties(shader.words).shared_memory_bytes
		testing.expectf(t, shared > 0 && shared <= INFERENCE_MIN_SHARED_MEMORY, "%s uses %d shared bytes", name, shared)
	}
}

@(test)
memory_type_ranking_prefers_properties_and_fits_allocation :: proc(t: ^testing.T) {
	memory := vulkan.PhysicalDeviceMemoryProperties{
		memoryTypeCount = 5,
		memoryHeapCount = 3,
	}
	memory.memoryHeaps[0] = {size = 8192, flags = {.DEVICE_LOCAL}}
	memory.memoryHeaps[1] = {size = 4096}
	memory.memoryHeaps[2] = {size = 256, flags = {.DEVICE_LOCAL}}
	memory.memoryTypes[0] = {heapIndex = 2, propertyFlags = {.DEVICE_LOCAL, .HOST_VISIBLE, .HOST_COHERENT}}
	memory.memoryTypes[1] = {heapIndex = 1, propertyFlags = {.HOST_VISIBLE, .HOST_COHERENT}}
	memory.memoryTypes[2] = {heapIndex = 0, propertyFlags = {.DEVICE_LOCAL}}
	memory.memoryTypes[3] = {heapIndex = 1, propertyFlags = {.HOST_VISIBLE, .HOST_COHERENT, .HOST_CACHED}}
	memory.memoryTypes[4] = memory.memoryTypes[0]

	testing.expect_value(t, select_memory_type(&memory, 0b11111, 64, .Device_Local) or_else 99, u32(2))
	testing.expect_value(t, select_memory_type(&memory, 0b11111, 64, .Device_Mapped) or_else 99, u32(0))
	testing.expect_value(t, select_memory_type(&memory, 0b11111, 512, .Device_Mapped) or_else 99, u32(1))
	testing.expect_value(t, select_memory_type(&memory, 0b00100, 64, .Device_Mapped) or_else 99, u32(99))
	testing.expect_value(t, select_memory_type(&memory, 0b11111, 64, .Host_Visible) or_else 99, u32(1))
	testing.expect_value(t, select_memory_type(&memory, 0b00001, 64, .Host_Visible) or_else 99, u32(0))
	testing.expect_value(t, select_memory_type(&memory, 0b11111, 512, .Host_Visible) or_else 99, u32(1))
	testing.expect_value(t, select_memory_type(&memory, 0b11111, 64, .Staging) or_else 99, u32(1))
	testing.expect_value(t, select_memory_type(&memory, 0b11111, 64, .Staging_GTT) or_else 99, u32(1))
	testing.expect_value(t, select_memory_type(&memory, 0b00001, 64, .Staging_GTT) or_else 99, u32(99))
	testing.expect_value(t, select_memory_type(&memory, 0b11111, 64, .Readback) or_else 99, u32(3))
	testing.expect_value(t, select_memory_type(&memory, 0b10111, 64, .Readback) or_else 99, u32(1))
	testing.expect_value(t, device_local_host_visible_bytes(&memory), u64(256))
}

@(test)
timestamp_delta_handles_queue_counter_wrap :: proc(t: ^testing.T) {
	testing.expect_value(t, timestamp_delta(249, 4, 8), u64(11))
	testing.expect_value(t, timestamp_delta(0xffff_ffff_ffff_fffe, 1, 64), u64(3))
	testing.expect_value(t, timestamp_delta(249, 4, 0), u64(0))
}

@(private = "file")
spirv_words :: proc(instructions: [][]u32) -> [dynamic]u32 {
	words := make([dynamic]u32, 0, 64, context.temp_allocator)
	append(&words, 0x07230203, 0x00010500, 0, 16, 0)
	for inst in instructions {
		append(&words, inst[0] | u32(len(inst)) << 16)
		append(&words, ..inst[1:])
	}
	return words
}

@(test)
shader_variant_local_size_literal :: proc(t: ^testing.T) {
	// OpExecutionMode %1 LocalSize 128 2 1
	words := spirv_words({{16, 1, 17, 128, 2, 1}})
	props := shader_properties(words[:])
	testing.expect_value(t, props.local_size, [3]u32{128, 2, 1})
	testing.expect_value(t, props.workgroup_x, u32(128))
	testing.expect(t, !props.has_spec_local_size)
	testing.expect_value(t, resolved_local_size(props, {{spec_id = 0, value = 9}}), [3]u32{128, 2, 1})
}

@(test)
shader_variant_spec_constants :: proc(t: ^testing.T) {
	// ids: 2 = u32, 3 = bool, 4 = spec 5 (default 77), 5 = true spec 6, 6 = false spec 7, 7 = undecorated
	words := spirv_words({
		{71, 4, 1, 5}, {71, 5, 1, 6}, {71, 6, 1, 7},
		{21, 2, 32, 0}, {20, 3},
		{50, 2, 4, 77}, {48, 3, 5}, {49, 3, 6}, {50, 2, 7, 5},
	})
	props := shader_properties(words[:])
	testing.expect_value(t, props.spec_constant_count, u32(3))
	testing.expect_value(t, props.spec_constants[0], Spec_Constant{id = 4, spec_id = 5, default = 77})
	testing.expect_value(t, props.spec_constants[1], Spec_Constant{id = 5, spec_id = 6, default = 1, is_boolean = true})
	testing.expect_value(t, props.spec_constants[2], Spec_Constant{id = 6, spec_id = 7, default = 0, is_boolean = true})
}

@(test)
shader_variant_local_size_id :: proc(t: ^testing.T) {
	// X = spec 3 (default 64), Y = spec 7 (default 2), Z = plain constant 1.
	words := spirv_words({
		{331, 1, 38, 4, 5, 6},
		{71, 4, 1, 3}, {71, 5, 1, 7},
		{21, 2, 32, 0},
		{50, 2, 4, 64}, {50, 2, 5, 2}, {43, 2, 6, 1},
	})
	props := shader_properties(words[:])
	testing.expect(t, props.has_spec_local_size)
	testing.expect_value(t, props.local_size, [3]u32{64, 2, 1})
	testing.expect_value(t, props.workgroup_x, u32(64))
	testing.expect_value(t, props.local_size_spec_ids, [3]u32{3, 7, NO_SPEC_ID})
	testing.expect_value(t, resolved_local_size(props), [3]u32{64, 2, 1})
	overrides := []Spec_Override{{spec_id = 3, value = 256}, {spec_id = 99, value = 5}}
	testing.expect_value(t, resolved_local_size(props, overrides), [3]u32{256, 2, 1})
}

@(test)
shader_variant_enforces_prefill_min_width_and_clustered :: proc(t: ^testing.T) {
	base_ops := vulkan.SubgroupFeatureFlags{.BASIC, .ARITHMETIC, .SHUFFLE}
	full_ops := base_ops + {.CLUSTERED}
	caps := Device_Caps{
		subgroup_size_control = true,
		compute_full_subgroups = true,
		subgroup_supported_stages = {.COMPUTE},
		subgroup_supported_operations = base_ops,
		required_subgroup_size_stages = {.COMPUTE},
		max_compute_workgroup_subgroups = 64,
		max_compute_workgroup_invocations = 512,
		max_compute_workgroup_size = {512, 512, 64},
		max_compute_shared_memory_size = 64 * 1024,
	}
	prefill_props := Shader_Properties{
		entry = "prefill",
		workgroup_x = 512,
		local_size = {512, 1, 1},
		subgroup_operations = base_ops,
		shared_memory_bytes = 48 * 1024,
	}
	// Wave16 and Wave8 must never select _subgroup.spv for 32-lane prefill shuffles.
	for size in ([2]u32{16, 8}) {
		caps.min_subgroup_size = size
		caps.max_subgroup_size = size
		caps.subgroup_size = size
		caps.subgroup_supported_operations = full_ops
		testing.expect_value(t, choose_shader_variant(&caps, "attn_gqa_prefill.spv", prefill_props),
			Shader_Variant{portable = true})
		testing.expect_value(t, choose_shader_variant(&caps, "attn_gqa_prefill_subgroup.spv", prefill_props),
			Shader_Variant{portable = true})
		recipe := "--workgroup-x=512\n--entry=prefill\n--feature=subgroups::SubgroupSpec.Mode=Native\n"
		variant, width, err := runtime_shader_variant(&caps, recipe)
		testing.expect_value(t, err, Vk_Error.None)
		testing.expect_value(t, variant, Shader_Variant{portable = true})
		testing.expect_value(t, width, "")
	}

	// Wave32 uses _subgroup.spv (W32).
	caps.min_subgroup_size = 32
	caps.max_subgroup_size = 32
	caps.subgroup_size = 32
	caps.subgroup_supported_operations = base_ops
	testing.expect_value(t, choose_shader_variant(&caps, "attn_gqa_prefill.spv", prefill_props),
		Shader_Variant{portable = true, native_reductions = true, full_subgroups = true, required_subgroup = 32})
	{
		recipe := "--workgroup-x=512\n--entry=prefill\n--feature=subgroups::SubgroupSpec.Mode=Native\n"
		variant, width, err := runtime_shader_variant(&caps, recipe)
		testing.expect_value(t, err, Vk_Error.None)
		testing.expect_value(t, variant,
			Shader_Variant{portable = true, native_reductions = true, full_subgroups = true, required_subgroup = 32})
		testing.expect_value(t, width, "W32")
	}

	// Wave64 without .CLUSTERED falls back from native to subgroup W64 for both prefill and split_decode.
	caps.min_subgroup_size = 64
	caps.max_subgroup_size = 64
	caps.subgroup_size = 64
	caps.subgroup_supported_operations = base_ops
	testing.expect_value(t, choose_shader_variant(&caps, "attn_gqa_prefill.spv", prefill_props),
		Shader_Variant{portable = true, native_reductions = true, full_subgroups = true, required_subgroup = 64})
	split_props := Shader_Properties{
		entry = "split_decode",
		workgroup_x = 64,
		local_size = {64, 1, 1},
		subgroup_operations = base_ops,
	}
	testing.expect_value(t, choose_shader_variant(&caps, "attn_gqa_split.spv", split_props),
		Shader_Variant{portable = true, native_reductions = true, full_subgroups = true, required_subgroup = 64})
	for recipe in ([2]string{
		"--workgroup-x=512\n--entry=prefill\n--feature=subgroups::SubgroupSpec.Mode=Native\n",
		"--workgroup-x=64\n--entry=split_decode\n--feature=subgroups::SubgroupSpec.Mode=Native\n",
	}) {
		variant, width, err := runtime_shader_variant(&caps, recipe)
		testing.expect_value(t, err, Vk_Error.None)
		testing.expect_value(t, variant,
			Shader_Variant{portable = true, native_reductions = true, full_subgroups = true, required_subgroup = 64})
		testing.expect_value(t, width, "W64")
	}

	// Wave64 with .CLUSTERED selects native W64.
	caps.subgroup_supported_operations = full_ops
	testing.expect_value(t, choose_shader_variant(&caps, "attn_gqa_prefill.spv", prefill_props),
		Shader_Variant{required_subgroup = 64, full_subgroups = true})
	testing.expect_value(t, choose_shader_variant(&caps, "attn_gqa_split.spv", split_props),
		Shader_Variant{required_subgroup = 64, full_subgroups = true})
	for recipe in ([2]string{
		"--workgroup-x=512\n--entry=prefill\n--feature=subgroups::SubgroupSpec.Mode=Native\n",
		"--workgroup-x=64\n--entry=split_decode\n--feature=subgroups::SubgroupSpec.Mode=Native\n",
	}) {
		variant, width, err := runtime_shader_variant(&caps, recipe)
		testing.expect_value(t, err, Vk_Error.None)
		testing.expect_value(t, variant, Shader_Variant{required_subgroup = 64, full_subgroups = true})
		testing.expect_value(t, width, "W64")
	}
}

@(test)
shader_device_supported_checks_limits_and_variable_pointers :: proc(t: ^testing.T) {
	// Parse VariablePointersStorageBuffer (4441), VariablePointers (4442),
	// GroupNonUniformPartitioned (5297), GroupNonUniformRotate (6026), and LocalSize.
	words := spirv_words({
		{17, 4441},
		{17, 4442},
		{17, 5297},
		{17, 6026},
		{16, 1, 17, 128, 4, 2},
	})
	props := shader_properties(words[:])
	testing.expect(t, props.variable_pointers_storage_buffer)
	testing.expect(t, props.variable_pointers)
	testing.expect(t, .PARTITIONED_EXT in props.subgroup_operations)
	testing.expect(t, .ROTATE in props.subgroup_operations)
	testing.expect_value(t, props.local_size, [3]u32{128, 4, 2})

	caps := Device_Caps{
		subgroup_supported_stages = {.COMPUTE},
		subgroup_supported_operations = {.PARTITIONED_EXT, .ROTATE},
		max_compute_workgroup_invocations = 1024,
		max_compute_workgroup_size = {256, 4, 2},
		max_compute_shared_memory_size = 16 * 1024,
		variable_pointers_storage_buffer = true,
		variable_pointers = true,
	}
	testing.expect(t, shader_device_supported(&caps, props))

	// Reject missing VariablePointersStorageBuffer or VariablePointers.
	caps.variable_pointers_storage_buffer = false
	testing.expect(t, !shader_device_supported(&caps, props))
	caps.variable_pointers_storage_buffer = true
	caps.variable_pointers = false
	testing.expect(t, !shader_device_supported(&caps, props))
	caps.variable_pointers = true

	// Reject Y/Z dimension or total invocations exceeding device limits.
	caps.max_compute_workgroup_size = {256, 3, 2}
	testing.expect(t, !shader_device_supported(&caps, props))
	caps.max_compute_workgroup_size = {256, 4, 2}
	caps.max_compute_workgroup_invocations = 512
	testing.expect(t, !shader_device_supported(&caps, props))
	caps.max_compute_workgroup_invocations = 1024

	// Reject LDS exceeding maxComputeSharedMemorySize.
	props.shared_memory_bytes = 16 * 1024 + 4
	testing.expect(t, !shader_device_supported(&caps, props))
	props.shared_memory_bytes = 16 * 1024
	testing.expect(t, shader_device_supported(&caps, props))

	// Verify choose_shader_variant rejects native shader requiring VariablePointersStorageBuffer when disabled.
	vp_props := Shader_Properties{
		workgroup_x = 64,
		local_size = {64, 1, 1},
		subgroup_operations = {.BASIC, .ARITHMETIC, .SHUFFLE},
		variable_pointers_storage_buffer = true,
	}
	vp_caps := Device_Caps{
		subgroup_size = 64,
		subgroup_size_control = true,
		compute_full_subgroups = true,
		subgroup_supported_stages = {.COMPUTE},
		subgroup_supported_operations = {.BASIC, .ARITHMETIC, .SHUFFLE},
		required_subgroup_size_stages = {.COMPUTE},
		min_subgroup_size = 64,
		max_subgroup_size = 64,
		max_compute_workgroup_subgroups = 8,
		max_compute_workgroup_invocations = 256,
		max_compute_workgroup_size = {256, 256, 64},
		max_compute_shared_memory_size = 32 * 1024,
	}
	testing.expect(t, choose_shader_variant(&vp_caps, "test_kernel.spv", vp_props).portable)
	vp_caps.variable_pointers_storage_buffer = true
	testing.expect(t, !choose_shader_variant(&vp_caps, "test_kernel.spv", vp_props).portable)
}

@(test)
load_shader_validates_precompiled_fallback_and_retries_portable :: proc(t: ^testing.T) {
	test_exclusive()
	home, ok := make_cache_home(t)
	if !ok {
		return
	}
	defer delete(home)
	defer os.remove_all(home)

	write_spv :: proc(t: ^testing.T, dir, name: string, words: []u32) -> bool {
		err := os.write_entire_file(shader_path_for(dir, name), slice.to_bytes(words))
		return testing.expectf(t, err == nil, "write %s failed", name)
	}
	// OpEntryPoint GLCompute %1 "prefill" (name packed as u32 little-endian: "pref", "ill\0")
	entry_inst :: [5]u32{15, 5, 1, 0x66657270, 0x006c6c69}
	// Native uses Clustered + VariablePointersStorageBuffer; subgroup uses VariablePointersStorageBuffer; portable is clean.
	native := spirv_words({
		{17, 61}, {17, 63}, {17, 65}, {17, 67}, {17, 4441},
		{entry_inst[0], entry_inst[1], entry_inst[2], entry_inst[3], entry_inst[4]},
		{16, 1, 17, 64, 1, 1},
	})
	subgroup := spirv_words({
		{17, 61}, {17, 63}, {17, 65}, {17, 4441},
		{entry_inst[0], entry_inst[1], entry_inst[2], entry_inst[3], entry_inst[4]},
		{16, 1, 17, 64, 1, 1},
	})
	portable := spirv_words({
		{entry_inst[0], entry_inst[1], entry_inst[2], entry_inst[3], entry_inst[4]},
		{16, 1, 17, 64, 1, 1},
	})
	if !write_spv(t, home, "attn_gqa_prefill.spv", native[:]) ||
	   !write_spv(t, home, "attn_gqa_prefill_subgroup.spv", subgroup[:]) ||
	   !write_spv(t, home, "attn_gqa_prefill_portable.spv", portable[:]) {
		return
	}

	prev, had_prev := os.lookup_env("TERNSHIFT_SHADER_DIR", context.temp_allocator)
	os.set_env("TERNSHIFT_SHADER_DIR", home)
	defer {
		if had_prev {
			os.set_env("TERNSHIFT_SHADER_DIR", prev)
		} else {
			os.unset_env("TERNSHIFT_SHADER_DIR")
		}
	}

	ctx: Compute_Context
	ctx.caps = {
		subgroup_size = 64,
		subgroup_size_control = true,
		compute_full_subgroups = true,
		subgroup_supported_stages = {.COMPUTE},
		subgroup_supported_operations = {.BASIC, .ARITHMETIC, .SHUFFLE},
		required_subgroup_size_stages = {.COMPUTE},
		min_subgroup_size = 64,
		max_subgroup_size = 64,
		max_compute_workgroup_subgroups = 8,
		max_compute_workgroup_invocations = 256,
		max_compute_workgroup_size = {256, 256, 64},
		max_compute_shared_memory_size = 32 * 1024,
	}
	// Subgroup binary requires VariablePointersStorageBuffer (unsupported), so load_shader retries portable.
	loaded, err := load_shader("attn_gqa_prefill.spv", ctx = &ctx)
	defer destroy_shader(&loaded)
	testing.expect_value(t, err, Vk_Error.None)
	testing.expect(t, !loaded.full_subgroups)
	testing.expect_value(t, loaded.required_subgroup, u32(0))
	testing.expect(t, loaded.properties.subgroup_operations == {})

	// If portable itself exceeds workgroup size limit, load_shader returns Device_Unsupported.
	ctx.caps.max_compute_workgroup_size = {32, 32, 32}
	denied, denied_err := load_shader("attn_gqa_prefill.spv", ctx = &ctx)
	defer destroy_shader(&denied)
	testing.expect_value(t, denied_err, Vk_Error.Device_Unsupported)
}
