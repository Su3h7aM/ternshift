package vk

import "core:os"
import "core:testing"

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
shader_device_rejects_disabled_capabilities :: proc(t: ^testing.T) {
	caps: Device_Caps
	for capability in ([?]u32{9, 10, 11, 12, 22, 39, 4466, 5584, 5612, 5629, 6019, 6024, 6029, 6033, 6912}) {
		words := spirv_words({{17, 1}, {17, capability}})
		testing.expectf(t, !shader_device_supported(&caps, shader_properties(words[:])), "capability %d", capability)
	}
	caps.shader_int8 = true
	caps.shader_float16 = true
	caps.shader_integer_dot_product = true
	caps.shader_signed_zero_inf_nan_preserve_float32 = true
	enabled := spirv_words({{17, 1}, {17, 9}, {17, 39}, {17, 6018}, {17, 6019}, {17, 4466}, {16, 1, 4461, 32}})
	testing.expect(t, shader_device_supported(&caps, shader_properties(enabled[:])))
	enabled[len(enabled) - 1] = 16
	testing.expect(t, !shader_device_supported(&caps, shader_properties(enabled[:])))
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
		shader_subgroup_rotate = true,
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
