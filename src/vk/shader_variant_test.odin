package vk

import "core:os"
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
		subgroup_supported_operations = {.BASIC, .ARITHMETIC},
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
		subgroup_operations = {.BASIC, .ARITHMETIC},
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
