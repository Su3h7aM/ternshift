package vk

import "core:testing"
import "vendor:vulkan"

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
