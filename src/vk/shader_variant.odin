package vk

import "core:fmt"
import "vendor:vulkan"

INFERENCE_MIN_WORKGROUP :: 256
INFERENCE_MIN_SHARED_MEMORY :: 32 * 1024
INFERENCE_MIN_STORAGE_DESCRIPTORS :: 16
INFERENCE_MIN_STORAGE_RANGE :: 128 * 1024 * 1024

inference_device_issue :: proc(caps: ^Device_Caps, model_storage_range: u64 = 0) -> string {
	if workgroup_limit_x(caps) < INFERENCE_MIN_WORKGROUP {
		return "maxComputeWorkGroupSize[0] and maxComputeWorkGroupInvocations must both be at least 256"
	}
	if caps.max_compute_shared_memory_size < INFERENCE_MIN_SHARED_MEMORY {
		return "maxComputeSharedMemorySize must be at least 32768 bytes"
	}
	if caps.max_per_stage_storage_buffers < INFERENCE_MIN_STORAGE_DESCRIPTORS ||
	   caps.max_descriptor_set_storage_buffers < INFERENCE_MIN_STORAGE_DESCRIPTORS {
		return "maxPerStageDescriptorStorageBuffers and maxDescriptorSetStorageBuffers must both be at least 16"
	}
	minimum_range := max(u64(INFERENCE_MIN_STORAGE_RANGE), model_storage_range)
	if u64(caps.max_storage_buffer_range) < minimum_range {
		return fmt.tprintf("maxStorageBufferRange is %d bytes, need at least %d bytes",
			caps.max_storage_buffer_range, minimum_range)
	}
	return ""
}

@(private)
workgroup_limit_x :: proc(caps: ^Device_Caps) -> u32 {
	return min(caps.max_compute_workgroup_invocations, caps.max_compute_workgroup_size[0])
}

@(private)
Shader_Properties :: struct {
	subgroup_operations: vulkan.SubgroupFeatureFlags,
	workgroup_x:         u32,
}

@(private)
shader_properties :: proc(words: []u32) -> (properties: Shader_Properties) {
	SPIRV_HEADER_WORDS :: 5
	OP_CAPABILITY :: 17
	OP_EXECUTION_MODE :: 16
	LOCAL_SIZE_MODE :: 17
	GROUP_NON_UNIFORM :: 61
	GROUP_NON_UNIFORM_QUAD :: 68

	for offset := SPIRV_HEADER_WORDS; offset < len(words); {
		instruction := words[offset]
		count := int(instruction >> 16)
		if count == 0 || count > len(words) - offset {
			break
		}
		switch instruction & 0xffff {
		case OP_CAPABILITY:
			if count == 2 {
				capability := words[offset + 1]
				if GROUP_NON_UNIFORM <= capability && capability <= GROUP_NON_UNIFORM_QUAD {
					properties.subgroup_operations += {vulkan.SubgroupFeatureFlag(capability - GROUP_NON_UNIFORM)}
				}
			}
		case OP_EXECUTION_MODE:
			if count == 6 && words[offset + 2] == LOCAL_SIZE_MODE {
				properties.workgroup_x = words[offset + 3]
				return
			}
		}
		offset += count
	}
	return
}

@(private)
Shader_Variant :: struct {
	portable:          bool,
	native_reductions: bool,
	full_subgroups:    bool,
	required_subgroup: u32,
	specialized_x:     u32,
}

@(private)
choose_shader_variant :: proc(
	caps: ^Device_Caps,
	name: string,
	shader: Shader_Properties,
) -> Shader_Variant {
	if shader.subgroup_operations == {} {
		return {}
	}
	required_shared: u32
	switch name {
	case "lfm3_flash_attn_prefill.spv":
		required_shared = 53_760
	case "qwen4_gdn_trunk.spv":
		required_shared = 48_640
	}
	native_size :: 64
	workgroup_limit := workgroup_limit_x(caps)
	dynamic_broadcast_supported :=
		name != "lfm3_argmax.spv" || caps.subgroup_broadcast_dynamic_id
	required_native, native_supported := stage_subgroup_size(caps, native_size, shader.workgroup_x)
	if .COMPUTE in caps.subgroup_supported_stages &&
	   caps.compute_full_subgroups &&
	   shader.subgroup_operations <= caps.subgroup_supported_operations &&
	   shader.workgroup_x <= workgroup_limit &&
	   required_shared <= caps.max_compute_shared_memory_size &&
	   dynamic_broadcast_supported &&
	   native_supported {
		return {required_subgroup = required_native, full_subgroups = true}
	}
	variant := Shader_Variant{portable = true}
	portable_x := shader.workgroup_x
	if name == "lfm3_fused_res_norm.spv" {
		variant.specialized_x = workgroup_limit >= 256 ? 256 : workgroup_limit >= 128 ? 128 : 64
		portable_x = variant.specialized_x
	}
	switch name {
	case "lfm3_gqa_attn.spv", "qwen4_hc_fused.spv":
		portable_x = 64
	case "lfm3_flash_attn_prefill.spv":
		portable_x = 128
	}
	native_operations: vulkan.SubgroupFeatureFlags = {.BASIC, .ARITHMETIC, .SHUFFLE}
	if .COMPUTE in caps.subgroup_supported_stages &&
	   caps.compute_full_subgroups &&
	   native_operations <= caps.subgroup_supported_operations {
		for size: u32 = 32; size >= 8; size >>= 1 {
			if required_size, supported := stage_subgroup_size(caps, size, portable_x); supported {
				variant.native_reductions = true
				variant.full_subgroups = true
				variant.required_subgroup = required_size
				break
			}
		}
	}
	return variant
}

@(private)
stage_subgroup_size :: proc(caps: ^Device_Caps, size, workgroup_x: u32) -> (u32, bool) {
	if workgroup_x == 0 || workgroup_x % size != 0 {
		return 0, false
	}
	if caps.subgroup_size_control &&
	   .COMPUTE in caps.required_subgroup_size_stages &&
	   caps.min_subgroup_size <= size && size <= caps.max_subgroup_size &&
	   workgroup_x / size <= caps.max_compute_workgroup_subgroups {
		return size, true
	}
	return 0, caps.subgroup_size == size && caps.min_subgroup_size == size && caps.max_subgroup_size == size
}
