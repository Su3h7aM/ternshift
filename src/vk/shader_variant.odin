package vk

import "core:fmt"
import "core:slice"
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
	entry:               cstring,
	push_bytes:          u32,
	subgroup_operations: vulkan.SubgroupFeatureFlags,
	workgroup_x:         u32,
	shared_memory_bytes: u32,
}

@(private)
shader_properties :: proc(words: []u32) -> (properties: Shader_Properties) {
	SPIRV_HEADER_WORDS :: 5
	OP_ENTRY_POINT :: 15
	OP_MEMBER_DECORATE :: 72
	DECORATION_OFFSET :: 35
	STORAGE_CLASS_PUSH_CONSTANT :: 9
	OP_EXECUTION_MODE :: 16
	OP_CAPABILITY :: 17
	OP_TYPE_INT :: 21
	OP_TYPE_FLOAT :: 22
	OP_TYPE_VECTOR :: 23
	OP_TYPE_ARRAY :: 28
	OP_TYPE_STRUCT :: 30
	OP_TYPE_POINTER :: 32
	OP_CONSTANT :: 43
	OP_FUNCTION :: 54
	OP_VARIABLE :: 59
	LOCAL_SIZE_MODE :: 17
	STORAGE_CLASS_WORKGROUP :: 4
	GROUP_NON_UNIFORM :: 61
	GROUP_NON_UNIFORM_QUAD :: 68

	type_sizes := make(map[u32]u32, 32, context.temp_allocator)
	ptr_elem := make(map[u32]u32, 16, context.temp_allocator)
	member_offsets := make(map[[2]u32]u32, 16, context.temp_allocator)
	int_consts := make(map[u32]u32, 32, context.temp_allocator)

	for offset := SPIRV_HEADER_WORDS; offset < len(words); {
		instruction := words[offset]
		count := int(instruction >> 16)
		if count == 0 || count > len(words) - offset {
			break
		}
		switch instruction & 0xffff {
		case OP_ENTRY_POINT:
			if count >= 4 {
				name := slice.reinterpret([]u8, words[offset + 3:offset + count])
				if name[0] != 0 && slice.contains(name, u8(0)) {
					properties.entry = cstring(raw_data(name))
				}
			}
		case OP_MEMBER_DECORATE:
			if count == 5 && words[offset + 3] == DECORATION_OFFSET {
				member_offsets[{words[offset + 1], words[offset + 2]}] = words[offset + 4]
			}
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
			}
		case OP_TYPE_INT, OP_TYPE_FLOAT:
			if count >= 3 {
				type_sizes[words[offset + 1]] = max(words[offset + 2] / 8, 1)
			}
		case OP_TYPE_VECTOR:
			if count == 4 {
				elem := type_sizes[words[offset + 2]]
				type_sizes[words[offset + 1]] = elem * words[offset + 3]
			}
		case OP_TYPE_ARRAY:
			if count == 4 {
				elem := type_sizes[words[offset + 2]]
				length := int_consts[words[offset + 3]]
				type_sizes[words[offset + 1]] = elem * length
			}
		case OP_TYPE_STRUCT:
			if count >= 2 {
				total: u32
				for member := 2; member < count; member += 1 {
					member_size := type_sizes[words[offset + member]]
					start, explicit := member_offsets[{words[offset + 1], u32(member - 2)}]
					if !explicit {
						start = (total + 3) & ~u32(3)
					}
					total = max(total, start + member_size)
				}
				type_sizes[words[offset + 1]] = (total + 3) & ~u32(3)
			}
		case OP_TYPE_POINTER:
			if count == 4 {
				ptr_elem[words[offset + 1]] = words[offset + 3]
			}
		case OP_CONSTANT:
			if count == 4 {
				int_consts[words[offset + 2]] = words[offset + 3]
			}
		case OP_VARIABLE:
			if count >= 4 {
				if elem_id, ok := ptr_elem[words[offset + 1]]; ok {
					size := (type_sizes[elem_id] + 3) & ~u32(3)
					switch words[offset + 3] {
					case STORAGE_CLASS_WORKGROUP:
						properties.shared_memory_bytes += size
					case STORAGE_CLASS_PUSH_CONSTANT:
						properties.push_bytes = size
					}
				}
			}
		case OP_FUNCTION:
			return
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
	_: string,
	shader: Shader_Properties,
) -> Shader_Variant {
	if shader.subgroup_operations == {} {
		return {}
	}
	native_size :: 64
	workgroup_limit := workgroup_limit_x(caps)
	required_native, native_supported := stage_subgroup_size(caps, native_size, shader.workgroup_x)
	if .COMPUTE in caps.subgroup_supported_stages &&
	   caps.compute_full_subgroups &&
	   shader.subgroup_operations <= caps.subgroup_supported_operations &&
	   shader.workgroup_x <= workgroup_limit &&
	   shader.shared_memory_bytes <= caps.max_compute_shared_memory_size &&
	   native_supported {
		return {required_subgroup = required_native, full_subgroups = true}
	}
	variant := Shader_Variant{portable = true}
	portable_x := shader.workgroup_x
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
