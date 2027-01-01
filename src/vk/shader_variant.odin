package vk

import "core:fmt"
import "core:slice"
import "core:strconv"
import "core:strings"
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

MAX_SPEC_CONSTANTS :: 16
NO_SPEC_ID :: max(u32)

// Spec_Constant is one decorated OpSpecConstant* with its default value.
@(private)
Spec_Constant :: struct {
	id:         u32, // SPIR-V result id
	spec_id:    u32, // SpecId decoration
	default:    u32, // booleans are 0 or 1
	is_boolean: bool,
}

// Spec_Override replaces the default of the specialization constant `spec_id`.
@(private)
Spec_Override :: struct {
	spec_id: u32,
	value:   u32,
}

@(private)
Shader_Properties :: struct {
	entry:               cstring,
	push_bytes:          u32,
	subgroup_operations: vulkan.SubgroupFeatureFlags,
	workgroup_x:         u32, // local_size[0] with defaults applied
	local_size:          [3]u32, // LocalSize, or LocalSizeId with default spec values
	has_spec_local_size: bool,
	local_size_spec_ids: [3]u32, // SpecId per axis, NO_SPEC_ID when the axis is a plain constant
	spec_constants:                   [MAX_SPEC_CONSTANTS]Spec_Constant,
	spec_constant_count:              u32,
	shared_memory_bytes:              u32,
	variable_pointers_storage_buffer: bool,
	variable_pointers:                bool,
	required_flags:                   Bento_Gen_Flags,
	float16, int8, unsupported:         bool,
}

// resolved_local_size returns the workgroup size after applying `overrides`
// to the specialized axes. Literal LocalSize shaders ignore overrides.
@(private)
resolved_local_size :: proc(props: Shader_Properties, overrides: []Spec_Override = nil) -> [3]u32 {
	size := props.local_size
	if !props.has_spec_local_size {
		return size
	}
	for axis in 0 ..< 3 {
		spec_id := props.local_size_spec_ids[axis]
		if spec_id == NO_SPEC_ID {
			continue
		}
		for override in overrides {
			if override.spec_id == spec_id {
				size[axis] = override.value
			}
		}
	}
	return size
}

@(private)
shader_properties :: proc(words: []u32) -> (properties: Shader_Properties) {
	SPIRV_HEADER_WORDS :: 5
	OP_EXTENSION :: 10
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
	OP_SPEC_CONSTANT_TRUE :: 48
	OP_SPEC_CONSTANT_FALSE :: 49
	OP_SPEC_CONSTANT :: 50
	OP_DECORATE :: 71
	OP_EXECUTION_MODE_ID :: 331
	DECORATION_SPEC_ID :: 1
	LOCAL_SIZE_ID_MODE :: 38
	OP_FUNCTION :: 54
	OP_VARIABLE :: 59
	LOCAL_SIZE_MODE :: 17
	STORAGE_CLASS_WORKGROUP :: 4
	GROUP_NON_UNIFORM :: 61
	GROUP_NON_UNIFORM_QUAD :: 68
	GROUP_NON_UNIFORM_PARTITIONED :: 5297
	GROUP_NON_UNIFORM_ROTATE :: 6026
	VARIABLE_POINTERS_STORAGE_BUFFER :: 4441
	VARIABLE_POINTERS :: 4442

	type_sizes := make(map[u32]u32, 32, context.temp_allocator)
	ptr_elem := make(map[u32]u32, 16, context.temp_allocator)
	member_offsets := make(map[[2]u32]u32, 16, context.temp_allocator)
	int_consts := make(map[u32]u32, 32, context.temp_allocator)
	spec_ids := make(map[u32]u32, 8, context.temp_allocator)
	local_size_ids: [3]u32
	has_local_size_id: bool

	scan: for offset := SPIRV_HEADER_WORDS; offset < len(words); {
		instruction := words[offset]
		count := int(instruction >> 16)
		if count == 0 || count > len(words) - offset {
			break
		}
		switch instruction & 0xffff {
		case OP_EXTENSION:
			name := slice.reinterpret([]u8, words[offset + 1:offset + count])
			switch strings.trim_right(string(name), "\x00") {
			case "SPV_KHR_variable_pointers", "SPV_KHR_float_controls":
			case "SPV_KHR_integer_dot_product":
				properties.required_flags += {.Vk_Integer_Dot_Product}
			case "SPV_KHR_subgroup_rotate":
				properties.required_flags += {.Vk_Subgroup_Rotate}
			case "SPV_KHR_float_controls2":
				properties.required_flags += {.Vk_Float_Controls2}
			case "SPV_KHR_expect_assume":
				properties.required_flags += {.Vk_Expect_Assume}
			case:
				properties.unsupported = true
			}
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
				} else if capability == GROUP_NON_UNIFORM_PARTITIONED {
					properties.subgroup_operations += {.PARTITIONED_EXT}
				} else if capability == GROUP_NON_UNIFORM_ROTATE {
					properties.subgroup_operations += {.ROTATE}
					properties.required_flags += {.Vk_Subgroup_Rotate}
				} else if capability == VARIABLE_POINTERS_STORAGE_BUFFER {
					properties.variable_pointers_storage_buffer = true
				} else if capability == VARIABLE_POINTERS {
					properties.variable_pointers = true
				} else {
					switch capability {
					case 0, 1:
					case 9:
						properties.float16 = true
					case 39:
						properties.int8 = true
					case 4466:
						properties.required_flags += {.Vk_Signed_Zero_Inf_Nan_Preserve}
					case 5629:
						properties.required_flags += {.Vk_Expect_Assume}
					case 6016 ..= 6019:
						properties.required_flags += {.Vk_Integer_Dot_Product}
					case 6029:
						properties.required_flags += {.Vk_Float_Controls2}
					case:
						properties.unsupported = true
					}
				}
			}
		case OP_EXECUTION_MODE:
			if count == 4 && words[offset + 2] == 4461 && words[offset + 3] != 32 {
				properties.unsupported = true
			}
			if count == 6 && words[offset + 2] == LOCAL_SIZE_MODE {
				properties.local_size = {words[offset + 3], words[offset + 4], words[offset + 5]}
			}
		case OP_EXECUTION_MODE_ID:
			if count == 6 && words[offset + 2] == LOCAL_SIZE_ID_MODE {
				properties.required_flags += {.Vk_Maintenance4}
				local_size_ids = {words[offset + 3], words[offset + 4], words[offset + 5]}
				has_local_size_id = true
			}
		case OP_DECORATE:
			if count == 4 && words[offset + 2] == DECORATION_SPEC_ID {
				spec_ids[words[offset + 1]] = words[offset + 3]
			}
		case OP_SPEC_CONSTANT, OP_SPEC_CONSTANT_TRUE, OP_SPEC_CONSTANT_FALSE:
			opcode := instruction & 0xffff
			if count >= 3 {
				constant := Spec_Constant{id = words[offset + 2], is_boolean = opcode != OP_SPEC_CONSTANT}
				switch opcode {
				case OP_SPEC_CONSTANT:
					if count >= 4 {
						constant.default = words[offset + 3]
					}
				case OP_SPEC_CONSTANT_TRUE:
					constant.default = 1
				}
				if spec_id, decorated := spec_ids[constant.id]; decorated &&
				   properties.spec_constant_count < MAX_SPEC_CONSTANTS {
					constant.spec_id = spec_id
					properties.spec_constants[properties.spec_constant_count] = constant
					properties.spec_constant_count += 1
				}
				int_consts[constant.id] = constant.default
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
						if count == 5 {properties.required_flags += {.Vk_Zero_Init_Workgroup_Memory}}
						properties.shared_memory_bytes += size
					case STORAGE_CLASS_PUSH_CONSTANT:
						properties.push_bytes = size
					}
				}
			}
		case OP_FUNCTION:
			break scan
		}
		offset += count
	}
	if has_local_size_id {
		properties.has_spec_local_size = true
		for axis in 0 ..< 3 {
			properties.local_size[axis] = int_consts[local_size_ids[axis]]
			properties.local_size_spec_ids[axis] = NO_SPEC_ID
			for constant in properties.spec_constants[:properties.spec_constant_count] {
				if constant.id == local_size_ids[axis] {
					properties.local_size_spec_ids[axis] = constant.spec_id
				}
			}
		}
	}
	properties.workgroup_x = properties.local_size[0]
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
variant_name :: proc(name: string, variant: Shader_Variant) -> string {
	if !variant.portable {
		return name
	}
	suffix := variant.native_reductions ? "subgroup" : "portable"
	base := strings.trim_suffix(strings.trim_suffix(name, ".spv"), "_subgroup")
	return fmt.tprintf("%s_%s.spv", base, suffix)
}

@(private)
shader_min_subgroup_width :: proc(name: string, entry: string) -> u32 {
	if entry == "prefill" || strings.contains(name, "attn_gqa_prefill") {
		return 32
	}
	return 8
}

@(private)
recipe_min_subgroup_width :: proc(recipe: string) -> u32 {
	if strings.contains(recipe, "\n--entry=prefill\n") {
		return 32
	}
	return 8
}

@(private)
shader_requires_clustered_native :: proc(name: string, entry: string) -> bool {
	return entry == "split_decode" || entry == "prefill" ||
		strings.contains(name, "attn_gqa_prefill") ||
		strings.contains(name, "attn_gqa_split")
}

@(private)
recipe_requires_clustered_native :: proc(recipe: string) -> bool {
	return strings.contains(recipe, "\n--entry=split_decode\n") ||
		strings.contains(recipe, "\n--entry=prefill\n")
}

@(private)
shader_device_supported :: proc(
	caps: ^Device_Caps,
	props: Shader_Properties,
	overrides: []Spec_Override = nil,
) -> bool {
	if props.unsupported || (props.float16 && !caps.shader_float16) || (props.int8 && !caps.shader_int8) ||
	   !(props.required_flags <= shader_gen_flags(caps)) {
		return false
	}
	if props.shared_memory_bytes > caps.max_compute_shared_memory_size {
		return false
	}
	size := resolved_local_size(props, overrides)
	if size[0] > 0 || size[1] > 0 || size[2] > 0 {
		if size[0] > caps.max_compute_workgroup_size[0] ||
		   size[1] > caps.max_compute_workgroup_size[1] ||
		   size[2] > caps.max_compute_workgroup_size[2] {
			return false
		}
		invocations := u64(max(size[0], 1)) * u64(max(size[1], 1)) * u64(max(size[2], 1))
		if invocations > u64(caps.max_compute_workgroup_invocations) {
			return false
		}
	}
	if props.subgroup_operations != {} {
		if .COMPUTE not_in caps.subgroup_supported_stages ||
		   !(props.subgroup_operations <= caps.subgroup_supported_operations) {
			return false
		}
	}
	if props.variable_pointers_storage_buffer && !caps.variable_pointers_storage_buffer {
		return false
	}
	if props.variable_pointers && !caps.variable_pointers {
		return false
	}
	return true
}

@(private)
select_subgroup_fallback :: proc(
	caps: ^Device_Caps,
	workgroup_x: u32,
	minimum: u32,
	start_size: u32 = 64,
) -> (variant: Shader_Variant, width: string) {
	variant = {portable = true}
	native_operations: vulkan.SubgroupFeatureFlags = {.BASIC, .ARITHMETIC, .SHUFFLE}
	if !caps.compute_full_subgroups ||
	   .COMPUTE not_in caps.subgroup_supported_stages ||
	   !(native_operations <= caps.subgroup_supported_operations) {
		return variant, ""
	}
	for size := start_size; size >= minimum; size >>= 1 {
		if required_size, supported := stage_subgroup_size(caps, size, workgroup_x); supported {
			variant.native_reductions = true
			variant.full_subgroups = true
			variant.required_subgroup = required_size
			width = size == 8 ? "Runtime" : fmt.tprintf("W%d", size)
			return variant, width
		}
	}
	return variant, ""
}

@(private)
runtime_shader_variant :: proc(caps: ^Device_Caps, recipe: string) -> (variant: Shader_Variant, width: string, err: Vk_Error) {
	if !strings.has_prefix(recipe, "--workgroup-x=") {
		return {}, "", .None
	}
	remaining := strings.trim_prefix(recipe, "--workgroup-x=")
	text, _ := strings.split_iterator(&remaining, "\n")
	workgroup, valid := strconv.parse_uint(text, 10)
	if !valid || workgroup == 0 || workgroup > uint(max(u32)) {
		return {}, "", .Shader_Read_Failed
	}
	if u32(workgroup) > workgroup_limit_x(caps) {
		return {}, "", .Device_Unsupported
	}
	operations := vulkan.SubgroupFeatureFlags{.BASIC, .ARITHMETIC, .SHUFFLE}
	if !caps.compute_full_subgroups || .COMPUTE not_in caps.subgroup_supported_stages ||
	   !(operations <= caps.subgroup_supported_operations) {
		return {portable = true}, "", .None
	}
	native_operations := operations
	if recipe_requires_clustered_native(recipe) {
		native_operations += {.CLUSTERED}
	}
	native := strings.contains(recipe, "\n--feature=subgroups::SubgroupSpec.Mode=Native\n")
	if strings.contains(recipe, "\ngdn_verify.sbc\n") {
		native = native && caps.max_compute_shared_memory_size >= (5 * 640 + 768 + 8192 + 64) * 4
	}
	minimum := recipe_min_subgroup_width(recipe)
	for size: u32 = 64; size >= minimum; size >>= 1 {
		required, supported := stage_subgroup_size(caps, size, u32(workgroup))
		if !supported {
			continue
		}
		variant = {required_subgroup = required, full_subgroups = true}
		if native && size == 64 && native_operations <= caps.subgroup_supported_operations {
			return variant, "W64", .None
		}
		variant.portable = true
		variant.native_reductions = true
		width = size == 8 ? "Runtime" : fmt.tprintf("W%d", size)
		return variant, width, .None
	}
	return {portable = true}, "", .None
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
	native_size :: 64
	entry := string(shader.entry) if shader.entry != nil else ""
	required_native_ops := shader.subgroup_operations
	if shader_requires_clustered_native(name, entry) {
		required_native_ops += {.CLUSTERED}
	}
	required_native, native_supported := stage_subgroup_size(caps, native_size, shader.workgroup_x)
	if .COMPUTE in caps.subgroup_supported_stages &&
	   caps.compute_full_subgroups &&
	   required_native_ops <= caps.subgroup_supported_operations &&
	   shader_device_supported(caps, shader) &&
	   native_supported {
		return {required_subgroup = required_native, full_subgroups = true}
	}
	minimum := shader_min_subgroup_width(name, entry)
	variant, _ := select_subgroup_fallback(caps, shader.workgroup_x, minimum)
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
