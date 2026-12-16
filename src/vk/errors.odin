package vk

import "vendor:vulkan"

// Failure modes of the Vulkan runtime, in the order they can occur during setup.
// `None` is zero, so a zeroed result is success.
Vk_Error :: enum u8 {
	None,
	Loader_Unavailable,
	Proc_Unavailable,
	Instance_Create_Failed,
	No_Physical_Device,
	Device_Unsupported,
	Device_Create_Failed,
	Command_Pool_Create_Failed,
	Descriptor_Pool_Create_Failed,
	Invalid_Buffer_Size,
	Buffer_Too_Small,
	Buffer_Create_Failed,
	Memory_Allocate_Failed,
	Memory_Map_Failed,
	Invalid_Binding_Count,
	Descriptor_Set_Allocate_Failed,
	Pipeline_Create_Failed,
	Command_Buffer_Create_Failed,
	Command_Record_Failed,
	Submit_Failed,
	Invalid_Query_Count,
	Query_Pool_Create_Failed,
	Query_Read_Failed,
	Shader_Not_Found,
	Shader_Read_Failed,
	Shader_Features_Unsupported,
	Shader_Empty,
	Shader_Not_Word_Aligned,
	API_Version_Unsupported,
	Device_Lost,
	Submit_Timed_Out,
	Misaligned_Buffer_Offset,
	Missing_Expert_Route,
	Invalid_Expert_Index,
}

// Returns a stable, human-readable name for `err`.
vk_error_string :: proc(err: Vk_Error) -> string {
	switch err {
	case .None:
		return "ok"
	case .Loader_Unavailable:
		return "vulkan loader unavailable"
	case .Proc_Unavailable:
		return "vulkan entry point unavailable"
	case .Instance_Create_Failed:
		return "vkCreateInstance failed"
	case .No_Physical_Device:
		return "no Vulkan physical device"
	case .Device_Unsupported:
		return "device lacks required capabilities"
	case .Device_Create_Failed:
		return "vkCreateDevice failed"
	case .Command_Pool_Create_Failed:
		return "vkCreateCommandPool failed"
	case .Descriptor_Pool_Create_Failed:
		return "vkCreateDescriptorPool failed"
	case .Invalid_Buffer_Size:
		return "buffer size must be positive"
	case .Missing_Expert_Route:
		return "MoE router found no valid expert, check for non-finite router logits"
	case .Invalid_Expert_Index:
		return "MoE router returned an out-of-range expert index"
	case .Buffer_Too_Small:
		return "buffer is smaller than the transfer"
	case .Buffer_Create_Failed:
		return "vkCreateBuffer failed"
	case .Memory_Allocate_Failed:
		return "vkAllocateMemory failed"
	case .Memory_Map_Failed:
		return "vkMapMemory failed"
	case .Invalid_Binding_Count:
		return "descriptor binding count out of range"
	case .Descriptor_Set_Allocate_Failed:
		return "vkAllocateDescriptorSets failed"
	case .Pipeline_Create_Failed:
		return "vkCreateComputePipelines failed"
	case .Command_Buffer_Create_Failed:
		return "vkAllocateCommandBuffers failed"
	case .Command_Record_Failed:
		return "command buffer recording failed"
	case .Submit_Failed:
		return "queue submission failed"
	case .Invalid_Query_Count:
		return "query count must be positive"
	case .Query_Pool_Create_Failed:
		return "vkCreateQueryPool failed"
	case .Query_Read_Failed:
		return "vkGetQueryPoolResults failed"
	case .Shader_Not_Found:
		return "shader file not found"
	case .Shader_Read_Failed:
		return "shader file unreadable"
	case .Shader_Features_Unsupported:
		return "Bento feature overrides require embedded runtime shaders, a compute context and an unset TERNSHIFT_SHADER_DIR"
	case .Shader_Empty:
		return "shader file is empty"
	case .Shader_Not_Word_Aligned:
		return "shader file is not a whole number of SPIR-V words"
	case .API_Version_Unsupported:
		return "Vulkan 1.2 or newer is required"
	case .Device_Lost:
		return "Vulkan device lost"
	case .Submit_Timed_Out:
		return "queue submission timed out"
	case .Misaligned_Buffer_Offset:
		return "storage buffer descriptor offset is misaligned"
	}
	return "unknown error"
}

// Returns a readable name for a raw Vulkan result, for diagnostics.
vk_result_string :: proc(result: vulkan.Result) -> string {
	#partial switch result {
	case .SUCCESS:
		return "VK_SUCCESS"
	case .NOT_READY:
		return "VK_NOT_READY"
	case .TIMEOUT:
		return "VK_TIMEOUT"
	case .INCOMPLETE:
		return "VK_INCOMPLETE"
	case .ERROR_OUT_OF_HOST_MEMORY:
		return "VK_ERROR_OUT_OF_HOST_MEMORY"
	case .ERROR_OUT_OF_DEVICE_MEMORY:
		return "VK_ERROR_OUT_OF_DEVICE_MEMORY"
	case .ERROR_INITIALIZATION_FAILED:
		return "VK_ERROR_INITIALIZATION_FAILED"
	case .ERROR_DEVICE_LOST:
		return "VK_ERROR_DEVICE_LOST"
	case .ERROR_MEMORY_MAP_FAILED:
		return "VK_ERROR_MEMORY_MAP_FAILED"
	case .ERROR_LAYER_NOT_PRESENT:
		return "VK_ERROR_LAYER_NOT_PRESENT"
	case .ERROR_EXTENSION_NOT_PRESENT:
		return "VK_ERROR_EXTENSION_NOT_PRESENT"
	case .ERROR_FEATURE_NOT_PRESENT:
		return "VK_ERROR_FEATURE_NOT_PRESENT"
	case .ERROR_INCOMPATIBLE_DRIVER:
		return "VK_ERROR_INCOMPATIBLE_DRIVER"
	case:
		return "VK_ERROR_UNKNOWN"
	}
}
