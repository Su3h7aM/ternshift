package vk

import "core:fmt"
import "core:os"
import "vendor:vulkan"

print_device_caps :: proc(ctx: ^Compute_Context, stream: ^os.File) {
	caps := &ctx.caps
	fmt.fprintfln(stream, "%s (%v), Vulkan %d.%d.%d, driver %#x",
		device_name(ctx), caps.device_type, vulkan.API_VERSION_MAJOR(caps.api_version),
		vulkan.API_VERSION_MINOR(caps.api_version), vulkan.API_VERSION_PATCH(caps.api_version),
		caps.driver_version)
	fmt.fprintfln(stream, "Subgroups %d (range %d–%d), stages %v, operations %v",
		caps.subgroup_size, caps.min_subgroup_size, caps.max_subgroup_size,
		caps.subgroup_supported_stages, caps.subgroup_supported_operations)
	fmt.fprintfln(stream, "Subgroup size control %v, full subgroups %v, required size stages %v, max subgroups %d",
		caps.subgroup_size_control, caps.compute_full_subgroups, caps.required_subgroup_size_stages,
		caps.max_compute_workgroup_subgroups)
	fmt.fprintfln(stream, "Compute workgroup invocations %d, size %v, count %v, shared memory %d bytes",
		caps.max_compute_workgroup_invocations, caps.max_compute_workgroup_size,
		caps.max_compute_workgroup_count, caps.max_compute_shared_memory_size)
	fmt.fprintfln(stream, "Storage buffer range %d bytes, offset alignment %d bytes",
		caps.max_storage_buffer_range, caps.min_storage_buffer_offset_alignment)
	fmt.fprintfln(stream, "Storage buffer descriptors %d per stage, %d per set",
		caps.max_per_stage_storage_buffers, caps.max_descriptor_set_storage_buffers)
	if issue := inference_device_issue(caps); issue != "" {
		fmt.fprintfln(stream, "Vulkan inference unavailable: %s", issue)
	}
	fmt.fprintfln(stream, "Timestamp valid bits %d, period %g ns",
		caps.timestamp_valid_bits, caps.timestamp_period_ns)
	fmt.fprintfln(stream, "Shader Float16 %v, Int8 %v, storage buffer 16-bit access %v, dynamic subgroup broadcast %v",
		caps.shader_float16, caps.shader_int8, caps.storage_buffer_16bit_access, caps.subgroup_broadcast_dynamic_id)
	fmt.fprintfln(stream, "Integer dot product %v (accelerated packed signed %v, packed mixed %v, signed 8-bit %v, signed 16-bit %v)",
		caps.shader_integer_dot_product, caps.integer_dot_product_4x8_signed_accelerated,
		caps.integer_dot_product_4x8_mixed_signedness_accelerated, caps.integer_dot_product_8bit_signed_accelerated,
		caps.integer_dot_product_16bit_signed_accelerated)
	fmt.fprintfln(stream, "Cooperative matrix compute %v, shapes %d",
		caps.cooperative_matrix_compute, caps.cooperative_matrix_shape_count)
	fmt.fprintfln(stream, "Memory budget %v, device-local host-visible heaps %d bytes",
		caps.memory_budget_supported, caps.device_local_host_visible_bytes)
	memory := &caps.memory_properties
	for heap, index in memory.memoryHeaps[:memory.memoryHeapCount] {
		fmt.fprintfln(stream, "  Heap %d, %d bytes, %v", index, heap.size, heap.flags)
	}
	for memory_type, index in memory.memoryTypes[:memory.memoryTypeCount] {
		fmt.fprintfln(stream, "  Type %d, heap %d, %v", index, memory_type.heapIndex, memory_type.propertyFlags)
	}
}
