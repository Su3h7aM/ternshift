package spirv

Vulkan_Version :: enum u8 {V1_2, V1_3, V1_4}

Target_Options :: struct {
	vulkan: Vulkan_Version,
	scalar_block_layout, integer_dot_product, trinary_minmax: bool,
	subgroup_rotate, mixed_float_dot_product, atomic_float: bool,
	signed_zero_inf_nan_preserve, float_controls2, maintenance4: bool,
	zero_initialize_workgroup_memory, expect_assume: bool,
}

Target :: struct {
	options: Target_Options,
	version: u32,
}

resolve_target :: proc(options: Target_Options) -> (Target, bool) {
	if options.vulkan > max(Vulkan_Version) { return {}, false }
	version: u32 = 0x00010500 if options.vulkan == .V1_2 else 0x00010600
	enabled := options
	if options.vulkan >= .V1_3 {
		enabled.integer_dot_product = true
		enabled.maintenance4 = true
		enabled.zero_initialize_workgroup_memory = true
	}
	if options.vulkan >= .V1_4 {
		enabled.scalar_block_layout = true
		enabled.float_controls2 = true
	}
	return {enabled, version}, true
}
