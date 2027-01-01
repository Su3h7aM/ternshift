package vk

import "base:runtime"
import "core:mem"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"
import "core:sync"
import "vendor:vulkan"
import tracy "../tracy"

// Storage-buffer bindings one pipeline can declare, matching
// MAX_PIPELINE_BINDINGS in the descriptor helpers.
MAX_PIPELINE_BINDINGS :: 24

// The shader directory is selected once, in priority order. Never search parent
// directories: a nearby checkout may contain unrelated or stale SPIR-V.
Shader_Directory_Candidates :: struct {
	environment: string,
	executable_shaders: string,
	executable_build: string,
	source_build: string,
}

resolve_shader_directory :: proc(candidates: Shader_Directory_Candidates) -> string {
	for candidate in ([4]string{
		candidates.environment,
		candidates.executable_shaders,
		candidates.executable_build,
		candidates.source_build,
	}) {
		if candidate != "" {
			return candidate
		}
	}
	return ""
}

shader_path_for :: proc(directory, name: string) -> string {
	return filepath.join({directory, name}, context.temp_allocator) or_else ""
}

// Compiled SPIR-V as read from disk. `bytes` owns the allocation; `words` is a
// view of the same memory, word aligned for vkCreateShaderModule.
Shader_Bytecode :: struct {
	// The name given to load_shader, from intern_name. The pipeline takes it.
	name: string,
	properties: Shader_Properties,
	bytes: []u8,
	words: []u32,
	full_subgroups: bool,
	required_subgroup: u32,
	specialized_x: u32,
	specialized_m: u32,
	// True when the selected shader is the portable subgroup fallback.
	portable: bool,
}

@(private)
precompiled_shader_directory :: proc(name, override: string) -> string {
	executable, executable_err := os.get_executable_path(context.temp_allocator)
	executable_dir := ""
	if executable_err == nil {
		executable_dir = filepath.dir(executable)
	}
	executable_shaders := filepath.join({executable_dir, "shaders"}, context.temp_allocator) or_else ""
	executable_build := filepath.join({executable_dir, "build/shaders"}, context.temp_allocator) or_else ""
	source_root := filepath.dir(filepath.dir(filepath.dir(#directory)))
	source_build := filepath.join({source_root, "build/shaders"}, context.temp_allocator) or_else ""
	executable_shaders_dir := ""
	if os.exists(shader_path_for(executable_shaders, name)) {
		executable_shaders_dir = executable_shaders
	}
	executable_build_dir := ""
	if os.exists(shader_path_for(executable_build, name)) {
		executable_build_dir = executable_build
	}
	return resolve_shader_directory({
		environment = override,
		executable_shaders = executable_shaders_dir,
		executable_build = executable_build_dir,
		source_build = source_build,
	})
}

// Precompiled shaders reject extra_features with Shader_Features_Unsupported.
// To use a precompiled specialization, pass its filename without overrides.
load_shader :: proc(
	name: string,
	allocator := context.allocator,
	ctx: ^Compute_Context = nil,
	extra_features: []Bento_Feature = nil,
) -> (shader: Shader_Bytecode, err: Vk_Error) {
	tracy.zone("vk.load_shader")
	override := os.get_env("TERNSHIFT_SHADER_DIR", context.temp_allocator)
	runtime_shaders := RUNTIME_SHADERS && override == "" && ctx != nil
	variant: Shader_Variant
	if runtime_shaders {
		base := shader_recipe(name) or_return
		width: string
		variant, width = runtime_shader_variant(&ctx.caps, base.body) or_return
		selected := variant_name(name, variant)
		recipe := base
		if selected != name {
			recipe = shader_recipe(selected) or_return
		}
		shader = runtime_shader(selected, recipe, ctx, allocator, extra_features, width) or_return
		shader.properties = shader_properties(shader.words)
		for !shader_device_supported(&ctx.caps, shader.properties) {
			next_variant: Shader_Variant
			next_width: string
			if !variant.portable {
				next_variant, next_width = select_subgroup_fallback(
					&ctx.caps,
					shader.properties.workgroup_x,
					recipe_min_subgroup_width(base.body),
				)
			} else if variant.native_reductions {
				next_variant = {portable = true}
			} else {
				destroy_shader(&shader, allocator)
				return {}, .Device_Unsupported
			}
			next_name := variant_name(name, next_variant)
			if next_name == selected {
				destroy_shader(&shader, allocator)
				return {}, .Device_Unsupported
			}
			destroy_shader(&shader, allocator)
			variant = next_variant
			width = next_width
			selected = next_name
			if selected == name {
				recipe = base
			} else {
				next_recipe, recipe_err := shader_recipe(selected)
				if recipe_err != .None {
					return {}, .Device_Unsupported
				}
				recipe = next_recipe
			}
			shader = runtime_shader(selected, recipe, ctx, allocator, extra_features, width) or_return
			shader.properties = shader_properties(shader.words)
		}
	} else {
		if len(extra_features) > 0 {
			return {}, .Shader_Features_Unsupported
		}
		directory := precompiled_shader_directory(name, override)
		if target, read_err := os.read_entire_file(shader_path_for(directory, ".stamp"), context.temp_allocator); ctx != nil && read_err == nil {
			required := strings.trim_space(string(target))
			if !supports_precompiled_target(&ctx.caps, required) {
				return {}, .Device_Unsupported
			}
		}
		shader = read_shader_file(shader_path_for(directory, name), allocator) or_return
		if ctx == nil {
			return shader, .None
		}
		shader.properties = shader_properties(shader.words)
		variant = choose_shader_variant(&ctx.caps, name, shader.properties)
		selected := name
		if variant.portable {
			next_name := variant_name(name, variant)
			if next_name != selected {
				destroy_shader(&shader, allocator)
				selected = next_name
				shader = read_shader_file(shader_path_for(directory, selected), allocator) or_return
				shader.properties = shader_properties(shader.words)
			}
		}
		if !shader_device_supported(&ctx.caps, shader.properties) && variant.portable && variant.native_reductions {
			fallback := Shader_Variant{portable = true}
			fallback_name := variant_name(name, fallback)
			if fallback_name != selected {
				destroy_shader(&shader, allocator)
				variant = fallback
				selected = fallback_name
				shader = read_shader_file(shader_path_for(directory, selected), allocator) or_return
				shader.properties = shader_properties(shader.words)
			}
		}
	}
	if !shader_device_supported(&ctx.caps, shader.properties) {
		destroy_shader(&shader, allocator)
		return {}, .Device_Unsupported
	}
	shader.full_subgroups = variant.full_subgroups
	shader.required_subgroup = variant.required_subgroup
	shader.specialized_x = variant.specialized_x
	shader.portable = variant.portable
	shader.name = intern_name(name)
	return shader, .None
}

shader_target :: proc(caps: ^Device_Caps) -> string {
	if caps.effective_api_version >= vulkan.API_VERSION_1_4 {
		return "1.4"
	}
	if caps.effective_api_version >= vulkan.API_VERSION_1_3 {
		return "1.3"
	}
	return "1.2"
}

shader_gen_flags :: proc(caps: ^Device_Caps) -> Bento_Gen_Flags {
	flags := Bento_Gen_Flags{.Opt, .Math_Contract}
	if caps.shader_integer_dot_product {
		flags += {.Vk_Integer_Dot_Product}
	}
	if caps.scalar_block_layout {
		flags += {.Vk_Scalar_Block_Layout}
	}
	if caps.shader_subgroup_rotate && .COMPUTE in caps.subgroup_supported_stages &&
	   .ROTATE in caps.subgroup_supported_operations {
		flags += {.Vk_Subgroup_Rotate}
	}
	if caps.shader_float_controls2 {
		flags += {.Vk_Float_Controls2}
	}
	if caps.shader_expect_assume {
		flags += {.Vk_Expect_Assume}
	}
	if caps.shader_signed_zero_inf_nan_preserve_float32 {
		flags += {.Vk_Signed_Zero_Inf_Nan_Preserve}
	}
	if caps.maintenance4 {
		flags += {.Vk_Maintenance4}
	}
	if caps.shader_zero_initialize_workgroup_memory {
		flags += {.Vk_Zero_Init_Workgroup_Memory}
	}
	return flags
}

@(private)
precompiled_shader_flags :: proc(target: string) -> Bento_Gen_Flags {
	flags := Bento_Gen_Flags{.Opt, .Math_Contract}
	if target == "1.3" || target == "1.4" {
		flags += {.Vk_Integer_Dot_Product, .Vk_Maintenance4, .Vk_Zero_Init_Workgroup_Memory}
	}
	if target == "1.4" {
		flags += {.Vk_Float_Controls2, .Vk_Scalar_Block_Layout, .Vk_Subgroup_Rotate, .Vk_Signed_Zero_Inf_Nan_Preserve}
	}
	return flags
}

@(private)
supports_precompiled_target :: proc(caps: ^Device_Caps, target: string) -> bool {
	if target != "1.2" && target != "1.3" && target != "1.4" {
		return false
	}
	return target <= shader_target(caps) && precompiled_shader_flags(target) <= shader_gen_flags(caps)
}

@(private)
read_shader_file :: proc(full_path: string, allocator: mem.Allocator) -> (shader: Shader_Bytecode, err: Vk_Error) {
	bytes, read_err := os.read_entire_file(full_path, allocator)
	if read_err != nil {
		return {}, .Shader_Not_Found
	}
	if len(bytes) == 0 {
		delete(bytes, allocator)
		return {}, .Shader_Empty
	}
	if len(bytes) % size_of(u32) != 0 {
		delete(bytes, allocator)
		return {}, .Shader_Not_Word_Aligned
	}
	return Shader_Bytecode{bytes = bytes, words = slice.reinterpret([]u32, bytes)}, .None
}

// Releases shader bytes. The allocator must be the one load_shader used.
destroy_shader :: proc(shader: ^Shader_Bytecode, allocator := context.allocator) {
	if shader == nil {
		return
	}
	delete(shader.bytes, allocator)
	shader^ = {}
}

// Compute pipeline plus the descriptor set layout and pipeline layout it needs.
Compute_Pipeline :: struct {
	layout:                vulkan.PipelineLayout,
	pipeline:              vulkan.Pipeline,
	descriptor_set_layout: vulkan.DescriptorSetLayout,
	bindings:              int,
	push_constant_size:    u32,
	push_descriptors:      bool,
	profile_name:          string,
}

@(private)
interned_names: map[string]struct{}
@(private)
interned_names_mutex: sync.Mutex

// intern_name returns a copy of `name` that lives until the process ends.
// Pipeline names outlive the buffers they are built in: the trace and the flight
// recorder read them at submit time. The set is bounded by the shader names.
@(private)
intern_name :: proc(name: string) -> string {
	sync.guard(&interned_names_mutex)
	context.allocator = runtime.heap_allocator()
	for known in interned_names {
		if known == name {
			return known
		}
	}
	owned, err := strings.clone(name)
	if err != nil {
		return ""
	}
	interned_names[owned] = {}
	return owned
}

// Builds a compute pipeline from SPIR-V. Bindings 0 ..< `bindings_count` are
// declared as single storage buffers; `push_const_size` bytes of push constants
// are available to the shader when non-zero.
create_compute_pipeline :: proc {
	create_named_compute_pipeline,
	create_loaded_compute_pipeline,
	create_spirv_compute_pipeline,
}

@(private)
create_named_compute_pipeline :: proc(
	ctx: ^Compute_Context,
	name: string,
	bindings_count: int,
	push_const_size: u32 = 0,
	push_descriptors: bool = false,
	extra_features: []Bento_Feature = nil,
) -> (pipeline: Compute_Pipeline, err: Vk_Error) {
	shader := load_shader(name, ctx = ctx, extra_features = extra_features) or_return
	defer destroy_shader(&shader)
	return create_loaded_compute_pipeline(ctx, shader, bindings_count, push_const_size, push_descriptors)
}

@(private)
create_spirv_compute_pipeline :: proc(
	ctx: ^Compute_Context,
	spirv: []u32,
	bindings_count: int,
	push_const_size: u32 = 0,
	push_descriptors: bool = false,
) -> (pipeline: Compute_Pipeline, err: Vk_Error) {
	return create_loaded_compute_pipeline(ctx, Shader_Bytecode{words = spirv}, bindings_count, push_const_size, push_descriptors)
}

@(private)
create_loaded_compute_pipeline :: proc(
	ctx: ^Compute_Context,
	shader: Shader_Bytecode,
	bindings_count: int,
	push_const_size: u32 = 0,
	push_descriptors: bool = false,
) -> (pipeline: Compute_Pipeline, err: Vk_Error) {
	tracy.zone("vk.pipeline_create")
	spirv := shader.words
	if len(spirv) == 0 {
		return {}, .Shader_Empty
	}
	properties := shader.properties
	if properties.entry == nil {
		properties = shader_properties(spirv)
	}
	if properties.entry == nil {
		return {}, .Shader_Read_Failed
	}
	overrides: [1]Spec_Override
	override_slice: []Spec_Override
	if shader.specialized_x != 0 {
		overrides[0] = {spec_id = 0, value = shader.specialized_x}
		override_slice = overrides[:]
	}
	if !shader_device_supported(&ctx.caps, properties, override_slice) {
		return {}, .Device_Unsupported
	}
	layout_push_size := max(push_const_size, properties.push_bytes)
	if layout_push_size > ctx.caps.max_push_constants_size {
		return {}, .Device_Unsupported
	}
	if bindings_count < 0 || bindings_count > MAX_PIPELINE_BINDINGS {
		return {}, .Invalid_Binding_Count
	}
	if u32(bindings_count) > min(ctx.caps.max_per_stage_storage_buffers, ctx.caps.max_descriptor_set_storage_buffers) {
		return {}, .Device_Unsupported
	}

	shader_module: vulkan.ShaderModule
	module_info := vulkan.ShaderModuleCreateInfo {
		sType    = .SHADER_MODULE_CREATE_INFO,
		codeSize = len(spirv) * size_of(u32),
		pCode    = raw_data(spirv),
	}
	result := vulkan.CreateShaderModule(ctx.device, &module_info, nil, &shader_module)
	ctx.last_result = result
	if result != .SUCCESS {
		return {}, .Pipeline_Create_Failed
	}
	defer vulkan.DestroyShaderModule(ctx.device, shader_module, nil)

	bindings: [MAX_PIPELINE_BINDINGS]vulkan.DescriptorSetLayoutBinding
	for index in 0 ..< bindings_count {
		bindings[index] = vulkan.DescriptorSetLayoutBinding {
			binding         = u32(index),
			descriptorType  = .STORAGE_BUFFER,
			descriptorCount = 1,
			stageFlags      = {.COMPUTE},
		}
	}
	set_layout_info := vulkan.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		bindingCount = u32(bindings_count),
		pBindings    = &bindings[0],
	}
	pipeline.profile_name = shader.name
	pipeline.push_descriptors = push_descriptors && bindings_count > 0 &&
		ctx.cmd_push_descriptor_set != nil && u32(bindings_count) <= ctx.caps.max_push_descriptors
	if pipeline.push_descriptors {
		set_layout_info.flags = {.PUSH_DESCRIPTOR}
	}
	result = vulkan.CreateDescriptorSetLayout(
		ctx.device,
		&set_layout_info,
		nil,
		&pipeline.descriptor_set_layout,
	)
	ctx.last_result = result
	if result != .SUCCESS {
		return {}, .Pipeline_Create_Failed
	}

	push_range: vulkan.PushConstantRange
	layout_info := vulkan.PipelineLayoutCreateInfo {
		sType          = .PIPELINE_LAYOUT_CREATE_INFO,
		setLayoutCount = 1,
		pSetLayouts    = &pipeline.descriptor_set_layout,
	}
	if layout_push_size > 0 {
		push_range = vulkan.PushConstantRange {
			stageFlags = {.COMPUTE},
			offset     = 0,
			size       = layout_push_size,
		}
		layout_info.pushConstantRangeCount = 1
		layout_info.pPushConstantRanges = &push_range
	}
	result = vulkan.CreatePipelineLayout(ctx.device, &layout_info, nil, &pipeline.layout)
	ctx.last_result = result
	if result != .SUCCESS {
		vulkan.DestroyDescriptorSetLayout(ctx.device, pipeline.descriptor_set_layout, nil)
		return {}, .Pipeline_Create_Failed
	}

	stage := vulkan.PipelineShaderStageCreateInfo {
		sType  = .PIPELINE_SHADER_STAGE_CREATE_INFO,
		stage  = {.COMPUTE},
		module = shader_module,
		pName  = properties.entry,
	}
	required_size: vulkan.PipelineShaderStageRequiredSubgroupSizeCreateInfo
	if shader.required_subgroup != 0 {
		required_size = {
			sType = .PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
			requiredSubgroupSize = shader.required_subgroup,
		}
		stage.pNext = &required_size
	}
	if shader.full_subgroups {
		stage.flags += {.REQUIRE_FULL_SUBGROUPS}
	}
	spec_entries: [2]vulkan.SpecializationMapEntry
	spec_values: [2]u32
	spec_count: u32
	spec_info: vulkan.SpecializationInfo
	if shader.specialized_x != 0 {
		spec_entries[spec_count] = {constantID = 0, offset = spec_count * size_of(u32), size = size_of(u32)}
		spec_values[spec_count] = shader.specialized_x
		spec_count += 1
	}
	if shader.specialized_m != 0 {
		spec_entries[spec_count] = {constantID = 1, offset = spec_count * size_of(u32), size = size_of(u32)}
		spec_values[spec_count] = shader.specialized_m
		spec_count += 1
	}
	if spec_count > 0 {
		spec_info = {
			mapEntryCount = spec_count,
			pMapEntries   = &spec_entries[0],
			dataSize      = int(spec_count) * size_of(u32),
			pData         = &spec_values[0],
		}
		stage.pSpecializationInfo = &spec_info
	}
	compute_info := vulkan.ComputePipelineCreateInfo {
		sType              = .COMPUTE_PIPELINE_CREATE_INFO,
		stage              = stage,
		layout             = pipeline.layout,
		basePipelineIndex  = -1,
	}
	when tracy.ENABLED {
		if ctx.trace.pipeline_executable_info {
			compute_info.flags = {.CAPTURE_STATISTICS_KHR}
		}
	}
	result = vulkan.CreateComputePipelines(ctx.device, ctx.pipeline_cache, 1, &compute_info, nil, &pipeline.pipeline)
	ctx.last_result = result
	if result != .SUCCESS {
		vulkan.DestroyPipelineLayout(ctx.device, pipeline.layout, nil)
		vulkan.DestroyDescriptorSetLayout(ctx.device, pipeline.descriptor_set_layout, nil)
		return {}, .Pipeline_Create_Failed
	}
	when ODIN_DEBUG && !tracy.ENABLED {
		if vulkan.SetDebugUtilsObjectNameEXT != nil {
			name_info := vulkan.DebugUtilsObjectNameInfoEXT {
				sType        = .DEBUG_UTILS_OBJECT_NAME_INFO_EXT,
				objectType   = .PIPELINE,
				objectHandle = u64(pipeline.pipeline),
				pObjectName  = strings.clone_to_cstring(pipeline.profile_name, context.temp_allocator),
			}
			_ = vulkan.SetDebugUtilsObjectNameEXT(ctx.device, &name_info)
		}
	}
	gpu_trace_pipeline(ctx, pipeline.pipeline, pipeline.profile_name)
	ctx.pipelines_created += 1

	pipeline.bindings = bindings_count
	pipeline.push_constant_size = push_const_size
	return pipeline, .None
}

// Destroys the pipeline, its layout and its descriptor set layout.
destroy_compute_pipeline :: proc(ctx: ^Compute_Context, pipeline: ^Compute_Pipeline) {
	if pipeline == nil || submission_wait_failed(ctx) {
		return
	}
	if pipeline.pipeline != 0 {
		vulkan.DestroyPipeline(ctx.device, pipeline.pipeline, nil)
	}
	if pipeline.layout != 0 {
		vulkan.DestroyPipelineLayout(ctx.device, pipeline.layout, nil)
	}
	if pipeline.descriptor_set_layout != 0 {
		vulkan.DestroyDescriptorSetLayout(ctx.device, pipeline.descriptor_set_layout, nil)
	}
	pipeline^ = {}
}

// Allocates one descriptor set shaped by `pipeline` from the context's pool.
allocate_descriptor_set :: proc(
	ctx: ^Compute_Context,
	pipeline: ^Compute_Pipeline,
) -> (set: vulkan.DescriptorSet, err: Vk_Error) {
	if pipeline.push_descriptors {
		return {}, .Descriptor_Set_Allocate_Failed
	}
	allocate_info := vulkan.DescriptorSetAllocateInfo {
		sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
		descriptorPool     = ctx.descriptor_pool,
		descriptorSetCount = 1,
		pSetLayouts        = &pipeline.descriptor_set_layout,
	}
	result := vulkan.AllocateDescriptorSets(ctx.device, &allocate_info, &set)
	ctx.last_result = result
	if result != .SUCCESS {
		return {}, .Descriptor_Set_Allocate_Failed
	}
	return set, .None
}

// A byte window of a buffer bound as one storage-buffer descriptor.
// `size` of zero means "from `offset` to the end of the buffer".
Buffer_Range :: struct {
	buffer: ^Buffer,
	offset: u64,
	size:   u64,
}

// Resolves `range` to a concrete byte size and checks its bounds and alignment
// against the device's storage-buffer limits.
resolve_buffer_range :: proc(range: Buffer_Range, caps: Device_Caps) -> (size: u64, err: Vk_Error) {
	if range.buffer == nil || range.buffer.handle == 0 {
		return 0, .Invalid_Buffer_Size
	}
	if range.offset >= range.buffer.size {
		return 0, .Buffer_Too_Small
	}
	alignment := caps.min_storage_buffer_offset_alignment
	if alignment != 0 && (range.buffer.base+range.offset) % alignment != 0 {
		return 0, .Misaligned_Buffer_Offset
	}
	size = range.size
	if size == 0 {
		size = range.buffer.size - range.offset
	}
	if size > range.buffer.size - range.offset {
		return 0, .Buffer_Too_Small
	}
	if caps.max_storage_buffer_range != 0 && size > u64(caps.max_storage_buffer_range) {
		return 0, .Buffer_Too_Small
	}
	return size, .None
}

// Points binding `i` at `ranges[i]` as a storage buffer. Every range is
// validated before any descriptor is written.
update_descriptor_ranges :: proc(
	ctx: ^Compute_Context,
	set: vulkan.DescriptorSet,
	ranges: []Buffer_Range,
	first_binding: u32 = 0,
) -> Vk_Error {
	if len(ranges) == 0 {
		return .None
	}
	if first_binding > MAX_PIPELINE_BINDINGS || len(ranges) > MAX_PIPELINE_BINDINGS-int(first_binding) {
		return .Invalid_Binding_Count
	}

	infos: [MAX_PIPELINE_BINDINGS]vulkan.DescriptorBufferInfo
	writes: [MAX_PIPELINE_BINDINGS]vulkan.WriteDescriptorSet
	if err := prepare_descriptor_infos(ctx, ranges, infos[:len(ranges)]); err != .None {
		return err
	}
	for index in 0 ..< len(ranges) {
		writes[index] = vulkan.WriteDescriptorSet {
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = set,
			dstBinding      = first_binding + u32(index),
			dstArrayElement = 0,
			descriptorCount = 1,
			descriptorType  = .STORAGE_BUFFER,
			pBufferInfo     = &infos[index],
		}
	}
	vulkan.UpdateDescriptorSets(ctx.device, u32(len(ranges)), &writes[0], 0, nil)
	return .None
}

@(private)
prepare_descriptor_infos :: proc(
	ctx: ^Compute_Context,
	ranges: []Buffer_Range,
	infos: []vulkan.DescriptorBufferInfo,
) -> Vk_Error {
	for range, index in ranges {
		size, err := resolve_buffer_range(range, ctx.caps)
		if err != .None {
			return err
		}
		infos[index] = vulkan.DescriptorBufferInfo {
			buffer = range.buffer.handle,
			offset = vulkan.DeviceSize(range.buffer.base+range.offset),
			range  = vulkan.DeviceSize(size),
		}
	}
	return .None
}

// Points binding `i` at `buffers[i]` as a whole-buffer storage buffer. Fails
// with `Buffer_Too_Small` when a buffer exceeds maxStorageBufferRange.
update_descriptor_buffers :: proc(
	ctx: ^Compute_Context,
	set: vulkan.DescriptorSet,
	buffers: []^Buffer,
) -> Vk_Error {
	if len(buffers) == 0 {
		return .None
	}
	if len(buffers) > MAX_PIPELINE_BINDINGS {
		return .Invalid_Binding_Count
	}
	ranges: [MAX_PIPELINE_BINDINGS]Buffer_Range
	for buffer, index in buffers {
		ranges[index] = Buffer_Range{buffer = buffer}
	}
	return update_descriptor_ranges(ctx, set, ranges[:len(buffers)])
}
