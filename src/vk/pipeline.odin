package vk

import "core:os"
import "core:path/filepath"
import "base:runtime"
import "core:slice"
import "vendor:vulkan"

// Storage-buffer bindings one pipeline can declare, matching
// MAX_PIPELINE_BINDINGS in the descriptor helpers.
MAX_PIPELINE_BINDINGS :: 16

// Directories searched for compiled shaders, relative to the working directory.
// `mise run shaders` writes to <repo>/build/shaders. load_shader also walks
// the working directory's ancestors and the executable's ancestors (see
// try_shader), so a binary run from any subdirectory works.
@(rodata)
SHADER_DIRECTORIES := [4]string {
	"build/shaders",
	"../build/shaders",
	"../../build/shaders",
	"../../../build/shaders",
}

// Directory this package was compiled from (src/vk). `#file` bakes the
// source path in; load_shader walks its ancestors, so the shader directory
// travels with the checkout even when the process runs from an unrelated
// working directory (worktrees, test harnesses). Empty if the source path was
// relative at build time.
@(private)
SHADER_SOURCE_ROOT :: #directory

// Compiled SPIR-V as read from disk. `bytes` owns the allocation; `words` is a
// view of the same memory, word aligned for vkCreateShaderModule.
Shader_Bytecode :: struct {
	bytes: []u8,
	words: []u32,
}

// Loads `<name>` (for example "lfm3_vec_add.spv") from the first shader directory
// that has it. Allocates with `context.allocator`; release with destroy_shader.
load_shader :: proc(name: string, allocator := context.allocator) -> (shader: Shader_Bytecode, err: Vk_Error) {
	for directory in SHADER_DIRECTORIES {
		if found, found_err := try_shader(directory, name, allocator); found_err == .None {
			return found, .None
		} else if found_err != .Shader_Not_Found {
			return {}, found_err
		}
	}
	if len(SHADER_SOURCE_ROOT) > 0 {
		if found, found_err := find_shader_upward(SHADER_SOURCE_ROOT, name, allocator); found_err == .None {
			return found, .None
		} else if found_err != .Shader_Not_Found {
			return {}, found_err
		}
	}
	// Fallbacks that do not depend on cwd depth: walk the working directory and
	// the executable's directory, checking <dir>/build/shaders at each level.
	// A fresh worktree run as `odin test src/model` (cwd anywhere) then finds
	// the .spv that `mise run shaders` wrote under its own build/, instead of
	// only the first three ancestor levels SHADER_DIRECTORIES covers.
	if cwd, cwd_err := os.get_working_directory(context.temp_allocator); cwd_err == nil && len(cwd) > 0 {
		if found, found_err := find_shader_upward(cwd, name, allocator); found_err == .None {
			return found, .None
		} else if found_err != .Shader_Not_Found {
			return {}, found_err
		}
	}
	if exe, exe_err := os.get_executable_path(context.temp_allocator); exe_err == nil && len(exe) > 0 {
		exe_dir := filepath.dir(exe)
		if found, found_err := find_shader_upward(exe_dir, name, allocator); found_err == .None {
			return found, .None
		} else if found_err != .Shader_Not_Found {
			return {}, found_err
		}
	}
	return {}, .Shader_Not_Found
}

// try_shader reads `<directory>/<name>`, or `<directory>/build/shaders/<name>`
// when `directory` is a repo root. It returns .Shader_Not_Found when neither
// exists; other errors (empty, misaligned) are terminal.
@(private)
try_shader :: proc(directory: string, name: string, allocator: runtime.Allocator) -> (Shader_Bytecode, Vk_Error) {
	if len(directory) == 0 {
		return {}, .Shader_Not_Found
	}
	suffixes := [2]string{"", "build/shaders"}
	for suffix in suffixes {
		full_path, join_err := filepath.join({directory, suffix, name}, context.temp_allocator)
		if join_err != nil {
			continue
		}
		bytes, read_err := os.read_entire_file(full_path, allocator)
		if read_err != nil {
			continue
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
	return {}, .Shader_Not_Found
}

// find_shader_upward checks `start` and each parent for build/shaders/<name>.
@(private)
find_shader_upward :: proc(start: string, name: string, allocator: runtime.Allocator) -> (Shader_Bytecode, Vk_Error) {
	dir := start
	for {
		if found, err := try_shader(dir, name, allocator); err == .None {
			return found, .None
		} else if err != .Shader_Not_Found {
			return {}, err
		}
		parent := filepath.dir(dir)
		if parent == dir || len(parent) == 0 {
			return {}, .Shader_Not_Found
		}
		dir = parent
	}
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
}

// Builds a compute pipeline from SPIR-V. Bindings 0 ..< `bindings_count` are
// declared as single storage buffers; `push_const_size` bytes of push constants
// are available to the shader when non-zero.
create_compute_pipeline :: proc(
	ctx: ^Compute_Context,
	spirv: []u32,
	bindings_count: int,
	push_const_size: u32 = 0,
) -> (pipeline: Compute_Pipeline, err: Vk_Error) {
	if len(spirv) == 0 {
		return {}, .Shader_Empty
	}
	if bindings_count < 0 || bindings_count > MAX_PIPELINE_BINDINGS {
		return {}, .Invalid_Binding_Count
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
	if push_const_size > 0 {
		push_range = vulkan.PushConstantRange {
			stageFlags = {.COMPUTE},
			offset     = 0,
			size       = push_const_size,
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
		pName  = "main",
	}
	compute_info := vulkan.ComputePipelineCreateInfo {
		sType              = .COMPUTE_PIPELINE_CREATE_INFO,
		stage              = stage,
		layout             = pipeline.layout,
		basePipelineIndex  = -1,
	}
	result = vulkan.CreateComputePipelines(ctx.device, ctx.pipeline_cache, 1, &compute_info, nil, &pipeline.pipeline)
	ctx.last_result = result
	if result != .SUCCESS {
		vulkan.DestroyPipelineLayout(ctx.device, pipeline.layout, nil)
		vulkan.DestroyDescriptorSetLayout(ctx.device, pipeline.descriptor_set_layout, nil)
		return {}, .Pipeline_Create_Failed
	}
	ctx.pipelines_created += 1

	pipeline.bindings = bindings_count
	pipeline.push_constant_size = push_const_size
	return pipeline, .None
}

// Destroys the pipeline, its layout and its descriptor set layout.
destroy_compute_pipeline :: proc(ctx: ^Compute_Context, pipeline: ^Compute_Pipeline) {
	if pipeline == nil {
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

// Points binding `i` at `buffers[i]` as a whole-buffer storage buffer.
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

	infos: [MAX_PIPELINE_BINDINGS]vulkan.DescriptorBufferInfo
	writes: [MAX_PIPELINE_BINDINGS]vulkan.WriteDescriptorSet
	for buffer, index in buffers {
		infos[index] = vulkan.DescriptorBufferInfo {
			buffer = buffer.handle,
			offset = 0,
			range  = vulkan.DeviceSize(buffer.size),
		}
		writes[index] = vulkan.WriteDescriptorSet {
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = set,
			dstBinding      = u32(index),
			dstArrayElement = 0,
			descriptorCount = 1,
			descriptorType  = .STORAGE_BUFFER,
			pBufferInfo     = &infos[index],
		}
	}
	vulkan.UpdateDescriptorSets(ctx.device, u32(len(buffers)), &writes[0], 0, nil)
	return .None
}
