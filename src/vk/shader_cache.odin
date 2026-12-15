package vk

// Runtime shader recipes are embedded from build/shader-recipes; rebuild this
// package when the bundle changes (embedded recipes hash).

import "core:fmt"
import "core:mem"
import "core:path/filepath"
import "core:slice"
import "core:strings"

RUNTIME_SHADERS :: #config(TERNSHIFT_RUNTIME_SHADERS, false)

when RUNTIME_SHADERS {
	@(private)
	bundle := #load_directory("../../build/shader-recipes/bundle")
}

@(private)
shader_asset :: proc(name: string) -> []u8 {
	when RUNTIME_SHADERS {
		for asset in bundle {
			if asset.name == name {
				return asset.data
			}
		}
	}
	return nil
}

@(private)
runtime_shader :: proc(
	name: string,
	ctx: ^Compute_Context,
	allocator: mem.Allocator,
) -> (shader: Shader_Bytecode, err: Vk_Error) {
	data := shader_asset(fmt.tprintf("%s.recipe", name))
	if len(data) == 0 {
		return {}, .Shader_Not_Found
	}
	if len(data) < 65 || data[64] != '\n' || strings.contains(string(data[:64]), "/") {
		return {}, .Shader_Read_Failed
	}
	target := shader_target(&ctx.caps)
	path := ""
	if !ctx.disk_cache_disabled && ctx.pipeline_cache_path != "" {
		path = shader_path_for(filepath.dir(ctx.pipeline_cache_path), fmt.tprintf("shaders/%s-%s.bin", target, string(data[:64])))
		if cached, ok := read_pipeline_cache_file(path, allocator, checksum = true); ok {
			if len(cached) > 20 && len(cached) % 4 == 0 {
				return {bytes = cached, words = slice.reinterpret([]u32, cached)}, .None
			}
			delete(cached, allocator)
		}
	}
	bytes := compile_shader(name, string(data[65:]), target, allocator) or_return
	if path != "" {
		write_pipeline_cache_file(path, bytes, checksum = true)
	}
	return {bytes = bytes, words = slice.reinterpret([]u32, bytes)}, .None
}

@(private)
compile_shader :: proc(name, recipe, target: string, allocator: mem.Allocator) -> ([]u8, Vk_Error) {
	compiler := embedded_bento()
	options := Bento_Spirv_Options{
		environment = fmt.tprintf("vulkan%s", target),
		flags = {.Opt, .Math_Contract},
	}
	if target == "1.4" {
		options.flags += {.Vk_Subgroup_Rotate, .Vk_Signed_Zero_Inf_Nan_Preserve}
	}
	modules := make([dynamic][]u8, context.temp_allocator)
	features := make([dynamic]Bento_Feature, context.temp_allocator)
	remaining := recipe
	for arg in strings.split_iterator(&remaining, "\n") {
		if arg == "" {
			continue
		} else if strings.has_prefix(arg, "--entry=") {
			options.entry = strings.trim_prefix(arg, "--entry=")
		} else if strings.has_prefix(arg, "--feature=") {
			value := strings.trim_prefix(arg, "--feature=")
			feature, _ := strings.split_iterator(&value, ".")
			field, _ := strings.split_iterator(&value, "=")
			if feature == "" || field == "" || value == "" {
				return nil, .Shader_Read_Failed
			}
			append(&features, Bento_Feature{feature, field, value})
		} else {
			module := shader_asset(arg)
			if len(module) == 0 {
				return nil, .Shader_Not_Found
			}
			append(&modules, module)
		}
	}
	options.features = features[:]
	bytes, diagnostics, err := bento_link_spirv(&compiler, modules[:], options, allocator)
	defer delete(diagnostics, allocator)
	if err != .None {
		fmt.eprintfln("Failed to compile %s for Vulkan %s (%v): %s", name, target, err, diagnostics)
		return nil, .Shader_Read_Failed
	}
	return bytes, .None
}
