package vk

// Runtime shader recipes are embedded from build/shader-recipes; rebuild this
// package when the bundle changes (embedded recipes hash).

import "core:crypto/sha2"
import "core:encoding/hex"
import "core:fmt"
import "core:mem"
import "core:path/filepath"
import "core:slice"
import "core:strings"
import tracy "../tracy"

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
Shader_Recipe :: struct {
	body, digest: string,
}

@(private)
shader_recipe :: proc(name: string) -> (Shader_Recipe, Vk_Error) {
	data := shader_asset(fmt.tprintf("%s.recipe", name))
	if len(data) == 0 {
		return {}, .Shader_Not_Found
	}
	if len(data) < 65 || data[64] != '\n' || strings.contains(string(data[:64]), "/") {
		return {}, .Shader_Read_Failed
	}
	return {body = string(data[65:]), digest = string(data[:64])}, .None
}

@(private)
runtime_shader :: proc(
	name: string,
	recipe: Shader_Recipe,
	ctx: ^Compute_Context,
	allocator: mem.Allocator,
	extra_features: []Bento_Feature,
	width: string,
) -> (shader: Shader_Bytecode, err: Vk_Error) {
	target := shader_target(&ctx.caps)
	flags := shader_gen_flags(&ctx.caps)
	digest := recipe.digest
	features: []Bento_Feature
	if len(extra_features) > 0 || width != "" {
		features = shader_features(recipe.body, extra_features) or_return
		for &feature in features {
			if feature.feature == "subgroups::SubgroupSpec" && feature.field == "Width" && width != "" {
				feature.value = width
			}
		}
		digest = shader_feature_digest(digest, features)
	}
	path := ""
	if !ctx.disk_cache_disabled && ctx.pipeline_cache_path != "" {
		path = shader_path_for(filepath.dir(ctx.pipeline_cache_path), fmt.tprintf("shaders/%s-%08x-%s.bin", target, transmute(u32)flags, digest))
		if cached, ok := read_pipeline_cache_file(path, allocator, checksum = true); ok {
			if len(cached) > 20 && len(cached) % 4 == 0 {
				return {bytes = cached, words = slice.reinterpret([]u32, cached)}, .None
			}
			delete(cached, allocator)
		}
	}
	bytes := compile_shader(name, recipe.body, target, flags, allocator, features) or_return
	if path != "" {
		write_pipeline_cache_file(path, bytes, checksum = true)
	}
	return {bytes = bytes, words = slice.reinterpret([]u32, bytes)}, .None
}

@(private)
shader_features :: proc(recipe: string, extra_features: []Bento_Feature) -> ([]Bento_Feature, Vk_Error) {
	features := make([dynamic]Bento_Feature, context.temp_allocator)
	remaining := recipe
	for arg in strings.split_iterator(&remaining, "\n") {
		if !strings.has_prefix(arg, "--feature=") {
			continue
		}
		value := strings.trim_prefix(arg, "--feature=")
		feature, _ := strings.split_iterator(&value, ".")
		field, _ := strings.split_iterator(&value, "=")
		if feature == "" || field == "" || value == "" {
			return nil, .Shader_Read_Failed
		}
		append(&features, Bento_Feature{feature, field, value})
	}
	overrides: for extra in extra_features {
		if extra.feature == "" || extra.field == "" || extra.value == "" {
			return nil, .Shader_Read_Failed
		}
		for &current in features {
			if current.feature == extra.feature && current.field == extra.field {
				current.value = extra.value
				continue overrides
			}
		}
		append(&features, extra)
	}
	return features[:], .None
}

@(private)
shader_feature_digest :: proc(recipe_digest: string, features: []Bento_Feature) -> string {
	ordered := slice.clone(features, context.temp_allocator)
	slice.sort_by(ordered, proc(left, right: Bento_Feature) -> bool {
		return left.feature == right.feature ? left.field < right.field : left.feature < right.feature
	})
	hash: sha2.Context_256
	sha2.init_256(&hash)
	sha2.update(&hash, transmute([]u8)recipe_digest)
	for feature in ordered {
		for part in ([3]string{feature.feature, feature.field, feature.value}) {
			size := [1]u64le{u64le(len(part))}
			sha2.update(&hash, slice.to_bytes(size[:]))
			sha2.update(&hash, transmute([]u8)part)
		}
	}
	digest: [sha2.DIGEST_SIZE_256]u8
	sha2.final(&hash, digest[:])
	return string(hex.encode(digest[:], context.temp_allocator))
}

@(private)
compile_shader :: proc(
	name, recipe, target: string,
	flags: Bento_Gen_Flags,
	allocator: mem.Allocator,
	features: []Bento_Feature = nil,
) -> (spirv: []u8, shader_err: Vk_Error) {
	tracy.zone("vk.compile_shader")
	compiler := embedded_bento()
	options := Bento_Spirv_Options{
		environment = fmt.tprintf("vulkan%s", target),
		flags = flags,
		features = features,
	}
	if len(features) == 0 {
		options.features = shader_features(recipe, nil) or_return
	}
	modules := make([dynamic][]u8, context.temp_allocator)
	remaining := recipe
	for arg in strings.split_iterator(&remaining, "\n") {
		if arg == "" || strings.has_prefix(arg, "--feature=") || strings.has_prefix(arg, "--workgroup-x=") {
			continue
		} else if strings.has_prefix(arg, "--entry=") {
			options.entry = strings.trim_prefix(arg, "--entry=")
		} else {
			module := shader_asset(arg)
			if len(module) == 0 {
				return nil, .Shader_Not_Found
			}
			append(&modules, module)
		}
	}
	bytes, diagnostics, err := bento_link_spirv(&compiler, modules[:], options, allocator)
	defer delete(diagnostics, allocator)
	if err != .None {
		fmt.eprintfln("Failed to compile %s for Vulkan %s (%v): %s", name, target, err, diagnostics)
		return nil, .Shader_Read_Failed
	}
	return bytes, .None
}
