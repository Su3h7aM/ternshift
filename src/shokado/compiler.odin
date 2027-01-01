package shokado

import "core:fmt"
import "core:hash"
import "core:mem"
import "core:os"
import "core:slice"
import "core:strings"
import "bento"
import "ir"
import "link"
import "sbc"
import "spirv"

VERSION :: "0.1.1-odin"

SPIRV_MAGIC :: u32(0x07230203)

Error :: enum u8 {
	None,
	Compile_Failed,
	Decode_Failed,
	Link_Failed,
	Specialize_Failed,
	Interface_Failed,
	Lower_Failed,
	Emit_Failed,
	Invalid_SPIRV,
	Out_Of_Memory,
}

// module_name returns the module name of a source or file name: the last path
// element without its extension.
module_name :: proc(name: string) -> string {
	base := name
	if slash := strings.last_index_any(base, "/\\"); slash >= 0 { base = base[slash + 1:] }
	if dot := strings.last_index_byte(base, '.'); dot > 0 { base = base[:dot] }
	return base
}

// module_id derives the IR module ID of a module from its name, so that
// separately compiled modules agree on the IDs imports refer to.
module_id :: proc(name: string) -> ir.Module_Id {
	id := hash.fnv32a(transmute([]u8)name) & 0x7fff_ffff
	return ir.Module_Id(max(id, 1))
}

// decode_verified decodes an SBC module directly into out (which must stay at
// its final address because its arena allocator references out.arena) and
// verifies it in .Mixed mode. On failure out is destroyed and diagnostics
// contains the reason.
@(private)
decode_verified :: proc(
	bytes: []u8,
	out: ^ir.Module,
	diagnostics: ^ir.Diagnostics,
	allocator: mem.Allocator,
	label: string,
) -> bool {
	decode_err := sbc.decode(bytes, out, allocator)
	if decode_err != .None {
		ir.diagnostic_addf(diagnostics, .Error, {}, "cannot decode '%s': %v", label, decode_err)
		return false
	}
	if !ir.verify_module(out, diagnostics, .Mixed, allocator) {
		ir.module_destroy(out)
		return false
	}
	return true
}

@(private)
Import_State :: struct {
	allocator: mem.Allocator,
	imports: [][]u8,
	dirs: []string,
	loaded: [dynamic]Loaded_Import,
	diagnostics: ^ir.Diagnostics,
}

@(private)
Loaded_Import :: struct {
	name: string,
	module: ^ir.Module,
}

@(private)
load_import :: proc(data: rawptr, name: string) -> (^ir.Module, bool) {
	state := (^Import_State)(data)
	for item in state.loaded {
		if item.name == name { return item.module, true }
	}
	allocator := state.allocator
	for bytes in state.imports {
		stored := new(ir.Module, allocator)
		err := sbc.decode(bytes, stored, allocator)
		if err != .None {
			free(stored, allocator)
			continue
		}
		if stored.id != module_id(name) {
			ir.module_destroy(stored)
			free(stored, allocator)
			continue
		}
		if !ir.verify_module(stored, state.diagnostics, .Mixed, allocator) {
			ir.module_destroy(stored)
			free(stored, allocator)
			return nil, false
		}
		append(&state.loaded, Loaded_Import{strings.clone(name, allocator), stored})
		return stored, true
	}
	for dir in state.dirs {
		path := fmt.tprintf("%s/%s.sbc", dir, name)
		bytes, read_err := os.read_entire_file(path, allocator)
		if read_err != nil { continue }
		defer delete(bytes, allocator)
		stored := new(ir.Module, allocator)
		if !decode_verified(bytes, stored, state.diagnostics, allocator, path) {
			free(stored, allocator)
			return nil, false
		}
		append(&state.loaded, Loaded_Import{strings.clone(name, allocator), stored})
		return stored, true
	}
	return nil, false
}

// compile_sbc compiles one Bento module to `.sbc` bytes. The name is a source
// name or path that diagnostics show and that gives the module its name. Import
// names resolve against the `.sbc` modules in imports (matched by the module ID
// their name gives), then against `<dir>/<module>.sbc` in import_dirs. The caller owns
// sbc_bytes and diagnostics.
compile_sbc :: proc(
	name: string,
	source: string,
	imports: [][]u8 = nil,
	import_dirs: []string = nil,
	allocator := context.allocator,
) -> (sbc_bytes: []u8, diagnostics: string, err: Error) {
	collected: ir.Diagnostics
	ir.diagnostics_init(&collected, allocator)
	defer ir.diagnostics_destroy(&collected)
	state := Import_State{
		allocator = allocator, imports = imports, dirs = import_dirs,
		loaded = make([dynamic]Loaded_Import, allocator), diagnostics = &collected,
	}
	defer {
		for item in state.loaded {
			ir.module_destroy(item.module)
			free(item.module, allocator)
			delete(item.name, allocator)
		}
		delete(state.loaded)
	}
	registry: bento.Registry
	bento.registry_init(&registry, allocator)
	defer bento.registry_destroy(&registry)
	registry.next_module = u32(module_id(module_name(name))) - 1

	module, ok := bento.compile_source(name, source, {
		provider = {&state, load_import}, registry = &registry, diagnostics = &collected,
	}, allocator)
	if !ok { return nil, format_diagnostics(&collected, allocator), .Compile_Failed }
	defer bento.compile_destroy(module, allocator)
	// A parse error can leave a module that still checks.
	if collected.error_count > 0 { return nil, format_diagnostics(&collected, allocator), .Compile_Failed }
	encoded, encode_err := sbc.encode(module, allocator)
	diagnostics = format_diagnostics(&collected, allocator)
	if encode_err != .None {
		delete(diagnostics, allocator)
		return nil, fmt.aprintf("cannot encode '%s': %v\n", name, encode_err, allocator = allocator), .Compile_Failed
	}
	return encoded, diagnostics, .None
}

@(private)
format_diagnostics :: proc(diagnostics: ^ir.Diagnostics, allocator := context.allocator) -> string {
	return ir.diagnostics_format(diagnostics, allocator)
}

@(private)
fail :: proc(diagnostics: ^ir.Diagnostics, allocator: mem.Allocator, err: Error) -> (spirv_bytes: []u8, text: string, error: Error) {
	return nil, format_diagnostics(diagnostics, allocator), err
}

@(private)
parse_environment :: proc(text: string) -> (spirv.Vulkan_Version, bool) {
	switch text {
	case "", "vulkan1.2": return .V1_2, true
	case "vulkan1.3": return .V1_3, true
	case "vulkan1.4": return .V1_4, true
	}
	return .V1_2, false
}

@(private)
spirv_options :: proc(version: spirv.Vulkan_Version, flags: Gen_Flags) -> spirv.Target_Options {
	return {
		vulkan = version,
		scalar_block_layout = .Vk_Scalar_Block_Layout in flags,
		integer_dot_product = .Vk_Integer_Dot_Product in flags,
		trinary_minmax = .Vk_Trinary_Minmax in flags,
		subgroup_rotate = .Vk_Subgroup_Rotate in flags,
		mixed_float_dot_product = .Vk_Mixed_Float_Dot_Product in flags,
		atomic_float = .Vk_Atomic_Float in flags,
		signed_zero_inf_nan_preserve = .Vk_Signed_Zero_Inf_Nan_Preserve in flags,
		float_controls2 = .Vk_Float_Controls2 in flags,
		maintenance4 = .Vk_Maintenance4 in flags,
		zero_initialize_workgroup_memory = .Vk_Zero_Init_Workgroup_Memory in flags,
		expect_assume = .Vk_Expect_Assume in flags,
	}
}

// Operations the Vulkan environment lacks are rewritten into simpler ones.
// Dynamic indexing of arrays and matrices is always rewritten.
@(private)
lowering_flags :: proc(enabled: spirv.Target_Options) -> link.Lower_Flags {
	flags := link.Lower_Flags{.Integer_Dot_Product, .Trinary_Minmax, .Subgroup_Rotate, .Dynamic_Aggregate_Index, .Mixed_Float_Dot_Product}
	native: link.Lower_Flags
	if enabled.integer_dot_product { native += {.Integer_Dot_Product} }
	if enabled.trinary_minmax { native += {.Trinary_Minmax} }
	if enabled.subgroup_rotate { native += {.Subgroup_Rotate} }
	if enabled.mixed_float_dot_product { native += {.Mixed_Float_Dot_Product} }
	return link.lower_flags(flags, {}, {}, native, {})
}

// feature_matches reports whether an IR feature name answers to an override.
// Bento names a feature field "module::Feature.Field" in every module that uses
// it. A scalar or enum feature has no field, so its name is "module::Feature".
@(private)
feature_matches :: proc(name: string, override: Feature_Override) -> bool {
	suffix := override.feature if override.field == "" else strings.concatenate({override.feature, ".", override.field}, context.temp_allocator)
	if override.module != "" { return name == strings.concatenate({override.module, "::", suffix}, context.temp_allocator) }
	return name == suffix || strings.has_suffix(name, strings.concatenate({"::", suffix}, context.temp_allocator))
}

// bind_features turns textual overrides into linker bindings, one for each
// module that holds a matching feature. A feature that is not named by module
// can also be a struct whose field the override names.
@(private)
bind_features :: proc(
	overrides: []Feature_Override,
	modules: []^ir.Module,
	diagnostics: ^ir.Diagnostics,
	allocator: mem.Allocator,
) -> (bindings: []link.Feature_Binding, ok: bool) {
	list := make([dynamic]link.Feature_Binding, allocator)
	defer if !ok { delete(list) }
	for override in overrides {
		value := feature_value(override.value)
		found := false
		for module in modules {
			for feature in module.features {
				name := ir.name_get(module, feature.name)
				if feature_matches(name, override) {
					found = true
					append(&list, link.Feature_Binding{module.id, name, "", value})
				} else if override.module == "" && name == override.feature && override.field != "" {
					found = true
					append(&list, link.Feature_Binding{module.id, name, override.field, value})
				}
			}
		}
		if !found {
			ir.diagnostic_addf(diagnostics, .Error, {}, "undeclared feature '%s%s%s%s%s'", override.module,
				"::" if override.module != "" else "", override.feature, "." if override.field != "" else "", override.field)
			return nil, false
		}
	}
	return list[:], true
}

// apply_default_math gives unannotated code the default math flags of the build.
@(private)
apply_default_math :: proc(mod: ^ir.Module, flags: Gen_Flags) {
	defaults: ir.Math_Flags
	if .Math_All in flags {
		defaults = ~ir.Math_Flags{}
	} else if .Math_Contract in flags {
		defaults = {.Allow_Contract}
	}
	if defaults == {} { return }
	for function in mod.functions {
		has_inherited := false
		for inst in function.instructions {
			if !inst.tombstone && inst.math_policy == .Inherited {
				has_inherited = true
				break
			}
		}
		if !has_inherited { continue }
		function.math += defaults
	}
}

// link_spirv links `.sbc` modules, specializes the selected entry with the
// feature overrides, optimizes, lowers for the Vulkan environment and emits
// SPIR-V. The caller owns spirv_bytes and diagnostics.
link_spirv :: proc(
	modules: [][]u8,
	opts: Link_Options = {},
	allocator := context.allocator,
) -> (spirv_bytes: []u8, diagnostics: string, err: Error) {
	collected: ir.Diagnostics
	ir.diagnostics_init(&collected, allocator)
	defer ir.diagnostics_destroy(&collected)
	if len(modules) == 0 {
		ir.diagnostic_add(&collected, .Error, {}, "no input modules")
		return fail(&collected, allocator, .Link_Failed)
	}
	decoded := make([]ir.Module, len(modules), allocator)
	count := 0
	defer {
		for index in 0 ..< count { ir.module_destroy(&decoded[index]) }
		delete(decoded, allocator)
	}
	for bytes, index in modules {
		label := fmt.tprintf("module %d", index)
		if !decode_verified(bytes, &decoded[index], &collected, allocator, label) {
			return fail(&collected, allocator, .Decode_Failed)
		}
		count += 1
	}
	inputs := make([]^ir.Module, len(decoded), allocator)
	defer delete(inputs, allocator)
	for &module, index in decoded { inputs[index] = &module }

	return link_decoded(inputs, opts, allocator)
}

// resolve_workgroup_x links and specializes the selected entry point and
// returns its X workgroup size. It returns 0 if the X dimension is a
// specialization constant or not a compute entry point.
resolve_workgroup_x :: proc(
	modules: [][]u8,
	opts: Link_Options = {},
	allocator := context.allocator,
) -> (workgroup_x: u32, diagnostics: string, err: Error) {
	collected: ir.Diagnostics
	ir.diagnostics_init(&collected, allocator)
	defer ir.diagnostics_destroy(&collected)
	if len(modules) == 0 {
		ir.diagnostic_add(&collected, .Error, {}, "no input modules")
		return 0, format_diagnostics(&collected, allocator), .Link_Failed
	}
	decoded := make([]ir.Module, len(modules), allocator)
	count := 0
	defer {
		for index in 0 ..< count { ir.module_destroy(&decoded[index]) }
		delete(decoded, allocator)
	}
	for bytes, index in modules {
		label := fmt.tprintf("module %d", index)
		if !decode_verified(bytes, &decoded[index], &collected, allocator, label) {
			return 0, format_diagnostics(&collected, allocator), .Decode_Failed
		}
		count += 1
	}
	inputs := make([]^ir.Module, len(decoded), allocator)
	defer delete(inputs, allocator)
	for &module, index in decoded { inputs[index] = &module }

	bindings, bound := bind_features(opts.features, inputs, &collected, allocator)
	if !bound { return 0, format_diagnostics(&collected, allocator), .Link_Failed }
	defer delete(bindings, allocator)
	link_options := link.Link_Options{entry = opts.entry, export_name = opts.export_name, features = bindings}

	resolved: ir.Module
	if !link.resolve_modules(inputs, link_options, &resolved, &collected, allocator) {
		return 0, format_diagnostics(&collected, allocator), .Link_Failed
	}
	linked: ir.Module
	ok := link.specialize_module(&resolved, link_options, &linked, &collected, allocator)
	ir.module_destroy(&resolved)
	if !ok { return 0, format_diagnostics(&collected, allocator), .Specialize_Failed }
	defer ir.module_destroy(&linked)

	if len(linked.entry_points) == 0 {
		ir.diagnostic_add(&collected, .Error, {}, "linked module has no entry point")
		return 0, format_diagnostics(&collected, allocator), .Specialize_Failed
	}
	if size, is_lit := linked.entry_points[0].workgroup_size[0].(u32); is_lit {
		return size, format_diagnostics(&collected, allocator), .None
	}
	return 0, format_diagnostics(&collected, allocator), .None
}

// link_decoded runs the link, specialize, optimize, lower and emit stages on
// decoded modules. It only reads inputs, so concurrent calls may share them.
@(private)
link_decoded :: proc(
	inputs: []^ir.Module,
	opts: Link_Options,
	allocator: mem.Allocator,
) -> (spirv_bytes: []u8, diagnostics: string, err: Error) {
	collected: ir.Diagnostics
	ir.diagnostics_init(&collected, allocator)
	defer ir.diagnostics_destroy(&collected)
	version, valid := parse_environment(opts.environment)
	if !valid {
		ir.diagnostic_addf(&collected, .Error, {}, "unknown environment '%s' (want vulkan1.2, vulkan1.3 or vulkan1.4)", opts.environment)
		return fail(&collected, allocator, .Link_Failed)
	}
	target_options := spirv_options(version, opts.flags)
	target, target_valid := spirv.resolve_target(target_options)
	if !target_valid {
		ir.diagnostic_add(&collected, .Error, {}, "invalid target environment")
		return fail(&collected, allocator, .Link_Failed)
	}

	bindings, bound := bind_features(opts.features, inputs, &collected, allocator)
	if !bound { return fail(&collected, allocator, .Link_Failed) }
	defer delete(bindings, allocator)
	link_options := link.Link_Options{entry = opts.entry, export_name = opts.export_name, features = bindings}

	linked: ir.Module
	resolved: ir.Module
	if !link.resolve_modules(inputs, link_options, &resolved, &collected, allocator) {
		return fail(&collected, allocator, .Link_Failed)
	}
	ok := link.specialize_module(&resolved, link_options, &linked, &collected, allocator)
	ir.module_destroy(&resolved)
	if !ok { return fail(&collected, allocator, .Specialize_Failed) }
	defer ir.module_destroy(&linked)

	entry := selected_entry(&linked)
	if entry == 0 {
		ir.diagnostic_add(&collected, .Error, {}, "linked module has no entry point")
		return fail(&collected, allocator, .Specialize_Failed)
	}
	apply_default_math(&linked, opts.flags)
	if .Opt in opts.flags {
		entry = optimize_entry(&linked, entry, link.OPT_ALL, &collected)
		if entry == 0 { return fail(&collected, allocator, .Specialize_Failed) }
		if !ir.verify_module(&linked, &collected, .Specialized, allocator) {
			return fail(&collected, allocator, .Specialize_Failed)
		}
	}
	if !link.lower_for_target(&linked, entry, lowering_flags(target.options), &collected) {
		return fail(&collected, allocator, .Lower_Failed)
	}
	if !ir.verify_module(&linked, &collected, .Specialized, allocator) {
		return fail(&collected, allocator, .Lower_Failed)
	}
	if .Opt in opts.flags {
		entry = optimize_entry(&linked, entry, link.OPT_POST_LOWER, &collected)
		if entry == 0 { return fail(&collected, allocator, .Lower_Failed) }
		if !ir.verify_module(&linked, &collected, .Specialized, allocator) {
			return fail(&collected, allocator, .Lower_Failed)
		}
	}
	if !link.check_uniformity(&linked, entry, &collected) {
		return fail(&collected, allocator, .Lower_Failed)
	}
	iface, iface_ok := link.build_entry_interface(&linked, entry, opts.export_name, opts.locator, &collected, allocator)
	if !iface_ok { return fail(&collected, allocator, .Interface_Failed) }
	defer free_interface(&iface, allocator)
	if iface.export_name == 0 {
		ir.diagnostic_add(&collected, .Error, {}, "entry point has no export name")
		return fail(&collected, allocator, .Interface_Failed)
	}

	bytes, emit_err := spirv.emit_module(&linked, &iface, target_options, allocator)
	if emit_err != .None {
		ir.diagnostic_addf(&collected, .Error, {}, "SPIR-V emission failed: %v", emit_err)
		return fail(&collected, allocator, .Emit_Failed)
	}
	if len(bytes) < 20 || len(bytes) % 4 != 0 || slice.reinterpret([]u32, bytes)[0] != SPIRV_MAGIC {
		delete(bytes, allocator)
		return fail(&collected, allocator, .Invalid_SPIRV)
	}
	return bytes, format_diagnostics(&collected, allocator), .None
}

@(private)
optimize_entry :: proc(mod: ^ir.Module, entry: ir.Func_Id, flags: link.Opt_Flags, diags: ^ir.Diagnostics) -> ir.Func_Id {
	if !link.optimize(mod, entry, flags) {
		ir.diagnostic_add(diags, .Error, {}, "optimization failed")
		return 0
	}
	current := selected_entry(mod)
	if current == 0 { ir.diagnostic_add(diags, .Error, {}, "entry point lost during optimization") }
	return current
}

@(private)
selected_entry :: proc(mod: ^ir.Module) -> ir.Func_Id {
	for point in mod.entry_points {
		if ir.function_get(mod, point.function) != nil { return point.function }
	}
	return 0
}

@(private)
free_interface :: proc(iface: ^ir.Entry_Interface, allocator: mem.Allocator) {
	delete(iface.resources, allocator)
	delete(iface.push_members, allocator)
	delete(iface.spec_constants, allocator)
	delete(iface.workgroup_vars, allocator)
	delete(iface.builtins, allocator)
}
