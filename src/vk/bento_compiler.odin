package vk

import "core:c"
import "core:dynlib"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"

// ---------------------------------------------------------------------------
// Minimal C ABI binding for Shokado/Bento (third_party/shokado/bento_shim.h)
// Loaded dynamically via `core:dynlib` so builds and checks have no static C
// link dependency until `libternshift_bento.so` is built.
// ---------------------------------------------------------------------------

Bento_Gen_Flag :: enum u32 {
	Opt,
	Math_Contract,
	Math_All,
	Vk_Scalar_Block_Layout,
	Vk_Integer_Dot_Product,
	Vk_Trinary_Minmax,
	Vk_Subgroup_Rotate,
	Vk_Mixed_Float_Dot_Product,
	Vk_Atomic_Float,
}

Bento_Gen_Flags :: bit_set[Bento_Gen_Flag; u32]

Bento_Feature :: struct {
	feature: string,
	field:   string,
	value:   string,
}

Bento_Spirv_Options :: struct {
	entry:       string,
	environment: string,
	flags:       Bento_Gen_Flags,
	features:    []Bento_Feature,
}

Bento_Error :: enum u8 {
	None,
	Library_Unavailable,
	Symbol_Unavailable,
	Compile_Failed,
	Link_Failed,
	Invalid_SPIRV,
	Out_Of_Memory,
}

@(private)
C_Bento_Result :: struct {
	status:      i32,
	data:        [^]u8,
	size:        c.size_t,
	diagnostics: cstring,
}

@(private)
C_Bento_Module_Bytes :: struct {
	data: [^]u8,
	size: c.size_t,
}

@(private)
C_Bento_Feature :: struct {
	feature: cstring,
	field:   cstring,
	value:   cstring,
}

@(private)
C_Bento_Spirv_Options :: struct {
	entry:         cstring,
	environment:   cstring,
	flags:         u32,
	features:      [^]C_Bento_Feature,
	feature_count: c.size_t,
}

@(private)
Proc_Bento_Version :: #type proc "c" () -> cstring
@(private)
Proc_Bento_Compile_Sbc :: #type proc "c" (
	name:             cstring,
	source:           [^]u8,
	source_len:       c.size_t,
	imports:          [^]C_Bento_Module_Bytes,
	import_count:     c.size_t,
	import_dirs:      [^]cstring,
	import_dir_count: c.size_t,
) -> C_Bento_Result
@(private)
Proc_Bento_Link_Spirv :: #type proc "c" (
	modules:      [^]C_Bento_Module_Bytes,
	module_count: c.size_t,
	options:      ^C_Bento_Spirv_Options,
) -> C_Bento_Result
@(private)
Proc_Bento_Result_Free :: #type proc "c" (result: ^C_Bento_Result)

// Dynamically loaded Shokado/Bento compiler runtime.
// Zero value owns nothing; destroying a zero value is a no-op.
Bento_Compiler :: struct {
	library:     dynlib.Library,
	version_fn:  Proc_Bento_Version,
	compile_sbc: Proc_Bento_Compile_Sbc,
	link_spirv:  Proc_Bento_Link_Spirv,
	result_free: Proc_Bento_Result_Free,
}

// Loads `libternshift_bento.so` from `TERNSHIFT_BENTO_LIB`, next to the
// executable, or `<repo>/build/lib/libternshift_bento.so`.
bento_compiler_init :: proc(compiler: ^Bento_Compiler) -> Bento_Error {
	if compiler == nil {
		return .Library_Unavailable
	}
	if compiler.library != nil {
		return .None
	}
	lib_name := bento_library_filename()
	env_path := os.get_env("TERNSHIFT_BENTO_LIB", context.temp_allocator)
	executable, exec_err := os.get_executable_path(context.temp_allocator)
	exec_dir := exec_err == nil ? filepath.dir(executable) : ""
	exec_lib := exec_dir != "" ? (filepath.join({exec_dir, "lib", lib_name}, context.temp_allocator) or_else "") : ""
	source_root := filepath.dir(filepath.dir(filepath.dir(#directory)))
	source_lib := filepath.join({source_root, "build", "lib", lib_name}, context.temp_allocator) or_else ""

	candidates := [4]string{env_path, exec_lib, source_lib, lib_name}
	loaded := false
	for candidate in candidates {
		if candidate == "" {
			continue
		}
		if lib, ok := dynlib.load_library(candidate); ok {
			compiler.library = lib
			loaded = true
			break
		}
	}
	if !loaded {
		return .Library_Unavailable
	}

	version_sym, ok_v := dynlib.symbol_address(compiler.library, "ternshift_bento_version")
	compile_sym, ok_c := dynlib.symbol_address(compiler.library, "ternshift_bento_compile_sbc")
	link_sym, ok_l := dynlib.symbol_address(compiler.library, "ternshift_bento_link_spirv")
	free_sym, ok_f := dynlib.symbol_address(compiler.library, "ternshift_bento_result_free")
	if !ok_v || !ok_c || !ok_l || !ok_f {
		bento_compiler_destroy(compiler)
		return .Symbol_Unavailable
	}
	compiler.version_fn = cast(Proc_Bento_Version)version_sym
	compiler.compile_sbc = cast(Proc_Bento_Compile_Sbc)compile_sym
	compiler.link_spirv = cast(Proc_Bento_Link_Spirv)link_sym
	compiler.result_free = cast(Proc_Bento_Result_Free)free_sym
	return .None
}

// Releases the dynamically loaded Shokado library.
bento_compiler_destroy :: proc(compiler: ^Bento_Compiler) {
	if compiler == nil {
		return
	}
	if compiler.library != nil {
		dynlib.unload_library(compiler.library)
	}
	compiler^ = {}
}

// Returns the pinned Shokado version reported by the loaded library.
bento_compiler_version :: proc(compiler: ^Bento_Compiler) -> string {
	if compiler == nil || compiler.version_fn == nil {
		return ""
	}
	return string(compiler.version_fn())
}

// Compiles Bento source into Shokado IR bytecode (`.sbc`).
// Caller owns `sbc` and `diagnostics` (allocated with `allocator`).
bento_compile_sbc :: proc(
	compiler: ^Bento_Compiler,
	name: string,
	source: string,
	imports: [][]u8 = nil,
	import_dirs: []string = nil,
	allocator := context.allocator,
	loc := #caller_location,
) -> (
	sbc: []u8,
	diagnostics: string,
	err: Bento_Error,
) {
	if compiler == nil || compiler.compile_sbc == nil {
		return nil, "", .Library_Unavailable
	}
	c_name := strings.clone_to_cstring(name, context.temp_allocator)
	c_imports: []C_Bento_Module_Bytes
	if len(imports) > 0 {
		c_imports = make([]C_Bento_Module_Bytes, len(imports), context.temp_allocator)
		for mod, i in imports {
			c_imports[i] = {data = raw_data(mod), size = c.size_t(len(mod))}
		}
	}
	c_dirs: []cstring
	if len(import_dirs) > 0 {
		c_dirs = make([]cstring, len(import_dirs), context.temp_allocator)
		for dir, i in import_dirs {
			c_dirs[i] = strings.clone_to_cstring(dir, context.temp_allocator)
		}
	}

	res := compiler.compile_sbc(
		c_name,
		raw_data(source),
		c.size_t(len(source)),
		raw_data(c_imports),
		c.size_t(len(c_imports)),
		raw_data(c_dirs),
		c.size_t(len(c_dirs)),
	)
	defer compiler.result_free(&res)

	if res.diagnostics != nil {
		diag_clone, diag_err := strings.clone(string(res.diagnostics), allocator, loc)
		if diag_err == nil {
			diagnostics = diag_clone
		}
	}
	if res.status != 0 {
		return nil, diagnostics, .Compile_Failed
	}
	if res.size > 0 {
		out, alloc_err := make([]u8, int(res.size), allocator, loc)
		if alloc_err != nil {
			delete(diagnostics, allocator, loc)
			return nil, "", .Out_Of_Memory
		}
		copy(out, slice.from_ptr(res.data, int(res.size)))
		sbc = out
	}
	return sbc, diagnostics, .None
}

// Links `.sbc` modules, instantiates any feature overrides, optimizes, and
// emits SPIR-V bytecode. Caller owns `spirv` and `diagnostics`.
bento_link_spirv :: proc(
	compiler: ^Bento_Compiler,
	modules: [][]u8,
	options: Bento_Spirv_Options = {},
	allocator := context.allocator,
	loc := #caller_location,
) -> (
	spirv: []u8,
	diagnostics: string,
	err: Bento_Error,
) {
	if compiler == nil || compiler.link_spirv == nil {
		return nil, "", .Library_Unavailable
	}
	if len(modules) == 0 {
		return nil, "", .Link_Failed
	}
	c_mods := make([]C_Bento_Module_Bytes, len(modules), context.temp_allocator)
	for mod, i in modules {
		c_mods[i] = {data = raw_data(mod), size = c.size_t(len(mod))}
	}
	c_feats: []C_Bento_Feature
	if len(options.features) > 0 {
		c_feats = make([]C_Bento_Feature, len(options.features), context.temp_allocator)
		for feat, i in options.features {
			c_feats[i] = {
				feature = strings.clone_to_cstring(feat.feature, context.temp_allocator),
				field   = strings.clone_to_cstring(feat.field, context.temp_allocator),
				value   = strings.clone_to_cstring(feat.value, context.temp_allocator),
			}
		}
	}
	c_opts := C_Bento_Spirv_Options {
		entry         = options.entry != "" ? strings.clone_to_cstring(options.entry, context.temp_allocator) : "main",
		environment   = options.environment != "" ? strings.clone_to_cstring(options.environment, context.temp_allocator) : "vulkan1.2",
		flags         = transmute(u32)options.flags,
		features      = raw_data(c_feats),
		feature_count = c.size_t(len(c_feats)),
	}

	res := compiler.link_spirv(raw_data(c_mods), c.size_t(len(c_mods)), &c_opts)
	defer compiler.result_free(&res)

	if res.diagnostics != nil {
		diag_clone, diag_err := strings.clone(string(res.diagnostics), allocator, loc)
		if diag_err == nil {
			diagnostics = diag_clone
		}
	}
	if res.status != 0 {
		return nil, diagnostics, .Link_Failed
	}
	if res.size < 20 || res.size % 4 != 0 {
		return nil, diagnostics, .Invalid_SPIRV
	}
	out, alloc_err := make([]u8, int(res.size), allocator, loc)
	if alloc_err != nil {
		delete(diagnostics, allocator, loc)
		return nil, "", .Out_Of_Memory
	}
	copy(out, slice.from_ptr(res.data, int(res.size)))
	words := slice.reinterpret([]u32, out)
	if words[0] != 0x07230203 {
		delete(out, allocator, loc)
		return nil, diagnostics, .Invalid_SPIRV
	}
	return out, diagnostics, .None
}

// Translates a Vulkan device's queried capabilities into legal Shokado SPIR-V
// generation flags (legality from features/limits only, never vendor/device name).
bento_gen_flags_for_caps :: proc(caps: ^Device_Caps, optimize := true, contract := true) -> Bento_Gen_Flags {
	flags: Bento_Gen_Flags
	if optimize {
		flags += {.Opt}
	}
	if contract {
		flags += {.Math_Contract}
	}
	if caps != nil && caps.integer_dot_product_4x8_signed_accelerated {
		flags += {.Vk_Integer_Dot_Product}
	}
	return flags
}

@(private)
bento_library_filename :: proc() -> string {
	when ODIN_OS == .Windows {
		return "ternshift_bento.dll"
	} else when ODIN_OS == .Darwin {
		return "libternshift_bento.dylib"
	} else {
		return "libternshift_bento.so"
	}
}
