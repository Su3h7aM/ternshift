package vk

import "../shokado"
import "core:strings"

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
	Vk_Signed_Zero_Inf_Nan_Preserve,
	Vk_Float_Controls2,
	Vk_Maintenance4,
	Vk_Zero_Init_Workgroup_Memory,
	Vk_Expect_Assume,
}

#assert(len(Bento_Gen_Flag) == len(shokado.Gen_Flag))
#assert(size_of(Bento_Gen_Flags) == size_of(shokado.Gen_Flags))
#assert(int(Bento_Gen_Flag.Vk_Expect_Assume) == int(shokado.Gen_Flag.Vk_Expect_Assume))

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
	Compile_Failed,
	Link_Failed,
	Invalid_SPIRV,
	Out_Of_Memory,
}

// Bento_Compiler selects the in-process Shokado compiler (src/shokado).
Bento_Compiler :: struct {
	available: bool,
}

embedded_bento :: proc() -> Bento_Compiler {
	return {available = true}
}

// Returns the Shokado compiler version.
bento_compiler_version :: proc(compiler: ^Bento_Compiler) -> string {
	if compiler == nil || !compiler.available {
		return ""
	}
	return shokado.VERSION
}

@(private)
bento_error :: proc(err: shokado.Error) -> Bento_Error {
	switch err {
	case .None:
		return .None
	case .Out_Of_Memory:
		return .Out_Of_Memory
	case .Invalid_SPIRV:
		return .Invalid_SPIRV
	case .Compile_Failed, .Decode_Failed:
		return .Compile_Failed
	case .Link_Failed, .Specialize_Failed, .Interface_Failed, .Lower_Failed, .Emit_Failed:
		return .Link_Failed
	}
	return .Link_Failed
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
	if compiler == nil || !compiler.available {
		return nil, "", .Library_Unavailable
	}
	sbc_bytes, diag, compile_err := shokado.compile_sbc(name, source, imports, import_dirs, allocator)
	return sbc_bytes, diag, bento_error(compile_err)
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
	if compiler == nil || !compiler.available {
		return nil, "", .Library_Unavailable
	}
	if len(modules) == 0 {
		return nil, "", .Link_Failed
	}
	features := make([]shokado.Feature_Override, len(options.features), context.temp_allocator)
	for feat, i in options.features {
		features[i] = {feature = feat.feature, field = feat.field, value = feat.value}
		// "module::Feature" names the declaring module.
		if separator := strings.index(feat.feature, "::"); separator >= 0 {
			features[i].module = feat.feature[:separator]
			features[i].feature = feat.feature[separator + 2:]
		}
	}
	opts := shokado.Link_Options {
		entry       = options.entry != "" ? options.entry : "main",
		environment = options.environment != "" ? options.environment : "vulkan1.2",
		flags       = transmute(shokado.Gen_Flags)options.flags,
		features    = features,
	}
	spirv_bytes, diag, link_err := shokado.link_spirv(modules, opts, allocator)
	return spirv_bytes, diag, bento_error(link_err)
}
