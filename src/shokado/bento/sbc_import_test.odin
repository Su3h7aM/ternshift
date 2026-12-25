package bento

import "../ir"
import "../sbc"
import "core:fmt"
import "core:os"
import "core:strings"
import "core:testing"

// Decoded is a library module as a build sees it: `.sbc` bytes decoded again,
// with no syntax behind it.
@(private = "file")
Decoded :: struct {
	name: string,
	module: ^ir.Module,
}

@(private = "file")
Decoded_Set :: struct {
	items: [dynamic]Decoded,
}

@(private = "file")
decoded_load :: proc(data: rawptr, name: string) -> (^ir.Module, bool) {
	set := (^Decoded_Set)(data)
	for &item in set.items {
		if item.name == name { return item.module, true }
	}
	return nil, false
}

@(private = "file")
decoded_destroy :: proc(set: ^Decoded_Set) {
	for &item in set.items {
		ir.module_destroy(item.module)
		free(item.module)
	}
	delete(set.items)
}

// compile_encoded compiles source against the decoded modules and returns its
// module as `.sbc` bytes, with a fresh registry as one compiler run has.
@(private = "file")
compile_encoded :: proc(t: ^testing.T, set: ^Decoded_Set, name, source: string, id: u32) -> (bytes: []u8, ok: bool) {
	diagnostics: ir.Diagnostics
	ir.diagnostics_init(&diagnostics)
	defer ir.diagnostics_destroy(&diagnostics)
	registry: Registry
	registry_init(&registry)
	defer registry_destroy(&registry)
	registry.next_module = id - 1
	module, compiled := compile_source(name, source, {provider = {set, decoded_load}, registry = &registry, diagnostics = &diagnostics})
	defer compile_destroy(module)
	if !compiled || diagnostics.error_count > 0 {
		text := ir.diagnostics_format(&diagnostics)
		defer delete(text)
		testing.expectf(t, false, "compile %s failed:\n%s", name, text)
		return nil, false
	}
	encoded, err := sbc.encode(module)
	if !testing.expectf(t, err == .None, "encode %s: %v", name, err) { return nil, false }
	return encoded, true
}

// The quant.sh build compiles every GEMV kernel from `gemv.bento` plus the
// constants of one format, against `.sbc` imports only. A call into an imported
// function whose result array is sized by a `const` parameter must infer that
// size from the argument.
@(test)
test_gemv_compiles_from_sbc_imports :: proc(t: ^testing.T) {
	set: Decoded_Set
	defer decoded_destroy(&set)
	libraries := [?]struct{name, path: string}{
		{"std", "third_party/shokado/std.bento"},
		{"subgroups", "shaders/lib/subgroups.bento"},
		{"quant_decode", "shaders/lib/quant_decode.bento"},
		{"matvec_core", "shaders/lib/matvec_core.bento"},
	}
	for library, index in libraries {
		path := fmt.tprintf("%s../../../%s", #directory, library.path)
		source, err := os.read_entire_file(path, context.allocator)
		if !testing.expectf(t, err == nil, "cannot read %s", path) { return }
		defer delete(source)
		bytes, ok := compile_encoded(t, &set, library.name, string(source), u32(index + 1) * 1000)
		if !ok { return }
		defer delete(bytes)
		module := new(ir.Module)
		decode_err := sbc.decode(bytes, module)
		if !testing.expectf(t, decode_err == .None, "decode %s: %v", library.name, decode_err) { free(module); return }
		append(&set.items, Decoded{library.name, module})
	}
	path := fmt.tprintf("%s../../../shaders/kernels/gemv.bento", #directory)
	kernel, err := os.read_entire_file(path, context.allocator)
	if !testing.expectf(t, err == nil, "cannot read %s", path) { return }
	defer delete(kernel)
	builder: strings.Builder
	strings.builder_init(&builder)
	defer strings.builder_destroy(&builder)
	strings.write_string(&builder, string(kernel))
	strings.write_string(&builder, "\nconst FORMAT: quant_decode::Format = .Q4_K;\n")
	strings.write_string(&builder, "const FORMAT_BYTES: u32 = quant_decode::Q4K_BLOCK_BYTES;\n")
	strings.write_string(&builder, "const FORMAT_GRID: u32 = 1;\n")
	bytes, ok := compile_encoded(t, &set, "gemv_q4_k", strings.to_string(builder), 9000)
	if ok { delete(bytes) }
}
