package bento

import "../ir"
import "core:fmt"
import "core:os"
import "core:strings"
import "core:testing"

// emit_and_verify emits one checked unit and runs the IR verifier over it.
emit_and_verify :: proc(t: ^testing.T, unit: ^Unit, loc := #caller_location) -> bool {
	diagnostics: ir.Diagnostics
	ir.diagnostics_init(&diagnostics)
	defer ir.diagnostics_destroy(&diagnostics)
	if !emit_module(&unit.ast, unit.result, &diagnostics) {
		text := ir.diagnostics_format(&diagnostics)
		defer delete(text)
		testing.expectf(t, false, "emitting '%s' failed:\n%s", unit.name, text, loc = loc)
		return false
	}
	if ir.verify_module(&unit.result.module, &diagnostics) && len(diagnostics.items) == 0 { return true }
	text := ir.diagnostics_format(&diagnostics)
	defer delete(text)
	testing.expectf(t, false, "'%s' does not verify:\n%s", unit.name, text, loc = loc)
	return false
}

// emit_world emits and verifies every unit that a world loaded.
emit_world :: proc(t: ^testing.T, world: ^World, loc := #caller_location) -> bool {
	ok := true
	for unit in world.units { ok = emit_and_verify(t, unit, loc) && ok }
	return ok
}

@(test)
test_emit_std :: proc(t: ^testing.T) {
	world, ok := load_unit(t, "std")
	defer free_world(world)
	if !ok { return }
	emit_world(t, world)
}

@(test)
test_emit_library_modules :: proc(t: ^testing.T) {
	names := [?]string{
		"subgroups", "norm_core", "reduce", "rope", "topk", "quant_decode", "gemm_core", "gemm_dense", "gemm_expert", "route_plan",
		"matvec_core", "attn_core",
	}
	for name in names {
		world, ok := load_unit(t, name)
		defer free_world(world)
		if !ok { continue }
		emit_world(t, world)
	}
}

load_kernel :: proc(t: ^testing.T, world: ^World, name: string) -> (unit: ^Unit, ok: bool) {
	path := fmt.tprintf("%s../../../shaders/kernels/%s.bento", #directory, name)
	bytes, err := os.read_entire_file(path, context.allocator)
	if !testing.expectf(t, err == nil, "cannot read %s", path) { return nil, false }
	source := string(bytes)
	suffix := ""
	if strings.contains(source, "BLOCK_VALUES") {
		suffix = KERNEL_GATHER_SUFFIX
	} else if strings.contains(source, "FORMAT") {
		suffix = KERNEL_FORMAT_SUFFIX
	}
	full := transmute([]u8)strings.concatenate({source, suffix})
	delete(bytes)
	unit = world_check(world, name, full, path)
	return unit, expect_clean(t, world)
}

@(test)
test_emit_kernel_corpus :: proc(t: ^testing.T) {
	kernels := [?]string{
		"argmax", "attn_gqa", "attn_qsa", "dflash", "gather", "gdn", "gdn_verify", "gemm", "gemv", "gemv_split", "hc", "hc_rows",
		"moe_bucket", "moe_combine", "moe_plan", "moe_route", "norm", "norm_scalar", "ple", "qk_norm_rope",
	}
	for name in kernels {
		world: World
		world_init(&world)
		defer world_destroy(&world)
		if _, ok := load_kernel(t, &world, name); !ok { continue }
		emit_world(t, &world)
	}
}

// count_ops counts the instructions of a function that use an opcode.
count_ops :: proc(function: ^ir.Function, op: ir.Op) -> (count: int) {
	for inst in function.instructions {
		if !inst.tombstone && inst.op == op { count += 1 }
	}
	return
}

@(test)
test_workgroup_size_constants :: proc(t: ^testing.T) {
	world: World
	world_init(&world)
	defer world_destroy(&world)
	unit := check_text(&world, "sizes", `
import std;
[[stage(.Compute), workgroup_size(64, 2, 3)]]
fn fixed() with (wg: std::WorkGroup, d: std::Dispatch) {
	const size: u32x3 = wg.size;
	const if size.x == 64 && d.workgroup.size.z == 3 {
		let scratch: workgroup [array; wg.size.x * size.y]u32;
		const for let index: u32 = 0; index < wg.size.z; index += 1 {
			scratch[index] = size.x;
		}
	} else {
		wrong_size();
	}
}
[[spec_id(0)]] const WIDTH: u32 = 32;
[[stage(.Compute), workgroup_size(WIDTH, 4)]]
fn mixed() with (d: std::Dispatch) {
	const height = d.workgroup.size.y * d.workgroup.size.z;
	let width = d.workgroup.size.x;
}
`)
	if !expect_clean(t, &world) || !emit_and_verify(t, unit) { return }
	module := &unit.result.module
	fixed := ir.function_get(module, module.entry_points[0].function)
	mixed := ir.function_get(module, module.entry_points[1].function)
	testing.expect_value(t, count_ops(fixed, .INPUT), 0)
	testing.expect_value(t, count_terminators(fixed, .LOOP_CONST), 1)
	testing.expect_value(t, count_ops(mixed, .INPUT), 1)
	found_scratch := false
	for global in module.globals {
		if _, shared := global.binding.(ir.Workgroup_Binding); !shared { continue }
		array := ir.type_get(&module.types, global.type).(ir.Array)
		testing.expect_value(t, array.count, ir.Array_Count(u64(128)))
		found_scratch = true
	}
	testing.expect(t, found_scratch)
	header :: `import std;
[[spec_id(0)]] const WIDTH: u32 = 64;
[[stage(.Compute), workgroup_size(WIDTH)]]
fn main() with (wg: std::WorkGroup) { `
	expect_error(t, header + "const width = wg.size.x; }", "known at compile time")
	expect_error(t, header + "const if wg.size.x == 64 {} }", "known at compile time")
	expect_error(t, header + "const for let i: u32 = 0; i < wg.size.x; i += 1 {} }", "known at compile time")
	expect_error(t, header + "const for let i: u32 = wg.size.x; i < 64; i += 1 {} }", "known at compile time")
	expect_error(t, header + "const for let i: u32 = 0; i < 64; i += wg.size.x {} }", "known at compile time")
	expect_error(t, header + "let scratch: workgroup [array; wg.size.x]f32; }", "expected a constant expression")
}

@(test)
test_emit_argmax_entry :: proc(t: ^testing.T) {
	world: World
	world_init(&world)
	defer world_destroy(&world)
	unit, loaded := load_kernel(t, &world, "argmax")
	if !loaded || !emit_world(t, &world) { return }
	module := &unit.result.module
	testing.expect_value(t, len(module.entry_points), 1)
	entry := module.entry_points[0]
	testing.expect_value(t, entry.stage, ir.Stage.Compute)
	testing.expect_value(t, entry.workgroup_size[0], ir.Local_Size_Dimension(u32(256)))
	main := ir.function_get(module, entry.function)
	testing.expect(t, main != nil && main.definition == .Body)
	// The immediate block and the three buffers are globals.
	storage, immediate, workgroup: int
	for global in module.globals {
		#partial switch _ in global.binding {
		case ir.Storage_Binding: storage += 1
		case ir.Immediate_Binding: immediate += 1
		case ir.Workgroup_Binding: workgroup += 1
		}
	}
	testing.expect_value(t, storage, 3)
	testing.expect_value(t, immediate, 1)
	testing.expect_value(t, workgroup, 2)
	// `const if` on the feature and `const for` on the reduction survive as regions.
	testing.expect_value(t, count_terminators(main, .IF_CONST), 1)
	testing.expect(t, count_terminators(main, .LOOP_CONST) >= 1, "the reduction is a counted loop")
	testing.expect(t, count_terminators(main, .LOOP) >= 1, "the strided loop is a runtime loop")
	testing.expect(t, count_ops(main, .GLOBAL) > 0 && count_ops(main, .INPUT) > 0)
	// Bodies of the imported helpers stay out of this module.
	testing.expect(t, len(module.imports) >= 1)
}

count_terminators :: proc(function: ^ir.Function, op: ir.Op) -> (count: int) {
	for block in function.blocks {
		if inst := ir.inst_get(function, block.terminator); inst != nil && inst.op == op { count += 1 }
	}
	return
}

@(test)
test_emit_gemv_instructions :: proc(t: ^testing.T) {
	world: World
	world_init(&world)
	defer world_destroy(&world)
	unit, loaded := load_kernel(t, &world, "gemv")
	if !loaded || !emit_world(t, &world) { return }
	module := &unit.result.module
	testing.expect(t, len(module.entry_points) >= 1)
	opcodes, regions, calls: int
	for function in module.functions {
		if function.definition != .Body { continue }
		opcodes += count_ops(function, .UMIN) + count_ops(function, .IEQ) + count_ops(function, .USHR)
		regions += count_terminators(function, .IF_CONST) + count_terminators(function, .LOOP_CONST)
		calls += count_ops(function, .CALL) + count_ops(function, .CALL_CONST)
	}
	testing.expect(t, opcodes > 0, "std opcodes become instructions")
	testing.expect(t, regions > 0, "constant regions are kept")
	testing.expect(t, calls > 0 && len(module.imports) > 0, "calls into other modules go through imports")
}

@(test)
test_emit_compile_source :: proc(t: ^testing.T) {
	diagnostics: ir.Diagnostics
	ir.diagnostics_init(&diagnostics)
	defer ir.diagnostics_destroy(&diagnostics)
	source := `
module sample;
export const K: u32 = 4;
export fn scale(a: f32, b: f32) -> f32 {
	let r = a;
	for let i: u32 = 0; i < K; i += 1 {
		r = r * b + 1.0;
	}
	return r;
}
`
	module, ok := compile_source("sample", source, {diagnostics = &diagnostics})
	defer compile_destroy(module)
	testing.expect(t, ok)
	if !ok { return }
	testing.expect(t, ir.verify_module(module, &diagnostics))
	testing.expect_value(t, len(module.functions), 1)
	testing.expect_value(t, count_terminators(module.functions[0], .LOOP), 1)
	_, failed := compile_source("bad", "fn f() -> u32 { }", {diagnostics = &diagnostics})
	testing.expect(t, !failed)
}

@(test)
test_emit_conditional_values :: proc(t: ^testing.T) {
	module, ok := compile_source("sample", `
fn pair(value: u32) -> u32x2 { return u32x2 { value, value }; }
export fn choose(mask: b32x2, flag: b32, value: u32) -> u32x2 {
	let selected = mask ? u32x2 { value, 2 } : u32x2 { 3, 4 };
	return flag ? pair(value) : selected;
}
`)
	if !testing.expect(t, ok) { return }
	defer compile_destroy(module)
	diagnostics: ir.Diagnostics
	ir.diagnostics_init(&diagnostics)
	defer ir.diagnostics_destroy(&diagnostics)
	testing.expect(t, ir.verify_module(module, &diagnostics))
	choose := module.functions[1]
	testing.expect_value(t, count_ops(choose, .SELECT), 1)
	testing.expect_value(t, count_terminators(choose, .IF), 1)
	testing.expect_value(t, count_ops(choose, .ALLOCA), 0)
}

@(test)
test_emit_conditional_no_speculate_div_mod_unsafe_cast :: proc(t: ^testing.T) {
	module, ok := compile_source("sample", `
export fn safe_div(d: i32, n: i32) -> i32 {
	return d != 0 ? n / d : 0;
}
export fn safe_mod(d: i32, n: i32) -> i32 {
	return d != 0 ? n % d : 0;
}
export fn safe_fdiv(d: f32, n: f32) -> f32 {
	return d != 0.0 ? n / d : 0.0;
}
export fn safe_cast(x: f32) -> u32 {
	return x >= 0.0 ? (x as u32) : 0;
}
export fn vec_select(mask: b32x2, a: f32x2, b: f32x2) -> f32x2 {
	return mask ? (a / b) : b;
}
`)
	if !testing.expect(t, ok) { return }
	defer compile_destroy(module)
	diagnostics: ir.Diagnostics
	ir.diagnostics_init(&diagnostics)
	defer ir.diagnostics_destroy(&diagnostics)
	testing.expect(t, ir.verify_module(module, &diagnostics))
	for index in 0 ..< 4 {
		testing.expect_value(t, count_terminators(module.functions[index], .IF), 1)
		testing.expect_value(t, count_ops(module.functions[index], .SELECT), 0)
	}
	// Vector condition preserves select semantics.
	testing.expect_value(t, count_ops(module.functions[4], .SELECT), 1)
	testing.expect_value(t, count_terminators(module.functions[4], .IF), 0)
}

@(test)
test_emit_combined_memory_order_rejected :: proc(t: ^testing.T) {
	world: World
	world_init(&world)
	defer world_destroy(&world)
	unit := check_text(&world, "sample", `
module sample;
import std;
export fn bad() {
	std::barrier(.Workgroup, .Workgroup, std::ACQUIRE | std::RELEASE | std::WORKGROUP_MEMORY);
}
`)
	if !expect_clean(t, &world) { return }
	diags: ir.Diagnostics
	ir.diagnostics_init(&diags)
	defer ir.diagnostics_destroy(&diags)
	testing.expect(t, !emit_module(&unit.ast, unit.result, &diags))
	formatted := ir.diagnostics_format(&diags)
	defer delete(formatted)
	testing.expect(t, strings.contains(formatted, "at most one ordering bit"))
}

@(test)
test_emit_conditionless_scoped_loop :: proc(t: ^testing.T) {
	diagnostics: ir.Diagnostics
	ir.diagnostics_init(&diagnostics)
	defer ir.diagnostics_destroy(&diagnostics)
	module, ok := compile_source("sample", `
module sample;
export fn spin(done: b32) {
	workgroup for {
		if done { break; }
		continue;
	}
}
`, {diagnostics = &diagnostics})
	defer compile_destroy(module)
	if !testing.expect(t, ok) { return }
	testing.expect(t, ir.verify_module(module, &diagnostics))
	testing.expect_value(t, len(diagnostics.items), 0)
	function := module.functions[0]
	testing.expect_value(t, count_terminators(function, .LOOP), 1)
	for block in function.blocks {
		if block.region.kind == .Loop {
			testing.expect_value(t, block.region.scope, ir.Uniformity.Workgroup)
		}
	}
}

@(test)
test_emit_barrier_divergent_scope_rejected :: proc(t: ^testing.T) {
	Case :: struct {
		body:    string,
		want_ok: bool,
		phrase:  string,
	}
	cases := []Case{
		{"thread if cond { std::barrier(.Workgroup, .Workgroup, std::ACQUIRE_RELEASE | std::WORKGROUP_MEMORY); }", false, "'thread' branch or loop"},
		{"simdgroup if cond { std::barrier(.Workgroup, .Workgroup, std::ACQUIRE_RELEASE | std::WORKGROUP_MEMORY); }", false, "'simdgroup' branch or loop"},
		{"thread for let i: u32 = 0; i < 2; i += 1 { std::barrier(.Workgroup, .Workgroup, std::ACQUIRE_RELEASE | std::WORKGROUP_MEMORY); }", false, "'thread' branch or loop"},
		{"thread for i in 0 ..< 2 { std::barrier(.Workgroup, .Workgroup, std::ACQUIRE_RELEASE | std::WORKGROUP_MEMORY); }", false, "'thread' branch or loop"},
		{"thread if cond { workgroup if other { std::barrier(.Workgroup, .Workgroup, std::ACQUIRE_RELEASE | std::WORKGROUP_MEMORY); } }", false, "'thread' branch or loop"},
		{"workgroup if cond { std::barrier(.Workgroup, .Workgroup, std::ACQUIRE_RELEASE | std::WORKGROUP_MEMORY); }", true, ""},
		{"workgroup for let i: u32 = 0; i < 2; i += 1 { std::barrier(.Workgroup, .Workgroup, std::ACQUIRE_RELEASE | std::WORKGROUP_MEMORY); }", true, ""},
		{"thread if cond { std::barrier(.Simdgroup, .Simdgroup, std::ACQUIRE_RELEASE); }", true, ""},
	}
	for tc, index in cases {
		world: World
		world_init(&world)
		defer world_destroy(&world)
		source := fmt.tprintf("module sample;\nimport std;\nexport fn run(cond: b32, other: b32) {{\n\t%s\n}}\n", tc.body)
		unit := check_text(&world, "sample", source)
		if !expect_clean(t, &world) { continue }
		diags: ir.Diagnostics
		ir.diagnostics_init(&diags)
		defer ir.diagnostics_destroy(&diags)
		ok := emit_module(&unit.ast, unit.result, &diags)
		formatted := ir.diagnostics_format(&diags)
		defer delete(formatted)
		testing.expectf(t, ok == tc.want_ok, "case %d: got ok=%v, want %v:\n%s", index, ok, tc.want_ok, formatted)
		if !tc.want_ok {
			testing.expectf(t, strings.contains(formatted, tc.phrase), "case %d: expected '%s' in:\n%s", index, tc.phrase, formatted)
		}
	}
}
