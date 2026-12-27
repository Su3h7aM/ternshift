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

count_terminators :: proc(function: ^ir.Function, op: ir.Op) -> (count: int) {
	for block in function.blocks {
		if inst := ir.inst_get(function, block.terminator); inst != nil && inst.op == op { count += 1 }
	}
	return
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
