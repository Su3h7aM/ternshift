package bento

import "../ir"
import "core:fmt"
import "core:os"
import "core:strings"
import "core:testing"

// World loads and checks modules from the repository for a test: `std` from
// src/shokado and everything else from shaders/lib and shaders/kernels.
World :: struct {
	registry: Registry,
	diagnostics: ir.Diagnostics,
	units: [dynamic]^Unit,
	loading: map[string]struct{},
}

Unit :: struct {
	name: string,
	source: []u8,
	ast: AST,
	result: ^Sema_Result,
}

world_init :: proc(world: ^World) {
	registry_init(&world.registry)
	ir.diagnostics_init(&world.diagnostics)
	world.loading = make(map[string]struct{})
}

world_destroy :: proc(world: ^World) {
	for unit in world.units {
		sema_destroy(unit.result)
		ast_destroy(&unit.ast)
		delete(unit.name)
		delete(unit.source)
		free(unit)
	}
	delete(world.units)
	delete(world.loading)
	registry_destroy(&world.registry)
	ir.diagnostics_destroy(&world.diagnostics)
}

world_options :: proc(world: ^World) -> Options {
	return {provider = {world, world_load}, registry = &world.registry}
}

world_load :: proc(data: rawptr, name: string) -> (^ir.Module, bool) {
	world := (^World)(data)
	for unit in world.units {
		if unit.name == name { return &unit.result.module, true }
	}
	if name in world.loading { return nil, false }
	roots := [?]string{"../../../src/shokado/", "../../../shaders/lib/", "../../../shaders/kernels/"}
	// gemm_dense and gemm_expert each declare a module called gemm_shape, and a
	// build picks one of them.
	file := "gemm_dense" if name == "gemm_shape" else name
	for root in roots {
		path := fmt.tprintf("%s%s%s.bento", #directory, root, file)
		bytes, err := os.read_entire_file(path, context.allocator)
		if err != nil { continue }
		world.loading[strings.clone(name, context.temp_allocator)] = {}
		unit := world_check(world, name, bytes, path)
		delete_key(&world.loading, name)
		return &unit.result.module, true
	}
	return nil, false
}

world_check :: proc(world: ^World, name: string, source: []u8, file: string) -> ^Unit {
	unit := new(Unit)
	unit.name, unit.source = strings.clone(name), source
	unit.ast, _ = parse(string(source), &world.diagnostics, file)
	unit.result, _ = check(&unit.ast, &world.diagnostics, world_options(world))
	append(&world.units, unit)
	return unit
}

// check_text checks source that imports modules from the repository.
check_text :: proc(world: ^World, name, text: string) -> ^Unit {
	source := make([]u8, len(text))
	copy(source, text)
	return world_check(world, name, source, name)
}

expect_clean :: proc(t: ^testing.T, world: ^World, loc := #caller_location) -> bool {
	if world.diagnostics.error_count == 0 { return true }
	text := ir.diagnostics_format(&world.diagnostics)
	defer delete(text)
	testing.expectf(t, false, "unexpected errors:\n%s", text, loc = loc)
	return false
}

// expect_error checks source and wants an error that mentions a phrase.
expect_error :: proc(t: ^testing.T, text, phrase: string, loc := #caller_location) {
	world: World
	world_init(&world)
	defer world_destroy(&world)
	check_text(&world, "test", text)
	formatted := ir.diagnostics_format(&world.diagnostics)
	defer delete(formatted)
	testing.expectf(t, world.diagnostics.error_count > 0, "expected an error about '%s', found none", phrase, loc = loc)
	testing.expectf(t, strings.contains(formatted, phrase), "expected an error mentioning '%s', got:\n%s", phrase, formatted, loc = loc)
}

expect_ok :: proc(t: ^testing.T, text: string, loc := #caller_location) {
	world: World
	world_init(&world)
	defer world_destroy(&world)
	check_text(&world, "test", text)
	expect_clean(t, &world, loc)
}

load_unit :: proc(t: ^testing.T, name: string) -> (world: ^World, ok: bool) {
	world = new(World)
	world_init(world)
	module, found := world_load(world, name)
	if !testing.expectf(t, found && module != nil, "cannot load module '%s'", name) { return world, false }
	return world, expect_clean(t, world)
}

free_world :: proc(world: ^World) {
	world_destroy(world)
	free(world)
}

@(test)
test_constant_folding :: proc(t: ^testing.T) {
	world: World
	world_init(&world)
	defer world_destroy(&world)
	unit := check_text(&world, "folds", `
import std;
const BITS: u32 = (1 << 5) | 3;
const LEN: u32 = std::size_of![f32x4]();
const NEG: i32 = -7 / 2;
const HALF: f32 = 1.0 / 4.0;
const TABLE: [array; 3]u32 = [array; 3]u32 { 1, 2, 3 };
fn f() -> [array; BITS]f32 { let x: [array; BITS]f32; return x; }
`)
	expect_clean(t, &world)
	consts := unit.result.env.names
	bits := consts["BITS"][0].val
	testing.expect_value(t, bits.i, 35)
	testing.expect_value(t, consts["LEN"][0].val.i, 16)
	testing.expect_value(t, consts["NEG"][0].val.i, -3)
	testing.expect_value(t, consts["HALF"][0].val.f, 0.25)
	testing.expect_value(t, len(consts["TABLE"][0].val.items), 3)
}

@(test)
test_negative_single_constituent_vector :: proc(t: ^testing.T) {
	expect_error(t, "fn f(v: f32x4) { let a = f32x4 { v }; }", "one constituent of the same type")
	expect_ok(t, "fn f(v: f32x4) { let a = f32x4 { v.xyz, 1.0 }; let b = f32x4 { 0.0, 0.0, 0.0, 0.0 }; }")
}

@(test)
test_negative_calls_and_generics :: proc(t: ^testing.T) {
	expect_error(t, "import std;\nfn f(a: u32) -> u32 { return std::fma(a, a, a); }", "cannot call 'std::fma(u32, u32, u32)'")
	expect_error(t, "import std;\nfn f(a: f32, b: f32x4) { let c = std::min(a, b); }", "std::min")
	expect_error(t, "import std;\nfn f(a: f32) { std::simdgroup_add(a, .Missing); }", "no overload")
	expect_error(t, "import std;\nfn f(a: f32, m: std::Scan) { std::simdgroup_add(a, m); }", "must be a constant")
	expect_error(t, "fn g(const n: u32) {}\nfn f(a: u32) { g(a); }", "must be a constant")
	expect_error(t, "fn g(const n: u32) {}\nfn f() { g(4); }\nfn h() { g(); }", "cannot call 'g()'")
}

@(test)
test_negative_structure :: proc(t: ^testing.T) {
	expect_error(t, "struct A { x: u32, x: f32 }", "duplicate field")
	expect_error(t, "enum E { A, A }", "duplicate enumerator")
	expect_error(t, "fn f() { break; }", "only valid in a loop")
	expect_error(t, "fn f() -> u32 { }", "must return a value")
	expect_error(t, "fn f() { return 1; }", "returns 0 values")
	expect_error(t, "const A: u32 = B;\nconst B: u32 = A;", "depends on itself")
	expect_error(t, "fn f() { let a: [array; 0]u32; }", "")
}

// The kernels get constants appended per format, as scripts/lib/shaders/quant.sh does.
KERNEL_FORMAT_SUFFIX :: `
const FORMAT: quant_decode::Format = .Q4_K;
const FORMAT_BYTES: u32 = quant_decode::Q4K_BLOCK_BYTES;
const FORMAT_GRID: u32 = 1;
`

KERNEL_GATHER_SUFFIX :: `
const FORMAT: quant_decode::Format = .Q4_K;
const BLOCK_BYTES: u32 = quant_decode::Q4K_BLOCK_BYTES;
const BLOCK_VALUES: u32 = 256;
const GRID_LEN: u32 = 1;
`

// std_from_ir checks `std` with syntax available and then checks `text` against
// the module alone, the way a module compiled from `.sbc` bytes sees it.
std_from_ir :: proc(t: ^testing.T, text: string) -> (messages: string, ok: bool) {
	world, loaded := load_unit(t, "std")
	defer free_world(world)
	if !loaded { return }
	diagnostics: ir.Diagnostics
	ir.diagnostics_init(&diagnostics)
	defer ir.diagnostics_destroy(&diagnostics)
	std := &world.units[0].result.module
	load :: proc(data: rawptr, name: string) -> (^ir.Module, bool) {
		return (^ir.Module)(data), name == "std"
	}
	user_ast, _ := parse(text, &diagnostics, "user")
	defer ast_destroy(&user_ast)
	user, user_ok := check(&user_ast, &diagnostics, {provider = {std, load}})
	defer sema_destroy(user)
	return ir.diagnostics_format(&diagnostics), user_ok
}

@(test)
test_import_std_generic_shapes_from_ir_alone :: proc(t: ^testing.T) {
	messages, ok := std_from_ir(t, `
module user;
import std;
fn f(a: f32x4, b: f32x4, c: b32x4, m: [matrix; 3][vector; 2]f32, x: u32, y: u32, tile: &workgroup [array; 8]u32) -> u32 {
	let d: f32 = std::dot(a, b);
	let s: f32x4 = std::select(c, a, b);
	let t: [matrix; 2][vector; 3]f32 = std::transpose(m);
	let (low, high) = std::mul_extended(x, y);
	let old: u32 = std::atomic_add(&tile[0], low + high, .Workgroup, 0);
	return old;
}
`)
	defer delete(messages)
	testing.expectf(t, ok, "std shapes from the IR failed:\n%s", messages)
}

@(test)
test_statements_and_expressions :: proc(t: ^testing.T) {
	expect_ok(t, `
import std;
struct Inner { a: f32, b: u32x2 }
struct Outer {
	inner: Inner,
	list: [array; 4]f32,
	thread: struct { [[context(14)]] id: u32x3 },
}
enum Kind: u8 { Low = 1, High = 200 }
type Pair = f32x2;
const SCALE: f32 = 2.0;
const KIND: Kind = .High;
fn helper(v: &thread [array; 4]f32, m: [matrix; 4][vector; 4]f32) -> f32x4 {
	let col = m * f32x4 { v[0], v[1], v[2], v[3] };
	return col * SCALE;
}
fn body(o: &thread Outer, n: u32) -> f32 with (wg: std::WorkGroup) {
	let total: f32 = 0.0;
	for let i: u32 = 0; i < n; i += 1 {
		total += o.list[i & 3];
	}
	for k in 0 ..< 4 {
		total = total + (k as f32);
	}
	let [x, y] = Pair { 1.0, 2.0 };
	let q = f32x4 { x, y, 3.0, 4.0 };
	q.rg = q.ba;
	q.xyz *= 2.0;
	thread if wg.thread.id.x == 0 && n > 1 {
		total = total > 1.0 ? total : -total;
	} else if n == 0 {
		total = 0.0;
	}
	workgroup if wg.id.x > 0 { total += 1.0; }
	let level = 3;
	let shifted = 1 << level;
	let masked: u32 = ~7 & shifted;
	const if KIND == .High { total += 1.0; } else { total += 2.0; }
	let sample = std::sin(total) + std::fma(x, y, total);
	[[math(.Contract)]] {
		total = total * x + y;
	}
	return sample + q.x + (masked as f32);
}
`)
}

@(test)
test_entry_point_validation :: proc(t: ^testing.T) {
	expect_error(t, "struct B { [[storage(0)]] a: [array; _]u32, [[storage(0)]] b: [array; _]u32 }\n[[stage(.Compute), workgroup_size(64)]] fn main(cs: B) {}", "used twice")
	expect_error(t, "struct B { [[immediate(0)]] a: u32, [[immediate(2)]] b: u32 }\n[[stage(.Compute), workgroup_size(64)]] fn main(cs: B) {}", "overlaps")
	expect_error(t, "[[stage(.Compute)]] fn main() {}", "needs a 'workgroup_size'")
	expect_error(t, "[[stage(.Compute), workgroup_size(0)]] fn main() {}", "must not be zero")
	expect_error(t, "import std;\n[[stage(.Compute), workgroup_size(1)]] fn main() with (f: std::Fragment) {}", "not available in this shader stage")
	expect_error(t, "struct S { [[context(13)]] id: u32 }", "has type u32x3")
	expect_error(t, "[[bogus]] fn f() {}", "unknown attribute")
	// Two entry points may use the same immediate range: each is validated alone.
	expect_ok(t, `
struct P { [[immediate(0)]] a: u32 }
struct Q { [[immediate(0)]] b: f32 }
[[stage(.Compute), workgroup_size(1)]] fn first(p: P) {}
[[stage(.Compute), workgroup_size(1)]] fn second(q: Q) {}
`)
}

@(test)
test_reference_overlap_checking :: proc(t: ^testing.T) {
	prefix :: `
struct Pair { x: u32, y: u32 }
fn swap(a: &thread u32, b: &thread u32) {
	let tmp = *a;
	*a = *b;
	*b = tmp;
}
fn touch_pair(p: &thread Pair, x: &thread u32) { *x = p.y; }
fn read_both(a: &thread u32, b: &thread u32) -> u32 { return *a + *b; }
fn swap_vec(a: &thread f32x2, b: &thread f32x2) {
	let tmp = *a;
	*a = *b;
	*b = tmp;
}
`
	expect_error(t, prefix + "fn f(a: &thread u32) { swap(a, a); }", "overlapping reference arguments")
	expect_error(t, prefix + "fn f(arr: &thread [array; 4]u32) { swap(&arr[0], &arr[0]); }", "overlapping reference arguments")
	expect_error(t, prefix + "fn f(arr: &thread [array; 4]u32, i: u32, j: u32) { swap(&arr[i], &arr[j]); }", "overlapping reference arguments")
	expect_error(t, prefix + "fn f(p: &thread Pair) { swap(&p.x, &p.x); }", "overlapping reference arguments")
	expect_error(t, prefix + "fn f(p: &thread Pair) { touch_pair(p, &p.x); }", "overlapping reference arguments")
	expect_ok(t, prefix + "fn f(p: &thread Pair) { swap(&p.x, &p.y); }")
	expect_ok(t, prefix + "fn f(arr: &thread [array; 4]u32) { swap(&arr[0], &arr[1]); }")
	expect_ok(t, prefix + "fn f(a: &thread u32) { let _ = read_both(a, a); }")
	expect_ok(t, prefix + "fn f(a: &thread u32, b: &thread u32) { swap(a, b); }")
	expect_ok(t, prefix + "fn f(v: &thread f32x4) { swap_vec(&v.xy, &v.zw); }")
}
