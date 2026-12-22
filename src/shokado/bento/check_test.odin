package bento

import "../ir"
import "core:fmt"
import "core:os"
import "core:strings"
import "core:testing"

// World loads and checks modules from the repository for a test: `std` from
// third_party/shokado and everything else from shaders/lib and shaders/kernels.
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
	roots := [?]string{"../../../third_party/shokado/", "../../../shaders/lib/", "../../../shaders/kernels/"}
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
test_std_checks :: proc(t: ^testing.T) {
	world, ok := load_unit(t, "std")
	defer free_world(world)
	if !ok { return }
	std := world.units[0].result
	testing.expect(t, len(std.module.functions) > 400, "std declares many functions")
	testing.expect(t, len(std.module.exports) > 400, "std exports its functions")
}

@(test)
test_library_modules_check :: proc(t: ^testing.T) {
	for name in ([?]string{"subgroups", "norm_core", "reduce", "rope", "topk", "quant_decode", "gemm_core", "gemm_dense", "gemm_expert", "route_plan"}) {
		world, ok := load_unit(t, name)
		defer free_world(world)
		testing.expectf(t, ok, "module '%s' did not check", name)
	}
}

@(test)
test_argmax_kernel_checks :: proc(t: ^testing.T) {
	world: World
	world_init(&world)
	defer world_destroy(&world)
	path := fmt.tprintf("%s../../../shaders/kernels/argmax.bento", #directory)
	bytes, err := os.read_entire_file(path, context.allocator)
	if !testing.expectf(t, err == nil, "cannot read %s", path) { return }
	unit := world_check(&world, "argmax", bytes, path)
	expect_clean(t, &world)
	testing.expect_value(t, len(unit.result.module.entry_points), 1)
	entry := unit.result.module.entry_points[0]
	testing.expect_value(t, entry.stage, ir.Stage.Compute)
	testing.expect_value(t, entry.workgroup_size[0], ir.Local_Size_Dimension(u32(256)))
}

// A kernel is written once and gets its constants appended per format, after
// main, so the order of declarations must not matter.
@(test)
test_declaration_order_is_free :: proc(t: ^testing.T) {
	expect_ok(t, `
import std;
fn twice(x: u32) -> u32 { return x * FACTOR; }
const FACTOR: u32 = BASE + 1;
const BASE: u32 = 1;
`)
}

@(test)
test_overload_resolution :: proc(t: ^testing.T) {
	world: World
	world_init(&world)
	defer world_destroy(&world)
	unit := check_text(&world, "overloads", `
import std;
fn run_all(a: f32, b: f32x4, c: i32, d: u32, e: u32x4, f: i32) {
	let p = std::fma(a, a, a);
	let q = std::fma(b, b, b);
	let m = std::min(c, c);
	let n = std::min(d, 7);
	let o = std::min(a, 1.0);
	let x = std::bitfield_extract(c, 1, 2);
	let y = std::bitfield_extract(e, 1, 2);
	let z: u32x4 = y;
	let w: i32 = x;
	let (lo, hi) = std::mul_extended(d, d);
	let s: u32 = lo + hi;
	let s1: f32 = std::simdgroup_add(a, .Reduce);
	let s2: u32 = std::simdgroup_add(d, .Inclusive);
	let s3: f32x4 = std::simdgroup_add(b, .Reduce, 16);
	let d1: f32 = std::dot(b, b);
	let d2: u32 = std::dot(e, e);
}
fn atomics(counter: &storage [array; _]u32, shared: &workgroup [array; 4]i32) {
	let before: u32 = std::atomic_add(&counter[0], 1, .Dispatch, 0);
	let after: i32 = std::atomic_add(&shared[1], 2, .Workgroup, 0);
}
`)
	expect_clean(t, &world)
	// The scoring picks the signed overload for an `i32`, and an integer
	// literal beside an unsigned argument becomes unsigned.
	found := 0
	for _, callee in unit.result.callees { found += 1 if callee.decl != nil else 0 }
	testing.expect(t, found >= 14, "calls resolve to their overloads")
	for node, callee in unit.result.callees {
		if callee.decl.name == "min" {
			opcode, _ := callee.decl.attrs.opcode.?
			result_type := unit.result.types[node]
			scalar, _ := ir.type_get(&unit.result.module.types, result_type).(ir.Scalar)
			want_op: ir.Op = .IMIN if scalar == .I32 else (.UMIN if scalar == .U32 else .FMIN)
			testing.expect_value(t, opcode, want_op)
		}
	}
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
test_feature_conditions_stay_symbolic :: proc(t: ^testing.T) {
	expect_ok(t, `
import std;
enum Mode { A, B }
feature Spec { Mode: Mode, Fast: b8 }
fn pick[T: FloatingLike](x: T) -> T {
	const if Spec.Mode == .A && Spec.Fast {
		return std::sin(x);
	} else const if Spec.Mode == .B || !Spec.Fast {
		return std::cos(x);
	} else {
		return x;
	}
}
`)
	expect_error(t, "feature Flags { Active: b32 requires 1 }", "a single boolean")
	expect_error(t, "fn f(active: b32) requires active {}", "constant boolean expression over features")
	expect_error(t, "[[spec_id(0)]] const FLAG: b32 = true; fn f() requires FLAG {}", "constant boolean expression over features")
}

@(test)
test_negative_type_mismatch :: proc(t: ^testing.T) {
	expect_error(t, "fn f() { let x: u32 = 1; let y: f32 = x; }", "expected f32, found u32")
	expect_error(t, "fn f(a: f32, b: u32) -> f32 { return a + b; }", "cannot apply '+' to f32 and u32")
	expect_error(t, "fn f() -> u32 { return true; }", "expected u32")
	expect_error(t, "fn f() { let x = missing; }", "unknown name 'missing'")
}

@(test)
test_negative_literal_range :: proc(t: ^testing.T) {
	expect_error(t, "fn f() { let x: u8 = 300; }", "does not fit u8")
	expect_error(t, "fn f() { let x: u32 = -1; }", "does not fit u32")
	expect_error(t, "fn f() { let x: i32 = 1.5; }", "expected i32, found float literal")
	expect_error(t, "const X: i8 = 128;", "does not fit i8")
}

@(test)
test_negative_swizzle_write :: proc(t: ^testing.T) {
	expect_error(t, "fn f(v: &thread f32x4) { v.xx = f32x2 { 1.0, 2.0 }; }", "repeated swizzle components")
	expect_ok(t, "fn f(v: &thread f32x4) { v.xy = f32x2 { 1.0, 2.0 }; v.wzyx = v.xyzw; }")
	expect_error(t, "fn f(v: f32x2) { let a = v.z; }", "reads a lane")
}

@(test)
test_negative_single_constituent_vector :: proc(t: ^testing.T) {
	expect_error(t, "fn f(v: f32x4) { let a = f32x4 { v }; }", "one constituent of the same type")
	expect_ok(t, "fn f(v: f32x4) { let a = f32x4 { v.xyz, 1.0 }; let b = f32x4 { 0.0, 0.0, 0.0, 0.0 }; }")
}

@(test)
test_negative_constant_arithmetic :: proc(t: ^testing.T) {
	expect_error(t, "const X: u32 = 4 / 0;", "division by zero")
	expect_error(t, "fn f(a: u32) -> u32 { return a % 0; }", "division by zero")
	expect_error(t, "fn f(a: u32) -> u32 { return a << 32; }", "out of range")
	expect_error(t, "fn f(a: u32) { let b = a; b >>= 40; }", "out of range")
	expect_error(t, "const X: u32 = 1 << 40;", "does not fit u32")
	expect_ok(t, "fn f(a: u32) -> u32 { return (a << 31) >> 1; }")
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

@(test)
test_kernel_corpus_checks :: proc(t: ^testing.T) {
	kernels := [?]string {
		"argmax", "attn_gqa", "attn_qsa", "dflash", "gather", "gdn", "gdn_verify", "gemm", "gemv", "gemv_split", "hc", "hc_rows",
		"moe_bucket", "moe_combine", "moe_plan", "moe_route", "norm", "norm_scalar", "ple", "qk_norm_rope",
	}
	for name in kernels {
		world: World
		world_init(&world)
		defer world_destroy(&world)
		path := fmt.tprintf("%s../../../shaders/kernels/%s.bento", #directory, name)
		bytes, err := os.read_entire_file(path, context.allocator)
		if !testing.expectf(t, err == nil, "cannot read %s", path) { continue }
		source := string(bytes)
		suffix := ""
		if strings.contains(source, "BLOCK_VALUES") {
			suffix = KERNEL_GATHER_SUFFIX
		} else if strings.contains(source, "FORMAT") {
			suffix = KERNEL_FORMAT_SUFFIX
		}
		full := transmute([]u8)strings.concatenate({source, suffix})
		delete(bytes)
		world_check(&world, name, full, path)
		if !expect_clean(t, &world) { testing.expectf(t, false, "kernel '%s' did not check", name) }
	}
}

@(test)
test_import_from_ir_alone :: proc(t: ^testing.T) {
	diagnostics: ir.Diagnostics
	ir.diagnostics_init(&diagnostics)
	defer ir.diagnostics_destroy(&diagnostics)
	lib_ast, _ := parse(`
module lib;
export const K: u32 = 7;
export enum Mode { A, B }
export struct P { x: u32 }
export feature Spec { Mode: Mode }
export fn inc(v: u32) -> u32 { return v + 1; }
export fn pick[T: FloatingLike](x: T, y: T) -> T { return x; }
`, &diagnostics, "lib")
	defer ast_destroy(&lib_ast)
	lib, lib_ok := check(&lib_ast, &diagnostics)
	defer sema_destroy(lib)
	testing.expect(t, lib_ok)
	testing.expect_value(t, len(lib.module.exports), 6)
	Provider :: struct {
		module: ^ir.Module,
	}
	provider_data := Provider{&lib.module}
	load :: proc(data: rawptr, name: string) -> (^ir.Module, bool) {
		return (^Provider)(data).module, name == "lib"
	}
	// No registry: the importer sees the module the way the IR holds it.
	user_ast, _ := parse(`
module user;
import lib;
fn f(a: f32) -> f32 {
	let p = lib::P { .x = lib::K };
	let n: u32 = lib::inc(p.x);
	let m: u32 = lib::inc(5);
	const if lib::Spec.Mode == .B {
		return lib::pick(a, 1.0);
	} else {
		return a;
	}
}
`, &diagnostics, "user")
	defer ast_destroy(&user_ast)
	user, user_ok := check(&user_ast, &diagnostics, {provider = {&provider_data, load}})
	defer sema_destroy(user)
	text := ir.diagnostics_format(&diagnostics)
	defer delete(text)
	testing.expectf(t, user_ok, "import from the IR failed:\n%s", text)
}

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
test_import_std_generic_shapes_reject_mismatch :: proc(t: ^testing.T) {
	messages, ok := std_from_ir(t, `
module user;
import std;
fn f(a: f32x4, b: f32x3, c: b32x4) -> f32 {
	return std::dot(a, b);
}
fn g(x: &thread u32) -> u32 {
	return std::atomic_add(x, 1, .Workgroup, 0);
}
`)
	defer delete(messages)
	testing.expect(t, !ok)
	testing.expect(t, strings.count(messages, "no overload") + strings.count(messages, "cannot call") >= 2, messages)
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
test_negative_vector_literals :: proc(t: ^testing.T) {
	expect_error(t, "fn f() { let a = f32x4 { f32x4 { 1.0, 2.0, 3.0, 4.0 } }; }", "one constituent of the same type")
	expect_error(t, "fn f() { let a = f32x4 { 1.0, 2.0 }; }", "takes 4 values")
	expect_error(t, "fn f() { let a = u32x2 { 1.5, 2 }; }", "float literal")
}

@(test)
test_exports_and_results :: proc(t: ^testing.T) {
	world: World
	world_init(&world)
	defer world_destroy(&world)
	unit := check_text(&world, "surface", `
module surface;
export const LIMIT: u32 = 4 * 4;
export struct Pair { lo: u32, hi: u32 }
[[math(.Reassoc)]] export fn mix(a: f32, b: f32) -> f32 { return a * b; }
`)
	expect_clean(t, &world)
	module := &unit.result.module
	testing.expect_value(t, len(module.exports), 3)
	global, ok := ir.global_get(module, 1)
	testing.expect(t, ok)
	value := const_from_ir(&module.constants, &module.types, global.initializer)
	testing.expect_value(t, value.i, 16)
	flags: ir.Math_Flags
	for _, found in unit.result.math { flags |= found }
	testing.expect(t, .Allow_Reassoc in flags, "the math attribute reaches the result")
}

@(test)
test_overload_scoring :: proc(t: ^testing.T) {
	// A literal prefers the overload on its fallback type, and a plain overload beats a generic one.
	expect_ok(t, `
fn pick(a: u32) -> u32 { return a; }
fn pick(a: i32) -> i32 { return a; }
fn pick[T: Numeric](a: T) -> T { return a; }
fn use() {
	let a: i32 = pick(1);
	let b: u32 = pick(1 as u32);
	let c: f32 = pick(1.5);
}
`)
	expect_error(t, "fn pick(a: u32) {}\nfn pick(a: u64) {}\nfn use() { pick(1); }", "ambiguous")
}
