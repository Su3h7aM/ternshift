package shokado

import "core:os"
import "core:strconv"
import "core:strings"
import "core:testing"
import "ir"
import "link"

// End-to-end regression suite for the features this port adds to upstream Bento:
// Bento source -> SBC -> link -> SPIR-V, validated with spirv-val and
// inspected with spirv-dis.

@(private)
features_compile :: proc(t: ^testing.T, name: string, source: string, imports: [][]u8 = nil) -> (sbc_bytes: []u8, ok: bool) {
	bytes, diagnostics, err := compile_sbc(name, source, imports)
	defer delete(diagnostics)
	if !testing.expectf(t, err == .None, "compile %s: %v\n%s", name, err, diagnostics) { return nil, false }
	return bytes, true
}

@(private)
features_link :: proc(
	t: ^testing.T,
	modules: [][]u8,
	opts: Link_Options,
	label: string,
) -> (spirv_bytes: []u8, disassembly: string, ok: bool) {
	bytes, diagnostics, err := link_spirv(modules, opts)
	defer delete(diagnostics)
	if !testing.expectf(t, err == .None, "link %s: %v\n%s", label, err, diagnostics) { return nil, "", false }
	file, file_err := os.create_temp_file("", "shokado-features-*.spv")
	if !testing.expectf(t, file_err == nil, "link %s: cannot create temp file: %v", label, file_err) {
		delete(bytes)
		return nil, "", false
	}
	path := strings.clone(os.name(file), context.temp_allocator)
	_, write_err := os.write(file, bytes)
	os.close(file)
	defer os.remove(path)
	if !testing.expectf(t, write_err == nil, "link %s: cannot write SPIR-V: %v", label, write_err) {
		delete(bytes)
		return nil, "", false
	}
	val_state, val_stdout, val_stderr, val_err := os.process_exec(
		{command = {"spirv-val", "--target-env", "vulkan1.2", path}},
		context.allocator,
	)
	defer delete(val_stdout)
	defer delete(val_stderr)
	if !testing.expectf(t, val_err == nil, "spirv-val %s could not run: %v", label, val_err) {
		delete(bytes)
		return nil, "", false
	}
	if !testing.expectf(t, val_state.exit_code == 0, "spirv-val %s failed:\n%s", label, string(val_stderr)) {
		delete(bytes)
		return nil, "", false
	}
	dis_state, dis_stdout, dis_stderr, dis_err := os.process_exec({command = {"spirv-dis", path}}, context.allocator)
	defer delete(dis_stderr)
	if !testing.expectf(
		t,
		dis_err == nil && dis_state.exit_code == 0,
		"spirv-dis %s failed: %v\n%s",
		label,
		dis_err,
		string(dis_stderr),
	) {
		delete(dis_stdout)
		delete(bytes)
		return nil, "", false
	}
	return bytes, string(dis_stdout), true
}

// features_push_offsets returns the Member Offset decorations of the
// PushConstant struct in a spirv-dis listing, in member order.
@(private)
features_push_offsets :: proc(disassembly: string) -> (offsets: []int, ok: bool) {
	target := ""
	result := make([dynamic]int, context.temp_allocator)
	for line in strings.split_lines(disassembly, context.temp_allocator) {
		fields := strings.fields(line, context.temp_allocator)
		for field, index in fields {
			if target == "" && field == "PushConstant" && index + 1 < len(fields) {
				target = fields[index + 1]
			}
		}
	}
	if target == "" { return nil, false }
	for line in strings.split_lines(disassembly, context.temp_allocator) {
		fields := strings.fields(line, context.temp_allocator)
		if len(fields) < 5 || fields[0] != "OpMemberDecorate" || fields[1] != target { continue }
		if fields[3] != "Offset" { continue }
		value, parse_ok := strconv.parse_int(fields[4])
		if !parse_ok { return nil, false }
		append(&result, value)
	}
	return result[:], true
}

@(private)
features_expect_push_offsets :: proc(t: ^testing.T, disassembly: string, want: []int, label: string) {
	got, ok := features_push_offsets(disassembly)
	if !testing.expectf(t, ok, "%s: no PushConstant struct in spirv-dis output", label) { return }
	testing.expectf(t, len(got) == len(want), "%s: push offsets %v, want %v", label, got, want)
	for value, index in want {
		if index < len(got) {
			testing.expectf(t, got[index] == value, "%s: push member %d offset %d, want %d", label, index, got[index], value)
		}
	}
}

// The upstream PR #64 pattern: constant(0) lands at binding 7 while
// storage(0) stays at binding 0, instead of storage shifting past constants.
@(private)
features_locator :: proc(data: rawptr, global_name: string, kind: ir.Address_Space, raw_binding: u32) -> (set: u32, binding: u32, ok: bool) {
	_ = data
	_ = global_name
	#partial switch kind {
	case .Constant:
		if raw_binding == 0 { return 0, 7, true }
	case .Storage:
		if raw_binding == 0 { return 0, 0, true }
	case:
	}
	return 0, 0, false
}

@(test)
test_features_requires :: proc(t: ^testing.T) {
	library, compiled := features_compile(t, "lighting.bento", `
module lighting;
enum Model { Lambert, Toon }
feature Quality { Shading: Model }
feature Lighting {
	Cascades: b32 requires Shadows,
	Shadows: b32,
	Specular: b32,
}
fn shade() -> u32 requires Quality.Shading != .Toon || !Lighting.Specular {
	return 7;
}
export fn render() -> u32 {
	const if Lighting.Cascades { return shade(); }
	return 1;
}
`)
	if !compiled { return }
	defer delete(library)
	entry, entry_ok := features_compile(t, "entry.bento", `
import lighting;
feature Pass { Enabled: b8 }
struct Bindings { [[storage(0)]] out: [array; _]u32 }
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) requires Pass.Enabled == true {
	cs.out[0] = lighting::render();
}
`, {library})
	if !entry_ok { return }
	defer delete(entry)
	for variant in ([?]struct {
		cascades, shadows, specular, enabled, target, clause: string,
	}{
		{"true", "true", "false", "true", "", ""},
		{"false", "false", "true", "true", "", ""},
		{"true", "false", "false", "true", "Lighting.Cascades", "requires Shadows"},
		{"true", "true", "true", "true", "shade", "requires Quality.Shading != .Toon || !Lighting.Specular"},
		{"false", "false", "false", "false", "main", "requires Pass.Enabled == true"},
	}) {
		overrides := []Feature_Override{
			{"", "Lighting", "Cascades", variant.cascades},
			{"", "Lighting", "Shadows", variant.shadows},
			{"", "Lighting", "Specular", variant.specular},
			{"", "Quality", "Shading", "Toon"},
			{"", "Pass", "Enabled", variant.enabled},
		}
		bytes, diagnostics, err := link_spirv({entry, library}, {entry = "main", features = overrides})
		defer delete(bytes)
		defer delete(diagnostics)
		if variant.target == "" {
			testing.expectf(t, err == .None && len(bytes) > 0, "link %v failed: %v %s", variant, err, diagnostics)
		} else {
			testing.expectf(t, err == .Specialize_Failed && strings.contains(diagnostics, variant.target) &&
				strings.contains(diagnostics, variant.clause), "link %v: %v %s", variant, err, diagnostics)
		}
	}
}

@(test)
test_features_guarded_binding :: proc(t: ^testing.T) {
	entry, compiled := features_compile(t, "guard.bento", `
feature Spec { UseAux: b32 }
struct Bindings {
	[[storage(0)]] a: [array; _]u32,
	[[storage(1), requires(Spec.UseAux)]] aux: [array; _]u32,
	[[storage(2)]] out: [array; _]u32,
}
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) {
	const if Spec.UseAux {
		cs.out[0] = cs.a[0] + cs.aux[0];
	} else {
		cs.out[0] = cs.a[0];
	}
}
`)
	if !compiled { return }
	defer delete(entry)
	for enabled in ([?]string{"false", "true"}) {
		opts := Link_Options{entry = "main", features = {{"", "Spec", "UseAux", enabled}}}
		bytes, listing, ok := features_link(t, {entry}, opts, enabled)
		if !ok { return }
		defer delete(bytes)
		defer delete(listing)
		testing.expect(t, strings.contains(listing, " Binding 0\n"))
		testing.expect(t, strings.contains(listing, " Binding 2\n"))
		testing.expect(t, strings.contains(listing, " Binding 1\n") == (enabled == "true"))
		testing.expect_value(t, strings.count(listing, " Binding "), 3 if enabled == "true" else 2)
	}
}

@(test)
test_features_disabled_binding_access :: proc(t: ^testing.T) {
	entry, compiled := features_compile(t, "disabled.bento", `
feature Spec { UseAux: b32 }
struct Bindings {
	[[storage(1), requires(Spec.UseAux)]] aux: [array; _]u32,
}
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) { cs.aux[0] = 1; }
`)
	if !compiled { return }
	defer delete(entry)
	bytes, diagnostics, err := link_spirv({entry}, {entry = "main", features = {{"", "Spec", "UseAux", "false"}}})
	defer delete(bytes)
	defer delete(diagnostics)
	testing.expectf(t, err == .Specialize_Failed && strings.contains(diagnostics, "aux") &&
		strings.contains(diagnostics, "requires Spec.UseAux") && strings.contains(diagnostics, "disabled.bento"),
		"%v %s", err, diagnostics)
}

// 1. Independent compute entry point interfaces: two entries in one module
// with different immediate layouts at offset 0, linked separately and both
// exported as "main".
@(test)
test_features_independent_entry_points :: proc(t: ^testing.T) {
	source := `
struct ParamsA {
	a: u32,
	b: u32,
}
struct ParamsB {
	x: f32,
}
struct BindingsA {
	[[immediate(0)]] pc: ParamsA,
	[[storage(0)]] out: [array; _]u32,
}
struct BindingsB {
	[[immediate(0)]] pc: ParamsB,
	[[storage(0)]] out: [array; _]f32,
}
[[stage(.Compute), workgroup_size(1)]]
fn entry_a(cs: BindingsA) {
	cs.out[0] = cs.pc.a + cs.pc.b;
}
[[stage(.Compute), workgroup_size(1)]]
fn entry_b(cs: BindingsB) {
	cs.out[0] = cs.pc.x * 2.0;
}
`
	sbc_bytes, compiled := features_compile(t, "features_entries.bento", source)
	if !compiled { return }
	defer delete(sbc_bytes)
	cases := [?]struct {
		entry: string,
		want: []int,
	}{
		{"entry_a", {0, 4}},
		{"entry_b", {0}},
	}
	for entry_case in cases {
		opts := Link_Options{entry = entry_case.entry, export_name = "main"}
		spirv_bytes, disassembly, linked := features_link(t, {sbc_bytes}, opts, entry_case.entry)
		defer delete(spirv_bytes)
		defer delete(disassembly)
		if !linked { continue }
		testing.expectf(
			t,
			strings.contains(disassembly, "OpEntryPoint GLCompute") && strings.contains(disassembly, "\"main\""),
			"%s: OpEntryPoint must export \"main\", got:\n%s",
			entry_case.entry,
			disassembly,
		)
		features_expect_push_offsets(t, disassembly, entry_case.want, entry_case.entry)
	}
}

// 2. Dead push-constant member elimination preserving offsets: only member
// c (offset 8) is read, so the push block keeps just Offset 8.
@(test)
test_features_dead_push_member :: proc(t: ^testing.T) {
	source := `
feature Spec {
	OnlyC: b8,
}
struct Params {
	a: u32,
	b: u32,
	c: u32,
}
struct Bindings {
	[[immediate(0)]] pc: Params,
	[[storage(0)]] out: [array; _]u32,
}
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) {
	const if Spec.OnlyC {
		cs.out[0] = cs.pc.c;
	} else {
		cs.out[0] = cs.pc.a;
	}
}
`
	sbc_bytes, compiled := features_compile(t, "features_dead_push.bento", source)
	if !compiled { return }
	defer delete(sbc_bytes)
	features := []Feature_Override{{"", "Spec", "OnlyC", "true"}}
	spirv_bytes, disassembly, linked := features_link(t, {sbc_bytes}, {entry = "main", features = features}, "dead-push OnlyC=true")
	defer delete(spirv_bytes)
	defer delete(disassembly)
	if !linked { return }
	features_expect_push_offsets(t, disassembly, []int{8}, "dead-push OnlyC=true")
	testing.expectf(t, !strings.contains(disassembly, "Offset 4"), "dead members at offset 4 must be gone:\n%s", disassembly)
}

// 3. Variant-dependent storage buffer types: two conflicting storage(0)
// declarations (u32 and f32 buffers) where a feature const if selects which
// one the kernel uses. The dead variant must not collide at link time.
@(test)
test_features_variant_storage_types :: proc(t: ^testing.T) {
	source := `
feature Spec {
	UseF32: b8,
}
struct U32Bindings {
	[[storage(0)]] buf_u32: [array; _]u32,
}
struct F32Bindings {
	[[storage(0)]] buf_f32: [array; _]f32,
}
[[stage(.Compute), workgroup_size(1)]]
fn main(u: U32Bindings, f: F32Bindings) {
	const if Spec.UseF32 {
		f.buf_f32[0] = 1.5;
	} else {
		u.buf_u32[0] = 7;
	}
}
`
	sbc_bytes, compiled := features_compile(t, "features_variant_storage.bento", source)
	if !compiled { return }
	defer delete(sbc_bytes)
	for use_f32 in ([?]bool{true, false}) {
		value := "true" if use_f32 else "false"
		features := []Feature_Override{{"", "Spec", "UseF32", value}}
		label := "variant-storage UseF32=true" if use_f32 else "variant-storage UseF32=false"
		spirv_bytes, disassembly, linked := features_link(t, {sbc_bytes}, {entry = "main", features = features}, label)
		defer delete(spirv_bytes)
		defer delete(disassembly)
		if !linked { continue }
		if use_f32 {
			testing.expectf(t, strings.contains(disassembly, "OpTypeRuntimeArray %float"), "%s: f32 variant must declare a float runtime array:\n%s", label, disassembly)
			testing.expectf(t, !strings.contains(disassembly, "OpTypeRuntimeArray %uint"), "%s: f32 variant must not declare a uint runtime array:\n%s", label, disassembly)
		} else {
			testing.expectf(t, strings.contains(disassembly, "OpTypeRuntimeArray %uint"), "%s: u32 variant must declare a uint runtime array:\n%s", label, disassembly)
			testing.expectf(t, !strings.contains(disassembly, "OpTypeRuntimeArray %float"), "%s: u32 variant must not declare a float runtime array:\n%s", label, disassembly)
		}
	}
}

// 4. Link-time feature const if inside a generic function: both feature
// variants of the generic helper link and validate.
@(test)
test_features_generic_const_if :: proc(t: ^testing.T) {
	std_bytes, std_ok := compile_repo_file(t, "third_party/shokado/std.bento", nil)
	if !std_ok { return }
	defer delete(std_bytes)
	source := `
import std;
feature Spec {
	Fast: b8,
}
struct Bindings {
	[[storage(0)]] inp: [array; _]f32,
	[[storage(1)]] out: [array; _]f32,
}
fn scale_sum[T: FloatingLike](a: T, b: T, c: T) -> T {
	const if Spec.Fast {
		return std::fma(a, b, c);
	} else {
		return std::min(a, c);
	}
}
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) {
	cs.out[0] = scale_sum(cs.inp[0], cs.inp[1], cs.inp[2]);
}
`
	sbc_bytes, compiled := features_compile(t, "features_generic.bento", source, {std_bytes})
	if !compiled { return }
	defer delete(sbc_bytes)
	for fast in ([?]bool{true, false}) {
		value := "true" if fast else "false"
		features := []Feature_Override{{"", "Spec", "Fast", value}}
		label := "generic-const-if Fast=true" if fast else "generic-const-if Fast=false"
		spirv_bytes, disassembly, linked := features_link(t, {std_bytes, sbc_bytes}, {entry = "main", features = features}, label)
		defer delete(spirv_bytes)
		defer delete(disassembly)
		if !linked { continue }
		if fast {
			testing.expectf(t, strings.contains(disassembly, "Fma"), "%s: fast arm must keep the fma:\n%s", label, disassembly)
		} else {
			testing.expectf(t, strings.contains(disassembly, "NMin"), "%s: slow arm must keep the min:\n%s", label, disassembly)
		}
	}
}

// 5. Per-scope floating-point contraction: a [[math(.Contract)]] block and a
// strict block in the same function, linked with no global math override.
// Strict ops carry NoContraction; contracted ops carry no decoration.
@(test)
test_features_per_scope_contraction :: proc(t: ^testing.T) {
	source := `
struct Bindings {
	[[storage(0)]] inp: [array; _]f32,
	[[storage(1)]] out: [array; _]f32,
}
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) {
	let x = cs.inp[0];
	let y = cs.inp[1];
	let z = cs.inp[2];
	let strict = x * y + z;
	let contracted: f32 = 0.0;
	[[math(.Contract)]] {
		contracted = x * y + z;
	}
	cs.out[0] = strict;
	cs.out[1] = contracted;
}
`
	sbc_bytes, compiled := features_compile(t, "features_contraction.bento", source)
	if !compiled { return }
	defer delete(sbc_bytes)
	// No Gen_Flags at all: no global Math_Contract / Math_All override.
	spirv_bytes, disassembly, linked := features_link(t, {sbc_bytes}, {entry = "main"}, "per-scope contraction")
	defer delete(spirv_bytes)
	defer delete(disassembly)
	if !linked { return }
	no_contraction := strings.count(disassembly, "NoContraction")
	testing.expectf(
		t,
		no_contraction == 2,
		"strict mul+add must carry exactly 2 NoContraction decorations, got %d:\n%s",
		no_contraction,
		disassembly,
	)
	testing.expectf(
		t,
		!strings.contains(disassembly, "FPFastMathMode"),
		"vulkan1.2 without float-controls2 must not emit FPFastMathMode:\n%s",
		disassembly,
	)
}

// 6. Explicit Binding_Locator callback: constant(0) is placed at
// (set=0, binding=7) and storage(0) at (set=0, binding=0), so the storage
// binding does not shift past the constant buffer.
@(test)
test_features_binding_locator :: proc(t: ^testing.T) {
	source := `
struct Bindings {
	[[constant(0)]] table: [array; _]u32,
	[[storage(0)]] out: [array; _]u32,
}
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) {
	cs.out[0] = cs.table[0] + 1;
}
`
	sbc_bytes, compiled := features_compile(t, "features_locator.bento", source)
	if !compiled { return }
	defer delete(sbc_bytes)
	locator := link.Binding_Locator{locate = features_locator}
	spirv_bytes, disassembly, linked := features_link(
		t,
		{sbc_bytes},
		{entry = "main", locator = locator},
		"binding-locator custom",
	)
	defer delete(spirv_bytes)
	defer delete(disassembly)
	if !linked { return }
	testing.expectf(t, strings.contains(disassembly, "Binding 7"), "custom locator must place constant(0) at Binding 7:\n%s", disassembly)
	testing.expectf(t, strings.contains(disassembly, "Binding 0"), "custom locator must keep storage(0) at Binding 0:\n%s", disassembly)
	// Contrast: without a locator storage shifts past the constant buffer.
	plain_bytes, plain_disassembly, plain_linked := features_link(t, {sbc_bytes}, {entry = "main"}, "binding-locator default")
	defer delete(plain_bytes)
	defer delete(plain_disassembly)
	if !plain_linked { return }
	testing.expectf(t, strings.contains(plain_disassembly, "Binding 1"), "default placement must shift storage(0) to Binding 1:\n%s", plain_disassembly)
	testing.expectf(t, !strings.contains(plain_disassembly, "Binding 7"), "default placement must not use Binding 7:\n%s", plain_disassembly)
}

// Generic function with const value parameter and const array length using
// feature-dependent `const if` (including mixed b8 feature && b32 const-generic
// comparison) and `const for` with inclusive feature bound (`<=`), plus dead
// workgroup var / storage binding pruning under optimization.
@(test)
test_features_generic_const_param_and_const_for :: proc(t: ^testing.T) {
	source := `
enum Mode { Fast, Slow }
feature Spec {
	Mode: Mode,
	Flag: b8,
	Count: u32,
}
struct Bindings {
	[[storage(0)]] out: [array; _]u32,
	[[storage(1)]] extra: [array; _]u32,
}
fn helper(const N: u32, out: &storage [array; _]u32, extra: &storage [array; _]u32) {
	const if Spec.Mode == .Fast && Spec.Flag && N > 2 {
		let sum: u32 = 0;
		const for let i: u32 = 0; i <= Spec.Count; i += 1 {
			sum += i + N;
		}
		out[0] = sum;
	} else {
		let scratch: workgroup [array; 16]u32;
		scratch[0] = extra[0];
		out[0] = scratch[0] + N;
	}
}
fn helper_arr(x: &thread [array; const N]u32) -> u32 {
	const if Spec.Flag && N > 2 {
		return x[0] + N;
	} else {
		return x[0] + 1;
	}
}
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) {
	let arr: [array; 4]u32 = { 1, 2, 3, 4 };
	helper(4, &cs.out, &cs.extra);
	cs.out[1] = helper_arr(&arr);
}
`
	sbc_bytes, compiled := features_compile(t, "features_generic_const.bento", source)
	if !compiled { return }
	defer delete(sbc_bytes)

	// Fast arm: Spec.Count=3 with `i <= Spec.Count` runs 4 iterations (i=0..3):
	// sum = (0+4)+(1+4)+(2+4)+(3+4) = 22. Dead arm's workgroup var and
	// binding 1 must be pruned.
	fast_features := []Feature_Override{
		{"", "Spec", "Mode", "Fast"},
		{"", "Spec", "Flag", "true"},
		{"", "Spec", "Count", "3"},
	}
	fast_bytes, fast_dis, fast_ok := features_link(
		t, {sbc_bytes}, {entry = "main", features = fast_features, flags = {.Opt}}, "generic-const Fast",
	)
	defer delete(fast_bytes)
	defer delete(fast_dis)
	if fast_ok {
		testing.expectf(t, strings.contains(fast_dis, "%uint_3 = OpConstant %uint 3"), "inclusive const for must include iteration i=3:\n%s", fast_dis)
		testing.expectf(t, strings.count(fast_dis, "OpIAdd %uint") == 7, "expected 6 adds from i=0..3 plus 1 in helper_arr:\n%s", fast_dis)
		testing.expectf(t, !strings.contains(fast_dis, "Workgroup"), "dead arm workgroup var must be pruned:\n%s", fast_dis)
		testing.expectf(t, !strings.contains(fast_dis, "Binding 1"), "dead arm storage binding must be pruned:\n%s", fast_dis)
	}

	// Slow arm: keeps workgroup var and binding 1.
	slow_features := []Feature_Override{
		{"", "Spec", "Mode", "Slow"},
		{"", "Spec", "Flag", "false"},
		{"", "Spec", "Count", "3"},
	}
	slow_bytes, slow_dis, slow_ok := features_link(
		t, {sbc_bytes}, {entry = "main", features = slow_features, flags = {.Opt}}, "generic-const Slow",
	)
	defer delete(slow_bytes)
	defer delete(slow_dis)
	if slow_ok {
		testing.expectf(t, strings.contains(slow_dis, "Workgroup"), "live arm workgroup var must remain:\n%s", slow_dis)
		testing.expectf(t, strings.contains(slow_dis, "Binding 1"), "live arm storage binding must remain:\n%s", slow_dis)
	}
}

@(test)
test_fake_workgroup_if_rejected_end_to_end :: proc(t: ^testing.T) {
	source := `
import std;
struct Bindings {
	[[storage(0)]] out: [array; _]u32,
}
[[stage(.Compute), workgroup_size(64)]]
fn main(cs: Bindings) with (wg: std::WorkGroup) {
	workgroup if wg.thread.id.x < 16 {
		std::barrier(.Workgroup, .Workgroup, std::ACQUIRE_RELEASE | std::WORKGROUP_MEMORY);
		cs.out[wg.thread.id.x] = 1;
	}
}
`
	// Compile std + shader to SBC, then link with optimization and verification active.
	std_src :: #load("../../third_party/shokado/std.bento", string)
	std_sbc, std_diags, std_err := compile_sbc("std.bento", std_src)
	defer delete(std_diags)
	if !testing.expectf(t, std_err == .None, "compile std: %v\n%s", std_err, std_diags) { return }
	defer delete(std_sbc)

	sbc_bytes, compiled := features_compile(t, "fake_wg.bento", source, {std_sbc})
	if !compiled { return }
	defer delete(sbc_bytes)

	spirv_bytes, diags, err := link_spirv({std_sbc, sbc_bytes}, {entry = "main", flags = {.Opt}})
	defer delete(spirv_bytes)
	defer delete(diags)
	testing.expect(t, err != .None)
	testing.expectf(t, strings.contains(diags, "less uniform than its declared scope"), "unexpected diags:\n%s", diags)
}
