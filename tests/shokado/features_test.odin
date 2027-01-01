package shokado

import "core:fmt"
import "core:os"
import "core:strings"
import "core:testing"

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

@(test)
test_portable_integer_pairs :: proc(t: ^testing.T) {
	std, compiled := compile_repo_file(t, "src/shokado/std.bento", nil)
	if !compiled {return}
	defer delete(std)
	for bits in ([?]int{8, 16, 32, 64}) {
		source: strings.Builder
		strings.builder_init(&source, context.temp_allocator)
		fmt.sbprint(&source, `
import std;
struct Bindings { [[storage(0)]] data: [array; _]u32 }
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) {
`)
		output := 2
		for prefix in ([?]string{"i", "u"}) {
			scalar := fmt.tprintf("%s%d", prefix, bits)
			for lanes in 1 ..= 4 {
				name := fmt.tprintf("%s_%d", scalar, lanes)
				lane := ""
				for index in 0 ..< 2 {
					value := fmt.tprintf("cs.data[%d] as %s", index, scalar)
					if lanes > 1 {
						lane = ".x"
						elements := [4]string{value, value, value, value}
						value = fmt.tprintf("[vector; %d]%s %s %s %s", lanes, scalar, "{", strings.join(elements[:lanes], ", ", context.temp_allocator), "}")
					}
					fmt.sbprintf(&source, "let v%s_%d = %s;\n", name, index, value)
				}
				for op in ([?]string{"add_sat", "sub_sat", "abs_diff", "hadd", "rhadd"}) {
					fmt.sbprintf(&source, "cs.data[%d] = std::%s(v%s_0, v%s_1)%s as u32;\n", output, op, name, name, lane)
					output += 1
				}
			}
		}
		fmt.sbprint(&source, "}")
		entry, ok := features_compile(t, "pairs.bento", strings.to_string(source), {std})
		if !ok {return}
		defer delete(entry)
		bytes, dis, linked := features_link(t, {std, entry}, {entry = "main", flags = {.Opt}}, "pairs")
		if !linked {return}
		defer delete(bytes)
		defer delete(dis)
		testing.expect(t, !strings.contains(dis, "INTEL"))
	}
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
test_workgroup_if_imported_barrier :: proc(t: ^testing.T) {
	std_sbc, std_ok := compile_repo_file(t, "src/shokado/std.bento", nil)
	if !std_ok { return }
	defer delete(std_sbc)
	subgroups_sbc, subgroups_ok := compile_repo_file(t, "shaders/lib/subgroups.bento", {std_sbc})
	if !subgroups_ok { return }
	defer delete(subgroups_sbc)
	helper_sbc, helper_ok := features_compile(t, "helper.bento", `
module helper;
export fn no_barrier() {}
`)
	if !helper_ok { return }
	defer delete(helper_sbc)

	// Valid: the barrier is in an imported helper, so single-module mixed
	// verification sees an external call and linking resolves the body.
	valid_src := `
import std;
import subgroups;
struct Bindings { [[storage(0)]] out: [array; _]u32 }
[[stage(.Compute), workgroup_size(64)]]
fn main(cs: Bindings) with (wg: std::WorkGroup) {
	let meta: workgroup [array; 10]u32;
	let tid = wg.thread.id.x;
	thread if tid == 0 { meta[8] = 1; }
	subgroups::wg_barrier();
	let step = meta[8];
	workgroup if step == 1 { cs.out[tid] = step; }
}
`
	valid_sbc, valid_ok := features_compile(t, "wg_load_imported_barrier_ok.bento", valid_src,
		[][]u8{std_sbc, subgroups_sbc})
	if valid_ok {
		defer delete(valid_sbc)
		bytes, dis, ok := features_link(t, [][]u8{std_sbc, subgroups_sbc, valid_sbc},
			{entry = "main", flags = {.Opt}}, "wg_load_imported_barrier_ok")
		defer delete(bytes)
		defer delete(dis)
		testing.expect(t, ok)
	}

	// Reject: the imported helper has no barrier, and a write can race with
	// the load even when the imported helper has a barrier.
	reject_cases := []struct {
		name:    string,
		src:     string,
		imports: [2][]u8,
		base:    [2][]u8,
	}{
		{
			"imported_helper_without_barrier",
			`
import std;
import helper;
struct Bindings { [[storage(0)]] out: [array; _]u32 }
[[stage(.Compute), workgroup_size(64)]]
fn main(cs: Bindings) with (wg: std::WorkGroup) {
	let meta: workgroup [array; 10]u32;
	let tid = wg.thread.id.x;
	thread if tid == 0 { meta[8] = 1; }
	helper::no_barrier();
	let step = meta[8];
	workgroup if step == 1 { cs.out[tid] = step; }
}
`,
			{std_sbc, helper_sbc},
			{std_sbc, helper_sbc},
		},
		{
			"race_after_imported_barrier",
			`
import std;
import subgroups;
struct Bindings { [[storage(0)]] out: [array; _]u32 }
[[stage(.Compute), workgroup_size(64)]]
fn main(cs: Bindings) with (wg: std::WorkGroup) {
	let meta: workgroup [array; 10]u32;
	let tid = wg.thread.id.x;
	thread if tid == 0 { meta[8] = 1; }
	subgroups::wg_barrier();
	thread if tid == 0 { meta[8] = 2; }
	let step = meta[8];
	workgroup if step == 1 { cs.out[tid] = step; }
}
`,
			{std_sbc, subgroups_sbc},
			{std_sbc, subgroups_sbc},
		},
	}
	for &tc in reject_cases {
		sbc_bytes, diag, err := compile_sbc(tc.name, tc.src, tc.imports[:])
		defer delete(sbc_bytes)
		defer delete(diag)
		if err == .None {
			bytes, link_diag, link_err := link_spirv({tc.base[0], tc.base[1], sbc_bytes},
				{entry = "main", flags = {.Opt}})
			defer delete(bytes)
			defer delete(link_diag)
			testing.expectf(t, link_err != .None &&
				(strings.contains(link_diag, "less uniform") || strings.contains(link_diag, "divergent")),
				"%s: expected uniformity error, got %v: %s", tc.name, link_err, link_diag)
		} else {
			testing.expectf(t, strings.contains(diag, "less uniform") || strings.contains(diag, "divergent"),
				"%s: expected uniformity error, got %v: %s", tc.name, err, diag)
		}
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
		testing.expectf(t, strings.contains(fast_dis, "%uint_22 = OpConstant %uint 22"), "inclusive const for must fold sum to 22:\n%s", fast_dis)
		testing.expectf(t, strings.count(fast_dis, "OpIAdd %uint") == 1, "expected 1 add in helper_arr after folding the const loop:\n%s", fast_dis)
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
test_features_workgroup_size_expr :: proc(t: ^testing.T) {
	source := `
enum Phase { Decode, Prefill }
feature PhaseSpec { Phase: Phase }
const WG_SIZE: u32 = PhaseSpec.Phase == .Prefill ? 256 : 128;
struct Bindings { [[storage(0)]] out: [array; _]u32 }
[[stage(.Compute), workgroup_size(WG_SIZE)]]
fn main(cs: Bindings) {
	cs.out[0] = WG_SIZE;
}
[[stage(.Compute), workgroup_size(PhaseSpec.Phase == .Prefill ? 64 : 32)]]
fn inline_main(cs: Bindings) {
	cs.out[0] = 1;
}
`
	sbc_bytes, compiled := features_compile(t, "features_wg_size.bento", source)
	if !compiled { return }
	defer delete(sbc_bytes)

	for variant in ([?]struct {
		entry, phase: string,
		want: u32,
	}{
		{"main", "Prefill", 256},
		{"main", "Decode", 128},
		{"inline_main", "Prefill", 64},
		{"inline_main", "Decode", 32},
	}) {
		features := []Feature_Override{{"", "PhaseSpec", "Phase", variant.phase}}
		wg_x, q_diag, q_err := resolve_workgroup_x({sbc_bytes}, {entry = variant.entry, features = features})
		defer delete(q_diag)
		testing.expectf(t, q_err == .None && wg_x == variant.want, "query %s/%s: got %d (%v)\n%s", variant.entry, variant.phase, wg_x, q_err, q_diag)

		label := variant.entry
		bytes, dis, ok := features_link(t, {sbc_bytes}, {entry = variant.entry, features = features, flags = {.Opt}}, label)
		defer delete(bytes)
		defer delete(dis)
		if ok {
			want_mode := "LocalSize 256 1 1"
			if variant.want == 128 { want_mode = "LocalSize 128 1 1" }
			if variant.want == 64 { want_mode = "LocalSize 64 1 1" }
			if variant.want == 32 { want_mode = "LocalSize 32 1 1" }
			testing.expectf(t, strings.contains(dis, want_mode), "%s/%s missing %q:\n%s", variant.entry, variant.phase, want_mode, dis)
		}
	}
}

@(test)
test_features_const_param_array_lengths :: proc(t: ^testing.T) {
	source := `
const HEAD_DIM: u32 = 128;
fn helper(pred_sh: &workgroup [array; const N]f32) -> f32 {
	return pred_sh[0];
}
fn run(out: &storage [array; _]u32, const WG_SIZE: u32) {
	const STATE_VEC4: u32 = HEAD_DIM / (WG_SIZE / 32);
	let s: [array; STATE_VEC4][vector; 4]f32;
	let pred_sh: workgroup [array; WG_SIZE]f32;
	pred_sh[0] = 1.0;
	let x: f32 = helper(&pred_sh);
	if x > 0.0 {
		out[0] = STATE_VEC4;
	}
	s[0] = { x, x, x, x };
	if s[0].x > 2.0 { out[1] = WG_SIZE; }
}
struct Bindings { [[storage(0)]] out: [array; _]u32 }
[[stage(.Compute), workgroup_size(128)]]
fn main_128(cs: Bindings) {
	run(&cs.out, 128);
}
[[stage(.Compute), workgroup_size(256)]]
fn main_256(cs: Bindings) {
	run(&cs.out, 256);
}
`
	sbc_bytes, compiled := features_compile(t, "features_const_param_arrays.bento", source)
	if !compiled { return }
	defer delete(sbc_bytes)

	for variant in ([?]struct {
		entry, want_wg, want_state: string,
	}{
		{"main_128", "%uint_128 = OpConstant %uint 128", "%uint_32 = OpConstant %uint 32"},
		{"main_256", "%uint_256 = OpConstant %uint 256", "%uint_16 = OpConstant %uint 16"},
	}) {
		bytes, dis, ok := features_link(t, {sbc_bytes}, {entry = variant.entry, flags = {.Opt}}, variant.entry)
		defer delete(bytes)
		defer delete(dis)
		if ok {
			testing.expectf(t, strings.contains(dis, variant.want_wg), "%s missing %q:\n%s", variant.entry, variant.want_wg, dis)
			testing.expectf(t, strings.contains(dis, variant.want_state), "%s missing %q:\n%s", variant.entry, variant.want_state, dis)
		}
	}
}

@(test)
test_features_bindings_forwarding :: proc(t: ^testing.T) {
	source := `
enum Phase { Decode, Prefill }
feature PhaseSpec { Phase: Phase }
const HEAD_DIM: u32 = 128;
const WG_SIZE: u32 = PhaseSpec.Phase == .Prefill ? 256 : 128;
struct Bindings {
	[[storage(0)]] out: [array; _]u32,
	[[storage(1)]] extra: [array; _]u32,
}
fn inner(b: Bindings, const W: u32) {
	b.out[0] = b.extra[0] + W;
}
fn run(cs: Bindings, const W: u32) {
	const STATE_VEC4: u32 = HEAD_DIM / (W / 32);
	let s: [array; STATE_VEC4][vector; 4]f32;
	let pred_sh: workgroup [array; W]f32;
	pred_sh[0] = 1.0;
	inner(cs, W);
	s[0] = { pred_sh[0], 0.0, 0.0, 0.0 };
	if s[0].x > 2.0 { cs.out[1] = STATE_VEC4; }
}
[[stage(.Compute), workgroup_size(WG_SIZE)]]
fn main(cs: Bindings) {
	run(cs, WG_SIZE);
}
`
	sbc_bytes, compiled := features_compile(t, "features_bindings_forwarding.bento", source)
	if !compiled { return }
	defer delete(sbc_bytes)

	for variant in ([?]struct {
		phase, want_mode, want_state: string,
	}{
		{"Prefill", "LocalSize 256 1 1", "%uint_16 = OpConstant %uint 16"},
		{"Decode", "LocalSize 128 1 1", "%uint_32 = OpConstant %uint 32"},
	}) {
		features := []Feature_Override{{"", "PhaseSpec", "Phase", variant.phase}}
		bytes, dis, ok := features_link(t, {sbc_bytes}, {entry = "main", features = features, flags = {.Opt}}, variant.phase)
		defer delete(bytes)
		defer delete(dis)
		if ok {
			testing.expectf(t, strings.contains(dis, variant.want_mode), "%s missing %q:\n%s", variant.phase, variant.want_mode, dis)
			testing.expectf(t, strings.contains(dis, variant.want_state), "%s missing %q:\n%s", variant.phase, variant.want_state, dis)
			testing.expectf(t, strings.contains(dis, "Binding 0") && strings.contains(dis, "Binding 1"), "%s missing bindings:\n%s", variant.phase, dis)
		}
	}
}

@(test)
test_const_for_unsigned_desc_and_inclusive_bounds :: proc(t: ^testing.T) {
	source := `
struct Bindings { [[storage(0)]] out: [array; _]u32 }
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) {
	let a: u32 = 0;
	const for let i: u32 = 4; i > 0; i -= 1 {
		a += i;
	}
	cs.out[0] = a;
	let b: u32 = 0;
	const for let j: u32 = 3; j >= 0; j -= 1 {
		b += j + 1;
	}
	cs.out[1] = b;
	let c: u32 = 0;
	const for let k: u8 = 253; k <= 255; k += 1 {
		c += k as u32;
	}
	cs.out[2] = c;
}
`
	sbc_bytes, compiled := features_compile(t, "const_for_bounds.bento", source)
	if !compiled { return }
	defer delete(sbc_bytes)
	bytes, dis, ok := features_link(t, {sbc_bytes}, {entry = "main", flags = {.Opt}}, "const_for_bounds")
	defer delete(bytes)
	defer delete(dis)
	if ok {
		testing.expectf(t, strings.contains(dis, "%uint_10 = OpConstant %uint 10"), "expected 4+3+2+1=10:\n%s", dis)
		testing.expectf(t, strings.contains(dis, "%uint_762 = OpConstant %uint 762"), "expected 253+254+255=762:\n%s", dis)
	}

	// Reject mismatched test.lhs / step.target.
	bad_src := `
struct Bindings { [[storage(0)]] out: [array; _]u32 }
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) {
	const x: u32 = 0;
	const for let i: u32 = 0; x < 4; i += 1 {
		cs.out[0] = i;
	}
}
`
	bad_sbc, bad_diag, bad_err := compile_sbc("const_for_bad_lhs.bento", bad_src)
	defer delete(bad_sbc)
	defer delete(bad_diag)
	testing.expectf(t, bad_err == .Compile_Failed && strings.contains(bad_diag, "loop counter"), "expected loop counter error, got %v: %s", bad_err, bad_diag)
}

@(test)
test_opt_unroll_continue_in_selection :: proc(t: ^testing.T) {
	source := `
struct Bindings { [[storage(0)]] out: [array; _]u32 }
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) {
	let acc: u32 = 0;
	for let i: u32 = 0; i < 4; i += 1 {
		if i == 2 { continue; }
		acc += i;
	}
	cs.out[0] = acc;
}
`
	sbc_bytes, compiled := features_compile(t, "unroll_continue_sel.bento", source)
	if !compiled { return }
	defer delete(sbc_bytes)
	bytes, dis, ok := features_link(t, {sbc_bytes}, {entry = "main", flags = {.Opt}}, "unroll_continue_sel")
	defer delete(bytes)
	defer delete(dis)
	if ok {
		testing.expectf(t, strings.contains(dis, "OpLoopMerge"), "loop with continue inside selection must remain a structured loop:\n%s", dis)
	}
}

@(test)
test_loop_unroll_attributes :: proc(t: ^testing.T) {
	source := `
struct Bindings {
	[[storage(0)]] out: [array; _]u32,
	[[constant(0)]] n: u32,
}
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) {
	let a: u32 = 0;
	[[unroll]]
	for let i: u32 = 0; i < cs.n; i += 1 {
		a += i;
	}
	let b: u32 = 0;
	[[dont_unroll]]
	for let j: u32 = 0; j < 4; j += 1 {
		b += j;
	}
	cs.out[0] = a + b;
}
`
	sbc_bytes, compiled := features_compile(t, "loop_unroll_attrs.bento", source)
	if !compiled { return }
	defer delete(sbc_bytes)
	bytes, dis, ok := features_link(t, {sbc_bytes}, {entry = "main", flags = {.Opt}}, "loop_unroll_attrs")
	defer delete(bytes)
	defer delete(dis)
	if ok {
		testing.expectf(t, strings.contains(dis, "Unroll"), "expected OpLoopMerge Unroll:\n%s", dis)
		testing.expectf(t, strings.contains(dis, "DontUnroll"), "expected OpLoopMerge DontUnroll:\n%s", dis)
	}
}

@(test)
test_ref_param_fixed_array_and_poison_guard :: proc(t: ^testing.T) {
	source := `
struct Bindings { [[storage(0)]] out: [array; _]f32 }
fn scale_vec4(s: &[array; 8][vector; 4]f32, factor: f32) {
	const for let i: u32 = 0; i < 8; i += 1 {
		s[i] = s[i] * factor;
	}
}
fn scale_f32(s: &[array; 8]f32, factor: f32) {
	const for let i: u32 = 0; i < 8; i += 1 {
		s[i] = s[i] * factor;
	}
}
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) {
	let sv: [array; 8][vector; 4]f32;
	let sf: [array; 8]f32;
	const for let i: u32 = 0; i < 8; i += 1 {
		sv[i] = { 1.0, 2.0, 3.0, 4.0 };
		sf[i] = 2.0;
	}
	scale_vec4(&sv, 0.5);
	scale_f32(&sf, 0.5);
	cs.out[0] = sv[0].x + sf[0];
}
`
	sbc_bytes, compiled := features_compile(t, "ref_param_array.bento", source)
	if !compiled { return }
	defer delete(sbc_bytes)
	bytes, dis, ok := features_link(t, {sbc_bytes}, {entry = "main", flags = {.Opt}}, "ref_param_array")
	defer delete(bytes)
	defer delete(dis)
	if ok {
		testing.expectf(t, strings.contains(dis, "OpTypePointer Function %_arr_v4float_uint_8"), "expected function pointer to [8]v4f32:\n%s", dis)
		testing.expectf(t, strings.contains(dis, "OpTypePointer Function %_arr_float_uint_8"), "expected function pointer to [8]f32:\n%s", dis)
		testing.expectf(t, strings.contains(dis, "OpFunctionCall"), "expected helper OpFunctionCall:\n%s", dis)
	}

	// Malformed parameter must fail cleanly without a type-assertion panic.
	bad_src := `
struct Bindings { [[storage(0)]] out: [array; _]f32 }
fn bad(x: &123) {}
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) {
	bad(0);
	cs.out[0] = 0.0;
}
`
	bad_sbc, bad_diag, bad_err := compile_sbc("poison_param.bento", bad_src)
	defer delete(bad_sbc)
	defer delete(bad_diag)
	testing.expectf(t, bad_err == .Compile_Failed, "expected Compile_Failed on malformed param, got %v: %s", bad_err, bad_diag)
}

@(test)
test_local_const_generic_ternary :: proc(t: ^testing.T) {
	source := `
struct Bindings { [[storage(0)]] out: [array; _]u32 }
fn pick_rows(cs: Bindings, const ROWS: u32) {
	const RGROUP: u32 = ROWS < 2 ? ROWS : 2;
	const LEQ_VAL: u32 = ROWS <= 2 ? 10 : 20;
	const GT_VAL: u32 = ROWS > 2 ? 30 : 40;
	const GEQ_VAL: u32 = ROWS >= 2 ? 50 : 60;
	const EQ_VAL: u32 = ROWS == 1 ? 100 : 200;
	const NE_VAL: u32 = ROWS != 1 ? 300 : 400;
	const CHAIN: u32 = RGROUP + 1;
	let arr: [array; RGROUP]u32;
	const for let i: u32 = 0; i < RGROUP; i += 1 {
		arr[i] = i + CHAIN;
	}
	cs.out[0] = RGROUP + LEQ_VAL + GT_VAL + GEQ_VAL + EQ_VAL + NE_VAL + arr[0];
}
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) {
	pick_rows(cs, 1);
	pick_rows(cs, 4);
}
`
	sbc_bytes, compiled := features_compile(t, "local_const_generic_ternary.bento", source)
	if !compiled { return }
	defer delete(sbc_bytes)
	bytes, dis, ok := features_link(t, {sbc_bytes}, {entry = "main", flags = {.Opt}}, "local_const_generic_ternary")
	defer delete(bytes)
	defer delete(dis)
	if ok {
		// ROWS=1: 1 + 10 + 40 + 60 + 100 + 400 + 2 = 613
		// ROWS=4: 2 + 20 + 30 + 50 + 200 + 300 + 3 = 605
		testing.expectf(t, strings.contains(dis, "OpConstant %uint 613") || strings.contains(dis, "OpConstant %uint 605"), "expected folded constant from generic ternary:\n%s", dis)
	}
}

@(test)
test_workgroup_if_synced_workgroup_load :: proc(t: ^testing.T) {
	std_sbc, std_ok := compile_repo_file(t, "src/shokado/std.bento", nil)
	if !std_ok { return }
	defer delete(std_sbc)
	imports := [1][]u8{std_sbc}

	// Valid: lane 0 writes meta[8], helper wg_barrier() synchronizes, then
	// all lanes read meta[8] into a workgroup if condition.
	valid_src := `
import std;
struct Bindings { [[storage(0)]] out: [array; _]u32 }
const WG_MEM: u32 = std::ACQUIRE_RELEASE | std::WORKGROUP_MEMORY;
fn wg_barrier() {
	std::barrier(.Workgroup, .Workgroup, WG_MEM);
}
[[stage(.Compute), workgroup_size(64)]]
fn main(cs: Bindings) with (wg: std::WorkGroup) {
	let meta: workgroup [array; 10]u32;
	let tid = wg.thread.id.x;
	thread if tid == 0 {
		meta[8] = 1;
	}
	wg_barrier();
	let step = meta[8];
	workgroup if step == 1 {
		cs.out[tid] = step;
	}
}
`
	valid_sbc, valid_ok := features_compile(t, "wg_load_sync_ok.bento", valid_src, imports[:])
	if valid_ok {
		defer delete(valid_sbc)
		bytes, dis, ok := features_link(t, {std_sbc, valid_sbc}, {entry = "main", flags = {.Opt}}, "wg_load_sync_ok")
		defer delete(bytes)
		defer delete(dis)
		testing.expect(t, ok)
	}

	// Valid loop: barrier separates write before load and load before next write.
	valid_loop_src := `
import std;
struct Bindings { [[storage(0)]] out: [array; _]u32 }
const WG_MEM: u32 = std::ACQUIRE_RELEASE | std::WORKGROUP_MEMORY;
fn wg_barrier() {
	std::barrier(.Workgroup, .Workgroup, WG_MEM);
}
[[stage(.Compute), workgroup_size(64)]]
fn main(cs: Bindings) with (wg: std::WorkGroup) {
	let meta: workgroup [array; 10]u32;
	let tid = wg.thread.id.x;
	workgroup for let i: u32 = 0; i < 4; i += 1 {
		thread if tid == 0 {
			meta[8] = i;
		}
		wg_barrier();
		let step = meta[8];
		workgroup if step == 2 {
			cs.out[tid] = step;
		}
		wg_barrier();
	}
}
`
	loop_ok_sbc, loop_ok := features_compile(t, "wg_load_sync_loop_ok.bento", valid_loop_src, imports[:])
	if loop_ok {
		defer delete(loop_ok_sbc)
		bytes, dis, ok := features_link(t, {std_sbc, loop_ok_sbc}, {entry = "main", flags = {.Opt}}, "wg_load_sync_loop_ok")
		defer delete(bytes)
		defer delete(dis)
		testing.expect(t, ok)
	}

	// Reject cases: missing barrier, thread-varying index, subgroup-only barrier,
	// and missing backedge barrier in a loop.
	Reject_Case :: struct {
		name: string,
		src:  string,
	}
	cases := []Reject_Case{
		{
			"missing_barrier",
			`
import std;
struct Bindings { [[storage(0)]] out: [array; _]u32 }
[[stage(.Compute), workgroup_size(64)]]
fn main(cs: Bindings) with (wg: std::WorkGroup) {
	let meta: workgroup [array; 10]u32;
	let tid = wg.thread.id.x;
	thread if tid == 0 {
		meta[8] = 1;
	}
	let step = meta[8];
	workgroup if step == 1 {
		cs.out[tid] = step;
	}
}
`,
		},
		{
			"varying_index",
			`
import std;
struct Bindings { [[storage(0)]] out: [array; _]u32 }
const WG_MEM: u32 = std::ACQUIRE_RELEASE | std::WORKGROUP_MEMORY;
[[stage(.Compute), workgroup_size(64)]]
fn main(cs: Bindings) with (wg: std::WorkGroup) {
	let meta: workgroup [array; 64]u32;
	let tid = wg.thread.id.x;
	meta[tid] = tid;
	std::barrier(.Workgroup, .Workgroup, WG_MEM);
	workgroup if meta[tid] == 1 {
		cs.out[tid] = 1;
	}
}
`,
		},
		{
			"subgroup_barrier_only",
			`
import std;
struct Bindings { [[storage(0)]] out: [array; _]u32 }
[[stage(.Compute), workgroup_size(64)]]
fn main(cs: Bindings) with (wg: std::WorkGroup) {
	let meta: workgroup [array; 10]u32;
	let tid = wg.thread.id.x;
	thread if tid == 0 {
		meta[8] = 1;
	}
	std::barrier(.Simdgroup, .Simdgroup, std::ACQUIRE_RELEASE);
	let step = meta[8];
	workgroup if step == 1 {
		cs.out[tid] = step;
	}
}
`,
		},
		{
			"loop_missing_backedge_barrier",
			`
import std;
struct Bindings { [[storage(0)]] out: [array; _]u32 }
const WG_MEM: u32 = std::ACQUIRE_RELEASE | std::WORKGROUP_MEMORY;
[[stage(.Compute), workgroup_size(64)]]
fn main(cs: Bindings) with (wg: std::WorkGroup) {
	let meta: workgroup [array; 10]u32;
	let tid = wg.thread.id.x;
	workgroup for let i: u32 = 0; i < 4; i += 1 {
		let step = meta[8];
		workgroup if step == 2 {
			cs.out[tid] = step;
		}
		std::barrier(.Workgroup, .Workgroup, WG_MEM);
		thread if tid == 0 {
			meta[8] = i;
		}
	}
}
`,
		},
	}
	for tc in cases {
		sbc_bytes, diag, err := compile_sbc(tc.name, tc.src, imports[:])
		defer delete(sbc_bytes)
		defer delete(diag)
		if err == .None {
			bytes, link_diag, link_err := link_spirv({std_sbc, sbc_bytes}, {entry = "main", flags = {.Opt}})
			defer delete(bytes)
			defer delete(link_diag)
			testing.expectf(t, link_err != .None && (strings.contains(link_diag, "less uniform") || strings.contains(link_diag, "divergent")), "%s: expected uniformity error, got %v: %s", tc.name, link_err, link_diag)
		} else {
			testing.expectf(t, strings.contains(diag, "less uniform") || strings.contains(diag, "divergent"), "%s: expected uniformity error, got %v: %s", tc.name, err, diag)
		}
	}
}
