package shokado

import "core:fmt"
import "core:os"
import "core:strings"
import "core:testing"

REPO_ROOT :: #directory + "../../"

@(private)
read_repo_file :: proc(t: ^testing.T, relative: string) -> (data: []u8, ok: bool) {
	path := fmt.tprintf("%s%s", REPO_ROOT, relative)
	bytes, err := os.read_entire_file(path, context.allocator)
	if !testing.expectf(t, err == nil, "cannot read %s", path) { return nil, false }
	return bytes, true
}

@(private)
compile_repo_file :: proc(t: ^testing.T, relative: string, imports: [][]u8) -> (sbc_bytes: []u8, ok: bool) {
	source, read_ok := read_repo_file(t, relative)
	if !read_ok { return nil, false }
	defer delete(source)
	bytes, diagnostics, err := compile_sbc(relative, string(source), imports)
	defer delete(diagnostics)
	if !testing.expectf(t, err == .None, "compile %s: %v\n%s", relative, err, diagnostics) { return nil, false }
	return bytes, true
}

@(test)
test_assume_target_feature :: proc(t: ^testing.T) {
	source := `
struct Bindings {
	[[storage(0)]] out: [array; _]u32,
}
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) {
	[[assume(cs.out[0] < 32)]];
}
`
	module, diagnostics, err := compile_sbc("assume.bento", source)
	defer delete(module)
	defer delete(diagnostics)
	if !testing.expectf(t, err == .None, "compile: %v\n%s", err, diagnostics) { return }
	for enabled in ([?]bool{false, true}) {
		flags := DEFAULT_FLAGS
		if enabled { flags += {.Vk_Expect_Assume} }
		bytes, messages, link_err := link_spirv({module}, {entry = "main", flags = flags})
		defer delete(bytes)
		defer delete(messages)
		if !testing.expectf(t, link_err == .None, "link: %v\n%s", link_err, messages) { return }
		validate_spirv(t, bytes, "vulkan1.2")
		testing.expect_value(t, strings.contains(string(bytes), "SPV_KHR_expect_assume"), enabled)
		words := ([^]u32)(raw_data(bytes))[:len(bytes)/size_of(u32)]
		found := false
		for offset := 5; offset < len(words); {
			size := int(words[offset] >> 16)
			if !testing.expect(t, size > 0) { return }
			if words[offset] & 0xffff == 5630 { found = true }
			offset += size
		}
		testing.expect_value(t, found, enabled)
	}
}

@(test)
test_parse_feature_override :: proc(t: ^testing.T) {
	plain, ok := parse_feature_override("ArgmaxSpec.Finish=false")
	testing.expect(t, ok)
	testing.expect_value(t, plain, Feature_Override{"", "ArgmaxSpec", "Finish", "false"})
	qualified: Feature_Override
	qualified, ok = parse_feature_override("subgroups::SubgroupSpec.Mode=Native")
	testing.expect(t, ok)
	testing.expect_value(t, qualified, Feature_Override{"subgroups", "SubgroupSpec", "Mode", "Native"})
	scalar: Feature_Override
	scalar, ok = parse_feature_override("Flag=true")
	testing.expect(t, ok)
	testing.expect_value(t, scalar, Feature_Override{"", "Flag", "", "true"})
	for bad in ([?]string{"NoEquals", "=1", "A.=1", "::A.B=1", "m::=1"}) {
		_, ok = parse_feature_override(bad)
		testing.expectf(t, !ok, "'%s' should not parse", bad)
	}
}

@(test)
test_link_rejects_bad_input :: proc(t: ^testing.T) {
	_, diagnostics, err := link_spirv(nil)
	defer delete(diagnostics)
	testing.expect_value(t, err, Error.Link_Failed)
	garbage := [][]u8{{1, 2, 3, 4}}
	_, diagnostics2, err2 := link_spirv(garbage)
	defer delete(diagnostics2)
	testing.expect_value(t, err2, Error.Decode_Failed)
}

@(test)
test_negated_feature_const_if_selects_correct_arm :: proc(t: ^testing.T) {
	source := `
feature Spec {
	Batch: b8,
}
struct Bindings {
	[[storage(0)]] out: [array; _]u32,
}
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) {
	const if !Spec.Batch {
		cs.out[0] = 111;
	} else {
		cs.out[0] = 222;
	}
	const if Spec.Batch {
		cs.out[1] = 333;
	} else {
		cs.out[1] = 444;
	}
}
`
	sbc_bytes, diagnostics, err := compile_sbc("negated_feature.bento", source)
	defer delete(sbc_bytes)
	defer delete(diagnostics)
	if !testing.expectf(t, err == .None, "compile: %v\n%s", err, diagnostics) { return }
	contains_word :: proc(bytes: []u8, word: u32) -> bool {
		words := transmute([]u32)bytes
		for candidate in words { if candidate == word { return true } }
		return false
	}
	for batch in ([?]bool{true, false}) {
		features := []Feature_Override{{"", "Spec", "Batch", batch ? "true" : "false"}}
		spirv_bytes, link_diagnostics, link_err := link_spirv({sbc_bytes}, {entry = "main", features = features})
		defer delete(spirv_bytes)
		defer delete(link_diagnostics)
		if !testing.expectf(t, link_err == .None, "link (Batch=%v): %v\n%s", batch, link_err, link_diagnostics) { return }
		defer validate_spirv(t, spirv_bytes, "vulkan1.2")
		if batch {
			testing.expect(t, !contains_word(spirv_bytes, 111) && contains_word(spirv_bytes, 222), "Batch=true must keep only the negated-else arm")
			testing.expect(t, contains_word(spirv_bytes, 333) && !contains_word(spirv_bytes, 444), "Batch=true must keep only the positive arm")
		} else {
			testing.expect(t, contains_word(spirv_bytes, 111) && !contains_word(spirv_bytes, 222), "Batch=false must keep only the negated arm")
			testing.expect(t, !contains_word(spirv_bytes, 333) && contains_word(spirv_bytes, 444), "Batch=false must keep only the positive-else arm")
		}
	}
}

@(test)
test_compile_reports_errors :: proc(t: ^testing.T) {
	bytes, diagnostics, err := compile_sbc("bad.bento", "this is not bento")
	defer delete(bytes)
	defer delete(diagnostics)
	testing.expect_value(t, err, Error.Compile_Failed)
	testing.expect(t, strings.contains(diagnostics, "error"))
}

@(test)
test_argmax_end_to_end :: proc(t: ^testing.T) {
	names := [?]string{
		"src/shokado/std.bento", "shaders/lib/subgroups.bento", "shaders/lib/reduce.bento",
		"shaders/lib/topk.bento", "shaders/kernels/argmax.bento",
	}
	built: [len(names)][]u8
	count := 0
	defer for index in 0 ..< count { delete(built[index]) }
	for name in names {
		// Each module sees the ones compiled before it.
		bytes, ok := compile_repo_file(t, name, built[:count])
		if !ok { return }
		built[count] = bytes
		count += 1
	}

	modules := built[:]
	features := []Feature_Override{
		{"subgroups", "SubgroupSpec", "Mode", "Native"},
		{"", "ArgmaxSpec", "Finish", "false"},
	}
	spirv_bytes, diagnostics, err := link_spirv(modules, {entry = "main", features = features, flags = DEFAULT_FLAGS})
	defer delete(spirv_bytes)
	defer delete(diagnostics)
	if !testing.expectf(t, err == .None, "link: %v\n%s", err, diagnostics) { return }
	testing.expect(t, len(spirv_bytes) > 20 && len(spirv_bytes) % 4 == 0)
	validate_spirv(t, spirv_bytes, "vulkan1.2")

	// The same link without optimization still produces valid code.
	plain, plain_diagnostics, plain_err := link_spirv(modules, {entry = "main", features = features})
	defer delete(plain)
	defer delete(plain_diagnostics)
	if !testing.expectf(t, plain_err == .None, "link --no-opt: %v\n%s", plain_err, plain_diagnostics) { return }
	validate_spirv(t, plain, "vulkan1.2")
}

@(private)
validate_spirv :: proc(t: ^testing.T, bytes: []u8, environment: string) {
	file, file_err := os.create_temp_file("", "shokado-test-*.spv")
	if !testing.expectf(t, file_err == nil, "cannot create temp file: %v", file_err) { return }
	path := strings.clone(os.name(file), context.temp_allocator)
	_, write_err := os.write(file, bytes)
	os.close(file)
	defer os.remove(path)
	if !testing.expectf(t, write_err == nil, "cannot write SPIR-V: %v", write_err) { return }
	state, _, stderr, err := os.process_exec({command = {"spirv-val", "--target-env", environment, path}}, context.allocator)
	defer delete(stderr)
	if err != nil {
		testing.expectf(t, false, "spirv-val could not run: %v", err)
		return
	}
	testing.expectf(t, state.exit_code == 0, "spirv-val failed:\n%s", string(stderr))
}

// Every module sees the others only as `.sbc` bytes, with no syntax behind
// them, so the signatures of `std` must survive the IR and the wire format.
@(test)
test_sbc_only_imports :: proc(t: ^testing.T) {
	names := [?]string{
		"src/shokado/std.bento", "shaders/lib/subgroups.bento", "shaders/lib/quant_decode.bento",
		"shaders/lib/norm_core.bento", "shaders/lib/reduce.bento", "shaders/lib/rope.bento",
		"shaders/lib/attn_core.bento", "shaders/lib/matvec_core.bento", "shaders/lib/gemm_core.bento",
		"shaders/lib/route_plan.bento", "shaders/lib/gdn_core.bento",
		"shaders/kernels/gdn.bento", "shaders/kernels/hc_rows.bento", "shaders/kernels/moe_plan.bento",
		"shaders/kernels/norm.bento", "shaders/kernels/attn_qsa.bento",
	}
	built: [len(names)][]u8
	count := 0
	defer for index in 0 ..< count { delete(built[index]) }
	for name in names {
		bytes, ok := compile_repo_file(t, name, built[:count])
		if !ok { return }
		built[count] = bytes
		count += 1
	}
}

@(test)
test_per_scope_contraction_under_math_contract :: proc(t: ^testing.T) {
	source := `
struct Bindings {
	[[storage(0)]] inp: [array; _]f32,
	[[storage(1)]] out: [array; _]f32,
}
fn contract_fn(a: f32, b: f32, c: f32) -> f32 {
	return a * b + c;
}
[[math()]]
fn strict_fn(a: f32, b: f32, c: f32) -> f32 {
	return a * b + c;
}
[[math(.NoNaNs)]]
fn nonan_fn(a: f32, b: f32, c: f32) -> f32 {
	return a * b + c;
}
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) {
	cs.out[0] = contract_fn(cs.inp[0], cs.inp[1], cs.inp[2]);
	cs.out[1] = strict_fn(cs.inp[3], cs.inp[4], cs.inp[5]);
	cs.out[2] = nonan_fn(cs.inp[6], cs.inp[7], cs.inp[8]);
	let scoped: f32 = 0.0;
	[[math()]] {
		scoped = cs.inp[9] * cs.inp[10] + cs.inp[11];
	}
	cs.out[3] = scoped;
}
`
	sbc_bytes, diagnostics, err := compile_sbc("per_scope_contract.bento", source)
	defer delete(sbc_bytes)
	defer delete(diagnostics)
	if !testing.expectf(t, err == .None, "compile: %v\n%s", err, diagnostics) { return }

	scan_math :: proc(t: ^testing.T, bytes: []u8) -> (
		fma_ids, fmul_ids, fadd_ids: [dynamic]u32,
		no_contract: map[u32]bool,
		fast_math: map[u32]u32,
	) {
		words := ([^]u32)(raw_data(bytes))[:len(bytes)/size_of(u32)]
		for offset := 5; offset < len(words); {
			word_count := int(words[offset] >> 16)
			opcode := words[offset] & 0xffff
			if !testing.expect(t, word_count > 0 && offset + word_count <= len(words)) { return }
			if opcode == 71 && word_count >= 3 { // OpDecorate
				target_id := words[offset + 1]
				decoration := words[offset + 2]
				if decoration == 42 { no_contract[target_id] = true } // NoContraction
				if decoration == 40 && word_count >= 4 { fast_math[target_id] = words[offset + 3] } // FPFastMathMode
			} else if opcode == 12 && word_count >= 5 && words[offset + 4] == 50 { // OpExtInst GLSL.std.450 Fma
				append(&fma_ids, words[offset + 2])
			} else if opcode == 133 && word_count >= 3 { // OpFMul
				append(&fmul_ids, words[offset + 2])
			} else if opcode == 129 && word_count >= 3 { // OpFAdd
				append(&fadd_ids, words[offset + 2])
			}
			offset += word_count
		}
		return
	}

	// Default mode: .Opt + .Math_Contract (NoContraction on strict ops).
	spirv_bytes, link_diags, link_err := link_spirv({sbc_bytes}, {entry = "main", flags = DEFAULT_FLAGS})
	defer delete(spirv_bytes)
	defer delete(link_diags)
	if !testing.expectf(t, link_err == .None, "link: %v\n%s", link_err, link_diags) { return }
	validate_spirv(t, spirv_bytes, "vulkan1.2")

	fma_ids, fmul_ids, fadd_ids, no_contract, fast_math := scan_math(t, spirv_bytes)
	defer delete(fma_ids)
	defer delete(fmul_ids)
	defer delete(fadd_ids)
	defer delete(no_contract)
	defer delete(fast_math)

	testing.expect_value(t, len(fma_ids), 1)
	testing.expect_value(t, len(fmul_ids), 3)
	testing.expect_value(t, len(fadd_ids), 3)
	for id in fma_ids { testing.expectf(t, !no_contract[id], "contracted Fma %%%d must not have NoContraction", id) }
	for id in fmul_ids { testing.expectf(t, no_contract[id], "strict OpFMul %%%d must have NoContraction", id) }
	for id in fadd_ids { testing.expectf(t, no_contract[id], "strict OpFAdd %%%d must have NoContraction", id) }
	testing.expect_value(t, len(fast_math), 0)

	// float_controls2 mode: AllowContract (0x10000) only on contracted Fma.
	fc2_bytes, fc2_diags, fc2_err := link_spirv({sbc_bytes}, {entry = "main", flags = DEFAULT_FLAGS + {.Vk_Float_Controls2}})
	defer delete(fc2_bytes)
	defer delete(fc2_diags)
	if !testing.expectf(t, fc2_err == .None, "link fc2: %v\n%s", fc2_err, fc2_diags) { return }
	validate_spirv(t, fc2_bytes, "vulkan1.2")

	fma2, fmul2, fadd2, no_contract2, fast_math2 := scan_math(t, fc2_bytes)
	defer delete(fma2)
	defer delete(fmul2)
	defer delete(fadd2)
	defer delete(no_contract2)
	defer delete(fast_math2)

	testing.expect_value(t, len(fma2), 1)
	testing.expect_value(t, len(fmul2), 3)
	testing.expect_value(t, len(fadd2), 3)
	testing.expect_value(t, len(no_contract2), 0)
	for id in fma2 {
		mode, ok := fast_math2[id]
		testing.expectf(t, ok && (mode & 0x10000) != 0, "contracted Fma %%%d must set AllowContract in FPFastMathMode (got 0x%x)", id, mode)
	}
	nonan_mul_count := 0
	for id in fmul2 {
		mode, ok := fast_math2[id]
		testing.expectf(t, ok && (mode & 0x10000) == 0, "strict OpFMul %%%d must clear AllowContract in FPFastMathMode (got 0x%x)", id, mode)
		if (mode & 0x1) != 0 { nonan_mul_count += 1 }
	}
	testing.expect_value(t, nonan_mul_count, 1)
	nonan_add_count := 0
	for id in fadd2 {
		mode, ok := fast_math2[id]
		testing.expectf(t, ok && (mode & 0x10000) == 0, "strict OpFAdd %%%d must clear AllowContract in FPFastMathMode (got 0x%x)", id, mode)
		if (mode & 0x1) != 0 { nonan_add_count += 1 }
	}
	testing.expect_value(t, nonan_add_count, 1)
}
