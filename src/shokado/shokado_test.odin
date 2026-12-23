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
		"third_party/shokado/std.bento", "shaders/lib/subgroups.bento", "shaders/lib/reduce.bento",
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
	directory, _ := os.temp_directory(context.temp_allocator)
	path := fmt.tprintf("%s/shokado_test_%d.spv", directory, os.get_pid())
	if err := os.write_entire_file(path, bytes); !testing.expect(t, err == nil, "cannot write SPIR-V") { return }
	defer os.remove(path)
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
		"third_party/shokado/std.bento", "shaders/lib/subgroups.bento", "shaders/lib/quant_decode.bento",
		"shaders/lib/norm_core.bento", "shaders/lib/reduce.bento", "shaders/lib/rope.bento",
		"shaders/lib/attn_core.bento", "shaders/lib/matvec_core.bento", "shaders/lib/gemm_core.bento",
		"shaders/lib/route_plan.bento",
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
