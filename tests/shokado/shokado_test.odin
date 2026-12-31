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
		"src/shokado/std.bento", "shaders/lib/subgroups.bento",
		"shaders/lib/norm_core.bento", "shaders/lib/reduce.bento", "shaders/lib/rope.bento",
		"shaders/lib/route_plan.bento", "shaders/lib/gdn_core.bento", "shaders/lib/qsa_core.bento",
		"shaders/lib/quant_decode.bento", "shaders/lib/attn_core.bento",
		"shaders/lib/matvec_core.bento", "shaders/lib/gemm_core.bento",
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
