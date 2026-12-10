package vk

import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:testing"

@(test)
test_bento_runtime_compile_link_and_feature_specialize :: proc(t: ^testing.T) {
	compiler: Bento_Compiler
	init_err := bento_compiler_init(&compiler)
	if init_err == .Library_Unavailable {
		fmt.printfln("skipping Bento runtime compiler test: libternshift_bento.so not built")
		return
	}
	if !testing.expect_value(t, init_err, Bento_Error.None) {
		return
	}
	defer bento_compiler_destroy(&compiler)

	testing.expect_value(t, bento_compiler_version(&compiler), "0.1.1-alpha")

	// Compile vendored std.bento in-memory so the test needs no prebuilt .sbc files on disk.
	source_root := filepath.dir(filepath.dir(filepath.dir(#directory)))
	std_path, _ := filepath.join({source_root, "third_party", "shokado", "std.bento"}, context.temp_allocator)
	std_src, read_err := os.read_entire_file(std_path, context.temp_allocator)
	if !testing.expect(t, read_err == nil, "vendored third_party/shokado/std.bento must exist") {
		return
	}

	std_sbc, std_diag, std_err := bento_compile_sbc(&compiler, "std.bento", string(std_src))
	defer delete(std_sbc)
	defer delete(std_diag)
	if !testing.expectf(t, std_err == .None, "std.bento compile failed: %s", std_diag) {
		return
	}

	shader_src := `
import std;

feature Mode {
	Scale: b8,
}

[[layout(.Std430)]]
struct Params {
	count: u32,
	gain:  f32,
}

struct Bindings {
	[[immediate(0)]] pc:  Params,
	[[storage(0)]]   src: [array; _]f32,
	[[storage(1)]]   dst: [array; _]f32,
}

[[stage(.Compute), workgroup_size(64)]]
fn main(cs: Bindings) with (t: std::Dispatch) {
	let i = t.thread.id.x;
	if i < cs.pc.count {
		let v = cs.src[i];
		const if Mode.Scale {
			cs.dst[i] = v * cs.pc.gain;
		} else {
			cs.dst[i] = v + 1.0;
		}
	}
}
`
	mod_sbc, mod_diag, mod_err := bento_compile_sbc(&compiler, "test_vec.bento", shader_src, [][]u8{std_sbc})
	defer delete(mod_sbc)
	defer delete(mod_diag)
	if !testing.expectf(t, mod_err == .None, "test_vec.bento compile failed: %s", mod_diag) {
		return
	}

	spv_scaled, diag_scaled, err_scaled := bento_link_spirv(
		&compiler,
		[][]u8{mod_sbc},
		{
			entry = "main",
			environment = "vulkan1.2",
			flags = {.Opt, .Math_Contract},
			features = {{feature = "Mode", field = "Scale", value = "true"}},
		},
	)
	defer delete(spv_scaled)
	defer delete(diag_scaled)
	if !testing.expectf(t, err_scaled == .None, "SPIR-V link (Scale=true) failed: %s", diag_scaled) {
		return
	}

	spv_add, diag_add, err_add := bento_link_spirv(
		&compiler,
		[][]u8{mod_sbc},
		{
			entry = "main",
			environment = "vulkan1.2",
			flags = {.Opt, .Math_Contract},
			features = {{feature = "Mode", field = "Scale", value = "false"}},
		},
	)
	defer delete(spv_add)
	defer delete(diag_add)
	if !testing.expectf(t, err_add == .None, "SPIR-V link (Scale=false) failed: %s", diag_add) {
		return
	}

	words_scaled := slice.reinterpret([]u32, spv_scaled)
	words_add := slice.reinterpret([]u32, spv_add)
	testing.expect_value(t, words_scaled[0], u32(0x07230203))
	testing.expect_value(t, words_add[0], u32(0x07230203))
	testing.expect(t, !slice.equal(words_scaled, words_add), "feature specialization must emit distinct SPIR-V")
	testing.expect_value(t, shader_properties(words_scaled).workgroup_x, u32(64))
}
