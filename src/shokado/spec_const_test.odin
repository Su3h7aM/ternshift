package shokado

import "core:os"
import "core:strings"
import "core:testing"

// Phase 3 frontend coverage: specialization constants, LocalSizeId with
// literal fallback, and zero-initialized workgroup memory, end to end from
// Bento through SBC and link to validated SPIR-V.

@(private)
spec_const_source :: `
module spec_const;

[[spec_id(0)]] const WG_X: u32 = 64;

struct Bindings {
	[[storage(0)]] out: [array; _]f32,
}

[[stage(.Compute), workgroup_size(WG_X, 1, 1)]]
fn main(cs: Bindings) {
	[[zero_init]] let scratch: workgroup [array; 64]f32;
	scratch[0] = 1.0;
	cs.out[0] = scratch[0] + (WG_X as f32);
}
`

@(private)
spec_disassemble :: proc(
	t: ^testing.T,
	bytes: []u8,
	environment: string,
	label: string,
) -> (disassembly: string, ok: bool) {
	file, file_err := os.create_temp_file("", "shokado-spec-*.spv")
	if !testing.expectf(t, file_err == nil, "%s: cannot create temp file: %v", label, file_err) { return "", false }
	path := strings.clone(os.name(file), context.temp_allocator)
	_, write_err := os.write(file, bytes)
	os.close(file)
	defer os.remove(path)
	if !testing.expectf(t, write_err == nil, "%s: cannot write SPIR-V: %v", label, write_err) { return "", false }

	val_state, val_stdout, val_stderr, val_err := os.process_exec(
		{command = {"spirv-val", "--target-env", environment, path}},
		context.allocator,
	)
	defer delete(val_stdout)
	defer delete(val_stderr)
	if !testing.expectf(t, val_err == nil, "%s: spirv-val could not run: %v", label, val_err) { return "", false }
	if !testing.expectf(t, val_state.exit_code == 0, "%s: spirv-val %s failed:\n%s", label, environment, string(val_stderr)) {
		return "", false
	}

	dis_state, dis_stdout, dis_stderr, dis_err := os.process_exec({command = {"spirv-dis", path}}, context.allocator)
	defer delete(dis_stderr)
	if !testing.expectf(t, dis_err == nil && dis_state.exit_code == 0, "%s: spirv-dis failed: %v\n%s", label, dis_err, string(dis_stderr)) {
		delete(dis_stdout)
		return "", false
	}
	return string(dis_stdout), true
}

@(test)
test_spec_const_local_size_zero_init_end_to_end :: proc(t: ^testing.T) {
	sbc_bytes, diagnostics, compile_err := compile_sbc("spec_const.bento", spec_const_source)
	defer delete(sbc_bytes)
	defer delete(diagnostics)
	if !testing.expectf(t, compile_err == .None, "compile spec_const: %v\n%s", compile_err, diagnostics) { return }

	enabled := DEFAULT_FLAGS + {.Vk_Maintenance4, .Vk_Zero_Init_Workgroup_Memory}
	for item in ([?]struct {
		environment: string,
		flags:       Gen_Flags,
		enabled:     bool,
	}{
		{"vulkan1.3", enabled, true},
		{"vulkan1.4", enabled, true},
		{"vulkan1.2", DEFAULT_FLAGS, false},
	}) {
		label := item.environment
		spirv_bytes, link_diagnostics, link_err := link_spirv({sbc_bytes}, {
			entry = "main",
			environment = item.environment,
			flags = item.flags,
		})
		defer delete(spirv_bytes)
		defer delete(link_diagnostics)
		if !testing.expectf(t, link_err == .None, "link %s: %v\n%s", label, link_err, link_diagnostics) { continue }

		disassembly, disassembled := spec_disassemble(t, spirv_bytes, item.environment, label)
		if !disassembled { continue }
		defer delete(disassembly)

		if item.enabled {
			testing.expectf(t, strings.contains(disassembly, "OpSpecConstant"), "%s: missing OpSpecConstant:\n%s", label, disassembly)
			testing.expectf(t, strings.contains(disassembly, "SpecId 0"), "%s: missing SpecId 0:\n%s", label, disassembly)
			testing.expectf(t, strings.contains(disassembly, "OpExecutionModeId") && strings.contains(disassembly, "LocalSizeId"),
				"%s: missing LocalSizeId:\n%s", label, disassembly)
			testing.expectf(t, strings.contains(disassembly, "OpConstantNull"), "%s: missing OpConstantNull workgroup initializer:\n%s", label, disassembly)
		} else {
			testing.expectf(t, !strings.contains(disassembly, "LocalSizeId"), "%s: LocalSizeId must fall back:\n%s", label, disassembly)
			testing.expectf(t, strings.contains(disassembly, "LocalSize 64 1 1"),
				"%s: expected literal LocalSize 64 1 1 fallback:\n%s", label, disassembly)
			testing.expectf(t, !strings.contains(disassembly, "OpConstantNull"),
				"%s: zero-init initializer must be omitted:\n%s", label, disassembly)
		}
	}
}
