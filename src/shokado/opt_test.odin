package shokado

import "core:strings"
import "core:testing"

@(test)
test_optimized_lowering_and_storage_interface :: proc(t: ^testing.T) {
	source := `
import std;
feature Spec { ReadAux: b8, }
struct Bindings {
	[[storage(0)]] unused: [array; _]u32,
	[[storage(1)]] aux: [array; _]u32,
	[[storage(2)]] condition: [array; _]u32,
	[[storage(7)]] out: [array; _]u32,
}
fn write(aux: &storage [array; _]u32, out: &storage [array; _]u32, value: u32) {
	for let index: u32 = 0; index < 2; index += 1 {
		const if Spec.ReadAux {
			out[index] = aux[index];
		} else {
			out[index] = value;
		}
	}
}
[[stage(.Compute), workgroup_size(1)]]
fn main(cs: Bindings) {
	let value = std::min3(17 as u32, 13 as u32, 19 as u32);
	write(&cs.aux, &cs.out, cs.condition[0] != 0 ? value : value);
}
`
	std, std_ok := compile_repo_file(t, "third_party/shokado/std.bento", nil)
	if !std_ok { return }
	defer delete(std)
	module, compiled := features_compile(t, "optimized.bento", source, {std})
	if !compiled { return }
	defer delete(module)
	for read_aux in ([2]bool{false, true}) {
		features := []Feature_Override{{"", "Spec", "ReadAux", "true" if read_aux else "false"}}
		opts := Link_Options{entry = "main", flags = DEFAULT_FLAGS, features = features}
		bytes, text, ok := features_link(t, {module, std}, opts, "optimized")
		defer delete(bytes)
		defer delete(text)
		if !ok { continue }
		bindings := make(map[string]string, context.temp_allocator)
		entry: []string
		for line in strings.split_lines(text, context.temp_allocator) {
			fields := strings.fields(line, context.temp_allocator)
			if len(fields) < 4 { continue }
			if fields[0] == "OpEntryPoint" { entry = fields[4:] }
			if fields[0] == "OpDecorate" && fields[2] == "Binding" { bindings[fields[3]] = fields[1] }
		}
		expected := 2 if read_aux else 1
		testing.expect_value(t, len(bindings), expected)
		testing.expect_value(t, len(entry), expected)
		testing.expect(t, "7" in bindings && ("1" in bindings) == read_aux)
		for id in entry { testing.expect(t, id == bindings["7"] || id == bindings["1"]) }
		if !read_aux {
			testing.expect(t, !strings.contains(text, "UMin") && strings.contains(text, "OpConstant %uint 13"))
		}
	}
}
