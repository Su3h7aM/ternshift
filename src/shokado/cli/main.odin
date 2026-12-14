// Command bento-compile: the Shokado compiler driver.
//
//	bento-compile --compile-sbc [-I dir]... -o out.sbc in.bento
//	bento-compile --link-spirv [--entry=NAME] [--export=NAME] [--env=vulkan1.2|1.3|1.4]
//	              [--feature=F.K=V]... [--no-opt] [--strict-math] [--fast-math] [--vk-*]
//	              -o out.spv a.sbc...
package main

import "core:fmt"
import "core:os"
import "core:strings"
import "../"

USAGE :: `usage:
  bento-compile --compile-sbc [-I dir]... -o out.sbc in.bento
  bento-compile --link-spirv [--entry=main] [--export=NAME] [--env=vulkan1.2] [--feature=F.K=V]... [--no-opt] [--strict-math] [--fast-math] [--vk-*] -o out.spv a.sbc...
`

VK_FLAGS :: [?]struct {
	option: string,
	flag: shokado.Gen_Flag,
}{
	{"--vk-scalar-block-layout", .Vk_Scalar_Block_Layout},
	{"--vk-integer-dot-product", .Vk_Integer_Dot_Product},
	{"--vk-trinary-minmax", .Vk_Trinary_Minmax},
	{"--vk-subgroup-rotate", .Vk_Subgroup_Rotate},
	{"--vk-mixed-float-dot-product", .Vk_Mixed_Float_Dot_Product},
	{"--vk-atomic-float", .Vk_Atomic_Float},
	{"--vk-signed-zero-inf-nan-preserve", .Vk_Signed_Zero_Inf_Nan_Preserve},
	{"--vk-float-controls2", .Vk_Float_Controls2},
	{"--vk-maintenance4", .Vk_Maintenance4},
	{"--vk-zero-init-workgroup-memory", .Vk_Zero_Init_Workgroup_Memory},
	{"--vk-expect-assume", .Vk_Expect_Assume},
}

main :: proc() {
	os.exit(run(os.args[1:]))
}

run :: proc(args: []string) -> int {
	mode_sbc, mode_spirv: bool
	out_path: string
	opts := shokado.Link_Options{entry = "main", environment = "vulkan1.2", flags = shokado.DEFAULT_FLAGS}
	import_dirs: [dynamic]string
	inputs: [dynamic]string
	features: [dynamic]shokado.Feature_Override
	defer delete(import_dirs)
	defer delete(inputs)
	defer delete(features)

	parse: for index := 0; index < len(args); index += 1 {
		arg := args[index]
		switch {
		case arg == "--compile-sbc": mode_sbc = true
		case arg == "--link-spirv": mode_spirv = true
		case arg == "-o" && index + 1 < len(args):
			index += 1
			out_path = args[index]
		case arg == "-I" && index + 1 < len(args):
			index += 1
			append(&import_dirs, args[index])
		case strings.has_prefix(arg, "--entry="): opts.entry = arg[len("--entry="):]
		case strings.has_prefix(arg, "--export="): opts.export_name = arg[len("--export="):]
		case strings.has_prefix(arg, "--env="): opts.environment = arg[len("--env="):]
		case arg == "--no-opt": opts.flags -= {.Opt}
		case arg == "--strict-math": opts.flags -= {.Math_Contract, .Math_All}
		case arg == "--fast-math": opts.flags += {.Math_All}
		case strings.has_prefix(arg, "--feature="):
			override, ok := shokado.parse_feature_override(arg[len("--feature="):])
			if !ok {
				fmt.eprintfln("bento-compile: bad --feature '%s' (want Name.Field=Value)", arg[len("--feature="):])
				return 2
			}
			append(&features, override)
		case arg == "--version":
			fmt.printfln("ternshift bento-compile (Shokado %s)", shokado.VERSION)
			return 0
		case strings.has_prefix(arg, "-") && len(arg) > 1:
			for item in VK_FLAGS {
				if arg == item.option {
					opts.flags += {item.flag}
					continue parse
				}
			}
			fmt.eprintfln("bento-compile: unknown option '%s'", arg)
			return 2
		case:
			append(&inputs, arg)
		}
	}
	opts.features = features[:]

	switch {
	case mode_sbc && !mode_spirv && len(inputs) == 1 && out_path != "":
		return compile(inputs[0], out_path, import_dirs[:])
	case mode_spirv && !mode_sbc && len(inputs) >= 1 && out_path != "":
		return link(inputs[:], out_path, opts)
	}
	fmt.eprint(USAGE)
	return 2
}

compile :: proc(input, out_path: string, import_dirs: []string) -> int {
	source, read_err := os.read_entire_file(input, context.allocator)
	if read_err != nil {
		fmt.eprintfln("bento-compile: cannot open '%s'", input)
		return 1
	}
	defer delete(source)
	sbc_bytes, diagnostics, err := shokado.compile_sbc(input, string(source), nil, import_dirs)
	defer delete(sbc_bytes)
	defer delete(diagnostics)
	fmt.eprint(diagnostics)
	if err != .None {
		fmt.eprintfln("bento-compile: compile failed (%v)", err)
		return 1
	}
	return write(out_path, sbc_bytes)
}

link :: proc(inputs: []string, out_path: string, opts: shokado.Link_Options) -> int {
	modules := make([dynamic][]u8)
	defer {
		for module in modules { delete(module) }
		delete(modules)
	}
	for input in inputs {
		bytes, read_err := os.read_entire_file(input, context.allocator)
		if read_err != nil {
			fmt.eprintfln("bento-compile: cannot open '%s'", input)
			return 1
		}
		append(&modules, bytes)
	}
	spirv_bytes, diagnostics, err := shokado.link_spirv(modules[:], opts)
	defer delete(spirv_bytes)
	defer delete(diagnostics)
	fmt.eprint(diagnostics)
	if err != .None {
		fmt.eprintfln("bento-compile: link/spirv failed (%v)", err)
		return 1
	}
	return write(out_path, spirv_bytes)
}

write :: proc(path: string, data: []u8) -> int {
	if err := os.write_entire_file(path, data); err != nil {
		fmt.eprintfln("bento-compile: failed writing '%s'", path)
		return 1
	}
	return 0
}
