// Command bento-compile: the Shokado compiler driver.
//
//	bento-compile --compile-sbc [-I dir]... -o out.sbc in.bento
//	bento-compile --link-spirv [--entry=NAME] [--export=NAME] [--env=vulkan1.2|1.3|1.4]
//	              [--feature=F.K=V]... [--no-opt] [--strict-math] [--fast-math] [--vk-*]
//	              -o out.spv a.sbc...
//	bento-compile --link-batch manifest [--jobs=N] [--env=...] [--vk-*] [--no-opt] [--strict-math] [--fast-math]
//
// A manifest has one job per line: out_path, then tab-separated --entry=, --export=,
// --feature= and `.sbc` arguments. Each `.sbc` file is read and decoded once.
package main

import "core:fmt"
import "core:os"
import "core:strconv"
import "core:strings"
import "../"

USAGE :: `usage:
  bento-compile --compile-sbc [-I dir]... -o out.sbc in.bento
  bento-compile --link-spirv [--entry=main] [--export=NAME] [--env=vulkan1.2] [--feature=F.K=V]... [--no-opt] [--strict-math] [--fast-math] [--vk-*] -o out.spv a.sbc...
  bento-compile --query-workgroup-x [--entry=main] [--feature=F.K=V]... a.sbc...
  bento-compile --link-batch manifest [--jobs=N] [--env=vulkan1.2] [--no-opt] [--strict-math] [--fast-math] [--vk-*]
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
	{"--vk-zero-init-workgroup", .Vk_Zero_Init_Workgroup_Memory},
	{"--vk-expect-assume", .Vk_Expect_Assume},
}

main :: proc() {
	os.exit(run(os.args[1:]))
}

run :: proc(args: []string) -> int {
	mode_sbc, mode_spirv, mode_query_wg: bool
	manifest: string
	jobs: int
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
		case arg == "--query-workgroup-x": mode_query_wg = true
		case arg == "--link-batch" && index + 1 < len(args):
			index += 1
			manifest = args[index]
		case strings.has_prefix(arg, "--jobs="):
			value, ok := strconv.parse_int(arg[len("--jobs="):])
			if !ok || value < 0 {
				fmt.eprintfln("bento-compile: bad --jobs '%s'", arg[len("--jobs="):])
				return 2
			}
			jobs = value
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
	case manifest != "" && !mode_sbc && !mode_spirv && !mode_query_wg && len(inputs) == 0 && out_path == "":
		return link_batch(manifest, jobs, opts)
	case mode_sbc && !mode_spirv && !mode_query_wg && len(inputs) == 1 && out_path != "":
		return compile(inputs[0], out_path, import_dirs[:])
	case mode_spirv && !mode_sbc && !mode_query_wg && len(inputs) >= 1 && out_path != "":
		return link(inputs[:], out_path, opts)
	case mode_query_wg && !mode_sbc && !mode_spirv && len(inputs) >= 1 && out_path == "":
		return query_workgroup_x(inputs[:], opts)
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

query_workgroup_x :: proc(inputs: []string, opts: shokado.Link_Options) -> int {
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
	size, diagnostics, err := shokado.resolve_workgroup_x(modules[:], opts)
	defer delete(diagnostics)
	fmt.eprint(diagnostics)
	if err != .None {
		fmt.eprintfln("bento-compile: workgroup query failed (%v)", err)
		return 1
	}
	if size == 0 {
		fmt.eprintfln("bento-compile: workgroup size X is not a compile-time constant")
		return 1
	}
	fmt.printfln("%d", size)
	return 0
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

// link_batch links every job of a manifest across all CPU cores.
link_batch :: proc(manifest_path: string, workers: int, base: shokado.Link_Options) -> int {
	text, read_err := os.read_entire_file(manifest_path, context.allocator)
	if read_err != nil {
		fmt.eprintfln("bento-compile: cannot open '%s'", manifest_path)
		return 1
	}
	defer delete(text)

	paths: [dynamic]string // unique `.sbc` paths, indexed like modules
	path_index := make(map[string]int)
	jobs: [dynamic]shokado.Batch_Link_Job
	outputs: [dynamic]string
	features: [dynamic][]shokado.Feature_Override
	indices: [dynamic][]int
	defer {
		for item in features { delete(item) }
		for item in indices { delete(item) }
		delete(features)
		delete(indices)
		delete(jobs)
		delete(outputs)
		delete(paths)
		delete(path_index)
	}

	rest := string(text)
	for raw in strings.split_lines_iterator(&rest) {
		line := strings.trim_right(raw, "\r")
		if line == "" { continue }
		fields := strings.split(line, "\t")
		defer delete(fields)
		job := shokado.Batch_Link_Job{name = fields[0], opts = base}
		job.opts.entry = "main"
		overrides: [dynamic]shokado.Feature_Override
		module_indices: [dynamic]int
		for arg in fields[1:] {
			switch {
			case arg == "": continue
			case strings.has_prefix(arg, "--entry="): job.opts.entry = arg[len("--entry="):]
			case strings.has_prefix(arg, "--export="): job.opts.export_name = arg[len("--export="):]
			case strings.has_prefix(arg, "--feature="):
				override, ok := shokado.parse_feature_override(arg[len("--feature="):])
				if !ok {
					fmt.eprintfln("bento-compile: bad --feature '%s' (want Name.Field=Value)", arg[len("--feature="):])
					delete(overrides)
					delete(module_indices)
					return 2
				}
				append(&overrides, override)
			case strings.has_prefix(arg, "-"):
				fmt.eprintfln("bento-compile: unknown manifest option '%s'", arg)
				delete(overrides)
				delete(module_indices)
				return 2
			case:
				slot, known := path_index[arg]
				if !known {
					slot = len(paths)
					path_index[arg] = slot
					append(&paths, arg)
				}
				append(&module_indices, slot)
			}
		}
		job.opts.features = overrides[:]
		job.module_indices = module_indices[:]
		append(&features, overrides[:])
		append(&indices, module_indices[:])
		append(&jobs, job)
		append(&outputs, fields[0])
	}
	// The fields slices alias text, which outlives the batch; the strings in
	// paths and outputs do too.

	modules := make([][]u8, len(paths))
	defer {
		for module in modules { delete(module) }
		delete(modules)
	}
	for path, index in paths {
		bytes, err := os.read_entire_file(path, context.allocator)
		if err != nil {
			fmt.eprintfln("bento-compile: cannot open '%s'", path)
			return 1
		}
		modules[index] = bytes
	}

	results := shokado.link_spirv_batch(modules, jobs[:], workers)
	defer shokado.batch_results_destroy(results)
	failed := 0
	for result, index in results {
		fmt.eprint(result.diagnostics)
		if result.err != .None {
			fmt.eprintfln("bento-compile: link/spirv failed for '%s' (%v)", outputs[index], result.err)
			failed += 1
			continue
		}
		if write(outputs[index], result.spirv) != 0 { failed += 1 }
	}
	if failed > 0 {
		fmt.eprintfln("bento-compile: %d of %d jobs failed", failed, len(results))
		return 1
	}
	return 0
}

write :: proc(path: string, data: []u8) -> int {
	if err := os.write_entire_file(path, data); err != nil {
		fmt.eprintfln("bento-compile: failed writing '%s'", path)
		return 1
	}
	return 0
}
