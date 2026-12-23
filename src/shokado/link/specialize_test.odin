package link

import "core:strings"
import "core:testing"
import "../ir"

@(private)
test_entry :: proc(module: ^ir.Module, function: ir.Func_Id) {
	append(&module.entry_points, ir.Entry_Point{
		function = function,
		export_name = ir.name_intern(module, "main"),
		stage = .Compute,
		workgroup_size = {u32(1), u32(1), u32(1)},
	})
}

@(private)
expect_success :: proc(t: ^testing.T, ok: bool, diagnostics: ^ir.Diagnostics) -> bool {
	if ok { return true }
	message := ir.diagnostics_format(diagnostics)
	defer delete(message)
	return testing.expectf(t, ok, "%s", message)
}

@(test)
test_resolve_symbols :: proc(t: ^testing.T) {
	lib, kernel: ir.Module
	ir.module_init(&lib, 1)
	ir.module_init(&kernel, 2)
	defer ir.module_destroy(&lib)
	defer ir.module_destroy(&kernel)
	diagnostics: ir.Diagnostics
	ir.diagnostics_init(&diagnostics)
	defer ir.diagnostics_destroy(&diagnostics)

	lib_type := ir.type_intern(&lib.types, ir.Scalar.I32)
	lib_other_type := ir.type_intern(&lib.types, ir.Void{})
	lib_signature := ir.type_intern(&lib.types, ir.Signature{result = lib_type})
	scratch := ir.name_intern(&lib, "scratch")
	lib_global := ir.global_add(&lib, ir.Global{
		name = scratch, type = lib_type, binding = ir.Workgroup_Binding{},
	})
	lib_ref := ir.type_intern(&lib.types, ir.Ref{lib_type, .Workgroup, .Read})
	lib_name := ir.name_intern(&lib, "helper")
	lib_function := ir.function_add(&lib, lib_name, lib_signature, .Template)
	lib_builder := ir.builder_init(ir.function_get(&lib, lib_function))
	ir.builder_block(&lib_builder)
	ir.builder_emit(&lib_builder, .GLOBAL, lib_ref, {lib_global})
	lib_value := intern_lane(&lib, lib_type, 42)
	ir.builder_terminate(&lib_builder, .RETURN, {lib_value})
	append(&lib.exports, ir.Export{lib_name, lib_function, 0})
	append(&lib.exports, ir.Export{scratch, lib_global, 0})

	kernel_void := ir.type_intern(&kernel.types, ir.Void{})
	kernel_type := ir.type_intern(&kernel.types, ir.Scalar.I32)
	kernel_signature := ir.type_intern(&kernel.types, ir.Signature{result = kernel_void})
	declaration_signature := ir.type_intern(&kernel.types, ir.Signature{result = kernel_type})
	kernel_name := ir.name_intern(&kernel, "kernel")
	kernel_function := ir.function_add(&kernel, kernel_name, kernel_signature, .Template)
	alias := ir.name_intern(&kernel, "imported_helper")
	declaration := ir.function_add(&kernel, alias, declaration_signature, .Template)
	ir.function_get(&kernel, declaration).definition = .External
	append(&kernel.imports, ir.Import{lib.id, ir.name_intern(&kernel, "helper"), alias, 0})
	global_alias := ir.name_intern(&kernel, "workspace")
	global_declaration := ir.global_add(&kernel, {name = global_alias, type = kernel_type})
	append(&kernel.imports, ir.Import{lib.id, ir.name_intern(&kernel, "scratch"), global_alias, 0})
	kernel_ref := ir.type_intern(&kernel.types, ir.Ref{kernel_type, .Workgroup, .Read})
	kernel_builder := ir.builder_init(ir.function_get(&kernel, kernel_function))
	ir.builder_block(&kernel_builder)
	ir.builder_emit(&kernel_builder, .CALL, kernel_type, {declaration})
	ir.builder_emit(&kernel_builder, .GLOBAL, kernel_ref, {global_declaration})
	ir.builder_terminate(&kernel_builder, .RETURN)
	test_entry(&kernel, kernel_function)
	kernel_value := intern_lane(&kernel, kernel_type, 42)
	testing.expect(t, lib_type != kernel_type && lib_other_type == kernel_type && kernel_value != 0)

	linked: ir.Module
	options := Link_Options{entry = "kernel", export_name = "compute"}
	if !expect_success(t, resolve_modules({&kernel, &lib}, options, &linked, &diagnostics), &diagnostics) { return }
	defer ir.module_destroy(&linked)
	if !expect_success(t, ir.verify_module(&linked, &diagnostics), &diagnostics) { return }
	testing.expect_value(t, len(linked.constants.items), 1)
	testing.expect_value(t, len(linked.functions), 2)
	testing.expect_value(t, len(linked.globals), 1)
	call := linked.functions[0].instructions[0]
	args, _ := ir.inst_operands(linked.functions[0], call)
	testing.expect_value(t, args[0].(ir.Func_Id), ir.Func_Id(2))
	testing.expect_value(t, ir.name_get(&linked, linked.functions[1].name), "helper")
	testing.expect_value(t, linked.exports[0].target.(ir.Func_Id), ir.Func_Id(2))

	output: ir.Module
	if !expect_success(t, specialize_module(&linked, options, &output, &diagnostics), &diagnostics) { return }
	defer ir.module_destroy(&output)
	testing.expect(t, ir.verify_module(&output, &diagnostics, .Specialized))
	testing.expect_value(t, ir.name_get(&output, output.entry_points[0].export_name), "compute")
	testing.expect_value(t, ir.name_get(&output, output.globals[0].name), "scratch")
}

@(test)
test_feature_branch_in_generic :: proc(t: ^testing.T) {
	module: ir.Module
	ir.module_init(&module, 1)
	defer ir.module_destroy(&module)
	diagnostics: ir.Diagnostics
	ir.diagnostics_init(&diagnostics)
	defer ir.diagnostics_destroy(&diagnostics)

	types := &module.types
	int_type := ir.type_intern(types, ir.Scalar.I32)
	bool_type := ir.type_intern(types, ir.Scalar.B32)
	void := ir.type_intern(types, ir.Void{})
	payload := ir.type_intern(types, ir.Struct{
		identity = {module.id, 2},
		fields = {{name = ir.name_intern(&module, "enabled"), type = bool_type}},
	})
	feature := ir.feature_add(&module, {name = ir.name_intern(&module, "fast"), type = payload})
	expr := ir.feature_expr_intern(&module.constants, {op = .Feature, feature = feature})
	settings := ir.const_intern(&module.constants, types, payload, expr)
	zero := intern_lane(&module, int_type, 0)
	param := ir.type_intern(types, ir.Generic_Param{owner = {module.id, 1}, constraint = ir.Bound.Any})
	signature := ir.type_intern(types, ir.Signature{params = {param}, result = param, generics = {param}})
	generic := ir.function_add(&module, ir.name_intern(&module, "choose"), signature, .Template)
	builder := ir.builder_init(ir.function_get(&module, generic))
	ir.builder_block(&builder)
	input := ir.builder_param(&builder, param)
	selected := ir.builder_block(&builder)
	recurse := ir.builder_block(&builder)
	merge := ir.builder_block(&builder)
	extract := ir.builder_emit(&builder, .EXTRACT, bool_type, {settings, zero})
	condition := ir.inst_get(builder.function, extract).result
	ir.builder_const_if(&builder, condition, {target = selected}, {target = recurse}, merge)
	ir.builder_position(&builder, selected)
	ir.builder_terminate(&builder, .YIELD, edges = {{merge, {input}}})
	ir.builder_position(&builder, recurse)
	call := ir.builder_template_call(&builder, generic, param, {input}, {param})
	result := ir.inst_get(builder.function, call).result
	ir.builder_terminate(&builder, .YIELD, edges = {{merge, {result}}})
	ir.builder_position(&builder, merge)
	output_value := ir.builder_param(&builder, param)
	ir.builder_terminate(&builder, .RETURN, {output_value})

	main_signature := ir.type_intern(types, ir.Signature{result = void})
	main := ir.function_add(&module, ir.name_intern(&module, "entry"), main_signature, .Template)
	builder = ir.builder_init(ir.function_get(&module, main))
	ir.builder_block(&builder)
	one := intern_lane(&module, int_type, 1)
	ir.builder_template_call(&builder, generic, int_type, {one}, {int_type})
	ir.builder_template_call(&builder, generic, int_type, {one}, {int_type})
	ir.builder_terminate(&builder, .RETURN)
	test_entry(&module, main)

	output: ir.Module
	bindings := []Feature_Binding{{module.id, "fast", "enabled", true}}
	options := Link_Options{features = bindings}
	if !expect_success(t, link_modules({&module}, options, &output, &diagnostics), &diagnostics) { return }
	defer ir.module_destroy(&output)
	testing.expect(t, ir.verify_module(&output, &diagnostics, .Specialized))
	testing.expect_value(t, len(output.functions), 2)
	testing.expect_value(t, len(output.functions[1].blocks), 3)
	for block in output.functions[1].blocks {
		testing.expect_value(t, block.region.kind, ir.Region_Kind.None)
	}
	for type in output.types.items {
		_, is_generic := type.(ir.Generic_Param)
		testing.expect(t, !is_generic)
	}

	cycle: ir.Module
	bindings[0].value = false
	testing.expect(t, !link_modules({&module}, options, &cycle, &diagnostics))
	message := ir.diagnostics_format(&diagnostics)
	defer delete(message)
	testing.expect(t, strings.contains(message, "specialization recursion cycle involving \"choose\""))
}

@(test)
test_nested_const_for_growth :: proc(t: ^testing.T) {
	module: ir.Module
	ir.module_init(&module, 1)
	defer ir.module_destroy(&module)
	diagnostics: ir.Diagnostics
	ir.diagnostics_init(&diagnostics)
	defer ir.diagnostics_destroy(&diagnostics)

	types := &module.types
	int_type := ir.type_intern(types, ir.Scalar.I32)
	void := ir.type_intern(types, ir.Void{})
	lower := intern_lane(&module, int_type, 0)
	upper := intern_lane(&module, int_type, 3)
	step := intern_lane(&module, int_type, 1)
	type_param := ir.type_intern(types, ir.Generic_Param{owner = {module.id, 1}, constraint = ir.Bound.Any})
	count_param := ir.type_intern(types, ir.Generic_Param{owner = {module.id, 1}, index = 1, constraint = int_type})
	array := ir.type_intern(types, ir.Array{type_param, count_param})
	signature := ir.type_intern(types, ir.Signature{result = void, generics = {type_param, count_param}})
	generic := ir.function_add(&module, ir.name_intern(&module, "work"), signature, .Template)
	builder := ir.builder_init(ir.function_get(&module, generic))
	ir.builder_block(&builder)
	ir.builder_emit(&builder, .UNDEF, array)
	ir.builder_terminate(&builder, .RETURN)

	main_signature := ir.type_intern(types, ir.Signature{result = void})
	main := ir.function_add(&module, ir.name_intern(&module, "entry"), main_signature, .Template)
	builder = ir.builder_init(ir.function_get(&module, main))
	ir.builder_block(&builder)
	outer_header := ir.builder_block(&builder)
	outer_body := ir.builder_block(&builder)
	outer_continue := ir.builder_block(&builder)
	outer_merge := ir.builder_block(&builder)
	inner_header := ir.builder_block(&builder)
	inner_body := ir.builder_block(&builder)
	inner_continue := ir.builder_block(&builder)
	inner_merge := ir.builder_block(&builder)
	ir.builder_terminate(&builder, .BR, edges = {{target = outer_header}})
	ir.builder_position(&builder, outer_header)
	ir.builder_const_for(&builder, lower, upper, step, {outer_body, {lower}}, outer_merge, outer_continue)
	ir.builder_position(&builder, outer_body)
	outer := ir.builder_param(&builder, int_type, .Const)
	ir.builder_terminate(&builder, .BR, edges = {{target = inner_header}})
	ir.builder_position(&builder, inner_header)
	ir.builder_const_for(&builder, lower, upper, step, {inner_body, {lower}}, inner_merge, inner_continue)
	ir.builder_position(&builder, inner_body)
	inner := ir.builder_param(&builder, int_type, .Const)
	ir.builder_emit(&builder, .IADD, int_type, {outer, inner})
	ir.builder_template_call(&builder, generic, 0, nil, {int_type, upper})
	ir.builder_terminate(&builder, .CONTINUE, edges = {{target = inner_continue}})
	ir.builder_position(&builder, inner_continue)
	ir.builder_terminate(&builder, .LATCH_CONST, {inner, step}, {{target = inner_header}})
	ir.builder_position(&builder, inner_merge)
	ir.builder_terminate(&builder, .CONTINUE, edges = {{target = outer_continue}})
	ir.builder_position(&builder, outer_continue)
	ir.builder_terminate(&builder, .LATCH_CONST, {outer, step}, {{target = outer_header}})
	ir.builder_position(&builder, outer_merge)
	ir.builder_terminate(&builder, .RETURN)
	test_entry(&module, main)
	if !expect_success(t, ir.verify_module(&module, &diagnostics), &diagnostics) { return }

	output: ir.Module
	options := Link_Options{budget = 65}
	if !expect_success(t, link_modules({&module}, options, &output, &diagnostics), &diagnostics) { return }
	defer ir.module_destroy(&output)
	testing.expect(t, ir.verify_module(&output, &diagnostics, .Specialized))
	testing.expect_value(t, len(output.functions), 2)
	testing.expect_value(t, len(output.functions[0].instructions) + len(output.functions[1].instructions), options.budget)
	concrete := ir.type_get(&output.types, output.functions[1].instructions[0].type).(ir.Array)
	testing.expect_value(t, concrete.count.(u64), u64(3))
	adds := 0
	for inst in output.functions[0].instructions {
		if inst.op != .IADD { continue }
		args, _ := ir.inst_operands(output.functions[0], inst)
		_, left := args[0].(ir.Const_Id)
		_, right := args[1].(ir.Const_Id)
		testing.expect(t, left && right)
		if left && right {
			row, _ := literal_lane(&output, args[0].(ir.Const_Id))
			column, _ := literal_lane(&output, args[1].(ir.Const_Id))
			testing.expect_value(t, row*3 + column, u64(adds))
		}
		adds += 1
	}
	testing.expect_value(t, adds, 9)

	limited: ir.Module
	options.budget = 20
	testing.expect(t, !link_modules({&module}, options, &limited, &diagnostics))
	message := ir.diagnostics_format(&diagnostics)
	defer delete(message)
	testing.expect(t, strings.contains(message, "instruction growth budget exceeded"))
}

@(test)
test_feature_payload :: proc(t: ^testing.T) {
	module: ir.Module
	ir.module_init(&module, 7)
	defer ir.module_destroy(&module)
	diagnostics: ir.Diagnostics
	ir.diagnostics_init(&diagnostics)
	defer ir.diagnostics_destroy(&diagnostics)

	boolean := ir.type_intern(&module.types, ir.Scalar.B32)
	number := ir.type_intern(&module.types, ir.Scalar.I8)
	float := ir.type_intern(&module.types, ir.Scalar.F32)
	mode := ir.type_intern(&module.types, ir.Enum{
		identity = {module.id, 1}, base = number,
		members = {{ir.name_intern(&module, "fast"), 7}},
	})
	payload := ir.type_intern(&module.types, ir.Struct{
		identity = {module.id, 2},
		fields = {
			{name = ir.name_intern(&module, "enabled"), type = boolean},
			{name = ir.name_intern(&module, "mode"), type = mode},
			{name = ir.name_intern(&module, "offset"), type = number},
			{name = ir.name_intern(&module, "scale"), type = float},
		},
	})
	ir.feature_add(&module, {name = ir.name_intern(&module, "settings"), type = payload})
	bindings := []Feature_Binding{
		{module.id, "settings", "enabled", true},
		{module.id, "settings", "mode", "fast"},
		{module.id, "settings", "offset", i64(-3)},
		{module.id, "settings", "scale", f64(0.5)},
	}
	output: ir.Module
	if !expect_success(t, resolve_modules({&module}, {features = bindings}, &output, &diagnostics), &diagnostics) { return }
	defer ir.module_destroy(&output)
	constant := ir.const_get(&output.constants, output.features[0].default_value)
	lanes := constant.value.(ir.Literal).lanes
	testing.expect(t, len(lanes) == 4 && lanes[0] == 1 && lanes[1] == 7 && lanes[2] == 253 && lanes[3] == 0x3f000000)

	invalid: ir.Module
	// A missing binding is deferred: resolving succeeds and leaves the feature
	// unbound, so specialization can report it only when actually read. An
	// invalid binding still fails here.
	deferred: ir.Module
	testing.expect(t, resolve_modules({&module}, {features = bindings[:3]}, &deferred, &diagnostics))
	ir.module_destroy(&deferred)
	bindings[2].value = i64(128)
	testing.expect(t, !resolve_modules({&module}, {features = bindings}, &invalid, &diagnostics))
	message := ir.diagnostics_format(&diagnostics)
	defer delete(message)
	testing.expect(t, strings.contains(message, "invalid feature binding for settings field \"offset\""))
}

// Regression: constants bound to a callee's `const` parameters must reach the
// callee body, so `const if`/`const for` on them (and on expressions built
// from them) fold during specialization. Covers plain calls, template calls,
// and a `count_of` result passed as a const argument.
@(test)
test_const_params_reach_const_if_and_for :: proc(t: ^testing.T) {
	module: ir.Module
	ir.module_init(&module, 1)
	defer ir.module_destroy(&module)
	diagnostics: ir.Diagnostics
	ir.diagnostics_init(&diagnostics)
	defer ir.diagnostics_destroy(&diagnostics)

	types := &module.types
	u32_type := ir.type_intern(types, ir.Scalar.U32)
	i32_type := ir.type_intern(types, ir.Scalar.I32)
	bool_type := ir.type_intern(types, ir.Scalar.B32)
	void := ir.type_intern(types, ir.Void{})
	zero_u32 := intern_lane(&module, u32_type, 0)
	one_u32 := intern_lane(&module, u32_type, 1)
	two_u32 := intern_lane(&module, u32_type, 2)
	three_u32 := intern_lane(&module, u32_type, 3)
	four_u32 := intern_lane(&module, u32_type, 4)
	value_111 := intern_lane(&module, i32_type, 111)
	value_222 := intern_lane(&module, i32_type, 222)

	// choose(const fmt, const groups, value):
	//   const if fmt == 1 && groups * 2 >= 4 && !(groups == 3) { 111 }
	//   else { const for i in 0..groups { i }; 222 }
	choose_sig := ir.type_intern(types, ir.Signature{
		params = {u32_type, u32_type, i32_type}, result = i32_type, const_params = {0, 1},
	})
	choose := ir.function_add(&module, ir.name_intern(&module, "choose"), choose_sig, .Template)
	builder := ir.builder_init(ir.function_get(&module, choose))
	ir.builder_block(&builder)
	fmt := ir.builder_param(&builder, u32_type, .Const)
	groups := ir.builder_param(&builder, u32_type, .Const)
	ir.builder_param(&builder, i32_type)
	then_block := ir.builder_block(&builder)
	else_block := ir.builder_block(&builder)
	merge := ir.builder_block(&builder)
	fmt_is_one := ir.inst_get(builder.function, ir.builder_emit(&builder, .IEQ, bool_type, {u32_type, fmt, one_u32})).result
	doubled := ir.inst_get(builder.function, ir.builder_emit(&builder, .IMUL, u32_type, {groups, two_u32})).result
	enough := ir.inst_get(builder.function, ir.builder_emit(&builder, .UGEQ, bool_type, {u32_type, doubled, four_u32})).result
	groups_is_three := ir.inst_get(builder.function, ir.builder_emit(&builder, .IEQ, bool_type, {u32_type, groups, three_u32})).result
	not_three := ir.inst_get(builder.function, ir.builder_emit(&builder, .LNOT, bool_type, {groups_is_three})).result
	both := ir.inst_get(builder.function, ir.builder_emit(&builder, .LAND, bool_type, {fmt_is_one, enough})).result
	condition := ir.inst_get(builder.function, ir.builder_emit(&builder, .LAND, bool_type, {both, not_three})).result
	ir.builder_const_if(&builder, condition, {target = then_block}, {target = else_block}, merge)
	ir.builder_position(&builder, then_block)
	ir.builder_terminate(&builder, .YIELD, edges = {{merge, {value_111}}})
	ir.builder_position(&builder, else_block)
	header := ir.builder_block(&builder)
	body := ir.builder_block(&builder)
	continue_block := ir.builder_block(&builder)
	after_loop := ir.builder_block(&builder)
	ir.builder_terminate(&builder, .BR, edges = {{target = header}})
	ir.builder_position(&builder, header)
	ir.builder_const_for(&builder, zero_u32, groups, one_u32, {body, {zero_u32}}, after_loop, continue_block)
	ir.builder_position(&builder, body)
	index := ir.builder_param(&builder, u32_type, .Const)
	converted := ir.inst_get(builder.function, ir.builder_emit(&builder, .CONVERT, i32_type, {u32_type, index})).result
	ir.builder_emit(&builder, .IADD, i32_type, {converted, converted})
	ir.builder_terminate(&builder, .CONTINUE, edges = {{target = continue_block}})
	ir.builder_position(&builder, continue_block)
	ir.builder_terminate(&builder, .LATCH_CONST, {index, one_u32}, {{target = header}})
	ir.builder_position(&builder, after_loop)
	ir.builder_terminate(&builder, .YIELD, edges = {{merge, {value_222}}})
	ir.builder_position(&builder, merge)
	merged := ir.builder_param(&builder, i32_type)
	ir.builder_terminate(&builder, .RETURN, {merged})

	// guard[T](const cap): const if cap == 3 { 333 } else { 444 }
	type_param := ir.type_intern(types, ir.Generic_Param{owner = {module.id, 3}, constraint = ir.Bound.Any})
	guard_sig := ir.type_intern(types, ir.Signature{
		params = {u32_type}, result = i32_type, generics = {type_param}, const_params = {0},
	})
	guard := ir.function_add(&module, ir.name_intern(&module, "guard"), guard_sig, .Template)
	builder = ir.builder_init(ir.function_get(&module, guard))
	ir.builder_block(&builder)
	cap := ir.builder_param(&builder, u32_type, .Const)
	g_then := ir.builder_block(&builder)
	g_else := ir.builder_block(&builder)
	g_merge := ir.builder_block(&builder)
	cap_is_three := ir.inst_get(builder.function, ir.builder_emit(&builder, .IEQ, bool_type, {u32_type, cap, three_u32})).result
	ir.builder_const_if(&builder, cap_is_three, {target = g_then}, {target = g_else}, g_merge)
	ir.builder_position(&builder, g_then)
	ir.builder_terminate(&builder, .YIELD, edges = {{g_merge, {intern_lane(&module, i32_type, 333)}}})
	ir.builder_position(&builder, g_else)
	ir.builder_terminate(&builder, .YIELD, edges = {{g_merge, {intern_lane(&module, i32_type, 444)}}})
	ir.builder_position(&builder, g_merge)
	g_result := ir.builder_param(&builder, i32_type)
	ir.builder_terminate(&builder, .RETURN, {g_result})

	array_param := ir.type_intern(types, ir.Generic_Param{owner = {module.id, 4}, constraint = u32_type})
	array3 := ir.type_intern(types, ir.Array{element = u32_type, count = u64(3)})
	count_sig := ir.type_intern(types, ir.Signature{result = u32_type, generics = {array_param}, compile_time = true})
	count_of := ir.function_add(&module, ir.name_intern(&module, "count_of"), count_sig, .Template)
	count_fn := ir.function_get(&module, count_of)
	count_fn.definition, count_fn.intrinsic = .Primitive, .Count_Of

	main_sig := ir.type_intern(types, ir.Signature{result = void})
	main := ir.function_add(&module, ir.name_intern(&module, "entry"), main_sig, .Template)
	builder = ir.builder_init(ir.function_get(&module, main))
	ir.builder_block(&builder)
	seven := intern_lane(&module, i32_type, 7)
	// Distinct const arguments must not share one cached instance.
	ir.builder_emit(&builder, .CALL, i32_type, {choose, one_u32, two_u32, seven})
	ir.builder_emit(&builder, .CALL, i32_type, {choose, zero_u32, two_u32, seven})
	ir.builder_emit(&builder, .CALL, i32_type, {choose, one_u32, one_u32, seven})
	count := ir.inst_get(builder.function, ir.builder_template_call(&builder, count_of, u32_type, nil, {array3})).result
	ir.builder_template_call(&builder, guard, i32_type, {count}, {i32_type})
	ir.builder_terminate(&builder, .RETURN)
	test_entry(&module, main)

	output: ir.Module
	if !expect_success(t, link_modules({&module}, {}, &output, &diagnostics), &diagnostics) { return }
	defer ir.module_destroy(&output)
	testing.expect(t, ir.verify_module(&output, &diagnostics, .Specialized))
	// entry + three `choose` instances + one `guard` instance; the intrinsic
	// is folded away and produces no function.
	testing.expect_value(t, len(output.functions), 5)
	found := [4]int{}
	for function in output.functions {
		arguments: [dynamic]ir.Operand
		defer delete(arguments)
		for inst in function.instructions {
			args, valid := ir.inst_operands(function, inst)
			if !valid { continue }
			append(&arguments, ..args)
		}
		for block in function.blocks {
			for edge in block.edges { append(&arguments, ..edge.arguments) }
		}
		for arg in arguments {
			if constant, is_const := arg.(ir.Const_Id); is_const {
				if lane, known := literal_lane(&output, constant); known {
					switch lane {
					case 111: found[0] += 1
					case 222: found[1] += 1
					case 333: found[2] += 1
					case 444: found[3] += 1
					}
				}
			}
		}
	}
	// Every `choose` yields exactly one branch constant; `guard` took its
	// `cap == 3` branch, fed by the folded `count_of` result.
	testing.expect_value(t, found[0], 1)
	testing.expect(t, found[1] >= 2)
	testing.expect_value(t, found[3], 0)
}

// Regression: a feature that the selected entry point never reads must not
// fail linking for lack of a binding, while one it does read still errors.
@(test)
test_unbound_feature_errors_only_when_referenced :: proc(t: ^testing.T) {
	module: ir.Module
	ir.module_init(&module, 1)
	defer ir.module_destroy(&module)
	diagnostics: ir.Diagnostics
	ir.diagnostics_init(&diagnostics)
	defer ir.diagnostics_destroy(&diagnostics)

	types := &module.types
	u32_type := ir.type_intern(types, ir.Scalar.U32)
	bool_type := ir.type_intern(types, ir.Scalar.B32)
	void := ir.type_intern(types, ir.Void{})
	wanted := ir.feature_add(&module, {name = ir.name_intern(&module, "Wanted"), type = u32_type})
	ir.feature_add(&module, {name = ir.name_intern(&module, "Unused"), type = u32_type})
	expr := ir.feature_expr_intern(&module.constants, {op = .Feature, feature = wanted})
	settings := ir.const_intern(&module.constants, types, u32_type, expr)
	zero := intern_lane(&module, u32_type, 0)

	main_sig := ir.type_intern(types, ir.Signature{result = void})
	main := ir.function_add(&module, ir.name_intern(&module, "main"), main_sig, .Template)
	builder := ir.builder_init(ir.function_get(&module, main))
	ir.builder_block(&builder)
	then_block := ir.builder_block(&builder)
	else_block := ir.builder_block(&builder)
	merge := ir.builder_block(&builder)
	is_zero := ir.inst_get(builder.function, ir.builder_emit(&builder, .IEQ, bool_type, {u32_type, settings, zero})).result
	ir.builder_const_if(&builder, is_zero, {target = then_block}, {target = else_block}, merge)
	ir.builder_position(&builder, then_block)
	ir.builder_terminate(&builder, .BR, edges = {{target = merge}})
	ir.builder_position(&builder, else_block)
	ir.builder_terminate(&builder, .BR, edges = {{target = merge}})
	ir.builder_position(&builder, merge)
	ir.builder_terminate(&builder, .RETURN)
	append(&module.entry_points, ir.Entry_Point{
		function = main, export_name = ir.name_intern(&module, "main"),
		stage = .Compute, workgroup_size = {u32(1), u32(1), u32(1)},
	})

	other := ir.function_add(&module, ir.name_intern(&module, "other"), main_sig, .Template)
	builder = ir.builder_init(ir.function_get(&module, other))
	ir.builder_block(&builder)
	ir.builder_terminate(&builder, .RETURN)
	append(&module.entry_points, ir.Entry_Point{
		function = other, export_name = ir.name_intern(&module, "other"),
		stage = .Compute, workgroup_size = {u32(1), u32(1), u32(1)},
	})

	// The entry that reads neither feature links with no bindings at all.
	other_output: ir.Module
	if !expect_success(t, link_modules({&module}, {entry = "other"}, &other_output, &diagnostics), &diagnostics) { return }
	ir.module_destroy(&other_output)

	// The entry that reads `Wanted` reports the missing binding.
	missing: ir.Module
	testing.expect(t, !link_modules({&module}, {entry = "main"}, &missing, &diagnostics))
	message := ir.diagnostics_format(&diagnostics)
	defer delete(message)
	testing.expect(t, strings.contains(message, "missing required feature binding for Wanted"))

	// Binding `Wanted` is enough; `Unused` is never read by this entry.
	bindings := []Feature_Binding{{module.id, "Wanted", "", u64(0)}}
	bound_output: ir.Module
	if !expect_success(t, link_modules({&module}, {entry = "main", features = bindings}, &bound_output, &diagnostics), &diagnostics) { return }
	ir.module_destroy(&bound_output)
}

// Regression (gemv_q8_0_m2..m5, qwen4_gemv_m_q8_0): a callee returning
// `[array; COLS]f32x4` where COLS is the callee's own `const` parameter. The
// array count is a Generic_Param owned by CONST_PARAM_OWNER with the
// parameter position in its low bits, not a signature generic, so it must
// resolve from the const argument bound at the call — both in the callee's
// signature/body and in the caller's hoisted ALLOCA for the result variable,
// which is copied before the call block. Two instantiations with different
// COLS values must not share one concrete array type.
@(test)
test_const_param_array_result_resolves_from_callee :: proc(t: ^testing.T) {
	module: ir.Module
	ir.module_init(&module, 1)
	defer ir.module_destroy(&module)
	diagnostics: ir.Diagnostics
	ir.diagnostics_init(&diagnostics)
	defer ir.diagnostics_destroy(&diagnostics)

	types := &module.types
	word := ir.type_intern(types, ir.Scalar.U32)
	float_type := ir.type_intern(types, ir.Scalar.F32)
	vec4 := ir.type_intern(types, ir.Vector{float_type, 4})
	void := ir.type_intern(types, ir.Void{})
	// The callee's `const COLS` (parameter 0) as an array count.
	cols_param := ir.type_intern(types, ir.Generic_Param{
		owner = {module.id, ir.Decl_Id(0x8000_0000)},
		index = 99,
		constraint = word,
	})
	array_type := ir.type_intern(types, ir.Array{vec4, cols_param})
	array_ref := ir.type_intern(types, ir.Ref{array_type, .Thread, .Read_Write})
	vec_ref := ir.type_intern(types, ir.Ref{vec4, .Thread, .Read_Write})
	zero_f := intern_lane(&module, float_type, 0)

	// strip(const COLS) -> [array; COLS]f32x4, mirroring strip_fixed_q8_0.
	strip_sig := ir.type_intern(types, ir.Signature{
		params = {word}, result = array_type, const_params = {0},
	})
	strip := ir.function_add(&module, ir.name_intern(&module, "strip"), strip_sig, .Template)
	builder := ir.builder_init(ir.function_get(&module, strip))
	ir.builder_block(&builder)
	ir.builder_param(&builder, word, .Const)
	sums := ir.inst_get(builder.function, ir.builder_emit(&builder, .ALLOCA, array_ref, {array_type})).result
	zero_vec := ir.inst_get(builder.function, ir.builder_emit(&builder, .CONSTRUCT, vec4, {zero_f, zero_f, zero_f, zero_f})).result
	for lane in 0 ..< 2 {
		slot := ir.inst_get(builder.function, ir.builder_emit(&builder, .ACCESS, vec_ref, {sums, ir.Literal_Operand(lane)})).result
		ir.builder_emit(&builder, .STORE, 0, {slot, zero_vec})
	}
	header := ir.builder_block(&builder)
	head := ir.builder_block(&builder)
	continue_block := ir.builder_block(&builder)
	merge := ir.builder_block(&builder)
	ir.builder_terminate(&builder, .BR, edges = {{target = header}})
	ir.builder_position(&builder, header)
	ir.builder_terminate(&builder, .LOOP, edges = {{target = head}}, region = {.Loop, merge, continue_block, .Thread})
	ir.builder_position(&builder, head)
	ir.builder_terminate(&builder, .BR, edges = {{target = merge}})
	ir.builder_position(&builder, continue_block)
	ir.builder_terminate(&builder, .BR, edges = {{target = header}})
	ir.builder_position(&builder, merge)
	loaded := ir.inst_get(builder.function, ir.builder_emit(&builder, .LOAD, array_type, {sums})).result
	ir.builder_terminate(&builder, .RETURN, {loaded})

	// run_multi(const COLS): hoisted ALLOCA for the result, then the call.
	run_sig := ir.type_intern(types, ir.Signature{
		params = {word}, result = void, const_params = {0},
	})
	run_multi := ir.function_add(&module, ir.name_intern(&module, "run_multi"), run_sig, .Template)
	builder = ir.builder_init(ir.function_get(&module, run_multi))
	ir.builder_block(&builder)
	cols := ir.builder_param(&builder, word, .Const)
	result_slot := ir.inst_get(builder.function, ir.builder_emit(&builder, .ALLOCA, array_ref, {array_type})).result
	call := ir.inst_get(builder.function, ir.builder_emit(&builder, .CALL, array_type, {strip, cols})).result
	ir.builder_emit(&builder, .STORE, 0, {result_slot, call})
	ir.builder_terminate(&builder, .RETURN)

	main_sig := ir.type_intern(types, ir.Signature{result = void})
	main := ir.function_add(&module, ir.name_intern(&module, "entry"), main_sig, .Template)
	builder = ir.builder_init(ir.function_get(&module, main))
	ir.builder_block(&builder)
	two := intern_lane(&module, word, 2)
	three := intern_lane(&module, word, 3)
	ir.builder_emit(&builder, .CALL, 0, {run_multi, two})
	ir.builder_emit(&builder, .CALL, 0, {run_multi, three})
	ir.builder_terminate(&builder, .RETURN)
	test_entry(&module, main)
	if !expect_success(t, ir.verify_module(&module, &diagnostics), &diagnostics) { return }

	output: ir.Module
	if !expect_success(t, link_modules({&module}, {}, &output, &diagnostics), &diagnostics) { return }
	defer ir.module_destroy(&output)
	testing.expect(t, ir.verify_module(&output, &diagnostics, .Specialized))
	counts := [4]bool{}
	for type in output.types.items {
		_, is_generic := type.(ir.Generic_Param)
		testing.expect(t, !is_generic)
		if array, is_array := type.(ir.Array); is_array {
			if count, concrete := array.count.(u64); concrete && count < len(counts) { counts[count] = true }
		}
	}
	// Both COLS=2 and COLS=3 instantiations produced their concrete array.
	testing.expect(t, counts[2] && counts[3])
}

// Verifies that deep non-recursive generic + const-for specialization beyond
// the old 128-level cap succeeds, while true recursion is still rejected with
// a cycle diagnostic.
@(test)
test_deep_non_recursive_specialization_and_cycle :: proc(t: ^testing.T) {
	module: ir.Module
	ir.module_init(&module, 1)
	defer ir.module_destroy(&module)
	diagnostics: ir.Diagnostics
	ir.diagnostics_init(&diagnostics)
	defer ir.diagnostics_destroy(&diagnostics)

	types := &module.types
	u32_type := ir.type_intern(types, ir.Scalar.U32)
	bool_type := ir.type_intern(types, ir.Scalar.B32)
	void := ir.type_intern(types, ir.Void{})
	zero := intern_lane(&module, u32_type, 0)
	one := intern_lane(&module, u32_type, 1)
	two := intern_lane(&module, u32_type, 2)
	depth := intern_lane(&module, u32_type, 160)

	// step(const n):
	//   const if n == 0 { const for i in 0..2 { i + i }; return }
	//   else { step(n - 1); return }
	step_sig := ir.type_intern(types, ir.Signature{params = {u32_type}, result = void, const_params = {0}})
	step := ir.function_add(&module, ir.name_intern(&module, "step"), step_sig, .Template)
	builder := ir.builder_init(ir.function_get(&module, step))
	ir.builder_block(&builder)
	n := ir.builder_param(&builder, u32_type, .Const)
	base := ir.builder_block(&builder)
	rec := ir.builder_block(&builder)
	merge := ir.builder_block(&builder)
	is_zero := ir.inst_get(builder.function, ir.builder_emit(&builder, .IEQ, bool_type, {u32_type, n, zero})).result
	ir.builder_const_if(&builder, is_zero, {target = base}, {target = rec}, merge)
	ir.builder_position(&builder, base)
	header := ir.builder_block(&builder)
	body := ir.builder_block(&builder)
	cont := ir.builder_block(&builder)
	after := ir.builder_block(&builder)
	ir.builder_terminate(&builder, .BR, edges = {{target = header}})
	ir.builder_position(&builder, header)
	ir.builder_const_for(&builder, zero, two, one, {body, {zero}}, after, cont)
	ir.builder_position(&builder, body)
	iv := ir.builder_param(&builder, u32_type, .Const)
	ir.builder_emit(&builder, .IADD, u32_type, {iv, iv})
	ir.builder_terminate(&builder, .CONTINUE, edges = {{target = cont}})
	ir.builder_position(&builder, cont)
	ir.builder_terminate(&builder, .LATCH_CONST, {iv, one}, {{target = header}})
	ir.builder_position(&builder, after)
	ir.builder_terminate(&builder, .BR, edges = {{target = merge}})
	ir.builder_position(&builder, rec)
	prev := ir.inst_get(builder.function, ir.builder_emit(&builder, .ISUB, u32_type, {n, one})).result
	ir.builder_emit(&builder, .CALL, 0, {step, prev})
	ir.builder_terminate(&builder, .BR, edges = {{target = merge}})
	ir.builder_position(&builder, merge)
	ir.builder_terminate(&builder, .RETURN)

	main_sig := ir.type_intern(types, ir.Signature{result = void})
	main := ir.function_add(&module, ir.name_intern(&module, "entry"), main_sig, .Template)
	builder = ir.builder_init(ir.function_get(&module, main))
	ir.builder_block(&builder)
	ir.builder_emit(&builder, .CALL, 0, {step, depth})
	ir.builder_terminate(&builder, .RETURN)
	test_entry(&module, main)

	output: ir.Module
	if !expect_success(t, link_modules({&module}, {}, &output, &diagnostics), &diagnostics) { return }
	defer ir.module_destroy(&output)
	testing.expect(t, ir.verify_module(&output, &diagnostics, .Specialized))
	testing.expect_value(t, len(output.functions), 162)

	// True direct recursion cycle must still be rejected cleanly.
	cycle_mod: ir.Module
	ir.module_init(&cycle_mod, 2)
	defer ir.module_destroy(&cycle_mod)
	c_void := ir.type_intern(&cycle_mod.types, ir.Void{})
	c_sig := ir.type_intern(&cycle_mod.types, ir.Signature{result = c_void})
	c_fn := ir.function_add(&cycle_mod, ir.name_intern(&cycle_mod, "spin"), c_sig, .Template)
	cb := ir.builder_init(ir.function_get(&cycle_mod, c_fn))
	ir.builder_block(&cb)
	ir.builder_emit(&cb, .CALL, 0, {c_fn})
	ir.builder_terminate(&cb, .RETURN)
	test_entry(&cycle_mod, c_fn)

	cycle_out: ir.Module
	cycle_diag: ir.Diagnostics
	ir.diagnostics_init(&cycle_diag)
	defer ir.diagnostics_destroy(&cycle_diag)
	testing.expect(t, !link_modules({&cycle_mod}, {}, &cycle_out, &cycle_diag))
	message := ir.diagnostics_format(&cycle_diag)
	defer delete(message)
	testing.expect(t, strings.contains(message, "specialization recursion cycle involving \"spin\""))
}
