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
	testing.expect(t, !resolve_modules({&module}, {features = bindings[:3]}, &invalid, &diagnostics))
	bindings[2].value = i64(128)
	testing.expect(t, !resolve_modules({&module}, {features = bindings}, &invalid, &diagnostics))
	message := ir.diagnostics_format(&diagnostics)
	defer delete(message)
	testing.expect(t, strings.contains(message, "missing required feature binding for settings field \"scale\""))
	testing.expect(t, strings.contains(message, "invalid feature binding for settings field \"offset\""))
}
