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
	ir.builder_terminate(&builder, .LOOP, edges = {{target = head}}, region = {.Loop, merge, continue_block, .Thread, {}})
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
