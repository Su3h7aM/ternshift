package link

import "core:testing"
import "../ir"

@(private)
opt_test_function :: proc(mod: ^ir.Module, result: ir.Type_Id, params: []ir.Type_Id = nil) -> (ir.Func_Id, ir.Builder) {
	void := ir.type_intern(&mod.types, ir.Void{})
	signature := ir.type_intern(&mod.types, ir.Signature{params = params, result = result if result != 0 else void})
	id := ir.function_add(mod, 0, signature, .Specialized)
	builder := ir.builder_init(ir.function_get(mod, id))
	ir.builder_block(&builder)
	for type in params { ir.builder_param(&builder, type) }
	return id, builder
}

@(private)
opt_test_emit :: proc(builder: ^ir.Builder, op: ir.Op, type: ir.Type_Id, args: []ir.Operand) -> ir.Value_Id {
	return ir.inst_get(builder.function, ir.builder_emit(builder, op, type, args)).result
}

@(private)
opt_test_verify :: proc(t: ^testing.T, mod: ^ir.Module) {
	diagnostics: ir.Diagnostics
	ir.diagnostics_init(&diagnostics)
	defer ir.diagnostics_destroy(&diagnostics)
	expect_success(t, ir.verify_module(mod, &diagnostics, .Specialized), &diagnostics)
}

@(private)
opt_test_return :: proc(function: ^ir.Function, block: ir.Block_Id) -> ir.Operand {
	term := ir.inst_get(function, ir.block_get(function, block).terminator)
	args, _ := ir.inst_operands(function, term^)
	return args[0]
}

@(private)
opt_test_count :: proc(function: ^ir.Function, op: ir.Op) -> int {
	count := 0
	for inst in function.instructions {
		if !inst.tombstone && inst.op == op { count += 1 }
	}
	return count
}

@(test)
test_opt_fold_and_algebra :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	boolean := ir.type_intern(&mod.types, ir.Scalar.B32)
	entry, integers := opt_test_function(&mod, word, {word})
	input := ir.block_get(integers.function, integers.block).params[0].value
	zero := intern_lane(&mod, word, 0)
	six := intern_lane(&mod, word, 6)
	three := intern_lane(&mod, word, 3)
	seven := intern_lane(&mod, word, 7)
	band := opt_test_emit(&integers, .BAND, word, {six, three})
	cond := opt_test_emit(&integers, .ULT, boolean, {word, band, six})
	identity := opt_test_emit(&integers, .ISHL, word, {input, zero})
	sum := opt_test_emit(&integers, .IADD, word, {identity, zero})
	selected := opt_test_emit(&integers, .SELECT, word, {cond, seven, sum})
	ir.builder_terminate(&integers, .RETURN, {selected})

	float_type := ir.type_intern(&mod.types, ir.Scalar.F32)
	positive_zero := intern_lane(&mod, float_type, 0)
	negative_zero := intern_lane(&mod, float_type, 0x80000000)
	payload := intern_lane(&mod, float_type, 0xffc00123)
	for input_bits in ([2]ir.Const_Id{negative_zero, payload}) {
		_, floating := opt_test_function(&mod, float_type)
		result := opt_test_emit(&floating, .FADD, float_type, {input_bits, negative_zero})
		ir.builder_terminate(&floating, .RETURN, {result})
	}
	_, floating := opt_test_function(&mod, float_type, {float_type})
	value := ir.block_get(floating.function, floating.block).params[0].value
	floating.function.math = {.No_NaN, .No_Signed_Zero}
	floating.math_policy = .Explicit_Strict
	strict := opt_test_emit(&floating, .FMUL, float_type, {value, positive_zero})
	floating.math_policy = .Inherited
	fast := opt_test_emit(&floating, .FMUL, float_type, {value, positive_zero})
	total := opt_test_emit(&floating, .FADD, float_type, {strict, fast})
	ir.builder_terminate(&floating, .RETURN, {total})

	opt_test_verify(t, &mod)
	testing.expect(t, optimize(&mod, entry, {.Fold, .Algebra, .DCE}))
	testing.expect_value(t, opt_test_return(integers.function, integers.block), ir.Operand(seven))
	testing.expect_value(t, opt_test_return(mod.functions[1], 1), ir.Operand(negative_zero))
	testing.expect_value(t, opt_test_return(mod.functions[2], 1), ir.Operand(payload))
	testing.expect_value(t, opt_test_count(floating.function, .FMUL), 1)
	testing.expect_value(t, opt_test_return(floating.function, floating.block), ir.Operand(strict))
	opt_test_verify(t, &mod)
}

@(test)
test_opt_cse_and_dce_effects :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	boolean := ir.type_intern(&mod.types, ir.Scalar.B32)
	entry, builder := opt_test_function(&mod, word, {word})
	input := ir.block_get(builder.function, builder.block).params[0].value
	buffer := ir.global_add(&mod, {type = word, binding = ir.Workgroup_Binding{}, access = .Read_Write})
	ptr := interface_test_use(&mod, &builder, buffer, .Workgroup)
	one := intern_lane(&mod, word, 1)
	first := opt_test_emit(&builder, .IADD, word, {input, one})
	body := ir.builder_block(&builder)
	ir.builder_terminate(&builder, .BR, edges = {{target = body}})
	ir.builder_position(&builder, body)
	second := opt_test_emit(&builder, .IADD, word, {input, one})
	ir.builder_emit(&builder, .STORE, 0, {ptr, first})
	load := opt_test_emit(&builder, .LOAD, word, {ptr})
	ir.builder_emit(&builder, .BARRIER, 0, {.Workgroup, .Workgroup, .Sequential})
	ir.builder_emit(&builder, .STORE, 0, {ptr, second})
	other := opt_test_emit(&builder, .LOAD, word, {ptr})
	ir.builder_emit(&builder, .ATOMICIADD, word, {ptr, one, ir.Execution_Scope.Workgroup, ir.Memory_Order.Relaxed})
	ir.builder_emit(&builder, .SIMDELECT, boolean)
	pair := opt_test_emit(&builder, .IADD, word, {load, other})
	dead := opt_test_emit(&builder, .BXOR, word, {input, one})
	ir.builder_emit(&builder, .BNOT, word, {dead})
	ir.builder_terminate(&builder, .RETURN, {pair})

	opt_test_verify(t, &mod)
	testing.expect(t, optimize(&mod, entry, {.CSE, .DCE}))
	for item in ([6]struct {op: ir.Op, count: int}{{.IADD, 2}, {.STORE, 2}, {.LOAD, 2}, {.BARRIER, 1}, {.ATOMICIADD, 1}, {.SIMDELECT, 1}}) {
		testing.expect_value(t, opt_test_count(builder.function, item.op), item.count)
	}
	testing.expect_value(t, opt_test_count(builder.function, .BXOR), 0)
	testing.expect_value(t, opt_test_count(builder.function, .BNOT), 0)
	opt_test_verify(t, &mod)
}

@(test)
test_opt_cse_respects_dominance_and_math :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	float_type := ir.type_intern(&mod.types, ir.Scalar.F32)
	boolean := ir.type_intern(&mod.types, ir.Scalar.B32)
	entry, builder := opt_test_function(&mod, float_type, {float_type, boolean})
	params := ir.block_get(builder.function, builder.block).params
	value, condition := params[0].value, params[1].value
	first := ir.builder_block(&builder)
	second := ir.builder_block(&builder)
	merge := ir.builder_block(&builder)
	ir.builder_if(&builder, condition, {target = first}, {target = second}, merge)
	ir.builder_position(&builder, first)
	strict := opt_test_emit(&builder, .FMUL, float_type, {value, value})
	builder.math, builder.math_policy = {.Allow_Reassoc}, .Explicit_Flags
	fast := opt_test_emit(&builder, .FMUL, float_type, {value, value})
	sum := opt_test_emit(&builder, .FADD, float_type, {strict, fast})
	ir.builder_terminate(&builder, .YIELD, edges = {{merge, {sum}}})
	ir.builder_position(&builder, second)
	other := opt_test_emit(&builder, .FMUL, float_type, {value, value})
	ir.builder_terminate(&builder, .YIELD, edges = {{merge, {other}}})
	ir.builder_position(&builder, merge)
	output := ir.builder_param(&builder, float_type)
	ir.builder_terminate(&builder, .RETURN, {output})

	testing.expect(t, optimize(&mod, entry, {.CSE}))
	testing.expect_value(t, opt_test_count(builder.function, .FMUL), 3)
	opt_test_verify(t, &mod)
}

@(test)
test_opt_inline_and_global_dce :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	float_type := ir.type_intern(&mod.types, ir.Scalar.F32)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	boolean := ir.type_intern(&mod.types, ir.Scalar.B32)
	dead_global := ir.global_add(&mod, {type = word, binding = ir.Workgroup_Binding{}, access = .Read_Write})
	live_global := ir.global_add(&mod, {type = word, binding = ir.Workgroup_Binding{}, access = .Read_Write})
	dead, dead_body := opt_test_function(&mod, 0)
	interface_test_use(&mod, &dead_body, dead_global, .Workgroup)
	ir.builder_terminate(&dead_body, .RETURN)
	helper, callee := opt_test_function(&mod, float_type, {float_type, boolean})
	param := ir.block_get(callee.function, callee.block).params[0].value
	cond := ir.block_get(callee.function, callee.block).params[1].value
	first := ir.builder_block(&callee)
	second := ir.builder_block(&callee)
	merge := ir.builder_block(&callee)
	ir.builder_if(&callee, cond, {target = first}, {target = second}, merge)
	callee.function.math = {.Allow_Reassoc}
	ir.builder_position(&callee, first)
	left := opt_test_emit(&callee, .FADD, float_type, {param, param})
	ir.builder_terminate(&callee, .YIELD, edges = {{merge, {left}}})
	ir.builder_position(&callee, second)
	callee.math_policy = .Explicit_Strict
	right := opt_test_emit(&callee, .FMUL, float_type, {param, param})
	ir.builder_terminate(&callee, .YIELD, edges = {{merge, {right}}})
	ir.builder_position(&callee, merge)
	selected := ir.builder_param(&callee, float_type)
	ir.builder_terminate(&callee, .RETURN, {selected})
	entry, caller := opt_test_function(&mod, float_type, {float_type, boolean})
	params := ir.block_get(caller.function, caller.block).params
	ptr := interface_test_use(&mod, &caller, live_global, .Workgroup)
	result := opt_test_emit(&caller, .CALL, float_type, {helper, params[0].value, params[1].value})
	ir.builder_emit(&caller, .STORE, 0, {ptr, intern_lane(&mod, word, 42)})
	ir.builder_terminate(&caller, .RETURN, {result})
	caller.function.math = {.No_Inf}
	test_entry(&mod, entry)
	append(&mod.exports, ir.Export{ir.name_intern(&mod, "dead"), dead, 0})
	append(&mod.exports, ir.Export{ir.name_intern(&mod, "live"), live_global, 0})

	opt_test_verify(t, &mod)
	testing.expect(t, optimize(&mod, entry))
	testing.expect_value(t, len(mod.functions), 1)
	testing.expect_value(t, len(mod.globals), 1)
	testing.expect_value(t, len(mod.exports), 1)
	testing.expect_value(t, mod.entry_points[0].function, ir.Func_Id(1))
	testing.expect_value(t, opt_test_count(caller.function, .CALL), 0)
	for inst in caller.function.instructions {
		if inst.op == .FADD {
			testing.expect_value(t, inst.math, ir.Math_Flags{.Allow_Reassoc})
			testing.expect_value(t, inst.math_policy, ir.Math_Policy.Explicit_Flags)
		}
		if inst.op == .FMUL {
			testing.expect_value(t, inst.math, ir.Math_Flags{})
			testing.expect_value(t, inst.math_policy, ir.Math_Policy.Explicit_Flags)
		}
	}
	opt_test_verify(t, &mod)
}

@(test)
test_opt_mem2reg_loop_and_sroa :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	boolean := ir.type_intern(&mod.types, ir.Scalar.B32)
	array := ir.type_intern(&mod.types, ir.Array{word, u64(2)})
	aggregate := ir.type_intern(&mod.types, ir.Struct{identity = {0, 1}, fields = {{type = array}, {type = word}}})
	struct_ref := ir.type_intern(&mod.types, ir.Ref{aggregate, .Thread, .Read_Write})
	array_ref := ir.type_intern(&mod.types, ir.Ref{array, .Thread, .Read_Write})
	word_ref := ir.type_intern(&mod.types, ir.Ref{word, .Thread, .Read_Write})
	entry, builder := opt_test_function(&mod, word, {boolean})
	condition := ir.block_get(builder.function, builder.block).params[0].value
	allocation := opt_test_emit(&builder, .ALLOCA, struct_ref, {aggregate})
	field := opt_test_emit(&builder, .ACCESS, array_ref, {allocation, ir.Literal_Operand(0)})
	slot := opt_test_emit(&builder, .ACCESS, word_ref, {field, ir.Literal_Operand(1)})
	counter := opt_test_emit(&builder, .ALLOCA, word_ref, {word})
	one := intern_lane(&mod, word, 1)
	initial_array := opt_test_emit(&builder, .CONSTRUCT, array, {one, one})
	initial_struct := opt_test_emit(&builder, .CONSTRUCT, aggregate, {initial_array, one})
	ir.builder_emit(&builder, .STORE, 0, {allocation, initial_struct})
	ir.builder_emit(&builder, .STORE, 0, {counter, one})
	header := ir.builder_block(&builder)
	body := ir.builder_block(&builder)
	again := ir.builder_block(&builder)
	finish := ir.builder_block(&builder)
	ir.builder_terminate(&builder, .BR, edges = {{target = header}})
	ir.builder_position(&builder, header)
	ir.builder_loop(&builder, {target = body}, finish, again)
	ir.builder_position(&builder, body)
	updated := opt_test_emit(&builder, .LOAD, word, {slot})
	value := opt_test_emit(&builder, .LOAD, word, {counter})
	sum := opt_test_emit(&builder, .IADD, word, {value, updated})
	ir.builder_emit(&builder, .STORE, 0, {counter, sum})
	ir.builder_if(&builder, condition, {target = again}, {target = finish}, again)
	ir.builder_position(&builder, again)
	ir.builder_terminate(&builder, .BR, edges = {{target = header}})
	ir.builder_position(&builder, finish)
	final := opt_test_emit(&builder, .LOAD, word, {counter})
	ir.builder_terminate(&builder, .RETURN, {final})

	opt_test_verify(t, &mod)
	testing.expect(t, optimize(&mod, entry, {.Mem2Reg, .SROA}))
	for op in ([4]ir.Op{.ALLOCA, .ACCESS, .LOAD, .STORE}) {
		testing.expect_value(t, opt_test_count(builder.function, op), 0)
	}
	testing.expect(t, len(ir.block_get(builder.function, header).params) != 0)
	opt_test_verify(t, &mod)
}

@(test)
test_opt_post_memory_algebra_cse :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	ref := ir.type_intern(&mod.types, ir.Ref{word, .Thread, .Read_Write})
	entry, builder := opt_test_function(&mod, word, {word})
	input := ir.block_get(builder.function, builder.block).params[0].value
	local := opt_test_emit(&builder, .ALLOCA, ref, {word})
	ir.builder_emit(&builder, .STORE, 0, {local, intern_lane(&mod, word, 0)})
	loaded := opt_test_emit(&builder, .LOAD, word, {local})
	shift := opt_test_emit(&builder, .ISHL, word, {input, loaded})
	mask := intern_lane(&mod, word, 15)
	first := opt_test_emit(&builder, .BAND, word, {input, mask})
	second := opt_test_emit(&builder, .BAND, word, {shift, mask})
	sum := opt_test_emit(&builder, .IADD, word, {first, second})
	ir.builder_terminate(&builder, .RETURN, {sum})
	opt_test_verify(t, &mod)
	testing.expect(t, optimize(&mod, entry, {.Local_Memory, .Fold, .Algebra, .CSE, .DCE}))
	testing.expect_value(t, opt_test_count(builder.function, .ISHL), 0)
	testing.expect_value(t, opt_test_count(builder.function, .BAND), 1)
	opt_test_verify(t, &mod)
}

@(test)
test_opt_workgroup_size :: proc(t: ^testing.T) {
	for specialized in ([2]bool{false, true}) {
		mod: ir.Module
		ir.module_init(&mod)
		defer ir.module_destroy(&mod)
		word := ir.type_intern(&mod.types, ir.Scalar.U32)
		vector := ir.type_intern(&mod.types, ir.Vector{word, 3})
		entry, builder := opt_test_function(&mod, word)
		test_entry(&mod, entry)
		mod.entry_points[0].workgroup_size = {u32(8), u32(4), u32(2)}
		if specialized {
			spec := ir.Spec_Const_Id(3)
			ir.global_add(&mod, {type = word, binding = ir.Spec_Const_Binding{spec}, initializer = intern_lane(&mod, word, 2)})
			mod.entry_points[0].workgroup_size[2] = spec
		}
		size := opt_test_emit(&builder, .INPUT, vector, {ir.Context_Kind.Workgroup_Size})
		lanes: [3]ir.Value_Id
		for &lane, index in lanes {
			lane = opt_test_emit(&builder, .EXTRACT, word, {size, ir.Literal_Operand(index)})
		}
		area := opt_test_emit(&builder, .IMUL, word, {lanes[0], lanes[1]})
		total := opt_test_emit(&builder, .IADD, word, {area, lanes[2]})
		ir.builder_terminate(&builder, .RETURN, {total})
		opt_test_verify(t, &mod)
		testing.expect(t, optimize(&mod, entry, {.Fold}))
		testing.expect_value(t, opt_test_count(builder.function, .INPUT), int(specialized))
		testing.expect_value(t, opt_test_count(builder.function, .EXTRACT), 3*int(specialized))
		if !specialized {
			testing.expect_value(t, opt_test_return(builder.function, builder.block), ir.Operand(intern_lane(&mod, word, 34)))
		}
		opt_test_verify(t, &mod)
	}
}

@(test)
test_opt_fold_selection_in_loop :: proc(t: ^testing.T) {
	for condition in 0..<2 {
		mod: ir.Module
		ir.module_init(&mod)
		defer ir.module_destroy(&mod)
		word := ir.type_intern(&mod.types, ir.Scalar.U32)
		boolean := ir.type_intern(&mod.types, ir.Scalar.B32)
		entry, builder := opt_test_function(&mod, word)
		header := ir.builder_block(&builder)
		body := ir.builder_block(&builder)
		left := ir.builder_block(&builder)
		right := ir.builder_block(&builder)
		merge := ir.builder_block(&builder)
		latch := ir.builder_block(&builder)
		exit := ir.builder_block(&builder)
		ir.builder_terminate(&builder, .BR, edges = {{target = header}})
		ir.builder_position(&builder, header)
		ir.builder_loop(&builder, {body, {intern_lane(&mod, word, u64(condition))}}, exit, latch)
		ir.builder_position(&builder, body)
		input := ir.builder_param(&builder, word)
		one := intern_lane(&mod, word, 1)
		two := intern_lane(&mod, word, 2)
		test := opt_test_emit(&builder, .IEQ, boolean, {word, input, one})
		ir.builder_if(&builder, test, {left, {one}}, {right, {two}}, merge)
		for arm in ([2]ir.Block_Id{left, right}) {
			ir.builder_position(&builder, arm)
			value := ir.builder_param(&builder, word)
			ir.builder_terminate(&builder, .YIELD, edges = {{merge, {value}}})
		}
		ir.builder_position(&builder, merge)
		result := ir.builder_param(&builder, word)
		ir.builder_terminate(&builder, .BREAK, edges = {{exit, {result}}})
		ir.builder_position(&builder, latch)
		ir.builder_terminate(&builder, .BR, edges = {{target = header}})
		ir.builder_position(&builder, exit)
		output := ir.builder_param(&builder, word)
		ir.builder_terminate(&builder, .RETURN, {output})
		opt_test_verify(t, &mod)
		testing.expect(t, optimize(&mod, entry, {.Fold, .DCE}))
		testing.expect_value(t, len(builder.function.blocks), 7)
		testing.expect_value(t, opt_test_count(builder.function, .IF), 0)
		testing.expect_value(t, opt_test_count(builder.function, .YIELD), 0)
		branch := ir.block_get(builder.function, body)
		testing.expect_value(t, ir.inst_get(builder.function, branch.terminator).op, ir.Op.BR)
		testing.expect_value(t, len(branch.edges[0].arguments), 0)
		loop := ir.block_get(builder.function, header).region
		testing.expect_value(t, opt_test_return(builder.function, loop.merge), ir.Operand(one if condition == 1 else two))
		opt_test_verify(t, &mod)
	}
}

@(test)
test_opt_loop_invariants :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	boolean := ir.type_intern(&mod.types, ir.Scalar.B32)
	entry, builder := opt_test_function(&mod, word, {word})
	function := builder.function
	limit := ir.block_get(function, builder.block).params[0].value
	buffer := ir.global_add(&mod, {type = word, binding = ir.Workgroup_Binding{}, access = .Read_Write})
	ptr := interface_test_use(&mod, &builder, buffer, .Workgroup)
	zero := intern_lane(&mod, word, 0)
	one := intern_lane(&mod, word, 1)
	header := ir.builder_block(&builder)
	head := ir.builder_block(&builder)
	body := ir.builder_block(&builder)
	leave := ir.builder_block(&builder)
	latch := ir.builder_block(&builder)
	exit := ir.builder_block(&builder)
	ir.builder_terminate(&builder, .BR, edges = {{header, {zero}}})
	ir.builder_position(&builder, header)
	counter := ir.builder_param(&builder, word)
	ir.builder_loop(&builder, {target = head}, exit, latch)
	ir.builder_position(&builder, head)
	condition := opt_test_emit(&builder, .IEQ, boolean, {word, counter, zero})
	ir.builder_if(&builder, condition, {target = body}, {target = leave}, body)
	ir.builder_position(&builder, leave)
	ir.builder_terminate(&builder, .BREAK, edges = {{target = exit}})
	ir.builder_position(&builder, body)
	sum := opt_test_emit(&builder, .IADD, word, {limit, one})
	product := opt_test_emit(&builder, .IMUL, word, {sum, limit})
	next := opt_test_emit(&builder, .IADD, word, {counter, one})
	quotient := opt_test_emit(&builder, .UDIV, word, {product, limit})
	elected := opt_test_emit(&builder, .SIMDELECT, boolean, nil)
	ir.builder_emit(&builder, .STORE, 0, {ptr, quotient})
	ir.builder_terminate(&builder, .CONTINUE, edges = {{target = latch}})
	ir.builder_position(&builder, latch)
	ir.builder_terminate(&builder, .BR, edges = {{header, {next}}})
	ir.builder_position(&builder, exit)
	ir.builder_terminate(&builder, .RETURN, {counter})

	opt_test_verify(t, &mod)
	testing.expect(t, optimize(&mod, entry, {.Fold, .LICM}))
	testing.expect_value(t, opt_test_count(function, .IF), 1)
	for value in ([2]ir.Value_Id{sum, product}) {
		testing.expect_value(t, ir.value_get(function, value).block, function.entry)
	}
	for value in ([3]ir.Value_Id{next, quotient, elected}) {
		testing.expect_value(t, ir.value_get(function, value).block, body)
	}
	instructions := ir.block_get(function, body).instructions
	testing.expect_value(t, ir.inst_get(function, instructions[len(instructions)-2]).op, ir.Op.STORE)
	opt_test_verify(t, &mod)
}

@(test)
test_opt_local_memory_respects_escaping_refs :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	ref := ir.type_intern(&mod.types, ir.Ref{word, .Thread, .Read_Write})
	entry, builder := opt_test_function(&mod, word)
	helper, callee := opt_test_function(&mod, 0, {ref})
	param := ir.block_get(callee.function, callee.block).params[0].value
	one := intern_lane(&mod, word, 1)
	two := intern_lane(&mod, word, 2)
	ir.builder_emit(&callee, .STORE, 0, {param, one})
	ir.builder_terminate(&callee, .RETURN)
	local := opt_test_emit(&builder, .ALLOCA, ref, {word})
	escaping := opt_test_emit(&builder, .ALLOCA, ref, {word})
	ir.builder_emit(&builder, .STORE, 0, {local, one})
	ir.builder_emit(&builder, .STORE, 0, {local, two})
	forwarded := opt_test_emit(&builder, .LOAD, word, {local})
	ir.builder_emit(&builder, .STORE, 0, {escaping, two})
	ir.builder_emit(&builder, .CALL, 0, {helper, escaping})
	loaded := opt_test_emit(&builder, .LOAD, word, {escaping})
	sum := opt_test_emit(&builder, .IADD, word, {forwarded, loaded})
	ir.builder_terminate(&builder, .RETURN, {sum})

	opt_test_verify(t, &mod)
	testing.expect(t, optimize(&mod, entry, {.Local_Memory}))
	testing.expect_value(t, opt_test_count(builder.function, .LOAD), 1)
	testing.expect_value(t, opt_test_count(builder.function, .STORE), 1)
	opt_test_verify(t, &mod)
	testing.expect(t, optimize(&mod, entry, {.Inline, .Mem2Reg, .Fold, .DCE}))
	testing.expect_value(t, opt_test_return(builder.function, builder.block), ir.Operand(intern_lane(&mod, word, 3)))
	opt_test_verify(t, &mod)
}

// Regression (gemm_q6_k/q8_0/bf16): SPIR-V rejects a pointer argument to
// OpFunctionCall that is not a memory object declaration. Passing
// `&carry.q8` is an ACCESS into a struct alloca, so the loop-carrying
// callee must be inlined even though the loop-free structured check and the
// size heuristic would skip it.
@(test)
test_opt_inline_forced_for_access_pointer_argument :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	array := ir.type_intern(&mod.types, ir.Array{word, u64(9)})
	carrier := ir.type_intern(&mod.types, ir.Struct{identity = {0, 7}, fields = {{type = array}, {type = word}}})
	carrier_ref := ir.type_intern(&mod.types, ir.Ref{carrier, .Thread, .Read_Write})
	array_ref := ir.type_intern(&mod.types, ir.Ref{array, .Thread, .Read_Write})
	word_ref := ir.type_intern(&mod.types, ir.Ref{word, .Thread, .Read_Write})
	one := intern_lane(&mod, word, 1)

	// bump(arr: &thread [9]u32, delta): runtime loop over arr[0], in the
	// header/head/work/leave/continue shape the emitter produces.
	callee_id, callee := opt_test_function(&mod, 0, {array_ref, word})
	params := ir.block_get(callee.function, callee.block).params
	arr_param, delta := params[0].value, params[1].value
	entry_block := callee.block
	bool_type := ir.type_intern(&mod.types, ir.Scalar.B32)
	zero := intern_lane(&mod, word, 0)
	header := ir.builder_block(&callee)
	head := ir.builder_block(&callee)
	work := ir.builder_block(&callee)
	leave := ir.builder_block(&callee)
	continue_block := ir.builder_block(&callee)
	merge := ir.builder_block(&callee)
	ir.builder_terminate(&callee, .BR, edges = {{target = header}})
	ir.builder_position(&callee, header)
	ir.builder_loop(&callee, {target = head}, merge, continue_block)
	ir.builder_position(&callee, head)
	cond := opt_test_emit(&callee, .IEQ, bool_type, {word, delta, zero})
	ir.builder_if(&callee, cond, {target = work}, {target = leave}, work)
	ir.builder_position(&callee, leave)
	ir.builder_terminate(&callee, .BR, edges = {{target = merge}})
	ir.builder_position(&callee, work)
	elem := opt_test_emit(&callee, .ACCESS, word_ref, {arr_param, ir.Literal_Operand(0)})
	value := opt_test_emit(&callee, .LOAD, word, {elem})
	sum := opt_test_emit(&callee, .IADD, word, {value, delta})
	ir.builder_emit(&callee, .STORE, 0, {elem, sum})
	ir.builder_terminate(&callee, .BR, edges = {{target = continue_block}})
	ir.builder_position(&callee, continue_block)
	ir.builder_terminate(&callee, .BR, edges = {{target = header}})
	ir.builder_position(&callee, merge)
	ir.builder_terminate(&callee, .RETURN)
	testing.expect_value(t, entry_block, ir.Block_Id(1))

	entry, caller := opt_test_function(&mod, word, {word})
	input := ir.block_get(caller.function, caller.block).params[0].value
	storage := opt_test_emit(&caller, .ALLOCA, carrier_ref, {carrier})
	initial: [10]ir.Operand
	for slot in 0 ..< 9 { initial[slot] = one }
	initial[9] = one
	array_value := opt_test_emit(&caller, .CONSTRUCT, array, initial[:9])
	carrier_value := opt_test_emit(&caller, .CONSTRUCT, carrier, {array_value, one})
	ir.builder_emit(&caller, .STORE, 0, {storage, carrier_value})
	field := opt_test_emit(&caller, .ACCESS, array_ref, {storage, ir.Literal_Operand(0)})
	ir.builder_emit(&caller, .CALL, 0, {callee_id, field, one})
	loaded := opt_test_emit(&caller, .LOAD, word, {opt_test_emit(&caller, .ACCESS, word_ref, {field, ir.Literal_Operand(0)})})
	total := opt_test_emit(&caller, .IADD, word, {loaded, input})
	ir.builder_terminate(&caller, .RETURN, {total})

	opt_test_verify(t, &mod)
	testing.expect_value(t, opt_test_count(caller.function, .CALL), 1)
	testing.expect(t, optimize(&mod, entry, {.Inline}))
	// The ACCESS-pointer call is gone and the callee's loop now lives in the
	// caller; no call passes a sub-pointer any more.
	testing.expect_value(t, opt_test_count(caller.function, .CALL), 0)
	loops := false
	for block in caller.function.blocks { loops = loops || block.region.kind == .Loop }
	testing.expect(t, loops)
	opt_test_verify(t, &mod)
}
