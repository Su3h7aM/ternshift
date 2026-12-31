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
test_opt_pow2_strength_reduction :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	u32_t := ir.type_intern(&mod.types, ir.Scalar.U32)
	i32_t := ir.type_intern(&mod.types, ir.Scalar.I32)
	entry, b := opt_test_function(&mod, u32_t, {u32_t, i32_t})
	params := ir.block_get(b.function, b.block).params
	x, s := params[0].value, params[1].value

	q := opt_test_emit(&b, .UDIV, u32_t, {x, intern_lane(&mod, u32_t, 16)})
	r := opt_test_emit(&b, .UREM, u32_t, {x, intern_lane(&mod, u32_t, 16)})
	m1 := opt_test_emit(&b, .IMUL, u32_t, {x, intern_lane(&mod, u32_t, 8)})
	m2 := opt_test_emit(&b, .IMUL, u32_t, {intern_lane(&mod, u32_t, 4), x})
	q1 := opt_test_emit(&b, .UDIV, u32_t, {x, intern_lane(&mod, u32_t, 1)})
	r1 := opt_test_emit(&b, .UREM, u32_t, {x, intern_lane(&mod, u32_t, 1)})
	// Non-power-of-2 stays UDIV.
	qn := opt_test_emit(&b, .UDIV, u32_t, {x, intern_lane(&mod, u32_t, 3)})
	// Signed positive pow2 reduces; INT_MIN stays IMUL.
	sm := opt_test_emit(&b, .IMUL, i32_t, {s, intern_lane(&mod, i32_t, 8)})
	smin := opt_test_emit(&b, .IMUL, i32_t, {s, intern_lane(&mod, i32_t, 0x80000000)})
	sc := opt_test_emit(&b, .BITCAST, u32_t, {i32_t, opt_test_emit(&b, .IADD, i32_t, {sm, smin})})

	acc := opt_test_emit(&b, .IADD, u32_t, {q, r})
	acc = opt_test_emit(&b, .IADD, u32_t, {acc, m1})
	acc = opt_test_emit(&b, .IADD, u32_t, {acc, m2})
	acc = opt_test_emit(&b, .IADD, u32_t, {acc, q1})
	acc = opt_test_emit(&b, .IADD, u32_t, {acc, r1})
	acc = opt_test_emit(&b, .IADD, u32_t, {acc, qn})
	acc = opt_test_emit(&b, .IADD, u32_t, {acc, sc})
	ir.builder_terminate(&b, .RETURN, {acc})

	opt_test_verify(t, &mod)
	testing.expect(t, optimize(&mod, entry, {.Algebra, .DCE}))
	testing.expect_value(t, opt_test_count(b.function, .UDIV), 1)
	testing.expect_value(t, opt_test_count(b.function, .UREM), 0)
	testing.expect_value(t, opt_test_count(b.function, .USHR), 1)
	testing.expect_value(t, opt_test_count(b.function, .BAND), 1)
	testing.expect_value(t, opt_test_count(b.function, .ISHL), 3)
	testing.expect_value(t, opt_test_count(b.function, .IMUL), 1)
	opt_test_verify(t, &mod)
}

@(test)
test_opt_simplify_trivial_phis :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	boolean := ir.type_intern(&mod.types, ir.Scalar.B32)
	entry, b := opt_test_function(&mod, word, {word, boolean})
	params := ir.block_get(b.function, b.block).params
	x, cond := params[0].value, params[1].value
	header := ir.builder_block(&b)
	body := ir.builder_block(&b)
	then_b := ir.builder_block(&b)
	else_b := ir.builder_block(&b)
	merge := ir.builder_block(&b)
	latch := ir.builder_block(&b)
	exit := ir.builder_block(&b)
	ir.builder_terminate(&b, .BR, edges = {{header, {x, x}}})
	ir.builder_position(&b, header)
	inv := ir.builder_param(&b, word)
	same := ir.builder_param(&b, word)
	ir.builder_loop(&b, {body, {}}, exit, latch)
	ir.builder_position(&b, body)
	ir.builder_if(&b, cond, {then_b, {}}, {else_b, {}}, merge)
	ir.builder_position(&b, then_b)
	ir.builder_terminate(&b, .CONTINUE, edges = {{latch, {}}})
	ir.builder_position(&b, else_b)
	ir.builder_terminate(&b, .BREAK, edges = {{exit, {}}})
	ir.builder_position(&b, merge)
	ir.builder_terminate(&b, .BREAK, edges = {{exit, {}}})
	ir.builder_position(&b, latch)
	ir.builder_terminate(&b, .BR, edges = {{header, {inv, x}}})
	ir.builder_position(&b, exit)
	sum := opt_test_emit(&b, .IADD, word, {inv, same})
	ir.builder_terminate(&b, .RETURN, {sum})

	opt_test_verify(t, &mod)
	testing.expect(t, optimize(&mod, entry, {.DCE}))
	testing.expect_value(t, len(ir.block_get(b.function, header).params), 0)
	opt_test_verify(t, &mod)
}

@(test)
test_opt_ubfe_and_identity_construct :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	u32_t := ir.type_intern(&mod.types, ir.Scalar.U32)
	v2_t := ir.type_intern(&mod.types, ir.Vector{u32_t, 2})
	entry, b := opt_test_function(&mod, v2_t, {u32_t, v2_t})
	params := ir.block_get(b.function, b.block).params
	x, v := params[0].value, params[1].value
	sh := opt_test_emit(&b, .USHR, u32_t, {x, intern_lane(&mod, u32_t, 4)})
	ex := opt_test_emit(&b, .BAND, u32_t, {sh, intern_lane(&mod, u32_t, 15)})
	e0 := opt_test_emit(&b, .EXTRACT, u32_t, {v, ir.Literal_Operand(0)})
	e1 := opt_test_emit(&b, .EXTRACT, u32_t, {v, ir.Literal_Operand(1)})
	re := opt_test_emit(&b, .CONSTRUCT, v2_t, {e0, e1})
	s0 := opt_test_emit(&b, .CONSTRUCT, v2_t, {ex, ex})
	out := opt_test_emit(&b, .IADD, v2_t, {re, s0})
	ir.builder_terminate(&b, .RETURN, {out})

	opt_test_verify(t, &mod)
	testing.expect(t, optimize(&mod, entry, {.Algebra, .DCE}))
	testing.expect_value(t, opt_test_count(b.function, .UBFE), 1)
	testing.expect_value(t, opt_test_count(b.function, .USHR), 0)
	testing.expect_value(t, opt_test_count(b.function, .BAND), 0)
	testing.expect_value(t, opt_test_count(b.function, .EXTRACT), 0)
	testing.expect_value(t, opt_test_count(b.function, .CONSTRUCT), 1)
	opt_test_verify(t, &mod)
}
