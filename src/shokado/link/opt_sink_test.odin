package link

import "core:testing"
import "../ir"

@(test)
test_opt_sink_into_branch_and_chain :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	boolean := ir.type_intern(&mod.types, ir.Scalar.B32)
	entry, builder := opt_test_function(&mod, word, {word})
	entry_block := builder.block
	input := ir.block_get(builder.function, entry_block).params[0].value
	one := intern_lane(&mod, word, 1)
	two := intern_lane(&mod, word, 2)
	three := intern_lane(&mod, word, 3)
	five := intern_lane(&mod, word, 5)
	zero := intern_lane(&mod, word, 0)

	cond := opt_test_emit(&builder, .INE, boolean, {word, input, zero})
	// Chain used only inside then_block -> both sink in topological order.
	chain_a := opt_test_emit(&builder, .IADD, word, {input, one})
	chain_b := opt_test_emit(&builder, .IMUL, word, {chain_a, three})
	// Used in both branches -> stays in entry_block.
	shared := opt_test_emit(&builder, .ISUB, word, {input, two})
	// Used only as an edge argument on then_block -> merge -> sinks into then_block.
	edge_only := opt_test_emit(&builder, .IADD, word, {input, five})

	then_block := ir.builder_block(&builder)
	else_block := ir.builder_block(&builder)
	merge_block := ir.builder_block(&builder)
	ir.builder_position(&builder, merge_block)
	p0 := ir.builder_param(&builder, word)
	p1 := ir.builder_param(&builder, word)
	ir.builder_position(&builder, entry_block)
	ir.builder_if(&builder, cond, {target = then_block}, {target = else_block}, merge_block)

	ir.builder_position(&builder, then_block)
	then_sum := opt_test_emit(&builder, .IADD, word, {chain_b, shared})
	ir.builder_terminate(&builder, .YIELD, edges = {{merge_block, {edge_only, then_sum}}})

	ir.builder_position(&builder, else_block)
	ir.builder_terminate(&builder, .YIELD, edges = {{merge_block, {shared, zero}}})

	ir.builder_position(&builder, merge_block)
	out := opt_test_emit(&builder, .IADD, word, {p0, p1})
	ir.builder_terminate(&builder, .RETURN, {out})

	opt_test_verify(t, &mod)
	testing.expect(t, optimize(&mod, entry, {.Sink}))
	opt_test_verify(t, &mod)

	testing.expect_value(t, ir.value_get(builder.function, chain_a).block, then_block)
	testing.expect_value(t, ir.value_get(builder.function, chain_b).block, then_block)
	testing.expect_value(t, ir.value_get(builder.function, edge_only).block, then_block)
	testing.expect_value(t, ir.value_get(builder.function, shared).block, entry_block)

	// Verify chain_a appears before chain_b in then_block.
	pos_a, pos_b := -1, -1
	for id, idx in ir.block_get(builder.function, then_block).instructions {
		if id == ir.value_get(builder.function, chain_a).inst { pos_a = idx }
		if id == ir.value_get(builder.function, chain_b).inst { pos_b = idx }
	}
	testing.expect(t, pos_a >= 0 && pos_b > pos_a)
}

@(test)
test_opt_sink_respects_loop_depth :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	boolean := ir.type_intern(&mod.types, ir.Scalar.B32)
	entry, builder := opt_test_function(&mod, word, {word})
	entry_block := builder.block
	input := ir.block_get(builder.function, entry_block).params[0].value
	zero := intern_lane(&mod, word, 0)
	one := intern_lane(&mod, word, 1)
	seven := intern_lane(&mod, word, 7)
	eleven := intern_lane(&mod, word, 11)

	// Loop-invariant computed outside the loop: must NOT sink into loop.
	inv := opt_test_emit(&builder, .IMUL, word, {input, seven})

	header := ir.builder_block(&builder)
	head := ir.builder_block(&builder)
	work := ir.builder_block(&builder)
	if_then := ir.builder_block(&builder)
	if_else := ir.builder_block(&builder)
	if_merge := ir.builder_block(&builder)
	leave := ir.builder_block(&builder)
	cont := ir.builder_block(&builder)
	merge := ir.builder_block(&builder)

	ir.builder_position(&builder, header)
	iv := ir.builder_param(&builder, word)
	acc := ir.builder_param(&builder, word)

	ir.builder_position(&builder, entry_block)
	ir.builder_terminate(&builder, .BR, edges = {{header, {zero, zero}}})

	ir.builder_position(&builder, header)
	ir.builder_loop(&builder, {target = head}, merge, cont)

	ir.builder_position(&builder, head)
	loop_cond := opt_test_emit(&builder, .ULT, boolean, {word, iv, input})
	ir.builder_if(&builder, loop_cond, {target = work}, {target = leave}, work)

	ir.builder_position(&builder, leave)
	ir.builder_terminate(&builder, .BR, edges = {{target = merge}})

	ir.builder_position(&builder, work)
	// Same loop depth as if_then -> SHOULD sink into if_then.
	branch_only := opt_test_emit(&builder, .IADD, word, {iv, eleven})
	branch_cond := opt_test_emit(&builder, .INE, boolean, {word, iv, zero})
	ir.builder_if(&builder, branch_cond, {target = if_then}, {target = if_else}, if_merge)

	ir.builder_position(&builder, if_then)
	then_acc := opt_test_emit(&builder, .IADD, word, {branch_only, inv})
	ir.builder_terminate(&builder, .YIELD, edges = {{if_merge, {then_acc}}})

	ir.builder_position(&builder, if_else)
	ir.builder_terminate(&builder, .YIELD, edges = {{if_merge, {acc}}})

	ir.builder_position(&builder, if_merge)
	new_acc := ir.builder_param(&builder, word)
	next_iv := opt_test_emit(&builder, .IADD, word, {iv, one})
	ir.builder_terminate(&builder, .BR, edges = {{target = cont}})

	ir.builder_position(&builder, cont)
	ir.builder_terminate(&builder, .BR, edges = {{header, {next_iv, new_acc}}})

	ir.builder_position(&builder, merge)
	ir.builder_terminate(&builder, .RETURN, {acc})

	opt_test_verify(t, &mod)
	testing.expect(t, optimize(&mod, entry, {.Sink}))
	opt_test_verify(t, &mod)

	testing.expect_value(t, ir.value_get(builder.function, inv).block, entry_block)
	testing.expect_value(t, ir.value_get(builder.function, branch_only).block, if_then)
}

@(test)
test_opt_sink_skips_impure_memory_subgroup_alloca_input :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	boolean := ir.type_intern(&mod.types, ir.Scalar.B32)
	word_ref := ir.type_intern(&mod.types, ir.Ref{word, .Thread, .Read_Write})
	zero := intern_lane(&mod, word, 0)
	one := intern_lane(&mod, word, 1)

	callee_id, callee := opt_test_function(&mod, word, {word})
	callee_arg := ir.block_get(callee.function, callee.block).params[0].value
	ir.builder_terminate(&callee, .RETURN, {callee_arg})

	entry, builder := opt_test_function(&mod, word, {word})
	entry_block := builder.block
	input_param := ir.block_get(builder.function, entry_block).params[0].value
	cond := opt_test_emit(&builder, .INE, boolean, {word, input_param, zero})

	slot := opt_test_emit(&builder, .ALLOCA, word_ref, {word})
	ir.builder_emit(&builder, .STORE, 0, {slot, input_param})
	loaded := opt_test_emit(&builder, .LOAD, word, {slot})
	ctx_val := opt_test_emit(&builder, .INPUT, word, {ir.Context_Kind.Workgroup_Thread_Index})
	elected := opt_test_emit(&builder, .SIMDELECT, boolean, nil)
	called := opt_test_emit(&builder, .CALL, word, {callee_id, input_param})
	pure := opt_test_emit(&builder, .IADD, word, {input_param, one})

	then_block := ir.builder_block(&builder)
	else_block := ir.builder_block(&builder)
	merge_block := ir.builder_block(&builder)
	ir.builder_position(&builder, merge_block)
	res := ir.builder_param(&builder, word)
	ir.builder_position(&builder, entry_block)
	ir.builder_if(&builder, cond, {target = then_block}, {target = else_block}, merge_block)

	ir.builder_position(&builder, then_block)
	s0 := opt_test_emit(&builder, .IADD, word, {loaded, ctx_val})
	s1 := opt_test_emit(&builder, .IADD, word, {called, pure})
	sel := opt_test_emit(&builder, .SELECT, word, {elected, s0, s1})
	ir.builder_terminate(&builder, .YIELD, edges = {{merge_block, {sel}}})

	ir.builder_position(&builder, else_block)
	ir.builder_terminate(&builder, .YIELD, edges = {{merge_block, {zero}}})

	ir.builder_position(&builder, merge_block)
	ir.builder_terminate(&builder, .RETURN, {res})

	opt_test_verify(t, &mod)
	testing.expect(t, optimize(&mod, entry, {.Sink}))
	opt_test_verify(t, &mod)

	testing.expect_value(t, ir.value_get(builder.function, slot).block, entry_block)
	testing.expect_value(t, ir.value_get(builder.function, loaded).block, entry_block)
	testing.expect_value(t, ir.value_get(builder.function, ctx_val).block, entry_block)
	testing.expect_value(t, ir.value_get(builder.function, elected).block, entry_block)
	testing.expect_value(t, ir.value_get(builder.function, called).block, entry_block)
	testing.expect_value(t, ir.value_get(builder.function, pure).block, then_block)
}
