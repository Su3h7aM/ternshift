package link

import "core:testing"
import "../ir"

@(private)
opt_test_loop_count :: proc(function: ^ir.Function) -> int {
	count := 0
	for block in function.blocks {
		if block.region.kind == .Loop { count += 1 }
	}
	return count
}

@(private)
build_canonical_loop :: proc(mod: ^ir.Module, b: ^ir.Builder, word, boolean: ir.Type_Id,
                             init_val, bound_val: ir.Operand, step_val: u64,
                             init_acc: ir.Operand, cmp_op: ir.Op = .ULT,
                             with_alloca := false, call_callee: ir.Func_Id = 0,
                             extra_body_insts := 0, extra_exit := false,
                             nested_loop := false) -> ir.Value_Id {
	entry_block := b.block
	header := ir.builder_block(b)
	head := ir.builder_block(b)
	work := ir.builder_block(b)
	leave := ir.builder_block(b)
	cont := ir.builder_block(b)
	merge := ir.builder_block(b)
	one := intern_lane(mod, word, 1)
	step := intern_lane(mod, word, step_val)

	ir.builder_position(b, entry_block)
	ir.builder_terminate(b, .BR, edges = {{header, {init_val, init_acc}}})

	ir.builder_position(b, header)
	iv := ir.builder_param(b, word)
	acc := ir.builder_param(b, word)
	ir.builder_loop(b, {target = head}, merge, cont)

	ir.builder_position(b, head)
	cond := opt_test_emit(b, cmp_op, boolean, {word, iv, bound_val})
	ir.builder_if(b, cond, {target = work}, {target = leave}, work)

	ir.builder_position(b, leave)
	ir.builder_terminate(b, .BREAK, edges = {{target = merge}})

	ir.builder_position(b, work)
	cur_acc := acc
	if with_alloca {
		word_ref := ir.type_intern(&mod.types, ir.Ref{word, .Thread, .Read_Write})
		slot := opt_test_emit(b, .ALLOCA, word_ref, {word})
		ir.builder_emit(b, .STORE, 0, {slot, cur_acc})
		cur_acc = opt_test_emit(b, .LOAD, word, {slot})
	}
	if call_callee != 0 {
		cur_acc = opt_test_emit(b, .CALL, word, {call_callee, cur_acc})
	}
	for _ in 0 ..< extra_body_insts {
		cur_acc = opt_test_emit(b, .IADD, word, {cur_acc, one})
	}
	if extra_exit {
		early_then := ir.builder_block(b)
		early_else := ir.builder_block(b)
		early_merge := ir.builder_block(b)
		early_cond := opt_test_emit(b, .IEQ, boolean, {word, cur_acc, bound_val})
		ir.builder_if(b, early_cond, {target = early_then}, {target = early_else}, early_merge)
		ir.builder_position(b, early_then)
		ir.builder_terminate(b, .BREAK, edges = {{target = merge}})
		ir.builder_position(b, early_else)
		ir.builder_terminate(b, .YIELD, edges = {{target = early_merge}})
		ir.builder_position(b, early_merge)
	}
	if nested_loop {
		inner_header := ir.builder_block(b)
		inner_head := ir.builder_block(b)
		inner_work := ir.builder_block(b)
		inner_leave := ir.builder_block(b)
		inner_cont := ir.builder_block(b)
		inner_merge := ir.builder_block(b)
		ir.builder_terminate(b, .BR, edges = {{inner_header, {intern_lane(mod, word, 0)}}})
		ir.builder_position(b, inner_header)
		j := ir.builder_param(b, word)
		ir.builder_loop(b, {target = inner_head}, inner_merge, inner_cont)
		ir.builder_position(b, inner_head)
		ic := opt_test_emit(b, .ULT, boolean, {word, j, intern_lane(mod, word, 2)})
		ir.builder_if(b, ic, {target = inner_work}, {target = inner_leave}, inner_work)
		ir.builder_position(b, inner_leave)
		ir.builder_terminate(b, .BREAK, edges = {{target = inner_merge}})
		ir.builder_position(b, inner_work)
		ir.builder_terminate(b, .CONTINUE, edges = {{target = inner_cont}})
		ir.builder_position(b, inner_cont)
		nj := opt_test_emit(b, .IADD, word, {j, one})
		ir.builder_terminate(b, .BR, edges = {{inner_header, {nj}}})
		ir.builder_position(b, inner_merge)
	}
	next_acc := opt_test_emit(b, .IADD, word, {cur_acc, iv})
	ir.builder_terminate(b, .CONTINUE, edges = {{target = cont}})

	ir.builder_position(b, cont)
	next_iv := opt_test_emit(b, .IADD, word, {iv, step})
	ir.builder_terminate(b, .BR, edges = {{header, {next_iv, next_acc}}})

	ir.builder_position(b, merge)
	return acc
}

@(test)
test_opt_unroll_canonical_folds_completely :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	boolean := ir.type_intern(&mod.types, ir.Scalar.B32)
	entry, b := opt_test_function(&mod, word, {})
	zero := intern_lane(&mod, word, 0)
	four := intern_lane(&mod, word, 4)

	acc := build_canonical_loop(&mod, &b, word, boolean, zero, four, 1, zero)
	ir.builder_terminate(&b, .RETURN, {acc})

	opt_test_verify(t, &mod)
	testing.expect_value(t, opt_test_loop_count(b.function), 1)
	testing.expect(t, optimize(&mod, entry, {.Unroll, .Fold, .DCE}))
	opt_test_verify(t, &mod)
	testing.expect_value(t, opt_test_loop_count(b.function), 0)
	testing.expect_value(t, opt_test_count(b.function, .IADD), 0)

	// Return operand must fold to 0 + 1 + 2 + 3 = 6.
	ret_found := false
	for blk in b.function.blocks {
		term := ir.inst_get(b.function, blk.terminator)
		if term != nil && term.op == .RETURN {
			args, _ := ir.inst_operands(b.function, term^)
			lanes := opt_literal(&mod, args[0])
			testing.expect(t, len(lanes) == 1 && lanes[0] == 6)
			ret_found = true
		}
	}
	testing.expect(t, ret_found)
}

@(test)
test_opt_unroll_skips_unsafe_and_large_loops :: proc(t: ^testing.T) {
	word_t: ir.Type_Id
	bool_t: ir.Type_Id

	// 1. Dynamic bound
	{
		mod: ir.Module
		ir.module_init(&mod)
		defer ir.module_destroy(&mod)
		word_t = ir.type_intern(&mod.types, ir.Scalar.U32)
		bool_t = ir.type_intern(&mod.types, ir.Scalar.B32)
		entry, b := opt_test_function(&mod, word_t, {word_t})
		bound := ir.block_get(b.function, b.block).params[0].value
		zero := intern_lane(&mod, word_t, 0)
		acc := build_canonical_loop(&mod, &b, word_t, bool_t, zero, bound, 1, zero)
		ir.builder_terminate(&b, .RETURN, {acc})
		opt_test_verify(t, &mod)
		testing.expect(t, optimize(&mod, entry, {.Unroll, .Fold, .DCE}))
		testing.expect_value(t, opt_test_loop_count(b.function), 1)
		opt_test_verify(t, &mod)
	}

	// 2. Trip count > 8
	{
		mod: ir.Module
		ir.module_init(&mod)
		defer ir.module_destroy(&mod)
		word_t = ir.type_intern(&mod.types, ir.Scalar.U32)
		bool_t = ir.type_intern(&mod.types, ir.Scalar.B32)
		entry, b := opt_test_function(&mod, word_t, {})
		zero := intern_lane(&mod, word_t, 0)
		nine := intern_lane(&mod, word_t, 9)
		acc := build_canonical_loop(&mod, &b, word_t, bool_t, zero, nine, 1, zero)
		ir.builder_terminate(&b, .RETURN, {acc})
		opt_test_verify(t, &mod)
		testing.expect(t, optimize(&mod, entry, {.Unroll, .Fold, .DCE}))
		testing.expect_value(t, opt_test_loop_count(b.function), 1)
		opt_test_verify(t, &mod)
	}

	// 3. Extra exit (multiple breaks)
	{
		mod: ir.Module
		ir.module_init(&mod)
		defer ir.module_destroy(&mod)
		word_t = ir.type_intern(&mod.types, ir.Scalar.U32)
		bool_t = ir.type_intern(&mod.types, ir.Scalar.B32)
		entry, b := opt_test_function(&mod, word_t, {})
		zero := intern_lane(&mod, word_t, 0)
		four := intern_lane(&mod, word_t, 4)
		acc := build_canonical_loop(&mod, &b, word_t, bool_t, zero, four, 1, zero, extra_exit = true)
		ir.builder_terminate(&b, .RETURN, {acc})
		opt_test_verify(t, &mod)
		testing.expect(t, optimize(&mod, entry, {.Unroll, .Fold, .DCE}))
		testing.expect_value(t, opt_test_loop_count(b.function), 1)
		opt_test_verify(t, &mod)
	}

	// 4. ALLOCA inside body
	{
		mod: ir.Module
		ir.module_init(&mod)
		defer ir.module_destroy(&mod)
		word_t = ir.type_intern(&mod.types, ir.Scalar.U32)
		bool_t = ir.type_intern(&mod.types, ir.Scalar.B32)
		entry, b := opt_test_function(&mod, word_t, {})
		zero := intern_lane(&mod, word_t, 0)
		four := intern_lane(&mod, word_t, 4)
		acc := build_canonical_loop(&mod, &b, word_t, bool_t, zero, four, 1, zero, with_alloca = true)
		ir.builder_terminate(&b, .RETURN, {acc})
		opt_test_verify(t, &mod)
		testing.expect(t, optimize(&mod, entry, {.Unroll, .Fold, .DCE}))
		testing.expect_value(t, opt_test_loop_count(b.function), 1)
		opt_test_verify(t, &mod)
	}

	// 5. Non-inlined CALL inside body
	{
		mod: ir.Module
		ir.module_init(&mod)
		defer ir.module_destroy(&mod)
		word_t = ir.type_intern(&mod.types, ir.Scalar.U32)
		bool_t = ir.type_intern(&mod.types, ir.Scalar.B32)
		callee_id, cb := opt_test_function(&mod, word_t, {word_t})
		arg := ir.block_get(cb.function, cb.block).params[0].value
		ir.builder_terminate(&cb, .RETURN, {arg})
		entry, b := opt_test_function(&mod, word_t, {})
		zero := intern_lane(&mod, word_t, 0)
		four := intern_lane(&mod, word_t, 4)
		acc := build_canonical_loop(&mod, &b, word_t, bool_t, zero, four, 1, zero, call_callee = callee_id)
		ir.builder_terminate(&b, .RETURN, {acc})
		opt_test_verify(t, &mod)
		testing.expect(t, optimize(&mod, entry, {.Unroll, .Fold, .DCE}))
		testing.expect_value(t, opt_test_loop_count(b.function), 1)
		opt_test_verify(t, &mod)
	}

	// 6. Body too large (> 32 instructions)
	{
		mod: ir.Module
		ir.module_init(&mod)
		defer ir.module_destroy(&mod)
		word_t = ir.type_intern(&mod.types, ir.Scalar.U32)
		bool_t = ir.type_intern(&mod.types, ir.Scalar.B32)
		entry, b := opt_test_function(&mod, word_t, {})
		zero := intern_lane(&mod, word_t, 0)
		four := intern_lane(&mod, word_t, 4)
		acc := build_canonical_loop(&mod, &b, word_t, bool_t, zero, four, 1, zero, extra_body_insts = 32)
		ir.builder_terminate(&b, .RETURN, {acc})
		opt_test_verify(t, &mod)
		testing.expect(t, optimize(&mod, entry, {.Unroll, .Fold, .DCE}))
		testing.expect_value(t, opt_test_loop_count(b.function), 1)
		opt_test_verify(t, &mod)
	}

	// 7. Nested loop — outer stays, inner unrolls only if outer doesn't break it;
	// verify outer loop is NOT unrolled (both would have to unroll in 2 passes;
	// make outer trip=4 with nested loop trip=2 -> after inner unrolls, outer body is small,
	// so use dynamic inner bound or verify nested check directly!).
	{
		mod: ir.Module
		ir.module_init(&mod)
		defer ir.module_destroy(&mod)
		word_t = ir.type_intern(&mod.types, ir.Scalar.U32)
		bool_t = ir.type_intern(&mod.types, ir.Scalar.B32)
		_, b := opt_test_function(&mod, word_t, {})
		zero := intern_lane(&mod, word_t, 0)
		four := intern_lane(&mod, word_t, 4)
		acc := build_canonical_loop(&mod, &b, word_t, bool_t, zero, four, 1, zero, nested_loop = true)
		ir.builder_terminate(&b, .RETURN, {acc})
		opt_test_verify(t, &mod)
		// Calling opt_analyze_unroll directly on the outer header must reject it due to the nested loop.
		arena_cfg := opt_cfg(b.function, context.temp_allocator)
		outer_header := ir.block_get(b.function, b.function.entry).edges[0].target
		_, can_unroll := opt_analyze_unroll(&mod, b.function, arena_cfg, outer_header, context.temp_allocator)
		testing.expect(t, !can_unroll)
		opt_test_verify(t, &mod)
	}
}

@(test)
test_opt_unroll_skips_effectful_head :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	boolean := ir.type_intern(&mod.types, ir.Scalar.B32)
	wg_ref := ir.type_intern(&mod.types, ir.Ref{word, .Workgroup, .Read_Write})
	g := ir.global_add(&mod, {name = ir.name_intern(&mod, "counter"), type = word, binding = ir.Workgroup_Binding{}, access = .Read_Write})

	entry, b := opt_test_function(&mod, word, {})
	zero := intern_lane(&mod, word, 0)
	four := intern_lane(&mod, word, 4)
	acc := build_canonical_loop(&mod, &b, word, boolean, zero, four, 1, zero)
	ir.builder_terminate(&b, .RETURN, {acc})

	// Insert a STORE into the loop head block (the exit-check block).
	header := ir.block_get(b.function, b.function.entry).edges[0].target
	head := ir.block_get(b.function, header).edges[0].target
	head_blk := ir.block_get(b.function, head)
	term := head_blk.terminator
	head_blk.terminator = 0
	hb := ir.Builder{function = b.function, block = head}
	ptr := opt_test_emit(&hb, .GLOBAL, wg_ref, {g})
	store_id := ir.builder_emit(&hb, .STORE, 0, {ptr, zero})
	// Move the two new instructions before the terminator.
	n := len(head_blk.instructions)
	t_inst := head_blk.instructions[n - 3]
	g_inst := head_blk.instructions[n - 2]
	head_blk.instructions[n - 3] = g_inst
	head_blk.instructions[n - 2] = store_id
	head_blk.instructions[n - 1] = t_inst
	head_blk.terminator = term

	opt_test_verify(t, &mod)
	testing.expect(t, optimize(&mod, entry, {.Unroll}))
	testing.expect_value(t, opt_test_loop_count(b.function), 1)
	opt_test_verify(t, &mod)
}
