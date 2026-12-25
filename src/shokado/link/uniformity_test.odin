package link

import "core:strings"
import "core:testing"
import "../ir"

@(private)
uniformity_test_entry :: proc(mod: ^ir.Module, contexts: []ir.Context_Param) -> (ir.Func_Id, ir.Builder) {
	void_ty := ir.type_intern(&mod.types, ir.Void{})
	sig := ir.type_intern(&mod.types, ir.Signature{contexts = contexts, result = void_ty})
	id := ir.function_add(mod, ir.name_intern(mod, "main"), sig, .Specialized)
	fn := ir.function_get(mod, id)
	fn.definition = .Body
	builder := ir.builder_init(fn)
	entry := ir.builder_block(&builder)
	fn.entry = entry
	ir.builder_position(&builder, entry)
	for ctx in contexts {
		ir.builder_param(&builder, ctx.type, ir.context_info(ctx.kind).uniformity)
	}
	append(&mod.entry_points, ir.Entry_Point{
		function = id,
		export_name = ir.name_intern(mod, "main"),
		stage = .Compute,
		workgroup_size = {u32(64), u32(1), u32(1)},
	})
	return id, builder
}

@(test)
test_uniformity_workgroup_uniform_barrier_accepted :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)

	u32_ty := ir.type_intern(&mod.types, ir.Scalar.U32)
	u32x3_ty := ir.type_intern(&mod.types, ir.Vector{u32_ty, 3})
	b32_ty := ir.type_intern(&mod.types, ir.Scalar.B32)
	pc_ref := ir.type_intern(&mod.types, ir.Ref{u32_ty, .Immediate, .Read})
	pc_id := ir.global_add(&mod, ir.Global{
		name = ir.name_intern(&mod, "pc"),
		type = u32_ty,
		binding = ir.Immediate_Binding{offset = 0},
		access = .Read,
	})
	zero := intern_lane(&mod, u32_ty, 0)

	entry, builder := uniformity_test_entry(&mod, {
		{kind = .Workgroup_Id, type = u32x3_ty},
		{kind = .Workgroup_Size, type = u32x3_ty},
	})
	entry_block := builder.block
	wg_id := ir.block_get(builder.function, entry_block).params[0].value
	wg_size := ir.block_get(builder.function, entry_block).params[1].value

	// Combine push constant, Workgroup_Id.x and Workgroup_Size.x -> still .Workgroup.
	pc_ptr := opt_test_emit(&builder, .GLOBAL, pc_ref, {pc_id})
	pc_val := opt_test_emit(&builder, .LOAD, u32_ty, {pc_ptr})
	wg_x := opt_test_emit(&builder, .EXTRACT, u32_ty, {wg_id, ir.Literal_Operand(0)})
	size_x := opt_test_emit(&builder, .EXTRACT, u32_ty, {wg_size, ir.Literal_Operand(0)})
	sum := opt_test_emit(&builder, .IADD, u32_ty, {wg_x, size_x})
	cond := opt_test_emit(&builder, .ILT, b32_ty, {u32_ty, sum, pc_val})
	_ = zero

	then_block := ir.builder_block(&builder)
	else_block := ir.builder_block(&builder)
	merge_block := ir.builder_block(&builder)
	ir.builder_position(&builder, entry_block)
	ir.builder_if(&builder, cond, {target = then_block}, {target = else_block}, merge_block)

	ir.builder_position(&builder, then_block)
	ir.builder_emit(&builder, .BARRIER, 0, {ir.Execution_Scope.Workgroup, ir.Execution_Scope.Workgroup, ir.Memory_Order.Acquire_Release})
	ir.builder_terminate(&builder, .YIELD, edges = {{merge_block, nil}})

	ir.builder_position(&builder, else_block)
	ir.builder_terminate(&builder, .YIELD, edges = {{merge_block, nil}})

	ir.builder_position(&builder, merge_block)
	ir.builder_terminate(&builder, .RETURN)

	result := analyze_function_uniformity(&mod, ir.function_get(&mod, entry))
	defer {
		delete(result.values)
		delete(result.control)
	}
	testing.expect_value(t, result.values[pc_val], ir.Uniformity.Workgroup)
	testing.expect_value(t, result.values[cond], ir.Uniformity.Workgroup)
	testing.expect_value(t, result.control[then_block], ir.Uniformity.Workgroup)

	diags: ir.Diagnostics
	ir.diagnostics_init(&diags)
	defer ir.diagnostics_destroy(&diags)
	testing.expect(t, check_uniformity(&mod, entry, &diags))
	testing.expect_value(t, diags.error_count, 0)
}

@(test)
test_uniformity_thread_divergent_barrier_rejected :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)

	u32_ty := ir.type_intern(&mod.types, ir.Scalar.U32)
	u32x3_ty := ir.type_intern(&mod.types, ir.Vector{u32_ty, 3})
	b32_ty := ir.type_intern(&mod.types, ir.Scalar.B32)
	limit := intern_lane(&mod, u32_ty, 32)

	entry, builder := uniformity_test_entry(&mod, {
		{kind = .Workgroup_Thread_Id, type = u32x3_ty},
	})
	entry_block := builder.block
	local_id := ir.block_get(builder.function, entry_block).params[0].value
	local_x := opt_test_emit(&builder, .EXTRACT, u32_ty, {local_id, ir.Literal_Operand(0)})
	cond := opt_test_emit(&builder, .ULT, b32_ty, {u32_ty, local_x, limit})

	then_block := ir.builder_block(&builder)
	else_block := ir.builder_block(&builder)
	merge_block := ir.builder_block(&builder)
	ir.builder_position(&builder, entry_block)
	ir.builder_if(&builder, cond, {target = then_block}, {target = else_block}, merge_block)

	ir.builder_position(&builder, then_block)
	ir.builder_emit(&builder, .BARRIER, 0, {ir.Execution_Scope.Workgroup, ir.Execution_Scope.Workgroup, ir.Memory_Order.Acquire_Release})
	ir.builder_terminate(&builder, .YIELD, edges = {{merge_block, nil}})

	ir.builder_position(&builder, else_block)
	ir.builder_terminate(&builder, .YIELD, edges = {{merge_block, nil}})

	ir.builder_position(&builder, merge_block)
	ir.builder_terminate(&builder, .RETURN)

	diags: ir.Diagnostics
	ir.diagnostics_init(&diags)
	defer ir.diagnostics_destroy(&diags)
	testing.expect(t, !check_uniformity(&mod, entry, &diags))
	testing.expect_value(t, diags.error_count, 1)
	if len(diags.items) == 1 {
		testing.expect(t, strings.contains(diags.items[0].message, "thread-divergent"))
	}
}

@(test)
test_uniformity_subgroup_vs_thread :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)

	u32_ty := ir.type_intern(&mod.types, ir.Scalar.U32)
	u32x3_ty := ir.type_intern(&mod.types, ir.Vector{u32_ty, 3})
	b32_ty := ir.type_intern(&mod.types, ir.Scalar.B32)
	zero := intern_lane(&mod, u32_ty, 0)

	entry, builder := uniformity_test_entry(&mod, {
		{kind = .Simdgroup_Id, type = u32_ty},
		{kind = .Workgroup_Thread_Id, type = u32x3_ty},
	})
	entry_block := builder.block
	sg_id := ir.block_get(builder.function, entry_block).params[0].value
	local_id := ir.block_get(builder.function, entry_block).params[1].value
	local_x := opt_test_emit(&builder, .EXTRACT, u32_ty, {local_id, ir.Literal_Operand(0)})

	// Subgroup-uniform condition.
	sg_cond := opt_test_emit(&builder, .IEQ, b32_ty, {u32_ty, sg_id, zero})
	// Subgroup reduction (.Reduce == 0) of a thread-varying value -> .Subgroup.
	sg_red := opt_test_emit(&builder, .SIMDIADD, u32_ty, {local_x, ir.Literal_Operand(0)})
	// Subgroup inclusive scan (.Inclusive == 1) -> .Thread.
	sg_scan := opt_test_emit(&builder, .SIMDIADD, u32_ty, {local_x, ir.Literal_Operand(1)})
	// SIMDELECT picks one lane -> .Thread.
	elected := opt_test_emit(&builder, .SIMDELECT, b32_ty, nil)
	// SIMDBROADCASTFIRST -> .Subgroup.
	first := opt_test_emit(&builder, .SIMDBROADCASTFIRST, u32_ty, {local_x})

	sg_then := ir.builder_block(&builder)
	sg_else := ir.builder_block(&builder)
	sg_merge := ir.builder_block(&builder)
	ir.builder_position(&builder, entry_block)
	ir.builder_if(&builder, sg_cond, {target = sg_then}, {target = sg_else}, sg_merge)

	ir.builder_position(&builder, sg_then)
	// A workgroup barrier inside a subgroup-uniform branch is still unsafe
	// because different subgroups in the workgroup may diverge.
	ir.builder_emit(&builder, .BARRIER, 0, {ir.Execution_Scope.Workgroup, ir.Execution_Scope.Workgroup, ir.Memory_Order.Acquire_Release})
	ir.builder_terminate(&builder, .YIELD, edges = {{sg_merge, nil}})

	ir.builder_position(&builder, sg_else)
	ir.builder_terminate(&builder, .YIELD, edges = {{sg_merge, nil}})

	ir.builder_position(&builder, sg_merge)
	ir.builder_terminate(&builder, .RETURN)

	result := analyze_function_uniformity(&mod, ir.function_get(&mod, entry))
	defer {
		delete(result.values)
		delete(result.control)
	}
	testing.expect_value(t, result.values[sg_cond], ir.Uniformity.Subgroup)
	testing.expect_value(t, result.values[sg_red], ir.Uniformity.Subgroup)
	testing.expect_value(t, result.values[sg_scan], ir.Uniformity.Thread)
	testing.expect_value(t, result.values[elected], ir.Uniformity.Thread)
	testing.expect_value(t, result.values[first], ir.Uniformity.Subgroup)
	testing.expect_value(t, result.control[sg_then], ir.Uniformity.Subgroup)
	testing.expect_value(t, result.control[sg_merge], ir.Uniformity.Const)

	diags: ir.Diagnostics
	ir.diagnostics_init(&diags)
	defer ir.diagnostics_destroy(&diags)
	testing.expect(t, !check_uniformity(&mod, entry, &diags))
	testing.expect_value(t, diags.error_count, 1)
	if len(diags.items) == 1 {
		testing.expect(t, strings.contains(diags.items[0].message, "subgroup-divergent"))
	}
}

@(test)
test_uniformity_generalized_ops_and_stages :: proc(t: ^testing.T) {
	// 1. Subgroup shuffle under thread-divergent control flow is rejected.
	{
		mod: ir.Module
		ir.module_init(&mod)
		defer ir.module_destroy(&mod)
		u32_ty := ir.type_intern(&mod.types, ir.Scalar.U32)
		u32x3_ty := ir.type_intern(&mod.types, ir.Vector{u32_ty, 3})
		b32_ty := ir.type_intern(&mod.types, ir.Scalar.B32)
		one := intern_lane(&mod, u32_ty, 1)
		entry, builder := uniformity_test_entry(&mod, {{kind = .Workgroup_Thread_Id, type = u32x3_ty}})
		entry_block := builder.block
		local_id := ir.block_get(builder.function, entry_block).params[0].value
		local_x := opt_test_emit(&builder, .EXTRACT, u32_ty, {local_id, ir.Literal_Operand(0)})
		cond := opt_test_emit(&builder, .ULT, b32_ty, {u32_ty, local_x, one})
		then_b := ir.builder_block(&builder)
		merge_b := ir.builder_block(&builder)
		ir.builder_position(&builder, entry_block)
		ir.builder_if(&builder, cond, {target = then_b}, {target = merge_b}, merge_b)
		ir.builder_position(&builder, then_b)
		opt_test_emit(&builder, .SIMDSHUFFLEXOR, u32_ty, {local_x, one})
		ir.builder_terminate(&builder, .YIELD, edges = {{merge_b, nil}})
		ir.builder_position(&builder, merge_b)
		ir.builder_terminate(&builder, .RETURN)
		diags: ir.Diagnostics
		ir.diagnostics_init(&diags)
		defer ir.diagnostics_destroy(&diags)
		testing.expect(t, !check_uniformity(&mod, entry, &diags))
		testing.expect_value(t, diags.error_count, 1)
		if len(diags.items) == 1 {
			testing.expect(t, strings.contains(diags.items[0].message, "simdshufflexor"))
		}
	}
	// 2. Fragment derivative under thread-divergent control flow is rejected.
	{
		mod: ir.Module
		ir.module_init(&mod)
		defer ir.module_destroy(&mod)
		f32_ty := ir.type_intern(&mod.types, ir.Scalar.F32)
		f32x4_ty := ir.type_intern(&mod.types, ir.Vector{f32_ty, 4})
		b32_ty := ir.type_intern(&mod.types, ir.Scalar.B32)
		void_ty := ir.type_intern(&mod.types, ir.Void{})
		sig := ir.type_intern(&mod.types, ir.Signature{contexts = {{kind = .Frag_Coord, type = f32x4_ty}}, result = void_ty})
		entry := ir.function_add(&mod, ir.name_intern(&mod, "frag"), sig, .Specialized)
		fn := ir.function_get(&mod, entry)
		fn.definition = .Body
		builder := ir.builder_init(fn)
		entry_b := ir.builder_block(&builder)
		coord := ir.builder_param(&builder, f32x4_ty, .Thread)
		x := opt_test_emit(&builder, .EXTRACT, f32_ty, {coord, ir.Literal_Operand(0)})
		zero := intern_lane(&mod, f32_ty, 0)
		cond := opt_test_emit(&builder, .FLT, b32_ty, {f32_ty, x, zero})
		then_b := ir.builder_block(&builder)
		merge_b := ir.builder_block(&builder)
		ir.builder_position(&builder, entry_b)
		ir.builder_if(&builder, cond, {target = then_b}, {target = merge_b}, merge_b)
		ir.builder_position(&builder, then_b)
		opt_test_emit(&builder, .DPDX, f32_ty, {x})
		ir.builder_terminate(&builder, .YIELD, edges = {{merge_b, nil}})
		ir.builder_position(&builder, merge_b)
		ir.builder_terminate(&builder, .RETURN)
		append(&mod.entry_points, ir.Entry_Point{
			function = entry,
			export_name = ir.name_intern(&mod, "frag"),
			stage = .Fragment,
		})
		diags: ir.Diagnostics
		ir.diagnostics_init(&diags)
		defer ir.diagnostics_destroy(&diags)
		testing.expect(t, !check_uniformity(&mod, entry, &diags))
		testing.expect_value(t, diags.error_count, 1)
		if len(diags.items) == 1 {
			testing.expect(t, strings.contains(diags.items[0].message, "dpdx"))
		}
	}
	// 3. Fake `workgroup if <thread-varying>` is rejected even with no barrier inside.
	{
		mod: ir.Module
		ir.module_init(&mod)
		defer ir.module_destroy(&mod)
		u32_ty := ir.type_intern(&mod.types, ir.Scalar.U32)
		u32x3_ty := ir.type_intern(&mod.types, ir.Vector{u32_ty, 3})
		b32_ty := ir.type_intern(&mod.types, ir.Scalar.B32)
		one := intern_lane(&mod, u32_ty, 1)
		entry, builder := uniformity_test_entry(&mod, {{kind = .Workgroup_Thread_Id, type = u32x3_ty}})
		entry_block := builder.block
		local_id := ir.block_get(builder.function, entry_block).params[0].value
		local_x := opt_test_emit(&builder, .EXTRACT, u32_ty, {local_id, ir.Literal_Operand(0)})
		cond := opt_test_emit(&builder, .ULT, b32_ty, {u32_ty, local_x, one})
		then_b := ir.builder_block(&builder)
		merge_b := ir.builder_block(&builder)
		ir.builder_position(&builder, entry_block)
		ir.builder_if(&builder, cond, {target = then_b}, {target = merge_b}, merge_b, .Workgroup)
		ir.builder_position(&builder, then_b)
		ir.builder_terminate(&builder, .YIELD, edges = {{merge_b, nil}})
		ir.builder_position(&builder, merge_b)
		ir.builder_terminate(&builder, .RETURN)
		diags: ir.Diagnostics
		ir.diagnostics_init(&diags)
		defer ir.diagnostics_destroy(&diags)
		testing.expect(t, !check_uniformity(&mod, entry, &diags))
		testing.expect_value(t, diags.error_count, 1)
		if len(diags.items) == 1 {
			testing.expect(t, strings.contains(diags.items[0].message, "thread-divergent"))
		}
	}
}

@(test)
test_uniformity_dispatch_varying_propagates_through_phi_and_call :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)

	u32_ty := ir.type_intern(&mod.types, ir.Scalar.U32)
	u32x3_ty := ir.type_intern(&mod.types, ir.Vector{u32_ty, 3})
	b32_ty := ir.type_intern(&mod.types, ir.Scalar.B32)
	zero := intern_lane(&mod, u32_ty, 0)
	one := intern_lane(&mod, u32_ty, 1)
	two := intern_lane(&mod, u32_ty, 2)

	helper_id, hb := opt_test_function(&mod, b32_ty, {u32_ty})
	hp := ir.block_get(hb.function, hb.block).params[0].value
	hcond := opt_test_emit(&hb, .IEQ, b32_ty, {u32_ty, hp, zero})
	ir.builder_terminate(&hb, .RETURN, {hcond})

	_, b := uniformity_test_entry(&mod, {{kind = .Workgroup_Id, type = u32x3_ty}})
	eb := b.block
	wg_id := ir.block_get(b.function, eb).params[0].value
	wg_x := opt_test_emit(&b, .EXTRACT, u32_ty, {wg_id, ir.Literal_Operand(0)})
	wg_cond := opt_test_emit(&b, .CALL, b32_ty, {helper_id, wg_x})

	tb := ir.builder_block(&b)
	fb := ir.builder_block(&b)
	mb := ir.builder_block(&b)
	ir.builder_position(&b, eb)
	ir.builder_if(&b, wg_cond, {target = tb}, {target = fb}, mb, .Workgroup)
	ir.builder_position(&b, tb)
	ir.builder_terminate(&b, .YIELD, edges = {{mb, {one}}})
	ir.builder_position(&b, fb)
	ir.builder_terminate(&b, .YIELD, edges = {{mb, {two}}})
	ir.builder_position(&b, mb)
	merged := ir.builder_param(&b, u32_ty, .Workgroup)
	ir.builder_terminate(&b, .RETURN)

	arena_cfg := opt_cfg(b.function, context.temp_allocator)
	funcs := [2]ir.Uniformity_Function{
		{function = b.function, blocks = arena_cfg.order[:]},
		{function = hb.function, blocks = {hb.block}},
	}
	writes := ir.uniformity_collect_global_writes(&mod, funcs[:], false, context.temp_allocator)
	hcfg := opt_cfg(hb.function, context.temp_allocator)
	states := [2]ir.Uniformity_State{
		ir.uniformity_state_init(&mod, b.function, opt_uniformity_cfg(arena_cfg), writes, .Compute, true, context.temp_allocator),
		ir.uniformity_state_init(&mod, hb.function, opt_uniformity_cfg(hcfg), writes, .Compute, true, context.temp_allocator),
	}
	ir.uniformity_seed_entry_params(&states[0])
	fidx := make(map[^ir.Function]int, 2, context.temp_allocator)
	fidx[b.function] = 0
	fidx[hb.function] = 1
	returns := [2]ir.Uniformity{}
	returns_dv := [2]bool{}
	has_ret := [2]bool{}
	for changed := true; changed; {
		changed = false
		for i in 0 ..< 2 {
			changed = ir.uniformity_solve(&states[i], fidx, returns[:], returns_dv[:], has_ret[:]) || changed
		}
		changed = ir.uniformity_raise(&states[1].values[hp], ir.uniformity_operand(wg_x, states[0].values)) || changed
		changed = ir.uniformity_raise_dv(&states[1].dispatch_varying[hp], ir.uniformity_operand_dv(wg_x, states[0].dispatch_varying)) || changed
		has_ret[1] = true
		changed = ir.uniformity_raise(&returns[1], ir.uniformity_operand(hcond, states[1].values)) || changed
		changed = ir.uniformity_raise_dv(&returns_dv[1], ir.uniformity_operand_dv(hcond, states[1].dispatch_varying)) || changed
	}
	testing.expect(t, states[1].dispatch_varying[hp])
	testing.expect(t, states[1].dispatch_varying[hcond])
	testing.expect(t, states[0].dispatch_varying[merged])
	_ = merged
}
