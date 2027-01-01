package spirv

import "core:mem"
import "../ir"

// Structured CFG emission, plus the body ops instructions.odin does not
// lower (CALL, GLOBAL, INPUT, ALLOCA, SLOT). Labels and function ids are
// allocated before any block is emitted so phis and back edges can forward
// reference them; OpPhi incoming-value words are patched after the whole
// function is emitted, because a predecessor may be emitted later.

@(private)
builtin_code :: proc(kind: ir.Context_Kind) -> (u32, bool) {
	#partial switch kind {
	case .Workgroup_Count:
		return 24, true // NumWorkgroups
	case .Workgroup_Size:
		return 25, true // WorkgroupSize
	case .Workgroup_Id:
		return 26, true // WorkgroupId
	case .Workgroup_Thread_Id:
		return 27, true // LocalInvocationId
	case .Dispatch_Thread_Id:
		return 28, true // GlobalInvocationId
	case .Workgroup_Thread_Index:
		return 29, true // LocalInvocationIndex
	case .Simdgroup_Size:
		return 36, true // SubgroupSize
	case .Simdgroup_Count:
		return 38, true // NumSubgroups
	case .Simdgroup_Id:
		return 40, true // SubgroupId
	case .Lane_Id:
		return 41, true // SubgroupLocalInvocationId
	case .Simdgroup_Eq_Mask:
		return 4416, true // SubgroupEqMask
	case .Simdgroup_Ge_Mask:
		return 4417, true // SubgroupGeMask
	case .Simdgroup_Gt_Mask:
		return 4418, true // SubgroupGtMask
	case .Simdgroup_Le_Mask:
		return 4419, true // SubgroupLeMask
	case .Simdgroup_Lt_Mask:
		return 4420, true // SubgroupLtMask
	}
	return 0, false
}

// builtin_var returns, creating on first use, the Input variable for a
// context kind. Creation is lazy so only builtins the entry point actually
// uses appear in the module and in OpEntryPoint's interface list.
@(private)
builtin_var :: proc(ctx: ^Emit_Context, builtins: ^map[ir.Context_Kind]u32,
					kind: ir.Context_Kind, type: ir.Type_Id) -> u32 {
	if kind > max(ir.Context_Kind) { return 0 }
	if variable, ok := builtins^[kind]; ok { return variable }
	code, known := builtin_code(kind)
	if !known { return 0 }
	#partial switch kind {
	case .Simdgroup_Size, .Simdgroup_Count, .Simdgroup_Id, .Lane_Id:
		require_capability(ctx.writer, 61) // GroupNonUniform
	case .Simdgroup_Eq_Mask, .Simdgroup_Ge_Mask, .Simdgroup_Gt_Mask, .Simdgroup_Le_Mask, .Simdgroup_Lt_Mask:
		require_capability(ctx.writer, 64) // GroupNonUniformBallot
	}
	pointee := emit_type(ctx.writer, &ctx.module.types, type)
	if pointee == 0 { return 0 }
	pointer := emit_pointer(ctx.writer, 1, pointee)
	id := alloc_id(ctx.writer)
	emit_op(&ctx.writer.types_consts_globals, 59, pointer, id, 1)
	decorate(ctx.writer, id, .BuiltIn, code)
	builtins^[kind] = id
	return id
}

// workgroup_size_value materializes WorkgroupSize as a constant composite
// of the entry point's local size. SPIR-V requires that builtin to be a
// constant, so it cannot be an Input OpVariable like the other builtins.
// A spec-constant dimension makes it an OpSpecConstantComposite.
@(private)
workgroup_size_value :: proc(ctx: ^Emit_Context, type: ir.Type_Id) -> u32 {
	vector, is_vector := ir.type_get(&ctx.module.types, type).(ir.Vector)
	if !is_vector || vector.lanes != 3 { return 0 }
	if scalar, is_scalar := ir.type_get(&ctx.module.types, vector.element).(ir.Scalar); !is_scalar || scalar != .U32 { return 0 }
	result_type := emit_type(ctx.writer, &ctx.module.types, type)
	if result_type == 0 { return 0 }
	parts: [3]u32
	any_spec := false
	for dim, index in ctx.local_size {
		switch value in dim {
		case u32:
			parts[index] = emit_constant(ctx.writer, .U32, u64(value))
		case ir.Spec_Const_Id:
			any_spec = true
			id := ctx.spec_ids[value]
			if id == 0 {
				id = emit_constant(ctx.writer, .U32, 0, u32(value))
				if id != 0 && ctx.spec_ids != nil { ctx.spec_ids[value] = id }
			}
			parts[index] = id
		case ir.Const_Id, nil:
			return 0
		}
		if parts[index] == 0 { return 0 }
	}
	if any_spec {
		id, _ := declare(ctx.writer, 51, result_type, 0, ..parts[:])
		return id
	}
	return emit_composite(ctx.writer, result_type, ..parts[:])
}

// builtin_value returns the SPIR-V id of a context builtin's value in the
// current function: a load from its Input variable, or the constant for
// WorkgroupSize (which is not added to the entry interface list).
@(private)
builtin_value :: proc(ctx: ^Emit_Context, builtins: ^map[ir.Context_Kind]u32,
					kind: ir.Context_Kind, type: ir.Type_Id) -> u32 {
	if kind == .Workgroup_Size { return workgroup_size_value(ctx, type) }
	variable := builtin_var(ctx, builtins, kind, type)
	if variable == 0 { return 0 }
	result_type := emit_type(ctx.writer, &ctx.module.types, type)
	if result_type == 0 { return 0 }
	id := alloc_id(ctx.writer)
	emit_op(&ctx.writer.functions, 61, result_type, id, variable)
	return id
}

// value_used reports whether a value is referenced by any instruction
// operand (including terminators) or edge argument in the function.
// Entry context parameters for unused struct fields have no users, so
// their builtins (e.g. the SimdGroup masks) need not be emitted at all.
// With include_calls=false, CALL/CALL_CONST operands do not count;
// live_mask handles those transitively through callee masks instead,
// so a param forwarded only into dead callee slots stays dead.
@(private)
value_used_calls :: proc(function: ^ir.Function, value: ir.Value_Id, include_calls: bool) -> bool {
	for inst in function.instructions {
		if inst.tombstone { continue }
		if !include_calls && (inst.op == .CALL || inst.op == .CALL_CONST) { continue }
		operands, operands_ok := ir.inst_operands(function, inst)
		if !operands_ok { continue }
		for operand in operands {
			if used, is_value := operand.(ir.Value_Id); is_value && used == value { return true }
		}
	}
	for block in function.blocks {
		for edge in block.edges {
			for argument in edge.arguments {
				if used, is_value := argument.(ir.Value_Id); is_value && used == value { return true }
			}
		}
	}
	return false
}

@(private)
value_used :: proc(function: ^ir.Function, value: ir.Value_Id) -> bool {
	return value_used_calls(function, value, true)
}

@(private)
call_target :: proc(inst: ir.Inst, operands: []ir.Operand) -> (ir.Func_Id, []ir.Operand) {
	if inst.op == .CALL && len(operands) != 0 {
		id, _ := operands[0].(ir.Func_Id)
		return id, operands[1:]
	}
	if inst.op == .CALL_CONST {
		if template, ok := inst.template.?; ok { return template.callee, operands }
	}
	return 0, nil
}

// live_mask computes, for one function, which entry-block params
// (regular params first, then contexts) are used, transitively through
// calls: a context param forwarded to a callee is live only in the
// slots the callee keeps live. ok is false on failure (bad signature,
// param count mismatch, or a computing cycle); with pruning disabled
// it returns (nil, true). Results are cached on the writer arena.
// A zero-param function legitimately yields an empty mask, which
// compares equal to nil, hence the explicit ok flag.
@(private)
live_mask :: proc(ctx: ^Emit_Context, function: ^ir.Function) -> ([]bool, bool) {
	if !ctx.prune_contexts { return nil, true }
	if mask, found := ctx.live_contexts[function]; found { return mask, true }
	if ctx.computing[function] { return nil, false }
	if ctx.computing == nil { ctx.computing = make(map[^ir.Function]bool, 16, ctx.writer.allocator) }
	signature, is_signature := ir.type_get(&ctx.module.types, function.signature).(ir.Signature)
	if !is_signature { return nil, false }
	entry_block := ir.block_get(function, function.entry)
	if entry_block == nil { return nil, false }
	count := len(signature.params) + len(signature.contexts)
	if len(entry_block.params) != count { return nil, false }
	mask := make([]bool, count, ctx.writer.allocator)
	ctx.computing[function] = true
	defer delete_key(&ctx.computing, function)
	{
		// One scan collects every value used outside calls (matching
		// value_used_calls(..., false)), instead of rescanning per param.
		used := make([]bool, len(function.values) + 1, ctx.writer.allocator)
		for inst in function.instructions {
			if inst.tombstone { continue }
			if inst.op == .CALL || inst.op == .CALL_CONST { continue }
			operands, operands_ok := ir.inst_operands(function, inst)
			if !operands_ok { continue }
			for operand in operands {
				if used_value, is_value := operand.(ir.Value_Id); is_value && int(used_value) < len(used) { used[used_value] = true }
			}
		}
		for block in function.blocks {
			for edge in block.edges {
				for argument in edge.arguments {
					if used_value, is_value := argument.(ir.Value_Id); is_value && int(used_value) < len(used) { used[used_value] = true }
				}
			}
		}
		for param, index in entry_block.params {
			if int(param.value) < len(used) && used[param.value] { mask[index] = true }
		}
	}
	// Forwarding through calls (and call-like ops whose argument list is
	// params+contexts): argument i keeps param slot i alive only when
	// the callee's own mask keeps it.
	for inst in function.instructions {
		if inst.tombstone { continue }
		operands, operands_ok := ir.inst_operands(function, inst)
		if !operands_ok { continue }
		callee, arguments := call_target(inst, operands)
		if callee == 0 { continue }
		target := ir.function_get(ctx.module, callee)
		if target == nil || target.definition != .Body { continue }
		callee_mask, callee_ok := live_mask(ctx, target)
		if !callee_ok { return nil, false }
		for argument, argument_index in arguments {
			if argument_index >= len(callee_mask) || !callee_mask[argument_index] { continue }
			if value, is_value := argument.(ir.Value_Id); is_value {
				for param, param_index in entry_block.params {
					if param.value == value { mask[param_index] = true }
				}
			}
		}
	}
	ctx.live_contexts[function] = mask
	return mask, true
}

// func_signature returns the signature with dead params/contexts removed
// per live_mask. With pruning disabled it returns signature unchanged.
@(private)
func_signature :: proc(ctx: ^Emit_Context, function: ^ir.Function, signature: ir.Signature) -> ir.Signature {
	if !ctx.prune_contexts { return signature }
	mask, mask_ok := live_mask(ctx, function)
	if !mask_ok { return {} }
	params := make([dynamic]ir.Type_Id, 0, len(signature.params), ctx.writer.allocator)
	for type, index in signature.params { if mask[index] { append(&params, type) } }
	contexts := make([dynamic]ir.Context_Param, 0, len(signature.contexts), ctx.writer.allocator)
	for param, index in signature.contexts { if mask[len(signature.params) + index] { append(&contexts, param) } }
	return {params = params[:], contexts = contexts[:], result = signature.result}
}

call_live_args :: proc(ctx: ^Emit_Context, callee: ir.Func_Id) -> (live: []bool, live_ok: bool) {
	if !ctx.prune_contexts { return nil, true }
	target := ir.function_get(ctx.module, callee)
	if target == nil { return nil, false }
	return live_mask(ctx, target)
}

@(private)
emit_call :: proc(ctx: ^Emit_Context, funcs: map[ir.Func_Id]u32,
				  inst: ir.Inst, operands: []ir.Operand) -> bool {
	callee, arguments := call_target(inst, operands)
	target_id := funcs[callee]
	if target_id == 0 { return false }
	result_type := emit_type(ctx.writer, &ctx.module.types, inst.type)
	if result_type == 0 {
		target := ir.function_get(ctx.module, callee)
		if target == nil { return false }
		signature, ok := ir.type_get(&ctx.module.types, target.signature).(ir.Signature)
		if !ok { return false }
		result_type = emit_type(ctx.writer, &ctx.module.types, signature.result)
		if result_type == 0 { return false }
	}
	words := make([dynamic]u32, ctx.writer.allocator)
	defer delete(words)
	append(&words, result_type, alloc_id(ctx.writer), target_id)
	live_args, live_ok := call_live_args(ctx, callee)
	if !live_ok { return false }
	for argument, argument_index in arguments {
		if live_args != nil && (argument_index >= len(live_args) || !live_args[argument_index]) { continue }
		value := operand_id(ctx, argument)
		if value == 0 { return false }
		if ref, is_ref := ir.type_get(&ctx.module.types, operand_ir_type(ctx, argument)).(ir.Ref); is_ref && ref.space == .Storage {
			require_extension(ctx.writer, "SPV_KHR_variable_pointers")
			require_capability(ctx.writer, 4441) // VariablePointersStorageBuffer
		}
		append(&words, value)
	}
	if !emit_op_words(&ctx.writer.functions, 57, words[:]) {
		ctx.writer.overflow = true
		return false
	}
	if inst.result != 0 { ctx.values[inst.result] = words[1] }
	return true
}


@(private)
emit_push_access :: proc(ctx: ^Emit_Context, inst: ir.Inst, operands: []ir.Operand) -> (bool, bool) {
	if len(operands) != 2 || inst.result == 0 { return false, false }
	base_value, is_value := operands[0].(ir.Value_Id)
	if !is_value { return false, false }
	base_inst := ir.inst_get(ctx.function, ir.value_get(ctx.function, base_value).inst)
	if base_inst == nil || base_inst.op != .GLOBAL { return false, false }
	base_operands, operands_ok := ir.inst_operands(ctx.function, base_inst^)
	if !operands_ok || len(base_operands) != 1 { return false, false }
	global, is_global := base_operands[0].(ir.Global_Id)
	if !is_global { return false, false }
	global_data, global_ok := ir.global_get(ctx.module, global)
	if !global_ok { return false, false }
	if _, is_immediate := global_data.binding.(ir.Immediate_Binding); !is_immediate { return false, false }
	original, literal_ok := literal_word(ctx, operands[1])
	if !literal_ok { return false, true }
	key := push_remap_key(ctx.writer, global, u32(original))
	remapped, found := ctx.writer.declarations[key]
	if !found { return false, true }
	result_type := emit_type(ctx.writer, &ctx.module.types, inst.type)
	base_id := operand_id(ctx, operands[0])
	if result_type == 0 || base_id == 0 { return false, true }
	id := alloc_id(ctx.writer)
	index_id := emit_constant(ctx.writer, .U32, u64(remapped))
	if index_id == 0 { return false, true }
	emit_op_typed(&ctx.writer.functions, 65, []u32{result_type, id, base_id}, []u32{index_id})
	ctx.values[inst.result] = id
	return true, true
}

@(private)
Value_Use :: struct {
	inst_id:  ir.Inst_Id,
	op_index: int,
}

@(private)
Function_Uses :: struct {
	uses:     [][dynamic]Value_Use,
	edge_use: []bool,
}

@(private)
build_function_uses :: proc(function: ^ir.Function, allocator: mem.Allocator) -> Function_Uses {
	count := len(function.values) + 1
	uses := make([][dynamic]Value_Use, count, allocator)
	for index in 0..<count { uses[index].allocator = allocator }
	edge_use := make([]bool, count, allocator)
	for inst, inst_index in function.instructions {
		if inst.tombstone { continue }
		operands, operands_ok := ir.inst_operands(function, inst)
		if !operands_ok { continue }
		inst_id := ir.Inst_Id(inst_index + 1)
		for operand, op_index in operands {
			if used, is_value := operand.(ir.Value_Id); is_value && int(used) < count {
				append(&uses[int(used)], Value_Use{inst_id = inst_id, op_index = op_index})
			}
		}
	}
	for block in function.blocks {
		for edge in block.edges {
			for argument in edge.arguments {
				if used, is_value := argument.(ir.Value_Id); is_value && int(used) < count {
					edge_use[int(used)] = true
				}
			}
		}
	}
	return {uses = uses, edge_use = edge_use}
}

@(private)
get_function_uses :: proc(ctx: ^Emit_Context, function: ^ir.Function) -> ^Function_Uses {
	if ctx.func_uses != nil {
		if existing, found := &ctx.func_uses[function]; found { return existing }
		ctx.func_uses[function] = build_function_uses(function, ctx.writer.allocator)
		return &ctx.func_uses[function]
	}
	return nil
}

@(private)
is_wrapped_global_def :: proc(ctx: ^Emit_Context, function: ^ir.Function, value: ir.Value_Id) -> (u32, bool) {
	if function == nil || value == 0 { return 0, false }
	def := ir.inst_get(function, ir.value_get(function, value).inst)
	if def == nil || def.op != .GLOBAL { return 0, false }
	ops, ok := ir.inst_operands(function, def^)
	if !ok || len(ops) != 1 { return 0, false }
	global, is_global := ops[0].(ir.Global_Id)
	if !is_global || !ctx.wrapped_globals[global] { return 0, false }
	wrap_pointee := ctx.wrapped_pointees[global]
	if wrap_pointee == 0 { return 0, false }
	global_data, global_ok := ir.global_get(ctx.module, global)
	if !global_ok { return 0, false }
	ref, is_ref := ir.type_get(&ctx.module.types, def.type).(ir.Ref)
	if !is_ref || ref.target != global_data.type { return 0, false }
	return wrap_pointee, true
}

@(private)
Param_Promo_State :: struct {
	eligible:     bool,
	wrap_pointee: u32,
}

@(private)
merge_promo_pointee :: proc(state: ^Param_Promo_State, wrap_pointee: u32) -> bool {
	if !state.eligible { return false }
	if state.wrap_pointee == 0 {
		state.wrap_pointee = wrap_pointee
		return true
	}
	if state.wrap_pointee != wrap_pointee {
		state.eligible = false
		state.wrap_pointee = 0
		return true
	}
	return false
}

// compute_promoted_params finds non-entry callee parameters of non-struct
// .Storage Ref type that only ever receive wrapped .GLOBAL pointers (or
// forwarded promoted parameters) of the same Block wrapper struct type, and
// whose body only uses them as .ACCESS bases or forwards them to other
// eligible parameters. Those parameters can be emitted as pointers to the
// 1-field Block wrapper struct directly, eliminating unwrap OpAccessChains.
@(private)
compute_promoted_params :: proc(ctx: ^Emit_Context, queue: []ir.Func_Id, entry: ir.Func_Id) {
	if len(ctx.wrapped_pointees) == 0 || ctx.promoted_params == nil { return }
	states := make(map[^ir.Function][]Param_Promo_State, len(queue), context.temp_allocator)
	param_of_value := make(map[^ir.Function]map[ir.Value_Id]int, len(queue), context.temp_allocator)

	for fid in queue {
		if fid == entry { continue }
		function := ir.function_get(ctx.module, fid)
		if function == nil || function.definition != .Body { continue }
		signature, is_sig := ir.type_get(&ctx.module.types, function.signature).(ir.Signature)
		if !is_sig { continue }
		entry_block := ir.block_get(function, function.entry)
		if entry_block == nil || len(entry_block.params) != len(signature.params) + len(signature.contexts) { continue }
		mask, mask_ok := live_mask(ctx, function)
		if !mask_ok { continue }
		uses := get_function_uses(ctx, function)
		if uses == nil {
			local := build_function_uses(function, ctx.writer.allocator)
			uses = &local
		}
		pstates := make([]Param_Promo_State, len(signature.params), context.temp_allocator)
		pmap := make(map[ir.Value_Id]int, len(signature.params), context.temp_allocator)
		for param_type, index in signature.params {
			val := entry_block.params[index].value
			pmap[val] = index
			if ctx.prune_contexts && (index >= len(mask) || !mask[index]) { continue }
			ref, is_ref := ir.type_get(&ctx.module.types, param_type).(ir.Ref)
			if !is_ref || ref.space != .Storage { continue }
			if _, is_struct := ir.type_get(&ctx.module.types, ref.target).(ir.Struct); is_struct { continue }
			if int(val) >= len(uses.uses) || uses.edge_use[int(val)] { continue }
			ok := true
			for use in uses.uses[int(val)] {
				uinst := ir.inst_get(function, use.inst_id)
				if uinst == nil || uinst.tombstone { continue }
				uops, uops_ok := ir.inst_operands(function, uinst^)
				if !uops_ok { ok = false; break }
				if callee_id, _ := call_target(uinst^, uops); callee_id != 0 {
					arg_index := use.op_index - 1 if uinst.op == .CALL else use.op_index
					if arg_index < 0 { ok = false; break }
					callee_live, callee_live_ok := call_live_args(ctx, callee_id)
					if !callee_live_ok { ok = false; break }
					if callee_live != nil && (arg_index >= len(callee_live) || !callee_live[arg_index]) { continue }
					if callee_id == entry { ok = false; break }
					callee_fn := ir.function_get(ctx.module, callee_id)
					if callee_fn == nil { ok = false; break }
					csig, csig_ok := ir.type_get(&ctx.module.types, callee_fn.signature).(ir.Signature)
					if !csig_ok || arg_index >= len(csig.params) { ok = false; break }
					cref, cref_ok := ir.type_get(&ctx.module.types, csig.params[arg_index]).(ir.Ref)
					if !cref_ok || cref.space != .Storage { ok = false; break }
					if _, cis_struct := ir.type_get(&ctx.module.types, cref.target).(ir.Struct); cis_struct { ok = false; break }
					continue
				}
				if uinst.op == .ACCESS && use.op_index == 0 { continue }
				ok = false
				break
			}
			pstates[index].eligible = ok
		}
		states[function] = pstates
		param_of_value[function] = pmap
	}

	changed := true
	for changed {
		changed = false
		for caller_id in queue {
			caller := ir.function_get(ctx.module, caller_id)
			if caller == nil || caller.definition != .Body { continue }
			caller_states := states[caller]
			caller_pmap := param_of_value[caller]
			for inst in caller.instructions {
				if inst.tombstone { continue }
				ops, ops_ok := ir.inst_operands(caller, inst)
				if !ops_ok { continue }
				callee_id, args := call_target(inst, ops)
				if callee_id == 0 || callee_id == entry { continue }
				callee := ir.function_get(ctx.module, callee_id)
				callee_states := states[callee]
				if callee_states == nil { continue }
				callee_live, callee_live_ok := call_live_args(ctx, callee_id)
				if !callee_live_ok { continue }
				for arg, arg_index in args {
					if arg_index >= len(callee_states) { break }
					if callee_live != nil && (arg_index >= len(callee_live) || !callee_live[arg_index]) { continue }
					arg_val, is_val := arg.(ir.Value_Id)
					if is_val {
						if wp, is_wrapped := is_wrapped_global_def(ctx, caller, arg_val); is_wrapped {
							if merge_promo_pointee(&callee_states[arg_index], wp) { changed = true }
							continue
						}
						if caller_states != nil && caller_pmap != nil {
							if k, is_param := caller_pmap[arg_val]; is_param && k < len(caller_states) {
								if !caller_states[k].eligible {
									if callee_states[arg_index].eligible {
										callee_states[arg_index].eligible = false
										callee_states[arg_index].wrap_pointee = 0
										changed = true
									}
								} else if !callee_states[arg_index].eligible {
									caller_states[k].eligible = false
									caller_states[k].wrap_pointee = 0
									changed = true
								} else if caller_states[k].wrap_pointee != 0 {
									if merge_promo_pointee(&callee_states[arg_index], caller_states[k].wrap_pointee) {
										changed = true
									}
								}
								continue
							}
						}
					}
					if callee_states[arg_index].eligible {
						callee_states[arg_index].eligible = false
						callee_states[arg_index].wrap_pointee = 0
						changed = true
					}
				}
			}
		}
	}

	// Clear eligible params that never received a concrete wrapper pointee,
	// and propagate backwards to any caller param forwarding into them.
	for _, pstates in states {
		for &st in pstates {
			if st.eligible && st.wrap_pointee == 0 { st.eligible = false }
		}
	}
	changed = true
	for changed {
		changed = false
		for caller_id in queue {
			if caller_id == entry { continue }
			caller := ir.function_get(ctx.module, caller_id)
			caller_states := states[caller]
			caller_pmap := param_of_value[caller]
			if caller_states == nil || caller_pmap == nil { continue }
			for inst in caller.instructions {
				if inst.tombstone { continue }
				ops, ops_ok := ir.inst_operands(caller, inst)
				if !ops_ok { continue }
				callee_id, args := call_target(inst, ops)
				if callee_id == 0 || callee_id == entry { continue }
				callee := ir.function_get(ctx.module, callee_id)
				callee_states := states[callee]
				callee_live, callee_live_ok := call_live_args(ctx, callee_id)
				if !callee_live_ok { continue }
				for arg, arg_index in args {
					if callee_live != nil && (arg_index >= len(callee_live) || !callee_live[arg_index]) { continue }
					arg_val, is_val := arg.(ir.Value_Id)
					if !is_val { continue }
					k, is_param := caller_pmap[arg_val]
					if !is_param || k >= len(caller_states) || !caller_states[k].eligible { continue }
					if callee_states == nil || arg_index >= len(callee_states) ||
					   !callee_states[arg_index].eligible ||
					   callee_states[arg_index].wrap_pointee != caller_states[k].wrap_pointee {
						caller_states[k].eligible = false
						caller_states[k].wrap_pointee = 0
						changed = true
					}
				}
			}
		}
	}

	for function, pstates in states {
		any := false
		for st in pstates { if st.eligible && st.wrap_pointee != 0 { any = true; break } }
		if !any { continue }
		promoted := make([]u32, len(pstates), ctx.writer.allocator)
		for st, index in pstates {
			if st.eligible && st.wrap_pointee != 0 { promoted[index] = st.wrap_pointee }
		}
		ctx.promoted_params[function] = promoted
	}
}

@(private)
can_stay_wrapped :: proc(ctx: ^Emit_Context, value: ir.Value_Id, wrap_pointee: u32) -> bool {
	uses := ctx.uses
	if uses == nil || int(value) >= len(uses.uses) { return false }
	if uses.edge_use[int(value)] { return false }
	for use in uses.uses[int(value)] {
		uinst := ir.inst_get(ctx.function, use.inst_id)
		if uinst == nil || uinst.tombstone { continue }
		uops, ok := ir.inst_operands(ctx.function, uinst^)
		if !ok { return false }
		if callee_id, _ := call_target(uinst^, uops); callee_id != 0 {
			arg_index := use.op_index - 1 if uinst.op == .CALL else use.op_index
			if arg_index < 0 { return false }
			live, live_ok := call_live_args(ctx, callee_id)
			if !live_ok { return false }
			if live != nil && (arg_index >= len(live) || !live[arg_index]) { continue }
			callee := ir.function_get(ctx.module, callee_id)
			promoted := ctx.promoted_params[callee]
			if promoted == nil || arg_index >= len(promoted) || promoted[arg_index] != wrap_pointee { return false }
			continue
		}
		#partial switch uinst.op {
		case .ACCESS, .LOAD:
			if use.op_index != 0 { return false }
		case:
			return false
		}
	}
	return true
}

// value_needs_variable_pointer reports whether a wrapped-resource pointer (or
// any OpAccessChain derived from it) escapes direct memory/atomic/length uses,
// for example into a live function call parameter, phi, select, return, or
// stored pointer value. Only escaping pointers require SPV_KHR_variable_pointers.
@(private)
value_needs_variable_pointer :: proc(ctx: ^Emit_Context, root: ir.Value_Id) -> bool {
	function := ctx.function
	if function == nil || root == 0 { return false }
	uses := ctx.uses
	local_uses: Function_Uses
	if uses == nil {
		local_uses = build_function_uses(function, context.temp_allocator)
		uses = &local_uses
	}
	tracked := make(map[ir.Value_Id]bool, 8, context.temp_allocator)
	worklist := make([dynamic]ir.Value_Id, 0, 8, context.temp_allocator)
	tracked[root] = true
	append(&worklist, root)
	for len(worklist) > 0 {
		current := pop(&worklist)
		if int(current) >= len(uses.uses) { continue }
		if uses.edge_use[int(current)] { return true }
		for use in uses.uses[int(current)] {
			inst := ir.inst_get(function, use.inst_id)
			if inst == nil || inst.tombstone { continue }
			operands, operands_ok := ir.inst_operands(function, inst^)
			if !operands_ok { continue }
			if callee, _ := call_target(inst^, operands); callee != 0 {
				arg_index := use.op_index - 1 if inst.op == .CALL else use.op_index
				live, live_ok := call_live_args(ctx, callee)
				if !live_ok || live == nil || (arg_index >= 0 && arg_index < len(live) && live[arg_index]) {
					return true
				}
				continue
			}
			#partial switch inst.op {
			case .ACCESS:
				if use.op_index != 0 { return true }
				if inst.result != 0 && !tracked[inst.result] {
					tracked[inst.result] = true
					append(&worklist, inst.result)
				}
			case .LOAD, .SLOT, .ATOMICLOAD, .ATOMICSTORE, .ATOMICXCHG, .ATOMICCMPXCHG,
			     .ATOMICIADD, .ATOMICISUB, .ATOMICIMIN, .ATOMICUMIN, .ATOMICIMAX, .ATOMICUMAX,
			     .ATOMICBAND, .ATOMICBOR, .ATOMICBXOR, .ATOMICFADD, .ATOMICFMIN, .ATOMICFMAX:
				if use.op_index != 0 { return true }
			case .STORE:
				if use.op_index != 0 { return true }
			case:
				return true
			}
		}
	}
	return false
}

// emit_global_value returns the SPIR-V id for a .GLOBAL result. A
// wrapped (non-struct) resource is declared as a one-field Block struct,
// so when the IR reference points at the plain global type (e.g. a
// storage array passed to an unpromoted helper parameter) the Block pointer
// is adjusted through field 0; passing it unchanged fails spirv-val. When
// the reference is only used by .ACCESS, whole .LOAD, or promoted callees,
// the OpVariable id is kept as-is and field 0 is folded directly into
// .ACCESS.
@(private)
emit_global_value :: proc(ctx: ^Emit_Context, inst: ir.Inst, global: ir.Global_Id) -> u32 {
	base := ctx.globals[global]
	if !ctx.wrapped_globals[global] { return base }
	wrap_pointee := ctx.wrapped_pointees[global]
	global_data, global_ok := ir.global_get(ctx.module, global)
	if !global_ok { return 0 }
	if global_data.type == inst.type {
		if wrap_pointee != 0 && ctx.wrapped_values != nil { ctx.wrapped_values[inst.result] = wrap_pointee }
		return base
	}
	ref, is_ref := ir.type_get(&ctx.module.types, inst.type).(ir.Ref)
	if !is_ref || ref.target != global_data.type { return base }
	if wrap_pointee != 0 && ctx.wrapped_values != nil && can_stay_wrapped(ctx, inst.result, wrap_pointee) {
		ctx.wrapped_values[inst.result] = wrap_pointee
		return base
	}
	pointer_type := emit_type(ctx.writer, &ctx.module.types, inst.type)
	index_id := emit_constant(ctx.writer, .U32, 0)
	if pointer_type == 0 || index_id == 0 { return 0 }
	// StorageBuffer pointers only require VariablePointersStorageBuffer when
	// the adjusted pointer is actually used as a variable pointer (passed
	// across calls, selected, phi'd, etc.); VariablePointers is reserved for
	// non-Storage spaces such as Workgroup.
	if value_needs_variable_pointer(ctx, inst.result) {
		require_extension(ctx.writer, "SPV_KHR_variable_pointers")
		if ref.space == .Storage {
			require_capability(ctx.writer, 4441) // VariablePointersStorageBuffer
		} else {
			require_capability(ctx.writer, 4442) // VariablePointers
		}
	}
	access_id := alloc_id(ctx.writer)
	emit_op_typed(&ctx.writer.functions, 65, []u32{pointer_type, access_id, base}, []u32{index_id})
	return access_id
}

@(private)
emit_body_instruction :: proc(ctx: ^Emit_Context, funcs: map[ir.Func_Id]u32,
							  builtins: ^map[ir.Context_Kind]u32,
							  inst: ir.Inst, operands: []ir.Operand) -> bool {
	#partial switch inst.op {
	case .ALLOCA:
		return inst.result != 0 && ctx.values[inst.result] != 0
	case .GLOBAL:
		if len(operands) != 1 || inst.result == 0 { return false }
		id, ok := operands[0].(ir.Global_Id)
		if !ok || ctx.globals[id] == 0 { return false }
		ctx.values[inst.result] = emit_global_value(ctx, inst, id)
		return ctx.values[inst.result] != 0
	case .INPUT:
		if len(operands) != 1 || inst.result == 0 { return false }
		kind, ok := operands[0].(ir.Context_Kind)
		if !ok { return false }
		value := builtin_value(ctx, builtins, kind, inst.type)
		if value == 0 { return false }
		ctx.values[inst.result] = value
		return true
	case .SLOT:
		if len(operands) != 1 || inst.result == 0 { return false }
		value := operand_id(ctx, operands[0])
		if value == 0 { return false }
		ctx.values[inst.result] = value
		return true
	case .CALL, .CALL_CONST:
		return emit_call(ctx, funcs, inst, operands)
	case .ACCESS:
		handled, ok := emit_push_access(ctx, inst, operands)
		if handled { return ok }
		return emit_instruction(ctx, inst, operands)
	case .PHI, .IF, .IF_CONST, .LOOP, .LOOP_CONST, .LATCH_CONST, .YIELD, .BR, .BREAK, .CONTINUE, .KILL:
		return false
	}
	return emit_instruction(ctx, inst, operands)
}

@(private)
Block_Order_Construct :: struct {merge, continue_block: ir.Block_Id}

@(private)
Block_Order :: struct {
	function:   ^ir.Function,
	seen:       []bool,
	order:      [dynamic]ir.Block_Id,
	constructs: [dynamic]Block_Order_Construct,
}

@(private)
block_order_deferred :: proc(state: ^Block_Order, target: ir.Block_Id) -> bool {
	for construct in state.constructs {
		if target == construct.merge || (construct.continue_block != 0 && target == construct.continue_block) { return true }
	}
	return false
}

@(private)
block_order_visit :: proc(state: ^Block_Order, id: ir.Block_Id) {
	if id == 0 || int(id) > len(state.function.blocks) || state.seen[int(id)] { return }
	state.seen[int(id)] = true
	append(&state.order, id)
	block := state.function.blocks[int(id) - 1]
	if block.region.kind != .None && block.region.merge != 0 {
		append(&state.constructs, Block_Order_Construct{block.region.merge, block.region.continue_block})
		for edge in block.edges {
			if !block_order_deferred(state, edge.target) { block_order_visit(state, edge.target) }
		}
		pop(&state.constructs)
		if block.region.continue_block != 0 { block_order_visit(state, block.region.continue_block) }
		block_order_visit(state, block.region.merge)
		return
	}
	for edge in block.edges {
		if !block_order_deferred(state, edge.target) { block_order_visit(state, edge.target) }
	}
}

// block_order returns blocks in structured emission order: entry first,
// construct headers before their bodies, continue targets after the
// body, and merge blocks last. Plain creation order puts merge blocks
// before exit trampolines that dominate them, which spirv-val rejects.
@(private)
block_order :: proc(function: ^ir.Function, allocator: mem.Allocator) -> [dynamic]ir.Block_Id {
	state := Block_Order{
		function = function,
		seen = make([]bool, len(function.blocks) + 1, allocator),
		order = make([dynamic]ir.Block_Id, allocator),
		constructs = make([dynamic]Block_Order_Construct, allocator),
	}
	block_order_visit(&state, function.entry)
	for index in 0..<len(function.blocks) {
		if !state.seen[index + 1] { append(&state.order, ir.Block_Id(index + 1)) }
	}
	return state.order
}

@(private)
Pred_Edge :: struct {from: ir.Block_Id, edge: int}

@(private)
Phi_Patch :: struct {word: int, argument: ir.Operand}

@(private)
Local_Slot :: struct {
	stored_in: ir.Block_Id,
	uninitialized: bool,
}

@(private)
forwardable_slots :: proc(ctx: ^Emit_Context) -> map[ir.Value_Id]Local_Slot {
	function := ctx.function
	slots := make(map[ir.Value_Id]Local_Slot, ctx.writer.allocator)
	for id in ir.block_get(function, function.entry).instructions {
		if inst := ir.inst_get(function, id); inst != nil && inst.op == .ALLOCA {
			slots[inst.result] = {}
		}
	}
	for block, index in function.blocks {
		if len(slots) == 0 { break }
		block_id := ir.Block_Id(index + 1)
		for id in block.instructions {
			inst := ir.inst_get(function, id)
			if inst == nil { continue }
			args, ok := ir.inst_operands(function, inst^)
			if !ok { return nil }
			live: []bool
			if callee, arguments := call_target(inst^, args); callee != 0 {
				live, ok = call_live_args(ctx, callee)
				if !ok { return nil }
				args = arguments
			}
			for arg, position in args {
				if live != nil && (position >= len(live) || !live[position]) { continue }
				slot := arg.(ir.Value_Id) or_continue
				state, candidate := slots[slot]
				if !candidate { continue }
				switch {
				case position == 0 && inst.op == .STORE && len(args) == 2 && !state.uninitialized:
					slots[slot] = {stored_in = block_id}
				case position == 0 && inst.op == .LOAD && len(args) == 1:
					if state.stored_in == 0 {
						slots[slot] = {uninitialized = true}
					} else if state.stored_in != block_id {
						delete_key(&slots, slot)
					}
				case:
					delete_key(&slots, slot)
				}
			}
		}
		for edge in block.edges {
			for arg in edge.arguments {
				if slot, ok := arg.(ir.Value_Id); ok { delete_key(&slots, slot) }
			}
		}
	}
	return slots
}

// emit_function emits one function definition. funcs must already hold an
// id for every reachable callee, including this function itself. For the
// entry point the SPIR-V function takes no parameters: context parameters
// of the entry block become loads from Input builtins instead.
emit_function :: proc(ctx: ^Emit_Context, function_id: u32, funcs: map[ir.Func_Id]u32,
					  builtins: ^map[ir.Context_Kind]u32, is_entry: bool) -> bool {
	function := ctx.function
	if function == nil || function_id == 0 || len(function.blocks) == 0 { return false }
	signature, ok := ir.type_get(&ctx.module.types, function.signature).(ir.Signature)
	if !ok || signature.compile_time || len(signature.generics) != 0 { return false }
	if function.entry == 0 || ir.block_get(function, function.entry) == nil { return false }
	entry_block := ir.block_get(function, function.entry)
	if len(entry_block.params) != len(signature.params) + len(signature.contexts) { return false }
	if is_entry && len(signature.params) != 0 { return false }

	result_type := emit_type(ctx.writer, &ctx.module.types, signature.result)
	if result_type == 0 { return false }
	// Live mask over params+contexts; empty when pruning is disabled.
	mask: []bool
	if !is_entry && ctx.prune_contexts {
		mask_ok: bool
		mask, mask_ok = live_mask(ctx, function)
		if !mask_ok { return false }
	}
	promoted := ctx.promoted_params[function]
	function_type: u32
	if is_entry {
		function_type = simple_type(ctx.writer, 33, result_type)
	} else if promoted != nil {
		sig_args := make([dynamic]u32, 0, 1 + len(entry_block.params), ctx.writer.allocator)
		append(&sig_args, result_type)
		for param, param_index in entry_block.params {
			if ctx.prune_contexts && (param_index >= len(mask) || !mask[param_index]) { continue }
			param_type_id: u32
			if param_index < len(promoted) && promoted[param_index] != 0 {
				param_type_id = emit_pointer(ctx.writer, 12, promoted[param_index])
			} else {
				param_type_id = emit_type(ctx.writer, &ctx.module.types, param.type)
			}
			if param_type_id == 0 { return false }
			append(&sig_args, param_type_id)
		}
		function_type = simple_type(ctx.writer, 33, ..sig_args[:])
	} else if ctx.prune_contexts {
		pruned := func_signature(ctx, function, signature)
		pruned_id := ir.type_intern(&ctx.module.types, ir.Signature{params = pruned.params, contexts = pruned.contexts, result = signature.result})
		if pruned_id == 0 { return false }
		function_type = emit_type(ctx.writer, &ctx.module.types, pruned_id)
	} else {
		function_type = emit_type(ctx.writer, &ctx.module.types, function.signature)
	}
	if function_type == 0 { return false }

	clear(&ctx.values)
	clear(&ctx.blocks)
	if ctx.wrapped_values != nil { clear(&ctx.wrapped_values) }
	ctx.uses = get_function_uses(ctx, function)
	local_uses: Function_Uses
	if ctx.uses == nil {
		local_uses = build_function_uses(function, ctx.writer.allocator)
		ctx.uses = &local_uses
	}
	defer { ctx.uses = nil }

	// Reachable blocks from function.entry so OpPhi predecessors never
	// include unreachable blocks.
	reachable := make([]bool, len(function.blocks) + 1, ctx.writer.allocator)
	{
		stack := make([dynamic]ir.Block_Id, 0, len(function.blocks), ctx.writer.allocator)
		reachable[int(function.entry)] = true
		append(&stack, function.entry)
		for len(stack) > 0 {
			cur := pop(&stack)
			for edge in function.blocks[int(cur) - 1].edges {
				if edge.target == 0 || int(edge.target) > len(function.blocks) { return false }
				if !reachable[int(edge.target)] {
					reachable[int(edge.target)] = true
					append(&stack, edge.target)
				}
			}
		}
	}

	// Predecessors of every block from reachable blocks only, in source-block
	// order. The slice and each inner edge list live on the writer arena
	// (freed wholesale by writer_destroy); a zero [dynamic] would otherwise
	// allocate its backing store from context.allocator in append and leak it.
	preds := make([][dynamic]Pred_Edge, len(function.blocks) + 1, ctx.writer.allocator)
	for index in 0..<len(preds) { preds[index].allocator = ctx.writer.allocator }
	for block, index in function.blocks {
		if !reachable[index + 1] { continue }
		for edge, edge_index in block.edges {
			if edge.target == 0 || int(edge.target) > len(function.blocks) { return false }
			append(&preds[int(edge.target)], Pred_Edge{ir.Block_Id(index + 1), edge_index})
		}
	}
	// One label id per block, allocated up front.
	for index in 0..<len(function.blocks) {
		ctx.blocks[ir.Block_Id(index + 1)] = alloc_id(ctx.writer)
	}

	emit_op(&ctx.writer.functions, 54, result_type, function_id, 0, function_type)
	if !is_entry {
		for param, param_index in entry_block.params {
			if ctx.prune_contexts && (param_index >= len(mask) || !mask[param_index]) { continue }
			type_id: u32
			if promoted != nil && param_index < len(promoted) && promoted[param_index] != 0 {
				type_id = emit_pointer(ctx.writer, 12, promoted[param_index])
				if ctx.wrapped_values != nil { ctx.wrapped_values[param.value] = promoted[param_index] }
			} else {
				type_id = emit_type(ctx.writer, &ctx.module.types, param.type)
			}
			if type_id == 0 { return false }
			id := alloc_id(ctx.writer)
			emit_op(&ctx.writer.functions, 55, type_id, id)
			ctx.values[param.value] = id
		}
	}

	patches := make([dynamic]Phi_Patch, ctx.writer.allocator)
	defer delete(patches)

	ordered := block_order(function, ctx.writer.allocator)
	defer delete(ordered)
	forwarded := forwardable_slots(ctx)
	for ordered_id in ordered {
		index := int(ordered_id) - 1
		block := function.blocks[index]
		block_id := ordered_id
		emit_op(&ctx.writer.functions, 248, ctx.blocks[block_id])
		if !reachable[int(block_id)] {
			emit_op(&ctx.writer.functions, 255)
			continue
		}

		// Function storage variables must precede all other instructions.
		if block_id == function.entry {
			for inst_id in block.instructions {
				inst := ir.inst_get(function, inst_id)
				if inst == nil || inst.op != .ALLOCA { continue }
				if inst.result == 0 { return false }
				args, args_ok := ir.inst_operands(function, inst^)
				if !args_ok || len(args) != 1 { return false }
				named, named_ok := args[0].(ir.Type_Id)
				if !named_ok { return false }
				ref_data, is_ref := ir.type_get(&ctx.module.types, inst.type).(ir.Ref)
				if !is_ref || ref_data.target != named { return false }
				if inst.result in forwarded { continue }
				pointee := emit_type(ctx.writer, &ctx.module.types, named)
				if pointee == 0 { return false }
				pointer := emit_pointer(ctx.writer, 7, pointee)
				id := alloc_id(ctx.writer)
				emit_op(&ctx.writer.functions, 59, pointer, id, 7)
				ctx.values[inst.result] = id
			}
			if is_entry {
				// Transitive liveness over entry params+contexts: a field
				// forwarded only into dead callee slots (e.g. the SimdGroup
				// masks) gets no load and no Input variable. Fall back to
				// direct use when the mask cannot be computed (recursion).
				entry_mask, entry_mask_ok := live_mask(ctx, function)
				for param, param_index in block.params {
					if param_index < len(signature.params) { return false }
					if ctx.prune_contexts && entry_mask_ok {
						if param_index >= len(entry_mask) || !entry_mask[param_index] { continue }
					} else if !value_used(function, param.value) { continue }
					context_param := signature.contexts[param_index - len(signature.params)]
					value := builtin_value(ctx, builtins, context_param.kind, param.type)
					if value == 0 { return false }
					ctx.values[param.value] = value
				}
			}
		}

		// OpPhi instructions for block parameters, other than entry params
		// of the entry block (function parameters / builtin loads above).
		if !(block_id == function.entry) && len(block.params) != 0 {
			arguments := preds[int(block_id)]
			if len(arguments) == 0 { return false }
			phi_words := make([dynamic]u32, 0, 2 + len(arguments) * 2, ctx.writer.allocator)
			for param, param_index in block.params {
				result_id := emit_type(ctx.writer, &ctx.module.types, param.type)
				if result_id == 0 { return false }
				id := alloc_id(ctx.writer)
				clear(&phi_words)
				append(&phi_words, result_id, id)
				for pred in arguments {
					edge := function.blocks[int(pred.from) - 1].edges[pred.edge]
					if len(edge.arguments) != len(block.params) { return false }
					argument := edge.arguments[param_index]
					value_word := len(ctx.writer.functions) + len(phi_words) + 1
					value := operand_id(ctx, argument)
					append(&phi_words, value, ctx.blocks[pred.from])
					if value == 0 {
						append(&patches, Phi_Patch{value_word, argument})
					}
				}
				if !emit_op_words(&ctx.writer.functions, 245, phi_words[:]) {
					ctx.writer.overflow = true
					return false
				}
				ctx.values[param.value] = id
			}
		}

		for inst_id in block.instructions {
			if inst_id == block.terminator { continue }
			inst := ir.inst_get(function, inst_id)
			if inst == nil { continue }
			if block_id == function.entry && inst.op == .ALLOCA { continue }
			operands, operands_ok := ir.inst_operands(function, inst^)
			if !operands_ok { return false }
			if len(forwarded) != 0 && (inst.op == .STORE || inst.op == .LOAD) && len(operands) != 0 {
				if slot, is_value := operands[0].(ir.Value_Id); is_value && slot in forwarded {
					if forwarded[slot].uninitialized {
						if !emit_result_op(ctx, inst^, 1, nil) { return false }
						continue
					}
					if inst.op == .STORE {
						ctx.values[slot] = operand_id(ctx, operands[1])
					} else {
						ctx.values[inst.result] = ctx.values[slot]
					}
					if ctx.values[slot] == 0 { return false }
					continue
				}
			}
			if !emit_body_instruction(ctx, funcs, builtins, inst^, operands) { return false }
		}

		if block.terminator == 0 { return false }
		term := ir.inst_get(function, block.terminator)
		if term == nil { return false }
		operands, operands_ok := ir.inst_operands(function, term^)
		if !operands_ok { return false }
		if !emit_terminator(ctx, block_id, block, term^, operands) { return false }
	}

	// Backpatch phi operands whose defining block was emitted later.
	for patch in patches {
		value := operand_id(ctx, patch.argument)
		if value == 0 { return false }
		ctx.writer.functions[patch.word] = value
	}

	emit_op(&ctx.writer.functions, 56)
	return true
}

@(private)
emit_terminator :: proc(ctx: ^Emit_Context, block_id: ir.Block_Id, block: ir.Block,
						term: ir.Inst, operands: []ir.Operand) -> bool {
	if term.tombstone { return false }
	#partial switch term.op {
	case .RETURN:
		if len(operands) == 0 {
			emit_op(&ctx.writer.functions, 253)
			return true
		}
		if len(operands) != 1 { return false }
		value := operand_id(ctx, operands[0])
		if value == 0 { return false }
		emit_op(&ctx.writer.functions, 254, value)
		return true
	case .KILL:
		// OpKill is fragment-only; compute shaders use Unreachable here.
		emit_op(&ctx.writer.functions, 255)
		return true
	case .IF, .IF_CONST:
		if len(operands) != 1 || len(block.edges) != 2 { return false }
		region_kind: ir.Region_Kind = .Selection if term.op == .IF else .Const_If
		merge, branch_ok := merge_label(ctx, block, region_kind)
		if !branch_ok { return false }
		condition := operand_id(ctx, operands[0])
		true_label := ctx.blocks[block.edges[0].target]
		false_label := ctx.blocks[block.edges[1].target]
		if condition == 0 || true_label == 0 || false_label == 0 { return false }
		emit_op(&ctx.writer.functions, 247, merge, 0)
		emit_op(&ctx.writer.functions, 250, condition, true_label, false_label)
		return true
	case .LOOP:
		if len(operands) != 0 || len(block.edges) != 1 { return false }
		merge, cont_ok := merge_label(ctx, block, .Loop)
		if !cont_ok || block.region.continue_block == 0 { return false }
		continue_label := ctx.blocks[block.region.continue_block]
		body_label := ctx.blocks[block.edges[0].target]
		if continue_label == 0 || body_label == 0 { return false }
		control: u32
		if .Unroll in block.region.loop_flags { control |= 0x1 }
		if .Dont_Unroll in block.region.loop_flags { control |= 0x2 }
		emit_op(&ctx.writer.functions, 246, merge, continue_label, control)
		emit_op(&ctx.writer.functions, 249, body_label)
		return true
	case .BR, .YIELD, .BREAK, .CONTINUE:
		if len(operands) != 0 || len(block.edges) != 1 { return false }
		target := ctx.blocks[block.edges[0].target]
		if target == 0 { return false }
		emit_op(&ctx.writer.functions, 249, target)
		return true
	case .LOOP_CONST, .LATCH_CONST:
		return false
	case:
		return false
	}
}

@(private)
merge_label :: proc(ctx: ^Emit_Context, block: ir.Block, kind: ir.Region_Kind) -> (u32, bool) {
	if block.region.kind != kind || block.region.merge == 0 { return 0, false }
	label := ctx.blocks[block.region.merge]
	return label, label != 0
}
