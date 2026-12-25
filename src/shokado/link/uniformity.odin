package link

import "core:fmt"
import "core:mem"
import "../ir"

// Uniformity_Result holds the inferred value and block control uniformities
// for one analyzed function. Slices are indexed by ir.Value_Id and ir.Block_Id.
Uniformity_Result :: struct {
	values:  []ir.Uniformity,
	control: []ir.Uniformity,
}

@(private)
opt_uniformity_cfg :: proc(cfg: Opt_CFG) -> ir.Uniformity_CFG {
	return {order = cfg.order[:], index = cfg.index, idom = cfg.idom, preds = cfg.preds}
}

// analyze_function_uniformity computes static uniformity for one function over
// the ir.Uniformity lattice (.Const < .Workgroup < .Subgroup < .Thread).
// The caller owns both returned slices.
analyze_function_uniformity :: proc(
	mod: ^ir.Module,
	function: ^ir.Function,
	allocator := context.allocator,
) -> Uniformity_Result {
	if mod == nil || function == nil || ir.block_get(function, function.entry) == nil {
		return {}
	}
	arena: mem.Dynamic_Arena
	mem.dynamic_arena_init(&arena, context.allocator, context.allocator)
	defer mem.dynamic_arena_destroy(&arena)
	scratch := mem.dynamic_arena_allocator(&arena)

	cfg := opt_cfg(function, scratch)
	funcs := [1]ir.Uniformity_Function{{function = function, blocks = cfg.order[:]}}
	writes := ir.uniformity_collect_global_writes(mod, funcs[:], false, scratch)

	state := ir.uniformity_state_init(mod, function, opt_uniformity_cfg(cfg), writes, .Compute, true, scratch)
	ir.uniformity_seed_entry_params(&state)
	ir.uniformity_solve(&state)

	values := make([]ir.Uniformity, len(state.values), allocator)
	copy(values, state.values)
	control := make([]ir.Uniformity, len(state.control), allocator)
	copy(control, state.control)
	return Uniformity_Result{values = values, control = control}
}

// check_uniformity analyzes all functions reachable from entry across all
// shader stages and emits an error diagnostic for every reachable scope-requiring
// operation (barriers, subgroup/quad shuffles/rotates/broadcasts, derivatives,
// implicit-LOD sampling) executed under insufficiently uniform control flow.
check_uniformity :: proc(
	mod: ^ir.Module,
	entry: ir.Func_Id,
	diags: ^ir.Diagnostics = nil,
) -> bool {
	if mod == nil { return true }
	stage := ir.Stage.Compute
	for point in mod.entry_points {
		if point.function == entry {
			stage = point.stage
			break
		}
	}
	arena: mem.Dynamic_Arena
	mem.dynamic_arena_init(&arena, context.allocator, context.allocator)
	defer mem.dynamic_arena_destroy(&arena)
	scratch := mem.dynamic_arena_allocator(&arena)

	reached, ok := reachable_functions(mod, entry, diags, scratch)
	if !ok { return false }
	if len(reached) == 0 { return true }

	funcs := make([]ir.Uniformity_Function, len(reached), scratch)
	for item, idx in reached {
		funcs[idx] = {function = item.function, blocks = item.blocks[:]}
	}
	writes := ir.uniformity_collect_global_writes(mod, funcs, false, scratch)
	func_index := make(map[^ir.Function]int, len(reached), scratch)
	states := make([]ir.Uniformity_State, len(reached), scratch)
	returns := make([]ir.Uniformity, len(reached), scratch)
	returns_dv := make([]bool, len(reached), scratch)
	has_return := make([]bool, len(reached), scratch)

	is_compute_only := stage == .Compute
	for item, idx in reached {
		func_index[item.function] = idx
		cfg := opt_cfg(item.function, scratch)
		states[idx] = ir.uniformity_state_init(mod, item.function, opt_uniformity_cfg(cfg), writes, stage, is_compute_only, scratch)
	}

	// Seed the root entry point's parameters from its declared context uniformities.
	ir.uniformity_seed_entry_params(&states[0])

	// Interprocedural fixed-point propagation over the reachable call graph.
	for outer_changed := true; outer_changed; {
		outer_changed = false
		for idx in 0 ..< len(reached) {
			state := &states[idx]
			if ir.uniformity_solve(state, func_index, returns, returns_dv, has_return) {
				outer_changed = true
			}
			// Propagate entry control, argument uniformities, and dispatch-varying
			// flags to callees, and return value uniformity back to the summary table.
			for block_id in state.cfg.order {
				block := ir.block_get(state.function, block_id)
				for inst_id in block.instructions {
					inst := ir.inst_get(state.function, inst_id)
					if inst == nil || inst.op != .CALL { continue }
					args, valid := ir.inst_operands(state.function, inst^)
					if !valid || len(args) == 0 { continue }
					callee_id, is_func := args[0].(ir.Func_Id)
					if !is_func { continue }
					callee_fn := ir.function_get(mod, callee_id)
					if callee_fn == nil || callee_fn.definition != .Body { continue }
					callee_idx, found := func_index[callee_fn]
					if !found { continue }
					callee := &states[callee_idx]
					call_ctrl := state.control[block_id]
					call_ctrl_dv := state.control_dv[block_id]
					outer_changed = ir.uniformity_raise(&callee.entry_control[callee_fn.entry], call_ctrl) || outer_changed
					outer_changed = ir.uniformity_raise_dv(&callee.entry_control_dv[callee_fn.entry], call_ctrl_dv) || outer_changed
					outer_changed = ir.uniformity_raise(&callee.control[callee_fn.entry], call_ctrl) || outer_changed
					outer_changed = ir.uniformity_raise_dv(&callee.control_dv[callee_fn.entry], call_ctrl_dv) || outer_changed
					callee_entry := ir.block_get(callee_fn, callee_fn.entry)
					call_args := args[1:]
					count := min(len(callee_entry.params), len(call_args))
					for k in 0 ..< count {
						arg_u := max(call_ctrl, ir.uniformity_operand(call_args[k], state.values))
						arg_dv := call_ctrl_dv || arg_u > .Workgroup || ir.uniformity_operand_dv(call_args[k], state.dispatch_varying)
						param_val := callee_entry.params[k].value
						outer_changed = ir.uniformity_raise(&callee.values[param_val], arg_u) || outer_changed
						outer_changed = ir.uniformity_raise_dv(&callee.dispatch_varying[param_val], arg_dv) || outer_changed
					}
				}
				term := ir.inst_get(state.function, block.terminator)
				if term != nil && term.op == .RETURN {
					args, valid := ir.inst_operands(state.function, term^)
					if valid && len(args) > 0 {
						ret_u := max(state.control[block_id], ir.uniformity_operand(args[0], state.values))
						ret_dv := state.control_dv[block_id] || ret_u > .Workgroup || ir.uniformity_operand_dv(args[0], state.dispatch_varying)
						if !has_return[idx] || ret_u > returns[idx] || (ret_dv && !returns_dv[idx]) {
							has_return[idx] = true
							returns[idx] = max(returns[idx], ret_u)
							returns_dv[idx] = returns_dv[idx] || ret_dv
							outer_changed = true
						}
					}
				}
			}
		}
	}

	// Verify every reachable scope-requiring instruction executes under
	// sufficiently uniform control flow, every explicit region scope is proven
	// by control + condition uniformity, and broadcast lane indices are valid.
	valid_all := true
	for &state in states {
		for block_id in state.cfg.order {
			block := ir.block_get(state.function, block_id)
			term := ir.inst_get(state.function, block.terminator)
			if term != nil {
				if operands, term_ok := ir.inst_operands(state.function, term^); term_ok {
					if eff_u, scope, bad := ir.uniformity_check_region_scope(block, term, operands, state.values, state.control[block_id]); bad {
						valid_all = false
						msg := fmt.tprintf(
							"branch condition is %s-divergent (declared scope requires %s-uniform control flow)",
							ir.uniformity_name(eff_u),
							ir.uniformity_name(scope),
						)
						_ = link_error(mod, diags, term.span, msg)
					}
				}
			}
			for inst_id in block.instructions {
				inst := ir.inst_get(state.function, inst_id)
				if inst == nil { continue }
				operands, operands_ok := ir.inst_operands(state.function, inst^)
				if !operands_ok { continue }
				if bmsg, bbad := ir.uniformity_check_broadcast(inst, operands, state.values); bbad {
					valid_all = false
					_ = link_error(mod, diags, inst.span, bmsg)
				}
				req_scope, label, needs_check := uniformity_required_scope(inst, operands)
				if !needs_check { continue }
				ctrl := state.control[block_id]
				if ctrl > req_scope {
					valid_all = false
					msg := fmt.tprintf(
						"%s executes under %s-divergent control flow (requires %s-uniform control flow)",
						label,
						ir.uniformity_name(ctrl),
						ir.uniformity_name(req_scope),
					)
					_ = link_error(mod, diags, inst.span, msg)
				}
			}
		}
	}
	return valid_all
}

@(private)
uniformity_required_scope :: proc(inst: ^ir.Inst, operands: []ir.Operand) -> (scope: ir.Uniformity, label: string, ok: bool) {
	info := ir.op_info(inst.op)
	if inst.op == .BARRIER {
		if len(operands) < 1 { return .Thread, "", false }
		exec_scope, scope_ok := operands[0].(ir.Execution_Scope)
		if !scope_ok { return .Thread, "", false }
		#partial switch exec_scope {
		case .Workgroup: return .Workgroup, "workgroup barrier", true
		case .Subgroup:  return .Subgroup, "subgroup barrier", true
		case .Device:    return .Const, "device barrier", true
		}
		return .Thread, "", false
	}
	scope = info.scope
	if .Derivative in info.effects {
		scope = min(scope, .Subgroup)
	}
	if scope < .Thread {
		return scope, info.name, true
	}
	return .Thread, "", false
}
