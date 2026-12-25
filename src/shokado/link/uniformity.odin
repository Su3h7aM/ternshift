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

	reached := [1]Reachable_Function{{function = function}}
	blocks := make([dynamic]ir.Block_Id, scratch)
	cfg := opt_cfg(function, scratch)
	for id in cfg.order {
		append(&blocks, id)
	}
	reached[0].blocks = blocks
	writes := collect_global_writes(mod, reached[:], scratch)

	state := uniformity_state_init(mod, function, cfg, writes, scratch)
	seed_entry_params(mod, function, state.values, state.dispatch_varying, .Compute)
	uniformity_solve(&state, nil, nil)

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

	writes := collect_global_writes(mod, reached, scratch)
	func_index := make(map[^ir.Function]int, len(reached), scratch)
	states := make([]Uniformity_State, len(reached), scratch)
	returns := make([]ir.Uniformity, len(reached), scratch)
	has_return := make([]bool, len(reached), scratch)

	for item, idx in reached {
		func_index[item.function] = idx
		cfg := opt_cfg(item.function, scratch)
		states[idx] = uniformity_state_init(mod, item.function, cfg, writes, scratch)
		states[idx].stage = stage
	}

	// Seed the root entry point's parameters from its declared context uniformities.
	seed_entry_params(mod, reached[0].function, states[0].values, states[0].dispatch_varying, stage)

	// Interprocedural fixed-point propagation over the reachable call graph.
	for outer_changed := true; outer_changed; {
		outer_changed = false
		for idx in 0 ..< len(reached) {
			state := &states[idx]
			if uniformity_solve(state, func_index, returns) {
				outer_changed = true
			}
			// Propagate entry control and argument uniformities to callees,
			// and return value uniformity back to the summary table.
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
					if raise_uniformity(&callee.entry_control[callee_fn.entry], call_ctrl) {
						outer_changed = true
					}
					if raise_uniformity(&callee.control[callee_fn.entry], call_ctrl) {
						outer_changed = true
					}
					callee_entry := ir.block_get(callee_fn, callee_fn.entry)
					call_args := args[1:]
					count := min(len(callee_entry.params), len(call_args))
					for k in 0 ..< count {
						arg_u := max(call_ctrl, uniformity_operand(call_args[k], state.values))
						if raise_uniformity(&callee.values[callee_entry.params[k].value], arg_u) {
							outer_changed = true
						}
					}
				}
				term := ir.inst_get(state.function, block.terminator)
				if term != nil && term.op == .RETURN {
					args, valid := ir.inst_operands(state.function, term^)
					if valid && len(args) > 0 {
						ret_u := max(state.control[block_id], uniformity_operand(args[0], state.values))
						if !has_return[idx] || ret_u > returns[idx] {
							has_return[idx] = true
							returns[idx] = ret_u
							outer_changed = true
						}
					}
				}
			}
		}
	}

	// Verify every reachable scope-requiring instruction executes under
	// sufficiently uniform control flow, and every explicit region scope is
	// proven by its condition uniformity.
	valid_all := true
	for &state in states {
		for block_id in state.cfg.order {
			block := ir.block_get(state.function, block_id)
			term := ir.inst_get(state.function, block.terminator)
			if term != nil {
				scope := block.region.scope
				if (scope == .Workgroup || scope == .Subgroup) &&
				   (term.op == .IF || term.op == .IF_CONST || term.op == .LOOP_CONST) {
					if operands, term_ok := ir.inst_operands(state.function, term^); term_ok {
						cond_u: ir.Uniformity
						for arg in operands {
							cond_u = max(cond_u, uniformity_operand(arg, state.values))
						}
						if cond_u > scope {
							valid_all = false
							msg := fmt.tprintf(
								"branch condition is %s-divergent (declared scope requires %s-uniform control flow)",
								uniformity_name(cond_u),
								uniformity_name(scope),
							)
							_ = link_error(mod, diags, term.span, msg)
						}
					}
				}
			}
			for inst_id in block.instructions {
				inst := ir.inst_get(state.function, inst_id)
				if inst == nil { continue }
				operands, operands_ok := ir.inst_operands(state.function, inst^)
				if !operands_ok { continue }
				req_scope, label, needs_check := uniformity_required_scope(inst, operands)
				if !needs_check { continue }
				ctrl := state.control[block_id]
				if ctrl > req_scope {
					valid_all = false
					msg := fmt.tprintf(
						"%s executes under %s-divergent control flow (requires %s-uniform control flow)",
						label,
						uniformity_name(ctrl),
						uniformity_name(req_scope),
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

@(private)
Global_Write_Site :: struct {
	function: ^ir.Function,
	block:    ir.Block_Id,
}

@(private)
Global_Writes :: struct {
	sites:   [][dynamic]Global_Write_Site,
	escaped: []bool,
}

@(private)
Uniformity_State :: struct {
	mod:              ^ir.Module,
	function:         ^ir.Function,
	cfg:              Opt_CFG,
	reconverges:      []ir.Block_Id,
	canon:            []ir.Operand,
	invariant:        []bool,
	writes:           Global_Writes,
	scratch:          mem.Allocator,
	values:           []ir.Uniformity,
	dispatch_varying: []bool,
	control:          []ir.Uniformity,
	entry_control:    []ir.Uniformity,
	slots:            []ir.Uniformity,
	stage:            ir.Stage,
}

@(private)
uniformity_state_init :: proc(
	mod: ^ir.Module,
	function: ^ir.Function,
	cfg: Opt_CFG,
	writes: Global_Writes,
	scratch: mem.Allocator,
) -> Uniformity_State {
	block_cap := len(cfg.idom)
	val_cap := len(function.values) + 1
	canon, invariant := uniformity_canonical_params(function, cfg, scratch)
	return Uniformity_State{
		mod = mod,
		function = function,
		cfg = cfg,
		reconverges = uniformity_reconverge(function, cfg, scratch),
		canon = canon,
		invariant = invariant,
		writes = writes,
		scratch = scratch,
		values = make([]ir.Uniformity, val_cap, scratch),
		dispatch_varying = make([]bool, val_cap, scratch),
		control = make([]ir.Uniformity, block_cap, scratch),
		entry_control = make([]ir.Uniformity, block_cap, scratch),
		slots = make([]ir.Uniformity, val_cap, scratch),
	}
}

// uniformity_reconverge computes the structured reconvergence header for each
// region merge block using postdominance within the header's dominated subtree
// (mirroring ir/verify.odin).
@(private)
uniformity_reconverge :: proc(function: ^ir.Function, cfg: Opt_CFG, scratch: mem.Allocator) -> []ir.Block_Id {
	count := len(cfg.idom)
	reconverges := make([]ir.Block_Id, count, scratch)
	if len(cfg.order) == 0 || function.entry == 0 { return reconverges }

	postdominates := make([]bool, count, scratch)
	dominated := make([dynamic]ir.Block_Id, scratch)
	for id in cfg.order {
		block := ir.block_get(function, id)
		if block.region.kind == .None { continue }
		merge := block.region.merge
		if int(merge) <= 0 || int(merge) >= count { continue }
		if cfg.index[merge] == 0 || !opt_dominates(cfg, id, merge) { continue }

		clear(&dominated)
		for candidate in cfg.order {
			if opt_dominates(cfg, id, candidate) {
				append(&dominated, candidate)
				postdominates[candidate] = true
			}
		}
		postdominates[merge] = true
		for changed := true; changed; {
			changed = false
			for i := len(dominated) - 1; i >= 0; i -= 1 {
				b := dominated[i]
				if !postdominates[b] || b == merge { continue }
				succs := ir.block_get(function, b).edges
				all_reach := len(succs) != 0
				for edge in succs {
					all_reach = all_reach && postdominates[edge.target]
				}
				if !all_reach {
					postdominates[b] = false
					changed = true
				}
			}
		}
		if postdominates[id] {
			reconverges[merge] = id
		}
		for b in dominated {
			postdominates[b] = false
		}
		postdominates[merge] = false
	}
	return reconverges
}

// uniformity_canonical_params computes the trivial-phi equivalence class for
// block parameters (Braun et al. 2013). When mem2reg threads unmodified locals
// through nested merge and loop blocks, a parameter may form a copy or a
// copy-cycle of a single operand `v` across all reachable incoming edges.
// Those parameters have the exact value of `v` regardless of branch direction
// and therefore must not be poisoned by control-flow divergence at merge edges.
@(private)
uniformity_canonical_params :: proc(
	function: ^ir.Function,
	cfg: Opt_CFG,
	scratch: mem.Allocator,
) -> (canon: []ir.Operand, invariant: []bool) {
	val_cap := len(function.values) + 1
	canon = make([]ir.Operand, val_cap, scratch)
	invariant = make([]bool, val_cap, scratch)
	params := make([dynamic]struct {
		block: ir.Block_Id,
		index: int,
		value: ir.Value_Id,
	}, scratch)
	for target_id in cfg.order {
		if target_id == function.entry { continue }
		target := ir.block_get(function, target_id)
		for param, index in target.params {
			append(&params, struct {
				block: ir.Block_Id,
				index: int,
				value: ir.Value_Id,
			}{target_id, index, param.value})
		}
	}
	if len(params) == 0 { return }

	resolve :: proc(canon: []ir.Operand, op: ir.Operand) -> ir.Operand {
		cur := op
		for {
			vid, is_val := cur.(ir.Value_Id)
			if !is_val || int(vid) <= 0 || int(vid) >= len(canon) || canon[vid] == nil {
				return cur
			}
			cur = canon[vid]
		}
	}

	for changed := true; changed; {
		changed = false
		for item in params {
			if canon[item.value] != nil { continue }
			seen := false
			same := true
			unique: ir.Operand
			for pred_id in cfg.preds[item.block] {
				if cfg.index[pred_id] == 0 { continue }
				pred := ir.block_get(function, pred_id)
				for edge in pred.edges {
					if edge.target != item.block || item.index >= len(edge.arguments) { continue }
					arg := resolve(canon, edge.arguments[item.index])
					if vid, is_val := arg.(ir.Value_Id); is_val && vid == item.value { continue }
					if !seen {
						seen = true
						unique = arg
					} else if arg != unique {
						same = false
						break
					}
				}
				if !same { break }
			}
			if seen && same {
				canon[item.value] = unique
				invariant[item.value] = true
				changed = true
			}
		}
	}
	// Flatten chains and mark self-cycle roots invariant as well.
	for item in params {
		if canon[item.value] != nil {
			canon[item.value] = resolve(canon, item.value)
		}
	}
	return
}

// uniformity_solve runs the intraprocedural uniformity fixpoint on state and
// returns true if any value or block control uniformity was raised.
@(private)
uniformity_solve :: proc(
	state: ^Uniformity_State,
	func_index: map[^ir.Function]int,
	returns: []ir.Uniformity,
) -> bool {
	function := state.function
	any_changed := false
	for changed := true; changed; {
		changed = false
		for id in state.cfg.order {
			block := ir.block_get(function, id)
			ctrl := state.control[id]
			for inst_id in block.instructions {
				inst := ir.inst_get(function, inst_id)
				if inst == nil { continue }
				operands, ok := ir.inst_operands(function, inst^)
				if !ok { continue }
				changed = track_uniformity_slots(function, inst^, operands, state.values, state.slots, ctrl) || changed
				if inst.result == 0 { continue }
				u, dv := uniformity_instruction(state, id, inst.op, operands, ctrl, func_index, returns)
				if inst.op == .LOAD && len(operands) > 0 {
					if slot, idx_u, is_local := uniformity_local_slot(function, operands[0], state.values); is_local {
						u = max(state.slots[slot], idx_u)
						dv = true
					}
				}
				changed = raise_uniformity(&state.values[inst.result], u) || changed
				if dv && !state.dispatch_varying[inst.result] {
					state.dispatch_varying[inst.result] = true
					changed = true
				}
				if inst.secondary_result != 0 {
					changed = raise_uniformity(&state.values[inst.secondary_result], u) || changed
					if dv && !state.dispatch_varying[inst.secondary_result] {
						state.dispatch_varying[inst.secondary_result] = true
						changed = true
					}
				}
			}
			term := ir.inst_get(function, block.terminator)
			if term == nil { continue }
			outgoing := ctrl
			if term.op == .IF || term.op == .IF_CONST || term.op == .LOOP_CONST {
				operands, ok := ir.inst_operands(function, term^)
				if ok {
					condition: ir.Uniformity
					for arg in operands {
						condition = max(condition, uniformity_operand(arg, state.values))
					}
					// Do NOT clamp condition to block.region.scope: we prove
					// uniformity from the actual expression and control flow.
					outgoing = max(outgoing, condition)
				}
			}
			for edge in block.edges {
				target := ir.block_get(function, edge.target)
				flow := outgoing
				if header := state.reconverges[edge.target]; header != 0 {
					flow = state.entry_control[header]
				}
				changed = raise_uniformity(&state.control[edge.target], flow) || changed
				if !opt_dominates(state.cfg, edge.target, id) {
					changed = raise_uniformity(&state.entry_control[edge.target], flow) || changed
				}
				count := min(len(target.params), len(edge.arguments))
				for index in 0 ..< count {
					arg := edge.arguments[index]
					param := target.params[index]
					if slot, _, is_local := uniformity_local_slot(function, arg, state.values); is_local {
						changed = raise_uniformity(&state.slots[slot], .Thread) || changed
					}
					if state.invariant[param.value] {
						// Copy-collapsed block parameter: take the exact uniformity
						// of its unique canonical operand without branch control taint.
						u := uniformity_operand(state.canon[param.value], state.values)
						changed = raise_uniformity(&state.values[param.value], u) || changed
						if operand_dispatch_varying(state.canon[param.value], state.dispatch_varying) && !state.dispatch_varying[param.value] {
							state.dispatch_varying[param.value] = true
							changed = true
						}
						continue
					}
					u := uniformity_operand(arg, state.values)
					is_const_iv := term.op == .LOOP_CONST && len(block.edges) != 0 && edge.target == block.edges[0].target && index == 0
					if !is_const_iv {
						u = max(outgoing, u)
					}
					changed = raise_uniformity(&state.values[param.value], u) || changed
					if u > .Workgroup || operand_dispatch_varying(arg, state.dispatch_varying) {
						if !state.dispatch_varying[param.value] {
							state.dispatch_varying[param.value] = true
							changed = true
						}
					}
				}
			}
		}
		if changed { any_changed = true }
	}
	return any_changed
}

@(private)
uniformity_instruction :: proc(
	state: ^Uniformity_State,
	block_id: ir.Block_Id,
	op: ir.Op,
	operands: []ir.Operand,
	control: ir.Uniformity,
	func_index: map[^ir.Function]int,
	returns: []ir.Uniformity,
) -> (u: ir.Uniformity, dispatch_varying: bool) {
	mod, function := state.mod, state.function
	values := state.values

	if op == .CALL && len(operands) != 0 {
		if callee_id, is_func := operands[0].(ir.Func_Id); is_func {
			if target := ir.function_get(mod, callee_id); target != nil {
				if target.definition == .Primitive {
					if prim, has_prim := target.primitive.?; has_prim {
						return uniformity_instruction(state, block_id, prim, operands[1:], control, func_index, returns)
					}
				} else if target.definition == .Body && func_index != nil {
					if idx, found := func_index[target]; found {
						return max(control, returns[idx]), true
					}
				}
			}
		}
		return .Thread, true
	}

	#partial switch op {
	case .INPUT:
		if len(operands) != 0 {
			if kind, ok := operands[0].(ir.Context_Kind); ok && kind <= max(ir.Context_Kind) {
				// In Vulkan compute pipelines, SubgroupSize is uniform across the workgroup.
				if kind == .Simdgroup_Size && state.stage == .Compute { return .Workgroup, false }
				cu := ir.context_info(kind).uniformity
				return cu, kind == .Workgroup_Id || cu > .Workgroup
			}
		}
		return .Thread, true
	case .GLOBAL:
		return .Workgroup, false
	case .LOAD:
		if len(operands) > 0 {
			if ref, ok := ir.type_get(&mod.types, operand_type(mod, function, operands[0])).(ir.Ref); ok {
				#partial switch ref.space {
				case .Immediate, .Constant:
					return max(.Workgroup, uniformity_operand(operands[0], values)),
						operand_dispatch_varying(operands[0], state.dispatch_varying)
				case .Storage:
					if global_id, idx_u, is_global := uniformity_global_root(function, operands[0], values); is_global {
						if g, gok := ir.global_get(mod, global_id); gok {
							if g.access == .Read && !global_has_any_write(state.writes, global_id) {
								return max(.Workgroup, idx_u), true
							}
							if !global_may_write_for_block(state, global_id, block_id) {
								return max(.Workgroup, idx_u), true
							}
						}
					}
					return .Thread, true
				case .Workgroup:
					if global_id, idx_u, is_global := uniformity_global_root(function, operands[0], values); is_global {
						if !global_may_write_for_block(state, global_id, block_id) {
							return max(.Workgroup, idx_u), true
						}
					}
					return .Thread, true
				}
			}
		}
		return .Thread, true
	case .SIMDALL, .SIMDANY, .SIMDIALLEQUAL, .SIMDFALLEQUAL, .SIMDBALLEQUAL,
	     .SIMDBALLOT, .SIMDBALLOTLSB, .SIMDBALLOTMSB, .SIMDBROADCASTFIRST:
		return max(control, .Subgroup), true
	case .SIMDBALLOTCOUNT:
		if len(operands) >= 2 && is_group_reduce(mod, operands[1]) {
			return max(control, .Subgroup), true
		}
		return .Thread, true
	case .SIMDBROADCAST:
		if len(operands) == 2 {
			return max(control, .Subgroup, uniformity_operand(operands[1], values)), true
		}
		return .Thread, true
	case .SIMDIADD, .SIMDFADD, .SIMDIMUL, .SIMDFMUL, .SIMDIMIN, .SIMDUMIN, .SIMDFMIN,
	     .SIMDIMAX, .SIMDUMAX, .SIMDFMAX, .SIMDBAND, .SIMDBOR, .SIMDBXOR,
	     .SIMDLAND, .SIMDLOR, .SIMDBNE:
		// Unclustered .Reduce (GroupOperation == 0) yields the same result for
		// all active invocations in the subgroup.
		if len(operands) == 2 && is_group_reduce(mod, operands[1]) {
			return max(control, .Subgroup), true
		}
		return .Thread, true
	case .UNDEF, .ALLOCA, .IMGLOAD, .CALL_CONST, .SIMDELECT, .ISHELPERLANE:
		return .Thread, true
	}
	info := ir.op_info(op)
	if .Convergent in info.effects || .Impure in info.effects {
		return .Thread, true
	}
	result: ir.Uniformity
	dv := false
	for arg in operands {
		result = max(result, uniformity_operand(arg, values))
		if operand_dispatch_varying(arg, state.dispatch_varying) { dv = true }
	}
	return result, dv || result > .Workgroup
}

@(private)
operand_dispatch_varying :: proc(operand: ir.Operand, dispatch_varying: []bool) -> bool {
	if id, ok := operand.(ir.Value_Id); ok {
		if int(id) > 0 && int(id) < len(dispatch_varying) { return dispatch_varying[id] }
		return true
	}
	return false
}

@(private)
global_has_any_write :: proc(writes: Global_Writes, id: ir.Global_Id) -> bool {
	if int(id) <= 0 || int(id) >= len(writes.sites) { return true }
	return writes.escaped[id] || len(writes.sites[id]) != 0
}

// global_may_write_for_block reports whether any write to global `id` can
// execute in the same dispatch as `load_block`. A write in another arm of a
// dispatch-uniform `if` (e.g., uber-shader `op == 2` vs `op == 4` driven by
// push constants) cannot run in the same dispatch when neither block can reach
// the other.
@(private)
global_may_write_for_block :: proc(state: ^Uniformity_State, id: ir.Global_Id, load_block: ir.Block_Id) -> bool {
	if int(id) <= 0 || int(id) >= len(state.writes.sites) { return true }
	if state.writes.escaped[id] { return true }
	for site in state.writes.sites[id] {
		if site.function != state.function { return true }
		if !separated_by_dispatch_if(state, site.block, load_block) { return true }
	}
	return false
}

@(private)
separated_by_dispatch_if :: proc(state: ^Uniformity_State, a, b: ir.Block_Id) -> bool {
	if a == b || state.cfg.index[a] == 0 || state.cfg.index[b] == 0 { return false }
	// Find lowest common dominator of a and b.
	left, right := a, b
	for left != right {
		if state.cfg.index[left] > state.cfg.index[right] {
			left = state.cfg.idom[left]
		} else {
			right = state.cfg.idom[right]
		}
		if left == 0 || right == 0 { return false }
	}
	lca := left
	if lca == a || lca == b { return false }
	block := ir.block_get(state.function, lca)
	term := ir.inst_get(state.function, block.terminator)
	if term == nil || term.op != .IF || len(block.edges) != 2 { return false }
	args, ok := ir.inst_operands(state.function, term^)
	if !ok || len(args) == 0 { return false }
	if operand_dispatch_varying(args[0], state.dispatch_varying) { return false }
	e0 := block.edges[0].target
	e1 := block.edges[1].target
	in_arms := (opt_dominates(state.cfg, e0, a) && opt_dominates(state.cfg, e1, b)) ||
	           (opt_dominates(state.cfg, e1, a) && opt_dominates(state.cfg, e0, b))
	if !in_arms { return false }
	return !cfg_can_reach(state, a, b) && !cfg_can_reach(state, b, a)
}

@(private)
cfg_can_reach :: proc(state: ^Uniformity_State, from, target: ir.Block_Id) -> bool {
	visited := make([]bool, len(state.cfg.idom), state.scratch)
	stack := make([dynamic]ir.Block_Id, state.scratch)
	append(&stack, from)
	visited[from] = true
	for len(stack) != 0 {
		cur := pop(&stack)
		if cur == target { return true }
		for edge in ir.block_get(state.function, cur).edges {
			if edge.target == target { return true }
			if int(edge.target) > 0 && int(edge.target) < len(visited) && !visited[edge.target] {
				visited[edge.target] = true
				append(&stack, edge.target)
			}
		}
	}
	return false
}

@(private)
is_group_reduce :: proc(mod: ^ir.Module, operand: ir.Operand) -> bool {
	val, ok := static_index(mod, operand)
	return ok && val == 0
}

@(private)
collect_global_writes :: proc(mod: ^ir.Module, reached: []Reachable_Function, scratch: mem.Allocator) -> Global_Writes {
	cap_g := len(mod.globals) + 1
	writes := Global_Writes{
		sites = make([][dynamic]Global_Write_Site, cap_g, scratch),
		escaped = make([]bool, cap_g, scratch),
	}
	for i in 0 ..< cap_g {
		writes.sites[i].allocator = scratch
	}
	param_writes := compute_param_writes(mod, reached, scratch)
	for item in reached {
		function := item.function
		for block_id in item.blocks {
			block := ir.block_get(function, block_id)
			for inst_id in block.instructions {
				inst := ir.inst_get(function, inst_id)
				if inst == nil { continue }
				#partial switch inst.op {
				case .LOAD, .ACCESS, .GLOBAL:
					continue
				}
				operands, ok := ir.inst_operands(function, inst^)
				if !ok { continue }
				if inst.op == .CALL && len(operands) > 0 {
					if callee_id, is_func := operands[0].(ir.Func_Id); is_func {
						if callee := ir.function_get(mod, callee_id); callee != nil && callee.definition == .Body {
							if pflags, has_flags := param_writes[callee]; has_flags {
								for arg, arg_idx in operands[1:] {
									if g := uniformity_global_id(function, arg); g != 0 {
										if arg_idx >= len(pflags) || pflags[arg_idx] {
											append(&writes.sites[g], Global_Write_Site{function = function, block = block_id})
										}
									}
								}
								continue
							}
						}
					}
				}
				for operand in operands {
					if g := uniformity_global_id(function, operand); g != 0 {
						append(&writes.sites[g], Global_Write_Site{function = function, block = block_id})
					}
				}
			}
			for edge in block.edges {
				for arg in edge.arguments {
					if g := uniformity_global_id(function, arg); g != 0 {
						writes.escaped[g] = true
					}
				}
			}
		}
	}
	return writes
}

// compute_param_writes returns, for each reachable body function, a boolean
// slice indicating which entry parameters may be written (directly or via a
// nested call) or escaped through a block edge.
@(private)
compute_param_writes :: proc(
	mod: ^ir.Module,
	reached: []Reachable_Function,
	scratch: mem.Allocator,
) -> map[^ir.Function][]bool {
	result := make(map[^ir.Function][]bool, len(reached), scratch)
	for item in reached {
		entry := ir.block_get(item.function, item.function.entry)
		if entry == nil { continue }
		result[item.function] = make([]bool, len(entry.params), scratch)
	}
	param_index :: proc(function: ^ir.Function, operand: ir.Operand) -> int {
		entry := ir.block_get(function, function.entry)
		if entry == nil { return -1 }
		cur, is_val := operand.(ir.Value_Id)
		for is_val {
			def := ir.value_get(function, cur)
			if def.inst == 0 {
				if def.block == function.entry && def.param >= 0 && def.param < len(entry.params) {
					return def.param
				}
				return -1
			}
			inst := ir.inst_get(function, def.inst)
			if inst == nil || inst.op != .ACCESS { return -1 }
			args, ok := ir.inst_operands(function, inst^)
			if !ok || len(args) != 2 { return -1 }
			cur, is_val = args[0].(ir.Value_Id)
		}
		return -1
	}
	for changed := true; changed; {
		changed = false
		for item in reached {
			function := item.function
			flags, has := result[function]
			if !has || len(flags) == 0 { continue }
			for block_id in item.blocks {
				block := ir.block_get(function, block_id)
				for inst_id in block.instructions {
					inst := ir.inst_get(function, inst_id)
					if inst == nil { continue }
					#partial switch inst.op {
					case .LOAD, .ACCESS, .GLOBAL:
						continue
					}
					operands, ok := ir.inst_operands(function, inst^)
					if !ok { continue }
					if inst.op == .CALL && len(operands) > 0 {
						if callee_id, is_func := operands[0].(ir.Func_Id); is_func {
							if callee := ir.function_get(mod, callee_id); callee != nil && callee.definition == .Body {
								if cflags, ok_c := result[callee]; ok_c {
									for arg, arg_idx in operands[1:] {
										if pi := param_index(function, arg); pi >= 0 {
											if (arg_idx >= len(cflags) || cflags[arg_idx]) && !flags[pi] {
												flags[pi] = true
												changed = true
											}
										}
									}
									continue
								}
							}
						}
					}
					for operand in operands {
						if pi := param_index(function, operand); pi >= 0 && !flags[pi] {
							flags[pi] = true
							changed = true
						}
					}
				}
				for edge in block.edges {
					for arg in edge.arguments {
						if pi := param_index(function, arg); pi >= 0 && !flags[pi] {
							flags[pi] = true
							changed = true
						}
					}
				}
			}
		}
	}
	return result
}

@(private)
uniformity_global_id :: proc(function: ^ir.Function, operand: ir.Operand) -> ir.Global_Id {
	current, is_value := operand.(ir.Value_Id)
	for is_value {
		def := ir.value_get(function, current)
		if def.inst == 0 { return 0 }
		inst := ir.inst_get(function, def.inst)
		if inst == nil { return 0 }
		#partial switch inst.op {
		case .GLOBAL:
			operands, ok := ir.inst_operands(function, inst^)
			if !ok || len(operands) != 1 { return 0 }
			return operands[0].(ir.Global_Id) or_else 0
		case .ACCESS:
			operands, ok := ir.inst_operands(function, inst^)
			if !ok || len(operands) != 2 { return 0 }
			current, is_value = operands[0].(ir.Value_Id)
		case:
			return 0
		}
	}
	return 0
}

@(private)
uniformity_global_root :: proc(
	function: ^ir.Function,
	operand: ir.Operand,
	values: []ir.Uniformity,
) -> (global: ir.Global_Id, index: ir.Uniformity, ok: bool) {
	current, is_value := operand.(ir.Value_Id)
	for is_value {
		def := ir.value_get(function, current)
		if def.inst == 0 { return 0, .Const, false }
		inst := ir.inst_get(function, def.inst)
		if inst == nil { return 0, .Const, false }
		#partial switch inst.op {
		case .GLOBAL:
			operands, valid := ir.inst_operands(function, inst^)
			if !valid || len(operands) != 1 { return 0, .Const, false }
			g, is_global := operands[0].(ir.Global_Id)
			if !is_global { return 0, .Const, false }
			return g, index, true
		case .ACCESS:
			operands, valid := ir.inst_operands(function, inst^)
			if !valid || len(operands) != 2 { return 0, .Const, false }
			index = max(index, uniformity_operand(operands[1], values))
			current, is_value = operands[0].(ir.Value_Id)
		case:
			return 0, .Const, false
		}
	}
	return 0, .Const, false
}

@(private)
uniformity_local_slot :: proc(
	function: ^ir.Function,
	operand: ir.Operand,
	values: []ir.Uniformity,
) -> (slot: ir.Value_Id, index: ir.Uniformity, ok: bool) {
	current, is_value := operand.(ir.Value_Id)
	for is_value {
		def := ir.value_get(function, current)
		if def.inst == 0 { return 0, .Const, false }
		inst := ir.inst_get(function, def.inst)
		if inst == nil { return 0, .Const, false }
		#partial switch inst.op {
		case .ALLOCA:
			return current, index, true
		case .ACCESS:
			operands, valid := ir.inst_operands(function, inst^)
			if !valid || len(operands) != 2 { return 0, .Const, false }
			index = max(index, uniformity_operand(operands[1], values))
			current, is_value = operands[0].(ir.Value_Id)
		case:
			return 0, .Const, false
		}
	}
	return 0, .Const, false
}

@(private)
track_uniformity_slots :: proc(
	function: ^ir.Function,
	inst: ir.Inst,
	operands: []ir.Operand,
	values, slots: []ir.Uniformity,
	control: ir.Uniformity,
) -> bool {
	changed := false
	escaping := operands
	#partial switch inst.op {
	case .LOAD, .ACCESS, .ALLOCA:
		return false
	case .STORE:
		if len(operands) == 2 {
			if slot, idx_u, is_local := uniformity_local_slot(function, operands[0], values); is_local {
				changed = raise_uniformity(&slots[slot], max(idx_u, control, uniformity_operand(operands[1], values)))
			}
			escaping = operands[1:]
		}
	}
	for operand in escaping {
		if slot, _, is_local := uniformity_local_slot(function, operand, values); is_local {
			changed = raise_uniformity(&slots[slot], .Thread) || changed
		}
	}
	return changed
}

@(private)
raise_uniformity :: proc(current: ^ir.Uniformity, candidate: ir.Uniformity) -> bool {
	if candidate <= current^ { return false }
	current^ = candidate
	return true
}

@(private)
uniformity_operand :: proc(operand: ir.Operand, values: []ir.Uniformity) -> ir.Uniformity {
	if id, ok := operand.(ir.Value_Id); ok {
		if int(id) > 0 && int(id) < len(values) { return values[id] }
		return .Thread
	}
	return .Const
}

@(private)
seed_entry_params :: proc(mod: ^ir.Module, function: ^ir.Function, values: []ir.Uniformity, dispatch_varying: []bool, stage: ir.Stage) {
	entry_block := ir.block_get(function, function.entry)
	if entry_block == nil { return }
	sig, has_sig := ir.type_get(&mod.types, function.signature).(ir.Signature)
	for param, index in entry_block.params {
		u := param.uniformity
		dv := u > .Workgroup
		if has_sig && index < len(sig.contexts) {
			kind := sig.contexts[index].kind
			// In Vulkan compute pipelines, SubgroupSize is uniform across the workgroup.
			if kind == .Simdgroup_Size && stage == .Compute {
				u = .Workgroup
				dv = false
			} else if kind == .Workgroup_Id {
				dv = true
			}
		}
		values[param.value] = u
		dispatch_varying[param.value] = dv
	}
}

@(private)
uniformity_name :: proc(u: ir.Uniformity) -> string {
	switch u {
	case .Const:     return "const"
	case .Workgroup: return "workgroup"
	case .Subgroup:  return "subgroup"
	case .Thread:    return "thread"
	}
	return "unknown"
}
