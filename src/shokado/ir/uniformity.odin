package ir

import "core:mem"

// Uniformity_CFG is the read-only CFG view consumed by the shared
// intraprocedural uniformity analysis.
Uniformity_CFG :: struct {
	order: []Block_Id,
	index: []int,
	idom:  []Block_Id,
	preds: [][dynamic]Block_Id,
}

// Write_Site records one function and block that may mutate a global variable.
Write_Site :: struct {
	function: ^Function,
	block:    Block_Id,
}

// Global_Writes collects all possible write sites and escape flags per Global_Id.
Global_Writes :: struct {
	sites:   [][dynamic]Write_Site,
	escaped: []bool,
}

// Uniformity_Function pairs a function with the blocks to scan when collecting
// global write sites.
Uniformity_Function :: struct {
	function: ^Function,
	blocks:   []Block_Id,
}

// Uniformity_State holds the intraprocedural uniformity lattice and
// dispatch-divergence state for one function.
Uniformity_State :: struct {
	module:           ^Module,
	function:         ^Function,
	cfg:              Uniformity_CFG,
	reconverges:      []Block_Id,
	canon:            []Operand,
	invariant:        []bool,
	writes:           Global_Writes,
	scratch:          mem.Allocator,
	values:           []Uniformity,
	dispatch_varying: []bool,
	control:          []Uniformity,
	control_dv:       []bool,
	entry_control:    []Uniformity,
	entry_control_dv: []bool,
	slots:            []Uniformity,
	load_init:        []bool,
	stage:            Stage,
	is_compute_only:  bool,
	allow_external_barrier: bool,
}

// uniformity_dominates reports whether dominator dominates block in cfg.
uniformity_dominates :: proc(cfg: Uniformity_CFG, dominator, block: Block_Id) -> bool {
	if !valid_id(dominator, len(cfg.idom) - 1) || !valid_id(block, len(cfg.idom) - 1) { return false }
	if cfg.index[dominator] == 0 || cfg.index[block] == 0 { return dominator == block }
	cur := block
	for cfg.index[cur] > cfg.index[dominator] && cur != cfg.idom[cur] {
		cur = cfg.idom[cur]
	}
	return cur == dominator
}

uniformity_raise :: proc(current: ^Uniformity, candidate: Uniformity) -> bool {
	if candidate <= current^ { return false }
	current^ = candidate
	return true
}

uniformity_raise_dv :: proc(current: ^bool, candidate: bool) -> bool {
	if !candidate || current^ { return false }
	current^ = true
	return true
}

uniformity_operand :: proc(operand: Operand, values: []Uniformity) -> Uniformity {
	if id, ok := operand.(Value_Id); ok {
		if valid_id(id, len(values) - 1) { return values[id] }
		return .Thread
	}
	return .Const
}

uniformity_operand_dv :: proc(operand: Operand, dispatch_varying: []bool) -> bool {
	if id, ok := operand.(Value_Id); ok {
		if valid_id(id, len(dispatch_varying) - 1) { return dispatch_varying[id] }
		return true
	}
	return false
}

uniformity_name :: proc(u: Uniformity) -> string {
	switch u {
	case .Const:     return "const"
	case .Workgroup: return "workgroup"
	case .Subgroup:  return "subgroup"
	case .Thread:    return "thread"
	}
	return "unknown"
}

// uniformity_state_init prepares the intraprocedural uniformity state for one
// function, computing reconvergence headers, trivial-phi canonicalization, and
// definite-initialization facts for local ALLOCA slots.
uniformity_state_init :: proc(
	module: ^Module,
	function: ^Function,
	cfg: Uniformity_CFG,
	writes: Global_Writes,
	stage: Stage,
	is_compute_only: bool,
	scratch: mem.Allocator,
	allow_external_barrier := false,
) -> Uniformity_State {
	block_cap := len(cfg.idom)
	val_cap := len(function.values) + 1
	canon, invariant := uniformity_canonical_params(function, cfg, scratch)
	return Uniformity_State{
		module           = module,
		function         = function,
		cfg              = cfg,
		reconverges      = uniformity_reconverge(function, cfg, scratch),
		canon            = canon,
		invariant        = invariant,
		writes           = writes,
		scratch          = scratch,
		values           = make([]Uniformity, val_cap, scratch),
		dispatch_varying = make([]bool, val_cap, scratch),
		control          = make([]Uniformity, block_cap, scratch),
		control_dv       = make([]bool, block_cap, scratch),
		entry_control    = make([]Uniformity, block_cap, scratch),
		entry_control_dv = make([]bool, block_cap, scratch),
		slots            = make([]Uniformity, val_cap, scratch),
		load_init        = uniformity_compute_load_init(function, cfg, scratch),
		stage            = stage,
		is_compute_only  = is_compute_only,
		allow_external_barrier = allow_external_barrier,
	}
}

// uniformity_seed_entry_params seeds the entry block parameter uniformities and
// dispatch-varying flags from their declared parameter/context metadata.
uniformity_seed_entry_params :: proc(state: ^Uniformity_State) {
	entry_block := block_get(state.function, state.function.entry)
	if entry_block == nil { return }
	sig, has_sig := type_get(&state.module.types, state.function.signature).(Signature)
	for param, index in entry_block.params {
		u := param.uniformity
		dv := u > .Workgroup
		if has_sig {
			ctx_slot := index - len(sig.params)
			if ctx_slot >= 0 && ctx_slot < len(sig.contexts) {
				kind := sig.contexts[ctx_slot].kind
				// In Vulkan compute pipelines, SubgroupSize is uniform across the workgroup.
				if kind == .Simdgroup_Size && state.is_compute_only {
					u = .Workgroup
					dv = false
				} else if kind == .Workgroup_Id {
					dv = true
				}
			}
		}
		state.values[param.value] = u
		state.dispatch_varying[param.value] = dv
	}
}

// uniformity_reconverge computes the structured reconvergence header for each
// region merge block using postdominance within the header's dominated subtree.
uniformity_reconverge :: proc(function: ^Function, cfg: Uniformity_CFG, scratch: mem.Allocator) -> []Block_Id {
	count := len(cfg.idom)
	reconverges := make([]Block_Id, count, scratch)
	if len(cfg.order) == 0 || function.entry == 0 { return reconverges }

	postdominates := make([]bool, count, scratch)
	subtree_end := make([]int, count, scratch)
	for block, position in cfg.order {
		subtree_end[block] = position + 1
	}
	for position := len(cfg.order) - 1; position > 0; position -= 1 {
		block := cfg.order[position]
		if parent := cfg.idom[block]; parent != 0 && subtree_end[block] > subtree_end[parent] {
			subtree_end[parent] = subtree_end[block]
		}
	}
	for id in cfg.order {
		block := block_get(function, id)
		if block == nil || block.region.kind == .None || !valid_id(block.region.merge, count - 1) ||
		   !uniformity_dominates(cfg, id, block.region.merge) || cfg.index[block.region.merge] == 0 {
			continue
		}
		start := cfg.index[id] - 1
		end := subtree_end[id]
		for position := start; position < end; position += 1 {
			candidate := cfg.order[position]
			if uniformity_dominates(cfg, id, candidate) {
				postdominates[candidate] = true
			}
		}
		postdominates[block.region.merge] = true
		for changed := true; changed; {
			changed = false
			for index := end - 1; index >= start; index -= 1 {
				block_id := cfg.order[index]
				if !postdominates[block_id] || block_id == block.region.merge { continue }
				successors := block_get(function, block_id).edges
				all_reach := len(successors) != 0
				for edge in successors {
					all_reach = all_reach && valid_id(edge.target, count - 1) && postdominates[edge.target]
				}
				if !all_reach {
					postdominates[block_id] = false
					changed = true
				}
			}
		}
		if postdominates[id] { reconverges[block.region.merge] = id }
		for position := start; position < end; position += 1 {
			postdominates[cfg.order[position]] = false
		}
		postdominates[block.region.merge] = false
	}
	return reconverges
}

// uniformity_canonical_params computes the trivial-phi equivalence class for
// block parameters (Braun et al. 2013). When mem2reg threads unmodified locals
// through nested merge and loop blocks, a parameter may form a copy or a
// copy-cycle of a single operand `v` across all reachable incoming edges;
// those parameters have the exact value of `v` regardless of branch direction
// and must not be poisoned by control-flow divergence at merge edges.
uniformity_canonical_params :: proc(
	function: ^Function,
	cfg: Uniformity_CFG,
	scratch: mem.Allocator,
) -> (canon: []Operand, invariant: []bool) {
	val_cap := len(function.values) + 1
	canon = make([]Operand, val_cap, scratch)
	invariant = make([]bool, val_cap, scratch)
	Param_Ref :: struct {
		block: Block_Id,
		index: int,
		value: Value_Id,
	}
	params := make([dynamic]Param_Ref, scratch)
	for target_id in cfg.order {
		if target_id == function.entry { continue }
		target := block_get(function, target_id)
		if target == nil { continue }
		for param, index in target.params {
			if valid_id(param.value, val_cap - 1) {
				append(&params, Param_Ref{target_id, index, param.value})
			}
		}
	}
	if len(params) == 0 { return }

	resolve :: proc(canon: []Operand, op: Operand) -> Operand {
		cur := op
		for _ in 0 ..< len(canon) {
			vid, is_val := cur.(Value_Id)
			if !is_val || !valid_id(vid, len(canon) - 1) || canon[vid] == nil {
				return cur
			}
			cur = canon[vid]
		}
		return cur
	}

	for changed := true; changed; {
		changed = false
		for item in params {
			if canon[item.value] != nil { continue }
			seen := false
			same := true
			unique: Operand
			for pred_id in cfg.preds[item.block] {
				if cfg.index[pred_id] == 0 { continue }
				pred := block_get(function, pred_id)
				if pred == nil { continue }
				for edge in pred.edges {
					if edge.target != item.block || item.index >= len(edge.arguments) { continue }
					arg := resolve(canon, edge.arguments[item.index])
					if vid, is_val := arg.(Value_Id); is_val && vid == item.value { continue }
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
	for item in params {
		if canon[item.value] != nil {
			canon[item.value] = resolve(canon, item.value)
		}
	}
	return
}

// uniformity_compute_load_init runs a forward must-analysis over ALLOCA slots,
// intersecting initialized state at CFG joins. Returns a bool slice indexed by
// Inst_Id indicating whether a local LOAD reads from a definitely-initialized
// slot. Only whole-slot stores directly targeting the ALLOCA initialize it;
// partial stores through ACCESS chains do not.
uniformity_compute_load_init :: proc(
	function: ^Function,
	cfg: Uniformity_CFG,
	scratch: mem.Allocator,
) -> []bool {
	load_init := make([]bool, len(function.instructions) + 1, scratch)
	if len(cfg.order) == 0 { return load_init }

	slot_idx := make([]int, len(function.values) + 1, scratch)
	num_slots := 0
	for &item in slot_idx { item = -1 }
	for id in cfg.order {
		block := block_get(function, id)
		if block == nil { continue }
		for inst_id in block.instructions {
			inst := inst_get(function, inst_id)
			if inst == nil || inst.op != .ALLOCA || !valid_id(inst.result, len(slot_idx) - 1) { continue }
			if slot_idx[inst.result] < 0 {
				slot_idx[inst.result] = num_slots
				num_slots += 1
			}
		}
	}
	if num_slots == 0 { return load_init }

	words := (num_slots + 63) / 64
	last_mask: u64 = ~u64(0)
	if rem := num_slots % 64; rem != 0 {
		last_mask = (u64(1) << uint(rem)) - 1
	}
	block_cap := len(cfg.idom)
	out_init := make([]u64, block_cap * words, scratch)
	for id in cfg.order {
		if id == function.entry { continue }
		row := out_init[int(id) * words : (int(id) + 1) * words]
		for &w in row { w = ~u64(0) }
		row[words - 1] = last_mask
	}
	cur := make([]u64, words, scratch)

	slot_get :: proc(bits: []u64, idx: int) -> bool {
		return (bits[idx / 64] & (u64(1) << uint(idx % 64))) != 0
	}
	slot_set :: proc(bits: []u64, idx: int, val: bool) {
		mask := u64(1) << uint(idx % 64)
		if val { bits[idx / 64] |= mask } else { bits[idx / 64] &= ~mask }
	}

	for changed := true; changed; {
		changed = false
		for id in cfg.order {
			if id == function.entry {
				for &w in cur { w = 0 }
			} else {
				first := true
				for pred_id in cfg.preds[id] {
					if !valid_id(pred_id, block_cap - 1) || cfg.index[pred_id] == 0 { continue }
					prow := out_init[int(pred_id) * words : (int(pred_id) + 1) * words]
					if first {
						copy(cur, prow)
						first = false
					} else {
						for w in 0 ..< words { cur[w] &= prow[w] }
					}
				}
				if first {
					for &w in cur { w = 0 }
				}
			}
			block := block_get(function, id)
			if block == nil { continue }
			for inst_id in block.instructions {
				inst := inst_get(function, inst_id)
				if inst == nil { continue }
				operands, ok := inst_operands(function, inst^)
				if !ok { continue }
				#partial switch inst.op {
				case .ALLOCA:
					if valid_id(inst.result, len(slot_idx) - 1) && slot_idx[inst.result] >= 0 {
						slot_set(cur, slot_idx[inst.result], false)
					}
				case .STORE:
					if len(operands) == 2 {
						if slot, _, direct, is_local := uniformity_local_slot(function, operands[0], nil); is_local && direct {
							if s := slot_idx[slot]; s >= 0 {
								slot_set(cur, s, true)
							}
						}
					}
				case .LOAD:
					if len(operands) > 0 {
						if slot, _, _, is_local := uniformity_local_slot(function, operands[0], nil); is_local {
							if s := slot_idx[slot]; s >= 0 {
								load_init[inst_id] = slot_get(cur, s)
							}
						}
					}
				}
			}
			row := out_init[int(id) * words : (int(id) + 1) * words]
			for w in 0 ..< words {
				if row[w] != cur[w] {
					row[w] = cur[w]
					changed = true
				}
			}
		}
	}
	return load_init
}

// uniformity_solve runs the intraprocedural uniformity fixpoint on state and
// returns true if any value, block control, or dispatch-varying fact changed.
uniformity_solve :: proc(
	state: ^Uniformity_State,
	func_index: map[^Function]int = nil,
	returns: []Uniformity = nil,
	returns_dv: []bool = nil,
	has_return: []bool = nil,
) -> bool {
	function := state.function
	any_changed := false
	for changed := true; changed; {
		changed = false
		for id in state.cfg.order {
			block := block_get(function, id)
			if block == nil { continue }
			ctrl := state.control[id]
			ctrl_dv := state.control_dv[id]
			for inst_id in block.instructions {
				inst := inst_get(function, inst_id)
				if inst == nil { continue }
				operands, ok := inst_operands(function, inst^)
				if !ok { continue }
				changed = uniformity_track_slots(function, inst^, operands, state.values, state.slots, ctrl) || changed
				if inst.result == 0 { continue }
				u, dv := uniformity_instruction(state, id, inst_id, inst.op, operands, ctrl, ctrl_dv, func_index, returns, returns_dv, has_return)
				if inst.op == .LOAD && len(operands) > 0 {
					if slot, idx_u, _, is_local := uniformity_local_slot(function, operands[0], state.values); is_local {
						if state.load_init[inst_id] {
							u = max(state.slots[slot], idx_u)
						} else {
							u = .Thread
						}
						dv = true
					}
				}
				changed = uniformity_raise(&state.values[inst.result], u) || changed
				changed = uniformity_raise_dv(&state.dispatch_varying[inst.result], dv) || changed
				if inst.secondary_result != 0 {
					changed = uniformity_raise(&state.values[inst.secondary_result], u) || changed
					changed = uniformity_raise_dv(&state.dispatch_varying[inst.secondary_result], dv) || changed
				}
			}
			term := inst_get(function, block.terminator)
			if term == nil { continue }
			outgoing := ctrl
			outgoing_dv := ctrl_dv
			if term.op == .IF || term.op == .IF_CONST || term.op == .LOOP_CONST {
				if operands, ok := inst_operands(function, term^); ok {
					cond_u: Uniformity
					cond_dv := false
					for arg in operands {
						cond_u = max(cond_u, uniformity_operand(arg, state.values))
						cond_dv = cond_dv || uniformity_operand_dv(arg, state.dispatch_varying)
					}
					outgoing = max(outgoing, cond_u)
					outgoing_dv = outgoing_dv || cond_dv || cond_u > .Workgroup
				}
			}
			for edge in block.edges {
				target := block_get(function, edge.target)
				if target == nil { continue }
				flow := outgoing
				flow_dv := outgoing_dv
				if header := state.reconverges[edge.target]; header != 0 {
					flow = state.entry_control[header]
					flow_dv = state.entry_control_dv[header]
				}
				changed = uniformity_raise(&state.control[edge.target], flow) || changed
				changed = uniformity_raise_dv(&state.control_dv[edge.target], flow_dv) || changed
				if !uniformity_dominates(state.cfg, edge.target, id) {
					changed = uniformity_raise(&state.entry_control[edge.target], flow) || changed
					changed = uniformity_raise_dv(&state.entry_control_dv[edge.target], flow_dv) || changed
				}
				count := min(len(target.params), len(edge.arguments))
				for index in 0 ..< count {
					arg := edge.arguments[index]
					param := target.params[index]
					if slot, _, _, is_local := uniformity_local_slot(function, arg, state.values); is_local {
						changed = uniformity_raise(&state.slots[slot], .Thread) || changed
					}
					if state.invariant[param.value] {
						// Copy-collapsed block parameter: take the exact uniformity
						// of its unique canonical operand without branch control taint.
						u := uniformity_operand(state.canon[param.value], state.values)
						dv := uniformity_operand_dv(state.canon[param.value], state.dispatch_varying)
						changed = uniformity_raise(&state.values[param.value], u) || changed
						changed = uniformity_raise_dv(&state.dispatch_varying[param.value], dv) || changed
						continue
					}
					u := uniformity_operand(arg, state.values)
					dv := uniformity_operand_dv(arg, state.dispatch_varying)
					is_const_iv := term.op == .LOOP_CONST && len(block.edges) != 0 && edge.target == block.edges[0].target && index == 0
					if !is_const_iv {
						u = max(outgoing, u)
						dv = dv || outgoing_dv
					}
					changed = uniformity_raise(&state.values[param.value], u) || changed
					changed = uniformity_raise_dv(&state.dispatch_varying[param.value], dv || u > .Workgroup) || changed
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
	block_id: Block_Id,
	inst_id: Inst_Id,
	op: Op,
	operands: []Operand,
	control: Uniformity,
	control_dv: bool,
	func_index: map[^Function]int,
	returns: []Uniformity,
	returns_dv: []bool,
	has_return: []bool,
) -> (u: Uniformity, dispatch_varying: bool) {
	module, function := state.module, state.function
	values := state.values

	if op == .CALL && len(operands) != 0 {
		if callee_id, is_func := operands[0].(Func_Id); is_func {
			if target := function_get(module, callee_id); target != nil {
				if target.definition == .Primitive {
					if prim, has_prim := target.primitive.?; has_prim {
						return uniformity_instruction(state, block_id, inst_id, prim, operands[1:], control, control_dv, func_index, returns, returns_dv, has_return)
					}
				} else if target.definition == .Body && func_index != nil {
					if idx, found := func_index[target]; found {
						if has_return != nil && has_return[idx] {
							ru := max(control, returns[idx])
							rdv := control_dv || returns_dv[idx] || ru > .Workgroup
							return ru, rdv
						}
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
			if kind, ok := operands[0].(Context_Kind); ok && kind <= max(Context_Kind) {
				// In Vulkan compute pipelines, SubgroupSize is uniform across the workgroup.
				if kind == .Simdgroup_Size && state.is_compute_only { return .Workgroup, false }
				cu := context_info(kind).uniformity
				return cu, kind == .Workgroup_Id || cu > .Workgroup
			}
		}
		return .Thread, true
	case .GLOBAL:
		return .Workgroup, false
	case .LOAD:
		if len(operands) > 0 {
			if ref, ok := type_get(&module.types, uniformity_operand_type(module, function, operands[0])).(Ref); ok {
				#partial switch ref.space {
				case .Immediate, .Constant:
					return max(.Workgroup, uniformity_operand(operands[0], values)),
						uniformity_operand_dv(operands[0], state.dispatch_varying)
				case .Storage:
					if global_id, idx_u, is_global := uniformity_global_root(function, operands[0], values); is_global {
						if g, gok := global_get(module, global_id); gok {
							if g.access == .Read && !uniformity_global_has_any_write(state.writes, global_id) {
								return max(.Workgroup, idx_u), true
							}
							if !uniformity_global_may_write(state, global_id, block_id) {
								return max(.Workgroup, idx_u), true
							}
						}
					}
					return .Thread, true
				case .Workgroup:
					if global_id, idx_u, is_global := uniformity_global_root(function, operands[0], values); is_global {
						if g, gok := global_get(module, global_id); gok {
							if (g.zero_init || g.initializer != 0) && !uniformity_global_may_write(state, global_id, block_id) {
								return max(.Workgroup, idx_u), true
							}
						}
						if control <= .Workgroup && idx_u <= .Workgroup && uniformity_workgroup_load_sync(state, global_id, block_id, inst_id) {
							return .Workgroup, true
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
		if len(operands) >= 2 && uniformity_is_group_reduce(module, operands[1]) {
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
		if len(operands) == 2 && uniformity_is_group_reduce(module, operands[1]) {
			return max(control, .Subgroup), true
		}
		return .Thread, true
	case .UNDEF, .ALLOCA, .IMGLOAD, .CALL_CONST, .SIMDELECT, .ISHELPERLANE:
		return .Thread, true
	}
	info := op_info(op)
	if .Convergent in info.effects || .Impure in info.effects {
		return .Thread, true
	}
	result: Uniformity
	dv := false
	for arg in operands {
		result = max(result, uniformity_operand(arg, values))
		if uniformity_operand_dv(arg, state.dispatch_varying) { dv = true }
	}
	return result, dv || result > .Workgroup
}

@(private)
uniformity_operand_type :: proc(module: ^Module, function: ^Function, operand: Operand) -> Type_Id {
	#partial switch id in operand {
	case Value_Id: return value_get(function, id).type
	case Const_Id: return const_get(&module.constants, id).type
	case Type_Id:  return uniformity_generic_value_type(&module.types, function, id)
	}
	return 0
}

@(private)
uniformity_generic_value_type :: proc(types: ^Type_Table, function: ^Function, id: Type_Id) -> Type_Id {
	param, ok := type_get(types, id).(Generic_Param)
	if !ok { return 0 }
	type, is_value := param.constraint.(Type_Id)
	if !is_value { return 0 }
	signature, _ := type_get(types, function.signature).(Signature)
	for formal in signature.generics {
		if formal == id { return type }
	}
	return 0
}

@(private)
uniformity_is_group_reduce :: proc(module: ^Module, operand: Operand) -> bool {
	if idx, ok := operand.(Literal_Operand); ok {
		return idx == 0
	}
	if id, ok := operand.(Const_Id); ok {
		constant := const_get(&module.constants, id)
		literal, valid := constant.value.(Literal)
		if valid && len(literal.lanes) == 1 {
			return literal.lanes[0] == 0
		}
	}
	return false
}

@(private)
uniformity_global_has_any_write :: proc(writes: Global_Writes, id: Global_Id) -> bool {
	if !valid_id(id, len(writes.sites) - 1) { return true }
	return writes.escaped[id] || len(writes.sites[id]) != 0
}

@(private)
uniformity_global_may_write :: proc(state: ^Uniformity_State, id: Global_Id, load_block: Block_Id) -> bool {
	if !valid_id(id, len(state.writes.sites) - 1) { return true }
	if state.writes.escaped[id] { return true }
	for site in state.writes.sites[id] {
		if site.function != state.function { return true }
		if !uniformity_separated_by_dispatch_if(state, site.block, load_block) { return true }
	}
	return false
}

// uniformity_is_workgroup_memory_barrier reports whether inst executes a
// workgroup-scope memory barrier covering workgroup memory (0x100).
// Direct helper calls are checked to a bounded depth so barrier wrappers
// such as subgroups::wg_barrier() are recognized before inlining.
// In .Mixed verification, unresolved external calls may be barriers because
// their bodies are not linked yet. .Specialized verification requires bodies.
@(private)
uniformity_is_workgroup_memory_barrier :: proc(
	module: ^Module,
	function: ^Function,
	inst: ^Inst,
	allow_external := false,
	depth := 0,
) -> bool {
	if inst == nil { return false }
	operands, ok := inst_operands(function, inst^)
	if !ok { return false }
	if inst.op == .BARRIER {
		if len(operands) < 4 { return false }
		exec_scope, ok0 := operands[0].(Execution_Scope)
		mem_scope, ok1 := operands[1].(Execution_Scope)
		order, ok2 := operands[2].(Memory_Order)
		bits, ok3 := operands[3].(Literal_Operand)
		if !ok0 || !ok1 || !ok2 || !ok3 { return false }
		return exec_scope >= .Workgroup && mem_scope >= .Workgroup &&
			(order == .Acquire_Release || order == .Sequential) &&
			(u64(bits) & 0x100) != 0
	}
	if inst.op == .CALL && depth < 4 && len(operands) > 0 {
		callee_id, is_func := operands[0].(Func_Id)
		if !is_func { return false }
		callee := function_get(module, callee_id)
		if callee == nil || callee == function { return false }
		if callee.definition == .External { return allow_external }
		if callee.definition != .Body { return false }
		entry := block_get(callee, callee.entry)
		if entry == nil { return false }
		for cid in entry.instructions {
			if uniformity_is_workgroup_memory_barrier(module, callee, inst_get(callee, cid), allow_external, depth + 1) {
				return true
			}
		}
	}
	return false
}

@(private)
uniformity_inst_may_write_global :: proc(state: ^Uniformity_State, inst: ^Inst, global_id: Global_Id) -> bool {
	if inst == nil { return false }
	#partial switch inst.op {
	case .LOAD, .ACCESS, .GLOBAL:
		return false
	}
	operands, ok := inst_operands(state.function, inst^)
	if !ok { return false }
	start := 1 if inst.op == .CALL && len(operands) > 0 else 0
	for operand in operands[start:] {
		if uniformity_global_id(state.function, operand) == global_id {
			return true
		}
	}
	return false
}

@(private)
uniformity_block_has_workgroup_barrier :: proc(state: ^Uniformity_State, block_id: Block_Id) -> bool {
	if !valid_id(block_id, len(state.control) - 1) || state.control[block_id] > .Workgroup { return false }
	block := block_get(state.function, block_id)
	if block == nil { return false }
	for inst_id in block.instructions {
		if uniformity_is_workgroup_memory_barrier(state.module, state.function, inst_get(state.function, inst_id), state.allow_external_barrier) {
			return true
		}
	}
	return false
}

// uniformity_workgroup_load_sync reports whether every same-function write to
// global_id is separated from load_inst by a workgroup-uniform workgroup
// memory barrier (or a dispatch-uniform if). Escaped globals, empty write sets,
// and cross-function writes are rejected conservatively.
@(private)
uniformity_workgroup_load_sync :: proc(
	state: ^Uniformity_State,
	global_id: Global_Id,
	load_block: Block_Id,
	load_inst: Inst_Id,
) -> bool {
	if !valid_id(global_id, len(state.writes.sites) - 1) || state.writes.escaped[global_id] { return false }
	sites := state.writes.sites[global_id]
	if len(sites) == 0 { return false }

	visited := make([]bool, len(state.cfg.idom), state.scratch)
	stack := make([dynamic]Block_Id, state.scratch)

	for site in sites {
		if site.function != state.function { return false }
		if uniformity_separated_by_dispatch_if(state, site.block, load_block) { continue }
		sb := block_get(state.function, site.block)
		if sb == nil { return false }

		can_barrier := state.control[site.block] <= .Workgroup
		dirty := false
		for iid in sb.instructions {
			if site.block == load_block && iid == load_inst {
				if dirty { return false }
			}
			inst := inst_get(state.function, iid)
			if can_barrier && uniformity_is_workgroup_memory_barrier(state.module, state.function, inst, state.allow_external_barrier) {
				dirty = false
			} else if uniformity_inst_may_write_global(state, inst, global_id) {
				dirty = true
			}
		}
		if !dirty { continue }

		clear(&stack)
		for &v in visited { v = false }
		for edge in sb.edges {
			if valid_id(edge.target, len(visited) - 1) && !visited[edge.target] {
				visited[edge.target] = true
				append(&stack, edge.target)
			}
		}
		for len(stack) != 0 {
			cur := pop(&stack)
			if cur == load_block {
				lb := block_get(state.function, load_block)
				if lb == nil { return false }
				lb_can_barrier := state.control[load_block] <= .Workgroup
				saw_barrier := false
				for iid in lb.instructions {
					if iid == load_inst { break }
					if lb_can_barrier && uniformity_is_workgroup_memory_barrier(state.module, state.function, inst_get(state.function, iid), state.allow_external_barrier) {
						saw_barrier = true
						break
					}
				}
				if !saw_barrier { return false }
				continue
			}
			if uniformity_block_has_workgroup_barrier(state, cur) { continue }
			cb := block_get(state.function, cur)
			if cb == nil { continue }
			for edge in cb.edges {
				if valid_id(edge.target, len(visited) - 1) && !visited[edge.target] {
					visited[edge.target] = true
					append(&stack, edge.target)
				}
			}
		}
	}
	return true
}

@(private)
uniformity_separated_by_dispatch_if :: proc(state: ^Uniformity_State, a, b: Block_Id) -> bool {
	if a == b || !valid_id(a, len(state.cfg.idom) - 1) || !valid_id(b, len(state.cfg.idom) - 1) { return false }
	if state.cfg.index[a] == 0 || state.cfg.index[b] == 0 { return false }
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
	block := block_get(state.function, lca)
	term := inst_get(state.function, block.terminator)
	if term == nil || term.op != .IF || len(block.edges) != 2 { return false }
	args, ok := inst_operands(state.function, term^)
	if !ok || len(args) == 0 || uniformity_operand_dv(args[0], state.dispatch_varying) { return false }
	e0 := block.edges[0].target
	e1 := block.edges[1].target
	in_arms := (uniformity_dominates(state.cfg, e0, a) && uniformity_dominates(state.cfg, e1, b)) ||
	           (uniformity_dominates(state.cfg, e1, a) && uniformity_dominates(state.cfg, e0, b))
	if !in_arms { return false }
	return !uniformity_can_reach(state, a, b) && !uniformity_can_reach(state, b, a)
}

@(private)
uniformity_can_reach :: proc(state: ^Uniformity_State, from, target: Block_Id) -> bool {
	visited := make([]bool, len(state.cfg.idom), state.scratch)
	stack := make([dynamic]Block_Id, state.scratch)
	append(&stack, from)
	visited[from] = true
	for len(stack) != 0 {
		cur := pop(&stack)
		if cur == target { return true }
		block := block_get(state.function, cur)
		if block == nil { continue }
		for edge in block.edges {
			if edge.target == target { return true }
			if valid_id(edge.target, len(visited) - 1) && !visited[edge.target] {
				visited[edge.target] = true
				append(&stack, edge.target)
			}
		}
	}
	return false
}

// uniformity_collect_global_writes gathers every potential write site and escape
// across funcs. When ignore_external is true (mixed/unlinked verification),
// external declarations are skipped because their bodies are checked later.
uniformity_collect_global_writes :: proc(
	module: ^Module,
	funcs: []Uniformity_Function,
	ignore_external: bool,
	scratch: mem.Allocator,
) -> Global_Writes {
	cap_g := len(module.globals) + 1
	writes := Global_Writes{
		sites   = make([][dynamic]Write_Site, cap_g, scratch),
		escaped = make([]bool, cap_g, scratch),
	}
	for i in 0 ..< cap_g {
		writes.sites[i].allocator = scratch
	}
	param_writes := uniformity_compute_param_writes(module, funcs, scratch)
	for item in funcs {
		function := item.function
		if function == nil || function.definition != .Body { continue }
		for block_id in item.blocks {
			block := block_get(function, block_id)
			if block == nil { continue }
			for inst_id in block.instructions {
				inst := inst_get(function, inst_id)
				if inst == nil { continue }
				#partial switch inst.op {
				case .LOAD, .ACCESS, .GLOBAL:
					continue
				}
				operands, ok := inst_operands(function, inst^)
				if !ok { continue }
				if inst.op == .CALL || inst.op == .CALL_CONST {
					callee_id: Func_Id
					args_start := 0
					if inst.op == .CALL && len(operands) > 0 {
						callee_id, _ = operands[0].(Func_Id)
						args_start = 1
					} else if tpl, ok_tpl := inst.template.?; ok_tpl {
						callee_id = tpl.callee
					}
					if callee := function_get(module, callee_id); callee != nil {
						if callee.definition == .Body {
							if pflags, has_flags := param_writes[callee]; has_flags {
								for arg, arg_idx in operands[args_start:] {
									if g := uniformity_global_id(function, arg); valid_id(g, len(module.globals)) {
										if arg_idx >= len(pflags) || pflags[arg_idx] {
											append(&writes.sites[g], Write_Site{function, block_id})
										}
									}
								}
								continue
							}
						} else if ignore_external && callee.definition == .External {
							continue
						}
					}
				}
				for operand in operands {
					if g := uniformity_global_id(function, operand); valid_id(g, len(module.globals)) {
						append(&writes.sites[g], Write_Site{function, block_id})
					}
				}
			}
			for edge in block.edges {
				for arg in edge.arguments {
					if g := uniformity_global_id(function, arg); valid_id(g, len(module.globals)) {
						writes.escaped[g] = true
					}
				}
			}
		}
	}
	return writes
}

@(private)
uniformity_compute_param_writes :: proc(
	module: ^Module,
	funcs: []Uniformity_Function,
	scratch: mem.Allocator,
) -> map[^Function][]bool {
	result := make(map[^Function][]bool, len(funcs), scratch)
	for item in funcs {
		if item.function == nil || item.function.definition != .Body { continue }
		entry := block_get(item.function, item.function.entry)
		if entry == nil { continue }
		result[item.function] = make([]bool, len(entry.params), scratch)
	}
	param_index :: proc(function: ^Function, operand: Operand) -> int {
		entry := block_get(function, function.entry)
		if entry == nil { return -1 }
		cur, is_val := operand.(Value_Id)
		for steps := 0; is_val && steps <= len(function.values); steps += 1 {
			def := value_get(function, cur)
			if def.inst == 0 {
				if def.block == function.entry && def.param >= 0 && def.param < len(entry.params) {
					return def.param
				}
				return -1
			}
			inst := inst_get(function, def.inst)
			if inst == nil || inst.op != .ACCESS { return -1 }
			args, ok := inst_operands(function, inst^)
			if !ok || len(args) != 2 { return -1 }
			cur, is_val = args[0].(Value_Id)
		}
		return -1
	}
	for changed := true; changed; {
		changed = false
		for item in funcs {
			function := item.function
			if function == nil || function.definition != .Body { continue }
			flags, has := result[function]
			if !has || len(flags) == 0 { continue }
			for block_id in item.blocks {
				block := block_get(function, block_id)
				if block == nil { continue }
				for inst_id in block.instructions {
					inst := inst_get(function, inst_id)
					if inst == nil { continue }
					#partial switch inst.op {
					case .LOAD, .ACCESS, .GLOBAL:
						continue
					}
					operands, ok := inst_operands(function, inst^)
					if !ok { continue }
					if inst.op == .CALL || inst.op == .CALL_CONST {
						callee_id: Func_Id
						args_start := 0
						if inst.op == .CALL && len(operands) > 0 {
							callee_id, _ = operands[0].(Func_Id)
							args_start = 1
						} else if tpl, ok_tpl := inst.template.?; ok_tpl {
							callee_id = tpl.callee
						}
						if callee := function_get(module, callee_id); callee != nil && callee.definition == .Body {
							if cflags, ok_c := result[callee]; ok_c {
								for arg, arg_idx in operands[args_start:] {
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

// uniformity_global_id walks bounded ACCESS chains to find the root Global_Id.
uniformity_global_id :: proc(function: ^Function, operand: Operand) -> Global_Id {
	current, is_value := operand.(Value_Id)
	for steps := 0; is_value && steps <= len(function.values); steps += 1 {
		def := value_get(function, current)
		if def.inst == 0 { return 0 }
		inst := inst_get(function, def.inst)
		if inst == nil { return 0 }
		#partial switch inst.op {
		case .GLOBAL:
			operands, ok := inst_operands(function, inst^)
			if !ok || len(operands) != 1 { return 0 }
			return operands[0].(Global_Id) or_else 0
		case .ACCESS:
			operands, ok := inst_operands(function, inst^)
			if !ok || len(operands) != 2 { return 0 }
			current, is_value = operands[0].(Value_Id)
		case:
			return 0
		}
	}
	return 0
}

// uniformity_global_root walks bounded ACCESS chains to find the root Global_Id
// and the worst uniformity of any index operand along the way.
uniformity_global_root :: proc(
	function: ^Function,
	operand: Operand,
	values: []Uniformity,
) -> (global: Global_Id, index: Uniformity, ok: bool) {
	current, is_value := operand.(Value_Id)
	for steps := 0; is_value && steps <= len(function.values); steps += 1 {
		def := value_get(function, current)
		if def.inst == 0 { return 0, .Const, false }
		inst := inst_get(function, def.inst)
		if inst == nil { return 0, .Const, false }
		#partial switch inst.op {
		case .GLOBAL:
			operands, valid := inst_operands(function, inst^)
			if !valid || len(operands) != 1 { return 0, .Const, false }
			g, is_global := operands[0].(Global_Id)
			if !is_global { return 0, .Const, false }
			return g, index, true
		case .ACCESS:
			operands, valid := inst_operands(function, inst^)
			if !valid || len(operands) != 2 { return 0, .Const, false }
			index = max(index, uniformity_operand(operands[1], values))
			current, is_value = operands[0].(Value_Id)
		case:
			return 0, .Const, false
		}
	}
	return 0, .Const, false
}

// uniformity_local_slot walks bounded ACCESS chains to find the owning ALLOCA
// slot. `direct` is true when no ACCESS steps were traversed.
uniformity_local_slot :: proc(
	function: ^Function,
	operand: Operand,
	values: []Uniformity,
) -> (slot: Value_Id, index: Uniformity, direct: bool, ok: bool) {
	current, is_value := operand.(Value_Id)
	direct = true
	for steps := 0; is_value && steps <= len(function.values); steps += 1 {
		def := value_get(function, current)
		if def.inst == 0 { return 0, .Const, false, false }
		inst := inst_get(function, def.inst)
		if inst == nil { return 0, .Const, false, false }
		#partial switch inst.op {
		case .ALLOCA:
			return current, index, direct, true
		case .ACCESS:
			operands, valid := inst_operands(function, inst^)
			if !valid || len(operands) != 2 { return 0, .Const, false, false }
			if values != nil {
				index = max(index, uniformity_operand(operands[1], values))
			}
			direct = false
			current, is_value = operands[0].(Value_Id)
		case:
			return 0, .Const, false, false
		}
	}
	return 0, .Const, false, false
}

@(private)
uniformity_track_slots :: proc(
	function: ^Function,
	inst: Inst,
	operands: []Operand,
	values, slots: []Uniformity,
	control: Uniformity,
) -> bool {
	changed := false
	escaping := operands
	#partial switch inst.op {
	case .LOAD, .ACCESS, .ALLOCA:
		return false
	case .STORE:
		if len(operands) == 2 {
			if slot, idx_u, _, is_local := uniformity_local_slot(function, operands[0], values); is_local {
				changed = uniformity_raise(&slots[slot], max(idx_u, control, uniformity_operand(operands[1], values)))
			}
			escaping = operands[1:]
		}
	}
	for operand in escaping {
		if slot, _, _, is_local := uniformity_local_slot(function, operand, values); is_local {
			changed = uniformity_raise(&slots[slot], .Thread) || changed
		}
	}
	return changed
}

// uniformity_check_region_scope checks whether an explicit .Workgroup or
// .Subgroup region header executes under sufficiently uniform control flow and
// with a sufficiently uniform condition.
uniformity_check_region_scope :: proc(
	block: ^Block,
	term: ^Inst,
	operands: []Operand,
	values: []Uniformity,
	control: Uniformity,
) -> (eff_u: Uniformity, scope: Uniformity, bad: bool) {
	if block == nil || term == nil { return }
	scope = block.region.scope
	if scope != .Workgroup && scope != .Subgroup { return }
	if term.op != .IF && term.op != .IF_CONST && term.op != .LOOP_CONST { return }
	cond_u: Uniformity
	for arg in operands {
		cond_u = max(cond_u, uniformity_operand(arg, values))
	}
	eff_u = max(control, cond_u)
	return eff_u, scope, eff_u > scope
}

// uniformity_check_broadcast checks lane-index uniformity requirements for
// SIMDBROADCAST (<= .Subgroup) and QUADBROADCAST (== .Const).
uniformity_check_broadcast :: proc(
	inst: ^Inst,
	operands: []Operand,
	values: []Uniformity,
) -> (msg: string, bad: bool) {
	if inst == nil || len(operands) < 2 { return "", false }
	#partial switch inst.op {
	case .SIMDBROADCAST:
		if uniformity_operand(operands[1], values) > .Subgroup {
			return "simdbroadcast lane index must be subgroup-uniform", true
		}
	case .QUADBROADCAST:
		if uniformity_operand(operands[1], values) != .Const {
			return "quadbroadcast lane index must be constant", true
		}
	}
	return "", false
}
