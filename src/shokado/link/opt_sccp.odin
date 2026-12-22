package link

import "core:mem"
import "../ir"

@(private)
Opt_Propagation :: struct {
	uses: Opt_Uses,
	reached, queued: []bool,
	work: [dynamic]ir.Block_Id,
	seen: []bool,
	constants: []ir.Operand,
}

@(private)
opt_schedule :: proc(state: ^Opt_Propagation, block: ir.Block_Id) {
	if state.queued[block] { return }
	state.queued[block] = true
	append(&state.work, block)
}

@(private)
opt_meet :: proc(state: ^Opt_Propagation, value: ir.Value_Id, candidate: ir.Operand) {
	constant: ir.Operand
	if id, ok := candidate.(ir.Const_Id); ok { constant = id }
	if !state.seen[value] {
		state.seen[value] = true
		state.constants[value] = constant
		return
	}
	if state.constants[value] == nil || state.constants[value] == constant { return }
	state.constants[value] = nil
	for use in opt_uses_of(&state.uses, value) {
		if state.reached[use.block] { opt_schedule(state, use.block) }
	}
}

@(private)
opt_sccp :: proc(mod: ^ir.Module, function: ^ir.Function, cfg: Opt_CFG, scratch: mem.Allocator) {
	has_params := false
	for block in cfg.order[1:] {
		if len(ir.block_get(function, block).params) != 0 { has_params = true; break }
	}
	if !has_params { return }
	state := Opt_Propagation{
		uses = opt_uses(function, scratch),
		reached = make([]bool, len(cfg.index), scratch),
		queued = make([]bool, len(cfg.index), scratch),
		work = make([dynamic]ir.Block_Id, scratch),
		seen = make([]bool, len(function.values)+1, scratch),
		constants = make([]ir.Operand, len(function.values)+1, scratch),
	}
	opt_schedule(&state, function.entry)
	for at := 0; at < len(state.work); at += 1 {
		block_id := state.work[at]
		state.reached[block_id] = true
		state.queued[block_id] = false
		block := ir.block_get(function, block_id)
		for id in block.instructions {
			inst := ir.inst_get(function, id)
			if inst == nil || inst.result == 0 || inst.secondary_result != 0 || !instruction_pure(inst^) { continue }
			if state.seen[inst.result] && state.constants[inst.result] == nil { continue }
			args, _ := ir.inst_operands(function, inst^)
			resolved: [5]ir.Operand
			if len(args) > len(resolved) { continue }
			for arg, index in args { resolved[index] = opt_resolve(state.constants, arg) }
			result := opt_fold(mod, function, inst^, resolved[:len(args)])
			if result != nil && operand_type(mod, function, result) != inst.type { result = nil }
			opt_meet(&state, inst.result, result)
		}
		edges := block.edges
		if block.region.kind == .Selection {
			args, _ := ir.inst_operands(function, ir.inst_get(function, block.terminator)^)
			condition := opt_literal(mod, opt_resolve(state.constants, args[0]))
			if len(condition) == 1 {
				taken := int(condition[0] == 0)
				edges = edges[taken:][:1]
			}
		}
		for edge in edges {
			target := ir.block_get(function, edge.target)
			for arg, index in edge.arguments {
				opt_meet(&state, target.params[index].value, opt_resolve(state.constants, arg))
			}
			if !state.reached[edge.target] { opt_schedule(&state, edge.target) }
		}
	}
	opt_rewrite(function, state.constants)
	for constant, index in state.constants[1:] {
		if constant == nil { continue }
		if inst := function.values[index].inst; inst != 0 { ir.inst_erase(function, inst) }
	}
}
