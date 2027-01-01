package link

import "core:mem"
import "core:slice"
import "../ir"

@(private)
UNROLL_MAX_TRIP :: 8

@(private)
UNROLL_MAX_BODY_INSTS :: 32

@(private)
Unroll_Plan :: struct {
	header:              ir.Block_Id,
	head:                ir.Block_Id,
	work:                ir.Block_Id,
	leave:               ir.Block_Id, // 0 when head exits directly to merge.
	cont:                ir.Block_Id,
	merge:               ir.Block_Id,
	entry_src:           ir.Block_Id,
	entry_edge_idx:      int,
	work_edge_idx:       int,
	leave_edge_idx:      int,
	trip_count:          int,
	body_blocks:         []ir.Block_Id, // RPO order, excluding separate leave block.
	all_loop_blocks:     []ir.Block_Id, // Includes leave block if separate.
	in_loop:             []bool,
	header_params:       []ir.Value_Id,
	init_args:           []ir.Operand,
	back_args:           []ir.Operand,
}

@(private)
opt_unroll :: proc(mod: ^ir.Module, function: ^ir.Function, cfg: Opt_CFG, scratch: mem.Allocator) -> bool {
	any := false
	cur_cfg := cfg
	for {
		if !opt_unroll_one(mod, function, cur_cfg, scratch) { break }
		any = true
		cur_cfg = opt_cfg(function, scratch)
	}
	return any
}

@(private)
opt_unroll_one :: proc(mod: ^ir.Module, function: ^ir.Function, cfg: Opt_CFG, scratch: mem.Allocator) -> bool {
	#reverse for header in cfg.order {
		if ir.block_get(function, header).region.kind != .Loop { continue }
		plan, ok := opt_analyze_unroll(mod, function, cfg, header, scratch)
		if !ok { continue }
		opt_apply_unroll(function, plan, scratch)
		return true
	}
	return false
}

@(private)
opt_negate_icmp :: proc(op: ir.Op) -> (ir.Op, bool) {
	#partial switch op {
	case .ULT:  return .UGEQ, true
	case .ULEQ: return .UGT, true
	case .UGT:  return .ULEQ, true
	case .UGEQ: return .ULT, true
	case .ILT:  return .IGEQ, true
	case .ILEQ: return .IGT, true
	case .IGT:  return .ILEQ, true
	case .IGEQ: return .ILT, true
	case .IEQ:  return .INE, true
	case .INE:  return .IEQ, true
	}
	return .NOP, false
}

@(private)
opt_flip_icmp :: proc(op: ir.Op) -> (ir.Op, bool) {
	#partial switch op {
	case .ULT:  return .UGT, true
	case .ULEQ: return .UGEQ, true
	case .UGT:  return .ULT, true
	case .UGEQ: return .ULEQ, true
	case .ILT:  return .IGT, true
	case .ILEQ: return .IGEQ, true
	case .IGT:  return .ILT, true
	case .IGEQ: return .ILEQ, true
	case .IEQ:  return .IEQ, true
	case .INE:  return .INE, true
	}
	return .NOP, false
}

@(private)
opt_analyze_unroll :: proc(mod: ^ir.Module, function: ^ir.Function, cfg: Opt_CFG, header: ir.Block_Id,
                           scratch: mem.Allocator) -> (plan: Unroll_Plan, ok: bool) {
	header_block := ir.block_get(function, header)
	if .Dont_Unroll in header_block.region.loop_flags { return {}, false }
	merge := header_block.region.merge
	cont := header_block.region.continue_block
	if merge == 0 || cont == 0 || cfg.index[merge] == 0 || cfg.index[cont] == 0 { return {}, false }
	if len(header_block.edges) != 1 || len(header_block.params) == 0 { return {}, false }
	head := header_block.edges[0].target
	if head == 0 || head == merge || cfg.index[head] == 0 { return {}, false }

	num_blocks := len(function.blocks)
	in_loop := make([]bool, num_blocks + 1, scratch)
	all_loop := make([dynamic]ir.Block_Id, scratch)
	for b in cfg.order[cfg.index[header]-1:] {
		if opt_dominates(cfg, header, b) && !opt_dominates(cfg, merge, b) {
			in_loop[b] = true
			append(&all_loop, b)
		}
	}
	if !in_loop[header] || !in_loop[head] || !in_loop[cont] || in_loop[merge] { return {}, false }

	// Reject nested loops or non-selection structured regions inside the body.
	for b in all_loop {
		if b == header { continue }
		region := ir.block_get(function, b).region
		if region.kind == .None { continue }
		if region.kind != .Selection { return {}, false }
		if region.merge == 0 || !in_loop[region.merge] { return {}, false }
	}

	// Find single entry edge, single backedge (from cont -> header), and single exit edge (-> merge).
	entry_preds := 0
	entry_src: ir.Block_Id
	entry_edge_idx := 0
	back_preds := 0
	back_src: ir.Block_Id
	exits := 0
	exit_src: ir.Block_Id
	exit_edge_idx := 0
	for &block, idx in function.blocks {
		b := ir.Block_Id(idx + 1)
		if !in_loop[b] {
			for edge, ei in block.edges {
				if edge.target == header {
					entry_preds += 1
					entry_src = b
					entry_edge_idx = ei
				} else if in_loop[edge.target] {
					return {}, false
				}
			}
			continue
		}
		for edge, ei in block.edges {
			if edge.target == header {
				back_preds += 1
				back_src = b
			} else if !in_loop[edge.target] {
				if edge.target != merge { return {}, false }
				exits += 1
				exit_src = b
				exit_edge_idx = ei
			}
		}
	}
	if entry_preds != 1 || back_preds != 1 || back_src != cont || exits != 1 { return {}, false }
	cont_block := ir.block_get(function, cont)
	if cont_block.region.kind != .None || len(cont_block.edges) != 1 || cont_block.edges[0].target != header {
		return {}, false
	}

	// Require head to be the loop exit guard (IF -> work, leave).
	head_block := ir.block_get(function, head)
	head_term := ir.inst_get(function, head_block.terminator)
	if head_term == nil || head_block.region.kind != .Selection || head_term.op != .IF || len(head_block.edges) != 2 {
		return {}, false
	}
	work_edge_idx := -1
	leave_edge_idx := -1
	leave: ir.Block_Id
	if exit_src == head {
		if head_block.edges[1].target == merge {
			work_edge_idx, leave_edge_idx = 0, 1
		} else if head_block.edges[0].target == merge {
			work_edge_idx, leave_edge_idx = 1, 0
		} else {
			return {}, false
		}
	} else {
		if head_block.edges[1].target == exit_src {
			work_edge_idx, leave_edge_idx = 0, 1
		} else if head_block.edges[0].target == exit_src {
			work_edge_idx, leave_edge_idx = 1, 0
		} else {
			return {}, false
		}
		leave = exit_src
		leave_block := ir.block_get(function, leave)
		leave_term := ir.inst_get(function, leave_block.terminator)
		if leave_block.region.kind != .None || len(leave_block.edges) != 1 || leave_block.edges[0].target != merge {
			return {}, false
		}
		if len(leave_block.params) != 0 || len(cfg.preds[leave]) != 1 { return {}, false }
		if leave_term == nil || (leave_term.op != .BREAK && leave_term.op != .BR) { return {}, false }
		// Leave block may only reference header params and loop-invariant values.
		for inst_id in leave_block.instructions {
			if inst_id == leave_block.terminator { continue }
			inst := ir.inst_get(function, inst_id)
			if inst == nil { continue }
			args, _ := ir.inst_operands(function, inst^)
			for arg in args {
				if v, is_v := arg.(ir.Value_Id); is_v {
					def := ir.value_get(function, v)
					if in_loop[def.block] && !(def.block == header && def.inst == 0) { return {}, false }
				}
			}
		}
		for arg in leave_block.edges[0].arguments {
			if v, is_v := arg.(ir.Value_Id); is_v {
				def := ir.value_get(function, v)
				if in_loop[def.block] && !(def.block == header && def.inst == 0) { return {}, false }
			}
		}
	}
	work := head_block.edges[work_edge_idx].target
	if !in_loop[work] || work == header || work == merge || work == leave { return {}, false }
	if head_block.region.merge != work { return {}, false }
	cond_true_continues := work_edge_idx == 0

	// Unrolling drops the final exit-check evaluation of header and head, so
	// every non-terminator instruction in those blocks must be pure.
	for b in ([2]ir.Block_Id{header, head}) {
		blk := ir.block_get(function, b)
		for inst_id in blk.instructions {
			if inst_id == blk.terminator { continue }
			inst := ir.inst_get(function, inst_id)
			if inst == nil { continue }
			if ir.op_info(inst.op).effects != {} { return {}, false }
		}
	}

	// Check body instruction count and disallowed operations/terminators.
	body_insts := 0
	for b in all_loop {
		blk := ir.block_get(function, b)
		term := ir.inst_get(function, blk.terminator)
		if term == nil { return {}, false }
		#partial switch term.op {
		case .LOOP, .IF, .BR, .BREAK, .CONTINUE, .YIELD:
		case:
			return {}, false
		}
		if term.op == .CONTINUE {
			// Rewriting CONTINUE to BR after unrolling would jump out of an
			// enclosing selection past its merge block (invalid SPIR-V CFG).
			for sel in all_loop {
				if sel == header || sel == head { continue }
				region := ir.block_get(function, sel).region
				if region.kind != .Selection { continue }
				if opt_dominates(cfg, sel, b) && !opt_dominates(cfg, region.merge, b) {
					return {}, false
				}
			}
		}
		for inst_id in blk.instructions {
			if inst_id == blk.terminator { continue }
			inst := ir.inst_get(function, inst_id)
			if inst == nil { continue }
			#partial switch inst.op {
			case .ALLOCA, .CALL, .CALL_CONST, .LOOP, .LOOP_CONST, .IF_CONST, .LATCH_CONST:
				return {}, false
			}
			body_insts += 1
			if body_insts > UNROLL_MAX_BODY_INSTS { return {}, false }
		}
	}

	// Ensure no value defined inside the loop (other than header block params) is used outside.
	for &block, idx in function.blocks {
		b := ir.Block_Id(idx + 1)
		if in_loop[b] { continue }
		for inst_id in block.instructions {
			inst := ir.inst_get(function, inst_id)
			if inst == nil { continue }
			args, _ := ir.inst_operands(function, inst^)
			for arg in args {
				if v, is_v := arg.(ir.Value_Id); is_v {
					def := ir.value_get(function, v)
					if in_loop[def.block] && !(def.block == header && def.inst == 0) { return {}, false }
				}
			}
		}
		for edge in block.edges {
			for arg in edge.arguments {
				if v, is_v := arg.(ir.Value_Id); is_v {
					def := ir.value_get(function, v)
					if in_loop[def.block] && !(def.block == header && def.inst == 0) { return {}, false }
				}
			}
		}
	}

	// Analyze canonical induction variable and constant trip count.
	head_term_args, _ := ir.inst_operands(function, head_term^)
	if len(head_term_args) != 1 { return {}, false }
	cond_val, cond_is_val := head_term_args[0].(ir.Value_Id)
	if !cond_is_val { return {}, false }
	cmp_def := ir.value_get(function, cond_val)
	if cmp_def.inst == 0 || !in_loop[cmp_def.block] { return {}, false }
	cmp := ir.inst_get(function, cmp_def.inst)
	if cmp == nil { return {}, false }
	base_cmp_op := cmp.op
	if !cond_true_continues {
		neg_op, neg_ok := opt_negate_icmp(base_cmp_op)
		if !neg_ok { return {}, false }
		base_cmp_op = neg_op
	} else {
		if _, is_icmp := opt_negate_icmp(base_cmp_op); !is_icmp { return {}, false }
	}
	cmp_args, _ := ir.inst_operands(function, cmp^)
	if len(cmp_args) != 3 { return {}, false }
	cmp_type, has_type := cmp_args[0].(ir.Type_Id)
	if !has_type { return {}, false }
	scalar, is_scalar := ir.type_get(&mod.types, cmp_type).(ir.Scalar)
	if !is_scalar { return {}, false }
	sinfo := ir.scalar_info(scalar)
	if sinfo.class != .Sint && sinfo.class != .Uint { return {}, false }

	entry_args := ir.block_get(function, entry_src).edges[entry_edge_idx].arguments
	back_args := cont_block.edges[0].arguments
	if len(entry_args) != len(header_block.params) || len(back_args) != len(header_block.params) {
		return {}, false
	}

	trip_count := 0
	for param, p in header_block.params {
		if param.type != cmp_type { continue }
		eff_cmp_op := base_cmp_op
		bound_op: ir.Operand
		if cmp_args[1] == param.value {
			bound_op = cmp_args[2]
		} else if cmp_args[2] == param.value {
			flipped, flip_ok := opt_flip_icmp(eff_cmp_op)
			if !flip_ok { continue }
			eff_cmp_op = flipped
			bound_op = cmp_args[1]
		} else {
			continue
		}
		bound_lanes := opt_literal(mod, bound_op)
		init_lanes := opt_literal(mod, entry_args[p])
		if len(bound_lanes) != 1 || len(init_lanes) != 1 { continue }

		back_val, back_is_val := back_args[p].(ir.Value_Id)
		if !back_is_val { continue }
		step_def := ir.value_get(function, back_val)
		if step_def.inst == 0 || !in_loop[step_def.block] { continue }
		if !opt_dominates(cfg, step_def.block, cont) { continue }
		step_inst := ir.inst_get(function, step_def.inst)
		if step_inst == nil || (step_inst.op != .IADD && step_inst.op != .ISUB) || step_inst.type != cmp_type {
			continue
		}
		step_args, _ := ir.inst_operands(function, step_inst^)
		if len(step_args) != 2 { continue }
		step_const: ir.Operand
		if step_args[0] == param.value {
			step_const = step_args[1]
		} else if step_inst.op == .IADD && step_args[1] == param.value {
			step_const = step_args[0]
		} else {
			continue
		}
		step_lanes := opt_literal(mod, step_const)
		if len(step_lanes) != 1 { continue }
		step_val := step_lanes[0] & lane_mask(sinfo.bits)
		if step_val == 0 { continue }

		cur := init_lanes[0] & lane_mask(sinfo.bits)
		bound_val := bound_lanes[0] & lane_mask(sinfo.bits)
		trip := 0
		sim_ok := true
		for {
			cond, c_ok := opt_fold_lane(eff_cmp_op, scalar, {cur, bound_val, 0, 0})
			if !c_ok { sim_ok = false; break }
			if cond == 0 { break }
			trip += 1
			if trip > UNROLL_MAX_TRIP { sim_ok = false; break }
			next, n_ok := opt_fold_lane(step_inst.op, scalar, {cur, step_val, 0, 0})
			if !n_ok { sim_ok = false; break }
			cur = next
		}
		if sim_ok && trip >= 1 && trip <= UNROLL_MAX_TRIP {
			trip_count = trip
			break
		}
	}
	if trip_count == 0 { return {}, false }

	body_blocks := make([dynamic]ir.Block_Id, 0, len(all_loop), scratch)
	for b in all_loop {
		if b == leave { continue }
		append(&body_blocks, b)
	}
	header_params := make([]ir.Value_Id, len(header_block.params), scratch)
	for param, p in header_block.params { header_params[p] = param.value }

	return Unroll_Plan{
		header          = header,
		head            = head,
		work            = work,
		leave           = leave,
		cont            = cont,
		merge           = merge,
		entry_src       = entry_src,
		entry_edge_idx  = entry_edge_idx,
		work_edge_idx   = work_edge_idx,
		leave_edge_idx  = leave_edge_idx,
		trip_count      = trip_count,
		body_blocks     = body_blocks[:],
		all_loop_blocks = all_loop[:],
		in_loop         = in_loop,
		header_params   = header_params,
		init_args       = slice.clone(entry_args, scratch),
		back_args       = slice.clone(back_args, scratch),
	}, true
}

@(private)
unroll_map_operand :: proc(value_map: []ir.Operand, op: ir.Operand) -> ir.Operand {
	if v, ok := op.(ir.Value_Id); ok && int(v) < len(value_map) && value_map[v] != nil {
		return value_map[v]
	}
	return op
}

@(private)
unroll_clone_inst :: proc(function: ^ir.Function, dst_block: ir.Block_Id, orig_inst: ir.Inst,
                          value_map: []ir.Operand, scratch: mem.Allocator) {
	orig_args, _ := ir.inst_operands(function, orig_inst)
	mapped := make([]ir.Operand, len(orig_args), scratch)
	for arg, i in orig_args { mapped[i] = unroll_map_operand(value_map, arg) }
	builder := ir.Builder{
		function    = function,
		block       = dst_block,
		math        = orig_inst.math,
		math_policy = orig_inst.math_policy,
		span        = orig_inst.span,
	}
	new_id := ir.builder_emit(&builder, orig_inst.op, orig_inst.type, mapped, orig_inst.secondary_type)
	built := ir.inst_get(function, new_id)
	if orig_inst.template != nil { built.template = orig_inst.template }
	if orig_inst.result != 0 { value_map[orig_inst.result] = built.result }
	if orig_inst.secondary_result != 0 { value_map[orig_inst.secondary_result] = built.secondary_result }
}

@(private)
opt_apply_unroll :: proc(function: ^ir.Function, plan: Unroll_Plan, scratch: mem.Allocator) {
	orig_num_blocks := len(function.blocks)
	orig_num_values := len(function.values)
	num_params := len(plan.header_params)

	// Snapshot original loop block metadata before mutating function.blocks / instructions.
	Orig_Block_Copy :: struct {
		id:           ir.Block_Id,
		span:         ir.Span_Id,
		region:       ir.Region,
		params:       []ir.Block_Param,
		insts:        []ir.Inst_Id,
		terminator:   ir.Inst_Id,
		term_op:      ir.Op,
		term_math:    ir.Math_Flags,
		term_policy:  ir.Math_Policy,
		term_span:    ir.Span_Id,
		edges:        []ir.Edge,
	}
	snapshot_block :: proc(function: ^ir.Function, id: ir.Block_Id, scratch: mem.Allocator) -> Orig_Block_Copy {
		blk := ir.block_get(function, id)
		term := ir.inst_get(function, blk.terminator)
		edges := make([]ir.Edge, len(blk.edges), scratch)
		for edge, i in blk.edges {
			edges[i] = {edge.target, slice.clone(edge.arguments, scratch)}
		}
		insts := make([dynamic]ir.Inst_Id, 0, len(blk.instructions), scratch)
		for iid in blk.instructions {
			if iid != blk.terminator { append(&insts, iid) }
		}
		return Orig_Block_Copy{
			id          = id,
			span        = blk.span,
			region      = blk.region,
			params      = slice.clone(blk.params[:], scratch),
			insts       = insts[:],
			terminator  = blk.terminator,
			term_op     = term.op,
			term_math   = term.math,
			term_policy = term.math_policy,
			term_span   = term.span,
			edges       = edges,
		}
	}

	copies := make([]Orig_Block_Copy, len(plan.body_blocks), scratch)
	for b, i in plan.body_blocks {
		copies[i] = snapshot_block(function, b, scratch)
	}
	leave_copy: Orig_Block_Copy
	if plan.leave != 0 {
		leave_copy = snapshot_block(function, plan.leave, scratch)
	}

	value_map := make([]ir.Operand, orig_num_values + 1, scratch)
	block_map := make([]ir.Block_Id, orig_num_blocks + 1, scratch)
	current_args := slice.clone(plan.init_args, scratch)
	next_args := make([]ir.Operand, num_params, scratch)

	first_entry_block: ir.Block_Id
	prev_cont_cloned: ir.Block_Id

	for iter in 0 ..< plan.trip_count {
		mem.zero_slice(value_map)
		mem.zero_slice(block_map)
		for p in 0 ..< num_params {
			value_map[plan.header_params[p]] = current_args[p]
		}

		// Allocate cloned blocks for this iteration.
		for &c in copies {
			builder := ir.Builder{function = function, span = c.span}
			new_b := ir.builder_block(&builder)
			block_map[c.id] = new_b
		}
		// Clone block parameters for all non-header blocks.
		for &c in copies {
			if c.id == plan.header { continue }
			builder := ir.Builder{function = function, block = block_map[c.id]}
			for param in c.params {
				builder.span = param.span
				new_val := ir.builder_param(&builder, param.type, param.uniformity)
				value_map[param.value] = new_val
			}
		}
		// Clone instructions in RPO order so defs always precede uses.
		for &c in copies {
			dst_b := block_map[c.id]
			for iid in c.insts {
				orig_inst := function.instructions[iid-1]
				if orig_inst.tombstone { continue }
				unroll_clone_inst(function, dst_b, orig_inst, value_map, scratch)
			}
		}
		// Emit terminators for each cloned block (except cont, connected below).
		for &c in copies {
			dst_b := block_map[c.id]
			builder := ir.Builder{
				function    = function,
				block       = dst_b,
				math        = c.term_math,
				math_policy = c.term_policy,
				span        = c.term_span,
			}
			if c.id == plan.header {
				args := make([]ir.Operand, len(c.edges[0].arguments), scratch)
				for arg, i in c.edges[0].arguments { args[i] = unroll_map_operand(value_map, arg) }
				ir.builder_terminate(&builder, .BR, edges = {{block_map[plan.head], args}})
			} else if c.id == plan.head {
				edge := c.edges[plan.work_edge_idx]
				args := make([]ir.Operand, len(edge.arguments), scratch)
				for arg, i in edge.arguments { args[i] = unroll_map_operand(value_map, arg) }
				ir.builder_terminate(&builder, .BR, edges = {{block_map[plan.work], args}})
			} else if c.id == plan.cont {
				for p in 0 ..< num_params {
					next_args[p] = unroll_map_operand(value_map, plan.back_args[p])
				}
			} else {
				new_op := c.term_op
				if new_op == .CONTINUE { new_op = .BR }
				orig_term := function.instructions[c.terminator-1]
				orig_term_args, _ := ir.inst_operands(function, orig_term)
				mapped_term_args := make([]ir.Operand, len(orig_term_args), scratch)
				for arg, i in orig_term_args { mapped_term_args[i] = unroll_map_operand(value_map, arg) }
				mapped_edges := make([]ir.Edge, len(c.edges), scratch)
				for edge, ei in c.edges {
					eargs := make([]ir.Operand, len(edge.arguments), scratch)
					for arg, ai in edge.arguments { eargs[ai] = unroll_map_operand(value_map, arg) }
					mapped_edges[ei] = {block_map[edge.target], eargs}
				}
				new_region := c.region
				if new_region.merge != 0 { new_region.merge = block_map[new_region.merge] }
				if new_region.continue_block != 0 { new_region.continue_block = block_map[new_region.continue_block] }
				ir.builder_terminate(&builder, new_op, mapped_term_args, mapped_edges, new_region)
			}
		}

		iter_entry := block_map[plan.header]
		if iter == 0 {
			first_entry_block = iter_entry
		} else {
			prev_builder := ir.Builder{function = function, block = prev_cont_cloned}
			ir.builder_terminate(&prev_builder, .BR, edges = {{target = iter_entry}})
		}
		prev_cont_cloned = block_map[plan.cont]
		copy(current_args, next_args)
	}

	// Final exit: bind header_params to the final post-loop values.
	mem.zero_slice(value_map)
	for p in 0 ..< num_params {
		value_map[plan.header_params[p]] = current_args[p]
	}
	if plan.leave != 0 {
		builder := ir.Builder{function = function, span = leave_copy.span}
		final_leave := ir.builder_block(&builder)
		for iid in leave_copy.insts {
			orig_inst := function.instructions[iid-1]
			if orig_inst.tombstone { continue }
			unroll_clone_inst(function, final_leave, orig_inst, value_map, scratch)
		}
		merge_edge := leave_copy.edges[0]
		mapped_args := make([]ir.Operand, len(merge_edge.arguments), scratch)
		for arg, i in merge_edge.arguments { mapped_args[i] = unroll_map_operand(value_map, arg) }
		builder.block = final_leave
		builder.span = leave_copy.term_span
		ir.builder_terminate(&builder, .BR, edges = {{plan.merge, mapped_args}})

		prev_builder := ir.Builder{function = function, block = prev_cont_cloned}
		ir.builder_terminate(&prev_builder, .BR, edges = {{target = final_leave}})
	} else {
		head_blk := ir.block_get(function, plan.head)
		merge_edge := head_blk.edges[plan.leave_edge_idx]
		mapped_args := make([]ir.Operand, len(merge_edge.arguments), scratch)
		for arg, i in merge_edge.arguments { mapped_args[i] = unroll_map_operand(value_map, arg) }
		prev_builder := ir.Builder{function = function, block = prev_cont_cloned}
		ir.builder_terminate(&prev_builder, .BR, edges = {{plan.merge, mapped_args}})
	}

	// Redirect preheader edge to first unrolled iteration (no args needed).
	entry_blk := ir.block_get(function, plan.entry_src)
	entry_blk.edges[plan.entry_edge_idx].target = first_entry_block
	entry_blk.edges[plan.entry_edge_idx].arguments = nil

	// Update any outside block whose structured merge happened to be the old header.
	for idx in 0 ..< orig_num_blocks {
		b := ir.Block_Id(idx + 1)
		if plan.in_loop[b] { continue }
		if function.blocks[idx].region.merge == plan.header {
			function.blocks[idx].region.merge = first_entry_block
		}
	}

	// Rewrite external uses of old header params to final exit-time values.
	for idx in 0 ..< orig_num_blocks {
		b := ir.Block_Id(idx + 1)
		if plan.in_loop[b] { continue }
		blk := &function.blocks[idx]
		for iid in blk.instructions {
			inst := ir.inst_get(function, iid)
			if inst == nil { continue }
			args, _ := ir.inst_operands(function, inst^)
			for &arg in args { arg = unroll_map_operand(value_map, arg) }
		}
		for &edge in blk.edges {
			for &arg in edge.arguments { arg = unroll_map_operand(value_map, arg) }
		}
	}

	// Remove original loop blocks and compact block IDs.
	remap := make([]ir.Block_Id, len(function.blocks) + 1, scratch)
	count := 0
	for block, idx in function.blocks {
		old_id := ir.Block_Id(idx + 1)
		if old_id <= ir.Block_Id(orig_num_blocks) && plan.in_loop[old_id] {
			for iid in block.instructions { function.instructions[iid-1].tombstone = true }
			continue
		}
		function.blocks[count] = block
		count += 1
		remap[old_id] = ir.Block_Id(count)
	}
	resize(&function.blocks, count)
	function.entry = remap[function.entry]
	for &value in function.values {
		if value.block == 0 { continue }
		value.block = remap[value.block]
		if value.block == 0 { value = {} }
	}
	for &block in function.blocks {
		if block.region.merge != 0 { block.region.merge = remap[block.region.merge] }
		if block.region.continue_block != 0 { block.region.continue_block = remap[block.region.continue_block] }
		for &edge in block.edges { edge.target = remap[edge.target] }
	}
}
