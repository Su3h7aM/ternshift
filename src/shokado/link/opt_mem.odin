package link

import "core:mem"
import "../ir"

@(private)
opt_call_order :: proc(mod: ^ir.Module, scratch: mem.Allocator) -> ([]ir.Func_Id, [][dynamic]ir.Func_Id) {
	count := len(mod.functions)+1
	callers := make([][dynamic]ir.Func_Id, count, scratch)
	pending := make([]int, count, scratch)
	ready := make([dynamic]ir.Func_Id, scratch)
	for function, index in mod.functions {
		caller := ir.Func_Id(index+1)
		for inst in function.instructions {
			if inst.tombstone || inst.op != .CALL { continue }
			args, _ := ir.inst_operands(function, inst)
			callee := args[0].(ir.Func_Id)
			callers[callee].allocator = scratch
			append(&callers[callee], caller)
			pending[caller] += 1
		}
		if pending[caller] == 0 { append(&ready, caller) }
	}
	for at := 0; at < len(ready); at += 1 {
		for user in callers[ready[at]] {
			pending[user] -= 1
			if pending[user] == 0 { append(&ready, user) }
		}
	}
	return ready[:], callers
}

@(private)
OPT_MAX_FORCED_INLINE_EXPANSION :: 65536

@(private)
opt_inline :: proc(mod: ^ir.Module, order: []ir.Func_Id, callers: [][dynamic]ir.Func_Id) {
	arena: mem.Dynamic_Arena
	mem.dynamic_arena_init(&arena, context.allocator, context.allocator)
	defer mem.dynamic_arena_destroy(&arena)
	scratch := mem.dynamic_arena_allocator(&arena)
	ready_body := make([]bool, len(callers), scratch)
	structured := make([]bool, len(callers), scratch)
	structured_loops := make([]bool, len(callers), scratch)
	forced_budget := OPT_MAX_FORCED_INLINE_EXPANSION
	for caller in order {
		function := ir.function_get(mod, caller)
		if function.definition == .Body && function.mode == .Specialized {
			opt_inline_body(mod, function, callers, ready_body, structured, structured_loops, &forced_budget, scratch)
			ready_body[caller] = true
			structured[caller] = opt_inline_structured(function, scratch)
			structured_loops[caller] = opt_inline_structured(function, scratch, true)
		}
	}
}

@(private)
opt_inline_body :: proc(mod: ^ir.Module, function: ^ir.Function, callers: [][dynamic]ir.Func_Id, ready, structured, structured_loops: []bool,
                        forced_budget: ^int, scratch: mem.Allocator) {
	budget := 4096
	order := make([dynamic]ir.Inst_Id, scratch)
	replacements := make([dynamic]ir.Operand, len(function.values)+1, scratch)
	for &block, index in function.blocks {
		clear(&order)
		count := len(block.instructions)
		for slot in 0..<count {
			id := block.instructions[slot]
			append(&order, id)
			call := ir.inst_get(function, id)
			if call == nil || call.op != .CALL { continue }
			args, _ := ir.inst_operands(function, call^)
			callee_id := args[0].(ir.Func_Id)
			callee := ir.function_get(mod, callee_id)
			if !ready[callee_id] || len(callee.blocks) != 1 { continue }
			body := &callee.blocks[0]
			term := ir.inst_get(callee, body.terminator)
			if term.op != .RETURN { continue }
			cost := len(body.instructions)-1
			// A call whose pointer argument is not a memory object declaration
			// (an ACCESS/SLOT sub-pointer) is invalid SPIR-V after lowering no
			// matter the callee, so it inlines regardless of budget and size.
			forced := opt_pointer_argument_call(mod, function, args)
			if !forced {
				if cost > budget || !opt_inline_size(mod, callee, cost, len(callers[callee_id])) { continue }
				if ir.Block_Id(index+1) != function.entry && opt_has_alloca(callee, body.instructions[:]) { continue }
				budget -= cost
			} else {
				if cost > forced_budget^ { continue }
				if ir.Block_Id(index+1) != function.entry && opt_has_alloca(callee, body.instructions[:]) { continue }
				forced_budget^ -= cost
			}
			builder := ir.Builder{function = function, block = ir.Block_Id(index+1)}
			terminator := block.terminator
			block.terminator = 0
			result := opt_inline_call(&builder, callee, body, args[1:], scratch)
			block.terminator = terminator
			resize(&replacements, len(function.values)+1)
			call = ir.inst_get(function, id)
			if call.result != 0 { replacements[call.result] = result }
			ir.inst_erase(function, id)
			append(&order, ..block.instructions[count:])
			resize(&block.instructions, count)
		}
		resize(&block.instructions, len(order))
		copy(block.instructions[:], order[:])
	}
	opt_rewrite(function, replacements[:])
	ir.function_compact(function, scratch)
	initial_blocks := len(function.blocks)
	for index in 0..<initial_blocks {
		block_id := ir.Block_Id(index+1)
		for {
			block := ir.block_get(function, block_id)
			if block.region.kind == .Loop { break }
			continuation: ir.Block_Id
			for id, slot in block.instructions {
				call := ir.inst_get(function, id)
				if call.op != .CALL { continue }
				args, _ := ir.inst_operands(function, call^)
				callee_id := args[0].(ir.Func_Id)
				// Forced inlining (see opt_pointer_argument_call) also applies
				// to callees with loops, which the size heuristic and the
				// loop-free structured check would otherwise skip.
				forced := opt_pointer_argument_call(mod, function, args)
				if forced {
					if !structured_loops[callee_id] { continue }
					callee := ir.function_get(mod, callee_id)
					cost := len(callee.instructions)+2
					if cost > forced_budget^ { continue }
					if opt_has_alloca(function, block.instructions[slot+1:]) { continue }
					callee_has_alloca := false
					for inst in callee.instructions { if !inst.tombstone && inst.op == .ALLOCA { callee_has_alloca = true; break } }
					if callee_has_alloca && ir.Block_Id(index+1) != function.entry { continue }
					forced_budget^ -= cost
					continuation = opt_inline_cfg(function, block_id, slot, callee, args[1:], scratch)
					break
				}
				if budget <= 0 { break }
				if !structured[callee_id] { continue }
				callee := ir.function_get(mod, callee_id)
				cost := len(callee.instructions)+2
				if cost > budget || !opt_inline_size(mod, callee, cost, len(callers[callee_id])) { continue }
				if opt_has_alloca(function, block.instructions[slot+1:]) { continue }
				budget -= cost
				continuation = opt_inline_cfg(function, block_id, slot, callee, args[1:], scratch)
				break
			}
			if continuation == 0 { break }
			block_id = continuation
		}
	}
	if len(function.blocks) != initial_blocks { opt_order_blocks(function, scratch) }
}

// opt_arg_is_memory_object reports whether a value used as a pointer operand
// lowers to a SPIR-V memory object declaration (OpVariable or
// OpFunctionParameter). ALLOCA and GLOBAL results and entry-block parameters
// do. ACCESS and SLOT results lower to OpAccessChain, and non-entry block
// parameters to OpPhi, neither of which is a memory object declaration.
@(private)
opt_arg_is_memory_object :: proc(function: ^ir.Function, value: ir.Value_Id) -> bool {
	def := ir.value_get(function, value)
	if def.inst == 0 { return def.block == function.entry }
	inst := ir.inst_get(function, def.inst)
	return inst != nil && (inst.op == .ALLOCA || inst.op == .GLOBAL)
}

// opt_pointer_argument_call reports whether a call passes a pointer argument
// that is not a memory object declaration. SPIR-V rejects such operands to
// OpFunctionCall outright, so the callee must be inlined to stay valid.
// args[0] is the callee Func_Id, as in a CALL instruction's operands.
@(private)
opt_pointer_argument_call :: proc(mod: ^ir.Module, function: ^ir.Function, args: []ir.Operand) -> bool {
	for operand in args[1:] {
		value, ok := operand.(ir.Value_Id)
		if !ok { continue }
		type := ir.value_get(function, value).type
		if _, is_ref := ir.type_get(&mod.types, type).(ir.Ref); !is_ref { continue }
		if !opt_arg_is_memory_object(function, value) { return true }
	}
	return false
}

@(private)
opt_has_alloca :: proc(function: ^ir.Function, ids: []ir.Inst_Id) -> bool {
	for id in ids {
		if inst := ir.inst_get(function, id); inst != nil && inst.op == .ALLOCA { return true }
	}
	return false
}

@(private)
opt_order_blocks :: proc(function: ^ir.Function, scratch: mem.Allocator) {
	cfg := opt_cfg(function, scratch)
	remap := make([]ir.Block_Id, len(cfg.index), scratch)
	blocks := make([]ir.Block, len(function.blocks), scratch)
	for id, index in cfg.order {
		remap[id] = ir.Block_Id(index+1)
		blocks[index] = ir.block_get(function, id)^
	}
	next := len(cfg.order)
	for block, index in function.blocks {
		if remap[index+1] != 0 { continue }
		blocks[next] = block
		next += 1
		remap[index+1] = ir.Block_Id(next)
	}
	for &block in blocks {
		block.region.merge = remap[block.region.merge]
		block.region.continue_block = remap[block.region.continue_block]
		for &edge in block.edges { edge.target = remap[edge.target] }
	}
	for &value in function.values { value.block = remap[value.block] }
	function.entry = remap[function.entry]
	copy(function.blocks[:], blocks)
}

@(private)
opt_inline_size :: proc(mod: ^ir.Module, callee: ^ir.Function, cost, use_count: int) -> bool {
	if cost <= 12 || use_count == 1 { return true }
	signature := ir.type_get(&mod.types, callee.signature).(ir.Signature)
	for type in signature.params {
		if _, ok := ir.type_get(&mod.types, type).(ir.Ref); ok { return true }
	}
	return false
}

@(private)
opt_inline_structured :: proc(function: ^ir.Function, scratch: mem.Allocator, loops: bool = false) -> bool {
	if len(function.blocks) < 2 || len(function.instructions)+2 > 4096 { return false }
	// Forced (loop-carrying) inlining substitutes entry parameters directly
	// with the caller's operands, so their uniformity need not be .Thread.
	if !loops {
		for param in ir.block_get(function, function.entry).params {
			if param.uniformity != .Thread { return false }
		}
	}
	returns := 0
	for block in function.blocks {
		if opt_has_alloca(function, block.instructions[:]) { return false }
		term := ir.inst_get(function, block.terminator)
		#partial switch term.op {
		case .RETURN: returns += 1
		case .IF, .YIELD, .BR:
			if loops && term.op == .YIELD { return false }
		case .LOOP, .BREAK, .CONTINUE:
			if !loops { return false }
		case: return false
		}
	}
	if returns != 1 { return false }
	cfg := opt_cfg(function, scratch)
	if len(cfg.order) != len(function.blocks) { return false }
	for block in function.blocks {
		if block.region.kind != .Loop { continue }
		if block.region.continue_block == 0 || block.region.merge == 0 { return false }
		if cfg.index[block.region.continue_block] <= cfg.index[block.region.merge] { return false }
	}
	rejoins := make([]bool, len(cfg.index), scratch)
	for header in cfg.order {
		block := ir.block_get(function, header)
		if block.region.kind != .Selection { continue }
		for &mark in rejoins { mark = false }
		rejoins[block.region.merge] = true
		// A selection arm may exit or re-enter an enclosing loop rather than
		// ending at the selection merge; those blocks are valid rejoins here
		// because the loop's own merge is the structured exit. Seed them so
		// the backward scan can propagate through the arm.
		if loops {
			for candidate in function.blocks {
				if candidate.region.kind == .Loop {
					rejoins[candidate.region.merge] = true
					rejoins[candidate.region.continue_block] = true
				}
			}
		}
		for index := len(cfg.order)-1; index >= cfg.index[header]-1; index -= 1 {
			id := cfg.order[index]
			edges := ir.block_get(function, id).edges
			if rejoins[id] || len(edges) == 0 { continue }
			rejoins[id] = true
			for edge in edges { rejoins[id] = rejoins[id] && rejoins[edge.target] }
		}
		if !rejoins[header] { return false }
	}
	return true
}

@(private)
opt_inline_cfg :: proc(function: ^ir.Function, owner: ir.Block_Id, slot: int, callee: ^ir.Function,
                       arguments: []ir.Operand, scratch: mem.Allocator) -> ir.Block_Id {
	values := make([]ir.Operand, len(callee.values)+1, scratch)
	entry := ir.block_get(callee, callee.entry)
	for param, index in entry.params { values[param.value] = arguments[index] }
	builder := ir.builder_init(function)
	continuation := ir.builder_block(&builder)
	head, tail := ir.block_get(function, owner), ir.block_get(function, continuation)
	call_id := head.instructions[slot]
	call := ir.inst_get(function, call_id)
	span := call.span
	if result := call.result; result != 0 {
		append(&tail.params, ir.Block_Param{result, call.type, .Thread, call.span})
		function.values[int(result)-1] = {call.type, continuation, 0, 0}
		call.result = 0
	}
	ir.inst_erase(function, call_id)
	tail.terminator, tail.edges, tail.region, tail.span = head.terminator, head.edges, head.region, head.span
	append(&tail.instructions, ..head.instructions[slot+1:])
	for id in tail.instructions {
		inst := ir.inst_get(function, id)
		for result in ([2]ir.Value_Id{inst.result, inst.secondary_result}) {
			if result != 0 { function.values[int(result)-1].block = continuation }
		}
	}
	resize(&head.instructions, slot)
	head.terminator, head.edges, head.region = 0, nil, {}

	blocks := make([]ir.Block_Id, len(callee.blocks)+1, scratch)
	for block, index in callee.blocks {
		builder.span = block.span
		id := ir.builder_block(&builder, block.name)
		blocks[index+1] = id
		if ir.Block_Id(index+1) == callee.entry { continue }
		builder.block = id
		for param in block.params {
			builder.span = param.span
			values[param.value] = ir.builder_param(&builder, param.type, .Thread)
		}
	}
	builder.block, builder.span = owner, span
	ir.builder_terminate(&builder, .BR, edges = {{target = blocks[callee.entry]}})
	cfg := opt_cfg(callee, scratch)
	for source in cfg.order {
		builder.block = blocks[source]
		block := ir.block_get(callee, source)
		for id in block.instructions {
			inst := ir.inst_get(callee, id)
			args, _ := ir.inst_operands(callee, inst^)
			operands: [255]ir.Operand
			opt_inline_args(operands[:len(args)], args, values)
			opt_inline_math(&builder, callee, inst^)
			if inst.op == .RETURN {
				ir.builder_terminate(&builder, .BR, edges = {{continuation, operands[:len(args)]}})
			} else if ir.op_is_terminator(inst.op) {
				edges: [2]ir.Edge
				for edge, index in block.edges {
					edge_args := make([]ir.Operand, len(edge.arguments), scratch)
					opt_inline_args(edge_args, edge.arguments, values)
					edges[index] = {blocks[edge.target], edge_args}
				}
				region := ir.Region{kind = block.region.kind, merge = blocks[block.region.merge], continue_block = blocks[block.region.continue_block], scope = block.region.scope}
				ir.builder_terminate(&builder, inst.op, operands[:len(args)], edges[:len(block.edges)], region)
			} else {
				opt_inline_emit(&builder, inst^, operands[:len(args)], values)
			}
		}
	}
	return continuation
}

@(private)
opt_inline_call :: proc(builder: ^ir.Builder, callee: ^ir.Function, body: ^ir.Block, arguments: []ir.Operand,
                        scratch: mem.Allocator) -> ir.Operand {
	values := make([]ir.Operand, len(callee.values)+1, scratch)
	for param, index in body.params { values[param.value] = arguments[index] }
	for id in body.instructions {
		inst := ir.inst_get(callee, id)
		if inst == nil { continue }
		args, _ := ir.inst_operands(callee, inst^)
		operands: [255]ir.Operand
		opt_inline_args(operands[:len(args)], args, values)
		if inst.op == .RETURN { return operands[0] }
		opt_inline_math(builder, callee, inst^)
		opt_inline_emit(builder, inst^, operands[:len(args)], values)
	}
	return nil
}

@(private)
opt_inline_args :: proc(out, args, values: []ir.Operand) {
	for arg, index in args {
		value, ok := arg.(ir.Value_Id)
		out[index] = values[value] if ok else arg
	}
}

@(private)
opt_inline_math :: proc(builder: ^ir.Builder, callee: ^ir.Function, inst: ir.Inst) {
	builder.span = inst.span
	builder.math = ir.math_flags_resolve(inst.math_policy, inst.math, callee.math)
	builder.math_policy = .Explicit_Flags
}

@(private)
opt_inline_emit :: proc(builder: ^ir.Builder, inst: ir.Inst, operands, values: []ir.Operand) {
	cloned := ir.builder_emit(builder, inst.op, inst.type, operands, inst.secondary_type)
	built := ir.inst_get(builder.function, cloned)
	if inst.result != 0 { values[inst.result] = built.result }
	if inst.secondary_result != 0 { values[inst.secondary_result] = built.secondary_result }
}

@(private)
Opt_Use :: struct {block: ir.Block_Id, inst: ir.Inst_Id, slot: int}

// Flat per-value use lists: starts[v]..starts[v+1] in items, in the
// original encounter order. One allocation replaces one dynamic per value.
@(private)
Opt_Uses :: struct {
	starts: []int,
	items: []Opt_Use,
}

@(private)
opt_uses_of :: proc(uses: ^Opt_Uses, value: ir.Value_Id) -> []Opt_Use {
	if int(value) + 1 >= len(uses.starts) { return nil }
	return uses.items[uses.starts[value]:uses.starts[value + 1]]
}

@(private)
opt_uses :: proc(function: ^ir.Function, scratch: mem.Allocator) -> Opt_Uses {
	counts := make([]int, len(function.values) + 1, scratch)
	for block in function.blocks {
		for id in block.instructions {
			inst := ir.inst_get(function, id)
			if inst == nil { continue }
			args, _ := ir.inst_operands(function, inst^)
			for arg in args {
				if value, ok := arg.(ir.Value_Id); ok && int(value) < len(counts) { counts[value] += 1 }
			}
		}
		for edge in block.edges {
			for arg in edge.arguments {
				if value, ok := arg.(ir.Value_Id); ok && int(value) < len(counts) { counts[value] += 1 }
			}
		}
	}
	starts := make([]int, len(counts) + 1, scratch)
	for count, value in counts { starts[value + 1] = starts[value] + count }
	uses := Opt_Uses{starts = starts, items = make([]Opt_Use, starts[len(counts)], scratch)}
	cursors := make([]int, len(counts), scratch)
	copy(cursors, starts)
	for block, index in function.blocks {
		block_id := ir.Block_Id(index+1)
		for id in block.instructions {
			inst := ir.inst_get(function, id)
			if inst == nil { continue }
			args, _ := ir.inst_operands(function, inst^)
			for arg, slot in args {
				if value, ok := arg.(ir.Value_Id); ok && int(value) < len(counts) {
					uses.items[cursors[value]] = Opt_Use{block_id, id, slot}
					cursors[value] += 1
				}
			}
		}
		for edge in block.edges {
			for arg, slot in edge.arguments {
				if value, ok := arg.(ir.Value_Id); ok && int(value) < len(counts) {
					uses.items[cursors[value]] = Opt_Use{block_id, 0, slot}
					cursors[value] += 1
				}
			}
		}
	}
	return uses
}

@(private)
opt_thread_alloca :: proc(mod: ^ir.Module, inst: ir.Inst) -> (ir.Type_Id, bool) {
	if inst.tombstone || inst.op != .ALLOCA { return 0, false }
	ref, ok := ir.type_get(&mod.types, inst.type).(ir.Ref)
	return ref.target, ok && ref.space == .Thread
}

@(private)
opt_direct_memory :: proc(function: ^ir.Function, use: Opt_Use) -> bool {
	inst := ir.inst_get(function, use.inst)
	return use.slot == 0 && inst != nil && (inst.op == .LOAD || inst.op == .STORE)
}

@(private)
Opt_Memory_Flow :: struct {
	live: bool,
	store: ir.Inst_Id,
	incoming, outgoing: ir.Operand,
	param: ir.Value_Id,
}

@(private)
opt_mem2reg :: proc(mod: ^ir.Module, function: ^ir.Function, cfg: Opt_CFG, scratch: mem.Allocator) {
	uses := opt_uses(function, scratch)
	flow := make([]Opt_Memory_Flow, len(cfg.index), scratch)
	work := make([dynamic]ir.Block_Id, scratch)
	replacements := make([dynamic]ir.Operand, len(function.values)+1, scratch)
	for inst, index in function.instructions {
		type, ok := opt_thread_alloca(mod, inst)
		if !ok { continue }
		owner := ir.value_get(function, inst.result).block
		if cfg.index[owner] == 0 { continue }
		clear(&work)
		for &item in flow { item = {} }
		accesses := opt_uses_of(&uses, inst.result)
		valid := true
		for use in accesses {
			if !opt_direct_memory(function, use) || cfg.index[use.block] == 0 {
				valid = false
				break
			}
			item := &flow[use.block]
			access := ir.inst_get(function, use.inst)
			if access.op == .STORE {
				item.store = use.inst
			} else if item.store == 0 && !item.live {
				item.live = true
				append(&work, use.block)
			}
		}
		if !valid { continue }
		for at := 0; at < len(work) && valid; at += 1 {
			block := work[at]
			if block == owner || len(cfg.preds[block]) == 0 { valid = false; break }
			for pred in cfg.preds[block] {
				if cfg.index[pred] == 0 { valid = false; break }
				if flow[pred].store != 0 || flow[pred].live { continue }
				flow[pred].live = true
				append(&work, pred)
			}
		}
		if !valid { continue }
		if len(work) != 0 {
			for block_id in cfg.order {
				item := &flow[block_id]
				if item.live {
					preds := cfg.preds[block_id]
					if len(preds) > 1 {
						block := ir.block_get(function, block_id)
						append(&function.values, ir.Value_Def{type, block_id, 0, len(block.params)})
						param := ir.Value_Id(len(function.values))
						append(&block.params, ir.Block_Param{param, type, .Thread, inst.span})
						item.param, item.incoming = param, param
					} else {
						item.incoming = flow[preds[0]].outgoing
					}
				}
				item.outgoing = item.incoming
				if store := ir.inst_get(function, item.store); store != nil {
					args, _ := ir.inst_operands(function, store^)
					item.outgoing = args[1]
				}
			}
			for block_id in cfg.order {
				block := ir.block_get(function, block_id)
				for &edge in block.edges {
					if flow[edge.target].param == 0 { continue }
					args := make([]ir.Operand, len(edge.arguments)+1, function.allocator)
					copy(args, edge.arguments)
					args[len(args)-1] = flow[block_id].outgoing
					edge.arguments = args
				}
			}
		}
		resize(&replacements, len(function.values)+1)
		for use in accesses {
			access := ir.inst_get(function, use.inst)
			if access.op == .STORE {
				args, _ := ir.inst_operands(function, access^)
				flow[use.block].incoming = args[1]
			} else {
				replacements[access.result] = flow[use.block].incoming
			}
			ir.inst_erase(function, use.inst)
		}
		ir.inst_erase(function, ir.Inst_Id(index+1))
	}
	opt_rewrite(function, replacements[:])
}

@(private)
SROA_LIMIT :: 16
@(private)
SROA_DEPTH :: 4

@(private)
opt_sroa_members :: proc(mod: ^ir.Module, type: ir.Type_Id, members: ^[SROA_LIMIT]ir.Type_Id) -> int {
	#partial switch shape in ir.type_get(&mod.types, type) {
	case ir.Struct:
		if len(shape.fields) > len(members) { return 0 }
		for field, index in shape.fields {
			if field.context_kind != nil || field.feature != 0 { return 0 }
			members[index] = field.type
		}
		return len(shape.fields)
	case ir.Array:
		count, ok := shape.count.(u64)
		if !ok || count > u64(len(members)) { return 0 }
		for &member in members[:count] { member = shape.element }
		return int(count)
	case ir.Vector:
		if shape.lanes > u8(len(members)) { return 0 }
		for &member in members[:shape.lanes] { member = shape.element }
		return int(shape.lanes)
	}
	return 0
}

@(private)
opt_sroa :: proc(mod: ^ir.Module, function: ^ir.Function, scratch: mem.Allocator) -> bool {
	changed := false
	first := 0
	for _ in 0..<SROA_DEPTH {
		limit := len(function.instructions)
		if !opt_sroa_layer(mod, function, first, limit, scratch) { break }
		first, changed = limit, true
	}
	return changed
}

@(private)
opt_sroa_access :: proc(mod: ^ir.Module, function: ^ir.Function, use: Opt_Use, count: int) -> (int, bool) {
	access := ir.inst_get(function, use.inst)
	if use.slot != 0 || access == nil || access.op != .ACCESS { return 0, false }
	args, _ := ir.inst_operands(function, access^)
	member, known := static_index(mod, args[1])
	return int(member), known && member < u64(count)
}

@(private)
opt_sroa_safe :: proc(mod: ^ir.Module, function: ^ir.Function, uses: ^Opt_Uses, value: ir.Value_Id,
                      count, depth: int) -> bool {
	for use in opt_uses_of(uses, value) {
		if opt_direct_memory(function, use) { continue }
		if depth == 0 { return false }
		if _, ok := opt_sroa_access(mod, function, use, count); !ok { return false }
		access := ir.inst_get(function, use.inst)
		ref := ir.type_get(&mod.types, access.type).(ir.Ref)
		members: [SROA_LIMIT]ir.Type_Id
		child_count := opt_sroa_members(mod, ref.target, &members)
		if !opt_sroa_safe(mod, function, uses, access.result, child_count, depth-1) { return false }
	}
	return true
}

@(private)
opt_sroa_layer :: proc(mod: ^ir.Module, function: ^ir.Function, first, limit: int, scratch: mem.Allocator) -> bool {
	uses := opt_uses(function, scratch)
	replacements := make([dynamic]ir.Operand, len(function.values)+1, scratch)
	changed := false
	for index in first..<limit {
		alloca := function.instructions[index]
		type, ok := opt_thread_alloca(mod, alloca)
		if !ok { continue }
		members: [SROA_LIMIT]ir.Type_Id
		count := opt_sroa_members(mod, type, &members)
		if count == 0 { continue }
		if !opt_sroa_safe(mod, function, &uses, alloca.result, count, SROA_DEPTH) { continue }
		root_uses := opt_uses_of(&uses, alloca.result)
		used: [SROA_LIMIT]bool
		split, whole := false, false
		for use in root_uses {
			if opt_direct_memory(function, use) { whole = true; continue }
			member, _ := opt_sroa_access(mod, function, use, count)
			used[member], split = true, true
		}
		if !split { continue }
		owner := ir.value_get(function, alloca.result).block
		builder := opt_before(function, owner, alloca)
		terminator := opt_open(&builder)
		pointers: [SROA_LIMIT]ir.Operand
		for member, slot in members[:count] {
			if !whole && !used[slot] { continue }
			ref := ir.type_intern(&mod.types, ir.Ref{member, .Thread, .Read_Write})
			id := ir.builder_emit(&builder, .ALLOCA, ref, {member})
			pointers[slot] = ir.inst_get(function, id).result
		}
		opt_place(&builder, ir.Inst_Id(index+1), terminator)
		for use in root_uses {
			inst := ir.inst_get(function, use.inst)^
			args, _ := ir.inst_operands(function, inst)
			if inst.op == .ACCESS {
				member, _ := static_index(mod, args[1])
				replacements[inst.result] = pointers[member]
			} else {
				builder = opt_before(function, use.block, inst)
				terminator = opt_open(&builder)
				value: ir.Operand
				if inst.op == .STORE { value = args[1] }
				lanes: [SROA_LIMIT]ir.Operand
				for member, slot in members[:count] {
					if inst.op == .STORE {
						extract := ir.builder_emit(&builder, .EXTRACT, member, {value, ir.Literal_Operand(slot)})
						ir.builder_emit(&builder, .STORE, 0, {pointers[slot], ir.inst_get(function, extract).result})
					} else {
						load := ir.builder_emit(&builder, .LOAD, member, {pointers[slot]})
						lanes[slot] = ir.inst_get(function, load).result
					}
				}
				if inst.op == .LOAD {
					built := ir.builder_emit(&builder, .CONSTRUCT, inst.type, lanes[:count])
					replacements[inst.result] = ir.inst_get(function, built).result
				}
				opt_place(&builder, use.inst, terminator)
			}
			ir.inst_erase(function, use.inst)
		}
		ir.inst_erase(function, ir.Inst_Id(index+1))
		changed = true
	}
	if changed {
		resize(&replacements, len(function.values)+1)
		opt_rewrite(function, replacements[:])
	}
	return changed
}

@(private)
opt_before :: proc(function: ^ir.Function, block: ir.Block_Id, inst: ir.Inst) -> ir.Builder {
	return {function, block, inst.math, inst.math_policy, inst.span}
}

@(private)
opt_open :: proc(builder: ^ir.Builder) -> ir.Inst_Id {
	block := ir.block_get(builder.function, builder.block)
	terminator := block.terminator
	block.terminator = 0
	return terminator
}

@(private)
opt_place :: proc(builder: ^ir.Builder, before, terminator: ir.Inst_Id) {
	block := ir.block_get(builder.function, builder.block)
	slot, end := 0, 0
	for id, index in block.instructions {
		if id == before { slot = index }
		if id == terminator { end = index+1; break }
	}
	extra: [2*SROA_LIMIT+1]ir.Inst_Id
	count := copy(extra[:], block.instructions[end:])
	copy(block.instructions[slot+count:], block.instructions[slot:end])
	copy(block.instructions[slot:], extra[:count])
	block.terminator = terminator
}

@(private)
opt_local_memory :: proc(mod: ^ir.Module, function: ^ir.Function, scratch: mem.Allocator) {
	uses := opt_uses(function, scratch)
	replacements := make([]ir.Operand, len(function.values)+1, scratch)
	for inst in function.instructions {
		if _, ok := opt_thread_alloca(mod, inst); !ok { continue }
		accesses := opt_uses_of(&uses, inst.result)
		local := true
		for use in accesses {
			if !opt_direct_memory(function, use) { local = false; break }
		}
		if !local { continue }
		block: ir.Block_Id
		store: ir.Inst_Id
		value: ir.Operand
		for use in accesses {
			if use.block != block { block, store, value = use.block, 0, nil }
			access := ir.inst_get(function, use.inst)
			if access.op == .STORE {
				if store != 0 { ir.inst_erase(function, store) }
				args, _ := ir.inst_operands(function, access^)
				store, value = use.inst, args[1]
			} else if value != nil {
				replacements[access.result] = value
				ir.inst_erase(function, use.inst)
			}
		}
		read := false
		for use in accesses {
			if access := ir.inst_get(function, use.inst); access != nil && access.op == .LOAD { read = true; break }
		}
		if !read {
			for use in accesses { ir.inst_erase(function, use.inst) }
		}
	}
	opt_rewrite(function, replacements)
}
