package ir

import "core:mem"

Verify_Mode :: enum {Mixed, Specialized}

@(private)
Verify_Write_Site :: struct {
	function: ^Function,
	block: Block_Id,
}

@(private)
Verify_Global_Writes :: struct {
	sites: [][dynamic]Verify_Write_Site,
	escaped: []bool,
}

@(private)
Verify_State :: struct {
	module: ^Module,
	diagnostics: ^Diagnostics,
	scratch: mem.Allocator,
	specialized: bool,
	concrete: []bool,
	writes: Verify_Global_Writes,
	is_compute: []bool,
}

@(private)
Function_Check :: struct {
	stages: Stage_Set,
	scope: Uniformity,
	calls: [dynamic]Call_Check,
}

@(private)
Call_Check :: struct {callee: Func_Id, control: Uniformity, span: Span_Id}

// Appends errors to diagnostics and returns whether this verification succeeded.
verify_module :: proc(module: ^Module, diagnostics: ^Diagnostics, mode: Verify_Mode = .Mixed, allocator := context.allocator) -> bool {
	arena: mem.Dynamic_Arena
	mem.dynamic_arena_init(&arena, allocator, allocator)
	defer mem.dynamic_arena_destroy(&arena)
	scratch := mem.dynamic_arena_allocator(&arena)
	state := Verify_State{
		module = module,
		diagnostics = diagnostics,
		scratch = scratch,
		specialized = mode == .Specialized,
		concrete = make([]bool, len(module.types.items) + 1, scratch),
	}
	for type, index in module.types.items {
		state.concrete[index+1] = concrete_type(&state, type)
	}
	initial_errors := diagnostics.error_count
	verify_globals(&state)
	state.is_compute = compute_function_stages(&state)
	state.writes = verify_collect_global_writes(&state)
	checks := make([]Function_Check, len(module.functions) + 1, scratch)
	for function, index in module.functions {
		if function == nil {
			verify_error(&state, 0, "missing function")
			continue
		}
		checks[index+1] = verify_function(&state, function, state.is_compute[index+1])
	}
	verify_calls(&state, checks)
	verify_entries(&state, checks)
	return initial_errors == diagnostics.error_count
}

@(private)
verify_error :: proc(state: ^Verify_State, span: Span_Id, message: string) {
	diagnostic_add(state.diagnostics, .Error, span_get(state.module, span), message)
}

@(private)
concrete_type :: proc(state: ^Verify_State, type: Type) -> bool {
	#partial switch data in type {
	case nil, Poison, Generic_Param: return false
	case Vector: return concrete_id(state, data.element)
	case Matrix: return concrete_id(state, data.element)
	case Array:
		_, sized := data.count.(u64)
		_, runtime_sized := data.count.(Runtime_Count)
		return (sized || runtime_sized) && concrete_id(state, data.element)
	case Ref: return concrete_id(state, data.target)
	case Resource: return data.kind == .Sampler || concrete_id(state, data.texel)
	case Enum: return concrete_id(state, data.base)
	case Domain: return concrete_id(state, data.underlying)
	case Struct:
		if data.feature != 0 { return false }
		for field in data.fields {
			if field.feature != 0 || !concrete_id(state, field.type) { return false }
		}
		for argument in data.arguments {
			switch value in argument {
			case nil, Expr_Id: return false
			case Type_Id:
				if !concrete_id(state, value) { return false }
			case Const_Id:
				constant := const_get(&state.module.constants, value)
				if _, ok := constant.value.(Literal); !ok || !concrete_id(state, constant.type) { return false }
			}
		}
	case Signature:
		if len(data.generics) != 0 || !concrete_id(state, data.result) { return false }
		for param in data.params {
			if !concrete_id(state, param) { return false }
		}
		for param in data.contexts {
			if !concrete_id(state, param.type) { return false }
		}
	}
	return true
}

@(private)
concrete_id :: proc(state: ^Verify_State, type: Type_Id) -> bool {
	return valid_id(type, len(state.concrete) - 1) && state.concrete[type]
}

@(private)
verify_globals :: proc(state: ^Verify_State) {
	module := state.module
	spec_types := make(map[Spec_Const_Id]Type_Id, state.scratch)
	Binding_Key :: struct {
		constant: bool,
		binding: Descriptor_Binding,
	}
	bindings := make(map[Binding_Key]bool, state.scratch)
	for global in module.globals {
		if !type_is_data(&module.types, global.type) || (state.specialized && !concrete_id(state, global.type)) {
			verify_error(state, global.span, "invalid global type")
		}
		if global.feature != 0 && (state.specialized || !valid_id(global.feature, len(module.features))) {
			verify_error(state, global.span, "unresolved or invalid global feature")
		}
		if global.initializer != 0 && const_get(&module.constants, global.initializer).type != global.type {
			verify_error(state, global.span, "global initializer type does not match the global")
		}
		_, workgroup := global.binding.(Workgroup_Binding)
		if global.zero_init && (!workgroup || global.initializer != 0) {
			verify_error(state, global.span, "zero initialization requires a workgroup variable with no initializer")
		}
		binding: Maybe(Binding_Key)
		switch location in global.binding {
		case nil:
			verify_error(state, global.span, "global is missing its binding")
		case Storage_Binding: binding = Binding_Key{false, Descriptor_Binding(location)}
		case Constant_Binding: binding = Binding_Key{true, Descriptor_Binding(location)}
		case Immediate_Binding, Workgroup_Binding:
		case Spec_Const_Binding:
			if location.id == 0 || spec_types[location.id] != 0 || !is_scalar_type(&module.types, global.type) {
				verify_error(state, global.span, "invalid or duplicate specialization constant")
			}
			spec_types[location.id] = global.type
		}
		if descriptor, ok := binding.?; ok {
			if state.specialized && bindings[descriptor] { verify_error(state, global.span, "duplicate descriptor binding") }
			bindings[descriptor] = true
		}
	}
	for constant in module.constants.items {
		if id, ok := constant.value.(Spec_Const_Id); ok && spec_types[id] != constant.type {
			verify_error(state, 0, "constant refers to a specialization constant with no matching declaration")
		}
	}
	for expr in module.constants.expressions {
		if expr.op == .Feature && !valid_id(expr.feature, len(module.features)) {
			verify_error(state, 0, "expression refers to an undeclared feature")
		}
	}
	for requirement in module.requirements {
		if state.specialized || !valid_requirement(module, requirement) {
			verify_error(state, requirement.span, "unresolved or invalid 'requires' clause")
		}
	}
	for item in module.exports {
		valid := name_get(module, item.name) != ""
		switch target in item.target {
		case nil: valid = false
		case Func_Id: valid = valid && function_get(module, target) != nil
		case Global_Id: valid = valid && valid_id(target, len(module.globals))
		case Type_Id: valid = valid && type_get(&module.types, target) != nil
		}
		if !valid { verify_error(state, item.span, "invalid export") }
	}
}

@(private)
verify_entries :: proc(state: ^Verify_State, checks: []Function_Check) {
	module := state.module
	for entry in module.entry_points {
		function := function_get(module, entry.function)
		if function == nil || function.definition != .Body || entry.stage > max(Stage) {
			verify_error(state, entry.span, "invalid entry point")
			continue
		}
		if entry.stage not_in checks[entry.function].stages {
			verify_error(state, entry.span, "entry point uses an operation or context unavailable in its stage")
		}
		literal_product: u64 = 1
		for dimension in entry.workgroup_size {
			valid := entry.stage == .Compute
			switch size in dimension {
			case nil: valid = entry.stage != .Compute
			case u32:
				valid = valid && size != 0 && literal_product <= max(u64) / u64(size)
				if valid { literal_product *= u64(size) }
			case Spec_Const_Id:
				found := false
				for global in module.globals {
					if binding, ok := global.binding.(Spec_Const_Binding); ok && binding.id == size {
						scalar, scalar_ok := type_get(&module.types, global.type).(Scalar)
						found = scalar_ok && scalar == .U32
						break
					}
				}
				valid = valid && size != 0 && found
			}
			if !valid { verify_error(state, entry.span, "invalid entry point local size") }
		}
		if entry.workgroup_limit != 0 && entry.stage == .Compute {
			shared, overflow, concrete_all := reachable_workgroup_bytes(state, entry.function, checks)
			if overflow {
				verify_error(state, entry.span, "entry point workgroup memory size overflow")
			} else if (state.specialized || concrete_all) && shared > u64(entry.workgroup_limit) {
				verify_error(state, entry.span, "entry point workgroup memory exceeds its workgroup limit")
			}
		}
	}
}

@(private)
reachable_workgroup_bytes :: proc(state: ^Verify_State, entry: Func_Id, checks: []Function_Check) -> (shared: u64, overflow: bool, concrete_all: bool) {
	module := state.module
	concrete_all = true
	seen_funcs := make([]bool, len(module.functions) + 1, state.scratch)
	seen_globals := make([]bool, len(module.globals) + 1, state.scratch)
	queue := make([dynamic]Func_Id, state.scratch)
	append(&queue, entry)
	seen_funcs[entry] = true
	for at := 0; at < len(queue); at += 1 {
		id := queue[at]
		function := function_get(module, id)
		if function == nil || function.definition != .Body { continue }
		for call in checks[id].calls {
			if valid_id(call.callee, len(module.functions)) && !seen_funcs[call.callee] {
				seen_funcs[call.callee] = true
				append(&queue, call.callee)
			}
		}
		for &block in function.blocks {
			for inst_id in block.instructions {
				inst := inst_get(function, inst_id)
				if inst == nil || inst.op != .GLOBAL { continue }
				operands, ok := inst_operands(function, inst^)
				if !ok || len(operands) != 1 { continue }
				gid, is_global := operands[0].(Global_Id)
				if !is_global || !valid_id(gid, len(module.globals)) || seen_globals[gid] { continue }
				seen_globals[gid] = true
				global, gok := global_get(module, gid)
				if !gok { continue }
				if _, is_wg := global.binding.(Workgroup_Binding); !is_wg { continue }
				if !concrete_id(state, global.type) {
					concrete_all = false
					continue
				}
				layout, err := type_layout(&module.types, global.type, .None)
				if err != .None || layout.runtime_sized {
					concrete_all = false
					continue
				}
				padding := -shared & (layout.alignment - 1)
				if padding > max(u64) - shared || layout.size > max(u64) - shared - padding {
					return 0, true, concrete_all
				}
				shared += padding + layout.size
			}
		}
	}
	return shared, false, concrete_all
}

@(private)
verify_calls :: proc(state: ^Verify_State, checks: []Function_Check) {
	remaining := make([]int, len(checks), state.scratch)
	callers := make([][dynamic]Func_Id, len(checks), state.scratch)
	ready := make([dynamic]Func_Id, state.scratch)
	for &check, index in checks[1:] {
		id := Func_Id(index + 1)
		remaining[id] = len(check.calls)
		if remaining[id] == 0 { append(&ready, id) }
		for call in check.calls {
			if callers[call.callee].allocator.procedure == nil { callers[call.callee].allocator = state.scratch }
			append(&callers[call.callee], id)
		}
	}
	for at := 0; at < len(ready); at += 1 {
		id := ready[at]
		check := &checks[id]
		for call in check.calls {
			callee := checks[call.callee]
			if call.control > callee.scope { verify_error(state, call.span, "call requires more uniform control flow") }
			check.scope = min(check.scope, callee.scope)
			check.stages &= callee.stages
		}
		for caller in callers[id] {
			remaining[caller] -= 1
			if remaining[caller] == 0 { append(&ready, caller) }
		}
	}
	if len(ready) != len(checks) - 1 { verify_error(state, 0, "recursive calls are forbidden") }
}

@(private)
Verify_CFG :: struct {
	function: ^Function,
	predecessors: [][dynamic]Block_Id,
	order: [dynamic]Block_Id,
	index: []int,
	idom: []Block_Id,
	positions: []Inst_Position,
}

@(private)
Inst_Position :: struct {block: Block_Id, index: int}

@(private)
verify_function :: proc(state: ^Verify_State, function: ^Function, is_compute := false) -> Function_Check {
	check := Function_Check{{.Vertex, .Fragment, .Compute}, .Thread, make([dynamic]Call_Check, state.scratch)}
	signature, ok := type_get(&state.module.types, function.signature).(Signature)
	if !ok {
		verify_error(state, function.span, "function is missing a signature")
		return check
	}
	specialized := state.specialized || function.mode == .Specialized
	if specialized && !concrete_id(state, function.signature) { verify_error(state, function.span, "specialized function has a generic signature") }
	for param in signature.contexts {
		info := context_info(param.kind)
		check.stages &= info.stages
		if !context_type_matches(&state.module.types, param.type, info.type_name) {
			verify_error(state, function.span, "context parameter has an incorrect type")
		}
	}
	if function.definition != .Body {
		if function.entry != 0 || len(function.blocks) != 0 || len(function.instructions) != 0 {
			verify_error(state, function.span, "function declaration has a body")
		}
		if function.definition == .Primitive {
			if op, present := function.primitive.?; present && op <= max(Op) && op != .NOP && !op_is_terminator(op) {
				info := op_info(op)
				check.stages &= info.stages
				check.scope = info.scope
				if function.intrinsic != .None { verify_error(state, function.span, "primitive declares both an opcode and an intrinsic") }
			} else if len(signature.params) != 0 || len(signature.contexts) != 0 || len(signature.generics) != 1 ||
			          !signature.compile_time || function.intrinsic == .None || function.intrinsic > max(Intrinsic) ||
			          !shape_fits(&state.module.types, signature.result, .UINT, 1, 32) {
				verify_error(state, function.span, "invalid intrinsic declaration")
			}
		}
		return check
	}
	cfg, cfg_ok := build_cfg(state, function)
	if !cfg_ok { return check }
	entry := block_get(function, function.entry)
	if len(entry.params) != len(signature.params) + len(signature.contexts) {
		verify_error(state, entry.span, "entry block parameters do not match the signature arity")
	} else {
		for type, index in signature.params {
			if entry.params[index].type != type { verify_error(state, entry.params[index].span, "incorrect entry parameter type") }
		}
		for context_param, index in signature.contexts {
			param := entry.params[len(signature.params)+index]
			if param.type != context_param.type || param.uniformity != context_info(context_param.kind).uniformity {
				verify_error(state, param.span, "incorrect entry context parameter")
			}
		}
	}
	verify_regions(state, cfg)
	unif, control := analyze_uniformity(state, cfg, is_compute)
	for &block, index in function.blocks {
		id := Block_Id(index + 1)
		for param, slot in block.params {
			definition := value_get(function, param.value)
			if !type_is_data(&state.module.types, param.type) || (specialized && !concrete_id(state, param.type)) ||
			   definition != (Value_Def{param.type, id, 0, slot}) {
				verify_error(state, param.span, "invalid block parameter definition")
			}
			if id != function.entry && unif[param.value] > param.uniformity {
				verify_error(state, param.span, "block parameter claims more uniformity than its incoming edges")
			}
		}
		for inst_id in block.instructions {
			inst := inst_get(function, inst_id)
			if inst == nil { continue }
			verify_inst(state, cfg, &check, id, inst_id, inst, signature, specialized, unif, control[id])
		}
		for edge in block.edges {
			target := block_get(function, edge.target)
			if len(target.params) != len(edge.arguments) {
				verify_error(state, block.span, "edge argument count does not match target block parameters")
				continue
			}
			for arg, slot in edge.arguments {
				if !verify_use(state, cfg, arg, id, len(block.instructions), specialized) ||
				   operand_type(state.module, function, arg) != target.params[slot].type {
					verify_error(state, block.span, "invalid edge argument type or dominance")
				}
			}
		}
	}
	return check
}

@(private)
build_cfg :: proc(state: ^Verify_State, function: ^Function) -> (Verify_CFG, bool) {
	count := len(function.blocks) + 1
	if !valid_id(function.entry, count - 1) {
		verify_error(state, function.span, "function has no entry block")
		return {}, false
	}
	cfg := Verify_CFG{
		function = function,
		predecessors = make([][dynamic]Block_Id, count, state.scratch),
		order = make([dynamic]Block_Id, 0, count-1, state.scratch),
		index = make([]int, count, state.scratch),
		idom = make([]Block_Id, count, state.scratch),
		positions = make([]Inst_Position, len(function.instructions)+1, state.scratch),
	}
	previous_errors := state.diagnostics.error_count
	for &block, index in function.blocks {
		id := Block_Id(index + 1)
		for inst_id, slot in block.instructions {
			if !valid_id(inst_id, len(function.instructions)) || cfg.positions[inst_id].block != 0 {
				verify_error(state, block.span, "invalid or repeated instruction in block")
				continue
			}
			cfg.positions[inst_id] = {id, slot}
			if inst := inst_get(function, inst_id); inst != nil {
				if inst.op > max(Op) || (op_is_terminator(inst.op) != (inst_id == block.terminator)) {
					verify_error(state, inst.span, "invalid opcode or misplaced terminator")
				}
				if !result_ids_in_range(function, inst^) { verify_error(state, inst.span, "invalid result handle") }
			}
		}
		for param in block.params {
			if !valid_id(param.value, len(function.values)) { verify_error(state, param.span, "invalid parameter handle") }
		}
		if len(block.instructions) == 0 || block.instructions[len(block.instructions)-1] != block.terminator ||
		   inst_get(function, block.terminator) == nil {
			verify_error(state, block.span, "block has no final terminator")
		}
		for edge in block.edges {
			if !valid_id(edge.target, count - 1) || edge.target == function.entry {
				verify_error(state, block.span, "edge targets an invalid block or the function entry")
				continue
			}
			pred := &cfg.predecessors[edge.target]
			pred.allocator = state.scratch
			append(pred, id)
		}
	}
	for inst, index in function.instructions {
		if !inst.tombstone && cfg.positions[index+1].block == 0 { verify_error(state, inst.span, "instruction has no block") }
	}
	if state.diagnostics.error_count != previous_errors { return {}, false }
	compute_dominators(&cfg, state.scratch)
	return cfg, true
}

@(private)
result_ids_in_range :: proc(function: ^Function, inst: Inst) -> bool {
	return (inst.result == 0 || valid_id(inst.result, len(function.values))) &&
	       (inst.secondary_result == 0 || valid_id(inst.secondary_result, len(function.values)))
}

@(private)
compute_dominators :: proc(cfg: ^Verify_CFG, allocator: mem.Allocator) {
	Visit :: struct {block: Block_Id, next: int}
	stack := make([dynamic]Visit, allocator)
	entry := cfg.function.entry
	append(&stack, Visit{entry, 0})
	cfg.index[entry] = -1
	for len(stack) != 0 {
		visit := &stack[len(stack)-1]
		edges := block_get(cfg.function, visit.block).edges
		if visit.next == len(edges) {
			append(&cfg.order, visit.block)
			pop(&stack)
			continue
		}
		target := edges[visit.next].target
		visit.next += 1
		if cfg.index[target] != 0 { continue }
		cfg.index[target] = -1
		append(&stack, Visit{target, 0})
	}
	for left := 0; left < len(cfg.order)/2; left += 1 {
		right := len(cfg.order)-1-left
		cfg.order[left], cfg.order[right] = cfg.order[right], cfg.order[left]
	}
	for block, index in cfg.order { cfg.index[block] = index + 1 }
	cfg.idom[entry] = entry
	for changed := true; changed; {
		changed = false
		for block in cfg.order[1:] {
			parent: Block_Id
			for predecessor in cfg.predecessors[block] {
				if cfg.idom[predecessor] == 0 { continue }
				if parent == 0 { parent = predecessor; continue }
				parent = common_dominator(cfg^, parent, predecessor)
			}
			if parent != cfg.idom[block] {
				cfg.idom[block] = parent
				changed = true
			}
		}
	}
}

@(private)
common_dominator :: proc(cfg: Verify_CFG, left, right: Block_Id) -> Block_Id {
	left, right := left, right
	for left != right {
		if cfg.index[left] > cfg.index[right] { left = cfg.idom[left] } else { right = cfg.idom[right] }
	}
	return left
}

@(private)
dominates :: proc(cfg: Verify_CFG, dominator, block: Block_Id) -> bool {
	if !valid_id(dominator, len(cfg.idom)-1) || !valid_id(block, len(cfg.idom)-1) { return false }
	if cfg.index[dominator] == 0 || cfg.index[block] == 0 { return dominator == block }
	block := block
	for cfg.index[block] > cfg.index[dominator] { block = cfg.idom[block] }
	return block == dominator
}

@(private)
verify_regions :: proc(state: ^Verify_State, cfg: Verify_CFG) {
	function := cfg.function
	count := len(cfg.idom)
	owners := make([]Block_Id, count, state.scratch)
	indegree := make([]int, count, state.scratch)
	for &block, index in function.blocks {
		id := Block_Id(index + 1)
		term := inst_get(function, block.terminator)
		region := block.region
		if region.scope > max(Uniformity) { verify_error(state, block.span, "invalid region uniformity scope") }
		kind: Region_Kind
		edges := 0
		#partial switch term.op {
		case .IF: kind, edges = .Selection, 2
		case .IF_CONST: kind, edges = .Const_If, 2
		case .LOOP: kind, edges = .Loop, 1
		case .LOOP_CONST: kind, edges = .Const_For, 2
		case .BR, .BREAK, .CONTINUE, .YIELD, .LATCH_CONST: edges = 1
		}
		if region.kind != kind || len(block.edges) != edges {
			verify_error(state, term.span, "terminator has the wrong structured region or successor count")
			continue
		}
		if kind == .None {
			if region.merge != 0 || region.continue_block != 0 { verify_error(state, block.span, "ordinary block declares a region boundary") }
			continue
		}
		if !valid_id(region.merge, count-1) || region.merge == id ||
		   (cfg.index[region.merge] != 0 && !dominates(cfg, id, region.merge)) {
			verify_error(state, block.span, "invalid or non-dominated structured merge")
		} else if owners[region.merge] != 0 {
			verify_error(state, block.span, "merge block belongs to more than one region")
		} else {
			owners[region.merge] = id
		}
		if kind == .Loop || kind == .Const_For {
			continuation := region.continue_block
			if !valid_id(continuation, count-1) || continuation == id || continuation == region.merge ||
			   (cfg.index[continuation] != 0 && !dominates(cfg, id, continuation)) ||
			   dominates(cfg, region.merge, continuation) || block.edges[0].target == region.merge {
				verify_error(state, block.span, "invalid loop body or continue block")
			}
			if kind == .Const_For && block.edges[1].target != region.merge {
				verify_error(state, block.span, "const loop exit must target its merge block")
			}
		} else if region.continue_block != 0 {
			verify_error(state, block.span, "selection declares a continue block")
		}
		for edge in block.edges {
			if cfg.index[id] != 0 && !dominates(cfg, id, edge.target) {
				verify_error(state, term.span, "structured header does not dominate its successor")
			}
		}
	}
	for &block, index in function.blocks {
		id := Block_Id(index + 1)
		term := inst_get(function, block.terminator)
		if cfg.index[id] == 0 { continue }
		for edge in block.edges {
			if dominates(cfg, edge.target, id) {
				loop := block_get(function, edge.target).region
				if (loop.kind != .Loop && loop.kind != .Const_For) || !dominates(cfg, loop.continue_block, id) || dominates(cfg, loop.merge, id) {
					verify_error(state, term.span, "back edge must come from the loop continue construct")
				}
			} else {
				indegree[edge.target] += 1
			}
		}
		if term.op == .BREAK || term.op == .CONTINUE || term.op == .LATCH_CONST || term.op == .YIELD {
			if len(block.edges) == 1 && !valid_region_exit(cfg, id, block.edges[0].target, term.op) {
				verify_error(state, term.span, "structured exit targets the wrong enclosing region")
			}
		}
	}
	ready := make([dynamic]Block_Id, state.scratch)
	for id in cfg.order {
		if indegree[id] == 0 { append(&ready, id) }
	}
	for index := 0; index < len(ready); index += 1 {
		id := ready[index]
		for edge in block_get(function, id).edges {
			if dominates(cfg, edge.target, id) { continue }
			indegree[edge.target] -= 1
			if indegree[edge.target] == 0 { append(&ready, edge.target) }
		}
	}
	if len(ready) != len(cfg.order) { verify_error(state, function.span, "irreducible control flow") }
}

@(private)
valid_region_exit :: proc(cfg: Verify_CFG, from, target: Block_Id, op: Op) -> bool {
	header := cfg.idom[from]
	for header != 0 {
		region := block_get(cfg.function, header).region
		loop := region.kind == .Loop || region.kind == .Const_For
		#partial switch op {
		case .BREAK:
			if loop && !dominates(cfg, region.merge, from) { return target == region.merge }
		case .CONTINUE:
			if loop && !dominates(cfg, region.merge, from) { return target == region.continue_block }
		case .LATCH_CONST:
			if region.kind == .Const_For && dominates(cfg, region.continue_block, from) { return target == header }
		case .YIELD:
			if (region.kind == .Selection || region.kind == .Const_If) && !dominates(cfg, region.merge, from) {
				return target == region.merge
			}
		}
		if header == cfg.function.entry { break }
		header = cfg.idom[header]
	}
	return false
}

@(private)
analyze_uniformity :: proc(state: ^Verify_State, cfg: Verify_CFG, is_compute := false) -> ([]Uniformity, []Uniformity) {
	function := cfg.function
	values := make([]Uniformity, len(function.values) + 1, state.scratch)
	dispatch_varying := make([]bool, len(function.values) + 1, state.scratch)
	control := make([]Uniformity, len(cfg.idom), state.scratch)
	entry_control := make([]Uniformity, len(cfg.idom), state.scratch)
	reconverges := make([]Block_Id, len(cfg.idom), state.scratch)
	postdominates := make([]bool, len(cfg.idom), state.scratch)
	// In DFS preorder a block's dominated subtree is the contiguous range
	// [index[id], subtree_end[id]); computing the ends once lets each
	// region scan only its own subtree instead of every block.
	subtree_end := make([]int, len(cfg.idom), state.scratch)
	for block, position in cfg.order { subtree_end[block] = position + 1 }
	for position := len(cfg.order) - 1; position > 0; position -= 1 {
		block := cfg.order[position]
		if parent := cfg.idom[block]; parent != 0 && subtree_end[block] > subtree_end[parent] {
			subtree_end[parent] = subtree_end[block]
		}
	}
	for id in cfg.order {
		block := block_get(function, id)
		if block.region.kind == .None || !valid_id(block.region.merge, len(cfg.idom)-1) ||
		   !dominates(cfg, id, block.region.merge) || cfg.index[block.region.merge] == 0 { continue }
		for position := cfg.index[id] - 1; position < subtree_end[id]; position += 1 {
			postdominates[cfg.order[position]] = true
		}
		postdominates[block.region.merge] = true
		for changed := true; changed; {
			changed = false
			for index := subtree_end[id] - 1; index >= cfg.index[id]-1; index -= 1 {
				block_id := cfg.order[index]
				if !postdominates[block_id] || block_id == block.region.merge { continue }
				successors := block_get(function, block_id).edges
				all_reach := len(successors) != 0
				for edge in successors { all_reach = all_reach && postdominates[edge.target] }
				if !all_reach { postdominates[block_id], changed = false, true }
			}
		}
		if postdominates[id] { reconverges[block.region.merge] = id }
		for position := cfg.index[id] - 1; position < subtree_end[id]; position += 1 {
			postdominates[cfg.order[position]] = false
		}
	}
	canon, invariant := canonical_params(state, cfg)
	slots := make([]Uniformity, len(function.values) + 1, state.scratch)
	entry_block := block_get(function, function.entry)
	entry_sig, has_entry_sig := type_get(&state.module.types, function.signature).(Signature)
	for param, index in entry_block.params {
		u := param.uniformity
		dv := u > .Workgroup
		if has_entry_sig {
			ctx_slot := index - len(entry_sig.params)
			if ctx_slot >= 0 && ctx_slot < len(entry_sig.contexts) {
				kind := entry_sig.contexts[ctx_slot].kind
				if kind == .Simdgroup_Size && is_compute {
					u = .Workgroup
					dv = false
				} else if kind == .Workgroup_Id {
					dv = true
				}
			}
		}
		values[param.value] = u
		dispatch_varying[param.value] = dv
	}
	for changed := true; changed; {
		changed = false
		for id in cfg.order {
			block := block_get(function, id)
			for inst_id in block.instructions {
				inst := inst_get(function, inst_id)
				if inst == nil { continue }
				operands, _ := inst_operands(function, inst^)
				changed = track_local_slots(function, inst^, operands, values, slots, control[id]) || changed
				if inst.result == 0 { continue }
				uniformity, dv := instruction_uniformity(state, cfg, id, inst.op, operands, values, dispatch_varying, is_compute)
				if inst.op == .LOAD && len(operands) > 0 {
					if slot, index, ok := local_slot(function, operands[0], values); ok {
						uniformity = max(slots[slot], index)
						dv = true
					}
				}
				changed = raise_uniformity(&values[inst.result], uniformity) || changed
				if dv && !dispatch_varying[inst.result] {
					dispatch_varying[inst.result] = true
					changed = true
				}
				if inst.secondary_result != 0 {
					changed = raise_uniformity(&values[inst.secondary_result], uniformity) || changed
					if dv && !dispatch_varying[inst.secondary_result] {
						dispatch_varying[inst.secondary_result] = true
						changed = true
					}
				}
			}
			term := inst_get(function, block.terminator)
			outgoing := control[id]
			if term.op == .IF || term.op == .IF_CONST || term.op == .LOOP_CONST {
				operands, _ := inst_operands(function, term^)
				condition: Uniformity
				for arg in operands { condition = max(condition, operand_uniformity(arg, values)) }
				outgoing = max(outgoing, condition)
			}
			for edge in block.edges {
				target := block_get(function, edge.target)
				flow := outgoing
				if header := reconverges[edge.target]; header != 0 { flow = entry_control[header] }
				changed = raise_uniformity(&control[edge.target], flow) || changed
				if !dominates(cfg, edge.target, id) {
					changed = raise_uniformity(&entry_control[edge.target], flow) || changed
				}
				for arg, index in edge.arguments[:min(len(target.params), len(edge.arguments))] {
					param := target.params[index]
					if slot, _, ok := local_slot(function, arg, values); ok { changed = raise_uniformity(&slots[slot], .Thread) || changed }
					if invariant[param.value] {
						// Copy-collapsed block parameter: take the exact uniformity
						// of its unique canonical operand without branch control taint.
						changed = raise_uniformity(&values[param.value], operand_uniformity(canon[param.value], values)) || changed
						if verify_operand_dv(canon[param.value], dispatch_varying) && !dispatch_varying[param.value] {
							dispatch_varying[param.value] = true
							changed = true
						}
						continue
					}
					uniformity := operand_uniformity(arg, values)
					if term.op != .LOOP_CONST || edge.target != block.edges[0].target || index != 0 {
						uniformity = max(outgoing, uniformity)
					}
					changed = raise_uniformity(&values[param.value], uniformity) || changed
					if (uniformity > .Workgroup || verify_operand_dv(arg, dispatch_varying)) && !dispatch_varying[param.value] {
						dispatch_varying[param.value] = true
						changed = true
					}
				}
			}
		}
	}
	for id in cfg.order {
		block := block_get(function, id)
		term := inst_get(function, block.terminator)
		if term == nil { continue }
		scope := block.region.scope
		if scope != .Workgroup && scope != .Subgroup { continue }
		if term.op == .IF || term.op == .IF_CONST || term.op == .LOOP_CONST {
			operands, _ := inst_operands(function, term^)
			condition: Uniformity
			for arg in operands { condition = max(condition, operand_uniformity(arg, values)) }
			if condition > scope {
				verify_error(state, term.span, "branch condition is less uniform than its declared scope")
			}
		}
	}
	return values, control
}

// canonical_params computes the trivial-phi equivalence class for block
// parameters (Braun et al. 2013). When mem2reg threads unmodified locals
// through nested merge and loop blocks, a parameter may form a copy or a
// copy-cycle of a single operand `v` across all reachable incoming edges;
// those parameters have the exact value of `v` regardless of branch direction
// and must not be poisoned by control-flow divergence at merge edges.
@(private)
canonical_params :: proc(state: ^Verify_State, cfg: Verify_CFG) -> (canon: []Operand, invariant: []bool) {
	function := cfg.function
	val_cap := len(function.values) + 1
	canon = make([]Operand, val_cap, state.scratch)
	invariant = make([]bool, val_cap, state.scratch)
	Param_Ref :: struct {
		block: Block_Id,
		index: int,
		value: Value_Id,
	}
	params := make([dynamic]Param_Ref, state.scratch)
	for target_id in cfg.order {
		if target_id == function.entry { continue }
		target := block_get(function, target_id)
		for param, index in target.params {
			append(&params, Param_Ref{target_id, index, param.value})
		}
	}
	if len(params) == 0 { return }

	resolve :: proc(canon: []Operand, op: Operand) -> Operand {
		cur := op
		for {
			vid, is_val := cur.(Value_Id)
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
			unique: Operand
			for pred_id in cfg.predecessors[item.block] {
				if cfg.index[pred_id] == 0 { continue }
				pred := block_get(function, pred_id)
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

// Resolves a pointer operand to the ALLOCA that owns it, following ACCESS chains.
// `index` is the uniformity of the indices applied on the way.
@(private)
local_slot :: proc(function: ^Function, operand: Operand, values: []Uniformity) -> (slot: Value_Id, index: Uniformity, ok: bool) {
	current, is_value := operand.(Value_Id)
	for is_value {
		def := value_get(function, current)
		if def.inst == 0 { return 0, .Const, false }
		inst := inst_get(function, def.inst)
		if inst == nil { return 0, .Const, false }
		#partial switch inst.op {
		case .ALLOCA: return current, index, true
		case .ACCESS:
			operands, _ := inst_operands(function, inst^)
			if len(operands) != 2 { return 0, .Const, false }
			index = max(index, operand_uniformity(operands[1], values))
			current, is_value = operands[0].(Value_Id)
		case: return 0, .Const, false
		}
	}
	return 0, .Const, false
}

// Mutable locals live in ALLOCA slots. A slot is as divergent as the values stored into it and the control flow
// storing them, so loads of it need not be assumed thread-varying. Any other use of the pointer
// (call argument, stored pointer, atomic) makes the slot thread-varying.
@(private)
track_local_slots :: proc(function: ^Function, inst: Inst, operands: []Operand, values, slots: []Uniformity, control: Uniformity) -> bool {
	changed := false
	escaping := operands
	#partial switch inst.op {
	case .LOAD, .ACCESS, .ALLOCA: return false
	case .STORE:
		if len(operands) == 2 {
			if slot, index, ok := local_slot(function, operands[0], values); ok {
				changed = raise_uniformity(&slots[slot], max(index, control, operand_uniformity(operands[1], values)))
			}
			escaping = operands[1:]
		}
	}
	for operand in escaping {
		if slot, _, ok := local_slot(function, operand, values); ok { changed = raise_uniformity(&slots[slot], .Thread) || changed }
	}
	return changed
}

@(private)
raise_uniformity :: proc(current: ^Uniformity, candidate: Uniformity) -> bool {
	if candidate <= current^ { return false }
	current^ = candidate
	return true
}

@(private)
operand_uniformity :: proc(operand: Operand, values: []Uniformity) -> Uniformity {
	if id, ok := operand.(Value_Id); ok {
		if valid_id(id, len(values)-1) { return values[id] }
		return .Thread
	}
	return .Const
}

@(private)
verify_operand_dv :: proc(operand: Operand, dispatch_varying: []bool) -> bool {
	if id, ok := operand.(Value_Id); ok {
		if valid_id(id, len(dispatch_varying) - 1) { return dispatch_varying[id] }
		return true
	}
	return false
}

@(private)
instruction_uniformity :: proc(state: ^Verify_State, cfg: Verify_CFG, block_id: Block_Id, op: Op, operands: []Operand,
                                  values: []Uniformity, dispatch_varying: []bool, is_compute: bool) -> (Uniformity, bool) {
	module, function := state.module, cfg.function
	#partial switch op {
	case .INPUT:
		if len(operands) != 0 {
			if kind, ok := operands[0].(Context_Kind); ok && kind <= max(Context_Kind) {
				// In Vulkan compute pipelines, SubgroupSize is uniform across the workgroup.
				if kind == .Simdgroup_Size && is_compute { return .Workgroup, false }
				cu := context_info(kind).uniformity
				return cu, kind == .Workgroup_Id || cu > .Workgroup
			}
		}
		return .Thread, true
	case .SIMDALL, .SIMDANY, .SIMDIALLEQUAL, .SIMDFALLEQUAL, .SIMDBALLEQUAL, .SIMDBALLOT, .SIMDBROADCASTFIRST:
		return .Subgroup, true
	case .GLOBAL: return .Workgroup, false
	case .LOAD:
		if len(operands) > 0 {
			if ref, ok := type_get(&module.types, operand_type(module, function, operands[0])).(Ref); ok {
				#partial switch ref.space {
				case .Immediate, .Constant:
					return max(.Workgroup, operand_uniformity(operands[0], values)), verify_operand_dv(operands[0], dispatch_varying)
				case .Storage, .Workgroup:
					if gid, idx_u, is_global := verify_global_root(function, operands[0], values); is_global {
						if !verify_global_may_write(state, cfg, gid, block_id, dispatch_varying) {
							return max(.Workgroup, idx_u), true
						}
					}
				}
			}
		}
		return .Thread, true
	case .UNDEF, .ALLOCA, .IMGLOAD, .CALL, .CALL_CONST, .SIMDELECT, .ISHELPERLANE:
		return .Thread, true
	}
	if .Convergent in op_info(op).effects || .Impure in op_info(op).effects { return .Thread, true }
	result: Uniformity
	dv := false
	for arg in operands {
		result = max(result, operand_uniformity(arg, values))
		if verify_operand_dv(arg, dispatch_varying) { dv = true }
	}
	return result, dv || result > .Workgroup
}

// compute_function_stages identifies functions that execute exclusively in
// compute pipelines (so Vulkan's workgroup-uniform SubgroupSize rule applies).
@(private)
compute_function_stages :: proc(state: ^Verify_State) -> []bool {
	module := state.module
	count := len(module.functions) + 1
	is_compute := make([]bool, count, state.scratch)
	has_non_compute := make([]bool, count, state.scratch)
	if len(module.entry_points) != 0 {
		queue := make([dynamic]struct{id: Func_Id, compute: bool}, state.scratch)
		seen := make([]u8, count, state.scratch)
		for entry in module.entry_points {
			if !valid_id(entry.function, count - 1) { continue }
			bit: u8 = 1 if entry.stage == .Compute else 2
			if seen[entry.function] & bit == 0 {
				seen[entry.function] |= bit
				append(&queue, struct{id: Func_Id, compute: bool}{entry.function, entry.stage == .Compute})
			}
		}
		for at := 0; at < len(queue); at += 1 {
			item := queue[at]
			if item.compute { is_compute[item.id] = true } else { has_non_compute[item.id] = true }
			function := function_get(module, item.id)
			if function == nil || function.definition != .Body { continue }
			bit: u8 = 1 if item.compute else 2
			for &block in function.blocks {
				for inst_id in block.instructions {
					inst := inst_get(function, inst_id)
					if inst == nil { continue }
					callee: Func_Id
					if inst.op == .CALL {
						if args, ok := inst_operands(function, inst^); ok && len(args) > 0 {
							callee, _ = args[0].(Func_Id)
						}
					} else if inst.op == .CALL_CONST {
						if tpl, ok := inst.template.?; ok { callee = tpl.callee }
					}
					if valid_id(callee, count - 1) && seen[callee] & bit == 0 {
						seen[callee] |= bit
						append(&queue, struct{id: Func_Id, compute: bool}{callee, item.compute})
					}
				}
			}
		}
		for i in 1 ..< count {
			if has_non_compute[i] { is_compute[i] = false }
		}
		return is_compute
	}
	// Library module with no entry points: mark functions using compute-only
	// operations or workgroup memory, and propagate to their callers.
	for function, idx in module.functions {
		if function == nil { continue }
		id := Func_Id(idx + 1)
		if sig, ok := type_get(&module.types, function.signature).(Signature); ok {
			for p in sig.params {
				if ref, is_ref := type_get(&module.types, p).(Ref); is_ref && ref.space == .Workgroup {
					is_compute[id] = true
				}
			}
			for ctx in sig.contexts {
				if context_info(ctx.kind).stages == {.Compute} { is_compute[id] = true }
			}
		}
		if function.definition != .Body { continue }
		for &block in function.blocks {
			for inst_id in block.instructions {
				inst := inst_get(function, inst_id)
				if inst == nil { continue }
				if inst.op == .BARRIER {
					if args, ok := inst_operands(function, inst^); ok && len(args) > 0 {
						if exec, eok := args[0].(Execution_Scope); eok && exec == .Workgroup {
							is_compute[id] = true
						}
					}
				} else if inst.op == .INPUT {
					if args, ok := inst_operands(function, inst^); ok && len(args) > 0 {
						if kind, kok := args[0].(Context_Kind); kok && kind <= max(Context_Kind) && context_info(kind).stages == {.Compute} {
							is_compute[id] = true
						}
					}
				}
			}
		}
	}
	for changed := true; changed; {
		changed = false
		for function, idx in module.functions {
			if function == nil || function.definition != .Body { continue }
			id := Func_Id(idx + 1)
			if is_compute[id] { continue }
			for &block in function.blocks {
				for inst_id in block.instructions {
					inst := inst_get(function, inst_id)
					if inst == nil { continue }
					callee: Func_Id
					if inst.op == .CALL {
						if args, ok := inst_operands(function, inst^); ok && len(args) > 0 {
							callee, _ = args[0].(Func_Id)
						}
					} else if inst.op == .CALL_CONST {
						if tpl, ok := inst.template.?; ok { callee = tpl.callee }
					}
					if valid_id(callee, count - 1) && is_compute[callee] {
						is_compute[id] = true
						changed = true
					}
				}
			}
		}
	}
	return is_compute
}

@(private)
verify_global_id :: proc(function: ^Function, operand: Operand) -> Global_Id {
	current, is_value := operand.(Value_Id)
	for is_value {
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

@(private)
verify_global_root :: proc(function: ^Function, operand: Operand, values: []Uniformity) -> (Global_Id, Uniformity, bool) {
	current, is_value := operand.(Value_Id)
	index: Uniformity
	for is_value {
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
			index = max(index, operand_uniformity(operands[1], values))
			current, is_value = operands[0].(Value_Id)
		case:
			return 0, .Const, false
		}
	}
	return 0, .Const, false
}

@(private)
verify_collect_global_writes :: proc(state: ^Verify_State) -> Verify_Global_Writes {
	module := state.module
	cap_g := len(module.globals) + 1
	writes := Verify_Global_Writes{
		sites = make([][dynamic]Verify_Write_Site, cap_g, state.scratch),
		escaped = make([]bool, cap_g, state.scratch),
	}
	for i in 0 ..< cap_g {
		writes.sites[i].allocator = state.scratch
	}
	param_writes := verify_param_writes(state)
	for function in module.functions {
		if function == nil || function.definition != .Body { continue }
		for &block, bidx in function.blocks {
			block_id := Block_Id(bidx + 1)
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
									if g := verify_global_id(function, arg); valid_id(g, len(module.globals)) {
										if arg_idx >= len(pflags) || pflags[arg_idx] {
											append(&writes.sites[g], Verify_Write_Site{function, block_id})
										}
									}
								}
								continue
							}
						} else if !state.specialized && callee.definition == .External {
							// External callee body is unavailable until linking; .Specialized
							// verification checks the linked body.
							continue
						}
					}
				}
				for operand in operands {
					if g := verify_global_id(function, operand); valid_id(g, len(module.globals)) {
						append(&writes.sites[g], Verify_Write_Site{function, block_id})
					}
				}
			}
			for edge in block.edges {
				for arg in edge.arguments {
					if g := verify_global_id(function, arg); valid_id(g, len(module.globals)) {
						writes.escaped[g] = true
					}
				}
			}
		}
	}
	return writes
}

@(private)
verify_param_writes :: proc(state: ^Verify_State) -> map[^Function][]bool {
	module := state.module
	result := make(map[^Function][]bool, len(module.functions), state.scratch)
	for function in module.functions {
		if function == nil || function.definition != .Body { continue }
		entry := block_get(function, function.entry)
		if entry == nil { continue }
		result[function] = make([]bool, len(entry.params), state.scratch)
	}
	param_index :: proc(function: ^Function, operand: Operand) -> int {
		entry := block_get(function, function.entry)
		if entry == nil { return -1 }
		cur, is_val := operand.(Value_Id)
		for is_val {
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
		for function in module.functions {
			if function == nil || function.definition != .Body { continue }
			flags, has := result[function]
			if !has || len(flags) == 0 { continue }
			for &block in function.blocks {
				for inst_id in block.instructions {
					inst := inst_get(function, inst_id)
					if inst == nil { continue }
					#partial switch inst.op {
					case .LOAD, .ACCESS, .GLOBAL:
						continue
					}
					operands, ok := inst_operands(function, inst^)
					if !ok { continue }
					if inst.op == .CALL && len(operands) > 0 {
						if callee_id, is_func := operands[0].(Func_Id); is_func {
							if callee := function_get(module, callee_id); callee != nil && callee.definition == .Body {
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
verify_global_may_write :: proc(state: ^Verify_State, cfg: Verify_CFG, id: Global_Id, load_block: Block_Id, dispatch_varying: []bool) -> bool {
	if !valid_id(id, len(state.writes.sites) - 1) { return true }
	if state.writes.escaped[id] { return true }
	for site in state.writes.sites[id] {
		if site.function != cfg.function { return true }
		if !verify_separated_by_dispatch_if(state, cfg, dispatch_varying, site.block, load_block) { return true }
	}
	return false
}

@(private)
verify_separated_by_dispatch_if :: proc(state: ^Verify_State, cfg: Verify_CFG, dispatch_varying: []bool, a, b: Block_Id) -> bool {
	if a == b || !valid_id(a, len(cfg.idom) - 1) || !valid_id(b, len(cfg.idom) - 1) { return false }
	if cfg.index[a] == 0 || cfg.index[b] == 0 { return false }
	left, right := a, b
	for left != right {
		if cfg.index[left] > cfg.index[right] { left = cfg.idom[left] } else { right = cfg.idom[right] }
		if left == 0 || right == 0 { return false }
	}
	lca := left
	if lca == a || lca == b { return false }
	block := block_get(cfg.function, lca)
	term := inst_get(cfg.function, block.terminator)
	if term == nil || term.op != .IF || len(block.edges) != 2 { return false }
	args, ok := inst_operands(cfg.function, term^)
	if !ok || len(args) == 0 || verify_operand_dv(args[0], dispatch_varying) { return false }
	e0 := block.edges[0].target
	e1 := block.edges[1].target
	in_arms := (dominates(cfg, e0, a) && dominates(cfg, e1, b)) || (dominates(cfg, e1, a) && dominates(cfg, e0, b))
	if !in_arms { return false }
	return !verify_can_reach(cfg, a, b, state.scratch) && !verify_can_reach(cfg, b, a, state.scratch)
}

@(private)
verify_can_reach :: proc(cfg: Verify_CFG, from, target: Block_Id, scratch: mem.Allocator) -> bool {
	visited := make([]bool, len(cfg.idom), scratch)
	stack := make([dynamic]Block_Id, scratch)
	append(&stack, from)
	visited[from] = true
	for len(stack) != 0 {
		cur := pop(&stack)
		if cur == target { return true }
		for edge in block_get(cfg.function, cur).edges {
			if edge.target == target { return true }
			if valid_id(edge.target, len(visited) - 1) && !visited[edge.target] {
				visited[edge.target] = true
				append(&stack, edge.target)
			}
		}
	}
	return false
}

@(private)
operand_type :: proc(module: ^Module, function: ^Function, operand: Operand) -> Type_Id {
	#partial switch id in operand {
	case Value_Id: return value_get(function, id).type
	case Const_Id: return const_get(&module.constants, id).type
	case Type_Id: return generic_value_type(&module.types, function, id)
	}
	return 0
}

@(private)
generic_value_type :: proc(types: ^Type_Table, function: ^Function, id: Type_Id) -> Type_Id {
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
verify_use :: proc(state: ^Verify_State, cfg: Verify_CFG, operand: Operand, block: Block_Id, slot: int, specialized: bool) -> bool {
	module := state.module
	switch data in operand {
	case nil: return false
	case Value_Id:
		definition := value_get(cfg.function, data)
		if definition.type == 0 || (specialized && !concrete_id(state, definition.type)) { return false }
		if definition.inst != 0 {
			inst := inst_get(cfg.function, definition.inst)
			if inst == nil || (inst.result != data && inst.secondary_result != data) { return false }
			position := cfg.positions[definition.inst]
			if position.block != definition.block { return false }
			if definition.block == block { return position.index < slot }
		} else {
			owner := block_get(cfg.function, definition.block)
			if owner == nil || definition.param < 0 || definition.param >= len(owner.params) || owner.params[definition.param].value != data { return false }
		}
		return dominates(cfg, definition.block, block)
	case Const_Id:
		constant := const_get(&module.constants, data)
		_, symbolic := constant.value.(Expr_Id)
		return constant.type != 0 && (!specialized || (!symbolic && concrete_id(state, constant.type)))
	case Global_Id: return valid_id(data, len(module.globals))
	case Func_Id: return function_get(module, data) != nil
	case Type_Id: return type_get(&module.types, data) != nil && (!specialized || concrete_id(state, data))
	case Context_Kind: return data <= max(Context_Kind)
	case Execution_Scope: return data <= max(Execution_Scope)
	case Memory_Order: return data <= max(Memory_Order)
	case Op: return data <= max(Op)
	case Literal_Operand: return true
	}
	return false
}

@(private)
verify_inst :: proc(state: ^Verify_State, cfg: Verify_CFG, check: ^Function_Check, block: Block_Id, id: Inst_Id, inst: ^Inst,
                    signature: Signature, specialized: bool, uniformity: []Uniformity, control: Uniformity) {
	function := cfg.function
	types := &state.module.types
	info := op_info(inst.op)
	check.stages &= info.stages
	if specialized && info.phase == .CONST { verify_error(state, inst.span, "compile-time instruction remains in specialized code") }
	if inst.op == .PHI { verify_error(state, inst.span, "phi inputs must be represented by block parameters") }
	if inst.template != nil && inst.op != .CALL_CONST { verify_error(state, inst.span, "template arguments are attached to a non-template call") }
	result_ids := [2]Value_Id{inst.result, inst.secondary_result}
	result_types := [2]Type_Id{inst.type, inst.secondary_type}
	results := 0
	for value, index in result_ids {
		type := result_types[index]
		if value != 0 {
			results += 1
			if value_get(function, value) != (Value_Def{type, block, id, 0}) || !type_is_data(types, type) ||
			   (specialized && !concrete_id(state, type)) || (index != 0 && value == inst.result) {
				verify_error(state, inst.span, "invalid instruction result definition")
			}
		} else if type != 0 { verify_error(state, inst.span, "result type has no value definition") }
	}
	if (info.results != 255 && results != int(info.results)) || (inst.result == 0 && inst.secondary_result != 0) {
		verify_error(state, inst.span, "wrong number of instruction results")
	}
	operands, ok := inst_operands(function, inst^)
	if !ok || !valid_arity(inst.op, info, len(operands)) {
		verify_error(state, inst.span, "wrong number or range of instruction operands")
		return
	}
	for operand in operands {
		if !verify_use(state, cfg, operand, block, cfg.positions[id].index, specialized) {
			verify_error(state, inst.span, "invalid operand or definition does not dominate its use")
			return
		}
	}
	scope := info.scope
	if .Derivative in info.effects { scope = min(scope, .Subgroup) }
	if inst.op == .BARRIER {
		execution, execution_ok := operands[0].(Execution_Scope)
		memory, memory_ok := operands[1].(Execution_Scope)
		_, order_ok := operands[2].(Memory_Order)
		if !execution_ok || !memory_ok || !order_ok || execution == .Thread || execution == .Device || memory < execution {
			verify_error(state, inst.span, "invalid barrier execution scope, memory scope, or order")
		} else if execution == .Workgroup {
			scope = .Workgroup
			check.stages &= {.Compute}
		} else {
			scope = .Subgroup
		}
	}
	if control > scope { verify_error(state, inst.span, "instruction requires more uniform control flow") }
	check.scope = min(check.scope, scope)
	#partial switch inst.op {
	case .CALL, .CALL_CONST:
		verify_call(state, function, check, inst^, operands, control, specialized)
		return
	case .RETURN:
		_, is_void := type_get(types, signature.result).(Void)
		if (is_void && len(operands) != 0) ||
		   (!is_void && (len(operands) != 1 || operand_type(state.module, function, operands[0]) != signature.result)) {
			verify_error(state, inst.span, "return operands do not match the signature")
		}
		return
	case .ASSUME:
		if !shape_fits(types, operand_type(state.module, function, operands[0]), .BOOL, 1, 32) {
			verify_error(state, inst.span, "assume requires a b32 condition")
		}
		return
	case .IF, .IF_CONST:
		condition := operand_type(state.module, function, operands[0])
		if !is_scalar_type(types, condition) || !matches_kinds(types, condition, .BOOL) ||
		   (inst.op == .IF_CONST && operand_uniformity(operands[0], uniformity) != .Const) {
			verify_error(state, inst.span, "invalid branch condition")
		}
		return
	case .LOOP_CONST:
		wanted := operand_type(state.module, function, operands[0])
		for arg in operands {
			if operand_type(state.module, function, arg) != wanted || !is_scalar_type(types, wanted) ||
			   !matches_kinds(types, wanted, .INT) || operand_uniformity(arg, uniformity) != .Const {
				verify_error(state, inst.span, "const loop requires matching compile-time scalar integer bounds and step")
				break
			}
		}
		if step, known := literal_index(state.module, operands[2]); known && step == 0 {
			verify_error(state, inst.span, "const loop step is zero")
		}
		edges := block_get(function, block).edges
		if len(edges) != 0 && (len(edges[0].arguments) == 0 || edges[0].arguments[0] != operands[0]) {
			verify_error(state, inst.span, "const loop must pass its lower bound to the induction parameter")
		}
		return
	case .INPUT:
		kind, valid := operands[0].(Context_Kind)
		if !valid {
			verify_error(state, inst.span, "input requires a context operand")
			return
		}
		ctx := context_info(kind)
		check.stages &= ctx.stages
		if !context_type_matches(types, inst.type, ctx.type_name) { verify_error(state, inst.span, "input result has the wrong context type") }
		return
	}
	if !verify_typing(state.module, function, inst^, operands, info) { verify_error(state, inst.span, "instruction operand or result types do not match its opcode") }
}

@(private)
valid_arity :: proc(op: Op, info: Op_Info, count: int) -> bool {
	#partial switch op {
	case .IF, .IF_CONST: return count == 1
	case .LOOP, .BR, .BREAK, .CONTINUE, .YIELD, .KILL: return count == 0
	case .LOOP_CONST: return count == 3
	case .CALL_CONST: return count <= 254
	}
	return count >= int(info.min_operands) && count <= int(info.max_operands)
}

@(private)
verify_call :: proc(state: ^Verify_State, function: ^Function, check: ^Function_Check, inst: Inst, operands: []Operand,
                    control: Uniformity, specialized: bool) {
	module := state.module
	types := &module.types
	callee: Func_Id
	arguments := operands
	bindings: []Generic_Arg
	if inst.op == .CALL_CONST {
		if template, ok := inst.template.?; ok { callee, bindings = template.callee, template.arguments }
	} else {
		callee, _ = operands[0].(Func_Id)
		arguments = operands[1:]
	}
	target := function_get(module, callee)
	if target == nil {
		verify_error(state, inst.span, "invalid call target")
		return
	}
	append(&check.calls, Call_Check{callee, control, inst.span})
	signature, ok := type_get(types, target.signature).(Signature)
	if !ok || len(bindings) != len(signature.generics) || len(arguments) != len(signature.params) + len(signature.contexts) ||
	   (specialized && !concrete_id(state, target.signature)) || (inst.op == .CALL && signature.compile_time) {
		verify_error(state, inst.span, "call arguments or specialization do not match the callee signature")
		return
	}
	for id, index in signature.generics {
		param := type_get(types, id).(Generic_Param)
		valid := false
		switch constraint in param.constraint {
		case nil:
		case Bound:
			if type, bound_ok := bindings[index].(Type_Id); bound_ok { valid = matches_bound(types, type, constraint) }
		case Type_Id:
			if constant, const_ok := bindings[index].(Const_Id); const_ok {
				valid = const_get(&module.constants, constant).type == constraint
			} else if expr, expr_ok := bindings[index].(Expr_Id); expr_ok {
				_, valid = feature_expr_get(&module.constants, expr)
			} else if generic, forwarded := bindings[index].(Type_Id); forwarded && !specialized {
				valid = generic_value_type(types, function, generic) == constraint
			}
		}
		if !valid { verify_error(state, inst.span, "generic argument does not satisfy its parameter constraint") }
	}
	for type, index in signature.params {
		if !matches_template_type(module, type, operand_type(module, function, arguments[index]), signature.generics, bindings) {
			verify_error(state, inst.span, "call argument type does not match the parameter")
		}
	}
	for param, index in signature.contexts {
		arg := arguments[len(signature.params)+index]
		if !matches_template_type(module, param.type, operand_type(module, function, arg), signature.generics, bindings) {
			verify_error(state, inst.span, "call context argument type does not match the parameter")
		}
	}
	_, is_void := type_get(types, signature.result).(Void)
	if inst.secondary_result != 0 || (is_void && inst.result != 0) ||
	   (!is_void && !matches_template_type(module, signature.result, inst.type, signature.generics, bindings, !specialized)) {
		verify_error(state, inst.span, "call result type does not match the callee")
	}
}

@(private)
matches_template_type :: proc(module: ^Module, pattern, actual: Type_Id, params: []Type_Id, arguments: []Generic_Arg,
                              allow_dependent_count: bool = false) -> bool {
	if actual == 0 { return false }
	if pattern == actual { return true }
	types := &module.types
	actual_type := type_get(types, actual)
	#partial switch expected in type_get(types, pattern) {
	case Generic_Param:
		for param, index in params {
			if param == pattern { return arguments[index] == Generic_Arg(actual) }
		}
	case Vector:
		if vector, ok := actual_type.(Vector); ok {
			return vector.lanes == expected.lanes && matches_template_type(module, expected.element, vector.element, params, arguments)
		}
	case Matrix:
		if shape, ok := actual_type.(Matrix); ok {
			return shape.rows == expected.rows && shape.columns == expected.columns &&
			       matches_template_type(module, expected.element, shape.element, params, arguments)
		}
	case Ref:
		if ref, ok := actual_type.(Ref); ok {
			return ref.space == expected.space && ref.access == expected.access && matches_template_type(module, expected.target, ref.target, params, arguments)
		}
	case Resource:
		resource, ok := actual_type.(Resource)
		if !ok || resource.kind != expected.kind || resource.dimension != expected.dimension ||
		   resource.format != expected.format || resource.access != expected.access || resource.depth != expected.depth ||
		   resource.arrayed != expected.arrayed || resource.multisampled != expected.multisampled { return false }
		return resource.texel == expected.texel || matches_template_type(module, expected.texel, resource.texel, params, arguments)
	case Struct:
		structure, ok := actual_type.(Struct)
		if !ok || structure.identity != expected.identity || len(structure.arguments) != len(expected.arguments) { return false }
		for param, index in expected.arguments {
			arg := structure.arguments[index]
			if param == arg { continue }
			want, type_argument := param.(Type_Id)
			if !type_argument { return false }
			if have, type_ok := arg.(Type_Id); type_ok && matches_template_type(module, want, have, params, arguments) { continue }
			found := false
			for formal, slot in params {
				if want == formal && arguments[slot] == arg { found = true; break }
			}
			if !found { return false }
		}
		return true
	case Array:
		array, ok := actual_type.(Array)
		if !ok || !matches_template_type(module, expected.element, array.element, params, arguments, allow_dependent_count) { return false }
		if array.count == expected.count { return true }
		if count_param, generic := expected.count.(Type_Id); generic {
			for param, index in params {
				if param != count_param { continue }
				if id, constant := arguments[index].(Const_Id); constant {
					literal, literal_ok := const_get(&module.constants, id).value.(Literal)
					return literal_ok && len(literal.lanes) == 1 && array.count == Array_Count(literal.lanes[0])
				}
				if expr, symbolic := arguments[index].(Expr_Id); symbolic { return array.count == Array_Count(expr) }
				if generic, forwarded := arguments[index].(Type_Id); forwarded { return array.count == Array_Count(generic) }
				return false
			}
			if allow_dependent_count {
				formal, is_formal := type_get(types, count_param).(Generic_Param)
				constraint, is_value := formal.constraint.(Type_Id)
				if !is_formal || !is_value || !is_scalar_type(types, constraint) || !matches_kinds(types, constraint, .INT) { return false }
				#partial switch count in array.count {
				case u64: return true
				case Type_Id:
					param, is_param := type_get(types, count).(Generic_Param)
					return is_param && param.constraint == formal.constraint
				case Expr_Id:
					_, is_expr := feature_expr_get(&module.constants, count)
					return is_expr
				}
			}
		}
	}
	return false
}

@(private)
Scalar_Shape :: struct {scalar: Scalar, rows, columns: u8}

@(private)
scalar_shape :: proc(types: ^Type_Table, id: Type_Id) -> (Scalar_Shape, bool) {
	#partial switch type in type_get(types, id) {
	case Scalar: return {type, 1, 1}, true
	case Enum: return scalar_shape(types, type.base)
	case Domain: return scalar_shape(types, type.underlying)
	case Vector:
		element, ok := scalar_shape(types, type.element)
		return {element.scalar, type.lanes, 1}, ok
	case Matrix:
		element, ok := scalar_shape(types, type.element)
		return {element.scalar, type.rows, type.columns}, ok
	}
	return {}, false
}

@(private)
is_scalar_type :: proc(types: ^Type_Table, id: Type_Id) -> bool {
	shape, ok := scalar_shape(types, id)
	return ok && shape.rows == 1 && shape.columns == 1
}

@(private)
matches_kinds :: proc(types: ^Type_Table, id: Type_Id, kinds: Op_Kinds) -> bool {
	if kinds == .ANY { return true }
	shape, ok := scalar_shape(types, id)
	if !ok { return false }
	class := scalar_info(shape.scalar).class
	switch kinds {
	case .ANY: return true
	case .BOOL: return class == .Bool
	case .FLOAT: return class == .Float
	case .INT: return class == .Sint || class == .Uint
	case .NUMBER: return class != .Bool
	case .SINT: return class == .Sint
	case .UINT: return class == .Uint
	}
	return false
}

@(private)
matches_bound :: proc(types: ^Type_Table, id: Type_Id, bound: Bound) -> bool {
	if !type_is_data(types, id) || bound > max(Bound) { return false }
	if bound == .Any { return true }
	if param, generic := type_get(types, id).(Generic_Param); generic {
		param_bound, ok := param.constraint.(Bound)
		if !ok { return false }
		if bound >= .Readable || param_bound >= .Readable { return param_bound == bound }
		want, want_forms := bound_numeric_mask(bound)
		have, have_forms := bound_numeric_mask(param_bound)
		return have != {} && have & ~want == {} && have_forms & ~want_forms == 0
	}
	if bound >= .Readable {
		ref, ok := type_get(types, id).(Ref)
		if !ok { return false }
		if bound == .Readable { return ref.access != .Write }
		if bound == .Writable { return ref.access != .Read }
		return ref.access == .Read_Write && (ref.space == .Workgroup || ref.space == .Storage || ref.space == .Image) &&
		       is_scalar_type(types, ref.target) && matches_kinds(types, ref.target, .NUMBER)
	}
	shape, ok := scalar_shape(types, id)
	if !ok || shape.columns != 1 { return false }
	kinds, forms := bound_numeric_mask(bound)
	form := u8(1) if shape.rows == 1 else u8(2)
	return form & forms != 0 && scalar_info(shape.scalar).class in kinds
}

@(private)
bound_numeric_mask :: proc(bound: Bound) -> (Scalar_Class_Set, u8) {
	if bound == .Any || bound >= .Readable { return {}, 0 }
	masks := [6]Scalar_Class_Set{{.Sint, .Uint, .Float}, {.Sint, .Uint}, {.Sint}, {.Uint}, {.Float}, {.Bool}}
	index := int(bound)-1
	return masks[index % len(masks)], u8(index/len(masks)+1)
}

@(private)
context_type_matches :: proc(types: ^Type_Table, id: Type_Id, name: string) -> bool {
	shape, ok := scalar_shape(types, id)
	if !ok || shape.columns != 1 { return false }
	scalar := scalar_info(shape.scalar).name
	if shape.rows == 1 { return scalar == name }
	return len(name) == len(scalar)+2 && name[:len(scalar)] == scalar &&
	       name[len(scalar)] == 'x' && name[len(scalar)+1] == '0' + shape.rows
}

@(private)
Rule_Kind :: enum u8 {None, Value, Number, Numeric, Vector, Square, Ranged, Same, Splat, Lane}

@(private)
Type_Rule :: struct {kind: Rule_Kind, column: u8, kinds: Op_Kinds, lanes, bits: i8}

@(private, rodata)
type_rules := #partial [Op_Typing][6]Type_Rule{
	.SAME = {0 = {kind = .Value}, 1 = {kind = .Same, column = 0}, 2 = {kind = .Same, column = 0}, 3 = {kind = .Same, column = 0}, 4 = {kind = .Same, column = 0}, 5 = {kind = .Same, column = 0}},
	.SAME_W32 = {0 = {kind = .Numeric}, 1 = {kind = .Same, column = 0}, 2 = {kind = .Same, column = 0}, 3 = {kind = .Same, column = 0}, 4 = {kind = .Same, column = 0}, 5 = {kind = .Same, column = 0}},
	.SAME_MATRIX = {0 = {kind = .Number}, 1 = {kind = .Same, column = 0}, 2 = {kind = .Same, column = 0}, 3 = {kind = .Same, column = 0}, 4 = {kind = .Same, column = 0}, 5 = {kind = .Same, column = 0}},
	.SAME_SPLAT = {0 = {kind = .Number}, 1 = {kind = .Same, column = 0}, 2 = {kind = .Splat, column = 0}, 3 = {kind = .Splat, column = 0}, 4 = {kind = .Splat, column = 0}, 5 = {kind = .Splat, column = 0}},
	.BFE = {0 = {kind = .Value}, 2 = {kind = .Splat, column = 0}, 3 = {kind = .Value, kinds = .UINT, lanes = 1, bits = 32}, 4 = {kind = .Value, kinds = .UINT, lanes = 1, bits = 32}},
	.BFI = {0 = {kind = .Value}, 2 = {kind = .Splat, column = 0}, 3 = {kind = .Splat, column = 0}, 4 = {kind = .Value, kinds = .UINT, lanes = 1, bits = 32}, 5 = {kind = .Value, kinds = .UINT, lanes = 1, bits = 32}},
	.CLASSIFY = {0 = {kind = .Value, kinds = .BOOL, column = 2, lanes = -1, bits = 32}, 2 = {kind = .Value}},
	.NURI = {2 = {kind = .Same, column = 0}},
	.INDUCTION = {0 = {kind = .Value, kinds = .INT, lanes = 1, bits = 0}, 2 = {kind = .Same, column = 0}},
	.LATCH = {2 = {kind = .Value, kinds = .INT, lanes = 1, bits = 0}, 3 = {kind = .Same, column = 2}},
	.POWER = {0 = {kind = .Number}, 2 = {kind = .Same, column = 0}},
	.DOT = {0 = {kind = .Lane, column = 2}, 2 = {kind = .Vector}, 3 = {kind = .Same, column = 2}},
	.CROSS = {0 = {kind = .Value, kinds = .FLOAT, lanes = 3, bits = 0}, 2 = {kind = .Same, column = 0}, 3 = {kind = .Same, column = 0}},
	.MEMBER = {0 = {kind = .Value, kinds = .BOOL, lanes = 1, bits = 32}, 2 = {kind = .Ranged}},
	.RANK = {0 = {kind = .Value, kinds = .UINT, lanes = 1, bits = 32}, 2 = {kind = .Ranged}},
	.REDUCE = {0 = {kind = .Value, kinds = .BOOL, lanes = 1, bits = 32}, 2 = {kind = .Vector}},
	.SELECT = {2 = {kind = .Value, column = 0, lanes = -2, bits = 32, kinds = .BOOL}, 3 = {kind = .Splat, column = 0}, 4 = {kind = .Splat, column = 0}},
	.INSERT = {0 = {kind = .Same, column = 2}},
	.SLOT = {0 = {kind = .Value, kinds = .UINT, lanes = 1, bits = 32}},
	.QUERYLOD = {0 = {kind = .Value, kinds = .FLOAT, lanes = 1, bits = 32}, 1 = {kind = .Same, column = 0}},
	.ABSDIFF = {0 = {kind = .Value}, 2 = {kind = .Value, kinds = .SINT, column = 0, lanes = -1, bits = -1}, 3 = {kind = .Same, column = 2}},
	.DETERMINANT = {0 = {kind = .Lane, column = 2}, 2 = {kind = .Square}},
	.INVERSE = {0 = {kind = .Same, column = 2}, 2 = {kind = .Square}},
	.ILOGB = {0 = {kind = .Value, column = 2, lanes = -1, bits = 32}, 2 = {kind = .Value, kinds = .FLOAT}},
	.LDEXP = {0 = {kind = .Numeric, kinds = .FLOAT}, 2 = {kind = .Same, column = 0}, 3 = {kind = .Value, kinds = .SINT, column = 0, lanes = -1, bits = 32}},
	.LENGTH = {0 = {kind = .Lane, column = 2}, 2 = {kind = .Numeric, kinds = .FLOAT}},
	.DISTANCE = {0 = {kind = .Lane, column = 2}, 2 = {kind = .Numeric, kinds = .FLOAT}, 3 = {kind = .Same, column = 2}},
	.REFRACT = {0 = {kind = .Numeric, kinds = .FLOAT}, 2 = {kind = .Same, column = 0}, 3 = {kind = .Same, column = 0}, 4 = {kind = .Lane, column = 0}},
	.PACK2 = {0 = {kind = .Value, kinds = .UINT, lanes = 1, bits = 32}, 2 = {kind = .Value, lanes = 2, bits = 32}},
	.PACK3 = {0 = {kind = .Value, kinds = .UINT, lanes = 1, bits = 32}, 2 = {kind = .Value, lanes = 3, bits = 32}},
	.PACK4 = {0 = {kind = .Value, kinds = .UINT, lanes = 1, bits = 32}, 2 = {kind = .Value, lanes = 4, bits = 32}},
	.UNPACK2 = {0 = {kind = .Value, lanes = 2, bits = 32}, 2 = {kind = .Value, kinds = .UINT, lanes = 1, bits = 32}},
	.UNPACK3 = {0 = {kind = .Value, lanes = 3, bits = 32}, 2 = {kind = .Value, kinds = .UINT, lanes = 1, bits = 32}},
	.UNPACK4 = {0 = {kind = .Value, lanes = 4, bits = 32}, 2 = {kind = .Value, kinds = .UINT, lanes = 1, bits = 32}},
	.PACKHALF = {0 = {kind = .Value, kinds = .UINT, column = 2, lanes = -1, bits = 32}, 2 = {kind = .Value, kinds = .FLOAT, column = 0, lanes = -1, bits = 32}},
	.UNPACKHALF = {0 = {kind = .Value, kinds = .FLOAT, column = 2, lanes = -1, bits = 32}, 2 = {kind = .Value, kinds = .UINT, column = 0, lanes = -1, bits = 32}},
	.DOT4ADD = {0 = {kind = .Value, lanes = 1, bits = 32}, 2 = {kind = .Value, kinds = .UINT, lanes = 1, bits = 32}, 3 = {kind = .Same, column = 2}, 4 = {kind = .Same, column = 0}},
	.DOT2ADD = {0 = {kind = .Value, kinds = .FLOAT, lanes = 1, bits = 32}, 2 = {kind = .Value, kinds = .FLOAT, lanes = 2, bits = 16}, 3 = {kind = .Same, column = 2}, 4 = {kind = .Same, column = 0}},
	.FREXP = {0 = {kind = .Same, column = 2}, 1 = {kind = .Value, kinds = .SINT, column = 2, lanes = -1, bits = 32}, 2 = {kind = .Numeric, kinds = .FLOAT}},
	.ELECT = {0 = {kind = .Value, kinds = .BOOL, lanes = 1, bits = 32}, 2 = {kind = .Same, column = 0}},
	.ALLEQUAL = {0 = {kind = .Value, kinds = .BOOL, lanes = 1, bits = 32}, 2 = {kind = .Value}},
	.BALLOT = {0 = {kind = .Value, kinds = .UINT, lanes = 4, bits = 32}, 2 = {kind = .Value, lanes = 1, bits = 32}},
	.BALLOTBIT = {0 = {kind = .Value, kinds = .BOOL, lanes = 1, bits = 32}, 2 = {kind = .Value, lanes = 4, bits = 32}, 3 = {kind = .Value, lanes = 1, bits = 32}},
	.BALLOTCOUNT = {0 = {kind = .Value, lanes = 1, bits = 32}, 2 = {kind = .Value, lanes = 4, bits = 32}},
	.BROADCASTFIRST = {0 = {kind = .Value}, 2 = {kind = .Same, column = 0}},
	.BROADCAST = {0 = {kind = .Value}, 2 = {kind = .Same, column = 0}, 3 = {kind = .Value, kinds = .UINT, lanes = 1, bits = 32}},
	.PHI = {2 = {kind = .Same, column = 0}, 3 = {kind = .Same, column = 0}, 4 = {kind = .Same, column = 0}, 5 = {kind = .Same, column = 0}},
	.BRANCH = {2 = {kind = .Value, kinds = .BOOL, lanes = 1, bits = 32}},
}

@(private)
verify_typing :: proc(module: ^Module, function: ^Function, inst: Inst, operands: []Operand, info: Op_Info) -> bool {
	types := &module.types
	operand_types: [255]Type_Id
	if !verify_operand_encoding(module, function, info.encoding, operands) { return false }
	for arg, index in operands { operand_types[index] = operand_type(module, function, arg) }
	first := 0
	named: Type_Id
	if info.encoding == .TYPED {
		named = operands[0].(Type_Id)
		first = 1
	}
	args := operand_types[first:len(operands)]
	columns := [5]Type_Id{inst.type, inst.secondary_type, 0, 0, 0}
	copy(columns[2:], args)
	for type, index in columns {
		if type != 0 && !check_type_rule(types, type_rules[info.typing][index], info.kinds, columns, type) { return false }
	}
	if len(args) > 3 {
		for type in args[3:] {
			if type != 0 && !check_type_rule(types, type_rules[info.typing][5], info.kinds, columns, type) { return false }
		}
	}
	want, second, src, arg, extra := columns[0], columns[1], columns[2], columns[3], columns[4]
	#partial switch info.typing {
	case .COMPARE:
		shape, ok := scalar_shape(types, named)
		if !ok { return matches_bound(types, named, .Any) && (src == named || arg == named) }
		return matches_kinds(types, named, info.kinds) && shape.columns == 1 && shape_fits(types, want, .BOOL, shape.rows, 32) &&
		       splat_type(types, src, named) && splat_type(types, arg, named) && (src == named || arg == named)
	case .CONVERT, .BITCAST:
		if named != src { return false }
		input, in_ok := scalar_shape(types, src)
		output, out_ok := scalar_shape(types, want)
		if !in_ok || !out_ok {
			if info.typing == .BITCAST {
				if resource, ok := type_get(types, src).(Resource); ok { return handle_bitcast(types, resource, want) }
				if resource, ok := type_get(types, want).(Resource); ok { return handle_bitcast(types, resource, src) }
			}
			return src == want
		}
		from, to := scalar_info(input.scalar), scalar_info(output.scalar)
		if info.typing == .BITCAST {
			return from.class != .Bool && to.class != .Bool &&
			       int(input.rows)*int(input.columns)*int(from.bits) == int(output.rows)*int(output.columns)*int(to.bits)
		}
		return input.rows == output.rows && input.columns == output.columns && (from.class == .Bool) == (to.class == .Bool)
	case .POWER:
		shape, ok := scalar_shape(types, want)
		return ok && (shape.columns == 1 || shape.columns == shape.rows)
	case .PRODUCT, .TRANSPOSE:
		left, left_ok := scalar_shape(types, src)
		right, right_ok := scalar_shape(types, arg)
		result, result_ok := scalar_shape(types, want)
		if !left_ok || !result_ok || left.scalar != result.scalar || !matches_kinds(types, src, info.kinds) { return false }
		if info.typing == .TRANSPOSE {
			return left.columns > 1 && left.rows == result.columns && left.columns == result.rows
		}
		if !right_ok || left.scalar != right.scalar { return false }
		if left.columns == 1 {
			return right.columns > 1 && left.rows == right.rows && result.columns == 1 && result.rows == right.columns
		}
		return left.columns == right.rows && result.rows == left.rows && result.columns == right.columns
	case .CONSTRUCT:
		if shape, ok := type_get(types, want).(Vector); ok {
			lanes := 0
			for operand_type in args {
				value, shape_ok := scalar_shape(types, operand_type)
				if !shape_ok || value.columns != 1 || !lane_type(types, shape.element, operand_type) { return false }
				lanes += int(value.rows)
			}
			return lanes == int(shape.lanes)
		}
		count, ok := aggregate_count(types, want)
		if !ok || u64(len(args)) != count { return false }
		for type, index in args {
			if !aggregate_member_matches(types, want, type, u64(index), true) { return false }
		}
		return true
	case .EXTRACT, .INSERT, .ACCESS:
		base, member := src, want
		index := 1
		if info.typing == .INSERT { member, index = arg, 2 }
		if info.typing == .ACCESS {
			source, source_ok := type_get(types, src).(Ref)
			result, result_ok := type_get(types, want).(Ref)
			if !source_ok || !result_ok || source.space != result.space || source.access != result.access { return false }
			base, member = source.target, result.target
		}
		subscript, literal := literal_index(module, operands[index])
		if !literal && !shape_fits(types, args[index], .INT, 1, 0) { return false }
		return aggregate_member_matches(types, base, member, subscript, literal)
	case .SHUFFLE:
		input, input_ok := type_get(types, src).(Vector)
		output, output_ok := scalar_shape(types, want)
		mask, mask_ok := operands[1].(Literal_Operand)
		if !input_ok || !output_ok || !mask_ok || output.columns != 1 || !lane_type(types, input.element, want) { return false }
		for lane: u8; lane < output.rows; lane += 1 {
			if (u64(mask) >> (2*lane)) & 3 >= u64(input.lanes) { return false }
		}
		return true
	case .ALLOCA:
		result, ok := type_get(types, want).(Ref)
		return ok && result.target == named && result.access == .Read_Write && (result.space == .Thread || result.space == .Function)
	case .GLOBAL:
		id := operands[0].(Global_Id)
		global, _ := global_get(module, id)
		if _, handle := type_get(types, global.type).(Resource); handle { return want == global.type }
		if _, spec := global.binding.(Spec_Const_Binding); spec { return want == global.type }
		result, ok := type_get(types, want).(Ref)
		if !ok || result.target != global.type || result.access != global.access { return false }
		switch _ in global.binding {
		case Storage_Binding: return result.space == .Storage
		case Constant_Binding: return result.space == .Constant || result.space == .Uniform
		case Immediate_Binding: return result.space == .Immediate
		case Workgroup_Binding: return result.space == .Workgroup
		case Spec_Const_Binding, nil: return false
		}
	case .LOAD, .STORE, .ATOMIC:
		ref, ok := type_get(types, src).(Ref)
		if !ok { return false }
		if info.typing == .LOAD { return ref.access != .Write && ref.target == want }
		if info.typing == .STORE { return ref.access != .Read && ref.target == arg }
		if !matches_bound(types, src, .Atomic) || !matches_kinds(types, ref.target, info.kinds) { return false }
		if want != 0 && want != ref.target { return false }
		if info.encoding != .LOAD && ref.target != arg { return false }
		return info.encoding != .CMPXCHG || ref.target == extra
	case .TEXEL, .IMGLOAD, .IMGSTORE, .LAYER, .SAMPLED, .SAMPLE, .QUERY, .QUERYLOD:
		return verify_image(types, inst.op, info.typing, columns, operands, args)
	case .SLOT:
		if id, ok := operands[0].(Value_Id); ok {
			definition := inst_get(function, value_get(function, id).inst)
			return definition != nil && definition.op == .GLOBAL
		}
		return false
	case .PICK: return want == arg && (extra == 0 || want == extra)
	case .FREXP:
		return second != 0
	}
	return true
}

@(private)
check_type_rule :: proc(types: ^Type_Table, rule: Type_Rule, kinds: Op_Kinds, columns: [5]Type_Id, type: Type_Id) -> bool {
	of := columns[rule.column]
	switch rule.kind {
	case .None: return true
	case .Same: return type == of
	case .Splat: return splat_type(types, type, of)
	case .Lane: return is_scalar_type(types, type) && lane_type(types, type, of)
	case .Ranged:
		_, ok := type_get(types, type).(Domain)
		return ok
	case .Value, .Number, .Numeric, .Vector, .Square:
		if _, generic := type_get(types, type).(Generic_Param); generic { return true }
		kinds := rule.kinds if rule.kinds != .ANY else kinds
		shape, ok := scalar_shape(types, type)
		if !ok || !matches_kinds(types, type, kinds) { return false }
		info := scalar_info(shape.scalar)
		if rule.kind == .Number { return true }
		if rule.kind == .Square { return shape.columns > 1 && shape.columns == shape.rows && info.class == .Float && info.bits <= 32 }
		if shape.columns != 1 { return false }
		if rule.kind == .Vector { return shape.rows > 1 }
		if rule.kind == .Numeric { return info.bits == 32 || (info.class == .Float && info.bits == 16) }
		reference, _ := scalar_shape(types, of)
		lanes := rule.lanes
		if lanes < 0 { lanes = 0 if lanes == -2 && shape.rows == 1 else i8(reference.rows) }
		bits := rule.bits
		if bits < 0 { bits = i8(scalar_info(reference.scalar).bits) }
		return (lanes == 0 || shape.rows == u8(lanes)) && (bits == 0 || info.bits == u8(bits))
	}
	return false
}

@(private)
verify_operand_encoding :: proc(module: ^Module, function: ^Function, encoding: Op_Encoding, operands: []Operand) -> bool {
	for arg, index in operands {
		_, value := arg.(Value_Id)
		_, constant := arg.(Const_Id)
		_, literal := arg.(Literal_Operand)
		_, scope := arg.(Execution_Scope)
		_, order := arg.(Memory_Order)
		generic, has_type := arg.(Type_Id)
		ok := value || constant || (has_type && generic_value_type(&module.types, function, generic) != 0)
		#partial switch encoding {
		case .TYPED:
			if index == 0 { _, ok = arg.(Type_Id) }
		case .GLOBAL: _, ok = arg.(Global_Id)
		case .BARRIER:
			if index < 2 {
				ok = scope
			} else if index == 2 {
				ok = order
			} else {
				bits := u64(arg.(Literal_Operand)) if literal else ~u64(0)
				sem, has_sem := operands[2].(Memory_Order)
				ok = literal && (bits & ~MEMORY_SEMANTICS_CLASS_MASK) == 0 && !(has_sem && sem == .Relaxed && bits != 0)
			}
		case .FENCE:
			if index == 0 {
				ok = scope
			} else if index == 1 {
				ok = order
			} else {
				bits := u64(arg.(Literal_Operand)) if literal else ~u64(0)
				sem, has_sem := operands[1].(Memory_Order)
				ok = literal && (bits & ~MEMORY_SEMANTICS_CLASS_MASK) == 0 && !(has_sem && sem == .Relaxed && bits != 0)
			}
		case .LOAD, .STORE, .ATOMIC, .CMPXCHG:
			if index == len(operands)-2 { ok = scope }
			if index == len(operands)-1 { ok = order }
		case .POWER, .SHUFFLE, .BALLOTCOUNT, .QUADSWAP, .SCAN:
			if index > 0 { ok = literal }
		case .PICK:
			if index == 0 { _, ok = arg.(Op) }
		case .MASK2:
			if index == 2 { ok = literal }
		case .MASK3:
			if index == 3 { ok = literal }
		case .NONE:
			if index > 0 { ok = ok || literal }
		}
		if !ok { return false }
		if scope && arg.(Execution_Scope) == .Thread { return false }
		if order {
			semantics := arg.(Memory_Order)
			if encoding == .LOAD && (semantics == .Release || semantics == .Acquire_Release) { return false }
			if encoding == .STORE && (semantics == .Acquire || semantics == .Acquire_Release) { return false }
			if encoding == .FENCE && semantics == .Relaxed { return false }
		}
	}
	return true
}

@(private)
shape_fits :: proc(types: ^Type_Table, id: Type_Id, kinds: Op_Kinds, lanes, bits: u8) -> bool {
	shape, ok := scalar_shape(types, id)
	return ok && shape.rows == lanes && shape.columns == 1 && matches_kinds(types, id, kinds) &&
	       (bits == 0 || scalar_info(shape.scalar).bits == bits)
}

@(private)
lane_type :: proc(types: ^Type_Table, input, aggregate: Type_Id) -> bool {
	left, left_ok := scalar_shape(types, input)
	right, right_ok := scalar_shape(types, aggregate)
	return left_ok && right_ok && left.scalar == right.scalar
}

@(private)
splat_type :: proc(types: ^Type_Table, input, aggregate: Type_Id) -> bool {
	return input != 0 && (input == aggregate || (is_scalar_type(types, input) && lane_type(types, input, aggregate)))
}

@(private)
handle_bitcast :: proc(types: ^Type_Table, resource: Resource, type: Type_Id) -> bool {
	if resource.kind == .Sampled_Image { return shape_fits(types, type, .UINT, 4, 32) }
	return shape_fits(types, type, .UINT, 2, 32) || shape_fits(types, type, .UINT, 1, 64) || shape_fits(types, type, .UINT, 1, 32)
}

@(private)
aggregate_count :: proc(types: ^Type_Table, id: Type_Id) -> (u64, bool) {
	#partial switch data in type_get(types, id) {
	case Struct: return u64(len(data.fields)), true
	case Array: return data.count.(u64)
	case Matrix: return u64(data.columns), true
	case Vector: return u64(data.lanes), true
	}
	return 0, false
}

@(private)
aggregate_member_matches :: proc(types: ^Type_Table, aggregate, member: Type_Id, index: u64, literal: bool) -> bool {
	if member == 0 { return false }
	if count, sized := aggregate_count(types, aggregate); sized && literal && index >= count { return false }
	#partial switch data in type_get(types, aggregate) {
	case Struct: return literal && data.fields[index].type == member
	case Array: return data.element == member
	case Vector: return data.element == member
	case Matrix:
		vector, ok := type_get(types, member).(Vector)
		return ok && vector.element == data.element && vector.lanes == data.rows
	}
	return false
}

@(private)
literal_index :: proc(module: ^Module, operand: Operand) -> (u64, bool) {
	if index, ok := operand.(Literal_Operand); ok { return u64(index), true }
	if id, ok := operand.(Const_Id); ok {
		constant := const_get(&module.constants, id)
		literal, valid := constant.value.(Literal)
		if valid && len(literal.lanes) == 1 && shape_fits(&module.types, constant.type, .INT, 1, 0) {
			return literal.lanes[0], true
		}
	}
	return 0, false
}

@(private)
verify_image :: proc(types: ^Type_Table, op: Op, typing: Op_Typing, columns: [5]Type_Id, operands: []Operand, args: []Type_Id) -> bool {
	result, second, source, coords, third := columns[0], columns[1], columns[2], columns[3], columns[4]
	image, ok := type_get(types, source).(Resource)
	if !ok || image.kind == .Sampler { return false }
	coord_count := [Image_Dimension]u8{.D1 = 1, .D2 = 2, .D3 = 3, .Cube = 3, .Buffer = 1}
	lanes := coord_count[image.dimension] + u8(image.arrayed)
	#partial switch typing {
	case .LAYER, .SAMPLED:
		output, output_ok := type_get(types, result).(Resource)
		if !output_ok || output.dimension != image.dimension || output.texel != image.texel ||
		   output.multisampled != image.multisampled { return false }
		if typing == .LAYER {
			_, literal := operands[1].(Literal_Operand)
			return output.kind == image.kind && image.arrayed && !output.arrayed && (literal || shape_fits(types, coords, .INT, 1, 0))
		}
		sampler, sampler_ok := type_get(types, coords).(Resource)
		return sampler_ok && sampler.kind == .Sampler && image.kind == .Texture && output.kind == .Sampled_Image && output.arrayed == image.arrayed
	case .TEXEL, .IMGLOAD, .IMGSTORE:
		if !shape_fits(types, coords, .SINT, lanes, 32) { return false }
		extra := 3 if typing == .IMGSTORE else 2
		if len(operands) > extra {
			if !image.multisampled && (typing != .IMGLOAD || image.kind == .Image) { return false }
			if !shape_fits(types, args[extra], .INT, 1, 0) { return false }
		} else if image.multisampled { return false }
		if typing == .TEXEL {
			ref, ref_ok := type_get(types, result).(Ref)
			return ref_ok && ref.space == .Image && ref.target == image.texel && image.kind == .Image
		}
		texel := third if typing == .IMGSTORE else result
		if typing == .IMGSTORE && (image.kind != .Image || image.access == .Read) { return false }
		if typing == .IMGLOAD && image.access == .Write { return false }
		return shape_fits(types, texel, .ANY, 4, 0) && lane_type(types, texel, image.texel)
	case .QUERY:
		if op == .QUERYSAMPLES { return image.multisampled && shape_fits(types, result, .UINT, 1, 32) }
		if op == .QUERYLEVELS { return !image.multisampled && image.kind != .Image && shape_fits(types, result, .UINT, 1, 32) }
		if image.dimension == .Cube { lanes -= 1 }
		return shape_fits(types, result, .UINT, lanes, 32) && (coords == 0 || shape_fits(types, coords, .INT, 1, 32))
	case .SAMPLE, .QUERYLOD:
		if image.kind != .Sampled_Image || image.multisampled || !shape_fits(types, coords, .FLOAT, lanes, 32) { return false }
		if typing == .QUERYLOD { return !image.arrayed && second == result }
		compared := op == .SAMPLECMP || op == .SAMPLECMPLOD || op == .GATHERCMP ||
		            op == .SPARSESAMPLECMP || op == .SPARSESAMPLECMPLOD || op == .SPARSEGATHERCMP
		gather := op == .GATHER || op == .GATHERCMP || op == .SPARSEGATHER || op == .SPARSEGATHERCMP
		if (compared || gather) && image.dimension != .D2 { return false }
		if compared && (third != image.texel || !shape_fits(types, third, .FLOAT, 1, 32)) { return false }
		if gather && !compared {
			component, literal := operands[2].(Literal_Operand)
			if !literal || component > 3 { return false }
		}
		if !verify_sample_mask(types, image, op, gather, compared, operands, args) { return false }
		if second != 0 && !shape_fits(types, second, .BOOL, 1, 32) { return false }
		if compared && !gather { return result == image.texel }
		return shape_fits(types, result, .ANY, 4, 0) && lane_type(types, result, image.texel)
	}
	return false
}

@(private)
verify_sample_mask :: proc(types: ^Type_Table, image: Resource, op: Op, gather, compared: bool,
                           operands: []Operand, args: []Type_Id) -> bool {
	BIAS :: 0x01
	LEVEL :: 0x02
	GRAD :: 0x04
	OFFSET :: 0x08
	OFFSETS :: 0x20
	CLAMP :: 0x80
	mask_at := 3 if gather || compared else 2
	mask := u64(operands[mask_at].(Literal_Operand))
	allowed: u64 = BIAS | OFFSET | CLAMP
	explicit := op == .SAMPLELOD || op == .SAMPLECMPLOD || op == .SPARSESAMPLELOD || op == .SPARSESAMPLECMPLOD
	if gather { allowed = OFFSET | OFFSETS }
	if explicit { allowed = LEVEL | GRAD | OFFSET | CLAMP }
	if mask & ~allowed != 0 || mask & (OFFSET | OFFSETS) == (OFFSET | OFFSETS) { return false }
	lod := mask & (LEVEL | GRAD)
	if explicit && ((lod != LEVEL && lod != GRAD) || (mask & CLAMP != 0 && lod != GRAD)) { return false }
	counts := [Image_Dimension]u8{.D1 = 1, .D2 = 2, .D3 = 3, .Cube = 3, .Buffer = 1}
	lanes := counts[image.dimension]
	index := mask_at+1
	for flag in ([6]u64{BIAS, LEVEL, GRAD, OFFSET, OFFSETS, CLAMP}) {
		if mask & flag == 0 { continue }
		count := 2 if flag == GRAD else 1
		if index+count > len(args) { return false }
		if flag == OFFSET {
			if image.dimension == .Cube || image.dimension == .Buffer || !shape_fits(types, args[index], .SINT, lanes, 32) { return false }
			if _, constant := operands[index].(Const_Id); !constant { return false }
		} else if flag == OFFSETS {
			array, ok := type_get(types, args[index]).(Array)
			_, constant := operands[index].(Const_Id)
			if !ok || !constant || image.dimension != .D2 || array.count != Array_Count(u64(4)) ||
			   !shape_fits(types, array.element, .SINT, lanes, 32) { return false }
		} else {
			width := lanes if flag == GRAD else 1
			for type in args[index:][:count] {
				if !shape_fits(types, type, .FLOAT, width, 32) { return false }
			}
		}
		index += count
	}
	return index == len(args)
}
