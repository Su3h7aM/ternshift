package link

import "core:mem"
import "core:slice"
import "core:strings"
import "../ir"

@(private)
DEFAULT_INSTRUCTION_BUDGET :: 16_000_000
@(private)
MAX_SPECIALIZATION_DEPTH :: 512

@(private)
Instance :: struct {
	arguments: []ir.Generic_Arg,
	// Constant operands for the callee's `const` value parameters, in parameter
	// order (zero for a parameter that is not const or not known). Instantiation
	// is per distinct set of these, because they steer `const if`/`const for`.
	const_arguments: []ir.Const_Id,
	function: ir.Func_Id,
	active: bool,
}

@(private)
Specialized_Global_Key :: struct {
	global: ir.Global_Id,
	type: ir.Type_Id,
}

@(private)
Specializer :: struct {
	base: Remap,
	instances: [][dynamic]^Instance,
	specialized_globals: map[Specialized_Global_Key]ir.Global_Id,
	remaining, depth: int,
}

@(private)
Loop_Iteration :: struct {
	parent, next: ^Loop_Iteration,
	header, body, merge, continuation: ir.Block_Id,
	index: i128,
	induction: ir.Const_Id,
	descending: bool,
}

@(private)
Block_Key :: struct {source: ir.Block_Id, iteration: ^Loop_Iteration}

@(private)
Block_Clone :: struct {
	target: ir.Block_Id,
	reached: bool,
}

@(private)
Value_Key :: struct {source: ir.Value_Id, iteration: ^Loop_Iteration}

@(private)
Function_Clone :: struct {
	state: ^Specializer,
	remap: Remap,
	source, target: ^ir.Function,
	// Constants bound to the entry block's `const` parameters for this
	// instantiation, in parameter order. Other entries stay zero.
	entry_constants: []ir.Const_Id,
	work: [dynamic]Block_Key,
	blocks: map[Block_Key]Block_Clone,
	values: map[Value_Key]ir.Operand,
	known: map[ir.Value_Id]ir.Const_Id,
	predecessors: []int,
	const_merges: []bool,
}

// Links and specializes one entry from inputs. Output owns the resulting IR.
link_modules :: proc(inputs: []^ir.Module, options: Link_Options, output: ^ir.Module,
                     diagnostics: ^ir.Diagnostics, allocator := context.allocator) -> bool {
	linked: ir.Module
	if !resolve_modules(inputs, options, &linked, diagnostics, allocator) {
		output^ = {}
		return false
	}
	defer ir.module_destroy(&linked)
	return specialize_module(&linked, options, output, diagnostics, allocator)
}

// Specializes a resolved module with its bound features. Output must be
// uninitialized. On failure output is zeroed and diagnostics explain why.
specialize_module :: proc(input: ^ir.Module, options: Link_Options, output: ^ir.Module,
                          diagnostics: ^ir.Diagnostics, allocator := context.allocator) -> (ok: bool) {
	arena: mem.Dynamic_Arena
	mem.dynamic_arena_init(&arena, allocator, allocator)
	defer mem.dynamic_arena_destroy(&arena)
	scratch := mem.dynamic_arena_allocator(&arena)
	ir.module_init(output, input.id, allocator)
	defer if !ok { ir.module_destroy(output) }
	// Specialization may unroll const loops, so size the output tables
	// generously from the source to avoid repeated growth and rehashing.
	_ = reserve(&output.names, len(input.names))
	_ = reserve(&output.name_ids, len(input.names))
	_ = reserve(&output.spans, len(input.spans))
	_ = reserve(&output.types.items, len(input.types.items))
	_ = reserve(&output.types.keys, len(input.types.items))
	_ = reserve(&output.types.next, len(input.types.items))
	_ = reserve(&output.constants.items, len(input.constants.items))
	_ = reserve(&output.constants.buckets, len(input.constants.items))
	_ = reserve(&output.constants.next, len(input.constants.items))
	_ = reserve(&output.globals, len(input.globals))
	_ = reserve(&output.features, len(input.features))
	_ = reserve(&output.functions, len(input.functions) * 2 + 16)
	entry := select_entry(input, options.entry, diagnostics) or_return
	state := Specializer{
		base = remap_init(input, output, diagnostics, scratch),
		instances = make([][dynamic]^Instance, len(input.functions) + 1, scratch),
		remaining = DEFAULT_INSTRUCTION_BUDGET if options.budget == 0 else options.budget,
	}
	state.base.concrete = true
	state.base.globals = make([]ir.Global_Id, len(input.globals) + 1, scratch)
	if state.remaining < 0 {
		ir.diagnostic_add(diagnostics, .Error, {}, "instruction growth budget must be non-negative")
		return false
	}
	entry.function = instantiate(&state, entry.function, nil, nil, entry.span) or_return
	if !check_requirements(&state) { return false }
	entry.span = remap_span(&state.base, entry.span)
	if options.export_name != "" {
		entry.export_name = ir.name_intern(output, options.export_name)
	} else {
		entry.export_name = remap_name(&state.base, entry.export_name)
		if entry.export_name == 0 { entry.export_name = ir.function_get(output, entry.function).name }
	}
	for &dimension in entry.workgroup_size {
		if id, is_const := dimension.(ir.Const_Id); is_const {
			resolved := remap_constant(&state.base, id)
			value, valid := array_length(&state.base, resolved)
			if !valid || value == 0 || value > u64(max(u32)) {
				remap_error(&state.base, entry.span, "workgroup size expression must evaluate to a positive u32")
				return false
			}
			dimension = u32(value)
		}
		if id, present := dimension.(ir.Spec_Const_Id); present {
			if !retain_spec_constant(&state, id) { return false }
		}
	}
	for index := 0; index < len(output.constants.items); index += 1 {
		if id, present := output.constants.items[index].value.(ir.Spec_Const_Id); present {
			if !retain_spec_constant(&state, id) { return false }
		}
	}
	append(&output.entry_points, entry)
	if entry.export_name != 0 {
		append(&output.exports, ir.Export{entry.export_name, entry.function, entry.span})
	}
	if state.base.failed { return false }
	verification := output^
	verification.globals = make([dynamic]ir.Global, len(output.globals), scratch)
	copy(verification.globals[:], output.globals[:])
	for &global, index in verification.globals {
		#partial switch binding in global.binding {
		case ir.Storage_Binding:
			global.binding = ir.Storage_Binding{u32(index), ir.Descriptor_Binding(binding).binding}
		case ir.Constant_Binding:
			global.binding = ir.Constant_Binding{u32(index), ir.Descriptor_Binding(binding).binding}
		}
	}
	return ir.verify_module(&verification, diagnostics, .Specialized, allocator)
}

@(private)
check_requirements :: proc(state: ^Specializer) -> bool {
	remap := &state.base
	module := remap.source
	for requirement in module.requirements {
		if !ir.valid_requirement(module, requirement) {
			remap_error(remap, requirement.span, "invalid 'requires' clause")
			return false
		}
		name: ir.Name_Id
		switch target in requirement.target {
		case nil: return false
		case ir.Feature_Id:
			feature := module.features[int(target) - 1]
			if feature.default_value == 0 { continue }
			if enabled, boolean := boolean_literal(module, feature.default_value); boolean && !enabled { continue }
			name = feature.name
		case ir.Func_Id:
			if len(state.instances[target]) == 0 { continue }
			name = ir.function_get(module, target).name
		case ir.Global_Id:
			if remap.globals[target] == 0 { continue }
			name = module.globals[int(target)-1].name
		}
		satisfied, known := boolean_literal(remap.target, remap_constant(remap, requirement.condition))
		if !known || !satisfied {
			reason := "cannot evaluate" if !known else "unsatisfied"
			owner := strings.trim_prefix(ir.name_get(module, name), "::")
			ir.diagnostic_addf(remap.diagnostics, .Error, ir.span_get(module, requirement.span),
				"%s constraint on %s: requires %s", reason, owner, ir.name_get(module, requirement.clause))
			return false
		}
	}
	return true
}

@(private)
select_entry :: proc(input: ^ir.Module, name: string, diagnostics: ^ir.Diagnostics) -> (ir.Entry_Point, bool) {
	selected: ir.Entry_Point
	for entry in input.entry_points {
		function := ir.function_get(input, entry.function)
		if function == nil { continue }
		if name != "" && name != ir.name_get(input, entry.export_name) && name != ir.name_get(input, function.name) { continue }
		if selected.function != 0 {
			ir.diagnostic_addf(diagnostics, .Error, {}, "ambiguous entry point %q", name)
			return {}, false
		}
		selected = entry
	}
	if selected.function != 0 { return selected, true }
	ir.diagnostic_addf(diagnostics, .Error, {}, "entry point %q was not found", name)
	return {}, false
}

@(private)
retain_spec_constant :: proc(state: ^Specializer, id: ir.Spec_Const_Id) -> bool {
	for global, index in state.base.source.globals {
		if location, ok := global.binding.(ir.Spec_Const_Binding); ok && location.id == id {
			return specialize_global(state, ir.Global_Id(index+1)) != 0
		}
	}
	remap_error(&state.base, 0, "missing specialization constant declaration")
	return false
}

@(private)
type_uses_const_param :: proc(mod: ^ir.Module, id: ir.Type_Id) -> bool {
	#partial switch data in ir.type_get(&mod.types, id) {
	case ir.Generic_Param:
		_, is_const := const_param_position(data)
		return is_const
	case ir.Array:
		#partial switch count in data.count {
		case ir.Type_Id: return type_uses_const_param(mod, count)
		case ir.Expr_Id: return expr_uses_const_param(mod, count)
		}
		return type_uses_const_param(mod, data.element)
	case ir.Vector: return type_uses_const_param(mod, data.element)
	case ir.Matrix: return type_uses_const_param(mod, data.element)
	case ir.Ref: return type_uses_const_param(mod, data.target)
	case ir.Struct:
		for field in data.fields {
			if type_uses_const_param(mod, field.type) { return true }
		}
	}
	return false
}

@(private)
expr_uses_const_param :: proc(mod: ^ir.Module, id: ir.Expr_Id) -> bool {
	expr, ok := ir.feature_expr_get(&mod.constants, id)
	if !ok { return false }
	if expr.op == .Const_Param { return true }
	for operand in expr.operands {
		if operand == 0 { continue }
		if nested, is_expr := ir.const_get(&mod.constants, operand).value.(ir.Expr_Id); is_expr {
			if expr_uses_const_param(mod, nested) { return true }
		}
	}
	return false
}

@(private)
specialize_global :: proc(state: ^Specializer, id: ir.Global_Id, active: ^Remap = nil) -> ir.Global_Id {
	remap := &state.base
	global, ok := ir.global_get(remap.source, id)
	if !ok || (global.feature != 0 && !feature_enabled(remap, global.feature)) {
		remap_error(remap, global.span, "reference to an invalid or disabled global")
		return 0
	}
	if _, is_wg := global.binding.(ir.Workgroup_Binding); is_wg && active != nil && type_uses_const_param(remap.source, global.type) {
		resolved_type := remap_type(active, global.type)
		if resolved_type == 0 { return 0 }
		key := Specialized_Global_Key{id, resolved_type}
		if found, exists := state.specialized_globals[key]; exists { return found }
		if state.specialized_globals == nil {
			state.specialized_globals = make(map[Specialized_Global_Key]ir.Global_Id, remap.scratch)
		}
		global.name = remap_name(remap, global.name)
		global.span = remap_span(remap, global.span)
		global.type = resolved_type
		global.initializer = remap_constant(active, global.initializer)
		global.feature = 0
		result := ir.global_add(remap.target, global)
		state.specialized_globals[key] = result
		return result
	}
	if found := lookup(remap.globals, id); found != 0 { return found }
	global.name = remap_name(remap, global.name)
	global.span = remap_span(remap, global.span)
	global.type = remap_type(remap, global.type)
	global.initializer = remap_constant(remap, global.initializer)
	global.feature = 0
	result := ir.global_add(remap.target, global)
	remap.globals[id] = result
	return result
}

@(private)
instantiate :: proc(state: ^Specializer, id: ir.Func_Id, arguments: []ir.Generic_Arg,
                    const_arguments: []ir.Const_Id, span: ir.Span_Id) -> (ir.Func_Id, bool) {
	base := &state.base
	source := ir.function_get(base.source, id)
	if source == nil {
		remap_error(base, span, "invalid specialization target")
		return 0, false
	}
	// The resolved feature values are fixed for this cache's lifetime. The
	// constant value arguments are part of the key: two calls that pass
	// different constants to `const` parameters produce different bodies.
	for instance in state.instances[id] {
		if !slice.equal(instance.arguments, arguments) || !slice.equal(instance.const_arguments, const_arguments) { continue }
		if instance.active {
			ir.diagnostic_addf(base.diagnostics, .Error, ir.span_get(base.source, span),
				"specialization recursion cycle involving %q", ir.name_get(base.source, source.name))
			return 0, false
		}
		return instance.function, true
	}
	if state.depth == MAX_SPECIALIZATION_DEPTH {
		remap_error(base, span, "specialization recursion depth limit exceeded")
		return 0, false
	}
	state.depth += 1
	defer state.depth -= 1
	signature, ok := ir.type_get(&base.source.types, source.signature).(ir.Signature)
	if !ok || len(signature.generics) != len(arguments) {
		remap_error(base, span, "specialization arguments do not match the callee signature")
		return 0, false
	}
	if len(const_arguments) != 0 && len(const_arguments) != len(signature.params) + len(signature.contexts) {
		remap_error(base, span, "specialization arguments do not match the callee signature")
		return 0, false
	}
	remap := remap_init(base.source, base.target, base.diagnostics, base.scratch)
	remap.concrete = true
	remap.bindings = make(map[ir.Type_Id]ir.Generic_Arg, base.scratch)
	for param, index in signature.generics { remap.bindings[param] = arguments[index] }
	for id, index in signature.generics {
		param, valid := ir.type_get(&base.source.types, id).(ir.Generic_Param)
		if !valid || !valid_generic_argument(&remap, param, arguments[index]) {
			remap_error(base, span, "invalid specialization argument for generic parameter")
			return 0, false
		}
	}
	// Constants bound to `const` value parameters arrive as target-module
	// constants. Hand them to the remap so an array count (or vector/matrix
	// lane) named by such a parameter resolves to its concrete length when
	// the signature and body types are remapped below.
	if len(const_arguments) != 0 {
		remap.const_arguments = slice.clone(const_arguments, base.scratch)
	}
	target_signature := remap_type(&remap, source.signature)
	if remap.failed { return 0, false }
	function := ir.function_add(base.target, remap_name(&remap, source.name), target_signature, .Specialized)
	target := ir.function_get(base.target, function)
	target.definition, target.primitive = source.definition, source.primitive
	target.math, target.span = source.math, remap_span(&remap, source.span)
	instance := new(Instance, base.scratch)
	instance^ = {slice.clone(arguments, base.scratch), slice.clone(const_arguments, base.scratch), function, true}
	instances := &state.instances[id]
	instances.allocator = base.scratch
	append(instances, instance)
	if source.definition == .Body && !specialize_body(state, remap, source, target, const_arguments) { return 0, false }
	instance.active = false
	return function, true
}

@(private)
valid_generic_argument :: proc(remap: ^Remap, param: ir.Generic_Param, argument: ir.Generic_Arg) -> bool {
	switch constraint in param.constraint {
	case nil: return false
	case ir.Bound:
		type, ok := argument.(ir.Type_Id)
		return ok && satisfies_bound(&remap.target.types, type, constraint)
	case ir.Type_Id:
		id, ok := argument.(ir.Const_Id)
		value := ir.const_get(&remap.target.constants, id)
		_, literal := value.value.(ir.Literal)
		return ok && literal && value.type == remap_type(remap, constraint)
	}
	return false
}

@(private)
satisfies_bound :: proc(types: ^ir.Type_Table, id: ir.Type_Id, bound: ir.Bound) -> bool {
	type := ir.type_get(types, id)
	#partial switch _ in type {
	case nil, ir.Void, ir.Poison, ir.Signature, ir.Generic_Param: return false
	}
	if bound == .Any { return true }
	if bound >= .Readable {
		ref, ok := type.(ir.Ref)
		if !ok { return false }
		#partial switch bound {
		case .Readable: return ref.access != .Write
		case .Writable: return ref.access != .Read
		case .Atomic:
			_, vector := ir.type_get(types, ref.target).(ir.Vector)
			return !vector && ref.access == .Read_Write &&
			       (ref.space == .Storage || ref.space == .Workgroup || ref.space == .Image) &&
			       satisfies_bound(types, ref.target, .Numeric)
		case: return false
		}
	}
	form: int = 1
	if vector, ok := type.(ir.Vector); ok {
		form, type = 2, ir.type_get(types, vector.element)
	}
	for {
		#partial switch shape in type {
		case ir.Enum: type = ir.type_get(types, shape.base)
		case ir.Domain: type = ir.type_get(types, shape.underlying)
		case: break
		}
		if _, enumeration := type.(ir.Enum); enumeration { continue }
		if _, domain := type.(ir.Domain); !domain { break }
	}
	scalar, ok := type.(ir.Scalar)
	if !ok { return false }
	masks := [6]bit_set[ir.Scalar_Class; u8]{{.Sint, .Uint, .Float}, {.Sint, .Uint}, {.Sint}, {.Uint}, {.Float}, {.Bool}}
	index := int(bound) - 1
	return (index / len(masks) + 1) & form != 0 && ir.scalar_info(scalar).class in masks[index % len(masks)]
}

@(private)
specialize_body :: proc(state: ^Specializer, remap: Remap, source, target: ^ir.Function,
                        const_arguments: []ir.Const_Id = nil) -> bool {
	scratch := remap.scratch
	_ = reserve(&target.blocks, len(source.blocks))
	_ = reserve(&target.values, len(source.values))
	_ = reserve(&target.instructions, len(source.instructions))
	_ = reserve(&target.operands, len(source.operands))
	work := make([dynamic]Block_Key, 0, len(source.blocks), scratch)
	blocks := make(map[Block_Key]Block_Clone, scratch)
	_ = reserve(&blocks, len(source.blocks) + 1)
	values := make(map[Value_Key]ir.Operand, scratch)
	_ = reserve(&values, len(source.values) + 1)
	known := make(map[ir.Value_Id]ir.Const_Id, scratch)
	_ = reserve(&known, len(source.values) + 1)
	clone := Function_Clone{
		state = state, remap = remap, source = source, target = target,
		entry_constants = const_arguments,
		work = work,
		blocks = blocks,
		values = values,
		known = known,
		predecessors = make([]int, len(source.blocks)+1, scratch),
		const_merges = make([]bool, len(source.blocks)+1, scratch),
	}
	for block in source.blocks {
		for edge in block.edges {
			if ir.block_get(source, edge.target) == nil {
				remap_error(&clone.remap, block.span, "invalid target in source control flow")
				return false
			}
			clone.predecessors[edge.target] += 1
		}
		if block.region.kind == .Const_If && ir.block_get(source, block.region.merge) != nil {
			clone.const_merges[block.region.merge] = true
		}
	}
	reach_block(&clone, {source.entry, nil})
	if !prescan_call_results(&clone) { return false }
	for index := 0; index < len(clone.work); index += 1 {
		if !specialize_block(&clone, clone.work[index]) { return false }
	}
	for block, index in target.blocks {
		if block.terminator != 0 { continue }
		if !finish_unreachable_block(&clone, ir.Block_Id(index+1)) { return false }
	}
	return !clone.remap.failed
}

@(private)
ensure_block :: proc(clone: ^Function_Clone, key: Block_Key) -> Block_Clone {
	if block, found := clone.blocks[key]; found { return block }
	source := ir.block_get(clone.source, key.source)
	if source == nil {
		remap_error(&clone.remap, 0, "invalid source block during specialization")
		return {}
	}
	builder := ir.builder_init(clone.target)
	builder.span = remap_span(&clone.remap, source.span)
	id := ir.builder_block(&builder, remap_name(&clone.remap, source.name))
	ir.builder_position(&builder, id)
	for param, index in source.params {
		builder.span = remap_span(&clone.remap, param.span)
		type := remap_type(&clone.remap, param.type)
		value := ir.builder_param(&builder, type, param.uniformity)
		clone.values[{param.value, key.iteration}] = value
		if index == 0 && key.iteration != nil && key.source == key.iteration.body {
			clone.values[{param.value, key.iteration}] = key.iteration.induction
		}
		// Entry-block parameters carry the constants the caller bound to the
		// callee's `const` parameters, so folding sees them from the start.
		if key.iteration == nil && key.source == clone.source.entry && index < len(clone.entry_constants) &&
		   clone.entry_constants[index] != 0 {
			clone.known[value] = clone.entry_constants[index]
		}
	}
	block := Block_Clone{target = id}
	clone.blocks[key] = block
	return block
}

@(private)
reach_block :: proc(clone: ^Function_Clone, key: Block_Key) -> ir.Block_Id {
	block := ensure_block(clone, key)
	if block.target != 0 && !block.reached {
		block.reached = true
		clone.blocks[key] = block
		append(&clone.work, key)
	}
	return block.target
}

@(private)
charge_instruction :: proc(clone: ^Function_Clone, span: ir.Span_Id) -> bool {
	if clone.state.remaining == 0 {
		remap_error(&clone.remap, span, "specialization instruction growth budget exceeded")
		return false
	}
	clone.state.remaining -= 1
	return true
}

@(private)
finish_unreachable_block :: proc(clone: ^Function_Clone, id: ir.Block_Id) -> bool {
	builder := ir.builder_init(clone.target)
	ir.builder_position(&builder, id)
	signature := ir.type_get(&clone.remap.target.types, clone.target.signature).(ir.Signature)
	if _, is_void := ir.type_get(&clone.remap.target.types, signature.result).(ir.Void); is_void {
		return charge_instruction(clone, clone.source.span) && ir.builder_terminate(&builder, .RETURN) != 0
	}
	if !charge_instruction(clone, clone.source.span) || !charge_instruction(clone, clone.source.span) { return false }
	undef := ir.builder_emit(&builder, .UNDEF, signature.result)
	return ir.builder_terminate(&builder, .RETURN, {ir.inst_get(clone.target, undef).result}) != 0
}

@(private)
specialize_block :: proc(clone: ^Function_Clone, key: Block_Key) -> bool {
	source := ir.block_get(clone.source, key.source)
	builder := ir.builder_init(clone.target)
	ir.builder_position(&builder, clone.blocks[key].target)
	for id in source.instructions {
		inst := ir.inst_get(clone.source, id)
		if inst == nil { continue }
		builder.math, builder.math_policy = inst.math, inst.math_policy
		builder.span = remap_span(&clone.remap, inst.span)
		operands, valid := ir.inst_operands(clone.source, inst^)
		if !valid {
			remap_error(&clone.remap, inst.span, "invalid instruction operand range during specialization")
			return false
		}
		args := make([]ir.Operand, len(operands), clone.remap.scratch)
		for operand, index in operands { args[index] = specialize_operand(clone, key, operand, inst.span) }
		if clone.remap.failed { return false }
		if id == source.terminator {
			return specialize_terminator(clone, &builder, key, source, inst^, args)
		}
		if !specialize_instruction(clone, &builder, key, inst^, args) { return false }
	}
	remap_error(&clone.remap, source.span, "specialized block has no terminator")
	return false
}

@(private)
specialize_operand :: proc(clone: ^Function_Clone, key: Block_Key, operand: ir.Operand, span: ir.Span_Id) -> ir.Operand {
	#partial switch id in operand {
	case ir.Value_Id:
		for iteration := key.iteration; ; iteration = iteration.parent {
			if value, ok := clone.values[{id, iteration}]; ok { return value }
			if iteration == nil { break }
		}
		remap_error(&clone.remap, span, "source value is unavailable in the specialized block")
		return nil
	case ir.Const_Id: return remap_constant(&clone.remap, id)
	case ir.Type_Id:
		if constant, bound := clone.remap.bindings[id].(ir.Const_Id); bound { return constant }
		return remap_type(&clone.remap, id)
	case ir.Global_Id:
		result := specialize_global(clone.state, id, &clone.remap)
		if result == 0 { clone.remap.failed = true }
		return result
	}
	return operand
}

@(private)
compile_time_constant :: proc(clone: ^Function_Clone, operand: ir.Operand) -> ir.Const_Id {
	#partial switch value in operand {
	case ir.Const_Id: return value
	case ir.Value_Id: return clone.known[value]
	}
	return 0
}

// const_call_arguments resolves a call's value operands to the constants
// bound to the callee's `const` parameters (scope .Const in the signature,
// or a parameter whose entry-block uniformity is .Const). The result aligns
// with the callee's params followed by its contexts; entries for parameters
// that are not const, or whose argument is not a known constant, stay zero.
// A nil result means plain instantiation: no state has to key on constants.
@(private)
const_call_arguments :: proc(clone: ^Function_Clone, callee: ^ir.Function, operands: []ir.Operand) -> []ir.Const_Id {
	if callee == nil { return nil }
	signature, ok := ir.type_get(&clone.remap.source.types, callee.signature).(ir.Signature)
	if !ok { return nil }
	checked := len(signature.params) + len(signature.contexts)
	if checked == 0 || len(operands) != checked { return nil }
	entry_block := ir.block_get(callee, callee.entry)
	arguments := make([]ir.Const_Id, checked, clone.remap.scratch)
	bound := false
	for index in 0 ..< checked {
		is_const := index < len(signature.params) && index in signature.const_params
		if !is_const && entry_block != nil && index < len(entry_block.params) {
			is_const = entry_block.params[index].uniformity == .Const
		}
		if !is_const { continue }
		if constant := compile_time_constant(clone, operands[index]); constant != 0 {
			arguments[index] = constant
			bound = true
		}
	}
	if !bound { return nil }
	return arguments
}

// call_result_types reads the result types of a specialized call from the
// callee's target signature. The source result type may name an array count
// or a vector lane by the callee's own `const` parameter, which only the
// callee's instantiation can resolve; remapping it in the caller's context
// resolves that count against the caller's arguments instead.
@(private)
call_result_types :: proc(state: ^Specializer, id: ir.Func_Id) -> (ir.Type_Id, ir.Type_Id) {
	function := ir.function_get(state.base.target, id)
	if function == nil { return 0, 0 }
	signature, ok := ir.type_get(&state.base.target.types, function.signature).(ir.Signature)
	if !ok { return 0, 0 }
	return signature.result, signature.second
}

// record_call_result stores the instantiated callee's result type under the
// call's source result type, so other remaps of that type in this function
// (the result variable's ALLOCA, typed operands) yield the concrete type.
@(private)
record_call_result :: proc(clone: ^Function_Clone, source_type: ir.Type_Id, id: ir.Func_Id) {
	if source_type == 0 { return }
	result, _ := call_result_types(clone.state, id)
	if result == 0 { return }
	if clone.remap.result_types == nil { clone.remap.result_types = make(map[ir.Type_Id]ir.Type_Id, clone.remap.scratch) }
	// Calls to one callee with different `const` arguments give different
	// result types under one source type; the first recording wins for other
	// remaps in this function (each call itself still takes its type from
	// its own callee signature).
	if _, recorded := clone.remap.result_types[source_type]; !recorded { clone.remap.result_types[source_type] = result }
}

// type_mentions_const_param reports whether a source type names a `const`
// parameter Generic_Param as an array count or a vector/matrix lane.
@(private)
type_mentions_const_param :: proc(module: ^ir.Module, id: ir.Type_Id, seen: []bool) -> bool {
	if id == 0 || int(id)-1 >= len(seen) || seen[id-1] { return false }
	seen[id-1] = true
	#partial switch shape in ir.type_get(&module.types, id) {
	case ir.Array:
		if count, is_param := shape.count.(ir.Type_Id); is_param {
			if _, is_const := const_param_position_from(module, count); is_const { return true }
		}
		return type_mentions_const_param(module, shape.element, seen)
	case ir.Generic_Vector:
		if _, is_const := const_param_position_from(module, shape.lanes); is_const { return true }
		return type_mentions_const_param(module, shape.element, seen)
	case ir.Generic_Matrix:
		for dimension in ([2]ir.Generic_Count{shape.columns, shape.rows}) {
			if param, is_param := dimension.(ir.Type_Id); is_param {
				if _, is_const := const_param_position_from(module, param); is_const { return true }
			}
		}
		return type_mentions_const_param(module, shape.element, seen)
	case ir.Ref: return type_mentions_const_param(module, shape.target, seen)
	case ir.Vector: return type_mentions_const_param(module, shape.element, seen)
	case ir.Matrix: return type_mentions_const_param(module, shape.element, seen)
	case ir.Struct:
		for field in shape.fields { if type_mentions_const_param(module, field.type, seen) { return true } }
	}
	return false
}

@(private)
const_param_position_from :: proc(module: ^ir.Module, id: ir.Type_Id) -> (int, bool) {
	param, ok := ir.type_get(&module.types, id).(ir.Generic_Param)
	if !ok { return 0, false }
	return const_param_position(param)
}

// prescan_call_results instantiates, ahead of block copying, every reachable
// call whose result type names a callee `const` parameter (see
// record_call_result). Bento hoists result variables' ALLOCAs into the entry
// block, which is copied before the call block, so the concrete result type
// must be known by then. Operands that are not yet available (values defined
// in uncopied blocks) leave the matching const argument unbound, which only
// matters when the count depends on it.
@(private)
prescan_call_results :: proc(clone: ^Function_Clone) -> bool {
	source := clone.source
	reachable := make([]bool, len(source.blocks)+1, clone.remap.scratch)
	work := make([dynamic]ir.Block_Id, clone.remap.scratch)
	append(&work, source.entry)
	for len(work) != 0 {
		block_id := pop(&work)
		if block_id == 0 || int(block_id) > len(source.blocks) || reachable[block_id] { continue }
		reachable[block_id] = true
		if block := ir.block_get(source, block_id); block != nil {
			for edge in block.edges { append(&work, edge.target) }
		}
	}
	for block, block_index in source.blocks {
		if !reachable[block_index+1] { continue }
		for id in block.instructions {
			inst := ir.inst_get(source, id)
			if inst == nil || inst.tombstone || inst.type == 0 { continue }
			if inst.op != .CALL && inst.op != .CALL_CONST { continue }
			seen := make([]bool, len(clone.remap.source.types.items), clone.remap.scratch)
			if !type_mentions_const_param(clone.remap.source, inst.type, seen) { continue }
			operands, valid := ir.inst_operands(source, inst^)
			if !valid { continue }
			callee: ir.Func_Id
			value_operands := operands
			bindings: []ir.Generic_Arg
			if inst.op == .CALL_CONST {
				template, has_template := inst.template.?
				if !has_template { continue }
				callee = template.callee
				bindings = make([]ir.Generic_Arg, len(template.arguments), clone.remap.scratch)
				for arg, index in template.arguments { bindings[index] = remap_argument(&clone.remap, arg) }
			} else {
				if len(operands) == 0 { continue }
				callee, _ = operands[0].(ir.Func_Id)
				value_operands = operands[1:]
			}
			if clone.remap.failed { return false }
			callee_fn := ir.function_get(clone.remap.source, callee)
			if callee_fn == nil || callee_fn.intrinsic != .None { continue }
			specialized := make([]ir.Operand, len(value_operands), clone.remap.scratch)
			for operand, index in value_operands {
				#partial switch value in operand {
				case ir.Const_Id: specialized[index] = remap_constant(&clone.remap, value)
				case ir.Value_Id:
					if mapped, ok := clone.values[{value, nil}]; ok { specialized[index] = mapped }
				}
			}
			if clone.remap.failed { return false }
			constants := const_call_arguments(clone, callee_fn, specialized)
			target, ok := instantiate(clone.state, callee, bindings, constants, inst.span)
			if !ok { return false }
			record_call_result(clone, inst.type, target)
		}
	}
	return !clone.remap.failed
}

@(private)
specialize_instruction :: proc(clone: ^Function_Clone, builder: ^ir.Builder, key: Block_Key,
                               inst: ir.Inst, operands: []ir.Operand) -> bool {
	op, args := inst.op, operands
	// A call's result type comes from the instantiated callee (see
	// call_result_types), so it is not remapped in this caller's context.
	type, secondary: ir.Type_Id
	if op != .CALL && op != .CALL_CONST {
		type = remap_type(&clone.remap, inst.type)
		secondary = remap_type(&clone.remap, inst.secondary_type)
	}
	#partial switch op {
	case .CALL_CONST:
		template, ok := inst.template.?
		if !ok {
			remap_error(&clone.remap, inst.span, "template call is missing specialization arguments")
			return false
		}
		bindings := make([]ir.Generic_Arg, len(template.arguments), clone.remap.scratch)
		for arg, index in template.arguments { bindings[index] = remap_argument(&clone.remap, arg) }
		if clone.remap.failed { return false }
		callee := ir.function_get(clone.remap.source, template.callee)
		if callee != nil && callee.intrinsic != .None {
			type = remap_type(&clone.remap, inst.type)
			value := specialize_intrinsic(clone, callee.intrinsic, bindings, type)
			if value == 0 {
				remap_error(&clone.remap, inst.span, "could not evaluate type intrinsic")
				return false
			}
			clone.values[{inst.result, key.iteration}] = value
			return true
		}
		constants := const_call_arguments(clone, callee, operands)
		id := instantiate(clone.state, template.callee, bindings, constants, inst.span) or_return
		if inst.type != 0 { record_call_result(clone, inst.type, id); type, secondary = call_result_types(clone.state, id) }
		args = make([]ir.Operand, len(operands)+1, clone.remap.scratch)
		args[0] = id
		copy(args[1:], operands)
		op = .CALL
	case .CALL:
		callee: ir.Func_Id
		if len(args) > 0 { callee, _ = args[0].(ir.Func_Id) }
		callee_function := ir.function_get(clone.remap.source, callee)
		constants: []ir.Const_Id
		if callee_function != nil && callee_function.definition == .Body {
			constants = const_call_arguments(clone, callee_function, args[1:])
		}
		id := instantiate(clone.state, callee, nil, constants, inst.span) or_return
		if inst.type != 0 { record_call_result(clone, inst.type, id); type, secondary = call_result_types(clone.state, id) }
		args[0] = id
	case .IV_CONST:
		if key.iteration == nil || key.iteration.induction == 0 {
			remap_error(&clone.remap, inst.span, "induction value is outside a constant loop")
			return false
		}
		clone.values[{inst.result, key.iteration}] = key.iteration.induction
		return true
	case .PICK_CONST:
		if len(args) > 0 { op, _ = args[0].(ir.Op) }
		if op == .NOP || op > max(ir.Op) || ir.op_is_terminator(op) || ir.op_info(op).phase == .CONST {
			remap_error(&clone.remap, inst.span, "constant opcode selection requires a concrete opcode")
			return false
		}
		args = args[1:]
	}
	if clone.remap.failed || !charge_instruction(clone, inst.span) { return false }
	id := ir.builder_emit(builder, op, type, args, secondary)
	built := ir.inst_get(clone.target, id)
	if built == nil {
		remap_error(&clone.remap, inst.span, "could not emit specialized instruction")
		return false
	}
	if inst.result != 0 {
		clone.values[{inst.result, key.iteration}] = built.result
		if known := evaluate_instruction(clone, op, type, args); known != 0 { clone.known[built.result] = known }
	}
	if inst.secondary_result != 0 { clone.values[{inst.secondary_result, key.iteration}] = built.secondary_result }
	return true
}

@(private)
specialize_intrinsic :: proc(clone: ^Function_Clone, intrinsic: ir.Intrinsic, args: []ir.Generic_Arg,
                              result: ir.Type_Id) -> ir.Const_Id {
	if len(args) != 1 { return 0 }
	type, ok := args[0].(ir.Type_Id)
	if !ok { return 0 }
	module := clone.remap.target
	value: u64
	switch intrinsic {
	case .None: return 0
	case .Size_Of, .Align_Of:
		layout, error := ir.type_layout(&module.types, type, .None)
		if error != .None || layout.runtime_sized { return 0 }
		value = layout.size if intrinsic == .Size_Of else layout.alignment
	case .Count_Of:
		#partial switch shape in ir.type_get(&module.types, type) {
		case ir.Array: value, ok = shape.count.(u64)
		case ir.Vector: value = u64(shape.lanes)
		case ir.Matrix: value = u64(shape.columns)
		case ir.Struct: value = u64(len(shape.fields))
		case ir.Enum: value = u64(len(shape.members))
		case ir.Domain: value = shape.count
		case: ok = false
		}
		if !ok { return 0 }
	}
	return intern_lane(module, result, value)
}

@(private)
loop_number :: proc(module: ^ir.Module, constant: ir.Const_Id) -> (value: i128, type: ir.Type_Id, ok: bool) {
	type = ir.const_get(&module.constants, constant).type
	scalar, valid := ir.type_get(&module.types, type).(ir.Scalar)
	lane, literal := literal_lane(module, constant)
	if !valid || !literal { return }
	info := ir.scalar_info(scalar)
	switch info.class {
	case .Bool, .Float: return
	case .Sint: return i128(signed_lane(lane, info.bits)), type, true
	case .Uint: return i128(lane), type, true
	}
	return
}

@(private)
edge_iteration :: proc(iteration: ^Loop_Iteration, target: ir.Block_Id) -> ^Loop_Iteration {
	result := iteration
	for current := iteration; current != nil; current = current.parent {
		if current.merge == target { result = current.parent }
	}
	return result
}

@(private)
specialize_edge :: proc(clone: ^Function_Clone, origin, destination: Block_Key, edge: ir.Edge,
                        span: ir.Span_Id, induction: ir.Const_Id = 0) -> ir.Edge {
	target := reach_block(clone, destination)
	args := make([]ir.Operand, len(edge.arguments), clone.remap.scratch)
	for operand, index in edge.arguments {
		if index == 0 && induction != 0 { args[index] = induction } else {
			args[index] = specialize_operand(clone, origin, operand, span)
		}
	}
	if target != 0 && clone.predecessors[destination.source] == 1 {
		block := ir.block_get(clone.target, target)
		for param, index in block.params[:min(len(block.params), len(args))] {
			if known := compile_time_constant(clone, args[index]); known != 0 { clone.known[param.value] = known }
		}
	}
	return {target, args}
}

@(private)
specialize_terminator :: proc(clone: ^Function_Clone, builder: ^ir.Builder, key: Block_Key,
                              source: ^ir.Block, inst: ir.Inst, operands: []ir.Operand) -> bool {
	if !charge_instruction(clone, inst.span) { return false }
	op, args := inst.op, operands
	edges := make([]ir.Edge, len(source.edges), clone.remap.scratch)
	region := source.region
	#partial switch op {
	case .IF_CONST:
		if len(args) != 1 || len(edges) != 2 { break }
		condition, known := boolean_literal(clone.remap.target, compile_time_constant(clone, args[0]))
		if !known {
			remap_error(&clone.remap, inst.span, "const if requires a concrete boolean condition")
			return false
		}
		edge := source.edges[0 if condition else 1]
		target := Block_Key{edge.target, edge_iteration(key.iteration, edge.target)}
		edges[0] = specialize_edge(clone, key, target, edge, inst.span)
		op, args, edges, region = .BR, nil, edges[:1], {}
	case .LOOP_CONST:
		if len(args) != 3 || len(edges) != 2 { break }
		module := clone.remap.target
		lower, type, lower_ok := loop_number(module, compile_time_constant(clone, args[0]))
		upper, upper_type, upper_ok := loop_number(module, compile_time_constant(clone, args[1]))
		step, step_type, step_ok := loop_number(module, compile_time_constant(clone, args[2]))
		if !lower_ok || !upper_ok || !step_ok || type != upper_type || type != step_type || step == 0 {
			remap_error(&clone.remap, inst.span, "const for requires matching concrete integer bounds and a nonzero step")
			return false
		}
		descending := .Descending in region.loop_flags
		inclusive := .Inclusive in region.loop_flags
		delta := -step if descending else step
		iteration := key.iteration
		if iteration == nil || iteration.header != key.source {
			iteration = new(Loop_Iteration, clone.remap.scratch)
			iteration^ = {key.iteration, nil, key.source, source.edges[0].target, region.merge,
				region.continue_block, lower, 0, descending}
		}
		keep_going := false
		if delta > 0 {
			keep_going = iteration.index <= upper if inclusive else iteration.index < upper
		} else {
			keep_going = iteration.index >= upper if inclusive else iteration.index > upper
		}
		if keep_going {
			scalar := ir.type_get(&module.types, type).(ir.Scalar)
			iteration.induction = intern_lane(module, type, u64(iteration.index) & lane_mask(ir.scalar_info(scalar).bits))
			edge := source.edges[0]
			edges[0] = specialize_edge(clone, key, {edge.target, iteration}, edge, inst.span, iteration.induction)
		} else {
			edge := source.edges[1]
			edges[0] = specialize_edge(clone, key, {edge.target, iteration.parent}, edge, inst.span)
		}
		op, args, edges, region = .BR, nil, edges[:1], {}
	case .LATCH_CONST:
		if len(args) != 2 || len(edges) != 1 { break }
		edge := source.edges[0]
		iteration := key.iteration
		if iteration == nil || edge.target != iteration.header {
			remap_error(&clone.remap, inst.span, "const loop latch targets the wrong loop")
			return false
		}
		step, type, known := loop_number(clone.remap.target, compile_time_constant(clone, args[1]))
		if !known || step == 0 || type != ir.const_get(&clone.remap.target.constants, iteration.induction).type {
			remap_error(&clone.remap, inst.span, "const loop latch requires a matching concrete nonzero step")
			return false
		}
		effective_step := -step if iteration.descending else step
		if iteration.next == nil {
			iteration.next = new(Loop_Iteration, clone.remap.scratch)
			iteration.next^ = iteration^
			iteration.next.index, iteration.next.induction, iteration.next.next = iteration.index + effective_step, 0, nil
		}
		edges[0] = specialize_edge(clone, key, {edge.target, iteration.next}, edge, inst.span)
		op, args = .BR, nil
	case:
		for edge, index in source.edges {
			edges[index] = specialize_edge(clone, key, {edge.target, edge_iteration(key.iteration, edge.target)}, edge, inst.span)
		}
		if len(source.edges) == 1 {
			target := source.edges[0].target
			if (op == .YIELD && clone.const_merges[target]) ||
			   (key.iteration != nil &&
			    ((op == .BREAK && target == key.iteration.merge) ||
			     (op == .CONTINUE && target == key.iteration.continuation))) { op = .BR }
		}
		if region.merge != 0 {
			region.merge = ensure_block(clone, {region.merge, key.iteration}).target
		}
		if region.continue_block != 0 {
			region.continue_block = ensure_block(clone, {region.continue_block, key.iteration}).target
		}
	}
	if clone.remap.failed { return false }
	if op == .IF_CONST || op == .LOOP_CONST || op == .LATCH_CONST ||
	   ir.builder_terminate(builder, op, args, edges, region) == 0 {
		remap_error(&clone.remap, inst.span, "invalid terminator during specialization")
		return false
	}
	return true
}

@(private)
evaluate_instruction :: proc(clone: ^Function_Clone, op: ir.Op, type: ir.Type_Id, args: []ir.Operand) -> ir.Const_Id {
	module := clone.remap.target
	if op == .SELECT && len(args) == 3 {
		condition, known := boolean_literal(module, compile_time_constant(clone, args[0]))
		if known { return compile_time_constant(clone, args[1 if condition else 2]) }
	}
	if op == .EXTRACT && len(args) == 2 {
		return evaluate_extract(clone, type, args)
	}
	// Typed encodings lead with the compared/converted type. Comparisons are
	// three-operand (`type, left, right`), conversions and bitcasts are two
	// (`type, value`); the result type is the constant's own type.
	values := args
	if ir.op_info(op).encoding == .TYPED && len(args) > 0 {
		values = args[1:]
	}
	#partial switch op {
	case .CONVERT, .BITCAST:
		if len(values) != 1 { return 0 }
		constant := compile_time_constant(clone, values[0])
		lane, known := literal_lane(module, constant)
		if !known { return 0 }
		return evaluate_cast(module, op, ir.const_get(&module.constants, constant).type, type, lane)
	}
	if len(values) == 0 || len(values) > 2 { return 0 }
	constant := compile_time_constant(clone, values[0])
	left, known := literal_lane(module, constant)
	if !known { return 0 }
	input := ir.const_get(&module.constants, constant).type
	scalar, scalar_ok := ir.type_get(&module.types, input).(ir.Scalar)
	if !scalar_ok {
		// Enum and domain constants compare by their underlying lane.
		scalar, scalar_ok = underlying_scalar(module, input)
		if !scalar_ok { return 0 }
	}
	bits := ir.scalar_info(scalar).bits
	right: u64
	if len(values) == 2 {
		right, known = literal_lane(module, compile_time_constant(clone, values[1]))
		if !known { return 0 }
	}
	signed_left, signed_right := signed_lane(left, bits), signed_lane(right, bits)
	lane: u64
	#partial switch op {
	case .IADD: lane = (left + right) & lane_mask(bits)
	case .ISUB: lane = (left - right) & lane_mask(bits)
	case .IMUL: lane = (left * right) & lane_mask(bits)
	case .INEG: lane = (0 - left) & lane_mask(bits)
	case .IEQ: lane = u64(left == right)
	case .BEQ: lane = u64((left != 0) == (right != 0))
	case .INE: lane = u64(left != right)
	case .BNE: lane = u64((left != 0) != (right != 0))
	case .ILT: lane = u64(signed_left < signed_right)
	case .ILEQ: lane = u64(signed_left <= signed_right)
	case .IGT: lane = u64(signed_left > signed_right)
	case .IGEQ: lane = u64(signed_left >= signed_right)
	case .ULT: lane = u64(left < right)
	case .ULEQ: lane = u64(left <= right)
	case .UGT: lane = u64(left > right)
	case .UGEQ: lane = u64(left >= right)
	case .BAND: lane = (left & right) & lane_mask(bits)
	case .BOR: lane = (left | right) & lane_mask(bits)
	case .BXOR: lane = (left ~ right) & lane_mask(bits)
	case .BNOT: lane = (~left) & lane_mask(bits)
	case .ISHL:
		if right >= u64(bits) { return 0 }
		lane = (left << right) & lane_mask(bits)
	case .ISHR:
		if right >= u64(bits) { return 0 }
		lane = u64(signed_left >> right) & lane_mask(bits)
	case .USHR:
		if right >= u64(bits) { return 0 }
		lane = left >> right
	case .IDIV, .IREM:
		if signed_right == 0 || (left == u64(1) << (bits - 1) && signed_right == -1) { return 0 }
		lane = u64(signed_left / signed_right if op == .IDIV else signed_left % signed_right) & lane_mask(bits)
	case .UDIV, .UREM:
		if right == 0 { return 0 }
		lane = left / right if op == .UDIV else left % right
	case .IMIN: lane = u64(min(signed_left, signed_right)) & lane_mask(bits)
	case .IMAX: lane = u64(max(signed_left, signed_right)) & lane_mask(bits)
	case .UMIN: lane = min(left, right)
	case .UMAX: lane = max(left, right)
	case .FEQ, .FNE, .FLT, .FLEQ, .FGT, .FGEQ:
		order, ok := ir.float_compare(scalar, left, right)
		if !ok { return 0 }
		#partial switch op {
		case .FEQ: lane = u64(order == .Equal)
		case .FNE: lane = u64(order != .Equal)
		case .FLT: lane = u64(order == .Less)
		case .FLEQ: lane = u64(order == .Less || order == .Equal)
		case .FGT: lane = u64(order == .Greater)
		case .FGEQ: lane = u64(order == .Greater || order == .Equal)
		}
	case .LNOT: lane = u64(left == 0)
	case .LAND: lane = u64(left != 0 && right != 0)
	case .LOR: lane = u64(left != 0 || right != 0)
	case: return 0
	}
	return intern_lane(module, type, lane)
}

// underlying_scalar resolves the scalar below an enum or domain type, so
// constants of those types still fold through integer operations.
@(private)
underlying_scalar :: proc(module: ^ir.Module, type_id: ir.Type_Id) -> (ir.Scalar, bool) {
	type := type_id
	for {
		#partial switch shape in ir.type_get(&module.types, type) {
		case ir.Scalar: return shape, true
		case ir.Enum: type = shape.base
		case ir.Domain: type = shape.underlying
		case: return {}, false
		}
	}
}

// evaluate_cast folds a scalar CONVERT/BITCAST of one known lane, mirroring
// the scalar folder in opt_scalar. Float-to-integer and integer-to-float
// conversions are left unfolded.
@(private)
evaluate_cast :: proc(module: ^ir.Module, op: ir.Op, from_type, to_type: ir.Type_Id, lane: u64) -> ir.Const_Id {
	from, from_ok := underlying_scalar(module, from_type)
	to, to_ok := underlying_scalar(module, to_type)
	if !from_ok || !to_ok { return 0 }
	from_info, to_info := ir.scalar_info(from), ir.scalar_info(to)
	if op == .BITCAST {
		if from_info.bits != to_info.bits { return 0 }
		return intern_lane(module, to_type, lane & lane_mask(to_info.bits))
	}
	if from == .F16 && to == .F32 { return intern_lane(module, to_type, u64(ir.f16_to_f32_bits(u16(lane)))) }
	if from == .F32 && to == .F16 { return intern_lane(module, to_type, u64(ir.f32_to_f16_bits(u32(lane)))) }
	if from_info.class == .Float || to_info.class == .Float { return 0 }
	raw := lane
	if from_info.class == .Sint { raw = u64(signed_lane(raw, from_info.bits)) }
	if from_info.class == .Bool { raw = u64(raw != 0) }
	return intern_lane(module, to_type, raw & lane_mask(to_info.bits))
}

@(private)
evaluate_extract :: proc(clone: ^Function_Clone, type: ir.Type_Id, args: []ir.Operand) -> ir.Const_Id {
	module := clone.remap.target
	constant := ir.const_get(&module.constants, compile_time_constant(clone, args[0]))
	literal, ok := constant.value.(ir.Literal)
	if !ok { return 0 }
	index, known := args[1].(ir.Literal_Operand)
	if !known {
		lane, valid := literal_lane(module, compile_time_constant(clone, args[1]))
		if !valid { return 0 }
		index = ir.Literal_Operand(lane)
	}
	if u64(index) >= u64(len(literal.lanes)) { return 0 }
	#partial switch shape in ir.type_get(&module.types, constant.type) {
	case ir.Struct:
		lane := 0
		for field, field_index in shape.fields {
			if field.context_kind != nil {
				if u64(field_index) == u64(index) { return 0 }
				continue
			}
			if !scalar_payload_type(module, field.type) { return 0 }
			if u64(field_index) == u64(index) { return intern_lane(module, type, literal.lanes[lane]) }
			lane += 1
		}
	case ir.Vector, ir.Array:
		if scalar_payload_type(module, type) { return intern_lane(module, type, literal.lanes[index]) }
	}
	return 0
}

@(private)
scalar_payload_type :: proc(module: ^ir.Module, type: ir.Type_Id) -> bool {
	#partial switch _ in ir.type_get(&module.types, type) {
	case ir.Scalar, ir.Enum: return true
	}
	return false
}
