package ir

import "core:slice"

Builder :: struct {
	function: ^Function,
	block: Block_Id,
	math: Math_Flags,
	math_policy: Math_Policy,
	span: Span_Id,
}

builder_init :: proc(function: ^Function) -> Builder {
	return {function = function, block = function.entry}
}

builder_block :: proc(builder: ^Builder, name: Name_Id = 0) -> Block_Id {
	function := builder.function
	append(&function.blocks, Block{
		name = name,
		params = make([dynamic]Block_Param, function.allocator),
		instructions = make([dynamic]Inst_Id, function.allocator),
		span = builder.span,
	})
	id := Block_Id(len(function.blocks))
	if function.entry == 0 { function.entry, builder.block = id, id }
	return id
}

builder_position :: proc(builder: ^Builder, block: Block_Id) -> bool {
	if block_get(builder.function, block) == nil { return false }
	builder.block = block
	return true
}

builder_param :: proc(builder: ^Builder, type: Type_Id, uniformity: Uniformity = .Thread) -> Value_Id {
	function := builder.function
	block := block_get(function, builder.block)
	if block == nil || len(block.instructions) != 0 || type == 0 { return 0 }
	append(&function.values, Value_Def{type, builder.block, 0, len(block.params)})
	value := Value_Id(len(function.values))
	append(&block.params, Block_Param{value, type, uniformity, builder.span})
	return value
}

// Returns zero when the insertion block is absent or already terminated.
builder_emit :: proc(builder: ^Builder, op: Op, type: Type_Id, operands: []Operand = nil, secondary_type: Type_Id = 0) -> Inst_Id {
	if op_is_terminator(op) || op > max(Op) { return 0 }
	return builder_append(builder, op, type, secondary_type, operands)
}

@(private)
builder_append :: proc(builder: ^Builder, op: Op, type, secondary_type: Type_Id, operands: []Operand) -> Inst_Id {
	function := builder.function
	block := block_get(function, builder.block)
	if block == nil || block.terminator != 0 { return 0 }
	id := Inst_Id(len(function.instructions) + 1)
	inst := Inst{
		op = op, type = type, secondary_type = secondary_type,
		operands = {len(function.operands), len(operands)},
		math = builder.math, math_policy = builder.math_policy, span = builder.span,
	}
	if type != 0 {
		append(&function.values, Value_Def{type, builder.block, id, 0})
		inst.result = Value_Id(len(function.values))
	}
	if secondary_type != 0 {
		append(&function.values, Value_Def{secondary_type, builder.block, id, 0})
		inst.secondary_result = Value_Id(len(function.values))
	}
	append(&function.operands, ..operands)
	append(&function.instructions, inst)
	append(&block.instructions, id)
	return id
}

// Edge arguments and operands are copied into function-owned storage.
builder_terminate :: proc(builder: ^Builder, op: Op, operands: []Operand = nil, edges: []Edge = nil, region: Region = {}) -> Inst_Id {
	if !op_is_terminator(op) { return 0 }
	id := builder_append(builder, op, 0, 0, operands)
	if id == 0 { return 0 }
	function := builder.function
	block := block_get(function, builder.block)
	block.terminator = id
	block.region = region
	block.edges = slice.clone(edges, function.allocator)
	for &edge in block.edges { edge.arguments = slice.clone(edge.arguments, function.allocator) }
	return id
}

builder_if :: proc(builder: ^Builder, condition: Operand, on_true, on_false: Edge, merge: Block_Id, scope: Uniformity = .Thread) -> Inst_Id {
	return builder_terminate(builder, .IF, {condition}, {on_true, on_false}, {.Selection, merge, 0, scope, {}})
}

builder_loop :: proc(builder: ^Builder, body: Edge, merge, continue_block: Block_Id, scope: Uniformity = .Thread) -> Inst_Id {
	return builder_terminate(builder, .LOOP, nil, {body}, {.Loop, merge, continue_block, scope, {}})
}

builder_const_if :: proc(builder: ^Builder, condition: Operand, on_true, on_false: Edge, merge: Block_Id) -> Inst_Id {
	return builder_terminate(builder, .IF_CONST, {condition}, {on_true, on_false}, {.Const_If, merge, 0, .Const, {}})
}

// Const_For uses a half-open range. The body has the induction value as its
// first parameter, with the lower bound passed as the first edge argument.
builder_const_for :: proc(builder: ^Builder, lower, upper, step: Operand, body: Edge, merge, continue_block: Block_Id,
                          merge_arguments: []Operand = nil, loop_flags: Loop_Flags = {}) -> Inst_Id {
	return builder_terminate(builder, .LOOP_CONST, {lower, upper, step}, {body, {merge, merge_arguments}}, {.Const_For, merge, continue_block, .Const, loop_flags})
}

// Template calls encode the callee in the template record. Regular calls
// encode the callee as their first operand.
builder_template_call :: proc(builder: ^Builder, callee: Func_Id, result: Type_Id, arguments: []Operand, generic_arguments: []Generic_Arg) -> Inst_Id {
	id := builder_emit(builder, .CALL_CONST, result, arguments)
	if id == 0 { return 0 }
	function := builder.function
	inst_get(function, id).template = Template_Call{callee, slice.clone(generic_arguments, function.allocator)}
	return id
}
