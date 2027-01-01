package ir

import "core:mem"

Range :: struct {start, count: int}
Execution_Scope :: enum u8 {Thread, Subgroup, Workgroup, Device}
Memory_Order :: enum u8 {Relaxed, Acquire, Release, Acquire_Release, Sequential}
// SPIR-V memory-class semantics bits preserved on BARRIER/FENCE as an optional
// trailing Literal_Operand: UniformMemory (0x40 / std::STORAGE_MEMORY),
// SubgroupMemory (0x80), WorkgroupMemory (0x100), ImageMemory (0x800).
MEMORY_SEMANTICS_CLASS_MASK :: u64(0x40 | 0x80 | 0x100 | 0x800)
Literal_Operand :: distinct u64
Operand :: union {
	Value_Id, Const_Id, Global_Id, Func_Id, Type_Id, Context_Kind,
	Execution_Scope, Memory_Order, Literal_Operand, Op,
}

Block_Param :: struct {value: Value_Id, type: Type_Id, uniformity: Uniformity, span: Span_Id}
Inst :: struct {
	op: Op,
	type: Type_Id,
	result: Value_Id,
	secondary_type: Type_Id,
	secondary_result: Value_Id,
	operands: Range,
	math: Math_Flags,
	math_policy: Math_Policy,
	span: Span_Id,
	template: Maybe(Template_Call),
	tombstone: bool,
}

Loop_Flag :: enum u8 {
	Descending,
	Inclusive,
	Unroll,
	Dont_Unroll,
}
Loop_Flags :: bit_set[Loop_Flag; u8]

Region_Kind :: enum u8 {None, Selection, Loop, Const_If, Const_For}
Region :: struct {
	kind: Region_Kind,
	merge, continue_block: Block_Id,
	scope: Uniformity,
	loop_flags: Loop_Flags,
}
Edge :: struct {target: Block_Id, arguments: []Operand}

Block :: struct {
	name: Name_Id,
	params: [dynamic]Block_Param,
	instructions: [dynamic]Inst_Id,
	terminator: Inst_Id,
	edges: []Edge,
	region: Region,
	span: Span_Id,
}

Template_Call :: struct {callee: Func_Id, arguments: []Generic_Arg}
Value_Def :: struct {type: Type_Id, block: Block_Id, inst: Inst_Id, param: int}
Function_Mode :: enum u8 {Template, Specialized}
Function_Definition :: enum u8 {Body, External, Primitive}

Function :: struct {
	allocator: mem.Allocator,
	name: Name_Id,
	signature: Type_Id,
	mode: Function_Mode,
	definition: Function_Definition,
	primitive: Maybe(Op),
	intrinsic: Intrinsic,
	math: Math_Flags,
	span: Span_Id,
	entry: Block_Id,
	blocks: [dynamic]Block,
	instructions: [dynamic]Inst,
	operands: [dynamic]Operand,
	values: [dynamic]Value_Def,
}

// Function addresses are stable until module_destroy.
function_add :: proc(module: ^Module, name: Name_Id, signature: Type_Id, mode: Function_Mode) -> Func_Id {
	allocator := module.allocator
	function := new(Function, allocator)
	function^ = {
		allocator = allocator,
		name = name,
		signature = signature,
		mode = mode,
		blocks = make([dynamic]Block, allocator),
		instructions = make([dynamic]Inst, allocator),
		operands = make([dynamic]Operand, allocator),
		values = make([dynamic]Value_Def, allocator),
	}
	append(&module.functions, function)
	return Func_Id(len(module.functions))
}

block_get :: proc(function: ^Function, id: Block_Id) -> ^Block {
	if !valid_id(id, len(function.blocks)) { return nil }
	return &function.blocks[int(id)-1]
}

inst_get :: proc(function: ^Function, id: Inst_Id) -> ^Inst {
	if !valid_id(id, len(function.instructions)) { return nil }
	inst := &function.instructions[int(id)-1]
	if inst.tombstone { return nil }
	return inst
}

value_get :: proc(function: ^Function, id: Value_Id) -> Value_Def {
	if !valid_id(id, len(function.values)) { return {} }
	return function.values[int(id)-1]
}

inst_operands :: proc(function: ^Function, inst: Inst) -> ([]Operand, bool) {
	range := inst.operands
	if range.start < 0 || range.start > len(function.operands) || range.count < 0 ||
	   range.count > len(function.operands) - range.start { return nil, false }
	return function.operands[range.start:][:range.count], true
}

// Erases a non-terminator instruction. Rewrite its users before verification.
inst_erase :: proc(function: ^Function, id: Inst_Id) -> bool {
	inst := inst_get(function, id)
	if inst == nil || op_is_terminator(inst.op) { return false }
	for result in ([2]Value_Id{inst.result, inst.secondary_result}) {
		if result != 0 { function.values[int(result)-1] = {} }
	}
	inst^ = {tombstone = true}
	return true
}

// Removes tombstones and reclaims logical operand capacity. The caller owns
// the returned old-to-new mapping, which is indexed by the old Inst_Id.
function_compact :: proc(function: ^Function, allocator := context.allocator) -> []Inst_Id {
	remap := make([]Inst_Id, len(function.instructions) + 1, allocator)
	inst_count, operand_count := 0, 0
	for inst, index in function.instructions {
		if inst.tombstone { continue }
		operands, ok := inst_operands(function, inst)
		assert(ok && operand_count <= inst.operands.start)
		copy(function.operands[operand_count:], operands)
		inst := inst
		inst.operands.start = operand_count
		operand_count += inst.operands.count
		function.instructions[inst_count] = inst
		inst_count += 1
		remap[index+1] = Inst_Id(inst_count)
	}
	resize(&function.instructions, inst_count)
	resize(&function.operands, operand_count)
	for &block in function.blocks {
		out := 0
		for id in block.instructions {
			if remap[id] == 0 { continue }
			block.instructions[out] = remap[id]
			out += 1
		}
		resize(&block.instructions, out)
		block.terminator = remap[block.terminator]
	}
	for &value in function.values { value.inst = remap[value.inst] }
	return remap
}

op_is_terminator :: proc(op: Op) -> bool {
	#partial switch op {
	case .IF, .IF_CONST, .LOOP, .LOOP_CONST, .LATCH_CONST, .YIELD, .BR, .BREAK, .CONTINUE, .RETURN, .KILL:
		return true
	}
	return false
}
