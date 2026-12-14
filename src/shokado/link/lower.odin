package link

import "core:mem"
import "../ir"

Lower_Flag :: enum u8 {
	Integer_Dot_Product,
	Trinary_Minmax,
	Subgroup_Rotate,
	Dynamic_Aggregate_Index,
	Unsigned_Div_Mod,
	Mixed_Float_Dot_Product,
}
Lower_Flags :: bit_set[Lower_Flag; u32]

lower_flags :: proc(backend_lowering, env_missing, env_native, enabled_features, quirks: Lower_Flags) -> Lower_Flags {
	return ((backend_lowering | env_missing) - env_native - enabled_features) | quirks
}

@(private)
Target_Lowering :: struct {
	mod: ^ir.Module,
	builder: ir.Builder,
	allocas: [dynamic]ir.Inst_Id,
}

// Lowers specialized compute IR in place. Build reflection after lowering
// when the target requires an accurate list of the remaining capabilities.
lower_for_target :: proc(mod: ^ir.Module, entry: ir.Func_Id, flags: Lower_Flags, diags: ^ir.Diagnostics = nil) -> bool {
	arena: mem.Dynamic_Arena
	mem.dynamic_arena_init(&arena, context.allocator, context.allocator)
	defer mem.dynamic_arena_destroy(&arena)
	scratch := mem.dynamic_arena_allocator(&arena)
	functions, ok := reachable_functions(mod, entry, diags, scratch)
	if !ok { return false }
	for point in mod.entry_points {
		if point.function == entry && point.stage != .Compute {
			return link_error(mod, diags, point.span, "target lowering requires a compute entry point")
		}
	}
	if flags == {} { return true }
	lower := Target_Lowering{mod = mod, allocas = make([dynamic]ir.Inst_Id, scratch)}
	order := make([dynamic]ir.Inst_Id, scratch)
	for item in functions {
		function := item.function
		clear(&lower.allocas)
		lower.builder = ir.builder_init(function)
		for block_id in item.blocks {
			block := ir.block_get(function, block_id)
			lower.builder.block = block_id
			terminator := block.terminator
			block.terminator = 0
			clear(&order)
			count := len(block.instructions)
			for index := 0; index < count; index += 1 {
				id := block.instructions[index]
				start := len(block.instructions)
				if !lower_instruction(&lower, id, flags, diags) {
					block.terminator = terminator
					if len(order) != 0 {
						append(&order, ..block.instructions[index:count])
						resize(&block.instructions, len(order))
						copy(block.instructions[:], order[:])
					}
					place_allocas(&lower)
					return false
				}
				if len(block.instructions) == start {
					if len(order) != 0 { append(&order, id) }
					continue
				}
				if len(order) == 0 { append(&order, ..block.instructions[:index]) }
				append(&order, ..block.instructions[start:])
				resize(&block.instructions, start)
			}
			if len(order) != 0 {
				resize(&block.instructions, len(order))
				copy(block.instructions[:], order[:])
			}
			block.terminator = terminator
		}
		place_allocas(&lower)
	}
	return true
}

@(private)
place_allocas :: proc(lower: ^Target_Lowering) {
	if len(lower.allocas) == 0 { return }
	function := lower.builder.function
	block := ir.block_get(function, function.entry)
	count := len(block.instructions)
	resize(&block.instructions, count + len(lower.allocas))
	copy(block.instructions[len(lower.allocas):], block.instructions[:count])
	copy(block.instructions[:], lower.allocas[:])
}

@(private)
lower_instruction :: proc(lower: ^Target_Lowering, id: ir.Inst_Id, flags: Lower_Flags, diags: ^ir.Diagnostics) -> bool {
	mod, function := lower.mod, lower.builder.function
	inst := ir.inst_get(function, id)
	if inst == nil { return true }
	original := inst^
	op := original.op
	args, valid := ir.inst_operands(function, original)
	if !valid { return link_error(mod, diags, original.span, "invalid operands during target lowering") }
	if op == .CALL && len(args) != 0 {
		callee, _ := args[0].(ir.Func_Id)
		target := ir.function_get(mod, callee)
		if target != nil && target.definition == .Primitive {
			op = target.primitive.? or_else .CALL
			args = args[1:]
		}
	}
	flag: Lower_Flag
	#partial switch op {
	case .IMIN3, .UMIN3, .FMIN3, .IMAX3, .UMAX3, .FMAX3, .IMED3, .UMED3, .FMED3:
		flag = .Trinary_Minmax
	case .DOT4ADDI8, .DOT4ADDU8, .IDOT: flag = .Integer_Dot_Product
	case .FDOT2ADD: flag = .Mixed_Float_Dot_Product
	case .SIMDROTATE: flag = .Subgroup_Rotate
	case .EXTRACT, .INSERT: flag = .Dynamic_Aggregate_Index
	case .UDIV, .UREM: flag = .Unsigned_Div_Mod
	case: return true
	}
	if flag not_in flags { return true }
	info := ir.op_info(op)
	if len(args) != int(info.min_operands) || original.result == 0 || original.secondary_result != 0 {
		return link_error(mod, diags, original.span, "invalid instruction during target lowering")
	}
	operands: [3]ir.Operand
	copy(operands[:], args)
	lower.builder.span = original.span
	lower.builder.math = original.math
	lower.builder.math_policy = original.math_policy
	result: ir.Value_Id
	switch flag {
	case .Trinary_Minmax:
		result = lower_trinary(lower, op, original.type, operands)
	case .Integer_Dot_Product:
		result = lower_integer_dot(lower, op, original.type, operands)
	case .Mixed_Float_Dot_Product:
		source := operand_type(mod, function, operands[0])
		pair := ir.type_intern(&mod.types, ir.Vector{original.type, 2})
		left := lower_emit(lower, .CONVERT, pair, {source, operands[0]})
		right := lower_emit(lower, .CONVERT, pair, {source, operands[1]})
		dot := lower_emit(lower, .FDOT, original.type, {left, right})
		result = lower_emit(lower, .FADD, original.type, {operands[2], dot})
	case .Subgroup_Rotate:
		result = lower_subgroup_rotate(lower, original.type, operands)
	case .Dynamic_Aggregate_Index:
		aggregate := operand_type(mod, function, operands[0])
		shape := ir.type_get(&mod.types, aggregate)
		if _, array := shape.(ir.Array); !array {
			if _, is_matrix := shape.(ir.Matrix); !is_matrix { return true }
		}
		index := 2 if op == .INSERT else 1
		if _, literal := static_index(mod, operands[index]); literal { return true }
		result = lower_aggregate_index(lower, op, aggregate, original.type, operands)
	case .Unsigned_Div_Mod:
		result = lower_unsigned_div_mod(lower, op, original.type, operands)
	}
	if result == 0 {
		return link_error(mod, diags, original.span, "could not lower instruction for target")
	}
	definition := ir.value_get(function, result)
	ir.inst_get(function, definition.inst).result = original.result
	function.values[int(original.result)-1] = definition
	pop(&function.values)
	ir.inst_get(function, id).result = 0
	return ir.inst_erase(function, id)
}

@(private)
lower_emit :: proc(lower: ^Target_Lowering, op: ir.Op, type: ir.Type_Id, args: []ir.Operand) -> ir.Value_Id {
	id := ir.builder_emit(&lower.builder, op, type, args)
	return ir.inst_get(lower.builder.function, id).result
}

@(private)
lower_trinary :: proc(lower: ^Target_Lowering, op: ir.Op, type: ir.Type_Id, args: [3]ir.Operand) -> ir.Value_Id {
	offset := int(op) - int(ir.Op.IMIN3)
	minimum := [3]ir.Op{.IMIN, .UMIN, .FMIN}
	maximum := [3]ir.Op{.IMAX, .UMAX, .FMAX}
	min_op, max_op := minimum[offset%3], maximum[offset%3]
	pair_args := []ir.Operand{args[0], args[1]}
	if offset < 6 {
		binary := min_op if offset < 3 else max_op
		pair := lower_emit(lower, binary, type, pair_args)
		return lower_emit(lower, binary, type, {pair, args[2]})
	}
	low := lower_emit(lower, min_op, type, pair_args)
	high := lower_emit(lower, max_op, type, pair_args)
	middle := lower_emit(lower, min_op, type, {high, args[2]})
	return lower_emit(lower, max_op, type, {low, middle})
}

@(private)
lower_integer_dot :: proc(lower: ^Target_Lowering, op: ir.Op, type: ir.Type_Id, args: [3]ir.Operand) -> ir.Value_Id {
	mod := lower.mod
	result: ir.Operand = args[2]
	packed := op != .IDOT
	width: u8 = 4
	if !packed {
		source := operand_type(mod, lower.builder.function, args[0])
		vector, ok := ir.type_get(&mod.types, source).(ir.Vector)
		if !ok { return 0 }
		width = vector.lanes
		result = intern_lane(mod, type, 0)
	}
	for lane: u8; lane < width; lane += 1 {
		parts: [2]ir.Operand
		for &part, index in parts {
			if !packed {
				part = lower_emit(lower, .EXTRACT, type, {args[index], ir.Literal_Operand(lane)})
			} else {
				word := ir.type_intern(&mod.types, ir.Scalar.U32)
				offset := intern_lane(mod, word, u64(lane)*8)
				count := intern_lane(mod, word, 8)
				input := args[index]
				extract: ir.Op = .UBFE
				if op == .DOT4ADDI8 {
					extract = .IBFE
					input = lower_emit(lower, .BITCAST, type, {word, input})
				}
				part = lower_emit(lower, extract, type, {input, offset, count})
			}
		}
		product := lower_emit(lower, .IMUL, type, parts[:])
		result = lower_emit(lower, .IADD, type, {result, product})
	}
	return result.(ir.Value_Id)
}

@(private)
lower_subgroup_rotate :: proc(lower: ^Target_Lowering, type: ir.Type_Id, args: [3]ir.Operand) -> ir.Value_Id {
	mod := lower.mod
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	lane := lower_emit(lower, .INPUT, word, {ir.Context_Kind.Lane_Id})
	size := lower_emit(lower, .INPUT, word, {ir.Context_Kind.Simdgroup_Size})
	mask := lower_emit(lower, .ISUB, word, {size, intern_lane(mod, word, 1)})
	sum := lower_emit(lower, .IADD, word, {lane, args[1]})
	index := lower_emit(lower, .BAND, word, {sum, mask})
	return lower_emit(lower, .SIMDSHUFFLE, type, {args[0], index})
}

@(private)
lower_aggregate_index :: proc(lower: ^Target_Lowering, op: ir.Op, aggregate, result: ir.Type_Id, args: [3]ir.Operand) -> ir.Value_Id {
	mod, function := lower.mod, lower.builder.function
	types := &mod.types
	inserting := op == .INSERT
	element := result
	if inserting { element = operand_type(mod, function, args[1]) }
	local_ref := ir.type_intern(types, ir.Ref{aggregate, .Thread, .Read_Write})
	element_ref := ir.type_intern(types, ir.Ref{element, .Thread, .Read_Write})
	local := lower_emit(lower, .ALLOCA, local_ref, {aggregate})
	block := ir.block_get(function, lower.builder.block)
	append(&lower.allocas, pop(&block.instructions))
	function.values[int(local)-1].block = function.entry
	lower_emit(lower, .STORE, 0, {local, args[0]})
	pointer := lower_emit(lower, .ACCESS, element_ref, {local, args[2 if inserting else 1]})
	if inserting {
		lower_emit(lower, .STORE, 0, {pointer, args[1]})
		pointer = local
	}
	return lower_emit(lower, .LOAD, result, {pointer})
}

@(private)
lower_unsigned_div_mod :: proc(lower: ^Target_Lowering, op: ir.Op, result: ir.Type_Id, args: [3]ir.Operand) -> ir.Value_Id {
	mod := lower.mod
	types := &mod.types
	lane, lanes := integer_shape(types, result)
	scalar, ok := ir.type_get(types, lane).(ir.Scalar)
	if !ok { return 0 }
	bits := ir.scalar_info(scalar).bits
	unsigned: ir.Scalar
	switch bits {
	case 8: unsigned = .U8
	case 16: unsigned = .U16
	case 32: unsigned = .U32
	case 64: unsigned = .U64
	case: return 0
	}
	word := ir.type_intern(types, unsigned)
	type := word
	condition := ir.type_intern(types, ir.Scalar.B32)
	if lanes != 1 {
		type = ir.type_intern(types, ir.Vector{word, lanes})
		condition = ir.type_intern(types, ir.Vector{condition, lanes})
	}
	remaining := lower_unsigned_operand(lower, args[0], word, type, lanes)
	divisor := lower_unsigned_operand(lower, args[1], word, type, lanes)
	zero := intern_lane(mod, word, 0)
	quotient: ir.Operand = zero
	if lanes != 1 && op == .UDIV { quotient = lower_splat(lower, type, lanes, zero) }
	for bit := int(bits)-1; bit >= 0; bit -= 1 {
		shift := intern_lane(mod, word, u64(bit))
		high := lower_emit(lower, .USHR, type, {remaining, shift})
		fits := lower_emit(lower, .UGEQ, condition, {type, high, divisor})
		scaled := lower_emit(lower, .ISHL, type, {divisor, shift})
		next := lower_emit(lower, .ISUB, type, {remaining, scaled})
		if op == .UDIV {
			one := intern_lane(mod, word, u64(1)<<u64(bit))
			with_bit := lower_emit(lower, .BOR, type, {quotient, one})
			quotient = lower_emit(lower, .SELECT, type, {fits, with_bit, quotient})
		}
		if bit != 0 || op == .UREM { remaining = lower_emit(lower, .SELECT, type, {fits, next, remaining}) }
	}
	value := quotient if op == .UDIV else remaining
	if type == result { return value.(ir.Value_Id) }
	return lower_emit(lower, .BITCAST, result, {type, value})
}

@(private)
integer_shape :: proc(types: ^ir.Type_Table, type: ir.Type_Id) -> (ir.Type_Id, u8) {
	id := type
	lanes: u8 = 1
	for {
		#partial switch shape in ir.type_get(types, id) {
		case ir.Vector: id, lanes = shape.element, shape.lanes
		case ir.Enum: id = shape.base
		case ir.Domain: id = shape.underlying
		case: return id, lanes
		}
	}
}

@(private)
lower_unsigned_operand :: proc(lower: ^Target_Lowering, operand: ir.Operand, word, type: ir.Type_Id, lanes: u8) -> ir.Operand {
	source := operand_type(lower.mod, lower.builder.function, operand)
	_, width := integer_shape(&lower.mod.types, source)
	destination := word if width == 1 else type
	value := operand
	if source != destination { value = lower_emit(lower, .BITCAST, destination, {source, value}) }
	if width == lanes { return value }
	return lower_splat(lower, type, lanes, value)
}

@(private)
lower_splat :: proc(lower: ^Target_Lowering, type: ir.Type_Id, lanes: u8, value: ir.Operand) -> ir.Value_Id {
	args := [4]ir.Operand{value, value, value, value}
	return lower_emit(lower, .CONSTRUCT, type, args[:lanes])
}
