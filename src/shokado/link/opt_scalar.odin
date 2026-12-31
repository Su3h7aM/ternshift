package link

import "core:math/bits"
import "core:mem"
import "core:slice"
import "../ir"

@(private)
opt_scalar :: proc(mod: ^ir.Module, function: ^ir.Function, cfg: Opt_CFG, scratch: mem.Allocator,
                   simplify: proc(^ir.Module, ^ir.Function, ir.Inst, []ir.Operand) -> ir.Operand,
                   workgroup_size: []u64 = nil) {
	replacements := make([dynamic]ir.Operand, len(function.values)+1, scratch)
	is_algebra := simplify == opt_algebra
	use_counts: [dynamic]int
	if is_algebra {
		use_counts = opt_count_uses(function, scratch)
	}
	for block_id in cfg.order {
		block := ir.block_get(function, block_id)
		for slot := 0; slot < len(block.instructions); slot += 1 {
			id := block.instructions[slot]
			inst := ir.inst_get(function, id)
			if inst == nil || inst.result == 0 || inst.secondary_result != 0 { continue }
			args, _ := ir.inst_operands(function, inst^)
			for &arg in args { arg = opt_resolve(replacements[:], arg) }
			replacement: ir.Operand
			if inst.op == .INPUT && workgroup_size != nil && args[0] == ir.Context_Kind.Workgroup_Size {
				replacement = opt_constant(mod, inst.type, workgroup_size)
			} else {
				replacement = simplify(mod, function, inst^, args)
			}
			if replacement != nil && operand_type(mod, function, replacement) == inst.type {
				if is_algebra {
					for arg in args {
						if v, ok := arg.(ir.Value_Id); ok { use_counts[v] -= 1 }
					}
					if v, ok := replacement.(ir.Value_Id); ok { use_counts[v] += use_counts[inst.result] }
					use_counts[inst.result] = 0
				}
				replacements[inst.result] = replacement
				ir.inst_erase(function, id)
				continue
			}
			if is_algebra {
				opt_algebra_rewrite(mod, function, block, &slot, id, &use_counts, &replacements)
			}
		}
	}
	opt_rewrite(function, replacements[:])
}

@(private)
opt_fold_selections :: proc(mod: ^ir.Module, function: ^ir.Function, scratch: mem.Allocator) {
	folded := make([]bool, len(function.blocks)+1, scratch)
	changed := false
	for &block in function.blocks {
		if block.region.kind != .Selection { continue }
		term := ir.inst_get(function, block.terminator)
		args, _ := ir.inst_operands(function, term^)
		condition := opt_literal(mod, args[0])
		if len(condition) != 1 { continue }
		folded[block.region.merge] = true
		changed = true
		if condition[0] == 0 { block.edges[0] = block.edges[1] }
		block.edges = block.edges[:1]
		block.region = {}
		term.op = .BR
		term.operands.count = 0
	}
	if !changed { return }

	remap := make([]ir.Block_Id, len(folded), scratch)
	work := make([dynamic]ir.Block_Id, scratch)
	append(&work, function.entry)
	for at := 0; at < len(work); at += 1 {
		id := work[at]
		if id == 0 || remap[id] != 0 { continue }
		remap[id] = id
		block := ir.block_get(function, id)
		for edge in block.edges { append(&work, edge.target) }
	}
	for id in work {
		region := ir.block_get(function, id).region
		if region.continue_block != 0 && remap[region.continue_block] == 0 {
			opt_empty_boundary(mod, function, region.continue_block, id, scratch)
			remap[region.continue_block] = region.continue_block
		}
	}
	for id in work {
		merge := ir.block_get(function, id).region.merge
		if merge != 0 && remap[merge] == 0 {
			opt_empty_boundary(mod, function, merge, 0, scratch)
			remap[merge] = merge
		}
	}
	count := 0
	for block, index in function.blocks {
		if remap[index+1] == 0 {
			for id in block.instructions { function.instructions[id-1].tombstone = true }
			continue
		}
		function.blocks[count] = block
		count += 1
		remap[index+1] = ir.Block_Id(count)
	}
	resize(&function.blocks, count)
	function.entry = remap[function.entry]
	for &value in function.values {
		value.block = remap[value.block]
		if value.block == 0 { value = {} }
	}
	for &block in function.blocks {
		term := ir.inst_get(function, block.terminator)
		if term.op == .YIELD && folded[block.edges[0].target] { term.op = .BR }
		block.region.merge = remap[block.region.merge]
		block.region.continue_block = remap[block.region.continue_block]
		for &edge in block.edges { edge.target = remap[edge.target] }
	}
}

@(private)
opt_empty_boundary :: proc(mod: ^ir.Module, function: ^ir.Function, id, header: ir.Block_Id, scratch: mem.Allocator) {
	block := ir.block_get(function, id)
	for inst in block.instructions { function.instructions[inst-1].tombstone = true }
	for &value in function.values {
		if value.block == id { value = {} }
	}
	clear(&block.params)
	clear(&block.instructions)
	block.terminator = 0
	builder := ir.Builder{function = function, block = id}
	if header != 0 {
		params := ir.block_get(function, header).params
		args := make([]ir.Operand, len(params), scratch)
		for param, index in params {
			args[index] = ir.inst_get(function, ir.builder_emit(&builder, .UNDEF, param.type)).result
		}
		ir.builder_terminate(&builder, .BR, edges = {{header, args}})
		return
	}
	result := ir.type_get(&mod.types, function.signature).(ir.Signature).result
	if _, void := ir.type_get(&mod.types, result).(ir.Void); void {
		ir.builder_terminate(&builder, .RETURN)
	} else {
		value := ir.inst_get(function, ir.builder_emit(&builder, .UNDEF, result)).result
		ir.builder_terminate(&builder, .RETURN, {value})
	}
}

@(private)
opt_shape :: proc(mod: ^ir.Module, type: ir.Type_Id) -> (ir.Scalar, int) {
	#partial switch shape in ir.type_get(&mod.types, type) {
	case ir.Scalar: return shape, 1
	case ir.Vector:
		if scalar, ok := ir.type_get(&mod.types, shape.element).(ir.Scalar); ok { return scalar, int(shape.lanes) }
	case ir.Matrix:
		if scalar, ok := ir.type_get(&mod.types, shape.element).(ir.Scalar); ok {
			return scalar, int(shape.rows)*int(shape.columns)
		}
	case:
	}
	return {}, 0
}

@(private)
opt_literal :: proc(mod: ^ir.Module, operand: ir.Operand) -> []u64 {
	id, ok := operand.(ir.Const_Id)
	if !ok { return nil }
	data, _ := ir.const_get(&mod.constants, id).value.(ir.Literal)
	return data.lanes
}

@(private)
opt_constant :: proc(mod: ^ir.Module, type: ir.Type_Id, lanes: []u64) -> ir.Operand {
	input := slice.clone(lanes)
	defer delete(input)
	id := ir.const_intern(&mod.constants, &mod.types, type, ir.Literal{input})
	if id == 0 { return nil }
	return id
}

@(private)
opt_extract_forward :: proc(mod: ^ir.Module, function: ^ir.Function, inst: ir.Inst, args: []ir.Operand) -> (ir.Operand, ir.Operand) {
	index, known := static_index(mod, args[1])
	if !known { return nil, nil }
	current := args[0]
	for steps := 0; steps < 64; steps += 1 {
		value, is_value := current.(ir.Value_Id)
		if !is_value {
			lanes := opt_literal(mod, current)
			vector, ok := ir.type_get(&mod.types, operand_type(mod, function, current)).(ir.Vector)
			if ok && vector.element == inst.type && index < u64(len(lanes)) {
				return opt_constant(mod, inst.type, {lanes[index]}), nil
			}
			return nil, (current if current != args[0] else nil)
		}
		definition := ir.inst_get(function, ir.value_get(function, value).inst)
		if definition == nil { return nil, (current if current != args[0] else nil) }
		operands, _ := ir.inst_operands(function, definition^)
		#partial switch definition.op {
		case .INSERT:
			if len(operands) != 3 { return nil, (current if current != args[0] else nil) }
			insert_index, insert_known := static_index(mod, operands[2])
			if !insert_known { return nil, (current if current != args[0] else nil) }
			if insert_index == index { return operands[1], nil }
			current = operands[0]
			continue
		case .CONSTRUCT:
			#partial switch shape in ir.type_get(&mod.types, definition.type) {
			case ir.Struct, ir.Array, ir.Matrix:
				if index < u64(len(operands)) { return operands[index], nil }
			case ir.Vector:
				if len(operands) == int(shape.lanes) && index < u64(len(operands)) {
					return operands[index], nil
				}
				if len(operands) == 1 && operand_type(mod, function, operands[0]) == shape.element && index < u64(shape.lanes) {
					return operands[0], nil
				}
				cursor: u64
				for operand in operands {
					op_type := operand_type(mod, function, operand)
					if vec, is_vec := ir.type_get(&mod.types, op_type).(ir.Vector); is_vec {
						cursor += u64(vec.lanes)
						if index < cursor { break }
					} else {
						if index == cursor { return operand, nil }
						cursor += 1
					}
				}
			}
		}
		return nil, (current if current != args[0] else nil)
	}
	return nil, (current if current != args[0] else nil)
}

@(private)
opt_fold :: proc(mod: ^ir.Module, function: ^ir.Function, inst: ir.Inst, args: []ir.Operand) -> ir.Operand {
	if inst.op == .SELECT {
		cond := opt_literal(mod, args[0])
		if len(cond) == 0 { return nil }
		first := cond[0] != 0
		uniform := true
		for lane in cond { uniform = uniform && (lane != 0) == first }
		if uniform { return args[1 if first else 2] }
		left, right := opt_literal(mod, args[1]), opt_literal(mod, args[2])
		out: [16]u64
		if len(cond) > len(out) || len(left) != len(cond) || len(right) != len(cond) { return nil }
		for lane, index in cond {
			out[index] = left[index] if lane != 0 else right[index]
		}
		return opt_constant(mod, inst.type, out[:len(cond)])
	}
	if inst.op == .ANY || inst.op == .ALL {
		data := opt_literal(mod, args[0])
		if len(data) == 0 { return nil }
		result := inst.op == .ALL
		for lane in data {
			if (lane != 0) != result { result = !result; break }
		}
		return opt_constant(mod, inst.type, {u64(result)})
	}
	if inst.op == .BITCAST || inst.op == .CONVERT {
		input := args[0].(ir.Type_Id)
		if input == inst.type { return args[1] }
		return opt_cast(mod, inst, input, opt_literal(mod, args[1]))
	}
	if inst.op == .EXTRACT {
		forwarded, _ := opt_extract_forward(mod, function, inst, args)
		return forwarded
	}
	info := ir.op_info(inst.op)
	first := 0
	input := inst.type
	if info.encoding == .TYPED {
		input = args[0].(ir.Type_Id)
		first = 1
	}
	operands := args[first:]
	if len(operands) == 0 || len(operands) > 4 { return nil }
	scalar, input_count := opt_shape(mod, input)
	_, count := opt_shape(mod, inst.type)
	lanes: [256]u64
	if count == 0 || count > len(lanes) || input_count != count { return nil }
	sources: [4][]u64
	for arg, index in operands {
		source := opt_literal(mod, arg)
		if len(source) != count && len(source) != 1 { return nil }
		sources[index] = source
	}
	for &lane, index in lanes[:count] {
		values: [4]u64
		for source, slot in sources[:len(operands)] { values[slot] = source[index if len(source) != 1 else 0] }
		value, ok := opt_fold_lane(inst.op, scalar, values)
		if !ok { return nil }
		lane = value
	}
	return opt_constant(mod, inst.type, lanes[:count])
}

@(private)
opt_cast :: proc(mod: ^ir.Module, inst: ir.Inst, input: ir.Type_Id, source: []u64) -> ir.Operand {
	from, count := opt_shape(mod, input)
	to, output_count := opt_shape(mod, inst.type)
	lanes: [256]u64
	if count == 0 || count != output_count || count != len(source) || count > len(lanes) { return nil }
	input_info, output_info := ir.scalar_info(from), ir.scalar_info(to)
	if inst.op == .BITCAST {
		if input_info.bits == output_info.bits { return opt_constant(mod, inst.type, source) }
		return nil
	}
	for &lane, index in lanes[:count] {
		raw := source[index]
		if from == .F16 && to == .F32 {
			lane = u64(ir.f16_to_f32_bits(u16(raw)))
		} else if from == .F32 && to == .F16 {
			lane = u64(ir.f32_to_f16_bits(u32(raw)))
		} else if input_info.class != .Float && output_info.class != .Float {
			if input_info.class == .Sint { raw = u64(signed_lane(raw, input_info.bits)) }
			if input_info.class == .Bool { raw = u64(raw != 0) }
			lane = raw & lane_mask(output_info.bits)
		} else {
			return nil
		}
	}
	return opt_constant(mod, inst.type, lanes[:count])
}

@(private)
opt_fold_lane :: proc(op: ir.Op, scalar: ir.Scalar, values: [4]u64) -> (u64, bool) {
	left, right, third := values[0], values[1], values[2]
	width := ir.scalar_info(scalar).bits
	mask := lane_mask(width)
	signed_left, signed_right := signed_lane(left, width), signed_lane(right, width)
	#partial switch op {
	case .IADD: return (left + right) & mask, true
	case .ISUB: return (left - right) & mask, true
	case .IMUL: return (left * right) & mask, true
	case .IMAD: return (left * right + third) & mask, true
	case .INEG: return (0 - left) & mask, true
	case .IDIV, .IREM:
		if signed_right == 0 || (left == (u64(1) << (width-1)) && signed_right == -1) { return 0, false }
		result := signed_left / signed_right if op == .IDIV else signed_left % signed_right
		return u64(result) & mask, true
	case .UDIV, .UREM:
		if right == 0 { return 0, false }
		return (left / right if op == .UDIV else left % right), true
	case .IMIN: return u64(min(signed_left, signed_right)) & mask, true
	case .IMAX: return u64(max(signed_left, signed_right)) & mask, true
	case .UMIN: return min(left, right), true
	case .UMAX: return max(left, right), true
	case .BAND: return left & right, true
	case .BOR: return left | right, true
	case .BXOR: return left ~ right, true
	case .BNOT: return ~left & mask, true
	case .ISHL, .ISHR, .USHR:
		if right >= u64(width) { return 0, false }
		if op == .ISHL { return (left << right) & mask, true }
		if op == .ISHR { return u64(signed_left >> right) & mask, true }
		return left >> right, true
	case .IROTATE:
		shift := right % u64(width)
		return ((left << shift) | (left >> (u64(width)-shift))) & mask, true
	case .BFI, .IBFE, .UBFE:
		offset, count := right, third
		if op == .BFI { offset, count = third, values[3] }
		if offset > u64(width) || count > u64(width)-offset { return 0, false }
		if count == 0 { return (left if op == .BFI else 0), true }
		field := lane_mask(u8(count))
		if op == .BFI { return (left &~ (field << offset)) | ((right & field) << offset), true }
		raw := (left >> offset) & field
		if op == .IBFE { raw = u64(signed_lane(raw, u8(count))) & mask }
		return raw, true
	case .BCOUNT: return u64(bits.count_ones(left)), true
	case .BREV: return bits.reverse_bits(left) >> (64-width), true
	case .ICLZ: return u64(bits.leading_zeros(left)) - u64(64-width), true
	case .ICTZ: return min(u64(bits.trailing_zeros(left)), u64(width)), true
	case .IEQ: return u64(left == right), true
	case .INE: return u64(left != right), true
	case .BEQ: return u64((left != 0) == (right != 0)), true
	case .BNE: return u64((left != 0) != (right != 0)), true
	case .ILT: return u64(signed_left < signed_right), true
	case .ILEQ: return u64(signed_left <= signed_right), true
	case .IGT: return u64(signed_left > signed_right), true
	case .IGEQ: return u64(signed_left >= signed_right), true
	case .ULT: return u64(left < right), true
	case .ULEQ: return u64(left <= right), true
	case .UGT: return u64(left > right), true
	case .UGEQ: return u64(left >= right), true
	case .LNOT: return u64(left == 0), true
	case .LAND: return u64(left != 0 && right != 0), true
	case .LOR: return u64(left != 0 || right != 0), true
	case .FEQ, .FNE, .FLT, .FLEQ, .FGT, .FGEQ:
		order, ok := ir.float_compare(scalar, left, right)
		if !ok { return 0, false }
		#partial switch op {
		case .FEQ: return u64(order == .Equal), true
		case .FNE: return u64(order != .Equal), true
		case .FLT: return u64(order == .Less), true
		case .FLEQ: return u64(order == .Less || order == .Equal), true
		case .FGT: return u64(order == .Greater), true
		case .FGEQ: return u64(order == .Greater || order == .Equal), true
		}
	}
	float_op: ir.Float_Op
	#partial switch op {
	case .FADD: float_op = .Add
	case .FSUB: float_op = .Sub
	case .FMUL: float_op = .Mul
	case .FDIV: float_op = .Div
	case .FREM: float_op = .Rem
	case .FMA: float_op = .Fma
	case .FNEG: float_op = .Neg
	case .FABS: float_op = .Abs
	case .FSQRT: float_op = .Sqrt
	case .FTRUNC: float_op = .Trunc
	case .FFLOOR: float_op = .Floor
	case .FCEIL: float_op = .Ceil
	case .FROUND: float_op = .Round_Even
	case: return 0, false
	}
	return ir.float_eval(float_op, scalar, left, right, third)
}

@(private)
opt_splat_is :: proc(mod: ^ir.Module, operand: ir.Operand, raw: u64) -> bool {
	data := opt_literal(mod, operand)
	if len(data) == 0 { return false }
	for lane in data {
		if lane != raw { return false }
	}
	return true
}

@(private)
opt_zero :: proc(mod: ^ir.Module, type: ir.Type_Id) -> ir.Operand {
	_, count := opt_shape(mod, type)
	lanes: [256]u64
	if count == 0 || count > len(lanes) { return nil }
	return opt_constant(mod, type, lanes[:count])
}

@(private)
opt_splat_value :: proc(mod: ^ir.Module, operand: ir.Operand) -> (u64, bool) {
	data := opt_literal(mod, operand)
	if len(data) == 0 { return 0, false }
	first := data[0]
	for lane in data[1:] {
		if lane != first { return 0, false }
	}
	return first, true
}

@(private)
opt_splat_constant :: proc(mod: ^ir.Module, type: ir.Type_Id, raw: u64) -> ir.Operand {
	_, count := opt_shape(mod, type)
	lanes: [256]u64
	if count == 0 || count > len(lanes) { return nil }
	for &lane in lanes[:count] { lane = raw }
	return opt_constant(mod, type, lanes[:count])
}

@(private)
opt_pow2_shift :: proc(value: u64) -> (u64, bool) {
	if value == 0 || (value & (value - 1)) != 0 { return 0, false }
	return u64(bits.trailing_zeros(value)), true
}

@(private)
opt_count_uses :: proc(function: ^ir.Function, scratch: mem.Allocator) -> [dynamic]int {
	counts := make([dynamic]int, len(function.values)+1, scratch)
	for block in function.blocks {
		for id in block.instructions {
			inst := ir.inst_get(function, id)
			if inst == nil { continue }
			args, _ := ir.inst_operands(function, inst^)
			for arg in args {
				if v, ok := arg.(ir.Value_Id); ok && int(v) < len(counts) { counts[v] += 1 }
			}
		}
		for edge in block.edges {
			for arg in edge.arguments {
				if v, ok := arg.(ir.Value_Id); ok && int(v) < len(counts) { counts[v] += 1 }
			}
		}
	}
	return counts
}

// Replaces an instruction's opcode and operands while preserving its result
// Value_Id, type and position in block.instructions. When the new operand list
// is larger than the existing slot, allocates a new Inst_Id at the end of
// function.instructions so function_compact's operand ordering invariant holds.
@(private)
opt_replace_inst :: proc(function: ^ir.Function, block: ^ir.Block, slot: int, old_id: ir.Inst_Id,
                         new_op: ir.Op, new_args: []ir.Operand,
                         new_math: ir.Math_Flags, new_policy: ir.Math_Policy,
                         use_counts: []int) {
	old_inst := ir.inst_get(function, old_id)
	old_args, _ := ir.inst_operands(function, old_inst^)
	for arg in old_args {
		if v, ok := arg.(ir.Value_Id); ok { use_counts[v] -= 1 }
	}
	for arg in new_args {
		if v, ok := arg.(ir.Value_Id); ok { use_counts[v] += 1 }
	}
	if len(new_args) <= old_inst.operands.count {
		copy(old_args, new_args)
		old_inst.op = new_op
		old_inst.operands.count = len(new_args)
		old_inst.math = new_math
		old_inst.math_policy = new_policy
		return
	}
	args_copy: [4]ir.Operand
	assert(len(new_args) <= len(args_copy))
	copy(args_copy[:], new_args)
	old_copy := old_inst^
	new_id := ir.Inst_Id(len(function.instructions) + 1)
	new_inst := ir.Inst{
		op = new_op,
		type = old_copy.type,
		result = old_copy.result,
		operands = {len(function.operands), len(new_args)},
		math = new_math,
		math_policy = new_policy,
		span = old_copy.span,
	}
	append(&function.operands, ..args_copy[:len(new_args)])
	append(&function.instructions, new_inst)
	function.values[int(old_copy.result)-1].inst = new_id
	function.instructions[int(old_id)-1] = {tombstone = true}
	block.instructions[slot] = new_id
}

@(private)
opt_splat_operand_ok :: proc(mod: ^ir.Module, function: ^ir.Function, operand: ir.Operand, result_type: ir.Type_Id) -> bool {
	op_type := operand_type(mod, function, operand)
	if op_type == 0 { return false }
	if op_type == result_type { return true }
	vec, is_vec := ir.type_get(&mod.types, result_type).(ir.Vector)
	return is_vec && op_type == vec.element
}

@(private)
opt_insert_fneg :: proc(mod: ^ir.Module, function: ^ir.Function, block: ^ir.Block, slot: ^int,
                        arg: ir.Operand, flags: ir.Math_Flags, span: ir.Span_Id,
                        use_counts: ^[dynamic]int, replacements: ^[dynamic]ir.Operand) -> ir.Operand {
	neg_type := operand_type(mod, function, arg)
	orig_inst := ir.inst_get(function, block.instructions[slot^])
	owner := ir.value_get(function, orig_inst.result).block
	new_id := ir.Inst_Id(len(function.instructions) + 1)
	new_val := ir.Value_Id(len(function.values) + 1)
	append(&function.values, ir.Value_Def{type = neg_type, block = owner, inst = new_id, param = 0})
	append(use_counts, 0)
	append(replacements, nil)
	new_inst := ir.Inst{
		op = .FNEG,
		type = neg_type,
		result = new_val,
		operands = {len(function.operands), 1},
		math = flags,
		math_policy = .Explicit_Flags,
		span = span,
	}
	append(&function.operands, arg)
	append(&function.instructions, new_inst)
	if v, ok := arg.(ir.Value_Id); ok && int(v) < len(use_counts^) { use_counts[v] += 1 }
	append(&block.instructions, ir.Inst_Id(0))
	copy(block.instructions[slot^ + 1:], block.instructions[slot^:len(block.instructions) - 1])
	block.instructions[slot^] = new_id
	slot^ += 1
	return new_val
}

@(private)
opt_algebra_rewrite :: proc(mod: ^ir.Module, function: ^ir.Function, block: ^ir.Block, slot: ^int,
                            id: ir.Inst_Id, use_counts: ^[dynamic]int, replacements: ^[dynamic]ir.Operand) {
	inst := ir.inst_get(function, id)
	if inst == nil || inst.result == 0 || inst.secondary_result != 0 { return }
	args, _ := ir.inst_operands(function, inst^)
	// Simplify EXTRACT through non-matching INSERT chain: EXTRACT(INSERT(agg, v, j), i) -> EXTRACT(agg, i)
	if inst.op == .EXTRACT && len(args) == 2 {
		_, base := opt_extract_forward(mod, function, inst^, args)
		if base != nil {
			resolved_base := opt_resolve(replacements[:], base)
			if resolved_base != args[0] && operand_type(mod, function, resolved_base) == operand_type(mod, function, args[0]) {
				new_args := [2]ir.Operand{resolved_base, args[1]}
				opt_replace_inst(function, block, slot^, id, .EXTRACT, new_args[:], inst.math, inst.math_policy, use_counts[:])
			}
		}
		return
	}
	if len(args) != 2 { return }
	if _, is_matrix := ir.type_get(&mod.types, inst.type).(ir.Matrix); is_matrix { return }
	scalar, count := opt_shape(mod, inst.type)
	if count == 0 { return }
	info := ir.scalar_info(scalar)
	bit_width := u64(info.bits)
	mask_all := lane_mask(info.bits)

	// Fold (x >> s) & ((1 << w) - 1) -> UBFE(x, s, w) for scalar 32-bit uint.
	if inst.op == .BAND && info.class == .Uint && info.bits == 32 && count == 1 {
		for side in 0..<2 {
			mask_val := opt_literal(mod, args[1 - side])
			if len(mask_val) != 1 { continue }
			m := u32(mask_val[0])
			if m == 0 || m == 0xffffffff || (m & (m + 1)) != 0 { continue }
			width := u64(0)
			for tmp := m; tmp != 0; tmp >>= 1 { width += 1 }
			shr_val, is_val := args[side].(ir.Value_Id)
			if !is_val { continue }
			shr := ir.inst_get(function, ir.value_get(function, shr_val).inst)
			if shr == nil || shr.op != .USHR || shr.result == 0 || shr.type != inst.type { continue }
			shr_args, shr_ok := ir.inst_operands(function, shr^)
			if !shr_ok || len(shr_args) != 2 { continue }
			shift_val := opt_literal(mod, shr_args[1])
			if len(shift_val) != 1 { continue }
			s := shift_val[0]
			if s + width > 32 { continue }
			u32_t := ir.type_intern(&mod.types, ir.Scalar.U32)
			new_args := [3]ir.Operand{shr_args[0], intern_lane(mod, u32_t, s), intern_lane(mod, u32_t, width)}
			opt_replace_inst(function, block, slot^, id, .UBFE, new_args[:], inst.math, inst.math_policy, use_counts[:])
			return
		}
	}

	// Automatic FMA contraction:
	//   FADD(FMUL(a, b), c) or FADD(c, FMUL(a, b)) -> FMA(a, b, c)
	//   FSUB(FMUL(a, b), c) -> FMA(a, b, FNEG(c))
	//   FSUB(c, FMUL(a, b)) -> FMA(FNEG(a), b, c)
	if (inst.op == .FADD || inst.op == .FSUB) && info.class == .Float {
		outer_flags := ir.math_flags_resolve(inst.math_policy, inst.math, function.math)
		if .Allow_Contract in outer_flags {
			is_sub := inst.op == .FSUB
			outer_type := inst.type
			outer_span := inst.span
			for side in 0..<2 {
				mul_val, is_val := args[side].(ir.Value_Id)
				if !is_val || use_counts[mul_val] != 1 { continue }
				mul := ir.inst_get(function, ir.value_get(function, mul_val).inst)
				if mul == nil || mul.op != .FMUL || mul.result == 0 || mul.secondary_result != 0 { continue }
				if mul.type != outer_type { continue }
				mul_flags := ir.math_flags_resolve(mul.math_policy, mul.math, function.math)
				if .Allow_Contract not_in mul_flags { continue }
				mul_args, _ := ir.inst_operands(function, mul^)
				if len(mul_args) != 2 { continue }
				a := opt_resolve(replacements[:], mul_args[0])
				b := opt_resolve(replacements[:], mul_args[1])
				c := args[1 - side]
				// GLSL.std.450 Fma requires matching vector operands; the SPIR-V emitter
				// broadcasts scalar operands to inst.type via OpCompositeConstruct.
				if !opt_splat_operand_ok(mod, function, a, outer_type) ||
				   !opt_splat_operand_ok(mod, function, b, outer_type) ||
				   !opt_splat_operand_ok(mod, function, c, outer_type) {
					continue
				}
				fma_flags := outer_flags & mul_flags
				if is_sub {
					if side == 0 {
						c = opt_insert_fneg(mod, function, block, slot, c, fma_flags, outer_span, use_counts, replacements)
					} else {
						a = opt_insert_fneg(mod, function, block, slot, a, fma_flags, outer_span, use_counts, replacements)
					}
				}
				new_args := [3]ir.Operand{a, b, c}
				opt_replace_inst(function, block, slot^, id, .FMA, new_args[:], fma_flags, .Explicit_Flags, use_counts[:])
				return
			}
		}
		return
	}

	if info.class != .Uint && info.class != .Sint { return }

	// Automatic Bitfield Extraction: UBFE / IBFE
	// Pattern 1a: BAND(USHR(x, k), (1<<w)-1) or commuted -> UBFE(x, k, w)
	if inst.op == .BAND {
		for side in 0..<2 {
			inner_val, is_val := args[side].(ir.Value_Id)
			if !is_val { continue }
			field_mask, mask_ok := opt_splat_value(mod, args[1 - side])
			if !mask_ok { continue }
			field_mask &= mask_all
			if field_mask == 0 || field_mask == mask_all || (field_mask & (field_mask + 1)) != 0 { continue }
			w := u64(bits.count_ones(field_mask))
			inner := ir.inst_get(function, ir.value_get(function, inner_val).inst)
			if inner == nil || inner.op != .USHR || inner.type != inst.type { continue }
			inner_args, _ := ir.inst_operands(function, inner^)
			if len(inner_args) != 2 { continue }
			x := opt_resolve(replacements[:], inner_args[0])
			if operand_type(mod, function, x) != inst.type { continue }
			k, k_ok := opt_splat_value(mod, opt_resolve(replacements[:], inner_args[1]))
			if !k_ok || k == 0 || k >= bit_width || w == 0 || k + w > bit_width { continue }
			u32_type := ir.type_intern(&mod.types, ir.Scalar.U32)
			offset_c := opt_constant(mod, u32_type, {k})
			width_c := opt_constant(mod, u32_type, {w})
			if offset_c == nil || width_c == nil { continue }
			new_args := [3]ir.Operand{x, offset_c, width_c}
			opt_replace_inst(function, block, slot^, id, .UBFE, new_args[:], inst.math, inst.math_policy, use_counts[:])
			return
		}
		return
	}

	// Pattern 1b/1c: USHR(ISHL(x, l), r) -> UBFE, ISHR(ISHL(x, l), r) -> IBFE
	if inst.op == .USHR || inst.op == .ISHR {
		inner_val, is_val := args[0].(ir.Value_Id)
		r, r_ok := opt_splat_value(mod, args[1])
		if is_val && r_ok && r < bit_width {
			inner := ir.inst_get(function, ir.value_get(function, inner_val).inst)
			if inner != nil && inner.op == .ISHL && inner.type == inst.type {
				inner_args, _ := ir.inst_operands(function, inner^)
				if len(inner_args) == 2 {
					x := opt_resolve(replacements[:], inner_args[0])
					l, l_ok := opt_splat_value(mod, opt_resolve(replacements[:], inner_args[1]))
					if operand_type(mod, function, x) == inst.type && l_ok && l > 0 && r >= l && r < bit_width {
						offset := r - l
						width := bit_width - r
						u32_type := ir.type_intern(&mod.types, ir.Scalar.U32)
						offset_c := opt_constant(mod, u32_type, {offset})
						width_c := opt_constant(mod, u32_type, {width})
						if offset_c != nil && width_c != nil {
							bfe_op: ir.Op = .UBFE if inst.op == .USHR else .IBFE
							new_args := [3]ir.Operand{x, offset_c, width_c}
							opt_replace_inst(function, block, slot^, id, bfe_op, new_args[:], inst.math, inst.math_policy, use_counts[:])
							return
						}
					}
				}
			}
		}
		return
	}

	// Power-of-2 strength reduction:
	// UDIV(x, 2^k) -> USHR(x, k)
	// UREM(x, 2^k) -> BAND(x, 2^k - 1)
	// IMUL(x, 2^k) -> ISHL(x, k)
	if inst.op == .UDIV || inst.op == .UREM {
		divisor, ok := opt_splat_value(mod, args[1])
		if !ok { return }
		divisor &= mask_all
		shift, is_pow2 := opt_pow2_shift(divisor)
		if !is_pow2 || shift == 0 { return }
		right_type := operand_type(mod, function, args[1])
		if inst.op == .UDIV {
			shift_c := opt_splat_constant(mod, right_type, shift)
			if shift_c == nil { return }
			new_args := [2]ir.Operand{args[0], shift_c}
			opt_replace_inst(function, block, slot^, id, .USHR, new_args[:], inst.math, inst.math_policy, use_counts[:])
		} else {
			mask_c := opt_splat_constant(mod, right_type, divisor - 1)
			if mask_c == nil { return }
			new_args := [2]ir.Operand{args[0], mask_c}
			opt_replace_inst(function, block, slot^, id, .BAND, new_args[:], inst.math, inst.math_policy, use_counts[:])
		}
		return
	}
	if inst.op == .IMUL {
		for side in 0..<2 {
			factor, ok := opt_splat_value(mod, args[side])
			if !ok { continue }
			factor &= mask_all
			if info.class == .Sint && factor >= (u64(1) << (bit_width - 1)) { continue }
			shift, is_pow2 := opt_pow2_shift(factor)
			if !is_pow2 || shift == 0 { continue }
			x := args[1 - side]
			if operand_type(mod, function, x) != inst.type { continue }
			const_type := operand_type(mod, function, args[side])
			shift_c := opt_splat_constant(mod, const_type, shift)
			if shift_c == nil { continue }
			new_args := [2]ir.Operand{x, shift_c}
			opt_replace_inst(function, block, slot^, id, .ISHL, new_args[:], inst.math, inst.math_policy, use_counts[:])
			return
		}
	}
}

@(private)
opt_algebra :: proc(mod: ^ir.Module, function: ^ir.Function, inst: ir.Inst, args: []ir.Operand) -> ir.Operand {
	if inst.op == .SELECT && args[1] == args[2] { return args[1] }
	if inst.op == .CONSTRUCT && len(args) >= 2 {
		src: ir.Operand
		matched := true
		for arg, idx in args {
			val, is_val := arg.(ir.Value_Id)
			if !is_val { matched = false; break }
			ex := ir.inst_get(function, ir.value_get(function, val).inst)
			if ex == nil || ex.op != .EXTRACT { matched = false; break }
			ex_args, ex_ok := ir.inst_operands(function, ex^)
			if !ex_ok || len(ex_args) != 2 { matched = false; break }
			lane, lane_ok := static_index(mod, ex_args[1])
			if !lane_ok || lane != u64(idx) { matched = false; break }
			if idx == 0 {
				src = ex_args[0]
			} else if ex_args[0] != src {
				matched = false; break
			}
		}
		if matched && src != nil && operand_type(mod, function, src) == inst.type {
			return src
		}
	}
	if inst.op == .EXTRACT {
		forwarded, _ := opt_extract_forward(mod, function, inst, args)
		return forwarded
	}
	if inst.op == .INEG || inst.op == .FNEG || inst.op == .BNOT {
		if value, ok := args[0].(ir.Value_Id); ok {
			inner := ir.inst_get(function, ir.value_get(function, value).inst)
			if inner != nil && inner.op == inst.op {
				operands, _ := ir.inst_operands(function, inner^)
				return operands[0]
			}
		}
	}
	if len(args) != 2 { return nil }
	left, right := args[0], args[1]
	flags := ir.math_flags_resolve(inst.math_policy, inst.math, function.math)
	zero_left, zero_right := opt_splat_is(mod, left, 0), opt_splat_is(mod, right, 0)
	#partial switch inst.op {
	case .IADD, .BOR, .BXOR:
		if zero_left { return right }
		if zero_right { return left }
	case .FADD:
		if .No_NaN in flags && .No_Signed_Zero in flags {
			if zero_left { return right }
			if zero_right { return left }
		}
	case .ISUB:
		if left == right { return opt_zero(mod, inst.type) }
		if zero_right { return left }
	case .FSUB:
		if left == right && .No_NaN in flags && .No_Inf in flags { return opt_zero(mod, inst.type) }
	case .IMUL, .BAND:
		if zero_left || zero_right { return opt_zero(mod, inst.type) }
		if inst.op == .IMUL {
			if opt_splat_is(mod, left, 1) { return right }
			if opt_splat_is(mod, right, 1) { return left }
		}
	case .UDIV:
		if opt_splat_is(mod, right, 1) { return left }
	case .UREM:
		if opt_splat_is(mod, right, 1) { return opt_zero(mod, inst.type) }
	case .FMUL:
		if .No_NaN in flags {
			if (zero_left || zero_right) && .No_Signed_Zero in flags && .No_Inf in flags { return opt_zero(mod, inst.type) }
			scalar, _ := opt_shape(mod, inst.type)
			one: u64
			#partial switch scalar {
			case .F16: one = 0x3c00
			case .F32: one = 0x3f800000
			case .F64: one = 0x3ff0000000000000
			case: return nil
			}
			if opt_splat_is(mod, left, one) { return right }
			if opt_splat_is(mod, right, one) { return left }
		}
	case .ISHL, .ISHR, .USHR:
		if zero_right { return left }
	}
	return nil
}

@(private)
opt_is_readonly_pointer :: proc(mod: ^ir.Module, function: ^ir.Function, pointer: ir.Operand) -> bool {
	if mod == nil { return false }
	current := pointer
	for steps := 0; steps < 64; steps += 1 {
		value, ok := current.(ir.Value_Id)
		if !ok { return false }
		inst := ir.inst_get(function, ir.value_get(function, value).inst)
		if inst == nil { return false }
		#partial switch inst.op {
		case .ACCESS:
			args, _ := ir.inst_operands(function, inst^)
			if len(args) == 0 { return false }
			current = args[0]
		case .GLOBAL:
			args, _ := ir.inst_operands(function, inst^)
			if len(args) != 1 { return false }
			global_id, is_global := args[0].(ir.Global_Id)
			if !is_global { return false }
			global, found := ir.global_get(mod, global_id)
			if !found { return false }
			#partial switch _ in global.binding {
			case ir.Constant_Binding, ir.Immediate_Binding:
				return true
			case ir.Storage_Binding:
				return global.access == .Read
			}
			return false
		case:
			return false
		}
	}
	return false
}

@(private)
opt_cse_readonly_loads :: proc(mod: ^ir.Module, function: ^ir.Function, cfg: Opt_CFG, scratch: mem.Allocator) {
	if mod == nil { return }
	Key :: struct {pointer: ir.Operand, type: ir.Type_Id}
	Candidate :: struct {id: ir.Inst_Id, block: ir.Block_Id, next: int}
	seen := make(map[Key]int, scratch)
	nodes := make([dynamic]Candidate, scratch)
	append(&nodes, Candidate{})
	replacements := make([]ir.Operand, len(function.values)+1, scratch)
	for block in cfg.order {
		for id in ir.block_get(function, block).instructions {
			inst := ir.inst_get(function, id)
			if inst == nil || inst.op != .LOAD || inst.result == 0 || inst.secondary_result != 0 { continue }
			args, _ := ir.inst_operands(function, inst^)
			if len(args) != 1 { continue }
			pointer := opt_resolve(replacements, args[0])
			args[0] = pointer
			if !opt_is_readonly_pointer(mod, function, pointer) { continue }
			key := Key{pointer = pointer, type = inst.type}
			head := seen[key]
			for cursor := head; cursor != 0; cursor = nodes[cursor].next {
				candidate := nodes[cursor]
				if !opt_dominates(cfg, candidate.block, block) { continue }
				first := ir.inst_get(function, candidate.id)
				replacements[inst.result] = first.result
				ir.inst_erase(function, id)
				break
			}
			if !inst.tombstone {
				seen[key] = len(nodes)
				append(&nodes, Candidate{id, block, head})
			}
		}
	}
	opt_rewrite(function, replacements)
}

@(private)
opt_operand_rank :: proc(op: ir.Operand) -> (kind: u8, val: u64) {
	switch v in op {
	case nil:                return 0, 0
	case ir.Value_Id:        return 1, u64(v)
	case ir.Const_Id:        return 2, u64(v)
	case ir.Global_Id:       return 3, u64(v)
	case ir.Func_Id:         return 4, u64(v)
	case ir.Type_Id:         return 5, u64(v)
	case ir.Context_Kind:    return 6, u64(v)
	case ir.Execution_Scope: return 7, u64(v)
	case ir.Memory_Order:    return 8, u64(v)
	case ir.Literal_Operand: return 9, u64(v)
	case ir.Op:              return 10, u64(v)
	}
	return 255, 0
}

@(private)
opt_operand_key_less :: proc(a, b: ir.Operand) -> bool {
	ak, av := opt_operand_rank(a)
	bk, bv := opt_operand_rank(b)
	return ak < bk || (ak == bk && av < bv)
}

@(private)
opt_cse :: proc(function: ^ir.Function, cfg: Opt_CFG, scratch: mem.Allocator) {
	Key :: struct {op: ir.Op, type, secondary: ir.Type_Id, math: ir.Math_Flags, count: int, prefix: [4]ir.Operand}
	Candidate :: struct {id: ir.Inst_Id, block: ir.Block_Id, next: int}
	seen := make(map[Key]int, scratch)
	nodes := make([dynamic]Candidate, scratch)
	append(&nodes, Candidate{})
	replacements := make([]ir.Operand, len(function.values)+1, scratch)
	for block in cfg.order {
		for id in ir.block_get(function, block).instructions {
			inst := ir.inst_get(function, id)
			if inst == nil || inst.result == 0 || !instruction_pure(inst^) { continue }
			#partial switch inst.op {
			case .UNDEF, .ALLOCA, .LOAD, .IMGLOAD, .SAMPLELOD, .GATHER, .SPARSESAMPLELOD, .SPARSEGATHER,
			     .SAMPLECMPLOD, .GATHERCMP, .SPARSESAMPLECMPLOD, .SPARSEGATHERCMP:
				continue
			}
			args, _ := ir.inst_operands(function, inst^)
			for &arg in args { arg = opt_resolve(replacements, arg) }
			info := ir.op_info(inst.op)
			lo := 1 if info.encoding == .TYPED else 0
			hi := lo + 1
			commutes := info.commutes && len(args) == hi + 1
			math := ir.math_flags_resolve(inst.math_policy, inst.math, function.math)
			key := Key{op = inst.op, type = inst.type, secondary = inst.secondary_type, math = math, count = len(args)}
			copy(key.prefix[:], args)
			if commutes && opt_operand_key_less(key.prefix[hi], key.prefix[lo]) {
				key.prefix[lo], key.prefix[hi] = key.prefix[hi], key.prefix[lo]
			}
			head := seen[key]
			for cursor := head; cursor != 0; cursor = nodes[cursor].next {
				candidate := nodes[cursor]
				if !opt_dominates(cfg, candidate.block, block) { continue }
				first := ir.inst_get(function, candidate.id)
				previous, _ := ir.inst_operands(function, first^)
				equal := slice.equal(previous, args)
				if !equal && commutes && len(previous) == len(args) {
					equal = (lo == 0 || previous[0] == args[0]) && previous[lo] == args[hi] && previous[hi] == args[lo]
				}
				if !equal { continue }
				replacements[inst.result] = first.result
				if inst.secondary_result != 0 { replacements[inst.secondary_result] = first.secondary_result }
				ir.inst_erase(function, id)
				break
			}
			if !inst.tombstone {
				seen[key] = len(nodes)
				append(&nodes, Candidate{id, block, head})
			}
		}
	}
	opt_rewrite(function, replacements)
}

@(private)
opt_prune_calls :: proc(function: ^ir.Function, dead_args: [][]bool) {
	for &inst in function.instructions {
		if inst.tombstone || inst.op != .CALL { continue }
		args, _ := ir.inst_operands(function, inst)
		dead := dead_args[args[0].(ir.Func_Id)]
		if len(dead) == 0 { continue }
		count := 1
		for arg, index in args[1:] {
			if index < len(dead) && dead[index] { continue }
			args[count] = arg
			count += 1
		}
		inst.operands.count = count
	}
}

@(private)
opt_prune_params :: proc(mod: ^ir.Module, function: ^ir.Function, live: []bool, allocator: mem.Allocator) -> []bool {
	block := ir.block_get(function, function.entry)
	signature := ir.type_get(&mod.types, function.signature).(ir.Signature)
	dead := make([]bool, len(signature.params), allocator)
	for param, index in block.params[:len(dead)] { dead[index] = !live[param.value] }
	if !slice.contains(dead, true) { return nil }
	params := make([]ir.Type_Id, len(dead), allocator)
	const_params := signature.const_params
	signature.const_params = {}
	count := 0
	for param, index in block.params {
		if index < len(dead) {
			if dead[index] {
				function.values[param.value-1] = {}
				continue
			}
			if index < ir.MAX_CONST_PARAMS && index in const_params { signature.const_params += {count} }
			params[count] = param.type
		}
		function.values[param.value-1].param = count
		block.params[count] = param
		count += 1
	}
	resize(&block.params, count)
	signature.params = params[:count-len(signature.contexts)]
	function.signature = ir.type_intern(&mod.types, signature)
	return dead
}

@(private)
opt_local_root :: proc(function: ^ir.Function, operand: ir.Operand) -> ir.Value_Id {
	pointer := operand
	for steps := 0; steps <= len(function.values); steps += 1 {
		value, ok := pointer.(ir.Value_Id)
		if !ok { return 0 }
		inst := ir.inst_get(function, ir.value_get(function, value).inst)
		if inst == nil { return 0 }
		if inst.op == .ALLOCA { return value }
		if inst.op != .ACCESS { return 0 }
		args, _ := ir.inst_operands(function, inst^)
		pointer = args[0]
	}
	return 0
}

@(private)
opt_simplify_phis :: proc(function: ^ir.Function, cfg: Opt_CFG, scratch: mem.Allocator) -> bool {
	incoming := make([][dynamic]^ir.Edge, len(function.blocks)+1, scratch)
	for &block in function.blocks {
		for &edge in block.edges {
			if len(edge.arguments) == 0 { continue }
			incoming[edge.target].allocator = scratch
			append(&incoming[edge.target], &edge)
		}
	}
	replacements := make([]ir.Operand, len(function.values)+1, scratch)
	any_changed := false
	for {
		round_changed := false
		for block_id in cfg.order[1:] {
			block := ir.block_get(function, block_id)
			if len(block.params) == 0 { continue }
			edges := incoming[block_id]
			if len(edges) == 0 { continue }
			keep := 0
			for param, slot in block.params {
				val := param.value
				unique: ir.Operand
				trivial := true
				for edge in edges {
					arg := opt_resolve(replacements, edge.arguments[slot])
					if v, is_v := arg.(ir.Value_Id); is_v && v == val { continue }
					if unique == nil {
						unique = arg
					} else if unique != arg {
						trivial = false
						break
					}
				}
				if trivial && unique != nil {
					replacements[val] = unique
					round_changed = true
					any_changed = true
					continue
				}
				function.values[val-1].param = keep
				block.params[keep] = param
				for edge in edges { edge.arguments[keep] = edge.arguments[slot] }
				keep += 1
			}
			resize(&block.params, keep)
			for edge in edges { edge.arguments = edge.arguments[:keep] }
		}
		if !round_changed { break }
	}
	if any_changed {
		opt_rewrite(function, replacements)
		for rep, idx in replacements[1:] {
			if rep != nil { function.values[idx] = {} }
		}
	}
	return any_changed
}

@(private)
opt_dce :: proc(function: ^ir.Function, scratch: mem.Allocator) -> []bool {
	live := make([]bool, len(function.instructions)+1, scratch)
	values := make([]bool, len(function.values)+1, scratch)
	work := make([dynamic]ir.Operand, scratch)
	stores := make(map[ir.Value_Id][dynamic]ir.Inst_Id, scratch)
	for inst, index in function.instructions {
		if inst.tombstone || instruction_pure(inst) { continue }
		id := ir.Inst_Id(index+1)
		args, _ := ir.inst_operands(function, inst)
		if inst.op == .STORE {
			if local := opt_local_root(function, args[0]); local != 0 {
				if local not_in stores { stores[local] = make([dynamic]ir.Inst_Id, scratch) }
				append(&stores[local], id)
				continue
			}
		}
		live[id] = true
		append(&work, ..args)
	}
	incoming := make([][dynamic]^ir.Edge, len(function.blocks)+1, scratch)
	for &block in function.blocks {
		for &edge in block.edges {
			if len(edge.arguments) == 0 { continue }
			incoming[edge.target].allocator = scratch
			append(&incoming[edge.target], &edge)
		}
	}
	for len(work) != 0 {
		value, ok := pop(&work).(ir.Value_Id)
		if !ok || values[value] { continue }
		values[value] = true
		def := ir.value_get(function, value)
		if def.inst == 0 {
			for edge in incoming[def.block] { append(&work, edge.arguments[def.param]) }
			continue
		}
		if live[def.inst] { continue }
		live[def.inst] = true
		inst := ir.inst_get(function, def.inst)
		args, _ := ir.inst_operands(function, inst^)
		append(&work, ..args)
		if inst.op == .ALLOCA {
			for store in stores[value] {
				live[store] = true
				operands, _ := ir.inst_operands(function, ir.inst_get(function, store)^)
				append(&work, ..operands)
			}
		}
	}
	for &block, index in function.blocks {
		if ir.Block_Id(index+1) == function.entry || len(block.params) == 0 { continue }
		count := 0
		for param, slot in block.params {
			if !values[param.value] {
				function.values[param.value-1] = {}
				continue
			}
			function.values[param.value-1].param = count
			block.params[count] = param
			for edge in incoming[index+1] { edge.arguments[count] = edge.arguments[slot] }
			count += 1
		}
		resize(&block.params, count)
		for edge in incoming[index+1] { edge.arguments = edge.arguments[:count] }
	}
	for keep, index in live[1:] {
		if !keep { ir.inst_erase(function, ir.Inst_Id(index+1)) }
	}
	return values
}

@(private)
opt_global_dce :: proc(mod: ^ir.Module, entry: ir.Func_Id) {
	arena: mem.Dynamic_Arena
	mem.dynamic_arena_init(&arena, context.allocator, context.allocator)
	defer mem.dynamic_arena_destroy(&arena)
	scratch := mem.dynamic_arena_allocator(&arena)
	functions := make([]ir.Func_Id, len(mod.functions)+1, scratch)
	globals := make([]ir.Global_Id, len(mod.globals)+1, scratch)
	work := make([dynamic]ir.Func_Id, scratch)
	append(&work, entry)
	functions[entry] = 1
	for at := 0; at < len(work); at += 1 {
		function := ir.function_get(mod, work[at])
		for inst in function.instructions {
			if inst.tombstone { continue }
			if template, ok := inst.template.?; ok && functions[template.callee] == 0 {
				functions[template.callee] = 1
				append(&work, template.callee)
			}
			args, _ := ir.inst_operands(function, inst)
			for arg in args { opt_mark_global(arg, functions, globals, &work) }
		}
		for block in function.blocks {
			for edge in block.edges {
				for arg in edge.arguments { opt_mark_global(arg, functions, globals, &work) }
			}
		}
	}
	specs := make(map[ir.Spec_Const_Id]bool, scratch)
	for constant in mod.constants.items {
		if id, ok := constant.value.(ir.Spec_Const_Id); ok { specs[id] = true }
	}
	for point in mod.entry_points {
		if functions[point.function] == 0 { continue }
		for dimension in point.workgroup_size {
			if id, ok := dimension.(ir.Spec_Const_Id); ok { specs[id] = true }
		}
	}
	count := 0
	for function, index in mod.functions {
		if functions[index+1] == 0 { continue }
		mod.functions[count] = function
		count += 1
		functions[index+1] = ir.Func_Id(count)
	}
	resize(&mod.functions, count)
	count = 0
	for global, index in mod.globals {
		binding, _ := global.binding.(ir.Spec_Const_Binding)
		if globals[index+1] == 0 && !specs[binding.id] { continue }
		mod.globals[count] = global
		count += 1
		globals[index+1] = ir.Global_Id(count)
	}
	resize(&mod.globals, count)

	for function in mod.functions {
		for &inst in function.instructions {
			if inst.tombstone { continue }
			if template, ok := inst.template.?; ok {
				inst.template = ir.Template_Call{functions[template.callee], template.arguments}
			}
			args, _ := ir.inst_operands(function, inst)
			for &arg in args { opt_remap_global(&arg, functions, globals) }
		}
		for &block in function.blocks {
			for &edge in block.edges {
				for &arg in edge.arguments { opt_remap_global(&arg, functions, globals) }
			}
		}
	}
	count = 0
	for point in mod.entry_points {
		if functions[point.function] == 0 { continue }
		next := point
		next.function = functions[point.function]
		mod.entry_points[count] = next
		count += 1
	}
	resize(&mod.entry_points, count)
	count = 0
	for export in mod.exports {
		next := export
		#partial switch id in export.target {
		case ir.Func_Id:
			if functions[id] == 0 { continue }
			next.target = functions[id]
		case ir.Global_Id:
			if globals[id] == 0 { continue }
			next.target = globals[id]
		}
		mod.exports[count] = next
		count += 1
	}
	resize(&mod.exports, count)
}

@(private)
opt_mark_global :: proc(arg: ir.Operand, functions: []ir.Func_Id, globals: []ir.Global_Id, work: ^[dynamic]ir.Func_Id) {
	#partial switch id in arg {
	case ir.Func_Id:
		if functions[id] == 0 {
			functions[id] = 1
			append(work, id)
		}
	case ir.Global_Id:
		globals[id] = 1
	}
}

@(private)
opt_remap_global :: proc(arg: ^ir.Operand, functions: []ir.Func_Id, globals: []ir.Global_Id) {
	#partial switch id in arg^ {
	case ir.Func_Id: arg^ = functions[id]
	case ir.Global_Id: arg^ = globals[id]
	}
}
