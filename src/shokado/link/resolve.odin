package link

import "core:math"
import "core:mem"
import "core:slice"
import "../ir"

Feature_Value :: union {bool, string, i64, u64, f64}

// Field is empty for a scalar or enum feature. String values name enum members.
Feature_Binding :: struct {
	module: ir.Module_Id,
	feature, field: string,
	value: Feature_Value,
}

// Entry selects a function or entry export by name. An empty entry selects the
// sole declared entry point. Export_Name overrides the selected export name.
// A zero Budget uses the default instruction budget.
Link_Options :: struct {
	entry, export_name: string,
	features: []Feature_Binding,
	budget: int,
}

@(private)
Remap :: struct {
	source, target: ^ir.Module,
	diagnostics: ^ir.Diagnostics,
	scratch: mem.Allocator,
	anonymous: ir.Module_Id,
	concrete: bool,
	failed: bool,
	// Dense remap tables indexed by source id (zero = unvisited,
	// max = in progress); source ids are bounded by the source tables.
	types: []ir.Type_Id,
	constants: []ir.Const_Id,
	expressions: []ir.Expr_Id,
	spans: []ir.Span_Id,
	bindings: map[ir.Type_Id]ir.Generic_Arg,
	// Constant operands bound to the function being specialized's `const` value
	// parameters, in parameter order (target-module constants, zero where
	// unbound). An array count or vector lane named by a `const` parameter is
	// a Generic_Param owned by CONST_PARAM_OWNER_MASK with the parameter
	// position in its low bits, not a generic: it resolves through these.
	const_arguments: []ir.Const_Id,
	// Target result types of calls in the function being specialized, keyed by
	// the source result type. A result type may name an array count by the
	// callee's own `const` parameter, which only the callee's instantiation
	// resolves; recorded at each call site (and by a pre-scan) so other uses
	// of that type in this function, such as the result variable's ALLOCA,
	// resolve to the same concrete type.
	result_types: map[ir.Type_Id]ir.Type_Id,
	globals: []ir.Global_Id,
	features: []ir.Feature_Id,
	functions: []ir.Func_Id,
	active_globals: []bool,
	active_functions: []bool,
}

@(private)
remap_init :: proc(source, target: ^ir.Module, diagnostics: ^ir.Diagnostics, scratch: mem.Allocator) -> Remap {
	return {
		source = source, target = target, diagnostics = diagnostics, scratch = scratch,
		types = make([]ir.Type_Id, len(source.types.items) + 1, scratch),
		constants = make([]ir.Const_Id, len(source.constants.items) + 1, scratch),
		expressions = make([]ir.Expr_Id, len(source.constants.expressions) + 1, scratch),
		spans = make([]ir.Span_Id, len(source.spans) + 1, scratch),
	}
}

@(private)
remap_error :: proc(remap: ^Remap, span: ir.Span_Id, message: string) {
	if !remap.failed {
		ir.diagnostic_add(remap.diagnostics, .Error, ir.span_get(remap.source, span), message)
	}
	remap.failed = true
}

@(private)
lookup :: proc(ids: []$Handle, id: Handle) -> Handle {
	if u64(id) >= u64(len(ids)) { return 0 }
	return ids[id]
}

@(private)
remap_name :: proc(remap: ^Remap, id: ir.Name_Id) -> ir.Name_Id {
	return ir.name_intern(remap.target, ir.name_get(remap.source, id))
}

@(private)
remap_span :: proc(remap: ^Remap, id: ir.Span_Id) -> ir.Span_Id {
	if id == 0 { return 0 }
	if int(id) < len(remap.spans) {
		if result := remap.spans[id]; result != 0 { return result }
		result := ir.span_add(remap.target, ir.span_get(remap.source, id))
		remap.spans[id] = result
		return result
	}
	return ir.span_add(remap.target, ir.span_get(remap.source, id))
}

@(private)
remap_nominal :: proc(remap: ^Remap, identity: ir.Nominal_Id) -> ir.Nominal_Id {
	if identity.module == 0 && !remap.concrete { return {remap.anonymous, identity.decl} }
	return identity
}

// Mirrors bento.CONST_PARAM_OWNER: marks a Generic_Param that stands for a
// `const` parameter, with the parameter's position in the low bits.
@(private)
CONST_PARAM_OWNER_MASK :: ir.Decl_Id(0x8000_0000)

@(private)
const_param_position :: proc(param: ir.Generic_Param) -> (int, bool) {
	if param.owner.decl & CONST_PARAM_OWNER_MASK == 0 { return 0, false }
	return int(param.owner.decl & ~CONST_PARAM_OWNER_MASK), true
}

// const_length resolves a count named by a `const` parameter Generic_Param to
// the concrete length bound for the function being specialized.
@(private)
const_length :: proc(remap: ^Remap, count: ir.Type_Id) -> (u64, bool) {
	param, ok := ir.type_get(&remap.source.types, count).(ir.Generic_Param)
	if !ok { return 0, false }
	position, is_const := const_param_position(param)
	if !is_const || position >= len(remap.const_arguments) || remap.const_arguments[position] == 0 { return 0, false }
	return array_length(remap, remap.const_arguments[position])
}

// const_argument_id returns the target constant bound to the `const` parameter
// a count names, when the function being specialized received one.
@(private)
const_argument_id :: proc(remap: ^Remap, count: ir.Type_Id) -> (ir.Const_Id, bool) {
	param, ok := ir.type_get(&remap.source.types, count).(ir.Generic_Param)
	if !ok { return 0, false }
	position, is_const := const_param_position(param)
	if !is_const || position >= len(remap.const_arguments) { return 0, false }
	return remap.const_arguments[position], remap.const_arguments[position] != 0
}

@(private)
remap_type :: proc(remap: ^Remap, id: ir.Type_Id) -> ir.Type_Id {
	if id == 0 || remap.failed { return 0 }
	if int(id) < len(remap.types) {
		if result := remap.types[id]; result != 0 {
			if result == max(ir.Type_Id) { remap_error(remap, 0, "recursive type reference during linking"); return 0 }
			return result
		}
	} else if mapped, ok := remap.result_types[id]; ok && mapped != 0 {
		return mapped
	}
	if mapped, ok := remap.result_types[id]; ok && mapped != 0 { return mapped }
	if int(id) < len(remap.types) { remap.types[id] = max(ir.Type_Id) }
	result := remap_type_inner(remap, ir.type_get(&remap.source.types, id), id)
	if int(id) < len(remap.types) { remap.types[id] = result }
	else if result != 0 && remap.result_types == nil { remap.result_types = make(map[ir.Type_Id]ir.Type_Id, remap.scratch); remap.result_types[id] = result }
	if result == 0 { remap_error(remap, 0, "could not resolve type during linking") }
	return result
}

@(private)
remap_type_inner :: proc(remap: ^Remap, input: ir.Type, id: ir.Type_Id) -> ir.Type_Id {
	type := input
	#partial switch &data in type {
	case ir.Vector: data.element = remap_type(remap, data.element)
	case ir.Matrix: data.element = remap_type(remap, data.element)
	case ir.Generic_Vector:
		data.element = remap_type(remap, data.element)
		if generic, bound := remap.bindings[data.lanes].(ir.Const_Id); bound {
			length, ok := array_length(remap, generic)
			if !ok || length < 2 || length > 4 { return 0 }
			return ir.type_intern(&remap.target.types, ir.Vector{data.element, u8(length)})
		}
		if remap.concrete {
			if length, ok := const_length(remap, data.lanes); ok && length >= 2 && length <= 4 {
				return ir.type_intern(&remap.target.types, ir.Vector{data.element, u8(length)})
			}
			return 0
		}
		data.lanes = remap_type(remap, data.lanes)
	case ir.Generic_Matrix:
		data.element = remap_type(remap, data.element)
		if remap.concrete {
			columns, rows: u8
			for dimension, index in ([2]ir.Generic_Count{data.columns, data.rows}) {
				size: u64
				switch value in dimension {
				case u8: size = u64(value)
				case ir.Type_Id:
					if bound, is_bound := remap.bindings[value].(ir.Const_Id); is_bound {
						size, _ = array_length(remap, bound)
					} else {
						size, _ = const_length(remap, value)
					}
				}
				if size < 2 || size > 4 { return 0 }
				if index == 0 { columns = u8(size) } else { rows = u8(size) }
			}
			return ir.type_intern(&remap.target.types, ir.Matrix{data.element, columns, rows})
		}
		if columns, ok := data.columns.(ir.Type_Id); ok { data.columns = remap_type(remap, columns) }
		if rows, ok := data.rows.(ir.Type_Id); ok { data.rows = remap_type(remap, rows) }
	case ir.Generic_Ref:
		data.target = remap_type(remap, data.target)
		data.space = remap_type(remap, data.space)
	case ir.Array:
		data.element = remap_type(remap, data.element)
		#partial switch count in data.count {
		case ir.Type_Id:
			if remap.concrete {
				constant, bound := remap.bindings[count].(ir.Const_Id)
				if !bound { constant, bound = const_argument_id(remap, count) }
				if !bound || constant == 0 { return 0 }
				length, ok := array_length(remap, constant)
				if !ok { return 0 }
				data.count = length
			} else {
				data.count = remap_type(remap, count)
			}
		case ir.Expr_Id:
			if remap.concrete {
				length, ok := array_length(remap, evaluate_feature(remap, count))
				if !ok { return 0 }
				data.count = length
			} else {
				data.count = remap_expression(remap, count)
			}
		}
	case ir.Ref: data.target = remap_type(remap, data.target)
	case ir.Resource: data.texel = remap_type(remap, data.texel)
	case ir.Struct:
		data.identity = remap_nominal(remap, data.identity)
		data.name = remap_name(remap, data.name)
		if remap.concrete && data.feature != 0 && !feature_enabled(remap, data.feature) {
			remap_error(remap, 0, "reference to a disabled feature type")
			return 0
		}
		data.feature = lookup(remap.features, data.feature)
		fields := make([]ir.Field, len(data.fields), remap.scratch)
		count := 0
		for field in data.fields {
			if remap.concrete && field.feature != 0 && !feature_enabled(remap, field.feature) { continue }
			fields[count] = {remap_name(remap, field.name), remap_type(remap, field.type),
				lookup(remap.features, field.feature), field.context_kind}
			count += 1
		}
		data.fields = fields[:count]
		data.arguments = slice.clone(data.arguments, remap.scratch)
		for &arg in data.arguments { arg = remap_argument(remap, arg) }
	case ir.Enum:
		data.identity = remap_nominal(remap, data.identity)
		data.name = remap_name(remap, data.name)
		data.base = remap_type(remap, data.base)
		data.members = slice.clone(data.members, remap.scratch)
		for &member in data.members { member.name = remap_name(remap, member.name) }
	case ir.Domain:
		data.identity = remap_nominal(remap, data.identity)
		data.name = remap_name(remap, data.name)
		data.underlying = remap_type(remap, data.underlying)
	case ir.Generic_Param:
		if remap.concrete {
			result, _ := remap.bindings[id].(ir.Type_Id)
			return result
		}
		data.owner = remap_nominal(remap, data.owner)
		if constraint, ok := data.constraint.(ir.Type_Id); ok { data.constraint = remap_type(remap, constraint) }
	case ir.Signature:
		data.params = slice.clone(data.params, remap.scratch)
		data.contexts = slice.clone(data.contexts, remap.scratch)
		for &param in data.params { param = remap_type(remap, param) }
		for &param in data.contexts { param.type = remap_type(remap, param.type) }
		data.result = remap_type(remap, data.result)
		data.second = remap_type(remap, data.second)
		if remap.concrete {
			data.generics = nil
			data.compile_time = false
		} else {
			data.generics = slice.clone(data.generics, remap.scratch)
			for &param in data.generics { param = remap_type(remap, param) }
		}
	}
	return ir.type_intern(&remap.target.types, type)
}

@(private)
remap_argument :: proc(remap: ^Remap, arg: ir.Generic_Arg) -> ir.Generic_Arg {
	switch id in arg {
	case nil: return nil
	case ir.Type_Id:
		if bound, ok := remap.bindings[id]; ok { return bound }
		if remap.concrete {
			if constant, is_const_param := const_argument_id(remap, id); is_const_param {
				return constant
			}
		}
		return remap_type(remap, id)
	case ir.Const_Id: return remap_constant(remap, id)
	case ir.Expr_Id:
		if remap.concrete { return evaluate_feature(remap, id) }
		return remap_expression(remap, id)
	}
	return nil
}

@(private)
remap_constant :: proc(remap: ^Remap, id: ir.Const_Id) -> ir.Const_Id {
	if id == 0 || remap.failed { return 0 }
	if int(id) < len(remap.constants) {
		if result := remap.constants[id]; result != 0 {
			if result == max(ir.Const_Id) { remap_error(remap, 0, "recursive constant reference during linking"); return 0 }
			return result
		}
		remap.constants[id] = max(ir.Const_Id)
	}
	constant := ir.const_get(&remap.source.constants, id)
	type := remap_type(remap, constant.type)
	result: ir.Const_Id
	if expr, ok := constant.value.(ir.Expr_Id); ok && remap.concrete {
		result = evaluate_feature(remap, expr, type)
		if ir.const_get(&remap.target.constants, result).type != type { result = 0 }
	} else {
		if ok { constant.value = remap_expression(remap, expr) }
		result = ir.const_intern(&remap.target.constants, &remap.target.types, type, constant.value)
	}
	if int(id) < len(remap.constants) { remap.constants[id] = result }
	if result == 0 { remap_error(remap, 0, "could not resolve constant during linking") }
	return result
}

@(private)
remap_expression :: proc(remap: ^Remap, id: ir.Expr_Id) -> ir.Expr_Id {
	if int(id) < len(remap.expressions) {
		if result := remap.expressions[id]; result != 0 {
			if result == max(ir.Expr_Id) { return 0 }
			return result
		}
	}
	expr, ok := ir.feature_expr_get(&remap.source.constants, id)
	if !ok { return 0 }
	if expr.op != .Const_Param { expr.feature = lookup(remap.features, expr.feature) }
	for &operand in expr.operands { operand = remap_constant(remap, operand) }
	result := ir.feature_expr_intern(&remap.target.constants, expr)
	if int(id) < len(remap.expressions) { remap.expressions[id] = result if result != 0 else max(ir.Expr_Id) }
	return result
}

@(private)
literal_lane :: proc(module: ^ir.Module, id: ir.Const_Id) -> (u64, bool) {
	data, ok := ir.const_get(&module.constants, id).value.(ir.Literal)
	if !ok || len(data.lanes) != 1 { return 0, false }
	return data.lanes[0], true
}

@(private)
boolean_literal :: proc(module: ^ir.Module, id: ir.Const_Id) -> (bool, bool) {
	constant := ir.const_get(&module.constants, id)
	scalar, ok := ir.type_get(&module.types, constant.type).(ir.Scalar)
	if !ok || ir.scalar_info(scalar).class != .Bool { return false, false }
	value, known := literal_lane(module, id)
	return value != 0, known
}

@(private)
intern_lane :: proc(module: ^ir.Module, type: ir.Type_Id, lane: u64) -> ir.Const_Id {
	lanes := make([]u64, 1)
	defer delete(lanes)
	lanes[0] = lane
	return ir.const_intern(&module.constants, &module.types, type, ir.Literal{lanes})
}

@(private)
signed_lane :: proc(lane: u64, bits: u8) -> i64 {
	shift := 64 - bits
	return i64(lane << shift) >> shift
}

@(private)
lane_mask :: proc(bits: u8) -> u64 {
	return max(u64) >> (64 - bits)
}

@(private)
array_length :: proc(remap: ^Remap, id: ir.Const_Id) -> (u64, bool) {
	type := ir.const_get(&remap.target.constants, id).type
	scalar, ok := ir.type_get(&remap.target.types, type).(ir.Scalar)
	value, known := literal_lane(remap.target, id)
	if !known || !ok { return 0, false }
	info := ir.scalar_info(scalar)
	return value, info.class == .Uint || (info.class == .Sint && signed_lane(value, info.bits) >= 0)
}

@(private)
feature_enabled :: proc(remap: ^Remap, id: ir.Feature_Id) -> bool {
	value, ok := boolean_literal(remap.target, feature_constant(remap, id))
	if !ok { remap_error(remap, 0, "conditional declaration requires a boolean feature") }
	return value
}

@(private)
feature_constant :: proc(remap: ^Remap, id: ir.Feature_Id) -> ir.Const_Id {
	if id == 0 || int(id) > len(remap.source.features) {
		remap_error(remap, 0, "invalid feature reference")
		return 0
	}
	feature := remap.source.features[int(id)-1]
	if feature.default_value == 0 {
		ir.diagnostic_addf(remap.diagnostics, .Error, ir.span_get(remap.source, feature.span),
			"missing required feature binding for %s", ir.name_get(remap.source, feature.name))
		remap.failed = true
		return 0
	}
	return remap_constant(remap, feature.default_value)
}

@(private)
evaluate_feature :: proc(remap: ^Remap, id: ir.Expr_Id, result_type: ir.Type_Id = 0) -> ir.Const_Id {
	expr, ok := ir.feature_expr_get(&remap.source.constants, id)
	if !ok { return 0 }
	if expr.op == .Feature { return feature_constant(remap, expr.feature) }
	if expr.op == .Const_Param {
		position := int(expr.feature)
		if position < len(remap.const_arguments) && remap.const_arguments[position] != 0 {
			return remap.const_arguments[position]
		}
		remap_error(remap, 0, "missing constant parameter value")
		return 0
	}
	#partial switch expr.op {
	case .Add, .Sub, .Mul, .Div, .Mod, .Shift_Left, .Shift_Right, .Bit_And, .Bit_Or, .Bit_Xor:
		left := remap_constant(remap, expr.operands[0])
		right := remap_constant(remap, expr.operands[1])
		left_const := ir.const_get(&remap.target.constants, left)
		scalar, scalar_ok := ir.type_get(&remap.target.types, left_const.type).(ir.Scalar)
		a, a_ok := literal_lane(remap.target, left)
		b, b_ok := literal_lane(remap.target, right)
		if !scalar_ok || !a_ok || !b_ok {
			remap_error(remap, 0, "invalid operands in constant expression")
			return 0
		}
		info := ir.scalar_info(scalar)
		is_signed := info.class == .Sint
		value: u64
		#partial switch expr.op {
		case .Add: value = a + b
		case .Sub: value = a - b
		case .Mul: value = a * b
		case .Div:
			if b == 0 { remap_error(remap, 0, "division by zero in constant expression"); return 0 }
			value = u64(signed_lane(a, info.bits) / signed_lane(b, info.bits)) if is_signed else a / b
		case .Mod:
			if b == 0 { remap_error(remap, 0, "division by zero in constant expression"); return 0 }
			value = u64(signed_lane(a, info.bits) % signed_lane(b, info.bits)) if is_signed else a % b
		case .Shift_Left: value = a << uint(b)
		case .Shift_Right:
			value = u64(signed_lane(a, info.bits) >> uint(b)) if is_signed else a >> uint(b)
		case .Bit_And: value = a & b
		case .Bit_Or: value = a | b
		case .Bit_Xor: value = a ~ b
		}
		value &= lane_mask(info.bits)
		return intern_lane(remap.target, result_type if result_type != 0 else left_const.type, value)
	}
	left := remap_constant(remap, expr.operands[0])
	condition, boolean := boolean_literal(remap.target, left)
	value: bool
	#partial switch expr.op {
	case .Feature:
	case .Select:
		if !boolean { break }
		return remap_constant(remap, expr.operands[1 if condition else 2])
	case .Not:
		if !boolean { break }
		value = !condition
	case .And, .Or:
		if !boolean { break }
		value = condition
		if (expr.op == .And && condition) || (expr.op == .Or && !condition) {
			value, boolean = boolean_literal(remap.target, remap_constant(remap, expr.operands[1]))
		}
	case .Equal, .Not_Equal:
		right := remap_constant(remap, expr.operands[1])
		left_const := ir.const_get(&remap.target.constants, left)
		right_const := ir.const_get(&remap.target.constants, right)
		_, left_literal := left_const.value.(ir.Literal)
		_, right_literal := right_const.value.(ir.Literal)
		boolean = left_literal && right_literal && left_const.type == right_const.type
		value = left == right
		if scalar, scalar_ok := ir.type_get(&remap.target.types, left_const.type).(ir.Scalar); scalar_ok && boolean {
			left_bits := left_const.value.(ir.Literal).lanes[0]
			right_bits := right_const.value.(ir.Literal).lanes[0]
			#partial switch ir.scalar_info(scalar).class {
			case .Bool: value = (left_bits != 0) == (right_bits != 0)
			case .Float:
				order, ordered := ir.float_compare(scalar, left_bits, right_bits)
				value = ordered && order == .Equal
			}
		}
		if expr.op == .Not_Equal { value = !value }
	case .Less, .Less_Equal, .Greater, .Greater_Equal:
		right := remap_constant(remap, expr.operands[1])
		left_const := ir.const_get(&remap.target.constants, left)
		right_const := ir.const_get(&remap.target.constants, right)
		a, a_ok := literal_lane(remap.target, left)
		b, b_ok := literal_lane(remap.target, right)
		scalar, scalar_ok := ir.type_get(&remap.target.types, left_const.type).(ir.Scalar)
		boolean = a_ok && b_ok && scalar_ok && left_const.type == right_const.type
		if boolean {
			info := ir.scalar_info(scalar)
			#partial switch info.class {
			case .Sint:
				sa, sb := signed_lane(a, info.bits), signed_lane(b, info.bits)
				#partial switch expr.op {
				case .Less:          value = sa < sb
				case .Less_Equal:    value = sa <= sb
				case .Greater:       value = sa > sb
				case .Greater_Equal: value = sa >= sb
				}
			case .Uint:
				#partial switch expr.op {
				case .Less:          value = a < b
				case .Less_Equal:    value = a <= b
				case .Greater:       value = a > b
				case .Greater_Equal: value = a >= b
				}
			case .Float:
				order, ordered := ir.float_compare(scalar, a, b)
				#partial switch expr.op {
				case .Less:          value = ordered && order == .Less
				case .Less_Equal:    value = ordered && (order == .Less || order == .Equal)
				case .Greater:       value = ordered && order == .Greater
				case .Greater_Equal: value = ordered && (order == .Greater || order == .Equal)
				}
			case:
				boolean = false
			}
		}
	}
	if !boolean {
		remap_error(remap, 0, "invalid operands in feature expression")
		return 0
	}
	type := result_type if result_type != 0 else ir.type_intern(&remap.target.types, ir.Scalar.B32)
	scalar, valid := ir.type_get(&remap.target.types, type).(ir.Scalar)
	if !valid || ir.scalar_info(scalar).class != .Bool {
		remap_error(remap, 0, "feature expression must have a boolean result")
		return 0
	}
	return intern_lane(remap.target, type, u64(value))
}

@(private)
binding_lane :: proc(module: ^ir.Module, type: ir.Type_Id, value: Feature_Value) -> (u64, bool) {
	if enumeration, ok := ir.type_get(&module.types, type).(ir.Enum); ok {
		for member in enumeration.members {
			if name, named := value.(string); named && name == ir.name_get(module, member.name) { return member.value, true }
			if lane, numeric := binding_lane(module, enumeration.base, value); numeric && lane == member.value {
				return lane, true
			}
		}
		return 0, false
	}
	scalar, ok := ir.type_get(&module.types, type).(ir.Scalar)
	if !ok { return 0, false }
	info := ir.scalar_info(scalar)
	switch info.class {
	case .Bool:
		flag, valid := value.(bool)
		return u64(flag), valid
	case .Sint:
		limit := u64(1) << (info.bits - 1)
		#partial switch number in value {
		case i64: return u64(number) & lane_mask(info.bits), number >= -i64(limit - 1) - 1 && number <= i64(limit - 1)
		case u64: return number, number < limit
		}
	case .Uint:
		#partial switch number in value {
		case i64: return u64(number), number >= 0 && u64(number) <= lane_mask(info.bits)
		case u64: return number, number <= lane_mask(info.bits)
		}
	case .Float:
		number, valid := value.(f64)
		if !valid { return 0, false }
		#partial switch scalar {
		case .F16: return u64(ir.f32_to_f16_bits(transmute(u32)f32(number))), math.is_nan(number) || abs(number) <= 65504
		case .F32: return u64(transmute(u32)f32(number)), math.is_nan(number) || abs(number) <= f64(max(f32))
		case .F64: return transmute(u64)number, true
		}
	}
	return 0, false
}

@(private)
// bind_field resolves one binding field. A missing binding is not an error:
// it reports `missing` so the caller can leave the feature unbound and let
// specialization report it only if the selected entry actually reads it.
// An invalid (or duplicate) binding is still an error here.
bind_field :: proc(remap: ^Remap, feature: ir.Feature, field: string, type: ir.Type_Id, index: int,
                  default: []u64, options: Link_Options, used: []bool) -> (lane: u64, ok: bool, missing: bool) {
	name := ir.name_get(remap.target, feature.name)
	for binding, key in options.features {
		if binding.module != remap.source.id || binding.feature != name || binding.field != field { continue }
		bound_lane, valid := binding_lane(remap.target, type, binding.value)
		if used[key] || !valid {
			ir.diagnostic_addf(remap.diagnostics, .Error, ir.span_get(remap.target, feature.span),
				"invalid feature binding for %s field %q in module %d", name, field, binding.module)
			remap.failed = true
			return 0, false, false
		}
		used[key] = true
		return bound_lane, true, false
	}
	if index < len(default) { return default[index], true, false }
	return 0, false, true
}

@(private)
bind_feature :: proc(remap: ^Remap, feature: ir.Feature, options: Link_Options, used: []bool) -> ir.Const_Id {
	module := remap.target
	default := ir.const_get(&module.constants, feature.default_value)
	literal, _ := default.value.(ir.Literal)
	name := ir.name_get(module, feature.name)
	has_override := false
	for binding in options.features {
		has_override = has_override || (binding.module == remap.source.id && binding.feature == name)
	}
	if !has_override && default.type == feature.type && default.value != nil { return feature.default_value }
	if structure, ok := ir.type_get(&module.types, feature.type).(ir.Struct); ok {
		lanes := make([]u64, len(structure.fields), remap.scratch)
		count := 0
		for field in structure.fields {
			if field.context_kind != nil { continue }
			lane, valid, missing := bind_field(remap, feature, ir.name_get(module, field.name), field.type,
				count, literal.lanes, options, used)
			if missing { return 0 }
			if !valid { return 0 }
			lanes[count] = lane
			count += 1
		}
		return ir.const_intern(&module.constants, &module.types, feature.type, ir.Literal{lanes[:count]})
	}
	lane, ok, missing := bind_field(remap, feature, "", feature.type, 0, literal.lanes, options, used)
	if missing || !ok { return 0 }
	return intern_lane(module, feature.type, lane)
}

// Resolves inputs into a new mixed IR module in output. On failure output is
// zeroed and diagnostics explain the failure. Output must be uninitialized.
resolve_modules :: proc(inputs: []^ir.Module, options: Link_Options, output: ^ir.Module,
                        diagnostics: ^ir.Diagnostics, allocator := context.allocator) -> (ok: bool) {
	arena: mem.Dynamic_Arena
	mem.dynamic_arena_init(&arena, allocator, allocator)
	defer mem.dynamic_arena_destroy(&arena)
	scratch := mem.dynamic_arena_allocator(&arena)
	ir.module_init(output, allocator = allocator)
	defer if !ok { ir.module_destroy(output) }
	// Size the output tables from the inputs so interning does not
	// repeatedly grow (and rehash) them while resolving.
	{
		names, spans, types, consts, globals, features, functions, exports, entries: int
		for input in inputs {
			if input == nil { continue }
			names += len(input.names); spans += len(input.spans)
			types += len(input.types.items); consts += len(input.constants.items)
			globals += len(input.globals); features += len(input.features)
			functions += len(input.functions); exports += len(input.exports); entries += len(input.entry_points)
		}
		_ = reserve(&output.names, names)
		_ = reserve(&output.name_ids, names)
		_ = reserve(&output.spans, spans)
		_ = reserve(&output.types.items, types)
		_ = reserve(&output.types.keys, types)
		_ = reserve(&output.types.next, types)
		_ = reserve(&output.constants.items, consts)
		_ = reserve(&output.constants.buckets, consts)
		_ = reserve(&output.constants.next, consts)
		_ = reserve(&output.globals, globals)
		_ = reserve(&output.features, features)
		_ = reserve(&output.functions, functions)
		_ = reserve(&output.exports, exports)
		_ = reserve(&output.entry_points, entries)
	}
	remaps := make([]Remap, len(inputs), scratch)
	modules := make(map[ir.Module_Id]int, scratch)
	for input, index in inputs {
		if input == nil {
			ir.diagnostic_add(diagnostics, .Error, {}, "missing input module")
			return false
		}
		if input.id != 0 {
			if _, duplicate := modules[input.id]; duplicate {
				ir.diagnostic_addf(diagnostics, .Error, {}, "duplicate input module ID %d", input.id)
				return false
			}
			modules[input.id] = index
		}
	}
	anonymous := max(ir.Module_Id)
	for input, index in inputs {
		remap := &remaps[index]
		remap^ = remap_init(input, output, diagnostics, scratch)
		remap.anonymous = input.id
		if remap.anonymous == 0 {
			for {
				if _, used := modules[anonymous]; !used { break }
				anonymous -= 1
			}
			remap.anonymous = anonymous
			anonymous -= 1
		}
		remap.features = make([]ir.Feature_Id, len(input.features) + 1, scratch)
		remap.globals = make([]ir.Global_Id, len(input.globals) + 1, scratch)
		remap.functions = make([]ir.Func_Id, len(input.functions) + 1, scratch)
		remap.active_globals = make([]bool, len(remap.globals), scratch)
		remap.active_functions = make([]bool, len(remap.functions), scratch)
		for _, slot in input.features { remap.features[slot+1] = ir.feature_add(output, {}) }
		for global, slot in input.globals {
			if global.binding == nil && import_alias(input, global.name) != nil { continue }
			remap.globals[slot+1] = ir.global_add(output, {})
		}
		for function, slot in input.functions {
			if function == nil {
				remap_error(remap, 0, "missing input function")
				return false
			}
			if function.definition == .External && import_alias(input, function.name) != nil { continue }
			remap.functions[slot+1] = ir.function_add(output, remap_name(remap, function.name),
				remap_type(remap, function.signature), function.mode)
		}
	}
	used := make([]bool, len(options.features), scratch)
	for &remap in remaps {
		input := remap.source
		for &item in input.imports {
			if _, found := find_import(remaps, modules, &remap, item); !found { return false }
		}
		for _, slot in input.functions {
			if remap.functions[slot+1] != 0 { continue }
			target, found := resolve_function_import(remaps, modules, &remap, ir.Func_Id(slot+1))
			if !found { return false }
			remap.functions[slot+1] = target
		}
		for _, slot in input.globals {
			if remap.globals[slot+1] != 0 { continue }
			target, found := resolve_global_import(remaps, modules, &remap, ir.Global_Id(slot+1))
			if !found { return false }
			remap.globals[slot+1] = target
		}
		for _, index in input.types.items { remap_type(&remap, ir.Type_Id(index+1)) }
		for _, index in input.constants.items { remap_constant(&remap, ir.Const_Id(index+1)) }
		if remap.failed { return false }
		for source, index in input.features {
			feature := ir.Feature{remap_name(&remap, source.name), remap_type(&remap, source.type),
				remap_constant(&remap, source.default_value), remap_span(&remap, source.span)}
			bound := bind_feature(&remap, feature, options, used)
			if bound == 0 && remap.failed {
				remap_error(&remap, input.features[index].span, "could not bind feature payload")
				return false
			}
			if bound == 0 {
				// No binding (or default) for this feature. Leave it unbound:
				// specialization reports it only if the selected entry point
				// actually reads it. Bindings already supplied for it still
				// count as used, so they are not reported as unknown.
				feature_name := ir.name_get(remap.target, feature.name)
				for binding, key in options.features {
					if binding.module == input.id && binding.feature == feature_name { used[key] = true }
				}
			} else {
				feature.default_value = bound
			}
			output.features[int(remap.features[index+1])-1] = feature
		}
		for global, index in input.globals {
			if global.binding == nil && import_alias(input, global.name) != nil { continue }
			global := global
			global.name = remap_name(&remap, global.name)
			global.type = remap_type(&remap, global.type)
			global.initializer = remap_constant(&remap, global.initializer)
			global.feature = lookup(remap.features, global.feature)
			global.span = remap_span(&remap, global.span)
			output.globals[int(remap.globals[index+1])-1] = global
		}
		for function, index in input.functions {
			if function.definition == .External && import_alias(input, function.name) != nil { continue }
			copy_function(&remap, function, ir.function_get(output, remap.functions[index+1]))
		}
		for requirement in input.requirements {
			item := requirement
			switch target in requirement.target {
			case nil:
				remap_error(&remap, requirement.span, "missing 'requires' target")
				return false
			case ir.Feature_Id: item.target = lookup(remap.features, target)
			case ir.Func_Id: item.target = lookup(remap.functions, target)
			case ir.Global_Id: item.target = lookup(remap.globals, target)
			}
			item.condition = remap_constant(&remap, requirement.condition)
			item.clause = remap_name(&remap, requirement.clause)
			item.span = remap_span(&remap, requirement.span)
			append(&output.requirements, item)
		}
		for item in input.exports {
			item := item
			item.name = remap_name(&remap, item.name)
			item.span = remap_span(&remap, item.span)
			switch target in item.target {
			case nil:
			case ir.Type_Id: item.target = remap_type(&remap, target)
			case ir.Func_Id: item.target = lookup(remap.functions, target)
			case ir.Global_Id: item.target = lookup(remap.globals, target)
			}
			append(&output.exports, item)
		}
		for entry in input.entry_points {
			entry := entry
			entry.function = lookup(remap.functions, entry.function)
			entry.export_name = remap_name(&remap, entry.export_name)
			entry.span = remap_span(&remap, entry.span)
			for &dimension in entry.workgroup_size {
				if id, is_const := dimension.(ir.Const_Id); is_const {
					dimension = remap_constant(&remap, id)
				}
			}
			append(&output.entry_points, entry)
		}
		if remap.failed { return false }
	}
	for matched, index in used {
		if matched { continue }
		binding := options.features[index]
		ir.diagnostic_addf(diagnostics, .Error, {}, "unknown or duplicate feature binding for %s field %q in module %d",
			binding.feature, binding.field, binding.module)
		return false
	}
	return true
}

@(private)
import_alias :: proc(module: ^ir.Module, name: ir.Name_Id) -> ^ir.Import {
	for &item in module.imports {
		if name == (item.alias if item.alias != 0 else item.name) && name != 0 { return &item }
	}
	return nil
}

@(private)
find_import :: proc(remaps: []Remap, modules: map[ir.Module_Id]int, remap: ^Remap,
                    item: ir.Import) -> (ir.Export_Target, bool) {
	name := ir.name_get(remap.source, item.name)
	if index, found := modules[item.module]; found {
		target: ir.Export_Target
		for exported in remaps[index].source.exports {
			if ir.name_get(remaps[index].source, exported.name) != name { continue }
			if target != nil {
				ir.diagnostic_addf(remap.diagnostics, .Error, ir.span_get(remap.source, item.span),
					"ambiguous import %q from module %d", name, item.module)
				return nil, false
			}
			target = exported.target
		}
		if target != nil { return target, true }
	}
	ir.diagnostic_addf(remap.diagnostics, .Error, ir.span_get(remap.source, item.span),
		"unresolved import %q from module %d", name, item.module)
	return nil, false
}

@(private)
resolve_function_import :: proc(remaps: []Remap, modules: map[ir.Module_Id]int, remap: ^Remap,
                                id: ir.Func_Id) -> (resolved: ir.Func_Id, ok: bool) {
	function := ir.function_get(remap.source, id)
	if function == nil {
		remap_error(remap, 0, "import resolves to an invalid function")
		return 0, false
	}
	if result := lookup(remap.functions, id); result != 0 { return result, true }
	if remap.active_functions[id] {
		remap_error(remap, function.span, "cycle in function imports")
		return 0, false
	}
	remap.active_functions[id] = true
	defer remap.active_functions[id] = false
	item := import_alias(remap.source, function.name)
	target := find_import(remaps, modules, remap, item^) or_return
	callee, valid := target.(ir.Func_Id)
	if !valid {
		remap_error(remap, item.span, "function import resolves to a different kind of symbol")
		return 0, false
	}
	other := &remaps[modules[item.module]]
	result := resolve_function_import(remaps, modules, other, callee) or_return
	if ir.function_get(remap.target, result).signature != remap_type(remap, function.signature) {
		remap_error(remap, item.span, "function import signature does not match its export")
		return 0, false
	}
	remap.functions[id] = result
	return result, true
}

@(private)
resolve_global_import :: proc(remaps: []Remap, modules: map[ir.Module_Id]int, remap: ^Remap,
                              id: ir.Global_Id) -> (resolved: ir.Global_Id, ok: bool) {
	global, valid := ir.global_get(remap.source, id)
	if !valid {
		remap_error(remap, 0, "import resolves to an invalid global")
		return 0, false
	}
	if result := lookup(remap.globals, id); result != 0 { return result, true }
	if remap.active_globals[id] {
		remap_error(remap, global.span, "cycle in global imports")
		return 0, false
	}
	remap.active_globals[id] = true
	defer remap.active_globals[id] = false
	item := import_alias(remap.source, global.name)
	target := find_import(remaps, modules, remap, item^) or_return
	exported, is_global := target.(ir.Global_Id)
	if !is_global {
		remap_error(remap, item.span, "global import resolves to a different kind of symbol")
		return 0, false
	}
	other := &remaps[modules[item.module]]
	declaration, found := ir.global_get(other.source, exported)
	if !found || remap_type(remap, global.type) != remap_type(other, declaration.type) {
		remap_error(remap, item.span, "global import type does not match its export")
		return 0, false
	}
	result := resolve_global_import(remaps, modules, other, exported) or_return
	remap.globals[id] = result
	return result, true
}

@(private)
copy_operand :: proc(remap: ^Remap, operand: ir.Operand) -> ir.Operand {
	#partial switch id in operand {
	case ir.Type_Id: return remap_type(remap, id)
	case ir.Const_Id: return remap_constant(remap, id)
	case ir.Global_Id: return lookup(remap.globals, id)
	case ir.Func_Id: return lookup(remap.functions, id)
	}
	return operand
}

@(private)
copy_function :: proc(remap: ^Remap, source, target: ^ir.Function) {
	target.definition, target.primitive, target.intrinsic = source.definition, source.primitive, source.intrinsic
	target.entry, target.math, target.span = source.entry, source.math, remap_span(remap, source.span)
	allocator := target.allocator
	_ = reserve(&target.blocks, len(source.blocks))
	_ = reserve(&target.values, len(source.values))
	_ = reserve(&target.instructions, len(source.instructions))
	_ = reserve(&target.operands, len(source.operands))
	append(&target.blocks, ..source.blocks[:])
	append(&target.values, ..source.values[:])
	append(&target.instructions, ..source.instructions[:])
	resize(&target.operands, len(source.operands))
	for operand, index in source.operands { target.operands[index] = copy_operand(remap, operand) }
	for &value in target.values { value.type = remap_type(remap, value.type) }
	for &inst in target.instructions {
		inst.type = remap_type(remap, inst.type)
		inst.secondary_type = remap_type(remap, inst.secondary_type)
		inst.span = remap_span(remap, inst.span)
		if template, ok := inst.template.?; ok {
			template := template
			template.callee = lookup(remap.functions, template.callee)
			template.arguments = slice.clone(template.arguments, allocator)
			for &arg in template.arguments { arg = remap_argument(remap, arg) }
			inst.template = template
		}
	}
	for &block in target.blocks {
		block.name = remap_name(remap, block.name)
		block.span = remap_span(remap, block.span)
		block.params = slice.clone_to_dynamic(block.params[:], allocator)
		block.instructions = slice.clone_to_dynamic(block.instructions[:], allocator)
		for &param in block.params {
			param.type = remap_type(remap, param.type)
			param.span = remap_span(remap, param.span)
		}
		block.edges = slice.clone(block.edges, allocator)
		for &edge in block.edges {
			edge.arguments = slice.clone(edge.arguments, allocator)
			for &arg in edge.arguments { arg = copy_operand(remap, arg) }
		}
	}
}
