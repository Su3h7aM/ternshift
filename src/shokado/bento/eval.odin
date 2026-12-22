package bento

import "../ir"
import "core:math"
import "core:strconv"
import "core:strings"

// Lit_Kind marks an untyped literal. Its type is fixed by the first typed use,
// or falls back to i32, f32 or b32.
Lit_Kind :: enum u8 {None, Int, Float, Bool}

Const_Kind :: enum u8 {None, Int, Float, Bool, Agg, Sym, Spec}

// Const_Val is a folded compile-time value. Aggregates (vectors, arrays,
// structs) hold their members in order. Sym is a feature expression that stays
// symbolic until link-time specialization. A value of kind None is a constant
// whose value is not known yet, such as a const generic.
Const_Val :: struct {
	kind: Const_Kind,
	i: i128,
	f: f64,
	items: []Const_Val,
	sym: ir.Expr_Id,
	spec: ir.Spec_Const_Id,
}

const_int :: proc(value: i128) -> Const_Val { return {kind = .Int, i = value} }
const_float :: proc(value: f64) -> Const_Val { return {kind = .Float, f = value} }
const_bool :: proc(value: bool) -> Const_Val { return {kind = .Bool, i = i128(value)} }

workgroup_size_value :: proc(size: ir.Local_Size) -> (value: Const_Val, known: bool) {
	value = {kind = .Agg, items = make([]Const_Val, len(size))}
	known = true
	for dimension, index in size {
		if literal, ok := dimension.(u32); ok {
			value.items[index] = const_int(i128(literal))
		} else {
			known = false
		}
	}
	return
}

Fold_Error :: enum u8 {None, Div_Zero, Shift_Range, Invalid}

// Shape of the scalar an operation folds in. Bits is zero for an untyped
// literal, which does not wrap.
Fold_Shape :: struct {
	class: ir.Scalar_Class,
	bits: u8,
}

shape_of_scalar :: proc(scalar: ir.Scalar) -> Fold_Shape {
	info := ir.scalar_info(scalar)
	return {info.class, info.bits}
}

// wrap_int reduces an integer to the width and signedness of a shape.
wrap_int :: proc(shape: Fold_Shape, value: i128) -> i128 {
	if shape.bits == 0 || shape.class == .Float || shape.class == .Bool { return value }
	mask := (i128(1) << shape.bits) - 1
	result := value & mask
	if shape.class == .Sint && result >> (shape.bits - 1) != 0 { result -= mask + 1 }
	return result
}

int_range :: proc(scalar: ir.Scalar) -> (low, high: i128) {
	info := ir.scalar_info(scalar)
	if info.class == .Uint { return 0, (i128(1) << info.bits) - 1 }
	return -(i128(1) << (info.bits - 1)), (i128(1) << (info.bits - 1)) - 1
}

// round_float rounds a value to the precision of a float scalar.
round_float :: proc(scalar: ir.Scalar, value: f64) -> f64 {
	#partial switch scalar {
	case .F32: return f64(f32(value))
	case .F16: return f64(ir.f16_to_f32(ir.f32_to_f16(f32(value))))
	}
	return value
}

fold_scalar_binary :: proc(op: Token_Kind, a, b: Const_Val, shape: Fold_Shape, scalar: Maybe(ir.Scalar) = nil) -> (result: Const_Val, err: Fold_Error) {
	if a.kind == .None || b.kind == .None { return {}, .Invalid }
	// Symbolic (feature), specialization and aggregate values have no
	// concrete lanes to fold with; their numeric fields are zero and would
	// fold as 0.
	if a.kind == .Sym || b.kind == .Sym || a.kind == .Spec || b.kind == .Spec || a.kind == .Agg || b.kind == .Agg { return {}, .Invalid }
	#partial switch op {
	case .LAnd: return const_bool(a.i != 0 && b.i != 0), .None
	case .LOr: return const_bool(a.i != 0 || b.i != 0), .None
	}
	switch {
	case a.kind == .Float || b.kind == .Float || shape.class == .Float:
		x, y := a.f if a.kind == .Float else f64(a.i), b.f if b.kind == .Float else f64(b.i)
		value: f64
		#partial switch op {
		case .Add: value = x + y
		case .Sub: value = x - y
		case .Mul: value = x * y
		case .Div: value = x / y
		case .Mod: value = math.mod(x, y)
		case .Pow: value = math.pow(x, y)
		case .Eq: return const_bool(x == y), .None
		case .Ne: return const_bool(x != y), .None
		case .Lt: return const_bool(x < y), .None
		case .Leq: return const_bool(x <= y), .None
		case .Gt: return const_bool(x > y), .None
		case .Geq: return const_bool(x >= y), .None
		case: return {}, .Invalid
		}
		if s, ok := scalar.?; ok { value = round_float(s, value) }
		return const_float(value), .None
	}
	x, y := a.i, b.i
	value: i128
	#partial switch op {
	case .Add: value = x + y
	case .Sub: value = x - y
	case .Mul: value = x * y
	case .Div, .Mod:
		if y == 0 { return {}, .Div_Zero }
		value = x / y if op == .Div else x % y
	case .BAnd: value = x & y
	case .BOr: value = x | y
	case .BXor: value = x ~ y
	case .LShift, .RShift:
		limit := i128(shape.bits) if shape.bits != 0 else 126
		if y < 0 || y >= limit { return {}, .Shift_Range }
		value = x << uint(y) if op == .LShift else x >> uint(y)
	case .Eq: return const_bool(x == y), .None
	case .Ne: return const_bool(x != y), .None
	case .Lt: return const_bool(x < y), .None
	case .Leq: return const_bool(x <= y), .None
	case .Gt: return const_bool(x > y), .None
	case .Geq: return const_bool(x >= y), .None
	case: return {}, .Invalid
	}
	return const_int(wrap_int(shape, value)), .None
}

fold_scalar_unary :: proc(op: Token_Kind, a: Const_Val, shape: Fold_Shape, scalar: Maybe(ir.Scalar) = nil) -> (Const_Val, bool) {
	if a.kind == .None || a.kind == .Sym || a.kind == .Spec || a.kind == .Agg { return {}, false }
	#partial switch op {
	case .Sub:
		if a.kind == .Float { return const_float(-a.f), true }
		return const_int(wrap_int(shape, -a.i)), true
	case .LNot: return const_bool(a.i == 0), true
	case .BNot:
		if a.kind != .Int { return {}, false }
		return const_int(wrap_int(shape, ~a.i)), true
	}
	return {}, false
}

// fold_cast converts a folded scalar to another scalar type.
fold_cast :: proc(value: Const_Val, to: ir.Scalar) -> (Const_Val, bool) {
	info := ir.scalar_info(to)
	switch value.kind {
	case .Int, .Bool:
		switch info.class {
		case .Float: return const_float(round_float(to, f64(value.i))), true
		case .Bool: return const_bool(value.i != 0), true
		case .Sint, .Uint: return const_int(wrap_int(shape_of_scalar(to), value.i)), true
		}
	case .Float:
		switch info.class {
		case .Float: return const_float(round_float(to, value.f)), true
		case .Bool: return const_bool(value.f != 0), true
		case .Sint, .Uint:
			if math.is_nan(value.f) || math.is_inf(value.f) { return {}, false }
			low, high := int_range(to)
			clamped := clamp(i128(math.trunc(value.f)), low, high)
			return const_int(clamped), true
		}
	case .None, .Agg, .Sym, .Spec:
	}
	return {}, false
}

// parse_int_literal reads the text of an Int token, which may have `_`
// separators and a `0x`, `0b` or `0o` prefix.
parse_int_literal :: proc(text: string) -> (value: i128, ok: bool) {
	digits, _ := strings.remove_all(text, "_", context.temp_allocator)
	base := i128(10)
	if len(digits) > 2 && digits[0] == '0' {
		switch digits[1] {
		case 'x', 'X': base, digits = 16, digits[2:]
		case 'b', 'B': base, digits = 2, digits[2:]
		case 'o', 'O': base, digits = 8, digits[2:]
		}
	}
	if digits == "" { return 0, false }
	for char in transmute([]u8)digits {
		digit: i128
		switch {
		case char >= '0' && char <= '9': digit = i128(char - '0')
		case char | 0x20 >= 'a' && char | 0x20 <= 'f': digit = i128(char | 0x20 - 'a') + 10
		case: return 0, false
		}
		if digit >= base || value > (max(i128) - digit) / base { return 0, false }
		value = value * base + digit
	}
	return value, true
}

parse_float_literal :: proc(text: string) -> (value: f64, ok: bool) {
	digits, _ := strings.remove_all(text, "_", context.temp_allocator)
	return strconv.parse_f64(digits)
}

// const_to_lanes flattens a folded value into the raw lanes of its type, the
// encoding of ir.Literal.
const_to_lanes :: proc(c: ^Checker, value: Const_Val, type: ir.Type_Id, lanes: ^[dynamic]u64) -> bool {
	switch data in ir.type_get(c.types, type) {
	case ir.Scalar:
		info := ir.scalar_info(data)
		switch value.kind {
		case .Int, .Bool:
			if info.class == .Float {
				append(lanes, float_bits(data, f64(value.i)))
			} else {
				append(lanes, u64(value.i) & (max(u64) if info.bits == 64 else (u64(1) << info.bits) - 1))
			}
		case .Float:
			if info.class != .Float { return false }
			append(lanes, float_bits(data, value.f))
		case .None, .Agg, .Sym, .Spec: return false
		}
		return true
	case ir.Enum: return const_to_lanes(c, value, data.base, lanes)
	case ir.Domain: return const_to_lanes(c, value, data.underlying, lanes)
	case ir.Vector:
		return aggregate_lanes(c, value, data.element, int(data.lanes), lanes)
	case ir.Matrix:
		return aggregate_lanes(c, value, data.element, int(data.columns) * int(data.rows), lanes)
	case ir.Array:
		count, ok := data.count.(u64)
		return ok && aggregate_lanes(c, value, data.element, int(count), lanes)
	case ir.Struct:
		if value.kind != .Agg { return false }
		index := 0
		for field in data.fields {
			if field.context_kind != nil { continue }
			if index >= len(value.items) || !const_to_lanes(c, value.items[index], field.type, lanes) { return false }
			index += 1
		}
		return true
	case ir.Void, ir.Poison, ir.Ref, ir.Resource, ir.Generic_Param, ir.Signature,
	     ir.Generic_Vector, ir.Generic_Matrix, ir.Generic_Ref: return false
	case nil: return false
	}
	return false
}

@(private = "file")
aggregate_lanes :: proc(c: ^Checker, value: Const_Val, element: ir.Type_Id, count: int, lanes: ^[dynamic]u64) -> bool {
	if value.kind != .Agg || len(value.items) != count { return false }
	for item in value.items {
		if !const_to_lanes(c, item, element, lanes) { return false }
	}
	return true
}

float_bits :: proc(scalar: ir.Scalar, value: f64) -> u64 {
	#partial switch scalar {
	case .F32: return u64(transmute(u32)f32(value))
	case .F16: return u64(ir.f32_to_f16(f32(value)))
	}
	return transmute(u64)value
}

float_from_bits :: proc(scalar: ir.Scalar, bits: u64) -> f64 {
	#partial switch scalar {
	case .F32: return f64(transmute(f32)u32(bits))
	case .F16: return f64(ir.f16_to_f32(u16(bits)))
	}
	return transmute(f64)bits
}

// const_from_ir decodes an interned constant back into a folded value.
const_from_ir :: proc(table: ^ir.Const_Table, types: ^ir.Type_Table, id: ir.Const_Id) -> Const_Val {
	constant := ir.const_get(table, id)
	if spec, ok := constant.value.(ir.Spec_Const_Id); ok { return {kind = .Spec, spec = spec} }
	literal, ok := constant.value.(ir.Literal)
	if !ok { return {} }
	at := 0
	return decode_lanes(types, constant.type, literal.lanes, &at)
}

@(private = "file")
decode_lanes :: proc(types: ^ir.Type_Table, type: ir.Type_Id, lanes: []u64, at: ^int) -> Const_Val {
	switch data in ir.type_get(types, type) {
	case ir.Scalar:
		if at^ >= len(lanes) { return {} }
		bits := lanes[at^]
		at^ += 1
		info := ir.scalar_info(data)
		switch info.class {
		case .Float: return const_float(float_from_bits(data, bits))
		case .Bool: return const_bool(bits != 0)
		case .Sint: return const_int(wrap_int(shape_of_scalar(data), i128(bits)))
		case .Uint: return const_int(i128(bits))
		}
	case ir.Enum: return decode_lanes(types, data.base, lanes, at)
	case ir.Domain: return decode_lanes(types, data.underlying, lanes, at)
	case ir.Vector: return decode_items(types, data.element, int(data.lanes), lanes, at)
	case ir.Matrix: return decode_items(types, data.element, int(data.columns) * int(data.rows), lanes, at)
	case ir.Array:
		count, _ := data.count.(u64)
		return decode_items(types, data.element, int(count), lanes, at)
	case ir.Struct:
		items := make([dynamic]Const_Val)
		for field in data.fields {
			if field.context_kind == nil { append(&items, decode_lanes(types, field.type, lanes, at)) }
		}
		return {kind = .Agg, items = items[:]}
	case ir.Void, ir.Poison, ir.Ref, ir.Resource, ir.Generic_Param, ir.Signature, ir.Generic_Vector, ir.Generic_Matrix, ir.Generic_Ref, nil:
	}
	return {}
}

@(private = "file")
decode_items :: proc(types: ^ir.Type_Table, element: ir.Type_Id, count: int, lanes: []u64, at: ^int) -> Const_Val {
	items := make([]Const_Val, count)
	for &item in items { item = decode_lanes(types, element, lanes, at) }
	return {kind = .Agg, items = items}
}

// const_id interns a folded value as a constant of a type in this module.
const_id :: proc(c: ^Checker, value: Const_Val, type: ir.Type_Id) -> ir.Const_Id {
	if value.kind == .Sym { return ir.const_intern(&c.module.constants, c.types, type, value.sym) }
	if value.kind == .Spec { return ir.const_intern(&c.module.constants, c.types, type, value.spec) }
	if value.kind == .None { return 0 }
	lanes := make([dynamic]u64, context.temp_allocator)
	if !const_to_lanes(c, value, type, &lanes) { return 0 }
	return ir.const_intern(&c.module.constants, c.types, type, ir.Literal{lanes[:]})
}

const_equal :: proc(a, b: Const_Val) -> bool {
	if a.kind != b.kind { return false }
	#partial switch a.kind {
	case .Float: return a.f == b.f
	case .Agg:
		if len(a.items) != len(b.items) { return false }
		for item, i in a.items {
			if !const_equal(item, b.items[i]) { return false }
		}
		return true
	case .Sym: return a.sym == b.sym
	case .Spec: return a.spec == b.spec
	}
	return a.i == b.i
}

