package ir

import "core:mem"
import "core:slice"

Literal :: struct {lanes: []u64}
Const_Value :: union {Literal, Expr_Id, Spec_Const_Id}
Constant :: struct {type: Type_Id, value: Const_Value}

Feature_Op :: enum u8 {
	Feature, Not, And, Or, Equal, Not_Equal, Select,
	Const_Param, Add, Sub, Mul, Div, Mod, Shift_Left, Shift_Right, Bit_And, Bit_Or, Bit_Xor,
	Less, Less_Equal, Greater, Greater_Equal,
}
Feature_Expr :: struct {
	op: Feature_Op,
	feature: Feature_Id,
	operands: [3]Const_Id,
}

// Const_Table storage has the lifetime of its arena allocator.
Const_Table :: struct {
	allocator: mem.Allocator,
	items: [dynamic]Constant,
	buckets: map[Const_Key]Const_Id,
	next: [dynamic]Const_Id,
	expressions: [dynamic]Feature_Expr,
	expr_ids: map[Feature_Expr]Expr_Id,
}

@(private)
Const_Key :: struct {type: Type_Id, payload: u64, kind: typeid}

const_table_init :: proc(table: ^Const_Table, arena: mem.Allocator) {
	table^ = {
		allocator = arena,
		items = make([dynamic]Constant, arena),
		buckets = make(map[Const_Key]Const_Id, arena),
		next = make([dynamic]Const_Id, arena),
		expressions = make([dynamic]Feature_Expr, arena),
		expr_ids = make(map[Feature_Expr]Expr_Id, arena),
	}
}

const_get :: proc(table: ^Const_Table, id: Const_Id) -> Constant {
	if !valid_id(id, len(table.items)) { return {} }
	return table.items[int(id)-1]
}

feature_expr_get :: proc(table: ^Const_Table, id: Expr_Id) -> (Feature_Expr, bool) {
	if !valid_id(id, len(table.expressions)) { return {}, false }
	return table.expressions[int(id)-1], true
}

feature_expr_intern :: proc(table: ^Const_Table, expr: Feature_Expr) -> Expr_Id {
	count: int
	switch expr.op {
	case .Feature:
		if expr.feature == 0 { return 0 }
	case .Const_Param:
	case .Not: count = 1
	case .And, .Or, .Equal, .Not_Equal,
	     .Add, .Sub, .Mul, .Div, .Mod, .Shift_Left, .Shift_Right, .Bit_And, .Bit_Or, .Bit_Xor,
	     .Less, .Less_Equal, .Greater, .Greater_Equal:
		count = 2
	case .Select: count = 3
	}
	if expr.op > max(Feature_Op) || (count != 0 && expr.feature != 0) { return 0 }
	for operand, index in expr.operands {
		if index < count {
			if !valid_id(operand, len(table.items)) { return 0 }
		} else if operand != 0 { return 0 }
	}
	if id, ok := table.expr_ids[expr]; ok { return id }
	append(&table.expressions, expr)
	id := Expr_Id(len(table.expressions))
	table.expr_ids[expr] = id
	return id
}

// Interns raw scalar lane encodings. High bits outside a lane's width are
// rejected, so callers can use exact integer and floating-point bit patterns.
const_intern :: proc(table: ^Const_Table, types: ^Type_Table, type: Type_Id, value: Const_Value) -> Const_Id {
	value := value
	if !type_is_data(types, type) { return 0 }
	key := Const_Key{type = type}
	switch &data in value {
	case nil: return 0
	case Expr_Id:
		if !valid_id(data, len(table.expressions)) { return 0 }
		key.kind, key.payload = Expr_Id, u64(data)
	case Spec_Const_Id:
		if data == 0 { return 0 }
		key.kind, key.payload = Spec_Const_Id, u64(data)
	case Literal:
		if end, ok := check_lanes(types, type, data.lanes, 0); !ok || end != len(data.lanes) { return 0 }
		key.kind, key.payload = Literal, 0xcbf29ce484222325
		for lane in data.lanes { key.payload = (key.payload ~ lane) * 0x100000001b3 }
	}
	head := table.buckets[key]
	for id := head; id != 0; id = table.next[int(id)-1] {
		if data, ok := value.(Literal); ok {
			if !slice.equal(data.lanes, const_get(table, id).value.(Literal).lanes) { continue }
		}
		return id
	}
	if data, ok := &value.(Literal); ok { data.lanes = slice.clone(data.lanes, table.allocator) }
	append(&table.items, Constant{type, value})
	append(&table.next, head)
	id := Const_Id(len(table.items))
	table.buckets[key] = id
	return id
}

@(private)
check_lanes :: proc(types: ^Type_Table, id: Type_Id, lanes: []u64, at: int) -> (end: int, valid: bool) {
	at := at
	switch data in type_get(types, id) {
	case Scalar:
		bits := scalar_info(data).bits
		return at + 1, at < len(lanes) && (bits == 64 || lanes[at] >> bits == 0)
	case Enum: return check_lanes(types, data.base, lanes, at)
	case Domain: return check_lanes(types, data.underlying, lanes, at)
	case Struct:
		for field in data.fields {
			if field.context_kind != nil { continue }
			if field.feature != 0 { return 0, false }
			at = check_lanes(types, field.type, lanes, at) or_return
		}
		return at, true
	case Array, Matrix, Vector:
		element: Type_Id
		count: u64
		#partial switch shape in type_get(types, id) {
		case Array:
			ok: bool
			count, ok = shape.count.(u64)
			if !ok { return 0, false }
			element = shape.element
		case Matrix: element, count = shape.element, u64(shape.columns) * u64(shape.rows)
		case Vector: element, count = shape.element, u64(shape.lanes)
		}
		for index: u64; index < count; index += 1 {
			next := check_lanes(types, element, lanes, at) or_return
			if next == at { break }
			at = next
		}
		return at, true
	case nil, Void, Poison, Ref, Resource, Generic_Param, Signature, Generic_Vector, Generic_Matrix, Generic_Ref:
		return 0, false
	}
	return 0, false
}
