package ir

import "core:mem"
import "core:slice"

Type_Id :: distinct u32
Const_Id :: distinct u32
Func_Id :: distinct u32
Global_Id :: distinct u32
Block_Id :: distinct u32
Value_Id :: distinct u32
Inst_Id :: distinct u32
Name_Id :: distinct u32
Span_Id :: distinct u32
Module_Id :: distinct u32
Decl_Id :: distinct u32
Feature_Id :: distinct u32
Expr_Id :: distinct u32
Spec_Const_Id :: distinct u32

Scalar :: enum u8 {B32, B8, B16, I8, I16, I32, I64, U8, U16, U32, U64, F16, F32, F64}
Scalar_Class :: enum u8 {Bool, Sint, Uint, Float}
Scalar_Info :: struct {
	name: string,
	bits: u8,
	class: Scalar_Class,
}
SCALAR_INFO :: [Scalar]Scalar_Info{
	.B32 = {"b32", 32, .Bool}, .B8 = {"b8", 8, .Bool}, .B16 = {"b16", 16, .Bool},
	.I8 = {"i8", 8, .Sint}, .I16 = {"i16", 16, .Sint}, .I32 = {"i32", 32, .Sint}, .I64 = {"i64", 64, .Sint},
	.U8 = {"u8", 8, .Uint}, .U16 = {"u16", 16, .Uint}, .U32 = {"u32", 32, .Uint}, .U64 = {"u64", 64, .Uint},
	.F16 = {"f16", 16, .Float}, .F32 = {"f32", 32, .Float}, .F64 = {"f64", 64, .Float},
}

scalar_info :: proc(scalar: Scalar) -> Scalar_Info {
	table := SCALAR_INFO
	return table[scalar]
}

Bound :: enum u8 {
	Any, Numeric, Integral, Signed, Unsigned, Floating, Boolean,
	Numeric_Vector, Integral_Vector, Signed_Vector, Unsigned_Vector, Floating_Vector, Boolean_Vector,
	Numeric_Like, Integral_Like, Signed_Like, Unsigned_Like, Floating_Like, Boolean_Like,
	Readable, Writable, Atomic,
}

BOUND_NAMES :: [Bound]string{
	.Any = "Any", .Numeric = "Numeric", .Integral = "Integral", .Signed = "Signed", .Unsigned = "Unsigned",
	.Floating = "Floating", .Boolean = "Boolean", .Numeric_Vector = "NumericVector", .Integral_Vector = "IntegralVector",
	.Signed_Vector = "SignedVector", .Unsigned_Vector = "UnsignedVector", .Floating_Vector = "FloatingVector",
	.Boolean_Vector = "BooleanVector", .Numeric_Like = "NumericLike", .Integral_Like = "IntegralLike", .Signed_Like = "SignedLike",
	.Unsigned_Like = "UnsignedLike", .Floating_Like = "FloatingLike", .Boolean_Like = "BooleanLike",
	.Readable = "Readable", .Writable = "Writable", .Atomic = "Atomic",
}

Address_Space :: enum u8 {Thread, Workgroup, Storage, Constant, Image, Immediate, Uniform, Function}
Access_Mode :: enum u8 {Read, Write, Read_Write}
Resource_Kind :: enum u8 {Image, Texture, Sampler, Sampled_Image}
Image_Dimension :: enum u8 {D1, D2, D3, Cube, Buffer}
Layout_Rule :: enum u8 {None, Std140, Std430, Scalar}

Void :: struct {}
Poison :: struct {}
Vector :: struct {element: Type_Id, lanes: u8}
Matrix :: struct {element: Type_Id, columns, rows: u8}
// Generic_Count is a vector or matrix dimension: a fixed size or a const generic.
Generic_Count :: union {u8, Type_Id}
// Generic_Vector, Generic_Matrix and Generic_Ref are shapes with a generic
// size or address space. Only the signature of a template holds them.
Generic_Vector :: struct {element: Type_Id, lanes: Type_Id}
Generic_Matrix :: struct {element: Type_Id, columns, rows: Generic_Count}
Generic_Ref :: struct {target: Type_Id, space: Type_Id, access: Access_Mode}
Runtime_Count :: struct {}
Array_Count :: union {u64, Type_Id, Expr_Id, Runtime_Count}
Array :: struct {element: Type_Id, count: Array_Count}
Ref :: struct {target: Type_Id, space: Address_Space, access: Access_Mode}
Resource :: struct {
	kind: Resource_Kind,
	dimension: Image_Dimension,
	texel: Type_Id,
	format: u32,
	access: Access_Mode,
	arrayed, multisampled, depth: bool,
}
Nominal_Id :: struct {module: Module_Id, decl: Decl_Id}
Field :: struct {
	name: Name_Id,
	type: Type_Id,
	feature: Feature_Id,
	context_kind: Maybe(Context_Kind),
}
Struct :: struct {
	identity: Nominal_Id,
	name: Name_Id,
	fields: []Field,
	arguments: []Generic_Arg,
	layout: Layout_Rule,
	feature: Feature_Id,
}
Enum_Member :: struct {name: Name_Id, value: u64}
Enum :: struct {identity: Nominal_Id, name: Name_Id, base: Type_Id, members: []Enum_Member}
Domain_Range :: struct {lower, upper: u64}
Domain :: struct {
	identity: Nominal_Id,
	name: Name_Id,
	underlying: Type_Id,
	count: u64,
	ranges: []Domain_Range,
}
Generic_Param :: struct {
	owner: Nominal_Id,
	index: u32,
	constraint: union {Bound, Type_Id},
}
Generic_Arg :: union {Type_Id, Const_Id, Expr_Id}
Context_Param :: struct {kind: Context_Kind, type: Type_Id}
Signature :: struct {
	params: []Type_Id,
	contexts: []Context_Param,
	result: Type_Id,
	// second is the second value of a pair result, or zero.
	second: Type_Id,
	generics: []Type_Id,
	// const_params marks the parameters that a call must give a constant.
	const_params: bit_set[0 ..< MAX_CONST_PARAMS; u32],
	compile_time: bool,
}

MAX_CONST_PARAMS :: 32

Type :: union {
	Void, Poison, Scalar, Vector, Matrix, Array, Ref, Resource, Struct, Enum, Domain, Generic_Param, Signature,
	Generic_Vector, Generic_Matrix, Generic_Ref,
}

// Type_Table storage has the lifetime of its arena allocator.
Type_Table :: struct {
	allocator: mem.Allocator,
	items: [dynamic]Type,
	keys: map[Type_Key]Type_Id,
	next: [dynamic]Type_Id,
	layouts: map[Layout_Key]Layout,
}

@(private)
Type_Key :: struct {
	kind: typeid,
	nominal: Nominal_Id,
	element: Type_Id,
	count: u64,
	attrs: u32,
	extra: u64,
}

type_table_init :: proc(table: ^Type_Table, arena: mem.Allocator) {
	table^ = {
		allocator = arena,
		items = make([dynamic]Type, arena),
		keys = make(map[Type_Key]Type_Id, arena),
		next = make([dynamic]Type_Id, arena),
		layouts = make(map[Layout_Key]Layout, arena),
	}
}

type_get :: proc(table: ^Type_Table, id: Type_Id) -> Type {
	if !valid_id(id, len(table.items)) {
		return nil
	}
	return table.items[int(id)-1]
}

@(private)
valid_id :: proc(id: $T, count: int) -> bool {
	return u64(id) > 0 && u64(id) <= u64(count)
}

// Returns zero for a malformed shape or unresolved type reference. A nominal
// type's first definition establishes its fields for its identity and arguments.
type_intern :: proc(table: ^Type_Table, value: Type) -> Type_Id {
	value := value
	key: Type_Key
	switch data in value {
	case nil: return 0
	case Void: key.kind = Void
	case Poison: key.kind = Poison
	case Scalar:
		if data > max(Scalar) { return 0 }
		key = {kind = Scalar, attrs = u32(data)}
	case Vector:
		if data.lanes < 2 || data.lanes > 4 || !type_is_component(table, data.element) { return 0 }
		key = {kind = Vector, element = data.element, attrs = u32(data.lanes)}
	case Matrix:
		if data.rows < 2 || data.rows > 4 || data.columns < 2 || data.columns > 4 ||
		   !type_is_component(table, data.element) { return 0 }
		key = {kind = Matrix, element = data.element, attrs = u32(data.rows) | u32(data.columns) << 8}
	case Generic_Vector:
		if !type_is_component(table, data.element) || !type_is_const_param(table, data.lanes) { return 0 }
		key = {kind = Generic_Vector, element = data.element, count = u64(data.lanes)}
	case Generic_Matrix:
		columns, columns_ok := generic_count_key(table, data.columns)
		rows, rows_ok := generic_count_key(table, data.rows)
		if !type_is_component(table, data.element) || !columns_ok || !rows_ok { return 0 }
		key = {kind = Generic_Matrix, element = data.element, count = columns, extra = rows}
	case Generic_Ref:
		space, ok := type_get(table, data.space).(Generic_Param)
		if _, is_bound := space.constraint.(Bound); !ok || !is_bound || data.access > max(Access_Mode) ||
		   !type_is_data(table, data.target) { return 0 }
		key = {kind = Generic_Ref, element = data.target, count = u64(data.space), attrs = u32(data.access)}
	case Array:
		if !type_is_data(table, data.element) { return 0 }
		key = {kind = Array, element = data.element}
		switch count in data.count {
		case nil: return 0
		case u64: key.count = count
		case Type_Id:
			if !type_is_const_param(table, count) { return 0 }
			key.attrs, key.count = 1, u64(count)
		case Expr_Id:
			if count == 0 { return 0 }
			key.attrs, key.count = 2, u64(count)
		case Runtime_Count: key.attrs = 3
		}
	case Ref:
		if !type_is_data(table, data.target) || data.space > max(Address_Space) || data.access > max(Access_Mode) { return 0 }
		key = {kind = Ref, element = data.target, attrs = u32(data.space) | u32(data.access) << 8}
	case Resource:
		if data.kind > max(Resource_Kind) || data.dimension > max(Image_Dimension) || data.access > max(Access_Mode) ||
		   (data.kind != .Sampler && !type_is_data(table, data.texel)) { return 0 }
		attrs := u32(data.kind) | u32(data.dimension) << 8 | u32(data.access) << 16
		attrs |= u32(data.arrayed) << 24 | u32(data.multisampled) << 25 | u32(data.depth) << 26
		key = {kind = Resource, element = data.texel, count = u64(data.format), attrs = attrs}
	case Struct:
		if data.identity.decl == 0 || data.layout > max(Layout_Rule) { return 0 }
		for field in data.fields {
			if !type_is_data(table, field.type) { return 0 }
		}
		key = {kind = Struct, nominal = data.identity}
	case Enum:
		base, ok := type_get(table, data.base).(Scalar)
		if data.identity.decl == 0 || !ok || scalar_info(base).class not_in (Scalar_Class_Set{.Sint, .Uint}) { return 0 }
		key = {kind = Enum, nominal = data.identity}
	case Domain:
		if data.identity.decl == 0 || !type_is_data(table, data.underlying) { return 0 }
		key = {kind = Domain, nominal = data.identity}
	case Generic_Param:
		key = {kind = Generic_Param, nominal = data.owner, count = u64(data.index)}
		switch constraint in data.constraint {
		case nil: return 0
		case Bound:
			if constraint > max(Bound) { return 0 }
			key.attrs = u32(constraint)
		case Type_Id:
			if !type_is_data(table, constraint) { return 0 }
			key.element = constraint
		}
	case Signature:
		if type_get(table, data.result) == nil || (data.second != 0 && !type_is_data(table, data.second)) { return 0 }
		for index in data.const_params {
			if index >= len(data.params) { return 0 }
		}
		for param in data.params {
			if !type_is_data(table, param) { return 0 }
		}
		for param in data.contexts {
			if param.kind > max(Context_Kind) || !type_is_data(table, param.type) { return 0 }
		}
		for param in data.generics {
			if _, ok := type_get(table, param).(Generic_Param); !ok { return 0 }
		}
		key = {kind = Signature, element = data.result, count = u64(len(data.params)), attrs = u32(data.compile_time), extra = u64(data.second) | u64(transmute(u32)data.const_params) << 32}
	}
	head := table.keys[key]
	for id := head; id != 0; id = table.next[int(id)-1] {
		current := table.items[int(id)-1]
		#partial switch data in value {
		case Struct:
			if !generic_args_equal(data.arguments, current.(Struct).arguments) { continue }
		case Signature:
			other := current.(Signature)
			if !slice.equal(data.params, other.params) || !slice.equal(data.contexts, other.contexts) ||
			   !slice.equal(data.generics, other.generics) { continue }
		case:
		}
		return id
	}
	#partial switch &data in value {
	case Struct:
		data.fields = slice.clone(data.fields, table.allocator)
		data.arguments = slice.clone(data.arguments, table.allocator)
	case Enum:
		data.members = slice.clone(data.members, table.allocator)
	case Domain:
		data.ranges = slice.clone(data.ranges, table.allocator)
	case Signature:
		data.params = slice.clone(data.params, table.allocator)
		data.contexts = slice.clone(data.contexts, table.allocator)
		data.generics = slice.clone(data.generics, table.allocator)
	}
	append(&table.items, value)
	append(&table.next, head)
	id := Type_Id(len(table.items))
	table.keys[key] = id
	return id
}

@(private)
Scalar_Class_Set :: bit_set[Scalar_Class; u8]

@(private)
generic_args_equal :: proc(left, right: []Generic_Arg) -> bool {
	if len(left) != len(right) { return false }
	for param, index in left {
		if param != right[index] { return false }
	}
	return true
}

// generic_count_key returns the hash key of a dimension, which is zero for no
// match and distinguishes a fixed size from a generic one.
@(private)
generic_count_key :: proc(table: ^Type_Table, count: Generic_Count) -> (key: u64, ok: bool) {
	switch value in count {
	case u8: return u64(value) << 1, value >= 2 && value <= 4
	case Type_Id: return u64(value) << 1 | 1, type_is_const_param(table, value)
	}
	return 0, false
}

@(private)
type_is_const_param :: proc(table: ^Type_Table, id: Type_Id) -> bool {
	param, ok := type_get(table, id).(Generic_Param)
	if !ok { return false }
	_, ok = param.constraint.(Type_Id)
	return ok
}

@(private)
type_is_component :: proc(table: ^Type_Table, id: Type_Id) -> bool {
	#partial switch _ in type_get(table, id) {
	case Scalar, Poison: return true
	case Generic_Param: return !type_is_const_param(table, id)
	}
	return false
}

@(private)
type_is_data :: proc(table: ^Type_Table, id: Type_Id) -> bool {
	#partial switch _ in type_get(table, id) {
	case nil, Void, Signature: return false
	case Generic_Param: return !type_is_const_param(table, id)
	}
	return true
}
