package sbc

import "../ir"

MAGIC :: [4]u8{'S', 'K', 'D', 'O'}
BASE_SCHEMA_VERSION :: u32(3)
SCHEMA_VERSION :: u32(4)
HEADER_SIZE :: 16
SECTION_ENTRY_SIZE :: 16

Error :: enum u8 {
	None,
	Invalid_Magic,
	Unsupported_Version,
	Truncated,
	Invalid_Section,
	Invalid_Reference,
	Invalid_Opcode,
	Out_Of_Memory,
}

Section_Tag :: enum u32 {
	Meta = 1,
	Names = 2,
	Spans = 3,
	Types = 4,
	Constants = 5,
	Tables = 6,
	Functions = 7,
	Exports = 8,
}

SECTION_COUNT :: 8

// Wire tags. Numbers are stable; new tags are appended, never renumbered.
Type_Tag :: enum u8 {
	Void = 0,
	Poison = 1,
	Scalar = 2,
	Vector = 3,
	Matrix = 4,
	Array = 5,
	Ref = 6,
	Resource = 7,
	Struct = 8,
	Enum = 9,
	Domain = 10,
	Generic_Param = 11,
	Signature = 12,
	Generic_Vector = 13,
	Generic_Matrix = 14,
	Generic_Ref = 15,
}

Generic_Count_Tag :: enum u8 {
	Fixed = 0,
	Type_Id = 1,
}

Array_Count_Tag :: enum u8 {
	U64 = 0,
	Type_Id = 1,
	Expr_Id = 2,
	Runtime = 3,
}

Generic_Arg_Tag :: enum u8 {
	Type_Id = 0,
	Const_Id = 1,
	Expr_Id = 2,
}

Generic_Constraint_Tag :: enum u8 {
	Bound = 0,
	Type_Id = 1,
}

Context_Kind_Present :: enum u8 {
	Absent = 0,
	Present = 1,
}

Const_Tag :: enum u8 {
	Literal = 0,
	Expr_Id = 1,
	Spec_Const_Id = 2,
}

Global_Binding_Tag :: enum u8 {
	Storage = 0,
	Constant = 1,
	Immediate = 2,
	Workgroup = 3,
	Spec_Const = 4,
}

Export_Target_Tag :: enum u8 {
	Func_Id = 0,
	Global_Id = 1,
	Type_Id = 2,
}

Requirement_Target_Tag :: enum u8 {
	Feature = 0,
	Function = 1,
	Global = 2,
}

Local_Size_Tag :: enum u8 {
	U32 = 0,
	Spec_Const_Id = 1,
	Const_Id = 2,
}

Operand_Tag :: enum u8 {
	Value_Id = 0,
	Const_Id = 1,
	Global_Id = 2,
	Func_Id = 3,
	Type_Id = 4,
	Context_Kind = 5,
	Execution_Scope = 6,
	Memory_Order = 7,
	Literal_Operand = 8,
	Op = 9,
}

Primitive_Present :: enum u8 {
	Absent = 0,
	Present = 1,
}

Template_Present :: enum u8 {
	Absent = 0,
	Present = 1,
}

valid_op :: proc(raw: u32) -> (ir.Op, bool) {
	op, ok := ir.op_from_index(int(raw))
	return op, ok
}

valid_enum :: proc(raw: u32, count: u32) -> bool {
	return raw < count
}
