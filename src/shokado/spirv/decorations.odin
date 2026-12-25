package spirv

import "../ir"

Decoration :: enum u32 {
	SpecId = 1, Block = 2, ColMajor = 5, ArrayStride = 6, MatrixStride = 7,
	BuiltIn = 11, NonWritable = 24, NonReadable = 25, Binding = 33,
	DescriptorSet = 34, Offset = 35, FPFastMathMode = 40, NoContraction = 42,
}

decorate :: proc(writer: ^Writer, id: u32, kind: Decoration, value: ..u32) {
	assert(len(value) <= 1)
	if len(value) == 0 {
		emit_op(&writer.decorations, 71, id, u32(kind))
	} else {
		emit_op(&writer.decorations, 71, id, u32(kind), value[0])
	}
}

decorate_resource :: proc(writer: ^Writer, id: u32, resource: ir.Interface_Resource) {
	decorate(writer, id, .DescriptorSet, resource.set)
	decorate(writer, id, .Binding, resource.binding)
	switch resource.access {
	case .Read: decorate(writer, id, .NonWritable)
	case .Write: decorate(writer, id, .NonReadable)
	case .Read_Write:
	}
}

@(private)
decorate_members :: proc(writer: ^Writer, id: u32, fields: []ir.Field_Layout) {
	member: u32
	for field in fields {
		if !field.has_storage { continue }
		emit_op(&writer.decorations, 72, id, member, u32(Decoration.Offset), u32(field.offset))
		if field.matrix_stride != 0 {
			emit_op(&writer.decorations, 72, id, member, u32(Decoration.ColMajor))
			emit_op(&writer.decorations, 72, id, member, u32(Decoration.MatrixStride), u32(field.matrix_stride))
		}
		member += 1
	}
}

@(private)
opcode_supports_no_contraction :: proc(opcode: u32) -> bool {
	switch opcode {
	case 129, // OpFAdd
	     131, // OpFSub
	     133, // OpFMul
	     136, // OpFDiv
	     140, // OpFRem
	     141, // OpFMod
	     142, // OpVectorTimesScalar
	     143, // OpMatrixTimesScalar
	     144, // OpVectorTimesMatrix
	     145, // OpMatrixTimesVector
	     146, // OpMatrixTimesMatrix
	     147, // OpOuterProduct
	     148: // OpDot
		return true
	}
	return false
}

emit_math_decorations :: proc(writer: ^Writer, id: u32, flags: ir.Math_Flags, allow_no_contraction := true) {
	if !writer.target.options.float_controls2 {
		if allow_no_contraction && .Allow_Contract not_in flags { decorate(writer, id, .NoContraction) }
		return
	}
	require_extension(writer, "SPV_KHR_float_controls2")
	require_capability(writer, 6029)
	mode: u32
	if .No_NaN in flags { mode |= 1 }
	if .No_Inf in flags { mode |= 2 }
	if .No_Signed_Zero in flags { mode |= 4 }
	if .Allow_Recip in flags { mode |= 8 }
	if .Allow_Contract in flags { mode |= 0x10000 }
	if .Allow_Reassoc in flags { mode |= 0x20000 }
	if .Allow_Transform in flags && mode & 0x30000 == 0x30000 { mode |= 0x40000 }
	decorate(writer, id, .FPFastMathMode, mode)
}
