package spirv

import "core:mem"
import "core:strings"
import "../ir"

@(private)
declare :: proc(writer: ^Writer, opcode, result_type, tag: u32, operands: ..u32) -> (id: u32, fresh: bool) {
	local: [8]u32
	length := 3 + len(operands)
	key := local[:min(length, len(local))]
	if length > len(local) { key = make([]u32, length) }
	defer if length > len(local) { delete(key) }
	key[0], key[1], key[2] = opcode, result_type, tag
	copy(key[3:], operands)
	bytes := string(mem.slice_to_bytes(key))
	if existing, ok := writer.declarations[bytes]; ok { return existing, false }
	id = alloc_id(writer)
	key[1], key[2] = result_type, id
	start := 2 if result_type == 0 else 1
	if !emit_op_words(&writer.types_consts_globals, opcode, key[start:]) {
		writer.overflow = true
		return 0, false
	}
	key[1], key[2] = result_type, tag
	writer.declarations[strings.clone(bytes, writer.allocator)] = id
	return id, true
}

@(private)
simple_type :: proc(writer: ^Writer, opcode: u32, operands: ..u32) -> u32 {
	id, _ := declare(writer, opcode, 0, 0, ..operands)
	return id
}

emit_scalar :: proc(writer: ^Writer, scalar: ir.Scalar) -> u32 {
	info := ir.scalar_info(scalar)
	bits := u32(info.bits)
	switch info.class {
	case .Bool: return simple_type(writer, 20)
	case .Float:
		if bits == 16 {
			writer.float_widths += {.F16}
			require_capability(writer, 9)
		} else if bits == 32 {
			writer.float_widths += {.F32}
		} else if bits == 64 {
			writer.float_widths += {.F64}
			require_capability(writer, 10)
		}
		return simple_type(writer, 22, bits)
	case .Sint, .Uint:
		if bits == 8 { require_capability(writer, 39) }
		if bits == 16 { require_capability(writer, 22) }
		if bits == 64 { require_capability(writer, 11) }
		return simple_type(writer, 21, bits, u32(info.class == .Sint))
	}
	return 0
}

emit_pointer :: proc(writer: ^Writer, storage, pointee: u32) -> u32 {
	return simple_type(writer, 32, storage, pointee)
}

emit_type :: proc(writer: ^Writer, table: ^ir.Type_Table, type: ir.Type_Id, layout: ir.Layout_Rule = .None, block := false) -> u32 {
	rule := layout
	data := ir.type_get(table, type)
	if structure, ok := data.(ir.Struct); ok && structure.layout != .None { rule = structure.layout }
	if rule == .Scalar && !writer.target.options.scalar_block_layout { return 0 }
	switch shape in data {
	case ir.Void: return simple_type(writer, 19)
	case ir.Scalar: return emit_scalar(writer, shape)
	case ir.Enum: return emit_type(writer, table, shape.base, rule)
	case ir.Domain: return emit_type(writer, table, shape.underlying, rule)
	case ir.Vector:
		element := emit_type(writer, table, shape.element)
		if element == 0 { return 0 }
		return simple_type(writer, 23, element, u32(shape.lanes))
	case ir.Matrix:
		scalar, ok := ir.type_get(table, shape.element).(ir.Scalar)
		if !ok || ir.scalar_info(scalar).class != .Float { return 0 }
		column := simple_type(writer, 23, emit_scalar(writer, scalar), u32(shape.rows))
		return simple_type(writer, 24, column, u32(shape.columns))
	case ir.Ref:
		// Bento thread-space locals and references are function-scoped
		// storage (Storage Class Function, 7), matching OpVariable from
		// ALLOCA. Private (6) is only for module-scope private globals.
		storage := [ir.Address_Space]u32{
			.Thread = 7, .Workgroup = 4, .Storage = 12, .Constant = 2,
			.Image = 11, .Immediate = 9, .Uniform = 2, .Function = 7,
		}
		// Storage/uniform references carry a layout rule so an array
		// pointee gets the same type id (including its ArrayStride
		// tag) as the same array inside a Block resource: spirv-val
		// requires the exact id when a Block member is indexed or a
		// Block-backed pointer is passed as a parameter. References
		// already carrying a rule keep it.
		ref_rule := rule
		if ref_rule == .None {
			#partial switch shape.space {
			case .Storage:
				ref_rule = .Std430
			case .Constant, .Uniform:
				ref_rule = .Std140
			}
		}
		pointee := emit_type(writer, table, shape.target, ref_rule, block)
		if pointee == 0 { return 0 }
		return emit_pointer(writer, storage[shape.space], pointee)
	case ir.Signature:
		if shape.compile_time || len(shape.generics) != 0 { return 0 }
		args := make([dynamic]u32)
		defer delete(args)
		append(&args, emit_type(writer, table, shape.result))
		for param in shape.params { append(&args, emit_type(writer, table, param)) }
		for param in shape.contexts { append(&args, emit_type(writer, table, param.type)) }
		for arg in args { if arg == 0 { return 0 } }
		return simple_type(writer, 33, ..args[:])
	case ir.Array:
		stride: u32
		if rule != .None {
			size, err := ir.type_layout(table, type, rule)
			if err != .None || size.array_stride > u64(max(u32)) { return 0 }
			stride = u32(size.array_stride)
		}
		element := emit_type(writer, table, shape.element, rule)
		if element == 0 { return 0 }
		id: u32
		fresh: bool
		#partial switch count in shape.count {
		case ir.Runtime_Count: id, fresh = declare(writer, 29, 0, stride, element)
		case u64:
			if count == 0 || count > u64(max(u32)) { return 0 }
			length := emit_constant(writer, .U32, count)
			id, fresh = declare(writer, 28, 0, stride, element, length)
		case: return 0
		}
		if fresh && stride != 0 { decorate(writer, id, .ArrayStride, stride) }
		return id
	case ir.Struct:
		size, err := ir.type_layout(table, type, rule)
		if err != .None { return 0 }
		members := make([dynamic]u32)
		defer delete(members)
		for field, index in size.fields {
			if !field.has_storage { continue }
			if field.offset > u64(max(u32)) || field.matrix_stride > u64(max(u32)) { return 0 }
			member := emit_type(writer, table, shape.fields[index].type, rule)
			if member == 0 { return 0 }
			append(&members, member)
		}
		tag := u32(rule) | u32(block) << 8
		id, fresh := declare(writer, 30, 0, tag, ..members[:])
		if fresh {
			if block { decorate(writer, id, .Block) }
			if rule != .None || block { decorate_members(writer, id, size.fields) }
		}
		return id
	case nil, ir.Poison, ir.Generic_Param, ir.Resource, ir.Generic_Vector, ir.Generic_Matrix, ir.Generic_Ref: return 0
	}
	return 0
}

emit_constant :: proc(writer: ^Writer, scalar: ir.Scalar, bits: u64, spec: Maybe(u32) = nil) -> u32 {
	info := ir.scalar_info(scalar)
	if info.bits < 64 && bits >> info.bits != 0 { return 0 }
	result := emit_scalar(writer, scalar)
	opcode: u32 = 43
	words := [2]u32{u32(bits), u32(bits >> 32)}
	count := 2 if info.bits == 64 else 1
	if info.class == .Bool {
		opcode = 41 if bits != 0 else 42
		count = 0
	} else if info.class == .Sint && info.bits < 32 {
		shift := 32 - info.bits
		words[0] = u32(i32(words[0] << shift) >> shift)
	}
	tag, specialized := spec.(u32)
	if specialized { opcode += 7 }
	id, fresh := declare(writer, opcode, result, tag, ..words[:count])
	if fresh && specialized { decorate(writer, id, .SpecId, tag) }
	return id
}

can_replicate :: proc(writer: ^Writer, constituents: []u32) -> bool {
	if !writer.target.options.replicated_composites || len(constituents) <= 1 {
		return false
	}
	first := constituents[0]
	for item in constituents[1:] {
		if item != first { return false }
	}
	return true
}

emit_composite :: proc(writer: ^Writer, result: u32, constituents: ..u32) -> u32 {
	if can_replicate(writer, constituents) {
		require_extension(writer, "SPV_EXT_replicated_composites")
		require_capability(writer, 6024)
		id, _ := declare(writer, 4461, result, 0, constituents[0])
		return id
	}
	id, _ := declare(writer, 44, result, 0, ..constituents)
	return id
}

emit_null :: proc(writer: ^Writer, result: u32) -> u32 {
	id, _ := declare(writer, 46, result, 0)
	return id
}
