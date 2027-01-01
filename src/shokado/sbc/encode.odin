package sbc

import "core:slice"
import "../ir"

Encoder :: struct {
	buf: [dynamic]u8,
	failed: Error,
}

encode :: proc(mod: ^ir.Module, allocator := context.allocator) -> ([]u8, Error) {
	if mod == nil { return nil, .Invalid_Reference }
	sections: [SECTION_COUNT][dynamic]u8
	for i in 0 ..< SECTION_COUNT { sections[i] = make([dynamic]u8, allocator) }
	defer for i in 0 ..< SECTION_COUNT { delete(sections[i]) }
	// Pre-size section buffers from table counts so encoding does not
	// repeatedly grow (and copy) the large functions section.
	{
		names_bytes := 4
		for name in mod.names { names_bytes += 4 + len(name) }
		_ = reserve(&sections[(int(Section_Tag.Meta) - 1)], 4)
		_ = reserve(&sections[(int(Section_Tag.Names) - 1)], names_bytes)
		_ = reserve(&sections[(int(Section_Tag.Spans) - 1)], 4 + 20 * len(mod.spans))
		_ = reserve(&sections[(int(Section_Tag.Types) - 1)], 4 + 24 * len(mod.types.items))
		_ = reserve(&sections[(int(Section_Tag.Constants) - 1)], 8 + 17 * len(mod.constants.expressions) + 16 * len(mod.constants.items))
		_ = reserve(&sections[(int(Section_Tag.Tables) - 1)], 12 + 40 * len(mod.globals) + 16 * len(mod.features) + 20 * len(mod.imports))
		fn_bytes := 4
		for f in mod.functions {
			fn_bytes += 26 + 16 * len(f.values) + 5 * len(f.operands) + 41 * len(f.instructions) + 21 * len(f.blocks)
			for block in f.blocks { fn_bytes += 13 * len(block.params) + 4 * len(block.instructions) + 8 * len(block.edges) }
		}
		_ = reserve(&sections[(int(Section_Tag.Functions) - 1)], fn_bytes)
		_ = reserve(&sections[(int(Section_Tag.Exports) - 1)], 8 + 13 * len(mod.exports) + 25 * len(mod.entry_points))
	}
	enc_meta(&sections[(int(Section_Tag.Meta) - 1)], mod)
	enc_names(&sections[(int(Section_Tag.Names) - 1)], mod)
	enc_spans(&sections[(int(Section_Tag.Spans) - 1)], mod)
	enc_types(&sections[(int(Section_Tag.Types) - 1)], mod)
	enc_constants(&sections[(int(Section_Tag.Constants) - 1)], mod)
	enc_tables(&sections[(int(Section_Tag.Tables) - 1)], mod)
	enc_functions(&sections[(int(Section_Tag.Functions) - 1)], mod)
	enc_exports(&sections[(int(Section_Tag.Exports) - 1)], mod)
	for section in sections { if len(section) == 0 { return nil, .Invalid_Section } }
	total := HEADER_SIZE + SECTION_COUNT * SECTION_ENTRY_SIZE
	for section in sections { total += len(section) }
	out := make([dynamic]u8, allocator)
	_ = reserve(&out, total)
	defer if len(out) == 0 { delete(out) }
	magic := MAGIC
	append_bytes(&out, magic[:])
	put_u32(&out, SCHEMA_VERSION if len(mod.requirements) > 0 else BASE_SCHEMA_VERSION)
	put_u32(&out, u32(SECTION_COUNT))
	put_u32(&out, 0)
	offset := HEADER_SIZE + SECTION_COUNT * SECTION_ENTRY_SIZE
	for section, index in sections {
		put_u32(&out, u32(index + 1))
		put_u32(&out, u32(offset))
		put_u32(&out, u32(len(section)))
		put_u32(&out, 0)
		offset += len(section)
	}
	for section in sections { append_bytes(&out, section[:]) }
	if len(out) != total { return nil, .Invalid_Section }
	result := slice.clone(out[:], allocator)
	delete(out)
	return result, .None
}

enc_meta :: proc(buf: ^[dynamic]u8, mod: ^ir.Module) { put_u32(buf, u32(mod.id)) }

enc_names :: proc(buf: ^[dynamic]u8, mod: ^ir.Module) {
	put_u32(buf, u32(len(mod.names)))
	for name in mod.names { put_u32(buf, u32(len(name))); append_bytes(buf, transmute([]u8)(name)) }
}

enc_spans :: proc(buf: ^[dynamic]u8, mod: ^ir.Module) {
	put_u32(buf, u32(len(mod.spans)))
	for span in mod.spans {
		file_id: u32
		if span.file != "" {
			if id, ok := mod.name_ids[span.file]; ok { file_id = u32(id) }
		}
		put_u32(buf, file_id); put_u32(buf, span.start); put_u32(buf, span.end)
		put_u32(buf, span.line); put_u32(buf, span.column)
	}
}



put_u32 :: proc(buf: ^[dynamic]u8, value: u32) {
	append(buf, u8(value), u8(value >> 8), u8(value >> 16), u8(value >> 24))
}

put_u64 :: proc(buf: ^[dynamic]u8, value: u64) {
	for shift in 0 ..< 8 { append(buf, u8(value >> uint(8 * shift))) }
}

put_u8 :: proc(buf: ^[dynamic]u8, value: u8) { append(buf, value) }
put_bool :: proc(buf: ^[dynamic]u8, value: bool) { append(buf, u8(1 if value else 0)) }
put_i32 :: proc(buf: ^[dynamic]u8, value: i32) { put_u32(buf, cast(u32)value) }
append_bytes :: proc(buf: ^[dynamic]u8, data: []u8) { append(buf, ..data) }

enc_types :: proc(buf: ^[dynamic]u8, mod: ^ir.Module) {
	put_u32(buf, u32(len(mod.types.items)))
	for item in mod.types.items { enc_type(buf, item) }
}

enc_type :: proc(buf: ^[dynamic]u8, item: ir.Type) {
	switch data in item {
	case nil: put_u8(buf, u8(Type_Tag.Void))
	case ir.Void: put_u8(buf, u8(Type_Tag.Void))
	case ir.Poison: put_u8(buf, u8(Type_Tag.Poison))
	case ir.Scalar: put_u8(buf, u8(Type_Tag.Scalar)); put_u8(buf, u8(data))
	case ir.Vector: put_u8(buf, u8(Type_Tag.Vector)); put_u32(buf, u32(data.element)); put_u8(buf, data.lanes)
	case ir.Matrix: put_u8(buf, u8(Type_Tag.Matrix)); put_u32(buf, u32(data.element)); put_u8(buf, data.rows); put_u8(buf, data.columns)
	case ir.Generic_Vector: put_u8(buf, u8(Type_Tag.Generic_Vector)); put_u32(buf, u32(data.element)); put_u32(buf, u32(data.lanes))
	case ir.Generic_Matrix:
		put_u8(buf, u8(Type_Tag.Generic_Matrix)); put_u32(buf, u32(data.element))
		enc_generic_count(buf, data.columns); enc_generic_count(buf, data.rows)
	case ir.Generic_Ref:
		put_u8(buf, u8(Type_Tag.Generic_Ref)); put_u32(buf, u32(data.target)); put_u32(buf, u32(data.space)); put_u8(buf, u8(data.access))
	case ir.Array:
		put_u8(buf, u8(Type_Tag.Array)); put_u32(buf, u32(data.element))
		switch count in data.count {
		case nil: put_u8(buf, 255)
		case u64: put_u8(buf, u8(Array_Count_Tag.U64)); put_u64(buf, count)
		case ir.Type_Id: put_u8(buf, u8(Array_Count_Tag.Type_Id)); put_u32(buf, u32(count))
		case ir.Expr_Id: put_u8(buf, u8(Array_Count_Tag.Expr_Id)); put_u32(buf, u32(count))
		case ir.Runtime_Count: put_u8(buf, u8(Array_Count_Tag.Runtime))
		}
	case ir.Ref: put_u8(buf, u8(Type_Tag.Ref)); put_u32(buf, u32(data.target)); put_u8(buf, u8(data.space)); put_u8(buf, u8(data.access))
	case ir.Resource:
		put_u8(buf, u8(Type_Tag.Resource)); put_u8(buf, u8(data.kind)); put_u8(buf, u8(data.dimension))
		put_u32(buf, u32(data.texel)); put_u32(buf, data.format); put_u8(buf, u8(data.access))
		flags: u8; if data.arrayed { flags |= 1 }; if data.multisampled { flags |= 2 }; if data.depth { flags |= 4 }
		put_u8(buf, flags)
	case ir.Struct:
		put_u8(buf, u8(Type_Tag.Struct)); put_u32(buf, u32(data.identity.module)); put_u32(buf, u32(data.identity.decl))
		put_u32(buf, u32(data.name)); put_u8(buf, u8(data.layout)); put_u32(buf, u32(data.feature))
		put_u32(buf, u32(len(data.fields)))
		for field in data.fields {
			put_u32(buf, u32(field.name)); put_u32(buf, u32(field.type)); put_u32(buf, u32(field.feature))
			if kind, ok := field.context_kind.?; ok { put_u8(buf, u8(Context_Kind_Present.Present)); put_u8(buf, u8(kind)) } else { put_u8(buf, u8(Context_Kind_Present.Absent)) }
		}
		put_u32(buf, u32(len(data.arguments)))
		for arg in data.arguments { enc_generic_arg(buf, arg) }
	case ir.Enum:
		put_u8(buf, u8(Type_Tag.Enum)); put_u32(buf, u32(data.identity.module)); put_u32(buf, u32(data.identity.decl))
		put_u32(buf, u32(data.name)); put_u32(buf, u32(data.base)); put_u32(buf, u32(len(data.members)))
		for member in data.members { put_u32(buf, u32(member.name)); put_u64(buf, member.value) }
	case ir.Domain:
		put_u8(buf, u8(Type_Tag.Domain)); put_u32(buf, u32(data.identity.module)); put_u32(buf, u32(data.identity.decl))
		put_u32(buf, u32(data.name)); put_u32(buf, u32(data.underlying)); put_u64(buf, data.count); put_u32(buf, u32(len(data.ranges)))
		for range in data.ranges { put_u64(buf, range.lower); put_u64(buf, range.upper) }
	case ir.Generic_Param:
		put_u8(buf, u8(Type_Tag.Generic_Param)); put_u32(buf, u32(data.owner.module)); put_u32(buf, u32(data.owner.decl)); put_u32(buf, data.index)
		switch c in data.constraint {
		case nil: put_u8(buf, 255)
		case ir.Bound: put_u8(buf, u8(Generic_Constraint_Tag.Bound)); put_u8(buf, u8(c))
		case ir.Type_Id: put_u8(buf, u8(Generic_Constraint_Tag.Type_Id)); put_u32(buf, u32(c))
		}
	case ir.Signature:
		put_u8(buf, u8(Type_Tag.Signature)); put_u32(buf, u32(data.result)); put_u32(buf, u32(data.second)); put_u32(buf, transmute(u32)data.const_params); put_bool(buf, data.compile_time)
		put_u32(buf, u32(len(data.params))); for p in data.params { put_u32(buf, u32(p)) }
		put_u32(buf, u32(len(data.contexts))); for p in data.contexts { put_u8(buf, u8(p.kind)); put_u32(buf, u32(p.type)) }
		put_u32(buf, u32(len(data.generics))); for p in data.generics { put_u32(buf, u32(p)) }
	}
}

enc_generic_count :: proc(buf: ^[dynamic]u8, count: ir.Generic_Count) {
	switch data in count {
	case nil: put_u8(buf, 255)
	case u8: put_u8(buf, u8(Generic_Count_Tag.Fixed)); put_u8(buf, data)
	case ir.Type_Id: put_u8(buf, u8(Generic_Count_Tag.Type_Id)); put_u32(buf, u32(data))
	}
}

enc_generic_arg :: proc(buf: ^[dynamic]u8, arg: ir.Generic_Arg) {
	switch data in arg {
	case nil: put_u8(buf, 255)
	case ir.Type_Id: put_u8(buf, u8(Generic_Arg_Tag.Type_Id)); put_u32(buf, u32(data))
	case ir.Const_Id: put_u8(buf, u8(Generic_Arg_Tag.Const_Id)); put_u32(buf, u32(data))
	case ir.Expr_Id: put_u8(buf, u8(Generic_Arg_Tag.Expr_Id)); put_u32(buf, u32(data))
	}
}

enc_constants :: proc(buf: ^[dynamic]u8, mod: ^ir.Module) {
	put_u32(buf, u32(len(mod.constants.expressions)))
	for expr in mod.constants.expressions {
		put_u8(buf, u8(expr.op)); put_u32(buf, u32(expr.feature))
		for operand in expr.operands { put_u32(buf, u32(operand)) }
	}
	put_u32(buf, u32(len(mod.constants.items)))
	for item in mod.constants.items {
		put_u32(buf, u32(item.type))
		switch data in item.value {
		case nil: put_u8(buf, 255)
		case ir.Literal: put_u8(buf, u8(Const_Tag.Literal)); put_u32(buf, u32(len(data.lanes))); for lane in data.lanes { put_u64(buf, lane) }
		case ir.Expr_Id: put_u8(buf, u8(Const_Tag.Expr_Id)); put_u32(buf, u32(data))
		case ir.Spec_Const_Id: put_u8(buf, u8(Const_Tag.Spec_Const_Id)); put_u32(buf, u32(data))
		}
	}
}

enc_tables :: proc(buf: ^[dynamic]u8, mod: ^ir.Module) {
	put_u32(buf, u32(len(mod.globals)))
	for g in mod.globals {
		put_u32(buf, u32(g.name)); put_u32(buf, u32(g.type)); put_u32(buf, u32(g.feature)); put_u32(buf, u32(g.initializer)); put_u32(buf, u32(g.span)); put_u8(buf, u8(g.access)); put_bool(buf, g.zero_init)
		switch b in g.binding {
		case nil: put_u8(buf, 255)
		case ir.Storage_Binding: put_u8(buf, u8(Global_Binding_Tag.Storage)); put_u32(buf, b.set); put_u32(buf, b.binding)
		case ir.Constant_Binding: put_u8(buf, u8(Global_Binding_Tag.Constant)); put_u32(buf, b.set); put_u32(buf, b.binding)
		case ir.Immediate_Binding: put_u8(buf, u8(Global_Binding_Tag.Immediate)); put_u32(buf, b.offset)
		case ir.Workgroup_Binding: put_u8(buf, u8(Global_Binding_Tag.Workgroup))
		case ir.Spec_Const_Binding: put_u8(buf, u8(Global_Binding_Tag.Spec_Const)); put_u32(buf, u32(b.id))
		}
	}
	put_u32(buf, u32(len(mod.features)))
	for f in mod.features { put_u32(buf, u32(f.name)); put_u32(buf, u32(f.type)); put_u32(buf, u32(f.default_value)); put_u32(buf, u32(f.span)) }
	put_u32(buf, u32(len(mod.imports)))
	for imp in mod.imports { put_u32(buf, u32(imp.module)); put_u32(buf, u32(imp.name)); put_u32(buf, u32(imp.alias)); put_u32(buf, u32(imp.span)) }
}

enc_exports :: proc(buf: ^[dynamic]u8, mod: ^ir.Module) {
	put_u32(buf, u32(len(mod.exports)))
	for e in mod.exports {
		put_u32(buf, u32(e.name)); put_u32(buf, u32(e.span))
		switch target in e.target {
		case nil: put_u8(buf, 255)
		case ir.Func_Id: put_u8(buf, u8(Export_Target_Tag.Func_Id)); put_u32(buf, u32(target))
		case ir.Global_Id: put_u8(buf, u8(Export_Target_Tag.Global_Id)); put_u32(buf, u32(target))
		case ir.Type_Id: put_u8(buf, u8(Export_Target_Tag.Type_Id)); put_u32(buf, u32(target))
		}
	}
	put_u32(buf, u32(len(mod.entry_points)))
	for ep in mod.entry_points {
		put_u32(buf, u32(ep.function)); put_u32(buf, u32(ep.export_name)); put_u8(buf, u8(ep.stage))
		if limit, has := ep.workgroup_limit.?; has {
			put_u8(buf, 1); put_u32(buf, limit)
		} else {
			put_u8(buf, 0); put_u32(buf, 0)
		}
		put_u32(buf, u32(ep.span))
		for dim in ep.workgroup_size {
			switch d in dim {
			case nil: put_u8(buf, 255)
			case u32: put_u8(buf, u8(Local_Size_Tag.U32)); put_u32(buf, d)
			case ir.Spec_Const_Id: put_u8(buf, u8(Local_Size_Tag.Spec_Const_Id)); put_u32(buf, u32(d))
			case ir.Const_Id: put_u8(buf, u8(Local_Size_Tag.Const_Id)); put_u32(buf, u32(d))
			}
		}
	}
	if len(mod.requirements) == 0 { return }
	put_u32(buf, u32(len(mod.requirements)))
	for requirement in mod.requirements {
		switch target in requirement.target {
		case nil: put_u8(buf, 255)
		case ir.Feature_Id:
			put_u8(buf, u8(Requirement_Target_Tag.Feature))
			put_u32(buf, u32(target))
		case ir.Func_Id:
			put_u8(buf, u8(Requirement_Target_Tag.Function))
			put_u32(buf, u32(target))
		case ir.Global_Id:
			put_u8(buf, u8(Requirement_Target_Tag.Global))
			put_u32(buf, u32(target))
		}
		put_u32(buf, u32(requirement.condition))
		put_u32(buf, u32(requirement.clause))
		put_u32(buf, u32(requirement.span))
	}
}

enc_functions :: proc(buf: ^[dynamic]u8, mod: ^ir.Module) {
	put_u32(buf, u32(len(mod.functions)))
	for fn_ptr in mod.functions {
		f := fn_ptr^
		put_u32(buf, u32(f.name)); put_u32(buf, u32(f.signature)); put_u8(buf, u8(f.mode)); put_u8(buf, u8(f.definition)); put_u8(buf, u8(f.intrinsic)); put_u32(buf, u32(f.span)); put_u32(buf, u32(f.entry))
		put_u8(buf, transmute(u8)f.math)
		if op, ok := f.primitive.?; ok { put_u8(buf, u8(Primitive_Present.Present)); put_u32(buf, u32(u16(op))) } else { put_u8(buf, u8(Primitive_Present.Absent)) }
		put_u32(buf, u32(len(f.values)))
		for v in f.values { put_u32(buf, u32(v.type)); put_u32(buf, u32(v.block)); put_u32(buf, u32(v.inst)); put_i32(buf, i32(v.param)) }
		put_u32(buf, u32(len(f.operands)))
		for operand in f.operands { enc_operand(buf, operand) }
		put_u32(buf, u32(len(f.instructions)))
		for inst in f.instructions {
			put_u32(buf, u32(u16(inst.op))); put_u32(buf, u32(inst.type)); put_u32(buf, u32(inst.result)); put_u32(buf, u32(inst.secondary_type)); put_u32(buf, u32(inst.secondary_result))
			put_i32(buf, i32(inst.operands.start)); put_i32(buf, i32(inst.operands.count)); put_u8(buf, transmute(u8)inst.math); put_u8(buf, u8(inst.math_policy)); put_u32(buf, u32(inst.span)); put_bool(buf, inst.tombstone)
			if template, ok := inst.template.?; ok {
				put_u8(buf, u8(Template_Present.Present)); put_u32(buf, u32(template.callee)); put_u32(buf, u32(len(template.arguments)))
				for arg in template.arguments { enc_generic_arg(buf, arg) }
			} else { put_u8(buf, u8(Template_Present.Absent)) }
		}
		put_u32(buf, u32(len(f.blocks)))
		for block in f.blocks {
			put_u32(buf, u32(block.name)); put_u32(buf, u32(block.terminator)); put_u32(buf, u32(block.span))
			put_u8(buf, u8(block.region.kind)); put_u32(buf, u32(block.region.merge)); put_u32(buf, u32(block.region.continue_block))
			scope_and_flags := (u8(block.region.scope) & 0x03) | (transmute(u8)block.region.loop_flags << 2)
			put_u8(buf, scope_and_flags)
			put_u32(buf, u32(len(block.params)))
			for p in block.params { put_u32(buf, u32(p.value)); put_u32(buf, u32(p.type)); put_u8(buf, u8(p.uniformity)); put_u32(buf, u32(p.span)) }
			put_u32(buf, u32(len(block.instructions)))
			for id in block.instructions { put_u32(buf, u32(id)) }
			put_u32(buf, u32(len(block.edges)))
			for edge in block.edges {
				put_u32(buf, u32(edge.target)); put_u32(buf, u32(len(edge.arguments)))
				for arg in edge.arguments { enc_operand(buf, arg) }
			}
		}
	}
}

enc_operand :: proc(buf: ^[dynamic]u8, operand: ir.Operand) {
	switch data in operand {
	case nil: put_u8(buf, 255)
	case ir.Value_Id: put_u8(buf, u8(Operand_Tag.Value_Id)); put_u32(buf, u32(data))
	case ir.Const_Id: put_u8(buf, u8(Operand_Tag.Const_Id)); put_u32(buf, u32(data))
	case ir.Global_Id: put_u8(buf, u8(Operand_Tag.Global_Id)); put_u32(buf, u32(data))
	case ir.Func_Id: put_u8(buf, u8(Operand_Tag.Func_Id)); put_u32(buf, u32(data))
	case ir.Type_Id: put_u8(buf, u8(Operand_Tag.Type_Id)); put_u32(buf, u32(data))
	case ir.Context_Kind: put_u8(buf, u8(Operand_Tag.Context_Kind)); put_u8(buf, u8(data))
	case ir.Execution_Scope: put_u8(buf, u8(Operand_Tag.Execution_Scope)); put_u8(buf, u8(data))
	case ir.Memory_Order: put_u8(buf, u8(Operand_Tag.Memory_Order)); put_u8(buf, u8(data))
	case ir.Literal_Operand: put_u8(buf, u8(Operand_Tag.Literal_Operand)); put_u64(buf, u64(data))
	case ir.Op: put_u8(buf, u8(Operand_Tag.Op)); put_u32(buf, u32(u16(data)))
	}
}
