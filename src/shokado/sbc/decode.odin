package sbc

import "../ir"

Reader :: struct {
	data: []u8,
	pos: int,
	err: Error,
}

decode :: proc(data: []u8, out: ^ir.Module, allocator := context.allocator) -> Error {
	out^ = {}
	if len(data) < HEADER_SIZE { return .Truncated }
	if slice_neq4(data) { return .Invalid_Magic }
	r := Reader{data = data}
	r.pos = 4
	version := rd_u32(&r)
	if r.err != .None { return r.err }
	if version != BASE_SCHEMA_VERSION && version != SCHEMA_VERSION { return .Unsupported_Version }
	section_count := rd_u32(&r)
	reserved := rd_u32(&r)
	if r.err != .None { return r.err }
	if section_count != u32(SECTION_COUNT) || reserved != 0 { return .Invalid_Section }
	if len(data) < HEADER_SIZE + SECTION_COUNT * SECTION_ENTRY_SIZE { return .Truncated }
	sections: [SECTION_COUNT][]u8
	expected := HEADER_SIZE + SECTION_COUNT * SECTION_ENTRY_SIZE
	for index in 0 ..< SECTION_COUNT {
		at := HEADER_SIZE + index * SECTION_ENTRY_SIZE
		tag := data_u32(data, at)
		off := data_u32(data, at + 4)
		length := data_u32(data, at + 8)
		res := data_u32(data, at + 12)
		if tag != u32(index + 1) || res != 0 { return .Invalid_Section }
		if int(off) != expected || u64(off) + u64(length) > u64(len(data)) { return .Invalid_Section }
		sections[index] = data[int(off):int(off + length)]
		expected += int(length)
	}
	if expected != len(data) { return .Invalid_Section }
	ir.module_init(out, 0, allocator)
	err := decode_sections(out, &sections, version)
	if err != .None { ir.module_destroy(out); return err }
	return .None
}

slice_neq4 :: proc(data: []u8) -> bool { return data[0] != MAGIC[0] || data[1] != MAGIC[1] || data[2] != MAGIC[2] || data[3] != MAGIC[3] }

data_u32 :: proc(data: []u8, at: int) -> u32 {
	return u32(data[at]) | u32(data[at + 1]) << 8 | u32(data[at + 2]) << 16 | u32(data[at + 3]) << 24
}

decode_sections :: proc(mod: ^ir.Module, sections: ^[SECTION_COUNT][]u8, version: u32) -> Error {
	meta := make_reader(sections[(int(Section_Tag.Meta) - 1)])
	mod.id = ir.Module_Id(rd_u32(&meta))
	if meta.err != .None { return meta.err }
	if meta.pos != len(meta.data) { return .Invalid_Section }
	names := make_reader(sections[(int(Section_Tag.Names) - 1)])
	if err := dec_names(mod, &names); err != .None { return err }
	spans := make_reader(sections[(int(Section_Tag.Spans) - 1)])
	if err := dec_spans(mod, &spans); err != .None { return err }
	exprs := make_reader(sections[(int(Section_Tag.Constants) - 1)])
	if err := dec_exprs_raw(mod, &exprs); err != .None { return err }
	types := make_reader(sections[(int(Section_Tag.Types) - 1)])
	if err := dec_types(mod, &types); err != .None { return err }
	consts := make_reader(sections[(int(Section_Tag.Constants) - 1)])
	if err := dec_constants(mod, &consts); err != .None { return err }
	tables := make_reader(sections[(int(Section_Tag.Tables) - 1)])
	if err := dec_tables(mod, &tables); err != .None { return err }
	functions := make_reader(sections[(int(Section_Tag.Functions) - 1)])
	if err := dec_functions(mod, &functions); err != .None { return err }
	exports := make_reader(sections[(int(Section_Tag.Exports) - 1)])
	if err := dec_exports(mod, &exports, version); err != .None { return err }
	return validate_module(mod)
}

make_reader :: proc(data: []u8) -> Reader { return {data = data} }
done :: proc(r: ^Reader) -> Error { if r.err != .None { return r.err }; if r.pos != len(r.data) { return .Invalid_Section }; return .None }
remaining :: proc(r: ^Reader) -> int { return len(r.data) - r.pos }
need :: proc(r: ^Reader, count: u32, each: int) -> bool {
	if r.err != .None { return false }
	if u64(count) > u64(remaining(r)) / u64(max(each, 1)) { r.err = .Truncated; return false }
	return true
}

rd_u8 :: proc(r: ^Reader) -> u8 { if !take(r, 1) { return 0 }; v := r.data[r.pos]; r.pos += 1; return v }
rd_u32 :: proc(r: ^Reader) -> u32 { if !take(r, 4) { return 0 }; v := data_u32(r.data, r.pos); r.pos += 4; return v }
rd_u64 :: proc(r: ^Reader) -> u64 {
	if !take(r, 8) { return 0 }
	v: u64
	for i in 0 ..< 8 { v |= u64(r.data[r.pos + i]) << uint(8 * i) }
	r.pos += 8
	return v
}
rd_bool :: proc(r: ^Reader) -> bool { v := rd_u8(r); if v > 1 && r.err == .None { r.err = .Invalid_Section }; return v == 1 }
rd_i32 :: proc(r: ^Reader) -> i32 { return cast(i32)rd_u32(r) }
take :: proc(r: ^Reader, count: int) -> bool {
	if r.err != .None { return false }
	if count < 0 || count > remaining(r) { r.err = .Truncated; return false }
	return true
}
rd_tag :: proc(r: ^Reader, max_tag: u8) -> u8 { v := rd_u8(r); if v > max_tag && r.err == .None { r.err = .Invalid_Section }; return v }
rd_enum_u8 :: proc(r: ^Reader, count: u32) -> u8 { v := rd_u8(r); if u32(v) >= count && r.err == .None { r.err = .Invalid_Section }; return v }

dec_names :: proc(mod: ^ir.Module, r: ^Reader) -> Error {
	count := rd_u32(r)
	if !need(r, count, 4) { return r.err }
	_ = reserve(&mod.names, int(count))
	_ = reserve(&mod.name_ids, int(count))
	for i in 0 ..< int(count) {
		length := rd_u32(r)
		if r.err != .None { return r.err }
		if !take(r, int(length)) { return r.err }
		text := string(r.data[r.pos:r.pos + int(length)])
		r.pos += int(length)
		id := ir.name_intern(mod, text)
		if int(id) != i + 1 { return .Invalid_Section }
	}
	return done(r)
}

dec_spans :: proc(mod: ^ir.Module, r: ^Reader) -> Error {
	count := rd_u32(r)
	if !need(r, count, 20) { return r.err }
	_ = reserve(&mod.spans, int(count))
	for _ in 0 ..< int(count) {
		file_id := rd_u32(r); start := rd_u32(r); end := rd_u32(r); line := rd_u32(r); column := rd_u32(r)
		if r.err != .None { return r.err }
		if file_id != 0 && file_id > u32(len(mod.names)) { return .Invalid_Reference }
		span := ir.Span{file = ir.name_get(mod, ir.Name_Id(file_id)), start = start, end = end, line = line, column = column}
		_ = ir.span_add(mod, span)
	}
	return done(r)
}

check_ref :: proc(r: ^Reader, id: u32, count: int) -> bool {
	if id > u32(count) { r.err = .Invalid_Reference; return false }
	return true
}
check_id :: proc(id: u32, count: int) -> bool { return id <= u32(count) }

dec_types :: proc(mod: ^ir.Module, r: ^Reader) -> Error {
	count := rd_u32(r)
	if !need(r, count, 1) { return r.err }
	_ = reserve(&mod.types.items, int(count))
	_ = reserve(&mod.types.next, int(count))
	_ = reserve(&mod.types.keys, int(count))
	for index in 0 ..< int(count) {
		item, err := dec_type(mod, r)
		if err != .None { return err }
		id := ir.type_intern(&mod.types, item)
		// Duplicate types fold to an existing id; then ids would shift.
		// Preserve order by accepting only the expected next id, except
		// that identical duplicates cannot be represented in an intern
		// table. Reject them as invalid sections.
		if int(id) != index + 1 { return .Invalid_Section }
	}
	return done(r)
}

dec_type :: proc(mod: ^ir.Module, r: ^Reader) -> (ir.Type, Error) {
	tag := rd_tag(r, u8(Type_Tag.Generic_Ref))
	if r.err != .None { return nil, r.err }
	ntypes := len(mod.types.items)
	switch Type_Tag(tag) {
	case .Void: return ir.Void{}, .None
	case .Poison: return ir.Poison{}, .None
	case .Scalar:
		v := rd_enum_u8(r, u32(len(ir.SCALAR_INFO)))
		if r.err != .None { return nil, r.err }
		return ir.Scalar(v), .None
	case .Vector:
		element := rd_u32(r); lanes := rd_u8(r)
		if r.err != .None { return nil, r.err }
		if !check_id(element, ntypes) { return nil, .Invalid_Reference }
		return ir.Vector{ir.Type_Id(element), lanes}, .None
	case .Matrix:
		element := rd_u32(r); rows := rd_u8(r); columns := rd_u8(r)
		if r.err != .None { return nil, r.err }
		if !check_id(element, ntypes) { return nil, .Invalid_Reference }
		return ir.Matrix{ir.Type_Id(element), columns, rows}, .None
	case .Array: return dec_array_type(r, ntypes, len(mod.constants.expressions))
	case .Ref:
		target := rd_u32(r); space := rd_enum_u8(r, 8); access := rd_enum_u8(r, 3)
		if r.err != .None { return nil, r.err }
		if !check_id(target, ntypes) { return nil, .Invalid_Reference }
		return ir.Ref{ir.Type_Id(target), ir.Address_Space(space), ir.Access_Mode(access)}, .None
	case .Resource: return dec_resource_type(r, ntypes)
	case .Struct: return dec_struct_type(mod, r)
	case .Enum: return dec_enum_type(mod, r)
	case .Domain: return dec_domain_type(mod, r)
	case .Generic_Param: return dec_generic_param(r, ntypes)
	case .Signature: return dec_signature_type(mod, r, ntypes)
	case .Generic_Vector:
		element := rd_u32(r); lanes := rd_u32(r)
		if r.err != .None { return nil, r.err }
		if !check_id(element, ntypes) || !check_id(lanes, ntypes) { return nil, .Invalid_Reference }
		return ir.Generic_Vector{ir.Type_Id(element), ir.Type_Id(lanes)}, .None
	case .Generic_Matrix:
		element := rd_u32(r)
		columns, columns_err := dec_generic_count(r, ntypes)
		rows, rows_err := dec_generic_count(r, ntypes)
		if r.err != .None { return nil, r.err }
		if !check_id(element, ntypes) { return nil, .Invalid_Reference }
		if columns_err != .None || rows_err != .None { return nil, .Invalid_Reference }
		return ir.Generic_Matrix{ir.Type_Id(element), columns, rows}, .None
	case .Generic_Ref:
		target := rd_u32(r); space := rd_u32(r); access := rd_enum_u8(r, 3)
		if r.err != .None { return nil, r.err }
		if !check_id(target, ntypes) || !check_id(space, ntypes) { return nil, .Invalid_Reference }
		return ir.Generic_Ref{ir.Type_Id(target), ir.Type_Id(space), ir.Access_Mode(access)}, .None
	}
	return nil, .Invalid_Section
}

dec_generic_count :: proc(r: ^Reader, ntypes: int) -> (ir.Generic_Count, Error) {
	tag := rd_tag(r, u8(Generic_Count_Tag.Type_Id))
	if r.err != .None { return nil, r.err }
	switch Generic_Count_Tag(tag) {
	case .Fixed: v := rd_u8(r); return v, r.err
	case .Type_Id:
		v := rd_u32(r)
		if r.err != .None { return nil, r.err }
		if !check_id(v, ntypes) { return nil, .Invalid_Reference }
		return ir.Type_Id(v), .None
	}
	return nil, .Invalid_Section
}

dec_array_type :: proc(r: ^Reader, ntypes: int, nexprs: int) -> (ir.Type, Error) {
	element := rd_u32(r)
	tag := rd_tag(r, u8(Array_Count_Tag.Runtime))
	if r.err != .None { return nil, r.err }
	if !check_id(element, ntypes) { return nil, .Invalid_Reference }
	count: ir.Array_Count
	switch Array_Count_Tag(tag) {
	case .U64: count = rd_u64(r)
	case .Type_Id: v := rd_u32(r); if !check_id(v, ntypes) { return nil, .Invalid_Reference }; count = ir.Type_Id(v)
	case .Expr_Id: v := rd_u32(r); if !check_id(v, nexprs) { return nil, .Invalid_Reference }; count = ir.Expr_Id(v)
	case .Runtime: count = ir.Runtime_Count{}
	}
	if r.err != .None { return nil, r.err }
	return ir.Array{ir.Type_Id(element), count}, .None
}

dec_resource_type :: proc(r: ^Reader, ntypes: int) -> (ir.Type, Error) {
	kind := rd_enum_u8(r, 4); dimension := rd_enum_u8(r, 5); texel := rd_u32(r); format := rd_u32(r); access := rd_enum_u8(r, 3); flags := rd_u8(r)
	if r.err != .None { return nil, r.err }
	if flags &~ u8(7) != 0 { return nil, .Invalid_Section }
	if texel != 0 && !check_id(texel, ntypes) { return nil, .Invalid_Reference }
	return ir.Resource{ir.Resource_Kind(kind), ir.Image_Dimension(dimension), ir.Type_Id(texel), format, ir.Access_Mode(access), flags & 1 != 0, flags & 2 != 0, flags & 4 != 0}, .None
}

dec_generic_arg :: proc(r: ^Reader, ntypes: int, nconsts: int, nexprs: int) -> (ir.Generic_Arg, Error) {
	tag := rd_tag(r, u8(Generic_Arg_Tag.Expr_Id))
	if r.err != .None { return nil, r.err }
	v := rd_u32(r)
	if r.err != .None { return nil, r.err }
	switch Generic_Arg_Tag(tag) {
	case .Type_Id: if !check_id(v, ntypes) { return nil, .Invalid_Reference }; return ir.Type_Id(v), .None
	case .Const_Id: if !check_id(v, nconsts) { return nil, .Invalid_Reference }; return ir.Const_Id(v), .None
	case .Expr_Id: if !check_id(v, nexprs) { return nil, .Invalid_Reference }; return ir.Expr_Id(v), .None
	}
	return nil, .Invalid_Section
}

dec_struct_type :: proc(mod: ^ir.Module, r: ^Reader) -> (ir.Type, Error) {
	identity := ir.Nominal_Id{ir.Module_Id(rd_u32(r)), ir.Decl_Id(rd_u32(r))}
	name := rd_u32(r); layout_raw := rd_enum_u8(r, 4); feature := rd_u32(r)
	if r.err != .None { return nil, r.err }
	if !check_id(name, len(mod.names)) { return nil, .Invalid_Reference }
	field_count := rd_u32(r)
	if !need(r, field_count, 13) { return nil, r.err }
	fields := make([]ir.Field, int(field_count), mod.allocator)
	for i in 0 ..< int(field_count) {
		fname := rd_u32(r); ftype := rd_u32(r); ffeature := rd_u32(r); present := rd_tag(r, 1)
		if r.err != .None { return nil, r.err }
		if !check_id(fname, len(mod.names)) || !check_id(ftype, len(mod.types.items)) { return nil, .Invalid_Reference }
		field := ir.Field{name = ir.Name_Id(fname), type = ir.Type_Id(ftype), feature = ir.Feature_Id(ffeature)}
		if present == 1 { kind := rd_enum_u8(r, u32(len(ir.CONTEXT_INFO))); if r.err != .None { return nil, r.err }; field.context_kind = ir.Context_Kind(kind) }
		fields[i] = field
	}
	arg_count := rd_u32(r)
	if !need(r, arg_count, 5) { return nil, r.err }
	args := make([]ir.Generic_Arg, int(arg_count), mod.allocator)
	for i in 0 ..< int(arg_count) {
		arg, err := dec_generic_arg(r, len(mod.types.items), 0x7fffffff, 0x7fffffff)
		if err != .None { return nil, err }
		args[i] = arg
	}
	return ir.Struct{identity = identity, name = ir.Name_Id(name), fields = fields, arguments = args, layout = ir.Layout_Rule(layout_raw), feature = ir.Feature_Id(feature)}, .None
}

dec_enum_type :: proc(mod: ^ir.Module, r: ^Reader) -> (ir.Type, Error) {
	identity := ir.Nominal_Id{ir.Module_Id(rd_u32(r)), ir.Decl_Id(rd_u32(r))}
	name := rd_u32(r); base := rd_u32(r); count := rd_u32(r)
	if r.err != .None { return nil, r.err }
	if !check_id(name, len(mod.names)) || !check_id(base, len(mod.types.items)) { return nil, .Invalid_Reference }
	if !need(r, count, 12) { return nil, r.err }
	members := make([]ir.Enum_Member, int(count), mod.allocator)
	for i in 0 ..< int(count) {
		mname := rd_u32(r); value := rd_u64(r)
		if r.err != .None { return nil, r.err }
		if !check_id(mname, len(mod.names)) { return nil, .Invalid_Reference }
		members[i] = ir.Enum_Member{ir.Name_Id(mname), value}
	}
	return ir.Enum{identity = identity, name = ir.Name_Id(name), base = ir.Type_Id(base), members = members}, .None
}

dec_domain_type :: proc(mod: ^ir.Module, r: ^Reader) -> (ir.Type, Error) {
	identity := ir.Nominal_Id{ir.Module_Id(rd_u32(r)), ir.Decl_Id(rd_u32(r))}
	name := rd_u32(r); underlying := rd_u32(r); count := rd_u64(r); range_count := rd_u32(r)
	if r.err != .None { return nil, r.err }
	if !check_id(name, len(mod.names)) || !check_id(underlying, len(mod.types.items)) { return nil, .Invalid_Reference }
	if !need(r, range_count, 16) { return nil, r.err }
	ranges := make([]ir.Domain_Range, int(range_count), mod.allocator)
	for i in 0 ..< int(range_count) { lower := rd_u64(r); upper := rd_u64(r); if r.err != .None { return nil, r.err }; ranges[i] = ir.Domain_Range{lower, upper} }
	return ir.Domain{identity = identity, name = ir.Name_Id(name), underlying = ir.Type_Id(underlying), count = count, ranges = ranges}, .None
}

dec_generic_param :: proc(r: ^Reader, ntypes: int) -> (ir.Type, Error) {
	owner := ir.Nominal_Id{ir.Module_Id(rd_u32(r)), ir.Decl_Id(rd_u32(r))}
	index := rd_u32(r); tag := rd_tag(r, 1)
	if r.err != .None { return nil, r.err }
	constraint: union {ir.Bound, ir.Type_Id}
	if tag == 0 { bound := rd_enum_u8(r, 22); if r.err != .None { return nil, r.err }; constraint = ir.Bound(bound) } else { v := rd_u32(r); if r.err != .None { return nil, r.err }; if !check_id(v, ntypes) { return nil, .Invalid_Reference }; constraint = ir.Type_Id(v) }
	return ir.Generic_Param{owner = owner, index = index, constraint = constraint}, .None
}

dec_signature_type :: proc(mod: ^ir.Module, r: ^Reader, ntypes: int) -> (ir.Type, Error) {
	result := rd_u32(r); second := rd_u32(r); const_bits := rd_u32(r); compile_time := rd_bool(r)
	if r.err != .None { return nil, r.err }
	if result != 0 && !check_id(result, ntypes) { return nil, .Invalid_Reference }
	if second != 0 && !check_id(second, ntypes) { return nil, .Invalid_Reference }
	param_count := rd_u32(r)
	if !need(r, param_count, 4) { return nil, r.err }
	params := make([]ir.Type_Id, int(param_count), mod.allocator)
	for i in 0 ..< int(param_count) { v := rd_u32(r); if r.err != .None { return nil, r.err }; if !check_id(v, ntypes) { return nil, .Invalid_Reference }; params[i] = ir.Type_Id(v) }
	ctx_count := rd_u32(r)
	if !need(r, ctx_count, 5) { return nil, r.err }
	ctxs := make([]ir.Context_Param, int(ctx_count), mod.allocator)
	for i in 0 ..< int(ctx_count) { kind := rd_enum_u8(r, u32(len(ir.CONTEXT_INFO))); type_id := rd_u32(r); if r.err != .None { return nil, r.err }; if !check_id(type_id, ntypes) { return nil, .Invalid_Reference }; ctxs[i] = ir.Context_Param{ir.Context_Kind(kind), ir.Type_Id(type_id)} }
	gen_count := rd_u32(r)
	if !need(r, gen_count, 4) { return nil, r.err }
	gens := make([]ir.Type_Id, int(gen_count), mod.allocator)
	for i in 0 ..< int(gen_count) { v := rd_u32(r); if r.err != .None { return nil, r.err }; if !check_id(v, ntypes) { return nil, .Invalid_Reference }; gens[i] = ir.Type_Id(v) }
	return ir.Signature{params = params, contexts = ctxs, result = ir.Type_Id(result), second = ir.Type_Id(second), const_params = transmute(bit_set[0 ..< ir.MAX_CONST_PARAMS; u32])const_bits, generics = gens, compile_time = compile_time}, .None
}


dec_constants :: proc(mod: ^ir.Module, r: ^Reader) -> Error {
	// Expressions were already decoded by dec_exprs_raw from this section.
	expr_count := rd_u32(r)
	if !need(r, expr_count, 17) { return r.err }
	r.pos += int(expr_count) * 17
	count := rd_u32(r)
	if !need(r, count, 5) { return r.err }
	_ = reserve(&mod.constants.items, int(count))
	_ = reserve(&mod.constants.next, int(count))
	_ = reserve(&mod.constants.buckets, int(count))
	for index in 0 ..< int(count) {
		type_id := rd_u32(r)
		tag := rd_tag(r, 2)
		if r.err != .None { return r.err }
		if !check_id(type_id, len(mod.types.items)) { return .Invalid_Reference }
		value: ir.Const_Value
		switch Const_Tag(tag) {
		case .Literal:
			lane_count := rd_u32(r)
			if !need(r, lane_count, 8) { return r.err }
			lanes := make([]u64, int(lane_count), mod.allocator)
			for i in 0 ..< int(lane_count) { lanes[i] = rd_u64(r) }
			if r.err != .None { return r.err }
			value = ir.Literal{lanes}
		case .Expr_Id: v := rd_u32(r); if r.err != .None { return r.err }; value = ir.Expr_Id(v)
		case .Spec_Const_Id: v := rd_u32(r); if r.err != .None { return r.err }; value = ir.Spec_Const_Id(v)
		}
		id := ir.const_intern(&mod.constants, &mod.types, ir.Type_Id(type_id), value)
		if int(id) != index + 1 { return .Invalid_Section }
	}
	return done(r)
}

dec_exprs_raw :: proc(mod: ^ir.Module, r: ^Reader) -> Error {
	count := rd_u32(r)
	if !need(r, count, 17) { return r.err }
	_ = reserve(&mod.constants.expressions, int(count))
	_ = reserve(&mod.constants.expr_ids, int(count))
	for _ in 0 ..< int(count) {
		op_raw := rd_enum_u8(r, u32(max(ir.Feature_Op)) + 1); feature := rd_u32(r)
		operands: [3]ir.Const_Id
		for j in 0 ..< 3 { operands[j] = ir.Const_Id(rd_u32(r)) }
		if r.err != .None { return r.err }
		expr := ir.Feature_Expr{op = ir.Feature_Op(op_raw), feature = ir.Feature_Id(feature), operands = operands}
		append(&mod.constants.expressions, expr)
		mod.constants.expr_ids[expr] = ir.Expr_Id(len(mod.constants.expressions))
	}
	return .None
}

dec_tables :: proc(mod: ^ir.Module, r: ^Reader) -> Error {
	gcount := rd_u32(r)
	if !need(r, gcount, 28) { return r.err }
	_ = reserve(&mod.globals, int(gcount))
	for _ in 0 ..< int(gcount) {
		name := rd_u32(r); type_id := rd_u32(r); feature := rd_u32(r); initializer := rd_u32(r); span := rd_u32(r); access := rd_enum_u8(r, 3); zero_init := rd_bool(r)
		tag := rd_tag(r, 4)
		if r.err != .None { return r.err }
		binding: ir.Global_Binding
		switch Global_Binding_Tag(tag) {
		case .Storage: bset := rd_u32(r); binding_id := rd_u32(r); binding = ir.Storage_Binding{bset, binding_id}
		case .Constant: bset := rd_u32(r); binding_id := rd_u32(r); binding = ir.Constant_Binding{bset, binding_id}
		case .Immediate: binding = ir.Immediate_Binding{rd_u32(r)}
		case .Workgroup: binding = ir.Workgroup_Binding{}
		case .Spec_Const: binding = ir.Spec_Const_Binding{ir.Spec_Const_Id(rd_u32(r))}
		}
		if r.err != .None { return r.err }
		if !check_id(name, len(mod.names)) || !check_id(type_id, len(mod.types.items)) || !check_id(span, len(mod.spans)) { return .Invalid_Reference }
		if initializer != 0 && !check_id(initializer, len(mod.constants.items)) { return .Invalid_Reference }
		id := ir.global_add(mod, ir.Global{name = ir.Name_Id(name), type = ir.Type_Id(type_id), binding = binding, access = ir.Access_Mode(access), initializer = ir.Const_Id(initializer), feature = ir.Feature_Id(feature), zero_init = zero_init, span = ir.Span_Id(span)})
		_ = id
	}
	return dec_features_imports(mod, r)
}

dec_features_imports :: proc(mod: ^ir.Module, r: ^Reader) -> Error {
	fcount := rd_u32(r)
	if !need(r, fcount, 16) { return r.err }
	_ = reserve(&mod.features, int(fcount))
	for _ in 0 ..< int(fcount) {
		name := rd_u32(r); type_id := rd_u32(r); default_value := rd_u32(r); span := rd_u32(r)
		if r.err != .None { return r.err }
		if !check_id(name, len(mod.names)) || !check_id(type_id, len(mod.types.items)) || !check_id(span, len(mod.spans)) { return .Invalid_Reference }
		if default_value != 0 && !check_id(default_value, len(mod.constants.items)) { return .Invalid_Reference }
		ir.feature_add(mod, ir.Feature{name = ir.Name_Id(name), type = ir.Type_Id(type_id), default_value = ir.Const_Id(default_value), span = ir.Span_Id(span)})
	}
	icount := rd_u32(r)
	if !need(r, icount, 16) { return r.err }
	_ = reserve(&mod.imports, int(icount))
	for _ in 0 ..< int(icount) {
		module_id := rd_u32(r); name := rd_u32(r); alias := rd_u32(r); span := rd_u32(r)
		if r.err != .None { return r.err }
		if !check_id(name, len(mod.names)) || !check_id(alias, len(mod.names)) || !check_id(span, len(mod.spans)) { return .Invalid_Reference }
		append(&mod.imports, ir.Import{module = ir.Module_Id(module_id), name = ir.Name_Id(name), alias = ir.Name_Id(alias), span = ir.Span_Id(span)})
	}
	return done(r)
}

dec_functions :: proc(mod: ^ir.Module, r: ^Reader) -> Error {
	count := rd_u32(r)
	if !need(r, count, 26) { return r.err }
	_ = reserve(&mod.functions, int(count))
	for index in 0 ..< int(count) {
		if err := dec_function(mod, r); err != .None { return err }
		_ = index
	}
	return done(r)
}

dec_function :: proc(mod: ^ir.Module, r: ^Reader) -> Error {
	name := rd_u32(r); signature := rd_u32(r); mode := rd_enum_u8(r, 2); definition := rd_enum_u8(r, 3); intrinsic := rd_enum_u8(r, 4); span := rd_u32(r); entry := rd_u32(r)
	math_flags_raw := rd_u8(r); 	primitive_present := rd_tag(r, 1)
	primitive: ir.Op
	has_primitive := false
	if primitive_present == 1 { raw := rd_u32(r); op, ok := valid_op(raw); if !ok { return .Invalid_Opcode }; primitive, has_primitive = op, true }
	if r.err != .None { return r.err }
	if !check_id(name, len(mod.names)) || !check_id(signature, len(mod.types.items)) || !check_id(span, len(mod.spans)) { return .Invalid_Reference }
	func_id := ir.function_add(mod, ir.Name_Id(name), ir.Type_Id(signature), ir.Function_Mode(mode))
	f := ir.function_get(mod, func_id)
	f.definition = ir.Function_Definition(definition); f.intrinsic = ir.Intrinsic(intrinsic); f.span = ir.Span_Id(span); f.entry = ir.Block_Id(entry)
	f.math = transmute(ir.Math_Flags)math_flags_raw
	if has_primitive { f.primitive = primitive }
	if err := dec_values(f, r); err != .None { return err }
	if err := dec_operands_table(f, r, mod); err != .None { return err }
	nvalues := len(f.values)
	if err := dec_instructions(mod, f, r, nvalues); err != .None { return err }
	return dec_blocks(f, r, mod)
}

dec_values :: proc(f: ^ir.Function, r: ^Reader) -> Error {
	count := rd_u32(r)
	if !need(r, count, 16) { return r.err }
	_ = reserve(&f.values, int(count))
	for _ in 0 ..< int(count) {
		type_id := rd_u32(r); block := rd_u32(r); inst := rd_u32(r); param := rd_i32(r)
		if r.err != .None { return r.err }
		append(&f.values, ir.Value_Def{type = ir.Type_Id(type_id), block = ir.Block_Id(block), inst = ir.Inst_Id(inst), param = int(param)})
	}
	return .None
}

dec_operands_table :: proc(f: ^ir.Function, r: ^Reader, mod: ^ir.Module) -> Error {
	count := rd_u32(r)
	if !need(r, count, 5) { return r.err }
	_ = reserve(&f.operands, int(count))
	for _ in 0 ..< int(count) {
		operand, err := dec_operand(r, f, mod)
		if err != .None { return err }
		append(&f.operands, operand)
	}
	return .None
}

dec_instructions :: proc(mod: ^ir.Module, f: ^ir.Function, r: ^Reader, nvalues: int) -> Error {
	count := rd_u32(r)
	if !need(r, count, 36) { return r.err }
	_ = reserve(&f.instructions, int(count))
	for _ in 0 ..< int(count) {
		raw_op := rd_u32(r); op, ok := valid_op(raw_op); if !ok { return .Invalid_Opcode }
		type_id := rd_u32(r); result := rd_u32(r); secondary_type := rd_u32(r); secondary_result := rd_u32(r)
		start := rd_i32(r); op_count := rd_i32(r); math_flags_raw := rd_u8(r); math_policy_raw := rd_enum_u8(r, 3); span := rd_u32(r); tombstone := rd_bool(r)
		present := rd_tag(r, 1)
		if r.err != .None { return r.err }
		var_template: Maybe(ir.Template_Call)
		if present == 1 {
			callee := rd_u32(r); arg_count := rd_u32(r)
			if r.err != .None { return r.err }
			if !need(r, arg_count, 5) { return r.err }
			args := make([]ir.Generic_Arg, int(arg_count), f.allocator)
			for i in 0 ..< int(arg_count) {
				arg, err := dec_generic_arg_checked(r, mod)
				if err != .None { return err }
				args[i] = arg
			}
			var_template = ir.Template_Call{callee = ir.Func_Id(callee), arguments = args}
		}
		inst := ir.Inst{op = op, type = ir.Type_Id(type_id), result = ir.Value_Id(result), secondary_type = ir.Type_Id(secondary_type), secondary_result = ir.Value_Id(secondary_result), operands = ir.Range{start = int(start), count = int(op_count)}, math = transmute(ir.Math_Flags)math_flags_raw, math_policy = ir.Math_Policy(math_policy_raw), span = ir.Span_Id(span), template = var_template, tombstone = tombstone}
		append(&f.instructions, inst)
		_ = nvalues
	}
	return .None
}

dec_generic_arg_checked :: proc(r: ^Reader, mod: ^ir.Module) -> (ir.Generic_Arg, Error) {
	return dec_generic_arg(r, len(mod.types.items), len(mod.constants.items), len(mod.constants.expressions))
}

dec_operand :: proc(r: ^Reader, f: ^ir.Function, mod: ^ir.Module) -> (ir.Operand, Error) {
	tag := rd_tag(r, u8(Operand_Tag.Op))
	if r.err != .None { return nil, r.err }
	switch Operand_Tag(tag) {
	case .Value_Id: v := rd_u32(r); if r.err != .None { return nil, r.err }; return ir.Value_Id(v), .None
	case .Const_Id: v := rd_u32(r); if r.err != .None { return nil, r.err }; return ir.Const_Id(v), .None
	case .Global_Id: v := rd_u32(r); if r.err != .None { return nil, r.err }; return ir.Global_Id(v), .None
	case .Func_Id: v := rd_u32(r); if r.err != .None { return nil, r.err }; return ir.Func_Id(v), .None
	case .Type_Id: v := rd_u32(r); if r.err != .None { return nil, r.err }; return ir.Type_Id(v), .None
	case .Context_Kind: v := rd_enum_u8(r, u32(len(ir.CONTEXT_INFO))); if r.err != .None { return nil, r.err }; return ir.Context_Kind(v), .None
	case .Execution_Scope: v := rd_enum_u8(r, 4); if r.err != .None { return nil, r.err }; return ir.Execution_Scope(v), .None
	case .Memory_Order: v := rd_enum_u8(r, 5); if r.err != .None { return nil, r.err }; return ir.Memory_Order(v), .None
	case .Literal_Operand: v := rd_u64(r); if r.err != .None { return nil, r.err }; return ir.Literal_Operand(v), .None
	case .Op: v := rd_u32(r); if r.err != .None { return nil, r.err }; op, ok := valid_op(v); if !ok { return nil, .Invalid_Opcode }; return op, .None
	}
	return nil, .Invalid_Section
}

dec_blocks :: proc(f: ^ir.Function, r: ^Reader, mod: ^ir.Module) -> Error {
	count := rd_u32(r)
	if !need(r, count, 21) { return r.err }
	_ = reserve(&f.blocks, int(count))
	for _ in 0 ..< int(count) {
		name := rd_u32(r); terminator := rd_u32(r); span := rd_u32(r); region_kind := rd_enum_u8(r, u32(len(ir.Region_Kind))); merge := rd_u32(r); cont := rd_u32(r)
		scope_and_flags := rd_u8(r)
		scope := scope_and_flags & 0x03
		if scope >= u8(len(ir.Uniformity)) { return .Invalid_Section }
		loop_flags := transmute(ir.Loop_Flags)(scope_and_flags >> 2)
		if r.err != .None { return r.err }
		block := ir.Block{name = ir.Name_Id(name), params = make([dynamic]ir.Block_Param, f.allocator), instructions = make([dynamic]ir.Inst_Id, f.allocator), terminator = ir.Inst_Id(terminator), region = ir.Region{kind = ir.Region_Kind(region_kind), merge = ir.Block_Id(merge), continue_block = ir.Block_Id(cont), scope = ir.Uniformity(scope), loop_flags = loop_flags}, span = ir.Span_Id(span)}
		param_count := rd_u32(r)
		if !need(r, param_count, 13) { return r.err }
		_ = reserve(&block.params, int(param_count))
		for i in 0 ..< int(param_count) {
			value := rd_u32(r); type_id := rd_u32(r); uniformity := rd_enum_u8(r, 4); pspan := rd_u32(r)
			if r.err != .None { return r.err }
			append(&block.params, ir.Block_Param{ir.Value_Id(value), ir.Type_Id(type_id), ir.Uniformity(uniformity), ir.Span_Id(pspan)})
			_ = i
		}
		inst_count := rd_u32(r)
		if !need(r, inst_count, 4) { return r.err }
		_ = reserve(&block.instructions, int(inst_count))
		for _ in 0 ..< int(inst_count) { append(&block.instructions, ir.Inst_Id(rd_u32(r))) }
		if r.err != .None { return r.err }
		edge_count := rd_u32(r)
		if !need(r, edge_count, 8) { return r.err }
		edges := make([]ir.Edge, int(edge_count), f.allocator)
		for ei in 0 ..< int(edge_count) {
			target := rd_u32(r); arg_count := rd_u32(r)
			if !need(r, arg_count, 5) { return r.err }
			args := make([]ir.Operand, int(arg_count), f.allocator)
			for ai in 0 ..< int(arg_count) {
				operand, err := dec_operand(r, f, mod)
				if err != .None { return err }
				args[ai] = operand
			}
			edges[ei] = ir.Edge{target = ir.Block_Id(target), arguments = args}
		}
		block.edges = edges
		append(&f.blocks, block)
	}
	return .None
}

dec_exports :: proc(mod: ^ir.Module, r: ^Reader, version: u32) -> Error {
	count := rd_u32(r)
	if !need(r, count, 13) { return r.err }
	_ = reserve(&mod.exports, int(count))
	for _ in 0 ..< int(count) {
		name := rd_u32(r); span := rd_u32(r); tag := rd_tag(r, 2)
		if r.err != .None { return r.err }
		target: ir.Export_Target
		switch Export_Target_Tag(tag) {
		case .Func_Id: target = ir.Func_Id(rd_u32(r))
		case .Global_Id: target = ir.Global_Id(rd_u32(r))
		case .Type_Id: target = ir.Type_Id(rd_u32(r))
		}
		if r.err != .None { return r.err }
		if !check_id(name, len(mod.names)) || !check_id(span, len(mod.spans)) { return .Invalid_Reference }
		append(&mod.exports, ir.Export{name = ir.Name_Id(name), target = target, span = ir.Span_Id(span)})
	}
	ecount := rd_u32(r)
	if !need(r, ecount, 26) { return r.err }
	_ = reserve(&mod.entry_points, int(ecount))
	for _ in 0 ..< int(ecount) {
		func_id := rd_u32(r); export_name := rd_u32(r); stage := rd_enum_u8(r, 3)
		has_limit := rd_tag(r, 1); limit_val := rd_u32(r); span := rd_u32(r)
		size: ir.Local_Size
		for i in 0 ..< 3 {
			tag := rd_tag(r, 2)
			if r.err != .None { return r.err }
			switch Local_Size_Tag(tag) {
			case .U32: size[i] = rd_u32(r)
			case .Spec_Const_Id: size[i] = ir.Spec_Const_Id(rd_u32(r))
			case .Const_Id:
				cid := rd_u32(r)
				if !check_id(cid, len(mod.constants.items)) { return .Invalid_Reference }
				size[i] = ir.Const_Id(cid)
			}
		}
		if r.err != .None { return r.err }
		if !check_id(func_id, len(mod.functions)) || !check_id(export_name, len(mod.names)) || !check_id(span, len(mod.spans)) { return .Invalid_Reference }
		limit: Maybe(u32)
		if has_limit == 1 { limit = limit_val }
		append(&mod.entry_points, ir.Entry_Point{function = ir.Func_Id(func_id), export_name = ir.Name_Id(export_name), stage = ir.Stage(stage), workgroup_size = size, workgroup_limit = limit, span = ir.Span_Id(span)})
	}
	if version == BASE_SCHEMA_VERSION { return done(r) }
	requirement_count := rd_u32(r)
	if !need(r, requirement_count, 17) { return r.err }
	_ = reserve(&mod.requirements, int(requirement_count))
	for _ in 0 ..< int(requirement_count) {
		requirement: ir.Requirement
		switch Requirement_Target_Tag(rd_tag(r, 2)) {
		case .Feature: requirement.target = ir.Feature_Id(rd_u32(r))
		case .Function: requirement.target = ir.Func_Id(rd_u32(r))
		case .Global: requirement.target = ir.Global_Id(rd_u32(r))
		}
		requirement.condition = ir.Const_Id(rd_u32(r))
		requirement.clause = ir.Name_Id(rd_u32(r))
		requirement.span = ir.Span_Id(rd_u32(r))
		if r.err != .None { return r.err }
		if !ir.valid_requirement(mod, requirement) { return .Invalid_Reference }
		append(&mod.requirements, requirement)
	}
	return done(r)
}

validate_module :: proc(mod: ^ir.Module) -> Error {
	for item in mod.types.items {
		#partial switch v in item {
		case ir.Struct:
			if v.feature != 0 && !check_id(u32(v.feature), len(mod.features)) { return .Invalid_Reference }
			for field in v.fields {
				if !check_id(u32(field.type), len(mod.types.items)) || !check_id(u32(field.name), len(mod.names)) { return .Invalid_Reference }
				if field.feature != 0 && !check_id(u32(field.feature), len(mod.features)) { return .Invalid_Reference }
			}
			for arg in v.arguments { if err := validate_generic_arg(mod, arg); err != .None { return err } }
		case ir.Array:
			switch c in v.count {
			case ir.Expr_Id: if !check_id(u32(c), len(mod.constants.expressions)) { return .Invalid_Reference }
			case ir.Type_Id: if !check_id(u32(c), len(mod.types.items)) { return .Invalid_Reference }
			case u64, ir.Runtime_Count:
			case:
			}
		}
	}
	for global in mod.globals {
		if global.feature != 0 && !check_id(u32(global.feature), len(mod.features)) { return .Invalid_Reference }
	}
	for expr in mod.constants.expressions {
		if expr.op != .Const_Param && !check_id(u32(expr.feature), len(mod.features)) && expr.feature != 0 { return .Invalid_Reference }
		for operand in expr.operands { if operand != 0 && !check_id(u32(operand), len(mod.constants.items)) { return .Invalid_Reference } }
	}
	for f in mod.functions {
		for inst in f.instructions {
			if inst.type != 0 && !check_id(u32(inst.type), len(mod.types.items)) { return .Invalid_Reference }
			if inst.secondary_type != 0 && !check_id(u32(inst.secondary_type), len(mod.types.items)) { return .Invalid_Reference }
			if inst.span != 0 && !check_id(u32(inst.span), len(mod.spans)) { return .Invalid_Reference }
			if inst.result != 0 && !check_id(u32(inst.result), len(f.values)) { return .Invalid_Reference }
			if inst.secondary_result != 0 && !check_id(u32(inst.secondary_result), len(f.values)) { return .Invalid_Reference }
			ops, ok := ir.inst_operands(f, inst)
			if !ok { return .Invalid_Reference }
			for operand in ops { if err := validate_operand(mod, f, operand); err != .None { return err } }
			if template, ok2 := inst.template.?; ok2 {
				if !check_id(u32(template.callee), len(mod.functions)) { return .Invalid_Reference }
				for arg in template.arguments { if err := validate_generic_arg(mod, arg); err != .None { return err } }
			}
		}
		for block in f.blocks {
			if block.name != 0 && !check_id(u32(block.name), len(mod.names)) { return .Invalid_Reference }
			if block.span != 0 && !check_id(u32(block.span), len(mod.spans)) { return .Invalid_Reference }
			for p in block.params {
				if !check_id(u32(p.value), len(f.values)) || !check_id(u32(p.type), len(mod.types.items)) { return .Invalid_Reference }
				if p.span != 0 && !check_id(u32(p.span), len(mod.spans)) { return .Invalid_Reference }
			}
			for id in block.instructions {
				if id == 0 || !check_id(u32(id), len(f.instructions)) { return .Invalid_Reference }
			}
			if block.terminator != 0 && !check_id(u32(block.terminator), len(f.instructions)) { return .Invalid_Reference }
			for edge in block.edges {
				if edge.target == 0 || !check_id(u32(edge.target), len(f.blocks)) { return .Invalid_Reference }
				for operand in edge.arguments { if err := validate_operand(mod, f, operand); err != .None { return err } }
			}
			if block.region.merge != 0 && !check_id(u32(block.region.merge), len(f.blocks)) { return .Invalid_Reference }
			if block.region.continue_block != 0 && !check_id(u32(block.region.continue_block), len(f.blocks)) { return .Invalid_Reference }
		}
		if f.entry != 0 && !check_id(u32(f.entry), len(f.blocks)) { return .Invalid_Reference }
		for v in f.values {
			if v.type != 0 && !check_id(u32(v.type), len(mod.types.items)) { return .Invalid_Reference }
			if v.block != 0 && !check_id(u32(v.block), len(f.blocks)) { return .Invalid_Reference }
			if v.inst != 0 && !check_id(u32(v.inst), len(f.instructions)) { return .Invalid_Reference }
		}
	}
	for e in mod.exports {
		switch target in e.target {
		case ir.Func_Id: if !check_id(u32(target), len(mod.functions)) { return .Invalid_Reference }
		case ir.Global_Id: if !check_id(u32(target), len(mod.globals)) { return .Invalid_Reference }
		case ir.Type_Id: if !check_id(u32(target), len(mod.types.items)) { return .Invalid_Reference }
		case nil: return .Invalid_Reference
		}
	}
	return .None
}

validate_generic_arg :: proc(mod: ^ir.Module, arg: ir.Generic_Arg) -> Error {
	switch data in arg {
	case ir.Type_Id: if !check_id(u32(data), len(mod.types.items)) { return .Invalid_Reference }
	case ir.Const_Id: if !check_id(u32(data), len(mod.constants.items)) { return .Invalid_Reference }
	case ir.Expr_Id: if !check_id(u32(data), len(mod.constants.expressions)) { return .Invalid_Reference }
	case nil: return .Invalid_Reference
	}
	return .None
}

validate_operand :: proc(mod: ^ir.Module, f: ^ir.Function, operand: ir.Operand) -> Error {
	switch data in operand {
	case ir.Value_Id: if !check_id(u32(data), len(f.values)) { return .Invalid_Reference }
	case ir.Const_Id: if !check_id(u32(data), len(mod.constants.items)) { return .Invalid_Reference }
	case ir.Global_Id: if !check_id(u32(data), len(mod.globals)) { return .Invalid_Reference }
	case ir.Func_Id: if !check_id(u32(data), len(mod.functions)) { return .Invalid_Reference }
	case ir.Type_Id: if !check_id(u32(data), len(mod.types.items)) { return .Invalid_Reference }
	case nil: return .Invalid_Reference
	case ir.Context_Kind: if u32(data) >= u32(len(ir.CONTEXT_INFO)) { return .Invalid_Reference }
	case ir.Execution_Scope: if u32(data) > 3 { return .Invalid_Reference }
	case ir.Memory_Order: if u32(data) > 4 { return .Invalid_Reference }
	case ir.Literal_Operand:
	case ir.Op: if _, ok := ir.op_from_index(int(data)); !ok { return .Invalid_Opcode }
	}
	return .None
}
