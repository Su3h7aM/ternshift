package ir

Layout :: struct {
	size, alignment: u64,
	array_stride, matrix_stride: u64,
	fields: []Field_Layout,
	runtime_sized: bool,
}
Field_Layout :: struct {offset, size, alignment, array_stride, matrix_stride: u64, has_storage: bool}
Layout_Error :: enum {None, Invalid_Type, Symbolic, Unsized_Element, Overflow}

@(private)
Layout_Key :: struct {type: Type_Id, rule: Layout_Rule}

// Calculates a layout and caches successful results. None uses natural
// alignment. A struct's explicit layout takes precedence over the requested
// rule. For a runtime tail, size is the fixed prefix before the first element.
type_layout :: proc(table: ^Type_Table, id: Type_Id, rule: Layout_Rule) -> (Layout, Layout_Error) {
	if rule > max(Layout_Rule) { return {}, .Invalid_Type }
	key := Layout_Key{id, rule}
	if existing, ok := table.layouts[key]; ok { return existing, .None }
	result, err := compute_layout(table, id, rule)
	if err == .None { table.layouts[key] = result }
	return result, err
}

@(private)
compute_layout :: proc(table: ^Type_Table, id: Type_Id, rule: Layout_Rule) -> (result: Layout, err: Layout_Error) {
	switch data in type_get(table, id) {
	case Scalar:
		bytes := u64(scalar_info(data).bits / 8)
		return {size = bytes, alignment = bytes}, .None
	case Vector:
		return vector_layout(table, data.element, data.lanes, rule)
	case Matrix:
		column := vector_layout(table, data.element, data.rows, rule) or_return
		result = repeated_layout(column, u64(data.columns), rule) or_return
		result.matrix_stride, result.array_stride = result.array_stride, 0
	case Array:
		element := type_layout(table, data.element, rule) or_return
		#partial switch count in data.count {
		case u64:
			return repeated_layout(element, count, rule)
		case Runtime_Count:
			result = repeated_layout(element, 0, rule) or_return
			result.runtime_sized = true
		case:
			return {}, .Symbolic
		}
	case Struct:
		return struct_layout(table, data, rule)
	case Enum:
		return type_layout(table, data.base, rule)
	case Domain:
		return type_layout(table, data.underlying, rule)
	case Generic_Param, Generic_Vector, Generic_Matrix:
		return {}, .Symbolic
	case Ref, Resource, nil, Void, Poison, Signature, Generic_Ref:
		return {}, .Invalid_Type
	}
	return result, .None
}

@(private)
vector_layout :: proc(table: ^Type_Table, element: Type_Id, lanes: u8, rule: Layout_Rule) -> (Layout, Layout_Error) {
	scalar, ok := type_get(table, element).(Scalar)
	if !ok { return {}, .Symbolic }
	bytes := u64(scalar_info(scalar).bits / 8)
	alignment := bytes
	if rule != .Scalar { alignment *= 2 if lanes == 2 else 4 }
	return {size = bytes * u64(lanes), alignment = alignment}, .None
}

@(private)
repeated_layout :: proc(element: Layout, count: u64, rule: Layout_Rule) -> (result: Layout, err: Layout_Error) {
	if element.runtime_sized { return {}, .Unsized_Element }
	alignment := element.alignment
	if rule == .Std140 { alignment = max(alignment, 16) }
	stride := align_size(element.size, alignment) or_return
	if stride != 0 && count > max(u64) / stride { return {}, .Overflow }
	return {size = stride * count, alignment = alignment, array_stride = stride, matrix_stride = element.matrix_stride}, .None
}

@(private)
struct_layout :: proc(table: ^Type_Table, data: Struct, rule: Layout_Rule) -> (result: Layout, err: Layout_Error) {
	rule := data.layout if data.layout != .None else rule
	result.alignment = 1
	if rule == .Std140 { result.alignment = 16 }
	fields := make([]Field_Layout, len(data.fields), table.allocator)
	for field, index in data.fields {
		if field.context_kind != nil { continue }
		if field.feature != 0 { return {}, .Symbolic }
		if result.runtime_sized { return {}, .Unsized_Element }
		layout := type_layout(table, field.type, rule) or_return
		offset := align_size(result.size, layout.alignment) or_return
		if layout.size > max(u64) - offset { return {}, .Overflow }
		fields[index] = {offset, layout.size, layout.alignment, layout.array_stride, layout.matrix_stride, true}
		result.alignment = max(result.alignment, layout.alignment)
		result.size = offset + layout.size
		result.runtime_sized = layout.runtime_sized
	}
	if !result.runtime_sized { result.size = align_size(result.size, result.alignment) or_return }
	result.fields = fields
	return result, .None
}

@(private)
align_size :: proc(size, alignment: u64) -> (u64, Layout_Error) {
	mask := alignment - 1
	if size > max(u64) - mask { return 0, .Overflow }
	return (size + mask) & ~mask, .None
}
