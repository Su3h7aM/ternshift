package sbc

import "core:slice"
import "core:testing"
import "../ir"

Built :: struct {
	f32_type, b32_type, i32_type, void_type, vec3_type, array_type, expr_array_type, struct_type, param_type, generic_sig, sig_type, void_sig: ir.Type_Id,
	neg_zero, pos_zero: ir.Const_Id,
	feature_id: ir.Feature_Id,
	global_id: ir.Global_Id,
	generic_id, concrete_id: ir.Func_Id,
	span_id: ir.Span_Id,
	main_name: ir.Name_Id,
}

build_module :: proc(module: ^ir.Module) -> Built {
	built: Built
	ir.module_init(module, 7)
	types := &module.types
	constants := &module.constants
	built.f32_type = ir.type_intern(types, ir.Scalar.F32)
	built.b32_type = ir.type_intern(types, ir.Scalar.B32)
	built.i32_type = ir.type_intern(types, ir.Scalar.I32)
	built.void_type = ir.type_intern(types, ir.Void{})
	built.vec3_type = ir.type_intern(types, ir.Vector{built.f32_type, 3})
	built.array_type = ir.type_intern(types, ir.Array{built.f32_type, u64(2)})
	built.pos_zero = ir.const_intern(constants, types, built.f32_type, ir.Literal{{0}})
	built.neg_zero = ir.const_intern(constants, types, built.f32_type, ir.Literal{{0x80000000}})
	bool_default := ir.const_intern(constants, types, built.b32_type, ir.Literal{{1}})
	built.feature_id = ir.feature_add(module, ir.Feature{name = ir.name_intern(module, "fast_math"), type = built.b32_type, default_value = bool_default})
	expr_id := ir.feature_expr_intern(constants, ir.Feature_Expr{op = .Feature, feature = built.feature_id})
	built.expr_array_type = ir.type_intern(types, ir.Array{built.f32_type, expr_id})
	expr_const := ir.const_intern(constants, types, built.b32_type, ir.Expr_Id(expr_id))
	_ = expr_const
	built.param_type = ir.type_intern(types, ir.Generic_Param{owner = {module.id, 1}, constraint = ir.Bound.Numeric})
	fields := []ir.Field{{name = ir.name_intern(module, "item"), type = built.f32_type}, {name = ir.name_intern(module, "pos"), type = built.vec3_type, feature = built.feature_id}}
	owned_fields := slice.clone(fields, module.allocator)
	structure := ir.Struct{identity = {module.id, 1}, name = ir.name_intern(module, "Particle"), fields = owned_fields, layout = .Std430}
	built.struct_type = ir.type_intern(types, structure)
	struct_const := ir.const_intern(constants, types, built.struct_type, ir.Literal{{0x80000000, 0x3f800000, 0, 0}})
	_ = struct_const
	gen_params := slice.clone([]ir.Type_Id{built.param_type}, module.allocator)
	built.generic_sig = ir.type_intern(types, ir.Signature{params = gen_params, result = built.param_type, generics = gen_params})
	sig_params := slice.clone([]ir.Type_Id{built.b32_type, built.i32_type}, module.allocator)
	built.sig_type = ir.type_intern(types, ir.Signature{params = sig_params, result = built.i32_type})
	void_sig_value := ir.Signature{result = built.void_type}
	built.void_sig = ir.type_intern(types, void_sig_value)
	built.span_id = ir.span_add(module, ir.Span{file = "test.bento", start = 10, end = 20, line = 3, column = 5})
	built.main_name = ir.name_intern(module, "main")
	built.global_id = ir.global_add(module, ir.Global{name = ir.name_intern(module, "particles"), type = built.struct_type, binding = ir.Storage_Binding{2, 3}, access = .Read_Write, initializer = struct_const, feature = built.feature_id, zero_init = true, span = built.span_id})
	append(&module.imports, ir.Import{module = 2, name = ir.name_intern(module, "external"), alias = ir.name_intern(module, "ext_alias"), span = built.span_id})
	built.generic_id = ir.function_add(module, ir.name_intern(module, "identity"), built.generic_sig, .Template)
	generic := ir.function_get(module, built.generic_id)
	gb := ir.builder_init(generic)
	ir.builder_block(&gb)
	garg := ir.builder_param(&gb, built.param_type)
	ir.builder_terminate(&gb, .RETURN, {garg})
	built.concrete_id = ir.function_add(module, built.main_name, built.sig_type, .Specialized)
	concrete := ir.function_get(module, built.concrete_id)
	concrete.span = built.span_id
	b := ir.builder_init(concrete)
	b.span = built.span_id
	entry := ir.builder_block(&b)
	condition_value := ir.builder_param(&b, built.b32_type)
	input := ir.builder_param(&b, built.i32_type)
	left := ir.builder_block(&b)
	right := ir.builder_block(&b)
	merge := ir.builder_block(&b)
	ir.builder_emit(&b, .IADD, built.i32_type, {input, ir.Literal_Operand(7)})
	ir.builder_if(&b, condition_value, {target = left}, {target = right}, merge, .Subgroup)
	ir.builder_position(&b, left)
	add := ir.builder_emit(&b, .IADD, built.i32_type, {input, input})
	left_value := ir.inst_get(concrete, add).result
	ir.builder_terminate(&b, .YIELD, edges = {{merge, {left_value}}})
	ir.builder_position(&b, right)
	ir.builder_terminate(&b, .YIELD, edges = {{merge, {input}}})
	ir.builder_position(&b, merge)
	result_value := ir.builder_param(&b, built.i32_type)
	ir.builder_template_call(&b, built.generic_id, built.i32_type, {result_value}, {built.i32_type})
	ir.builder_terminate(&b, .RETURN, {result_value})
	_ = entry
	append(&module.exports, ir.Export{name = built.main_name, target = built.concrete_id, span = built.span_id})
	append(&module.exports, ir.Export{name = ir.name_intern(module, "particles_export"), target = built.global_id, span = built.span_id})
	append(&module.exports, ir.Export{name = ir.name_intern(module, "Particle_export"), target = built.struct_type, span = built.span_id})
	append(&module.entry_points, ir.Entry_Point{function = built.concrete_id, export_name = built.main_name, stage = .Compute, workgroup_size = {u32(32), ir.Spec_Const_Id(3), u32(1)}, workgroup_limit = 256, span = built.span_id})
	return built
}

@(test)
test_round_trip :: proc(t: ^testing.T) {
	module: ir.Module
	built := build_module(&module)
	defer ir.module_destroy(&module)
	data, err := encode(&module)
	if !testing.expect(t, err == .None) { return }
	defer delete(data)
	again, err2 := encode(&module)
	if !testing.expect(t, err2 == .None) { return }
	defer delete(again)
	testing.expect(t, slice.equal(data, again))
	decoded: ir.Module
	derr := decode(data, &decoded)
	if !testing.expect(t, derr == .None) { return }
	defer ir.module_destroy(&decoded)
	testing.expect_value(t, decoded.id, ir.Module_Id(7))
	testing.expect_value(t, len(decoded.names), len(module.names))
	for name, index in module.names { testing.expect_value(t, decoded.names[index], name) }
	testing.expect_value(t, len(decoded.spans), len(module.spans))
	testing.expect_value(t, decoded.spans[0].file, "test.bento")
	testing.expect_value(t, decoded.spans[0].start, u32(10))
	testing.expect_value(t, len(decoded.types.items), len(module.types.items))
	s, sok := ir.type_get(&decoded.types, built.struct_type).(ir.Struct)
	testing.expect(t, sok)
		testing.expect_value(t, ir.name_get(&decoded, s.name), "Particle")
	testing.expect_value(t, len(s.fields), 2)
	testing.expect_value(t, ir.name_get(&decoded, s.fields[0].name), "item")
	testing.expect_value(t, s.fields[1].feature, built.feature_id)
	vec, vok := ir.type_get(&decoded.types, built.vec3_type).(ir.Vector)
	testing.expect(t, vok && vec.lanes == 3 && vec.element == built.f32_type)
	arr, aok := ir.type_get(&decoded.types, built.array_type).(ir.Array)
	testing.expect(t, aok && arr.count == ir.Array_Count(u64(2)))
	earr, eok := ir.type_get(&decoded.types, built.expr_array_type).(ir.Array)
	testing.expect(t, eok && earr.count == ir.Array_Count(ir.Expr_Id(1)))
	neg := ir.const_get(&decoded.constants, built.neg_zero)
	lanes, lok := neg.value.(ir.Literal)
	testing.expect(t, lok && lanes.lanes[0] == 0x80000000)
	pos := ir.const_get(&decoded.constants, built.pos_zero)
	testing.expect(t, pos.value.(ir.Literal).lanes[0] == 0)
	testing.expect(t, built.neg_zero != built.pos_zero)
	testing.expect_value(t, len(decoded.globals), 1)
	g := decoded.globals[0]
	testing.expect_value(t, g.type, built.struct_type)
	testing.expect_value(t, g.feature, built.feature_id)
	testing.expect(t, g.zero_init && g.access == .Read_Write)
	bd, bok := g.binding.(ir.Storage_Binding)
	testing.expect(t, bok && bd.set == 2 && bd.binding == 3)
	testing.expect_value(t, len(decoded.features), 1)
	testing.expect_value(t, ir.name_get(&decoded, decoded.features[0].name), "fast_math")
	testing.expect_value(t, len(decoded.imports), 1)
	testing.expect_value(t, ir.name_get(&decoded, decoded.imports[0].alias), "ext_alias")
	testing.expect_value(t, len(decoded.functions), 2)
	gf := ir.function_get(&decoded, built.generic_id)
	testing.expect(t, gf != nil && gf.mode == .Template && gf.signature == built.generic_sig)
	cf := ir.function_get(&decoded, built.concrete_id)
	testing.expect(t, cf != nil && cf.mode == .Specialized)
	testing.expect_value(t, len(cf.blocks), 4)
	testing.expect_value(t, cf.entry, ir.Block_Id(1))
	testing.expect_value(t, cf.blocks[0].region.kind, ir.Region_Kind.Selection)
	testing.expect_value(t, cf.blocks[0].region.merge, ir.Block_Id(4))
	testing.expect_value(t, cf.blocks[0].region.scope, ir.Uniformity.Subgroup)
	testing.expect_value(t, len(cf.blocks[0].edges), 2)
	testing.expect_value(t, cf.blocks[0].edges[0].target, ir.Block_Id(2))
	found_template := false
	for inst in cf.instructions {
		if template, ok := inst.template.?; ok { found_template = true; testing.expect_value(t, template.callee, built.generic_id); testing.expect_value(t, len(template.arguments), 1) }
	}
	testing.expect(t, found_template)
	testing.expect_value(t, len(decoded.entry_points), 1)
	ep := decoded.entry_points[0]
	testing.expect_value(t, ep.function, built.concrete_id)
	testing.expect_value(t, ep.stage, ir.Stage.Compute)
	testing.expect_value(t, ep.workgroup_size[0].(u32), u32(32))
	testing.expect_value(t, ep.workgroup_size[1].(ir.Spec_Const_Id), ir.Spec_Const_Id(3))
	testing.expect_value(t, ep.workgroup_limit, Maybe(u32)(u32(256)))
	testing.expect_value(t, len(decoded.exports), 3)
	testing.expect_value(t, decoded.exports[0].target.(ir.Func_Id), built.concrete_id)
	testing.expect_value(t, decoded.exports[1].target.(ir.Global_Id), built.global_id)
	testing.expect_value(t, decoded.exports[2].target.(ir.Type_Id), built.struct_type)
	encoded2, e3 := encode(&decoded)
	if testing.expect(t, e3 == .None) { defer delete(encoded2); testing.expect(t, slice.equal(data, encoded2)) }
}

@(test)
test_generic_shapes_round_trip :: proc(t: ^testing.T) {
	module: ir.Module
	ir.module_init(&module, 5)
	defer ir.module_destroy(&module)
	types := &module.types
	f32_type := ir.type_intern(types, ir.Scalar.F32)
	u32_type := ir.type_intern(types, ir.Scalar.U32)
	element := ir.type_intern(types, ir.Generic_Param{owner = {module.id, 1}, index = 0, constraint = ir.Bound.Floating})
	lanes := ir.type_intern(types, ir.Generic_Param{owner = {module.id, 1}, index = 1, constraint = u32_type})
	space := ir.type_intern(types, ir.Generic_Param{owner = {module.id, 1}, index = 2, constraint = ir.Bound.Atomic})
	vector := ir.type_intern(types, ir.Generic_Vector{element, lanes})
	mat := ir.type_intern(types, ir.Generic_Matrix{element, lanes, u8(3)})
	ref := ir.type_intern(types, ir.Generic_Ref{u32_type, space, .Read_Write})
	testing.expect(t, vector != 0 && mat != 0 && ref != 0)
	// A generic size must name a const generic, and a space a bounded generic.
	testing.expect_value(t, ir.type_intern(types, ir.Generic_Vector{element, element}), ir.Type_Id(0))
	testing.expect_value(t, ir.type_intern(types, ir.Generic_Ref{u32_type, lanes, .Read_Write}), ir.Type_Id(0))
	params := slice.clone([]ir.Type_Id{vector, ref, u32_type}, module.allocator)
	signature := ir.type_intern(types, ir.Signature{
		params = params, result = f32_type, second = u32_type, const_params = {2},
		generics = slice.clone([]ir.Type_Id{element, lanes, space}, module.allocator),
	})
	plain := ir.type_intern(types, ir.Signature{params = params, result = f32_type, generics = nil})
	testing.expect(t, signature != 0 && signature != plain)
	data, err := encode(&module)
	if !testing.expect(t, err == .None) { return }
	defer delete(data)
	decoded: ir.Module
	derr := decode(data, &decoded)
	if !testing.expect(t, derr == .None) { return }
	defer ir.module_destroy(&decoded)
	testing.expect_value(t, len(decoded.types.items), len(module.types.items))
	testing.expect_value(t, ir.type_get(&decoded.types, vector).(ir.Generic_Vector), ir.Generic_Vector{element, lanes})
	testing.expect_value(t, ir.type_get(&decoded.types, mat).(ir.Generic_Matrix), ir.Generic_Matrix{element, lanes, u8(3)})
	testing.expect_value(t, ir.type_get(&decoded.types, ref).(ir.Generic_Ref), ir.Generic_Ref{u32_type, space, .Read_Write})
	shape, ok := ir.type_get(&decoded.types, signature).(ir.Signature)
	testing.expect(t, ok)
	testing.expect_value(t, shape.second, u32_type)
	testing.expect_value(t, shape.const_params, bit_set[0 ..< ir.MAX_CONST_PARAMS; u32]{2})
	testing.expect_value(t, len(shape.generics), 3)
}

@(test)
test_empty_module_round_trip :: proc(t: ^testing.T) {
	module: ir.Module
	ir.module_init(&module)
	defer ir.module_destroy(&module)
	data, err := encode(&module)
	if !testing.expect(t, err == .None) { return }
	defer delete(data)
	decoded: ir.Module
	derr := decode(data, &decoded)
	if !testing.expect(t, derr == .None) { return }
	defer ir.module_destroy(&decoded)
	testing.expect_value(t, len(decoded.types.items), 0)
	testing.expect_value(t, len(decoded.functions), 0)
}

@(test)
test_negative_inputs :: proc(t: ^testing.T) {
	module: ir.Module
	_ = build_module(&module)
	defer ir.module_destroy(&module)
	data, err := encode(&module)
	if !testing.expect(t, err == .None) { return }
	defer delete(data)
	decoded: ir.Module
	if e := decode(data[:0], &decoded); e != .Truncated { testing.expectf(t, false, "empty: %v", e) }
	if e := decode(data[:8], &decoded); e != .Truncated { testing.expectf(t, false, "short: %v", e) }
	bad_magic := slice.clone(data)
	defer delete(bad_magic)
	bad_magic[0] = 'X'
	if e := decode(bad_magic, &decoded); e != .Invalid_Magic { testing.expectf(t, false, "magic: %v", e) }
	bad_version := slice.clone(data)
	defer delete(bad_version)
	bad_version[4] = 99
	if e := decode(bad_version, &decoded); e != .Unsupported_Version { testing.expectf(t, false, "version: %v", e) }
	truncated := slice.clone(data[:len(data) - 1])
	defer delete(truncated)
	if e := decode(truncated, &decoded); e == .None { ir.module_destroy(&decoded); testing.expect(t, false) }
	corrupt_len := slice.clone(data)
	defer delete(corrupt_len)
	corrupt_len[HEADER_SIZE + 4] = 0xff
	corrupt_len[HEADER_SIZE + 5] = 0xff
	corrupt_len[HEADER_SIZE + 6] = 0xff
	corrupt_len[HEADER_SIZE + 7] = 0x7f
	if e := decode(corrupt_len, &decoded); e != .Invalid_Section { testing.expectf(t, false, "corrupt len: %v", e) }
	corrupt_count := slice.clone(data)
	defer delete(corrupt_count)
	names_off := int(data[HEADER_SIZE + SECTION_ENTRY_SIZE + 4]) + int(data[HEADER_SIZE + SECTION_ENTRY_SIZE + 5]) << 8
	corrupt_count[names_off] = 0xff
	corrupt_count[names_off + 1] = 0xff
	corrupt_count[names_off + 2] = 0xff
	corrupt_count[names_off + 3] = 0x7f
	if e := decode(corrupt_count, &decoded); e == .None { ir.module_destroy(&decoded); testing.expect(t, false) }
	garbage := []u8{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}
	if e := decode(garbage, &decoded); e != .Invalid_Magic { testing.expectf(t, false, "garbage: %v", e) }
}
