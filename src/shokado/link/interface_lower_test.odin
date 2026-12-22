package link

import "core:testing"
import "../ir"

@(private)
interface_test_function :: proc(mod: ^ir.Module, name: string) -> (ir.Func_Id, ir.Builder) {
	void := ir.type_intern(&mod.types, ir.Void{})
	signature := ir.type_intern(&mod.types, ir.Signature{result = void})
	id := ir.function_add(mod, ir.name_intern(mod, name), signature, .Specialized)
	builder := ir.builder_init(ir.function_get(mod, id))
	ir.builder_block(&builder)
	return id, builder
}

@(private)
interface_test_use :: proc(mod: ^ir.Module, builder: ^ir.Builder, id: ir.Global_Id, space: ir.Address_Space) -> ir.Value_Id {
	global, _ := ir.global_get(mod, id)
	type := ir.type_intern(&mod.types, ir.Ref{global.type, space, global.access})
	inst := ir.builder_emit(builder, .GLOBAL, type, {id})
	return ir.inst_get(builder.function, inst).result
}

@(test)
test_entry_interface_live_members :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	wide := ir.type_intern(&mod.types, ir.Scalar.U64)
	small := ir.type_intern(&mod.types, ir.Scalar.U8)
	li := ir.name_intern(&mod, "limit")
	stride := ir.name_intern(&mod, "stride")
	type := ir.type_intern(&mod.types, ir.Struct{
		identity = {0, 1},
		fields = {{name = ir.name_intern(&mod, "dead"), type = small}, {name = li, type = wide}, {name = stride, type = word}},
	})
	glob := ir.global_add(&mod, {type = type, binding = ir.Immediate_Binding{16}})
	helper, body := interface_test_function(&mod, "helper")
	root := interface_test_use(&mod, &body, glob, .Immediate)
	ref := ir.type_intern(&mod.types, ir.Ref{wide, .Immediate, .Read})
	ir.builder_emit(&body, .ACCESS, ref, {root, ir.Literal_Operand(1)})
	whole := ir.builder_emit(&body, .LOAD, type, {root})
	ir.builder_emit(&body, .EXTRACT, word, {ir.inst_get(body.function, whole).result, intern_lane(&mod, word, 2)})
	ir.builder_terminate(&body, .RETURN)
	entry, kernel := interface_test_function(&mod, "kernel")
	ir.builder_emit(&kernel, .CALL, 0, {helper})
	ir.builder_terminate(&kernel, .RETURN)
	test_entry(&mod, entry)

	iface, ok := build_entry_interface(&mod, entry, "custom", allocator = mod.allocator)
	// The whole-aggregate LOAD marks every member live, so the dead U8
	// field is kept alongside the accessed/extracted ones.
	if !testing.expect(t, ok && len(iface.push_members) == 3) { return }
	testing.expect_value(t, ir.name_get(&mod, iface.export_name), "custom")
	testing.expect_value(t, iface.push_members[0], ir.Push_Member{glob, ir.name_intern(&mod, "dead"), small, 16, 0})
	testing.expect_value(t, iface.push_members[1], ir.Push_Member{glob, li, wide, 24, 1})
	testing.expect_value(t, iface.push_members[2], ir.Push_Member{glob, stride, word, 32, 2})
	testing.expect(t, .Int64 in iface.required_caps && .Push_Constant_8_Bit in iface.required_caps)
}

@(test)
test_entry_interface_variant_collisions :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	diags: ir.Diagnostics
	ir.diagnostics_init(&diags)
	defer ir.diagnostics_destroy(&diags)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	vector := ir.type_intern(&mod.types, ir.Vector{word, 2})
	types := [2]ir.Type_Id{word, vector}
	push: [2]ir.Global_Id
	buffers: [2]ir.Global_Id
	entries: [2]ir.Func_Id
	for type, index in types {
		push[index] = ir.global_add(&mod, {type = type, binding = ir.Immediate_Binding{0}})
		buffers[index] = ir.global_add(&mod, {type = type, binding = ir.Storage_Binding{0, 0}})
	}
	for name, index in ([2]string{"first", "second"}) {
		entry, builder := interface_test_function(&mod, name)
		entries[index] = entry
		interface_test_use(&mod, &builder, push[index], .Immediate)
		interface_test_use(&mod, &builder, buffers[index], .Storage)
		ir.builder_terminate(&builder, .RETURN)
		test_entry(&mod, entry)
		iface, ok := build_entry_interface(&mod, entry, "", diags = &diags, allocator = mod.allocator)
		if !expect_success(t, ok, &diags) { return }
		testing.expect_value(t, iface.resources[0].type, types[index])
		testing.expect_value(t, iface.push_members[0].original_offset, u64(0))
		testing.expect_value(t, ir.name_get(&mod, iface.export_name), name)
	}
	for space in ([2]ir.Address_Space{.Storage, .Immediate}) {
		name := "duplicate_storage" if space == .Storage else "duplicate_immediate"
		entry, builder := interface_test_function(&mod, name)
		ir.builder_emit(&builder, .CALL, 0, {entries[0]})
		interface_test_use(&mod, &builder, buffers[1] if space == .Storage else push[1], space)
		ir.builder_terminate(&builder, .RETURN)
		test_entry(&mod, entry)
		_, ok := build_entry_interface(&mod, entry, "", diags = &diags, allocator = mod.allocator)
		testing.expect(t, !ok)
	}
	if testing.expect_value(t, diags.error_count, 2) {
		testing.expect_value(t, diags.items[0].message, "duplicate live descriptor binding")
		testing.expect_value(t, diags.items[1].message, "overlapping live immediate members")
	}
}

@(test)
test_entry_interface_binding_locator :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	uniform := ir.global_add(&mod, {name = ir.name_intern(&mod, "uniforms"), type = word, binding = ir.Constant_Binding{0, 3}})
	storage := ir.global_add(&mod, {name = ir.name_intern(&mod, "buffers"), type = word, binding = ir.Storage_Binding{0, 3}})
	ir.global_add(&mod, {type = word, binding = ir.Constant_Binding{0, 100}})
	entry, builder := interface_test_function(&mod, "kernel")
	interface_test_use(&mod, &builder, uniform, .Constant)
	interface_test_use(&mod, &builder, storage, .Storage)
	ir.builder_terminate(&builder, .RETURN)
	test_entry(&mod, entry)

	defaults, default_ok := build_entry_interface(&mod, entry, "", allocator = mod.allocator)
	if !testing.expect(t, default_ok && len(defaults.resources) == 2) { return }
	testing.expect_value(t, defaults.resources[0].binding, u32(3))
	testing.expect_value(t, defaults.resources[1].binding, u32(7))
	diags: ir.Diagnostics
	ir.diagnostics_init(&diags)
	defer ir.diagnostics_destroy(&diags)
	specialized: ir.Module
	if !expect_success(t, specialize_module(&mod, {}, &specialized, &diags), &diags) { return }
	defer ir.module_destroy(&specialized)
	base: u32 = 10
	locator := Binding_Locator{&base, proc(data: rawptr, name: string, kind: ir.Address_Space, raw: u32) -> (u32, u32, bool) {
		binding := (^u32)(data)^ + raw
		if kind == .Constant && name == "uniforms" { return 2, binding, true }
		if kind == .Storage && name == "buffers" { return 3, binding, true }
		return 0, 0, false
	}}
	iface, ok := build_entry_interface(&specialized, specialized.entry_points[0].function, "", locator, allocator = mod.allocator)
	if !testing.expect(t, ok && len(iface.resources) == 2) { return }
	testing.expect_value(t, iface.resources[0].set, u32(2))
	testing.expect_value(t, iface.resources[1].set, u32(3))
	testing.expect_value(t, iface.resources[0].binding, u32(13))
	testing.expect_value(t, iface.resources[1].binding, u32(13))
}

@(test)
test_entry_interface_escaped_immediate_and_local_size :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	type := ir.type_intern(&mod.types, ir.Struct{identity = {0, 1}, fields = {{type = word}, {type = word}}})
	push := ir.global_add(&mod, {type = type, binding = ir.Immediate_Binding{0}})
	workgroup := ir.global_add(&mod, {type = type, binding = ir.Workgroup_Binding{}, access = .Read_Write, zero_init = true})
	spec := ir.Spec_Const_Id(3)
	default := intern_lane(&mod, word, 32)
	ir.global_add(&mod, {type = word, binding = ir.Spec_Const_Binding{spec}, initializer = default})
	entry, builder := interface_test_function(&mod, "kernel")
	result := ir.type_intern(&mod.types, ir.Void{})
	builder.function.signature = ir.type_intern(&mod.types, ir.Signature{
		result = result, contexts = {{.Lane_Id, word}, {.Simdgroup_Size, word}},
	})
	lane := ir.builder_param(&builder, word)
	ir.builder_param(&builder, word, .Subgroup)
	ir.builder_emit(&builder, .IADD, word, {lane, default})
	root := interface_test_use(&mod, &builder, push, .Immediate)
	target := interface_test_use(&mod, &builder, workgroup, .Workgroup)
	loaded := ir.builder_emit(&builder, .LOAD, type, {root})
	ir.builder_emit(&builder, .STORE, 0, {target, ir.inst_get(builder.function, loaded).result})
	ir.builder_emit(&builder, .INPUT, word, {ir.Context_Kind.Workgroup_Thread_Index})
	ir.builder_terminate(&builder, .RETURN)
	test_entry(&mod, entry)
	mod.entry_points[0].workgroup_size[0] = spec
	iface, ok := build_entry_interface(&mod, entry, "", allocator = mod.allocator)
	if !testing.expect(t, ok) { return }
	testing.expect_value(t, len(iface.push_members), 2)
	testing.expect_value(t, iface.shared_memory_bytes, u64(8))
	testing.expect_value(t, iface.local_size[0].(ir.Spec_Const_Id), spec)
	testing.expect_value(t, iface.spec_constants[0].default_value, default)
	testing.expect_value(t, iface.builtins[0].kind, ir.Context_Kind.Workgroup_Thread_Index)
	testing.expect_value(t, len(iface.builtins), 2)
	testing.expect_value(t, iface.builtins[1].kind, ir.Context_Kind.Lane_Id)
	testing.expect(t, iface.workgroup_vars[0].zero_init && .Local_Size_Id in iface.required_caps)
}

@(test)
test_lowered_dead_spill_and_binding_liveness :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	array := ir.type_intern(&mod.types, ir.Array{word, u64(2)})
	ref := ir.type_intern(&mod.types, ir.Ref{word, .Storage, .Read_Write})
	unused := ir.global_add(&mod, {type = word, binding = ir.Storage_Binding{0, 0}, access = .Read_Write})
	input := ir.global_add(&mod, {type = array, binding = ir.Constant_Binding{0, 1}})
	push := ir.global_add(&mod, {type = word, binding = ir.Immediate_Binding{}})
	shared := ir.global_add(&mod, {type = word, binding = ir.Workgroup_Binding{}, access = .Read_Write})
	output := ir.global_add(&mod, {type = word, binding = ir.Storage_Binding{0, 7}, access = .Read_Write})
	helper, body := opt_test_function(&mod, 0, {ref, ref})
	params := ir.block_get(body.function, body.block).params
	one := intern_lane(&mod, word, 1)
	ir.builder_emit(&body, .ATOMICIADD, word, {params[1].value, one, ir.Execution_Scope.Device, ir.Memory_Order.Relaxed})
	ir.builder_terminate(&body, .RETURN)
	entry, builder := interface_test_function(&mod, "kernel")
	test_entry(&mod, entry)
	src := interface_test_use(&mod, &builder, input, .Constant)
	index := interface_test_use(&mod, &builder, push, .Immediate)
	scratch := interface_test_use(&mod, &builder, shared, .Workgroup)
	dead := interface_test_use(&mod, &builder, unused, .Storage)
	live := interface_test_use(&mod, &builder, output, .Storage)
	data := opt_test_emit(&builder, .LOAD, array, {src})
	offset := opt_test_emit(&builder, .LOAD, word, {index})
	item := opt_test_emit(&builder, .EXTRACT, word, {data, offset})
	value := opt_test_emit(&builder, .LOAD, word, {scratch})
	next := ir.builder_block(&builder)
	ir.builder_terminate(&builder, .BR, edges = {{next, {item, value}}})
	ir.builder_position(&builder, next)
	ir.builder_param(&builder, word)
	ir.builder_param(&builder, word)
	ir.builder_emit(&builder, .CALL, 0, {helper, dead, live})
	ir.builder_terminate(&builder, .RETURN)

	opt_test_verify(t, &mod)
	if !testing.expect(t, lower_for_target(&mod, entry, {.Dynamic_Aggregate_Index})) { return }
	testing.expect_value(t, opt_test_count(builder.function, .ALLOCA), 1)
	if !testing.expect(t, optimize(&mod, entry, OPT_POST_LOWER)) { return }
	opt_test_verify(t, &mod)
	testing.expect_value(t, opt_test_count(builder.function, .ALLOCA), 0)
	testing.expect_value(t, opt_test_count(body.function, .ATOMICIADD), 1)
	testing.expect_value(t, len(mod.globals), 1)
	iface, ok := build_entry_interface(&mod, mod.entry_points[0].function, "", allocator = mod.allocator)
	if !testing.expect(t, ok && len(iface.resources) == 1) { return }
	testing.expect_value(t, iface.resources[0].binding, u32(7))
	testing.expect_value(t, len(iface.push_members), 0)
	testing.expect_value(t, len(iface.workgroup_vars), 0)
}

@(test)
test_compute_target_lowering :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	diags: ir.Diagnostics
	ir.diagnostics_init(&diags)
	defer ir.diagnostics_destroy(&diags)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	signed := ir.type_intern(&mod.types, ir.Scalar.I32)
	packed := intern_lane(&mod, word, 0x7f80ff01)
	start := intern_lane(&mod, signed, 3)
	entry, builder := interface_test_function(&mod, "kernel")
	helper, body := interface_test_function(&mod, "helper")
	native, other := interface_test_function(&mod, "other")
	unused := ir.builder_emit(&other, .DOT4ADDI8, signed, {packed, packed, start})
	ir.builder_terminate(&other, .RETURN)
	test_entry(&mod, native)
	median := ir.builder_emit(&body, .IMED3, signed, {start, start, start})
	median_value := ir.inst_get(body.function, median).result
	dot := ir.builder_emit(&body, .DOT4ADDI8, signed, {packed, packed, median_value})
	dot_value := ir.inst_get(body.function, dot).result
	unsigned_dot := ir.builder_emit(&body, .DOT4ADDU8, word, {packed, packed, packed})
	ir.builder_emit(&body, .IADD, signed, {median_value, dot_value})
	ir.builder_terminate(&body, .RETURN)
	ir.builder_emit(&builder, .CALL, 0, {helper})
	ir.builder_terminate(&builder, .RETURN)
	test_entry(&mod, entry)
	if !expect_success(t, ir.verify_module(&mod, &diags, .Specialized), &diags) { return }

	flags := lower_flags({.Trinary_Minmax}, {.Integer_Dot_Product}, {.Integer_Dot_Product}, {}, {.Integer_Dot_Product})
	if !expect_success(t, lower_for_target(&mod, entry, flags, &diags), &diags) { return }
	testing.expect(t, ir.inst_get(body.function, median) == nil)
	testing.expect(t, ir.inst_get(body.function, dot) == nil && ir.inst_get(body.function, unsigned_dot) == nil)
	testing.expect_value(t, ir.inst_get(body.function, ir.value_get(body.function, median_value).inst).op, ir.Op.IMAX)
	testing.expect_value(t, ir.inst_get(body.function, ir.value_get(body.function, dot_value).inst).op, ir.Op.IADD)
	testing.expect_value(t, ir.inst_get(other.function, unused).op, ir.Op.DOT4ADDI8)
	testing.expect(t, ir.verify_module(&mod, &diags, .Specialized))
	mapping := ir.function_compact(body.function)
	defer delete(mapping)
	expect_success(t, ir.verify_module(&mod, &diags, .Specialized), &diags)
}

@(test)
test_compute_target_lowering_spill_and_rotate :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	diags: ir.Diagnostics
	ir.diagnostics_init(&diags)
	defer ir.diagnostics_destroy(&diags)
	word := ir.type_intern(&mod.types, ir.Scalar.U32)
	array := ir.type_intern(&mod.types, ir.Array{word, u64(4)})
	value := intern_lane(&mod, word, 1)
	entry, builder := interface_test_function(&mod, "kernel")
	body := ir.builder_block(&builder)
	ir.builder_terminate(&builder, .BR, edges = {{target = body}})
	ir.builder_position(&builder, body)
	index_inst := ir.builder_emit(&builder, .INPUT, word, {ir.Context_Kind.Workgroup_Thread_Index})
	index := ir.inst_get(builder.function, index_inst).result
	array_inst := ir.builder_emit(&builder, .CONSTRUCT, array, {value, value, value, value})
	initial := ir.inst_get(builder.function, array_inst).result
	insert := ir.builder_emit(&builder, .INSERT, array, {initial, value, index})
	extract := ir.builder_emit(&builder, .EXTRACT, word, {ir.inst_get(builder.function, insert).result, index})
	rotate := ir.builder_emit(&builder, .SIMDROTATE, word, {ir.inst_get(builder.function, extract).result, value})
	division := ir.builder_emit(&builder, .UDIV, word, {ir.inst_get(builder.function, rotate).result, value})
	remainder := ir.builder_emit(&builder, .UREM, word, {ir.inst_get(builder.function, division).result, value})
	ir.builder_terminate(&builder, .RETURN)
	test_entry(&mod, entry)
	if !expect_success(t, ir.verify_module(&mod, &diags, .Specialized), &diags) { return }
	flags := Lower_Flags{.Dynamic_Aggregate_Index, .Subgroup_Rotate, .Unsigned_Div_Mod}
	if !expect_success(t, lower_for_target(&mod, entry, flags, &diags), &diags) { return }
	for id in ([5]ir.Inst_Id{insert, extract, rotate, division, remainder}) {
		testing.expect(t, ir.inst_get(builder.function, id) == nil)
	}
	start := ir.block_get(builder.function, builder.function.entry)
	testing.expect_value(t, ir.inst_get(builder.function, start.instructions[0]).op, ir.Op.ALLOCA)
	if !expect_success(t, ir.verify_module(&mod, &diags, .Specialized), &diags) { return }
	iface, ok := build_entry_interface(&mod, entry, "", diags = &diags, allocator = mod.allocator)
	testing.expect(t, ok && .Subgroup_Shuffle in iface.required_caps && .Subgroup_Rotate not_in iface.required_caps)
}
