package spirv

import "../bento"
import "../ir"
import "core:os"
import "core:strings"
import "core:testing"

@(test)
emit_module_requires_target :: proc(t: ^testing.T) {
	_, err := emit_module(nil, nil, Target_Options{})
	testing.expect_value(t, err, Emit_Error.Invalid_Target)
}

@(private)
validate_spv :: proc(t: ^testing.T, bytes: []u8, envs: []string, loc := #caller_location) {
	file, file_err := os.create_temp_file("", "ternshift-emit-*.spv")
	if file_err != nil {
		testing.expectf(t, false, "create temp file: %v", file_err, loc)
		return
	}
	path := strings.clone(os.name(file), context.temp_allocator)
	_, write_err := os.write(file, bytes)
	os.close(file)
	defer os.remove(path)
	if write_err != nil {
		testing.expectf(t, false, "write spv: %v", write_err, loc)
		return
	}
	for env in envs {
		command := make([dynamic]string, context.temp_allocator)
		append(&command, "spirv-val", "--target-env", env, "--allow-localsizeid", path)
		state, stdout, stderr, exec_err := os.process_exec({command = command[:]}, context.temp_allocator)
		defer delete(stdout, context.temp_allocator)
		defer delete(stderr, context.temp_allocator)
		if exec_err != nil {
			testing.expectf(t, false, "spirv-val %s: %v", env, exec_err, loc)
			return
		}
		if !state.success || len(stderr) != 0 {
			testing.expectf(t, false, "spirv-val %s exit=%d out=%s err=%s", env, state.exit_code, string(stdout), string(stderr), loc)
			return
		}
	}
	testing.expect(t, true, loc = loc)
}

@(private)
res_of :: proc(function: ^ir.Function, id: ir.Inst_Id) -> ir.Value_Id {
	inst := ir.inst_get(function, id)
	if inst == nil { return 0 }
	return inst.result
}

@(private)
emit_global_ref :: proc(builder: ^ir.Builder, global: ir.Global_Id, ref_type: ir.Type_Id) -> ir.Value_Id {
	return res_of(builder.function, ir.builder_emit(builder, .GLOBAL, ref_type, {global}))
}

@(private)
emit_access :: proc(builder: ^ir.Builder, base: ir.Value_Id, ref_type: ir.Type_Id, index: ir.Operand) -> ir.Value_Id {
	return res_of(builder.function, ir.builder_emit(builder, .ACCESS, ref_type, {base, index}))
}

@(private)
emit_load :: proc(builder: ^ir.Builder, type: ir.Type_Id, pointer: ir.Value_Id) -> ir.Value_Id {
	return res_of(builder.function, ir.builder_emit(builder, .LOAD, type, {pointer}))
}

@(private)
buffer_global :: proc(mod: ^ir.Module, name: string, element: ir.Type_Id, access: ir.Access_Mode, decl: ir.Decl_Id) -> ir.Global_Id {
	types := &mod.types
	runtime_array := ir.type_intern(types, ir.Array{element, ir.Runtime_Count{}})
	fields := make([]ir.Field, 1, mod.allocator)
	fields[0] = {name = ir.name_intern(mod, name), type = runtime_array}
	wrapper_value := ir.Struct{identity = {mod.id, decl}, fields = fields, layout = .Std430}
	wrapper := ir.type_intern(types, wrapper_value)
	return ir.global_add(mod, {name = ir.name_intern(mod, name), type = wrapper, binding = ir.Storage_Binding{}, access = access})
}

// load_buffer_element loads buf[index] from a storage buffer global.
@(private)
load_buffer_element :: proc(builder: ^ir.Builder, mod: ^ir.Module, global: ir.Global_Id, wrapper: ir.Type_Id, element: ir.Type_Id, access: ir.Access_Mode, index: ir.Value_Id) -> ir.Value_Id {
	types := &mod.types
	root := emit_global_ref(builder, global, ir.type_intern(types, ir.Ref{wrapper, .Storage, access}))
	elem_ref := res_of(builder.function, ir.builder_emit(builder, .ACCESS, ir.type_intern(types, ir.Ref{element, .Storage, access}), {root, ir.Literal_Operand(0), index}))
	return emit_load(builder, element, elem_ref)
}

@(private)
store_buffer_element :: proc(builder: ^ir.Builder, mod: ^ir.Module, global: ir.Global_Id, wrapper: ir.Type_Id, element: ir.Type_Id, index: ir.Value_Id, value: ir.Value_Id) {
	types := &mod.types
	root := emit_global_ref(builder, global, ir.type_intern(types, ir.Ref{wrapper, .Storage, .Write}))
	elem_ref := res_of(builder.function, ir.builder_emit(builder, .ACCESS, ir.type_intern(types, ir.Ref{element, .Storage, .Write}), {root, ir.Literal_Operand(0), index}))
	ir.builder_emit(builder, .STORE, 0, {elem_ref, value})
}

@(test)
emit_vector_add_validates :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	types := &mod.types
	u32_type := ir.type_intern(types, ir.Scalar.U32)
	f32_type := ir.type_intern(types, ir.Scalar.F32)
	u32_vec3 := ir.type_intern(types, ir.Vector{u32_type, 3})
	void_type := ir.type_intern(types, ir.Void{})

	a_global := buffer_global(&mod, "a", f32_type, .Read, 1)
	b_global := buffer_global(&mod, "b", f32_type, .Read, 2)
	c_global := buffer_global(&mod, "c", f32_type, .Write, 3)
	a_wrapper, _ := ir.global_get(&mod, a_global)
	b_wrapper, _ := ir.global_get(&mod, b_global)
	c_wrapper, _ := ir.global_get(&mod, c_global)
	push_fields := make([]ir.Field, 1, mod.allocator)
	push_fields[0] = {name = ir.name_intern(&mod, "scale"), type = f32_type}
	push_struct_value := ir.Struct{identity = {mod.id, ir.Decl_Id(31)}, fields = push_fields}
	push_struct := ir.type_intern(types, push_struct_value)
	push_global := ir.global_add(&mod, {name = ir.name_intern(&mod, "scale"), type = push_struct, binding = ir.Immediate_Binding{offset = 0}, access = .Read})

	helper_signature := ir.type_intern(types, ir.Signature{params = {f32_type, f32_type}, result = f32_type})
	helper_id := ir.function_add(&mod, ir.name_intern(&mod, "add_pair"), helper_signature, .Specialized)
	helper := ir.function_get(&mod, helper_id)
	helper_builder := ir.builder_init(helper)
	ir.builder_block(&helper_builder)
	left := ir.builder_param(&helper_builder, f32_type)
	right := ir.builder_param(&helper_builder, f32_type)
	sum := res_of(helper, ir.builder_emit(&helper_builder, .FADD, f32_type, {left, right}))
	ir.builder_terminate(&helper_builder, .RETURN, {sum})

	signature := ir.type_intern(types, ir.Signature{result = void_type})
	entry_id := ir.function_add(&mod, ir.name_intern(&mod, "main"), signature, .Specialized)
	append(&mod.entry_points, {function = entry_id, export_name = ir.name_intern(&mod, "main"), stage = .Compute, workgroup_size = {u32(64), u32(1), u32(1)}})
	function := ir.function_get(&mod, entry_id)
	builder := ir.builder_init(function)
	ir.builder_block(&builder)
	gid := res_of(function, ir.builder_emit(&builder, .INPUT, u32_vec3, {ir.Context_Kind.Dispatch_Thread_Id}))
	idx := res_of(function, ir.builder_emit(&builder, .EXTRACT, u32_type, {gid, ir.Literal_Operand(0)}))
	wid := res_of(function, ir.builder_emit(&builder, .INPUT, u32_vec3, {ir.Context_Kind.Workgroup_Id}))
	_ = res_of(function, ir.builder_emit(&builder, .EXTRACT, u32_type, {wid, ir.Literal_Operand(0)}))
	push_root := emit_global_ref(&builder, push_global, ir.type_intern(types, ir.Ref{push_struct, .Immediate, .Read}))
	push_ref := emit_access(&builder, push_root, ir.type_intern(types, ir.Ref{f32_type, .Immediate, .Read}), ir.Literal_Operand(0))
	scale_member := emit_load(&builder, f32_type, push_ref)
	_ = scale_member
	a_value := load_buffer_element(&builder, &mod, a_global, a_wrapper.type, f32_type, .Read, idx)
	b_value := load_buffer_element(&builder, &mod, b_global, b_wrapper.type, f32_type, .Read, idx)
	called := res_of(function, ir.builder_emit(&builder, .CALL, f32_type, {helper_id, a_value, b_value}))
	scaled := res_of(function, ir.builder_emit(&builder, .FADD, f32_type, {called, scale_member}))
	store_buffer_element(&builder, &mod, c_global, c_wrapper.type, f32_type, idx, scaled)
	ir.builder_terminate(&builder, .RETURN)

	iface := ir.Entry_Interface{
		entry_name = ir.name_intern(&mod, "main"),
		export_name = ir.name_intern(&mod, "main"),
		stage = .Compute,
		local_size = {u32(64), u32(1), u32(1)},
		resources = {
			{global = a_global, name = ir.name_intern(&mod, "a"), type = a_wrapper.type, space = .Storage, access = .Read, set = 0, binding = 0, layout = .Std430},
			{global = b_global, name = ir.name_intern(&mod, "b"), type = b_wrapper.type, space = .Storage, access = .Read, set = 0, binding = 1, layout = .Std430},
			{global = c_global, name = ir.name_intern(&mod, "c"), type = c_wrapper.type, space = .Storage, access = .Write, set = 0, binding = 2, layout = .Std430},
		},
		push_members = {{global = push_global, name = ir.name_intern(&mod, "scale"), type = f32_type, original_offset = 0, remapped_index = 0}},
		builtins = {{kind = .Dispatch_Thread_Id, type = u32_vec3}, {kind = .Workgroup_Id, type = u32_vec3}},
	}
	bytes, err := emit_module(&mod, &iface, {vulkan = .V1_2})
	if !testing.expect_value(t, err, Emit_Error.None) { return }
	testing.expect(t, len(bytes) > 0)
	validate_spv(t, bytes, {"vulkan1.2"})
	delete(bytes)
}

@(test)
emit_reduction_validates :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	types := &mod.types
	u32_type := ir.type_intern(types, ir.Scalar.U32)
	f32_type := ir.type_intern(types, ir.Scalar.F32)
	f32_vec2 := ir.type_intern(types, ir.Vector{f32_type, 2})
	void_type := ir.type_intern(types, ir.Void{})

	in_global := buffer_global(&mod, "input", f32_type, .Read, 11)
	out_global := buffer_global(&mod, "output", f32_type, .Write, 12)
	in_wrapper, _ := ir.global_get(&mod, in_global)
	out_wrapper, _ := ir.global_get(&mod, out_global)
	shared_array := ir.type_intern(types, ir.Array{f32_type, u64(64)})
	shared_global := ir.global_add(&mod, {name = ir.name_intern(&mod, "shared"), type = shared_array, binding = ir.Workgroup_Binding{}, access = .Read_Write, zero_init = true})

	signature := ir.type_intern(types, ir.Signature{result = void_type})
	entry_id := ir.function_add(&mod, ir.name_intern(&mod, "reduce"), signature, .Specialized)
	append(&mod.entry_points, {function = entry_id, export_name = ir.name_intern(&mod, "reduce"), stage = .Compute, workgroup_size = {u32(64), u32(1), u32(1)}})
	function := ir.function_get(&mod, entry_id)
	builder := ir.builder_init(function)
	ir.builder_block(&builder)
	lane := res_of(function, ir.builder_emit(&builder, .INPUT, u32_type, {ir.Context_Kind.Workgroup_Thread_Index}))
	subgroup_size := res_of(function, ir.builder_emit(&builder, .INPUT, u32_type, {ir.Context_Kind.Simdgroup_Size}))
	_ = subgroup_size
	input_value := load_buffer_element(&builder, &mod, in_global, in_wrapper.type, f32_type, .Read, lane)
	shared_ref := emit_global_ref(&builder, shared_global, ir.type_intern(types, ir.Ref{shared_array, .Workgroup, .Read_Write}))
	shared_elem := emit_access(&builder, shared_ref, ir.type_intern(types, ir.Ref{f32_type, .Workgroup, .Read_Write}), lane)
	ir.builder_emit(&builder, .STORE, 0, {shared_elem, input_value})
	// Acquire_Release with a Workgroup memory scope must emit semantics
	// 0x108 (AcquireRelease | WorkgroupMemory) for spirv-val to accept.
	ir.builder_emit(&builder, .BARRIER, 0, {ir.Execution_Scope.Workgroup, ir.Execution_Scope.Workgroup, ir.Memory_Order.Acquire_Release})
	loaded := emit_load(&builder, f32_type, shared_elem)
	mask := ir.const_intern(&mod.constants, types, u32_type, ir.Literal{{16}})
	shuffled := res_of(function, ir.builder_emit(&builder, .SIMDSHUFFLEXOR, f32_type, {loaded, mask}))
	summed := res_of(function, ir.builder_emit(&builder, .FADD, f32_type, {loaded, shuffled}))
	packed := ir.const_intern(&mod.constants, types, u32_type, ir.Literal{{0x3f803f80}})
	unpacked := res_of(function, ir.builder_emit(&builder, .UNPACKHALF2X16, f32_vec2, {packed}))
	first_lane := res_of(function, ir.builder_emit(&builder, .EXTRACT, f32_type, {unpacked, ir.Literal_Operand(0)}))
	fused := res_of(function, ir.builder_emit(&builder, .FMA, f32_type, {summed, first_lane, loaded}))
	store_buffer_element(&builder, &mod, out_global, out_wrapper.type, f32_type, lane, fused)
	ir.builder_terminate(&builder, .RETURN)

	iface := ir.Entry_Interface{
		entry_name = ir.name_intern(&mod, "reduce"),
		export_name = ir.name_intern(&mod, "reduce"),
		stage = .Compute,
		local_size = {u32(64), u32(1), u32(1)},
		shared_memory_bytes = 256,
		resources = {
			{global = in_global, name = ir.name_intern(&mod, "input"), type = in_wrapper.type, space = .Storage, access = .Read, set = 0, binding = 0, layout = .Std430},
			{global = out_global, name = ir.name_intern(&mod, "output"), type = out_wrapper.type, space = .Storage, access = .Write, set = 0, binding = 1, layout = .Std430},
		},
		workgroup_vars = {{global = shared_global, name = ir.name_intern(&mod, "shared"), type = shared_array, bytes = 256, alignment = 4, zero_init = true}},
		builtins = {{kind = .Workgroup_Thread_Index, type = u32_type}, {kind = .Simdgroup_Size, type = u32_type}},
	}
	bytes, err := emit_module(&mod, &iface, {vulkan = .V1_2})
	if !testing.expect_value(t, err, Emit_Error.None) { return }
	testing.expect(t, len(bytes) > 0)
	validate_spv(t, bytes, {"vulkan1.2"})
	delete(bytes)
}

@(test)
emit_dead_push_member_and_spec_size_validates :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	types := &mod.types
	u32_type := ir.type_intern(types, ir.Scalar.U32)
	f32_type := ir.type_intern(types, ir.Scalar.F32)
	void_type := ir.type_intern(types, ir.Void{})

	out_global := buffer_global(&mod, "out", f32_type, .Write, 21)
	out_wrapper, _ := ir.global_get(&mod, out_global)
	p3_fields := make([]ir.Field, 2, mod.allocator)
	p3_fields[0] = {name = ir.name_intern(&mod, "dead"), type = f32_type}
	p3_fields[1] = {name = ir.name_intern(&mod, "live"), type = f32_type}
	p3_value := ir.Struct{identity = {mod.id, ir.Decl_Id(32)}, fields = p3_fields}
	p3_type := ir.type_intern(types, p3_value)
	live_global := ir.global_add(&mod, {name = ir.name_intern(&mod, "live"), type = p3_type, binding = ir.Immediate_Binding{offset = 0}, access = .Read})
	default_size := ir.const_intern(&mod.constants, types, u32_type, ir.Literal{{32}})

	signature := ir.type_intern(types, ir.Signature{result = void_type})
	entry_id := ir.function_add(&mod, ir.name_intern(&mod, "kernel"), signature, .Specialized)
	append(&mod.entry_points, {function = entry_id, export_name = ir.name_intern(&mod, "kernel_export3"), stage = .Compute, workgroup_size = {ir.Spec_Const_Id(7), u32(1), u32(1)}})
	function := ir.function_get(&mod, entry_id)
	builder := ir.builder_init(function)
	ir.builder_block(&builder)
	lane := res_of(function, ir.builder_emit(&builder, .INPUT, u32_type, {ir.Context_Kind.Workgroup_Thread_Index}))
	push_root := emit_global_ref(&builder, live_global, ir.type_intern(types, ir.Ref{p3_type, .Immediate, .Read}))
	push_ref := emit_access(&builder, push_root, ir.type_intern(types, ir.Ref{f32_type, .Immediate, .Read}), ir.Literal_Operand(1))
	live_value := emit_load(&builder, f32_type, push_ref)
	store_buffer_element(&builder, &mod, out_global, out_wrapper.type, f32_type, lane, live_value)
	ir.builder_terminate(&builder, .RETURN)

	iface := ir.Entry_Interface{
		entry_name = ir.name_intern(&mod, "kernel"),
		export_name = ir.name_intern(&mod, "kernel_export3"),
		stage = .Compute,
		local_size = {ir.Spec_Const_Id(7), u32(1), u32(1)},
		resources = {
			{global = out_global, name = ir.name_intern(&mod, "out"), type = out_wrapper.type, space = .Storage, access = .Write, set = 0, binding = 0, layout = .Std430},
		},
		push_members = {{global = live_global, name = ir.name_intern(&mod, "live"), type = f32_type, original_offset = 16, remapped_index = 0}},
		spec_constants = {{id = ir.Spec_Const_Id(7), constant_id = 7, name = ir.name_intern(&mod, "local_size_x"), type = u32_type, default_value = default_size}},
		builtins = {{kind = .Workgroup_Thread_Index, type = u32_type}},
	}
	bytes, err := emit_module(&mod, &iface, {vulkan = .V1_3})
	if !testing.expect_value(t, err, Emit_Error.None) { return }
	testing.expect(t, len(bytes) > 0)
	validate_spv(t, bytes, {"vulkan1.3", "vulkan1.4"})
	delete(bytes)
}

@(test)
emit_spec_constant_reused_in_body_validates :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	types := &mod.types
	u32_type := ir.type_intern(types, ir.Scalar.U32)
	f32_type := ir.type_intern(types, ir.Scalar.F32)
	void_type := ir.type_intern(types, ir.Void{})

	out_global := buffer_global(&mod, "out", f32_type, .Write, 41)
	out_wrapper, _ := ir.global_get(&mod, out_global)
	default_size := ir.const_intern(&mod.constants, types, u32_type, ir.Literal{{32}})
	spec_size := ir.const_intern(&mod.constants, types, u32_type, ir.Spec_Const_Id(9))

	signature := ir.type_intern(types, ir.Signature{result = void_type})
	entry_id := ir.function_add(&mod, ir.name_intern(&mod, "kernel"), signature, .Specialized)
	append(&mod.entry_points, {function = entry_id, export_name = ir.name_intern(&mod, "kernel_spec_reuse"), stage = .Compute, workgroup_size = {ir.Spec_Const_Id(9), u32(1), u32(1)}})
	function := ir.function_get(&mod, entry_id)
	builder := ir.builder_init(function)
	ir.builder_block(&builder)
	lane := res_of(function, ir.builder_emit(&builder, .INPUT, u32_type, {ir.Context_Kind.Workgroup_Thread_Index}))
	index := res_of(function, ir.builder_emit(&builder, .IADD, u32_type, {lane, spec_size}))
	value := res_of(function, ir.builder_emit(&builder, .CONVERT, f32_type, {u32_type, index}))
	store_buffer_element(&builder, &mod, out_global, out_wrapper.type, f32_type, index, value)
	ir.builder_terminate(&builder, .RETURN)

	iface := ir.Entry_Interface{
		entry_name = ir.name_intern(&mod, "kernel"),
		export_name = ir.name_intern(&mod, "kernel_spec_reuse"),
		stage = .Compute,
		local_size = {ir.Spec_Const_Id(9), u32(1), u32(1)},
		resources = {
			{global = out_global, name = ir.name_intern(&mod, "out"), type = out_wrapper.type, space = .Storage, access = .Write, set = 0, binding = 0, layout = .Std430},
		},
		spec_constants = {{id = ir.Spec_Const_Id(9), constant_id = 9, name = ir.name_intern(&mod, "local_size_x"), type = u32_type, default_value = default_size}},
		builtins = {{kind = .Workgroup_Thread_Index, type = u32_type}},
	}
	bytes, err := emit_module(&mod, &iface, {vulkan = .V1_3})
	if !testing.expect_value(t, err, Emit_Error.None) { return }
	testing.expect(t, len(bytes) > 0)
	validate_spv(t, bytes, {"vulkan1.3", "vulkan1.4"})
	delete(bytes)
}

@(test)
emit_whole_push_struct_load_validates :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	types := &mod.types
	u32_type := ir.type_intern(types, ir.Scalar.U32)
	f32_type := ir.type_intern(types, ir.Scalar.F32)
	void_type := ir.type_intern(types, ir.Void{})

	out_global := buffer_global(&mod, "out", f32_type, .Write, 51)
	out_wrapper, _ := ir.global_get(&mod, out_global)
	params_fields := make([]ir.Field, 3, mod.allocator)
	params_fields[0] = {name = ir.name_intern(&mod, "experts"), type = u32_type}
	params_fields[1] = {name = ir.name_intern(&mod, "scale"), type = f32_type}
	params_fields[2] = {name = ir.name_intern(&mod, "count"), type = u32_type}
	params_value := ir.Struct{identity = {mod.id, ir.Decl_Id(52)}, fields = params_fields, layout = .Std430}
	params_type := ir.type_intern(types, params_value)
	push_global := ir.global_add(&mod, {name = ir.name_intern(&mod, "pc"), type = params_type, binding = ir.Immediate_Binding{offset = 0}, access = .Read})

	helper_signature := ir.type_intern(types, ir.Signature{params = {params_type}, result = f32_type})
	helper_id := ir.function_add(&mod, ir.name_intern(&mod, "use_whole"), helper_signature, .Specialized)
	helper := ir.function_get(&mod, helper_id)
	helper_builder := ir.builder_init(helper)
	ir.builder_block(&helper_builder)
	whole_param := ir.builder_param(&helper_builder, params_type)
	scale := res_of(helper, ir.builder_emit(&helper_builder, .EXTRACT, f32_type, {whole_param, ir.Literal_Operand(1)}))
	ir.builder_terminate(&helper_builder, .RETURN, {scale})

	signature := ir.type_intern(types, ir.Signature{result = void_type})
	entry_id := ir.function_add(&mod, ir.name_intern(&mod, "kernel"), signature, .Specialized)
	append(&mod.entry_points, {function = entry_id, export_name = ir.name_intern(&mod, "kernel_whole_push"), stage = .Compute, workgroup_size = {u32(64), u32(1), u32(1)}})
	function := ir.function_get(&mod, entry_id)
	builder := ir.builder_init(function)
	ir.builder_block(&builder)
	lane := res_of(function, ir.builder_emit(&builder, .INPUT, u32_type, {ir.Context_Kind.Workgroup_Thread_Index}))
	push_root := emit_global_ref(&builder, push_global, ir.type_intern(types, ir.Ref{params_type, .Immediate, .Read}))
	whole := emit_load(&builder, params_type, push_root)
	scaled := res_of(function, ir.builder_emit(&builder, .CALL, f32_type, {helper_id, whole}))
	store_buffer_element(&builder, &mod, out_global, out_wrapper.type, f32_type, lane, scaled)
	ir.builder_terminate(&builder, .RETURN)

	iface := ir.Entry_Interface{
		entry_name = ir.name_intern(&mod, "kernel"),
		export_name = ir.name_intern(&mod, "kernel_whole_push"),
		stage = .Compute,
		local_size = {u32(64), u32(1), u32(1)},
		resources = {
			{global = out_global, name = ir.name_intern(&mod, "out"), type = out_wrapper.type, space = .Storage, access = .Write, set = 0, binding = 0, layout = .Std430},
		},
		// Only "scale" is live in the push block: the whole load must
		// still reconstruct the plain Params value (null for the dead
		// fields) instead of loading the plain type from the Block
		// pointer, which spirv-val rejects.
		push_members = {
			{global = push_global, name = ir.name_intern(&mod, "scale"), type = f32_type, original_offset = 4, remapped_index = 0},
		},
		builtins = {{kind = .Workgroup_Thread_Index, type = u32_type}},
	}
	bytes, err := emit_module(&mod, &iface, {vulkan = .V1_2})
	if !testing.expect_value(t, err, Emit_Error.None) { return }
	testing.expect(t, len(bytes) > 0)
	validate_spv(t, bytes, {"vulkan1.2"})
	delete(bytes)
}

@(test)
emit_thread_local_access_chain_validates :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	types := &mod.types
	u32_type := ir.type_intern(types, ir.Scalar.U32)
	f32_type := ir.type_intern(types, ir.Scalar.F32)
	void_type := ir.type_intern(types, ir.Void{})

	out_global := buffer_global(&mod, "out", f32_type, .Write, 61)
	out_wrapper, _ := ir.global_get(&mod, out_global)
	local_fields := make([]ir.Field, 1, mod.allocator)
	local_fields[0] = {name = ir.name_intern(&mod, "value"), type = f32_type}
	local_struct := ir.type_intern(types, ir.Struct{identity = {mod.id, ir.Decl_Id(62)}, fields = local_fields})
	local_struct_ref := ir.type_intern(types, ir.Ref{local_struct, .Thread, .Read_Write})
	local_scalar_ref := ir.type_intern(types, ir.Ref{f32_type, .Thread, .Read_Write})

	signature := ir.type_intern(types, ir.Signature{result = void_type})
	entry_id := ir.function_add(&mod, ir.name_intern(&mod, "local"), signature, .Specialized)
	append(&mod.entry_points, {function = entry_id, export_name = ir.name_intern(&mod, "local"), stage = .Compute, workgroup_size = {u32(64), u32(1), u32(1)}})
	function := ir.function_get(&mod, entry_id)
	builder := ir.builder_init(function)
	ir.builder_block(&builder)
	lane := res_of(function, ir.builder_emit(&builder, .INPUT, u32_type, {ir.Context_Kind.Workgroup_Thread_Index}))
	slot := res_of(function, ir.builder_emit(&builder, .ALLOCA, local_struct_ref, {local_struct}))
	field := res_of(function, ir.builder_emit(&builder, .ACCESS, local_scalar_ref, {slot, ir.Literal_Operand(0)}))
	value := ir.const_intern(&mod.constants, types, f32_type, ir.Literal{{0x3f800000}})
	ir.builder_emit(&builder, .STORE, 0, {field, value})
	loaded := emit_load(&builder, f32_type, field)
	ir.builder_emit(&builder, .ALLOCA, local_scalar_ref, {f32_type})
	uninitialized := res_of(function, ir.builder_emit(&builder, .ALLOCA, local_scalar_ref, {f32_type}))
	emit_load(&builder, f32_type, uninitialized)
	temp := res_of(function, ir.builder_emit(&builder, .ALLOCA, local_scalar_ref, {f32_type}))
	ir.builder_emit(&builder, .STORE, 0, {temp, loaded})
	copied := emit_load(&builder, f32_type, temp)
	store_buffer_element(&builder, &mod, out_global, out_wrapper.type, f32_type, lane, copied)
	ir.builder_terminate(&builder, .RETURN)

	iface := ir.Entry_Interface{
		entry_name = ir.name_intern(&mod, "local"),
		export_name = ir.name_intern(&mod, "local"),
		stage = .Compute,
		local_size = {u32(64), u32(1), u32(1)},
		resources = {
			{global = out_global, name = ir.name_intern(&mod, "out"), type = out_wrapper.type, space = .Storage, access = .Write, set = 0, binding = 0, layout = .Std430},
		},
		builtins = {{kind = .Workgroup_Thread_Index, type = u32_type}},
	}
	bytes, err := emit_module(&mod, &iface, {vulkan = .V1_2})
	if !testing.expect_value(t, err, Emit_Error.None) { return }
	testing.expect(t, len(bytes) > 0)
	validate_spv(t, bytes, {"vulkan1.2"})
	words := transmute([]u32)bytes
	testing.expect(t, instr_has_opcode(words[5:], 1))
	locals := 0
	for offset := 5; offset < len(words); offset += int(words[offset] >> 16) {
		if words[offset] & 0xffff == 59 && words[offset+3] == 7 { locals += 1 }
	}
	testing.expect_value(t, locals, 1)
	delete(bytes)
}

@(test)
emit_nested_return_merges :: proc(t: ^testing.T) {
	mod, ok := bento.compile_source("sample", `
fn choose(value: u32) -> u32 {
	if value == 0 { return 10; }
	else if value == 1 { return 20; }
	else { return 30; }
}
[[stage(.Compute), workgroup_size(1)]]
fn main() { let result = choose(2); }
`)
	if !testing.expect(t, ok) { return }
	defer bento.compile_destroy(mod)
	iface := ir.Entry_Interface{export_name = ir.name_intern(mod, "main"), stage = .Compute, local_size = {u32(1), u32(1), u32(1)}}
	bytes, err := emit_module(mod, &iface, {vulkan = .V1_2})
	if !testing.expect_value(t, err, Emit_Error.None) { return }
	defer delete(bytes)
	validate_spv(t, bytes, {"vulkan1.2"})
	unreachable := 0
	for opcode in instr_opcodes((transmute([]u32)bytes)[5:]) {
		if opcode == 255 { unreachable += 1 }
	}
	testing.expect_value(t, unreachable, 2)
}

@(test)
emit_vector_scalar_broadcast_validates :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	types := &mod.types
	u32_type := ir.type_intern(types, ir.Scalar.U32)
	f32_type := ir.type_intern(types, ir.Scalar.F32)
	b32_type := ir.type_intern(types, ir.Scalar.B32)
	vec4_f32 := ir.type_intern(types, ir.Vector{f32_type, 4})
	vec4_b32 := ir.type_intern(types, ir.Vector{b32_type, 4})
	void_type := ir.type_intern(types, ir.Void{})

	out_global := buffer_global(&mod, "out", vec4_f32, .Write, 71)
	out_wrapper, _ := ir.global_get(&mod, out_global)
	signature := ir.type_intern(types, ir.Signature{result = void_type})
	entry_id := ir.function_add(&mod, ir.name_intern(&mod, "broadcast"), signature, .Specialized)
	append(&mod.entry_points, {function = entry_id, export_name = ir.name_intern(&mod, "broadcast"), stage = .Compute, workgroup_size = {u32(64), u32(1), u32(1)}})
	function := ir.function_get(&mod, entry_id)
	builder := ir.builder_init(function)
	ir.builder_block(&builder)
	lane := res_of(function, ir.builder_emit(&builder, .INPUT, u32_type, {ir.Context_Kind.Workgroup_Thread_Index}))
	vector_const := ir.const_intern(&mod.constants, types, vec4_f32, ir.Literal{{0x3f800000, 0x40000000, 0x40400000, 0x40800000}})
	scalar_const := ir.const_intern(&mod.constants, types, f32_type, ir.Literal{{0x40000000}})
	mul := res_of(function, ir.builder_emit(&builder, .FMUL, vec4_f32, {vector_const, scalar_const}))
	add := res_of(function, ir.builder_emit(&builder, .FADD, vec4_f32, {scalar_const, mul}))
	cmp := res_of(function, ir.builder_emit(&builder, .FGT, vec4_b32, {vec4_f32, scalar_const, add}))
	zero := ir.const_intern(&mod.constants, types, u32_type, ir.Literal{{0}})
	first := res_of(function, ir.builder_emit(&builder, .IEQ, b32_type, {u32_type, lane, zero}))
	whole := res_of(function, ir.builder_emit(&builder, .SELECT, vec4_f32, {first, mul, add}))
	mask := ir.const_intern(&mod.constants, types, vec4_b32, ir.Literal{{1, 0, 1, 0}})
	masked := res_of(function, ir.builder_emit(&builder, .SELECT, vec4_f32, {mask, whole, scalar_const}))
	selected := res_of(function, ir.builder_emit(&builder, .SELECT, vec4_f32, {cmp, masked, add}))
	store_buffer_element(&builder, &mod, out_global, out_wrapper.type, vec4_f32, lane, selected)
	ir.builder_terminate(&builder, .RETURN)

	iface := ir.Entry_Interface{
		entry_name = ir.name_intern(&mod, "broadcast"),
		export_name = ir.name_intern(&mod, "broadcast"),
		stage = .Compute,
		local_size = {u32(64), u32(1), u32(1)},
		resources = {
			{global = out_global, name = ir.name_intern(&mod, "out"), type = out_wrapper.type, space = .Storage, access = .Write, set = 0, binding = 0, layout = .Std430},
		},
		builtins = {{kind = .Workgroup_Thread_Index, type = u32_type}},
	}
	bytes, err := emit_module(&mod, &iface, {vulkan = .V1_2})
	if !testing.expect_value(t, err, Emit_Error.None) { return }
	testing.expect(t, len(bytes) > 0)
	validate_spv(t, bytes, {"vulkan1.2"})
	delete(bytes)
}

@(test)
emit_relaxed_atomic_semantics_validates :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	types := &mod.types
	u32_type := ir.type_intern(types, ir.Scalar.U32)
	void_type := ir.type_intern(types, ir.Void{})

	out_global := buffer_global(&mod, "out", u32_type, .Write, 81)
	out_wrapper, _ := ir.global_get(&mod, out_global)
	counter_global := ir.global_add(&mod, {
		name = ir.name_intern(&mod, "counter"),
		type = u32_type,
		binding = ir.Workgroup_Binding{},
		access = .Read_Write,
		zero_init = true,
	})

	signature := ir.type_intern(types, ir.Signature{result = void_type})
	entry_id := ir.function_add(&mod, ir.name_intern(&mod, "atomic_relaxed"), signature, .Specialized)
	append(&mod.entry_points, {function = entry_id, export_name = ir.name_intern(&mod, "atomic_relaxed"), stage = .Compute, workgroup_size = {u32(64), u32(1), u32(1)}})
	function := ir.function_get(&mod, entry_id)
	builder := ir.builder_init(function)
	ir.builder_block(&builder)
	lane := res_of(function, ir.builder_emit(&builder, .INPUT, u32_type, {ir.Context_Kind.Workgroup_Thread_Index}))
	counter_ref := emit_global_ref(&builder, counter_global, ir.type_intern(types, ir.Ref{u32_type, .Workgroup, .Read_Write}))
	one := ir.const_intern(&mod.constants, types, u32_type, ir.Literal{{1}})
	// Relaxed atomics must emit memory semantics None (0), not
	// WorkgroupMemory (0x100); Vulkan rejects storage-class memory bits
	// paired with a relaxed memory order.
	old := res_of(function, ir.builder_emit(&builder, .ATOMICIADD, u32_type, {
		counter_ref, one, ir.Execution_Scope.Workgroup, ir.Memory_Order.Relaxed,
	}))
	store_buffer_element(&builder, &mod, out_global, out_wrapper.type, u32_type, lane, old)
	ir.builder_terminate(&builder, .RETURN)

	iface := ir.Entry_Interface{
		entry_name = ir.name_intern(&mod, "atomic_relaxed"),
		export_name = ir.name_intern(&mod, "atomic_relaxed"),
		stage = .Compute,
		local_size = {u32(64), u32(1), u32(1)},
		shared_memory_bytes = 4,
		resources = {
			{global = out_global, name = ir.name_intern(&mod, "out"), type = out_wrapper.type, space = .Storage, access = .Write, set = 0, binding = 0, layout = .Std430},
		},
		workgroup_vars = {{global = counter_global, name = ir.name_intern(&mod, "counter"), type = u32_type, bytes = 4, alignment = 4, zero_init = true}},
		builtins = {{kind = .Workgroup_Thread_Index, type = u32_type}},
	}
	bytes, err := emit_module(&mod, &iface, {vulkan = .V1_2})
	if !testing.expect_value(t, err, Emit_Error.None) { return }
	testing.expect(t, len(bytes) > 0)
	validate_spv(t, bytes, {"vulkan1.2"})
	delete(bytes)
}

@(test)
emit_callee_param_forwarded_through_later_args_validates :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	types := &mod.types
	u32_type := ir.type_intern(types, ir.Scalar.U32)
	f32_type := ir.type_intern(types, ir.Scalar.F32)
	void_type := ir.type_intern(types, ir.Void{})

	in_global := buffer_global(&mod, "in", f32_type, .Read, 91)
	out_global := buffer_global(&mod, "out", f32_type, .Write, 92)
	in_wrapper, _ := ir.global_get(&mod, in_global)
	out_wrapper, _ := ir.global_get(&mod, out_global)

	// inner(a, b, c, d) = a + b + c + d; every parameter is live.
	inner_signature := ir.type_intern(types, ir.Signature{params = {f32_type, f32_type, f32_type, f32_type}, result = f32_type})
	inner_id := ir.function_add(&mod, ir.name_intern(&mod, "inner"), inner_signature, .Specialized)
	inner := ir.function_get(&mod, inner_id)
	inner_builder := ir.builder_init(inner)
	ir.builder_block(&inner_builder)
	pa := ir.builder_param(&inner_builder, f32_type)
	pb := ir.builder_param(&inner_builder, f32_type)
	pc := ir.builder_param(&inner_builder, f32_type)
	pd := ir.builder_param(&inner_builder, f32_type)
	ab := res_of(inner, ir.builder_emit(&inner_builder, .FADD, f32_type, {pa, pb}))
	abc := res_of(inner, ir.builder_emit(&inner_builder, .FADD, f32_type, {ab, pc}))
	abcd := res_of(inner, ir.builder_emit(&inner_builder, .FADD, f32_type, {abc, pd}))
	ir.builder_terminate(&inner_builder, .RETURN, {abcd})

	// caller(x, y) forwards y as the callee's fourth argument, past the
	// caller's own two-parameter count.
	caller_signature := ir.type_intern(types, ir.Signature{params = {f32_type, f32_type}, result = f32_type})
	caller_id := ir.function_add(&mod, ir.name_intern(&mod, "caller"), caller_signature, .Specialized)
	caller := ir.function_get(&mod, caller_id)
	caller_builder := ir.builder_init(caller)
	ir.builder_block(&caller_builder)
	_ = ir.builder_param(&caller_builder, f32_type)
	caller_y := ir.builder_param(&caller_builder, f32_type)
	c0 := ir.const_intern(&mod.constants, types, f32_type, ir.Literal{{0x3f800000}})
	c1 := ir.const_intern(&mod.constants, types, f32_type, ir.Literal{{0x40000000}})
	c2 := ir.const_intern(&mod.constants, types, f32_type, ir.Literal{{0x40400000}})
	inner_call := res_of(caller, ir.builder_emit(&caller_builder, .CALL, f32_type, {inner_id, c0, c1, c2, caller_y}))
	ir.builder_terminate(&caller_builder, .RETURN, {inner_call})

	signature := ir.type_intern(types, ir.Signature{result = void_type})
	entry_id := ir.function_add(&mod, ir.name_intern(&mod, "kernel"), signature, .Specialized)
	append(&mod.entry_points, {function = entry_id, export_name = ir.name_intern(&mod, "kernel_forward_late_arg"), stage = .Compute, workgroup_size = {u32(64), u32(1), u32(1)}})
	function := ir.function_get(&mod, entry_id)
	builder := ir.builder_init(function)
	ir.builder_block(&builder)
	lane := res_of(function, ir.builder_emit(&builder, .INPUT, u32_type, {ir.Context_Kind.Workgroup_Thread_Index}))
	a_value := load_buffer_element(&builder, &mod, in_global, in_wrapper.type, f32_type, .Read, lane)
	b_value := load_buffer_element(&builder, &mod, in_global, in_wrapper.type, f32_type, .Read, lane)
	called := res_of(function, ir.builder_emit(&builder, .CALL, f32_type, {caller_id, a_value, b_value}))
	store_buffer_element(&builder, &mod, out_global, out_wrapper.type, f32_type, lane, called)
	ir.builder_terminate(&builder, .RETURN)

	iface := ir.Entry_Interface{
		entry_name = ir.name_intern(&mod, "kernel"),
		export_name = ir.name_intern(&mod, "kernel_forward_late_arg"),
		stage = .Compute,
		local_size = {u32(64), u32(1), u32(1)},
		resources = {
			{global = in_global, name = ir.name_intern(&mod, "in"), type = in_wrapper.type, space = .Storage, access = .Read, set = 0, binding = 0, layout = .Std430},
			{global = out_global, name = ir.name_intern(&mod, "out"), type = out_wrapper.type, space = .Storage, access = .Write, set = 0, binding = 1, layout = .Std430},
		},
		builtins = {{kind = .Workgroup_Thread_Index, type = u32_type}},
	}
	bytes, err := emit_module(&mod, &iface, {vulkan = .V1_2})
	if !testing.expect_value(t, err, Emit_Error.None) { return }
	testing.expect(t, len(bytes) > 0)
	validate_spv(t, bytes, {"vulkan1.2"})
	delete(bytes)
}

@(test)
emit_subgroup_builtin_requests_group_non_uniform :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	types := &mod.types
	u32_type := ir.type_intern(types, ir.Scalar.U32)
	void_type := ir.type_intern(types, ir.Void{})

	out_global := buffer_global(&mod, "out", u32_type, .Write, 101)
	out_wrapper, _ := ir.global_get(&mod, out_global)
	signature := ir.type_intern(types, ir.Signature{result = void_type})
	entry_id := ir.function_add(&mod, ir.name_intern(&mod, "sg_builtin"), signature, .Specialized)
	append(&mod.entry_points, {function = entry_id, export_name = ir.name_intern(&mod, "sg_builtin"), stage = .Compute, workgroup_size = {u32(64), u32(1), u32(1)}})
	function := ir.function_get(&mod, entry_id)
	builder := ir.builder_init(function)
	ir.builder_block(&builder)
	lane := res_of(function, ir.builder_emit(&builder, .INPUT, u32_type, {ir.Context_Kind.Lane_Id}))
	sg_size := res_of(function, ir.builder_emit(&builder, .INPUT, u32_type, {ir.Context_Kind.Simdgroup_Size}))
	store_buffer_element(&builder, &mod, out_global, out_wrapper.type, u32_type, lane, sg_size)
	ir.builder_terminate(&builder, .RETURN)

	iface := ir.Entry_Interface{
		entry_name = ir.name_intern(&mod, "sg_builtin"),
		export_name = ir.name_intern(&mod, "sg_builtin"),
		stage = .Compute,
		local_size = {u32(64), u32(1), u32(1)},
		resources = {{global = out_global, name = ir.name_intern(&mod, "out"), type = out_wrapper.type, space = .Storage, access = .Write, set = 0, binding = 0, layout = .Std430}},
		builtins = {{kind = .Lane_Id, type = u32_type}, {kind = .Simdgroup_Size, type = u32_type}},
	}
	bytes, err := emit_module(&mod, &iface, {vulkan = .V1_2})
	if !testing.expect_value(t, err, Emit_Error.None) { return }
	defer delete(bytes)
	validate_spv(t, bytes, {"vulkan1.2"})
	words := transmute([]u32)bytes
	has_group_non_uniform := false
	for offset := 5; offset < len(words); offset += int(words[offset] >> 16) {
		if words[offset] & 0xffff == 17 && words[offset + 1] == 61 { has_group_non_uniform = true }
	}
	testing.expect(t, has_group_non_uniform)
}

@(test)
emit_signed_zero_inf_nan_preserve_tracks_used_widths :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	types := &mod.types
	u32_type := ir.type_intern(types, ir.Scalar.U32)
	f16_type := ir.type_intern(types, ir.Scalar.F16)
	void_type := ir.type_intern(types, ir.Void{})

	out_global := buffer_global(&mod, "out", f16_type, .Write, 111)
	out_wrapper, _ := ir.global_get(&mod, out_global)
	signature := ir.type_intern(types, ir.Signature{result = void_type})
	entry_id := ir.function_add(&mod, ir.name_intern(&mod, "f16_only"), signature, .Specialized)
	append(&mod.entry_points, {function = entry_id, export_name = ir.name_intern(&mod, "f16_only"), stage = .Compute, workgroup_size = {u32(1), u32(1), u32(1)}})
	function := ir.function_get(&mod, entry_id)
	builder := ir.builder_init(function)
	ir.builder_block(&builder)
	lane := res_of(function, ir.builder_emit(&builder, .INPUT, u32_type, {ir.Context_Kind.Workgroup_Thread_Index}))
	val := ir.const_intern(&mod.constants, types, f16_type, ir.Literal{{0x3c00}})
	sum := res_of(function, ir.builder_emit(&builder, .FADD, f16_type, {val, val}))
	store_buffer_element(&builder, &mod, out_global, out_wrapper.type, f16_type, lane, sum)
	ir.builder_terminate(&builder, .RETURN)

	iface := ir.Entry_Interface{
		entry_name = ir.name_intern(&mod, "f16_only"),
		export_name = ir.name_intern(&mod, "f16_only"),
		stage = .Compute,
		local_size = {u32(1), u32(1), u32(1)},
		resources = {{global = out_global, name = ir.name_intern(&mod, "out"), type = out_wrapper.type, space = .Storage, access = .Write, set = 0, binding = 0, layout = .Std430}},
		builtins = {{kind = .Workgroup_Thread_Index, type = u32_type}},
	}
	bytes, err := emit_module(&mod, &iface, {vulkan = .V1_2, signed_zero_inf_nan_preserve = true})
	if !testing.expect_value(t, err, Emit_Error.None) { return }
	defer delete(bytes)
	validate_spv(t, bytes, {"vulkan1.2"})
	words := transmute([]u32)bytes
	saw_16, saw_32 := false, false
	for offset := 5; offset < len(words); offset += int(words[offset] >> 16) {
		if words[offset] & 0xffff == 16 && words[offset + 2] == 4461 {
			if words[offset + 3] == 16 { saw_16 = true }
			if words[offset + 3] == 32 { saw_32 = true }
		}
	}
	testing.expect(t, saw_16)
	testing.expect(t, !saw_32)
}

@(test)
emit_folded_wrapped_global_and_promoted_param_validates :: proc(t: ^testing.T) {
	mod: ir.Module
	ir.module_init(&mod)
	defer ir.module_destroy(&mod)
	types := &mod.types
	u32_type := ir.type_intern(types, ir.Scalar.U32)
	f32_type := ir.type_intern(types, ir.Scalar.F32)
	arr_type := ir.type_intern(types, ir.Array{f32_type, ir.Runtime_Count{}})
	arr_ref := ir.type_intern(types, ir.Ref{arr_type, .Storage, .Read})
	elem_ref := ir.type_intern(types, ir.Ref{f32_type, .Storage, .Read})
	void_type := ir.type_intern(types, ir.Void{})

	in_global := ir.global_add(&mod, {name = ir.name_intern(&mod, "inp"), type = arr_type, binding = ir.Storage_Binding{}, access = .Read})
	out_global := ir.global_add(&mod, {name = ir.name_intern(&mod, "out"), type = arr_type, binding = ir.Storage_Binding{}, access = .Write})
	out_ref := ir.type_intern(types, ir.Ref{arr_type, .Storage, .Write})
	out_elem_ref := ir.type_intern(types, ir.Ref{f32_type, .Storage, .Write})

	helper_sig := ir.type_intern(types, ir.Signature{params = {arr_ref, u32_type}, result = f32_type})
	helper_id := ir.function_add(&mod, ir.name_intern(&mod, "load_at"), helper_sig, .Specialized)
	helper := ir.function_get(&mod, helper_id)
	hb := ir.builder_init(helper)
	ir.builder_block(&hb)
	buf_p := ir.builder_param(&hb, arr_ref)
	idx_p := ir.builder_param(&hb, u32_type)
	ep := res_of(helper, ir.builder_emit(&hb, .ACCESS, elem_ref, {buf_p, idx_p}))
	lv := emit_load(&hb, f32_type, ep)
	ir.builder_terminate(&hb, .RETURN, {lv})

	entry_sig := ir.type_intern(types, ir.Signature{result = void_type})
	entry_id := ir.function_add(&mod, ir.name_intern(&mod, "entry"), entry_sig, .Specialized)
	append(&mod.entry_points, {function = entry_id, export_name = ir.name_intern(&mod, "entry"), stage = .Compute, workgroup_size = {u32(1), u32(1), u32(1)}})
	entry_fn := ir.function_get(&mod, entry_id)
	eb := ir.builder_init(entry_fn)
	ir.builder_block(&eb)
	lane := res_of(entry_fn, ir.builder_emit(&eb, .INPUT, u32_type, {ir.Context_Kind.Workgroup_Thread_Index}))
	in_ref_val := emit_global_ref(&eb, in_global, arr_ref)
	loaded := res_of(entry_fn, ir.builder_emit(&eb, .CALL, f32_type, {helper_id, in_ref_val, lane}))
	out_ref_val := emit_global_ref(&eb, out_global, out_ref)
	out_ep := res_of(entry_fn, ir.builder_emit(&eb, .ACCESS, out_elem_ref, {out_ref_val, lane}))
	ir.builder_emit(&eb, .STORE, 0, {out_ep, loaded})
	ir.builder_terminate(&eb, .RETURN)

	iface := ir.Entry_Interface{
		entry_name = ir.name_intern(&mod, "entry"),
		export_name = ir.name_intern(&mod, "entry"),
		stage = .Compute,
		local_size = {u32(1), u32(1), u32(1)},
		resources = {
			{global = in_global, name = ir.name_intern(&mod, "inp"), type = arr_type, space = .Storage, access = .Read, set = 0, binding = 0, layout = .Std430},
			{global = out_global, name = ir.name_intern(&mod, "out"), type = arr_type, space = .Storage, access = .Write, set = 0, binding = 1, layout = .Std430},
		},
		builtins = {{kind = .Workgroup_Thread_Index, type = u32_type}},
	}
	bytes, err := emit_module(&mod, &iface, {vulkan = .V1_2})
	if !testing.expect_value(t, err, Emit_Error.None) { return }
	defer delete(bytes)
	validate_spv(t, bytes, {"vulkan1.2"})
	// Every OpAccessChain in this module must have 2 indices (0, lane) — zero single-index unwrap chains.
	words := transmute([]u32)bytes
	ac_count := 0
	for offset := 5; offset < len(words); offset += int(words[offset] >> 16) {
		wc := int(words[offset] >> 16)
		if words[offset] & 0xffff == 65 {
			ac_count += 1
			testing.expect_value(t, wc, 6) // opcode, type, id, base, 0, idx
		}
	}
	testing.expect_value(t, ac_count, 2)
}
