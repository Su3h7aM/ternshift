package spirv

import "../bento"
import "../ir"
import "core:os"
import "core:slice"
import "core:strings"
import "core:testing"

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

@(private)
store_buffer_element :: proc(builder: ^ir.Builder, mod: ^ir.Module, global: ir.Global_Id, wrapper: ir.Type_Id, element: ir.Type_Id, index: ir.Value_Id, value: ir.Value_Id) {
	types := &mod.types
	root := emit_global_ref(builder, global, ir.type_intern(types, ir.Ref{wrapper, .Storage, .Write}))
	elem_ref := res_of(builder.function, ir.builder_emit(builder, .ACCESS, ir.type_intern(types, ir.Ref{element, .Storage, .Write}), {root, ir.Literal_Operand(0), index}))
	ir.builder_emit(builder, .STORE, 0, {elem_ref, value})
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
	for opcode in instr_opcodes(slice.reinterpret([]u32, bytes)[5:]) {
		if opcode == 255 { unreachable += 1 }
	}
	testing.expect_value(t, unreachable, 2)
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
	words := slice.reinterpret([]u32, bytes)
	ac_count := 0
	for offset := 5; offset < len(words); offset += int(words[offset] >> 16) {
		wc := int(words[offset] >> 16)
		if !testing.expect(t, wc > 0) { return }
		if words[offset] & 0xffff == 65 {
			ac_count += 1
			testing.expect_value(t, wc, 6) // opcode, type, id, base, 0, idx
		}
	}
	testing.expect_value(t, ac_count, 2)
}
