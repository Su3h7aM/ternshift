package spirv

import "core:fmt"
import "core:mem"
import "core:slice"
import "../ir"

Emit_Error :: enum {None, Invalid_Target, Invalid_Interface, Invalid_Module, Unsupported}

// block_pointee returns the SPIR-V type id for a Block-decorated struct.
// Struct types are used as-is; other pointee types are wrapped in a
// one-field struct so storage and uniform buffers always have a Block.
@(private)
block_pointee :: proc(ctx: ^Emit_Context, iface_global: ir.Global_Id, type: ir.Type_Id, rule: ir.Layout_Rule) -> (u32, bool) {
	if _, is_struct := ir.type_get(&ctx.module.types, type).(ir.Struct); is_struct {
		return emit_type(ctx.writer, &ctx.module.types, type, rule, true), false
	}
	fields := make([]ir.Field, 1, ctx.writer.allocator)
	fields[0] = {type = type}
	wrapper_value := ir.Struct{identity = {0, ir.Decl_Id(100000 + u32(iface_global))}, fields = fields}
	wrapper := ir.type_intern(&ctx.module.types, wrapper_value)
	if wrapper == 0 { return 0, true }
	return emit_type(ctx.writer, &ctx.module.types, wrapper, rule, true), true
}

@(private)
emit_resource_global :: proc(ctx: ^Emit_Context, resource: ir.Interface_Resource) -> bool {
	layout := resource.layout
	storage: u32
	#partial switch resource.space {
	case .Storage:
		storage = 12
		if layout == .None { layout = .Std430 }
	case .Constant, .Uniform:
		storage = 2
		if layout == .None { layout = .Std140 }
	case:
		return false
	}
	pointee, wrapped := block_pointee(ctx, resource.global, resource.type, layout)
	if pointee == 0 { return false }
	if wrapped {
		ctx.wrapped_globals[resource.global] = true
		ctx.wrapped_pointees[resource.global] = pointee
	}
	pointer := emit_pointer(ctx.writer, storage, pointee)
	id := alloc_id(ctx.writer)
	emit_op(&ctx.writer.types_consts_globals, 59, pointer, id, storage)
	decorate_resource(ctx.writer, id, resource)
	ctx.globals[resource.global] = id
	return true
}


// push_remap_key keys writer.declarations for original->live push member
// remapping. Defined here so emit and control_flow share the scheme.
@(private)
push_remap_key :: proc(writer: ^Writer, global: ir.Global_Id, original: u32) -> string {
	return fmt.aprintf("\x00push/%d/%d", u32(global), original, allocator = writer.allocator)
}

// global_type_of returns a module global's type, or 0 when absent.
@(private)
global_type_of :: proc(ctx: ^Emit_Context, global: ir.Global_Id) -> ir.Type_Id {
	value, ok := ir.global_get(ctx.module, global)
	if !ok { return 0 }
	return value.type
}

// emit_push_block builds the PushConstant struct from live members only.
// Member Offset decorations use the preserved original byte offsets; no
// Offset decoration is emitted by emit_type (block=false path).
@(private)
emit_push_block :: proc(ctx: ^Emit_Context, members: []ir.Push_Member) -> (u32, bool) {
	if len(members) == 0 { return 0, true }
	fields := make([]ir.Field, len(members), ctx.writer.allocator)
	for member, index in members {
		fields[index] = {name = member.name, type = member.type}
	}
	wrapper_value := ir.Struct{identity = {0, ir.Decl_Id(200000)}, fields = fields}
	wrapper := ir.type_intern(&ctx.module.types, wrapper_value)
	if wrapper == 0 { return 0, false }
	struct_id := emit_type(ctx.writer, &ctx.module.types, wrapper, .None, false)
	if struct_id == 0 { return 0, false }
	decorate(ctx.writer, struct_id, .Block)
	for member, index in members {
		if member.original_offset > u64(max(u32)) { return 0, false }
		emit_op(&ctx.writer.decorations, 72, struct_id, u32(index), u32(Decoration.Offset), u32(member.original_offset))
	}
	pointer := emit_pointer(ctx.writer, 9, struct_id)
	id := alloc_id(ctx.writer)
	emit_op(&ctx.writer.types_consts_globals, 59, pointer, id, 9)
	for member in members {
		if member.remapped_index > u32(max(u32)) { return 0, false }
		original: u32
		if structure, is_struct := ir.type_get(&ctx.module.types, global_type_of(ctx, member.global)).(ir.Struct); is_struct {
			for field, field_index in structure.fields {
				if field.name == member.name && field.type == member.type { original = u32(field_index) }
			}
		}
		ctx.writer.declarations[push_remap_key(ctx.writer, member.global, original)] = member.remapped_index
	}
	return id, true
}

@(private)
emit_workgroup_global :: proc(ctx: ^Emit_Context, target: Target, variable: ir.Workgroup_Var) -> bool {
	pointee := emit_type(ctx.writer, &ctx.module.types, variable.type)
	if pointee == 0 { return false }
	pointer := emit_pointer(ctx.writer, 4, pointee)
	id := alloc_id(ctx.writer)
	if variable.zero_init && target.options.zero_initialize_workgroup_memory {
		null_id := emit_null(ctx.writer, pointee)
		if null_id == 0 { return false }
		emit_op(&ctx.writer.types_consts_globals, 59, pointer, id, 4, null_id)
	} else {
		emit_op(&ctx.writer.types_consts_globals, 59, pointer, id, 4)
	}
	ctx.globals[variable.global] = id
	return true
}

@(private)
spec_constant_default :: proc(ctx: ^Emit_Context, spec: ir.Interface_Spec_Constant) -> (ir.Scalar, u64, bool) {
	scalar, ok := scalar_of_type(&ctx.module.types, spec.type)
	if !ok { return {}, 0, false }
	constant := ir.const_get(&ctx.module.constants, spec.default_value)
	if literal, is_literal := constant.value.(ir.Literal); is_literal && len(literal.lanes) != 0 {
		return scalar, literal.lanes[0], true
	}
	return scalar, 0, true
}

@(private)
collect_callees :: proc(mod: ^ir.Module, root: ir.Func_Id, funcs: ^map[ir.Func_Id]u32,
						writer: ^Writer, queue: ^[dynamic]ir.Func_Id) -> bool {
	if funcs^[root] == 0 { funcs^[root] = alloc_id(writer); append(queue, root) }
	for index := 0; index < len(queue^); index += 1 {
		function := ir.function_get(mod, queue^[index])
		if function == nil { return false }
		for block in function.blocks {
			for inst_id in block.instructions {
				inst := ir.inst_get(function, inst_id)
				if inst == nil { continue }
				operands, operands_ok := ir.inst_operands(function, inst^)
				if !operands_ok { continue }
				callee, _ := call_target(inst^, operands)
				if callee != 0 && funcs^[callee] == 0 {
					target := ir.function_get(mod, callee)
					if target == nil || target.definition != .Body { return false }
					funcs^[callee] = alloc_id(writer)
					append(queue, callee)
				}
			}
		}
	}
	return true
}

emit_module :: proc(mod: ^ir.Module, iface: ^ir.Entry_Interface, opts: Target_Options,
					allocator := context.allocator) -> (spirv_bytes: []u8, err: Emit_Error) {
	target, valid := resolve_target(opts)
	if !valid || mod == nil || iface == nil { return nil, .Invalid_Target }
	if iface.stage != .Compute { return nil, .Invalid_Interface }
	if iface.export_name == 0 { return nil, .Invalid_Interface }

	entry: ir.Func_Id
	for point in mod.entry_points {
		if point.function != 0 && ir.function_get(mod, point.function) != nil {
			entry = point.function
			break
		}
	}
	if entry == 0 { return nil, .Invalid_Interface }
	entry_function := ir.function_get(mod, entry)
	if entry_function == nil || entry_function.definition != .Body { return nil, .Invalid_Interface }

	writer: Writer
	writer_init(&writer, target, allocator)
	defer writer_destroy(&writer)
	require_capability(&writer, 1) // Shader

	ctx := Emit_Context{
		writer = &writer,
		module = mod,
		values = make(map[ir.Value_Id]u32, writer.allocator),
		globals = make(map[ir.Global_Id]u32, writer.allocator),
		blocks = make(map[ir.Block_Id]u32, writer.allocator),
		spec_ids = make(map[ir.Spec_Const_Id]u32, writer.allocator),
		// Capacity keeps the maps non-nil: a made-but-empty map compares
		// equal to nil, which the pruning/wrapped checks rely on.
		wrapped_globals = make(map[ir.Global_Id]bool, 16, writer.allocator),
		wrapped_pointees = make(map[ir.Global_Id]u32, 16, writer.allocator),
		promoted_params = make(map[^ir.Function][]u32, 16, writer.allocator),
		wrapped_values = make(map[ir.Value_Id]u32, 16, writer.allocator),
		func_uses = make(map[^ir.Function]Function_Uses, 16, writer.allocator),
		prune_contexts = true,
		live_contexts = make(map[^ir.Function][]bool, 16, writer.allocator),
		computing = make(map[^ir.Function]bool, 16, writer.allocator),
		local_size = iface.local_size,
	}
	funcs := make(map[ir.Func_Id]u32, writer.allocator)
	queue := make([dynamic]ir.Func_Id, writer.allocator)
	defer delete(queue)
	if !collect_callees(mod, entry, &funcs, &writer, &queue) { return nil, .Unsupported }
	entry_id := funcs[entry]

	interface_vars := make([dynamic]u32, writer.allocator)
	defer delete(interface_vars)

	// Specialization constants come first so every later section can
	// forward-reference them. ctx.spec_ids lets emit_const_id reuse these
	// OpSpecConstant ids (with their default_value) inside function
	// bodies instead of declaring a second OpSpecConstant per SpecId.
	for spec in iface.spec_constants {
		scalar, bits, spec_ok := spec_constant_default(&ctx, spec)
		if !spec_ok { return nil, .Unsupported }
		id := emit_constant(&writer, scalar, bits, spec.constant_id)
		if id == 0 { return nil, .Unsupported }
		ctx.spec_ids[spec.id] = id
	}

	for resource in iface.resources {
		if !emit_resource_global(&ctx, resource) { return nil, .Unsupported }
		append(&interface_vars, ctx.globals[resource.global])
	}

	push_id: u32
	if len(iface.push_members) != 0 {
		ok_push: bool
		push_id, ok_push = emit_push_block(&ctx, iface.push_members)
		if !ok_push || push_id == 0 { return nil, .Unsupported }
		append(&interface_vars, push_id)
		for member in iface.push_members {
			ctx.globals[member.global] = push_id
		}
	}

	for variable in iface.workgroup_vars {
		if !emit_workgroup_global(&ctx, target, variable) { return nil, .Unsupported }
		append(&interface_vars, ctx.globals[variable.global])
	}

	// Builtins are created lazily by builtin_var while emitting function
	// bodies (INPUT instructions and entry context parameters), so only
	// contexts actually referenced appear in the module. Emitting every
	// iface.builtin here would pull in unused SimdGroup mask variables
	// (and their GroupNonUniformBallot capability) and fail on kinds the
	// entry point never reads.
	builtins := make(map[ir.Context_Kind]u32, writer.allocator)
	defer delete(builtins)

	// Analyze promoted wrapped-global StorageBuffer parameters before emission.
	compute_promoted_params(&ctx, queue[:], entry)

	// Emit callees first, then the entry point.
	for id in queue {
		if id == entry { continue }
		ctx.function = ir.function_get(mod, id)
		ctx.values = make(map[ir.Value_Id]u32, writer.allocator)
		if !emit_function(&ctx, funcs[id], funcs, &builtins, false) { return nil, .Unsupported }
	}
	ctx.function = entry_function
	ctx.values = make(map[ir.Value_Id]u32, writer.allocator)
	if !emit_function(&ctx, entry_id, funcs, &builtins, true) { return nil, .Unsupported }

	// Builtin Input variables created lazily during emission join the
	// interface list for SPIR-V 1.4+.
	// Map order is unspecified, so order by id (creation order) to keep the
	// output deterministic.
	created := make([dynamic]u32, writer.allocator)
	defer delete(created)
	for _, variable in builtins { append(&created, variable) }
	slice.sort(created[:])
	for variable in created {
		found := false
		for existing in interface_vars { if existing == variable { found = true } }
		if !found { append(&interface_vars, variable) }
	}

	name := ir.name_get(mod, iface.export_name)
	if name == "" { name = ir.name_get(mod, iface.entry_name) }
	if name == "" { return nil, .Invalid_Interface }
	{
		entry_words := make([dynamic]u32, writer.allocator)
		defer delete(entry_words)
		append(&entry_words, 5, entry_id)
		word: u32
		for index in 0..<len(name) {
			word |= u32(name[index]) << (8 * uint(index % 4))
			if index % 4 == 3 {
				append(&entry_words, word)
				word = 0
			}
		}
		append(&entry_words, word)
		for variable in interface_vars { append(&entry_words, variable) }
		if !emit_op_words(&writer.entry_points, 15, entry_words[:]) { return nil, .Unsupported }
	}

	// Local size: LocalSizeId when spec constants are used and maintenance4
	// (Vulkan 1.3+) is available; otherwise fall back to the literal default
	// values in OpExecutionMode LocalSize.
	uses_spec_size := false
	for dim in iface.local_size {
		if _, is_spec := dim.(ir.Spec_Const_Id); is_spec { uses_spec_size = true }
	}
	if uses_spec_size && target.options.maintenance4 {
		words := make([dynamic]u32, writer.allocator)
		defer delete(words)
		append(&words, entry_id, 38)
		for dim in iface.local_size {
			switch value in dim {
			case u32:
				id := emit_constant(&writer, .U32, u64(value))
				if id == 0 { return nil, .Unsupported }
				append(&words, id)
			case ir.Spec_Const_Id:
				id := ctx.spec_ids[value]
				if id == 0 {
					scalar: ir.Scalar = .U32
					bits: u64
					constant_id := u32(value)
					for spec in iface.spec_constants {
						if spec.id == value {
							loaded, loaded_bits, loaded_ok := spec_constant_default(&ctx, spec)
							if !loaded_ok { return nil, .Unsupported }
							scalar = loaded
							bits = loaded_bits
							constant_id = spec.constant_id
						}
					}
					id = emit_constant(&writer, scalar, bits, constant_id)
					if id == 0 { return nil, .Unsupported }
					ctx.spec_ids[value] = id
				}
				append(&words, id)
			case ir.Const_Id, nil:
				return nil, .Invalid_Interface
			}
		}
		if !emit_op_words(&writer.execution_modes, 331, words[:]) { return nil, .Unsupported }
	} else {
		dims: [3]u32
		for dim, index in iface.local_size {
			switch value in dim {
			case u32:
				dims[index] = value
			case ir.Spec_Const_Id:
				found := false
				for spec in iface.spec_constants {
					if spec.id != value { continue }
					_, bits, default_ok := spec_constant_default(&ctx, spec)
					if !default_ok || bits > u64(max(u32)) { return nil, .Invalid_Interface }
					dims[index] = u32(bits)
					found = true
					break
				}
				if !found { return nil, .Invalid_Interface }
			case ir.Const_Id, nil:
				return nil, .Invalid_Interface
			}
		}
		emit_op(&writer.execution_modes, 16, entry_id, 17, dims[0], dims[1], dims[2])
	}

	if target.options.signed_zero_inf_nan_preserve && writer.float_widths != {} {
		require_extension(&writer, "SPV_KHR_float_controls")
		require_capability(&writer, 4466)
		if .F16 in writer.float_widths { emit_op(&writer.execution_modes, 16, entry_id, 4461, 16) }
		if .F32 in writer.float_widths { emit_op(&writer.execution_modes, 16, entry_id, 4461, 32) }
		if .F64 in writer.float_widths { emit_op(&writer.execution_modes, 16, entry_id, 4461, 64) }
	}

	if writer.overflow { return nil, .Unsupported }
	words := assemble_module(&writer, allocator)
	spirv_bytes = make([]u8, len(words) * size_of(u32), allocator)
	mem.copy(raw_data(spirv_bytes), raw_data(words), len(spirv_bytes))
	delete(words, allocator)
	return spirv_bytes, .None
}
