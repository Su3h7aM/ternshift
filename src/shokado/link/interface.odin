package link

import "core:mem"
import "core:slice"
import "../ir"

// Bento encodes a source [[spec_id(0)]] with a nonzero sentinel because IR
// reserves Spec_Const_Id 0 as nil; map it back to SpecId 0 at the interface.
SPEC_ZERO_ID :: ir.Spec_Const_Id(0x8000_0000)

spec_constant_id :: proc(id: ir.Spec_Const_Id) -> u32 {
	if id == SPEC_ZERO_ID { return 0 }
	return u32(id)
}

Binding_Locator :: struct {
	data: rawptr,
	locate: proc(data: rawptr, global_name: string, kind: ir.Address_Space, raw_binding: u32) -> (set: u32, binding: u32, ok: bool),
}

@(private)
Reachable_Function :: struct {
	function: ^ir.Function,
	blocks: [dynamic]ir.Block_Id,
}

@(private)
link_error :: proc(mod: ^ir.Module, diags: ^ir.Diagnostics, span: ir.Span_Id, message: string) -> bool {
	if diags != nil { ir.diagnostic_add(diags, .Error, ir.span_get(mod, span) if mod != nil else {}, message) }
	return false
}

@(private)
reachable_functions :: proc(mod: ^ir.Module, entry: ir.Func_Id, diags: ^ir.Diagnostics, scratch: mem.Allocator) -> (functions: []Reachable_Function, ok: bool) {
	if mod == nil || ir.function_get(mod, entry) == nil || ir.function_get(mod, entry).definition != .Body {
		return nil, link_error(mod, diags, 0, "invalid entry function")
	}
	queue := make([dynamic]ir.Func_Id, scratch)
	seen := make([]bool, len(mod.functions)+1, scratch)
	reached := make([dynamic]Reachable_Function, scratch)
	append(&queue, entry)
	seen[entry] = true
	for at := 0; at < len(queue); at += 1 {
		function := ir.function_get(mod, queue[at])
		if function.definition != .Body { continue }
		blocks := make([dynamic]ir.Block_Id, scratch)
		visited := make([]bool, len(function.blocks)+1, scratch)
		if ir.block_get(function, function.entry) == nil {
			return nil, link_error(mod, diags, function.span, "invalid function entry block")
		}
		append(&blocks, function.entry)
		visited[function.entry] = true
		for block_index := 0; block_index < len(blocks); block_index += 1 {
			block := ir.block_get(function, blocks[block_index])
			for edge in block.edges {
				if ir.block_get(function, edge.target) == nil {
					return nil, link_error(mod, diags, block.span, "invalid control flow target")
				}
				if !visited[edge.target] {
					visited[edge.target] = true
					append(&blocks, edge.target)
				}
			}
			for id in block.instructions {
				inst := ir.inst_get(function, id)
				if inst == nil || inst.op != .CALL { continue }
				args, valid := ir.inst_operands(function, inst^)
				if !valid || len(args) == 0 {
					return nil, link_error(mod, diags, inst.span, "invalid call operands")
				}
				callee, _ := args[0].(ir.Func_Id)
				if ir.function_get(mod, callee) == nil {
					return nil, link_error(mod, diags, inst.span, "invalid call target")
				}
				if !seen[callee] {
					seen[callee] = true
					append(&queue, callee)
				}
			}
		}
		append(&reached, Reachable_Function{function, blocks})
	}
	return reached[:], true
}

@(private)
Immediate_Use :: struct {
	all: bool,
	fields: []bool,
}

@(private)
Push_Range :: struct {
	member: ir.Push_Member,
	end: u64,
}

@(private)
Interface_Builder :: struct {
	mod: ^ir.Module,
	diags: ^ir.Diagnostics,
	context_params: map[ir.Value_Id]ir.Context_Param,
	live: []bool,
	spaces: []ir.Address_Space,
	immediates: []Immediate_Use,
	specs: map[ir.Spec_Const_Id]ir.Global_Id,
	builtins: [ir.Context_Kind]ir.Type_Id,
	seen_types: map[struct {type: ir.Type_Id, space: ir.Address_Space}]bool,
	push: [dynamic]Push_Range,
	caps: ir.Capability_Set,
}

// Builds reflection from specialized IR. The caller owns each returned slice.
build_entry_interface :: proc(mod: ^ir.Module, entry: ir.Func_Id, export_name: string, locator: Binding_Locator = {},
                              diags: ^ir.Diagnostics = nil, allocator := context.allocator) -> (iface: ir.Entry_Interface, ok: bool) {
	arena: mem.Dynamic_Arena
	mem.dynamic_arena_init(&arena, allocator, allocator)
	defer mem.dynamic_arena_destroy(&arena)
	scratch := mem.dynamic_arena_allocator(&arena)
	functions := reachable_functions(mod, entry, diags, scratch) or_return
	name := ir.function_get(mod, entry).name
	point: ir.Entry_Point
	for candidate in mod.entry_points {
		if candidate.function == entry {
			point = candidate
			break
		}
	}
	if point.function == 0 {
		return {}, link_error(mod, diags, 0, "function has no entry point declaration")
	}
	builder := Interface_Builder{
		mod = mod, diags = diags,
		context_params = make(map[ir.Value_Id]ir.Context_Param, scratch),
		live = make([]bool, len(mod.globals)+1, scratch),
		spaces = make([]ir.Address_Space, len(mod.globals)+1, scratch),
		immediates = make([]Immediate_Use, len(mod.globals)+1, scratch),
		specs = make(map[ir.Spec_Const_Id]ir.Global_Id, scratch),
		seen_types = make(map[struct {type: ir.Type_Id, space: ir.Address_Space}]bool, scratch),
		push = make([dynamic]Push_Range, scratch),
	}
	entry_function := functions[0].function
	if signature, valid := ir.type_get(&mod.types, entry_function.signature).(ir.Signature); valid {
		params := ir.block_get(entry_function, entry_function.entry).params
		for param, index in signature.contexts {
			slot := len(signature.params) + index
			if slot < len(params) { builder.context_params[params[slot].value] = param }
		}
	}
	for global, index in mod.globals {
		if binding, valid := global.binding.(ir.Spec_Const_Binding); valid {
			builder.specs[binding.id] = ir.Global_Id(index+1)
		}
		if _, immediate := global.binding.(ir.Immediate_Binding); immediate {
			if shape, structured := ir.type_get(&mod.types, global.type).(ir.Struct); structured {
				builder.immediates[index+1].fields = make([]bool, len(shape.fields), scratch)
			}
		}
	}
	for dimension in point.workgroup_size {
		if id, spec := dimension.(ir.Spec_Const_Id); spec {
			if !interface_spec(&builder, id, point.span) { return {}, false }
			builder.caps += {.Local_Size_Id}
		}
	}
	for item, index in functions {
		if !collect_interface(&builder, item, index == 0) { return {}, false }
	}
	for global, index in mod.globals {
		if !builder.live[index+1] { continue }
		for current := global; current.initializer != 0; {
			id, spec := ir.const_get(&mod.constants, current.initializer).value.(ir.Spec_Const_Id)
			if !spec { break }
			dependency := builder.specs[id]
			if dependency == 0 { return {}, link_error(mod, diags, current.span, "missing live specialization constant") }
			if builder.live[dependency] { break }
			builder.live[dependency] = true
			current = mod.globals[int(dependency)-1]
		}
	}
	if point.stage != .Compute { builder.caps -= {.Derivatives_In_Compute} }
	constant_count: u64
	if locator.locate == nil {
		for global, index in mod.globals {
			if !builder.live[index+1] { continue }
			if binding, valid := global.binding.(ir.Constant_Binding); valid {
				constant_count = max(constant_count, u64(ir.Descriptor_Binding(binding).binding)+1)
			}
		}
	}
	resources := make([dynamic]ir.Interface_Resource, scratch)
	spec_constants := make([dynamic]ir.Interface_Spec_Constant, scratch)
	workgroup_vars := make([dynamic]ir.Workgroup_Var, scratch)
	bindings := make(map[ir.Descriptor_Binding]bool, scratch)
	shared: u64
	for global, index in mod.globals {
		if !builder.live[index+1] { continue }
		id := ir.Global_Id(index+1)
		switch binding in global.binding {
		case ir.Storage_Binding, ir.Constant_Binding:
			space := builder.spaces[id]
			kind: ir.Address_Space
			raw: ir.Descriptor_Binding
			if storage, valid := global.binding.(ir.Storage_Binding); valid {
				kind, raw = .Storage, ir.Descriptor_Binding(storage)
			} else {
				kind, raw = .Constant, ir.Descriptor_Binding(global.binding.(ir.Constant_Binding))
			}
			if space == .Thread { space = kind }
			location, valid := locate_binding(mod, global, kind, raw.binding, constant_count, locator)
			if !valid { return {}, link_error(mod, diags, global.span, "could not locate descriptor binding") }
			if bindings[location] { return {}, link_error(mod, diags, global.span, "duplicate live descriptor binding") }
			bindings[location] = true
			rule := resource_layout(&mod.types, global.type, kind)
			interface_type(&builder, global.type, space)
			if rule == .Std430 && kind == .Constant { builder.caps += {.Uniform_Buffer_Std430} }
			if rule == .Scalar { builder.caps += {.Scalar_Block_Layout} }
			append(&resources, ir.Interface_Resource{id, global.name, global.type, space, global.access,
				location.set, location.binding, rule})
		case ir.Immediate_Binding:
			if !collect_push_members(&builder, id, global, binding.offset) { return {}, false }
		case ir.Workgroup_Binding:
			layout, err := ir.type_layout(&mod.types, global.type, .None)
			if err != .None || layout.runtime_sized {
				return {}, link_error(mod, diags, global.span, "invalid live workgroup layout")
			}
			padding := -shared & (layout.alignment-1)
			if padding > max(u64)-shared || layout.size > max(u64)-shared-padding {
				return {}, link_error(mod, diags, global.span, "workgroup memory size overflow")
			}
			shared += padding + layout.size
			interface_type(&builder, global.type, .Workgroup)
			append(&workgroup_vars, ir.Workgroup_Var{id, global.name, global.type, layout.size, layout.alignment, global.zero_init})
		case ir.Spec_Const_Binding:
			interface_type(&builder, global.type)
			append(&spec_constants, ir.Interface_Spec_Constant{binding.id, spec_constant_id(binding.id), global.name, global.type, global.initializer})
		case nil:
			return {}, link_error(mod, diags, global.span, "live global is missing its binding")
		}
	}
	slice.sort_by(builder.push[:], proc(left, right: Push_Range) -> bool {
		return left.member.original_offset < right.member.original_offset
	})
	end: u64
	for &range, index in builder.push {
		start := range.member.original_offset
		if start < end && start != range.end {
			global, _ := ir.global_get(mod, range.member.global)
			return {}, link_error(mod, diags, global.span, "overlapping live immediate members")
		}
		end = max(end, range.end)
		range.member.remapped_index = u32(index)
	}
	builtins := make([dynamic]ir.Interface_Builtin, scratch)
	for type, kind in builder.builtins {
		if type != 0 { append(&builtins, ir.Interface_Builtin{kind, type}) }
	}
	push_members := make([]ir.Push_Member, len(builder.push), allocator)
	for range, index in builder.push { push_members[index] = range.member }
	return {
		entry_name = name, export_name = name if export_name == "" else ir.name_intern(mod, export_name),
		stage = point.stage, local_size = point.workgroup_size, shared_memory_bytes = shared,
		resources = slice.clone(resources[:], allocator), push_members = push_members,
		spec_constants = slice.clone(spec_constants[:], allocator), workgroup_vars = slice.clone(workgroup_vars[:], allocator),
		builtins = slice.clone(builtins[:], allocator), required_caps = builder.caps,
	}, true
}

@(private)
locate_binding :: proc(mod: ^ir.Module, global: ir.Global, kind: ir.Address_Space, raw: u32, constants: u64,
                       locator: Binding_Locator) -> (ir.Descriptor_Binding, bool) {
	if locator.locate != nil {
		set, binding, ok := locator.locate(locator.data, ir.name_get(mod, global.name), kind, raw)
		return {set, binding}, ok
	}
	binding := u64(raw)
	if kind == .Storage { binding += constants }
	if binding > u64(max(u32)) { return {}, false }
	return {0, u32(binding)}, true
}

@(private)
resource_layout :: proc(types: ^ir.Type_Table, id: ir.Type_Id, kind: ir.Address_Space) -> ir.Layout_Rule {
	#partial switch shape in ir.type_get(types, id) {
	case ir.Struct:
		if shape.layout != .None { return shape.layout }
	case ir.Resource: return .None
	case ir.Array: return resource_layout(types, shape.element, kind)
	}
	return .Std140 if kind == .Constant else .Std430
}

@(private)
interface_spec :: proc(builder: ^Interface_Builder, id: ir.Spec_Const_Id, span: ir.Span_Id) -> bool {
	global := builder.specs[id]
	if global == 0 { return link_error(builder.mod, builder.diags, span, "missing live specialization constant") }
	builder.live[global] = true
	return true
}

@(private)
operand_type :: proc(mod: ^ir.Module, function: ^ir.Function, operand: ir.Operand) -> ir.Type_Id {
	#partial switch id in operand {
	case ir.Value_Id: return ir.value_get(function, id).type
	case ir.Const_Id: return ir.const_get(&mod.constants, id).type
	case ir.Type_Id: return id
	}
	return 0
}

@(private)
static_index :: proc(mod: ^ir.Module, operand: ir.Operand) -> (u64, bool) {
	#partial switch id in operand {
	case ir.Literal_Operand: return u64(id), true
	case ir.Const_Id: return literal_lane(mod, id)
	}
	return 0, false
}

@(private)
direct_global :: proc(function: ^ir.Function, operand: ir.Operand) -> ir.Global_Id {
	value, _ := operand.(ir.Value_Id)
	inst := ir.inst_get(function, ir.value_get(function, value).inst)
	if inst == nil || inst.op != .GLOBAL { return 0 }
	args, _ := ir.inst_operands(function, inst^)
	if len(args) != 1 { return 0 }
	return args[0].(ir.Global_Id) or_else 0
}

@(private)
immediate_root :: proc(builder: ^Interface_Builder, function: ^ir.Function, operand: ir.Operand) -> ir.Global_Id {
	id := direct_global(function, operand)
	global, _ := ir.global_get(builder.mod, id)
	if _, immediate := global.binding.(ir.Immediate_Binding); immediate { return id }
	return 0
}

@(private)
immediate_usage :: proc(builder: ^Interface_Builder, function: ^ir.Function, op: ir.Op, args: []ir.Operand, index: int) {
	id := immediate_root(builder, function, args[index])
	member_access := op == .ACCESS && index == 0 && len(args) == 2
	if id == 0 {
		value, _ := args[index].(ir.Value_Id)
		inst := ir.inst_get(function, ir.value_get(function, value).inst)
		if inst == nil || inst.op != .LOAD { return }
		load, _ := ir.inst_operands(function, inst^)
		if len(load) != 1 { return }
		id = immediate_root(builder, function, load[0])
		member_access = op == .EXTRACT && index == 0 && len(args) == 2
	} else if op == .LOAD && index == 0 {
		// A whole-aggregate load of the immediate global: the loaded
		// value may be read field by field anywhere downstream, so
		// every member must stay live in the push block. (Field loads
		// go through ACCESS and are pruned precisely instead.)
		builder.immediates[id].all = true
		return
	}
	if id == 0 { return }
	use := &builder.immediates[id]
	if member_access {
		member, literal := static_index(builder.mod, args[1])
		if literal && member < u64(len(use.fields)) {
			use.fields[member] = true
			return
		}
	}
	use.all = true
}

@(private)
collect_interface :: proc(builder: ^Interface_Builder, item: Reachable_Function, entry: bool) -> bool {
	mod, function := builder.mod, item.function
	interface_type(builder, function.signature)
	for block_id in item.blocks {
		block := ir.block_get(function, block_id)
		for param in block.params { interface_type(builder, param.type) }
		for id in block.instructions {
			inst := ir.inst_get(function, id)
			if inst == nil { continue }
			args, operands_valid := ir.inst_operands(function, inst^)
			if !operands_valid || inst.op > max(ir.Op) {
				return link_error(mod, builder.diags, inst.span, "invalid instruction during interface collection")
			}
			if inst.op == .GLOBAL && len(args) == 1 {
				global, _ := args[0].(ir.Global_Id)
				if _, valid := ir.global_get(mod, global); !valid {
					return link_error(mod, builder.diags, inst.span, "invalid global reference")
				}
				builder.live[global] = true
				if ref, valid := ir.type_get(&mod.types, inst.type).(ir.Ref); valid {
					builder.spaces[global] = ref.space
				}
			}
			whole_immediate := inst.op == .LOAD && len(args) == 1 && immediate_root(builder, function, args[0]) != 0
			if !whole_immediate { interface_type(builder, inst.type) }
			interface_type(builder, inst.secondary_type)
			interface_operation(builder, function, inst.op, inst.type, args)
			if inst.op == .INPUT && len(args) == 1 {
				if kind, valid := args[0].(ir.Context_Kind); valid && kind <= max(ir.Context_Kind) {
					interface_builtin(builder, kind, inst.type)
				}
			}
			if inst.op == .CALL && len(args) != 0 {
				callee, _ := args[0].(ir.Func_Id)
				target := ir.function_get(mod, callee)
				if target != nil {
					interface_type(builder, target.signature)
					if op, primitive := target.primitive.?; target.definition == .Primitive && primitive {
						interface_operation(builder, function, op, inst.type, args[1:])
					}
				}
			}
			if !collect_interface_operands(builder, function, entry, inst.op, args, inst.span) { return false }
		}
		for edge in block.edges {
			if !collect_interface_operands(builder, function, entry, .NOP, edge.arguments, block.span) { return false }
		}
	}
	return true
}

@(private)
collect_interface_operands :: proc(builder: ^Interface_Builder, function: ^ir.Function, entry: bool, op: ir.Op, args: []ir.Operand,
                                    span: ir.Span_Id) -> bool {
	for arg, index in args {
		#partial switch id in arg {
		case ir.Value_Id:
			if entry {
				if param, found := builder.context_params[id]; found { interface_builtin(builder, param.kind, param.type) }
			}
			immediate_usage(builder, function, op, args, index)
		case ir.Const_Id:
			constant := ir.const_get(&builder.mod.constants, id)
			interface_type(builder, constant.type)
			if spec, valid := constant.value.(ir.Spec_Const_Id); valid {
				if !interface_spec(builder, spec, span) { return false }
			}
		case ir.Type_Id:
			interface_type(builder, id)
		}
	}
	return true
}

@(private)
interface_builtin :: proc(builder: ^Interface_Builder, kind: ir.Context_Kind, type: ir.Type_Id) {
	builder.builtins[kind] = type
	if kind >= .Lane_Id { builder.caps += {.Subgroup_Basic} }
	if kind >= .Simdgroup_Eq_Mask { builder.caps += {.Subgroup_Ballot} }
}

@(private)
collect_push_members :: proc(builder: ^Interface_Builder, id: ir.Global_Id, global: ir.Global, base: u32) -> bool {
	use := builder.immediates[id]
	shape, structured := ir.type_get(&builder.mod.types, global.type).(ir.Struct)
	if structured && !use.all {
		if !slice.contains(use.fields, true) { return true }
	}
	layout, err := ir.type_layout(&builder.mod.types, global.type, .Std430)
	if err != .None || layout.runtime_sized {
		return link_error(builder.mod, builder.diags, global.span, "invalid live immediate layout")
	}
	if layout.size > max(u64)-u64(base) {
		return link_error(builder.mod, builder.diags, global.span, "immediate layout offset overflow")
	}
	if structured {
		if shape.layout == .Scalar { builder.caps += {.Scalar_Block_Layout} }
		for field, index in layout.fields {
			if !field.has_storage || (!use.all && !use.fields[index]) { continue }
			member := shape.fields[index]
			start := u64(base) + field.offset
			interface_type(builder, member.type, .Immediate)
			append(&builder.push, Push_Range{{id, member.name, member.type, start, 0}, start + field.size})
		}
	} else {
		interface_type(builder, global.type, .Immediate)
		append(&builder.push, Push_Range{{id, global.name, global.type, u64(base), 0}, u64(base) + layout.size})
	}
	return true
}

@(private)
interface_type :: proc(builder: ^Interface_Builder, id: ir.Type_Id, space: ir.Address_Space = .Thread) {
	if id == 0 { return }
	key := struct {type: ir.Type_Id, space: ir.Address_Space}{id, space}
	if builder.seen_types[key] { return }
	builder.seen_types[key] = true
	#partial switch shape in ir.type_get(&builder.mod.types, id) {
	case ir.Scalar:
		info := ir.scalar_info(shape)
		switch info.class {
		case .Float:
			if info.bits == 16 { builder.caps += {.Float16} }
			if info.bits == 64 { builder.caps += {.Float64} }
		case .Sint, .Uint:
			if info.bits == 8 { builder.caps += {.Int8} }
			if info.bits == 16 { builder.caps += {.Int16} }
			if info.bits == 64 { builder.caps += {.Int64} }
		case .Bool:
		}
		#partial switch space {
		case .Storage:
			if info.bits == 8 { builder.caps += {.Storage_8_Bit} }
			if info.bits == 16 { builder.caps += {.Storage_16_Bit} }
		case .Constant, .Uniform:
			if info.bits == 8 { builder.caps += {.Uniform_8_Bit} }
			if info.bits == 16 { builder.caps += {.Uniform_16_Bit} }
		case .Immediate:
			if info.bits == 8 { builder.caps += {.Push_Constant_8_Bit} }
			if info.bits == 16 { builder.caps += {.Push_Constant_16_Bit} }
		}
	case ir.Vector: interface_type(builder, shape.element, space)
	case ir.Matrix: interface_type(builder, shape.element, space)
	case ir.Array: interface_type(builder, shape.element, space)
	case ir.Ref:
		if shape.space != .Immediate { interface_type(builder, shape.target, shape.space) }
	case ir.Struct:
		if space != .Thread && shape.layout == .Scalar { builder.caps += {.Scalar_Block_Layout} }
		for field in shape.fields {
			if field.context_kind == nil { interface_type(builder, field.type, space) }
		}
	case ir.Enum: interface_type(builder, shape.base, space)
	case ir.Domain: interface_type(builder, shape.underlying, space)
	case ir.Resource:
		interface_type(builder, shape.texel)
		if shape.kind == .Image && (shape.format >= 6 && shape.format <= 20 ||
		   shape.format >= 25 && shape.format <= 29 || shape.format >= 34 && shape.format <= 39) {
			builder.caps += {.Storage_Image_Extended_Formats}
		}
	case ir.Signature:
		for param in shape.params { interface_type(builder, param) }
		for param in shape.contexts { interface_type(builder, param.type) }
		interface_type(builder, shape.result)
	}
}

@(private)
interface_operation :: proc(builder: ^Interface_Builder, function: ^ir.Function, op: ir.Op, type: ir.Type_Id, args: []ir.Operand) {
	types := &builder.mod.types
	if op > max(ir.Op) { return }
	if .Derivative in ir.op_info(op).effects { builder.caps += {.Derivatives_In_Compute} }
	if op >= .SIMDELECT && op <= .QUADSWAP {
		builder.caps += {.Subgroup_Basic}
		if op != .SIMDELECT && len(args) != 0 {
			data := ir.type_get(types, operand_type(builder.mod, function, args[0]))
			if vector, valid := data.(ir.Vector); valid { data = ir.type_get(types, vector.element) }
			if scalar, valid := data.(ir.Scalar); valid {
				info := ir.scalar_info(scalar)
				if info.bits != 32 && info.class != .Bool { builder.caps += {.Subgroup_Extended_Types} }
			}
		}
	}
	#partial switch op {
	case .SIMDALL, .SIMDANY, .SIMDIALLEQUAL, .SIMDFALLEQUAL, .SIMDBALLEQUAL:
		builder.caps += {.Subgroup_Vote}
	case .SIMDBALLOT, .SIMDINVERSEBALLOT, .SIMDBALLOTBIT, .SIMDBALLOTCOUNT, .SIMDBALLOTLSB, .SIMDBALLOTMSB,
	     .SIMDBROADCAST, .SIMDBROADCASTFIRST:
		builder.caps += {.Subgroup_Ballot}
	case .SIMDSHUFFLE, .SIMDSHUFFLEXOR:
		builder.caps += {.Subgroup_Shuffle}
	case .SIMDSHUFFLEUP, .SIMDSHUFFLEDOWN:
		builder.caps += {.Subgroup_Shuffle_Relative}
	case .SIMDROTATE: builder.caps += {.Subgroup_Rotate}
	case .QUADBROADCAST, .QUADSWAP: builder.caps += {.Subgroup_Quad}
	case .NURI: builder.caps += {.Descriptor_Indexing}
	case .DEMOTE, .ISHELPERLANE: builder.caps += {.Demote_To_Helper}
	case .SPARSESAMPLE, .SPARSESAMPLELOD, .SPARSEGATHER, .SPARSESAMPLECMP, .SPARSESAMPLECMPLOD, .SPARSEGATHERCMP:
		builder.caps += {.Sparse_Residency}
	case .ATOMICFADD: builder.caps += {.Atomic_Float_Add}
	case .ATOMICFMIN, .ATOMICFMAX: builder.caps += {.Atomic_Float_Min_Max}
	case .IMGLOAD, .IMGSTORE:
		if len(args) != 0 {
			if image, valid := ir.type_get(types, operand_type(builder.mod, function, args[0])).(ir.Resource); valid && image.kind == .Image {
				if image.format == 0 {
					builder.caps += {.Storage_Image_Read_Without_Format} if op == .IMGLOAD else {.Storage_Image_Write_Without_Format}
				}
			}
		}
	}
	if op >= .SIMDIADD && op <= .SIMDBNE {
		builder.caps += {.Subgroup_Arithmetic}
		if len(args) == 3 { builder.caps += {.Subgroup_Clustered} }
	}
	if op >= .ATOMICLOAD && op <= .ATOMICBXOR {
		atomic_type := type
		if len(args) != 0 {
			if ref, valid := ir.type_get(types, operand_type(builder.mod, function, args[0])).(ir.Ref); valid { atomic_type = ref.target }
		}
		scalar, _ := ir.type_get(types, atomic_type).(ir.Scalar)
		if scalar == .I64 || scalar == .U64 { builder.caps += {.Atomic_Int64} }
	}
}
