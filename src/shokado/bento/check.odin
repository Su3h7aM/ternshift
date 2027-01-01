package bento

import "../ir"
import "core:mem"
import "core:strings"

// Callee is what a call resolved to.
Callee :: struct {
	module: ^ir.Module, // the module of function, which may be an import
	decl: ^Decl,
	function: ir.Func_Id,
	generic_args: []ir.Generic_Arg, // in the table of the checked module
}

// Sema_Result is the outcome of checking one module. It owns everything it
// points at. Type and constant ids refer to its own module, which is also the
// export surface other modules import.
Sema_Result :: struct {
	allocator: mem.Allocator,
	arena: mem.Dynamic_Arena,
	module: ir.Module,
	ast: ^AST,
	env: Module_Env,
	types: []ir.Type_Id, // by node
	second: map[Node_Id]ir.Type_Id, // the second result of a call or tuple
	consts: map[Node_Id]ir.Const_Id, // folded values by node
	callees: map[Node_Id]Callee, // by Call node
	math: map[Node_Id]ir.Math_Flags, // by Fn, Block or entry body node
	uniformity: map[Node_Id]ir.Uniformity, // the scope a region runs in
	field_spaces: map[ir.Nominal_Id][]Maybe(ir.Address_Space), // where each field of a bound struct lives
	field_requirements: map[Node_Id]ir.Requirement,
	zero_init: map[Node_Id]bool, // workgroup lets declared with [[zero_init]]
	loop_flags: map[Node_Id]ir.Loop_Flags, // loop attributes from [[unroll]] / [[dont_unroll]]
	ok: bool,
}

// Fn_State is what the body being checked needs to know.
Fn_State :: struct {
	decl: ^Decl,
	ret, second: ir.Type_Id,
	stage: Maybe(ir.Stage),
	loops: int,
	math: ir.Math_Flags,
	math_policy: ir.Math_Policy,
}

Xlate_Key :: struct {
	module: ^ir.Module,
	type: ir.Type_Id,
}

Feature_Key :: struct {
	env: ^Module_Env,
	decl: ir.Decl_Id,
	field: int,
}

Requirement_Inputs :: struct {
	parameter, feature, spec: bool,
}

Checker :: struct {
	r: ^Sema_Result,
	options: Options,
	diagnostics: ^ir.Diagnostics,
	module: ^ir.Module,
	types: ^ir.Type_Table,
	env: ^Module_Env,
	ast: ^AST,
	scopes: [dynamic]Scope_Frame,
	floor: int,
	fn: ^Fn_State,
	reported: map[[2]u32]struct{},
	outside: map[^ir.Module]^Module_Env,
	owned_envs: [dynamic]^Module_Env,
	xlated: map[Xlate_Key]ir.Type_Id,
	features: map[Feature_Key]ir.Feature_Id,
	requirement: ^Requirement_Inputs,
	quiet_depth: int,
	signature_shapes: bool, // a const or space generic makes a Generic_Vector, Generic_Matrix or Generic_Ref
	void_type, poison_type, u32_type, b32_type, i32_type, f32_type: ir.Type_Id,
	scalar_types: [ir.Scalar]ir.Type_Id,
	entries: [dynamic]^Decl,
}

quiet :: proc(c: ^Checker) { c.quiet_depth += 1 }
unquiet :: proc(c: ^Checker) { c.quiet_depth -= 1 }

// check type-checks one parsed module. Errors go to diagnostics and the result
// is still returned so that tooling can inspect what did check. The result is
// ok when no error was reported. Release it with sema_destroy.
check :: proc(ast: ^AST, diagnostics: ^ir.Diagnostics, options: Options = {}, allocator := context.allocator) -> (result: ^Sema_Result, ok: bool) {
	result = new(Sema_Result, allocator)
	result.allocator, result.ast = allocator, ast
	mem.dynamic_arena_init(&result.arena, allocator, allocator)
	context.allocator = mem.dynamic_arena_allocator(&result.arena)
	errors := diagnostics.error_count

	module_id: u32 = 1
	if options.registry != nil {
		options.registry.next_module += 1
		module_id = options.registry.next_module
	}
	ir.module_init(&result.module, ir.Module_Id(module_id), allocator)
	result.env = {ast = ast, module = &result.module, result = result}
	result.env.names = make(map[string][dynamic]^Decl)
	result.env.imports = make(map[string]^Module_Env)
	result.types = make([]ir.Type_Id, len(ast.nodes))
	result.second = make(map[Node_Id]ir.Type_Id)
	result.consts = make(map[Node_Id]ir.Const_Id)
	result.callees = make(map[Node_Id]Callee)
	result.math = make(map[Node_Id]ir.Math_Flags)
	result.uniformity = make(map[Node_Id]ir.Uniformity)
	result.field_spaces = make(map[ir.Nominal_Id][]Maybe(ir.Address_Space))
	result.field_requirements = make(map[Node_Id]ir.Requirement)
	result.zero_init = make(map[Node_Id]bool)
	result.loop_flags = make(map[Node_Id]ir.Loop_Flags)

	c := Checker {
		r = result,
		options = options,
		diagnostics = diagnostics,
		module = &result.module,
		types = &result.module.types,
		env = &result.env,
		ast = ast,
		scopes = make([dynamic]Scope_Frame),
		reported = make(map[[2]u32]struct{}),
		outside = make(map[^ir.Module]^Module_Env),
		xlated = make(map[Xlate_Key]ir.Type_Id),
		features = make(map[Feature_Key]ir.Feature_Id),
	}
	intern_basic_types(&c)
	scope_push(&c) // generic and local names never live in the file scope
	register_decls(&c)
	for decl in result.env.decls { resolve_decl(&c, decl) }
	for decl in result.env.decls {
		if decl.kind == .Feature { check_feature_requirements(&c, decl) }
		if decl.kind == .Fn { check_fn_body(&c, decl) }
	}
	validate_entries(&c)
	scope_pop(&c)
	result.ok = diagnostics.error_count == errors
	if options.registry != nil { options.registry.results[&result.module] = result }
	return result, result.ok
}

sema_destroy :: proc(result: ^Sema_Result) {
	if result == nil { return }
	allocator := result.allocator
	ir.module_destroy(&result.module)
	mem.dynamic_arena_destroy(&result.arena)
	free(result, allocator)
}

intern_basic_types :: proc(c: ^Checker) {
	for scalar in ir.Scalar { c.scalar_types[scalar] = ir.type_intern(c.types, scalar) }
	c.void_type = ir.type_intern(c.types, ir.Void{})
	c.poison_type = ir.type_intern(c.types, ir.Poison{})
	c.u32_type, c.b32_type, c.i32_type, c.f32_type = c.scalar_types[.U32], c.scalar_types[.B32], c.scalar_types[.I32], c.scalar_types[.F32]
}

// record stores the type of a node of the checked module.
record :: proc(c: ^Checker, id: Node_Id, ty: Ty) {
	if c.env != &c.r.env || id == NIL || int(id) >= len(c.r.types) { return }
	c.r.types[id] = ty.type
	if ty.second != 0 { c.r.second[id] = ty.second }
	if ty.comptime && ty.val.kind != .None && ty.lit == .None && ty.type != 0 {
		if folded := const_id(c, ty.val, ty.type); folded != 0 { c.r.consts[id] = folded }
	}
}

// ---- attributes ----

Attr_Subject :: enum u8 {Fn, Entry, Type, Const, Struct, Field, Block, Let, Loop}
Attr_Subjects :: bit_set[Attr_Subject; u16]

Attrs :: struct {
	stage: Maybe(ir.Stage),
	size: ir.Local_Size,
	size_count: int,
	limit: Maybe(u32),
	opcode: Maybe(ir.Op),
	intrinsic: ir.Intrinsic,
	layout: ir.Layout_Rule,
	operand: Maybe(u32),
	ctx_kind: Maybe(ir.Context_Kind),
	spec_id: Maybe(u32),
	storage, constant, immediate, image, texture, sampler, location, attribute: Maybe(u32),
	requires: Node_Id,
	math: Maybe(ir.Math_Flags),
	inline: Maybe(bool),
	zero_init: bool,
	unroll: bool,
	dont_unroll: bool,
}

@(rodata)
attr_table := [?]struct {
	name: string,
	subjects: Attr_Subjects,
	least, most: int,
} {
	{"stage", {.Entry}, 1, 1},
	{"workgroup_size", {.Entry}, 1, 3},
	{"workgroup_limit", {.Entry}, 1, 1},
	{"spec_id", {.Const}, 1, 1},
	{"zero_init", {.Let}, 0, 0},
	{"unroll", {.Loop}, 0, 0},
	{"dont_unroll", {.Loop}, 0, 0},
	{"early_depth_test", {.Entry}, 0, 0},
	{"export", {.Fn, .Entry, .Type, .Const}, 0, 0},
	{"opcode", {.Fn}, 1, 1},
	{"intrinsic", {.Fn}, 1, 1},
	{"const", {.Fn}, 0, 0},
	{"operand", {.Struct}, 1, 1},
	{"layout", {.Struct}, 1, 1},
	{"interpolate", {.Field}, 1, 2},
	{"invariant", {.Field}, 0, 0},
	{"format", {.Field}, 1, 2},
	{"math", {.Fn, .Entry, .Block}, 0, len(ir.Math_Flag)},
	{"inline", {.Fn}, 1, 1},
	{"heap", {.Field}, 0, 0},
	{"attribute", {.Field}, 1, 1},
	{"context", {.Field}, 1, 1},
	{"location", {.Field}, 1, 1},
	{"color", {.Field}, 1, 2},
	{"storage", {.Field}, 1, 1},
	{"requires", {.Field}, 1, 1},
	{"constant", {.Field}, 1, 1},
	{"immediate", {.Field}, 1, 1},
	{"image", {.Field}, 1, 1},
	{"texture", {.Field}, 1, 1},
	{"sampler", {.Field}, 1, 1},
}

// parse_attrs validates a list of `[[...]]` attributes against the node kind
// it sits on and reads the ones the checker needs.
parse_attrs :: proc(c: ^Checker, range: Node_Range, subject: Attr_Subject, entry := false) -> (attrs: Attrs) {
	seen := make(map[string]struct{}, context.temp_allocator)
	for id in ast_list(c.ast, range) {
		attr := c.ast.nodes[id].data.(Attr) or_continue
		row := -1
		for item, i in attr_table {
			if item.name == attr.name { row = i }
		}
		if row < 0 {
			error_at(c, id, "unknown attribute '%s'", attr.name)
			continue
		}
		spec := attr_table[row]
		if subject not_in spec.subjects && !(subject == .Fn && entry && .Entry in spec.subjects) {
			error_at(c, id, "attribute '%s' cannot be used here", attr.name)
			continue
		}
		if attr.name in seen { error_at(c, id, "duplicate attribute '%s'", attr.name) }
		seen[attr.name] = {}
		args := ast_list(c.ast, attr.args)
		if len(args) < spec.least || len(args) > spec.most {
			error_at(c, id, "attribute '%s' takes %d to %d arguments", attr.name, spec.least, spec.most)
			continue
		}
		apply_attr(c, id, attr, args, &attrs)
	}
	return
}

attr_u32 :: proc(c: ^Checker, arg: Node_Id) -> (value: u32, ok: bool) {
	ty := check_expr(c, arg, {want = c.u32_type})
	if is_poison(c, ty.type) { return 0, false }
	if !ty.comptime || ty.val.kind != .Int {
		error_at(c, arg, "expected a constant integer")
		return 0, false
	}
	if ty.val.i < 0 || ty.val.i > i128(max(u32)) {
		error_at(c, arg, "attribute value %v is out of range", ty.val.i)
		return 0, false
	}
	return u32(ty.val.i), true
}

// attr_workgroup_dimension reads one workgroup_size argument: a literal
// integer, a u32 specialization constant, or a u32 feature expression.
attr_workgroup_dimension :: proc(c: ^Checker, arg: Node_Id) -> (dimension: ir.Local_Size_Dimension, ok: bool) {
	ty := check_expr(c, arg, {want = c.u32_type})
	if is_poison(c, ty.type) { return nil, false }
	if ty.comptime {
		#partial switch ty.val.kind {
		case .Int:
			if ty.val.i < 0 || ty.val.i > i128(max(u32)) {
				error_at(c, arg, "attribute value %v is out of range", ty.val.i)
				return nil, false
			}
			value := u32(ty.val.i)
			if value == 0 { error_at(c, arg, "workgroup size must not be zero") }
			return value, true
		case .Spec:
			scalar, scalar_ok := type_scalar(c, ty.type)
			if !scalar_ok || scalar != .U32 {
				error_at(c, arg, "a workgroup size specialization constant must have type u32")
				return nil, false
			}
			return ty.val.spec, true
		case .Sym:
			scalar, scalar_ok := type_scalar(c, ty.type)
			if !scalar_ok || scalar != .U32 {
				error_at(c, arg, "a workgroup size expression must have type u32")
				return nil, false
			}
			id := const_id(c, ty.val, c.u32_type)
			if id == 0 {
				error_at(c, arg, "invalid workgroup size expression")
				return nil, false
			}
			return id, true
		}
	}
	error_at(c, arg, "expected a constant integer, u32 specialization constant, or u32 feature expression")
	return nil, false
}

attr_selector :: proc(c: ^Checker, arg: Node_Id) -> (name: string, ok: bool) {
	selector, is_selector := c.ast.nodes[arg].data.(Selector)
	if !is_selector {
		error_at(c, arg, "expected an enumerator such as '.Name'")
		return "", false
	}
	return selector.name, true
}

apply_attr :: proc(c: ^Checker, id: Node_Id, attr: Attr, args: []Node_Id, attrs: ^Attrs) {
	switch attr.name {
	case "requires": attrs.requires = args[0]
	case "stage":
		name, ok := attr_selector(c, args[0])
		if !ok { return }
		switch name {
		case "Compute": attrs.stage = ir.Stage.Compute
		case "Vertex": attrs.stage = ir.Stage.Vertex
		case "Fragment": attrs.stage = ir.Stage.Fragment
		case: error_at(c, args[0], "unknown stage '.%s'", name)
		}
	case "workgroup_size":
		for arg, i in args {
			if dimension, ok := attr_workgroup_dimension(c, arg); ok { attrs.size[i] = dimension }
		}
		attrs.size_count = len(args)
		for i in len(args) ..< 3 { attrs.size[i] = u32(1) }
	case "workgroup_limit":
		if value, ok := attr_u32(c, args[0]); ok { attrs.limit = value }
	case "opcode":
		if value, ok := attr_u32(c, args[0]); ok {
			if op, valid := ir.op_from_index(int(value)); valid {
				attrs.opcode = op
			} else {
				error_at(c, args[0], "opcode %d does not exist", value)
			}
		}
	case "intrinsic":
		if value, ok := attr_u32(c, args[0]); ok {
			if intrinsic, valid := ir.intrinsic_from_index(int(value)); valid && intrinsic != .None {
				attrs.intrinsic = intrinsic
			} else {
				error_at(c, args[0], "intrinsic %d does not exist", value)
			}
		}
	case "operand":
		if value, ok := attr_u32(c, args[0]); ok { attrs.operand = value }
	case "context":
		if value, ok := attr_u32(c, args[0]); ok {
			if kind, valid := ir.context_from_index(int(value)); valid {
				attrs.ctx_kind = kind
			} else {
				error_at(c, args[0], "context %d does not exist", value)
			}
		}
	case "layout":
		name, ok := attr_selector(c, args[0])
		if !ok { return }
		switch name {
		case "Std140": attrs.layout = .Std140
		case "Std430": attrs.layout = .Std430
		case "Scalar": attrs.layout = .Scalar
		case: error_at(c, args[0], "unknown layout '.%s'", name)
		}
	case "storage", "constant", "immediate", "image", "texture", "sampler", "location", "attribute":
		value, ok := attr_u32(c, args[0])
		if !ok { return }
		switch attr.name {
		case "storage": attrs.storage = value
		case "constant": attrs.constant = value
		case "immediate": attrs.immediate = value
		case "image": attrs.image = value
		case "texture": attrs.texture = value
		case "sampler": attrs.sampler = value
		case "location": attrs.location = value
		case "attribute": attrs.attribute = value
		}
	case "spec_id":
		if value, ok := attr_u32(c, args[0]); ok { attrs.spec_id = value }
	case "zero_init":
		attrs.zero_init = true
	case "inline":
		ty := check_expr(c, args[0], {want = c.b32_type})
		if ty.comptime && ty.val.kind == .Bool { attrs.inline = ty.val.i != 0 }
	case "math":
		flags: ir.Math_Flags
		table := ir.MATH_FLAG_INFO
		for arg in args {
			name, ok := attr_selector(c, arg)
			if !ok { continue }
			found := false
			for info, flag in table {
				if info.selector == name {
					flags += {flag}
					found = true
				}
			}
			if !found { error_at(c, arg, "unknown math flag '.%s'", name) }
		}
		attrs.math = flags
	case "unroll": attrs.unroll = true
	case "dont_unroll": attrs.dont_unroll = true
	}
}

// ---- types ----

// resolve_type reads a type written in the source. A mistake is reported and
// the result is poison, which hides follow-up errors.
resolve_type :: proc(c: ^Checker, id: Node_Id) -> ir.Type_Id {
	type := resolve_type_node(c, id)
	if type == 0 { return c.poison_type }
	return type
}

@(private = "file")
resolve_type_node :: proc(c: ^Checker, id: Node_Id) -> ir.Type_Id {
	switch data in c.ast.nodes[id].data {
	case Type_Name: return resolve_type_name(c, id, data)
	case Type_Bracket: return resolve_bracket(c, id, data)
	case Type_Ref:
		if space, ok := c.ast.nodes[data.target].data.(Type_Space); ok {
			target := resolve_type(c, space.target)
			if param, generic := generic_space(c, space.space); generic && !is_poison(c, target) {
				access := ir.Access_Mode.Read_Write
				return ir.type_intern(c.types, ir.Generic_Ref{target, param, access})
			}
			address, found := resolve_space(c, data.target, space.space)
			if !found || is_poison(c, target) { return c.poison_type }
			return ir.type_intern(c.types, ir.Ref{target, address, space_access(address)})
		}
		error_at(c, id, "a reference needs a memory space, as in '&storage T'")
		return c.poison_type
	case Type_Space:
		error_at(c, id, "a memory space is only valid on a variable or a reference")
		return c.poison_type
	case Struct: return resolve_anonymous_struct(c, id, data)
	case Type_Tuple:
		error_at(c, id, "a tuple is only valid as a result type")
		return c.poison_type
	case Type_Function:
		error_at(c, id, "function types are not supported")
		return c.poison_type
	case Poison: return c.poison_type
	case Root, Module, Import, Using, Fn, Param, With_Param, Generic, Field, Enum, Enumerator, Domain, Alias, Const, Attributed,
	     Attr, Binding, Pattern, Bit_Field, Let, Block, If, For, For_In, Const_If, Const_For, Return, Jump, Assign, Expr_Stmt,
	     Ident, Literal, Selector, Unary, Ref, Deref, Binary, Range, Conditional, Cast, Spread, Key_Value, Call, Instance,
	     Placeholder, Index, Field_Expr, Compound, Pack:
		error_at(c, id, "expected a type")
	}
	return c.poison_type
}

// generic_space finds the generic of a signature that a memory space names.
generic_space :: proc(c: ^Checker, name: string) -> (param: ir.Type_Id, ok: bool) {
	if !c.signature_shapes { return 0, false }
	entity := lookup(c, name)
	if entity.kind != .Local || entity.local.kind != .Space_Param || entity.local.known || entity.local.type == 0 { return 0, false }
	return entity.local.type, true
}

// generic_count finds a vector or matrix dimension that names a const generic
// of a signature. A dimension of a known size is not generic.
generic_count :: proc(c: ^Checker, id: Node_Id) -> (count: ir.Type_Id, ok: bool) {
	if !c.signature_shapes { return 0, false }
	param := const_generic_in(c, id)
	if param == nil || param.known { return 0, false }
	count, ok = const_count(c, id, param).(ir.Type_Id)
	return
}

resolve_space :: proc(c: ^Checker, id: Node_Id, name: string) -> (ir.Address_Space, bool) {
	if space, ok := space_from_name(name); ok { return space, true }
	entity := lookup(c, name)
	if entity.kind == .Local && entity.local.kind == .Space_Param {
		if entity.local.known { return entity.local.space, true }
		return .Storage, false
	}
	error_at(c, id, "unknown memory space '%s'", name)
	return .Thread, false
}

// parse_vector_name reads names such as `f32x4`.
parse_vector_name :: proc(name: string) -> (scalar: ir.Scalar, lanes: u8, ok: bool) {
	if len(name) < 4 || name[len(name) - 2] != 'x' { return }
	count := name[len(name) - 1]
	if count < '2' || count > '4' { return }
	table := ir.SCALAR_INFO
	for info, s in table {
		if info.name == name[:len(name) - 2] { return s, count - '0', true }
	}
	return
}

@(private = "file")
resolve_type_name :: proc(c: ^Checker, id: Node_Id, data: Type_Name) -> ir.Type_Id {
	table := ir.SCALAR_INFO
	for info, scalar in table {
		if info.name == data.name { return c.scalar_types[scalar] }
	}
	if scalar, lanes, ok := parse_vector_name(data.name); ok {
		return ir.type_intern(c.types, ir.Vector{c.scalar_types[scalar], lanes})
	}
	entity := lookup(c, data.name)
	switch entity.kind {
	case .Local:
		if entity.local.kind == .Type_Param {
			if entity.local.type == 0 { return 0 }
			return entity.local.type
		}
		error_at(c, id, "'%s' is not a type", data.name)
	case .Decls:
		decl := entity.decls[0]
		switch decl.kind {
		case .Struct, .Feature: return resolve_struct_use(c, id, decl, data.args)
		case .Enum, .Domain, .Alias:
			if data.args.count != 0 { error_at(c, id, "'%s' takes no generic arguments", data.name) }
			return decl_type(c, decl)
		case .Const, .Fn: error_at(c, id, "'%s' is not a type", data.name)
		}
	case .Module: error_at(c, id, "'%s' is a module, not a type", data.name)
	case .None: error_at(c, id, "unknown type '%s'", data.name)
	}
	return c.poison_type
}

// decl_type returns the type a declaration gives, in the table of the checked
// module.
decl_type :: proc(c: ^Checker, decl: ^Decl) -> ir.Type_Id {
	if decl.env.module == c.module {
		resolve_decl(c, decl)
		return decl.type if decl.type != 0 else c.poison_type
	}
	if decl.type == 0 { return c.poison_type }
	return xlate_type(c, decl.env.module, decl.type)
}

// xlate_type copies a type from the table of another module into this one.
xlate_type :: proc(c: ^Checker, from: ^ir.Module, id: ir.Type_Id) -> ir.Type_Id {
	if from == c.module || id == 0 { return id }
	key := Xlate_Key{from, id}
	if cached, ok := c.xlated[key]; ok { return cached }
	result: ir.Type_Id
	name :: proc(c: ^Checker, from: ^ir.Module, id: ir.Name_Id) -> ir.Name_Id {
		return ir.name_intern(c.module, ir.name_get(from, id))
	}
	switch data in ir.type_get(&from.types, id) {
	case ir.Scalar: result = ir.type_intern(c.types, data)
	case ir.Void: result = c.void_type
	case ir.Poison: result = c.poison_type
	case ir.Vector: result = ir.type_intern(c.types, ir.Vector{xlate_type(c, from, data.element), data.lanes})
	case ir.Matrix: result = ir.type_intern(c.types, ir.Matrix{xlate_type(c, from, data.element), data.columns, data.rows})
	case ir.Generic_Vector: result = ir.type_intern(c.types, ir.Generic_Vector{xlate_type(c, from, data.element), xlate_type(c, from, data.lanes)})
	case ir.Generic_Matrix:
		xlate_count :: proc(c: ^Checker, from: ^ir.Module, count: ir.Generic_Count) -> ir.Generic_Count {
			if param, ok := count.(ir.Type_Id); ok { return xlate_type(c, from, param) }
			return count
		}
		result = ir.type_intern(c.types, ir.Generic_Matrix{xlate_type(c, from, data.element), xlate_count(c, from, data.columns), xlate_count(c, from, data.rows)})
	case ir.Generic_Ref:
		result = ir.type_intern(c.types, ir.Generic_Ref{xlate_type(c, from, data.target), xlate_type(c, from, data.space), data.access})
	case ir.Array:
		count := data.count
		if param, ok := count.(ir.Type_Id); ok { count = xlate_type(c, from, param) }
		result = ir.type_intern(c.types, ir.Array{xlate_type(c, from, data.element), count})
	case ir.Ref: result = ir.type_intern(c.types, ir.Ref{xlate_type(c, from, data.target), data.space, data.access})
	case ir.Resource:
		resource := data
		resource.texel = xlate_type(c, from, data.texel) if data.texel != 0 else 0
		result = ir.type_intern(c.types, resource)
	case ir.Struct:
		fields := make([]ir.Field, len(data.fields), context.temp_allocator)
		for field, i in data.fields {
			fields[i] = {name(c, from, field.name), xlate_type(c, from, field.type), 0, field.context_kind}
		}
		arguments := make([]ir.Generic_Arg, len(data.arguments), context.temp_allocator)
		for argument, i in data.arguments {
			if type, ok := argument.(ir.Type_Id); ok { arguments[i] = xlate_type(c, from, type) } else { arguments[i] = argument }
		}
		result = ir.type_intern(c.types, ir.Struct{data.identity, name(c, from, data.name), fields, arguments, data.layout, 0})
	case ir.Enum:
		members := make([]ir.Enum_Member, len(data.members), context.temp_allocator)
		for member, i in data.members { members[i] = {name(c, from, member.name), member.value} }
		result = ir.type_intern(c.types, ir.Enum{data.identity, name(c, from, data.name), xlate_type(c, from, data.base), members})
	case ir.Domain:
		domain := data
		domain.name, domain.underlying = name(c, from, data.name), xlate_type(c, from, data.underlying)
		result = ir.type_intern(c.types, domain)
	case ir.Generic_Param:
		param := data
		if type, ok := data.constraint.(ir.Type_Id); ok { param.constraint = xlate_type(c, from, type) }
		result = ir.type_intern(c.types, param)
	case ir.Signature:
		signature := data
		params := make([]ir.Type_Id, len(data.params), context.temp_allocator)
		for param, i in data.params { params[i] = xlate_type(c, from, param) }
		signature.params, signature.result = params, xlate_type(c, from, data.result)
		signature.second = xlate_type(c, from, data.second)
		result = ir.type_intern(c.types, signature)
	case nil: result = 0
	}
	c.xlated[key] = result
	return result
}

@(private = "file")
resolve_bracket :: proc(c: ^Checker, id: Node_Id, data: Type_Bracket) -> ir.Type_Id {
	switch data.kind {
	case .Array:
		element := resolve_type(c, data.elem)
		if is_poison(c, element) { return element }
		count: ir.Array_Count
		#partial switch count_data in c.ast.nodes[data.count].data {
		case Placeholder: count = ir.Runtime_Count{}
		case Generic:
			entity := lookup(c, count_data.name)
			if entity.kind != .Local || entity.local.kind != .Const_Param {
				error_at(c, data.count, "'%s' is not a generic parameter", count_data.name)
				return c.poison_type
			}
			count = const_count(c, data.count, entity.local)
		case:
			value, ok := count_value(c, data.count)
			if !ok { return c.poison_type }
			if known, is_known := value.?; is_known {
				count = known
			} else if param := const_generic_in(c, data.count); param != nil {
				count = const_count(c, data.count, param)
			} else if cid, has_const := c.r.consts[data.count]; has_const {
				if expr, is_expr := ir.const_get(&c.module.constants, cid).value.(ir.Expr_Id); is_expr {
					count = expr
				} else {
					error_at(c, data.count, "the length of an array must be a constant")
					return c.poison_type
				}
			} else {
				error_at(c, data.count, "the length of an array must be a constant")
				return c.poison_type
			}
		}
		if known, ok := count.(u64); ok && known == 0 {
			error_at(c, data.count, "an array has at least one element")
			return c.poison_type
		}
		type := ir.type_intern(c.types, ir.Array{element, count})
		if type == 0 {
			error_at(c, id, "this array type is not valid")
			return c.poison_type
		}
		return type
	case .Vector:
		element := resolve_type(c, data.elem)
		if is_poison(c, element) { return element }
		if param, generic := generic_count(c, data.count); generic {
			return ir.type_intern(c.types, ir.Generic_Vector{element, param})
		}
		lanes, ok := count_value(c, data.count)
		known, is_known := lanes.?
		if !ok { return c.poison_type }
		if !is_known || known < 2 || known > 4 {
			if param := const_generic_in(c, data.count); param != nil && !is_known { return c.poison_type }
			error_at(c, data.count, "a vector has two to four lanes")
			return c.poison_type
		}
		type := ir.type_intern(c.types, ir.Vector{element, u8(known)})
		if type == 0 {
			error_at(c, id, "the element of a vector must be a scalar")
			return c.poison_type
		}
		return type
	case .Matrix:
		inner, is_vector := c.ast.nodes[data.elem].data.(Type_Bracket)
		if !is_vector || inner.kind != .Vector {
			error_at(c, data.elem, "a matrix is written '[matrix; C][vector; R]T'")
			return c.poison_type
		}
		element := resolve_type(c, inner.elem)
		columns_param, generic_columns := generic_count(c, data.count)
		rows_param, generic_rows := generic_count(c, inner.count)
		if generic_columns || generic_rows {
			if is_poison(c, element) { return element }
			columns, rows: ir.Generic_Count = columns_param, rows_param
			known: bool
			if !generic_columns {
				columns, known = known_count(c, data.count)
				if !known { return c.poison_type }
			}
			if !generic_rows {
				rows, known = known_count(c, inner.count)
				if !known { return c.poison_type }
			}
			return ir.type_intern(c.types, ir.Generic_Matrix{element, columns, rows})
		}
		columns, ok1 := count_value(c, data.count)
		rows, ok2 := count_value(c, inner.count)
		cols, has_cols := columns.?
		row_count, has_rows := rows.?
		if !ok1 || !ok2 || is_poison(c, element) { return c.poison_type }
		if !has_cols || !has_rows { return c.poison_type }
		type := ir.type_intern(c.types, ir.Matrix{element, u8(cols), u8(row_count)})
		if type == 0 {
			error_at(c, id, "this matrix type is not valid")
			return c.poison_type
		}
		return type
	case .Image, .Sampled, .Texture:
		return resolve_resource(c, id, data, false)
	case .Layer:
		inner, is_resource := c.ast.nodes[data.elem].data.(Type_Bracket)
		if !is_resource || (inner.kind != .Image && inner.kind != .Sampled && inner.kind != .Texture) {
			error_at(c, id, "a layer wraps an image, a sampled image or a texture")
			return c.poison_type
		}
		return resolve_resource(c, data.elem, inner, true)
	case .Table:
		error_at(c, id, "tables are not supported yet")
		return c.poison_type
	}
	return c.poison_type
}

@(private = "file")
resolve_resource :: proc(c: ^Checker, id: Node_Id, data: Type_Bracket, arrayed: bool) -> ir.Type_Id {
	texel_node := data.elem
	multisampled := false
	if inner, ok := c.ast.nodes[texel_node].data.(Type_Bracket); ok && inner.kind == .Array {
		multisampled, texel_node = true, inner.elem
	}
	texel := resolve_type(c, texel_node)
	dimension, ok := count_value(c, data.count)
	if is_poison(c, texel) { return texel }
	size, known := dimension.?
	if !ok || !known { return c.poison_type }
	resource := ir.Resource{kind = resource_kind(data.kind), texel = texel, arrayed = arrayed, multisampled = multisampled}
	switch size {
	case 1: resource.dimension = .D1
	case 2: resource.dimension = .D2
	case 3: resource.dimension = .D3
	case 6: resource.dimension = .Cube
	case:
		error_at(c, data.count, "the dimension of an image is 1, 2, 3 or 6")
		return c.poison_type
	}
	return ir.type_intern(c.types, resource)
}

// known_count reads a matrix dimension that sits next to a generic one.
known_count :: proc(c: ^Checker, id: Node_Id) -> (count: ir.Generic_Count, ok: bool) {
	value, valid := count_value(c, id)
	known, is_known := value.?
	if !valid || !is_known || known > u64(max(u8)) { return nil, false }
	return u8(known), true
}

// count_value reads the count of a bracket type. A count that names a generic
// is not known yet, which is not an error.
count_value :: proc(c: ^Checker, id: Node_Id) -> (value: Maybe(u64), ok: bool) {
	if generic, is_generic := c.ast.nodes[id].data.(Generic); is_generic {
		entity := lookup(c, generic.name)
		if entity.kind == .Local && entity.local.kind == .Const_Param && entity.local.known && entity.local.val.kind == .Int {
			return u64(entity.local.val.i), true
		}
		return nil, true
	}
	if _, is_placeholder := c.ast.nodes[id].data.(Placeholder); is_placeholder { return nil, true }
	ty := check_expr(c, id, {want = c.u32_type})
	if is_poison(c, ty.type) { return nil, false }
	if !ty.comptime {
		error_at(c, id, "expected a constant expression")
		return nil, false
	}
	if ty.val.kind != .Int { return nil, true }
	if ty.val.i < 0 || ty.val.i > i128(max(u32)) {
		error_at(c, id, "the count %v is out of range", ty.val.i)
		return nil, false
	}
	return u64(ty.val.i), true
}

// const_generic_in finds a const generic that an expression reads.
const_generic_in :: proc(c: ^Checker, id: Node_Id) -> ^Local {
	#partial switch data in c.ast.nodes[id].data {
	case Ident:
		entity := lookup(c, data.name)
		if entity.kind == .Local && entity.local.kind == .Const_Param { return entity.local }
	case Generic:
		entity := lookup(c, data.name)
		if entity.kind == .Local && entity.local.kind == .Const_Param { return entity.local }
	}
	return nil
}

// const_count turns a const generic into the count of an array. A generic
// whose value is known becomes a number.
const_count :: proc(c: ^Checker, id: Node_Id, local: ^Local) -> ir.Array_Count {
	if local.known && local.val.kind == .Int { return u64(local.val.i) }
	if local.sym != 0 { return local.sym }
	// The same generic always gives the same type, whichever node names it. A
	// const parameter also names its position, which lets an importer that
	// holds only the IR bind the count to the argument.
	owner := ir.Decl_Id(0)
	if local.position != 0 { owner = CONST_PARAM_OWNER | ir.Decl_Id(local.position - 1) }
	return ir.type_intern(c.types, ir.Generic_Param{owner = {c.module.id, owner}, index = u32(local.node), constraint = local.type})
}

@(private = "file")
resolve_anonymous_struct :: proc(c: ^Checker, id: Node_Id, data: Struct) -> ir.Type_Id {
	identity := ir.Nominal_Id{c.module.id, ir.Decl_Id(0x4000_0000 | u32(id))}
	return build_struct(c, id, data, identity, nil, {}, .None)
}

// resolve_struct_use names a struct, with the generic arguments given.
@(private = "file")
resolve_struct_use :: proc(c: ^Checker, id: Node_Id, decl: ^Decl, args: Node_Range) -> ir.Type_Id {
	generics: Node_Range
	if decl.env.ast != nil {
		saved := enter_env(c, decl.env)
		generics = c.ast.nodes[decl.node].data.(Struct).generics
		leave_env(c, saved)
	}
	list := ast_list(c.ast, args)
	if int(generics.count) != len(list) {
		error_at(c, id, "'%s' takes %d generic arguments, found %d", decl.name, generics.count, len(list))
		return c.poison_type
	}
	if generics.count == 0 {
		if decl.env.module == c.module { resolve_decl(c, decl) }
		return decl_type(c, decl)
	}
	actual := make([]ir.Generic_Arg, len(list))
	types := make([]ir.Type_Id, len(list), context.temp_allocator)
	for arg, i in list {
		types[i] = resolve_type(c, arg)
		if is_poison(c, types[i]) { return c.poison_type }
		actual[i] = types[i]
	}
	return instantiate_struct(c, decl, types, actual)
}

// instantiate_struct builds a generic struct for arguments.
instantiate_struct :: proc(c: ^Checker, decl: ^Decl, types: []ir.Type_Id, args: []ir.Generic_Arg) -> ir.Type_Id {
	for entry in decl.instances {
		if len(entry.args) == len(args) && c.module == decl.env.module {
			same := true
			for arg, i in args { same &&= arg == entry.args[i] }
			if same { return entry.type }
		}
	}
	saved := enter_env(c, decl.env)
	defer leave_env(c, saved)
	data := c.ast.nodes[decl.node].data.(Struct)
	scope_push(c)
	defer scope_pop(c)
	for id, i in ast_list(c.ast, data.generics) {
		generic := c.ast.nodes[id].data.(Generic)
		bound := ir.Bound.Any
		if name, ok := c.ast.nodes[generic.constraint].data.(Type_Name); ok { bound, _ = bound_of_name(name.name) }
		if !matches_bound(c, bound, types[i]) {
			error_at(c, id, "%s does not satisfy the bound of '%s'", type_string(c, types[i]), generic.name)
			return c.poison_type
		}
		scope_add(c, {kind = .Type_Param, name = generic.name, type = types[i], node = id})
	}
	identity := ir.Nominal_Id{decl.env.module.id, decl.id}
	type := build_struct(c, decl.node, data, identity, decl, args, decl.attrs.layout)
	if c.module == decl.env.module { append(&decl.instances, Instance_Entry{args, type}) }
	return type
}

// ---- declarations ----

resolve_decl :: proc(c: ^Checker, decl: ^Decl) {
	if decl.env.module != c.module { return }
	switch decl.state {
	case .Resolved: return
	case .Resolving:
		if decl.kind != .Fn {
			saved := enter_env(c, decl.env)
			error_at(c, decl.node, "'%s' depends on itself", decl.name)
			leave_env(c, saved)
			decl.type = c.poison_type
		}
		return
	case .Unresolved:
	}
	decl.state = .Resolving
	saved := enter_env(c, decl.env)
	defer leave_env(c, saved)
	// A declaration is resolved from the file scope, whoever asked for it.
	switch decl.kind {
	case .Struct, .Feature: resolve_struct_decl(c, decl)
	case .Enum: resolve_enum_decl(c, decl)
	case .Alias:
		alias := c.ast.nodes[decl.node].data.(Alias)
		decl.attrs = parse_attrs(c, decl.info.attrs, .Type)
		decl.type = resolve_type(c, alias.type)
	case .Domain:
		error_at(c, decl.node, "domains are not supported yet")
		decl.type = c.poison_type
	case .Const: resolve_const_decl(c, decl)
	case .Fn: resolve_fn_decl(c, decl)
	}
	decl.state = .Resolved
	if decl.info.exported && decl.kind != .Const && decl.kind != .Fn && decl.type != 0 && !is_poison(c, decl.type) {
		// A generic struct has no type until it gets arguments, so it has nothing to export.
		append(&c.module.exports, ir.Export{ir.name_intern(c.module, decl.name), decl.type, ir.span_add(c.module, ast_span(c.ast, decl.node))})
	}
}

resolve_struct_decl :: proc(c: ^Checker, decl: ^Decl) {
	data := c.ast.nodes[decl.node].data.(Struct)
	decl.attrs = parse_attrs(c, decl.info.attrs, .Struct)
	if decl.kind == .Feature && data.generics.count != 0 { error_at(c, decl.node, "a feature has no generic parameters") }
	scope_push(c)
	defer scope_pop(c)
	for id in ast_list(c.ast, data.generics) {
		generic := c.ast.nodes[id].data.(Generic) or_continue
		bound := ir.Bound.Any
		if name, ok := c.ast.nodes[generic.constraint].data.(Type_Name); ok { bound, _ = bound_of_name(name.name) }
		param := ir.type_intern(c.types, ir.Generic_Param{owner = {c.module.id, decl.id}, index = u32(len(c.scopes[len(c.scopes) - 1].locals)), constraint = bound})
		scope_add(c, {kind = .Type_Param, name = generic.name, type = param, node = id})
	}
	identity := ir.Nominal_Id{c.module.id, decl.id}
	args := make([]ir.Generic_Arg, data.generics.count)
	for local, i in c.scopes[len(c.scopes) - 1].locals { args[i] = local.type }
	decl.type = build_struct(c, decl.node, data, identity, decl, args, decl.attrs.layout)
}

// build_struct resolves the fields of a struct or feature.
build_struct :: proc(c: ^Checker, id: Node_Id, data: Struct, identity: ir.Nominal_Id, decl: ^Decl, args: []ir.Generic_Arg, layout: ir.Layout_Rule) -> ir.Type_Id {
	fields := make([dynamic]ir.Field, context.temp_allocator)
	spaces := make([dynamic]Maybe(ir.Address_Space), context.temp_allocator)
	names := make(map[string]struct{}, context.temp_allocator)
	for field_id in ast_list(c.ast, data.fields) {
		#partial switch field in c.ast.nodes[field_id].data {
		case Field:
			attrs := parse_attrs(c, field.info.attrs, .Field)
			type := resolve_type(c, field.type)
			if attrs.requires != NIL {
				if data.is_feature || field.requires != NIL {
					error_at(c, attrs.requires, "use a single trailing 'requires' clause here")
				} else {
					check_requirement(c, attrs.requires, nil)
				}
			}
			if field.requires != NIL && !data.is_feature {
				requires := check_expr(c, field.requires, {want = c.b32_type})
				if !is_poison(c, requires.type) && !is_bool_type(c, requires.type) && requires.lit != .Bool {
					error_at(c, field.requires, "a 'requires' clause is a boolean")
				}
			}
			if field.name in names { error_at(c, field_id, "duplicate field '%s'", field.name) }
			names[field.name] = {}
			if context_kind, ok := attrs.ctx_kind.?; ok { check_context_field(c, field_id, context_kind, type) }
			append(&fields, ir.Field{name = ir.name_intern(c.module, field.name), type = type, context_kind = attrs.ctx_kind})
			if decl != nil && decl.kind == .Feature { fields[len(fields) - 1].feature = feature_id(c, decl, len(fields) - 1, type, field.name) }
			append(&spaces, binding_space(attrs))
		case Spread:
			spread := resolve_type(c, field.operand)
			if inner, ok := ir.type_get(c.types, spread).(ir.Struct); ok {
				append(&fields, ..inner.fields)
				for _ in inner.fields { append(&spaces, nil) }
			} else if !is_poison(c, spread) {
				error_at(c, field_id, "only a struct can be spread into a struct")
			}
		case:
		}
	}
	for field in fields {
		if !is_poison(c, field.type) && !data_type(c, field.type) { error_at(c, id, "a field cannot have this type") }
	}
	owned := make([]Maybe(ir.Address_Space), len(spaces))
	copy(owned, spaces[:])
	c.r.field_spaces[identity] = owned
	type := ir.type_intern(c.types, ir.Struct {
		identity = identity,
		name = ir.name_intern(c.module, data.name),
		fields = fields[:],
		arguments = args,
		layout = layout,
		feature = fields[0].feature if len(fields) > 0 else 0,
	})
	if type == 0 {
		error_at(c, id, "this struct is not valid")
		return c.poison_type
	}
	return type
}

// binding_space is the memory space a field lives in, from its binding attribute.
binding_space :: proc(attrs: Attrs) -> Maybe(ir.Address_Space) {
	switch {
	case attrs.storage != nil: return ir.Address_Space.Storage
	case attrs.constant != nil: return ir.Address_Space.Constant
	case attrs.immediate != nil: return ir.Address_Space.Immediate
	case attrs.image != nil, attrs.texture != nil, attrs.sampler != nil: return ir.Address_Space.Image
	}
	return nil
}

// field_space finds the memory space of a field of a struct, which may come
// from another module.
field_space :: proc(c: ^Checker, identity: ir.Nominal_Id, index: int) -> (ir.Address_Space, bool) {
	spaces, found := c.r.field_spaces[identity]
	if !found && c.options.registry != nil {
		for _, result in c.options.registry.results {
			if result.module.id == identity.module { spaces, found = result.field_spaces[identity] }
		}
	}
	if !found || index >= len(spaces) { return .Thread, false }
	return spaces[index].?
}

data_type :: proc(c: ^Checker, type: ir.Type_Id) -> bool {
	#partial switch _ in ir.type_get(c.types, type) {
	case ir.Void, ir.Signature, nil: return false
	}
	return true
}

is_bool_type :: proc(c: ^Checker, type: ir.Type_Id) -> bool {
	scalar, lanes, ok := type_shape(c, type)
	return ok && lanes == 0 && ir.scalar_info(scalar).class == .Bool
}

check_context_field :: proc(c: ^Checker, id: Node_Id, kind: ir.Context_Kind, type: ir.Type_Id) {
	info := ir.context_info(kind)
	if is_poison(c, type) { return }
	if type_string(c, type) != info.type_name {
		error_at(c, id, "context '%s' has type %s, found %s", info.name, info.type_name, type_string(c, type))
	}
}

resolve_enum_decl :: proc(c: ^Checker, decl: ^Decl) {
	data := c.ast.nodes[decl.node].data.(Enum)
	decl.attrs = parse_attrs(c, decl.info.attrs, .Type)
	base := c.u32_type
	if data.underlying != NIL {
		base = resolve_type(c, data.underlying)
		scalar, ok := type_scalar(c, base)
		if !ok || ir.scalar_info(scalar).class not_in (bit_set[ir.Scalar_Class]{.Sint, .Uint}) {
			if !is_poison(c, base) { error_at(c, data.underlying, "the type of an enum is an integer") }
			base = c.u32_type
		}
	}
	scalar, _ := type_scalar(c, base)
	low, high := int_range(scalar)
	members := make([dynamic]ir.Enum_Member, context.temp_allocator)
	seen := make(map[string]struct{}, context.temp_allocator)
	next := i128(0)
	for id in ast_list(c.ast, data.enumerators) {
		item := c.ast.nodes[id].data.(Enumerator) or_continue
		value := next
		if item.value != NIL {
			ty := check_expr(c, item.value, {want = base})
			switch {
			case is_poison(c, ty.type):
			case !ty.comptime || ty.val.kind != .Int: error_at(c, item.value, "an enumerator value must be a constant integer")
			case: value = ty.val.i
			}
		}
		if value < low || value > high { error_at(c, id, "enumerator '%s' = %v does not fit %s", item.name, value, ir.scalar_info(scalar).name) }
		if item.name in seen { error_at(c, id, "duplicate enumerator '%s'", item.name) }
		seen[item.name] = {}
		for member in members {
			if member.value == u64(value) && value >= 0 { error_at(c, id, "enumerator '%s' repeats a value", item.name) }
		}
		append(&members, ir.Enum_Member{ir.name_intern(c.module, item.name), u64(value)})
		next = value + 1
	}
	decl.type = ir.type_intern(c.types, ir.Enum{{c.module.id, decl.id}, ir.name_intern(c.module, decl.name), base, members[:]})
	if decl.type == 0 { decl.type = c.poison_type }
}

// Zero is reserved as the nil Spec_Const_Id by the IR, so Bento encodes a
// source [[spec_id(0)]] with this sentinel. link and spirv map it back to
// SpecId 0. User ids stay below the sentinel.
SPEC_ZERO_ID :: ir.Spec_Const_Id(0x8000_0000)

spec_const_id :: proc(source_id: u32) -> ir.Spec_Const_Id {
	if source_id == 0 { return SPEC_ZERO_ID }
	return ir.Spec_Const_Id(source_id)
}

resolve_const_decl :: proc(c: ^Checker, decl: ^Decl) {
	data := c.ast.nodes[decl.node].data.(Const)
	decl.attrs = parse_attrs(c, decl.info.attrs, .Const)
	declared: ir.Type_Id
	if data.type != NIL { declared = resolve_type(c, data.type) }
	ty := check_expr(c, data.value, {want = declared})
	if declared != 0 {
		ty = coerce(c, data.value, ty, declared)
	} else if ty.lit != .None {
		ty = coerce(c, data.value, ty, c.scalar_types[lit_fallback(ty.lit)])
	}
	decl.type, decl.val, decl.comptime = ty.type if ty.type != 0 else c.poison_type, ty.val, ty.comptime
	if !is_poison(c, ty.type) && !ty.comptime {
		error_at(c, data.value, "the value of a constant must be known at compile time")
	}
	if spec_source, is_spec := decl.attrs.spec_id.?; is_spec {
		if spec_source >= u32(SPEC_ZERO_ID) {
			error_at(c, decl.node, "specialization constant id %d is out of range", spec_source)
		}
		_, scalar := ir.type_get(c.types, decl.type).(ir.Scalar)
		if !scalar && !is_poison(c, decl.type) {
			error_at(c, data.type if data.type != NIL else decl.node, "a specialization constant must have a scalar type")
		}
		#partial switch ty.val.kind {
		case .Int, .Float, .Bool:
		case:
			if !is_poison(c, ty.type) {
				error_at(c, data.value, "the default of a specialization constant must be a known scalar")
			}
		}
		if !is_poison(c, decl.type) {
			module := c.module
			initializer := const_id(c, ty.val, decl.type)
			spec := spec_const_id(spec_source)
			global := ir.global_add(module, {
				name = ir.name_intern(module, decl.name),
				type = decl.type,
				binding = ir.Spec_Const_Binding{spec},
				initializer = initializer,
				span = ir.span_add(module, ast_span(c.ast, decl.node)),
			})
			if decl.info.exported {
				append(&module.exports, ir.Export{ir.name_intern(module, decl.name), global, ir.span_add(module, ast_span(c.ast, decl.node))})
			}
			decl.val = {kind = .Spec, spec = spec}
			decl.comptime = true
		}
		return
	}
	if ty.comptime && !is_poison(c, decl.type) {
		module := c.module
		initializer := const_id(c, ty.val, decl.type)
		global := ir.global_add(module, {
			name = ir.name_intern(module, decl.name),
			type = decl.type,
			initializer = initializer,
			span = ir.span_add(module, ast_span(c.ast, decl.node)),
		})
		if decl.info.exported {
			append(&module.exports, ir.Export{ir.name_intern(module, decl.name), global, ir.span_add(module, ast_span(c.ast, decl.node))})
		}
	}
}

// feature_id returns the IR feature of a field of a feature struct, creating
// it in this module the first time it is used.
feature_id :: proc(c: ^Checker, decl: ^Decl, field: int, type: ir.Type_Id, field_name: string) -> ir.Feature_Id {
	key := Feature_Key{decl.env, decl.id, field}
	if id, ok := c.features[key]; ok { return id }
	qualified := strings.concatenate({decl.env.name, "::", decl.name, ".", field_name}, context.temp_allocator)
	id := ir.feature_add(c.module, {name = ir.name_intern(c.module, qualified), type = type})
	c.features[key] = id
	return id
}

check_feature_requirements :: proc(c: ^Checker, decl: ^Decl) {
	data := c.ast.nodes[decl.node].data.(Struct)
	structure, ok := ir.type_get(c.types, decl.type).(ir.Struct)
	if !ok { return }
	scope_push(c)
	defer scope_pop(c)
	for node in ast_list(c.ast, data.fields) {
		field := c.ast.nodes[node].data.(Field) or_continue
		if field.requires == NIL { continue }
		if len(c.scopes[len(c.scopes) - 1].locals) == 0 {
			for member in structure.fields {
				if member.feature == 0 { continue }
				scope_add(c, {
					kind = .Var, name = ir.name_get(c.module, member.name), type = member.type,
					comptime = true, known = true, val = feature_value(c, member.feature), uniformity = .Const,
				})
			}
		}
		for member in structure.fields {
			if ir.name_get(c.module, member.name) != field.name { continue }
			check_requirement(c, field.requires, member.feature)
			break
		}
	}
}

check_requirement :: proc(c: ^Checker, id: Node_Id, target: ir.Requirement_Target) {
	inputs: Requirement_Inputs
	c.requirement = &inputs
	condition := check_expr(c, id, {want = c.b32_type})
	c.requirement = nil
	if is_poison(c, condition.type) { return }
	if !is_bool_type(c, condition.type) {
		error_at(c, id, "a 'requires' clause must be a single boolean")
		return
	}
	if inputs.parameter && !inputs.feature && !inputs.spec && condition.comptime { return }
	if !condition.comptime || inputs.spec || inputs.parameter || (condition.val.kind != .Sym && condition.val.kind != .Bool) {
		error_at(c, id, "a 'requires' clause must be a constant boolean expression over features")
		return
	}
	node := c.ast.nodes[id]
	requirement := ir.Requirement{
		target = target,
		condition = const_id(c, condition.val, condition.type),
		clause = ir.name_intern(c.module, c.ast.source[node.start:node.end]),
		span = ir.span_add(c.module, ast_span(c.ast, id)),
	}
	if target == nil {
		c.r.field_requirements[id] = requirement
	} else {
		append(&c.module.requirements, requirement)
	}
}

// ---- functions ----

resolve_fn_decl :: proc(c: ^Checker, decl: ^Decl) {
	data := c.ast.nodes[decl.node].data.(Fn)
	entry := false
	for id in ast_list(c.ast, decl.info.attrs) {
		if attr, ok := c.ast.nodes[id].data.(Attr); ok && attr.name == "stage" { entry = true }
	}
	decl.attrs = parse_attrs(c, decl.info.attrs, .Fn, entry)
	if entry { append(&c.entries, decl) }
	_, has_opcode := decl.attrs.opcode.?
	if (has_opcode || decl.attrs.intrinsic != .None) && data.body != NIL {
		error_at(c, decl.node, "a function with an opcode or intrinsic has no body")
	}
	if data.body == NIL && !has_opcode && decl.attrs.intrinsic == .None {
		error_at(c, decl.node, "'%s' has no body", decl.name)
	}
	if decl.attrs.stage != nil {
		if _, ok := decl.attrs.stage.?; ok && decl.attrs.stage == ir.Stage.Compute && decl.attrs.size_count == 0 {
			error_at(c, decl.node, "a compute entry point needs a 'workgroup_size'")
		}
		if data.generics.count != 0 { error_at(c, decl.node, "an entry point cannot be generic") }
		if data.ret != NIL { error_at(c, data.ret, "an entry point returns nothing") }
	}
	generics := collect_generics(c, data)
	scope_push(c)
	defer scope_pop(c)
	generic_types := make([dynamic]ir.Type_Id, context.temp_allocator)
	names := make(map[string]struct{}, context.temp_allocator)
	for g, i in generics {
		if g.name in names { error_at(c, g.node, "duplicate generic parameter '%s'", g.name) }
		names[g.name] = {}
		local := generic_local(g)
		switch g.kind {
		case .Type:
			local.type = ir.type_intern(c.types, ir.Generic_Param{owner = {c.module.id, decl.id}, index = u32(i), constraint = g.bound})
		case .Space:
			local.type = ir.type_intern(c.types, ir.Generic_Param{owner = {c.module.id, decl.id}, index = u32(i), constraint = g.bound})
			local.known = false
		case .Const:
			// An array count that names this generic is the same type as the generic of the signature.
			local.type = g.type
			local.sym = ir.type_intern(c.types, ir.Generic_Param{owner = {c.module.id, decl.id}, index = u32(i), constraint = g.type})
		}
		scope_add(c, local)
		// Const generics are constrained by the type of their value.
		constraint: union {ir.Bound, ir.Type_Id} = g.bound
		if g.kind == .Const { constraint = g.type }
		append(&generic_types, ir.type_intern(c.types, ir.Generic_Param{owner = {c.module.id, decl.id}, index = u32(i), constraint = constraint}))
	}
	params := make([dynamic]ir.Type_Id, context.temp_allocator)
	const_params: bit_set[0 ..< ir.MAX_CONST_PARAMS; u32]
	kept_count: u32 = 0
	for id in ast_list(c.ast, data.params) {
		param := c.ast.nodes[id].data.(Param) or_continue
		if param.name != "" {
			if param.name in names { error_at(c, id, "duplicate parameter '%s'", param.name) }
			names[param.name] = {}
		}
		type := resolve_signature_type(c, param.type)
		if !is_poison(c, type) && !data_type(c, type) { error_at(c, id, "a parameter cannot have this type") }
		is_bindings := !entry && is_bindings_struct(c, type)
		if param.is_const && len(params) < ir.MAX_CONST_PARAMS { const_params += {len(params)} }
		append(&params, type)
		if !is_bindings {
			kept_count += 1
			if param.is_const && param.name != "" {
				scope_add(c, {kind = .Const_Param, name = param.name, type = type, node = id, comptime = true, position = kept_count})
			}
		}
	}
	contexts := make([dynamic]ir.Context_Param, context.temp_allocator)
	for id in ast_list(c.ast, data.with) {
		with := c.ast.nodes[id].data.(With_Param) or_continue
		type := resolve_type(c, with.type)
		if _, is_struct := ir.type_get(c.types, type).(ir.Struct); !is_struct && !is_poison(c, type) {
			error_at(c, id, "a context is a struct")
		}
		collect_contexts(c, type, &contexts)
	}
	result, second := c.void_type, ir.Type_Id(0)
	if data.ret != NIL {
		if tuple, ok := c.ast.nodes[data.ret].data.(Type_Tuple); ok {
			elems := ast_list(c.ast, tuple.elems)
			if len(elems) > 2 { error_at(c, data.ret, "a function returns at most two values") }
			for elem in elems { resolve_signature_type(c, elem) }
			result = resolve_signature_type(c, elems[0])
			if len(elems) > 1 { second = resolve_signature_type(c, elems[1]) }
		} else {
			result = resolve_signature_type(c, data.ret)
		}
	}
	signature := ir.type_intern(c.types, ir.Signature {
		params = params[:],
		contexts = contexts[:],
		result = result,
		second = second,
		const_params = const_params,
		generics = generic_types[:],
		compile_time = data.is_const,
	})
	name := ir.name_intern(c.module, decl.name)
	decl.func = ir.function_add(c.module, name, signature, .Template)
	function := ir.function_get(c.module, decl.func)
	function.span = ir.span_add(c.module, ast_span(c.ast, decl.node))
	if op, ok := decl.attrs.opcode.?; ok {
		function.definition, function.primitive = .Primitive, op
	} else if decl.attrs.intrinsic != .None {
		function.definition, function.intrinsic = .Primitive, decl.attrs.intrinsic
	} else {
		function.definition = .Body
	}
	if decl.info.exported {
		append(&c.module.exports, ir.Export{name, decl.func, function.span})
	}
	if stage, ok := decl.attrs.stage.?; ok {
		entry_point := ir.Entry_Point{function = decl.func, export_name = name, stage = stage, span = function.span}
		for dimension, i in decl.attrs.size { entry_point.workgroup_size[i] = dimension }
		entry_point.workgroup_limit = decl.attrs.limit
		append(&c.module.entry_points, entry_point)
	}
}

// resolve_signature_type resolves a type of a signature. A generic lane
// count or memory space gives a Generic_Vector, Generic_Matrix or Generic_Ref.
// Shapes the IR cannot hold resolve to poison without an error.
resolve_signature_type :: proc(c: ^Checker, id: Node_Id) -> ir.Type_Id {
	quiet(c)
	c.signature_shapes = true
	type := resolve_type(c, id)
	c.signature_shapes = false
	unquiet(c)
	if is_poison(c, type) {
		// Resolve again to report a real mistake. A generic shape stays quiet.
		if !mentions_generic_shape(c, id) { resolve_type(c, id) }
	}
	return type
}

mentions_generic_shape :: proc(c: ^Checker, id: Node_Id) -> bool {
	#partial switch data in c.ast.nodes[id].data {
	case Type_Bracket:
		if _, is_generic := c.ast.nodes[data.count].data.(Generic); is_generic && data.kind != .Array { return true }
		if const_generic_in(c, data.count) != nil && data.kind != .Array { return true }
		if _, is_placeholder := c.ast.nodes[data.count].data.(Placeholder); is_placeholder && data.kind != .Array { return true }
		return mentions_generic_shape(c, data.elem)
	case Type_Ref: return mentions_generic_shape(c, data.target)
	case Type_Space: return mentions_generic_shape(c, data.target)
	case Type_Name:
		for arg in ast_list(c.ast, data.args) {
			if mentions_generic_shape(c, arg) { return true }
		}
	}
	return false
}

// collect_contexts lists the context kinds a `with` struct provides.
collect_contexts :: proc(c: ^Checker, type: ir.Type_Id, list: ^[dynamic]ir.Context_Param) {
	data, ok := ir.type_get(c.types, type).(ir.Struct)
	if !ok { return }
	for field in data.fields {
		if kind, has := field.context_kind.?; has {
			append(list, ir.Context_Param{kind, field.type})
		} else {
			collect_contexts(c, field.type, list)
		}
	}
}

// validate_entries checks the entry points of the module. Two entry points can
// use the same immediate range, which only collides inside one of them.
validate_entries :: proc(c: ^Checker) {
	for decl in c.entries {
		saved := enter_env(c, decl.env)
		defer leave_env(c, saved)
		data := c.ast.nodes[decl.node].data.(Fn)
		for id in ast_list(c.ast, data.params) {
			param := c.ast.nodes[id].data.(Param) or_continue
			resolved := resolve_type(c, param.type)
			bound, ok := ir.type_get(c.types, resolved).(ir.Struct)
			if !ok {
				if !is_poison(c, resolved) { error_at(c, id, "an entry point takes a struct of bindings") }
				continue
			}
			validate_bindings(c, bound)
		}
	}
}

Binding_Use :: struct {
	kind: string,
	slot: u32,
}

// is_bindings_struct reports whether a struct type declares resource binding
// attributes (storage, constant, or immediate) on any of its fields.
is_bindings_struct :: proc(c: ^Checker, type: ir.Type_Id) -> bool {
	structure, ok := ir.type_get(c.types, type).(ir.Struct)
	if !ok { return false }
	spaces, has := c.r.field_spaces[structure.identity]
	if !has { return false }
	for space in spaces {
		if space != nil { return true }
	}
	return false
}

validate_bindings :: proc(c: ^Checker, bound: ir.Struct) {
	node := NIL
	for decl in c.env.decls {
		if decl.kind != .Struct || decl.type == 0 { continue }
		if info, ok := ir.type_get(c.types, decl.type).(ir.Struct); ok && info.identity == bound.identity { node = decl.node }
	}
	if node == NIL { return }
	data := c.ast.nodes[node].data.(Struct)
	used := make(map[Binding_Use]Node_Id, context.temp_allocator)
	Range_Use :: struct {
		start, end: u64,
	}
	ranges := make([dynamic]Range_Use, context.temp_allocator)
	for field_id in ast_list(c.ast, data.fields) {
		field := c.ast.nodes[field_id].data.(Field) or_continue
		quiet(c)
		attrs := parse_attrs(c, field.info.attrs, .Field)
		unquiet(c)
		slots := [?]struct {
			name: string,
			slot: Maybe(u32),
		}{{"storage", attrs.storage}, {"constant", attrs.constant}, {"image", attrs.image}, {"texture", attrs.texture}, {"sampler", attrs.sampler}}
		for item in slots {
			slot, has := item.slot.?
			if !has { continue }
			key := Binding_Use{item.name, slot}
			if _, taken := used[key]; taken {
				error_at(c, field_id, "binding %s(%d) is used twice in '%s'", item.name, slot, data.name)
			}
			used[key] = field_id
		}
		if offset, has := attrs.immediate.?; has {
			quiet(c)
			type := resolve_type(c, field.type)
			unquiet(c)
			layout, err := ir.type_layout(c.types, type, .Std430)
			if err != .None { continue }
			for other in ranges {
				if u64(offset) < other.end && other.start < u64(offset) + layout.size {
					error_at(c, field_id, "immediate range overlaps another field of '%s'", data.name)
				}
			}
			append(&ranges, Range_Use{u64(offset), u64(offset) + layout.size})
		}
	}
}
