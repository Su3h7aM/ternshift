package bento

import "../ir"
import "core:fmt"
import "core:strings"

// Ty is what checking an expression produces. An untyped literal has a lit kind
// and the type its fallback gives, until a typed use fixes it.
Ty :: struct {
	type, second: ir.Type_Id, // second is the second result of a pair
	lit: Lit_Kind,
	bitwise: bool, // an untyped literal from `~`, whose bit pattern also fits an unsigned type
	comptime: bool, // the value is known when the shader is specialized
	val: Const_Val,
	place: bool, // a variable or a part of one
	space: ir.Address_Space,
	access: ir.Access_Mode,
	read_only: bool, // a swizzle that repeats a component can only be read
	local: ^Local,
	uniformity: ir.Uniformity,
}

Arg :: struct {
	node: Node_Id,
	ty: Ty,
	open: bool, // a `_` placeholder
	selector: string, // a `.Name` argument, which takes its enum from the parameter
}

lit_fallback :: proc(kind: Lit_Kind) -> ir.Scalar {
	switch kind {
	case .Float: return .F32
	case .Bool: return .B32
	case .Int, .None: return .I32
	}
	return .I32
}

// ---- type queries ----

type_scalar :: proc(c: ^Checker, type: ir.Type_Id) -> (ir.Scalar, bool) {
	scalar, ok := ir.type_get(c.types, type).(ir.Scalar)
	return scalar, ok
}

// type_shape returns the scalar of a scalar or vector type and its lane count,
// which is zero for a scalar.
type_shape :: proc(c: ^Checker, type: ir.Type_Id) -> (scalar: ir.Scalar, lanes: int, ok: bool) {
	#partial switch data in ir.type_get(c.types, type) {
	case ir.Scalar: return data, 0, true
	case ir.Vector:
		scalar, ok = type_scalar(c, data.element)
		return scalar, int(data.lanes), ok
	}
	return
}

is_poison :: proc(c: ^Checker, type: ir.Type_Id) -> bool {
	_, ok := ir.type_get(c.types, type).(ir.Poison)
	return ok
}

// peel_ref returns the target of a reference type, or the type itself.
peel_ref :: proc(c: ^Checker, type: ir.Type_Id) -> ir.Type_Id {
	if ref, ok := ir.type_get(c.types, type).(ir.Ref); ok { return ref.target }
	return type
}

bound_of_name :: proc(name: string) -> (ir.Bound, bool) {
	names := ir.BOUND_NAMES
	for text, bound in names {
		if text == name { return bound, true }
	}
	return {}, false
}

class_matches :: proc(bound: ir.Bound, class: ir.Scalar_Class) -> bool {
	#partial switch bound {
	case .Any: return true
	case .Numeric, .Numeric_Like, .Numeric_Vector: return class != .Bool
	case .Integral, .Integral_Like, .Integral_Vector: return class == .Sint || class == .Uint
	case .Signed, .Signed_Like, .Signed_Vector: return class == .Sint
	case .Unsigned, .Unsigned_Like, .Unsigned_Vector: return class == .Uint
	case .Floating, .Floating_Like, .Floating_Vector: return class == .Float
	case .Boolean, .Boolean_Like, .Boolean_Vector: return class == .Bool
	}
	return false
}

// matches_bound reports whether a type satisfies the bound of a generic type
// parameter. The plain bounds take scalars, the `Like` bounds also take
// vectors of them.
matches_bound :: proc(c: ^Checker, bound: ir.Bound, type: ir.Type_Id) -> bool {
	if bound == .Any {
		#partial switch _ in ir.type_get(c.types, type) {
		case ir.Void, nil, ir.Signature: return false
		}
		return true
	}
	if param, ok := ir.type_get(c.types, type).(ir.Generic_Param); ok {
		declared, is_bound := param.constraint.(ir.Bound)
		return is_bound && (declared == bound || bound == .Any)
	}
	scalar, lanes, ok := type_shape(c, type)
	if !ok { return false }
	class := ir.scalar_info(scalar).class
	#partial switch bound {
	case .Numeric, .Integral, .Signed, .Unsigned, .Floating, .Boolean:
		return lanes == 0 && class_matches(bound, class)
	case .Numeric_Like, .Integral_Like, .Signed_Like, .Unsigned_Like, .Floating_Like, .Boolean_Like:
		return class_matches(bound, class)
	case .Numeric_Vector, .Integral_Vector, .Signed_Vector, .Unsigned_Vector, .Floating_Vector, .Boolean_Vector:
		return lanes != 0 && class_matches(bound, class)
	}
	return false
}

space_matches_bound :: proc(bound: ir.Bound, space: ir.Address_Space) -> bool {
	#partial switch bound {
	case .Atomic: return space == .Storage || space == .Workgroup || space == .Image
	case .Writable: return space != .Constant && space != .Immediate && space != .Uniform
	case .Readable, .Any: return true
	}
	return false
}

space_names := [ir.Address_Space]string {
	.Thread = "thread", .Workgroup = "workgroup", .Storage = "storage", .Constant = "constant",
	.Image = "image", .Immediate = "immediate", .Uniform = "uniform", .Function = "function",
}

space_from_name :: proc(name: string) -> (ir.Address_Space, bool) {
	for text, space in space_names {
		if text == name { return space, true }
	}
	return {}, false
}

space_access :: proc(space: ir.Address_Space) -> ir.Access_Mode {
	#partial switch space {
	case .Constant, .Immediate, .Uniform: return .Read
	}
	return .Read_Write
}

// type_string formats a type the way the source writes it.
type_string :: proc(c: ^Checker, type: ir.Type_Id) -> string {
	names := ir.BOUND_NAMES
	switch data in ir.type_get(c.types, type) {
	case ir.Scalar: return ir.scalar_info(data).name
	case ir.Vector:
		return fmt.tprintf("%sx%d", type_string(c, data.element), data.lanes)
	case ir.Matrix: return fmt.tprintf("[matrix; %d][vector; %d]%s", data.columns, data.rows, type_string(c, data.element))
	case ir.Array:
		switch count in data.count {
		case u64: return fmt.tprintf("[array; %d]%s", count, type_string(c, data.element))
		case ir.Type_Id: return fmt.tprintf("[array; const %s]%s", type_string(c, count), type_string(c, data.element))
		case ir.Expr_Id: return fmt.tprintf("[array; ?]%s", type_string(c, data.element))
		case ir.Runtime_Count: return fmt.tprintf("[array; _]%s", type_string(c, data.element))
		}
		return "[array]"
	case ir.Ref: return fmt.tprintf("&%s %s", space_names[data.space], type_string(c, data.target))
	case ir.Resource: return "resource"
	case ir.Struct: return ir.name_get(c.module, data.name) if data.name != 0 else "struct"
	case ir.Enum: return ir.name_get(c.module, data.name)
	case ir.Domain: return ir.name_get(c.module, data.name)
	case ir.Generic_Param:
		if data.constraint != nil { if bound, ok := data.constraint.(ir.Bound); ok { return names[bound] } }
		return "const"
	case ir.Generic_Vector: return fmt.tprintf("[vector; const %s]%s", type_string(c, data.lanes), type_string(c, data.element))
	case ir.Generic_Matrix:
		return fmt.tprintf("[matrix; %s][vector; %s]%s", count_string(c, data.columns), count_string(c, data.rows), type_string(c, data.element))
	case ir.Generic_Ref: return fmt.tprintf("&%s %s", type_string(c, data.space), type_string(c, data.target))
	case ir.Void: return "()"
	case ir.Poison: return "<error>"
	case ir.Signature: return "fn"
	case nil: return "<none>"
	}
	return "?"
}

count_string :: proc(c: ^Checker, count: ir.Generic_Count) -> string {
	switch value in count {
	case u8: return fmt.tprintf("%d", value)
	case ir.Type_Id: return fmt.tprintf("const %s", type_string(c, value))
	}
	return "?"
}

// ---- literals ----

// lit_fits reports whether an untyped literal can become a type.
lit_fits :: proc(c: ^Checker, ty: Ty, target: ir.Type_Id) -> (fits, in_range: bool) {
	scalar, lanes, ok := type_shape(c, target)
	if !ok || lanes != 0 {
		return false, true
	}
	info := ir.scalar_info(scalar)
	switch ty.lit {
	case .Int:
		if info.class == .Bool { return false, true }
		if info.class == .Float || ty.val.kind != .Int { return true, true }
		low, high := int_range(scalar)
		if ty.bitwise { low = -(i128(1) << (info.bits - 1)); high = (i128(1) << info.bits) - 1 }
		return true, ty.val.i >= low && ty.val.i <= high
	case .Float: return info.class == .Float, true
	case .Bool: return info.class == .Bool, true
	case .None: return true, true
	}
	return false, true
}

// ---- generic deduction ----

generic_local :: proc(g: Generic_Spec) -> Local {
	switch g.kind {
	case .Type: return {kind = .Type_Param, name = g.name, node = g.node}
	case .Const: return {kind = .Const_Param, name = g.name, type = g.type, node = g.node, comptime = true}
	case .Space: return {kind = .Space_Param, name = g.name, node = g.node}
	}
	return {}
}

// collect_generics lists the generics of a function: the declared ones, then the
// `const N` in the types of its parameters.
collect_generics :: proc(c: ^Checker, fn: Fn) -> []Generic_Spec {
	list := make([dynamic]Generic_Spec, context.temp_allocator)
	for id in ast_list(c.ast, fn.generics) {
		generic := c.ast.nodes[id].data.(Generic) or_continue
		item := Generic_Spec{name = generic.name, node = id, type = c.u32_type}
		if type_name, ok := c.ast.nodes[generic.constraint].data.(Type_Name); ok {
			if bound, is_bound := bound_of_name(type_name.name); is_bound {
				item.bound = bound
				item.kind = .Space if bound == .Atomic || bound == .Readable || bound == .Writable else .Type
			} else {
				item.kind = .Const
				quiet(c)
				item.type = resolve_type(c, generic.constraint)
				unquiet(c)
			}
		} else if generic.constraint == NIL {
			item.kind = .Type
		}
		append(&list, item)
	}
	for id in ast_list(c.ast, fn.params) {
		if param, ok := c.ast.nodes[id].data.(Param); ok { scan_implicit(c, param.type, &list) }
	}
	return list[:]
}

scan_implicit :: proc(c: ^Checker, id: Node_Id, list: ^[dynamic]Generic_Spec) {
	#partial switch data in c.ast.nodes[id].data {
	case Type_Bracket:
		if generic, ok := c.ast.nodes[data.count].data.(Generic); ok {
			append(list, Generic_Spec{name = generic.name, kind = .Const, type = c.u32_type, node = data.count})
		}
		scan_implicit(c, data.elem, list)
	case Type_Ref: scan_implicit(c, data.target, list)
	case Type_Space: scan_implicit(c, data.target, list)
	}
}

// Candidate is one overload tried against a call.
Candidate :: struct {
	decl: ^Decl,
	ok: bool,
	cost: int,
	reason: string,
	params: []ir.Type_Id,
	ret: ir.Type_Id,
	second: ir.Type_Id,
	generic_args: []ir.Generic_Arg,
	const_params: []bool,
}

OVERLOAD_GENERIC_COST :: max(int) / 2

// try_candidate fits the arguments of a call to one overload. It deduces the
// generics transactionally: nothing outlives a failed attempt.
try_candidate :: proc(c: ^Checker, decl: ^Decl, args: []Arg, explicit: []ir.Type_Id) -> (cand: Candidate) {
	cand.decl = decl
	if decl.env.ast == nil {
		return try_ir_candidate(c, decl, args)
	}
	saved := enter_env(c, decl.env)
	defer leave_env(c, saved)
	quiet(c)
	defer unquiet(c)
	fn := c.ast.nodes[decl.node].data.(Fn)
	generics := collect_generics(c, fn)
	scope_push(c)
	defer scope_pop(c)
	locals := make([]^Local, len(generics), context.temp_allocator)
	for g, i in generics { locals[i] = scope_add(c, generic_local(g)) }
	params := ast_list(c.ast, fn.params)
	if len(params) != len(args) {
		cand.reason = fmt.tprintf("expected %d arguments, found %d", len(params), len(args))
		return
	}
	if len(explicit) > len(generics) {
		cand.reason = "too many generic arguments"
		return
	}
	for type, i in explicit {
		if !bind_generic(c, locals[i], generics[i], type) {
			cand.reason = fmt.tprintf("generic argument %s does not satisfy '%s'", type_string(c, type), generics[i].name)
			return
		}
	}
	param_types := make([]ir.Type_Id, len(params))
	cand.const_params = make([]bool, len(params))
	for id, i in params {
		param, is_param := c.ast.nodes[id].data.(Param)
		if !is_param {
			cand.reason = "invalid parameter declaration"
			return
		}
		cand.const_params[i] = param.is_const
		if args[i].open || args[i].selector != "" { continue }
		ty := args[i].ty
		if is_poison(c, ty.type) || ty.lit != .None { continue }
		if !unify(c, param.type, ty.type) {
			cand.reason = fmt.tprintf("argument %d is %s, which does not fit '%s'", i + 1, type_string(c, ty.type), param.name)
			return
		}
	}
	for id, i in params {
		param, is_param := c.ast.nodes[id].data.(Param)
		if !is_param {
			cand.reason = "invalid parameter declaration"
			return
		}
		ty := args[i].ty
		if selector := args[i].selector; selector != "" {
			enum_type, is_enum := ir.type_get(c.types, resolve_type(c, param.type)).(ir.Enum)
			found := false
			if is_enum {
				for member in enum_type.members { found ||= ir.name_get(c.module, member.name) == selector }
			}
			if !found {
				cand.reason = fmt.tprintf("argument %d: '.%s' is not an enumerator of the parameter", i + 1, selector)
				return
			}
			continue
		}
		if args[i].open || ty.lit == .None { continue }
		if name, ok := c.ast.nodes[param.type].data.(Type_Name); ok {
			if local, found := open_type_param(c, name.name); found {
				fallback := c.scalar_types[lit_fallback(ty.lit)]
				if !bind_generic(c, local, Generic_Spec{kind = .Type, bound = generic_bound(generics, name.name)}, fallback) {
					cand.reason = fmt.tprintf("argument %d does not fit '%s'", i + 1, param.name)
					return
				}
				continue
			}
		}
		target := resolve_type(c, param.type)
		fits, in_range := lit_fits(c, ty, target)
		if is_poison(c, target) || !fits || !in_range {
			cand.reason = fmt.tprintf("argument %d does not fit '%s'", i + 1, param.name)
			return
		}
	}
	cand.generic_args = make([]ir.Generic_Arg, len(generics))
	for local, i in locals {
		switch local.kind {
		case .Space_Param:
			if !local.known {
				cand.reason = fmt.tprintf("cannot infer '%s'", local.name)
				return
			}
		case .Type_Param:
			if local.type == 0 {
				cand.reason = fmt.tprintf("cannot infer '%s'", local.name)
				return
			}
			cand.generic_args[i] = local.type
		case .Const_Param:
			if !local.known {
				cand.reason = fmt.tprintf("cannot infer '%s'", local.name)
				return
			}
			cand.generic_args[i] = const_id(c, local.val, local.type)
		case .Var, .Context:
		}
	}
	cand.params = make([]ir.Type_Id, len(params))
	for id, i in params {
		param, is_param := c.ast.nodes[id].data.(Param)
		if !is_param {
			cand.reason = "invalid parameter declaration"
			return
		}
		cand.params[i] = resolve_type(c, param.type)
		param_types[i] = cand.params[i]
	}
	// `requires` reads the const parameters, whose values are the arguments.
	for id, i in params {
		param, is_param := c.ast.nodes[id].data.(Param)
		if !is_param {
			cand.reason = "invalid parameter declaration"
			return
		}
		if !param.is_const || param.name == "" { continue }
		local := Local{kind = .Const_Param, name = param.name, type = cand.params[i], node = id, comptime = true, uniformity = .Const, position = u32(i) + 1}
		if !args[i].open && args[i].ty.comptime && args[i].selector == "" {
			value := coerce_quiet(c, args[i].ty, cand.params[i])
			local.known, local.val = value.kind != .None, value
		}
		scope_add(c, local)
	}
	if fn.requires != NIL {
		check := check_expr(c, fn.requires, {want = c.b32_type})
		if check.comptime && check.val.kind == .Bool && check.val.i == 0 {
			cand.reason = "the 'requires' clause does not hold"
			return
		}
	}
	if fn.ret != NIL {
		if tuple, ok := c.ast.nodes[fn.ret].data.(Type_Tuple); ok {
			elems := ast_list(c.ast, tuple.elems)
			if len(elems) > 2 {
				cand.reason = "results are limited to two values"
				return
			}
			cand.ret = resolve_type(c, elems[0])
			cand.second = resolve_type(c, elems[1]) if len(elems) > 1 else 0
		} else {
			cand.ret = resolve_type(c, fn.ret)
		}
		if is_poison(c, cand.ret) {
			cand.reason = "the result type cannot be resolved"
			return
		}
	}
	cand.ok = true
	if len(generics) != 0 { cand.cost = OVERLOAD_GENERIC_COST }
	// A literal that does not land on its fallback type costs one, and an
	// integer literal that is not an i32 or f32 costs one more.
	for arg, i in args {
		if arg.open || arg.ty.lit == .None { continue }
		param := param_types[i]
		if param != c.scalar_types[lit_fallback(arg.ty.lit)] { cand.cost += 1 }
		if arg.ty.lit == .Int && param != c.scalar_types[.F32] && param != c.scalar_types[.I32] { cand.cost += 1 }
	}
	return
}

generic_bound :: proc(generics: []Generic_Spec, name: string) -> ir.Bound {
	for g in generics {
		if g.name == name { return g.bound }
	}
	return .Any
}

// open_type_param finds a type generic of the candidate that has no type yet.
open_type_param :: proc(c: ^Checker, name: string) -> (^Local, bool) {
	entity := lookup(c, name)
	if entity.kind == .Local && entity.local.kind == .Type_Param && entity.local.type == 0 { return entity.local, true }
	return nil, false
}

// bind_generic gives a generic its type, after checking the bound.
bind_generic :: proc(c: ^Checker, local: ^Local, generic: Generic_Spec, type: ir.Type_Id) -> bool {
	switch local.kind {
	case .Type_Param:
		if local.type != 0 { return local.type == type }
		if !matches_bound(c, generic.bound, type) { return false }
		local.type = type
	case .Const_Param, .Space_Param, .Var, .Context: return false
	}
	return true
}

bind_const :: proc(local: ^Local, value: Const_Val) -> bool {
	if local.known { return const_equal(local.val, value) }
	local.val, local.known = value, true
	return true
}

// unify matches a type written in a signature against an actual type and binds
// the generics it names. It reports nothing.
unify :: proc(c: ^Checker, pattern: Node_Id, actual: ir.Type_Id) -> bool {
	switch data in c.ast.nodes[pattern].data {
	case Type_Name:
		if entity := lookup(c, data.name); entity.kind == .Local && entity.local.kind == .Type_Param {
			local := entity.local
			if local.type != 0 { return local.type == actual }
			bound := ir.Bound.Any
			if generic, ok := c.ast.nodes[local.node].data.(Generic); ok {
				if constraint, is_name := c.ast.nodes[generic.constraint].data.(Type_Name); is_name {
					bound, _ = bound_of_name(constraint.name)
				}
			}
			return bind_generic(c, local, Generic_Spec{kind = .Type, bound = bound}, actual)
		}
		return resolve_type(c, pattern) == actual
	case Type_Bracket: return unify_bracket(c, data, pattern, actual)
	case Type_Ref:
		ref, ok := ir.type_get(c.types, actual).(ir.Ref)
		if !ok { return false }
		space, is_space := c.ast.nodes[data.target].data.(Type_Space)
		if !is_space { return false }
		if !unify_space(c, space.space, ref.space) { return false }
		return unify(c, space.target, ref.target)
	case Type_Space:
		return unify(c, data.target, actual)
	case Binary, Ident, Literal, Selector, Unary, Poison, Root, Module, Import, Using, Fn, Param, With_Param, Generic,
	     Struct, Field, Enum, Enumerator, Domain, Alias, Const, Attributed, Attr, Binding, Pattern, Bit_Field, Let, Block,
	     If, For, For_In, Const_If, Const_For, Return, Jump, Assign, Expr_Stmt, Ref, Deref, Range, Conditional, Cast, Spread,
	     Key_Value, Call, Instance, Placeholder, Index, Field_Expr, Compound, Pack, Type_Tuple, Type_Function:
		return resolve_type(c, pattern) == actual
	}
	return false
}

unify_space :: proc(c: ^Checker, name: string, space: ir.Address_Space) -> bool {
	if fixed, ok := space_from_name(name); ok { return fixed == space }
	entity := lookup(c, name)
	if entity.kind != .Local || entity.local.kind != .Space_Param { return false }
	local := entity.local
	if local.known { return local.space == space }
	bound := ir.Bound.Atomic
	if generic, ok := c.ast.nodes[local.node].data.(Generic); ok {
		if constraint, is_name := c.ast.nodes[generic.constraint].data.(Type_Name); is_name {
			bound, _ = bound_of_name(constraint.name)
		}
	}
	if !space_matches_bound(bound, space) { return false }
	local.space, local.known = space, true
	return true
}

// unify_count matches the count of a bracket type: a `const N`, a `_`, or an
// expression with a known value. A count of the caller that is itself a
// generic matches a `const N` and nothing else.
unify_count :: proc(c: ^Checker, count: Node_Id, actual: ir.Array_Count) -> bool {
	#partial switch data in c.ast.nodes[count].data {
	case Generic:
		entity := lookup(c, data.name)
		if entity.kind != .Local || entity.local.kind != .Const_Param { return false }
		local := entity.local
		switch value in actual {
		case u64: return bind_const(local, const_int(i128(value)))
		case ir.Type_Id:
			if local.known { return local.sym == value }
			local.known, local.sym = true, value
			return true
		case ir.Expr_Id, ir.Runtime_Count: return false
		}
		return false
	case Placeholder: return true
	}
	known, is_known := actual.(u64)
	if !is_known { return false }
	ty := check_expr(c, count, {want = c.u32_type})
	return ty.comptime && ty.val.kind == .Int && ty.val.i == i128(known)
}

unify_bracket :: proc(c: ^Checker, data: Type_Bracket, pattern: Node_Id, actual: ir.Type_Id) -> bool {
	switch data.kind {
	case .Array:
		array, ok := ir.type_get(c.types, actual).(ir.Array)
		if !ok { return false }
		if placeholder, is_placeholder := c.ast.nodes[data.count].data.(Placeholder); is_placeholder {
			if placeholder.op == .Question { return unify(c, data.elem, array.element) }
			if _, runtime := array.count.(ir.Runtime_Count); !runtime { return false }
			return unify(c, data.elem, array.element)
		}
		return unify_count(c, data.count, array.count) && unify(c, data.elem, array.element)
	case .Vector:
		vector, ok := ir.type_get(c.types, actual).(ir.Vector)
		return ok && unify_count(c, data.count, u64(vector.lanes)) && unify(c, data.elem, vector.element)
	case .Matrix:
		mat, ok := ir.type_get(c.types, actual).(ir.Matrix)
		if !ok { return false }
		inner, is_vector := c.ast.nodes[data.elem].data.(Type_Bracket)
		if !is_vector || inner.kind != .Vector { return false }
		return unify_count(c, data.count, u64(mat.columns)) && unify_count(c, inner.count, u64(mat.rows)) &&
		       unify(c, inner.elem, mat.element)
	case .Image, .Sampled, .Texture:
		resource, ok := ir.type_get(c.types, actual).(ir.Resource)
		if !ok { return false }
		kind := resource_kind(data.kind)
		inner := data.elem
		if elem, is_array := c.ast.nodes[inner].data.(Type_Bracket); is_array && elem.kind == .Array {
			if !resource.multisampled { return false }
			inner = elem.elem
		}
		return resource.kind == kind && unify_dimension(c, data.count, resource.dimension) && !resource.arrayed &&
		       unify(c, inner, resource.texel)
	case .Layer:
		resource, ok := ir.type_get(c.types, actual).(ir.Resource)
		if !ok || !resource.arrayed { return false }
		inner, is_resource := c.ast.nodes[data.elem].data.(Type_Bracket)
		if !is_resource { return false }
		if _, is_generic := c.ast.nodes[data.count].data.(Generic); is_generic {
			if entity := lookup(c, c.ast.nodes[data.count].data.(Generic).name); entity.kind == .Local {
				bind_const(entity.local, const_int(0))
			}
		}
		saved := resource
		saved.arrayed = false
		return unify_bracket_resource(c, inner, saved)
	case .Table: return false
	}
	return false
}

unify_bracket_resource :: proc(c: ^Checker, data: Type_Bracket, resource: ir.Resource) -> bool {
	if resource_kind(data.kind) != resource.kind { return false }
	inner := data.elem
	if elem, is_array := c.ast.nodes[inner].data.(Type_Bracket); is_array && elem.kind == .Array {
		if !resource.multisampled { return false }
		inner = elem.elem
	}
	return unify_dimension(c, data.count, resource.dimension) && unify(c, inner, resource.texel)
}

resource_kind :: proc(kind: Bracket_Kind) -> ir.Resource_Kind {
	#partial switch kind {
	case .Image: return .Image
	case .Texture: return .Texture
	}
	return .Sampled_Image
}

unify_dimension :: proc(c: ^Checker, count: Node_Id, dimension: ir.Image_Dimension) -> bool {
	want: u64
	switch dimension {
	case .D1: want = 1
	case .D2: want = 2
	case .D3: want = 3
	case .Cube: want = 6
	case .Buffer: want = 0
	}
	return unify_count(c, count, want)
}

// pick_overload applies the scoring of the reference compiler: a candidate that
// fits is ranked by its cost, and a tie between two is ambiguous.
pick_overload :: proc(cands: []Candidate) -> (best: int, ambiguous: bool) {
	best = -1
	lowest := max(int)
	matches := 0
	for cand, i in cands {
		if !cand.ok { continue }
		if cand.cost < lowest {
			best, lowest, matches = i, cand.cost, 1
		} else if cand.cost == lowest {
			matches += 1
		}
	}
	return best, matches > 1
}

// signature_string formats a call for a message.
args_string :: proc(c: ^Checker, args: []Arg) -> string {
	builder := strings.builder_make(context.temp_allocator)
	for arg, i in args {
		if i > 0 { strings.write_string(&builder, ", ") }
		switch {
		case arg.open: strings.write_string(&builder, "_")
		case arg.ty.lit == .Int: strings.write_string(&builder, "integer literal")
		case arg.ty.lit == .Float: strings.write_string(&builder, "float literal")
		case arg.ty.lit == .Bool: strings.write_string(&builder, "bool literal")
		case: strings.write_string(&builder, type_string(c, arg.ty.type))
		}
	}
	return strings.to_string(builder)
}

// IR_Bindings is what the generics of an imported signature stand for.
IR_Bindings :: struct {
	types: map[ir.Type_Id]ir.Type_Id,
	counts: map[ir.Type_Id]ir.Array_Count, // a size is known, or it is a const generic of the caller
	spaces: map[ir.Type_Id]ir.Address_Space,
	const_args: map[u32]ir.Array_Count, // the value of each `const` parameter by position, when known
}

// try_ir_candidate matches a function imported from the IR alone. Its signature
// is the one the module holds, with generic parameters as Generic_Param types.
try_ir_candidate :: proc(c: ^Checker, decl: ^Decl, args: []Arg) -> (cand: Candidate) {
	cand.decl = decl
	module := decl.env.module
	signature, ok := ir.type_get(&module.types, decl.signature).(ir.Signature)
	if !ok || len(signature.params) != len(args) {
		cand.reason = "argument count does not match"
		return
	}
	bindings := IR_Bindings {
		types = make(map[ir.Type_Id]ir.Type_Id, context.temp_allocator),
		counts = make(map[ir.Type_Id]ir.Array_Count, context.temp_allocator),
		spaces = make(map[ir.Type_Id]ir.Address_Space, context.temp_allocator),
		const_args = make(map[u32]ir.Array_Count, context.temp_allocator),
	}
	cand.params = make([]ir.Type_Id, len(args))
	cand.const_params = make([]bool, len(args))
	for param, i in signature.params {
		cand.const_params[i] = i in signature.const_params
		ty := args[i].ty
		if args[i].open || args[i].selector != "" { continue }
		if ty.lit != .None { continue }
		if !unify_ir(c, module, param, ty.type, &bindings) {
			cand.reason = fmt.tprintf("argument %d does not fit", i + 1)
			return
		}
	}
	for param, i in signature.params {
		ty := args[i].ty
		if args[i].open || ty.lit == .None { continue }
		if generic, is_generic := ir.type_get(&module.types, param).(ir.Generic_Param); is_generic {
			bound, _ := generic.constraint.(ir.Bound)
			fallback := c.scalar_types[lit_fallback(ty.lit)]
			if existing, bound_already := bindings.types[param]; bound_already {
				if existing != fallback { cand.cost += 1 }
				fits, in_range := lit_fits(c, ty, existing)
				if !fits || !in_range {
					cand.reason = "literal does not fit"
					return
				}
			} else if matches_bound(c, bound, fallback) {
				bindings.types[param] = fallback
			} else {
				cand.reason = "literal does not fit"
				return
			}
		} else {
			fits, in_range := lit_fits(c, ty, xlate_type(c, module, param))
			if !fits || !in_range {
				cand.reason = "literal does not fit"
				return
			}
		}
	}
	for param, i in signature.params {
		arg := args[i]
		if !cand.const_params[i] || arg.open || arg.selector != "" || !arg.ty.comptime { continue }
		value := coerce_quiet(c, arg.ty, param)
		#partial switch value.kind {
		case .Int: if value.i >= 0 { bindings.const_args[u32(i)] = u64(value.i) }
		case .Sym: bindings.const_args[u32(i)] = value.sym
		}
	}
	for param, i in signature.params {
		cand.params[i] = subst_ir(c, module, param, &bindings)
		if cand.params[i] == 0 {
			cand.reason = "cannot infer a generic parameter"
			return
		}
	}
	cand.ret = subst_ir(c, module, signature.result, &bindings)
	if signature.second != 0 { cand.second = subst_ir(c, module, signature.second, &bindings) }
	if cand.ret == 0 || (signature.second != 0 && cand.second == 0) {
		cand.reason = "cannot infer a generic parameter"
		return
	}
	cand.generic_args = make([]ir.Generic_Arg, len(signature.generics))
	for generic, i in signature.generics {
		param, is_param := ir.type_get(&module.types, generic).(ir.Generic_Param)
		if !is_param { continue }
		switch constraint in param.constraint {
		case ir.Bound:
			if type, bound := bindings.types[generic]; bound {
				cand.generic_args[i] = type
			} else if _, is_space := bindings.spaces[generic]; !is_space {
				cand.reason = "cannot infer a generic parameter"
				return
			}
		case ir.Type_Id:
			count, bound := bindings.counts[generic]
			if !bound {
				cand.reason = "cannot infer a generic parameter"
				return
			}
			switch value in count {
			case u64: cand.generic_args[i] = const_id(c, const_int(i128(value)), xlate_type(c, module, constraint))
			case ir.Type_Id: cand.generic_args[i] = value
			case ir.Expr_Id, ir.Runtime_Count:
			}
		}
	}
	cand.ok = true
	if len(signature.generics) != 0 { cand.cost += OVERLOAD_GENERIC_COST }
	return
}

// unify_count_ir matches the dimension of a vector or matrix of an imported
// signature and binds the const generic it names.
unify_count_ir :: proc(pattern: ir.Generic_Count, actual: u8, bindings: ^IR_Bindings) -> bool {
	switch value in pattern {
	case u8: return value == actual
	case ir.Type_Id: return bind_count_ir(value, u64(actual), bindings)
	}
	return false
}

// bind_count_ir gives a const generic of an imported signature its size.
bind_count_ir :: proc(param: ir.Type_Id, actual: ir.Array_Count, bindings: ^IR_Bindings) -> bool {
	if existing, ok := bindings.counts[param]; ok { return existing == actual }
	bindings.counts[param] = actual
	return true
}

unify_ir :: proc(c: ^Checker, module: ^ir.Module, pattern: ir.Type_Id, actual: ir.Type_Id, bindings: ^IR_Bindings) -> bool {
	#partial switch data in ir.type_get(&module.types, pattern) {
	case ir.Generic_Param:
		if existing, ok := bindings.types[pattern]; ok { return existing == actual }
		bound, is_bound := data.constraint.(ir.Bound)
		if is_bound && !matches_bound(c, bound, actual) { return false }
		bindings.types[pattern] = actual
		return true
	case ir.Vector:
		vector, ok := ir.type_get(c.types, actual).(ir.Vector)
		return ok && vector.lanes == data.lanes && unify_ir(c, module, data.element, vector.element, bindings)
	case ir.Generic_Vector:
		vector, ok := ir.type_get(c.types, actual).(ir.Vector)
		return ok && unify_count_ir(data.lanes, vector.lanes, bindings) && unify_ir(c, module, data.element, vector.element, bindings)
	case ir.Generic_Matrix:
		mat, ok := ir.type_get(c.types, actual).(ir.Matrix)
		return ok && unify_count_ir(data.columns, mat.columns, bindings) && unify_count_ir(data.rows, mat.rows, bindings) &&
		       unify_ir(c, module, data.element, mat.element, bindings)
	case ir.Array:
		array, ok := ir.type_get(c.types, actual).(ir.Array)
		if !ok { return false }
		if param, generic := data.count.(ir.Type_Id); generic {
			#partial switch count in array.count {
			case u64, ir.Type_Id: if !bind_count_ir(param, array.count, bindings) { return false }
			case: return false
			}
		}
		return unify_ir(c, module, data.element, array.element, bindings)
	case ir.Ref:
		ref, ok := ir.type_get(c.types, actual).(ir.Ref)
		return ok && ref.space == data.space && unify_ir(c, module, data.target, ref.target, bindings)
	case ir.Generic_Ref:
		ref, ok := ir.type_get(c.types, actual).(ir.Ref)
		if !ok { return false }
		if existing, bound := bindings.spaces[data.space]; bound {
			if existing != ref.space { return false }
		} else {
			constraint := ir.type_get(&module.types, data.space).(ir.Generic_Param).constraint
			if bound, is_bound := constraint.(ir.Bound); !is_bound || !space_matches_bound(bound, ref.space) { return false }
			bindings.spaces[data.space] = ref.space
		}
		return unify_ir(c, module, data.target, ref.target, bindings)
	}
	return xlate_type(c, module, pattern) == actual
}

// const_param_count gives the size an array takes from a `const` parameter of
// an imported signature. An argument that is not known yet leaves the count as
// the parameter, the way the syntax of the function would.
const_param_count :: proc(c: ^Checker, module: ^ir.Module, param: ir.Type_Id, bindings: ^IR_Bindings) -> (count: ir.Array_Count, ok: bool) {
	generic, is_param := ir.type_get(&module.types, param).(ir.Generic_Param)
	if !is_param || generic.owner.decl & CONST_PARAM_OWNER == 0 { return nil, false }
	if value, known := bindings.const_args[u32(generic.owner.decl & ~CONST_PARAM_OWNER)]; known { return value, true }
	return xlate_type(c, module, param), true
}

subst_ir :: proc(c: ^Checker, module: ^ir.Module, type: ir.Type_Id, bindings: ^IR_Bindings) -> ir.Type_Id {
	if type == 0 { return c.void_type }
	#partial switch data in ir.type_get(&module.types, type) {
	case ir.Generic_Param:
		return bindings.types[type] or_else 0
	case ir.Vector:
		element := subst_ir(c, module, data.element, bindings)
		return ir.type_intern(c.types, ir.Vector{element, data.lanes}) if element != 0 else 0
	case ir.Generic_Vector:
		element := subst_ir(c, module, data.element, bindings)
		lanes, bound := bindings.counts[data.lanes].(u64)
		return ir.type_intern(c.types, ir.Vector{element, u8(lanes)}) if element != 0 && bound else 0
	case ir.Generic_Matrix:
		element := subst_ir(c, module, data.element, bindings)
		columns, rows: u8
		for dimension, index in ([2]ir.Generic_Count{data.columns, data.rows}) {
			size: u8
			switch value in dimension {
			case u8: size = value
			case ir.Type_Id:
				count, bound := bindings.counts[value].(u64)
				if !bound { return 0 }
				size = u8(count)
			}
			if index == 0 { columns = size } else { rows = size }
		}
		return ir.type_intern(c.types, ir.Matrix{element, columns, rows}) if element != 0 else 0
	case ir.Array:
		element := subst_ir(c, module, data.element, bindings)
		count := data.count
		if param, generic := count.(ir.Type_Id); generic {
			bound: bool
			count, bound = bindings.counts[param]
			if !bound { count, bound = const_param_count(c, module, param, bindings) }
			if !bound { return 0 }
		}
		return ir.type_intern(c.types, ir.Array{element, count}) if element != 0 else 0
	case ir.Ref:
		target := subst_ir(c, module, data.target, bindings)
		return ir.type_intern(c.types, ir.Ref{target, data.space, data.access}) if target != 0 else 0
	case ir.Generic_Ref:
		target := subst_ir(c, module, data.target, bindings)
		space, bound := bindings.spaces[data.space]
		return ir.type_intern(c.types, ir.Ref{target, space, space_access(space)}) if target != 0 && bound else 0
	}
	return xlate_type(c, module, type)
}

// coerce_quiet converts the value of a constant argument to its parameter type.
coerce_quiet :: proc(c: ^Checker, ty: Ty, target: ir.Type_Id) -> Const_Val {
	value := ty.val
	if ty.lit == .Int && value.kind == .Int {
		if scalar, ok := type_scalar(c, target); ok && ir.scalar_info(scalar).class == .Float { return const_float(f64(value.i)) }
	}
	return value
}
