package bento

import "../ir"

// push_generics adds the generics of a function to the scope as the generic
// types the body sees.
push_generics :: proc(c: ^Checker, decl: ^Decl, data: Fn) {
	generics := collect_generics(c, data)
	for g, i in generics {
		local := generic_local(g)
		switch g.kind {
		case .Type, .Space:
			local.type = ir.type_intern(c.types, ir.Generic_Param{owner = {c.module.id, decl.id}, index = u32(i), constraint = g.bound})
		case .Const:
			local.type = g.type
			local.sym = ir.type_intern(c.types, ir.Generic_Param{owner = {c.module.id, decl.id}, index = u32(i), constraint = g.type})
		}
		scope_add(c, local)
	}
}

check_fn_body :: proc(c: ^Checker, decl: ^Decl) {
	data := c.ast.nodes[decl.node].data.(Fn)
	if data.body == NIL && data.requires == NIL { return }
	state := Fn_State{decl = decl, stage = decl.attrs.stage}
	c.fn = &state
	defer c.fn = nil
	scope_push(c)
	defer scope_pop(c)
	push_generics(c, decl, data)
	// Parameters.
	kept_count: u32 = 0
	for id in ast_list(c.ast, data.params) {
		param := c.ast.nodes[id].data.(Param) or_continue
		type := resolve_signature_type(c, param.type)
		is_bindings := state.stage != nil || is_bindings_struct(c, type)
		local := Local{kind = .Var, name = param.name, type = type, node = id, uniformity = .Thread, access = .Read_Write}
		if ref, is_ref := ir.type_get(c.types, type).(ir.Ref); is_ref { local.space = ref.space }
		if param.is_self { local.name = "self" }
		if !is_bindings {
			kept_count += 1
			if param.is_const {
				// The value of a const parameter is the argument of each specialization.
				local.kind, local.comptime, local.uniformity = .Const_Param, true, .Const
				local.position = kept_count
			}
		}
		scope_add(c, local)
	}
	for id in ast_list(c.ast, data.with) {
		with := c.ast.nodes[id].data.(With_Param) or_continue
		type := resolve_type(c, with.type)
		scope_add(c, {kind = .Context, name = with.name, type = type, node = id})
		if stage, ok := state.stage.?; ok { check_stage_contexts(c, id, type, stage) }
	}
	if data.requires != NIL {
		check_requirement(c, data.requires, decl.func)
	}
	if data.body == NIL { return }
	if data.ret != NIL {
		if tuple, ok := c.ast.nodes[data.ret].data.(Type_Tuple); ok {
			elems := ast_list(c.ast, tuple.elems)
			state.ret = resolve_signature_type(c, elems[0])
			if len(elems) > 1 { state.second = resolve_signature_type(c, elems[1]) }
		} else {
			state.ret = resolve_signature_type(c, data.ret)
		}
	}
	if math, ok := decl.attrs.math.?; ok { state.math, state.math_policy = math, .Explicit_Flags if card(math) != 0 else .Explicit_Strict }
	c.r.math[decl.node] = ir.math_flags_resolve(state.math_policy, state.math, {})
	body := c.ast.nodes[data.body].data.(Block) or_else {}
	scope_push(c)
	check_stmts(c, ast_list(c.ast, body.stmts))
	scope_pop(c)
	if state.ret != 0 && !is_poison(c, state.ret) && !terminates(c, data.body) {
		error_at(c, data.body, "'%s' must return a value on every path", decl.name)
	}
}

// check_stage_contexts rejects a context that its entry point's stage does not have.
check_stage_contexts :: proc(c: ^Checker, id: Node_Id, type: ir.Type_Id, stage: ir.Stage) {
	data, ok := ir.type_get(c.types, type).(ir.Struct)
	if !ok { return }
	for field in data.fields {
		if kind, has := field.context_kind.?; has {
			info := ir.context_info(kind)
			if stage not_in info.stages {
				error_at(c, id, "context '%s' is not available in this shader stage", info.name)
			}
		} else {
			check_stage_contexts(c, id, field.type, stage)
		}
	}
}

// terminates reports whether every path through a statement returns.
terminates :: proc(c: ^Checker, id: Node_Id) -> bool {
	switch data in c.ast.nodes[id].data {
	case Return: return true
	case Jump: return data.kind == .Kill
	case Block:
		for stmt in ast_list(c.ast, data.stmts) {
			if terminates(c, stmt) { return true }
		}
	case If: return data.else_ != NIL && terminates(c, data.then) && terminates(c, data.else_)
	case Const_If: return data.else_ != NIL && terminates(c, data.then) && terminates(c, data.else_)
	case Attributed: return terminates(c, data.node)
	case Poison, Root, Module, Import, Using, Fn, Param, With_Param, Generic, Struct, Field, Enum, Enumerator, Domain, Alias,
	     Const, Attr, Binding, Pattern, Bit_Field, Let, For, For_In, Const_For, Assign, Expr_Stmt, Ident, Literal, Selector,
	     Unary, Ref, Deref, Binary, Range, Conditional, Cast, Spread, Key_Value, Call, Instance, Placeholder, Index,
	     Field_Expr, Compound, Pack, Type_Name, Type_Bracket, Type_Tuple, Type_Ref, Type_Function, Type_Space:
	}
	return false
}

check_stmts :: proc(c: ^Checker, stmts: []Node_Id) {
	for stmt in stmts { check_stmt(c, stmt) }
}

check_block :: proc(c: ^Checker, id: Node_Id) {
	if id == NIL { return }
	if block, ok := c.ast.nodes[id].data.(Block); ok {
		scope_push(c)
		defer scope_pop(c)
		check_stmts(c, ast_list(c.ast, block.stmts))
		return
	}
	check_stmt(c, id)
}

check_stmt :: proc(c: ^Checker, id: Node_Id) {
	switch data in c.ast.nodes[id].data {
	case Attributed: check_attributed(c, id, data)
	case Block:
		scope_push(c)
		defer scope_pop(c)
		check_stmts(c, ast_list(c.ast, data.stmts))
	case Let: check_let(c, id, data)
	case Const: check_local_const(c, id, data)
	case Assign: check_assign(c, id, data)
	case Expr_Stmt:
		if data.assume {
			ty := condition(c, data.expr, "'assume'")
			if !is_poison(c, ty.type) && ty.type != c.b32_type {
				error_at(c, data.expr, "'assume' requires b32")
			}
			return
		}
		ty := check_expr(c, data.expr)
		if ty.lit != .None && !is_poison(c, ty.type) { error_at(c, id, "this expression has no effect") }
	case Return: check_return(c, id, data)
	case Jump:
		switch data.kind {
		case .Break, .Continue:
			if c.fn == nil || c.fn.loops == 0 { error_at(c, id, "'%s' is only valid in a loop", "break" if data.kind == .Break else "continue") }
		case .Kill, .Demote:
			if stage, ok := c.fn.stage.?; ok && stage != .Fragment { error_at(c, id, "'kill' and 'demote' are only valid in a fragment shader") }
		}
	case If: check_if(c, id, data)
	case Const_If: check_const_if(c, id, data)
	case For: check_for(c, id, data)
	case For_In: check_for_in(c, id, data)
	case Const_For: check_const_for(c, id, data)
	case Struct, Enum, Domain, Alias: error_at(c, id, "declarations inside a function are not supported yet")
	case Poison: return
	case Root, Module, Import, Using, Fn, Param, With_Param, Generic, Field, Enumerator, Attr, Binding, Pattern, Bit_Field, Ident,
	     Literal, Selector, Unary, Ref, Deref, Binary, Range, Conditional, Cast, Spread, Key_Value, Call, Instance, Placeholder,
	     Index, Field_Expr, Compound, Pack, Type_Name, Type_Bracket, Type_Tuple, Type_Ref, Type_Function, Type_Space:
		error_at(c, id, "expected a statement")
	}
}

check_attributed :: proc(c: ^Checker, id: Node_Id, data: Attributed) {
	inner := c.ast.nodes[data.node].data
	_, is_let := inner.(Let)
	_, is_for := inner.(For)
	_, is_for_in := inner.(For_In)
	is_loop := is_for || is_for_in
	subject := Attr_Subject.Let if is_let else (.Loop if is_loop else .Block)
	attrs := parse_attrs(c, data.attrs, subject)
	_, is_block := inner.(Block)
	saved_math, saved_policy := c.fn.math, c.fn.math_policy
	if math, ok := attrs.math.?; ok {
		if !is_block { error_at(c, id, "'math' applies to a block") }
		c.fn.math, c.fn.math_policy = math, .Explicit_Flags if card(math) != 0 else .Explicit_Strict
	}
	if attrs.unroll && attrs.dont_unroll {
		error_at(c, id, "'unroll' and 'dont_unroll' cannot be used on the same loop")
	} else if attrs.unroll || attrs.dont_unroll {
		flags: ir.Loop_Flags
		if attrs.unroll { flags += {.Unroll} }
		if attrs.dont_unroll { flags += {.Dont_Unroll} }
		c.r.loop_flags[data.node] = flags
	}
	if attrs.zero_init {
		if let_data, has_let := inner.(Let); has_let {
			if binding, is_binding := c.ast.nodes[let_data.binding].data.(Binding); is_binding {
				if let_data.value != NIL {
					error_at(c, id, "a zero-initialized workgroup variable has no initializer")
				}
				is_workgroup := false
				if binding.type != NIL {
					if space_type, is_space := c.ast.nodes[binding.type].data.(Type_Space); is_space {
						if space, found := space_from_name(space_type.space); found && space == .Workgroup { is_workgroup = true }
					}
				}
				if !is_workgroup {
					error_at(c, id, "'zero_init' applies to a 'workgroup' variable")
				}
			} else {
				error_at(c, id, "'zero_init' applies to a single workgroup variable")
			}
			c.r.zero_init[data.node] = true
		} else {
			error_at(c, id, "'zero_init' applies to a workgroup variable")
		}
	}
	c.r.math[data.node] = ir.math_flags_resolve(c.fn.math_policy, c.fn.math, saved_math)
	check_stmt(c, data.node)
	c.fn.math, c.fn.math_policy = saved_math, saved_policy
}

// ---- bindings ----

check_let :: proc(c: ^Checker, id: Node_Id, data: Let) {
	switch binding in c.ast.nodes[data.binding].data {
	case Binding:
		if data.is_with { check_with_let(c, id, data, binding); return }
		check_let_binding(c, id, data, binding)
	case Pattern: check_let_pattern(c, id, data, binding)
	case Poison:
		if data.value != NIL { check_expr(c, data.value) }
	case Root, Module, Import, Using, Fn, Param, With_Param, Generic, Struct, Field, Enum, Enumerator, Domain, Alias, Const,
	     Attributed, Attr, Bit_Field, Let, Block, If, For, For_In, Const_If, Const_For, Return, Jump, Assign, Expr_Stmt, Ident,
	     Literal, Selector, Unary, Ref, Deref, Binary, Range, Conditional, Cast, Spread, Key_Value, Call, Instance, Placeholder,
	     Index, Field_Expr, Compound, Pack, Type_Name, Type_Bracket, Type_Tuple, Type_Ref, Type_Function, Type_Space:
		error_at(c, id, "expected a variable")
	}
}

check_with_let :: proc(c: ^Checker, id: Node_Id, data: Let, binding: Binding) {
	type := resolve_type(c, binding.type)
	value := check_expr(c, data.value, {want = type})
	value = coerce(c, data.value, value, type)
	scope_add(c, {kind = .Context, name = "", type = type, node = id})
}

// split_binding_type reads the declared type of a variable: a plain type, a
// type in a memory space, or a reference.
split_binding_type :: proc(c: ^Checker, id: Node_Id) -> (type: ir.Type_Id, space: ir.Address_Space) {
	if space_type, ok := c.ast.nodes[id].data.(Type_Space); ok {
		type = resolve_type(c, space_type.target)
		address, found := resolve_space(c, id, space_type.space)
		if !found { return c.poison_type, .Thread }
		return type, address
	}
	return resolve_type(c, id), .Thread
}

check_let_binding :: proc(c: ^Checker, id: Node_Id, data: Let, binding: Binding) -> (value: Ty) {
	local := Local{kind = .Var, name = binding.name, node = id, access = .Read_Write}
	if binding.type != NIL {
		local.type, local.space = split_binding_type(c, binding.type)
		local.access = space_access(local.space)
		if data.value != NIL {
			value = check_expr(c, data.value, {want = local.type})
			value = coerce(c, data.value, value, local.type)
			local.uniformity = value.uniformity
		} else {
			local.uniformity = .Thread
		}
	} else {
		value = check_expr(c, data.value)
		switch {
		case is_poison(c, value.type): local.type = c.poison_type
		case value.type == 0 || value.type == c.void_type:
			error_at(c, data.value, "this expression has no value")
			local.type = c.poison_type
		case:
			local.type, local.uniformity = value.type, value.uniformity
			if value.lit != .None {
				local.lit = value.lit
				local.val = value.val
			}
		}
		if _, is_ref := ir.type_get(c.types, local.type).(ir.Ref); is_ref { local.space = .Thread }
	}
	if c.env == &c.r.env { c.r.types[id] = local.type }
	if binding.name != "_" && binding.name != "" { add_local(c, id, local) }
	return
}

add_local :: proc(c: ^Checker, id: Node_Id, local: Local) {
	for existing in c.scopes[len(c.scopes) - 1].locals {
		if existing.name == local.name && existing.kind == .Var {
			error_at(c, id, "'%s' is already declared in this scope", local.name)
			return
		}
	}
	scope_add(c, local)
}

check_local_const :: proc(c: ^Checker, id: Node_Id, data: Const) {
	for attr_id in ast_list(c.ast, data.info.attrs) {
		if attr, ok := c.ast.nodes[attr_id].data.(Attr); ok && attr.name == "spec_id" {
			error_at(c, attr_id, "'spec_id' applies only to a module-scope constant")
		}
	}
	declared: ir.Type_Id
	if data.type != NIL { declared = resolve_type(c, data.type) }
	value := check_expr(c, data.value, {want = declared})
	if declared != 0 { value = coerce(c, data.value, value, declared) } else if value.lit != .None {
		value = coerce(c, data.value, value, c.scalar_types[lit_fallback(value.lit)])
	}
	if !is_poison(c, value.type) && !value.comptime { error_at(c, data.value, "the value of a constant must be known at compile time") }
	add_local(c, id, {kind = .Var, name = data.name, type = value.type, node = id, comptime = true, known = value.val.kind != .None, val = value.val, uniformity = .Const})
}

// check_let_pattern binds the parts of a pair, array, vector or struct.
check_let_pattern :: proc(c: ^Checker, id: Node_Id, data: Let, pattern: Pattern) {
	value := check_expr(c, data.value)
	items := ast_list(c.ast, pattern.items)
	if is_poison(c, value.type) { return }
	types := make([dynamic]ir.Type_Id, context.temp_allocator)
	names := make([dynamic]string, context.temp_allocator)
	#partial switch pattern.open {
	case .LParen:
		if value.second == 0 {
			error_at(c, data.value, "this expression gives one value, a pattern '(a, b)' needs two")
			return
		}
		append(&types, value.type, value.second)
	case .LBracket:
		deref_value := deref(c, value)
		switch shape in ir.type_get(c.types, deref_value.type) {
		case ir.Vector: for _ in 0 ..< shape.lanes { append(&types, shape.element) }
		case ir.Array:
			count, known := shape.count.(u64)
			if !known {
				error_at(c, data.value, "cannot destructure an array of unknown length")
				return
			}
			for _ in 0 ..< count { append(&types, shape.element) }
		case ir.Scalar, ir.Matrix, ir.Ref, ir.Resource, ir.Struct, ir.Enum, ir.Domain, ir.Generic_Param, ir.Signature, ir.Void, ir.Poison,
		     ir.Generic_Vector, ir.Generic_Matrix, ir.Generic_Ref:
			error_at(c, data.value, "cannot destructure %s with '[...]'", type_string(c, value.type))
			return
		case nil: return
		}
	case .LBrace:
		strct, ok := ir.type_get(c.types, deref(c, value).type).(ir.Struct)
		if !ok {
			error_at(c, data.value, "cannot destructure %s with '{{...}}'", type_string(c, value.type))
			return
		}
		for item in items {
			binding, is_binding := c.ast.nodes[item].data.(Binding)
			if !is_binding { continue }
			found := false
			for field in strct.fields {
				if ir.name_get(c.module, field.name) == binding.name {
					found = true
					append(&types, field.type)
					append(&names, binding.name)
				}
			}
			if !found {
				error_at(c, item, "%s has no field '%s'", type_string(c, value.type), binding.name)
				append(&types, c.poison_type)
				append(&names, binding.name)
			}
		}
	case:
		error_at(c, id, "this pattern is not supported yet")
		return
	}
	position := 0
	for item in items {
		#partial switch part in c.ast.nodes[item].data {
		case Binding:
			if pattern.open == .LBrace {
				if position < len(types) { bind_pattern_part(c, item, part, types[position], value) }
				position += 1
				continue
			}
			if position >= len(types) {
				error_at(c, item, "the pattern has more names than the value has parts")
				return
			}
			bind_pattern_part(c, item, part, types[position], value)
			position += 1
		case Spread:
		case:
			error_at(c, item, "nested patterns are not supported yet")
		}
	}
	if pattern.open != .LBrace && position < len(types) {
		if len(items) == 0 || !is_spread(c, items[len(items) - 1]) {
			error_at(c, id, "the pattern names %d of the %d parts", position, len(types))
		}
	}
}

is_spread :: proc(c: ^Checker, id: Node_Id) -> bool {
	_, ok := c.ast.nodes[id].data.(Spread)
	return ok
}

bind_pattern_part :: proc(c: ^Checker, id: Node_Id, binding: Binding, type: ir.Type_Id, value: Ty) {
	if binding.type != NIL {
		declared, _ := split_binding_type(c, binding.type)
		if !is_poison(c, type) && declared != type {
			error_at(c, id, "expected %s, found %s", type_string(c, declared), type_string(c, type))
		}
	}
	if binding.name == "_" { return }
	add_local(c, id, {kind = .Var, name = binding.name, type = type, node = id, uniformity = value.uniformity})
}

// ---- assignment ----

check_assign :: proc(c: ^Checker, id: Node_Id, data: Assign) {
	target := check_expr(c, data.target)
	value_want := target.type if target.lit == .None else 0
	value := check_expr(c, data.value, {want = value_want})
	if is_poison(c, target.type) || is_poison(c, value.type) { return }
	if !target.place || target.comptime {
		error_at(c, data.target, "cannot assign to this: it is not a variable")
		return
	}
	if target.read_only {
		error_at(c, data.target, "cannot assign to this: repeated swizzle components, or a context")
		return
	}
	if target.access == .Read || target.space == .Constant || target.space == .Immediate || target.space == .Uniform {
		error_at(c, data.target, "cannot assign to a value in the '%s' memory space", space_names[target.space])
		return
	}
	if ir.type_get(c.types, target.type) == nil { return }
	if ref, is_ref := ir.type_get(c.types, target.type).(ir.Ref); is_ref {
		_ = ref
		error_at(c, data.target, "cannot assign to a reference, assign to what it refers to")
		return
	}
	if data.op != .Assign {
		// `a op= b` is `a = a op b`.
		synthetic := Binary{data.op, data.target, data.value}
		result := check_compound_op(c, id, synthetic, target, value)
		if is_poison(c, result.type) { return }
		if target.local != nil { mark_mutated(target.local) }
		return
	}
	if target.lit != .None {
		// The variable takes the type of the first typed value assigned to it.
		if value.lit == .None {
			target = coerce(c, data.target, target, value.type)
			if is_poison(c, target.type) { return }
		} else {
			value = coerce(c, data.value, value, c.scalar_types[lit_fallback(target.lit)])
			target = coerce(c, data.target, target, value.type)
		}
	}
	value = coerce(c, data.value, value, target.type)
	if target.local != nil { mark_mutated(target.local) }
}

mark_mutated :: proc(local: ^Local) {
	local.mutated = true
	local.uniformity = .Thread
}

// check_compound_op types the operation of a compound assignment.
check_compound_op :: proc(c: ^Checker, id: Node_Id, data: Binary, target, value: Ty) -> Ty {
	// Run the binary operator on the types without re-checking the operands.
	node_target := data.lhs
	if target.lit != .None && value.lit == .None {
		coerce(c, node_target, target, value.type)
	}
	left := target
	if left.lit != .None && value.lit == .None { left.lit, left.type = .None, value.type }
	right := value
	if right.lit != .None && left.lit == .None { right = coerce(c, data.rhs, right, scalar_element(c, left.type)) }
	if is_poison(c, right.type) { return poison_ty(c) }
	scalar, lanes, ok := operand_scalar(c, left)
	if !ok {
		error_at(c, id, "cannot apply '%s=' to %s", token_name(data.op), type_string(c, target.type))
		return poison_ty(c)
	}
	class := ir.scalar_info(scalar).class
	#partial switch data.op {
	case .Add, .Sub, .Mul, .Div, .Mod:
		if class == .Bool {
			error_at(c, id, "cannot apply '%s=' to booleans", token_name(data.op))
			return poison_ty(c)
		}
	case .BAnd, .BOr, .BXor, .LShift, .RShift:
		if class == .Float {
			error_at(c, id, "cannot apply '%s=' to floats", token_name(data.op))
			return poison_ty(c)
		}
	case .LAnd, .LOr:
		if class != .Bool {
			error_at(c, id, "'%s=' needs booleans", token_name(data.op))
			return poison_ty(c)
		}
	case:
	}
	if (data.op == .Div || data.op == .Mod) && class != .Float && right.comptime && right.val.kind == .Int && right.val.i == 0 {
		error_at(c, id, "division by zero in a constant expression")
		return poison_ty(c)
	}
	if data.op == .LShift || data.op == .RShift {
		bits := ir.scalar_info(scalar).bits
		if right.comptime && right.val.kind == .Int && (right.val.i < 0 || right.val.i >= i128(bits)) {
			error_at(c, id, "shifting by %v is out of range for %s", right.val.i, type_string(c, left.type))
			return poison_ty(c)
		}
		return {type = left.type}
	}
	_ = lanes
	if right.type != left.type {
		rs, rl, rok := type_shape(c, right.type)
		if !(rok && rl == 0 && rs == scalar) {
			error_at(c, id, "cannot apply '%s=' to %s and %s", token_name(data.op), type_string(c, left.type), type_string(c, right.type))
			return poison_ty(c)
		}
	}
	return {type = left.type}
}

scalar_element :: proc(c: ^Checker, type: ir.Type_Id) -> ir.Type_Id {
	scalar, _, ok := type_shape(c, type)
	if ok { return c.scalar_types[scalar] }
	if mat, is_matrix := ir.type_get(c.types, type).(ir.Matrix); is_matrix { return mat.element }
	return type
}

check_return :: proc(c: ^Checker, id: Node_Id, data: Return) {
	values := ast_list(c.ast, data.values)
	want := c.fn.ret
	count := 0 if want == 0 else (2 if c.fn.second != 0 else 1)
	if len(values) != count {
		for value in values { check_expr(c, value) }
		error_at(c, id, "this function returns %d values, found %d", count, len(values))
		return
	}
	for value, i in values {
		target := want if i == 0 else c.fn.second
		ty := check_expr(c, value, {want = target})
		if is_poison(c, ty.type) || is_poison(c, target) { continue }
		coerce(c, value, ty, target)
	}
}

// ---- control flow ----

condition :: proc(c: ^Checker, id: Node_Id, what: string) -> Ty {
	ty := check_expr(c, id, {want = c.b32_type})
	if is_poison(c, ty.type) { return ty }
	if ty.lit == .Bool { return coerce(c, id, ty, c.b32_type) }
	if ty.lit != .None || !is_bool_shape(c, ty.type) {
		error_at(c, id, "the condition of %s must be a boolean, found %s", what, type_string(c, ty.type))
		return poison_ty(c)
	}
	scalar, lanes, _ := type_shape(c, ty.type)
	_ = scalar
	if lanes != 0 {
		error_at(c, id, "the condition of %s must be a single boolean, found %s", what, type_string(c, ty.type))
		return poison_ty(c)
	}
	return ty
}

scope_uniformity :: proc(scope: Scope, otherwise: ir.Uniformity) -> ir.Uniformity {
	switch scope {
	case .Thread: return .Thread
	case .Simdgroup: return .Subgroup
	case .Workgroup: return .Workgroup
	case .None: return otherwise
	}
	return otherwise
}

check_if :: proc(c: ^Checker, id: Node_Id, data: If) {
	scope_push(c)
	defer scope_pop(c)
	if data.init != NIL { check_stmt(c, data.init) }
	cond := condition(c, data.cond, "'if'")
	if c.env == &c.r.env { c.r.uniformity[id] = scope_uniformity(data.scope, cond.uniformity) }
	check_block(c, data.then)
	if data.else_ != NIL { check_block(c, data.else_) }
}

check_const_if :: proc(c: ^Checker, id: Node_Id, data: Const_If) {
	cond := check_expr(c, data.cond, {want = c.b32_type})
	if c.env == &c.r.env { c.r.uniformity[id] = .Const }
	if is_poison(c, cond.type) { return }
	if cond.lit == .Bool { cond = coerce(c, data.cond, cond, c.b32_type) }
	if !is_bool_shape(c, cond.type) {
		error_at(c, data.cond, "the condition of 'const if' must be a boolean, found %s", type_string(c, cond.type))
		return
	}
	if !cond.comptime {
		error_at(c, data.cond, "the condition of 'const if' must be known at compile time")
		return
	}
	// A condition that is already known picks one branch. One that depends on a
	// feature or a generic is settled when the shader is specialized, so every
	// branch has to be valid.
	if cond.val.kind == .Bool {
		if cond.val.i != 0 { check_block(c, data.then) } else if data.else_ != NIL { check_block(c, data.else_) }
		return
	}
	check_block(c, data.then)
	if data.else_ != NIL { check_block(c, data.else_) }
}

// has_loop_exit reports whether a statement contains a break targeting the
// enclosing loop, a return, or a kill. Breaks inside nested loops target those
// inner loops instead, so only return/kill count inside nested loops.
has_loop_exit :: proc(c: ^Checker, id: Node_Id, in_nested_loop := false) -> bool {
	if id == NIL { return false }
	switch data in c.ast.nodes[id].data {
	case Poison:
		return true
	case Return:
		return true
	case Jump:
		if data.kind == .Kill { return true }
		return data.kind == .Break && !in_nested_loop
	case Block:
		for stmt in ast_list(c.ast, data.stmts) {
			if has_loop_exit(c, stmt, in_nested_loop) { return true }
		}
	case If:
		return has_loop_exit(c, data.then, in_nested_loop) || has_loop_exit(c, data.else_, in_nested_loop)
	case Const_If:
		return has_loop_exit(c, data.then, in_nested_loop) || has_loop_exit(c, data.else_, in_nested_loop)
	case Attributed:
		return has_loop_exit(c, data.node, in_nested_loop)
	case For:
		return has_loop_exit(c, data.body, true)
	case For_In:
		return has_loop_exit(c, data.body, true)
	case Const_For:
		return has_loop_exit(c, data.body, true)
	case Root, Module, Import, Using, Fn, Param, With_Param, Generic, Struct, Field, Enum, Enumerator, Domain, Alias,
	     Const, Attr, Binding, Pattern, Bit_Field, Let, Assign, Expr_Stmt, Ident, Literal, Selector, Unary, Ref, Deref,
	     Binary, Range, Conditional, Cast, Spread, Key_Value, Call, Instance, Placeholder, Index, Field_Expr, Compound, Pack,
	     Type_Name, Type_Bracket, Type_Tuple, Type_Ref, Type_Function, Type_Space:
	}
	return false
}

check_for :: proc(c: ^Checker, id: Node_Id, data: For) {
	scope_push(c)
	defer scope_pop(c)
	if data.init != NIL { check_stmt(c, data.init) }
	uniformity := ir.Uniformity.Thread
	if data.cond != NIL { uniformity = condition(c, data.cond, "'for'").uniformity }
	if c.env == &c.r.env { c.r.uniformity[id] = scope_uniformity(data.scope, uniformity) }
	if data.step != NIL { check_stmt(c, data.step) }
	c.fn.loops += 1
	check_block(c, data.body)
	c.fn.loops -= 1
	if data.cond == NIL && !has_loop_exit(c, data.body) {
		error_at(c, id, "loop has no condition and no 'break', 'return', or 'kill'")
	}
}

check_const_for :: proc(c: ^Checker, id: Node_Id, data: Const_For) {
	scope_push(c)
	defer scope_pop(c)
	if data.init != NIL {
		init, is_let := c.ast.nodes[data.init].data.(Let)
		binding, named := c.ast.nodes[init.binding].data.(Binding)
		if is_let && named && !init.is_with {
			value := check_let_binding(c, data.init, init, binding)
			if !is_poison(c, value.type) && !value.comptime {
				error_at(c, data.init, "the initializer of 'const for' must be known at compile time")
			}
		} else {
			check_stmt(c, data.init)
		}
		// The variable of a `const for` is a constant of each unrolled copy.
		frame := &c.scopes[len(c.scopes) - 1]
		if len(frame.locals) > 0 {
			local := frame.locals[len(frame.locals) - 1]
			if local.kind == .Var {
				local.comptime, local.known, local.lit, local.uniformity = true, false, .None, .Const
				if local.type != 0 && !is_poison(c, local.type) { local.val = {} }
			}
		}
	}
	if data.cond != NIL {
		cond := condition(c, data.cond, "'const for'")
		if !is_poison(c, cond.type) && !cond.comptime { error_at(c, data.cond, "the condition of 'const for' must be known at compile time") }
	}
	if c.env == &c.r.env { c.r.uniformity[id] = .Const }
	if data.step != NIL { check_const_step(c, data.step) }
	c.fn.loops += 1
	check_block(c, data.body)
	c.fn.loops -= 1
}

// check_const_step checks the step of a `const for`, which may assign the loop variable.
check_const_step :: proc(c: ^Checker, id: Node_Id) {
	assign, ok := c.ast.nodes[id].data.(Assign)
	if !ok {
		check_stmt(c, id)
		return
	}
	target := check_expr(c, assign.target)
	value := check_expr(c, assign.value, {want = target.type})
	if is_poison(c, target.type) || is_poison(c, value.type) { return }
	if !value.comptime { error_at(c, assign.value, "the step of 'const for' must be known at compile time") }
	if value.lit != .None { coerce(c, assign.value, value, target.type) }
}

check_for_in :: proc(c: ^Checker, id: Node_Id, data: For_In) {
	scope_push(c)
	defer scope_pop(c)
	binding := c.ast.nodes[data.binding].data.(Binding) or_else {}
	element: ir.Type_Id
	uniformity := ir.Uniformity.Thread
	if iter, ok := c.ast.nodes[data.iterable].data.(Range); ok {
		lo := check_expr(c, iter.lo)
		hi := check_expr(c, iter.hi) if iter.hi != NIL else Ty{type = lo.type, lit = lo.lit}
		switch {
		case is_poison(c, lo.type) || is_poison(c, hi.type): element = c.poison_type
		case lo.lit != .None && hi.lit != .None: element = c.u32_type
		case lo.lit != .None: element = hi.type
		case: element = lo.type
		}
		if !is_poison(c, element) {
			lo = coerce(c, iter.lo, lo, element)
			if iter.hi != NIL { hi = coerce(c, iter.hi, hi, element) }
			scalar, lanes, shaped := type_shape(c, element)
			if !shaped || lanes != 0 || ir.scalar_info(scalar).class not_in (bit_set[ir.Scalar_Class]{.Sint, .Uint}) {
				error_at(c, data.iterable, "a range runs over integers, found %s", type_string(c, element))
				element = c.poison_type
			}
		}
		uniformity = max(lo.uniformity, hi.uniformity)
	} else {
		value := deref(c, check_expr(c, data.iterable))
		switch shape in ir.type_get(c.types, value.type) {
		case ir.Array: element = shape.element
		case ir.Vector: element = shape.element
		case ir.Scalar, ir.Matrix, ir.Ref, ir.Resource, ir.Struct, ir.Enum, ir.Domain, ir.Generic_Param, ir.Signature, ir.Void, ir.Poison,
		     ir.Generic_Vector, ir.Generic_Matrix, ir.Generic_Ref:
			if !is_poison(c, value.type) { error_at(c, data.iterable, "cannot loop over %s", type_string(c, value.type)) }
			element = c.poison_type
		case nil: element = c.poison_type
		}
		uniformity = value.uniformity
	}
	if c.env == &c.r.env { c.r.uniformity[id] = scope_uniformity(data.scope, uniformity) }
	scope_add(c, {kind = .Var, name = binding.name, type = element, node = data.binding, uniformity = .Thread})
	c.fn.loops += 1
	check_block(c, data.body)
	c.fn.loops -= 1
}
