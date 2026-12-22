package bento

import "../ir"
import "core:fmt"

Expr_Ctx :: struct {
	want: ir.Type_Id, // the type the context expects, which gives meaning to `.Name` and `{...}`
}

poison_ty :: proc(c: ^Checker) -> Ty { return {type = c.poison_type} }

max_uniformity :: proc(a, b: ir.Uniformity) -> ir.Uniformity { return max(a, b) }

check_expr :: proc(c: ^Checker, id: Node_Id, ctx := Expr_Ctx{}) -> Ty {
	ty := check_expr_node(c, id, ctx)
	if c.requirement != nil {
		c.requirement.feature ||= ty.val.kind == .Sym
		c.requirement.spec ||= ty.val.kind == .Spec
	}
	record(c, id, ty)
	return ty
}

lit_ty :: proc(c: ^Checker, kind: Lit_Kind, val: Const_Val) -> Ty {
	return {type = c.scalar_types[lit_fallback(kind)], lit = kind, comptime = true, val = val, uniformity = .Const}
}

@(private = "file")
check_expr_node :: proc(c: ^Checker, id: Node_Id, ctx: Expr_Ctx) -> Ty {
	switch data in c.ast.nodes[id].data {
	case Ident: return check_ident(c, id, data)
	case Literal: return check_literal(c, id, data)
	case Selector: return check_selector(c, id, data, ctx)
	case Unary: return check_unary(c, id, data)
	case Ref: return check_ref(c, id, data)
	case Deref:
		operand := check_expr(c, data.operand)
		if is_poison(c, operand.type) { return operand }
		ref, ok := ir.type_get(c.types, operand.type).(ir.Ref)
		if !ok {
			error_at(c, id, "'*' needs a reference, found %s", type_string(c, operand.type))
			return poison_ty(c)
		}
		return {type = ref.target, place = true, space = ref.space, access = ref.access, uniformity = .Thread}
	case Binary: return check_binary(c, id, data)
	case Conditional: return check_conditional(c, id, data, ctx)
	case Cast: return check_cast(c, id, data)
	case Call: return check_call(c, id, data)
	case Index: return check_index(c, id, data)
	case Field_Expr: return check_field(c, id, data)
	case Compound: return check_compound(c, id, data, ctx)
	case Range:
		error_at(c, id, "a range is only valid in a 'for' loop")
	case Spread:
		error_at(c, id, "'...' is not valid here")
	case Key_Value:
		error_at(c, id, "'name = value' is only valid in a compound literal")
	case Instance:
		error_at(c, id, "'!(...)' instances are not supported yet")
	case Placeholder:
		error_at(c, id, "'_' is not valid here")
	case Pack:
		error_at(c, id, "bit packs are not supported yet")
	case Poison: return poison_ty(c)
	case Root, Module, Import, Using, Fn, Param, With_Param, Generic, Struct, Field, Enum, Enumerator, Domain, Alias, Const,
	     Attributed, Attr, Binding, Pattern, Bit_Field, Let, Block, If, For, For_In, Const_If, Const_For, Return, Jump, Assign,
	     Expr_Stmt, Type_Name, Type_Bracket, Type_Tuple, Type_Ref, Type_Function, Type_Space:
		error_at(c, id, "expected an expression")
	}
	return poison_ty(c)
}

@(private = "file")
check_literal :: proc(c: ^Checker, id: Node_Id, data: Literal) -> Ty {
	#partial switch data.kind {
	case .Int:
		value, ok := parse_int_literal(data.text)
		if !ok {
			error_at(c, id, "the integer '%s' is too large", data.text)
			return poison_ty(c)
		}
		return lit_ty(c, .Int, const_int(value))
	case .Float:
		value, ok := parse_float_literal(data.text)
		if !ok {
			error_at(c, id, "invalid number '%s'", data.text)
			return poison_ty(c)
		}
		return lit_ty(c, .Float, const_float(value))
	case .True: return lit_ty(c, .Bool, const_bool(true))
	case .False: return lit_ty(c, .Bool, const_bool(false))
	}
	error_at(c, id, "strings are not supported")
	return poison_ty(c)
}

@(private = "file")
check_ident :: proc(c: ^Checker, id: Node_Id, data: Ident) -> Ty {
	if data.args.count != 0 {
		error_at(c, id, "generic arguments are only valid on a call")
		return poison_ty(c)
	}
	entity := lookup(c, data.name)
	switch entity.kind {
	case .Local:
		local := entity.local
		switch local.kind {
		case .Var:
			ty := Ty{type = local.type, place = true, space = local.space, access = local.access, local = local, uniformity = local.uniformity}
			if local.lit != .None {
				ty.lit = local.lit
				append(&local.uses, id)
			}
			if local.comptime {
				ty.comptime = true
				if local.known { ty.val = local.val }
				ty.place = false
			}
			return ty
		case .Const_Param:
			if c.requirement != nil { c.requirement.parameter = true }
			ty := Ty{type = local.type, comptime = true, uniformity = .Const}
			if local.known { ty.val = local.val }
			return ty
		case .Context:
			return {type = local.type, place = true, space = .Thread, access = .Read, local = local, uniformity = .Thread}
		case .Type_Param, .Space_Param:
			error_at(c, id, "'%s' is a type, not a value", data.name)
		}
	case .Decls:
		decl := entity.decls[0]
		switch decl.kind {
		case .Const:
			resolve_decl(c, decl)
			ty := Ty{type = decl_type(c, decl), comptime = decl.comptime, val = decl.val, uniformity = .Const}
			return ty
		case .Fn: error_at(c, id, "'%s' is a function, call it", data.name)
		case .Feature: error_at(c, id, "'%s' is a feature, name one of its fields", data.name)
		case .Struct, .Enum, .Domain, .Alias: error_at(c, id, "'%s' is a type, not a value", data.name)
		}
	case .Module: error_at(c, id, "'%s' is a module, not a value", data.name)
	case .None: error_at(c, id, "unknown name '%s'", data.name)
	}
	return poison_ty(c)
}

@(private = "file")
check_selector :: proc(c: ^Checker, id: Node_Id, data: Selector, ctx: Expr_Ctx) -> Ty {
	if ctx.want == 0 {
		error_at(c, id, "cannot tell which enum '.%s' belongs to", data.name)
		return poison_ty(c)
	}
	if is_poison(c, ctx.want) { return poison_ty(c) }
	enum_type, ok := ir.type_get(c.types, ctx.want).(ir.Enum)
	if !ok {
		error_at(c, id, "'.%s' is an enumerator, but %s is not an enum", data.name, type_string(c, ctx.want))
		return poison_ty(c)
	}
	for member in enum_type.members {
		if ir.name_get(c.module, member.name) == data.name {
			return {type = ctx.want, comptime = true, val = const_int(i128(member.value)), uniformity = .Const}
		}
	}
	error_at(c, id, "'%s' has no enumerator '.%s'", type_string(c, ctx.want), data.name)
	return poison_ty(c)
}

// ---- coercion ----

// coerce makes an expression have a type: an untyped literal takes it, and
// anything else must already have it.
coerce :: proc(c: ^Checker, node: Node_Id, ty: Ty, target: ir.Type_Id) -> Ty {
	if is_poison(c, target) || is_poison(c, ty.type) { return poison_ty(c) }
	if ty.lit != .None {
		fits, in_range := lit_fits(c, ty, target)
		if !fits {
			error_at(c, node, "expected %s, found %s literal", type_string(c, target), lit_name(ty.lit))
			return poison_ty(c)
		}
		if !in_range {
			error_at(c, node, "the literal %v does not fit %s", ty.val.i, type_string(c, target))
			return poison_ty(c)
		}
		scalar, _, _ := type_shape(c, target)
		result := ty
		result.lit, result.type, result.bitwise = .None, target, false
		if ty.bitwise && result.val.kind == .Int { result.val = const_int(wrap_int(shape_of_scalar(scalar), result.val.i)) }
		if ir.scalar_info(scalar).class == .Float && ty.val.kind == .Int { result.val = const_float(f64(ty.val.i)) }
		if result.val.kind == .Float { result.val = const_float(round_float(scalar, result.val.f)) }
		retype(c, node, ty, target)
		return result
	}
	if ty.type == target { return ty }
	error_at(c, node, "expected %s, found %s", type_string(c, target), type_string(c, ty.type))
	return poison_ty(c)
}

lit_name :: proc(kind: Lit_Kind) -> string {
	switch kind {
	case .Int: return "integer"
	case .Float: return "float"
	case .Bool: return "bool"
	case .None: return "typed"
	}
	return ""
}

// retype gives the nodes of an untyped literal expression their final type, and
// fixes a literal variable the expression read.
retype :: proc(c: ^Checker, node: Node_Id, ty: Ty, target: ir.Type_Id) {
	if ty.local != nil && ty.local.lit != .None {
		local := ty.local
		local.lit, local.type = .None, target
		if c.env == &c.r.env {
			for use in local.uses { c.r.types[use] = target }
			c.r.types[local.node] = target
		}
		return
	}
	retype_tree(c, node, target)
}

@(private = "file")
retype_tree :: proc(c: ^Checker, node: Node_Id, target: ir.Type_Id) {
	if node == NIL { return }
	if c.env == &c.r.env { c.r.types[node] = target }
	#partial switch data in c.ast.nodes[node].data {
	case Unary:
		if data.op == .Sub || data.op == .BNot { retype_tree(c, data.operand, target) }
	case Binary:
		#partial switch data.op {
		case .Add, .Sub, .Mul, .Div, .Mod, .BAnd, .BOr, .BXor, .Pow:
			retype_tree(c, data.lhs, target)
			retype_tree(c, data.rhs, target)
		case .LShift, .RShift: retype_tree(c, data.lhs, target)
		}
	case Conditional:
		retype_tree(c, data.then, target)
		retype_tree(c, data.else_, target)
	case Ident:
		entity := lookup(c, data.name)
		if entity.kind == .Local && entity.local.kind == .Var && entity.local.lit != .None {
			local := entity.local
			local.lit, local.type = .None, target
			if c.env == &c.r.env {
				for use in local.uses { c.r.types[use] = target }
				c.r.types[local.node] = target
			}
		}
	}
}

// ---- operators ----

@(private = "file")
check_unary :: proc(c: ^Checker, id: Node_Id, data: Unary) -> Ty {
	operand := check_expr(c, data.operand)
	if is_poison(c, operand.type) { return operand }
	scalar, lanes, ok := type_shape(c, operand.type)
	if !ok {
		error_at(c, id, "cannot apply '%s' to %s", token_name(data.op), type_string(c, operand.type))
		return poison_ty(c)
	}
	class := ir.scalar_info(scalar).class
	result := operand
	result.place, result.read_only, result.local = false, false, nil
	if data.op == .BNot && operand.lit == .Int { result.bitwise = true }
	#partial switch data.op {
	case .Sub:
		if operand.lit == .Bool || class == .Bool || class == .Uint {
			error_at(c, id, "cannot negate %s", type_string(c, operand.type) if operand.lit == .None else "a literal")
			return poison_ty(c)
		}
	case .LNot:
		if operand.lit != .None && operand.lit != .Bool || operand.lit == .None && class != .Bool {
			error_at(c, id, "'!' needs a boolean, found %s", type_string(c, operand.type))
			return poison_ty(c)
		}
	case .BNot:
		if operand.lit == .Float || operand.lit == .Bool || (operand.lit == .None && class != .Sint && class != .Uint) {
			error_at(c, id, "'~' needs an integer, found %s", type_string(c, operand.type))
			return poison_ty(c)
		}
	case .Any, .All:
		if operand.lit != .None || class != .Bool || lanes == 0 {
			error_at(c, id, "'%s' needs a boolean vector, found %s", token_name(data.op), type_string(c, operand.type))
			return poison_ty(c)
		}
		return {type = c.b32_type, uniformity = operand.uniformity}
	case:
		error_at(c, id, "unknown operator")
		return poison_ty(c)
	}
	if operand.val.kind == .Spec && lanes == 0 {
		// A specialization constant stays a constant operand: the emitted
		// instruction reads the OpSpecConstant, not a folded value.
		result.val = {}
		return result
	}
	if operand.val.kind == .Sym && lanes == 0 {
		// A symbolic (feature) operand has no concrete value to fold with:
		// its Const_Val lanes are zero, so folding here would silently
		// treat it as 0. `!` on a boolean feature becomes a symbolic Not
		// for the linker to evaluate; other unary ops on a symbolic
		// operand stay unfolded so the emitter emits the instruction on
		// the (later resolved) constant instead of the bare operand.
		if data.op == .LNot {
			result.val = make_symbolic(c, .Not, operand, operand, result.type)
		} else {
			result.val = {}
		}
		return result
	}
	if operand.comptime && lanes == 0 && operand.val.kind != .None {
		shape := shape_of_scalar(scalar) if operand.lit == .None else Fold_Shape{class = class_of_lit(operand.lit)}
		if folded, folds := fold_scalar_unary(data.op, operand.val, shape); folds {
			if operand.lit == .None && class == .Float { folded.f = round_float(scalar, folded.f) }
			result.val = folded
		}
	} else if lanes != 0 {
		result.val = {}
	}
	return result
}

class_of_lit :: proc(kind: Lit_Kind) -> ir.Scalar_Class {
	switch kind {
	case .Float: return .Float
	case .Bool: return .Bool
	case .Int, .None: return .Sint
	}
	return .Sint
}

@(private = "file")
check_ref :: proc(c: ^Checker, id: Node_Id, data: Ref) -> Ty {
	operand := check_expr(c, data.operand)
	if is_poison(c, operand.type) { return operand }
	if ref, ok := ir.type_get(c.types, operand.type).(ir.Ref); ok {
		return {type = operand.type, uniformity = .Thread, comptime = false, space = ref.space}
	}
	if !operand.place {
		error_at(c, id, "'&' needs a variable or a part of one")
		return poison_ty(c)
	}
	if operand.lit != .None {
		// Taking a reference fixes the type of a literal variable.
		operand = coerce(c, data.operand, operand, c.scalar_types[lit_fallback(operand.lit)])
	}
	type := ir.type_intern(c.types, ir.Ref{operand.type, operand.space, operand.access})
	if type == 0 {
		error_at(c, id, "cannot take a reference to %s", type_string(c, operand.type))
		return poison_ty(c)
	}
	return {type = type, uniformity = .Thread}
}

// operand_scalar returns the scalar a typed operand computes with.
operand_scalar :: proc(c: ^Checker, ty: Ty) -> (ir.Scalar, int, bool) {
	if ty.lit != .None { return lit_fallback(ty.lit), 0, true }
	if mat, ok := ir.type_get(c.types, ty.type).(ir.Matrix); ok {
		scalar, is_scalar := type_scalar(c, mat.element)
		return scalar, 4, is_scalar
	}
	return type_shape(c, ty.type)
}

@(private = "file")
is_selector :: proc(c: ^Checker, id: Node_Id) -> bool {
	_, ok := c.ast.nodes[id].data.(Selector)
	return ok
}

@(private = "file")
check_binary :: proc(c: ^Checker, id: Node_Id, data: Binary) -> Ty {
	lhs, rhs: Ty
	if is_selector(c, data.lhs) && !is_selector(c, data.rhs) {
		rhs = check_expr(c, data.rhs)
		lhs = check_expr(c, data.lhs, {want = rhs.type})
	} else {
		lhs = check_expr(c, data.lhs)
		rhs = check_expr(c, data.rhs, {want = lhs.type})
	}
	if is_poison(c, lhs.type) || is_poison(c, rhs.type) { return poison_ty(c) }
	uniformity := max_uniformity(lhs.uniformity, rhs.uniformity)
	op := data.op
	#partial switch op {
	case .LAnd, .LOr: return check_logic(c, id, data, lhs, rhs, uniformity)
	case .LShift, .RShift: return check_shift(c, id, data, lhs, rhs, uniformity)
	case .At, .Pow:
		if op == .At {
			error_at(c, id, "the '@' operator is not supported yet")
			return poison_ty(c)
		}
	case .Add, .Sub, .Mul, .Div, .Mod, .BAnd, .BOr, .BXor, .Eq, .Ne, .Lt, .Leq, .Gt, .Geq:
	case:
		error_at(c, id, "unknown operator '%s'", token_name(op))
		return poison_ty(c)
	}
	compare := token_has(op, .Compare)
	left, right, result_type, ok := harmonize(c, id, data, lhs, rhs, op)
	if !ok { return poison_ty(c) }
	both_lit := left.lit != .None && right.lit != .None
	if (op == .Eq || op == .Ne) && left.type == right.type && (left.val.kind == .Sym || right.val.kind == .Sym) {
		return compare_values(c, id, op, left, right, result_type, uniformity)
	}
	if enum_type, is_enum := ir.type_get(c.types, result_type).(ir.Enum); is_enum {
		_ = enum_type
		if op != .Eq && op != .Ne {
			error_at(c, id, "cannot apply '%s' to an enum", token_name(op))
			return poison_ty(c)
		}
		return compare_values(c, id, op, left, right, result_type, uniformity)
	}
	scalar, lanes, shaped := operand_scalar(c, left if left.lit == .None else right)
	if !shaped {
		error_at(c, id, "cannot apply '%s' to %s", token_name(op), type_string(c, result_type))
		return poison_ty(c)
	}
	if both_lit { scalar = lit_fallback(left.lit if left.lit != .Bool || right.lit == .Bool else right.lit) }
	class := ir.scalar_info(scalar).class
	if both_lit && (left.lit == .Float || right.lit == .Float) { class = .Float }
	_, is_matrix := ir.type_get(c.types, result_type).(ir.Matrix)
	#partial switch op {
	case .Add, .Sub, .Mul, .Div, .Mod, .Pow:
		if class == .Bool {
			error_at(c, id, "cannot apply '%s' to booleans", token_name(op))
			return poison_ty(c)
		}
	case .BAnd, .BOr, .BXor:
		if class == .Float || (left.lit == .Float || right.lit == .Float) {
			error_at(c, id, "cannot apply '%s' to %s", token_name(op), type_string(c, result_type))
			return poison_ty(c)
		}
	case .Lt, .Leq, .Gt, .Geq:
		if class == .Bool {
			error_at(c, id, "cannot order booleans")
			return poison_ty(c)
		}
	case .Eq, .Ne:
	case:
	}
	if is_matrix && compare { error_at(c, id, "cannot compare matrices"); return poison_ty(c) }
	if (op == .Div || op == .Mod) && class != .Float && right.comptime && right.val.kind == .Int && right.val.i == 0 {
		error_at(c, id, "division by zero in a constant expression")
		return poison_ty(c)
	}
	result := Ty{type = result_type, comptime = left.comptime && right.comptime, uniformity = uniformity}
	if both_lit {
		result.lit = .Float if (left.lit == .Float || right.lit == .Float) else left.lit
		result.type = c.scalar_types[lit_fallback(result.lit)]
		result.bitwise = left.bitwise || right.bitwise
	}
	if compare {
		result.lit = .None
		result.type = c.b32_type
		if lanes != 0 && !both_lit && !is_matrix { result.type = ir.type_intern(c.types, ir.Vector{c.b32_type, u8(lanes)}) }
	}
	if result.comptime && left.val.kind != .None && right.val.kind != .None && lanes == 0 && !is_matrix {
		shape := shape_of_scalar(scalar) if !both_lit else Fold_Shape{class = class}
		if left.lit == .None || right.lit == .None { shape = shape_of_scalar(scalar) }
		if both_lit && class != .Float && (left.lit == .Float || right.lit == .Float) { shape.class = .Float }
		value, err := fold_scalar_binary(op, left.val, right.val, shape, scalar if left.lit == .None || right.lit == .None else nil)
		switch err {
		case .None: result.val = value
		case .Div_Zero: error_at(c, id, "division by zero in a constant expression"); return poison_ty(c)
		case .Shift_Range, .Invalid:
		}
	}
	return result
}

// harmonize brings two operands to one type: an untyped literal takes the
// other side's scalar, and a scalar widens to a vector.
@(private = "file")
harmonize :: proc(c: ^Checker, id: Node_Id, data: Binary, lhs, rhs: Ty, op: Token_Kind) -> (left, right: Ty, type: ir.Type_Id, ok: bool) {
	left, right = lhs, rhs
	if lhs.lit != .None && rhs.lit != .None {
		if (lhs.lit == .Bool) != (rhs.lit == .Bool) {
			error_at(c, id, "cannot mix a %s and a %s literal", lit_name(lhs.lit), lit_name(rhs.lit))
			return
		}
		return lhs, rhs, c.scalar_types[lit_fallback(.Float if (lhs.lit == .Float || rhs.lit == .Float) else lhs.lit)], true
	}
	if lhs.lit != .None || rhs.lit != .None {
		lit_side, typed := lhs, rhs
		if rhs.lit != .None { lit_side, typed = rhs, lhs }
		lit_node := data.lhs if lhs.lit != .None else data.rhs
		scalar, _, shaped := type_shape(c, typed.type)
		element := c.scalar_types[scalar]
		if mat, is_matrix := ir.type_get(c.types, typed.type).(ir.Matrix); is_matrix {
			element, shaped = mat.element, true
		}
		if !shaped {
			if _, is_enum := ir.type_get(c.types, typed.type).(ir.Enum); is_enum {
				error_at(c, id, "cannot mix an enum and a literal")
			} else {
				error_at(c, id, "cannot apply '%s' to %s and a literal", token_name(op), type_string(c, typed.type))
			}
			return
		}
		coerced := coerce(c, lit_node, lit_side, element)
		if is_poison(c, coerced.type) { return }
		if lhs.lit != .None { left = coerced } else { right = coerced }
		return left, right, typed.type, true
	}
	if lhs.type == rhs.type { return lhs, rhs, lhs.type, true }
	ls, ll, lok := type_shape(c, lhs.type)
	rs, rl, rok := type_shape(c, rhs.type)
	if lok && rok && ls == rs {
		if ll == 0 && rl != 0 { return lhs, rhs, rhs.type, true }
		if ll != 0 && rl == 0 { return lhs, rhs, lhs.type, true }
	}
	if op == .Mul || op == .Div {
		if product, matrix_ok := matrix_product(c, lhs.type, rhs.type); matrix_ok { return lhs, rhs, product, true }
	}
	error_at(c, id, "cannot apply '%s' to %s and %s", token_name(op), type_string(c, lhs.type), type_string(c, rhs.type))
	return
}

// matrix_product types `matrix * vector`, `vector * matrix` and `matrix * matrix`.
@(private = "file")
matrix_product :: proc(c: ^Checker, a, b: ir.Type_Id) -> (ir.Type_Id, bool) {
	left, left_matrix := ir.type_get(c.types, a).(ir.Matrix)
	right, right_matrix := ir.type_get(c.types, b).(ir.Matrix)
	switch {
	case left_matrix && right_matrix:
		if left.element != right.element || left.columns != right.rows { return 0, false }
		return ir.type_intern(c.types, ir.Matrix{left.element, right.columns, left.rows}), true
	case left_matrix:
		vector, ok := ir.type_get(c.types, b).(ir.Vector)
		if !ok || vector.element != left.element || vector.lanes != left.columns { return 0, false }
		return ir.type_intern(c.types, ir.Vector{left.element, left.rows}), true
	case right_matrix:
		vector, ok := ir.type_get(c.types, a).(ir.Vector)
		if !ok || vector.element != right.element || vector.lanes != right.rows { return 0, false }
		return ir.type_intern(c.types, ir.Vector{right.element, right.columns}), true
	}
	return 0, false
}

@(private = "file")
compare_values :: proc(c: ^Checker, id: Node_Id, op: Token_Kind, lhs, rhs: Ty, type: ir.Type_Id, uniformity: ir.Uniformity) -> Ty {
	result := Ty{type = c.b32_type, comptime = lhs.comptime && rhs.comptime, uniformity = uniformity}
	if !result.comptime { return result }
	if lhs.val.kind == .Sym || rhs.val.kind == .Sym {
		result.val = make_symbolic(c, .Equal if op == .Eq else .Not_Equal, lhs, rhs, type)
		return result
	}
	if lhs.val.kind == .Spec || rhs.val.kind == .Spec { return result }
	if lhs.val.kind != .None && rhs.val.kind != .None {
		equal := lhs.val.i == rhs.val.i
		result.val = const_bool(equal if op == .Eq else !equal)
	}
	return result
}

// make_symbolic builds a feature expression, which stays symbolic until the
// features have values.
make_symbolic :: proc(c: ^Checker, op: ir.Feature_Op, lhs, rhs: Ty, type: ir.Type_Id) -> Const_Val {
	left := const_id(c, lhs.val, lhs.type if lhs.type != 0 else type)
	expr := ir.Feature_Expr{op = op}
	expr.operands[0] = left
	if op != .Not {
		expr.operands[1] = const_id(c, rhs.val, rhs.type if rhs.type != 0 else type)
	}
	if expr.operands[0] == 0 || (op != .Not && expr.operands[1] == 0) { return {} }
	return {kind = .Sym, sym = ir.feature_expr_intern(&c.module.constants, expr)}
}

@(private = "file")
check_logic :: proc(c: ^Checker, id: Node_Id, data: Binary, lhs, rhs: Ty, uniformity: ir.Uniformity) -> Ty {
	for side, i in ([2]Ty{lhs, rhs}) {
		node := data.lhs if i == 0 else data.rhs
		bool_like := side.lit == .Bool || (side.lit == .None && is_bool_shape(c, side.type))
		if !bool_like {
			error_at(c, node, "'%s' needs booleans, found %s", token_name(data.op), type_string(c, side.type))
			return poison_ty(c)
		}
	}
	left, right := lhs, rhs
	if left.lit != .None && right.lit == .None { left = coerce(c, data.lhs, left, right.type) }
	if right.lit != .None && left.lit == .None { right = coerce(c, data.rhs, right, left.type) }
	if left.lit == .None && right.lit == .None && left.type != right.type {
		// Features of different boolean widths still combine in a constant condition.
		both_scalar := is_bool_shape(c, left.type) && is_bool_shape(c, right.type)
		if !(both_scalar && left.comptime && right.comptime) {
			error_at(c, id, "cannot apply '%s' to %s and %s", token_name(data.op), type_string(c, left.type), type_string(c, right.type))
			return poison_ty(c)
		}
	}
	result := Ty{type = left.type if left.lit == .None else c.b32_type, comptime = left.comptime && right.comptime, uniformity = uniformity}
	if left.type != right.type { result.type = c.b32_type }
	if left.lit != .None { result.lit, result.type = .Bool, c.b32_type }
	if left.val.kind == .Sym || right.val.kind == .Sym {
		known, other := left, right
		if left.val.kind == .Sym { known, other = right, left }
		if known.val.kind == .Bool {
			// A known operand either decides the result or leaves the other.
			decides := (known.val.i != 0) == (data.op == .LOr)
			if decides {
				result.val = known.val
			} else if other.type == result.type {
				result.val = other.val
			} else {
				result.val = make_symbolic(c, .And if data.op == .LAnd else .Or, left, right, result.type)
			}
		} else if known.val.kind == .Sym || known.val.kind == .None {
			result.val = make_symbolic(c, .And if data.op == .LAnd else .Or, left, right, result.type)
		}
		result.comptime = left.comptime && right.comptime
		return result
	}
	if result.comptime && left.val.kind == .Bool && right.val.kind == .Bool {
		value, _ := fold_scalar_binary(data.op, left.val, right.val, {class = .Bool})
		result.val = value
	}
	return result
}

is_bool_shape :: proc(c: ^Checker, type: ir.Type_Id) -> bool {
	scalar, _, ok := type_shape(c, type)
	return ok && ir.scalar_info(scalar).class == .Bool
}

@(private = "file")
check_shift :: proc(c: ^Checker, id: Node_Id, data: Binary, lhs, rhs: Ty, uniformity: ir.Uniformity) -> Ty {
	integral :: proc(c: ^Checker, ty: Ty) -> bool {
		if ty.lit != .None { return ty.lit == .Int }
		scalar, _, ok := type_shape(c, ty.type)
		return ok && ir.scalar_info(scalar).class in (bit_set[ir.Scalar_Class]{.Sint, .Uint})
	}
	if !integral(c, lhs) || !integral(c, rhs) {
		error_at(c, id, "'%s' needs integers, found %s and %s", token_name(data.op), type_string(c, lhs.type), type_string(c, rhs.type))
		return poison_ty(c)
	}
	left, right := lhs, rhs
	scalar, _, _ := type_shape(c, lhs.type)
	bits := ir.scalar_info(scalar).bits if lhs.lit == .None else u8(0)
	if rhs.lit != .None && lhs.lit == .None {
		element := c.scalar_types[scalar]
		right = coerce(c, data.rhs, rhs, element)
		if is_poison(c, right.type) { return poison_ty(c) }
	}
	if right.comptime && right.val.kind == .Int && bits != 0 && (right.val.i < 0 || right.val.i >= i128(bits)) {
		error_at(c, id, "shifting by %v is out of range for %s, which has %d bits", right.val.i, type_string(c, lhs.type), bits)
		return poison_ty(c)
	}
	result := Ty{type = left.type, lit = left.lit, comptime = left.comptime && right.comptime, uniformity = uniformity}
	if result.comptime && left.val.kind == .Int && right.val.kind == .Int {
		shape := shape_of_scalar(scalar) if lhs.lit == .None else Fold_Shape{class = .Sint}
		if value, err := fold_scalar_binary(data.op, left.val, right.val, shape); err == .None {
			result.val = value
		} else if err == .Shift_Range {
			error_at(c, id, "shifting by %v is out of range", right.val.i)
			return poison_ty(c)
		}
	}
	return result
}

@(private = "file")
check_conditional :: proc(c: ^Checker, id: Node_Id, data: Conditional, ctx: Expr_Ctx) -> Ty {
	cond := check_expr(c, data.cond)
	then := check_expr(c, data.then, ctx)
	other := check_expr(c, data.else_, {want = then.type if then.lit == .None else ctx.want})
	if is_poison(c, cond.type) || is_poison(c, then.type) || is_poison(c, other.type) { return poison_ty(c) }
	if !(cond.lit == .Bool || (cond.lit == .None && is_bool_shape(c, cond.type))) {
		error_at(c, data.cond, "the condition of '?:' must be a boolean, found %s", type_string(c, cond.type))
		return poison_ty(c)
	}
	left, right := then, other
	switch {
	case left.lit != .None && right.lit != .None:
		if (left.lit == .Bool) != (right.lit == .Bool) {
			error_at(c, id, "the branches of '?:' differ: %s and %s literals", lit_name(left.lit), lit_name(right.lit))
			return poison_ty(c)
		}
		result := left
		result.place, result.local = false, nil
		if right.lit == .Float { result.lit, result.type = .Float, right.type }
		result.comptime, result.val = false, {}
		result.uniformity = max(cond.uniformity, max(left.uniformity, right.uniformity))
		return result
	case left.lit != .None: left = coerce(c, data.then, left, right.type)
	case right.lit != .None: right = coerce(c, data.else_, right, left.type)
	}
	if is_poison(c, left.type) || is_poison(c, right.type) { return poison_ty(c) }
	if left.type != right.type {
		error_at(c, id, "the branches of '?:' differ: %s and %s", type_string(c, left.type), type_string(c, right.type))
		return poison_ty(c)
	}
	result := Ty{type = left.type, uniformity = max(cond.uniformity, max(left.uniformity, right.uniformity))}
	if cond.comptime && cond.val.kind == .Bool && left.comptime && right.comptime {
		result.comptime = true
		result.val = left.val if cond.val.i != 0 else right.val
	}
	return result
}

@(private = "file")
check_cast :: proc(c: ^Checker, id: Node_Id, data: Cast) -> Ty {
	target := resolve_type(c, data.type)
	operand := check_expr(c, data.expr)
	if is_poison(c, target) || is_poison(c, operand.type) { return poison_ty(c) }
	source := operand.type
	if operand.lit != .None { source = c.scalar_types[lit_fallback(operand.lit)] }
	source_scalar, source_lanes, source_ok := type_shape(c, source)
	target_scalar, target_lanes, target_ok := type_shape(c, target)
	if enum_type, is_enum := ir.type_get(c.types, source).(ir.Enum); is_enum {
		source_scalar, source_ok = type_scalar(c, enum_type.base)
		source_lanes = 0
	}
	if enum_type, is_enum := ir.type_get(c.types, target).(ir.Enum); is_enum {
		target_scalar, target_ok = type_scalar(c, enum_type.base)
		target_lanes = 0
	}
	if !source_ok || !target_ok || source_lanes != target_lanes {
		if source != target || operand.lit != .None {
			error_at(c, id, "cannot cast %s to %s", type_string(c, source), type_string(c, target))
			return poison_ty(c)
		}
	}
	result := Ty{type = target, comptime = operand.comptime, uniformity = operand.uniformity}
	if operand.lit != .None { retype(c, data.expr, operand, source) }
	if operand.comptime && operand.val.kind != .None && target_lanes == 0 && source_lanes == 0 {
		if folded, ok := fold_cast(operand.val, target_scalar); ok { result.val = folded }
	}
	_ = source_scalar
	return result
}

// ---- access ----

// deref looks through a reference. A reference is a place of its target.
deref :: proc(c: ^Checker, ty: Ty) -> Ty {
	if ref, ok := ir.type_get(c.types, ty.type).(ir.Ref); ok {
		return {type = ref.target, place = true, space = ref.space, access = ref.access, uniformity = max(ty.uniformity, .Thread), local = ty.local}
	}
	return ty
}

@(private = "file")
check_index :: proc(c: ^Checker, id: Node_Id, data: Index) -> Ty {
	base := deref(c, check_expr(c, data.base))
	indices := ast_list(c.ast, data.indices)
	if is_poison(c, base.type) {
		for index in indices { check_expr(c, index) }
		return poison_ty(c)
	}
	if len(indices) != 1 {
		error_at(c, id, "an index takes exactly one value")
		return poison_ty(c)
	}
	index := check_expr(c, indices[0], {want = c.u32_type})
	if is_poison(c, index.type) { return poison_ty(c) }
	scalar, lanes, shaped := type_shape(c, index.type)
	if index.lit != .None { scalar, lanes, shaped = .U32, 0, index.lit == .Int }
	if !shaped || lanes != 0 || ir.scalar_info(scalar).class not_in (bit_set[ir.Scalar_Class]{.Sint, .Uint}) {
		error_at(c, indices[0], "an index must be an integer, found %s", type_string(c, index.type) if index.lit == .None else "a literal")
		return poison_ty(c)
	}
	if index.lit != .None { index = coerce(c, indices[0], index, c.u32_type) }
	element: ir.Type_Id
	count: u64
	counted := false
	switch data in ir.type_get(c.types, base.type) {
	case ir.Array:
		element = data.element
		count, counted = data.count.(u64)
	case ir.Vector:
		element = data.element
		count, counted = u64(data.lanes), true
	case ir.Matrix:
		element = ir.type_intern(c.types, ir.Vector{data.element, data.rows})
		count, counted = u64(data.columns), true
	case ir.Scalar, ir.Ref, ir.Resource, ir.Struct, ir.Enum, ir.Domain, ir.Generic_Param, ir.Signature, ir.Void, ir.Poison,
	     ir.Generic_Vector, ir.Generic_Matrix, ir.Generic_Ref:
		error_at(c, id, "cannot index %s", type_string(c, base.type))
		return poison_ty(c)
	case nil: return poison_ty(c)
	}
	if counted && index.comptime && index.val.kind == .Int && (index.val.i < 0 || index.val.i >= i128(count)) {
		error_at(c, indices[0], "index %v is out of range for a length of %d", index.val.i, count)
		return poison_ty(c)
	}
	result := base
	result.type, result.lit, result.comptime, result.val = element, .None, false, {}
	result.uniformity = max(base.uniformity, index.uniformity)
	if base.val.kind == .Agg && index.comptime && index.val.kind == .Int && int(index.val.i) < len(base.val.items) {
		result.val = base.val.items[index.val.i]
		result.comptime = result.val.kind != .None
		if result.comptime { result.uniformity = .Const }
	}
	return result
}

// swizzle_indices reads `xyzw` or `rgba` names.
swizzle_indices :: proc(name: string) -> (indices: [4]u8, count: int, ok: bool) {
	if len(name) == 0 || len(name) > 4 { return }
	sets := [2]string{"xyzw", "rgba"}
	for set in sets {
		match := true
		for char, i in transmute([]u8)name {
			found := -1
			for letter, at in transmute([]u8)set {
				if letter == char { found = at }
			}
			if found < 0 { match = false; break }
			indices[i] = u8(found)
		}
		if match { return indices, len(name), true }
	}
	return
}

@(private = "file")
check_field :: proc(c: ^Checker, id: Node_Id, data: Field_Expr) -> Ty {
	// `Feature.Field` names a feature, which is not a value in scope.
	if ident, is_ident := c.ast.nodes[data.base].data.(Ident); is_ident {
		entity := lookup(c, ident.name)
		if entity.kind == .Decls && entity.decls[0].kind == .Feature { return check_feature_field(c, id, entity.decls[0], data.name) }
	}
	base_value := check_expr(c, data.base)
	base := deref(c, base_value)
	if is_poison(c, base.type) { return poison_ty(c) }
	#partial switch type_data in ir.type_get(c.types, base.type) {
	case ir.Struct:
		for field, index in type_data.fields {
			if ir.name_get(c.module, field.name) != data.name { continue }
			result := base
			result.type, result.comptime, result.val, result.lit = field.type, false, {}, .None
			if space, bound := field_space(c, type_data.identity, index); bound {
				result.space, result.access = space, space_access(space)
			}
			if kind, ok := field.context_kind.?; ok {
				result.uniformity = ir.context_info(kind).uniformity
				result.read_only = true
				if kind == .Workgroup_Size && base.local != nil && base.local.kind == .Context && c.fn != nil && c.fn.stage == ir.Stage.Compute {
					result.val, result.comptime = workgroup_size_value(c.fn.decl.attrs.size)
					if result.comptime { result.uniformity = .Const }
				}
			}
			return result
		}
		if data.name == "workgroup" && base.local != nil && base.local.kind == .Context {
			dispatch := lookup(c, "std::Dispatch")
			group := lookup(c, "std::WorkGroup")
			if dispatch.kind == .Decls && group.kind == .Decls && base.type == decl_type(c, dispatch.decls[0]) {
				base.type = decl_type(c, group.decls[0])
				return base
			}
		}
		error_at(c, id, "%s has no field '%s'", type_string(c, base.type), data.name)
		return poison_ty(c)
	case ir.Vector:
		indices, count, ok := swizzle_indices(data.name)
		if !ok {
			error_at(c, id, "'%s' is not a swizzle of %s", data.name, type_string(c, base.type))
			return poison_ty(c)
		}
		for i in 0 ..< count {
			if indices[i] >= type_data.lanes {
				error_at(c, id, "'%s' reads a lane that %s does not have", data.name, type_string(c, base.type))
				return poison_ty(c)
			}
		}
		result := base
		result.lit, result.comptime, result.val = .None, false, {}
		result.type = type_data.element if count == 1 else ir.type_intern(c.types, ir.Vector{type_data.element, u8(count)})
		for i in 0 ..< count {
			for j in i + 1 ..< count {
				if indices[i] == indices[j] { result.read_only = true }
			}
		}
		if base.val.kind == .Agg {
			result.comptime = true
			if count == 1 {
				result.val = base.val.items[indices[0]]
				result.comptime = result.val.kind != .None
			} else {
				items := make([]Const_Val, count)
				for i in 0 ..< count {
					items[i] = base.val.items[indices[i]]
					result.comptime &&= items[i].kind != .None
				}
				result.val = {kind = .Agg, items = items}
			}
			if result.comptime { result.uniformity = .Const }
		}
		return result
	}
	error_at(c, id, "%s has no field '%s'", type_string(c, base.type), data.name)
	return poison_ty(c)
}

@(private = "file")
check_feature_field :: proc(c: ^Checker, id: Node_Id, decl: ^Decl, name: string) -> Ty {
	resolve_decl(c, decl)
	type := decl_type(c, decl)
	data, ok := ir.type_get(c.types, type).(ir.Struct)
	if !ok { return poison_ty(c) }
	for field, i in data.fields {
		if ir.name_get(c.module, field.name) != name { continue }
		feature := feature_id(c, decl, i, field.type, name)
		return {type = field.type, comptime = true, val = feature_value(c, feature), uniformity = .Const}
	}
	error_at(c, id, "feature '%s' has no field '%s'", decl.name, name)
	return poison_ty(c)
}

feature_value :: proc(c: ^Checker, feature: ir.Feature_Id) -> Const_Val {
	expr := ir.feature_expr_intern(&c.module.constants, {op = .Feature, feature = feature})
	return {kind = .Sym, sym = expr}
}

// ---- compound literals ----

@(private = "file")
check_compound :: proc(c: ^Checker, id: Node_Id, data: Compound, ctx: Expr_Ctx) -> Ty {
	type := ctx.want
	if data.type != NIL { type = resolve_type(c, data.type) }
	items := ast_list(c.ast, data.items)
	if type == 0 {
		error_at(c, id, "cannot tell the type of this '{...}'")
		return poison_ty(c)
	}
	if is_poison(c, type) {
		for item in items { check_compound_item(c, item) }
		return poison_ty(c)
	}
	result := Ty{type = type, comptime = true, uniformity = .Const}
	values := make([dynamic]Const_Val, context.temp_allocator)
	known := true
	add :: proc(result: ^Ty, values: ^[dynamic]Const_Val, known: ^bool, ty: Ty) {
		result.comptime &&= ty.comptime
		result.uniformity = max(result.uniformity, ty.uniformity)
		if ty.val.kind == .None || ty.val.kind == .Spec || !ty.comptime { known^ = false }
		append(values, ty.val)
	}
	switch data in ir.type_get(c.types, type) {
	case ir.Vector, ir.Matrix:
		vector, is_vector := ir.type_get(c.types, type).(ir.Vector)
		mat, _ := ir.type_get(c.types, type).(ir.Matrix)
		element := vector.element if is_vector else mat.element
		lanes := int(vector.lanes) if is_vector else int(mat.columns)
		inner := type if !is_vector else element
		if !is_vector { inner = ir.type_intern(c.types, ir.Vector{mat.element, mat.rows}) }
		constituents := 0
		first: Ty
		for item, at in items {
			ty := check_compound_item(c, item, inner)
			if at == 0 { first = ty }
			if is_poison(c, ty.type) { result.comptime = false; continue }
			if ty.lit != .None {
				ty = coerce(c, item, ty, inner if ty.lit != .None && is_vector else inner)
				if is_poison(c, ty.type) { continue }
			}
			if ty.type == inner {
				constituents += 1
				add(&result, &values, &known, ty)
				continue
			}
			if is_vector {
				if shape, sl, ok := type_shape(c, ty.type); ok && sl != 0 && shape == type_scalar_of(c, element) {
					constituents += sl
					known = false
					result.comptime &&= ty.comptime
					continue
				}
			}
			error_at(c, item, "expected %s, found %s", type_string(c, inner), type_string(c, ty.type))
		}
		if is_vector && len(items) == 1 {
			if first.type == type {
				error_at(c, id, "a vector of one constituent of the same type, as in '%s{{ %s {{...}} }}', is not allowed", type_string(c, type), type_string(c, type))
				return poison_ty(c)
			}
		}
		if is_vector && len(items) == 1 && constituents == 1 {
			// A scalar fills every lane.
			constituents = lanes
		}
		if constituents != lanes && !is_poison(c, result.type) {
			error_at(c, id, "%s takes %d values, found %d", type_string(c, type), lanes, constituents)
			return poison_ty(c)
		}
		if known && is_vector && len(values) == lanes { result.val = {kind = .Agg, items = values[:]} } else if known && len(values) == 1 && is_vector {
			filled := make([]Const_Val, lanes)
			for &slot in filled { slot = values[0] }
			result.val = {kind = .Agg, items = filled}
		}
	case ir.Array:
		for item in items {
			ty := check_compound_item(c, item, data.element)
			if is_poison(c, ty.type) { result.comptime = false; continue }
			ty = coerce(c, item, ty, data.element)
			if is_poison(c, ty.type) { continue }
			add(&result, &values, &known, ty)
		}
		if count, ok := data.count.(u64); ok && u64(len(items)) != count {
			error_at(c, id, "%s takes %d values, found %d", type_string(c, type), count, len(items))
			return poison_ty(c)
		}
		if known { result.val = {kind = .Agg, items = values[:]} }
	case ir.Struct:
		filled := make([]bool, len(data.fields), context.temp_allocator)
		slots := make([]Const_Val, len(data.fields))
		next := 0
		for item in items {
			value_node, field_index := item, -1
			if pair, is_pair := c.ast.nodes[item].data.(Key_Value); is_pair {
				selector, is_selector := c.ast.nodes[pair.key].data.(Selector)
				if !is_selector {
					error_at(c, pair.key, "a field is named '.name = value'")
					continue
				}
				for field, i in data.fields {
					if ir.name_get(c.module, field.name) == selector.name { field_index = i }
				}
				if field_index < 0 {
					error_at(c, pair.key, "%s has no field '%s'", type_string(c, type), selector.name)
					check_compound_item(c, pair.value)
					continue
				}
				value_node = pair.value
			} else {
				for next < len(data.fields) && data.fields[next].context_kind != nil { next += 1 }
				field_index = next
				next += 1
				if field_index >= len(data.fields) {
					error_at(c, item, "too many values for %s", type_string(c, type))
					continue
				}
			}
			if filled[field_index] { error_at(c, item, "field '%s' is given twice", ir.name_get(c.module, data.fields[field_index].name)) }
			filled[field_index] = true
			field_type := data.fields[field_index].type
			ty := check_compound_item(c, value_node, field_type)
			if is_poison(c, ty.type) { result.comptime = false; continue }
			ty = coerce(c, value_node, ty, field_type)
			if is_poison(c, ty.type) { continue }
			result.comptime &&= ty.comptime
			result.uniformity = max(result.uniformity, ty.uniformity)
			slots[field_index] = ty.val
			if ty.val.kind == .None || ty.val.kind == .Spec || !ty.comptime { known = false }
		}
		for field, i in data.fields {
			if !filled[i] && field.context_kind == nil { known = false }
		}
		if known {
			packed := make([dynamic]Const_Val, context.temp_allocator)
			for field, i in data.fields {
				if field.context_kind == nil { append(&packed, slots[i]) }
			}
			result.val = {kind = .Agg, items = packed[:]}
			result.val.items = packed[:]
			stable := make([]Const_Val, len(packed))
			copy(stable, packed[:])
			result.val.items = stable
		}
	case ir.Scalar, ir.Ref, ir.Resource, ir.Enum, ir.Domain, ir.Generic_Param, ir.Signature, ir.Void, ir.Poison,
	     ir.Generic_Vector, ir.Generic_Matrix, ir.Generic_Ref:
		error_at(c, id, "%s cannot be built with '{...}'", type_string(c, type))
		return poison_ty(c)
	case nil: return poison_ty(c)
	}
	return result
}

type_scalar_of :: proc(c: ^Checker, type: ir.Type_Id) -> ir.Scalar {
	scalar, _ := type_scalar(c, type)
	return scalar
}

@(private = "file")
check_compound_item :: proc(c: ^Checker, id: Node_Id, want: ir.Type_Id = 0) -> Ty {
	if spread, ok := c.ast.nodes[id].data.(Spread); ok {
		error_at(c, id, "'...' is not supported in a compound literal yet")
		check_expr(c, spread.operand)
		return poison_ty(c)
	}
	return check_expr(c, id, {want = want})
}

// ---- calls ----

@(private = "file")
check_call :: proc(c: ^Checker, id: Node_Id, data: Call) -> Ty {
	args := make([dynamic]Arg, context.temp_allocator)
	arg_nodes := ast_list(c.ast, data.args)
	receiver: Maybe(Arg)
	name: string
	explicit: Node_Range
	decls: [dynamic]^Decl
	switch callee in c.ast.nodes[data.callee].data {
	case Ident:
		name, explicit = callee.name, callee.args
		entity := lookup(c, name)
		switch entity.kind {
		case .Decls:
			decls = entity.decls
			for decl in decls {
				if decl.kind != .Fn {
					error_at(c, data.callee, "'%s' is not a function", name)
					check_args(c, arg_nodes, &args)
					return poison_ty(c)
				}
			}
		case .Local:
			error_at(c, data.callee, "'%s' is not a function", name)
			check_args(c, arg_nodes, &args)
			return poison_ty(c)
		case .Module: error_at(c, data.callee, "'%s' is a module, not a function", name)
		case .None: error_at(c, data.callee, "unknown function '%s'", name)
		}
	case Field_Expr:
		name = callee.name
		base := check_expr(c, callee.base)
		receiver = Arg{node = callee.base, ty = base}
		entity := lookup(c, name)
		if entity.kind == .Decls { decls = entity.decls } else { error_at(c, data.callee, "unknown method '%s'", name) }
	case Poison, Root, Module, Import, Using, Fn, Param, With_Param, Generic, Struct, Field, Enum, Enumerator, Domain, Alias,
	     Const, Attributed, Attr, Binding, Pattern, Bit_Field, Let, Block, If, For, For_In, Const_If, Const_For, Return, Jump,
	     Assign, Expr_Stmt, Literal, Selector, Unary, Ref, Deref, Binary, Range, Conditional, Cast, Spread, Key_Value, Call,
	     Instance, Placeholder, Index, Compound, Pack, Type_Name, Type_Bracket, Type_Tuple, Type_Ref, Type_Function, Type_Space:
		error_at(c, data.callee, "this expression is not a function")
	}
	if recv, ok := receiver.?; ok { append(&args, recv) }
	check_args(c, arg_nodes, &args)
	if len(decls) == 0 { return poison_ty(c) }
	for arg in args {
		if !arg.open && arg.selector == "" && is_poison(c, arg.ty.type) { return poison_ty(c) }
	}
	explicit_types := make([]ir.Type_Id, explicit.count, context.temp_allocator)
	for arg, i in ast_list(c.ast, explicit) {
		explicit_types[i] = resolve_type(c, arg)
		if is_poison(c, explicit_types[i]) { return poison_ty(c) }
	}
	candidates := make([]Candidate, len(decls), context.temp_allocator)
	for decl, i in decls {
		resolve_decl(c, decl)
		candidates[i] = try_candidate(c, decl, args[:], explicit_types)
	}
	best, ambiguous := pick_overload(candidates)
	if best < 0 || ambiguous {
		report_overload(c, data.callee, name, args[:], candidates, ambiguous)
		return poison_ty(c)
	}
	cand := candidates[best]
	decl := cand.decl
	// The chosen overload gives each argument its type.
	uniformity := ir.Uniformity.Const
	for &arg, i in args {
		if arg.open { continue }
		param := cand.params[i]
		ty := arg.ty
		if arg.selector != "" { ty = check_expr(c, arg.node, {want = param}) }
		ty = coerce(c, arg.node, ty, param)
		if is_poison(c, ty.type) { continue }
		if cand.const_params[i] && !ty.comptime {
			error_at(c, arg.node, "this argument must be a constant: its parameter is 'const'")
		}
		uniformity = max(uniformity, ty.uniformity)
	}
	check_context_use(c, id, decl, name)
	if decl.attrs.intrinsic != .None { return fold_intrinsic(c, id, decl.attrs.intrinsic, explicit_types, cand) }
	if c.env == &c.r.env {
		c.r.callees[id] = {decl.env.module, decl, decl.func, cand.generic_args}
	}
	result := Ty{type = cand.ret if cand.ret != 0 else c.void_type, second = cand.second, uniformity = .Thread}
	if decl.attrs.opcode != nil { result.uniformity = max(uniformity, .Const) }
	return result
}

@(private = "file")
check_args :: proc(c: ^Checker, nodes: []Node_Id, args: ^[dynamic]Arg) {
	for node in nodes {
		#partial switch data in c.ast.nodes[node].data {
		case Placeholder: append(args, Arg{node = node, open = true})
		case Selector: append(args, Arg{node = node, selector = data.name})
		case Spread:
			error_at(c, node, "'...' is not valid in a call")
			append(args, Arg{node = node, ty = poison_ty(c)})
		case:
			append(args, Arg{node = node, ty = check_expr(c, node)})
		}
	}
}

@(private = "file")
report_overload :: proc(c: ^Checker, node: Node_Id, name: string, args: []Arg, candidates: []Candidate, ambiguous: bool) {
	short, _ := split_qualified(name)
	_ = short
	if ambiguous {
		error_at(c, node, "the call '%s(%s)' is ambiguous between %d overloads", name, args_string(c, args), len(candidates))
		return
	}
	if len(candidates) == 1 {
		error_at(c, node, "cannot call '%s(%s)': %s", name, args_string(c, args), candidates[0].reason)
		return
	}
	error_at(c, node, "no overload of '%s' takes (%s)", name, args_string(c, args))
	for cand in candidates {
		if cand.reason != "" && c.diagnostics != nil {
			span := ast_span(c.ast, node)
			ir.diagnostic_add(c.diagnostics, .Note, span, fmt.tprintf("candidate in '%s': %s", cand.decl.env.name, cand.reason))
			break
		}
	}
}

// check_context_use makes sure the caller can pass the contexts the callee
// takes with `with`.
@(private = "file")
check_context_use :: proc(c: ^Checker, id: Node_Id, decl: ^Decl, name: string) {
	if decl.env.ast == nil { return }
	saved := enter_env(c, decl.env)
	data := c.ast.nodes[decl.node].data.(Fn)
	needed := make([dynamic]ir.Type_Id, context.temp_allocator)
	quiet(c)
	for with_id in ast_list(c.ast, data.with) {
		if with, ok := c.ast.nodes[with_id].data.(With_Param); ok { append(&needed, resolve_type(c, with.type)) }
	}
	unquiet(c)
	leave_env(c, saved)
	for type in needed {
		if is_poison(c, type) { continue }
		found := false
		#reverse for frame in c.scopes {
			#reverse for local in frame.locals {
				if local.kind == .Context && local.type == type { found = true }
			}
		}
		if !found {
			error_at(c, id, "'%s' needs the context '%s' in the 'with' clause of the caller", name, type_string(c, type))
		}
	}
}

@(private = "file")
fold_intrinsic :: proc(c: ^Checker, id: Node_Id, intrinsic: ir.Intrinsic, explicit: []ir.Type_Id, cand: Candidate) -> Ty {
	result := Ty{type = c.u32_type, comptime = true, uniformity = .Const}
	if len(explicit) != 1 {
		names := ir.INTRINSIC_NAMES
		error_at(c, id, "'%s' takes its type as a generic argument: '%s![T]()'", names[intrinsic], names[intrinsic])
		return poison_ty(c)
	}
	type := explicit[0]
	switch intrinsic {
	case .Size_Of, .Align_Of:
		layout, err := ir.type_layout(c.types, type, .None)
		if err == .Symbolic { return result }
		if err != .None {
			error_at(c, id, "%s has no size", type_string(c, type))
			return poison_ty(c)
		}
		result.val = const_int(i128(layout.size if intrinsic == .Size_Of else layout.alignment))
	case .Count_Of:
		#partial switch data in ir.type_get(c.types, type) {
		case ir.Vector: result.val = const_int(i128(data.lanes))
		case ir.Array:
			if count, ok := data.count.(u64); ok { result.val = const_int(i128(count)) }
		case ir.Matrix: result.val = const_int(i128(data.columns))
		case ir.Generic_Param:
		case:
			error_at(c, id, "%s has no count", type_string(c, type))
			return poison_ty(c)
		}
	case .None:
	}
	return result
}
