package bento

import "../ir"
import "core:fmt"
import "core:strings"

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
			if local.known {
				ty.val = local.val
			} else if local.position != 0 && c.requirement == nil {
				expr := ir.Feature_Expr{op = .Const_Param, feature = ir.Feature_Id(local.position - 1)}
				if sym := ir.feature_expr_intern(&c.module.constants, expr); sym != 0 {
					ty.val = {kind = .Sym, sym = sym}
				}
			}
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
	if result.comptime && (left.val.kind == .Sym || right.val.kind == .Sym) && lanes == 0 && !is_matrix && class != .Float && class != .Bool {
		sym_op: ir.Feature_Op
		has_sym_op := true
		#partial switch op {
		case .Add: sym_op = .Add
		case .Sub: sym_op = .Sub
		case .Mul: sym_op = .Mul
		case .Div: sym_op = .Div
		case .Mod: sym_op = .Mod
		case .BAnd: sym_op = .Bit_And
		case .BOr: sym_op = .Bit_Or
		case .BXor: sym_op = .Bit_Xor
		case .Lt: sym_op = .Less
		case .Leq: sym_op = .Less_Equal
		case .Gt: sym_op = .Greater
		case .Geq: sym_op = .Greater_Equal
		case: has_sym_op = false
		}
		if has_sym_op && left.val.kind != .None && right.val.kind != .None {
			result.val = make_symbolic(c, sym_op, left, right, result.type)
			return result
		}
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

make_symbolic_select :: proc(c: ^Checker, cond, lhs, rhs: Ty, type: ir.Type_Id) -> Const_Val {
	cond_id := const_id(c, cond.val, cond.type)
	left := const_id(c, lhs.val, lhs.type if lhs.type != 0 else type)
	right := const_id(c, rhs.val, rhs.type if rhs.type != 0 else type)
	if cond_id == 0 || left == 0 || right == 0 { return {} }
	expr := ir.Feature_Expr{op = .Select, operands = {cond_id, left, right}}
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
		if cond.comptime && left.comptime && right.comptime {
			if cond.val.kind == .Bool {
				result.comptime = true
				result.val = left.val if cond.val.i != 0 else right.val
			} else if cond.val.kind == .Sym {
				target := ctx.want if ctx.want != 0 && !is_poison(c, ctx.want) else result.type
				left = coerce(c, data.then, left, target)
				right = coerce(c, data.else_, right, target)
				if !is_poison(c, left.type) && !is_poison(c, right.type) {
					result.lit = .None
					result.type = target
					result.comptime = true
					result.val = make_symbolic_select(c, cond, left, right, target)
				}
			}
		}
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
	if cond.comptime && left.comptime && right.comptime {
		if cond.val.kind == .Bool {
			result.comptime = true
			result.val = left.val if cond.val.i != 0 else right.val
		} else if cond.val.kind == .Sym {
			result.comptime = true
			result.val = make_symbolic_select(c, cond, left, right, left.type)
		}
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
	check_ref_overlap(c, id, decl, args[:], cand.params, cand.const_params, name)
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

@(private = "file")
Ref_Step_Kind :: enum u8 {
	Field,
	Const_Index,
	Swizzle,
	Dyn_Index,
}

@(private = "file")
Ref_Step :: struct {
	kind:  Ref_Step_Kind,
	name:  string,
	index: i128,
	mask:  u8,
}

@(private = "file")
Ref_Path :: struct {
	root:     ^Local,
	steps:    []Ref_Step,
	arg_idx:  int,
	arg_node: Node_Id,
	writable: bool,
}

@(private = "file")
Param_Usage :: struct {
	used:    bool,
	written: bool,
}

@(private = "file")
Const_Guard :: struct {
	ast:     ^AST,
	cond:    Node_Id,
	negated: bool,
}

@(private = "file")
Const_Arg_Val :: struct {
	kind:     enum u8 { None, Selector, Int, Bool },
	selector: string,
	int_val:  i128,
	bool_val: bool,
}

@(private = "file")
check_ref_overlap :: proc(
	c: ^Checker,
	call_id: Node_Id,
	decl: ^Decl,
	args: []Arg,
	params: []ir.Type_Id,
	const_params: []bool,
	name: string,
) {
	if c.env != &c.r.env || len(args) < 2 { return }
	paths := make([dynamic]Ref_Path, context.temp_allocator)
	for arg, i in args {
		if arg.open || i >= len(params) { continue }
		ref, is_ref := ir.type_get(c.types, params[i]).(ir.Ref)
		if !is_ref { continue }
		steps := make([dynamic]Ref_Step, context.temp_allocator)
		root, ok := build_ref_path(c, arg.node, &steps)
		if !ok || root == nil { continue }
		append(&paths, Ref_Path{root = root, steps = steps[:], arg_idx = i, arg_node = arg.node, writable = ref.access != .Read})
	}
	if len(paths) < 2 { return }

	// Fast check: only run callee usage/writability analysis if at least one
	// pair of reference paths actually overlaps.
	has_overlap := false
	for i in 0 ..< len(paths) {
		for j in i + 1 ..< len(paths) {
			if (paths[i].writable || paths[j].writable) && ref_paths_overlap(paths[i], paths[j]) {
				has_overlap = true
				break
			}
		}
		if has_overlap { break }
	}
	if !has_overlap { return }

	const_vals := make([]Const_Arg_Val, len(args), context.temp_allocator)
	for arg, i in args {
		if i < len(const_params) && const_params[i] && !arg.open {
			const_vals[i] = extract_const_arg_val(c, arg)
		}
	}
	guards := make([dynamic]Const_Guard, context.temp_allocator)
	if c.fn != nil && c.fn.decl != nil && c.fn.decl.env.ast == c.ast {
		find_const_guards(c.ast, c.fn.decl.node, call_id, &guards)
	}
	visited := make(map[^Decl]struct{}, context.temp_allocator)
	ir_visited := make(map[^ir.Function]struct{}, context.temp_allocator)
	usage := callee_param_usage(c, decl, len(args), const_vals, guards[:], &visited, &ir_visited)

	for i in 0 ..< len(paths) {
		ui := usage[paths[i].arg_idx] if paths[i].arg_idx < len(usage) else Param_Usage{true, paths[i].writable}
		if !ui.used { continue }
		wi := paths[i].writable && ui.written
		for j in i + 1 ..< len(paths) {
			uj := usage[paths[j].arg_idx] if paths[j].arg_idx < len(usage) else Param_Usage{true, paths[j].writable}
			if !uj.used { continue }
			wj := paths[j].writable && uj.written
			if !wi && !wj { continue }
			if ref_paths_overlap(paths[i], paths[j]) {
				error_at(c, paths[j].arg_node, "overlapping reference arguments in call to '%s' (at least one is writable)", name)
			}
		}
	}
}

@(private = "file")
extract_const_arg_val :: proc(c: ^Checker, arg: Arg) -> Const_Arg_Val {
	if arg.selector != "" { return {kind = .Selector, selector = arg.selector} }
	if arg.node != NIL {
		#partial switch d in c.ast.nodes[arg.node].data {
		case Selector: return {kind = .Selector, selector = d.name}
		case Literal:
			if d.kind == .True { return {kind = .Bool, bool_val = true} }
			if d.kind == .False { return {kind = .Bool, bool_val = false} }
		}
	}
	if arg.ty.comptime {
		if arg.ty.val.kind == .Int { return {kind = .Int, int_val = arg.ty.val.i} }
		if arg.ty.val.kind == .Bool { return {kind = .Bool, bool_val = arg.ty.val.i != 0} }
	}
	return {}
}

@(private = "file")
find_const_guards :: proc(ast: ^AST, cur, target: Node_Id, guards: ^[dynamic]Const_Guard) -> bool {
	if cur == NIL { return false }
	if cur == target { return true }
	switch d in ast.nodes[cur].data {
	case Fn:
		return find_const_guards(ast, d.body, target, guards)
	case Block:
		for stmt in ast_list(ast, d.stmts) {
			if find_const_guards(ast, stmt, target, guards) { return true }
		}
	case Const_If:
		append(guards, Const_Guard{ast = ast, cond = d.cond, negated = false})
		if find_const_guards(ast, d.then, target, guards) { return true }
		guards[len(guards) - 1].negated = true
		if find_const_guards(ast, d.else_, target, guards) { return true }
		pop(guards)
	case If:
		return find_const_guards(ast, d.then, target, guards) || find_const_guards(ast, d.else_, target, guards)
	case For:
		return find_const_guards(ast, d.body, target, guards)
	case For_In:
		return find_const_guards(ast, d.body, target, guards)
	case Const_For:
		return find_const_guards(ast, d.body, target, guards)
	case Let:
		return find_const_guards(ast, d.value, target, guards)
	case Return:
		for v in ast_list(ast, d.values) {
			if find_const_guards(ast, v, target, guards) { return true }
		}
	case Assign:
		return find_const_guards(ast, d.target, target, guards) || find_const_guards(ast, d.value, target, guards)
	case Expr_Stmt:
		return find_const_guards(ast, d.expr, target, guards)
	case Call:
		if find_const_guards(ast, d.callee, target, guards) { return true }
		for a in ast_list(ast, d.args) {
			if find_const_guards(ast, a, target, guards) { return true }
		}
	case Unary: return find_const_guards(ast, d.operand, target, guards)
	case Ref: return find_const_guards(ast, d.operand, target, guards)
	case Deref: return find_const_guards(ast, d.operand, target, guards)
	case Binary: return find_const_guards(ast, d.lhs, target, guards) || find_const_guards(ast, d.rhs, target, guards)
	case Conditional:
		return find_const_guards(ast, d.cond, target, guards) ||
		       find_const_guards(ast, d.then, target, guards) ||
		       find_const_guards(ast, d.else_, target, guards)
	case Cast: return find_const_guards(ast, d.expr, target, guards)
	case Index:
		if find_const_guards(ast, d.base, target, guards) { return true }
		for a in ast_list(ast, d.indices) {
			if find_const_guards(ast, a, target, guards) { return true }
		}
	case Field_Expr: return find_const_guards(ast, d.base, target, guards)
	case Compound:
		for a in ast_list(ast, d.items) {
			if find_const_guards(ast, a, target, guards) { return true }
		}
	case Key_Value: return find_const_guards(ast, d.value, target, guards)
	case Spread: return find_const_guards(ast, d.operand, target, guards)
	case Range: return find_const_guards(ast, d.lo, target, guards) || find_const_guards(ast, d.hi, target, guards)
	case Poison, Root, Module, Import, Using, Param, With_Param, Generic, Struct, Field, Enum, Enumerator, Domain, Alias, Const,
	     Attributed, Attr, Binding, Pattern, Bit_Field, Jump, Literal, Ident, Selector, Instance, Placeholder, Pack,
	     Type_Name, Type_Bracket, Type_Tuple, Type_Ref, Type_Function, Type_Space:
	}
	return false
}

@(private = "file")
callee_param_usage :: proc(
	c: ^Checker,
	decl: ^Decl,
	arg_count: int,
	const_vals: []Const_Arg_Val,
	guards: []Const_Guard,
	visited: ^map[^Decl]struct{},
	ir_visited: ^map[^ir.Function]struct{},
) -> []Param_Usage {
	usage := make([]Param_Usage, arg_count, context.temp_allocator)
	if op, has_op := decl.attrs.opcode.?; has_op {
		info := ir.op_info(op)
		#partial switch op {
		case .STORE, .IMGSTORE, .ATOMICSTORE, .ATOMICXCHG, .ATOMICCMPXCHG,
		     .ATOMICIADD, .ATOMICISUB, .ATOMICIMIN, .ATOMICUMIN, .ATOMICIMAX, .ATOMICUMAX,
		     .ATOMICBAND, .ATOMICBOR, .ATOMICBXOR, .ATOMICFADD, .ATOMICFMIN, .ATOMICFMAX:
			if arg_count > 0 { usage[0] = {true, true} }
			for i in 1 ..< arg_count { usage[i] = {true, false} }
		case .LOAD, .IMGLOAD, .ATOMICLOAD:
			for i in 0 ..< arg_count { usage[i] = {true, false} }
		case:
			w := info.effects != {}
			for i in 0 ..< arg_count { usage[i] = {true, w} }
		}
		return usage
	}
	if decl in visited {
		for i in 0 ..< arg_count { usage[i] = {true, true} }
		return usage
	}
	visited[decl] = {}
	defer delete_key(visited, decl)

	if decl.env.ast == nil {
		// IR-only imported function: inspect its IR body directly.
		if decl.env.module != nil && decl.func != 0 {
			if fn := ir.function_get(decl.env.module, decl.func); fn != nil && fn.definition == .Body {
				ir_param_usage(c, decl.env.module, fn, usage, ir_visited)
				return usage
			}
		}
		for i in 0 ..< arg_count { usage[i] = {true, true} }
		return usage
	}

	ast := decl.env.ast
	fn_data, is_fn := ast.nodes[decl.node].data.(Fn)
	if !is_fn {
		for i in 0 ..< arg_count { usage[i] = {true, true} }
		return usage
	}
	param_nodes := ast_list(ast, fn_data.params)
	param_names := make(map[string]int, len(param_nodes), context.temp_allocator)
	const_map := make(map[string]Const_Arg_Val, context.temp_allocator)
	for pnode, i in param_nodes {
		if p, ok := ast.nodes[pnode].data.(Param); ok {
			param_names[p.name] = i
			if i < len(const_vals) && const_vals[i].kind != .None {
				const_map[p.name] = const_vals[i]
			}
		}
	}
	scan_stmt_usage(c, decl.env, ast, fn_data.body, param_names, const_map, guards, usage, visited, ir_visited)
	return usage
}

@(private = "file")
ir_param_usage :: proc(c: ^Checker, mod: ^ir.Module, fn: ^ir.Function, usage: []Param_Usage, ir_visited: ^map[^ir.Function]struct{}) {
	if fn in ir_visited {
		for &u in usage { u = {true, true} }
		return
	}
	ir_visited[fn] = {}
	defer delete_key(ir_visited, fn)
	entry := ir.block_get(fn, fn.entry)
	if entry == nil { return }
	param_of :: proc(fn: ^ir.Function, entry: ^ir.Block, operand: ir.Operand) -> int {
		cur, is_val := operand.(ir.Value_Id)
		for steps := 0; is_val && steps <= len(fn.values); steps += 1 {
			def := ir.value_get(fn, cur)
			if def.inst == 0 {
				if def.block == fn.entry && def.param >= 0 && def.param < len(entry.params) {
					return def.param
				}
				return -1
			}
			inst := ir.inst_get(fn, def.inst)
			if inst == nil || inst.op != .ACCESS { return -1 }
			args, ok := ir.inst_operands(fn, inst^)
			if !ok || len(args) != 2 { return -1 }
			cur, is_val = args[0].(ir.Value_Id)
		}
		return -1
	}
	for &block in fn.blocks {
		for inst_id in block.instructions {
			inst := ir.inst_get(fn, inst_id)
			if inst == nil { continue }
			args, ok := ir.inst_operands(fn, inst^)
			if !ok { continue }
			if inst.op == .CALL || inst.op == .CALL_CONST {
				callee_id: ir.Func_Id
				args_start := 0
				if inst.op == .CALL && len(args) > 0 {
					callee_id, _ = args[0].(ir.Func_Id)
					args_start = 1
				} else if tpl, has_tpl := inst.template.?; has_tpl {
					callee_id = tpl.callee
				}
				if callee := ir.function_get(mod, callee_id); callee != nil {
					call_args := args[args_start:]
					if callee.definition == .Body {
						c_entry := ir.block_get(callee, callee.entry)
						if c_entry != nil {
							sub_usage := make([]Param_Usage, len(c_entry.params), context.temp_allocator)
							ir_param_usage(c, mod, callee, sub_usage, ir_visited)
							for arg, ai in call_args {
								if pi := param_of(fn, entry, arg); pi >= 0 && pi < len(usage) {
									if ai < len(sub_usage) {
										if sub_usage[ai].used { usage[pi].used = true }
										if sub_usage[ai].written { usage[pi].written = true }
									} else {
										usage[pi] = {true, true}
									}
								}
							}
							continue
						}
					} else if callee.definition == .External {
						raw_name := ir.name_get(mod, callee.name)
						short := raw_name
						if sep := strings.last_index(raw_name, "::"); sep >= 0 {
							short = raw_name[sep + 2:]
						}
						sub_usage := make([]Param_Usage, len(call_args), context.temp_allocator)
						found_any := false
						for ext_mod in c.outside {
							if ext_mod == mod { continue }
							for exp in ext_mod.exports {
								ext_id, is_fn := exp.target.(ir.Func_Id)
								if !is_fn { continue }
								ename := ir.name_get(ext_mod, exp.name)
								if ename != raw_name && ename != short { continue }
								ext_fn := ir.function_get(ext_mod, ext_id)
								if ext_fn == nil || ext_fn.definition != .Body { continue }
								ext_entry := ir.block_get(ext_fn, ext_fn.entry)
								if ext_entry == nil || len(ext_entry.params) != len(call_args) { continue }
								found_any = true
								one := make([]Param_Usage, len(call_args), context.temp_allocator)
								ir_param_usage(c, ext_mod, ext_fn, one, ir_visited)
								for ai in 0 ..< len(call_args) {
									sub_usage[ai].used ||= one[ai].used
									sub_usage[ai].written ||= one[ai].written
								}
							}
						}
						if found_any {
							for arg, ai in call_args {
								if pi := param_of(fn, entry, arg); pi >= 0 && pi < len(usage) {
									usage[pi].used ||= sub_usage[ai].used
									usage[pi].written ||= sub_usage[ai].written
								}
							}
							continue
						}
					} else if callee.definition == .Primitive {
						if prim, has_p := callee.primitive.?; has_p {
							#partial switch prim {
							case .LOAD, .IMGLOAD, .ATOMICLOAD:
								for arg in call_args {
									if pi := param_of(fn, entry, arg); pi >= 0 && pi < len(usage) { usage[pi].used = true }
								}
								continue
							case .STORE, .IMGSTORE, .ATOMICSTORE, .ATOMICXCHG, .ATOMICCMPXCHG,
							     .ATOMICIADD, .ATOMICISUB, .ATOMICIMIN, .ATOMICUMIN, .ATOMICIMAX, .ATOMICUMAX,
							     .ATOMICBAND, .ATOMICBOR, .ATOMICBXOR, .ATOMICFADD, .ATOMICFMIN, .ATOMICFMAX:
								for arg, ai in call_args {
									if pi := param_of(fn, entry, arg); pi >= 0 && pi < len(usage) {
										usage[pi].used = true
										if ai == 0 { usage[pi].written = true }
									}
								}
								continue
							}
						}
					}
				}
			}
			is_read_only := inst.op == .LOAD || inst.op == .ACCESS || inst.op == .IMGLOAD || inst.op == .ATOMICLOAD
			for arg in args {
				if pi := param_of(fn, entry, arg); pi >= 0 && pi < len(usage) {
					usage[pi].used = true
					if !is_read_only { usage[pi].written = true }
				}
			}
		}
		for edge in block.edges {
			for arg in edge.arguments {
				if pi := param_of(fn, entry, arg); pi >= 0 && pi < len(usage) {
					usage[pi] = {true, true}
				}
			}
		}
	}
}

@(private = "file")
eval_guard_expr :: proc(ast: ^AST, node: Node_Id, const_map: map[string]Const_Arg_Val, guards: []Const_Guard) -> (val: bool, known: bool) {
	if node == NIL { return false, false }
	// Match against caller's enclosing const if guards.
	for g in guards {
		if mval, matched := match_const_exprs(ast, node, g.ast, g.cond, g.negated); matched {
			return mval, true
		}
	}
	#partial switch d in ast.nodes[node].data {
	case Literal:
		if d.kind == .True { return true, true }
		if d.kind == .False { return false, true }
	case Ident:
		if cv, ok := const_map[d.name]; ok && cv.kind == .Bool {
			return cv.bool_val, true
		}
	case Unary:
		if d.op == .LNot {
			if v, ok := eval_guard_expr(ast, d.operand, const_map, guards); ok { return !v, true }
		}
	case Binary:
		#partial switch d.op {
		case .LAnd:
			lv, lok := eval_guard_expr(ast, d.lhs, const_map, guards)
			rv, rok := eval_guard_expr(ast, d.rhs, const_map, guards)
			if lok && !lv { return false, true }
			if rok && !rv { return false, true }
			if lok && rok { return lv && rv, true }
		case .LOr:
			lv, lok := eval_guard_expr(ast, d.lhs, const_map, guards)
			rv, rok := eval_guard_expr(ast, d.rhs, const_map, guards)
			if lok && lv { return true, true }
			if rok && rv { return true, true }
			if lok && rok { return lv || rv, true }
		case .Eq, .Ne:
			if ident, ok := ast.nodes[d.lhs].data.(Ident); ok {
				if cv, has := const_map[ident.name]; has {
					if sel, is_sel := ast.nodes[d.rhs].data.(Selector); is_sel && cv.kind == .Selector {
						eq := cv.selector == sel.name
						return (eq if d.op == .Eq else !eq), true
					}
					if lit, is_lit := ast.nodes[d.rhs].data.(Literal); is_lit && lit.kind == .Int && cv.kind == .Int {
						if iv, iok := parse_int_literal(lit.text); iok {
							eq := cv.int_val == iv
							return (eq if d.op == .Eq else !eq), true
						}
					}
				}
			}
		case .Lt, .Leq, .Gt, .Geq:
			if ident, ok := ast.nodes[d.lhs].data.(Ident); ok {
				if cv, has := const_map[ident.name]; has && cv.kind == .Int {
					if lit, is_lit := ast.nodes[d.rhs].data.(Literal); is_lit && lit.kind == .Int {
						if iv, iok := parse_int_literal(lit.text); iok {
							#partial switch d.op {
							case .Lt:  return cv.int_val < iv, true
							case .Leq: return cv.int_val <= iv, true
							case .Gt:  return cv.int_val > iv, true
							case .Geq: return cv.int_val >= iv, true
							}
						}
					}
				}
			}
		}
	}
	return false, false
}

@(private = "file")
match_const_exprs :: proc(a: ^AST, an: Node_Id, b: ^AST, bn: Node_Id, b_negated: bool) -> (val: bool, matched: bool) {
	if an == NIL || bn == NIL { return false, false }
	if ast_expr_eq(a, an, b, bn) {
		return !b_negated, true
	}
	// Handle caller guard `X == .A` implying `X == .B` is false and `X != .B` is true.
	if !b_negated {
		if bd, bok := b.nodes[bn].data.(Binary); bok && bd.op == .Eq {
			if ad, aok := a.nodes[an].data.(Binary); aok && (ad.op == .Eq || ad.op == .Ne) {
				if ast_expr_eq(a, ad.lhs, b, bd.lhs) {
					asel, a_is_sel := a.nodes[ad.rhs].data.(Selector)
					bsel, b_is_sel := b.nodes[bd.rhs].data.(Selector)
					if a_is_sel && b_is_sel {
						eq := asel.name == bsel.name
						return (eq if ad.op == .Eq else !eq), true
					}
				}
			}
		}
	}
	// Handle caller guard `X && Y` (when positive, both X and Y hold).
	if !b_negated {
		if bd, bok := b.nodes[bn].data.(Binary); bok && bd.op == .LAnd {
			if v, m := match_const_exprs(a, an, b, bd.lhs, false); m { return v, true }
			if v, m := match_const_exprs(a, an, b, bd.rhs, false); m { return v, true }
		}
	}
	return false, false
}

@(private = "file")
ast_expr_eq :: proc(a: ^AST, an: Node_Id, b: ^AST, bn: Node_Id) -> bool {
	if an == NIL || bn == NIL { return an == bn }
	switch ad in a.nodes[an].data {
	case Ident:
		bd, ok := b.nodes[bn].data.(Ident)
		return ok && ad.name == bd.name
	case Selector:
		bd, ok := b.nodes[bn].data.(Selector)
		return ok && ad.name == bd.name
	case Literal:
		bd, ok := b.nodes[bn].data.(Literal)
		return ok && ad.kind == bd.kind && ad.text == bd.text
	case Field_Expr:
		bd, ok := b.nodes[bn].data.(Field_Expr)
		return ok && ad.name == bd.name && ast_expr_eq(a, ad.base, b, bd.base)
	case Binary:
		bd, ok := b.nodes[bn].data.(Binary)
		return ok && ad.op == bd.op && ast_expr_eq(a, ad.lhs, b, bd.lhs) && ast_expr_eq(a, ad.rhs, b, bd.rhs)
	case Unary:
		bd, ok := b.nodes[bn].data.(Unary)
		return ok && ad.op == bd.op && ast_expr_eq(a, ad.operand, b, bd.operand)
	case Poison, Root, Module, Import, Using, Fn, Param, With_Param, Generic, Struct, Field, Enum, Enumerator, Domain, Alias, Const,
	     Attributed, Attr, Binding, Pattern, Bit_Field, Let, Block, If, For, For_In, Const_If, Const_For, Return, Jump, Assign,
	     Expr_Stmt, Ref, Deref, Range, Conditional, Cast, Spread, Key_Value, Call, Instance, Placeholder, Index, Compound, Pack,
	     Type_Name, Type_Bracket, Type_Tuple, Type_Ref, Type_Function, Type_Space:
	}
	return false
}

@(private = "file")
expr_root_param :: proc(ast: ^AST, node: Node_Id, param_names: map[string]int) -> int {
	cur := node
	for cur != NIL {
		#partial switch d in ast.nodes[cur].data {
		case Ident:
			if idx, ok := param_names[d.name]; ok { return idx }
			return -1
		case Ref:        cur = d.operand
		case Deref:      cur = d.operand
		case Field_Expr: cur = d.base
		case Index:      cur = d.base
		case:            return -1
		}
	}
	return -1
}

@(private = "file")
scan_stmt_usage :: proc(
	c: ^Checker,
	env: ^Module_Env,
	ast: ^AST,
	node: Node_Id,
	param_names: map[string]int,
	const_map: map[string]Const_Arg_Val,
	guards: []Const_Guard,
	usage: []Param_Usage,
	visited: ^map[^Decl]struct{},
	ir_visited: ^map[^ir.Function]struct{},
) {
	if node == NIL { return }
	#partial switch d in ast.nodes[node].data {
	case Block:
		for stmt in ast_list(ast, d.stmts) {
			scan_stmt_usage(c, env, ast, stmt, param_names, const_map, guards, usage, visited, ir_visited)
		}
	case Const_If:
		if v, known := eval_guard_expr(ast, d.cond, const_map, guards); known {
			if v {
				scan_stmt_usage(c, env, ast, d.then, param_names, const_map, guards, usage, visited, ir_visited)
			} else {
				scan_stmt_usage(c, env, ast, d.else_, param_names, const_map, guards, usage, visited, ir_visited)
			}
			return
		}
		scan_stmt_usage(c, env, ast, d.then, param_names, const_map, guards, usage, visited, ir_visited)
		scan_stmt_usage(c, env, ast, d.else_, param_names, const_map, guards, usage, visited, ir_visited)
	case If:
		scan_stmt_usage(c, env, ast, d.init, param_names, const_map, guards, usage, visited, ir_visited)
		scan_stmt_usage(c, env, ast, d.cond, param_names, const_map, guards, usage, visited, ir_visited)
		scan_stmt_usage(c, env, ast, d.then, param_names, const_map, guards, usage, visited, ir_visited)
		scan_stmt_usage(c, env, ast, d.else_, param_names, const_map, guards, usage, visited, ir_visited)
	case For:
		scan_stmt_usage(c, env, ast, d.init, param_names, const_map, guards, usage, visited, ir_visited)
		scan_stmt_usage(c, env, ast, d.cond, param_names, const_map, guards, usage, visited, ir_visited)
		scan_stmt_usage(c, env, ast, d.step, param_names, const_map, guards, usage, visited, ir_visited)
		scan_stmt_usage(c, env, ast, d.body, param_names, const_map, guards, usage, visited, ir_visited)
	case For_In:
		scan_stmt_usage(c, env, ast, d.iterable, param_names, const_map, guards, usage, visited, ir_visited)
		scan_stmt_usage(c, env, ast, d.body, param_names, const_map, guards, usage, visited, ir_visited)
	case Const_For:
		scan_stmt_usage(c, env, ast, d.init, param_names, const_map, guards, usage, visited, ir_visited)
		scan_stmt_usage(c, env, ast, d.cond, param_names, const_map, guards, usage, visited, ir_visited)
		scan_stmt_usage(c, env, ast, d.step, param_names, const_map, guards, usage, visited, ir_visited)
		scan_stmt_usage(c, env, ast, d.body, param_names, const_map, guards, usage, visited, ir_visited)
	case Let:
		scan_stmt_usage(c, env, ast, d.value, param_names, const_map, guards, usage, visited, ir_visited)
	case Return:
		for v in ast_list(ast, d.values) {
			scan_stmt_usage(c, env, ast, v, param_names, const_map, guards, usage, visited, ir_visited)
		}
	case Assign:
		if pi := expr_root_param(ast, d.target, param_names); pi >= 0 && pi < len(usage) {
			usage[pi] = {true, true}
		}
		scan_target_subexprs(c, env, ast, d.target, param_names, const_map, guards, usage, visited, ir_visited)
		scan_stmt_usage(c, env, ast, d.value, param_names, const_map, guards, usage, visited, ir_visited)
	case Expr_Stmt:
		scan_stmt_usage(c, env, ast, d.expr, param_names, const_map, guards, usage, visited, ir_visited)
	case Ident:
		if pi, ok := param_names[d.name]; ok && pi < len(usage) {
			usage[pi].used = true
		}
	case Call:
		arg_nodes := ast_list(ast, d.args)
		saved := enter_env(c, env)
		callee_decls: [dynamic]^Decl
		if ident, is_ident := ast.nodes[d.callee].data.(Ident); is_ident {
			entity := lookup(c, ident.name)
			if entity.kind == .Decls {
				callee_decls = entity.decls
			}
		}
		leave_env(c, saved)
		if len(callee_decls) > 0 {
			sub_const := make([]Const_Arg_Val, len(arg_nodes), context.temp_allocator)
			for an, ai in arg_nodes {
				#partial switch ad in ast.nodes[an].data {
				case Selector: sub_const[ai] = {kind = .Selector, selector = ad.name}
				case Ident:
					if cv, ok := const_map[ad.name]; ok { sub_const[ai] = cv }
				case Literal:
					if ad.kind == .True { sub_const[ai] = {kind = .Bool, bool_val = true} }
					else if ad.kind == .False { sub_const[ai] = {kind = .Bool, bool_val = false} }
					else if ad.kind == .Int {
						if iv, iok := parse_int_literal(ad.text); iok { sub_const[ai] = {kind = .Int, int_val = iv} }
					}
				}
			}
			merged := make([]Param_Usage, len(arg_nodes), context.temp_allocator)
			matched_any := false
			for cd in callee_decls {
				if cd.kind != .Fn { continue }
				matched_any = true
				sub_usage := callee_param_usage(c, cd, len(arg_nodes), sub_const, guards, visited, ir_visited)
				for ai in 0 ..< len(arg_nodes) {
					if ai < len(sub_usage) {
						merged[ai].used ||= sub_usage[ai].used
						merged[ai].written ||= sub_usage[ai].written
					} else {
						merged[ai] = {true, true}
					}
				}
			}
			if matched_any {
				for an, ai in arg_nodes {
					if pi := expr_root_param(ast, an, param_names); pi >= 0 && pi < len(usage) {
						usage[pi].used ||= merged[ai].used
						usage[pi].written ||= merged[ai].written
					}
					scan_target_subexprs(c, env, ast, an, param_names, const_map, guards, usage, visited, ir_visited)
				}
				return
			}
		}
		// Unknown callee: conservatively mark any passed param used & written.
		for an in arg_nodes {
			if pi := expr_root_param(ast, an, param_names); pi >= 0 && pi < len(usage) {
				usage[pi] = {true, true}
			}
			scan_target_subexprs(c, env, ast, an, param_names, const_map, guards, usage, visited, ir_visited)
		}
	case Unary:  scan_stmt_usage(c, env, ast, d.operand, param_names, const_map, guards, usage, visited, ir_visited)
	case Ref:    scan_stmt_usage(c, env, ast, d.operand, param_names, const_map, guards, usage, visited, ir_visited)
	case Deref:  scan_stmt_usage(c, env, ast, d.operand, param_names, const_map, guards, usage, visited, ir_visited)
	case Binary:
		scan_stmt_usage(c, env, ast, d.lhs, param_names, const_map, guards, usage, visited, ir_visited)
		scan_stmt_usage(c, env, ast, d.rhs, param_names, const_map, guards, usage, visited, ir_visited)
	case Conditional:
		scan_stmt_usage(c, env, ast, d.cond, param_names, const_map, guards, usage, visited, ir_visited)
		scan_stmt_usage(c, env, ast, d.then, param_names, const_map, guards, usage, visited, ir_visited)
		scan_stmt_usage(c, env, ast, d.else_, param_names, const_map, guards, usage, visited, ir_visited)
	case Cast: scan_stmt_usage(c, env, ast, d.expr, param_names, const_map, guards, usage, visited, ir_visited)
	case Index:
		scan_stmt_usage(c, env, ast, d.base, param_names, const_map, guards, usage, visited, ir_visited)
		for a in ast_list(ast, d.indices) {
			scan_stmt_usage(c, env, ast, a, param_names, const_map, guards, usage, visited, ir_visited)
		}
	case Field_Expr: scan_stmt_usage(c, env, ast, d.base, param_names, const_map, guards, usage, visited, ir_visited)
	case Compound:
		for a in ast_list(ast, d.items) {
			scan_stmt_usage(c, env, ast, a, param_names, const_map, guards, usage, visited, ir_visited)
		}
	case Key_Value: scan_stmt_usage(c, env, ast, d.value, param_names, const_map, guards, usage, visited, ir_visited)
	case Spread:    scan_stmt_usage(c, env, ast, d.operand, param_names, const_map, guards, usage, visited, ir_visited)
	case Range:
		scan_stmt_usage(c, env, ast, d.lo, param_names, const_map, guards, usage, visited, ir_visited)
		scan_stmt_usage(c, env, ast, d.hi, param_names, const_map, guards, usage, visited, ir_visited)
	}
}

@(private = "file")
scan_target_subexprs :: proc(
	c: ^Checker,
	env: ^Module_Env,
	ast: ^AST,
	node: Node_Id,
	param_names: map[string]int,
	const_map: map[string]Const_Arg_Val,
	guards: []Const_Guard,
	usage: []Param_Usage,
	visited: ^map[^Decl]struct{},
	ir_visited: ^map[^ir.Function]struct{},
) {
	cur := node
	for cur != NIL {
		#partial switch d in ast.nodes[cur].data {
		case Ref:        cur = d.operand
		case Deref:      cur = d.operand
		case Field_Expr: cur = d.base
		case Index:
			for a in ast_list(ast, d.indices) {
				scan_stmt_usage(c, env, ast, a, param_names, const_map, guards, usage, visited, ir_visited)
			}
			cur = d.base
		case: return
		}
	}
}

@(private = "file")
build_ref_path :: proc(c: ^Checker, node: Node_Id, steps: ^[dynamic]Ref_Step) -> (^Local, bool) {
	if node == NIL { return nil, false }
	#partial switch data in c.ast.nodes[node].data {
	case Ref:
		return build_ref_path(c, data.operand, steps)
	case Deref:
		return build_ref_path(c, data.operand, steps)
	case Ident:
		entity := lookup(c, data.name)
		if entity.kind == .Local && entity.local != nil {
			return entity.local, true
		}
		return nil, false
	case Field_Expr:
		root, ok := build_ref_path(c, data.base, steps)
		if !ok { return nil, false }
		base_type := c.r.types[data.base] if int(data.base) < len(c.r.types) else 0
		if ref, is_ref := ir.type_get(c.types, base_type).(ir.Ref); is_ref {
			base_type = ref.target
		}
		if _, is_vec := ir.type_get(c.types, base_type).(ir.Vector); is_vec {
			if indices, count, swz_ok := swizzle_indices(data.name); swz_ok {
				mask: u8
				for k in 0 ..< count { mask |= u8(1) << indices[k] }
				append(steps, Ref_Step{kind = .Swizzle, mask = mask})
				return root, true
			}
		}
		append(steps, Ref_Step{kind = .Field, name = data.name})
		return root, true
	case Index:
		root, ok := build_ref_path(c, data.base, steps)
		if !ok { return nil, false }
		indices := ast_list(c.ast, data.indices)
		if len(indices) == 1 {
			if idx, has_const := ref_const_index(c, indices[0]); has_const {
				append(steps, Ref_Step{kind = .Const_Index, index = idx})
				return root, true
			}
		}
		append(steps, Ref_Step{kind = .Dyn_Index})
		return root, true
	}
	return nil, false
}

@(private = "file")
ref_const_index :: proc(c: ^Checker, node: Node_Id) -> (i128, bool) {
	if node == NIL { return 0, false }
	#partial switch data in c.ast.nodes[node].data {
	case Literal:
		if data.kind == .Int {
			v, ok := parse_int_literal(data.text)
			return v, ok
		}
		return 0, false
	case Unary:
		if data.op == .Sub {
			if v, ok := ref_const_index(c, data.operand); ok {
				return -v, true
			}
		}
		return 0, false
	case Ident:
		entity := lookup(c, data.name)
		switch entity.kind {
		case .Local:
			local := entity.local
			if local != nil && (local.comptime || local.kind == .Const_Param) && local.known && local.val.kind == .Int {
				return local.val.i, true
			}
		case .Decls:
			if len(entity.decls) > 0 && entity.decls[0].kind == .Const && entity.decls[0].comptime && entity.decls[0].val.kind == .Int {
				return entity.decls[0].val.i, true
			}
		case .Module, .None:
		}
	}
	if cid, has := c.r.consts[node]; has {
		val := const_from_ir(&c.module.constants, c.types, cid)
		if val.kind == .Int { return val.i, true }
	}
	return 0, false
}

@(private = "file")
ref_paths_overlap :: proc(a, b: Ref_Path) -> bool {
	if a.root != b.root { return false }
	n := min(len(a.steps), len(b.steps))
	for k in 0 ..< n {
		sa := a.steps[k]
		sb := b.steps[k]
		if sa.kind == .Field && sb.kind == .Field {
			if sa.name != sb.name { return false }
		} else if sa.kind == .Const_Index && sb.kind == .Const_Index {
			if sa.index != sb.index { return false }
		} else if sa.kind == .Swizzle && sb.kind == .Swizzle {
			if (sa.mask & sb.mask) == 0 { return false }
		} else if sa.kind == .Const_Index && sb.kind == .Swizzle {
			if sa.index >= 0 && sa.index < 4 && (sb.mask & (u8(1) << u8(sa.index))) == 0 { return false }
		} else if sa.kind == .Swizzle && sb.kind == .Const_Index {
			if sb.index >= 0 && sb.index < 4 && (sa.mask & (u8(1) << u8(sb.index))) == 0 { return false }
		}
	}
	return true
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
