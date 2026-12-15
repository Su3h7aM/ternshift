package bento

import "../ir"
import "core:fmt"
import "core:os"
import "core:strings"
import "core:testing"

// ---- lexer ----

lex_all :: proc(source: string) -> (tokens: [dynamic]Token) {
	l := lexer_init(source)
	for {
		token := lexer_next(&l)
		append(&tokens, token)
		if token.kind == .EOF { break }
	}
	return
}

expect_kinds :: proc(t: ^testing.T, source: string, want: ..Token_Kind, loc := #caller_location) {
	tokens := lex_all(source)
	defer delete(tokens)
	got := make([dynamic]Token_Kind, context.temp_allocator)
	for token in tokens { append(&got, token.kind) }
	testing.expect_value(t, len(got), len(want) + 1, loc)
	for kind, i in want {
		if i < len(got) { testing.expect_value(t, got[i], kind, loc) }
	}
}

@(test)
test_lexer_trivia :: proc(t: ^testing.T) {
	tokens := lex_all("\xEF\xBB\xBF// line\n/* a /* nested */ still comment */ x")
	defer delete(tokens)
	testing.expect_value(t, len(tokens), 2)
	testing.expect_value(t, tokens[0].kind, Token_Kind.Ident)
	testing.expect_value(t, tokens[0].start, u32(3 + 8 + 35))
	testing.expect_value(t, tokens[0].doc, "")

	tokens2 := lex_all("/// first\n/// second\nfn\n//// not doc\nx")
	defer delete(tokens2)
	testing.expect_value(t, tokens2[0].kind, Token_Kind.Fn)
	testing.expect_value(t, tokens2[0].doc, "/// first\n/// second")
	testing.expect_value(t, tokens2[1].doc, "")

	tokens3 := lex_all("a /* never closed")
	defer delete(tokens3)
	testing.expect_value(t, tokens3[1].kind, Token_Kind.Error)
	testing.expect_value(t, tokens3[1].error, "unterminated block comment")
	testing.expect_value(t, tokens3[1].start, u32(2))
	testing.expect_value(t, tokens3[2].kind, Token_Kind.EOF)
}

@(test)
test_lexer_identifiers :: proc(t: ^testing.T) {
	tokens := lex_all("std::fma thread_x thread std::any a::1 _")
	defer delete(tokens)
	want := []struct {
		kind: Token_Kind,
		text: string,
	}{{.Ident, "std::fma"}, {.Ident, "thread_x"}, {.Thread, "thread"}, {.Ident, "std::any"}, {.Ident, "a"}, {.Colon, ":"}, {.Colon, ":"}, {.Int, "1"}, {.Ident, "_"}}
	testing.expect_value(t, len(tokens), len(want) + 1)
	source := "std::fma thread_x thread std::any a::1 _"
	for w, i in want {
		if i >= len(tokens) { break }
		testing.expect_value(t, tokens[i].kind, w.kind)
		testing.expect_value(t, source[tokens[i].start:tokens[i].end], w.text)
	}
}

@(test)
test_lexer_numbers :: proc(t: ^testing.T) {
	expect_kinds(t, "0xff_00 0b1010 0o17 1_000 1.5 2e10 1.5e-3 7E+2", .Int, .Int, .Int, .Int, .Float, .Float, .Float, .Float)
	expect_kinds(t, "0..n 0..=9 0..<n 0...", .Int, .DDot, .Ident, .Int, .IRange, .Int, .Int, .XRange, .Ident, .Int, .Ellipsis)
	messages := [][2]string {
		{"12abc", "invalid suffix on number literal"},
		{"1.5f", "invalid suffix on number literal"},
		{"0x", "expected digits after number prefix"},
		{"0b102", "invalid digit in number literal"},
		{"0o9", "invalid digit in number literal"},
		{"0xfg", "invalid digit in number literal"},
	}
	for m in messages {
		tokens := lex_all(m[0])
		testing.expect_value(t, tokens[0].kind, Token_Kind.Error)
		testing.expect_value(t, tokens[0].error, m[1])
		delete(tokens)
	}
}

@(test)
test_lexer_strings_and_errors :: proc(t: ^testing.T) {
	expect_kinds(t, `"hi" "a\"b"`, .String, .String)
	tokens := lex_all("\"open\nx")
	defer delete(tokens)
	testing.expect_value(t, tokens[0].kind, Token_Kind.Error)
	testing.expect_value(t, tokens[0].error, "unterminated string literal")
	testing.expect_value(t, tokens[1].kind, Token_Kind.Ident)
	// An unknown UTF-8 character is one error token.
	tokens2 := lex_all("é x")
	defer delete(tokens2)
	testing.expect_value(t, tokens2[0].kind, Token_Kind.Error)
	testing.expect_value(t, tokens2[0].end, u32(2))
	testing.expect_value(t, tokens2[1].kind, Token_Kind.Ident)
}

@(test)
test_lexer_operators :: proc(t: ^testing.T) {
	expect_kinds(t, ".. ..= ..< ... -> := ** **= && &&= || ||= << <<= >> >>= @ @= == != <= >= = ! ~ $ ? : . ,", .DDot, .IRange, .XRange, .Ellipsis, .Arrow, .Define, .Pow, .CPow, .LAnd, .CLAnd, .LOr, .CLOr, .LShift, .CLShift, .RShift, .CRShift, .At, .CAt, .Eq, .Ne, .Leq, .Geq, .Assign, .LNot, .BNot, .Dollar, .Question, .Colon, .Dot, .Comma)
	expect_kinds(t, "+= -= *= /= %= &= |= ^=", .CAdd, .CSub, .CMul, .CDiv, .CMod, .CBAnd, .CBOr, .CBXor)
	// A swizzle after a dot lexes as an identifier.
	expect_kinds(t, "v.0x v.1", .Ident, .Dot, .Ident, .Ident, .Dot, .Int)
}

@(test)
test_token_table :: proc(t: ^testing.T) {
	for kind in Token_Kind {
		if !token_has(kind, .Compound) { continue }
		base := compound_base(kind)
		testing.expect_value(t, strings.concatenate({token_name(base), "="}, context.temp_allocator), token_name(kind))
	}
	for kind in Token_Kind.Fn ..= Token_Kind.All {
		testing.expect_value(t, keyword_kind(token_name(kind)), kind)
	}
	testing.expect_value(t, keyword_kind("fnord"), Token_Kind.Ident)
	precedences := [?]struct {
		kind: Token_Kind,
		level: int,
	}{{.LOr, 1}, {.LAnd, 2}, {.Eq, 3}, {.Ne, 3}, {.Lt, 3}, {.Leq, 3}, {.Gt, 3}, {.Geq, 3}, {.Add, 4}, {.Sub, 4}, {.BOr, 4}, {.BXor, 4}, {.Mul, 5}, {.Div, 5}, {.Mod, 5}, {.BAnd, 5}, {.LShift, 5}, {.RShift, 5}, {.At, 6}, {.Pow, 0}, {.Assign, 0}}
	for p in precedences { testing.expect_value(t, token_precedence(p.kind), p.level) }
}

// ---- parser helpers ----

Parsed :: struct {
	ast: AST,
	diagnostics: ir.Diagnostics,
	ok: bool,
}

// parsed_init must run in place: the diagnostics keep pointers to themselves.
parsed_init :: proc(parsed: ^Parsed, source: string) {
	ir.diagnostics_init(&parsed.diagnostics)
	parsed.ast, parsed.ok = parse(source, &parsed.diagnostics, "test.bento")
}

parsed_destroy :: proc(parsed: ^Parsed) {
	ast_destroy(&parsed.ast)
	ir.diagnostics_destroy(&parsed.diagnostics)
}

has_error :: proc(parsed: ^Parsed, needle: string) -> bool {
	for item in parsed.diagnostics.items {
		if strings.contains(item.message, needle) { return true }
	}
	return false
}

// sexpr writes an expression, type or statement as a compact s-expression.
sexpr :: proc(b: ^strings.Builder, ast: ^AST, id: Node_Id) {
	list :: proc(b: ^strings.Builder, ast: ^AST, range: Node_Range) {
		for child in ast_list(ast, range) {
			strings.write_byte(b, ' ')
			sexpr(b, ast, child)
		}
	}
	if id == NIL {
		strings.write_string(b, "_")
		return
	}
	#partial switch d in ast.nodes[id].data {
	case Ident:
		strings.write_string(b, d.name)
		if d.args.count != 0 {
			strings.write_string(b, "![")
			list(b, ast, d.args)
			strings.write_string(b, " ]")
		}
	case Type_Name:
		strings.write_string(b, d.name)
		if d.args.count != 0 {
			strings.write_string(b, "![")
			list(b, ast, d.args)
			strings.write_string(b, " ]")
		}
	case Literal: strings.write_string(b, d.text)
	case Selector: fmt.sbprintf(b, ".%s", d.name)
	case Placeholder: strings.write_string(b, "_" if d.op == .Ident else "?")
	case Binary:
		fmt.sbprintf(b, "(%s ", token_name(d.op))
		sexpr(b, ast, d.lhs)
		strings.write_byte(b, ' ')
		sexpr(b, ast, d.rhs)
		strings.write_byte(b, ')')
	case Unary:
		fmt.sbprintf(b, "(%s ", token_name(d.op))
		sexpr(b, ast, d.operand)
		strings.write_byte(b, ')')
	case Ref:
		strings.write_string(b, "(& ")
		sexpr(b, ast, d.operand)
		strings.write_byte(b, ')')
	case Deref:
		strings.write_string(b, "(deref ")
		sexpr(b, ast, d.operand)
		strings.write_byte(b, ')')
	case Range:
		fmt.sbprintf(b, "(%s ", token_name(d.op))
		sexpr(b, ast, d.lo)
		strings.write_byte(b, ' ')
		sexpr(b, ast, d.hi)
		strings.write_byte(b, ')')
	case Conditional:
		strings.write_string(b, "(? ")
		sexpr(b, ast, d.cond)
		strings.write_byte(b, ' ')
		sexpr(b, ast, d.then)
		strings.write_byte(b, ' ')
		sexpr(b, ast, d.else_)
		strings.write_byte(b, ')')
	case Cast:
		strings.write_string(b, "(as ")
		sexpr(b, ast, d.expr)
		strings.write_byte(b, ' ')
		sexpr(b, ast, d.type)
		strings.write_byte(b, ')')
	case Call:
		strings.write_string(b, "(call ")
		sexpr(b, ast, d.callee)
		list(b, ast, d.args)
		strings.write_byte(b, ')')
	case Instance:
		strings.write_string(b, "(instance ")
		sexpr(b, ast, d.callee)
		list(b, ast, d.args)
		strings.write_byte(b, ')')
	case Index:
		strings.write_string(b, "(index ")
		sexpr(b, ast, d.base)
		list(b, ast, d.indices)
		strings.write_byte(b, ')')
	case Field_Expr:
		strings.write_string(b, "(. ")
		sexpr(b, ast, d.base)
		fmt.sbprintf(b, " %s)", d.name)
	case Compound:
		strings.write_string(b, "(compound ")
		sexpr(b, ast, d.type)
		list(b, ast, d.items)
		strings.write_byte(b, ')')
	case Key_Value:
		strings.write_string(b, "(= ")
		sexpr(b, ast, d.key)
		strings.write_byte(b, ' ')
		sexpr(b, ast, d.value)
		strings.write_byte(b, ')')
	case Spread:
		strings.write_string(b, "(... ")
		sexpr(b, ast, d.operand)
		strings.write_byte(b, ')')
	case Pack:
		strings.write_string(b, "(pack")
		list(b, ast, d.fields)
		strings.write_byte(b, ')')
	case Bit_Field:
		strings.write_byte(b, '(')
		sexpr(b, ast, d.target)
		strings.write_string(b, ": ")
		sexpr(b, ast, d.width)
		strings.write_byte(b, ')')
	case Binding:
		strings.write_string(b, d.name)
	case Type_Bracket:
		fmt.sbprintf(b, "([%v; ", d.kind)
		sexpr(b, ast, d.count)
		strings.write_string(b, "] ")
		sexpr(b, ast, d.elem)
		strings.write_byte(b, ')')
	case Generic: fmt.sbprintf(b, "const %s", d.name)
	case Type_Space:
		fmt.sbprintf(b, "(%s ", d.space)
		sexpr(b, ast, d.target)
		strings.write_byte(b, ')')
	case Type_Ref:
		strings.write_string(b, "(&ref ")
		sexpr(b, ast, d.target)
		strings.write_byte(b, ')')
	case Type_Tuple:
		strings.write_string(b, "(tuple")
		list(b, ast, d.elems)
		strings.write_byte(b, ')')
	case Poison: strings.write_string(b, "<poison>")
	case:
		strings.write_string(b, "?")
	}
}

// expr_string parses `const X = <source>;` and renders the value.
expr_string :: proc(t: ^testing.T, source: string, loc := #caller_location) -> string {
	text := fmt.tprintf("const X = %s;", source)
	parsed: Parsed
	parsed_init(&parsed, text)
	defer parsed_destroy(&parsed)
	testing.expect(t, parsed.ok, loc = loc)
	root := parsed.ast.nodes[parsed.ast.root].data.(Root)
	decls := ast_list(&parsed.ast, root.decls)
	if !testing.expect_value(t, len(decls), 1, loc) { return "" }
	constant, is_const := parsed.ast.nodes[decls[0]].data.(Const)
	if !testing.expect(t, is_const, loc = loc) { return "" }
	b: strings.Builder
	strings.builder_init(&b, context.temp_allocator)
	sexpr(&b, &parsed.ast, constant.value)
	return strings.to_string(b)
}

expect_expr :: proc(t: ^testing.T, source, want: string, loc := #caller_location) {
	testing.expect_value(t, expr_string(t, source, loc), want, loc)
}

// function_body parses `fn f() { <body> }` and returns the statements.
function_body :: proc(parsed: ^Parsed) -> []Node_Id {
	root := parsed.ast.nodes[parsed.ast.root].data.(Root)
	fn := parsed.ast.nodes[ast_list(&parsed.ast, root.decls)[0]].data.(Fn)
	return ast_list(&parsed.ast, parsed.ast.nodes[fn.body].data.(Block).stmts)
}

// ---- expressions ----

@(test)
test_operator_precedence :: proc(t: ^testing.T) {
	expect_expr(t, "a + b * c", "(+ a (* b c))")
	expect_expr(t, "a * b + c", "(+ (* a b) c)")
	expect_expr(t, "a - b - c", "(- (- a b) c)")
	expect_expr(t, "a || b && c", "(|| a (&& b c))")
	expect_expr(t, "a && b || c", "(|| (&& a b) c)")
	expect_expr(t, "a == b && c < d", "(&& (== a b) (< c d))")
	expect_expr(t, "a < b == c", "(== (< a b) c)")
	expect_expr(t, "a + b == c - d", "(== (+ a b) (- c d))")
	expect_expr(t, "a | b * c", "(| a (* b c))")
	expect_expr(t, "a ^ b & c", "(^ a (& b c))")
	expect_expr(t, "a << b + c", "(+ (<< a b) c)")
	expect_expr(t, "a + b >> c", "(+ a (>> b c))")
	expect_expr(t, "a * b @ c", "(* a (@ b c))")
	expect_expr(t, "a @ b + c", "(+ (@ a b) c)")
	expect_expr(t, "(a + b) * c", "(* (+ a b) c)")
}

@(test)
test_unary_cast_and_conditional :: proc(t: ^testing.T) {
	expect_expr(t, "-a + b", "(+ (- a) b)")
	expect_expr(t, "!a && ~b", "(&& (! a) (~ b))")
	expect_expr(t, "a ** b ** c", "(** a (** b c))")
	expect_expr(t, "-a ** b", "(- (** a b))")
	expect_expr(t, "a ** -1", "(** a (- 1))")
	expect_expr(t, "a as f32 + b", "(+ (as a f32) b)")
	expect_expr(t, "-a as f32", "(as (- a) f32)")
	expect_expr(t, "a as u32 as f32", "(as (as a u32) f32)")
	expect_expr(t, "(a & 1) as f32 * 2.0", "(* (as (& a 1) f32) 2.0)")
	expect_expr(t, "c ? a : b ? d : e", "(? c a (? b d e))")
	expect_expr(t, "x < y ? x + 1 : y", "(? (< x y) (+ x 1) y)")
	expect_expr(t, "any a == b", "(any (== a b))")
	expect_expr(t, "all a < b && c", "(&& (all (< a b)) c)")
	expect_expr(t, "&a.b[1]", "(& (index (. a b) 1))")
	expect_expr(t, "*p + 1", "(+ (deref p) 1)")
}

@(test)
test_ranges_and_postfix :: proc(t: ^testing.T) {
	expect_expr(t, "0..", "(.. 0 _)")
	expect_expr(t, "a + 1..=b * 2", "(..= (+ a 1) (* b 2))")
	expect_expr(t, "0..<n", "(..< 0 n)")
	expect_expr(t, "std::fma(a, b, c).x", "(. (call std::fma a b c) x)")
	expect_expr(t, "m[i][j + 1]", "(index (index m i) (+ j 1))")
	expect_expr(t, "v.thread.id", "(. (. v thread) id)")
	expect_expr(t, ".Q4_K", ".Q4_K")
	expect_expr(t, "f(_, 1)", "(call f _ 1)")
	expect_expr(t, "f(...xs, 1)", "(call f (... xs) 1)")
	expect_expr(t, "g!(a, _)", "(instance g a _)")
}

@(test)
test_compound_literals_and_generics :: proc(t: ^testing.T) {
	expect_expr(t, "f32x4 { 1.0, 2.0, 3.0, 4.0 }", "(compound f32x4 1.0 2.0 3.0 4.0)")
	expect_expr(t, "S { .a = 1, .b = x + 1, }", "(compound S (= .a 1) (= .b (+ x 1)))")
	expect_expr(t, "[array; 2]u32 { 1, 2 }", "(compound ([Array; 2] u32) 1 2)")
	expect_expr(t, "{ 1, 2 }", "(compound _ 1 2)")
	expect_expr(t, "Grad![f32x3] { .dx = a, .dy = b }", "(compound Grad![ f32x3 ] (= .dx a) (= .dy b))")
	expect_expr(t, "S { ...a, .x = 1 }", "(compound S (... a) (= .x 1))")
	expect_expr(t, "size_of![f32]()", "(call size_of![ f32 ])")
	expect_expr(t, "<a: 3, _: 5>", "(pack (a: 3) (_: 5))")
	// The closing `>` splits off a following `>` or `=`.
	expect_expr(t, "<a: 3>>2", "(> (pack (a: 3)) 2)")
}

// ---- statements ----

@(test)
test_if_for_headers :: proc(t: ^testing.T) {
	// The brace after a name in a header is the block, not a compound literal.
	source := `fn f() {
	if x == Mode { y = 1; } else if x != .B { y = 2; } else { y = 3; }
	for let i: u32 = 0; i < n; i += 1 { continue; }
	for i < n { break; }
	for { kill; }
	for x in 0..<n { demote; }
	thread if lane == 0 && g(S { .a = 1 }) { return; }
	workgroup for let t = 0; t < 4; t += 1 {}
	simdgroup if a {}
	const if N > 1 { return 1; } else const if N > 0 { return 2; } else { return 3; }
	const for let k: u32 = 0; k < 4; k += 1 {}
	if let a = f(); a > 1 { y = a; }
}`
	parsed: Parsed
	parsed_init(&parsed, source)
	defer parsed_destroy(&parsed)
	testing.expect(t, parsed.ok)
	stmts := function_body(&parsed)
	if !testing.expect_value(t, len(stmts), 11) { return }
	ast := &parsed.ast
	chain, is_if := ast.nodes[stmts[0]].data.(If)
	testing.expect(t, is_if)
	testing.expect_value(t, chain.scope, Scope.None)
	second := ast.nodes[chain.else_].data.(If)
	testing.expect(t, ast.nodes[second.else_].data.(Block) != {} || true)
	_, last_is_block := ast.nodes[second.else_].data.(Block)
	testing.expect(t, last_is_block)
	b: strings.Builder
	strings.builder_init(&b, context.temp_allocator)
	sexpr(&b, ast, chain.cond)
	testing.expect_value(t, strings.to_string(b), "(== x Mode)")

	loop, is_for := ast.nodes[stmts[1]].data.(For)
	testing.expect(t, is_for && loop.init != NIL && loop.cond != NIL && loop.step != NIL)
	loop2 := ast.nodes[stmts[2]].data.(For)
	testing.expect(t, loop2.init == NIL && loop2.cond != NIL && loop2.step == NIL)
	loop3 := ast.nodes[stmts[3]].data.(For)
	testing.expect(t, loop3.init == NIL && loop3.cond == NIL)
	_, is_for_in := ast.nodes[stmts[4]].data.(For_In)
	testing.expect(t, is_for_in)
	testing.expect_value(t, ast.nodes[stmts[5]].data.(If).scope, Scope.Thread)
	testing.expect_value(t, ast.nodes[stmts[6]].data.(For).scope, Scope.Workgroup)
	testing.expect_value(t, ast.nodes[stmts[7]].data.(If).scope, Scope.Simdgroup)
	const_if := ast.nodes[stmts[8]].data.(Const_If)
	_, nested_const_if := ast.nodes[const_if.else_].data.(Const_If)
	testing.expect(t, nested_const_if)
	_, is_const_for := ast.nodes[stmts[9]].data.(Const_For)
	testing.expect(t, is_const_for)
	with_init := ast.nodes[stmts[10]].data.(If)
	testing.expect(t, with_init.init != NIL && with_init.cond != NIL)
}

@(test)
test_let_forms :: proc(t: ^testing.T) {
	source := `fn f() with (simd: std::SimdGroup) {
	let a = 1;
	let b: u32;
	let c: workgroup [array; 64]f32x4;
	let (_, d) = g();
	let [x, y, ...] = h();
	let {p, q: u32} = k();
	let <lo: 4, hi: 4> = bits;
	with std::Ctx = ctx();
	const K: u32 = 3;
	x += 1; y **= 2; z @= w;
	[[math(.Fast)]] let attributed = 1;
	return a, b;
}`
	parsed: Parsed
	parsed_init(&parsed, source)
	defer parsed_destroy(&parsed)
	testing.expect(t, parsed.ok)
	stmts := function_body(&parsed)
	if !testing.expect_value(t, len(stmts), 14) { return }
	ast := &parsed.ast
	let_a := ast.nodes[stmts[0]].data.(Let)
	testing.expect_value(t, ast.nodes[let_a.binding].data.(Binding).name, "a")
	testing.expect(t, let_a.value != NIL)
	let_c := ast.nodes[stmts[2]].data.(Let)
	testing.expect(t, let_c.value == NIL)
	testing.expect_value(t, ast.nodes[ast.nodes[let_c.binding].data.(Binding).type].data.(Type_Space).space, "workgroup")
	tuple := ast.nodes[ast.nodes[stmts[3]].data.(Let).binding].data.(Pattern)
	testing.expect_value(t, tuple.open, Token_Kind.LParen)
	testing.expect_value(t, tuple.items.count, u32(2))
	array := ast.nodes[ast.nodes[stmts[4]].data.(Let).binding].data.(Pattern)
	testing.expect_value(t, array.open, Token_Kind.LBracket)
	_, ends_in_spread := ast.nodes[ast_list(ast, array.items)[2]].data.(Spread)
	testing.expect(t, ends_in_spread)
	bits := ast.nodes[ast.nodes[stmts[6]].data.(Let).binding].data.(Pattern)
	testing.expect_value(t, bits.open, Token_Kind.Lt)
	testing.expect(t, ast.nodes[stmts[7]].data.(Let).is_with)
	testing.expect_value(t, ast.nodes[stmts[9]].data.(Assign).op, Token_Kind.Add)
	testing.expect_value(t, ast.nodes[stmts[10]].data.(Assign).op, Token_Kind.Pow)
	testing.expect_value(t, ast.nodes[stmts[11]].data.(Assign).op, Token_Kind.At)
	wrapped := ast.nodes[stmts[12]].data.(Attributed)
	testing.expect_value(t, ast.nodes[ast_list(ast, wrapped.attrs)[0]].data.(Attr).name, "math")
	testing.expect_value(t, ast.nodes[stmts[13]].data.(Return).values.count, u32(2))
}

@(test)
test_pattern_spread_must_end :: proc(t: ^testing.T) {
	parsed: Parsed
	parsed_init(&parsed, "fn f() { let [...a, b] = c; let ok = 1; }")
	defer parsed_destroy(&parsed)
	testing.expect(t, !parsed.ok)
	testing.expect(t, has_error(&parsed, "'...' can only end a pattern"))
}

// ---- declarations and types ----

@(test)
test_declarations :: proc(t: ^testing.T) {
	source := `module m;
import std;
using std::Thing;
using module other;
/// Documented.
[[opcode(7)]] export const fn pick[T: Any, N: u32](self: [vector; N]T, const k: u32, f: const fn(u32) -> u32) -> (T, b32) with (w: std::WorkGroup) requires N > 1;
export struct Params(const N: u32) requires N > 0 {
	[[context(1)]] id: u32x3,
	thread: struct { a: u32, b: f32 },
	...Base,
	data: [array; _]u32 requires N > 1,
}
feature Spec { Op: Mode, Width: Width }
enum Mode : u32 { A, B = 3, C }
domain Region { 1, 2 }
type Alias = [matrix; 4][vector; 4]f32;
export const LIMIT: u32 = 0x40;
interface Old { a: u32 }
`
	parsed: Parsed
	parsed_init(&parsed, source)
	defer parsed_destroy(&parsed)
	// Only `interface` is an error: it is reserved.
	testing.expect_value(t, parsed.diagnostics.error_count, 1)
	testing.expect(t, has_error(&parsed, "'interface' is reserved"))
	ast := &parsed.ast
	decls := ast_list(ast, ast.nodes[ast.root].data.(Root).decls)
	if !testing.expect_value(t, len(decls), 12) { return }
	testing.expect_value(t, ast.nodes[decls[0]].data.(Module).name, "m")
	testing.expect_value(t, ast.nodes[decls[1]].data.(Import).name, "std")
	testing.expect_value(t, ast.nodes[decls[2]].data.(Using).name, "std::Thing")
	testing.expect(t, ast.nodes[decls[3]].data.(Using).is_module)

	fn := ast.nodes[decls[4]].data.(Fn)
	testing.expect_value(t, fn.name, "pick")
	testing.expect_value(t, fn.info.doc, "/// Documented.")
	testing.expect(t, fn.info.exported && fn.is_const && fn.has_self && fn.body == NIL && fn.requires != NIL)
	testing.expect_value(t, fn.info.attrs.count, u32(1))
	testing.expect_value(t, fn.generics.count, u32(2))
	testing.expect_value(t, fn.params.count, u32(3))
	testing.expect_value(t, fn.with.count, u32(1))
	testing.expect_value(t, ast.nodes[ast.children[fn.generics.start + 1]].data.(Generic).name, "N")
	params := ast_list(ast, fn.params)
	testing.expect(t, ast.nodes[params[1]].data.(Param).is_const)
	last_param_type := ast.nodes[ast.nodes[params[2]].data.(Param).type].data.(Type_Function)
	testing.expect(t, last_param_type.is_const)
	testing.expect_value(t, ast.nodes[fn.ret].data.(Type_Tuple).elems.count, u32(2))

	structure := ast.nodes[decls[5]].data.(Struct)
	testing.expect(t, structure.info.exported && structure.requires != NIL)
	testing.expect_value(t, structure.params.count, u32(1))
	fields := ast_list(ast, structure.fields)
	testing.expect_value(t, len(fields), 4)
	testing.expect_value(t, ast.nodes[fields[1]].data.(Field).name, "thread")
	_, anonymous := ast.nodes[ast.nodes[fields[1]].data.(Field).type].data.(Struct)
	testing.expect(t, anonymous)
	_, spread := ast.nodes[fields[2]].data.(Spread)
	testing.expect(t, spread)
	testing.expect(t, ast.nodes[fields[3]].data.(Field).requires != NIL)

	testing.expect(t, ast.nodes[decls[6]].data.(Struct).is_feature)
	enumeration := ast.nodes[decls[7]].data.(Enum)
	testing.expect_value(t, enumeration.enumerators.count, u32(3))
	testing.expect(t, enumeration.underlying != NIL)
	testing.expect_value(t, ast.nodes[decls[8]].data.(Domain).items.count, u32(2))
	b: strings.Builder
	strings.builder_init(&b, context.temp_allocator)
	sexpr(&b, ast, ast.nodes[decls[9]].data.(Alias).type)
	testing.expect_value(t, strings.to_string(b), "([Matrix; 4] ([Vector; 4] f32))")
	constant := ast.nodes[decls[10]].data.(Const)
	testing.expect(t, constant.info.exported)
	testing.expect_value(t, ast_text(ast, constant.value), "0x40")
	poison, is_poison := ast.nodes[decls[11]].data.(Poison)
	testing.expect(t, is_poison && poison.partial != NIL)
	testing.expect(t, ast.failed)
}

@(test)
test_types :: proc(t: ^testing.T) {
	expect_types :: proc(t: ^testing.T, source: string, want: ..string, loc := #caller_location) {
		parsed: Parsed
		parsed_init(&parsed, source)
		defer parsed_destroy(&parsed)
		testing.expect(t, parsed.ok, loc = loc)
		ast := &parsed.ast
		decls := ast_list(ast, ast.nodes[ast.root].data.(Root).decls)
		fn := ast.nodes[decls[0]].data.(Fn)
		params := ast_list(ast, fn.params)
		if !testing.expect_value(t, len(params), len(want), loc) { return }
		for id, i in params {
			b: strings.Builder
			strings.builder_init(&b, context.temp_allocator)
			sexpr(&b, ast, ast.nodes[id].data.(Param).type)
			testing.expect_value(t, strings.to_string(b), want[i], loc)
		}
	}
	expect_types(t, "fn f(a: [array; _]u32, b: [array; ?]u32, c: [array; 4]f32);", "([Array; _] u32)", "([Array; ?] u32)", "([Array; 4] f32)")
	expect_types(t, "fn f(a: &storage [array; _]u32, b: &workgroup f32, c: thread u32);", "(&ref (storage ([Array; _] u32)))", "(&ref (workgroup f32))", "(thread u32)")
	expect_types(t, "fn f(a: [layer; const K][texture; 2]T, b: [vector; N + 1]f32, c: [table; Key]u32, d: Grad![f32x3]);", "([Layer; const K] ([Texture; 2] T))", "([Vector; (+ N 1)] f32)", "([Table; Key] u32)", "Grad![ f32x3 ]")
	expect_types(t, "fn f(a: [image; 2][array; const S]T, b: [sampled; 6]f32);", "([Image; 2] ([Array; const S] T))", "([Sampled; 6] f32)")
}

@(test)
test_reference_result_and_parameter_forms :: proc(t: ^testing.T) {
	parsed: Parsed
	parsed_init(&parsed, "export fn texel[T: Numeric](self: [image; 1]T, at: i32) -> &image T;\nfn g() -> (u32);\nfn h(x: u32) -> ();")
	defer parsed_destroy(&parsed)
	testing.expect(t, parsed.ok)
	ast := &parsed.ast
	decls := ast_list(ast, ast.nodes[ast.root].data.(Root).decls)
	fn := ast.nodes[decls[0]].data.(Fn)
	_, is_ref := ast.nodes[fn.ret].data.(Type_Ref)
	testing.expect(t, is_ref && fn.has_self)
	// A one element result tuple is that element.
	_, is_name := ast.nodes[ast.nodes[decls[1]].data.(Fn).ret].data.(Type_Name)
	testing.expect(t, is_name)
	empty, is_tuple := ast.nodes[ast.nodes[decls[2]].data.(Fn).ret].data.(Type_Tuple)
	testing.expect(t, is_tuple && empty.elems.count == 0)
}

// ---- errors ----

@(test)
test_spans :: proc(t: ^testing.T) {
	parsed: Parsed
	parsed_init(&parsed, "fn f() {\n\tx = 1 +;\n}\nfn g() {}")
	defer parsed_destroy(&parsed)
	testing.expect(t, !parsed.ok)
	if !testing.expect_value(t, len(parsed.diagnostics.items), 1) { return }
	span := parsed.diagnostics.items[0].span
	testing.expect_value(t, span.file, "test.bento")
	testing.expect_value(t, span.line, u32(2))
	testing.expect_value(t, span.column, u32(9))
	testing.expect_value(t, parsed.diagnostics.items[0].message, "expected an expression but found ';'")
}

@(test)
test_recovery_keeps_later_declarations :: proc(t: ^testing.T) {
	source := `fn a() {}
fn 1 {}
fn b() -> u32 { return 1; }
struct { x: u32 }
const C: u32 = 1;`
	parsed: Parsed
	parsed_init(&parsed, source)
	defer parsed_destroy(&parsed)
	testing.expect(t, !parsed.ok)
	testing.expect(t, parsed.ast.failed)
	ast := &parsed.ast
	names: [dynamic]string
	defer delete(names)
	poisons := 0
	for id in ast_list(ast, ast.nodes[ast.root].data.(Root).decls) {
		#partial switch d in ast.nodes[id].data {
		case Fn: append(&names, d.name)
		case Const: append(&names, d.name)
		case Poison: poisons += 1
		}
	}
	testing.expect(t, poisons >= 1)
	testing.expect(t, len(names) >= 2)
	if len(names) >= 3 {
		testing.expect_value(t, names[0], "a")
		testing.expect_value(t, names[len(names) - 2], "b")
		testing.expect_value(t, names[len(names) - 1], "C")
	}
}

@(test)
test_recovery_inside_blocks_and_lists :: proc(t: ^testing.T) {
	parsed: Parsed
	parsed_init(&parsed, "fn f() {\n\tlet x = ;\n\tlet y = 2;\n\tg(1, , 2);\n\tz = 1 +;\n\treturn y;\n}")
	defer parsed_destroy(&parsed)
	testing.expect(t, !parsed.ok)
	ast := &parsed.ast
	stmts := function_body(&parsed)
	lets := 0
	returns := 0
	for id in stmts {
		#partial switch _ in ast.nodes[id].data {
		case Let: lets += 1
		case Return: returns += 1
		}
	}
	testing.expect_value(t, returns, 1)
	testing.expect(t, lets >= 1)
	testing.expect(t, parsed.diagnostics.error_count >= 2)
}

@(test)
test_missing_semicolon_points_at_previous_line :: proc(t: ^testing.T) {
	parsed: Parsed
	parsed_init(&parsed, "fn f() {\n\tlet x = 1\n\tlet y = 2;\n}")
	defer parsed_destroy(&parsed)
	testing.expect(t, !parsed.ok)
	testing.expect(t, has_error(&parsed, "expected ';'"))
	testing.expect_value(t, parsed.diagnostics.items[0].span.line, u32(2))
}

@(test)
test_unterminated_input :: proc(t: ^testing.T) {
	for source in ([]string{"fn f(", "fn f() {", "struct S {", "const X = [", "const X = f(1,", "[[", "fn f() { if x {", "const X = <a: 3", "fn f() { let [a, b"}) {
		parsed: Parsed
		parsed_init(&parsed, source)
		testing.expect(t, !parsed.ok, source)
		testing.expect(t, parsed.diagnostics.error_count > 0, source)
		parsed_destroy(&parsed)
	}
}

@(test)
test_lexer_errors_are_reported_once :: proc(t: ^testing.T) {
	parsed: Parsed
	parsed_init(&parsed, "const X = 12abc;\nconst Y = 1;")
	defer parsed_destroy(&parsed)
	testing.expect(t, !parsed.ok)
	testing.expect_value(t, parsed.diagnostics.error_count, 1)
	testing.expect(t, has_error(&parsed, "invalid suffix"))
}

@(test)
test_attribute_errors :: proc(t: ^testing.T) {
	cases := [][2]string {
		{"[[a]] [[b]] fn f();", "attributes go in a single [[...]]"},
		{"export [[a]] fn f();", "attributes go before 'export'"},
		{"[[export]] fn f();", "'export' is a keyword"},
		{"[[]] fn f();", "an attribute name"},
		{"const fn f(a: u32, self: u32);", "'self' can only be the first parameter"},
		{"const if x {}", "must be inside a function"},
	}
	for c in cases {
		parsed: Parsed
		parsed_init(&parsed, c[0])
		testing.expect(t, !parsed.ok, c[0])
		testing.expect(t, has_error(&parsed, c[1]), c[0])
		parsed_destroy(&parsed)
	}
}

@(test)
test_else_if_scope_is_rejected :: proc(t: ^testing.T) {
	parsed: Parsed
	parsed_init(&parsed, "fn f() { if a {} else thread if b {} }")
	defer parsed_destroy(&parsed)
	testing.expect(t, has_error(&parsed, "cannot have a scope of its own"))
}

@(test)
test_nesting_limits :: proc(t: ^testing.T) {
	deep := strings.concatenate({"const X = ", strings.repeat("(", 10_000, context.temp_allocator), "1", strings.repeat(")", 10_000, context.temp_allocator), ";"}, context.temp_allocator)
	parsed: Parsed
	parsed_init(&parsed, deep)
	testing.expect(t, !parsed.ok)
	testing.expect(t, has_error(&parsed, "nesting is too deep"))
	parsed_destroy(&parsed)

	blocks := strings.concatenate({"fn f() ", strings.repeat("{", 5000, context.temp_allocator), strings.repeat("}", 5000, context.temp_allocator)}, context.temp_allocator)
	parsed_init(&parsed, blocks)
	testing.expect(t, has_error(&parsed, "nesting is too deep"))
	parsed_destroy(&parsed)

	moderate := strings.concatenate({"const X = ", strings.repeat("(", 100, context.temp_allocator), "1", strings.repeat(")", 100, context.temp_allocator), ";"}, context.temp_allocator)
	parsed_init(&parsed, moderate)
	testing.expect(t, parsed.ok)
	parsed_destroy(&parsed)

	// Long chains are fine up to the limit.
	long := strings.concatenate({"const X = 1", strings.repeat(" + 1", MAX_CHAIN, context.temp_allocator), ";"}, context.temp_allocator)
	parsed_init(&parsed, long)
	testing.expect(t, parsed.ok)
	parsed_destroy(&parsed)
	too_long := strings.concatenate({"const X = 1", strings.repeat(" + 1", MAX_CHAIN + 1, context.temp_allocator), ";"}, context.temp_allocator)
	parsed_init(&parsed, too_long)
	testing.expect(t, has_error(&parsed, "expression chain is too long"))
	parsed_destroy(&parsed)

	else_chain := strings.concatenate({"fn f() { if a {}", strings.repeat(" else if a {}", 1000, context.temp_allocator), " }"}, context.temp_allocator)
	parsed_init(&parsed, else_chain)
	testing.expect(t, has_error(&parsed, "nesting is too deep"))
	parsed_destroy(&parsed)
}

@(test)
test_empty_and_trivia_only_sources :: proc(t: ^testing.T) {
	for source in ([]string{"", "\xEF\xBB\xBF", "// only a comment\n", "/// doc\n"}) {
		parsed: Parsed
		parsed_init(&parsed, source)
		testing.expect(t, parsed.ok, source)
		testing.expect_value(t, len(ast_list(&parsed.ast, parsed.ast.nodes[parsed.ast.root].data.(Root).decls)), 0)
		parsed_destroy(&parsed)
	}
}

// ---- corpus ----

collect_bento_files :: proc(dir: string, files: ^[dynamic]string) -> bool {
	entries, err := os.read_all_directory_by_path(dir, context.allocator)
	if err != nil { return false }
	defer os.file_info_slice_delete(entries, context.allocator)
	ok := true
	for entry in entries {
		if entry.type == .Directory {
			ok &&= collect_bento_files(entry.fullpath, files)
		} else if strings.has_suffix(entry.name, ".bento") {
			append(files, strings.clone(entry.fullpath))
		}
	}
	return ok
}

// parse_file parses one file and returns its node count, or -1 on errors.
parse_file :: proc(t: ^testing.T, path: string) -> int {
	data, err := os.read_entire_file(path, context.allocator)
	if !testing.expectf(t, err == nil, "cannot read %s: %v", path, err) { return -1 }
	defer delete(data)
	source := string(data)
	parsed: Parsed
	parsed_init(&parsed, source)
	defer parsed_destroy(&parsed)
	// Lexing alone must also finish without error tokens.
	tokens := lex_all(source)
	defer delete(tokens)
	for token in tokens {
		testing.expectf(t, token.kind != .Error, "%s: lex error at byte %d: %s", path, token.start, token.error)
	}
	if !parsed.ok {
		text := ir.diagnostics_format(&parsed.diagnostics)
		defer delete(text)
		testing.expectf(t, false, "%s has parse errors:\n%s", path, text)
		return -1
	}
	testing.expect(t, !parsed.ast.failed)
	return len(parsed.ast.nodes)
}

@(test)
test_std_module_parses :: proc(t: ^testing.T) {
	path := fmt.tprintf("%s../../../third_party/shokado/std.bento", #directory)
	nodes := parse_file(t, path)
	testing.expect(t, nodes > 1000, "std.bento should produce many nodes")
}

@(test)
test_shader_corpus_parses :: proc(t: ^testing.T) {
	root := fmt.tprintf("%s../../../shaders", #directory)
	files: [dynamic]string
	defer {
		for file in files { delete(file) }
		delete(files)
	}
	testing.expectf(t, collect_bento_files(root, &files), "cannot read directory %s", root)
	testing.expect_value(t, len(files), 32)
	for file in files { parse_file(t, file) }
}

// Damaged input must still parse to completion: cut a real file short and
// delete single bytes or punctuation, and expect no crash and no hang.
@(test)
test_damaged_input_terminates :: proc(t: ^testing.T) {
	path := fmt.tprintf("%s../../../shaders/lib/rope.bento", #directory)
	data, err := os.read_entire_file(path, context.allocator)
	if !testing.expectf(t, err == nil, "cannot read %s: %v", path, err) { return }
	defer delete(data)
	source := string(data)
	for cut := 0; cut < len(source); cut += 23 {
		parsed: Parsed
		parsed_init(&parsed, source[:cut])
		parsed_destroy(&parsed)
	}
	for at := 0; at < len(source); at += 17 {
		damaged := strings.concatenate({source[:at], source[at + 1:]}, context.temp_allocator)
		parsed: Parsed
		parsed_init(&parsed, damaged)
		parsed_destroy(&parsed)
	}
	for at := 0; at < len(source); at += 1 {
		if !strings.contains_rune("([{)]};,:", rune(source[at])) { continue }
		damaged := strings.concatenate({source[:at], source[at + 1:]}, context.temp_allocator)
		parsed: Parsed
		parsed_init(&parsed, damaged)
		testing.expect_value(t, parsed.ok, parsed.diagnostics.error_count == 0)
		parsed_destroy(&parsed)
	}
}
