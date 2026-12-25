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

// function_body parses `fn f() { <body> }` and returns the statements.
function_body :: proc(parsed: ^Parsed) -> []Node_Id {
	root := parsed.ast.nodes[parsed.ast.root].data.(Root)
	fn := parsed.ast.nodes[ast_list(&parsed.ast, root.decls)[0]].data.(Fn)
	return ast_list(&parsed.ast, parsed.ast.nodes[fn.body].data.(Block).stmts)
}

// ---- expressions ----

// ---- statements ----

@(test)
test_pattern_spread_must_end :: proc(t: ^testing.T) {
	parsed: Parsed
	parsed_init(&parsed, "fn f() { let [...a, b] = c; let ok = 1; }")
	defer parsed_destroy(&parsed)
	testing.expect(t, !parsed.ok)
	testing.expect(t, has_error(&parsed, "'...' can only end a pattern"))
}

// ---- declarations and types ----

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
