package bento

import "../ir"

// The parser limits nesting of expressions, types, statements and
// declarations to MAX_DEPTH, and the number of links of one left-nested chain
// such as `a + b + c` or `a.b.c` to MAX_CHAIN, so later passes can recurse over
// the tree safely.
MAX_DEPTH :: 256
MAX_CHAIN :: 1024

// parse parses source into an AST. Syntax errors go to diagnostics, which the
// caller initializes, and become Poison nodes so the rest of the file still
// parses. The result is true when there were no errors. The caller owns the
// AST and must keep source alive while using it.
parse :: proc(source: string, diagnostics: ^ir.Diagnostics, file := "", allocator := context.allocator) -> (ast: AST, ok: bool) {
	errors := diagnostics.error_count
	ast_init(&ast, source, file, allocator)
	p := Parser{ast = &ast, diagnostics = diagnostics, lexer = lexer_init(source)}
	p.stack = make([dynamic]Node_Id, allocator)
	defer delete(p.stack)
	advance(&p)
	decls := parse_list(&p, .EOF, parse_declaration, false, .Stmt)
	ast.root = add(&p, 0, Root{decls})
	ast.nodes[ast.root].end = u32(len(source))
	return ast, !ast.failed && diagnostics.error_count == errors
}

// Parser state. Syntax errors unwind to the innermost list: the current token
// reads as EOF so every rule on the way finishes at once, then the list puts
// the real token back, skips to a point where parsing can resume and records a
// Poison node in place of the failed item.
@(private = "file")
Parser :: struct {
	ast: ^AST,
	diagnostics: ^ir.Diagnostics,
	lexer: Lexer,
	tok, held: Token, // held is the real token while unwinding
	split: Token, // second half of a split `>>` or `>=`
	has_split: bool,
	stack: [dynamic]Node_Id, // children of the lists being parsed
	depth: int,
	open: int, // unclosed brackets consumed so far
	last: u32, // end of the previous token
	header: bool, // braces are blocks, not compound literals
	unwinding: bool,
}

@(private = "file")
Rule :: #type proc(p: ^Parser) -> Node_Id

// ---- tokens, errors and lists ----

@(private = "file")
advance :: proc(p: ^Parser) {
	if p.unwinding { return }
	if token_has(p.tok.kind, .Opens) { p.open += 1 }
	if token_has(p.tok.kind, .Closes) { p.open -= 1 }
	p.last = p.tok.end
	if p.has_split {
		p.tok, p.has_split = p.split, false
	} else {
		p.tok = lexer_next(&p.lexer)
	}
	if p.tok.kind == .Error { error_at(p, p.tok.start, p.tok.end, p.tok.error) }
}

@(private = "file")
accept :: proc(p: ^Parser, kind: Token_Kind) -> bool {
	if p.tok.kind != kind { return false }
	advance(p)
	return true
}

@(private = "file")
expect :: proc(p: ^Parser, kind: Token_Kind) {
	if accept(p, kind) { return }
	at := locate_missing(p) if kind == .Semi else p.tok.start
	fail_unexpected(p, token_name(kind), token_is_symbol(kind), at)
}

@(private = "file")
text :: proc(p: ^Parser) -> string { return p.ast.source[p.tok.start:p.tok.end] }

// peek_char returns the first character after the current token, skipping
// whitespace.
@(private = "file")
peek_char :: proc(p: ^Parser) -> u8 {
	source := p.ast.source
	at := int(p.tok.end)
	for at < len(source) && (source[at] == ' ' || source[at] == '\t' || source[at] == '\n' || source[at] == '\r') { at += 1 }
	return source[at] if at < len(source) else 0
}

// bangs reports whether the current token is a `!` directly followed by open.
@(private = "file")
bangs :: proc(p: ^Parser, open: u8) -> bool {
	at := int(p.tok.start) + 1
	return p.tok.kind == .LNot && at < len(p.ast.source) && p.ast.source[at] == open
}

@(private = "file")
opens_attrs :: proc(p: ^Parser) -> bool {
	at := int(p.tok.start) + 1
	return p.tok.kind == .LBracket && at < len(p.ast.source) && p.ast.source[at] == '['
}

// opens_line_attrs reports whether `[[` is the first thing on its line.
@(private = "file")
opens_line_attrs :: proc(p: ^Parser) -> bool {
	if !opens_attrs(p) { return false }
	source, at := p.ast.source, int(p.tok.start)
	for at > 0 && (source[at - 1] == ' ' || source[at - 1] == '\t') { at -= 1 }
	return at == 0 || source[at - 1] == '\n' || source[at - 1] == '\r'
}

@(private = "file")
error_at :: proc(p: ^Parser, start, end: u32, message: string) {
	if p.unwinding { return }
	ir.diagnostic_add(p.diagnostics, .Error, source_span(p.ast.file, p.ast.source, start, end), message)
}

@(private = "file")
unwind :: proc(p: ^Parser) {
	if p.unwinding { return }
	p.held = p.tok
	p.tok = {kind = .EOF, start = p.held.start, end = p.held.start}
	p.unwinding = true
}

@(private = "file")
fail :: proc(p: ^Parser, at: u32, message: string) {
	error_at(p, at, at, message)
	unwind(p)
}

// locate_missing places "expected ';'" at the end of the previous token when the
// next token is on a later line.
@(private = "file")
locate_missing :: proc(p: ^Parser) -> u32 {
	for i in p.last ..< p.tok.start {
		if p.ast.source[i] == '\n' { return p.last }
	}
	return p.tok.start
}

@(private = "file")
report :: proc(p: ^Parser, what: string, quote: bool, at: u32) {
	if p.tok.kind == .Error || p.unwinding { return } // lexer errors are already reported
	tok := p.tok
	mark := "'" if quote else ""
	span := source_span(p.ast.file, p.ast.source, at, tok.end if at == tok.start else at)
	switch {
	case tok.kind == .EOF:
		ir.diagnostic_addf(p.diagnostics, .Error, span, "expected %s%s%s but found %s", mark, what, mark, token_name(tok.kind))
	case token_is_symbol(tok.kind):
		ir.diagnostic_addf(p.diagnostics, .Error, span, "expected %s%s%s but found '%s'", mark, what, mark, text(p))
	case:
		ir.diagnostic_addf(p.diagnostics, .Error, span, "expected %s%s%s but found %s '%s'", mark, what, mark, token_name(tok.kind), text(p))
	}
}

@(private = "file")
fail_unexpected :: proc(p: ^Parser, what: string, quote: bool, at: u32) {
	report(p, what, quote, at)
	unwind(p)
}

// enter counts one level of nesting. Callers restore p.depth when they return.
@(private = "file")
enter :: proc(p: ^Parser) {
	if p.depth >= MAX_DEPTH {
		fail(p, p.tok.start, "nesting is too deep")
	} else {
		p.depth += 1
	}
}

@(private = "file")
link :: proc(p: ^Parser, chain: ^int) {
	chain^ += 1
	if chain^ > MAX_CHAIN { fail(p, p.tok.start, "expression chain is too long") }
}

@(private = "file")
add :: proc(p: ^Parser, start: u32, data: Node_Data) -> Node_Id {
	append(&p.ast.nodes, Node{start = start, end = max(p.last, start), data = data})
	return Node_Id(len(p.ast.nodes) - 1)
}

@(private = "file")
start_of :: proc(p: ^Parser, id: Node_Id) -> u32 { return p.ast.nodes[id].start }

// end_node extends a node to the end of the last consumed token.
@(private = "file")
end_node :: proc(p: ^Parser, id: Node_Id) {
	node := &p.ast.nodes[id]
	node.end = max(node.end, p.last)
}

@(private = "file")
poison_at :: proc(p: ^Parser, class: Poison_Class, start: u32, partial := NIL) -> Node_Id {
	p.ast.failed = true
	return add(p, start, Poison{class, partial})
}

// poison reports an unexpected token where a node was wanted.
@(private = "file")
poison :: proc(p: ^Parser, class: Poison_Class, what: string) -> Node_Id {
	node := poison_at(p, class, p.tok.start)
	fail_unexpected(p, what, false, p.tok.start)
	return node
}

@(private = "file")
is_poison :: proc(p: ^Parser, id: Node_Id) -> bool {
	_, ok := p.ast.nodes[id].data.(Poison)
	return ok
}

@(private = "file")
commit :: proc(p: ^Parser, mark: int) -> Node_Range {
	range := Node_Range{u32(len(p.ast.children)), u32(len(p.stack) - mark)}
	append(&p.ast.children, ..p.stack[mark:])
	resize(&p.stack, mark)
	return range
}

// open parses with braces allowed as compound literals again, as inside
// parentheses or brackets in an if or for header.
@(private = "file")
open :: proc(p: ^Parser, rule: Rule) -> Node_Id {
	header := p.header
	p.header = false
	node := rule(p)
	p.header = header
	return node
}

// is_start reports whether the current token begins a new declaration or
// statement, which error recovery stops at.
@(private = "file")
is_start :: proc(p: ^Parser, start: u32, separated: bool) -> bool {
	if p.tok.start == start { return false }
	return token_has(p.tok.kind, .Starts) || (!separated && opens_line_attrs(p))
}

// skip discards tokens until the parser can resume: at the list's close, at the
// start of a new item, or after a semicolon. It also consumes the brackets that
// the failed item left open.
@(private = "file")
skip :: proc(p: ^Parser, start: u32, close: Token_Kind, separated: bool, open: int) {
	open, depth := open, 0
	for {
		kind := p.tok.kind
		starts := is_start(p, start, separated)
		opens, closes := token_has(kind, .Opens), token_has(kind, .Closes)
		switch {
		case kind == .EOF:
			return
		case depth != 0:
			if opens { depth += 1 }
			if closes { depth -= 1 }
		case open != 0 && kind != close && !starts:
			if closes { open -= 1 }
			depth = 1 if opens else 0
		case kind == close || starts || (separated && (token_has(kind, .Ends) || (kind == .LBrace && close != .RBrace))):
			return
		case kind == .Semi:
			advance(p)
			return
		case opens:
			depth = 1
		}
		advance(p)
	}
}

@(private = "file")
parse_items :: proc(p: ^Parser, close: Token_Kind, rule: Rule, separated: bool, class: Poison_Class) {
	start := p.tok.start
	poisoned := false
	for ; p.tok.kind != close; start = p.tok.start {
		open := p.open
		if p.tok.kind == .EOF {
			expect(p, close)
			return
		}
		item := rule(p)
		if p.unwinding {
			p.tok, p.unwinding = p.held, false
			skip(p, start, close, separated, p.open - open)
			item = poison_at(p, class, start, item)
		}
		append(&p.stack, item)
		poisoned = is_poison(p, item)
		if separated && !accept(p, .Comma) { break }
	}
	junk := p.tok.start
	if p.tok.kind == close {
		expect(p, close)
		return
	}
	if !poisoned {
		span := source_span(p.ast.file, p.ast.source, locate_missing(p), p.tok.end)
		if p.tok.kind != .Error && !p.unwinding {
			ir.diagnostic_addf(p.diagnostics, .Error, span, "expected ',' or '%s' but found %s", token_name(close), token_name(p.tok.kind))
		}
	}
	for {
		skip(p, start, close, true, 0)
		if !(accept(p, .Comma) || (close == .RBrace && accept(p, .Semi))) { break }
	}
	if p.tok.kind != close {
		unwind(p)
		return
	}
	if !poisoned { append(&p.stack, poison_at(p, class, junk)) }
	expect(p, close)
}

// parse_list parses items up to and including close.
@(private = "file")
parse_list :: proc(p: ^Parser, close: Token_Kind, rule: Rule, separated: bool, class: Poison_Class) -> Node_Range {
	mark := len(p.stack)
	parse_items(p, close, rule, separated, class)
	return commit(p, mark)
}

// parse_group parses a comma separated list between open and close.
@(private = "file")
parse_group :: proc(p: ^Parser, open, close: Token_Kind, rule: Rule, class: Poison_Class) -> Node_Range {
	expect(p, open)
	return parse_list(p, close, rule, true, class)
}

@(private = "file")
parse_name :: proc(p: ^Parser, what: string, spaces := false) -> string {
	kind := p.tok.kind
	if kind != .Ident && !(spaces && token_has(kind, .Space)) {
		fail_unexpected(p, what, false, p.tok.start)
		return ""
	}
	name := text(p)
	advance(p)
	return name
}

// ---- declarations ----

@(private = "file")
parse_declaration :: proc(p: ^Parser) -> Node_Id {
	depth := p.depth
	enter(p)
	defer p.depth = depth
	return parse_attributed(p, parse_declaration_body)
}

@(private = "file")
parse_declaration_body :: proc(p: ^Parser) -> Node_Id {
	start := p.tok.start
	#partial switch p.tok.kind {
	case .Module:
		advance(p)
		name := parse_name(p, "a module name")
		expect(p, .Semi)
		return add(p, start, Module{name})
	case .Import:
		advance(p)
		name := parse_name(p, "a module name")
		expect(p, .Semi)
		return add(p, start, Import{name})
	case .Using:
		advance(p)
		is_module := accept(p, .Module)
		name := parse_name(p, "a module name" if is_module else "a qualified name")
		expect(p, .Semi)
		return add(p, start, Using{name, is_module})
	case .Fn:
		return parse_function(p, start, false)
	case .Const:
		return parse_compile_time(p, false)
	case .Enum, .Domain, .Struct, .Interface, .Type, .Feature:
		return parse_type_declaration(p)
	}
	return poison(p, .Stmt, "a declaration")
}

// parse_attrs parses the `[[...]]` attribute list and a following `export`.
@(private = "file")
parse_attrs :: proc(p: ^Parser) -> (attrs: Node_Range, exported: bool) {
	if opens_attrs(p) {
		expect(p, .LBracket)
		expect(p, .LBracket)
		if p.tok.kind == .RBracket { fail_unexpected(p, "an attribute name", false, p.tok.start) }
		attrs = parse_list(p, .RBracket, parse_attribute, true, .Decl)
		expect(p, .RBracket)
		if opens_attrs(p) { fail(p, p.tok.start, "attributes go in a single [[...]]") }
	}
	if p.tok.kind == .Export {
		advance(p)
		exported = true
		if opens_attrs(p) { fail(p, p.tok.start, "attributes go before 'export'") }
	}
	return
}

@(private = "file")
parse_attribute :: proc(p: ^Parser) -> Node_Id {
	start := p.tok.start
	#partial switch p.tok.kind {
	case .Export:
		fail(p, start, "'export' is a keyword, written after the attributes")
	case .Const:
		fail(p, start, "'const' is a keyword, written as 'const fn'")
	}
	name: string
	if token_is_keyword(p.tok.kind) {
		name = text(p)
		advance(p)
	} else {
		name = parse_name(p, "an attribute name", true)
	}
	args: Node_Range
	if p.tok.kind == .LParen { args = parse_group(p, .LParen, .RParen, parse_item, .Expr) }
	return add(p, start, Attr{name, args})
}

// parse_attributed parses attributes, then the node, and attaches both.
@(private = "file")
parse_attributed :: proc(p: ^Parser, rule: Rule) -> Node_Id {
	doc, start := p.tok.doc, p.tok.start
	attrs, exported := parse_attrs(p)
	if rule == parse_statement_body && !exported && attrs.count == 1 && p.tok.kind == .Semi {
		if attr, ok := p.ast.nodes[ast_list(p.ast, attrs)[0]].data.(Attr); ok && attr.name == "assume" {
			if attr.args.count != 1 { fail(p, start, "'assume' takes one condition") }
			advance(p)
			return add(p, start, Expr_Stmt{expr = ast_list(p.ast, attr.args)[0], assume = true})
		}
	}
	return attach_info(p, rule(p), start, Decl_Info{doc, attrs, exported})
}

// attach_info stores the info in a declaration, or wraps nodes that have no
// place for it, but only when there is something to keep.
@(private = "file")
attach_info :: proc(p: ^Parser, id: Node_Id, start: u32, info: Decl_Info) -> Node_Id {
	#partial switch &d in p.ast.nodes[id].data {
	case Fn: d.info = info
	case Struct: d.info = info
	case Enum: d.info = info
	case Domain: d.info = info
	case Alias: d.info = info
	case Const: d.info = info
	case:
		if info.attrs.count == 0 && !info.exported { return id }
		return add(p, start, Attributed{info.attrs, info.exported, id})
	}
	return id
}

@(private = "file")
parse_function :: proc(p: ^Parser, start: u32, is_const: bool) -> Node_Id {
	advance(p) // fn
	fn := Fn{is_const = is_const}
	fn.name = parse_name(p, "a function name")
	fn.generics = parse_parameters(p, .LBracket, .RBracket, parse_generic)
	fn.params, fn.ret = parse_signature(p)
	for id, i in ast_list(p.ast, fn.params) {
		param, ok := p.ast.nodes[id].data.(Param)
		if !ok || !param.is_self { continue }
		if i == 0 {
			fn.has_self = true
		} else {
			error_at(p, p.ast.nodes[id].start, p.ast.nodes[id].end, "'self' can only be the first parameter")
		}
	}
	if accept(p, .With) { fn.with = parse_group(p, .LParen, .RParen, parse_with_param, .Decl) }
	fn.requires = parse_requires(p)
	if p.tok.kind != .Semi {
		fn.body = parse_block(p)
	} else {
		expect(p, .Semi)
	}
	return add(p, start, fn)
}

// parse_signature parses `(params) -> result`.
@(private = "file")
parse_signature :: proc(p: ^Parser) -> (params: Node_Range, ret: Node_Id) {
	expect(p, .LParen)
	params = parse_list(p, .RParen, parse_param, true, .Decl)
	if !accept(p, .Arrow) { return }
	if p.tok.kind != .LParen { return params, parse_binding_type(p) }
	start := p.tok.start
	elems := parse_group(p, .LParen, .RParen, parse_type, .Type)
	if elems.count == 1 { return params, ast_list(p.ast, elems)[0] }
	return params, add(p, start, Type_Tuple{elems})
}

@(private = "file")
parse_param :: proc(p: ^Parser) -> Node_Id {
	doc := p.tok.doc
	attrs, exported := parse_attrs(p)
	start := p.tok.start
	param := Param{info = {doc, attrs, exported}}
	param.is_const = accept(p, .Const)
	const_fn := param.is_const && p.tok.kind == .Fn
	param.is_const &&= !const_fn
	param.is_self = p.tok.kind == .Self
	if param.is_self || (p.tok.kind == .Ident && peek_char(p) == ':') {
		param.name = text(p)
		advance(p)
		expect(p, .Colon)
	}
	param.type = parse_binding_type(p)
	if const_fn {
		if fn, ok := &p.ast.nodes[param.type].data.(Type_Function); ok { fn.is_const = true }
	}
	return add(p, start, param)
}

@(private = "file")
parse_generic :: proc(p: ^Parser) -> Node_Id {
	doc := p.tok.doc
	attrs, exported := parse_attrs(p)
	start := p.tok.start
	name := parse_name(p, "a generic parameter name")
	constraint := parse_type(p) if accept(p, .Colon) else NIL
	return add(p, start, Generic{name, {doc, attrs, exported}, constraint})
}

@(private = "file")
parse_struct_param :: proc(p: ^Parser) -> Node_Id {
	doc := p.tok.doc
	start := p.tok.start
	expect(p, .Const)
	attrs, exported := parse_attrs(p)
	name := parse_name(p, "a parameter name")
	expect(p, .Colon)
	type := parse_type(p)
	return add(p, start, Param{name, {doc, attrs, exported}, type, true, false})
}

@(private = "file")
parse_with_param :: proc(p: ^Parser) -> Node_Id {
	doc := p.tok.doc
	attrs, exported := parse_attrs(p)
	start := p.tok.start
	name := parse_name(p, "a name")
	expect(p, .Colon)
	return add(p, start, With_Param{name, {doc, attrs, exported}, parse_type(p)})
}

// parse_with_type parses a context of a function type, whose name is optional.
@(private = "file")
parse_with_type :: proc(p: ^Parser) -> Node_Id {
	start := p.tok.start
	name: string
	if p.tok.kind == .Ident && peek_char(p) == ':' {
		name = text(p)
		advance(p)
		expect(p, .Colon)
	}
	return add(p, start, With_Param{name = name, type = parse_type(p)})
}

// parse_parameters parses an optional bracketed list that starts with open.
@(private = "file")
parse_parameters :: proc(p: ^Parser, open_kind, close: Token_Kind, rule: Rule) -> Node_Range {
	if p.tok.kind != open_kind { return {} }
	return parse_group(p, open_kind, close, rule, .Decl)
}

// parse_requires parses an optional `requires` clause.
@(private = "file")
parse_requires :: proc(p: ^Parser) -> Node_Id {
	if !accept(p, .Requires) { return NIL }
	p.header = true
	clause := parse_expr(p)
	p.header = false
	return clause
}

@(private = "file")
parse_type_declaration :: proc(p: ^Parser) -> Node_Id {
	start := p.tok.start
	#partial switch p.tok.kind {
	case .Struct, .Feature, .Interface:
		kind := p.tok.kind
		advance(p)
		s := Struct{is_feature = kind == .Feature}
		s.name = parse_name(p, "a feature name" if kind == .Feature else "a struct name")
		s.generics = parse_parameters(p, .LBracket, .RBracket, parse_generic)
		s.params = parse_parameters(p, .LParen, .RParen, parse_struct_param)
		s.requires = parse_requires(p)
		s.fields = parse_group(p, .LBrace, .RBrace, parse_field, .Decl)
		node := add(p, start, s)
		if kind != .Interface { return node }
		error_at(p, start, start + 9, "'interface' is reserved, use a struct for the inputs and outputs of a stage")
		return poison_at(p, .Stmt, start, node)
	case .Enum:
		advance(p)
		e := Enum{}
		e.name = parse_name(p, "an enum name")
		if accept(p, .Colon) { e.underlying = parse_type(p) }
		e.enumerators = parse_group(p, .LBrace, .RBrace, parse_enumerator, .Decl)
		return add(p, start, e)
	case .Domain:
		advance(p)
		d := Domain{}
		d.name = parse_name(p, "a domain name")
		if accept(p, .Colon) { d.underlying = parse_type(p) }
		d.items = parse_group(p, .LBrace, .RBrace, parse_item, .Expr)
		return add(p, start, d)
	}
	advance(p) // type
	a := Alias{}
	a.name = parse_name(p, "a type name")
	expect(p, .Assign)
	a.type = parse_type(p)
	expect(p, .Semi)
	return add(p, start, a)
}

@(private = "file")
parse_field :: proc(p: ^Parser) -> Node_Id {
	if p.tok.kind == .Ellipsis {
		start := p.tok.start
		advance(p)
		return add(p, start, Spread{parse_type(p)})
	}
	doc := p.tok.doc
	attrs, exported := parse_attrs(p)
	start := p.tok.start
	name := parse_name(p, "a field name", true)
	expect(p, .Colon)
	type := parse_type(p)
	requires := parse_requires(p)
	return add(p, start, Field{name, {doc, attrs, exported}, type, requires})
}

@(private = "file")
parse_enumerator :: proc(p: ^Parser) -> Node_Id {
	doc := p.tok.doc
	attrs, exported := parse_attrs(p)
	start := p.tok.start
	name := parse_name(p, "an enumerator name")
	value := parse_expr(p) if accept(p, .Assign) else NIL
	return add(p, start, Enumerator{name, {doc, attrs, exported}, value})
}

// parse_compile_time parses a constant, a `const fn`, or inside a function a
// `const if` or `const for`.
@(private = "file")
parse_compile_time :: proc(p: ^Parser, inside: bool) -> Node_Id {
	start := p.tok.start
	advance(p) // const
	#partial switch p.tok.kind {
	case .Fn:
		if !inside { return parse_function(p, start, true) }
	case .If, .For:
		if !inside {
			node := poison_at(p, .Stmt, p.tok.start)
			fail(p, p.tok.start, "'const if' and 'const for' must be inside a function")
			return node
		}
		if p.tok.kind == .If { return parse_if(p, .None, start, true) }
		return parse_for(p, .None, start, true)
	}
	return parse_const_rest(p, start)
}

@(private = "file")
parse_const_rest :: proc(p: ^Parser, start: u32) -> Node_Id {
	name := parse_name(p, "a constant name")
	type := parse_type(p) if accept(p, .Colon) else NIL
	expect(p, .Assign)
	value := parse_expr(p)
	expect(p, .Semi)
	return add(p, start, Const{name = name, type = type, value = value})
}

@(private = "file")
parse_const :: proc(p: ^Parser) -> Node_Id {
	start := p.tok.start
	advance(p)
	return parse_const_rest(p, start)
}

// ---- types ----

@(private = "file")
parse_type :: proc(p: ^Parser) -> Node_Id {
	depth := p.depth
	enter(p)
	defer p.depth = depth
	start := p.tok.start
	#partial switch p.tok.kind {
	case .Ident:
		name := text(p)
		advance(p)
		args: Node_Range
		if bangs(p, '[') { args = parse_generic_args(p) }
		node := add(p, start, Type_Name{name, args})
		if bangs(p, '(') { node = parse_instance(p, node, start) }
		return node
	case .Struct:
		advance(p)
		return add(p, start, Struct{fields = parse_group(p, .LBrace, .RBrace, parse_field, .Decl)})
	case .Fn, .Const:
		f := Type_Function{is_const = accept(p, .Const)}
		expect(p, .Fn)
		f.params, f.ret = parse_signature(p)
		if accept(p, .With) { f.with = parse_group(p, .LParen, .RParen, parse_with_type, .Decl) }
		return add(p, start, f)
	case .LBracket:
		return parse_bracket_type(p)
	}
	return poison(p, .Type, "a type")
}

@(private = "file")
BRACKET_NAMES :: [Bracket_Kind]string {
	.Array = "array",
	.Table = "table",
	.Layer = "layer",
	.Vector = "vector",
	.Matrix = "matrix",
	.Image = "image",
	.Sampled = "sampled",
	.Texture = "texture",
}

// parse_bracket_type parses `[array; N]T`, `[vector; N]T` and the like.
@(private = "file")
parse_bracket_type :: proc(p: ^Parser) -> Node_Id {
	start := p.tok.start
	advance(p) // [
	kind, found := Bracket_Kind.Array, false
	if p.tok.kind == .Ident {
		for name, k in BRACKET_NAMES {
			if name == text(p) { kind, found = k, true }
		}
	}
	if !found {
		report(p, "'array', 'table', 'layer', 'vector', 'matrix', 'image', 'sampled', or 'texture'", false, p.tok.start)
		for depth := 1; depth != 0 && p.tok.kind != .EOF; {
			if token_has(p.tok.kind, .Opens) { depth += 1 }
			if token_has(p.tok.kind, .Closes) { depth -= 1 }
			advance(p)
		}
		elem := parse_type(p)
		return poison_at(p, .Type, start, elem)
	}
	advance(p)
	expect(p, .Semi)
	count: Node_Id
	counted := kind == .Array || kind == .Layer
	cstart := p.tok.start
	switch {
	case kind == .Table:
		count = parse_type(p)
	case (counted && p.tok.kind == .Ident && text(p) == "_") || (kind == .Array && p.tok.kind == .Question):
		op := p.tok.kind
		advance(p)
		count = add(p, cstart, Placeholder{op})
	case accept(p, .Const):
		name := parse_name(p, "a name for the count", true)
		count = add(p, cstart, Generic{name = name})
	case:
		count = open(p, parse_expr)
	}
	expect(p, .RBracket)
	return add(p, start, Type_Bracket{kind, count, parse_type(p)})
}

@(private = "file")
parse_generic_args :: proc(p: ^Parser) -> Node_Range {
	advance(p) // !
	return parse_group(p, .LBracket, .RBracket, parse_argument, .Type)
}

@(private = "file")
parse_argument :: proc(p: ^Parser) -> Node_Id {
	if !token_has(p.tok.kind, .Space) { return parse_type(p) }
	start := p.tok.start
	name := text(p)
	advance(p)
	return add(p, start, Type_Name{name = name})
}

// parse_instance parses `callee!(args)`.
@(private = "file")
parse_instance :: proc(p: ^Parser, callee: Node_Id, start: u32) -> Node_Id {
	advance(p) // !
	args := parse_group(p, .LParen, .RParen, parse_call_arg, .Expr)
	return add(p, start, Instance{callee, args})
}

// parse_space_type parses a type with an optional memory space such as
// `workgroup [array; 64]f32`.
@(private = "file")
parse_space_type :: proc(p: ^Parser, has_space: bool) -> Node_Id {
	if !has_space && !token_has(p.tok.kind, .Space) { return parse_type(p) }
	start := p.tok.start
	space := text(p)
	advance(p)
	target := parse_type(p)
	return add(p, start, Type_Space{space, target})
}

// parse_binding_type parses the type of a variable, parameter or result, which
// may be a reference `&space T`.
@(private = "file")
parse_binding_type :: proc(p: ^Parser) -> Node_Id {
	if p.tok.kind != .BAnd { return parse_space_type(p, false) }
	start := p.tok.start
	advance(p)
	next := peek_char(p)
	is_space := token_has(p.tok.kind, .Space) || (p.tok.kind == .Ident && (is_letter(next) || next == '[' || next == '('))
	if is_space { return add(p, start, Type_Ref{parse_space_type(p, true)}) }
	if p.tok.kind == .LBracket || p.tok.kind == .Ident {
		target := parse_type(p)
		return add(p, start, Type_Ref{add(p, start, Type_Space{"thread", target})})
	}
	return poison(p, .Type, "a memory space after '&'")
}

@(private = "file")
is_letter :: proc(c: u8) -> bool { return c == '_' || (c | 0x20 >= 'a' && c | 0x20 <= 'z') }

// ---- statements ----

@(private = "file")
parse_statement :: proc(p: ^Parser) -> Node_Id {
	depth := p.depth
	enter(p)
	defer p.depth = depth
	return parse_attributed(p, parse_statement_body)
}

@(private = "file")
parse_statement_body :: proc(p: ^Parser) -> Node_Id {
	start := p.tok.start
	#partial switch p.tok.kind {
	case .Return:
		advance(p)
		return add(p, start, Return{parse_list(p, .Semi, parse_item, true, .Expr)})
	case .Let, .With: return parse_let(p)
	case .Const: return parse_compile_time(p, true)
	case .LBrace: return parse_block(p)
	case .If: return parse_if(p, .None, start, false)
	case .For: return parse_for(p, .None, start, false)
	case .Thread, .Simdgroup, .Workgroup: return parse_scoped(p)
	case .Break: return parse_jump(p, .Break)
	case .Continue: return parse_jump(p, .Continue)
	case .Kill: return parse_jump(p, .Kill)
	case .Demote: return parse_jump(p, .Demote)
	case .Enum, .Domain, .Struct, .Interface, .Type: return parse_type_declaration(p)
	}
	return finish_simple(p, parse_expr(p), true)
}

@(private = "file")
parse_block :: proc(p: ^Parser) -> Node_Id {
	depth := p.depth
	enter(p)
	defer p.depth = depth
	start := p.tok.start
	expect(p, .LBrace)
	return add(p, start, Block{parse_list(p, .RBrace, parse_statement, false, .Stmt)})
}

@(private = "file")
parse_jump :: proc(p: ^Parser, kind: Jump_Kind) -> Node_Id {
	start := p.tok.start
	advance(p)
	expect(p, .Semi)
	return add(p, start, Jump{kind})
}

@(private = "file")
is_assignment :: proc(kind: Token_Kind) -> bool { return kind == .Assign || token_has(kind, .Compound) }

// finish_simple completes an expression statement or an assignment whose
// target has been parsed.
@(private = "file")
finish_simple :: proc(p: ^Parser, expr: Node_Id, terminated: bool) -> Node_Id {
	start, kind := start_of(p, expr), p.tok.kind
	stmt: Node_Id
	if is_assignment(kind) {
		advance(p)
		value := parse_expr(p)
		stmt = add(p, start, Assign{.Assign if kind == .Assign else compound_base(kind), expr, value})
	} else {
		stmt = add(p, start, Expr_Stmt{expr = expr})
	}
	if terminated { expect(p, .Semi) }
	end_node(p, stmt)
	return stmt
}

@(private = "file")
parse_binding :: proc(p: ^Parser) -> Node_Id {
	start := p.tok.start
	name := parse_name(p, "a variable name")
	type := parse_binding_type(p) if accept(p, .Colon) else NIL
	return add(p, start, Binding{name, type})
}

@(private = "file")
parse_let :: proc(p: ^Parser) -> Node_Id {
	start := p.tok.start
	is_with := p.tok.kind == .With
	advance(p)
	binding: Node_Id
	switch {
	case is_with:
		bstart := p.tok.start
		binding = add(p, bstart, Binding{type = parse_type(p)})
	case token_has(p.tok.kind, .Opens) || p.tok.kind == .Lt:
		binding = parse_pattern(p)
	case:
		binding = parse_binding(p)
	}
	value: Node_Id
	has_type := false
	placeholder := false
	if b, ok := p.ast.nodes[binding].data.(Binding); ok { has_type, placeholder = b.type != NIL, b.name == "_" }
	if is_with || p.tok.kind == .Assign || !has_type || placeholder {
		expect(p, .Assign)
		value = parse_expr(p)
	}
	expect(p, .Semi)
	return add(p, start, Let{binding, value, is_with})
}

@(private = "file")
parse_pattern :: proc(p: ^Parser) -> Node_Id {
	depth := p.depth
	enter(p)
	defer p.depth = depth
	start := p.tok.start
	opened := p.tok.kind
	close := Token_Kind(int(opened) + 1)
	rule := parse_pattern_item
	if opened == .Lt {
		close = .Gt
		rule = parse_bit_binding
	}
	advance(p)
	if p.tok.kind == close { fail_unexpected(p, "a variable name", false, p.tok.start) }
	items := parse_list(p, close, rule, true, .Decl)
	list := ast_list(p.ast, items)
	for id, i in list[:max(len(list) - 1, 0)] {
		if _, ok := p.ast.nodes[id].data.(Spread); !ok { continue }
		node := p.ast.nodes[id]
		error_at(p, node.start, node.end, "'...' can only end a pattern")
		p.ast.children[int(items.start) + i] = poison_at(p, .Decl, node.start)
	}
	return add(p, start, Pattern{opened, items})
}

@(private = "file")
parse_pattern_item :: proc(p: ^Parser) -> Node_Id {
	start := p.tok.start
	#partial switch p.tok.kind {
	case .Ellipsis:
		advance(p)
		return add(p, start, Spread{})
	case .LBracket, .LBrace, .Lt:
		return parse_pattern(p)
	}
	return parse_binding(p)
}

@(private = "file")
parse_bit_binding :: proc(p: ^Parser) -> Node_Id {
	start := p.tok.start
	name := parse_name(p, "a variable name")
	target := add(p, start, Binding{name = name})
	return parse_bit_width(p, target)
}

@(private = "file")
parse_bit_value :: proc(p: ^Parser) -> Node_Id {
	start := p.tok.start
	if p.tok.kind == .Ident && text(p) == "_" {
		advance(p)
		return parse_bit_width(p, add(p, start, Placeholder{.Ident}))
	}
	return parse_bit_width(p, parse_postfix(p))
}

// parse_bit_width parses `: width` and splits a closing `>` off a `>>` or `>=`.
@(private = "file")
parse_bit_width :: proc(p: ^Parser, target: Node_Id) -> Node_Id {
	expect(p, .Colon)
	width := parse_postfix(p)
	split_angle(p)
	return add(p, start_of(p, target), Bit_Field{target, width})
}

@(private = "file")
split_angle :: proc(p: ^Parser) {
	rest: Token_Kind
	#partial switch p.tok.kind {
	case .Geq: rest = .Assign
	case .RShift: rest = .Gt
	case .CRShift: rest = .Geq
	case: return
	}
	p.split = {kind = rest, start = p.tok.start + 1, end = p.tok.end}
	p.has_split = true
	p.tok.kind, p.tok.end = .Gt, p.tok.start + 1
}

// parse_scoped parses `thread|simdgroup|workgroup` followed by `if` or `for`.
@(private = "file")
parse_scoped :: proc(p: ^Parser) -> Node_Id {
	start := p.tok.start
	scope: Scope
	#partial switch p.tok.kind {
	case .Thread: scope = .Thread
	case .Simdgroup: scope = .Simdgroup
	case .Workgroup: scope = .Workgroup
	}
	advance(p)
	#partial switch p.tok.kind {
	case .If: return parse_if(p, scope, start, false)
	case .For: return parse_for(p, scope, start, false)
	case: return poison(p, .Stmt, "'if' or 'for'")
	}
}

// parse_header parses what can precede the condition of an if or for. It
// returns true when it consumed an initializer and its semicolon, in which case
// the condition follows. Otherwise it parsed the condition itself.
@(private = "file")
parse_header :: proc(p: ^Parser) -> (init, cond: Node_Id, has_init: bool) {
	#partial switch p.tok.kind {
	case .Let: return open(p, parse_let), NIL, true
	case .Const: return open(p, parse_const), NIL, true
	case .Semi:
		expect(p, .Semi)
		return NIL, NIL, true
	}
	expr := parse_expr(p)
	if is_assignment(p.tok.kind) || p.tok.kind == .Semi { return finish_simple(p, expr, true), NIL, true }
	return NIL, expr, false
}

// parse_if parses an if or const if with its else chain. The if keyword is the
// current token.
@(private = "file")
parse_if :: proc(p: ^Parser, scope: Scope, start: u32, constant: bool) -> Node_Id {
	first := parse_if_arm(p, scope, start, constant)
	arm := first
	for accept(p, .Else) {
		kind, at := p.tok.kind, p.tok.start
		if !constant && (kind == .Thread || kind == .Simdgroup || kind == .Workgroup) {
			error_at(p, at, p.tok.end, "an 'else if' cannot have a scope of its own")
			unwind(p)
			return first
		}
		enter(p)
		last := kind == .LBrace if constant else kind != .If
		if constant && !last {
			expect(p, .Const)
			if p.tok.kind != .If { fail_unexpected(p, "if", true, p.tok.start) }
		}
		next := parse_block(p) if last else parse_if_arm(p, scope, at, constant)
		#partial switch &d in p.ast.nodes[arm].data {
		case If: d.else_ = next
		case Const_If: d.else_ = next
		}
		if last { break }
		arm = next
	}
	arm = first
	for {
		next: Node_Id
		#partial switch d in p.ast.nodes[arm].data {
		case If: next = d.else_
		case Const_If: next = d.else_
		}
		end_node(p, arm)
		if next == NIL { break }
		if _, is_block := p.ast.nodes[next].data.(Block); is_block { break }
		arm = next
	}
	return first
}

// parse_if_arm parses `if head { ... }` without its else.
@(private = "file")
parse_if_arm :: proc(p: ^Parser, scope: Scope, start: u32, constant: bool) -> Node_Id {
	p.header = true
	advance(p) // if
	init, cond: Node_Id
	if constant {
		cond = parse_expr(p)
	} else {
		has_init: bool
		init, cond, has_init = parse_header(p)
		if has_init { cond = parse_expr(p) }
	}
	p.header = false
	then := parse_block(p)
	if constant { return add(p, start, Const_If{cond = cond, then = then}) }
	return add(p, start, If{scope = scope, init = init, cond = cond, then = then})
}

@(private = "file")
is_for_in :: proc(p: ^Parser) -> bool {
	source := p.ast.source
	at := int(p.tok.end)
	for at < len(source) && (source[at] == ' ' || source[at] == '\t' || source[at] == '\n' || source[at] == '\r') { at += 1 }
	return p.tok.kind == .Ident && at + 1 < len(source) && source[at] == 'i' && source[at + 1] == 'n' && !(at + 2 < len(source) && (is_letter(source[at + 2]) || (source[at + 2] >= '0' && source[at + 2] <= '9')))
}

// parse_for parses a for or const for. The for keyword is the current token.
@(private = "file")
parse_for :: proc(p: ^Parser, scope: Scope, start: u32, constant: bool) -> Node_Id {
	p.header = true
	advance(p) // for
	init, cond, step, iterable: Node_Id
	if is_for_in(p) {
		bstart := p.tok.start
		init = add(p, bstart, Binding{name = parse_name(p, "a variable name")})
		expect(p, .In)
		iterable = parse_expr(p)
	} else if p.tok.kind != .LBrace {
		has_init: bool
		init, cond, has_init = parse_header(p)
		if has_init {
			if p.tok.kind != .Semi { cond = parse_expr(p) }
			expect(p, .Semi)
			if p.tok.kind != .LBrace { step = finish_simple(p, parse_expr(p), false) }
		}
	}
	p.header = false
	body := parse_block(p)
	switch {
	case constant: return add(p, start, Const_For{init, cond, step, body})
	case iterable != NIL: return add(p, start, For_In{scope, init, iterable, body})
	}
	return add(p, start, For{scope, init, cond, step, body})
}

// ---- expressions ----

@(private = "file")
parse_expr :: proc(p: ^Parser) -> Node_Id {
	depth := p.depth
	enter(p)
	defer p.depth = depth
	start := p.tok.start
	lo := parse_conditional(p)
	op := p.tok.kind
	if op != .DDot && op != .IRange && op != .XRange { return lo }
	advance(p)
	hi := parse_conditional(p) if op != .DDot else NIL
	return add(p, start, Range{op, lo, hi})
}

// parse_conditional parses `c ? a : b`, which nests to the right.
@(private = "file")
parse_conditional :: proc(p: ^Parser) -> Node_Id {
	cond := parse_binary(p, 1)
	if !accept(p, .Question) { return cond }
	then := parse_expr(p)
	expect(p, .Colon)
	return add(p, start_of(p, cond), Conditional{cond, then, parse_expr(p)})
}

// parse_binary parses by precedence climbing, left associative.
@(private = "file")
parse_binary :: proc(p: ^Parser, minimum: int) -> Node_Id {
	lhs := parse_cast(p)
	chain := 0
	for {
		op := p.tok.kind
		level := token_precedence(op)
		if level == 0 || level < minimum { break }
		link(p, &chain)
		advance(p)
		rhs := parse_binary(p, level + 1)
		lhs = add(p, start_of(p, lhs), Binary{op, lhs, rhs})
	}
	return lhs
}

@(private = "file")
parse_cast :: proc(p: ^Parser) -> Node_Id {
	expr := parse_unary(p)
	chain := 0
	for p.tok.kind == .Ident && text(p) == "as" {
		link(p, &chain)
		advance(p)
		type := parse_type(p)
		expr = add(p, start_of(p, expr), Cast{expr, type})
	}
	return expr
}

// parse_unary parses prefix operators. Only the prefix cases recurse into
// themselves, so only they count as nesting.
@(private = "file")
parse_unary :: proc(p: ^Parser) -> Node_Id {
	start, kind := p.tok.start, p.tok.kind
	depth := p.depth
	defer p.depth = depth
	#partial switch kind {
	case .Any, .All:
		enter(p)
		advance(p)
		return add(p, start, Unary{kind, parse_binary(p, token_precedence(.Eq))})
	case .Sub, .LNot, .BNot:
		enter(p)
		advance(p)
		return add(p, start, Unary{kind, parse_unary(p)})
	}
	expr := parse_access(p)
	if accept(p, .Pow) {
		// The exponent is a full unary expression, so `**` nests to the right.
		enter(p)
		expr = add(p, start, Binary{.Pow, expr, parse_unary(p)})
	}
	return expr
}

// parse_access parses references `&x` and dereferences `*x`.
@(private = "file")
parse_access :: proc(p: ^Parser) -> Node_Id {
	start, kind := p.tok.start, p.tok.kind
	if kind != .BAnd && kind != .Mul { return parse_postfix(p) }
	depth := p.depth
	enter(p)
	defer p.depth = depth
	advance(p)
	operand := parse_access(p)
	if kind == .BAnd { return add(p, start, Ref{operand}) }
	return add(p, start, Deref{operand})
}

@(private = "file")
parse_postfix :: proc(p: ^Parser) -> Node_Id {
	expr := parse_primary(p)
	chain := 0
	for {
		kind := p.tok.kind
		if kind != .LParen && kind != .LBracket && kind != .Dot { break }
		link(p, &chain)
		start := start_of(p, expr)
		advance(p)
		#partial switch kind {
		case .LParen:
			expr = add(p, start, Call{expr, parse_list(p, .RParen, parse_call_arg, true, .Expr)})
		case .LBracket:
			expr = add(p, start, Index{expr, parse_list(p, .RBracket, parse_item, true, .Expr)})
		case:
			expr = add(p, start, Field_Expr{expr, parse_name(p, "a field name", true)})
		}
	}
	return expr
}

@(private = "file")
parse_primary :: proc(p: ^Parser) -> Node_Id {
	start := p.tok.start
	#partial switch p.tok.kind {
	case .Ident, .Self:
		return parse_named(p)
	case .LBracket:
		return parse_compound(p, parse_type(p), start)
	case .Dot:
		advance(p)
		return add(p, start, Selector{parse_name(p, "an enumerator name", true)})
	case .True, .False, .Int, .Float, .String:
		kind, literal := p.tok.kind, text(p)
		advance(p)
		return add(p, start, Literal{kind, literal})
	case .LParen:
		advance(p)
		inner := open(p, parse_expr)
		expect(p, .RParen)
		node := &p.ast.nodes[inner]
		node.start, node.end = start, p.last
		return inner
	case .LBrace:
		if !p.header { return parse_compound(p, NIL, start) }
	case .Lt:
		return parse_pack(p)
	}
	return poison(p, .Expr, "an expression")
}

// parse_named parses a name with its generic arguments, instance arguments, or
// compound literal. In an if or for header a brace after the name is the block.
@(private = "file")
parse_named :: proc(p: ^Parser) -> Node_Id {
	start, name := p.tok.start, text(p)
	advance(p)
	args: Node_Range
	if bangs(p, '[') { args = parse_generic_args(p) }
	node := add(p, start, Ident{name, args})
	if bangs(p, '(') { node = parse_instance(p, node, start) }
	if p.tok.kind != .LBrace || p.header { return node }
	head := node
	if instance, ok := p.ast.nodes[node].data.(Instance); ok { head = instance.callee }
	if ident, ok := p.ast.nodes[head].data.(Ident); ok { p.ast.nodes[head].data = Type_Name{ident.name, ident.args} }
	return parse_compound(p, node, start)
}

@(private = "file")
parse_compound :: proc(p: ^Parser, type: Node_Id, start: u32) -> Node_Id {
	items := parse_group(p, .LBrace, .RBrace, parse_initializer, .Expr)
	return add(p, start, Compound{type, items})
}

@(private = "file")
parse_item :: proc(p: ^Parser) -> Node_Id { return open(p, parse_item_rule) }

@(private = "file")
parse_item_rule :: proc(p: ^Parser) -> Node_Id {
	if p.tok.kind != .Ellipsis { return parse_expr(p) }
	start := p.tok.start
	advance(p)
	return add(p, start, Spread{parse_expr(p)})
}

@(private = "file")
parse_initializer :: proc(p: ^Parser) -> Node_Id {
	return open(p, parse_initializer_rule)
}

@(private = "file")
parse_initializer_rule :: proc(p: ^Parser) -> Node_Id {
	key := parse_item_rule(p)
	if p.tok.kind != .Assign { return key }
	if _, spread := p.ast.nodes[key].data.(Spread); spread { return key }
	advance(p)
	return add(p, start_of(p, key), Key_Value{key, parse_expr(p)})
}

// parse_call_arg parses an argument, where a lone `_` leaves a parameter open.
@(private = "file")
parse_call_arg :: proc(p: ^Parser) -> Node_Id {
	next := peek_char(p)
	if p.tok.kind == .Ident && (next == ',' || next == ')') && text(p) == "_" {
		start := p.tok.start
		advance(p)
		return add(p, start, Placeholder{.Ident})
	}
	return parse_item(p)
}

@(private = "file")
parse_pack :: proc(p: ^Parser) -> Node_Id {
	depth := p.depth
	enter(p)
	defer p.depth = depth
	start := p.tok.start
	advance(p) // <
	if p.tok.kind == .Gt { fail_unexpected(p, "a bit field", false, p.tok.start) }
	return add(p, start, Pack{parse_list(p, .Gt, parse_bit_value, true, .Decl)})
}
