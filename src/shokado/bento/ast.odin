package bento

import "../ir"

// Node_Id indexes AST.nodes. Zero is the nil node and means "absent".
Node_Id :: distinct u32
NIL :: Node_Id(0)

// Node_Range selects a run of AST.children.
Node_Range :: struct {
	start, count: u32,
}

// AST owns every node of one parsed source file. Nodes refer to their children
// by id, and lists of children live in the shared children array. Names and
// literal text are slices of source, which the caller keeps alive.
AST :: struct {
	file, source: string,
	nodes: [dynamic]Node,
	children: [dynamic]Node_Id,
	root: Node_Id,
	failed: bool, // some poison node was inserted
}

// Node is a half-open source range and its payload.
Node :: struct {
	start, end: u32,
	data: Node_Data,
}

// Decl_Info is what a declaration carries from before its keyword: the doc
// comment, the `[[...]]` attributes, and the `export` keyword.
Decl_Info :: struct {
	doc: string,
	attrs: Node_Range, // Attr nodes
	exported: bool,
}

Scope :: enum u8 {None, Thread, Simdgroup, Workgroup}
Poison_Class :: enum u8 {Decl, Stmt, Expr, Type}
Jump_Kind :: enum u8 {Break, Continue, Kill, Demote}
Bracket_Kind :: enum u8 {Array, Table, Layer, Vector, Matrix, Image, Sampled, Texture}

// Poison stands for source that failed to parse. Partial is whatever node the
// parser had finished before the error, if any.
Poison :: struct {
	class: Poison_Class,
	partial: Node_Id,
}

Node_Data :: union {
	// Declarations.
	Poison,
	Root,
	Module,
	Import,
	Using,
	Fn,
	Param,
	With_Param,
	Generic,
	Struct,
	Field,
	Enum,
	Enumerator,
	Domain,
	Alias,
	Const,
	Attributed,
	Attr,
	// Statements.
	Binding,
	Pattern,
	Bit_Field,
	Let,
	Block,
	If,
	For,
	For_In,
	Const_If,
	Const_For,
	Return,
	Jump,
	Assign,
	Expr_Stmt,
	// Expressions.
	Ident,
	Literal,
	Selector,
	Unary,
	Ref,
	Deref,
	Binary,
	Range,
	Conditional,
	Cast,
	Spread,
	Key_Value,
	Call,
	Instance,
	Placeholder,
	Index,
	Field_Expr,
	Compound,
	Pack,
	// Types.
	Type_Name,
	Type_Bracket,
	Type_Tuple,
	Type_Ref,
	Type_Function,
	Type_Space,
}

Root :: struct {decls: Node_Range}
Module :: struct {name: string}
Import :: struct {name: string}
Using :: struct {name: string, is_module: bool}

// Fn is a function declaration. Body is NIL for a declaration ending in `;`.
// Requires is an expression. Ret is a type, a Type_Tuple for several results,
// or NIL for none. Generics are Generic nodes, Params are Param nodes and With
// holds With_Param nodes. Has_self is set when the first parameter is `self`.
Fn :: struct {
	name: string,
	info: Decl_Info,
	generics, params, with: Node_Range,
	requires, ret, body: Node_Id,
	is_const, has_self: bool,
}

// Param is a function or struct parameter. For `const fn(...)` the type is a
// Type_Function with is_const set.
Param :: struct {
	name: string,
	info: Decl_Info,
	type: Node_Id,
	is_const, is_self: bool,
}

With_Param :: struct {name: string, info: Decl_Info, type: Node_Id}
Generic :: struct {name: string, info: Decl_Info, constraint: Node_Id}

// Struct is a struct or feature declaration, or an anonymous struct type
// when name is empty. Fields hold Field and Spread nodes, params are const
// Param nodes.
Struct :: struct {
	name: string,
	info: Decl_Info,
	generics, params, fields: Node_Range,
	requires: Node_Id,
	is_feature: bool,
}

Field :: struct {name: string, info: Decl_Info, type, requires: Node_Id}
Enum :: struct {name: string, info: Decl_Info, underlying: Node_Id, enumerators: Node_Range}
Enumerator :: struct {name: string, info: Decl_Info, value: Node_Id}
Domain :: struct {name: string, info: Decl_Info, underlying: Node_Id, items: Node_Range}
Alias :: struct {name: string, info: Decl_Info, type: Node_Id}
Const :: struct {name: string, info: Decl_Info, type, value: Node_Id}

// Attributed wraps a statement or declaration that has no Decl_Info of its own.
Attributed :: struct {
	attrs: Node_Range,
	exported: bool,
	node: Node_Id,
}

Attr :: struct {name: string, args: Node_Range}

// Binding declares one variable. Type is NIL when inferred. A `let with T`
// binding has an empty name.
Binding :: struct {name: string, type: Node_Id}

// Pattern destructures. Open is LBracket, LBrace, LParen or Lt. Items are
// Binding, Pattern, Bit_Field or Poison nodes, and a final Spread for `...`.
Pattern :: struct {open: Token_Kind, items: Node_Range}
Bit_Field :: struct {target, width: Node_Id}
Let :: struct {binding, value: Node_Id, is_with: bool}
Block :: struct {stmts: Node_Range}

// If's condition may be preceded by an initializer statement. Else_ is a
// Block or another If.
If :: struct {scope: Scope, init, cond, then, else_: Node_Id}
For :: struct {scope: Scope, init, cond, step, body: Node_Id}
For_In :: struct {scope: Scope, binding, iterable, body: Node_Id}
Const_If :: struct {cond, then, else_: Node_Id}
Const_For :: struct {init, cond, step, body: Node_Id}
Return :: struct {values: Node_Range}
Jump :: struct {kind: Jump_Kind}

// Assign has op Assign for `=`, or the binary operator of a compound
// assignment, such as Add for `+=`.
Assign :: struct {op: Token_Kind, target, value: Node_Id}
Expr_Stmt :: struct {expr: Node_Id, assume: bool}

// Ident names a value, optionally with `![...]` generic arguments.
Ident :: struct {name: string, args: Node_Range}

// Literal is Int, Float, String, True or False. Number text is unparsed.
Literal :: struct {kind: Token_Kind, text: string}
Selector :: struct {name: string} // `.Name`
Unary :: struct {op: Token_Kind, operand: Node_Id} // Sub, LNot, BNot, Any, All
Ref :: struct {operand: Node_Id}
Deref :: struct {operand: Node_Id}
Binary :: struct {op: Token_Kind, lhs, rhs: Node_Id}

// Range is `lo..hi` (DDot with hi NIL means open ended), `lo..=hi` or `lo..<hi`.
Range :: struct {op: Token_Kind, lo, hi: Node_Id}
Conditional :: struct {cond, then, else_: Node_Id}
Cast :: struct {expr, type: Node_Id}
Spread :: struct {operand: Node_Id}
Key_Value :: struct {key, value: Node_Id}
Call :: struct {callee: Node_Id, args: Node_Range}
Instance :: struct {callee: Node_Id, args: Node_Range} // `callee!(args)`
Placeholder :: struct {op: Token_Kind} // `_` as Ident, or `?` as Question
Index :: struct {base: Node_Id, indices: Node_Range}
Field_Expr :: struct {base: Node_Id, name: string}

// Compound is a literal. Type is NIL for an untyped `{...}`. Items are
// expressions, Spread, or Key_Value nodes.
Compound :: struct {type: Node_Id, items: Node_Range}

// Pack is a bit pack `<value: width, ...>` whose items are Bit_Field nodes.
Pack :: struct {fields: Node_Range}

// Type_Name is a type, optionally with `![...]` generic arguments.
Type_Name :: struct {name: string, args: Node_Range}

// Type_Bracket is `[array; N]T` and the like. Count is an expression, a
// Placeholder for `_` or `?`, a Generic for `const N`, or a type for tables.
Type_Bracket :: struct {kind: Bracket_Kind, count, elem: Node_Id}
Type_Tuple :: struct {elems: Node_Range}
Type_Ref :: struct {target: Node_Id} // `&space T`
Type_Function :: struct {is_const: bool, params: Node_Range, ret: Node_Id, with: Node_Range}
Type_Space :: struct {space: string, target: Node_Id}

ast_init :: proc(ast: ^AST, source: string, file := "", allocator := context.allocator) {
	ast^ = {file = file, source = source}
	ast.nodes = make([dynamic]Node, allocator)
	ast.children = make([dynamic]Node_Id, allocator)
	append(&ast.nodes, Node{}) // NIL
}

ast_destroy :: proc(ast: ^AST) {
	delete(ast.nodes)
	delete(ast.children)
	ast^ = {}
}

ast_node :: proc(ast: ^AST, id: Node_Id) -> ^Node { return &ast.nodes[id] }

// ast_list returns the nodes of a range. The slice is invalidated when nodes
// are added.
ast_list :: proc(ast: ^AST, range: Node_Range) -> []Node_Id {
	return ast.children[range.start:][:range.count]
}

ast_text :: proc(ast: ^AST, id: Node_Id) -> string {
	node := ast.nodes[id]
	return ast.source[node.start:node.end]
}

// ast_span returns the span of a node with its line and column filled in.
ast_span :: proc(ast: ^AST, id: Node_Id) -> ir.Span {
	node := ast.nodes[id]
	return source_span(ast.file, ast.source, node.start, node.end)
}

// source_span builds a span with a one-based line and byte column.
source_span :: proc(file, source: string, start, end: u32) -> ir.Span {
	line, line_start := 1, 0
	for i in 0 ..< min(int(start), len(source)) {
		if source[i] == '\n' {
			line += 1
			line_start = i + 1
		}
	}
	return {file = file, start = start, end = end, line = u32(line), column = start - u32(line_start) + 1}
}

// ast_has_attr reports whether a range of Attr nodes contains name.
ast_has_attr :: proc(ast: ^AST, attrs: Node_Range, name: string) -> bool {
	for id in ast_list(ast, attrs) {
		if attr, ok := ast.nodes[id].data.(Attr); ok && attr.name == name { return true }
	}
	return false
}
