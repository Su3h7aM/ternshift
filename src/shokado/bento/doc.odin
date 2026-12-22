/*
Package bento reads Bento source text, the shader language of this engine,
into a syntax tree and checks it. There is a lexer, a flat AST, a parser and a
semantic checker, and an emitter that lowers a checked module into IR.

Lexer turns source into Tokens: UTF-8 BOM skipping, `//` and `///` doc
comments, nested block comments, identifiers joined by `::`, integer and float
literals with `_` separators and `0x`, `0b`, `0o` prefixes, strings, and every
operator and range. Invalid input becomes an Error token, never a failure.
Operator precedence lives in the token table, from `||` (1) up to `@` (6).

AST owns every node of one file in a flat array, addressed by Node_Id, with
lists of children in a second array addressed by Node_Range. Node.data is a
tagged union with one struct per construct: declarations, statements,
expressions, types and attributes. Names and literal text are slices of the
source, which the caller keeps alive. Node_Id 0 (NIL) means "absent".

parse reads one file with recursive descent and precedence climbing. Syntax
errors go to an ir.Diagnostics and become Poison nodes, so one mistake does not
hide the rest of the file. Nesting is limited by MAX_DEPTH and MAX_CHAIN so
that later passes can recurse over any tree the parser returns.

	diagnostics: ir.Diagnostics
	ir.diagnostics_init(&diagnostics)
	defer ir.diagnostics_destroy(&diagnostics)
	ast, ok := bento.parse(source, &diagnostics, "kernel.bento")
	defer bento.ast_destroy(&ast)

check resolves names and imports, infers and checks types, deduces generics,
picks overloads and folds constants. Declarations are registered before any is
resolved, so their order in the file does not matter. An import goes through an
Import_Provider, which returns the ir.Module of a module that `check` produced.
A Registry lets importers read the declaration syntax behind such a module, for
shapes the IR cannot hold, such as `[vector; const N]T` parameters. Without one
they read only the IR: types, constants, features and functions with their IR
signature. The Sema_Result gives the type of every node, folded constants, the
overload each call chose, math flags per function and block, and the scope each
region runs in. Feature conditions such as `Feature.Field == .Variant` stay
symbolic, so a generic `const if` on a feature is checked in every branch.
Feature fields and functions can use `requires` with boolean logic, equality
and enum comparisons. Bare names inside a feature refer to its own members.
Specialization checks the clauses of enabled boolean fields, bound nonboolean
fields and functions instantiated for the selected entry point.

In a compute entry point, `wg.size` for a `std::WorkGroup` context is a
constant `u32x3` when all workgroup dimensions are literal. A `std::Dispatch`
context exposes the same size through `d.workgroup.size`. A specialization
constant dimension keeps its runtime value while literal lanes still fold.

Overload choice follows the reference compiler: a generic candidate costs far
more than a plain one, and a literal that does not land on its fallback type
(`i32`, `f32` or `b32`) costs one, with one more for an integer literal that is
not an `i32` or `f32`. A tie is ambiguous.

	registry: bento.Registry
	bento.registry_init(&registry)
	result, ok := bento.check(&ast, &diagnostics, {provider = provider, registry = &registry})
	defer bento.sema_destroy(result)

emit_module fills in the function bodies of a checked module. Entry points bind
their resource struct as globals, mutable locals live in slots at the top of the
function, and a call to an `[[opcode]]` function becomes that instruction.
`const if` and `const for` stay constant regions, with a folded condition
choosing its branch. Calls to functions of other modules go through external
declarations and imports, and calls to generic functions carry their arguments
for the linker. compile_source runs parse, check and emit in one step.

The verifier takes every load as varying per thread, so it flags barriers and
subgroup operations under a `workgroup if` that reads a push constant, and it
has no operand for the value of a `const N` generic. The tests list what they
accept.
*/
package bento
