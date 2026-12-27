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

// ---- expressions ----

// ---- statements ----

// ---- declarations and types ----

// ---- errors ----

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
