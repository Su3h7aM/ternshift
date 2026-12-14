package bento

import "core:strings"

// Lexer turns Bento source text into tokens. It never fails: invalid input
// becomes an Error token and lexing resumes after it.
Lexer :: struct {
	source: string,
	pos: int,
	previous: Token_Kind,
}

lexer_init :: proc(source: string) -> Lexer {
	bom := len(source) >= 3 && source[:3] == "\xEF\xBB\xBF"
	return {source = source, pos = 3 if bom else 0}
}

// lexer_next returns the next token, or an EOF token at the end of the source.
lexer_next :: proc(l: ^Lexer) -> (token: Token) {
	doc, error_start, error := skip_trivia(l)
	start := l.pos
	token.doc = doc
	c := peek(l, 0)
	switch {
	case error != "":
		token.kind, token.error = .Error, error
		start = error_start
	case l.pos >= len(l.source):
		token.kind = .EOF
	case is_alpha(c) || is_swizzle(l):
		token.kind = lex_identifier(l)
	case is_digit(c):
		token.kind, token.error = lex_number(l)
	case c == '"':
		token.kind, token.error = lex_string(l)
	case:
		kind, length := lex_punctuator(l)
		if length == 0 {
			token.error = "unexpected character"
		} else {
			token.kind = kind
			l.pos += length
		}
	}
	if token.error != "" {
		token.kind = .Error
		if l.pos == start { l.pos += 1 } // always make progress
		for l.pos < len(l.source) && l.source[l.pos] & 0xc0 == 0x80 { l.pos += 1 } // whole UTF-8 sequence
	}
	token.start, token.end = u32(start), u32(l.pos)
	l.previous = token.kind
	return
}

@(private = "file")
peek :: proc(l: ^Lexer, ahead: int) -> u8 {
	return l.source[l.pos + ahead] if l.pos + ahead < len(l.source) else 0
}

@(private = "file")
is_digit :: proc(c: u8) -> bool { return c >= '0' && c <= '9' }

@(private = "file")
is_alpha :: proc(c: u8) -> bool { return c == '_' || (c | 0x20 >= 'a' && c | 0x20 <= 'z') }

@(private = "file")
is_alnum :: proc(c: u8) -> bool { return is_alpha(c) || is_digit(c) }

@(private = "file")
digit_value :: proc(c: u8) -> int {
	switch {
	case is_digit(c): return int(c - '0')
	case c | 0x20 >= 'a' && c | 0x20 <= 'z': return int(c | 0x20 - 'a') + 10
	}
	return 255
}

// skip_trivia skips whitespace and comments. It returns the doc comment
// directly before the next token and, for an unterminated block comment, an
// error with the offset where the comment started.
@(private = "file")
skip_trivia :: proc(l: ^Lexer) -> (string, int, string) {
	source := l.source
	start, depth := 0, 0
	doc_start, doc_end := 0, 0
	after_doc := false
	for {
		c, n := peek(l, 0), peek(l, 1)
		switch {
		case depth > 0 && l.pos >= len(source):
			return source[doc_start:doc_end], start, "unterminated block comment"
		case c == '/' && n == '*':
			if depth == 0 { start = l.pos }
			depth += 1
			after_doc = false
			l.pos += 2
		case depth > 0 && c == '*' && n == '/':
			depth -= 1
			l.pos += 2
		case depth > 0 || c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f':
			l.pos += 1
		case c == '/' && n == '/':
			end := l.pos
			for end < len(source) && source[end] != '\n' && source[end] != '\r' { end += 1 }
			line := source[l.pos:end]
			is_doc := len(line) >= 3 && line[:3] == "///" && !(len(line) >= 4 && line[3] == '/')
			if is_doc {
				if !after_doc { doc_start = l.pos }
				doc_end = end
			}
			after_doc = is_doc
			l.pos = end
		case:
			return source[doc_start:doc_end], 0, ""
		}
	}
}

@(private = "file")
lex_identifier :: proc(l: ^Lexer) -> Token_Kind {
	start := l.pos
	for {
		for is_alnum(peek(l, 0)) { l.pos += 1 }
		if peek(l, 0) != ':' || peek(l, 1) != ':' || !is_alpha(peek(l, 2)) { break }
		l.pos += 2
	}
	return keyword_kind(l.source[start:l.pos])
}

// A zero or one after a dot followed by a lane letter is a swizzle such as
// `.0x`, which lexes as an identifier.
@(private = "file")
is_swizzle :: proc(l: ^Lexer) -> bool {
	c := peek(l, 0)
	if l.previous != .Dot || (c != '0' && c != '1') { return false }
	i := 1
	for is_digit(peek(l, i)) { i += 1 }
	return strings.index_byte("xyzwrgba", peek(l, i)) >= 0
}

@(private = "file")
skip_digits :: proc(l: ^Lexer) {
	for is_digit(peek(l, 0)) || peek(l, 0) == '_' { l.pos += 1 }
}

@(private = "file")
lex_number :: proc(l: ^Lexer) -> (kind: Token_Kind, error: string) {
	kind = .Int
	radix := 0
	if peek(l, 0) == '0' {
		switch peek(l, 1) {
		case 'x', 'X': radix = 16
		case 'b', 'B': radix = 2
		case 'o', 'O': radix = 8
		}
	}
	if radix != 0 {
		l.pos += 2
		digits := 0
		for is_alnum(peek(l, 0)) {
			c := peek(l, 0)
			if c != '_' && digit_value(c) >= radix { return .Error, "invalid digit in number literal" }
			if c != '_' { digits += 1 }
			l.pos += 1
		}
		if digits == 0 { return .Error, "expected digits after number prefix" }
		return
	}
	skip_digits(l)
	// A dot is a fraction only before a digit, so `0..n` is a range.
	if peek(l, 0) == '.' && is_digit(peek(l, 1)) {
		kind = .Float
		l.pos += 1
		skip_digits(l)
	}
	sign := peek(l, 1)
	skip := 2 if sign == '+' || sign == '-' else 1
	if (peek(l, 0) | 0x20) == 'e' && is_digit(peek(l, skip)) {
		kind = .Float
		l.pos += skip
		skip_digits(l)
	}
	if is_alpha(peek(l, 0)) { return .Error, "invalid suffix on number literal" }
	return
}

@(private = "file")
lex_string :: proc(l: ^Lexer) -> (kind: Token_Kind, error: string) {
	l.pos += 1
	for {
		c := peek(l, 0)
		if l.pos >= len(l.source) || c == '\n' || c == '\r' { return .Error, "unterminated string literal" }
		if c == '"' {
			l.pos += 1
			return .String, ""
		}
		l.pos += 2 if c == '\\' else 1
	}
}

// operator lexes an operator `c`, optionally doubled (`**`) and optionally
// followed by `=`. The kinds are those of the plain, compound, doubled and
// doubled compound forms, with EOF for forms that do not exist.
@(private = "file")
operator :: proc(l: ^Lexer, plain, compound: Token_Kind, doubled := Token_Kind.EOF, doubled_compound := Token_Kind.EOF) -> (Token_Kind, int) {
	kind, compound := plain, compound
	twice := doubled != .EOF && peek(l, 1) == peek(l, 0)
	if twice { kind, compound = doubled, doubled_compound }
	length := 2 if twice else 1
	if compound != .EOF && peek(l, length) == '=' { return compound, length + 1 }
	return kind, length
}

@(private = "file")
lex_punctuator :: proc(l: ^Lexer) -> (Token_Kind, int) {
	c, n, m := peek(l, 0), peek(l, 1), peek(l, 2)
	if c == '-' && n == '>' { return .Arrow, 2 }
	if c == '.' && n == '.' && (m == '<' || m == '.') { return .XRange if m == '<' else .Ellipsis, 3 }
	switch c {
	case '(': return .LParen, 1
	case ')': return .RParen, 1
	case '[': return .LBracket, 1
	case ']': return .RBracket, 1
	case '{': return .LBrace, 1
	case '}': return .RBrace, 1
	case ',': return .Comma, 1
	case ';': return .Semi, 1
	case '$': return .Dollar, 1
	case '?': return .Question, 1
	case '~': return .BNot, 1
	case ':': return operator(l, .Colon, .Define)
	case '.': return operator(l, .Dot, .EOF, .DDot, .IRange)
	case '=': return operator(l, .Assign, .Eq)
	case '!': return operator(l, .LNot, .Ne)
	case '<': return operator(l, .Lt, .Leq, .LShift, .CLShift)
	case '>': return operator(l, .Gt, .Geq, .RShift, .CRShift)
	case '+': return operator(l, .Add, .CAdd)
	case '-': return operator(l, .Sub, .CSub)
	case '*': return operator(l, .Mul, .CMul, .Pow, .CPow)
	case '/': return operator(l, .Div, .CDiv)
	case '%': return operator(l, .Mod, .CMod)
	case '&': return operator(l, .BAnd, .CBAnd, .LAnd, .CLAnd)
	case '|': return operator(l, .BOr, .CBOr, .LOr, .CLOr)
	case '^': return operator(l, .BXor, .CBXor)
	case '@': return operator(l, .At, .CAt)
	}
	return .EOF, 0
}
