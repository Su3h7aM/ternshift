package tokenizer

import "core:unicode"

// split_pieces_gpt4o splits text with the GPT-4o pre-tokenizer that Inkling-2
// ships (llama.cpp's LLAMA_VOCAB_PRE_TYPE_GPT4O), the regex
//
//	[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//	|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//	|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
//
// matched by hand with the regex engine's leftmost-first alternation and
// greedy backtracking, with letter case as llama.cpp's adapted regex sees it
// (see gpt4o_upper). `runes` and `starts` hold the decoded text and the byte offset
// of every rune, with one extra entry for the end.
@(private)
split_pieces_gpt4o :: proc(text: string, runes: []rune, starts: []int, pieces: ^[dynamic]string) {
	count := len(runes)
	for i := 0; i < count; {
		end := gpt4o_match(runes, i)
		if end <= i {
			end = i + 1
		}
		append(pieces, text[starts[i]:starts[end]])
		i = end
	}
}

// gpt4o_match returns the end of the regex match that starts at rune `at`.
@(private)
gpt4o_match :: proc(runes: []rune, at: int) -> int {
	count := len(runes)
	r := runes[at]
	// Alternatives 1 and 2: a word with an optional one-rune prefix.
	if gpt4o_prefix(r) && at + 1 < count {
		if end := gpt4o_lower_word(runes, at + 1); end > 0 {
			return end
		}
	}
	if end := gpt4o_lower_word(runes, at); end > 0 {
		return end
	}
	if gpt4o_prefix(r) && at + 1 < count {
		if end := gpt4o_upper_word(runes, at + 1); end > 0 {
			return end
		}
	}
	if end := gpt4o_upper_word(runes, at); end > 0 {
		return end
	}
	// \p{N}{1,3}
	if unicode.is_number(r) {
		end := at + 1
		for end < count && end - at < 3 && unicode.is_number(runes[end]) {
			end += 1
		}
		return end
	}
	// ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
	{
		start := at
		if r == ' ' && at + 1 < count && gpt4o_other(runes[at + 1]) {
			start = at + 1
		}
		if gpt4o_other(runes[start]) {
			end := start + 1
			for end < count && gpt4o_other(runes[end]) {
				end += 1
			}
			for end < count && (runes[end] == '\r' || runes[end] == '\n' || runes[end] == '/') {
				end += 1
			}
			return end
		}
	}
	// The three whitespace alternatives share one maximal run.
	if unicode.is_space(r) {
		run_end := at
		last_newline := -1
		for run_end < count && unicode.is_space(runes[run_end]) {
			if runes[run_end] == '\r' || runes[run_end] == '\n' {
				last_newline = run_end
			}
			run_end += 1
		}
		// \s*[\r\n]+ backtracks to the last newline of the run.
		if last_newline >= 0 {
			return last_newline + 1
		}
		// \s+(?!\S) keeps the last space for the word after it.
		if run_end == count || run_end - at == 1 {
			return run_end
		}
		return run_end - 1
	}
	return at + 1
}

// gpt4o_prefix reports whether `r` may be the optional `[^\r\n\p{L}\p{N}]`.
@(private)
gpt4o_prefix :: proc(r: rune) -> bool {
	return r != '\r' && r != '\n' && !unicode.is_letter(r) && !unicode.is_number(r)
}

// gpt4o_other reports whether `r` is in `[^\s\p{L}\p{N}]`.
@(private)
gpt4o_other :: proc(r: rune) -> bool {
	return !unicode.is_space(r) && !unicode.is_letter(r) && !unicode.is_number(r)
}

// gpt4o_upper reports whether `r` is in llama.cpp's adapted upper class
// `(?=[\p{L}\p{M}])[^a-z]`. llama.cpp collapses every non-ASCII codepoint to
// its category before matching, so only ASCII letters have a case there and a
// non-ASCII letter or mark is in both classes. Following that keeps its ids.
@(private)
gpt4o_upper :: proc(r: rune) -> bool {
	if r < 0x80 {
		return 'A' <= r && r <= 'Z'
	}
	return unicode.is_letter(r) || is_mark(r)
}

// gpt4o_lower reports whether `r` is in the adapted lower class
// `(?=[\p{L}\p{M}])[^A-Z]`.
@(private)
gpt4o_lower :: proc(r: rune) -> bool {
	if r < 0x80 {
		return 'a' <= r && r <= 'z'
	}
	return unicode.is_letter(r) || is_mark(r)
}

// gpt4o_lower_word matches `U*L+` and a contraction from `start`, where U and
// L are the two letter classes, and returns its end or -1. The greedy U* gives
// back runes until L+ can match one.
@(private)
gpt4o_lower_word :: proc(runes: []rune, start: int) -> int {
	count := len(runes)
	upper_end := start
	for upper_end < count && gpt4o_upper(runes[upper_end]) {
		upper_end += 1
	}
	if upper_end < count && gpt4o_lower(runes[upper_end]) {
		end := upper_end + 1
		for end < count && gpt4o_lower(runes[end]) {
			end += 1
		}
		return gpt4o_contraction(runes, end)
	}
	// Backtrack: the last rune of the U run that is also in L ends the word,
	// because every rune after it is not in L.
	for back := upper_end - 1; back >= start; back -= 1 {
		if gpt4o_lower(runes[back]) {
			return gpt4o_contraction(runes, back + 1)
		}
	}
	return -1
}

// gpt4o_upper_word matches `U+L*` and a contraction from `start`, or returns -1.
@(private)
gpt4o_upper_word :: proc(runes: []rune, start: int) -> int {
	count := len(runes)
	end := start
	for end < count && gpt4o_upper(runes[end]) {
		end += 1
	}
	if end == start {
		return -1
	}
	for end < count && gpt4o_lower(runes[end]) {
		end += 1
	}
	return gpt4o_contraction(runes, end)
}

// gpt4o_contraction extends `end` over the contraction llama.cpp spells
// `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])`: ASCII case only.
@(private)
gpt4o_contraction :: proc(runes: []rune, end: int) -> int {
	count := len(runes)
	if end + 1 >= count || runes[end] != '\'' {
		return end
	}
	first := ascii_lower(runes[end + 1])
	switch first {
	case 's', 't', 'm', 'd':
		return end + 2
	}
	if end + 2 < count {
		second := ascii_lower(runes[end + 2])
		if (first == 'r' && second == 'e') || (first == 'v' && second == 'e') || (first == 'l' && second == 'l') {
			return end + 3
		}
	}
	return end
}

@(private)
ascii_lower :: proc(r: rune) -> rune {
	if 'A' <= r && r <= 'Z' {
		return r + ('a' - 'A')
	}
	return r
}
