package tokenizer

import "core:testing"

// expect_gpt4o_pieces splits `text` with the Inkling-2 pre-tokenizer and
// compares the pieces with `want`.
@(private)
expect_gpt4o_pieces :: proc(t: ^testing.T, text: string, want: []string, loc := #caller_location) {
	tokenizer := Tokenizer{config = Config{pre_type = .Inkling2}}
	pieces, err := split_pieces(&tokenizer, text)
	defer delete(pieces)
	testing.expect_value(t, err, Tokenize_Error.None, loc)
	if !testing.expectf(t, len(pieces) == len(want), "%q: got %q, want %q", text, pieces, want, loc = loc) {
		return
	}
	for piece, index in pieces {
		testing.expectf(t, piece == want[index], "%q piece %d: got %q, want %q", text, index, piece, want[index], loc = loc)
	}
}

@(test)
gpt4o_splits_words_with_a_leading_space :: proc(t: ^testing.T) {
	expect_gpt4o_pieces(t, "Hello world", {"Hello", " world"})
}

@(test)
gpt4o_splits_camel_case_at_the_capital :: proc(t: ^testing.T) {
	expect_gpt4o_pieces(t, "HelloWorld ABCdef", {"Hello", "World", " ABCdef"})
}

@(test)
gpt4o_keeps_contractions_on_the_word :: proc(t: ^testing.T) {
	expect_gpt4o_pieces(t, "I'm don't THEY'RE we'Ll", {"I'm", " don't", " THEY'RE", " we'Ll"})
}

@(test)
gpt4o_keeps_unicode_letters_and_marks_in_one_word :: proc(t: ^testing.T) {
	expect_gpt4o_pieces(t, "café naïve Ünïcode", {"café", " naïve", " Ünïcode"})
	// A combining mark stays on its base letter, and after a space it starts
	// a word with the space as prefix.
	expect_gpt4o_pieces(t, "e\u0301x \u0301a", {"e\u0301x", " \u0301a"})
}

@(test)
gpt4o_groups_digits_by_three :: proc(t: ^testing.T) {
	expect_gpt4o_pieces(t, "12345 abc", {"123", "45", " abc"})
	expect_gpt4o_pieces(t, "x1234", {"x", "123", "4"})
}

@(test)
gpt4o_splits_whitespace_runs :: proc(t: ^testing.T) {
	// \s+(?!\S) leaves the last space to the next word.
	expect_gpt4o_pieces(t, "a  b", {"a", " ", " b"})
	// \s*[\r\n]+ ends at the last newline of the run.
	expect_gpt4o_pieces(t, "a\n\nb", {"a", "\n\n", "b"})
	expect_gpt4o_pieces(t, "a  \n  b", {"a", "  \n", " ", " b"})
	// Trailing whitespace is one piece.
	expect_gpt4o_pieces(t, "a   ", {"a", "   "})
}

@(test)
gpt4o_splits_punctuation_with_trailing_newlines :: proc(t: ^testing.T) {
	expect_gpt4o_pieces(t, "hello, world!\n", {"hello", ",", " world", "!\n"})
	// A punctuation rune is the optional prefix of the word after it.
	expect_gpt4o_pieces(t, "a/b", {"a", "/b"})
}

@(test)
gpt4o_encodes_special_tokens_whole :: proc(t: ^testing.T) {
	tokens := [?]string{"<|message_user|>", "<|content_text|>", "<|end_message|>", "hi", "h", "i"}
	types := [?]i32 {
		i32(Token_Type.Control),
		i32(Token_Type.Control),
		i32(Token_Type.Control),
		i32(Token_Type.Normal),
		i32(Token_Type.Normal),
		i32(Token_Type.Normal),
	}
	tokenizer, err := init(
		{
			pre_type = .Inkling2,
			tokens = tokens[:],
			token_types = types[:],
			bos_id = -1,
			eos_id = -1,
			ignore_merges = true,
		},
	)
	if !testing.expect_value(t, err, Tokenize_Error.None) {
		return
	}
	defer destroy(&tokenizer)
	ids, encode_err := encode(&tokenizer, "<|message_user|><|content_text|>hi<|end_message|>", true)
	defer delete(ids)
	testing.expect_value(t, encode_err, Tokenize_Error.None)
	want := [?]i32{0, 1, 3, 2}
	if testing.expect_value(t, len(ids), len(want)) {
		for id, index in ids {
			testing.expect_value(t, id, want[index])
		}
	}
}
