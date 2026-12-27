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
gpt4o_splits_whitespace_runs :: proc(t: ^testing.T) {
	// \s+(?!\S) leaves the last space to the next word.
	expect_gpt4o_pieces(t, "a  b", {"a", " ", " b"})
	// \s*[\r\n]+ ends at the last newline of the run.
	expect_gpt4o_pieces(t, "a\n\nb", {"a", "\n\n", "b"})
	expect_gpt4o_pieces(t, "a  \n  b", {"a", "  \n", " ", " b"})
	// Trailing whitespace is one piece.
	expect_gpt4o_pieces(t, "a   ", {"a", "   "})
}
