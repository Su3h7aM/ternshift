package tokenizer

import "core:fmt"
import "core:math/rand"
import "core:testing"
import "core:unicode/utf8"

@(test)
protected_ranges_read_control_spellings_as_text :: proc(t: ^testing.T) {
	tokens := [?]string{"A", "<", "|", "c", ">", "<|c|>", "<t>"}
	types := [?]i32{1, 1, 1, 1, 1, i32(Token_Type.Control), i32(Token_Type.User_Defined)}
	tokenizer, err := init({tokens = tokens[:], token_types = types[:]})
	testing.expect(t, err == .None)
	defer destroy(&tokenizer)
	// Text: template "<|c|>", request data "A<|c|><t>", template "<|c|>".
	text := "<|c|>A<|c|><t><|c|>"
	protected := [1][2]int{{5, 14}}
	ids, encode_err := encode_protected(&tokenizer, text, protected[:])
	defer delete(ids)
	testing.expect(t, encode_err == .None)
	want := [?]i32{5, 0, 1, 2, 3, 2, 4, 6, 5}
	testing.expectf(t, slice_equal(ids, want[:]), "got %v", ids)
}

// An answer that comes back as text keeps the tokens that the cache holds for the same
// text, up to the first difference. A control token never matches its spelling.
@(test)
align_keeps_the_held_tokens_of_equal_text :: proc(t: ^testing.T) {
	tokens := [?]string{"a", "b", "ab", "c", "<e>"}
	types := [?]i32{1, 1, 1, 1, i32(Token_Type.Control)}
	tokenizer, err := init({tokens = tokens[:], token_types = types[:]})
	testing.expect(t, err == .None)
	defer destroy(&tokenizer)
	cases := [?]struct {ids, held, want: []i32} {
		{{3, 2, 4, 3}, {3, 0, 1, 4}, {3, 0, 1, 4, 3}},
		{{0, 1, 3}, {2}, {2, 3}},
		{{2, 0, 3}, {0, 1, 1}, {0, 1, 0, 3}},
		{{2, 3}, {0}, {2, 3}},
		{{2, 3}, {4, 2, 3}, {2, 3}},
		{{0, 1}, {}, {0, 1}},
	}
	for c in cases {
		got := align(&tokenizer, c.ids, c.held)
		testing.expectf(t, slice_equal(got, c.want), "align(%v, %v) = %v, want %v", c.ids, c.held, got, c.want)
		if raw_data(got) != raw_data(c.ids) {
			delete(got)
		}
	}
}

@(private = "file")
slice_equal :: proc(a, b: []i32) -> bool {
	if len(a) != len(b) {
		return false
	}
	for value, index in a {
		if value != b[index] {
			return false
		}
	}
	return true
}

// Rescan_Symbol is the compacted symbol of the original merge loop.
@(private)
Rescan_Symbol :: struct {start, end: int}

// encode_piece_rescan keeps the original O(L^2) merge loop: rescans every pair,
// merges the lowest-ranked one, and shifts the tail. It is the oracle the
// heap-based encoder is compared against, and it decides ties by taking the
// first pair it meets.
@(private)
encode_piece_rescan :: proc(t: ^Tokenizer, piece: string, output: ^[dynamic]i32) {
	encoded, _ := encode_bytes(piece)
	defer delete(encoded, context.allocator)
	symbols := make([dynamic]Rescan_Symbol, context.allocator)
	defer delete(symbols)
	for i := 0; i < len(encoded); {
		_, n := utf8.decode_rune_in_string(encoded[i:])
		if n <= 0 { break }
		append(&symbols, Rescan_Symbol{i, i + n}); i += n
	}
	symbol_count := len(symbols)
	for {
		best_rank := 1<<30
		best_index := -1
		for i := 0; i+1 < symbol_count; i += 1 {
			if rank, ok := t.merge_ranks[Merge_Pair{encoded[symbols[i].start:symbols[i].end], encoded[symbols[i+1].start:symbols[i+1].end]}]; ok && rank < best_rank { best_rank = rank; best_index = i }
		}
		if best_index < 0 { break }
		symbols[best_index].end = symbols[best_index+1].end
		for j := best_index+1; j+1 < symbol_count; j += 1 { symbols[j] = symbols[j+1] }
		symbol_count -= 1
	}
	for i := 0; i < symbol_count; i += 1 {
		symbol := symbols[i]
		fragment := encoded[symbol.start:symbol.end]
		if id, ok := t.vocab[fragment]; ok {
			append(output, id)
			continue
		}
		for atom_start := 0; atom_start < len(fragment); {
			_, n := utf8.decode_rune_in_string(fragment[atom_start:])
			if n <= 0 { break }
			if atom_id, found := t.vocab[fragment[atom_start:atom_start+n]]; found { append(output, atom_id) }
			atom_start += n
		}
	}
}

// expect_piece_matches_rescan compares the heap encoder against the oracle and
// reports the first piece that diverges.
@(private)
expect_piece_matches_rescan :: proc(t: ^testing.T, tokenizer: ^Tokenizer, piece: string, label: string) -> bool {
	got := make([dynamic]i32, context.allocator)
	defer delete(got)
	want := make([dynamic]i32, context.allocator)
	defer delete(want)
	encode_piece(tokenizer, piece, &got)
	encode_piece_rescan(tokenizer, piece, &want)
	if len(got) != len(want) {
		return testing.expectf(t, false, "%s %q: got %v, want %v", label, piece, got[:], want[:])
	}
	for id, index in got {
		if id != want[index] {
			return testing.expectf(t, false, "%s %q: token %d is %d, want %d", label, piece, index, id, want[index])
		}
	}
	return true
}

@(test)
bpe_heap_matches_rescan_on_random_pieces :: proc(t: ^testing.T) {
	atoms := [?]string{"a", "b", "c", "d", "ab", "abc", "abcd", "abcabc", "cdba"}
	merges := make([dynamic]string, context.allocator)
	defer {
		for merge in merges { delete(merge) }
		delete(merges)
	}
	rand.reset(0x5EED_1234)
	// Ranks come from a small range on purpose: equal ranks on different pairs are
	// what the leftmost tie-break has to resolve the same way both encoders do.
	for _ in 0 ..< 64 {
		left := atoms[rand.int_max(len(atoms))]
		right := atoms[rand.int_max(len(atoms))]
		append(&merges, fmt.aprintf("%s %s", left, right))
	}
	tokenizer, err := init({tokens = atoms[:], merges = merges[:]})
	if !testing.expect_value(t, err, Tokenize_Error.None) {
		return
	}
	defer destroy(&tokenizer)

	buffer: [32]u8
	for _ in 0 ..< 400 {
		length := 1 + rand.int_max(len(buffer))
		for i in 0 ..< length {
			buffer[i] = u8('a') + u8(rand.int_max(4))
		}
		piece := string(buffer[:length])
		if !expect_piece_matches_rescan(t, &tokenizer, piece, "random") {
			return
		}
	}
}
