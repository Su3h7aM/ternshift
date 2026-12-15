package tokenizer

import "core:fmt"
import "core:math/rand"
import "core:mem"
import "core:strings"
import "core:testing"
import "core:unicode/utf8"

@(test)
byte_mapping_round_trip_test :: proc(t: ^testing.T) {
	bytes := make([dynamic]u8, context.allocator)
	for b in 0..=255 { append(&bytes, u8(b)) }
	input := string(bytes[:])
	encoded, encode_err := encode_bytes(input)
	decoded, decode_err := decode_bytes(encoded)
	testing.expect(t, encode_err == .None && decode_err == .None)
	testing.expect(t, decoded == input)
	delete(encoded, context.allocator)
	delete(decoded, context.allocator)
	delete(bytes)
}

@(test)
qwen_combining_mark_pretokenizer_test :: proc(t: ^testing.T) {
	tokenizer := Tokenizer{config = Config{pre_type = .Qwen4}}
	pieces, err := split_pieces(&tokenizer, "e\u0301 café 123")
	testing.expect(t, err == .None)
	testing.expect(t, len(pieces) == 6)
	testing.expect(t, pieces[0] == "e\u0301")
	testing.expect(t, pieces[1] == " café")
	testing.expect(t, pieces[2] == " ")
	testing.expect(t, pieces[3] == "1")
	testing.expect(t, pieces[4] == "2")
	testing.expect(t, pieces[5] == "3")
	delete(pieces)
}

@(test)
special_token_partition_test :: proc(t: ^testing.T) {
	tokens := [?]string{"A", "B", "<|x|>"}
	types := [?]i32{i32(Token_Type.Normal), i32(Token_Type.Normal), i32(Token_Type.User_Defined)}
	config := Config{tokens = tokens[:], token_types = types[:]}
	tokenizer, err := init(config)
	testing.expect(t, err == .None)
	ids, encode_err := encode(&tokenizer, "A<|x|>B", true)
	testing.expect(t, encode_err == .None)
	testing.expect(t, len(ids) == 3 && ids[0] == 0 && ids[1] == 2 && ids[2] == 1)
	decoded, decode_err := decode(&tokenizer, ids[:])
	testing.expect(t, decode_err == .None && decoded == "A<|x|>B")
	delete(decoded, context.allocator)
	delete(ids)
	destroy(&tokenizer)
}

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

@(test)
explicit_allocator_owns_special_groups_and_encoding :: proc(t: ^testing.T) {
	tracker: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracker, context.allocator)
	defer mem.tracking_allocator_destroy(&tracker)
	allocator := mem.tracking_allocator(&tracker)

	tokens := []string{"a", "<s>", "<special>"}
	types := []i32{1, 3, 3}
	tokenizer, err := init({tokens = tokens, token_types = types}, allocator)
	if !testing.expect_value(t, err, Tokenize_Error.None) {
		return
	}
	group := tokenizer.special_by_first['<']
	testing.expect(t, group.allocator == allocator)
	ids, encode_err := encode(&tokenizer, "a<special>a", true, allocator)
	testing.expect_value(t, encode_err, Tokenize_Error.None)
	testing.expect_value(t, len(ids), 3)
	if len(ids) == 3 {
		testing.expect_value(t, ids[1], i32(2))
	}
	delete(ids, allocator)
	destroy(&tokenizer)
	testing.expect_value(t, len(tracker.allocation_map), 0)
}

@(test)
init_checks_bos_and_eos_ids :: proc(t: ^testing.T) {
	tokens := []string{"a", "b"}
	for config in ([]Config{
		{tokens = tokens, bos_id = 2},
		{tokens = tokens, eos_id = 2},
		{tokens = tokens, bos_id = -2},
		{tokens = tokens, eos_id = -2},
		{tokens = tokens, bos_id = -1, add_bos = true},
		{tokens = tokens, eos_id = -1, add_eos = true},
	}) {
		tokenizer, err := init(config)
		if !testing.expect_value(t, err, Tokenize_Error.Invalid_Config) {
			destroy(&tokenizer)
		}
	}

	tokenizer, err := init({tokens = tokens, bos_id = -1, eos_id = -1})
	if testing.expect_value(t, err, Tokenize_Error.None) {
		destroy(&tokenizer)
	}
}

@(test)
greedy_bpe_merge_test :: proc(t: ^testing.T) {
	tokens := [?]string{"a", "b", "ab"}
	merges := [?]string{"a b"}
	config := Config{tokens = tokens[:], merges = merges[:]}
	tokenizer, err := init(config)
	testing.expect(t, err == .None)
	ids, encode_err := encode(&tokenizer, "ab", false)
	testing.expect(t, encode_err == .None)
	testing.expect(t, len(ids) == 1 && ids[0] == 2)
	decoded, decode_err := decode(&tokenizer, ids[:])
	testing.expect(t, decode_err == .None && decoded == "ab")
	delete(decoded, context.allocator)
	delete(ids)
	destroy(&tokenizer)
}

@(test)
unused_token_type_hidden_in_decode_test :: proc(t: ^testing.T) {
	tokens := [?]string{"A", "B", "[PAD248077]", "<|x|>"}
	types := [?]i32{i32(Token_Type.Normal), i32(Token_Type.Normal), i32(Token_Type.Unused), i32(Token_Type.Control)}
	config := Config{tokens = tokens[:], token_types = types[:]}
	tokenizer, err := init(config)
	testing.expect(t, err == .None)
	ids := [?]i32{0, 2, 1, 3, 2, 0}
	decoded, decode_err := decode(&tokenizer, ids[:])
	testing.expect(t, decode_err == .None && decoded == "ABA")
	delete(decoded, context.allocator)
	piece, piece_err := decode_token(&tokenizer, 2)
	testing.expect(t, piece_err == .None && piece == "")
	destroy(&tokenizer)
}

@(test)
ignore_merges_direct_vocab_test :: proc(t: ^testing.T) {
	tokens := [?]string{"hello"}
	config := Config{tokens = tokens[:], ignore_merges = true}
	tokenizer, err := init(config)
	testing.expect(t, err == .None)
	ids, encode_err := encode(&tokenizer, "hello", false)
	testing.expect(t, encode_err == .None)
	testing.expect(t, len(ids) == 1 && ids[0] == 0)
	decoded, decode_err := decode(&tokenizer, ids[:])
	testing.expect(t, decode_err == .None && decoded == "hello")
	delete(decoded, context.allocator)
	delete(ids)
	destroy(&tokenizer)
}

// The pre-index scan, kept as the oracle: every special token is compared at
// every position and the longest hit wins.
@(private)
encode_scanning_every_special :: proc(t: ^Tokenizer, text: string, parse_special: bool) -> []i32 {
	ids := make([dynamic]i32, context.allocator)
	if t.config.add_bos { append(&ids, t.config.bos_id) }
	position, plain_start := 0, 0
	for position < len(text) {
		match, match_id := "", i32(0)
		for token, id in t.special_ids {
			kind := t.config.token_types[id]
			if !parse_special && kind != i32(Token_Type.User_Defined) { continue }
			if len(token) > len(match) && len(token) <= len(text)-position && text[position:position+len(token)] == token { match, match_id = token, id }
		}
		if match == "" { _, n := rune_at(text, position); position += n; continue }
		if position > plain_start { encode_segment(t, text[plain_start:position], &ids, context.allocator) }
		append(&ids, match_id); position += len(match); plain_start = position
	}
	if plain_start < len(text) { encode_segment(t, text[plain_start:], &ids, context.allocator) }
	if t.config.add_eos { append(&ids, t.config.eos_id) }
	return ids[:]
}

@(private)
special_index_fixture :: proc() -> (Tokenizer, Config, bool) {
	tokens := make([dynamic]string, context.allocator)
	types := make([dynamic]i32, context.allocator)
	append(&tokens, "a"); append(&types, i32(Token_Type.Normal))
	append(&tokens, "b"); append(&types, i32(Token_Type.Normal))
	append(&tokens, "c"); append(&types, i32(Token_Type.Normal))
	append(&tokens, " "); append(&types, i32(Token_Type.Normal))
	append(&tokens, "<|"); append(&types, i32(Token_Type.Control))
	append(&tokens, "<|im|>"); append(&types, i32(Token_Type.User_Defined))
	append(&tokens, "<|x|>"); append(&types, i32(Token_Type.User_Defined))
	append(&tokens, "<|im_end|>"); append(&types, i32(Token_Type.Control))
	append(&tokens, "<|im_start|>"); append(&types, i32(Token_Type.Control))
	append(&tokens, ""); append(&types, i32(Token_Type.Control))
	config := Config{tokens = tokens[:], token_types = types[:]}
	tokenizer, err := init(config)
	return tokenizer, config, err == .None
}

@(test)
special_index_matches_the_full_scan_on_a_long_prompt :: proc(t: ^testing.T) {
	tokenizer, config, ok := special_index_fixture()
	testing.expect(t, ok)
	defer destroy(&tokenizer)
	defer delete(config.tokens)
	defer delete(config.token_types)

	prompt := strings.repeat("abc <|im_start|>abc <|im|> <|x|> <|im_end|> <| <|im_st", 200, context.allocator)
	defer delete(prompt)

	for parse_special in ([]bool{true, false}) {
		got, err := encode(&tokenizer, prompt, parse_special)
		testing.expect(t, err == .None)
		want := encode_scanning_every_special(&tokenizer, prompt, parse_special)
		testing.expect(t, len(got) == len(want))
		for i in 0..<min(len(got), len(want)) {
			testing.expectf(t, got[i] == want[i], "token %d: got %d, want %d", i, got[i], want[i])
		}
		delete(got)
		delete(want)
	}
}

@(test)
special_index_prefers_the_longest_match :: proc(t: ^testing.T) {
	tokenizer, config, ok := special_index_fixture()
	testing.expect(t, ok)
	defer destroy(&tokenizer)
	defer delete(config.tokens)
	defer delete(config.token_types)

	ids, err := encode(&tokenizer, "<|im_start|><|im|><|", true)
	testing.expect(t, err == .None)
	defer delete(ids)
	testing.expect(t, len(ids) == 3)
	testing.expect(t, ids[0] == 8 && ids[1] == 5 && ids[2] == 4)

	plain, plain_err := encode(&tokenizer, "<|im_start|><|im|>", false)
	testing.expect(t, plain_err == .None)
	defer delete(plain)
	// Only the user-defined spelling is recognized; the control one falls through
	// to the plain path, where just the "a" of "start" is in the vocabulary.
	testing.expect(t, len(plain) == 2 && plain[0] == 0 && plain[1] == 5)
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

@(test)
bpe_heap_breaks_rank_ties_leftmost :: proc(t: ^testing.T) {
	// Every pair on the left ranks the same as the pair on the right, so only the
	// leftmost position can decide which one merges first.
	tokens := [?]string{"a", "b", "c", "aa", "ab", "bc", "aab", "abc", "aaab"}
	merges := [?]string{"a a", "b c", "a b", "aa b", "aa ab"}
	config := Config{tokens = tokens[:], merges = merges[:]}
	tokenizer, err := init(config)
	if !testing.expect_value(t, err, Tokenize_Error.None) {
		return
	}
	defer destroy(&tokenizer)

	for piece in ([]string{"aabb", "aaaab", "aaab", "abab", "baab", "aaaa"}) {
		if !expect_piece_matches_rescan(t, &tokenizer, piece, "tie") {
			return
		}
	}

	// The leftmost pair merges first, so "aaab" reduces to "aa" + "ab" and then to
	// the single "aaab" token instead of stopping on a right-hand split.
	ids := make([dynamic]i32, context.allocator)
	defer delete(ids)
	encode_piece(&tokenizer, "aaab", &ids)
	if testing.expect_value(t, len(ids), 1) {
		testing.expect_value(t, ids[0], i32(8))
	}
}

@(test)
bpe_heap_merges_a_long_piece :: proc(t: ^testing.T) {
	// A chain that folds the whole piece into one symbol exercises far more
	// merges than one queue fill, and the queue runs near its capacity.
	tokens := make([dynamic]string, context.allocator)
	defer {
		for token in tokens { delete(token) }
		delete(tokens)
	}
	merges := make([dynamic]string, context.allocator)
	defer {
		for merge in merges { delete(merge) }
		delete(merges)
	}
	append(&tokens, strings.repeat("a", 1, context.allocator))
	for length in 2 ..= 96 {
		append(&tokens, strings.repeat("a", length, context.allocator))
		prefix := strings.repeat("a", length - 1, context.allocator)
		append(&merges, fmt.aprintf("%s %s", prefix, "a"))
		delete(prefix, context.allocator)
	}
	tokenizer, err := init({tokens = tokens[:], merges = merges[:]})
	if !testing.expect_value(t, err, Tokenize_Error.None) {
		return
	}
	defer destroy(&tokenizer)

	piece := strings.repeat("a", 96, context.allocator)
	defer delete(piece)
	ids := make([dynamic]i32, context.allocator)
	defer delete(ids)
	encode_piece(&tokenizer, piece, &ids)
	// The lowest rank covers every adjacent "a a" pair, so the piece halves once
	// and stops at 48 "aa" symbols, the same place the full rescan stops.
	if testing.expect_value(t, len(ids), 48) {
		testing.expect_value(t, ids[0], i32(1))
		testing.expect_value(t, ids[47], i32(1))
	}
	testing.expect(t, expect_piece_matches_rescan(t, &tokenizer, piece, "long chain"))
}

@(test)
decode_reuses_one_scratch_buffer :: proc(t: ^testing.T) {
	tokens := [?]string{"abc", "bd", "cd", "abcd"}
	tokenizer, err := init({tokens = tokens[:]})
	if !testing.expect_value(t, err, Tokenize_Error.None) {
		return
	}
	defer destroy(&tokenizer)

	tracker: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracker, context.allocator)
	defer mem.tracking_allocator_destroy(&tracker)
	allocator := mem.tracking_allocator(&tracker)

	ids := make([]i32, 256, context.allocator)
	defer delete(ids, context.allocator)
	for _, index in ids {
		ids[index] = i32(index % len(tokens))
	}

	text, decode_err := decode(&tokenizer, ids, allocator)
	testing.expect_value(t, decode_err, Tokenize_Error.None)
	defer delete(text, allocator)
	// Read the count before the per-token reference decode below allocates.
	allocations := tracker.total_allocation_count

	want := make([dynamic]u8, context.allocator)
	defer delete(want)
	for id in ids {
		next, _ := decode_token(&tokenizer, id, allocator)
		append(&want, ..transmute([]u8)next)
		delete(next, allocator)
	}
	testing.expect_value(t, text, string(want[:]))
	// One scratch buffer and the growing output, not one allocation per token.
	testing.expectf(
		t,
		allocations < 64,
		"decode of %d tokens allocated %d times",
		len(ids),
		allocations,
	)
}
