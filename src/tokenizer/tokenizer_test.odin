package tokenizer

import "core:mem"
import "core:strings"
import "core:testing"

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
			kind := t.special_types[token]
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
