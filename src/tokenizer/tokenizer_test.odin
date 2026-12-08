package tokenizer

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
