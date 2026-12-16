package model

import "core:math"
import "core:slice"
import "core:strings"
import "core:testing"
import "../gguf"
import modeldir "../modeldir"
import tokenizer "../tokenizer"

// Integration tests on the real Inkling-2-Mini GSQ-RCO IQ3_XXS trunk and its
// DSpark Q8_0 draft. They run on the CPU only and skip unless `mise run test
// --models` is used with TERNSHIFT_MODEL_DIR holding the
// `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF` tree.

INKLING2_REAL_PHYSICAL :: 24
INKLING2_REAL_VISITS :: 48
INKLING2_REAL_VOCAB :: 200058
INKLING2_REAL_EOS :: i32(200006)
INKLING2_REAL_PROMPT :: "The quick brown fox jumps over the lazy dog."
INKLING2_REAL_CHAT :: "<|message_user|><|content_text|>What is 2+2?<|end_message|><|message_model|>"

@(private)
Inkling2_Real :: struct {
	file: ^gguf.File,
	weights: Inkling2_Weights,
}

// inkling2_real_open loads the trunk, or returns false after a SKIPPED line
// or a test failure.
@(private)
inkling2_real_open :: proc(t: ^testing.T, real: ^Inkling2_Real) -> bool {
	path := modeldir.inkling2_path()
	if path == "" {
		return false
	}
	file, open_err := gguf.open(path)
	if !testing.expectf(t, open_err == .None, "open %s: %v", path, open_err) {
		return false
	}
	weights, failure := inkling2_weights_load(file)
	if !testing.expectf(t, failure == "", "load %s: %s", path, failure) {
		gguf.close(file)
		return false
	}
	real^ = {file = file, weights = weights}
	return true
}

@(private)
inkling2_real_close :: proc(real: ^Inkling2_Real) {
	inkling2_weights_destroy(&real.weights)
	gguf.close(real.file)
	real^ = {}
}

@(test)
inkling2_real_load_and_tokenize :: proc(t: ^testing.T) {
	real: Inkling2_Real
	if !inkling2_real_open(t, &real) {
		return
	}
	defer inkling2_real_close(&real)
	cfg := &real.weights.cfg
	testing.expect_value(t, len(real.weights.layers), INKLING2_REAL_PHYSICAL)
	testing.expect_value(t, len(real.weights.layers)+(cfg.passes-1)*(cfg.core_end-cfg.core_start), INKLING2_REAL_VISITS)
	testing.expect_value(t, cfg.n_vocab_unpadded, INKLING2_REAL_VOCAB)
	testing.expect(t, cfg.n_vocab_padded >= cfg.n_vocab_unpadded)

	tok, tok_err := load_tokenizer(real.file)
	if !testing.expectf(t, tok_err == .None, "tokenizer: %v", tok_err) {
		return
	}
	defer tokenizer.destroy(&tok)
	testing.expect_value(t, tok.config.eos_id, INKLING2_REAL_EOS)
	testing.expect_value(t, len(tok.config.tokens), INKLING2_REAL_VOCAB)

	for text in ([]string{INKLING2_REAL_PROMPT, INKLING2_REAL_CHAT}) {
		ids, encode_err := tokenizer.encode(&tok, text, true)
		if !testing.expectf(t, encode_err == .None && len(ids) > 0, "encode %q: %v", text, encode_err) {
			continue
		}
		defer delete(ids)
		for id in ids {
			testing.expectf(t, id >= 0 && int(id) < INKLING2_REAL_VOCAB, "id %d outside the vocabulary", id)
		}
		decoded, decode_err := tokenizer.decode(&tok, ids, context.temp_allocator)
		testing.expectf(t, decode_err == .None && decoded == text, "roundtrip %q -> %q (%v)", text, decoded, decode_err)
	}

	// Each chat marker is one special token, not split into pieces.
	chat, chat_err := tokenizer.encode(&tok, INKLING2_REAL_CHAT, true)
	if testing.expect(t, chat_err == .None) {
		defer delete(chat)
		for marker in ([]string{"<|message_user|>", "<|content_text|>", "<|end_message|>", "<|message_model|>"}) {
			id, found := slice.linear_search(tok.config.tokens, marker)
			testing.expectf(t, found && slice.contains(chat, i32(id)), "chat prompt lacks special token %s", marker)
		}
		testing.expect(t, len(chat) < len(INKLING2_REAL_CHAT)/2)
	}
}

@(test)
inkling2_real_dspark_load :: proc(t: ^testing.T) {
	draft_path := modeldir.inkling2_dspark_path()
	if draft_path == "" {
		return
	}
	real: Inkling2_Real
	if !inkling2_real_open(t, &real) {
		return
	}
	defer inkling2_real_close(&real)
	draft_file, open_err := gguf.open(draft_path)
	if !testing.expectf(t, open_err == .None, "open %s: %v", draft_path, open_err) {
		return
	}
	defer gguf.close(draft_file)
	target_tokens, _ := gguf.get_string_array(real.file, "tokenizer.ggml.tokens")
	draft, failure := dflash_weights_load(draft_file, &real.weights, target_tokens)
	if !testing.expectf(t, failure == "", "load %s: %s", draft_path, failure) {
		return
	}
	defer dflash_weights_destroy(&draft)
	block, _ := gguf.get_u32(draft_file, "dflash.block_size")
	testing.expect_value(t, block, u32(DFLASH_BLOCK))
	testing.expectf(t, slice.equal(draft.target_layers, []i32{5, 23, 41, 48}), "target layers %v", draft.target_layers)
	testing.expect_value(t, draft.vocab, INKLING2_REAL_VOCAB)
	testing.expect_value(t, draft.width, real.weights.cfg.width)
	testing.expect_value(t, len(draft.layers), 3)
	testing.expect(t, draft.rank > 0 && draft.w1.rows == draft.vocab && draft.w2.rows == draft.vocab)
	testing.expect(t, draft.bias.rows > 0 && draft.joint_bias.rows > 0)
	markov, _ := gguf.get_bool(draft_file, "dflash.has_markov_context")
	testing.expect(t, markov)

	// The draft shares the trunk's embedding and LM head, and a draft state
	// fits next to a small trunk state.
	testing.expect(t, raw_data(draft.embedding.data) == raw_data(real.weights.embedding.data))
	testing.expect(t, raw_data(draft.output.data) == raw_data(real.weights.output.data))
	trunk: Inkling2_State
	if !testing.expect(t, inkling2_state_init(&trunk, &real.weights, 64)) {
		return
	}
	defer inkling2_state_destroy(&trunk)
	state: DFlash_State
	testing.expect(t, dflash_state_init(&state, &draft, &trunk))
	dflash_state_destroy(&state)
}

@(test)
inkling2_real_cpu_prefill_decode_smoke :: proc(t: ^testing.T) {
	real: Inkling2_Real
	if !inkling2_real_open(t, &real) {
		return
	}
	defer inkling2_real_close(&real)
	tok, tok_err := load_tokenizer(real.file)
	if !testing.expectf(t, tok_err == .None, "tokenizer: %v", tok_err) {
		return
	}
	defer tokenizer.destroy(&tok)
	ids, encode_err := tokenizer.encode(&tok, "Hello, world", true)
	if !testing.expectf(t, encode_err == .None && len(ids) >= 3, "encode: %v (%d ids)", encode_err, len(ids)) {
		return
	}
	defer delete(ids)
	prompt := ids[:3]

	state: Inkling2_State
	if !testing.expect(t, inkling2_state_init(&state, &real.weights, 8, 4)) {
		return
	}
	defer inkling2_state_destroy(&state)
	vocab := real.weights.cfg.n_vocab_unpadded
	check :: proc(t: ^testing.T, logits: []f32, vocab: int, label: string) -> i32 {
		testing.expectf(t, len(logits) == vocab, "%s: %d logits, want %d", label, len(logits), vocab)
		for value, index in logits {
			if !math.is_nan(value) && !math.is_inf(value) {
				continue
			}
			testing.expectf(t, false, "%s: logit %d is %v", label, index, value)
			break
		}
		token := argmax(logits)
		testing.expectf(t, token >= 0 && int(token) < vocab, "%s: argmax %d outside the vocabulary", label, token)
		return token
	}

	logits, ok := inkling2_forward(&real.weights, &state, prompt, 0)
	if !testing.expect(t, ok, "prefill") {
		return
	}
	next := check(t, logits, vocab, "prefill")
	testing.expect_value(t, state.position, len(prompt))
	if next < 0 {
		return
	}
	logits, ok = inkling2_forward(&real.weights, &state, []i32{next}, state.position)
	if testing.expect(t, ok, "decode") {
		_ = check(t, logits, vocab, "decode")
		testing.expect_value(t, state.position, len(prompt)+1)
	}
	piece, _ := tokenizer.decode_token(&tok, next, context.temp_allocator)
	testing.expectf(t, !strings.contains(piece, "\x00"), "first token %d decodes to %q", next, piece)
}
