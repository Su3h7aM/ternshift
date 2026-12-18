package model

import "core:testing"
import cpu "../cpu"

// lfm3_mm_test_embed decodes the token embedding rows of `tokens` into one span.
@(private)
lfm3_mm_test_embed :: proc(m: ^Synthetic_Model, tokens: []i32) -> []f32 {
	rows := make([]f32, len(tokens)*SYNTHETIC_EMBEDDING)
	for token, index in tokens {
		cpu.embed_row(m.weights.token_embd.data, m.weights.token_embd.dtype, int(token), SYNTHETIC_EMBEDDING, rows[index*SYNTHETIC_EMBEDDING:][:SYNTHETIC_EMBEDDING])
	}
	return rows
}

// A span whose rows are the embeddings of other tokens must produce exactly the
// forward pass of those tokens, in the batch and the single-token paths.
@(test)
lfm3_multimodal_span_matches_token_forward :: proc(t: ^testing.T) {
	m: Synthetic_Model
	if !synthetic_open(t, &m) {
		return
	}
	defer synthetic_close(&m)

	plain := SYNTHETIC_TOKENS
	// Positions 3..6 carry a placeholder token; the span restores the originals.
	masked := make([]u32, len(plain))
	defer delete(masked)
	for token, index in plain {
		masked[index] = (index >= 3 && index < 7) ? 5 : u32(token)
	}
	rows := lfm3_mm_test_embed(&m, plain[3:7])
	defer delete(rows)
	input := Multimodal_Input{tokens = masked, embed_spans = []Embedding_Span{{3, 4, rows, nil, 0}}}

	want_hidden: [SYNTHETIC_EMBEDDING]f32
	got_hidden: [SYNTHETIC_EMBEDDING]f32
	want := lfm3_forward_batch(&m.weights, &m.state_a, &m.scratch, &m.pool, plain[:], 0, true, last_hidden = want_hidden[:])
	want_copy := make([]f32, len(want))
	defer delete(want_copy)
	copy(want_copy, want)

	got, ok := lfm3_forward_multimodal(&m.weights, &m.state_b, &m.scratch, &m.pool, input, true, got_hidden[:])
	testing.expect(t, ok)
	expect_slices_close(t, "span batch logits", got, want_copy, 0)
	expect_slices_close(t, "span batch hidden", got_hidden[:], want_hidden[:], 0)
	testing.expect_value(t, m.state_b.pos, len(plain))

	// One span row at the next decode step.
	next := [1]i32{77}
	row := lfm3_mm_test_embed(&m, next[:])
	defer delete(row)
	want = lfm3_forward_token(&m.weights, &m.state_a, &m.scratch, &m.pool, next[0], len(plain), true, last_hidden = want_hidden[:])
	copy(want_copy, want)
	got, ok = lfm3_forward_multimodal(&m.weights, &m.state_b, &m.scratch, &m.pool, {tokens = []u32{5}, embed_spans = []Embedding_Span{{0, 1, row, nil, 0}}}, true, got_hidden[:])
	testing.expect(t, ok)
	expect_slices_close(t, "span token logits", got, want_copy, 0)
	expect_slices_close(t, "span token hidden", got_hidden[:], want_hidden[:], 0)
}

// last_hidden is the same post-norm row whether or not logits are computed, and
// the logits are its tied vocabulary projection.
@(test)
lfm3_multimodal_last_hidden_without_logits :: proc(t: ^testing.T) {
	m: Synthetic_Model
	if !synthetic_open(t, &m) {
		return
	}
	defer synthetic_close(&m)

	with_logits: [SYNTHETIC_EMBEDDING]f32
	without_logits: [SYNTHETIC_EMBEDDING]f32
	logits := lfm3_forward_batch(&m.weights, &m.state_a, &m.scratch, &m.pool, SYNTHETIC_TOKENS[:], 0, true, last_hidden = with_logits[:])
	none := lfm3_forward_batch(&m.weights, &m.state_b, &m.scratch, &m.pool, SYNTHETIC_TOKENS[:], 0, false, last_hidden = without_logits[:])
	testing.expect(t, none == nil)
	expect_slices_close(t, "hidden", without_logits[:], with_logits[:], 0)

	projected := make([]f32, len(logits))
	defer delete(projected)
	kernels := Kernels{scratch = &m.scratch, pool = &m.pool, count = 1}
	testing.expect(t, project(&kernels, projected, with_logits[:], m.weights.output) == .None)
	expect_slices_close(t, "hidden projection", projected, logits, 0)
}

// Malformed input is rejected before the state moves.
@(test)
lfm3_multimodal_rejects_invalid_input :: proc(t: ^testing.T) {
	m: Synthetic_Model
	if !synthetic_open(t, &m) {
		return
	}
	defer synthetic_close(&m)

	row := make([]f32, SYNTHETIC_EMBEDDING)
	defer delete(row)
	tokens := []u32{1, 2, 3}
	bad := []Multimodal_Input {
		{},
		{tokens = tokens, embed_spans = []Embedding_Span{{2, 2, row, nil, 0}}},
		{tokens = tokens, embed_spans = []Embedding_Span{{0, 1, row[:10], nil, 0}}},
		{tokens = []u32{SYNTHETIC_VOCAB}},
		{tokens = tokens, positions = make([][4]int, 3, context.temp_allocator)},
	}
	for input in bad {
		_, ok := lfm3_forward_multimodal(&m.weights, &m.state_a, &m.scratch, &m.pool, input)
		testing.expect(t, !ok)
	}
	short: [3]f32
	_, ok := lfm3_forward_multimodal(&m.weights, &m.state_a, &m.scratch, &m.pool, {tokens = tokens}, true, short[:])
	testing.expect(t, !ok)
	testing.expect_value(t, m.state_a.pos, 0)
}
