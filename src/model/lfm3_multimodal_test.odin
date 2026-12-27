package model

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
