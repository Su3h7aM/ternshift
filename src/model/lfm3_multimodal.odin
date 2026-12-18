package model

import "core:slice"
import cpu "../cpu"
import tensor "../tensor"

// lfm3_forward_multimodal runs `input` from `state.pos` on the CPU. Rows of
// `input.embed_spans` replace the token embedding at their positions (audio or
// image encoder output); positions stay sequential, so `input.positions` must be
// empty. When `last_hidden` is non-nil it receives the post-`output_norm` hidden
// state of the last token (one embedding row).
//
// Invalid input returns false and leaves `state` untouched. The logits borrow
// `state.scratch.logits`.
lfm3_forward_multimodal :: proc(
	w: ^LFM3_Weights,
	state: ^LFM3_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	input: Multimodal_Input,
	compute_logits := true,
	last_hidden: []f32 = nil,
) -> (logits: []f32, ok: bool) {
	if w == nil || state == nil || scratch == nil || len(input.tokens) == 0 || input.positions != nil ||
	   input.next_rope_pos != 0 || state.pos < 0 || len(input.tokens) > state.max_seq-state.pos ||
	   (last_hidden != nil && len(last_hidden) != w.cfg.embedding_length) ||
	   !valid_embedding_spans(input, w.cfg.embedding_length) {
		return nil, false
	}
	for token in input.tokens {
		if int(token) >= w.token_embd.rows {
			return nil, false
		}
	}
	for span in input.embed_spans {
		if span.device_buffer != nil {
			return nil, false
		}
	}
	tokens := slice.reinterpret([]i32, input.tokens)
	if len(tokens) == 1 {
		return lfm3_forward_token(w, state, scratch, pool, tokens[0], state.pos, compute_logits, input.embed_spans, last_hidden), true
	}
	return lfm3_forward_batch(w, state, scratch, pool, tokens, state.pos, compute_logits, input.embed_spans, last_hidden), true
}
