package model

import "core:slice"
import cpu "../cpu"
import tensor "../tensor"

Embedding_Span :: struct {
	start, count: int,
	rows:         []f32,
	// When device_buffer is non-nil the rows are a device-local f32 buffer
	// (cast from ^vk.Buffer) at device_offset bytes; rows is then empty.
	device_buffer: rawptr,
	device_offset: u64,
}

Multimodal_Input :: struct {
	tokens:        []u32,
	embed_spans:   []Embedding_Span,
	positions:     [][4]int,
	next_rope_pos: int,
}

Image_Grid :: struct {
	start, grid_h, grid_w: int,
}

@(private)
valid_embedding_spans :: proc(input: Multimodal_Input, width: int) -> bool {
	end := 0
	for span in input.embed_spans {
		if width <= 0 || span.start < end || span.count <= 0 || span.start > len(input.tokens)-span.count {
			return false
		}
		if span.device_buffer == nil {
			if len(span.rows)%width != 0 || len(span.rows)/width != span.count {
				return false
			}
		}
		end = span.start+span.count
	}
	return true
}

@(private)
inkling2_multimodal_tokens :: proc(weights: ^Inkling2_Weights, state: ^Inkling2_State, input: Multimodal_Input) -> ([]i32, bool) {
	if weights == nil || state == nil || input.positions != nil || input.next_rope_pos != 0 ||
	   state.position < 0 || len(input.tokens) > len(state.tokens)-state.position || !valid_embedding_spans(input, weights.cfg.width) {
		return nil, false
	}
	for token in input.tokens {
		if int(token) >= weights.cfg.n_vocab_unpadded {
			return nil, false
		}
	}
	return slice.reinterpret([]i32, input.tokens), true
}

resolve_embed_row :: proc(spans: []Embedding_Span, token_idx, n_embd: int) -> ([]f32, bool) {
	for span in spans {
		if token_idx < span.start {
			break
		}
		row := token_idx-span.start
		if row < span.count && n_embd > 0 && row < len(span.rows)/n_embd {
			return span.rows[row*n_embd:][:n_embd], true
		}
	}
	return nil, false
}

build_mrope_positions :: proc(dst: [][4]int, tokens: []u32, grids: []Image_Grid, p0: int) -> (next: int, ok: bool) {
	if len(dst) != len(tokens) || p0 < 0 || p0 > max(int)-len(tokens) {
		return 0, false
	}
	next = p0
	cursor := 0
	for grid in grids {
		if grid.start < cursor || grid.grid_h <= 0 || grid.grid_w <= 0 || grid.grid_h > (len(dst)-grid.start)/grid.grid_w {
			return 0, false
		}
		for cursor < grid.start {
			dst[cursor] = {next, next, next, next}
			cursor += 1
			next += 1
		}
		for row in 0 ..< grid.grid_h {
			for col in 0 ..< grid.grid_w {
				dst[cursor] = {next, next+row, next+col, 0}
				cursor += 1
			}
		}
		next += max(grid.grid_h, grid.grid_w)
	}
	for cursor < len(dst) {
		dst[cursor] = {next, next, next, next}
		cursor += 1
		next += 1
	}
	return next, true
}

slice_multimodal_input :: proc(input: Multimodal_Input, start, count: int, allocator := context.allocator) -> (chunk: Multimodal_Input, ok: bool) {
	if start < 0 || count < 0 || start > len(input.tokens)-count ||
	   (len(input.positions) != 0 && len(input.positions) != len(input.tokens)) {
		return {}, false
	}
	end := start+count
	chunk.tokens = input.tokens[start:end]
	chunk.next_rope_pos = input.next_rope_pos
	if len(input.positions) != 0 {
		chunk.positions = input.positions[start:end]
		if end < len(input.tokens) {
			chunk.next_rope_pos = input.positions[end][0]
		}
	}
	total := 0
	for span in input.embed_spans {
		if span.start < 0 || span.count <= 0 || span.start > len(input.tokens)-span.count || len(span.rows)%span.count != 0 {
			return {}, false
		}
		if max(start, span.start) < min(end, span.start+span.count) {
			total += 1
		}
	}
	if total > 0 {
		spans, err := make([]Embedding_Span, total, allocator)
		if err != nil {
			return {}, false
		}
		chunk.embed_spans = spans
		index := 0
		for span in input.embed_spans {
			first, last := max(start, span.start), min(end, span.start+span.count)
			if first < last {
				width := len(span.rows)/span.count
				spans[index] = {first-start, last-first, span.rows[(first-span.start)*width:(last-span.start)*width], nil, 0}
				index += 1
			}
		}
	}
	return chunk, true
}

@(private)
Qwen4_Rope_Pool :: struct {
	start: int,
	coords: [4]int,
	valid: bool,
}

@(private)
qwen4_rope_coords :: proc(state: ^Qwen4_State, pos: int) -> [4]int {
	if len(state.multimodal.positions) > 0 && pos >= state.multimodal_start {
		return state.multimodal.positions[pos-state.multimodal_start]
	}
	if state.rope_pool.valid && state.rope_pool.start == pos {
		return state.rope_pool.coords
	}
	// Text tokens carry the same position on every axis, as ggml broadcasts it.
	rotary := pos+state.rope_pos_delta
	return {rotary, rotary, rotary, rotary}
}

@(private)
qwen4_embed_token :: proc(weights: ^Qwen4_Weights, state: ^Qwen4_State, token: i32, pos: int, dst: []f32) {
	if len(state.multimodal.embed_spans) > 0 {
		if row, found := resolve_embed_row(state.multimodal.embed_spans, pos-state.multimodal_start, state.width); found {
			copy(dst, row)
			return
		}
	}
	if weights.is_fitq {
		qwen4_fitq_embed_row(weights.fitq_token_embd, int(token), state.width, dst)
		return
	}
	cpu.embed_row(weights.token_embd.data, weights.token_embd.dtype, int(token), state.width, dst)
}

@(private)
qwen4_begin_multimodal :: proc(weights: ^Qwen4_Weights, state: ^Qwen4_State, input: Multimodal_Input) -> ([]i32, bool) {
	if weights == nil || state == nil || len(state.multimodal.tokens) > 0 || state.width <= 0 || state.pos < 0 ||
	   len(input.tokens) > state.max_seq-state.pos || (len(input.positions) > 0 && len(input.positions) != len(input.tokens)) {
		return nil, false
	}
	for token in input.tokens {
		if int(token) >= weights.cfg.vocab_size {
			return nil, false
		}
	}
	if !valid_embedding_spans(input, state.width) {
		return nil, false
	}
	if len(input.positions) > 0 {
		if input.next_rope_pos < 0 || input.next_rope_pos > int(max(i32)) {
			return nil, false
		}
		for coords in input.positions {
			for coord in coords {
				if coord < 0 || coord > int(max(i32)) {
					return nil, false
				}
			}
		}
	}
	if len(input.positions) > 0 || len(input.embed_spans) > 0 {
		state.multimodal = input
		state.multimodal_start = state.pos
	}
	return slice.reinterpret([]i32, input.tokens), true
}

// qwen4_end_multimodal closes a multimodal forward. On success it carries the
// rotary offset and any partial QSA pool coordinates over to the text that
// follows. On failure after execution started, recurrent or KV state may have
// already been mutated even before state.pos advances, so the whole state is
// reset. Pre-execution validation failures return before this is called and
// leave the previous state untouched.
@(private)
qwen4_end_multimodal :: proc(state: ^Qwen4_State, success: bool) {
	if !success {
		multimodal := len(state.multimodal.positions) > 0 || len(state.multimodal.embed_spans) > 0
		if multimodal {
			qwen4_state_reset(state)
			return
		}
	}
	if success && len(state.multimodal.positions) > 0 {
		ratio := qwen4_state_compress_ratio(&state.cfg)
		if ratio > 1 && state.pos%ratio != 0 {
			first := state.pos-state.pos%ratio
			state.rope_pool = {first, qwen4_rope_coords(state, first), true}
		} else {
			state.rope_pool = {}
		}
		state.rope_pos_delta = state.multimodal.next_rope_pos-state.pos
	}
	state.multimodal = {}
	state.multimodal_start = 0
}

qwen4_forward_multimodal :: proc(
	weights: ^Qwen4_Weights, state: ^Qwen4_State, scratch: ^cpu.Scratch, pool: ^tensor.Thread_Pool,
	input: Multimodal_Input, compute_logits := true, residency: ^Residency_Manager = nil,
) -> (logits: []f32, ok: bool) {
	tokens := qwen4_begin_multimodal(weights, state, input) or_return
	defer qwen4_end_multimodal(state, ok)
	return qwen4_forward_tokens(weights, state, scratch, pool, tokens, state.pos, compute_logits, residency)
}

qwen4_vk_hybrid_forward_multimodal :: proc(
	weights: ^Qwen4_Weights, state: ^Qwen4_State, scratch: ^cpu.Scratch, pool: ^tensor.Thread_Pool,
	executor: ^Qwen4_Vk_Hybrid_Executor, input: Multimodal_Input, compute_logits := true,
	max_chunk_tokens := QWEN4_VK_HYBRID_BATCH_MAX_TOKENS,
) -> (logits: []f32, err: Qwen4_Vk_Hybrid_Error) {
	if executor == nil || executor.weights != weights || max_chunk_tokens <= 0 {
		return nil, .Invalid_Argument
	}
	tokens, valid := qwen4_begin_multimodal(weights, state, input)
	if !valid {
		return nil, .Invalid_Argument
	}
	defer {
		if err == .None && len(state.multimodal.tokens) > 0 && executor.mtp_prefill != nil {
			qwen4_mtp_vk_reset(executor.mtp_prefill)
			executor.mtp_prefill.prefill_skipped = true
		}
		qwen4_end_multimodal(state, err == .None)
	}
	if len(tokens) == 1 && scratch != nil && len(state.multimodal.tokens) > 0 {
		return qwen4_vk_hybrid_forward_token(weights, state, scratch, pool, executor, tokens[0], state.pos, compute_logits)
	}
	return qwen4_vk_hybrid_forward_batch(weights, state, scratch, pool, executor, tokens, state.pos, compute_logits, max_chunk_tokens = max_chunk_tokens)
}
