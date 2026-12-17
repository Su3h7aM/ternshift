package model

import "core:math"
import "core:mem"
import "../cpu"

@(private)
inkling2_row :: proc(state: ^Inkling2_State, view: Tensor_View, index := 0) -> []f32 {
	if data, ok := tensor_view_f32(view); ok {
		return data[index*view.cols:][:view.cols]
	}
	cpu.embed_row(view.data, view.dtype, index, view.cols, state.row)
	return state.row[:view.cols]
}

@(private)
inkling2_project :: proc(state: ^Inkling2_State, dst: []f32, weight: Tensor_View, src: []f32, first := 0) {
	projection := mat_weight(weight)
	projection.rows = len(dst)
	stride := tensor_view_row_bytes(weight)
	projection.data = weight.data[first*stride:][:len(dst)*stride]
	err := cpu.mat_vec(dst, projection, src, &state.scratch, &state.pool)
	ensure(err == .None, "unsupported Inkling2 projection")
}

@(private)
inkling2_dot :: proc(left, right: []f32) -> (sum: f32) {
	for value, index in left {
		sum += value*right[index]
	}
	return
}

@(private)
inkling2_rms :: proc(dst, src: []f32, epsilon: f32 = 1e-6) {
	factor := 1/math.sqrt_f32(inkling2_dot(src, src)/f32(len(src))+epsilon)
	for value, index in src {
		dst[index] = value*factor
	}
}

@(private)
inkling2_softmax :: proc(scores: []f32) {
	peak := scores[0]
	for score in scores[1:] {
		peak = max(peak, score)
	}
	sum: f32
	for &score in scores {
		score = math.exp_f32(score-peak)
		sum += score
	}
	for &score in scores {
		score /= sum
	}
}

@(private)
inkling2_mix :: proc(dst, blocks, current, query, scratch: []f32) {
	width := len(dst)
	count := len(blocks)/width
	scores := scratch[:count+1]
	scale := 1/math.sqrt_f32(f32(width))
	for &score, index in scores {
		row := index == count ? current : blocks[(count-index-1)*width:][:width]
		score = inkling2_dot(row, query)*scale
	}
	inkling2_softmax(scores)
	mem.zero_slice(dst)
	for score, index in scores {
		row := index == count ? current : blocks[(count-index-1)*width:][:width]
		for value, channel in row {
			dst[channel] += score*value
		}
	}
}

@(private)
inkling2_control :: proc(state: ^Inkling2_State, ctrl: ^Inkling2_Controller, current, message: []f32) {
	width := len(current)
	inkling2_rms(state.pair[:width], current)
	inkling2_rms(state.pair[width:], message)
	inkling2_project(state, state.rank, ctrl.down, state.pair)
	inkling2_project(state, state.gain, ctrl.gain, state.rank)
	inkling2_project(state, state.forget, ctrl.forget, state.rank)
	for &value, index in current {
		value = value-value*math.tanh(state.forget[index])+message[index]*math.tanh(state.gain[index])
	}
}

@(private)
inkling2_input :: proc(
	state: ^Inkling2_State, layer: ^Inkling2_Layer, blocks, bank: []f32, branch: int, epsilon: f32,
) {
	width := len(state.cur)
	query := branch == 3 ? layer.ffn_query : layer.attn_query
	if query.rows > 0 {
		row := query.rows == 1 ? 0 : branch
		inkling2_mix(state.branch, blocks, state.mixed, inkling2_row(state, query, row), state.scores)
	} else {
		copy(state.branch, state.cur)
	}
	if len(bank) > 0 {
		last := len(bank)-width
		inkling2_mix(state.message, bank[:last], bank[last:], inkling2_row(state, layer.msg_query, branch), state.scores)
		inkling2_control(state, &layer.ctrl[branch], state.branch, state.message)
	}
	norm := branch == 3 ? layer.ffn_norm : layer.norm[branch]
	cpu.rms_norm(state.branch, state.branch, inkling2_row(state, norm), epsilon)
}

@(private)
inkling2_visit :: proc(
	weights: ^Inkling2_Weights, state: ^Inkling2_State, physical, slot, visit: int, bank: []f32,
) {
	cfg := &weights.cfg
	layer := &weights.layers[physical]
	if state.draft != nil {
		dflash_capture(state.draft, visit, state.cur)
	}
	if state.tap != nil {
		state.tap(state.tap_user, state.position, visit, state.cur)
	}
	offset := ((physical+cfg.block_size-1)/cfg.block_size)*cfg.width
	inkling2_rms(state.mixed, state.cur)
	cache := &state.slots[slot]
	inkling2_checkpoint(cache, state.position)
	inkling2_attention(state, cfg, layer, cache, state.blocks[:offset], bank)
	if physical%cfg.block_size == 0 {
		copy(state.blocks[offset:], state.mixed)
		offset += cfg.width
		copy(state.cur, state.result)
	} else {
		for &value, index in state.cur {
			value += state.result[index]
		}
	}
	inkling2_rms(state.mixed, state.cur)
	inkling2_input(state, layer, state.blocks[:offset], bank, 3, cfg.epsilon)
	inkling2_moe(state, cfg, layer)
	inkling2_conv(state, state.result, cache.history[3], layer.conv[3], nil, 0)
	for &value, index in state.cur {
		value += state.result[index]
	}
}

@(private)
inkling2_softcap :: proc(value, cap: f32) -> f32 {
	return cap == 0 ? value : cap*math.tanh(value/cap)
}

@(private)
inkling2_step :: #force_inline proc(weights: ^Inkling2_Weights, state: ^Inkling2_State, token: i32, logits: []f32, image: []f32 = nil) {
	cfg := &weights.cfg
	width := cfg.width
	state.tokens[state.position] = token
	if image != nil {
		copy(state.cur, image)
		state.image_end_pos = state.position+1
	} else {
		cpu.embed_row(weights.embedding.data, weights.embedding.dtype, int(token), width, state.cur)
		cpu.rms_norm(state.cur, state.cur, inkling2_row(state, weights.embedding_norm), cfg.epsilon)
	}
	inkling2_step_embedded(weights, state, logits)
}

@(private)
inkling2_step_embedded :: proc(weights: ^Inkling2_Weights, state: ^Inkling2_State, logits: []f32) {
	cfg := &weights.cfg
	width := cfg.width
	for index in 0..<cfg.core_start {
		inkling2_visit(weights, state, index, index, index, nil)
	}
	visit := cfg.core_start
	core := cfg.core_end-cfg.core_start
	if core > 0 {
		copy(state.prelude, state.cur)
	}
	for pass in 0..<cfg.passes {
		bank: []f32
		if pass > 0 {
			first := (cfg.core_start/cfg.block_size+1)*width
			end := cfg.core_end/cfg.block_size*width
			bank = state.bank[:end-first+width]
			copy(bank, state.blocks[first:end])
			inkling2_rms(bank[end-first:], state.cur)
			copy(state.cur, state.prelude)
		}
		for index in cfg.core_start..<cfg.core_end {
			slot := pass == 0 ? index : len(weights.layers)+(pass-1)*core+index-cfg.core_start
			inkling2_visit(weights, state, index, slot, visit, bank)
			visit += 1
		}
	}
	for index in cfg.core_end..<len(weights.layers) {
		inkling2_visit(weights, state, index, index, visit, nil)
		visit += 1
	}
	if len(logits) > 0 || state.tap != nil || state.draft != nil {
		inkling2_rms(state.mixed, state.cur)
		inkling2_mix(state.branch, state.blocks, state.mixed, inkling2_row(state, weights.output_query), state.scores)
		cpu.rms_norm(state.branch, state.branch, inkling2_row(state, weights.output_norm), cfg.epsilon)
		if state.draft != nil {
			dflash_capture(state.draft, visit, state.branch)
			dflash_inject(state.draft, state.position)
		}
		if state.tap != nil {
			state.tap(state.tap_user, state.position, visit, state.branch)
		}
		if len(logits) > 0 {
			inkling2_project(state, logits, weights.output, state.branch)
			for &value in logits {
				value = inkling2_softcap(value, cfg.cap)
			}
		}
	}
	state.position += 1
	state.oldest_snapshot = max(state.oldest_snapshot, state.position-INKLING2_ROLLBACK_DEPTH)
}

inkling2_forward_multimodal :: proc(
	weights: ^Inkling2_Weights, state: ^Inkling2_State, input: Multimodal_Input, compute_logits := true,
) -> (logits: []f32, ok: bool) {
	tokens := inkling2_multimodal_tokens(weights, state, input) or_return
	for token, index in tokens {
		if compute_logits && index == len(tokens)-1 {
			logits = state.logits
		}
		row, _ := resolve_embed_row(input.embed_spans, index, weights.cfg.width)
		inkling2_step(weights, state, token, logits, row)
	}
	return logits, true
}

inkling2_forward :: proc(
	weights: ^Inkling2_Weights, state: ^Inkling2_State, tokens: []i32, start: int, last := true, all: []f32 = nil,
) -> (logits: []f32, ok: bool) {
	vocab := weights.cfg.n_vocab_unpadded
	if start < 0 || start > state.position || len(tokens) > len(state.tokens)-start ||
	   (all != nil && len(all) < len(tokens)*vocab) {
		return nil, false
	}
	for token in tokens {
		if token < 0 || int(token) >= vocab {
			return nil, false
		}
	}
	if !inkling2_rollback(weights, state, start) {
		return nil, false
	}
	for token, index in tokens {
		if all != nil {
			logits = all[index*vocab:][:vocab]
		} else if last && index == len(tokens)-1 {
			logits = state.logits
		}
		inkling2_step(weights, state, token, logits)
	}
	return logits, true
}
