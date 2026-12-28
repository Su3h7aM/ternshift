package model

import "core:math"
import "core:mem"
@(require) import "core:time"
import "../cpu"
import "../tracy"

@(private)
dflash_row :: proc(state: ^DFlash_State, weight: Tensor_View) -> []f32 {
	if values, ok := tensor_view_f32(weight); ok {
		return values[:weight.cols]
	}
	cpu.embed_row(weight.data, weight.dtype, 0, weight.cols, state.row)
	return state.row[:weight.cols]
}

@(private)
dflash_project :: proc(state: ^DFlash_State, dst: []f32, weight: Tensor_View, src: []f32) {
	projection := mat_weight(weight)
	projection.rows = len(dst)
	projection.data = projection.data[:projection.rows*tensor_view_row_bytes(weight)]
	err := cpu.mat_vec(dst, projection, src, &state.scratch, &state.target.pool)
	ensure(err == .None, "unsupported DFlash projection")
}

@(private)
dflash_mix :: proc(state: ^DFlash_State, dst: []f32, mix, norm: Tensor_View) {
	mem.zero_slice(dst)
	for scale, index in dflash_row(state, mix) {
		feature := state.features[index*len(dst):][:len(dst)]
		for &value, channel in dst {
			value += scale*feature[channel]
		}
	}
	cpu.rms_norm(dst, dst, dflash_row(state, norm), state.weights.epsilon)
}

@(private)
dflash_rotate :: proc(state: ^DFlash_State, data: []f32, norm: Tensor_View, position: int) {
	weights := state.weights
	dim := weights.dim
	scale := dflash_row(state, norm)
	for head in 0..<len(data)/dim {
		row := data[head*dim:][:dim]
		cpu.rms_norm(row, row, scale, weights.epsilon)
	}
	cpu.rope_neox_heads(data, position, len(data)/dim, dim, dim, weights.base)
}

@(private)
dflash_kv :: proc(state: ^DFlash_State, index, position: int, key, value, norm: Tensor_View) {
	kv := state.weights.kv_heads*state.weights.dim
	offset := index*state.stride+position*kv
	keys := state.keys[offset:][:kv]
	dflash_project(state, keys, key, state.norm)
	dflash_project(state, state.values[offset:][:kv], value, state.norm)
	dflash_rotate(state, keys, norm, position)
}

@(private)
dflash_inject :: proc(state: ^DFlash_State, position: int) {
	weights := state.weights
	dflash_mix(state, dflash_context(state, position), weights.mix, weights.ctx_norm)
	for &layer, index in weights.layers {
		dflash_mix(state, state.norm, layer.mix, layer.ctx_norm)
		dflash_kv(state, index, position, layer.ctx_key, layer.ctx_value, layer.ctx_key_norm)
	}
}

@(private)
dflash_attend :: proc(state: ^DFlash_State, index, start, end: int, query: []f32) {
	weights := state.weights
	dim := weights.dim
	kv := weights.kv_heads*dim
	scale := 1/math.sqrt_f32(f32(dim))
	scores := state.scores[:end-start]
	mem.zero_slice(state.attended)
	for head in 0..<weights.heads {
		offset := index*state.stride+start*kv+head/(weights.heads/weights.kv_heads)*dim
		row := query[head*dim:][:dim]
		for &score, token in scores {
			score = inkling2_dot(row, state.keys[offset+token*kv:][:dim])*scale
		}
		inkling2_softmax(scores)
		dst := state.attended[head*dim:][:dim]
		for probability, token in scores {
			for value, channel in state.values[offset+token*kv:][:dim] {
				dst[channel] += probability*value
			}
		}
	}
}

@(private)
dflash_block :: proc(state: ^DFlash_State, anchor: i32, position: int) {
	weights := state.weights
	width, query := weights.width, weights.heads*weights.dim
	first := state.block[:width]
	cpu.embed_row(weights.embedding.data, weights.embedding.dtype, int(anchor), width, first)
	cpu.rms_norm(first, first, dflash_row(state, weights.embedding_norm), weights.epsilon)
	for slot in 1..<DFLASH_BLOCK {
		cpu.embed_row(weights.masks.data, weights.masks.dtype, slot-1, width, state.block[slot*width:][:width])
	}
	for &layer, index in weights.layers {
		for slot in 0..<DFLASH_BLOCK {
			hidden := state.block[slot*width:][:width]
			cpu.rms_norm(state.norm, hidden, dflash_row(state, layer.norm), weights.epsilon)
			row := state.queries[slot*query:][:query]
			dflash_project(state, row, layer.query, state.norm)
			dflash_rotate(state, row, layer.query_norm, position+slot)
			dflash_kv(state, index, position+slot, layer.key, layer.value, layer.key_norm)
		}
		start := layer.swa ? max(0, position+1-weights.window) : 0
		for slot in 0..<DFLASH_BLOCK {
			hidden := state.block[slot*width:][:width]
			dflash_attend(state, index, start, position+DFLASH_BLOCK, state.queries[slot*query:][:query])
			dflash_project(state, state.norm, layer.output, state.attended)
			for &value, channel in hidden {
				value += state.norm[channel]
			}
			cpu.rms_norm(state.norm, hidden, dflash_row(state, layer.ffn_norm), weights.epsilon)
			dflash_project(state, state.gate, layer.gate, state.norm)
			dflash_project(state, state.up, layer.up, state.norm)
			cpu.swiglu(state.gate, state.gate, state.up)
			dflash_project(state, state.norm, layer.down, state.gate)
			for &value, channel in hidden {
				value += state.norm[channel]
			}
		}
	}
	for slot in 0..<DFLASH_BLOCK {
		hidden := state.block[slot*width:][:width]
		cpu.rms_norm(hidden, hidden, dflash_row(state, weights.output_norm), weights.epsilon)
	}
}

@(private)
dflash_markov :: proc(state: ^DFlash_State, previous: i32, hidden: []f32) -> i32 {
	weights := state.weights
	rank := weights.rank
	cpu.embed_row(weights.w1.data, weights.w1.dtype, int(previous), rank, state.joint[rank:][:rank])
	copy(state.joint[2*rank:], hidden)
	dflash_project(state, state.chunks, weights.joint, state.joint)
	for value, index in dflash_row(state, weights.joint_bias) {
		state.chunks[index] += value
	}
	markov := state.chunks[2*rank:]
	for &value, index in state.joint[:rank] {
		gate := cpu.sigmoid(state.chunks[index])
		candidate := math.tanh(state.chunks[rank+index])
		value = candidate+gate*(value-candidate)
		markov[index] = math.tanh(markov[index])
	}
	dflash_project(state, state.logits, weights.output, hidden)
	dflash_project(state, state.bias, weights.w2, markov)
	if weights.bias.rows > 0 {
		for value, index in dflash_row(state, weights.bias) {
			state.bias[index] += value
		}
	}
	for &logit, index in state.logits {
		logit = inkling2_softcap(logit+state.bias[index], weights.cap)
	}
	return argmax(state.logits)
}

@(private)
dflash_verify :: proc(target: ^Inkling2_Weights, state: ^DFlash_State, tokens, output, stops: []i32) -> int {
	trunk := state.target
	start := trunk.position
	state.drafted += len(tokens)-1
	for token, index in tokens {
		inkling2_step(target, trunk, token, trunk.logits)
		next := argmax(trunk.logits)
		output[index] = next
		stop := next < 0
		for stop_token in stops {
			stop = stop || stop_token == next
		}
		match := index+1 < len(tokens) && next == tokens[index+1]
		if match {
			state.accepted += 1
		}
		if stop || !match {
			if next < 0 {
				ensure(inkling2_rollback(target, trunk, start))
				return 0
			}
			return index+1
		}
	}
	return len(tokens)
}

// dflash_draft drafts len(out_tokens) (1 ..< DFLASH_BLOCK) tokens after
// `anchor`, the token at trunk position `position`, on the CPU: one block pass,
// then that many Markov steps, each sampling one mask row through the LM head
// (the anchor row is never sampled). The block attends bidirectionally, so the
// pass always runs all DFLASH_BLOCK rows and a shorter draft is exactly the
// prefix of a longer one; only the LM head, the Markov head and the trunk's
// verify shrink with it. It returns false when the Markov head yields no token.
dflash_draft :: proc(state: ^DFlash_State, anchor: i32, position: int, out_tokens: []i32) -> bool {
	weights := state.weights
	steps := len(out_tokens)
	if steps < 1 || steps >= DFLASH_BLOCK || position < 1 || anchor < 0 || int(anchor) >= weights.vocab {
		return false
	}
	dflash_block(state, anchor, position)
	width := weights.width
	mem.zero_slice(state.joint[:weights.rank])
	copy(state.joint[len(state.joint)-width:], dflash_context(state, position-1))
	previous := anchor
	for &token, index in out_tokens {
		token = dflash_markov(state, previous, state.block[(index+1)*width:][:width])
		if token < 0 {
			return false
		}
		previous = token
	}
	return true
}

// dflash_round drafts up to len(output)-1 tokens after `anchor` and verifies
// them with the trunk, writing the accepted tokens and the trunk's next token
// to `output`. A caller caps the draft length (DSpark's gamma) by passing a
// shorter `output`: fewer verified tokens route fewer unique experts.
dflash_round :: proc(target: ^Inkling2_Weights, state: ^DFlash_State, anchor: i32, output, stops: []i32) -> int {
	position := state.target.position
	count := min(DFLASH_BLOCK, len(output), len(state.target.tokens)-position)
	if position < 1 || count < 1 || anchor < 0 || int(anchor) >= state.weights.vocab {
		return 0
	}
	when tracy.ENABLED {
		round_start := time.tick_now()
	}
	tokens: [DFLASH_BLOCK]i32
	tokens[0] = anchor
	if count > 1 && !dflash_draft(state, anchor, position, tokens[1:count]) {
		return 0
	}
	when tracy.ENABLED {
		drafted_at, accepted := time.tick_now(), state.accepted
		written := dflash_verify(target, state, tokens[:count], output, stops)
		if written > 0 {
			dspark_trace(count, state.accepted-accepted, written, round_start, drafted_at, time.tick_now())
		}
		return written
	} else {
		return dflash_verify(target, state, tokens[:count], output, stops)
	}
}

// dspark_trace sends the record of one round of `count` rows, the anchor included.
@(private, disabled = !tracy.ENABLED)
dspark_trace :: proc(count, accepted, written: int, start, drafted_at, verified_at: time.Tick) {
	if count == 1 {
		spec_trace_plain("dspark", "end", written, start)
		return
	}
	spec_trace_round({
		kind = "dspark", depth = count-1, drafted = count-1, accepted = accepted, emitted = written,
		draft_ns = u64(time.tick_diff(start, drafted_at)),
		verify_ns = u64(time.tick_diff(drafted_at, verified_at)),
		commit_ns = u64(time.tick_since(verified_at)),
	}, start)
}
