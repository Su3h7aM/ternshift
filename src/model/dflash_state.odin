package model

import "core:mem"
import "../cpu"

DFlash_State :: struct {
	arena: mem.Dynamic_Arena,
	scratch: cpu.Scratch,
	target: ^Inkling2_State,
	weights: ^DFlash_Weights,
	keys, values, features, contexts, block, queries: []f32,
	row, norm, attended, scores, gate, up, joint, chunks, logits, bias: []f32,
	stride, drafted, accepted: int,
	spec_gate: Qwen4_Vk_Spec_Gate,
}

dflash_state_destroy :: proc(state: ^DFlash_State) {
	if state.target != nil && state.target.draft == state {
		state.target.draft = nil
	}
	cpu.scratch_destroy(&state.scratch)
	mem.dynamic_arena_destroy(&state.arena)
	state^ = {}
}

dflash_state_init :: proc(state: ^DFlash_State, weights: ^DFlash_Weights, target: ^Inkling2_State) -> (ok: bool) {
	capacity := len(target.tokens)
	if target.position != 0 || target.draft != nil || capacity == 0 || capacity > weights.context_length ||
	   len(target.cur) != weights.width || len(target.logits) != weights.vocab || len(weights.layers) == 0 {
		return false
	}
	width, rank := weights.width, weights.rank
	query, kv := weights.heads*weights.dim, weights.kv_heads*weights.dim
	rows := capacity+DFLASH_BLOCK
	if kv < 1 || rows > INKLING2_CACHE_LIMIT/size_of(f32)/2/kv/len(weights.layers) {
		return false
	}
	state.stride = rows*kv
	cache := state.stride*len(weights.layers)
	mem.dynamic_arena_init(&state.arena)
	defer if !ok {
		dflash_state_destroy(state)
	}
	allocator := mem.dynamic_arena_allocator(&state.arena)
	Buffer :: struct {
		dst: ^[]f32,
		size: int,
	}
	buffers := [?]Buffer{
		{&state.keys, cache}, {&state.values, cache}, {&state.features, width*len(weights.target_layers)},
		{&state.contexts, width*(INKLING2_ROLLBACK_DEPTH+1)}, {&state.block, width*DFLASH_BLOCK},
		{&state.queries, query*DFLASH_BLOCK}, {&state.norm, width}, {&state.attended, query},
		{&state.scores, rows}, {&state.gate, weights.hidden}, {&state.up, weights.hidden},
		{&state.joint, 2*(rank+width)}, {&state.chunks, 3*rank},
		{&state.logits, weights.vocab}, {&state.bias, weights.vocab},
		{&state.row, max(width, weights.dim, 3*rank, weights.vocab, len(weights.target_layers))},
	}
	for buffer in buffers {
		err: mem.Allocator_Error
		buffer.dst^, err = make([]f32, buffer.size, allocator)
		if err != nil {
			return false
		}
	}
	if cpu.scratch_init(&state.scratch, max(query, weights.hidden, len(state.joint))) != nil {
		return false
	}
	state.weights = weights
	state.target = target
	state.spec_gate = {enabled = true}
	target.draft = state
	return true
}

@(private)
dflash_context :: proc(state: ^DFlash_State, position: int) -> []f32 {
	width := state.weights.width
	return state.contexts[position%(INKLING2_ROLLBACK_DEPTH+1)*width:][:width]
}

@(private)
dflash_capture :: proc(state: ^DFlash_State, visit: int, input: []f32) {
	for requested, index in state.weights.target_layers {
		if int(requested) == visit {
			copy(state.features[index*len(input):], input)
		}
	}
}
