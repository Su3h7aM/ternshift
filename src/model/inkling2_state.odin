package model

import "core:mem"
import "../cpu"
import "../tensor"

Inkling2_Slot :: struct {
	keys, values: []f32,
	history: [4][]f32,
	capacity: int,
}

Inkling2_State :: struct {
	arena: mem.Dynamic_Arena,
	pool: tensor.Thread_Pool,
	scratch: cpu.Scratch,
	slots: []Inkling2_Slot,
	tokens: []i32,
	position: int,
	tap: proc(user: rawptr, position, visit: int, input: []f32),
	tap_user: rawptr,
	cur, prelude, blocks, bank, mixed, message, branch, result, expert: []f32,
	pair, rank, gain, forget, row, scores, logits: []f32,
	query, gate, attended, relative, sinks, taps: []f32,
	probs, selection, gate_up: []f32,
	ids: []int,
}

inkling2_state_destroy :: proc(state: ^Inkling2_State) {
	tensor.thread_pool_destroy(&state.pool)
	cpu.scratch_destroy(&state.scratch)
	mem.dynamic_arena_destroy(&state.arena)
	state^ = {}
}

inkling2_state_init :: proc(state: ^Inkling2_State, weights: ^Inkling2_Weights, capacity: int, threads := 1) -> (ok: bool) {
	cfg := &weights.cfg
	if capacity < 1 || capacity > cfg.context_length || threads < 1 {
		return false
	}
	mem.dynamic_arena_init(&state.arena)
	defer if !ok {
		inkling2_state_destroy(state)
	}
	allocator := mem.dynamic_arena_allocator(&state.arena)
	physical := len(weights.layers)
	core := cfg.core_end-cfg.core_start
	count := physical+(cfg.passes-1)*core
	err: mem.Allocator_Error
	state.slots, err = make([]Inkling2_Slot, count, allocator)
	if err != nil {
		return false
	}
	state.tokens, err = make([]i32, capacity, allocator)
	if err != nil {
		return false
	}
	state.ids, err = make([]int, cfg.experts, allocator)
	if err != nil {
		return false
	}
	width := cfg.width
	heads, query, kv_heads, hidden, dim := 0, 0, 0, 0, 0
	for &slot, index in state.slots {
		layer_id := index < physical ? index : cfg.core_start+(index-physical)%core
		layer := &weights.layers[layer_id]
		heads = max(heads, layer.heads)
		query = max(query, layer.heads*layer.dim)
		kv_heads = max(kv_heads, layer.kv_heads)
		hidden = max(hidden, layer.hidden)
		dim = max(dim, layer.dim)
		kv := layer.kv_heads*layer.dim
		slot.capacity = layer.swa ? min(capacity, cfg.window) : capacity
		if slot.capacity > max(int)/size_of(f32)/kv {
			return false
		}
		slot.keys, err = make([]f32, slot.capacity*kv, allocator)
		if err != nil {
			return false
		}
		slot.values, err = make([]f32, slot.capacity*kv, allocator)
		if err != nil {
			return false
		}
		for &history, channel in slot.history {
			history, err = make([]f32, (cfg.conv-1)*(channel < 2 ? kv : width), allocator)
			if err != nil {
				return false
			}
		}
	}
	blocks := (physical-1)/cfg.block_size+1
	Buffer :: struct {
		target: ^[]f32,
		size: int,
	}
	buffers := [?]Buffer{
		{&state.cur, width}, {&state.prelude, width}, {&state.blocks, blocks*width},
		{&state.bank, blocks*width}, {&state.mixed, width}, {&state.message, width},
		{&state.branch, width}, {&state.result, width}, {&state.expert, width},
		{&state.pair, 2*width}, {&state.rank, cfg.rank}, {&state.gain, width}, {&state.forget, width},
		{&state.row, max(width, cfg.relative, cfg.conv, cfg.experts, dim)},
		{&state.scores, max(capacity, blocks)+1}, {&state.logits, cfg.n_vocab_unpadded},
		{&state.query, query}, {&state.gate, query}, {&state.attended, query},
		{&state.relative, cfg.relative*heads}, {&state.sinks, heads}, {&state.taps, cfg.conv*kv_heads},
		{&state.probs, cfg.experts}, {&state.selection, cfg.experts}, {&state.gate_up, 2*hidden},
	}
	for buffer in buffers {
		buffer.target^, err = make([]f32, buffer.size, allocator)
		if err != nil {
			return false
		}
	}
	if cpu.scratch_init(&state.scratch, max(2*width, query, hidden, cfg.rank)) != nil {
		return false
	}
	return tensor.thread_pool_init(&state.pool, threads) == .None
}

inkling2_state_reset :: proc(state: ^Inkling2_State) {
	state.position = 0
	for &slot in state.slots {
		for history in slot.history {
			mem.zero_slice(history)
		}
	}
}

inkling2_rollback :: proc(weights: ^Inkling2_Weights, state: ^Inkling2_State, position: int) -> bool {
	if position < 0 || position > state.position {
		return false
	}
	if position != state.position {
		tap := state.tap
		state.tap = nil
		defer state.tap = tap
		inkling2_state_reset(state)
		for token in state.tokens[:position] {
			inkling2_step(weights, state, token, nil)
		}
	}
	return true
}
