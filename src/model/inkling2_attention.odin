package model

import "core:math"
import "core:mem"
import "../cpu"

@(private)
inkling2_conv :: proc(state: ^Inkling2_State, values, history: []f32, weight: Tensor_View, taps: []f32, dim: int) {
	length := weight.cols
	past := length-1
	factor := 1/math.sqrt_f32(f32(1+length*(len(taps) > 0 ? 2 : 1)))
	for &value, channel in values {
		window := history[channel*past:][:past]
		kernel := inkling2_row(state, weight, channel)
		sum := inkling2_dot(window, kernel)+value*kernel[past]
		if len(taps) > 0 {
			head := taps[(channel/dim)*length:][:length]
			sum += value*head[0]
			for lag in 1..<length {
				sum += window[past-lag]*head[lag]
			}
		}
		copy(window, window[1:])
		window[past-1] = value
		value = (value+sum)*factor
	}
}

@(private)
inkling2_clip :: proc(values, scale: []f32, threshold, tau: f32) {
	if len(scale) > 0 {
		for &value, index in values {
			value *= scale[index]
		}
	}
	factor := tau*threshold/max(threshold, math.sqrt_f32(inkling2_dot(values, values)))
	for &value in values {
		value *= factor
	}
}

@(private)
inkling2_tau :: proc(cfg: ^Inkling2_Config, position: int) -> f32 {
	return 1+cfg.alpha*math.ln_f32(max(1, f32(position+1)/f32(cfg.floor)))
}

@(private)
inkling2_head :: proc(
	state: ^Inkling2_State, layer: ^Inkling2_Layer, slot: ^Inkling2_Slot, head: int, query, relative, dst: []f32,
) {
	dim := layer.dim
	offset := (head/(layer.heads/layer.kv_heads))*dim
	count := min(slot.capacity, state.position+1)
	scores := state.scores[:count+1]
	scores[count] = state.sinks[head]
	scale := 1/math.sqrt_f32(f32(dim))
	for distance in 0..<count {
		base := ((state.position-distance)%slot.capacity)*dim*layer.kv_heads+offset
		score := inkling2_dot(query, slot.keys[base:][:dim])*scale
		if distance < layer.rel_bias.rows {
			score += inkling2_dot(relative, inkling2_row(state, layer.rel_bias, distance))
		}
		scores[distance] = score
	}
	inkling2_softmax(scores)
	mem.zero_slice(dst)
	for probability, distance in scores[:count] {
		base := ((state.position-distance)%slot.capacity)*dim*layer.kv_heads+offset
		for value, channel in slot.values[base:][:dim] {
			dst[channel] += probability*value
		}
	}
}

@(private)
inkling2_attention :: proc(
	state: ^Inkling2_State, cfg: ^Inkling2_Config, layer: ^Inkling2_Layer, slot: ^Inkling2_Slot, blocks, bank: []f32,
) {
	dim := layer.dim
	width := layer.heads*dim
	kv := layer.kv_heads*dim
	base := (state.position%slot.capacity)*kv
	keys, values := slot.keys[base:][:kv], slot.values[base:][:kv]
	inkling2_input(state, layer, blocks, bank, 0, cfg.epsilon)
	inkling2_project(state, state.query[:width], layer.qkv[0], state.branch)
	inkling2_project(state, state.relative[:cfg.relative*layer.heads], layer.rel, state.branch)
	inkling2_project(state, state.sinks[:layer.heads], layer.sink, state.branch)
	inkling2_project(state, state.gate[:width], layer.gate, state.branch)
	for dst, index in ([2][]f32{keys, values}) {
		if !layer.swa || len(bank) > 0 {
			inkling2_input(state, layer, blocks, bank, index+1, cfg.epsilon)
		}
		inkling2_project(state, dst, layer.qkv[index+1], state.branch)
		taps: []f32
		if !layer.swa {
			taps = state.taps[:cfg.conv*layer.kv_heads]
			inkling2_project(state, taps, layer.conv_proj[index], state.branch)
		}
		inkling2_conv(state, dst, slot.history[index], layer.conv[index], taps, dim)
	}
	for head in 0..<layer.kv_heads {
		key, value := keys[head*dim:][:dim], values[head*dim:][:dim]
		inkling2_clip(key, nil, cfg.qk_clip, 1)
		inkling2_rms(value, value, cfg.epsilon)
	}
	tau := layer.swa ? f32(1) : inkling2_tau(cfg, state.position)
	for head in 0..<layer.heads {
		query := state.query[head*dim:][:dim]
		relative := state.relative[head*cfg.relative:][:cfg.relative]
		inkling2_clip(query, inkling2_row(state, layer.q_clip, head), cfg.qk_clip, tau)
		inkling2_clip(relative, inkling2_row(state, layer.rel_clip, head), cfg.rel_clip, tau)
		inkling2_head(state, layer, slot, head, query, relative, state.attended[head*dim:][:dim])
	}
	for &value, index in state.attended[:width] {
		value *= cpu.sigmoid(state.gate[index])
	}
	inkling2_project(state, state.result, layer.output, state.attended[:width])
	inkling2_conv(state, state.result, slot.history[2], layer.conv[2], nil, 0)
}
