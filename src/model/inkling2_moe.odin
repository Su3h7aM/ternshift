package model

import "core:math"
import "core:mem"
import "../cpu"

@(private)
inkling2_situ :: proc(gate, up, beta, linear_beta: f32) -> f32 {
	return beta*math.tanh(gate/beta)*cpu.sigmoid(gate)*(linear_beta*math.tanh(up/linear_beta))
}

@(private)
inkling2_route :: proc(probs, bias, selection: []f32, ids: []int, scale: f32) {
	for &prob, index in probs {
		prob = cpu.sigmoid(prob)
		selection[index] = prob
		if len(bias) > 0 {
			selection[index] += bias[index]
		}
	}
	sum: f32
	for &id in ids {
		id = 0
		for score, index in selection {
			if score > selection[id] {
				id = index
			}
		}
		selection[id] = -math.inf_f32(1)
		sum += probs[id]
	}
	for id in ids {
		probs[id] = probs[id]/(sum+1e-20)*(scale == 0 ? 1 : scale)
	}
}

@(private)
inkling2_expert :: proc(state: ^Inkling2_State, dst, src: []f32, view, scales: Tensor_View, id: int) {
	inkling2_project(state, dst, view, src, id*len(dst))
	if scales.rows > 0 {
		factor := inkling2_row(state, scales)[id]
		for &value in dst {
			value *= factor
		}
	}
}

@(private)
inkling2_moe :: proc(state: ^Inkling2_State, cfg: ^Inkling2_Config, layer: ^Inkling2_Layer) {
	inkling2_project(state, state.probs, layer.router, state.branch)
	bias: []f32
	if layer.bias.rows > 0 {
		bias = inkling2_row(state, layer.bias)
	}
	ids := state.ids[:layer.used]
	inkling2_route(state.probs, bias, state.selection, ids, cfg.scale)
	mem.zero_slice(state.result)
	hidden := layer.hidden
	for id in ids {
		inkling2_expert(state, state.gate_up[:2*hidden], state.branch, layer.gate_up, layer.gate_up_scale, id)
		for &gate, index in state.gate_up[:hidden] {
			gate = inkling2_situ(gate, state.gate_up[hidden+index], cfg.beta, cfg.linear_beta)
		}
		inkling2_expert(state, state.expert, state.gate_up[:hidden], layer.down, layer.down_scale, id)
		for &value, index in state.result {
			value += state.probs[id]*state.expert[index]
		}
	}
}
