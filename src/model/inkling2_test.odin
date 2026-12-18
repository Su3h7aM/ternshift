package model

import "core:math"
import "core:slice"
import "core:testing"
import "../cpu"

@(private)
inkling2_test_view :: proc(values: []f32, cols: int) -> Tensor_View {
	return {data = slice.reinterpret([]u8, values), dtype = .F32, rows = len(values)/cols, cols = cols}
}

@(test)
inkling2_image_rows_bypass_norm_and_guard_replay :: proc(t: ^testing.T) {
	weights := inkling2_vk_fixture()
	state: Inkling2_State
	if !testing.expect(t, inkling2_state_init(&state, &weights, 24)) {
		return
	}
	defer inkling2_state_destroy(&state)
	text, ok := inkling2_forward(&weights, &state, []i32{1, 2, 3}, 0)
	testing.expect(t, ok)
	expected := slice.clone(text, context.temp_allocator)
	inkling2_state_reset(&state)
	row: [32]f32
	cpu.rms_norm(row[:], inkling2_row(&state, weights.embedding, 2), inkling2_row(&state, weights.embedding_norm), weights.cfg.epsilon)
	input := Multimodal_Input{tokens = []u32{1, 0, 3}, embed_spans = []Embedding_Span{{1, 1, row[:], nil, 0}}}
	actual, injected := inkling2_forward_multimodal(&weights, &state, input)
	testing.expect(t, injected && slice.equal(actual, expected))
	testing.expect_value(t, state.image_end_pos, 2)
	testing.expect(t, !inkling2_rollback(&weights, &state, 1))
	testing.expect(t, inkling2_rollback(&weights, &state, 2))
	block: [INKLING2_ROLLBACK_DEPTH]i32
	_, verified := inkling2_forward(&weights, &state, block[:], 2, false)
	testing.expect(t, verified && inkling2_rollback(&weights, &state, 2))
	_, advanced := inkling2_forward(&weights, &state, []i32{1, 2, 3, 4, 5, 6, 1, 2, 3, 4}, 2, false)
	testing.expect(t, advanced && !inkling2_rollback(&weights, &state, 3))
	testing.expect_value(t, state.position, 12)
	inkling2_state_reset(&state)
	testing.expect_value(t, state.image_end_pos, 0)
	input.embed_spans[0].rows = row[:31]
	_, invalid := inkling2_forward_multimodal(&weights, &state, input)
	testing.expect(t, !invalid && state.position == 0)
}

@(test)
inkling2_routing_situ_and_cap :: proc(t: ^testing.T) {
	testing.expect(t, abs(inkling2_situ(-2, 10, 4, 25)+2.092976) < 1e-5)
	testing.expect(t, abs(inkling2_softcap(60, 30)-28.920827) < 1e-5)
	testing.expect_value(t, inkling2_softcap(60, 0), f32(60))
	probs := []f32{0, 2, -math.ln_f32(3)}
	selection: [3]f32
	ids: [2]int
	inkling2_route(probs, []f32{0, -1, 1}, selection[:], ids[:], 8)
	testing.expect_value(t, ids, [2]int{2, 0})
	testing.expect(t, abs(probs[2]-8.0/3) < 1e-5 && abs(probs[0]-16.0/3) < 1e-5)
	tiny := []f32{-50}
	inkling2_route(tiny, nil, selection[:1], ids[:1], 8)
	testing.expect(t, abs(tiny[0]-0.15138) < 0.0001)
}

@(test)
inkling2_mix_and_controller :: proc(t: ^testing.T) {
	mixed, scores: [2]f32
	inkling2_mix(mixed[:], []f32{1, 0}, []f32{0, 1}, []f32{math.sqrt_f32(2), 0}, scores[:])
	testing.expect(t, abs(mixed[0]-0.7310586) < 1e-6 && abs(mixed[1]-0.2689414) < 1e-6)
	state := Inkling2_State{pair = []f32{0, 0}, rank = []f32{0}, gain = []f32{0}, forget = []f32{0}}
	testing.expect(t, cpu.scratch_init(&state.scratch, 2) == nil)
	defer cpu.scratch_destroy(&state.scratch)
	ctrl := Inkling2_Controller{
		down = inkling2_test_view([]f32{2, 1}, 2),
		gain = inkling2_test_view([]f32{1}, 1),
		forget = inkling2_test_view([]f32{-1}, 1),
	}
	current := []f32{2}
	inkling2_control(&state, &ctrl, current, []f32{-3})
	testing.expect(t, abs(current[0]-(2-0.761594)) < 1e-5)
	inkling2_expert(&state, current, []f32{2}, inkling2_test_view([]f32{3, 5}, 1), inkling2_test_view([]f32{2, 4}, 2), 1)
	testing.expect_value(t, current[0], f32(40))
}

@(test)
inkling2_conv_tap_order :: proc(t: ^testing.T) {
	state: Inkling2_State
	weight := inkling2_test_view([]f32{1, 2, 3, 4}, 4)
	history := []f32{1, 2, 3}
	value := []f32{4}
	inkling2_conv(&state, value, history, weight, nil, 0)
	testing.expect(t, abs(value[0]-34/math.sqrt_f32(5)) < 1e-5)
	testing.expect(t, slice.equal(history, []f32{2, 3, 4}))
	value[0] = 5
	inkling2_conv(&state, value, history, weight, []f32{1, 2, 3, 4}, 1)
	testing.expect(t, abs(value[0]-75.0/3) < 1e-5)
	testing.expect(t, slice.equal(history, []f32{3, 4, 5}))
}

@(test)
inkling2_relative_sink_and_clip :: proc(t: ^testing.T) {
	cfg := Inkling2_Config{floor = 8192, alpha = 0.1}
	testing.expect_value(t, inkling2_tau(&cfg, 8191), f32(1))
	testing.expect(t, abs(inkling2_tau(&cfg, 16383)-1.0693147) < 1e-6)
	query := []f32{1.5, 4}
	inkling2_clip(query, []f32{2, 1}, 2.5, 2)
	testing.expect(t, slice.equal(query, []f32{3, 4}))
	state := Inkling2_State{position = 1, scores = []f32{0, 0, 0}, sinks = []f32{math.ln_f32(3)}}
	layer := Inkling2_Layer{dim = 1, heads = 1, kv_heads = 1, rel_bias = inkling2_test_view([]f32{math.ln_f32(2)}, 1)}
	slot := Inkling2_Slot{capacity = 2, keys = []f32{0, 0}, values = []f32{2, 5}}
	dst := []f32{0}
	inkling2_head(&state, &layer, &slot, 0, []f32{1}, []f32{1}, dst)
	testing.expect(t, abs(dst[0]-2) < 1e-6)
}

@(private)
inkling2_fixture :: proc() -> (weights: Inkling2_Weights) {
	make_view :: proc(cols, rows: int, seed := 1) -> Tensor_View {
		values := make([]f32, cols*rows, context.temp_allocator)
		for &value, index in values {
			value = f32(((index+seed)*7)%17-8)/10
		}
		return inkling2_test_view(values, cols)
	}
	weights.cfg = {
		context_length = 8, width = 2, experts = 2, block_size = 1, conv = 4, window = 2,
		n_vocab_padded = 5, n_vocab_unpadded = 3, relative = 1, extent = 3, floor = 2,
		core_start = 1, core_end = 3, passes = 3, rank = 1,
		epsilon = 1e-6, qk_clip = 2, rel_clip = 1, alpha = 0.1, beta = 4, linear_beta = 25, scale = 8, cap = 30,
	}
	weights.embedding = make_view(2, 5)
	weights.embedding_norm = make_view(2, 1, 2)
	weights.output = make_view(2, 5, 4)
	weights.output_norm = make_view(2, 1, 3)
	weights.output_query = make_view(2, 1)
	weights.layers = make([]Inkling2_Layer, 4, context.temp_allocator)
	for &layer, index in weights.layers {
		layer = {
			heads = 2, kv_heads = 1, dim = 2, hidden = 2, used = 2, swa = index%2 == 0,
			norm = {make_view(2, 1), make_view(2, 1), make_view(2, 1)},
			qkv = {make_view(2, 4), make_view(2, 2, 2), make_view(2, 2, 3)},
			conv = {make_view(4, 2), make_view(4, 2, 2), make_view(4, 2, 3), make_view(4, 2, 4)},
			conv_proj = {make_view(2, 4), make_view(2, 4, 2)},
			gate = make_view(2, 4), output = make_view(4, 2), sink = make_view(2, 2), q_clip = make_view(2, 2),
			rel = make_view(2, 2), rel_bias = make_view(1, index%2 == 0 ? 2 : 3), rel_clip = make_view(1, 2),
			ffn_query = make_view(2, 1), ffn_norm = make_view(2, 1), router = make_view(2, 2),
			bias = make_view(2, 1), gate_up = make_view(2, 8), down = make_view(2, 4),
			msg_query = make_view(2, 4),
		}
		if index > 0 {
			layer.attn_query = make_view(2, layer.swa ? 1 : 3)
		}
		for &ctrl, branch in layer.ctrl {
			ctrl = {make_view(4, 1, branch), make_view(1, 2), make_view(1, 2, 3)}
		}
	}
	return
}

@(test)
inkling2_prefill_decode_rollback :: proc(t: ^testing.T) {
	weights := inkling2_fixture()
	state: Inkling2_State
	if !testing.expect(t, inkling2_state_init(&state, &weights, 8)) {
		return
	}
	defer inkling2_state_destroy(&state)
	testing.expect_value(t, len(state.slots), 8)
	testing.expect_value(t, state.slots[4].capacity, 8)
	testing.expect_value(t, state.slots[5].capacity, 2)
	taps: [9]int
	state.tap_user = &taps
	state.tap = proc(user: rawptr, position, visit: int, input: []f32) {
		counts := (^[9]int)(user)
		counts[visit] += 1
	}
	tokens := []i32{2, 1, 0, 1, 2}
	all: [15]f32
	last, ok := inkling2_forward(&weights, &state, tokens, 0, all = all[:])
	testing.expect(t, ok && len(last) == 3 && last[0] != last[1])
	for count in taps {
		testing.expect_value(t, count, len(tokens))
	}
	testing.expect(t, !slice.equal(state.slots[1].keys, state.slots[4].keys))
	inkling2_state_reset(&state)
	for _, index in tokens {
		row, valid := inkling2_forward(&weights, &state, tokens[index:][:1], index)
		testing.expect(t, valid && slice.equal(row, all[3*index:][:3]))
	}
	testing.expect(t, inkling2_rollback(&weights, &state, 2))
	_, rejected := inkling2_forward(&weights, &state, []i32{3}, 2)
	testing.expect(t, !rejected && state.position == 2)
	empty, skipped := inkling2_forward(&weights, &state, tokens[2:4], 2, false)
	testing.expect(t, skipped && empty == nil)
	replayed, valid := inkling2_forward(&weights, &state, tokens[4:], 4)
	testing.expect(t, valid && slice.equal(replayed, all[12:]))
	for count in taps {
		testing.expect_value(t, count, 13)
	}
}
