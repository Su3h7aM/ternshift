package model

import "core:math"
import "core:slice"
import "core:strings"
import "core:testing"
import "../gguf"

@(private)
dflash_fixture :: proc(target: ^Inkling2_Weights, layer: ^DFlash_Layer, taps: []i32) -> DFlash_Weights {
	view :: proc(values: []f32, width := 2) -> Tensor_View {
		return inkling2_test_view(slice.clone(values, context.temp_allocator), width)
	}
	identity := view([]f32{1, 0, 0, 1})
	ones := view([]f32{1, 1})
	layer^ = {
		swa = true, mix = view([]f32{0.5, 0, 0, 1}, 4), ctx_norm = ones,
		ctx_key = identity, ctx_value = identity, ctx_key_norm = ones,
		norm = ones, query = identity, query_norm = ones, key = identity, key_norm = ones,
		value = identity, output = identity, ffn_norm = ones, gate = identity, up = identity, down = identity,
	}
	return {
		width = 2, vocab = 3, hidden = 2, heads = 1, kv_heads = 1, dim = 2, rank = 1, window = 3,
		context_length = target.cfg.context_length, epsilon = 1e-6, base = 1e6, cap = 30,
		target_layers = taps, layers = slice.from_ptr(layer, 1), embedding = target.embedding, output = target.output,
		embedding_norm = ones, output_norm = ones,
		masks = view([]f32{1, 0, 0, 1, 1, 1, 2, 1, -1, 1, 1, -1, 1, 2}),
		mix = view([]f32{0, 0, 0, 1}, 4), ctx_norm = ones,
		w1 = view([]f32{0, 1, 2}, 1), w2 = view([]f32{-1, 0, 1}, 1),
		bias = view([]f32{0, 0.25, 0}, 3),
		joint = view([]f32{0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0}, 6),
		joint_bias = view([]f32{0, 0, 0.1}, 3),
	}
}

@(test)
dflash_taps_and_markov :: proc(t: ^testing.T) {
	target := inkling2_fixture()
	layer: DFlash_Layer
	weights := dflash_fixture(&target, &layer, []i32{0, 3, 6, 8})
	trunk: Inkling2_State
	testing.expect(t, inkling2_state_init(&trunk, &target, 8))
	defer inkling2_state_destroy(&trunk)
	state: DFlash_State
	testing.expect(t, dflash_state_init(&state, &weights, &trunk))
	defer dflash_state_destroy(&state)
	rows: [9][2]f32
	trunk.tap_user = &rows
	trunk.tap = proc(user: rawptr, position, visit: int, input: []f32) {
		copy((^[9][2]f32)(user)[visit][:], input)
	}
	_, ok := inkling2_forward(&target, &trunk, []i32{1, 2}, 0, false)
	testing.expect(t, ok)
	for visit, index in weights.target_layers {
		testing.expect(t, slice.equal(rows[visit][:], state.features[index*2:][:2]))
	}
	testing.expect(t, !slice.equal(rows[3][:], rows[6][:]))
	testing.expect(t, slice.equal(rows[8][:], trunk.branch))
	expected: [2]f32
	inkling2_rms(expected[:], rows[8][:])
	testing.expect(t, slice.equal(expected[:], dflash_context(&state, 1)))
	dflash_block(&state, 1, 2)
	before := state.block[2]
	masks, _ := tensor_view_f32(weights.masks)
	masks[12] = -3
	dflash_block(&state, 1, 2)
	testing.expect(t, abs(before-state.block[2]) > 1e-5)
	state.joint[4] = 0.5
	hidden := []f32{0.25, -0.1}
	for _ in 0..<2 {
		old := state.joint[0]
		token := dflash_markov(&state, 1, hidden)
		testing.expect(t, abs(state.joint[0]-0.5*(old+math.tanh(f32(1.25)))) < 1e-6)
		markov := math.tanh(old+0.5)
		testing.expect(t, abs(state.chunks[2]-markov) < 1e-6)
		output, _ := tensor_view_f32(target.output)
		for value, row in state.logits {
			bias := row == 1 ? f32(0.25) : f32(row-1)*markov
			base := inkling2_dot(hidden, output[row*2:][:2])
			testing.expect(t, abs(value-inkling2_softcap(base+bias, 30)) < 1e-6)
		}
		testing.expect_value(t, token, i32(2))
	}
}

@(test)
dflash_greedy_rollback :: proc(t: ^testing.T) {
	target := inkling2_fixture()
	target.cfg.context_length = 32
	layer: DFlash_Layer
	weights := dflash_fixture(&target, &layer, []i32{0, 3, 6, 8})
	plain, trunk: Inkling2_State
	testing.expect(t, inkling2_state_init(&plain, &target, 32))
	defer inkling2_state_destroy(&plain)
	testing.expect(t, inkling2_state_init(&trunk, &target, 32))
	defer inkling2_state_destroy(&trunk)
	state: DFlash_State
	testing.expect(t, dflash_state_init(&state, &weights, &trunk))
	defer dflash_state_destroy(&state)
	prompt := []i32{2, 1, 2, 0}
	logits, ok := inkling2_forward(&target, &plain, prompt, 0)
	testing.expect(t, ok)
	_, ok = inkling2_forward(&target, &trunk, prompt, 0)
	testing.expect(t, ok)
	expected: [29]i32
	expected[0] = argmax(logits)
	for index in 1..<len(expected) {
		inkling2_step(&target, &plain, expected[index-1], plain.logits)
		expected[index] = argmax(plain.logits)
	}
	proposals, queue: [DFLASH_BLOCK]i32
	copy(proposals[:], expected[:])
	proposals[3] = (proposals[3]+1)%3
	written := dflash_verify(&target, &state, proposals[:], queue[:], nil)
	testing.expect(t, written == 3 && state.accepted == 2 && trunk.position == 7)
	testing.expect(t, slice.equal(queue[:written], expected[1:4]))
	written = dflash_verify(&target, &state, expected[3:11], queue[:], nil)
	testing.expect(t, written == 8 && state.accepted == 9 && trunk.position == 15)
	testing.expect(t, slice.equal(queue[:], expected[4:12]))
	written = dflash_verify(&target, &state, expected[11:19], queue[:], expected[12:13])
	testing.expect(t, written == 1 && queue[0] == expected[12] && trunk.position == 16)
	for trunk.position < 32 {
		index := trunk.position-len(prompt)
		count := dflash_round(&target, &state, expected[index], queue[:], nil)
		if !testing.expect(t, count > 0 && slice.equal(queue[:count], expected[index+1:][:count])) {
			return
		}
	}
	for slot, index in trunk.slots {
		for history, channel in slot.history {
			testing.expect(t, slice.equal(history, plain.slots[index].history[channel]))
		}
		testing.expect(t, slice.equal(slot.keys, plain.slots[index].keys))
		testing.expect(t, slice.equal(slot.values, plain.slots[index].values))
	}
}

@(test)
inkling2_cache_limit_and_scales :: proc(t: ^testing.T) {
	target := inkling2_fixture()
	target.cfg.context_length = 1 << 20
	target.layers[1].kv_heads = 1024
	trunk: Inkling2_State
	testing.expect(t, !inkling2_state_init(&trunk, &target, target.cfg.context_length))
	for name in ([]string{"output.scale", "output.input_scale"}) {
		file: gguf.File
		file.tensor_index = make(map[string]u32)
		defer delete(file.tensor_index)
		append(&file.tensors, gguf.Tensor{})
		defer delete(file.tensors)
		file.tensor_index[name] = 0
		loader := Inkling2_Loader{file = &file}
		_ = inkling2_tensor(&loader, "output", 2, 3)
		testing.expect(t, strings.contains(loader.failure, name))
	}
}

// dflash_markov_golden pins one Markov head step of the fixture to numbers
// worked out by hand, so a refactor of dflash_markov cannot drift silently:
// h = 0.5*tanh(1.25), markov = tanh(0.5), logits = softcap(output.hidden +
// w2*markov + bias, 30).
@(test)
dflash_markov_golden :: proc(t: ^testing.T) {
	target := inkling2_fixture()
	layer: DFlash_Layer
	weights := dflash_fixture(&target, &layer, []i32{0, 3, 6, 8})
	trunk: Inkling2_State
	testing.expect(t, inkling2_state_init(&trunk, &target, 8))
	defer inkling2_state_destroy(&trunk)
	state: DFlash_State
	testing.expect(t, dflash_state_init(&state, &weights, &trunk))
	defer dflash_state_destroy(&state)
	slice.zero(state.joint)
	state.joint[4] = 0.5
	token := dflash_markov(&state, 1, []f32{0.25, -0.1})
	testing.expect_value(t, token, i32(2))
	testing.expect(t, abs(state.joint[0]-0.42414182) < 1e-6)
	testing.expect(t, abs(state.chunks[2]-0.46211716) < 1e-6)
	golden := [3]f32{-0.31710535, 0.17999784, 0.34710167}
	testing.expect_value(t, len(state.logits), 3)
	for value, row in golden {
		testing.expectf(t, abs(state.logits[row]-value) < 1e-6, "logit %d = %v, want %v", row, state.logits[row], value)
	}
}

@(private)
dflash_test_file :: proc(file: ^gguf.File, keys: []gguf.KV, tensors: []string) {
	file.kv_index = make(map[string]int, context.temp_allocator)
	file.kvs = make([dynamic]gguf.KV, context.temp_allocator)
	file.tensor_index = make(map[string]u32, context.temp_allocator)
	file.tensors = make([dynamic]gguf.Tensor, context.temp_allocator)
	for kv in keys {
		file.kv_index[kv.key] = len(file.kvs)
		append(&file.kvs, kv)
	}
	for name in tensors {
		file.tensor_index[name] = u32(len(file.tensors))
		append(&file.tensors, gguf.Tensor{name = name})
	}
}

@(test)
dflash_rejects_unsupported_keys_and_tensors :: proc(t: ^testing.T) {
	known := []string{"markov_w2.bias", "joint_proj.weight", "blk.0.ctx_mix.weight", "blk.1.ffn_down.weight"}
	file: gguf.File
	dflash_test_file(&file, {{"dflash.hidden_act", "silu"}, {"dflash.rope.scaling.type", "none"}, {"dflash.has_confidence_head", false}}, known)
	testing.expect_value(t, dflash_unsupported(&file, 2), "")
	keys := []gguf.KV{
		{"dflash.embedding_scale", f32(1)}, {"dflash.attention.scale", f32(1)}, {"dflash.attention.value_scale", f32(1)},
		{"dflash.hidden_act", "gelu"}, {"dflash.rope.dimension_sections", u32(0)}, {"dflash.rope.scaling.type", "yarn"},
		{"dflash.rope.scaling.factor", f32(4)}, {"dflash.rope.scaling.original_context_length", u32(4096)},
		{"dflash.has_confidence_head", true},
	}
	for kv in keys {
		dflash_test_file(&file, {kv}, known)
		testing.expectf(t, dflash_unsupported(&file, 2) != "", "accepted %s", kv.key)
	}
	tensors := []string{
		"token_embd.weight", "output.weight", "d2t", "fc.weight", "rope_freqs.weight", "conf_proj.weight",
		"blk.0.attn_q.bias", "blk.0.attn_gate.weight", "blk.0.attn_post_norm.weight", "blk.0.ffn_post_norm.weight",
		"blk.0.layer_output_scale.weight", "blk.0.attn_sinks.weight", "blk.2.attn_q.weight", "blk.x.attn_q.weight",
	}
	for name in tensors {
		dflash_test_file(&file, nil, []string{"joint_proj.weight", name})
		failure := dflash_unsupported(&file, 2)
		testing.expectf(t, strings.contains(failure, name), "accepted %s (%q)", name, failure)
	}
}
