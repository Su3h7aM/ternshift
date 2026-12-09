package model

import "core:testing"

@(test)
test_qwen4_state_skips_host_kv :: proc(t: ^testing.T) {
	model: Tiny_Qwen4
	if !testing.expect(t, tiny_init(&model)) {
		return
	}
	defer tiny_destroy(&model)

	state, err := qwen4_state_init(&model.weights, TINY_SEQ, allocate_host_kv = false)
	if !testing.expect_value(t, err, Qwen4_Error.None) {
		return
	}
	defer qwen4_state_destroy(&state)

	testing.expect(t, state.attention == nil)
	testing.expect_value(t, len(state.recurrent), 2)
	testing.expect_value(t, len(state.recurrent[0].state), TINY_V_HEADS*TINY_SSM_STATE*TINY_SSM_STATE)
	testing.expect_value(t, len(state.scratch.logits), TINY_VOCAB)

	state.pos = 1
	state.recurrent[0].state[0] = 1
	qwen4_state_reset(&state)
	testing.expect_value(t, state.pos, 0)
	testing.expect_value(t, state.recurrent[0].state[0], f32(0))
	testing.expect(t, state.attention == nil)
}
