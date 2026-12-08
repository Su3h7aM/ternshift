package model

import "core:testing"

@(test)
qwen4_mtp_state_lifecycle :: proc(t: ^testing.T) {
	recurrent := [1]bool{false}
	ratios := [1]i32{2}
	cfg := Qwen4_Config{
		block_count = 1,
		trunk_block_count = 1,
		context_length = 3,
		embedding_length = 4,
		head_count = 1,
		head_count_kv = 1,
		key_length = 2,
		value_length = 2,
		rms_epsilon = 1e-5,
		expert_count = 1,
		expert_used_count = 1,
		expert_ff_len = 2,
		shared_ff_len = 2,
		ssm_conv_kernel = 2,
		ssm_state_size = 1,
		ssm_group_count = 1,
		ssm_time_step_rank = 2,
		ssm_inner_size = 2,
		recurrent_layers = recurrent[:],
		compress_ratios = ratios[:],
		hc_count = 2,
		hc_low_rank = 1,
		indexer_head_count = 1,
		indexer_key_length = 1,
		indexer_top_k = 2,
	}
	weights := Qwen4_Mtp_Weights{cfg = cfg}
	state, err := qwen4_mtp_state_init(&weights, 3)
	testing.expect_value(t, err, Qwen4_Error.None)
	defer qwen4_mtp_state_destroy(&state)

	state.inner.pos = 2
	state.inner.res_hc[0] = 7
	state.inner.attention[0].k[0] = 5
	qwen4_mtp_state_reset(&state)
	testing.expect_value(t, state.inner.pos, 0)
	testing.expect_value(t, state.inner.res_hc[0], f32(0))
	testing.expect_value(t, state.inner.attention[0].k[0], u16(0))
}
