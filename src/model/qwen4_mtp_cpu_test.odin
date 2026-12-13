package model

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:testing"
import modeldir "../modeldir"
import "core:time"
import cpu "../cpu"
import gguf "../gguf"
import tensor "../tensor"

@(test)
qwen4_mtp_forward_step_synthetic :: proc(t: ^testing.T) {
	model: Tiny_Qwen4
	if !testing.expect(t, tiny_init(&model), "the synthetic Qwen4 model must build") {
		return
	}
	defer tiny_destroy(&model)

	block := model.weights.blocks[1]
	block.kind = .Mtp
	block.nextn_hnorm = tiny_new(&model, 1, TINY_HIDDEN, 0.5, 1.5)
	block.nextn_enorm = tiny_new(&model, 1, TINY_W, 0.5, 1.5)
	block.nextn_eh_proj = tiny_new(&model, TINY_W, 2*TINY_W, -0.1, 0.1)
	block.nextn_hc_head_norm = tiny_new(&model, 1, TINY_HIDDEN, 0.5, 1.5)
	block.nextn_hc_head_down = tiny_new(&model, TINY_LOW_RANK, TINY_HIDDEN, -0.1, 0.1)
	block.nextn_hc_head_up = tiny_new(&model, TINY_HIDDEN, TINY_LOW_RANK, -0.1, 0.1)
	model.weights.output = tiny_new(&model, TINY_VOCAB, TINY_W, -0.2, 0.2)

	mtp_weights := Qwen4_Mtp_Weights{cfg = model.cfg, block = block, output = model.weights.output}
	state, state_err := qwen4_mtp_state_init(&mtp_weights, 3)
	if !testing.expectf(t, state_err == .None, "MTP state init: %s", qwen4_error_string(state_err)) {
		return
	}
	defer qwen4_mtp_state_destroy(&state)

	scratch: cpu.Scratch
	if scratch_err := cpu.scratch_init(&scratch, TINY_HIDDEN); scratch_err != nil {
		testing.expect(t, false, "MTP matmul scratch init failed")
		return
	}
	defer cpu.scratch_destroy(&scratch)
	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, 1); pool_err != tensor.Pool_Error.None {
		testing.expectf(t, false, "thread pool init: %v", pool_err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	hidden := make([]f32, TINY_HIDDEN)
	embedding := make([]f32, TINY_W)
	defer delete(hidden)
	defer delete(embedding)
	for &value, index in hidden {
		value = f32(index+1)*0.03125
	}
	for &value, index in embedding {
		value = f32(index+1)*0.0625
	}

	first, valid := qwen4_mtp_forward_step(&mtp_weights, &state, &scratch, &pool, hidden, embedding)
	testing.expect(t, valid)
	if !testing.expect_value(t, len(first.logits), TINY_VOCAB) {
		return
	}
	nonzero := false
	for value in first.logits {
		if !math.is_nan(value) && !math.is_inf(value) && value != 0 {
			nonzero = true
		}
		if !testing.expectf(t, !math.is_nan(value) && !math.is_inf(value), "MTP logit is not finite: %v", value) {
			return
		}
	}
	if !testing.expect(t, nonzero, "synthetic MTP logits must be non-zero") {
		return
	}
	first_logits := make([]f32, len(first.logits))
	copy(first_logits, first.logits)
	defer delete(first_logits)
	qwen4_mtp_state_reset(&state)
	second, repeated := qwen4_mtp_forward_step(&mtp_weights, &state, &scratch, &pool, hidden, embedding)
	testing.expect(t, repeated)
	for value, index in second.logits {
		if !testing.expectf(t, value == first_logits[index], "MTP forward is not deterministic at logit %d: %v vs %v", index, value, first_logits[index]) {
			return
		}
	}
	testing.expect(t, second.draft_token >= 0 && second.draft_token < TINY_VOCAB, "MTP draft token must be in the vocabulary")

	tracker: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracker, context.allocator)
	previous_allocator := context.allocator
	context.allocator = mem.tracking_allocator(&tracker)
	qwen4_mtp_state_reset(&state)
	_, valid = qwen4_mtp_forward_step(&mtp_weights, &state, &scratch, &pool, hidden, embedding)
	context.allocator = previous_allocator
	testing.expect(t, valid)
	testing.expect_value(t, tracker.total_allocation_count, 0)
	mem.tracking_allocator_destroy(&tracker)

	qwen4_mtp_state_reset(&state)
	qwen4_f32_tensor(state.blocks[0].ffn_gate_inp)[0] = math.QNAN_F32
	failed, accepted := qwen4_mtp_forward_step(&mtp_weights, &state, &scratch, &pool, hidden, embedding)
	testing.expect(t, !accepted)
	testing.expect(t, failed.logits == nil && failed.h_nextn == nil)
	testing.expect_value(t, state.inner.pos, 0)
}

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

@(test)
test_qwen4_mtp_blk40_probe :: proc(t: ^testing.T) {
	if !qwen4_mtp_probe_enabled() {
		return
	}
	qwen4_full_model_path := modeldir.resolve(QWEN4_FULL_MODEL_REL)
	if qwen4_full_model_path == "" {
		testing.expectf(t, false, "MTP probe model %s not found: set TERNSHIFT_MODEL_DIR", QWEN4_FULL_MODEL_REL)
		return
	}

	file, open_err := gguf.open(qwen4_full_model_path, .Auto)
	if !testing.expectf(t, open_err == .None, "open %s: %v", qwen4_full_model_path, open_err) {
		return
	}
	defer gguf.close(file)
	weights, load_err := qwen4_weights_load(file, {mtp = .Skip})
	if !testing.expectf(t, load_err == .None, "load trunk weights: %s", qwen4_error_string(load_err)) {
		return
	}
	defer qwen4_weights_destroy(&weights)
	mtp_weights, mtp_err := qwen4_mtp_weights_load(file, weights.cfg)
	if !testing.expectf(t, mtp_err == .None, "load blk.40 MTP weights: %s", qwen4_error_string(mtp_err)) {
		return
	}
	defer qwen4_mtp_weights_destroy(&mtp_weights)

	prompt := [16]i32{1, 17, 42, 128, 256, 511, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 7, 23, 91}
	PROBE_DECODE_STEPS :: 12
	PROBE_SEQ_CAPACITY :: 32
	state, state_err := qwen4_state_init(&weights, PROBE_SEQ_CAPACITY)
	if !testing.expectf(t, state_err == .None, "trunk state init: %s", qwen4_error_string(state_err)) {
		return
	}
	defer qwen4_state_destroy(&state)
	mtp_state, mtp_state_err := qwen4_mtp_state_init(&mtp_weights, PROBE_SEQ_CAPACITY)
	if !testing.expectf(t, mtp_state_err == .None, "MTP state init: %s", qwen4_error_string(mtp_state_err)) {
		return
	}
	defer qwen4_mtp_state_destroy(&mtp_state)

	scratch: cpu.Scratch
	if scratch_err := cpu.scratch_init(&scratch, state.hidden); scratch_err != nil {
		testing.expect(t, false, "MTP probe matmul scratch init failed")
		return
	}
	defer cpu.scratch_destroy(&scratch)
	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, 8); pool_err != tensor.Pool_Error.None {
		testing.expectf(t, false, "MTP probe thread pool init: %v", pool_err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	target_tokens := make([]i32, PROBE_DECODE_STEPS)
	hidden_history := make([]f32, (len(prompt)+PROBE_DECODE_STEPS)*state.hidden)
	defer delete(target_tokens)
	defer delete(hidden_history)
	qwen4_state_reset(&state)
	target_logits: []f32
	valid: bool
	for token, position in prompt {
		target_logits, valid = qwen4_forward_token(&weights, &state, &scratch, &pool, token, position, position+1 == len(prompt))
		if !testing.expect(t, valid) {
			return
		}
		copy(hidden_history[position*state.hidden:(position+1)*state.hidden], state.res_hc)
	}
	target_tokens[0] = i32(qwen4_argmax(target_logits))
	for index in 0 ..< PROBE_DECODE_STEPS-1 {
		position := len(prompt)+index
		target_logits, valid = qwen4_forward_token(&weights, &state, &scratch, &pool, target_tokens[index], position)
		if !testing.expect(t, valid) {
			return
		}
		copy(hidden_history[position*state.hidden:(position+1)*state.hidden], state.res_hc)
		target_tokens[index+1] = i32(qwen4_argmax(target_logits))
	}
	fmt.printf("[qwen4-mtp] prompt=%v target=%v\n", prompt, target_tokens)

	for k in 1..=3 {
		accepted_total := 0
		windows := 0
		draft_start := time.now()
		for start in 0..<PROBE_DECODE_STEPS {
			if start%k != 0 {
				continue
			}
			qwen4_mtp_state_reset(&mtp_state)
			previous_position := len(prompt)-2+start
			hidden_start := previous_position*state.hidden
			h_trunk := hidden_history[hidden_start:hidden_start+state.hidden]
			input_token := i32(prompt[len(prompt)-1])
			if start > 0 {
				input_token = target_tokens[start-1]
			}
			cpu.embed_row(weights.token_embd.data, weights.token_embd.dtype, int(input_token), state.width, mtp_state.inner.scratch.embd)
			embedding := mtp_state.inner.scratch.embd
			for draft_index in 0..<min(k, PROBE_DECODE_STEPS-start) {
				result, drafted := qwen4_mtp_forward_step(&mtp_weights, &mtp_state, &scratch, &pool, h_trunk, embedding)
				if !testing.expect(t, drafted) {
					return
				}
				if result.draft_token != target_tokens[start+draft_index] {
					break
				}
				accepted_total += 1
				h_trunk = result.h_nextn
				input_token = result.draft_token
				cpu.embed_row(weights.token_embd.data, weights.token_embd.dtype, int(input_token), state.width, mtp_state.inner.scratch.embd)
				embedding = mtp_state.inner.scratch.embd
			}
			windows += 1
		}
		draft_ms := time.duration_milliseconds(time.since(draft_start))
		expected_length := f64(accepted_total)/f64(windows)
		acceptance_rate := f64(accepted_total)/f64(PROBE_DECODE_STEPS)
		per_step_ms := draft_ms/f64(max(accepted_total, 1))
		fmt.printf("[qwen4-mtp] K=%d acceptance=%.1f%% E[L]=%.3f draft_ms=%.3f ms/draft=%.3f\n", k, acceptance_rate*100, expected_length, draft_ms, per_step_ms)
	}
}

@(private)
qwen4_mtp_probe_enabled :: proc() -> bool {
	value, found := os.lookup_env("TERNSHIFT_TEST_QWEN4_MTP_PROBE", context.allocator)
	if !found {
		return false
	}
	defer delete(value)
	return value != "" && value != "0"
}
