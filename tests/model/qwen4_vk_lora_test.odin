package model

import "core:fmt"
import "core:math"
import "core:mem"
import "core:slice"
import "core:strings"
import "core:testing"
import cpu "../cpu"
import tensor "../tensor"
import vk "../vk"

@(private)
qwen4_lora_test_add_pair :: proc(
	adapter: ^LoRA_Adapter,
	name: string,
	rank, rows, cols: int,
	scale: f32,
	a_dtype, b_dtype: tensor.DType,
	seed: f32,
) -> bool {
	a_values := make([]f32, rank*cols)
	b_values := make([]f32, rows*rank)
	defer delete(a_values)
	defer delete(b_values)
	for index in 0 ..< len(a_values) {
		a_values[index] = (f32(index%7)-3.0)*0.07+f32(seed)*0.03
	}
	for index in 0 ..< len(b_values) {
		b_values[index] = (f32(index%5)-2.0)*0.09-f32(seed)*0.02
	}
	a_raw, a_decoded, a_ok := lora_test_encode_operand(a_values, a_dtype, int(seed))
	if !a_ok {
		return false
	}
	b_raw, b_decoded, b_ok := lora_test_encode_operand(b_values, b_dtype, int(seed)+17)
	if !b_ok {
		delete(a_raw)
		delete(a_decoded)
		return false
	}
	key, _ := strings.clone(name, context.allocator)
	if adapter.pairs == nil {
		adapter.pairs = make(map[string]LoRA_Pair)
	}
	adapter.pairs[key] = LoRA_Pair{
		name    = key,
		rank    = rank,
		rows    = rows,
		cols    = cols,
		scale   = scale,
		a       = a_decoded,
		b       = b_decoded,
		a_dtype = a_dtype,
		b_dtype = b_dtype,
		a_raw   = a_raw,
		b_raw   = b_raw,
	}
	return true
}

@(private)
qwen4_lora_test_hc_layout_allows :: proc(layer: int, target: Qwen4_LoRA_Target) -> bool {
	#partial switch target {
	case .Hc_Attn_Down, .Hc_Attn_Inject, .Hc_Ffn_Down, .Hc_Ffn_Inject:
		return layer%2 != 0
	case .Hc_Attn_Down_Inject, .Hc_Ffn_Down_Inject:
		return layer%2 == 0
	}
	return true
}

@(private)
qwen4_lora_test_add_fixture_targets :: proc(adapter: ^LoRA_Adapter, weights: ^Qwen4_Weights) -> bool {
	formats := [3]tensor.DType{.F32, .F16, .BF16}
	target_index := 0
	for layer in 0 ..< weights.cfg.trunk_block_count {
		block := &weights.blocks[layer]
		for target in Qwen4_LoRA_Target {
			if !qwen4_lora_target_supported_for_kind(block.kind, target) {
				continue
			}
			if !qwen4_lora_test_hc_layout_allows(layer, target) {
				continue
			}
			if (target == .Ple_Key || target == .Ple_Value) && !block.has_ple {
				continue
			}
			view := qwen4_lora_target_view(block, target)
			if view.rows <= 0 || view.cols <= 0 {
				continue
			}
			rank := min(4, min(view.rows, view.cols))
			name := fmt.tprintf("blk.%d.%s", layer, qwen4_lora_target_suffix(target))
			a_dtype := formats[(target_index+layer)%len(formats)]
			b_dtype := formats[(target_index+layer+1)%len(formats)]
			if !qwen4_lora_test_add_pair(
				adapter, name, rank, view.rows, view.cols, 0.75,
				a_dtype, b_dtype, f32(layer*16+target_index),
			) {
				return false
			}
			if qwen4_lora_target_is_hc(target) {
				adapter.hc_active = true
			}
			target_index += 1
		}
	}
	if weights.output.info != nil && weights.output.rows > 0 && weights.output.cols > 0 {
		rank := min(4, min(weights.output.rows, weights.output.cols))
		a_dtype := formats[target_index%len(formats)]
		b_dtype := formats[(target_index+1)%len(formats)]
		if !qwen4_lora_test_add_pair(
			adapter, "output.weight", rank, weights.output.rows, weights.output.cols, 0.75,
			a_dtype, b_dtype, f32(target_index),
		) {
			return false
		}
		target_index += 1
	}
	head_hc := [2]struct {
		name: string,
		view: Tensor_View,
	}{
		{"output_hc_down.weight", weights.output_hc_down},
		{"output_hc_up.weight", weights.output_hc_up},
	}
	for entry in head_hc {
		if entry.view.rows <= 0 || entry.view.cols <= 0 {
			continue
		}
		rank := min(4, min(entry.view.rows, entry.view.cols))
		a_dtype := formats[target_index%len(formats)]
		b_dtype := formats[(target_index+1)%len(formats)]
		if !qwen4_lora_test_add_pair(
			adapter, entry.name, rank, entry.view.rows, entry.view.cols, 0.75,
			a_dtype, b_dtype, f32(target_index),
		) {
			return false
		}
		adapter.hc_active = true
		target_index += 1
	}
	return target_index > 0
}

@(private)
qwen4_lora_test_name_fixture_views :: proc(weights: ^Qwen4_Weights) {
	if len(weights.blocks) < 2 {
		return
	}
	b0 := &weights.blocks[0]
	if b0.attn_qkv_gate.info != nil {
		b0.attn_qkv_gate.info.name = "blk.0.attn_qkv_gate.weight"
	}
	if b0.ssm_beta_alpha.info != nil {
		b0.ssm_beta_alpha.info.name = "blk.0.ssm_beta_alpha.weight"
	}
	if b0.ssm_out.info != nil {
		b0.ssm_out.info.name = "blk.0.ssm_out.weight"
	}
	if b0.ffn_gate_shexp.info != nil {
		b0.ffn_gate_shexp.info.name = "blk.0.ffn_gate_shexp.weight"
	}
	if b0.ffn_up_shexp.info != nil {
		b0.ffn_up_shexp.info.name = "blk.0.ffn_up_shexp.weight"
	}
	if b0.ffn_down_shexp.info != nil {
		b0.ffn_down_shexp.info.name = "blk.0.ffn_down_shexp.weight"
	}
	if b0.ffn_gate_exps.info != nil {
		b0.ffn_gate_exps.info.name = "blk.0.ffn_gate_exps.weight"
	}
	if b0.ffn_up_exps.info != nil {
		b0.ffn_up_exps.info.name = "blk.0.ffn_up_exps.weight"
	}
	if b0.ffn_down_exps.info != nil {
		b0.ffn_down_exps.info.name = "blk.0.ffn_down_exps.weight"
	}
	if b0.ffn_gate_inp.info != nil {
		b0.ffn_gate_inp.info.name = "blk.0.ffn_gate_inp.weight"
	}
	if b0.ple_key.info != nil {
		b0.ple_key.info.name = "blk.0.ple_key.weight"
	}
	if b0.ple_value.info != nil {
		b0.ple_value.info.name = "blk.0.ple_value.weight"
	}
	b1 := &weights.blocks[1]
	if b1.attn_q.info != nil {
		b1.attn_q.info.name = "blk.1.attn_q.weight"
	}
	if b1.attn_k.info != nil {
		b1.attn_k.info.name = "blk.1.attn_k.weight"
	}
	if b1.attn_v.info != nil {
		b1.attn_v.info.name = "blk.1.attn_v.weight"
	}
	if b1.attn_output.info != nil {
		b1.attn_output.info.name = "blk.1.attn_output.weight"
	}
	if b1.ffn_gate_shexp.info != nil {
		b1.ffn_gate_shexp.info.name = "blk.1.ffn_gate_shexp.weight"
	}
	if b1.ffn_up_shexp.info != nil {
		b1.ffn_up_shexp.info.name = "blk.1.ffn_up_shexp.weight"
	}
	if b1.ffn_down_shexp.info != nil {
		b1.ffn_down_shexp.info.name = "blk.1.ffn_down_shexp.weight"
	}
	if b1.ffn_gate_exps.info != nil {
		b1.ffn_gate_exps.info.name = "blk.1.ffn_gate_exps.weight"
	}
	if b1.ffn_up_exps.info != nil {
		b1.ffn_up_exps.info.name = "blk.1.ffn_up_exps.weight"
	}
	if b1.ffn_down_exps.info != nil {
		b1.ffn_down_exps.info.name = "blk.1.ffn_down_exps.weight"
	}
	if b1.ffn_gate_inp.info != nil {
		b1.ffn_gate_inp.info.name = "blk.1.ffn_gate_inp.weight"
	}
	if b1.indexer_q_proj.info != nil {
		b1.indexer_q_proj.info.name = "blk.1.indexer.q_proj.weight"
	}
	if b1.indexer_k_proj.info != nil {
		b1.indexer_k_proj.info.name = "blk.1.indexer.k_proj.weight"
	}
	if weights.output.info != nil {
		weights.output.info.name = "output.weight"
	}
}

@(private)
Qwen4_LoRA_Test_Tiny_Weights :: struct {
	weights: Qwen4_Weights,
	blocks:  [2]Qwen4_Block_Weights,
}

@(private)
qwen4_lora_test_init_tiny_weights :: proc(tiny: ^Qwen4_LoRA_Test_Tiny_Weights) {
	tiny.weights.cfg.trunk_block_count = 2
	tiny.weights.cfg.embedding_length = 5
	tiny.weights.cfg.hc_count = 4
	tiny.weights.cfg.hc_low_rank = 3
	tiny.weights.blocks = tiny.blocks[:]
	tiny.weights.output = {rows = 4, cols = 5, dtype = .F32}
	tiny.weights.output_hc_down = {rows = 3, cols = 20, dtype = .F32}
	tiny.weights.output_hc_up = {rows = 20, cols = 3, dtype = .F32}
	tiny.blocks[0] = {
		kind           = .Recurrent,
		has_ple        = true,
		attn_qkv_gate  = {rows = 7, cols = 5, dtype = .F32},
		ssm_beta_alpha = {rows = 3, cols = 5, dtype = .F32},
		ssm_out        = {rows = 5, cols = 6, dtype = .F32},
		ple_key        = {rows = 7, cols = 5, dtype = .F32},
		ple_value      = {rows = 5, cols = 5, dtype = .F32},
		ffn_gate_shexp = {rows = 4, cols = 5, dtype = .F32},
		ffn_up_shexp   = {rows = 4, cols = 5, dtype = .F32},
		ffn_down_shexp = {rows = 5, cols = 4, dtype = .F32},
		ffn_gate_inp   = {rows = 3, cols = 5, dtype = .F32},
		hc_attn_down_inject = {rows = 7, cols = 20, dtype = .F32},
		hc_attn_up         = {rows = 20, cols = 3, dtype = .F32},
		hc_ffn_down_inject = {rows = 7, cols = 20, dtype = .F32},
		hc_ffn_up          = {rows = 20, cols = 3, dtype = .F32},
	}
	tiny.blocks[1] = {
		kind           = .Full_Attention,
		attn_q         = {rows = 6, cols = 5, dtype = .F32},
		attn_k         = {rows = 3, cols = 5, dtype = .F32},
		attn_v         = {rows = 3, cols = 5, dtype = .F32},
		attn_output    = {rows = 5, cols = 6, dtype = .F32},
		indexer_q_proj = {rows = 6, cols = 5, dtype = .F32},
		indexer_k_proj = {rows = 3, cols = 5, dtype = .F32},
		ffn_gate_shexp = {rows = 4, cols = 5, dtype = .F32},
		ffn_up_shexp   = {rows = 4, cols = 5, dtype = .F32},
		ffn_down_shexp = {rows = 5, cols = 4, dtype = .F32},
		ffn_gate_inp   = {rows = 3, cols = 5, dtype = .F32},
		hc_attn_down_inject = {rows = 7, cols = 20, dtype = .F32},
		hc_attn_up         = {rows = 20, cols = 3, dtype = .F32},
		hc_ffn_down_inject = {rows = 7, cols = 20, dtype = .F32},
		hc_ffn_up          = {rows = 20, cols = 3, dtype = .F32},
	}
}

@(private)
qwen4_vk_lora_test_init_executor :: proc(
	t: ^testing.T,
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	executor: ^Qwen4_Vk_Hybrid_Executor,
) -> bool {
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(fx), "batch fixture must build") {
		return false
	}
	if !qwen4_vk_hybrid_batch_test_executor(t, fx, executor) {
		qwen4_vk_hybrid_fixture_destroy(fx)
		return false
	}
	return true
}

@(private)
qwen4_vk_lora_test_set_adapter :: proc(
	t: ^testing.T,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	adapter: ^LoRA_Adapter,
	operation: string,
) -> bool {
	failure := qwen4_vk_hybrid_set_lora(executor, adapter, context.allocator)
	if failure != "" {
		defer delete(failure, context.allocator)
		return testing.expectf(t, false, "%s: %s", operation, failure)
	}
	return true
}

@(test)
test_qwen4_vk_lora_parity_decode_prefill_verify :: proc(t: ^testing.T) {
	ple_file, ple_table, ple_path, ple_opened := ple_batch_setup(t, "ternshift_qwen4_vk_lora_ple.gguf")
	if !testing.expect(t, ple_opened, "synthetic PLE table must open") {
		defer delete(ple_path, context.allocator)
		return
	}
	defer ple_batch_teardown(ple_file, ple_path)
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx), "batch fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	ple_layers := [1]i32{0}
	ple_multipliers := [3]u64{5, 7, 11}
	ple_offsets := [2]u64{0, 32}
	ple_vocab := [2]u64{32, 32}
	ple_cfg := Qwen4_Ple_Config{
		layers            = ple_layers[:],
		ngram_size        = 3,
		heads_per_ngram   = 1,
		conv_kernel       = 4,
		eos_token_id      = 1,
		image_token_id    = 7,
		embedding_length  = ple_table.cols,
		layer_multipliers = ple_multipliers[:],
		head_offsets      = ple_offsets[:],
		head_vocab_sizes  = ple_vocab[:],
	}
	fx.weights.cfg.ple = ple_cfg
	fx.cfg.ple = ple_cfg
	fx.weights.ple_table = ple_table
	block0 := &fx.weights.blocks[0]
	hidden := fx.shape.streams*fx.shape.width
	ple_rng := Qwen4_Vk_Hybrid_Rng{state = 0x504C45}
	block0.has_ple = true
	block0.ple_key = qwen4_vk_hybrid_fixture_tensor(
		&fx, &ple_rng, hidden, fx.shape.width, .F32, -0.05, 0.05,
	)
	block0.ple_value = qwen4_vk_hybrid_fixture_tensor(
		&fx, &ple_rng, fx.shape.width, fx.shape.width, .F32, -0.05, 0.05,
	)
	block0.ple_conv1d = qwen4_vk_hybrid_fixture_tensor(
		&fx, &ple_rng, hidden, ple_cfg.conv_kernel, .F32, -0.05, 0.05,
	)
	block0.ple_norm_key = qwen4_vk_hybrid_fixture_tensor(
		&fx, &ple_rng, 1, hidden, .F32, 0.5, 1.5,
	)
	block0.ple_norm_query = qwen4_vk_hybrid_fixture_tensor(
		&fx, &ple_rng, 1, hidden, .F32, 0.5, 1.5,
	)
	block0.ple_norm_conv = qwen4_vk_hybrid_fixture_tensor(
		&fx, &ple_rng, 1, hidden, .F32, 0.5, 1.5,
	)
	qwen4_state_destroy(&fx.state)
	state, state_err := qwen4_state_init(&fx.weights, fx.shape.seq)
	if !testing.expectf(t, state_err == .None, "PLE state init: %s", qwen4_error_string(state_err)) {
		fx.state = {}
		return
	}
	fx.state = state
	qwen4_lora_test_name_fixture_views(&fx.weights)
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)

	adapter: LoRA_Adapter
	adapter.user_scale = 1
	defer lora_test_adapter_destroy(&adapter)
	if !testing.expect(t, qwen4_lora_test_add_fixture_targets(&adapter, &fx.weights)) {
		return
	}
	base_q := make([]u8, len(fx.weights.blocks[1].attn_q.data))
	copy(base_q, fx.weights.blocks[1].attn_q.data)
	defer delete(base_q)

	// CPU reference for the single-token path.
	fx.weights.lora = &adapter
	qwen4_state_reset(&fx.state)
	cpu_logits, cpu_ok := qwen4_forward_token(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, 3, 0, true,
	)
	if !testing.expect(t, cpu_ok) {
		fx.weights.lora = nil
		return
	}
	cpu_want := make([]f32, len(cpu_logits))
	copy(cpu_want, cpu_logits)
	defer delete(cpu_want)
	// Restore the fixture's base view and run the GPU paths with the adapter
	// installed through the public setter.
	fx.weights.lora = nil
	if !qwen4_vk_lora_test_set_adapter(t, &executor, &adapter, "adapter activation") {
		return
	}
	testing.expect(t, slice.equal(base_q, fx.weights.blocks[1].attn_q.data))
	testing.expect(t, qwen4_vk_lora_target_active(&executor.lora, 0, .Ple_Key))
	testing.expect(t, qwen4_vk_lora_target_active(&executor.lora, 0, .Ple_Value))
	testing.expect(t, qwen4_vk_lora_target_active(&executor.lora, 1, .Indexer_Q))
	testing.expect(t, qwen4_vk_lora_target_active(&executor.lora, 1, .Indexer_K))
	testing.expect(t, qwen4_vk_lora_output_active(&executor.lora))
	testing.expect(t, !qwen4_vk_decode_graph_supported(&executor))
	testing.expect(t, !qwen4_vk_verify_graph_supported(&executor, 3))

	// Single-token decode path.
	qwen4_state_reset(&fx.state)
	got_decode, decode_err := qwen4_vk_hybrid_forward_token(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, 3, 0, true,
	)
	if !testing.expectf(t, decode_err == .None, "decode: %s", qwen4_vk_hybrid_error_string(decode_err)) {
		return
	}
	decode_worst := qwen4_vk_hybrid_max_error(got_decode, cpu_want)
	testing.expectf(t, decode_worst < 2.0e-2, "LoRA single-token CPU parity max error %g", decode_worst)

	// Prefill path against sequential single-token decode with the same adapter.
	prompt := []i32{3, 5, 9, 17, 2, 3, 5, 9, 17, 4}
	qwen4_state_reset(&fx.state)
	prefill_logits, prefill_err := qwen4_vk_hybrid_forward_batch(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt, 0, true,
	)
	if !testing.expectf(t, prefill_err == .None, "prefill: %s", qwen4_vk_hybrid_error_string(prefill_err)) {
		return
	}
	prefill_want := make([]f32, fx.cfg.vocab_size)
	defer delete(prefill_want)
	qwen4_state_reset(&fx.state)
	for token, index in prompt {
		last := index+1 == len(prompt)
		step_logits, step_err := qwen4_vk_hybrid_forward_token(
			&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, token, index, last,
		)
		if !testing.expectf(t, step_err == .None, "sequential prefill step: %s", qwen4_vk_hybrid_error_string(step_err)) {
			return
		}
		if last {
			copy(prefill_want, step_logits)
		}
	}
	prefill_worst := qwen4_vk_hybrid_max_error(prefill_logits, prefill_want)
	testing.expectf(t, prefill_worst < 1.0e-4, "LoRA prefill parity max error %g", prefill_worst)

	// Verify path against sequential decode with the same adapter.
	verify_tokens := []i32{2, 7, 11}
	verify_logits := make([]f32, len(verify_tokens)*fx.cfg.vocab_size)
	defer delete(verify_logits)
	qwen4_state_reset(&fx.state)
	verify_res, verify_err := qwen4_vk_hybrid_verify_batch(
		&executor, &fx.state, verify_tokens, verify_logits, nil, &fx.scratch, &fx.pool,
	)
	if !testing.expectf(t, verify_err == .None, "verify: %s", qwen4_vk_hybrid_error_string(verify_err)) {
		return
	}
	testing.expect_value(t, verify_res.count, len(verify_tokens))
	verify_want := make([]f32, len(verify_tokens)*fx.cfg.vocab_size)
	defer delete(verify_want)
	qwen4_state_reset(&fx.state)
	for token, index in verify_tokens {
		step_logits, step_err := qwen4_vk_hybrid_forward_token(
			&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, token, index, true,
		)
		if !testing.expectf(t, step_err == .None, "sequential verify step: %s", qwen4_vk_hybrid_error_string(step_err)) {
			return
		}
		copy(verify_want[index*fx.cfg.vocab_size:][:fx.cfg.vocab_size], step_logits)
	}
	verify_worst := qwen4_vk_hybrid_max_error(verify_logits, verify_want)
	testing.expectf(t, verify_worst < 1.0e-4, "LoRA verify parity max error %g", verify_worst)
}

@(test)
test_qwen4_vk_lora_rejection_preserves_queue_pipelines_and_adapter :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_lora_test_init_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	defer qwen4_vk_hybrid_destroy(&executor)

	pending := &executor.decode_submits[QWEN4_VK_HYBRID_COMBINE_SLOT]
	command, begin_err := vk.cmd_begin_reuse(&executor.ctx, pending)
	if !testing.expect_value(t, begin_err, vk.Vk_Error.None) {
		return
	}
	if !testing.expect_value(t, vk.cmd_end_and_submit_reuse(&executor.ctx, &command, pending), vk.Vk_Error.None) {
		return
	}
	testing.expect(t, pending.in_flight)
	pending_reuse := pending.reuse_count
	pipelines_before := executor.ctx.pipelines_created
	testing.expect(t, !executor.lora.pipelines_loaded)

	cases := []struct {
		name: string,
		want: string,
	}{
		{"blk.0.ffn_gate_exps.weight", "rank-3"},
		{"blk.0.ffn_up_exps.weight", "per-expert LoRA mapping"},
		{"blk.0.hc_attn_norm.weight", "norm parameter"},
		{"blk.0.hc_ffn_norm.weight", "norm parameter"},
		{"output_hc_norm.weight", "hyper-connection norm"},
		{"blk.0.ssm_conv1d.weight", "convolution"},
		{"blk.0.ssm_a", "state parameter"},
		{"blk.0.ssm_dt.bias", "state parameter"},
		{"blk.0.ssm_norm.weight", "norm parameter"},
		{"blk.0.ple_conv1d.weight", "PLE convolution"},
		{"blk.0.ple_norm_query.weight", "PLE norm"},
		{"blk.0.attn_q_norm.weight", "norm parameter"},
		{"blk.0.indexer.k_norm.weight", "norm parameter"},
		{"token_embd.weight", "embedding lookup"},
		{"per_layer_token_embd.weight", "embedding lookup"},
		{"blk.0.ffn_gate_inp_shexp.weight", "shared-expert gate projection"},
		{"blk.0.ple_key.weight", "requires per-layer embedding projections"},
		{"blk.0.ple_value.weight", "requires per-layer embedding projections"},
		{"blk.0.attn_q.weight", "does not match block"},
		{"blk.0.indexer.q_proj.weight", "does not match block"},
		{"blk.40.attn_q.weight", "MTP draft block"},
		{"blk.40.nextn.eh_proj.weight", "MTP"},
		{"blk.0.unknown.weight", "not a supported pre-activation linear projection"},
		{"blk.0.ffn_down_exps.weight", "rank-3"},
		{"blk.0.indexer.q_norm.weight", "norm parameter"},
		{"blk.0.ple_norm_key.weight", "PLE norm"},
		{"blk.1.attn_qkv_gate.weight", "does not match block"},
		{"blk..attn_qkv_gate.weight", ""},
		{"blk.0x.attn_qkv_gate.weight", ""},
	}
	for test_case in cases {
		name := test_case.name
		bad := LoRA_Adapter{user_scale = 1}
		defer lora_test_adapter_destroy(&bad)
		if !testing.expect(t, qwen4_lora_test_add_pair(&bad, name, 1, 2, 2, 1, .F32, .F32, 0)) {
			return
		}
		failure := qwen4_vk_hybrid_set_lora(&executor, &bad, context.allocator)
		testing.expectf(t, failure != "", "target %s must fail activation", name)
		if failure != "" {
			defer delete(failure, context.allocator)
			if test_case.want != "" {
				testing.expectf(
					t, strings.contains(failure, test_case.want),
					"target %s: failure %q must contain %q", name, failure, test_case.want,
				)
			}
		}
		testing.expect(t, !qwen4_vk_hybrid_lora_active(&executor))
		testing.expectf(t, pending.in_flight, "target %s must not drain pending work", name)
		testing.expect_value(t, pending.reuse_count, pending_reuse)
		testing.expect_value(t, executor.ctx.pipelines_created, pipelines_before)
		testing.expect(t, !executor.lora.pipelines_loaded)
	}

	bad_meta: {
		shape_bad: LoRA_Adapter
		shape_bad.user_scale = 1
		if !qwen4_lora_test_add_pair(&shape_bad, "blk.0.attn_qkv_gate.weight", 1, 2, 2, 1, .F32, .F32, 0) {
			return
		}
		defer lora_test_adapter_destroy(&shape_bad)
		failure := qwen4_vk_hybrid_set_lora(&executor, &shape_bad, context.allocator)
		testing.expect(t, failure != "")
		if failure != "" {
			delete(failure, context.allocator)
		}

		// The runtime rejects the same bad adapter without claiming its context
		// or creating pipelines when called directly.
		direct_rt: Qwen4_Vk_LoRA_Runtime
		failure = qwen4_vk_lora_runtime_set(
			&executor.ctx, &direct_rt, &fx.weights, &shape_bad, 8, context.allocator,
		)
		testing.expect(t, failure != "")
		if failure != "" {
			delete(failure, context.allocator)
		}
		testing.expect(t, direct_rt.ctx == nil)
		testing.expect(t, !direct_rt.pipelines_loaded)
		testing.expect_value(t, executor.ctx.pipelines_created, pipelines_before)

		scale_bad: LoRA_Adapter
		scale_bad.user_scale = 1
		view := fx.weights.blocks[0].attn_qkv_gate
		if !qwen4_lora_test_add_pair(
			&scale_bad, "blk.0.attn_qkv_gate.weight", 1, view.rows, view.cols, 0,
			.F32, .F32, 0,
		) {
			return
		}
		failure = qwen4_vk_hybrid_set_lora(&executor, &scale_bad, context.allocator)
		testing.expect(t, failure != "")
		if failure != "" {
			delete(failure, context.allocator)
		}
		lora_test_adapter_destroy(&scale_bad)

		user_scale_bad: LoRA_Adapter
		user_scale_bad.user_scale = -1
		if !qwen4_lora_test_add_pair(
			&user_scale_bad, "blk.0.attn_qkv_gate.weight", 1, view.rows, view.cols, 1,
			.F32, .F32, 0,
		) {
			return
		}
		failure = qwen4_vk_hybrid_set_lora(&executor, &user_scale_bad, context.allocator)
		testing.expect(t, failure != "")
		if failure != "" {
			delete(failure, context.allocator)
		}
		lora_test_adapter_destroy(&user_scale_bad)

		testing.expect(t, pending.in_flight)
		testing.expect_value(t, pending.reuse_count, pending_reuse)
		testing.expect_value(t, executor.ctx.pipelines_created, pipelines_before)
		testing.expect(t, !executor.lora.pipelines_loaded)
		testing.expect(t, !qwen4_vk_hybrid_lora_active(&executor))
	}

	good: LoRA_Adapter
	good.user_scale = 1
	defer lora_test_adapter_destroy(&good)
	if !testing.expect(t, qwen4_lora_test_add_fixture_targets(&good, &fx.weights)) {
		return
	}
	if !qwen4_vk_lora_test_set_adapter(t, &executor, &good, "valid adapter activation") {
		return
	}
	testing.expect(t, qwen4_vk_hybrid_lora_active(&executor))
	active_storage := executor.lora.storage.handle
	active_layers := &executor.lora.layers[0]
	active_pair_count := executor.lora.pair_count
	active_pipelines := executor.ctx.pipelines_created
	command, begin_err = vk.cmd_begin_reuse(&executor.ctx, pending)
	if !testing.expect_value(t, begin_err, vk.Vk_Error.None) {
		return
	}
	if !testing.expect_value(t, vk.cmd_end_and_submit_reuse(&executor.ctx, &command, pending), vk.Vk_Error.None) {
		return
	}
	testing.expect(t, pending.in_flight)
	pending_reuse = pending.reuse_count

	bad_replace: LoRA_Adapter
	bad_replace.user_scale = 1
	if !testing.expect(t, qwen4_lora_test_add_pair(
		&bad_replace, "blk.1.attn_q.weight", 1, 2, 2, 1, .F32, .F32, 0,
	)) {
		lora_test_adapter_destroy(&bad_replace)
		return
	}
	failure := qwen4_vk_hybrid_set_lora(&executor, &bad_replace, context.allocator)
	testing.expect(t, failure != "")
	if failure != "" {
		delete(failure, context.allocator)
	}
	lora_test_adapter_destroy(&bad_replace)
	testing.expect(t, pending.in_flight)
	testing.expect_value(t, pending.reuse_count, pending_reuse)
	testing.expect_value(t, executor.ctx.pipelines_created, active_pipelines)
	testing.expect(t, executor.lora.pipelines_loaded)
	testing.expect_value(t, executor.lora.storage.handle, active_storage)
	testing.expect(t, &executor.lora.layers[0] == active_layers)
	testing.expect_value(t, executor.lora.pair_count, active_pair_count)
	testing.expect(t, qwen4_vk_lora_target_active(&executor.lora, 0, .Attn_Qkv_Gate))
	testing.expect(t, qwen4_vk_lora_target_active(&executor.lora, 1, .Attn_Q))

	if err := vk.cmd_wait_reuse(&executor.ctx, pending); err != .None {
		testing.expectf(t, false, "drain test pending work: %s", vk.vk_error_string(err))
		return
	}

	// The active adapter still computes the expected result after the rejected swap.
	fx.weights.lora = &good
	qwen4_state_reset(&fx.state)
	cpu_logits, cpu_ok := qwen4_forward_token(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, 3, 0, true,
	)
	fx.weights.lora = nil
	if !testing.expectf(t, cpu_ok, "CPU reference after rejected swap") {
		return
	}
	cpu_want := slice.clone(cpu_logits[:fx.cfg.vocab_size])
	defer delete(cpu_want)
	qwen4_state_reset(&fx.state)
	gpu_logits, gpu_err := qwen4_vk_hybrid_forward_token(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, 3, 0, true,
	)
	if !testing.expectf(t, gpu_err == .None, "GPU decode after rejected swap: %s", qwen4_vk_hybrid_error_string(gpu_err)) {
		return
	}
	preserved_worst := qwen4_vk_hybrid_max_error(gpu_logits[:fx.cfg.vocab_size], cpu_want)
	testing.expectf(t, preserved_worst < 2.0e-2, "adapter after rejected swap parity max error %g", preserved_worst)
}

@(private)
qwen4_vk_lora_test_router_cpu :: proc(
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	adapter: ^LoRA_Adapter,
	layer, tokens: int,
	input: []f32,
	logits: []f32,
	ids: []i32,
	route_weights: []f32,
) -> bool {
	weights := &fx.weights
	saved := weights.lora
	weights.lora = adapter
	defer weights.lora = saved
	block := &weights.blocks[layer]
	if !qwen4_router_logits(weights, logits, block, input, tokens, &fx.scratch, &fx.pool, nil) {
		return false
	}
	selection_logits := make([]f32, tokens*block.ffn_gate_inp.rows)
	defer delete(selection_logits)
	copy(selection_logits, logits[:len(selection_logits)])
	non_finite := false
	return qwen4_router_cpu_select_batch(
		selection_logits, ids, route_weights, tokens, block.ffn_gate_inp.rows,
		weights.cfg.expert_used_count, &fx.pool, &non_finite,
	)
}

@(private)
qwen4_vk_lora_test_router_host_logits :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer, tokens: int,
	input, logits: []f32,
) -> bool {
	block := &executor.weights.blocks[layer]
	gate := block.ffn_gate_inp
	if tokens < 0 || gate.rows <= 0 || gate.cols <= 0 ||
	   len(logits) < tokens*gate.rows || len(input) < tokens*gate.cols {
		return false
	}
	qwen4_router_project_stored(logits[:tokens*gate.rows], gate, input[:tokens*gate.cols], tokens)
	return qwen4_vk_lora_apply_host_router(
		&executor.lora, layer, logits[:tokens*gate.rows], input[:tokens*gate.cols], tokens,
	)
}

@(private)
qwen4_vk_lora_test_router_match :: proc(
	t: ^testing.T,
	label: string,
	got_logits, want_logits: []f32,
	got_ids: []u32,
	want_ids: []i32,
	got_weights, want_weights: []f32,
	logits_tolerance: f32,
) -> bool {
	if !testing.expect_value(t, len(got_logits), len(want_logits)) ||
	   !testing.expect_value(t, len(got_ids), len(want_ids)) ||
	   !testing.expect_value(t, len(got_weights), len(want_weights)) {
		return false
	}
	worst := f32(0)
	worst_index := 0
	for value, index in got_logits {
		delta := math.abs(value-want_logits[index])
		if delta > worst {
			worst = delta
			worst_index = index
		}
	}
	if !testing.expectf(
		t, worst <= logits_tolerance,
		"%s: router logits[%d] GPU %g CPU %g max error %g",
		label, worst_index, got_logits[worst_index], want_logits[worst_index], worst,
	) {
		return false
	}
	for id, index in got_ids {
		if !testing.expectf(
			t, i32(id) == want_ids[index],
			"%s: top-k slot %d GPU %d CPU %d", label, index, id, want_ids[index],
		) {
			return false
		}
	}
	for weight, index in got_weights {
		if !testing.expectf(
			t, math.abs(weight-want_weights[index]) <= 1.0e-5,
			"%s: top-k weight %d GPU %g CPU %g", label, index, weight, want_weights[index],
		) {
			return false
		}
	}
	return true
}

@(private)
qwen4_vk_lora_test_router_adapter :: proc(adapter: ^LoRA_Adapter, rows, cols: int, scale: f32) {
	a := make([]f32, cols)
	b := make([]f32, rows)
	a[0] = 1
	b[0] = -0.5
	b[2] = 0.5
	b[3] = 1
	key, _ := strings.clone("blk.0.ffn_gate_inp.weight", context.allocator)
	adapter.user_scale = 1
	adapter.pairs = make(map[string]LoRA_Pair)
	adapter.pairs[key] = LoRA_Pair{
		name = key, rank = 1, rows = rows, cols = cols, scale = scale,
		a = a, b = b, a_dtype = .F32, b_dtype = .F32,
		a_raw = slice.clone(slice.to_bytes(a)),
		b_raw = slice.clone(slice.to_bytes(b)),
	}
}

@(test)
test_qwen4_vk_lora_router_disables_fast_router :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx), "batch fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(
		t, &executor, &fx, {vram_total_bytes = 1 << 30, slab_limit = 1, quantized_router = true},
	) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !testing.expect_value(t, executor.router_mode, Qwen4_Router_Mode.Q8_0_GPU) {
		return
	}

	width := fx.cfg.embedding_length
	experts := fx.cfg.expert_count
	top_k := fx.cfg.expert_used_count
	adapter: LoRA_Adapter
	defer lora_test_adapter_destroy(&adapter)
	qwen4_vk_lora_test_router_adapter(&adapter, experts, width, 64)
	if !qwen4_vk_lora_test_set_adapter(t, &executor, &adapter, "fast-router adapter activation") {
		return
	}
	testing.expect_value(t, executor.router_mode, Qwen4_Router_Mode.F32_Host)
	testing.expect(t, !executor.router_bf16)
	testing.expect(t, executor.router_fast_suspended)
	testing.expect_value(t, executor.saved_router_mode, Qwen4_Router_Mode.Q8_0_GPU)
	testing.expect(t, qwen4_vk_lora_router_active(&executor.lora, 0))

	tokens := 3
	input := make([]f32, tokens*width)
	defer delete(input)
	for &value, index in input {
		value = f32((index*23+5)%19-9)/48
	}
	for token in 0 ..< tokens {
		input[token*width] = 0.8
	}
	qwen4_lora_test_name_fixture_views(&fx.weights)
	want_logits := make([]f32, tokens*experts)
	defer delete(want_logits)
	want_ids := make([]i32, tokens*top_k)
	defer delete(want_ids)
	want_weights := make([]f32, tokens*top_k)
	defer delete(want_weights)
	if !testing.expect(t, qwen4_vk_lora_test_router_cpu(
		&fx, &adapter, 0, tokens, input, want_logits, want_ids, want_weights,
	)) {
		return
	}
	host_logits := make([]f32, tokens*experts)
	defer delete(host_logits)
	host_ids := make([]i32, tokens*top_k)
	defer delete(host_ids)
	host_weights := make([]f32, tokens*top_k)
	defer delete(host_weights)
	if !testing.expect_value(
		t,
		qwen4_vk_hybrid_route_host(
			&executor, 0, input, tokens, host_ids, host_weights, host_logits,
			&fx.scratch, &fx.pool,
		),
		Qwen4_Vk_Hybrid_Error.None,
	) {
		return
	}
	host_ids_u32 := make([]u32, len(host_ids))
	defer delete(host_ids_u32)
	for id, index in host_ids {
		host_ids_u32[index] = u32(id)
	}
	host_spec_logits := make([]f32, tokens*experts)
	defer delete(host_spec_logits)
	if !testing.expect(t, qwen4_vk_lora_test_router_host_logits(
		&executor, 0, tokens, input, host_spec_logits,
	)) {
		return
	}
	qwen4_vk_lora_test_router_match(
		t, "fast-disabled host fallback", host_spec_logits, want_logits,
		host_ids_u32, want_ids, host_weights, want_weights, 5.0e-2,
	)

	if !qwen4_vk_lora_test_set_adapter(t, &executor, nil, "fast-router adapter clear") {
		return
	}
	testing.expect_value(t, executor.router_mode, Qwen4_Router_Mode.Q8_0_GPU)
	testing.expect(t, !executor.router_fast_suspended)
	testing.expect(t, !qwen4_vk_lora_router_active(&executor.lora, 0))

	bf16_exec: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(
		t, &bf16_exec, &fx, {vram_total_bytes = 1 << 30, slab_limit = 1, router_bf16 = true},
	) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&bf16_exec)
	if !testing.expect(t, bf16_exec.router_bf16) ||
	   !testing.expect_value(t, bf16_exec.router_mode, Qwen4_Router_Mode.F32_GPU) {
		return
	}
	if !qwen4_vk_lora_test_set_adapter(t, &bf16_exec, &adapter, "BF16-router adapter activation") {
		return
	}
	testing.expect(t, bf16_exec.router_fast_suspended)
	testing.expect(t, !bf16_exec.router_bf16)
	if !qwen4_vk_lora_test_set_adapter(t, &bf16_exec, nil, "BF16-router adapter clear") {
		return
	}
	testing.expect(t, bf16_exec.router_bf16)
	testing.expect(t, !bf16_exec.router_fast_suspended)
	testing.expect_value(t, bf16_exec.router_mode, Qwen4_Router_Mode.F32_GPU)
}

qwen4_vk_lora_test_add_expert_pair :: proc(
	adapter: ^LoRA_Adapter,
	name: string,
	cols, rows, experts, rank: int,
	scale: f32,
	a_dtype, b_dtype: tensor.DType,
	active_mask: u64,
	seed: f32,
) -> bool {
	if adapter == nil || experts <= 0 || rank <= 0 || cols <= 0 || rows <= 0 {
		return false
	}
	a_values := make([]f32, experts*rank*cols)
	b_values := make([]f32, experts*rows*rank)
	for expert in 0 ..< experts {
		active := (active_mask & (u64(1) << uint(expert))) != 0
		for r in 0 ..< rank {
			for c in 0 ..< cols {
				value := (f32((r*13+c*7+expert*3)%11)-5.0)*0.018+
					seed*0.01+f32(expert+1)*0.025
				a_values[(expert*rank+r)*cols+c] = value if active else 0
			}
		}
		for row in 0 ..< rows {
			for k in 0 ..< rank {
				value := (f32((row*11+k*5+expert*2)%9)-4.0)*0.024-
					seed*0.008-f32(expert+1)*0.02
				b_values[(expert*rows+row)*rank+k] = value if active else 0
			}
		}
	}
	a_raw, a_decoded, a_ok := lora_test_encode_operand(a_values, a_dtype, int(seed))
	b_raw, b_decoded, b_ok := lora_test_encode_operand(b_values, b_dtype, int(seed)+17)
	delete(a_values)
	delete(b_values)
	if !a_ok || !b_ok {
		delete(a_raw)
		delete(a_decoded)
		delete(b_raw)
		delete(b_decoded)
		return false
	}
	committed := false
	defer if !committed {
		delete(a_raw)
		delete(a_decoded)
		delete(b_raw)
		delete(b_decoded)
	}
	if len(a_raw) == 0 || len(b_raw) == 0 || len(a_raw)%experts != 0 || len(b_raw)%experts != 0 {
		return false
	}
	a_expert_bytes := len(a_raw)/experts
	b_expert_bytes := len(b_raw)/experts
	expert_slices := make([]LoRA_Expert_Slice, experts)
	for expert in 0 ..< experts {
		a_raw_start := expert*a_expert_bytes
		b_raw_start := expert*b_expert_bytes
		a_value_start := expert*rank*cols
		b_value_start := expert*rows*rank
		expert_slices[expert] = LoRA_Expert_Slice{
			expert  = expert,
			rank    = rank,
			cols    = cols,
			rows    = rows,
			scale   = scale,
			a_dtype = a_dtype,
			b_dtype = b_dtype,
			a_raw   = a_raw[a_raw_start:a_raw_start+a_expert_bytes],
			b_raw   = b_raw[b_raw_start:b_raw_start+b_expert_bytes],
			a       = a_decoded[a_value_start:][:rank*cols],
			b       = b_decoded[b_value_start:][:rows*rank],
		}
	}
	if adapter.expert_pairs == nil {
		adapter.expert_pairs = make(map[string]LoRA_Expert_Pair)
	}
	key, _ := strings.clone(name)
	adapter.expert_pairs[key] = LoRA_Expert_Pair{
		experts        = experts,
		rank           = rank,
		cols           = cols,
		rows           = rows,
		scale          = scale,
		a_dtype        = a_dtype,
		b_dtype        = b_dtype,
		a_expert_bytes = a_expert_bytes,
		b_expert_bytes = b_expert_bytes,
		a_raw          = a_raw,
		b_raw          = b_raw,
		a_values       = a_decoded,
		b_values       = b_decoded,
		expert_slices  = expert_slices,
	}
	committed = true
	return true
}

@(private)
qwen4_vk_lora_test_add_expert_targets :: proc(
	adapter: ^LoRA_Adapter,
	weights: ^Qwen4_Weights,
	layers: []int,
	rank: int,
	scale: f32,
	active_mask: u64,
	seed: f32,
	cycle_dtypes := false,
) -> bool {
	formats := [3]tensor.DType{.F32, .F16, .BF16}
	for layer in layers {
		if layer < 0 || layer >= len(weights.blocks) {
			return false
		}
		block := &weights.blocks[layer]
		views := [QWEN4_LORA_EXPERT_TARGET_COUNT]Tensor_View{
			block.ffn_gate_exps,
			block.ffn_up_exps,
			block.ffn_down_exps,
		}
		for target in Qwen4_LoRA_Expert_Target {
			cols, rows, experts, failure := qwen4_vk_lora_expert_base_geometry(
				views[int(target)], context.allocator,
			)
			if failure != "" {
				delete(failure, context.allocator)
				return false
			}
			a_dtype := tensor.DType.F32
			b_dtype := tensor.DType.F32
			if cycle_dtypes {
				index := (layer*QWEN4_LORA_EXPERT_TARGET_COUNT+int(target))%len(formats)
				a_dtype = formats[index]
				b_dtype = formats[(index+1)%len(formats)]
			}
			name := fmt.tprintf("blk.%d.%s", layer, qwen4_lora_expert_target_suffix(target))
			if !qwen4_vk_lora_test_add_expert_pair(
				adapter, name, cols, rows, experts, rank, scale,
				a_dtype, b_dtype, active_mask, seed+f32(layer*3+int(target)),
			) {
				return false
			}
		}
	}
	return true
}

@(private)
qwen4_vk_lora_test_apply_expert_device :: proc(
	ctx: ^vk.Compute_Context,
	rt: ^Qwen4_Vk_LoRA_Runtime,
	layer: int,
	target: Qwen4_LoRA_Expert_Target,
	expert: int,
	src_host, dst_host: []f32,
	src_offset_bytes, dst_offset_bytes: u64,
	src_stride, dst_stride, tokens: int,
) -> (got: []f32, err: vk.Vk_Error) {
	got = make([]f32, len(dst_host))
	copy(got, dst_host)
	src_buf, src_err := vk.create_buffer(ctx, u64(len(src_host))*size_of(f32), .Device_Local)
	if src_err != .None {
		delete(got)
		return nil, src_err
	}
	defer vk.destroy_buffer(ctx, &src_buf)
	dst_buf, dst_err := vk.create_buffer(ctx, u64(len(dst_host))*size_of(f32), .Device_Local)
	if dst_err != .None {
		delete(got)
		return nil, dst_err
	}
	defer vk.destroy_buffer(ctx, &dst_buf)
	if upload_err := vk.upload_bytes(ctx, &src_buf, slice.to_bytes(src_host)); upload_err != .None {
		delete(got)
		return nil, upload_err
	}
	if upload_err := vk.upload_bytes(ctx, &dst_buf, slice.to_bytes(dst_host)); upload_err != .None {
		delete(got)
		return nil, upload_err
	}
	command, cmd_err := vk.cmd_begin(ctx)
	if cmd_err != .None {
		delete(got)
		return nil, cmd_err
	}
	apply_err := qwen4_vk_lora_apply_expert(
		rt, &command, layer, target, expert,
		&src_buf, src_offset_bytes, src_stride,
		&dst_buf, dst_offset_bytes, dst_stride, tokens,
	)
	if apply_err != .None {
		vk.cmd_cancel(&command)
		delete(got)
		return nil, apply_err
	}
	if submit_err := vk.cmd_end_and_submit(&command); submit_err != .None {
		delete(got)
		return nil, submit_err
	}
	if download_err := vk.download_bytes(ctx, &dst_buf, slice.to_bytes(got)); download_err != .None {
		delete(got)
		return nil, download_err
	}
	return got, .None
}

@(private)
qwen4_vk_lora_test_expert_expected :: proc(
	adapter: ^LoRA_Adapter,
	pair: ^LoRA_Expert_Pair,
	expert, tokens: int,
	src_host, dst_host: []f32,
	src_offset_bytes, dst_offset_bytes: u64,
	src_stride, dst_stride: int,
) -> []f32 {
	want := make([]f32, len(dst_host))
	copy(want, dst_host)
	expert_slice, ok := lora_expert_pair_slice(pair, expert)
	if !ok {
		return want
	}
	cols := expert_slice.cols
	rows := expert_slice.rows
	dense_src := make([]f32, tokens*cols)
	defer delete(dense_src)
	dense_dst := make([]f32, tokens*rows)
	defer delete(dense_dst)
	src_base := int(src_offset_bytes/size_of(f32))
	dst_base := int(dst_offset_bytes/size_of(f32))
	for token in 0 ..< tokens {
		copy(dense_src[token*cols:][:cols], src_host[src_base+token*src_stride:][:cols])
		copy(dense_dst[token*rows:][:rows], want[dst_base+token*dst_stride:][:rows])
	}
	dense_pair := LoRA_Pair{
		rank  = expert_slice.rank,
		rows  = expert_slice.rows,
		cols  = expert_slice.cols,
		scale = expert_slice.scale,
		a     = expert_slice.a,
		b     = expert_slice.b,
	}
	lora_apply_pair(adapter, dense_pair, dense_dst, dense_src, tokens)
	for token in 0 ..< tokens {
		copy(want[dst_base+token*dst_stride:][:rows], dense_dst[token*rows:][:rows])
	}
	return want
}

@(private)
qwen4_vk_lora_test_cpu_token_logits :: proc(
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	adapter: ^LoRA_Adapter,
	token: i32,
	out: []f32,
) -> bool {
	if fx == nil || len(out) == 0 {
		return false
	}
	saved := fx.weights.lora
	fx.weights.lora = adapter
	defer fx.weights.lora = saved
	qwen4_state_reset(&fx.state)
	logits, ok := qwen4_forward_token(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, token, 0, true,
	)
	if !ok || len(logits) < len(out) {
		return false
	}
	copy(out, logits[:len(out)])
	return true
}

@(private)
qwen4_vk_lora_test_cpu_prefill_logits :: proc(
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	adapter: ^LoRA_Adapter,
	prompt: []i32,
	out: []f32,
) -> bool {
	if fx == nil || len(prompt) == 0 || len(out) == 0 {
		return false
	}
	saved := fx.weights.lora
	fx.weights.lora = adapter
	defer fx.weights.lora = saved
	qwen4_state_reset(&fx.state)
	logits, ok := qwen4_forward_tokens(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, prompt, 0, true,
	)
	if !ok || len(logits) < len(out) {
		return false
	}
	copy(out, logits[:len(out)])
	return true
}

@(test)
test_qwen4_vk_lora_expert_parity_decode_prefill_verify :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx), "batch fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	qwen4_lora_test_name_fixture_views(&fx.weights)

	views: [2][QWEN4_LORA_EXPERT_TARGET_COUNT]Tensor_View
	snapshots: [2][QWEN4_LORA_EXPERT_TARGET_COUNT][]u8
	for layer in 0 ..< 2 {
		block := &fx.weights.blocks[layer]
		views[layer] = {block.ffn_gate_exps, block.ffn_up_exps, block.ffn_down_exps}
		for view, target in views[layer] {
			snapshots[layer][target] = slice.clone(view.data)
		}
	}
	defer {
		for layer in 0 ..< 2 {
			for snapshot in snapshots[layer] {
				delete(snapshot)
			}
		}
	}

	adapter := LoRA_Adapter{user_scale = 1}
	defer lora_test_adapter_destroy(&adapter)
	if !testing.expect(t, qwen4_vk_lora_test_add_expert_targets(
		&adapter, &fx.weights, []int{0, 1}, 3, 0.75, 0xf, 5, cycle_dtypes = true,
	)) {
		return
	}

	vocab := fx.cfg.vocab_size
	prompt := [10]i32{3, 5, 9, 17, 2, 3, 5, 9, 17, 4}
	verify_tokens := [3]i32{2, 7, 11}
	cpu_decode := make([]f32, vocab)
	defer delete(cpu_decode)
	if !testing.expect(t, qwen4_vk_lora_test_cpu_token_logits(
		&fx, &adapter, 3, cpu_decode,
	), "CPU routed-expert LoRA decode reference must run") {
		return
	}
	cpu_prefill := make([]f32, vocab)
	defer delete(cpu_prefill)
	if !testing.expect(t, qwen4_vk_lora_test_cpu_prefill_logits(
		&fx, &adapter, prompt[:], cpu_prefill,
	), "CPU routed-expert LoRA prefill reference must run") {
		return
	}

	resident_decode := make([]f32, vocab)
	defer delete(resident_decode)
	resident_prefill := make([]f32, vocab)
	defer delete(resident_prefill)
	resident_verify := make([]f32, len(verify_tokens)*vocab)
	defer delete(resident_verify)

	{
		executor: Qwen4_Vk_Hybrid_Executor
		if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
			return
		}
		defer qwen4_vk_hybrid_destroy(&executor)
		if !qwen4_vk_lora_test_set_adapter(t, &executor, &adapter, "routed-expert adapter activation") {
			return
		}
		testing.expect(t, qwen4_vk_lora_active(&executor.lora))
		testing.expect_value(t, executor.lora.pair_count, 2*QWEN4_LORA_EXPERT_TARGET_COUNT)
		testing.expect(t, qwen4_vk_lora_layer_expert_active(&executor.lora, 0))
		testing.expect(t, qwen4_vk_lora_layer_expert_active(&executor.lora, 1))
		testing.expect(t, !qwen4_vk_decode_graph_supported(&executor))
		testing.expect(t, !qwen4_vk_verify_graph_supported(&executor, 3))

		qwen4_state_reset(&fx.state)
		decode_logits, decode_err := qwen4_vk_hybrid_forward_token(
			&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, 3, 0, true,
		)
		if !testing.expectf(
			t, decode_err == .None, "routed-expert decode: %s", qwen4_vk_hybrid_error_string(decode_err),
		) {
			return
		}
		copy(resident_decode, decode_logits[:vocab])
		decode_worst := qwen4_vk_hybrid_max_error(resident_decode, cpu_decode)
		testing.expectf(
			t, decode_worst < 2.0e-2,
			"routed-expert LoRA decode CPU parity max error %g", decode_worst,
		)

		qwen4_state_reset(&fx.state)
		prefill_logits, prefill_err := qwen4_vk_hybrid_forward_batch(
			&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:], 0, true,
		)
		if !testing.expectf(
			t, prefill_err == .None, "routed-expert prefill: %s", qwen4_vk_hybrid_error_string(prefill_err),
		) {
			return
		}
		copy(resident_prefill, prefill_logits[:vocab])
		testing.expect_value(t, executor.counters.last_cpu_experts, 0)
		testing.expectf(
			t, executor.counters.last_gpu_experts == len(prompt)*fx.cfg.expert_used_count,
			"resident prefill must run every routed-expert route on the GPU, got %d",
			executor.counters.last_gpu_experts,
		)
		sequential := make([]f32, vocab)
		defer delete(sequential)
		qwen4_state_reset(&fx.state)
		for token, index in prompt {
			step_logits, step_err := qwen4_vk_hybrid_forward_token(
				&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, token, index, true,
			)
			if !testing.expectf(
				t, step_err == .None, "routed-expert sequential prefill step: %s",
				qwen4_vk_hybrid_error_string(step_err),
			) {
				return
			}
			if index+1 == len(prompt) {
				copy(sequential, step_logits[:vocab])
			}
		}
		prefill_seq_worst := qwen4_vk_hybrid_max_error(resident_prefill, sequential)
		testing.expectf(
			t, prefill_seq_worst < 2.0e-4,
			"routed-expert LoRA prefill sequential parity max error %g", prefill_seq_worst,
		)

		verify_got := make([]f32, len(verify_tokens)*vocab)
		defer delete(verify_got)
		qwen4_state_reset(&fx.state)
		verify_res, verify_err := qwen4_vk_hybrid_verify_batch(
			&executor, &fx.state, verify_tokens[:], verify_got, nil, &fx.scratch, &fx.pool,
		)
		if !testing.expectf(
			t, verify_err == .None, "routed-expert verify: %s", qwen4_vk_hybrid_error_string(verify_err),
		) {
			return
		}
		testing.expect_value(t, verify_res.count, len(verify_tokens))
		testing.expect_value(t, executor.counters.last_cpu_experts, 0)
		testing.expectf(
			t, executor.counters.last_gpu_experts == len(verify_tokens)*fx.cfg.expert_used_count,
			"resident verify must run every routed-expert route on the GPU, got %d",
			executor.counters.last_gpu_experts,
		)
		copy(resident_verify, verify_got)
		verify_want := make([]f32, len(verify_tokens)*vocab)
		defer delete(verify_want)
		qwen4_state_reset(&fx.state)
		for token, index in verify_tokens {
			step_logits, step_err := qwen4_vk_hybrid_forward_token(
				&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, token, index, true,
			)
			if !testing.expectf(
				t, step_err == .None, "routed-expert sequential verify step: %s",
				qwen4_vk_hybrid_error_string(step_err),
			) {
				return
			}
			copy(verify_want[index*vocab:][:vocab], step_logits[:vocab])
		}
		verify_seq_worst := qwen4_vk_hybrid_max_error(resident_verify, verify_want)
		testing.expectf(
			t, verify_seq_worst < 2.0e-4,
			"routed-expert LoRA verify sequential parity max error %g", verify_seq_worst,
		)
	}

	prefill_cpu_worst := qwen4_vk_hybrid_max_error(resident_prefill, cpu_prefill)
	testing.expectf(
		t, prefill_cpu_worst < 2.0e-2,
		"routed-expert LoRA prefill CPU parity max error %g", prefill_cpu_worst,
	)

	host_exec: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &host_exec, &fx, Qwen4_Vk_Hybrid_Options{
		vram_total_bytes = 1 << 30,
		slab_limit = 1,
		freeze_promotions = true,
	}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&host_exec)
	if !qwen4_vk_lora_test_set_adapter(t, &host_exec, &adapter, "host fallback adapter activation") {
		return
	}

	qwen4_state_reset(&fx.state)
	host_decode, host_decode_err := qwen4_vk_hybrid_forward_token(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, &host_exec, 3, 0, true,
	)
	if !testing.expectf(
		t, host_decode_err == .None, "host fallback decode: %s",
		qwen4_vk_hybrid_error_string(host_decode_err),
	) {
		return
	}
	testing.expectf(
		t, host_exec.counters.last_cpu_experts == fx.cfg.expert_used_count,
		"host fallback decode must place all %d experts on the CPU, got %d",
		fx.cfg.expert_used_count, host_exec.counters.last_cpu_experts,
	)
	host_decode_worst := qwen4_vk_hybrid_max_error(host_decode[:vocab], resident_decode)
	testing.expectf(
		t, host_decode_worst < 2.0e-2,
		"routed-expert host fallback decode parity max error %g", host_decode_worst,
	)

	qwen4_state_reset(&fx.state)
	host_prefill, host_prefill_err := qwen4_vk_hybrid_forward_batch(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, &host_exec, prompt[:], 0, true,
	)
	if !testing.expectf(
		t, host_prefill_err == .None, "host fallback prefill: %s",
		qwen4_vk_hybrid_error_string(host_prefill_err),
	) {
		return
	}
	testing.expect_value(t, host_exec.counters.last_gpu_experts, 0)
	testing.expectf(
		t, host_exec.counters.last_cpu_experts == len(prompt)*fx.cfg.expert_used_count,
		"host fallback prefill must run every routed-expert route on the CPU, got %d",
		host_exec.counters.last_cpu_experts,
	)
	host_prefill_worst := qwen4_vk_hybrid_max_error(host_prefill[:vocab], resident_prefill)
	testing.expectf(
		t, host_prefill_worst < 2.0e-2,
		"routed-expert host fallback prefill parity max error %g", host_prefill_worst,
	)

	host_verify := make([]f32, len(verify_tokens)*vocab)
	defer delete(host_verify)
	qwen4_state_reset(&fx.state)
	_, host_verify_err := qwen4_vk_hybrid_verify_batch(
		&host_exec, &fx.state, verify_tokens[:], host_verify, nil, &fx.scratch, &fx.pool,
	)
	if !testing.expectf(
		t, host_verify_err == .None, "host fallback verify: %s",
		qwen4_vk_hybrid_error_string(host_verify_err),
	) {
		return
	}
	testing.expect_value(t, host_exec.counters.last_gpu_experts, 0)
	testing.expectf(
		t, host_exec.counters.last_cpu_experts == len(verify_tokens)*fx.cfg.expert_used_count,
		"host fallback verify must run every routed-expert route on the CPU, got %d",
		host_exec.counters.last_cpu_experts,
	)
	host_verify_worst := qwen4_vk_hybrid_max_error(host_verify, resident_verify)
	testing.expectf(
		t, host_verify_worst < 2.0e-2,
		"routed-expert host fallback verify parity max error %g", host_verify_worst,
	)

	for layer in 0 ..< 2 {
		for view, target in views[layer] {
			testing.expectf(
				t, slice.equal(snapshots[layer][target], view.data),
				"base routed-expert tensor layer %d target %v changed", layer, target,
			)
		}
	}
}

@(test)
test_qwen4_vk_lora_expert_host_fallback_parity :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx), "batch fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	qwen4_lora_test_name_fixture_views(&fx.weights)

	adapter := LoRA_Adapter{user_scale = 1}
	defer lora_test_adapter_destroy(&adapter)
	if !testing.expect(t, qwen4_vk_lora_test_add_expert_targets(
		&adapter, &fx.weights, []int{0}, 3, 0.75, 0xf, 13, cycle_dtypes = true,
	)) {
		return
	}

	width := fx.shape.width
	scratch_len := max(width, fx.cfg.expert_ff_len)
	rt: Qwen4_Vk_LoRA_Runtime
	rt.host_gate = make([]f32, scratch_len)
	rt.host_up = make([]f32, scratch_len)
	rt.host_swiglu = make([]f32, scratch_len)
	rt.host_down = make([]f32, scratch_len)
	rt.host_adapter = LoRA_Adapter{user_scale = 1}
	rt.host_adapter.expert_pairs = make(map[string]LoRA_Expert_Pair)
	defer {
		qwen4_vk_lora_host_adapter_destroy(&rt.host_adapter, context.allocator)
		delete(rt.host_gate)
		delete(rt.host_up)
		delete(rt.host_swiglu)
		delete(rt.host_down)
	}
	for key, pair in adapter.expert_pairs {
		a_count := pair.rank*pair.cols
		b_count := pair.rows*pair.rank
		host_slices := make([]LoRA_Expert_Slice, pair.experts)
		a_values := make([]f32, a_count*pair.experts)
		b_values := make([]f32, b_count*pair.experts)
		for expert in 0 ..< pair.experts {
			a_raw := pair.a_raw[expert*pair.a_expert_bytes:][:pair.a_expert_bytes]
			b_raw := pair.b_raw[expert*pair.b_expert_bytes:][:pair.b_expert_bytes]
			a := a_values[expert*a_count:][:a_count]
			b := b_values[expert*b_count:][:b_count]
			if !lora_decode_dense_f32(pair.a_dtype, a_raw, a) ||
			   !lora_decode_dense_f32(pair.b_dtype, b_raw, b) {
				delete(host_slices)
				delete(a_values)
				delete(b_values)
				return
			}
			host_slices[expert] = LoRA_Expert_Slice{
				expert  = expert,
				rank    = pair.rank,
				cols    = pair.cols,
				rows    = pair.rows,
				scale   = pair.scale,
				a_dtype = .F32,
				b_dtype = .F32,
				a       = a,
				b       = b,
			}
		}
		host_key, _ := strings.clone(key)
		rt.host_adapter.expert_pairs[host_key] = LoRA_Expert_Pair{
			experts       = pair.experts,
			rank          = pair.rank,
			cols          = pair.cols,
			rows          = pair.rows,
			scale         = pair.scale,
			a_values      = a_values,
			b_values      = b_values,
			a_dtype       = .F32,
			b_dtype       = .F32,
			expert_slices = host_slices,
		}
	}

	input := make([]f32, width)
	defer delete(input)
	qwen4_vk_hybrid_test_input(input, 7)
	experts := fx.cfg.expert_count
	top_k := fx.cfg.expert_used_count
	logits := make([]f32, experts)
	defer delete(logits)
	probs := make([]f32, experts)
	defer delete(probs)
	ids := make([]int, top_k)
	defer delete(ids)
	route_weights := make([]f32, top_k)
	defer delete(route_weights)
	block := &fx.weights.blocks[0]
	cpu.mat_vec(
		logits, qwen4_mat_weight(block.ffn_gate_inp), input, &fx.scratch, &fx.pool,
	)
	top := cpu.qwen4_moe_route(ids, route_weights, logits, probs)
	if !testing.expect_value(t, top, top_k) {
		return
	}
	refs := make([]Qwen4_Moe_Cpu_Expert_Ref, top)
	defer delete(refs)
	for slot in 0 ..< top {
		refs[slot] = Qwen4_Moe_Cpu_Expert_Ref {
			expert_id = ids[slot],
			weight    = route_weights[slot],
		}
	}

	copy(fx.state.scratch.mixed[:width], input)
	saved := fx.weights.lora
	fx.weights.lora = &adapter
	if !testing.expect(t, qwen4_moe_layer(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, block, 0, 1, nil,
	), "CPU MoE reference must run") {
		fx.weights.lora = saved
		return
	}
	fx.weights.lora = saved
	want := make([]f32, width)
	defer delete(want)
	for slot in 0 ..< top {
		weight := fx.state.scratch.expert_weights[slot]
		for channel in 0 ..< width {
			want[channel] += weight*fx.state.scratch.expert_outputs[slot*width+channel]
		}
	}
	got := make([]f32, width)
	defer delete(got)
	if !testing.expect(t, qwen4_vk_lora_host_experts_decode(
		&rt, block, input, refs, got, &fx.scratch, &fx.pool,
	), "host routed-expert decode must run") {
		return
	}
	worst := qwen4_vk_hybrid_max_error(got, want)
	testing.expectf(t, worst < 1.0e-4, "host routed-expert LoRA parity max error %g", worst)
}

@(private)
qwen4_vk_lora_test_add_layer_hc_pair :: proc(
	adapter: ^LoRA_Adapter,
	weights: ^Qwen4_Weights,
	layer: int,
	target: Qwen4_LoRA_Target,
	rank: int,
	scale: f32,
	a_dtype, b_dtype: tensor.DType,
	seed: f32,
) -> bool {
	block := &weights.blocks[layer]
	view := qwen4_lora_target_view(block, target)
	if view.rows <= 0 || view.cols <= 0 {
		return false
	}
	name := fmt.tprintf("blk.%d.%s", layer, qwen4_lora_target_suffix(target))
	return qwen4_lora_test_add_pair(
		adapter, name, rank, view.rows, view.cols, scale, a_dtype, b_dtype, seed,
	)
}

@(private)
qwen4_vk_lora_test_hc_adapter :: proc(
	adapter: ^LoRA_Adapter,
	weights: ^Qwen4_Weights,
	scale: f32,
) -> bool {
	dtypes := [3]tensor.DType{.F32, .F16, .BF16}
	index := 0
	layer_targets := [4]Qwen4_LoRA_Target{
		.Hc_Attn_Down_Inject,
		.Hc_Attn_Up,
		.Hc_Ffn_Down_Inject,
		.Hc_Ffn_Up,
	}
	for target in layer_targets {
		if !qwen4_vk_lora_test_add_layer_hc_pair(
			adapter, weights, 0, target, 4, scale,
			dtypes[index%len(dtypes)], dtypes[(index+1)%len(dtypes)], f32(index),
		) {
			return false
		}
		index += 1
	}
	split_targets := [6]Qwen4_LoRA_Target{
		.Hc_Attn_Down,
		.Hc_Attn_Inject,
		.Hc_Attn_Up,
		.Hc_Ffn_Down,
		.Hc_Ffn_Inject,
		.Hc_Ffn_Up,
	}
	for target in split_targets {
		if !qwen4_vk_lora_test_add_layer_hc_pair(
			adapter, weights, 1, target, 4, scale,
			dtypes[index%len(dtypes)], dtypes[(index+1)%len(dtypes)], f32(index),
		) {
			return false
		}
		index += 1
	}
	head_targets := [2]struct {
		name: string,
		view: Tensor_View,
	}{
		{"output_hc_down.weight", weights.output_hc_down},
		{"output_hc_up.weight", weights.output_hc_up},
	}
	for entry in head_targets {
		if !qwen4_lora_test_add_pair(
			adapter, entry.name, 4, entry.view.rows, entry.view.cols, scale,
			dtypes[index%len(dtypes)], dtypes[(index+1)%len(dtypes)], f32(index),
		) {
			return false
		}
		index += 1
	}
	adapter.hc_active = true
	return true
}

@(test)
test_qwen4_vk_lora_hc_batched_verify_prefill_parity :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_lora_test_init_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	defer qwen4_vk_hybrid_destroy(&executor)
	if !qwen4_vk_hybrid_test_make_resident(t, &executor) {
		return
	}

	adapter: LoRA_Adapter
	adapter.user_scale = 1
	defer lora_test_adapter_destroy(&adapter)
	if !testing.expect(t, qwen4_vk_lora_test_hc_adapter(&adapter, &fx.weights, 0.6), "HC adapter must build") {
		return
	}
	if !qwen4_vk_lora_test_set_adapter(t, &executor, &adapter, "HC adapter activation") {
		return
	}

	vocab := fx.cfg.vocab_size
	prompt := [5]i32{2, 7, 11, 5, 13}
	for tokens in ([4]int{2, 3, 4, 5}) {
		prefill := make([]f32, tokens*vocab)
		defer delete(prefill)
		verify := make([]f32, tokens*vocab)
		defer delete(verify)
		decode := make([]f32, tokens*vocab)
		defer delete(decode)

		qwen4_state_reset(&fx.state)
		if _, err := qwen4_vk_hybrid_forward_batch(
			&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor,
			prompt[:tokens], 0, true, prefill,
		); !testing.expectf(t, err == .None, "HC prefill (%d tokens): %s", tokens, qwen4_vk_hybrid_error_string(err)) {
			continue
		}
		qwen4_state_reset(&fx.state)
		if _, err := qwen4_vk_hybrid_verify_batch(
			&executor, &fx.state, prompt[:tokens], verify, nil, &fx.scratch, &fx.pool,
		); !testing.expectf(t, err == .None, "HC verify (%d tokens): %s", tokens, qwen4_vk_hybrid_error_string(err)) {
			continue
		}
		qwen4_state_reset(&fx.state)
		for token, index in prompt[:tokens] {
			step, err := qwen4_vk_hybrid_forward_token(
				&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, token, index, true,
			)
			if !testing.expectf(t, err == .None, "HC decode (%d tokens): %s", tokens, qwen4_vk_hybrid_error_string(err)) {
				break
			}
			copy(decode[index*vocab:][:vocab], step)
		}
		prefill_worst := qwen4_vk_hybrid_max_error(prefill, decode)
		verify_worst := qwen4_vk_hybrid_max_error(verify, decode)
		// This fixture turns a change of 1e-7 in one Q8_0 GEMV output into
		// 3.5e-4 in the logits, and the batched kernels round in another order.
		testing.expectf(t, prefill_worst < 1.0e-3, "HC batched prefill (%d tokens) parity max error %g", tokens, prefill_worst)
		testing.expectf(t, verify_worst < 1.0e-3, "HC batched verify (%d tokens) parity max error %g", tokens, verify_worst)
	}
}

@(test)
test_qwen4_vk_lora_hc_host_fallback_parity :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_lora_test_init_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	defer qwen4_vk_hybrid_destroy(&executor)

	adapter: LoRA_Adapter
	adapter.user_scale = 1
	defer lora_test_adapter_destroy(&adapter)
	if !testing.expect(t, qwen4_vk_lora_test_hc_adapter(&adapter, &fx.weights, 0.85)) {
		return
	}
	if !qwen4_vk_lora_test_set_adapter(t, &executor, &adapter, "HC host fallback adapter activation") {
		return
	}

	width := fx.cfg.embedding_length
	hidden := fx.cfg.hc_count*width
	vocab := fx.cfg.vocab_size
	base_logits, base_ok := qwen4_forward_token(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, 3, 0, true,
	)
	if !testing.expect(t, base_ok) {
		return
	}
	base_want := make([]f32, vocab)
	defer delete(base_want)
	copy(base_want, base_logits)

	fx.weights.lora = &adapter
	defer fx.weights.lora = nil
	qwen4_state_reset(&fx.state)
	cpu_logits, cpu_ok := qwen4_forward_token(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, 3, 0, true,
	)
	if !testing.expect(t, cpu_ok) {
		return
	}
	cpu_want := make([]f32, vocab)
	defer delete(cpu_want)
	copy(cpu_want, cpu_logits)
	cpu_res := make([]f32, hidden)
	defer delete(cpu_res)
	copy(cpu_res, fx.state.res_hc[:hidden])

	qwen4_state_reset(&fx.state)
	gpu_logits, gpu_err := qwen4_vk_hybrid_forward_token(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, 3, 0, true,
	)
	if !testing.expectf(t, gpu_err == .None, "HC GPU decode: %s", qwen4_vk_hybrid_error_string(gpu_err)) {
		return
	}
	gpu_worst := qwen4_vk_hybrid_max_error(gpu_logits[:vocab], cpu_want)
	testing.expectf(t, gpu_worst < 2.5e-2, "HC GPU/CPU decode parity max error %g", gpu_worst)
	gpu_res_worst := qwen4_vk_hybrid_max_error(fx.state.res_hc[:hidden], cpu_res)
	testing.expectf(t, gpu_res_worst < 5.0e-2, "HC GPU/CPU residual parity max error %g", gpu_res_worst)

	// Force the hybrid executor through its host trunk fallback; both HC
	// mixers and the output HC head must apply the same adapter as the CPU
	// reference and leave the base tensors unchanged.
	executor.trunk_enabled = false
	qwen4_state_reset(&fx.state)
	host_logits, host_err := qwen4_vk_hybrid_forward_token(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, 3, 0, true,
	)
	if !testing.expectf(t, host_err == .None, "HC host fallback: %s", qwen4_vk_hybrid_error_string(host_err)) {
		return
	}
	host_want := make([]f32, vocab)
	defer delete(host_want)
	copy(host_want, host_logits)
	host_worst := qwen4_vk_hybrid_max_error(host_want, cpu_want)
	testing.expectf(t, host_worst < 2.0e-2, "HC host fallback logits parity max error %g", host_worst)
	host_res_worst := qwen4_vk_hybrid_max_error(fx.state.res_hc[:hidden], cpu_res)
	testing.expectf(t, host_res_worst < 5.0e-2, "HC host fallback residual parity max error %g", host_res_worst)
	cpu_delta := qwen4_vk_hybrid_max_error(cpu_want, base_want)
	host_base_worst := qwen4_vk_hybrid_max_error(host_want, base_want)
	testing.expectf(t, cpu_delta > 1.0e-4, "HC adapter must change the CPU reference logits by %g", cpu_delta)
	testing.expectf(
		t, host_base_worst > 1.0e-4 && host_worst*2.0 < host_base_worst,
		"HC host fallback must apply the adapter deltas (worst %g, base %g)", host_worst, host_base_worst,
	)
}

@(private)
qwen4_lora_test_check_close :: proc(
	t: ^testing.T,
	label: string,
	got, want: []f32,
	tolerance := f32(1.0e-4),
) -> bool {
	if !testing.expect_value(t, len(got), len(want)) {
		return false
	}
	worst := qwen4_vk_hybrid_max_error(got, want)
	return testing.expectf(
		t, worst <= tolerance*max(f32(1), math.abs(want[0])),
		"%s max error %g", label, worst,
	)
}

@(private)
qwen4_lora_test_check_entry_upload :: proc(
	t: ^testing.T,
	storage: []u8,
	entry: ^Qwen4_Vk_LoRA_Entry,
	pair: LoRA_Pair,
	label: string,
) {
	a_want, a_ok := lora_vk_test_expected_upload_bytes(entry.a_format, pair.a_raw)
	b_want, b_ok := lora_vk_test_expected_upload_bytes(entry.b_format, pair.b_raw)
	if !testing.expectf(t, a_ok && b_ok, "%s operand layout", label) {
		delete(a_want)
		delete(b_want)
		return
	}
	defer delete(a_want)
	defer delete(b_want)
	a_at := int(entry.a_offset)
	b_at := int(entry.b_offset)
	testing.expectf(t, mem.compare(storage[a_at:][:len(a_want)], a_want) == 0, "%s A upload layout", label)
	testing.expectf(t, mem.compare(storage[b_at:][:len(b_want)], b_want) == 0, "%s B upload layout", label)
}

@(private)
qwen4_lora_test_gpu_dense_parity :: proc(
	t: ^testing.T,
	ctx: ^vk.Compute_Context,
	rt: ^Qwen4_Vk_LoRA_Runtime,
	adapter: ^LoRA_Adapter,
	name: string,
	layer: int,
	target: Qwen4_LoRA_Target,
	tokens: int,
) -> bool {
	pair, found := adapter.pairs[name]
	if !testing.expectf(t, found, "dense adapter pair %q missing", name) {
		return false
	}
	src_host := make([]f32, tokens*pair.cols)
	defer delete(src_host)
	dst_host := make([]f32, tokens*pair.rows)
	defer delete(dst_host)
	for &value, index in src_host {
		value = f32((index*7 + 3)%19 - 9)*0.125
	}
	for &value, index in dst_host {
		value = f32((index*5 + 1)%11 - 5)*0.25
	}
	want := make([]f32, len(dst_host))
	defer delete(want)
	copy(want, dst_host)
	lora_apply_pair(adapter, pair, want, src_host, tokens)

	src_buf, src_err := vk.create_buffer(ctx, u64(len(src_host))*size_of(f32), .Device_Local)
	if !testing.expectf(t, src_err == .None, "create dense LoRA source: %s", vk.vk_error_string(src_err)) {
		return false
	}
	defer vk.destroy_buffer(ctx, &src_buf)
	dst_buf, dst_err := vk.create_buffer(ctx, u64(len(dst_host))*size_of(f32), .Device_Local)
	if !testing.expectf(t, dst_err == .None, "create dense LoRA destination: %s", vk.vk_error_string(dst_err)) {
		return false
	}
	defer vk.destroy_buffer(ctx, &dst_buf)
	if err := vk.upload_bytes(ctx, &src_buf, slice.to_bytes(src_host)); err != .None {
		testing.expectf(t, false, "upload dense LoRA source: %s", vk.vk_error_string(err))
		return false
	}
	if err := vk.upload_bytes(ctx, &dst_buf, slice.to_bytes(dst_host)); err != .None {
		testing.expectf(t, false, "upload dense LoRA destination: %s", vk.vk_error_string(err))
		return false
	}
	command, cmd_err := vk.cmd_begin(ctx)
	if !testing.expectf(t, cmd_err == .None, "dense LoRA cmd_begin: %s", vk.vk_error_string(cmd_err)) {
		return false
	}
	if err := qwen4_vk_lora_apply(
		rt, &command, layer, target,
		&src_buf, 0, pair.cols, &dst_buf, 0, pair.rows, tokens,
	); err != .None {
		vk.cmd_cancel(&command)
		testing.expectf(t, false, "apply dense LoRA %s: %s", name, vk.vk_error_string(err))
		return false
	}
	if err := vk.cmd_end_and_submit(&command); err != .None {
		testing.expectf(t, false, "submit dense LoRA %s: %s", name, vk.vk_error_string(err))
		return false
	}
	got := make([]f32, len(dst_host))
	defer delete(got)
	if err := vk.download_bytes(ctx, &dst_buf, slice.to_bytes(got)); err != .None {
		testing.expectf(t, false, "download dense LoRA %s: %s", name, vk.vk_error_string(err))
		return false
	}
	return qwen4_lora_test_check_close(t, fmt.tprintf("Qwen4 GPU %s matches CPU", name), got, want, 2e-4)
}

@(private)
qwen4_lora_test_gpu_rows_parity :: proc(
	t: ^testing.T,
	ctx: ^vk.Compute_Context,
	rt: ^Qwen4_Vk_LoRA_Runtime,
	adapter: ^LoRA_Adapter,
	name: string,
	layer: int,
	target: Qwen4_LoRA_Target,
	row_offset, row_count, tokens: int,
) -> bool {
	pair, found := adapter.pairs[name]
	if !testing.expectf(t, found, "HC adapter pair %q missing", name) {
		return false
	}
	if !testing.expect(t, row_offset >= 0 && row_count > 0 && row_offset+row_count <= pair.rows) {
		return false
	}
	src_host := make([]f32, tokens*pair.cols)
	defer delete(src_host)
	dst_host := make([]f32, tokens*row_count)
	defer delete(dst_host)
	for &value, index in src_host {
		value = f32((index*9 + 1)%17 - 8)*0.09375
	}
	for &value, index in dst_host {
		value = f32((index*3 + 2)%13 - 6)*0.1875
	}
	sub_pair := pair
	sub_pair.rows = row_count
	sub_pair.b = pair.b[row_offset*pair.rank:][:row_count*pair.rank]
	want := make([]f32, len(dst_host))
	defer delete(want)
	copy(want, dst_host)
	lora_apply_pair(adapter, sub_pair, want, src_host, tokens)

	src_buf, src_err := vk.create_buffer(ctx, u64(len(src_host))*size_of(f32), .Device_Local)
	if !testing.expectf(t, src_err == .None, "create row-slice LoRA source: %s", vk.vk_error_string(src_err)) {
		return false
	}
	defer vk.destroy_buffer(ctx, &src_buf)
	dst_buf, dst_err := vk.create_buffer(ctx, u64(len(dst_host))*size_of(f32), .Device_Local)
	if !testing.expectf(t, dst_err == .None, "create row-slice LoRA destination: %s", vk.vk_error_string(dst_err)) {
		return false
	}
	defer vk.destroy_buffer(ctx, &dst_buf)
	if err := vk.upload_bytes(ctx, &src_buf, slice.to_bytes(src_host)); err != .None {
		testing.expectf(t, false, "upload row-slice LoRA source: %s", vk.vk_error_string(err))
		return false
	}
	if err := vk.upload_bytes(ctx, &dst_buf, slice.to_bytes(dst_host)); err != .None {
		testing.expectf(t, false, "upload row-slice LoRA destination: %s", vk.vk_error_string(err))
		return false
	}
	command, cmd_err := vk.cmd_begin(ctx)
	if !testing.expectf(t, cmd_err == .None, "row-slice LoRA cmd_begin: %s", vk.vk_error_string(cmd_err)) {
		return false
	}
	if err := qwen4_vk_lora_apply_rows(
		rt, &command, layer, target, row_offset, row_count,
		&src_buf, 0, pair.cols, &dst_buf, 0, row_count, tokens,
	); err != .None {
		vk.cmd_cancel(&command)
		testing.expectf(t, false, "apply row-slice LoRA %s: %s", name, vk.vk_error_string(err))
		return false
	}
	if err := vk.cmd_end_and_submit(&command); err != .None {
		testing.expectf(t, false, "submit row-slice LoRA %s: %s", name, vk.vk_error_string(err))
		return false
	}
	got := make([]f32, len(dst_host))
	defer delete(got)
	if err := vk.download_bytes(ctx, &dst_buf, slice.to_bytes(got)); err != .None {
		testing.expectf(t, false, "download row-slice LoRA %s: %s", name, vk.vk_error_string(err))
		return false
	}
	return qwen4_lora_test_check_close(t, fmt.tprintf("Qwen4 GPU rows %s match CPU", name), got, want, 2e-4)
}

@(private)
qwen4_lora_test_gpu_output_indexed_parity :: proc(
	t: ^testing.T,
	ctx: ^vk.Compute_Context,
	rt: ^Qwen4_Vk_LoRA_Runtime,
	adapter: ^LoRA_Adapter,
	name: string,
	indices: []u32,
) -> bool {
	pair, found := adapter.pairs[name]
	if !testing.expectf(t, found, "output adapter pair %q missing", name) {
		return false
	}
	src_host := make([]f32, pair.cols)
	defer delete(src_host)
	dst_host := make([]f32, len(indices))
	defer delete(dst_host)
	for &value, index in src_host {
		value = f32((index*11 + 5)%23 - 11)*0.09375
	}
	for &value, index in dst_host {
		value = f32((index*7 + 3)%17 - 8)*0.1875
	}
	selected_b := make([]f32, len(indices)*pair.rank)
	defer delete(selected_b)
	for id, slot in indices {
		copy(selected_b[slot*pair.rank:][:pair.rank], pair.b[int(id)*pair.rank:][:pair.rank])
	}
	selected_pair := pair
	selected_pair.rows = len(indices)
	selected_pair.b = selected_b
	want := make([]f32, len(dst_host))
	defer delete(want)
	copy(want, dst_host)
	lora_apply_pair(adapter, selected_pair, want, src_host, 1)

	src_buf, src_err := vk.create_buffer(ctx, u64(len(src_host))*size_of(f32), .Device_Local)
	if !testing.expectf(t, src_err == .None, "create indexed output source: %s", vk.vk_error_string(src_err)) {
		return false
	}
	defer vk.destroy_buffer(ctx, &src_buf)
	dst_buf, dst_err := vk.create_buffer(ctx, u64(len(dst_host))*size_of(f32), .Device_Local)
	if !testing.expectf(t, dst_err == .None, "create indexed output destination: %s", vk.vk_error_string(dst_err)) {
		return false
	}
	defer vk.destroy_buffer(ctx, &dst_buf)
	indices_bytes := make([]u8, len(indices)*size_of(u32))
	defer delete(indices_bytes)
	copy(indices_bytes, slice.to_bytes(indices))
	indices_buf, indices_err := vk.create_buffer(ctx, u64(len(indices_bytes)), .Device_Local)
	if !testing.expectf(t, indices_err == .None, "create indexed output indices: %s", vk.vk_error_string(indices_err)) {
		return false
	}
	defer vk.destroy_buffer(ctx, &indices_buf)
	if err := vk.upload_bytes(ctx, &src_buf, slice.to_bytes(src_host)); err != .None {
		testing.expectf(t, false, "upload indexed output source: %s", vk.vk_error_string(err))
		return false
	}
	if err := vk.upload_bytes(ctx, &dst_buf, slice.to_bytes(dst_host)); err != .None {
		testing.expectf(t, false, "upload indexed output destination: %s", vk.vk_error_string(err))
		return false
	}
	if err := vk.upload_bytes(ctx, &indices_buf, indices_bytes); err != .None {
		testing.expectf(t, false, "upload indexed output indices: %s", vk.vk_error_string(err))
		return false
	}
	command, cmd_err := vk.cmd_begin(ctx)
	if !testing.expectf(t, cmd_err == .None, "indexed output cmd_begin: %s", vk.vk_error_string(cmd_err)) {
		return false
	}
	if err := qwen4_vk_lora_apply_output_indexed(
		rt, &command, &indices_buf, len(indices),
		&src_buf, 0, pair.cols, &dst_buf, 0, len(indices), 1,
	); err != .None {
		vk.cmd_cancel(&command)
		testing.expectf(t, false, "apply indexed output LoRA: %s", vk.vk_error_string(err))
		return false
	}
	if err := vk.cmd_end_and_submit(&command); err != .None {
		testing.expectf(t, false, "submit indexed output LoRA: %s", vk.vk_error_string(err))
		return false
	}
	got := make([]f32, len(dst_host))
	defer delete(got)
	if err := vk.download_bytes(ctx, &dst_buf, slice.to_bytes(got)); err != .None {
		testing.expectf(t, false, "download indexed output LoRA: %s", vk.vk_error_string(err))
		return false
	}
	return qwen4_lora_test_check_close(t, "Qwen4 GPU indexed output matches CPU", got, want, 2e-4)
}

@(test)
test_qwen4_vk_lora_quantized_runtime_upload_swap_and_rollback :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx), "batch fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	qwen4_lora_test_name_fixture_views(&fx.weights)

	block0 := &fx.weights.blocks[0]
	block1 := &fx.weights.blocks[1]
	qkv_view := qwen4_lora_target_view(block0, .Attn_Qkv_Gate)
	q_view := qwen4_lora_target_view(block1, .Attn_Q)
	hc_view := qwen4_lora_target_view(block1, .Hc_Attn_Down)
	shared_view := qwen4_lora_target_view(block0, .Ffn_Gate_Shexp)

	adapter := LoRA_Adapter{user_scale = 1}
	defer lora_test_adapter_destroy(&adapter)
	if !testing.expect(
		t, qwen4_lora_test_add_pair(&adapter, "blk.0.attn_qkv_gate.weight", 32, qkv_view.rows, qkv_view.cols, 0.5, .Q4_K, .F16, 1) &&
		qwen4_lora_test_add_pair(&adapter, "blk.1.attn_q.weight", 32, q_view.rows, q_view.cols, 0.5, .Q8_0, .Q8_0, 2) &&
		qwen4_lora_test_add_pair(&adapter, "blk.1.hc_attn_down.weight", 32, hc_view.rows, hc_view.cols, 0.5, .Q4_K, .Q8_0, 3) &&
		qwen4_lora_test_add_pair(&adapter, "blk.0.ffn_gate_shexp.weight", 32, shared_view.rows, shared_view.cols, 0.5, .Q8_0, .F16, 4) &&
		qwen4_lora_test_add_pair(&adapter, "output.weight", 32, fx.weights.output.rows, fx.weights.output.cols, 0.5, .Q4_K, .Q8_0, 5),
		"quantized Qwen4 adapter pairs must build",
	) {
		return
	}
	adapter.hc_active = true
	if !testing.expect(t, qwen4_vk_lora_test_add_expert_pair(
		&adapter, "blk.0.ffn_gate_exps.weight", 256, 256, 4, 32, 0.5,
		.Q4_K, .Q8_0, 0xf, 6,
	)) {
		return
	}

	ctx: vk.Compute_Context
	if err := vk.vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 quantized LoRA runtime test: %s", vk.vk_error_string(err))
		return
	}
	defer vk.vk_destroy(&ctx)
	if !ctx.caps.push_descriptor {
		fmt.printfln("skipping Qwen4 quantized LoRA runtime test: device has no push descriptors")
		return
	}

	rt: Qwen4_Vk_LoRA_Runtime
	if failure := qwen4_vk_lora_runtime_set(&ctx, &rt, &fx.weights, &adapter, 8, context.allocator); failure != "" {
		testing.expectf(t, false, "quantized Qwen4 runtime set: %s", failure)
		delete(failure)
		return
	}
	defer qwen4_vk_lora_runtime_destroy(&rt)

	testing.expect(t, rt.pipeline_a[int(vk.LoRA_Delta_Format.Q4_K)].pipeline != 0)
	testing.expect(t, rt.pipeline_a[int(vk.LoRA_Delta_Format.Q8_0)].pipeline != 0)
	testing.expect(t, rt.pipeline_b[int(vk.LoRA_Delta_Format.F16)].pipeline != 0)
	testing.expect(t, rt.pipeline_b[int(vk.LoRA_Delta_Format.Q8_0)].pipeline != 0)
	testing.expect(t, rt.pipeline_b_indexed[int(vk.LoRA_Delta_Format.Q8_0)].pipeline != 0)
	testing.expect_value(t, rt.pair_count, 6)

	storage := make([]u8, int(rt.storage.size))
	defer delete(storage)
	if err := vk.download_bytes(&ctx, &rt.storage, storage); err != .None {
		testing.expectf(t, false, "download Qwen4 LoRA storage: %s", vk.vk_error_string(err))
		return
	}
	qwen4_lora_test_check_entry_upload(
		t, storage, &rt.layers[0].targets[int(Qwen4_LoRA_Target.Attn_Qkv_Gate)],
		adapter.pairs["blk.0.attn_qkv_gate.weight"], "Q4_K/F16",
	)
	qwen4_lora_test_check_entry_upload(
		t, storage, &rt.layers[1].targets[int(Qwen4_LoRA_Target.Attn_Q)],
		adapter.pairs["blk.1.attn_q.weight"], "Q8_0/Q8_0",
	)
	qwen4_lora_test_check_entry_upload(
		t, storage, &rt.layers[1].targets[int(Qwen4_LoRA_Target.Hc_Attn_Down)],
		adapter.pairs["blk.1.hc_attn_down.weight"], "HC Q4_K/Q8_0",
	)
	qwen4_lora_test_check_entry_upload(
		t, storage, &rt.output, adapter.pairs["output.weight"], "indexed output Q4_K/Q8_0",
	)

	expert_pair := adapter.expert_pairs["blk.0.ffn_gate_exps.weight"]
	expert_entry := &rt.layers[0].experts[int(Qwen4_LoRA_Expert_Target.Gate)].entries[0]
	expert_storage := make([]u8, int(expert_entry.storage.size))
	defer delete(expert_storage)
	if err := vk.download_bytes(&ctx, &expert_entry.storage, expert_storage); err != .None {
		testing.expectf(t, false, "download Qwen4 expert LoRA storage: %s", vk.vk_error_string(err))
		return
	}
	expert_a_want, expert_a_ok := lora_vk_test_expected_upload_bytes(
		expert_entry.a_format, expert_pair.expert_slices[0].a_raw,
	)
	expert_b_want, expert_b_ok := lora_vk_test_expected_upload_bytes(
		expert_entry.b_format, expert_pair.expert_slices[0].b_raw,
	)
	if testing.expect(t, expert_a_ok && expert_b_ok, "expert expected upload layout") {
		defer delete(expert_a_want)
		defer delete(expert_b_want)
		testing.expect(t, mem.compare(expert_storage[:len(expert_a_want)], expert_a_want) == 0)
		b_at := int(expert_entry.b_offset)
		testing.expect(t, mem.compare(expert_storage[b_at:][:len(expert_b_want)], expert_b_want) == 0)
	}

	testing.expect(t, qwen4_lora_test_gpu_dense_parity(
		t, &ctx, &rt, &adapter, "blk.0.attn_qkv_gate.weight", 0, .Attn_Qkv_Gate, 2,
	))
	testing.expect(t, qwen4_lora_test_gpu_dense_parity(
		t, &ctx, &rt, &adapter, "blk.1.attn_q.weight", 1, .Attn_Q, 2,
	))
	testing.expect(t, qwen4_lora_test_gpu_dense_parity(
		t, &ctx, &rt, &adapter, "blk.0.ffn_gate_shexp.weight", 0, .Ffn_Gate_Shexp, 2,
	))
	testing.expect(t, qwen4_lora_test_gpu_rows_parity(
		t, &ctx, &rt, &adapter, "blk.1.hc_attn_down.weight", 1, .Hc_Attn_Down, 32, 64, 2,
	))
	testing.expect(t, qwen4_lora_test_gpu_output_indexed_parity(
		t, &ctx, &rt, &adapter, "output.weight", []u32{3, 0, 63},
	))

	expert_host_pair := rt.host_adapter.expert_pairs["blk.0.ffn_gate_exps.weight"]
	src_tokens := 2
	src_cols := expert_host_pair.cols
	expert_rows := expert_host_pair.rows
	src_offset_bytes := u64(5)*size_of(f32)
	dst_offset_bytes := u64(3)*size_of(f32)
	src_stride := src_cols + 2
	dst_stride := expert_rows + 1
	expert_src := make([]f32, int(src_offset_bytes/size_of(f32))+src_tokens*src_stride)
	defer delete(expert_src)
	expert_dst := make([]f32, int(dst_offset_bytes/size_of(f32))+src_tokens*dst_stride)
	defer delete(expert_dst)
	for &value, index in expert_src {
		value = f32((index*5 + 1)%13 - 6)*0.0625
	}
	for &value, index in expert_dst {
		value = f32((index*3 + 2)%11 - 5)*0.125
	}
	expert_want := qwen4_vk_lora_test_expert_expected(
		&rt.host_adapter, &expert_host_pair, 0, src_tokens,
		expert_src, expert_dst, src_offset_bytes, dst_offset_bytes, src_stride, dst_stride,
	)
	defer delete(expert_want)
	expert_got, expert_err := qwen4_vk_lora_test_apply_expert_device(
		&ctx, &rt, 0, .Gate, 0,
		expert_src, expert_dst, src_offset_bytes, dst_offset_bytes, src_stride, dst_stride, src_tokens,
	)
	if testing.expectf(t, expert_err == .None, "apply quantized Qwen4 expert: %s", vk.vk_error_string(expert_err)) {
		defer delete(expert_got)
		qwen4_lora_test_check_close(t, "Qwen4 GPU quantized expert matches CPU", expert_got, expert_want, 2e-4)
	}

	// Swap to a float adapter while keeping quantized pipelines cached, then
	// verify a malformed quantized replacement rolls back without changing the
	// active float adapter.
	q4_pipeline := rt.pipeline_a[int(vk.LoRA_Delta_Format.Q4_K)].pipeline
	indexed_q8_pipeline := rt.pipeline_b_indexed[int(vk.LoRA_Delta_Format.Q8_0)].pipeline
	swap := LoRA_Adapter{user_scale = 1}
	defer lora_test_adapter_destroy(&swap)
	if !testing.expect(t, qwen4_lora_test_add_pair(
		&swap, "blk.1.attn_q.weight", 2, q_view.rows, q_view.cols, 0.5, .F16, .F16, 9,
	)) {
		return
	}
	generation_before := rt.generation
	if failure := qwen4_vk_lora_runtime_set(&ctx, &rt, &fx.weights, &swap, 8, context.allocator); failure != "" {
		testing.expectf(t, false, "swap to float Qwen4 adapter: %s", failure)
		delete(failure)
		return
	}
	testing.expect_value(t, rt.pair_count, 1)
	testing.expect(t, rt.generation > generation_before)
	testing.expect_value(t, rt.pipeline_a[int(vk.LoRA_Delta_Format.Q4_K)].pipeline, q4_pipeline)
	testing.expect_value(t, rt.pipeline_b_indexed[int(vk.LoRA_Delta_Format.Q8_0)].pipeline, indexed_q8_pipeline)
	testing.expect(t, qwen4_lora_test_gpu_dense_parity(
		t, &ctx, &rt, &swap, "blk.1.attn_q.weight", 1, .Attn_Q, 2,
	))
	float_generation := rt.generation

	bad_quantized := LoRA_Adapter{user_scale = 1}
	defer lora_test_adapter_destroy(&bad_quantized)
	if !testing.expect(t, qwen4_lora_test_add_pair(
		&bad_quantized, "blk.1.attn_q.weight", 32, q_view.rows, q_view.cols, 0.5,
		.Q4_K, .Q4_K, 10,
	)) {
		return
	}
	if failure := qwen4_vk_lora_runtime_set(
		&ctx, &rt, &fx.weights, &bad_quantized, 8, context.allocator,
	); failure == "" {
		testing.expect(t, false, "rank-32 Q4_K B must fail Qwen4 runtime validation")
	} else {
		testing.expect(
			t, strings.contains(failure, "whole number of blocks") ||
				strings.contains(failure, "unsupported dtype"),
			failure,
		)
		delete(failure)
	}
	testing.expect_value(t, rt.generation, float_generation)
	testing.expect(t, qwen4_lora_test_gpu_dense_parity(
		t, &ctx, &rt, &swap, "blk.1.attn_q.weight", 1, .Attn_Q, 2,
	))

	if failure := qwen4_vk_lora_runtime_set(&ctx, &rt, &fx.weights, nil, 8, context.allocator); failure != "" {
		testing.expectf(t, false, "unload Qwen4 quantized runtime: %s", failure)
		delete(failure)
		return
	}
	testing.expect(t, !qwen4_vk_lora_active(&rt))
	testing.expect_value(t, rt.pipeline_a[int(vk.LoRA_Delta_Format.Q4_K)].pipeline, q4_pipeline)
}
