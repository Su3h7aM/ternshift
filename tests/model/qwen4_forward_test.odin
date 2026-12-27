package model

import "base:runtime"
import "core:math"
import "core:slice"
import "core:testing"
import cpu "../cpu"
import gguf "../gguf"

// QWEN4_FULL_LOGITS_ROOT is the resolved `llama-debug --save-logits` directory
// holding the reference rows and prompt token ids. It is filled once at test
// startup from TERNSHIFT_BASELINES or the XDG cache directory; see
// quality_fixtures_test.odin. A missing directory makes the parity test print an
// explicit skip instead of passing silently, and scripts/baselines rebuilds
// it.
@(private)
QWEN4_FULL_LOGITS_ROOT: string

// QWEN4_FULL_CPU_REFERENCE_ROOT holds an optional llama.cpp CPU-only mirror of
// the same fixtures, produced with:
//
//   llama-debug -m <model> -f <prompt> -n 1 -t 8 -ngl 0 -fa off -c 512 \\
//     --save-logits --logits-output-dir <root>/qwen4_cpu_reference/<fixture>
//
// The saved baseline was a hybrid Vulkan+CPU run, so a same-backend reference is
// the apples-to-apples parity target; the test reports both when both exist.
@(private)
QWEN4_FULL_CPU_REFERENCE_ROOT: string

@(init)
qwen4_full_quality_fixtures_init :: proc "contextless" () {
	context = runtime.default_context()
	QWEN4_FULL_LOGITS_ROOT = quality_fixtures_logits_dir()
	QWEN4_FULL_CPU_REFERENCE_ROOT = quality_fixtures_dir("qwen4_cpu_reference")
}

// --- tiny synthetic model -------------------------------------------------

// The tiny model keeps every head dimension legal for the shared kernels: the
// rope width must not exceed a head, and a PLE table row must be a whole IQ4_NL
// block. It carries one GDN layer and one full-attention QSA layer, which is the
// smallest trunk that exercises both mixers.
@(private)
TINY_W :: 8
@(private)
TINY_STREAMS :: 4
@(private)
TINY_HIDDEN :: TINY_W*TINY_STREAMS
@(private)
TINY_LOW_RANK :: 4
@(private)
TINY_HEADS :: 2
@(private)
TINY_KV_HEADS :: 1
@(private)
TINY_HEAD_DIM :: 4
@(private)
TINY_ROPE :: 4
@(private)
TINY_EXPERTS :: 4
@(private)
TINY_TOP_K :: 2
@(private)
TINY_FF :: 6
@(private)
TINY_SSM_STATE :: 2
@(private)
TINY_V_HEADS :: 4
@(private)
TINY_INNER :: TINY_V_HEADS*TINY_SSM_STATE
@(private)
TINY_CONV_CHANNELS :: 2*TINY_INNER
@(private)
TINY_QK :: TINY_HEADS*TINY_SSM_STATE
@(private)
TINY_VV :: TINY_V_HEADS*TINY_SSM_STATE
@(private)
TINY_INDEXER_HEADS :: 2
@(private)
TINY_INDEXER_HEAD_DIM :: 8
@(private)
TINY_INDEXER_DIM :: TINY_INDEXER_HEADS*TINY_INDEXER_HEAD_DIM
@(private)
TINY_VOCAB :: 64
@(private)
TINY_SEQ :: 16

@(private)
Tiny_Qwen4 :: struct {
	weights:  Qwen4_Weights,
	payloads: [dynamic][]f32,
	infos:    [dynamic]^gguf.Tensor,
	cfg:      Qwen4_Config,
}

@(private)
tiny_rand :: proc(state: ^u64) -> f32 {
	state^ += 0x9E3779B97F4A7C15
	z := state^
	z = (z ~ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ~ (z >> 27)) * 0x94D049BB133111EB
	z = z ~ (z >> 31)
	return f32(z >> 40)/f32(u64(1) << 24)
}

@(private)
tiny_new :: proc(model: ^Tiny_Qwen4, rows, cols: int, low, high: f32) -> Tensor_View {
	data, alloc_err := make([]f32, rows*cols)
	ensure(alloc_err == nil, "tiny Qwen4 weight allocation failed")
	state: u64 = 0x5157_4E33
	for &value, index in data {
		state = state ~ u64(index)
		value = low+(high-low)*tiny_rand(&state)
	}
	append(&model.payloads, data)
	return Tensor_View {
		data = slice.reinterpret([]u8, data),
		dtype = .F32,
		rows = rows,
		cols = cols,
	}
}

// tiny_new_expert adds a routed-expert tensor. `expert_slice` reads the expert
// count and per-expert row count from the tensor's GGUF dimensions, so the
// synthetic tensor carries a stand-in info record.
@(private)
tiny_new_expert :: proc(
	model: ^Tiny_Qwen4,
	rows, cols, per_expert_rows, experts: int,
	low, high: f32,
) -> Tensor_View {
	view := tiny_new(model, rows, cols, low, high)
	info := new(gguf.Tensor)
	info.dims = [gguf.MAX_TENSOR_DIMS]u64{u64(cols), u64(per_expert_rows), u64(experts), 0}
	info.n_dims = 3
	info.type = .F32
	info.nbytes = u64(len(view.data))
	append(&model.infos, info)
	view.info = info
	return view
}

@(private)
tiny_hc :: proc(model: ^Tiny_Qwen4) -> (norm, down_inject, up: Tensor_View) {
	norm = tiny_new(model, 1, TINY_HIDDEN, 0.5, 1.5)
	down_inject = tiny_new(model, TINY_LOW_RANK+TINY_STREAMS, TINY_HIDDEN, -0.1, 0.1)
	up = tiny_new(model, TINY_HIDDEN, TINY_LOW_RANK, -0.1, 0.1)
	return
}

@(private)
tiny_common_block :: proc(model: ^Tiny_Qwen4, block: ^Qwen4_Block_Weights) {
	block.ffn_gate_inp = tiny_new(model, TINY_EXPERTS, TINY_W, -0.1, 0.1)
	block.ffn_gate_inp_shexp = tiny_new(model, 1, TINY_W, -0.1, 0.1)
	block.ffn_gate_exps = tiny_new_expert(model, TINY_FF*TINY_EXPERTS, TINY_W, TINY_FF, TINY_EXPERTS, -0.1, 0.1)
	block.ffn_up_exps = tiny_new_expert(model, TINY_FF*TINY_EXPERTS, TINY_W, TINY_FF, TINY_EXPERTS, -0.1, 0.1)
	block.ffn_down_exps = tiny_new_expert(model, TINY_W*TINY_EXPERTS, TINY_FF, TINY_W, TINY_EXPERTS, -0.1, 0.1)
	block.ffn_gate_shexp = tiny_new(model, TINY_FF, TINY_W, -0.1, 0.1)
	block.ffn_up_shexp = tiny_new(model, TINY_FF, TINY_W, -0.1, 0.1)
	block.ffn_down_shexp = tiny_new(model, TINY_W, TINY_FF, -0.1, 0.1)
	block.hc_attn_norm, block.hc_attn_down_inject, block.hc_attn_up = tiny_hc(model)
	block.hc_ffn_norm, block.hc_ffn_down_inject, block.hc_ffn_up = tiny_hc(model)
}

@(private)
tiny_init :: proc(model: ^Tiny_Qwen4) -> bool {
	model.cfg = Qwen4_Config {
		block_count             = 2,
		trunk_block_count       = 2,
		nextn_predict_layers    = 0,
		context_length          = TINY_SEQ,
		embedding_length        = TINY_W,
		head_count              = TINY_HEADS,
		head_count_kv           = TINY_KV_HEADS,
		key_length              = TINY_HEAD_DIM,
		value_length            = TINY_HEAD_DIM,
		rope_dim                = TINY_ROPE,
		rope_sections           = {1, 1, 0, 0},
		rope_freq_base          = 1.0e4,
		rms_epsilon             = 1.0e-5,
		expert_count            = TINY_EXPERTS,
		expert_used_count       = TINY_TOP_K,
		expert_ff_len           = TINY_FF,
		shared_ff_len           = TINY_FF,
		ssm_conv_kernel         = 4,
		ssm_state_size          = TINY_SSM_STATE,
		ssm_group_count         = TINY_HEADS,
		ssm_time_step_rank      = TINY_V_HEADS,
		ssm_inner_size          = TINY_INNER,
		hc_count                = TINY_STREAMS,
		hc_low_rank             = TINY_LOW_RANK,
		indexer_head_count      = TINY_INDEXER_HEADS,
		indexer_key_length      = TINY_INDEXER_HEAD_DIM,
		indexer_top_k           = 8,
		full_attention_interval = 2,
		vocab_size              = TINY_VOCAB,
	}
	recurrent, recurrent_err := make([]bool, model.cfg.block_count)
	ensure(recurrent_err == nil, "tiny Qwen4 cfg allocation failed")
	recurrent[0] = true
	ratios, ratios_err := make([]i32, model.cfg.block_count)
	ensure(ratios_err == nil, "tiny Qwen4 cfg allocation failed")
	ratios[1] = 4
	model.cfg.recurrent_layers = recurrent
	model.cfg.compress_ratios = ratios

	blocks, blocks_err := make([]Qwen4_Block_Weights, model.cfg.trunk_block_count)
	if blocks_err != nil {
		return false
	}
	model.weights.blocks = blocks
	model.weights.cfg = model.cfg
	model.weights.tensor_count = 0

	model.weights.token_embd = tiny_new(model, TINY_VOCAB, TINY_W, -0.2, 0.2)
	model.weights.output = tiny_new(model, TINY_VOCAB, TINY_W, -0.2, 0.2)
	model.weights.output_hc_norm = tiny_new(model, 1, TINY_HIDDEN, 0.5, 1.5)
	model.weights.output_hc_down = tiny_new(model, TINY_LOW_RANK, TINY_HIDDEN, -0.1, 0.1)
	model.weights.output_hc_up = tiny_new(model, TINY_HIDDEN, TINY_LOW_RANK, -0.1, 0.1)

	recurrent_block := &model.weights.blocks[0]
	recurrent_block.kind = .Recurrent
	tiny_common_block(model, recurrent_block)
	recurrent_block.attn_qkv_gate = tiny_new(model, 2*TINY_QK+2*TINY_VV, TINY_W, -0.1, 0.1)
	recurrent_block.ssm_a = tiny_new(model, 1, TINY_V_HEADS, -0.2, -0.05)
	recurrent_block.ssm_beta_alpha = tiny_new(model, 2*TINY_V_HEADS, TINY_W, -0.1, 0.1)
	recurrent_block.ssm_conv1d = tiny_new(model, TINY_CONV_CHANNELS, 4, -0.2, 0.2)
	recurrent_block.ssm_dt_bias = tiny_new(model, 1, TINY_V_HEADS, -0.1, 0.1)
	recurrent_block.ssm_norm = tiny_new(model, 1, TINY_SSM_STATE, 0.5, 1.5)
	recurrent_block.ssm_out = tiny_new(model, TINY_W, TINY_VV, -0.1, 0.1)

	full_block := &model.weights.blocks[1]
	full_block.kind = .Full_Attention
	tiny_common_block(model, full_block)
	full_block.attn_q = tiny_new(model, 2*TINY_HEADS*TINY_HEAD_DIM, TINY_W, -0.1, 0.1)
	full_block.attn_k = tiny_new(model, TINY_KV_HEADS*TINY_HEAD_DIM, TINY_W, -0.1, 0.1)
	full_block.attn_v = tiny_new(model, TINY_KV_HEADS*TINY_HEAD_DIM, TINY_W, -0.1, 0.1)
	full_block.attn_output = tiny_new(model, TINY_W, TINY_HEADS*TINY_HEAD_DIM, -0.1, 0.1)
	full_block.attn_q_norm = tiny_new(model, 1, TINY_HEAD_DIM, 0.5, 1.5)
	full_block.attn_k_norm = tiny_new(model, 1, TINY_HEAD_DIM, 0.5, 1.5)
	full_block.indexer_q_proj = tiny_new(model, TINY_INDEXER_DIM, TINY_W, -0.1, 0.1)
	full_block.indexer_q_norm = tiny_new(model, 1, TINY_INDEXER_HEAD_DIM, 0.5, 1.5)
	full_block.indexer_k_proj = tiny_new(model, TINY_INDEXER_HEAD_DIM, TINY_W, -0.1, 0.1)
	full_block.indexer_k_norm = tiny_new(model, 1, TINY_INDEXER_HEAD_DIM, 0.5, 1.5)
	return true
}

@(private)
tiny_destroy :: proc(model: ^Tiny_Qwen4) {
	for payload in model.payloads {
		delete(payload)
	}
	delete(model.payloads)
	for info in model.infos {
		free(info)
	}
	delete(model.infos)
	delete(model.weights.blocks)
	delete(model.cfg.recurrent_layers)
	delete(model.cfg.compress_ratios)
	model^ = {}
}

// --- helpers --------------------------------------------------------------

@(private)
qwen4_argmax :: proc(values: []f32) -> int {
	best := 0
	for value, index in values {
		if value > values[best] {
			best = index
		}
	}
	return best
}

@(private)
qwen4_cosine :: proc(a, b: []f32) -> f64 {
	dot, norm_a, norm_b: f64
	for value, index in a {
		other := f64(b[index])
		value_f64 := f64(value)
		dot += value_f64*other
		norm_a += value_f64*value_f64
		norm_b += other*other
	}
	if norm_a == 0 || norm_b == 0 {
		return 0
	}
	return dot/math.sqrt(norm_a*norm_b)
}

// Qwen4_Logit_Check is one logits-versus-reference comparison.
@(private)
Qwen4_Logit_Check :: struct {
	cosine:        f64,
	argmax:        int,
	want_argmax:   int,
	max_diff:      f32,
	top:           [5]f32,
	indices:       [5]int,
	reference_top: [5]f32,
}

@(private)
qwen4_insert_top :: proc(top: []f32, indices: []int, value: f32, index: int) {
	for slot in 0 ..< len(top) {
		if value <= top[slot] {
			continue
		}
		for shift := len(top)-1; shift > slot; shift -= 1 {
			top[shift] = top[shift-1]
			if indices != nil {
				indices[shift] = indices[shift-1]
			}
		}
		top[slot] = value
		if indices != nil {
			indices[slot] = index
		}
		return
	}
}

@(private)
qwen4_check_logits :: proc(got, want: []f32) -> Qwen4_Logit_Check {
	check: Qwen4_Logit_Check
	check.cosine = qwen4_cosine(got, want)
	check.argmax = qwen4_argmax(got)
	check.want_argmax = qwen4_argmax(want)
	for value, index in got {
		check.max_diff = max(check.max_diff, math.abs(value-want[index]))
	}
	for &value in check.top {
		value = -math.INF_F32
	}
	for &value in check.reference_top {
		value = -math.INF_F32
	}
	for value, index in got {
		qwen4_insert_top(check.top[:], check.indices[:], value, index)
	}
	for value, index in want {
		qwen4_insert_top(check.reference_top[:], nil, value, index)
	}
	return check
}

// --- fast synthetic tests -------------------------------------------------

@(test)
test_qwen4_cpu_prefill_internal_chunks :: proc(t: ^testing.T) {
	model: Tiny_Qwen4
	if !testing.expect(t, tiny_init(&model)) {
		return
	}
	defer tiny_destroy(&model)
	file, table, path, opened := ple_batch_setup(t, "ternshift-qwen4-cpu-prefill.gguf")
	if !opened {
		defer delete(path)
		return
	}
	defer ple_batch_teardown(file, path)
	layers := [1]i32{1}
	multipliers := [3]u64{5, 7, 11}
	offsets := [2]u64{0, 32}
	sizes := [2]u64{32, 32}
	model.weights.cfg.ple = Qwen4_Ple_Config{
		layers = layers[:], ngram_size = 3, heads_per_ngram = 1, conv_kernel = 2,
		eos_token_id = 5, image_token_id = 7, embedding_length = table.cols,
		layer_multipliers = multipliers[:], head_offsets = offsets[:], head_vocab_sizes = sizes[:],
	}
	model.weights.ple_table = table
	block := &model.weights.blocks[1]
	block.has_ple = true
	block.ple_key = tiny_new(&model, TINY_HIDDEN, 2*table.cols, -0.01, 0.01)
	block.ple_value = tiny_new(&model, TINY_W, 2*table.cols, -0.01, 0.01)
	block.ple_conv1d = tiny_new_expert(&model, TINY_HIDDEN, 2, TINY_HIDDEN, 1, -0.1, 0.1)
	block.ple_norm_key = tiny_new(&model, 1, TINY_HIDDEN, 0.5, 1.5)
	block.ple_norm_query = tiny_new(&model, 1, TINY_HIDDEN, 0.5, 1.5)
	block.ple_norm_conv = tiny_new(&model, 1, TINY_HIDDEN, 0.5, 1.5)
	state, err := qwen4_state_init(&model.weights, TINY_SEQ)
	if !testing.expect_value(t, err, Qwen4_Error.None) {
		return
	}
	defer qwen4_state_destroy(&state)
	scratch: cpu.Scratch
	if !testing.expect(t, cpu.scratch_init(&scratch, 2*table.cols) == nil) {
		return
	}
	defer cpu.scratch_destroy(&scratch)
	batch: Qwen4_Cpu_Prefill
	defer qwen4_cpu_prefill_destroy(&batch, state.allocator)
	if !testing.expect(t, qwen4_cpu_prefill_init(&batch, &state, nil, 3)) {
		return
	}
	testing.expect_value(t, len(batch.moe.bucket_partials), 0)

	tokens := []i32{1, 3, 2, 4, 7, 5, 2, 8}
	if !testing.expect(t, qwen4_cpu_prefill_run(&model.weights, &state, &batch, tokens, 0)) {
		return
	}
	testing.expect_value(t, state.pos, len(tokens))
	testing.expect_value(t, state.ple.history, [2]i32{2, 8})
	testing.expect_value(t, batch.routes.token_count, 2)
	layer := len(model.weights.blocks)-1
	for bucket in batch.routes.cpu_buckets {
		testing.expect(t, qwen4_moe_cpu_is_warm(&batch.moe, layer, int(bucket.expert_id)))
	}
	chunked, ok := qwen4_forward_token(&model.weights, &state, &scratch, nil, 6, len(tokens))
	if !testing.expect(t, ok) {
		return
	}
	expected := slice.clone(chunked)
	defer delete(expected)

	qwen4_state_reset(&state)
	for token, position in tokens {
		_, valid := qwen4_forward_token(&model.weights, &state, &scratch, nil, token, position, false)
		if !testing.expect(t, valid) {
			return
		}
	}
	serial, valid := qwen4_forward_token(&model.weights, &state, &scratch, nil, 6, len(tokens))
	testing.expect(t, valid && slice.equal(expected, serial))
}

// --- full 35B logit parity -------------------------------------------------
