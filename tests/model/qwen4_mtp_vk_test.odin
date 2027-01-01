package model

import "core:fmt"
import "core:math"
import "core:math/rand"
import "core:mem"
import "core:os"
import "core:slice"
import "core:testing"
import modeldir "../modeldir"
import "core:time"
import cpu "../cpu"
import gguf "../gguf"
import quant "../quant"
import tensor "../tensor"
import vk "../vk"

@(test)
test_qwen4_mtp_gpu_f32_experts :: proc(t: ^testing.T) {
	dims := Qwen4_Mtp_Vk_Dims{width = 2048, ff = 256, experts = 256}
	bank := qwen4_mtp_gpu_bank_layout(dims, {.F32, .F32, .F32}, 64, 32<<20)
	testing.expect_value(t, bank.count, 5)
	testing.expect_value(t, bank.bytes, u64(30<<20))
	mixed := qwen4_mtp_gpu_bank_layout(dims, {.F32, .Q4_K, .F32}, 1, 0)
	testing.expect_value(t, mixed.matrix_bytes, [3]u64{2<<20, 294_912, 2<<20})
	for projection in 0 ..< 3 {
		rows := dims.width if projection == 2 else dims.ff
		cols := dims.ff if projection == 2 else dims.width
		params, plan, ok := qwen4_mtp_gpu_project_plan(.F32, rows, cols, projection, 3, {512, 3, 1})
		testing.expect(t, ok)
		testing.expect_value(t, params.lanes_per_row_log2, u32(6))
		testing.expect_value(t, params.table_base, u32(projection*3))
		testing.expect_value(t, params.act_stride, u32(cols if projection == 2 else 0))
		testing.expect_value(t, params.out_stride, u32(rows))
		testing.expect_value(t, plan.groups, [3]u32{u32(rows/4), 3, 1})
	}
}

@(test)
test_qwen4_mtp_gpu_bank_and_heat :: proc(t: ^testing.T) {
	dims := Qwen4_Mtp_Vk_Dims{width = 2048, ff = 512, experts = 256}
	q4_bytes := u64(589_824)
	q5_bytes := u64(720_896)
	mixed := [3]tensor.DType{.Q4_K, .Q5_K, .Q4_K}
	stride := 2*q4_bytes + q5_bytes
	bank := qwen4_mtp_gpu_bank_layout(dims, mixed, 64, 32<<20)
	testing.expect_value(t, bank.count, int((32<<20)/stride))
	testing.expect_value(t, bank.matrix_bytes, [3]u64{q4_bytes, q5_bytes, q4_bytes})
	testing.expect_value(t, bank.stride, stride)
	testing.expect_value(t, bank.bytes, u64(bank.count)*stride)
	testing.expect_value(t, qwen4_mtp_gpu_bank_layout(dims, mixed, 64, stride-1).count, 0)
	testing.expect_value(t, qwen4_mtp_gpu_bank_layout(dims, {.Q4_K, .Q4_K, .Q4_K}, 64, 0).bytes, u64(108<<20))
	testing.expect_value(t, qwen4_mtp_gpu_bank_layout(dims, {.Q5_K, .Q5_K, .Q5_K}, 64, 0).bytes, u64(132<<20))
	formats := [3]tensor.DType{.IQ3_XXS, .Q8_0, .Q6_K}
	other := qwen4_mtp_gpu_bank_layout(dims, formats, 1, 0)
	testing.expect_value(t, other.count, 1)
	for dtype, index in formats {
		cols := dims.ff if index == 2 else dims.width
		rows := dims.width if index == 2 else dims.ff
		testing.expect_value(t, other.matrix_bytes[index], u64(qwen4_vk_hybrid_weight_row_bytes(dtype, cols))*u64(rows))
	}

	router := [?]f32{1, 1, 2, 2, 3, 3}
	view := Tensor_View{rows = 3, cols = 2, dtype = .F32, data = mem.slice_to_bytes(router[:])}
	row: [2]f32
	scores: [3]f32
	qwen4_mtp_gpu_rank(view, row[:], scores[:], nil)
	testing.expect(t, scores[2] > scores[1] && scores[1] > scores[0])
	qwen4_mtp_gpu_rank(view, row[:], scores[:], []f32{4, 0, 0})
	top, err := residency_profile_top_experts(scores[:], 1, 3, 2)
	if !testing.expect_value(t, err, Residency_Profile_Error.None) {
		return
	}
	defer delete(top)
	if testing.expect_value(t, len(top), 2) {
		testing.expect_value(t, top[0].expert, 0)
		testing.expect_value(t, top[1].expert, 2)
	}
}

// Real-model tests load the observed Qwen4 GGUF. Each one returns without
// failing when the file is absent, so the suite runs on machines without the
// model. Parity thresholds follow the MTP Vulkan contract.
// QWEN4_MTP_VK_TEST_MIN_COSINE is the GPU-vs-CPU parity floor. The CPU
// reference (`qwen4_mtp_forward_step`) quantizes activations to Q8_K inside
// `cpu.mat_vec`, while the GPU kernels run exact FP32 math, so the two agree
// to about 0.999, not to 1. The GPU path is itself exact against an
// f64-accumulated reference with exact dequantized weights, which the
// exactness test below holds to QWEN4_MTP_VK_TEST_EXACT_COSINE; the gap here
// is the CPU reference's activation quantization, not GPU error, and no Q8_K
// emulation is added to chase it. When that Q8_K gap crosses a near-tie at the
// 8th top-k router boundary (1/8 flipped experts while pre-MoE `mixed_ffn`
// still clears QWEN4_MTP_VK_TEST_MIN_COSINE), post-MoE cosine drops slightly;
// the flip floors below bound that case without loosening exact-route steps.
@(private)
QWEN4_MTP_VK_TEST_MIN_COSINE :: 0.9985

@(private)
QWEN4_MTP_VK_TEST_FLIP_LOGIT_COSINE :: 0.99

@(private)
QWEN4_MTP_VK_TEST_FLIP_H_COSINE :: 0.995

@(private)
QWEN4_MTP_VK_TEST_EXACT_COSINE :: 0.999999

@(private)
QWEN4_MTP_VK_TEST_SHORTLIST_TOLERANCE :: 1e-5

// The rewind replay repeats the same inputs into the same cache slots with
// the same kernels, so it is bit-identical and the tolerance is exactly zero.
@(private)
QWEN4_MTP_VK_TEST_ROTATE_TOLERANCE :: 0.0

@(private)
QWEN4_MTP_VK_TEST_STEPS :: 3

@(private)
QWEN4_MTP_VK_TEST_POOL_THREADS :: 8

@(private)
Qwen4_Mtp_Vk_Test_Model :: struct {
	file:  ^gguf.File,
	trunk: Qwen4_Weights,
	mtp:   Qwen4_Mtp_Weights,
	loaded: bool,
}

@(private)
qwen4_mtp_vk_test_open :: proc(t: ^testing.T, model: ^Qwen4_Mtp_Vk_Test_Model) -> bool {
	path := qwen4_mtp_vk_test_model_path()
	ngram := qwen4_mtp_vk_test_ngram_path()
	file: ^gguf.File
	open_err: gguf.Error
	if ngram == "" {
		file, open_err = gguf.open(path, .Auto)
	} else {
		file, open_err = gguf.open_split_with_companion(path, ngram, QWEN4_PLE_TABLE_NAME, .Auto)
	}
	if !testing.expectf(t, open_err == .None, "open %s: %v", path, open_err) {
		return false
	}
	model.file = file
	trunk, load_err := qwen4_weights_load(file, {mtp = .Skip})
	if !testing.expectf(t, load_err == .None, "load trunk weights: %s", qwen4_error_string(load_err)) {
		gguf.close(file)
		return false
	}
	model.trunk = trunk
	mtp, mtp_err := qwen4_mtp_weights_load(file, trunk.cfg)
	if !testing.expectf(t, mtp_err == .None, "load blk.40 MTP weights: %s", qwen4_error_string(mtp_err)) {
		qwen4_weights_destroy(&model.trunk)
		gguf.close(file)
		return false
	}
	model.mtp = mtp
	model.loaded = true
	return true
}

@(private)
qwen4_mtp_vk_test_close :: proc(model: ^Qwen4_Mtp_Vk_Test_Model) {
	if !model.loaded {
		return
	}
	qwen4_mtp_weights_destroy(&model.mtp)
	qwen4_weights_destroy(&model.trunk)
	gguf.close(model.file)
	model^ = {}
}

@(private)
qwen4_mtp_vk_test_model_path :: proc() -> string {
	path := os.get_env("TERNSHIFT_TEST_QWEN4_MTP_MODEL", context.temp_allocator)
	return path if path != "" else modeldir.path(.Qwen4)
}

@(private)
qwen4_mtp_vk_test_ngram_path :: proc() -> string {
	path := os.get_env("TERNSHIFT_TEST_QWEN4_MTP_NGRAM", context.temp_allocator)
	return path if path != "" else modeldir.path(.Qwen4_Ngram)
}

// Count of the command buffers that the queue owner of `ctx` submitted.
qwen4_mtp_vk_test_submissions :: proc(ctx: ^vk.Compute_Context) -> u64 {
	owner := ctx.submission_owner != nil ? ctx.submission_owner : ctx
	return owner.submission_log.submissions
}

@(private)
qwen4_mtp_vk_test_model_present :: proc(t: ^testing.T) -> bool {
	path := qwen4_mtp_vk_test_model_path()
	if !os.exists(path) {
		fmt.printfln("[qwen4-mtp-vk] skipped: model not found at %s", path)
		return false
	}
	ngram := qwen4_mtp_vk_test_ngram_path()
	if ngram != "" && !os.exists(ngram) {
		fmt.printfln("[qwen4-mtp-vk] skipped: ngram companion not found at %s", ngram)
		return false
	}
	return true
}

// qwen4_mtp_vk_test_inputs fills a deterministic trunk state in [-1, 1) and
// returns a pseudo-random seed for the next call. The values are not a trunk
// output, but they exercise the same arithmetic on every stream.
@(private)
qwen4_mtp_vk_test_inputs :: proc(values: []f32, seed: u32) -> u32 {
	state := seed
	for &value in values {
		state = state*1664525 + 1013904223
		value = f32(state>>8)/f32(1<<23) - 1
	}
	return state
}

@(private)
qwen4_mtp_vk_cosine :: proc(a, b: []f32) -> f64 {
	dot, norm_a, norm_b := f64(0), f64(0), f64(0)
	for index in 0 ..< len(a) {
		x := f64(a[index])
		y := f64(b[index])
		dot += x * y
		norm_a += x * x
		norm_b += y * y
	}
	if norm_a == 0 || norm_b == 0 {
		return 0
	}
	return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
}

@(private)
qwen4_mtp_vk_max_abs_diff :: proc(a, b: []f32) -> f64 {
	worst := f64(0)
	for index in 0 ..< len(a) {
		worst = max(worst, math.abs(f64(a[index]) - f64(b[index])))
	}
	return worst
}

@(private)
qwen4_mtp_vk_cache_bytes :: proc(state: ^Qwen4_Mtp_Vk_State) -> u64 {
	b := &state.bufs
	index_keys := b.index_keys.kind == .Device_Local ? b.index_keys.size : 0
	return b.k_cache.size + b.v_cache.size + index_keys + b.pool_keys.size + b.pool_scores.size + b.token_list.size
}

@(private)
qwen4_mtp_vk_vram_excluding_output :: proc(state: ^Qwen4_Mtp_Vk_State) -> u64 {
	total := state.vram_device_bytes
	if state.output_owned {
		total -= state.bufs.output.size
	}
	return total
}

// qwen4_mtp_vk_test_embedding fills `dst` with the trunk token embedding.
@(private)
qwen4_mtp_vk_test_embedding :: proc(model: ^Qwen4_Mtp_Vk_Test_Model, token: i32, dst: []f32) {
	cpu.embed_row(model.trunk.token_embd.data, model.trunk.token_embd.dtype, int(token), model.trunk.cfg.embedding_length, dst)
}

// qwen4_mtp_vk_test_state_init opens the real model and builds a GPU drafter.
// It returns false, after logging, when the drafter cannot be created.
@(private)
qwen4_mtp_vk_test_state_init :: proc(
	t: ^testing.T,
	model: ^Qwen4_Mtp_Vk_Test_Model,
	state: ^Qwen4_Mtp_Vk_State,
	pool: ^tensor.Thread_Pool,
	max_seq: int,
	options := Qwen4_Mtp_Vk_Options{},
) -> bool {
	err := qwen4_mtp_vk_init(state, &model.mtp, max_seq, pool, options)
	return testing.expectf(t, err == .None, "MTP Vulkan init: %s (vk=%v)", qwen4_mtp_vk_error_string(err), state.vk_error)
}

@(test)
qwen4_mtp_vk_q8_gpu_router :: proc(t: ^testing.T) {
	if !qwen4_mtp_vk_test_model_present(t) {
		return
	}
	model: Qwen4_Mtp_Vk_Test_Model
	if !qwen4_mtp_vk_test_open(t, &model) {
		return
	}
	defer qwen4_mtp_vk_test_close(&model)

	if model.mtp.block.nextn_eh_proj.dtype != .Q5_K {
		fmt.printfln("[qwen4-mtp-vk] skipped: legacy Q8_0 router requires the Q5_K drafter")
		return
	}
	gpu: Qwen4_Mtp_Vk_State
	if !qwen4_mtp_vk_test_state_init(t, &model, &gpu, nil, 4, {router_mode = .Q8_0_GPU}) {
		return
	}
	defer qwen4_mtp_vk_destroy(&gpu)
	testing.expect_value(t, len(gpu.router_quantized.blocks), 0)
	testing.expect_value(t, gpu.router_mode, Qwen4_Router_Mode.Q8_0_GPU)

	h_trunk := make([]f32, gpu.dims.hidden)
	defer delete(h_trunk)
	embedding := make([]f32, gpu.dims.width)
	defer delete(embedding)
	qwen4_mtp_vk_test_inputs(h_trunk, 7)
	qwen4_mtp_vk_test_embedding(&model, 1, embedding)
	_, step_err := qwen4_mtp_vk_forward_step(&gpu, nil, h_trunk, embedding)
	if !testing.expect_value(t, step_err, Qwen4_Mtp_Vk_Error.None) {
		return
	}
	sum: f32
	for expert, slot in gpu.route_ids[:gpu.dims.top_k_experts] {
		testing.expect(t, 0 <= expert && int(expert) < gpu.dims.experts)
		for previous in gpu.route_ids[:slot] {
			testing.expect(t, previous != expert)
		}
		sum += gpu.route_weights[slot]
	}
	testing.expect(t, math.abs(sum - 1) <= 1.0e-5)
}

@(private)
qwen4_mtp_vk_route_flips :: proc(a: []int, b: []i32) -> int {
	flips := 0
	for id in a {
		if !slice.contains(b, i32(id)) {
			flips += 1
		}
	}
	return flips
}

@(test)
qwen4_mtp_vk_full_vocab_parity :: proc(t: ^testing.T) {
	if !qwen4_mtp_vk_test_model_present(t) {
		return
	}
	model: Qwen4_Mtp_Vk_Test_Model
	if !qwen4_mtp_vk_test_open(t, &model) {
		return
	}
	defer qwen4_mtp_vk_test_close(&model)

	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, QWEN4_MTP_VK_TEST_POOL_THREADS); pool_err != tensor.Pool_Error.None {
		testing.expectf(t, false, "thread pool init: %v", pool_err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	max_seq := 8
	gpu: Qwen4_Mtp_Vk_State
	if !qwen4_mtp_vk_test_state_init(t, &model, &gpu, &pool, max_seq) {
		return
	}
	defer qwen4_mtp_vk_destroy(&gpu)

	cpu_state, cpu_err := qwen4_mtp_state_init(&model.mtp, max_seq)
	if !testing.expectf(t, cpu_err == .None, "CPU MTP state init: %s", qwen4_error_string(cpu_err)) {
		return
	}
	defer qwen4_mtp_state_destroy(&cpu_state)

	width := model.trunk.cfg.embedding_length
	hidden := model.trunk.cfg.hc_count * width
	scratch: cpu.Scratch
	if scratch_err := cpu.scratch_init(&scratch, hidden); scratch_err != nil {
		testing.expect(t, false, "CPU scratch init failed")
		return
	}
	defer cpu.scratch_destroy(&scratch)

	h_trunk := make([]f32, hidden)
	embedding := make([]f32, width)
	cpu_logits_copy := make([]f32, model.trunk.cfg.vocab_size)
	cpu_h_copy := make([]f32, hidden)
	defer delete(h_trunk)
	defer delete(embedding)
	defer delete(cpu_logits_copy)
	defer delete(cpu_h_copy)

	qwen4_mtp_vk_test_inputs(h_trunk, 7)
	token := i32(1)
	top_k := gpu.dims.top_k_experts
	for step in 0 ..< QWEN4_MTP_VK_TEST_STEPS {
		qwen4_mtp_vk_test_embedding(&model, token, embedding)
		cpu_result, valid := qwen4_mtp_forward_step(&model.mtp, &cpu_state, &scratch, &pool, h_trunk, embedding)
		if !testing.expect(t, valid) {
			return
		}
		copy(cpu_logits_copy, cpu_result.logits)
		copy(cpu_h_copy, cpu_result.h_nextn)
		cpu_token := cpu_result.draft_token

		gpu_result, gpu_err := qwen4_mtp_vk_forward_step(&gpu, &pool, h_trunk, embedding)
		if !testing.expectf(t, gpu_err == .None, "step %d: GPU forward failed: %s", step, qwen4_mtp_vk_error_string(gpu_err)) {
			return
		}
		mixed_cos := qwen4_mtp_vk_cosine(cpu_state.inner.scratch.mixed[:width], qwen4_mtp_vk_host_mixed(&gpu))
		logit_cos := qwen4_mtp_vk_cosine(cpu_logits_copy, gpu_result.logits)
		h_cos := qwen4_mtp_vk_cosine(cpu_h_copy, gpu_result.h_nextn)
		flips := qwen4_mtp_vk_route_flips(cpu_state.inner.scratch.experts[:top_k], gpu.route_ids[:top_k])
		fmt.printf(
			"[qwen4-mtp-vk] parity step=%d mixed_cos=%.8f logit_cos=%.8f h_nextn_cos=%.8f route_flips=%d/%d logit_max_abs=%.3e cpu_token=%d gpu_token=%d\n",
			step,
			mixed_cos,
			logit_cos,
			h_cos,
			flips,
			top_k,
			qwen4_mtp_vk_max_abs_diff(cpu_logits_copy, gpu_result.logits),
			cpu_token,
			gpu_result.draft_token,
		)
		testing.expectf(t, mixed_cos >= QWEN4_MTP_VK_TEST_MIN_COSINE, "step %d: mixed_ffn cosine %.8f below %.4f", step, mixed_cos, QWEN4_MTP_VK_TEST_MIN_COSINE)
		testing.expectf(t, flips <= 1, "step %d: routed expert flips %d/%d exceeds 1", step, flips, top_k)
		min_logit_cos := QWEN4_MTP_VK_TEST_MIN_COSINE if flips == 0 else QWEN4_MTP_VK_TEST_FLIP_LOGIT_COSINE
		min_h_cos := QWEN4_MTP_VK_TEST_MIN_COSINE if flips == 0 else QWEN4_MTP_VK_TEST_FLIP_H_COSINE
		testing.expectf(t, logit_cos >= min_logit_cos, "step %d: logit cosine %.8f below %.4f (flips=%d)", step, logit_cos, min_logit_cos, flips)
		testing.expectf(t, h_cos >= min_h_cos, "step %d: h_nextn cosine %.8f below %.4f (flips=%d)", step, h_cos, min_h_cos, flips)
		// A flipped expert can change the top token.
		if flips == 0 {
			testing.expectf(t, cpu_token == gpu_result.draft_token, "step %d: argmax CPU %d vs GPU %d", step, cpu_token, gpu_result.draft_token)
		}
		// The GPU argmax from the mapped partials must equal the host scan of the same logits.
		host_index := qwen4_mtp_vk_argmax(gpu_result.logits)
		testing.expectf(t, gpu_result.argmax_index == host_index, "step %d: GPU argmax index %d vs host scan %d", step, gpu_result.argmax_index, host_index)
		testing.expectf(t, int(gpu_result.draft_token) == host_index, "step %d: GPU draft token %d vs host scan %d", step, gpu_result.draft_token, host_index)
		testing.expectf(t, gpu_result.argmax_value == gpu_result.logits[host_index], "step %d: GPU argmax value %.8f vs logit %.8f", step, gpu_result.argmax_value, gpu_result.logits[host_index])

		copy(h_trunk, cpu_h_copy)
		token = cpu_token
	}
}

// qwen4_mtp_vk_f64_exactness pins the GPU math itself, independent of the CPU
// reference and its Q8_K activation quantization: one step at position 0 is
// recomputed in f64 with exact dequantized weights and must agree with the
// GPU logits and residual to QWEN4_MTP_VK_TEST_EXACT_COSINE. At position 0 the
// attention softmax has a single cell, so the context is V gated by
// sigmoid(gate) and the indexer cannot affect the result. The routed experts
// are the one part of the step that does not run on the GPU: they stream on
// the host through the same Q8_K-quantizing `cpu.mat_vec` kernels as the CPU
// reference, by design, so the reference conditions on the GPU run's own host
// partial and pins everything the GPU computes (nextn fusion, the three HC
// pre-mixes, QSA attention, the shared expert, the combine, and both heads).
// The parity test above cross-checks the routed path end to end.
@(test)
qwen4_mtp_vk_f64_exactness :: proc(t: ^testing.T) {
	if !qwen4_mtp_vk_test_model_present(t) {
		return
	}
	model: Qwen4_Mtp_Vk_Test_Model
	if !qwen4_mtp_vk_test_open(t, &model) {
		return
	}
	defer qwen4_mtp_vk_test_close(&model)

	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, QWEN4_MTP_VK_TEST_POOL_THREADS); pool_err != tensor.Pool_Error.None {
		testing.expectf(t, false, "thread pool init: %v", pool_err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	gpu: Qwen4_Mtp_Vk_State
	if !qwen4_mtp_vk_test_state_init(t, &model, &gpu, &pool, 4) {
		return
	}
	defer qwen4_mtp_vk_destroy(&gpu)

	width := model.trunk.cfg.embedding_length
	hidden := model.trunk.cfg.hc_count * width
	vocab := model.trunk.cfg.vocab_size
	h_trunk := make([]f32, hidden)
	embedding := make([]f32, width)
	defer delete(h_trunk)
	defer delete(embedding)
	qwen4_mtp_vk_test_inputs(h_trunk, 7)
	qwen4_mtp_vk_test_embedding(&model, 1, embedding)

	result, err := qwen4_mtp_vk_forward_step(&gpu, &pool, h_trunk, embedding)
	if !testing.expectf(t, err == .None, "exactness step: %s", qwen4_mtp_vk_error_string(err)) {
		return
	}
	gpu_logits := make([]f32, vocab)
	gpu_h := make([]f32, hidden)
	defer delete(gpu_logits)
	defer delete(gpu_h)
	copy(gpu_logits, result.logits)
	copy(gpu_h, result.h_nextn)
	cpu_partial := make([]f32, width)
	defer delete(cpu_partial)
	copy(cpu_partial, mtp_host_f32(gpu.bufs.cpu_partial, width))

	ref_logits, ref_h := qwen4_mtp_vk_ref_step_pos0(&model, h_trunk, embedding, cpu_partial)
	defer delete(ref_logits)
	defer delete(ref_h)
	logit_cos := qwen4_mtp_vk_cosine(ref_logits, gpu_logits)
	h_cos := qwen4_mtp_vk_cosine(ref_h, gpu_h)
	fmt.printf("[qwen4-mtp-vk] f64 exactness logit_cos=%.8f h_nextn_cos=%.8f\n", logit_cos, h_cos)
	testing.expectf(t, logit_cos >= QWEN4_MTP_VK_TEST_EXACT_COSINE, "GPU logits vs f64 reference cosine %.8f below %.6f", logit_cos, QWEN4_MTP_VK_TEST_EXACT_COSINE)
	testing.expectf(t, h_cos >= QWEN4_MTP_VK_TEST_EXACT_COSINE, "GPU h_nextn vs f64 reference cosine %.8f below %.6f", h_cos, QWEN4_MTP_VK_TEST_EXACT_COSINE)
}

@(private)
mtp_ref_sigmoid :: proc(x: f64) -> f64 {
	return 1.0 / (1.0 + math.exp(-x))
}

@(private)
mtp_ref_silu :: proc(x: f64) -> f64 {
	return x * mtp_ref_sigmoid(x)
}

@(private)
mtp_ref_f32 :: proc(view: Tensor_View) -> []f32 {
	values, _ := tensor_view_f32(view)
	return values
}

// mtp_ref_dot_q5k dequantizes one Q5_K row in f64 (the f16 scales and the
// integer codes are exact in f64, so every weight is exact) and dots it with
// `x`, mirroring `quant.dequantize_q5_k` term for term.
@(private)
mtp_ref_dot_q5k :: proc(row: []u8, x: []f64) -> f64 {
	sum := f64(0)
	for block_index := 0; block_index*size_of(quant.Block_Q5_K) < len(row); block_index += 1 {
		base := block_index*size_of(quant.Block_Q5_K)
		elem_base := block_index*quant.QK_K
		block := (^quant.Block_Q5_K)(raw_data(row[base:]))
		d := f64(quant.f16_to_f32(block.d))
		dmin := f64(quant.f16_to_f32(block.dmin))
		for chunk in 0 ..< 4 {
			scale0, min0 := quant.get_scale_min_k4(chunk*2, block.scales)
			scale1, min1 := quant.get_scale_min_k4(chunk*2+1, block.scales)
			qbase := chunk*32
			ybase := chunk*64
			high0 := u8(1) << u8(2*chunk)
			high1 := u8(2) << u8(2*chunk)
			for i in 0 ..< 32 {
				q := block.qs[qbase+i]
				high := block.qh[i]
				q0 := i32(q&0x0f)
				q1 := i32(q>>4)
				if high&high0 != 0 {
					q0 += 16
				}
				if high&high1 != 0 {
					q1 += 16
				}
				sum += (d*f64(scale0)*f64(q0) - dmin*f64(min0)) * x[elem_base+ybase+i]
				sum += (d*f64(scale1)*f64(q1) - dmin*f64(min1)) * x[elem_base+ybase+i+32]
			}
		}
	}
	return sum
}

// mtp_ref_dot_q6k is the Q6_K counterpart of mtp_ref_dot_q5k.
@(private)
mtp_ref_dot_q6k :: proc(row: []u8, x: []f64) -> f64 {
	sum := f64(0)
	for block_index := 0; block_index*size_of(quant.Block_Q6_K) < len(row); block_index += 1 {
		base := block_index*size_of(quant.Block_Q6_K)
		elem_base := block_index*quant.QK_K
		block := (^quant.Block_Q6_K)(raw_data(row[base:]))
		d := f64(quant.f16_to_f32(block.d))
		for half in 0 ..< 2 {
			qlbase := half*64
			qhbase := half*32
			scbase := half*8
			ybase := half*128
			for l in 0 ..< 32 {
				is := l/16
				ql0 := block.ql[qlbase+l]
				ql1 := block.ql[qlbase+l+32]
				qh := block.qh[qhbase+l]
				q1 := i32((ql0&0x0f)|((qh&0x03)<<4)) - 32
				q2 := i32((ql1&0x0f)|(((qh>>2)&0x03)<<4)) - 32
				q3 := i32((ql0>>4)|(((qh>>4)&0x03)<<4)) - 32
				q4 := i32((ql1>>4)|(((qh>>6)&0x03)<<4)) - 32
				sum += d*f64(block.scales[scbase+is])*f64(q1) * x[elem_base+ybase+l]
				sum += d*f64(block.scales[scbase+is+2])*f64(q2) * x[elem_base+ybase+l+32]
				sum += d*f64(block.scales[scbase+is+4])*f64(q3) * x[elem_base+ybase+l+64]
				sum += d*f64(block.scales[scbase+is+6])*f64(q4) * x[elem_base+ybase+l+96]
			}
		}
	}
	return sum
}

// mtp_ref_gemv writes `rows` f64 dot products of the Q5_K or Q6_K weight rows
// starting at `row_start` against `x` into `dst`.
@(private)
mtp_ref_gemv :: proc(dst: []f64, bytes: []u8, dtype: tensor.DType, row_start, rows, cols: int, x: []f64) {
	row_bytes := tensor.dtype_byte_size(dtype, cols)
	for r in 0 ..< rows {
		row := bytes[(row_start+r)*row_bytes:][:row_bytes]
		#partial switch dtype {
		case .Q6_K:
			dst[r] = mtp_ref_dot_q6k(row, x)
		case .Q5_K:
			dst[r] = mtp_ref_dot_q5k(row, x)
		case .Q4_K:
			dst[r] = 0
			for block, block_index in mem.slice_data_cast([]quant.Block_Q4_K, row) {
				for weight, channel in quant.dequantize_q4_k(block) {
					dst[r] += f64(weight)*x[block_index*quant.QK_K+channel]
				}
			}
		case:
			unreachable()
		}
	}
}

@(private)
mtp_ref_rms_norm :: proc(dst, src: []f64, weight: []f32, eps: f64) {
	squares := f64(0)
	for value in src {
		squares += value*value
	}
	inv_rms := 1.0 / math.sqrt(squares/f64(len(src)) + eps)
	for value, index in src {
		dst[index] = value * inv_rms * f64(weight[index])
	}
}

// mtp_ref_hc_mix mirrors `cpu.qwen4_hc_mix` in f64: per-stream RMSNorm, the
// down projection divided by `streams` with SwiGLU on the low-rank part, the
// up gate, and the sigmoid stream mix. A nil `inject` (the head mixer) writes
// no injection logits.
@(private)
mtp_ref_hc_mix :: proc(mixed, inject, res: []f64, norm: []f32, down, up: Tensor_View, width, streams, low_rank: int, eps: f64) {
	flat := streams*width
	normed := make([]f64, flat)
	defer delete(normed)
	for stream in 0 ..< streams {
		mtp_ref_rms_norm(normed[stream*width:][:width], res[stream*width:][:width], norm[stream*width:][:width], eps)
	}
	proj := make([]f64, down.rows)
	defer delete(proj)
	mtp_ref_gemv(proj, down.data, down.dtype, 0, down.rows, flat, normed)
	for index in 0 ..< down.rows {
		proj[index] /= f64(streams)
	}
	for index in 0 ..< low_rank {
		proj[index] = mtp_ref_silu(proj[index])
	}
	if len(inject) > 0 {
		for stream in 0 ..< streams {
			inject[stream] = proj[low_rank+stream]
		}
	}
	gate := make([]f64, flat)
	defer delete(gate)
	mtp_ref_gemv(gate, up.data, up.dtype, 0, flat, low_rank, proj)
	for channel in 0 ..< width {
		acc := f64(0)
		for stream in 0 ..< streams {
			index := stream*width + channel
			acc += normed[index] * mtp_ref_sigmoid(gate[index])
		}
		mixed[channel] = acc / f64(streams)
	}
}

@(private)
mtp_ref_inject :: proc(res, out, inject: []f64, streams, width: int) {
	for stream in 0 ..< streams {
		weight := 2.0 * mtp_ref_sigmoid(inject[stream])
		base := stream*width
		for channel in 0 ..< width {
			res[base+channel] += out[channel] * weight
		}
	}
}

// qwen4_mtp_vk_ref_step_pos0 recomputes one position-0 draft step of blk.40
// end to end in f64 and returns the logits and residual as f32 for comparison.
// `cpu_partial` is the routed-expert sum the host kernels produced for this
// step: those kernels quantize activations to Q8_K by design (see the
// exactness test), so their output is taken as given and every GPU-computed
// stage around it is recomputed exactly.
@(private)
qwen4_mtp_vk_ref_step_pos0 :: proc(
	model: ^Qwen4_Mtp_Vk_Test_Model,
	h_trunk, embedding: []f32,
	cpu_partial: []f32,
) -> (logits, h: []f32) {
	cfg := model.mtp.cfg
	block := &model.mtp.block
	width := cfg.embedding_length
	streams := cfg.hc_count
	hidden := streams*width
	low_rank := cfg.hc_low_rank
	eps := f64(cfg.rms_epsilon)
	shared_ff := cfg.shared_ff_len
	head_dim := cfg.key_length
	n_heads := cfg.head_count
	n_kv := cfg.head_count_kv

	h64 := make([]f64, hidden)
	defer delete(h64)
	for value, index in h_trunk {
		h64[index] = f64(value)
	}
	e64 := make([]f64, width)
	defer delete(e64)
	for value, index in embedding {
		e64[index] = f64(value)
	}

	res := make([]f64, hidden)
	defer delete(res)
	h_normed := make([]f64, hidden)
	defer delete(h_normed)
	joined := make([]f64, 2*width)
	defer delete(joined)
	mtp_ref_rms_norm(joined[:width], e64, mtp_ref_f32(block.nextn_enorm), eps)
	mtp_ref_rms_norm(h_normed, h64, mtp_ref_f32(block.nextn_hnorm), eps)
	for stream in 0 ..< streams {
		copy(joined[width:], h_normed[stream*width:][:width])
		mtp_ref_gemv(res[stream*width:][:width], block.nextn_eh_proj.data, block.nextn_eh_proj.dtype, 0, width, 2*width, joined)
	}

	mixed := make([]f64, width)
	defer delete(mixed)
	inject := make([]f64, streams)
	defer delete(inject)
	mtp_ref_hc_mix(mixed, inject, res, mtp_ref_f32(block.hc_attn_norm), block.hc_attn_down_inject, block.hc_attn_up, width, streams, low_rank, eps)

	// Position 0 attention: one cell, so the context of each head is its kv
	// head's V row gated by sigmoid(gate), whatever Q and the indexer do.
	gate := make([]f64, n_heads*head_dim)
	defer delete(gate)
	for head in 0 ..< n_heads {
		mtp_ref_gemv(gate[head*head_dim:][:head_dim], block.attn_q.data, block.attn_q.dtype, head*2*head_dim+head_dim, head_dim, width, mixed)
	}
	v := make([]f64, n_kv*head_dim)
	defer delete(v)
	mtp_ref_gemv(v, block.attn_v.data, block.attn_v.dtype, 0, n_kv*head_dim, width, mixed)
	ctx := make([]f64, n_heads*head_dim)
	defer delete(ctx)
	for head in 0 ..< n_heads {
		kv_head := head*n_kv/n_heads
		for channel in 0 ..< head_dim {
			ctx[head*head_dim+channel] = v[kv_head*head_dim+channel] * mtp_ref_sigmoid(gate[head*head_dim+channel])
		}
	}
	attn_layer := make([]f64, width)
	defer delete(attn_layer)
	mtp_ref_gemv(attn_layer, block.attn_output.data, block.attn_output.dtype, 0, width, n_heads*head_dim, ctx)
	mtp_ref_inject(res, attn_layer, inject, streams, width)

	mtp_ref_hc_mix(mixed, inject, res, mtp_ref_f32(block.hc_ffn_norm), block.hc_ffn_down_inject, block.hc_ffn_up, width, streams, low_rank, eps)

	ffn_layer := make([]f64, width)
	defer delete(ffn_layer)
	for channel in 0 ..< width {
		ffn_layer[channel] = f64(cpu_partial[channel])
	}
	shared_gate := make([]f64, shared_ff)
	defer delete(shared_gate)
	shared_up := make([]f64, shared_ff)
	defer delete(shared_up)
	shared_act := make([]f64, shared_ff)
	defer delete(shared_act)
	shared_out := make([]f64, width)
	defer delete(shared_out)
	mtp_ref_gemv(shared_gate, block.ffn_gate_shexp.data, block.ffn_gate_shexp.dtype, 0, shared_ff, width, mixed)
	mtp_ref_gemv(shared_up, block.ffn_up_shexp.data, block.ffn_up_shexp.dtype, 0, shared_ff, width, mixed)
	for index in 0 ..< shared_ff {
		shared_act[index] = mtp_ref_silu(shared_gate[index]) * shared_up[index]
	}
	mtp_ref_gemv(shared_out, block.ffn_down_shexp.data, block.ffn_down_shexp.dtype, 0, width, shared_ff, shared_act)
	gate_weight := mtp_ref_f32(block.ffn_gate_inp_shexp)
	gate_dot := f64(0)
	for index in 0 ..< width {
		gate_dot += f64(gate_weight[index]) * mixed[index]
	}
	shared_scale := mtp_ref_sigmoid(gate_dot)
	for channel in 0 ..< width {
		ffn_layer[channel] += shared_scale * shared_out[channel]
	}
	mtp_ref_inject(res, ffn_layer, inject, streams, width)

	head_vec := make([]f64, width)
	defer delete(head_vec)
	mtp_ref_hc_mix(head_vec, nil, res, mtp_ref_f32(block.nextn_hc_head_norm), block.nextn_hc_head_down, block.nextn_hc_head_up, width, streams, low_rank, eps)

	logits64 := make([]f64, cfg.vocab_size)
	defer delete(logits64)
	mtp_ref_gemv(logits64, model.mtp.output.data, model.mtp.output.dtype, 0, cfg.vocab_size, width, head_vec)

	logits = make([]f32, cfg.vocab_size)
	h = make([]f32, hidden)
	for value, index in logits64 {
		logits[index] = f32(value)
	}
	for value, index in res {
		h[index] = f32(value)
	}
	return logits, h
}

@(test)
qwen4_mtp_vk_shortlist_parity :: proc(t: ^testing.T) {
	if !qwen4_mtp_vk_test_model_present(t) {
		return
	}
	model: Qwen4_Mtp_Vk_Test_Model
	if !qwen4_mtp_vk_test_open(t, &model) {
		return
	}
	defer qwen4_mtp_vk_test_close(&model)

	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, QWEN4_MTP_VK_TEST_POOL_THREADS); pool_err != tensor.Pool_Error.None {
		testing.expectf(t, false, "thread pool init: %v", pool_err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	gpu: Qwen4_Mtp_Vk_State
	if !qwen4_mtp_vk_test_state_init(t, &model, &gpu, &pool, 4) {
		return
	}
	defer qwen4_mtp_vk_destroy(&gpu)

	width := model.trunk.cfg.embedding_length
	hidden := model.trunk.cfg.hc_count * width
	vocab := model.trunk.cfg.vocab_size
	h_trunk := make([]f32, hidden)
	embedding := make([]f32, width)
	full_logits := make([]f32, vocab)
	defer delete(h_trunk)
	defer delete(embedding)
	defer delete(full_logits)
	qwen4_mtp_vk_test_inputs(h_trunk, 11)
	qwen4_mtp_vk_test_embedding(&model, 42, embedding)

	full, full_err := qwen4_mtp_vk_forward_step(&gpu, &pool, h_trunk, embedding)
	if !testing.expectf(t, full_err == .None, "full-vocab step: %s", qwen4_mtp_vk_error_string(full_err)) {
		return
	}
	copy(full_logits, full.logits)
	target := int(full.draft_token)
	testing.expect(t, target >= 0 && target < vocab, "full-vocab argmax must be in the vocabulary")

	// The shortlist holds the full argmax first, then a fixed base of other ids.
	// Restoring pos 0 makes the second step see the same cache state as the first.
	shortlist := make([]u32, 64)
	defer delete(shortlist)
	recent := [1]i32{i32(target)}
	count := qwen4_mtp_vk_build_shortlist(shortlist, recent[:], vocab)
	testing.expect_value(t, count, len(shortlist))
	testing.expect(t, qwen4_mtp_vk_rewind(&gpu, 0), "rewind to the first position must succeed")
	short, short_err := qwen4_mtp_vk_forward_step(&gpu, &pool, h_trunk, embedding, shortlist[:count])
	if !testing.expectf(t, short_err == .None, "shortlist step: %s", qwen4_mtp_vk_error_string(short_err)) {
		return
	}
	testing.expect_value(t, int(short.draft_token), target)
	// The shortlist puts the full-vocab argmax first, so the GPU argmax index
	// is 0 and the host must map it through shortlist_ids to the token.
	testing.expect_value(t, short.argmax_index, 0)
	testing.expect_value(t, short.argmax_value, short.logits[0])
	testing.expect_value(t, len(short.logits), count)
	diff := math.abs(f64(short.logits[0]) - f64(full_logits[target]))
	fmt.printf("[qwen4-mtp-vk] shortlist argmax=%d full_logit=%.8f shortlist_logit=%.8f abs_diff=%.3e\n", target, full_logits[target], short.logits[0], diff)
	testing.expectf(t, diff <= QWEN4_MTP_VK_TEST_SHORTLIST_TOLERANCE, "shortlist logit differs by %.3e", diff)
}

// qwen4_mtp_vk_gpu_argmax_matches_host pins the GPU argmax path end to end: for
// the same fixed inputs at every step, the full-vocabulary head and both
// shortlist sizes must return the host-scan argmax whether the caller
// requests the logits copy or takes the fast nil-output path, and the fast
// path must return no output slices. Each mode is rewound to the step's start
// so all modes see identical inputs and cache state.
@(test)
qwen4_mtp_vk_gpu_argmax_matches_host :: proc(t: ^testing.T) {
	if !qwen4_mtp_vk_test_model_present(t) {
		return
	}
	model: Qwen4_Mtp_Vk_Test_Model
	if !qwen4_mtp_vk_test_open(t, &model) {
		return
	}
	defer qwen4_mtp_vk_test_close(&model)

	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, QWEN4_MTP_VK_TEST_POOL_THREADS); pool_err != tensor.Pool_Error.None {
		testing.expectf(t, false, "thread pool init: %v", pool_err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	gpu: Qwen4_Mtp_Vk_State
	if !qwen4_mtp_vk_test_state_init(t, &model, &gpu, &pool, 8) {
		return
	}
	defer qwen4_mtp_vk_destroy(&gpu)

	width := model.trunk.cfg.embedding_length
	hidden := model.trunk.cfg.hc_count * width
	vocab := model.trunk.cfg.vocab_size
	h_trunk := make([]f32, hidden)
	embedding := make([]f32, width)
	logits_out := make([]f32, vocab)
	h_out := make([]f32, hidden)
	next_h := make([]f32, hidden)
	defer delete(h_trunk)
	defer delete(embedding)
	defer delete(logits_out)
	defer delete(h_out)
	defer delete(next_h)

	shortlist_32k := make([]u32, 32768)
	shortlist_16k := make([]u32, 16384)
	defer delete(shortlist_32k)
	defer delete(shortlist_16k)
	n32 := qwen4_mtp_vk_build_shortlist(shortlist_32k, nil, vocab)
	n16 := qwen4_mtp_vk_build_shortlist(shortlist_16k, nil, vocab)

	qwen4_mtp_vk_test_inputs(h_trunk, 7)
	drafts_before := qwen4_mtp_vk_test_submissions(&gpu.ctx)
	token := i32(1)
	for step in 0 ..< QWEN4_MTP_VK_TEST_STEPS {
		qwen4_mtp_vk_test_embedding(&model, token, embedding)
		start_pos := gpu.pos
		next_token: i32
		modes := [3]struct {
			name:      string,
			shortlist: []u32,
			count:     int,
		}{
			{"full-248K", nil, vocab},
			{"shortlist-32K", shortlist_32k[:n32], n32},
			{"shortlist-16K", shortlist_16k[:n16], n16},
		}
		for mode, mode_index in modes {
			testing.expect(t, qwen4_mtp_vk_rewind(&gpu, start_pos), "rewind to step start must succeed")
			got, err := qwen4_mtp_vk_step(&gpu, &pool, h_trunk, embedding, logits_out = logits_out[:mode.count], h_nextn_out = h_out, shortlist_ids = mode.shortlist)
			if !testing.expectf(t, err == .None, "step %d %s: %s", step, mode.name, qwen4_mtp_vk_error_string(err)) {
				return
			}
			host_index := qwen4_mtp_vk_argmax(logits_out[:mode.count])
			want_token := i32(host_index)
			if mode.shortlist != nil {
				want_token = i32(mode.shortlist[host_index])
			}
			testing.expectf(t, got.argmax_index == host_index, "step %d %s: GPU argmax index %d vs host scan %d", step, mode.name, got.argmax_index, host_index)
			testing.expectf(t, got.draft_token == want_token, "step %d %s: draft token %d, want %d", step, mode.name, got.draft_token, want_token)
			testing.expectf(t, got.argmax_value == logits_out[host_index], "step %d %s: GPU argmax value %.8f vs logit %.8f", step, mode.name, got.argmax_value, logits_out[host_index])
			testing.expectf(t, len(got.logits) == mode.count && len(got.h_nextn) == hidden, "step %d %s: requested outputs not returned", step, mode.name)
			fmt.printf("[qwen4-mtp-vk] gpu-argmax step=%d mode=%s gpu_index=%d host_index=%d draft=%d value=%.4f\n", step, mode.name, got.argmax_index, host_index, got.draft_token, got.argmax_value)
			if mode_index == 0 {
				copy(next_h, h_out)
				next_token = want_token
			}

			// The fast path requests no outputs: it must agree exactly and
			// return nil slices, without the host reading logits or h_nextn.
			testing.expect(t, qwen4_mtp_vk_rewind(&gpu, start_pos), "rewind before fast path must succeed")
			fast, fast_err := qwen4_mtp_vk_step(&gpu, &pool, h_trunk, embedding, shortlist_ids = mode.shortlist)
			if !testing.expectf(t, fast_err == .None, "step %d %s fast: %s", step, mode.name, qwen4_mtp_vk_error_string(fast_err)) {
				return
			}
			testing.expectf(t, fast.argmax_index == got.argmax_index && fast.draft_token == got.draft_token && fast.argmax_value == got.argmax_value, "step %d %s: fast argmax (%d, %d) vs requested (%d, %d)", step, mode.name, fast.argmax_index, fast.draft_token, got.argmax_index, got.draft_token)
			testing.expectf(t, fast.logits == nil && fast.h_nextn == nil, "step %d %s: fast path returned unrequested outputs", step, mode.name)
		}
		copy(h_trunk, next_h)
		token = next_token
	}

	// Three modes for each step, two drafts for each mode (requested and fast).
	testing.expect_value(t, qwen4_mtp_vk_test_submissions(&gpu.ctx)-drafts_before, u64(2*3*2*QWEN4_MTP_VK_TEST_STEPS))

	// Wrong-sized output slices are rejected before any submission runs.
	bad := make([]f32, 3)
	defer delete(bad)
	pos_before := gpu.pos
	submissions_before := qwen4_mtp_vk_test_submissions(&gpu.ctx)
	_, bad_err := qwen4_mtp_vk_step(&gpu, &pool, h_trunk, embedding, logits_out = bad)
	testing.expect_value(t, bad_err, Qwen4_Mtp_Vk_Error.Invalid_Argument)
	_, bad_h_err := qwen4_mtp_vk_step(&gpu, &pool, h_trunk, embedding, h_nextn_out = bad)
	testing.expect_value(t, bad_h_err, Qwen4_Mtp_Vk_Error.Invalid_Argument)
	testing.expect_value(t, gpu.pos, pos_before)
	testing.expect_value(t, qwen4_mtp_vk_test_submissions(&gpu.ctx), submissions_before)
}

@(test)
qwen4_mtp_vk_rewind_determinism :: proc(t: ^testing.T) {
	if !qwen4_mtp_vk_test_model_present(t) {
		return
	}
	model: Qwen4_Mtp_Vk_Test_Model
	if !qwen4_mtp_vk_test_open(t, &model) {
		return
	}
	defer qwen4_mtp_vk_test_close(&model)

	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, QWEN4_MTP_VK_TEST_POOL_THREADS); pool_err != tensor.Pool_Error.None {
		testing.expectf(t, false, "thread pool init: %v", pool_err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	gpu: Qwen4_Mtp_Vk_State
	if !qwen4_mtp_vk_test_state_init(t, &model, &gpu, &pool, 8) {
		return
	}
	defer qwen4_mtp_vk_destroy(&gpu)

	width := model.trunk.cfg.embedding_length
	hidden := model.trunk.cfg.hc_count * width
	vocab := model.trunk.cfg.vocab_size
	inputs := make([][]f32, 3)
	embeddings := make([][]f32, 3)
	defer {
		for values in inputs {
			delete(values)
		}
		delete(inputs)
		for values in embeddings {
			delete(values)
		}
		delete(embeddings)
	}
	tokens := [3]i32{3, 19, 77}
	for step in 0 ..< 3 {
		inputs[step] = make([]f32, hidden)
		embeddings[step] = make([]f32, width)
		qwen4_mtp_vk_test_inputs(inputs[step], u32(100+step))
		qwen4_mtp_vk_test_embedding(&model, tokens[step], embeddings[step])
	}

	first := make([]f32, vocab)
	first_h := make([]f32, hidden)
	defer delete(first)
	defer delete(first_h)
	for step in 0 ..< 3 {
		result, err := qwen4_mtp_vk_forward_step(&gpu, &pool, inputs[step], embeddings[step])
		if !testing.expectf(t, err == .None, "warm-up step %d: %s", step, qwen4_mtp_vk_error_string(err)) {
			return
		}
		if step == 1 {
			copy(first, result.logits)
			copy(first_h, result.h_nextn)
		}
	}
	testing.expect_value(t, gpu.pos, 3)

	testing.expect_value(t, qwen4_mtp_vk_rewind(&gpu, 5), false)
	testing.expect_value(t, qwen4_mtp_vk_rewind(&gpu, -1), false)
	testing.expect(t, qwen4_mtp_vk_rewind(&gpu, 1), "rewind to position 1 must succeed")
	testing.expect_value(t, gpu.pos, 1)

	// Replay position 1 after rewinding to it. The replay must match the original
	// run at that position, since positions 0 and 1 are rewritten identically.
	second, second_err := qwen4_mtp_vk_forward_step(&gpu, &pool, inputs[1], embeddings[1])
	if !testing.expectf(t, second_err == .None, "replay step: %s", qwen4_mtp_vk_error_string(second_err)) {
		return
	}
	logit_diff := qwen4_mtp_vk_max_abs_diff(first, second.logits)
	h_diff := qwen4_mtp_vk_max_abs_diff(first_h, second.h_nextn)
	fmt.printf("[qwen4-mtp-vk] rewind replay logit_max_abs=%.3e h_nextn_max_abs=%.3e draft=%d\n", logit_diff, h_diff, second.draft_token)
	testing.expectf(t, logit_diff <= QWEN4_MTP_VK_TEST_ROTATE_TOLERANCE, "replayed logits differ by %.3e", logit_diff)
	testing.expectf(t, h_diff <= QWEN4_MTP_VK_TEST_ROTATE_TOLERANCE, "replayed h_nextn differs by %.3e", h_diff)
}

@(test)
qwen4_mtp_vk_latency_and_vram :: proc(t: ^testing.T) {
	if !qwen4_mtp_vk_test_model_present(t) {
		return
	}
	model: Qwen4_Mtp_Vk_Test_Model
	if !qwen4_mtp_vk_test_open(t, &model) {
		return
	}
	defer qwen4_mtp_vk_test_close(&model)

	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, QWEN4_MTP_VK_TEST_POOL_THREADS); pool_err != tensor.Pool_Error.None {
		testing.expectf(t, false, "thread pool init: %v", pool_err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	BENCH_WARMUP :: 2
	BENCH_DRAFTS :: 16
	max_seq := BENCH_WARMUP + BENCH_DRAFTS + 2
	gpu: Qwen4_Mtp_Vk_State
	if !qwen4_mtp_vk_test_state_init(t, &model, &gpu, &pool, max_seq) {
		return
	}
	defer qwen4_mtp_vk_destroy(&gpu)

	width := model.trunk.cfg.embedding_length
	hidden := model.trunk.cfg.hc_count * width
	vocab := model.trunk.cfg.vocab_size
	h_trunk := make([]f32, hidden)
	embedding := make([]f32, width)
	defer delete(h_trunk)
	defer delete(embedding)
	qwen4_mtp_vk_test_inputs(h_trunk, 23)
	qwen4_mtp_vk_test_embedding(&model, 5, embedding)

	shortlist_32k := make([]u32, 32768)
	shortlist_16k := make([]u32, 16384)
	defer delete(shortlist_32k)
	defer delete(shortlist_16k)
	n32 := qwen4_mtp_vk_build_shortlist(shortlist_32k, nil, vocab)
	n16 := qwen4_mtp_vk_build_shortlist(shortlist_16k, nil, vocab)

	// Steady state only: fault the routed-expert pages of blk.40 in before any
	// timing, so a cold NVMe page fault on a first-touched expert cannot pass
	// for routed-expert cost. One layer of eight Q5_K experts is about
	// 16.4 MiB, which warm RAM streams in well under a millisecond; the draft
	// numbers that looked like 80-145 ms were cold faults (and unoptimized
	// `-debug` builds of the host kernels), not bandwidth.
	qwen4_mtp_vk_bench_touch_experts(&model.mtp.block)

	modes := [3]struct {
		name:      string,
		shortlist: []u32,
	}{
		{"shortlist-32K", shortlist_32k[:n32]},
		{"shortlist-16K", shortlist_16k[:n16]},
		{"full-248K", nil},
	}
	for mode in modes {
		qwen4_mtp_vk_reset(&gpu)
		// The benchmark drives the fast greedy path: nil output slices, so the
		// draft token comes from the GPU argmax partials and neither the logits
		// nor h_nextn crosses PCIe. The printed total is therefore the honest
		// warm ms/draft a greedy caller pays.
		for _ in 0 ..< BENCH_WARMUP {
			warm, err := qwen4_mtp_vk_step(&gpu, &pool, h_trunk, embedding, shortlist_ids = mode.shortlist)
			if !testing.expectf(t, err == .None, "%s warm-up: %s", mode.name, qwen4_mtp_vk_error_string(err)) {
				return
			}
			testing.expectf(t, warm.logits == nil && warm.h_nextn == nil, "%s warm-up: fast path must not request outputs", mode.name)
		}
		qwen4_mtp_vk_reset(&gpu)
		submissions_before := qwen4_mtp_vk_test_submissions(&gpu.ctx)
		start := time.now()
		last: Qwen4_Mtp_Vk_Result
		for _ in 0 ..< BENCH_DRAFTS {
			step, err := qwen4_mtp_vk_step(&gpu, &pool, h_trunk, embedding, shortlist_ids = mode.shortlist)
			if !testing.expectf(t, err == .None, "%s timed step: %s", mode.name, qwen4_mtp_vk_error_string(err)) {
				return
			}
			last = step
		}
		elapsed_ms := time.duration_milliseconds(time.since(start))
		fmt.printf(
			"[qwen4-mtp-vk] bench mode=%s ms/draft=%.3f drafts=%d draft=%d argmax_value=%.4f\n",
			mode.name,
			elapsed_ms/f64(BENCH_DRAFTS),
			BENCH_DRAFTS,
			last.draft_token,
			last.argmax_value,
		)
		submitted := qwen4_mtp_vk_test_submissions(&gpu.ctx)-submissions_before
		testing.expectf(t, submitted == 2*BENCH_DRAFTS, "%s: expected exactly 2 blocking submissions for each draft, got %d for %d drafts", mode.name, submitted, BENCH_DRAFTS)
		testing.expectf(t, last.logits == nil && last.h_nextn == nil, "%s: fast path returned requested outputs", mode.name)
		testing.expectf(t, last.draft_token >= 0 && int(last.draft_token) < vocab, "%s: draft token %d outside vocabulary", mode.name, last.draft_token)
	}

	weights_scratch := qwen4_mtp_vk_vram_excluding_output(&gpu) - qwen4_mtp_vk_cache_bytes(&gpu)
	fmt.printf(
		"[qwen4-mtp-vk] vram weights+scratch excl shared output=%d bytes (%.2f MiB); caches at max_seq=%d: %d bytes; host-visible=%d bytes (%.2f MiB); shared output owned=%v\n",
		weights_scratch,
		f64(weights_scratch)/(1<<20),
		max_seq,
		qwen4_mtp_vk_cache_bytes(&gpu),
		gpu.vram_host_bytes,
		f64(gpu.vram_host_bytes)/(1<<20),
		gpu.output_owned,
	)
	testing.expectf(t, weights_scratch <= 48<<20, "device weights+scratch excl shared output %d exceeds 48 MiB", weights_scratch)
	testing.expectf(t, gpu.vram_host_bytes <= 8<<20, "steady-state host-visible scratch %d exceeds 8 MiB (upload staging must be released)", gpu.vram_host_bytes)
}

// qwen4_mtp_vk_bench_touch_experts faults in one byte of every page of blk.40's
// routed-expert tensors and returns a checksum of the touches. It runs before
// the benchmark loop so timed drafts stream warm RAM, not cold NVMe faults.
@(private)
qwen4_mtp_vk_bench_touch_experts :: proc(block: ^Qwen4_Block_Weights) -> int {
	sink := 0
	views := [3]Tensor_View{block.ffn_gate_exps, block.ffn_up_exps, block.ffn_down_exps}
	for view in views {
		for offset := 0; offset < len(view.data); offset += 4096 {
			sink += int(view.data[offset])
		}
	}
	return sink
}

// The batched MTP KV prefill must fill the K, V, index-key and pool-key caches
// like the per-token path, over two chunks that cross index pools. GEMM and
// GEMV sum in different orders, so the check is a tight tolerance, not bits.
@(test)
qwen4_mtp_vk_batched_kv_prefill_matches_per_token :: proc(t: ^testing.T) {
	if !qwen4_mtp_vk_test_model_present(t) {
		return
	}
	model: Qwen4_Mtp_Vk_Test_Model
	if !qwen4_mtp_vk_test_open(t, &model) {
		return
	}
	defer qwen4_mtp_vk_test_close(&model)
	TOKENS :: QWEN4_MTP_KV_PREFILL_ROWS + 9
	gpu: Qwen4_Mtp_Vk_State
	if !qwen4_mtp_vk_test_state_init(t, &model, &gpu, nil, TOKENS + 8, {gpu = {resident_experts = 8}}) {
		return
	}
	defer qwen4_mtp_vk_destroy(&gpu)
	if !gpu.kv_batch.ready {
		fmt.println("[qwen4-mtp-vk] skipped: batched KV prefill unavailable")
		return
	}
	hidden := make([]f32, TOKENS*gpu.dims.hidden)
	defer delete(hidden)
	qwen4_mtp_vk_test_inputs(hidden, 0x6b76)
	h_buf, h_err := vk.create_buffer(&gpu.ctx, u64(len(hidden)*size_of(f32)), .Device_Local)
	if !testing.expect_value(t, h_err, vk.Vk_Error.None) {
		return
	}
	defer vk.destroy_buffer(&gpu.ctx, &h_buf)
	testing.expect_value(t, vk.upload_bytes(&gpu.ctx, &h_buf, slice.to_bytes(hidden)), vk.Vk_Error.None)
	tokens: [TOKENS]i32
	for &token, index in tokens {
		token = i32(1 + index*37 % 1000)
	}
	caches := [4]^vk.Buffer{&gpu.bufs.k_cache, &gpu.bufs.v_cache, &gpu.bufs.index_keys, &gpu.bufs.pool_keys}
	lengths := [4]int{TOKENS*gpu.dims.kv_dim, TOKENS*gpu.dims.kv_dim, TOKENS*gpu.dims.idx_dim, TOKENS/gpu.dims.kpool*gpu.dims.idx_dim}
	results: [2][4][]f32
	defer for &pass in results {
		for values in pass {
			delete(values)
		}
	}
	for per_token, pass in ([2]bool{true, false}) {
		gpu.kv_batch_disabled = per_token
		qwen4_mtp_vk_reset(&gpu)
		err := qwen4_mtp_vk_prefill_kv_gpu(&gpu, &h_buf, 0, tokens[:], model.trunk.token_embd, 0)
		if !testing.expectf(t, err == .None, "prefill (per_token=%v): %s", per_token, qwen4_mtp_vk_error_string(err)) {
			return
		}
		for cache, index in caches {
			values := make([]f32, lengths[index])
			if index < 2 && !QWEN4_VK_F32_KV {
				packed := make([]f16, len(values))
				defer delete(packed)
				testing.expect_value(t, vk.download_bytes(&gpu.ctx, cache, slice.to_bytes(packed)), vk.Vk_Error.None)
				for value, at in packed {
					values[at] = f32(value)
				}
			} else {
				testing.expect_value(t, vk.download_bytes(&gpu.ctx, cache, slice.to_bytes(values)), vk.Vk_Error.None)
			}
			results[pass][index] = values
		}
	}
	names := [4]string{"k_cache", "v_cache", "index_keys", "pool_keys"}
	for name, index in names {
		cosine := qwen4_mtp_vk_cosine(results[0][index], results[1][index])
		diff := qwen4_mtp_vk_max_abs_diff(results[0][index], results[1][index])
		fmt.printfln("[qwen4-mtp-vk] batched KV prefill %s cosine=%.8f max_abs=%.3e", name, cosine, diff)
		testing.expectf(t, cosine >= 0.99999, "%s cosine %.8f", name, cosine)
	}
}

@(test)
test_qwen4_mtp_vk_fitq_prefill_full_batch :: proc(t: ^testing.T) {
	if os.get_env("TERNSHIFT_TEST_QWEN4_MTP_MODEL", context.temp_allocator) == "" {
		return
	}
	if !qwen4_mtp_vk_test_model_present(t) {
		return
	}
	model: Qwen4_Mtp_Vk_Test_Model
	if !qwen4_mtp_vk_test_open(t, &model) {
		return
	}
	defer qwen4_mtp_vk_test_close(&model)
	if !model.mtp.is_fitq {
		return
	}
	ROWS :: QWEN4_MTP_KV_PREFILL_ROWS
	drafter: Qwen4_Mtp_Vk_State
	if !qwen4_mtp_vk_test_state_init(t, &model, &drafter, nil, ROWS, {vram_budget = 8 << 30, gpu = {resident_experts = 8}}) {
		return
	}
	defer qwen4_mtp_vk_destroy(&drafter)
	if !testing.expect(t, drafter.kv_batch.ready && !drafter.kv_batch_disabled && drafter.kv_batch.rows == ROWS) {
		return
	}
	hidden := make([]f32, ROWS*drafter.dims.hidden)
	defer delete(hidden)
	qwen4_mtp_vk_test_inputs(hidden, 0x6b76)
	buffer, alloc_err := vk.create_buffer(&drafter.ctx, u64(len(hidden)*size_of(f32)), .Device_Local)
	if !testing.expect_value(t, alloc_err, vk.Vk_Error.None) {
		return
	}
	defer vk.destroy_buffer(&drafter.ctx, &buffer)
	if !testing.expect_value(t, vk.upload_bytes(&drafter.ctx, &buffer, slice.to_bytes(hidden)), vk.Vk_Error.None) {
		return
	}
	full_batch_work := u64(drafter.dims.hidden) * u64(drafter.dims.width) * ROWS
	drafter.kv_prefill_budget = vk.submit_budget_init(vk.submit_policy(drafter.ctx.low_priority), full_batch_work, full_batch_work)
	tokens: [ROWS]i32
	testing.expect_value(t, qwen4_mtp_vk_prefill_kv_gpu(&drafter, &buffer, 0, tokens[:], model.trunk.token_embd, 0), Qwen4_Mtp_Vk_Error.None)
	testing.expect_value(t, drafter.pos, ROWS)
}

@(test)
test_qwen4_mtp_vk_ensure_capacity_accounts_peak_and_decrements_vram :: proc(t: ^testing.T) {
	dims := Qwen4_Mtp_Vk_Dims{kv_dim = 64, idx_dim = 32, kpool = 4}
	small := qwen4_mtp_vk_cache_bytes_for(dims, 16)
	large := qwen4_mtp_vk_cache_bytes_for(dims, 32)
	testing.expect(t, small > 0 && large > small)
	testing.expect(t, qwen4_mtp_vk_cache_row_bytes(dims) > 0)
	testing.expect_value(t, qwen4_mtp_vk_cache_bytes_for(dims, 0), u64(0))

	// Rejects growth beyond max_seq.
	overflow_state := Qwen4_Mtp_Vk_State{ready = true, dims = dims, capacity = 16, max_seq = 16}
	testing.expect_value(t, qwen4_mtp_vk_ensure_capacity(&overflow_state, 17), Qwen4_Mtp_Vk_Error.Position_Overflow)

	// Real buffer growth decrements `vram_device_bytes`, destroys the attached
	// executor's lazy batch first, shrinks its slab pool for `old + new`, and
	// records `mtp_kv_growth_bytes`.
	state: Qwen4_Mtp_Vk_State
	if vk_err := vk.vk_init(&state.ctx); vk_err != .None {
		fmt.printfln("[qwen4-mtp-vk] skipped capacity test: vk_init=%v", vk_err)
		return
	}
	state.ctx_owned = true
	defer qwen4_mtp_vk_destroy(&state)
	state.allocator = context.allocator
	state.dims = dims
	state.capacity = 16
	state.max_seq = 64
	state.pos = 8
	state.ready = true
	state.owned = make([dynamic]vk.Buffer, 0, 16, context.allocator)
	state.sets = make([dynamic]Qwen4_Mtp_Vk_Set, 0, 4, context.allocator)
	arena, arena_err := vk.descriptor_arena_create(&state.ctx, 4, 8)
	if !testing.expect_value(t, arena_err, vk.Vk_Error.None) {
		return
	}
	state.arena = arena
	pool_cap := max(1, state.capacity/dims.kpool)
	testing.expect_value(t, mtp_allocate_caches(&state), Qwen4_Mtp_Vk_Error.None)
	testing.expect_value(t, state.bufs.k_cache.size, u64(16*64*QWEN4_VK_HYBRID_KV_BYTES_PER_ELEMENT))
	mtp_alloc(&state, &state.bufs.pool_scores, u64(pool_cap*size_of(f32)), .Device_Local)
	mtp_alloc(&state, &state.bufs.token_list, u64(qwen4_vk_qsa_list_words(state.capacity, dims.kpool)*size_of(u32)), .Device_Local)
	if !testing.expect_value(t, state.err, Qwen4_Mtp_Vk_Error.None) {
		return
	}
	testing.expect_value(t, state.vram_device_bytes, small)

	executor: Qwen4_Vk_Hybrid_Executor
	executor.ctx = state.ctx
	executor.allocator = context.allocator
	executor.plan_budget_bytes = RESIDENCY_HEADROOM_BYTES + qwen4_mtp_vk_cache_bytes_for(dims, 32) + 4096
	layout := Residency_Layout{
		expert_slab_bytes = 1024,
		total_experts     = 4,
		vram_budget_bytes = executor.plan_budget_bytes,
	}
	if !testing.expect_value(t, residency_manager_init(&executor.residency, layout, 1, 4), Qwen4_Error.None) {
		return
	}
	defer residency_manager_destroy(&executor.residency)
	batch := new(Qwen4_Vk_Hybrid_Batch)
	batch.allocator = context.allocator
	if !testing.expect_value(t, qwen4_vk_hybrid_create_buffer(&executor, &batch.res_b, 4096, .Device_Local), Qwen4_Vk_Hybrid_Error.None) {
		free(batch)
		return
	}
	executor.batch = batch
	state.owner_executor = &executor
	defer {
		state.owner_executor = nil
		executor.ctx = {}
	}

	err := qwen4_mtp_vk_ensure_capacity(&state, 17)
	if !testing.expect_value(t, err, Qwen4_Mtp_Vk_Error.None) {
		return
	}
	testing.expect(t, executor.batch == nil, "MTP ensure_capacity must destroy owner executor batch")
	testing.expect_value(t, state.capacity, 32)
	testing.expect_value(t, state.vram_device_bytes, large)
	testing.expect_value(t, len(state.owned), 6)
	testing.expect_value(t, executor.mtp_kv_growth_bytes, large - small)
	testing.expect_value(t, executor.residency.kv_ssm_bytes, large - small)
	testing.expect_value(t, executor.vram_accounted_bytes, u64(0))
}

@(test)
test_qwen4_mtp_shared_reserve_tight_budget :: proc(t: ^testing.T) {
	// Minimal valid synthetic block for reserve calculation (no Vulkan needed).
	weights: Qwen4_Mtp_Weights
	weights.cfg = Qwen4_Config{
		embedding_length   = 256,
		hc_count           = 4,
		hc_low_rank        = 32,
		head_count         = 4,
		head_count_kv      = 2,
		key_length         = 256,
		rope_dim           = 64,
		indexer_head_count = 2,
		indexer_key_length = 64,
		indexer_top_k      = 16,
		vocab_size         = 1024,
		expert_count       = 64,
		expert_used_count  = 4,
		expert_ff_len      = 256,
		shared_ff_len      = 256,
		trunk_block_count  = 1,
		rope_freq_base     = 10000,
		rms_epsilon        = 1e-6,
		compress_ratios    = []i32{4},
	}
	dummy_bytes := make([]u8, 64 * 256 * 256 * size_of(f32))
	defer delete(dummy_bytes)
	view :: proc(buf: []u8, dtype: tensor.DType, rows, cols: int) -> Tensor_View {
		n := rows * tensor.dtype_byte_size(dtype, cols)
		return {dtype = dtype, rows = rows, cols = cols, data = buf[:n]}
	}
	b := &weights.block
	b.nextn_eh_proj = view(dummy_bytes, .Q4_K, 256, 512)
	b.attn_q = view(dummy_bytes, .Q4_K, 2*4*256, 256)
	b.attn_k = view(dummy_bytes, .Q4_K, 2*256, 256)
	b.attn_v = view(dummy_bytes, .Q4_K, 2*256, 256)
	b.attn_output = view(dummy_bytes, .Q4_K, 256, 4*256)
	b.indexer_q_proj = view(dummy_bytes, .Q4_K, 2*64, 256)
	b.indexer_k_proj = view(dummy_bytes, .Q4_K, 64, 256)
	b.hc_attn_down_inject = view(dummy_bytes, .Q4_K, 36, 1024)
	b.hc_attn_up = view(dummy_bytes, .F32, 1024, 32)
	b.hc_ffn_down_inject = view(dummy_bytes, .Q4_K, 36, 1024)
	b.hc_ffn_up = view(dummy_bytes, .F32, 1024, 32)
	b.nextn_hc_head_down = view(dummy_bytes, .Q4_K, 32, 1024)
	b.nextn_hc_head_up = view(dummy_bytes, .F32, 1024, 32)
	b.ffn_gate_shexp = view(dummy_bytes, .Q4_K, 256, 256)
	b.ffn_up_shexp = view(dummy_bytes, .Q4_K, 256, 256)
	b.ffn_down_shexp = view(dummy_bytes, .Q4_K, 256, 256)
	b.ffn_gate_inp = view(dummy_bytes, .F32, 64, 256)
	b.ffn_gate_inp_shexp = view(dummy_bytes, .F32, 1, 256)
	exp_info := gguf.Tensor{n_dims = 3, dims = {256, 256, 64, 0}}
	b.ffn_gate_exps = view(dummy_bytes, .Q4_K, 256*64, 256)
	b.ffn_up_exps = view(dummy_bytes, .Q4_K, 256*64, 256)
	b.ffn_down_exps = view(dummy_bytes, .Q4_K, 256*64, 256)
	b.ffn_gate_exps.info = &exp_info
	b.ffn_up_exps.info = &exp_info
	b.ffn_down_exps.info = &exp_info

	full_reserve, _, full_err := qwen4_mtp_vk_shared_reserve_bytes(&weights, 8192, 64, u64(8192) << 20)
	tight_reserve, _, tight_err := qwen4_mtp_vk_shared_reserve_bytes(&weights, 8192, 64, u64(3328) << 20)
	testing.expect_value(t, full_err, Qwen4_Mtp_Vk_Error.None)
	testing.expect_value(t, tight_err, Qwen4_Mtp_Vk_Error.None)
	testing.expect(t, tight_reserve < full_reserve)
	dims, dims_err := qwen4_mtp_vk_dims(&weights.cfg)
	testing.expect_value(t, dims_err, Qwen4_Mtp_Vk_Error.None)
	bank := qwen4_mtp_gpu_bank_layout(dims, qwen4_mtp_expert_dtypes(b), 64, 0)
	testing.expect(t, full_reserve - tight_reserve > bank.bytes)
}

// The QSA chain of the drafter must select the pools of attn_qsa operations 2 and 3
// and attend as operation 4 does, with a dense and with a sparse context.
@(test)
test_qwen4_mtp_vk_qsa_attention_matches_serial :: proc(t: ^testing.T) {
	state: Qwen4_Mtp_Vk_State
	if vk_err := vk.vk_init(&state.ctx); vk_err != .None {
		fmt.printfln("[qwen4-mtp-vk] skipped QSA test: vk_init=%v", vk_err)
		return
	}
	state.ctx_owned = true
	defer qwen4_mtp_vk_destroy(&state)
	CAPACITY :: 12_004
	state.allocator = context.allocator
	state.ready = true
	state.dims = {
		width = 64, n_heads = 16, n_kv = 2, head_dim = 256, kv_dim = 512, rope_dim = 256, idx_heads = 4, idx_dim = 128,
		kpool = 4, top_k = cpu.QWEN4_QSA_TOP_K, eps = 1e-6, freq_base = 1e6,
	}
	d := state.dims
	state.capacity, state.max_seq = CAPACITY, CAPACITY
	state.owned = make([dynamic]vk.Buffer, 0, 16, context.allocator)
	state.sets = make([dynamic]Qwen4_Mtp_Vk_Set, 0, 8, context.allocator)
	arena, arena_err := vk.descriptor_arena_create(&state.ctx, 8, 8*16)
	if !testing.expect_value(t, arena_err, vk.Vk_Error.None) {
		return
	}
	state.arena = arena
	for entry in ([4]struct{pipe: ^vk.Compute_Pipeline, name: string}{
		{&state.pipes.qsa, "attn_qsa.spv"}, {&state.pipes.qsa_score, "qsa_score_drafter.spv"},
		{&state.pipes.qsa_select, "qsa_select.spv"}, {&state.pipes.qsa_split, "attn_qsa_split.spv"},
	}) {
		if !testing.expect_value(t, mtp_load_matrix(&state, entry.pipe, entry.name, 16, size_of(Qwen4_Mtp_Vk_QSA_Params)), Qwen4_Mtp_Vk_Error.None) {
			return
		}
	}
	b := &state.bufs
	context.random_generator = rand.default_random_generator()
	rand.reset(0x5a17)
	for entry in ([5]struct{buffer: ^vk.Buffer, words: int, half: bool}{
		{&b.query, 2*d.n_heads*d.head_dim, false}, {&b.index_query, d.idx_heads*d.idx_dim, false},
		{&b.pool_keys, CAPACITY/d.kpool*d.idx_dim, false},
		{&b.k_cache, CAPACITY*d.kv_dim/2, true}, {&b.v_cache, CAPACITY*d.kv_dim/2, true},
	}) {
		words := make([]u32, entry.words, context.temp_allocator)
		for &word in words {
			x, y := rand.float32()*2-1, rand.float32()*2-1
			word = transmute(u32)[2]f16{f16(x), f16(y)} if entry.half else transmute(u32)x
		}
		mtp_alloc(&state, entry.buffer, u64(len(words)*size_of(u32)), .Device_Local)
		if !testing.expect_value(t, state.err, Qwen4_Mtp_Vk_Error.None) || !testing.expect_value(t, vk.upload_bytes(&state.ctx, entry.buffer, slice.to_bytes(words)), vk.Vk_Error.None) {
			return
		}
	}
	mtp_alloc(&state, &b.dummy, 4096, .Device_Local)
	mtp_alloc(&state, &b.pool_scores, mtp_qsa_scratch_bytes(d, CAPACITY), .Device_Local)
	mtp_alloc(&state, &b.token_list, u64(qwen4_vk_qsa_list_words(CAPACITY, d.kpool)*size_of(u32)), .Readback)
	mtp_alloc(&state, &b.attn_context, u64(d.n_heads*d.head_dim*size_of(f32)), .Readback)
	for buffer in ([8]^vk.Buffer{&b.key, &b.value, &b.index_keys, &b.norm_attn_q, &b.norm_attn_k, &b.norm_idx_q, &b.norm_idx_k, &b.dummy}) {
		buffer^ = b.dummy
	}
	if !testing.expect_value(t, state.err, Qwen4_Mtp_Vk_Error.None) {
		return
	}
	list := ([^]u32)(b.token_list.mapped)[:d.top_k+d.kpool]
	got := ([^]f32)(b.attn_context.mapped)[:d.n_heads*d.head_dim]
	want_list := make([]u32, len(list), context.temp_allocator)
	want := make([]f32, len(got), context.temp_allocator)
	for positions in ([4]int{1, 1501, 2051, CAPACITY-1}) {
		for serial in ([2]bool{true, false}) {
			slice.zero(list)
			slice.zero(got)
			cmd, cmd_err := vk.cmd_begin(&state.ctx)
			if !testing.expect_value(t, cmd_err, vk.Vk_Error.None) {
				return
			}
			defer vk.cmd_cancel(&cmd)
			qsa := qwen4_mtp_vk_qsa_params(&state, positions-1)
			if serial {
				for groups, operation in ([5]u32{2 = u32(positions/d.kpool), 3 = 1, 4 = u32(d.n_heads)}) {
					if groups > 0 {
						mtp_qsa_dispatch(&state, &cmd, &qsa, u32(operation), groups, 1)
						mtp_barrier(&cmd)
					}
				}
			} else {
				mtp_qsa_attention(&state, &cmd, &qsa)
			}
			vk.cmd_barrier_host_read(&cmd)
			if !testing.expect_value(t, state.err, Qwen4_Mtp_Vk_Error.None) || !testing.expect_value(t, vk.cmd_end_and_submit(&cmd), vk.Vk_Error.None) {
				return
			}
			if serial {
				copy(want_list, list)
				copy(want, got)
			}
		}
		testing.expectf(t, slice.equal(list, want_list), "%d positions: the pools differ", positions)
		testing.expect_value(t, list[0], u32(positions > d.top_k ? d.top_k + positions%d.kpool : 0))
		worst, peak: f32
		for value, index in got {
			worst = max(worst, math.is_nan(value) ? math.INF_F32 : abs(value-want[index]))
			peak = max(peak, abs(want[index]))
		}
		testing.expectf(t, peak > 0.001 && worst <= 1e-5*peak, "%d positions: error %f of peak %f", positions, worst, peak)
	}
}
