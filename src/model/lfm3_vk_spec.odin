package model

// Lossless n-gram speculative decoding for the LFM3 Vulkan executor.
//
// Prompt lookup proposes up to `max_draft` tokens. The verifier processes
// the current token and the proposed suffix as one batch of up to five rows,
// submitting a few layers at a time. The greedy check commits the accepted
// prefix and the target's next token. Tests compare the resulting token
// stream with single-token decode, including after ShortConv rollback.
//
// ShortConv state is a rolling history, not position-addressed, so a partial
// rejection must roll it back to the accepted prefix. The verify pass runs
// the conv as ONE M-row dispatch (the kernel loops tokens in-register), but
// first snapshots, per ShortConv layer, the two things a rollback needs: the
// pre-pass conv state and the M `bcx` rows the in-projection just produced.
// On a partial rejection a follow-up submission restores the pre-pass state
// and replays the conv step by step over bcx rows `0 ..= accepted` — the
// per-token arithmetic is the same kernel loop, so the restored state is
// bit-identical to the state a step-by-step pass would have left, while the
// common all-accepted path pays no replay and only one snapshot barrier pair
// per ShortConv layer. KV needs no such work: slots are addressed by absolute
// position, so rewinding `pos` abandons the rejected suffix, which causal
// attention never reads again.
//
// The executor must already hold the prompt's state: the caller prefills it
// (reset + `lfm3_vk_forward_batch`) exactly as for the greedy chain, and
// `first_token` — usually the prefill's argmax — is fed at `start_pos`. The
// prompt tokens themselves are only ingested into the drafter here. Destroy
// the spec state before (or with) the executor: its descriptor sets live in
// the executor's pool.

import "core:fmt"
import "core:mem"
import "core:time"
import "core:strings"
import "vendor:vulkan"
import vk "../vk"

// LFM3_VK_SPEC_MAX_M is the compile-time column bound MAX_M of the
// multi-vector GEMV shaders: a verify pass checks at most this many tokens,
// so the draft is capped at LFM3_VK_SPEC_MAX_M - 1.
LFM3_VK_SPEC_MAX_M :: 5

// Lfm3_Vk_Gemv_M_Params mirrors layout(push_constant) in
// shaders/lfm3_gemv_m_q{4,5,6}_k.comp. `m` is the column count (1..MAX_M),
// `x_offset` and `output_offset` are in the shader's natural units (vec4
// activation vectors and output floats respectively); the verify pass keeps
// both at zero because its descriptor slices are based at row zero and the
// M rows are packed contiguously from there.
@(private)
Lfm3_Vk_Gemv_M_Params :: struct #packed {
	n:                  u32,
	k:                  u32,
	output_offset:      u32,
	lanes_per_row_log2: u32,
	m:                  u32,
	x_offset:           u32,
}

#assert(size_of(Lfm3_Vk_Gemv_M_Params) == 24)

// Lfm3_Vk_Spec_Layer_Sets holds the per-layer descriptor sets of the
// multi-vector GEMV pipelines. GEMV and GEMV_M own different descriptor set
// layouts, so the executor's GEMV sets cannot be rebound to an M pipeline;
// each matrix gets one M set here. `ds_conv_restore` is the ShortConv rollback
// set: its `bcx` slice is the layer's whole snapshot block, so one M-row conv
// dispatch over rows `0 ..= accepted` replays the accepted prefix exactly (the
// kernel loops tokens in-register, reading each row from the slice base).
@(private)
Lfm3_Vk_Spec_Layer_Sets :: struct {
	ds_in_proj:    vulkan.DescriptorSet,
	ds_proj_conv:  vulkan.DescriptorSet,
	ds_out_proj:   vulkan.DescriptorSet,
	ds_q:          vulkan.DescriptorSet,
	ds_k:          vulkan.DescriptorSet,
	ds_v:          vulkan.DescriptorSet,
	ds_gate:       vulkan.DescriptorSet,
	ds_attn_out:   vulkan.DescriptorSet,
	ds_ffn_gate:   vulkan.DescriptorSet,
	ds_ffn_up:     vulkan.DescriptorSet,
	ds_gate_up:    vulkan.DescriptorSet,
	ds_ffn_down:   vulkan.DescriptorSet,
	ds_conv_restore: vulkan.DescriptorSet,
}

// LFM3_VK_SPEC_GATE_MAX_BACKOFF caps the SpecGate pause length: when no draft
// length pays, drafting is suspended for 1, 2, 4, 8, then 16 steps before
// each forced one-token re-probe, mirroring the Qwen4 gate.
LFM3_VK_SPEC_GATE_MAX_BACKOFF :: 16

// Per-round decay of the acceptance counts (about 20 drafted rounds of
// memory) and the weight of each round-cost sample in the cost EMA.
LFM3_VK_SPEC_GATE_DECAY :: f32(0.95)
LFM3_VK_SPEC_GATE_COST_ALPHA :: 0.125
LFM3_VK_SPEC_GATE_BASELINE_SAMPLES :: 3

// Extra cost of each unmeasured verify column, relative to an M=1 step, until
// a measurement replaces it. The Q4 GEMV-M microbenchmark shows a marginal
// column near 0.4x of a full token, so 0.35 is a conservative prior.
LFM3_VK_SPEC_GATE_COLUMN_PRIOR :: 0.35

// Lfm3_Vk_Spec_Gate is the LFM3 draft-length governor. It picks each round's
// draft length k to maximize expected emitted tokens per unit time, the
// criterion of Leviathan et al. (2023), with measured inputs:
//
//   E[k] = 1 + sum_{j=1..k} prod_{i=1..j} alpha_i,   gain[k] = E[k] / C[k]
//
// C[k] is the measured mean round time with window k + 1 (draft, verify and
// rollback), C[0] the measured wall time per chained plain token. k = 0 pauses drafting on
// exponential backoff; each pause ends with a one-token probe.
Lfm3_Vk_Spec_Gate :: struct {
	enabled:       bool,
	ema_m1_ns:     f64,
	plain_samples: int,
	cost_ns:       [LFM3_VK_SPEC_MAX_M + 1]f64,
	proposed:      [LFM3_VK_SPEC_MAX_M - 1]f32,
	accepted:      [LFM3_VK_SPEC_MAX_M - 1]f32,
	backoff:       int,
	pause_left:    int,
	probe:         bool,
}

// LFM3_Vk_Spec_State is the pre-allocated speculative decoding state: the
// n-gram drafter, the three multi-vector GEMV pipelines, one M descriptor set
// per weight matrix, a tiny `steps x embedding` final-norm staging buffer and
// a `steps x vocab` verify-logits buffer (about 3 MiB together, and no extra
// copy of any weight), the per-row argmax sets and candidate slots, the
// ShortConv rollback snapshots and the host scratch the loop reuses. The M
// rows themselves live in the executor's batch activation arena, which is
// already sized for `max_batch` rows. Nothing allocates after init.
LFM3_Vk_Spec_State :: struct {
	exec:                ^LFM3_Vk_Executor,
	allocator:           mem.Allocator,
	drafter:             Ngram_Drafter,
	max_draft:           int,

	gemv_m_q4:           vk.Compute_Pipeline,
	gemv_m_fixed:        [Lfm3_Vk_Kernel][LFM3_VK_SPEC_MAX_M + 1]vk.Compute_Pipeline,
	gemv_q6_lds:         [LFM3_VK_SPEC_MAX_M + 1]vk.Compute_Pipeline,
	gemv_gate_up:        [LFM3_VK_SPEC_MAX_M + 1]vk.Compute_Pipeline,
	gemv_proj_conv:      [LFM3_VK_SPEC_MAX_M + 1]vk.Compute_Pipeline,
	gemv_m_q5:           vk.Compute_Pipeline,
	gemv_m_q6:           vk.Compute_Pipeline,
	layer_sets:          []Lfm3_Vk_Spec_Layer_Sets,
	lm_in_buffer:        vk.Buffer,
	verify_logits:       vk.Buffer,
	ds_final_norm:       vulkan.DescriptorSet,
	ds_lm_head:          vulkan.DescriptorSet,
	ds_argmax:           []vulkan.DescriptorSet,
	argmax_slots:        vk.Buffer,
	argmax_stride_bytes: u64,
	conv_snapshots:      vk.Buffer,
	conv_offsets:        []u64,
	conv_slot_bytes:     u64,
	bcx_snapshots:       vk.Buffer,
	bcx_offsets:         []u64,

	draft:               []i32,
	inputs:              []i32,
	targets:             []i32,
	gate:                Lfm3_Vk_Spec_Gate,
	plain_chain:         LFM3_Vk_Chain,
	ready:               bool,
}

// lfm3_vk_spec_gate_acceptance is the conditional acceptance estimate at
// draft position `index`. Its one-sample prior is one half at the first
// position and the previous position's estimate after it.
@(private)
lfm3_vk_spec_gate_acceptance :: proc(gate: ^Lfm3_Vk_Spec_Gate, index: int) -> f32 {
	prior: f32 = 0.5
	if index > 0 {
		prior = lfm3_vk_spec_gate_acceptance(gate, index-1)
	}
	return (gate.accepted[index] + prior)/(gate.proposed[index] + 1)
}

// lfm3_vk_spec_gate_cost is C[k]: the measured mean round time for window
// k + 1, or a linear extrapolation from the nearest shorter measured window.
@(private)
lfm3_vk_spec_gate_cost :: proc(gate: ^Lfm3_Vk_Spec_Gate, k: int) -> f64 {
	if k == 0 {
		return gate.ema_m1_ns
	}
	if cost := gate.cost_ns[k+1]; cost > 0 {
		return cost
	}
	base_window, base_cost := 1, gate.ema_m1_ns
	for window := k; window >= 2; window -= 1 {
		if gate.cost_ns[window] > 0 {
			base_window, base_cost = window, gate.cost_ns[window]
			break
		}
	}
	return base_cost + f64(k+1-base_window)*LFM3_VK_SPEC_GATE_COLUMN_PRIOR*gate.ema_m1_ns
}

// lfm3_vk_spec_gate_expected is E[k], the expected emitted tokens of a round
// drafting k tokens.
@(private)
lfm3_vk_spec_gate_expected :: proc(gate: ^Lfm3_Vk_Spec_Gate, k: int) -> f32 {
	expected, reach: f32 = 1, 1
	for index in 0 ..< k {
		reach *= lfm3_vk_spec_gate_acceptance(gate, index)
		expected += reach
	}
	return expected
}

// lfm3_vk_spec_gate_draft_len picks the draft length in [0, max_draft] with
// the best expected throughput. It drafts nothing until it has an M=1
// baseline, and at least one token on a probe round.
@(private)
lfm3_vk_spec_gate_draft_len :: proc(gate: ^Lfm3_Vk_Spec_Gate, max_draft: int) -> int {
	if max_draft <= 0 {
		return 0
	}
	if gate == nil || !gate.enabled {
		return max_draft
	}
	if gate.plain_samples < LFM3_VK_SPEC_GATE_BASELINE_SAMPLES || gate.pause_left > 0 {
		return 0
	}
	best, best_gain := 0, f32(1)
	for k in 1 ..= min(max_draft, LFM3_VK_SPEC_MAX_M-1) {
		gain := lfm3_vk_spec_gate_expected(gate, k)*f32(gate.ema_m1_ns/lfm3_vk_spec_gate_cost(gate, k))
		// Prefer the shorter draft unless the longer one is measurably better.
		if gain > best_gain*1.01 {
			best, best_gain = k, gain
		}
	}
	if best == 0 && gate.probe {
		return 1
	}
	return best
}

@(private)
lfm3_vk_spec_gate_paused :: proc(gate: ^Lfm3_Vk_Spec_Gate) -> bool {
	return gate != nil && gate.enabled && gate.pause_left > 0
}

// lfm3_vk_spec_gate_consume_pause spends the tokens emitted by a plain chunk.
@(private)
lfm3_vk_spec_gate_consume_pause :: proc(gate: ^Lfm3_Vk_Spec_Gate, written: int) {
	if gate != nil && gate.pause_left > 0 {
		gate.pause_left = max(0, gate.pause_left - written)
		gate.probe = gate.pause_left == 0
	}
}

// lfm3_vk_spec_gate_decline starts a backoff pause: no draft length pays.
@(private)
lfm3_vk_spec_gate_decline :: proc(gate: ^Lfm3_Vk_Spec_Gate) {
	if gate == nil || !gate.enabled || gate.plain_samples < LFM3_VK_SPEC_GATE_BASELINE_SAMPLES {
		return
	}
	pause := min(max(gate.backoff, 1), LFM3_VK_SPEC_GATE_MAX_BACKOFF)
	gate.pause_left = pause
	gate.backoff = min(pause*2, LFM3_VK_SPEC_GATE_MAX_BACKOFF)
	gate.probe = false
}

// lfm3_vk_spec_gate_record_m1 seeds from the minimum of three plain chunks
// before tracking wall time per emitted token with an EMA.
@(private)
lfm3_vk_spec_gate_record_m1 :: proc(gate: ^Lfm3_Vk_Spec_Gate, nanoseconds: f64) {
	if gate == nil || !gate.enabled || nanoseconds <= 0 {
		return
	}
	if gate.plain_samples < LFM3_VK_SPEC_GATE_BASELINE_SAMPLES {
		gate.ema_m1_ns = nanoseconds if gate.plain_samples == 0 else min(gate.ema_m1_ns, nanoseconds)
		gate.plain_samples += 1
	} else {
		gate.ema_m1_ns += LFM3_VK_SPEC_GATE_COST_ALPHA*(nanoseconds-gate.ema_m1_ns)
	}
}

// lfm3_vk_spec_gate_record_round folds one verified round into the model: a
// round the gate chose itself (not a probe) resets the backoff.
@(private)
lfm3_vk_spec_gate_record_round :: proc(
	gate: ^Lfm3_Vk_Spec_Gate, draft_len, accepted: int, nanoseconds: f64,
) {
	if gate == nil || !gate.enabled || draft_len <= 0 || draft_len > LFM3_VK_SPEC_MAX_M-1 || nanoseconds <= 0 {
		return
	}
	window := draft_len + 1
	if gate.cost_ns[window] <= 0 {
		gate.cost_ns[window] = nanoseconds
	} else {
		gate.cost_ns[window] += LFM3_VK_SPEC_GATE_COST_ALPHA*(nanoseconds-gate.cost_ns[window])
	}
	for index in 0 ..< LFM3_VK_SPEC_MAX_M-1 {
		gate.proposed[index] *= LFM3_VK_SPEC_GATE_DECAY
		gate.accepted[index] *= LFM3_VK_SPEC_GATE_DECAY
	}
	// Position i was evaluated only if every earlier draft was accepted, so
	// positions 0 ..= accepted were reached (the rejected one included).
	reached := draft_len
	if accepted < draft_len {
		reached = accepted + 1
	}
	for index in 0 ..< reached {
		gate.proposed[index] += 1
		if index < accepted {
			gate.accepted[index] += 1
		}
	}
	if !gate.probe {
		gate.backoff = 1
	}
	gate.probe = false
}

// lfm3_vk_spec_gate_summary describes the governor's current model.
lfm3_vk_spec_gate_summary :: proc(spec: ^LFM3_Vk_Spec_State, allocator := context.allocator) -> string {
	b := strings.builder_make(allocator)
	if spec == nil || !spec.gate.enabled {
		fmt.sbprintf(&b, "off")
		return strings.to_string(b)
	}
	gate := &spec.gate
	fmt.sbprintf(&b, "plain %.2f ms/token", gate.ema_m1_ns/1e6)
	for window in 2 ..= LFM3_VK_SPEC_MAX_M {
		if cost := gate.cost_ns[window]; cost > 0 && gate.ema_m1_ns > 0 {
			fmt.sbprintf(&b, ", M=%d %.2f ms (%.2fx)", window, cost/1e6, cost/gate.ema_m1_ns)
		}
	}
	fmt.sbprintf(&b, ", acceptance")
	for index in 0 ..< LFM3_VK_SPEC_MAX_M-1 {
		fmt.sbprintf(&b, " %.2f", lfm3_vk_spec_gate_acceptance(gate, index))
	}
	return strings.to_string(b)
}

@(private)
lfm3_vk_spec_gemv_m_pipeline :: proc(s: ^LFM3_Vk_Spec_State, kernel: Lfm3_Vk_Kernel) -> ^vk.Compute_Pipeline {
	switch kernel {
	case .Q4_K:
		return &s.gemv_m_q4
	case .Q5_K:
		return &s.gemv_m_q5
	case .Q6_K:
		return &s.gemv_m_q6
	}
	return &s.gemv_m_q4
}

// lfm3_vk_spec_make_gemv_m_set allocates one multi-vector GEMV descriptor set
// binding (weight, input, output), the same three slices the executor's GEMV
// sets bind, but shaped by the M pipeline's own layout.
@(private)
lfm3_vk_spec_make_gemv_m_set :: proc(
	ex: ^LFM3_Vk_Executor,
	s: ^LFM3_Vk_Spec_State,
	out: ^vulkan.DescriptorSet,
	weight, input, output: Gpu_Tensor,
) -> LFM3_Vk_Error {
	kernel, supported := lfm3_vk_kernel(weight.dtype)
	if !supported {
		return .Weights_Load
	}
	return lfm3_vk_make_set_into(
		ex,
		lfm3_vk_spec_gemv_m_pipeline(s, kernel),
		out,
		lfm3_vk_gpu_slice(ex, weight),
		lfm3_vk_gpu_slice(ex, input),
		lfm3_vk_gpu_slice(ex, output),
	)
}

// lfm3_vk_spec_init prepares a spec state for `exec`: a drafter over a window
// of `max_tokens` tokens drafting up to `max_draft` tokens (at most
// LFM3_VK_SPEC_MAX_M - 1, the multi-vector shaders' column bound), the three
// GEMV_M pipelines, one M descriptor set per weight matrix, the verify
// logits/final-norm buffers and the ShortConv rollback snapshots. The
// executor must already be initialised. Destroy with
// `lfm3_vk_spec_destroy` before the executor.
lfm3_vk_spec_init :: proc(
	s: ^LFM3_Vk_Spec_State,
	exec: ^LFM3_Vk_Executor,
	max_tokens: int,
	max_draft: int = 4,
	disable_gate := false,
) -> (
	err: LFM3_Vk_Error,
) {
	if s == nil || exec == nil || !exec.kernels_ready {
		return .Invalid_Argument
	}
	if max_tokens < NGRAM_MIN_WINDOW || max_draft < 1 || max_draft > LFM3_VK_SPEC_MAX_M - 1 {
		return .Invalid_Argument
	}
	if s.ready {
		return .Invalid_Argument
	}
	steps := max_draft + 1
	if steps > exec.max_batch {
		return .Batch_Too_Large
	}
	cfg := &exec.cfg
	emb := cfg.embedding_length
	s^ = {}
	s.exec = exec
	s.allocator = exec.allocator
	if s.allocator.procedure == nil {
		s.allocator = context.allocator
	}
	s.max_draft = max_draft
	s.gate.enabled = !disable_gate
	defer if err != .None {
		lfm3_vk_spec_destroy(s)
	}

	if !ngram_drafter_init(&s.drafter, max_tokens, max_draft, s.allocator) {
		return .Out_Of_Memory
	}
	if s.gate.enabled && !exec.profile.enabled {
		lfm3_vk_chain_init(exec, &s.plain_chain) or_return
	}

	// The three multi-vector GEMV pipelines, shared by every layer's sets.
	push_size := u32(size_of(Lfm3_Vk_Gemv_M_Params))
	if pipe_err := lfm3_vk_load_pipeline(exec, "lfm3_gemv_m_q4_k.spv", 3, push_size, &s.gemv_m_q4); pipe_err != .None {
		return pipe_err
	}
	projection_names := [Lfm3_Vk_Kernel][4]string{
		.Q4_K = {"gemv_q4_k_m2.spv", "gemv_q4_k_m3.spv", "gemv_q4_k_m4.spv", "gemv_q4_k_m5.spv"},
		.Q5_K = {"gemv_q5_k_m2.spv", "gemv_q5_k_m3.spv", "gemv_q5_k_m4.spv", "gemv_q5_k_m5.spv"},
		.Q6_K = {"gemv_q6_k_m2.spv", "gemv_q6_k_m3.spv", "gemv_q6_k_m4.spv", "gemv_q6_k_m5.spv"},
	}
	q6_lds_names := [4]string{"gemv_q6_k_lds_m2.spv", "gemv_q6_k_lds_m3.spv", "gemv_q6_k_lds_m4.spv", "gemv_q6_k_lds_m5.spv"}
	gate_names := [4]string{"gemv_gate_up_q4_k_m2.spv", "gemv_gate_up_q4_k_m3.spv", "gemv_gate_up_q4_k_m4.spv", "gemv_gate_up_q4_k_m5.spv"}
	conv_names := [4]string{"gemv_conv_q4_k_m2.spv", "gemv_conv_q4_k_m3.spv", "gemv_conv_q4_k_m4.spv", "gemv_conv_q4_k_m5.spv"}
	for width in 2 ..= steps {
		for names, kernel in projection_names {
			lfm3_vk_load_pipeline(exec, names[width - 2], 3, push_size, &s.gemv_m_fixed[kernel][width]) or_return
		}
		lfm3_vk_load_pipeline(exec, q6_lds_names[width - 2], 3, push_size, &s.gemv_q6_lds[width]) or_return
		lfm3_vk_load_pipeline(exec, gate_names[width - 2], 4, push_size, &s.gemv_gate_up[width]) or_return
		lfm3_vk_load_pipeline(exec, conv_names[width - 2], 7, size_of(Lfm3_Vk_In_Proj_Conv_Params), &s.gemv_proj_conv[width]) or_return
	}
	if pipe_err := lfm3_vk_load_pipeline(exec, "lfm3_gemv_m_q5_k.spv", 3, push_size, &s.gemv_m_q5); pipe_err != .None {
		return pipe_err
	}
	if pipe_err := lfm3_vk_load_pipeline(exec, "lfm3_gemv_m_q6_k.spv", 3, push_size, &s.gemv_m_q6); pipe_err != .None {
		return pipe_err
	}

	// Verify staging: the final norm writes `steps` rows here (the executor's
	// `lm_in` holds exactly one) and the LM head writes `steps` logit rows
	// here (the executor's logits buffer holds exactly one). No weight copy.
	lm_in, lm_in_err := vk.create_buffer(&exec.ctx, u64(steps * emb) * u64(size_of(f32)), .Device_Local)
	if lm_in_err != .None {
		return .Buffer_Failed
	}
	s.lm_in_buffer = lm_in
	logits, logits_err := vk.create_buffer(&exec.ctx, u64(steps * cfg.vocab_size) * u64(size_of(f32)), .Device_Local)
	if logits_err != .None {
		return .Buffer_Failed
	}
	s.verify_logits = logits

	// One argmax candidate slot per verify row, padded to the descriptor
	// offset alignment so each row's partials slice starts legally.
	partials_bytes := u64(exec.argmax_groups) * 2 * u64(size_of(u32))
	s.argmax_stride_bytes = lfm3_vk_align_up(partials_bytes, max(exec.binding_alignment, 16))
	partials, partials_err := lfm3_vk_create_cached_buffer(exec, s.argmax_stride_bytes * u64(steps))
	if partials_err != .None {
		return .Buffer_Failed
	}
	s.argmax_slots = partials

	// ShortConv rollback layout, packed in layer order (non-conv layers keep
	// a zero offset and contribute nothing): one block with every ShortConv
	// layer's pre-pass conv_state, and one block with every layer's
	// `steps x 3*emb` bcx rows. Together they replay the exact conv state of
	// any accepted prefix (see the file header).
	s.conv_offsets = make([]u64, len(exec.layers), s.allocator)
	s.bcx_offsets = make([]u64, len(exec.layers), s.allocator)
	if s.conv_offsets == nil || s.bcx_offsets == nil {
		return .Out_Of_Memory
	}
	live_bytes: u64 = 0
	bcx_live_bytes: u64 = 0
	bcx_stride_bytes := u64(steps * 3 * emb) * u64(size_of(f32))
	for layer, index in exec.layers {
		if layer.kind == .ShortConv {
			s.conv_offsets[index] = lfm3_vk_align_up(live_bytes, max(exec.binding_alignment, 16))
			live_bytes = s.conv_offsets[index] + u64(layer.conv_state.rows * layer.conv_state.cols * size_of(f32))
			s.bcx_offsets[index] = lfm3_vk_align_up(bcx_live_bytes, max(exec.binding_alignment, 16))
			bcx_live_bytes = s.bcx_offsets[index] + bcx_stride_bytes
		}
	}
	s.conv_slot_bytes = lfm3_vk_align_up(live_bytes, 16)
	if s.conv_slot_bytes > 0 {
		snapshots, snapshots_err := vk.create_buffer(&exec.ctx, s.conv_slot_bytes, .Device_Local)
		if snapshots_err != .None {
			return .Buffer_Failed
		}
		s.conv_snapshots = snapshots
	}
	if bcx_live_bytes > 0 {
		bcx_snapshots, bcx_err := vk.create_buffer(&exec.ctx, bcx_live_bytes, .Device_Local)
		if bcx_err != .None {
			return .Buffer_Failed
		}
		s.bcx_snapshots = bcx_snapshots
	}

	// One M descriptor set per weight matrix, plus the step-by-step ShortConv
	// sets. Inputs and outputs are the executor's batch activations based at
	// row zero: the GEMV_M kernels address row j at float offset j * cols,
	// which is exactly the token-major layout those tensors already use.
	s.layer_sets = make([]Lfm3_Vk_Spec_Layer_Sets, len(exec.layers), s.allocator)
	if s.layer_sets == nil {
		return .Out_Of_Memory
	}
	acts := &exec.acts
	for layer_index in 0 ..< cfg.block_count {
		layer := &exec.layers[layer_index]
		sets := &s.layer_sets[layer_index]
		switch layer.kind {
		case .ShortConv:
			if make_err := lfm3_vk_spec_make_gemv_m_set(exec, s, &sets.ds_in_proj, layer.shortconv_in_proj, acts.h, acts.bcx); make_err != .None {
				return make_err
			}
			if make_err := lfm3_vk_spec_make_gemv_m_set(exec, s, &sets.ds_out_proj, layer.shortconv_out_proj, acts.q, acts.m); make_err != .None {
				return make_err
			}
			// One rollback set per conv layer: the whole `steps x 3*emb`
			// snapshot block as `bcx` and row zero of the activation arena as
			// `out_value`, so a single M-row dispatch replays any accepted
			// prefix (see `lfm3_vk_spec_restore_conv`).
			bcx_slice := Gpu_Slice {
				buffer = &s.bcx_snapshots,
				offset = s.bcx_offsets[layer_index],
				size   = u64(steps * 3 * emb) * u64(size_of(f32)),
			}
			q_slice := Gpu_Slice {
				buffer = &exec.act_buffer,
				offset = acts.q.offset,
				size   = u64(steps * acts.q.cols) * u64(size_of(f32)),
			}
			if layer.has_fused_in_proj_conv && layer.conv_state.rows > 0 && steps >= 2 {
				history := Gpu_Slice {
					buffer = &s.conv_snapshots,
					offset = s.conv_offsets[layer_index],
					size = u64(layer.conv_state.rows * layer.conv_state.cols) * u64(size_of(f32)),
				}
				lfm3_vk_make_set_into(exec, &s.gemv_proj_conv[2], &sets.ds_proj_conv,
					lfm3_vk_gpu_slice(exec, layer.shortconv_in_proj), lfm3_vk_gpu_slice(exec, acts.h),
					q_slice, lfm3_vk_gpu_slice(exec, layer.conv_state), lfm3_vk_gpu_slice(exec, layer.shortconv_conv),
					bcx_slice, history,
				) or_return
			}
			if make_err := lfm3_vk_make_set_into(
				exec,
				&exec.pipes.shortconv,
				&sets.ds_conv_restore,
				bcx_slice,
				lfm3_vk_gpu_slice(exec, layer.conv_state),
				lfm3_vk_gpu_slice(exec, layer.shortconv_conv),
				q_slice,
			); make_err != .None {
				return make_err
			}
		case .Full_Attn, .SWA_Attn:
			if make_err := lfm3_vk_spec_make_gemv_m_set(exec, s, &sets.ds_q, layer.attn_q, acts.h, acts.q); make_err != .None {
				return make_err
			}
			if make_err := lfm3_vk_spec_make_gemv_m_set(exec, s, &sets.ds_k, layer.attn_k, acts.h, acts.k); make_err != .None {
				return make_err
			}
			if make_err := lfm3_vk_spec_make_gemv_m_set(exec, s, &sets.ds_v, layer.attn_v, acts.h, acts.v); make_err != .None {
				return make_err
			}
			if make_err := lfm3_vk_spec_make_gemv_m_set(exec, s, &sets.ds_gate, layer.attn_gate, acts.h, acts.attn_gate); make_err != .None {
				return make_err
			}
			if make_err := lfm3_vk_spec_make_gemv_m_set(exec, s, &sets.ds_attn_out, layer.attn_output, acts.attn_out, acts.m); make_err != .None {
				return make_err
			}
		}
		if make_err := lfm3_vk_spec_make_gemv_m_set(exec, s, &sets.ds_ffn_gate, layer.ffn_gate, acts.h2, acts.gate); make_err != .None {
			return make_err
		}
		if make_err := lfm3_vk_spec_make_gemv_m_set(exec, s, &sets.ds_ffn_up, layer.ffn_up, acts.h2, acts.up); make_err != .None {
			return make_err
		}
		if layer.has_fused_gate_up && steps >= 2 {
			lfm3_vk_make_set_into(exec, &s.gemv_gate_up[2], &sets.ds_gate_up,
				lfm3_vk_gpu_slice(exec, layer.ffn_gate), lfm3_vk_gpu_slice(exec, acts.h2),
				lfm3_vk_gpu_slice(exec, acts.buf), lfm3_vk_gpu_slice(exec, layer.ffn_up),
			) or_return
		}
		if make_err := lfm3_vk_spec_make_gemv_m_set(exec, s, &sets.ds_ffn_down, layer.ffn_down, acts.buf, acts.m2); make_err != .None {
			return make_err
		}
	}

	// Final norm over all verify rows into the staging buffer (the executor's
	// own final-norm set is bound to a single row at a dynamic offset).
	lm_in_slice := Gpu_Slice{buffer = &s.lm_in_buffer, offset = 0, size = u64(steps * emb) * u64(size_of(f32))}
	final_parts := []Gpu_Slice {
		{buffer = &exec.act_buffer, offset = exec.final_x.offset, size = u64(steps * emb) * u64(size_of(f32))},
		{buffer = &exec.act_buffer, offset = exec.final_x.offset, size = u64(steps * emb) * u64(size_of(f32))},
		lfm3_vk_gpu_slice(exec, exec.output_norm),
		lm_in_slice,
	}
	if make_err := lfm3_vk_make_set_into(exec, &exec.pipes.rms_norm, &s.ds_final_norm, ..final_parts); make_err != .None {
		return make_err
	}

	// LM head: the tied embedding matrix through the GEMV_M pipeline matching
	// its dtype, writing all `steps` logit rows into the verify buffer.
	lm_kernel, lm_supported := lfm3_vk_kernel(exec.token_embd.dtype)
	if !lm_supported {
		return .Weights_Load
	}
	if make_err := lfm3_vk_make_set_into(
		exec,
		lfm3_vk_spec_gemv_m_pipeline(s, lm_kernel),
		&s.ds_lm_head,
		lfm3_vk_gpu_slice(exec, exec.token_embd),
		lm_in_slice,
		lfm3_vk_host_slice(&s.verify_logits),
	); make_err != .None {
		return make_err
	}

	// One argmax set per verify row: logits row `step` into candidate slot
	// `step`. The verify buffer is device-local, exactly like the executor's
	// own logits buffer, so the argmax reads it at VRAM speed.
	s.ds_argmax = make([]vulkan.DescriptorSet, steps, s.allocator)
	if s.ds_argmax == nil {
		return .Out_Of_Memory
	}
	for step in 0 ..< steps {
		logits_slice := Gpu_Slice {
			buffer = &s.verify_logits,
			offset = u64(step * cfg.vocab_size) * u64(size_of(f32)),
			size   = u64(cfg.vocab_size) * u64(size_of(f32)),
		}
		partials_slice := Gpu_Slice {
			buffer = &s.argmax_slots,
			offset = u64(step) * s.argmax_stride_bytes,
			size   = partials_bytes,
		}
		if make_err := lfm3_vk_make_set_into(exec, &exec.pipes.argmax, &s.ds_argmax[step], logits_slice, partials_slice); make_err != .None {
			return make_err
		}
	}

	s.draft = make([]i32, max_draft, s.allocator)
	s.inputs = make([]i32, steps, s.allocator)
	s.targets = make([]i32, steps, s.allocator)
	if s.draft == nil || s.inputs == nil || s.targets == nil {
		return .Out_Of_Memory
	}

	s.ready = true
	return .None
}

// lfm3_vk_spec_destroy releases the drafter, pipelines, buffers and host
// scratch. The descriptor sets belong to the executor's pool and die with it,
// so the spec state must be destroyed before (or with) the executor that
// created it. A zeroed state and a second call are no-ops.
lfm3_vk_spec_destroy :: proc(s: ^LFM3_Vk_Spec_State) {
	if s == nil {
		return
	}
	allocator := s.allocator
	if allocator.procedure == nil {
		allocator = context.allocator
	}
	lfm3_vk_chain_destroy(s.exec, &s.plain_chain)
	if s.exec != nil && s.exec.ctx.device != nil {
		ctx := &s.exec.ctx
		vk.destroy_compute_pipeline(ctx, &s.gemv_m_q4)
		for &widths in s.gemv_m_fixed {
			for &pipeline in widths {
				vk.destroy_compute_pipeline(ctx, &pipeline)
			}
		}
		for &pipeline in s.gemv_q6_lds {
			vk.destroy_compute_pipeline(ctx, &pipeline)
		}
		for &pipeline in s.gemv_gate_up {
			vk.destroy_compute_pipeline(ctx, &pipeline)
		}
		for &pipeline in s.gemv_proj_conv {
			vk.destroy_compute_pipeline(ctx, &pipeline)
		}
		vk.destroy_compute_pipeline(ctx, &s.gemv_m_q5)
		vk.destroy_compute_pipeline(ctx, &s.gemv_m_q6)
		vk.destroy_buffer(ctx, &s.lm_in_buffer)
		vk.destroy_buffer(ctx, &s.verify_logits)
		vk.destroy_buffer(ctx, &s.argmax_slots)
		vk.destroy_buffer(ctx, &s.conv_snapshots)
		vk.destroy_buffer(ctx, &s.bcx_snapshots)
	}
	ngram_drafter_destroy(&s.drafter)
	if len(s.layer_sets) > 0 {
		delete(s.layer_sets, allocator)
	}
	if len(s.ds_argmax) > 0 {
		delete(s.ds_argmax, allocator)
	}
	if len(s.conv_offsets) > 0 {
		delete(s.conv_offsets, allocator)
	}
	if len(s.bcx_offsets) > 0 {
		delete(s.bcx_offsets, allocator)
	}
	if len(s.draft) > 0 {
		delete(s.draft, allocator)
	}
	if len(s.inputs) > 0 {
		delete(s.inputs, allocator)
	}
	if len(s.targets) > 0 {
		delete(s.targets, allocator)
	}
	s^ = {}
}

// ---------------------------------------------------------------------------
// Recording
// ---------------------------------------------------------------------------

// lfm3_vk_spec_barrier_to_transfer publishes the state arena and snapshots
// to the transfer stage before copying ShortConv state.
@(private)
lfm3_vk_spec_barrier_to_transfer :: proc(command: ^vk.Command) {
	barrier := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_WRITE, .TRANSFER_WRITE},
		dstAccessMask = {.TRANSFER_READ},
	}
	vulkan.CmdPipelineBarrier(
		command.buffer,
		{.COMPUTE_SHADER, .TRANSFER},
		{.TRANSFER},
		{},
		1,
		&barrier,
		0,
		nil,
		0,
		nil,
	)
}

// lfm3_vk_spec_barrier_from_transfer publishes a snapshot copy before the
// next ShortConv step reads the conv state again.
@(private)
lfm3_vk_spec_barrier_from_transfer :: proc(command: ^vk.Command) {
	barrier := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.TRANSFER_WRITE},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	vulkan.CmdPipelineBarrier(
		command.buffer,
		{.TRANSFER},
		{.COMPUTE_SHADER},
		{},
		1,
		&barrier,
		0,
		nil,
		0,
		nil,
	)
}

// lfm3_vk_spec_copy records one buffer-to-buffer region copy.
@(private)
lfm3_vk_spec_copy :: proc(
	command: ^vk.Command,
	dst, src: vulkan.Buffer,
	size, dst_offset, src_offset: u64,
) {
	region := vulkan.BufferCopy {
		srcOffset = vulkan.DeviceSize(src_offset),
		dstOffset = vulkan.DeviceSize(dst_offset),
		size      = vulkan.DeviceSize(size),
	}
	vulkan.CmdCopyBuffer(command.buffer, src, dst, 1, &region)
}

// lfm3_vk_spec_dispatch_gemv_m issues one multi-vector GEMV: the weight
// matrix is streamed once and applied to the first `m` activation rows. The
// dispatch plan (lanes per row, rows per workgroup) is the plain GEMV plan,
// which is what makes each column bitwise identical to an M=1 GEMV.
@(private)
lfm3_vk_spec_dispatch_gemv_m :: proc(
	s: ^LFM3_Vk_Spec_State,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
	weight: Gpu_Tensor,
	m: int,
) {
	kernel, supported := lfm3_vk_kernel(weight.dtype)
	ensure(supported, "weight dtype has no multi-vector GEMV kernel")
	ensure(m >= 1 && m <= LFM3_VK_SPEC_MAX_M, "verify width outside the GEMV_M column bound")
	pipeline := lfm3_vk_spec_gemv_m_pipeline(s, kernel)
	plan, groups := lfm3_vk_gemv_plan(weight.rows, weight.cols, LFM3_VK_GEMV_ROWS_PER_LANE)
	if kernel == .Q6_K && weight.cols % 256 == 0 && weight.rows >= 1024 && s.gemv_q6_lds[m].pipeline != 0 {
		pipeline = &s.gemv_q6_lds[m]
		groups = u32((weight.rows + 15) / 16)
	} else if s.gemv_m_fixed[kernel][m].pipeline != 0 {
		pipeline = &s.gemv_m_fixed[kernel][m]
	}
	params := Lfm3_Vk_Gemv_M_Params {
		n                  = plan.n,
		k                  = plan.k,
		output_offset      = plan.output_offset,
		lanes_per_row_log2 = plan.lanes_per_row_log2,
		m                  = u32(m),
		x_offset           = 0,
	}
	vk.cmd_bind_pipeline(command, pipeline)
	lfm3_vk_bind_set(command, set)
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	vk.cmd_dispatch(command, groups, read_bytes = weight.bytes)
}

// lfm3_vk_spec_dispatch_argmax_row reduces verify logits row `step` with that
// row's own descriptor set, leaving its candidates in slot `step`.
@(private)
lfm3_vk_spec_dispatch_argmax_row :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	set: vulkan.DescriptorSet,
) {
	params := Lfm3_Vk_Argmax_Params {
		count  = u32(ex.cfg.vocab_size),
		groups = u32(ex.argmax_groups),
		stride = u32(LFM3_VK_ARGMAX_LANES * LFM3_VK_ARGMAX_PER_THREAD),
	}
	vk.cmd_bind_pipeline(command, &ex.pipes.argmax)
	lfm3_vk_bind_set(command, set)
	vk.cmd_push_constants(command, &ex.pipes.argmax, &params, size_of(params))
	vk.cmd_dispatch(command, u32(ex.argmax_groups))
}

// lfm3_vk_spec_record_verify records a slice of the M-row verifier trunk.
@(private)
lfm3_vk_spec_record_verify :: proc(
	ex: ^LFM3_Vk_Executor,
	spec: ^LFM3_Vk_Spec_State,
	command: ^vk.Command,
	m: int,
	pos: int,
	first_layer, end_layer: int,
) {
	cfg := &ex.cfg
	ff := cfg.feed_forward_length

	if first_layer == 0 {
		lfm3_vk_dispatch_embed(ex, command, m)
	}
	vk.cmd_barrier_compute(command)

	for layer_index in first_layer ..< end_layer {
		layer := &ex.layers[layer_index]
		sets := &spec.layer_sets[layer_index]

		if layer_index == 0 {
			lfm3_vk_dispatch_norm(ex, command, layer.ds_norm, m)
			vk.cmd_barrier_compute(command)
		}

		switch layer.kind {
		case .ShortConv:
			if m >= 2 && sets.ds_proj_conv != 0 {
				pipeline := &spec.gemv_proj_conv[m]
				params, groups := lfm3_vk_in_proj_conv_plan(cfg.embedding_length, layer.shortconv_in_proj.cols, cfg.shortconv_l_cache)
				vk.cmd_bind_pipeline(command, pipeline)
				lfm3_vk_bind_set(command, sets.ds_proj_conv)
				vk.cmd_push_constants(command, pipeline, &params, size_of(params))
				vk.cmd_dispatch(command, groups, read_bytes = layer.shortconv_in_proj.bytes + layer.shortconv_conv.bytes)
			} else {
				lfm3_vk_spec_dispatch_gemv_m(spec, command, sets.ds_in_proj, layer.shortconv_in_proj, m)
				vk.cmd_barrier_compute(command)
				if spec.conv_snapshots.handle != 0 && spec.bcx_snapshots.handle != 0 {
					lfm3_vk_spec_barrier_to_transfer(command)
					lfm3_vk_spec_copy(
						command,
						spec.bcx_snapshots.handle,
						ex.act_buffer.handle,
						u64(m * 3 * cfg.embedding_length) * u64(size_of(f32)),
						spec.bcx_offsets[layer_index],
						ex.acts.bcx.offset,
					)
					state_size := u64(layer.conv_state.rows * layer.conv_state.cols * size_of(f32))
					if state_size > 0 {
						lfm3_vk_spec_copy(
							command,
							spec.conv_snapshots.handle,
							ex.state_buffer.handle,
							state_size,
							spec.conv_offsets[layer_index],
							layer.conv_state.offset,
						)
					}
					lfm3_vk_spec_barrier_from_transfer(command)
					vk.cmd_barrier_compute(command)
				}
				lfm3_vk_dispatch_conv(ex, command, layer.ds_conv, m)
			}
			vk.cmd_barrier_compute(command)
			lfm3_vk_spec_dispatch_gemv_m(spec, command, sets.ds_out_proj, layer.shortconv_out_proj, m)
			vk.cmd_barrier_compute(command)
		case .Full_Attn, .SWA_Attn:
			lfm3_vk_spec_dispatch_gemv_m(spec, command, sets.ds_q, layer.attn_q, m)
			lfm3_vk_spec_dispatch_gemv_m(spec, command, sets.ds_k, layer.attn_k, m)
			lfm3_vk_spec_dispatch_gemv_m(spec, command, sets.ds_v, layer.attn_v, m)
			lfm3_vk_spec_dispatch_gemv_m(spec, command, sets.ds_gate, layer.attn_gate, m)
			vk.cmd_barrier_compute(command)

			lfm3_vk_dispatch_qk_norm(ex, command, layer, m, pos)
			vk.cmd_barrier_compute(command)
			if pos + 1 >= LFM3_VK_ATTN_SPLIT_MIN_KEYS &&
			   u32(m) <= ex.ctx.caps.max_compute_workgroup_count[2] &&
			   lfm3_vk_attn_split_layer(ex, layer) {
				lfm3_vk_dispatch_attn_split(ex, command, layer, pos, m)
			} else {
				lfm3_vk_dispatch_attn(ex, command, layer, m, pos)
			}
			vk.cmd_barrier_compute(command)
			lfm3_vk_spec_dispatch_gemv_m(spec, command, sets.ds_attn_out, layer.attn_output, m)
			vk.cmd_barrier_compute(command)
		}

		lfm3_vk_dispatch_res_norm(ex, command, layer.ds_res_mid, m, layer.has_post_attention_norm, true)
		vk.cmd_barrier_compute(command)

		if m >= 2 && sets.ds_gate_up != 0 {
			pipeline := &spec.gemv_gate_up[m]
			plan, groups := lfm3_vk_gemv_plan(ff, layer.ffn_gate.cols, LFM3_VK_GEMV_FUSED_ROWS_PER_LANE)
			params := Lfm3_Vk_Gemv_M_Params{n = plan.n, k = plan.k, lanes_per_row_log2 = plan.lanes_per_row_log2, m = u32(m)}
			vk.cmd_bind_pipeline(command, pipeline)
			lfm3_vk_bind_set(command, sets.ds_gate_up)
			vk.cmd_push_constants(command, pipeline, &params, size_of(params))
			vk.cmd_dispatch(command, groups, read_bytes = layer.ffn_gate.bytes + layer.ffn_up.bytes)
		} else {
			lfm3_vk_spec_dispatch_gemv_m(spec, command, sets.ds_ffn_gate, layer.ffn_gate, m)
			lfm3_vk_spec_dispatch_gemv_m(spec, command, sets.ds_ffn_up, layer.ffn_up, m)
			vk.cmd_barrier_compute(command)
			lfm3_vk_dispatch_swiglu(ex, command, layer.ds_swiglu, m * ff)
		}
		vk.cmd_barrier_compute(command)

		lfm3_vk_spec_dispatch_gemv_m(spec, command, sets.ds_ffn_down, layer.ffn_down, m)
		vk.cmd_barrier_compute(command)

		lfm3_vk_dispatch_res_norm(
			ex,
			command,
			layer.ds_res_tail,
			m,
			layer.has_post_ffw_norm,
			layer_index + 1 < cfg.block_count,
		)
		vk.cmd_barrier_compute(command)
	}
}

@(private)
lfm3_vk_spec_record_head :: proc(
	ex: ^LFM3_Vk_Executor,
	spec: ^LFM3_Vk_Spec_State,
	command: ^vk.Command,
	m: int,
) {
	vk.cmd_barrier_compute(command)
	lfm3_vk_dispatch_norm(ex, command, spec.ds_final_norm, m)
	vk.cmd_barrier_compute(command)

	lfm3_vk_spec_dispatch_gemv_m(spec, command, spec.ds_lm_head, ex.token_embd, m)
	vk.cmd_barrier_compute(command)

	for step in 0 ..< m {
		lfm3_vk_spec_dispatch_argmax_row(ex, command, spec.ds_argmax[step])
	}
	vk.cmd_barrier_host_read(command)
}

// lfm3_vk_spec_finish_slot reduces one verify row's argmax candidates on the
// host exactly like `lfm3_vk_forward_token_argmax`: ordered-bit keys compare
// as unsigned integers, ascending scan breaks ties toward the lowest token
// index.
@(private)
lfm3_vk_spec_finish_slot :: proc(ex: ^LFM3_Vk_Executor, spec: ^LFM3_Vk_Spec_State, step: int) -> i32 {
	groups := ex.argmax_groups
	base := step * int(spec.argmax_stride_bytes) / size_of(u32)
	partials := (cast([^]u32)spec.argmax_slots.mapped)[base:base + groups * 2]
	best_key := u32(0)
	best_index := u32(0)
	for group in 0 ..< groups {
		key := partials[group * 2 + 0]
		if key > best_key {
			best_key = key
			best_index = partials[group * 2 + 1]
		}
	}
	return i32(best_index)
}

// lfm3_vk_spec_verify feeds `inputs` at positions `pos ..< pos + len(inputs)`
// as one M-row forward in a single submission and writes each row's greedy
// argmax into `out_targets`. `out_targets[i]` is the target's token after the
// first i inputs beyond the first — the layout `spec_verify_greedy` expects.
@(private)
lfm3_vk_spec_verify :: proc(
	ex: ^LFM3_Vk_Executor,
	spec: ^LFM3_Vk_Spec_State,
	inputs: []i32,
	pos: int,
	out_targets: []i32,
) -> LFM3_Vk_Error {
	ensure(len(out_targets) == len(inputs), "one target per verify input")
	ensure(len(inputs) >= 1 && len(inputs) <= spec.max_draft + 1, "verify width exceeds allocated draft columns")
	lfm3_vk_validate_forward(ex, len(inputs), pos) or_return
	if ex.token_buffer.mapped == nil {
		return .Transfer_Failed
	}
	ids := (cast([^]u32)ex.token_buffer.mapped)[:len(inputs)]
	for token, step in inputs {
		ids[step] = u32(token)
	}

	// One submission for the whole verify window. A recorded round is ~20 ms of
	// GPU work at M=5, well inside both profiles' submission limits, and the
	// per-4-layer fence pair this replaces cost about 0.4 ms each. The greedy
	// chain amortizes its host gap over eight tokens; a speculative round
	// cannot, so the round must reach the GPU as one unit.
	slot := ex.active_slot
	command, command_err := lfm3_vk_cmd_begin(ex, slot)
	if command_err != .None {
		return command_err
	}
	lfm3_vk_spec_record_verify(ex, spec, &command, len(inputs), pos, 0, ex.cfg.block_count)
	lfm3_vk_spec_record_head(ex, spec, &command, len(inputs))
	if submit_err := lfm3_vk_submit_async(ex, slot); submit_err != .None {
		return submit_err
	}
	if wait_err := lfm3_vk_wait(ex, slot, label = "LFM3 draft verify"); wait_err != .None {
		return wait_err
	}
	ex.recorded_slot = -1
	ex.active_slot = slot ~ 1

	for step in 0 ..< len(inputs) {
		out_targets[step] = lfm3_vk_spec_finish_slot(ex, spec, step)
	}
	return .None
}

// lfm3_vk_spec_restore_conv rolls every ShortConv layer back to the state
// after the first `accepted + 1` verify inputs: it restores each layer's
// pre-pass conv state, then replays the conv in one dispatch over the snapshotted
// bcx rows `0 ..= accepted`. The replay runs the same per-token kernel loop
// as the M-row conv, so the restored state is bit-identical. KV needs no
// restore: rewinding the position abandons the rejected suffix, which causal
// attention never reads again.
@(private)
lfm3_vk_spec_restore_conv :: proc(
	ex: ^LFM3_Vk_Executor,
	spec: ^LFM3_Vk_Spec_State,
	accepted: int,
) -> LFM3_Vk_Error {
	written := accepted + 1
	if spec.conv_snapshots.handle == 0 || spec.bcx_snapshots.handle == 0 {
		return .None
	}
	slot := ex.active_slot
	command, command_err := lfm3_vk_cmd_begin(ex, slot)
	if command_err != .None {
		return command_err
	}
	lfm3_vk_spec_barrier_to_transfer(&command)
	for layer, index in ex.layers {
		if layer.kind != .ShortConv {
			continue
		}
		size := u64(layer.conv_state.rows * layer.conv_state.cols * size_of(f32))
		if size == 0 {
			continue
		}
		lfm3_vk_spec_copy(
			&command,
			ex.state_buffer.handle,
			spec.conv_snapshots.handle,
			size,
			layer.conv_state.offset,
			spec.conv_offsets[index],
		)
	}
	lfm3_vk_spec_barrier_from_transfer(&command)
	vk.cmd_barrier_compute(&command)
	for layer_index in 0 ..< len(ex.layers) {
		layer := &ex.layers[layer_index]
		if layer.kind != .ShortConv {
			continue
		}
		// One M-row dispatch over the snapshot rows `0 ..< written` leaves the
		// same state as feeding those tokens one at a time: the conv kernel
		// loops tokens in-register over the same per-channel state. `written`
		// is `accepted + 1`, at most `steps`.
		sets := &spec.layer_sets[layer_index]
		lfm3_vk_dispatch_conv(ex, &command, sets.ds_conv_restore, written)
		vk.cmd_barrier_compute(&command)
	}
	if submit_err := lfm3_vk_submit_async(ex, slot); submit_err != .None {
		return submit_err
	}
	if wait_err := lfm3_vk_wait(ex, slot); wait_err != .None {
		return wait_err
	}
	ex.recorded_slot = -1
	ex.active_slot = slot ~ 1
	return .None
}

// ---------------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------------

// lfm3_vk_generate_speculative greedily generates up to `len(out_tokens)`
// tokens with n-gram speculative decoding and returns how many were written.
//
// The executor must already hold the prompt's state ending just before
// `start_pos` (the caller prefills it); `first_token` is fed at `start_pos` —
// typically the prefill's argmax. `prompt` is ingested into the drafter only
// (plus `first_token`), so it should be the token sequence the executor
// prefilled. Each step drafts with the drafter, falls back to plain decoding
// when there is no draft, and otherwise
// verifies `[cur, drafts...]` as one M-row forward, commits the accepted
// prefix plus the target's bonus token, restores the exact ShortConv state on
// a partial rejection and ingests the committed tokens into the drafter.
//
// The token stream matches pure M=1 greedy decoding — the tests pin 0 token
// differences. `eos_token` stops generation after the token that equals it is
// written; a negative value disables the check. On an error the tokens
// written so far stay valid and are counted in `generated`, but the
// executor's decode state has advanced past them. `stats` accumulates
// acceptance over the call: steps, drafted and accepted counts, committed
// tokens, acceptance rate and average tokens per step (E[L]).
lfm3_vk_generate_speculative :: proc(
	ex: ^LFM3_Vk_Executor,
	spec: ^LFM3_Vk_Spec_State,
	prompt: []i32,
	first_token: i32,
	start_pos: int,
	out_tokens: []i32,
	eos_token: i32 = -1,
	alternate_stop: i32 = -1,
) -> (
	generated: int,
	stats: Spec_Stats,
	err: LFM3_Vk_Error,
) {
	if len(out_tokens) == 0 || start_pos < 0 {
		return 0, {}, .Invalid_Argument
	}
	if begin_err := lfm3_vk_spec_begin(ex, spec, prompt, first_token); begin_err != .None {
		return 0, {}, begin_err
	}
	stop_tokens := [2]i32{eos_token, alternate_stop}
	pos := start_pos
	cur := first_token
	for generated < len(out_tokens) && pos < ex.max_seq {
		written, stop, step_err := lfm3_vk_spec_round(ex, spec, cur, pos, out_tokens[generated:], stop_tokens[:], &stats)
		if step_err != .None {
			return generated, stats, step_err
		}
		generated += written
		if stop {
			break
		}
		cur = out_tokens[generated - 1]
		pos += written
	}
	return generated, stats, .None
}

lfm3_vk_spec_begin :: proc(
	ex: ^LFM3_Vk_Executor,
	spec: ^LFM3_Vk_Spec_State,
	prompt: []i32,
	first_token: i32,
) -> LFM3_Vk_Error {
	if ex == nil || spec == nil || spec.exec != ex || !spec.ready || !ex.kernels_ready {
		return .Invalid_Argument
	}
	if first_token < 0 || u64(first_token) >= u64(ex.cfg.vocab_size) || spec.argmax_slots.mapped == nil {
		return .Invalid_Argument
	}
	for token in prompt {
		if token < 0 || u64(token) >= u64(ex.cfg.vocab_size) {
			return .Invalid_Argument
		}
	}
	ngram_drafter_reset(&spec.drafter)
	spec.gate = {enabled = spec.gate.enabled}
	spec.plain_chain.token_ns = 0
	ngram_drafter_ingest(&spec.drafter, prompt)
	ngram_drafter_ingest(&spec.drafter, []i32{first_token})
	return .None
}

lfm3_vk_spec_round :: proc(
	ex: ^LFM3_Vk_Executor,
	spec: ^LFM3_Vk_Spec_State,
	token: i32,
	pos: int,
	out_tokens: []i32,
	stop_tokens: []i32,
	stats: ^Spec_Stats,
) -> (written: int, stop: bool, err: LFM3_Vk_Error) {
	if ex == nil || spec == nil || spec.exec != ex || !spec.ready ||
	   len(out_tokens) == 0 || pos < 0 || pos >= ex.max_seq ||
	   token < 0 || u64(token) >= u64(ex.cfg.vocab_size) {
		return 0, false, .Invalid_Argument
	}
	draft_limit := min(spec.max_draft, len(out_tokens) - 1, ex.max_seq - pos - 1)
	round_start := time.tick_now()
	draft_len := 0
	if !lfm3_vk_spec_gate_paused(&spec.gate) && draft_limit > 0 {
		chosen := lfm3_vk_spec_gate_draft_len(&spec.gate, draft_limit)
		if chosen > 0 {
			draft_len = ngram_drafter_draft(&spec.drafter, spec.draft[:chosen])
		} else {
			lfm3_vk_spec_gate_decline(&spec.gate)
		}
	}
	if draft_len == 0 {
		return lfm3_vk_spec_plain(ex, spec, token, pos, out_tokens, stop_tokens, stats)
	}
	draft := spec.draft[:draft_len]
	inputs := spec.inputs[:draft_len + 1]
	inputs[0] = token
	copy(inputs[1:], draft)
	targets := spec.targets[:len(inputs)]
	if verify_err := lfm3_vk_spec_verify(ex, spec, inputs, pos, targets); verify_err != .None {
		return 0, false, verify_err
	}
	result := spec_verify_greedy(draft, targets)
	accepted: int
	written, accepted, stop = lfm3_vk_spec_eos_truncate(draft, result, stop_tokens)
	if written - 1 < draft_len {
		if restore_err := lfm3_vk_spec_restore_conv(ex, spec, written - 1); restore_err != .None {
			return 0, false, restore_err
		}
	}
	result.accepted_count = accepted
	result.committed_len = written
	spec_stats_record(stats, draft_len, result)
	copy(out_tokens, draft[:accepted])
	if written > accepted {
		out_tokens[accepted] = result.bonus_token
	}
	ngram_drafter_ingest(&spec.drafter, out_tokens[:written])
	if !stop {
		lfm3_vk_spec_gate_record_round(&spec.gate, draft_len, result.accepted_count, f64(time.tick_since(round_start)))
	}
	return written, stop, .None
}

@(private)
lfm3_vk_spec_plain :: proc(
	ex: ^LFM3_Vk_Executor,
	spec: ^LFM3_Vk_Spec_State,
	token: i32,
	pos: int,
	out_tokens, stop_tokens: []i32,
	stats: ^Spec_Stats,
) -> (written: int, stop: bool, err: LFM3_Vk_Error) {
	started := time.tick_now()
	if spec.plain_chain.ready {
		profile := Execution_Profile.Balanced if ex.ctx.low_priority else Execution_Profile.Performance
		steps := lfm3_vk_chain_steps(profile)
		limit := min(steps, len(out_tokens))
		written, err = lfm3_vk_forward_greedy_chain_stops(
			ex, &spec.plain_chain, token, pos, out_tokens[:limit], stop_tokens, steps,
		)
		if err != .None {
			return 0, false, err
		}
	} else {
		next, step_err := lfm3_vk_forward_token_argmax(ex, u32(token), pos)
		if step_err != .None {
			return 0, false, step_err
		}
		out_tokens[0] = i32(next)
		written = 1
	}
	stop = lfm3_vk_is_stop_token(out_tokens[written - 1], stop_tokens)
	if !stop {
		lfm3_vk_spec_gate_record_m1(&spec.gate, f64(time.tick_since(started)) / f64(written))
		lfm3_vk_spec_gate_consume_pause(&spec.gate, written)
	}
	stats.steps += written - 1
	spec_stats_record(stats, 0, {committed_len = written})
	ngram_drafter_ingest(&spec.drafter, out_tokens[:written])
	return written, stop, .None
}

// lfm3_vk_spec_eos_truncate returns how many tokens of a verified block to
// write, how many of those are accepted draft tokens, and whether generation
// stops. An EOS inside the accepted drafts is kept as the last written token
// and the bonus token is skipped, so it is never overwritten.
@(private)
lfm3_vk_spec_eos_truncate :: proc(
	draft: []i32,
	result: Spec_Verify_Result,
	stop_tokens: []i32,
) -> (
	written, written_accepted: int,
	stop: bool,
) {
	written = result.committed_len
	written_accepted = result.accepted_count
	for j in 0 ..< result.accepted_count {
		if lfm3_vk_is_stop_token(draft[j], stop_tokens) {
			return j + 1, j + 1, true
		}
	}
	stop = lfm3_vk_is_stop_token(result.bonus_token, stop_tokens)
	return
}
