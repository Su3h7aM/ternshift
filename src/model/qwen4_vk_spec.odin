package model

import cpu "../cpu"
import tensor "../tensor"
import "core:mem"
import "core:time"

// Lossless Qwen4 Vulkan speculative decoding (QW4-I5): an n-gram drafter and
// the GPU blk.40 MTP drafter share one verification loop over the hybrid
// executor's batched trunk (`qwen4_vk_hybrid_batch.odin`, `M = 2..5`) with
// exact rollback.
//
// Drafting priority per step:
//   1. N-gram (`spec_ngram.odin`, about 0.144 us/draft, no weights, no
//      allocation): copies the continuation of the most recent earlier
//      occurrence of the current order 2..4 suffix, up to
//      `max_draft_ngram` tokens (at most 4). Best on code, RAG and structured
//      text, where the continuation usually repeats verbatim.
//   2. GPU blk.40 MTP (`qwen4_mtp_vk.odin`), only when the n-gram drafter has
//      no match: one fast greedy draft (`K = 1`, GPU argmax, no logits or
//      residual copy) by default, or a chained `K = 2` when configured. The
//      first draft consumes the committed trunk hidden state seeded from the
//      previous verification (`h_trunk` row of the last fed token) plus the
//      embedding of the token about to be fed; a chained draft consumes the
//      previous draft's `h_nextn`. Either the exact full-vocabulary head or a
//      caller-sized shortlist (`mtp_shortlist_capacity`, rebuilt per draft
//      from the recent committed tokens plus the chain input).
//
// Verification is exact greedy speculative decoding: verify
// `[cur, drafts...]` with `qwen4_vk_hybrid_verify_batch`, accept the
// matching draft prefix plus the target's bonus/correction token
// (`accepted + 1` emitted tokens, `spec_verify_greedy`), then
// `qwen4_vk_hybrid_commit_or_rollback` settles the fed prefix (`cur` plus
// the accepted drafts). On the GPU trunk the verify itself records the
// post-token-0 snapshot, so full acceptance commits for free (the verified
// end state is bit-identical to replaying the whole window — same batch
// grouping); partial acceptance restores the base snapshot and replays the
// committed prefix in that same grouping, without logits. Recurrent/conv/
// PLE state and the KV/indexer cells stay bit-identical to the pinned
// replay. An adaptive SpecGate (on by default,
// `disable_adaptive_gate` to turn off) watches the emitted-per-cost gain
// online and pauses or shrinks drafting on exponential backoff when
// verification stops paying. The MTP cursor is
// rewound with `qwen4_mtp_vk_rewind` to the committed draft count, so the
// rejected blk.40 suffix is overwritten by the next draft before it can be
// read. The committed `h_trunk` row seeds the next MTP draft. The emitted
// token stream is therefore identical to pure `M=1` greedy decoding; the
// tests pin 0 token differences.
//
// Residency: the MTP drafter borrows the executor's device-resident
// `output.weight` (and its Vulkan context) whenever the GPU trunk uploaded
// one in Q6_K (`Qwen4_Vk_Spec_State.shared_output`), so Track B pays no
// second LM-head copy. Otherwise the drafter uploads and owns its head; the
// delta is reported by `qwen4_vk_spec_vram_delta_bytes`. The remaining MTP
// cost is the blk.40 dense weights plus caches (about 40 MiB at the 35B
// geometry), and the hybrid snapshot buffers are already inside the batch
// reserve the executor layout holds back.
//
// The executor must already hold the prompt's state: the caller prefills it
// (reset + `qwen4_vk_hybrid_forward_batch` or the sequential driver, which
// leaves `state.res_hc` holding the last prompt token's trunk hidden state
// and `state.pos == start_pos`), and `first_token` — usually the prefill's
// argmax — is fed at `start_pos`. Destroy the spec state before (or with)
// the executor: the snapshot buffers were allocated through it and the MTP
// drafter may borrow its context and output buffer.

QWEN4_VK_SPEC_MAX_DRAFT_NGRAM :: 4

// QWEN4_VK_SPEC_MAX_DRAFT_MTP caps the chained blk.40 draft. `K=1` is the
// primary configuration; `K=2` and `K=3` are available to callers that measure them.
QWEN4_VK_SPEC_MAX_DRAFT_MTP :: 3

// QWEN4_VK_SPEC_MAX_DRAFT is the largest draft the verify window holds:
// `M = draft + 1 <= QWEN4_VK_HYBRID_BATCH_MAX_VERIFY`.
QWEN4_VK_SPEC_MAX_DRAFT :: QWEN4_VK_HYBRID_BATCH_MAX_VERIFY - 1

QWEN4_VK_SPEC_DEFAULT_NGRAM_WINDOW :: 4096

QWEN4_VK_SPEC_RECENT_TOKENS :: 32

// Qwen4_Vk_Spec_Error is the closed set of speculative-loop failures. The
// underlying hybrid/MTP error is kept on the state for diagnosis.
Qwen4_Vk_Spec_Error :: enum {
	None,
	Invalid_Argument,
	Out_Of_Memory,
	Hybrid,
	Mtp,
}

// Qwen4_Vk_Spec_Options toggles the two lossless drafters.
//
// Zero `max_draft_ngram` means 4 and zero `max_draft_mtp` means 1 when the
// corresponding drafter is enabled; zero `ngram_window` means 4096 tokens.
// Zero `mtp_shortlist_capacity` selects the exact full-vocabulary MTP head;
// a positive value bounds the shortlist the GPU head computes (larger values
// are clamped to the vocabulary). Disabling both drafters is legal and
// reduces the loop to the verified `M=1` fallback, which is how the tests
// pin the baseline.
Qwen4_Vk_Spec_Options :: struct {
	enable_ngram:           bool,
	enable_mtp:             bool,
	max_draft_ngram:        int,
	max_draft_mtp:          int,
	mtp_shortlist_capacity: int,
	ngram_window:           int,
	// disable_adaptive_gate turns off the SpecGate governor (enabled by
	// default): drafting is never paused or shrunk no matter how the
	// measured verify cost compares to an M=1 step.
	disable_adaptive_gate:  bool,
}

// Qwen4_Vk_Spec_Source names which drafter proposed a step's drafts.
Qwen4_Vk_Spec_Source :: enum {
	None,
	Ngram,
	Mtp,
}

// Qwen4_Vk_Spec_Stats wraps the shared `Spec_Stats` accounting with the
// per-source breakdown. `core.avg_tokens_per_step` is E[L], the average
// number of committed tokens per verified step.
Qwen4_Vk_Spec_Stats :: struct {
	core:           Spec_Stats,
	ngram_steps:    int,
	ngram_drafted:  int,
	ngram_accepted: int,
	mtp_steps:      int,
	mtp_drafted:    int,
	mtp_accepted:   int,
	fallback_steps: int,
	// paused_steps counts steps where the SpecGate suppressed drafting and
	// the loop took the plain M=1 fallback instead.
	paused_steps:   int,
}

// QWEN4_VK_SPEC_GATE_MAX_BACKOFF caps the SpecGate pause length: a losing
// verify path suspends drafting for 1, 2, 4, 8, then 16 steps before each
// re-probe, so structured spans recover quickly without paying the pause
// check more often than that.
QWEN4_VK_SPEC_GATE_MAX_BACKOFF :: 16

// Qwen4_Vk_Spec_Gate is the adaptive SpecGate governor: it tracks an online
// EMA of emitted tokens per verified step and of the verify cost relative
// to an M=1 step, and derives the net gain `emitted / cost_ratio` (an M=1
// step emits one token at cost 1). The EMAs are asymmetric — they react
// fast (alpha 3/8) to samples that make the gain worse and slow (alpha 1/8)
// to samples that make it better — so a span that stops accepting pauses
// drafting within a few steps while a recovering span is not jerked back
// and forth. Below gain 1.0 the gate pauses drafting on exponential
// backoff; between 1.0 and 1.25 it shrinks the draft to one token.
Qwen4_Vk_Spec_Gate :: struct {
	enabled:       bool,
	initialized:   bool,
	samples:       int,
	ema_emitted:   f32,
	ema_cost:      f32,
	ema_m1_ns:     f64,
	backoff:       int,
	pause_left:    int,
}

// qwen4_vk_spec_gate_gain is the current net-gain estimate; an unmeasured
// or disabled gate reports 1 (no intervention beyond the draft cap).
@(private)
qwen4_vk_spec_gate_gain :: proc(gate: ^Qwen4_Vk_Spec_Gate) -> f32 {
	if gate == nil || !gate.enabled || !gate.initialized || gate.ema_cost <= 0 {
		return 1
	}
	return gate.ema_emitted/gate.ema_cost
}

// qwen4_vk_spec_gate_draft_cap bounds the next draft length: full length
// while the gain is healthy or unmeasured, one token while it is marginal.
@(private)
qwen4_vk_spec_gate_draft_cap :: proc(gate: ^Qwen4_Vk_Spec_Gate, max_draft: int) -> int {
	if gate == nil || !gate.enabled || !gate.initialized {
		return max_draft
	}
	if qwen4_vk_spec_gate_gain(gate) < 1.25 {
		return min(max_draft, 1)
	}
	return max_draft
}

@(private)
qwen4_vk_spec_gate_paused :: proc(gate: ^Qwen4_Vk_Spec_Gate) -> bool {
	return gate != nil && gate.enabled && gate.pause_left > 0
}

// qwen4_vk_spec_gate_consume_pause spends one paused step on the M=1
// fallback. When the pause drains, the next step re-probes drafting.
@(private)
qwen4_vk_spec_gate_consume_pause :: proc(gate: ^Qwen4_Vk_Spec_Gate) {
	if gate != nil && gate.pause_left > 0 {
		gate.pause_left -= 1
	}
}

// qwen4_vk_spec_gate_record_m1 folds one measured M=1 step duration into
// the cost baseline.
@(private)
qwen4_vk_spec_gate_record_m1 :: proc(gate: ^Qwen4_Vk_Spec_Gate, nanoseconds: f64) {
	if gate == nil || !gate.enabled || nanoseconds <= 0 {
		return
	}
	if gate.ema_m1_ns <= 0 {
		gate.ema_m1_ns = nanoseconds
	} else {
		gate.ema_m1_ns = 0.8*gate.ema_m1_ns + 0.2*nanoseconds
	}
}

// qwen4_vk_spec_gate_record_verify folds one verified step into the gate:
// `emitted` tokens were committed by a verify that cost `nanoseconds`
// against the M=1 baseline. After a few samples a net gain below 1.0 arms
// the next backoff pause.
@(private)
qwen4_vk_spec_gate_record_verify :: proc(gate: ^Qwen4_Vk_Spec_Gate, emitted: int, nanoseconds: f64) {
	if gate == nil || !gate.enabled {
		return
	}
	ratio: f32 = 1
	if gate.ema_m1_ns > 0 && nanoseconds > 0 {
		ratio = f32(nanoseconds/gate.ema_m1_ns)
		if ratio < 0.05 {
			ratio = 0.05
		}
	}
	sample := f32(emitted)
	if !gate.initialized {
		gate.ema_emitted = sample
		gate.ema_cost = ratio
		gate.initialized = true
	} else {
		alpha_emitted: f32 = 0.125
		if sample < gate.ema_emitted {
			alpha_emitted = 0.375
		}
		gate.ema_emitted += alpha_emitted*(sample-gate.ema_emitted)
		alpha_cost: f32 = 0.125
		if ratio > gate.ema_cost {
			alpha_cost = 0.375
		}
		gate.ema_cost += alpha_cost*(ratio-gate.ema_cost)
	}
	gate.samples += 1
	if gate.backoff <= 0 {
		gate.backoff = 1
	}
	if gate.samples >= 3 && gate.pause_left == 0 {
		if qwen4_vk_spec_gate_gain(gate) < 1.0 {
			pause := min(max(gate.backoff, 1), QWEN4_VK_SPEC_GATE_MAX_BACKOFF)
			gate.pause_left = pause
			gate.backoff = min(pause*2, QWEN4_VK_SPEC_GATE_MAX_BACKOFF)
		} else {
			gate.backoff = 1
		}
	}
}

// Qwen4_Vk_Spec_State is the pre-allocated speculative state: the n-gram
// drafter, the blk.40 GPU drafter (when enabled), one hybrid rollback
// snapshot, and the host scratch the loop reuses (draft/inputs, the
// per-position `h_trunk` rows, the MTP chain state, the next-token
// embedding, the shortlist and the recent-token ring). Nothing allocates
// after init. The state borrows one `Qwen4_State`, one executor and (for the
// MTP drafter) the blk.40 weights, all of which must outlive it.
Qwen4_Vk_Spec_State :: struct {
	allocator:       mem.Allocator,
	executor:        ^Qwen4_Vk_Hybrid_Executor,
	state:           ^Qwen4_State,
	mtp_weights:     ^Qwen4_Mtp_Weights,
	mtp:             Qwen4_Mtp_Vk_State,
	mtp_ready:       bool,
	shared_output:   bool,
	drafter:         Ngram_Drafter,
	snap:            Qwen4_Vk_Hybrid_Snapshot,
	enable_ngram:    bool,
	enable_mtp:      bool,
	max_draft_ngram: int,
	max_draft_mtp:   int,
	width:           int,
	hidden:          int,
	vocab:           int,
	draft:           [QWEN4_VK_SPEC_MAX_DRAFT]i32,
	inputs:          [QWEN4_VK_HYBRID_BATCH_MAX_VERIFY]i32,
	h_rows:          []f32,
	h_chain:         []f32,
	h_seed:          []f32,
	seed_valid:      bool,
	embed_buf:       []f32,
	shortlist:       []u32,
	recent_buf:      [QWEN4_VK_SPEC_RECENT_TOKENS]i32,
	recent_count:    int,
	chain_recent:    [QWEN4_VK_SPEC_RECENT_TOKENS + 1]i32,
	stats:           Qwen4_Vk_Spec_Stats,
	gate:            Qwen4_Vk_Spec_Gate,
	last_hybrid_err: Qwen4_Vk_Hybrid_Error,
	last_mtp_err:    Qwen4_Mtp_Vk_Error,
	ready:           bool,
}

// qwen4_vk_spec_error_string names a failure.
qwen4_vk_spec_error_string :: proc(err: Qwen4_Vk_Spec_Error) -> string {
	switch err {
	case .None:
		return "no error"
	case .Invalid_Argument:
		return "invalid speculative decode argument"
	case .Out_Of_Memory:
		return "host allocation failed"
	case .Hybrid:
		return "hybrid executor operation failed"
	case .Mtp:
		return "MTP Vulkan drafter operation failed"
	}
	return "unknown error"
}

// qwen4_vk_spec_init prepares a spec state bound to `state` on `executor`.
// `mtp_weights` is required only when `options.enable_mtp` is set; nil is
// rejected then, and ignored otherwise. `pool` sizes the MTP drafter's host
// expert workers and may be nil (single-threaded). On failure the state is
// zeroed and everything acquired is released.
qwen4_vk_spec_init :: proc(
	spec: ^Qwen4_Vk_Spec_State,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	state: ^Qwen4_State,
	mtp_weights: ^Qwen4_Mtp_Weights,
	options := Qwen4_Vk_Spec_Options{},
	pool: ^tensor.Thread_Pool = nil,
	allocator := context.allocator,
	loc := #caller_location,
) -> (
	err: Qwen4_Vk_Spec_Error,
) {
	if spec == nil || executor == nil || state == nil {
		return .Invalid_Argument
	}
	if options.enable_mtp && mtp_weights == nil {
		return .Invalid_Argument
	}
	if options.max_draft_ngram < 0 ||
	   options.max_draft_ngram > QWEN4_VK_SPEC_MAX_DRAFT_NGRAM ||
	   options.max_draft_mtp < 0 ||
	   options.max_draft_mtp > QWEN4_VK_SPEC_MAX_DRAFT_MTP ||
	   options.mtp_shortlist_capacity < 0 ||
	   options.ngram_window < 0 {
		return .Invalid_Argument
	}
	if executor.weights == nil {
		return .Invalid_Argument
	}
	cfg := &executor.weights.cfg
	if cfg.vocab_size <= 0 || cfg.embedding_length <= 0 || cfg.hc_count <= 0 {
		return .Invalid_Argument
	}
	max_ngram := options.max_draft_ngram
	if max_ngram == 0 {
		max_ngram = QWEN4_VK_SPEC_MAX_DRAFT_NGRAM
	}
	max_mtp := options.max_draft_mtp
	if max_mtp == 0 {
		max_mtp = 1
	}
	window := options.ngram_window
	if window == 0 {
		window = QWEN4_VK_SPEC_DEFAULT_NGRAM_WINDOW
	}
	if options.enable_ngram && window < NGRAM_MIN_WINDOW {
		return .Invalid_Argument
	}

	built: Qwen4_Vk_Spec_State
	built.allocator = allocator
	built.executor = executor
	built.state = state
	built.mtp_weights = mtp_weights
	built.enable_ngram = options.enable_ngram
	built.enable_mtp = options.enable_mtp
	built.gate = Qwen4_Vk_Spec_Gate{enabled = !options.disable_adaptive_gate, backoff = 1}
	built.max_draft_ngram = max_ngram
	built.max_draft_mtp = max_mtp
	built.width = cfg.embedding_length
	built.hidden = cfg.hc_count * cfg.embedding_length
	built.vocab = cfg.vocab_size
	defer if err != .None {
		qwen4_vk_spec_destroy(&built, loc)
	}

	if built.enable_ngram {
		if !ngram_drafter_init(&built.drafter, window, max_ngram, allocator) {
			return .Out_Of_Memory
		}
	}
	if snap_err := qwen4_vk_hybrid_snapshot_init(&built.snap, executor, state, allocator, loc);
	   snap_err != .None {
		built.last_hybrid_err = snap_err
		return .Hybrid
	}
	h_rows, h_rows_err := make(
		[]f32,
		QWEN4_VK_HYBRID_BATCH_MAX_VERIFY * built.hidden,
		allocator,
		loc,
	)
	if h_rows_err != nil {
		return .Out_Of_Memory
	}
	built.h_rows = h_rows
	h_chain, h_chain_err := make([]f32, built.hidden, allocator, loc)
	if h_chain_err != nil {
		return .Out_Of_Memory
	}
	built.h_chain = h_chain
	h_seed, h_seed_err := make([]f32, built.hidden, allocator, loc)
	if h_seed_err != nil {
		return .Out_Of_Memory
	}
	built.h_seed = h_seed
	embed_buf, embed_err := make([]f32, built.width, allocator, loc)
	if embed_err != nil {
		return .Out_Of_Memory
	}
	built.embed_buf = embed_buf

	if built.enable_mtp {
		mtp_options := Qwen4_Mtp_Vk_Options {
			ctx         = &executor.ctx,
			router_mode = executor.router_mode,
		}
		if options.mtp_shortlist_capacity > 0 {
			mtp_options.shortlist_capacity = min(options.mtp_shortlist_capacity, built.vocab)
		}
		// Share the executor's LM head when the GPU trunk uploaded one in
		// Q6_K: the MTP head then costs no extra VRAM (see the file header).
		if executor.trunk_enabled &&
		   executor.output_weight.handle != 0 &&
		   executor.output_kernel == .Q6_K &&
		   mtp_weights.output.dtype == .Q6_K {
			mtp_options.shared_output = &executor.output_weight
			built.shared_output = true
		}
		if mtp_err := qwen4_mtp_vk_init(
			&built.mtp,
			mtp_weights,
			state.max_seq,
			pool,
			mtp_options,
			allocator,
			loc,
		); mtp_err != .None {
			built.last_mtp_err = mtp_err
			return .Mtp
		}
		built.mtp_ready = true
		if mtp_options.shortlist_capacity > 0 && mtp_options.shortlist_capacity < built.vocab {
			shortlist, shortlist_err := make([]u32, mtp_options.shortlist_capacity, allocator, loc)
			if shortlist_err != nil {
				return .Out_Of_Memory
			}
			built.shortlist = shortlist
		}
	}

	built.ready = true
	spec^ = built
	return .None
}

// qwen4_vk_spec_destroy releases the MTP drafter, the snapshot buffers and
// the host scratch. The executor must still be alive (the snapshot buffers
// and any shared MTP buffers were allocated through it), so destroy the spec
// state before the executor. Safe on a zero state and safe to call twice.
qwen4_vk_spec_destroy :: proc(spec: ^Qwen4_Vk_Spec_State, loc := #caller_location) {
	if spec == nil {
		return
	}
	allocator := spec.allocator
	if allocator.procedure == nil {
		allocator = context.allocator
	}
	if spec.mtp_ready {
		qwen4_mtp_vk_destroy(&spec.mtp, loc)
	}
	if spec.executor != nil {
		qwen4_vk_hybrid_snapshot_destroy_on(&spec.snap, spec.executor, loc)
	} else {
		qwen4_vk_hybrid_snapshot_destroy(&spec.snap, loc)
	}
	ngram_drafter_destroy(&spec.drafter)
	delete(spec.h_rows, allocator, loc)
	delete(spec.h_chain, allocator, loc)
	delete(spec.h_seed, allocator, loc)
	delete(spec.embed_buf, allocator, loc)
	delete(spec.shortlist, allocator, loc)
	spec^ = {}
}

// qwen4_vk_spec_reset forgets the drafter history, the MTP cursor and KV
// positions, the trunk seed and the statistics, so the spec state can serve
// a new prompt on the same bound state. Allocations are kept.
qwen4_vk_spec_reset :: proc(spec: ^Qwen4_Vk_Spec_State) {
	if spec == nil {
		return
	}
	ngram_drafter_reset(&spec.drafter)
	if spec.mtp_ready {
		qwen4_mtp_vk_reset(&spec.mtp)
	}
	spec.snap.valid = false
	spec.seed_valid = false
	spec.recent_count = 0
	spec.stats = {}
	gate_enabled := spec.gate.enabled
	spec.gate = Qwen4_Vk_Spec_Gate{enabled = gate_enabled, backoff = 1}
}

// qwen4_vk_spec_shared_output reports whether the MTP drafter borrows the
// executor's `output.weight` instead of owning a second copy.
qwen4_vk_spec_shared_output :: proc(spec: ^Qwen4_Vk_Spec_State) -> bool {
	return spec != nil && spec.shared_output
}

// qwen4_vk_spec_vram_delta_bytes is the device memory this spec state adds
// beyond the executor it borrows: the MTP drafter's device and host-visible
// buffers (including its LM head only when it owns one) plus the hybrid
// snapshot's device copies. Driver-visible deltas can differ slightly by
// allocation granularity.
qwen4_vk_spec_vram_delta_bytes :: proc(spec: ^Qwen4_Vk_Spec_State) -> u64 {
	if spec == nil {
		return 0
	}
	total := spec.snap.recurrent_sz + spec.snap.conv_sz + spec.snap.ple_conv_sz
	if spec.mtp_ready {
		total += spec.mtp.vram_device_bytes + spec.mtp.vram_host_bytes
	}
	return total
}

// qwen4_vk_spec_record folds one verified step into the overall and
// per-source statistics.
@(private)
qwen4_vk_spec_record :: proc(
	stats: ^Qwen4_Vk_Spec_Stats,
	source: Qwen4_Vk_Spec_Source,
	draft_len: int,
	result: Spec_Verify_Result,
) {
	spec_stats_record(&stats.core, draft_len, result)
	switch source {
	case .None:
		stats.fallback_steps += 1
	case .Ngram:
		stats.ngram_steps += 1
		stats.ngram_drafted += draft_len
		stats.ngram_accepted += result.accepted_count
	case .Mtp:
		stats.mtp_steps += 1
		stats.mtp_drafted += draft_len
		stats.mtp_accepted += result.accepted_count
	}
}

// qwen4_vk_spec_ingest feeds committed tokens to the n-gram drafter and the
// recent-token ring the shortlist builder reads. It allocates nothing.
@(private)
qwen4_vk_spec_ingest :: proc(spec: ^Qwen4_Vk_Spec_State, tokens: []i32) {
	if spec.enable_ngram {
		ngram_drafter_ingest(&spec.drafter, tokens)
	}
	for token in tokens {
		if spec.recent_count < QWEN4_VK_SPEC_RECENT_TOKENS {
			spec.recent_buf[spec.recent_count] = token
			spec.recent_count += 1
		} else {
			copy(spec.recent_buf[:], spec.recent_buf[1:])
			spec.recent_buf[QWEN4_VK_SPEC_RECENT_TOKENS - 1] = token
		}
	}
}

// qwen4_vk_spec_draft_mtp drafts up to `max_draft_mtp` tokens with the GPU
// blk.40 head, starting from the committed trunk seed and the embedding of
// `cur_token`. The final (and, for `K=1`, only) step takes the fast greedy
// path with nil outputs; chained steps copy `h_nextn` for the next draft.
// On error the MTP cursor is rewound to its entry position and no draft is
// returned.
@(private)
qwen4_vk_spec_draft_mtp :: proc(
	spec: ^Qwen4_Vk_Spec_State,
	pool: ^tensor.Thread_Pool,
	cur_token: i32,
) -> (
	int,
	Qwen4_Vk_Spec_Error,
) {
	base := spec.mtp.pos
	weights := spec.executor.weights
	h_in := spec.h_seed
	token_in := cur_token
	count := spec.max_draft_mtp
	for step in 0 ..< count {
		cpu.embed_row(
			weights.token_embd.data,
			weights.token_embd.dtype,
			int(token_in),
			spec.width,
			spec.embed_buf,
		)
		shortlist_ids: []u32
		if len(spec.shortlist) > 0 {
			recent := spec.chain_recent[:spec.recent_count + 1]
			copy(recent, spec.recent_buf[:spec.recent_count])
			recent[spec.recent_count] = token_in
			n := qwen4_mtp_vk_build_shortlist(spec.shortlist, recent, spec.vocab)
			shortlist_ids = spec.shortlist[:n]
		}
		if step + 1 < count {
			result, step_err := qwen4_mtp_vk_step(
				&spec.mtp,
				pool,
				h_in,
				spec.embed_buf,
				h_nextn_out = spec.h_chain,
				shortlist_ids = shortlist_ids,
			)
			if step_err != .None {
				spec.last_mtp_err = step_err
				_ = qwen4_mtp_vk_rewind(&spec.mtp, base)
				return 0, .Mtp
			}
			spec.draft[step] = result.draft_token
			h_in = spec.h_chain
			token_in = result.draft_token
		} else {
			result, step_err := qwen4_mtp_vk_step(
				&spec.mtp,
				pool,
				h_in,
				spec.embed_buf,
				shortlist_ids = shortlist_ids,
			)
			if step_err != .None {
				spec.last_mtp_err = step_err
				_ = qwen4_mtp_vk_rewind(&spec.mtp, base)
				return 0, .Mtp
			}
			spec.draft[step] = result.draft_token
		}
	}
	return count, .None
}

// qwen4_vk_generate_speculative greedily generates up to `len(out_tokens)`
// tokens with lossless speculative decoding and returns how many were
// written plus the acceptance statistics for the call.
//
// The bound state must already hold the prompt at `start_pos`
// (`state.pos == start_pos`, with `state.res_hc` the last fed token's trunk
// hidden state); `prompt` is ingested into the drafters only, plus
// `first_token`, which is fed at `start_pos`. Each step drafts (n-gram
// first, MTP when the n-gram misses), falls back to a plain `M=1` forward
// when neither drafts, and otherwise verifies `[cur, drafts...]` as one
// batched `M = draft_len + 1` pass, commits the accepted prefix plus the
// bonus/correction token, rewinds the MTP cursor to the committed drafts
// and seeds the next MTP draft from the committed `h_trunk` row. At most
// `accepted + 1` tokens are emitted per step, and `eos_token` stops after
// the token that equals it is written (a negative value disables the check;
// an EOS inside an accepted draft truncates the emission there).
//
// The token stream matches pure `M=1` greedy decoding exactly. On an error
// the tokens written so far stay valid and counted, but the decode state has
// advanced past them.
qwen4_vk_generate_speculative :: proc(
	spec: ^Qwen4_Vk_Spec_State,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	prompt: []i32,
	first_token: i32,
	start_pos: int,
	out_tokens: []i32,
	eos_token: i32 = -1,
) -> (
	generated: int,
	stats: Qwen4_Vk_Spec_Stats,
	err: Qwen4_Vk_Spec_Error,
) {
	if spec == nil || !spec.ready || state == nil || state != spec.state || scratch == nil {
		return 0, {}, .Invalid_Argument
	}
	if len(out_tokens) == 0 ||
	   first_token < 0 ||
	   int(first_token) >= spec.vocab ||
	   start_pos < 0 ||
	   start_pos > state.max_seq ||
	   state.pos != start_pos {
		return 0, {}, .Invalid_Argument
	}
	for token in prompt {
		if token < 0 || int(token) >= spec.vocab {
			return 0, {}, .Invalid_Argument
		}
	}
	executor := spec.executor
	weights := executor.weights

	qwen4_vk_spec_reset(spec)
	qwen4_vk_spec_ingest(spec, prompt)
	qwen4_vk_spec_ingest(spec, []i32{first_token})
	if start_pos > 0 {
		copy(spec.h_seed, state.res_hc[:spec.hidden])
		spec.seed_valid = true
	}

	pos := start_pos
	cur := first_token
	for generated < len(out_tokens) {
		room := state.max_seq - pos
		if room <= 0 {
			break
		}

		source := Qwen4_Vk_Spec_Source.None
		draft_len := 0
		mtp_base := spec.mtp.pos
		gate_paused := qwen4_vk_spec_gate_paused(&spec.gate)
		if gate_paused {
			spec.stats.paused_steps += 1
		}
		if !gate_paused && spec.enable_ngram {
			if n := ngram_drafter_draft(&spec.drafter, spec.draft[:spec.max_draft_ngram]); n > 0 {
				draft_len = n
				source = .Ngram
			}
		}
		if !gate_paused && draft_len == 0 && spec.enable_mtp && spec.mtp_ready && spec.seed_valid {
			mtp_base = spec.mtp.pos
			n, draft_err := qwen4_vk_spec_draft_mtp(spec, pool, cur)
			if draft_err != .None {
				return generated, spec.stats, draft_err
			}
			if n > 0 {
				draft_len = n
				source = .Mtp
			}
		}
		// The SpecGate shrinks marginal drafts to one token before the hard
		// clamps below bound the bonus slot and the sequence room.
		draft_len = min(draft_len, qwen4_vk_spec_gate_draft_cap(&spec.gate, QWEN4_VK_SPEC_MAX_DRAFT))
		// The bonus token needs an output slot and every verify input a
		// sequence position; clamp the draft to both.
		draft_len = min(draft_len, len(out_tokens) - generated - 1)
		draft_len = min(draft_len, room - 1)
		if draft_len < 0 {
			draft_len = 0
		}

		if draft_len == 0 {
			if source == .Mtp && !qwen4_mtp_vk_rewind(&spec.mtp, mtp_base) {
				spec.last_mtp_err = .Invalid_Argument
				return generated, spec.stats, .Mtp
			}
			m1_start := time.now()
			logits, step_err := qwen4_vk_hybrid_forward_token(
				weights,
				state,
				scratch,
				pool,
				executor,
				cur,
				pos,
			)
			qwen4_vk_spec_gate_record_m1(&spec.gate, time.duration_seconds(time.since(m1_start))*1.0e9)
			if gate_paused {
				qwen4_vk_spec_gate_consume_pause(&spec.gate)
			}
			if step_err != .None {
				spec.last_hybrid_err = step_err
				return generated, spec.stats, .Hybrid
			}
			next := i32(qwen4_batch_argmax(logits))
			qwen4_vk_spec_record(&spec.stats, .None, 0, spec_result(0, next))
			out_tokens[generated] = next
			generated += 1
			qwen4_vk_spec_ingest(spec, []i32{next})
			copy(spec.h_seed, state.res_hc[:spec.hidden])
			spec.seed_valid = true
			cur = next
			pos += 1
			if eos_token >= 0 && next == eos_token {
				break
			}
			continue
		}

		inputs := spec.inputs[:draft_len + 1]
		inputs[0] = cur
		copy(inputs[1:], spec.draft[:draft_len])
		for token in inputs {
			if token < 0 || int(token) >= spec.vocab {
				spec.last_mtp_err = .Invalid_Argument
				return generated, spec.stats, .Invalid_Argument
			}
		}
		// On the GPU trunk, verify records the post-token-0 snapshot inline so
		// full accept commits for free (0 ms), accept=1 restores in one cmdbuf
		// with zero replay (~0.4 ms), and partial accept>1 replays only the
		// suffix without logits. On the CPU fallback capture the base snapshot.
		if !executor.trunk_enabled {
			if save_err := qwen4_vk_hybrid_snapshot_save(executor, state, &spec.snap);
			   save_err != .None {
				spec.last_hybrid_err = save_err
				return generated, spec.stats, .Hybrid
			}
		}
		snap_arg: ^Qwen4_Vk_Hybrid_Snapshot
		if executor.trunk_enabled {
			snap_arg = &spec.snap
		}
		verify_start := time.now()
		verify, verify_err := qwen4_vk_hybrid_verify_batch(
			executor,
			state,
			inputs,
			nil,
			spec.h_rows,
			scratch,
			pool,
			snap_arg,
		)
		verify_ns := time.duration_seconds(time.since(verify_start))*1.0e9
		if verify_err != .None {
			spec.last_hybrid_err = verify_err
			return generated, spec.stats, .Hybrid
		}
		result := spec_verify_greedy(spec.draft[:draft_len], verify.tokens[:draft_len + 1])
		accepted := result.accepted_count

		// An EOS inside the accepted drafts truncates the emission (and the
		// commit) at the EOS token; the bonus is then not emitted.
		commit_drafts := accepted
		written_drafts := accepted
		has_bonus := true
		stop := false
		if eos_token >= 0 {
			for j in 0 ..< accepted {
				if spec.draft[j] == eos_token {
					commit_drafts = j + 1
					written_drafts = j + 1
					has_bonus = false
					stop = true
					break
				}
			}
			if !stop && result.bonus_token == eos_token {
				stop = true
			}
		}
		commit_inputs := commit_drafts + 1
		if commit_err := qwen4_vk_hybrid_commit_or_rollback(
			executor,
			state,
			&spec.snap,
			pos,
			commit_inputs,
			inputs,
			scratch,
			pool,
		); commit_err != .None {
			spec.last_hybrid_err = commit_err
			return generated, spec.stats, .Hybrid
		}
		if source == .Mtp && !qwen4_mtp_vk_rewind(&spec.mtp, mtp_base + commit_drafts) {
			spec.last_mtp_err = .Invalid_Argument
			return generated, spec.stats, .Mtp
		}
		committed_row := spec.h_rows[(commit_inputs - 1) * spec.hidden:][:spec.hidden]
		copy(spec.h_seed, committed_row)
		copy(state.res_hc[:spec.hidden], committed_row)
		spec.seed_valid = true

		adjusted := Spec_Verify_Result {
			accepted_count          = written_drafts,
			bonus_token             = result.bonus_token,
			committed_len           = written_drafts + (1 if has_bonus else 0),
			rollback_snapshot_index = commit_drafts,
		}
		qwen4_vk_spec_record(&spec.stats, source, draft_len, adjusted)
		qwen4_vk_spec_gate_record_verify(&spec.gate, adjusted.committed_len, verify_ns)

		copy(out_tokens[generated:], spec.draft[:written_drafts])
		if has_bonus {
			out_tokens[generated + written_drafts] = result.bonus_token
		}
		emitted := out_tokens[generated:][:adjusted.committed_len]
		qwen4_vk_spec_ingest(spec, emitted)
		generated += adjusted.committed_len
		cur = has_bonus ? result.bonus_token : spec.draft[written_drafts - 1]
		pos += commit_inputs
		if stop {
			break
		}
	}
	return generated, spec.stats, .None
}
