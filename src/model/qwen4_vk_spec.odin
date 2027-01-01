package model

import "../tracy"
import cpu "../cpu"
import tensor "../tensor"
import vk "../vk"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:time"

// Qwen4 Vulkan speculative decoding (QW4-I5): an n-gram drafter and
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
//      residual copy) by default, or a chain of up to four when configured. The
//      first draft consumes the committed trunk hidden state seeded from the
//      previous verification (`h_trunk` row of the last fed token) plus the
//      embedding of the token about to be fed; a chained draft consumes the
//      previous draft's `h_nextn`. Either the exact full-vocabulary head or a
//      caller-sized shortlist (`mtp_shortlist_capacity` or
//      TERNSHIFT_QWEN4_MTP_SHORTLIST): the lowest vocabulary ids (the earliest,
//      most frequent BPE merges) plus pinned prompt tokens and a ring of recent
//      committed tokens above that base. The resident GPU path shares it across
//      a round. Chains longer than one draft stop early when the calibrated
//      confidence of the drafts so far says the next one will not pay for its
//      draft and verify column (`qwen4_vk_spec_gate_extend_chain`).
//
// Verification is exact greedy speculative decoding: verify
// `[cur, drafts...]` with `qwen4_vk_hybrid_verify_batch`, accept the
// matching draft prefix plus the target's bonus/correction token
// (`accepted + 1` emitted tokens, `spec_verify_greedy`), then
// `qwen4_vk_hybrid_commit_or_rollback` settles the fed prefix (`cur` plus
// the accepted drafts). On the GPU trunk the verify itself records the
// post-token-0 snapshot, so full acceptance keeps the verify state. Partial
// acceptance restores the snapshot and replays any additional accepted tokens
// through single-token decode without logits. An adaptive SpecGate (on by default,
// `disable_adaptive_gate` to turn off) watches the emitted-per-cost gain
// online, picks each round's draft length for the best expected throughput,
// and pauses drafting on exponential backoff when no length pays. The MTP cursor is
// rewound with `qwen4_mtp_vk_rewind` to the committed draft count, so the
// rejected blk.40 suffix is overwritten by the next draft before it can be
// read. The committed trunk residual seeds the next MTP draft. Batched
// verification and single-token decode can produce different distributions.
//
// Residency: the MTP drafter borrows the executor's device-resident
// `output.weight` (and its Vulkan context) whenever the GPU trunk uploaded
// the same tensor (`Qwen4_Vk_Spec_State.shared_output`), so Track B pays no
// second LM-head copy. Otherwise the drafter uploads and owns its head; the
// delta is reported by `qwen4_vk_spec_vram_delta_bytes`. The remaining MTP
// cost is the blk.40 dense weights, caches and resident experts. The hybrid
// snapshot buffers are already inside the batch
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

QWEN4_VK_SPEC_DEFAULT_MTP_CAP :: QWEN4_VK_HYBRID_BATCH_MAX_VERIFY_DEFAULT - 1

QWEN4_VK_SPEC_MAX_DRAFT_MTP :: QWEN4_VK_HYBRID_BATCH_MAX_VERIFY - 1

// QWEN4_VK_SPEC_MAX_DRAFT is the legacy draft limit kept for n-gram and
// non-Qwen4 callers (inkling2, serve queue). Qwen4 MTP uses
// `QWEN4_VK_SPEC_MAX_DRAFT_MTP`.
QWEN4_VK_SPEC_MAX_DRAFT :: 4


QWEN4_VK_SPEC_DEFAULT_NGRAM_WINDOW :: 4096

QWEN4_VK_SPEC_RECENT_TOKENS :: 32

// QWEN4_VK_SPEC_SHORTLIST_ENV sets the MTP shortlist capacity, in tokens, when
// the options leave it at zero. It is an experiment switch: the shortlist only
// changes which tokens MTP can propose, never the verified target tokens.
// Unset, 0 or a value at or above the vocabulary keeps the exact
// full-vocabulary head.
QWEN4_VK_SPEC_SHORTLIST_ENV :: "TERNSHIFT_QWEN4_MTP_SHORTLIST"

// QWEN4_VK_SPEC_CONF_DEPTH_ENV set to "0" turns off the confidence-gated MTP
// chain depth, for A/B runs against the fixed depth the SpecGate picked.
QWEN4_VK_SPEC_CONF_DEPTH_ENV :: "TERNSHIFT_QWEN4_MTP_CONF_DEPTH"

// The shortlist reserves capacity/QWEN4_VK_SPEC_SHORTLIST_EXTRA_DIV slots for
// pinned prompt tokens and as many for the recent-token ring, each capped at
// QWEN4_VK_SPEC_SHORTLIST_EXTRA_MAX. The rest is the low-id base.
QWEN4_VK_SPEC_SHORTLIST_EXTRA_DIV :: 8
QWEN4_VK_SPEC_SHORTLIST_EXTRA_MAX :: 4096

// Qwen4_Vk_Spec_Error is the closed set of speculative-loop failures. The
// underlying hybrid/MTP error is kept on the state for diagnosis.
Qwen4_Vk_Spec_Error :: enum {
	None,
	Invalid_Argument,
	Out_Of_Memory,
	Hybrid,
	Mtp,
}

// Qwen4_Vk_Spec_Options toggles the two drafters.
//
// Zero `max_draft_ngram` means 4 and zero `max_draft_mtp` means 1 when the
// corresponding drafter is enabled; zero `ngram_window` means 4096 tokens.
// Zero `mtp_shortlist_capacity` selects the exact full-vocabulary MTP head
// unless QWEN4_VK_SPEC_SHORTLIST_ENV names a capacity; a positive value bounds
// the shortlist the GPU head computes (values at or above the vocabulary keep
// the full head). Disabling both drafters is legal and
// reduces the loop to the verified `M=1` fallback, which is how the tests
// pin the baseline.
Qwen4_Vk_Spec_Options :: struct {
	enable_ngram:           bool,
	enable_mtp:             bool,
	max_draft_ngram:        int,
	max_draft_mtp:          int,
	auto_draft_limit:       bool,
	mtp_shortlist_capacity: int,
	mtp_min_p:              f32,
	mtp_gpu:                 Qwen4_Mtp_Gpu_Options,
	ngram_window:           int,
	// disable_adaptive_gate turns off the SpecGate governor (enabled by
	// default): drafting is never paused or shrunk no matter how the
	// measured draft, verification, and rollback cost compares to an M=1 step.
	disable_adaptive_gate:  bool,
	// adaptive_depth replaces the cost-model gate with an immediate depth
	// controller driven by the last verification's rejection position: a full
	// accept grows the draft by one (up to max_draft_mtp), while rejecting after
	// `accepted` drafts retries at `accepted + 1`. It is opt-in and leaves greedy
	// verification exact.
	adaptive_depth:         bool,
	// disable_mtp_confidence_depth keeps every MTP chain at the length the
	// SpecGate picked. By default a chain stops after a draft whose calibrated
	// confidence makes the next draft a loss (QWEN4_VK_SPEC_CONF_DEPTH_ENV=0
	// also turns it off). Only active with the SpecGate.
	disable_mtp_confidence_depth: bool,
}

// QWEN4_MTP_DEFAULT_SHORTLIST_CAPACITY is the default prompt-aware
// shortlist size for CLI `--mtp` runs. On Qwen4-35B-A3B IQ3_XXS (RX 580),
// 24K cuts draft latency from 6.18 to 3.05 ms/draft and lifts `--mtp 1` to
// 48.49 tok/s (+9.4% over plain 44.33 tok/s at 70.4% acceptance) while verify
// stays bit-exact on the full vocabulary.
QWEN4_MTP_DEFAULT_SHORTLIST_CAPACITY :: 24576

qwen4_mtp_options :: proc(drafts: int, auto_draft_limit := false) -> Qwen4_Vk_Spec_Options {
	return {
		enable_mtp             = true,
		max_draft_mtp          = drafts,
		auto_draft_limit       = auto_draft_limit,
		mtp_shortlist_capacity = QWEN4_MTP_DEFAULT_SHORTLIST_CAPACITY,
		mtp_gpu                = {resident_experts = QWEN4_MTP_GPU_DEFAULT_RESIDENT, persist_heat = true},
	}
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
	mtp_skipped:    int,
	// Whole speculative rounds. Their times are in the spec.round messages of a trace.
	rounds:         int,
	fallback_steps: int,
	// paused_steps counts steps where the SpecGate suppressed drafting and
	// the loop took the plain M=1 fallback instead.
	paused_steps:   int,
}

qwen4_vk_spec_mtp_verified :: proc(stats: ^Qwen4_Vk_Spec_Stats) -> int {
	return stats.mtp_drafted - stats.mtp_skipped
}

// QWEN4_VK_SPEC_GATE_MAX_BACKOFF caps the SpecGate pause length: when no draft
// length pays, drafting is suspended for 1, 2, 4, 8, then 16 steps before each
// forced one-token re-probe.
QWEN4_VK_SPEC_GATE_MAX_BACKOFF :: 16

// Per-round decay of the acceptance counts: about 20 drafted rounds of memory,
// so a span that stops accepting is noticed within a few rounds.
QWEN4_VK_SPEC_GATE_DECAY :: f32(0.95)

// M=1 samples whose minimum seeds the baseline before the EMA takes over. The
// gate drafts nothing until it has all of them, so a stream starts with this
// many consecutive plain decode-graph steps. The first decode steps after
// prefill run cold (38-50 ms against a 27-30 ms steady state on the RX 580),
// and drafting after the first sample left the baseline at that cold value:
// rounds take M=1 steps only on pauses, so it was rarely sampled again and
// every draft length looked about 1.4x better than it was.
QWEN4_VK_SPEC_GATE_M1_WARMUP :: 3

// The first samples of a verify window include one-time work (expert misses,
// first use of a pipeline). Until a window has this many, the gate uses their
// minimum, and never more than the cost it expects without a measurement.
QWEN4_VK_SPEC_GATE_WINDOW_WARMUP :: 3

// After this many speculative rounds with no sample of a window, its cost is
// stale: the gate again uses at most the expected cost, and the next sample
// replaces it. A closed window thus gets at most one round in this many, and
// only while the acceptance would make it the best at the expected cost.
QWEN4_VK_SPEC_GATE_RETRY_ROUNDS :: 64

// A window above the approved auto cap is promoted only after this many fresh
// samples and only when its gain exceeds the best approved gain by this factor.
QWEN4_VK_SPEC_GATE_PROBE_SAMPLES :: 3
QWEN4_VK_SPEC_GATE_PROMOTE_GAIN :: f32(1.05)

// The selector keeps its current depth unless a shorter one is better by this
// factor, and confirms a demotion for this many decisions.
QWEN4_VK_SPEC_GATE_DEMOTE_GAIN :: f32(1.02)
QWEN4_VK_SPEC_GATE_DEMOTE_CONFIRM :: 2

// A failed probe waits 64, 128, 256, then 512 rounds before it runs again.
QWEN4_VK_SPEC_GATE_PROBE_BACKOFF_MIN :: 64
QWEN4_VK_SPEC_GATE_PROBE_BACKOFF_MAX :: 512

// A probe stops after this many rounds that do not draft its full window.
QWEN4_VK_SPEC_GATE_PROBE_ATTEMPTS :: 6

// Promotion requires this conditional acceptance at the added draft position.
QWEN4_VK_SPEC_GATE_AUTO_MIN_ACCEPTANCE :: f32(0.5)

// Promotion also requires this expected emitted-token gain at the added draft.
QWEN4_VK_SPEC_GATE_AUTO_MIN_MARGINAL :: f32(0.05)

QWEN4_VK_SPEC_GATE_PROBE_MIN_PEAK_GAIN :: 0.85

// The approved auto cap falls after this many consecutive rounds below it.
QWEN4_VK_SPEC_GATE_AUTO_SHRINK_ROUNDS :: 8

// An unmeasured window whose column crosses a kernel boundary uses at least
// this much M=1 time for each extra verify column.
QWEN4_VK_SPEC_GATE_BOUNDARY_COST :: 0.5

// Weight of each round-cost sample in the per-window cost EMA.
QWEN4_VK_SPEC_GATE_COST_ALPHA :: 0.125

QWEN4_VK_SPEC_CONFIDENCE_BINS :: 4

// Extra cost of each unmeasured verify column, relative to an M=1 step, until
// a measurement replaces it.
QWEN4_VK_SPEC_GATE_COLUMN_PRIOR :: 0.35

// Qwen4_Vk_Spec_Gate_Source is the gate's model of one drafter: the mean cost
// of a full speculative round for each verify window M (draft + 1), and decayed
// counts of drafts proposed and accepted at each draft position.
Qwen4_Vk_Spec_Gate_Source :: struct {
	cost_ns:  [QWEN4_VK_HYBRID_BATCH_MAX_VERIFY + 1]f64,
	// The first warm-up samples, folded into their median.
	warm:     [QWEN4_VK_HYBRID_BATCH_MAX_VERIFY + 1][QWEN4_VK_SPEC_GATE_WINDOW_WARMUP]f64,
	// Samples folded into cost_ns, and speculative rounds since the last one.
	samples:  [QWEN4_VK_HYBRID_BATCH_MAX_VERIFY + 1]int,
	age:      [QWEN4_VK_HYBRID_BATCH_MAX_VERIFY + 1]int,
	proposed: [QWEN4_VK_SPEC_MAX_DRAFT_MTP]f32,
	accepted: [QWEN4_VK_SPEC_MAX_DRAFT_MTP]f32,
}

// Qwen4_Vk_Spec_Gate is the adaptive SpecGate governor. It picks each round's
// draft length k to maximize expected emitted tokens per unit time, the
// criterion of Leviathan et al. (2023), "Fast Inference from Transformers via
// Speculative Decoding", section 3.4, with measured inputs instead of a fixed
// acceptance rate and cost coefficient:
//
//   E[k] = 1 + sum_{j=1..k} prod_{i=1..j} alpha_i,   gain[k] = E[k] / C[k]
//
// alpha_i is the conditional acceptance rate at draft position i and C[k] the
// mean wall time of a round with window k+1 (draft, verify and commit or
// rollback), with C[0] the M=1 step. Means are unbiased (symmetric EMA and
// decayed counts): the earlier asymmetric EMAs tracked a low quantile of the
// emitted count and a high one of the cost, so the gain sat near 1 at 75%
// acceptance and the gate paused most steps. k = 0 pauses drafting on
// exponential backoff; each pause ends with a one-token probe so the
// acceptance estimate stays current.
Qwen4_Vk_Spec_Gate :: struct {
	enabled:    bool,
	fitq:       bool,
	ema_m1_ns:  f64,
	mtp_verify_pair_ns: f64,
	mtp_pair_samples:   int,
	mtp_pair_trials, mtp_pair_extras: f32,
	// Decayed match counts per draft position and draft-probability bin: the
	// calibration of the head's top-1 probability against verification.
	// Position i is only counted when every earlier draft was accepted.
	mtp_confidence: [QWEN4_VK_SPEC_MAX_DRAFT_MTP][QWEN4_VK_SPEC_CONFIDENCE_BINS]struct {
		trials, matches: f32,
	},
	// M=1 samples folded so far; the first QWEN4_VK_SPEC_GATE_M1_WARMUP keep
	// their minimum, so one cold step cannot inflate the baseline.
	m1_samples: int,
	sources:    [Qwen4_Vk_Spec_Source]Qwen4_Vk_Spec_Gate_Source,
	backoff:    int,
	pause_left: int,
	probe:      bool,
	// Current selected draft length for each source, and pending demotions.
	chosen:         [Qwen4_Vk_Spec_Source]int,
	demote_pending: [Qwen4_Vk_Spec_Source]int,
	demote_count:   [Qwen4_Vk_Spec_Source]int,
	// Rounds to wait before the next probe of verify window M.
	probe_backoff: [QWEN4_VK_HYBRID_BATCH_MAX_VERIFY + 1]int,
}

@(private)
qwen4_vk_spec_confidence_bin :: proc(probability: f32) -> int {
	if !(probability >= 0 && probability <= 1) {
		return -1
	}
	return min(int(probability*QWEN4_VK_SPEC_CONFIDENCE_BINS), QWEN4_VK_SPEC_CONFIDENCE_BINS-1)
}

@(private)
qwen4_vk_spec_observe_mtp :: proc(gate: ^Qwen4_Vk_Spec_Gate, probability: f32, matched: bool, pair_ns: f64, position := 0) {
	if !gate.enabled || position < 0 || position >= QWEN4_VK_SPEC_MAX_DRAFT_MTP {
		return
	}
	if pair_ns > 0 {
		gate.mtp_pair_samples += 1
		if gate.mtp_pair_samples == 1 {
			gate.mtp_verify_pair_ns = pair_ns
		} else if gate.mtp_pair_samples <= QWEN4_VK_SPEC_GATE_WINDOW_WARMUP {
			gate.mtp_verify_pair_ns = min(gate.mtp_verify_pair_ns, pair_ns)
		} else {
			gate.mtp_verify_pair_ns += QWEN4_VK_SPEC_GATE_COST_ALPHA*(pair_ns-gate.mtp_verify_pair_ns)
		}
	}
	if index := qwen4_vk_spec_confidence_bin(probability); index >= 0 {
		bin := &gate.mtp_confidence[position][index]
		bin.trials = bin.trials*QWEN4_VK_SPEC_GATE_DECAY + 1
		bin.matches = bin.matches*QWEN4_VK_SPEC_GATE_DECAY + (1 if matched else 0)
	}
}

@(private)
qwen4_vk_spec_skip_pair :: proc(gate: ^Qwen4_Vk_Spec_Gate, probability: f32) -> bool {
	if !gate.enabled || gate.probe || gate.ema_m1_ns <= 0 ||
	   gate.mtp_pair_samples < QWEN4_VK_SPEC_GATE_WINDOW_WARMUP || gate.mtp_verify_pair_ns <= gate.ema_m1_ns {
		return false
	}
	if qwen4_vk_spec_confidence_bin(probability) < 0 {
		return false
	}
	match := qwen4_vk_spec_mtp_match(gate, 0, probability)
	return (1 + f64(match))*gate.ema_m1_ns < gate.mtp_verify_pair_ns
}

// qwen4_vk_spec_mtp_match is the calibrated probability that the MTP draft at
// `position` matches the target, given its head probability and that every
// earlier draft matched. The bin's one-sample prior is the head probability
// itself; a probability outside [0, 1] falls back to the position's mean
// acceptance.
@(private)
qwen4_vk_spec_mtp_match :: proc(gate: ^Qwen4_Vk_Spec_Gate, position: int, probability: f32) -> f32 {
	index := qwen4_vk_spec_confidence_bin(probability)
	if index < 0 || position < 0 || position >= QWEN4_VK_SPEC_MAX_DRAFT_MTP {
		return qwen4_vk_spec_gate_acceptance(&gate.sources[.Mtp], clamp(position, 0, QWEN4_VK_SPEC_MAX_DRAFT_MTP-1))
	}
	bin := gate.mtp_confidence[position][index]
	return (bin.matches + probability)/(bin.trials + 1)
}

// qwen4_vk_spec_gate_extend_chain decides, after the MTP head produced the
// drafts whose probabilities are `probs`, whether drafting one more token
// raises the round's expected throughput. With c_i the calibrated match
// probability of draft i, the round so far is worth
// E_s = 1 + sum_{j=1..s} prod_{i<j} c_i tokens; one more draft adds
// prod_{i<s} c_i * alpha_s (alpha_s the gate's acceptance at position s, the
// draft's own probability being unknown before it runs). It pays when
// E_{s+1}/C[s+1] > E_s/C[s], with C the measured round cost per window, the
// criterion `qwen4_vk_spec_gate_draft_len` uses before drafting (EAGLE-2 style
// confidence-driven depth). Under stochastic sampling, q(token) does not
// predict min(1, p/q) acceptance, so c_i is the observed conditional
// acceptance instead. A disabled or cold gate always extends.
@(private)
qwen4_vk_spec_gate_extend_chain :: proc(
	gate: ^Qwen4_Vk_Spec_Gate,
	probs: []f32,
	sampled := false,
) -> bool {
	s := len(probs)
	if gate == nil || !gate.enabled || gate.ema_m1_ns <= 0 || gate.m1_samples < QWEN4_VK_SPEC_GATE_M1_WARMUP ||
	   s == 0 || s >= QWEN4_VK_SPEC_MAX_DRAFT_MTP {
		return true
	}
	source := &gate.sources[.Mtp]
	expected, reach: f32 = 1, 1
	for probability, position in probs {
		match := qwen4_vk_spec_gate_acceptance(source, position)
		if !sampled {
			match = qwen4_vk_spec_mtp_match(gate, position, probability)
		}
		reach *= match
		expected += reach
	}
	longer := expected + reach*qwen4_vk_spec_gate_acceptance(source, s)
	return f64(longer)*qwen4_vk_spec_gate_cost(gate, source, s) > f64(expected)*qwen4_vk_spec_gate_cost(gate, source, s+1)
}

// qwen4_vk_spec_gate_acceptance is the conditional acceptance estimate at
// draft position `index`. Its one-sample prior is one half at the first
// position and the previous position's estimate after it, so positions that
// were never reached are explored as if they behaved like the last one seen.
@(private)
qwen4_vk_spec_gate_acceptance :: proc(source: ^Qwen4_Vk_Spec_Gate_Source, index: int) -> f32 {
	prior: f32 = 0.5
	if index > 0 {
		prior = qwen4_vk_spec_gate_acceptance(source, index-1)
	}
	return (source.accepted[index] + prior)/(source.proposed[index] + 1)
}

// qwen4_vk_spec_gate_median finds the median of at most three samples.
@(private)
qwen4_vk_spec_gate_median :: proc(values: []f64) -> f64 {
	if len(values) == 0 {
		return 0
	}
	if len(values) == 1 {
		return values[0]
	}
	if len(values) == 2 {
		return 0.5*(values[0]+values[1])
	}
	a, b, c := values[0], values[1], values[2]
	if a > b {
		a, b = b, a
	}
	if b > c {
		b, c = c, b
	}
	if a > b {
		a, b = b, a
	}
	return b
}

// qwen4_vk_spec_gate_crosses_boundary reports whether window `window` is
// above `base_window` and crosses a verify kernel boundary. The fixed GEMV
// path ends at M=5, FITQ changes at M=4 and M=8, and the dynamic GEMV path
// ends at M=8. An unmeasured window above a boundary must not reuse the
// smaller slope from the shorter path.
@(private)
qwen4_vk_spec_gate_crosses_boundary :: proc(gate: ^Qwen4_Vk_Spec_Gate, window, base_window: int) -> bool {
	if window <= base_window {
		return false
	}
	if base_window <= QWEN4_VK_HYBRID_BATCH_FIXED_GEMV_MAX &&
	   window > QWEN4_VK_HYBRID_BATCH_FIXED_GEMV_MAX {
		return true
	}
	if base_window <= QWEN4_VK_HYBRID_BATCH_GEMV_M_MAX_TOKENS &&
	   window > QWEN4_VK_HYBRID_BATCH_GEMV_M_MAX_TOKENS {
		return true
	}
	if gate.fitq && base_window <= vk.FITQ_MULTI_SMALL_MAX_TOKENS &&
	   window > vk.FITQ_MULTI_SMALL_MAX_TOKENS {
		return true
	}
	return false
}

// qwen4_vk_spec_gate_cost is C[k]: the measured median (first three samples)
// or mean round time (later samples) for window k+1. An unmeasured or stale
// window uses a conservative extrapolation from shorter windows. A slope from
// the shorter side of a verify kernel boundary is replaced by the boundary
// prior, so an unmeasured window above M=4, M=5 or M=8 cannot look cheap.
@(private)
qwen4_vk_spec_gate_cost :: proc(gate: ^Qwen4_Vk_Spec_Gate, source: ^Qwen4_Vk_Spec_Gate_Source, k: int) -> f64 {
	if k == 0 {
		return gate.ema_m1_ns
	}
	window := k + 1
	if source.samples[window] >= QWEN4_VK_SPEC_GATE_WINDOW_WARMUP &&
	   source.age[window] < QWEN4_VK_SPEC_GATE_RETRY_ROUNDS {
		return source.cost_ns[window]
	}
	base_window, base_cost := 1, gate.ema_m1_ns
	prev_window, prev_cost := 0, 0.0
	for shorter := window - 1; shorter >= 2; shorter -= 1 {
		if source.cost_ns[shorter] > 0 {
			if prev_window == 0 && base_window == 1 {
				base_window, base_cost = shorter, source.cost_ns[shorter]
			} else {
				prev_window, prev_cost = shorter, source.cost_ns[shorter]
				break
			}
		}
	}
	if base_window >= 2 && prev_window == 0 && gate.ema_m1_ns > 0 {
		prev_window, prev_cost = 1, gate.ema_m1_ns
	}
	column_cost := QWEN4_VK_SPEC_GATE_COLUMN_PRIOR * gate.ema_m1_ns
	if prev_window > 0 && base_window > prev_window {
		column_cost = max(0, (base_cost - prev_cost) / f64(base_window - prev_window))
	}
	if qwen4_vk_spec_gate_crosses_boundary(gate, window, base_window) {
		column_cost = max(column_cost, QWEN4_VK_SPEC_GATE_BOUNDARY_COST*gate.ema_m1_ns)
	}
	return base_cost + f64(window-base_window)*column_cost
}

// qwen4_vk_spec_gate_expected is E[k], the expected emitted tokens of a
// round drafting k tokens.
@(private)
qwen4_vk_spec_gate_expected :: proc(source: ^Qwen4_Vk_Spec_Gate_Source, k: int) -> f32 {
	expected, reach: f32 = 1, 1
	for index in 0 ..< k {
		reach *= qwen4_vk_spec_gate_acceptance(source, index)
		expected += reach
	}
	return expected
}

// qwen4_vk_spec_gate_gain is gain[k] relative to an M=1 step; 1 when the
// M=1 cost is not measured yet.
@(private)
qwen4_vk_spec_gate_gain :: proc(gate: ^Qwen4_Vk_Spec_Gate, kind: Qwen4_Vk_Spec_Source, k: int) -> f32 {
	if gate == nil || gate.ema_m1_ns <= 0 {
		return 1
	}
	source := &gate.sources[kind]
	expected := qwen4_vk_spec_gate_expected(source, k)
	if kind == .Mtp && k == 1 && gate.mtp_pair_trials > 0 {
		expected = 1 + (gate.mtp_pair_extras + 0.5)/(gate.mtp_pair_trials + 1)
	}
	return expected*f32(gate.ema_m1_ns/qwen4_vk_spec_gate_cost(gate, source, k))
}

// qwen4_vk_spec_gate_best_gain is the best gain among the approved draft
// lengths 0..max_draft, including the plain M=1 baseline at k=0.
@(private)
qwen4_vk_spec_gate_best_gain :: proc(gate: ^Qwen4_Vk_Spec_Gate, kind: Qwen4_Vk_Spec_Source, max_draft: int) -> f32 {
	best := f32(1)
	if gate == nil || gate.ema_m1_ns <= 0 {
		return best
	}
	for k in 1 ..= min(max_draft, QWEN4_VK_SPEC_MAX_DRAFT_MTP) {
		if gain := qwen4_vk_spec_gate_gain(gate, kind, k); gain > best {
			best = gain
		}
	}
	return best
}

// qwen4_vk_spec_gate_probe_ready reports whether window candidate+1 can run
// a new probe now. A failed probe waits for its per-window backoff.
@(private)
qwen4_vk_spec_gate_probe_ready :: proc(gate: ^Qwen4_Vk_Spec_Gate, candidate: int) -> bool {
	if gate == nil || !gate.enabled || candidate <= 0 ||
	   candidate > QWEN4_VK_SPEC_MAX_DRAFT_MTP ||
	   candidate+1 > QWEN4_VK_HYBRID_BATCH_MAX_VERIFY {
		return false
	}
	window := candidate + 1
	wait := gate.probe_backoff[window]
	return wait == 0 || gate.sources[.Mtp].age[window] >= wait
}

// qwen4_vk_spec_gate_probe_fail sets the next wait for a rejected window:
// 64, 128, 256, then 512 rounds.
@(private)
qwen4_vk_spec_gate_probe_fail :: proc(gate: ^Qwen4_Vk_Spec_Gate, candidate: int) {
	if gate == nil || candidate <= 0 || candidate+1 > QWEN4_VK_HYBRID_BATCH_MAX_VERIFY {
		return
	}
	window := candidate + 1
	prev := gate.probe_backoff[window]
	next := QWEN4_VK_SPEC_GATE_PROBE_BACKOFF_MIN
	if prev >= QWEN4_VK_SPEC_GATE_PROBE_BACKOFF_MIN {
		next = min(prev*2, QWEN4_VK_SPEC_GATE_PROBE_BACKOFF_MAX)
	}
	gate.probe_backoff[window] = next
}

// qwen4_vk_spec_gate_trace sends what the gate knew when it chose `chosen`
// drafts: the cost and the tokens that it expected of each draft length from 0.
@(private, disabled = !tracy.ENABLED)
qwen4_vk_spec_gate_trace :: proc(gate: ^Qwen4_Vk_Spec_Gate, kind: Qwen4_Vk_Spec_Source, chosen, max_draft: int) {
	if !gate.enabled || gate.m1_samples < QWEN4_VK_SPEC_GATE_M1_WARMUP {
		return
	}
	buffer: [320]u8
	text := strings.builder_from_bytes(buffer[:])
	fmt.sbprintf(&text, "spec.gate kind=%s chosen=%d", "mtp" if kind == .Mtp else "ngram", chosen)
	for k in 0 ..= min(max_draft, QWEN4_VK_SPEC_MAX_DRAFT_MTP) {
		cost := qwen4_vk_spec_gate_cost(gate, &gate.sources[kind], k)
		tokens := f64(qwen4_vk_spec_gate_gain(gate, kind, k))*cost/gate.ema_m1_ns
		fmt.sbprintf(&text, " cost%d_ns=%.0f tokens%d=%.3f", k, cost, k, tokens)
	}
	tracy.message(strings.to_string(text))
}

// qwen4_vk_spec_gate_draft_len picks the draft length in [0, max_draft]
// with the best expected throughput for `kind`. A disabled gate always drafts
// `max_draft`; an enabled gate drafts nothing until it has its warm-up M=1
// samples, and at least one token on a probe round. A longer draft must beat
// the current draft by QWEN4_VK_SPEC_GATE_PROMOTE_GAIN. A demotion needs
// QWEN4_VK_SPEC_GATE_DEMOTE_GAIN and two consecutive decisions, except when
// the current draft is already a loss (gain <= 1), which pauses at once.
@(private)
qwen4_vk_spec_gate_draft_len :: proc(gate: ^Qwen4_Vk_Spec_Gate, kind: Qwen4_Vk_Spec_Source, max_draft: int) -> int {
	if max_draft <= 0 {
		return 0
	}
	if gate == nil || !gate.enabled {
		return max_draft
	}
	if gate.ema_m1_ns <= 0 || gate.m1_samples < QWEN4_VK_SPEC_GATE_M1_WARMUP {
		return 0
	}
	limit := min(max_draft, QWEN4_VK_SPEC_MAX_DRAFT_MTP)
	prev := min(gate.chosen[kind], limit)
	prev_gain: f32 = 1
	if prev > 0 {
		prev_gain = qwen4_vk_spec_gate_gain(gate, kind, prev)
	}
	best, best_gain := 0, f32(1)
	for k in 1 ..= limit {
		if gain := qwen4_vk_spec_gate_gain(gate, kind, k); gain > best_gain {
			best, best_gain = k, gain
		}
	}
	target := prev
	demoting := false
	if prev > 0 && !(prev_gain > 1) {
		target = best
	} else if prev == 0 {
		if best_gain > QWEN4_VK_SPEC_GATE_PROMOTE_GAIN {
			target = best
		}
	} else if best > prev {
		if best_gain > prev_gain*QWEN4_VK_SPEC_GATE_PROMOTE_GAIN {
			target = best
		}
	} else if best < prev {
		if best_gain > prev_gain*QWEN4_VK_SPEC_GATE_DEMOTE_GAIN {
			demoting = true
			if gate.demote_pending[kind] == best {
				gate.demote_count[kind] += 1
			} else {
				gate.demote_pending[kind] = best
				gate.demote_count[kind] = 1
			}
			if gate.demote_count[kind] >= QWEN4_VK_SPEC_GATE_DEMOTE_CONFIRM {
				target = best
			}
		}
	}
	if target == prev && !demoting {
		gate.demote_pending[kind] = 0
		gate.demote_count[kind] = 0
	} else if target != prev {
		gate.chosen[kind] = target
		gate.demote_pending[kind] = 0
		gate.demote_count[kind] = 0
	}
	if target == 0 && gate.probe {
		gate.chosen[kind] = 1
		return 1
	}
	return target
}

@(private)
qwen4_vk_spec_gate_paused :: proc(gate: ^Qwen4_Vk_Spec_Gate) -> bool {
	return gate != nil && gate.enabled && gate.pause_left > 0
}

// qwen4_vk_spec_gate_consume_pause spends one paused step on the M=1
// fallback. When the pause drains, the next round is a probe.
@(private)
qwen4_vk_spec_gate_consume_pause :: proc(gate: ^Qwen4_Vk_Spec_Gate) {
	if gate != nil && gate.pause_left > 0 {
		gate.pause_left -= 1
		gate.probe = gate.pause_left == 0
	}
}

// qwen4_vk_spec_gate_decline records that no drafter was worth running this
// round: the M=1 step that follows is the first of a backoff pause.
@(private)
qwen4_vk_spec_gate_decline :: proc(gate: ^Qwen4_Vk_Spec_Gate) {
	if gate == nil || !gate.enabled || gate.ema_m1_ns <= 0 || gate.m1_samples < QWEN4_VK_SPEC_GATE_M1_WARMUP {
		return
	}
	pause := min(max(gate.backoff, 1), QWEN4_VK_SPEC_GATE_MAX_BACKOFF)
	gate.pause_left = pause
	gate.backoff = min(pause*2, QWEN4_VK_SPEC_GATE_MAX_BACKOFF)
	gate.probe = false
}

// qwen4_vk_spec_gate_record_m1 folds one measured M=1 step duration into
// the cost baseline.
@(private)
qwen4_vk_spec_gate_record_m1 :: proc(gate: ^Qwen4_Vk_Spec_Gate, nanoseconds: f64) {
	if gate == nil || !gate.enabled || nanoseconds <= 0 {
		return
	}
	gate.m1_samples += 1
	if gate.ema_m1_ns <= 0 {
		gate.ema_m1_ns = nanoseconds
	} else if gate.m1_samples <= QWEN4_VK_SPEC_GATE_M1_WARMUP {
		gate.ema_m1_ns = min(gate.ema_m1_ns, nanoseconds)
	} else {
		gate.ema_m1_ns += QWEN4_VK_SPEC_GATE_COST_ALPHA*(nanoseconds-gate.ema_m1_ns)
	}
}

// qwen4_vk_spec_gate_record_round folds one speculative round into the
// drafter's model: `draft_len` drafts, of which the first `accepted` matched,
// in a round that took `nanoseconds`. A round that the gate chose on its own
// (not a probe) resets the backoff.
@(private)
qwen4_vk_spec_gate_record_round :: proc(
	gate: ^Qwen4_Vk_Spec_Gate, kind: Qwen4_Vk_Spec_Source, draft_len, accepted: int, nanoseconds: f64,
	skipped_pair := false,
) {
	if gate == nil || !gate.enabled || draft_len <= 0 || draft_len > QWEN4_VK_SPEC_MAX_DRAFT_MTP || nanoseconds <= 0 {
		return
	}
	source := &gate.sources[kind]
	if kind == .Mtp && draft_len == 1 {
		gate.mtp_pair_trials = gate.mtp_pair_trials*QWEN4_VK_SPEC_GATE_DECAY + 1
		gate.mtp_pair_extras = gate.mtp_pair_extras*QWEN4_VK_SPEC_GATE_DECAY + (0 if skipped_pair else f32(accepted))
	}
	window := draft_len + 1
	reopen := source.age[window] >= QWEN4_VK_SPEC_GATE_RETRY_ROUNDS &&
		source.samples[window] >= QWEN4_VK_SPEC_GATE_WINDOW_WARMUP
	source.samples[window] += 1
	if reopen {
		source.cost_ns[window] = nanoseconds
	} else if source.samples[window] <= QWEN4_VK_SPEC_GATE_WINDOW_WARMUP {
		source.warm[window][source.samples[window]-1] = nanoseconds
		source.cost_ns[window] = qwen4_vk_spec_gate_median(
			source.warm[window][:source.samples[window]],
		)
	} else {
		source.cost_ns[window] += QWEN4_VK_SPEC_GATE_COST_ALPHA*(nanoseconds-source.cost_ns[window])
	}
	for &age in source.age {
		age += 1
	}
	source.age[window] = 0
	for index in 0 ..< QWEN4_VK_SPEC_MAX_DRAFT_MTP {
		source.proposed[index] *= QWEN4_VK_SPEC_GATE_DECAY
		source.accepted[index] *= QWEN4_VK_SPEC_GATE_DECAY
	}
	// Position i was evaluated only if every earlier draft was accepted.
	for index in 0 ..< min(draft_len, accepted+1) {
		source.proposed[index] += 1
		if index < accepted {
			source.accepted[index] += 1
		}
	}
	if !gate.probe {
		gate.backoff = 1
	} else if accepted > 0 {
		gate.backoff = max(gate.backoff/2, 1)
	}
	gate.probe = false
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
	auto_draft_limit: bool,
	mtp_active_cap:  int,
	// Auto cap probe state: candidate draft length, fresh full-window samples,
	// attempts, and consecutive rounds below the approved cap.
	auto_probe_depth:      int,
	auto_probe_samples:    int,
	auto_probe_attempts:   int,
	auto_below_cap_rounds: int,
	adaptive_depth:  bool,
	adaptive_mtp_depth: int,
	mtp_min_p:       f32,
	mtp_first_prob:  f32,
	// Head probability of each draft of the current MTP chain.
	mtp_probs:       [QWEN4_VK_SPEC_MAX_DRAFT_MTP]f32,
	mtp_conf_depth:  bool,
	width:           int,
	hidden:          int,
	vocab:           int,
	draft:           [QWEN4_VK_SPEC_MAX_DRAFT_MTP]i32,
	inputs:          [QWEN4_VK_HYBRID_BATCH_MAX_VERIFY]i32,
	h_chain:         []f32,
	h_seed:          []f32,
	seed_valid:      bool,
	embed_buf:       []f32,
	// Shortlist layout: ids `0 ..< shortlist_base` (fixed), then up to
	// `shortlist_pin_cap` distinct prompt tokens at or above the base (never
	// evicted within a stream), then the recent-token ring.
	shortlist:       []u32,
	shortlist_base:  int,
	shortlist_pin_cap: int,
	shortlist_pin_n: int,
	shortlist_seen:  []u64,
	// Ring of the most recent distinct committed tokens at or above the base
	// that are not pinned; `shortlist_seen` marks exactly the pinned and ring
	// tokens.
	shortlist_hist:  []u32,
	shortlist_hist_n: int,
	shortlist_hist_head: int,
	shortlist_len:   int,
	shortlist_tile_shift: int,
	shortlist_dirty: bool,
	catchup_h:       []f32,
	catchup_tokens:  [QWEN4_MTP_KV_BATCH_MAX]i32,
	catchup_count:   int,
	mtp_origin:      int,
	recent_buf:      [QWEN4_VK_SPEC_RECENT_TOKENS]i32,
	recent_count:    int,
	chain_recent:    [QWEN4_VK_SPEC_RECENT_TOKENS + 1]i32,
	// Lazily allocated only when a non-greedy sampler is passed to
	// `qwen4_vk_spec_round`; zero in greedy mode.
	draft_sampler:           Sampler,
	draft_sampler_seeded:    bool,
	draft_logits_scratch:    []f32,
	draft_vocab_ids_scratch: []i32,
	draft_q_cache:           []Candidate,
	draft_q_offsets:         [QWEN4_VK_SPEC_MAX_DRAFT_MTP + 1]int,
	draft_q_total:           int,
	verify_logits_scratch:   []f32,
	mtp_draft_stride:        int,
	mtp_draft_vocab_ids_len: int,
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

// qwen4_vk_spec_options_valid checks the option ranges and the modes that
// need each other. `--mtp auto` needs the SpecGate to measure and grow its cap.
@(private)
qwen4_vk_spec_options_valid :: proc(options: Qwen4_Vk_Spec_Options) -> bool {
	if options.auto_draft_limit &&
	   (!options.enable_mtp || options.disable_adaptive_gate || options.adaptive_depth) {
		return false
	}
	if options.max_draft_ngram < 0 ||
	   options.max_draft_ngram > QWEN4_VK_SPEC_MAX_DRAFT_NGRAM ||
	   options.max_draft_mtp < 0 ||
	   options.max_draft_mtp > QWEN4_VK_SPEC_MAX_DRAFT_MTP ||
	   options.mtp_shortlist_capacity < 0 ||
	   options.ngram_window < 0 {
		return false
	}
	return true
}

@(private)
qwen4_vk_spec_auto_clear_probe :: proc(spec: ^Qwen4_Vk_Spec_State) {
	spec.auto_probe_depth = 0
	spec.auto_probe_samples = 0
	spec.auto_probe_attempts = 0
}

// qwen4_vk_spec_auto_plan_probe returns the draft length for this round. An
// in-flight probe requests its candidate window again until it has three
// samples. A new probe starts only when the gate wants the approved cap, its
// M=1 warm-up is complete, and acceptance at the added position is high enough.
@(private)
qwen4_vk_spec_auto_plan_probe :: proc(
	spec: ^Qwen4_Vk_Spec_State,
	gate_paused: bool,
	draft_cap: int,
	chosen_depth: int,
	mtp_cap: ^int,
) {
	if !spec.auto_draft_limit || spec.mtp_active_cap <= 0 {
		return
	}
	gate := &spec.gate
	source := &gate.sources[.Mtp]
	if spec.auto_probe_depth > 0 {
		candidate := spec.auto_probe_depth
		valid := !gate_paused && gate.enabled &&
			chosen_depth == spec.mtp_active_cap &&
			candidate == spec.mtp_active_cap+1 &&
			candidate <= draft_cap && candidate <= spec.max_draft_mtp &&
			qwen4_vk_spec_gate_acceptance(source, candidate-1) >=
				QWEN4_VK_SPEC_GATE_AUTO_MIN_ACCEPTANCE
		if valid {
			mtp_cap^ = candidate
		} else {
			qwen4_vk_spec_auto_clear_probe(spec)
		}
		return
	}
	if gate_paused || !gate.enabled || chosen_depth <= 0 ||
	   chosen_depth != spec.mtp_active_cap ||
	   spec.mtp_active_cap >= spec.max_draft_mtp ||
	   gate.ema_m1_ns <= 0 || gate.m1_samples < QWEN4_VK_SPEC_GATE_M1_WARMUP ||
	   gate.pause_left > 0 || gate.probe {
		return
	}
	candidate := min(spec.mtp_active_cap+1, min(draft_cap, spec.max_draft_mtp))
	if candidate != spec.mtp_active_cap+1 ||
	   !qwen4_vk_spec_gate_probe_ready(gate, candidate) {
		return
	}
	cap_window := chosen_depth + 1
	last := chosen_depth - 1
	if source.samples[cap_window] < QWEN4_VK_SPEC_GATE_WINDOW_WARMUP ||
	   source.age[cap_window] >= QWEN4_VK_SPEC_GATE_RETRY_ROUNDS ||
	   source.proposed[last] < 1 ||
	   source.accepted[last] < source.proposed[last]*QWEN4_VK_SPEC_GATE_AUTO_MIN_ACCEPTANCE ||
	   qwen4_vk_spec_gate_gain(gate, .Mtp, chosen_depth) <
	   qwen4_vk_spec_gate_best_gain(gate, .Mtp, chosen_depth) ||
	   qwen4_vk_spec_gate_acceptance(source, candidate-1) <
	   QWEN4_VK_SPEC_GATE_AUTO_MIN_ACCEPTANCE {
		return
	}
	window := candidate + 1
	source.samples[window] = 0
	source.age[window] = 0
	source.cost_ns[window] = 0
	spec.auto_probe_depth = candidate
	spec.auto_probe_samples = 0
	spec.auto_probe_attempts = 0
	mtp_cap^ = candidate
}

// qwen4_vk_spec_auto_after_round updates the approved auto cap after a round.
// Promotion needs three fresh full-window samples and a 1.05 gain over the best
// approved depth. A failed probe waits with exponential backoff. Sustained
// rounds below the approved cap lower it, including the plain M=1 fallback.
@(private)
qwen4_vk_spec_auto_after_round :: proc(
	spec: ^Qwen4_Vk_Spec_State,
	source_kind: Qwen4_Vk_Spec_Source,
	draft_len, chosen_depth: int,
) {
	if !spec.auto_draft_limit || spec.mtp_active_cap <= 0 || source_kind == .Ngram {
		return
	}
	gate := &spec.gate
	if source_kind == .Mtp && draft_len > 0 {
		if spec.auto_probe_depth > 0 {
			spec.auto_probe_attempts += 1
			if draft_len == spec.auto_probe_depth {
				spec.auto_probe_samples += 1
				window := draft_len + 1
				model := &gate.sources[.Mtp]
				if model.samples[window] == 1 {
					best := qwen4_vk_spec_gate_best_gain(gate, .Mtp, spec.mtp_active_cap)
					if f64(window)*gate.ema_m1_ns < QWEN4_VK_SPEC_GATE_PROBE_MIN_PEAK_GAIN*f64(best)*model.cost_ns[window] {
						gate.probe_backoff[window] = QWEN4_VK_SPEC_GATE_PROBE_BACKOFF_MAX
						qwen4_vk_spec_auto_clear_probe(spec)
						return
					}
				}
			}
			if spec.auto_probe_samples >= QWEN4_VK_SPEC_GATE_PROBE_SAMPLES {
				candidate := spec.auto_probe_depth
				model := &gate.sources[.Mtp]
				window := candidate + 1
				fresh := model.samples[window] >= QWEN4_VK_SPEC_GATE_WINDOW_WARMUP &&
					model.age[window] < QWEN4_VK_SPEC_GATE_RETRY_ROUNDS
				acceptance := qwen4_vk_spec_gate_acceptance(model, candidate-1)
				marginal := qwen4_vk_spec_gate_expected(model, candidate) -
					qwen4_vk_spec_gate_expected(model, candidate-1)
				gain := qwen4_vk_spec_gate_gain(gate, .Mtp, candidate)
				best_gain := qwen4_vk_spec_gate_best_gain(gate, .Mtp, spec.mtp_active_cap)
				if fresh && candidate == spec.mtp_active_cap+1 &&
				   acceptance >= QWEN4_VK_SPEC_GATE_AUTO_MIN_ACCEPTANCE &&
				   marginal >= QWEN4_VK_SPEC_GATE_AUTO_MIN_MARGINAL &&
				   gain > best_gain*QWEN4_VK_SPEC_GATE_PROMOTE_GAIN {
					spec.mtp_active_cap = min(candidate, spec.max_draft_mtp)
					gate.chosen[.Mtp] = spec.mtp_active_cap
					gate.probe_backoff[window] = 0
					spec.auto_below_cap_rounds = 0
				} else {
					qwen4_vk_spec_gate_probe_fail(gate, candidate)
				}
				qwen4_vk_spec_auto_clear_probe(spec)
				return
			}
			if spec.auto_probe_attempts >= QWEN4_VK_SPEC_GATE_PROBE_ATTEMPTS {
				qwen4_vk_spec_gate_probe_fail(gate, spec.auto_probe_depth)
				qwen4_vk_spec_auto_clear_probe(spec)
				return
			}
			return
		}
		used_depth := min(chosen_depth, draft_len)
		if used_depth < spec.mtp_active_cap {
			spec.auto_below_cap_rounds += 1
		} else {
			spec.auto_below_cap_rounds = 0
		}
	} else {
		qwen4_vk_spec_auto_clear_probe(spec)
		if chosen_depth < spec.mtp_active_cap {
			spec.auto_below_cap_rounds += 1
		} else {
			spec.auto_below_cap_rounds = 0
		}
	}
	if spec.auto_below_cap_rounds >= QWEN4_VK_SPEC_GATE_AUTO_SHRINK_ROUNDS &&
	   spec.mtp_active_cap > 1 {
		target := max(chosen_depth, 1)
		target = min(target, spec.mtp_active_cap-1)
		spec.mtp_active_cap = max(target, 1)
		gate.chosen[.Mtp] = min(gate.chosen[.Mtp], spec.mtp_active_cap)
		spec.auto_below_cap_rounds = 0
		next_window := min(spec.mtp_active_cap+2, QWEN4_VK_HYBRID_BATCH_MAX_VERIFY)
		if next_window > spec.mtp_active_cap+1 && gate.probe_backoff[next_window] == 0 {
			gate.probe_backoff[next_window] = QWEN4_VK_SPEC_GATE_PROBE_BACKOFF_MIN
		}
	}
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
	if !qwen4_vk_spec_options_valid(options) {
		return .Invalid_Argument
	}
	if executor.weights == nil {
		return .Invalid_Argument
	}
	if options.enable_mtp && options.mtp_gpu.resident_experts > 0 &&
	   !executor.weights.is_fitq &&
	   !qwen4_matrix_dtype(executor.weights.token_embd.dtype) {
		spec.last_mtp_err = .Unsupported_Weights
		return .Mtp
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
	built.adaptive_depth = options.adaptive_depth
	built.gate = Qwen4_Vk_Spec_Gate{
		enabled = !options.disable_adaptive_gate && !options.adaptive_depth,
		fitq    = executor.weights.is_fitq,
		backoff = 1,
	}
	built.max_draft_ngram = max_ngram
	built.max_draft_mtp = max_mtp
	built.auto_draft_limit = options.auto_draft_limit
	built.mtp_active_cap = min(max_mtp, QWEN4_VK_SPEC_DEFAULT_MTP_CAP) if options.auto_draft_limit else max_mtp
	built.adaptive_mtp_depth = built.mtp_active_cap
	built.mtp_min_p = options.mtp_min_p
	built.mtp_conf_depth = !options.disable_mtp_confidence_depth &&
		os.get_env(QWEN4_VK_SPEC_CONF_DEPTH_ENV, context.temp_allocator) != "0"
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
		batch_reserve := qwen4_vk_hybrid_batch_device_bytes_at(executor, qwen4_vk_hybrid_resident_chunk(executor)) if executor.batch == nil else 0
		mtp_options := Qwen4_Mtp_Vk_Options {
			ctx              = &executor.ctx,
			initial_capacity = executor.kv_initial_rows,
			kv_paged         = executor.kv_paged,
			vram_budget      = executor.plan_budget_bytes,
			vram_reserve     = batch_reserve,
			router_mode      = executor.router_mode,
			gpu              = options.mtp_gpu,
		}
		if env_shortlist := strings.trim_space(os.get_env(QWEN4_VK_SPEC_SHORTLIST_ENV, context.temp_allocator)); len(env_shortlist) > 0 {
			mtp_options.shortlist_capacity = qwen4_vk_spec_parse_shortlist(env_shortlist, built.vocab)
		} else if options.mtp_shortlist_capacity > 0 && options.mtp_shortlist_capacity < built.vocab {
			mtp_options.shortlist_capacity = options.mtp_shortlist_capacity
		}
		if mtp_weights.is_fitq && !vk.fitq_gemv_shortlist_supported(mtp_weights.fitq_output.code) {
			mtp_options.shortlist_capacity = 0
		}
		if mtp_weights.is_fitq && executor.trunk_enabled && executor.fitq_vk != nil && executor.fitq_vk.output.n > 0 {
			mtp_options.shared_fitq_output = &executor.fitq_vk.output
			built.shared_output = true
		} else if executor.trunk_enabled &&
		   executor.output_weight.handle != 0 &&
		   executor.output_kernel == mtp_weights.output.dtype &&
		   raw_data(executor.weights.output.data) == raw_data(mtp_weights.output.data) {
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
			spec.last_mtp_err = mtp_err
			return .Mtp
		}
		built.mtp_ready = true
		// The drafter resolves the executor's active LoRA runtime on every
		// step, so a later validated swap is observed without changing this
		// state pointer.
		built.mtp.lora = &executor.lora
		if mtp_options.shortlist_capacity > 0 && mtp_options.shortlist_capacity < built.vocab {
			tile_shift := 4 if mtp_weights.is_fitq else 0
			entries_cap := mtp_options.shortlist_capacity >> uint(tile_shift)
			entries_vocab := (built.vocab + (1 << uint(tile_shift)) - 1) >> uint(tile_shift)
			built.shortlist_tile_shift = tile_shift
			shortlist, shortlist_err := make([]u32, entries_cap, allocator, loc)
			if shortlist_err != nil {
				return .Out_Of_Memory
			}
			built.shortlist = shortlist
			seen, seen_err := make([]u64, (entries_vocab+63)/64, allocator, loc)
			if seen_err != nil {
				return .Out_Of_Memory
			}
			built.shortlist_seen = seen
			layout := qwen4_vk_spec_shortlist_layout(entries_cap)
			hist, hist_err := make([]u32, max(layout.ring, 1), allocator, loc)
			if hist_err != nil {
				return .Out_Of_Memory
			}
			built.shortlist_hist = hist
			built.shortlist_base = layout.base
			built.shortlist_pin_cap = layout.pins
			qwen4_vk_spec_shortlist_fill_base(built.shortlist, layout.base)
			built.shortlist_dirty = true
		}
		if built.mtp.gpu.active > 0 {
			catchup_h, catchup_err := make([]f32, QWEN4_MTP_KV_BATCH_MAX*built.hidden, allocator, loc)
			if catchup_err != nil {
				return .Out_Of_Memory
			}
			built.catchup_h = catchup_h
		}
	}

	built.ready = true
	spec^ = built
	// The writer thread keeps the address of its state, thus it starts after the
	// last copy of the drafter.
	if spec.mtp_ready {
		gpu := &spec.mtp.gpu
		_ = residency_sync_init(&gpu.heat_sync, &gpu.heat, gpu.heat_path, spec.mtp.allocator)
	}
	if spec.mtp_ready {
		spec.mtp.owner_executor = executor
		if spec.mtp.gpu.active > 0 {
			executor.mtp_prefill = &spec.mtp
		}
	}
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
	if spec.executor != nil && spec.executor.mtp_prefill == &spec.mtp {
		spec.executor.mtp_prefill = nil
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
	delete(spec.h_chain, allocator, loc)
	delete(spec.h_seed, allocator, loc)
	delete(spec.embed_buf, allocator, loc)
	delete(spec.shortlist, allocator, loc)
	delete(spec.shortlist_seen, allocator, loc)
	delete(spec.shortlist_hist, allocator, loc)
	delete(spec.catchup_h, allocator, loc)
	sampler_destroy(&spec.draft_sampler)
	delete(spec.draft_logits_scratch, allocator, loc)
	delete(spec.draft_vocab_ids_scratch, allocator, loc)
	delete(spec.draft_q_cache, allocator, loc)
	delete(spec.verify_logits_scratch, allocator, loc)
	spec^ = {}
}

// qwen4_vk_spec_align_mtp_prefill rewinds the MTP cache cursor after the
// trunk restores an earlier prompt snapshot. MTP KV rows `0 ..< pos` are
// written by prefill only and decode always writes at or after the checkpoint
// end, so a rewind keeps the prefix cache valid and lets the next prefill pair
// its first token with the restored trunk hidden state. When MTP is inactive
// or already excluded from prefill this is a no-op.
qwen4_vk_spec_align_mtp_prefill :: proc(spec: ^Qwen4_Vk_Spec_State, position: int) -> bool {
	if spec == nil || !spec.mtp_ready || spec.mtp.gpu.active == 0 {
		return true
	}
	if !qwen4_vk_hybrid_mtp_aligned(&spec.mtp, spec.state) {
		return true
	}
	spec.catchup_count = 0
	return qwen4_mtp_vk_rewind(&spec.mtp, position)
}

// qwen4_vk_spec_settle writes the drafter rows that still wait for the next
// draft, so that a prefill or a snapshot can continue from the state as it is
// between two rounds. It reports false when the drafter did not follow the trunk.
qwen4_vk_spec_settle :: proc(spec: ^Qwen4_Vk_Spec_State) -> bool {
	if spec == nil || !spec.mtp_ready || spec.mtp.gpu.active == 0 || !qwen4_vk_hybrid_mtp_aligned(&spec.mtp, spec.state) {
		return true
	}
	if spec.catchup_count > 0 {
		if err := qwen4_mtp_vk_append_kv_host(
			&spec.mtp, spec.catchup_h[:spec.catchup_count*spec.hidden], spec.catchup_tokens[:spec.catchup_count],
			spec.executor.weights.token_embd, spec.mtp.pos,
		); err != .None {
			spec.last_mtp_err = err
			return false
		}
		spec.catchup_count = 0
	}
	return spec.mtp_origin == 0 && spec.mtp.pos == max(spec.state.pos-1, 0)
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
	spec.catchup_count = 0
	if len(spec.shortlist_seen) > 0 {
		mem.zero_slice(spec.shortlist_seen)
	}
	spec.shortlist_hist_n = 0
	spec.shortlist_hist_head = 0
	spec.shortlist_pin_n = 0
	spec.shortlist_len = 0
	spec.shortlist_dirty = true
	spec.stats = {}
	spec.draft_sampler_seeded = false
	// The gate loses its cost evidence, so the approved auto cap returns to
	// its default. A fixed --mtp N keeps its configured cap.
	spec.mtp_active_cap = min(spec.max_draft_mtp, QWEN4_VK_SPEC_DEFAULT_MTP_CAP) if spec.auto_draft_limit else spec.max_draft_mtp
	spec.adaptive_mtp_depth = spec.mtp_active_cap
	spec.auto_probe_depth = 0
	spec.auto_probe_samples = 0
	spec.auto_probe_attempts = 0
	spec.auto_below_cap_rounds = 0
	spec.draft_q_total = 0
	gate_enabled := spec.gate.enabled
	gate_fitq := spec.gate.fitq
	spec.gate = Qwen4_Vk_Spec_Gate{enabled = gate_enabled, fitq = gate_fitq, backoff = 1}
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
	if spec.executor.batch != nil {
		history := &spec.executor.batch.verify_state
		total += history.gdn_inputs.size + history.ple_history.size
	}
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

// qwen4_vk_spec_ingest feeds committed tokens to the n-gram drafter, the
// recent-token ring, and the O(1) prompt/history shortlist tracker. `pin`
// marks prompt tokens: they are kept in the shortlist for the whole stream
// while its pinned slots last, and go to the ring after that.
@(private)
qwen4_vk_spec_ingest :: proc(spec: ^Qwen4_Vk_Spec_State, tokens: []i32, pin := false) {
	if spec.enable_ngram {
		ngram_drafter_ingest(&spec.drafter, tokens)
	}
	has_seen := len(spec.shortlist_seen) > 0
	for token in tokens {
		if spec.recent_count < QWEN4_VK_SPEC_RECENT_TOKENS {
			spec.recent_buf[spec.recent_count] = token
			spec.recent_count += 1
		} else {
			copy(spec.recent_buf[:], spec.recent_buf[1:])
			spec.recent_buf[QWEN4_VK_SPEC_RECENT_TOKENS - 1] = token
		}
		if has_seen {
			qwen4_vk_spec_shortlist_note(spec, token, pin)
		}
	}
}

// qwen4_vk_spec_shortlist_note adds `token` to the shortlist when it is at or
// above the low-id base and not already there: into a free pinned slot when
// `pin` is set, otherwise into the recent-token ring. A full ring evicts its
// oldest entry, so the shortlist keeps following the stream instead of
// freezing once the ring fills.
@(private)
qwen4_vk_spec_shortlist_note :: proc(spec: ^Qwen4_Vk_Spec_State, token: i32, pin := false) {
	ring := spec.shortlist_hist
	if token < 0 || int(token) >= spec.vocab {
		return
	}
	idx := int(token) >> uint(spec.shortlist_tile_shift)
	if idx < spec.shortlist_base {
		return
	}
	bit := u64(1) << u64(idx&63)
	if spec.shortlist_seen[idx>>6]&bit != 0 {
		return
	}
	if pin && spec.shortlist_pin_n < spec.shortlist_pin_cap {
		spec.shortlist[spec.shortlist_base+spec.shortlist_pin_n] = u32(idx)
		spec.shortlist_pin_n += 1
		spec.shortlist_seen[idx>>6] |= bit
		spec.shortlist_dirty = true
		return
	}
	if len(ring) == 0 {
		return
	}
	if spec.shortlist_hist_n == len(ring) {
		old := int(ring[spec.shortlist_hist_head])
		spec.shortlist_seen[old>>6] &~= u64(1) << u64(old&63)
	} else {
		spec.shortlist_hist_n += 1
	}
	ring[spec.shortlist_hist_head] = u32(idx)
	spec.shortlist_hist_head = (spec.shortlist_hist_head + 1) % len(ring)
	spec.shortlist_seen[idx>>6] |= bit
	spec.shortlist_dirty = true
}

@(private)
qwen4_vk_spec_shortlist_ids :: proc(spec: ^Qwen4_Vk_Spec_State, extra_token: i32) -> []u32 {
	if len(spec.shortlist) == 0 {
		return nil
	}
	if len(spec.shortlist_seen) == 0 {
		recent := spec.chain_recent[:spec.recent_count + 1]
		copy(recent, spec.recent_buf[:spec.recent_count])
		recent[spec.recent_count] = extra_token
		n := qwen4_mtp_vk_build_shortlist(spec.shortlist, recent, spec.vocab)
		return spec.shortlist[:n]
	}
	qwen4_vk_spec_shortlist_note(spec, extra_token)
	if spec.shortlist_dirty {
		// The base and pinned prefix are already in place; only the ring
		// tail moves. Its order does not matter, only its members.
		start := spec.shortlist_base + spec.shortlist_pin_n
		count := min(spec.shortlist_hist_n, len(spec.shortlist)-start)
		copy(spec.shortlist[start:][:count], spec.shortlist_hist[:count])
		spec.shortlist_len = start + count
		spec.shortlist_dirty = false
	}
	return spec.shortlist[:spec.shortlist_len]
}

// Qwen4_Vk_Spec_Shortlist_Layout splits a shortlist capacity into the low-id
// base and the pinned-prompt and recent-ring slots above it.
Qwen4_Vk_Spec_Shortlist_Layout :: struct {
	base, pins, ring: int,
}

// qwen4_vk_spec_shortlist_layout sizes the shortlist regions for `capacity`:
// capacity/8 (at most 4096) slots each for pinned prompt tokens and the recent
// ring, the rest for the base ids `0 ..< base`. Low ids are the earliest BPE
// merges and so the most frequent tokens; the pinned and ring slots carry the
// rare, domain or non-ASCII tokens this stream actually uses.
qwen4_vk_spec_shortlist_layout :: proc(capacity: int) -> Qwen4_Vk_Spec_Shortlist_Layout {
	if capacity <= 0 {
		return {}
	}
	extra := min(capacity/QWEN4_VK_SPEC_SHORTLIST_EXTRA_DIV, QWEN4_VK_SPEC_SHORTLIST_EXTRA_MAX)
	return {base = capacity - 2*extra, pins = extra, ring = extra}
}

// qwen4_vk_spec_shortlist_fill_base writes the fixed base ids `0 ..< base`.
@(private)
qwen4_vk_spec_shortlist_fill_base :: proc(shortlist: []u32, base: int) {
	for id in 0 ..< min(base, len(shortlist)) {
		shortlist[id] = u32(id)
	}
}

// qwen4_vk_spec_parse_shortlist reads a shortlist capacity in tokens from
// QWEN4_VK_SPEC_SHORTLIST_ENV. Empty, malformed, non-positive values and
// values at or above `vocab` select the full head (0).
qwen4_vk_spec_parse_shortlist :: proc(value: string, vocab: int) -> int {
	capacity, ok := strconv.parse_int(strings.trim_space(value), 10)
	if !ok || capacity <= 0 || capacity >= vocab {
		return 0
	}
	return capacity
}

@(private)
qwen4_vk_spec_queue_catchup :: proc(spec: ^Qwen4_Vk_Spec_State, h_row: []f32, token: i32) -> Qwen4_Vk_Spec_Error {
	if !spec.mtp_ready || spec.mtp.gpu.active == 0 || len(spec.catchup_h) == 0 ||
	   (spec.state != nil && !qwen4_vk_hybrid_mtp_aligned(&spec.mtp, spec.state)) {
		return .None
	}
	weights := spec.executor.weights
	if spec.catchup_count >= QWEN4_MTP_KV_BATCH_MAX-1 {
		err := qwen4_mtp_vk_append_kv_host(
			&spec.mtp,
			spec.catchup_h[:spec.catchup_count*spec.hidden],
			spec.catchup_tokens[:spec.catchup_count],
			weights.token_embd,
			spec.mtp.pos,
		)
		if err != .None {
			spec.last_mtp_err = err
			return .Mtp
		}
		spec.catchup_count = 0
	}
	copy(spec.catchup_h[spec.catchup_count*spec.hidden:][:spec.hidden], h_row[:spec.hidden])
	spec.catchup_tokens[spec.catchup_count] = token
	spec.catchup_count += 1
	return .None
}

// qwen4_vk_spec_draft_mtp drafts up to `count` tokens with the GPU
// blk.40 head, starting from the committed trunk seed and the embedding of
// `cur_token`. Any pending exact target KV catch-up cells are fused into step 0.
// When `mtp_min_p > 0`, chaining stops once a draft token's probability falls
// below `mtp_min_p`; with `mtp_conf_depth` it also stops once the calibrated
// SpecGate says the next draft would not pay (`qwen4_vk_spec_gate_extend_chain`).
// An active auto-cap probe drafts its full candidate window so the cost model
// can measure it.
// Returns how many drafts were produced and the MTP cell index written by
// step 0.
// qwen4_vk_spec_ensure_sampling_scratch lazily allocates the draft sampler,
// logit buffers and draft distribution cache needed for non-greedy
// speculative verification. Greedy runs never call this, so greedy memory
// usage and allocation count stay unchanged.
@(private)
qwen4_vk_spec_ensure_sampling_scratch :: proc(
	spec: ^Qwen4_Vk_Spec_State,
	sampler: ^Sampler,
) -> Qwen4_Vk_Spec_Error {
	if spec.enable_mtp {
		draft_cap := len(spec.shortlist) > 0 ? len(spec.shortlist) << uint(spec.shortlist_tile_shift) : spec.vocab
		draft_seed := sampler.params.seed ~ 0xD6E8_FEB8_6659_FD93
		want_bits := (spec.vocab + 63) / 64
		if spec.draft_sampler.vocab_size < draft_cap || len(spec.draft_sampler.repeat_bits) < want_bits {
			sampler_destroy(&spec.draft_sampler)
			draft_params := sampler.params
			draft_params.seed = draft_seed
			draft_sampler, init_err := sampler_init(draft_params, draft_cap, spec.allocator, repeat_vocab_size = spec.vocab)
			if init_err != nil {
				return .Out_Of_Memory
			}
			spec.draft_sampler = draft_sampler
			spec.draft_sampler_seeded = true
		} else if !spec.draft_sampler_seeded || spec.draft_sampler.params.seed != draft_seed {
			spec.draft_sampler.params = sampler.params
			spec.draft_sampler.params.seed = draft_seed
			spec.draft_sampler.rng = draft_seed
			spec.draft_sampler_seeded = true
		}
		want_logits := spec.max_draft_mtp * draft_cap
		if len(spec.draft_logits_scratch) < want_logits {
			delete(spec.draft_logits_scratch, spec.allocator)
			buf, alloc_err := make([]f32, want_logits, spec.allocator)
			if alloc_err != nil {
				spec.draft_logits_scratch = nil
				return .Out_Of_Memory
			}
			spec.draft_logits_scratch = buf
		}
		max_dist_row := 1
		if sampler.params.temp > 0 && !math.is_inf(sampler.params.temp) {
			if sampler.params.top_k > 0 {
				max_dist_row = min(int(sampler.params.top_k), draft_cap)
			} else {
				max_dist_row = draft_cap
			}
		}
		want_q := spec.max_draft_mtp * max(max_dist_row, 1)
		if len(spec.draft_q_cache) < want_q {
			delete(spec.draft_q_cache, spec.allocator)
			cache, cache_err := make([]Candidate, want_q, spec.allocator)
			if cache_err != nil {
				spec.draft_q_cache = nil
				return .Out_Of_Memory
			}
			spec.draft_q_cache = cache
		}
		if len(spec.shortlist) > 0 && len(spec.draft_vocab_ids_scratch) < draft_cap {
			delete(spec.draft_vocab_ids_scratch, spec.allocator)
			ids, alloc_err := make([]i32, draft_cap, spec.allocator)
			if alloc_err != nil {
				spec.draft_vocab_ids_scratch = nil
				return .Out_Of_Memory
			}
			spec.draft_vocab_ids_scratch = ids
		}
	}
	if !spec.executor.trunk_enabled {
		want_verify := QWEN4_VK_HYBRID_BATCH_MAX_VERIFY * spec.vocab
		if len(spec.verify_logits_scratch) < want_verify {
			delete(spec.verify_logits_scratch, spec.allocator)
			buf, alloc_err := make([]f32, want_verify, spec.allocator)
			if alloc_err != nil {
				spec.verify_logits_scratch = nil
				return .Out_Of_Memory
			}
			spec.verify_logits_scratch = buf
		}
	}
	return .None
}

@(private)
qwen4_vk_spec_draft_mtp :: proc(
	spec: ^Qwen4_Vk_Spec_State,
	pool: ^tensor.Thread_Pool,
	cur_token: i32,
	count: int,
	sampler: ^Sampler = nil,
	history: []i32 = nil,
) -> (produced: int, step0_pos: int, err: Qwen4_Vk_Spec_Error) {
	tracy.zone("qwen4.mtp_draft")
	base := spec.mtp.pos
	saved_catchup := spec.catchup_count
	weights := spec.executor.weights
	h_in := spec.h_seed
	token_in := cur_token
	gpu_chain := spec.mtp.gpu.active > 0
	sampling := sampler != nil && !sampler_is_greedy(sampler.params)
	probing := spec.auto_draft_limit && spec.auto_probe_depth == count
	step0_pos = base + (saved_catchup if gpu_chain else 0)
	spec.mtp_draft_stride = 0
	spec.mtp_draft_vocab_ids_len = 0
	spec.draft_q_total = 0
	ple_roll := spec.state != nil ? spec.state.ple.history : [2]i32{-1, -1}
	if spec.state == nil || spec.state.pos == 0 {
		ple_roll = {-1, -1}
	}
	ple_roll = {ple_roll[1], cur_token}
	shortlist_ids: []u32
	draft_vocab_ids: []i32
	for step in 0 ..< count {
		packed_embedding: []u8
		if weights.is_fitq {
			qwen4_fitq_embed_row(weights.fitq_token_embd, int(token_in), spec.width, spec.embed_buf)
		} else if gpu_chain && weights.token_embd.dtype == .IQ4_NL {
			row_bytes := tensor.dtype_byte_size(.IQ4_NL, spec.width)
			packed_embedding = weights.token_embd.data[int(token_in)*row_bytes:][:row_bytes]
		} else {
			cpu.embed_row(weights.token_embd.data, weights.token_embd.dtype, int(token_in), spec.width, spec.embed_buf)
		}
		if len(spec.shortlist) > 0 && ((!gpu_chain && !sampling) || step == 0) {
			shortlist_ids = qwen4_vk_spec_shortlist_ids(spec, token_in)
			if sampling {
				tile_size := 1 << uint(spec.shortlist_tile_shift)
				draft_vocab_ids = spec.draft_vocab_ids_scratch[:len(shortlist_ids)*tile_size]
				for id, idx in shortlist_ids {
					for lane in 0 ..< tile_size {
						draft_vocab_ids[idx*tile_size+lane] = i32(int(id)*tile_size+lane)
					}
				}
				spec.mtp_draft_vocab_ids_len = len(draft_vocab_ids)
			}
		}
		h_out := spec.h_chain if !gpu_chain && step+1 < count else nil
		catchup_h: []f32
		catchup_tokens: []i32
		if gpu_chain && step == 0 && spec.catchup_count > 0 {
			catchup_h = spec.catchup_h[:spec.catchup_count*spec.hidden]
			catchup_tokens = spec.catchup_tokens[:spec.catchup_count]
		}
		logits_out: []f32
		if sampling {
			logit_count := len(draft_vocab_ids) > 0 ? len(draft_vocab_ids) : spec.vocab
			spec.mtp_draft_stride = logit_count
			logits_out = spec.draft_logits_scratch[step*logit_count:(step+1)*logit_count]
		}
		result, step_err := qwen4_mtp_vk_run_step(
			&spec.mtp, pool, h_in, spec.embed_buf, shortlist_ids, logits_out, h_out,
			gpu_chain && step > 0, packed_embedding, catchup_h, catchup_tokens, weights.token_embd,
			skip_argmax = sampling,
			reuse_shortlist = gpu_chain && step > 0 && len(shortlist_ids) > 0,
		)
		if step_err != .None {
			spec.last_mtp_err = step_err
			spec.catchup_count = saved_catchup
			_ = qwen4_mtp_vk_rewind(&spec.mtp, base)
			return 0, base, .Mtp
		}
		draft_token := result.draft_token
		draft_prob := result.draft_prob
		if sampling {
			q_dist := build_dist_with_params(
				&spec.draft_sampler,
				sampler.params,
				logits_out,
				history,
				spec.draft[:step],
				draft_vocab_ids,
			)
			if len(q_dist) == 0 {
				spec.last_mtp_err = .Non_Finite_Logits
				spec.catchup_count = saved_catchup
				_ = qwen4_mtp_vk_rewind(&spec.mtp, base)
				return 0, base, .Mtp
			}
			start := spec.draft_q_total
			ensure(
				start + len(q_dist) <= len(spec.draft_q_cache),
				"draft distribution cache is too small",
			)
			copy(spec.draft_q_cache[start:start+len(q_dist)], q_dist)
			spec.draft_q_offsets[step] = start
			spec.draft_q_total = start + len(q_dist)
			spec.draft_q_offsets[step+1] = spec.draft_q_total
			draft_token = sample_from_dist(&spec.draft_sampler, q_dist)
			draft_prob = f32(dist_prob_linear(q_dist, draft_token))
		}
		if step == 0 {
			spec.catchup_count = 0
			spec.mtp_first_prob = draft_prob
		}
		spec.draft[step] = draft_token
		spec.mtp_probs[step] = draft_prob
		produced = step + 1
		h_in = h_out
		token_in = draft_token
		if spec.mtp_min_p > 0 && draft_prob < spec.mtp_min_p {
			break
		}
		if produced < count && spec.mtp_conf_depth && !probing &&
		   !qwen4_vk_spec_gate_extend_chain(&spec.gate, spec.mtp_probs[:produced], sampled = sampling) {
			break
		}
		if produced < count {
			qwen4_vk_spec_prefetch_ple_token(spec, draft_token, ple_roll)
			ple_roll = {ple_roll[1], draft_token}
		}
	}
	return produced, step0_pos, .None
}

// qwen4_vk_spec_prefetch_ple_token starts the PLE read of one known verify
// token. The next draft step runs on the GPU while the PLE worker reads its
// rows from the table into the page cache. It leaves a run that is still in
// flight alone, so a slow read cannot delay the draft.
@(private)
qwen4_vk_spec_prefetch_ple_token :: proc(spec: ^Qwen4_Vk_Spec_State, token: i32, history: [2]i32) {
	if ODIN_OS != .Linux || spec == nil || spec.executor == nil || spec.state == nil ||
	   spec.executor.batch == nil {
		return
	}
	state := spec.state
	batch := spec.executor.batch
	if !batch.has_ple || !state.ple.has_table || spec.executor.weights == nil {
		return
	}
	cfg := &spec.executor.weights.cfg
	heads := 2*cfg.ple.heads_per_ngram
	rows: [32]i32
	if heads <= 0 || heads > len(rows) || qwen4_ple_batch_prefetch_busy(&batch.ple_scratch) {
		return
	}
	qwen4_batch_ple_rows(cfg, state, []i32{token}, rows[:heads], history)
	job := &batch.ple_scratch.prefetch
	if job.count > 0 {
		covered := true
		for row in rows[:heads] {
			if qwen4_ple_batch_cache_resident(&state.ple.cache, int(row)) {
				continue
			}
			found := false
			for queued in job.rows[:job.count] {
				if queued == row {
					found = true
					break
				}
			}
			if !found {
				covered = false
				break
			}
		}
		if covered {
			return
		}
	}
	qwen4_ple_batch_prefetch(&state.ple.cache, &batch.ple_scratch, rows[:heads])
}

// qwen4_vk_spec_begin starts a new stream after the caller prefills the
// bound state. `prompt` and `first_token` seed the drafter history.
qwen4_vk_spec_begin :: proc(
	spec: ^Qwen4_Vk_Spec_State,
	prompt: []i32,
	first_token: i32,
) -> Qwen4_Vk_Spec_Error {
	if spec == nil || !spec.ready || first_token < 0 || int(first_token) >= spec.vocab ||
	   spec.state.pos < 0 || spec.state.pos > spec.state.max_seq {
		return .Invalid_Argument
	}
	for token in prompt {
		if token < 0 || int(token) >= spec.vocab {
			return .Invalid_Argument
		}
	}

	prefilled_pos := spec.mtp.pos
	prefilled_lora_runtime := spec.mtp.lora_cache_runtime
	prefilled_lora_generation := spec.mtp.lora_cache_generation
	if spec.mtp_ready && spec.mtp.gpu.active > 0 && prefilled_pos > 0 && prefilled_pos < spec.state.pos-1 {
		spec.last_mtp_err = .Invalid_Argument
		return .Mtp
	}
	// An image prefill skipped the MTP cache; the reset below must not hide
	// that, or drafting would run on a cache that misses those rows.
	prefill_skipped := spec.mtp_ready && spec.mtp.prefill_skipped
	qwen4_vk_spec_reset(spec)
	if prefill_skipped {
		spec.mtp.prefill_skipped = true
	}
	if spec.mtp_ready && spec.mtp.gpu.active > 0 && spec.state.pos > 0 && prefilled_pos >= spec.state.pos-1 {
		spec.mtp.pos = spec.state.pos - 1
		// The executor prefilled these MTP cache rows before spec_begin ran;
		// keep the identity that produced them so the first draft can reuse the
		// cache without mistaking a reset for an adapter swap, and so a real
		// swap still rejects it.
		if prefilled_pos > 0 && !prefill_skipped {
			spec.mtp.lora_cache_runtime = prefilled_lora_runtime
			spec.mtp.lora_cache_generation = prefilled_lora_generation
		}
	}
	spec.mtp_origin = max(0, spec.state.pos-1-spec.mtp.pos)
	qwen4_vk_spec_ingest(spec, prompt, pin = true)
	qwen4_vk_spec_ingest(spec, []i32{first_token})
	if spec.state.pos > 0 {
		copy(spec.h_seed, spec.state.res_hc[:spec.hidden])
		spec.seed_valid = true
	}
	return .None
}

@(private)
qwen4_vk_spec_settle_m1 :: proc(
	spec: ^Qwen4_Vk_Spec_State, current, next: i32, skipped_pair: bool, round_ns, m1_ns: u64,
) -> Qwen4_Vk_Spec_Error {
	stats := &spec.stats
	if skipped_pair {
		matched := next == spec.draft[0]
		qwen4_vk_spec_observe_mtp(&spec.gate, spec.mtp_first_prob, matched, 0)
		qwen4_vk_spec_gate_record_round(&spec.gate, .Mtp, 1, int(matched), f64(round_ns), skipped_pair = true)
		qwen4_vk_spec_record(stats, .Mtp, 1, spec_result(0, next))
		stats.mtp_skipped += 1
		stats.rounds += 1
	} else {
		if spec.seed_valid {
			qwen4_vk_spec_queue_catchup(spec, spec.h_seed, current) or_return
		}
		qwen4_vk_spec_record(stats, .None, 0, spec_result(0, next))
	}
	qwen4_vk_spec_gate_record_m1(&spec.gate, f64(m1_ns))
	return .None
}

// qwen4_vk_spec_round consumes `current` at the bound state's position
// and writes one verified continuation. Call spec_begin after prefill and
// pass the final emitted token as `current` on each subsequent round.
// A stop token anywhere in the emitted prefix ends the round at that token.
// On error the round emits nothing and the caller must abandon the stream.
qwen4_vk_spec_round :: proc(
	spec: ^Qwen4_Vk_Spec_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	current: i32,
	out: []i32,
	stop_tokens: []i32 = nil,
	sampler: ^Sampler = nil,
	history: []i32 = nil,
) -> (written: int, err: Qwen4_Vk_Spec_Error) {
	tracy.zone("qwen4.spec_round")
	if spec == nil || !spec.ready || scratch == nil || len(out) == 0 ||
	   current < 0 || int(current) >= spec.vocab {
		return 0, .Invalid_Argument
	}
	sampling := sampler != nil && !sampler_is_greedy(sampler.params)
	if sampling {
		if sampler.vocab_size < spec.vocab {
			return 0, .Invalid_Argument
		}
		qwen4_vk_spec_ensure_sampling_scratch(spec, sampler) or_return
	}
	state := spec.state
	pos := state.pos
	if pos < 0 || pos >= state.max_seq {
		return 0, .Invalid_Argument
	}
	executor := spec.executor
	mtp_step0_pos := spec.mtp.pos
	gate_paused := qwen4_vk_spec_gate_paused(&spec.gate)
	draft_cap := min(QWEN4_VK_SPEC_MAX_DRAFT_MTP, len(out) - 1, state.max_seq - pos - 1)
	ngram_cap := 0
	mtp_limit := 0
	mtp_cap := 0
	chosen_mtp_depth := 0
	when tracy.ENABLED {
		draft_ns: u64
		trace_depth := 0
		trace_reason := "paused"
	}
	mtp_live := spec.mtp_ready && qwen4_vk_hybrid_mtp_aligned(&spec.mtp, state)
	if !gate_paused && draft_cap > 0 {
		ngram_cap = spec.enable_ngram ? qwen4_vk_spec_gate_draft_len(&spec.gate, .Ngram, min(draft_cap, spec.max_draft_ngram)) : 0
		mtp_limit = min(draft_cap, spec.mtp_active_cap)
		if spec.adaptive_depth {
			mtp_limit = min(mtp_limit, spec.adaptive_mtp_depth)
		}
		mtp_cap = spec.enable_mtp && mtp_live && spec.seed_valid ? qwen4_vk_spec_gate_draft_len(&spec.gate, .Mtp, mtp_limit) : 0
		chosen_mtp_depth = mtp_cap
		if spec.auto_draft_limit {
			qwen4_vk_spec_auto_plan_probe(spec, gate_paused, draft_cap, chosen_mtp_depth, &mtp_cap)
		}
		when tracy.ENABLED {
			if spec.enable_ngram {
				qwen4_vk_spec_gate_trace(&spec.gate, .Ngram, ngram_cap, min(draft_cap, spec.max_draft_ngram))
			}
			if spec.enable_mtp && mtp_live && spec.seed_valid {
				qwen4_vk_spec_gate_trace(&spec.gate, .Mtp, mtp_cap, max(mtp_limit, mtp_cap))
			}
			trace_depth = ngram_cap
			trace_reason = "no_draft"
			if ngram_cap == 0 && mtp_cap == 0 && (spec.enable_ngram || mtp_live && spec.seed_valid) {
				trace_reason = "first" if spec.gate.m1_samples < QWEN4_VK_SPEC_GATE_M1_WARMUP else "gate"
			}
		}
	}
	// Grow the drafter's physical caches to fit the configured draft depth and
	// any probe window before any draft touches them; the copy needs an idle
	// device. Clamp to `spec.mtp.max_seq` so the final tokens before the
	// ceiling do not trip `Position_Overflow`.
	need_depth := max(max(spec.mtp_active_cap, spec.auto_probe_depth), max(mtp_cap, 1))
	need_mtp_cap := min(pos + need_depth, spec.mtp.max_seq)
	if spec.mtp_ready && spec.mtp.capacity < need_mtp_cap {
		if drain_err := qwen4_vk_hybrid_wait_pending(executor); drain_err != .None {
			spec.last_hybrid_err = drain_err
			return 0, .Hybrid
		}
		if drain_err := qwen4_vk_hybrid_drain_promotions(executor); drain_err != .None {
			spec.last_hybrid_err = drain_err
			return 0, .Hybrid
		}
		if grow_err := qwen4_mtp_vk_ensure_capacity(&spec.mtp, need_mtp_cap); grow_err != .None {
			spec.last_mtp_err = grow_err
			return 0, .Mtp
		}
	}
	mtp_live = spec.mtp_ready && qwen4_vk_hybrid_mtp_aligned(&spec.mtp, state)
	if mtp_live && spec.mtp.gpu.active > 0 && executor.trunk_enabled && spec.seed_valid &&
	   spec.mtp_origin+spec.mtp.pos+spec.catchup_count != pos-1 {
		spec.last_mtp_err = .Invalid_Argument
		return 0, .Mtp
	}
	round_start := time.tick_now()
	source := Qwen4_Vk_Spec_Source.None
	draft_len := 0
	skipped_pair := false
	if !gate_paused && draft_cap > 0 {
		if ngram_cap > 0 {
			draft_len = ngram_drafter_draft(&spec.drafter, spec.draft[:ngram_cap])
			when tracy.ENABLED {
				draft_ns = u64(time.tick_since(round_start))
			}
			if draft_len > 0 {
				source = .Ngram
			}
		}
		if draft_len == 0 && mtp_cap > 0 {
			req := mtp_cap
			ple_history := state.ple.history
			if pos == 0 {
				ple_history = {-1, -1}
			}
			qwen4_vk_spec_prefetch_ple_token(spec, current, ple_history)
			when tracy.ENABLED {
				draft_start := time.tick_now()
			}
			produced, step0, draft_err := qwen4_vk_spec_draft_mtp(spec, pool, current, req, sampler, history)
			if draft_err != .None {
				return 0, draft_err
			}
			when tracy.ENABLED {
				draft_ns = u64(time.tick_since(draft_start))
				trace_depth = mtp_cap
			}
			skipped_pair = !sampling && produced == 1 && spec.mtp.gpu.active > 0 &&
				qwen4_vk_spec_skip_pair(&spec.gate, spec.mtp_first_prob)
			if !skipped_pair && produced > 0 {
				draft_len = produced
				mtp_step0_pos = step0
				source = .Mtp
			}
		}
		if ngram_cap == 0 && mtp_cap == 0 && (spec.enable_ngram || spec.enable_mtp) {
			qwen4_vk_spec_gate_decline(&spec.gate)
			gate_paused = qwen4_vk_spec_gate_paused(&spec.gate)
		}
	}
	when tracy.ENABLED {
		if draft_cap <= 0 {
			trace_reason = "end"
		}
	}
	if gate_paused {
		spec.stats.paused_steps += 1
	}

	if draft_len == 0 {
		// The baseline times only the trunk step, the same call plain decode
		// makes (`session_greedy_token`); MTP catch-up bookkeeping is excluded.
		next: i32
		m1_ns: time.Duration
		if sampling {
			m1_start := time.tick_now()
			logits, step_err := qwen4_vk_hybrid_forward_token(
				executor.weights, state, scratch, pool, executor, current, pos,
			)
			m1_ns = time.tick_since(m1_start)
			if step_err != .None {
				spec.last_hybrid_err = step_err
				return 0, .Hybrid
			}
			next = sample(sampler, logits, history)
			if next < 0 {
				spec.last_hybrid_err = .Non_Finite_Logits
				return 0, .Hybrid
			}
		} else {
			m1_start := time.tick_now()
			step_err: Qwen4_Vk_Hybrid_Error
			next, step_err = qwen4_vk_hybrid_forward_token_argmax(
				executor.weights, state, scratch, pool, executor, current, pos,
			)
			m1_ns = time.tick_since(m1_start)
			if step_err != .None {
				spec.last_hybrid_err = step_err
				return 0, .Hybrid
			}
		}
		qwen4_vk_spec_settle_m1(spec, current, next, skipped_pair, u64(time.tick_since(round_start)), u64(m1_ns)) or_return
		out[0] = next
		qwen4_vk_spec_ingest(spec, out[:1])
		copy(spec.h_seed, state.res_hc[:spec.hidden])
		spec.seed_valid = true
		if gate_paused {
			qwen4_vk_spec_gate_consume_pause(&spec.gate)
		}
		if draft_cap > 0 {
			qwen4_vk_spec_auto_after_round(
				spec,
				.Mtp if skipped_pair else .None,
				1 if skipped_pair else 0,
				chosen_mtp_depth,
			)
		}
		when tracy.ENABLED {
			if skipped_pair {
				spec_trace_round({kind = "mtp", depth = trace_depth, drafted = 1, emitted = 1, draft_ns = draft_ns, trunk_ns = u64(m1_ns)}, round_start)
			} else {
				spec_trace_plain("mtp" if spec.enable_mtp else "ngram", trace_reason, 1, round_start)
			}
		}
		return 1, .None
	}

	inputs := spec.inputs[:draft_len + 1]
	inputs[0] = current
	copy(inputs[1:], spec.draft[:draft_len])
	for token in inputs[1:] {
		if token < 0 || int(token) >= spec.vocab {
			spec.last_mtp_err = .Invalid_Argument
			return 0, .Invalid_Argument
		}
	}
	// On the GPU trunk, verify records the post-token-0 snapshot inline.
	// On the CPU fallback capture the base snapshot before verification.
	snap_arg := &spec.snap if executor.trunk_enabled else nil
	if snap_arg == nil {
		if save_err := qwen4_vk_hybrid_snapshot_save(executor, state, &spec.snap); save_err != .None {
			spec.last_hybrid_err = save_err
			return 0, .Hybrid
		}
	}
	verify_start := time.tick_now()
	logits_out: []f32
	if sampling && !executor.trunk_enabled {
		logits_out = spec.verify_logits_scratch[:len(inputs)*spec.vocab]
	}
	verify, verify_err := qwen4_vk_hybrid_verify_batch(
		executor, state, inputs, logits_out, nil, scratch, pool, snap_arg,
		skip_argmax = sampling,
	)
	if verify_err != .None {
		spec.last_hybrid_err = verify_err
		return 0, .Hybrid
	}
	when tracy.ENABLED {
		verify_ns := u64(time.tick_since(verify_start))
	}
	drafts := spec.draft[:draft_len]
	result: Spec_Verify_Result
	if sampling {
		target_logits := verify.logits
		if executor.trunk_enabled {
			if executor.batch == nil || executor.batch.logits_b.mapped == nil {
				spec.last_hybrid_err = .Invalid_Argument
				return 0, .Hybrid
			}
			target_logits = slice.from_ptr((^f32)(executor.batch.logits_b.mapped), len(inputs)*spec.vocab)
		}
		if source == .Mtp {
			draft_logits := spec.draft_logits_scratch[:draft_len*spec.mtp_draft_stride]
			draft_vocab_ids: []i32
			if spec.mtp_draft_vocab_ids_len > 0 {
				draft_vocab_ids = spec.draft_vocab_ids_scratch[:spec.mtp_draft_vocab_ids_len]
			}
			result = spec_verify_sampled_logits(
				sampler,
				&spec.draft_sampler,
				drafts,
				target_logits,
				draft_logits,
				draft_vocab_ids,
				spec.vocab,
				history,
				spec.draft_q_cache[:spec.draft_q_total],
				spec.draft_q_offsets[:draft_len+1],
			)
		} else {
			result = spec_verify_sampled_logits(
				sampler,
				nil,
				drafts,
				target_logits,
				nil,
				nil,
				spec.vocab,
				history,
			)
		}
		if result.bonus_token < 0 {
			spec.last_hybrid_err = .Non_Finite_Logits
			return 0, .Hybrid
		}
	} else {
		result = spec_verify_greedy(drafts, verify.tokens[:len(inputs)])
	}
	result = qwen4_vk_spec_truncate(result, drafts, stop_tokens)
	commit_inputs := result.committed_len
	when tracy.ENABLED {
		rollback_start := time.tick_now()
	}
	if commit_err := qwen4_vk_hybrid_commit_or_rollback(
		executor, state, &spec.snap, pos, commit_inputs, inputs, scratch, pool,
	); commit_err != .None {
		spec.last_hybrid_err = commit_err
		return 0, .Hybrid
	}
	when tracy.ENABLED {
		rollback_ns := u64(time.tick_since(rollback_start))
	}
	if source == .Mtp {
		if spec.mtp.gpu.active > 0 {
			pair_ns := f64(time.tick_since(verify_start)) if draft_len == 1 else 0
			qwen4_vk_spec_observe_mtp(&spec.gate, spec.mtp_first_prob, result.accepted_count > 0, pair_ns)
			qwen4_vk_spec_observe_mtp_chain(&spec.gate, spec.mtp_probs[:draft_len], result.accepted_count)
			// Draft step 0 wrote exact cell `mtp_step0_pos` using (h_seed, inputs[0]).
			// Keep that cell and queue exact target catch-up for any accepted drafts.
			if !qwen4_mtp_vk_rewind(&spec.mtp, mtp_step0_pos + 1) {
				spec.last_mtp_err = .Invalid_Argument
				return 0, .Mtp
			}
			if commit_inputs > 1 && executor.trunk_enabled && executor.batch != nil && executor.batch.res_read_b.mapped != nil {
				// Copy the needed residual rows out before queueing catch-up:
				// a catch-up flush may grow MTP caches and destroy `executor.batch`,
				// which would unmap `res_read_b.mapped` mid-loop.
				if spec.catchup_count+(commit_inputs-1) >= QWEN4_MTP_KV_BATCH_MAX && spec.catchup_count > 0 {
					flush_err := qwen4_mtp_vk_append_kv_host(
						&spec.mtp,
						spec.catchup_h[:spec.catchup_count*spec.hidden],
						spec.catchup_tokens[:spec.catchup_count],
						spec.executor.weights.token_embd,
						spec.mtp.pos,
					)
					if flush_err != .None {
						spec.last_mtp_err = flush_err
						return 0, .Mtp
					}
					spec.catchup_count = 0
				}
				if executor.batch != nil && executor.batch.res_read_b.mapped != nil {
					rows := slice.from_ptr((^f32)(executor.batch.res_read_b.mapped), len(inputs)*spec.hidden)
					for j in 0 ..< commit_inputs-1 {
						qwen4_vk_spec_queue_catchup(spec, rows[j*spec.hidden:][:spec.hidden], inputs[j+1]) or_return
					}
				}
			}
		} else {
			target_pos := min(spec.mtp.pos, mtp_step0_pos + commit_inputs)
			if !qwen4_mtp_vk_rewind(&spec.mtp, target_pos) {
				spec.last_mtp_err = .Invalid_Argument
				return 0, .Mtp
			}
		}
	} else if source == .Ngram && mtp_live && spec.mtp.gpu.active > 0 && spec.seed_valid {
		qwen4_vk_spec_queue_catchup(spec, spec.h_seed, inputs[0]) or_return
		if commit_inputs > 1 && executor.trunk_enabled && executor.batch != nil && executor.batch.res_read_b.mapped != nil {
			if spec.catchup_count+(commit_inputs-1) >= QWEN4_MTP_KV_BATCH_MAX && spec.catchup_count > 0 {
				flush_err := qwen4_mtp_vk_append_kv_host(
					&spec.mtp,
					spec.catchup_h[:spec.catchup_count*spec.hidden],
					spec.catchup_tokens[:spec.catchup_count],
					spec.executor.weights.token_embd,
					spec.mtp.pos,
				)
				if flush_err != .None {
					spec.last_mtp_err = flush_err
					return 0, .Mtp
				}
				spec.catchup_count = 0
			}
			if executor.batch != nil && executor.batch.res_read_b.mapped != nil {
				rows := slice.from_ptr((^f32)(executor.batch.res_read_b.mapped), len(inputs)*spec.hidden)
				for j in 0 ..< commit_inputs-1 {
					qwen4_vk_spec_queue_catchup(spec, rows[j*spec.hidden:][:spec.hidden], inputs[j+1]) or_return
				}
			}
		}
	}
	copy(spec.h_seed, state.res_hc[:spec.hidden])
	spec.seed_valid = true

	qwen4_vk_spec_record(&spec.stats, source, draft_len, result)
	if spec.adaptive_depth && source == .Mtp && draft_len > 0 {
		spec.adaptive_mtp_depth = qwen4_vk_spec_adaptive_depth_next(result.accepted_count, spec.max_draft_mtp)
	}
	copy(out, drafts[:result.accepted_count])
	if result.committed_len > result.accepted_count {
		out[result.accepted_count] = result.bonus_token
	}
	qwen4_vk_spec_ingest(spec, out[:result.committed_len])
	round_ns := f64(time.tick_since(round_start))
	spec.stats.rounds += 1
	qwen4_vk_spec_gate_record_round(&spec.gate, source, draft_len, result.accepted_count, round_ns)
	qwen4_vk_spec_auto_after_round(spec, source, draft_len, chosen_mtp_depth)
	when tracy.ENABLED {
		spec_trace_round({
			kind = "mtp" if source == .Mtp else "ngram", depth = trace_depth, drafted = draft_len,
			accepted = result.accepted_count, emitted = result.committed_len,
			draft_ns = draft_ns, verify_ns = verify_ns, commit_ns = rollback_ns,
		}, round_start)
	}
	return result.committed_len, .None
}

// qwen4_vk_spec_observe_mtp_chain folds the chained drafts (position 1 on)
// of one verified MTP round into the per-position confidence calibration.
// Position 0 goes through `qwen4_vk_spec_observe_mtp` with the pair cost.
// A position is observed only when every earlier draft was accepted.
@(private)
qwen4_vk_spec_observe_mtp_chain :: proc(gate: ^Qwen4_Vk_Spec_Gate, probs: []f32, accepted: int) {
	for position in 1 ..< min(len(probs), accepted+1, QWEN4_VK_SPEC_MAX_DRAFT_MTP) {
		qwen4_vk_spec_observe_mtp(gate, probs[position], position < accepted, 0, position)
	}
}

// qwen4_vk_spec_adaptive_depth_next chooses the next MTP draft length from
// the number of drafts the last verify accepted. Every accepted draft extends
// the useful prefix; the rejected position caps the next attempt at
// `accepted + 1`, and a full accept grows by one toward `maximum`.
@(private)
qwen4_vk_spec_adaptive_depth_next :: proc(accepted, maximum: int) -> int {
	if maximum <= 0 {
		return 0
	}
	return clamp(accepted+1, 1, maximum)
}

@(private)
qwen4_vk_spec_truncate :: proc(
	result: Spec_Verify_Result,
	drafts, stop_tokens: []i32,
) -> Spec_Verify_Result {
	for token, index in drafts[:result.accepted_count] {
		if slice.contains(stop_tokens, token) {
			return {
				accepted_count = index + 1,
				bonus_token = result.bonus_token,
				committed_len = index + 1,
				rollback_snapshot_index = index,
			}
		}
	}
	return result
}

// qwen4_vk_generate_speculative runs verified greedy rounds after prefill.
// It returns the number of tokens written and cumulative acceptance statistics.
// On error the previously emitted tokens stay valid.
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
) -> (generated: int, stats: Qwen4_Vk_Spec_Stats, err: Qwen4_Vk_Spec_Error) {
	if spec == nil || state == nil || state != spec.state || scratch == nil ||
	   len(out_tokens) == 0 || state.pos != start_pos {
		return 0, {}, .Invalid_Argument
	}
	if begin_err := qwen4_vk_spec_begin(spec, prompt, first_token); begin_err != .None {
		return 0, {}, begin_err
	}
	stop_tokens := [1]i32{eos_token}
	current := first_token
	for generated < len(out_tokens) && state.pos < state.max_seq {
		written, step_err := qwen4_vk_spec_round(spec, scratch, pool, current, out_tokens[generated:], stop_tokens[:])
		if step_err != .None {
			return generated, spec.stats, step_err
		}
		generated += written
		current = out_tokens[generated - 1]
		if current == eos_token {
			break
		}
	}
	return generated, spec.stats, .None
}
