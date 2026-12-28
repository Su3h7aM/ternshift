package model

import "core:fmt"
import "core:time"
import gguf "../gguf"
import vk "../vk"

// DFLASH2_DEFAULT_TREE_NODES is the default number of draft tree nodes
// (excluding the anchor at row 0) verified per LFM3-DFlash2 round.
DFLASH2_DEFAULT_TREE_NODES :: 15

// Round sizes `LFM3_DFlash2_Governor` compares, in the order it first times
// them. 7 (M=8) comes first because the small-M GEMM costs the same for every
// width up to 8. 0 is the plain single-token step.
@(private)
DFLASH2_GOV_SIZES := [5]int{7, 0, 4, 15, 2}
@(private)
DFLASH2_GOV_PLAIN :: 1 // index of size 0
// Rounds of the first size before anything is compared. One round accepts
// anywhere from 0 to all nodes, so a mean over a few rounds says nothing.
@(private)
DFLASH2_GOV_WARM_ROUNDS :: 16
// Timings of each size before anything is compared; round times vary little.
@(private)
DFLASH2_GOV_WARM_TIMINGS :: 2
// Weight a new round keeps at least, so the averages follow the text. Accepted
// tokens vary by about 2.4 per round: a mean over 50 rounds is within 0.35.
@(private)
DFLASH2_GOV_MIN_ALPHA :: 0.02
// Plain steps take over only when drafting measures this much slower than them.
@(private)
DFLASH2_GOV_PLAIN_MARGIN :: 0.95
// Drafted rounds between two samples of a size that is not the fastest.
@(private)
DFLASH2_GOV_PROBE_INTERVAL :: 48
// Plain steps before drafting is tried again. Doubles on every retry that does
// not pay, so text the drafter cannot predict runs at plain speed.
@(private)
DFLASH2_GOV_MIN_BACKOFF :: 16
@(private)
DFLASH2_GOV_MAX_BACKOFF :: 256
// Rounds of one retry, and the number of past rounds the acceptance seen before
// the plain steps still counts for: the text has moved on since.
@(private)
DFLASH2_GOV_RETRY_ROUNDS :: 5
@(private)
LFM3_DFlash2_Gov_Slot :: struct {
	timings: int,
	ns:      f64,
	rounds:  int,
	tokens:  f64,
}

// LFM3_DFlash2_Governor picks the draft tree size of each round, in
// `[0, max_nodes]`, by measured throughput: mean tokens over mean time per size.
// The nodes of a tree are in best-first order, so a round also shows what every
// smaller tree would have accepted, and all sizes learn from each round. 0 runs
// the plain target step.
LFM3_DFlash2_Governor :: struct {
	slots:       [len(DFLASH2_GOV_SIZES)]LFM3_DFlash2_Gov_Slot,
	since_probe: int,
	next_probe:  int,
	backoff:     int, // plain steps before the next retry; 0 while drafting
	retry:       int, // rounds left of the current retry
}

@(private)
lfm3_dflash2_gov_rate :: proc(slot: LFM3_DFlash2_Gov_Slot) -> f64 {
	return slot.ns > 0 ? slot.tokens / slot.ns : 0
}

@(private)
lfm3_dflash2_gov_choose :: proc(g: ^LFM3_DFlash2_Governor, max_nodes: int) -> int {
	if max_nodes < 2 {
		return max(max_nodes, 0)
	}
	first, best_drafted := -1, -1
	for slot, index in g.slots {
		size := DFLASH2_GOV_SIZES[index]
		if size > max_nodes {
			continue
		}
		if size > 0 && first < 0 {
			first = index
			if slot.timings < DFLASH2_GOV_WARM_ROUNDS {
				return size
			}
		}
		if slot.timings < DFLASH2_GOV_WARM_TIMINGS {
			return size
		}
		rate := lfm3_dflash2_gov_rate(slot)
		if size > 0 && (best_drafted < 0 || rate > lfm3_dflash2_gov_rate(g.slots[best_drafted])) {
			best_drafted = index
		}
	}
	drafted, plain := lfm3_dflash2_gov_rate(g.slots[best_drafted]), lfm3_dflash2_gov_rate(g.slots[DFLASH2_GOV_PLAIN])
	if drafted < DFLASH2_GOV_PLAIN_MARGIN * plain || g.retry > 0 {
		if g.retry > 0 {
			g.retry -= 1
			return DFLASH2_GOV_SIZES[first]
		}
		if g.backoff == 0 {
			g.backoff = DFLASH2_GOV_MIN_BACKOFF
			g.since_probe = 0
		}
		g.since_probe += 1
		if g.since_probe <= g.backoff {
			return 0
		}
		g.since_probe = 0
		g.backoff = min(2 * g.backoff, DFLASH2_GOV_MAX_BACKOFF)
		g.retry = DFLASH2_GOV_RETRY_ROUNDS - 1
		for &slot in g.slots {
			slot.rounds = min(slot.rounds, DFLASH2_GOV_RETRY_ROUNDS)
		}
		// The first size, not the best one: its rounds teach every smaller size.
		return DFLASH2_GOV_SIZES[first]
	}
	g.since_probe += 1
	g.backoff = 0
	if g.since_probe >= DFLASH2_GOV_PROBE_INTERVAL {
		g.since_probe = 0
		for _ in 0 ..< len(DFLASH2_GOV_SIZES) {
			index := g.next_probe
			g.next_probe = (g.next_probe + 1) % len(DFLASH2_GOV_SIZES)
			if index != best_drafted && DFLASH2_GOV_SIZES[index] <= max_nodes {
				return DFLASH2_GOV_SIZES[index]
			}
		}
	}
	return DFLASH2_GOV_SIZES[best_drafted]
}

// lfm3_dflash2_gov_record adds one round of `nodes` draft nodes that took `ns`.
// `path` holds the tree rows of the accepted nodes in order, without the anchor.
@(private)
lfm3_dflash2_gov_record :: proc(g: ^LFM3_DFlash2_Governor, nodes: int, path: []i32, ns: f64) {
	if ns <= 0 {
		return
	}
	for &slot, index in g.slots {
		size := DFLASH2_GOV_SIZES[index]
		if size == nodes {
			slot.timings += 1
			slot.ns += max(1.0 / f64(slot.timings), DFLASH2_GOV_MIN_ALPHA) * (ns - slot.ns)
		}
		if size == 0 {
			slot.tokens = 1
		} else if size <= nodes {
			tokens := 1
			for row in path {
				tokens += int(row) <= size ? 1 : 0
			}
			slot.rounds += 1
			slot.tokens += max(1.0 / f64(slot.rounds), DFLASH2_GOV_MIN_ALPHA) * (f64(tokens) - slot.tokens)
		}
	}
}

// LFM3_Vk_DFlash2_Profile sums the host-side time of each stage of a round, for
// `--profile-vk`. The stages of drafted rounds are draft, verify, sample and commit
// (which injects the accepted taps into the drafter).
LFM3_Vk_DFlash2_Profile :: struct {
	draft_rounds, plain_rounds:             int,
	drafted_tokens:                         int,
	draft, verify, sample, commit, plain: time.Duration,
}

// lfm3_vk_dflash2_profile_summary formats the stage means since the last prefill.
lfm3_vk_dflash2_profile_summary :: proc(p: LFM3_Vk_DFlash2_Profile, allocator := context.temp_allocator) -> string {
	drafted, plain := f64(max(p.draft_rounds, 1)), f64(max(p.plain_rounds, 1))
	ms := time.duration_milliseconds
	return fmt.aprintf(
		"%d drafted rounds (%.2f tokens/round; draft %.2f ms, verify %.2f ms, sample %.2f ms, commit %.2f ms), %d plain (%.2f ms)",
		p.draft_rounds, f64(p.drafted_tokens) / drafted,
		ms(p.draft) / drafted, ms(p.verify) / drafted, ms(p.sample) / drafted, ms(p.commit) / drafted,
		p.plain_rounds, ms(p.plain) / plain,
		allocator = allocator,
	)
}

// Plain steps whose taps wait for one shared injection. Injecting token by
// token costs a submission each; plain steps only need the drafter's cache to be
// complete when drafting resumes.
@(private)
DFLASH2_PLAIN_TAPS :: DFLASH2_VK_INJECT_CHUNK

// LFM3_Vk_DFlash2_State owns the DFlash2 draft engine, target tree-verify
// state, prefill tap capture buffer, and round statistics for one LFM3 Vulkan
// executor. `draft_file` is borrowed and must stay open until after
// `lfm3_vk_dflash2_destroy`.
LFM3_Vk_DFlash2_State :: struct {
	draft_file:       ^gguf.File,
	weights:          DFlash2_Weights,
	drafter:          DFlash2_Vk_Engine,
	tree_state:       LFM3_Vk_Tree_State,
	prefill_taps:     vk.Buffer,
	prefill_taps_cap: int,
	// Taps of the plain steps at `plain_pos ..< plain_pos + plain_count` that
	// the drafter has not seen yet.
	plain_taps:       vk.Buffer,
	plain_pos:        int,
	plain_count:      int,
	tree_nodes:       int,
	// fixed_size drafts `tree_nodes` nodes every round instead of asking `governor`.
	fixed_size:       bool,
	stats:            Spec_Stats,
	profile:          LFM3_Vk_DFlash2_Profile,
	governor:         LFM3_DFlash2_Governor,
	tree:             DFlash2_Tree,
}

// lfm3_vk_dflash2_init loads `draft_file` against `target_weights`, builds the
// Vulkan DFlash2 draft engine borrowing `ex.output`, and initializes the target
// tree verification state for up to `tree_nodes + 1` rows.
//
// `state` is initialized in place so internal pointers (such as
// `state.drafter.weights -> &state.weights`) stay valid for the lifetime of
// `state`. Destroy with `lfm3_vk_dflash2_destroy` before `lfm3_vk_destroy(ex)`
// and before closing `draft_file`.
lfm3_vk_dflash2_init :: proc(
	state: ^LFM3_Vk_DFlash2_State,
	ex: ^LFM3_Vk_Executor,
	target_weights: ^LFM3_Weights,
	draft_file: ^gguf.File,
	max_seq: int,
	tree_nodes: int = DFLASH2_DEFAULT_TREE_NODES,
) -> (
	failure: string,
) {
	if state == nil {
		return "missing DFlash2 state destination"
	}
	state^ = {}
	if ex == nil || !ex.kernels_ready {
		return "LFM3 Vulkan executor is not initialized"
	}
	if target_weights == nil {
		return "missing target LFM3 weights"
	}
	if draft_file == nil {
		return "missing DFlash2 draft GGUF file"
	}
	if max_seq < 1 {
		return fmt.tprintf("invalid DFlash2 max_seq: %d", max_seq)
	}
	if tree_nodes < 1 || tree_nodes > DFLASH2_MAX_TREE_NODES {
		return fmt.tprintf("DFlash2 tree_nodes must be between 1 and %d, got %d", DFLASH2_MAX_TREE_NODES, tree_nodes)
	}
	if tree_nodes + 1 > ex.max_batch {
		return fmt.tprintf(
			"DFlash2 tree_nodes=%d needs max_batch >= %d, but executor has max_batch=%d",
			tree_nodes,
			tree_nodes + 1,
			ex.max_batch,
		)
	}

	state.draft_file = draft_file
	state.tree_nodes = tree_nodes
	defer if failure != "" {
		lfm3_vk_dflash2_destroy(state)
	}

	state.weights, failure = dflash2_weights_load(draft_file, target_weights)
	if failure != "" {
		return failure
	}

	drafter, drafter_ok := dflash2_vk_init(
		&ex.ctx,
		&state.weights,
		ex.weight_buffer,
		ex.output.dtype,
		max_seq,
		ex.output.offset,
		ex.output.bytes,
	)
	if !drafter_ok {
		return "failed to initialize Vulkan DFlash2 draft engine"
	}
	state.drafter = drafter

	tree_state, tree_err := lfm3_vk_tree_init(ex, state.weights.cfg.target_layer_ids, tree_nodes + 1)
	if tree_err != .None {
		return fmt.tprintf("failed to initialize LFM3 tree verify state: %s", lfm3_vk_error_string(tree_err))
	}
	state.tree_state = tree_state

	taps_bytes := u64(DFLASH2_PLAIN_TAPS * len(state.weights.cfg.target_layer_ids) * ex.cfg.embedding_length) * size_of(f32)
	taps, taps_err := vk.create_buffer(&ex.ctx, taps_bytes, .Device_Local)
	if taps_err != .None {
		return "failed to allocate the DFlash2 tap buffer"
	}
	state.plain_taps = taps
	return ""
}

// lfm3_vk_dflash2_destroy releases the prefill tap buffer, draft engine, tree
// verification state, and draft weight tables. Borrowed `ex` and `draft_file`
// are untouched. Safe on zeroed or already-destroyed state.
lfm3_vk_dflash2_destroy :: proc(s: ^LFM3_Vk_DFlash2_State) {
	if s == nil {
		return
	}
	if s.tree_state.exec != nil && s.tree_state.exec.ctx.device != nil {
		vk.destroy_buffer(&s.tree_state.exec.ctx, &s.prefill_taps)
		vk.destroy_buffer(&s.tree_state.exec.ctx, &s.plain_taps)
	} else if s.drafter.ctx != nil && s.drafter.ctx.device != nil {
		vk.destroy_buffer(s.drafter.ctx, &s.prefill_taps)
		vk.destroy_buffer(s.drafter.ctx, &s.plain_taps)
	}
	dflash2_vk_destroy(&s.drafter)
	lfm3_vk_tree_destroy(&s.tree_state)
	dflash2_weights_destroy(&s.weights)
	s^ = {}
}

// lfm3_vk_dflash2_reset clears the draft KV cache and any taps still waiting for it.
lfm3_vk_dflash2_reset :: proc(s: ^LFM3_Vk_DFlash2_State) -> bool {
	s.plain_count = 0
	return dflash2_vk_reset(&s.drafter)
}

// lfm3_vk_dflash2_flush_plain injects the taps of the plain steps run since the
// last injection.
@(private)
lfm3_vk_dflash2_flush_plain :: proc(s: ^LFM3_Vk_DFlash2_State) -> bool {
	count := s.plain_count
	s.plain_count = 0
	return count == 0 || dflash2_vk_inject(&s.drafter, s.plain_taps, s.plain_pos, count, wait = false)
}

// lfm3_vk_dflash2_prefill resets the draft KV cache and stats, runs `prompt`
// through the target model while capturing hidden-state taps into
// `s.prefill_taps`, optionally copies the final-position logits into
// `logits_out`, and injects the captured prompt taps into the drafter.
lfm3_vk_dflash2_prefill :: proc(
	ex: ^LFM3_Vk_Executor,
	s: ^LFM3_Vk_DFlash2_State,
	prompt: []u32,
	logits_out: []f32,
) -> LFM3_Vk_Error {
	if ex == nil || s == nil || s.tree_state.exec != ex || !s.tree_state.ready {
		return .Invalid_Argument
	}
	if len(prompt) == 0 || len(prompt) > s.drafter.max_seq {
		return .Invalid_Argument
	}
	want_logits := len(logits_out) > 0
	if want_logits && len(logits_out) < ex.cfg.vocab_size {
		return .Invalid_Argument
	}

	if !lfm3_vk_dflash2_reset(s) {
		return .Pipeline_Failed
	}
	s.stats = {}
	s.profile = {}

	chunk_cap := min(len(prompt), ex.max_batch)
	if chunk_cap <= 0 {
		return .Invalid_Argument
	}
	if s.prefill_taps_cap < chunk_cap {
		if s.prefill_taps.handle != 0 {
			vk.destroy_buffer(&ex.ctx, &s.prefill_taps)
			s.prefill_taps_cap = 0
		}
		n_taps := len(s.weights.cfg.target_layer_ids)
		bytes := u64(chunk_cap) * u64(n_taps) * u64(ex.cfg.embedding_length) * u64(size_of(f32))
		buf, vk_err := vk.create_buffer(&ex.ctx, bytes, .Device_Local)
		if vk_err != .None {
			return .Buffer_Failed
		}
		s.prefill_taps = buf
		s.prefill_taps_cap = chunk_cap
	}

	defer lfm3_vk_capture_prefill_taps(ex, nil, {}, 0, 0)

	for start := 0; start < len(prompt); start += chunk_cap {
		count := min(chunk_cap, len(prompt) - start)
		is_last := start + count == len(prompt)
		lfm3_vk_capture_prefill_taps(ex, s.weights.cfg.target_layer_ids, s.prefill_taps, 0, count)
		logits, err := lfm3_vk_forward_batch(ex, prompt[start:start + count], start, want_logits && is_last)
		if err != .None {
			return err
		}
		if !dflash2_vk_inject(&s.drafter, s.prefill_taps, start, count, wait = !is_last) {
			return .Pipeline_Failed
		}
		if want_logits && is_last {
			copy(logits_out[:ex.cfg.vocab_size], logits)
		}
	}
	return .None
}

// lfm3_vk_dflash2_round drafts a DFlash2 tree rooted at `anchor_token` at
// position `pos`, verifies and commits it against `ex` (greedy when `sampler`
// is nil or greedy, exact SpecInfer-style tree rejection sampling otherwise),
// injects the accepted target taps back into the drafter, updates `s.stats`,
// and writes the accepted tokens plus bonus token into `out_tokens`, stopping
// early on any token in `stop_ids`.
lfm3_vk_dflash2_round :: proc(
	ex: ^LFM3_Vk_Executor,
	s: ^LFM3_Vk_DFlash2_State,
	anchor_token: i32,
	pos: int,
	out_tokens: []i32,
	stop_ids: []i32,
	sampler: ^Sampler = nil,
	history: []i32 = nil,
) -> (
	written: int,
	hit_stop: bool,
	err: LFM3_Vk_Error,
) {
	if ex == nil || s == nil || s.tree_state.exec != ex || !s.tree_state.ready {
		return 0, false, .Invalid_Argument
	}
	if len(out_tokens) == 0 || pos < 0 || pos >= ex.max_seq ||
	   anchor_token < 0 || int(anchor_token) >= ex.cfg.vocab_size {
		return 0, false, .Invalid_Argument
	}

	max_nodes := min(s.tree_nodes, DFLASH2_MAX_TREE_NODES, s.tree_state.max_rows - 1, s.drafter.max_seq - pos - 1)
	if len(out_tokens) < DFLASH2_MAX_BLOCK {
		max_nodes = min(max_nodes, len(out_tokens) - 1)
	}
	round_start := time.tick_now()
	active_nodes := s.fixed_size ? max_nodes : lfm3_dflash2_gov_choose(&s.governor, max_nodes)
	if active_nodes <= 0 {
		if pos < s.drafter.max_seq && len(s.weights.cfg.target_layer_ids) > 0 {
			if s.plain_count == DFLASH2_PLAIN_TAPS || pos != s.plain_pos + s.plain_count {
				if !lfm3_vk_dflash2_flush_plain(s) {
					return 0, false, .Pipeline_Failed
				}
				s.plain_pos = pos
			}
			lfm3_vk_capture_prefill_taps(ex, s.weights.cfg.target_layer_ids, s.plain_taps, s.plain_count, DFLASH2_PLAIN_TAPS)
			s.plain_count += 1
		}
		defer lfm3_vk_capture_prefill_taps(ex, nil, {}, 0, 0)
		logits := lfm3_vk_forward_batch(ex, []u32{u32(anchor_token)}, pos, true) or_return
		next := lfm3_vk_dflash2_pick_token(logits, sampler, history)
		if next < 0 {
			return 0, false, .Invalid_Argument
		}
		elapsed := time.tick_since(round_start)
		s.profile.plain_rounds += 1
		s.profile.plain += elapsed
		out_tokens[0] = next
		hit_stop = lfm3_vk_is_stop_token(next, stop_ids)
		if max_nodes > 0 {
			lfm3_dflash2_gov_record(&s.governor, 0, nil, f64(elapsed))
		}
		spec_stats_record(&s.stats, 0, {committed_len = 1})
		return 1, hit_stop, .None
	}

	if !lfm3_vk_dflash2_flush_plain(s) {
		return 0, false, .Pipeline_Failed
	}
	if !dflash2_vk_draft(&s.drafter, anchor_token, pos, active_nodes, &s.tree) {
		return 0, false, .Pipeline_Failed
	}
	s.profile.draft += time.tick_since(round_start)
	res := lfm3_vk_tree_verify_and_commit(ex, &s.tree_state, &s.tree, pos, sampler, history, &s.drafter, &s.profile) or_return

	accepted := res.accepted_count
	written = res.accepted_count + 1
	hit_stop = false
	for j in 0 ..< res.accepted_count {
		tok := res.accepted_tokens[j]
		out_tokens[j] = tok
		if lfm3_vk_is_stop_token(tok, stop_ids) {
			accepted = j + 1
			written = j + 1
			hit_stop = true
			break
		}
	}
	if !hit_stop {
		out_tokens[res.accepted_count] = res.bonus_token
		hit_stop = lfm3_vk_is_stop_token(res.bonus_token, stop_ids)
	}
	lfm3_dflash2_gov_record(&s.governor, active_nodes, res.path_nodes[1:][:res.accepted_count], f64(time.tick_since(round_start)))
	s.profile.draft_rounds += 1
	s.profile.drafted_tokens += written

	spec_stats_record(&s.stats, max(s.tree.count - 1, 0), {
		accepted_count = accepted,
		bonus_token    = res.bonus_token,
		committed_len  = written,
	})
	return written, hit_stop, .None
}

@(private)
lfm3_vk_dflash2_pick_token :: proc(logits: []f32, sampler: ^Sampler, history: []i32) -> i32 {
	if sampler != nil && !sampler_is_greedy(sampler.params) {
		return sample(sampler, logits, history)
	}
	if len(logits) == 0 {
		return -1
	}
	return i32(argmax(logits))
}
