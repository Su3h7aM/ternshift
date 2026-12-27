package model

import "core:fmt"
import "core:time"
import gguf "../gguf"
import vk "../vk"

// DFLASH2_DEFAULT_TREE_NODES is the default number of draft tree nodes
// (excluding the anchor at row 0) verified per LFM3-DFlash2 round.
DFLASH2_DEFAULT_TREE_NODES :: 15

// Round sizes `LFM3_DFlash2_Governor` compares, in the order it first tries
// them. 0 is the plain single-token step; 7 (M=8) comes first because the
// small-M GEMM costs the same for every width up to 8.
@(private)
DFLASH2_GOV_SIZES := [5]int{7, 0, 4, 15, 2}
@(private)
DFLASH2_GOV_WARM_SAMPLES :: 3
// Weight a new round keeps at least, so the averages follow the text.
@(private)
DFLASH2_GOV_MIN_ALPHA :: 0.05
// Rounds between two samples of a size that is not the fastest.
@(private)
DFLASH2_GOV_PROBE_INTERVAL :: 24

@(private)
LFM3_DFlash2_Gov_Slot :: struct {
	samples: int,
	ns:      f64,
	tokens:  f64,
}

// LFM3_DFlash2_Governor picks the draft tree size of each round, in
// `[0, max_nodes]`, by measured throughput. It samples every size a few times,
// then runs the fastest and re-samples another one now and then. 0 runs the
// plain target step, so drafting that does not pay costs only the probes.
LFM3_DFlash2_Governor :: struct {
	slots:       [len(DFLASH2_GOV_SIZES)]LFM3_DFlash2_Gov_Slot,
	since_probe: int,
	next_probe:  int,
}

@(private)
lfm3_dflash2_gov_choose :: proc(g: ^LFM3_DFlash2_Governor, max_nodes: int) -> int {
	if max_nodes < 2 {
		return max(max_nodes, 0)
	}
	best := -1
	best_rate: f64
	for slot, index in g.slots {
		if DFLASH2_GOV_SIZES[index] > max_nodes {
			continue
		}
		if slot.samples < DFLASH2_GOV_WARM_SAMPLES {
			return DFLASH2_GOV_SIZES[index]
		}
		if rate := slot.tokens/slot.ns; rate > best_rate {
			best, best_rate = index, rate
		}
	}
	g.since_probe += 1
	if g.since_probe >= DFLASH2_GOV_PROBE_INTERVAL {
		g.since_probe = 0
		for _ in 0 ..< len(DFLASH2_GOV_SIZES) {
			index := g.next_probe
			g.next_probe = (g.next_probe + 1) % len(DFLASH2_GOV_SIZES)
			if index != best && DFLASH2_GOV_SIZES[index] <= max_nodes {
				return DFLASH2_GOV_SIZES[index]
			}
		}
	}
	return DFLASH2_GOV_SIZES[best]
}

@(private)
lfm3_dflash2_gov_record :: proc(g: ^LFM3_DFlash2_Governor, nodes, written: int, ns: f64) {
	if ns <= 0 || written <= 0 {
		return
	}
	for &slot, index in g.slots {
		if DFLASH2_GOV_SIZES[index] != nodes {
			continue
		}
		slot.samples += 1
		alpha := max(1.0/f64(slot.samples), DFLASH2_GOV_MIN_ALPHA)
		slot.ns += alpha * (ns - slot.ns)
		slot.tokens += alpha * (f64(written) - slot.tokens)
	}
}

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
	tree_nodes:       int,
	stats:            Spec_Stats,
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
	} else if s.drafter.ctx != nil && s.drafter.ctx.device != nil {
		vk.destroy_buffer(s.drafter.ctx, &s.prefill_taps)
	}
	dflash2_vk_destroy(&s.drafter)
	lfm3_vk_tree_destroy(&s.tree_state)
	dflash2_weights_destroy(&s.weights)
	s^ = {}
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

	if !dflash2_vk_reset(&s.drafter) {
		return .Pipeline_Failed
	}
	s.stats = {}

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
	active_nodes := lfm3_dflash2_gov_choose(&s.governor, max_nodes) if max_nodes > 0 else 0
	if active_nodes <= 0 {
		capture := pos < s.drafter.max_seq &&
			len(s.weights.cfg.target_layer_ids) > 0 &&
			s.tree_state.accepted_taps_buf.handle != 0
		if capture {
			lfm3_vk_capture_prefill_taps(ex, s.weights.cfg.target_layer_ids, s.tree_state.accepted_taps_buf, 0, 1)
		}
		defer if capture {
			lfm3_vk_capture_prefill_taps(ex, nil, {}, 0, 0)
		}
		logits, f_err := lfm3_vk_forward_batch(ex, []u32{u32(anchor_token)}, pos, true)
		if f_err != .None {
			return 0, false, f_err
		}
		if capture && !dflash2_vk_inject(&s.drafter, s.tree_state.accepted_taps_buf, pos, 1, wait = false) {
			return 0, false, .Pipeline_Failed
		}
		next := lfm3_vk_dflash2_pick_token(logits, sampler, history)
		if capture && dflash2_vk_wait_all(&s.drafter) != .None {
			return 0, false, .Pipeline_Failed
		}
		if next < 0 {
			return 0, false, .Invalid_Argument
		}
		out_tokens[0] = next
		hit_stop = lfm3_vk_is_stop_token(next, stop_ids)
		if !hit_stop && max_nodes > 0 {
			lfm3_dflash2_gov_record(&s.governor, 0, 1, f64(time.tick_since(round_start)))
		}
		spec_stats_record(&s.stats, 0, {committed_len = 1})
		return 1, hit_stop, .None
	}

	if !dflash2_vk_draft(&s.drafter, anchor_token, pos, active_nodes, &s.tree) {
		return 0, false, .Pipeline_Failed
	}

	res, v_err := lfm3_vk_tree_verify_and_commit(ex, &s.tree_state, &s.tree, pos, sampler, history, &s.drafter)
	if v_err != .None {
		return 0, false, v_err
	}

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
		lfm3_dflash2_gov_record(&s.governor, active_nodes, written, f64(time.tick_since(round_start)))
	}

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
