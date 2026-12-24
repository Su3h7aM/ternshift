package model

import "core:fmt"
import "core:time"
import gguf "../gguf"
import vk "../vk"

// DFLASH2_DEFAULT_TREE_NODES is the default number of draft tree nodes
// (excluding the anchor at row 0) verified per LFM3-DFlash2 round.
DFLASH2_DEFAULT_TREE_NODES :: 15

// Candidate tree sizes considered by `LFM3_DFlash2_Governor`. Sizes <= 4 keep
// target verify on the fast LDS multi-column GEMV-M / fused Gate-Up path (M<=5).
@(private)
DFLASH2_GOV_SIZES := [5]int{2, 3, 4, 7, 15}
@(private)
DFLASH2_GOV_EMA_ALPHA :: 0.2
@(private)
DFLASH2_GOV_WARM_SAMPLES :: 2
@(private)
DFLASH2_GOV_MAX_BACKOFF :: 16
@(private)
DFLASH2_GOV_PLAIN_CHECK_TOK :: 1.8
@(private)
DFLASH2_GOV_EXPLORE_SMALL_ACC :: 2.2
@(private)
DFLASH2_GOV_EXPLORE_MID_ACC :: 2.8
@(private)
DFLASH2_GOV_WIDEN_7_ACC :: 2.6
@(private)
DFLASH2_GOV_WIDEN_15_ACC :: 4.0

@(private)
LFM3_DFlash2_Gov_Slot :: struct {
	samples: int,
	ema_ns:  f64,
	ema_tok: f64,
	ema_acc: f64,
}

// LFM3_DFlash2_Governor dynamically selects the active draft tree size in
// `[0, max_nodes]` from measured round throughput (`tokens / ns`), starting at
// 4 nodes (`M=5`, the top of the fast LDS GEMV-M verify path) and only probing
// larger trees when acceptance genuinely warrants it. Returning 0 selects the
// plain single-token target step with tap capture+inject.
LFM3_DFlash2_Governor :: struct {
	slots:         [len(DFLASH2_GOV_SIZES)]LFM3_DFlash2_Gov_Slot,
	plain_samples: int,
	plain_ema_ns:  f64,
	backoff:       int,
	pause_left:    int,
	probe:         bool,
}

@(private)
lfm3_dflash2_gov_reset :: proc(g: ^LFM3_DFlash2_Governor) {
	g^ = {backoff = 1}
}

@(private)
lfm3_dflash2_gov_slot :: proc(nodes: int) -> int {
	for sz, i in DFLASH2_GOV_SIZES {
		if nodes == sz {
			return i
		}
	}
	return -1
}

@(private)
lfm3_dflash2_gov_choose :: proc(g: ^LFM3_DFlash2_Governor, max_nodes: int) -> int {
	if max_nodes <= 0 {
		return 0
	}
	if max_nodes < DFLASH2_GOV_SIZES[0] {
		return max_nodes
	}
	if g.pause_left > 0 {
		g.pause_left -= 1
		if g.pause_left == 0 {
			g.probe = true
		}
		return 0
	}
	if g.probe {
		g.probe = false
		return min(DFLASH2_GOV_SIZES[0], max_nodes)
	}

	// Start at 4 nodes (M=5) when allowed so target verify stays on LDS GEMV-M.
	base_slot := 2
	if max_nodes < DFLASH2_GOV_SIZES[base_slot] {
		base_slot = 1 if max_nodes >= DFLASH2_GOV_SIZES[1] else 0
	}
	if g.slots[base_slot].samples < DFLASH2_GOV_WARM_SAMPLES {
		return DFLASH2_GOV_SIZES[base_slot]
	}

	// Measure one candidate step down when acceptance is modest.
	if base_slot == 2 {
		if g.slots[2].ema_acc < DFLASH2_GOV_EXPLORE_SMALL_ACC && g.slots[0].samples == 0 {
			return DFLASH2_GOV_SIZES[0]
		}
		if g.slots[2].ema_acc < DFLASH2_GOV_EXPLORE_MID_ACC && g.slots[1].samples == 0 {
			return DFLASH2_GOV_SIZES[1]
		}
	} else if base_slot == 1 && g.slots[1].ema_acc < DFLASH2_GOV_EXPLORE_SMALL_ACC && g.slots[0].samples == 0 {
		return DFLASH2_GOV_SIZES[0]
	}

	// Pick the best measured tree size so far (prefer smaller unless >1% faster).
	best_slot := -1
	best_rate := f64(0)
	for i in 0 ..< len(DFLASH2_GOV_SIZES) {
		sz := DFLASH2_GOV_SIZES[i]
		if sz > max_nodes || g.slots[i].samples == 0 || g.slots[i].ema_ns <= 0 {
			continue
		}
		rate := g.slots[i].ema_tok / g.slots[i].ema_ns
		if best_slot < 0 || rate > best_rate * 1.01 {
			best_slot = i
			best_rate = rate
		}
	}
	if best_slot < 0 {
		return min(DFLASH2_GOV_SIZES[base_slot], max_nodes)
	}

	// Only probe larger GEMM-backed trees when smaller trees are saturating acceptance.
	if max_nodes >= DFLASH2_GOV_SIZES[3] && g.slots[3].samples == 0 &&
	   g.slots[2].samples >= DFLASH2_GOV_WARM_SAMPLES && g.slots[2].ema_acc >= DFLASH2_GOV_WIDEN_7_ACC {
		return DFLASH2_GOV_SIZES[3]
	}
	if max_nodes >= DFLASH2_GOV_SIZES[4] && g.slots[4].samples == 0 &&
	   g.slots[3].samples > 0 && g.slots[3].ema_ns > 0 && g.slots[2].ema_ns > 0 &&
	   (g.slots[3].ema_tok / g.slots[3].ema_ns) > (g.slots[2].ema_tok / g.slots[2].ema_ns) &&
	   g.slots[3].ema_acc >= DFLASH2_GOV_WIDEN_15_ACC {
		return DFLASH2_GOV_SIZES[4]
	}

	// Check plain decode baseline when even the best tree yields low tokens/round.
	if g.plain_samples < DFLASH2_GOV_WARM_SAMPLES && g.slots[best_slot].samples >= DFLASH2_GOV_WARM_SAMPLES + 1 &&
	   g.slots[best_slot].ema_tok < DFLASH2_GOV_PLAIN_CHECK_TOK {
		return 0
	}
	if g.plain_samples >= DFLASH2_GOV_WARM_SAMPLES && g.plain_ema_ns > 0 {
		plain_rate := 1.0 / g.plain_ema_ns
		if best_rate < plain_rate * 0.99 {
			pause := min(max(g.backoff, 1), DFLASH2_GOV_MAX_BACKOFF)
			g.pause_left = max(pause - 1, 0)
			g.probe = g.pause_left == 0
			g.backoff = min(pause * 2, DFLASH2_GOV_MAX_BACKOFF)
			return 0
		}
	}
	return DFLASH2_GOV_SIZES[best_slot]
}

@(private)
lfm3_dflash2_gov_record_plain :: proc(g: ^LFM3_DFlash2_Governor, ns: f64) {
	if ns <= 0 {
		return
	}
	if g.plain_samples < DFLASH2_GOV_WARM_SAMPLES {
		g.plain_ema_ns = ns if g.plain_samples == 0 else min(g.plain_ema_ns, ns)
		g.plain_samples += 1
	} else {
		g.plain_ema_ns += DFLASH2_GOV_EMA_ALPHA * (ns - g.plain_ema_ns)
	}
}

@(private)
lfm3_dflash2_gov_record_tree :: proc(g: ^LFM3_DFlash2_Governor, nodes, accepted, written: int, ns: f64) {
	if ns <= 0 || written <= 0 {
		return
	}
	slot := lfm3_dflash2_gov_slot(nodes)
	if slot < 0 {
		return
	}
	st := &g.slots[slot]
	if st.samples == 0 {
		st.ema_ns = ns
		st.ema_tok = f64(written)
		st.ema_acc = f64(accepted)
	} else {
		st.ema_ns += DFLASH2_GOV_EMA_ALPHA * (ns - st.ema_ns)
		st.ema_tok += DFLASH2_GOV_EMA_ALPHA * (f64(written) - st.ema_tok)
		st.ema_acc += DFLASH2_GOV_EMA_ALPHA * (f64(accepted) - st.ema_acc)
	}
	st.samples += 1
	if g.plain_samples >= DFLASH2_GOV_WARM_SAMPLES && g.plain_ema_ns > 0 {
		if (st.ema_tok / st.ema_ns) >= (1.0 / g.plain_ema_ns) * 0.99 {
			g.backoff = 1
		}
	} else {
		g.backoff = 1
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
	lfm3_dflash2_gov_reset(&state.governor)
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
	lfm3_dflash2_gov_reset(&s.governor)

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
			lfm3_dflash2_gov_record_plain(&s.governor, f64(time.tick_since(round_start)))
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
		lfm3_dflash2_gov_record_tree(&s.governor, active_nodes, accepted, written, f64(time.tick_since(round_start)))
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
