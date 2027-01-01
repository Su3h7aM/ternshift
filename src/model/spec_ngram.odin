package model

import "core:mem"
import "core:slice"

// NGRAM_MIN_ORDER and NGRAM_MAX_ORDER bound the suffix lengths the drafter
// matches. Longer suffixes are tried first because they predict better.
NGRAM_MIN_ORDER :: 1
NGRAM_MAX_ORDER :: 8

// NGRAM_VOTE_CANDIDATES bounds how many earlier occurrences of the chosen
// suffix vote on the next token. The continuation with the most votes wins;
// ties go to the most recent occurrence.
NGRAM_VOTE_CANDIDATES :: 8

// NGRAM_MIN_WINDOW is the smallest history `ngram_drafter_init` accepts. It
// must comfortably hold the longest suffix plus a few continuation tokens.
NGRAM_MIN_WINDOW :: 8

// Ngram_Slot is one open-addressed entry of the n-gram index. `last` is the
// absolute index right after the most recent occurrence of the gram. Zero
// marks an empty slot: every indexed gram ends at index one or later, so no
// real occurrence is zero. Earlier occurrences are reached through the
// drafter's link table, keyed by occurrence end and order.
Ngram_Slot :: struct {
	hash: u64,
	last: int,
}

// Ngram_Drafter is a prompt-lookup drafter. It keeps the last `max_tokens`
// tokens of the prompt and the committed generation in a ring, and an
// open-addressed table that maps every order 1..8 suffix to its most recent
// occurrence. A link table records, per ring position and order, the previous
// occurrence of the same gram, so drafting can walk recent occurrences and
// pick the most frequent continuation. Drafting copies the tokens that
// followed the winning occurrence, so the drafter needs no model weights and
// no per-step heap allocation. Every token fed to `ngram_drafter_ingest` is
// indexed, prompt and verified generation alike.
//
// Indexing is bounded: slots of evicted tokens are never deleted one by one.
// When the table reaches half its size the whole index is rebuilt from the
// live window, which keeps the cost amortised O(1) per ingested token.
//
// Drafts are guesses. Lossless decoding comes from the verifiers below, which
// check every drafted token against the target model.
Ngram_Drafter :: struct {
	allocator:  mem.Allocator,
	history:    []i32,
	slots:      []Ngram_Slot,
	links:      []int,
	max_draft:  int,
	// total counts every token ever ingested, so absolute indices stay valid
	// across ring wraps. The live window is the last len(history) of them.
	total:      int,
	used_slots: int,
	slot_limit: int,
}

// ngram_drafter_init allocates the ring and the index for a window of
// `max_tokens` tokens and drafts of up to `max_draft` tokens. The table is
// sized to sixteen slots per window token, rounded up to a power of two, so
// the half-full rebuild limit stays above the most grams a window can hold.
// It also allocates one link per window position and order. Memory is about
// 16 bytes per slot plus 8 bytes per link. It returns false for an invalid
// size or when allocation fails. Call `ngram_drafter_destroy` on success.
ngram_drafter_init :: proc(
	d: ^Ngram_Drafter,
	max_tokens: int,
	max_draft: int = 4,
	allocator := context.allocator,
) -> bool {
	ensure(d != nil, "drafter must not be nil")
	if max_tokens < NGRAM_MIN_WINDOW || max_draft < 1 {
		return false
	}
	table_len := 64
	for table_len < 16 * max_tokens {
		table_len <<= 1
	}
	history, history_err := make([]i32, max_tokens, allocator)
	if history_err != nil {
		return false
	}
	slots, slots_err := make([]Ngram_Slot, table_len, allocator)
	if slots_err != nil {
		delete(history, allocator)
		return false
	}
	link_count := max_tokens * (NGRAM_MAX_ORDER - NGRAM_MIN_ORDER + 1)
	links, links_err := make([]int, link_count, allocator)
	if links_err != nil {
		delete(history, allocator)
		delete(slots, allocator)
		return false
	}
	d^ = {
		allocator  = allocator,
		history    = history,
		slots      = slots,
		links      = links,
		max_draft  = max_draft,
		slot_limit = table_len / 2,
	}
	return true
}

// ngram_drafter_destroy releases the ring and the index. A zero drafter, and a
// second call, are no-ops.
ngram_drafter_destroy :: proc(d: ^Ngram_Drafter) {
	if d == nil {
		return
	}
	if len(d.history) > 0 {
		delete(d.history, d.allocator)
	}
	if len(d.slots) > 0 {
		delete(d.slots, d.allocator)
	}
	if len(d.links) > 0 {
		delete(d.links, d.allocator)
	}
	d^ = {}
}

// ngram_drafter_reset forgets every token but keeps the allocations, so the
// drafter can serve a new prompt.
ngram_drafter_reset :: proc(d: ^Ngram_Drafter) {
	ensure(d != nil, "drafter must not be nil")
	d.total = 0
	d.used_slots = 0
	mem.zero_slice(d.slots)
	mem.zero_slice(d.links)
}

// ngram_drafter_ingest appends prompt or committed tokens and indexes every
// order 1..8 suffix they complete. Each token costs O(1) hashing work, and
// nothing is allocated. Old tokens fall out of the window as the ring wraps.
// Callers must ingest every committed token (prompt, accepted drafts and the
// bonus token), which both speculative loops already do, so generated text
// becomes part of the index just like the prompt.
ngram_drafter_ingest :: proc(d: ^Ngram_Drafter, tokens: []i32) {
	ensure(d != nil, "drafter must not be nil")
	ensure(len(d.history) > 0, "drafter must be initialised before ingest")
	grams_per_token := NGRAM_MAX_ORDER - NGRAM_MIN_ORDER + 1
	for token in tokens {
		d.history[d.total % len(d.history)] = token
		d.total += 1
		if d.used_slots + grams_per_token > d.slot_limit {
			// The rebuild walks the whole live window, including this token.
			ngram_drafter_rebuild(d)
			continue
		}
		for order in NGRAM_MIN_ORDER ..= NGRAM_MAX_ORDER {
			if d.total >= order {
				ngram_insert(d, order, d.total)
			}
		}
	}
}

// ngram_drafter_draft proposes up to `min(len(out_draft), max_draft)` tokens
// that are likely to come next. It tries suffixes of length 8 down to 1. For
// the first length with an earlier match it collects up to
// NGRAM_VOTE_CANDIDATES earlier occurrences, most recent first, votes on the
// next token, and copies the continuation of the winner (most frequent, ties
// to the most recent). The returned count is 0 when no suffix has an earlier
// match, and then the caller should decode one token as usual (M=1).
//
// The copy may run past the end of the known history. Then it repeats the
// tokens it has just drafted, which handles periodic text well.
ngram_drafter_draft :: proc(d: ^Ngram_Drafter, out_draft: []i32) -> int {
	ensure(d != nil, "drafter must not be nil")
	if d.total < NGRAM_MIN_ORDER || len(out_draft) == 0 {
		return 0
	}
	want := min(len(out_draft), d.max_draft)
	for order := NGRAM_MAX_ORDER; order >= NGRAM_MIN_ORDER; order -= 1 {
		if d.total < order {
			continue
		}
		start := ngram_best_continuation(d, order)
		if start == 0 {
			continue
		}
		return ngram_copy_continuation(d, start, out_draft[:want])
	}
	return 0
}

// ngram_best_continuation votes over earlier occurrences of the current
// suffix of length `order`. It walks up to NGRAM_VOTE_CANDIDATES occurrences
// most-recent-first via the link table, counts continuations, and returns the
// index right after the most recent occurrence carrying the winning token
// (most frequent, ties to the most recent). Returns 0 when there is no
// earlier in-window occurrence. The candidate list is a fixed-size stack array.
@(private)
ngram_best_continuation :: proc(d: ^Ngram_Drafter, order: int) -> int {
	starts: [NGRAM_VOTE_CANDIDATES]int
	nexts: [NGRAM_VOTE_CANDIDATES]i32
	count := 0
	end := ngram_previous_end(d, order)
	window_start := max(0, d.total - len(d.history))
	for end != 0 && count < NGRAM_VOTE_CANDIDATES {
		if end - order < window_start || end >= d.total {
			break
		}
		if end < d.total && !ngram_grams_equal(d, end, d.total, order) {
			break
		}
		starts[count] = end
		nexts[count] = ngram_token_at(d, end)
		count += 1
		end = ngram_link_prev(d, starts[count - 1], order)
	}
	if count == 0 {
		return 0
	}
	best := 0
	best_votes := 0
	for i in 0 ..< count {
		votes := 0
		for j in 0 ..< count {
			if nexts[j] == nexts[i] {
				votes += 1
			}
		}
		if votes > best_votes {
			best_votes = votes
			best = i
		}
	}
	return starts[best]
}

@(private)
ngram_previous_end :: proc(d: ^Ngram_Drafter, order: int) -> int {
	hash := ngram_hash_at(d, d.total, order)
	mask := len(d.slots) - 1
	index := int(hash & u64(mask))
	for {
		slot := d.slots[index]
		if slot.last == 0 {
			return 0
		}
		if slot.hash == hash {
			previous := slot.last
			if previous >= d.total {
				previous = ngram_link_prev(d, d.total, order)
			}
			return previous
		}
		index = (index + 1) & mask
	}
}

// ngram_token_at returns the token at absolute position `pos`, reading the
// ring. Positions past the known history are the caller's draft, handled in
// ngram_copy_continuation.
@(private)
ngram_token_at :: proc(d: ^Ngram_Drafter, pos: int) -> i32 {
	return d.history[pos % len(d.history)]
}

// ngram_link_prev returns the occurrence before `end`, or 0. Links are keyed
// by ring position and order; a stale link from a wrapped ring reads as 0
// when its target is outside the live window, which callers check, and the
// token check in ngram_best_continuation guards the gram itself.
@(private)
ngram_link_prev :: proc(d: ^Ngram_Drafter, end, order: int) -> int {
	orders := NGRAM_MAX_ORDER - NGRAM_MIN_ORDER + 1
	index := (end % len(d.history)) * orders + (order - NGRAM_MIN_ORDER)
	return d.links[index]
}

// ngram_insert records that the gram of `order` ending at `end` occurred
// there, and links it to the previous occurrence of the same gram. The link
// overwrites whatever the ring position held from the previous wrap, so a
// wrapped window never resurrects a stale chain beyond the token check and
// the window bound in ngram_best_continuation.
@(private)
ngram_insert :: proc(d: ^Ngram_Drafter, order, end: int) {
	hash := ngram_hash_at(d, end, order)
	orders := NGRAM_MAX_ORDER - NGRAM_MIN_ORDER + 1
	link_index := (end % len(d.history)) * orders + (order - NGRAM_MIN_ORDER)
	mask := len(d.slots) - 1
	index := int(hash & u64(mask))
	for {
		slot := &d.slots[index]
		if slot.last == 0 {
			slot.hash = hash
			slot.last = end
			d.links[link_index] = 0
			d.used_slots += 1
			return
		}
		if slot.hash == hash {
			d.links[link_index] = slot.last
			slot.last = end
			return
		}
		index = (index + 1) & mask
	}
}

// ngram_drafter_rebuild clears the index and re-indexes the live window. It
// runs only when the table is half full, which evicted entries cause.
@(private)
ngram_drafter_rebuild :: proc(d: ^Ngram_Drafter) {
	mem.zero_slice(d.slots)
	mem.zero_slice(d.links)
	d.used_slots = 0
	window_start := max(0, d.total - len(d.history))
	for end in window_start + 1 ..= d.total {
		for order in NGRAM_MIN_ORDER ..= NGRAM_MAX_ORDER {
			if end - order >= window_start {
				ngram_insert(d, order, end)
			}
		}
	}
}

// ngram_copy_continuation fills `out` with the tokens that follow `start` and
// returns len(out). Positions past the known history read the draft itself.
@(private)
ngram_copy_continuation :: proc(d: ^Ngram_Drafter, start: int, out: []i32) -> int {
	total := d.total
	capacity := len(d.history)
	for j in 0 ..< len(out) {
		source := start + j
		if source < total {
			out[j] = d.history[source % capacity]
		} else {
			// source - total is below j, so that entry is already written.
			out[j] = out[source - total]
		}
	}
	return len(out)
}

// ngram_grams_equal reports whether the `order` tokens ending at `left_end` equal
// those ending at `right_end`. Both ends must lie in the live window.
@(private)
ngram_grams_equal :: proc(d: ^Ngram_Drafter, left_end, right_end, order: int) -> bool {
	capacity := len(d.history)
	for i in 0 ..< order {
		left := d.history[(left_end - order + i) % capacity]
		right := d.history[(right_end - order + i) % capacity]
		if left != right {
			return false
		}
	}
	return true
}

// ngram_hash_at hashes the `order` tokens ending at `end` and finishes with an
// avalanche step, so the low bits used for slot selection are well mixed.
@(private)
ngram_hash_at :: proc(d: ^Ngram_Drafter, end, order: int) -> u64 {
	capacity := len(d.history)
	hash := u64(0x9E37_79B9_7F4A_7C15) ~ u64(order)
	for i in 0 ..< order {
		token := u64(u32(d.history[(end - order + i) % capacity]))
		hash = (hash ~ token) * 0x0000_0100_0000_01B3
	}
	hash ~= hash >> 32
	hash *= 0xD6E8_FEB8_6659_FD93
	hash ~= hash >> 32
	return hash
}

// Spec_Verify_Result says what one speculative step commits.
//
//   - `accepted_count` drafted tokens matched the target and are kept.
//   - `bonus_token` is the target's own token after the accepted prefix. It is
//     always committed, so every step makes progress even with zero drafts.
//   - `committed_len` is accepted_count + 1, the number of new tokens.
//   - `rollback_snapshot_index` is accepted_count. The verify pass consumed the
//     last committed token and then the drafts, and state snapshot k holds the
//     state after the first k drafts. Committing snapshot k keeps exactly the
//     accepted tokens. The bonus token is fed in as the next step's input.
Spec_Verify_Result :: struct {
	accepted_count:           int,
	bonus_token:              i32,
	committed_len:            int,
	rollback_snapshot_index:  int,
}

// spec_verify_greedy checks drafts against the target's argmax and is exactly
// greedy decoding. `target_argmax[i]` is the target's choice after the first i
// draft tokens, so it has one more entry than `draft_tokens`. The first
// disagreement ends the accepted prefix, and its target token becomes the bonus.
spec_verify_greedy :: proc(draft_tokens: []i32, target_argmax: []i32) -> Spec_Verify_Result {
	ensure(
		len(target_argmax) == len(draft_tokens) + 1,
		"target_argmax must hold one prediction per draft token plus the bonus position",
	)
	accepted := 0
	for token, i in draft_tokens {
		if target_argmax[i] != token {
			break
		}
		accepted += 1
	}
	return spec_result(accepted, target_argmax[accepted])
}

// spec_verify_sampled is Leviathan et al. lossless speculative sampling. For
// each draft token d_i it accepts with probability min(1, p_i(d_i) / q_i(d_i)).
// On rejection it draws the bonus from the residual distribution
// max(0, p_i - q_i) normalised, which keeps the output distribution exact. When
// every draft is accepted the bonus is drawn from the target row after the
// last draft.
//
//   - `draft_tokens` has m entries.
//   - `draft_probs` is nil for a deterministic draft, which is one-hot on the
//     drafted token. Otherwise it holds m rows of the vocabulary size.
//   - `target_probs` holds m+1 rows of the vocabulary size. Rows must be the
//     temperature-scaled distributions the target samples from. They need not
//     sum to one, but each must carry mass.
//
// Random draws come from `sampler`'s splitmix64 stream, so a seed reproduces
// the same accept and reject sequence. Nothing is allocated.
spec_verify_sampled :: proc(
	sampler: ^Sampler,
	draft_tokens: []i32,
	draft_probs: []f32,
	target_probs: []f32,
) -> Spec_Verify_Result {
	ensure(sampler != nil, "sampler must not be nil")
	rows := len(draft_tokens) + 1
	ensure(
		len(target_probs) > 0 && len(target_probs) % rows == 0,
		"target_probs must hold one row per draft token plus the bonus row",
	)
	vocab := len(target_probs) / rows
	has_proposal := draft_probs != nil
	ensure(
		!has_proposal || len(draft_probs) == len(draft_tokens) * vocab,
		"draft_probs must hold one vocabulary row per draft token",
	)

	for token, i in draft_tokens {
		ensure(token >= 0 && int(token) < vocab, "draft token lies outside the target vocabulary")
		target := target_probs[i * vocab:(i + 1) * vocab]
		proposal: []f32
		if has_proposal {
			proposal = draft_probs[i * vocab:(i + 1) * vocab]
		}
		target_mass := spec_row_mass(target, nil, -1, false)
		ensure(target_mass > 0, "target distribution must carry probability mass")
		p := f64(target[token]) / target_mass
		q := spec_proposal_at(proposal, token, int(token))
		if next_uniform(sampler) < spec_accept_probability(p, q) {
			continue
		}
		bonus := spec_sample_residual(sampler, target, proposal, token)
		return spec_result(i, bonus)
	}

	bonus_row := target_probs[len(draft_tokens) * vocab:]
	bonus := spec_sample_residual(sampler, bonus_row, nil, -1)
	return spec_result(len(draft_tokens), bonus)
}

// SPEC_RESIDUAL_SCAN_LIMIT switches residual sampling from a direct linear scan
// over `q_dist` to an in-place index sort + two-pointer merge when
// len(p_dist) * len(q_dist) exceeds this threshold.
@(private)
SPEC_RESIDUAL_SCAN_LIMIT :: 16384

// spec_verify_sampled_logits is exact Leviathan'22 / Chen'23 chain speculative
// sampling directly from logits under `sampler.params` (temp, top_k, top_p,
// repeat_penalty, repeat_last_n). Neither `target_logits` nor `draft_logits` is
// mutated, and no heap allocation occurs.
//
//   - `sampler` supplies `Sampler_Params`, the RNG stream, and the candidate
//     workspace for target distributions (capacity >= `vocab_size`).
//   - `draft_sampler` supplies the separate candidate workspace for draft
//     distributions when `draft_logits` is non-empty. It may be nil for
//     deterministic drafts and must be distinct from `sampler` otherwise.
//     Draft distributions are always built with `sampler.params`.
//   - `draft_tokens` holds m drafted token ids.
//   - `target_logits` holds `(m + 1) * vocab_size` floats; row `i` is the target
//     logit vector after accepting `draft_tokens[:i]`.
//   - `draft_logits` is nil/empty for a deterministic one-hot draft
//     q_i = δ_{draft_tokens[i]}. Otherwise it holds `m * draft_stride` floats.
//   - `draft_vocab_ids` is optional; when non-nil it maps draft logit index `j`
//     to full vocabulary token id `draft_vocab_ids[j]` (for shortlisted drafters).
//   - `history` is the committed token history before draft 0. Row `i` applies
//     repeat penalty over the tail of `history ++ draft_tokens[:i]`.
//   - `cached_draft_dists` and `cached_draft_offsets`, when both are non-nil,
//     hold prebuilt draft distributions q_i as
//     `cached_draft_dists[cached_draft_offsets[i]:cached_draft_offsets[i+1]]`.
//     The verifier then skips the q_i rebuild. The cache can be reordered when
//     residual sampling uses its large-support merge path.
spec_verify_sampled_logits :: proc(
	sampler: ^Sampler,
	draft_sampler: ^Sampler,
	draft_tokens: []i32,
	target_logits: []f32,
	draft_logits: []f32,
	draft_vocab_ids: []i32,
	vocab_size: int,
	history: []i32,
	cached_draft_dists: []Candidate = nil,
	cached_draft_offsets: []int = nil,
) -> Spec_Verify_Result {
	ensure(sampler != nil, "sampler must not be nil")
	ensure(vocab_size > 0, "vocab_size must be positive")
	ensure(vocab_size <= sampler.vocab_size, "vocab_size exceeds sampler workspace")
	rows := len(draft_tokens) + 1
	ensure(
		len(target_logits) == rows * vocab_size,
		"target_logits must hold one row per draft token plus the bonus row",
	)
	has_proposal := len(draft_logits) > 0
	draft_stride := 0
	if has_proposal {
		ensure(
			len(draft_tokens) > 0 && len(draft_logits) % len(draft_tokens) == 0,
			"draft_logits must hold one row per draft token",
		)
		draft_stride = len(draft_logits) / len(draft_tokens)
		ensure(
			draft_vocab_ids == nil || len(draft_vocab_ids) == draft_stride,
			"draft_vocab_ids length must match draft row stride",
		)
	}
	has_cache := cached_draft_dists != nil || cached_draft_offsets != nil
	ensure(
		has_cache == (cached_draft_dists != nil && cached_draft_offsets != nil),
		"cached draft distributions need both entries and offsets",
	)
	if has_cache {
		ensure(has_proposal, "cached draft distributions need draft logits")
		ensure(
			len(cached_draft_offsets) == len(draft_tokens) + 1,
			"cached draft offsets must hold one start and one end per draft token",
		)
		previous := 0
		ensure(cached_draft_offsets[0] == 0, "cached draft offsets must start at zero")
		for offset in cached_draft_offsets[1:] {
			ensure(offset >= previous && offset <= len(cached_draft_dists), "invalid cached draft offset")
			previous = offset
		}
	} else if has_proposal {
		ensure(draft_sampler != nil, "draft_sampler must not be nil when draft_logits are provided")
		ensure(draft_sampler != sampler, "draft_sampler must be distinct from sampler when draft_logits are provided")
		ensure(draft_stride <= draft_sampler.vocab_size, "draft row stride exceeds draft_sampler workspace")
	}

	for token, i in draft_tokens {
		ensure(token >= 0 && int(token) < vocab_size, "draft token lies outside the target vocabulary")
		target_row := target_logits[i * vocab_size:(i + 1) * vocab_size]
		p_dist := build_dist_with_params(sampler, sampler.params, target_row, history, draft_tokens[:i], nil)
		if len(p_dist) == 0 {
			return spec_result(i, -1)
		}
		p_d := dist_prob_linear(p_dist, token)
		q_dist: []Candidate
		q_d: f64 = 1.0
		if has_cache {
			q_dist = cached_draft_dists[cached_draft_offsets[i]:cached_draft_offsets[i+1]]
			q_d = dist_prob_linear(q_dist, token)
		} else if has_proposal {
			draft_row := draft_logits[i * draft_stride:(i + 1) * draft_stride]
			q_dist = build_dist_with_params(
				draft_sampler,
				sampler.params,
				draft_row,
				history,
				draft_tokens[:i],
				draft_vocab_ids,
			)
			q_d = dist_prob_linear(q_dist, token)
		}
		if next_uniform(sampler) < spec_accept_probability(p_d, q_d) {
			continue
		}
		bonus := sample_residual_dists(sampler, p_dist, q_dist, token)
		return spec_result(i, bonus)
	}

	bonus_row := target_logits[len(draft_tokens) * vocab_size:]
	p_bonus := build_dist_with_params(sampler, sampler.params, bonus_row, history, draft_tokens, nil)
	if len(p_bonus) == 0 {
		return spec_result(len(draft_tokens), -1)
	}
	bonus := sample_from_dist(sampler, p_bonus)
	return spec_result(len(draft_tokens), bonus)
}

// dist_prob_linear returns the probability assigned to `token` by sparse
// distribution `dist`. Summing matches handles duplicate ids defensively.
@(private)
dist_prob_linear :: proc(dist: []Candidate, token: i32) -> f64 {
	prob: f64 = 0
	for candidate in dist {
		if candidate.index == token {
			prob += candidate.weight
		}
	}
	return prob
}

// candidate_by_index orders candidates by ascending token id for two-pointer
// residual merging.
@(private)
candidate_by_index :: proc(a, b: Candidate) -> bool {
	return a.index < b.index
}

// sample_from_dist draws one token id from a sparse non-negative distribution.
@(private)
sample_from_dist :: proc(sampler: ^Sampler, dist: []Candidate) -> i32 {
	if len(dist) == 0 {
		return -1
	}
	total: f64 = 0
	for candidate in dist {
		if candidate.weight > 0 {
			total += candidate.weight
		}
	}
	if total <= 0 {
		return dist[0].index
	}
	draw := next_uniform(sampler) * total
	mass: f64 = 0
	last := dist[0].index
	for candidate in dist {
		if candidate.weight <= 0 {
			continue
		}
		last = candidate.index
		mass += candidate.weight
		if draw < mass {
			return candidate.index
		}
	}
	return last
}

// sample_residual_dists draws one token from norm(max(0, p_dist - q_dist)).
// When `q_dist` is empty it represents the deterministic one-hot draft on
// `draft_token`. When the residual mass is non-positive (numerical edge case),
// it falls back to drawing from `p_dist`.
@(private)
sample_residual_dists :: proc(
	sampler: ^Sampler,
	p_dist, q_dist: []Candidate,
	draft_token: i32,
) -> i32 {
	if len(q_dist) == 0 {
		total: f64 = 0
		for pc in p_dist {
			if pc.index != draft_token && pc.weight > 0 {
				total += pc.weight
			}
		}
		if total <= 0 {
			return sample_from_dist(sampler, p_dist)
		}
		draw := next_uniform(sampler) * total
		mass: f64 = 0
		last := p_dist[0].index
		for pc in p_dist {
			if pc.index == draft_token || pc.weight <= 0 {
				continue
			}
			last = pc.index
			mass += pc.weight
			if draw < mass {
				return pc.index
			}
		}
		return last
	}

	if len(p_dist) * len(q_dist) <= SPEC_RESIDUAL_SCAN_LIMIT {
		total: f64 = 0
		for pc in p_dist {
			total += max(pc.weight - dist_prob_linear(q_dist, pc.index), 0)
		}
		if total <= 0 {
			return sample_from_dist(sampler, p_dist)
		}
		draw := next_uniform(sampler) * total
		mass: f64 = 0
		last := p_dist[0].index
		for pc in p_dist {
			w := max(pc.weight - dist_prob_linear(q_dist, pc.index), 0)
			if w <= 0 {
				continue
			}
			last = pc.index
			mass += w
			if draw < mass {
				return pc.index
			}
		}
		return last
	}

	// Large support (e.g. top_k <= 0 on a full vocabulary): sort both slices by
	// token id in place and merge in O(|p| + |q|) without allocating.
	slice.sort_by(p_dist, candidate_by_index)
	slice.sort_by(q_dist, candidate_by_index)
	total: f64 = 0
	qi := 0
	for pc in p_dist {
		q_prob: f64 = 0
		for qi < len(q_dist) && q_dist[qi].index < pc.index {
			qi += 1
		}
		for qi < len(q_dist) && q_dist[qi].index == pc.index {
			q_prob += q_dist[qi].weight
			qi += 1
		}
		total += max(pc.weight - q_prob, 0)
	}
	if total <= 0 {
		return sample_from_dist(sampler, p_dist)
	}
	draw := next_uniform(sampler) * total
	mass: f64 = 0
	last := p_dist[0].index
	qi = 0
	for pc in p_dist {
		q_prob: f64 = 0
		for qi < len(q_dist) && q_dist[qi].index < pc.index {
			qi += 1
		}
		for qi < len(q_dist) && q_dist[qi].index == pc.index {
			q_prob += q_dist[qi].weight
			qi += 1
		}
		w := max(pc.weight - q_prob, 0)
		if w <= 0 {
			continue
		}
		last = pc.index
		mass += w
		if draw < mass {
			return pc.index
		}
	}
	return last
}

// Spec_Stats tracks acceptance over a run. Feed it with `spec_stats_record`.
Spec_Stats :: struct {
	steps:              int,
	drafted:            int,
	accepted:           int,
	committed:          int,
	acceptance_rate:    f64,
	avg_tokens_per_step: f64,
}

// spec_stats_record adds one verified step, where `draft_len` tokens were
// proposed, and refreshes the two derived rates.
spec_stats_record :: proc(stats: ^Spec_Stats, draft_len: int, result: Spec_Verify_Result) {
	ensure(stats != nil, "stats must not be nil")
	stats.steps += 1
	stats.drafted += draft_len
	stats.accepted += result.accepted_count
	stats.committed += result.committed_len
	stats.acceptance_rate = 0
	if stats.drafted > 0 {
		stats.acceptance_rate = f64(stats.accepted) / f64(stats.drafted)
	}
	stats.avg_tokens_per_step = 0
	if stats.steps > 0 {
		stats.avg_tokens_per_step = f64(stats.committed) / f64(stats.steps)
	}
}

// spec_result builds the verify result for an accepted prefix and its bonus.
@(private)
spec_result :: proc(accepted: int, bonus: i32) -> Spec_Verify_Result {
	return {
		accepted_count          = accepted,
		bonus_token             = bonus,
		committed_len           = accepted + 1,
		rollback_snapshot_index = accepted,
	}
}

// spec_proposal_at returns the draft probability of token `index`. A nil
// proposal is a deterministic draft on `token`, so it is one-hot there. A
// negative `token` with a nil proposal means there is no draft, which has zero
// mass everywhere.
@(private)
spec_proposal_at :: proc(proposal: []f32, token: i32, index: int) -> f64 {
	if proposal != nil {
		return f64(proposal[index])
	}
	if i32(index) == token {
		return 1
	}
	return 0
}

// spec_accept_probability is min(1, p / q). A token the draft could not have
// proposed (q <= 0) is accepted whenever the target gives it mass.
@(private)
spec_accept_probability :: proc(p, q: f64) -> f64 {
	if q <= 0 {
		if p > 0 {
			return 1
		}
		return 0
	}
	return min(1, p / q)
}

// spec_sample_residual draws one token from the residual max(0, p - q)
// normalised, or from p itself when the residual is empty. A nil proposal with
// token -1 is a plain draw from `target`.
@(private)
spec_sample_residual :: proc(sampler: ^Sampler, target, proposal: []f32, token: i32) -> i32 {
	residual := true
	mass_total := spec_row_mass(target, nil, -1, false)
	ensure(mass_total > 0, "target distribution must carry probability mass")
	scale := 1.0 / mass_total
	total := spec_row_mass(target, proposal, token, residual, scale)
	if total <= 0 {
		residual = false
		total = spec_row_mass(target, proposal, token, residual, scale)
	}

	draw := next_uniform(sampler) * total
	mass: f64 = 0
	last := 0
	for p, index in target {
		weight := spec_weight(p, proposal, token, index, residual, scale)
		if weight <= 0 {
			continue
		}
		last = index
		mass += weight
		if draw < mass {
			return i32(index)
		}
	}
	return i32(last)
}

// spec_row_mass sums the weights of one row, with or without the residual.
@(private)
spec_row_mass :: proc(target, proposal: []f32, token: i32, residual: bool, scale: f64 = 1) -> f64 {
	total: f64 = 0
	for p, index in target {
		total += spec_weight(p, proposal, token, index, residual, scale)
	}
	return total
}

// spec_weight is max(0, p - q) for the residual, or max(0, p) otherwise, where
// `scale` normalises the target row so unnormalised rows are accepted.
@(private)
spec_weight :: proc(p: f32, proposal: []f32, token: i32, index: int, residual: bool, scale: f64 = 1) -> f64 {
	mass := max(f64(p), 0) * scale
	if !residual {
		return mass
	}
	return max(mass - spec_proposal_at(proposal, token, index), 0)
}
