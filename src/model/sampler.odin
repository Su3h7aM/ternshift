package model

import "base:intrinsics"
import "core:math"
import "core:mem"
import "core:simd"
import "core:slice"
@(require) import "core:fmt"
import tracy "../tracy"

// DEFAULT_SAMPLER_PARAMS mirrors llama.cpp's usual text generation defaults and
// is a sane starting point when a model file carries no sampling metadata.
DEFAULT_SAMPLER_PARAMS :: Sampler_Params{
	temp           = 0.8,
	top_k          = 40,
	top_p          = 0.95,
	repeat_penalty = 1.0,
	repeat_last_n  = 64,
	seed           = 0,
}

// Sampler_Params configures token selection.
//
//   - `temp` at or below zero selects the argmax and disables every other filter.
//   - `top_k` above zero truncates the candidate set to the k highest logits;
//     zero or negative disables the filter. The selection runs through a
//     bounded heap, so only k candidates are ever scored.
//   - `top_p` in the open interval (0, 1) keeps the smallest prefix of the
//     ordered candidates whose probability mass reaches `top_p`; any other value
//     disables the filter.
//   - `repeat_penalty` not equal to 1 scales logits of recently emitted tokens:
//     positive logits are divided and negative logits are multiplied, so the
//     penalty always pushes a repeated token down.
//   - `repeat_last_n` picks how many of the most recent tokens are penalised:
//     positive counts back that many, negative uses every supplied token, and
//     zero disables the penalty.
//   - `seed` initialises the splitmix64 stream, so equal params reproduce an
//     identical sample sequence.
Sampler_Params :: struct {
	temp:           f32,
	top_k:          i32,
	top_p:          f32,
	repeat_penalty: f32,
	repeat_last_n:  i32,
	seed:           u64,
}

// Candidate is one scored token while the filters run. `weight` holds the
// temperature-scaled softmax weight of the current pass.
Candidate :: struct {
	logit:  f32,
	index:  i32,
	weight: f64,
}

// Sampler owns the candidate workspace used by `sample` and the splitmix64
// stream state. Create it with `sampler_init` and release it with
// `sampler_destroy`; a zero Sampler owns nothing and samples nothing.
Sampler :: struct {
	params:      Sampler_Params,
	rng:         u64,
	allocator:   mem.Allocator,
	vocab_size:  int,
	// candidates holds one scratch entry per vocabulary token. `sample` only ever
	// writes the entries it scores, so with `top_k` set the few selected entries
	// stay in cache instead of the whole vocabulary being copied and sorted. It
	// is private to `sample` and only exposed because Odin has no private fields.
	candidates:  []Candidate,
	// repeat_bits tracks which token ids lie in the active repeat window during
	// non-mutating distribution builds (`sampler_build_dist`). It is always
	// cleared before returning so each call only touches O(window) words.
	repeat_bits: []u64,
}

// sampler_init allocates the candidate workspace once, so every later `sample`
// call is allocation free. `vocab_size` is the largest logits length `sample`
// will accept; passing a longer slice is a programming error and trips an
// `ensure`. `repeat_vocab_size`, when larger than `vocab_size`, sizes
// `repeat_bits` to the full vocabulary so shortlist sampling keeps O(1)
// repeat-penalty lookups. The caller must call `sampler_destroy` on the result.
sampler_init :: proc(
	params: Sampler_Params,
	vocab_size: int,
	allocator := context.allocator,
	loc := #caller_location,
	repeat_vocab_size := 0,
) -> (
	sampler: Sampler,
	err: mem.Allocator_Error,
) #optional_allocator_error {
	capacity := max(vocab_size, 0)
	repeat_capacity := max(repeat_vocab_size, capacity)
	sampler.params = params
	sampler.allocator = allocator
	sampler.vocab_size = capacity
	sampler.rng = params.seed
	if capacity > 0 {
		sampler.candidates = make([]Candidate, capacity, allocator, loc) or_return
		bit_words := (repeat_capacity + 63) / 64
		bits, bits_err := make([]u64, bit_words, allocator, loc)
		if bits_err != nil {
			delete(sampler.candidates, allocator)
			sampler.candidates = nil
			return {}, bits_err
		}
		sampler.repeat_bits = bits
	}
	return
}

// sampler_is_greedy reports whether `params` reduces to plain unpenalised
// argmax decoding (non-positive or non-finite temperature, and repeat penalty
// inactive). Speculative loops use this to stay on their zero-readback argmax
// fast path.
sampler_is_greedy :: proc(params: Sampler_Params) -> bool {
	if !(params.temp <= 0 || math.is_nan(params.temp) || math.is_inf(params.temp)) {
		return false
	}
	penalty := params.repeat_penalty
	return penalty <= 0 || penalty == 1 || math.is_nan(penalty) || math.is_inf(penalty) || params.repeat_last_n == 0
}

// sampler_reset installs new params and restarts the random stream from
// `params.seed`, so a seeded run repeats exactly.
sampler_reset :: proc(sampler: ^Sampler, params: Sampler_Params) {
	ensure(sampler != nil, "sampler must not be nil")
	sampler.params = params
	sampler.rng = params.seed
}

// sampler_destroy releases the candidate workspace. A zero Sampler, and a
// second call, are no-ops.
sampler_destroy :: proc(sampler: ^Sampler) {
	if sampler == nil {
		return
	}
	allocator := sampler.allocator
	delete(sampler.candidates, allocator)
	delete(sampler.repeat_bits, allocator)
	sampler^ = {}
}

// sample picks the next token id from the finite `logits`, or returns -1
// when there are none.
//
// The repeat penalty is written into `logits` in place, so pass the logits of
// the current step and do not sample the same buffer twice. `recent_tokens`
// holds the token history; only its tail is inspected. The workspace acquired
// by `sampler_init` covers the whole vocabulary, so no call here allocates.
// With `top_k` set only the k selected candidates are written to it.
sample :: proc(sampler: ^Sampler, logits: []f32, recent_tokens: []i32) -> i32 {
	z := tracy.zone("sample")
	when !tracy.ENABLED {
		_ = z
	} else {
		sample_nonfinite = 0
	}
	ensure(sampler != nil, "sampler must not be nil")
	if len(logits) == 0 {
		return -1
	}
	ensure(
		len(logits) <= sampler.vocab_size,
		"logits are longer than the sampler workspace; pass the vocabulary size to sampler_init",
	)
	workspace := sampler.candidates[:len(logits)]
	apply_repeat_penalty(sampler.params, logits, recent_tokens, workspace)
	if sampler.params.temp <= 0 || math.is_nan(sampler.params.temp) || math.is_inf(sampler.params.temp) {
		token := argmax(logits)
		when tracy.ENABLED {
			text := fmt.tprintf("path=greedy n=%d kept=1", len(logits))
			if sample_nonfinite != 0 {
				text = fmt.tprintf("path=greedy n=%d kept=1 nonfinite=%d", len(logits), sample_nonfinite)
			}
			tracy.zone_text(z, text)
		}
		return token
	}

	kept := 0
	if sampler.params.top_k > 0 {
		limit := min(int(sampler.params.top_k), len(logits))
		kept = collect_top_k(logits, workspace[:limit])
	} else {
		for logit, index in logits {
			if math.is_nan(logit) || math.is_inf(logit) {
				when tracy.ENABLED {
					sample_nonfinite += 1
				}
				continue
			}
			workspace[kept] = {logit = logit, index = i32(index)}
			kept += 1
		}
	}
	if kept == 0 {
		when tracy.ENABLED {
			path := sampler.params.top_k > 0 ? "topk" : "full"
			text := fmt.tprintf("path=%s n=%d kept=0", path, len(logits))
			if sample_nonfinite != 0 {
				text = fmt.tprintf("path=%s n=%d kept=0 nonfinite=%d", path, len(logits), sample_nonfinite)
			}
			tracy.zone_text(z, text)
		}
		return -1
	}
	candidates := workspace[:kept]
	cut, kept_total := score_and_truncate_candidates(sampler.params, candidates)
	when tracy.ENABLED {
		path := sampler.params.top_k > 0 ? "topk" : "full"
		text := fmt.tprintf("path=%s n=%d kept=%d", path, len(logits), cut)
		if sample_nonfinite != 0 {
			text = fmt.tprintf("path=%s n=%d kept=%d nonfinite=%d", path, len(logits), cut, sample_nonfinite)
		}
		tracy.zone_text(z, text)
	}

	// `kept_total` is positive because the peak candidate always weighs 1.
	draw := next_uniform(sampler) * kept_total
	mass: f64 = 0
	for candidate in candidates[:cut] {
		mass += candidate.weight
		if draw < mass {
			return candidate.index
		}
	}
	return candidates[cut - 1].index
}

when tracy.ENABLED {
	@(private, thread_local)
	sample_nonfinite: int
}

// sampler_build_dist computes the exact probability distribution that `sample`
// draws from for `logits`, without mutating `logits`. The returned slice aliases
// `sampler.candidates` and is valid until the next call using `sampler`.
//
// When repeat penalty is active, the penalty window covers the last
// `repeat_last_n` tokens of `history` followed by `extra_prefix` (or all of
// them when `repeat_last_n < 0`), avoiding temporary slice concatenation.
// When `vocab_ids` is non-nil, entry `j` of `logits` represents vocabulary
// token id `vocab_ids[j]` instead of `j`.
//
// For greedy parameters (`temp <= 0`, NaN, or Inf) the result is a one-hot
// entry on the penalised argmax. When there are no finite logits the result is
// nil. Otherwise the returned entries are sorted descending (tie-break lower
// token id) and their `weight` fields are normalised probabilities summing to 1.
sampler_build_dist :: proc(
	sampler: ^Sampler,
	logits: []f32,
	history: []i32,
	extra_prefix: []i32 = nil,
	vocab_ids: []i32 = nil,
) -> []Candidate {
	ensure(sampler != nil, "sampler must not be nil")
	return build_dist_with_params(sampler, sampler.params, logits, history, extra_prefix, vocab_ids)
}

// build_dist_with_params is the shared non-mutating distribution builder that
// accepts explicit `params` so speculative verification can score draft logits
// under the target sampler's exact parameters without mutating either struct.
@(private)
build_dist_with_params :: proc(
	sampler: ^Sampler,
	params: Sampler_Params,
	logits: []f32,
	history: []i32,
	extra_prefix: []i32,
	vocab_ids: []i32,
) -> []Candidate {
	ensure(sampler != nil, "sampler must not be nil")
	if len(logits) == 0 {
		return nil
	}
	ensure(
		len(logits) <= sampler.vocab_size,
		"logits are longer than the sampler workspace; pass the vocabulary size to sampler_init",
	)
	ensure(vocab_ids == nil || len(vocab_ids) == len(logits), "vocab_ids length must match logits length")

	workspace := sampler.candidates[:len(logits)]
	hist_win, extra_win, repeat_active := repeat_window_slices(params, history, extra_prefix)
	if repeat_active {
		set_repeat_bits(sampler.repeat_bits, hist_win, extra_win)
	}
	defer if repeat_active {
		clear_repeat_bits(sampler.repeat_bits, hist_win, extra_win)
	}

	if params.temp <= 0 || math.is_nan(params.temp) || math.is_inf(params.temp) {
		kept := collect_top_k_scan(
			logits,
			workspace[:1],
			vocab_ids,
			repeat_active,
			params.repeat_penalty,
			sampler.repeat_bits,
			hist_win,
			extra_win,
			false,
		)
		if kept == 0 {
			return nil
		}
		workspace[0].weight = 1.0
		return workspace[:1]
	}

	kept := 0
	if params.top_k > 0 {
		limit := min(int(params.top_k), len(logits))
		kept = collect_top_k_filtered(
			logits,
			workspace[:limit],
			vocab_ids,
			repeat_active,
			params.repeat_penalty,
			sampler.repeat_bits,
			hist_win,
			extra_win,
		)
	} else {
		for raw_logit, index in logits {
			id := i32(index) if vocab_ids == nil else vocab_ids[index]
			logit := raw_logit
			if repeat_active && is_repeated_token(id, sampler.repeat_bits, hist_win, extra_win) {
				logit = penalize_logit(logit, params.repeat_penalty)
			}
			if math.is_nan(logit) || math.is_inf(logit) {
				continue
			}
			workspace[kept] = {logit = logit, index = id}
			kept += 1
		}
	}
	if kept == 0 {
		return nil
	}

	candidates := workspace[:kept]
	cut, kept_total := score_and_truncate_candidates(params, candidates)
	inv_total := 1.0 / kept_total
	for &candidate in candidates[:cut] {
		candidate.weight *= inv_total
	}
	return candidates[:cut]
}

// score_and_truncate_candidates sorts `candidates` descending, computes
// temperature-scaled softmax weights in f64, and applies top-p nucleus
// truncation. It returns the prefix length to keep and its unnormalised mass.
@(private)
score_and_truncate_candidates :: proc(params: Sampler_Params, candidates: []Candidate) -> (cut: int, kept_total: f64) {
	kept := len(candidates)
	slice.sort_by(candidates, candidate_descending)

	scaled := 1.0 / f64(params.temp)
	peak := f64(candidates[0].logit)
	total: f64 = 0
	for &candidate in candidates[:kept] {
		weight := math.exp((f64(candidate.logit) - peak) * scaled)
		candidate.weight = weight
		total += weight
	}

	cut = kept
	kept_total = total
	if params.top_p > 0 && params.top_p < 1 {
		threshold := f64(params.top_p) * total
		mass: f64 = 0
		for candidate, index in candidates[:kept] {
			mass += candidate.weight
			if mass >= threshold {
				cut = index + 1
				kept_total = mass
				break
			}
		}
	}
	return cut, kept_total
}

// cross_entropy_loss returns the negative log probability of `target_id` under
// the softmax of `logits`, accumulated in f64 after subtracting the maximum so
// large logits cannot overflow. An empty slice or an out-of-range `target_id`
// cannot happen and reports positive infinity instead.
cross_entropy_loss :: proc(logits: []f32, target_id: i32) -> f64 {
	if len(logits) == 0 || target_id < 0 || int(target_id) >= len(logits) {
		return math.INF_F64
	}
	peak := logits[0]
	for logit in logits {
		if logit > peak {
			peak = logit
		}
	}
	sum: f64 = 0
	for logit in logits {
		sum += math.exp(f64(logit) - f64(peak))
	}
	return f64(peak) + math.ln(sum) - f64(logits[target_id])
}

// Perplexity_Acc accumulates per-token cross entropy so a whole evaluation pass
// reduces to one `ppl` query. The zero value is ready to use.
Perplexity_Acc :: struct {
	// Sum of every added loss. Exposed so a caller can report mean loss too.
	sum_loss: f64,
	// Number of added losses.
	count:    int,
}

// add records one token loss. Non-finite losses are recorded as they arrive and
// propagate into `ppl`, so a broken step never hides inside an average.
add :: proc(acc: ^Perplexity_Acc, loss: f64) {
	ensure(acc != nil, "accumulator must not be nil")
	acc.sum_loss += loss
	acc.count += 1
}

// ppl returns `exp(mean loss)`, the perplexity of every recorded token. It
// returns 0 before the first `add`, because no prediction has been scored.
ppl :: proc(acc: ^Perplexity_Acc) -> f64 {
	ensure(acc != nil, "accumulator must not be nil")
	if acc.count == 0 {
		return 0
	}
	return math.exp(acc.sum_loss / f64(acc.count))
}

// apply_repeat_penalty scales the logits of the recent token window in place.
@(private)
apply_repeat_penalty :: proc(params: Sampler_Params, logits: []f32, recent: []i32, workspace: []Candidate) {
	penalty := params.repeat_penalty
	if penalty <= 0 || penalty == 1 || math.is_nan(penalty) || math.is_inf(penalty) ||
	   params.repeat_last_n == 0 || len(recent) == 0 {
		return
	}
	window := recent
	if params.repeat_last_n > 0 && int(params.repeat_last_n) < len(recent) {
		window = recent[len(recent) - int(params.repeat_last_n):]
	}
	for id in window {
		if id >= 0 && int(id) < len(logits) {
			workspace[id].weight = 0
		}
	}
	for id in window {
		if id < 0 || int(id) >= len(logits) || workspace[id].weight != 0 {
			continue
		}
		workspace[id].weight = 1
		logits[id] = penalize_logit(logits[id], penalty)
	}
}

// penalize_logit applies the repeat penalty to one logit so repeated tokens are
// always pushed downward regardless of sign.
@(private)
penalize_logit :: proc(logit, penalty: f32) -> f32 {
	if logit > 0 {
		return logit / penalty
	}
	return logit * penalty
}

// repeat_window_slices returns the tail slices of `history` and `extra_prefix`
// that fall inside the active repeat-penalty window without allocating.
@(private)
repeat_window_slices :: proc(
	params: Sampler_Params,
	history, extra_prefix: []i32,
) -> (
	hist_win, extra_win: []i32,
	active: bool,
) {
	penalty := params.repeat_penalty
	if penalty <= 0 || penalty == 1 || math.is_nan(penalty) || math.is_inf(penalty) ||
	   params.repeat_last_n == 0 || (len(history) == 0 && len(extra_prefix) == 0) {
		return nil, nil, false
	}
	if params.repeat_last_n < 0 {
		return history, extra_prefix, true
	}
	want := int(params.repeat_last_n)
	if len(extra_prefix) >= want {
		return nil, extra_prefix[len(extra_prefix) - want:], true
	}
	extra_win = extra_prefix
	rem := want - len(extra_prefix)
	if rem >= len(history) {
		hist_win = history
	} else {
		hist_win = history[len(history) - rem:]
	}
	return hist_win, extra_win, true
}

@(private)
set_repeat_bits :: proc(bits: []u64, hist_win, extra_win: []i32) {
	for id in hist_win {
		if id >= 0 {
			word := int(id) >> 6
			if word < len(bits) {
				bits[word] |= u64(1) << u64(id & 63)
			}
		}
	}
	for id in extra_win {
		if id >= 0 {
			word := int(id) >> 6
			if word < len(bits) {
				bits[word] |= u64(1) << u64(id & 63)
			}
		}
	}
}

@(private)
clear_repeat_bits :: proc(bits: []u64, hist_win, extra_win: []i32) {
	for id in hist_win {
		if id >= 0 {
			word := int(id) >> 6
			if word < len(bits) {
				bits[word] &= ~(u64(1) << u64(id & 63))
			}
		}
	}
	for id in extra_win {
		if id >= 0 {
			word := int(id) >> 6
			if word < len(bits) {
				bits[word] &= ~(u64(1) << u64(id & 63))
			}
		}
	}
}

// is_repeated_token checks whether `id` is in the active repeat window. Ids
// within `bits` are O(1); ids outside (e.g. a shortlist draft sampler sized to
// shortlist length rather than full vocabulary) fall back to scanning the windows.
@(private)
is_repeated_token :: proc(id: i32, bits: []u64, hist_win, extra_win: []i32) -> bool {
	if id < 0 {
		return false
	}
	word := int(id) >> 6
	if word < len(bits) {
		return (bits[word] & (u64(1) << u64(id & 63))) != 0
	}
	for token in extra_win {
		if token == id {
			return true
		}
	}
	for token in hist_win {
		if token == id {
			return true
		}
	}
	return false
}

// argmax returns the first index holding the largest finite logit, or -1.
@(private)
argmax :: proc(logits: []f32) -> i32 {
	LANES :: 32
	neg_inf := #simd[LANES]f32{} + math.inf_f32(-1)
	best_val := neg_inf
	best_idx := #simd[LANES]i32{} + -1
	indices := #simd[LANES]i32{
		0, 1, 2, 3, 4, 5, 6, 7,
		8, 9, 10, 11, 12, 13, 14, 15,
		16, 17, 18, 19, 20, 21, 22, 23,
		24, 25, 26, 27, 28, 29, 30, 31,
	}
	at := 0
	for ; at + LANES <= len(logits); at += LANES {
		block := intrinsics.unaligned_load((^#simd[LANES]f32)(raw_data(logits[at:])))
		valid := simd.bit_and(
			simd.lanes_gt(block, neg_inf),
			simd.lanes_lt(block, #simd[LANES]f32{} + math.inf_f32(1)),
		)
		when tracy.ENABLED {
			if simd.reduce_or(simd.bit_not(valid)) != 0 {
				for lane in 0 ..< LANES {
					logit := logits[at + lane]
					if math.is_nan(logit) || math.is_inf(logit) {
						sample_nonfinite += 1
					}
				}
			}
		}
		clean := simd.select(valid, block, neg_inf)
		better := simd.lanes_gt(clean, best_val)
		best_val = simd.select(better, clean, best_val)
		best_idx = simd.select(better, indices, best_idx)
		indices += #simd[LANES]i32{} + LANES
	}
	best_value: f32 = math.inf_f32(-1)
	best: i32 = -1
	for lane in 0 ..< LANES {
		value := simd.extract(best_val, lane)
		index := simd.extract(best_idx, lane)
		if index >= 0 && (best < 0 || value > best_value || (value == best_value && index < best)) {
			best_value = value
			best = index
		}
	}
	for ; at < len(logits); at += 1 {
		logit := logits[at]
		if math.is_nan(logit) || math.is_inf(logit) {
			when tracy.ENABLED {
				sample_nonfinite += 1
			}
			continue
		}
		if best < 0 || logit > best_value || (logit == best_value && i32(at) < best) {
			best_value = logit
			best = i32(at)
		}
	}
	return best
}

// candidate_descending orders candidates best first: a higher logit wins and,
// when two logits are equal, the lower token index does. The index tie-break is
// what makes a run with repeated logits reproducible, and it is the order a
// stable sort of the scan order produced before top-k selection existed.
@(private)
candidate_descending :: proc(a, b: Candidate) -> bool {
	if a.logit != b.logit {
		return a.logit > b.logit
	}
	return a.index < b.index
}

// candidate_worse reports whether `a` ranks below `b`, so the root of a min-heap
// ordered by it is the weakest candidate kept so far.
@(private)
candidate_worse :: proc(a, b: Candidate) -> bool {
	return candidate_descending(b, a)
}

TOP_K_LANES :: 32

// top_k_scan_bound is the smallest raw logit in a block that can reach `floor`
// after the repeat penalty. `penalize_logit` is monotone, so one lower bound
// is safe for both repeated and other tokens. The relative margin covers the
// rounding of the inverse in f32.
@(private)
top_k_scan_bound :: #force_inline proc "contextless" (
	floor: f32,
	repeat_active: bool,
	repeat_penalty: f32,
) -> f32 {
	if !repeat_active || repeat_penalty >= 1 {
		return floor
	}
	exact: f64
	if floor > 0 {
		exact = f64(floor) * f64(repeat_penalty)
	} else if floor < 0 {
		exact = f64(floor) / f64(repeat_penalty)
	} else {
		return math.inf_f32(-1)
	}
	if exact > 0 {
		exact *= 1.0 - 1.0e-4
	} else {
		exact *= 1.0 + 1.0e-4
	}
	bound := f32(exact)
	if floor < 0 && bound >= 0 {
		return math.inf_f32(-1)
	}
	return bound
}

// top_k_insert offers one finite candidate to the min-heap.
@(private)
top_k_insert :: #force_inline proc (
	heap: []Candidate,
	kept: ^int,
	logit: f32,
	index: i32,
) -> bool {
	candidate := Candidate{logit = logit, index = index}
	if kept^ < len(heap) {
		heap[kept^] = candidate
		candidate_sift_up(heap, kept^)
		kept^ += 1
		return true
	}
	if !candidate_worse(heap[0], candidate) {
		return false
	}
	heap[0] = candidate
	candidate_sift_down(heap, 0, kept^)
	return true
}

// top_k_offer_lane filters one logit and offers it to the heap.
@(private)
top_k_offer_lane :: #force_inline proc (
	logits: []f32,
	index: int,
	heap: []Candidate,
	kept: ^int,
	vocab_ids: []i32,
	repeat_active: bool,
	repeat_penalty: f32,
	repeat_bits: []u64,
	hist_win, extra_win: []i32,
) -> bool {
	id := i32(index) if vocab_ids == nil else vocab_ids[index]
	logit := logits[index]
	if repeat_active && is_repeated_token(id, repeat_bits, hist_win, extra_win) {
		logit = penalize_logit(logit, repeat_penalty)
	}
	if math.is_nan(logit) || math.is_inf(logit) {
		return false
	}
	return top_k_insert(heap, kept, logit, id)
}

// collect_top_k_scan fills `heap` with the highest finite logits and keeps a
// min-heap whose root is the weakest. A full heap rejects most blocks after
// one 32-lane compare, and only the lanes in the result mask run scalar code.
@(private)
collect_top_k_scan :: proc(
	logits: []f32,
	heap: []Candidate,
	vocab_ids: []i32,
	repeat_active: bool,
	repeat_penalty: f32,
	repeat_bits: []u64,
	hist_win, extra_win: []i32,
	count_nonfinite: bool,
) -> int {
	if len(heap) == 0 || len(logits) == 0 {
		return 0
	}
	kept := 0
	index := 0
	for ; index < len(logits) && kept < len(heap); index += 1 {
		when tracy.ENABLED {
			if count_nonfinite {
				raw := logits[index]
				if math.is_nan(raw) || math.is_inf(raw) {
					sample_nonfinite += 1
				}
			}
		}
		top_k_offer_lane(
			logits, index, heap, &kept, vocab_ids, repeat_active, repeat_penalty,
			repeat_bits, hist_win, extra_win,
		)
	}
	if kept < len(heap) {
		return kept
	}

	bound_vec: #simd[TOP_K_LANES]f32
	bound_valid := false
	// With identity ids, every candidate after the fill loop has a higher id
	// than every heap entry, so an equal logit cannot win the tie.
	strict := vocab_ids == nil
	at := index
	for ; at + TOP_K_LANES <= len(logits); at += TOP_K_LANES {
		block := intrinsics.unaligned_load((^#simd[TOP_K_LANES]f32)(raw_data(logits[at:])))
		if !bound_valid {
			bound_vec = #simd[TOP_K_LANES]f32{} +
				top_k_scan_bound(heap[0].logit, repeat_active, repeat_penalty)
			bound_valid = true
		}
		pass := simd.lanes_gt(block, bound_vec) if strict else simd.lanes_ge(block, bound_vec)
		when tracy.ENABLED {
			if count_nonfinite {
				pos_inf := #simd[TOP_K_LANES]f32{} + math.inf_f32(1)
				neg_inf := #simd[TOP_K_LANES]f32{} + math.inf_f32(-1)
				if simd.reduce_or(simd.lanes_ne(block, block)) != 0 ||
				   simd.reduce_or(simd.lanes_ge(block, pos_inf)) != 0 ||
				   simd.reduce_or(simd.lanes_le(block, neg_inf)) != 0 {
					for lane in 0 ..< TOP_K_LANES {
						logit := logits[at + lane]
						if math.is_nan(logit) || math.is_inf(logit) {
							sample_nonfinite += 1
						}
					}
				}
			}
		}
		if simd.reduce_or(pass) == 0 {
			continue
		}
		for lane in simd.extract_msbs(pass) {
			if top_k_offer_lane(
				logits, at+int(lane), heap, &kept, vocab_ids, repeat_active, repeat_penalty,
				repeat_bits, hist_win, extra_win,
			) {
				bound_valid = false
			}
		}
	}
	for ; at < len(logits); at += 1 {
		when tracy.ENABLED {
			if count_nonfinite {
				raw := logits[at]
				if math.is_nan(raw) || math.is_inf(raw) {
					sample_nonfinite += 1
				}
			}
		}
		top_k_offer_lane(
			logits, at, heap, &kept, vocab_ids, repeat_active, repeat_penalty,
			repeat_bits, hist_win, extra_win,
		)
	}
	return kept
}

// collect_top_k fills `heap` with the finite logits that rank highest, keeping a
// min-heap whose root is the weakest of them, and returns how many it kept.
//
// This is O(V log K) over a working set of K entries, versus filling a
// candidate per vocabulary token and sorting all of them. The heap order is the
// ranking of `candidate_descending`, so the survivors are exactly the K the
// stable sort of the full scan would have placed first.
@(private)
collect_top_k :: proc(logits: []f32, heap: []Candidate) -> int {
	return collect_top_k_scan(logits, heap, nil, false, 1, nil, nil, nil, true)
}

// collect_top_k_filtered is the non-mutating counterpart to `collect_top_k` used
// by `sampler_build_dist`: it applies repeat penalty on the fly and maps logit
// indices through `vocab_ids` when provided.
@(private)
collect_top_k_filtered :: proc(
	logits: []f32,
	heap: []Candidate,
	vocab_ids: []i32,
	repeat_active: bool,
	repeat_penalty: f32,
	repeat_bits: []u64,
	hist_win, extra_win: []i32,
) -> int {
	return collect_top_k_scan(
		logits,
		heap,
		vocab_ids,
		repeat_active,
		repeat_penalty,
		repeat_bits,
		hist_win,
		extra_win,
		false,
	)
}

// candidate_sift_up restores the min-heap invariant after `heap[slot]` grew stronger.
@(private)
candidate_sift_up :: proc(heap: []Candidate, slot: int) {
	at := slot
	for at > 0 {
		parent := (at - 1) / 2
		if !candidate_worse(heap[at], heap[parent]) {
			break
		}
		heap[at], heap[parent] = heap[parent], heap[at]
		at = parent
	}
}

// candidate_sift_down restores the min-heap invariant after `heap[at]` grew stronger.
@(private)
candidate_sift_down :: proc(heap: []Candidate, slot, count: int) {
	at := slot
	for {
		left := 2*at + 1
		if left >= count {
			return
		}
		weakest := left
		if right := left + 1; right < count && candidate_worse(heap[right], heap[left]) {
			weakest = right
		}
		if !candidate_worse(heap[weakest], heap[at]) {
			return
		}
		heap[at], heap[weakest] = heap[weakest], heap[at]
		at = weakest
	}
}

// next_u64 advances the splitmix64 stream and returns one word.
@(private)
next_u64 :: proc(sampler: ^Sampler) -> u64 {
	sampler.rng += 0x9E37_79B9_7F4A_7C15
	z := sampler.rng
	z = (z ~ (z >> 30)) * 0xBF58_476D_1CE4_E5B9
	z = (z ~ (z >> 27)) * 0x94D0_49BB_1331_11EB
	return z ~ (z >> 31)
}

// next_uniform maps the stream onto [0, 1) with 53 bits of precision, which is
// every bit an f64 mantissa can carry.
@(private)
next_uniform :: proc(sampler: ^Sampler) -> f64 {
	return f64(next_u64(sampler) >> 11) * (1.0 / 9007199254740992.0)
}
