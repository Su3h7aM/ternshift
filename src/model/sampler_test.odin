package model

import "core:math"
import "core:mem"
import "core:slice"
import "core:testing"

// expect_close asserts two floats agree within `epsilon`.
@(private)
expect_close :: proc(t: ^testing.T, got, want, epsilon: f64, message: string) {
	if !testing.expectf(t, math.abs(got - want) <= epsilon, "%s: got %v, want %v", message, got, want) {
		return
	}
}

// filled_sampler builds a sampler with `params` over `vocab_size` logits and
// registers its release with the test.
@(private)
filled_sampler :: proc(t: ^testing.T, params: Sampler_Params, vocab_size: int) -> (Sampler, bool) {
	sampler, err := sampler_init(params, vocab_size)
	if !testing.expectf(t, err == nil, "sampler_init: %v", err) {
		return {}, false
	}
	return sampler, true
}

@(test)
test_sampler_greedy_takes_argmax :: proc(t: ^testing.T) {
	sampler, ready := filled_sampler(t, {temp = 0}, 8)
	if !ready {
		return
	}
	defer sampler_destroy(&sampler)

	logits := []f32{1.0, -2.0, 7.5, 3.0}
	testing.expect_value(t, sample(&sampler, logits, nil), i32(2))
	testing.expect_value(t, sample(&sampler, logits, nil), i32(2))

	// A negative temperature asks for greedy decoding too.
	sampler.params.temp = -1
	testing.expect_value(t, sample(&sampler, logits, nil), i32(2))

	// Greedy decoding is the argmax even with every filter configured, and an
	// empty logit vector has no token to report.
	sampler.params.temp = 0
	sampler.params.top_k = 1
	sampler.params.top_p = 0.1
	testing.expect_value(t, sample(&sampler, logits, nil), i32(2))
	testing.expect_value(t, sample(&sampler, nil, nil), i32(-1))
}

@(test)
test_sampler_seed_reproduces_sequence :: proc(t: ^testing.T) {
	params := Sampler_Params {
		temp      = 1.0,
		top_k     = 4,
		top_p     = 0.95,
		seed      = 0xDEAD_BEEF,
	}
	logits := []f32{0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80}

	first, first_ready := filled_sampler(t, params, len(logits))
	if !first_ready {
		return
	}
	defer sampler_destroy(&first)
	second, second_ready := filled_sampler(t, params, len(logits))
	if !second_ready {
		return
	}
	defer sampler_destroy(&second)

	other_params := params
	other_params.seed = 0xFEED_FACE
	other, other_ready := filled_sampler(t, other_params, len(logits))
	if !other_ready {
		return
	}
	defer sampler_destroy(&other)

	matched := 0
	diverged := 0
	for _ in 0 ..< 64 {
		a := sample(&first, logits, nil)
		b := sample(&second, logits, nil)
		c := sample(&other, logits, nil)
		testing.expect_value(t, a, b)
		if a != c {
			diverged += 1
		}
		matched += 1
	}
	testing.expect_value(t, matched, 64)
	testing.expect(t, diverged > 0, "a different seed must produce a different sequence")

	// Resetting to the same params restarts the same stream.
	sampler_reset(&first, params)
	replayed := sample(&first, logits, nil)
	sampler_reset(&second, params)
	testing.expect_value(t, replayed, sample(&second, logits, nil))
}

@(test)
test_sampler_top_k_filters_low_logits :: proc(t: ^testing.T) {
	params := Sampler_Params {
		temp  = 1.0,
		top_k = 2,
		seed  = 7,
	}
	logits := []f32{5.0, 4.0, -10.0, -20.0, -30.0}
	sampler, ready := filled_sampler(t, params, len(logits))
	if !ready {
		return
	}
	defer sampler_destroy(&sampler)

	seen: [5]int
	for _ in 0 ..< 400 {
		token := sample(&sampler, logits, nil)
		if !testing.expectf(t, token == 0 || token == 1, "top-k=2 sampled token %v", token) {
			return
		}
		seen[int(token)] += 1
	}
	testing.expect(t, seen[0] > 0 && seen[1] > 0, "both surviving candidates must be reachable")
	testing.expect_value(t, seen[2] + seen[3] + seen[4], 0)

	// top_k = 1 degenerates to greedy sampling.
	sampler.params.top_k = 1
	for _ in 0 ..< 32 {
		testing.expect_value(t, sample(&sampler, logits, nil), i32(0))
	}
}

@(test)
test_sampler_top_p_truncates_nucleus :: proc(t: ^testing.T) {
	params := Sampler_Params {
		temp  = 1.0,
		top_k = 4,
		top_p = 0.4,
		seed  = 99,
	}
	// Two equal leaders hold half the mass each, so a 0.4 nucleus keeps only the
	// first ordered candidate and can never reach the dead tail.
	logits := []f32{1.0, 1.0, -1.0e9, -1.0e9}
	sampler, ready := filled_sampler(t, params, len(logits))
	if !ready {
		return
	}
	defer sampler_destroy(&sampler)

	for _ in 0 ..< 128 {
		testing.expect_value(t, sample(&sampler, logits, nil), i32(0))
	}

	// A 0.6 nucleus keeps both leaders.
	sampler.params.top_p = 0.6
	seen: [4]int
	for _ in 0 ..< 128 {
		token := sample(&sampler, logits, nil)
		if !testing.expectf(t, token == 0 || token == 1, "0.6 nucleus sampled token %v", token) {
			return
		}
		seen[int(token)] += 1
	}
	testing.expect(t, seen[0] > 0 && seen[1] > 0, "both nucleus candidates must be reachable")
	testing.expect_value(t, seen[2] + seen[3], 0)
}

@(test)
test_sampler_repeat_penalty_moves_both_signs :: proc(t: ^testing.T) {
	params := Sampler_Params {
		temp           = 0,
		repeat_penalty = 2.0,
		repeat_last_n  = 4,
	}
	sampler, ready := filled_sampler(t, params, 8)
	if !ready {
		return
	}
	defer sampler_destroy(&sampler)

	positive := []f32{2.0, 2.2}
	testing.expect_value(t, sample(&sampler, positive, []i32{0}), i32(1))
	testing.expect_value(t, positive[0], f32(1.0))

	negative := []f32{-1.0, -0.5}
	testing.expect_value(t, sample(&sampler, negative, []i32{0}), i32(1))
	testing.expect_value(t, negative[0], f32(-2.0))

	// Only the tail of the history inside the window is penalised.
	windowed := []f32{2.0, 2.2}
	sampler.params.repeat_last_n = 1
	testing.expect_value(t, sample(&sampler, windowed, []i32{0, 1}), i32(0))
	testing.expect_value(t, windowed[0], f32(2.0))
	testing.expect_value(t, windowed[1], f32(1.1))

	// A zero window disables the penalty entirely.
	untouched := []f32{2.0, 3.0}
	sampler.params.repeat_last_n = 0
	testing.expect_value(t, sample(&sampler, untouched, []i32{0}), i32(1))
	testing.expect_value(t, untouched[0], f32(2.0))

	// A negative window covers every supplied token.
	sampler.params.repeat_last_n = -1
	testing.expect_value(t, sample(&sampler, positive, []i32{1}), i32(1))
	testing.expect_value(t, positive[1], f32(1.1))
}

@(test)
test_sampler_repeat_penalty_applies_once_per_token :: proc(t: ^testing.T) {
	sampler, ready := filled_sampler(t, {repeat_penalty = 2, repeat_last_n = -1}, 3)
	if !ready {
		return
	}
	defer sampler_destroy(&sampler)

	history := []i32{0, 1, 0, 1}
	for _ in 0..<2 {
		logits := [3]f32{8, -2, 3}
		testing.expect_value(t, sample(&sampler, logits[:], history), i32(0))
		testing.expect_value(t, logits, [3]f32{4, -4, 3})
	}
}

@(test)
test_sampler_skips_non_finite_logits :: proc(t: ^testing.T) {
	sampler, ready := filled_sampler(t, {top_k = 1, top_p = 0.5}, 4)
	if !ready {
		return
	}
	defer sampler_destroy(&sampler)

	logits := []f32{math.QNAN_F32, math.INF_F32, -math.INF_F32, -1}
	for temp in ([]f32{0, 0.8}) {
		sampler.params.temp = temp
		testing.expect_value(t, sample(&sampler, logits, nil), i32(3))
		testing.expect_value(t, sample(&sampler, logits[:3], nil), i32(-1))
	}
}

@(test)
test_sampler_ignores_out_of_range_history :: proc(t: ^testing.T) {
	params := Sampler_Params {
		temp           = 0,
		repeat_penalty = 4.0,
		repeat_last_n  = 8,
	}
	sampler, ready := filled_sampler(t, params, 4)
	if !ready {
		return
	}
	defer sampler_destroy(&sampler)

	logits := []f32{1.0, 2.0}
	testing.expect_value(t, sample(&sampler, logits, []i32{-1, 99}), i32(1))
	testing.expect_value(t, logits[0], f32(1.0))
	testing.expect_value(t, logits[1], f32(2.0))
}

@(test)
test_cross_entropy_matches_softmax :: proc(t: ^testing.T) {
	uniform := []f32{0, 0, 0, 0}
	expect_close(t, cross_entropy_loss(uniform, 0), math.ln(f64(4)), 1e-12, "uniform loss")
	expect_close(t, cross_entropy_loss(uniform, 3), math.ln(f64(4)), 1e-12, "uniform loss, last target")

	// Large equal logits must not overflow: the max shift keeps the sum at 2.
	large := []f32{1000.0, 1000.0}
	expect_close(t, cross_entropy_loss(large, 1), math.ln(f64(2)), 1e-12, "shifted loss")

	// A confident prediction on the right token costs almost nothing, and on the
	// wrong token costs the gap to the peak.
	confident := []f32{50.0, 0.0}
	expect_close(t, cross_entropy_loss(confident, 0), 0, 1e-12, "confident loss")
	expect_close(t, cross_entropy_loss(confident, 1), 50, 1e-10, "wrong token loss")

	testing.expect_value(t, cross_entropy_loss(nil, 0), math.INF_F64)
	testing.expect_value(t, cross_entropy_loss(uniform, -1), math.INF_F64)
	testing.expect_value(t, cross_entropy_loss(uniform, 4), math.INF_F64)
}

@(test)
test_perplexity_accumulator_is_exp_of_mean_loss :: proc(t: ^testing.T) {
	acc: Perplexity_Acc
	testing.expect_value(t, ppl(&acc), 0)

	add(&acc, math.ln(f64(2)))
	testing.expect_value(t, acc.count, 1)
	expect_close(t, ppl(&acc), 2, 1e-12, "single token perplexity")

	add(&acc, math.ln(f64(8)))
	expect_close(t, ppl(&acc), 4, 1e-12, "two token perplexity")
	expect_close(t, acc.sum_loss, math.ln(f64(16)), 1e-12, "accumulated loss")
}

@(test)
test_perplexity_from_uniform_logits :: proc(t: ^testing.T) {
	// Four equally likely tokens: every prediction costs log 4, so the
	// perplexity of any number of steps is exactly 4.
	logits := []f32{0, 0, 0, 0}
	acc: Perplexity_Acc
	for _ in 0 ..< 10 {
		add(&acc, cross_entropy_loss(logits, 2))
	}
	expect_close(t, ppl(&acc), 4, 1e-12, "uniform perplexity")
}

@(test)
test_sampler_step_allocates_nothing :: proc(t: ^testing.T) {
	sampler, ready := filled_sampler(t, {temp = 0.7, top_k = 8, top_p = 0.9, seed = 5}, 16)
	if !ready {
		return
	}
	defer sampler_destroy(&sampler)

	logits := []f32 {
		0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
		0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6,
	}
	history: [4]i32

	tracking: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracking, context.allocator)
	defer mem.tracking_allocator_destroy(&tracking)

	previous := context.allocator
	context.allocator = mem.tracking_allocator(&tracking)
	defer context.allocator = previous

	for step in 0 ..< 32 {
		token := sample(&sampler, logits, history[:])
		history[step % len(history)] = token
	}
	testing.expect_value(t, len(tracking.allocation_map), 0)
}

// oracle_descending is the reference order for sampled candidates: logit first,
// then the lower token id. It is written without the sampler's comparator so the
// heap selection is checked against an independent rule.
@(private)
oracle_descending :: proc(a, b: Candidate) -> bool {
	if a.logit == b.logit {
		return a.index < b.index
	}
	return a.logit > b.logit
}

// oracle_top_k returns the token ids the top-k filter must keep, in the order a
// full descending sort of every finite candidate produces.
@(private)
oracle_top_k :: proc(logits: []f32, k: int, allocator := context.allocator) -> [dynamic]i32 {
	pool := make([dynamic]Candidate, 0, len(logits), allocator)
	defer delete(pool)
	for logit, index in logits {
		if math.is_nan(logit) || math.is_inf(logit) {
			continue
		}
		append(&pool, Candidate{logit = logit, index = i32(index)})
	}
	slice.sort_by(pool[:], oracle_descending)
	ids := make([dynamic]i32, 0, min(k, len(pool)), allocator)
	for candidate in pool[:min(k, len(pool))] {
		append(&ids, candidate.index)
	}
	return ids
}

@(test)
test_sampler_collect_top_k_matches_full_sort :: proc(t: ^testing.T) {
	logits := []f32 {
		0.5, -3.25, 12.0, 0.5, 7.75, -0.125, 12.0, 3.5,
		-9.0, 1.25, 4.5, 4.5, 11.875, -0.5, 2.0, 6.0,
	}
	for k in ([]int{1, 2, 3, 5, 8, 12, 16, 40}) {
		heap := make([]Candidate, min(k, len(logits)), context.allocator)
		defer delete(heap, context.allocator)
		kept := collect_top_k(logits, heap)
		slice.sort_by(heap[:kept], candidate_descending)

		want := oracle_top_k(logits, k)
		defer delete(want)
		if !testing.expectf(t, kept == len(want), "k=%d: kept %d, want %d", k, kept, len(want)) {
			continue
		}
		for index in 0 ..< kept {
			testing.expectf(
				t,
				heap[index].index == want[index],
				"k=%d: candidate %d is %d, want %d",
				k,
				index,
				heap[index].index,
				want[index],
			)
		}
	}
}

@(test)
test_sampler_top_k_sampling_stays_inside_the_selection :: proc(t: ^testing.T) {
	logits := []f32{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2}
	for k in ([]i32{1, 2, 3, 6, 11, 12, 40}) {
		params := Sampler_Params {
			temp  = 1.0,
			top_k = k,
			top_p = 0.001,
			seed  = 0x5A_5A,
		}
		sampler, ready := filled_sampler(t, params, len(logits))
		if !ready {
			return
		}
		want := oracle_top_k(logits, int(k))
		// A 0.1% nucleus keeps only the best candidate, so the draw reports it.
		testing.expectf(t, sample(&sampler, logits, nil) == want[0], "k=%d: best candidate differs", k)

		sampler.params.top_p = 1
		seen: [12]int
		for _ in 0 ..< 256 {
			token := sample(&sampler, logits, nil)
			testing.expectf(t, token >= 0 && int(token) < len(logits), "k=%d: token %d", k, token)
			seen[int(token)] += 1
		}
		reachable := 0
		for count, index in seen {
			if count > 0 {
				reachable += 1
			}
			inside := false
			for id in want {
				inside = inside || id == i32(index)
			}
			testing.expectf(t, (count > 0) == inside, "k=%d: token %d reachable %v", k, index, inside)
		}
		testing.expectf(t, reachable == len(want), "k=%d: %d reachable, want %d", k, reachable, len(want))
		delete(want)
		sampler_destroy(&sampler)
	}
}

@(test)
test_sampler_top_k_ties_keep_the_lowest_indices :: proc(t: ^testing.T) {
	params := Sampler_Params {
		temp  = 1.0,
		top_k = 3,
		top_p = 0.001,
		seed  = 3,
	}
	logits := []f32{2.0, 2.0, 2.0, 2.0, 2.0}
	sampler, ready := filled_sampler(t, params, len(logits))
	if !ready {
		return
	}
	defer sampler_destroy(&sampler)

	testing.expect_value(t, sample(&sampler, logits, nil), i32(0))

	sampler.params.top_p = 1
	seen: [5]int
	for _ in 0 ..< 300 {
		seen[int(sample(&sampler, logits, nil))] += 1
	}
	testing.expect(t, seen[0] > 0 && seen[1] > 0 && seen[2] > 0, "the three lowest ids must be reachable")
	testing.expect_value(t, seen[3] + seen[4], 0)
}

@(test)
test_sampler_top_k_skips_non_finite_logits :: proc(t: ^testing.T) {
	params := Sampler_Params {
		temp  = 1.0,
		top_k = 2,
		top_p = 0.001,
		seed  = 4,
	}
	logits := []f32{math.QNAN_F32, 1.0, math.INF_F32, 3.0, -math.INF_F32, 2.0}
	sampler, ready := filled_sampler(t, params, len(logits))
	if !ready {
		return
	}
	defer sampler_destroy(&sampler)

	testing.expect_value(t, sample(&sampler, logits, nil), i32(3))
	sampler.params.top_p = 1
	seen: [6]int
	for _ in 0 ..< 256 {
		seen[int(sample(&sampler, logits, nil))] += 1
	}
	testing.expect(t, seen[3] > 0 && seen[5] > 0, "both finite candidates must be reachable")
	testing.expect_value(t, seen[0] + seen[1] + seen[2] + seen[4], 0)

	// Fewer finite logits than k keeps every one of them.
	sparse := []f32{math.QNAN_F32, -1.0, math.INF_F32}
	sampler.params.top_k = 8
	for _ in 0 ..< 32 {
		testing.expect_value(t, sample(&sampler, sparse, nil), i32(1))
	}
}
