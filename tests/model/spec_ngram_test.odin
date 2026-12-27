package model

import "core:fmt"
import "core:math"
import "core:testing"

// ngram_test_drafter initialises a drafter the test owns. The caller destroys it.
@(private)
ngram_test_drafter :: proc(
	t: ^testing.T,
	max_tokens, max_draft: int,
	allocator := context.allocator,
) -> (
	d: Ngram_Drafter,
	ok: bool,
) {
	ok = ngram_drafter_init(&d, max_tokens, max_draft, allocator)
	testing.expect(t, ok, "ngram_drafter_init failed")
	return
}

// ngram_test_sampler returns a sampler with no vocabulary workspace, which
// suffices for verification because verification only needs the RNG stream.
@(private)
ngram_test_sampler :: proc(t: ^testing.T, seed: u64) -> (Sampler, bool) {
	sampler, err := sampler_init(Sampler_Params{seed = seed}, 0)
	if !testing.expectf(t, err == nil, "sampler_init: %v", err) {
		return {}, false
	}
	return sampler, true
}

@(test)
test_ngram_order1_fallback_and_most_recent_tie :: proc(t: ^testing.T) {
	d, ready := ngram_test_drafter(t, 64, 2)
	if !ready {
		return
	}
	defer ngram_drafter_destroy(&d)

	ngram_drafter_ingest(&d, []i32{7})
	out: [2]i32
	testing.expect_value(t, ngram_drafter_draft(&d, out[:]), 0)

	// Only the order-1 suffix (7) matches: continuations 10 then 20 tie at
	// one vote each, so the most recent (20) wins.
	ngram_drafter_reset(&d)
	ngram_drafter_ingest(&d, []i32{7, 10, 7, 20, 7})
	n := ngram_drafter_draft(&d, out[:])
	testing.expect_value(t, n, 2)
	testing.expect_value(t, out[0], i32(20))
}

@(test)
test_spec_sampled_residual_never_returns_drafted_token_on_reject :: proc(t: ^testing.T) {
	sampler, ready := ngram_test_sampler(t, 14)
	if !ready {
		return
	}
	// Deterministic draft on token 0 over p = [0.5, 0.5]. Acceptance is
	// p(0) = 0.5, and the residual max(0, p - onehot(0)) is all on token 1.
	target := []f32{0.5, 0.5, 0.5, 0.5}
	draft := []i32{0}
	trials := 4000
	accepted := 0
	bad_bonus := 0
	for _ in 0 ..< trials {
		result := spec_verify_sampled(&sampler, draft, nil, target)
		if result.accepted_count == 1 {
			accepted += 1
		} else if result.bonus_token != 1 {
			bad_bonus += 1
		}
	}
	testing.expect_value(t, bad_bonus, 0)
	testing.expect(t, accepted > trials * 45 / 100 && accepted < trials * 55 / 100, fmt.tprintf("accepted %d of %d", accepted, trials))
}

// spec_test_tvd_and_chi2 computes total variation distance and Pearson's
// chi-squared statistic between observed counts and expected probabilities.
@(private)
spec_test_tvd_and_chi2 :: proc(
	counts: []int,
	expected: []f64,
	trials: int,
) -> (
	tvd: f64,
	chi2: f64,
	df: int,
	unsupported: int,
) {
	n := f64(trials)
	l1: f64 = 0
	for count, id in counts {
		p := expected[id]
		if p <= 0 {
			unsupported += count
			continue
		}
		emp := f64(count) / n
		l1 += math.abs(emp - p)
		exp_count := n * p
		diff := f64(count) - exp_count
		chi2 += (diff * diff) / exp_count
		df += 1
	}
	if df > 0 {
		df -= 1
	}
	return 0.5 * l1, chi2, df, unsupported
}

// spec_test_expect_parity checks observed counts match `expected` probabilities
// with zero unsupported tokens, low TVD, and a passing chi-squared test.
@(private)
spec_test_expect_parity :: proc(
	t: ^testing.T,
	label: string,
	counts: []int,
	expected: []f64,
	trials: int,
	max_tvd := 0.015,
) {
	tvd, chi2, df, unsupported := spec_test_tvd_and_chi2(counts, expected, trials)
	testing.expectf(t, unsupported == 0, "%s: emitted %d unsupported tokens", label, unsupported)
	testing.expectf(t, tvd < max_tvd, "%s: TVD %.5f >= %.5f", label, tvd, max_tvd)
	if df > 0 {
		limit := f64(df) + 5.0 * math.sqrt(2.0 * f64(df))
		testing.expectf(t, chi2 < limit, "%s: chi2 %.2f >= %.2f (df=%d)", label, chi2, limit, df)
	}
}

// spec_test_exact_probs_via_build_dist extracts a dense probability vector from
// `sampler_build_dist` using `params`.
@(private)
spec_test_exact_probs_via_build_dist :: proc(
	sampler: ^Sampler,
	logits: []f32,
	history: []i32,
	extra_prefix: []i32,
	vocab_size: int,
	allocator := context.allocator,
) -> []f64 {
	probs := make([]f64, vocab_size, allocator)
	dist := sampler_build_dist(sampler, logits, history, extra_prefix, nil)
	for c in dist {
		probs[int(c.index)] += c.weight
	}
	return probs
}

@(test)
test_sampler_build_dist_matches_sample_and_keeps_logits_readonly :: proc(t: ^testing.T) {
	params_list := []Sampler_Params{
		{temp = 0.0, top_k = 5, top_p = 0.9, repeat_penalty = 1.3, repeat_last_n = 4, seed = 101},
		{temp = -0.5, top_k = 3, top_p = 0.5, repeat_penalty = 1.0, repeat_last_n = 4, seed = 102},
		{temp = math.QNAN_F32, top_k = 3, top_p = 0.5, repeat_penalty = 1.2, repeat_last_n = -1, seed = 103},
		{temp = math.INF_F32, top_k = 3, top_p = 0.5, repeat_penalty = 1.2, repeat_last_n = 2, seed = 104},
		{temp = 0.8, top_k = 5, top_p = 0.9, repeat_penalty = 1.3, repeat_last_n = 4, seed = 105},
		{temp = 0.9, top_k = 0, top_p = 0.85, repeat_penalty = 1.5, repeat_last_n = -1, seed = 106},
		{temp = 1.0, top_k = 4, top_p = 1.0, repeat_penalty = 1.4, repeat_last_n = 0, seed = 107},
	}
	base_logits := []f32{1.8, -0.7, 2.1, 2.1, math.QNAN_F32, 1.4, 0.2, -1.5, 1.9, math.INF_F32}
	history := []i32{8, 2, 1, 7}
	extra := []i32{3, 2}
	combined := []i32{8, 2, 1, 7, 3, 2}
	vocab := len(base_logits)

	for params, case_idx in params_list {
		s_dist, ok1 := filled_sampler(t, params, vocab)
		s_sample, ok2 := filled_sampler(t, params, vocab)
		if !ok1 || !ok2 {
			return
		}
		logits_copy := make([]f32, vocab)
		copy(logits_copy, base_logits)

		dist := sampler_build_dist(&s_dist, logits_copy, history, extra, nil)
		// Input logits must remain untouched.
		for v, i in base_logits {
			if math.is_nan(v) {
				testing.expectf(t, math.is_nan(logits_copy[i]), "case %d: NaN logit mutated", case_idx)
			} else {
				testing.expectf(t, logits_copy[i] == v, "case %d: logit[%d] mutated", case_idx, i)
			}
		}

		// Sum of probabilities must equal 1.0.
		sum: f64 = 0
		for c in dist {
			testing.expect(t, c.weight >= 0, "negative probability")
			sum += c.weight
		}
		testing.expectf(t, math.abs(sum - 1.0) < 1e-12, "case %d: prob sum %.15f", case_idx, sum)

		// Compare empirical draws of `model.sample` (with mutated copy +
		// concatenated history) against `sampler_build_dist`.
		expected := make([]f64, vocab)
		for c in dist {
			expected[int(c.index)] += c.weight
		}
		counts := make([]int, vocab)
		trials := 20000
		if params.temp <= 0 || math.is_nan(params.temp) || math.is_inf(params.temp) {
			trials = 64
		}
		for _ in 0 ..< trials {
			copy(logits_copy, base_logits)
			tok := sample(&s_sample, logits_copy, combined)
			testing.expectf(t, tok >= 0 && int(tok) < vocab, "case %d: bad token %d", case_idx, tok)
			counts[int(tok)] += 1
		}
		if trials == 64 {
			testing.expectf(
				t,
				counts[int(dist[0].index)] == trials,
				"case %d: greedy mismatch (dist=%d)",
				case_idx,
				dist[0].index,
			)
		} else {
			spec_test_expect_parity(t, fmt.tprintf("build_dist case %d", case_idx), counts, expected, trials)
		}

		// Ensure repeat_bits were fully cleared.
		for word in s_dist.repeat_bits {
			testing.expectf(t, word == 0, "case %d: repeat_bits not cleared", case_idx)
		}

		delete(logits_copy)
		delete(expected)
		delete(counts)
		sampler_destroy(&s_dist)
		sampler_destroy(&s_sample)
	}
}

@(test)
test_spec_sampled_logits_deterministic_draft_parity :: proc(t: ^testing.T) {
	vocab := 10
	params := Sampler_Params{temp = 0.8, top_k = 5, top_p = 0.9, repeat_penalty = 1.0, seed = 0xD101}
	target_logits := []f32{
		// Row 0
		1.2, 0.4, 2.3, 1.9, -0.5, 0.9, 1.7, 0.1, 2.0, -1.0,
		// Row 1
		0.3, 2.1, 0.8, 1.5, 1.9, -0.4, 0.2, 1.3, 0.7, 0.0,
		// Row 2 (bonus)
		1.0, 1.1, 1.2, 1.3, 1.4, 0.5, 0.6, 0.7, 0.8, 0.9,
	}
	target_snapshot := make([]f32, len(target_logits))
	defer delete(target_snapshot)
	copy(target_snapshot, target_logits)

	sampler, ok := filled_sampler(t, params, vocab)
	if !ok {
		return
	}
	defer sampler_destroy(&sampler)

	ref_sampler, ref_ok := filled_sampler(t, params, vocab)
	if !ref_ok {
		return
	}
	defer sampler_destroy(&ref_sampler)

	// Reference distribution from plain model.sample.
	trials := 30000
	ref_counts := make([]int, vocab)
	defer delete(ref_counts)
	row0_copy := make([]f32, vocab)
	defer delete(row0_copy)
	for _ in 0 ..< trials {
		copy(row0_copy, target_logits[:vocab])
		tok := sample(&ref_sampler, row0_copy, nil)
		ref_counts[int(tok)] += 1
	}

	expected_p0 := spec_test_exact_probs_via_build_dist(&sampler, target_logits[:vocab], nil, nil, vocab)
	defer delete(expected_p0)
	spec_test_expect_parity(t, "plain model.sample vs p0", ref_counts, expected_p0, trials)

	drafts := []i32{2, 1}
	spec_counts := make([]int, vocab)
	defer delete(spec_counts)
	for _ in 0 ..< trials {
		res := spec_verify_sampled_logits(&sampler, nil, drafts, target_logits, nil, nil, vocab, nil)
		first_emitted := res.bonus_token if res.accepted_count == 0 else drafts[0]
		spec_counts[int(first_emitted)] += 1
	}
	spec_test_expect_parity(t, "deterministic draft parity", spec_counts, expected_p0, trials)

	// Verify logits were not mutated.
	for v, i in target_snapshot {
		testing.expect_value(t, target_logits[i], v)
	}
}
