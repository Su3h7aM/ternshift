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

@(test)
test_spec_verify_sampled_logits_cached_draft_dists_match_rebuild :: proc(t: ^testing.T) {
	vocab := 96
	draft_stride := 37
	target := make([]f32, 5*vocab)
	defer delete(target)
	draft_logits := make([]f32, 4*draft_stride)
	defer delete(draft_logits)
	ids := make([]i32, draft_stride)
	defer delete(ids)
	for &id, index in ids {
		id = i32(index * 2)
	}
	state: u32 = 0x3141_5926
	for &value in target {
		state = state * 1664525 + 1013904223
		value = (f32(state >> 8) / f32(1 << 24) - 0.5) * 6.0
	}
	for &value in draft_logits {
		state = state * 1664525 + 1013904223
		value = (f32(state >> 8) / f32(1 << 24) - 0.5) * 6.0
	}
	draft_tokens := []i32{10, 20, 30, 40}
	for token, index in draft_tokens {
		target[index*vocab+int(token)] = 4.0
		draft_logits[index*draft_stride+int(token/2)] = 4.5
	}
	history := []i32{3, 5, 3, 88, 1, 10, 20, 41}
	params_list := []Sampler_Params{
		{temp = 0.9, top_k = 40, top_p = 0.95, repeat_penalty = 1.05, repeat_last_n = 64, seed = 71},
		{temp = 0, top_k = 40, top_p = 0.95, repeat_penalty = 1.05, repeat_last_n = 64, seed = 72},
	}
	target_snapshot := make([]f32, len(target))
	defer delete(target_snapshot)
	copy(target_snapshot, target)
	for params, case_index in params_list {
		builder, build_err := sampler_init(params, draft_stride, repeat_vocab_size = vocab)
		if !testing.expectf(t, build_err == nil, "builder init: %v", build_err) {
			return
		}
		flat := make([dynamic]Candidate, 0, 128)
		defer delete(flat)
		offsets := make([]int, len(draft_tokens)+1)
		defer delete(offsets)
		for index in 0 ..< len(draft_tokens) {
			offsets[index] = len(flat)
			row := draft_logits[index*draft_stride:(index+1)*draft_stride]
			dist := build_dist_with_params(
				&builder, params, row, history, draft_tokens[:index], ids,
			)
			for candidate in dist {
				append(&flat, candidate)
			}
		}
		offsets[len(draft_tokens)] = len(flat)
		sampler_destroy(&builder)
		for seed_index in 0 ..< 24 {
			probe := params
			probe.seed = params.seed + u64(seed_index)
			s_plain, plain_err := sampler_init(probe, vocab)
			s_cached, cached_err := sampler_init(probe, vocab)
			draft_plain, draft_err := sampler_init(probe, draft_stride, repeat_vocab_size = vocab)
			if !testing.expect(t, plain_err == nil && cached_err == nil && draft_err == nil) {
				return
			}
			plain := spec_verify_sampled_logits(
				&s_plain, &draft_plain, draft_tokens, target, draft_logits, ids, vocab, history,
			)
			cached := spec_verify_sampled_logits(
				&s_cached, nil, draft_tokens, target, draft_logits, ids, vocab, history,
				flat[:], offsets,
			)
			testing.expectf(
				t,
				plain.accepted_count == cached.accepted_count &&
				plain.bonus_token == cached.bonus_token &&
				plain.committed_len == cached.committed_len &&
				plain.rollback_snapshot_index == cached.rollback_snapshot_index,
				"case %d seed %d: cached %v != plain %v",
				case_index,
				seed_index,
				cached,
				plain,
			)
			sampler_destroy(&draft_plain)
			sampler_destroy(&s_plain)
			sampler_destroy(&s_cached)
		}
	}
	for value, index in target_snapshot {
		testing.expect_value(t, target[index], value)
	}
}

@(test)
test_spec_verify_sampled_stochastic_proposal_parity :: proc(t: ^testing.T) {
	vocab := 64
	params := Sampler_Params{
		temp = 0.9, top_k = 40, top_p = 0.95, repeat_penalty = 1.05, repeat_last_n = 64, seed = 0xD221,
	}
	draft_logits := make([]f32, vocab)
	defer delete(draft_logits)
	target_logits := make([]f32, 2*vocab)
	defer delete(target_logits)
	state: u32 = 0xACE1_2345
	for &value in draft_logits {
		state = state * 1664525 + 1013904223
		value = (f32(state >> 8) / f32(1 << 24) - 0.5) * 5.0
	}
	for &value in target_logits {
		state = state * 1664525 + 1013904223
		value = (f32(state >> 8) / f32(1 << 24) - 0.5) * 5.0
	}
	history := []i32{3, 7, 3, 19, 2, 2, 31}
	q_sampler, q_err := sampler_init(params, vocab)
	target_sampler, t_err := sampler_init(params, vocab)
	draw_sampler, d_err := sampler_init(params, vocab)
	if !testing.expect(t, q_err == nil && t_err == nil && d_err == nil) {
		return
	}
	defer sampler_destroy(&q_sampler)
	defer sampler_destroy(&target_sampler)
	defer sampler_destroy(&draw_sampler)

	q_dist := sampler_build_dist(&q_sampler, draft_logits, history, nil, nil)
	q_copy := make([]Candidate, len(q_dist))
	defer delete(q_copy)
	copy(q_copy, q_dist)
	p_dist := sampler_build_dist(&target_sampler, target_logits[:vocab], history, nil, nil)
	expected := make([]f64, vocab)
	defer delete(expected)
	for candidate in p_dist {
		expected[int(candidate.index)] += candidate.weight
	}

	trials := 15000
	counts := make([]int, vocab)
	defer delete(counts)
	for trial in 0 ..< trials {
		draw_params := params
		draw_params.seed = params.seed + u64(trial) * 2
		sampler_reset(&draw_sampler, draw_params)
		draft_token := sample_from_dist(&draw_sampler, q_copy)
		verify_params := params
		verify_params.seed = params.seed + u64(trial) * 2 + 1
		sampler_reset(&target_sampler, verify_params)
		result := spec_verify_sampled_logits(
			&target_sampler, nil, []i32{draft_token}, target_logits, nil, nil, vocab, history,
		)
		first := draft_token if result.accepted_count > 0 else result.bonus_token
		testing.expectf(t, first >= 0 && int(first) < vocab, "trial %d: bad token %d", trial, first)
		if first >= 0 && int(first) < vocab {
			counts[int(first)] += 1
		}
	}
	spec_test_expect_parity(t, "stochastic proposal parity", counts, expected, trials)
}
