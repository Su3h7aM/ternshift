package model

import "core:math"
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
