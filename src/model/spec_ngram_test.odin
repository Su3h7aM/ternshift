package model

import "core:fmt"
import "core:math"
import "core:mem"
import "core:testing"
import "core:time"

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

// ngram_test_next advances a 64-bit LCG and returns 31 well-mixed bits.
@(private)
ngram_test_next :: proc(state: ^u64) -> u64 {
	state^ = state^ * 6364136223846793005 + 1442695040888963407
	return state^ >> 33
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

// run_greedy_stream plays speculative greedy decoding over `stream`. The
// first `prompt_len` tokens are the prompt. The target is the stream itself,
// which is what a perfectly accurate greedy model would emit. Every committed
// token is appended to the drafter, and the stats are returned.
@(private)
run_greedy_stream :: proc(d: ^Ngram_Drafter, stream: []i32, prompt_len: int) -> Spec_Stats {
	stats: Spec_Stats
	ngram_drafter_ingest(d, stream[:prompt_len])
	draft_buf: [8]i32
	pos := prompt_len
	for pos < len(stream) {
		want := max(0, min(d.max_draft, len(stream) - pos - 1))
		drafted := ngram_drafter_draft(d, draft_buf[:want])
		result := spec_verify_greedy(draft_buf[:drafted], stream[pos:pos + drafted + 1])
		spec_stats_record(&stats, drafted, result)
		ngram_drafter_ingest(d, stream[pos:pos + result.committed_len])
		pos += result.committed_len
	}
	return stats
}

@(test)
test_ngram_repetitive_stream_has_high_acceptance :: proc(t: ^testing.T) {
	pattern := []i32{5, 9, 2, 7, 11, 3, 8}
	stream := make([]i32, 2048)
	defer delete(stream)
	for i in 0 ..< len(stream) {
		stream[i] = pattern[i % len(pattern)]
	}

	d, ready := ngram_test_drafter(t, 4096, 4)
	if !ready {
		return
	}
	defer ngram_drafter_destroy(&d)

	stats := run_greedy_stream(&d, stream, 64)
	testing.expect(t, stats.acceptance_rate > 0.9, fmt.tprintf("acceptance %v", stats.acceptance_rate))
	testing.expect(t, stats.avg_tokens_per_step > 2, fmt.tprintf("tokens/step %v", stats.avg_tokens_per_step))
	testing.expect_value(t, stats.committed, len(stream) - 64)
}

@(test)
test_ngram_repetitive_stream_survives_ring_wrap :: proc(t: ^testing.T) {
	// A window of 64 tokens over 1000 tokens wraps many times and forces the
	// index rebuild path, so stale entries must never produce a bad draft.
	pattern := []i32{4, 1, 6, 1, 9}
	stream := make([]i32, 1000)
	defer delete(stream)
	for i in 0 ..< len(stream) {
		stream[i] = pattern[i % len(pattern)]
	}

	d, ready := ngram_test_drafter(t, 64, 4)
	if !ready {
		return
	}
	defer ngram_drafter_destroy(&d)

	stats := run_greedy_stream(&d, stream, 8)
	testing.expect(t, stats.acceptance_rate > 0.9, fmt.tprintf("acceptance %v", stats.acceptance_rate))
	testing.expect(t, d.used_slots <= d.slot_limit, "index exceeded its load limit")
}

@(test)
test_ngram_random_stream_falls_back_to_m1 :: proc(t: ^testing.T) {
	state: u64 = 0xC0FF_EE01
	stream := make([]i32, 2048)
	defer delete(stream)
	for i in 0 ..< len(stream) {
		stream[i] = i32(ngram_test_next(&state) % 50000)
	}

	d, ready := ngram_test_drafter(t, 4096, 4)
	if !ready {
		return
	}
	defer ngram_drafter_destroy(&d)

	stats := run_greedy_stream(&d, stream, 64)
	// Order-1 suffixes recur by birthday chance, so drafts may be proposed,
	// but a random target accepts none of them: every step commits one token.
	testing.expect_value(t, stats.accepted, 0)
	testing.expect_value(t, stats.steps, len(stream) - 64)
	testing.expect_value(t, stats.avg_tokens_per_step, 1.0)
}

@(test)
test_ngram_reset_forgets_history :: proc(t: ^testing.T) {
	d, ready := ngram_test_drafter(t, 64, 4)
	if !ready {
		return
	}
	defer ngram_drafter_destroy(&d)

	ngram_drafter_ingest(&d, []i32{1, 2, 3, 4, 1, 2, 3, 4})
	out: [4]i32
	testing.expect(t, ngram_drafter_draft(&d, out[:]) > 0, "expected a draft before reset")

	ngram_drafter_reset(&d)
	testing.expect_value(t, ngram_drafter_draft(&d, out[:]), 0)
}

@(test)
test_ngram_draft_prefers_longest_suffix_and_most_recent_match :: proc(t: ^testing.T) {
	d, ready := ngram_test_drafter(t, 64, 4)
	if !ready {
		return
	}
	defer ngram_drafter_destroy(&d)

	// The order-2 suffix (7, 8) occurs twice, but the order-4 suffix
	// (1, 2, 7, 8) occurs only once, followed by 90. Longest wins.
	ngram_drafter_ingest(&d, []i32{1, 2, 7, 8, 90, 91, 92, 93})
	ngram_drafter_ingest(&d, []i32{5, 6, 7, 8, 40, 41, 42, 43})
	ngram_drafter_ingest(&d, []i32{1, 2, 7, 8})

	out: [4]i32
	n := ngram_drafter_draft(&d, out[:])
	testing.expect_value(t, n, 4)
	testing.expect_value(t, out[0], i32(90))
	testing.expect_value(t, out[1], i32(91))

	// With only the order-2 suffix (6, 7) available, its single earlier
	// occurrence supplies the draft.
	ngram_drafter_reset(&d)
	ngram_drafter_ingest(&d, []i32{6, 7, 10, 11, 12, 13, 6, 7})
	n = ngram_drafter_draft(&d, out[:])
	testing.expect_value(t, n, 4)
	testing.expect_value(t, out[0], i32(10))
	testing.expect_value(t, out[3], i32(13))

	// The order-3 suffix (9, 3, 4) occurs twice before the suffix itself. The
	// most recent earlier occurrence, followed by 60, 61, must win over 50, 51.
	ngram_drafter_reset(&d)
	ngram_drafter_ingest(&d, []i32{9, 3, 4, 50, 51, 9, 3, 4, 60, 61, 9, 3, 4})
	n = ngram_drafter_draft(&d, out[:2])
	testing.expect_value(t, n, 2)
	testing.expect_value(t, out[0], i32(60))
	testing.expect_value(t, out[1], i32(61))
}

@(test)
test_ngram_order8_beats_shorter_suffixes :: proc(t: ^testing.T) {
	d, ready := ngram_test_drafter(t, 128, 4)
	if !ready {
		return
	}
	defer ngram_drafter_destroy(&d)

	// The order-8 suffix (1..8) occurred once, followed by 90. Its order-2
	// and order-1 suffixes recur more recently with other continuations.
	// Longest match must win.
	ngram_drafter_ingest(&d, []i32{1, 2, 3, 4, 5, 6, 7, 8, 90, 91, 92, 93})
	ngram_drafter_ingest(&d, []i32{7, 8, 40, 41})
	ngram_drafter_ingest(&d, []i32{8, 50})
	ngram_drafter_ingest(&d, []i32{1, 2, 3, 4, 5, 6, 7, 8})
	out: [4]i32
	n := ngram_drafter_draft(&d, out[:])
	testing.expect_value(t, n, 4)
	testing.expect_value(t, out[0], i32(90))
	testing.expect_value(t, out[1], i32(91))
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
test_ngram_most_frequent_continuation_wins_over_most_recent :: proc(t: ^testing.T) {
	d, ready := ngram_test_drafter(t, 128, 2)
	if !ready {
		return
	}
	defer ngram_drafter_destroy(&d)

	// Order-2 suffix (3, 4) was followed by 50, then 50, then (most recently)
	// 60. Preceding tokens differ so no order-3+ suffix matches. Frequency
	// (50 twice) beats recency (60).
	ngram_drafter_ingest(&d, []i32{1, 3, 4, 50, 2, 3, 4, 50, 8, 3, 4, 60, 9, 3, 4})
	out: [2]i32
	n := ngram_drafter_draft(&d, out[:])
	testing.expect_value(t, n, 2)
	testing.expect_value(t, out[0], i32(50))
	// The winning occurrence is the second 50, followed by separator 8.
	testing.expect_value(t, out[1], i32(8))
}

@(test)
test_ngram_generated_tail_is_indexed :: proc(t: ^testing.T) {
	d, ready := ngram_test_drafter(t, 128, 4)
	if !ready {
		return
	}
	defer ngram_drafter_destroy(&d)

	// Prompt knows (7, 8) -> 20. The committed generation then produces
	// (7, 8) -> 30 and a wholly new (40, 41) -> 99. Both generated
	// continuations must be draftable.
	ngram_drafter_ingest(&d, []i32{1, 2, 7, 8, 20, 21})
	ngram_drafter_ingest(&d, []i32{1, 2, 7, 8, 30, 31})
	ngram_drafter_ingest(&d, []i32{40, 41, 99, 100})
	out: [4]i32
	ngram_drafter_ingest(&d, []i32{1, 2, 7, 8})
	n := ngram_drafter_draft(&d, out[:])
	testing.expect_value(t, n, 4)
	testing.expect_value(t, out[0], i32(30))

	ngram_drafter_ingest(&d, []i32{40, 41})
	n = ngram_drafter_draft(&d, out[:])
	testing.expect_value(t, n, 4)
	testing.expect_value(t, out[0], i32(99))
}

@(test)
test_ngram_index_stays_bounded_over_long_stream :: proc(t: ^testing.T) {
	d, ready := ngram_test_drafter(t, 64, 4)
	if !ready {
		return
	}
	defer ngram_drafter_destroy(&d)

	history_len := len(d.history)
	slots_len := len(d.slots)
	links_len := len(d.links)
	state: u64 = 0xB04D
	for _ in 0 ..< 10000 {
		token := i32(ngram_test_next(&state) % 16)
		ngram_drafter_ingest(&d, []i32{token})
	}
	testing.expect_value(t, len(d.history), history_len)
	testing.expect_value(t, len(d.slots), slots_len)
	testing.expect_value(t, len(d.links), links_len)
	testing.expect_value(t, d.total, 10000)
	testing.expect(t, d.used_slots <= d.slot_limit, "index exceeded its load limit")
	out: [4]i32
	ngram_drafter_draft(&d, out[:])
}

@(test)
test_ngram_min_window_drafts_order8 :: proc(t: ^testing.T) {
	d, ready := ngram_test_drafter(t, NGRAM_MIN_WINDOW, 2)
	if !ready {
		return
	}
	defer ngram_drafter_destroy(&d)

	ngram_drafter_ingest(&d, []i32{1, 2, 3, 4, 5, 6, 7, 8})
	out: [2]i32
	// No earlier occurrence of any suffix yet.
	testing.expect_value(t, ngram_drafter_draft(&d, out[:]), 0)
}

@(test)
test_ngram_draft_respects_output_and_max_draft :: proc(t: ^testing.T) {
	d, ready := ngram_test_drafter(t, 64, 3)
	if !ready {
		return
	}
	defer ngram_drafter_destroy(&d)

	ngram_drafter_ingest(&d, []i32{1, 2, 3, 4, 5, 6, 1, 2})
	out: [8]i32
	testing.expect_value(t, ngram_drafter_draft(&d, out[:]), 3)
	testing.expect_value(t, ngram_drafter_draft(&d, out[:1]), 1)
	testing.expect_value(t, ngram_drafter_draft(&d, out[:0]), 0)
}

@(test)
test_ngram_init_rejects_bad_sizes :: proc(t: ^testing.T) {
	d: Ngram_Drafter
	testing.expect(t, !ngram_drafter_init(&d, NGRAM_MIN_WINDOW - 1, 4), "window below minimum accepted")
	testing.expect(t, !ngram_drafter_init(&d, 64, 0), "zero draft length accepted")
	testing.expect(t, ngram_drafter_init(&d, NGRAM_MIN_WINDOW, 1), "minimal drafter rejected")
	ngram_drafter_destroy(&d)
	ngram_drafter_destroy(&d)
	testing.expect_value(t, len(d.history), 0)
}

@(test)
test_spec_greedy_accepts_all_drafts_and_takes_bonus :: proc(t: ^testing.T) {
	draft := []i32{1, 2, 3}
	target := []i32{1, 2, 3, 4}
	result := spec_verify_greedy(draft, target)
	testing.expect_value(t, result.accepted_count, 3)
	testing.expect_value(t, result.bonus_token, i32(4))
	testing.expect_value(t, result.committed_len, 4)
	testing.expect_value(t, result.rollback_snapshot_index, 3)
}

@(test)
test_spec_greedy_rejects_at_every_index :: proc(t: ^testing.T) {
	draft := []i32{10, 20, 30, 40}
	for reject in 0 ..< len(draft) {
		target := []i32{10, 20, 30, 40, 99}
		target[reject] = draft[reject] + 100
		// Positions past the first mismatch must not influence the result.
		if reject + 1 < len(draft) {
			target[reject + 1] = draft[reject + 1]
		}
		result := spec_verify_greedy(draft, target)
		testing.expectf(t, result.accepted_count == reject, "reject %d: accepted %d", reject, result.accepted_count)
		testing.expectf(t, result.bonus_token == target[reject], "reject %d: bonus %d", reject, result.bonus_token)
		testing.expectf(t, result.committed_len == reject + 1, "reject %d: committed %d", reject, result.committed_len)
		testing.expectf(t, result.rollback_snapshot_index == reject, "reject %d: snapshot %d", reject, result.rollback_snapshot_index)
	}
}

@(test)
test_spec_greedy_rejects_at_zero_and_handles_no_draft :: proc(t: ^testing.T) {
	result := spec_verify_greedy([]i32{7, 8}, []i32{1, 8, 3})
	testing.expect_value(t, result.accepted_count, 0)
	testing.expect_value(t, result.bonus_token, i32(1))
	testing.expect_value(t, result.committed_len, 1)
	testing.expect_value(t, result.rollback_snapshot_index, 0)

	// With no drafts the step is an ordinary greedy step (M=1).
	none := spec_verify_greedy(nil, []i32{9})
	testing.expect_value(t, none.accepted_count, 0)
	testing.expect_value(t, none.bonus_token, i32(9))
	testing.expect_value(t, none.committed_len, 1)
}

@(test)
test_spec_stats_track_acceptance :: proc(t: ^testing.T) {
	stats: Spec_Stats
	spec_stats_record(&stats, 4, spec_verify_greedy([]i32{1, 2, 3, 4}, []i32{1, 2, 9, 9, 9}))
	spec_stats_record(&stats, 0, spec_verify_greedy(nil, []i32{5}))
	testing.expect_value(t, stats.steps, 2)
	testing.expect_value(t, stats.drafted, 4)
	testing.expect_value(t, stats.accepted, 2)
	testing.expect_value(t, stats.committed, 4)
	testing.expect_value(t, stats.acceptance_rate, 0.5)
	testing.expect_value(t, stats.avg_tokens_per_step, 2.0)
}

@(test)
test_spec_sampled_identical_distributions_accept_everything :: proc(t: ^testing.T) {
	sampler, ready := ngram_test_sampler(t, 11)
	if !ready {
		return
	}
	// Four vocabulary rows: three draft rows and the bonus row.
	probs := []f32{
		0.1, 0.2, 0.3, 0.4,
		0.4, 0.3, 0.2, 0.1,
		0.25, 0.25, 0.25, 0.25,
		0.7, 0.1, 0.1, 0.1,
	}
	draft := []i32{3, 0, 1}
	for _ in 0 ..< 200 {
		result := spec_verify_sampled(&sampler, draft, probs[:12], probs)
		testing.expect_value(t, result.accepted_count, 3)
		testing.expect_value(t, result.committed_len, 4)
	}
}

@(test)
test_spec_sampled_zero_target_mass_rejects_at_zero :: proc(t: ^testing.T) {
	sampler, ready := ngram_test_sampler(t, 12)
	if !ready {
		return
	}
	// The target gives the drafted token no mass, so it is always rejected.
	// The one-hot residual then leaves only token 1.
	target := []f32{0, 1, 0, 0, 0.25, 0.25, 0.25, 0.25}
	for _ in 0 ..< 100 {
		result := spec_verify_sampled(&sampler, []i32{0}, nil, target)
		testing.expect_value(t, result.accepted_count, 0)
		testing.expect_value(t, result.bonus_token, i32(1))
		testing.expect_value(t, result.rollback_snapshot_index, 0)
	}
}

@(test)
test_spec_sampled_unnormalised_target_matches_normalised :: proc(t: ^testing.T) {
	first, first_ready := ngram_test_sampler(t, 21)
	second, second_ready := ngram_test_sampler(t, 21)
	if !first_ready || !second_ready {
		return
	}
	draft := []i32{0}
	normalised := []f32{0.5, 0.25, 0.25, 0.25, 0.25, 0.5}
	scaled := []f32{4, 2, 2, 2, 2, 4}
	for _ in 0 ..< 256 {
		a := spec_verify_sampled(&first, draft, nil, normalised)
		b := spec_verify_sampled(&second, draft, nil, scaled)
		testing.expect_value(t, b, a)
	}
}

@(test)
test_spec_sampled_one_hot_target_accepts_draft_and_bonus :: proc(t: ^testing.T) {
	sampler, ready := ngram_test_sampler(t, 13)
	if !ready {
		return
	}
	target := []f32{
		0, 1, 0, 0,
		0, 0, 1, 0,
		0, 0, 0, 1,
	}
	result := spec_verify_sampled(&sampler, []i32{1, 2}, nil, target)
	testing.expect_value(t, result.accepted_count, 2)
	testing.expect_value(t, result.bonus_token, i32(3))
	testing.expect_value(t, result.committed_len, 3)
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

@(test)
test_spec_sampled_explicit_proposal_residual_distribution :: proc(t: ^testing.T) {
	sampler, ready := ngram_test_sampler(t, 15)
	if !ready {
		return
	}
	// p = [0.2, 0.3, 0.5], q = [0.6, 0.2, 0.2], drafted token 0.
	// Acceptance is min(1, 0.2 / 0.6) = 1/3. The residual is
	// [0, 0.1, 0.3], so on rejection token 2 should appear with 0.75.
	target := []f32{0.2, 0.3, 0.5, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0}
	proposal := []f32{0.6, 0.2, 0.2}
	draft := []i32{0}
	trials := 30000
	accepted := 0
	rejected := 0
	bonus_two := 0
	bonus_zero := 0
	for _ in 0 ..< trials {
		result := spec_verify_sampled(&sampler, draft, proposal, target)
		if result.accepted_count == 1 {
			accepted += 1
			continue
		}
		rejected += 1
		if result.bonus_token == 2 {
			bonus_two += 1
		}
		if result.bonus_token == 0 {
			bonus_zero += 1
		}
	}
	testing.expect_value(t, bonus_zero, 0)
	accept_rate := f64(accepted) / f64(trials)
	testing.expectf(t, abs(accept_rate - 1.0 / 3.0) < 0.02, "accept rate %v", accept_rate)
	reject_share := f64(bonus_two) / f64(rejected)
	testing.expectf(t, abs(reject_share - 0.75) < 0.02, "residual share of token 2 %v", reject_share)
}

@(test)
test_spec_sampled_is_deterministic_for_a_seed :: proc(t: ^testing.T) {
	// Three rows over a vocabulary of three: two draft rows and a bonus row.
	target := []f32{0.3, 0.3, 0.4, 0.5, 0.2, 0.3, 0.3, 0.2, 0.5}
	proposal := []f32{0.5, 0.25, 0.25, 0.1, 0.4, 0.5}
	draft := []i32{0, 1}

	first, first_ready := ngram_test_sampler(t, 0x5EED)
	if !first_ready {
		return
	}
	second, second_ready := ngram_test_sampler(t, 0x5EED)
	if !second_ready {
		return
	}
	for _ in 0 ..< 64 {
		a := spec_verify_sampled(&first, draft, proposal, target)
		b := spec_verify_sampled(&second, draft, proposal, target)
		testing.expect_value(t, a, b)
	}
}

@(test)
test_ngram_steps_do_not_allocate :: proc(t: ^testing.T) {
	tracking: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracking, context.allocator)
	defer mem.tracking_allocator_destroy(&tracking)

	// The drafter draws its storage from the tracker, and this test then
	// checks that no ingest, draft, verify or stats call adds to the count.
	d, ready := ngram_test_drafter(t, 256, 4, mem.tracking_allocator(&tracking))
	if !ready {
		return
	}
	defer ngram_drafter_destroy(&d)

	sampler, sampler_ready := ngram_test_sampler(t, 17)
	if !sampler_ready {
		return
	}
	// One drafted token over a vocabulary of three: two rows.
	target_probs := []f32{0.2, 0.3, 0.5, 0.6, 0.2, 0.2}
	draft_probs := []f32{0.4, 0.4, 0.2}
	sampled_draft := []i32{1}
	state: u64 = 0xA11_0C
	history := make([]i32, 512)
	defer delete(history)
	for i in 0 ..< len(history) {
		history[i] = i32(ngram_test_next(&state) % 16)
	}

	before := tracking.total_allocation_count
	stats: Spec_Stats
	out: [4]i32
	for step in 0 ..< len(history) - 8 {
		ngram_drafter_ingest(&d, history[step:step + 1])
		drafted := ngram_drafter_draft(&d, out[:])
		result := spec_verify_greedy(out[:drafted], history[step:step + drafted + 1])
		spec_stats_record(&stats, drafted, result)
		_ = spec_verify_sampled(&sampler, sampled_draft, draft_probs, target_probs)
	}
	testing.expect_value(t, tracking.total_allocation_count, before)
}

@(test)
test_ngram_draft_latency_on_4096_context :: proc(t: ^testing.T) {
	// A 16-token alphabet keeps order-2 and order-3 suffixes recurring, so
	// most calls take the match path rather than the empty fallback.
	state: u64 = 0x4096
	context_tokens := make([]i32, 4096)
	defer delete(context_tokens)
	for i in 0 ..< len(context_tokens) {
		context_tokens[i] = i32(ngram_test_next(&state) % 16)
	}

	d, ready := ngram_test_drafter(t, 4096, 4)
	if !ready {
		return
	}
	defer ngram_drafter_destroy(&d)
	ngram_drafter_ingest(&d, context_tokens)

	iterations := 20000
	out: [4]i32
	matched := 0
	start := time.tick_now()
	for _ in 0 ..< iterations {
		matched += ngram_drafter_draft(&d, out[:])
	}
	elapsed := time.tick_since(start)
	per_draft_us := f64(time.duration_nanoseconds(elapsed)) / f64(iterations) / 1000

	fmt.printfln("ngram draft: %.3f us/draft over %d calls on a 4096-token context (%d drafted tokens)", per_draft_us, iterations, matched)
	testing.expect(t, matched > 0, "latency test must exercise the match path")
	testing.expectf(t, per_draft_us < 20, "draft took %.3f us, budget is 20 us", per_draft_us)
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
test_spec_sampled_logits_mismatched_draft_parity :: proc(t: ^testing.T) {
	vocab := 10
	params := Sampler_Params{temp = 0.7, top_k = 6, top_p = 0.85, repeat_penalty = 1.0, seed = 0xD202}
	target_logits := []f32{
		// Row 0
		2.2, 1.8, 0.5, 1.9, 1.5, 0.2, 1.7, -0.8, 1.1, 0.3,
		// Row 1
		0.4, 2.0, 1.3, 0.9, 1.8, 1.2, -0.5, 0.7, 1.4, 0.6,
		// Row 2 (bonus)
		1.5, 0.8, 1.2, 1.9, 0.4, 1.1, 0.9, 1.3, 0.2, 0.7,
	}
	draft_logits := []f32{
		// Row 0 (deliberately different from target!)
		0.6, 1.9, 2.1, 0.4, 1.7, 1.3, -0.2, 1.4, 0.8, 0.1,
		// Row 1
		1.6, 0.3, 1.9, 1.5, 0.5, 0.9, 1.4, 0.2, 1.1, 0.8,
	}
	target_snapshot := make([]f32, len(target_logits))
	draft_snapshot := make([]f32, len(draft_logits))
	defer delete(target_snapshot)
	defer delete(draft_snapshot)
	copy(target_snapshot, target_logits)
	copy(draft_snapshot, draft_logits)

	sampler, ok1 := filled_sampler(t, params, vocab)
	draft_sampler, ok2 := filled_sampler(t, params, vocab)
	drafter_rng, ok3 := filled_sampler(t, {temp = params.temp, top_k = params.top_k, top_p = params.top_p, seed = 0x9999}, vocab)
	if !ok1 || !ok2 || !ok3 {
		return
	}
	defer sampler_destroy(&sampler)
	defer sampler_destroy(&draft_sampler)
	defer sampler_destroy(&drafter_rng)

	expected_p0 := spec_test_exact_probs_via_build_dist(&sampler, target_logits[:vocab], nil, nil, vocab)
	defer delete(expected_p0)

	trials := 30000
	counts := make([]int, vocab)
	defer delete(counts)
	d_row := make([]f32, vocab)
	defer delete(d_row)
	draft_buf: [2]i32
	for _ in 0 ..< trials {
		// Drafter samples each draft token from q_i under the same Sampler_Params.
		for i in 0 ..< 2 {
			copy(d_row, draft_logits[i * vocab:(i + 1) * vocab])
			draft_buf[i] = sample(&drafter_rng, d_row, nil)
		}
		res := spec_verify_sampled_logits(
			&sampler,
			&draft_sampler,
			draft_buf[:],
			target_logits,
			draft_logits,
			nil,
			vocab,
			nil,
		)
		first_emitted := res.bonus_token if res.accepted_count == 0 else draft_buf[0]
		counts[int(first_emitted)] += 1
	}
	spec_test_expect_parity(t, "mismatched draft parity", counts, expected_p0, trials)

	for v, i in target_snapshot {
		testing.expect_value(t, target_logits[i], v)
	}
	for v, i in draft_snapshot {
		testing.expect_value(t, draft_logits[i], v)
	}
}

@(test)
test_spec_sampled_logits_shortlist_draft_vocab_ids_parity :: proc(t: ^testing.T) {
	vocab := 12
	shortlist := []i32{1, 3, 5, 7, 10, 11}
	params := Sampler_Params{temp = 0.85, top_k = 5, top_p = 0.9, repeat_penalty = 1.25, repeat_last_n = 4, seed = 0xD303}
	history := []i32{3, 10, 2}

	// Target puts substantial mass on tokens 0, 2, 4 which are NOT in the shortlist
	// (so q(x) = 0 there) as well as tokens 1, 3, 5, 7, 10, 11 inside the shortlist.
	target_logits := []f32{
		// Row 0
		2.1, 1.8, 2.0, 2.2, 1.9, 0.3, -1.0, 1.6, -2.0, -2.0, 1.7, 0.1,
		// Row 1 (bonus)
		1.0, 1.2, 1.4, 1.6, 1.8, 0.2, 0.4, 0.6, 0.8, 0.1, 0.3, 0.5,
	}
	// Shortlist logits align with `shortlist` = [1, 3, 5, 7, 10, 11].
	draft_logits := []f32{1.9, 2.4, 0.5, 1.4, 2.1, 0.8}

	sampler, ok1 := filled_sampler(t, params, vocab)
	// Size draft_sampler strictly to len(shortlist) to also exercise the
	// repeat_bits out-of-range fallback for full token ids >= len(shortlist).
	draft_sampler, ok2 := filled_sampler(t, params, len(shortlist))
	drafter_rng, ok3 := filled_sampler(t, params, len(shortlist))
	if !ok1 || !ok2 || !ok3 {
		return
	}
	defer sampler_destroy(&sampler)
	defer sampler_destroy(&draft_sampler)
	defer sampler_destroy(&drafter_rng)

	expected_p0 := spec_test_exact_probs_via_build_dist(&sampler, target_logits[:vocab], history, nil, vocab)
	defer delete(expected_p0)
	// Confirm target really puts mass outside the shortlist.
	outside_mass := expected_p0[0] + expected_p0[2] + expected_p0[4]
	testing.expectf(t, outside_mass > 0.25, "expected outside-shortlist mass > 0.25, got %.3f", outside_mass)

	trials := 30000
	counts := make([]int, vocab)
	defer delete(counts)
	draft_buf: [1]i32
	for _ in 0 ..< trials {
		q_dist := build_dist_with_params(&drafter_rng, params, draft_logits, history, nil, shortlist)
		draft_buf[0] = sample_from_dist(&drafter_rng, q_dist)
		res := spec_verify_sampled_logits(
			&sampler,
			&draft_sampler,
			draft_buf[:],
			target_logits,
			draft_logits,
			shortlist,
			vocab,
			history,
		)
		first_emitted := res.bonus_token if res.accepted_count == 0 else draft_buf[0]
		counts[int(first_emitted)] += 1
	}
	spec_test_expect_parity(t, "shortlist draft_vocab_ids parity", counts, expected_p0, trials)
}

@(test)
test_spec_sampled_logits_repeat_penalty_uses_history_plus_accepted_prefix :: proc(t: ^testing.T) {
	vocab := 6
	params := Sampler_Params{temp = 0.8, top_k = 6, top_p = 1.0, repeat_penalty = 1.3, repeat_last_n = 4, seed = 0xD404}
	history := []i32{5, 0, 1}
	drafts := []i32{2, 3}
	target_logits := []f32{
		// Row 0: sees last 4 of [5, 0, 1] -> {5, 0, 1}
		2.0, 1.8, 2.2, 1.5, 1.1, 1.6,
		// Row 1: sees last 4 of [5, 0, 1, 2] -> {5, 0, 1, 2} (2 now penalized!)
		1.4, 1.5, 2.4, 2.0, 1.6, 1.2,
		// Row 2 (bonus): sees last 4 of [5, 0, 1, 2, 3] -> {0, 1, 2, 3} (5 dropped out!)
		1.7, 1.2, 1.9, 2.3, 1.5, 2.1,
	}

	sampler, ok1 := filled_sampler(t, params, vocab)
	ref_sampler, ok2 := filled_sampler(t, params, vocab)
	if !ok1 || !ok2 {
		return
	}
	defer sampler_destroy(&sampler)
	defer sampler_destroy(&ref_sampler)

	// Reference distributions via plain model.sample with concatenated histories.
	seq_hist := [][]i32{
		{5, 0, 1},
		{5, 0, 1, 2},
		{5, 0, 1, 2, 3},
	}
	expected := make([][]f64, 3)
	defer {
		for row in expected {
			delete(row)
		}
		delete(expected)
	}
	for r in 0 ..< 3 {
		expected[r] = spec_test_exact_probs_via_build_dist(
			&ref_sampler,
			target_logits[r * vocab:(r + 1) * vocab],
			seq_hist[r],
			nil,
			vocab,
		)
		// Also verify model.sample matches expected[r].
		counts := make([]int, vocab)
		logits_copy := make([]f32, vocab)
		for _ in 0 ..< 15000 {
			copy(logits_copy, target_logits[r * vocab:(r + 1) * vocab])
			counts[int(sample(&ref_sampler, logits_copy, seq_hist[r]))] += 1
		}
		spec_test_expect_parity(t, fmt.tprintf("seq model.sample row %d", r), counts, expected[r], 15000, 0.02)
		delete(counts)
		delete(logits_copy)
	}

	// Collect empirical counts at row 0, row 1 (given d0 accepted), and row 2 (given d0,d1 accepted).
	row_counts: [3][]int
	row_trials: [3]int
	for r in 0 ..< 3 {
		row_counts[r] = make([]int, vocab)
	}
	defer {
		for r in 0 ..< 3 {
			delete(row_counts[r])
		}
	}

	trials := 120000
	for _ in 0 ..< trials {
		res := spec_verify_sampled_logits(&sampler, nil, drafts, target_logits, nil, nil, vocab, history)
		row_trials[0] += 1
		if res.accepted_count == 0 {
			row_counts[0][int(res.bonus_token)] += 1
			continue
		}
		row_counts[0][int(drafts[0])] += 1

		row_trials[1] += 1
		if res.accepted_count == 1 {
			row_counts[1][int(res.bonus_token)] += 1
			continue
		}
		row_counts[1][int(drafts[1])] += 1

		row_trials[2] += 1
		row_counts[2][int(res.bonus_token)] += 1
	}

	for r in 0 ..< 3 {
		testing.expectf(t, row_trials[r] >= 8000, "row %d: too few trials (%d)", r, row_trials[r])
		spec_test_expect_parity(
			t,
			fmt.tprintf("repeat_penalty row %d", r),
			row_counts[r],
			expected[r],
			row_trials[r],
			0.025,
		)
	}
}

@(test)
test_spec_sampled_logits_greedy_matches_spec_verify_greedy :: proc(t: ^testing.T) {
	vocab := 6
	params := Sampler_Params{temp = 0, top_k = 2, top_p = 0.2, repeat_penalty = 1.0, seed = 0xD505}
	target_logits := []f32{
		// Argmaxes: 2, 4, 1, 5
		0.1, 0.2, 3.0, 0.4, 0.5, 0.6,
		0.1, 0.2, 0.3, 0.4, 4.0, 0.6,
		0.1, 5.0, 0.3, 0.4, 0.5, 0.6,
		0.1, 0.2, 0.3, 0.4, 0.5, 6.0,
	}
	target_argmax := []i32{2, 4, 1, 5}
	mismatched_draft_logits := []f32{
		9.0, 0.0, 0.0, 0.0, 0.0, 0.0,
		0.0, 9.0, 0.0, 0.0, 0.0, 0.0,
		0.0, 0.0, 9.0, 0.0, 0.0, 0.0,
	}

	sampler, ok1 := filled_sampler(t, params, vocab)
	draft_sampler, ok2 := filled_sampler(t, params, vocab)
	if !ok1 || !ok2 {
		return
	}
	defer sampler_destroy(&sampler)
	defer sampler_destroy(&draft_sampler)

	cases := [][]i32{
		{2, 4, 1}, // accept all 3, bonus 5
		{2, 4, 0}, // reject at 2, bonus 1
		{2, 0, 1}, // reject at 1, bonus 4
		{0, 4, 1}, // reject at 0, bonus 2
		{},        // empty draft, bonus 2
	}
	for draft in cases {
		want := spec_verify_greedy(draft, target_argmax[:len(draft) + 1])
		got_det := spec_verify_sampled_logits(
			&sampler,
			nil,
			draft,
			target_logits[:(len(draft) + 1) * vocab],
			nil,
			nil,
			vocab,
			nil,
		)
		testing.expect_value(t, got_det, want)

		if len(draft) > 0 {
			got_exp := spec_verify_sampled_logits(
				&sampler,
				&draft_sampler,
				draft,
				target_logits[:(len(draft) + 1) * vocab],
				mismatched_draft_logits[:len(draft) * vocab],
				nil,
				vocab,
				nil,
			)
			testing.expect_value(t, got_exp, want)
		}
	}
}

@(test)
test_spec_sampled_logits_allocates_nothing_and_handles_large_merge :: proc(t: ^testing.T) {
	// Vocab of 160 with top_k = 0 forces |p_dist| * |q_dist| = 25600 > 16384,
	// exercising the in-place sort + two-pointer merge residual path as well.
	vocab := 160
	params := Sampler_Params{temp = 0.9, top_k = 0, top_p = 1.0, repeat_penalty = 1.3, repeat_last_n = 8, seed = 0xD606}
	state: u64 = 0xBEEF_1234
	target_logits := make([]f32, 3 * vocab)
	draft_logits := make([]f32, 2 * vocab)
	draft_ids := make([]i32, vocab)
	defer delete(target_logits)
	defer delete(draft_logits)
	defer delete(draft_ids)
	for i in 0 ..< len(target_logits) {
		target_logits[i] = f32(ngram_test_next(&state) % 100) * 0.03 - 1.5
	}
	for i in 0 ..< len(draft_logits) {
		draft_logits[i] = f32(ngram_test_next(&state) % 100) * 0.04 - 2.0
	}
	for i in 0 ..< vocab {
		draft_ids[i] = i32(i)
	}
	history := []i32{1, 5, 17, 42, 99, 120}
	drafts := []i32{3, 7}

	sampler, ok1 := filled_sampler(t, params, vocab)
	draft_sampler, ok2 := filled_sampler(t, params, vocab)
	if !ok1 || !ok2 {
		return
	}
	defer sampler_destroy(&sampler)
	defer sampler_destroy(&draft_sampler)

	tracking: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracking, context.allocator)
	defer mem.tracking_allocator_destroy(&tracking)
	tracker := mem.tracking_allocator(&tracking)

	prev := context.allocator
	context.allocator = tracker
	defer context.allocator = prev

	before := tracking.total_allocation_count
	for _ in 0 ..< 64 {
		res_det := spec_verify_sampled_logits(&sampler, nil, drafts, target_logits, nil, nil, vocab, history)
		testing.expect(t, res_det.bonus_token >= 0 && int(res_det.bonus_token) < vocab, "bad det bonus")
		res_exp := spec_verify_sampled_logits(
			&sampler,
			&draft_sampler,
			drafts,
			target_logits,
			draft_logits,
			draft_ids,
			vocab,
			history,
		)
		testing.expect(t, res_exp.bonus_token >= 0 && int(res_exp.bonus_token) < vocab, "bad exp bonus")
	}
	testing.expect_value(t, tracking.total_allocation_count, before)
	testing.expect_value(t, len(tracking.allocation_map), 0)
}

@(test)
test_spec_sampled_logits_large_merge_statistical_parity :: proc(t: ^testing.T) {
	// 160 tokens with top_k = 0 triggers the two-pointer merge path (25600 > 16384).
	vocab := 160
	params := Sampler_Params{temp = 1.0, top_k = 0, top_p = 1.0, repeat_penalty = 1.0, seed = 0xD707}
	target_logits := make([]f32, 2 * vocab)
	draft_logits := make([]f32, vocab)
	defer delete(target_logits)
	defer delete(draft_logits)
	for i in 0 ..< vocab {
		target_logits[i] = f32(-3.0)
		target_logits[vocab + i] = f32(-3.0)
		draft_logits[i] = f32(-3.0)
	}
	// Put distinct peaks on a few buckets so TVD/chi2 are sharp.
	target_logits[0] = 2.0
	target_logits[1] = 1.8
	target_logits[2] = 1.5
	draft_logits[0] = 1.0
	draft_logits[1] = 2.2
	draft_logits[3] = 2.0

	sampler, ok1 := filled_sampler(t, params, vocab)
	draft_sampler, ok2 := filled_sampler(t, params, vocab)
	drafter_rng, ok3 := filled_sampler(t, params, vocab)
	if !ok1 || !ok2 || !ok3 {
		return
	}
	defer sampler_destroy(&sampler)
	defer sampler_destroy(&draft_sampler)
	defer sampler_destroy(&drafter_rng)

	expected_p0 := spec_test_exact_probs_via_build_dist(&sampler, target_logits[:vocab], nil, nil, vocab)
	defer delete(expected_p0)

	trials := 20000
	counts := make([]int, vocab)
	defer delete(counts)
	d_row := make([]f32, vocab)
	defer delete(d_row)
	draft_buf: [1]i32
	for _ in 0 ..< trials {
		copy(d_row, draft_logits)
		draft_buf[0] = sample(&drafter_rng, d_row, nil)
		res := spec_verify_sampled_logits(
			&sampler,
			&draft_sampler,
			draft_buf[:],
			target_logits,
			draft_logits,
			nil,
			vocab,
			nil,
		)
		first_emitted := res.bonus_token if res.accepted_count == 0 else draft_buf[0]
		counts[int(first_emitted)] += 1
	}
	// Check sharp parity on the 5 distinct buckets: tokens 0, 1, 2, 3, and the
	// combined tail [4..159]. Also check raw per-token TVD stays within sampling noise
	// for 160 bins at N=20000 (where E[TVD] of an exact draw is ~0.022).
	bucket_counts: [5]int
	bucket_expected: [5]f64
	for c, i in counts {
		b := i if i < 4 else 4
		bucket_counts[b] += c
		bucket_expected[b] += expected_p0[i]
	}
	spec_test_expect_parity(t, "large merge buckets", bucket_counts[:], bucket_expected[:], trials, 0.015)
	tvd, _, _, unsupported := spec_test_tvd_and_chi2(counts, expected_p0, trials)
	testing.expect_value(t, unsupported, 0)
	testing.expectf(t, tvd < 0.035, "large merge raw 160-bin TVD %.5f >= 0.035", tvd)
}
