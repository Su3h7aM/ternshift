package main

import "core:math"
import "core:testing"

@(private)
quality_test_logits :: proc(logits: []f32, seed: u32) {
	state := seed
	for &value in logits {
		state = state*1664525 + 1013904223
		value = f32(state>>8)/f32(1<<23)*8 - 4
	}
}

// The saved top-K is ordered by probability and its log-probs normalize
// against the full vocabulary.
@(test)
test_quality_row_keeps_top_k_in_order :: proc(t: ^testing.T) {
	logits := make([]f32, 1000)
	defer delete(logits)
	quality_test_logits(logits, 7)
	row: Quality_Row
	testing.expect(t, quality_row_from_logits(logits, &row))
	for index in 1 ..< QUALITY_TOP_K {
		testing.expect(t, row.logp[index] <= row.logp[index-1])
	}
	lse, _ := quality_log_sum_exp(logits)
	testing.expect(t, abs(f64(row.logp[0]) - (f64(logits[row.ids[0]]) - lse)) < 1e-6)
	best := 0
	for value, id in logits {
		if value > logits[best] {
			best = id
		}
	}
	testing.expect_value(t, int(row.ids[0]), best)
}

// Identical logits give zero divergence; a shift of all logits too (softmax is
// shift invariant); a changed argmax shows up as top-1 disagreement and a
// positive divergence; non-finite logits are flagged.
@(test)
test_quality_compare_row :: proc(t: ^testing.T) {
	logits := make([]f32, 1000)
	defer delete(logits)
	quality_test_logits(logits, 11)
	row: Quality_Row
	testing.expect(t, quality_row_from_logits(logits, &row))
	kld, same, finite := quality_compare_row(&row, logits)
	testing.expect(t, finite && same && kld < 1e-9)
	for &value in logits {
		value += 3
	}
	kld, same, finite = quality_compare_row(&row, logits)
	testing.expect(t, finite && same && kld < 1e-6)
	logits[row.ids[1]] += 20
	kld, same, finite = quality_compare_row(&row, logits)
	testing.expect(t, finite && !same && kld > 0.1)
	logits[5] = math.nan_f32()
	_, _, finite = quality_compare_row(&row, logits)
	testing.expect(t, !finite)
}

@(test)
test_quality_summary :: proc(t: ^testing.T) {
	values := []f32{4, 1, 3, 2}
	mean, p99, peak := quality_summary(values)
	testing.expect(t, abs(mean-2.5) < 1e-9)
	testing.expect_value(t, p99, 4)
	testing.expect_value(t, peak, 4)
}
