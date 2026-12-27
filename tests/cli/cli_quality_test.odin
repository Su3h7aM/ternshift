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
