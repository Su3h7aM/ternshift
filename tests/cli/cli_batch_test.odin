package main

import "core:math"
import "core:testing"

@(test)
batch_choice_scores_are_full_vocabulary_logprobabilities :: proc(t: ^testing.T) {
	logits := []f32{1000, 1000, 999, 1000}
	targets := []i32{2, 0}
	scores: [2]f64
	testing.expect(t, batch_choice_logprobs(logits, targets, scores[:]))
	expected := -math.ln(3.0 + math.exp(-1.0))
	testing.expect(t, abs(scores[0] - (expected - 1.0)) < 1.0e-12)
	testing.expect(t, abs(scores[1] - expected) < 1.0e-12)
	testing.expect(t, !batch_choice_logprobs(logits, []i32{0, 4}, scores[:]))
	logits[3] = math.INF_F32
	testing.expect(t, !batch_choice_logprobs(logits, targets, scores[:]))
}
