package cpu

import "core:testing"

// Naive scalar implementation of the documented contract: channel-major kernel,
// [d_conv][d_inner] state, tap 0 oldest. Used as the independent oracle.
@(private)
shortconv_ref_step :: proc(
	state: []f32,
	weight_channel_major: []f32,
	bcx: []f32,
	out: []f32,
	d_inner, d_conv: int,
) {
	for ch in 0..<d_inner {
		bx := bcx[ch]*bcx[2*d_inner+ch]
		acc := bx*weight_channel_major[ch*(d_conv+1)+d_conv]
		for tap in 0..<d_conv {
			acc += state[tap*d_inner+ch]*weight_channel_major[ch*(d_conv+1)+tap]
		}
		out[ch] = acc*bcx[d_inner+ch]
	}
	for ch in 0..<d_inner {
		bx := bcx[ch]*bcx[2*d_inner+ch]
		for tap in 0..<d_conv-1 {
			state[tap*d_inner+ch] = state[(tap+1)*d_inner+ch]
		}
		state[(d_conv-1)*d_inner+ch] = bx
	}
}

@(test)
shortconv_transpose_weight_round_trips_layout :: proc(t: ^testing.T) {
	d_inner :: 5
	l_cache :: 7
	source := make([]f32, d_inner*l_cache)
	defer delete(source)
	fill_random(source, 71)
	tap_major := make([]f32, d_inner*l_cache)
	defer delete(tap_major)
	shortconv_transpose_weight(tap_major, source, d_inner, l_cache)
	for ch in 0..<d_inner {
		for tap in 0..<l_cache {
			want := source[ch*l_cache+tap]
			got := tap_major[tap*d_inner+ch]
			testing.expectf(
				t,
				got == want,
				"transpose ch %d tap %d got %v want %v",
				ch,
				tap,
				got,
				want,
			)
		}
	}
}

@(test)
shortconv_step_matches_naive_reference :: proc(t: ^testing.T) {
	d_inner :: 11
	l_cache :: 7
	d_conv :: l_cache - 1
	channel_major := make([]f32, d_inner*l_cache)
	defer delete(channel_major)
	fill_random(channel_major, 73)
	tap_major := make([]f32, d_inner*l_cache)
	defer delete(tap_major)
	shortconv_transpose_weight(tap_major, channel_major, d_inner, l_cache)

	state := make([]f32, d_conv*d_inner)
	defer delete(state)
	fill_random(state, 79)
	state_ref := make([]f32, d_conv*d_inner)
	defer delete(state_ref)
	copy(state_ref, state)

	bcx := make([]f32, 3*d_inner)
	defer delete(bcx)
	fill_random(bcx, 83)

	got := make([]f32, d_inner)
	defer delete(got)
	want := make([]f32, d_inner)
	defer delete(want)
	shortconv_ref_step(state_ref, channel_major, bcx, want, d_inner, d_conv)
	shortconv_step(state, tap_major, bcx, got, d_inner, l_cache)

	expect_close(t, got, want, 1e-6, "shortconv_step output")
	expect_close(t, state, state_ref, 1e-6, "shortconv_step state")
}

@(test)
shortconv_prefill_equals_repeated_steps :: proc(t: ^testing.T) {
	d_inner :: 13
	l_cache :: 7
	d_conv :: l_cache - 1
	n_tokens :: 6

	channel_major := make([]f32, d_inner*l_cache)
	defer delete(channel_major)
	fill_random(channel_major, 89)
	tap_major := make([]f32, d_inner*l_cache)
	defer delete(tap_major)
	shortconv_transpose_weight(tap_major, channel_major, d_inner, l_cache)

	initial_state := make([]f32, d_conv*d_inner)
	defer delete(initial_state)
	fill_random(initial_state, 97)

	step_state := make([]f32, d_conv*d_inner)
	defer delete(step_state)
	copy(step_state, initial_state)
	prefill_state := make([]f32, d_conv*d_inner)
	defer delete(prefill_state)
	copy(prefill_state, initial_state)
	ref_state := make([]f32, d_conv*d_inner)
	defer delete(ref_state)
	copy(ref_state, initial_state)

	bcx := make([]f32, n_tokens*3*d_inner)
	defer delete(bcx)
	fill_random(bcx, 101)

	step_out := make([]f32, n_tokens*d_inner)
	defer delete(step_out)
	for token in 0..<n_tokens {
		shortconv_step(
			step_state,
			tap_major,
			bcx[token*3*d_inner:(token+1)*3*d_inner],
			step_out[token*d_inner:(token+1)*d_inner],
			d_inner,
			l_cache,
		)
	}

	prefill_out := make([]f32, n_tokens*d_inner)
	defer delete(prefill_out)
	shortconv_prefill(prefill_state, tap_major, bcx, prefill_out, n_tokens, d_inner, l_cache)

	expect_exact(t, prefill_out, step_out, "shortconv prefill output")
	expect_exact(t, prefill_state, step_state, "shortconv prefill state")

	ref_out := make([]f32, n_tokens*d_inner)
	defer delete(ref_out)
	for token in 0..<n_tokens {
		shortconv_ref_step(
			ref_state,
			channel_major,
			bcx[token*3*d_inner:(token+1)*3*d_inner],
			ref_out[token*d_inner:(token+1)*d_inner],
			d_inner,
			d_conv,
		)
	}
	expect_close(t, prefill_out, ref_out, 1e-6, "shortconv prefill vs reference")
	expect_close(t, prefill_state, ref_state, 1e-6, "shortconv prefill state vs reference")
}
