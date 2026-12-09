package main

import "core:math"
import "core:testing"
import model "./model"

@(test)
greedy_decode_params_accepts_plain_argmax :: proc(t: ^testing.T) {
	params := model.Sampler_Params{temp = 0, top_k = 50, top_p = 1, repeat_penalty = 1, repeat_last_n = 64}
	testing.expect(t, greedy_decode_params(params))
	params.temp = math.nan_f32()
	testing.expect(t, greedy_decode_params(params))
	params.repeat_penalty = 1.3
	params.repeat_last_n = 0
	testing.expect(t, greedy_decode_params(params), "an empty penalty window leaves the logits alone")
}

@(test)
greedy_decode_params_rejects_sampling_and_penalty :: proc(t: ^testing.T) {
	params := model.Sampler_Params{temp = 0.7, top_k = 50, top_p = 1, repeat_penalty = 1, repeat_last_n = 64}
	testing.expect(t, !greedy_decode_params(params), "a positive temperature samples")
	params.temp = 0
	params.repeat_penalty = 1.1
	testing.expect(t, !greedy_decode_params(params), "a repeat penalty rewrites logits on the host")
}
