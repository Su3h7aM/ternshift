package main

import "core:testing"
import model "./model"

@(test)
bench_sampling_defaults_stay_greedy :: proc(t: ^testing.T) {
	options := bench_options([]string{"model.gguf"})
	defer options_destroy(&options)

	params := bench_sampler_params(&options)
	testing.expect_value(t, params.temp, f32(0))
	testing.expect_value(t, params.top_k, i32(50))
	testing.expect_value(t, params.top_p, f32(1.0))
	testing.expect_value(t, params.repeat_penalty, f32(1.0))
	testing.expect_value(t, params.repeat_last_n, i32(64))
	testing.expect_value(t, params.seed, u64(1))
	testing.expect(t, model.sampler_is_greedy(params), "default bench sampling must stay greedy")
}

@(test)
bench_sampling_flags_match_run_defaults :: proc(t: ^testing.T) {
	options := bench_options([]string{
		"model.gguf",
		"--temp", "0.9",
		"--top-k", "40",
		"--top-p", "0.95",
		"--repeat-penalty", "1.05",
		"--repeat-last-n", "128",
		"--seed", "42",
	})
	defer options_destroy(&options)

	params := bench_sampler_params(&options)
	testing.expect(t, abs(params.temp - 0.9) < 1e-6)
	testing.expect_value(t, params.top_k, i32(40))
	testing.expect(t, abs(params.top_p - 0.95) < 1e-6)
	testing.expect(t, abs(params.repeat_penalty - 1.05) < 1e-6)
	testing.expect_value(t, params.repeat_last_n, i32(128))
	testing.expect_value(t, params.seed, u64(42))
	testing.expect(t, !model.sampler_is_greedy(params), "explicit sampling must leave the greedy path")
}

@(test)
bench_repeat_penalty_samples_at_zero_temp :: proc(t: ^testing.T) {
	options := bench_options([]string{"model.gguf", "--repeat-penalty", "1.05"})
	defer options_destroy(&options)

	params := bench_sampler_params(&options)
	testing.expect_value(t, params.temp, f32(0))
	testing.expect(t, !model.sampler_is_greedy(params), "an active repeat penalty must use sampling")
}
