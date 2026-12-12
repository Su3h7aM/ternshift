package main

import "core:fmt"
import "core:math"
import "core:testing"
import model "./model"

@(test)
residency_map_hash_tracks_placement :: proc(t: ^testing.T) {
	base := []i32{-1, 0, -1, 2}
	testing.expect_value(t, residency_map_hash(base), residency_map_hash([]i32{-1, 0, -1, 2}))
	testing.expect(t, residency_map_hash(base) != residency_map_hash([]i32{-1, 0, -1, 3}))
	testing.expect(t, residency_map_hash(base) != residency_map_hash([]i32{-1, 0, -1}))
}

@(test)
prompt_lookup_option_limits_draft_count :: proc(t: ^testing.T) {
	maximum := model.LFM3_VK_SPEC_MAX_M - 1
	valid := options_parse([]string{"model.gguf", "--draft=4"}, []string{"draft"})
	defer options_destroy(&valid)
	drafts, failure := parse_draft_count(&valid, "draft", maximum)
	testing.expect_value(t, drafts, maximum)
	testing.expect_value(t, failure, "")

	invalid := options_parse([]string{"model.gguf", "--draft=5"}, []string{"draft"})
	defer options_destroy(&invalid)
	_, failure = parse_draft_count(&invalid, "draft", maximum)
	testing.expect(t, failure != "")
}

@(test)
mtp_acceptance_counts_skipped_drafts :: proc(t: ^testing.T) {
	stats := model.Qwen4_Vk_Spec_Stats{mtp_accepted = 3, mtp_drafted = 6, mtp_skipped = 2, paused_steps = 1}
	testing.expect_value(t, mtp_acceptance_summary(&stats, 1<<20),
		"MTP: 3/6 drafts accepted, 1 paused steps, 1.0 MiB of buffers including rollback\n"+
		"MTP verified: 3/4 drafts accepted, 2 skipped")
}

@(test)
mtp_option_parses_draft_count :: proc(t: ^testing.T) {
	max_str := fmt.tprintf("%d", model.QWEN4_VK_SPEC_MAX_DRAFT_MTP)
	cases := [?]struct {
		args:   []string,
		drafts: int,
	}{
		{[]string{"model.gguf"}, 0},
		{[]string{"model.gguf", "--mtp", "0"}, 0},
		{[]string{"model.gguf", "--mtp=0"}, 0},
		{[]string{"model.gguf", "--mtp", "1"}, 1},
		{[]string{"model.gguf", "--mtp", "2"}, 2},
		{[]string{"model.gguf", "--mtp=3"}, 3},
		{[]string{"model.gguf", "--mtp", max_str}, model.QWEN4_VK_SPEC_MAX_DRAFT_MTP},
	}
	for config in cases {
		options := options_parse(config.args, []string{"mtp"})
		defer options_destroy(&options)
		testing.expect_value(t, len(options.positional), 1)
		drafts, failure := parse_mtp_option(&options)
		testing.expect_value(t, failure, "")
		testing.expect_value(t, drafts, config.drafts)
	}
}

@(test)
mtp_option_rejects_invalid_and_out_of_range_values :: proc(t: ^testing.T) {
	over_max := fmt.tprintf("%d", model.QWEN4_VK_SPEC_MAX_DRAFT_MTP + 1)
	bad_cases := [?][]string{
		{"model.gguf", "--mtp="},
		{"model.gguf", "--mtp=off"},
		{"model.gguf", "--mtp=on"},
		{"model.gguf", "--mtp", "abc"},
		{"model.gguf", "--mtp", "1.5"},
		{"model.gguf", "--mtp", "-1"},
		{"model.gguf", "--mtp", over_max},
		{"model.gguf", "--mtp", "--prompt"},
	}
	for args in bad_cases {
		options := options_parse(args, []string{"mtp", "prompt"})
		defer options_destroy(&options)
		drafts, failure := parse_mtp_option(&options)
		testing.expect_value(t, drafts, 0)
		testing.expectf(t, failure != "", "expected error for args %v", args)
	}
}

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

@(test)
greedy_chain_stays_off_without_lfm3_vk_engine :: proc(t: ^testing.T) {
	session := Session{exec_profile = .Performance}
	chain: Greedy_Chain
	greedy_chain_open(&chain, &session)
	testing.expect(t, !chain.ready, "a session without the LFM3 Vulkan engine keeps the step path")
	testing.expect_value(t, chain.steps, 0)
	greedy_chain_close(&chain, &session)
	greedy_chain_close(&chain, &session)
}

@(test)
greedy_on_device_covers_vulkan_engines_only :: proc(t: ^testing.T) {
	greedy := model.Sampler_Params{temp = 0, top_k = 50, top_p = 1, repeat_penalty = 1, repeat_last_n = 64}
	session := Session{}
	session.engine = cast(^Qwen4_Vk_Engine)nil
	testing.expect(t, greedy_on_device(&session, greedy), "Qwen4 Vulkan greedy decodes on the device")
	sampling := greedy
	sampling.temp = 0.7
	testing.expect(t, !greedy_on_device(&session, sampling), "sampling keeps the logits path")
	penalised := greedy
	penalised.repeat_penalty = 1.2
	testing.expect(t, !greedy_on_device(&session, penalised), "a repeat penalty keeps the logits path")
	session.engine = cast(^Qwen4_Cpu_Engine)nil
	testing.expect(t, !greedy_on_device(&session, greedy), "the CPU engine has no device argmax")
}
