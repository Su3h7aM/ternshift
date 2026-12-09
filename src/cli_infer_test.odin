package main

import "core:math"
import "core:testing"
import model "./model"

@(test)
mtp_option_is_opt_in :: proc(t: ^testing.T) {
	cases := [?]struct{ args: []string, enabled: bool }{
		{[]string{"model.gguf"}, false},
		{[]string{"model.gguf", "--mtp"}, true},
		{[]string{"model.gguf", "--mtp=off"}, false},
	}
	for config in cases {
		options := options_parse(config.args, []string{"mtp"})
		defer options_destroy(&options)
		testing.expect_value(t, len(options.positional), 1)
		testing.expect_value(t, option_flag(&options, "mtp"), config.enabled)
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
