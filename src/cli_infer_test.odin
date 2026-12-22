package main

import "core:fmt"
import "core:math"
import "core:mem"
import "core:testing"
import model "./model"
import modeldir "./modeldir"
import tokenizer "./tokenizer"
import vk "./vk"

@(test)
qwen4_mtp_output_selection :: proc(t: ^testing.T) {
	full := model.qwen4_mtp_options(2)
	testing.expect(t, full.enable_mtp && full.max_draft_mtp == 2)
	testing.expect_value(t, full.mtp_shortlist_capacity, model.QWEN4_MTP_DEFAULT_SHORTLIST_CAPACITY)
}

@(test)
lfm3_q8_auto_draft_three :: proc(t: ^testing.T) {
	path := modeldir.resolve("Minico-M2-1.7B-Q8_0.gguf")
	if path == "" {
		return
	}
	session, opened := open_session(path, 128, 8, .Auto, .Performance, false)
	if !testing.expect(t, opened) {
		return
	}
	defer destroy_session(session)
	engine, on_gpu := session.engine.(^Lfm3_Vk_Engine)
	if !testing.expect(t, on_gpu, "auto must select LFM3 Vulkan") {
		return
	}
	prompt, encode_err := tokenizer.encode(&session.tokenizer, "red blue green red blue green red blue green red blue", true)
	if !testing.expect_value(t, encode_err, .None) {
		return
	}
	defer delete(prompt)
	sampler, sampler_err := model.sampler_init({temp = 0}, session_vocab_size(session))
	if !testing.expect_value(t, sampler_err, .None) {
		return
	}
	defer model.sampler_destroy(&sampler)

	seed := model.sample(&sampler, prefill_tokens(session, prompt, 0), prompt)
	if !testing.expect(t, seed >= 0 && seed != session.tokenizer.config.eos_id) {
		return
	}
	plain, drafted: [16]i32
	next := seed
	for &token, index in plain {
		next = session_greedy_token(session, next, len(prompt) + index)
		if !testing.expect(t, next >= 0 && int(next) < sampler.vocab_size) {
			return
		}
		token = next
	}

	session_reset(session)
	spec: model.LFM3_Vk_Spec_State
	defer model.lfm3_vk_spec_destroy(&spec)
	init_err := model.lfm3_vk_spec_init(&spec, &engine.exec, max(model.NGRAM_MIN_WINDOW, session.ctx), 3)
	if !testing.expect_value(t, init_err, .None) {
		return
	}
	first := model.sample(&sampler, prefill_tokens(session, prompt, 0), prompt)
	if !testing.expect_value(t, first, seed) {
		return
	}
	spec.gate.enabled = false
	lookup_history := [4]i32{seed, plain[0], plain[1], plain[2]}
	count, stats, err := model.lfm3_vk_generate_speculative(&engine.exec, &spec, lookup_history[:], first, len(prompt), drafted[:])
	if !testing.expect_value(t, err, .None) || !testing.expect_value(t, count, len(drafted)) {
		return
	}
	testing.expect(t, stats.drafted >= 3, "expected three prompt lookup drafts")
	testing.expect(t, plain[0] != plain[1], "expected a changing color sequence")
	testing.expect_value(t, drafted, plain)
}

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
mtp_recovery_replays_only_confirmed_prefix :: proc(t: ^testing.T) {
	engine := new(Qwen4_Vk_Engine)
	defer free(engine)
	session := Session{engine = engine}
	spec := model.Qwen4_Vk_Spec_State{ready = true, executor = &engine.exec, last_hybrid_err = .Non_Finite_Logits}
	engine.exec.mtp_prefill = &spec.mtp
	engine.exec.trunk_bind.poisoned = true
	engine.state.pos = 5
	engine.state.ple.history = {33, 44}
	engine.state.res_hc = []f32{123}
	history := []i32{0, 17, 4, 0}
	used := false
	prefix, ok := begin_qwen4_recovery(&session, history, 3, &used, spec.last_hybrid_err, &spec, .Hybrid)
	testing.expect(t, ok)
	testing.expect_value(t, len(prefix), 3)
	testing.expect(t, raw_data(prefix) == raw_data(history))
	testing.expect_value(t, history[3], 0)
	testing.expect_value(t, engine.state.pos, 0)
	testing.expect_value(t, engine.state.ple.history[1], -1)
	testing.expect_value(t, engine.state.res_hc[0], 0)
	testing.expect(t, engine.exec.mtp_prefill == nil)
	testing.expect(t, engine.exec.trunk_bind.poisoned)
	testing.expect(t, !spec.ready)
	_, retry := begin_qwen4_recovery(&session, history, 3, &used, .Non_Finite_Logits)
	testing.expect(t, !retry)
}

@(test)
plain_recovery_requires_non_finite_logits_and_one_retry :: proc(t: ^testing.T) {
	engine := new(Qwen4_Vk_Engine)
	defer free(engine)
	session := Session{engine = engine}
	engine.state.pos = 2
	history := []i32{5, 17, 0}
	used := false
	errors := []model.Qwen4_Vk_Hybrid_Error{.None, .Vulkan, .Invalid_Argument, .Out_Of_Memory}
	for err in errors {
		_, ok := begin_qwen4_recovery(&session, history, 2, &used, err)
		testing.expect(t, !ok && !used)
	}
	positions := []int{-1, 0, 1, 3}
	for position in positions {
		_, ok := begin_qwen4_recovery(&session, history, position, &used, .Non_Finite_Logits)
		testing.expect(t, !ok && !used)
	}
	testing.expect_value(t, engine.state.pos, 2)
	prefix, ok := begin_qwen4_recovery(&session, history, 2, &used, .Non_Finite_Logits)
	testing.expect(t, ok && used)
	testing.expect_value(t, len(prefix), 2)
	testing.expect(t, raw_data(prefix) == raw_data(history))
	testing.expect_value(t, engine.state.pos, 0)
	engine.state.pos = 2
	_, retry := begin_qwen4_recovery(&session, history, 2, &used, .Non_Finite_Logits)
	testing.expect(t, !retry)
	testing.expect_value(t, engine.state.pos, 2)
}

@(test)
plain_recovery_resumes_after_poisoned_decode :: proc(t: ^testing.T) {
	check_poisoned_recovery(t, false)
}

@(test)
mtp_recovery_resumes_after_poisoned_verify :: proc(t: ^testing.T) {
	check_poisoned_recovery(t, true)
}

@(private)
check_poisoned_recovery :: proc(t: ^testing.T, mtp: bool) {
	path := modeldir.resolve(BENCH_TEST_QWEN4_SHARD)
	if path == "" {
		return
	}
	session, opened := open_session(path, 16, 8, .Vk, .Performance, false, qwen4_slab_limit = 1)
	if !testing.expect(t, opened) {
		return
	}
	defer destroy_session(session)
	engine := session.engine.(^Qwen4_Vk_Engine)
	if !testing.expect(t, engine.exec.trunk_enabled) {
		return
	}

	history := []i32{0, 17, 0}
	position := len(history) - 1
	prefix := history[:position]
	session_forward_tokens(session, prefix, 0, false)
	freeze_residency(session)

	session_reset(session)
	session_forward_tokens(session, prefix, 0, false)
	want := session_greedy_token(session, history[position], position)
	want_next := session_greedy_token(session, want, position + 1)

	session_reset(session)
	session_forward_tokens(session, prefix, 0, false)
	spec: model.Qwen4_Vk_Spec_State
	defer model.qwen4_vk_spec_destroy(&spec)
	if mtp {
		init_err := model.qwen4_vk_spec_init(
			&spec, &engine.exec, &engine.state, nil, {enable_ngram = true, disable_adaptive_gate = true},
		)
		if !testing.expect_value(t, init_err, .None) {
			return
		}
		if !testing.expect_value(t, model.qwen4_vk_spec_begin(&spec, prefix, history[position]), .None) {
			return
		}
	}
	cfg := &session.qwen4.cfg
	poison := make([]f32, cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size)
	defer delete(poison)
	for &value in poison {
		value = math.nan_f32()
	}
	bind := &engine.exec.trunk_bind
	if !testing.expect_value(t, vk.upload_bytes(&engine.exec.ctx, &bind.recurrent, mem.slice_to_bytes(poison)), .None) {
		return
	}
	out := [2]i32{-1, -1}
	used := false
	if mtp {
		if !testing.expect(t, engine.exec.batch == nil || !engine.exec.batch.verify_state.ready) {
			return
		}
		written := greedy_mtp_round(&spec, session, engine, history, position, out[:], nil, &used)
		testing.expect(t, engine.exec.batch != nil && engine.exec.batch.verify_state.ready)
		testing.expect_value(t, written, 1)
		testing.expect_value(t, out[1], -1)
	} else {
		out[0] = greedy_qwen4_step(session, engine, history, position, &used)
	}
	if !testing.expect(t, used && !spec.ready && !bind.poisoned) ||
	   !testing.expect_value(t, engine.state.pos, len(history)) {
		return
	}
	testing.expect_value(t, out[0], want)
	testing.expect_value(t, session_greedy_token(session, out[0], position + 1), want_next)
}

@(test)
mtp_recovery_requires_matching_error_and_history :: proc(t: ^testing.T) {
	engine := new(Qwen4_Vk_Engine)
	defer free(engine)
	session := Session{engine = engine}
	spec := model.Qwen4_Vk_Spec_State{ready = true, executor = &engine.exec, last_mtp_err = .Non_Finite_Logits, last_hybrid_err = .Vulkan}
	history := []i32{5, 0}
	used := false
	errors := []model.Qwen4_Vk_Spec_Error{.None, .Invalid_Argument, .Out_Of_Memory, .Hybrid}
	for err in errors {
		_, ok := begin_qwen4_recovery(&session, history, 1, &used, spec.last_hybrid_err, &spec, err)
		testing.expect(t, !ok)
	}
	positions := []int{-1, 0, 2}
	for position in positions {
		_, ok := begin_qwen4_recovery(&session, history, position, &used, spec.last_hybrid_err, &spec, .Mtp)
		testing.expect(t, !ok)
	}
	_, recover := begin_qwen4_recovery(&session, history, 1, &used, spec.last_hybrid_err, &spec, .Mtp)
	testing.expect(t, recover)
}

@(test)
mtp_acceptance_counts_skipped_drafts :: proc(t: ^testing.T) {
	stats := model.Qwen4_Vk_Spec_Stats{mtp_accepted = 3, mtp_drafted = 6, mtp_skipped = 2, paused_steps = 1}
	testing.expect_value(t, mtp_acceptance_summary(&stats, 1<<20),
		"MTP: 3/6 drafts accepted, 1 paused steps, 1.0 MiB of buffers including rollback\n"+
		"MTP verified: 3/4 drafts accepted, 2 skipped")
}

@(test)
run_slab_limit_preserves_auto_and_mtp :: proc(t: ^testing.T) {
	cases := []struct {
		args: []string,
		limit, drafts: int,
	}{
		{[]string{"model.gguf"}, 0, 0},
		{[]string{"model.gguf", "--slab-limit=0"}, 0, 0},
		{[]string{"model.gguf", "--slab-limit", "32", "--mtp=2"}, 32, 2},
		{[]string{"model.gguf", fmt.tprintf("--slab-limit=%d", max(int))}, max(int), 0},
	}
	for config in cases {
		options := run_options(config.args)
		defer options_destroy(&options)
		testing.expect_value(t, option_slab_limit(&options), config.limit)
		testing.expect_value(t, option_mtp_drafts(&options), config.drafts)
	}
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

@(test)
spec_sampling_routing_preserves_greedy_fast_path :: proc(t: ^testing.T) {
	qwen_spec: model.Qwen4_Vk_Spec_State
	lfm_spec: model.LFM3_Vk_Spec_State
	plain := Session{}
	testing.expect(t, !serve_spec_armed(&plain, false))
	with_qwen := Session{spec = &qwen_spec}
	testing.expect(t, serve_spec_armed(&with_qwen, false))
	testing.expect(t, !serve_spec_armed(&with_qwen, true), "multimodal requests stay off spec")
	with_lfm := Session{lfm_spec = &lfm_spec}
	testing.expect(t, serve_spec_armed(&with_lfm, false))
	testing.expect(t, !serve_spec_armed(&with_lfm, true), "multimodal requests stay off spec")

	sampler: model.Sampler
	history := []i32{1, 2, 3}
	gs, gh := spec_sampling_args(true, &sampler, history)
	testing.expect(t, gs == nil && gh == nil, "greedy passes nil sampler/history to stay on the argmax fast path")
	ss, sh := spec_sampling_args(false, &sampler, history)
	testing.expect(t, ss == &sampler && len(sh) == len(history) && raw_data(sh) == raw_data(history))
}
