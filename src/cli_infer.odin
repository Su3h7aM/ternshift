package main

import "core:encoding/json"
import "core:fmt"
import "core:hash"
import "core:math"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:time"
import templates "./chat"
import gguf "./gguf"
import model "./model"
import tokenizer "./tokenizer"

// command_inspect prints the model's tensor inventory and tokenizer facts
// without allocating an inference state.
command_inspect :: proc(args: []string) {
	options := options_parse(args, []string{NGRAM_OPTION})
	defer options_destroy(&options)
	path := model_path(&options)

	file, open_failure := open_cli_model(path, option_string(&options, NGRAM_OPTION, ""))
	if open_failure != "" {
		fail(open_failure)
	}
	defer gguf.close(file)

	name, _ := gguf.get_string(file, "general.name")
	architecture, _ := gguf.get_string(file, "general.architecture")
	pre, _ := gguf.get_string(file, "tokenizer.ggml.pre")
	vocab_model, _ := gguf.get_string(file, "tokenizer.ggml.model")
	arch, known := model_arch_from_architecture(architecture)
	lfm3: model.LFM3_Config
	if !known || arch == .Lfm3 {
		cfg, cfg_err := model.lfm3_config_from_file(file)
		if cfg_err != .None {
			fail(fmt.tprintf("%s is not an LFM3 file: %s", path, model.lfm3_error_string(cfg_err)))
		}
		lfm3 = cfg
	}
	defer model.lfm3_config_destroy(&lfm3)

	payload: u64 = 0
	histogram := make(map[gguf.GGML_Type]int)
	defer delete(histogram)
	for tensor in file.tensors {
		payload += tensor.nbytes
		histogram[tensor.type] += 1
	}

	tokens, _ := gguf.get_string_array(file, "tokenizer.ggml.tokens")
	merges, _ := gguf.get_string_array(file, "tokenizer.ggml.merges")
	bos_id, _ := gguf.get_i32(file, "tokenizer.ggml.bos_token_id")
	eos_id, _ := gguf.get_i32(file, "tokenizer.ggml.eos_token_id")

	fmt.printfln("model:        %s", path)
	fmt.printfln("name:         %s", name)
	fmt.printfln("architecture: %s", architecture)
	if arch == .Lfm3 {
		inspect_lfm3_geometry(&lfm3)
	} else if arch == .Inkling2 {
		weights, failure := model.inkling2_weights_load(file)
		if failure != "" {
			fail(failure)
		}
		defer model.inkling2_weights_destroy(&weights)
		cfg := &weights.cfg
		fmt.printfln("layers:       %d physical, %d visits", len(weights.layers), len(weights.layers)+(cfg.passes-1)*(cfg.core_end-cfg.core_start))
		fmt.printfln("vocabulary:   %d tokens, %d padded rows", cfg.n_vocab_unpadded, cfg.n_vocab_padded)
	} else if table, found := gguf.find_tensor(file, model.QWEN4_PLE_TABLE_NAME); found {
		fmt.printfln("ngram table:  %v %v (shard %d)", table.type, gguf.tensor_dims(table), table.shard)
	}
	fmt.printfln("tensors:      %d, %d MiB payload", len(file.tensors), payload >> 20)
	fmt.print("dtypes:       ")
	first := true
	for kind in gguf.GGML_Type {
		count := histogram[kind]
		if count == 0 {
			continue
		}
		if !first {
			fmt.print(", ")
		}
		first = false
		fmt.print(kind, " x", count)
	}
	fmt.println()
	fmt.printfln(
		"tokenizer:    %s/%s, %d tokens, %d merges, bos %d, eos %d",
		vocab_model,
		pre,
		len(tokens),
		len(merges),
		bos_id,
		eos_id,
	)
}

@(private)
inspect_lfm3_geometry :: proc(cfg: ^model.LFM3_Config) {
	shortconv, swa, full := 0, 0, 0
	kv_heads := 0
	for layer in 0 ..< cfg.block_count {
		switch model.lfm3_layer_kind(cfg, layer) {
		case .ShortConv:
			shortconv += 1
		case .SWA_Attn:
			swa += 1
		case .Full_Attn:
			full += 1
		}
		kv_heads = max(kv_heads, int(cfg.head_count_kv[layer]))
	}
	fmt.printfln(
		"layers:       %d (%d shortconv, %d sliding-window attention, %d full attention)",
		cfg.block_count,
		shortconv,
		swa,
		full,
	)
	fmt.printfln("embedding:    %d", cfg.embedding_length)
	fmt.printfln("feed_forward: %d", cfg.feed_forward_length)
	fmt.printfln("heads:        %d query, up to %d key/value", cfg.head_count, kv_heads)
	fmt.printfln("head_width:   %d key, %d value", cfg.key_length, cfg.value_length)
	fmt.printfln("rope:         %d dimensions, base %.0f, swa base %.0f", cfg.rope_dim, cfg.rope_freq_base, cfg.rope_freq_base_swa)
	fmt.printfln("sliding:      window %d, shortconv l_cache %d", cfg.sliding_window, cfg.shortconv_l_cache)
	fmt.printfln("context:      %d", cfg.context_length)
	fmt.printfln("vocabulary:   %d", cfg.vocab_size)
}

// command_tokenize prints the token ids of `text`, matching llama-tokenize.
command_tokenize :: proc(args: []string) {
	options := options_parse(args, []string{NGRAM_OPTION})
	defer options_destroy(&options)
	path := model_path(&options)
	if len(options.positional) < 2 {
		fail("tokenize needs a text argument")
	}

	text := options.positional[1]
	file, open_failure := open_cli_model(path, option_string(&options, NGRAM_OPTION, ""))
	if open_failure != "" {
		fail(open_failure)
	}
	defer gguf.close(file)

	tok, tok_err := model.load_tokenizer(file)
	if tok_err != .None {
		fail(fmt.tprintf("cannot build the tokenizer: %v", tok_err))
	}
	defer tokenizer.destroy(&tok)

	ids, encode_err := tokenizer.encode(&tok, text, true)
	if encode_err != .None {
		fail("cannot tokenize the text")
	}
	defer delete(ids)

	fmt.print(len(ids))
	fmt.print(":")
	for id in ids {
		fmt.print(" ")
		fmt.print(id)
	}
	fmt.println()
}

// command_dump_logits writes the float32 logits of the final position to a raw
// binary file, the format llama-debug produces.
command_dump_logits :: proc(args: []string) {
	options := options_parse(args, []string{"tokens", "out", "threads", "device", "profile", "profile-vk", NGRAM_OPTION, "cache-type-k", "cache-type-v", VRAM_LIMIT_OPTION, RAM_LIMIT_OPTION})
	defer options_destroy(&options)
	path := model_path(&options)

	token_text := option_string(&options, "tokens", "")
	if token_text == "" {
		fail("dump-logits needs --tokens")
	}
	out_path := option_string(&options, "out", "")
	if out_path == "" {
		fail("dump-logits needs --out")
	}
	threads := option_threads(&options)
	device := option_device(&options)
	exec_profile := option_profile(&options)
	profile := option_flag(&options, "profile-vk")

	ids := parse_token_ids(token_text)
	defer delete(ids)
	if len(ids) == 0 {
		fail("--tokens needs at least one id")
	}

	session, opened := open_session(
		path, len(ids), threads, device, exec_profile, profile,
		ngram_path = option_string(&options, NGRAM_OPTION, ""),
		options = session_options(&options),
	)
	if !opened {
		os.exit(1)
	}
	defer destroy_session(session)

	// The ids address the model's own vocabulary and must fit the context the
	// engine was sized for, not the requested token count.
	vocab := session_vocab_size(session)
	for id in ids {
		if id < 0 || int(id) >= vocab {
			fail(fmt.tprintf("token id %d is outside the vocabulary of %d", id, vocab))
		}
	}
	if len(ids) > session.ctx {
		fail(fmt.tprintf("--tokens needs %d positions but the context holds %d", len(ids), session.ctx))
	}

	logits := session_forward_tokens(session, ids, 0, true)
	if logits == nil {
		fail("the forward pass produced no logits")
	}
	if profile {
		session_print_profile(session)
	}
	payload := slice.reinterpret([]u8, logits)
	write_err := os.write_entire_file(out_path, payload)
	if write_err != nil {
		fail(fmt.tprintf("cannot write %s: %v", out_path, write_err))
	}
	fmt.eprintfln(
		"dump-logits [%s]: %d tokens, %d logits -> %s (Peak RSS %.0f MiB)",
		session_device_name(session),
		len(ids),
		len(logits),
		out_path,
		peak_rss_mib(),
	)
}

@(private)
run_options :: proc(args: []string) -> Options {
	return options_parse(
		args,
		[]string{
			NGRAM_OPTION,
			"lora",
			"image", "audio", "mmproj",
			"cache-type-k", "cache-type-v",
			"prompt",
			"max-tokens",
			"temp",
			"top-k",
			"top-p",
			"repeat-penalty",
			"seed",
			"threads",
			"ctx",
			"device",
			"profile",
			"profile-vk",
			VRAM_LIMIT_OPTION, RAM_LIMIT_OPTION,
			"slab-limit",
			"mtp",
			"draft",
			"draft-model",
			DRAFT_STEPS_OPTION,
			DRAFT_TREE_OPTION,
			SPEC_GATE_OPTION,
			ADAPTIVE_DEPTH_OPTION,
			"metrics",
			"metrics-json",
			"metrics-window",
			"token-ids",
			"chat",
			"system",
			FREEZE_RESIDENCY_OPTION,
			PREFETCH_ROUTER_Q8_OPTION,
		},
	)
}

// command_run generates text from `--prompt`, streaming UTF-8 to stdout and the
// throughput block to stderr.
command_run :: proc(args: []string) {
	options := run_options(args)
	defer options_destroy(&options)
	path := model_path(&options)

	prompt := option_string(&options, "prompt", "")
	if prompt == "" {
		fail("run needs --prompt")
	}
	chat := option_flag(&options, "chat")
	system := option_string(&options, "system", "")
	if system != "" && !chat {
		fail("--system needs --chat")
	}
	max_tokens := option_int(&options, "max-tokens", 64)
	slab_limit := option_slab_limit(&options)
	threads := option_threads(&options)
	ctx := option_int(&options, "ctx", DEFAULT_CTX)
	device := option_device(&options)
	exec_profile := option_profile(&options)
	profile := option_flag(&options, "profile-vk")
	metrics := metrics_options(&options, profile)
	if max_tokens < 0 {
		fail("--max-tokens must not be negative")
	}
	if ctx <= 0 {
		fail("--ctx must be positive")
	}

	params := model.Sampler_Params {
		temp           = option_f32(&options, "temp", 0),
		top_k          = i32(option_int(&options, "top-k", 50)),
		top_p          = option_f32(&options, "top-p", 1.0),
		repeat_penalty = option_f32(&options, "repeat-penalty", 1.0),
		repeat_last_n  = 64,
		seed           = option_u64(&options, "seed", 1),
	}
	mtp_drafts := option_mtp_drafts(&options)
	draft_path, use_dflash := options.named["draft-model"]
	if use_dflash && (draft_path == "" || mtp_drafts > 0 || "draft" in options.named) {
		fail("--draft-model requires a path and cannot be combined with --draft or --mtp")
	}
	drafts, draft_failure := parse_draft_count(&options, "draft", model.LFM3_VK_SPEC_MAX_M - 1)
	if draft_failure != "" {
		fail(draft_failure)
	}
	if drafts > 0 && (mtp_drafts > 0 || device == .Cpu) {
		fail("--draft requires LFM3 Vulkan decoding and cannot be combined with --mtp")
	}
	if mtp_drafts > 0 && device == .Cpu {
		fail("--mtp requires the Qwen4 Vulkan backend")
	}

	cache_before, cache_at_capture: Maybe(u64)
	capture: Run_Metrics
	defer metrics_cleanup(&capture)
	session, opened := open_session(
		path, ctx, threads, device, exec_profile, profile,
		cache_before_load = metrics.json_path != "" ? &cache_before : nil,
		qwen4_mtp = mtp_drafts > 0,
		draft_path = draft_path,
		qwen4_slab_limit = slab_limit,
		ngram_path = option_string(&options, NGRAM_OPTION, ""),
		options = session_options(&options),
	)
	if !opened {
		os.exit(1)
	}
	defer destroy_session(session)
	if use_dflash && session.arch == .Inkling2 && !greedy_decode_params(params) {
		fail("--draft-model on Inkling2 requires greedy decoding (--temp 0)")
	}
	use_dflash2 := session.lfm_dflash2 != nil || session.lfm_cpu_dflash2 != nil
	if use_dflash2 && (len(options.images) > 0 || len(options.audios) > 0) {
		fail("--draft-model on LFM3 does not support --image or --audio")
	}

	template, template_ok := chat_template_of(session)
	if len(options.images) > 0 && session.arch == .Inkling2 {
		if !chat && !strings.contains(prompt, templates.INKLING2_IMAGE_PAD) {
			marker := templates.INKLING2_MESSAGE_USER + templates.INKLING2_CONTENT_IMAGE + templates.INKLING2_IMAGE_PAD + templates.INKLING2_END_MESSAGE
			markers := strings.repeat(marker, len(options.images), context.temp_allocator)
			prompt = strings.concatenate({markers, prompt}, context.temp_allocator)
		}
	} else if len(options.audios) > 0 {
		if session.arch != .Lfm3 {
			fail("--audio requires an LFM3-Audio model")
		}
		if !strings.contains(prompt, templates.LFM3_AUDIO_MARKER) {
			markers := strings.repeat(templates.LFM3_AUDIO_MARKER, len(options.audios), context.temp_allocator)
			prompt = strings.concatenate({markers, prompt}, context.temp_allocator)
		}
	} else if len(options.images) > 0 && !strings.contains(prompt, "<|image_pad|>") {
		markers := strings.repeat("<|vision_start|><|image_pad|><|vision_end|>", len(options.images), context.temp_allocator)
		prompt = strings.concatenate({markers, prompt}, context.temp_allocator)
	}
	prompt_text := strings.clone(prompt)
	if chat {
		if !template_ok {
			fail("--chat does not know the chat template of this model")
		}
		delete(prompt_text)
		prompt_text = chat_format_template_prompt(template, prompt, system, images = options.images[:])
	}
	defer delete(prompt_text)

	// Under --chat the assistant turn ends at the template's turn-end token;
	// EOS stops a run in both modes.
	end_token := chat_end_token(template) if template_ok else CHAT_IM_END
	im_end, has_im_end := session.tokenizer.special_ids[end_token]
	if chat && !has_im_end {
		fail(fmt.tprintf("--chat needs the %s token in this model's vocabulary", end_token))
	}

	raw_ids, encode_err := tokenizer.encode(&session.tokenizer, prompt_text, true)
	if encode_err != .None {
		fail("cannot tokenize the prompt")
	}
	defer delete(raw_ids)
	prompt_ids := raw_ids
	vision: Image_Prompt
	defer image_prompt_destroy(&vision)
	if len(options.images) > 0 {
		if failure := prepare_image_prompt(&vision, session, raw_ids, options.images[:], .File); failure != "" {
			fail(failure)
		}
		prompt_ids = slice.reinterpret([]i32, vision.input.tokens)
	}
	if len(options.audios) > 0 {
		if failure := prepare_audio_prompt(&vision, session, raw_ids, options.audios[:]); failure != "" {
			fail(failure)
		}
		prompt_ids = slice.reinterpret([]i32, vision.input.tokens)
	}
	if len(prompt_ids) == 0 {
		fail("the prompt tokenizes to nothing")
	}
	// Validate against the context the engine was sized for: `--ctx` above the
	// model's trained context is clamped on open, so trusting the option would
	// let a long prompt walk past the allocated caches.
	if len(prompt_ids) > session.ctx {
		fail(fmt.tprintf("the prompt needs %d positions but the context holds %d", len(prompt_ids), session.ctx))
	}
	if len(prompt_ids) + max_tokens > session.ctx {
		fail(fmt.tprintf(
			"the prompt (%d positions) plus --max-tokens %d needs %d positions but the context holds %d; lower --max-tokens or raise --ctx",
			len(prompt_ids),
			max_tokens,
			len(prompt_ids) + max_tokens,
			session.ctx,
		))
	}

	sampler, sampler_err := model.sampler_init(params, session_vocab_size(session))
	if sampler_err != .None {
		fail("cannot allocate the sampler")
	}
	defer model.sampler_destroy(&sampler)

	if metrics.json_path != "" {
		cache_at_capture = metrics_page_cache(session.file)
	}
	metrics_attach(&capture, session, metrics)
	prompt_lookup: model.LFM3_Vk_Spec_State
	defer model.lfm3_vk_spec_destroy(&prompt_lookup)
	draft_stats: model.Spec_Stats
	draft_engine: ^Lfm3_Vk_Engine
	if drafts > 0 {
		engine, on_gpu := session.engine.(^Lfm3_Vk_Engine)
		if !on_gpu {
			fail("--draft requires the LFM3 Vulkan backend")
		}
		window := max(model.NGRAM_MIN_WINDOW, len(prompt_ids) + max_tokens)
		vk_check(model.lfm3_vk_spec_init(&prompt_lookup, &engine.exec, window, drafts), "initialize prompt lookup")
		draft_engine = engine
	}
	spec: model.Qwen4_Vk_Spec_State
	mtp_weights: model.Qwen4_Mtp_Weights
	defer model.qwen4_mtp_weights_destroy(&mtp_weights)
	defer model.qwen4_vk_spec_destroy(&spec)
	spec_engine: ^Qwen4_Vk_Engine
	if mtp_drafts > 0 {
		engine, on_gpu := session.engine.(^Qwen4_Vk_Engine)
		if !on_gpu || !engine.exec.trunk_enabled {
			fail("--mtp requires the Qwen4 Vulkan trunk")
		}
		weights, load_err := model.qwen4_mtp_weights_load(session.file, session.qwen4.cfg)
		if load_err != .None {
			fail(fmt.tprintf("cannot load Qwen4 MTP weights: %s", model.qwen4_error_string(load_err)))
		}
		mtp_weights = weights
		mtp_spec_options := model.qwen4_mtp_options(mtp_drafts)
		mtp_spec_options.disable_adaptive_gate = !option_flag_enabled_by_default(&options, SPEC_GATE_OPTION)
		mtp_spec_options.adaptive_depth = option_flag(&options, ADAPTIVE_DEPTH_OPTION)
		if init_err := model.qwen4_vk_spec_init(
			&spec, &engine.exec, &engine.state, &mtp_weights,
			mtp_spec_options, &engine.pool,
		); init_err != .None {
			fail(fmt.tprintf("cannot initialize Qwen4 MTP: %s (%s)",
				model.qwen4_vk_spec_error_string(init_err), model.qwen4_mtp_vk_error_string(spec.last_mtp_err)))
		}
		spec_engine = engine
	}
	started := time.tick_now()
	logits: []f32
	dflash2_logits: []f32
	defer delete(dflash2_logits)
	if len(options.images) > 0 || len(options.audios) > 0 {
		step := metrics_step_begin(session, .Prefill)
		prefilled: bool
		logits, prefilled = session_forward_multimodal(session, vision.input)
		if !prefilled {
			if len(options.audios) > 0 {
				fail("cannot prefill the audio prompt")
			}
			fail("cannot prefill the image prompt")
		}
		metrics_step_end(session, .Prefill, step, 0, len(prompt_ids))
	} else if session.lfm_cpu_dflash2 != nil {
		step := metrics_step_begin(session, .Prefill)
		logits = model.lfm3_cpu_dflash2_prefill(session.lfm_cpu_dflash2, prompt_ids)
		if len(logits) == 0 {
			fail("CPU DFlash2 prefill failed")
		}
		metrics_step_end(session, .Prefill, step, 0, len(prompt_ids))
	} else if session.lfm_dflash2 != nil {
		engine := session.engine.(^Lfm3_Vk_Engine)
		prompt_u32 := make([]u32, len(prompt_ids))
		defer delete(prompt_u32)
		for token, idx in prompt_ids {
			prompt_u32[idx] = u32(token)
		}
		dflash2_logits = make([]f32, session_vocab_size(session))
		step := metrics_step_begin(session, .Prefill)
		session.lfm_dflash2.fixed_size = !option_flag_enabled_by_default(&options, SPEC_GATE_OPTION)
		vk_check(model.lfm3_vk_dflash2_prefill(&engine.exec, session.lfm_dflash2, prompt_u32, dflash2_logits), "DFlash2 prefill")
		metrics_step_end(session, .Prefill, step, 0, len(prompt_ids))
		logits = dflash2_logits
	} else {
		logits = prefill_tokens(session, prompt_ids, 0)
	}
	if freeze_residency_requested(&options) {
		freeze_residency(session)
	}
	prefill_done := time.tick_now()
	prefill_seconds := time.duration_seconds(time.tick_diff(started, prefill_done))
	position := len(prompt_ids)

	history: [dynamic]i32
	defer delete(history)
	append(&history, ..prompt_ids)

	// `pending` carries the next device argmax and `queue` holds unread
	// tokens from a chained LFM3 submission or a verified Qwen4 round.
	device_greedy := greedy_on_device(session, params)
	chain: Greedy_Chain
	if device_greedy && !profile && !prompt_lookup.ready && !use_dflash2 {
		greedy_chain_open(&chain, session)
	}
	defer greedy_chain_close(&chain, session)
	queue: [max(model.DFLASH_BLOCK, model.DFLASH2_MAX_BLOCK, model.LFM3_VK_CHAIN_MAX_STEPS, model.QWEN4_VK_SPEC_MAX_DRAFT_MTP + 1)]i32
	queue_len, queue_head := 0, 0
	stop_tokens := [2]i32{session.tokenizer.config.eos_id, im_end if chat else -1}
	pending: i32 = -1
	recovery_used := false
	generated := 0
	ttft_seconds := 0.0
	tg_started := time.tick_now()
	for generated < max_tokens {
		next := pending
		if next < 0 {
			next = model.sample(&sampler, logits, history[:])
		}
		pending = -1
		if next < 0 {
			break
		}
		if generated == 0 {
			ttft_seconds = seconds_since(started)
			tg_started = time.tick_now()
		}
		generated += 1
		append(&history, next)
		if next == session.tokenizer.config.eos_id || (chat && next == im_end) {
			break
		}
		piece, piece_err := tokenizer.decode_token(&session.tokenizer, next)
		if piece_err == .None {
			fmt.print(piece)
			delete(piece)
		}
		if position >= session.ctx || generated >= max_tokens {
			break
		}
		if spec.ready || chain.ready || prompt_lookup.ready || use_dflash {
			if queue_head >= queue_len {
				limit := min(len(queue), max_tokens - generated, session.ctx - position)
				if session.lfm_cpu_dflash2 != nil {
					step := metrics_step_begin(session, .Decode)
					queue_len, _ = model.lfm3_cpu_dflash2_round(
						session.lfm_cpu_dflash2, next, position, queue[:limit], stop_tokens[:], &sampler, history[:],
					)
					if queue_len == 0 {
						fail("CPU DFlash2 verification failed")
					}
					metrics_step_end(session, .Decode, step, position, queue_len)
				} else if session.lfm_dflash2 != nil {
					engine := session.engine.(^Lfm3_Vk_Engine)
					step := metrics_step_begin(session, .Decode)
					spec_sampler, spec_history := spec_sampling_args(device_greedy, &sampler, history[:])
					written, _, err := model.lfm3_vk_dflash2_round(
						&engine.exec, session.lfm_dflash2, next, position, queue[:limit], stop_tokens[:],
						spec_sampler, spec_history,
					)
					vk_check(err, "DFlash2 verify")
					metrics_step_end(session, .Decode, step, position, written)
					queue_len = written
				} else if use_dflash {
					step := metrics_step_begin(session, .Decode)
					queue_len = session_dflash_round(session, next, queue[:limit], stop_tokens[:])
					if queue_len == 0 {
						fail("DFlash verification failed")
					}
					metrics_step_end(session, .Decode, step, position, queue_len)
				} else if spec.ready {
					if generated == 1 {
						if begin_err := model.qwen4_vk_spec_begin(&spec, prompt_ids, next); begin_err != .None {
							fail(fmt.tprintf("cannot start Qwen4 MTP decode: %s", model.qwen4_vk_spec_error_string(begin_err)))
						}
					}
					spec_sampler, spec_history := spec_sampling_args(device_greedy, &sampler, history[:])
					queue_len = greedy_mtp_round(&spec, session, spec_engine, history[:], position, queue[:limit], stop_tokens[:], &recovery_used, vision.input, spec_sampler, spec_history)
				} else if prompt_lookup.ready {
					if generated == 1 {
						vk_check(model.lfm3_vk_spec_begin(&draft_engine.exec, &prompt_lookup, prompt_ids, next), "start prompt lookup")
					}
					step := metrics_step_begin(session, .Decode)
					spec_sampler, spec_history := spec_sampling_args(device_greedy, &sampler, history[:])
					written, _, err := model.lfm3_vk_spec_round(
						&draft_engine.exec, &prompt_lookup, next, position, queue[:limit], stop_tokens[:], &draft_stats,
						spec_sampler, spec_history,
					)
					vk_check(err, "verify prompt lookup")
					metrics_step_end(session, .Decode, step, position, written)
					queue_len = written
				} else {
					queue_len = greedy_chain_run(&chain, session, next, position, queue[:min(chain.steps, limit)])
				}
				queue_head = 0
			}
			pending = queue[queue_head]
			queue_head += 1
		} else if device_greedy {
			step := metrics_step_begin(session, .Decode)
			if engine, ok := session.engine.(^Qwen4_Vk_Engine); ok {
				pending = greedy_qwen4_step(session, engine, history[:], position, &recovery_used, vision.input)
			} else {
				pending = session_greedy_token(session, next, position)
			}
			metrics_step_end(session, .Decode, step, position, 1)
		} else {
			step := metrics_step_begin(session, .Decode)
			logits = session_forward_token(session, next, position)
			metrics_step_end(session, .Decode, step, position, 1)
		}
		position += 1
		// A long generation must not accumulate temp allocations from any helper
		// it calls; nothing in the loop borrows temp memory across iterations.
		free_all(context.temp_allocator)
	}
	fmt.println()

	generation_seconds := seconds_since(tg_started)
	if token_path := option_string(&options, "token-ids", ""); token_path != "" {
		payload, marshal_err := json.marshal(history[len(prompt_ids):])
		if marshal_err != nil {
			fail("cannot encode generated token IDs")
		}
		defer delete(payload)
		if write_err := os.write_entire_file(token_path, payload); write_err != nil {
			fail(fmt.tprintf("cannot write generated token IDs to %s: %v", token_path, write_err))
		}
	}
	if profile {
		session_print_profile(session)
	}
	if engine, ok := session.engine.(^Qwen4_Vk_Engine); ok && engine.exec.verify_route {
		counters := engine.exec.counters
		fmt.eprintfln("route check: %d of %d MoE blocks (%.2f%%) chose a different top-k set than the F32 CPU router",
			counters.route_mismatches, counters.route_checks, 100*f64(counters.route_mismatches)/f64(max(counters.route_checks, 1)))
	}
	if spec.ready {
		fmt.eprintln(mtp_acceptance_summary(&spec.stats, model.qwen4_vk_spec_vram_delta_bytes(&spec)))
		fmt.eprintfln("MTP gate: %s", model.qwen4_vk_spec_gate_summary(&spec, context.temp_allocator))
		fmt.eprintfln("MTP rounds: %s", model.qwen4_vk_spec_round_summary(&spec, context.temp_allocator))
	}
	if use_dflash2 {
		stats := session.lfm_cpu_dflash2 != nil ? session.lfm_cpu_dflash2.stats : session.lfm_dflash2.stats
		fmt.eprintfln("DFlash2: %d accepted, %d rounds, %.2f tokens/round",
			stats.accepted, stats.steps, stats.avg_tokens_per_step)
		if session.lfm_dflash2 != nil && metrics.enabled {
			fmt.eprintfln("DFlash2 stages: %s", model.lfm3_vk_dflash2_profile_summary(session.lfm_dflash2.profile))
		}
	} else if use_dflash {
		fmt.eprintfln("DSpark: %d/%d drafts accepted (%.1f%%)", session.dflash.accepted, session.dflash.drafted,
			100*f64(session.dflash.accepted)/f64(max(1, session.dflash.drafted)))
	}
	if prompt_lookup.ready {
		fmt.eprintfln("Prompt lookup: %d/%d drafts accepted (%.1f%%), %d steps, %.2f tokens/step",
			draft_stats.accepted, draft_stats.drafted, 100 * draft_stats.acceptance_rate, draft_stats.steps, draft_stats.avg_tokens_per_step)
		fmt.eprintfln("Prompt lookup gate: %s", model.lfm3_vk_spec_gate_summary(&prompt_lookup, context.temp_allocator))
	}
	metrics_finish(session, "run", len(prompt_ids), cache_before, cache_at_capture)
	if session.has_projector {
		model_load_ms := max(session.load_seconds - session.mmproj_load_seconds, 0) * 1000.0
		fmt.eprintfln(
			"load: model %.1f ms | mmproj %.1f ms | total %.1f ms",
			model_load_ms,
			session.mmproj_load_seconds * 1000.0,
			session.load_seconds * 1000.0,
		)
	} else {
		fmt.eprintfln("load: %.1f ms", session.load_seconds * 1000.0)
	}
	if len(vision.encoded) > 0 {
		label, noun := "vision", len(vision.encoded) == 1 ? "image" : "images"
		if len(options.audios) > 0 {
			label, noun = "audio", len(vision.encoded) == 1 ? "clip" : "clips"
		}
		fmt.eprintfln(
			"%s: %d %s (%d tok) | decode %.1f ms | encode %.1f ms | total %.1f ms",
			label,
			len(vision.encoded),
			noun,
			vision.image_tokens,
			vision.decode_seconds * 1000.0,
			vision.encode_seconds * 1000.0,
			(vision.decode_seconds + vision.encode_seconds) * 1000.0,
		)
	}
	report_stats(
		fmt.tprintf("run [%s]", session_device_name(session)),
		len(prompt_ids),
		prefill_seconds,
		max(generated - 1, 0),
		generation_seconds,
		ttft_seconds,
	)
}

// parse_mtp_option reads `--mtp` as the number of draft tokens per step.
// Absent or 0 disables MTP; 1..=QWEN4_VK_SPEC_MAX_DRAFT_MTP enables it.
@(private)
parse_mtp_option :: proc(options: ^Options) -> (drafts: int, failure: string) {
	return parse_draft_count(options, "mtp", model.QWEN4_VK_SPEC_MAX_DRAFT_MTP)
}

@(private)
parse_draft_count :: proc(options: ^Options, name: string, maximum: int) -> (drafts: int, failure: string) {
	value, found := options.named[name]
	if !found {
		return 0, ""
	}
	parsed, ok := strconv.parse_int(value)
	if !ok {
		return 0, fmt.tprintf("option --%s needs an integer, got %q", name, value)
	}
	if parsed < 0 || parsed > maximum {
		return 0, fmt.tprintf("option --%s must be between 0 and %d, got %d", name, maximum, parsed)
	}
	return parsed, ""
}

@(private)
option_mtp_drafts :: proc(options: ^Options) -> int {
	drafts, failure := parse_mtp_option(options)
	if failure != "" {
		fail(failure)
	}
	return drafts
}

// greedy_decode_params reports whether `params` make the sampler a plain argmax:
// the temperature disables sampling and no repeat penalty rewrites the logits.
@(private)
greedy_decode_params :: proc(params: model.Sampler_Params) -> bool {
	temp := params.temp
	if !(temp <= 0 || math.is_nan(temp) || math.is_inf(temp)) {
		return false
	}
	penalty := params.repeat_penalty
	penalty_off :=
		penalty <= 0 || penalty == 1 || math.is_nan(penalty) || math.is_inf(penalty) || params.repeat_last_n == 0
	return penalty_off
}

// spec_sampling_args keeps the zero-readback argmax fast path (nil sampler and
// history) for greedy decodes, and forwards both for sampled speculation.
@(private)
spec_sampling_args :: proc(
	device_greedy: bool,
	sampler: ^model.Sampler,
	history: []i32,
) -> (spec_sampler: ^model.Sampler, spec_history: []i32) {
	if device_greedy {
		return nil, nil
	}
	return sampler, history
}

// greedy_on_device reports whether decode can take the device argmax path: an
// LFM3, Inkling2 or Qwen4 Vulkan session with greedy sampling settings.
@(private)
greedy_on_device :: proc(session: ^Session, params: model.Sampler_Params) -> bool {
	on_gpu := false
	#partial switch engine in session.engine {
	case ^Lfm3_Vk_Engine, ^Qwen4_Vk_Engine, ^Inkling2_Vk_Engine:
		on_gpu = true
	}
	return on_gpu && greedy_decode_params(params)
}

// Greedy_Chain is the multi-step greedy decode of an LFM3 Vulkan session: the
// device objects of `model.LFM3_Vk_Chain` plus the chain depth the session's
// execution profile allows per submission. A chain that failed to open stays
// not ready and the caller keeps the step-by-step path.
Greedy_Chain :: struct {
	chain: model.LFM3_Vk_Chain,
	steps: int,
	ready: bool,
}

// greedy_chain_open builds the chain on an LFM3 Vulkan session. Any other
// engine, or a chain that cannot be built (a missing shader, say), leaves it
// not ready, which only costs the step path's host gap.
@(private)
greedy_chain_open :: proc(chain: ^Greedy_Chain, session: ^Session) {
	chain^ = {}
	engine, on_gpu := session.engine.(^Lfm3_Vk_Engine)
	if !on_gpu {
		return
	}
	if err := model.lfm3_vk_chain_init(&engine.exec, &chain.chain); err != .None {
		fmt.eprintfln("note: greedy chain unavailable (%s); decoding one step per submission", model.lfm3_vk_error_string(err))
		return
	}
	chain.steps = model.lfm3_vk_chain_steps(session.exec_profile)
	chain.ready = true
}

// greedy_chain_close releases the chain's device objects; a chain that never
// opened closes as a no-op.
@(private)
greedy_chain_close :: proc(chain: ^Greedy_Chain, session: ^Session) {
	if engine, on_gpu := session.engine.(^Lfm3_Vk_Engine); on_gpu {
		model.lfm3_vk_chain_destroy(&engine.exec, &chain.chain)
	}
	chain^ = {}
}

// greedy_chain_run greedily decodes `len(out)` tokens after `token` at
// `position`, in submissions of at most `chain.steps` decode steps, and returns
// how many it produced. The token at out[i] is the argmax after the forward at
// position + i, the same stream `session_greedy_token` would produce.
@(private)
greedy_chain_run :: proc(chain: ^Greedy_Chain, session: ^Session, token: i32, position: int, out: []i32) -> int {
	engine := session.engine.(^Lfm3_Vk_Engine)
	step := metrics_step_begin(session, .Decode)
	generated, err := model.lfm3_vk_forward_greedy_chain(
		&engine.exec,
		&chain.chain,
		token,
		position,
		out,
		max_steps = chain.steps,
	)
	vk_check(err, "chained decode")
	if generated != len(out) {
		fail(fmt.tprintf("chained decode produced %d of %d tokens", generated, len(out)))
	}
	metrics_step_end(session, .Decode, step, position, generated)
	return generated
}

@(private)
begin_qwen4_recovery :: proc(
	session: ^Session,
	history: []i32,
	position: int,
	used: ^bool,
	err: model.Qwen4_Vk_Hybrid_Error,
	spec: ^model.Qwen4_Vk_Spec_State = nil,
	spec_err: model.Qwen4_Vk_Spec_Error = .None,
) -> (prefix: []i32, ok: bool) {
	if used^ || position <= 0 || len(history) != position + 1 {
		return nil, false
	}
	if spec != nil {
		if !spec.ready || !((spec_err == .Hybrid && err == .Non_Finite_Logits) ||
		   (spec_err == .Mtp && spec.last_mtp_err == .Non_Finite_Logits)) {
			return nil, false
		}
		fmt.eprintfln("Warning: Qwen4 MTP round at position %d had non-finite logits. Replaying %d confirmed tokens. Plain greedy decode will continue without MTP.", position, len(history))
		fmt.eprintln(mtp_acceptance_summary(&spec.stats, model.qwen4_vk_spec_vram_delta_bytes(spec)))
		model.qwen4_vk_spec_destroy(spec)
	} else if err != .Non_Finite_Logits {
		return nil, false
	} else {
		fmt.eprintfln("Warning: Qwen4 decode at position %d had non-finite logits. Replaying %d confirmed tokens.", position, len(history))
	}
	used^ = true
	session_reset(session)
	return history[:position], true
}

@(private)
replay_qwen4_step :: proc(
	session: ^Session,
	prefix: []i32,
	token: i32,
	vision: model.Multimodal_Input,
	sampler: ^model.Sampler = nil,
	history: []i32 = nil,
) -> i32 {
	if len(vision.tokens) > 0 {
		if _, ok := session_forward_multimodal(session, vision, false); !ok {
			fail("cannot replay the image prompt")
		}
	}
	chunk := session_prefill_chunk(session)
	for start := len(vision.tokens); start < len(prefix); start += chunk {
		session_forward_tokens(session, prefix[start:min(start+chunk, len(prefix))], start, false)
	}
	if sampler != nil {
		logits := session_forward_token(session, token, len(prefix))
		next := model.sample(sampler, logits, history)
		if next < 0 {
			fail("Qwen4 recovery produced non-finite logits")
		}
		return next
	}
	return session_greedy_token(session, token, len(prefix))
}

@(private)
greedy_qwen4_step :: proc(
	session: ^Session, engine: ^Qwen4_Vk_Engine, history: []i32, position: int, used: ^bool, vision: model.Multimodal_Input = {},
) -> i32 {
	token := history[position]
	next, err := model.qwen4_vk_hybrid_forward_token_argmax(
		&session.qwen4, &engine.state, &engine.scratch, &engine.pool, &engine.exec, token, position,
	)
	if err != .None {
		if prefix, recover := begin_qwen4_recovery(session, history, position, used, err); recover {
			return replay_qwen4_step(session, prefix, token, vision)
		}
		qwen4_vk_check(err, "decode", &engine.exec)
	}
	return next
}

@(private)
greedy_mtp_round :: proc(
	spec: ^model.Qwen4_Vk_Spec_State,
	session: ^Session,
	engine: ^Qwen4_Vk_Engine,
	history: []i32,
	position: int,
	out, stop_tokens: []i32,
	used: ^bool,
	vision: model.Multimodal_Input = {},
	sampler: ^model.Sampler = nil,
	spec_history: []i32 = nil,
) -> int {
	step := metrics_step_begin(session, .Decode)
	drafted := spec.stats.mtp_drafted
	accepted := spec.stats.mtp_accepted
	verify_ns := spec.stats.verify_ns
	token := history[position]
	written, err := model.qwen4_vk_spec_round(spec, &engine.scratch, &engine.pool, token, out, stop_tokens, sampler, spec_history)
	if err != .None {
		if prefix, recover := begin_qwen4_recovery(session, history, position, used, spec.last_hybrid_err, spec, err); recover {
			out[0] = replay_qwen4_step(session, prefix, token, vision, sampler, spec_history)
			metrics_step_end(session, .Decode, step, position, 1)
			return 1
		}
		qwen4_vk_check(spec.last_hybrid_err, "speculative decode")
		if spec.last_mtp_err != .None {
			fail(fmt.tprintf("Qwen4 MTP draft failed: %s", model.qwen4_mtp_vk_error_string(spec.last_mtp_err)))
		}
		fail(fmt.tprintf("Qwen4 speculative decode failed: %s", model.qwen4_vk_spec_error_string(err)))
	}
	metrics_step_end(session, .Decode, step, position, written)
	if engine.exec.profile_enabled {
		fmt.eprintfln("MTP pos %d, accepted %d/%d, verify %.3f ms, emitted %d", position,
			spec.stats.mtp_accepted-accepted, spec.stats.mtp_drafted-drafted, f64(spec.stats.verify_ns-verify_ns)/1e6, written)
	}
	return written
}

mtp_acceptance_summary :: proc(stats: ^model.Qwen4_Vk_Spec_Stats, buffer_bytes: u64) -> string {
	return fmt.tprintf(
		"MTP: %d/%d drafts accepted, %d paused steps, %.1f MiB of buffers including rollback\n"+
		"MTP verified: %d/%d drafts accepted, %d skipped",
		stats.mtp_accepted, stats.mtp_drafted, stats.paused_steps, f64(buffer_bytes)/(1<<20),
		stats.mtp_accepted, model.qwen4_vk_spec_mtp_verified(stats), stats.mtp_skipped,
	)
}

// prefill_tokens feeds `tokens` through the model in batches of at most the
// session's prefill chunk, so a long prompt never asks for more activation rows
// than the engine was sized for and a balanced run never holds the GPU for more
// than a few milliseconds in one submission. Logits are only computed for the
// final token.
@(private)
prefill_tokens :: proc(session: ^Session, tokens: []i32, start_pos: int) -> (logits: []f32) {
	position := start_pos
	chunk := session_prefill_chunk(session)
	for position < start_pos + len(tokens) {
		taken := min(chunk, start_pos + len(tokens) - position)
		last := position + taken == start_pos + len(tokens)
		step := metrics_step_begin(session, .Prefill)
		logits = session_forward_tokens(session, tokens[position - start_pos:][:taken], position, last)
		metrics_step_end(session, .Prefill, step, position, taken)
		position += taken
	}
	return logits
}

// parse_token_ids splits a comma separated id list.
@(private)
parse_token_ids :: proc(text: string) -> []i32 {
	ids := make([dynamic]i32, context.allocator)
	start := 0
	for index in 0 ..= len(text) {
		if index < len(text) && text[index] != ',' {
			continue
		}
		piece := strings.trim_space(text[start:index])
		start = index + 1
		if len(piece) == 0 {
			continue
		}
		value, ok := strconv.parse_int(piece)
		if !ok {
			fail(fmt.tprintf("token id %q is not an integer", piece))
		}
		append(&ids, i32(value))
	}
	return ids[:]
}

// FREEZE_RESIDENCY_OPTION stops expert promotions once the prompt is
// prefilled, so generation no longer depends on when asynchronous uploads
// finish. With `TERNSHIFT_NO_DISK_CACHE=1` (no saved heat profile) repeated
// runs then produce the same token IDs. `TERNSHIFT_FREEZE_RESIDENCY=1` has the
// same effect.
FREEZE_RESIDENCY_OPTION :: "freeze-residency"

@(private)
freeze_residency_requested :: proc(options: ^Options) -> bool {
	return option_flag(options, FREEZE_RESIDENCY_OPTION) ||
		os.get_env("TERNSHIFT_FREEZE_RESIDENCY", context.temp_allocator) != ""
}

// freeze_residency drains in-flight promotions and turns the promotion
// policy off on a Qwen4 Vulkan engine; other backends have nothing to freeze.
@(private)
freeze_residency :: proc(session: ^Session) {
	if engine, ok := session.engine.(^Qwen4_Vk_Engine); ok {
		model.qwen4_vk_hybrid_set_freeze_promotions(&engine.exec, true)
		fmt.eprintfln(
			"residency frozen: slabs %d, map %016x",
			engine.exec.residency.used_slabs,
			residency_map_hash(engine.exec.residency.slab_for_expert),
		)
	}
}

// residency_map_hash fingerprints a Qwen4 expert slab placement (one i32
// slab index per expert) so benchmark harnesses can verify that two runs
// froze the identical map. The same FNV-1a hash the spec bench prints for
// its warmed placement.
@(private)
residency_map_hash :: proc(slab_for_expert: []i32) -> u64 {
	return hash.fnv64a(slice.to_bytes(slab_for_expert))
}
