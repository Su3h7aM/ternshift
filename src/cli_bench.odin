package main

import "core:fmt"
import "core:math"
import "core:os"
import "core:time"
import model "./model"
import tokenizer "./tokenizer"
import tracy "./tracy"
import vk "./vk"

// BENCH_DEFAULT_PRIO is the priority of a benchmark: other programs must not
// slow it, and the usage text says so.
BENCH_DEFAULT_PRIO :: "high"

@(private)
BENCH_CORPUS :: string(#load("../testdata/baselines/ppl_corpus.txt"))

// command_perplexity scores a text file the way llama-perplexity does: split the
// token stream into chunks of `--ctx`, decode each chunk from a clean state, and
// score the second half of the window against the tokens that follow it.
//
// The first `ctx/2` positions of a chunk are context only, so the reported value
// is `exp(sum(-log p) / count)` over `ctx - ctx/2 - 1` predictions per chunk. That
// is exactly the reference protocol, which is why the number is comparable to the
// llama.cpp baseline.
command_perplexity :: proc(args: []string) {
	options := options_parse(
		args,
		[]string{"file", "ctx", "chunks", "threads", "device", "prio", "save-logits", "kld", FREEZE_RESIDENCY_OPTION, NGRAM_OPTION, "cache-type-k", "cache-type-v", KV_RAM_OPTION, VRAM_LIMIT_OPTION, RAM_LIMIT_OPTION},
	)
	defer options_destroy(&options)
	path := model_path(&options)

	corpus_path := option_string(&options, "file", "")
	if corpus_path == "" {
		fail("perplexity needs --file")
	}
	ctx := option_int(&options, "ctx", 512)
	chunks := option_int(&options, "chunks", 3)
	threads := option_threads(&options)
	device := option_device(&options)
	prio := option_prio(&options, BENCH_DEFAULT_PRIO)
	if ctx < 8 {
		fail("--ctx must be at least 8")
	}
	if chunks <= 0 {
		fail("--chunks must be positive")
	}

	text, read_err := os.read_entire_file(corpus_path, context.allocator)
	if read_err != nil {
		fail(fmt.tprintf("cannot read %s: %v", corpus_path, read_err))
	}
	defer delete(text, context.allocator)

	// The scored half of each chunk needs that many all-rows logits on Vulkan;
	// the CPU path needs no such sizing and ignores `score_batch`.
	session, opened := open_session(
		path, ctx, threads, device, prio,
		score_batch = ctx - ctx / 2,
		ngram_path = option_string(&options, NGRAM_OPTION, ""),
		options = session_options(&options),
	)
	if !opened {
		os.exit(1)
	}
	defer destroy_session(session)
	// `--freeze-residency` keeps the expert placement the engine loaded (from
	// the saved heat profile) for the whole run, so repeated runs score the
	// same experts on the same device and give the same perplexity.
	if freeze_residency_requested(&options) {
		freeze_residency(session)
	}
	// The window must fit the context the engine was actually sized for, which
	// is `--ctx` clamped to the model's trained context.
	if ctx > session.ctx {
		fail(fmt.tprintf("--ctx %d exceeds the model context of %d positions", ctx, session.ctx))
	}

	ids, encode_err := tokenizer.encode(&session.tokenizer, string(text), true)
	if encode_err != .None {
		fail("cannot tokenize the corpus")
	}
	defer delete(ids)

	evaluated := ctx - ctx/2 - 1
	if evaluated <= 0 {
		fail("--ctx is too small to score any token")
	}
	quality: Quality_State
	quality_begin(&quality, option_string(&options, "save-logits", ""), option_string(&options, "kld", ""), {
		vocab = u32(session_vocab_size(session)), ctx = u32(ctx), chunks = u32(chunks),
		tokens_hash = quality_tokens_hash(ids[:min(len(ids), chunks*ctx)]),
	})
	started := time.tick_now()
	acc, squared, wanted := perplexity_eval(session, ids, ctx, chunks, &quality)
	wall := seconds_since(started)
	if wanted == 0 {
		fail(fmt.tprintf("the corpus tokenizes to %d tokens, fewer than one --ctx chunk", len(ids)))
	}
	if wanted < chunks {
		fmt.eprintfln(
			"perplexity: only %d whole chunks fit in %d tokens, evaluating %d",
			len(ids)/ctx,
			len(ids),
			wanted,
		)
	}

	mean := acc.sum_loss/f64(acc.count)
	variance := squared/f64(acc.count) - mean*mean
	sigma: f64 = 0
	if variance > 0 && acc.count > 1 {
		sigma = math.sqrt(variance/f64(acc.count - 1))
	}
	ppl := model.ppl(&acc)
	fmt.eprintfln(
		"perplexity: %s [%s], tokens %d, chunks %d, ctx %d",
		file_stem(path),
		session_device_name(session),
		len(ids),
		wanted,
		ctx,
	)
	fmt.printfln("PPL %.4f +/- %.5f (%d tokens, %.2f s, Peak RSS %.0f MiB)", ppl, sigma*ppl, acc.count, wall, peak_rss_mib())
	quality_finish(&quality)
}

// perplexity_eval scores the second half of each complete context window and
// returns token losses for the CLI's uncertainty report and quality gate.
perplexity_eval :: proc(
	session: ^Session,
	ids: []i32,
	ctx, chunks: int,
	quality: ^Quality_State = nil,
) -> (acc: model.Perplexity_Acc, squared: f64, wanted: int) {
	usable := len(ids)/ctx
	if usable == 0 {
		return {}, 0, 0
	}
	wanted = min(chunks, usable)

	// One token row per scored position, reused across chunks.
	vocab := session_vocab_size(session)
	context_only := ctx/2
	evaluated := ctx - context_only - 1
	out := make([]f32, (ctx - context_only)*vocab)
	defer delete(out)

	for chunk in 0 ..< wanted {
		base := chunk*ctx
		session_reset(session)
		session_forward_tokens(session, ids[base:base + context_only], 0, false)
		session_forward_all_logits(session, ids[base + context_only:base + ctx], context_only, out)
		for index in 0 ..< evaluated {
			target := ids[base + context_only + index + 1]
			row := out[index*vocab:(index + 1)*vocab]
			loss := model.cross_entropy_loss(row, target)
			if quality != nil {
				quality_observe(quality, row)
			}
			model.add(&acc, loss)
			squared += loss*loss
		}
		fmt.eprintfln("perplexity: chunk %d PPL %.4f (%d tokens)", chunk + 1, model.ppl(&acc), acc.count)
	}
	return acc, squared, wanted
}

@(private)
bench_options :: proc(args: []string) -> Options {
	return options_parse(
		args,
		[]string{
			"pp", "tg", "file", "slab-limit", "threads", "reps", "device", "prio",
			VRAM_LIMIT_OPTION, RAM_LIMIT_OPTION,
			NGRAM_OPTION,
			"temp", "top-k", "top-p", "repeat-penalty", "repeat-last-n", "seed",
			"cache-type-k", "cache-type-v", KV_RAM_OPTION, "draft-model", DRAFT_STEPS_OPTION, DRAFT_TREE_OPTION,
			FREEZE_RESIDENCY_OPTION, "mtp", "draft",
			SPEC_GATE_OPTION, ADAPTIVE_DEPTH_OPTION, RESERVE_MTP_OPTION,
			"mtp-active", "mtp-resident",
			"quants", "formats", "iters", "shape-rows", "shape-cols", "expert-rows", "json",
		},
	)
}

// bench_sampler_params reads the sampling flags with the defaults of `run`. A
// temperature of zero and no repeat penalty keep the greedy benchmark path.
@(private)
bench_sampler_params :: proc(options: ^Options) -> model.Sampler_Params {
	return model.Sampler_Params {
		temp           = option_f32(options, "temp", 0),
		top_k          = i32(option_int(options, "top-k", 50)),
		top_p          = option_f32(options, "top-p", 1.0),
		repeat_penalty = option_f32(options, "repeat-penalty", 1.0),
		repeat_last_n  = i32(option_int(options, "repeat-last-n", 64)),
		seed           = option_u64(options, "seed", 1),
	}
}

// command_bench measures prompt processing and continuation throughput over
// `--reps` timed runs. The prompt is a token prefix of the bundled text corpus.
//
// TTFT is measured, not derived: the clock starts before the prompt batch and
// stops once the first output token has been selected from the logits of the
// last prompt position. That is the same latency `run` reports, so the two
// numbers are comparable; it is also why TTFT is printed separately from the
// per-token decode rate, which the old pp+mean-decode estimate conflated.
//
// On the Vulkan backend the prompt goes through the batched forward and each
// decode step through the argmax fast path. One untimed pass runs first so the
// timed reps see the GPU's warm clocks. `VRAM Δ` is the device memory the model
// load adds, read from the amdgpu counter in sysfs when it exists.
command_bench :: proc(args: []string) -> int {
	options := bench_options(args)
	defer options_destroy(&options)
	if option_flag(&options, "quants") {
		if len(options.positional) != 0 {
			fail("bench --quants takes no model file")
		}
		return quant_bench_command(&options)
	}
	for option in ([5]string{"formats", "iters", "shape-rows", "shape-cols", "expert-rows"}) {
		if option in options.named {
			fail(fmt.tprintf("--%s is only valid with --quants", option))
		}
	}
	if option_flag(&options, "json") {
		fail("--json is only valid with --quants")
	}
	path := model_path(&options)

	prompt_tokens := option_int(&options, "pp", 512)
	gen_tokens := option_int(&options, "tg", 128)
	slab_limit := option_slab_limit(&options)
	threads := option_threads(&options)
	reps := option_int(&options, "reps", 3)
	device := option_device(&options)
	prio := option_prio(&options, BENCH_DEFAULT_PRIO)
	params := bench_sampler_params(&options)
	sampling := !model.sampler_is_greedy(params)
	mtp_drafts, mtp_auto := option_mtp_drafts_auto(&options)
	draft_path, use_dflash := options.named["draft-model"]
	if use_dflash && (draft_path == "" || mtp_drafts > 0 || "draft" in options.named) {
		fail("--draft-model requires a path and cannot be combined with --draft or --mtp")
	}
	draft_max := max(model.LFM3_VK_SPEC_MAX_M - 1, model.QWEN4_VK_SPEC_MAX_DRAFT_NGRAM)
	drafts, draft_failure := parse_draft_count(&options, "draft", draft_max)
	if draft_failure != "" {
		fail(draft_failure)
	}
	spec_gate := option_flag_enabled_by_default(&options, SPEC_GATE_OPTION)
	adaptive_depth := option_flag(&options, ADAPTIVE_DEPTH_OPTION)
	if mtp_auto && adaptive_depth {
		fail("--mtp auto cannot be combined with --adaptive-depth")
	}
	if mtp_auto && !spec_gate {
		fail("--mtp auto requires the SpecGate (remove --spec-gate=off)")
	}
	reserve_mtp := option_flag(&options, RESERVE_MTP_OPTION)
	mtp_active := option_int(&options, "mtp-active", 0)
	mtp_resident := option_int(&options, "mtp-resident", 0)
	// Qwen4 routes its top-8 experts; the drafter cannot send more than that
	// to the bank (`qwen4_mtp_gpu_configure` checks the loaded model's top-k).
	if mtp_active < 0 || mtp_active > 8 || mtp_resident < 0 || mtp_resident > 256 {
		fail("--mtp-active must be 0..8 and --mtp-resident 0..256")
	}
	if tracy.windowed() {
		// The windows are in the first run. More runs, or a warm-up, only take time.
		reps = 1
	}
	if prompt_tokens <= 0 || gen_tokens < 0 || reps <= 0 {
		fail("--pp and --reps must be positive and --tg must not be negative")
	}
	if gen_tokens > max(int)-prompt_tokens {
		fail("--pp plus --tg overflows the context size")
	}

	vram_before, vram_known := vram_used_bytes()
	session, opened := open_session(
		path, prompt_tokens + gen_tokens, threads, device, prio,
		qwen4_mtp = mtp_drafts > 0,
		qwen4_mtp_reserve = reserve_mtp || drafts > 0,
		qwen4_mtp_resident = mtp_resident,
		qwen4_slab_limit = slab_limit,
		draft_path = draft_path,
		ngram_path = option_string(&options, NGRAM_OPTION, ""),
		options = session_options(&options),
	)
	if !opened {
		os.exit(1)
	}
	defer destroy_session(session)
	if use_dflash && session.arch == .Inkling2 && sampling {
		fail("--draft-model on Inkling2 requires greedy decoding (--temp 0)")
	}
	sampler: model.Sampler
	sampler_ptr: ^model.Sampler = nil
	if sampling {
		allocated, sampler_err := model.sampler_init(params, session_vocab_size(session))
		if sampler_err != .None {
			fail("cannot allocate the sampler")
		}
		sampler = allocated
		sampler_ptr = &sampler
	}
	defer if sampler_ptr != nil {
		model.sampler_destroy(&sampler)
	}
	if engine, gpu := session.engine.(^Inkling2_Vk_Engine); gpu {
		fmt.eprintfln("bench: Inkling2 budget %d MiB, dense %d MiB, state and staging %d MiB, stream %d MiB, experts %d MiB",
			engine.budget>>20, engine.dense_bytes>>20, engine.state_bytes>>20, engine.stream_bytes>>20, engine.expert_bytes>>20)
		if engine.dflash_ready {
			draft := &engine.dflash
			fmt.eprintfln("bench: DSpark ctx %d, %d bytes included in state (weights %d, KV %d, contexts and scratch %d)",
				draft.capacity, draft.vram_bytes, draft.weight_bytes, draft.kv_bytes, draft.vram_bytes-draft.weight_bytes-draft.kv_bytes)
		}
	}
	if engine, hybrid := session.engine.(^Qwen4_Vk_Engine); hybrid {
		fmt.eprintfln("bench: Qwen4 expert slabs %d, preloaded %d", len(engine.exec.slabs), model.residency_stats(&engine.exec.residency).used_slabs)
	}

	// Speculative drafting is opt-in. Qwen4 uses blk.40 MTP and/or its
	// n-gram drafter through the shared verifier; LFM3 --draft uses the
	// prompt-lookup drafter. Bind the chosen state before the first prefill so
	// the MTP drafter's KV prefill hook sees the prompt too.
	spec_ctx: Bench_Spec
	qwen_spec: model.Qwen4_Vk_Spec_State
	defer model.qwen4_vk_spec_destroy(&qwen_spec)
	mtp_weights: model.Qwen4_Mtp_Weights
	defer model.qwen4_mtp_weights_destroy(&mtp_weights)
	lfm_spec: model.LFM3_Vk_Spec_State
	defer model.lfm3_vk_spec_destroy(&lfm_spec)
	lfm_stats: model.Spec_Stats
	spec_active := false
	switch session.arch {
	case .Inkling2:
		if mtp_drafts > 0 || drafts > 0 {
			fail("Inkling2 benchmarks support plain decode or --draft-model")
		}
	case .Qwen4:
		if mtp_drafts > 0 || drafts > 0 {
			engine, on_gpu := session.engine.(^Qwen4_Vk_Engine)
			if !on_gpu || !engine.exec.trunk_enabled {
				fail("--mtp and Qwen4 --draft need the Qwen4 Vulkan trunk")
			}
			opts: model.Qwen4_Vk_Spec_Options
			mtp_arg: ^model.Qwen4_Mtp_Weights = nil
			if mtp_drafts > 0 {
				parent_fitq := &session.qwen4.fitq if session.qwen4.is_fitq else nil
				weights, load_err := model.qwen4_mtp_weights_load(session.file, session.qwen4.cfg, parent_fitq = parent_fitq)
				if load_err != .None {
					fail(fmt.tprintf("cannot load Qwen4 MTP weights: %s", model.qwen4_error_string(load_err)))
				}
				mtp_weights = weights
				mtp_arg = &mtp_weights
				opts = model.qwen4_mtp_options(mtp_drafts, mtp_auto)
				if mtp_resident > 0 {
					opts.mtp_gpu.resident_experts = mtp_resident
				}
				if mtp_active > 0 {
					// The drafter routes at most the model's top-k (8 for Qwen4).
					top_k := session.qwen4.cfg.expert_used_count
					if mtp_active > top_k {
						fail(fmt.tprintf("--mtp-active must be 0..%d for this model (its routed top-k)", top_k))
					}
					opts.mtp_gpu.active_experts = mtp_active
				}
			}
			if drafts > 0 {
				opts.enable_ngram = true
				opts.max_draft_ngram = drafts
			}
			opts.disable_adaptive_gate = !spec_gate
			opts.adaptive_depth = adaptive_depth
			if init_err := model.qwen4_vk_spec_init(
				&qwen_spec, &engine.exec, &engine.state, mtp_arg, opts, &engine.pool,
			); init_err != .None {
				fail(fmt.tprintf("cannot initialize Qwen4 speculative decode: %s (%s)",
					model.qwen4_vk_spec_error_string(init_err),
					model.qwen4_mtp_vk_error_string(qwen_spec.last_mtp_err)))
			}
			spec_ctx.qwen = &qwen_spec
			spec_ctx.qwen_engine = engine
			spec_active = true
		}
	case .Lfm3:
		if drafts > 0 {
			engine, on_gpu := session.engine.(^Lfm3_Vk_Engine)
			if !on_gpu {
				fail("--draft requires the LFM3 Vulkan backend")
			}
			window := max(model.NGRAM_MIN_WINDOW, prompt_tokens + gen_tokens)
			vk_check(model.lfm3_vk_spec_init(&lfm_spec, &engine.exec, window, drafts), "initialize prompt lookup")
			lfm_spec.gate.enabled = spec_gate
			spec_ctx.lfm = &lfm_spec
			spec_ctx.lfm_engine = engine
			spec_ctx.lfm_stats = &lfm_stats
			spec_active = true
		}
	}

	// The benchmark sizes its engine to `--pp` plus `--tg`, clamped to the model
	// context: a larger request must fail instead of measuring a shorter run.
	if prompt_tokens + gen_tokens > session.ctx {
		fail(fmt.tprintf(
			"--pp %d and --tg %d need %d positions but the context holds %d",
			prompt_tokens,
			gen_tokens,
			prompt_tokens + gen_tokens,
			session.ctx,
		))
	}

	vram_label := "n/a"
	if vram_known && session_device_name(session) == "vk" {
		if vram_after, after_known := vram_used_bytes(); after_known {
			delta := (f64(vram_after) - f64(vram_before))/(1 << 20)
			vram_label = fmt.tprintf("%+.0f MiB", delta)
		}
	}

	corpus := BENCH_CORPUS
	corpus_file: []u8
	defer delete(corpus_file)
	if corpus_path := option_string(&options, "file", ""); corpus_path != "" {
		read_err: os.Error
		corpus_file, read_err = os.read_entire_file(corpus_path, context.allocator)
		if read_err != nil {
			fail(fmt.tprintf("cannot read benchmark corpus %q: %v", corpus_path, read_err))
		}
		corpus = string(corpus_file)
	}
	prompt := bench_prompt(&session.tokenizer, corpus, prompt_tokens)
	defer delete(prompt)

	pp_rates := make([]f64, reps)
	defer delete(pp_rates)
	tg_rates := make([]f64, reps)
	defer delete(tg_rates)
	ttfts := make([]f64, reps)
	defer delete(ttfts)
	hit_rates := make([]Maybe(f64), reps)
	defer delete(hit_rates)
	assignment_rates := make([]Maybe(f64), reps)
	defer delete(assignment_rates)
	hits, misses, gpu, host: u64

	// The timed decode chains several greedy steps per submission on the LFM3
	// Vulkan engine, at the depth the priority allows; `run` decodes
	// the same way, so tg matches what a user sees.
	chain: Greedy_Chain
	use_dflash2 := session_has_dflash2(session)
	if !use_dflash2 && sampler_ptr == nil {
		greedy_chain_open(&chain, session)
	}
	defer greedy_chain_close(&chain, session)
	chain_out := make([]i32, gen_tokens)
	defer delete(chain_out)

	dflash2_logits: []f32
	defer delete(dflash2_logits)
	if use_dflash2 {
		dflash2_logits = make([]f32, session_vocab_size(session))
	}

	run_info(session, &options, &params if sampler_ptr != nil else nil)
	spec_ptr: ^Bench_Spec = &spec_ctx if spec_active else nil
	if !tracy.windowed() {
		bench_pass_impl(
			false,
			session, prompt, gen_tokens, &chain, chain_out, spec_ptr,
			sampler = sampler_ptr,
			freeze_after_prefill = freeze_residency_requested(&options),
			dflash2_logits = dflash2_logits, dflash2_fixed = !spec_gate,
		)
	}
	for rep in 0 ..< reps {
		drafted, accepted := session.dflash.drafted, session.dflash.accepted
		run_prompt(prompt)
		pp_seconds, ttft_seconds, tg_seconds, experts := bench_pass_impl(
			true, session, prompt, gen_tokens, &chain, chain_out, spec_ptr,
			sampler = sampler_ptr,
			freeze_after_prefill = tracy.windowed() && freeze_residency_requested(&options),
			dflash2_logits = dflash2_logits, dflash2_fixed = !spec_gate,
		)

		pp_rates[rep] = pp_seconds > 0 ? f64(prompt_tokens)/pp_seconds : 0
		tg_rates[rep] = gen_tokens > 0 && tg_seconds > 0 ? f64(gen_tokens)/tg_seconds : 0
		ttfts[rep] = ttft_seconds*1000.0
		hit_rates[rep] = bench_expert_rate(experts.resident_hits, experts.resident_misses)
		assignment_rates[rep] = bench_expert_rate(experts.gpu_assignments, experts.cpu_assignments)
		hits += experts.resident_hits
		misses += experts.resident_misses
		gpu += experts.gpu_assignments
		host += experts.cpu_assignments
		fmt.eprintfln(
			"bench rep %d: pp%d %.2f tok/s | tg%d %.2f tok/s | TTFT %.1f ms | Decode resident hits %s | GPU assignments %s",
			rep + 1,
			prompt_tokens,
			pp_rates[rep],
			gen_tokens,
			tg_rates[rep],
			ttfts[rep],
			bench_format_rate(hit_rates[rep]),
			bench_format_rate(assignment_rates[rep]),
		)
		if use_dflash2 {
			st := session_dflash2_stats(session)
			fmt.eprintfln("DFlash2: %d/%d drafts accepted (%.1f%%), %d rounds, %.2f tokens/round",
				st.accepted, st.drafted, 100*st.acceptance_rate, st.steps, st.avg_tokens_per_step)
		} else if use_dflash {
			drafted = session.dflash.drafted-drafted
			accepted = session.dflash.accepted-accepted
			fmt.eprintfln("DSpark: %d/%d drafts accepted (%.1f%%)", accepted, drafted, 100*f64(accepted)/f64(max(1, drafted)))
		} else if spec_ptr != nil {
			bench_report_spec(spec_ptr)
		}
	}

	pp_mean, pp_sigma := mean_sigma(pp_rates)
	tg_mean, tg_sigma := mean_sigma(tg_rates)
	ttft_mean, _ := mean_sigma(ttfts)
	bench_report_submissions(session)
	if peak := vk.vram_usage().vram_peak_bytes; peak > 0 {
		fmt.eprintfln("bench: peak engine VRAM %.2f MiB", f64(peak) / (1 << 20))
	}
	fmt.eprintfln(
		"bench: %s, device %s, prio %s, decode chain %d, %d threads, %d reps, Peak RSS %.0f MiB",
		file_stem(path),
		session_device_name(session),
		session_prio_name(session),
		chain.ready ? chain.steps : 1,
		session.cpu_threads,
		reps,
		peak_rss_mib(),
	)
	fmt.printfln(
		"pp%d %.2f +/- %.2f tok/s | tg%d %.2f +/- %.2f tok/s | TTFT %.1f ms | prio %s | Peak RSS %.0f MiB | VRAM Δ %s | Decode resident hits %s | GPU assignments %s",
		prompt_tokens,
		pp_mean,
		pp_sigma,
		gen_tokens,
		tg_mean,
		tg_sigma,
		ttft_mean,
		session_prio_name(session),
		peak_rss_mib(),
		vram_label,
		bench_format_rate(bench_expert_rate(hits, misses)),
		bench_format_rate(bench_expert_rate(gpu, host)),
	)
	return 0
}

// bench_report_submissions prints the longest GPU submission since the model load,
// with TERNSHIFT_GPU_SUBMISSION_TIMES=1.
// scripts/lib/gpu-ceiling.sh reads this line: keep its format.
@(private)
bench_report_submissions :: proc(session: ^Session) {
	ctx := session_vk_context(session)
	if ctx == nil || !ctx.submission_log.timed {
		return
	}
	if err := vk.wait_queued_work(ctx, "submission report", true); err != .None {
		fail(fmt.tprintf("the GPU did not finish: %s", vk.vk_error_string(err)))
	}
	report := vk.submission_report(ctx)
	layer := "-"
	if index, known := report.longest.layer.?; known {
		layer = fmt.tprint(index)
	}
	fmt.eprintfln(
		"gpu submissions: max_ms=%.3f max_ns=%d samples=%d unsampled=%d label=%s phase=%s layer=%s",
		f64(report.longest.ns)/1e6, report.longest.ns, report.samples, report.unsampled,
		report.longest.label != "" ? report.longest.label : "-", vk.submission_phase_label(report.longest.phase), layer,
	)
}

// option_flag_enabled_by_default reads a boolean flag whose absence means on.
@(private)
option_flag_enabled_by_default :: proc(options: ^Options, name: string) -> bool {
	if _, found := options.named[name]; !found {
		return true
	}
	return option_flag(options, name)
}

// Bench_Spec binds the speculative state a benchmark pass drives. At most one
// backend entry is set: `qwen` for Qwen4 MTP/ngram or `lfm` for LFM3 prompt
// lookup.
@(private)
Bench_Spec :: struct {
	qwen:        ^model.Qwen4_Vk_Spec_State,
	qwen_engine: ^Qwen4_Vk_Engine,
	lfm:         ^model.LFM3_Vk_Spec_State,
	lfm_engine:  ^Lfm3_Vk_Engine,
	lfm_stats:   ^model.Spec_Stats,
}

// bench_report_spec prints the same acceptance/round lines as `run`, plus the
// combined Qwen4 source breakdown the benchmark comparisons parse.
@(private)
bench_report_spec :: proc(spec: ^Bench_Spec) {
	if spec == nil {
		return
	}
	if spec.qwen != nil && spec.qwen.ready {
		st := &spec.qwen.stats
		if spec.qwen.enable_mtp {
			fmt.eprintln(mtp_acceptance_summary(st, model.qwen4_vk_spec_vram_delta_bytes(spec.qwen)))
		}
		fmt.eprintfln(
			"Qwen4 spec: %d/%d drafts accepted, %d rounds, %.2f tokens/round (ngram %d/%d in %d rounds, mtp %d/%d verified in %d rounds)",
			st.core.accepted, st.core.drafted, st.core.steps, st.core.avg_tokens_per_step,
			st.ngram_accepted, st.ngram_drafted, st.ngram_steps,
			st.mtp_accepted, model.qwen4_vk_spec_mtp_verified(st), st.mtp_steps,
		)
	}
	if spec.lfm != nil && spec.lfm_stats != nil {
		st := spec.lfm_stats
		fmt.eprintfln(
			"Prompt lookup: %d/%d drafts accepted (%.1f%%), %d steps, %.2f tokens/step",
			st.accepted, st.drafted, 100*st.acceptance_rate, st.steps, st.avg_tokens_per_step,
		)
	}
}

@(private)
bench_prompt :: proc(tok: ^tokenizer.Tokenizer, corpus: string, prompt_tokens: int) -> []i32 {
	corpus_ids, encode_err := tokenizer.encode(tok, corpus, true)
	if encode_err != .None {
		fail("cannot tokenize the benchmark corpus")
	}
	defer delete(corpus_ids)
	body_start := int(tok.config.add_bos)
	body_end := len(corpus_ids)-int(tok.config.add_eos)
	if body_end <= body_start {
		fail("the benchmark corpus tokenizes to no text")
	}
	prompt := make([]i32, prompt_tokens)
	filled := copy(prompt, corpus_ids[:body_end])
	for filled < prompt_tokens {
		filled += copy(prompt[filled:], corpus_ids[body_start:body_end])
	}
	return prompt
}

// Expert_Counts has the expert placement counters of a mixture-of-experts engine.
@(private)
Expert_Counts :: struct {
	gpu_assignments, cpu_assignments, resident_hits, resident_misses: u64,
}

@(private)
bench_experts :: proc(session: ^Session) -> Expert_Counts {
	#partial switch engine in session.engine {
	case ^Inkling2_Vk_Engine:
		return {
			resident_hits = engine.resident_hits, resident_misses = engine.total_routes-engine.resident_hits,
			gpu_assignments = engine.total_routes,
		}
	case ^Qwen4_Vk_Engine:
		exec := &engine.exec
		return {
			gpu_assignments = exec.counters.gpu_experts,
			cpu_assignments = exec.counters.cpu_experts,
			resident_hits = exec.residency.expert_hits,
			resident_misses = exec.residency.expert_misses,
		}
	}
	return {}
}

@(private)
bench_expert_rate :: proc(hits, misses: u64) -> Maybe(f64) {
	if total := hits + misses; total > 0 {
		return f64(hits)/f64(total)
	}
	return nil
}

@(private)
bench_format_rate :: proc(rate: Maybe(f64)) -> string {
	if value, known := rate.(f64); known {
		return fmt.tprintf("%.1f%%", value*100)
	}
	return "n/a"
}

// bench_pass runs one prompt batch and continues from its final logits with
// `gen_tokens` greedy decode steps.
//
// It returns three wall-clock spans in seconds: the prompt batch alone, the time
// to first token (the prompt batch plus selecting the first output token from its
// logits), and the generation steps alone.
//
// A ready `chain` runs the generation as chained submissions into `chain_out`
// (len gen_tokens); a nil or unready chain takes one submission per step.
@(private)
bench_pass_impl :: proc(
	$timed: bool,
	session: ^Session,
	prompt: []i32,
	gen_tokens: int,
	chain: ^Greedy_Chain,
	chain_out: []i32,
	spec: ^Bench_Spec = nil,
	sampler: ^model.Sampler = nil,
	freeze_after_prefill := false,
	dflash2_logits: []f32 = nil,
	dflash2_fixed := false,
) -> (pp_seconds, ttft_seconds, tg_seconds: f64, experts: Expert_Counts) {
	session_reset(session)
	history: [dynamic]i32
	defer delete(history)
	if sampler != nil {
		model.sampler_reset(sampler, sampler.params)
		append(&history, ..prompt)
	}

	token: i32
	{
		when timed {
			tracy.zone("bench.prefill")
		}
		vk.mem_sample()
		defer vk.mem_sample()
		started := time.tick_now()
		use_dflash2 := session_has_dflash2(session)
		logits := use_dflash2 ? session_dflash2_prefill(session, prompt, dflash2_logits, dflash2_fixed) : prefill_tokens(session, prompt, 0)
		pp_seconds = seconds_since(started)
		if freeze_after_prefill {
			freeze_residency(session)
		}
		if sampler != nil {
			token = model.sample(sampler, logits, history[:])
			if token < 0 {
				fail("bench sampling produced no token")
			}
			append(&history, token)
		} else {
			token = argmax_token(logits)
		}
		// The first output token now exists, so this is the request's TTFT.
		ttft_seconds = seconds_since(started)
	}

	decode_start := len(prompt)
	experts_before := bench_experts(session)
	{
		when timed {
			window_tokens := gen_tokens
			tracy.window_decode(decode_start, &window_tokens)
			tracy.zone("bench.decode")
		}
		vk.mem_sample()
		defer vk.mem_sample()
		// The reader gives the transfer bytes for each of these tokens.
		when timed && tracy.ENABLED {
			count: [40]u8
			tracy.message(fmt.bprintf(count[:], "decode.tokens n=%d", gen_tokens))
		}
		tg_started := time.tick_now()
		use_dflash2 := session_has_dflash2(session)
		if (use_dflash2 || session.dflash.target != nil) && gen_tokens > 0 {
			generated := 0
			for generated < gen_tokens {
				output := chain_out[generated:gen_tokens]
				before := generated
				written: int
				if use_dflash2 {
					written = session_dflash2_round(
						session, token, decode_start+generated, output, nil,
						sampler, history[:] if sampler != nil else nil,
					)
				} else {
					written = session_dflash_round(session, token, output, nil)
				}
				if written <= 0 {
					fail("draft-model decode produced no token")
				}
				generated += written
				if sampler != nil {
					append(&history, ..chain_out[before:generated])
				}
				token = chain_out[generated-1]
			}
		} else if spec != nil && spec.qwen != nil && gen_tokens > 0 {
			if begin_err := model.qwen4_vk_spec_begin(spec.qwen, prompt, token); begin_err != .None {
				if spec.qwen.last_mtp_err != .None {
					if spec.qwen.last_mtp_err == .Vulkan && spec.qwen.mtp.vk_error != .None {
						fail(fmt.tprintf("cannot start Qwen4 speculative decode: %s (%s: %s)", model.qwen4_vk_spec_error_string(begin_err),
							model.qwen4_mtp_vk_error_string(spec.qwen.last_mtp_err), vk.vk_error_string(spec.qwen.mtp.vk_error)))
					}
					fail(fmt.tprintf("cannot start Qwen4 speculative decode: %s (%s)", model.qwen4_vk_spec_error_string(begin_err),
						model.qwen4_mtp_vk_error_string(spec.qwen.last_mtp_err)))
				}
				fail(fmt.tprintf("cannot start Qwen4 speculative decode: %s", model.qwen4_vk_spec_error_string(begin_err)))
			}
			generated := 0
			for generated < gen_tokens {
				limit := gen_tokens-generated
				before := generated
				written, round_err := model.qwen4_vk_spec_round(
					spec.qwen, &spec.qwen_engine.scratch, &spec.qwen_engine.pool,
					token, chain_out[generated:][:limit], nil,
					sampler, history[:] if sampler != nil else nil,
				)
				if round_err != .None {
					qwen4_vk_check(spec.qwen.last_hybrid_err, "speculative decode")
					if spec.qwen.last_mtp_err != .None {
						if spec.qwen.last_mtp_err == .Vulkan && spec.qwen.mtp.vk_error != .None {
							fail(fmt.tprintf("Qwen4 MTP draft failed: %s (%s)", model.qwen4_mtp_vk_error_string(spec.qwen.last_mtp_err), vk.vk_error_string(spec.qwen.mtp.vk_error)))
						}
						fail(fmt.tprintf("Qwen4 MTP draft failed: %s", model.qwen4_mtp_vk_error_string(spec.qwen.last_mtp_err)))
					}
					fail(fmt.tprintf("Qwen4 speculative decode failed: %s", model.qwen4_vk_spec_error_string(round_err)))
				}
				if written <= 0 {
					fail("Qwen4 speculative decode produced no token")
				}
				generated += written
				if sampler != nil {
					append(&history, ..chain_out[before:generated])
				}
				token = chain_out[generated-1]
			}
		} else if spec != nil && spec.lfm != nil && gen_tokens > 0 {
			if spec.lfm_stats != nil {
				spec.lfm_stats^ = {}
			}
			vk_check(model.lfm3_vk_spec_begin(&spec.lfm_engine.exec, spec.lfm, prompt, token), "start prompt lookup")
			generated := 0
			for generated < gen_tokens {
				limit := gen_tokens-generated
				before := generated
				written, _, round_err := model.lfm3_vk_spec_round(
					&spec.lfm_engine.exec, spec.lfm, token, decode_start+generated,
					chain_out[generated:][:limit], nil, spec.lfm_stats,
					sampler, history[:] if sampler != nil else nil,
				)
				vk_check(round_err, "verify prompt lookup")
				if written <= 0 {
					fail("prompt-lookup decode produced no token")
				}
				generated += written
				if sampler != nil {
					append(&history, ..chain_out[before:generated])
				}
				token = chain_out[generated-1]
			}
		} else if sampler == nil && chain != nil && chain.ready && gen_tokens > 0 {
			greedy_chain_run(chain, session, token, decode_start, chain_out[:gen_tokens])
		} else if sampler != nil {
			for position := decode_start; position < decode_start+gen_tokens; position += 1 {
				logits := session_forward_token(session, token, position)
				next := model.sample(sampler, logits, history[:])
				if next < 0 {
					fail("bench sampling produced no token")
				}
				append(&history, next)
				token = next
			}
		} else {
			for position := decode_start; position < decode_start+gen_tokens; position += 1 {
				token = session_greedy_token(session, token, position)
			}
		}
		tg_seconds = seconds_since(tg_started)
	}
	experts = bench_experts(session)
	experts.gpu_assignments -= experts_before.gpu_assignments
	experts.cpu_assignments -= experts_before.cpu_assignments
	experts.resident_hits -= experts_before.resident_hits
	experts.resident_misses -= experts_before.resident_misses
	return
}

// mean_sigma reports the arithmetic mean and the sample standard deviation of
// `values`, so a benchmark can show its own run-to-run spread.
@(private)
mean_sigma :: proc(values: []f64) -> (mean: f64, sigma: f64) {
	if len(values) == 0 {
		return 0, 0
	}
	for value in values {
		mean += value
	}
	mean /= f64(len(values))
	if len(values) < 2 {
		return mean, 0
	}
	squared: f64 = 0
	for value in values {
		deviation := value - mean
		squared += deviation*deviation
	}
	return mean, math.sqrt(squared/f64(len(values) - 1))
}
