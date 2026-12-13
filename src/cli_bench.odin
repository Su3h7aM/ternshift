package main

import "core:fmt"
import "core:math"
import "core:os"
import "core:time"
import model "./model"
import tokenizer "./tokenizer"

// BENCH_DEFAULT_PROFILE is the profile a benchmark runs under: benchmarks take
// the machine, and the usage text says so.
BENCH_DEFAULT_PROFILE :: "performance"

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
		[]string{"file", "ctx", "chunks", "threads", "device", "profile", "profile-vk", "metrics", "metrics-json", "metrics-window", "save-logits", "kld", FREEZE_RESIDENCY_OPTION, NGRAM_OPTION},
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
	exec_profile := option_profile(&options, BENCH_DEFAULT_PROFILE)
	profile := option_flag(&options, "profile-vk")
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
		path, ctx, threads, device, exec_profile, profile,
		score_batch = ctx - ctx / 2,
		ngram_path = option_string(&options, NGRAM_OPTION, ""),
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
	// `--metrics` reports per-submission GPU times for the scoring prefill.
	capture: Run_Metrics
	defer metrics_cleanup(&capture)
	metrics_attach(&capture, session, metrics_options(&options, profile))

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
	metrics_finish(session, "perplexity", wanted*ctx, nil, nil)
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
	if profile {
		session_print_profile(session)
	}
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
		step := metrics_step_begin(session, .Prefill)
		session_forward_tokens(session, ids[base:base + context_only], 0, false)
		session_forward_all_logits(session, ids[base + context_only:base + ctx], context_only, out)
		metrics_step_end(session, .Prefill, step, 0, ctx)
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
command_bench :: proc(args: []string) {
	options := options_parse(
		args,
		[]string{"pp", "tg", "file", "slab-limit", "threads", "reps", "device", "profile", "profile-vk", "metrics", "metrics-json", "metrics-window", NGRAM_OPTION, PREFETCH_ROUTER_Q8_OPTION},
	)
	defer options_destroy(&options)
	path := model_path(&options)

	prompt_tokens := option_int(&options, "pp", 512)
	gen_tokens := option_int(&options, "tg", 128)
	slab_limit := option_slab_limit(&options)
	threads := option_threads(&options)
	reps := option_int(&options, "reps", 3)
	device := option_device(&options)
	exec_profile := option_profile(&options, BENCH_DEFAULT_PROFILE)
	profile := option_flag(&options, "profile-vk")
	metrics := metrics_options(&options, profile)
	if prompt_tokens <= 0 || gen_tokens < 0 || reps <= 0 {
		fail("--pp and --reps must be positive and --tg must not be negative")
	}
	if gen_tokens > max(int)-prompt_tokens {
		fail("--pp plus --tg overflows the context size")
	}

	vram_before, vram_known := vram_used_bytes()
	cache_before, cache_at_capture: Maybe(u64)
	capture: Run_Metrics
	defer metrics_cleanup(&capture)
	session, opened := open_session(
		path, prompt_tokens + gen_tokens, threads, device, exec_profile, profile,
		cache_before_load = metrics.json_path != "" ? &cache_before : nil,
		qwen4_slab_limit = slab_limit,
		ngram_path = option_string(&options, NGRAM_OPTION, ""),
	)
	if !opened {
		os.exit(1)
	}
	defer destroy_session(session)
	prefetch: ^model.Qwen4_Router_Prefetch_Stats
	if engine, hybrid := session.engine.(^Qwen4_Vk_Engine); hybrid {
		fmt.eprintfln("bench: Qwen4 expert slabs %d, preloaded %d", len(engine.exec.slabs), model.residency_stats(&engine.exec.residency).used_slabs)
		if engine.exec.router_prefetch.enabled {
			prefetch = &engine.exec.router_prefetch.stats
		}
	}
	if option_flag(&options, PREFETCH_ROUTER_Q8_OPTION) && prefetch == nil {
		fmt.eprintln("bench: router Q8 prefetch is inactive for this configuration")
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
	// Vulkan engine, at the depth the execution profile allows; `run` decodes
	// the same way, so tg matches what a user sees.
	chain: Greedy_Chain
	greedy_chain_open(&chain, session)
	defer greedy_chain_close(&chain, session)
	chain_out := make([]i32, gen_tokens)
	defer delete(chain_out)

	// Timestamps drain the queue, so the timed reps run with them off. The GPU
	// profile comes from one extra pass after the reps.
	session_profile_set(session, false)
	bench_pass(session, prompt, gen_tokens, &chain, chain_out)
	for rep in 0 ..< reps {
		if prefetch != nil {
			prefetch^ = {}
		}
		pp_seconds, ttft_seconds, tg_seconds, experts := bench_pass(session, prompt, gen_tokens, &chain, chain_out)

		pp_rates[rep] = pp_seconds > 0 ? f64(prompt_tokens)/pp_seconds : 0
		tg_rates[rep] = gen_tokens > 0 && tg_seconds > 0 ? f64(gen_tokens)/tg_seconds : 0
		ttfts[rep] = ttft_seconds*1000.0
		hit_rates[rep] = metrics_expert_rate(experts.resident_hits, experts.resident_misses)
		assignment_rates[rep] = metrics_expert_rate(experts.gpu_assignments, experts.cpu_assignments)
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
		if prefetch != nil {
			fmt.eprintfln(
				"bench rep %d router Q8 prefetch: tokens %d predictions %d proposed %d admitted %d published %d ready_hits %d late %d wrong %d busy %d bytes %d promotions %d late_promotions %d evictions %d reuse_hits %d normal_async_bytes %d | CPU predict %.3f ms stage+submit %.3f ms poll %.3f ms",
				rep+1, prefetch.tokens, prefetch.predictions, prefetch.proposed, prefetch.admitted, prefetch.published,
				prefetch.ready_hits, prefetch.late, prefetch.wrong, prefetch.busy, prefetch.bytes,
				prefetch.promotions, prefetch.late_promotions, prefetch.evictions, prefetch.reuse_hits, prefetch.normal_bytes,
				f64(prefetch.predict_ns)/1e6, f64(prefetch.stage_submit_ns)/1e6, f64(prefetch.poll_ns)/1e6,
			)
		}
	}
	if metrics.enabled {
		if metrics.json_path != "" {
			cache_at_capture = metrics_page_cache(session.file)
		}
		metrics_attach(&capture, session, metrics)
		if profile && session_on_gpu(session) {
			session_profile_set(session, true)
			bench_pass(session, prompt, gen_tokens, nil, nil)
			session_print_profile(session)
		} else {
			bench_pass(session, prompt, gen_tokens, &chain, chain_out)
		}
		metrics_finish(session, "bench", prompt_tokens, cache_before, cache_at_capture,
			Benchmark_Rates{pp_rates, tg_rates, ttfts, hit_rates, assignment_rates})
	}

	pp_mean, pp_sigma := mean_sigma(pp_rates)
	tg_mean, tg_sigma := mean_sigma(tg_rates)
	ttft_mean, _ := mean_sigma(ttfts)
	fmt.eprintfln(
		"bench: %s, device %s, profile %s, decode chain %d, %d threads, %d reps, Peak RSS %.0f MiB",
		file_stem(path),
		session_device_name(session),
		session_profile_name(session),
		chain.ready ? chain.steps : 1,
		session.cpu_threads,
		reps,
		peak_rss_mib(),
	)
	fmt.printfln(
		"pp%d %.2f +/- %.2f tok/s | tg%d %.2f +/- %.2f tok/s | TTFT %.1f ms | profile %s | Peak RSS %.0f MiB | VRAM Δ %s | Decode resident hits %s | GPU assignments %s",
		prompt_tokens,
		pp_mean,
		pp_sigma,
		gen_tokens,
		tg_mean,
		tg_sigma,
		ttft_mean,
		session_profile_name(session),
		peak_rss_mib(),
		vram_label,
		bench_format_rate(metrics_expert_rate(hits, misses)),
		bench_format_rate(metrics_expert_rate(gpu, host)),
	)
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
bench_pass :: proc(
	session: ^Session,
	prompt: []i32,
	gen_tokens: int,
	chain: ^Greedy_Chain,
	chain_out: []i32,
) -> (pp_seconds, ttft_seconds, tg_seconds: f64, experts: Expert_Metrics) {
	session_reset(session)

	started := time.tick_now()
	logits := prefill_tokens(session, prompt, 0)
	pp_seconds = seconds_since(started)
	token := argmax_token(logits)
	// The first output token now exists, so this is the request's TTFT.
	ttft_seconds = seconds_since(started)

	decode_start := len(prompt)
	experts_before := metrics_experts(session)
	tg_started := time.tick_now()
	if chain != nil && chain.ready && gen_tokens > 0 {
		if session.metrics == nil {
			greedy_chain_run(chain, session, token, decode_start, chain_out[:gen_tokens])
		} else {
			for offset := 0; offset < gen_tokens; offset += chain.steps {
				steps := min(chain.steps, gen_tokens-offset)
				greedy_chain_run(chain, session, token, decode_start+offset, chain_out[offset:][:steps])
				token = chain_out[offset+steps-1]
			}
		}
	} else {
		for position := decode_start; position < decode_start+gen_tokens; position += 1 {
			step := metrics_step_begin(session, .Decode)
			token = session_greedy_token(session, token, position)
			metrics_step_end(session, .Decode, step, position, 1)
		}
	}
	tg_seconds = seconds_since(tg_started)
	experts = metrics_expert_delta(metrics_experts(session), experts_before)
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
