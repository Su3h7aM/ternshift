package main

import "core:fmt"
import "core:math"
import "core:os"
import "core:testing"
import "core:time"
import model "./model"
import tokenizer "./tokenizer"

// BENCH_DEFAULT_PROFILE is the profile a benchmark runs under: benchmarks take
// the machine, and the usage text says so.
BENCH_DEFAULT_PROFILE :: "performance"

// command_perplexity scores a text file the way llama-perplexity does: split the
// token stream into chunks of `--ctx`, decode each chunk from a clean state, and
// score the second half of the window against the tokens that follow it.
//
// The first `ctx/2` positions of a chunk are context only, so the reported value
// is `exp(sum(-log p) / count)` over `ctx - ctx/2 - 1` predictions per chunk. That
// is exactly the reference protocol, which is why the number is comparable to the
// llama.cpp baseline.
command_perplexity :: proc(args: []string) {
	options := options_parse(args, []string{"file", "ctx", "chunks", "threads", "device", "profile", "profile-vk"})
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
	session, opened := open_session(path, ctx, threads, device, exec_profile, profile, score_batch = ctx - ctx / 2)
	if !opened {
		os.exit(1)
	}
	defer destroy_session(session)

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
	started := time.tick_now()
	acc, squared, wanted := perplexity_eval(session, ids, ctx, chunks)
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
	if profile {
		session_print_profile(session)
	}
	fmt.printfln("PPL %.4f +/- %.5f (%d tokens, %.2f s, Peak RSS %.0f MiB)", ppl, sigma*ppl, acc.count, wall, peak_rss_mib())
}

// perplexity_eval scores the second half of each complete context window and
// returns token losses for the CLI's uncertainty report and quality gate.
perplexity_eval :: proc(
	session: ^Session,
	ids: []i32,
	ctx, chunks: int,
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
			loss := model.cross_entropy_loss(out[index*vocab:(index + 1)*vocab], target)
			model.add(&acc, loss)
			squared += loss*loss
		}
		fmt.eprintfln("perplexity: chunk %d PPL %.4f (%d tokens)", chunk + 1, model.ppl(&acc), acc.count)
	}
	return acc, squared, wanted
}

@(test)
bench_commands_default_to_performance :: proc(t: ^testing.T) {
	options := options_parse([]string{"model.gguf"}, []string{"profile"})
	defer options_destroy(&options)
	testing.expect_value(
		t,
		option_profile(&options, BENCH_DEFAULT_PROFILE),
		model.Execution_Profile.Performance,
	)

	options.named["profile"] = "balanced"
	testing.expect_value(
		t,
		option_profile(&options, BENCH_DEFAULT_PROFILE),
		model.Execution_Profile.Balanced,
	)
}

// QWEN4_PPL_TEST_GATE enables the full-model reference comparison.
QWEN4_PPL_TEST_GATE :: "TERNSHIFT_TEST_QWEN4_PPL"

// QWEN4_PPL_TEST_MODEL is the local two-shard Q4_K_S reference model.
QWEN4_PPL_TEST_MODEL :: "/home/su3h7am/Models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"

@(test)
test_qwen4_perplexity_matches_llama_reference :: proc(t: ^testing.T) {
	if os.get_env(QWEN4_PPL_TEST_GATE, context.temp_allocator) != "1" {
		return
	}

	text, read_err := os.read_entire_file(
		model.QUALITY_FIXTURES_TESTDATA + "/ppl_corpus.txt",
		context.allocator,
	)
	if !testing.expectf(t, read_err == nil, "read perplexity corpus: %v", read_err) {
		return
	}
	defer delete(text, context.allocator)

	session, opened := open_session(
		QWEN4_PPL_TEST_MODEL,
		512,
		8,
		.Vk,
		.Performance,
		false,
	)
	if !testing.expect(t, opened, "Qwen4 Vulkan session must open") {
		return
	}
	defer destroy_session(session)

	ids, encode_err := tokenizer.encode(&session.tokenizer, string(text), true)
	if !testing.expectf(t, encode_err == .None, "tokenize perplexity corpus: %v", encode_err) {
		return
	}
	defer delete(ids)

	started := time.tick_now()
	acc, _, chunks := perplexity_eval(session, ids, 512, 3)
	wall := seconds_since(started)
	ppl := model.ppl(&acc)
	fmt.printfln("Qwen4 PPL %.4f vs llama.cpp 3.7869 (%d chunks, %.2f s)", ppl, chunks, wall)
	testing.expectf(t, math.abs(ppl-3.7869) < 0.02, "Qwen4 PPL %.6f differs from llama.cpp 3.7869 by more than 0.02", ppl)
}

// command_bench measures prompt processing and generation throughput the way
// llama-bench reports pp/tg: `--reps` timed runs of a fixed prompt batch (pp) and
// of `--tg` decode steps from an empty context (tg), each from a cleared state.
//
// On the Vulkan backend the prompt goes through the batched forward and each
// decode step through the argmax fast path. One untimed pass runs first so the
// timed reps see the GPU's warm clocks. `VRAM Δ` is the device memory the model
// load adds, read from the amdgpu counter in sysfs when it exists.
command_bench :: proc(args: []string) {
	options := options_parse(args, []string{"pp", "tg", "threads", "reps", "device", "profile", "profile-vk"})
	defer options_destroy(&options)
	path := model_path(&options)

	prompt_tokens := option_int(&options, "pp", 512)
	gen_tokens := option_int(&options, "tg", 128)
	threads := option_threads(&options)
	reps := option_int(&options, "reps", 3)
	device := option_device(&options)
	exec_profile := option_profile(&options, BENCH_DEFAULT_PROFILE)
	profile := option_flag(&options, "profile-vk")
	if prompt_tokens <= 0 || gen_tokens < 0 || reps <= 0 {
		fail("--pp and --reps must be positive and --tg must not be negative")
	}

	vram_before, vram_known := vram_used_bytes()
	session, opened := open_session(path, prompt_tokens + gen_tokens, threads, device, exec_profile, profile)
	if !opened {
		os.exit(1)
	}
	defer destroy_session(session)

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

	vocab := session_vocab_size(session)
	prompt := make([]i32, prompt_tokens)
	defer delete(prompt)
	for index in 0 ..< prompt_tokens {
		prompt[index] = i32(index%vocab)
	}

	pp_rates := make([]f64, reps)
	defer delete(pp_rates)
	tg_rates := make([]f64, reps)
	defer delete(tg_rates)
	ttfts := make([]f64, reps)
	defer delete(ttfts)

	// Timestamps drain the queue, so the timed reps run with them off. The GPU
	// profile comes from one extra pass after the reps.
	session_profile_set(session, false)
	bench_pass(session, prompt, gen_tokens)
	for rep in 0 ..< reps {
		pp_seconds, tg_seconds := bench_pass(session, prompt, gen_tokens)

		pp_rates[rep] = pp_seconds > 0 ? f64(prompt_tokens)/pp_seconds : 0
		tg_rates[rep] = gen_tokens > 0 && tg_seconds > 0 ? f64(gen_tokens)/tg_seconds : 0
		step_seconds := gen_tokens > 0 ? tg_seconds/f64(gen_tokens) : 0
		ttfts[rep] = (pp_seconds + step_seconds)*1000.0
		fmt.eprintfln(
			"bench rep %d: pp%d %.2f tok/s | tg%d %.2f tok/s | TTFT %.1f ms",
			rep + 1,
			prompt_tokens,
			pp_rates[rep],
			gen_tokens,
			tg_rates[rep],
			ttfts[rep],
		)
	}
	if profile && session_device_name(session) == "vk" {
		session_profile_set(session, true)
		bench_pass(session, prompt, gen_tokens)
		session_profile_set(session, false)
		session_print_profile(session)
	}

	pp_mean, pp_sigma := mean_sigma(pp_rates)
	tg_mean, tg_sigma := mean_sigma(tg_rates)
	ttft_mean, _ := mean_sigma(ttfts)
	fmt.eprintfln(
		"bench: %s, device %s, profile %s, %d threads, %d reps, Peak RSS %.0f MiB",
		file_stem(path),
		session_device_name(session),
		session_profile_name(session),
		session.cpu_threads,
		reps,
		peak_rss_mib(),
	)
	fmt.printfln(
		"pp%d %.2f +/- %.2f tok/s | tg%d %.2f +/- %.2f tok/s | TTFT %.1f ms | Peak RSS %.0f MiB | VRAM Δ %s",
		prompt_tokens,
		pp_mean,
		pp_sigma,
		gen_tokens,
		tg_mean,
		tg_sigma,
		ttft_mean,
		peak_rss_mib(),
		vram_label,
	)
}

// bench_pass runs one prompt batch and then `gen_tokens` greedy decode steps. Each
// half starts from a cleared state, and decode starts at position zero, the
// context llama-bench's tg measures. It returns the prompt and generation
// durations in seconds.
@(private)
bench_pass :: proc(session: ^Session, prompt: []i32, gen_tokens: int) -> (pp_seconds, tg_seconds: f64) {
	session_reset(session)

	pp_started := time.tick_now()
	position := 0
	logits: []f32
	chunk := session_prefill_chunk(session)
	for position < len(prompt) {
		taken := min(chunk, len(prompt) - position)
		last := position + taken == len(prompt)
		logits = session_forward_tokens(session, prompt[position:position + taken], position, last)
		position += taken
	}
	pp_seconds = seconds_since(pp_started)
	token := argmax_token(logits)

	session_reset(session)
	tg_started := time.tick_now()
	for position = 0; position < gen_tokens; position += 1 {
		token = session_greedy_token(session, token, position)
	}
	tg_seconds = seconds_since(tg_started)
	return pp_seconds, tg_seconds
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
