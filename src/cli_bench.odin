package main

import "core:fmt"
import "core:math"
import "core:os"
import "core:time"
import model "./model"
import tokenizer "./tokenizer"

// command_perplexity scores a text file the way llama-perplexity does: split the
// token stream into chunks of `--ctx`, decode each chunk from a clean state, and
// score the second half of the window against the tokens that follow it.
//
// The first `ctx/2` positions of a chunk are context only, so the reported value
// is `exp(sum(-log p) / count)` over `ctx - ctx/2 - 1` predictions per chunk. That
// is exactly the reference protocol, which is why the number is comparable to the
// llama.cpp baseline.
command_perplexity :: proc(args: []string) {
	options := options_parse(args, []string{"file", "ctx", "chunks", "threads"})
	defer options_destroy(&options)
	path := model_path(&options)

	corpus_path := option_string(&options, "file", "")
	if corpus_path == "" {
		fail("perplexity needs --file")
	}
	ctx := option_int(&options, "ctx", 512)
	chunks := option_int(&options, "chunks", 3)
	threads := option_int(&options, "threads", 8)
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

	session, opened := open_session(path, ctx, threads)
	if !opened {
		os.exit(1)
	}
	defer destroy_session(session)

	ids, encode_err := tokenizer.encode(&session.tokenizer, string(text), true)
	if encode_err != .None {
		fail("cannot tokenize the corpus")
	}
	defer delete(ids)

	vocab := session.weights.cfg.vocab_size
	context_only := ctx/2
	evaluated := ctx - context_only - 1
	if evaluated <= 0 {
		fail("--ctx is too small to score any token")
	}
	usable := len(ids)/ctx
	if usable == 0 {
		fail(fmt.tprintf("the corpus tokenizes to %d tokens, fewer than one --ctx chunk", len(ids)))
	}
	wanted := min(chunks, usable)
	if wanted < chunks {
		fmt.eprintfln(
			"perplexity: only %d whole chunks fit in %d tokens, evaluating %d",
			usable,
			len(ids),
			wanted,
		)
	}

	// One token row per scored position, reused across chunks.
	out := make([]f32, (ctx - context_only)*vocab)
	defer delete(out)

	acc: model.Perplexity_Acc
	squared: f64 = 0
	started := time.tick_now()
	for chunk in 0 ..< wanted {
		base := chunk*ctx
		model.lfm3_state_reset(&session.state)
		forward_batch(session, ids[base:base + context_only], 0, false)
		logits := model.lfm3_forward_batch_logits(
			w = &session.weights,
			state = &session.state,
			scratch = &session.scratch,
			pool = &session.pool,
			token_ids = ids[base + context_only:base + ctx],
			start_pos = context_only,
			out = out,
		)
		for index in 0 ..< evaluated {
			target := ids[base + context_only + index + 1]
			loss := model.cross_entropy_loss(logits[index*vocab:(index + 1)*vocab], target)
			model.add(&acc, loss)
			squared += loss*loss
		}
		fmt.eprintfln("perplexity: chunk %d PPL %.4f (%d tokens)", chunk + 1, model.ppl(&acc), acc.count)
	}
	wall := seconds_since(started)

	mean := acc.sum_loss/f64(acc.count)
	variance := squared/f64(acc.count) - mean*mean
	sigma: f64 = 0
	if variance > 0 && acc.count > 1 {
		sigma = math.sqrt(variance/f64(acc.count - 1))
	}
	ppl := model.ppl(&acc)
	fmt.eprintfln(
		"perplexity: %s, tokens %d, chunks %d, ctx %d",
		file_stem(path),
		len(ids),
		wanted,
		ctx,
	)
	fmt.printfln("PPL %.4f +/- %.5f (%d tokens, %.2f s, Peak RSS %.0f MiB)", ppl, sigma*ppl, acc.count, wall, peak_rss_mib())
}

// command_bench measures prompt processing and generation throughput the way
// llama-bench reports pp/tg: `--reps` runs of a fixed prompt batch followed by
// `--tg` decode steps, each from a cleared state.
command_bench :: proc(args: []string) {
	options := options_parse(args, []string{"pp", "tg", "threads", "reps"})
	defer options_destroy(&options)
	path := model_path(&options)

	prompt_tokens := option_int(&options, "pp", 512)
	gen_tokens := option_int(&options, "tg", 128)
	threads := option_int(&options, "threads", 8)
	reps := option_int(&options, "reps", 3)
	if prompt_tokens <= 0 || gen_tokens < 0 || reps <= 0 {
		fail("--pp and --reps must be positive and --tg must not be negative")
	}

	session, opened := open_session(path, prompt_tokens + gen_tokens, threads)
	if !opened {
		os.exit(1)
	}
	defer destroy_session(session)

	vocab := session.weights.cfg.vocab_size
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

	for rep in 0 ..< reps {
		model.lfm3_state_reset(&session.state)

		pp_started := time.tick_now()
		position := 0
		logits: []f32
		for position < prompt_tokens {
			taken := min(PREFILL_CHUNK, prompt_tokens - position)
			last := position + taken == prompt_tokens
			logits = forward_batch(session, prompt[position:position + taken], position, last)
			position += taken
		}
		pp_seconds := seconds_since(pp_started)

		tg_started := time.tick_now()
		token := argmax_token(logits)
		position = prompt_tokens
		for _ in 0 ..< gen_tokens {
			if position >= session.state.max_seq {
				break
			}
			logits = model.lfm3_forward_token(
				&session.weights,
				&session.state,
				&session.scratch,
				&session.pool,
				token,
				position,
				true,
			)
			position += 1
			token = argmax_token(logits)
		}
		tg_seconds := seconds_since(tg_started)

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

	pp_mean, pp_sigma := mean_sigma(pp_rates)
	tg_mean, tg_sigma := mean_sigma(tg_rates)
	ttft_mean, _ := mean_sigma(ttfts)
	fmt.eprintfln(
		"bench: %s, %d threads, %d reps, Peak RSS %.0f MiB",
		file_stem(path),
		threads,
		reps,
		peak_rss_mib(),
	)
	fmt.printfln(
		"pp%d %.2f +/- %.2f tok/s | tg%d %.2f +/- %.2f tok/s | TTFT %.1f ms | Peak RSS %.0f MiB",
		prompt_tokens,
		pp_mean,
		pp_sigma,
		gen_tokens,
		tg_mean,
		tg_sigma,
		ttft_mean,
		peak_rss_mib(),
	)
}

// argmax_token picks the highest logit, the greedy choice a temperature of zero
// makes.
@(private)
argmax_token :: proc(logits: []f32) -> i32 {
	if len(logits) == 0 {
		return -1
	}
	best := 0
	for logit, index in logits {
		if logit > logits[best] {
			best = index
		}
	}
	return i32(best)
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
