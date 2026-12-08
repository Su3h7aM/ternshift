package main

import "core:fmt"
import "core:os"
import "core:path/filepath"
import "core:strconv"
import "core:strings"
import "core:time"
import cpu "./cpu"
import gguf "./gguf"
import model "./model"
import tensor "./tensor"
import tokenizer "./tokenizer"

// Session is one loaded model plus everything a command needs to run it: the
// mapped GGUF, the weight views, the pre-allocated inference state, the kernel
// workspace, the thread pool and the tokenizer.
//
// The weight views borrow `file`, so the file must stay open; `close_session`
// tears the parts down in the reverse order of `open_session`.
Session :: struct {
	file:      ^gguf.File,
	weights:   model.LFM3_Weights,
	state:     model.LFM3_State,
	scratch:   cpu.Scratch,
	pool:      tensor.Thread_Pool,
	tokenizer: tokenizer.Tokenizer,
}

// open_session loads `path` and sizes the decode budget to `max_seq` positions
// (clamped to the model context) with `threads` total worker threads.
//
// The session is heap allocated because `tensor.Thread_Pool` stores a pointer to
// itself; a session returned by value would leave every worker pointing at the
// callee's dead frame. Every failure prints a diagnostic and leaves nothing
// allocated.
open_session :: proc(path: string, max_seq: int, threads: int) -> (session: ^Session, ok: bool) {
	created, allocation_err := new(Session)
	if allocation_err != nil {
		fmt.eprintfln("ternshift: cannot allocate the session: %v", allocation_err)
		return nil, false
	}
	session = created
	defer if !ok {
		destroy_session(session)
	}

	file, open_err := gguf.open(path, .Auto)
	if open_err != .None {
		fmt.eprintfln("ternshift: cannot open %s: %v", path, open_err)
		return nil, false
	}
	session.file = file

	weights, weights_err := model.lfm3_weights_load(file)
	if weights_err != .None {
		fmt.eprintfln("ternshift: %s is not a usable LFM3 file: %s", path, model.lfm3_error_string(weights_err))
		return nil, false
	}
	session.weights = weights

	cfg := &session.weights.cfg
	budget := max_seq
	if budget <= 0 || budget > cfg.context_length {
		budget = cfg.context_length
	}
	state, state_err := model.lfm3_state_init(cfg, budget)
	if state_err != .None {
		fmt.eprintfln("ternshift: cannot allocate the inference state: %v", state_err)
		return nil, false
	}
	session.state = state

	// The forward pass multiplies full-precision activations, so the quantized
	// activation workspace stays at one row: it is part of the kernel API, not a
	// buffer this model reads.
	max_cols := max(cfg.feed_forward_length, 3*cfg.embedding_length)
	scratch_err := cpu.scratch_init(&session.scratch, max_cols, 1)
	if scratch_err != .None {
		fmt.eprintfln("ternshift: cannot allocate the kernel workspace: %v", scratch_err)
		return nil, false
	}

	pool_err := tensor.thread_pool_init(&session.pool, threads)
	if pool_err != .None {
		fmt.eprintfln("ternshift: cannot start %d threads: %v", threads, pool_err)
		return nil, false
	}

	loaded, tokenizer_err := model.load_tokenizer(file)
	if tokenizer_err != .None {
		fmt.eprintfln("ternshift: cannot build the tokenizer: %v", tokenizer_err)
		return nil, false
	}
	session.tokenizer = loaded
	return session, true
}

// destroy_session releases every buffer of a session and frees the session
// itself.
destroy_session :: proc(session: ^Session) {
	if session == nil {
		return
	}
	close_session(session)
	free(session)
}

// close_session releases every buffer of a session, leaving a zero value behind.
// A nil session and a second call are no-ops.
close_session :: proc(session: ^Session) {
	if session == nil {
		return
	}
	tokenizer.destroy(&session.tokenizer)
	tensor.thread_pool_destroy(&session.pool)
	cpu.scratch_destroy(&session.scratch)
	model.lfm3_state_destroy(&session.state)
	model.lfm3_weights_destroy(&session.weights)
	gguf.close(session.file)
	session^ = {}
}

// forward_batch runs a prefill batch of `tokens` starting at `start_pos`,
// optionally returning the logits of the last token.
@(private)
forward_batch :: proc(
	session: ^Session,
	tokens: []i32,
	start_pos: int,
	compute_last_logits: bool,
) -> []f32 {
	return model.lfm3_forward_batch(
		w = &session.weights,
		state = &session.state,
		scratch = &session.scratch,
		pool = &session.pool,
		token_ids = tokens,
		start_pos = start_pos,
		compute_last_logits = compute_last_logits,
	)
}

// prefill_tokens feeds `tokens` through the model in batches of at most
// PREFILL_CHUNK, so a long prompt never asks for more activation rows than the
// workspace was sized for. Logits are only computed for the final token.
@(private)
prefill_tokens :: proc(session: ^Session, tokens: []i32, start_pos: int) -> (logits: []f32) {
	position := start_pos
	for position < start_pos + len(tokens) {
		taken := min(PREFILL_CHUNK, start_pos + len(tokens) - position)
		last := position + taken == start_pos + len(tokens)
		logits = forward_batch(session, tokens[position - start_pos:][:taken], position, last)
		position += taken
	}
	return logits
}

// peak_rss_mib reports the process resident-set high-water mark in MiB, read from
// /proc/self/status. A platform without that file reports zero.
@(private)
peak_rss_mib :: proc() -> f64 {
	data, read_err := os.read_entire_file("/proc/self/status", context.allocator)
	if read_err != nil {
		return 0
	}
	defer delete(data, context.allocator)

	text := string(data)
	label := "VmHWM:"
	index := strings.index(text, label)
	if index < 0 {
		return 0
	}
	rest := text[index + len(label):]
	first, last := -1, -1
	for byte, position in rest {
		digit := byte >= '0' && byte <= '9'
		if digit && first < 0 {
			first = position
		}
		if !digit && first >= 0 {
			last = position
			break
		}
	}
	if first < 0 {
		return 0
	}
	if last < 0 {
		last = len(rest)
	}
	kibibytes, ok := strconv.parse_f64(rest[first:last])
	if !ok {
		return 0
	}
	return kibibytes/1024.0
}

// report_stats writes the throughput and memory block every timing command
// shares.
@(private)
report_stats :: proc(
	label: string,
	pp_tokens: int,
	pp_seconds: f64,
	tg_tokens: int,
	tg_seconds: f64,
	ttft_seconds: f64,
) {
	pp_rate := pp_seconds > 0 ? f64(pp_tokens)/pp_seconds : 0
	tg_rate := tg_seconds > 0 ? f64(tg_tokens)/tg_seconds : 0
	fmt.eprintfln(
		"%s: pp%d %.2f tok/s | tg%d %.2f tok/s | TTFT %.1f ms | Peak RSS %.0f MiB",
		label,
		pp_tokens,
		pp_rate,
		tg_tokens,
		tg_rate,
		ttft_seconds*1000.0,
		peak_rss_mib(),
	)
}

// file_stem is the model file name without directories, used in report labels.
@(private)
file_stem :: proc(path: string) -> string {
	return filepath.base(path)
}

// seconds_since converts a stopwatch reading to seconds.
@(private)
seconds_since :: proc(started: time.Tick) -> f64 {
	return time.duration_seconds(time.tick_since(started))
}
