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

// Device names the backend a command asks for. `Auto` takes Vulkan when the
// device initializes and falls back to the CPU otherwise; `Vk` and `Cpu` never
// fall back.
Device :: enum u8 {
	Auto,
	Vk,
	Cpu,
}

// option_device reads --device. An unknown name fails before anything loads.
option_device :: proc(options: ^Options) -> Device {
	value := option_string(options, "device", "auto")
	switch value {
	case "auto":
		return .Auto
	case "vk":
		return .Vk
	case "cpu":
		return .Cpu
	}
	fail(fmt.tprintf("option --device needs auto, vk or cpu, got %q", value))
}

// option_profile reads --profile. `balanced` is the default: the run cooperates
// with the compositor and other applications. `performance` takes the machine and
// is what every benchmark uses.
option_profile :: proc(options: ^Options) -> model.Execution_Profile {
	value := option_string(options, "profile", "balanced")
	switch value {
	case "balanced":
		return .Balanced
	case "performance":
		return .Performance
	}
	fail(fmt.tprintf("option --profile needs balanced or performance, got %q", value))
}

// Lfm3_Cpu_Engine is the host forward pass: KV caches and convolution histories,
// the quantized activation workspace and the worker pool.
Lfm3_Cpu_Engine :: struct {
	state:   model.LFM3_State,
	scratch: cpu.Scratch,
	pool:    tensor.Thread_Pool,
}

// Lfm3_Vk_Engine is the device-resident LFM3 executor. Weights, activations and
// the KV cache live in VRAM; the host keeps only the logits mirror.
Lfm3_Vk_Engine :: struct {
	exec: model.LFM3_Vk_Executor,
}

// Engine is the backend a session runs on. A nil engine means nothing is open.
// Each variant is heap allocated so the thread pool and the executor keep one
// address for their whole life. A Qwen4 backend joins this union as another
// pointer variant without touching the call sites below.
Engine :: union {
	^Lfm3_Cpu_Engine,
	^Lfm3_Vk_Engine,
}

// Session is one loaded model plus everything a command needs to run it: the
// mapped GGUF, the weight views, the tokenizer and the engine that runs the
// forward pass.
//
// The CPU weight views borrow `file`, so the file must stay open until the
// engine is gone; `close_session` tears the parts down in the reverse order of
// `open_session`. The Vulkan executor copies its weights to VRAM during init, so
// it does not need the mapping afterwards, but the weights stay loaded for the
// config and the tokenizer.
Session :: struct {
	file:              ^gguf.File,
	weights:           model.LFM3_Weights,
	tokenizer:         tokenizer.Tokenizer,
	engine:            Engine,
	exec_profile:      model.Execution_Profile,
	cpu_threads:       int,
	gpu_submit_tokens: int,
}

// open_session loads `path` and sizes the decode budget to `max_seq` positions
// (clamped to the model context) with `threads` CPU worker threads; zero means
// the execution profile's thread count (all physical cores). `device` picks the
// backend and `exec_profile` selects the Balanced/Performance policy, which also
// decides the Vulkan queue priority and prefill submission slicing. `vk_profile`
// turns on GPU timestamps for the Vulkan backend.
// `score_batch` (0 by default) sizes the Vulkan all-rows logits scorer that
// `session_forward_all_logits` needs; perplexity passes its scored-token count
// and every other command leaves it at zero so no scorer memory is allocated.
//
// The session is heap allocated because `tensor.Thread_Pool` stores a pointer to
// itself. On failure the partly built session is destroyed here, nothing stays
// allocated, and the result is nil with ok false after a diagnostic.
open_session :: proc(
	path: string,
	max_seq: int,
	threads: int,
	device: Device,
	exec_profile: model.Execution_Profile,
	vk_profile: bool,
	score_batch: int = 0,
) -> (
	session: ^Session,
	ok: bool,
) {
	created, allocation_err := new(Session)
	if allocation_err != nil {
		fmt.eprintfln("ternshift: cannot allocate the session: %v", allocation_err)
		return nil, false
	}
	session = created
	defer if !ok {
		destroy_session(session)
		session = nil
	}

	resources := model.os_profile_compute_budget(
		exec_profile,
		model.linux_resource_snapshot_probe(),
		explicit_threads = threads,
	)
	// The CPU and I/O policy acts on the calling thread, so apply it before any
	// worker starts and the pool inherits it.
	_ = model.os_profile_apply_scheduling(exec_profile)
	session.exec_profile = exec_profile
	session.cpu_threads = resources.threads
	session.gpu_submit_tokens = resources.gpu.submit_slice_tokens

	file, open_err := gguf.open(path, .Auto)
	if open_err != .None {
		fmt.eprintfln("ternshift: cannot open %s: %v", path, open_err)
		return session, false
	}
	session.file = file

	weights, weights_err := model.lfm3_weights_load(file)
	if weights_err != .None {
		fmt.eprintfln("ternshift: %s is not a usable LFM3 file: %s", path, model.lfm3_error_string(weights_err))
		return session, false
	}
	session.weights = weights

	cfg := &session.weights.cfg
	positions := max_seq
	if positions <= 0 || positions > cfg.context_length {
		positions = cfg.context_length
	}

	if device == .Cpu {
		if !open_cpu_engine(session, positions, resources.threads) {
			return session, false
		}
	} else if vk_err := open_vk_engine(session, positions, vk_profile, score_batch, resources.gpu.low_priority); vk_err != .None {
		if device == .Vk {
			fmt.eprintfln("ternshift: --device vk needs a Vulkan compute device: %s", model.lfm3_vk_error_string(vk_err))
			return session, false
		}
		fmt.eprintfln("ternshift: Vulkan unavailable (%s), using the CPU", model.lfm3_vk_error_string(vk_err))
		if !open_cpu_engine(session, positions, resources.threads) {
			return session, false
		}
	}
	if vk_profile {
		if _, on_gpu := session.engine.(^Lfm3_Vk_Engine); !on_gpu {
			fmt.eprintfln("ternshift: --profile-vk needs the Vulkan backend; ignored on the CPU")
		}
	}

	loaded, tokenizer_err := model.load_tokenizer(file)
	if tokenizer_err != .None {
		fmt.eprintfln("ternshift: cannot build the tokenizer: %v", tokenizer_err)
		return session, false
	}
	session.tokenizer = loaded
	return session, true
}

// open_cpu_engine allocates the host forward pass for a budget of `budget`
// positions. The engine is attached to the session first, so a failure part way
// through is cleaned up by `close_session`.
@(private)
open_cpu_engine :: proc(session: ^Session, budget, threads: int) -> bool {
	engine, allocation_err := new(Lfm3_Cpu_Engine)
	if allocation_err != nil {
		fmt.eprintfln("ternshift: cannot allocate the CPU engine: %v", allocation_err)
		return false
	}
	session.engine = engine

	cfg := &session.weights.cfg
	state, state_err := model.lfm3_state_init(cfg, budget)
	if state_err != .None {
		fmt.eprintfln("ternshift: cannot allocate the inference state: %v", state_err)
		return false
	}
	engine.state = state

	// The forward pass multiplies full-precision activations, so the quantized
	// activation workspace stays at one row: it is part of the kernel API, not a
	// buffer this model reads.
	max_cols := max(cfg.feed_forward_length, 3*cfg.embedding_length)
	scratch_err := cpu.scratch_init(&engine.scratch, max_cols, 1)
	if scratch_err != .None {
		fmt.eprintfln("ternshift: cannot allocate the kernel workspace: %v", scratch_err)
		return false
	}

	pool_err := tensor.thread_pool_init(&engine.pool, threads)
	if pool_err != .None {
		fmt.eprintfln("ternshift: cannot start %d threads: %v", threads, pool_err)
		return false
	}
	return true
}

// open_vk_engine uploads the model to a Vulkan device sized for `budget`
// positions. `score_batch` enables the all-rows scorer used by perplexity; the
// prefill depth is lifted to at least `score_batch` so a scored batch is never
// clamped below what the caller asked for. `low_priority` asks the driver for a
// low queue priority. On failure nothing is attached to the session, and the
// caller decides whether to fall back.
@(private)
open_vk_engine :: proc(
	session: ^Session,
	budget: int,
	profile: bool,
	score_batch: int,
	low_priority: bool,
) -> model.LFM3_Vk_Error {
	engine, allocation_err := new(Lfm3_Vk_Engine)
	if allocation_err != nil {
		return .Out_Of_Memory
	}
	err := model.lfm3_vk_init(
		&engine.exec,
		&session.weights,
		model.LFM3_Vk_Options{
			max_seq      = budget,
			max_batch    = max(model.LFM3_VK_MAX_BATCH, score_batch),
			profile      = profile,
			low_priority = low_priority,
			score_batch  = score_batch,
		},
	)
	if err != .None {
		free(engine)
		return err
	}
	session.engine = engine
	return .None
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
	switch engine in session.engine {
	case ^Lfm3_Cpu_Engine:
		tensor.thread_pool_destroy(&engine.pool)
		cpu.scratch_destroy(&engine.scratch)
		model.lfm3_state_destroy(&engine.state)
		free(engine)
	case ^Lfm3_Vk_Engine:
		model.lfm3_vk_destroy(&engine.exec)
		free(engine)
	}
	session.engine = nil
	model.lfm3_weights_destroy(&session.weights)
	gguf.close(session.file)
	session^ = {}
}

// session_device_name is the backend label reports print.
session_device_name :: proc(session: ^Session) -> string {
	if _, on_gpu := session.engine.(^Lfm3_Vk_Engine); on_gpu {
		return "vk"
	}
	return "cpu"
}

// session_profile_name is the execution profile label reports print.
session_profile_name :: proc(session: ^Session) -> string {
	switch session.exec_profile {
	case .Balanced:
		return "balanced"
	case .Performance:
		return "performance"
	}
	return "balanced"
}

// session_prefill_chunk is the deepest prompt batch one submission may carry.
// The CPU runs the full PREFILL_CHUNK; a balanced Vulkan run slices it so a
// non-preemptible dispatch keeps the GPU free for the compositor. Performance
// submits the full batch, which is what benchmarks measure.
session_prefill_chunk :: proc(session: ^Session) -> int {
	if _, on_gpu := session.engine.(^Lfm3_Vk_Engine); on_gpu {
		if session.gpu_submit_tokens > 0 {
			return min(session.gpu_submit_tokens, PREFILL_CHUNK)
		}
	}
	return PREFILL_CHUNK
}

// session_reset clears every cache and history so the engine can serve a fresh
// sequence.
session_reset :: proc(session: ^Session) {
	switch engine in session.engine {
	case ^Lfm3_Cpu_Engine:
		model.lfm3_state_reset(&engine.state)
	case ^Lfm3_Vk_Engine:
		vk_check(model.lfm3_vk_reset(&engine.exec), "state reset")
	}
}

// session_forward_tokens runs `tokens` starting at `start_pos`, optionally
// returning the logits of the last token. The result borrows engine storage and
// stays valid until the next forward call.
session_forward_tokens :: proc(
	session: ^Session,
	tokens: []i32,
	start_pos: int,
	compute_last_logits: bool,
) -> []f32 {
	switch engine in session.engine {
	case ^Lfm3_Cpu_Engine:
		return model.lfm3_forward_batch(
			w = &session.weights,
			state = &engine.state,
			scratch = &engine.scratch,
			pool = &engine.pool,
			token_ids = tokens,
			start_pos = start_pos,
			compute_last_logits = compute_last_logits,
		)
	case ^Lfm3_Vk_Engine:
		ids := make([]u32, len(tokens))
		defer delete(ids)
		for token, index in tokens {
			ids[index] = u32(token)
		}
		logits, err := model.lfm3_vk_forward_batch(&engine.exec, ids, start_pos, compute_last_logits)
		vk_check(err, "prefill")
		return logits
	}
	return nil
}

// session_forward_token runs one token at `position` and returns its full logits.
session_forward_token :: proc(session: ^Session, token: i32, position: int) -> []f32 {
	switch engine in session.engine {
	case ^Lfm3_Cpu_Engine:
		return model.lfm3_forward_token(
			&session.weights,
			&engine.state,
			&engine.scratch,
			&engine.pool,
			token,
			position,
			true,
		)
	case ^Lfm3_Vk_Engine:
		ids := [1]u32{u32(token)}
		logits, err := model.lfm3_vk_forward_batch(&engine.exec, ids[:], position, true)
		vk_check(err, "decode")
		return logits
	}
	return nil
}

// session_greedy_token runs one token at `position` and returns the greedy choice
// for the next one. The Vulkan path reduces the logits on the device and
// downloads only the per-workgroup candidates.
session_greedy_token :: proc(session: ^Session, token: i32, position: int) -> i32 {
	if engine, on_gpu := session.engine.(^Lfm3_Vk_Engine); on_gpu {
		index, err := model.lfm3_vk_forward_token_argmax(&engine.exec, u32(token), position)
		vk_check(err, "decode")
		return i32(index)
	}
	return argmax_token(session_forward_token(session, token, position))
}

// session_forward_all_logits writes one row of logits per token of `tokens` into
// `out`, which must hold len(tokens) * vocab floats. Perplexity needs every row.
// The Vulkan executor materializes all rows in one batched scorer call
// (`lfm3_vk_forward_batch_logits`) when it was opened with a `score_batch`;
// calls are chunked to that depth so any scored length fits. An executor opened
// without a scorer falls back to stepping one token at a time.
session_forward_all_logits :: proc(session: ^Session, tokens: []i32, start_pos: int, out: []f32) {
	switch engine in session.engine {
	case ^Lfm3_Cpu_Engine:
		_ = model.lfm3_forward_batch_logits(
			w = &session.weights,
			state = &engine.state,
			scratch = &engine.scratch,
			pool = &engine.pool,
			token_ids = tokens,
			start_pos = start_pos,
			out = out,
		)
	case ^Lfm3_Vk_Engine:
		vocab := session.weights.cfg.vocab_size
		if engine.exec.score_batch <= 0 {
			for token, index in tokens {
				logits := session_forward_token(session, token, start_pos + index)
				copy(out[index*vocab:(index + 1)*vocab], logits)
			}
		} else {
			ids := make([]u32, len(tokens))
			defer delete(ids)
			for token, index in tokens {
				ids[index] = u32(token)
			}
			offset := 0
			for offset < len(tokens) {
				taken := min(engine.exec.score_batch, len(tokens) - offset)
				vk_check(
					model.lfm3_vk_forward_batch_logits(
						&engine.exec,
						ids[offset:offset + taken],
						start_pos + offset,
						out[offset*vocab:(offset + taken)*vocab],
					),
					"perplexity scoring",
				)
				offset += taken
			}
		}
	}
}

// session_profile_set turns GPU timestamps on or off for the Vulkan backend. Turning
// them on clears the accumulated timings; turning them off keeps what was recorded
// so it can still be printed. It does nothing on the CPU.
session_profile_set :: proc(session: ^Session, enabled: bool) {
	if engine, on_gpu := session.engine.(^Lfm3_Vk_Engine); on_gpu {
		if enabled {
			model.lfm3_vk_profile_reset(&engine.exec)
		}
		model.lfm3_vk_profile_enable(&engine.exec, enabled)
	}
}

// session_print_profile writes the per-op GPU timing table to stderr. Times are
// averaged over the forwards recorded since the last reset.
session_print_profile :: proc(session: ^Session) {
	engine, on_gpu := session.engine.(^Lfm3_Vk_Engine)
	if !on_gpu {
		return
	}
	profile := &engine.exec.profile
	if profile.forwards == 0 {
		fmt.eprintfln("vk profile: no GPU timestamps were recorded (timestamp queries unavailable?)")
		return
	}

	total: u64 = 0
	for ns in profile.ns {
		total += ns
	}
	forwards := f64(profile.forwards)
	fmt.eprintfln(
		"vk profile: %d forwards, GPU %.3f ms per forward",
		profile.forwards,
		f64(total)/forwards/1e6,
	)
	fmt.eprintfln("  %-12s %10s %12s %14s %8s", "op", "dispatches", "total ms", "us/forward", "share")
	for index in 0 ..< model.LFM3_VK_OP_COUNT {
		op := model.LFM3_Vk_Op(index)
		if profile.calls[op] == 0 {
			continue
		}
		share := total > 0 ? f64(profile.ns[op])/f64(total)*100 : 0
		fmt.eprintfln(
			"  %-12s %10d %12.3f %14.1f %7.1f%%",
			model.lfm3_vk_op_name(op),
			profile.calls[op],
			f64(profile.ns[op])/1e6,
			f64(profile.ns[op])/forwards/1e3,
			share,
		)
	}
}

// vk_check turns a Vulkan executor failure into a CLI failure with the stage that
// hit it.
@(private)
vk_check :: proc(err: model.LFM3_Vk_Error, stage: string) {
	if err != .None {
		fail(fmt.tprintf("Vulkan %s failed: %s", stage, model.lfm3_vk_error_string(err)))
	}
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

// vram_used_bytes reads the VRAM in use from the first DRM card that exposes the
// amdgpu counter. It reports false when no card does, for example on the CPU.
vram_used_bytes :: proc() -> (bytes: u64, ok: bool) {
	for card in 0 ..< 16 {
		path := fmt.tprintf("/sys/class/drm/card%d/device/mem_info_vram_used", card)
		data, read_err := os.read_entire_file(path, context.allocator)
		if read_err != nil {
			continue
		}
		value, parsed := strconv.parse_u64(strings.trim_space(string(data)))
		delete(data, context.allocator)
		if parsed {
			return value, true
		}
	}
	return 0, false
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
