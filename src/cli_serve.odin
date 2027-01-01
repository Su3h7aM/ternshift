package main

import "base:runtime"
import "core:encoding/base64"
import "core:fmt"
import "core:math/rand"
import "core:mem"
import "core:mem/virtual"
import "core:nbio"
import "core:net"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:sync"
import "core:thread"
import "core:time"
import chat "./chat"
import decision "./decision"
import gguf "./gguf"
import http "./http"
import mmproj "./mmproj"
import model "./model"
import sse "./sse"
import tokenizer "./tokenizer"
import tracy "./tracy"

// SERVE_BODY_LIMIT bounds a request body. Long agent conversations with many
// tools reach a few MiB; anything far larger is refused before it is parsed.
SERVE_BODY_LIMIT :: 64 * mem.Megabyte

// SERVE_HTTP_THREADS is the number of server threads. Generation runs on its
// own worker, so the server threads only parse, tokenize and send.
SERVE_HTTP_THREADS :: 4
SERVE_QUEUE_LIMIT :: 2 * SERVE_HTTP_THREADS

// Serve_Kind names the API a job answers.
Serve_Kind :: enum u8 {
	Chat,
	Completion,
	// Transcription is POST /v1/audio/transcriptions.
	Transcription,
	// Speech is POST /v1/audio/speech: LFM3-Audio text-to-speech.
	Speech,
	// Decision is POST /v1/systemone: one stateless packed d1 pass.
	Decision,
	// Realtime is GET /v1/realtime: a WebSocket speech-to-speech session.
	Realtime,
	// Lora_Control is POST/DELETE /lora-adapters: runtime adapter load or unload.
	Lora_Control,
}

// SERVE_DECISION_TYPE is the `lfm3.decision.type` of the d1 models serve runs.
SERVE_DECISION_TYPE :: "lfm3-d1"

// Serve_Finish is why a generation ended, in OpenAI's `finish_reason` terms.
Serve_Finish :: enum u8 {
	Stop,
	Length,
	Tool_Calls,
	Cancelled,
}

when tracy.ENABLED {
	Serve_Trace :: struct {
		id:         u64,
		queued:     time.Tick,
		started:    time.Tick,
		first:      time.Tick,
		prefill_ns: i64,
		decode_ns:  i64,
		prompt:     int,
		cached:     int,
		output:     int,
		reason:     string,
	}
	Serve_Trace_State :: struct {
		next_id:     u64,
		queue_depth: int,
	}
} else {
	Serve_Trace :: struct {}
	Serve_Trace_State :: struct {}
}

// Serve_Job is one accepted request. The server thread that handled it fills
// it in its own arena, the generation worker runs it, and then either the
// server thread (a whole response) or the worker (a stream) frees it.
Serve_Job :: struct {
	arena:       virtual.Arena,
	allocator:   mem.Allocator,
	kind:        Serve_Kind,
	request:     chat.Request,
	prompt:      []i32,
	images:      []string,
	// audios are the raw WAV bytes of each clip, in prompt order.
	audios:      []string,
	// transcription holds what the transcription response needs.
	transcription: Serve_Transcription,
	// speech holds the parsed speech request of a Speech job.
	speech: chat.Speech_Request,
	// plan is the packed d1 request of a Decision job.
	plan:        decision.Plan,
	// realtime is the WebSocket session of a Realtime job.
	realtime:    ^Realtime_Connection,
	// lora_path and lora_scale carry one synchronized LoRA control request.
	lora_path:   string,
	lora_scale:  f32,
	// decision_images are the encoded d1 pictures injected at plan.image_spans.
	decision_images: []mmproj.Encoded_Image,
	// decision_device are the Vulkan encoder outputs (empty on the CPU path).
	decision_device: []model.Vision_Vk_Output,
	thinking:    bool,
	params:      model.Sampler_Params,
	max_tokens:  int,
	id:          string,
	created:     i64,
	model_name:  string,
	// Set on the server thread; the worker only posts back to `loop`.
	response:    ^http.Response,
	loop:        ^nbio.Event_Loop,
	stream:      ^http.Stream,
	stream_ready: sync.Wait_Group,
	// The finished non-streaming response.
	status:      http.Status,
	body:        string,
	// content_type overrides application/json for a whole response.
	content_type: string,
	trace: Serve_Trace,
}

// Serve_Transcription is the response shape of a transcription job and, once
// the clip was encoded, its length.
Serve_Transcription :: struct {
	response_format: string,
	language:        string,
	duration:        f64,
}

// Serve_Config holds what the command line set for every request.
Serve_Config :: struct {
	model_name: string,
	model_path: string,
	eos:        string,
	api_key:    string,
	template:   chat.Template,
	// chat_template is the Jinja source in the model file. Clients read from it
	// if the model has a switch for its reasoning.
	chat_template: string,
	// audio is set for an LFM3 model with an LFM3-Audio projector.
	audio:      bool,
	// speech is set for an LFM3 model whose projector carries the speech
	// generator and codec.
	speech:     bool,
	// decision_type is `lfm3.decision.type` of a non-causal d1 model, else "".
	decision_type: string,
	bos:        string,
	defaults:   model.Sampler_Params,
	seed_set:   bool,
}

// Serve_State is the server: the open session, the job queue and the prefix
// cache. Only the worker touches the session and the cache.
Serve_State :: struct {
	session:    ^Session,
	config:     Serve_Config,
	server:     http.Server,
	mutex:      sync.Mutex,
	cond:       sync.Cond,
	queue:      [dynamic]^Serve_Job,
	stopping:   bool,
	// cached holds the tokens whose KV rows the engine holds now, from
	// position 0.
	cached:     [dynamic]i32,
	// cached_ahead is set when the engine ran past the end of `cached`. Its
	// recurrent state is then useless, but the KV rows of `cached` are valid.
	// Without it, a prompt that extends `cached` only runs the new tokens.
	cached_ahead: bool,
	checkpoint: Serve_Checkpoint,
	marks:      Serve_Marks,
	tiers:      Serve_Tiers,
	stop_ids:   [dynamic]i32,
	// tag_text maps the control tokens that carry chat syntax to their
	// spelling. Qwen4 marks `</think>` and `<tool_call>` as control tokens,
	// and Inkling-2 writes all its message syntax in control tokens; decoding
	// leaves those out, but the output parser needs to see them.
	tag_text:   map[i32]string,
	// session_serial changes whenever a job mutates the engine session, so a
	// realtime session cache can tell whether its KV state is still current.
	session_serial: u64,
	// lora_path and lora_scale describe the active adapter for GET responses.
	// lora_path is heap owned and protected by state.mutex.
	lora_path:  string,
	lora_scale: f32,
	trace: Serve_Trace_State,
}

// SERVE_CTX_DEFAULT is the context size, in tokens, without --ctx.
SERVE_CTX_DEFAULT :: 8192

// SERVE_OUTPUT_TAGS are the template tags the output parser reads.
SERVE_OUTPUT_TAGS :: [?]string{chat.THINK_OPEN, chat.THINK_CLOSE, chat.TOOL_CALL_OPEN, chat.TOOL_CALL_CLOSE}

@(disabled = !tracy.ENABLED)
serve_trace_enqueued :: proc(state: ^Serve_State, job: ^Serve_Job) {
	when tracy.ENABLED {
		state.trace.next_id += 1
		job.trace.id = state.trace.next_id
		job.trace.queued = time.tick_now()
	}
}

@(disabled = !tracy.ENABLED)
serve_trace_queue_depth :: proc(state: ^Serve_State) {
	when tracy.ENABLED {
		depth := len(state.queue)
		if depth != state.trace.queue_depth {
			state.trace.queue_depth = depth
			tracy.plot("serve.queue_depth", f64(depth))
		}
	}
}

@(disabled = !tracy.ENABLED)
serve_trace_begin :: proc(job: ^Serve_Job) {
	when tracy.ENABLED {
		job.trace.started = time.tick_now()
		if job.trace.queued == {} {
			job.trace.queued = job.trace.started
		}
		job.trace.reason = "error"
	}
}

@(disabled = !tracy.ENABLED)
serve_trace_prefill :: proc(job: ^Serve_Job, seconds: f64, prompt, cached: int) {
	when tracy.ENABLED {
		job.trace.prefill_ns = i64(seconds * 1e9 + 0.5)
		job.trace.prompt = prompt
		job.trace.cached = cached
	}
}

@(disabled = !tracy.ENABLED)
serve_trace_first_token :: proc(job: ^Serve_Job) {
	when tracy.ENABLED {
		if job.trace.first == {} {
			job.trace.first = time.tick_now()
		}
	}
}

@(disabled = !tracy.ENABLED)
serve_trace_usage :: proc(job: ^Serve_Job, usage: Serve_Usage, finish: Serve_Finish) {
	when tracy.ENABLED {
		job.trace.decode_ns = i64(usage.decode_seconds * 1e9 + 0.5)
		job.trace.output = usage.completion_tokens
		job.trace.reason = finish == .Stop ? "stop" : finish == .Length ? "length" : finish == .Tool_Calls ? "tool_calls" : "cancelled"
	}
}

@(disabled = !tracy.ENABLED)
serve_trace_end :: proc(job: ^Serve_Job) {
	when tracy.ENABLED {
		queue_ns := max(time.duration_nanoseconds(time.tick_diff(job.trace.queued, job.trace.started)), i64(0))
		ttft_ns := i64(0)
		if job.trace.first != {} {
			ttft_ns = max(time.duration_nanoseconds(time.tick_diff(job.trace.queued, job.trace.first)), i64(0))
		}
		reason := job.trace.reason
		if reason == "" {
			reason = "error"
		}
		text := fmt.tprintf(
			"serve.request id=%d queue_ns=%d prefill_ns=%d ttft_ns=%d decode_ns=%d prompt=%d cached=%d output=%d reason=%s",
			job.trace.id, queue_ns, job.trace.prefill_ns, ttft_ns, job.trace.decode_ns,
			job.trace.prompt, job.trace.cached, job.trace.output, reason,
		)
		tracy.message(text)
	}
}

serve_options :: proc(args: []string) -> Options {
	return options_parse(
		args,
		[]string{
			NGRAM_OPTION,
			"lora",
			"mmproj",
			"cache-type-k", "cache-type-v", KV_RAM_OPTION,
			KV_CACHE_RAM_OPTION, KV_CACHE_DISK_OPTION,
			"host",
			"port",
			"ctx",
			"threads",
			"device",
			"prio",
			"slab-limit",
			"alias",
			"api-key",
			"temp",
			"top-k",
			"top-p",
			"repeat-penalty",
			"seed",
			"mtp", "draft", "draft-model", DRAFT_TREE_OPTION,
			SPEC_GATE_OPTION, ADAPTIVE_DEPTH_OPTION, RESERVE_MTP_OPTION,
			"mtp-active", "mtp-resident",
			"models-dir",
			"models-preset",
			"models-max",
			"no-models-autoload",
		},
	)
}

// command_serve loads a model and answers the OpenAI chat and completion APIs
// over HTTP until SIGINT.
command_serve :: proc(args: []string) {
	options := serve_options(args)
	defer options_destroy(&options)
	if len(options.positional) == 0 {
		command_router(&options)
		return
	}
	path := model_path(&options)
	host := option_string(&options, "host", "127.0.0.1")
	port := option_int(&options, "port", 9931)
	if port <= 0 || port > 65535 {
		fail("--port needs a number from 1 to 65535")
	}
	ctx := option_int(&options, "ctx", SERVE_CTX_DEFAULT)
	if ctx <= 0 {
		fail("--ctx must be positive")
	}
	// Speculative decoding mirrors `run`: greedy requests keep the
	// zero-readback argmax fast path, and sampling requests run exact
	// speculative sampling.
	mtp_drafts, mtp_auto := option_mtp_drafts_auto(&options)
	draft_max := max(model.LFM3_VK_SPEC_MAX_M - 1, model.QWEN4_VK_SPEC_MAX_DRAFT_NGRAM)
	ngram_drafts, ngram_failure := parse_draft_count(&options, "draft", draft_max)
	if ngram_failure != "" {
		fail(ngram_failure)
	}
	draft_path, use_dflash := options.named["draft-model"]
	if use_dflash && (draft_path == "" || mtp_drafts > 0 || ngram_drafts > 0) {
		fail("--draft-model requires a path and cannot be combined with --draft or --mtp")
	}
	if mtp_drafts > 0 && ngram_drafts > 0 {
		fail("--mtp and --draft cannot be combined")
	}
	mtp_active := option_int(&options, "mtp-active", 0)
	mtp_resident := option_int(&options, "mtp-resident", 0)
	if mtp_active < 0 || mtp_active > 8 || mtp_resident < 0 || mtp_resident > 256 {
		fail("--mtp-active must be 0..8 and --mtp-resident 0..256")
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
	address, address_ok := serve_parse_host(host)
	if !address_ok {
		fail(fmt.tprintf("--host needs an IP address or localhost, got %q", host))
	}
	state := new(Serve_State)
	defer free(state)
	state.config = {
		api_key  = option_string(&options, "api-key", os.get_env("TERNSHIFT_API_KEY", context.temp_allocator)),
		defaults = {
			temp           = option_f32(&options, "temp", 0.8),
			top_k          = i32(option_int(&options, "top-k", 40)),
			top_p          = option_f32(&options, "top-p", 0.95),
			repeat_penalty = option_f32(&options, "repeat-penalty", 1.0),
			repeat_last_n  = 64,
			seed           = option_u64(&options, "seed", 0),
		},
		seed_set = "seed" in options.named,
	}

	session, opened := open_session(
		path, ctx, option_threads(&options), option_device(&options), option_prio(&options),
		qwen4_mtp = mtp_drafts > 0,
		qwen4_mtp_reserve = reserve_mtp || ngram_drafts > 0,
		qwen4_mtp_resident = mtp_resident,
		qwen4_slab_limit = option_slab_limit(&options),
		ngram_path = option_string(&options, NGRAM_OPTION, ""),
		options = serve_session_options(&options),
		draft_path = draft_path,
	)
	if !opened {
		os.exit(1)
	}
	defer destroy_session(session)
	if use_dflash && session.lfm_dflash2 == nil {
		fail("serve --draft-model requires an LFM3-DFlash2 draft on Vulkan")
	}
	if mtp_drafts > 0 || ngram_drafts > 0 {
		if serve_setup_spec(session, mtp_drafts, ngram_drafts, mtp_active, mtp_resident, spec_gate, adaptive_depth, mtp_auto) != "" {
			os.exit(1)
		}
	}
	if session.arch == .Lfm3 && !session.weights.cfg.causal && session.weights.cfg.decision_type != SERVE_DECISION_TYPE {
		fail(lfm3_generative_gate_error(&session.weights.cfg, path))
	}
	if !serve_state_setup(state, session, option_string(&options, "alias", file_stem(path)), path) {
		fail("serve does not know the chat template of this model")
	}
	defer serve_state_teardown(state)
	serve_tiers_open(state, &options)
	run_info(session, &options, &state.config.defaults, state.config.seed_set)

	worker := thread.create_and_start_with_poly_data(state, serve_worker)
	if worker == nil {
		fail("cannot start the generation worker")
	}
	defer {
		if sync.mutex_guard(&state.mutex) {
			state.stopping = true
		}
		sync.cond_broadcast(&state.cond)
		thread.join(worker)
		thread.destroy(worker)
	}

	opts := http.Default_Server_Opts
	opts.thread_count = SERVE_HTTP_THREADS
	if err := http.listen(&state.server, {address = address, port = port}, opts); err != nil {
		fail(fmt.tprintf("cannot listen on %s:%d: %v", host, port, err))
	}
	if err := http.server_shutdown_on_interrupt(&state.server); err != nil {
		fail(fmt.tprintf("cannot watch for SIGINT: %v", err))
	}
	log_line(
		"serving %s at http://%s:%d/v1 (%s, %s priority, ctx %d)",
		state.config.model_name, host, port, session_device_name(session), session_prio_name(session), session.ctx,
	)
	handler := http.Handler {
		user_data = state,
		handle    = serve_handle,
	}
	if err := http.serve(&state.server, handler); err != nil {
		log_line("server stopped: %v", err)
	}
}

// serve_setup_spec arms Qwen4 speculative decoding on an open session,
// mirroring the bench wiring. It returns "" on success (the state then
// lives on the session) or a diagnostic; the caller exits the process.
@(private)
serve_setup_spec :: proc(
	session: ^Session,
	mtp_drafts, ngram_drafts, mtp_active, mtp_resident: int,
	spec_gate, adaptive_depth: bool,
	mtp_auto := false,
) -> string {
	if session.arch == .Lfm3 {
		if mtp_drafts > 0 {
			return "--mtp needs a Qwen4 model"
		}
		engine, on_gpu := session.engine.(^Lfm3_Vk_Engine)
		if !on_gpu {
			return "--draft needs the LFM3 Vulkan backend"
		}
		window := max(model.NGRAM_MIN_WINDOW, session.ctx)
		session.lfm_spec = new(model.LFM3_Vk_Spec_State)
		if init_err := model.lfm3_vk_spec_init(session.lfm_spec, &engine.exec, window, ngram_drafts); init_err != .None {
			return fmt.tprintf("cannot initialize LFM3 prompt lookup: %s", model.lfm3_vk_error_string(init_err))
		}
		session.lfm_spec.gate.enabled = spec_gate
		return ""
	}
	if session.arch != .Qwen4 {
		return "--mtp and Qwen4 --draft need a Qwen4 model"
	}
	if mtp_auto && (adaptive_depth || !spec_gate) {
		return "--mtp auto requires the SpecGate and cannot be combined with --adaptive-depth"
	}
	engine, on_gpu := session.engine.(^Qwen4_Vk_Engine)
	if !on_gpu || !engine.exec.trunk_enabled {
		return "--mtp and Qwen4 --draft need the Qwen4 Vulkan trunk"
	}
	opts: model.Qwen4_Vk_Spec_Options
	mtp_arg: ^model.Qwen4_Mtp_Weights
	session.spec_weights = new(model.Qwen4_Mtp_Weights)
	if mtp_drafts > 0 {
		parent_fitq := &session.qwen4.fitq if session.qwen4.is_fitq else nil
		weights, load_err := model.qwen4_mtp_weights_load(session.file, session.qwen4.cfg, parent_fitq = parent_fitq)
		if load_err != .None {
			return fmt.tprintf("cannot load Qwen4 MTP weights: %s", model.qwen4_error_string(load_err))
		}
		session.spec_weights^ = weights
		mtp_arg = session.spec_weights
		opts = model.qwen4_mtp_options(mtp_drafts, mtp_auto)
		if mtp_resident > 0 {
			opts.mtp_gpu.resident_experts = mtp_resident
		}
		if mtp_active > 0 {
			top_k := session.qwen4.cfg.expert_used_count
			if mtp_active > top_k {
				return fmt.tprintf("--mtp-active must be 0..%d for this model (its routed top-k)", top_k)
			}
			opts.mtp_gpu.active_experts = mtp_active
		}
	}
	if ngram_drafts > 0 {
		opts.enable_ngram = true
		opts.max_draft_ngram = ngram_drafts
	}
	opts.disable_adaptive_gate = !spec_gate
	opts.adaptive_depth = adaptive_depth
	session.spec = new(model.Qwen4_Vk_Spec_State)
	if init_err := model.qwen4_vk_spec_init(session.spec, &engine.exec, &engine.state, mtp_arg, opts, &engine.pool); init_err != .None {
		return fmt.tprintf(
			"cannot initialize Qwen4 speculative decode: %s (%s)",
			model.qwen4_vk_spec_error_string(init_err),
			model.qwen4_mtp_vk_error_string(session.spec.last_mtp_err),
		)
	}
	return ""
}

// serve_state_setup fills the parts of `state` that follow the open session:
// the template, the stop tokens, the prefix cache and the output tags. It
// fails when the model's chat template is unknown.
@(private)
serve_state_setup :: proc(state: ^Serve_State, session: ^Session, model_name, model_path: string) -> bool {
	state.session = session
	state.config.model_name = model_name
	state.config.model_path = model_path
	template, template_ok := chat_template_of(session)
	if !template_ok {
		return false
	}
	state.config.template = template
	state.config.chat_template, _ = gguf.get_string(session.file, "tokenizer.chat_template")
	state.config.audio = session_has_audio(session)
	state.config.speech = session_has_speech(session)
	if session.arch == .Lfm3 && !session.weights.cfg.causal {
		state.config.decision_type = session.weights.cfg.decision_type
	}
	config := &session.tokenizer.config
	if config.bos_id >= 0 && int(config.bos_id) < len(config.tokens) {
		state.config.bos = config.tokens[config.bos_id]
	}
	if config.eos_id >= 0 && int(config.eos_id) < len(config.tokens) {
		state.config.eos = config.tokens[config.eos_id]
	}
	append(&state.stop_ids, config.eos_id)
	for name in ([]string{CHAT_IM_END, "<|endoftext|>", chat_end_token(template)}) {
		if id, found := session.tokenizer.special_ids[name]; found && !serve_is_stop_id(state, id) {
			append(&state.stop_ids, id)
		}
	}
	// The worker runs each job with the job's arena as context.allocator, so
	// everything that outlives a job gets the heap allocator here, up front.
	state.cached = make([dynamic]i32, 0, session.ctx)
	state.queue = make([dynamic]^Serve_Job)
	state.checkpoint.tokens = make([dynamic]i32, 0, session.ctx)
	state.checkpoint.logits = make([dynamic]f32)
	state.checkpoint.res_hc = make([dynamic]f32)
	state.tag_text = make(map[i32]string)
	for tag in SERVE_OUTPUT_TAGS {
		if id, found := session.tokenizer.special_ids[tag]; found {
			state.tag_text[id] = tag
		}
	}
	if template == .Inkling2 {
		for tag in chat.INKLING2_TAGS {
			if id, found := session.tokenizer.special_ids[tag]; found {
				state.tag_text[id] = tag
			}
		}
	}
	serve_checkpoint_init(&state.checkpoint, session)
	for &slot in state.marks.slots {
		slot.res_hc = make([dynamic]f32)
	}
	for &slot in state.marks.prefix {
		slot.res_hc = make([dynamic]f32)
	}
	serve_lora_update_info(state)
	return true
}

@(private)
serve_state_teardown :: proc(state: ^Serve_State) {
	serve_tiers_close(state)
	serve_checkpoint_destroy(&state.checkpoint)
	serve_marks_destroy(&state.marks)
	delete(state.tag_text)
	delete(state.stop_ids)
	delete(state.lora_path, runtime.heap_allocator())
	delete(state.cached)
	delete(state.queue)
}

// serve_parse_host reads --host as an IPv4 or IPv6 address; `localhost`
// means the IPv4 loopback.
@(private)
serve_parse_host :: proc(host: string) -> (address: net.Address, ok: bool) {
	if host == "localhost" {
		return net.IP4_Loopback, true
	}
	address = net.parse_address(host)
	return address, address != nil
}

// serve_handle routes one request on a server thread.
@(private)
serve_handle :: proc(handler: ^http.Handler, request: ^http.Request, response: ^http.Response) {
	state := (^Serve_State)(handler.user_data)
	serve_cors(response)
	line := request.line.(http.Requestline)
	path := strings.trim_suffix(request.url.path, "/")
	if line.method == .Options {
		_, _ = http.headers_set(&response.headers, "access-control-allow-methods", "GET, POST, PUT, DELETE, OPTIONS")
		_, _ = http.headers_set(&response.headers, "access-control-allow-headers", "authorization, content-type, x-api-key")
		http.respond(response, http.Status.No_Content)
		return
	}
	if path == "/health" || path == "/v1/health" {
		if failure := session_submission_failure(state.session); failure != "" {
			serve_respond_error(response, .Service_Unavailable, failure, "server_error")
			return
		}
		serve_respond_json(response, .OK, `{"status":"ok"}`)
		return
	}
	if !serve_authorized(state, request) {
		serve_respond_error(response, .Unauthorized, "invalid or missing API key", "authentication_error")
		return
	}
	switch path {
	case "/v1/realtime":
		if line.method != .Get {
			serve_respond_error(response, .Method_Not_Allowed, "use GET with a WebSocket upgrade", "invalid_request_error")
			return
		}
		if refusal := serve_kind_refusal(state, .Realtime); refusal != "" {
			serve_respond_error(response, .Bad_Request, refusal, "invalid_request_error")
			return
		}
		if !state.config.speech {
			serve_respond_error(response, .Bad_Request, "realtime speech requires --mmproj with an LFM3-Audio projector that carries the speech generator", "invalid_request_error")
			return
		}
		serve_realtime_upgrade(state, request, response)
	case "/lora-adapters", "/v1/lora-adapters", "/lora", "/v1/lora":
		#partial switch line.method {
		case .Get:
			serve_respond_json(response, .OK, serve_lora_adapters_json(state, context.temp_allocator))
		case .Post, .Put:
			context_data := new(Serve_Body_Context, context.temp_allocator)
			context_data^ = {state = state, response = response, kind = .Lora_Control}
			http.body(request, SERVE_BODY_LIMIT, context_data, serve_on_body)
		case .Delete:
			control := Serve_Body_Context{state = state, response = response, kind = .Lora_Control}
			serve_on_body(&control, "{}", nil)
		case:
			serve_respond_error(response, .Method_Not_Allowed, "use GET, POST or DELETE", "invalid_request_error")
		}
	case "/v1/models", "/models":
		if line.method != .Get {
			serve_respond_error(response, .Method_Not_Allowed, "use GET", "invalid_request_error")
			return
		}
		serve_respond_json(response, .OK, serve_models_json(state, context.temp_allocator))
	case "/props":
		serve_respond_json(response, .OK, serve_props_json(state, context.temp_allocator))
	case "/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions",
	     "/v1/audio/transcriptions", "/audio/transcriptions",
	     "/v1/audio/speech", "/audio/speech", "/tts",
	     "/v1/systemone", "/systemone":
		if line.method != .Post {
			serve_respond_error(response, .Method_Not_Allowed, "use POST", "invalid_request_error")
			return
		}
		kind := serve_kind_of_path(path)
		if refusal := serve_kind_refusal(state, kind); refusal != "" {
			serve_respond_error(response, .Bad_Request, refusal, "invalid_request_error")
			return
		}
		context_data := new(Serve_Body_Context, context.temp_allocator)
		context_data^ = {state = state, response = response, kind = kind}
		if kind == .Transcription {
			content_type, _ := http.headers_get_unsafe(request.headers, "content-type")
			context_data.content_type = strings.clone(content_type, context.temp_allocator)
		}
		http.body(request, SERVE_BODY_LIMIT, context_data, serve_on_body)
	case:
		serve_respond_error(response, .Not_Found, fmt.tprintf("no route for %s", request.url.path), "invalid_request_error")
	}
}

// serve_kind_of_path names the API a POST path belongs to.
@(private)
serve_kind_of_path :: proc(path: string) -> Serve_Kind {
	switch {
	case path == "/v1/realtime":
		return .Realtime
	case strings.has_suffix(path, "systemone"):
		return .Decision
	case strings.has_suffix(path, "audio/transcriptions"):
		return .Transcription
	case strings.has_suffix(path, "audio/speech"), path == "/tts":
		return .Speech
	case strings.has_suffix(path, "chat/completions"):
		return .Chat
	}
	return .Completion
}

// serve_kind_refusal says why the loaded model cannot answer a `kind` request,
// or returns "". A d1 decision model only answers /v1/systemone and every
// other model only the generative endpoints.
@(private)
serve_kind_refusal :: proc(state: ^Serve_State, kind: Serve_Kind) -> string {
	decision := state.config.decision_type != ""
	if kind == .Decision && !decision {
		return "this model is not a decision model; /v1/systemone needs a d1 model (lfm3.decision.type=lfm3-d1)"
	}
	if kind != .Decision && decision {
		return "this is a d1 decision model; use /v1/systemone"
	}
	return ""
}

// serve_session_options adds what serve needs to the shared session options:
// non-causal d1 decision models are opened rather than rejected.
@(private)
serve_session_options :: proc(options: ^Options) -> Session_Options {
	result := session_options(options)
	result.allow_decision = true
	result.serve_mode = true
	return result
}

@(private)
Serve_Body_Context :: struct {
	state:        ^Serve_State,
	response:     ^http.Response,
	kind:         Serve_Kind,
	// content_type is the request's Content-Type, which carries a multipart
	// boundary.
	content_type: string,
}

// serve_on_body validates a completion request, tokenizes its prompt and
// queues it. Streaming starts only after successful prefill.
@(private)
serve_on_body :: proc(user_data: rawptr, body: http.Body, err: http.Body_Error) {
	context_data := (^Serve_Body_Context)(user_data)
	state := context_data.state
	response := context_data.response
	if err != nil {
		serve_respond_error(response, http.body_error_status(err), "cannot read the request body", "invalid_request_error")
		return
	}
	busy: bool
	if sync.mutex_guard(&state.mutex) {
		busy = state.stopping || len(state.queue) >= SERVE_QUEUE_LIMIT
	}
	if busy {
		serve_respond_error(response, .Service_Unavailable, "generation queue unavailable", "server_error")
		return
	}
	job, alloc_err := new(Serve_Job, runtime.heap_allocator())
	if alloc_err != nil {
		serve_respond_error(response, .Service_Unavailable, "out of memory", "server_error")
		return
	}
	if arena_err := virtual.arena_init_growing(&job.arena); arena_err != nil {
		free(job, runtime.heap_allocator())
		serve_respond_error(response, .Internal_Server_Error, "out of memory", "server_error")
		return
	}
	job.allocator = virtual.arena_allocator(&job.arena)
	job.kind = context_data.kind
	failure: string
	if job.kind == .Decision {
		status: http.Status
		status, failure = serve_prepare_decision(state, job, string(body))
		if failure != "" {
			serve_respond_error(response, status, failure, status == .Not_Implemented ? "server_error" : "invalid_request_error")
			serve_job_free(job)
			return
		}
	} else if job.kind == .Transcription {
		failure = serve_prepare_transcription(state, job, string(body), context_data.content_type)
	} else if job.kind == .Speech {
		failure = serve_prepare_speech(state, job, string(body))
	} else if job.kind == .Lora_Control {
		failure = serve_prepare_lora(job, string(body))
	} else {
		failure = serve_prepare(state, job, string(body))
	}
	if failure != "" {
		// The message lives in the job's arena; the response copies it.
		serve_respond_error(response, .Bad_Request, failure, "invalid_request_error")
		serve_job_free(job)
		return
	}
	job.response = response
	job.loop = nbio.current_thread_event_loop()
	queued := false
	if sync.mutex_guard(&state.mutex) {
		if !state.stopping && len(state.queue) < SERVE_QUEUE_LIMIT {
			_, queue_err := append(&state.queue, job)
			queued = queue_err == nil
			if queued {
				serve_trace_enqueued(state, job)
				serve_trace_queue_depth(state)
			}
		}
	}
	if !queued {
		serve_release_decision(state, job)
		serve_job_free(job)
		serve_respond_error(response, .Service_Unavailable, "generation queue unavailable", "server_error")
		return
	}
	sync.cond_signal(&state.cond)
}

@(private)
serve_begin_stream :: proc(job: ^Serve_Job) {
	response := job.response
	_, _ = http.headers_set(&response.headers, "content-type", "text/event-stream")
	_, _ = http.headers_set(&response.headers, "cache-control", "no-cache")
	response.status = .OK
	job.stream = http.stream_begin(response, runtime.heap_allocator())
	if job.stream != nil {
		job.stream.max_pending = 1024 * 1024
	}
}

// serve_prepare parses the body into the job's arena and turns it into
// prompt tokens and sampling settings.
@(private)
serve_prepare :: proc(state: ^Serve_State, job: ^Serve_Job, body: string) -> (failure: string) {
	tracy.zone("serve.prepare")
	context.allocator = job.allocator
	session := state.session
	request: chat.Request
	request, failure = chat.request_parse(body, job.kind == .Chat)
	if failure != "" {
		return failure
	}
	job.request = request
	prompt_ids: []i32
	encode_err: tokenizer.Tokenize_Error
	if job.kind == .Chat {
		for message in request.messages {
			for part in message.parts {
				#partial switch part.kind {
				case .Image_Data_URI:
					if !serve_takes_images(state) {
						return "image input requires --mmproj with a vision-capable model"
					}
				case .Audio_Data:
					if !state.config.audio {
						return "audio input requires --mmproj with an LFM3-Audio projector"
					}
				}
			}
		}
		prompt, render_failure := chat.render(
			state.config.template,
			request.messages,
			request.tools,
			{
				enable_thinking = request.enable_thinking,
				reasoning_effort = request.reasoning_effort,
				preserve_thinking = request.preserve_thinking,
				bos = state.config.bos,
				omit_think = state.config.audio,
			},
		)
		if render_failure != "" {
			return render_failure
		}
		job.thinking = prompt.thinking
		job.images = prompt.images
		if len(prompt.audios) > 0 {
			job.audios = make([]string, len(prompt.audios))
			for payload, index in prompt.audios {
				bytes, base64_err := base64.decode(payload, base64.DEC_TABLE, job.allocator)
				if base64_err != nil {
					return fmt.aprintf("audio %d is not valid base64", index + 1)
				}
				job.audios[index] = string(bytes)
			}
		}
		protected := make([][2]int, len(prompt.data))
		for span, index in prompt.data {
			protected[index] = {span.start, span.end}
		}
		prompt_ids, encode_err = tokenizer.encode_protected(&session.tokenizer, prompt.text, protected)
	} else {
		prompt_ids, encode_err = tokenizer.encode(&session.tokenizer, request.prompt, true)
	}
	if encode_err != .None {
		return "cannot tokenize the prompt"
	}
	if len(prompt_ids) == 0 {
		return "the prompt is empty"
	}
	if len(prompt_ids) >= session.ctx {
		return fmt.aprintf("the prompt needs %d tokens but the context holds %d; start the server with a larger --ctx", len(prompt_ids), session.ctx)
	}
	job.prompt = prompt_ids
	room := session.ctx - len(prompt_ids)
	job.max_tokens = request.max_tokens < 0 ? room : min(request.max_tokens, room)

	params := state.config.defaults
	sampling := request.sampling
	params.temp = sampling.temperature.? or_else params.temp
	params.top_p = sampling.top_p.? or_else params.top_p
	params.top_k = sampling.top_k.? or_else params.top_k
	params.repeat_penalty = sampling.repeat_penalty.? or_else params.repeat_penalty
	if seed, has_seed := sampling.seed.?; has_seed {
		params.seed = seed
	} else if !state.config.seed_set {
		params.seed = rand.uint64()
	}
	job.params = params
	job.created = time.to_unix_seconds(time.now())
	job.model_name = request.model != "" ? request.model : state.config.model_name
	job.id = fmt.aprintf("%s%x", job.kind == .Chat ? "chatcmpl-" : "cmpl-", rand.uint64())
	return ""
}

// serve_prepare_decision packs a /v1/systemone body into the job's plan. The
// status says how a failure is reported: 400 for a bad, over-budget or
// unencodable request, 501 for what d1 supports upstream but this build does
// not (audio and multiple choice).
@(private)
serve_prepare_decision :: proc(state: ^Serve_State, job: ^Serve_Job, body: string) -> (status: http.Status, failure: string) {
	tracy.zone("serve.prepare")
	context.allocator = job.allocator
	session := state.session
	request, parse_err := decision.parse_request(body)
	if parse_err != .None {
		return serve_decision_error(session, parse_err)
	}
	image_counts: []int
	images: []mmproj.Encoded_Image
	device_outputs: []model.Vision_Vk_Output
	vk_vision: ^model.Vision_Vk
	prepared := false
	defer if !prepared {
		for &image in images {
			mmproj.encoded_image_destroy(&image)
		}
		if vk_vision != nil {
			for &out in device_outputs {
				model.vision_vk_output_destroy(vk_vision, &out)
			}
		}
	}
	if len(request.images) > 0 {
		projector := &session.projector
		if !session.has_projector || projector.vision.projector_type != .LFM3VL || projector.lfm3vl.blocks == nil {
			return .Bad_Request, "image input requires --mmproj with an lfm3vl vision projector"
		}
		images = make([]mmproj.Encoded_Image, len(request.images))
		counts := make([]int, len(request.images))
		if vk_engine, on_vk := session.engine.(^Lfm3_Vk_Engine); on_vk && vk_engine.vision.ready {
			vk_vision = &vk_engine.vision
		}
		if vk_vision != nil {
			device_outputs = make([]model.Vision_Vk_Output, len(request.images))
		}
		for url, index in request.images {
			image, decode_err := mmproj.decode_data_uri(url, mmproj.DEFAULT_MAX_URI_BYTES, job.allocator)
			if decode_err != .None {
				return .Bad_Request, fmt.aprintf("cannot decode image %d: %v", index+1, decode_err)
			}
			encoded: mmproj.Encoded_Image
			if vk_vision != nil {
				out, vk_err := model.vision_vk_encode(vk_vision, projector, image)
				mmproj.image_destroy(&image)
				if vk_err != .None {
					return .Bad_Request, fmt.aprintf("cannot encode image %d: %s", index+1, model.vision_vk_error_string(vk_err))
				}
				device_outputs[index] = out
				encoded = mmproj.Encoded_Image {
					n_tokens = out.n_tokens,
					n_embd   = out.n_embd,
					grid_h   = out.grid_h,
					grid_w   = out.grid_w,
					n_pos    = out.n_tokens,
				}
			} else {
				encode_err: mmproj.Error
				encoded, encode_err = mmproj.encode_image(projector, image, job.allocator)
				mmproj.image_destroy(&image)
				if encode_err != .None {
					return .Bad_Request, fmt.aprintf("cannot encode image %d: %v", index+1, encode_err)
				}
			}
			if encoded.n_tokens <= 0 || encoded.n_tokens > decision.MAX_IMAGE_TOKENS {
				return .Bad_Request, fmt.aprintf("image %d has %d tokens; the limit is %d", index+1, encoded.n_tokens, decision.MAX_IMAGE_TOKENS)
			}
			images[index] = encoded
			counts[index] = encoded.n_tokens
		}
		image_counts = counts
	}
	plan, err := decision.build_request(&session.tokenizer, request, session.ctx, image_counts)
	if err != .None {
		return serve_decision_error(session, err)
	}
	job.decision_images = images
	job.decision_device = device_outputs
	prepared = true
	job.plan = plan
	job.created = time.to_unix_seconds(time.now())
	job.model_name = state.config.model_name
	job.id = fmt.aprintf("sysone-%x", rand.uint64())
	return .OK, ""
}

@(private)
serve_decision_error :: proc(session: ^Session, err: decision.Error) -> (http.Status, string) {
	switch err {
	case .None:
		return .OK, ""
	case .Unsupported:
		return .Not_Implemented, "audio and multiple choice are not supported yet"
	case .Invalid_Request:
		return .Bad_Request, "invalid systemone request"
	case .Too_Many_Positions:
		return .Bad_Request, fmt.aprintf("a set holds at most %d questions", decision.MAX_POSITIONS)
	case .Too_Long:
		return .Bad_Request, fmt.aprintf("the prompt does not fit the context of %d tokens; start the server with a larger --ctx or send fewer questions", session.ctx)
	case .Tokenization, .Invalid_Logits:
		return .Bad_Request, "cannot tokenize the request"
	}
	return .Bad_Request, "invalid systemone request"
}

// serve_transcription_form reads a transcription request's multipart body. The
// result slices `body`.
@(private)
serve_transcription_form :: proc(body, content_type: string) -> (form: chat.Transcription_Form, failure: string) {
	boundary, has_boundary := chat.multipart_boundary(content_type)
	if !has_boundary {
		return {}, "transcriptions need a multipart/form-data body with a boundary"
	}
	parts, parts_failure := chat.multipart_parse(body, boundary)
	if parts_failure != "" {
		return {}, parts_failure
	}
	return chat.transcription_form_parse(parts)
}

// serve_prepare_transcription turns a multipart transcription request into a
// job: the LFM3-Audio ASR prompt with the uploaded clip, decoded greedily.
@(private)
serve_prepare_transcription :: proc(state: ^Serve_State, job: ^Serve_Job, body, content_type: string) -> (failure: string) {
	context.allocator = job.allocator
	session := state.session
	if !state.config.audio {
		return "transcription requires --mmproj with an LFM3-Audio projector"
	}
	form: chat.Transcription_Form
	form, failure = serve_transcription_form(body, content_type)
	if failure != "" {
		return failure
	}
	prompt := chat.render_lfm3_asr(.Transcription, state.config.bos, form.file, form.language, form.prompt)
	protected := make([][2]int, len(prompt.data))
	for span, index in prompt.data {
		protected[index] = {span.start, span.end}
	}
	ids, encode_err := tokenizer.encode_protected(&session.tokenizer, prompt.text, protected)
	if encode_err != .None {
		return "cannot tokenize the prompt"
	}
	if len(ids) >= session.ctx {
		return fmt.aprintf("the prompt needs %d tokens but the context holds %d; start the server with a larger --ctx", len(ids), session.ctx)
	}
	job.prompt = ids
	job.audios = prompt.audios
	job.max_tokens = session.ctx - len(ids)
	job.params = state.config.defaults
	job.params.temp = 0
	job.params.top_k = 1
	job.params.repeat_penalty = 1
	job.transcription = {
		response_format = form.response_format,
		language        = form.language,
	}
	job.created = time.to_unix_seconds(time.now())
	job.model_name = form.model != "" ? form.model : state.config.model_name
	job.id = fmt.aprintf("transcr-%x", rand.uint64())
	return ""
}

// serve_prepare_speech turns an OpenAI `/v1/audio/speech` body into a fresh
// TTS job: the model's TTS prompt tokenized and the requested voice, language
// and response format.
@(private)
serve_prepare_speech :: proc(state: ^Serve_State, job: ^Serve_Job, body: string) -> (failure: string) {
	context.allocator = job.allocator
	session := state.session
	if !state.config.speech {
		return "speech requires --mmproj with an LFM3-Audio projector that carries the speech generator"
	}
	request, parse_failure := chat.speech_request_parse(body, job.allocator)
	if parse_failure != "" {
		return parse_failure
	}
	prompt := chat.render_lfm3_tts(state.config.bos, request.input, request.language, request.voice, job.allocator)
	protected := make([][2]int, len(prompt.data), job.allocator)
	for span, index in prompt.data {
		protected[index] = {span.start, span.end}
	}
	ids, encode_err := tokenizer.encode_protected(&session.tokenizer, prompt.text, protected)
	if encode_err != .None {
		return "cannot tokenize the prompt"
	}
	if len(ids) == 0 {
		return "the prompt is empty"
	}
	if len(ids) >= session.ctx {
		return fmt.aprintf("the prompt needs %d tokens but the context holds %d; start the server with a larger --ctx", len(ids), session.ctx)
	}
	job.prompt = ids
	job.speech = request
	room := session.ctx - len(ids)
	job.max_tokens = min(room, SPEECH_MAX_FRAMES)
	job.params = state.config.defaults
	if seed, has_seed := request.seed.?; has_seed {
		job.params.seed = seed
	} else if !state.config.seed_set {
		job.params.seed = rand.uint64()
	}
	job.created = time.to_unix_seconds(time.now())
	job.model_name = request.model != "" ? request.model : state.config.model_name
	job.id = fmt.aprintf("speech-%x", rand.uint64())
	return ""
}

@(private)
serve_job_free :: proc(job: ^Serve_Job) {
	virtual.arena_destroy(&job.arena)
	free(job, runtime.heap_allocator())
}

@(private)
serve_authorized :: proc(state: ^Serve_State, request: ^http.Request) -> bool {
	key := state.config.api_key
	if key == "" {
		return true
	}
	if value, found := http.headers_get_unsafe(request.headers, "authorization"); found {
		if strings.trim_space(strings.trim_prefix(value, "Bearer ")) == key {
			return true
		}
	}
	if value, found := http.headers_get_unsafe(request.headers, "x-api-key"); found && value == key {
		return true
	}
	return false
}

@(private)
serve_cors :: proc(response: ^http.Response) {
	_, _ = http.headers_set(&response.headers, "access-control-allow-origin", "*")
}

@(private)
serve_respond_json :: proc(response: ^http.Response, status: http.Status, body: string) {
	_, _ = http.headers_set(&response.headers, "content-type", "application/json")
	response.status = status
	_ = http.body_set(response, body)
	http.respond(response)
}

@(private)
serve_error_json :: proc(status: http.Status, message, kind: string, allocator := context.temp_allocator) -> string {
	builder := strings.builder_make(allocator)
	fmt.sbprintf(&builder, `{{"error":{{"code":%d,"message":`, int(status))
	chat.json_write_string(&builder, message)
	strings.write_string(&builder, `,"type":`)
	chat.json_write_string(&builder, kind)
	strings.write_string(&builder, "}}")
	return strings.to_string(builder)
}

@(private)
serve_respond_error :: proc(response: ^http.Response, status: http.Status, message, kind: string) {
	serve_respond_json(response, status, serve_error_json(status, message, kind))
}

// serve_takes_images reports whether a chat can have images.
@(private)
serve_takes_images :: proc(state: ^Serve_State) -> bool {
	return state.session.has_projector && !state.config.audio
}

// serve_write_architecture writes the `architecture` member of a model list
// entry, from which clients learn what they can attach.
@(private)
serve_write_architecture :: proc(builder: ^strings.Builder, image, audio: bool) {
	strings.write_string(builder, `"architecture":{"input_modalities":["text"`)
	if image {
		strings.write_string(builder, `,"image"`)
	}
	if audio {
		strings.write_string(builder, `,"audio"`)
	}
	strings.write_string(builder, `],"output_modalities":["text"]}`)
}

// serve_models_json answers GET /v1/models in llama-server's shape: the
// `data` list the OpenAI clients read, and the `models` list the Ollama style
// clients read.
@(private)
serve_models_json :: proc(state: ^Serve_State, allocator := context.allocator) -> string {
	builder := strings.builder_make(allocator)
	strings.write_string(&builder, `{"models":[{"name":`)
	chat.json_write_string(&builder, state.config.model_name)
	strings.write_string(&builder, `,"model":`)
	chat.json_write_string(&builder, state.config.model_name)
	strings.write_string(
		&builder,
		`,"modified_at":"","size":"","digest":"","type":"model","description":"","tags":[""],"capabilities":["completion"],"parameters":"","details":{"parent_model":"","format":"gguf","family":"","families":[""],"parameter_size":"","quantization_level":""}}],"object":"list","data":[{"id":`,
	)
	chat.json_write_string(&builder, state.config.model_name)
	strings.write_string(&builder, `,"aliases":[],"tags":[],"object":"model",`)
	serve_write_architecture(&builder, serve_takes_images(state), state.config.audio)
	fmt.sbprintf(
		&builder,
		`,"created":%d,"owned_by":"ternshift","meta":{{"n_vocab":%d,"n_ctx":%d}}}}]}}`,
		i64(time.to_unix_seconds(time.now())),
		session_vocab_size(state.session),
		state.session.ctx,
	)
	return strings.to_string(builder)
}

// serve_props_json answers GET /props with the fields llama-server reports
// for a single model.
@(private)
serve_props_json :: proc(state: ^Serve_State, allocator := context.allocator) -> string {
	builder := strings.builder_make(allocator)
	strings.write_string(&builder, `{"model_alias":`)
	chat.json_write_string(&builder, state.config.model_name)
	strings.write_string(&builder, `,"model_path":`)
	chat.json_write_string(&builder, state.config.model_path)
	fmt.sbprintf(
		&builder,
		`,"total_slots":1,"default_generation_settings":{{"n_ctx":%d,"params":{{"temperature":%v,"top_k":%d,"top_p":%v,"repeat_penalty":%v}}}}`,
		state.session.ctx,
		state.config.defaults.temp,
		state.config.defaults.top_k,
		state.config.defaults.top_p,
		state.config.defaults.repeat_penalty,
	)
	strings.write_string(&builder, `,"modalities":{"vision":`)
	strings.write_string(&builder, serve_takes_images(state) ? "true" : "false")
	strings.write_string(&builder, `,"video":false,"audio":`)
	strings.write_string(&builder, state.config.audio ? "true" : "false")
	strings.write_string(&builder, `}`)
	if state.config.decision_type != "" {
		strings.write_string(&builder, `,"decision":{"type":`)
		chat.json_write_string(&builder, state.config.decision_type)
		strings.write_string(&builder, `}`)
	}
	strings.write_string(&builder, `,"endpoint_slots":false`)
	strings.write_string(&builder, `,"endpoint_props":false,"endpoint_metrics":false,"chat_template":`)
	chat.json_write_string(&builder, state.config.chat_template)
	strings.write_string(&builder, `,"chat_template_caps":{"reasoning_effort_levels":[`)
	for level, index in chat.reasoning_effort_levels(state.config.template) {
		if index > 0 {
			strings.write_byte(&builder, ',')
		}
		chat.json_write_string(&builder, level)
	}
	strings.write_string(&builder, `]},"bos_token":`)
	chat.json_write_string(&builder, state.config.bos)
	strings.write_string(&builder, `,"eos_token":`)
	chat.json_write_string(&builder, state.config.eos)
	strings.write_string(&builder, `,"build_info":"ternshift","is_sleeping":false}`)
	return strings.to_string(builder)
}

// SERVE_IDLE_POLL is how often an idle server looks at the card's free VRAM.
@(private)
SERVE_IDLE_POLL :: 1 * time.Second

// session_follow_vram lets an idle engine resize its expert pool. The caller
// owns the session.
@(private)
session_follow_vram :: proc(session: ^Session) {
	if engine, ok := session.engine.(^Qwen4_Vk_Engine); ok && session_submission_failure(session) == "" {
		_ = model.qwen4_vk_hybrid_follow_vram(&engine.exec)
	}
}

// serve_worker runs queued jobs one at a time until the server stops. It owns
// the session.
@(private)
serve_worker :: proc(state: ^Serve_State) {
	when tracy.ENABLED {
		tracy.thread_name("serve.worker")
	}
	for {
		job: ^Serve_Job
		if sync.mutex_guard(&state.mutex) {
			for len(state.queue) == 0 && !state.stopping {
				if !sync.cond_wait_with_timeout(&state.cond, &state.mutex, SERVE_IDLE_POLL) {
					// Idle, but still holding VRAM another program may want.
					sync.mutex_unlock(&state.mutex)
					session_follow_vram(state.session)
					serve_tiers_flush_due(state)
					free_all(context.temp_allocator)
					sync.mutex_lock(&state.mutex)
				}
			}
			if len(state.queue) == 0 {
				return
			}
			job = pop_front(&state.queue)
			serve_trace_queue_depth(state)
		}
		if job.kind == .Realtime {
			saved_allocator := context.allocator
			context.allocator = job.allocator
			defer context.allocator = saved_allocator
			if http.server_closing(&state.server) {
				if job.realtime != nil {
					realtime_release(job.realtime)
				}
				serve_job_free(job)
			} else {
				realtime_run_job(state, job)
			}
		} else {
			serve_run(state, job)
			serve_release_decision(state, job)
			serve_dispatch(job)
			serve_tiers_flush_due(state)
		}
		free_all(context.temp_allocator)
	}
}

// Serve_Output carries a running job's output toward the client: deltas go
// out as stream events, or gather into the whole response.
@(private)
Serve_Output :: struct {
	job:        ^Serve_Job,
	parser:     chat.Output_Parser,
	text:       strings.Builder,
	reasoning:  strings.Builder,
	event:      [dynamic]u8,
	sent_role:  bool,
}

@(private)
serve_image_prefill :: proc(
	state: ^Serve_State, job: ^Serve_Job,
) -> (logits: []f32, decode_seconds: f64, encode_seconds: f64, prefill_seconds: f64, status: http.Status, failure: string) {
	session := state.session
	vision: Image_Prompt
	defer image_prompt_destroy(&vision)
	if len(job.audios) > 0 {
		if err_msg := prepare_audio_prompt(&vision, session, job.prompt, job.audios, .Raw); err_msg != "" {
			return nil, vision.decode_seconds, vision.encode_seconds, 0, .Bad_Request, err_msg
		}
		job.transcription.duration = vision.audio_seconds
	} else if err_msg := prepare_image_prompt(&vision, session, job.prompt, job.images, .Data_URI); err_msg != "" {
		return nil, vision.decode_seconds, vision.encode_seconds, 0, .Bad_Request, err_msg
	}
	decode_seconds = vision.decode_seconds
	encode_seconds = vision.encode_seconds
	room := session.ctx - len(vision.input.tokens)
	if room <= 0 {
		return nil, decode_seconds, encode_seconds, 0, .Bad_Request, "the image prompt leaves no context for generation; raise --ctx"
	}
	serve_forget(state)
	if reset_failure := serve_reset(session); reset_failure != "" {
		return nil, decode_seconds, encode_seconds, 0, .Internal_Server_Error, reset_failure
	}
	prefill_started := time.tick_now()
	ok: bool
	logits, ok = session_forward_multimodal(session, vision.input)
	prefill_seconds = seconds_since(prefill_started)
	if !ok {
		return nil, decode_seconds, encode_seconds, prefill_seconds, .Internal_Server_Error, "cannot prefill the image prompt"
	}
	job.prompt = slice.reinterpret([]i32, vision.input.tokens)
	vision.input.tokens = nil
	job.max_tokens = min(job.max_tokens, room)
	return logits, decode_seconds, encode_seconds, prefill_seconds, .OK, ""
}

// serve_run_decision answers a /v1/systemone job: one stateless forward pass
// per packed set, then the answers. It never touches state.cached or the
// prefix checkpoint, which belong to generative prompts.
@(private)
serve_run_decision :: proc(state: ^Serve_State, job: ^Serve_Job) {
	context.allocator = job.allocator
	width := session_vocab_size(state.session)
	spans := make([]model.Embedding_Span, len(job.decision_images))
	for image, index in job.decision_images {
		if index >= len(job.plan.image_spans) {
			serve_finish(job, .Internal_Server_Error, "the decision image spans are missing")
			return
		}
		span := job.plan.image_spans[index]
		if index < len(job.decision_device) && job.decision_device[index].buffer.handle != 0 {
			spans[index] = model.vision_vk_output_span(&job.decision_device[index], span.start, span.count)
		} else {
			spans[index] = model.Embedding_Span{span.start, span.count, image.embeddings, nil, 0}
		}
	}
	rows := make([dynamic][]f32, 0, len(job.plan.request.questions))
	if len(job.plan.sets) == 1 {
		// A single packed set can read its logits straight from the mapped
		// readback until the response is serialized.
		set := job.plan.sets[0]
		flat, ok := serve_decision_forward_borrow(state, set, spans)
		if !ok || len(flat) != len(set.positions)*width {
			serve_finish(job, .Internal_Server_Error, "the decision forward pass failed")
			return
		}
		for index in 0 ..< len(set.positions) {
			append(&rows, flat[index*width:][:width])
		}
	} else {
		for set in job.plan.sets {
			flat, ok := serve_decision_forward(state, set, spans)
			if !ok || len(flat) != len(set.positions)*width {
				serve_finish(job, .Internal_Server_Error, "the decision forward pass failed")
				return
			}
			for index in 0 ..< len(set.positions) {
				append(&rows, flat[index*width:][:width])
			}
		}
	}
	temperature := f64(state.session.weights.cfg.decision_temperature_choice)
	body, err := decision.response(job.plan, rows[:], job.model_name, temperature)
	if err != .None {
		serve_finish(job, .Internal_Server_Error, "the decision logits are not usable")
		return
	}
	serve_finish(job, .OK, body)
}

// serve_decision_forward is the engine seam of decision jobs: it runs one
// packed set on the CPU or Vulkan LFM3 engine and returns one vocabulary row
// per readout position.
@(private)
serve_decision_forward :: proc(
	state: ^Serve_State, set: decision.Set, spans: []model.Embedding_Span,
) -> (rows: []f32, ok: bool) {
	switch engine in state.session.engine {
	case ^Lfm3_Cpu_Engine:
		return model.lfm3_decision_forward(
			&state.session.weights, &engine.scratch, &engine.pool, set.tokens, set.scopes, set.positions, spans, context.allocator,
			&engine.decision,
		)
	case ^Lfm3_Vk_Engine:
		logits, err := model.lfm3_vk_decision_forward(&engine.exec, set.tokens, set.scopes, set.positions, spans, context.allocator)
		return logits, err == .None
	case ^Qwen4_Cpu_Engine, ^Qwen4_Vk_Engine, ^model.Inkling2_State, ^Inkling2_Vk_Engine:
	}
	return nil, false
}

// serve_decision_forward_borrow is the zero-copy variant for one packed set:
// Vulkan returns a view into the mapped readback buffer, other engines fall
// back to the owned path.
@(private)
serve_decision_forward_borrow :: proc(
	state: ^Serve_State, set: decision.Set, spans: []model.Embedding_Span,
) -> (rows: []f32, ok: bool) {
	if engine, on_vk := state.session.engine.(^Lfm3_Vk_Engine); on_vk {
		logits, err := model.lfm3_vk_decision_forward_borrow(&engine.exec, set.tokens, set.scopes, set.positions, spans)
		return logits, err == .None
	}
	return serve_decision_forward(state, set, spans)
}

// serve_run_speech answers a `/v1/audio/speech` job: the TTS prompt runs the
// generation state machine and the codec sink produces 24 kHz PCM, returned as
// a WAV or raw PCM16.
@(private)
serve_run_speech :: proc(state: ^Serve_State, job: ^Serve_Job) {
	session := state.session
	serve_forget(state)
	result, failure := speak_run(
		session,
		job.prompt,
		false,
		.Auto,
		u32(job.params.seed),
		job.max_tokens,
		job.allocator,
	)
	if failure != "" {
		serve_finish(job, .Internal_Server_Error, failure)
		return
	}
	if job.speech.response_format == "pcm" {
		pcm, pcm_err := mmproj.encode_pcm16(result.samples, job.allocator)
		if pcm_err != .None {
			serve_finish(job, .Internal_Server_Error, "cannot encode the PCM output")
			return
		}
		job.content_type = "audio/pcm"
		serve_finish(job, .OK, string(pcm))
		return
	}
	wav, wav_err := mmproj.encode_wav_pcm16(result.samples, result.sample_rate, job.allocator)
	if wav_err != .None {
		serve_finish(job, .Internal_Server_Error, "cannot encode the WAV output")
		return
	}
	job.content_type = "audio/wav"
	serve_finish(job, .OK, string(wav))
}

@(private)
serve_release_decision :: proc(state: ^Serve_State, job: ^Serve_Job) {
	if len(job.decision_device) == 0 {
		return
	}
	if engine, ok := state.session.engine.(^Lfm3_Vk_Engine); ok {
		for &out in job.decision_device {
			model.vision_vk_output_destroy(&engine.vision, &out)
		}
	}
	job.decision_device = nil
}

// serve_run generates one job's answer.
@(private)
serve_run :: proc(state: ^Serve_State, job: ^Serve_Job) {
	tracy.zone("serve.run")
	serve_trace_begin(job)
	defer serve_trace_end(job)
	context.allocator = job.allocator
	session := state.session
	if http.server_closing(&state.server) {
		serve_finish(job, .Service_Unavailable, "the server is shutting down")
		return
	}

	if job.kind == .Lora_Control {
		serve_tiers_flush(state)
		serve_run_lora(state, job)
		return
	}
	if failure := session_submission_failure(session); failure != "" {
		serve_discard_prefix(state)
		serve_finish(job, .Service_Unavailable, failure)
		return
	}
	state.session_serial += 1
	if len(job.images) > 0 || len(job.audios) > 0 || job.kind == .Decision || job.kind == .Speech {
		// These use the engine for something else.
		serve_tiers_flush(state)
	}
	run_prompt(job.prompt)
	if job.kind == .Decision {
		serve_run_decision(state, job)
		return
	}
	if job.kind == .Speech {
		serve_run_speech(state, job)
		return
	}

	logits: []f32
	reused := 0
	image_decode_seconds, image_encode_seconds, prompt_seconds: f64
	multimodal := len(job.images) > 0 || len(job.audios) > 0
	if multimodal {
		status: http.Status
		failure: string
		logits, image_decode_seconds, image_encode_seconds, prompt_seconds, status, failure = serve_image_prefill(state, job)
		if status != .OK {
			if status == .Internal_Server_Error {
				serve_discard_prefix(state)
			}
			serve_finish(job, status, failure)
			return
		}
	} else {
		started := time.tick_now()
		prefill_err: string
		logits, reused, prefill_err = serve_prefill(state, job)
		if prefill_err != "" {
			serve_forward_failure(state, job, "prefill", len(job.prompt), prefill_err)
			return
		}
		prompt_seconds = time.duration_seconds(time.tick_since(started))
	}
	serve_trace_prefill(job, prompt_seconds, len(job.prompt), reused)

	sampler, sampler_err := model.sampler_init(job.params, session_vocab_size(session))
	if sampler_err != .None {
		serve_finish(job, .Internal_Server_Error, "cannot allocate the sampler")
		return
	}
	defer model.sampler_destroy(&sampler)
	history, history_err := make([dynamic]i32, 0, len(job.prompt) + job.max_tokens + 1)
	if history_err != nil {
		serve_finish(job, .Service_Unavailable, "cannot allocate token history")
		return
	}
	append(&history, ..job.prompt)
	if http.server_closing(&state.server) {
		serve_finish(job, .Service_Unavailable, "the server is shutting down")
		return
	}
	if job.request.stream {
		sync.wait_group_add(&job.stream_ready, 1)
		nbio.next_tick_poly(job, proc(_: ^nbio.Operation, job: ^Serve_Job) {
			serve_begin_stream(job)
			sync.wait_group_done(&job.stream_ready)
		}, job.loop)
		sync.wait_group_wait(&job.stream_ready)
		if job.stream == nil {
			job.response = nil
			return
		}
	}

	output := Serve_Output {
		job       = job,
		text      = strings.builder_make(),
		reasoning = strings.builder_make(),
		event     = make([dynamic]u8),
	}
	if job.kind == .Chat {
		chat.output_parser_init(
			&output.parser, job.thinking, job.request.reasoning_raw, job.request.tools,
			job.request.tool_choice != .None,
			format = chat.output_format(state.config.template),
		)
	}
	stops := Serve_Stops {
		texts   = job.request.stop,
		pending = strings.builder_make(),
		bytes   = make([dynamic]u8),
	}

	device_greedy := greedy_on_device(session, job.params)
	// Speculative rounds run on both greedy (zero-readback argmax fast path)
	// and sampled requests (exact speculative sampling). The rounds truncate
	// at the server's stop ids, so a round never commits a token the consumer
	// would not have emitted from the plain path.
	spec_armed := serve_spec_armed(session, multimodal)
	spec_queue: [max(model.QWEN4_VK_SPEC_MAX_DRAFT_MTP + 1, model.DFLASH2_MAX_BLOCK)]i32
	spec_queue_len, spec_queue_head := 0, 0
	spec_begun := false
	position := len(job.prompt)
	pending: i32 = -1
	generated := 0
	finish := Serve_Finish.Length
	decode_started := time.tick_now()
	progress := log_progress_begin(SERVE_PROGRESS_INTERVAL)
	tracy.window_decode(position, &generated)
	for generated < job.max_tokens {
		next := pending
		if next < 0 {
			next = model.sample(&sampler, logits, history[:])
		}
		pending = -1
		if next < 0 {
			serve_forward_failure(state, job, "sampling", position, "Non_Finite_Logits")
			return
		}
		generated += 1
		if generated == 1 {
			serve_trace_first_token(job)
		}
		if serve_is_stop_id(state, next) {
			finish = .Stop
			break
		}
		append(&history, next)
		if serve_stops_feed(&stops, state, next, &output) {
			finish = .Stop
			break
		}
		if job.stream != nil && http.stream_failed(job.stream) || http.server_closing(&state.server) {
			finish = .Cancelled
			break
		}
		if generated >= job.max_tokens || position >= session.ctx {
			finish = .Length
			break
		}
		if !multimodal && spec_queue_head >= spec_queue_len {
			serve_marks_note(&state.marks, session, position)
			serve_tiers_note(state, position)
		}
		if spec_armed {
			if spec_queue_head < spec_queue_len {
				pending = spec_queue[spec_queue_head]
				spec_queue_head += 1
			} else {
				if !spec_begun {
					spec_begun = true
					if !serve_spec_begin(session, job.prompt, next) {
						spec_armed = false
						if err := serve_spec_recover(session, history[:position]); err != "" {
							serve_forward_failure(state, job, "replay", position, err)
							return
						}
					}
				}
				if spec_armed {
					limit := min(len(spec_queue), job.max_tokens - generated, session.ctx - position)
					// state.stop_ids is stable for the job's duration (the
					// worker never appends to it while running); share its
					// backing storage instead of copying into the temp
					// arena the loop frees every iteration.
					spec_sampler, spec_history := spec_sampling_args(device_greedy, &sampler, history[:])
					written, ok := serve_spec_round(session, next, position, spec_queue[:limit], state.stop_ids[:], spec_sampler, spec_history)
					if !ok || written <= 0 {
						// A failed round leaves the engine mid-round: the
						// round contracts say to abandon the stream. Reset
						// and replay the confirmed prefix, then step `next`
						// once on the plain path. Speculation stays off for
						// the rest of this request.
						spec_armed = false
						spec_queue_len, spec_queue_head = 0, 0
						if err := serve_spec_recover(session, history[:position]); err != "" {
							serve_forward_failure(state, job, "replay", position, err)
							return
						}
					} else {
						spec_queue_len = written
						spec_queue_head = 1
						pending = spec_queue[0]
						session_trace_kv(position + written)
					}
				}
			}
		}
		if !spec_armed {
			if engine, gpu := session.engine.(^Qwen4_Vk_Engine); gpu {
				err: model.Qwen4_Vk_Hybrid_Error
				if device_greedy {
					pending, err = model.qwen4_vk_hybrid_forward_token_argmax(
						&session.qwen4, &engine.state, &engine.scratch, &engine.pool, &engine.exec, next, position,
					)
				} else {
					logits, err = model.qwen4_vk_hybrid_forward_token(
						&session.qwen4, &engine.state, &engine.scratch, &engine.pool, &engine.exec, next, position, true,
					)
				}
				if err != .None {
					serve_forward_failure(state, job, "decode", position, fmt.tprintf("%v", err))
					return
				}
				session_trace_kv(position + 1)
			} else if cpu_engine, cpu := session.engine.(^Qwen4_Cpu_Engine); cpu {
				ok: bool
				logits, ok = model.qwen4_forward_token(
					&session.qwen4, &cpu_engine.state, &cpu_engine.scratch, &cpu_engine.pool, next, position, true,
				)
				if !ok {
					serve_forward_failure(state, job, "decode", position, "Non_Finite_Logits")
					return
				}
				session_trace_kv(position + 1)
			} else {
				failure: string
				logits, pending, failure = serve_decode_token(session, next, position, device_greedy)
				if failure != "" {
					serve_forward_failure(state, job, "decode", position, failure)
					return
				}
			}
		}
		if !multimodal {
			append(&state.cached, next)
		}
		position += 1
		if mean, recent, due := log_progress_due(&progress, generated, time.tick_now()); due {
			log_line("[%s] %s %s: generated %d tok, %.1f tok/s now, %.1f mean, context %d/%d",
				state.config.model_name, job.id, serve_kind_name(job.kind), generated, recent, mean, position, session.ctx)
		}
		free_all(context.temp_allocator)
	}
	decode_seconds := time.duration_seconds(time.tick_since(decode_started))
	if !multimodal {
		serve_settle_prefix(state, spec_queue_len-spec_queue_head, spec_begun)
	}
	serve_stops_flush(&stops, &output)
	if job.kind == .Chat {
		serve_output_delta(&output, chat.output_parser_finish(&output.parser, truncated = finish == .Length))
		// A cut answer stays `length`, so the client knows it is incomplete.
		if finish == .Stop && len(chat.output_parser_calls(&output.parser)) > 0 {
			finish = .Tool_Calls
		}
	}
	usage := Serve_Usage {
		prompt_tokens        = len(job.prompt),
		cached_tokens        = reused,
		completion_tokens    = generated,
		prompt_seconds       = prompt_seconds,
		decode_seconds       = decode_seconds,
		image_count          = len(job.images),
		audio_count          = len(job.audios),
		image_decode_seconds = image_decode_seconds,
		image_encode_seconds = image_encode_seconds,
	}
	serve_trace_usage(job, usage, finish)
	serve_log_usage(state, job, finish, usage)
	serve_complete(&output, finish, usage)
}

// serve_spec_armed reports whether a request can use the session's armed
// speculative drafter (for both greedy and sampled requests).
@(private)
serve_spec_armed :: proc(session: ^Session, multimodal: bool) -> bool {
	return (session.spec != nil || session.lfm_spec != nil || session.lfm_dflash2 != nil) && !multimodal
}

// serve_settle_prefix records, at the end of an answer, whether the next prompt
// can continue from the engine as it is. A round feeds its tokens to the engine
// before the consumer takes them from the queue. All but the last one, which no
// round fed, put the engine `ahead`; the queue holds one token more than the
// consumer has stepped, so the tokens left in it are the ones ahead.
@(private)
serve_settle_prefix :: proc(state: ^Serve_State, ahead: int, speculated: bool) {
	session := state.session
	engine, qwen4 := session.engine.(^Qwen4_Vk_Engine)
	if !qwen4 {
		// These engines have no marks, and the state after their last round is
		// not guaranteed to be at the end of the consumed tokens.
		if ahead > 0 || speculated || session.lfm_dflash2 != nil {
			clear(&state.cached)
		}
		return
	}
	state.cached_ahead = ahead > 0 || engine.state.pos != len(state.cached) ||
		!model.qwen4_vk_spec_settle(session.spec)
}

// serve_spec_begin seeds the armed drafter with the prompt and the first
// sampled token. It reports false when the drafter cannot start; the caller
// then continues on the plain path.
@(private)
serve_spec_begin :: proc(session: ^Session, prompt: []i32, first_token: i32) -> bool {
	if session_submission_failure(session) != "" {
		if session.spec != nil {
			model.qwen4_vk_spec_reset(session.spec)
		}
		return false
	}
	if session.spec != nil {
		return model.qwen4_vk_spec_begin(session.spec, prompt, first_token) == .None
	}
	if session.lfm_dflash2 != nil {
		return true
	}
	if session.lfm_spec != nil {
		engine, on_gpu := session.engine.(^Lfm3_Vk_Engine)
		if !on_gpu {
			return false
		}
		return model.lfm3_vk_spec_begin(&engine.exec, session.lfm_spec, prompt, first_token) == .None
	}
	return false
}

// serve_spec_round runs one verified round consuming `current` at
// `position`, writing the verified continuation into `out`, truncated at
// the server's stop ids. It reports false on any failure; the round emits
// nothing and the caller recovers with `serve_spec_recover` before stepping
// `current` on the plain path.
@(private)
serve_spec_round :: proc(
	session: ^Session,
	current: i32,
	position: int,
	out: []i32,
	stop_ids: []i32,
	sampler: ^model.Sampler = nil,
	history: []i32 = nil,
) -> (written: int, ok: bool) {
	if session_submission_failure(session) != "" {
		if session.spec != nil {
			model.qwen4_vk_spec_reset(session.spec)
		}
		return 0, false
	}
	if session.spec != nil {
		engine, on_gpu := session.engine.(^Qwen4_Vk_Engine)
		if !on_gpu {
			return 0, false
		}
		count, err := model.qwen4_vk_spec_round(session.spec, &engine.scratch, &engine.pool, current, out, stop_ids, sampler, history)
		if err != .None || count <= 0 {
			log_line("Qwen4 speculative round at %d returned %d tokens, error=%v hybrid=%v mtp=%v vk=%v result=%v",
				position, count, err, session.spec.last_hybrid_err, session.spec.last_mtp_err,
				model.qwen4_vk_hybrid_last_vk_error(&engine.exec), engine.exec.ctx.last_result)
		}
		return count, err == .None
	}
	if session.lfm_dflash2 != nil {
		engine, on_gpu := session.engine.(^Lfm3_Vk_Engine)
		if !on_gpu {
			return 0, false
		}
		count, _, err := model.lfm3_vk_dflash2_round(
			&engine.exec, session.lfm_dflash2, current, position, out, stop_ids, sampler, history,
		)
		return count, err == .None
	}
	if session.lfm_spec != nil {
		engine, on_gpu := session.engine.(^Lfm3_Vk_Engine)
		if !on_gpu {
			return 0, false
		}
		count, _, err := model.lfm3_vk_spec_round(
			&engine.exec, session.lfm_spec, current, position, out, stop_ids, &session.lfm_spec_stats, sampler, history,
		)
		return count, err == .None
	}
	return 0, false
}

// serve_spec_recover restores the confirmed prefix into a clean engine after
// a failed speculative round left it mid-round, mirroring the run command's
// recovery: reset, replay the confirmed prefix, and let the caller step
// `current` once on the plain path. The
// drafter state is reset so nothing armed survives into the next request.
//
// Qwen4's replay runs with the MTP prefill hook detached: the hook would
// re-run the same prefill that may have just failed, and the replayed
// prefix is already fully populated by the trunk. The hook is re-attached
// for later requests.
@(private)
serve_spec_recover :: proc(session: ^Session, history: []i32) -> (err: string) {
	position := len(history)
	started := time.tick_now()
	defer log_line("speculative round failed, replay prefix=%d elapsed=%.1f ms result=%v", position, seconds_since(started)*1000, err)
	if failure := session_submission_failure(session); failure != "" {
		if session.spec != nil {
			model.qwen4_vk_spec_reset(session.spec)
		}
		return failure
	}
	if session.spec != nil {
		engine, on_gpu := session.engine.(^Qwen4_Vk_Engine)
		if !on_gpu {
			return
		}
		hook := engine.exec.mtp_prefill
		engine.exec.mtp_prefill = nil
		defer engine.exec.mtp_prefill = hook
		defer model.qwen4_vk_spec_reset(session.spec)
		if err = serve_reset(session); err != "" {
			return
		}
		_, replay_err := serve_qwen4_prefill(session, history, 0, false)
		if replay_err != .None {
			return fmt.tprintf("%v", replay_err)
		}
		return
	}
	if session.lfm_dflash2 != nil || session.lfm_spec != nil {
		if err = serve_reset(session); err != "" {
			return
		}
		if session.lfm_dflash2 != nil && !model.lfm3_vk_dflash2_reset(session.lfm_dflash2) {
			return "DFlash2 reset failed"
		}
		_, err = serve_prefill_tokens(session, history, 0, false)
	}
	return
}

// serve_prepare_lora parses {"path":"...", "scale":1.0}. An absent or empty
// path unloads the active adapter.
@(private)
serve_prepare_lora :: proc(job: ^Serve_Job, body: string) -> string {
	context.allocator = job.allocator
	root, ok := chat.json_parse(body, job.allocator)
	if !ok {
		return "invalid JSON body"
	}
	object, is_object := root.(chat.Object)
	if !is_object {
		return "LoRA request body must be a JSON object"
	}
	job.lora_scale = 1
	for member in object {
		switch member.key {
		case "path", "adapter":
			value, is_string := member.value.(string)
			if !is_string {
				return "LoRA path must be a string"
			}
			job.lora_path = value
		case "scale":
			number, is_number := member.value.(chat.Number)
			if !is_number {
				return "LoRA scale must be a number"
			}
			parsed, parsed_ok := strconv.parse_f32(string(number))
			if !parsed_ok || !model.lora_scale_is_valid(parsed) {
				return "LoRA scale must be a finite positive number"
			}
			job.lora_scale = parsed
		}
	}
	return ""
}

// serve_lora_adapters_json renders the llama.cpp-compatible adapter list. The
// one-adapter model uses id 0 when loaded and an empty list when unloaded.
@(private)
serve_lora_adapters_json :: proc(state: ^Serve_State, allocator := context.allocator) -> string {
	if sync.mutex_guard(&state.mutex) {
		if state.lora_path == "" {
			return "[]"
		}
		builder := strings.builder_make(allocator)
		strings.write_string(&builder, `[{"id":0,"path":`)
		chat.json_write_string(&builder, state.lora_path)
		fmt.sbprintf(&builder, `,"scale":%v}]`, state.lora_scale)
		return strings.to_string(builder)
	}
	return "[]"
}

// serve_lora_apply performs load, replacement or unload on the worker thread,
// between requests. The new adapter is fully loaded and validated before the
// old one is detached, then all cached KV/prefix/checkpoint state is
// invalidated. A failed load or unload leaves the old adapter, engine, KV
// cache, prefix cache and checkpoint untouched. The failure string is heap
// owned by the caller.
@(private)
serve_lora_apply :: proc(state: ^Serve_State, path: string, scale: f32) -> (failure: string) {
	if failure = session_set_lora(state.session, path, scale); failure != "" {
		return failure
	}
	serve_lora_update_info(state)
	serve_forget(state)
	state.session_serial += 1
	return ""
}

@(private)
serve_run_lora :: proc(state: ^Serve_State, job: ^Serve_Job) {
	failure := serve_lora_apply(state, job.lora_path, job.lora_scale)
	if failure != "" {
		serve_finish(job, .Bad_Request, failure)
		delete(failure, runtime.heap_allocator())
		return
	}
	log_line("[%s] LoRA adapter %s", state.config.model_name, job.lora_path == "" ? "unloaded" : job.lora_path)
	serve_finish(job, .OK, serve_lora_adapters_json(state, job.allocator))
}

@(private)
serve_lora_update_info :: proc(state: ^Serve_State) {
	if sync.mutex_guard(&state.mutex) {
		delete(state.lora_path, runtime.heap_allocator())
		state.lora_path = ""
		state.lora_scale = 1
		if adapter := state.session.lora; adapter != nil {
			state.lora_path = strings.clone(adapter.path, runtime.heap_allocator())
			state.lora_scale = adapter.user_scale
		}
	}
}

@(private)
serve_kind_name :: proc(kind: Serve_Kind) -> string {
	switch kind {
	case .Chat:
		return "chat"
	case .Completion:
		return "completion"
	case .Transcription:
		return "transcription"
	case .Speech:
		return "speech"
	case .Decision:
		return "decision"
	case .Realtime:
		return "realtime"
	case .Lora_Control:
		return "lora"
	}
	return ""
}

// serve_log_prefill tells when a long prompt is ready. The last line of the
// request has the time of a short one.
@(private)
serve_log_prefill :: proc(job: ^Serve_Job, reused: int, seconds: f64) {
	if seconds < 2 {
		return
	}
	read := len(job.prompt) - reused
	log_line("%s %s: prompt ready, read %d tok in %.1f s = %.1f tok/s, generating",
		job.id, serve_kind_name(job.kind), read, seconds, f64(read)/seconds)
}

// serve_log_usage writes one line per finished request to stderr: how much of
// the prompt ran or came from the cache and how fast, and the generation speed.
@(private)
serve_log_usage :: proc(state: ^Serve_State, job: ^Serve_Job, finish: Serve_Finish, usage: Serve_Usage) {
	processed := usage.prompt_tokens - usage.cached_tokens
	if usage.image_count + usage.audio_count > 0 {
		log_line(
			"[%s] %s %s: media %d clip (decode %.0f ms, encode %.0f ms) | prompt %d tok (%d cached) in %.0f ms = %.1f tok/s | generated %d tok in %.0f ms = %.1f tok/s | %s",
			state.config.model_name,
			job.id,
			serve_kind_name(job.kind),
			usage.image_count + usage.audio_count,
			usage.image_decode_seconds * 1000,
			usage.image_encode_seconds * 1000,
			usage.prompt_tokens,
			usage.cached_tokens,
			usage.prompt_seconds * 1000,
			f64(processed) / max(usage.prompt_seconds, 1e-9),
			usage.completion_tokens,
			usage.decode_seconds * 1000,
			f64(usage.completion_tokens) / max(usage.decode_seconds, 1e-9),
			finish == .Cancelled ? "client left" : serve_finish_reason(finish),
		)
		return
	}
	log_line(
		"[%s] %s %s: prompt %d tok (%d cached) in %.0f ms = %.1f tok/s | generated %d tok in %.0f ms = %.1f tok/s | %s",
		state.config.model_name,
		job.id,
		serve_kind_name(job.kind),
		usage.prompt_tokens,
		usage.cached_tokens,
		usage.prompt_seconds * 1000,
		f64(processed) / max(usage.prompt_seconds, 1e-9),
		usage.completion_tokens,
		usage.decode_seconds * 1000,
		f64(usage.completion_tokens) / max(usage.decode_seconds, 1e-9),
		finish == .Cancelled ? "client left" : serve_finish_reason(finish),
	)
}

@(private)
serve_forward_failure :: proc(state: ^Serve_State, job: ^Serve_Job, stage: string, position: int, err: string) {
	serve_discard_prefix(state)
	log_line("%s failed at token %d (%v), discarded prefix", stage, position, err)
	serve_finish(job, .Internal_Server_Error, fmt.tprintf("%s failed (%v)", stage, err))
}

// serve_forget drops every record of what the engine holds.
@(private)
serve_forget :: proc(state: ^Serve_State) {
	clear(&state.cached)
	state.cached_ahead = false
	state.checkpoint.valid = false
	serve_marks_clear(&state.marks)
}

@(private)
serve_discard_prefix :: proc(state: ^Serve_State) {
	serve_forget(state)
	if state.session.spec != nil {
		model.qwen4_vk_spec_reset(state.session.spec)
	}
}

@(private)
serve_qwen4_prefill :: proc(
	session: ^Session, tokens: []i32, start: int, compute_logits: bool,
	state: ^Serve_State = nil,
) -> (logits: []f32, err: model.Qwen4_Vk_Hybrid_Error) {
	chunk := session_prefill_chunk(session)
	engine, gpu := session.engine.(^Qwen4_Vk_Engine)
	for offset := 0; offset < len(tokens); offset += chunk {
		part := tokens[offset:min(offset+chunk, len(tokens))]
		last := compute_logits && offset+len(part) == len(tokens)
		if !gpu {
			host := session.engine.(^Qwen4_Cpu_Engine)
			ok: bool
			logits, ok = model.qwen4_forward_tokens(
				&session.qwen4, &host.state, &host.scratch, &host.pool, part, start+offset, last,
			)
			if !ok {
				err = .Non_Finite_Logits
			}
		} else if len(part) == 1 && (engine.exec.mtp_prefill == nil || !model.qwen4_vk_hybrid_mtp_aligned(engine.exec.mtp_prefill, &engine.state)) {
			logits, err = model.qwen4_vk_hybrid_forward_tokens(
				&session.qwen4, &engine.state, &engine.scratch, &engine.pool, &engine.exec, part, start+offset, last,
			)
		} else {
			end := offset+len(part)
			next := tokens[end:min(end+chunk, len(tokens))]
			if len(next) == 1 && engine.exec.mtp_prefill == nil {
				next = nil
			}
			logits, err = model.qwen4_vk_hybrid_forward_batch(
				&session.qwen4, &engine.state, &engine.scratch, &engine.pool, &engine.exec, part, start+offset, last,
				next_tokens = next,
			)
		}
		if err != .None {
			return nil, err
		}
		session_trace_kv(start + offset + len(part))
		if state != nil {
			serve_prefill_note(state, start+offset+len(part))
		}
	}
	return
}

@(private)
serve_reset :: proc(session: ^Session) -> string {
	#partial switch engine in session.engine {
	case ^Lfm3_Vk_Engine:
		if err := model.lfm3_vk_reset(&engine.exec); err != .None {
			return model.lfm3_vk_error_string(err)
		}
	case ^Inkling2_Vk_Engine:
		if err := model.inkling2_vk_reset(engine); err != .None {
			return fmt.tprintf("%v", err)
		}
	case ^Qwen4_Vk_Engine:
		if err := model.qwen4_vk_hybrid_wait_pending(&engine.exec); err != .None {
			return fmt.tprintf("%v", err)
		}
		if err := model.qwen4_vk_hybrid_drain_promotions(&engine.exec); err != .None {
			return fmt.tprintf("%v", err)
		}
		model.qwen4_state_reset(&engine.state)
	case:
		session_reset(session)
	}
	return ""
}

@(private)
serve_decode_token :: proc(session: ^Session, token: i32, position: int, greedy: bool) -> ([]f32, i32, string) {
	tracy.zone("serve.decode_token")
	#partial switch engine in session.engine {
	case ^Lfm3_Vk_Engine:
		if greedy {
			index, err := model.lfm3_vk_forward_token_argmax(&engine.exec, u32(token), position)
			if err != .None {
				return nil, -1, model.lfm3_vk_error_string(err)
			}
			session_trace_kv(position + 1)
			return nil, i32(index), ""
		}
		logits, err := model.lfm3_vk_forward_batch(&engine.exec, []u32{u32(token)}, position, true)
		if err != .None {
			return nil, -1, model.lfm3_vk_error_string(err)
		}
		session_trace_kv(position + 1)
		return logits, -1, ""
	case ^Inkling2_Vk_Engine:
		if greedy {
			index, err := model.inkling2_vk_greedy(engine, token, position)
			if err != .None {
				return nil, -1, fmt.tprintf("%v", err)
			}
			session_trace_kv(position + 1)
			return nil, index, ""
		}
		logits, err := model.inkling2_vk_forward(engine, []i32{token}, position, true)
		if err != .None {
			return nil, -1, fmt.tprintf("%v", err)
		}
		session_trace_kv(position + 1)
		return logits, -1, ""
	}
	if greedy {
		return nil, session_greedy_token(session, token, position), ""
	}
	return session_forward_token(session, token, position), -1, ""
}

@(private)
serve_prefill_tokens :: proc(
	session: ^Session, tokens: []i32, start: int, compute_logits: bool,
	state: ^Serve_State = nil,
) -> (logits: []f32, failure: string) {
	#partial switch _ in session.engine {
	case ^Qwen4_Vk_Engine, ^Qwen4_Cpu_Engine:
		result, err := serve_qwen4_prefill(session, tokens, start, compute_logits, state)
		if err != .None {
			return nil, fmt.tprintf("%v", err)
		}
		return result, ""
	}
	chunk := session_prefill_chunk(session)
	for offset := 0; offset < len(tokens); offset += chunk {
		part := tokens[offset:min(offset+chunk, len(tokens))]
		last := compute_logits && offset+len(part) == len(tokens)
		#partial switch engine in session.engine {
		case ^Lfm3_Vk_Engine:
			result, err := session_lfm3_batch(engine, part, start+offset, last)
			if err != .None {
				return nil, model.lfm3_vk_error_string(err)
			}
			logits = result
			session_trace_kv(start + offset + len(part))
		case ^Inkling2_Vk_Engine:
			result, err := model.inkling2_vk_forward(engine, part, start+offset, last)
			if err != .None {
				return nil, fmt.tprintf("%v", err)
			}
			logits = result
			session_trace_kv(start + offset + len(part))
		case:
			logits = session_forward_tokens(session, part, start+offset, last)
		}
		if state != nil {
			serve_prefill_note(state, start+offset+len(part))
		}
	}
	return
}

// serve_prefill brings the engine to the end of `prompt` and returns the
// logits of its last token and how many leading tokens were reused. A prompt
// that extends what the engine holds runs only its new tokens; otherwise the
// prompt checkpoint (on engines that have one) restores the previous prompt's
// state, and failing both the engine starts over.
@(private)
serve_prefill :: proc(state: ^Serve_State, job: ^Serve_Job) -> (logits: []f32, reused: int, err: string) {
	tracy.zone("serve.prefill")
	session := state.session
	// The answer comes back as text: keep the tokens that the engine holds for it.
	if aligned := tokenizer.align(&session.tokenizer, job.prompt, state.cached[:], job.allocator); len(aligned) < session.ctx {
		job.prompt = aligned
		job.max_tokens = min(job.max_tokens, session.ctx-len(aligned))
	}
	serve_tiers_align(state, job)
	prompt := job.prompt
	common := serve_common_prefix(prompt, state.cached[:])
	serve_tiers_switch(state, common)
	source := "nothing"
	started := time.tick_now()
	defer if err == "" {
		serve_log_prefill(job, reused, time.duration_seconds(time.tick_since(started)))
	}
	if session.lfm_dflash2 != nil {
		engine, on_gpu := session.engine.(^Lfm3_Vk_Engine)
		if on_gpu {
			if err = serve_reset(session); err != "" {
				return
			}
			serve_forget(state)
			prompt_u32 := slice.reinterpret([]u32, prompt)
			logits_buf, alloc_err := make([]f32, session_vocab_size(session))
			if alloc_err != nil {
				return nil, 0, model.lfm3_vk_error_string(.Out_Of_Memory)
			}
			if failure := model.lfm3_vk_dflash2_prefill(&engine.exec, session.lfm_dflash2, prompt_u32, logits_buf); failure != .None {
				delete(logits_buf)
				return nil, 0, model.lfm3_vk_error_string(failure)
			}
			append(&state.cached, ..prompt)
			return logits_buf, 0, ""
		}
	}
	start := 0
	mark, mark_is_prefix := serve_marks_find_any(&state.marks, min(common, len(prompt)-1))
	held := 0
	if common == len(state.cached) && common < len(prompt) && !state.cached_ahead {
		held = common
	} else {
		if mark != nil {
			held = mark.snap.pos
		}
		if serve_checkpoint_usable(&state.checkpoint, prompt) {
			held = max(held, len(state.checkpoint.tokens))
		}
	}
	if restored, saved_logits := serve_tiers_restore(state, prompt, common, held); restored > 0 {
		start = restored
		source = "the saved sessions"
		if start == len(prompt) {
			clear(&state.cached)
			append(&state.cached, ..prompt)
			state.cached_ahead = false
			serve_tiers_keep(state, common)
			serve_marks_reset_answer(&state.marks)
			serve_prefix_resume(&state.marks, common, start, len(prompt))
			serve_checkpoint_save(&state.checkpoint, session, prompt, saved_logits)
			return saved_logits, start, ""
		}
	} else if common > 0 && common == len(state.cached) && common < len(prompt) && !state.cached_ahead {
		start = len(state.cached)
		source = "the last answer"
	} else if engine, gpu := session.engine.(^Inkling2_Vk_Engine); gpu {
		start = min(common, max(0, len(prompt)-1))
		if start < engine.host.oldest_snapshot {
			start = 0
		}
	} else {
		candidates, candidate_count := serve_reuse_order(
			serve_checkpoint_usable(&state.checkpoint, prompt),
			len(state.checkpoint.tokens),
			mark,
			mark_is_prefix,
		)
		for candidate in candidates[:candidate_count] {
			if candidate.checkpoint {
				if !serve_checkpoint_restore(&state.checkpoint, session) {
					continue
				}
				start = candidate.pos
				source = "the last prompt"
				if start == len(prompt) {
					clear(&state.cached)
					append(&state.cached, ..prompt)
					state.cached_ahead = false
					serve_tiers_keep(state, common)
					serve_marks_reset_answer(&state.marks)
					serve_prefix_resume(&state.marks, len(prompt), len(prompt), len(prompt))
					return state.checkpoint.logits[:], start, ""
				}
				break
			}
			if !serve_mark_restore(candidate.mark, session) {
				continue
			}
			start = candidate.pos
			source = candidate.mark_is_prefix ? "a prompt mark" : "a mark in the last answer"
			break
		}
	}
	if start == 0 {
		if session.spec != nil {
			model.qwen4_vk_spec_reset(session.spec)
		}
		if err = serve_reset(session); err != "" {
			return
		}
		serve_prefix_clear(&state.marks)
		serve_marks_reset_answer(&state.marks)
	} else {
		serve_prefix_resume(&state.marks, common, start, len(prompt))
		serve_marks_reset_answer(&state.marks)
	}
	// The notes during the prefill need the tokens. A failure clears them.
	clear(&state.cached)
	append(&state.cached, ..prompt)
	state.cached_ahead = false
	serve_tiers_keep(state, min(common, start))
	log_line("[%s] %s %s: prompt %d tok, %d reused from %s, %d to read",
		state.config.model_name, job.id, serve_kind_name(job.kind), len(prompt), start, source, len(prompt)-start)
	watch := Serve_Prefill_Watch{
		job        = job,
		model_name = state.config.model_name,
		start      = start,
		total      = len(prompt),
		state      = state,
	}
	watch.progress = log_progress_begin(SERVE_PROGRESS_INTERVAL)
	if engine, gpu := session.engine.(^Qwen4_Vk_Engine); gpu {
		engine.exec.prefill_progress = {serve_prefill_watch, &watch}
	}
	defer if engine, gpu := session.engine.(^Qwen4_Vk_Engine); gpu {
		engine.exec.prefill_progress = {}
	}
	logits, err = serve_prefill_tokens(session, prompt[start:], start, true, state)
	if err != "" {
		clear(&state.cached)
		return nil, start, err
	}
	if state.marks.prefix_last < len(prompt) {
		state.marks.prefix_last = len(prompt)
	}
	serve_checkpoint_save(&state.checkpoint, session, prompt, logits)
	return logits, start, ""
}

@(private)
serve_common_prefix :: proc(a, b: []i32) -> (common: int) {
	for common < min(len(a), len(b)) && a[common] == b[common] {
		common += 1
	}
	return
}

@(private)
serve_has_prefix :: proc(tokens, prefix: []i32) -> bool {
	if len(prefix) == 0 || len(prefix) > len(tokens) {
		return false
	}
	for token, index in prefix {
		if tokens[index] != token {
			return false
		}
	}
	return true
}

@(private)
serve_is_stop_id :: proc(state: ^Serve_State, token: i32) -> bool {
	for id in state.stop_ids {
		if id == token {
			return true
		}
	}
	return false
}

// Serve_Stops turns token bytes into whole UTF-8 text and cuts it at the
// first stop string. Text that may still begin a stop string is held back.
@(private)
Serve_Stops :: struct {
	texts:   []string,
	bytes:   [dynamic]u8,
	pending: strings.Builder,
}

// serve_stops_feed adds one token's text and passes what is final to the
// output. It reports true when a stop string ended the answer.
@(private)
serve_stops_feed :: proc(stops: ^Serve_Stops, state: ^Serve_State, token: i32, output: ^Serve_Output) -> bool {
	piece, has_tag := state.tag_text[token]
	if !has_tag {
		piece_err: tokenizer.Tokenize_Error
		piece, piece_err = tokenizer.decode_token(&state.session.tokenizer, token, context.temp_allocator)
		if piece_err != .None {
			return false
		}
	}
	append(&stops.bytes, piece)
	complete := chat.utf8_complete_prefix(stops.bytes[:])
	strings.write_bytes(&stops.pending, stops.bytes[:complete])
	remove_range(&stops.bytes, 0, complete)
	text := strings.to_string(stops.pending)
	cut := -1
	for stop in stops.texts {
		if at := strings.index(text, stop); at >= 0 && (cut < 0 || at < cut) {
			cut = at
		}
	}
	if cut >= 0 {
		serve_output_text(output, text[:cut])
		strings.builder_reset(&stops.pending)
		clear(&stops.bytes)
		return true
	}
	keep := 0
	for stop in stops.texts {
		keep = max(keep, chat.partial_suffix(text, stop))
	}
	serve_output_text(output, text[:len(text) - keep])
	rest := strings.clone(text[len(text) - keep:], context.temp_allocator)
	strings.builder_reset(&stops.pending)
	strings.write_string(&stops.pending, rest)
	return false
}

@(private)
serve_stops_flush :: proc(stops: ^Serve_Stops, output: ^Serve_Output) {
	strings.write_bytes(&stops.pending, stops.bytes[:])
	clear(&stops.bytes)
	serve_output_text(output, chat.valid_utf8(strings.to_string(stops.pending)))
	strings.builder_reset(&stops.pending)
}

// serve_output_text passes final generated text on: through the chat parser,
// or straight into a text completion.
@(private)
serve_output_text :: proc(output: ^Serve_Output, text: string) {
	if text == "" {
		return
	}
	if output.job.kind == .Chat {
		serve_output_delta(output, chat.output_parser_feed(&output.parser, text))
		return
	}
	strings.write_string(&output.text, text)
	if output.job.stream != nil {
		builder := strings.builder_make(context.temp_allocator)
		serve_completion_chunk_head(&builder, output.job)
		strings.write_string(&builder, `"choices":[{"index":0,"text":`)
		chat.json_write_string(&builder, text)
		strings.write_string(&builder, `,"logprobs":null,"finish_reason":null}]}`)
		serve_send_event(output, strings.to_string(builder))
	}
}

@(private)
serve_output_delta :: proc(output: ^Serve_Output, delta: chat.Delta) {
	strings.write_string(&output.reasoning, delta.reasoning)
	strings.write_string(&output.text, delta.content)
	if output.job.stream == nil {
		return
	}
	calls := chat.output_parser_calls(&output.parser)
	first_call := len(calls) - len(delta.tool_calls)
	if delta.reasoning == "" && delta.content == "" && len(delta.tool_calls) == 0 {
		return
	}
	builder := strings.builder_make(context.temp_allocator)
	serve_chat_chunk_head(&builder, output.job)
	strings.write_string(&builder, `"choices":[{"index":0,"delta":{`)
	fields := 0
	if !output.sent_role {
		output.sent_role = true
		strings.write_string(&builder, `"role":"assistant"`)
		fields += 1
	}
	if delta.reasoning != "" {
		strings.write_string(&builder, fields > 0 ? `,"reasoning_content":` : `"reasoning_content":`)
		chat.json_write_string(&builder, delta.reasoning)
		fields += 1
	}
	if delta.content != "" {
		strings.write_string(&builder, fields > 0 ? `,"content":` : `"content":`)
		chat.json_write_string(&builder, delta.content)
		fields += 1
	}
	if len(delta.tool_calls) > 0 {
		strings.write_string(&builder, fields > 0 ? `,"tool_calls":` : `"tool_calls":`)
		serve_write_tool_calls(&builder, delta.tool_calls, first_call)
	}
	strings.write_string(&builder, `},"logprobs":null,"finish_reason":null}]}`)
	serve_send_event(output, strings.to_string(builder))
}

@(private)
serve_write_tool_calls :: proc(builder: ^strings.Builder, calls: []chat.Output_Call, first_index: int) {
	strings.write_byte(builder, '[')
	for call, index in calls {
		if index > 0 {
			strings.write_byte(builder, ',')
		}
		fmt.sbprintf(builder, `{{"index":%d,"id":`, first_index + index)
		chat.json_write_string(builder, call.id)
		strings.write_string(builder, `,"type":"function","function":{"name":`)
		chat.json_write_string(builder, call.name)
		strings.write_string(builder, `,"arguments":`)
		chat.json_write_string(builder, call.arguments)
		strings.write_string(builder, "}}")
	}
	strings.write_byte(builder, ']')
}

@(private)
serve_chat_chunk_head :: proc(builder: ^strings.Builder, job: ^Serve_Job) {
	strings.write_string(builder, `{"id":`)
	chat.json_write_string(builder, job.id)
	fmt.sbprintf(builder, `,"object":"chat.completion.chunk","created":%d,"model":`, job.created)
	chat.json_write_string(builder, serve_model_name(job))
	strings.write_byte(builder, ',')
}

@(private)
serve_completion_chunk_head :: proc(builder: ^strings.Builder, job: ^Serve_Job) {
	strings.write_string(builder, `{"id":`)
	chat.json_write_string(builder, job.id)
	fmt.sbprintf(builder, `,"object":"text_completion","created":%d,"model":`, job.created)
	chat.json_write_string(builder, serve_model_name(job))
	strings.write_byte(builder, ',')
}

// serve_model_name echoes the model the client asked for, as llama.cpp does,
// so a client that checks the field finds its own name.
@(private)
serve_model_name :: proc(job: ^Serve_Job) -> string {
	return job.model_name
}

@(private)
serve_send_event :: proc(output: ^Serve_Output, data: string) {
	tracy.zone("serve.send")
	clear(&output.event)
	if sse.write_event(&output.event, data) != .None {
		return
	}
	http.stream_write(output.job.stream, output.event[:])
}

@(private)
Serve_Usage :: struct {
	prompt_tokens:        int,
	cached_tokens:        int,
	completion_tokens:    int,
	prompt_seconds:       f64,
	decode_seconds:       f64,
	image_count:          int,
	audio_count:          int,
	image_decode_seconds: f64,
	image_encode_seconds: f64,
}

@(private)
serve_write_usage :: proc(builder: ^strings.Builder, usage: Serve_Usage) {
	fmt.sbprintf(builder,
		`"usage":{{"prompt_tokens":%d,"completion_tokens":%d,"total_tokens":%d,"prompt_tokens_details":{{"cached_tokens":%d}}}}`,
		usage.prompt_tokens, usage.completion_tokens, usage.prompt_tokens + usage.completion_tokens, usage.cached_tokens)
	processed := usage.prompt_tokens - usage.cached_tokens
	if usage.image_count + usage.audio_count > 0 {
		fmt.sbprintf(builder,
			`,"timings":{{"cache_n":%d,"prompt_n":%d,"prompt_ms":%.3f,"prompt_per_second":%.3f,"predicted_n":%d,"predicted_ms":%.3f,"predicted_per_second":%.3f,"image_n":%d,"audio_n":%d,"image_decode_ms":%.3f,"image_encode_ms":%.3f}}`,
			usage.cached_tokens, processed, usage.prompt_seconds * 1000, f64(processed) / max(usage.prompt_seconds, 1e-9),
			usage.completion_tokens, usage.decode_seconds * 1000, f64(usage.completion_tokens) / max(usage.decode_seconds, 1e-9),
			usage.image_count, usage.audio_count, usage.image_decode_seconds * 1000, usage.image_encode_seconds * 1000)
		return
	}
	fmt.sbprintf(builder,
		`,"timings":{{"cache_n":%d,"prompt_n":%d,"prompt_ms":%.3f,"prompt_per_second":%.3f,"predicted_n":%d,"predicted_ms":%.3f,"predicted_per_second":%.3f}}`,
		usage.cached_tokens, processed, usage.prompt_seconds * 1000, f64(processed) / max(usage.prompt_seconds, 1e-9),
		usage.completion_tokens, usage.decode_seconds * 1000, f64(usage.completion_tokens) / max(usage.decode_seconds, 1e-9))
}

@(private)
serve_finish_reason :: proc(finish: Serve_Finish) -> string {
	switch finish {
	case .Stop, .Cancelled:
		return "stop"
	case .Length:
		return "length"
	case .Tool_Calls:
		return "tool_calls"
	}
	return "stop"
}

// serve_complete ends a job: the last stream events, or the whole response.
@(private)
serve_complete :: proc(output: ^Serve_Output, finish: Serve_Finish, usage: Serve_Usage) {
	job := output.job
	builder := strings.builder_make()
	reason := serve_finish_reason(finish)
	if job.stream != nil {
		if job.kind == .Chat {
			serve_chat_chunk_head(&builder, job)
			fmt.sbprintf(&builder, `"choices":[{{"index":0,"delta":{{}},"logprobs":null,"finish_reason":"%s"}}]`, reason)
		} else {
			serve_completion_chunk_head(&builder, job)
			fmt.sbprintf(&builder, `"choices":[{{"index":0,"text":"","logprobs":null,"finish_reason":"%s"}}]`, reason)
		}
		if !job.request.include_usage {
			strings.write_byte(&builder, ',')
			serve_write_usage(&builder, usage)
		}
		strings.write_byte(&builder, '}')
		serve_send_event(output, strings.to_string(builder))
		if job.request.include_usage {
			strings.builder_reset(&builder)
			if job.kind == .Chat {
				serve_chat_chunk_head(&builder, job)
			} else {
				serve_completion_chunk_head(&builder, job)
			}
			strings.write_string(&builder, `"choices":[],`)
			serve_write_usage(&builder, usage)
			strings.write_byte(&builder, '}')
			serve_send_event(output, strings.to_string(builder))
		}
		serve_send_event(output, "[DONE]")
		serve_finish(job, .OK, "")
		return
	}
	if job.kind == .Transcription {
		serve_finish_transcription(output, finish)
		return
	}
	strings.write_string(&builder, `{"id":`)
	chat.json_write_string(&builder, job.id)
	if job.kind == .Chat {
		fmt.sbprintf(&builder, `,"object":"chat.completion","created":%d,"model":`, job.created)
		chat.json_write_string(&builder, serve_model_name(job))
		strings.write_string(&builder, `,"choices":[{"index":0,"message":{"role":"assistant","content":`)
		content := strings.to_string(output.text)
		calls := chat.output_parser_calls(&output.parser)
		if content == "" && len(calls) > 0 {
			strings.write_string(&builder, "null")
		} else {
			chat.json_write_string(&builder, content)
		}
		if reasoning := strings.to_string(output.reasoning); reasoning != "" {
			strings.write_string(&builder, `,"reasoning_content":`)
			chat.json_write_string(&builder, reasoning)
		}
		if len(calls) > 0 {
			strings.write_string(&builder, `,"tool_calls":`)
			serve_write_tool_calls(&builder, calls, 0)
		}
		fmt.sbprintf(&builder, `}},"logprobs":null,"finish_reason":"%s"}}],`, reason)
	} else {
		fmt.sbprintf(&builder, `,"object":"text_completion","created":%d,"model":`, job.created)
		chat.json_write_string(&builder, serve_model_name(job))
		strings.write_string(&builder, `,"choices":[{"index":0,"text":`)
		chat.json_write_string(&builder, strings.to_string(output.text))
		fmt.sbprintf(&builder, `,"logprobs":null,"finish_reason":"%s"}}],`, reason)
	}
	serve_write_usage(&builder, usage)
	strings.write_byte(&builder, '}')
	serve_finish(job, .OK, strings.to_string(builder))
}

// serve_finish_transcription answers a transcription job in the format the
// form asked for. A generation cut by the context still returns its text.
@(private)
serve_finish_transcription :: proc(output: ^Serve_Output, finish: Serve_Finish) {
	job := output.job
	text := strings.trim_space(strings.to_string(output.text))
	builder := strings.builder_make()
	switch job.transcription.response_format {
	case "text":
		job.content_type = "text/plain; charset=utf-8"
		strings.write_string(&builder, text)
	case "verbose_json":
		strings.write_string(&builder, `{"task":"transcribe","language":`)
		chat.json_write_string(&builder, job.transcription.language)
		fmt.sbprintf(&builder, `,"duration":%.3f,"text":`, job.transcription.duration)
		chat.json_write_string(&builder, text)
		strings.write_byte(&builder, '}')
	case:
		strings.write_string(&builder, `{"text":`)
		chat.json_write_string(&builder, text)
		strings.write_byte(&builder, '}')
	}
	serve_finish(job, .OK, strings.to_string(builder))
}

// serve_finish hands a job back. A stream ends here and the worker frees the
// job; a whole response is sent by the job's server thread, which frees it.
// A status other than OK means the job failed and `body_or_message` says why.
@(private)
serve_finish :: proc(job: ^Serve_Job, status: http.Status, body_or_message: string) {
	if job.stream != nil {
		if status != .OK {
			event := make([dynamic]u8, context.temp_allocator)
			if sse.write_event(&event, serve_error_json(status, body_or_message, "server_error")) == .None {
				http.stream_write(job.stream, event[:])
			}
		}
		http.stream_finish(job.stream)
		job.stream = nil
		job.response = nil
		return
	}
	job.status = status
	when tracy.ENABLED {
		if status == .OK && job.trace.reason == "error" {
			job.trace.reason = "ok"
		}
	}
	if status == .OK {
		job.body = body_or_message
	} else {
		kind := status == .Bad_Request ? "invalid_request_error" : "server_error"
		job.body = serve_error_json(status, body_or_message, kind, job.allocator)
	}
}

@(private)
serve_dispatch :: proc(job: ^Serve_Job) {
	if job.response == nil {
		serve_job_free(job)
		return
	}
	nbio.next_tick_poly(job, proc(_: ^nbio.Operation, job: ^Serve_Job) {
		if job.content_type != "" {
			_, _ = http.headers_set(&job.response.headers, "content-type", job.content_type)
			job.response.status = job.status
			_ = http.body_set(job.response, job.body)
			http.respond(job.response)
		} else {
			serve_respond_json(job.response, job.status, job.body)
		}
		serve_job_free(job)
	}, job.loop)
}

// SERVE_PROGRESS_INTERVAL is the time between two progress lines of one request.
@(private)
SERVE_PROGRESS_INTERVAL :: 10 * time.Second

@(private)
Serve_Prefill_Watch :: struct {
	job:          ^Serve_Job,
	model_name:   string,
	start, total: int,
	progress:     Log_Progress,
	state:        ^Serve_State,
}

// serve_prefill_note keeps what a later request can reuse of a prompt that the engine
// has read to `position`.
@(private)
serve_prefill_note :: proc(state: ^Serve_State, position: int) {
	serve_prefix_note(&state.marks, state.session, position, false)
	serve_tiers_note(state, position)
}

@(private)
serve_prefill_watch :: proc(data: rawptr, position: int) {
	watch := (^Serve_Prefill_Watch)(data)
	serve_prefill_note(watch.state, position)
	if mean, recent, due := log_progress_due(&watch.progress, position-watch.start, time.tick_now()); due {
		log_line("[%s] %s %s: read %d/%d tok (%d%%), %.1f tok/s now, %.1f mean",
			watch.model_name, watch.job.id, serve_kind_name(watch.job.kind),
			position, watch.total, 100*position/max(watch.total, 1), recent, mean)
	}
}

// SERVE_MARKS is how many engine states one answer keeps.
@(private)
SERVE_MARKS :: 6
// SERVE_MARK_TOKENS is the distance between the first marks of an answer. It
// doubles each time the slots are full.
@(private)
SERVE_MARK_TOKENS :: 512
// SERVE_PREFIX_MARKS is how many periodic states the cached history keeps
// outside the last answer, so a branch in a long prompt can resume near it.
@(private)
SERVE_PREFIX_MARKS :: 6
// SERVE_PREFIX_TOKENS is the first distance between periodic prompt marks.
@(private)
SERVE_PREFIX_TOKENS :: 2048

// Serve_Marks keeps two bounded sets of engine states. `slots` holds dense
// marks from inside the last answer: the client sends the answer back, and the
// template or the tokenizer can write some of it with other tokens. `prefix`
// holds periodic marks of the cached prompt and answer, so a request that
// shares a long prefix but changes before its end resumes near the change.
// The KV and indexer caches need no copy: positions at and after a restored
// mark are overwritten by the replay, and an indexer pool is read only after
// its last member is written. The images live in system memory, thus they take
// no VRAM from the experts. Other engine families keep their existing reuse
// paths and leave the prefix marks empty until they have a full-state
// snapshot.
@(private)
Serve_Marks :: struct {
	slots:           [SERVE_MARKS]Serve_Mark,
	count:           int,
	interval:        int,
	last:            int,
	failed:          bool,
	prefix:          [SERVE_PREFIX_MARKS]Serve_Mark,
	prefix_count:    int,
	prefix_interval: int,
	prefix_last:     int,
	prefix_failed:   bool,
}

@(private)
Serve_Mark :: struct {
	snap:   model.Qwen4_Vk_Hybrid_Snapshot,
	res_hc: [dynamic]f32,
}

// Serve_Reuse is one prompt state that a request can restore before it reads
// the rest of its prompt.
@(private)
Serve_Reuse :: struct {
	checkpoint:     bool,
	pos:            int,
	mark:           ^Serve_Mark,
	mark_is_prefix: bool,
}

// serve_reuse_order returns the checkpoint and the mark in the order to try
// them, latest position first. A checkpoint at the same position comes first
// because it can return the logits of an unchanged prompt without a read.
@(private)
serve_reuse_order :: proc(
	checkpoint_ok: bool,
	checkpoint_pos: int,
	mark: ^Serve_Mark,
	mark_is_prefix: bool,
) -> (candidates: [2]Serve_Reuse, count: int) {
	if mark != nil {
		candidates[count] = Serve_Reuse{
			pos            = mark.snap.pos,
			mark           = mark,
			mark_is_prefix = mark_is_prefix,
		}
		count += 1
	}
	if checkpoint_ok {
		entry := Serve_Reuse{checkpoint = true, pos = checkpoint_pos}
		if count == 0 || checkpoint_pos >= candidates[0].pos {
			if count > 0 {
				candidates[1] = candidates[0]
			}
			candidates[0] = entry
		} else {
			candidates[1] = entry
		}
		count += 1
	}
	return
}

@(private)
serve_marks_clear :: proc(marks: ^Serve_Marks) {
	serve_marks_reset_answer(marks)
	serve_prefix_clear(marks)
}

@(private)
serve_marks_reset_answer :: proc(marks: ^Serve_Marks) {
	marks.count = 0
	marks.interval = SERVE_MARK_TOKENS
	marks.last = -1
}

@(private)
serve_prefix_clear :: proc(marks: ^Serve_Marks) {
	marks.prefix_count = 0
	marks.prefix_interval = SERVE_PREFIX_TOKENS
	marks.prefix_last = 0
}

@(private)
serve_marks_destroy :: proc(marks: ^Serve_Marks) {
	for &slot in marks.slots {
		if slot.snap.ready {
			_ = model.qwen4_vk_hybrid_snapshot_destroy(&slot.snap)
		}
		delete(slot.res_hc)
	}
	for &slot in marks.prefix {
		if slot.snap.ready {
			_ = model.qwen4_vk_hybrid_snapshot_destroy(&slot.snap)
		}
		delete(slot.res_hc)
	}
}

// serve_mark_capture stores the engine state in `mark` and saves the
// hyper-connection residual that the snapshot does not carry.
@(private)
serve_mark_capture :: proc(mark: ^Serve_Mark, session: ^Session) -> model.Qwen4_Vk_Hybrid_Error {
	engine, qwen4 := session.engine.(^Qwen4_Vk_Engine)
	if !qwen4 {
		return .Invalid_Argument
	}
	if !mark.snap.ready {
		if err := model.qwen4_vk_hybrid_snapshot_init(
			&mark.snap, &engine.exec, &engine.state, runtime.heap_allocator(), in_vram = false,
		); err != .None {
			return err
		}
	}
	mark.snap.valid = false
	if err := model.qwen4_vk_hybrid_snapshot_save(&engine.exec, &engine.state, &mark.snap); err != .None {
		return err
	}
	if len(engine.state.res_hc) > 0 {
		resize(&mark.res_hc, len(engine.state.res_hc))
		copy(mark.res_hc[:], engine.state.res_hc)
	} else {
		clear(&mark.res_hc)
	}
	return .None
}

// serve_marks_note keeps the engine state at `position` when the last mark is
// far enough away. The engine must be exactly at `position`.
@(private)
serve_marks_note :: proc(marks: ^Serve_Marks, session: ^Session, position: int) {
	serve_prefix_note(marks, session, position, true)
	engine, qwen4 := session.engine.(^Qwen4_Vk_Engine)
	if !qwen4 || marks.failed {
		return
	}
	if marks.last < 0 {
		marks.last = position
	}
	if position-marks.last < marks.interval || engine.state.pos != position || !model.qwen4_vk_spec_settle(session.spec) {
		return
	}
	marks.last = position
	if marks.count == SERVE_MARKS {
		serve_marks_thin(marks)
	}
	slot := &marks.slots[marks.count]
	if err := serve_mark_capture(slot, session); err != .None {
		if !slot.snap.ready {
			log_line("no memory for the marks of an answer (%s)", model.qwen4_vk_hybrid_error_string(err))
			marks.failed = true
		}
		return
	}
	marks.count += 1
}

// serve_prefix_note keeps a periodic state at `position` when the last prefix
// mark is far enough away. Prefill calls it at block boundaries without
// settling MTP; decode calls it only from a settled state.
@(private)
serve_prefix_note :: proc(marks: ^Serve_Marks, session: ^Session, position: int, settle: bool) {
	engine, qwen4 := session.engine.(^Qwen4_Vk_Engine)
	if !qwen4 || marks.prefix_failed || position <= 0 || marks.prefix_interval <= 0 {
		return
	}
	if position-marks.prefix_last < marks.prefix_interval || engine.state.pos != position {
		return
	}
	if settle && !model.qwen4_vk_spec_settle(session.spec) {
		return
	}
	marks.prefix_last = position
	if marks.prefix_count == SERVE_PREFIX_MARKS {
		serve_prefix_thin(marks)
	}
	slot := &marks.prefix[marks.prefix_count]
	if err := serve_mark_capture(slot, session); err != .None {
		if !slot.snap.ready {
			log_line("no memory for the prompt marks (%s)", model.qwen4_vk_hybrid_error_string(err))
			marks.prefix_failed = true
		}
		return
	}
	marks.prefix_count += 1
}

// serve_prefix_resume keeps the prefix marks that match `common` and chooses
// the next periodic distance for `prompt_len`.
@(private)
serve_prefix_resume :: proc(marks: ^Serve_Marks, common, start, prompt_len: int) {
	kept := 0
	for kept < marks.prefix_count && marks.prefix[kept].snap.pos <= common {
		kept += 1
	}
	marks.prefix_count = kept
	if kept > 0 {
		old_interval := max(marks.prefix_interval, SERVE_PREFIX_TOKENS)
		target := max(SERVE_PREFIX_TOKENS, (prompt_len+SERVE_PREFIX_MARKS-1)/SERVE_PREFIX_MARKS)
		marks.prefix_interval = min(old_interval, target)
	} else {
		marks.prefix_interval = SERVE_PREFIX_TOKENS
	}
	last := start
	if kept > 0 && marks.prefix[kept-1].snap.pos > last {
		last = marks.prefix[kept-1].snap.pos
	}
	marks.prefix_last = last
}

// serve_prefix_thin drops each second prefix mark and doubles the distance.
// It keeps the earliest mark, so the start of a long shared prompt stays
// reusable.
@(private)
serve_prefix_thin :: proc(marks: ^Serve_Marks) {
	kept := max(marks.prefix_count/2, 1)
	for index in 0 ..< kept {
		marks.prefix[index], marks.prefix[2*index] = marks.prefix[2*index], marks.prefix[index]
	}
	marks.prefix_count = kept
	marks.prefix_interval = max(marks.prefix_interval*2, 1)
}

// serve_marks_thin drops each second mark and doubles the distance, so the marks
// always cover the whole answer.
@(private)
serve_marks_thin :: proc(marks: ^Serve_Marks) {
	kept := marks.count/2
	for index in 0 ..< kept {
		marks.slots[index], marks.slots[2*index+1] = marks.slots[2*index+1], marks.slots[index]
	}
	marks.count = kept
	marks.interval *= 2
}

@(private)
serve_marks_last_at_or_before :: proc(slots: []Serve_Mark, position: int) -> ^Serve_Mark {
	for index := len(slots)-1; index >= 0; index -= 1 {
		if slots[index].snap.pos <= position {
			return &slots[index]
		}
	}
	return nil
}

// serve_marks_find_any returns the last mark at or before `position` from the
// answer or prefix set, and whether it came from the prefix set.
@(private)
serve_marks_find_any :: proc(marks: ^Serve_Marks, position: int) -> (mark: ^Serve_Mark, prefix: bool) {
	answer := serve_marks_last_at_or_before(marks.slots[:marks.count], position)
	saved := serve_marks_last_at_or_before(marks.prefix[:marks.prefix_count], position)
	if saved == nil {
		return answer, false
	}
	if answer != nil && answer.snap.pos >= saved.snap.pos {
		return answer, false
	}
	return saved, true
}

// serve_marks_find returns the last mark at or before `position`.
@(private)
serve_marks_find :: proc(marks: ^Serve_Marks, position: int) -> ^Serve_Mark {
	mark, _ := serve_marks_find_any(marks, position)
	return mark
}

@(private)
serve_mark_restore :: proc(mark: ^Serve_Mark, session: ^Session) -> bool {
	return serve_snapshot_restore(&mark.snap, mark.res_hc[:], session)
}

// Serve_Checkpoint keeps the engine state at the end of the last prompt, so
// the next request of the same conversation resumes there even when the
// re-rendered history differs from the generated tokens (Qwen4 trims and
// re-tags thinking, for example). Recurrent layers cannot rewind, so without a
// checkpoint such a request runs from the start. Only the Qwen4 Vulkan engine
// has a snapshot today; on every other engine the checkpoint stays unready
// and prefix reuse falls back to extending the cached tokens.
@(private)
Serve_Checkpoint :: struct {
	snap:   model.Qwen4_Vk_Hybrid_Snapshot,
	ready:  bool,
	valid:  bool,
	tokens: [dynamic]i32,
	logits: [dynamic]f32,
	res_hc: [dynamic]f32,
}

@(private)
serve_checkpoint_init :: proc(checkpoint: ^Serve_Checkpoint, session: ^Session) {
	engine, is_qwen4_vk := session.engine.(^Qwen4_Vk_Engine)
	if !is_qwen4_vk {
		return
	}
	if err := model.qwen4_vk_hybrid_snapshot_init(&checkpoint.snap, &engine.exec, &engine.state); err != .None {
		fmt.eprintfln("note: prompt checkpoints unavailable (%s); only prompts that extend the cache reuse it",
			model.qwen4_vk_hybrid_error_string(err))
		return
	}
	checkpoint.ready = true
}

@(private)
serve_checkpoint_destroy :: proc(checkpoint: ^Serve_Checkpoint) {
	if checkpoint.ready {
		_ = model.qwen4_vk_hybrid_snapshot_destroy(&checkpoint.snap)
	}
	delete(checkpoint.tokens)
	delete(checkpoint.logits)
	delete(checkpoint.res_hc)
}

// serve_checkpoint_usable reports whether `prompt` starts with the
// checkpointed prompt.
@(private)
serve_checkpoint_usable :: proc(checkpoint: ^Serve_Checkpoint, prompt: []i32) -> bool {
	return checkpoint.valid && serve_has_prefix(prompt, checkpoint.tokens[:])
}

@(private)
serve_checkpoint_save :: proc(checkpoint: ^Serve_Checkpoint, session: ^Session, prompt: []i32, logits: []f32) {
	if !checkpoint.ready {
		return
	}
	checkpoint.valid = false
	engine := session.engine.(^Qwen4_Vk_Engine)
	if err := model.qwen4_vk_hybrid_snapshot_save(&engine.exec, &engine.state, &checkpoint.snap); err != .None {
		return
	}
	clear(&checkpoint.tokens)
	append(&checkpoint.tokens, ..prompt)
	resize(&checkpoint.logits, len(logits))
	copy(checkpoint.logits[:], logits)
	if len(engine.state.res_hc) > 0 {
		resize(&checkpoint.res_hc, len(engine.state.res_hc))
		copy(checkpoint.res_hc[:], engine.state.res_hc)
	} else {
		clear(&checkpoint.res_hc)
	}
	checkpoint.valid = true
}

// serve_checkpoint_restore puts the engine back at the checkpointed prompt's
// end. A failed restore leaves the checkpoint invalid and the caller starts
// over.
@(private)
serve_checkpoint_restore :: proc(checkpoint: ^Serve_Checkpoint, session: ^Session) -> bool {
	checkpoint.valid = serve_snapshot_restore(&checkpoint.snap, checkpoint.res_hc[:], session)
	return checkpoint.valid
}

@(private)
serve_snapshot_restore :: proc(snap: ^model.Qwen4_Vk_Hybrid_Snapshot, res_hc: []f32, session: ^Session) -> bool {
	engine := session.engine.(^Qwen4_Vk_Engine)
	if err := model.qwen4_vk_hybrid_commit_or_rollback(
		&engine.exec, &engine.state, snap, snap.pos, 0, nil, &engine.scratch, &engine.pool,
	); err != .None {
		return false
	}
	if len(res_hc) == len(engine.state.res_hc) {
		copy(engine.state.res_hc, res_hc)
	}
	return session.spec == nil || model.qwen4_vk_spec_align_mtp_prefill(session.spec, max(snap.pos-1, 0))
}
