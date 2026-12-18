package main

import "base:runtime"
import "core:fmt"
import "core:mem"
import "core:os"
import "core:strings"
import chat "./chat"
import mmproj "./mmproj"
import model "./model"
import tokenizer "./tokenizer"
import vk "./vk"

// SPEECH_MAX_FRAMES bounds one speech response to 12 seconds (150 frames at
// 12.5 Hz); the request context is usually tighter.
SPEECH_MAX_FRAMES :: 150

// Speak_Result is the PCM and text a speech generation produced.
Speak_Result :: struct {
	samples:     []f32,
	sample_rate: int,
	text:        []i32,
	frames:      int,
	stopped:     bool,
	allocator:   mem.Allocator,
}

speak_result_destroy :: proc(result: ^Speak_Result) {
	if result == nil {
		return
	}
	delete(result.samples, result.allocator)
	delete(result.text, result.allocator)
	result^ = {}
}

// session_has_speech reports whether the session runs an LFM3 model with an
// LFM3-Audio projector that carries the speech generator and codec decoder.
session_has_speech :: proc(session: ^Session) -> bool {
	return session.arch == .Lfm3 && session.has_projector &&
		.Gen_Audio in session.projector.modalities && session.projector.lfm3a_codec.blocks != nil
}

// speak_run resets the session, prefills `prompt` from position 0 and runs the
// LFM3-Audio generation state machine with the LiquidCodec sink, returning the
// resulting 24 kHz PCM and text tokens. `allocator` owns the result buffers.
speak_run :: proc(
	session: ^Session,
	prompt: []i32,
	continuing := false,
	out_mode := model.LFM3A_Gen_Out_Mode.Auto,
	seed: u32 = 42,
	max_slots: int = SPEECH_MAX_FRAMES,
	allocator := context.allocator,
) -> (result: Speak_Result, failure: string) {
	if !session_has_speech(session) {
		return {}, "speech generation requires an LFM3 model with an LFM3-Audio --mmproj"
	}
	heap := runtime.heap_allocator()
	depth, depth_err := mmproj.lfm3a_depth_load(&session.projector, heap)
	if depth_err != .None {
		return {}, fmt.tprintf("cannot load the speech generator: %v", depth_err)
	}
	defer mmproj.lfm3a_depth_destroy(&depth)

	specials := session.tokenizer.special_ids
	tokens: model.LFM3A_Gen_Tokens
	ok: bool
	tokens.audio_start, ok = specials["<|audio_start|>"]
	if !ok {
		return {}, "the vocabulary lacks <|audio_start|>"
	}
	tokens.mixed_start, ok = specials["<|mixed_start|>"]
	if !ok {
		return {}, "the vocabulary lacks <|mixed_start|>"
	}
	tokens.text_end, ok = specials["<|text_end|>"]
	if !ok {
		return {}, "the vocabulary lacks <|text_end|>"
	}
	tokens.im_end, ok = specials["<|im_end|>"]
	if !ok {
		return {}, "the vocabulary lacks <|im_end|>"
	}

	sink: model.LFM3A_Codec_Sink
	model.lfm3a_codec_sink_init(&sink, &session.projector, heap)
	defer model.lfm3a_codec_sink_destroy(&sink)

	vk_gen: model.LFM3A_Vk_Engine
	vk_ready := false
	defer if vk_ready {
		model.lfm3a_vk_destroy(&vk_gen)
	}
	g := model.LFM3A_Gen {
		w         = &session.weights,
		depth     = &depth,
		sampling  = depth.sampling,
		sink      = model.lfm3a_codec_sink_handle,
		sink_user = &sink,
	}
	#partial switch engine in session.engine {
	case ^Lfm3_Cpu_Engine:
		g.backend = .Cpu
		g.state = &engine.state
		g.scratch = &engine.scratch
		g.pool = &engine.pool
	case ^Lfm3_Vk_Engine:
		g.backend = .Vk
		g.vk = &engine.exec
		g.pool = &engine.pool
		if verr := model.lfm3a_vk_init(&vk_gen, &engine.exec.ctx, &session.projector, &depth); verr != .None {
			return {}, fmt.tprintf("cannot initialise the Vulkan speech generator: %s", vk.vk_error_string(verr))
		}
		vk_ready = true
		g.vk_gen = &vk_gen
		sink.vk_engine = &vk_gen
	case:
		return {}, "speech generation requires the LFM3 CPU or Vulkan engine"
	}
	session_reset(session)
	generated, gen_ok := model.lfm3a_generate_prompt(&g, tokens, prompt, seed, max_slots, continuing, out_mode, heap)
	if !gen_ok {
		if sink.failed && sink.err != .None {
			return {}, fmt.tprintf("cannot decode the generated speech: %v", sink.err)
		}
		return {}, "cannot generate speech for the prompt"
	}
	defer model.lfm3a_gen_result_destroy(&generated)
	if sink.failed || !model.lfm3a_codec_sink_finish(&sink) {
		return {}, sink.err != .None ? fmt.tprintf("cannot decode the generated speech: %v", sink.err) : "cannot decode the generated speech"
	}

	samples, sample_err := make([]f32, len(sink.samples), allocator)
	if sample_err != nil {
		return {}, "out of memory"
	}
	copy(samples, sink.samples[:])
	text, text_err := make([]i32, len(generated.text), allocator)
	if text_err != nil {
		delete(samples, allocator)
		return {}, "out of memory"
	}
	copy(text, generated.text[:])
	return Speak_Result {
		samples = samples,
		sample_rate = sink.sample_rate > 0 ? sink.sample_rate : mmproj.AUDIO_OUT_SAMPLE_RATE,
		text = text,
		frames = generated.frames,
		stopped = generated.stopped,
		allocator = allocator,
	}, ""
}

// tokenizer_bos_text returns the vocabulary spelling of BOS, or "".
@(private)
tokenizer_bos_text :: proc(t: ^tokenizer.Tokenizer) -> string {
	config := &t.config
	if config.bos_id >= 0 && int(config.bos_id) < len(config.tokens) {
		return config.tokens[config.bos_id]
	}
	return ""
}

// encode_prompt_protected tokenizes a rendered prompt, keeping its request data
// spans from being read as control tokens.
@(private)
encode_prompt_protected :: proc(t: ^tokenizer.Tokenizer, prompt: chat.Prompt) -> (ids: []i32, failure: string) {
	protected := make([][2]int, len(prompt.data), context.temp_allocator)
	for span, index in prompt.data {
		protected[index] = {span.start, span.end}
	}
	encoded, err := tokenizer.encode_protected(t, prompt.text, protected)
	if err != .None {
		return nil, "cannot tokenize the prompt"
	}
	return encoded, ""
}

@(private)
speak_options :: proc(args: []string) -> Options {
	return options_parse(
		args,
		[]string{
			NGRAM_OPTION,
			"mmproj",
			"prompt",
			"out",
			"voice",
			"lang",
			"mixed",
			"seed",
			"max-tokens",
			"system",
			"threads",
			"ctx",
			"device",
			"profile",
		},
	)
}

// command_speak turns `--prompt` into speech and writes a 24 kHz PCM16 WAV to
// `--out`. By default it renders the model's TTS prompt (pure audio,
// `<|audio_start|>`); `--mixed` continues an interleaved text/audio response
// (`<|mixed_start|>`) and prints the generated text to stdout.
command_speak :: proc(args: []string) {
	options := speak_options(args)
	defer options_destroy(&options)
	path := model_path(&options)
	prompt_text := option_string(&options, "prompt", "")
	if prompt_text == "" {
		fail("speak needs --prompt")
	}
	out_path := option_string(&options, "out", "")
	if out_path == "" {
		fail("speak needs --out <file.wav>")
	}
	if "mmproj" not_in options.named {
		fail("speak needs --mmproj <path> with the LFM3-Audio projector")
	}
	ctx := option_int(&options, "ctx", DEFAULT_CTX)
	if ctx <= 0 {
		fail("--ctx must be positive")
	}
	threads := option_threads(&options)
	device := option_device(&options)
	profile := option_profile(&options)
	seed := u32(option_u64(&options, "seed", 42))
	max_slots := option_int(&options, "max-tokens", SPEECH_MAX_FRAMES)
	if max_slots <= 0 {
		fail("--max-tokens must be positive")
	}

	session, opened := open_session(
		path, ctx, threads, device, profile, false,
		ngram_path = option_string(&options, NGRAM_OPTION, ""),
		options = session_options(&options),
	)
	if !opened {
		os.exit(1)
	}
	defer destroy_session(session)
	if session.arch != .Lfm3 || !session_has_speech(session) {
		fail("speak needs an LFM3-Audio model with --mmproj and its speech generator")
	}

	bos := tokenizer_bos_text(&session.tokenizer)
	mixed := option_flag(&options, "mixed")
	prompt: chat.Prompt
	if mixed {
		system := option_string(&options, "system", "Respond with interleaved text and audio.")
		messages := make([dynamic]chat.Message, context.temp_allocator)
		if system != "" {
			append(&messages, chat.Message{role = "system", content_kind = .Text, text = system})
		}
		append(&messages, chat.Message{role = "user", content_kind = .Text, text = prompt_text})
		rendered, render_failure := chat.render(.Lfm3, messages[:], nil, {bos = bos, omit_think = true}, context.temp_allocator)
		if render_failure != "" {
			fail(render_failure)
		}
		prompt = rendered
	} else {
		voice := option_string(&options, "voice", "female")
		lang := option_string(&options, "lang", "en")
		prompt = chat.render_lfm3_tts(bos, prompt_text, lang, voice, context.temp_allocator)
	}
	ids, encode_failure := encode_prompt_protected(&session.tokenizer, prompt)
	if encode_failure != "" {
		fail(encode_failure)
	}
	if len(ids) == 0 {
		fail("the prompt tokenizes to nothing")
	}
	if len(ids) >= session.ctx {
		fail(fmt.tprintf("the prompt needs %d positions but the context holds %d", len(ids), session.ctx))
	}
	max_slots = min(max_slots, session.ctx - len(ids))

	result, failure := speak_run(session, ids, mixed, mixed ? .Mixed : .Auto, seed, max_slots)
	if failure != "" {
		fail(failure)
	}
	defer speak_result_destroy(&result)

	if mixed && len(result.text) > 0 {
		decoded, decode_err := tokenizer.decode(&session.tokenizer, result.text)
		if decode_err == .None {
			fmt.println(strings.trim_space(decoded))
			delete(decoded)
		}
	}
	wav, wav_err := mmproj.encode_wav_pcm16(result.samples, result.sample_rate)
	if wav_err != .None {
		fail(fmt.tprintf("cannot encode the WAV: %v", wav_err))
	}
	defer delete(wav)
	if write_err := os.write_entire_file(out_path, wav); write_err != nil {
		fail(fmt.tprintf("cannot write %s: %v", out_path, write_err))
	}
	fmt.eprintfln(
		"speak: %d frames, %d samples at %d Hz (%.2f s) -> %s",
		result.frames,
		len(result.samples),
		result.sample_rate,
		f64(len(result.samples)) / f64(max(result.sample_rate, 1)),
		out_path,
	)
}
