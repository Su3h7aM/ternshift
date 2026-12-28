package model

import "../tracy"
import "core:mem"
import cpu "../cpu"
import mmproj "../mmproj"
import tensor "../tensor"

// LFM3-Audio speech generation: the text/audio slot state machine of llama.cpp
// `lfm3a_gen_audio_pipeline` (`tools/mtmd/mtmd-helper-gen.cpp`, commit
// 2d69dd657e5e). Every LLM position after the prompt is one slot: a sampled
// text token, embedded normally, or one audio frame of 12 codes sampled by the
// depthformer from the LLM hidden state and fed back as the sum of its
// `out_embd` rows.
//
// Modes come from the last prompt token: `<|audio_start|>` speaks until the
// end-of-audio frame (TTS), `<|mixed_start|>` alternates 6 text slots with 12
// audio slots until `<|text_end|>`, then speaks to the end-of-audio frame;
// anything else is text, which may switch with a sampled switching token.
// Only a continued conversation may start outside the audio mode.

LFM3A_GEN_TEXT_BLOCK :: 6
LFM3A_GEN_AUDIO_BLOCK :: 12

LFM3A_Gen_Mode :: enum {
	Text,
	Audio,
	Mixed,
}

// LFM3A_Gen_Out_Mode is what a continued response may produce; it picks the
// token appended to the prompt (see `lfm3a_gen_mode_token`).
LFM3A_Gen_Out_Mode :: enum {
	Auto,
	Text,
	Audio,
	Mixed,
}

// LFM3A_Gen_Tokens are the control token ids of the vocabulary.
LFM3A_Gen_Tokens :: struct {
	audio_start, mixed_start, text_end, im_end: i32,
}

// LFM3A_Gen_Machine is the slot state. Build it with `lfm3a_gen_machine_init`.
LFM3A_Gen_Machine :: struct {
	tokens:      LFM3A_Gen_Tokens,
	mode:        LFM3A_Gen_Mode,
	// The prompt continues a conversation; an end-of-audio frame then returns
	// to text instead of ending the response.
	continuing:  bool,
	slots_left:  int,
	// Interleaving: the current block is audio.
	speaking:    bool,
	// Interleaving: `<|text_end|>` was emitted; audio runs to the end frame.
	text_done:   bool,
	// A text-only continued response: the switching tokens are banned.
	ban_switch:  bool,
}

// lfm3a_gen_mode_token is the token a continued response appends to its
// prompt for `out`, or false when none is appended.
lfm3a_gen_mode_token :: proc(tokens: LFM3A_Gen_Tokens, out: LFM3A_Gen_Out_Mode) -> (i32, bool) {
	#partial switch out {
	case .Audio:
		return tokens.audio_start, true
	case .Mixed:
		return tokens.mixed_start, true
	}
	return 0, false
}

// lfm3a_gen_machine_init picks the mode from the last prompt token. A fresh
// (non-continued) prompt must end with `<|audio_start|>`, as rendered by the
// model's "tts" chat template; otherwise it returns false.
lfm3a_gen_machine_init :: proc(
	tokens: LFM3A_Gen_Tokens,
	last_prompt_token: i32,
	continuing: bool,
	out: LFM3A_Gen_Out_Mode = .Auto,
) -> (m: LFM3A_Gen_Machine, ok: bool) {
	m.tokens = tokens
	m.continuing = continuing
	m.ban_switch = continuing && out == .Text
	switch last_prompt_token {
	case tokens.audio_start:
		m.mode = .Audio
	case tokens.mixed_start:
		m.mode = .Mixed
	case:
		m.mode = .Text
	}
	m.slots_left = LFM3A_GEN_TEXT_BLOCK
	return m, continuing || m.mode == .Audio
}

// lfm3a_gen_next_is_text reports whether the next slot is a text token.
lfm3a_gen_next_is_text :: proc(m: ^LFM3A_Gen_Machine) -> bool {
	return m.mode == .Text || (m.mode == .Mixed && !m.speaking)
}

// lfm3a_gen_on_text takes the sampled token of a text slot. It returns true
// when the token ends the response (it is then not fed); otherwise the token
// is fed to the LLM and `lfm3a_gen_end_slot` follows.
lfm3a_gen_on_text :: proc(m: ^LFM3A_Gen_Machine, token: i32) -> (stop: bool) {
	interleaving := m.mode == .Mixed
	if token == m.tokens.im_end || (!interleaving && token == m.tokens.text_end) {
		return true
	}
	if !interleaving {
		if token == m.tokens.audio_start {
			m.mode = .Audio
		} else if token == m.tokens.mixed_start {
			m.mode = .Mixed
			m.slots_left = LFM3A_GEN_TEXT_BLOCK
			m.speaking = false
			m.text_done = false
		}
	} else if token == m.tokens.text_end {
		m.text_done = true
		m.speaking = true
	}
	return false
}

// lfm3a_gen_on_frame takes the outcome of an audio slot. On an end-of-audio
// frame a fresh TTS response stops (`stop`); a continued one flushes the codec
// tail (`flush`) and returns to text, feeding the end frame's embedding.
lfm3a_gen_on_frame :: proc(m: ^LFM3A_Gen_Machine, is_eos: bool) -> (stop, flush: bool) {
	if !is_eos {
		return false, false
	}
	if !m.continuing {
		return true, false
	}
	m.mode = .Text
	return false, true
}

// lfm3a_gen_end_slot counts a fed slot down. `interleaving` is whether the
// slot started in mixed mode; the switching token itself does not count.
lfm3a_gen_end_slot :: proc(m: ^LFM3A_Gen_Machine, interleaving: bool) {
	if !interleaving || m.text_done {
		return
	}
	m.slots_left -= 1
	if m.slots_left == 0 {
		m.speaking = !m.speaking
		m.slots_left = m.speaking ? LFM3A_GEN_AUDIO_BLOCK : LFM3A_GEN_TEXT_BLOCK
	}
}

// LFM3A_Gen_IO connects the machine to an LLM and a depthformer. `user` is
// passed back to every proc.
LFM3A_Gen_IO :: struct {
	user:        rawptr,
	// forward runs one LLM position: the token `token` when `row` is nil,
	// else the embedding row `row`. It writes the post-norm hidden state into
	// `hidden` and returns the logits of the position.
	forward:     proc(user: rawptr, token: i32, row: []f32, hidden: []f32, compute_logits: bool) -> (logits: []f32, ok: bool),
	// frame samples one audio frame from `hidden`; see
	// `mmproj.lfm3a_depth_sample_frame` (`feedback` only when it returns
	// non-EOS or `continuing`).
	frame:       proc(user: rawptr, hidden: []f32, hist: []i32, codes: []i32, feedback: []f32, continuing: bool) -> (is_eos, ok: bool),
	// sample_text picks a text token from `logits` (which it may modify).
	sample_text: proc(user: rawptr, logits: []f32) -> i32,
	// codes is the codec seam: it receives each non-EOS frame (`flush` false)
	// and the flush of a finished segment (`flush` true, `codes` nil). May be
	// nil when only the codes are wanted.
	codes:       proc(user: rawptr, codes: []i32, flush: bool) -> bool,
}

// LFM3A_Gen_Result is what a generation produced. `codes` holds the non-EOS
// frames, `n_cb` per frame, frame-major; `text` the fed text tokens.
LFM3A_Gen_Result :: struct {
	codes:  [dynamic]i32,
	text:   [dynamic]i32,
	frames: int,
	// The response ended on its own (EOS frame or end token), not on the limit.
	stopped: bool,
}

lfm3a_gen_result_destroy :: proc(r: ^LFM3A_Gen_Result) {
	delete(r.codes)
	delete(r.text)
	r^ = {}
}

// lfm3a_generate runs slots from the prompt's last hidden state and logits
// until the response stops or `max_slots` slots were fed. `hidden` (the LLM
// width) is updated in place.
lfm3a_generate :: proc(
	m: ^LFM3A_Gen_Machine,
	io: LFM3A_Gen_IO,
	hidden: []f32,
	logits: []f32,
	n_cb: int,
	max_slots: int,
	result: ^LFM3A_Gen_Result,
	allocator := context.allocator,
) -> (ok: bool) {
	frame := make([]i32, n_cb, context.temp_allocator)
	defer delete(frame, context.temp_allocator)
	feedback := make([]f32, len(hidden), context.temp_allocator)
	defer delete(feedback, context.temp_allocator)
	if result.codes == nil {
		result.codes = make([dynamic]i32, allocator)
		result.text = make([dynamic]i32, allocator)
	}
	logits := logits
	for _ in 0..<max_slots {
		interleaving := m.mode == .Mixed
		if lfm3a_gen_next_is_text(m) {
			if m.ban_switch {
				logits[m.tokens.audio_start] = -max(f32)
				logits[m.tokens.mixed_start] = -max(f32)
			}
			token := io.sample_text(io.user, logits)
			if lfm3a_gen_on_text(m, token) {
				result.stopped = true
				return true
			}
			append(&result.text, token)
			lfm3a_gen_end_slot(m, interleaving)
			logits = io.forward(io.user, token, nil, hidden, lfm3a_gen_next_is_text(m)) or_return
		} else {
			is_eos := io.frame(io.user, hidden, result.codes[:], frame, feedback, m.continuing) or_return
			stop, flush := lfm3a_gen_on_frame(m, is_eos)
			if stop {
				result.stopped = true
				return true
			}
			if flush {
				if io.codes != nil {
					io.codes(io.user, nil, true) or_return
				}
			} else {
				append(&result.codes, ..frame)
				result.frames += 1
				if io.codes != nil {
					io.codes(io.user, frame, false) or_return
				}
			}
			lfm3a_gen_end_slot(m, interleaving)
			logits = io.forward(io.user, 0, feedback, hidden, lfm3a_gen_next_is_text(m)) or_return
		}
	}
	return true
}

// LFM3A_Gen_Backend selects which LFM3 backbone runs the generation slots.
LFM3A_Gen_Backend :: enum {
	Cpu,
	Vk,
}

// LFM3A_Gen runs `lfm3a_generate` on the CPU or Vulkan LFM3 backbone. The
// depthformer and codec run on the CPU unless `vk_gen` supplies the Vulkan
// speech-output engine. Text slots use `text_sampler` (greedy when nil). Both
// backends share the same slot state machine through `LFM3A_Gen_IO`.
LFM3A_Gen :: struct {
	backend:      LFM3A_Gen_Backend,
	w:            ^LFM3_Weights,
	state:        ^LFM3_State,
	scratch:      ^cpu.Scratch,
	pool:         ^tensor.Thread_Pool,
	vk:           ^LFM3_Vk_Executor,
	// Optional Vulkan depthformer/codec executor. When set on the Vulkan
	// backend the depthformer and codec run on device too.
	vk_gen:       ^LFM3A_Vk_Engine,
	// Absolute next position of the backbone; advanced by every forward.
	pos:          int,
	depth:        ^mmproj.LFM3A_Depth,
	rng:          mmproj.MT19937,
	sampling:     mmproj.LFM3A_Depth_Sampling,
	text_sampler: ^Sampler,
	text_recent:  [dynamic]i32,
	// sink is the codec seam (codes -> PCM); nil collects codes only.
	sink:         proc(user: rawptr, codes: []i32, flush: bool) -> bool,
	sink_user:    rawptr,
	// on_text receives every sampled text token, including control tokens.
	on_text:      proc(user: rawptr, token: i32),
	on_text_user: rawptr,
}

// LFM3A_Cpu_Gen is the former CPU-only name of `LFM3A_Gen`.
LFM3A_Cpu_Gen :: LFM3A_Gen

@(private)
lfm3a_gen_max_seq :: proc(g: ^LFM3A_Gen) -> int {
	if g.backend == .Vk {
		return g.vk != nil ? g.vk.max_seq : 0
	}
	return g.state != nil ? g.state.max_seq : 0
}

// lfm3a_gen_prefill runs the prompt from position 0, writes the last hidden
// state and returns its logits.
@(private)
lfm3a_gen_prefill :: proc(g: ^LFM3A_Gen, tokens: []i32, hidden: []f32) -> (logits: []f32, ok: bool) {
	switch g.backend {
	case .Cpu:
		return lfm3_forward_batch(g.w, g.state, g.scratch, g.pool, tokens, 0, true, nil, hidden), true
	case .Vk:
		ids := make([]u32, len(tokens), context.temp_allocator)
		defer delete(ids, context.temp_allocator)
		for token, index in tokens {
			ids[index] = u32(token)
		}
		input := Multimodal_Input{tokens = ids}
		vk_logits, err := lfm3_vk_forward_multimodal(g.vk, input, 0, true, hidden)
		return vk_logits, err == .None
	}
	return nil, false
}

// lfm3a_gen_forward runs one backbone position: `token`, or the embedding
// `row` when it is non-nil. It advances `g.pos` and writes the post-norm
// hidden state.
@(private)
lfm3a_gen_forward :: proc(g: ^LFM3A_Gen, token: i32, row: []f32, hidden: []f32, compute_logits: bool) -> (logits: []f32, ok: bool) {
	if g.pos < 0 || g.pos >= lfm3a_gen_max_seq(g) {
		return nil, false
	}
	switch g.backend {
	case .Cpu:
		spans: [1]Embedding_Span
		embed: []Embedding_Span
		if row != nil {
			spans[0] = {start = 0, count = 1, rows = row}
			embed = spans[:]
		}
		logits = lfm3_forward_token(g.w, g.state, g.scratch, g.pool, token, g.pos, compute_logits, embed, hidden)
		g.pos += 1
		return logits, true
	case .Vk:
		ids := [1]u32{row != nil ? 0 : u32(token)}
		input := Multimodal_Input{tokens = ids[:]}
		spans: [1]Embedding_Span
		if row != nil {
			spans[0] = {start = 0, count = 1, rows = row}
			input.embed_spans = spans[:]
		}
		step_logits, err := lfm3_vk_forward_multimodal(g.vk, input, g.pos, compute_logits, hidden)
		if err != .None {
			return nil, false
		}
		g.pos += 1
		return step_logits, true
	}
	return nil, false
}

// lfm3a_gen_io binds `g` to the machine's IO.
lfm3a_gen_io :: proc(g: ^LFM3A_Gen) -> LFM3A_Gen_IO {
	forward :: proc(user: rawptr, token: i32, row: []f32, hidden: []f32, compute_logits: bool) -> ([]f32, bool) {
		return lfm3a_gen_forward((^LFM3A_Gen)(user), token, row, hidden, compute_logits)
	}
	frame_impl :: proc(user: rawptr, hidden: []f32, hist: []i32, codes: []i32, feedback: []f32, continuing: bool) -> (bool, bool) {
		g := (^LFM3A_Gen)(user)
		if g.vk_gen != nil {
			is_eos, err := lfm3a_vk_depth_sample_frame(g.vk_gen, &g.rng, g.sampling, hidden, hist, codes, feedback, continuing)
			return is_eos, err == .None
		}
		is_eos, err := mmproj.lfm3a_depth_sample_frame(g.depth, &g.rng, g.sampling, hidden, hist, codes, feedback, continuing)
		return is_eos, err == .None
	}
	sample_text :: proc(user: rawptr, logits: []f32) -> i32 {
		g := (^LFM3A_Gen)(user)
		token: i32
		if g.text_sampler == nil {
			token = argmax(logits)
		} else {
			token = sample(g.text_sampler, logits, g.text_recent[:])
		}
		append(&g.text_recent, token)
		if g.on_text != nil {
			g.on_text(g.on_text_user, token)
		}
		return token
	}
	codes :: proc(user: rawptr, codes: []i32, flush: bool) -> bool {
		g := (^LFM3A_Gen)(user)
		return g.sink == nil || g.sink(g.sink_user, codes, flush)
	}
	return {user = g, forward = forward, frame = frame_impl, sample_text = sample_text, codes = codes}
}

// lfm3a_generate_prompt prefills `prompt` from position 0 and generates. When
// `continuing` is true, `lfm3a_gen_mode_token` appends the switching token for
// `out_mode` to the prompt as llama.cpp does. `seed` seeds the depthformer
// stream as llama.cpp's `std::mt19937`. The result's buffers use `allocator`.
lfm3a_generate_prompt :: proc(
	g: ^LFM3A_Gen,
	tokens: LFM3A_Gen_Tokens,
	prompt: []i32,
	seed: u32,
	max_slots: int,
	continuing := false,
	out_mode := LFM3A_Gen_Out_Mode.Auto,
	allocator := context.allocator,
) -> (result: LFM3A_Gen_Result, ok: bool) {
	if g == nil {
		return {}, false
	}
	max_seq := lfm3a_gen_max_seq(g)
	valid_backend := g.w != nil && g.depth != nil && (g.backend == .Cpu ? g.state != nil && g.scratch != nil : g.vk != nil)
	if !valid_backend || max_seq <= 0 || len(prompt) == 0 || len(prompt) > max_seq {
		return {}, false
	}
	effective := prompt
	appended: []i32
	defer delete(appended, context.temp_allocator)
	if continuing {
		if token, has_token := lfm3a_gen_mode_token(tokens, out_mode); has_token {
			if len(prompt) >= max_seq {
				return {}, false
			}
			appended = make([]i32, len(prompt) + 1, context.temp_allocator)
			copy(appended, prompt)
			appended[len(prompt)] = token
			effective = appended
		}
	}
	m := lfm3a_gen_machine_init(tokens, effective[len(effective) - 1], continuing, out_mode) or_return
	mmproj.mt19937_seed(&g.rng, seed)
	hidden := make([]f32, g.w.cfg.embedding_length, allocator)
	defer delete(hidden, allocator)
	g.pos = 0
	logits, prefill_ok := lfm3a_gen_prefill(g, effective, hidden)
	if !prefill_ok {
		return {}, false
	}
	g.pos = len(effective)
	// Keep the caller's slice intact: the sampler's recent-token list is
	// per-prompt scratch owned by this temp scope.
	previous_recent := g.text_recent
	g.text_recent = make([dynamic]i32, 0, 0, context.temp_allocator)
	defer {
		delete(g.text_recent)
		g.text_recent = previous_recent
	}
	result.codes = make([dynamic]i32, allocator)
	result.text = make([dynamic]i32, allocator)
	if !lfm3a_generate(&m, lfm3a_gen_io(g), hidden, logits, g.depth.n_cb, max_slots, &result, allocator) {
		lfm3a_gen_result_destroy(&result)
		return {}, false
	}
	return result, true
}

// lfm3a_cpu_generate prefills `prompt` from position 0 and generates on the CPU.
lfm3a_cpu_generate :: proc(
	g: ^LFM3A_Cpu_Gen,
	tokens: LFM3A_Gen_Tokens,
	prompt: []i32,
	seed: u32,
	max_slots: int,
	continuing := false,
	out_mode := LFM3A_Gen_Out_Mode.Auto,
	allocator := context.allocator,
) -> (result: LFM3A_Gen_Result, ok: bool) {
	return lfm3a_generate_prompt(g, tokens, prompt, seed, max_slots, continuing, out_mode, allocator)
}

// lfm3a_cpu_speak prefills `prompt` (a fresh TTS prompt ending in
// `<|audio_start|>`) from position 0 and generates until the end-of-audio
// frame.
lfm3a_cpu_speak :: proc(
	g: ^LFM3A_Cpu_Gen,
	tokens: LFM3A_Gen_Tokens,
	prompt: []i32,
	seed: u32,
	max_slots: int,
	allocator := context.allocator,
) -> (result: LFM3A_Gen_Result, ok: bool) {
	return lfm3a_generate_prompt(g, tokens, prompt, seed, max_slots, false, .Auto, allocator)
}

// LFM3A_Codec_Sink is the generation sink that turns each audio segment's
// frames into PCM through the LiquidCodec decoder. It buffers one segment's
// codes and decodes them on `flush` (a continued response returning to text)
// or on `finish` (the end of a response).
LFM3A_Codec_Sink :: struct {
	projector:   ^mmproj.Projector,
	// vk_engine, when set, decodes the buffered segment with the Vulkan codec.
	vk_engine:   ^LFM3A_Vk_Engine,
	codes:       [dynamic]i32,
	samples:     [dynamic]f32,
	sample_rate: int,
	err:         mmproj.Error,
	failed:      bool,
	allocator:   mem.Allocator,
}

// lfm3a_codec_sink_init prepares an empty sink. `projector` must carry the
// codec decoder weights.
lfm3a_codec_sink_init :: proc(s: ^LFM3A_Codec_Sink, projector: ^mmproj.Projector, allocator := context.allocator) {
	s^ = {
		projector   = projector,
		sample_rate = mmproj.AUDIO_OUT_SAMPLE_RATE,
		allocator   = allocator,
	}
	s.codes = make([dynamic]i32, 0, LFM3A_GEN_AUDIO_BLOCK * mmproj.LFM3A_DEPTH_CODEBOOKS, allocator)
	s.samples = make([dynamic]f32, allocator)
}

// lfm3a_codec_sink_destroy releases the sink's buffers.
lfm3a_codec_sink_destroy :: proc(s: ^LFM3A_Codec_Sink) {
	if s == nil {
		return
	}
	delete(s.codes)
	delete(s.samples)
	s^ = {}
}

@(private)
lfm3a_codec_sink_decode :: proc(s: ^LFM3A_Codec_Sink) -> bool {
	if s.failed {
		return false
	}
	if len(s.codes) == 0 {
		return true
	}
	pcm: mmproj.Pcm
	if s.vk_engine != nil {
		polar, verr := lfm3a_vk_codec_polar(s.vk_engine, s.codes[:], s.allocator)
		if verr != .None {
			s.err = .Bad_Audio
			s.failed = true
			return false
		}
		tracy.zone("lfm3a.istft")
		decoded, ok := mmproj.lfm3a_istft(polar, s.allocator)
		if !ok {
			delete(polar, s.allocator)
			s.err = .Out_Of_Memory
			s.failed = true
			return false
		}
		delete(polar, s.allocator)
		pcm = decoded
	} else {
		err := mmproj.Error.None
		pcm, err = mmproj.lfm3a_codec_decode(s.projector, s.codes[:], s.allocator)
		if err != .None {
			s.err = err
			s.failed = true
			return false
		}
	}
	defer mmproj.pcm_destroy(&pcm)
	if len(pcm.samples) > 0 {
		if _, aerr := append(&s.samples, ..pcm.samples); aerr != nil {
			s.err = .Out_Of_Memory
			s.failed = true
			return false
		}
	}
	s.sample_rate = pcm.sample_rate
	clear(&s.codes)
	return true
}

// lfm3a_codec_sink_handle is the `LFM3A_Gen_IO.codes` callback: frames append
// to the current segment and `flush` decodes and appends its PCM.
lfm3a_codec_sink_handle :: proc(user: rawptr, codes: []i32, flush: bool) -> bool {
	s := (^LFM3A_Codec_Sink)(user)
	if s.failed {
		return false
	}
	if flush {
		return lfm3a_codec_sink_decode(s)
	}
	if len(codes) > 0 {
		if _, aerr := append(&s.codes, ..codes); aerr != nil {
			s.err = .Out_Of_Memory
			s.failed = true
			return false
		}
	}
	return true
}

// lfm3a_codec_sink_finish decodes the remaining frames of a response that
// ended without a flush (a fresh TTS response).
lfm3a_codec_sink_finish :: proc(s: ^LFM3A_Codec_Sink) -> bool {
	return lfm3a_codec_sink_decode(s)
}
