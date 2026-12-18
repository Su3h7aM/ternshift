package main

import "base:runtime"
import "core:encoding/base64"
import "core:fmt"
import "core:math/rand"
import "core:mem"
import "core:mem/virtual"
import "core:strings"
import "core:sync"
import "core:time"
import chat "./chat"
import http "./http"
import mmproj "./mmproj"
import model "./model"
import tokenizer "./tokenizer"

// Realtime speech-to-speech over the OpenAI Realtime event shape: one WebSocket
// per conversation. Incoming audio is buffered as base64 PCM16, committed into
// a user turn, and `response.create` renders the conversation for LFM3-Audio
// with the mixed text/audio state machine, streaming each decoded 80 ms audio
// frame and text token as an event.

REALTIME_DEFAULT_RATE :: 24000
REALTIME_DEFAULT_INSTRUCTIONS :: "Respond with interleaved text and audio."
REALTIME_MAX_AUDIO_BYTES :: 32 * mem.Megabyte
REALTIME_MAX_ITEMS :: 256

Realtime_Item :: struct {
	role:      string,
	text:      string,
	audio_wav: string,
}

Realtime_Connection :: struct {
	allocator:    mem.Allocator,
	ws:           ^http.WebSocket,
	state:        ^Serve_State,
	mutex:        sync.Mutex,
	id_mutex:     sync.Mutex,
	closed:       bool,
	refs:         int,
	// Session fields (server thread writes under mutex; worker snapshots).
	session_id:   string,
	instructions: string,
	voice:        string,
	language:     string,
	input_rate:   int,
	pcm:          [dynamic]u8,
	items:        [dynamic]Realtime_Item,
	response_seq: u64,
	event_seq:    u64,
	max_output_tokens: int,
	// Worker-owned incremental LFM3 session cache. The engine keeps the
	// generated slots; the next turn only appends the closing boundary and
	// the new items.
	session_valid:        bool,
	session_serial:       u64,
	session_pos:          int,
	session_items:        int,
	session_instructions: string,
}

@(private)
realtime_retain :: proc(rt: ^Realtime_Connection) {
	sync.atomic_add(&rt.refs, 1)
}

@(private)
realtime_release :: proc(rt: ^Realtime_Connection) {
	previous := sync.atomic_sub(&rt.refs, 1)
	if previous != 1 {
		return
	}
	allocator := rt.allocator
	if rt.ws != nil {
		http.websocket_release(rt.ws)
		rt.ws = nil
	}
	delete(rt.session_instructions, allocator)
	for item in rt.items {
		delete(item.role, allocator)
		delete(item.text, allocator)
		delete(item.audio_wav, allocator)
	}
	delete(rt.items)
	delete(rt.pcm)
	delete(rt.session_id, allocator)
	delete(rt.instructions, allocator)
	delete(rt.voice, allocator)
	delete(rt.language, allocator)
	free(rt, allocator)
}

@(private = "file")
realtime_on_message :: proc(user_data: rawptr, opcode: http.WebSocket_Opcode, payload: []u8) {
	rt := (^Realtime_Connection)(user_data)
	if opcode != .Text || rt.state == nil {
		return
	}
	sync.mutex_lock(&rt.mutex)
	closed := rt.closed
	sync.mutex_unlock(&rt.mutex)
	if closed {
		return
	}
	realtime_process_event(rt.state, rt, string(payload))
}

@(private = "file")
realtime_on_close :: proc(user_data: rawptr) {
	rt := (^Realtime_Connection)(user_data)
	sync.mutex_lock(&rt.mutex)
	rt.closed = true
	sync.mutex_unlock(&rt.mutex)
	realtime_release(rt)
}

@(private = "file")
realtime_event_id :: proc(rt: ^Realtime_Connection, allocator := context.temp_allocator) -> string {
	sync.mutex_lock(&rt.id_mutex)
	rt.event_seq += 1
	seq := rt.event_seq
	response_seq := rt.response_seq
	sync.mutex_unlock(&rt.id_mutex)
	return fmt.aprintf("event_%d_%d", response_seq, seq, allocator = allocator)
}

@(private = "file")
realtime_send_json :: proc(rt: ^Realtime_Connection, type_name, body_fields: string) {
	if rt.ws == nil {
		return
	}
	builder := strings.builder_make(context.temp_allocator)
	strings.write_string(&builder, `{"type":`)
	chat.json_write_string(&builder, type_name)
	strings.write_string(&builder, `,"event_id":`)
	chat.json_write_string(&builder, realtime_event_id(rt))
	if body_fields != "" {
		strings.write_byte(&builder, ',')
		strings.write_string(&builder, body_fields)
	}
	strings.write_byte(&builder, '}')
	_ = http.websocket_send_text(rt.ws, strings.to_string(builder))
}

@(private = "file")
realtime_send_error :: proc(rt: ^Realtime_Connection, message: string) {
	builder := strings.builder_make(context.temp_allocator)
	strings.write_string(&builder, `"error":{"type":"invalid_request_error","message":`)
	chat.json_write_string(&builder, message)
	strings.write_byte(&builder, '}')
	realtime_send_json(rt, "error", strings.to_string(builder))
}

@(private = "file")
realtime_session_json :: proc(rt: ^Realtime_Connection) -> string {
	builder := strings.builder_make(context.temp_allocator)
	strings.write_string(&builder, `"session":{"id":`)
	chat.json_write_string(&builder, rt.session_id)
	strings.write_string(&builder, `,"object":"realtime.session","model":`)
	chat.json_write_string(&builder, rt.state != nil ? rt.state.config.model_name : "")
	strings.write_string(&builder, `,"instructions":`)
	chat.json_write_string(&builder, rt.instructions)
	strings.write_string(&builder, `,"output_modalities":["audio","text"],"voice":`)
	chat.json_write_string(&builder, rt.voice)
	fmt.sbprintf(&builder, `,"audio":{{"input":{{"format":{{"type":"audio/pcm","rate":%d}}}},"output":{{"format":{{"type":"audio/pcm","rate":%d}},"voice":`, rt.input_rate, mmproj.AUDIO_OUT_SAMPLE_RATE)
	chat.json_write_string(&builder, rt.voice)
	strings.write_string(&builder, `,"language":`)
	chat.json_write_string(&builder, rt.language)
	strings.write_string(&builder, `}}}`)
	return strings.to_string(builder)
}

@(private = "file")
realtime_send_session :: proc(rt: ^Realtime_Connection, type_name: string) {
	builder := strings.builder_make(context.temp_allocator)
	strings.write_string(&builder, realtime_session_json(rt))
	realtime_send_json(rt, type_name, strings.to_string(builder))
}

// realtime_sink is the LFM3A_Gen_IO `codes` callback: it decodes each frame
// through the streaming codec and sends its PCM16 samples as a
// response.audio.delta event.
Realtime_Sink :: struct {
	rt:            ^Realtime_Connection,
	projector:     ^mmproj.Projector,
	allocator:     mem.Allocator,
	max_positions: int,
	stream:        mmproj.LFM3A_Codec_Stream,
	stream_ready:  bool,
	// use_vk decodes frames through the Vulkan codec and its streaming ISTFT.
	use_vk:        bool,
	vk_engine:     ^model.LFM3A_Vk_Engine,
	vk_istft:      mmproj.Istft,
	vk_active:     bool,
	failed:        bool,
	item_id:       string,
	response_id:   string,
}

@(private = "file")
realtime_sink_emit :: proc(s: ^Realtime_Sink, samples: []f32) -> bool {
	if len(samples) == 0 {
		return true
	}
	pcm_bytes, pcm_err := mmproj.encode_pcm16(samples, context.temp_allocator)
	if pcm_err != .None {
		s.failed = true
		return false
	}
	encoded, b64_err := base64.encode(pcm_bytes, allocator = context.temp_allocator)
	if b64_err != nil {
		s.failed = true
		return false
	}
	builder := strings.builder_make(context.temp_allocator)
	strings.write_string(&builder, `"response_id":`)
	chat.json_write_string(&builder, s.response_id)
	strings.write_string(&builder, `,"item_id":`)
	chat.json_write_string(&builder, s.item_id)
	strings.write_string(&builder, `,"output_index":0,"content_index":0,"delta":`)
	chat.json_write_string(&builder, encoded)
	realtime_send_json(s.rt, "response.audio.delta", strings.to_string(builder))
	return true
}

@(private = "file")
realtime_sink_finish_segment :: proc(s: ^Realtime_Sink) -> bool {
	if s.vk_active {
		out: [mmproj.ISTFT_N_FFT - mmproj.ISTFT_HOP]f32
		flushed, ok := mmproj.istft_flush(&s.vk_istft, out[:])
		s.vk_active = false
		if !ok {
			s.failed = true
			return false
		}
		written := max(flushed - mmproj.ISTFT_TRIM, 0)
		return realtime_sink_emit(s, out[:written])
	}
	if !s.stream_ready {
		return true
	}
	out: [mmproj.ISTFT_N_FFT - mmproj.ISTFT_HOP]f32
	written, ok := mmproj.lfm3a_codec_stream_finish(&s.stream, out[:])
	if !ok {
		mmproj.lfm3a_codec_stream_destroy(&s.stream)
		s.stream_ready = false
		s.failed = true
		return false
	}
	if !realtime_sink_emit(s, out[:written]) {
		mmproj.lfm3a_codec_stream_destroy(&s.stream)
		s.stream_ready = false
		return false
	}
	mmproj.lfm3a_codec_stream_destroy(&s.stream)
	s.stream_ready = false
	return true
}

@(private = "file")
realtime_sink_codes :: proc(user_data: rawptr, codes: []i32, flush: bool) -> bool {
	s := (^Realtime_Sink)(user_data)
	if s.failed {
		return false
	}
	if flush {
		return realtime_sink_finish_segment(s)
	}
	if len(codes) != mmproj.LFM3A_CODEC_CODEBOOKS {
		s.failed = true
		return false
	}
	if s.use_vk {
		if s.vk_engine == nil {
			s.failed = true
			return false
		}
		if !s.vk_active {
			if err := model.lfm3a_vk_codec_reset(s.vk_engine); err != .None {
				s.failed = true
				return false
			}
			mmproj.istft_init(&s.vk_istft)
			s.vk_active = true
		}
		polar: [mmproj.LFM3A_CODEC_FRAME_STACK * 2 * mmproj.ISTFT_BINS]f32
		if err := model.lfm3a_vk_codec_chunk(s.vk_engine, codes, polar[:]); err != .None {
			s.failed = true
			return false
		}
		out: [mmproj.ISTFT_HOP * mmproj.LFM3A_CODEC_FRAME_STACK]f32
		written := 0
		frame_values := 2 * mmproj.ISTFT_BINS
		for frame in 0 ..< mmproj.LFM3A_CODEC_FRAME_STACK {
			count, ok := mmproj.istft_process_polar_frame(
				&s.vk_istft,
				polar[frame*frame_values:][:frame_values],
				out[written:],
			)
			if !ok {
				s.failed = true
				return false
			}
			written += count
		}
		return realtime_sink_emit(s, out[:written])
	}
	if !s.stream_ready {
		err := mmproj.lfm3a_codec_stream_init(&s.stream, s.projector, s.max_positions, s.allocator)
		if err != .None {
			s.failed = true
			return false
		}
		s.stream_ready = true
	}
	out: [mmproj.ISTFT_HOP * mmproj.LFM3A_CODEC_FRAME_STACK]f32
	written, frame_err := mmproj.lfm3a_codec_stream_frame(&s.stream, codes, out[:])
	if frame_err != .None {
		s.failed = true
		return false
	}
	return realtime_sink_emit(s, out[:written])
}

Realtime_Text_State :: struct {
	rt:          ^Realtime_Connection,
	tokenizer:   ^tokenizer.Tokenizer,
	tokens:      model.LFM3A_Gen_Tokens,
	response_id: string,
	item_id:     string,
	transcript:  strings.Builder,
	failed:      bool,
	started:     time.Tick,
}

@(private = "file")
realtime_text_delta :: proc(ts: ^Realtime_Text_State, token: i32) {
	if token == ts.tokens.im_end || token == ts.tokens.text_end ||
	   token == ts.tokens.audio_start || token == ts.tokens.mixed_start {
		return
	}
	text, decode_err := tokenizer.decode_token(ts.tokenizer, token, context.temp_allocator)
	if decode_err != .None || text == "" {
		return
	}
	strings.write_string(&ts.transcript, text)
	for type_name in ([]string{"response.audio_transcript.delta", "response.text.delta"}) {
		builder := strings.builder_make(context.temp_allocator)
		strings.write_string(&builder, `"response_id":`)
		chat.json_write_string(&builder, ts.response_id)
		strings.write_string(&builder, `,"item_id":`)
		chat.json_write_string(&builder, ts.item_id)
		strings.write_string(&builder, `,"output_index":0,"content_index":0,"delta":`)
		chat.json_write_string(&builder, text)
		realtime_send_json(ts.rt, type_name, strings.to_string(builder))
	}
}

@(private = "file")
realtime_state_on_text :: proc(user: rawptr, token: i32) {
	realtime_text_delta((^Realtime_Text_State)(user), token)
}

@(private)
realtime_commit_pcm :: proc(rt: ^Realtime_Connection) -> (item_count: int, failure: string) {
	sync.guard(&rt.mutex)
	if len(rt.pcm) == 0 {
		return len(rt.items), ""
	}
	if len(rt.pcm) % 2 != 0 {
		clear(&rt.pcm)
		return len(rt.items), "input audio is not whole PCM16 samples"
	}
	count := len(rt.pcm) / 2
	samples := make([]f32, count, context.temp_allocator)
	for index in 0..<count {
		raw := u16(rt.pcm[index*2]) | (u16(rt.pcm[index*2 + 1]) << 8)
		samples[index] = f32(i16(raw)) / 32768.0
	}
	clear(&rt.pcm)
	if rt.input_rate != 16000 {
		out, err := mmproj.resample_sinc(samples, rt.input_rate, 16000, context.temp_allocator)
		if err != .None {
			return len(rt.items), fmt.tprintf("cannot resample input audio at %d Hz: %v", rt.input_rate, err)
		}
		samples = out
	}
	if len(samples) == 0 {
		return len(rt.items), "the input audio buffer is empty"
	}
	wav, wav_err := mmproj.encode_wav_pcm16(samples, 16000, context.temp_allocator)
	if wav_err != .None {
		return len(rt.items), fmt.tprintf("cannot encode input audio: %v", wav_err)
	}
	if len(rt.items) >= REALTIME_MAX_ITEMS {
		return len(rt.items), "the conversation has too many items"
	}
	append(&rt.items, Realtime_Item{
		role = strings.clone("user", rt.allocator),
		text = strings.clone("", rt.allocator),
		audio_wav = strings.clone(string(wav), rt.allocator),
	})
	return len(rt.items), ""
}

@(private = "file")
realtime_next_mixed_slots :: proc(rt: ^Realtime_Connection, requested: int) -> int {
	if requested > 0 {
		return min(requested, SPEECH_MAX_FRAMES * 2)
	}
	return SPEECH_MAX_FRAMES
}

// realtime_generate_response runs one assistant turn: build the conversation
// prompt (or only the new suffix on the incremental session path), prefill the
// audio encoder and LLM, then stream the mixed text/audio generation as
// Realtime events.
@(private)
realtime_generate_response :: proc(state: ^Serve_State, rt: ^Realtime_Connection, requested_slots: int) {
	session := state.session
	if !session_has_speech(session) {
		realtime_send_error(rt, "realtime speech requires an LFM3 model with an LFM3-Audio --mmproj")
		return
	}
	cpu_engine, is_cpu := session.engine.(^Lfm3_Cpu_Engine)
	vk_engine, is_vk := session.engine.(^Lfm3_Vk_Engine)
	if !is_cpu && !is_vk {
		realtime_send_error(rt, "realtime speech requires an LFM3 CPU or Vulkan engine")
		return
	}
	sync.mutex_lock(&rt.mutex)
	if rt.closed {
		sync.mutex_unlock(&rt.mutex)
		return
	}
	instructions := strings.clone(rt.instructions, context.temp_allocator)
	items_copy := make([]Realtime_Item, len(rt.items), context.temp_allocator)
	copy(items_copy, rt.items[:])
	base_items := len(items_copy)
	sync.mutex_unlock(&rt.mutex)
	if base_items == 0 {
		realtime_send_error(rt, "response.create needs a conversation item or committed audio")
		return
	}
	heap := runtime.heap_allocator()
	specials := session.tokenizer.special_ids
	tokens: model.LFM3A_Gen_Tokens
	ok: bool
	tokens.audio_start, ok = specials["<|audio_start|>"]
	if !ok {
		realtime_send_error(rt, "the vocabulary lacks <|audio_start|>")
		return
	}
	tokens.mixed_start, ok = specials["<|mixed_start|>"]
	if !ok {
		realtime_send_error(rt, "the vocabulary lacks <|mixed_start|>")
		return
	}
	tokens.text_end, ok = specials["<|text_end|>"]
	if !ok {
		realtime_send_error(rt, "the vocabulary lacks <|text_end|>")
		return
	}
	tokens.im_end, ok = specials["<|im_end|>"]
	if !ok {
		realtime_send_error(rt, "the vocabulary lacks <|im_end|>")
		return
	}

	serial_now := state.session_serial
	fresh := !rt.session_valid || rt.session_serial != serial_now ||
		rt.session_items > base_items || rt.session_instructions != instructions
	if fresh {
		rt.session_valid = false
	}

	append_item_messages :: proc(
		messages: ^[dynamic]chat.Message, audio_wavs: ^[dynamic]string, item: Realtime_Item,
	) {
		if item.audio_wav != "" {
			parts := make([dynamic]chat.Content_Part, context.temp_allocator)
			if item.text != "" {
				append(&parts, chat.Content_Part{kind = .Text, text = item.text})
			}
			append(&parts, chat.Content_Part{
				kind = .Audio_Data,
				audio_data = "AA==",
				audio_format = "wav",
			})
			text := item.text
			if text != "" {
				text = strings.concatenate({text, " "}, context.temp_allocator)
			}
			append(messages, chat.Message{
				role = item.role,
				content_kind = .Parts,
				text = text,
				parts = parts[:],
			})
			append(audio_wavs, item.audio_wav)
		} else {
			append(messages, chat.Message{role = item.role, content_kind = .Text, text = item.text})
		}
	}

	messages := make([dynamic]chat.Message, context.temp_allocator)
	audio_wavs := make([dynamic]string, context.temp_allocator)
	prompt_text: string
	protected := make([][2]int, 0, context.temp_allocator)
	start_pos := 0
	if fresh {
		if instructions != "" {
			append(&messages, chat.Message{role = "system", content_kind = .Text, text = instructions})
		}
		for item in items_copy {
			append_item_messages(&messages, &audio_wavs, item)
		}
		prompt, render_failure := chat.render(
			.Lfm3, messages[:], nil,
			{bos = state.config.bos, omit_think = true},
			context.temp_allocator,
		)
		if render_failure != "" {
			realtime_send_error(rt, render_failure)
			return
		}
		prompt_text = prompt.text
		protected = make([][2]int, len(prompt.data), context.temp_allocator)
		for span, index in prompt.data {
			protected[index] = {span.start, span.end}
		}
	} else {
		for item in items_copy[rt.session_items:base_items] {
			append_item_messages(&messages, &audio_wavs, item)
		}
		suffix, render_failure := chat.render(
			.Lfm3, messages[:], nil,
			{bos = "", omit_think = true},
			context.temp_allocator,
		)
		if render_failure != "" {
			realtime_send_error(rt, render_failure)
			return
		}
		close_text := "<|im_end|>\n"
		prompt_text = strings.concatenate({close_text, suffix.text}, context.temp_allocator)
		protected = make([][2]int, len(suffix.data), context.temp_allocator)
		for span, index in suffix.data {
			protected[index] = {len(close_text) + span.start, len(close_text) + span.end}
		}
		start_pos = rt.session_pos
	}
	ids, encode_err := tokenizer.encode_protected(&session.tokenizer, prompt_text, protected)
	if encode_err != .None {
		realtime_send_error(rt, "cannot tokenize the conversation")
		return
	}
	defer delete(ids, context.allocator)
	if len(ids) == 0 {
		realtime_send_error(rt, "the conversation tokenizes to nothing")
		return
	}
	vision: Image_Prompt
	defer image_prompt_destroy(&vision)
	end_pos := start_pos + len(ids)
	if len(audio_wavs) > 0 {
		if failure := prepare_audio_prompt(&vision, session, ids, audio_wavs[:], .Raw); failure != "" {
			realtime_send_error(rt, failure)
			return
		}
		end_pos = start_pos + len(vision.input.tokens)
	}
	if end_pos + 2 >= session.ctx {
		realtime_send_error(rt, fmt.tprintf("the conversation needs %d positions but the context holds %d; raise --ctx", end_pos + 2, session.ctx))
		return
	}

	max_slots := min(realtime_next_mixed_slots(rt, requested_slots), session.ctx - end_pos - 2)
	if max_slots <= 0 {
		realtime_send_error(rt, "no context room for a response")
		return
	}

	sync.mutex_lock(&rt.id_mutex)
	rt.response_seq += 1
	response_num := rt.response_seq
	sync.mutex_unlock(&rt.id_mutex)
	response_id := fmt.aprintf("resp_%d", response_num, allocator = rt.allocator)
	defer delete(response_id, rt.allocator)
	item_id := fmt.aprintf("item_%d", response_num, allocator = rt.allocator)
	defer delete(item_id, rt.allocator)

	depth_local: mmproj.LFM3A_Depth
	depth: ^mmproj.LFM3A_Depth
	depth_owned := false
	defer if depth_owned {
		mmproj.lfm3a_depth_destroy(&depth_local)
	}
	speech_vk: ^model.LFM3A_Vk_Engine
	if is_vk {
		vk_gen, vk_depth, init_failure := session_speech_vk_ensure(session)
		if init_failure != "" {
			realtime_send_error(rt, init_failure)
			return
		}
		speech_vk = vk_gen
		depth = vk_depth
	} else {
		d, depth_err := mmproj.lfm3a_depth_load(&session.projector, heap)
		if depth_err != .None {
			realtime_send_error(rt, fmt.tprintf("cannot load the speech generator: %v", depth_err))
			return
		}
		depth_local = d
		depth_owned = true
		depth = &depth_local
	}
	sink := Realtime_Sink{
		rt            = rt,
		projector     = &session.projector,
		allocator     = rt.allocator,
		max_positions = (max_slots + 4) * mmproj.LFM3A_CODEC_FRAME_STACK,
		use_vk        = is_vk,
		vk_engine     = speech_vk,
		item_id       = item_id,
		response_id   = response_id,
	}
	defer if sink.stream_ready {
		mmproj.lfm3a_codec_stream_destroy(&sink.stream)
	}

	text_state := Realtime_Text_State{
		rt          = rt,
		tokenizer   = &session.tokenizer,
		tokens      = tokens,
		response_id = response_id,
		item_id     = item_id,
		started     = time.tick_now(),
	}
	text_state.transcript = strings.builder_make(context.temp_allocator)

	hidden := make([]f32, session.weights.cfg.embedding_length, context.temp_allocator)
	logits: []f32
	if fresh {
		session_reset(session)
	}
	g_pos := 0
	if is_cpu {
		cpu_engine.state.pos = start_pos
		if len(audio_wavs) > 0 {
			logits, ok = model.lfm3_forward_multimodal(
				&session.weights, &cpu_engine.state, &cpu_engine.scratch, &cpu_engine.pool,
				vision.input, true, hidden,
			)
			if !ok {
				rt.session_valid = false
				realtime_send_error(rt, "cannot prefill the audio conversation")
				return
			}
		} else {
			logits = model.lfm3_forward_batch(
				&session.weights, &cpu_engine.state, &cpu_engine.scratch, &cpu_engine.pool,
				ids, start_pos, true, nil, hidden,
			)
		}
		logits = model.lfm3_forward_token(
			&session.weights, &cpu_engine.state, &cpu_engine.scratch, &cpu_engine.pool,
			tokens.mixed_start, end_pos, true, nil, hidden,
		)
		g_pos = end_pos + 1
	} else {
		if len(audio_wavs) > 0 {
			prefill_logits, prefill_err := model.lfm3_vk_forward_multimodal(
				&vk_engine.exec, vision.input, start_pos, true, hidden,
			)
			if prefill_err != .None {
				rt.session_valid = false
				realtime_send_error(rt, "cannot prefill the audio conversation")
				return
			}
			_ = prefill_logits
		} else {
			ids_u32 := make([]u32, len(ids), context.temp_allocator)
			for token, index in ids {
				ids_u32[index] = u32(token)
			}
			prefill_logits, prefill_err := model.lfm3_vk_forward_multimodal(
				&vk_engine.exec, {tokens = ids_u32}, start_pos, true, hidden,
			)
			if prefill_err != .None {
				rt.session_valid = false
				realtime_send_error(rt, "cannot prefill the conversation")
				return
			}
			_ = prefill_logits
		}
		mixed_input := model.Multimodal_Input{tokens = []u32{u32(tokens.mixed_start)}}
		step_logits, step_err := model.lfm3_vk_forward_multimodal(
			&vk_engine.exec, mixed_input, end_pos, true, hidden,
		)
		if step_err != .None {
			rt.session_valid = false
			realtime_send_error(rt, "cannot start the mixed generation")
			return
		}
		logits = step_logits
		g_pos = end_pos + 1
	}

	machine, machine_ok := model.lfm3a_gen_machine_init(tokens, tokens.mixed_start, true, .Mixed)
	if !machine_ok {
		rt.session_valid = false
		realtime_send_error(rt, "cannot start the mixed generation state machine")
		return
	}
	g := model.LFM3A_Gen{
		backend      = is_vk ? .Vk : .Cpu,
		w            = &session.weights,
		state        = is_cpu ? &cpu_engine.state : nil,
		scratch      = is_cpu ? &cpu_engine.scratch : nil,
		pool         = is_cpu ? &cpu_engine.pool : &vk_engine.pool,
		vk           = is_vk ? &vk_engine.exec : nil,
		vk_gen       = speech_vk,
		pos          = g_pos,
		depth        = depth,
		sampling     = depth.sampling,
		sink         = realtime_sink_codes,
		sink_user    = &sink,
		on_text      = realtime_state_on_text,
		on_text_user = &text_state,
	}
	mmproj.mt19937_seed(&g.rng, u32(40 + response_num))
	io := model.lfm3a_gen_io(&g)
	result: model.LFM3A_Gen_Result
	result_ok := model.lfm3a_generate(&machine, io, hidden, logits, depth.n_cb, max_slots, &result, context.temp_allocator)
	defer model.lfm3a_gen_result_destroy(&result)
	if !result_ok || sink.failed {
		rt.session_valid = false
		realtime_send_error(rt, "the response generation did not finish")
		return
	}
	if !realtime_sink_finish_segment(&sink) {
		rt.session_valid = false
		realtime_send_error(rt, "cannot decode the generated speech")
		return
	}
	transcript := strings.to_string(text_state.transcript)
	sync.mutex_lock(&rt.mutex)
	concurrent_items := len(rt.items) != base_items
	if transcript != "" {
		append(&rt.items, Realtime_Item{
			role = strings.clone("assistant", rt.allocator),
			text = strings.clone(transcript, rt.allocator),
		})
	}
	sync.mutex_unlock(&rt.mutex)
	if concurrent_items {
		rt.session_valid = false
	} else {
		rt.session_pos = g.pos
		rt.session_items = base_items + (transcript != "" ? 1 : 0)
		rt.session_valid = true
		rt.session_serial = serial_now + 1
		if rt.session_instructions != instructions {
			delete(rt.session_instructions, rt.allocator)
			rt.session_instructions = strings.clone(instructions, rt.allocator)
		}
	}
	elapsed_ms := time.duration_seconds(time.tick_since(text_state.started)) * 1000
	builder := strings.builder_make(context.temp_allocator)
	fmt.sbprintf(&builder, `"response":{{"id":`)
	chat.json_write_string(&builder, response_id)
	strings.write_string(&builder, `,"object":"realtime.response","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"text","text":`)
	chat.json_write_string(&builder, transcript)
	strings.write_string(&builder, `}]}]}`)
	realtime_send_json(rt, "response.done", strings.to_string(builder))
	fmt.eprintfln(
		"ternshift: realtime response %s finished in %.0f ms, transcript %d bytes, %d items",
		response_id, elapsed_ms, len(transcript), base_items + (transcript != "" ? 1 : 0),
	)
}

@(private = "file")
realtime_set_string :: proc(dst: ^string, text: string, allocator: mem.Allocator) {
	if dst^ == text {
		return
	}
	delete(dst^, allocator)
	dst^ = strings.clone(text, allocator)
}

@(private = "file")
realtime_rate_value :: proc(value: chat.Value) -> (rate: int, ok: bool) {
	number, number_ok := chat.json_number_f64(value)
	if !number_ok || number < 8000 || number > 192000 {
		return 0, false
	}
	rate = int(number)
	if f64(rate) != number {
		return 0, false
	}
	return rate, true
}

@(private)
realtime_handle_session_update :: proc(rt: ^Realtime_Connection, root: chat.Value) -> string {
	sync.guard(&rt.mutex)
	target := root
	if nested, has_nested := chat.json_get(root, "session"); has_nested {
		target = nested
	}
	if _, is_object := target.(chat.Object); !is_object {
		return "`session` must be an object"
	}
	if instructions, has := chat.json_get_string(target, "instructions"); has {
		realtime_set_string(&rt.instructions, instructions, rt.allocator)
	} else if value, present := chat.json_get(target, "instructions"); present {
		if _, is_null := value.(chat.Null); !is_null {
			return "`instructions` must be a string"
		}
	}
	if audio, has_audio := chat.json_get(target, "audio"); has_audio {
		if _, is_object := audio.(chat.Object); !is_object {
			return "`audio` must be an object"
		}
		if input, has_input := chat.json_get(audio, "input"); has_input {
			format, has_format := chat.json_get(input, "format")
			if !has_format {
				format, has_format = chat.json_get(input, "rate")
				if has_format {
					rate, rate_ok := realtime_rate_value(format)
					if !rate_ok {
						return "`audio.input.format.rate` must be 8000 to 192000 Hz"
					}
					rt.input_rate = rate
				}
			} else if rate_value, has_rate := chat.json_get(format, "rate"); has_rate {
				rate, rate_ok := realtime_rate_value(rate_value)
				if !rate_ok {
					return "`audio.input.format.rate` must be 8000 to 192000 Hz"
				}
				rt.input_rate = rate
			}
		}
		if output, has_output := chat.json_get(audio, "output"); has_output {
			if voice, has_voice := chat.json_get_string(output, "voice"); has_voice && voice != "" {
				realtime_set_string(&rt.voice, voice, rt.allocator)
			}
			if language, has_language := chat.json_get_string(output, "language"); has_language && language != "" {
				realtime_set_string(&rt.language, language, rt.allocator)
			}
		}
	}
	if voice, has_voice := chat.json_get_string(target, "voice"); has_voice && voice != "" {
		realtime_set_string(&rt.voice, voice, rt.allocator)
	}
	if language, has_language := chat.json_get_string(target, "language"); has_language && language != "" {
		realtime_set_string(&rt.language, language, rt.allocator)
	}
	if max_value, has_max := chat.json_get(target, "max_output_tokens"); has_max {
		if _, is_null := max_value.(chat.Null); !is_null {
			number, number_ok := chat.json_number_f64(max_value)
			if !number_ok || number < 0 || number > 4096 {
				return "`max_output_tokens` must be a non-negative number"
			}
			rt.max_output_tokens = int(number)
		}
	}
	return ""
}

@(private)
realtime_commit_with_event :: proc(rt: ^Realtime_Connection) -> bool {
	item_count, failure := realtime_commit_pcm(rt)
	if failure != "" {
		realtime_send_error(rt, failure)
		return false
	}
	builder := strings.builder_make(context.temp_allocator)
	fmt.sbprintf(&builder, `"item_id":"item_%d","status":"committed"`, item_count)
	realtime_send_json(rt, "input_audio_buffer.committed", strings.to_string(builder))
	return true
}

@(private)
realtime_handle_item_create :: proc(rt: ^Realtime_Connection, root: chat.Value) -> string {
	item, has_item := chat.json_get(root, "item")
	if !has_item {
		return "`item` is required"
	}
	if _, is_object := item.(chat.Object); !is_object {
		return "`item` must be an object"
	}
	role := "user"
	if value, has_role := chat.json_get_string(item, "role"); has_role && value != "" {
		role = value
	}
	builder := strings.builder_make(context.temp_allocator)
	if content, has_content := chat.json_get(item, "content"); has_content {
		switch typed in content {
		case string:
			strings.write_string(&builder, typed)
		case chat.Array:
			for part in typed {
				if text, has_text := chat.json_get_string(part, "text"); has_text {
					strings.write_string(&builder, text)
				}
			}
		case chat.Object:
			if text, has_text := chat.json_get_string(typed, "text"); has_text {
				strings.write_string(&builder, text)
			}
		case chat.Null, bool, chat.Number:
			return "`item.content` must be a string or array of text parts"
		}
	} else if text, has_text := chat.json_get_string(item, "text"); has_text {
		strings.write_string(&builder, text)
	}
	text := strings.to_string(builder)
	if text == "" {
		return "`item.content` has no text"
	}
	sync.mutex_lock(&rt.mutex)
	if len(rt.items) >= REALTIME_MAX_ITEMS {
		sync.mutex_unlock(&rt.mutex)
		return "the conversation has too many items"
	}
	append(&rt.items, Realtime_Item{
		role = strings.clone(role, rt.allocator),
		text = strings.clone(text, rt.allocator),
	})
	created := strings.builder_make(context.temp_allocator)
	fmt.sbprintf(&created, `"item":{{"id":"item_%d","object":"realtime.item","type":"message","role":`, len(rt.items))
	chat.json_write_string(&created, role)
	strings.write_string(&created, `,"content":[{"type":"text","text":`)
	chat.json_write_string(&created, text)
	strings.write_string(&created, `}]}`)
	sync.mutex_unlock(&rt.mutex)
	realtime_send_json(rt, "conversation.item.created", strings.to_string(created))
	return ""
}

@(private)
realtime_requested_slots :: proc(rt: ^Realtime_Connection, root: chat.Value) -> (slots: int, failure: string) {
	slots = rt.max_output_tokens
	check :: proc(value: chat.Value) -> (int, bool) {
		number, ok := chat.json_number_f64(value)
		if !ok || number < 0 || number > 4096 {
			return 0, false
		}
		return int(number), true
	}
	if response, has_response := chat.json_get(root, "response"); has_response {
		if max_value, has_max := chat.json_get(response, "max_output_tokens"); has_max {
			if _, is_null := max_value.(chat.Null); !is_null {
				parsed, ok := check(max_value)
				if !ok {
					return 0, "`response.max_output_tokens` must be a non-negative number"
				}
				slots = parsed
			}
		}
	}
	if max_value, has_max := chat.json_get(root, "max_output_tokens"); has_max {
		if _, is_null := max_value.(chat.Null); !is_null {
			parsed, ok := check(max_value)
			if !ok {
				return 0, "`max_output_tokens` must be a non-negative number"
			}
			slots = parsed
		}
	}
	return slots, ""
}

@(private)
realtime_process_event :: proc(state: ^Serve_State, rt: ^Realtime_Connection, text: string) {
	root, parsed := chat.json_parse(text, context.temp_allocator)
	if !parsed {
		realtime_send_error(rt, fmt.tprintf("the event is not valid JSON (%d bytes)", len(text)))
		return
	}
	type_name, has_type := chat.json_get_string(root, "type")
	if !has_type {
		realtime_send_error(rt, "the event has no `type`")
		return
	}
	switch type_name {
	case "session.update":
		if failure := realtime_handle_session_update(rt, root); failure != "" {
			realtime_send_error(rt, failure)
			return
		}
		realtime_send_session(rt, "session.updated")
	case "input_audio_buffer.append":
		audio, has_audio := chat.json_get_string(root, "audio")
		if !has_audio {
			realtime_send_error(rt, "`audio` must be a base64 string")
			return
		}
		decoded, decode_err := base64.decode(audio, base64.DEC_TABLE, context.temp_allocator)
		if decode_err != nil {
			realtime_send_error(rt, "`audio` is not valid base64")
			return
		}
		sync.mutex_lock(&rt.mutex)
		if len(rt.pcm) + len(decoded) > REALTIME_MAX_AUDIO_BYTES {
			sync.mutex_unlock(&rt.mutex)
			realtime_send_error(rt, "the input audio buffer is too large")
			return
		}
		_, append_err := append(&rt.pcm, ..decoded)
		sync.mutex_unlock(&rt.mutex)
		if append_err != nil {
			realtime_send_error(rt, "out of memory")
		}
	case "input_audio_buffer.commit":
		_ = realtime_commit_with_event(rt)
	case "input_audio_buffer.clear":
		sync.mutex_lock(&rt.mutex)
		clear(&rt.pcm)
		sync.mutex_unlock(&rt.mutex)
		realtime_send_json(rt, "input_audio_buffer.cleared", `"status":"cleared"`)
	case "conversation.item.create":
		if failure := realtime_handle_item_create(rt, root); failure != "" {
			realtime_send_error(rt, failure)
		}
	case "response.create":
		slots, slots_failure := realtime_requested_slots(rt, root)
		if slots_failure != "" {
			realtime_send_error(rt, slots_failure)
			return
		}
		if len(rt.pcm) > 0 {
			_, failure := realtime_commit_pcm(rt)
			if failure != "" {
				realtime_send_error(rt, failure)
				return
			}
		}
		realtime_enqueue_response(rt, slots)
	case "response.cancel":
		realtime_send_json(rt, "response.done", `"response":{"object":"realtime.response","status":"cancelled","output":[]}`)
	case:
		realtime_send_error(rt, fmt.tprintf("unsupported event type %q", type_name))
	}
}

@(private)
realtime_enqueue_response :: proc(rt: ^Realtime_Connection, slots: int) {
	state := rt.state
	if state == nil {
		return
	}
	realtime_retain(rt)
	job := new(Serve_Job, runtime.heap_allocator())
	if arena_err := virtual.arena_init_growing(&job.arena); arena_err != nil {
		free(job, runtime.heap_allocator())
		realtime_release(rt)
		realtime_send_error(rt, "out of memory")
		return
	}
	job.kind = .Realtime
	job.allocator = virtual.arena_allocator(&job.arena)
	job.created = time.to_unix_seconds(time.now())
	job.model_name = state.config.model_name
	job.id = fmt.aprintf("rt-%x", rand.uint64(), allocator = job.allocator)
	job.realtime = rt
	job.max_tokens = slots
	sync.mutex_lock(&state.mutex)
	if state.stopping {
		sync.mutex_unlock(&state.mutex)
		serve_job_free(job)
		realtime_release(rt)
		realtime_send_error(rt, "the server is shutting down")
		return
	}
	append(&state.queue, job)
	sync.cond_signal(&state.cond)
	sync.mutex_unlock(&state.mutex)
}

@(private)
realtime_run_job :: proc(state: ^Serve_State, job: ^Serve_Job) {
	rt := job.realtime
	if rt != nil {
		realtime_generate_response(state, rt, job.max_tokens)
		state.session_serial += 1
		realtime_release(rt)
	}
	serve_job_free(job)
}

// serve_realtime_upgrade creates the realtime session for a GET /v1/realtime
// upgrade, sends the initial session event and starts the WebSocket. Response
// generation is queued as a separate job per response.create so an idle
// WebSocket never occupies the generation worker.
@(private)
serve_realtime_upgrade :: proc(state: ^Serve_State, request: ^http.Request, response: ^http.Response) {
	context.allocator = runtime.heap_allocator()
	rt := new(Realtime_Connection, runtime.heap_allocator())
	rt.allocator = runtime.heap_allocator()
	rt.state = state
	rt.refs = 1
	rt.session_id = strings.clone("sess_0", rt.allocator)
	rt.instructions = strings.clone(REALTIME_DEFAULT_INSTRUCTIONS, rt.allocator)
	rt.voice = strings.clone("female", rt.allocator)
	rt.language = strings.clone("en", rt.allocator)
	rt.input_rate = REALTIME_DEFAULT_RATE
	rt.pcm = make([dynamic]u8, rt.allocator)
	rt.items = make([dynamic]Realtime_Item, 0, 8, rt.allocator)
	ws := http.websocket_upgrade(
		request, response,
		{
			user_data  = rt,
			on_message = realtime_on_message,
			on_close   = realtime_on_close,
		},
		runtime.heap_allocator(),
	)
	if ws == nil {
		realtime_release(rt)
		return
	}
	http.websocket_retain(ws)
	rt.ws = ws
	realtime_send_session(rt, "session.created")
}
