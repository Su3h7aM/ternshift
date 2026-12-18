package model

import "core:testing"
import mmproj "../mmproj"

@(private = "file")
TOKS :: LFM3A_Gen_Tokens{audio_start = 10, mixed_start = 11, text_end = 12, im_end = 13}

// Stub_Gen scripts the LLM and depthformer: text slots take `text` in order,
// audio slots end with EOS at frame `eos_at` (counting every frame call).
@(private = "file")
Stub_Gen :: struct {
	text:      []i32,
	text_i:    int,
	eos_at:    int,
	frame_i:   int,
	// One letter per fed slot: 't' text token, 'a' audio row; 'f' flush.
	trace:     [dynamic]u8,
	logits:    [16]f32,
	saw_ban:   bool,
}

@(private = "file")
stub_io :: proc(s: ^Stub_Gen) -> LFM3A_Gen_IO {
	forward :: proc(user: rawptr, token: i32, row: []f32, hidden: []f32, compute_logits: bool) -> ([]f32, bool) {
		s := (^Stub_Gen)(user)
		append(&s.trace, row == nil ? 't' : 'a')
		hidden[0] += 1
		return s.logits[:], true
	}
	frame :: proc(user: rawptr, hidden: []f32, hist: []i32, codes: []i32, feedback: []f32, continuing: bool) -> (bool, bool) {
		s := (^Stub_Gen)(user)
		eos := s.frame_i == s.eos_at
		s.frame_i += 1
		for &c, i in codes {
			c = eos ? 2016 : i32(s.frame_i*100 + i)
		}
		return eos, true
	}
	sample_text :: proc(user: rawptr, logits: []f32) -> i32 {
		s := (^Stub_Gen)(user)
		if logits[TOKS.audio_start] < -1e30 && logits[TOKS.mixed_start] < -1e30 {
			s.saw_ban = true
		}
		tok := s.text[s.text_i]
		s.text_i += 1
		return tok
	}
	codes :: proc(user: rawptr, codes: []i32, flush: bool) -> bool {
		s := (^Stub_Gen)(user)
		if flush {
			append(&s.trace, 'f')
		}
		return true
	}
	return {user = s, forward = forward, frame = frame, sample_text = sample_text, codes = codes}
}

@(test)
lfm3a_gen_tts_stops_on_eos_frame :: proc(t: ^testing.T) {
	m, ok := lfm3a_gen_machine_init(TOKS, TOKS.audio_start, false)
	testing.expect(t, ok)
	testing.expect(t, !lfm3a_gen_next_is_text(&m))
	s: Stub_Gen
	s.eos_at = 3
	defer delete(s.trace)
	hidden: [4]f32
	r: LFM3A_Gen_Result
	defer lfm3a_gen_result_destroy(&r)
	testing.expect(t, lfm3a_generate(&m, stub_io(&s), hidden[:], s.logits[:], 12, 100, &r))
	testing.expect(t, r.stopped)
	testing.expect_value(t, r.frames, 3)
	testing.expect_value(t, len(r.codes), 36)
	testing.expect_value(t, r.codes[12], 200)
	testing.expect_value(t, string(s.trace[:]), "aaa")
	testing.expect_value(t, len(r.text), 0)

	// The slot limit ends a run that never sees EOS.
	m2, _ := lfm3a_gen_machine_init(TOKS, TOKS.audio_start, false)
	s2: Stub_Gen
	s2.eos_at = -1
	defer delete(s2.trace)
	r2: LFM3A_Gen_Result
	defer lfm3a_gen_result_destroy(&r2)
	testing.expect(t, lfm3a_generate(&m2, stub_io(&s2), hidden[:], s2.logits[:], 12, 5, &r2))
	testing.expect(t, !r2.stopped)
	testing.expect_value(t, r2.frames, 5)
}

@(test)
lfm3a_gen_fresh_prompt_must_open_audio :: proc(t: ^testing.T) {
	_, ok := lfm3a_gen_machine_init(TOKS, TOKS.mixed_start, false)
	testing.expect(t, !ok)
	_, ok = lfm3a_gen_machine_init(TOKS, 5, false)
	testing.expect(t, !ok)
	m: LFM3A_Gen_Machine
	m, ok = lfm3a_gen_machine_init(TOKS, TOKS.mixed_start, true)
	testing.expect(t, ok)
	testing.expect_value(t, m.mode, LFM3A_Gen_Mode.Mixed)
	tok, has := lfm3a_gen_mode_token(TOKS, .Mixed)
	testing.expect(t, has && tok == TOKS.mixed_start)
	_, has = lfm3a_gen_mode_token(TOKS, .Text)
	testing.expect(t, !has)
}

// Mixed: 6 text, 12 audio, then text until <|text_end|> (fed, not counted),
// audio to the EOS frame, flush, back to text until <|im_end|>.
@(test)
lfm3a_gen_mixed_blocks_flip_at_6_and_12 :: proc(t: ^testing.T) {
	m, ok := lfm3a_gen_machine_init(TOKS, TOKS.mixed_start, true, .Mixed)
	testing.expect(t, ok)
	text := []i32{1, 2, 3, 4, 5, 6, 7, 8, TOKS.text_end, 9, TOKS.im_end}
	s := Stub_Gen{text = text, eos_at = 15}
	defer delete(s.trace)
	hidden: [4]f32
	r: LFM3A_Gen_Result
	defer lfm3a_gen_result_destroy(&r)
	testing.expect(t, lfm3a_generate(&m, stub_io(&s), hidden[:], s.logits[:], 12, 200, &r))
	testing.expect(t, r.stopped)
	want := "tttttt" + "aaaaaaaaaaaa" + "ttt" + "aaa" + "fa" + "t"
	testing.expect_value(t, string(s.trace[:]), want)
	testing.expect_value(t, r.frames, 15)
	testing.expect_value(t, len(r.text), 10)
	testing.expect_value(t, m.mode, LFM3A_Gen_Mode.Text)
	testing.expect(t, !s.saw_ban)
}

// A text-only continued response bans the switching tokens; a text mode that
// samples <|audio_start|> switches to audio.
@(test)
lfm3a_gen_text_mode_switches_and_bans :: proc(t: ^testing.T) {
	m, ok := lfm3a_gen_machine_init(TOKS, 5, true, .Text)
	testing.expect(t, ok)
	s := Stub_Gen{text = []i32{1, TOKS.text_end}}
	defer delete(s.trace)
	hidden: [4]f32
	r: LFM3A_Gen_Result
	defer lfm3a_gen_result_destroy(&r)
	testing.expect(t, lfm3a_generate(&m, stub_io(&s), hidden[:], s.logits[:], 12, 20, &r))
	testing.expect(t, s.saw_ban)
	testing.expect_value(t, string(s.trace[:]), "t")

	m2, _ := lfm3a_gen_machine_init(TOKS, 5, true, .Auto)
	s2 := Stub_Gen{text = []i32{TOKS.audio_start, 1}, eos_at = 2}
	defer delete(s2.trace)
	r2: LFM3A_Gen_Result
	defer lfm3a_gen_result_destroy(&r2)
	testing.expect(t, lfm3a_generate(&m2, stub_io(&s2), hidden[:], s2.logits[:], 12, 5, &r2))
	// audio_start fed as text, 2 frames, EOS row fed after the flush, then text.
	testing.expect_value(t, string(s2.trace[:]), "taafat")
}

// The codec sink buffers one segment's frames and decodes them on finish or
// flush. With no projector the decode reports the codec error instead of
// silently dropping audio.
@(test)
lfm3a_gen_codec_sink_buffers_and_decodes :: proc(t: ^testing.T) {
	s: LFM3A_Codec_Sink
	lfm3a_codec_sink_init(&s, nil, context.temp_allocator)
	defer lfm3a_codec_sink_destroy(&s)
	frame: [12]i32
	for &code, i in frame {
		code = i32(i + 1)
	}
	testing.expect(t, lfm3a_codec_sink_handle(&s, frame[:], false))
	testing.expect_value(t, len(s.codes), 12)
	testing.expect(t, lfm3a_codec_sink_handle(&s, frame[:], false))
	testing.expect_value(t, len(s.codes), 24)
	testing.expect(t, !lfm3a_codec_sink_finish(&s))
	testing.expect(t, s.failed)
	testing.expect_value(t, s.err, mmproj.Error.Unsupported_Encoder)
	testing.expect(t, !lfm3a_codec_sink_handle(&s, nil, true))
}
