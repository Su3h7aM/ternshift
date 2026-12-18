package main

import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"
import "core:testing"
import mmproj "./mmproj"
import model "./model"
import modeldir "./modeldir"
import tokenizer "./tokenizer"

// LFM3_AUDIO_TTS_PROMPT is the "tts" chat template rendered for American
// English, female voice.
@(private = "file")
LFM3_AUDIO_TTS_PROMPT :: "<|startoftext|><|im_start|>system\nPerform TTS in American English using a female voice.<|im_end|>\n<|im_start|>user\nHello, how are you today?<|im_end|>\n<|im_start|>assistant\n<|audio_start|>"

// LFM3_AUDIO_TTS_GREEDY_CODES are the first 8 frames llama.cpp 2d69dd657e5e
// (`llama-tts --temp 0 --seed 42`, CPU, same prompt) samples, frame-major, 12
// codes per frame.
@(private = "file")
LFM3_AUDIO_TTS_GREEDY_CODES := [?]i32{
	591, 603, 1632, 689, 1200, 399, 98, 1621, 1080, 1044, 1460, 1753,
	476, 213, 592, 1023, 539, 1246, 1929, 1569, 691, 395, 527, 885,
	1145, 1171, 465, 1012, 470, 446, 1232, 299, 1478, 1190, 1735, 925,
	1411, 1841, 798, 405, 404, 1162, 1846, 264, 625, 79, 419, 796,
	116, 1170, 412, 55, 980, 739, 1774, 1488, 142, 63, 470, 116,
	1469, 1264, 460, 798, 13, 1138, 1951, 1144, 1189, 753, 1894, 292,
	880, 1288, 1132, 742, 1726, 1489, 155, 1136, 1456, 1416, 1947, 1286,
	1267, 952, 260, 1251, 1117, 458, 1825, 1258, 1753, 1792, 866, 1396,
}

@(test)
lfm3_audio_tts_greedy_codes_match_llama_cpp :: proc(t: ^testing.T) {
	path := modeldir.lfm3_audio_path()
	mmproj_path := modeldir.lfm3_audio_mmproj_path()
	if path == "" || mmproj_path == "" {
		return
	}
	session, opened := open_session(path, 512, 8, .Cpu, .Performance, false, options = {mmproj_path = mmproj_path})
	if !testing.expect(t, opened) {
		return
	}
	defer destroy_session(session)
	engine, is_cpu := session.engine.(^Lfm3_Cpu_Engine)
	if !testing.expect(t, is_cpu) {
		return
	}
	depth, derr := mmproj.lfm3a_depth_load(&session.projector)
	if !testing.expect_value(t, derr, mmproj.Error.None) {
		return
	}
	defer mmproj.lfm3a_depth_destroy(&depth)
	ids, encode_err := tokenizer.encode(&session.tokenizer, LFM3_AUDIO_TTS_PROMPT, true)
	if !testing.expect_value(t, encode_err, .None) {
		return
	}
	defer delete(ids)
	sp := session.tokenizer.special_ids
	toks := model.LFM3A_Gen_Tokens{
		audio_start = sp["<|audio_start|>"],
		mixed_start = sp["<|mixed_start|>"],
		text_end = sp["<|text_end|>"],
		im_end = sp["<|im_end|>"],
	}
	testing.expect_value(t, toks.audio_start, 125012)
	sampling := depth.sampling
	sampling.temp = 0
	g := model.LFM3A_Cpu_Gen{
		w = &session.weights,
		state = &engine.state,
		scratch = &engine.scratch,
		pool = &engine.pool,
		depth = &depth,
		sampling = sampling,
	}
	FRAMES :: 8
	result, ok := model.lfm3a_cpu_speak(&g, toks, ids, 42, FRAMES)
	if !testing.expect(t, ok) {
		return
	}
	defer model.lfm3a_gen_result_destroy(&result)
	// Greedy codes sit on near-ties, and the feedback loop amplifies them. At
	// the first divergence (frame 3, codebook 5 under 348eaa6) llama.cpp's
	// top-2 margin is 15.0240 vs 15.0135 (rel 7e-4). The prompt hidden state
	// differs from llama.cpp's by rel L2 0.0375, and llama.cpp's own default
	// vs `-fa off -ctk f32 -ctv f32` differs by the same 0.0375. Changing only
	// the summation order (98387c9) moves frame 2. So only frames 0-1 are held
	// exact here and the rest to >= 1/2 agreement (50 of 96 measured).
	// mmproj.test_lfm3a_depth_matches_llama_cpp_on_its_hidden checks the
	// depthformer alone, exactly.
	golden := LFM3_AUDIO_TTS_GREEDY_CODES
	if !testing.expect_value(t, len(result.codes), len(golden)) {
		return
	}
	EXACT :: 2*12
	same := 0
	for c, i in golden {
		if i < EXACT {
			testing.expectf(t, result.codes[i] == c, "code %d: %d, llama.cpp %d", i, result.codes[i], c)
		}
		if result.codes[i] == c {
			same += 1
		}
	}
	testing.expectf(t, same*2 >= len(golden), "only %d of %d codes match llama.cpp", same, len(golden))
}

@(private = "file")
roundtrip_rms :: proc(samples: []f32) -> f64 {
	sum2: f64
	for sample in samples {
		v := f64(sample)
		sum2 += v*v
	}
	return math.sqrt(sum2 / f64(max(len(samples), 1)))
}

@(private = "file")
word_in :: proc(words: []string, want: string) -> bool {
	for word in words {
		if word == want {
			return true
		}
	}
	return false
}

@(private = "file")
roundtrip_words :: proc(text: string) -> []string {
	lower := strings.to_lower(text, context.temp_allocator)
	cleaned := make([dynamic]u8, context.temp_allocator)
	for i in 0..<len(lower) {
		c := lower[i]
		if (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') {
			append(&cleaned, c)
		} else {
			append(&cleaned, ' ')
		}
	}
	fields := strings.fields(string(cleaned[:]), context.temp_allocator)
	return fields
}

// TTS short text produces a non-empty 24 kHz WAV with sane RMS, and our own
// ASR transcribes the synthesized speech back to the expected words.
@(test)
lfm3_audio_tts_wav_and_asr_roundtrip :: proc(t: ^testing.T) {
	path := modeldir.lfm3_audio_path()
	mmproj_path := modeldir.lfm3_audio_mmproj_path()
	if path == "" || mmproj_path == "" {
		return
	}
	session, opened := open_session(path, 512, 8, .Cpu, .Performance, false, options = {mmproj_path = mmproj_path})
	if !testing.expect(t, opened) {
		return
	}
	defer destroy_session(session)
	testing.expect(t, session_has_speech(session))

	ids, encode_err := tokenizer.encode(&session.tokenizer, LFM3_AUDIO_TTS_PROMPT, true)
	if !testing.expect_value(t, encode_err, .None) {
		return
	}
	defer delete(ids)
	result, failure := speak_run(session, ids, false, .Auto, 42, 128)
	if !testing.expect_value(t, failure, "") {
		return
	}
	defer speak_result_destroy(&result)
	testing.expect(t, result.frames > 0)
	testing.expect_value(t, result.sample_rate, 24000)
	testing.expect(t, result.stopped)
	testing.expect_value(t, len(result.samples), result.frames*1920)
	rms := roundtrip_rms(result.samples)
	testing.expectf(t, rms > 0.005 && rms < 1.0, "speech RMS %v is not sane", rms)

	wav, wav_err := mmproj.encode_wav_pcm16(result.samples, result.sample_rate)
	if !testing.expect_value(t, wav_err, mmproj.Audio_Error.None) {
		return
	}
	defer delete(wav)
	decoded, decode_err := mmproj.decode_wav(wav)
	if !testing.expect_value(t, decode_err, mmproj.Audio_Error.None) {
		return
	}
	defer mmproj.pcm_destroy(&decoded)
	testing.expect_value(t, decoded.sample_rate, 24000)
	testing.expect_value(t, len(decoded.samples), len(result.samples))

	// ASR roundtrip: our synthesized WAV through the LFM3-Audio encoder and
	// greedy decode.
	asr_text := "<|startoftext|><|im_start|>system\nPerform ASR.<|im_end|>\n<|im_start|>user\n<|audio|><|im_end|>\n<|im_start|>assistant\n"
	asr_ids, asr_err := tokenizer.encode(&session.tokenizer, asr_text, true)
	if !testing.expect_value(t, asr_err, .None) {
		return
	}
	defer delete(asr_ids)
	prompt: Image_Prompt
	defer image_prompt_destroy(&prompt)
	paths := []string{string(wav)}
	if msg := prepare_audio_prompt(&prompt, session, asr_ids, paths, .Raw); !testing.expect_value(t, msg, "") {
		return
	}
	session_reset(session)
	logits, forward_ok := session_forward_multimodal(session, prompt.input)
	if !testing.expect(t, forward_ok) {
		return
	}
	im_end := session.tokenizer.special_ids["<|im_end|>"]
	out: [dynamic]i32
	defer delete(out)
	position := len(prompt.input.tokens)
	for _ in 0..<48 {
		next := i32(slice.max_index(logits))
		if next == im_end || next == session.tokenizer.config.eos_id {
			break
		}
		append(&out, next)
		logits = session_forward_token(session, next, position)
		position += 1
	}
	transcript, text_err := tokenizer.decode(&session.tokenizer, out[:])
	if !testing.expect_value(t, text_err, tokenizer.Tokenize_Error.None) {
		return
	}
	defer delete(transcript)
	fmt.printfln("TTS->ASR transcript: %s (rms %.4f, %d frames)", strings.trim_space(transcript), rms, result.frames)
	words := roundtrip_words(transcript)
	matched := 0
	for want in ([]string{"hello", "how", "are", "you", "today"}) {
		if word_in(words, want) {
			matched += 1
		}
	}
	testing.expectf(t, matched >= 4, "ASR roundtrip matched %d of 5 expected words in %q", matched, transcript)
}
