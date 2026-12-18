package main

import "core:slice"
import "core:strings"
import "core:testing"
import modeldir "./modeldir"
import tokenizer "./tokenizer"

// LFM3_AUDIO_JFK_TRANSCRIPT is llama.cpp 2d69dd657e5e's greedy (--temp 0) CPU
// answer for testdata/audio/jfk.wav under the same ASR prompt.
@(private = "file")
LFM3_AUDIO_JFK_TRANSCRIPT :: "And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country."

@(test)
lfm3_audio_transcribes_jfk :: proc(t: ^testing.T) {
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
	text := "<|startoftext|><|im_start|>system\nPerform ASR.<|im_end|>\n<|im_start|>user\n<|audio|><|im_end|>\n<|im_start|>assistant\n"
	ids, encode_err := tokenizer.encode(&session.tokenizer, text, true)
	if !testing.expect_value(t, encode_err, .None) {
		return
	}
	defer delete(ids)
	prompt: Image_Prompt
	defer image_prompt_destroy(&prompt)
	paths := []string{"testdata/audio/jfk.wav"}
	if failure := prepare_audio_prompt(&prompt, session, ids, paths); !testing.expect_value(t, failure, "") {
		return
	}
	testing.expect_value(t, prompt.image_tokens, 138)
	logits, ok := session_forward_multimodal(session, prompt.input)
	if !testing.expect(t, ok) {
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
	got, decode_err := tokenizer.decode(&session.tokenizer, out[:])
	testing.expect_value(t, decode_err, tokenizer.Tokenize_Error.None)
	defer delete(got)
	testing.expect_value(t, strings.trim_space(got), LFM3_AUDIO_JFK_TRANSCRIPT)
}
