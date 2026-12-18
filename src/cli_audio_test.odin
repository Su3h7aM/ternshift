package main

import "core:fmt"
import "core:os"
import "core:slice"
import "core:strings"
import "core:testing"
import mmproj "./mmproj"
import modeldir "./modeldir"
import tokenizer "./tokenizer"

// LFM3_AUDIO_JFK_TRANSCRIPT is llama.cpp 2d69dd657e5e's greedy (--temp 0) CPU
// answer for testdata/audio/jfk.wav under the same ASR prompt.
@(private = "file")
LFM3_AUDIO_JFK_TRANSCRIPT :: "And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country."

@(private = "file")
lfm3_audio_transcribes_jfk_with :: proc(t: ^testing.T, device: Device) -> bool {
	path := modeldir.lfm3_audio_path()
	mmproj_path := modeldir.lfm3_audio_mmproj_path()
	if path == "" || mmproj_path == "" {
		return true
	}
	session, opened := open_session(path, 512, 8, device, .Performance, false, options = {mmproj_path = mmproj_path})
	if !opened {
		if device == .Vk {
			fmt.println("SKIPPED: Vulkan audio encoder: no usable Vulkan compute device")
			return true
		}
		return false
	}
	defer destroy_session(session)
	text := "<|startoftext|><|im_start|>system\nPerform ASR.<|im_end|>\n<|im_start|>user\n<|audio|><|im_end|>\n<|im_start|>assistant\n"
	ids, encode_err := tokenizer.encode(&session.tokenizer, text, true)
	if !testing.expect_value(t, encode_err, .None) {
		return false
	}
	defer delete(ids)
	prompt: Image_Prompt
	defer image_prompt_destroy(&prompt)
	paths := []string{"testdata/audio/jfk.wav"}
	if failure := prepare_audio_prompt(&prompt, session, ids, paths); !testing.expect_value(t, failure, "") {
		return false
	}
	testing.expect_value(t, prompt.image_tokens, 138)
	logits, ok := session_forward_multimodal(session, prompt.input)
	if !testing.expect(t, ok) {
		return false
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
	return true
}

@(test)
lfm3_audio_transcribes_jfk :: proc(t: ^testing.T) {
	lfm3_audio_transcribes_jfk_with(t, .Cpu)
}

@(test)
lfm3_audio_transcribes_jfk_vk :: proc(t: ^testing.T) {
	lfm3_audio_transcribes_jfk_with(t, .Vk)
}


@(private = "file")
lfm3_audio_transcribe_with_session :: proc(
	t: ^testing.T, session: ^Session, asr_ids: []i32, wav_raw: []u8,
) -> (transcript: string, ok: bool) {
	prompt: Image_Prompt
	defer image_prompt_destroy(&prompt)
	paths := []string{string(wav_raw)}
	if failure := prepare_audio_prompt(&prompt, session, asr_ids, paths, .Raw); !testing.expect_value(t, failure, "") {
		return "", false
	}
	logits, forward_ok := session_forward_multimodal(session, prompt.input)
	if !testing.expect(t, forward_ok) {
		return "", false
	}
	im_end := session.tokenizer.special_ids["<|im_end|>"]
	out: [dynamic]i32
	defer delete(out)
	position := len(prompt.input.tokens)
	for _ in 0..<64 {
		next := i32(slice.max_index(logits))
		if next == im_end || next == session.tokenizer.config.eos_id {
			break
		}
		append(&out, next)
		logits = session_forward_token(session, next, position)
		position += 1
	}
	decoded, decode_err := tokenizer.decode(&session.tokenizer, out[:])
	if !testing.expect_value(t, decode_err, tokenizer.Tokenize_Error.None) {
		return "", false
	}
	result := strings.trim_space(decoded)
	defer delete(decoded)
	return strings.clone(result, context.allocator), true
}

@(test)
lfm3_audio_transcribes_45s_chunked_vk_matches_cpu :: proc(t: ^testing.T) {
	path := modeldir.lfm3_audio_path()
	mmproj_path := modeldir.lfm3_audio_mmproj_path()
	if path == "" || mmproj_path == "" {
		return
	}
	wav, read_err := os.read_entire_file_from_path("testdata/audio/jfk.wav", context.allocator)
	if !testing.expect_value(t, read_err, nil) {
		return
	}
	defer delete(wav)
	pcm, wav_err := mmproj.decode_wav(wav)
	if !testing.expect_value(t, wav_err, mmproj.Audio_Error.None) {
		return
	}
	defer mmproj.pcm_destroy(&pcm)
	long := make([dynamic]f32, context.allocator)
	defer delete(long)
	for _ in 0..<4 {
		append(&long, ..pcm.samples)
	}
	raw, wav_encode_err := mmproj.encode_wav_pcm16(long[:], 16000, context.allocator)
	if !testing.expect_value(t, wav_encode_err, mmproj.Audio_Error.None) {
		return
	}
	defer delete(raw)

	CTX :: 1024
	text := "<|startoftext|><|im_start|>system\nPerform ASR.<|im_end|>\n<|im_start|>user\n<|audio|><|im_end|>\n<|im_start|>assistant\n"
	cpu_session, cpu_opened := open_session(path, CTX, 8, .Cpu, .Performance, false, options = {mmproj_path = mmproj_path})
	if !testing.expect(t, cpu_opened) {
		return
	}
	defer destroy_session(cpu_session)
	ids, tokenize_err := tokenizer.encode(&cpu_session.tokenizer, text, true)
	if !testing.expect_value(t, tokenize_err, tokenizer.Tokenize_Error.None) {
		return
	}
	defer delete(ids)
	cpu_transcript, cpu_ok := lfm3_audio_transcribe_with_session(t, cpu_session, ids, raw)
	if !testing.expect(t, cpu_ok) {
		return
	}
	defer delete(cpu_transcript)

	vk_session, vk_opened := open_session(path, CTX, 8, .Vk, .Performance, false, options = {mmproj_path = mmproj_path})
	if !vk_opened {
		fmt.println("SKIPPED: Vulkan audio encoder: no usable Vulkan compute device")
		return
	}
	defer destroy_session(vk_session)
	vk_transcript, vk_ok := lfm3_audio_transcribe_with_session(t, vk_session, ids, raw)
	if !testing.expect(t, vk_ok) {
		return
	}
	defer delete(vk_transcript)
	fmt.printfln("45s chunked ASR CPU %q VK %q", cpu_transcript, vk_transcript)
	testing.expect_value(t, vk_transcript, cpu_transcript)
}
