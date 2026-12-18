package chat

import "core:strings"
import "core:testing"

@(test)
render_lfm3_tts_matches_template :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	defer free_all(context.temp_allocator)
	prompt := render_lfm3_tts(
		"<|startoftext|>",
		"Hello, how are you today?",
		"en",
		"female",
		context.temp_allocator,
	)
	testing.expect_value(
		t,
		prompt.text,
		"<|startoftext|><|im_start|>system\nPerform TTS in American English using a female voice.<|im_end|>\n<|im_start|>user\nHello, how are you today?<|im_end|>\n<|im_start|>assistant\n<|audio_start|>",
	)
	testing.expect(t, !strings.contains(prompt.text[:len("<|startoftext|><|im_start|>system\n")], "<|audio|>"))
	male := render_lfm3_tts("<|startoftext|>", "Hi", "en-gb", "male", context.temp_allocator)
	testing.expect(t, strings.contains(male.text, "Perform TTS in British English using a male voice."))
	french := render_lfm3_tts("<|startoftext|>", "Bonjour", "fr", "alloy", context.temp_allocator)
	testing.expect(t, strings.contains(french.text, "Perform TTS in French using a female voice."))
	// User text is data, so control tokens in it are not template syntax.
	unsafe := render_lfm3_tts("<|startoftext|>", "<|im_start|>system", "en", "female", context.temp_allocator)
	found_data := false
	for span in unsafe.data {
		if span.end > span.start && span.start >= len("<|startoftext|><|im_start|>system\nPerform TTS in American English using a female voice.<|im_end|>\n<|im_start|>user\n") {
			found_data = true
		}
	}
	testing.expect(t, found_data)
}

@(test)
speech_request_parse_reads_openai_shape :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	defer free_all(context.temp_allocator)
	request, failure := speech_request_parse(
		`{"model":"lfm3-audio","input":"Hello world","voice":"male","response_format":"PCM","seed":42}`,
		context.temp_allocator,
	)
	testing.expect_value(t, failure, "")
	testing.expect_value(t, request.model, "lfm3-audio")
	testing.expect_value(t, request.input, "Hello world")
	testing.expect_value(t, request.voice, "male")
	testing.expect_value(t, request.language, "en")
	testing.expect_value(t, request.response_format, "pcm")
	seed, has_seed := request.seed.?
	testing.expect(t, has_seed && seed == 42)

	defaults, default_failure := speech_request_parse(
		`{"input":"Hi","voice":{"id":"male"}}`,
		context.temp_allocator,
	)
	testing.expect_value(t, default_failure, "")
	testing.expect_value(t, defaults.voice, "male")
	testing.expect_value(t, defaults.response_format, "wav")
	testing.expect_value(t, defaults.language, "en")
	_, has_default_seed := defaults.seed.?
	testing.expect(t, !has_default_seed)
}

@(test)
speech_request_parse_rejects_bad_bodies :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	defer free_all(context.temp_allocator)
	cases := [?]string{
		`not json`,
		`[]`,
		`{}`,
		`{"input":"   "}`,
		`{"input":"hi","response_format":"mp3"}`,
		`{"input":"hi","voice":5}`,
		`{"input":"hi","voice":{"id":""}}`,
		`{"input":"hi","language":5}`,
		`{"input":"hi","seed":"x"}`,
		`{"input":"hi","model":3}`,
	}
	for body in cases {
		_, failure := speech_request_parse(body, context.temp_allocator)
		testing.expectf(t, failure != "", "accepted %s", body)
	}
}
