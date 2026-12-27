package chat

import "core:testing"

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
