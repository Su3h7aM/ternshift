package chat

import "core:fmt"
import "core:strings"

// Speech_Request is a validated POST /v1/audio/speech body (OpenAI shape:
// model, input, voice, response_format) plus the optional language and seed
// this engine accepts. Strings are allocated with the parser's allocator.
Speech_Request :: struct {
	model:           string,
	input:           string,
	voice:           string,
	language:        string,
	response_format: string,
	seed:            Maybe(u64),
}

// MAX_SPEECH_INPUT_BYTES bounds the TTS input text.
MAX_SPEECH_INPUT_BYTES :: 64 * 1024

// speech_request_parse reads an OpenAI `/v1/audio/speech` body.
speech_request_parse :: proc(body: string, allocator := context.allocator) -> (request: Speech_Request, failure: string) {
	context.allocator = allocator
	root, ok := json_parse(body)
	if !ok {
		return {}, "the request body is not valid JSON"
	}
	if _, is_object := root.(Object); !is_object {
		return {}, "the request body must be a JSON object"
	}
	if model, has_model := json_get_string(root, "model"); has_model {
		request.model = model
	} else if _, present := json_get(root, "model"); present {
		return {}, "`model` must be a string"
	}
	input, has_input := json_get_string(root, "input")
	if !has_input || strings.trim_space(input) == "" {
		return {}, "`input` must be a non-empty string"
	}
	if len(input) > MAX_SPEECH_INPUT_BYTES {
		return {}, fmt.aprintf("`input` is larger than %d bytes", MAX_SPEECH_INPUT_BYTES)
	}
	request.input = input
	request.voice = "female"
	if voice_value, has_voice := json_get(root, "voice"); has_voice {
		switch voice in voice_value {
		case string:
			if voice != "" {
				request.voice = voice
			}
		case Object:
			id, has_id := json_get_string(voice, "id")
			if !has_id || id == "" {
				return {}, "`voice.id` must be a non-empty string"
			}
			request.voice = id
		case nil, Null, bool, Number, Array:
			return {}, "`voice` must be a string or an object with `id`"
		}
	}
	request.language = "en"
	if language, has_language := json_get_string(root, "language"); has_language {
		if language != "" {
			request.language = language
		}
	} else if language_value, present := json_get(root, "language"); present && !json_is_null(language_value) {
		return {}, "`language` must be a string"
	}
	request.response_format = "wav"
	if format, has_format := json_get_string(root, "response_format"); has_format {
		lower := strings.to_lower(format, context.temp_allocator)
		if lower != "wav" && lower != "pcm" {
			return {}, "`response_format` must be wav or pcm"
		}
		request.response_format = lower
	} else if format_value, present := json_get(root, "response_format"); present && !json_is_null(format_value) {
		return {}, "`response_format` must be a string"
	}
	if seed_value, has_seed := json_get(root, "seed"); has_seed && !json_is_null(seed_value) {
		number, is_number := json_number_f64(seed_value)
		if !is_number {
			return {}, "`seed` must be a number"
		}
		request.seed = u64(i64(number))
	}
	return request, ""
}
