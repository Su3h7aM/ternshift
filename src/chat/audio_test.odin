#+test
package chat

import "core:strings"
import "core:testing"

AUDIO_BODY :: `{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":[{"type":"text","text":"What is this? "},{"type":"input_audio","input_audio":{"data":"UklGRg==","format":"WAV"}},{"type":"text","text":"!"}]}]}`

@(test)
input_audio_parts_parse_into_audio_parts :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	request, failure := request_parse(AUDIO_BODY, true)
	testing.expect_value(t, failure, "")
	parts := request.messages[1].parts
	testing.expect_value(t, len(parts), 3)
	testing.expect_value(t, parts[1].kind, Content_Part_Kind.Audio_Data)
	testing.expect_value(t, parts[1].audio_data, "UklGRg==")
	testing.expect_value(t, parts[1].audio_format, "wav")
	testing.expect_value(t, request.messages[1].text, "What is this? !")
}

@(test)
input_audio_rejects_bad_parts :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	cases := [?]struct {
		part, want: string,
	} {
		{`{"type":"input_audio","input_audio":{"data":"UklGRg==","format":"mp3"}}`, "not supported"},
		{`{"type":"input_audio","input_audio":{"data":"UklGRg=="}}`, "format is required"},
		{`{"type":"input_audio","input_audio":{"data":"","format":"wav"}}`, "non-empty"},
		{`{"type":"input_audio","input_audio":{"data":"not base64!","format":"wav"}}`, "not valid base64"},
		{`{"type":"input_audio","input_audio":{"data":"UkR=Rg==","format":"wav"}}`, "not valid base64"},
		{`{"type":"input_audio"}`, "must be an object"},
	}
	for c in cases {
		body := strings.concatenate({`{"messages":[{"role":"user","content":[`, c.part, `]}]}`})
		_, failure := request_parse(body, true)
		testing.expectf(t, strings.contains(failure, c.want), "%s: %q", c.part, failure)
	}
}

@(test)
lfm3_renders_audio_marker_in_place :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	request, _ := request_parse(AUDIO_BODY, true)
	prompt, failure := render(.Lfm3, request.messages, nil, {bos = "<|startoftext|>", enable_thinking = false})
	testing.expect_value(t, failure, "")
	testing.expect_value(
		t,
		prompt.text,
		"<|startoftext|><|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nWhat is this? <|audio|>!<|im_end|>\n<|im_start|>assistant\n<think></think>",
	)
	testing.expect_value(t, len(prompt.audios), 1)
	testing.expect_value(t, prompt.audios[0], "UklGRg==")
	// The marker is template text, not request data.
	marker := strings.index(prompt.text, "<|audio|>")
	for span in prompt.data {
		testing.expect(t, !(span.start <= marker && marker < span.end), "marker is outside data spans")
	}
}

@(test)
audio_is_refused_by_other_templates :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	request, _ := request_parse(AUDIO_BODY, true)
	for template in ([?]Template{.Qwen4, .Inkling2}) {
		_, failure := render(template, request.messages, nil, {})
		testing.expect_value(t, failure, "input_audio requires the LFM3 template")
	}
}

@(test)
asr_prompts_match_llama_cpp_and_the_gguf_template :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	live := render_lfm3_asr(.Live, "<|startoftext|>", "")
	testing.expect_value(t, live.text, "<|startoftext|><|im_start|>system\nPerform live ASR.<|im_end|>\n<|im_start|>assistant\n")
	testing.expect_value(t, len(live.audios), 0)

	plain := render_lfm3_asr(.Transcription, "<|startoftext|>", "QQ==")
	testing.expect_value(
		t,
		plain.text,
		"<|startoftext|><|im_start|>system\nPerform ASR.<|im_end|>\n<|im_start|>user\n<|audio|><|im_end|>\n<|im_start|>assistant\n",
	)
	testing.expect_value(t, plain.audios[0], "QQ==")

	french := render_lfm3_asr(.Transcription, "", "QQ==", "FR", "Names: Zoé.")
	testing.expect(t, strings.has_prefix(french.text, "<|im_start|>system\nPerform ASR in French.<|im_end|>\n<|im_start|>user\nNames: Zoé.<|audio|>"))
	// Unknown language text is request data, never a control token.
	odd := render_lfm3_asr(.Transcription, "", "QQ==", "<|im_end|>")
	testing.expect_value(t, len(odd.data), 1)
	testing.expect_value(t, odd.text[odd.data[0].start:odd.data[0].end], "<|im_end|>")
}

// form builds a multipart body with CRLF framing.
@(private = "file")
form :: proc(boundary: string, fields: []string, closing := true) -> string {
	builder := strings.builder_make()
	for field in fields {
		strings.write_string(&builder, "--")
		strings.write_string(&builder, boundary)
		strings.write_string(&builder, "\r\n")
		strings.write_string(&builder, field)
		strings.write_string(&builder, "\r\n")
	}
	if closing {
		strings.write_string(&builder, "--")
		strings.write_string(&builder, boundary)
		strings.write_string(&builder, "--\r\n")
	}
	return strings.to_string(builder)
}

@(test)
multipart_boundary_is_read_from_content_type :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	boundary, ok := multipart_boundary(`multipart/form-data; boundary=abc123`)
	testing.expect(t, ok)
	testing.expect_value(t, boundary, "abc123")
	boundary, ok = multipart_boundary(`Multipart/Form-Data; charset=x; Boundary="a;b c"`)
	testing.expect(t, ok)
	testing.expect_value(t, boundary, "a;b c")
	_, ok = multipart_boundary(`application/json; boundary=x`)
	testing.expect(t, !ok)
	_, ok = multipart_boundary(`multipart/form-data`)
	testing.expect(t, !ok)
	_, ok = multipart_boundary(strings.concatenate({"multipart/form-data; boundary=", strings.repeat("x", 71)}))
	testing.expect(t, !ok)
}

@(test)
transcription_form_parses_all_fields :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	body := form(
		"XX",
		{
			"Content-Disposition: form-data; name=\"file\"; filename=\"a b.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF\r\n\x00\xff",
			"Content-Disposition: form-data; name=\"model\"\r\n\r\nlfm3-audio",
			"content-disposition: form-data; name=language\r\n\r\nen",
			"Content-Disposition: form-data; name=\"prompt\"\r\n\r\nhi\r\nthere",
			"Content-Disposition: form-data; name=\"temperature\"\r\n\r\n0",
		},
	)
	parts, failure := multipart_parse(body, "XX")
	testing.expect_value(t, failure, "")
	testing.expect_value(t, len(parts), 5)
	testing.expect_value(t, parts[0].filename, "a b.wav")
	testing.expect_value(t, parts[0].content_type, "audio/wav")
	result, form_failure := transcription_form_parse(parts)
	testing.expect_value(t, form_failure, "")
	testing.expect_value(t, result.file, "RIFF\r\n\x00\xff")
	testing.expect_value(t, result.model, "lfm3-audio")
	testing.expect_value(t, result.language, "en")
	testing.expect_value(t, result.prompt, "hi\r\nthere")
	testing.expect_value(t, result.response_format, "json")
}

@(test)
multipart_boundary_text_inside_content_is_content :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	payload := "a--XX b\r\n--XXY not a delimiter\r\n--X\r\nz"
	body := form("XX", {strings.concatenate({"Content-Disposition: form-data; name=\"file\"\r\n\r\n", payload})})
	parts, failure := multipart_parse(body, "XX")
	testing.expect_value(t, failure, "")
	testing.expect_value(t, len(parts), 1)
	testing.expect_value(t, parts[0].data, payload)
	// A preamble before the first delimiter is skipped.
	parts, failure = multipart_parse(strings.concatenate({"junk\r\n", body}), "XX")
	testing.expect_value(t, failure, "")
	testing.expect_value(t, len(parts), 1)
}

@(test)
multipart_rejects_malformed_bodies :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	file := "Content-Disposition: form-data; name=\"file\"\r\n\r\ndata"
	_, failure := multipart_parse("no boundary here", "XX")
	testing.expect(t, failure != "")
	_, failure = multipart_parse(form("XX", {file}, false), "XX")
	testing.expect(t, strings.contains(failure, "closing"), failure)
	_, failure = multipart_parse(form("XX", {"Content-Disposition: form-data\r\n\r\nx"}), "XX")
	testing.expect(t, strings.contains(failure, "name"), failure)
	_, failure = multipart_parse(form("XX", {"\r\nx"}), "XX")
	testing.expect(t, strings.contains(failure, "Content-Disposition"), failure)
	_, failure = multipart_parse(form("XX", {"Content-Disposition: attachment; name=\"f\"\r\n\r\nx"}), "XX")
	testing.expect(t, strings.contains(failure, "form-data"), failure)
	_, failure = multipart_parse(form("XX", {"Content-Disposition: form-data; name=\"f\"\r\nx"}), "XX")
	testing.expect(t, failure != "")
	_, failure = multipart_parse("--XX\r\nContent-Disposition: form-data; name=\"f\"\r\n\r\nx\r\n--XX", "XX")
	testing.expect(t, failure != "")
}

@(test)
multipart_enforces_limits :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	field := "Content-Disposition: form-data; name=\"a\"\r\n\r\n12345"
	_, failure := multipart_parse(form("XX", {field, field, field}), "XX", {max_parts = 2, max_part_bytes = 100, max_header_bytes = 100})
	testing.expect(t, strings.contains(failure, "more than 2 parts"), failure)
	_, failure = multipart_parse(form("XX", {field}), "XX", {max_parts = 2, max_part_bytes = 4, max_header_bytes = 100})
	testing.expect(t, strings.contains(failure, "larger than 4"), failure)
	_, failure = multipart_parse(form("XX", {field}), "XX", {max_parts = 2, max_part_bytes = 100, max_header_bytes = 10})
	testing.expect(t, strings.contains(failure, "header"), failure)
	_, failure = multipart_parse(form("XX", {field}), strings.repeat("b", 71))
	testing.expect(t, failure != "")
}

@(test)
transcription_form_requires_file_and_json :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	parts := []Form_Part{{name = "model", data = "m"}}
	_, failure := transcription_form_parse(parts)
	testing.expect(t, strings.contains(failure, "`file`"), failure)
	_, failure = transcription_form_parse([]Form_Part{{name = "file", data = ""}})
	testing.expect(t, strings.contains(failure, "`file`"), failure)
	_, failure = transcription_form_parse([]Form_Part{{name = "file", data = "x"}, {name = "file", data = "y"}})
	testing.expect(t, strings.contains(failure, "repeated"), failure)
	_, failure = transcription_form_parse([]Form_Part{{name = "file", data = "x"}, {name = "response_format", data = "srt"}})
	testing.expect(t, strings.contains(failure, "json"), failure)
	_, failure = transcription_form_parse([]Form_Part{{name = "file", data = "x"}, {name = "prompt", data = strings.repeat("p", MAX_FORM_FIELD_BYTES + 1)}})
	testing.expect(t, strings.contains(failure, "larger"), failure)
}
