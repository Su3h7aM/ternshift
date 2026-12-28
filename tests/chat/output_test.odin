#+test
package chat

import "core:strings"
import "core:testing"

@(private = "file")
Collected :: struct {
	reasoning: string,
	content:   string,
	calls:     []Output_Call,
}

// collect feeds `text` in pieces of `step` bytes and joins every delta.
@(private = "file")
collect :: proc(text: string, step: int, thinking: bool, tools: []Value, raw := false) -> Collected {
	parser: Output_Parser
	output_parser_init(&parser, thinking, raw, tools, true, context.temp_allocator)
	reasoning := strings.builder_make(context.temp_allocator)
	content := strings.builder_make(context.temp_allocator)
	for start := 0; start < len(text); start += step {
		delta := output_parser_feed(&parser, text[start:min(start + step, len(text))])
		strings.write_string(&reasoning, delta.reasoning)
		strings.write_string(&content, delta.content)
	}
	delta := output_parser_finish(&parser)
	strings.write_string(&reasoning, delta.reasoning)
	strings.write_string(&content, delta.content)
	return {strings.to_string(reasoning), strings.to_string(content), output_parser_calls(&parser)}
}

@(private = "file")
WEATHER_TOOLS :: `[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"zip":{"type":"string"}}}}}]`

@(test)
output_splits_reasoning_content_and_calls_at_any_feed_size :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	tools_value, _ := json_parse(WEATHER_TOOLS)
	tools := ([]Value)(tools_value.(Array))
	text := "\nThe user wants weather.\n</think>\n\nChecking now.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nSão Paulo\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=zip>\n01000\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nRio\n</parameter>\n</function>\n</tool_call>"
	for step in ([]int{1, 2, 3, 7, len(text)}) {
		got := collect(text, step, true, tools)
		testing.expectf(t, got.reasoning == "The user wants weather.", "step %d reasoning: %q", step, got.reasoning)
		testing.expectf(t, got.content == "Checking now.", "step %d content: %q", step, got.content)
		if !testing.expectf(t, len(got.calls) == 2, "step %d: two calls, got %d", step, len(got.calls)) {
			continue
		}
		testing.expect_value(t, got.calls[0].name, "get_weather")
		testing.expect_value(t, got.calls[0].arguments, `{"city":"São Paulo","days":3,"zip":"01000"}`)
		testing.expect_value(t, got.calls[1].arguments, `{"city":"Rio"}`)
		testing.expect(t, strings.has_prefix(got.calls[0].id, "call_") && len(got.calls[0].id) == 29)
	}
}

// A call the token limit cut must not reach the client as a call: it would run
// with cut arguments, and the model would then retry it turn after turn.
@(test)
output_returns_a_call_cut_by_the_token_limit_as_content :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	tools_value, _ := json_parse(WEATHER_TOOLS)
	tools := ([]Value)(tools_value.(Array))
	whole := "<tool_call>\n<function=get_weather>\n<parameter=city>\nLima\n</parameter>\n</function>\n</tool_call>"
	closed := strings.index(whole, "</function>") + len("</function>")
	for length in len("<tool_call>") ..= len(whole) {
		parser: Output_Parser
		output_parser_init(&parser, false, false, tools, true, context.temp_allocator)
		output_parser_feed(&parser, whole[:length])
		delta := output_parser_finish(&parser, truncated = true)
		calls := output_parser_calls(&parser)
		if length < closed {
			testing.expectf(t, len(calls) == 0, "cut at %d: got a call", length)
			testing.expect_value(t, delta.content, strings.trim_space(whole[:length]))
		} else if testing.expectf(t, len(calls) == 1, "cut at %d: lost the call", length) {
			testing.expect_value(t, calls[0].arguments, `{"city":"Lima"}`)
		}
	}
}

// A value may hold the closing tag, for example when the model writes a file about
// tool calls. The call must neither end there nor lose the rest of the value.
@(test)
output_keeps_a_closing_tag_inside_an_argument :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	tools_value, _ := json_parse(WEATHER_TOOLS)
	tools := ([]Value)(tools_value.(Array))
	head := "<tool_call>\n<function=get_weather>\n<parameter=city>\nends with </tool_call> here"
	whole := strings.concatenate({head, "\n</parameter>\n</function>\n</tool_call>"})
	for step in ([]int{1, 5, len(whole)}) {
		got := collect(whole, step, false, tools)
		if testing.expectf(t, len(got.calls) == 1, "step %d: %d calls", step, len(got.calls)) {
			testing.expect_value(t, got.calls[0].arguments, `{"city":"ends with </tool_call> here"}`)
		}
		testing.expect_value(t, got.content, "")
	}
	parser: Output_Parser
	output_parser_init(&parser, false, false, tools, true, context.temp_allocator)
	output_parser_feed(&parser, head)
	delta := output_parser_finish(&parser, truncated = true)
	testing.expect_value(t, len(output_parser_calls(&parser)), 0)
	testing.expect_value(t, delta.content, head)

	// Without the inner closing tags the first `</tool_call>` still ends the call.
	loose := collect("<tool_call>\n<function=get_weather>\n<parameter=city>\nLima\n</tool_call>", 4, false, tools)
	testing.expect_value(t, len(loose.calls), 1)
}

@(test)
requests_are_validated :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	request, failure := request_parse(`{"model":"m","messages":[{"role":"user","content":"x"}],"temperature":0.2,"top_k":5,"max_tokens":9,"stop":["a","b"],"stream":true,"stream_options":{"include_usage":true},"chat_template_kwargs":{"enable_thinking":false}}`, true)
	testing.expect_value(t, failure, "")
	testing.expect_value(t, request.sampling.temperature.? or_else -1, 0.2)
	testing.expect_value(t, request.sampling.top_k.? or_else -1, 5)
	testing.expect_value(t, request.max_tokens, 9)
	testing.expect_value(t, len(request.stop), 2)
	testing.expect(t, request.stream && request.include_usage)
	testing.expect_value(t, request.enable_thinking.? or_else true, false)
	for body in ([]string{
		`[]`,
		`{"messages":[]}`,
		`{"messages":[{"role":"robot","content":"x"}]}`,
		`{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.org/image.png"}}]}]}`,
		`{"messages":[{"role":"user","content":[{"type":"image_url","image_url":"file:///image.png"}]}]}`,
		`{"messages":[{"role":"user","content":"x"}],"temperature":"hot"}`,
		`{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"[1]"}}]}]}`,
	}) {
		_, refused := request_parse(body, true)
		testing.expectf(t, refused != "", "%s is refused", body)
	}
	completion, completion_failure := request_parse(`{"prompt":"Once"}`, false)
	testing.expect_value(t, completion_failure, "")
	testing.expect_value(t, completion.prompt, "Once")
}

@(test)
ordered_image_parts :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	request, failure := request_parse(`{"messages":[{"role":"user","content":[
		{"type":"text","text":"<|image_pad|>"},
		{"type":"image_url","image_url":{"url":"data:image/png;base64,QQ==","detail":"low"}},
		"then",{"type":"image_url","image_url":"data:image/jpeg;base64,Qg=="},
		{"type":"image_url","url":"data:image/png;base64,Qw=="}]}]}`, true)
	if !testing.expect_value(t, failure, "") {
		return
	}
	message := request.messages[0]
	testing.expect_value(t, message.text, "<|image_pad|>then")
	testing.expect_value(t, message.parts[1].kind, .Image_Data_URI)
	prompt, render_failure := render(.Qwen4, request.messages, nil, {})
	testing.expect_value(t, render_failure, "")
	marker :: "<|vision_start|><|image_pad|><|vision_end|>"
	testing.expect(t, strings.contains(prompt.text, "<|image_pad|>"+marker+"then"+marker+marker))
	testing.expect_value(t, len(prompt.images), 3)
	testing.expect_value(t, prompt.images[0], "data:image/png;base64,QQ==")
	testing.expect_value(t, prompt.images[1], "data:image/jpeg;base64,Qg==")
	testing.expect_value(t, prompt.images[2], "data:image/png;base64,Qw==")
	testing.expect_value(t, len(prompt.data), 2)
	for span, index in prompt.data {
		testing.expect_value(t, prompt.text[span.start:span.end], message.parts[index*2].text)
	}
	lfm3_prompt, lfm3_failure := render(.Lfm3, request.messages, nil, {})
	testing.expect_value(t, lfm3_failure, "")
	lfm3_marker :: "<|vision_start|><|image|><|vision_end|>"
	testing.expect(t, strings.contains(lfm3_prompt.text, "<|image_pad|>"+lfm3_marker+"then"+lfm3_marker+lfm3_marker))
	testing.expect_value(t, len(lfm3_prompt.images), 3)
	testing.expect_value(t, lfm3_prompt.images[0], "data:image/png;base64,QQ==")
}
