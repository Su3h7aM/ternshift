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

@(test)
output_keeps_unfinished_and_unrequested_tags_as_content :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	plain := collect("Use <tool_call> tags like <b>.", 1, false, nil)
	testing.expect_value(t, plain.content, "Use <tool_call> tags like <b>.")
	tools_value, _ := json_parse(WEATHER_TOOLS)
	tools := ([]Value)(tools_value.(Array))
	broken := collect("ok <tool_call>\nnot a call", 2, false, tools)
	testing.expect_value(t, broken.content, "ok <tool_call>\nnot a call")
	testing.expect_value(t, len(broken.calls), 0)
	// A call cut off after its function closed is still a call.
	cut := collect("<tool_call>\n<function=get_weather>\n<parameter=city>\nLima\n</parameter>\n</function>\n", 3, false, tools)
	testing.expect_value(t, len(cut.calls), 1)
	testing.expect_value(t, cut.content, "")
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
output_reads_a_think_block_the_model_opens_itself :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	got := collect("  <think>hmm</think> Answer", 1, false, nil)
	testing.expect_value(t, got.reasoning, "hmm")
	testing.expect_value(t, got.content, "Answer")
	late := collect("Answer <think>x</think>", 1, false, nil)
	testing.expect_value(t, late.content, "Answer <think>x</think>")
	raw := collect("why\n</think>\nAnswer", 1, true, nil, raw = true)
	testing.expect_value(t, raw.content, "<think>why\n</think>\nAnswer")
	testing.expect_value(t, raw.reasoning, "")
}

@(test)
output_accepts_json_tool_calls :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	call, ok := parse_tool_call(`{"name": "noop", "arguments": "{\"a\": [1, 2]}"}`, nil)
	testing.expect(t, ok)
	testing.expect_value(t, call.arguments, `{"a":[1,2]}`)
}

@(test)
utf8_prefix_holds_incomplete_sequences :: proc(t: ^testing.T) {
	bytes := transmute([]u8)string("aé")
	testing.expect_value(t, utf8_complete_prefix(bytes), 3)
	testing.expect_value(t, utf8_complete_prefix(bytes[:2]), 1)
	euro := transmute([]u8)string("€")
	testing.expect_value(t, utf8_complete_prefix(euro[:2]), 0)
	testing.expect_value(t, utf8_complete_prefix(euro), 3)
}

@(test)
json_round_trips_in_order_with_python_spacing :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	value, ok := json_parse(`{"z": 1, "a": [true, null, "x\nyé😀"], "n": -1.5e3}`)
	testing.expect(t, ok)
	testing.expect_value(t, json_to_string(value, .Python), `{"z": 1, "a": [true, null, "x\nyé😀"], "n": -1.5e3}`)
	testing.expect_value(t, json_to_string(value), `{"z":1,"a":[true,null,"x\nyé😀"],"n":-1.5e3}`)
	for bad in ([]string{`{"a":}`, `[1,]`, `01`, `"\x"`, `{"a":1} x`, `"a`}) {
		_, bad_ok := json_parse(bad)
		testing.expectf(t, !bad_ok, "%q is refused", bad)
	}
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
inkling2_image_parts :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	request, failure := request_parse(`{"messages":[
		{"role":"user","content":["<|unused_200054|>",{"type":"image_url","image_url":"data:image/png;base64,QQ=="},"after"]},
		{"role":"tool","name":"camera","content":[{"type":"image_url","image_url":"data:image/png;base64,Qg=="}]}]}`, true)
	if !testing.expect_value(t, failure, "") {
		return
	}
	prompt, err := render(.Inkling2, request.messages, nil, {})
	if !testing.expect_value(t, err, "") {
		return
	}
	testing.expect(t, strings.has_suffix(prompt.text,
		"<|message_user|><|content_text|><|unused_200054|><|end_message|>"+
		"<|message_user|><|content_image|><|unused_200054|><|end_message|>"+
		"<|message_user|><|content_text|>after<|end_message|>"+
		"<|message_tool|>camera<|content_image|><|unused_200054|><|end_message|>"))
	if testing.expect_value(t, len(prompt.images), 2) {
		testing.expect_value(t, prompt.images[0], "data:image/png;base64,QQ==")
		testing.expect_value(t, prompt.images[1], "data:image/png;base64,Qg==")
	}
	protected := 0
	for span in prompt.data {
		if prompt.text[span.start:span.end] == INKLING2_IMAGE_PAD {
			protected += 1
		}
	}
	testing.expect_value(t, protected, 1)
	for role in ([]string{"system", "assistant"}) {
		request.messages[0].role = role
		_, refused := render(.Inkling2, request.messages[:1], nil, {})
		testing.expect(t, refused != "")
	}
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
	_, refused := render(.Lfm3, request.messages, nil, {})
	testing.expect(t, refused != "")
}
