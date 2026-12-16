#+test
package chat

import "core:strings"
import "core:testing"

@(private = "file")
Inkling2_Collected :: struct {
	reasoning: string,
	content:   string,
	calls:     []Output_Call,
}

// collect_inkling2 feeds `text` in pieces of `step` bytes to an Inkling-2
// parser and joins every delta.
@(private = "file")
collect_inkling2 :: proc(text: string, step: int, tools: []Value, raw := false) -> Inkling2_Collected {
	parser: Output_Parser
	output_parser_init(&parser, false, raw, tools, true, context.temp_allocator, .Inkling2)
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
INKLING2_TOOLS :: `[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]`

@(test)
inkling2_template_is_detected_from_the_gguf_source :: proc(t: ^testing.T) {
	source := `{%- set role_token = {"user": "<|message_user|>"} -%}{{ "<|content_text|>" }}{{ "<|content_model_end_sampling|>" }}`
	template, ok := template_detect(source)
	testing.expect(t, ok)
	testing.expect_value(t, template, Template.Inkling2)
	_, chatml := template_detect("<|im_start|>user\n{{ content }}<|im_end|>")
	testing.expect(t, !chatml, "a ChatML template is left to the architecture")
	testing.expect_value(t, output_format(.Inkling2), Output_Format.Inkling2)
	testing.expect_value(t, output_format(.Qwen4), Output_Format.Tags)
}

@(test)
inkling2_prints_the_effort_before_the_first_non_system_message :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	request, _ := request_parse(`{"messages":[{"role":"system","content":"sys"},{"role":"user","content":"hi"}]}`, true)
	Effort :: struct {
		name:  string,
		level: string,
	}
	for effort in ([]Effort{{"", "0.9"}, {"none", "0"}, {"minimal", "0.1"}, {"low", "0.2"}, {"medium", "0.7"}, {"high", "0.9"}, {"xhigh", "0.99"}, {"max", "0.99"}}) {
		prompt, failure := render(.Inkling2, request.messages, nil, {reasoning_effort = effort.name})
		testing.expectf(t, failure == "", "%q renders: %s", effort.name, failure)
		want := strings.concatenate(
			{
				"<|message_system|><|content_text|>sys<|end_message|>",
				"<|message_system|><|content_text|>Thinking effort level: ",
				effort.level,
				"<|end_message|><|message_user|><|content_text|>hi<|end_message|>",
			},
		)
		testing.expectf(t, prompt.text == want, "%q: got %q", effort.name, prompt.text)
		testing.expect(t, !prompt.thinking, "Inkling-2 opens no assistant turn")
	}
	_, failure := render(.Inkling2, request.messages, nil, {reasoning_effort = "extreme"})
	testing.expect(t, failure != "", "an unknown effort is refused")
	_, conflict := render(.Inkling2, request.messages, nil, {enable_thinking = false, reasoning_effort = "high"})
	testing.expect(t, conflict != "", "enable_thinking false with effort high is refused")
	only_system, _ := render(.Inkling2, request.messages[:1], nil, {})
	testing.expect(t, strings.has_suffix(only_system.text, "Thinking effort level: 0.9<|end_message|>"), "the effort closes a system-only prompt")
}

@(test)
inkling2_renders_tools_calls_and_named_tool_results :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	body := `{"messages":[` +
		`{"role":"user","content":"weather?"},` +
		`{"role":"assistant","content":"","reasoning_content":"call it","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"z\":1,\"city\":\"Rio\"}"}}]},` +
		`{"role":"tool","tool_call_id":"c1","content":"sunny"},` +
		`{"role":"tool","name":"other","content":"x"}` +
		`],"tools":` + INKLING2_TOOLS + `}`
	request, request_failure := request_parse(body, true)
	testing.expect_value(t, request_failure, "")
	prompt, failure := render(.Inkling2, request.messages, request.tools, {})
	testing.expect_value(t, failure, "")
	want := `<|message_system|>tool_declare<|content_xml|>[{"description":"","name":"get_weather","parameters":{"properties":{"city":{"type":"string"}},"type":"object"},"type":"function"}]<|end_message|>` +
		`<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>` +
		`<|message_user|><|content_text|>weather?<|end_message|>` +
		`<|message_model|><|content_thinking|>call it<|end_message|>` +
		`<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Rio","z":1}}<|end_message|>` +
		`<|content_model_end_sampling|>` +
		`<|message_tool|>get_weather<|content_text|>sunny<|end_message|>` +
		`<|message_tool|>other<|content_text|>x<|end_message|>`
	testing.expectf(t, prompt.text == want, "got\n%s\nwant\n%s", prompt.text, want)
	for span in prompt.data {
		testing.expect(t, !strings.contains(prompt.text[span.start:span.end], "<|"), "control tokens are never data")
	}
}

@(test)
inkling2_parser_splits_thinking_text_and_calls_at_any_feed_size :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	tools_value, _ := json_parse(INKLING2_TOOLS)
	tools := ([]Value)(tools_value.(Array))
	text := "<|message_model|><|content_thinking|>\nThe user wants weather.\n<|end_message|>" +
		"<|message_model|><|content_text|>Checking <|end_message|>" +
		"<|message_model|><|content_text|>now.<|end_message|>" +
		`<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"São Paulo"}}<|end_message|>` +
		`<|message_model|>get_weather<|content_invoke_tool_json|>{"args":{}}<|end_message|>` +
		"<|content_model_end_sampling|>ignored"
	for step in ([]int{1, 2, 3, 7, len(text)}) {
		got := collect_inkling2(text, step, tools)
		testing.expectf(t, got.reasoning == "The user wants weather.", "step %d reasoning: %q", step, got.reasoning)
		testing.expectf(t, got.content == "Checking now.", "step %d content: %q", step, got.content)
		if !testing.expectf(t, len(got.calls) == 2, "step %d: two calls, got %d", step, len(got.calls)) {
			continue
		}
		testing.expect_value(t, got.calls[0].name, "get_weather")
		testing.expect_value(t, got.calls[0].arguments, `{"city":"São Paulo"}`)
		testing.expect_value(t, got.calls[1].name, "get_weather")
		testing.expect_value(t, got.calls[1].arguments, `{}`)
		testing.expect(t, strings.has_prefix(got.calls[0].id, "call_"))
	}
}

@(test)
inkling2_parser_holds_split_markers_and_releases_them_at_the_end :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	parser: Output_Parser
	output_parser_init(&parser, false, false, nil, false, context.temp_allocator, .Inkling2)
	first := output_parser_feed(&parser, "<|message_model|><|content_text|>Hi <|end_")
	testing.expect_value(t, first.content, "Hi")
	second := output_parser_feed(&parser, "message|>")
	testing.expect_value(t, second.content, "")
	third := output_parser_feed(&parser, "<|message_model|><|content_text|>a <|end")
	testing.expect_value(t, third.content, " a")
	last := output_parser_finish(&parser)
	testing.expect_value(t, last.content, " <|end")
}

@(test)
inkling2_parser_keeps_calls_as_content_without_tools_and_raw_thinking :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	call := `<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{}}<|end_message|>`
	plain := collect_inkling2(call, 1, nil)
	testing.expect_value(t, len(plain.calls), 0)
	testing.expect_value(t, plain.content, `{"name":"f","args":{}}`)
	raw := collect_inkling2("<|message_model|><|content_thinking|>think<|end_message|><|message_model|><|content_text|> answer<|end_message|>", 4, nil, true)
	testing.expect_value(t, raw.reasoning, "")
	testing.expect_value(t, raw.content, "think answer")
	// Output with no message tokens at all is content.
	bare := collect_inkling2("just text", 2, nil)
	testing.expect_value(t, bare.content, "just text")
	// Non-object JSON with a named tool header must not become a valid tool call.
	tools_value, _ := json_parse(INKLING2_TOOLS)
	tools := ([]Value)(tools_value.(Array))
	for bad in ([?]string{"null", "[]", "42"}) {
		msg := strings.concatenate({"<|message_model|>f<|content_invoke_tool_json|>", bad, "<|end_message|>"}, context.temp_allocator)
		res := collect_inkling2(msg, 3, tools)
		testing.expect_value(t, len(res.calls), 0)
		testing.expect_value(t, res.content, bad)
	}
}
