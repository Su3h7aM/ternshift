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
