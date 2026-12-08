package main

import "core:strings"

// CHAT_IM_START and CHAT_IM_END are the ChatML turn delimiters that LFM3 and
// Qwen4 both ship. They are spelled out in the prompt text and only become
// single tokens when the tokenizer runs with parse_special on.
CHAT_IM_START :: "<|im_start|>"
CHAT_IM_END :: "<|im_end|>"

// chat_format_prompt wraps an optional system message and one user message in
// ChatML, then opens the assistant turn so the model continues from there. The
// caller owns the returned string.
//
// This is a fixed template, not a chat template engine. It has no Jinja, no tool
// calls, no multi-turn history and no control over Qwen4 thinking blocks. A
// user message that itself contains `<|im_end|>` is passed through as written.
chat_format_prompt :: proc(user: string, system := "", allocator := context.allocator) -> string {
	builder := strings.builder_make(allocator)
	if system != "" {
		strings.write_string(&builder, CHAT_IM_START)
		strings.write_string(&builder, "system\n")
		strings.write_string(&builder, system)
		strings.write_string(&builder, CHAT_IM_END)
		strings.write_string(&builder, "\n")
	}
	strings.write_string(&builder, CHAT_IM_START)
	strings.write_string(&builder, "user\n")
	strings.write_string(&builder, user)
	strings.write_string(&builder, CHAT_IM_END)
	strings.write_string(&builder, "\n")
	strings.write_string(&builder, CHAT_IM_START)
	strings.write_string(&builder, "assistant\n")
	return strings.to_string(builder)
}
