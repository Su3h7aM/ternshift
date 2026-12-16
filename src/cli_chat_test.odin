package main

import "core:testing"

@(test)
chat_format_prompt_wraps_one_user_turn :: proc(t: ^testing.T) {
	text := chat_format_prompt("ola")
	defer delete(text)
	testing.expect_value(t, text, "<|im_start|>user\nola<|im_end|>\n<|im_start|>assistant\n")
}

@(test)
chat_format_prompt_puts_the_system_turn_first :: proc(t: ^testing.T) {
	text := chat_format_prompt("ola", "be brief")
	defer delete(text)
	testing.expect_value(
		t,
		text,
		"<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nola<|im_end|>\n<|im_start|>assistant\n",
	)
}

@(test)
chat_format_template_prompt_renders_inkling2_without_a_generation_prompt :: proc(t: ^testing.T) {
	text := chat_format_template_prompt(.Inkling2, "ola", "be brief")
	defer delete(text)
	testing.expect_value(
		t,
		text,
		"<|message_system|><|content_text|>be brief<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>ola<|end_message|>",
	)
	chatml := chat_format_template_prompt(.Qwen4, "ola")
	defer delete(chatml)
	testing.expect_value(t, chatml, "<|im_start|>user\nola<|im_end|>\n<|im_start|>assistant\n")
	testing.expect_value(t, chat_end_token(.Inkling2), "<|content_model_end_sampling|>")
	testing.expect_value(t, chat_end_token(.Lfm3), CHAT_IM_END)
}
