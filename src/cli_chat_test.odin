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
