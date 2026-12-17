package main

import "core:strings"
import chat "./chat"
import gguf "./gguf"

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

// chat_template_of picks the chat template a session's model speaks. The
// GGUF's own `tokenizer.chat_template` decides when it names a family the
// architecture does not settle, such as Inkling-2; otherwise the architecture
// does. ok is false for a model with no known template.
chat_template_of :: proc(session: ^Session) -> (template: chat.Template, ok: bool) {
	if source, found := gguf.get_string(session.file, "tokenizer.chat_template"); found {
		if detected, detected_ok := chat.template_detect(source); detected_ok {
			return detected, true
		}
	}
	switch session.arch {
	case .Qwen4:
		return .Qwen4, true
	case .Lfm3:
		return .Lfm3, true
	case .Inkling2:
		return .Inkling2, true
	}
	return {}, false
}

// chat_end_token names the control token that ends an assistant turn in
// `template`: `<|im_end|>` for the ChatML families and
// `<|content_model_end_sampling|>` for Inkling-2.
chat_end_token :: proc(template: chat.Template) -> string {
	switch template {
	case .Qwen4, .Lfm3:
		return CHAT_IM_END
	case .Inkling2:
		return chat.INKLING2_END_SAMPLING
	}
	return CHAT_IM_END
}

// chat_format_template_prompt wraps an optional system message and one user
// message in `template`, ready for the model to answer. ChatML families get
// chat_format_prompt; Inkling-2 gets its native template with the default
// thinking effort and no generation prompt, because the model opens its own
// turn. The caller owns the returned string.
chat_format_template_prompt :: proc(template: chat.Template, user: string, system := "", allocator := context.allocator, images: []string = nil) -> string {
	switch template {
	case .Qwen4, .Lfm3:
		return chat_format_prompt(user, system, allocator)
	case .Inkling2:
	}
	messages := make([dynamic]chat.Message, 0, 2, context.temp_allocator)
	if system != "" {
		append(&messages, chat.Message{role = "system", content_kind = .Text, text = system})
	}
	message := chat.Message{role = "user", content_kind = .Text, text = user}
	if len(images) > 0 && !strings.contains(user, chat.INKLING2_IMAGE_PAD) {
		message.content_kind = .Parts
		message.parts = make([]chat.Content_Part, len(images)+1, context.temp_allocator)
		for image, index in images {
			message.parts[index] = {kind = .Image_Data_URI, image_url = image}
		}
		message.parts[len(images)] = {kind = .Text, text = user}
	}
	append(&messages, message)
	prompt, _ := chat.render(template, messages[:], nil, {}, context.temp_allocator)
	return strings.clone(prompt.text, allocator)
}
