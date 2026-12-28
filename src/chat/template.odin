package chat

import "core:fmt"
import "core:slice"
import "core:strings"
import tracy "../tracy"

// Template names the chat template a model family ships. The engine runs a
// few families, so the server renders their templates natively instead of running
// the Jinja source from the GGUF. Each renderer follows the template shipped
// in the family's reference GGUF, and the golden tests in template_test.odin
// hold renderings that Python Jinja produced from that source.
Template :: enum u8 {
	Qwen4,
	Lfm3,
	Inkling2,
}

// Span is a byte range of a rendered prompt.
Span :: struct {
	start, end: int,
}

// Prompt is a rendered conversation. `data` lists the ranges that came from
// the request rather than from the template, so the tokenizer can refuse to
// read control tokens there: a user cannot open a system turn by typing
// `<|im_start|>`.
Prompt :: struct {
	text:      string,
	data:      []Span,
	images:    []string,
	// audios borrows the base64 payload of each `<|audio|>` marker, in order.
	audios:    []string,
	// thinking reports that the prompt ends inside an open `<think>` block,
	// so the model's output starts with reasoning.
	thinking:  bool,
}

// Template_Options are the template switches of one request.
Template_Options :: struct {
	enable_thinking:   Maybe(bool),
	reasoning_effort:  string,
	preserve_thinking: Maybe(bool),
	// bos is the text of the BOS token for templates that print it.
	bos:               string,
	// omit_think leaves the `<think>` markers out of the LFM3 template, as the
	// LFM3-Audio GGUF's own template does.
	omit_think:        bool,
}

@(private)
QWEN4_EFFORT_LEVELS := [?]string{"low", "high", "xhigh"}

@(private)
INKLING2_EFFORT_LEVELS := [?]string{"none", "minimal", "low", "medium", "high", "max"}

// reasoning_effort_levels lists the `reasoning_effort` values that give
// different prompts with `template`, as llama.cpp reports them: of two names for
// one level, only the highest. It is empty for a template without levels.
reasoning_effort_levels :: proc(template: Template) -> []string {
	switch template {
	case .Qwen4:
		return QWEN4_EFFORT_LEVELS[:]
	case .Inkling2:
		return INKLING2_EFFORT_LEVELS[:]
	case .Lfm3:
	}
	return nil
}

@(private)
Renderer :: struct {
	builder: strings.Builder,
	data:    [dynamic]Span,
	images:  [dynamic]string,
	audios:  [dynamic]string,
}

@(private)
literal :: proc(renderer: ^Renderer, text: string) {
	strings.write_string(&renderer.builder, text)
}

@(private)
data :: proc(renderer: ^Renderer, text: string) {
	if text == "" {
		return
	}
	start := strings.builder_len(renderer.builder)
	strings.write_string(&renderer.builder, text)
	append(&renderer.data, Span{start, strings.builder_len(renderer.builder)})
}

@(private)
data_json :: proc(renderer: ^Renderer, value: Value) {
	data(renderer, json_to_string(value, .Python, context.temp_allocator))
}

// render renders `messages` and `tools` with `template` and opens the
// assistant turn, for templates that have one. Everything is allocated with `allocator`. A conversation
// the template refuses returns a failure for a 400 response.
render :: proc(
	template: Template,
	messages: []Message,
	tools: []Value,
	options: Template_Options,
	allocator := context.allocator,
) -> (
	prompt: Prompt,
	failure: string,
) {
	tracy.zone("chat.render")
	context.allocator = allocator
	if template != .Lfm3 {
		for message in messages {
			for part in message.parts {
				if part.kind == .Audio_Data {
					return {}, "input_audio requires the LFM3 template"
				}
			}
		}
	}
	renderer := Renderer {
		builder = strings.builder_make(),
		data    = make([dynamic]Span),
	}
	switch template {
	case .Qwen4:
		prompt.thinking, failure = render_qwen4(&renderer, messages, tools, options)
	case .Lfm3:
		prompt.thinking, failure = render_lfm3(&renderer, messages, tools, options)
	case .Inkling2:
		prompt.thinking, failure = render_inkling2(&renderer, messages, tools, options)
	}
	if failure != "" {
		return {}, failure
	}
	prompt.text = strings.to_string(renderer.builder)
	prompt.data = renderer.data[:]
	prompt.images = renderer.images[:]
	prompt.audios = renderer.audios[:]
	return prompt, ""
}

@(private)
qwen4_content :: proc(renderer: ^Renderer, message: Message) {
	trim := message.role == "assistant"
	has_image := false
	for part in message.parts {
		if part.kind == .Image_Data_URI {
			has_image = true
			break
		}
	}
	if !has_image {
		data(renderer, trim ? strings.trim_space(message.text) : message.text)
		return
	}
	parts := message.parts
	if trim {
		for parts[0].kind == .Text && strings.trim_space(parts[0].text) == "" {
			parts = parts[1:]
		}
		for parts[len(parts)-1].kind == .Text && strings.trim_space(parts[len(parts)-1].text) == "" {
			parts = parts[:len(parts)-1]
		}
	}
	for part, index in parts {
		switch part.kind {
		case .Text:
			text := part.text
			if trim && index == 0 {
				text = strings.trim_left_space(text)
			}
			if trim && index+1 == len(parts) {
				text = strings.trim_right_space(text)
			}
			data(renderer, text)
		case .Image_Data_URI:
			literal(renderer, "<|vision_start|><|image_pad|><|vision_end|>")
			append(&renderer.images, part.image_url)
		case .Audio_Data:
		}
	}
}

// render_qwen4 follows the Qwen4 template: a fixed system turn that states the
// reasoning effort and lists the tools, tool results sorted into call order,
// and every assistant turn opened with `<think>`.
@(private)
render_qwen4 :: proc(renderer: ^Renderer, messages: []Message, tools: []Value, options: Template_Options) -> (thinking: bool, failure: string) {
	effort := options.reasoning_effort
	switch effort {
	case "", "xhigh", "high", "low", "off":
	case:
		return false, fmt.aprintf("unsupported reasoning_effort %q: use xhigh, high, low or off", effort)
	}
	if enabled, has := options.enable_thinking.?; has {
		if enabled {
			if effort == "off" {
				return false, "enable_thinking true conflicts with reasoning_effort off"
			}
		} else {
			if effort != "" && effort != "off" {
				return false, fmt.aprintf("enable_thinking false conflicts with reasoning_effort %s", effort)
			}
			effort = "off"
		}
	}
	if effort == "" {
		effort = "high"
	}
	preserve := options.preserve_thinking.? or_else true

	literal(renderer, "<|im_start|>system\nReasoning effort is set to ")
	literal(renderer, effort)
	literal(renderer, ".")
	if len(tools) > 0 {
		literal(renderer, "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
		for tool in tools {
			type_name, _ := json_get_string(tool, "type")
			function, has_function := json_get(tool, "function")
			switch {
			case type_name == "function" && has_function && len(tool.(Object)) > 2:
				data_json(renderer, tool)
			case has_function:
				data_json(renderer, Object{{"type", string("function")}, {"function", function}})
			case:
				data_json(renderer, Object{{"type", string("function")}, {"function", tool}})
			}
			literal(renderer, "\n")
		}
		literal(renderer, "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>")
	}
	literal(renderer, "<|im_end|>\n")

	ordered := qwen4_order_tool_results(messages)
	last_user := -1
	if !preserve {
		for message, index in ordered {
			if message.role == "user" {
				last_user = index
			}
		}
	}
	for message, index in ordered {
		switch message.role {
		case "system", "developer", "user":
			literal(renderer, "<|im_start|>")
			literal(renderer, message.role == "developer" ? "system" : message.role)
			literal(renderer, "\n")
			qwen4_content(renderer, message)
			literal(renderer, "<|im_end|>\n")
		case "assistant":
			reasoning := ""
			if preserve || index >= last_user {
				text, has := message.reasoning[.Reasoning_Content].?
				if !has {
					text = message.reasoning[.Reasoning].? or_else ""
				}
				reasoning = strings.trim_space(text)
			}
			literal(renderer, "<|im_start|>assistant\n<think>")
			if effort == "off" && reasoning == "" {
				literal(renderer, "</think>")
			} else {
				data(renderer, reasoning)
				literal(renderer, "</think>")
			}
			qwen4_content(renderer, message)
			for call in message.tool_calls {
				literal(renderer, "<tool_call>\n<function=")
				data(renderer, call.name)
				literal(renderer, ">\n")
				if arguments, is_object := call.arguments.(Object); is_object {
					for member in arguments {
						literal(renderer, "<parameter=")
						data(renderer, member.key)
						literal(renderer, ">\n")
						if text, is_text := member.value.(string); is_text {
							data(renderer, text)
						} else {
							data_json(renderer, member.value)
						}
						literal(renderer, "\n</parameter>\n")
					}
				}
				literal(renderer, "</function>\n</tool_call>")
			}
			literal(renderer, "<|im_end|>\n")
		case "tool":
			literal(renderer, "<|im_start|>tool\n")
			qwen4_content(renderer, message)
			literal(renderer, "\n<|im_end|>\n")
		}
	}
	literal(renderer, "<|im_start|>assistant\n<think>")
	if effort == "off" {
		literal(renderer, "</think>")
		return false, ""
	}
	return true, ""
}

// qwen4_order_tool_results sorts each run of tool results into the order of
// the calls of the assistant turn before it, as the Qwen4 template does. A run
// keeps its order when any result names no call of that turn.
@(private)
qwen4_order_tool_results :: proc(messages: []Message) -> []Message {
	ordered := make([]Message, len(messages), context.temp_allocator)
	copy(ordered, messages)
	call_ids: []Tool_Call
	index := 0
	for index < len(ordered) {
		if ordered[index].role != "tool" {
			if ordered[index].role == "assistant" {
				call_ids = ordered[index].tool_calls
			}
			index += 1
			continue
		}
		run_start := index
		for index < len(ordered) && ordered[index].role == "tool" {
			index += 1
		}
		run := ordered[run_start:index]
		positions := make([]int, len(run), context.temp_allocator)
		resolved := true
		for message, run_index in run {
			positions[run_index] = -1
			for call, call_index in call_ids {
				if call.id != "" && call.id == message.tool_call_id {
					positions[run_index] = call_index
					break
				}
			}
			if positions[run_index] < 0 || message.tool_call_id == "" {
				resolved = false
			}
		}
		if resolved {
			Positioned :: struct {
				position: int,
				message:  Message,
			}
			items := make([]Positioned, len(run), context.temp_allocator)
			for message, run_index in run {
				items[run_index] = {positions[run_index], message}
			}
			slice.stable_sort_by(items, proc(a, b: Positioned) -> bool {
				return a.position < b.position
			})
			for item, run_index in items {
				run[run_index] = item.message
			}
		}
	}
	return ordered
}

// render_lfm3 follows the LFM3 template: BOS, one system turn that holds the
// system prompt and the tool list, ChatML turns, tool results wrapped in
// `<tool_response>`, and thinking kept only after the last user turn unless
// preserve_thinking is on.
@(private)
render_lfm3 :: proc(renderer: ^Renderer, messages: []Message, tools: []Value, options: Template_Options) -> (thinking: bool, failure: string) {
	preserve := options.preserve_thinking.? or_else false
	enable := options.enable_thinking.? or_else true
	if options.reasoning_effort != "" {
		return false, "this model does not take reasoning_effort; use enable_thinking"
	}
	literal(renderer, options.bos)

	messages := messages
	system_message: ^Message
	if len(messages) > 0 && messages[0].role == "system" {
		system_message = &messages[0]
		messages = messages[1:]
	}
	tool_lines := 0
	for tool in tools {
		function := tool_function(tool)
		if lfm3_deferred(tool) || lfm3_deferred(function) {
			continue
		}
		tool_lines += 1
	}
	has_system_text := system_message != nil && system_message.text != ""
	if has_system_text || tool_lines > 0 {
		literal(renderer, "<|im_start|>system\n")
		if has_system_text {
			lfm3_content(renderer, system_message^)
		}
		if tool_lines > 0 {
			literal(renderer, has_system_text ? "\n\n<tools>\n" : "<tools>\n")
			written := 0
			for tool in tools {
				function := tool_function(tool)
				if lfm3_deferred(tool) || lfm3_deferred(function) {
					continue
				}
				if written > 0 {
					literal(renderer, "\n")
				}
				written += 1
				members, _ := function.(Object)
				kept := make([dynamic]Member, context.temp_allocator)
				for member in members {
					if member.key != "defer_loading" {
						append(&kept, member)
					}
				}
				data_json(renderer, Object(kept[:]))
			}
			literal(renderer, "\n</tools>")
		}
		literal(renderer, "<|im_end|>\n")
	}

	last_user := -1
	for message, index in messages {
		if message.role == "user" {
			last_user = index
		}
	}
	pending: [dynamic]string
	pending.allocator = context.temp_allocator
	for message, index in messages {
		if message.role == "tool" {
			items := lfm3_tool_items(message)
			next := index + 1 < len(messages) ? &messages[index + 1] : nil
			if next != nil && next.role == "tool" && message.tool_call_id != "" && next.tool_call_id == message.tool_call_id {
				append(&pending, ..items)
				continue
			}
			literal(renderer, "<|im_start|>tool\n")
			if len(pending) > 0 {
				append(&pending, ..items)
				lfm3_tool_response_items(renderer, pending[:])
				clear(&pending)
			} else if message.content_kind == .Parts {
				lfm3_tool_response_items(renderer, items)
			} else if strings.contains(message.text, "<tool_response>") {
				data(renderer, message.text)
			} else {
				literal(renderer, "<tool_response>\n")
				data(renderer, message.text)
				literal(renderer, "\n</tool_response>")
			}
			literal(renderer, "<|im_end|>\n")
			continue
		}
		literal(renderer, "<|im_start|>")
		literal(renderer, message.role)
		literal(renderer, "\n")
		if message.role != "assistant" {
			lfm3_content(renderer, message)
			literal(renderer, "<|im_end|>\n")
			continue
		}
		keep := preserve || index > last_user
		content := message.text
		thinking_text, has_thinking := message.reasoning[.Thinking].?
		if !has_thinking {
			thinking_text, has_thinking = message.reasoning[.Reasoning].?
		}
		if !has_thinking {
			thinking_text, has_thinking = message.reasoning[.Reasoning_Content].?
		}
		if has_thinking && keep {
			literal(renderer, "<think>")
			data(renderer, thinking_text)
			literal(renderer, "</think>")
		} else if keep && !(message.content_kind == .Text && strings.contains(content, "</think>")) {
			if !options.omit_think {
				literal(renderer, "<think></think>")
			}
		}
		if !keep {
			if at := strings.last_index(content, "</think>"); at >= 0 {
				content = strings.trim_space(content[at + len("</think>"):])
			}
			if !options.omit_think {
				literal(renderer, "<think></think>")
			}
		}
		CONTINUE_TAG :: "CONTINUE_FINAL_MESSAGE_TAG "
		continued := strings.has_suffix(content, CONTINUE_TAG)
		if continued {
			content = content[:len(content) - len(CONTINUE_TAG)]
		}
		data(renderer, content)
		for call, call_index in message.tool_calls {
			if call_index > 0 {
				literal(renderer, "\n\n")
			}
			literal(renderer, "<tool_call>\n<function=")
			data(renderer, call.name)
			literal(renderer, ">\n")
			if arguments, is_object := call.arguments.(Object); is_object {
				for member in arguments {
					literal(renderer, "<parameter=")
					data(renderer, member.key)
					literal(renderer, ">\n")
					lfm3_render_value(renderer, member.value)
					literal(renderer, "\n</parameter>\n")
				}
			}
			literal(renderer, "</function>\n</tool_call>")
		}
		if continued {
			data(renderer, CONTINUE_TAG)
		}
		literal(renderer, "<|im_end|>\n")
	}
	literal(renderer, "<|im_start|>assistant\n")
	if options.omit_think {
		return false, ""
	}
	if enable {
		literal(renderer, "<think>")
		return true, ""
	}
	literal(renderer, "<think></think>")
	return false, ""
}

// lfm3_content prints a message's content. Text-only content is one data
// range, as before. Image and audio parts print the template's markers and
// record their payloads; text parts stay data.
@(private)
lfm3_content :: proc(renderer: ^Renderer, message: Message) {
	has_media := false
	for part in message.parts {
		if part.kind == .Audio_Data || part.kind == .Image_Data_URI {
			has_media = true
			break
		}
	}
	if !has_media {
		data(renderer, message.text)
		return
	}
	for part in message.parts {
		switch part.kind {
		case .Text:
			data(renderer, part.text)
		case .Audio_Data:
			literal(renderer, LFM3_AUDIO_MARKER)
			append(&renderer.audios, part.audio_data)
		case .Image_Data_URI:
			literal(renderer, "<|vision_start|>" + LFM3_IMAGE_MARKER + "<|vision_end|>")
			append(&renderer.images, part.image_url)
		}
	}
}

@(private)
lfm3_deferred :: proc(value: Value) -> bool {
	deferred, has := json_get(value, "defer_loading")
	if !has {
		return false
	}
	switch v in deferred {
	case bool:
		return v
	case string:
		return v != ""
	case Number:
		return string(v) != "0" && string(v) != "0.0"
	case Array:
		return len(v) > 0
	case Object:
		return len(v) > 0
	case nil, Null:
	}
	return false
}

// lfm3_tool_items lists the text items of a tool result the way the template's
// merge step sees them: an empty string result has no items.
@(private)
lfm3_tool_items :: proc(message: Message) -> []string {
	switch message.content_kind {
	case .Text:
		if message.text == "" {
			return nil
		}
		items := make([]string, 1, context.temp_allocator)
		items[0] = message.text
		return items
	case .Parts:
		items := make([]string, len(message.parts), context.temp_allocator)
		for part, index in message.parts {
			items[index] = part.text
		}
		return items
	case .None:
	}
	return nil
}

@(private)
lfm3_tool_response_items :: proc(renderer: ^Renderer, items: []string) {
	literal(renderer, "<tool_response>\n")
	for item, index in items {
		if index > 0 {
			literal(renderer, "\n")
		}
		data(renderer, item)
	}
	literal(renderer, "\n</tool_response>")
}

// lfm3_render_value prints an argument as the template's render_value macro:
// strings as written, booleans and null in JSON spelling, containers as JSON.
@(private)
lfm3_render_value :: proc(renderer: ^Renderer, value: Value) {
	switch v in value {
	case string:
		data(renderer, v)
	case bool:
		data(renderer, v ? "true" : "false")
	case nil, Null:
		data(renderer, "null")
	case Number:
		data(renderer, string(v))
	case Array, Object:
		data_json(renderer, value)
	}
}

// LFM3_AUDIO_MARKER is the placeholder token the multimodal layer expands into
// the encoder's rows.
LFM3_AUDIO_MARKER :: "<|audio|>"

// LFM3_IMAGE_MARKER is the placeholder token the vision encoder rows replace.
LFM3_IMAGE_MARKER :: "<|image|>"

// Asr_Style picks which ASR prompt render_lfm3_asr builds.
Asr_Style :: enum u8 {
	// Transcription is what llama.cpp's `/v1/audio/transcriptions` sends: the
	// regular chat template with system "Perform ASR[ in <Language>]." and a
	// user turn holding the optional prompt text and then `<|audio|>`.
	Transcription,
	// Live is the GGUF's `chat_template.asr`: BOS, system "Perform live ASR.",
	// and the assistant header. It carries no audio marker; the streaming
	// caller appends the audio rows after the header.
	Live,
}

// render_lfm3_asr renders an ASR prompt for LFM3-Audio. `language` is an
// optional code or name and `context` optional user text placed before the
// audio; both are request data. Transcription fills Prompt.audios with
// `audio`. The generation prompt has no `<think>` opener: the audio GGUF's
// template has none.
render_lfm3_asr :: proc(
	style: Asr_Style,
	bos: string,
	audio: string,
	language := "",
	context_text := "",
	allocator := context.allocator,
) -> Prompt {
	context.allocator = allocator
	renderer := Renderer {
		builder = strings.builder_make(),
		data    = make([dynamic]Span),
	}
	literal(&renderer, bos)
	switch style {
	case .Live:
		literal(&renderer, "<|im_start|>system\nPerform live ASR.<|im_end|>\n<|im_start|>assistant\n")
	case .Transcription:
		literal(&renderer, "<|im_start|>system\nPerform ASR")
		if language != "" {
			literal(&renderer, " in ")
			name := lfm3_language_name(language)
			if name != "" {
				literal(&renderer, name)
			} else {
				data(&renderer, language)
			}
		}
		literal(&renderer, ".<|im_end|>\n<|im_start|>user\n")
		data(&renderer, context_text)
		literal(&renderer, LFM3_AUDIO_MARKER)
		append(&renderer.audios, audio)
		literal(&renderer, "<|im_end|>\n<|im_start|>assistant\n")
	}
	return Prompt{text = strings.to_string(renderer.builder), data = renderer.data[:], audios = renderer.audios[:]}
}

// render_lfm3_tts renders the GGUF's `tokenizer.chat_template.tts` prompt for
// LFM3-Audio: BOS, a system turn naming the language and voice, the user text
// and the assistant turn ending with `<|audio_start|>`. `voice` is "male" or
// "female" (anything else speaks as female); `language` is a code such as
// "en", "en-gb" or "fr". The user text is data so it cannot inject control
// tokens.
render_lfm3_tts :: proc(
	bos, text: string,
	language := "en",
	voice := "female",
	allocator := context.allocator,
) -> Prompt {
	context.allocator = allocator
	renderer := Renderer {
		builder = strings.builder_make(),
		data    = make([dynamic]Span),
	}
	literal(&renderer, bos)
	literal(&renderer, "<|im_start|>system\nPerform TTS in ")
	name := lfm3_tts_language_name(language)
	if name != "" {
		literal(&renderer, name)
	} else if language != "" {
		data(&renderer, language)
	} else {
		literal(&renderer, "American English")
	}
	literal(&renderer, " using a ")
	literal(&renderer, strings.equal_fold(voice, "male") ? "male" : "female")
	literal(&renderer, " voice.<|im_end|>\n<|im_start|>user\n")
	data(&renderer, text)
	literal(&renderer, "<|im_end|>\n<|im_start|>assistant\n<|audio_start|>")
	return Prompt{text = strings.to_string(renderer.builder), data = renderer.data[:]}
}

// lfm3_tts_language_name maps a language code to the TTS prompt name, or ""
// for an unknown code. English splits into its American and British locales.
@(private)
lfm3_tts_language_name :: proc(code: string) -> string {
	lower := strings.to_lower(strings.trim_space(code), context.temp_allocator)
	switch lower {
	case "en", "en-us", "en_us":
		return "American English"
	case "en-gb", "en_gb":
		return "British English"
	case:
		return lfm3_language_name(lower)
	}
}

// lfm3_language_name maps an ISO code to the name the LFM3-Audio prompts use,
// or "" for an unknown code.
@(private)
lfm3_language_name :: proc(code: string) -> string {
	lower := strings.to_lower(code, context.temp_allocator)
	switch lower {
	case "ar": return "Arabic"
	case "da": return "Danish"
	case "de": return "German"
	case "el": return "Greek"
	case "en": return "English"
	case "es": return "Spanish"
	case "fi": return "Finnish"
	case "fr": return "French"
	case "he": return "Hebrew"
	case "it": return "Italian"
	case "ja": return "Japanese"
	case "ko": return "Korean"
	case "nl": return "Dutch"
	case "pl": return "Polish"
	case "pt": return "Portuguese"
	case "sv": return "Swedish"
	case "tr": return "Turkish"
	case "zh": return "Chinese"
	}
	return ""
}
