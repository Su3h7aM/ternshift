package chat

import "core:fmt"
import "core:slice"
import "core:strings"

// The Inkling-2 chat syntax. Every message is a role token, an optional name,
// one content token and the text, closed by `<|end_message|>`. A message with
// several parts repeats the role token for each part. An assistant turn ends
// with `<|content_model_end_sampling|>`, which is also the model's EOS.
INKLING2_MESSAGE_USER :: "<|message_user|>"
INKLING2_MESSAGE_MODEL :: "<|message_model|>"
INKLING2_MESSAGE_SYSTEM :: "<|message_system|>"
INKLING2_MESSAGE_TOOL :: "<|message_tool|>"
INKLING2_CONTENT_TEXT :: "<|content_text|>"
INKLING2_CONTENT_IMAGE :: "<|content_image|>"
INKLING2_IMAGE_PAD :: "<|unused_200054|>"
INKLING2_CONTENT_THINKING :: "<|content_thinking|>"
INKLING2_CONTENT_XML :: "<|content_xml|>"
INKLING2_CONTENT_TOOL_JSON :: "<|content_invoke_tool_json|>"
INKLING2_END_MESSAGE :: "<|end_message|>"
INKLING2_END_SAMPLING :: "<|content_model_end_sampling|>"

// INKLING2_TAGS lists every Inkling-2 control token the output parser reads.
// They are control tokens, so a server must decode them by spelling.
INKLING2_TAGS :: [?]string {
	INKLING2_MESSAGE_USER,
	INKLING2_MESSAGE_MODEL,
	INKLING2_MESSAGE_SYSTEM,
	INKLING2_MESSAGE_TOOL,
	INKLING2_CONTENT_TEXT,
	INKLING2_CONTENT_THINKING,
	INKLING2_CONTENT_XML,
	INKLING2_CONTENT_TOOL_JSON,
	INKLING2_END_MESSAGE,
	INKLING2_END_SAMPLING,
}

// template_detect names the template a GGUF `tokenizer.chat_template` source
// belongs to, for families the model architecture alone does not settle.
template_detect :: proc(source: string) -> (template: Template, ok: bool) {
	if strings.contains(source, INKLING2_MESSAGE_USER) &&
	   strings.contains(source, INKLING2_CONTENT_TEXT) &&
	   strings.contains(source, INKLING2_END_SAMPLING) {
		return .Inkling2, true
	}
	return {}, false
}

// inkling2_effort returns the thinking effort level the template prints for
// a request. `enable_thinking` false is effort none.
@(private)
inkling2_effort :: proc(options: Template_Options) -> (level: string, failure: string) {
	effort := strings.trim_space(options.reasoning_effort)
	if enabled, has := options.enable_thinking.?; has {
		if enabled && effort == "none" {
			return "", "enable_thinking true conflicts with reasoning_effort none"
		}
		if !enabled {
			if effort != "" && effort != "none" {
				return "", fmt.aprintf("enable_thinking false conflicts with reasoning_effort %s", effort)
			}
			effort = "none"
		}
	}
	switch effort {
	case "", "high":
		return "0.9", ""
	case "none":
		return "0", ""
	case "minimal":
		return "0.1", ""
	case "low":
		return "0.2", ""
	case "medium":
		return "0.7", ""
	case "xhigh", "max":
		return "0.99", ""
	}
	return "", fmt.aprintf("unsupported reasoning_effort %q: use none, minimal, low, medium, high, xhigh or max", effort)
}

// render_inkling2 follows the Inkling-2 template: the tool declarations as
// one sorted JSON system message, the thinking effort before the first
// message that is not a system message, and one message per content part.
// The template has no generation prompt: the model opens its own turn with
// `<|message_model|>`. It knows no developer role, which is read as system.
@(private)
render_inkling2 :: proc(renderer: ^Renderer, messages: []Message, tools: []Value, options: Template_Options) -> (thinking: bool, failure: string) {
	effort, effort_failure := inkling2_effort(options)
	if effort_failure != "" {
		return false, effort_failure
	}
	if len(tools) > 0 {
		specs := make([]Value, len(tools), context.temp_allocator)
		for tool, index in tools {
			function := tool_function(tool)
			description: Value = string("")
			if value, has := json_get(function, "description"); has && json_truthy(value) {
				description = value
			}
			name, _ := json_get(function, "name")
			parameters: Value = Object{}
			if value, has := json_get(function, "parameters"); has && json_truthy(value) {
				parameters = value
			}
			kind: Value = string("function")
			if value, has := json_get(tool, "type"); has && json_truthy(value) {
				kind = value
			}
			members := make([]Member, 4, context.temp_allocator)
			members[0] = {"description", description}
			members[1] = {"name", name}
			members[2] = {"parameters", parameters}
			members[3] = {"type", kind}
			specs[index] = Object(members)
		}
		builder := strings.builder_make(context.temp_allocator)
		json_write_sorted(&builder, Array(specs))
		literal(renderer, INKLING2_MESSAGE_SYSTEM)
		literal(renderer, "tool_declare")
		literal(renderer, INKLING2_CONTENT_XML)
		data(renderer, strings.to_string(builder))
		literal(renderer, INKLING2_END_MESSAGE)
	}

	effort_emitted := false
	for message in messages {
		role := message.role == "developer" ? "system" : message.role
		if !effort_emitted && role != "system" {
			inkling2_effort_message(renderer, effort)
			effort_emitted = true
		}
		role_token: string
		switch role {
		case "user":
			role_token = INKLING2_MESSAGE_USER
		case "assistant":
			role_token = INKLING2_MESSAGE_MODEL
		case "system":
			role_token = INKLING2_MESSAGE_SYSTEM
		case "tool":
			role_token = INKLING2_MESSAGE_TOOL
		case:
			return false, fmt.aprintf("unsupported message role %q", message.role)
		}
		name := ""
		switch role {
		case "tool":
			name = message.name
			if name == "" && message.tool_call_id != "" {
				// As the template does: the last call with this id names the tool.
				for previous in messages {
					if previous.role != "assistant" {
						continue
					}
					for call in previous.tool_calls {
						if call.id == message.tool_call_id {
							name = call.name
						}
					}
				}
			}
		case "assistant":
			name = message.name
		}

		reasoning := ""
		if role == "assistant" {
			reasoning = inkling2_reasoning(message)
		}
		if reasoning != "" {
			inkling2_part(renderer, role_token, name, INKLING2_CONTENT_THINKING, reasoning)
		}
		switch message.content_kind {
		case .Text:
			skip := message.text == "" && role == "assistant" && (len(message.tool_calls) > 0 || reasoning != "")
			if !skip {
				inkling2_part(renderer, role_token, name, INKLING2_CONTENT_TEXT, message.text)
			}
		case .Parts:
			for part in message.parts {
				switch part.kind {
				case .Text:
					inkling2_part(renderer, role_token, name, INKLING2_CONTENT_TEXT, part.text)
				case .Image_Data_URI:
					if role != "user" && role != "tool" {
						return false, "Inkling-2 accepts image_url only in user and tool messages"
					}
					literal(renderer, role_token)
					data(renderer, name)
					literal(renderer, INKLING2_CONTENT_IMAGE + INKLING2_IMAGE_PAD + INKLING2_END_MESSAGE)
					append(&renderer.images, part.image_url)
				case .Audio_Data:
					return false, "input_audio requires the LFM3 template"
				}
			}
		case .None:
		}
		if role != "assistant" {
			continue
		}
		for call in message.tool_calls {
			if message.name != "" && message.name != call.name {
				return false, fmt.aprintf("assistant name %s does not match its tool call %s", message.name, call.name)
			}
			literal(renderer, INKLING2_MESSAGE_MODEL)
			data(renderer, call.name)
			literal(renderer, INKLING2_CONTENT_TOOL_JSON)
			literal(renderer, `{"name":`)
			data(renderer, json_to_string(call.name, .Compact, context.temp_allocator))
			literal(renderer, `,"args":{`)
			if arguments, is_object := call.arguments.(Object); is_object {
				for member, index in sorted_members(arguments) {
					if index > 0 {
						literal(renderer, ",")
					}
					data(renderer, json_to_string(member.key, .Compact, context.temp_allocator))
					literal(renderer, ":")
					data(renderer, json_to_string(member.value, .Compact, context.temp_allocator))
				}
			}
			literal(renderer, "}}")
			literal(renderer, INKLING2_END_MESSAGE)
		}
		literal(renderer, INKLING2_END_SAMPLING)
	}
	if !effort_emitted {
		inkling2_effort_message(renderer, effort)
	}
	return false, ""
}

@(private)
inkling2_effort_message :: proc(renderer: ^Renderer, level: string) {
	literal(renderer, INKLING2_MESSAGE_SYSTEM)
	literal(renderer, INKLING2_CONTENT_TEXT)
	literal(renderer, "Thinking effort level: ")
	literal(renderer, level)
	literal(renderer, INKLING2_END_MESSAGE)
}

// inkling2_part writes one message part: the role token and name, the content
// token, the text and the end of the message.
@(private)
inkling2_part :: proc(renderer: ^Renderer, role_token, name, content_token, text: string) {
	literal(renderer, role_token)
	data(renderer, name)
	literal(renderer, content_token)
	data(renderer, text)
	literal(renderer, INKLING2_END_MESSAGE)
}

// inkling2_reasoning returns an assistant turn's earlier thinking. The
// template reads `reasoning_content`; `reasoning` is taken when it is unset.
@(private)
inkling2_reasoning :: proc(message: Message) -> string {
	if text, has := message.reasoning[.Reasoning_Content].?; has {
		return text
	}
	return message.reasoning[.Reasoning].? or_else ""
}

// json_truthy reports whether Jinja treats `value` as true.
@(private)
json_truthy :: proc(value: Value) -> bool {
	switch v in value {
	case nil, Null:
		return false
	case bool:
		return v
	case Number:
		number, ok := json_number_f64(v)
		return !ok || number != 0
	case string:
		return v != ""
	case Array:
		return len(v) > 0
	case Object:
		return len(v) > 0
	}
	return false
}

// sorted_members returns the members of `object` sorted by key, a later
// duplicate key replacing an earlier one, as a Python dict holds them.
@(private)
sorted_members :: proc(object: Object) -> []Member {
	members := make([dynamic]Member, 0, len(object), context.temp_allocator)
	for member in object {
		replaced := false
		for &kept in members {
			if kept.key == member.key {
				kept.value = member.value
				replaced = true
				break
			}
		}
		if !replaced {
			append(&members, member)
		}
	}
	slice.sort_by(members[:], proc(a, b: Member) -> bool {
		return a.key < b.key
	})
	return members[:]
}

// json_write_sorted writes `value` as compact JSON with every object's keys
// sorted, as Python's json.dumps with sort_keys does. Byte order of UTF-8
// keys is code point order, which is what Python sorts by.
@(private)
json_write_sorted :: proc(builder: ^strings.Builder, value: Value) {
	#partial switch v in value {
	case Array:
		strings.write_byte(builder, '[')
		for item, index in v {
			if index > 0 {
				strings.write_byte(builder, ',')
			}
			json_write_sorted(builder, item)
		}
		strings.write_byte(builder, ']')
	case Object:
		strings.write_byte(builder, '{')
		for member, index in sorted_members(v) {
			if index > 0 {
				strings.write_byte(builder, ',')
			}
			json_write_string(builder, member.key)
			strings.write_byte(builder, ':')
			json_write_sorted(builder, member.value)
		}
		strings.write_byte(builder, '}')
	case:
		json_write(builder, value)
	}
}

// Inkling2_State is where an Inkling-2 parser stands in the output: between
// messages, reading the name after `<|message_model|>`, inside one kind of
// content, or past `<|content_model_end_sampling|>`.
Inkling2_State :: enum u8 {
	Between,
	Head,
	Thinking,
	Text,
	Tool,
	Done,
}

// INKLING2_HEAD_MARKERS are the tokens that start or end a message.
@(private)
INKLING2_HEAD_MARKERS :: [?]string {
	INKLING2_MESSAGE_MODEL,
	INKLING2_CONTENT_THINKING,
	INKLING2_CONTENT_TEXT,
	INKLING2_CONTENT_TOOL_JSON,
	INKLING2_END_MESSAGE,
	INKLING2_END_SAMPLING,
}

// INKLING2_BODY_MARKERS end a message's content. A new `<|message_model|>`
// ends it too when the model left out `<|end_message|>`.
@(private)
INKLING2_BODY_MARKERS :: [?]string{INKLING2_END_MESSAGE, INKLING2_END_SAMPLING, INKLING2_MESSAGE_MODEL}

// inkling2_step parses the Inkling-2 output held in `parser.pending` into
// `out`. The model writes each part of its answer as its own message:
//
//	<|message_model|><|content_thinking|>...<|end_message|>
//	<|message_model|><|content_text|>...<|end_message|>
//	<|message_model|>NAME<|content_invoke_tool_json|>{"name":...,"args":{...}}<|end_message|>
//	<|content_model_end_sampling|>
//
// Thinking goes to reasoning, text to content and each JSON call to a tool
// call. Text that may still become a token is held until the next feed.
@(private)
inkling2_step :: proc(parser: ^Output_Parser, out: ^Delta_Builder, final: bool) {
	for {
		text := strings.to_string(parser.pending)
		consumed, progressed := inkling2_advance(parser, out, text, final)
		if consumed > 0 {
			rest := strings.clone(text[consumed:], context.temp_allocator)
			strings.builder_reset(&parser.pending)
			strings.write_string(&parser.pending, rest)
		}
		if !progressed {
			break
		}
	}
}

// inkling2_advance reads `text` in the parser's current state and reports how
// many bytes it used and whether the state moved on.
@(private)
inkling2_advance :: proc(parser: ^Output_Parser, out: ^Delta_Builder, text: string, final: bool) -> (consumed: int, progressed: bool) {
	switch parser.inkling {
	case .Done:
		return len(text), false
	case .Between, .Head:
		markers := INKLING2_HEAD_MARKERS
		at, marker := inkling2_find(text, markers[:])
		if at < 0 {
			if parser.inkling == .Head {
				if !final {
					return 0, false
				}
				// A header that never reached its content token is text.
				content_emit(parser, out, text)
				parser.inkling = .Between
				return len(text), false
			}
			keep := final ? 0 : inkling2_hold(text, markers[:])
			content_emit(parser, out, text[:len(text) - keep])
			return len(text) - keep, false
		}
		if parser.inkling == .Head {
			parser.inkling_name = strings.clone(strings.trim_space(text[:at]))
		} else {
			// Text outside any message is content.
			content_emit(parser, out, text[:at])
			parser.inkling_name = ""
		}
		switch marker {
		case INKLING2_MESSAGE_MODEL:
			parser.inkling = .Head
		case INKLING2_CONTENT_THINKING:
			parser.inkling = .Thinking
		case INKLING2_CONTENT_TEXT:
			parser.inkling = .Text
		case INKLING2_CONTENT_TOOL_JSON:
			parser.inkling = .Tool
		case INKLING2_END_SAMPLING:
			parser.inkling = .Done
		case:
			parser.inkling = .Between
		}
		return at + len(marker), true
	case .Thinking, .Text, .Tool:
		markers := INKLING2_BODY_MARKERS
		at, marker := inkling2_find(text, markers[:])
		end := at >= 0 ? at : len(text)
		if at < 0 && !final {
			// A call is parsed whole, so its JSON waits for the end token.
			if parser.inkling == .Tool {
				return 0, false
			}
			end = len(text) - inkling2_hold(text, markers[:])
		}
		body := text[:end]
		switch parser.inkling {
		case .Thinking:
			if parser.raw_reasoning {
				content_emit(parser, out, body)
			} else {
				channel_emit(&parser.reasoning, &out.reasoning, body)
			}
		case .Text:
			content_emit(parser, out, body)
		case .Tool:
			inkling2_emit_call(parser, out, body)
		case .Between, .Head, .Done:
		}
		if at < 0 {
			if final {
				parser.inkling = .Between
			}
			return end, false
		}
		switch marker {
		case INKLING2_MESSAGE_MODEL:
			parser.inkling = .Head
		case INKLING2_END_SAMPLING:
			parser.inkling = .Done
		case:
			parser.inkling = .Between
		}
		return at + len(marker), true
	}
	return 0, false
}

// inkling2_find returns the first of `markers` in `text`, or -1.
@(private)
inkling2_find :: proc(text: string, markers: []string) -> (at: int, marker: string) {
	at = -1
	for candidate in markers {
		if index := strings.index(text, candidate); index >= 0 && (at < 0 || index < at) {
			at, marker = index, candidate
		}
	}
	return
}

// inkling2_hold returns how many bytes at the end of `text` may still become
// one of `markers`.
@(private)
inkling2_hold :: proc(text: string, markers: []string) -> int {
	keep := 0
	for marker in markers {
		keep = max(keep, partial_suffix(text, marker))
	}
	return keep
}

// inkling2_emit_call adds the call in one `<|content_invoke_tool_json|>`
// message, or passes its text on as content when the request had no tools or
// the JSON does not hold a call.
@(private)
inkling2_emit_call :: proc(parser: ^Output_Parser, out: ^Delta_Builder, body: string) {
	if parser.parse_tools {
		if call, ok := inkling2_parse_call(body, parser.inkling_name); ok {
			append(&parser.calls, call)
			append(&out.calls, call)
			// Whitespace before a call is a separator, not content.
			strings.builder_reset(&parser.content.whitespace)
			return
		}
	}
	content_emit(parser, out, body)
}

// inkling2_parse_call reads `{"name":...,"args":{...}}`. The name after
// `<|message_model|>` stands in when the JSON names no function.
@(private)
inkling2_parse_call :: proc(body, header_name: string) -> (call: Output_Call, ok: bool) {
	value := json_parse(strings.trim_space(body)) or_return
	if _, is_obj := value.(Object); !is_obj {
		return {}, false
	}
	name, _ := json_get_string(value, "name")
	if name == "" {
		name = header_name
	}
	if name == "" {
		return {}, false
	}
	arguments, has_arguments := json_get(value, "args")
	if !has_arguments {
		arguments, _ = json_get(value, "arguments")
	}
	#partial switch v in arguments {
	case Object:
		call.arguments = json_to_string(v)
	case nil, Null:
		call.arguments = "{}"
	case:
		return {}, false
	}
	call.name = strings.clone(name)
	call.id = new_call_id()
	return call, true
}
