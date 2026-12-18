package chat

import "core:fmt"
import "core:strings"

// Content_Kind records how a message carried its content, because templates
// treat a missing content, a string and a list of parts differently.
Content_Kind :: enum u8 {
	None,
	Text,
	Parts,
}

Content_Part_Kind :: enum u8 {
	Text,
	Image_Data_URI,
	// Audio_Data is an `input_audio` part: base64 bytes and their format.
	Audio_Data,
}

Content_Part :: struct {
	kind:         Content_Part_Kind,
	text:         string,
	image_url:    string,
	// audio_data is the base64 payload of an Audio_Data part, audio_format its
	// lower-case container name. Only "wav" is accepted today.
	audio_data:   string,
	audio_format: string,
}

// Message preserves ordered parts and joins just the text for text-only callers.
Message :: struct {
	role:          string,
	// name is the message's `name`: Inkling-2 prints it after the role.
	name:          string,
	content_kind:  Content_Kind,
	text:          string,
	parts:         []Content_Part,
	// reasoning holds an earlier turn's thinking from each field the client
	// set; a null field is present and empty. The templates differ in which
	// field they prefer.
	reasoning:     [Reasoning_Field]Maybe(string),
	tool_calls:    []Tool_Call,
	tool_call_id:  string,
}

// Reasoning_Field names the message fields that carry earlier thinking.
Reasoning_Field :: enum u8 {
	Reasoning_Content,
	Reasoning,
	Thinking,
}

// Tool_Call is one function call. `arguments` is the decoded argument object,
// or nil when the call had none.
Tool_Call :: struct {
	id:        string,
	name:      string,
	arguments: Value,
}

// Tool_Choice is the request's `tool_choice`. A named function choice is
// treated as `Required`.
Tool_Choice :: enum u8 {
	Auto,
	None,
	Required,
}

// Sampling holds the sampling fields a request set. Absent fields keep the
// server defaults.
Sampling :: struct {
	temperature:    Maybe(f32),
	top_p:          Maybe(f32),
	top_k:          Maybe(i32),
	repeat_penalty: Maybe(f32),
	seed:           Maybe(u64),
}

// Request is a validated `/v1/chat/completions` or `/v1/completions` body.
// For a text completion `prompt` is set and `messages` is empty.
Request :: struct {
	model:             string,
	messages:          []Message,
	prompt:            string,
	tools:             []Value,
	tool_choice:       Tool_Choice,
	sampling:          Sampling,
	// max_tokens is -1 when the request set no limit.
	max_tokens:        int,
	stop:              []string,
	stream:            bool,
	include_usage:     bool,
	// The template switches clients pass at the top level or inside
	// `chat_template_kwargs`, as llama.cpp accepts them.
	enable_thinking:   Maybe(bool),
	reasoning_effort:  string,
	preserve_thinking: Maybe(bool),
	// reasoning_format "none" leaves thinking in `content`.
	reasoning_raw:     bool,
}

// MAX_STOP_STRINGS bounds the `stop` list.
MAX_STOP_STRINGS :: 16

// request_parse validates a chat completion body (`chat` true) or a text
// completion body. Every string in the result is allocated with `allocator`.
// On failure `failure` explains the problem for a 400 response.
request_parse :: proc(body: string, chat: bool, allocator := context.allocator) -> (request: Request, failure: string) {
	context.allocator = allocator
	root, ok := json_parse(body)
	if !ok {
		return {}, "the request body is not valid JSON"
	}
	if _, is_object := root.(Object); !is_object {
		return {}, "the request body must be a JSON object"
	}
	request.max_tokens = -1
	if model, has_model := json_get_string(root, "model"); has_model {
		request.model = model
	}

	if chat {
		messages_value, has_messages := json_get(root, "messages")
		messages, is_array := messages_value.(Array)
		if !has_messages || !is_array || len(messages) == 0 {
			return {}, "`messages` must be a non-empty array"
		}
		parsed := make([]Message, len(messages))
		for item, index in messages {
			message, message_failure := message_parse(item, index)
			if message_failure != "" {
				return {}, message_failure
			}
			parsed[index] = message
		}
		request.messages = parsed
	} else {
		prompt_value, _ := json_get(root, "prompt")
		#partial switch prompt in prompt_value {
		case string:
			request.prompt = prompt
		case Array:
			if len(prompt) != 1 {
				return {}, "`prompt` must be a string or an array with one string"
			}
			text, is_text := prompt[0].(string)
			if !is_text {
				return {}, "`prompt` must be a string or an array with one string"
			}
			request.prompt = text
		case:
			return {}, "`prompt` must be a string"
		}
	}

	if tools_value, has_tools := json_get(root, "tools"); has_tools && !json_is_null(tools_value) {
		tools, is_array := tools_value.(Array)
		if !is_array {
			return {}, "`tools` must be an array"
		}
		for tool, index in tools {
			if _, is_object := tool.(Object); !is_object {
				return {}, fmt.aprintf("tools[%d] must be an object", index)
			}
			if tool_name(tool) == "" {
				return {}, fmt.aprintf("tools[%d] has no function name", index)
			}
		}
		request.tools = ([]Value)(tools)
	}
	if choice_value, has_choice := json_get(root, "tool_choice"); has_choice {
		#partial switch choice in choice_value {
		case string:
			switch choice {
			case "auto":
				request.tool_choice = .Auto
			case "none":
				request.tool_choice = .None
			case "required":
				request.tool_choice = .Required
			case:
				return {}, "`tool_choice` must be auto, none, required or a function"
			}
		case Object:
			request.tool_choice = .Required
		}
	}

	sampling_failure: string
	request.sampling.temperature, sampling_failure = optional_f32(root, "temperature", 0, 100)
	if sampling_failure != "" {
		return {}, sampling_failure
	}
	request.sampling.top_p, sampling_failure = optional_f32(root, "top_p", 0, 1)
	if sampling_failure != "" {
		return {}, sampling_failure
	}
	request.sampling.repeat_penalty, sampling_failure = optional_f32(root, "repeat_penalty", 0, 100)
	if sampling_failure != "" {
		return {}, sampling_failure
	}
	top_k: Maybe(f32)
	top_k, sampling_failure = optional_f32(root, "top_k", -1, 1 << 30)
	if sampling_failure != "" {
		return {}, sampling_failure
	}
	if k, has_k := top_k.?; has_k {
		request.sampling.top_k = i32(k)
	}
	if seed_value, has_seed := json_get(root, "seed"); has_seed && !json_is_null(seed_value) {
		number, is_number := json_number_f64(seed_value)
		if !is_number {
			return {}, "`seed` must be a number"
		}
		request.sampling.seed = u64(i64(number))
	}

	for key in ([]string{"max_completion_tokens", "max_tokens", "n_predict"}) {
		value, has := json_get(root, key)
		if !has || json_is_null(value) {
			continue
		}
		number, is_number := json_number_f64(value)
		if !is_number || number < -1 || number != f64(int(number)) {
			return {}, fmt.aprintf("`%s` must be an integer", key)
		}
		if number >= 0 {
			request.max_tokens = int(number)
		}
		break
	}

	if stop_value, has_stop := json_get(root, "stop"); has_stop {
		stops := make([dynamic]string)
		#partial switch stop in stop_value {
		case string:
			if stop != "" {
				append(&stops, stop)
			}
		case Array:
			if len(stop) > MAX_STOP_STRINGS {
				return {}, fmt.aprintf("`stop` holds at most %d strings", MAX_STOP_STRINGS)
			}
			for item in stop {
				text, is_text := item.(string)
				if !is_text {
					return {}, "`stop` must be a string or an array of strings"
				}
				if text != "" {
					append(&stops, text)
				}
			}
		case Null:
		case:
			return {}, "`stop` must be a string or an array of strings"
		}
		request.stop = stops[:]
	}

	if stream, has_stream := json_get(root, "stream"); has_stream {
		request.stream, _ = stream.(bool)
	}
	if options, has_options := json_get(root, "stream_options"); has_options {
		if usage, has_usage := json_get(options, "include_usage"); has_usage {
			request.include_usage, _ = usage.(bool)
		}
	}

	template_failure := template_switches(&request, root)
	if template_failure != "" {
		return {}, template_failure
	}
	kwargs, has_kwargs := json_get(root, "chat_template_kwargs")
	if has_kwargs && !json_is_null(kwargs) {
		if _, is_object := kwargs.(Object); !is_object {
			return {}, "`chat_template_kwargs` must be an object"
		}
		template_failure = template_switches(&request, kwargs)
		if template_failure != "" {
			return {}, template_failure
		}
	}
	if format, has_format := json_get_string(root, "reasoning_format"); has_format {
		request.reasoning_raw = format == "none"
	}
	return request, ""
}

@(private)
template_switches :: proc(request: ^Request, source: Value) -> string {
	if value, has := json_get(source, "enable_thinking"); has && !json_is_null(value) {
		enabled, is_bool := value.(bool)
		if !is_bool {
			return "`enable_thinking` must be a boolean"
		}
		request.enable_thinking = enabled
	}
	if value, has := json_get(source, "preserve_thinking"); has && !json_is_null(value) {
		enabled, is_bool := value.(bool)
		if !is_bool {
			return "`preserve_thinking` must be a boolean"
		}
		request.preserve_thinking = enabled
	}
	if value, has := json_get(source, "reasoning_effort"); has && !json_is_null(value) {
		effort, is_text := value.(string)
		if !is_text {
			return "`reasoning_effort` must be a string"
		}
		request.reasoning_effort = effort
	}
	return ""
}

@(private)
optional_f32 :: proc(root: Value, key: string, minimum, maximum: f64) -> (result: Maybe(f32), failure: string) {
	value, has := json_get(root, key)
	if !has || json_is_null(value) {
		return nil, ""
	}
	number, is_number := json_number_f64(value)
	if !is_number || number < minimum || number > maximum {
		return nil, fmt.aprintf("`%s` must be a number from %v to %v", key, minimum, maximum)
	}
	return f32(number), ""
}

// tool_name returns the function name of a tool entry, in either the OpenAI
// shape `{"type": "function", "function": {...}}` or a bare function schema.
tool_name :: proc(tool: Value) -> string {
	if function, has_function := json_get(tool, "function"); has_function {
		name, _ := json_get_string(function, "name")
		return name
	}
	name, _ := json_get_string(tool, "name")
	return name
}

// tool_function returns the function schema of a tool entry.
tool_function :: proc(tool: Value) -> Value {
	if function, has_function := json_get(tool, "function"); has_function {
		return function
	}
	return tool
}

@(private)
message_parse :: proc(item: Value, index: int) -> (message: Message, failure: string) {
	if _, is_object := item.(Object); !is_object {
		return {}, fmt.aprintf("messages[%d] must be an object", index)
	}
	role, has_role := json_get_string(item, "role")
	switch role {
	case "system", "developer", "user", "assistant", "tool":
	case:
		if !has_role {
			return {}, fmt.aprintf("messages[%d] has no role", index)
		}
		return {}, fmt.aprintf("messages[%d] has unsupported role %q", index, role)
	}
	message.role = role
	if name, has_name := json_get_string(item, "name"); has_name {
		message.name = name
	}

	content, has_content := json_get(item, "content")
	#partial switch value in content {
	case string:
		message.content_kind = .Text
		message.text = value
	case Array:
		message.content_kind = .Parts
		parts := make([]Content_Part, len(value))
		joined := strings.builder_make()
		for part, part_index in value {
			if kind, _ := json_get_string(part, "type"); kind == "image_url" {
				image, present := json_get(part, "image_url")
				url, direct := image.(string)
				if !present {
					url, _ = json_get_string(part, "url")
				} else if !direct {
					url, _ = json_get_string(image, "url")
				}
				comma := strings.index(url, ",")
				if !strings.has_prefix(url, "data:image/") || comma <= len("data:image/") || comma+1 == len(url) {
					return {}, fmt.aprintf("messages[%d].content[%d].image_url must be an inline data:image/ URI", index, part_index)
				}
				parts[part_index] = {kind = .Image_Data_URI, image_url = url}
				continue
			}
			if kind, _ := json_get_string(part, "type"); kind == "input_audio" {
				audio, audio_failure := audio_part_parse(part, index, part_index)
				if audio_failure != "" {
					return {}, audio_failure
				}
				parts[part_index] = audio
				continue
			}
			text, part_failure := content_part_text(part, index, part_index)
			if part_failure != "" {
				return {}, part_failure
			}
			parts[part_index] = {text = text}
			strings.write_string(&joined, text)
		}
		message.parts = parts
		message.text = strings.to_string(joined)
	case:
		if has_content && !json_is_null(content) {
			return {}, fmt.aprintf("messages[%d].content must be a string, an array of parts or null", index)
		}
	}

	REASONING_KEYS :: [Reasoning_Field]string {
		.Reasoning_Content = "reasoning_content",
		.Reasoning         = "reasoning",
		.Thinking          = "thinking",
	}
	for key, field in REASONING_KEYS {
		value, has := json_get(item, key)
		if !has {
			continue
		}
		message.reasoning[field] = ""
		#partial switch reasoning in value {
		case string:
			message.reasoning[field] = reasoning
		case Array:
			builder := strings.builder_make()
			for part, part_index in reasoning {
				text, part_failure := content_part_text(part, index, part_index)
				if part_failure != "" {
					return {}, part_failure
				}
				strings.write_string(&builder, text)
			}
			message.reasoning[field] = strings.to_string(builder)
		case Null:
		case:
			return {}, fmt.aprintf("messages[%d].%s must be a string", index, key)
		}
	}

	if id, has_id := json_get_string(item, "tool_call_id"); has_id {
		message.tool_call_id = id
	}
	if calls_value, has_calls := json_get(item, "tool_calls"); has_calls && !json_is_null(calls_value) {
		calls, is_array := calls_value.(Array)
		if !is_array {
			return {}, fmt.aprintf("messages[%d].tool_calls must be an array", index)
		}
		parsed := make([]Tool_Call, len(calls))
		for call, call_index in calls {
			function := call
			if inner, has_inner := json_get(call, "function"); has_inner {
				function = inner
			}
			name, has_name := json_get_string(function, "name")
			if !has_name || name == "" {
				return {}, fmt.aprintf("messages[%d].tool_calls[%d] has no function name", index, call_index)
			}
			parsed[call_index].name = name
			parsed[call_index].id, _ = json_get_string(call, "id")
			arguments, _ := json_get(function, "arguments")
			#partial switch value in arguments {
			case string:
				// OpenAI clients send the arguments as JSON text; both templates
				// print them as a mapping, so decode them first.
				trimmed := strings.trim_space(value)
				if trimmed == "" || trimmed == "{}" || trimmed == "null" {
					break
				}
				decoded, decoded_ok := json_parse(trimmed)
				if _, is_object := decoded.(Object); !decoded_ok || !is_object {
					return {}, fmt.aprintf("messages[%d].tool_calls[%d].function.arguments must be a JSON object", index, call_index)
				}
				parsed[call_index].arguments = decoded
			case Object:
				parsed[call_index].arguments = value
			case Null:
			case:
				if arguments != nil {
					return {}, fmt.aprintf("messages[%d].tool_calls[%d].function.arguments must be a JSON object", index, call_index)
				}
			}
		}
		message.tool_calls = parsed
	}
	return message, ""
}

@(private)
content_part_text :: proc(part: Value, index, part_index: int) -> (text: string, failure: string) {
	#partial switch value in part {
	case string:
		return value, ""
	case Object:
		kind, _ := json_get_string(part, "type")
		switch kind {
		case "text", "input_text", "":
			text, _ = json_get_string(part, "text")
			return text, ""
		}
		return "", fmt.aprintf("messages[%d].content[%d] has unsupported type %q", index, part_index, kind)
	}
	return "", fmt.aprintf("messages[%d].content[%d] must be a text part", index, part_index)
}

// MAX_AUDIO_BASE64 bounds one `input_audio` payload (about 48 MB of audio).
MAX_AUDIO_BASE64 :: 64 << 20

// audio_part_parse reads `{"type":"input_audio","input_audio":{"data","format"}}`.
// The payload must be plain base64; the format must be "wav" (case-insensitive),
// because no other decoder exists yet.
@(private)
audio_part_parse :: proc(part: Value, index, part_index: int) -> (result: Content_Part, failure: string) {
	audio, present := json_get(part, "input_audio")
	if _, is_object := audio.(Object); !present || !is_object {
		return {}, fmt.aprintf("messages[%d].content[%d].input_audio must be an object with `data` and `format`", index, part_index)
	}
	data, has_data := json_get_string(audio, "data")
	if !has_data || data == "" {
		return {}, fmt.aprintf("messages[%d].content[%d].input_audio.data must be a non-empty base64 string", index, part_index)
	}
	if len(data) > MAX_AUDIO_BASE64 {
		return {}, fmt.aprintf("messages[%d].content[%d].input_audio.data is larger than %d bytes", index, part_index, MAX_AUDIO_BASE64)
	}
	if !is_base64(data) {
		return {}, fmt.aprintf("messages[%d].content[%d].input_audio.data is not valid base64", index, part_index)
	}
	format, has_format := json_get_string(audio, "format")
	if !has_format {
		return {}, fmt.aprintf("messages[%d].content[%d].input_audio.format is required", index, part_index)
	}
	format = strings.to_lower(format)
	if format != "wav" {
		return {}, fmt.aprintf("messages[%d].content[%d].input_audio.format %q is not supported; only \"wav\" is", index, part_index, format)
	}
	return {kind = .Audio_Data, audio_data = data, audio_format = format}, ""
}

// is_base64 checks the standard alphabet with at most two trailing `=`, and a
// length that padding makes a multiple of four. It does not decode.
@(private)
is_base64 :: proc(text: string) -> bool {
	if len(text) % 4 != 0 {
		return false
	}
	pad := 0
	for char, index in text {
		switch {
		case char >= 'A' && char <= 'Z', char >= 'a' && char <= 'z', char >= '0' && char <= '9', char == '+', char == '/':
			if pad > 0 {
				return false
			}
		case char == '=':
			if index < len(text) - 2 {
				return false
			}
			pad += 1
		case:
			return false
		}
	}
	return true
}
