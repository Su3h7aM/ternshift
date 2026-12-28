package chat

import "base:runtime"
import "core:math/rand"
import "core:strings"
import "core:unicode/utf8"
import tracy "../tracy"

THINK_OPEN :: "<think>"
THINK_CLOSE :: "</think>"
TOOL_CALL_OPEN :: "<tool_call>"
TOOL_CALL_CLOSE :: "</tool_call>"

// Output_Call is one tool call the model made. `arguments` is compact JSON
// object text, as OpenAI's `function.arguments` carries it.
Output_Call :: struct {
	id:        string,
	name:      string,
	arguments: string,
}

// Delta is what one step of generated text added. Strings live in the
// parser's allocator.
Delta :: struct {
	reasoning:  string,
	content:    string,
	tool_calls: []Output_Call,
}

// Output_Format names the output syntax a parser reads: `Tags` is the
// `<think>` and `<tool_call>` syntax of Qwen4 and LFM3, `Inkling2` the
// message tokens of Inkling-2 (inkling2.odin).
Output_Format :: enum u8 {
	Tags,
	Inkling2,
}

// output_format returns the output syntax of the model that `template` serves.
output_format :: proc(template: Template) -> Output_Format {
	switch template {
	case .Qwen4, .Lfm3:
		return .Tags
	case .Inkling2:
		return .Inkling2
	}
	return .Tags
}

@(private)
Output_State :: enum u8 {
	Reasoning,
	Content,
	Tool_Call,
}

// Channel trims one output field: leading whitespace is dropped and trailing
// whitespace is held until more text follows, so streamed and whole answers
// carry the same trimmed text.
@(private)
Channel :: struct {
	started:    bool,
	whitespace: strings.Builder,
}

// Output_Parser splits generated text into reasoning, content and tool calls
// as it arrives. The Qwen4 and LFM3 templates share the syntax: thinking ends
// at `</think>`, and each call is a `<tool_call>` block with one
// `<function=NAME>` and `<parameter=NAME>` elements. Text that might be the
// start of a tag is held until the next feed decides it.
Output_Parser :: struct {
	allocator:   runtime.Allocator,
	state:       Output_State,
	// parse_tools is false when the request had no tools or tool_choice none;
	// then a `<tool_call>` tag is plain content.
	parse_tools: bool,
	tools:       []Value,
	pending:     strings.Builder,
	reasoning:   Channel,
	content:     Channel,
	calls:       [dynamic]Output_Call,
	// seen_content reports that content other than whitespace was produced,
	// after which a `<think>` tag is content too.
	seen_content: bool,
	// truncated reports that the token limit ended the output, so an open
	// `<tool_call>` block may be missing part of its arguments.
	truncated:    bool,
	format:       Output_Format,
	// raw_reasoning keeps Inkling-2 thinking in the content.
	raw_reasoning: bool,
	inkling:      Inkling2_State,
	// inkling_name is the name after `<|message_model|>`, which names the
	// tool of a call.
	inkling_name: string,
}

// output_parser_init prepares a parser for the output syntax `format`.
// `thinking` says the prompt ended inside `<think>`. `raw_reasoning` keeps
// thinking in the content, tags included, as llama.cpp's reasoning_format none
// does.
output_parser_init :: proc(
	parser: ^Output_Parser,
	thinking: bool,
	raw_reasoning: bool,
	tools: []Value,
	parse_tools: bool,
	allocator := context.allocator,
	format := Output_Format.Tags,
) {
	parser^ = {
		allocator     = allocator,
		state         = thinking && !raw_reasoning ? .Reasoning : .Content,
		parse_tools   = parse_tools && len(tools) > 0,
		tools         = tools,
		format        = format,
		raw_reasoning = raw_reasoning,
	}
	parser.pending = strings.builder_make(allocator)
	parser.reasoning.whitespace = strings.builder_make(allocator)
	parser.content.whitespace = strings.builder_make(allocator)
	parser.calls = make([dynamic]Output_Call, allocator)
	if raw_reasoning {
		parser.seen_content = true
		if thinking {
			strings.write_string(&parser.pending, THINK_OPEN)
		}
	}
}

// output_parser_calls returns every tool call parsed so far.
output_parser_calls :: proc(parser: ^Output_Parser) -> []Output_Call {
	return parser.calls[:]
}

// output_parser_feed adds generated text and returns what became final.
output_parser_feed :: proc(parser: ^Output_Parser, text: string) -> Delta {
	context.allocator = parser.allocator
	strings.write_string(&parser.pending, text)
	return output_parser_step(parser, false)
}

// output_parser_finish ends the output: held text is released, and a tool
// call that never closed is parsed when it is complete enough, or returned as
// content. `truncated` says the token limit ended the output: then an open
// call counts only if its function closed, because a client would otherwise
// run it with cut arguments.
output_parser_finish :: proc(parser: ^Output_Parser, truncated := false) -> Delta {
	context.allocator = parser.allocator
	parser.truncated = truncated
	return output_parser_step(parser, true)
}

@(private)
Delta_Builder :: struct {
	reasoning: strings.Builder,
	content:   strings.Builder,
	calls:     [dynamic]Output_Call,
}

@(private)
output_parser_step :: proc(parser: ^Output_Parser, final: bool) -> Delta {
	tracy.zone("chat.output_parse")
	out := Delta_Builder {
		reasoning = strings.builder_make(),
		content   = strings.builder_make(),
		calls     = make([dynamic]Output_Call),
	}
	if parser.format == .Inkling2 {
		inkling2_step(parser, &out, final)
		return {
			reasoning = strings.to_string(out.reasoning),
			content = strings.to_string(out.content),
			tool_calls = out.calls[:],
		}
	}
	for {
		text := strings.to_string(parser.pending)
		consumed := 0
		progressed := false
		switch parser.state {
		case .Reasoning:
			if at := strings.index(text, THINK_CLOSE); at >= 0 {
				channel_emit(&parser.reasoning, &out.reasoning, text[:at])
				consumed = at + len(THINK_CLOSE)
				parser.state = .Content
				progressed = true
			} else {
				keep := final ? 0 : partial_suffix(text, THINK_CLOSE)
				channel_emit(&parser.reasoning, &out.reasoning, text[:len(text) - keep])
				consumed = len(text) - keep
			}
		case .Content:
			if !parser.seen_content {
				trimmed := strings.trim_left_space(text)
				if strings.has_prefix(trimmed, THINK_OPEN) {
					consumed = len(text) - len(trimmed) + len(THINK_OPEN)
					parser.state = .Reasoning
					progressed = true
					break
				}
				if !final && len(trimmed) < len(THINK_OPEN) && strings.has_prefix(THINK_OPEN, trimmed) {
					break
				}
			}
			at := parser.parse_tools ? strings.index(text, TOOL_CALL_OPEN) : -1
			if at >= 0 {
				content_emit(parser, &out, text[:at])
				consumed = at + len(TOOL_CALL_OPEN)
				parser.state = .Tool_Call
				progressed = true
			} else {
				keep := final || !parser.parse_tools ? 0 : partial_suffix(text, TOOL_CALL_OPEN)
				content_emit(parser, &out, text[:len(text) - keep])
				consumed = len(text) - keep
			}
		case .Tool_Call:
			at := tool_call_end(text)
			if at < 0 && !final {
				break
			}
			if at < 0 && !parser.truncated {
				// The model forgot a closing tag inside the call.
				at = strings.index(text, TOOL_CALL_CLOSE)
			}
			block := at >= 0 ? text[:at] : text
			cut := at < 0 && parser.truncated && !tool_call_closed(block)
			call: Output_Call
			ok := false
			if !cut {
				call, ok = parse_tool_call(block, parser.tools)
			}
			if ok {
				append(&parser.calls, call)
				append(&out.calls, call)
				// Whitespace before a call is a separator, not content.
				strings.builder_reset(&parser.content.whitespace)
			} else {
				content_emit(parser, &out, TOOL_CALL_OPEN)
				content_emit(parser, &out, block)
				if at >= 0 {
					content_emit(parser, &out, TOOL_CALL_CLOSE)
				}
			}
			consumed = at >= 0 ? at + len(TOOL_CALL_CLOSE) : len(text)
			parser.state = .Content
			progressed = true
		}
		if consumed > 0 {
			rest := strings.clone(text[consumed:], context.temp_allocator)
			strings.builder_reset(&parser.pending)
			strings.write_string(&parser.pending, rest)
		}
		if !progressed {
			break
		}
	}
	if final {
		if text := strings.to_string(parser.pending); text != "" {
			content_emit(parser, &out, text)
			strings.builder_reset(&parser.pending)
		}
	}
	return {
		reasoning = strings.to_string(out.reasoning),
		content = strings.to_string(out.content),
		tool_calls = out.calls[:],
	}
}

@(private)
content_emit :: proc(parser: ^Output_Parser, out: ^Delta_Builder, text: string) {
	if strings.trim_space(text) != "" {
		parser.seen_content = true
	}
	channel_emit(&parser.content, &out.content, text)
}

@(private)
channel_emit :: proc(channel: ^Channel, out: ^strings.Builder, text: string) {
	text := text
	if !channel.started {
		text = strings.trim_left_space(text)
		if text == "" {
			return
		}
		channel.started = true
	}
	body := strings.trim_right_space(text)
	if body == "" {
		strings.write_string(&channel.whitespace, text)
		return
	}
	strings.write_string(out, strings.to_string(channel.whitespace))
	strings.builder_reset(&channel.whitespace)
	strings.write_string(out, body)
	strings.write_string(&channel.whitespace, text[len(body):])
}

// partial_suffix returns the length of the longest suffix of `text` that is a
// proper prefix of `tag`: the bytes that may still become the tag.
partial_suffix :: proc(text, tag: string) -> int {
	for length := min(len(text), len(tag) - 1); length > 0; length -= 1 {
		if strings.has_prefix(tag, text[len(text) - length:]) {
			return length
		}
	}
	return 0
}

// tool_call_end returns the index of the `</tool_call>` that ends the block at the
// start of `text`, or -1. The same tag inside a parameter value is text the
// tool must receive, such as the content of a file about this syntax.
@(private)
tool_call_end :: proc(text: string) -> int {
	from := 0
	for {
		at := strings.index(text[from:], TOOL_CALL_CLOSE)
		if at < 0 {
			return -1
		}
		at += from
		if strings.last_index(text[:at], "<parameter=") <= strings.last_index(text[:at], "</parameter>") {
			return at
		}
		from = at + len(TOOL_CALL_CLOSE)
	}
}

// tool_call_closed reports whether the text of an unclosed `<tool_call>` block
// already holds the whole call: only its closing tag may be missing. A JSON
// body needs no check here, since cut JSON does not parse.
@(private)
tool_call_closed :: proc(block: string) -> bool {
	if !strings.contains(block, "<function=") {
		return true
	}
	end := strings.last_index(block, "</function>")
	if end < 0 {
		return false
	}
	return strings.has_prefix(TOOL_CALL_CLOSE, strings.trim_space(block[end + len("</function>"):]))
}

// parse_tool_call reads the body of one `<tool_call>` block. The XML function
// form is what both templates teach; a JSON body with `name` and `arguments`
// is accepted too.
parse_tool_call :: proc(block: string, tools: []Value) -> (call: Output_Call, ok: bool) {
	function_at := strings.index(block, "<function=")
	if function_at < 0 {
		return parse_json_tool_call(block)
	}
	rest := block[function_at + len("<function="):]
	name_end := strings.index_byte(rest, '>')
	if name_end < 0 {
		return {}, false
	}
	call.name = strings.clone(strings.trim_space(rest[:name_end]))
	if call.name == "" {
		return {}, false
	}
	rest = rest[name_end + 1:]
	properties := tool_properties(tools, call.name)
	arguments := make([dynamic]Member)
	for {
		parameter_at := strings.index(rest, "<parameter=")
		if parameter_at < 0 {
			break
		}
		rest = rest[parameter_at + len("<parameter="):]
		key_end := strings.index_byte(rest, '>')
		if key_end < 0 {
			return {}, false
		}
		key := strings.trim_space(rest[:key_end])
		rest = rest[key_end + 1:]
		value_end := strings.index(rest, "</parameter>")
		next := value_end + len("</parameter>")
		if value_end < 0 {
			// A value the model never closed runs to the next element.
			value_end = len(rest)
			for marker in ([]string{"<parameter=", "</function>"}) {
				if at := strings.index(rest, marker); at >= 0 && at < value_end {
					value_end = at
				}
			}
			next = value_end
		}
		raw := rest[:value_end]
		raw = strings.trim_prefix(raw, "\n")
		raw = strings.trim_suffix(raw, "\n")
		append(&arguments, Member{strings.clone(key), argument_value(raw, properties, key)})
		rest = rest[next:]
	}
	call.arguments = json_to_string(Object(arguments[:]))
	call.id = new_call_id()
	return call, true
}

@(private)
parse_json_tool_call :: proc(block: string) -> (call: Output_Call, ok: bool) {
	value := json_parse(strings.trim_space(block)) or_return
	name, has_name := json_get_string(value, "name")
	if !has_name || name == "" {
		return {}, false
	}
	arguments, _ := json_get(value, "arguments")
	#partial switch v in arguments {
	case Object:
		call.arguments = json_to_string(v)
	case string:
		decoded, decoded_ok := json_parse(v)
		if _, is_object := decoded.(Object); !decoded_ok || !is_object {
			return {}, false
		}
		call.arguments = json_to_string(decoded)
	case nil, Null:
		call.arguments = "{}"
	case:
		return {}, false
	}
	call.name = strings.clone(name)
	call.id = new_call_id()
	return call, true
}

@(private)
tool_properties :: proc(tools: []Value, name: string) -> Value {
	for tool in tools {
		if tool_name(tool) != name {
			continue
		}
		parameters, _ := json_get(tool_function(tool), "parameters")
		properties, _ := json_get(parameters, "properties")
		return properties
	}
	return nil
}

// argument_value turns one parameter's text into JSON. A parameter whose
// schema says string stays a string, so "42" is not turned into a number;
// otherwise text that parses as JSON is taken as JSON.
@(private)
argument_value :: proc(raw: string, properties: Value, key: string) -> Value {
	schema, _ := json_get(properties, key)
	if schema_allows_only_string(schema) {
		return strings.clone(raw)
	}
	trimmed := strings.trim_space(raw)
	if trimmed != "" {
		if value, ok := json_parse(trimmed); ok {
			return value
		}
	}
	return strings.clone(raw)
}

@(private)
schema_allows_only_string :: proc(schema: Value) -> bool {
	kind, has_kind := json_get(schema, "type")
	if !has_kind {
		return false
	}
	#partial switch v in kind {
	case string:
		return v == "string"
	case Array:
		for item in v {
			name, is_name := item.(string)
			if !is_name || (name != "string" && name != "null") {
				return false
			}
		}
		return len(v) > 0
	}
	return false
}

// new_call_id returns an id in OpenAI's `call_` form.
new_call_id :: proc() -> string {
	ALPHABET := "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
	id: [len("call_") + 24]u8
	copy(id[:], "call_")
	for index in len("call_") ..< len(id) {
		id[index] = ALPHABET[rand.int_max(len(ALPHABET))]
	}
	return strings.clone(string(id[:]))
}

// utf8_complete_prefix returns how many leading bytes of `bytes` form whole
// UTF-8 sequences, so a caller can hold an incomplete tail until the next
// token supplies the rest. Invalid bytes count as complete.
utf8_complete_prefix :: proc(bytes: []u8) -> int {
	start := len(bytes)
	for back := 1; back <= min(3, len(bytes)); back += 1 {
		c := bytes[len(bytes) - back]
		if c & 0xC0 != 0x80 {
			start = len(bytes) - back
			break
		}
	}
	if start == len(bytes) {
		return len(bytes)
	}
	need := 0
	c := bytes[start]
	switch {
	case c & 0x80 == 0:
		need = 1
	case c & 0xE0 == 0xC0:
		need = 2
	case c & 0xF0 == 0xE0:
		need = 3
	case c & 0xF8 == 0xF0:
		need = 4
	case:
		return len(bytes)
	}
	if len(bytes) - start < need {
		return start
	}
	return len(bytes)
}

// valid_utf8 replaces invalid sequences with U+FFFD so JSON output stays
// valid.
valid_utf8 :: proc(text: string, allocator := context.allocator) -> string {
	if utf8.valid_string(text) {
		return text
	}
	builder := strings.builder_make(allocator)
	for r in text {
		strings.write_rune(&builder, r)
	}
	return strings.to_string(builder)
}
