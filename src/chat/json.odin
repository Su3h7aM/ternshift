package chat

import "base:runtime"

import "core:strconv"
import "core:strings"
import "core:unicode/utf8"

// Value is one JSON value. Objects keep their members in document order,
// because a chat template prints tool schemas and call arguments in the order
// the client sent them. Numbers keep their source text so they print back
// unchanged.
Value :: union {
	Null,
	bool,
	Number,
	string,
	Array,
	Object,
}

Null :: struct {}
Number :: distinct string
Array :: distinct []Value
Object :: distinct []Member

Member :: struct {
	key:   string,
	value: Value,
}

// JSON_MAX_DEPTH bounds nesting so a hostile body cannot exhaust the stack.
JSON_MAX_DEPTH :: 128

// json_parse parses one JSON document. Every string, array and object is
// allocated with `allocator`; the caller frees them together, usually by
// freeing an arena. Trailing content other than whitespace is an error.
json_parse :: proc(text: string, allocator := context.allocator) -> (value: Value, ok: bool) {
	parser := Json_Parser {
		text      = text,
		allocator = allocator,
	}
	value = json_parse_value(&parser, 0) or_return
	json_skip_space(&parser)
	return value, parser.position == len(parser.text)
}

@(private)
Json_Parser :: struct {
	text:      string,
	position:  int,
	allocator: runtime.Allocator,
}

@(private)
json_skip_space :: proc(parser: ^Json_Parser) {
	for parser.position < len(parser.text) {
		switch parser.text[parser.position] {
		case ' ', '\t', '\n', '\r':
			parser.position += 1
		case:
			return
		}
	}
}

@(private)
json_parse_value :: proc(parser: ^Json_Parser, depth: int) -> (value: Value, ok: bool) {
	if depth > JSON_MAX_DEPTH {
		return nil, false
	}
	json_skip_space(parser)
	if parser.position >= len(parser.text) {
		return nil, false
	}
	rest := parser.text[parser.position:]
	switch rest[0] {
	case '{':
		parser.position += 1
		members := make([dynamic]Member, parser.allocator)
		json_skip_space(parser)
		if parser.position < len(parser.text) && parser.text[parser.position] == '}' {
			parser.position += 1
			return Object(members[:]), true
		}
		for {
			json_skip_space(parser)
			if parser.position >= len(parser.text) || parser.text[parser.position] != '"' {
				return nil, false
			}
			key := json_parse_string(parser) or_return
			json_skip_space(parser)
			if parser.position >= len(parser.text) || parser.text[parser.position] != ':' {
				return nil, false
			}
			parser.position += 1
			member_value := json_parse_value(parser, depth + 1) or_return
			append(&members, Member{key, member_value})
			json_skip_space(parser)
			if parser.position >= len(parser.text) {
				return nil, false
			}
			switch parser.text[parser.position] {
			case ',':
				parser.position += 1
			case '}':
				parser.position += 1
				return Object(members[:]), true
			case:
				return nil, false
			}
		}
	case '[':
		parser.position += 1
		items := make([dynamic]Value, parser.allocator)
		json_skip_space(parser)
		if parser.position < len(parser.text) && parser.text[parser.position] == ']' {
			parser.position += 1
			return Array(items[:]), true
		}
		for {
			item := json_parse_value(parser, depth + 1) or_return
			append(&items, item)
			json_skip_space(parser)
			if parser.position >= len(parser.text) {
				return nil, false
			}
			switch parser.text[parser.position] {
			case ',':
				parser.position += 1
			case ']':
				parser.position += 1
				return Array(items[:]), true
			case:
				return nil, false
			}
		}
	case '"':
		text := json_parse_string(parser) or_return
		return text, true
	case 't':
		if strings.has_prefix(rest, "true") {
			parser.position += 4
			return true, true
		}
	case 'f':
		if strings.has_prefix(rest, "false") {
			parser.position += 5
			return false, true
		}
	case 'n':
		if strings.has_prefix(rest, "null") {
			parser.position += 4
			return Null{}, true
		}
	case '-', '0' ..= '9':
		return json_parse_number(parser)
	}
	return nil, false
}

// json_parse_number checks the RFC 8259 number grammar and keeps the text.
@(private)
json_parse_number :: proc(parser: ^Json_Parser) -> (value: Value, ok: bool) {
	text := parser.text
	start := parser.position
	index := start
	if index < len(text) && text[index] == '-' {
		index += 1
	}
	if index >= len(text) {
		return nil, false
	}
	if text[index] == '0' {
		index += 1
	} else if text[index] >= '1' && text[index] <= '9' {
		for index < len(text) && text[index] >= '0' && text[index] <= '9' {
			index += 1
		}
	} else {
		return nil, false
	}
	if index < len(text) && text[index] == '.' {
		index += 1
		digits := index
		for index < len(text) && text[index] >= '0' && text[index] <= '9' {
			index += 1
		}
		if index == digits {
			return nil, false
		}
	}
	if index < len(text) && (text[index] == 'e' || text[index] == 'E') {
		index += 1
		if index < len(text) && (text[index] == '+' || text[index] == '-') {
			index += 1
		}
		digits := index
		for index < len(text) && text[index] >= '0' && text[index] <= '9' {
			index += 1
		}
		if index == digits {
			return nil, false
		}
	}
	parser.position = index
	return Number(strings.clone(text[start:index], parser.allocator)), true
}

@(private)
json_hex4 :: proc(text: string) -> (value: rune, ok: bool) {
	if len(text) < 4 {
		return 0, false
	}
	for c in transmute([]u8)text[:4] {
		digit: rune
		switch c {
		case '0' ..= '9':
			digit = rune(c - '0')
		case 'a' ..= 'f':
			digit = rune(c - 'a' + 10)
		case 'A' ..= 'F':
			digit = rune(c - 'A' + 10)
		case:
			return 0, false
		}
		value = value * 16 + digit
	}
	return value, true
}

// json_parse_string decodes a string token, including surrogate pairs. A lone
// surrogate becomes U+FFFD so the result is always valid UTF-8.
@(private)
json_parse_string :: proc(parser: ^Json_Parser) -> (text: string, ok: bool) {
	parser.position += 1
	builder := strings.builder_make(parser.allocator)
	for parser.position < len(parser.text) {
		c := parser.text[parser.position]
		switch {
		case c == '"':
			parser.position += 1
			return strings.to_string(builder), true
		case c < 0x20:
			return "", false
		case c == '\\':
			if parser.position + 1 >= len(parser.text) {
				return "", false
			}
			escape := parser.text[parser.position + 1]
			parser.position += 2
			switch escape {
			case '"':
				strings.write_byte(&builder, '"')
			case '\\':
				strings.write_byte(&builder, '\\')
			case '/':
				strings.write_byte(&builder, '/')
			case 'b':
				strings.write_byte(&builder, '\b')
			case 'f':
				strings.write_byte(&builder, '\f')
			case 'n':
				strings.write_byte(&builder, '\n')
			case 'r':
				strings.write_byte(&builder, '\r')
			case 't':
				strings.write_byte(&builder, '\t')
			case 'u':
				code := json_hex4(parser.text[parser.position:]) or_return
				parser.position += 4
				if code >= 0xD800 && code < 0xDC00 {
					rest := parser.text[parser.position:]
					if len(rest) >= 6 && rest[0] == '\\' && rest[1] == 'u' {
						if low, low_ok := json_hex4(rest[2:]); low_ok && low >= 0xDC00 && low < 0xE000 {
							parser.position += 6
							code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
						} else {
							code = utf8.RUNE_ERROR
						}
					} else {
						code = utf8.RUNE_ERROR
					}
				} else if code >= 0xDC00 && code < 0xE000 {
					code = utf8.RUNE_ERROR
				}
				strings.write_rune(&builder, code)
			case:
				return "", false
			}
		case:
			r, size := utf8.decode_rune_in_string(parser.text[parser.position:])
			if r == utf8.RUNE_ERROR && size <= 1 {
				strings.write_rune(&builder, utf8.RUNE_ERROR)
				parser.position += 1
			} else {
				strings.write_string(&builder, parser.text[parser.position:][:size])
				parser.position += size
			}
		}
	}
	return "", false
}

// Json_Style picks the separators json_write uses. `Python` matches Python's
// json.dumps defaults (", " and ": "), which is what Hugging Face chat
// templates print through `tojson`. `Compact` has no spaces, for API output.
Json_Style :: enum u8 {
	Compact,
	Python,
}

// json_write appends `value` to `builder`. Non-ASCII text is written as UTF-8,
// as `tojson` does with ensure_ascii off.
json_write :: proc(builder: ^strings.Builder, value: Value, style := Json_Style.Compact) {
	item_separator := style == .Python ? ", " : ","
	key_separator := style == .Python ? ": " : ":"
	switch v in value {
	case nil, Null:
		strings.write_string(builder, "null")
	case bool:
		strings.write_string(builder, v ? "true" : "false")
	case Number:
		strings.write_string(builder, string(v))
	case string:
		json_write_string(builder, v)
	case Array:
		strings.write_byte(builder, '[')
		for item, index in v {
			if index > 0 {
				strings.write_string(builder, item_separator)
			}
			json_write(builder, item, style)
		}
		strings.write_byte(builder, ']')
	case Object:
		strings.write_byte(builder, '{')
		for member, index in v {
			if index > 0 {
				strings.write_string(builder, item_separator)
			}
			json_write_string(builder, member.key)
			strings.write_string(builder, key_separator)
			json_write(builder, member.value, style)
		}
		strings.write_byte(builder, '}')
	}
}

// json_write_string appends `text` as a JSON string literal with the escapes
// Python's json.dumps uses.
json_write_string :: proc(builder: ^strings.Builder, text: string) {
	HEX := "0123456789abcdef"
	strings.write_byte(builder, '"')
	for index in 0 ..< len(text) {
		c := text[index]
		switch c {
		case '"':
			strings.write_string(builder, `\"`)
		case '\\':
			strings.write_string(builder, `\\`)
		case '\n':
			strings.write_string(builder, `\n`)
		case '\r':
			strings.write_string(builder, `\r`)
		case '\t':
			strings.write_string(builder, `\t`)
		case '\b':
			strings.write_string(builder, `\b`)
		case '\f':
			strings.write_string(builder, `\f`)
		case:
			if c < 0x20 {
				strings.write_string(builder, `\u00`)
				strings.write_byte(builder, HEX[c >> 4])
				strings.write_byte(builder, HEX[c & 0xF])
			} else {
				strings.write_byte(builder, c)
			}
		}
	}
	strings.write_byte(builder, '"')
}

// json_to_string renders `value` with `style` into a new string.
json_to_string :: proc(value: Value, style := Json_Style.Compact, allocator := context.allocator) -> string {
	builder := strings.builder_make(allocator)
	json_write(&builder, value, style)
	return strings.to_string(builder)
}

// json_get returns the member `key` of an object, or nil when `value` is not
// an object or has no such member. A later duplicate key wins, as in Python.
json_get :: proc(value: Value, key: string) -> (member: Value, found: bool) {
	object, is_object := value.(Object)
	if !is_object {
		return nil, false
	}
	#reverse for item in object {
		if item.key == key {
			return item.value, true
		}
	}
	return nil, false
}

// json_get_string returns the string member `key`, or "" with ok false.
json_get_string :: proc(value: Value, key: string) -> (text: string, ok: bool) {
	member := json_get(value, key) or_return
	text, ok = member.(string)
	return
}

// json_number_f64 reads a number value as f64.
json_number_f64 :: proc(value: Value) -> (number: f64, ok: bool) {
	text, is_number := value.(Number)
	if !is_number {
		return 0, false
	}
	return strconv.parse_f64(string(text))
}

// json_is_null reports whether `value` is absent or JSON null.
json_is_null :: proc(value: Value) -> bool {
	switch _ in value {
	case nil, Null:
		return true
	case bool, Number, string, Array, Object:
	}
	return false
}
