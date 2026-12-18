package decision

import "../chat"
import "../tokenizer"
import "core:fmt"
import "core:strings"
import "core:unicode"
import "core:unicode/utf8"

HEAD :: "<|startoftext|><|im_start|>user\n"
HEADER :: "QUESTION:\n"
ASSISTANT :: "<|im_end|>\n<|im_start|>assistant\n<think></think>"

d1_break :: proc(tok: ^tokenizer.Tokenizer, text: string) -> string {
	out: strings.Builder
	start := 0
	for character, index in text {
		for entry in tok.special_by_first[text[index]] {
			if entry.kind != i32(tokenizer.Token_Type.Control) || !strings.has_prefix(text[index:], entry.token) {
				continue
			}
			end := index + utf8.rune_size(character)
			if end < index + len(entry.token) {
				strings.write_string(&out, text[start:end])
				strings.write_string(&out, "\u200b")
				start = end
			}
			break
		}
	}
	if start == 0 {
		return text
	}
	strings.write_string(&out, text[start:])
	return strings.to_string(out)
}

truthy :: proc(value: chat.Value) -> bool {
	switch item in value {
	case nil, chat.Null:
		return false
	case bool:
		return item
	case chat.Number:
		number, _ := chat.json_number_f64(value)
		return number != 0
	case string:
		return len(item) > 0
	case chat.Array:
		return len(item) > 0
	case chat.Object:
		return len(item) > 0
	}
	return false
}

write_quoted :: proc(out: ^strings.Builder, text: string) {
	quote: rune = '\''
	if strings.contains(text, "'") && !strings.contains(text, "\"") {
		quote = '"'
	}
	strings.write_rune(out, quote)
	for character in text {
		switch character {
		case quote, '\\':
			strings.write_byte(out, '\\')
			strings.write_rune(out, character)
		case '\n':
			strings.write_string(out, "\\n")
		case '\r':
			strings.write_string(out, "\\r")
		case '\t':
			strings.write_string(out, "\\t")
		case:
			if unicode.is_print(character) {
				strings.write_rune(out, character)
			} else {
				format := "\\x%02x" if character <= 255 else "\\u%04x" if character <= 65535 else "\\U%08x"
				fmt.sbprintf(out, format, int(character))
			}
		}
	}
	strings.write_rune(out, quote)
}

write_value :: proc(out: ^strings.Builder, value: chat.Value, python: bool, depth := 0) {
	switch item in value {
	case nil, chat.Null:
		strings.write_string(out, "None" if python else "null")
	case bool:
		if python {
			strings.write_string(out, "True" if item else "False")
		} else {
			chat.json_write(out, value)
		}
	case chat.Number:
		chat.json_write(out, value)
	case string:
		if python {
			write_quoted(out, item)
		} else {
			chat.json_write_string(out, item)
		}
	case chat.Array, chat.Object:
		object, is_object := value.(chat.Object)
		array, _ := value.(chat.Array)
		count := len(object) + len(array)
		strings.write_byte(out, '{' if is_object else '[')
		for index in 0..<count {
			if index > 0 {
				strings.write_string(out, ", " if python else ",")
			}
			if !python {
				fmt.sbprintf(out, "\n%*s", 2*(depth+1), "")
			}
			if is_object {
				write_value(out, object[index].key, python, depth+1)
				strings.write_string(out, ": ")
				write_value(out, object[index].value, python, depth+1)
			} else {
				write_value(out, array[index], python, depth+1)
			}
		}
		if !python && count > 0 {
			fmt.sbprintf(out, "\n%*s", 2*depth, "")
		}
		strings.write_byte(out, '}' if is_object else ']')
	}
}

text_of :: proc(value: chat.Value, python := true) -> string {
	if text, ok := value.(string); ok {
		return text
	}
	out: strings.Builder
	write_value(&out, value, python)
	return strings.to_string(out)
}

render_suffix :: proc(tok: ^tokenizer.Tokenizer, question: Question) -> string {
	out: strings.Builder
	strings.write_string(&out, d1_break(tok, text_of(question.instructions)))
	options := question.options
	switch question.kind {
	case .Noul:
		if !chat.json_is_null(options[0].description) || !chat.json_is_null(options[1].description) {
			for option, index in options {
				strings.write_string(&out, "\nYes: " if index == 0 else "\nNo: ")
				strings.write_string(&out, d1_break(tok, text_of(option.description)))
			}
		}
		strings.write_string(&out, "\n\nReply with yes or no only.")
	case .Choice:
		strings.write_string(&out, "\n\nOptions:")
		for option in options {
			description := text_of(option.description)
			if !truthy(option.description) {
				description, _ = strings.replace_all(option.key, "_", " ")
			}
			fmt.sbprintf(&out, "\n%s %s", option.label, d1_break(tok, description))
		}
		strings.write_string(&out, "\n\nReply with the option code only.")
	case .Score:
		strings.write_string(&out, "\n\n")
		for option in options {
			description := text_of(option.description, !chat.json_is_null(option.description))
			fmt.sbprintf(&out, "%s %s\n", option.key, d1_break(tok, description))
		}
		fmt.sbprintf(&out, "\nReply with a single digit 0-%d only.", len(options)-1)
	}
	strings.write_string(&out, ASSISTANT)
	return strings.to_string(out)
}
