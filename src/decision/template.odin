package decision

import "../chat"
import "../tokenizer"
import "core:fmt"
import "core:math"
import "core:strconv"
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
				if python {
					write_quoted(out, object[index].key)
				} else {
					chat.json_write_string(out, object[index].key)
				}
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

// format_g matches C printf("%g") with the default precision of six digits.
format_g :: proc(value: f64) -> string {
	buffer: [64]byte
	text, _ := strconv.write_float(buffer[:], value, 'g', 6, 64, {})
	return strings.clone(text)
}

token_piece :: proc(tok: ^tokenizer.Tokenizer, id: i32) -> (string, bool) {
	if id < 0 || int(id) >= len(tok.config.tokens) {
		return "", false
	}
	kind := i32(tokenizer.Token_Type.Normal)
	if int(id) < len(tok.config.token_types) {
		kind = tok.config.token_types[id]
	}
	if kind == i32(tokenizer.Token_Type.Control) || kind == i32(tokenizer.Token_Type.Unknown) ||
	   kind == i32(tokenizer.Token_Type.Unused) || kind == i32(tokenizer.Token_Type.User_Defined) {
		return tok.config.tokens[id], true
	}
	piece, err := tokenizer.decode_token(tok, id, context.temp_allocator)
	return piece, err == .None
}

Grid :: struct {
	low, high: f64,
	n_values:  int,
}

grid_values :: proc(grid: Grid) -> []f64 {
	values := make([]f64, grid.n_values)
	step := (grid.high - grid.low) / f64(grid.n_values - 1)
	for i in 0 ..< grid.n_values - 1 {
		values[i] = grid.low + f64(i)*step
	}
	values[grid.n_values - 1] = grid.high
	return values
}

round_half_even :: proc(value: f64) -> f64 {
	lower := math.floor(value)
	fraction := value - lower
	switch {
	case fraction > 0.5:
		return lower + 1
	case fraction < 0.5:
		return lower
	case math.mod(lower, 2) == 0:
		return lower
	case:
		return lower + 1
	}
}

number_groups :: proc(tok: ^tokenizer.Tokenizer, grid: Grid, scale: f64) -> (groups: [][]i32, ok: bool) {
	values := grid_values(grid)
	groups = make([][]i32, len(values))
	for value, index in values {
		scaled := value*scale
		n := round_half_even(scaled)
		if math.abs(n-scaled) > max(1e-9*max(math.abs(n), math.abs(scaled)), 1e-6) || math.abs(n) > 1e15 {
			return nil, false
		}
		text := fmt.aprintf("%d", i64(n))
		ids, err := tokenizer.encode(tok, text, false)
		if err != .None || len(ids) != 1 {
			return nil, false
		}
		group := make([dynamic]i32)
		append(&group, ids[0])
		spaced, spaced_err := tokenizer.encode(tok, strings.concatenate({" ", text}), false)
		if spaced_err == .None && len(spaced) == 1 && spaced[0] != ids[0] {
			append(&group, spaced[0])
		}
		groups[index] = group[:]
	}
	return groups, true
}

slice_clone :: proc(values: []i32) -> []i32 {
	out := make([]i32, len(values))
	copy(out, values)
	return out
}

single_tokens :: proc(tok: ^tokenizer.Tokenizer, forms: []string) -> []i32 {
	out := make([dynamic]i32)
	for form in forms {
		ids, err := tokenizer.encode(tok, form, false)
		if err == .None && len(ids) == 1 && !contains_id(out[:], ids[0]) {
			append(&out, ids[0])
		}
	}
	return out[:]
}

contains_id :: proc(ids: []i32, id: i32) -> bool {
	for item in ids {
		if item == id {
			return true
		}
	}
	return false
}

yes_no_groups :: proc(tok: ^tokenizer.Tokenizer) -> (yes, no: []i32, ok: bool) {
	yes = single_tokens(tok, []string{"yes", "Yes", "YES"})
	no = single_tokens(tok, []string{"no", "No", "NO"})
	return yes, no, len(yes) > 0 && len(no) > 0
}

grid_label_code :: proc(index: int) -> string {
	if index < 26 {
		return fmt.aprintf("%c", 'A'+index)
	}
	return fmt.aprintf("%c%c", 'A'+(index-26)/26, 'A'+(index-26)%26)
}

grid_pool_code :: proc(index: int) -> string {
	switch {
	case index < 26:
		return grid_label_code(index)
	case index < 126:
		return fmt.aprintf("%02d", index-26)
	case index < 152:
		return fmt.aprintf("%c", 'a'+index-126)
	case index < 352:
		return fmt.aprintf("#%d", index-152)
	case:
		return grid_label_code(index-352+26)
	}
}


grid_take :: proc(tok: ^tokenizer.Tokenizer, code: string, used: ^map[i32]bool) -> (group: []i32, ok: bool) {
	ids, err := tokenizer.encode(tok, code, false)
	if err != .None || len(ids) != 1 || used[ids[0]] {
		return nil, false
	}
	used[ids[0]] = true
	out := make([dynamic]i32)
	append(&out, ids[0])
	spaced, spaced_err := tokenizer.encode(tok, strings.concatenate({" ", code}), false)
	if spaced_err == .None && len(spaced) == 1 && spaced[0] != ids[0] {
		append(&out, spaced[0])
	}
	return out[:], true
}

grid_labels :: proc(tok: ^tokenizer.Tokenizer, n_values: int) -> (texts: []string, groups: [][]i32, ok: bool) {
	texts = make([]string, n_values)
	groups = make([][]i32, n_values)
	if n_values <= 10 {
		for i in 0 ..< n_values {
			text := fmt.aprintf("%d", i)
			texts[i] = text
			group := single_tokens(tok, []string{text})
			if len(group) == 0 {
				return nil, nil, false
			}
			groups[i] = group
		}
		return texts, groups, true
	}
	used := make(map[i32]bool)
	fallback := 0
	for i in 0 ..< n_values {
		code := grid_label_code(i)
		group, taken := grid_take(tok, code, &used)
		for !taken && fallback < 352+26*26 {
			code = grid_pool_code(fallback)
			fallback += 1
			group, taken = grid_take(tok, code, &used)
		}
		if !taken {
			return nil, nil, false
		}
		texts[i] = code
		groups[i] = group
	}
	return texts, groups, true
}

Edge_Grid :: struct {
	grid:   Grid,
	texts:  []string,
	groups: [][]i32,
}

edge_grid_init :: proc(tok: ^tokenizer.Tokenizer) -> Edge_Grid {
	grid := Grid{0, 0.999, 1000}
	if groups, ok := number_groups(tok, grid, 1000); ok {
		return Edge_Grid{grid = grid, groups = groups}
	}
	grid = Grid{0, 1, 128}
	texts, groups, _ := grid_labels(tok, grid.n_values)
	return Edge_Grid{grid = grid, texts = texts, groups = groups}
}

write_with_slots :: proc(out: ^strings.Builder, text: string, names: []string, slot_ends: ^[dynamic]int) {
	strings.write_string(out, text)
	strings.write_string(out, ASSISTANT)
	for name, index in names {
		if index > 0 {
			strings.write_byte(out, '\n')
		}
		strings.write_string(out, name)
		strings.write_byte(out, ':')
		if slot_ends != nil {
			append(slot_ends, strings.builder_len(out^))
		}
	}
}

user_text :: proc(tok: ^tokenizer.Tokenizer, value: chat.Value) -> string {
	return d1_break(tok, text_of(value))
}

// typed_text returns what comes after the instructions of a typed question.
// slot_ends holds byte ends of the slot colons inside the returned text.
typed_text :: proc(
	tok: ^tokenizer.Tokenizer,
	question: Question,
	edge: Edge_Grid,
	slot_ends: ^[dynamic]int = nil,
) -> (text: string, err: Error) {
	if slot_ends != nil {
		clear(slot_ends)
	}
	out: strings.Builder
	switch question.kind {
	case .Number:
		low := format_g(question.low)
		high := format_g(question.high)
		step := format_g((question.high-question.low)/f64(question.n_values-1))
		unit := ""
		if !chat.json_is_null(question.unit) {
			unit = strings.concatenate({" ", user_text(tok, question.unit)})
		}
		grid := Grid{question.low, question.high, question.n_values}
		if _, ok := number_groups(tok, grid, 1); ok {
			fmt.sbprintf(&out, "\n\nEstimate from %s to %s%s, in steps of %s. Reply with the number only.%s", low, high, unit, step, ASSISTANT)
		} else {
			codes, _, codes_ok := grid_labels(tok, question.n_values)
			if !codes_ok {
				return "", .Tokenization
			}
			fmt.sbprintf(&out, "\n\nEstimate from %s to %s%s on %d equally spaced values, step %s: %s is %s, %s is %s. Reply with the code only.%s",
				low, high, unit, question.n_values, step, codes[0], low, codes[len(codes)-1], high, ASSISTANT)
		}
		return strings.to_string(out), .None
	case .Box, .Boxes:
		if len(edge.groups) == 0 {
			return "", .Tokenization
		}
		edges := []string{"top", "bottom", "left", "right"}
		legend := "Each edge is a number from 0 to 999, in thousandths of the picture: top and bottom from its top edge, left and right from its left edge."
		if len(edge.texts) > 0 {
			legend = fmt.aprintf("Each edge is a code on a %d-value scale: %s is 0 (top or left), %s is 1 (bottom or right). Values are equally spaced.",
				len(edge.texts), edge.texts[0], edge.texts[len(edge.texts)-1])
		}
		if question.kind == .Box {
			names := []string{"present", edges[0], edges[1], edges[2], edges[3]}
			prefix := fmt.aprintf("\n\nPresence is yes or no. %s Reply with yes or no at present, then one %s at top, bottom, left and right.",
			legend, "number" if len(edge.texts) == 0 else "code")
		write_with_slots(&out, prefix, names, slot_ends)
		} else {
			names := make([dynamic]string)
			for k in 1 ..= question.n_blocks {
				append(&names, fmt.aprintf("present %d", k))
				for edge_name in edges {
					append(&names, fmt.aprintf("%s %d", edge_name, k))
				}
			}
			prefix := fmt.aprintf("\n\nEvery one of them, %d at most, in reading order (left edge, then top). Present k is yes when there are at least k. %s Reply with yes or no at each present, then its top, bottom, left and right.", 16, legend)
			write_with_slots(&out, prefix, names[:], slot_ends)
			if question.n_blocks < 16 {
				tail_start := strings.last_index(strings.to_string(out), ASSISTANT)
				if tail_start >= 0 {
					tail := strings.to_string(out)[tail_start:]
					ids, encode_err := tokenizer.encode(tok, strings.concatenate({tail, "\n"}), true)
					if encode_err == .None && len(ids) > 0 {
						last, piece_ok := token_piece(tok, ids[len(ids)-1])
						colon := strings.last_index(last, ":")
						if piece_ok && colon >= 0 && strings.trim_left(last[colon+1:], " \t\n") == "" {
							strings.write_byte(&out, '\n')
						}
					}
				}
			}
		}
		return strings.to_string(out), .None
	case .Choice:
		if !question.multiple {
			return "", .Invalid_Request
		}
		lines: strings.Builder
		names := make([dynamic]string)
		for option in question.options {
			name_out: strings.Builder
			chat.json_write_string(&name_out, option.key)
			name := d1_break(tok, strings.to_string(name_out))
			description := user_text(tok, option.description) if truthy(option.description) else user_text(tok, option.key)
			if len(names) > 0 {
				strings.write_byte(&lines, '\n')
			}
			fmt.sbprintf(&lines, "%s: %s", name, description)
			append(&names, name)
		}
		parts := strings.concatenate({"\n\nOptions:\n", strings.to_string(lines), "\n\nReply with yes or no for each option."})
		write_with_slots(&out, parts, names[:], slot_ends)
		return strings.to_string(out), .None
	case .Noul, .Score:
		return "", .Invalid_Request
	}
	return "", .Invalid_Request
}

render_suffix :: proc(tok: ^tokenizer.Tokenizer, question: Question) -> string {
	edge := Edge_Grid{}
	if question.kind == .Box || question.kind == .Boxes {
		edge = edge_grid_init(tok)
	}
	text, _ := render_suffix_parts(tok, question, edge)
	return text
}

render_suffix_parts :: proc(
	tok: ^tokenizer.Tokenizer,
	question: Question,
	edge: Edge_Grid,
	slot_ends: ^[dynamic]int = nil,
	typed_body: ^string = nil,
) -> (string, Error) {
	out: strings.Builder
	strings.write_string(&out, d1_break(tok, text_of(question.instructions)))
	if typed(question) {
		body, err := typed_text(tok, question, edge, slot_ends)
		if err != .None {
			return "", err
		}
		if typed_body != nil {
			typed_body^ = body
		}
		strings.write_string(&out, body)
		return strings.to_string(out), .None
	}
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
	case .Number, .Box, .Boxes:
	}
	strings.write_string(&out, ASSISTANT)
	return strings.to_string(out), .None
}
