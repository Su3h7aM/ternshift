package decision

import "../chat"
import "../tokenizer"
import "core:fmt"
import "core:slice"
import "core:strings"
import "core:unicode"

DEFAULT_SET_SIZE :: 16
MAX_POSITIONS :: 256

Set :: struct {
	tokens:    []i32,
	scopes:    []i32,
	positions: []i32,
}

Image_Span :: struct {
	start, count: int,
}

Readout_Spec :: struct {
	offset: int,
	groups: [][]i32,
}

Plan :: struct {
	request:      Request,
	sets:         []Set,
	image_spans:  []Image_Span,
	input_tokens: int,
	readouts:     [][]Readout_Spec,
	edge:         Edge_Grid,
}

MAX_IMAGE_TOKENS :: 4096
IMAGE_PLACEHOLDER :: 0

add_form :: proc(tok: ^tokenizer.Tokenizer, option: ^Option, form: string) -> bool {
	ids, err := tokenizer.encode(tok, form, false)
	if err != .None || len(ids) != 1 || slice.contains(option.group[:], ids[0]) {
		return false
	}
	append(&option.group, ids[0])
	return true
}

letter_code :: proc(index: int) -> string {
	if index < 26 {
		return fmt.aprintf("%c", 'A'+index)
	}
	return fmt.aprintf("%c%c", 'A'+(index-26)/26, 'A'+(index-26)%26)
}

fallback_code :: proc(index: int) -> string {
	switch {
	case index < 26:
		return letter_code(index)
	case index < 126:
		return fmt.aprintf("%02d", index-26)
	case index < 152:
		return fmt.aprintf("%c", 'a'+index-126)
	case index < 352:
		return fmt.aprintf("#%d", index-152)
	case:
		return letter_code(index-352+26)
	}
}

labels :: proc(tok: ^tokenizer.Tokenizer, question: Question) -> Error {
	letters := true
	for option in question.options {
		letters = letters && len(option.key) == 1 && unicode.is_letter(rune(option.key[0]))
	}
	used := make(map[i32]bool)
	fallback := 0
	for &option, index in question.options {
		option.group = nil
		switch question.kind {
		case .Noul:
			forms := []string{"yes", "Yes", "YES"} if index == 0 else []string{"no", "No", "NO"}
			for form in forms {
				add_form(tok, &option, form)
			}
		case .Score:
			add_form(tok, &option, option.key)
		case .Choice:
			code := option.key if letters else letter_code(index)
			for !add_form(tok, &option, code) || used[option.group[0]] {
				clear(&option.group)
				if fallback >= 352+26*26 {
					return .Tokenization
				}
				code = fallback_code(fallback)
				fallback += 1
			}
			used[option.group[0]] = true
			option.label = code
			add_form(tok, &option, strings.concatenate({" ", code}))
		case .Number, .Box, .Boxes:
		}
		if len(option.group) == 0 {
			return .Tokenization
		}
	}
	return .None
}

is_whitespace_byte :: proc(c: byte) -> bool {
	return c == ' ' || c == '\t' || c == '\n' || c == '\r'
}

// slot_offsets mirrors upstream d1_readout: tokenize the tail starting at the
// assistant header, then locate each slot colon token and its distance from
// the last token of the tail.
slot_offsets :: proc(
	tok: ^tokenizer.Tokenizer,
	question_text: string,
	slot_ends: []int,
) -> (offsets: []int, err: Error) {
	pos_tail := strings.last_index(question_text, ASSISTANT)
	if pos_tail < 0 {
		return nil, .Tokenization
	}
	tail := question_text[pos_tail:]
	ids, encode_err := tokenizer.encode(tok, tail, true)
	if encode_err != .None || len(ids) == 0 {
		return nil, .Tokenization
	}
	ends := make([]int, len(ids))
	pieces: strings.Builder
	for id, index in ids {
		piece, piece_ok := token_piece(tok, id)
		if !piece_ok {
			return nil, .Tokenization
		}
		strings.write_string(&pieces, piece)
		ends[index] = strings.builder_len(pieces)
	}
	if strings.to_string(pieces) != tail {
		return nil, .Tokenization
	}
	offsets = make([]int, len(slot_ends))
	for slot_end, index in slot_ends {
		pos := slot_end - pos_tail
		if pos < 1 || pos > len(tail) || tail[pos-1] != ':' {
			return nil, .Tokenization
		}
		j := len(ids)
		for end, token_index in ends {
			if end >= pos {
				j = token_index
				break
			}
		}
		if j >= len(ids) {
			return nil, .Tokenization
		}
		end := min(ends[j], len(tail))
		for i in pos ..< end {
			if !is_whitespace_byte(tail[i]) {
				return nil, .Tokenization
			}
		}
		offsets[index] = j - (len(ids) - 1)
	}
	return offsets, .None
}

build_readouts :: proc(
	tok: ^tokenizer.Tokenizer,
	question: ^Question,
	edge: Edge_Grid,
	body: string,
	slot_ends: []int,
) -> (readouts: []Readout_Spec, err: Error) {
	switch question.kind {
	case .Noul, .Score:
		readout: Readout_Spec
		readout.groups = make([][]i32, len(question.options))
		for option, index in question.options {
			readout.groups[index] = option.group[:]
		}
		readouts = make([]Readout_Spec, 1)
		readouts[0] = readout
	case .Choice:
		if !question.multiple {
			readout: Readout_Spec
			readout.groups = make([][]i32, len(question.options))
			for option, index in question.options {
				readout.groups[index] = option.group[:]
			}
			readouts = make([]Readout_Spec, 1)
			readouts[0] = readout
			break
		}
		yes, no, ok := yes_no_groups(tok)
		if !ok {
			return nil, .Tokenization
		}
		offsets, offset_err := slot_offsets(tok, body, slot_ends)
		if offset_err != .None || len(offsets) != len(question.options) {
			return nil, .Tokenization
		}
		groups := make([][]i32, 2)
		groups[0], groups[1] = yes, no
		readouts = make([]Readout_Spec, len(question.options))
		for i in 0 ..< len(question.options) {
			readouts[i] = Readout_Spec{offset = offsets[i], groups = groups}
		}
	case .Number:
		grid := Grid{question.low, question.high, question.n_values}
		groups, ok := number_groups(tok, grid, 1)
		if !ok {
			_, groups, ok = grid_labels(tok, question.n_values)
		}
		if !ok {
			return nil, .Tokenization
		}
		readouts = make([]Readout_Spec, 1)
		readouts[0] = Readout_Spec{groups = groups}
	case .Box, .Boxes:
		yes, no, ok := yes_no_groups(tok)
		if !ok || len(edge.groups) == 0 {
			return nil, .Tokenization
		}
		offsets, offset_err := slot_offsets(tok, body, slot_ends)
		blocks := 1 if question.kind == .Box else question.n_blocks
		if offset_err != .None || len(offsets) != blocks*5 {
			return nil, .Tokenization
		}
		presence := make([][]i32, 2)
		presence[0], presence[1] = yes, no
		readouts = make([]Readout_Spec, blocks*5)
		for slot in 0 ..< blocks*5 {
			groups := presence if slot % 5 == 0 else edge.groups
			readouts[slot] = Readout_Spec{offset = offsets[slot], groups = groups}
		}
	}
	return readouts, .None
}

Segment :: struct {
	text:     string,
	lone:     []i32,
	packed:   []i32,
	readouts: []Readout_Spec,
}

set_length :: proc(prefix: []i32, segments: []Segment) -> int {
	count := len(prefix) + len(segments[0].lone)
	for segment in segments[1:] {
		count += len(segment.packed)
	}
	return count
}

set_positions :: proc(segments: []Segment) -> int {
	count := 0
	for segment in segments {
		count += len(segment.readouts)
	}
	return count
}

build :: proc(
	tok: ^tokenizer.Tokenizer, body: string, max_tokens := 0, image_counts: []int = nil,
) -> (plan: Plan, err: Error) {
	request := parse(body) or_return
	return build_request(tok, request, max_tokens, image_counts)
}

build_request :: proc(
	tok: ^tokenizer.Tokenizer, request: Request, max_tokens := 0, image_counts: []int = nil,
) -> (plan: Plan, err: Error) {
	plan.request = request
	count := len(request.questions)
	size := min(count, request.set_size if request.set_size > 0 else DEFAULT_SET_SIZE)
	if size > MAX_POSITIONS {
		return {}, .Too_Many_Positions
	}
	edge := Edge_Grid{}
	for question in request.questions {
		if question.kind == .Box || question.kind == .Boxes {
			edge = edge_grid_init(tok)
			break
		}
	}
	plan.edge = edge
	has_images := len(request.images) > 0
	if has_images {
		if len(image_counts) != len(request.images) {
			return {}, .Invalid_Request
		}
		for amount in image_counts {
			if amount <= 0 || amount > MAX_IMAGE_TOKENS {
				return {}, .Invalid_Request
			}
		}
	}
	header := ""
	if !chat.json_is_null(request.state) {
		header = HEADER
	}
	head := HEAD
	if !chat.json_is_null(request.state) {
		head = strings.concatenate({HEAD, d1_break(tok, text_of(request.state, false)), "\n\n\n", header})
	}
	prefix: []i32
	failure: tokenizer.Tokenize_Error
	if has_images {
		vision_start, has_start := tok.special_ids["<|vision_start|>"]
		vision_end, has_end := tok.special_ids["<|vision_end|>"]
		if !has_start || !has_end {
			return {}, .Tokenization
		}
		prefix_dyn := make([dynamic]i32)
		base, base_err := tokenizer.encode(tok, HEAD, true)
		if base_err != .None {
			return {}, .Tokenization
		}
		append(&prefix_dyn, ..base)
		image_spans := make([]Image_Span, len(image_counts))
		for amount, index in image_counts {
			append(&prefix_dyn, vision_start)
			image_spans[index] = {len(prefix_dyn), amount}
			for _ in 0 ..< amount {
				append(&prefix_dyn, IMAGE_PLACEHOLDER)
			}
			append(&prefix_dyn, vision_end)
		}
		plan.image_spans = image_spans
		if !chat.json_is_null(request.state) {
			rest, rest_err := tokenizer.encode(tok, strings.concatenate({
				d1_break(tok, text_of(request.state, false)), "\n\n\n", header,
			}), true)
			if rest_err != .None {
				return {}, .Tokenization
			}
			append(&prefix_dyn, ..rest)
		}
		prefix = prefix_dyn[:]
	} else {
		prefix, failure = tokenizer.encode(tok, head, true)
		if failure != .None || len(prefix) == 0 {
			return {}, .Tokenization
		}
	}
	segments := make([]Segment, count)
	plan.readouts = make([][]Readout_Spec, count)
	for &segment, index in segments {
		question := &plan.request.questions[index]
		slot_ends: [dynamic]int
		if !typed(question^) {
			labels(tok, question^) or_return
		}
		typed_body := ""
		render_err: Error
		segment.text, render_err = render_suffix_parts(tok, question^, edge, &slot_ends, &typed_body)
		if render_err != .None {
			return {}, render_err
		}
		readouts, readout_err := build_readouts(tok, question, edge, typed_body, slot_ends[:])
		if readout_err != .None {
			return {}, readout_err
		}
		segment.readouts = readouts
		plan.readouts[index] = readouts
		segment.lone, failure = tokenizer.encode(tok, segment.text, true)
		if failure != .None || len(segment.lone) == 0 {
			return {}, .Tokenization
		}
		segment.packed = segment.lone
		if header != "" && size > 1 {
			segment.packed, failure = tokenizer.encode(tok, strings.concatenate({header, segment.text}), true)
			if failure != .None || len(segment.packed) == 0 {
				return {}, .Tokenization
			}
		}
	}
	for max_tokens > 0 {
		fits := true
		for start := 0; start < count; start += size {
			part := segments[start:min(start+size, count)]
			if set_length(prefix, part) > max_tokens || set_positions(part) > MAX_POSITIONS {
				fits = false
				break
			}
		}
		if fits {
			break
		}
		if request.set_size > 0 || size == 1 {
			return {}, .Too_Long
		}
		size -= 1
	}
	for {
		fits := true
		for start := 0; start < count; start += size {
			if set_positions(segments[start:min(start+size, count)]) > MAX_POSITIONS {
				fits = false
				break
			}
		}
		if fits {
			break
		}
		if request.set_size > 0 || size == 1 {
			return {}, .Too_Many_Positions
		}
		size -= 1
	}
	plan.sets = make([]Set, (count+size-1)/size)
	for &set, index in plan.sets {
		start := index*size
		part := segments[start:min(start+size, count)]
		length := set_length(prefix, part)
		set.tokens = make([]i32, length)
		set.scopes = make([]i32, length)
		set.positions = make([]i32, set_positions(part))
		if !has_images {
			first, token_err := tokenizer.encode(tok, strings.concatenate({head, part[0].text}), true)
			if token_err != .None || len(first) != len(prefix)+len(part[0].lone) ||
			   !slice.equal(first[len(prefix):], part[0].lone) {
				return {}, .Tokenization
			}
			copy(set.tokens, first)
		} else {
			copy(set.tokens, prefix)
			copy(set.tokens[len(prefix):], part[0].lone)
		}
		offset := len(prefix)
		position_index := 0
		for segment, position in part {
			ids := segment.lone if position == 0 else segment.packed
			copy(set.tokens[offset:], ids)
			for &scope in set.scopes[offset:offset+len(ids)] {
				scope = i32(position+1)
			}
			offset += len(ids)
			for readout in segment.readouts {
				set.positions[position_index] = i32(offset-1+readout.offset)
				position_index += 1
			}
		}
		plan.input_tokens += length
	}
	return
}
