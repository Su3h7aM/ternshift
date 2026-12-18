package decision

import "../chat"
import "core:fmt"
import "core:strconv"
import "core:strings"

Kind :: enum {Noul, Choice, Score}
Error :: enum {None, Invalid_Request, Unsupported, Too_Many_Positions, Too_Long, Tokenization, Invalid_Logits}

Option :: struct {
	key:         string,
	description: chat.Value,
	label:       string,
	group:       [dynamic]i32,
}

Question :: struct {
	name:         string,
	kind:         Kind,
	instructions: chat.Value,
	options:      []Option,
}

Request :: struct {
	state:         chat.Value,
	images:        []string,
	questions:     []Question,
	set_size:      int,
	score_readout: string,
	abstain_below: f64,
}

MAX_IMAGES :: 16

parse_request :: proc(body: string) -> (request: Request, err: Error) {
	return parse(body)
}

parse :: proc(body: string) -> (request: Request, err: Error) {
	root, ok := chat.json_parse(body)
	if !ok {
		return {}, .Invalid_Request
	}
	images := make([dynamic]string)
	for key in ([]string{"files", "images"}) {
		media, _ := chat.json_get(root, key)
		if chat.json_is_null(media) {
			continue
		}
		items, array := media.(chat.Array)
		if !array {
			return {}, .Invalid_Request
		}
		for item in items {
			url, is_string := item.(string)
			if !is_string || !strings.has_prefix(url, "data:") || len(images) >= MAX_IMAGES {
				return {}, .Invalid_Request
			}
			append(&images, url)
		}
	}
	audio, _ := chat.json_get(root, "audio")
	if !chat.json_is_null(audio) {
		items, array := audio.(chat.Array)
		if !array {
			return {}, .Invalid_Request
		}
		if len(items) > 0 {
			return {}, .Unsupported
		}
	}
	request.images = images[:]
	request.state, ok = chat.json_get(root, "state")
	if !ok {
		return {}, .Invalid_Request
	}
	size, _ := chat.json_get(root, "set_size")
	if !chat.json_is_null(size) {
		number, _ := size.(chat.Number)
		request.set_size, ok = strconv.parse_int(string(number), 10)
		if !ok || request.set_size < 1 {
			return {}, .Invalid_Request
		}
	}
	readout, _ := chat.json_get(root, "score_readout")
	request.score_readout = "median"
	if !chat.json_is_null(readout) {
		request.score_readout, _ = readout.(string)
		switch request.score_readout {
		case "median", "argmax", "mean":
		case:
			return {}, .Invalid_Request
		}
	}
	share, _ := chat.json_get(root, "abstain_below")
	if !chat.json_is_null(share) {
		request.abstain_below, ok = chat.json_number_f64(share)
		if !ok || !(request.abstain_below > 0 && request.abstain_below <= 1) {
			return {}, .Invalid_Request
		}
	}
	raw, _ := chat.json_get(root, "questions")
	questions, _ := raw.(chat.Object)
	if len(questions) == 0 {
		return {}, .Invalid_Request
	}
	request.questions = make([]Question, len(questions))
	names := make(map[string]bool)
	for member, index in questions {
		if names[member.key] {
			return {}, .Invalid_Request
		}
		names[member.key] = true
		question := &request.questions[index]
		question.name = member.key
		question.instructions, _ = chat.json_get(member.value, "instructions")
		if chat.json_is_null(question.instructions) {
			return {}, .Invalid_Request
		}
		if instruction_type, _ := chat.json_get_string(question.instructions, "type"); instruction_type == "input_audio" {
			return {}, .Unsupported
		}
		for key in ([]string{"range", "step", "max"}) {
			if _, found := chat.json_get(member.value, key); found {
				return {}, .Invalid_Request
			}
		}
		if multi, found := chat.json_get(member.value, "multiple"); found {
			enabled, valid := multi.(bool)
			if !valid || enabled {
				return {}, .Unsupported
			}
		}
		criteria, _ := chat.json_get(member.value, "criteria")
		options, object := criteria.(chat.Object)
		kind, _ := chat.json_get_string(member.value, "type")
		switch kind {
		case "noul":
			if !object && !chat.json_is_null(criteria) {
				return {}, .Invalid_Request
			}
			question.kind = .Noul
			question.options = make([]Option, 2)
			for key, position in ([]string{"true", "false"}) {
				description, _ := chat.json_get(criteria, key)
				question.options[position] = Option{key = key, description = description}
			}
		case "choice":
			if len(options) < 1 || len(options) > 255 {
				return {}, .Invalid_Request
			}
			question.kind = .Choice
			question.options = make([]Option, len(options))
			keys := make(map[string]bool)
			for option, position in options {
				if keys[option.key] {
					return {}, .Invalid_Request
				}
				keys[option.key] = true
				question.options[position] = Option{key = option.key, description = option.value}
			}
		case "score":
			levels, _ := criteria.(chat.Array)
			if len(levels) < 2 || len(levels) > 10 {
				return {}, .Invalid_Request
			}
			question.kind = .Score
			question.options = make([]Option, len(levels))
			for level, position in levels {
				question.options[position] = Option{key = fmt.aprint(position), description = level}
			}
		case:
			return {}, .Invalid_Request
		}
	}
	return
}
