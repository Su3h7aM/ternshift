package decision

import "../chat"
import "core:fmt"
import "core:math"
import "core:strconv"
import "core:strings"

Kind :: enum {Noul, Choice, Score, Number, Box, Boxes}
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
	multiple:     bool,
	instructions: chat.Value,
	options:      []Option,
	low:          f64,
	high:         f64,
	n_values:     int,
	unit:         chat.Value,
	n_blocks:     int,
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

typed :: proc(question: Question) -> bool {
	return question.multiple || question.kind == .Number || question.kind == .Box || question.kind == .Boxes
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
		kind, _ := chat.json_get_string(member.value, "type")
		criteria, _ := chat.json_get(member.value, "criteria")
		options, object := criteria.(chat.Object)
		levels, array := criteria.(chat.Array)

		if multi, found := chat.json_get(member.value, "multiple"); found {
			enabled, valid := multi.(bool)
			if !valid {
				return {}, .Invalid_Request
			}
			question.multiple = enabled
			if enabled && kind != "choice" {
				return {}, .Invalid_Request
			}
		}
		_, has_range := chat.json_get(member.value, "range")
		_, has_step := chat.json_get(member.value, "step")
		_, has_max := chat.json_get(member.value, "max")
		if has_step && !has_range {
			return {}, .Invalid_Request
		}
		if has_range && kind != "number" {
			return {}, .Invalid_Request
		}
		if has_max && kind != "boxes" {
			return {}, .Invalid_Request
		}

		switch kind {
		case "noul":
			if question.multiple {
				return {}, .Invalid_Request
			}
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
			if question.multiple {
				return {}, .Invalid_Request
			}
			if !array || len(levels) < 2 || len(levels) > 10 {
				return {}, .Invalid_Request
			}
			question.kind = .Score
			question.options = make([]Option, len(levels))
			for level, position in levels {
				question.options[position] = Option{key = fmt.aprint(position), description = level}
			}
		case "number":
			if question.multiple {
				return {}, .Invalid_Request
			}
			question.kind = .Number
			range_value, found := chat.json_get(member.value, "range")
			if !found {
				return {}, .Invalid_Request
			}
			values, is_array := range_value.(chat.Array)
			if !is_array || len(values) != 2 {
				return {}, .Invalid_Request
			}
			low, low_ok := chat.json_number_f64(values[0])
			high, high_ok := chat.json_number_f64(values[1])
			if !low_ok || !high_ok || math.is_nan(high - low) || math.is_inf(high - low) || low >= high {
				return {}, .Invalid_Request
			}
			question.low, question.high = low, high
			question.n_values = 128
			if step_value, has_step_value := chat.json_get(member.value, "step"); has_step_value {
				step, step_ok := chat.json_number_f64(step_value)
				n_steps := (high - low) / step if step_ok && step > 0 else 0
				rounded := math.round(n_steps)
				if !step_ok || step <= 0 || math.is_nan(n_steps) || math.is_inf(n_steps) || rounded < 1 ||
				   math.abs(n_steps - rounded) > 1e-9*max(math.abs(n_steps), math.abs(rounded)) {
					return {}, .Invalid_Request
				}
				question.n_values = int(min(f64(128), rounded+1))
			}
			question.unit, _ = chat.json_get(member.value, "unit")
			if !chat.json_is_null(question.unit) {
				if _, is_string := question.unit.(string); !is_string {
					return {}, .Invalid_Request
				}
			}
		case "box":
			if question.multiple {
				return {}, .Invalid_Request
			}
			question.kind = .Box
		case "boxes":
			if question.multiple {
				return {}, .Invalid_Request
			}
			question.kind = .Boxes
			question.n_blocks = 16
			if max_value, found := chat.json_get(member.value, "max"); found {
				text, is_number := max_value.(chat.Number)
				limit := 0
				limit_ok := false
				if is_number {
					limit, limit_ok = strconv.parse_int(string(text), 10)
				}
				if !is_number || !limit_ok || limit < 1 || limit > 16 {
					return {}, .Invalid_Request
				}
				question.n_blocks = limit
			}
		case:
			return {}, .Invalid_Request
		}
	}
	return
}
