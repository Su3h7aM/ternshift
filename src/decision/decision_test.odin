package decision

import "../chat"
import "../gguf"
import "../modeldir"
import "../tokenizer"
import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"
import "core:testing"

EXAMPLE :: `{"state":"I was charged twice this month, please refund one of them.","questions":{
	"refund":{"type":"noul","instructions":"Is the customer asking for a refund?"},
	"team":{"type":"choice","instructions":"Which team should handle this?",
	"criteria":{"billing":"Charges, refunds, invoices","technical":"App or site faults","fraud":"Suspected unauthorised use"}},
	"urgency":{"type":"score","instructions":"How urgent is this?",
	"criteria":["Can wait","Today","Blocking the customer now"]}}}`

stub :: proc() -> tokenizer.Tokenizer {
	tokens := make([dynamic]string, 256)
	for &token, index in tokens {
		data := [1]byte{byte(index)}
		token, _ = tokenizer.encode_bytes(string(data[:]))
	}
	append(&tokens, "yes", "Yes", "YES", "no", "No", "NO", "ĠA", "ĠB", "ĠC")
	first := len(tokens)
	append(&tokens, "<|startoftext|>", "<|im_start|>", "<|im_end|>", "abc", "bcd", "é!", "<think>", "<|vision_start|>", "<|vision_end|>")
	types := make([]i32, len(tokens))
	for &kind in types[first:] {
		kind = i32(tokenizer.Token_Type.Control)
	}
	types[len(types)-3] = i32(tokenizer.Token_Type.User_Defined)
	tok, err := tokenizer.init({tokens = tokens[:], token_types = types, pre_type = .Lfm2, ignore_merges = true})
	assert(err == .None)
	return tok
}

@(test)
template_and_escaping :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	tok := stub()
	testing.expect_value(t, d1_break(&tok, "abcdé!<think><|im_end|>"), "a\u200bb\u200bcdé\u200b!<think><\u200b|im_end|>")
	plan, err := build(&tok, `{"state":{"a":[1,true]},"questions":{
		"one":{"type":"noul","instructions":"Check <|im_start|>","criteria":{"false":"Fail"}},
		"two":{"type":"choice","instructions":"Pick","criteria":{"first_key":null,"other":false}},
		"three":{"type":"score","instructions":["Rate",true],"criteria":["Low","High"]}}}`)
	if !testing.expect_value(t, err, Error.None) {
		return
	}
	testing.expect_value(t, text_of(plan.request.state, false), "{\n  \"a\": [\n    1,\n    true\n  ]\n}")
	questions := plan.request.questions
	testing.expect_value(t, render_suffix(&tok, questions[0]), "Check <\u200b|im_start|>\nYes: None\nNo: Fail\n\nReply with yes or no only."+ASSISTANT)
	testing.expect_value(t, render_suffix(&tok, questions[1]), "Pick\n\nOptions:\nA first key\nB other\n\nReply with the option code only."+ASSISTANT)
	testing.expect_value(t, render_suffix(&tok, questions[2]), "['Rate', True]\n\n0 Low\n1 High\n\nReply with a single digit 0-1 only."+ASSISTANT)
}


@(test)
images_occupy_prefix_and_budget :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	tok := stub()
	head, _ := tokenizer.encode(&tok, HEAD, true)
	defer delete(head)
	body := `{"state":null,"images":["data:image/png;base64,AAAA"],"questions":{
		"pic":{"type":"choice","instructions":"What is this?","criteria":{"photo":null}},
		"has":{"type":"noul","instructions":"Is it a photo?"}}}`
	plan, err := build(&tok, body, 0, []int{3})
	if !testing.expect_value(t, err, Error.None) {
		return
	}
	testing.expect_value(t, len(plan.image_spans), 1)
	span := plan.image_spans[0]
	testing.expect_value(t, span.start, len(head)+1)
	testing.expect_value(t, span.count, 3)
	set := plan.sets[0]
	testing.expect_value(t, len(set.tokens), plan.input_tokens)
	testing.expect_value(t, len(set.positions), 2)
	testing.expect_value(t, set.tokens[len(head)], tok.special_ids["<|vision_start|>"])
	testing.expect_value(t, set.tokens[span.start+span.count], tok.special_ids["<|vision_end|>"])
	for index in span.start ..< span.start + span.count {
		testing.expect_value(t, set.tokens[index], IMAGE_PLACEHOLDER)
		testing.expect_value(t, set.scopes[index], i32(0))
	}
	testing.expect_value(t, set.scopes[span.start + span.count + 1], i32(1))
	testing.expect(t, set.positions[1] > set.positions[0])
	// Budget includes the picture rows.
	_, err = build(&tok, body, span.start+span.count+2, []int{3})
	testing.expect_value(t, err, Error.Too_Long)

	// Two pictures keep their order and sit before the state.
	two := `{"state":"state","files":["data:image/png;base64,AAAA","data:image/jpeg;base64,BBBB"],"questions":{
		"q":{"type":"noul","instructions":"Q"}}}`
	plan, err = build(&tok, two, 0, []int{2, 3})
	if !testing.expect_value(t, err, Error.None) {
		return
	}
	testing.expect_value(t, len(plan.image_spans), 2)
	testing.expect_value(t, plan.image_spans[1].start, len(head)+1+2+1+1)
	testing.expect_value(t, plan.image_spans[1].count, 3)
	set = plan.sets[0]
	testing.expect_value(t, set.tokens[len(head)+1+2+1+1+3+1], i32('s'))
	testing.expect_value(t, set.scopes[len(head)+1+2+1+1+3+1], i32(0))
	_, err = build(&tok, two, 0, []int{2})
	testing.expect_value(t, err, Error.Invalid_Request)
	_, err = build(&tok, two, 0, []int{2, 4097})
	testing.expect_value(t, err, Error.Invalid_Request)

	for bad in ([]string{
		`{"state":null,"images":"x","questions":{"q":{"type":"noul","instructions":"Q"}}}`,
		`{"state":null,"images":["file.png"],"questions":{"q":{"type":"noul","instructions":"Q"}}}`,
		`{"state":null,"audio":["data:audio/wav;base64,AAAA"],"questions":{"q":{"type":"noul","instructions":"Q"}}}`,
	}) {
		_, bad_err := parse(bad)
		testing.expect(t, bad_err != .None, bad)
	}
}

@(test)
decode_rows :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	tok := stub()
	plan, err := build(&tok, EXAMPLE)
	if !testing.expect_value(t, err, Error.None) {
		return
	}
	rows := make([][]f32, 3)
	for &row in rows {
		row = make([]f32, len(tok.config.tokens))
	}
	rows[0][tok.vocab["YES"]] = 10002
	rows[0][tok.vocab["No"]] = 10000
	rows[1][tok.vocab["ĠB"]] = 4
	rows[2]['0'] = 0.2
	probs, prob_err := probabilities(plan.request.questions[0], rows[0], 2)
	testing.expect(t, prob_err == .None && math.abs(probs[0]-0.7310585786300049) < 1e-12)
	body, response_err := response(plan, rows, "d1", 2)
	root, valid := chat.json_parse(body)
	testing.expectf(t, response_err == .None && valid, "%s", body)
	answers, _ := chat.json_get(root, "answers")
	team, _ := chat.json_get(answers, "team")
	choice, _ := chat.json_get_string(team, "choice")
	testing.expect_value(t, choice, "technical")
	confidence, _ := chat.json_get(team, "confidence")
	peak, _ := chat.json_number_f64(confidence)
	testing.expect(t, math.abs(peak-0.7869860421615985) < 1e-12)
	urgency, _ := chat.json_get(answers, "urgency")
	score, _ := chat.json_get(urgency, "score")
	level, _ := chat.json_number_f64(score)
	testing.expect_value(t, level, 1)
	testing.expect(t, strings.contains(body, `"legend":{"0":"Can wait","1":"Today","2":"Blocking the customer now"}`))
	rows[0] = nil
	_, response_err = response(plan, rows, "d1")
	testing.expect_value(t, response_err, Error.Invalid_Logits)
}

@(test)
set_limits :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	tok := stub()
	out: strings.Builder
	strings.write_string(&out, `{"state":null,"questions":{`)
	for index in 0..<257 {
		if index > 0 {
			strings.write_byte(&out, ',')
		}
		fmt.sbprintf(&out, `"%d":`, index)
		strings.write_string(&out, `{"type":"noul","instructions":"Q"}`)
	}
	strings.write_string(&out, "}}")
	body := strings.to_string(out)
	plan, err := build(&tok, body)
	if !testing.expectf(t, err == .None && len(plan.sets) == 17, "%v, %d sets", err, len(plan.sets)) {
		return
	}
	first := plan.sets[0]
	testing.expect_value(t, len(first.positions), 16)
	testing.expect_value(t, first.tokens[first.positions[0]+1], i32('Q'))
	testing.expect_value(t, first.scopes[first.positions[0]+1], i32(2))
	testing.expect_value(t, plan.sets[1].scopes[first.positions[0]], i32(1))
	_, err = build(&tok, strings.concatenate({`{"set_size":257,`, body[1:]}))
	testing.expect_value(t, err, Error.Too_Many_Positions)
	budget := int(first.positions[1])+1
	small, small_err := build(&tok, body, budget)
	testing.expect(t, small_err == .None && len(small.sets) == 129)
	_, err = build(&tok, body, 1)
	testing.expect_value(t, err, Error.Too_Long)
}

@(test)
reject_invalid_requests :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	for body in ([]string{
		`{}`, `{"questions":{"a":{"type":"noul","instructions":"Q"}}}`,
		`{"state":null,"questions":{}}`,
		`{"state":null,"questions":{"a":{"type":"noul"}}}`,
		`{"state":null,"questions":{"a":{"type":"score","instructions":"Q","criteria":[1]}}}`,
		`{"state":null,"questions":{"a":{"type":"choice","instructions":"Q","criteria":{}}}}`,
		`{"state":null,"set_size":1.5,"questions":{"a":{"type":"noul","instructions":"Q"}}}`,
	}) {
		_, err := parse(body)
		testing.expectf(t, err == .Invalid_Request, "%s", body)
	}
}

@(test)
d1_llama_tokenize_parity :: proc(t: ^testing.T) {
	path := modeldir.resolve("d1-2B-GGUF/d1-2B-Q4_K_M.gguf")
	if path == "" {
		return
	}
	file, open_err := gguf.open(path, .Cold_Fd)
	if !testing.expect(t, open_err == .None) {
		return
	}
	defer gguf.close(file)
	tokens, tokens_ok := gguf.get_string_array(file, "tokenizer.ggml.tokens")
	types, types_ok := gguf.get_i32_array(file, "tokenizer.ggml.token_type")
	merges, merges_ok := gguf.get_string_array(file, "tokenizer.ggml.merges")
	if !testing.expect(t, tokens_ok && types_ok && merges_ok) {
		return
	}
	tok, init_err := tokenizer.init({
		tokens = tokens, token_types = types, merges = merges, pre_type = .Lfm2,
		ignore_merges = true, bos_id = 124894, eos_id = 124900,
	})
	if !testing.expect(t, init_err == .None) {
		return
	}
	defer tokenizer.destroy(&tok)
	context.allocator = context.temp_allocator
	plan, err := build(&tok, EXAMPLE)
	if !testing.expect(t, err == .None && len(plan.sets) == 1) {
		return
	}
	expected := []i32{
		124894, 124899, 5922, 207, 49, 452, 14917, 10625, 532, 5304, 20, 8193, 52966, 734,
		302, 876, 64673, 63509, 833, 4439, 278, 13107, 13564, 374, 267, 52966, 64929, 57922,
		415, 18171, 432, 794, 1049, 22, 124900, 207, 124899, 63514, 207, 124901, 124902,
		63509, 833, 28327, 2909, 1252, 9435, 532, 64929, 13314, 833, 41, 120315, 20, 52966,
		91, 20, 60326, 1363, 207, 42, 4634, 432, 2974, 49521, 207, 43, 11130, 7436, 58505,
		2350, 1016, 8, 57922, 415, 278, 7331, 4713, 1049, 22, 124900, 207, 124899, 63514,
		207, 124901, 124902,
		63509, 833, 3522, 30648, 355, 532, 64929, 24, 2076, 6997, 207, 25, 10767, 207, 26,
		18077, 299, 278, 13107, 1665, 8, 57922, 415, 267, 2936, 19763, 229, 24, 21, 26, 1049,
		22, 124900, 207, 124899, 63514, 207, 124901, 124902,
	}
	set := plan.sets[0]
	testing.expectf(t, slice.equal(set.tokens, expected), "%v", set.tokens)
	testing.expect(t, slice.equal(set.positions, []i32{40, 86, 125}))
	for scope, index in set.scopes {
		want := 0 if index < 19 else 1 if index < 41 else 2 if index < 87 else 3
		testing.expect_value(t, scope, i32(want))
	}
}

@(private)
typed_stub :: proc() -> tokenizer.Tokenizer {
	tokens := make([dynamic]string)
	for index in 0 ..< 256 {
		data := [1]byte{byte(index)}
		token, _ := tokenizer.encode_bytes(string(data[:]))
		append(&tokens, token)
	}
	append(&tokens, "yes", "Yes", "YES", "no", "No", "NO", "<|startoftext|>", "<|im_start|>", "<|im_end|>", "<think>")
	for index in 10 ..= 999 {
		append(&tokens, fmt.aprintf("%d", index))
	}
	for a in 'A' ..= 'Z' {
		for b in 'A' ..= 'Z' {
			append(&tokens, fmt.aprintf("%c%c", a, b))
		}
	}
	types := make([]i32, len(tokens))
	for &kind in types {
		kind = i32(tokenizer.Token_Type.Normal)
	}
	// The six words are normal tokens; the four template tokens follow them.
	for index in 256 ..< 262 {
		types[index] = i32(tokenizer.Token_Type.Normal)
	}
	for index in 262 ..< 265 {
		types[index] = i32(tokenizer.Token_Type.Control)
	}
	types[265] = i32(tokenizer.Token_Type.User_Defined)
	tok, err := tokenizer.init({tokens = tokens[:], token_types = types, pre_type = .Lfm2, ignore_merges = true})
	assert(err == .None)
	return tok
}

@(test)
calibration_through_knots :: proc(t: ^testing.T) {
	testing.expect_value(t, through(nil, 0.37), 0.37)
	knots := []Calibration_Pair{{0, 0.05}, {0.25, 0.5}, {1, 0.95}}
	testing.expect_value(t, through(knots, -1.0), 0.05)
	testing.expect_value(t, through(knots, 0.0), 0.05)
	testing.expect_value(t, through(knots, 0.625), 0.725)
	testing.expect_value(t, through(knots, 1.0), 0.95)
	testing.expect_value(t, through(knots, 2.0), 0.95)
}

@(test)
typed_request_validation :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	for body in ([]string{
		`{"state":null,"questions":{"a":{"type":"number","instructions":"Q"}}}`,
		`{"state":null,"questions":{"a":{"type":"number","instructions":"Q","range":[0,10],"step":3}}}`,
		`{"state":null,"questions":{"a":{"type":"number","instructions":"Q","range":[5,5]}}}`,
		`{"state":null,"questions":{"a":{"type":"number","instructions":"Q","range":[0,10],"unit":1}}}`,
		`{"state":null,"questions":{"a":{"type":"noul","instructions":"Q","multiple":true}}}`,
		`{"state":null,"questions":{"a":{"type":"choice","instructions":"Q","criteria":{"a":null},"range":[0,1]}}}`,
		`{"state":null,"questions":{"a":{"type":"boxes","instructions":"Q","max":17}}}`,
		`{"state":null,"questions":{"a":{"type":"boxes","instructions":"Q","max":2.5}}}`,
		`{"state":null,"questions":{"a":{"type":"box","instructions":"Q","max":2}}}`,
		`{"state":null,"questions":{"a":{"type":"choice","instructions":"Q","criteria":{"a":null},"step":1}}}`,
	}) {
		_, err := parse(body)
		testing.expectf(t, err == .Invalid_Request, "%s", body)
	}
	request, err := parse(`{"state":null,"questions":{
		"items":{"type":"number","instructions":"How many?","range":[0,20],"step":2,"unit":"items"},
		"few":{"type":"number","instructions":"How many?","range":[0,1]},
		"dozen":{"type":"number","instructions":"How many?","range":[0,10],"step":1},
		"many":{"type":"boxes","instructions":"Every one.","max":3}}}`)
	if !testing.expect_value(t, err, Error.None) {
		return
	}
	testing.expect_value(t, request.questions[0].n_values, 11)
	unit_text, unit_is_text := request.questions[0].unit.(string)
	testing.expect(t, unit_is_text && unit_text == "items")
	testing.expect_value(t, request.questions[1].n_values, 128)
	testing.expect_value(t, request.questions[2].n_values, 11)
	testing.expect_value(t, request.questions[3].n_blocks, 3)
}

@(test)
typed_prompts_and_slots :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	tok := typed_stub()
	plan, err := build(&tok, `{"state":"The ticket has 3 items and is about billing and delivery.","questions":{
		"topics":{"type":"choice","multiple":true,"instructions":"Which topics?","criteria":{"billing":"Payments","delivery":"Shipping","login":"Sign-in"}},
		"count":{"type":"number","instructions":"How many items?","range":[0,10]},
		"dozen":{"type":"number","instructions":"How many?","range":[0,10],"step":1,"unit":"items"},
		"where":{"type":"box","instructions":"Where?"},
		"every":{"type":"boxes","instructions":"Every one.","max":2}}}`)
	if !testing.expect_value(t, err, Error.None) {
		return
	}
	questions := plan.request.questions
	testing.expect_value(t, render_suffix(&tok, questions[0]),
		`Which topics?` + "\n\nOptions:\n" + `"billing": Payments` + "\n" + `"delivery": Shipping` + "\n" + `"login": Sign-in` +
		"\n\nReply with yes or no for each option." + ASSISTANT + `"billing":` + "\n" + `"delivery":` + "\n" + `"login":`)
	count := render_suffix(&tok, questions[1])
	testing.expect_value(t, count,
		`How many items?` + "\n\nEstimate from 0 to 10 on 128 equally spaced values, step 0.0787402: A is 0, DX is 10. Reply with the code only." + ASSISTANT)
	dozen := render_suffix(&tok, questions[2])
	testing.expect_value(t, dozen,
		`How many?` + "\n\nEstimate from 0 to 10 items, in steps of 1. Reply with the number only." + ASSISTANT)
	box := render_suffix(&tok, questions[3])
	testing.expect_value(t, box,
		`Where?` + "\n\nPresence is yes or no. Each edge is a number from 0 to 999, in thousandths of the picture: top and bottom from its top edge, left and right from its left edge. Reply with yes or no at present, then one number at top, bottom, left and right." +
		ASSISTANT + "present:\ntop:\nbottom:\nleft:\nright:")
	boxes := render_suffix(&tok, questions[4])
	testing.expect_value(t, boxes,
		`Every one.` + "\n\nEvery one of them, 16 at most, in reading order (left edge, then top). Present k is yes when there are at least k. Each edge is a number from 0 to 999, in thousandths of the picture: top and bottom from its top edge, left and right from its left edge. Reply with yes or no at each present, then its top, bottom, left and right." +
		ASSISTANT + "present 1:\ntop 1:\nbottom 1:\nleft 1:\nright 1:\npresent 2:\ntop 2:\nbottom 2:\nleft 2:\nright 2:")
	// Three slots for multiple, one for number, five for box, ten for boxes.
	counts := []int{3, 1, 1, 5, 10}
	for _, index in questions {
		testing.expect_value(t, len(plan.readouts[index]), counts[index])
	}
	testing.expect_value(t, len(plan.sets[0].positions), 20)
	testing.expect_value(t, plan.sets[0].tokens[plan.sets[0].positions[0]], i32(':'))
	testing.expect_value(t, plan.sets[0].tokens[plan.sets[0].positions[2]], i32(':'))
}

@(test)
typed_answers_and_calibration :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	tok := typed_stub()
	plan, err := build(&tok, `{"state":"The ticket has 3 items and is about billing and delivery.","questions":{
		"topics":{"type":"choice","multiple":true,"instructions":"Which topics?","criteria":{"billing":"Payments","delivery":"Shipping"}},
		"count":{"type":"number","instructions":"How many?","range":[0,20],"step":1},
		"where":{"type":"box","instructions":"Where?"},
		"every":{"type":"boxes","instructions":"Every one.","max":2}}}`)
	if !testing.expect_value(t, err, Error.None) {
		return
	}
	vocab := len(tok.config.tokens)
	rows := make([dynamic][]f32)
	// topics: billing yes, delivery no.
	r1 := make([]f32, vocab)
	r1[tok.vocab["yes"]] = 2
	r2 := make([]f32, vocab)
	r2[tok.vocab["no"]] = 2
	append(&rows, r1, r2)
	// count: peak at grid value 12.
	rc := make([]f32, vocab)
	rc[tok.vocab["12"]] = 100
	append(&rows, rc)
	// box: present, edges top .1 bottom .7 left .2 right .8.
	rb := make([][]f32, 5)
	for &r in rb {
		r = make([]f32, vocab)
	}
	rb[0][tok.vocab["yes"]] = 10
	peaks := [4]int{100, 700, 200, 800}
	for k in 0 ..< 4 {
		id, ok := tok.vocab[fmt.aprintf("%d", peaks[k])]
		testing.expect(t, ok)
		rb[1+k][id] = 100
	}
	append(&rows, ..rb)
	// boxes: two instances, left .8 (top .3) and left .2 (top .6), both present.
	for block in 0 ..< 2 {
		b := make([][]f32, 5)
		for &r in b {
			r = make([]f32, vocab)
		}
		b[0][tok.vocab["yes"]] = 10
		edge_peaks := [4]int{300, 600, 800, 900} if block == 0 else [4]int{600, 700, 200, 400}
		for k in 0 ..< 4 {
			b[1+k][tok.vocab[fmt.aprintf("%d", edge_peaks[k])]] = 100
		}
		append(&rows, ..b)
	}
	calibration := []Calibration{
		{"multiple", []Calibration_Pair{{0, 0.1}, {1, 0.9}}},
		{"box", []Calibration_Pair{{0, 0.2}, {1, 0.8}}},
	}
	body, response_err := response(plan, rows[:], "d1", 1, calibration)
	if !testing.expect_value(t, response_err, Error.None) {
		return
	}
	root, valid := chat.json_parse(body)
	answers, _ := chat.json_get(root, "answers")
	if !testing.expect(t, valid) {
		return
	}
	// raw p = 1/(1+exp(-2)); calibrated = 0.1 + 0.8*p.
	topics, _ := chat.json_get(answers, "topics")
	probs, _ := chat.json_get(topics, "probabilities")
	billing, _ := chat.json_get(probs, "billing")
	got_billing, _ := chat.json_number_f64(billing)
	want_billing := 0.1 + 0.8/(1+math.exp(f64(-2)))
	testing.expect(t, math.abs(got_billing-want_billing) < 1e-12)
	delivery, _ := chat.json_get(probs, "delivery")
	got_delivery, _ := chat.json_number_f64(delivery)
	testing.expect(t, math.abs(got_delivery-(0.1+0.8/(1+math.exp(f64(2))))) < 1e-12)
	count, _ := chat.json_get(answers, "count")
	number_value, _ := chat.json_get(count, "number")
	got_number, _ := chat.json_number_f64(number_value)
	testing.expect_value(t, got_number, 12.0)
	where_answer, _ := chat.json_get(answers, "where")
	found, _ := chat.json_get(where_answer, "found")
	got_found, _ := chat.json_number_f64(found)
	testing.expect(t, math.abs(got_found-1/(1+math.exp(f64(-10)))) < 1e-9)
	box_obj, _ := chat.json_get(where_answer, "box")
	for entry in ([]struct{key: string, want: f64}{
		{"top", 0.1}, {"bottom", 0.7}, {"left", 0.2}, {"right", 0.8}}) {
		value, _ := chat.json_get(box_obj, entry.key)
		got, _ := chat.json_number_f64(value)
		testing.expectf(t, math.abs(got-entry.want) < 1e-6, "%s: %.6f", entry.key, got)
	}
	box_conf, _ := chat.json_get(where_answer, "confidence")
	box_conf_value, _ := chat.json_number_f64(box_conf)
	testing.expect(t, math.abs(box_conf_value-0.8) < 1e-9)
	every, _ := chat.json_get(answers, "every")
	boxes, _ := chat.json_get(every, "boxes")
	box_list, _ := boxes.(chat.Array)
	testing.expect_value(t, len(box_list), 2)
	first_box, _ := chat.json_get(box_list[0], "box")
	first_left, _ := chat.json_get(first_box, "left")
	first_left_value, _ := chat.json_number_f64(first_left)
	testing.expect(t, math.abs(first_left_value-0.2) < 1e-6)
	at_least, _ := chat.json_get(every, "at_least")
	at_least_bool, at_least_ok := at_least.(bool)
	testing.expect(t, at_least_ok && at_least_bool)

	// A box with found < 0.5 returns null.
	rows[3][tok.vocab["yes"]] = 0
	rows[3][tok.vocab["no"]] = 10
	body, response_err = response(plan, rows[:], "d1", 1, nil)
	root, _ = chat.json_parse(body)
	answers, _ = chat.json_get(root, "answers")
	where_answer, _ = chat.json_get(answers, "where")
	box_obj, _ = chat.json_get(where_answer, "box")
	testing.expect(t, response_err == .None && chat.json_is_null(box_obj))

	// Crossed edges become one bin around their midpoint.
	top, bottom := box_ordered(0.8, 0.2, 0.001)
	testing.expect(t, math.abs(top-0.4995) < 1e-12 && math.abs(bottom-0.5005) < 1e-12)
}
