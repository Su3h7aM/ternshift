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
