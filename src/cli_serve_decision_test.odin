package main

import "core:encoding/base64"
import "core:fmt"
import "core:math"
import "core:os"
import "core:strings"
import "core:sync"
import "core:testing"
import "core:thread"
import chat "./chat"
import client "./http/client"
import http "./http"
import mmproj "./mmproj"
import modeldir "./modeldir"

@(private = "file")
D1_REQUEST :: `{"state":"I was charged twice this month, please refund one of them.","questions":{"refund":{"type":"noul","instructions":"Is the customer asking for a refund?"},"team":{"type":"choice","instructions":"Which team should handle this?","criteria":{"billing":"Charges, refunds, invoices","technical":"App or site faults","fraud":"Suspected unauthorised use"}},"urgency":{"type":"score","instructions":"How urgent is this?","criteria":["Can wait","Today","Blocking the customer now"]}}}`

@(test)
serve_routes_systemone :: proc(t: ^testing.T) {
	testing.expect_value(t, serve_kind_of_path("/v1/systemone"), Serve_Kind.Decision)
	testing.expect_value(t, serve_kind_of_path("/systemone"), Serve_Kind.Decision)
	testing.expect_value(t, serve_kind_name(.Decision), "decision")
}

@(test)
serve_gates_endpoints_by_model_kind :: proc(t: ^testing.T) {
	generative := Serve_State{}
	for kind in ([]Serve_Kind{.Chat, .Completion, .Transcription}) {
		testing.expect_value(t, serve_kind_refusal(&generative, kind), "")
	}
	testing.expect(t, strings.contains(serve_kind_refusal(&generative, .Decision), "not a decision model"))
	d1 := Serve_State{}
	d1.config.decision_type = SERVE_DECISION_TYPE
	testing.expect_value(t, serve_kind_refusal(&d1, .Decision), "")
	for kind in ([]Serve_Kind{.Chat, .Completion, .Transcription}) {
		testing.expect(t, strings.contains(serve_kind_refusal(&d1, kind), "/v1/systemone"))
	}
}

@(test)
serve_props_reports_decision_type :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	defer free_all(context.temp_allocator)
	session := Session{ctx = 64}
	state := Serve_State{session = &session}
	props := serve_props_json(&state, context.temp_allocator)
	testing.expect(t, !strings.contains(props, `"decision"`), props)
	state.config.decision_type = SERVE_DECISION_TYPE
	props = serve_props_json(&state, context.temp_allocator)
	testing.expect(t, strings.contains(props, `"decision":{"type":"lfm3-d1"}`), props)
	_, parsed := chat.json_parse(props, context.temp_allocator)
	testing.expect(t, parsed, props)
}

@(test)
serve_decision_prepare_rejects_bad_requests :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	defer free_all(context.temp_allocator)
	session := Session{ctx = 64}
	state := Serve_State{session = &session}
	job: Serve_Job
	job.allocator = context.temp_allocator
	status, failure := serve_prepare_decision(&state, &job, "not json")
	testing.expect_value(t, status, http.Status.Bad_Request)
	testing.expect(t, failure != "")
	status, failure = serve_prepare_decision(&state, &job, `{"state":"x","images":["data:image/png;base64,AAAA"],"questions":{"q":{"type":"noul","instructions":"ok?"}}}`)
	testing.expect_value(t, status, http.Status.Bad_Request)
	testing.expect(t, failure != "")
	status, failure = serve_prepare_decision(&state, &job, `{"state":"x","audio":["data:audio/wav;base64,AAAA"],"questions":{"q":{"type":"noul","instructions":"ok?"}}}`)
	testing.expect_value(t, status, http.Status.Not_Implemented)
	testing.expect(t, failure != "")
}

@(private = "file")
d1_post :: proc(t: ^testing.T, port: int, path, body: string, out: ^Test_Response) {
	err := test_post(port, path, "application/json", transmute([]u8)body, out)
	testing.expect_value(t, err, client.Error.None)
}

@(private = "file")
d1_answer :: proc(t: ^testing.T, body: string, name: string) -> chat.Value {
	root, ok := chat.json_parse(body, context.temp_allocator)
	testing.expect(t, ok, body)
	answers, _ := chat.json_get(root, "answers")
	value, _ := chat.json_get(answers, name)
	return value
}

@(private = "file")
d1_number :: proc(value: chat.Value, key: string) -> f64 {
	field, _ := chat.json_get(value, key)
	number, _ := chat.json_number_f64(field)
	return number
}

@(test)
serve_systemone_over_http :: proc(t: ^testing.T) {
	serve_systemone_over_http_on(t, .Cpu)
}

@(test)
serve_systemone_over_http_vk :: proc(t: ^testing.T) {
	serve_systemone_over_http_on(t, .Vk)
}

// serve_systemone_over_http_on runs the /v1/systemone goldens on one engine.
serve_systemone_over_http_on :: proc(t: ^testing.T, device: Device) {
	context.allocator = context.temp_allocator
	defer free_all(context.temp_allocator)
	path := modeldir.d1_path()
	if path == "" {
		return
	}
	session, opened := open_session(path, 1024, 8, device, .Performance, false, options = {allow_decision = true})
	if !testing.expect(t, opened) {
		return
	}
	defer destroy_session(session)
	state := new(Serve_State, context.allocator)
	state.config.defaults = {temp = 0.8, top_k = 40, top_p = 0.95, repeat_penalty = 1, repeat_last_n = 64}
	if !testing.expect(t, serve_state_setup(state, session, "d1", path)) {
		return
	}
	defer serve_state_teardown(state)
	testing.expect_value(t, state.config.decision_type, SERVE_DECISION_TYPE)
	worker := thread.create_and_start_with_poly_data(state, serve_worker)
	defer {
		if sync.mutex_guard(&state.mutex) {
			state.stopping = true
		}
		sync.cond_broadcast(&state.cond)
		thread.join(worker)
		thread.destroy(worker)
	}
	ts := new(Test_Server, context.allocator)
	ts.state = state
	server_thread := thread.create_and_start_with_poly_data(ts, test_server_run)
	defer {
		http.server_shutdown(&ts.server)
		thread.join(server_thread)
		thread.destroy(server_thread)
	}
	sync.sema_wait(&ts.ready)
	if !testing.expect(t, !ts.failed, "cannot listen") {
		return
	}

	props := serve_props_json(state, context.temp_allocator)
	testing.expect(t, strings.contains(props, `"decision":{"type":"lfm3-d1"}`), props)

	// The packed pass matches the CPU goldens (refund 0.9976622, team billing).
	out: Test_Response
	d1_post(t, ts.port, "/v1/systemone", D1_REQUEST, &out)
	testing.expect_value(t, out.status, 200)
	text := string(out.body[:])
	refund := d1_answer(t, text, "refund")
	testing.expect(t, math.abs(d1_number(refund, "noul") - 0.9976622) < 1e-3, text)
	team := d1_answer(t, text, "team")
	choice, _ := chat.json_get_string(team, "choice")
	testing.expect_value(t, choice, "billing")
	testing.expect(t, math.abs(d1_number(team, "confidence") - 0.9786772) < 1e-3, text)
	urgency := d1_answer(t, text, "urgency")
	testing.expect_value(t, d1_number(urgency, "score"), 0)
	// CPU kernel accumulation order (shared with the audio codec) moves
	// this score confidence by ~0.013; the spec tolerance is 2e-2.
	testing.expect(t, math.abs(d1_number(urgency, "confidence") - 0.8794280) < 2e-2, text)
	root, _ := chat.json_parse(text, context.temp_allocator)
	usage, _ := chat.json_get(root, "usage")
	testing.expect_value(t, d1_number(usage, "input_tokens"), 126)
	testing.expect_value(t, d1_number(usage, "output_tokens"), 0)

	// set_size 1 runs lone prompts, and the serve state stays stateless.
	lone: Test_Response
	lone_body, _ := strings.replace(D1_REQUEST, `{"state"`, `{"set_size":1,"state"`, 1)
	d1_post(t, ts.port, "/v1/systemone", lone_body, &lone)
	testing.expect_value(t, lone.status, 200)
	lone_refund := d1_answer(t, string(lone.body[:]), "refund")
	testing.expect(t, math.abs(d1_number(lone_refund, "noul") - 0.9974581) < 1e-3, string(lone.body[:]))
	testing.expect_value(t, len(state.cached), 0)

	// Chat endpoints refuse a decision model; bad, huge and image requests are 4xx/501.
	refused: Test_Response
	d1_post(t, ts.port, "/v1/chat/completions", `{"messages":[{"role":"user","content":"hi"}]}`, &refused)
	testing.expect_value(t, refused.status, 400)
	testing.expect(t, strings.contains(string(refused.body[:]), "/v1/systemone"), string(refused.body[:]))
	huge: Test_Response
	huge_body := fmt.aprintf(`{{"state":"%s","questions":{{"q":{{"type":"noul","instructions":"ok?"}}}}}}`, strings.repeat("word ", 4000))
	d1_post(t, ts.port, "/v1/systemone", huge_body, &huge)
	testing.expect_value(t, huge.status, 400)
	image: Test_Response
	d1_post(t, ts.port, "/v1/systemone", `{"state":"x","images":["data:image/png;base64,AAAA"],"questions":{"q":{"type":"noul","instructions":"ok?"}}}`, &image)
	testing.expect_value(t, image.status, 400)
	invalid: Test_Response
	d1_post(t, ts.port, "/v1/systemone", `{"questions":{}}`, &invalid)
	testing.expect_value(t, invalid.status, 400)
}

@(private = "file")
D1_IMAGE_QUESTIONS :: `"questions":{"pic":{"type":"choice","instructions":"What is this image?","criteria":{"photo":null}},"has":{"type":"noul","instructions":"Does the image contain text?"}}`

@(test)
serve_systemone_image_over_http :: proc(t: ^testing.T) {
	serve_systemone_image_over_http_on(t, .Cpu)
}

@(test)
serve_systemone_image_over_http_vk :: proc(t: ^testing.T) {
	serve_systemone_image_over_http_on(t, .Vk)
}

// serve_systemone_image_over_http_on runs the §5 picture golden through
// /v1/systemone on one engine with the lfm3vl projector.
serve_systemone_image_over_http_on :: proc(t: ^testing.T, device: Device) {
	context.allocator = context.temp_allocator
	defer free_all(context.temp_allocator)
	path := modeldir.d1_path()
	mmproj_path := modeldir.d1_mmproj_path()
	if path == "" || mmproj_path == "" {
		return
	}
	photo, read_err := os.read_entire_file("testdata/vision/test-1.jpeg", context.temp_allocator)
	if !testing.expect(t, read_err == nil, "testdata/vision/test-1.jpeg is missing") {
		return
	}
	encoded, _ := base64.encode(photo, allocator = context.temp_allocator)
	body := fmt.aprintf(`{{"state":null,"images":["data:image/jpeg;base64,%s"],%s}}`, encoded, D1_IMAGE_QUESTIONS)
	session, opened := open_session(
		path, 1024, 8, device, .Performance, false,
		options = {allow_decision = true, mmproj_path = mmproj_path},
	)
	if !testing.expect(t, opened) {
		return
	}
	defer destroy_session(session)
	testing.expect_value(t, session.projector.vision.projector_type, mmproj.Projector_Type.LFM3VL)
	state := new(Serve_State, context.allocator)
	state.config.defaults = {temp = 0.8, top_k = 40, top_p = 0.95, repeat_penalty = 1, repeat_last_n = 64}
	if !testing.expect(t, serve_state_setup(state, session, "d1", path)) {
		return
	}
	defer serve_state_teardown(state)
	worker := thread.create_and_start_with_poly_data(state, serve_worker)
	defer {
		if sync.mutex_guard(&state.mutex) {
			state.stopping = true
		}
		sync.cond_broadcast(&state.cond)
		thread.join(worker)
		thread.destroy(worker)
	}
	ts := new(Test_Server, context.allocator)
	ts.state = state
	server_thread := thread.create_and_start_with_poly_data(ts, test_server_run)
	defer {
		http.server_shutdown(&ts.server)
		thread.join(server_thread)
		thread.destroy(server_thread)
	}
	sync.sema_wait(&ts.ready)
	if !testing.expect(t, !ts.failed, "cannot listen") {
		return
	}
	out: Test_Response
	d1_post(t, ts.port, "/v1/systemone", body, &out)
	testing.expect_value(t, out.status, 200)
	text := string(out.body[:])
	pic := d1_answer(t, text, "pic")
	pick, _ := chat.json_get_string(pic, "choice")
	testing.expectf(t, pick == "photo", "%s", text)
	has := d1_answer(t, text, "has")
	testing.expectf(t, math.abs(d1_number(has, "noul") - 0.9634476) < 5e-3, "%s", text)
	root, _ := chat.json_parse(text, context.temp_allocator)
	usage, _ := chat.json_get(root, "usage")
	testing.expect_value(t, d1_number(usage, "input_tokens"), 350)
}
