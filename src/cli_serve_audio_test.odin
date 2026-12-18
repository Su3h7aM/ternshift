package main

import "core:encoding/base64"
import "core:fmt"
import "core:math"
import "core:net"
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
multipart_body :: proc(boundary: string, fields: []chat.Form_Part, allocator := context.temp_allocator) -> string {
	builder := strings.builder_make(allocator)
	for field in fields {
		fmt.sbprintf(&builder, "--%s\r\nContent-Disposition: form-data; name=\"%s\"", boundary, field.name)
		if field.filename != "" {
			fmt.sbprintf(&builder, "; filename=\"%s\"\r\nContent-Type: audio/wav", field.filename)
		}
		strings.write_string(&builder, "\r\n\r\n")
		strings.write_string(&builder, field.data)
		strings.write_string(&builder, "\r\n")
	}
	fmt.sbprintf(&builder, "--%s--\r\n", boundary)
	return strings.to_string(builder)
}

@(test)
serve_routes_transcriptions :: proc(t: ^testing.T) {
	testing.expect_value(t, serve_kind_of_path("/v1/audio/transcriptions"), Serve_Kind.Transcription)
	testing.expect_value(t, serve_kind_of_path("/audio/transcriptions"), Serve_Kind.Transcription)
	testing.expect_value(t, serve_kind_of_path("/v1/audio/speech"), Serve_Kind.Speech)
	testing.expect_value(t, serve_kind_of_path("/audio/speech"), Serve_Kind.Speech)
	testing.expect_value(t, serve_kind_of_path("/tts"), Serve_Kind.Speech)
	testing.expect_value(t, serve_kind_of_path("/v1/chat/completions"), Serve_Kind.Chat)
	testing.expect_value(t, serve_kind_of_path("/v1/completions"), Serve_Kind.Completion)
}

@(test)
serve_transcription_form_reads_multipart :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	defer free_all(context.temp_allocator)
	body := multipart_body("XyZ", {
		{name = "file", filename = "a.wav", data = "RIFFdata"},
		{name = "model", data = "lfm"},
		{name = "language", data = "en"},
		{name = "response_format", data = "verbose_json"},
	})
	form, failure := serve_transcription_form(body, "multipart/form-data; boundary=XyZ")
	testing.expect_value(t, failure, "")
	testing.expect_value(t, form.file, "RIFFdata")
	testing.expect_value(t, form.model, "lfm")
	testing.expect_value(t, form.language, "en")
	testing.expect_value(t, form.response_format, "verbose_json")
}

@(test)
serve_transcription_form_rejects_bad_requests :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	defer free_all(context.temp_allocator)
	body := multipart_body("XyZ", {{name = "file", data = "x"}})
	_, failure := serve_transcription_form(body, "application/json")
	testing.expect(t, failure != "")
	_, failure = serve_transcription_form(body, "multipart/form-data")
	testing.expect(t, failure != "")
	_, failure = serve_transcription_form(multipart_body("XyZ", {{name = "model", data = "m"}}), "multipart/form-data; boundary=XyZ")
	testing.expect(t, strings.contains(failure, "file"))
	_, failure = serve_transcription_form(multipart_body("XyZ", {{name = "file", data = "x"}, {name = "response_format", data = "srt"}}), "multipart/form-data; boundary=XyZ")
	testing.expect(t, strings.contains(failure, "response_format"))
}

@(test)
serve_audio_needs_projector :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	defer free_all(context.temp_allocator)
	session := Session{ctx = 64}
	state := Serve_State{session = &session}
	job: Serve_Job
	job.allocator = context.temp_allocator
	body := multipart_body("b", {{name = "file", data = "x"}})
	failure := serve_prepare_transcription(&state, &job, body, "multipart/form-data; boundary=b")
	testing.expect(t, strings.contains(failure, "LFM3-Audio projector"))
	chat_body := `{"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}]}]}`
	job.kind = .Chat
	failure = serve_prepare(&state, &job, chat_body)
	testing.expect(t, strings.contains(failure, "LFM3-Audio projector"))
	speech_job: Serve_Job
	speech_job.kind = .Speech
	speech_job.allocator = context.temp_allocator
	failure = serve_prepare_speech(&state, &speech_job, `{"input":"Hello"}`)
	testing.expect(t, strings.contains(failure, "LFM3-Audio projector"))
}

@(test)
serve_props_reports_audio_modality :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	defer free_all(context.temp_allocator)
	session := Session{ctx = 64, has_projector = true}
	state := Serve_State{session = &session}
	state.config.audio = true
	props := serve_props_json(&state, context.temp_allocator)
	testing.expect(t, strings.contains(props, `"vision":false,"video":false,"audio":true`), props)
	state.config.audio = false
	props = serve_props_json(&state, context.temp_allocator)
	testing.expect(t, strings.contains(props, `"vision":true,"video":false,"audio":false`), props)
}

@(test)
chat_audio_template_omits_think :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	defer free_all(context.temp_allocator)
	request, failure := chat.request_parse(
		`{"messages":[{"role":"user","content":[{"type":"text","text":"hi"},{"type":"input_audio","input_audio":{"data":"AAAA","format":"wav"}}]}]}`,
		true,
	)
	testing.expect_value(t, failure, "")
	prompt, render_failure := chat.render(.Lfm3, request.messages, nil, {bos = "<|startoftext|>", omit_think = true}, context.temp_allocator)
	testing.expect_value(t, render_failure, "")
	testing.expect_value(t, prompt.text, "<|startoftext|><|im_start|>user\nhi<|audio|><|im_end|>\n<|im_start|>assistant\n")
	testing.expect_value(t, len(prompt.audios), 1)
	testing.expect(t, !prompt.thinking)
}

@(private)
Test_Server :: struct {
	server:  http.Server,
	state:   ^Serve_State,
	port:    int,
	ready:   sync.Sema,
	failed:  bool,
}

@(private)
test_server_run :: proc(ts: ^Test_Server) {
	opts := http.Default_Server_Opts
	opts.thread_count = 2
	if err := http.listen(&ts.server, {address = net.IP4_Loopback, port = 0}, opts); err != nil {
		ts.failed = true
		sync.sema_post(&ts.ready)
		return
	}
	endpoint, _ := net.bound_endpoint(ts.server.tcp_socket)
	ts.port = endpoint.port
	sync.sema_post(&ts.ready)
	_ = http.serve(&ts.server, http.Handler{user_data = ts.state, handle = serve_handle})
}

@(private)
Test_Response :: struct {
	status:       int,
	content_type: string,
	body:         [dynamic]u8,
}

@(private)
test_post :: proc(port: int, path, content_type: string, body: []u8, out: ^Test_Response) -> client.Error {
	headers := []client.Header{{"Content-Type", content_type}}
	handler := client.Handler {
		user_data = out,
		head = proc(user_data: rawptr, status: int, headers: []client.Header) -> bool {
			out := (^Test_Response)(user_data)
			out.status = status
			for header in headers {
				if strings.equal_fold(header.name, "content-type") {
					out.content_type = strings.clone(header.value)
				}
			}
			return true
		},
		body = proc(user_data: rawptr, chunk: []u8) -> bool {
			out := (^Test_Response)(user_data)
			append(&out.body, ..chunk)
			return true
		},
	}
	return client.request({net.IP4_Loopback, port}, "POST", path, headers, body, handler)
}

// The expected transcript is llama.cpp 2d69dd657e5e's greedy answer for
// testdata/audio/jfk.wav under the same ASR prompt.
@(private = "file")
SERVE_JFK_TRANSCRIPT :: "And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country."

@(test)
serve_transcribes_and_chats_over_http :: proc(t: ^testing.T) {
	path := modeldir.lfm3_audio_path()
	mmproj_path := modeldir.lfm3_audio_mmproj_path()
	if path == "" || mmproj_path == "" {
		return
	}
	session, opened := open_session(path, 512, 8, .Cpu, .Performance, false, options = {mmproj_path = mmproj_path})
	if !testing.expect(t, opened) {
		return
	}
	defer destroy_session(session)
	state := new(Serve_State)
	defer free(state)
	state.config.defaults = {temp = 0.8, top_k = 40, top_p = 0.95, repeat_penalty = 1, repeat_last_n = 64}
	if !testing.expect(t, serve_state_setup(state, session, "lfm3-audio", path)) {
		return
	}
	defer serve_state_teardown(state)
	testing.expect(t, state.config.audio)
	worker := thread.create_and_start_with_poly_data(state, serve_worker)
	defer {
		if sync.mutex_guard(&state.mutex) {
			state.stopping = true
		}
		sync.cond_broadcast(&state.cond)
		thread.join(worker)
		thread.destroy(worker)
	}
	ts := new(Test_Server)
	defer free(ts)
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

	wav, read_err := os.read_entire_file_from_path("testdata/audio/jfk.wav", context.allocator)
	if !testing.expect_value(t, read_err, nil) {
		return
	}
	defer delete(wav)

	// /props reports the audio modality.
	props := serve_props_json(state, context.temp_allocator)
	testing.expect(t, strings.contains(props, `"audio":true`), props)

	// POST /v1/audio/transcriptions.
	form := multipart_body("tsboundary", {
		{name = "file", filename = "jfk.wav", data = string(wav)},
		{name = "model", data = "lfm3-audio"},
		{name = "language", data = "en"},
		{name = "response_format", data = "json"},
	}, context.allocator)
	defer delete(form)
	out: Test_Response
	defer delete(out.body)
	defer delete(out.content_type)
	err := test_post(ts.port, "/v1/audio/transcriptions", "multipart/form-data; boundary=tsboundary", transmute([]u8)form, &out)
	testing.expect_value(t, err, client.Error.None)
	testing.expect_value(t, out.status, 200)
	parsed, ok := chat.json_parse(string(out.body[:]), context.temp_allocator)
	testing.expect(t, ok, string(out.body[:]))
	text, _ := chat.json_get_string(parsed, "text")
	testing.expect_value(t, strings.trim_space(text), SERVE_JFK_TRANSCRIPT)

	// A broken clip is a 400, not a crash.
	bad := multipart_body("tsboundary", {{name = "file", filename = "x.wav", data = "not a wav"}}, context.allocator)
	defer delete(bad)
	bad_out: Test_Response
	defer delete(bad_out.body)
	defer delete(bad_out.content_type)
	err = test_post(ts.port, "/v1/audio/transcriptions", "multipart/form-data; boundary=tsboundary", transmute([]u8)bad, &bad_out)
	testing.expect_value(t, err, client.Error.None)
	testing.expect_value(t, bad_out.status, 400)

	// Chat completions with an input_audio part, whole and streamed.
	encoded, _ := base64.encode(wav, allocator = context.allocator)
	defer delete(encoded)
	for stream in ([]bool{false, true}) {
		request := fmt.aprintf(
			`{{"model":"lfm3-audio","temperature":0,"max_tokens":64,"stream":%v,"messages":[{{"role":"system","content":"Perform ASR."}},{{"role":"user","content":[{{"type":"input_audio","input_audio":{{"data":"%s","format":"wav"}}}}]}}]}}`,
			stream, encoded,
		)
		defer delete(request)
		chat_out: Test_Response
		defer delete(chat_out.body)
		defer delete(chat_out.content_type)
		err = test_post(ts.port, "/v1/chat/completions", "application/json", transmute([]u8)request, &chat_out)
		testing.expect_value(t, err, client.Error.None)
		testing.expect_value(t, chat_out.status, 200)
		testing.expect(t, strings.contains(string(chat_out.body[:]), "Americans"), string(chat_out.body[:]))
	}

	// POST /v1/audio/speech returns a 24 kHz WAV of generated speech.
	speech_body := `{"model":"lfm3-audio","input":"Hello, how are you today?","voice":"male","response_format":"wav","seed":42}`
	speech_out: Test_Response
	defer delete(speech_out.body)
	defer delete(speech_out.content_type)
	err = test_post(ts.port, "/v1/audio/speech", "application/json", transmute([]u8)speech_body, &speech_out)
	testing.expect_value(t, err, client.Error.None)
	testing.expect_value(t, speech_out.status, 200)
	testing.expect_value(t, speech_out.content_type, "audio/wav")
	decoded, decode_err := mmproj.decode_wav(speech_out.body[:])
	if !testing.expect_value(t, decode_err, mmproj.Audio_Error.None) {
		return
	}
	defer mmproj.pcm_destroy(&decoded)
	testing.expect_value(t, decoded.sample_rate, 24000)
	testing.expect(t, len(decoded.samples) > 0)
	sum2: f64
	for sample in decoded.samples {
		sum2 += f64(sample)*f64(sample)
	}
	rms := math.sqrt(sum2 / f64(max(len(decoded.samples), 1)))
	testing.expectf(t, rms > 0.005 && rms < 1.0, "speech WAV RMS %v is not sane", rms)

	// response_format pcm returns raw little-endian PCM16 bytes.
	pcm_body := `{"model":"lfm3-audio","input":"Hi","voice":"female","response_format":"pcm","seed":42}`
	pcm_out: Test_Response
	defer delete(pcm_out.body)
	defer delete(pcm_out.content_type)
	err = test_post(ts.port, "/v1/audio/speech", "application/json", transmute([]u8)pcm_body, &pcm_out)
	testing.expect_value(t, err, client.Error.None)
	testing.expect_value(t, pcm_out.status, 200)
	testing.expect_value(t, pcm_out.content_type, "audio/pcm")
	testing.expect(t, len(pcm_out.body) > 0 && len(pcm_out.body)%2 == 0)
}

// A Vulkan serve session answers /v1/audio/speech with generated 24 kHz speech.
@(test)
serve_speech_on_vulkan :: proc(t: ^testing.T) {
	path := modeldir.lfm3_audio_path()
	mmproj_path := modeldir.lfm3_audio_mmproj_path()
	if path == "" || mmproj_path == "" {
		return
	}
	session, opened := open_session(path, 512, 8, .Vk, .Performance, false, options = {mmproj_path = mmproj_path})
	if !opened {
		return
	}
	defer destroy_session(session)
	if !testing.expect(t, session.engine != nil) {
		return
	}
	if _, on_vk := session.engine.(^Lfm3_Vk_Engine); !testing.expect(t, on_vk) {
		return
	}
	state := new(Serve_State)
	defer free(state)
	state.config.defaults = {temp = 0.8, top_k = 40, top_p = 0.95, repeat_penalty = 1, repeat_last_n = 64}
	if !testing.expect(t, serve_state_setup(state, session, "lfm3-audio", path)) {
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
	ts := new(Test_Server)
	defer free(ts)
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
	body := `{"model":"lfm3-audio","input":"Hello, how are you today?","voice":"female","response_format":"wav","seed":42}`
	out: Test_Response
	defer delete(out.body)
	defer delete(out.content_type)
	err := test_post(ts.port, "/v1/audio/speech", "application/json", transmute([]u8)body, &out)
	testing.expect_value(t, err, client.Error.None)
	if !testing.expect_value(t, out.status, 200) {
		return
	}
	testing.expect_value(t, out.content_type, "audio/wav")
	decoded, decode_err := mmproj.decode_wav(out.body[:])
	if !testing.expect_value(t, decode_err, mmproj.Audio_Error.None) {
		return
	}
	defer mmproj.pcm_destroy(&decoded)
	testing.expect_value(t, decoded.sample_rate, 24000)
	testing.expect(t, len(decoded.samples) > 0)
	sum2: f64
	for sample in decoded.samples {
		sum2 += f64(sample)*f64(sample)
	}
	rms := math.sqrt(sum2 / f64(max(len(decoded.samples), 1)))
	testing.expectf(t, rms > 0.005 && rms < 1.0, "Vulkan speech WAV RMS %v is not sane", rms)
}
