package main

import "core:encoding/base64"
import "core:fmt"
import "core:mem"
import "core:net"
import "core:os"
import "core:strings"
import "core:sync"
import "core:testing"
import "core:thread"
import "core:time"
import chat "./chat"
import http "./http"
import mmproj "./mmproj"
import modeldir "./modeldir"

@(private = "file")
Realtime_Test_Server :: struct {
	server:  http.Server,
	state:   ^Serve_State,
	port:    int,
	ready:   sync.Sema,
	failed:  bool,
}

@(private = "file")
realtime_test_server_run :: proc(ts: ^Realtime_Test_Server) {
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

@(private = "file")
Realtime_Test_Client :: struct {
	socket:     net.TCP_Socket,
	buffer:     [dynamic]u8,
	last_error: string,
	last_type:  string,
}

@(private = "file")
rt_client_send :: proc(c: ^Realtime_Test_Client, data: []u8) -> bool {
	remaining := data
	for len(remaining) > 0 {
		written, err := net.send_tcp(c.socket, remaining)
		if err != nil || written <= 0 {
			return false
		}
		remaining = remaining[written:]
	}
	return true
}

@(private = "file")
rt_client_send_event :: proc(c: ^Realtime_Test_Client, event: string) -> bool {
	key := [4]u8{0x11, 0x22, 0x33, 0x44}
	frame, err := http.websocket_frame_encode(transmute([]u8)event, .Text, true, key, context.temp_allocator)
	if err != nil {
		return false
	}
	return rt_client_send(c, frame)
}

@(private = "file")
rt_client_read_event :: proc(c: ^Realtime_Test_Client, timeout := 120 * time.Second) -> (event: string, ok: bool) {
	deadline := time.time_add(time.now(), timeout)
	for {
		remaining := time.diff(time.now(), deadline)
		if remaining <= 0 {
			c.last_error = "timeout"
			return "", false
		}
		net.set_option(c.socket, .Receive_Timeout, remaining)
		parsed, consumed, result := http.websocket_frame_parse(c.buffer[:], false, http.WS_DEFAULT_MAX_MESSAGE, context.temp_allocator)
		switch result {
		case .Ok:
			remove_range(&c.buffer, 0, consumed)
			if parsed.opcode == .Close {
				c.last_error = fmt.aprintf("close frame %v", parsed.payload, allocator = context.temp_allocator)
				return "", false
			}
			if parsed.opcode == .Text {
				return string(parsed.payload), true
			}
			continue
		case .Protocol_Error:
			c.last_error = "protocol error"
			return "", false
		case .Incomplete:
		}
		chunk: [8192]u8
		count, err := net.recv_tcp(c.socket, chunk[:])
		if err == .Interrupted {
			continue
		}
		if err != nil || count <= 0 {
			c.last_error = fmt.aprintf("recv err=%v count=%d", err, count, allocator = context.temp_allocator)
			return "", false
		}
		if _, append_err := append(&c.buffer, ..chunk[:count]); append_err != nil {
			return "", false
		}
	}
}

@(private = "file")
rt_connect :: proc(port: int, c: ^Realtime_Test_Client) -> bool {
	socket, err := net.dial_tcp_from_endpoint({net.IP4_Loopback, port})
	if err != nil {
		return false
	}
	c.socket = socket
	c.buffer = make([dynamic]u8)
	handshake := "GET /v1/realtime?model=lfm3-audio HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
	if !rt_client_send(c, transmute([]u8)handshake) {
		return false
	}
	net.set_option(socket, .Receive_Timeout, 10 * time.Second)
	head: [2048]u8
	head_len := 0
	for {
		count, recv_err := net.recv_tcp(socket, head[head_len:])
		if recv_err == .Interrupted {
			continue
		}
		if recv_err != nil || count <= 0 {
			return false
		}
		head_len += count
		if strings.contains(string(head[:head_len]), "\r\n\r\n") {
			break
		}
	}
	head_text := string(head[:head_len])
	if !strings.has_prefix(head_text, "HTTP/1.1 101 ") {
		return false
	}
	head_end := strings.index(head_text, "\r\n\r\n")
	if head_end >= 0 && head_end + 4 < head_len {
		append(&c.buffer, ..head[head_end + 4:head_len])
	}
	return true
}

@(private = "file")
rt_event_type :: proc(text: string) -> (type_name: string, ok: bool) {
	root, parsed := chat.json_parse(text, context.temp_allocator)
	if !parsed {
		return "", false
	}
	return chat.json_get_string(root, "type")
}

@(private = "file")
rt_wait_for :: proc(c: ^Realtime_Test_Client, wanted: string, timeout := 120 * time.Second) -> (event: string, ok: bool) {
	for {
		got, got_ok := rt_client_read_event(c, timeout)
		if !got_ok {
			return "", false
		}
		type_name, _ := rt_event_type(got)
		c.last_type = type_name
		if type_name == wanted {
			return got, true
		}
		if type_name == "error" {
			c.last_error = got
			return got, false
		}
	}
}

@(private = "file")
realtime_jfk_speech_to_speech :: proc(t: ^testing.T, device: Device) {
	context.allocator = context.temp_allocator
	defer free_all(context.temp_allocator)
	path := modeldir.lfm3_audio_path()
	mmproj_path := modeldir.lfm3_audio_mmproj_path()
	if path == "" || mmproj_path == "" {
		return
	}
	session, opened := open_session(path, 512, 8, device, .Performance, false, options = {mmproj_path = mmproj_path})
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
	if !testing.expect(t, state.config.speech, "speech generator loaded") {
		return
	}
	worker := thread.create_and_start_with_poly_data(state, serve_worker)
	defer {
		if sync.mutex_guard(&state.mutex) {
			state.stopping = true
		}
		sync.cond_broadcast(&state.cond)
		thread.join(worker)
		thread.destroy(worker)
	}
	ts := new(Realtime_Test_Server)
	defer free(ts)
	ts.state = state
	server_thread := thread.create_and_start_with_poly_data(ts, realtime_test_server_run)
	defer {
		http.server_shutdown(&ts.server)
		thread.join(server_thread)
		thread.destroy(server_thread)
	}
	sync.sema_wait(&ts.ready)
	if !testing.expect(t, !ts.failed, "cannot listen") {
		return
	}

	client: Realtime_Test_Client
	if !testing.expect(t, rt_connect(ts.port, &client), "websocket connects") {
		return
	}
	defer {
		net.close(client.socket)
		delete(client.buffer)
	}
	if _, ok := rt_wait_for(&client, "session.created", 10 * time.Second); !testing.expectf(t, ok, "session.created: last_type=%q last_error=%q", client.last_type, client.last_error) {
		return
	}
	// An idle WebSocket session must not hold the generation worker: a second
	// connection and its request have to complete while the first one is idle.
	concurrent: Realtime_Test_Client
	if !testing.expect(t, rt_connect(ts.port, &concurrent), "second websocket connects") {
		return
	}
	defer {
		net.close(concurrent.socket)
		delete(concurrent.buffer)
	}
	if _, ok := rt_wait_for(&concurrent, "session.created", 10 * time.Second); !testing.expect(t, ok, "concurrent session.created") {
		return
	}
	testing.expect(t, rt_client_send_event(&concurrent, `{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"text","text":"Hi."}]}}`))
	if _, ok := rt_wait_for(&concurrent, "conversation.item.created", 10 * time.Second); !testing.expect(t, ok, "concurrent item") {
		return
	}
	testing.expect(t, rt_client_send_event(&concurrent, `{"type":"response.create","response":{"max_output_tokens":1}}`))
	concurrent_done := false
	for {
		event, event_ok := rt_client_read_event(&concurrent, 120 * time.Second)
		if !event_ok {
			break
		}
		type_name, _ := rt_event_type(event)
		if type_name == "response.done" {
			concurrent_done = true
			break
		}
		if type_name == "error" {
			concurrent.last_error = event
			break
		}
	}
	testing.expectf(t, concurrent_done, "concurrent response.done (error %q)", concurrent.last_error)
	update := `{"type":"session.update","session":{"instructions":"Respond with interleaved text and audio.","audio":{"input":{"format":{"type":"audio/pcm","rate":16000}},"output":{"voice":"female","language":"en"}}}}`
	testing.expect(t, rt_client_send_event(&client, update))
	if _, ok := rt_wait_for(&client, "session.updated", 10 * time.Second); !testing.expect(t, ok, "session.updated") {
		return
	}

	wav, read_err := os.read_entire_file_from_path("testdata/audio/jfk.wav", context.allocator)
	if !testing.expect_value(t, read_err, nil) {
		return
	}
	pcm, wav_err := mmproj.decode_wav(wav)
	if !testing.expect_value(t, wav_err, mmproj.Audio_Error.None) {
		return
	}
	defer mmproj.pcm_destroy(&pcm)
	testing.expect_value(t, pcm.sample_rate, 16000)
	pcm16, pcm_err := mmproj.encode_pcm16(pcm.samples, context.allocator)
	if !testing.expect_value(t, pcm_err, mmproj.Audio_Error.None) {
		return
	}
	audio_b64, b64_err := base64.encode(pcm16, allocator = context.allocator)
	if !testing.expect_value(t, b64_err, nil) {
		return
	}
	append_event := strings.concatenate({`{"type":"input_audio_buffer.append","audio":"`, audio_b64, `"}`})
	testing.expect(t, rt_client_send_event(&client, append_event))
	testing.expect(t, rt_client_send_event(&client, `{"type":"input_audio_buffer.commit"}`))
	if _, ok := rt_wait_for(&client, "input_audio_buffer.committed", 10 * time.Second); !testing.expect(t, ok, "commit") {
		return
	}

	response_sent := time.tick_now()
	create := `{"type":"response.create","response":{"max_output_tokens":24}}`
	testing.expect(t, rt_client_send_event(&client, create))

	audio_deltas := 0
	audio_bytes := 0
	transcript := strings.builder_make()
	text_deltas := 0
	first_audio_ms := f64(-1)
	done := false
	error_event := ""
	for {
		event, event_ok := rt_client_read_event(&client, 180 * time.Second)
		if !event_ok {
			break
		}
		type_name, _ := rt_event_type(event)
		root, _ := chat.json_parse(event, context.temp_allocator)
		switch type_name {
		case "response.audio.delta":
			delta, _ := chat.json_get_string(root, "delta")
			decoded, decode_err := base64.decode(delta, base64.DEC_TABLE, context.temp_allocator)
			if decode_err == nil {
				if first_audio_ms < 0 {
					first_audio_ms = time.duration_seconds(time.tick_since(response_sent)) * 1000
					testing.expectf(t, first_audio_ms < 120000, "first audio took %.0f ms", first_audio_ms)
				}
				audio_deltas += 1
				audio_bytes += len(decoded)
			}
		case "response.audio_transcript.delta", "response.text.delta":
			delta, _ := chat.json_get_string(root, "delta")
			if type_name == "response.audio_transcript.delta" {
				strings.write_string(&transcript, delta)
			} else {
				text_deltas += 1
			}
		case "response.done":
			done = true
		case "error":
			error_event = event
		}
		if done || error_event != "" {
			break
		}
	}
	transcript_text := strings.trim_space(strings.to_string(transcript))
	fmt.printfln(
		"realtime jfk: %d audio deltas, %d PCM16 bytes, %d text deltas, transcript %q, first audio %.0f ms, done=%v, error=%q",
		audio_deltas, audio_bytes, text_deltas, transcript_text, first_audio_ms, done, error_event,
	)
	testing.expectf(t, done, "response.done (error %q)", error_event)
	testing.expect(t, audio_deltas > 0 && audio_bytes > 0, "expected audio deltas")
	testing.expect(t, transcript_text != "", "expected a non-empty transcript")
	testing.expect(t, text_deltas > 0, "expected response.text.delta events")
	testing.expect(t, first_audio_ms >= 0, "first audio latency recorded")

	// A second turn keeps the conversation context (the earlier audio item and
	// assistant transcript) and generates another response.
	item_event := `{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"text","text":"Thanks."}]}}`
	testing.expect(t, rt_client_send_event(&client, item_event))
	if _, ok := rt_wait_for(&client, "conversation.item.created", 10 * time.Second); !testing.expect(t, ok, "conversation.item.created") {
		return
	}
	testing.expect(t, rt_client_send_event(&client, `{"type":"response.create","response":{"max_output_tokens":2}}`))
	second_done := false
	second_error := ""
	for {
		event, event_ok := rt_client_read_event(&client, 120 * time.Second)
		if !event_ok {
			break
		}
		type_name, _ := rt_event_type(event)
		if type_name == "response.done" {
			second_done = true
			break
		}
		if type_name == "error" {
			second_error = event
			break
		}
	}
	testing.expectf(t, second_done, "second response.done (error %q)", second_error)
	testing.expect_value(t, second_error, "")

	// Close the WebSocket so the server ends the realtime job before teardown.
	key := [4]u8{0x55, 0x66, 0x77, 0x88}
	close_frame, _ := http.websocket_frame_encode([]u8{0x03, 0xE8}, .Close, true, key, context.temp_allocator)
	testing.expect(t, rt_client_send(&client, close_frame))
	_, _ = rt_client_read_event(&client, 10 * time.Second)
}

@(test)
realtime_jfk_speech_to_speech_streams_audio_and_transcript :: proc(t: ^testing.T) {
	realtime_jfk_speech_to_speech(t, .Cpu)
}

@(test)
realtime_jfk_vk_speech_to_speech_streams_audio_and_transcript :: proc(t: ^testing.T) {
	realtime_jfk_speech_to_speech(t, .Vk)
}

@(test)
serve_routes_realtime :: proc(t: ^testing.T) {
	testing.expect_value(t, serve_kind_of_path("/v1/realtime"), Serve_Kind.Realtime)
	testing.expect_value(t, serve_kind_name(.Realtime), "realtime")
	state := Serve_State{}
	testing.expect_value(t, serve_kind_refusal(&state, .Realtime), "")
	state.config.decision_type = SERVE_DECISION_TYPE
	testing.expect(t, strings.contains(serve_kind_refusal(&state, .Realtime), "/v1/systemone"))
}

@(test)
realtime_release_frees_and_commit_returns_count :: proc(t: ^testing.T) {
	track: mem.Tracking_Allocator
	mem.tracking_allocator_init(&track, context.allocator)
	defer mem.tracking_allocator_destroy(&track)
	alloc := mem.tracking_allocator(&track)

	rt := new(Realtime_Connection, alloc)
	rt.allocator = alloc
	rt.refs = 1
	rt.input_rate = 16000
	rt.session_id = strings.clone("sess_test", alloc)
	rt.instructions = strings.clone("inst", alloc)
	rt.voice = strings.clone("v", alloc)
	rt.language = strings.clone("en", alloc)
	rt.session_instructions = strings.clone("inst", alloc)
	rt.pcm = make([dynamic]u8, alloc)
	rt.items = make([dynamic]Realtime_Item, alloc)

	append(&rt.pcm, 0, 0, 1, 0)
	count, failure := realtime_commit_pcm(rt)
	testing.expect_value(t, failure, "")
	testing.expect_value(t, count, 1)
	testing.expect_value(t, len(rt.items), 1)

	realtime_retain(rt)
	realtime_release(rt)
	testing.expect(t, len(track.allocation_map) > 0, "still retained after first release")

	realtime_release(rt)
	testing.expect_value(t, len(track.allocation_map), 0)
	testing.expect_value(t, len(track.bad_free_array), 0)
}
