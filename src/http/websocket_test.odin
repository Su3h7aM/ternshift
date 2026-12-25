#+test
package http

import "base:runtime"
import "core:mem"
import "core:net"
import "core:strings"
import "core:sync"
import "core:testing"
import "core:thread"
import "core:time"

@(test)
websocket_handshake_accept_key_matches_rfc_6455 :: proc(t: ^testing.T) {
	accept, ok := websocket_accept_key("dGhlIHNhbXBsZSBub25jZQ==", context.temp_allocator)
	testing.expect(t, ok)
	testing.expect_value(t, accept, "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")
}

@(test)
websocket_negotiate_validates_headers :: proc(t: ^testing.T) {
	version := Version{1, 1}
	accept, result := websocket_negotiate(
		.Get, version, "WebSocket", "keep-alive, Upgrade", "dGhlIHNhbXBsZSBub25jZQ==", "13", context.temp_allocator,
	)
	testing.expect_value(t, result, WebSocket_Handshake_Error.None)
	testing.expect_value(t, accept, "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")
	_, result = websocket_negotiate(.Post, version, "websocket", "upgrade", "dGhlIHNhbXBsZSBub25jZQ==", "13")
	testing.expect_value(t, result, .Method)
	_, result = websocket_negotiate(.Get, Version{1, 0}, "websocket", "upgrade", "dGhlIHNhbXBsZSBub25jZQ==", "13")
	testing.expect_value(t, result, .Version)
	_, result = websocket_negotiate(.Get, version, "h2c", "upgrade", "dGhlIHNhbXBsZSBub25jZQ==", "13")
	testing.expect_value(t, result, .Upgrade)
	_, result = websocket_negotiate(.Get, version, "websocket", "close", "dGhlIHNhbXBsZSBub25jZQ==", "13")
	testing.expect_value(t, result, .Connection)
	_, result = websocket_negotiate(.Get, version, "websocket", "upgrade", "not-base64", "13")
	testing.expect_value(t, result, .Key)
	_, result = websocket_negotiate(.Get, version, "websocket", "upgrade", "dGhlIHNhbXBsZSBub25jZQ==", "8")
	testing.expect_value(t, result, .Version_Number)
}

@(test)
websocket_frames_roundtrip_lengths_and_masking :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	defer free_all(context.temp_allocator)
	sizes := [?]int{0, 5, 125, 126, 65535, 65536}
	key := [4]u8{1, 2, 3, 4}
	for size in sizes {
		payload := make([]u8, size)
		for &value, index in payload {
			value = u8(index * 13 + 7)
		}
		frame, err := websocket_frame_encode(payload, .Binary, true, key, context.temp_allocator)
		testing.expect_value(t, err, nil)
		parsed, consumed, result := websocket_frame_parse(frame, true, len(payload) + 1, context.temp_allocator)
		testing.expect_value(t, result, WebSocket_Frame_Result.Ok)
		testing.expect_value(t, consumed, len(frame))
		testing.expect_value(t, parsed.opcode, WebSocket_Opcode.Binary)
		testing.expect(t, parsed.fin)
		testing.expect_value(t, len(parsed.payload), size)
		for value, index in payload {
			if parsed.payload[index] != value {
				testing.fail_now(t, "masked payload mismatch")
			}
		}
		if size > 0 {
			testing.expect(t, frame[len(frame) - size] != payload[0])
		}
		truncated := frame[:len(frame) - 1] if size > 0 else frame[:1]
		_, _, short_result := websocket_frame_parse(truncated, true, len(payload) + 1, context.temp_allocator)
		testing.expect_value(t, short_result, WebSocket_Frame_Result.Incomplete)
	}
}

@(test)
websocket_frames_reject_protocol_errors :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	defer free_all(context.temp_allocator)
	unmasked, _ := websocket_frame_encode([]u8{1}, .Text, true, nil, context.temp_allocator)
	_, _, result := websocket_frame_parse(unmasked, true, 1024, context.temp_allocator)
	testing.expect_value(t, result, WebSocket_Frame_Result.Protocol_Error)
	bad := []u8{0xC1, 0x80, 0, 0, 0, 0}
	_, _, result = websocket_frame_parse(bad, true, 1024, context.temp_allocator)
	testing.expect_value(t, result, WebSocket_Frame_Result.Protocol_Error)
	ping := make([]u8, 6)
	ping[0] = 0x09
	ping[1] = 0x80
	_, _, result = websocket_frame_parse(ping, true, 1024, context.temp_allocator)
	testing.expect_value(t, result, WebSocket_Frame_Result.Protocol_Error)
	big, _ := websocket_frame_encode([]u8{0, 0}, .Binary, true, [4]u8{0, 0, 0, 0}, context.temp_allocator)
	_, _, result = websocket_frame_parse(big, true, 1, context.temp_allocator)
	testing.expect_value(t, result, WebSocket_Frame_Result.Protocol_Error)
}

@(private = "file")
Echo_User :: struct {
	ws:       ^WebSocket,
	messages: [dynamic]string,
	closed:   bool,
}

@(private = "file")
echo_ws_message :: proc(user_data: rawptr, opcode: WebSocket_Opcode, payload: []u8) {
	user := (^Echo_User)(user_data)
	if opcode == .Text {
		append(&user.messages, strings.clone(string(payload), runtime.heap_allocator()))
		_ = websocket_send_text(user.ws, string(payload))
	}
}

@(private = "file")
echo_ws_close :: proc(user_data: rawptr) {
	user := (^Echo_User)(user_data)
	user.closed = true
}

@(private = "file")
echo_ws_upgrade_handle :: proc(handler: ^Handler, request: ^Request, response: ^Response) {
	user := (^Echo_User)(handler.user_data)
	if request.url.path != "/ws" {
		respond_plain(response, "ok")
		return
	}
	user.ws = websocket_upgrade(
		request, response,
		{user_data = user, on_message = echo_ws_message, on_close = echo_ws_close},
		runtime.heap_allocator(),
	)
}

@(private = "file")
WebSocket_Fixture :: struct {
	server:   Server,
	handler:  Handler,
	user:     Echo_User,
	endpoint: net.Endpoint,
	listened: bool,
	ready:    sync.Sema,
	thread:   ^thread.Thread,
}

@(private = "file")
ws_fixture_start :: proc(t: ^testing.T, fixture: ^WebSocket_Fixture) -> bool {
	fixture.handler = Handler{user_data = &fixture.user, handle = echo_ws_upgrade_handle}
	fixture.thread = thread.create_and_start_with_poly_data(
		fixture,
		proc(fixture: ^WebSocket_Fixture) {
			opts := Default_Server_Opts
			opts.thread_count = 1
			err := listen(&fixture.server, {net.IP4_Loopback, 0}, opts)
			if err == nil {
				ep, ep_err := net.bound_endpoint(fixture.server.tcp_socket)
				fixture.endpoint, fixture.listened = ep, ep_err == nil
			}
			sync.sema_post(&fixture.ready)
			if err == nil {
				_ = serve(&fixture.server, fixture.handler)
			}
		},
	)
	if fixture.thread == nil {
		return false
	}
	sync.sema_wait(&fixture.ready)
	return testing.expect(t, fixture.listened, "the server listens")
}

@(private = "file")
ws_fixture_stop :: proc(fixture: ^WebSocket_Fixture) {
	if fixture.thread == nil {
		return
	}
	server_shutdown(&fixture.server)
	thread.join(fixture.thread)
	thread.destroy(fixture.thread)
	fixture.thread = nil
}

@(private = "file")
ws_client_send :: proc(socket: net.TCP_Socket, data: []u8) -> bool {
	remaining := data
	for len(remaining) > 0 {
		written, err := net.send_tcp(socket, remaining)
		if err != nil || written <= 0 {
			return false
		}
		remaining = remaining[written:]
	}
	return true
}

@(private = "file")
ws_client_read_frame :: proc(
	socket: net.TCP_Socket,
	buffer: ^[dynamic]u8,
	allocator := context.allocator,
) -> (frame: WebSocket_Frame, ok: bool) {
	for {
		parsed, consumed, result := websocket_frame_parse(buffer[:], false, WS_DEFAULT_MAX_MESSAGE, allocator)
		switch result {
		case .Ok:
			remove_range(buffer, 0, consumed)
			return parsed, true
		case .Protocol_Error:
			return {}, false
		case .Incomplete:
		}
		chunk: [1024]u8
		count, err := net.recv_tcp(socket, chunk[:])
		if err == .Interrupted {
			continue
		}
		if err != nil || count <= 0 {
			return {}, false
		}
		if _, append_err := append(buffer, ..chunk[:count]); append_err != nil {
			return {}, false
		}
	}
}

@(test)
websocket_server_echoes_fragments_ping_and_closes :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	defer free_all(context.temp_allocator)
	fixture: WebSocket_Fixture
	if !ws_fixture_start(t, &fixture) {
		return
	}
	defer {
		ws_fixture_stop(&fixture)
		for message in fixture.user.messages {
			delete(message)
		}
		delete(fixture.user.messages)
	}

	socket, dial_err := net.dial_tcp_from_endpoint(fixture.endpoint)
	if !testing.expect(t, dial_err == nil, "dial") {
		return
	}
	defer net.close(socket)
	net.set_option(socket, .Receive_Timeout, 5 * time.Second)
	net.set_option(socket, .Send_Timeout, 5 * time.Second)

	handshake := "GET /ws HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
	testing.expect(t, ws_client_send(socket, transmute([]u8)handshake))

	head: [2048]u8
	head_len := 0
	for {
		count, recv_err := net.recv_tcp(socket, head[head_len:])
		if recv_err == .Interrupted {
			continue
		}
		if recv_err != nil || count <= 0 {
			break
		}
		head_len += count
		if strings.contains(string(head[:head_len]), "\r\n\r\n") {
			break
		}
	}
	head_text := string(head[:head_len])
	testing.expectf(t, strings.has_prefix(head_text, "HTTP/1.1 101 "), "upgrade response: %q", head_text)
	testing.expect(t, strings.contains(strings.to_lower(head_text, context.temp_allocator), "sec-websocket-accept: s3pplmbitxaq9kygzzhzrbk+xoo="), head_text)
	// Leftover bytes after the response head are the start of the first frame.
	buffer: [dynamic]u8
	defer delete(buffer)
	head_end := strings.index(head_text, "\r\n\r\n")
	if head_end >= 0 && head_end + 4 < head_len {
		append(&buffer, ..head[head_end + 4:head_len])
	}
	key := [4]u8{0x12, 0x34, 0x56, 0x78}

	// Text message echoed.
	hello, _ := websocket_frame_encode(transmute([]u8)string("hello"), .Text, true, key, context.temp_allocator)
	testing.expect(t, ws_client_send(socket, hello))
	frame, ok := ws_client_read_frame(socket, &buffer)
	testing.expect(t, ok)
	testing.expect_value(t, frame.opcode, WebSocket_Opcode.Text)
	testing.expect_value(t, string(frame.payload), "hello")

	// Ping gets a pong with the same payload.
	ping, _ := websocket_frame_encode(transmute([]u8)string("p"), .Ping, true, key, context.temp_allocator)
	testing.expect(t, ws_client_send(socket, ping))
	pong, pong_ok := ws_client_read_frame(socket, &buffer)
	testing.expect(t, pong_ok)
	testing.expect_value(t, pong.opcode, WebSocket_Opcode.Pong)
	testing.expect_value(t, string(pong.payload), "p")

	// Fragmented text is assembled before dispatch and echoed.
	first, _ := websocket_frame_encode(transmute([]u8)string("frag"), .Text, false, key, context.temp_allocator)
	second, _ := websocket_frame_encode(transmute([]u8)string("ment"), .Continuation, true, key, context.temp_allocator)
	testing.expect(t, ws_client_send(socket, first))
	testing.expect(t, ws_client_send(socket, second))
	echoed, echo_ok := ws_client_read_frame(socket, &buffer)
	testing.expect(t, echo_ok)
	testing.expect_value(t, echoed.opcode, WebSocket_Opcode.Text)
	testing.expect_value(t, string(echoed.payload), "fragment")

	// Close is echoed and the server ends the connection.
	close_payload := [?]u8{0x03, 0xE8}
	close_frame, _ := websocket_frame_encode(close_payload[:], .Close, true, key, context.temp_allocator)
	testing.expect(t, ws_client_send(socket, close_frame))
	closed, closed_ok := ws_client_read_frame(socket, &buffer)
	testing.expect(t, closed_ok)
	testing.expect_value(t, closed.opcode, WebSocket_Opcode.Close)
	testing.expect_value(t, len(closed.payload), 2)

	// Give the server thread a turn to run its close callback and release.
	ws_fixture_stop(&fixture)
	testing.expect_value(t, len(fixture.user.messages), 2)
	testing.expect_value(t, fixture.user.messages[0], "hello")
	testing.expect_value(t, fixture.user.messages[1], "fragment")
	testing.expect(t, fixture.user.closed)
}

@(test)
websocket_pipelined_close_with_handshake_ends_cleanly :: proc(t: ^testing.T) {
	context.allocator = context.temp_allocator
	defer free_all(context.temp_allocator)
	fixture: WebSocket_Fixture
	if !ws_fixture_start(t, &fixture) {
		return
	}
	defer ws_fixture_stop(&fixture)
	socket, dial_err := net.dial_tcp_from_endpoint(fixture.endpoint)
	if !testing.expect(t, dial_err == nil, "dial") {
		return
	}
	defer net.close(socket)
	net.set_option(socket, .Receive_Timeout, 5 * time.Second)
	net.set_option(socket, .Send_Timeout, 5 * time.Second)

	handshake := "GET /ws HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
	key := [4]u8{0x12, 0x34, 0x56, 0x78}
	close_frame, _ := websocket_frame_encode([]u8{0x03, 0xE8}, .Close, true, key, context.temp_allocator)
	combined := make([]u8, len(handshake) + len(close_frame))
	copy(combined, transmute([]u8)handshake)
	copy(combined[len(handshake):], close_frame)
	testing.expect(t, ws_client_send(socket, combined))

	head: [2048]u8
	head_len := 0
	for {
		count, recv_err := net.recv_tcp(socket, head[head_len:])
		if recv_err == .Interrupted {
			continue
		}
		if recv_err != nil || count <= 0 {
			break
		}
		head_len += count
		if strings.contains(string(head[:head_len]), "\r\n\r\n") {
			break
		}
	}
	head_text := string(head[:head_len])
	testing.expectf(t, strings.has_prefix(head_text, "HTTP/1.1 101 "), "upgrade response: %q", head_text)
	buffer: [dynamic]u8
	defer delete(buffer)
	head_end := strings.index(head_text, "\r\n\r\n")
	if head_end >= 0 && head_end + 4 < head_len {
		append(&buffer, ..head[head_end + 4:head_len])
	}
	closed, closed_ok := ws_client_read_frame(socket, &buffer)
	testing.expect(t, closed_ok)
	testing.expect_value(t, closed.opcode, WebSocket_Opcode.Close)
	ws_fixture_stop(&fixture)
	testing.expect(t, fixture.user.closed)
}

@(test)
websocket_release_frees_on_last_ref :: proc(t: ^testing.T) {
	track: mem.Tracking_Allocator
	mem.tracking_allocator_init(&track, context.allocator)
	defer mem.tracking_allocator_destroy(&track)
	alloc := mem.tracking_allocator(&track)

	ws := new(WebSocket, alloc)
	ws.allocator = alloc
	ws.refs.raw = 1
	ws.pending = make([dynamic]u8, alloc)
	append(&ws.pending, 1, 2, 3)
	ws.sending = make([dynamic]u8, alloc)
	append(&ws.sending, 4, 5)
	ws.input = make([dynamic]u8, alloc)
	append(&ws.input, 6)
	ws.fragments = make([dynamic]u8, alloc)
	append(&ws.fragments, 7)

	websocket_retain(ws)
	websocket_release(ws)
	testing.expect(t, len(track.allocation_map) > 0, "still retained after first release")

	websocket_release(ws)
	testing.expect_value(t, len(track.allocation_map), 0)
	testing.expect_value(t, len(track.bad_free_array), 0)
}
