package http

import "base:runtime"
import "core:crypto/legacy/sha1"
import "core:encoding/base64"
import "core:mem"
import "core:nbio"
import "core:sync"

// Draft RFC 6455 is implemented here: the opening handshake, frame parsing and
// serialization, masking, ping/pong and close. A handler upgrades by calling
// websocket_upgrade and returns without responding; the server keeps the socket
// on its connection's event loop until the WebSocket closes.

WS_GUID :: "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
WS_VERSION :: "13"
WS_DEFAULT_MAX_MESSAGE :: 8 * mem.Megabyte
// WS_DEFAULT_MAX_PENDING bounds frames queued from other threads while a send
// is in flight. Overflow drops queued data and closes with 1009.
WS_DEFAULT_MAX_PENDING :: 8 * mem.Megabyte

WebSocket_Opcode :: enum u8 {
	Continuation = 0,
	Text         = 1,
	Binary       = 2,
	Close        = 8,
	Ping         = 9,
	Pong         = 10,
}

WebSocket_Handshake_Error :: enum {
	None,
	Method,
	Version,
	Upgrade,
	Connection,
	Key,
	Version_Number,
}

WebSocket_Frame_Result :: enum {
	Ok,
	Incomplete,
	Protocol_Error,
}

WebSocket_Frame :: struct {
	fin:     bool,
	opcode:  WebSocket_Opcode,
	payload: []u8,
}

WebSocket_Close_Code :: enum u16 {
	Normal          = 1000,
	Going_Away      = 1001,
	Protocol_Error  = 1002,
	Unsupported     = 1003,
	Invalid_Payload = 1007,
	Too_Big         = 1009,
	Internal_Error  = 1011,
}

// websocket_accept_key computes Sec-WebSocket-Accept for a client key.
websocket_accept_key :: proc(key: string, allocator := context.allocator) -> (accept: string, ok: bool) {
	ctx: sha1.Context
	sha1.init(&ctx)
	sha1.update(&ctx, transmute([]byte)key)
	sha1.update(&ctx, transmute([]byte)string(WS_GUID))
	digest: [sha1.DIGEST_SIZE]byte
	sha1.final(&ctx, digest[:])
	encoded, err := base64.encode(digest[:], base64.ENC_TABLE, allocator)
	if err != nil {
		return "", false
	}
	return encoded, true
}

// websocket_negotiate validates an opening handshake and returns the accept
// value for Sec-WebSocket-Accept.
websocket_negotiate :: proc(
	method: Method,
	version: Version,
	upgrade, connection, key, ws_version: string,
	allocator := context.allocator,
) -> (accept: string, result: WebSocket_Handshake_Error) {
	if method != .Get {
		return "", .Method
	}
	if version.major != 1 || version.minor < 1 {
		return "", .Version
	}
	if !list_has_token(upgrade, "websocket") {
		return "", .Upgrade
	}
	if !list_has_token(connection, "upgrade") {
		return "", .Connection
	}
	if ws_version != WS_VERSION {
		return "", .Version_Number
	}
	decoded, err := base64.decode(key, base64.DEC_TABLE, context.temp_allocator, base64.Decode_Options{.Strict})
	if err != nil || len(decoded) != 16 {
		return "", .Key
	}
	accepted, ok := websocket_accept_key(key, allocator)
	if !ok {
		return "", .Key
	}
	return accepted, .None
}

// websocket_frame_encode serializes one frame. A mask key, when given, XORs
// the payload as RFC 6455 requires of client-to-server frames.
websocket_frame_encode :: proc(
	payload: []u8,
	opcode: WebSocket_Opcode,
	fin := true,
	mask: Maybe([4]u8) = nil,
	allocator := context.allocator,
) -> (frame: []u8, err: runtime.Allocator_Error) {
	header_len := 2
	if len(payload) > 65535 {
		header_len = 10
	} else if len(payload) > 125 {
		header_len = 4
	}
	mask_bytes: [4]u8
	masked := false
	if key, has_mask := mask.?; has_mask {
		masked = true
		mask_bytes = key
		header_len += 4
	}
	frame = make([]u8, header_len + len(payload), allocator) or_return
	frame[0] = u8(opcode) | (fin ? 0x80 : 0)
	offset := 2
	length := len(payload)
	switch {
	case length <= 125:
		frame[1] = u8(length)
	case length <= 65535:
		frame[1] = 126
		frame[2] = u8(length >> 8)
		frame[3] = u8(length)
		offset = 4
	case:
		frame[1] = 127
		for index in 0..<8 {
			frame[2 + index] = u8(u64(length) >> u64(56 - index*8))
		}
		offset = 10
	}
	if masked {
		frame[1] |= 0x80
		copy(frame[offset:offset + 4], mask_bytes[:])
		offset += 4
	}
	if masked {
		for value, index in payload {
			frame[offset + index] = value ~ mask_bytes[index % 4]
		}
	} else {
		copy(frame[offset:], payload)
	}
	return frame, nil
}

// websocket_frame_parse reads one frame from the start of `data`. It allocates
// the unmasked payload with `allocator` when it returns .Ok; the caller owns it.
websocket_frame_parse :: proc(
	data: []u8,
	server_side: bool,
	max_payload := WS_DEFAULT_MAX_MESSAGE,
	allocator := context.allocator,
) -> (frame: WebSocket_Frame, consumed: int, result: WebSocket_Frame_Result) {
	if len(data) < 2 {
		return {}, 0, .Incomplete
	}
	first := data[0]
	second := data[1]
	if first & 0x70 != 0 {
		return {}, 0, .Protocol_Error
	}
	frame.fin = first & 0x80 != 0
	raw_opcode := first & 0x0f
	switch raw_opcode {
	case 0, 1, 2, 8, 9, 10:
		frame.opcode = WebSocket_Opcode(raw_opcode)
	case:
		return {}, 0, .Protocol_Error
	}
	masked := second & 0x80 != 0
	if server_side && !masked {
		return {}, 0, .Protocol_Error
	}
	if !server_side && masked {
		return {}, 0, .Protocol_Error
	}
	length := int(second & 0x7f)
	offset := 2
	if length == 126 {
		if len(data) < 4 {
			return {}, 0, .Incomplete
		}
		length = int(data[2]) << 8 | int(data[3])
		offset = 4
	} else if length == 127 {
		if len(data) < 10 {
			return {}, 0, .Incomplete
		}
		if data[2] & 0x80 != 0 {
			return {}, 0, .Protocol_Error
		}
		value: u64
		for index in 0..<8 {
			value = value << 8 | u64(data[2 + index])
		}
		if value > u64(max(max_payload, 0)) || value > u64(max(int)) {
			return {}, 0, .Protocol_Error
		}
		length = int(value)
		offset = 10
	}
	if frame.opcode == .Close || frame.opcode == .Ping || frame.opcode == .Pong {
		if !frame.fin || length > 125 {
			return {}, 0, .Protocol_Error
		}
	}
	if length > max_payload {
		return {}, 0, .Protocol_Error
	}
	mask_key: [4]u8
	if masked {
		if len(data) < offset + 4 {
			return {}, 0, .Incomplete
		}
		copy(mask_key[:], data[offset:offset + 4])
		offset += 4
	}
	if len(data) < offset + length {
		return {}, 0, .Incomplete
	}
	payload, err := make([]u8, length, allocator)
	if err != nil {
		return {}, 0, .Protocol_Error
	}
	if masked {
		for index in 0..<length {
			payload[index] = data[offset + index] ~ mask_key[index % 4]
		}
	} else {
		copy(payload, data[offset:offset + length])
	}
	frame.payload = payload
	return frame, offset + length, .Ok
}

// WebSocket_Callbacks are invoked on the server thread. on_message receives one
// whole text or binary message (fragments already assembled); payload is
// borrowed for the call. on_close runs once when the socket is finished.
WebSocket_Callbacks :: struct {
	user_data:  rawptr,
	on_message: proc(user_data: rawptr, opcode: WebSocket_Opcode, payload: []u8),
	on_close:   proc(user_data: rawptr),
}

// WebSocket is an upgraded connection. The server owns one reference; a handler
// that keeps the pointer past its return calls websocket_retain and releases it
// with websocket_release when done.
WebSocket :: struct {
	allocator:    runtime.Allocator,
	connection:   ^Connection,
	loop:         ^nbio.Event_Loop,
	callbacks:    WebSocket_Callbacks,
	mutex:        sync.Mutex,
	pending:      [dynamic]u8,
	sending:      [dynamic]u8,
	scheduled:    bool,
	tick:         ^nbio.Operation,
	in_flight:    bool,
	closing:      bool,
	close_sent:   bool,
	remote_close: bool,
	ended:        bool,
	end_pending:  bool,
	end_finished: bool,
	failed:       Atomic(bool),
	input:        [dynamic]u8,
	recv_buffer:  [8192]u8,
	recv:         ^nbio.Operation,
	fragments:    [dynamic]u8,
	fragment_op:  WebSocket_Opcode,
	fragmented:   bool,
	max_message:  int,
	max_pending:  int,
	refs:         Atomic(int),
}

@(private)
ws_pending_limit :: proc(ws: ^WebSocket) -> int {
	return ws.max_pending > 0 ? ws.max_pending : WS_DEFAULT_MAX_PENDING
}

// ws_append_control_locked queues a control frame under ws.mutex, discarding
// queued data first when the pending cap would overflow.
@(private)
ws_append_control_locked :: proc(ws: ^WebSocket, frame: []u8) -> bool {
	if len(ws.pending) + len(frame) > ws_pending_limit(ws) {
		clear(&ws.pending)
	}
	if _, err := append(&ws.pending, ..frame); err != nil {
		atomic_store(&ws.failed, true)
		return false
	}
	ws_schedule_locked(ws)
	return true
}

@(private)
ws_abort_close :: proc(ws: ^WebSocket, code: WebSocket_Close_Code) {
	payload := [2]u8{u8(u16(code) >> 8), u8(u16(code))}
	frame, err := websocket_frame_encode(payload[:], .Close, true, nil, ws.allocator)
	if err != nil {
		return
	}
	sync.guard(&ws.mutex)
	if !ws.close_sent && !ws.ended {
		_ = ws_append_control_locked(ws, frame)
		ws.close_sent = true
		ws.closing = true
	}
	delete(frame, ws.allocator)
}

@(private)
ws_queue_frame :: proc(ws: ^WebSocket, frame: []u8) -> bool {
	sync.guard(&ws.mutex)
	if ws.ended || ws.closing || ws.remote_close || atomic_load(&ws.failed) {
		return false
	}
	if len(ws.pending) + len(frame) > ws_pending_limit(ws) {
		if !ws.close_sent {
			clear(&ws.pending)
			too_big := u16(WebSocket_Close_Code.Too_Big)
			payload := [2]u8{u8(too_big >> 8), u8(too_big)}
			reply, err := websocket_frame_encode(payload[:], .Close, true, nil, ws.allocator)
			if err == nil {
				if _, aerr := append(&ws.pending, ..reply); aerr == nil {
					ws.close_sent = true
					ws.closing = true
					ws_schedule_locked(ws)
				} else {
					atomic_store(&ws.failed, true)
				}
				delete(reply, ws.allocator)
			} else {
				atomic_store(&ws.failed, true)
			}
		}
		return false
	}
	if _, err := append(&ws.pending, ..frame); err != nil {
		atomic_store(&ws.failed, true)
		return false
	}
	ws_schedule_locked(ws)
	return true
}

@(private)
ws_schedule_locked :: proc(ws: ^WebSocket) {
	if ws.scheduled || ws.ended {
		return
	}
	ws.scheduled = true
	ws.tick = nbio.next_tick_poly(ws, on_ws_tick, ws.loop)
}

@(private)
on_ws_tick :: proc(_: ^nbio.Operation, ws: ^WebSocket) {
	sync.mutex_lock(&ws.mutex)
	ws.scheduled = false
	ws.tick = nil
	sync.mutex_unlock(&ws.mutex)
	ws_process_input(ws)
	if !ws.in_flight {
		ws_send(ws)
	}
}

@(private)
ws_send :: proc(ws: ^WebSocket) {
	sync.mutex_lock(&ws.mutex)
	if ws.ended {
		sync.mutex_unlock(&ws.mutex)
		return
	}
	should_end := false
	if len(ws.sending) == 0 {
		ws.sending, ws.pending = ws.pending, ws.sending
	}
	should_end = ws.closing || ws.remote_close
	sync.mutex_unlock(&ws.mutex)
	if atomic_load(&ws.failed) {
		sync.mutex_lock(&ws.mutex)
		clear(&ws.sending)
		sync.mutex_unlock(&ws.mutex)
		ws_end(ws)
		return
	}
	if len(ws.sending) > 0 {
		ws.in_flight = true
		nbio.send_poly(ws.connection.socket, {ws.sending[:]}, ws, on_ws_sent)
		return
	}
	if should_end {
		ws_end(ws)
	}
}

@(private)
on_ws_sent :: proc(op: ^nbio.Operation, ws: ^WebSocket) {
	ws.in_flight = false
	if op.send.err != nil {
		atomic_store(&ws.failed, true)
	}
	sync.mutex_lock(&ws.mutex)
	clear(&ws.sending)
	sync.mutex_unlock(&ws.mutex)
	ws_send(ws)
}

@(private)
ws_finish_end :: proc(ws: ^WebSocket) {
	sync.mutex_lock(&ws.mutex)
	if ws.end_finished {
		sync.mutex_unlock(&ws.mutex)
		return
	}
	ws.end_finished = true
	ws.end_pending = false
	sync.mutex_unlock(&ws.mutex)
	if ws.callbacks.on_close != nil {
		ws.callbacks.on_close(ws.callbacks.user_data)
	}
	connection := ws.connection
	ws.connection = nil
	connection_release(connection)
	websocket_release(ws)
}

@(private)
ws_end :: proc(ws: ^WebSocket) {
	already := false
	tick: ^nbio.Operation
	sync.mutex_lock(&ws.mutex)
	already = ws.ended
	if !already {
		ws.ended = true
		tick = ws.tick
		ws.tick = nil
		ws.scheduled = false
	}
	sync.mutex_unlock(&ws.mutex)
	if already {
		return
	}
	if tick != nil {
		nbio.remove(tick)
	}
	if ws.recv != nil {
		// The kernel may still write the recv buffer until cancellation
		// completes. Keep the websocket alive until its callback runs.
		ws.end_pending = true
		nbio.cancel(ws.recv)
		return
	}
	ws_finish_end(ws)
}

@(private)
ws_release_memory :: proc(ws: ^WebSocket) {
	allocator := ws.allocator
	delete(ws.pending)
	delete(ws.sending)
	delete(ws.input)
	delete(ws.fragments)
	free(ws, allocator)
}

websocket_retain :: proc(ws: ^WebSocket) {
	if ws != nil {
		sync.atomic_add(&ws.refs.raw, 1)
	}
}

websocket_release :: proc(ws: ^WebSocket) {
	if ws == nil {
		return
	}
	previous := sync.atomic_sub(&ws.refs.raw, 1)
	if previous == 1 {
		ws_release_memory(ws)
	}
}

// websocket_upgrade performs the opening handshake, sends the 101 response and
// starts reading frames on the connection's server thread. It returns nil and
// answers with a 4xx status when the request is not a valid WebSocket upgrade.
@(require_results)
websocket_upgrade :: proc(
	request: ^Request,
	response: ^Response,
	callbacks: WebSocket_Callbacks,
	allocator := context.allocator,
) -> ^WebSocket {
	assert_on_server_thread()
	if response.sent {
		return nil
	}
	line, has_line := request.line.?
	if !has_line {
		return nil
	}
	upgrade, has_upgrade := headers_get_unsafe(request.headers, "upgrade")
	connection_header, has_connection := headers_get_unsafe(request.headers, "connection")
	key, has_key := headers_get_unsafe(request.headers, "sec-websocket-key")
	version_header, has_version := headers_get_unsafe(request.headers, "sec-websocket-version")
	if !has_upgrade || !has_connection || !has_key || !has_version {
		response.status = .Bad_Request
		_, _ = headers_set_unsafe(&response.headers, "content-type", "text/plain")
		_ = body_set(response, "invalid WebSocket upgrade request")
		respond(response)
		return nil
	}
	accept, result := websocket_negotiate(
		line.method, line.version, upgrade, connection_header, key, version_header, context.temp_allocator,
	)
	if result != .None {
		status: Status = .Bad_Request
		if result == .Version_Number {
			status = .Upgrade_Required
			_, _ = headers_set_unsafe(&response.headers, "sec-websocket-version", WS_VERSION)
		}
		response.status = status
		_, _ = headers_set_unsafe(&response.headers, "content-type", "text/plain")
		_ = body_set(response, "invalid WebSocket handshake")
		respond(response)
		return nil
	}

	ws, err := new(WebSocket, allocator)
	if err != nil {
		response.status = .Internal_Server_Error
		respond(response)
		return nil
	}
	ws^ = {
		allocator   = allocator,
		connection  = response._conn,
		callbacks   = callbacks,
		max_message = WS_DEFAULT_MAX_MESSAGE,
		max_pending = WS_DEFAULT_MAX_PENDING,
	}
	ws.loop = nbio.current_thread_event_loop()
	atomic_store(&ws.refs, 1)
	ws.pending.allocator = allocator
	ws.sending.allocator = allocator
	ws.input.allocator = allocator
	ws.fragments.allocator = allocator

	response.status = .Switching_Protocols
	_, _ = headers_set_unsafe(&response.headers, "upgrade", "websocket")
	_, _ = headers_set_unsafe(&response.headers, "connection", "Upgrade")
	_, _ = headers_set_unsafe(&response.headers, "sec-websocket-accept", accept)
	if heading_err := _response_write_heading(response, -1); heading_err != nil {
		websocket_release(ws)
		response.sent = true
		connection_close(response._conn)
		return nil
	}
	if _, append_err := append(&ws.pending, ..response._buf[:]); append_err != nil {
		websocket_release(ws)
		response.sent = true
		connection_close(response._conn)
		return nil
	}
	clear(&response._buf)
	response.sent = true

	// Bytes the scanner read past the header section may already hold a frame.
	scanner := &response._conn.scanner
	if scanner.start < scanner.end {
		if _, append_err := append(&ws.input, ..scanner.buffer[scanner.start:scanner.end]); append_err != nil {
			response.sent = true
			connection_close(response._conn)
			websocket_release(ws)
			return nil
		}
	}
	scanner.start = 0
	scanner.end = 0
	connection_set_state(response._conn, .Active)
	ws_send(ws)
	ws_start_read(ws)
	if len(ws.input) > 0 {
		sync.mutex_lock(&ws.mutex)
		// Process bytes that arrived with the handshake on the next event-loop
		// turn, never synchronously before the caller can retain `ws` and its
		// callbacks' user data.
		ws_schedule_locked(ws)
		sync.mutex_unlock(&ws.mutex)
	}
	return ws
}

@(private)
ws_start_read :: proc(ws: ^WebSocket) {
	blocked: bool
	sync.mutex_lock(&ws.mutex)
	blocked = ws.ended || ws.closing || ws.remote_close
	sync.mutex_unlock(&ws.mutex)
	if blocked || atomic_load(&ws.failed) {
		return
	}
	if ws.recv != nil {
		return
	}
	ws.recv = nbio.recv_poly(ws.connection.socket, {ws.recv_buffer[:]}, ws, on_ws_read)
}

@(private)
on_ws_read :: proc(op: ^nbio.Operation, ws: ^WebSocket) {
	ws.recv = nil
	sync.mutex_lock(&ws.mutex)
	ended := ws.ended
	end_pending := ws.end_pending
	sync.mutex_unlock(&ws.mutex)
	if ended {
		if end_pending { ws_finish_end(ws) }
		return
	}
	if op.canceled {
		return
	}
	if op.recv.err != nil || op.recv.received == 0 {
		atomic_store(&ws.failed, true)
		sync.mutex_lock(&ws.mutex)
		ws.closing = true
		ws_schedule_locked(ws)
		sync.mutex_unlock(&ws.mutex)
		return
	}
	if _, err := append(&ws.input, ..ws.recv_buffer[:op.recv.received]); err != nil {
		atomic_store(&ws.failed, true)
		sync.mutex_lock(&ws.mutex)
		ws.closing = true
		ws_schedule_locked(ws)
		sync.mutex_unlock(&ws.mutex)
		return
	}
	ws_process_input(ws)
	ws_start_read(ws)
}

@(private)
ws_process_input :: proc(ws: ^WebSocket) {
	for {
		sync.mutex_lock(&ws.mutex)
		stop := ws.ended || ws.closing || ws.remote_close
		sync.mutex_unlock(&ws.mutex)
		if stop {
			return
		}
		frame, consumed, result := websocket_frame_parse(ws.input[:], true, ws.max_message, context.temp_allocator)
		switch result {
		case .Incomplete:
			return
		case .Protocol_Error:
			ws_fail_protocol(ws)
			return
		case .Ok:
		}
		remove_range(&ws.input, 0, consumed)
		ws_handle_frame(ws, frame)
	}
}

@(private)
ws_fail_protocol :: proc(ws: ^WebSocket) {
	ws_abort_close(ws, .Protocol_Error)
	sync.mutex_lock(&ws.mutex)
	ws.closing = true
	ws_schedule_locked(ws)
	sync.mutex_unlock(&ws.mutex)
}

@(private)
ws_handle_frame :: proc(ws: ^WebSocket, frame: WebSocket_Frame) {
	defer delete(frame.payload, context.temp_allocator)
	switch frame.opcode {
	case .Ping:
		pong, err := websocket_frame_encode(frame.payload, .Pong, true, nil, context.temp_allocator)
		if err == nil {
			ws_queue_frame(ws, pong)
		}
	case .Pong:
	case .Close:
		code: WebSocket_Close_Code = .Normal
		if len(frame.payload) >= 2 {
			value := u16(frame.payload[0]) << 8 | u16(frame.payload[1])
			code = WebSocket_Close_Code(value)
		}
		sync.mutex_lock(&ws.mutex)
		if !ws.ended {
			ws.remote_close = true
			if !ws.close_sent {
				payload := [2]u8{u8(u16(code) >> 8), u8(u16(code))}
				reply, err := websocket_frame_encode(payload[:], .Close, true, nil, ws.allocator)
				if err == nil {
					_ = ws_append_control_locked(ws, reply)
					ws.close_sent = true
					ws.closing = true
					delete(reply, ws.allocator)
				}
			}
			ws.closing = true
			// Even when a close was already sent, schedule a turn so an idle
			// socket with nothing in flight runs ws_end and releases the
			// connection.
			ws_schedule_locked(ws)
		}
		sync.mutex_unlock(&ws.mutex)
		if ws.recv != nil {
			// Let the cancellation callback clear ws.recv; ws_end waits for it
			// before freeing the websocket and its recv buffer.
			nbio.cancel(ws.recv)
		}
	case .Text, .Binary:
		if ws.fragmented {
			ws_fail_protocol(ws)
			return
		}
		if frame.fin {
			ws_dispatch_message(ws, frame.opcode, frame.payload)
		} else {
			ws.fragmented = true
			ws.fragment_op = frame.opcode
			clear(&ws.fragments)
			if _, err := append(&ws.fragments, ..frame.payload); err != nil {
				ws_fail_protocol(ws)
			}
		}
	case .Continuation:
		if !ws.fragmented {
			ws_fail_protocol(ws)
			return
		}
		if len(ws.fragments) + len(frame.payload) > ws.max_message {
			ws_fail_protocol(ws)
			return
		}
		if _, err := append(&ws.fragments, ..frame.payload); err != nil {
			ws_fail_protocol(ws)
			return
		}
		if frame.fin {
			opcode := ws.fragment_op
			ws.fragmented = false
			ws_dispatch_message(ws, opcode, ws.fragments[:])
		}
	}
}

@(private)
ws_dispatch_message :: proc(ws: ^WebSocket, opcode: WebSocket_Opcode, payload: []u8) {
	if ws.callbacks.on_message != nil {
		ws.callbacks.on_message(ws.callbacks.user_data, opcode, payload)
	}
}

// websocket_send_text sends one unmasked text frame from any thread.
websocket_send_text :: proc(ws: ^WebSocket, text: string) -> bool {
	if ws == nil {
		return false
	}
	frame, err := websocket_frame_encode(transmute([]u8)text, .Text, true, nil, ws.allocator)
	if err != nil {
		return false
	}
	defer delete(frame, ws.allocator)
	return ws_queue_frame(ws, frame)
}

// websocket_send_binary sends one unmasked binary frame from any thread.
websocket_send_binary :: proc(ws: ^WebSocket, data: []u8) -> bool {
	if ws == nil {
		return false
	}
	frame, err := websocket_frame_encode(data, .Binary, true, nil, ws.allocator)
	if err != nil {
		return false
	}
	defer delete(frame, ws.allocator)
	return ws_queue_frame(ws, frame)
}

// websocket_close sends a close frame with `code` and ends the connection once
// it has been flushed. It may run on any thread and is idempotent.
websocket_close :: proc(ws: ^WebSocket, code: WebSocket_Close_Code = .Normal) {
	if ws == nil {
		return
	}
	payload := [2]u8{u8(u16(code) >> 8), u8(u16(code))}
	frame, err := websocket_frame_encode(payload[:], .Close, true, nil, ws.allocator)
	if err != nil {
		return
	}
	sync.mutex_lock(&ws.mutex)
	if !ws.close_sent && !ws.ended {
		_ = ws_append_control_locked(ws, frame)
		ws.close_sent = true
		ws.closing = true
	}
	sync.mutex_unlock(&ws.mutex)
	delete(frame, ws.allocator)
}
