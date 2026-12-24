package http

import "base:runtime"

import "core:log"
import "core:nbio"
import "core:strconv"
import "core:sync"

// Stream is a chunked response body that another thread produces while the
// connection's server thread sends it. A handler sets the status and headers,
// calls stream_begin on its server thread and hands the Stream to a producer.
// The producer calls stream_write from any thread as data becomes ready and
// stream_finish exactly once at the end; after stream_finish it must not touch
// the Stream again. Each write is sent as soon as the server thread runs, so a
// client sees the body while it is produced, as Server-Sent Events need.
//
// The Stream is heap allocated with the allocator given to stream_begin, which
// must be thread safe because the producer appends with it. The server thread
// frees it after the last byte is sent, or after a failed
// send once the producer has finished. A failed send (the client went away)
// makes stream_failed true; the producer should stop early and still call
// stream_finish.
Stream :: struct {
	allocator:  runtime.Allocator,
	response:   ^Response,
	connection: ^Connection,
	loop:       ^nbio.Event_Loop,
	// mutex guards pending, scheduled and finished.
	mutex:      sync.Mutex,
	pending:    [dynamic]byte,
	scheduled:  bool,
	finished:   bool,
	// failed is set on the server thread and read by the producer.
	failed:     Atomic(bool),
	// sending and in_flight belong to the server thread.
	sending:    [dynamic]byte,
	in_flight:  bool,
	will_close: bool,
	// chunked is false for an HTTP/1.0 client, whose body ends at close.
	chunked:    bool,
	max_pending: int,
}

// stream_begin sends the response head with chunked framing and returns the
// Stream that carries the body. It runs on the server thread that handles the
// request, before the handler returns. HTTP/1.0 clients cannot receive chunked
// content, so they get a close-delimited body instead. On failure nothing was
// sent, the connection closes, and the result is nil.
@(require_results)
stream_begin :: proc(response: ^Response, allocator: runtime.Allocator) -> ^Stream {
	assert_on_server_thread()
	connection := response._conn
	stream, alloc_err := new(Stream, allocator)
	if alloc_err != nil {
		connection_close(connection)
		return nil
	}
	stream.allocator = allocator
	stream.response = response
	stream.connection = connection
	stream.loop = nbio.current_thread_event_loop()
	stream.pending.allocator = allocator
	stream.sending.allocator = allocator

	request := &connection.loop.request
	line, has_line := request.line.?
	close_delimited := has_line && line.version.minor == 0
	header_err: runtime.Allocator_Error
	if close_delimited {
		header_err = headers_set_close(&response.headers)
	} else {
		_, header_err = headers_set_unsafe(&response.headers, "transfer-encoding", "chunked")
	}
	// RFC 9112 9.3: the request body must be read, or the connection closes
	// after this response.
	stream.will_close = close_delimited || response_must_close(request, response)
	if !stream.will_close && request._body_ok == nil && request_has_body(request) {
		header_err = header_err if header_err != nil else headers_set_close(&response.headers)
		stream.will_close = true
	}
	if header_err == nil { header_err = _response_write_heading(response, -1) }
	if header_err == nil {
		_, header_err = append(&stream.sending, ..response._buf[:])
	}
	if header_err != nil {
		stream_free(stream)
		connection_close(connection)
		return nil
	}
	clear(&response._buf)
	response.sent = true
	if stream.will_close { connection_set_state(connection, .Will_Close) }
	if close_delimited { stream.will_close = true }
	stream.chunked = !close_delimited
	stream_send(stream)
	return stream
}

// stream_write queues content for the client. It may run on any thread. It
// reports false when the client is gone or memory ran out; the producer should
// then stop and call stream_finish.
stream_write :: proc(stream: ^Stream, content: []byte) -> bool {
	if len(content) == 0 { return !atomic_load(&stream.failed) }
	if atomic_load(&stream.failed) { return false }
	sync.guard(&stream.mutex)
	assert(!stream.finished, "stream_write after stream_finish")
	if stream.max_pending > 0 && len(content) > stream.max_pending-len(stream.pending)-(stream.chunked ? 20 : 0) {
		return stream_fail_locked(stream)
	}
	if stream.chunked {
		size_text: [16]byte
		if _, err := append(&stream.pending, ..transmute([]byte)strconv.write_int(size_text[:], i64(len(content)), 16)); err != nil {
			return stream_fail_locked(stream)
		}
		if _, err := append(&stream.pending, "\r\n"); err != nil { return stream_fail_locked(stream) }
	}
	if _, err := append(&stream.pending, ..content); err != nil { return stream_fail_locked(stream) }
	if stream.chunked {
		if _, err := append(&stream.pending, "\r\n"); err != nil { return stream_fail_locked(stream) }
	}
	stream_schedule_locked(stream)
	return true
}

// stream_write_string is stream_write for text.
stream_write_string :: proc(stream: ^Stream, content: string) -> bool {
	return stream_write(stream, transmute([]byte)content)
}

// stream_failed reports whether the client can no longer receive the body.
stream_failed :: proc(stream: ^Stream) -> bool {
	return atomic_load(&stream.failed)
}

// stream_finish ends the body. It may run on any thread and must be the
// producer's last call on the Stream.
stream_finish :: proc(stream: ^Stream) {
	sync.guard(&stream.mutex)
	assert(!stream.finished, "stream_finish called twice")
	if stream.chunked && !atomic_load(&stream.failed) {
		if _, err := append(&stream.pending, "0\r\n\r\n"); err != nil {
			atomic_store(&stream.failed, true)
		}
	}
	stream.finished = true
	stream_schedule_locked(stream)
}

@(private)
stream_fail_locked :: proc(stream: ^Stream) -> bool {
	atomic_store(&stream.failed, true)
	return false
}

// stream_schedule_locked asks the server thread to send what is pending. Only
// one tick is queued at a time.
@(private)
stream_schedule_locked :: proc(stream: ^Stream) {
	if stream.scheduled { return }
	stream.scheduled = true
	nbio.next_tick_poly(stream, on_stream_tick, stream.loop)
}

@(private)
on_stream_tick :: proc(_: ^nbio.Operation, stream: ^Stream) {
	if sync.mutex_guard(&stream.mutex) { stream.scheduled = false }
	if !stream.in_flight { stream_send(stream) }
}

// stream_send runs on the server thread: it moves pending bytes into the send
// buffer and sends them, or ends the response once the producer finished and
// everything went out.
@(private)
stream_send :: proc(stream: ^Stream) {
	assert(!stream.in_flight)
	finished: bool
	if sync.mutex_guard(&stream.mutex) {
		if len(stream.sending) == 0 {
			stream.sending, stream.pending = stream.pending, stream.sending
		}
		finished = stream.finished && !stream.scheduled
	}
	if atomic_load(&stream.failed) {
		clear(&stream.sending)
		if finished { stream_end(stream) }
		return
	}
	if len(stream.sending) > 0 {
		stream.in_flight = true
		nbio.send_poly(stream.connection.socket, {stream.sending[:]}, stream, on_stream_sent)
		return
	}
	if finished { stream_end(stream) }
}

@(private)
on_stream_sent :: proc(op: ^nbio.Operation, stream: ^Stream) {
	stream.in_flight = false
	if op.send.err != nil {
		log.debugf("stream send failed: %v", op.send.err)
		atomic_store(&stream.failed, true)
	}
	clear(&stream.sending)
	stream_send(stream)
}

// stream_end returns the connection to its request loop, or closes it after a
// failure or a close-delimited body, and frees the Stream.
@(private)
stream_end :: proc(stream: ^Stream) {
	connection := stream.connection
	failed := atomic_load(&stream.failed)
	close := failed || stream.will_close
	stream_free(stream)
	clean_request_loop(connection, close_connection = close)
}

@(private)
stream_free :: proc(stream: ^Stream) {
	allocator := stream.allocator
	delete(stream.pending)
	delete(stream.sending)
	free(stream, allocator)
}
