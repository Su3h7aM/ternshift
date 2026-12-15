package client

import "core:net"
import "core:strconv"
import "core:strings"

Error :: enum {
	None,
	Connect,
	Write,
	Read,
	// Malformed means the peer sent something that is not a valid HTTP/1.1
	// response.
	Malformed,
	// Stopped means a handler returned false.
	Stopped,
}

Header :: struct {
	name:  string,
	value: string,
}

// Handler receives the response. Both callbacks return false to stop reading
// and close the connection; request then returns .Stopped. The headers and
// chunks are borrowed for the call.
Handler :: struct {
	user_data: rawptr,
	head:      proc(user_data: rawptr, status: int, headers: []Header) -> bool,
	body:      proc(user_data: rawptr, chunk: []u8) -> bool,
}

// HEAD_LIMIT bounds the response head, so a peer that never ends it cannot
// make the client buffer without limit.
HEAD_LIMIT :: 64 * 1024

@(private)
Connection :: struct {
	socket: net.TCP_Socket,
	buffer: [dynamic]u8,
	// position is where unread data starts in buffer.
	position: int,
	closed:   bool,
}

// request sends one request to endpoint and streams the response to handler.
// Headers `Host`, `Connection` and `Content-Length` are set here; the caller
// must not pass them.
request :: proc(
	endpoint: net.Endpoint,
	method, target: string,
	headers: []Header,
	body: []u8,
	handler: Handler,
	allocator := context.allocator,
) -> Error {
	socket, dial_err := net.dial_tcp_from_endpoint(endpoint)
	if dial_err != nil {
		return .Connect
	}
	connection := Connection {
		socket = socket,
	}
	connection.buffer.allocator = allocator
	defer {
		net.close(socket)
		delete(connection.buffer)
	}

	builder := strings.builder_make(allocator)
	defer strings.builder_destroy(&builder)
	strings.write_string(&builder, method)
	strings.write_byte(&builder, ' ')
	strings.write_string(&builder, target)
	strings.write_string(&builder, " HTTP/1.1\r\nHost: ")
	strings.write_string(&builder, net.endpoint_to_string(endpoint, context.temp_allocator))
	strings.write_string(&builder, "\r\nConnection: close\r\n")
	if len(body) > 0 || method == "POST" || method == "PUT" || method == "PATCH" {
		strings.write_string(&builder, "Content-Length: ")
		strings.write_int(&builder, len(body))
		strings.write_string(&builder, "\r\n")
	}
	for header in headers {
		strings.write_string(&builder, header.name)
		strings.write_string(&builder, ": ")
		strings.write_string(&builder, header.value)
		strings.write_string(&builder, "\r\n")
	}
	strings.write_string(&builder, "\r\n")
	if !write_all(socket, transmute([]u8)strings.to_string(builder)) || !write_all(socket, body) {
		return .Write
	}

	// Read up to the end of the head.
	head_end := -1
	for head_end < 0 {
		if len(connection.buffer) > HEAD_LIMIT {
			return .Malformed
		}
		if err := fill(&connection); err != .None {
			return err == .Read && len(connection.buffer) == 0 ? .Read : .Malformed
		}
		head_end = find_head_end(connection.buffer[:])
	}
	head := string(connection.buffer[:head_end])
	connection.position = head_end + 4

	status, parsed_headers, head_ok := parse_head(head, allocator)
	defer delete(parsed_headers)
	if !head_ok {
		return .Malformed
	}
	if handler.head != nil && !handler.head(handler.user_data, status, parsed_headers) {
		return .Stopped
	}

	has_body := method != "HEAD" && status >= 200 && status != 204 && status != 304
	if !has_body {
		return .None
	}
	if transfer_encoding, found := header_value(parsed_headers, "transfer-encoding"); found && strings.contains(strings.to_lower(transfer_encoding, context.temp_allocator), "chunked") {
		return read_chunked(&connection, handler)
	}
	if length_text, found := header_value(parsed_headers, "content-length"); found {
		length, length_ok := strconv.parse_int(strings.trim_space(length_text))
		if !length_ok || length < 0 {
			return .Malformed
		}
		return read_exact(&connection, length, handler)
	}
	return read_until_close(&connection, handler)
}

@(private)
write_all :: proc(socket: net.TCP_Socket, data: []u8) -> bool {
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

// fill appends whatever the socket has to the buffer. It reports .Read for
// both an error and an orderly close, with connection.closed telling them
// apart.
@(private)
fill :: proc(connection: ^Connection) -> Error {
	// Drop what was consumed once it is the larger part of the buffer.
	if connection.position > 0 && connection.position == len(connection.buffer) {
		clear(&connection.buffer)
		connection.position = 0
	}
	chunk: [16 * 1024]u8
	count, err := net.recv_tcp(connection.socket, chunk[:])
	if err != nil || count <= 0 {
		connection.closed = true
		return .Read
	}
	if _, append_err := append(&connection.buffer, ..chunk[:count]); append_err != nil {
		return .Read
	}
	return .None
}

@(private)
find_head_end :: proc(buffer: []u8) -> int {
	for index in 0 ..< len(buffer) - 3 {
		if buffer[index] == '\r' && buffer[index + 1] == '\n' && buffer[index + 2] == '\r' && buffer[index + 3] == '\n' {
			return index
		}
	}
	return -1
}

@(private)
parse_head :: proc(head: string, allocator := context.allocator) -> (status: int, headers: []Header, ok: bool) {
	lines := strings.split(head, "\r\n", context.temp_allocator)
	if len(lines) == 0 {
		return
	}
	status_line := lines[0]
	if !strings.has_prefix(status_line, "HTTP/1.") || len(status_line) < 12 {
		return
	}
	code, code_ok := strconv.parse_int(status_line[9:12])
	if !code_ok {
		return
	}
	parsed := make([dynamic]Header, allocator)
	for line in lines[1:] {
		colon := strings.index_byte(line, ':')
		if colon <= 0 {
			delete(parsed)
			return
		}
		append(&parsed, Header{line[:colon], strings.trim_space(line[colon + 1:])})
	}
	return code, parsed[:], true
}

@(private)
header_value :: proc(headers: []Header, name: string) -> (value: string, found: bool) {
	for header in headers {
		if strings.equal_fold(header.name, name) {
			return header.value, true
		}
	}
	return
}

// take hands out up to limit unread bytes (all of them when limit is
// negative), or nothing when the buffer is empty.
@(private)
take :: proc(connection: ^Connection, limit: int) -> []u8 {
	available := connection.buffer[connection.position:]
	count := len(available)
	if limit >= 0 {
		count = min(count, limit)
	}
	connection.position += count
	return available[:count]
}

@(private)
deliver :: proc(handler: Handler, chunk: []u8) -> bool {
	if len(chunk) == 0 || handler.body == nil {
		return true
	}
	return handler.body(handler.user_data, chunk)
}

@(private)
read_until_close :: proc(connection: ^Connection, handler: Handler) -> Error {
	for {
		if !deliver(handler, take(connection, -1)) {
			return .Stopped
		}
		if err := fill(connection); err != .None {
			return .None if connection.closed else err
		}
	}
}

@(private)
read_exact :: proc(connection: ^Connection, length: int, handler: Handler) -> Error {
	remaining := length
	for remaining > 0 {
		chunk := take(connection, remaining)
		remaining -= len(chunk)
		if !deliver(handler, chunk) {
			return .Stopped
		}
		if remaining > 0 && len(chunk) == 0 {
			if err := fill(connection); err != .None {
				return .Read
			}
		}
	}
	return .None
}

// read_line returns the next CRLF terminated line without its terminator.
@(private)
read_line :: proc(connection: ^Connection) -> (line: string, err: Error) {
	for {
		available := connection.buffer[connection.position:]
		for index in 0 ..< len(available) - 1 {
			if available[index] == '\r' && available[index + 1] == '\n' {
				line = string(available[:index])
				connection.position += index + 2
				return line, .None
			}
		}
		if len(available) > HEAD_LIMIT {
			return "", .Malformed
		}
		if fill_err := fill(connection); fill_err != .None {
			return "", .Read
		}
	}
}

@(private)
read_chunked :: proc(connection: ^Connection, handler: Handler) -> Error {
	for {
		line, err := read_line(connection)
		if err != .None {
			return err
		}
		if semicolon := strings.index_byte(line, ';'); semicolon >= 0 {
			line = line[:semicolon]
		}
		size, size_ok := strconv.parse_int(strings.trim_space(line), 16)
		if !size_ok || size < 0 {
			return .Malformed
		}
		if size == 0 {
			// Trailers end with an empty line.
			for {
				trailer, trailer_err := read_line(connection)
				if trailer_err != .None {
					return .None
				}
				if trailer == "" {
					return .None
				}
			}
		}
		if read_err := read_exact(connection, size, handler); read_err != .None {
			return read_err
		}
		terminator, terminator_err := read_line(connection)
		if terminator_err != .None || terminator != "" {
			return .Malformed
		}
	}
}
