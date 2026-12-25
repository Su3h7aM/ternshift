package client

import "core:net"
import "core:strings"
import "core:testing"
import "core:thread"

Canned :: struct {
	listener: net.TCP_Socket,
	response: string,
	// pieces, when set, are sent one by one to exercise short reads.
	pieces:   []string,
	received: [dynamic]u8,
}

canned_serve :: proc(canned: ^Canned) {
	socket, _, accept_err := net.accept_tcp(canned.listener)
	if accept_err != nil {
		return
	}
	defer net.close(socket)
	buffer: [4096]u8
	for {
		count, err := net.recv_tcp(socket, buffer[:])
		if err == .Interrupted {
			continue
		}
		if err != nil || count <= 0 {
			return
		}
		append(&canned.received, ..buffer[:count])
		text := string(canned.received[:])
		if head_end := strings.index(text, "\r\n\r\n"); head_end >= 0 {
			// The test requests carry at most a short body.
			if !strings.contains(text, "Content-Length: ") || len(text) >= head_end + 4 + 5 {
				break
			}
		}
	}
	if canned.pieces != nil {
		for piece in canned.pieces {
			_ = write_all(socket, transmute([]u8)piece)
		}
	} else {
		_ = write_all(socket, transmute([]u8)canned.response)
	}
}

Collected :: struct {
	status:  int,
	headers: [dynamic]string,
	body:    [dynamic]u8,
	stop_at: int,
}

collect_head :: proc(user_data: rawptr, status: int, headers: []Header) -> bool {
	collected := (^Collected)(user_data)
	collected.status = status
	for header in headers {
		append(&collected.headers, strings.concatenate({header.name, "=", header.value}, context.temp_allocator))
	}
	return true
}

collect_body :: proc(user_data: rawptr, chunk: []u8) -> bool {
	collected := (^Collected)(user_data)
	append(&collected.body, ..chunk)
	return collected.stop_at == 0 || len(collected.body) < collected.stop_at
}

// run_canned serves `canned` once on loopback and sends a request to it.
run_canned :: proc(t: ^testing.T, canned: ^Canned, collected: ^Collected, body: []u8 = nil) -> Error {
	listener, listen_err := net.listen_tcp({net.IP4_Loopback, 0})
	testing.expect_value(t, listen_err, nil)
	defer net.close(listener)
	canned.listener = listener
	endpoint, endpoint_err := net.bound_endpoint(listener)
	testing.expect_value(t, endpoint_err, nil)
	worker := thread.create_and_start_with_poly_data(canned, canned_serve)
	defer thread.destroy(worker)
	err := request(
		endpoint,
		body == nil ? "GET" : "POST",
		"/x?y=1",
		{{"X-Test", "yes"}},
		body,
		Handler{user_data = collected, head = collect_head, body = collect_body},
	)
	thread.join(worker)
	return err
}

@(test)
reads_content_length_body :: proc(t: ^testing.T) {
	canned := Canned {
		response = "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 5\r\n\r\nhello",
	}
	defer delete(canned.received)
	collected: Collected
	defer delete(collected.body)
	defer delete(collected.headers)
	testing.expect_value(t, run_canned(t, &canned, &collected), Error.None)
	testing.expect_value(t, collected.status, 200)
	testing.expect_value(t, string(collected.body[:]), "hello")
	testing.expect(t, strings.has_prefix(string(canned.received[:]), "GET /x?y=1 HTTP/1.1\r\n"))
	testing.expect(t, strings.contains(string(canned.received[:]), "X-Test: yes\r\n"))
	testing.expect(t, strings.contains(string(canned.received[:]), "Connection: close\r\n"))
}

@(test)
decodes_chunked_body_split_across_reads :: proc(t: ^testing.T) {
	pieces := []string{"HTTP/1.1 200 OK\r\nTransfer-Enc", "oding: chunked\r\n\r\n3\r\nhe", "l\r\n2;ext=1\r\nlo\r\n", "0\r\nTrailer: x\r\n\r\n"}
	canned := Canned {
		pieces = pieces,
	}
	defer delete(canned.received)
	collected: Collected
	defer delete(collected.body)
	defer delete(collected.headers)
	testing.expect_value(t, run_canned(t, &canned, &collected), Error.None)
	testing.expect_value(t, string(collected.body[:]), "hello")
}

@(test)
reads_close_delimited_body_and_posts :: proc(t: ^testing.T) {
	canned := Canned {
		response = "HTTP/1.0 404 Not Found\r\n\r\nmissing",
	}
	defer delete(canned.received)
	collected: Collected
	defer delete(collected.body)
	defer delete(collected.headers)
	testing.expect_value(t, run_canned(t, &canned, &collected, transmute([]u8)string("12345")), Error.None)
	testing.expect_value(t, collected.status, 404)
	testing.expect_value(t, string(collected.body[:]), "missing")
	testing.expect(t, strings.has_prefix(string(canned.received[:]), "POST /x?y=1 HTTP/1.1\r\n"))
	testing.expect(t, strings.has_suffix(string(canned.received[:]), "\r\n\r\n12345"))
	testing.expect(t, strings.contains(string(canned.received[:]), "Content-Length: 5\r\n"))
}

@(test)
handler_can_stop_the_transfer :: proc(t: ^testing.T) {
	canned := Canned {
		response = "HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\nabcdef",
	}
	defer delete(canned.received)
	collected := Collected {
		stop_at = 1,
	}
	defer delete(collected.body)
	defer delete(collected.headers)
	testing.expect_value(t, run_canned(t, &canned, &collected), Error.Stopped)
}

@(test)
rejects_garbage_and_truncated_bodies :: proc(t: ^testing.T) {
	garbage := Canned {
		response = "not http\r\n\r\n",
	}
	defer delete(garbage.received)
	collected: Collected
	defer delete(collected.body)
	defer delete(collected.headers)
	testing.expect_value(t, run_canned(t, &garbage, &collected), Error.Malformed)

	truncated := Canned {
		response = "HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nabc",
	}
	defer delete(truncated.received)
	collected2: Collected
	defer delete(collected2.body)
	defer delete(collected2.headers)
	testing.expect_value(t, run_canned(t, &truncated, &collected2), Error.Read)
}

@(test)
connect_refused_is_reported :: proc(t: ^testing.T) {
	// Bound but not listening: the port refuses connections and no other process can take it.
	socket, socket_err := net.create_socket(.IP4, .TCP)
	testing.expect_value(t, socket_err, nil)
	defer net.close(socket)
	testing.expect_value(t, net.bind(socket, {net.IP4_Loopback, 0}), nil)
	endpoint, endpoint_err := net.bound_endpoint(socket.(net.TCP_Socket))
	testing.expect_value(t, endpoint_err, nil)
	err := request(endpoint, "GET", "/", nil, nil, {})
	testing.expect_value(t, err, Error.Connect)
}
