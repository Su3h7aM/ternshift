// Package http is HTTP/1.1 as RFC 9110 and RFC 9112 define it: the message
// grammar, and a server that answers with it.
//
// The grammar is methods, versions, request lines, field sections, framing values,
// URLs, dates, status codes, and cookies, and every form the RFCs refuse is refused
// here rather than guessed at. The package comes from the nabla project (itself
// derived from Laytan Laats' odin-http, see LICENSE) without its client side. It
// holds no client, no TLS, and no name resolution, and it knows nothing about
// models or sessions: what a handler decides to answer is the handler's policy,
// and this package only frames it.
//
// A Stream (stream_begin) sends a chunked body that another thread produces,
// each write as soon as the connection's server thread runs, as Server-Sent
// Events need; see stream.odin.
//
// websocket_upgrade (websocket.odin) answers an RFC 6455 opening handshake and
// takes the connection over as a WebSocket: text/binary frames, client
// masking, fragmentation, ping/pong and close, with thread-safe sends. The
// callback handlers run on the connection's server thread.
//
// A Server is bound with listen and run with serve. serve starts one thread per
// Server_Opts.thread_count, or one per core by default, and serves each connection
// on the thread that accepted it. A handler runs on that thread and is given a
// Request and a Response that live in the connection's own growing arena, which the
// request loop resets with free_all between requests: a handler must not keep either
// past its return, and a request body it never read ends the connection instead of
// being read on its behalf. server_shutdown may run on any thread, reaching each
// server thread's event loop under the server's mutex. A message refused before a
// handler saw it is answered with the status the RFCs name for it (400, 414, 431,
// 500, 501, 505), and the connection closes when the rest of the stream can no
// longer be framed.
//
// # Lifetime
//
// headers_init sets the allocator that owns a section's map and every name, value,
// and additional Set-Cookie value header_parse copies into it; headers_destroy
// releases them.
// headers_set clones names and values with that allocator. Replacement and
// removal free the old storage. The server's request_init and response_init take the connection's arena and
// are released with it. A body of unknown length is framed by response_writer_init
// and ended with io.close or io.destroy.
package http
