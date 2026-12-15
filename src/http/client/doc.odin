// Package client is a small blocking HTTP/1.1 client for talking to a server
// on this machine, such as the model instances behind the serve router. It
// sends one request per connection (`Connection: close`) and hands the
// response to callbacks as it arrives, so a Server-Sent Events body reaches
// the caller chunk by chunk.
//
// It targets an IP endpoint and has no TLS, DNS, redirects, retries or
// connection reuse. It is not a general purpose client: point it at a
// loopback address. Each call blocks the calling thread, so run it on a
// thread of its own.
package client
