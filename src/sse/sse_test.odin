package sse

import "core:mem"
import "core:strings"
import "core:testing"

// The parser's contract is the WHATWG HTML Standard's event stream
// interpretation algorithm. Each test names the rule it locks; the examples
// marked "standard example" are the standard's own worked examples.

Recorded_Event :: struct {
	type:     string,
	data:     string,
	id:       string,
	retry_ms: Maybe(i64),
}

Recorder :: struct {
	events:    [dynamic]Recorded_Event,
	allocator: mem.Allocator,
}

recorder_init :: proc(recorder: ^Recorder, allocator := context.allocator) {
	recorder.events = make([dynamic]Recorded_Event, 0, allocator)
	recorder.allocator = allocator
}

recorder_destroy :: proc(recorder: ^Recorder) {
	for &event in recorder.events {
		delete(event.type)
		delete(event.data)
		delete(event.id)
	}
	delete(recorder.events)
	recorder^ = {}
}

record_event :: proc(user_data: rawptr, event: Event) {
	recorder := cast(^Recorder)user_data
	append(
		&recorder.events,
		Recorded_Event {
			type = strings.clone(event.type, recorder.allocator),
			data = strings.clone(event.data, recorder.allocator),
			id = strings.clone(event.id, recorder.allocator),
			retry_ms = event.retry_ms,
		},
	)
}

// parse feeds every chunk in order and then finishes the stream, which is what a
// real reader does when the connection ends.
parse :: proc(recorder: ^Recorder, chunks: ..string) {
	parser: Parser
	parser_init(&parser, record_event, recorder, allocator = recorder.allocator)
	defer parser_destroy(&parser)
	for chunk in chunks {
		// A chunk is bytes on the wire; a string literal is the most readable way
		// to write one in a test.
		_ = parser_feed(&parser, transmute([]u8)chunk)
	}
	_ = parser_finish(&parser)
}

expect_events :: proc(t: ^testing.T, recorder: ^Recorder, expected: []Recorded_Event, loc := #caller_location) {
	testing.expectf(t, len(recorder.events) == len(expected), "%v: expected %d event(s), got %d", loc, len(expected), len(recorder.events))
	for got, i in recorder.events {
		if i >= len(expected) {
			break
		}
		want := expected[i]
		testing.expectf(t, got.type == want.type, "%v: event %d type: expected %q, got %q", loc, i, want.type, got.type)
		testing.expectf(t, got.data == want.data, "%v: event %d data: expected %q, got %q", loc, i, want.data, got.data)
		testing.expectf(t, got.id == want.id, "%v: event %d id: expected %q, got %q", loc, i, want.id, got.id)
		retry_got, retry_got_ok := got.retry_ms.?
		retry_want, retry_want_ok := want.retry_ms.?
		testing.expectf(t, retry_got_ok == retry_want_ok, "%v: event %d retry_present: expected %v, got %v", loc, i, retry_want_ok, retry_got_ok)
		if retry_got_ok && retry_want_ok {
			testing.expectf(t, retry_got == retry_want, "%v: event %d retry_ms: expected %d, got %d", loc, i, retry_want, retry_got)
		}
	}
}

@(test)
test_retry_state :: proc(t: ^testing.T) {
	// The reconnection time is stream state: it persists until changed, a
	// malformed value is ignored rather than fatal, and a digit string wider than
	// the representable time saturates at it.
	recorder: Recorder
	recorder_init(&recorder)
	defer recorder_destroy(&recorder)
	wire :=
		"data: before\n\n" +
		"retry: 5000\ndata: after\n\n" +
		"retry: not a number\ndata: b\n\n" +
		"retry:\ndata: c\n\n" +
		"retry: 50x\ndata: d\n\n" +
		"retry: -1\ndata: e\n\n" +
		"retry: 999999999999999999999999\ndata: f\n\n" +
		"retry: 999999999999999999999999x\ndata: i\n\n" +
		"retry: 0\ndata: g\n\n"
	parse(&recorder, wire)
	expect_events(
		t,
		&recorder,
		{
			{type = "message", data = "before"},
			{type = "message", data = "after", retry_ms = 5000},
			{type = "message", data = "b", retry_ms = 5000},
			{type = "message", data = "c", retry_ms = 5000},
			{type = "message", data = "d", retry_ms = 5000},
			{type = "message", data = "e", retry_ms = 5000},
			{type = "message", data = "f", retry_ms = max(i64)},
			{type = "message", data = "i", retry_ms = max(i64)},
			{type = "message", data = "g", retry_ms = 0},
		},
	)
}

@(test)
test_utf8_decoding :: proc(t: ^testing.T) {
	// Well-formed multi-byte input is preserved byte for byte, and a sequence
	// split across reads is completed before the line is decoded.
	{
		recorder: Recorder
		recorder_init(&recorder)
		defer recorder_destroy(&recorder)
		parse(&recorder, "data: héllo → ✅\n\n")
		expect_events(t, &recorder, {{type = "message", data = "héllo → ✅"}})
	}
	{
		recorder: Recorder
		recorder_init(&recorder)
		defer recorder_destroy(&recorder)
		parse(&recorder, "data: \xE2\x9C", "\x85\n\n")
		expect_events(t, &recorder, {{type = "message", data = "✅"}})
	}
	// Each maximal ill-formed subsequence becomes one replacement character;
	// an encoded U+FFFD is well-formed and kept as itself.
	{
		recorder: Recorder
		recorder_init(&recorder)
		defer recorder_destroy(&recorder)
		parse(&recorder, "data: a\x80b\xFFc\xE2\x82d\n\n")
		expect_events(t, &recorder, {{type = "message", data = "a\uFFFDb\uFFFDc\uFFFDd"}})
	}
	// A sequence cut short at the end of the value is one ill-formed
	// subsequence, not one replacement per missing byte.
	{
		recorder: Recorder
		recorder_init(&recorder)
		defer recorder_destroy(&recorder)
		parse(&recorder, "data: a\xE2\x82\n\ndata: \xF0\x9F\x92\n\n")
		expect_events(t, &recorder, {{type = "message", data = "a\uFFFD"}, {type = "message", data = "\uFFFD"}})
	}
	// A byte that ends one sequence attempt is reprocessed: it may begin a
	// valid sequence of its own. Overlongs, surrogates, and code points past
	// U+10FFFF never begin one.
	{
		recorder: Recorder
		recorder_init(&recorder)
		defer recorder_destroy(&recorder)
		parse(&recorder, "data: \xE2\xC3\xA9\n\ndata: \xC0\xAF\n\ndata: \xED\xA0\x80\n\ndata: \xF4\x90\x80\x80\n\n")
		expect_events(
			t,
			&recorder,
			{
				{type = "message", data = "\uFFFDé"},
				{type = "message", data = "\uFFFD\uFFFD"},
				{type = "message", data = "\uFFFD\uFFFD\uFFFD"},
				{type = "message", data = "\uFFFD\uFFFD\uFFFD\uFFFD"},
			},
		)
	}
	// Boundary sequences are well-formed and kept byte for byte.
	{
		recorder: Recorder
		recorder_init(&recorder)
		defer recorder_destroy(&recorder)
		parse(&recorder, "data: \xE0\xA0\x80\xF4\x8F\xBF\xBF\n\n")
		expect_events(t, &recorder, {{type = "message", data = "\xE0\xA0\x80\xF4\x8F\xBF\xBF"}})
	}
	{
		recorder: Recorder
		recorder_init(&recorder)
		defer recorder_destroy(&recorder)
		parse(&recorder, "data: \xEF\xBF\xBD\n\ndata: \xFF\n\n")
		expect_events(t, &recorder, {{type = "message", data = "\uFFFD"}, {type = "message", data = "\uFFFD"}})
	}
	// The event type and id decode the same way.
	{
		recorder: Recorder
		recorder_init(&recorder)
		defer recorder_destroy(&recorder)
		parse(&recorder, "event: b\xFFd\nid: i\xFFd\ndata: a\n\n")
		expect_events(t, &recorder, {{type = "b\uFFFDd", data = "a", id = "i\uFFFDd"}})
	}
}
