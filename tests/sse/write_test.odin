package sse

import "core:testing"

// The writer's contract is the same format the parser reads, so the tests are
// mostly round trips: whatever write_event produces, parsing it must yield the
// event it was given.

_write_to_string :: proc(
	buffer: ^[dynamic]u8,
	data: string,
	event_type := "",
	id: Maybe(string) = nil,
	retry_ms: Maybe(i64) = nil,
) -> (
	wire: string,
	err: Write_Error,
) {
	clear(buffer)
	err = write_event(buffer, data, event_type, id, retry_ms)
	return string(buffer[:]), err
}

@(test)
test_write_read_round_trip :: proc(t: ^testing.T) {
	wire: [dynamic]u8
	defer delete(wire)

	// data is the only field written for a default event.
	text, err := _write_to_string(&wire, "hello")
	testing.expect_value(t, err, Write_Error.None)
	testing.expect_value(t, text, "data: hello\n\n")

	recorder: Recorder
	recorder_init(&recorder)
	defer recorder_destroy(&recorder)
	parse(&recorder, text)
	expect_events(t, &recorder, {{type = DEFAULT_EVENT_TYPE, data = "hello"}})

	// Every optional field round-trips.
	all, all_err := _write_to_string(&wire, "body", event_type = "add", id = "42", retry_ms = 1500)
	testing.expect_value(t, all_err, Write_Error.None)
	all_recorder: Recorder
	recorder_init(&all_recorder)
	defer recorder_destroy(&all_recorder)
	parse(&all_recorder, all)
	expect_events(t, &all_recorder, {{type = "add", data = "body", id = "42", retry_ms = 1500}})
}
