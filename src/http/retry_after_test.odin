#+test
package http

import "base:runtime"

import "core:strings"
import "core:testing"
import "core:time"

// Retry-After is the provider asking for a delay. The three formats a recipient
// must read are accepted, and everything a value can be instead of one is refused
// rather than guessed at.
@(test)
test_retry_after :: proc(t: ^testing.T) {
	// A decimal number of seconds, including zero, which asks to send again now.
	expect_delay(t, "7", 7 * time.Second)
	expect_delay(t, "0", 0)
	expect_delay(t, " 30 ", 30 * time.Second)

	// An HTTP-date, in each of the three formats RFC 9110 5.6.1 defines.
	future := time.time_add(time.now(), 60 * time.Second)
	date, date_err := date_string(future, context.temp_allocator)
	if !testing.expect_value(t, date_err, runtime.Allocator_Error.None) { return }
	expect_delay_range(t, date, 50 * time.Second, 60 * time.Second)
	expect_delay(t, "Sunday, 06-Nov-94 08:49:37 GMT", 0)
	expect_delay(t, "Sun Nov  6 08:49:37 1994", 0)

	// Not a value this client reads as an instruction.
	expect_no_delay(t, "")
	expect_no_delay(t, "   ")
	expect_no_delay(t, "-1")
	expect_no_delay(t, "+5")
	expect_no_delay(t, "1.5")
	expect_no_delay(t, "soon")
	expect_no_delay(t, "5, 5")
	// The field is not a list, so a comma from a repeated field is not read as two.
	expect_no_delay(t, "5, 10")
	// An RFC 3339 timestamp is not an HTTP date.
	expect_no_delay(t, "2030-01-01T00:00:00Z")

	// Neither form has a length bound: a long digit string is scanned in full.
	// A delay the provider stated is honored however long it is, and one past
	// what a Duration can carry is reported as the longest delay that type has
	// rather than as no delay at all, because a caller that read it as silence
	// would send again.
	expect_delay(t, "31536001", 365 * 24 * time.Hour + time.Second)
	expect_max_delay(t, strings.repeat("1", 300, context.temp_allocator))
	// Leading zeros do not overflow: this is seven seconds, not a huge one.
	expect_delay(t, strings.concatenate({strings.repeat("0", 300, context.temp_allocator), "7"}, context.temp_allocator), 7 * time.Second)

	// Larger than a Duration, in either direction: the longest delay there is.
	expect_max_delay(t, "99999999999999999999")
}

expect_delay :: proc(t: ^testing.T, value: string, expected: time.Duration) {
	delay, present := retry_after_parse(value).?
	if !testing.expectf(t, present, "%q should be a delay", value) { return }
	testing.expectf(t, delay == expected, "%q: expected %v, got %v", value, expected, delay)
}

expect_delay_range :: proc(t: ^testing.T, value: string, low, high: time.Duration) {
	delay, present := retry_after_parse(value).?
	if !testing.expectf(t, present, "%q should be a delay", value) { return }
	testing.expectf(t, delay >= low && delay <= high, "%q: expected %v..%v, got %v", value, low, high, delay)
}

expect_no_delay :: proc(t: ^testing.T, value: string) {
	testing.expectf(t, retry_after_parse(value) == nil, "%q should ask for no delay", value)
}

expect_max_delay :: proc(t: ^testing.T, value: string) {
	delay, present := retry_after_parse(value).?
	if !testing.expectf(t, present, "%q should ask for a delay", value) { return }
	testing.expectf(t, delay == max(time.Duration), "%q: expected the longest delay, got %v", value, delay)
}
