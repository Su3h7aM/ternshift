package http

import "base:intrinsics"
import "core:time"

// retry_after_parse reads the delay a Retry-After field asked for, and returns nil when the
// field is absent or is not the delay-seconds or HTTP-date form RFC 9110 10.2.3 defines.
// Digits are scanned in full without allocating a big integer, and a date is converted
// here at receipt against the wall clock; a date in the past is a delay of zero. A stated
// delay is returned in full unless it is past what a Duration can hold, which becomes that
// type's longest delay rather than nil, because a caller that read it as silence would send
// again.
retry_after_parse :: proc(value: string) -> Maybe(time.Duration) {
	text := trim_ows(value)
	if text == "" { return nil }

	if delay, numeric := retry_after_seconds(text); numeric { return delay }

	// An HTTP-date, and only in the three formats RFC 9110 5.6.1 defines. An
	// ISO 8601 timestamp is not one of them, and is not read as one.
	if at, parsed := date_parse(text); parsed {
		delay := time.diff(time.now(), at)
		if delay <= 0 { return time.Duration(0) }
		return delay
	}
	return nil
}

@(private)
retry_after_seconds :: proc(text: string) -> (time.Duration, bool) {
	for character in text {
		if character < '0' || character > '9' { return 0, false }
	}

	amount: i64
	for character in text {
		scaled, mul_overflow := intrinsics.overflow_mul(amount, 10)
		next, add_overflow := intrinsics.overflow_add(scaled, i64(character - '0'))
		if mul_overflow || add_overflow { return max(time.Duration), true }
		amount = next
	}
	nanoseconds, mul_overflow := intrinsics.overflow_mul(amount, i64(time.Second))
	if mul_overflow { return max(time.Duration), true }
	return time.Duration(nanoseconds), true
}
