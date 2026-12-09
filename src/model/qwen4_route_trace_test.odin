package model

import "core:testing"

@(test)
qwen4_route_trace_counts_set_changes :: proc(t: ^testing.T) {
	ids: [8]u32
	flips: [4]int
	recorded, compared: [4]bool
	trace := Qwen4_Route_Trace {
		ids = ids[:], flips = flips[:], recorded = recorded[:], compared = compared[:],
		rows = 2, layers = 2, top_k = 2, record = true,
	}
	qwen4_route_trace(&trace, 1, 2, []u32{1, 2, 3, 4})
	trace.record = false
	qwen4_route_trace(&trace, 1, 2, []u32{2, 1, 3, 5})
	testing.expect_value(t, flips[2], 0)
	testing.expect_value(t, flips[3], 1)
	testing.expect(t, recorded[2] && recorded[3] && compared[2] && compared[3])
	testing.expect(t, !recorded[0] && !compared[0])
}
