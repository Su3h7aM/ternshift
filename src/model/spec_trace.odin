package model

@(require) import "core:fmt"
@(require) import "core:strings"
import "core:time"
@(require) import "../tracy"

// Spec_Trace_Round is one speculative round for the trace. A field of zero is
// left out, except the counts of tokens.
@(private)
Spec_Trace_Round :: struct {
	kind:                                     string,
	depth, drafted, accepted, emitted, nodes: int,
	// trunk: the plain step of a round that did not verify its draft.
	draft_ns, verify_ns, commit_ns, trunk_ns: u64,
}

// spec_trace_round sends one spec.round record. tracy-report reads it, and takes
// the time of the message as the end of the round.
@(private, disabled = !tracy.ENABLED)
spec_trace_round :: proc(round: Spec_Trace_Round, start: time.Tick) {
	total := u64(time.tick_since(start))
	buffer: [320]u8
	text := strings.builder_from_bytes(buffer[:])
	fmt.sbprintf(&text, "spec.round kind=%s depth=%d drafted=%d accepted=%d emitted=%d", round.kind, round.depth, round.drafted, round.accepted, round.emitted)
	if round.nodes > 0 {
		fmt.sbprintf(&text, " nodes=%d", round.nodes)
	}
	names := [?]string{"draft_ns", "verify_ns", "commit_ns", "trunk_ns"}
	for ns, i in ([?]u64{round.draft_ns, round.verify_ns, round.commit_ns, round.trunk_ns}) {
		if ns > 0 {
			fmt.sbprintf(&text, " %s=%d", names[i], ns)
		}
	}
	fmt.sbprintf(&text, " total_ns=%d", total)
	tracy.message(strings.to_string(text))
}

// spec_trace_plain sends one spec.plain record: a step with no draft in a
// speculative run. `reason` is paused, no_draft, gate, first or end.
@(private, disabled = !tracy.ENABLED)
spec_trace_plain :: proc(kind, reason: string, emitted: int, start: time.Tick) {
	total := u64(time.tick_since(start))
	buffer: [160]u8
	tracy.message(fmt.bprintf(buffer[:], "spec.plain kind=%s reason=%s emitted=%d total_ns=%d", kind, reason, emitted, total))
}
