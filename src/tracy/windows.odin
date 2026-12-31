package tracy

@(require) import "core:c/libc"
@(require) import "core:fmt"
@(require) import "core:strconv"
@(require) import "core:strings"
@(require) import "core:time"

// The windows of a trace. TERNSHIFT_TRACE_WINDOWS=4096,98304,last,decode keeps
// only the CPU and GPU zones of: the first prefill chunk that starts at or after
// each position, the chunk that ends a prompt, and one decode. Windows open in
// the order of the list, and each only one time. Each has the zone
// `trace.window.NAME`. Memory events, plots and messages stay in the trace: they
// are few, and the reports need them from the start of the run.

when ENABLED {
	@(private)
	WINDOW_LAST :: -1
	@(private)
	WINDOW_DECODE :: -2

	@(private)
	Window :: struct {
		name:     string,
		position: int,
		zone:     Zone,
		started:  time.Tick,
	}

	// Only the thread of the engine changes them. The other threads read `paused`.
	@(private)
	windows: struct {
		list:              [16]Window,
		count, next, open: int,
		// Progress of the prefill that has no trace.
		told:              time.Tick,
		tokens:            int,
	}
	@(private)
	paused: b32

	@(private)
	no_dispatches: bool

	// submissions_only tells that TERNSHIFT_TRACE_SUBMISSIONS=1 leaves out the zone of
	// each dispatch. Its timestamps cost GPU time, thus the zones of the command
	// buffers alone give the true idle time of the GPU.
	submissions_only :: #force_inline proc "contextless" () -> bool {
		return no_dispatches
	}

	@(private)
	windows_init :: proc() {
		no_dispatches = libc.getenv("TERNSHIFT_TRACE_SUBMISSIONS") == "1"
		text := string(libc.getenv("TERNSHIFT_TRACE_WINDOWS"))
		for name in strings.split_iterator(&text, ",") {
			if windows.count == len(windows.list) {
				break
			}
			position, ok := strconv.parse_int(name, 10)
			if !ok || position < 0 {
				// An unknown name never opens, and `end` reports it.
				position = name == "last" ? WINDOW_LAST : name == "decode" ? WINDOW_DECODE : max(int)
			}
			windows.list[windows.count] = {name = name, position = position}
			windows.count += 1
		}
		paused = windows.count > 0
	}

	@(private)
	window_open :: proc() {
		w := &windows.list[windows.next]
		windows.next += 1
		windows.open += 1
		paused = false
		text: [64]u8
		w.zone = zone_begin(fmt.bprintf(text[:], "trace.window.%s", w.name), #location())
		w.started = time.tick_now()
	}

	@(private)
	window_close :: proc(first, position, tokens: int) {
		#reverse for &w in windows.list[first:][:windows.open] {
			seconds := time.duration_seconds(time.tick_since(w.started))
			___tracy_emit_zone_end(w.zone)
			fmt.eprintfln("trace: window trace.window.%s: position %d, %d tokens, %.3f s, %.1f tok/s",
				w.name, position, tokens, seconds, f64(tokens)/max(seconds, 1e-9))
		}
		windows.open = 0
		paused = true
		windows.told = {}
	}
}

// True when the trace holds only windows.
windowed :: #force_inline proc "contextless" () -> bool {
	when ENABLED {
		return windows.count > 0
	} else {
		return false
	}
}

// False outside the windows of a trace that has windows.
recording :: #force_inline proc "contextless" () -> bool {
	when ENABLED {
		return !bool(paused)
	} else {
		return false
	}
}

// Opens the windows that start with this prefill chunk, until the end of the
// scope. `last`: the chunk ends the prompt.
@(deferred_in_out = window_chunk_end)
window_chunk :: #force_inline proc(position, tokens: int, last: bool) -> (first: int) {
	when ENABLED {
		first = windows.next
		// A chunk in the window of a decode is a part of it.
		for windows.next < windows.count && (windows.open == 0 || windows.next > first) {
			at := windows.list[windows.next].position
			if at == WINDOW_DECODE || (at == WINDOW_LAST ? !last : position < at) {
				break
			}
			window_open()
		}
	}
	return
}

@(private)
window_chunk_end :: #force_inline proc(position, tokens: int, last: bool, first: int) {
	when ENABLED {
		if windows.next > first {
			window_close(first, position, tokens)
		} else if windows.next < windows.count && windows.open == 0 {
			now := time.tick_now()
			if windows.told == {} {
				windows.told, windows.tokens = now, 0
				return
			}
			windows.tokens += tokens
			if seconds := time.duration_seconds(time.tick_diff(windows.told, now)); seconds >= 3 {
				fmt.eprintfln("trace: position %d, %.1f tok/s, not traced", position + tokens, f64(windows.tokens)/seconds)
				windows.told, windows.tokens = now, 0
			}
		}
	}
}

// Opens the window of a decode until the end of the scope. `tokens` is read there.
@(deferred_in_out = window_decode_end)
window_decode :: #force_inline proc(position: int, tokens: ^int) -> (first: int) {
	when ENABLED {
		first = windows.next
		if first < windows.count && windows.list[first].position == WINDOW_DECODE {
			window_open()
		}
	}
	return
}

@(private)
window_decode_end :: #force_inline proc(position: int, tokens: ^int, first: int) {
	when ENABLED {
		if windows.next > first {
			window_close(first, position, tokens^)
		}
	}
}
