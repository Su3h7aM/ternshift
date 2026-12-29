package main

import "core:testing"
import "core:time"
import "core:time/datetime"

// A long answer keeps marks along its whole length, and a prompt that differs
// inside the answer resumes at the last mark before the difference.
@(test)
serve_marks_cover_a_long_answer :: proc(t: ^testing.T) {
	marks: Serve_Marks
	serve_marks_clear(&marks)
	marks.last = 1000
	for position in 1000 ..= 17000 {
		if position-marks.last < marks.interval {
			continue
		}
		marks.last = position
		if marks.count == SERVE_MARKS {
			serve_marks_thin(&marks)
		}
		marks.slots[marks.count].snap.pos = position
		marks.count += 1
	}
	for index in 1 ..< marks.count {
		testing.expect(t, marks.slots[index-1].snap.pos < marks.slots[index].snap.pos)
	}
	testing.expect(t, serve_marks_find(&marks, 1001) == nil)
	for position in ([]int{6000, 11000, 17000}) {
		mark := serve_marks_find(&marks, position)
		if testing.expect(t, mark != nil) {
			testing.expect(t, mark.snap.pos <= position && position-mark.snap.pos <= 2*marks.interval)
		}
	}
	serve_marks_clear(&marks)
	testing.expect(t, serve_marks_find(&marks, 17000) == nil)
}

// The next prompt continues from the engine only when the engine stopped at the
// last token of the answer. Otherwise the tokens stay for the marks.
@(test)
serve_keeps_the_prefix_of_an_answer :: proc(t: ^testing.T) {
	engine := new(Qwen4_Vk_Engine)
	defer free(engine)
	session := Session{engine = engine}
	state := Serve_State{session = &session}
	defer delete(state.cached)
	append(&state.cached, 1, 2, 3)
	engine.state.pos = 3
	serve_settle_prefix(&state, 0, true)
	testing.expect(t, !state.cached_ahead && len(state.cached) == 3)
	engine.state.pos = 5
	serve_settle_prefix(&state, 2, true)
	testing.expect(t, state.cached_ahead && len(state.cached) == 3)
}

@(test)
log_lines_have_a_time_and_a_limit :: proc(t: ^testing.T) {
	buffer: [32]u8
	moment, ok := time.datetime_to_time(datetime.DateTime{{2026, 12, 28}, {21, 53, 7, 42_000_000}, nil})
	testing.expect(t, ok)
	testing.expect_value(t, log_stamp(buffer[:], moment, nil), "2026-12-28 21:53:07.042")

	progress := log_progress_begin(10 * time.Second)
	at :: proc(progress: Log_Progress, seconds: int) -> time.Tick {
		return time.tick_add(progress.started, time.Duration(seconds)*time.Second)
	}
	_, _, due := log_progress_due(&progress, 100, at(progress, 9))
	testing.expect(t, !due)
	mean, recent: f64
	mean, recent, due = log_progress_due(&progress, 1000, at(progress, 10))
	testing.expect(t, due && mean == 100 && recent == 100)
	mean, recent, due = log_progress_due(&progress, 1500, at(progress, 20))
	testing.expect(t, due && mean == 75 && recent == 50)
}
