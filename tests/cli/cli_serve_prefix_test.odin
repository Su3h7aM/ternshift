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

// Prefix marks keep the earliest checkpoint when they thin, and a branch in a
// long prompt uses the closest checkpoint before the shared prefix length.
@(test)
serve_prefix_marks_reuse_a_branch :: proc(t: ^testing.T) {
	marks: Serve_Marks
	serve_marks_clear(&marks)
	defer serve_marks_destroy(&marks)
	marks.prefix_count = 5
	positions := [5]int{2048, 18432, 34816, 51200, 67584}
	for position, index in positions {
		marks.prefix[index].snap.pos = position
	}
	marks.count = 2
	marks.slots[0].snap.pos = 90000
	marks.slots[1].snap.pos = 90512

	// A branch before the end of the previous prompt reaches the last prefix
	// mark before the shared prefix, and never an answer mark after it.
	found, is_prefix := serve_marks_find_any(&marks, min(49000, 85000-1))
	testing.expect(t, found != nil && is_prefix && found.snap.pos == 34816)

	// A new chat with the same system prompt reuses the earliest prefix mark.
	found, is_prefix = serve_marks_find_any(&marks, min(4000, 9000-1))
	testing.expect(t, found != nil && is_prefix && found.snap.pos == 2048)

	// Resuming from 34816 for a longer prompt keeps only the matching prefix
	// marks, and the next mark starts after the restored position.
	serve_prefix_resume(&marks, 40000, 34816, 85000)
	testing.expect_value(t, marks.prefix_count, 3)
	testing.expect(t, marks.prefix[2].snap.pos == 34816)
	testing.expect(t, marks.prefix_last >= 34816)
	testing.expect(t, marks.prefix_interval >= SERVE_PREFIX_TOKENS)
}

// The prompt marks are a bounded set: each filling thins them and keeps the
// earliest state, so a long context stays reusable from its start.
@(test)
serve_prefix_marks_stay_bounded :: proc(t: ^testing.T) {
	marks: Serve_Marks
	serve_marks_clear(&marks)
	defer serve_marks_destroy(&marks)
	for position := SERVE_PREFIX_TOKENS; position <= 90000; position += SERVE_PREFIX_TOKENS {
		if position-marks.prefix_last < marks.prefix_interval {
			continue
		}
		marks.prefix_last = position
		if marks.prefix_count == SERVE_PREFIX_MARKS {
			serve_prefix_thin(&marks)
		}
		marks.prefix[marks.prefix_count].snap.pos = position
		marks.prefix_count += 1
	}
	testing.expect(t, marks.prefix_count == SERVE_PREFIX_MARKS)
	testing.expect_value(t, marks.prefix[0].snap.pos, SERVE_PREFIX_TOKENS)
	for index in 1 ..< marks.prefix_count {
		testing.expect(t, marks.prefix[index-1].snap.pos < marks.prefix[index].snap.pos)
	}
	found := serve_marks_find(&marks, 45000)
	testing.expect(t, found != nil && found.snap.pos <= 45000)
	if found != nil {
		testing.expect(t, 45000-found.snap.pos <= marks.prefix_interval)
	}
}

// The later of the prompt checkpoint and the last mark is tried first. An
// unchanged prompt uses the checkpoint at or after the mark, so it returns the
// saved logits and reads no token again.
@(test)
serve_reuse_prefers_the_closest_state :: proc(t: ^testing.T) {
	mark: Serve_Mark
	mark.snap.pos = 90000

	candidates, count := serve_reuse_order(true, 91000, &mark, false)
	testing.expect_value(t, count, 2)
	testing.expect(t, candidates[0].checkpoint && candidates[0].pos == 91000)
	testing.expect(t, !candidates[1].checkpoint && candidates[1].pos == 90000)

	// A checkpoint at the same position as a mark comes first.
	candidates, count = serve_reuse_order(true, 90000, &mark, true)
	testing.expect_value(t, count, 2)
	testing.expect(t, candidates[0].checkpoint && candidates[0].pos == 90000)
	testing.expect(t, !candidates[1].checkpoint && candidates[1].mark_is_prefix)

	// A mark inside the last answer is later than the prompt checkpoint.
	mark.snap.pos = 92000
	candidates, count = serve_reuse_order(true, 91000, &mark, false)
	testing.expect(t, candidates[0].pos == 92000 && candidates[0].mark == &mark && !candidates[0].mark_is_prefix)
	testing.expect(t, candidates[1].checkpoint && candidates[1].pos == 91000)

	// Without a checkpoint, only the mark remains.
	candidates, count = serve_reuse_order(false, 91000, &mark, false)
	testing.expect(t, count == 1 && candidates[0].pos == 92000)

	// Without a mark, only the checkpoint remains.
	candidates, count = serve_reuse_order(true, 91000, nil, false)
	testing.expect(t, count == 1 && candidates[0].checkpoint && candidates[0].pos == 91000)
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
