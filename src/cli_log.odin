package main

import "base:runtime"
import "core:fmt"
import "core:sync"
import "core:time"
import "core:time/datetime"
import "core:time/timezone"

// The server and the router share stderr, so each line is written in one call
// and starts with the local time.

@(private = "file")
log_zone: ^datetime.TZ_Region
@(private = "file")
log_zone_once: sync.Once

@(private)
log_line :: proc(format: string, args: ..any) {
	sync.once_do(&log_zone_once, proc() {
		// The region lives until exit. Without one, the times are UTC.
		context.allocator = runtime.heap_allocator()
		log_zone, _ = timezone.region_load("local")
	})
	stamp: [32]u8
	message := fmt.aprintf(format, ..args, allocator = runtime.heap_allocator())
	defer delete(message, runtime.heap_allocator())
	fmt.eprintf("%s ternshift: %s\n", log_stamp(stamp[:], time.now(), log_zone), message)
}

// log_stamp writes `now` as `2026-12-28 21:53:07.042` in `zone`, or in UTC
// without one.
@(private)
log_stamp :: proc(buffer: []u8, now: time.Time, zone: ^datetime.TZ_Region) -> string {
	utc, ok := time.time_to_datetime(now)
	if !ok {
		return ""
	}
	local := utc
	if zone != nil {
		if shifted, shifted_ok := timezone.datetime_to_tz(utc, zone); shifted_ok {
			local = shifted
		}
	}
	return fmt.bprintf(
		buffer, "%04d-%02d-%02d %02d:%02d:%02d.%03d",
		local.year, local.month, local.day, local.hour, local.minute, local.second, local.nano/1_000_000,
	)
}

// Log_Progress limits the lines of one long operation to one each `every`. It
// measures the speed since the last line too, because the mean hides a drop.
@(private)
Log_Progress :: struct {
	every:      time.Duration,
	started:    time.Tick,
	last:       time.Tick,
	last_count: int,
	lines:      int,
}

@(private)
log_progress_begin :: proc(every: time.Duration) -> Log_Progress {
	now := time.tick_now()
	return {every = every, started = now, last = now}
}

// log_progress_due reports whether a line is due at `count` units of work, with
// the mean speed and the speed since the last line.
@(private)
log_progress_due :: proc(progress: ^Log_Progress, count: int, now: time.Tick) -> (mean, recent: f64, due: bool) {
	since := time.tick_diff(progress.last, now)
	if since < progress.every || count <= progress.last_count {
		return 0, 0, false
	}
	mean = f64(count)/time.duration_seconds(time.tick_diff(progress.started, now))
	recent = f64(count-progress.last_count)/time.duration_seconds(since)
	progress.last, progress.last_count = now, count
	progress.lines += 1
	return mean, recent, true
}
