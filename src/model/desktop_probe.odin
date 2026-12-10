package model

import "core:fmt"
import "core:os"
import "core:sys/linux"

desktop_probe_open :: proc(profile: Execution_Profile) -> ^os.File {
	if profile == .Balanced {
		path := os.get_env("TERNSHIFT_DESKTOP_PHASE_FILE", context.temp_allocator)
		if path != "" {
			file, err := os.open(path, {.Write, .Create, .Append})
			if err == nil {
				return file
			}
		}
	}
	return nil
}

desktop_probe_stamp :: proc(file: ^os.File) -> i64 {
	if file != nil {
		stamp, err := linux.clock_gettime(.MONOTONIC)
		if err == .NONE {
			return i64(stamp.time_sec)*1_000_000_000 + i64(stamp.time_nsec)
		}
	}
	return 0
}

desktop_probe_phase :: proc(file: ^os.File, name: string, start: i64) {
	if start > 0 {
		end := desktop_probe_stamp(file)
		if end > start {
			fmt.fprintfln(file, "%d %d %s", start, end, name)
		}
	}
}
