package model

import "core:fmt"
import "core:os"
import "core:strings"
import "core:testing"

@(test)
test_desktop_probe_balanced_phase :: proc(t: ^testing.T) {
	directory, temp_err := os.make_directory_temp("", "ternshift-desktop-test-*", context.temp_allocator)
	if !testing.expect_value(t, temp_err, nil) {
		return
	}
	defer os.remove_all(directory)
	path := fmt.tprintf("%s/phases", directory)
	key := "TERNSHIFT_DESKTOP_PHASE_FILE"
	previous, present := os.lookup_env(key, context.temp_allocator)
	if !testing.expect_value(t, os.set_env(key, path), nil) {
		return
	}
	defer if present {
		os.set_env(key, previous)
	} else {
		os.unset_env(key)
	}

	testing.expect_value(t, desktop_probe_open(.Performance), nil)
	testing.expect(t, !os.exists(path))
	file := desktop_probe_open(.Balanced)
	if !testing.expect(t, file != nil) {
		return
	}
	defer os.close(file)
	start := desktop_probe_stamp(file)
	testing.expect(t, start > 0)
	desktop_probe_phase(file, "decode", start)
	bytes, err := os.read_entire_file(path, context.temp_allocator)
	if !testing.expect_value(t, err, nil) {
		return
	}
	line := string(bytes)
	testing.expect(t, strings.has_prefix(line, fmt.tprintf("%d ", start)))
	testing.expect(t, strings.has_suffix(line, " decode\n"))
}
