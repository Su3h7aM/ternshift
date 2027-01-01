// The bindings follow public/tracy/TracyC.h of Tracy 0.15.1,
// Copyright (c) 2017-2026, Bartosz Taudul, BSD-3-Clause.
package tracy

import "base:runtime"
@(require) import "core:fmt"
@(require) import "core:c/libc"
@(require) import "core:sync"
@(require) import "core:time"

ENABLED :: #config(TERNSHIFT_TRACY, false)
WAIT_MS :: #config(TERNSHIFT_TRACY_WAIT_MS, 200)

Source_Location :: struct {
	name, function, file: cstring,
	line, color:          u32,
}
// connection_id exists because the client has TRACY_ON_DEMAND.
Zone_Context :: struct {
	id:            u32,
	active:        i32,
	connection_id: u64,
}
Gpu_Time_Data :: struct {
	gpu_time: i64,
	query_id: u16,
	ctx:      u8,
}
Gpu_Zone_Begin_Data :: struct {
	srcloc:   u64,
	query_id: u16,
	ctx:      u8,
}
Gpu_Zone_Begin_Callstack_Data :: struct {
	srcloc:   u64,
	depth:    i32,
	query_id: u16,
	ctx:      u8,
}
Gpu_Zone_End_Data :: struct {
	query_id: u16,
	ctx:      u8,
}
Gpu_New_Context_Data :: struct {
	gpu_time: i64,
	period:   f32,
	ctx:      u8,
	flags:    u8,
	type:     u8,
}
Gpu_Context_Name_Data :: struct {
	ctx:  u8,
	name: cstring,
	len:  u16,
}
Gpu_Calibration_Data :: struct {
	gpu_time:  i64,
	cpu_delta: i64,
	ctx:       u8,
}
Gpu_Time_Sync_Data :: struct {
	gpu_time: i64,
	ctx:      u8,
}

// One GPU zone with its times in ticks.
Gpu_Zone :: struct {
	srcloc:     ^Source_Location,
	start, end: i64,
}
// scripts/lib/tracy-client.cpp explains the fields.
Gpu_Group :: struct {
	connection:          u64,
	text:                string,
	zones:               []Gpu_Zone,
	gpu_time, cpu_delta: i64,
	ctx:                 u8,
	calibrate:           b8,
}

when ENABLED {
	foreign import client {"../../build/tracy/libTracyClient.a", "system:stdc++", "system:pthread", "system:dl"}

	@(default_calling_convention = "c")
	foreign client {
		___tracy_set_thread_name :: proc(name: cstring) ---
		___tracy_alloc_srcloc :: proc(line: u32, source: [^]u8, source_len: uint, function: [^]u8, function_len: uint, color: u32) -> u64 ---
		___tracy_alloc_srcloc_name :: proc(line: u32, source: [^]u8, source_len: uint, function: [^]u8, function_len: uint, name: [^]u8, name_len: uint, color: u32) -> u64 ---
		___tracy_emit_zone_begin :: proc(srcloc: ^Source_Location, active: i32) -> Zone_Context ---
		___tracy_emit_zone_begin_alloc :: proc(srcloc: u64, active: i32) -> Zone_Context ---
		___tracy_emit_zone_end :: proc(ctx: Zone_Context) ---
		___tracy_emit_zone_text :: proc(ctx: Zone_Context, text: [^]u8, size: uint) ---
		___tracy_emit_zone_name :: proc(ctx: Zone_Context, text: [^]u8, size: uint) ---
		___tracy_emit_zone_value :: proc(ctx: Zone_Context, value: u64) ---
		// The server reads plot and frame names later: they must stay valid.
		___tracy_emit_plot :: proc(name: cstring, value: f64) ---
		// A pool name must stay valid and have one address.
		___tracy_emit_memory_alloc_named :: proc(ptr: rawptr, size: uint, name: cstring) ---
		___tracy_emit_memory_free_named :: proc(ptr: rawptr, name: cstring) ---
		___tracy_emit_logString :: proc(severity: i8, color, callstack_depth: i32, size: uint, text: [^]u8) ---
		___tracy_emit_frame_mark :: proc(name: cstring) ---
		___tracy_emit_frame_mark_start :: proc(name: cstring) ---
		___tracy_emit_frame_mark_end :: proc(name: cstring) ---
		___tracy_emit_message_appinfo :: proc(text: [^]u8, size: uint) ---
		___tracy_connected :: proc() -> i32 ---
		// From scripts/lib/tracy-client.cpp.
		ternshift_tracy_connection_id :: proc() -> u64 ---
		// Zero: that connection is closed, and nothing was sent.
		ternshift_tracy_gpu_group :: proc(group: ^Gpu_Group) -> i32 ---
		___tracy_get_time :: proc() -> i64 ---

		___tracy_emit_gpu_zone_begin :: proc(data: Gpu_Zone_Begin_Data) ---
		___tracy_emit_gpu_zone_begin_callstack :: proc(data: Gpu_Zone_Begin_Callstack_Data) ---
		___tracy_emit_gpu_zone_begin_alloc :: proc(data: Gpu_Zone_Begin_Data) ---
		___tracy_emit_gpu_zone_begin_alloc_callstack :: proc(data: Gpu_Zone_Begin_Callstack_Data) ---
		___tracy_emit_gpu_zone_end :: proc(data: Gpu_Zone_End_Data) ---
		___tracy_emit_gpu_time :: proc(data: Gpu_Time_Data) ---
		___tracy_emit_gpu_new_context :: proc(data: Gpu_New_Context_Data) ---
		___tracy_emit_gpu_context_name :: proc(data: Gpu_Context_Name_Data) ---
		___tracy_emit_gpu_calibration :: proc(data: Gpu_Calibration_Data) ---
		___tracy_emit_gpu_time_sync :: proc(data: Gpu_Time_Sync_Data) ---
		___tracy_emit_gpu_zone_begin_serial :: proc(data: Gpu_Zone_Begin_Data) ---
		___tracy_emit_gpu_zone_begin_callstack_serial :: proc(data: Gpu_Zone_Begin_Callstack_Data) ---
		___tracy_emit_gpu_zone_begin_alloc_serial :: proc(data: Gpu_Zone_Begin_Data) ---
		___tracy_emit_gpu_zone_begin_alloc_callstack_serial :: proc(data: Gpu_Zone_Begin_Callstack_Data) ---
		___tracy_emit_gpu_zone_end_serial :: proc(data: Gpu_Zone_End_Data) ---
		___tracy_emit_gpu_time_serial :: proc(data: Gpu_Time_Data) ---
		___tracy_emit_gpu_new_context_serial :: proc(data: Gpu_New_Context_Data) ---
		___tracy_emit_gpu_context_name_serial :: proc(data: Gpu_Context_Name_Data) ---
		___tracy_emit_gpu_calibration_serial :: proc(data: Gpu_Calibration_Data) ---
		___tracy_emit_gpu_time_sync_serial :: proc(data: Gpu_Time_Sync_Data) ---
	}

	Zone :: Zone_Context

	@(init, private)
	wait_for_capture :: proc "contextless" () {
		context = runtime.default_context()
		windows_init()
		no_exit := libc.getenv("TRACY_NO_EXIT")
		forever := no_exit != nil && (cast([^]u8)no_exit)[0] == '1'
		start := time.tick_now()
		for ___tracy_connected() == 0 && (forever || time.tick_since(start) < WAIT_MS * time.Millisecond) {
			time.sleep(time.Millisecond)
		}
	}
} else {
	Zone :: struct {}
}

when ENABLED {
	ZONE_SITES :: 8

	@(private)
	Zone_Site :: struct {
		location: Source_Location,
		state:    u32, // 0: empty, 1: in work, 2: ready
	}

	@(private)
	zone_site_is :: #force_inline proc "contextless" (site: ^Zone_Site, loc: runtime.Source_Code_Location) -> bool {
		return sync.atomic_load_explicit(&site.state, .Acquire) == 2 && site.location.line == u32(loc.line) &&
			rawptr(site.location.file) == rawptr(raw_data(loc.file_path))
	}

	@(private)
	zone_site :: #force_no_inline proc "contextless" (sites: []Zone_Site, name: cstring, loc: runtime.Source_Code_Location) -> ^Zone_Site {
		for &site in sites {
			if _, first := sync.atomic_compare_exchange_strong(&site.state, 0, 1); first {
				site.location = {name, cstring(raw_data(loc.procedure)), cstring(raw_data(loc.file_path)), u32(loc.line), 0}
				sync.atomic_store_explicit(&site.state, 2, .Release)
			}
			for sync.atomic_load_explicit(&site.state, .Acquire) != 2 {
				sync.cpu_relax()
			}
			if zone_site_is(&site, loc) {
				return &site
			}
		}
		return &sites[0]
	}
}

// A zone with a constant name. Each call site has its source location. After
// ZONE_SITES sites of one name, the others share the first location.
@(deferred_out = zone_end)
zone :: #force_inline proc "contextless" ($name: cstring, value: Maybe(u64) = nil, loc := #caller_location) -> (z: Zone) {
	when ENABLED {
		@(static) sites: [ZONE_SITES]Zone_Site
		site := &sites[0]
		if !zone_site_is(site, loc) {
			site = zone_site(sites[:], name, loc)
		}
		z = ___tracy_emit_zone_begin(&site.location, i32(!paused))
		if v, ok := value.?; ok {
			___tracy_emit_zone_value(z, v)
		}
	}
	return
}

// A zone with a name that is known only at run time. It copies the strings.
@(deferred_out = zone_end)
zone_dynamic :: #force_inline proc "contextless" (name: string, value: Maybe(u64) = nil, loc := #caller_location) -> (z: Zone) {
	when ENABLED {
		if paused {
			return
		}
		z = zone_begin(name, loc)
		if v, ok := value.?; ok {
			___tracy_emit_zone_value(z, v)
		}
	}
	return
}

when ENABLED {
	@(private)
	zone_begin :: proc "contextless" (name: string, loc: runtime.Source_Code_Location) -> Zone {
		return ___tracy_emit_zone_begin_alloc(___tracy_alloc_srcloc_name(
			u32(loc.line),
			raw_data(loc.file_path), len(loc.file_path),
			raw_data(loc.procedure), len(loc.procedure),
			raw_data(name), len(name),
			0,
		), 1)
	}
}

@(private)
zone_end :: #force_inline proc "contextless" (z: Zone) {
	when ENABLED {
		___tracy_emit_zone_end(z)
	}
}

// Starts a zone that the caller ends with `zone_end_manual`. Use it when the
// text of the zone depends on the work inside it.
zone_begin_manual :: #force_inline proc "contextless" (name: string, loc := #caller_location) -> (z: Zone) {
	when ENABLED {
		z = zone_begin(name, loc)
	}
	return
}

zone_end_manual :: #force_inline proc "contextless" (z: Zone) {
	when ENABLED {
		___tracy_emit_zone_end(z)
	}
}

zone_text :: #force_inline proc "contextless" (z: Zone, text: string) {
	when ENABLED {
		___tracy_emit_zone_text(z, raw_data(text), len(text))
	}
}

zone_value :: #force_inline proc "contextless" (z: Zone, value: u64) {
	when ENABLED {
		___tracy_emit_zone_value(z, value)
	}
}

// Names longer than 63 bytes are cut.
@(disabled = !ENABLED)
thread_name :: proc "contextless" (name: string) {
	when ENABLED {
		buffer: [64]u8
		runtime.copy_from_string(buffer[:63], name)
		___tracy_set_thread_name(cstring(&buffer[0]))
	}
}

@(disabled = !ENABLED)
plot :: proc "contextless" ($name: cstring, value: f64) {
	when ENABLED {
		___tracy_emit_plot(name, value)
	}
}

// Memory events of a named pool. `name` is the same pointer at each call.
@(disabled = !ENABLED)
memory_alloc :: proc "contextless" (ptr: u64, size: u64, name: cstring) {
	when ENABLED {
		___tracy_emit_memory_alloc_named(rawptr(uintptr(ptr)), uint(size), name)
	}
}

@(disabled = !ENABLED)
memory_free :: proc "contextless" (ptr: u64, name: cstring) {
	when ENABLED {
		___tracy_emit_memory_free_named(rawptr(uintptr(ptr)), name)
	}
}

// Gives a zone the text "bytes=N": the size of the data that it reads or copies.
@(disabled = !ENABLED)
zone_bytes :: proc "contextless" (z: Zone, bytes: u64) {
	when ENABLED {
		context = runtime.default_context()
		text: [32]u8
		zone_text(z, fmt.bprintf(text[:], "bytes=%d", bytes))
	}
}

@(disabled = !ENABLED)
message :: proc "contextless" (text: string) {
	when ENABLED {
		___tracy_emit_logString(2, 0, 0, len(text), raw_data(text)) // 2: info
	}
}

@(disabled = !ENABLED)
app_info :: proc "contextless" (text: string) {
	when ENABLED {
		___tracy_emit_message_appinfo(raw_data(text), len(text))
	}
}

@(disabled = !ENABLED)
frame_mark :: proc "contextless" () {
	when ENABLED {
		___tracy_emit_frame_mark(nil)
	}
}

connected :: #force_inline proc "contextless" () -> bool {
	when ENABLED {
		return ___tracy_connected() != 0
	} else {
		return false
	}
}

// The id of the connection that gets the events now, as in Zone_Context.
connection_id :: #force_inline proc "contextless" () -> u64 {
	when ENABLED {
		return ternshift_tracy_connection_id()
	} else {
		return 0
	}
}

// Marks the end of a run that ended normally. The trace reader calls a trace
// without this mark incomplete. A window that never occurred ends the process with 1.
@(disabled = !ENABLED)
end :: proc "contextless" (code: int) {
	when ENABLED {
		context = runtime.default_context()
		code := code
		missing := windows.list[windows.next:windows.count]
		for w in missing {
			fmt.eprintfln("trace: window %q never occurred", w.name)
			code = max(code, 1)
		}
		text: [32]u8
		message(fmt.bprintf(text[:], "trace.end code=%d", code))
		if len(missing) > 0 {
			libc.exit(i32(code))
		}
	}
}

// Like os.exit, but the client can send its last events first. No thread can
// have an open zone: the capture waits for its end, and the process for the capture.
exit :: proc "contextless" (code: int) -> ! {
	when ENABLED {
		end(code)
		libc.exit(i32(code))
	} else {
		runtime.exit(code)
	}
}
