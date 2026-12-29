package vk

import "../tracy"
import "core:fmt"
import "core:mem"
import "core:sync"
import "vendor:vulkan"

// GPU markers name the dispatch that hangs. A GPU zone gets its times only after its
// submission completes, thus a trace can never show that dispatch. Here the command
// processor writes the number of a dispatch to host memory when it starts the dispatch
// and when the dispatch is complete, and a failed wait reports the dispatches that
// started and did not complete.
//
// On in a Tracy build and with TERNSHIFT_GPU_TRACE=1, when the device has
// VK_AMD_buffer_marker. The markers add no barrier.

@(private)
GPU_MARKER_SLOTS :: 1 << 16
// The dispatches that a report examines: more than two rounds of the largest model.
@(private)
GPU_MARKER_REPORT_RANGE :: 8192
@(private)
GPU_MARKER_REPORT_LINES :: 48

Gpu_Markers :: struct {
	buffer: Buffer,
	notes:  []Gpu_Marker_Note,
	next:   u32,
}

@(private)
Gpu_Marker_Note :: struct {
	name:    string,
	command: vulkan.CommandBuffer,
	groups:  [3]u32,
}

@(private)
Gpu_Marker_Words :: struct {
	started, complete: u32,
}

@(private)
gpu_markers_wanted :: proc(ctx: ^Compute_Context) -> bool {
	return (tracy.ENABLED || ctx.gpu_trace) &&
	       device_extension_supported(ctx.physical_device, vulkan.AMD_BUFFER_MARKER_EXTENSION_NAME)
}

@(private)
gpu_markers_init :: proc(ctx: ^Compute_Context) -> Vk_Error {
	if !gpu_markers_wanted(ctx) || vulkan.CmdWriteBufferMarkerAMD == nil {
		return .None
	}
	markers := &ctx.markers
	markers.buffer = create_buffer(ctx, GPU_MARKER_SLOTS*size_of(Gpu_Marker_Words), .Readback, {.TRANSFER_DST}) or_return
	mem.zero(markers.buffer.mapped, int(markers.buffer.size))
	markers.notes = make([]Gpu_Marker_Note, GPU_MARKER_SLOTS)
	return .None
}

@(private)
gpu_markers_destroy :: proc(ctx: ^Compute_Context) {
	destroy_buffer(ctx, &ctx.markers.buffer)
	delete(ctx.markers.notes)
	ctx.markers = {}
}

// gpu_marker_begin is immediately before a dispatch. Zero: markers are off.
@(private)
gpu_marker_begin :: proc(command: ^Command, groups: [3]u32 = {}) -> u32 {
	if command.ctx == nil {
		return 0
	}
	markers := &submission_owner(command.ctx).markers
	if markers.notes == nil {
		return 0
	}
	id := sync.atomic_add(&markers.next, 1) + 1
	if id == 0 {
		return 0
	}
	slot := id % GPU_MARKER_SLOTS
	markers.notes[slot] = {command.profile_name, command.buffer, groups}
	vulkan.CmdWriteBufferMarkerAMD(command.buffer, {.TOP_OF_PIPE}, markers.buffer.handle,
		vulkan.DeviceSize(slot*size_of(Gpu_Marker_Words)), id)
	return id
}

@(private)
gpu_marker_end :: proc(command: ^Command, id: u32) {
	if id == 0 {
		return
	}
	markers := &submission_owner(command.ctx).markers
	offset := id%GPU_MARKER_SLOTS*size_of(Gpu_Marker_Words) + u32(offset_of(Gpu_Marker_Words, complete))
	vulkan.CmdWriteBufferMarkerAMD(command.buffer, {.BOTTOM_OF_PIPE}, markers.buffer.handle, vulkan.DeviceSize(offset), id)
}

// gpu_markers_incomplete is the oldest dispatch of the newest `range` that did not
// complete. Zero: all are complete, or markers are off.
gpu_markers_incomplete :: proc(ctx: ^Compute_Context, range: u32 = GPU_MARKER_REPORT_RANGE) -> u32 {
	markers := &submission_owner(ctx).markers
	last := sync.atomic_load(&markers.next)
	if markers.notes == nil || last == 0 {
		return 0
	}
	words := ([^]Gpu_Marker_Words)(markers.buffer.mapped)
	for id in last - min(last, range) + 1 ..= last {
		if words[id%GPU_MARKER_SLOTS].complete != id {
			return id
		}
	}
	return 0
}

// gpu_markers_report writes the dispatches around the oldest incomplete one to
// stderr, to TERNSHIFT_TRACE_FILE and to the trace.
@(private)
gpu_markers_report :: proc(owner: ^Compute_Context) {
	first := gpu_markers_incomplete(owner)
	markers := &owner.markers
	if first == 0 {
		return
	}
	last := sync.atomic_load(&markers.next)
	words := ([^]Gpu_Marker_Words)(markers.buffer.mapped)
	line := fmt.tprintf("gpu.hang: dispatch %d of %d is the oldest that did not complete", first, last)
	trace_logf(owner, "%s", line)
	tracy.message(line)
	for id in first - min(first-1, 8) ..= min(last, first+GPU_MARKER_REPORT_LINES) {
		word := words[id%GPU_MARKER_SLOTS]
		note := markers.notes[id%GPU_MARKER_SLOTS]
		state := "complete" if word.complete == id else ("RUNNING" if word.started == id else "not started")
		line = fmt.tprintf("gpu.hang: #%d %s %s groups=%dx%dx%d buffer=%p",
			id, state, note.name, note.groups.x, note.groups.y, note.groups.z, rawptr(note.command))
		trace_logf(owner, "%s", line)
		tracy.message(line)
	}
}
