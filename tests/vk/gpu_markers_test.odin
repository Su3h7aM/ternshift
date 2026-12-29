package vk

import "core:os"
import "core:strings"
import "core:testing"
import "vendor:vulkan"

// The fake GPU stops in the second dispatch: it starts it and never completes it.
@(private = "file")
stopped_words: []u32

// The report names the dispatch that did not complete, and those around it.
@(test)
gpu_markers_name_the_dispatch_that_hangs :: proc(t: ^testing.T) {
	test_exclusive()
	saved := vulkan.CmdWriteBufferMarkerAMD
	defer vulkan.CmdWriteBufferMarkerAMD = saved
	vulkan.CmdWriteBufferMarkerAMD = proc "system" (_: vulkan.CommandBuffer, stage: vulkan.PipelineStageFlags, _: vulkan.Buffer, offset: vulkan.DeviceSize, id: u32) {
		if id == 1 || (id == 2 && .TOP_OF_PIPE in stage) {
			stopped_words[offset/size_of(u32)] = id
		}
	}
	stopped_words = make([]u32, 2*GPU_MARKER_SLOTS)
	defer delete(stopped_words)

	ctx := new(Compute_Context)
	defer free(ctx)
	ctx.markers.notes = make([]Gpu_Marker_Note, GPU_MARKER_SLOTS)
	defer delete(ctx.markers.notes)
	ctx.markers.buffer.mapped = raw_data(stopped_words)
	testing.expect_value(t, gpu_markers_incomplete(ctx), 0)
	for name in ([]string{"first", "second", "third"}) {
		command := Command{ctx = ctx, profile_name = name}
		gpu_marker_end(&command, gpu_marker_begin(&command, {4, 2, 1}))
	}
	testing.expect_value(t, gpu_markers_incomplete(ctx), 2)

	file, err := os.create_temp_file("", "ternshift-markers-*")
	if !testing.expect_value(t, err, nil) {
		return
	}
	path := strings.clone(os.name(file), context.temp_allocator)
	defer os.remove(path)
	ctx.trace_file = file
	gpu_markers_report(ctx)
	os.close(file)
	text, read_err := os.read_entire_file(path, context.temp_allocator)
	testing.expect_value(t, read_err, nil)
	for want in ([]string{"#1 complete first", "#2 RUNNING second groups=4x2x1", "#3 not started third"}) {
		testing.expectf(t, strings.contains(string(text), want), "no %q in:\n%s", want, text)
	}
}
