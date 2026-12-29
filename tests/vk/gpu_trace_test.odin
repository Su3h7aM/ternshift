package vk

import "core:fmt"
import "core:net"
import "core:os"
import "core:strconv"
import "core:strings"
import "core:testing"

// One cached command buffer, submitted three times. The second submission has no
// retire call.
@(private = "file")
FIXTURE :: `package main

import "core:fmt"
import "repo:tracy"
import "repo:vk"
import "vendor:vulkan"

main :: proc() {
	ctx: vk.Compute_Context
	if vk.vk_init(&ctx) != .None {
		fmt.println("no device")
		tracy.exit(0)
	}
	pipeline, pipeline_err := vk.create_compute_pipeline(&ctx, "vec_add.spv", 3, size_of(u32))
	ensure(pipeline_err == .None)
	set, set_err := vk.allocate_descriptor_set(&ctx, &pipeline)
	ensure(set_err == .None)
	buffers: [3]vk.Buffer
	for &buffer in buffers {
		buffer, _ = vk.create_buffer(&ctx, 1024, .Device_Local)
		values: [256]u32
		ensure(vk.upload_bytes(&ctx, &buffer, (cast([^]u8)&values)[:1024]) == .None)
	}
	conditional := ctx.caps.conditional_rendering
	predicate: vk.Buffer
	if conditional {
		predicate, _ = vk.create_buffer(&ctx, 16, .Host_Visible, {.CONDITIONAL_RENDERING_EXT})
		(cast(^u32)predicate.mapped)^ = 1
		fmt.println("conditional")
	}

	slot := vk.Command_Resources{phase = .Experts, layer = 6}
	command, begin_err := vk.cmd_begin_reuse(&ctx, &slot)
	ensure(begin_err == .None)
	vk.cmd_bind_pipeline(&command, &pipeline)
	ensure(vk.cmd_bind_buffers(&command, set, {&buffers[0], &buffers[1], &buffers[2]}) == .None)
	count := u32(256)
	vk.cmd_push_constants(&command, &pipeline, &count, size_of(count))
	// More zones than one query pool holds.
	for index in 0 ..< 70 {
		if index == 60 {
			vk.cmd_trace_layer(&command, 2)
			vk.cmd_describe_dispatch(&command, rows = 2, cols = 128, bytes = 1024)
		}
		if index == 69 {
			vk.cmd_trace_phase(&command, "named")
		}
		vk.cmd_dispatch(&command, 1)
		vk.cmd_barrier_compute(&command)
	}
	ensure(vk.cmd_traced_phase(&command) == "named")
	vk.cmd_trace_phase(&command, "")
	vk.cmd_trace_layer(&command, 6)
	if conditional {
		vk.cmd_begin_conditional(&command, &predicate, 0)
		vk.cmd_dispatch(&command, 1)
		vk.cmd_barrier_compute(&command)
		vk.cmd_dispatch(&command, 1)
		vk.cmd_end_conditional(&command)
		// The predicate of this block is zero.
		vk.cmd_begin_conditional(&command, &predicate, 4)
		vk.cmd_dispatch(&command, 1)
		vk.cmd_end_conditional(&command)
	}
	ensure(vk.cmd_end_reuse(&ctx, &command, &slot) == .None)

	info := vulkan.FenceCreateInfo{sType = .FENCE_CREATE_INFO}
	fence: vulkan.Fence
	ensure(vulkan.CreateFence(ctx.device, &info, nil, &fence) == .SUCCESS)
	for round in 0 ..< 3 {
		tracy.zone("round")
		if round == 1 {
			ensure(vk.cmd_submit_chain_wait(&ctx, {slot.buffer}, &fence) == .None)
		} else {
			ensure(vk.cmd_submit_reuse(&ctx, &slot) == .None)
			ensure(vk.cmd_wait_reuse(&ctx, &slot) == .None)
		}
	}
	vulkan.DestroyFence(ctx.device, fence, nil)
	ensure(vk.destroy_command_resources(&ctx, &slot) == .None)
	for &buffer in buffers {
		vk.destroy_buffer(&ctx, &buffer)
	}
	vk.destroy_buffer(&ctx, &predicate)
	vk.destroy_compute_pipeline(&ctx, &pipeline)
	ensure(vk.vk_destroy(&ctx) == .None)
	tracy.exit(0)
}
`

// It needs the output of scripts/tracy-lib and passes without it.
@(test)
a_cached_buffer_gives_gpu_zones_for_each_submission :: proc(t: ^testing.T) {
	root :: #directory + "../../"
	capture :: root + "build/tracy/bin/tracy-capture"
	report :: root + "build/tracy/bin/tracy-report"
	if !os.exists(capture) || !os.exists(report) || !os.exists(root + "build/tracy/libTracyClient.a") {
		return
	}
	// A forbidden write must not get to the device.
	if !gpu_trace_is_safe(t) {
		return
	}
	dir, dir_err := os.make_directory_temp("", "ternshift-gpu-trace-*", context.temp_allocator)
	if !testing.expect(t, dir_err == nil) {
		return
	}
	defer os.remove_all(dir)
	program, trace := fmt.tprintf("%s/program", dir), fmt.tprintf("%s/trace.tracy", dir)
	run :: proc(t: ^testing.T, command: []string, env: []string = nil) -> (string, bool) {
		state, stdout, stderr, err := os.process_exec({command = command, env = env}, context.temp_allocator)
		ok := err == nil && state.success
		testing.expectf(t, ok, "%v: %v %s %s", command, err, stdout, stderr)
		return string(stdout), ok
	}
	source := fmt.tprintf("%s/main.odin", dir)
	if !testing.expect(t, os.write_entire_file(source, FIXTURE) == nil) {
		return
	}
	build := make([dynamic]string, context.temp_allocator)
	append(&build, "odin", "build", source, "-file", "-debug", "-collection:repo=" + root + "src",
		"-define:TERNSHIFT_TRACY=true", "-define:TERNSHIFT_RUNTIME_SHADERS=true", fmt.tprintf("-out:%s", program))
	when .Address in ODIN_SANITIZER_FLAGS {
		append(&build, "-sanitize:address")
	}
	if _, built := run(t, build[:]); !built {
		return
	}

	socket, listen_err := net.listen_tcp({net.IP4_Loopback, 0})
	if !testing.expect(t, listen_err == nil) {
		return
	}
	endpoint, _ := net.bound_endpoint(socket)
	net.close(socket)
	port := fmt.tprint(endpoint.port)
	recorder, start_err := os.process_start({command = {"timeout", "-k", "5", "60", capture, "-o", trace, "-p", port}})
	if !testing.expect(t, start_err == nil) {
		return
	}
	environment, _ := os.environ(context.temp_allocator)
	env := make([dynamic]string, context.temp_allocator)
	append(&env, ..environment)
	// The leaks of a Vulkan driver are not part of this test.
	append(&env, fmt.tprintf("TRACY_PORT=%s", port), "TRACY_NO_EXIT=1", "ASAN_OPTIONS=detect_leaks=0")
	output, ran := run(t, {"timeout", "30", program}, env[:])
	state, wait_err := os.process_wait(recorder)
	if !testing.expect(t, ran && wait_err == nil && state.success) || strings.contains(output, "no device") {
		return
	}
	conditional := strings.contains(output, "conditional")

	// The host interval of a round is from the start of gpu.submit to the end of
	// gpu.wait, thus all GPU times of the round are in it.
	Round :: struct {
		start, end:                      i64,
		submissions, dispatches, skipped: int,
		other_layer, shapes, named:      int,
	}
	submits, waits: [dynamic][2]i64
	defer delete(submits)
	defer delete(waits)
	rounds: [3]Round
	copies := 0
	rows, _ := run(t, {report, "zones", trace})
	for pass in 0 ..< 2 {
		text := rows
		for line in strings.split_lines_iterator(&text) {
			field := strings.split(line, "\t", context.temp_allocator)
			if len(field) != 14 || field[0] == "kind" {
				continue
			}
			start, _ := strconv.parse_i64(field[9])
			duration, _ := strconv.parse_i64(field[10])
			end := start + duration
			if pass == 0 {
				if field[0] == "cpu" && field[3] == "round" {
					switch field[4] {
					case "gpu.submit": append(&submits, [2]i64{start, end})
					case "gpu.wait": append(&waits, [2]i64{start, end})
					}
				}
				copies += int(field[0] == "gpu" && field[3] == "one-shot-copy" && strings.has_prefix(field[4], "copy.") && duration > 0)
				continue
			}
			if field[0] != "gpu" || field[5] != "experts" && field[5] != "named" {
				continue
			}
			inside := false
			for &round in rounds {
				if start < round.start || end > round.end || duration <= 0 {
					continue
				}
				inside = true
				switch {
				case field[2] == "0" && field[4] == "experts": round.submissions += 1
				case field[3] == "experts" && field[6] == "gpu skipped groups=1x1x1": round.skipped += 1
				case field[3] == "experts" && field[4] == "vec_add.spv":
					round.named += int(field[5] == "named")
					round.dispatches += 1
					round.other_layer += int(field[8] == "2")
					round.shapes += int(field[6] == "gpu groups=1x1x1 rows=2 cols=128 bytes=1024")
					testing.expect(t, field[8] == "2" || field[8] == "6" && field[6] == "gpu groups=1x1x1", line)
				}
			}
			testing.expectf(t, inside, "not in a round: %s, rounds: %v", line, rounds)
		}
		if pass == 0 {
			if !testing.expect_value(t, len(submits), 3) || !testing.expect_value(t, len(waits), 3) {
				return
			}
			for &round, index in rounds {
				round = {start = submits[index][0], end = waits[index][1]}
			}
		}
	}
	testing.expect_value(t, copies, 3)
	// The reader finds a record for each buffer, also outside of the window.
	summary, _ := run(t, {report, "summary", trace, "--by", "shape", "--within", "round"})
	for want in ([]string{"within: buffers=3 ", " missing=0 lost=0", "groups=1x1x1 rows=2 cols=128 bytes=1024"}) {
		testing.expectf(t, strings.contains(summary, want), "no %q in:\n%s", want, summary)
	}
	testing.expect(t, !conditional || strings.contains(summary, "\nSkipped: 2 dispatches "), summary)
	for bad in ([]string{"INCOMPLETE", "UNKNOWN"}) {
		testing.expectf(t, !strings.contains(summary, bad), "%s in:\n%s", bad, summary)
	}
	messages, _ := run(t, {root + "build/tracy/bin/tracy-csvexport", "-m", trace})
	for round, index in rounds {
		// Without a retire call, the value of the predicate is not sure.
		skipped := int(conditional && index != 1)
		testing.expect_value(t, round.skipped, skipped)
		testing.expect_value(t, round.submissions, 1)
		testing.expect_value(t, round.dispatches, 70 + 3 * int(conditional) - skipped)
		testing.expect_value(t, round.other_layer, 10)
		testing.expect_value(t, round.shapes, 1)
		testing.expect_value(t, round.named, 1)
	}
	// Each submitted buffer has its record.
	buffers := 0
	text := messages
	for line in strings.split_lines_iterator(&text) {
		buffers += int(strings.contains(line, "gpu.batch lane=") && strings.contains(line, " buffers=1 "))
	}
	records := fmt.tprintf(" parent=1 zones=%d untimed=0 missing=0", 70 + 3 * int(conditional))
	testing.expect_value(t, strings.count(messages, records), 3)
	testing.expect_value(t, strings.count(messages, "gpu.buffer lane="), buffers)
	testing.expect(t, strings.contains(messages, "gpu.clock lane=compute mode="), messages)
	testing.expect_value(t, strings.count(messages, "gpu.lost "), 0)
	testing.expect_value(t, strings.count(messages, "untimed: "), 0)
}

@(test)
a_narrow_timestamp_keeps_its_time_after_a_long_idle :: proc(t: ^testing.T) {
	BITS :: 36
	PERIOD :: 10
	SECOND :: i64(1e9)
	// The queue clock wrapped immediately before the first value.
	known := Trace_Clock{trace_unwrap({}, 1, 5, BITS, PERIOD), 50 * SECOND}
	testing.expect(t, known.ticks & (1 << BITS - 1) == 5)
	// A wrap takes 687 s. The host time has an error of 5 s.
	for seconds in ([]i64{-3, 0, 1, 400, 700, 2000, 1_000_000}) {
		ticks := known.ticks + seconds * SECOND / PERIOD
		raw := u64(ticks) & (1 << BITS - 1)
		for wrong in ([]i64{-5, 5}) {
			testing.expect_value(t, trace_unwrap(known, known.ns + (seconds + wrong) * SECOND, raw, BITS, PERIOD), ticks)
		}
		testing.expect(t, ticks > 0)
	}
}
