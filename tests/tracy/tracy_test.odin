package tracy

import "core:fmt"
import "core:net"
import "core:os"
import "core:strings"
import "core:testing"

// The program that the test captures.
FIXTURE :: `package main

import "core:thread"
import "core:time"
import "repo:tracy"

work :: proc() {
	tracy.thread_name("worker")
	for i in 0 ..< 5 {
		tracy.zone("work", u64(i))
	}
}

main :: proc() {
	when tracy.ENABLED {
		{
			tracy.zone("first")
			tracy.zone_dynamic("runtime name")
			tracy.message("hello")
			tracy.plot("tokens", 3)
		}
		t := thread.create_and_start(work)
		work()
		thread.destroy(t)

		// Two dispatches of one submission that overlap on the GPU.
		@(static) submit := tracy.Source_Location{"submit", "prefill", "gpu", 0, 0}
		@(static) a := tracy.Source_Location{"a", "prefill", "gpu", 4, 0}
		@(static) b := tracy.Source_Location{"b", "prefill", "gpu", 0, 0}
		name :: "queue"
		tracy.___tracy_emit_gpu_new_context_serial({gpu_time = 1000, period = 1, ctx = 0, type = 2})
		tracy.___tracy_emit_gpu_context_name_serial({ctx = 0, name = name, len = len(name)})
		tracy.___tracy_emit_gpu_zone_begin_serial({srcloc = u64(uintptr(&submit)), query_id = 0, ctx = 0})
		for location, i in ([]^tracy.Source_Location{&a, &b}) {
			tracy.___tracy_emit_gpu_zone_begin_serial({srcloc = u64(uintptr(location)), query_id = u16(2 + 2 * i), ctx = 0})
			tracy.___tracy_emit_gpu_zone_end_serial({query_id = u16(3 + 2 * i), ctx = 0})
		}
		tracy.___tracy_emit_gpu_zone_end_serial({query_id = 1, ctx = 0})
		for time, id in ([]i64{2000, 9000, 2000, 7000, 5000, 9000}) {
			tracy.___tracy_emit_gpu_time_serial({gpu_time = time, query_id = u16(id), ctx = 0})
		}
		// A second queue with one dispatch of 10 s, so that it crosses both windows.
		@(static) long := tracy.Source_Location{"long", "decode", "gpu", 0, 0}
		tracy.___tracy_emit_gpu_new_context_serial({gpu_time = 0, period = 1, ctx = 1, type = 2})
		for location, i in ([]^tracy.Source_Location{&submit, &long}) {
			tracy.___tracy_emit_gpu_zone_begin_serial({srcloc = u64(uintptr(location)), query_id = u16(2 * i), ctx = 1})
		}
		for id in ([]u16{3, 1}) {
			tracy.___tracy_emit_gpu_zone_end_serial({query_id = id, ctx = 1})
		}
		// Tracy reads a large step back in GPU time as a counter overflow.
		for id in ([]u16{0, 2, 3, 1}) {
			tracy.___tracy_emit_gpu_time_serial({gpu_time = 10_000_000_000 if id % 2 == 1 else 0, query_id = id, ctx = 1})
		}
		{
			tracy.zone("test.outer")
			for _ in 0 ..< 2 {
				time.sleep(time.Millisecond)
				tracy.zone("test.window")
				time.sleep(time.Millisecond)
			}
		}
		tracy.message("untimed: copy")
		tracy.exit(0)
	}
}
`

// It needs the output of scripts/tracy-lib and passes without it. It also tests
// the trace reader of scripts/lib/tracy-report.
@(test)
a_capture_gets_every_event_of_a_short_run :: proc(t: ^testing.T) {
	root :: #directory + "../../"
	capture :: root + "build/tracy/bin/tracy-capture"
	export :: root + "build/tracy/bin/tracy-csvexport"
	report :: root + "build/tracy/bin/tracy-report"
	if !os.exists(capture) || !os.exists(export) || !os.exists(report) || !os.exists(root + "build/tracy/libTracyClient.a") {
		return
	}
	dir, dir_err := os.make_directory_temp("", "ternshift-tracy-*", context.temp_allocator)
	if !testing.expect(t, dir_err == nil) {
		return
	}
	defer os.remove_all(dir)
	program := fmt.tprintf("%s/program", dir)
	trace := fmt.tprintf("%s/trace.tracy", dir)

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
	build := []string{"odin", "build", source, "-file", "-collection:repo=" + root + "src", "-define:TERNSHIFT_TRACY=true", fmt.tprintf("-out:%s", program)}
	if _, built := run(t, build); !built {
		return
	}

	// A free port, so that parallel runs do not meet.
	socket, listen_err := net.listen_tcp({net.IP4_Loopback, 0})
	if !testing.expect(t, listen_err == nil) {
		return
	}
	endpoint, _ := net.bound_endpoint(socket)
	net.close(socket)
	port := fmt.tprint(endpoint.port)

	// The capture starts first. timeout stops it if the program never connects.
	// A kill of timeout would leave the capture to run, so always wait for it.
	recorder, start_err := os.process_start({command = {"timeout", "-k", "5", "60", capture, "-o", trace, "-p", port}})
	if !testing.expect(t, start_err == nil) {
		return
	}
	env, _ := os.environ(context.temp_allocator)
	with_port := make([dynamic]string, context.temp_allocator)
	append(&with_port, ..env)
	append(&with_port, fmt.tprintf("TRACY_PORT=%s", port), "TRACY_NO_EXIT=1")
	_, ran := run(t, {"timeout", "30", program}, with_port[:])
	state, wait_err := os.process_wait(recorder)
	if !testing.expect(t, ran && wait_err == nil && state.success) {
		return
	}

	zones, _ := run(t, {export, trace})
	for want in ([]string{"first,", "runtime name,", "work,"}) {
		testing.expectf(t, strings.contains(zones, want), "no zone %q in:\n%s", want, zones)
	}
	events, _ := run(t, {export, "-u", trace})
	testing.expect_value(t, strings.count(events, "\nwork,"), 10)
	rows, _ := run(t, {report, "zones", trace})
	for want in ([]string{"gpu\tqueue\t1\tsubmit\ta\tprefill\tgpu\t4\t3\t", "gpu\tqueue\t1\tsubmit\tb\tprefill\tgpu\t0\t\t", "\t5000\t5000\t"}) {
		testing.expectf(t, strings.contains(rows, want), "no %q in:\n%s", want, rows)
	}
	summary, _ := run(t, {report, "summary", trace, "--json"})
	// The 2000 ns of overlap go in equal parts to a and b: 4000 + 3000 = busy.
	for want in ([]string {
		`"busy_ms":0.007000,"idle_ms":0.000000,"submissions":1`,
		`"name":"a","count":1,"sum_ms":0.005000,"attr_ms":0.004000`,
		`"name":"b","count":1,"sum_ms":0.004000,"attr_ms":0.003000`,
		`{"text":"untimed: copy","count":1}`,
	}) {
		testing.expectf(t, strings.contains(summary, want), "no %q in:\n%s", want, summary)
	}
	// The long dispatch and the outer zone are clipped to the two windows.
	within, _ := run(t, {report, "summary", trace, "--json", "--within", "test.window"})
	head := `"within":{"name":"test.window","windows":2,"ms":`
	if at := strings.index(within, head); testing.expectf(t, at >= 0, "no windows in:\n%s", within) {
		ms := within[at + len(head):]
		ms = ms[:strings.index_byte(ms, '}')]
		for want in ([]string {
			fmt.tprintf(`"name":"long","count":1,"sum_ms":%s`, ms),
			fmt.tprintf(`"name":"test.outer","count":1,"total_ms":%s`, ms),
			fmt.tprintf(`"wall_ms":%s,"busy_ms":%s,"idle_ms":0.000000,"submissions":1`, ms, ms),
		}) {
			testing.expectf(t, strings.contains(within, want), "no %q in:\n%s", want, within)
		}
	}
	state_unknown, _, hint, _ := os.process_exec({command = {report, "summary", trace, "--within", "no.window"}}, context.temp_allocator)
	testing.expectf(t, !state_unknown.success && strings.contains(string(hint), "test.window"), "unknown name: %s", hint)
	messages, _ := run(t, {export, "-m", trace})
	testing.expectf(t, strings.contains(messages, "hello"), "messages:\n%s", messages)
}
