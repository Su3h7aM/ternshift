package tracy

import "core:fmt"
import "core:net"
import "core:os"
import "core:strings"
import "core:testing"

// The program that the test captures.
FIXTURE :: `package main

import "core:thread"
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

		location := tracy.Source_Location{"gpu work", "main", #file, #line, 0}
		tracy.___tracy_emit_gpu_new_context_serial({gpu_time = 1000, period = 1, ctx = 0, type = 2})
		tracy.___tracy_emit_gpu_zone_begin_serial({srcloc = u64(uintptr(&location)), query_id = 0, ctx = 0})
		tracy.___tracy_emit_gpu_zone_end_serial({query_id = 1, ctx = 0})
		tracy.___tracy_emit_gpu_time_serial({gpu_time = 2000, query_id = 0, ctx = 0})
		tracy.___tracy_emit_gpu_time_serial({gpu_time = 7000, query_id = 1, ctx = 0})
		tracy.exit(0)
	}
}
`

// It needs the output of scripts/tracy-lib and passes without it.
@(test)
a_capture_gets_every_event_of_a_short_run :: proc(t: ^testing.T) {
	root :: #directory + "../../"
	capture :: root + "build/tracy/bin/tracy-capture"
	export :: root + "build/tracy/bin/tracy-csvexport"
	if !os.exists(capture) || !os.exists(export) || !os.exists(root + "build/tracy/libTracyClient.a") {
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
	gpu, _ := run(t, {export, "-g", trace})
	testing.expectf(t, strings.contains(gpu, "gpu work,") && strings.contains(gpu, ",5000"), "GPU zone:\n%s", gpu)
	messages, _ := run(t, {export, "-m", trace})
	testing.expectf(t, strings.contains(messages, "hello"), "messages:\n%s", messages)
}
