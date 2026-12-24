package model

import "core:os"
import "core:testing"

@(test)
cold_io_priority :: proc(t: ^testing.T) {
	file, err := os.create_temp_file("", "ternshift-ring-*")
	if !testing.expect(t, err == nil) {
		return
	}
	defer os.close(file)
	defer os.remove(os.name(file))
	data := [6]u8{41, 72, 103, 9, 18, 27}
	written, write_err := os.write(file, data[:])
	if !testing.expect(t, write_err == nil && written == len(data)) {
		return
	}
	for async in ([]bool{false, true}) {
		ring: Cold_IO_Ring
		dst: [6]u8
		if async {
			cold_io_init(&ring)
		}
		defer cold_io_destroy(&ring)
		request := Cold_IO_Request{file = file, priority = .Prefetch}
		for index in 0 ..< 5 {
			request.key = {.Expert_Gate, u64(index)}
			request.offset = u64(index)
			request.dst = dst[index:index + 1]
			status := cold_io_enqueue(&ring, request)
			testing.expect(t, status == (.Full if index == 4 else .Accepted))
		}
		request.priority = .Demand
		testing.expect(t, cold_io_enqueue(&ring, request) == .Accepted)
		request.key = {.Expert_Gate, 2}
		testing.expect(t, cold_io_enqueue(&ring, request) == .Duplicate)
		request.key = {.Expert_Down, 2}
		request.offset = 5
		request.dst = dst[5:]
		testing.expect(t, cold_io_enqueue(&ring, request) == .Accepted)
		order: [COLD_IO_DEPTH]int
		testing.expect(t, cold_io_order(&ring, &order) == 6)
		testing.expect(t, order[0] == 2 && order[1] == 4 && order[2] == 5)
		cold_io_submit(&ring)
		testing.expect(t, cold_io_enqueue(&ring, request) == .Duplicate)
		results: [2]Cold_IO_Result
		total := 0
		for total < 6 {
			when ODIN_OS == .Linux {
				if ring.backend.pending > 0 {
					cold_io_linux_reap(&ring, 1)
				}
			}
			count := cold_io_poll(&ring, results[:])
			if count == 0 {
				break
			}
			for result in results[:count] {
				testing.expect(t, result.bytes == 1)
			}
			total += count
		}
		testing.expect(t, total == 6 && dst == data)
		testing.expect(t, cold_io_enqueue(&ring, request) == .Accepted)
		cold_io_submit(&ring)
		cold_io_destroy(&ring)
	}
}
