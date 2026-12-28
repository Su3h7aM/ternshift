package model

import "core:os"
import "core:sys/linux"
import "core:sys/linux/uring"

Cold_IO_Backend :: struct {
	queue:   uring.Ring,
	active:  bool,
	pending: int,
}

cold_io_linux_init :: proc(backend: ^Cold_IO_Backend) {
	params := uring.DEFAULT_PARAMS
	if uring.init(&backend.queue, &params, COLD_IO_DEPTH) == nil {
		if .EXT_ARG in params.features {
			backend.active = true
		} else {
			uring.destroy(&backend.queue)
		}
	}
}

cold_io_linux_submit :: proc(ring: ^Cold_IO_Ring, order: []int) -> int {
	backend := &ring.backend
	queue := &backend.queue
	queued := 0
	for index in order {
		request := ring.slots[index].request
		fd := linux.Fd(os.fd(request.file))
		if _, ok := uring.read(queue, u64(index), fd, request.dst, request.offset); !ok {
			break
		}
		queued += 1
	}
	for uring.sq_ready(queue) > 0 {
		count, err := uring.submit(queue)
		if err == .EINTR {
			continue
		}
		if err != nil || count == 0 {
			break
		}
	}
	submitted := queued - int(uring.sq_ready(queue))
	for index in order[:submitted] {
		ring.slots[index].state = .Pending
	}
	backend.pending += submitted
	if submitted != len(order) {
		cold_io_linux_destroy(ring)
	}
	return submitted
}

cold_io_linux_reap :: proc(ring: ^Cold_IO_Ring, wait: u32) {
	events: [COLD_IO_DEPTH]linux.IO_Uring_CQE
	count: u32
	for {
		ready, err := uring.copy_cqes(&ring.backend.queue, events[:], wait)
		if err == .EINTR && wait > 0 {
			continue
		}
		count = ready
		break
	}
	for event in events[:count] {
		slot := &ring.slots[event.user_data]
		slot.bytes = int(event.res)
		slot.state = .Done
		if slot.request.priority == .Prefetch && event.res > 0 {
			trace_read_bytes(u64(event.res))
		}
	}
	ring.backend.pending -= int(count)
}

cold_io_linux_destroy :: proc(ring: ^Cold_IO_Ring) {
	for ring.backend.pending > 0 {
		cold_io_linux_reap(ring, 1)
	}
	uring.destroy(&ring.backend.queue)
	ring.backend.active = false
}
