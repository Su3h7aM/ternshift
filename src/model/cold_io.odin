package model

import "core:os"

COLD_IO_DEPTH :: 32
COLD_IO_PREFETCH_LIMIT :: 4

Cold_IO_Priority :: enum u8 { Demand, Prefetch }
Cold_IO_Kind :: enum u8 { Ple_Run, Expert_Gate, Expert_Up, Expert_Down }
Cold_IO_Key :: struct {
	kind: Cold_IO_Kind,
	id:   u64,
}

Cold_IO_Request :: struct {
	key:      Cold_IO_Key,
	priority: Cold_IO_Priority,
	file:     ^os.File,
	offset:   u64,
	dst:      []u8,
}

Cold_IO_Result :: struct {
	key:   Cold_IO_Key,
	bytes: int,
}

when ODIN_OS != .Linux {
	Cold_IO_Backend :: struct {}
}

Cold_IO_Ring :: struct {
	backend: Cold_IO_Backend,
	slots:   [COLD_IO_DEPTH]struct {
		request: Cold_IO_Request,
		state:   enum { Free, Queued, Pending, Done },
		bytes:   int,
	},
}

cold_io_init :: proc(ring: ^Cold_IO_Ring) {
	ring^ = {}
	when ODIN_OS == .Linux {
		cold_io_linux_init(&ring.backend)
	}
}

cold_io_enqueue :: proc(ring: ^Cold_IO_Ring, request: Cold_IO_Request) -> enum { Accepted, Duplicate, Full, Invalid } {
	if request.file == nil || len(request.dst) == 0 || len(request.dst) > int(max(i32)) ||
	   request.offset > u64(max(i64)) - u64(len(request.dst)) {
		return .Invalid
	}
	free := -1
	speculative := 0
	for &slot, index in ring.slots {
		if slot.state == .Free {
			if free < 0 {
				free = index
			}
			continue
		}
		if slot.request.key == request.key {
			if slot.state == .Queued && request.priority == .Demand {
				slot.request.priority = .Demand
			}
			return .Duplicate
		}
		if slot.request.priority == .Prefetch {
			speculative += 1
		}
	}
	if free < 0 || request.priority == .Prefetch && speculative >= COLD_IO_PREFETCH_LIMIT {
		return .Full
	}
	ring.slots[free] = {request = request, state = .Queued}
	return .Accepted
}

cold_io_order :: proc(ring: ^Cold_IO_Ring, order: ^[COLD_IO_DEPTH]int) -> int {
	count := 0
	for priority in Cold_IO_Priority {
		for slot, index in ring.slots {
			if slot.state == .Queued && slot.request.priority == priority {
				order[count] = index
				count += 1
			}
		}
	}
	return count
}

cold_io_submit :: proc(ring: ^Cold_IO_Ring) {
	order: [COLD_IO_DEPTH]int
	count := cold_io_order(ring, &order)
	submitted := 0
	when ODIN_OS == .Linux {
		if ring.backend.active && count > 0 {
			submitted = cold_io_linux_submit(ring, order[:count])
		}
	}
	for index in order[submitted:count] {
		slot := &ring.slots[index]
		request := slot.request
		size, err := os.read_at(request.file, request.dst, i64(request.offset))
		slot.bytes = -1 if err != nil && size == 0 else size
		slot.state = .Done
		if request.priority == .Prefetch && slot.bytes > 0 {
			trace_read_bytes(u64(slot.bytes))
		}
	}
}

cold_io_poll :: proc(ring: ^Cold_IO_Ring, results: []Cold_IO_Result) -> int {
	when ODIN_OS == .Linux {
		if ring.backend.active {
			cold_io_linux_reap(ring, 0)
		}
	}
	count := 0
	for priority in Cold_IO_Priority {
		for &slot in ring.slots {
			if count == len(results) {
				return count
			}
			if slot.state == .Done && slot.request.priority == priority {
				results[count] = {slot.request.key, slot.bytes}
				count += 1
				slot = {}
			}
		}
	}
	return count
}

cold_io_destroy :: proc(ring: ^Cold_IO_Ring) {
	when ODIN_OS == .Linux {
		if ring.backend.active {
			cold_io_linux_destroy(ring)
		}
	}
	ring^ = {}
}
