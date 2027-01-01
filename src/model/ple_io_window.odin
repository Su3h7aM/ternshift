package model

import "core:mem"
@(require) import "core:fmt"
import gguf "../gguf"
import tensor "../tensor"
import tracy "../tracy"
import "core:time"

PLE_IO_DEPTH :: 64
PLE_IO_RUN_MAX_BYTES :: 64 << 10

when ODIN_OS != .Linux {
	Ple_IO_Ring :: struct {}
}

Ple_IO :: struct {
	raw:   []u8,
	async: Ple_IO_Ring,
	calls, bytes: u64,
	elapsed: time.Duration,
	last_mechanism: string,
}

@(private)
Ple_IO_Window :: struct {
	table: Cold_Tensor_Ref,
	rows:  []i32,
	raw:   []u8,
	read:  [PLE_IO_DEPTH]int,
	run_first: [PLE_IO_DEPTH]int,
	run_len: [PLE_IO_DEPTH]int,
	run_count: int,
}

@(private)
ple_io_destroy :: proc(state: ^Ple_IO, allocator: mem.Allocator) {
	when ODIN_OS == .Linux {
		ple_io_ring_destroy(&state.async)
	}
	delete(state.raw, allocator)
}

@(private)
ple_io_runs :: proc(window: ^Ple_IO_Window) {
	limit := max(1, PLE_IO_RUN_MAX_BYTES / window.table.row_bytes)
	window.run_count = 0
	for row, index in window.rows {
		if index == 0 || row - 1 != window.rows[index-1] || window.run_len[window.run_count-1] >= limit {
			window.run_first[window.run_count] = index
			window.run_len[window.run_count] = 0
			window.run_count += 1
		}
		window.run_len[window.run_count-1] += 1
	}
}

@(private)
ple_io_read :: proc(
	scratch: ^Qwen4_Ple_Batch_Scratch,
	table: Cold_Tensor_Ref,
	rows: []i32,
	pool: ^tensor.Thread_Pool = nil,
	dst: []u8 = nil,
) -> bool {
	zone := tracy.zone("io.ple_read")
	state := &scratch.io
	width := table.row_bytes
	depth := min(PLE_IO_DEPTH, scratch.max_tokens)
	if len(rows) == 0 || len(rows) > depth || width <= 0 ||
	   width > max(int) / depth || u64(rows[len(rows)-1]) >= table.info.nbytes / u64(width) {
		return false
	}
	tracy.zone_bytes(zone, u64(width * len(rows)))
	trace_read_bytes(u64(width * len(rows)))
	if dst == nil && len(state.raw) < width * depth {
		raw, err := make([]u8, width * depth, scratch.allocator)
		if err != nil {
			return false
		}
		delete(state.raw, scratch.allocator)
		state.raw = raw
	}
	window := Ple_IO_Window{table = table, rows = rows, raw = dst != nil ? dst : state.raw}
	ple_io_runs(&window)
	state.last_mechanism = "pread"
	tier_zone := tracy.zone_begin_manual("tier.move")
	defer {
		when tracy.ENABLED {
			text: [224]u8
			tracy.zone_text(
				tier_zone,
				fmt.bprintf(
					text[:],
					"move=SSD->RAM purpose=ple_row mechanism=%s label= bytes=%d qd=%d hit=0",
					state.last_mechanism, width * len(rows), window.run_count,
				),
			)
		}
		tracy.zone_end_manual(tier_zone)
	}
	when tracy.ENABLED {
		started := time.tick_now()
		state.calls += u64(window.run_count)
		state.bytes += u64(width * len(rows))
	}
	defer {
		when tracy.ENABLED {
			duration := time.tick_since(started)
			state.elapsed += duration
			if dst == nil {
				scratch.prefetch.wait += duration
			}
		}
	}
	when ODIN_OS == .Linux {
		if window.run_count >= 4 {
			ok, handled := ple_io_ring_read(&state.async, &window)
			if handled {
				state.last_mechanism = "io_uring"
				return ok
			}
		}
	}
	state.last_mechanism = "pread"
	tensor.parallel_for(pool, window.run_count, rawptr(&window), ple_io_pread)
	for count, slot in window.read[:window.run_count] {
		if count != width * window.run_len[slot] {
			return false
		}
	}
	return true
}

@(private)
ple_io_pread :: proc(start, end, thread_idx: int, user_data: rawptr) {
	window := cast(^Ple_IO_Window)user_data
	table := window.table
	for slot in start ..< end {
		done := window.read[slot]
		first := window.run_first[slot]
		base := first * table.row_bytes
		size := window.run_len[slot] * table.row_bytes
		if done == size {
			continue
		}
		dst := window.raw[base + done:base + size]
		offset := u64(window.rows[first]) * u64(table.row_bytes) + u64(done)
		count, err := gguf.read_tensor_range(table.file, table.info, offset, dst)
		if err == .None {
			window.read[slot] += count
		}
	}
}
