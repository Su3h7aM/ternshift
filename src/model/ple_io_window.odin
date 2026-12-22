package model

import "core:mem"
import gguf "../gguf"
import tensor "../tensor"

PLE_IO_DEPTH :: 64

when ODIN_OS != .Linux {
	Ple_IO_Ring :: struct {}
}

Ple_IO :: struct {
	raw:   []u8,
	pool:  ^tensor.Thread_Pool,
	async: Ple_IO_Ring,
}

@(private)
Ple_IO_Window :: struct {
	table: Cold_Tensor_Ref,
	rows:  []i32,
	raw:   []u8,
	read:  [PLE_IO_DEPTH]int,
}

@(private)
ple_io_destroy :: proc(state: ^Ple_IO, allocator: mem.Allocator) {
	when ODIN_OS == .Linux {
		ple_io_ring_destroy(&state.async)
	}
	if state.pool != nil {
		tensor.thread_pool_destroy(state.pool)
		free(state.pool, allocator)
	}
	delete(state.raw, allocator)
}

@(private)
ple_io_read :: proc(scratch: ^Qwen4_Ple_Batch_Scratch, table: Cold_Tensor_Ref, rows: []i32) -> bool {
	state := &scratch.io
	width := table.row_bytes
	depth := min(PLE_IO_DEPTH, scratch.max_tokens)
	if width > max(int) / depth || u64(rows[len(rows)-1]) >= table.info.nbytes / u64(width) {
		return false
	}
	if len(state.raw) < width * depth {
		raw, err := make([]u8, width * depth, scratch.allocator)
		if err != nil {
			return false
		}
		delete(state.raw, scratch.allocator)
		state.raw = raw
	}
	window := Ple_IO_Window{table = table, rows = rows, raw = state.raw}
	when ODIN_OS == .Linux {
		if len(rows) >= 8 {
			ok, handled := ple_io_ring_read(&state.async, &window)
			if handled {
				return ok
			}
		}
	}
	if len(rows) >= 16 && state.pool == nil {
		state.pool = new(tensor.Thread_Pool, scratch.allocator)
		if state.pool != nil {
			if tensor.thread_pool_init(state.pool, 4, scratch.allocator) != .None {
				free(state.pool, scratch.allocator)
				state.pool = nil
			}
		}
	}
	pool := len(rows) >= 16 ? state.pool : nil
	tensor.parallel_for(pool, len(rows), rawptr(&window), ple_io_pread)
	for count in window.read[:len(rows)] {
		if count != width {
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
		base := slot * table.row_bytes
		dst := window.raw[base + done:base + table.row_bytes]
		offset := u64(window.rows[slot]) * u64(table.row_bytes) + u64(done)
		count, err := gguf.read_tensor_range(table.file, table.info, offset, dst)
		if err == .None {
			window.read[slot] += count
		}
	}
}
