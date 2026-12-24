package model

import "core:os"
import "core:sys/linux"
import "core:sys/linux/uring"

@(private)
Ple_IO_Ring :: struct {
	ring:     uring.Ring,
	active:   bool,
	disabled: bool,
}

@(private)
ple_io_ring_destroy :: proc(state: ^Ple_IO_Ring) {
	if state.active {
		uring.destroy(&state.ring)
		state.active = false
	}
	state.disabled = true
}

@(private)
ple_io_ring_read :: proc(state: ^Ple_IO_Ring, window: ^Ple_IO_Window) -> (ok, handled: bool) {
	table := window.table
	info := table.info
	if state.disabled || int(info.shard) >= len(table.file.shards) || table.row_bytes > int(max(i32)) {
		return false, false
	}
	shard := &table.file.shards[info.shard]
	if shard.file == nil || len(shard.mapped) != 0 {
		return false, false
	}
	if !state.active {
		params := uring.DEFAULT_PARAMS
		if uring.init(&state.ring, &params, 128) != nil {
			state.disabled = true
			return false, false
		}
		state.active = true
		if .EXT_ARG not_in params.features {
			ple_io_ring_destroy(state)
			return false, false
		}
	}
	ring := &state.ring
	fd := linux.Fd(os.fd(shard.file))
	base := shard.data_offset + info.offset
	for first, slot in window.run_first[:window.run_count] {
		start := first * table.row_bytes
		dst := window.raw[start:start + window.run_len[slot] * table.row_bytes]
		offset := base + u64(window.rows[first]) * u64(table.row_bytes)
		if _, queued := uring.read(ring, u64(slot), fd, dst, offset); !queued {
			ple_io_ring_destroy(state)
			return false, false
		}
	}

	for uring.sq_ready(ring) > 0 {
		submitted, err := uring.submit(ring)
		if err == .EINTR {
			continue
		}
		if err != nil || submitted == 0 {
			break
		}
	}
	pending := window.run_count - int(uring.sq_ready(ring))
	incomplete := pending != window.run_count
	failed := false
	completions: [PLE_IO_DEPTH]linux.IO_Uring_CQE
	wait := u32(1)
	for pending > 0 {
		count, err := uring.copy_cqes(ring, completions[:pending], wait)
		if err != nil && err != .EINTR {
			wait = 0
			failed = true
		}
		pending -= int(count)
		for event in completions[:count] {
			if event.res <= 0 || int(event.res) > window.run_len[event.user_data] * table.row_bytes {
				failed = true
				continue
			}
			window.read[event.user_data] = int(event.res)
		}
	}
	if failed || incomplete {
		ple_io_ring_destroy(state)
		return false, failed
	}
	for count, slot in window.read[:window.run_count] {
		size := window.run_len[slot] * table.row_bytes
		if count < size {
			ple_io_pread(slot, slot + 1, 0, window)
			if window.read[slot] != size {
				return false, true
			}
		}
	}
	return true, true
}
