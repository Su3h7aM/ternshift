package model

import "core:mem"
import "core:sync"
import "core:thread"
import "core:time"

// RESIDENCY_SYNC_MIN_INTERVAL keeps the periodic writer from running more than
// once in this many nanoseconds even if the access counter reaches its limit
// quickly, so a short burst cannot write the SSD in a tight loop.
RESIDENCY_SYNC_MIN_INTERVAL :: 10 * time.Second

// Residency_Sync is the background writer of the learned tier tables. The
// decode step builds a snapshot (expert scores and PLE rows) and wakes the
// worker; the worker writes the atomic file, so a decode step never waits for
// fsync. While the worker is busy, new requests coalesce into one pending
// snapshot, and a request inside the minimum interval is dropped.
//
// The zero value is valid and writes nothing. The caller owns `profile` and
// `path`; they must outlive the writer.
Residency_Sync :: struct {
	worker:     ^thread.Thread,
	lock:       sync.Mutex,
	work:       sync.Cond,
	pending:    bool,
	stop:       bool,
	busy:       bool,
	profile:    ^Residency_Profile,
	path:       string,
	allocator:  mem.Allocator,
	last_write: time.Tick,
	wrote:      bool,
	// snapshot is the profile copy the decode thread fills under `lock`; the
	// worker swaps it with its own buffer.
	snapshot:   Residency_Profile,
	worker_buf: Residency_Profile,
}

// residency_sync_init prepares the writer for `profile` and `path`, which
// must outlive the writer. It allocates the snapshot tables and starts the
// worker thread.
residency_sync_init :: proc(
	state: ^Residency_Sync,
	profile: ^Residency_Profile,
	path: string,
	allocator := context.allocator,
) -> bool {
	if state == nil || profile == nil || path == "" || len(profile.scores) == 0 {
		return false
	}
	state^ = Residency_Sync {
		profile   = profile,
		path      = path,
		allocator = allocator,
	}
	if residency_profile_init(&state.snapshot, profile.fingerprint, profile.layer_count, profile.expert_count, allocator) != .None {
		state^ = {}
		return false
	}
	if residency_profile_init(&state.worker_buf, profile.fingerprint, profile.layer_count, profile.expert_count, allocator) != .None {
		residency_profile_destroy(&state.snapshot)
		state^ = {}
		return false
	}
	state.worker = thread.create_and_start_with_data(rawptr(state), residency_sync_worker)
	if state.worker == nil {
		residency_profile_destroy(&state.snapshot)
		residency_profile_destroy(&state.worker_buf)
		state^ = {}
		return false
	}
	return true
}

@(private)
residency_sync_worker :: proc(data: rawptr) {
	state := (^Residency_Sync)(data)
	sync.mutex_lock(&state.lock)
	for {
		for !state.pending && !state.stop {
			sync.cond_wait(&state.work, &state.lock)
		}
		if state.stop && !state.pending {
			sync.mutex_unlock(&state.lock)
			return
		}
		state.pending = false
		state.busy = true
		// The worker takes the filled snapshot and gives back its own buffer.
		state.snapshot, state.worker_buf = state.worker_buf, state.snapshot
		profile := &state.worker_buf
		path := state.path
		sync.mutex_unlock(&state.lock)

		if path != "" && len(profile.scores) > 0 {
			_, _ = residency_profile_save_atomic(path, profile)
		}

		sync.mutex_lock(&state.lock)
		state.busy = false
		state.last_write = time.tick_now()
		state.wrote = true
		sync.cond_broadcast(&state.work)
	}
}

// residency_sync_request snapshots the learned tables and wakes the writer
// without blocking on the file system. `table` gives the live expert counters
// and `ple_cache` the PLE row cache (nil when the model has no PLE table).
// It returns true when the worker took a new snapshot. A request inside the
// minimum interval or while the worker is busy returns false.
residency_sync_request :: proc(
	state: ^Residency_Sync,
	table: ^Residency_Manager,
	ple_cache: ^PLE_Cold_Cache,
) -> bool {
	if state == nil || state.worker == nil || state.profile == nil {
		return false
	}
	sync.mutex_lock(&state.lock)
	defer sync.mutex_unlock(&state.lock)
	if state.pending || state.busy || state.stop {
		return false
	}
	if state.wrote && time.tick_since(state.last_write) < RESIDENCY_SYNC_MIN_INTERVAL {
		return false
	}
	if len(state.snapshot.scores) != len(state.profile.scores) {
		return false
	}
	if residency_profile_export_table(table, state.snapshot.scores) != .None {
		return false
	}
	if ple_cache != nil {
		// Carry the previous rows forward, then merge the cache's dirty rows.
		if state.snapshot.ple_rows != nil {
			delete(state.snapshot.ple_rows, state.snapshot.allocator)
			state.snapshot.ple_rows = nil
		}
		if len(state.profile.ple_rows) > 0 {
			copied, rows_err := make([]Tier_Heat_Row, len(state.profile.ple_rows), state.snapshot.allocator)
			if rows_err != nil {
				return false
			}
			copy(copied, state.profile.ple_rows)
			state.snapshot.ple_rows = copied
		}
		if residency_profile_export_ple(ple_cache, &state.snapshot) != .None {
			return false
		}
	}
	state.snapshot.fingerprint = state.profile.fingerprint
	state.snapshot.total_tokens = state.profile.total_tokens
	state.snapshot.dirty_tokens = 1
	if state.snapshot.ple_rows != nil {
		// Keep the live profile's rows in step with the snapshot so the next
		// export merges into the same set and a clean close writes them.
		copied, rows_err := make([]Tier_Heat_Row, len(state.snapshot.ple_rows), state.profile.allocator)
		if rows_err == nil {
			copy(copied, state.snapshot.ple_rows)
			if state.profile.ple_rows != nil {
				delete(state.profile.ple_rows, state.profile.allocator)
			}
			state.profile.ple_rows = copied
		}
	}
	state.pending = true
	sync.cond_signal(&state.work)
	return true
}

// residency_sync_wait blocks until no snapshot is pending or running. Used by
// tests and by a caller that must see the latest file before it reads it.
residency_sync_wait :: proc(state: ^Residency_Sync) {
	if state == nil || state.worker == nil {
		return
	}
	sync.mutex_lock(&state.lock)
	for state.pending || state.busy {
		sync.cond_wait(&state.work, &state.lock)
	}
	sync.mutex_unlock(&state.lock)
}

// residency_sync_request_scores snapshots an already-computed expert score
// table for a caller that has no Residency_Manager (the MTP drafter). It
// follows the same interval and coalescing rules as `residency_sync_request`.
residency_sync_request_scores :: proc(state: ^Residency_Sync, scores: []f32) -> bool {
	if state == nil || state.worker == nil || state.profile == nil {
		return false
	}
	sync.mutex_lock(&state.lock)
	defer sync.mutex_unlock(&state.lock)
	if state.pending || state.busy || state.stop {
		return false
	}
	if state.wrote && time.tick_since(state.last_write) < RESIDENCY_SYNC_MIN_INTERVAL {
		return false
	}
	if len(state.snapshot.scores) != len(scores) {
		return false
	}
	copy(state.snapshot.scores, scores)
	state.snapshot.fingerprint = state.profile.fingerprint
	state.snapshot.total_tokens = state.profile.total_tokens
	state.snapshot.dirty_tokens = 1
	if state.snapshot.ple_rows != nil {
		// Keep the live profile's rows in step with the snapshot so the next
		// export merges into the same set and a clean close writes them.
		copied, rows_err := make([]Tier_Heat_Row, len(state.snapshot.ple_rows), state.profile.allocator)
		if rows_err == nil {
			copy(copied, state.snapshot.ple_rows)
			if state.profile.ple_rows != nil {
				delete(state.profile.ple_rows, state.profile.allocator)
			}
			state.profile.ple_rows = copied
		}
	}
	state.pending = true
	sync.cond_signal(&state.work)
	return true
}

// residency_sync_destroy joins the worker. A pending snapshot is written
// before the worker exits.
residency_sync_destroy :: proc(state: ^Residency_Sync) {
	if state == nil || state.worker == nil {
		return
	}
	sync.mutex_lock(&state.lock)
	state.stop = true
	sync.cond_broadcast(&state.work)
	sync.mutex_unlock(&state.lock)
	thread.join(state.worker)
	thread.destroy(state.worker)
	state.worker = nil
	residency_profile_destroy(&state.snapshot)
	residency_profile_destroy(&state.worker_buf)
	state^ = {}
}
