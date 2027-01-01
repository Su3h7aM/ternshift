package model

@(require) import "core:fmt"
import "core:sync"
import "core:thread"
import "core:time"
import tensor "../tensor"
import tracy "../tracy"

PLE_PREFETCH_BYTES :: (8 << 20) + QWEN4_VK_HYBRID_BATCH_MAX_TOKENS*32*size_of(i32)

// Ple_Prefetch is the background PLE row reader of a batch scratch.
//
// Rows can be added while a run is in flight: the worker reads the job rows in
// ascending index order, one window of at most `PLE_IO_DEPTH` rows at a time,
// and keeps `done_count` rows complete. `data` at slot `i` holds the bytes of
// `rows[i]`. The worker uses `pool` for the parallel pread path of small
// windows.
Ple_Prefetch :: struct {
	worker:               ^thread.Thread,
	lock:                 sync.Mutex,
	work, done:           sync.Cond,
	pending, stop, ok:    bool,
	table:                Cold_Tensor_Ref,
	rows:                 []i32,
	data:                 []u8,
	count, done_count:    int,
	wait:                 time.Duration,
	mechanism:            string,
	pool:                 ^tensor.Thread_Pool,
}

@(private)
ple_prefetch_worker :: proc(scratch: ^Qwen4_Ple_Batch_Scratch) {
	tracy.thread_name("ple.prefetch")
	job := &scratch.prefetch
	sync.mutex_lock(&job.lock)
	for {
		for !job.pending && !job.stop {
			sync.cond_wait(&job.work, &job.lock)
		}
		if job.stop {
			sync.mutex_unlock(&job.lock)
			return
		}
		if job.done_count >= job.count {
			job.pending = false
			sync.cond_signal(&job.done)
			continue
		}
		start := job.done_count
		end := min(start+PLE_IO_DEPTH, job.count)
		rows := job.rows[start:end]
		table := job.table
		pool := job.pool
		dst := job.data[start*table.row_bytes:]
		sync.mutex_unlock(&job.lock)
		ok := ple_io_read(scratch, table, rows, pool, dst = dst)
		sync.mutex_lock(&job.lock)
		job.mechanism = scratch.io.last_mechanism
		if ok {
			job.done_count = end
			if job.done_count >= job.count {
				job.pending = false
				sync.cond_signal(&job.done)
			}
		} else {
			// A failed window marks the whole run failed. The fetch then reads
			// every missing row on the compute thread.
			job.ok = false
			job.pending = false
			sync.cond_signal(&job.done)
		}
	}
}

@(private)
ple_prefetch_wait :: proc(job: ^Ple_Prefetch) {
	if job.count == 0 {
		return
	}
	tracy.zone("qwen4.ple_wait")
	wait_zone := tracy.zone("tier.wait")
	when tracy.ENABLED {
		started := time.tick_now()
	}
	sync.mutex_lock(&job.lock)
	for job.pending {
		sync.cond_wait(&job.done, &job.lock)
	}
	when tracy.ENABLED {
		text: [160]u8
		tracy.zone_text(
			wait_zone,
			fmt.bprintf(text[:], "move=SSD->RAM purpose=ple_row mechanism=%s label=", job.mechanism),
		)
	}
	sync.mutex_unlock(&job.lock)
	_ = wait_zone
	when tracy.ENABLED {
		job.wait += time.tick_since(started)
	}
}

qwen4_ple_batch_prefetch_drop :: proc(scratch: ^Qwen4_Ple_Batch_Scratch) {
	ple_prefetch_wait(&scratch.prefetch)
	scratch.prefetch.count = 0
	scratch.prefetch.done_count = 0
	scratch.prefetch.ok = true
}

@(private)
ple_prefetch_destroy :: proc(scratch: ^Qwen4_Ple_Batch_Scratch) {
	job := &scratch.prefetch
	qwen4_ple_batch_prefetch_drop(scratch)
	if job.worker != nil {
		sync.mutex_lock(&job.lock)
		job.stop = true
		sync.cond_signal(&job.work)
		sync.mutex_unlock(&job.lock)
		thread.join(job.worker)
		thread.destroy(job.worker)
	}
	delete(job.rows, scratch.allocator)
	delete(job.data, scratch.allocator)
}

// qwen4_ple_batch_prefetch adds `rows` to the background read job of `scratch`.
// It skips rows that are in `cache` or already in the job, and rows after the
// job buffer is full. It starts the worker when it is idle and returns whether
// the job holds at least one row. A running job keeps its rows: a later call
// adds its own rows and the worker reads them after the current window.
qwen4_ple_batch_prefetch :: proc(
	cache: ^PLE_Cold_Cache,
	scratch: ^Qwen4_Ple_Batch_Scratch,
	rows: []i32,
	pool: ^tensor.Thread_Pool = nil,
) -> bool {
	when ODIN_OS != .Linux {
		return false
	}
	job := &scratch.prefetch
	if len(rows) == 0 || cache.row_bytes <= 0 ||
	   cache.table.info == nil || cache.table.file == nil || cache.table.row_bytes != cache.row_bytes ||
	   len(cache.buckets) == 0 || scratch.max_tokens > PLE_PREFETCH_BYTES/size_of(i32) {
		return false
	}
	limit := PLE_PREFETCH_BYTES - scratch.max_tokens*size_of(i32)
	if limit < cache.row_bytes {
		return false
	}
	capacity := min(scratch.max_tokens, limit/cache.row_bytes)
	if capacity <= 0 {
		return false
	}
	sync.mutex_lock(&job.lock)
	if job.count > 0 && (job.table.file != cache.table.file || job.table.info != cache.table.info ||
	   job.table.row_bytes != cache.row_bytes) {
		sync.mutex_unlock(&job.lock)
		qwen4_ple_batch_prefetch_drop(scratch)
		sync.mutex_lock(&job.lock)
	}
	if job.count == 0 {
		job.done_count = 0
		job.ok = true
	}
	if job.count > 0 && !job.pending && !job.ok {
		job.count = 0
		job.done_count = 0
		job.ok = true
	}
	if job.rows == nil {
		buf, err := make([]i32, scratch.max_tokens, scratch.allocator)
		if err != nil {
			sync.mutex_unlock(&job.lock)
			return false
		}
		job.rows = buf
	}
	if job.data == nil {
		sync.mutex_unlock(&job.lock)
		buf, err := make([]u8, capacity*cache.row_bytes, scratch.allocator)
		if err != nil {
			return false
		}
		sync.mutex_lock(&job.lock)
		if job.data == nil {
			job.data = buf
			job.count = 0
			job.done_count = 0
			job.ok = true
		} else {
			delete(buf, scratch.allocator)
		}
	}
	sync.mutex_unlock(&job.lock)

	added := qwen4_ple_batch_prefetch_add(scratch, cache, rows)
	if !added {
		sync.mutex_lock(&job.lock)
		queued := job.count > 0
		sync.mutex_unlock(&job.lock)
		return queued
	}
	sync.mutex_lock(&job.lock)
	defer sync.mutex_unlock(&job.lock)
	if job.worker == nil {
		previous := context.allocator
		context.allocator = scratch.allocator
		job.worker = thread.create_and_start_with_poly_data(scratch, ple_prefetch_worker)
		context.allocator = previous
		if job.worker == nil {
			return false
		}
	}
	job.table = cache.table
	job.pool = pool
	job.ok = true
	if !job.pending {
		job.pending = true
		sync.cond_signal(&job.work)
	}
	return true
}

@(private)
qwen4_ple_batch_prefetch_add :: proc(
	scratch: ^Qwen4_Ple_Batch_Scratch,
	cache: ^PLE_Cold_Cache,
	rows: []i32,
) -> bool {
	job := &scratch.prefetch
	sync.mutex_lock(&job.lock)
	defer sync.mutex_unlock(&job.lock)
	if !job.pending && !job.ok {
		job.count = 0
		job.done_count = 0
		job.ok = true
	}
	capacity := len(job.data)/cache.row_bytes
	added := false
	for row in rows {
		if row < 0 || int(row) >= cache.table.n_rows || job.count >= capacity {
			continue
		}
		if qwen4_ple_batch_cache_resident(cache, int(row)) {
			continue
		}
		ahead := false
		for queued in job.rows[:job.count] {
			if queued == row {
				ahead = true
				break
			}
		}
		if ahead {
			continue
		}
		job.rows[job.count] = row
		job.count += 1
		added = true
	}
	return added
}

@(private)
ple_prefetch_lookup :: proc(job: ^Ple_Prefetch, row: i32) -> int {
	for queued, slot in job.rows[:job.count] {
		if queued == row {
			return slot
		}
	}
	return -1
}

// qwen4_ple_prefetch_covers reports whether the job of `scratch` holds every
// row of `rows` that is not yet in `cache`. It does not wait for the job.
qwen4_ple_prefetch_covers :: proc(cache: ^PLE_Cold_Cache, scratch: ^Qwen4_Ple_Batch_Scratch, rows: []i32) -> bool {
	if cache == nil || scratch == nil {
		return false
	}
	job := &scratch.prefetch
	sync.mutex_lock(&job.lock)
	defer sync.mutex_unlock(&job.lock)
	if job.count <= 0 || job.data == nil || job.table.file != cache.table.file ||
	   job.table.info != cache.table.info || job.table.row_bytes != cache.row_bytes ||
	   (!job.pending && !job.ok) {
		return false
	}
	for row in rows {
		if row < 0 || int(row) >= cache.table.n_rows {
			return false
		}
		if qwen4_ple_batch_cache_resident(cache, int(row)) {
			continue
		}
		if ple_prefetch_lookup(job, row) < 0 {
			return false
		}
	}
	return true
}
