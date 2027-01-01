package model

@(require) import "core:fmt"
import "core:slice"
import "core:sync"
import "core:thread"
import "core:time"
import tracy "../tracy"

PLE_PREFETCH_BYTES :: (8 << 20) + QWEN4_VK_HYBRID_BATCH_MAX_TOKENS*32*size_of(i32)

Ple_Prefetch :: struct {
	worker: ^thread.Thread,
	lock: sync.Mutex,
	work, done: sync.Cond,
	pending, stop, ok: bool,
	table: Cold_Tensor_Ref,
	rows: []i32,
	data: []u8,
	count: int,
	wait: time.Duration,
	mechanism: string,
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
		sync.mutex_unlock(&job.lock)
		ok := true
		for start := 0; start < job.count; start += PLE_IO_DEPTH {
			end := min(start+PLE_IO_DEPTH, job.count)
			if !ple_io_read(scratch, job.table, job.rows[start:end], dst = job.data[start*job.table.row_bytes:]) {
				ok = false
				break
			}
		}
		sync.mutex_lock(&job.lock)
		job.ok = ok
		job.mechanism = scratch.io.last_mechanism
		job.pending = false
		sync.cond_signal(&job.done)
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
}

// qwen4_ple_batch_prefetch_busy reports whether a prefetch run is in flight.
// It does not wait for the run.
qwen4_ple_batch_prefetch_busy :: proc(scratch: ^Qwen4_Ple_Batch_Scratch) -> bool {
	if scratch == nil {
		return false
	}
	job := &scratch.prefetch
	sync.mutex_lock(&job.lock)
	busy := job.pending
	sync.mutex_unlock(&job.lock)
	return busy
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

qwen4_ple_batch_prefetch :: proc(cache: ^PLE_Cold_Cache, scratch: ^Qwen4_Ple_Batch_Scratch, rows: []i32) -> bool {
	when ODIN_OS != .Linux {
		return false
	}
	qwen4_ple_batch_prefetch_drop(scratch)
	job := &scratch.prefetch
	if len(rows) == 0 || len(rows) > scratch.max_tokens || cache.row_bytes <= 0 ||
	   cache.table.info == nil || cache.table.file == nil || cache.table.row_bytes != cache.row_bytes ||
	   len(cache.buckets) == 0 || scratch.max_tokens > PLE_PREFETCH_BYTES/size_of(i32) {
		return false
	}
	if job.rows == nil {
		buf, err := make([]i32, scratch.max_tokens, scratch.allocator)
		if err != nil {
			return false
		}
		job.rows = buf
	}
	count := 0
	for row in rows {
		if row < 0 || int(row) >= cache.table.n_rows {
			return false
		}
		if !qwen4_ple_batch_cache_resident(cache, int(row)) {
			job.rows[count] = row
			count += 1
		}
	}
	if count == 0 {
		return false
	}
	slice.sort(job.rows[:count])
	unique := 0
	for row in job.rows[:count] {
		if unique == 0 || job.rows[unique-1] != row {
			job.rows[unique] = row
			unique += 1
		}
	}
	limit := PLE_PREFETCH_BYTES - len(job.rows)*size_of(i32)
	if limit < cache.row_bytes {
		return false
	}
	if job.data == nil {
		buf, err := make([]u8, min(scratch.max_tokens, limit/cache.row_bytes)*cache.row_bytes, scratch.allocator)
		if err != nil {
			return false
		}
		job.data = buf
	}
	if unique > len(job.data)/cache.row_bytes {
		unique = len(job.data)/cache.row_bytes/PLE_IO_DEPTH*PLE_IO_DEPTH
		if unique == 0 {
			return false
		}
	}
	if job.worker == nil {
		previous := context.allocator
		context.allocator = scratch.allocator
		defer context.allocator = previous
		job.worker = thread.create_and_start_with_poly_data(scratch, ple_prefetch_worker)
		if job.worker == nil {
			return false
		}
	}
	sync.mutex_lock(&job.lock)
	job.table = cache.table
	job.count = unique
	job.pending = true
	sync.cond_signal(&job.work)
	sync.mutex_unlock(&job.lock)
	return true
}
