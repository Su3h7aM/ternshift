package tensor

import "core:mem"
import "core:sync"
import "core:thread"

// Work body run by parallel_for. `thread_idx` is stable for the lifetime of a
// pool: 0 is the calling thread, 1 and up are the pool's helper threads.
Parallel_For_Proc :: #type proc(start, end: int, thread_idx: int, user_data: rawptr)

// Why thread pool setup failed. `None` means success.
Pool_Error :: enum u8 {
	None,
	Invalid_Thread_Count,
	Out_Of_Memory,
	Thread_Create_Failed,
}

// Persistent worker pool shared by host-side kernels.
//
// Init once, dispatch many times: parallel_for performs no heap allocation and
// starts no threads, so a dispatch costs one semaphore post per helper and one
// wait per helper on completion.
//
// Not reentrant: a parallel_for body must not call back into the same pool.
// The pool owns its helper threads; destroy joins them before returning.
Thread_Pool :: struct {
	// Handles of the helper threads that were started.
	threads: []^thread.Thread,
	// One worker slot per helper thread; `spawned` of them have a thread.
	workers:     []Pool_Worker,
	spawned:     int,
	// Total parallelism, including the calling thread.
	num_threads: int,
	allocator:   mem.Allocator,
	done:        sync.Sema,
	// Doubles as the shutdown flag; only touched through sync atomics.
	shutdown: u32,
}

@(private)
Pool_Worker :: struct {
	pool: ^Thread_Pool,
	// thread_idx reported to the work body.
	index: int,
	// Guards the job fields below; the wake semaphore publishes them.
	mutex: sync.Mutex,
	wake:  sync.Sema,

	total:     int,
	chunks:    int,
	chunk:     int,
	body:      Parallel_For_Proc,
	user_data: rawptr,
}

// Starts `num_threads - 1` helper threads; the calling thread always takes part
// in a dispatch, so `num_threads` is the total parallelism. Memory for the pool
// comes from `allocator`, which destroy reuses.
//
// A failed setup tears down every thread it started, leaving the pool zeroed.
thread_pool_init :: proc(
	pool: ^Thread_Pool,
	num_threads := 8,
	allocator := context.allocator,
	loc := #caller_location,
) -> (err: Pool_Error) {
	ensure(pool != nil, "pool must not be nil")
	if num_threads < 1 {
		return .Invalid_Thread_Count
	}
	if pool.num_threads != 0 {
		return .None
	}

	helper_count := num_threads - 1
	pool.allocator = allocator
	pool.num_threads = num_threads

	if helper_count > 0 {
		workers := make([]Pool_Worker, helper_count, allocator, loc)
		threads := make([]^thread.Thread, helper_count, allocator, loc)
		if workers == nil || threads == nil {
			delete(workers, allocator)
			delete(threads, allocator)
			pool^ = {}
			return .Out_Of_Memory
		}
		pool.workers = workers
		pool.threads = threads
		for i in 0 ..< helper_count {
			pool.workers[i].pool = pool
			pool.workers[i].index = i + 1
		}

		// thread.create allocates the handle with the ambient allocator.
		previous_allocator := context.allocator
		context.allocator = allocator
		defer context.allocator = previous_allocator

		for i in 0 ..< helper_count {
			handle := thread.create(pool_worker_main)
			if handle == nil {
				thread_pool_destroy(pool)
				return .Thread_Create_Failed
			}
			handle.data = &pool.workers[i]
			pool.threads[i] = handle
			pool.spawned += 1
			thread.start(handle)
		}
	}
	return .None
}

// Joins every helper thread and releases the pool's memory. Destroying a zeroed
// or already destroyed pool does nothing.
thread_pool_destroy :: proc(pool: ^Thread_Pool) {
	if pool == nil || pool.num_threads == 0 {
		return
	}
	sync.atomic_store(&pool.shutdown, 1)
	for i in 0 ..< pool.spawned {
		sync.sema_post(&pool.workers[i].wake)
	}
	for handle in pool.threads[:pool.spawned] {
		thread.join(handle)
		thread.destroy(handle)
	}
	delete(pool.threads, pool.allocator)
	delete(pool.workers, pool.allocator)
	pool^ = {}
}

// Runs `body` over `0 ..< total_items` split across the pool. Every index is
// passed to exactly one invocation, and the call returns only after all chunks
// finished. Borrows `user_data`; allocates nothing.
//
// A zero or nil body is a no-op. With a single-threaded or nil pool the work
// runs inline on the calling thread.
parallel_for :: proc(
	pool: ^Thread_Pool,
	total_items: int,
	user_data: rawptr,
	body: Parallel_For_Proc,
) {
	if body == nil || total_items <= 0 {
		return
	}
	if pool == nil || pool.num_threads <= 1 || len(pool.workers) == 0 {
		body(0, total_items, 0, user_data)
		return
	}

	chunks := min(pool.num_threads, total_items)
	for i in 0 ..< len(pool.workers) {
		worker := &pool.workers[i]
		sync.lock(&worker.mutex)
		worker.total = total_items
		worker.chunks = chunks
		worker.chunk = i + 1
		worker.body = body
		worker.user_data = user_data
		sync.unlock(&worker.mutex)
		sync.sema_post(&worker.wake)
	}

	start, end := chunk_bounds(0, total_items, chunks)
	body(start, end, 0, user_data)

	for _ in 0 ..< len(pool.workers) {
		sync.sema_wait(&pool.done)
	}
}

// Returns the half-open range of chunk `chunk` when `total` items are split into
// `chunks` parts. An out-of-range chunk is empty.
@(private)
chunk_bounds :: proc(chunk, total, chunks: int) -> (start, end: int) {
	if chunk < 0 || chunk >= chunks || total <= 0 {
		return 0, 0
	}
	base := total / chunks
	remainder := total % chunks
	start = chunk * base + min(chunk, remainder)
	end = start + base
	if chunk < remainder {
		end += 1
	}
	return start, end
}

@(private)
pool_worker_main :: proc(handle: ^thread.Thread) {
	worker := (^Pool_Worker)(handle.data)
	pool := worker.pool
	for {
		sync.sema_wait(&worker.wake)
		if sync.atomic_load(&pool.shutdown) != 0 {
			return
		}

		sync.lock(&worker.mutex)
		total := worker.total
		chunks := worker.chunks
		chunk := worker.chunk
		body := worker.body
		user_data := worker.user_data
		sync.unlock(&worker.mutex)

		start, end := chunk_bounds(chunk, total, chunks)
		if start < end && body != nil {
			body(start, end, worker.index, user_data)
		}
		sync.sema_post(&pool.done)
	}
}
