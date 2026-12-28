package tensor

import "base:intrinsics"
import "core:fmt"
import "core:mem"
import "core:sync"
import "core:thread"
import "core:time"
import tracy "../tracy"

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

@(private)
POOL_SPIN_US :: #config(TERNSHIFT_POOL_SPIN_US, 40)

// Persistent worker pool shared by host-side kernels.
//
// Init once, dispatch many times: parallel_for performs no heap allocation and
// starts no threads.
//
// A dispatch publishes the job to the helpers with assigned chunks. Each
// helper reads the job after acquiring its own Ready or Joining state and
// publishes completion by returning to Idle. The caller waits for all helpers before
// another dispatch can replace the job.
//
// Safe to call from anywhere: a caller that finds the pool already dispatching
// (a body calling back in, or a second host thread) runs its range inline
// instead of waiting, so neither recursion nor sharing a pool can deadlock or
// hand out a chunk twice.
//
// The pool owns its helper threads; destroy joins them before returning. A
// pool must not be copied after init: the helpers keep a pointer to it.
Thread_Pool :: struct {
	// Handles of the helper threads that were started.
	threads: []^thread.Thread,
	// One worker slot per helper thread; `spawned` of them have a thread.
	workers:     []Pool_Worker,
	spawned:     int,
	// Total parallelism, including the calling thread.
	num_threads: int,
	allocator:   mem.Allocator,

	// Held for the whole of a dispatch, and by destroy. Only ever try-locked by
	// a dispatcher, which falls back to running inline if it is taken.
	dispatch: sync.Mutex,
	job: Pool_Job,
}

@(private)
Pool_Job :: struct #align(64) {
	total:     int,
	chunks:    int,
	body:      Parallel_For_Proc,
	user_data: rawptr,
}

@(private)
Pool_Worker_State :: enum u32 {
	Idle,
	Parked,
	Ready,
	Joining,
	Shutdown,
}

@(private)
Pool_Worker :: struct #align(64) {
	pool: ^Thread_Pool,
	// thread_idx reported to the work body.
	index: int,
	state: Pool_Worker_State,
}

@(private)
pool_worker_signal :: proc(worker: ^Pool_Worker, state: Pool_Worker_State) {
	if sync.atomic_exchange_explicit(&worker.state, state, .Acq_Rel) == .Parked {
		sync.futex_signal(cast(^sync.Futex)&worker.state)
	}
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
	pool.job = {}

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
//
// A dispatch that another caller started is waited out first, so no helper is
// ever in the middle of a body when the exit request is published.
thread_pool_destroy :: proc(pool: ^Thread_Pool) {
	if pool == nil {
		return
	}
	sync.lock(&pool.dispatch)
	if pool.num_threads == 0 {
		sync.unlock(&pool.dispatch)
		return
	}
	// Frees must use the allocator the pool was created with, not the caller's.
	previous_allocator := context.allocator
	context.allocator = pool.allocator
	defer context.allocator = previous_allocator

	for &worker in pool.workers[:pool.spawned] {
		pool_worker_signal(&worker, .Shutdown)
	}
	for handle in pool.threads[:pool.spawned] {
		thread.join(handle)
		thread.destroy(handle)
	}
	delete(pool.threads, pool.allocator)
	delete(pool.workers, pool.allocator)

	// Publish the teardown while still holding the lock: a dispatcher that
	// finds the lock taken falls back to running inline, and one that takes it
	// afterwards sees a zeroed pool. The lock itself stays a valid unlocked
	// mutex instead of being wiped under a possible waiter.
	pool.threads = nil
	pool.workers = nil
	pool.spawned = 0
	pool.num_threads = 0
	pool.allocator = {}
	pool.job = {}
	sync.unlock(&pool.dispatch)
}

// Runs `body` over `0 ..< total_items` split across the pool. Every index is
// passed to exactly one invocation, and the call returns only after all chunks
// finished. Borrows `user_data`; allocates nothing.
//
// A zero or nil body is a no-op. With a single-threaded or nil pool, or when the
// pool is already dispatching, the work runs inline on the calling thread.
parallel_for :: proc(
	pool: ^Thread_Pool,
	total_items: int,
	user_data: rawptr,
	body: Parallel_For_Proc,
) {
	if body == nil || total_items <= 0 {
		return
	}
	tracy.zone("pool.dispatch")
	if pool == nil {
		{
			tracy.zone("pool.job")
			body(0, total_items, 0, user_data)
		}
		return
	}

	// Lifecycle fields (`num_threads`, `spawned`) are only read under the
	// dispatch lock, which destroy holds while it tears them down.
	// A body that dispatches on its own pool, or another host thread using the
	// same pool, must not wait here: the helpers are already busy with work
	// that owes completions this call would consume. Running inline keeps both
	// cases correct without a deadlock.
	if !sync.mutex_try_lock(&pool.dispatch) {
		{
			when tracy.ENABLED {
				sync.atomic_add_explicit(&pool_inline_fallbacks, 1, .Relaxed)
			}
			tracy.zone("pool.job")
			body(0, total_items, 0, user_data)
		}
		return
	}
	defer sync.unlock(&pool.dispatch)

	// Re-checked under the lock: a destroy may have finished in between.
	if pool.num_threads <= 1 || pool.spawned == 0 {
		{
			tracy.zone("pool.job")
			body(0, total_items, 0, user_data)
		}
		return
	}
	chunks := min(total_items, min(pool.num_threads, pool.spawned + 1))
	if chunks <= 1 {
		// Nothing to hand out: one chunk is the calling thread's own work.
		{
			tracy.zone("pool.job")
			body(0, total_items, 0, user_data)
		}
		return
	}
	pool.job = Pool_Job {
		total     = total_items,
		chunks    = chunks,
		body      = body,
		user_data = user_data,
	}
	for &worker in pool.workers[:chunks-1] {
		pool_worker_signal(&worker, .Ready)
	}

	start, end := chunk_bounds(0, total_items, chunks)
	{
		tracy.zone("pool.job")
		body(start, end, 0, user_data)
	}

	{
		tracy.zone("pool.join")
		spin_start := time.tick_now()
		for &worker in pool.workers[:chunks-1] {
			for sync.atomic_load_explicit(&worker.state, .Acquire) == .Ready {
				if time.tick_since(spin_start) >= POOL_SPIN_US*time.Microsecond {
					_, waiting := sync.atomic_compare_exchange_strong_explicit(&worker.state, .Ready, .Joining, .Acq_Rel, .Acquire)
					if waiting {
						for sync.atomic_load_explicit(&worker.state, .Acquire) == .Joining {
							sync.futex_wait(cast(^sync.Futex)&worker.state, u32(Pool_Worker_State.Joining))
						}
					}
					break
				}
				for _ in 0..<32 {
					intrinsics.cpu_relax()
					if sync.atomic_load_explicit(&worker.state, .Relaxed) != .Ready {
						break
					}
				}
			}
		}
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
	tracy.thread_name(fmt.tprintf("pool.worker.%d", worker.index))
	spin_us := POOL_SPIN_US
	for {
		switch sync.atomic_load_explicit(&worker.state, .Acquire) {
		case .Shutdown:
			return
		case .Idle:
			_, parked := sync.atomic_compare_exchange_strong_explicit(&worker.state, .Idle, .Parked, .Release, .Relaxed)
			if parked {
				spin_us = POOL_SPIN_US / 2
			}
			continue
		case .Parked:
			sync.futex_wait(cast(^sync.Futex)&worker.state, u32(Pool_Worker_State.Parked))
			continue
		case .Ready, .Joining:
			job := pool.job
			start, end := chunk_bounds(worker.index, job.total, job.chunks)
			{
				tracy.zone("pool.job")
				job.body(start, end, worker.index, job.user_data)
			}
		}
		if sync.atomic_exchange_explicit(&worker.state, .Idle, .Release) == .Joining {
			sync.futex_signal(cast(^sync.Futex)&worker.state)
		}
		when POOL_SPIN_US > 0 {
			if sync.atomic_load_explicit(&worker.state, .Relaxed) == .Idle {
				start := time.tick_now()
				spin: for {
					for _ in 0..<32 {
						intrinsics.cpu_relax()
						if sync.atomic_load_explicit(&worker.state, .Relaxed) != .Idle {
							break spin
						}
					}
					if time.tick_since(start) >= time.Duration(spin_us)*time.Microsecond {
						break
					}
				}
			}
			spin_us = POOL_SPIN_US
		}
	}
}
