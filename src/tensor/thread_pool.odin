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

// Helpers sleep on `Thread_Pool.state`, which packs the dispatch generation
// below this bit and the shutdown request in it. Keeping both in the single
// word the helpers wait on means a publish and a shutdown are both a change to
// the value a sleeper compared against, so neither can slip past a waiter.
@(private)
POOL_SHUTDOWN :: u32(1 << 31)

@(private)
POOL_SEQ_MASK :: u32(0x7fff_ffff)

// Persistent worker pool shared by host-side kernels.
//
// Init once, dispatch many times: parallel_for performs no heap allocation and
// starts no threads, so a dispatch costs one futex wake for the helpers, one
// atomic publish, and one futex wait for the caller.
//
// A dispatch is published as a new generation in `state`. Each helper owns the
// chunk numbered by its `index`, so a helper that is asleep when a job arrives
// either sees the new generation or is woken by the broadcast; it then reads
// the job under `job_mutex` and runs its own chunk exactly once. Helpers whose
// chunk number is past the end of the job owe no completion, and every helper
// that does owe one posts exactly one credit to `pending`. The caller waits
// until `pending` reaches zero, re-reading it after each futex wait.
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
	// Guards `job`, so the generation a helper reads and the fields it describes
	// are always a matched pair.
	job_mutex: sync.Mutex,

	job: Pool_Job,
	// Completions the current job still owes the calling thread.
	pending: u32,
	// Dispatch generation in the low bits, `POOL_SHUTDOWN` in the top bit.
	state: u32,
}

// One published dispatch. `seq` is the generation it was published under; a
// helper only runs a job whose `seq` it has not seen yet.
@(private)
Pool_Job :: struct {
	seq:       u32,
	total:     int,
	chunks:    int,
	body:      Parallel_For_Proc,
	user_data: rawptr,
}

@(private)
Pool_Worker :: struct {
	pool: ^Thread_Pool,
	// thread_idx reported to the work body.
	index: int,
	// Generation this helper last ran. Each helper writes only its own slot, and
	// the padding keeps those writes off one another's cache lines.
	seen: u32,
	_pad: [44]u8,
}

// Sleeps on `word` until it differs from `expected` or a wake-up arrives. The
// futex compares the word itself, so a change that lands between the caller's
// load and this call makes it return immediately instead of sleeping.
@(private)
pool_futex_wait :: proc(word: ^u32, expected: u32) {
	sync.futex_wait(cast(^sync.Futex)word, expected)
}

@(private)
pool_futex_wake_all :: proc(word: ^u32) {
	sync.futex_broadcast(cast(^sync.Futex)word)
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
	pool.pending = 0
	pool.state = 0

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
			pool.workers[i].seen = 0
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

	state := sync.atomic_load_explicit(&pool.state, .Acquire)
	if state & POOL_SHUTDOWN == 0 {
		sync.atomic_store_explicit(&pool.state, state | POOL_SHUTDOWN, .Release)
		// The new state word is both the wake-up and the reason to exit, so a
		// helper that was about to sleep either sees it or is woken by it.
		pool_futex_wake_all(&pool.state)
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
	pool.pending = 0
	pool.state = 0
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
	if pool == nil {
		body(0, total_items, 0, user_data)
		return
	}

	// Lifecycle fields (`num_threads`, `spawned`) are only read under the
	// dispatch lock, which destroy holds while it tears them down.
	// A body that dispatches on its own pool, or another host thread using the
	// same pool, must not wait here: the helpers are already busy with work
	// that owes completions this call would consume. Running inline keeps both
	// cases correct without a deadlock.
	if !sync.mutex_try_lock(&pool.dispatch) {
		body(0, total_items, 0, user_data)
		return
	}
	defer sync.unlock(&pool.dispatch)

	// Re-checked under the lock: a destroy may have finished in between.
	if pool.num_threads <= 1 || pool.spawned == 0 {
		body(0, total_items, 0, user_data)
		return
	}
	state := sync.atomic_load_explicit(&pool.state, .Acquire)
	if state & POOL_SHUTDOWN != 0 {
		body(0, total_items, 0, user_data)
		return
	}

	chunks := min(total_items, min(pool.num_threads, pool.spawned + 1))
	if chunks <= 1 {
		// Nothing to hand out: one chunk is the calling thread's own work.
		body(0, total_items, 0, user_data)
		return
	}
	seq := ((state & POOL_SEQ_MASK) + 1) & POOL_SEQ_MASK
	if seq == 0 {
		seq = 1
	}

	// The completion count is armed before the job becomes visible: a helper that
	// reads the new job (even without having seen the state change) must find
	// credits to consume, or its decrement would underflow the counter.
	sync.lock(&pool.job_mutex)
	sync.atomic_store_explicit(&pool.pending, u32(chunks - 1), .Release)
	pool.job = Pool_Job {
		seq       = seq,
		total     = total_items,
		chunks    = chunks,
		body      = body,
		user_data = user_data,
	}
	sync.unlock(&pool.job_mutex)

	// Chunks 1 ..< chunks belong to the helpers with those indexes; each owes
	// exactly one completion. `chunks - 1 <= spawned`, so every owner exists.
	// Publish. The store changes the word helpers compare against and the wake
	// releases those already asleep on it; `chunks - 1 >= 1` guarantees that at
	// least one helper must run, so this cannot wake an empty job.
	sync.atomic_store_explicit(&pool.state, seq, .Release)
	pool_futex_wake_all(&pool.state)

	start, end := chunk_bounds(0, total_items, chunks)
	body(start, end, 0, user_data)

	for {
		remaining := sync.atomic_load_explicit(&pool.pending, .Acquire)
		if remaining == 0 {
			break
		}
		pool_futex_wait(&pool.pending, remaining)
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
		state := sync.atomic_load_explicit(&pool.state, .Acquire)
		if state & POOL_SHUTDOWN != 0 {
			return
		}

		sync.lock(&pool.job_mutex)
		job := pool.job
		sync.unlock(&pool.job_mutex)

		if job.seq == worker.seen {
			// Nothing new: sleep until `state` changes. The expected value is
			// the one loaded above, so a publish that lands in between turns
			// this into a no-op instead of a lost wake-up.
			pool_futex_wait(&pool.state, state)
			continue
		}
		worker.seen = job.seq

		// Jobs with fewer chunks than helpers leave the tail of the helpers
		// idle; they must not post a completion for a chunk nobody ran.
		if worker.index >= job.chunks {
			continue
		}
		start, end := chunk_bounds(worker.index, job.total, job.chunks)
		if start < end && job.body != nil {
			job.body(start, end, worker.index, job.user_data)
		}
		// Last completion wakes the caller, which re-reads the counter after
		// every wait, so the wake cannot be missed before it sleeps.
		if sync.atomic_sub_explicit(&pool.pending, 1, .Acq_Rel) == 1 {
			pool_futex_wake_all(&pool.pending)
		}
	}
}
