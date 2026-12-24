package tensor

import "core:mem"
import "core:sync"
import "core:testing"
import "core:thread"
import "core:time"

@(private)
Probe :: struct {
	hits:      []i32,
	seen: [16]i32,
}

@(private)
probe_body :: proc(start, end, thread_idx: int, user_data: rawptr) {
	probe := (^Probe)(user_data)
	probe.seen[thread_idx] += 1
	for index in start ..< end {
		probe.hits[index] += 1
	}
}

@(test)
chunk_bounds_partition_without_gaps_or_overlap :: proc(t: ^testing.T) {
	for total in (0 ..= 17) {
		for chunks in (1 ..= 8) {
			next := 0
			for chunk in 0 ..< chunks {
				start, end := chunk_bounds(chunk, total, chunks)
				testing.expectf(t, start == next, "total %d chunks %d chunk %d starts at %d, want %d", total, chunks, chunk, start, next)
				testing.expect(t, end >= start)
				next = end
			}
			testing.expectf(t, next == total, "total %d chunks %d covered %d items", total, chunks, next)
		}
	}
	start, end := chunk_bounds(3, 10, 3)
	testing.expect_value(t, start, 0)
	testing.expect_value(t, end, 0)
}

@(test)
thread_pool_visits_every_index_once :: proc(t: ^testing.T) {
	pool: Thread_Pool
	err := thread_pool_init(&pool, 8)
	testing.expect_value(t, err, Pool_Error.None)
	defer thread_pool_destroy(&pool)

	ITEM_COUNT :: 100_000
	hits := make([]i32, ITEM_COUNT)
	defer delete(hits)

	probe := Probe {
		hits = hits,
	}
	parallel_for(&pool, ITEM_COUNT, &probe, probe_body)

	for index in 0 ..< ITEM_COUNT {
		if hits[index] != 1 {
			testing.expectf(t, false, "index %d visited %d times", index, hits[index])
			return
		}
	}
	workers_used := 0
	for count in probe.seen {
		if count > 0 {
			workers_used += 1
		}
	}
	// 8 helper slots plus the calling thread; only the first 8 chunks can be
	// handed out, so at most 8 participants run, at least two if threading works.
	testing.expectf(t, workers_used >= 2, "only %d participants ran", workers_used)
}

@(test)
thread_pool_handles_fewer_items_than_threads :: proc(t: ^testing.T) {
	pool: Thread_Pool
	err := thread_pool_init(&pool, 8)
	testing.expect_value(t, err, Pool_Error.None)
	defer thread_pool_destroy(&pool)

	for _ in 0..<64 {
		for item_count in ([5]int{8, 2, 1, 3, 7}) {
			hits: [8]i32
			probe := Probe{hits = hits[:]}
			parallel_for(&pool, item_count, &probe, probe_body)
			for index in 0..<len(hits) {
				want := i32(1 if index < item_count else 0)
				testing.expect_value(t, hits[index], want)
				testing.expect_value(t, probe.seen[index], want)
			}
		}
	}
}

@(test)
thread_pool_single_thread_runs_inline :: proc(t: ^testing.T) {
	pool: Thread_Pool
	err := thread_pool_init(&pool, 1)
	testing.expect_value(t, err, Pool_Error.None)
	defer thread_pool_destroy(&pool)
	testing.expect_value(t, len(pool.threads), 0)

	probe := Probe {
		hits = make([]i32, 16),
	}
	defer delete(probe.hits)
	parallel_for(&pool, 16, &probe, probe_body)
	testing.expect_value(t, probe.hits[15], i32(1))
	testing.expect_value(t, probe.seen[0], i32(1))
}

@(test)
thread_pool_dispatch_allocates_nothing :: proc(t: ^testing.T) {
	pool: Thread_Pool
	err := thread_pool_init(&pool, 4)
	testing.expect_value(t, err, Pool_Error.None)
	defer thread_pool_destroy(&pool)

	probe := Probe {
		hits = make([]i32, 512),
	}
	defer delete(probe.hits)
	// Warm up so the first dispatch cannot be charged with lazy setup.
	parallel_for(&pool, 512, &probe, probe_body)

	tracking: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracking, context.allocator)
	defer mem.tracking_allocator_destroy(&tracking)

	previous_allocator := context.allocator
	context.allocator = mem.tracking_allocator(&tracking)
	defer context.allocator = previous_allocator

	before := tracking.total_allocation_count
	for _ in 0 ..< 64 {
		parallel_for(&pool, 512, &probe, probe_body)
	}
	testing.expect_value(t, tracking.total_allocation_count, before)
	testing.expect_value(t, tracking.total_memory_allocated, tracking.total_memory_freed)
}

@(test)
thread_pool_destroy_of_zero_pool_is_a_no_op :: proc(t: ^testing.T) {
	pool: Thread_Pool
	thread_pool_destroy(&pool)
	thread_pool_destroy(nil)
	testing.expect_value(t, pool.num_threads, 0)
}

// Fills the indices it is handed, so a dispatch that drops an index, hands one
// out twice, or returns before a helper finished is visible as a wrong count.
// Callers give each participant a disjoint slice, so no plain writes race.
@(private)
Fill_Probe :: struct {
	hits: []i32,
}

@(private)
fill_body :: proc(start, end, _: int, user_data: rawptr) {
	probe := (^Fill_Probe)(user_data)
	for index in start ..< end {
		probe.hits[index] += 1
	}
}

// Dispatches `rounds` times over `item_count` items and checks that every round
// visited every index exactly once.
@(private)
rapid_dispatches :: proc(t: ^testing.T, num_threads, item_count, rounds: int) {
	pool: Thread_Pool
	testing.expect_value(t, thread_pool_init(&pool, num_threads), Pool_Error.None)
	defer thread_pool_destroy(&pool)

	hits := make([]i32, item_count)
	defer delete(hits)
	probe := Fill_Probe {
		hits = hits,
	}

	for round in 0 ..< rounds {
		for index in 0 ..< item_count {
			hits[index] = 0
		}
		parallel_for(&pool, item_count, &probe, fill_body)
		for index in 0 ..< item_count {
			if hits[index] != 1 {
				testing.expectf(
					t,
					false,
					"%d threads, %d items: index %d visited %d times in round %d",
					num_threads,
					item_count,
					index,
					hits[index],
					round,
				)
				return
			}
		}
	}
}

// Back-to-back tiny dispatches are where a lost job wake-up shows up: the pool
// is published, woken and waited on faster than the helpers can go back to
// sleep. A hang here used to need a lucky interleaving; now it either completes
// or the item counts are wrong.
@(test)
thread_pool_rapid_tiny_dispatches :: proc(t: ^testing.T) {
	rounds :: 20_000
	rapid_dispatches(t, 4, 8, rounds)
	rapid_dispatches(t, 8, 8, rounds)

	// Partial and empty helper chunks: fewer items than threads, then exactly
	// one item, which has no helper chunk at all.
	for item_count in 1 ..= 9 {
		rapid_dispatches(t, 8, item_count, 64)
	}
}

@(test)
thread_pool_parks_between_bursts :: proc(t: ^testing.T) {
	pool: Thread_Pool
	testing.expect_value(t, thread_pool_init(&pool, 4), Pool_Error.None)
	defer thread_pool_destroy(&pool)

	hits: [4]i32
	probe := Probe{hits = hits[:]}
	for burst in 0..=4 {
		start := time.tick_now()
		for &worker in pool.workers {
			for sync.atomic_load(&worker.state) != .Parked {
				if time.tick_since(start) > 5*time.Second {
					testing.expectf(t, false, "worker %d failed to park after burst %d", worker.index, burst)
					return
				}
				time.sleep(time.Millisecond)
			}
		}
		if burst == 4 {
			break
		}
		for _ in 0..<1_000 {
			parallel_for(&pool, len(hits), &probe, probe_body)
		}
		for count, index in hits {
			want := i32((burst + 1) * 1_000)
			testing.expect_value(t, count, want)
			testing.expect_value(t, probe.seen[index], want)
		}
	}
}

@(test)
thread_pool_slow_helper_wakes_joiner :: proc(t: ^testing.T) {
	pool: Thread_Pool
	testing.expect_value(t, thread_pool_init(&pool, 2), Pool_Error.None)
	defer thread_pool_destroy(&pool)

	Join_Probe :: struct {
		pool:   ^Thread_Pool,
		joined: bool,
	}
	probe := Join_Probe{pool = &pool}
	parallel_for(&pool, 2, &probe, proc(_, _, index: int, data: rawptr) {
		if index == 1 {
			probe := (^Join_Probe)(data)
			worker := &probe.pool.workers[0]
			start := time.tick_now()
			for sync.atomic_load(&worker.state) != .Joining {
				if time.tick_since(start) > 5*time.Second {
					return
				}
				time.sleep(time.Millisecond)
			}
			probe.joined = true
		}
	})
	testing.expect(t, probe.joined)
}

@(test)
thread_pool_rapid_create_dispatch_destroy :: proc(t: ^testing.T) {
	tracking: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracking, context.allocator)
	defer mem.tracking_allocator_destroy(&tracking)

	constant_hits := make([]i32, 64)
	defer delete(constant_hits)
	probe := Fill_Probe {
		hits = constant_hits,
	}

	cycles :: 200
	for cycle in 0 ..< cycles {
		pool: Thread_Pool
		err := thread_pool_init(&pool, 4, mem.tracking_allocator(&tracking))
		testing.expect_value(t, err, Pool_Error.None)

		for index in 0 ..< len(constant_hits) {
			constant_hits[index] = 0
		}
		parallel_for(&pool, len(constant_hits), &probe, fill_body)
		for index in 0 ..< len(constant_hits) {
			if constant_hits[index] != 1 {
				testing.expectf(
					t,
					false,
					"cycle %d: index %d visited %d times",
					cycle,
					index,
					constant_hits[index],
				)
			}
		}
		// Destroy joins the helpers, so a helper that missed the shutdown wake
		// would hang right here.
		thread_pool_destroy(&pool)
		testing.expect_value(t, pool.num_threads, 0)
	}

	testing.expect_value(t, len(tracking.allocation_map), 0)
	testing.expect_value(t, tracking.total_memory_allocated, tracking.total_memory_freed)
	testing.expect_value(t, len(tracking.bad_free_array), 0)
}

// A body that dispatches on its own pool must not wait for helpers that are
// running that very body: the nested call runs inline instead.
@(private)
Nested_Counter :: struct {
	visits: i32,
}

@(private)
Nested_Job :: struct {
	pool:     ^Thread_Pool,
	counters: [16]Nested_Counter,
}

@(private)
nested_inner_body :: proc(start, end, _: int, user_data: rawptr) {
	counter := (^Nested_Counter)(user_data)
	for _ in start ..< end {
		counter.visits += 1
	}
}

@(private)
nested_outer_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Nested_Job)(user_data)
	for item in start ..< end {
		parallel_for(job.pool, 8, &job.counters[item], nested_inner_body)
	}
}

@(test)
thread_pool_nested_dispatch_runs_inline :: proc(t: ^testing.T) {
	pool: Thread_Pool
	testing.expect_value(t, thread_pool_init(&pool, 8), Pool_Error.None)
	defer thread_pool_destroy(&pool)

	job := Nested_Job {
		pool = &pool,
	}
	parallel_for(&pool, len(job.counters), &job, nested_outer_body)
	for item in 0 ..< len(job.counters) {
		testing.expectf(t, job.counters[item].visits == 8, "nested dispatch %d visited %d of 8 indices", item, job.counters[item].visits)
	}
}

// Two host threads sharing one pool must each get their whole range exactly
// once. The pool serializes them by letting one run its range inline while the
// other owns the helpers, so neither may consume the other's completions.
@(private)
Dispatcher :: struct {
	pool:     ^Thread_Pool,
	hits:     []i32,
	failures: ^u32,
}

@(private)
dispatcher_main :: proc(handle: ^thread.Thread) {
	job := (^Dispatcher)(handle.data)
	probe := Fill_Probe {
		hits = job.hits,
	}
	for _ in 0 ..< 500 {
		for index in 0 ..< len(job.hits) {
			job.hits[index] = 0
		}
		parallel_for(job.pool, len(job.hits), rawptr(&probe), fill_body)
		for index in 0 ..< len(job.hits) {
			if job.hits[index] != 1 {
				sync.atomic_add(job.failures, 1)
			}
		}
	}
}

@(test)
thread_pool_shared_between_dispatchers_stays_exact :: proc(t: ^testing.T) {
	pool: Thread_Pool
	testing.expect_value(t, thread_pool_init(&pool, 4), Pool_Error.None)
	defer thread_pool_destroy(&pool)

	failures: u32
	count :: 2
	dispatchers: [count]Dispatcher
	handles: [count]^thread.Thread
	hits := make([][16]i32, count)
	defer delete(hits)

	for index in 0 ..< count {
		dispatchers[index] = Dispatcher {
			pool     = &pool,
			hits     = hits[index][:],
			failures = &failures,
		}
		handle := thread.create(dispatcher_main)
		handle.data = &dispatchers[index]
		handles[index] = handle
	}
	for handle in handles {
		thread.start(handle)
	}
	for handle in handles {
		thread.join(handle)
		thread.destroy(handle)
	}

	testing.expect_value(t, failures, u32(0))
}

@(test)
thread_pool_rapid_dispatch_and_custom_allocator_destroy :: proc(t: ^testing.T) {
	tracker: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracker, context.allocator)
	defer mem.tracking_allocator_destroy(&tracker)

	pool: Thread_Pool
	err := thread_pool_init(&pool, 4, mem.tracking_allocator(&tracker))
	testing.expect_value(t, err, Pool_Error.None)

	ITEM_COUNT :: 257
	hits := make([]i32, ITEM_COUNT)
	defer delete(hits)
	probe := Probe {
		hits = hits,
	}
	ROUNDS :: 2_000
	for _ in 0 ..< ROUNDS {
		parallel_for(&pool, ITEM_COUNT, &probe, probe_body)
	}
	for index in 0 ..< ITEM_COUNT {
		if hits[index] != ROUNDS {
			testing.expectf(t, false, "index %d visited %d times, want %d", index, hits[index], ROUNDS)
			break
		}
	}
	for &worker in pool.workers {
		state := sync.atomic_load(&worker.state)
		testing.expect(t, state == .Idle || state == .Parked)
	}

	// Destroy under a different ambient allocator: frees must go back to the
	// pool's own allocator.
	{
		context.allocator = mem.panic_allocator()
		thread_pool_destroy(&pool)
	}
	testing.expect_value(t, len(tracker.allocation_map), 0)
	testing.expect_value(t, len(tracker.bad_free_array), 0)
}
