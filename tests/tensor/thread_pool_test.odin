package tensor

import "core:mem"
import "core:sync"
import "core:testing"
import "core:thread"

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
