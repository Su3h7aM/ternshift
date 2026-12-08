package tensor

import "core:mem"
import "core:testing"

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

	hits := make([]i32, 3)
	defer delete(hits)
	probe := Probe {
		hits = hits,
	}
	parallel_for(&pool, 3, &probe, probe_body)
	for index in 0 ..< 3 {
		testing.expect_value(t, hits[index], i32(1))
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
