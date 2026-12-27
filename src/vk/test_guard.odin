package vk

import "core:sync"
import "core:time"

// The Vulkan function table and the environment belong to the whole process. Tests
// run on several threads, and a few replace a Vulkan function or set a variable.
// In test builds every open context holds this guard as a reader. A test that
// changes process state calls `test_exclusive` and then runs alone. Other builds
// contain none of this.

@(private = "file")
guard: struct {
	mutex:           sync.Mutex,
	changed:         sync.Cond,
	readers:         int,
	writers_waiting: int,
	writing:         bool,
}

@(private = "file")
TEST_EXCLUSIVE_TIMEOUT :: 2 * time.Minute

// Contexts open on this thread. A thread that already holds the guard never waits
// for it again, so a test can open several contexts.
@(private = "file", thread_local)
guard_depth: int

@(private = "file", thread_local)
guard_exclusive: bool

@(private)
test_guard_enter :: proc() {
	when ODIN_TEST {
		guard_depth += 1
		if guard_depth > 1 || guard_exclusive {
			return
		}
		sync.guard(&guard.mutex)
		for guard.writing || guard.writers_waiting > 0 {
			sync.wait(&guard.changed, &guard.mutex)
		}
		guard.readers += 1
	}
}

@(private)
test_guard_leave :: proc() {
	when ODIN_TEST {
		guard_depth -= 1
		if guard_depth > 0 || guard_exclusive {
			return
		}
		sync.guard(&guard.mutex)
		guard.readers -= 1
		sync.broadcast(&guard.changed)
	}
}

// test_exclusive lets the calling test run alone until its scope ends. Call it
// before the test opens a context.
@(deferred_none = test_exclusive_end)
test_exclusive :: proc() {
	when ODIN_TEST {
		assert(guard_depth == 0 && !guard_exclusive, "test_exclusive must come before the first context")
		sync.guard(&guard.mutex)
		guard.writers_waiting += 1
		for guard.writing || guard.readers > 0 {
			// A test that crashed never closes its context. Fail instead of waiting forever.
			if !sync.wait_with_timeout(&guard.changed, &guard.mutex, TEST_EXCLUSIVE_TIMEOUT) {
				guard.writers_waiting -= 1
				sync.broadcast(&guard.changed)
				panic("another test kept its context open for too long, or crashed")
			}
		}
		guard.writers_waiting -= 1
		guard.writing = true
		guard_exclusive = true
	}
}

test_exclusive_end :: proc() {
	when ODIN_TEST {
		sync.guard(&guard.mutex)
		guard.writing = false
		guard_exclusive = false
		sync.broadcast(&guard.changed)
	}
}
