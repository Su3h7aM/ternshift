package tensor

// Fraction of physical RAM held back from tensor budgets so the OS, page cache
// and other processes keep breathing room.
OS_RESERVE_FRACTION :: 0.15

// Fraction of VRAM budgets a model may claim; the remainder covers the
// compositor, driver bookkeeping and allocator fragmentation.
VRAM_BUDGET_FRACTION :: 0.90

// Floor for the RAM budget so a small host still gets a usable plan.
MIN_RAM_BUDGET_BYTES :: u64(256 << 20)

// How much memory and parallelism a run may use.
Resource_Budget :: struct {
	ram_budget_bytes:  u64,
	vram_budget_bytes: u64,
	os_reserve_bytes:  u64,
	thread_count:      int,
}

