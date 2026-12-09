package tensor

// How much memory and parallelism a run may use.
Resource_Budget :: struct {
	ram_budget_bytes:  u64,
	vram_budget_bytes: u64,
	os_reserve_bytes:  u64,
	thread_count:      int,
}

