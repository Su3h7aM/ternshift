package vk

@(private)
BALANCED_PREFILL_WORK :: u64(1) << 29

@(private)
PERFORMANCE_PREFILL_WORK :: u64(1) << 31

// Estimate rows from the most expensive dispatch and the device's row-axis
// grid limit. Keep one row available for sequential forward progress.
prefill_rows :: proc(
	ctx: ^Compute_Context,
	requested: int,
	work_per_row: u64,
	performance_budget := PERFORMANCE_PREFILL_WORK,
) -> int {
	work_budget := ctx.low_priority ? BALANCED_PREFILL_WORK : performance_budget
	return prefill_dispatch_rows(ctx, requested, work_per_row, work_budget)
}

prefill_dispatch_rows :: proc(
	ctx: ^Compute_Context,
	requested: int,
	work_per_row, work_budget: u64,
) -> int {
	if requested <= 0 {
		return 0
	}
	grid_rows := int(ctx.caps.max_compute_workgroup_count[1])
	row_limit := grid_rows > 0 ? min(requested, grid_rows) : requested
	return min(row_limit, max(1, int(work_budget / max(work_per_row, 1))))
}
