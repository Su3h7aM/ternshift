package vk

BALANCED_PREFILL_WORK :: u64(1) << 29
PERFORMANCE_PREFILL_WORK :: u64(1) << 31

Submit_Policy :: struct {
	target_ns, ceiling_ns, watchdog_ns: u64,
}

submit_policy :: proc(balanced: bool) -> Submit_Policy {
	if balanced {
		return {16_000_000, 33_000_000, SUBMIT_TIMEOUT_NS}
	}
	return {50_000_000, 100_000_000, SUBMIT_TIMEOUT_NS}
}

Submit_Budget :: struct {
	policy: Submit_Policy,
	work, class_max: u64,
}

submit_budget_init :: proc(policy: Submit_Policy, work_per_row, class_max: u64) -> Submit_Budget {
	limit := max(class_max, 1)
	return {policy, clamp(work_per_row, 1, limit), limit}
}

submit_budget_rows :: proc(budget: Submit_Budget, requested, grid_rows: int, work_per_row: u64) -> int {
	row_limit := grid_rows > 0 ? min(requested, grid_rows) : requested
	if row_limit <= 0 {
		return 0
	}
	return int(clamp(budget.work / max(work_per_row, 1), 1, u64(row_limit)))
}

submit_budget_observe :: proc(budget: ^Submit_Budget, work_per_row: u64, rows: int, duration_ns: u64) {
	if duration_ns == 0 || rows <= 0 {
		return
	}
	work := max(work_per_row, 1)
	used_work := min(u128(work) * u128(rows), u128(max(u64)))
	estimated := used_work * u128(budget.policy.target_ns) / u128(duration_ns)
	if duration_ns > budget.policy.target_ns {
		reduced := min(used_work, u128(budget.work)) * u128(budget.policy.target_ns) / u128(duration_ns)
		budget.work = u64(max(reduced, u128(min(work, budget.work))))
		return
	}
	growth_limit := u128(budget.work) * 5 / 4
	budget.work = u64(clamp(estimated, u128(budget.work), min(growth_limit, u128(budget.class_max))))
}
