package vk

import "core:math/bits"

BALANCED_PREFILL_WORK :: u64(1) << 29
PERFORMANCE_PREFILL_WORK :: u64(1) << 31

Submit_Policy :: struct {
	target_ns: u64,
	ceiling_ns: u64, // Threshold for metrics and alerts.
	watchdog_ns: u64,
}

submit_policy :: proc(balanced: bool) -> Submit_Policy {
	if balanced {
		return {16_000_000, 33_000_000, SUBMIT_TIMEOUT_NS}
	}
	return {50_000_000, 100_000_000, SUBMIT_TIMEOUT_NS}
}

Submit_Budget :: struct {
	policy:           Submit_Policy,
	work, class_max:  u64,
	last_rows:        int,
	last_per_sub_ns:  u64,
	fixed_floor_rows: int,
}

submit_budget_init :: proc(policy: Submit_Policy, seed_work, class_max: u64) -> Submit_Budget {
	limit := max(class_max, 1)
	return {policy = policy, work = clamp(seed_work, 1, limit), class_max = limit}
}

submit_budget_rows :: proc(budget: Submit_Budget, requested, grid_rows: int, work_per_row: u64) -> int {
	row_limit := grid_rows > 0 ? min(requested, grid_rows) : requested
	if row_limit <= 1 {
		return max(row_limit, 0)
	}
	affordable := max(2, budget.work / max(work_per_row, 1))
	if affordable >= u64(row_limit) {
		return row_limit
	}
	return int(u64(1) << (63 - bits.count_leading_zeros(affordable)))
}

Submission_Duration :: struct {
	gpu_ns, submissions: u64,
}

// Chunk work is estimated from the sum of GPU timestamps against one target
// per timed submission. The growth dead band keeps timings near target from
// pushing the next chunk back up a rung immediately after a reduction.
//
// When halving rows produces negligible per-submission speedup (fixed overhead
// or tile quantization) while staying within the policy ceiling, hold at the
// larger row count instead of ratcheting to the 2-row floor.
submit_budget_observe :: proc(budget: ^Submit_Budget, work_per_row: u64, rows: int, timing: Submission_Duration) {
	if timing.gpu_ns == 0 || timing.submissions == 0 || rows <= 0 {
		return
	}
	row_work := max(work_per_row, 1)
	used_work := min(u128(row_work) * u128(rows), u128(max(u64)))
	target := min(u128(budget.policy.target_ns) * u128(timing.submissions), u128(max(u64)))
	duration := u128(timing.gpu_ns)
	per_sub_ns := timing.gpu_ns / timing.submissions

	defer {
		budget.last_rows = rows
		budget.last_per_sub_ns = per_sub_ns
	}

	if duration > target {
		if budget.last_rows > rows &&
		   budget.last_per_sub_ns > 0 &&
		   budget.last_per_sub_ns <= budget.policy.ceiling_ns &&
		   u128(per_sub_ns) * 100 >= u128(budget.last_per_sub_ns) * 85 {
			budget.fixed_floor_rows = max(budget.fixed_floor_rows, budget.last_rows)
			floor_work := min(u128(row_work) * u128(budget.fixed_floor_rows), u128(budget.class_max))
			budget.work = u64(max(u128(budget.work), floor_work))
			return
		}
		if per_sub_ns > budget.policy.ceiling_ns {
			budget.fixed_floor_rows = 0
		}
		reduced := min(used_work, u128(budget.work)) * target / duration
		if budget.fixed_floor_rows > 0 {
			floor_work := min(u128(row_work) * u128(budget.fixed_floor_rows), u128(budget.class_max))
			reduced = max(reduced, floor_work)
		}
		budget.work = u64(max(reduced, 1))
		return
	}
	if duration <= target * 3 / 4 {
		budget.fixed_floor_rows = 0
		estimated := used_work * target / duration
		growth_limit := u128(budget.work) + u128(max(1, budget.work / 4))
		budget.work = u64(clamp(estimated, u128(budget.work), min(growth_limit, u128(budget.class_max))))
	}
}
