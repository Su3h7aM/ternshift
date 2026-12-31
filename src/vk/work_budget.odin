package vk

import "core:math/bits"

PREFILL_WORK_LOW :: u64(1) << 29
PREFILL_WORK_HIGH :: u64(1) << 31

// prefill_seed_work is the work of the first prefill submission, before the
// measured times change it.
prefill_seed_work :: proc(low_priority: bool) -> u64 {
	return low_priority ? PREFILL_WORK_LOW : PREFILL_WORK_HIGH
}

// Largest byte range one blocking copy or fill submission may move. At
// PCIe transfer rates this is a few milliseconds of GPU work, far below the
// 1 s fence watchdog, so a one-shot submission can never hold the GPU for
// seconds just because the caller asked for a large region.
TRANSFER_CHUNK_BYTES :: u64(16) << 20

transfer_chunk_bytes :: proc(total: u64) -> u64 {
	return min(total, TRANSFER_CHUNK_BYTES)
}

Submit_Policy :: struct {
	target_ns: u64,
	ceiling_ns: u64, // Threshold for alerts.
	watchdog_ns: u64,
}

// submit_policy is the length of one GPU submission. The GPU cannot stop a
// submission that runs, so a run at low priority keeps them short.
submit_policy :: proc(low_priority: bool) -> Submit_Policy {
	if low_priority {
		return {16_000_000, 33_000_000, SUBMIT_TIMEOUT_NS}
	}
	return {50_000_000, 100_000_000, SUBMIT_TIMEOUT_NS}
}

Submit_Budget :: struct {
	policy:          Submit_Policy,
	work, class_max: u64,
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
	gpu_ns, submissions, max_gpu_ns: u64,
}

// Chunk work is estimated from both the mean GPU timestamp across submissions
// and the single slowest submission (`max_gpu_ns`) so a hot expert bucket or
// dense slice cannot hide behind many tiny submissions. The growth dead band
// keeps timings near target from pushing the next chunk back up a rung
// immediately after a reduction. One step can at most double the work, and stays
// at or below the work at which the slowest submission reaches the target. With no
// time of the slowest submission, one step adds at most a quarter.
submit_budget_observe :: proc(budget: ^Submit_Budget, work_per_row: u64, rows: int, timing: Submission_Duration) {
	if timing.gpu_ns == 0 || timing.submissions == 0 || rows <= 0 {
		return
	}
	row_work := max(work_per_row, 1)
	used_work := min(u128(row_work) * u128(rows), u128(max(u64)))
	target := min(u128(budget.policy.target_ns) * u128(timing.submissions), u128(max(u64)))
	duration := u128(timing.gpu_ns)
	max_ns := u128(timing.max_gpu_ns)
	single_target := u128(budget.policy.target_ns)

	mean_over := duration > target
	max_over := max_ns > single_target
	if mean_over || max_over {
		base_work := min(used_work, u128(budget.work))
		reduced := base_work
		if mean_over {
			reduced = min(reduced, base_work * target / duration)
		}
		if max_over {
			reduced = min(reduced, base_work * single_target / max_ns)
		}
		budget.work = u64(max(reduced, 1))
		return
	}
	if duration <= target * 3 / 4 && (max_ns == 0 || max_ns <= single_target * 3 / 4) {
		estimated := used_work * target / duration
		if max_ns > 0 {
			estimated = min(estimated, used_work * single_target / max_ns)
		}
		growth_limit := u128(budget.work) + u128(max(1, max_ns > 0 ? budget.work : budget.work / 4))
		budget.work = u64(clamp(estimated, u128(budget.work), min(growth_limit, u128(budget.class_max))))
	}
}
