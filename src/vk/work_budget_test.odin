package vk

import "core:testing"
import "vendor:vulkan"

@(test)
test_submit_budget_matches_chunk_timing_units :: proc(t: ^testing.T) {
	policy := submit_policy(true)
	testing.expect_value(t, policy, Submit_Policy{16_000_000, 33_000_000, 1_000_000_000})
	testing.expect_value(t, submit_policy(false), Submit_Policy{50_000_000, 100_000_000, 1_000_000_000})
	budget := submit_budget_init(policy, 128, 256)
	submit_budget_observe(&budget, 16, 8, {64_000_000, 4})
	testing.expect_value(t, budget.work, 128)
	submit_budget_observe(&budget, 16, 8, {128_000_000, 4})
	testing.expect_value(t, budget.work, 64)
	submit_budget_observe(&budget, 16, 4, {})
	testing.expect_value(t, budget.work, 64)
	budget = submit_budget_init(submit_policy(false), max(u64), max(u64))
	submit_budget_observe(&budget, max(u64), max(int), {1, 1})
	testing.expect_value(t, budget.work, max(u64))
}

@(test)
test_submit_budget_ladder_and_hysteresis :: proc(t: ^testing.T) {
	budget := submit_budget_init(submit_policy(true), 128, 160)
	submit_budget_observe(&budget, 16, 8, {16_000_001, 1})
	testing.expect_value(t, submit_budget_rows(budget, 32, 0, 16), 4)
	for duration in ([?]u64{13_000_000, 15_999_999, 16_000_000}) {
		submit_budget_observe(&budget, 16, 4, {duration, 1})
		testing.expect_value(t, submit_budget_rows(budget, 32, 0, 16), 4)
	}
	submit_budget_observe(&budget, 16, 4, {4_000_000, 1})
	testing.expect_value(t, budget.work, 158)
	testing.expect_value(t, submit_budget_rows(budget, 32, 0, 16), 8)
	testing.expect_value(t, submit_budget_rows(budget, 9, 0, 16), 9)
	testing.expect_value(t, submit_budget_rows(budget, 32, 3, 16), 3)
}

@(test)
test_submit_budget_avoids_single_row_when_rows_fit :: proc(t: ^testing.T) {
	budget := submit_budget_init(submit_policy(true), 1, 256)
	testing.expect_value(t, submit_budget_rows(budget, 0, 0, 64), 0)
	testing.expect_value(t, submit_budget_rows(budget, 1, 0, 64), 1)
	testing.expect_value(t, submit_budget_rows(budget, 2, 0, 64), 2)
	testing.expect_value(t, submit_budget_rows(budget, 32, 3, 64), 2)
	testing.expect_value(t, submit_budget_rows(budget, 32, 1, 64), 1)
}

@(test)
test_submit_budget_stops_ratcheting_on_fixed_cost_plateau :: proc(t: ^testing.T) {
	// Reproduces Defect 1 (LFM3 Performance prefill): a 64-token GEMM tile costs
	// ~95 ms regardless of whether 64, 32, 16, 8, 4, or 2 rows are requested,
	// while 128 rows (2 tiles) costs ~137 ms. Shrinking rows below the single-tile
	// plateau saves no GPU time and must not ratchet down to the 2-row floor.
	work_per_row :: u64(2048 * 7680)
	budget := submit_budget_init(submit_policy(false), PERFORMANCE_PREFILL_WORK, PERFORMANCE_PREFILL_WORK)

	// Chunk 0: 128 rows (2 tiles) -> 137 ms > 50 ms target -> shrinks to 32 rows.
	rows0 := submit_budget_rows(budget, 128, 0, work_per_row)
	testing.expect_value(t, rows0, 128)
	submit_budget_observe(&budget, work_per_row, rows0, {137_000_000, 1})

	// Simulate subsequent chunks where <= 64 rows all cost a fixed 95 ms (1 tile).
	rows := submit_budget_rows(budget, 128, 0, work_per_row)
	for _ in 0 ..< 8 {
		gpu_ns := rows > 64 ? u64(137_000_000) : u64(95_000_000)
		submit_budget_observe(&budget, work_per_row, rows, {gpu_ns, 1})
		rows = submit_budget_rows(budget, 128, 0, work_per_row)
	}
	testing.expectf(t, rows >= 32, "fixed-cost plateau must not ratchet to 2-row floor; got %d rows", rows)

	// Safety: if a flat submission exceeds policy.ceiling_ns (e.g. 180 ms > 100 ms),
	// shrinking must still proceed to protect against the watchdog.
	for _ in 0 ..< 8 {
		submit_budget_observe(&budget, work_per_row, rows, {180_000_000, 1})
		rows = submit_budget_rows(budget, 128, 0, work_per_row)
	}
	testing.expectf(t, rows < 32, "above-ceiling submissions must keep shrinking; got %d rows", rows)
}

@(test)
test_fence_timeout_preserves_pending_submission :: proc(t: ^testing.T) {
	wait_for_fences := vulkan.WaitForFences
	defer vulkan.WaitForFences = wait_for_fences
	vulkan.WaitForFences = proc "system" (
		device: vulkan.Device,
		count: u32,
		fences: [^]vulkan.Fence,
		wait_all: b32,
		timeout: u64,
	) -> vulkan.Result {
		return timeout == 1_000_000_000 ? .TIMEOUT : .ERROR_DEVICE_LOST
	}

	profiles := [2]bool{true, false}
	for balanced in profiles {
		ctx := Compute_Context{low_priority = balanced}
		slot := Command_Resources{in_flight = true}
		testing.expect_value(t, cmd_wait_reuse(&ctx, &slot), Vk_Error.Submit_Timed_Out)
		testing.expect(t, slot.in_flight)
		testing.expect(t, !ctx.device_lost)
		testing.expect_value(t, ctx.wait_error, Vk_Error.Submit_Timed_Out)
	}
}
