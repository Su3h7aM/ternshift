package vk

import "core:testing"
import "vendor:vulkan"

@(test)
test_transfer_chunk_bounds_one_shot_submissions :: proc(t: ^testing.T) {
	testing.expect_value(t, TRANSFER_CHUNK_BYTES, u64(16) << 20)
	testing.expect_value(t, transfer_chunk_bytes(0), u64(0))
	testing.expect_value(t, transfer_chunk_bytes(4), u64(4))
	testing.expect_value(t, transfer_chunk_bytes(TRANSFER_CHUNK_BYTES), TRANSFER_CHUNK_BYTES)
	testing.expect_value(t, transfer_chunk_bytes((TRANSFER_CHUNK_BYTES * 3) + 8), TRANSFER_CHUNK_BYTES)
	testing.expect_value(t, transfer_chunk_bytes(max(u64)), TRANSFER_CHUNK_BYTES)
}

@(test)
test_submit_budget_matches_chunk_timing_units :: proc(t: ^testing.T) {
	policy := submit_policy(true)
	testing.expect_value(t, policy, Submit_Policy{16_000_000, 33_000_000, 1_000_000_000})
	testing.expect_value(t, submit_policy(false), Submit_Policy{50_000_000, 100_000_000, 1_000_000_000})
	budget := submit_budget_init(policy, 128, 256)
	submit_budget_observe(&budget, 16, 8, {64_000_000, 4, 16_000_000})
	testing.expect_value(t, budget.work, 128)
	submit_budget_observe(&budget, 16, 8, {128_000_000, 4, 32_000_000})
	testing.expect_value(t, budget.work, 64)
	submit_budget_observe(&budget, 16, 4, {})
	testing.expect_value(t, budget.work, 64)
	budget = submit_budget_init(submit_policy(false), max(u64), max(u64))
	submit_budget_observe(&budget, max(u64), max(int), {1, 1, 1})
	testing.expect_value(t, budget.work, max(u64))
}

@(test)
test_submit_budget_ladder_and_hysteresis :: proc(t: ^testing.T) {
	budget := submit_budget_init(submit_policy(true), 128, 160)
	submit_budget_observe(&budget, 16, 8, {16_000_001, 1, 16_000_001})
	testing.expect_value(t, submit_budget_rows(budget, 32, 0, 16), 4)
	for duration in ([?]u64{13_000_000, 15_999_999, 16_000_000}) {
		submit_budget_observe(&budget, 16, 4, {duration, 1, duration})
		testing.expect_value(t, submit_budget_rows(budget, 32, 0, 16), 4)
	}
	submit_budget_observe(&budget, 16, 4, {4_000_000, 1, 4_000_000})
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

@(test)
test_submit_budget_reacts_to_max_submission_overrun :: proc(t: ^testing.T) {
	policy := submit_policy(false)
	budget := submit_budget_init(policy, PERFORMANCE_PREFILL_WORK, PERFORMANCE_PREFILL_WORK * 32)
	work_per_row := u64(1 << 25) // 64 rows at 2 GiB seed.
	testing.expect_value(t, submit_budget_rows(budget, 2048, 0, work_per_row), 64)
	// 9 fast 5 ms submissions + 1 hot 120 ms submission: mean = 16.5 ms (< 50 ms),
	// max = 120 ms (> 50 ms target). Budget must shrink rather than grow.
	submit_budget_observe(&budget, work_per_row, 64, {
		gpu_ns      = 9 * 5_000_000 + 120_000_000,
		submissions = 10,
		max_gpu_ns  = 120_000_000,
	})
	testing.expect(t, budget.work < PERFORMANCE_PREFILL_WORK)
	testing.expect(t, submit_budget_rows(budget, 2048, 0, work_per_row) < 64)
}

@(test)
test_submit_budget_bounded_slices_do_not_pin_at_floor :: proc(t: ^testing.T) {
	policy := submit_policy(false)
	budget := submit_budget_init(policy, PERFORMANCE_PREFILL_WORK, PERFORMANCE_PREFILL_WORK * 8)
	work_per_row := u64(1 << 24) // 128 rows at 2 GiB seed.
	// Simulate 4-layer sliced LFM3 prefill: 6 slices per chunk, each ~20 ms (max 25 ms).
	for _ in 0 ..< 16 {
		rows := submit_budget_rows(budget, 512, 0, work_per_row)
		testing.expect(t, rows >= 128)
		submit_budget_observe(&budget, work_per_row, rows, {
			gpu_ns      = 6 * 20_000_000,
			submissions = 6,
			max_gpu_ns  = 25_000_000,
		})
	}
	testing.expect_value(t, submit_budget_rows(budget, 512, 0, work_per_row), 512)
}
