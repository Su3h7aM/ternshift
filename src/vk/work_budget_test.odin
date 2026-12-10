package vk

import "core:testing"
import "vendor:vulkan"

@(test)
test_submit_budget :: proc(t: ^testing.T) {
	balanced, performance := submit_policy(true), submit_policy(false)
	testing.expect_value(t, balanced, Submit_Policy{16_000_000, 33_000_000, 1_000_000_000})
	testing.expect_value(t, performance, Submit_Policy{50_000_000, 100_000_000, 1_000_000_000})
	budget := submit_budget_init(balanced, 64, 120)
	testing.expect_value(t, submit_budget_rows(budget, 10, 0, 64), 1)
	submit_budget_observe(&budget, 64, 1, 4_000_000)
	testing.expect_value(t, budget.work, 80)
	submit_budget_observe(&budget, 64, 1, 4_000_000)
	testing.expect_value(t, budget.work, 100)
	submit_budget_observe(&budget, 64, 1, 4_000_000)
	testing.expect_value(t, budget.work, 120)
	testing.expect_value(t, submit_budget_rows(budget, 10, 3, 16), 3)
	testing.expect_value(t, submit_budget_rows(budget, 2, 3, 16), 2)
	testing.expect_value(t, submit_budget_rows(budget, 0, 3, 16), 0)
	submit_budget_observe(&budget, 24, 5, 32_000_000)
	testing.expect_value(t, budget.work, 60)
	submit_budget_observe(&budget, 64, 1, 0)
	testing.expect_value(t, budget.work, 60)
	testing.expect_value(t, submit_budget_rows(budget, 10, 3, 64), 1)
	submit_budget_observe(&budget, 48, 1, 100_000_000)
	testing.expect_value(t, budget.work, 48)
	submit_budget_observe(&budget, 48, 1, 4_000_000)
	testing.expect_value(t, budget.work, 60)
	budget = submit_budget_init(performance, max(u64), max(u64))
	submit_budget_observe(&budget, max(u64), max(int), 1)
	testing.expect_value(t, budget.work, max(u64))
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
