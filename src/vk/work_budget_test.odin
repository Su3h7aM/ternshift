package vk

import "core:testing"
import "vendor:vulkan"

@(test)
test_prefill_rows_work_and_device_limits :: proc(t: ^testing.T) {
	ctx := Compute_Context{caps = {max_compute_workgroup_count = {65535, 48, 65535}}}
	testing.expect_value(t, prefill_rows(&ctx, 512, 1), 48)
	testing.expect_value(t, prefill_rows(&ctx, 512, 64_000_000), 33)
	ctx.low_priority = true
	testing.expect_value(t, prefill_rows(&ctx, 512, 64_000_000), 8)
	testing.expect_value(t, prefill_rows(&ctx, 4, 64_000_000), 4)
	testing.expect_value(t, prefill_rows(&ctx, 512, max(u64)), 1)
	testing.expect_value(t, prefill_rows(&ctx, 0, 1), 0)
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
		return timeout == BALANCED_SUBMIT_TIMEOUT_NS ? .TIMEOUT : .ERROR_DEVICE_LOST
	}

	ctx := Compute_Context{low_priority = true}
	slot := Command_Resources{in_flight = true}
	testing.expect_value(t, cmd_wait_reuse(&ctx, &slot), Vk_Error.Submit_Timed_Out)
	testing.expect(t, slot.in_flight)
	testing.expect(t, !ctx.device_lost)
	ctx.low_priority = false
	testing.expect_value(t, cmd_wait_reuse(&ctx, &slot), Vk_Error.Device_Lost)
	testing.expect(t, !slot.in_flight)
	testing.expect(t, ctx.device_lost)
}
