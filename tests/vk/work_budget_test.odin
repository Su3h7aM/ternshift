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
	test_exclusive()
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

@(test)
test_fail_fast_blocks_recording_and_submit_after_timeout_or_device_loss :: proc(t: ^testing.T) {
	test_exclusive()
	wait_for_fences := vulkan.WaitForFences
	queue_submit_fn := vulkan.QueueSubmit
	alloc_cmd := vulkan.AllocateCommandBuffers
	create_fence := vulkan.CreateFence
	create_sem := vulkan.CreateSemaphore
	reset_fences := vulkan.ResetFences
	cmd_dispatch_fn := vulkan.CmdDispatch
	cmd_dispatch_indirect_fn := vulkan.CmdDispatchIndirect
	defer {
		vulkan.WaitForFences = wait_for_fences
		vulkan.QueueSubmit = queue_submit_fn
		vulkan.AllocateCommandBuffers = alloc_cmd
		vulkan.CreateFence = create_fence
		vulkan.CreateSemaphore = create_sem
		vulkan.ResetFences = reset_fences
		vulkan.CmdDispatch = cmd_dispatch_fn
		vulkan.CmdDispatchIndirect = cmd_dispatch_indirect_fn
	}

	// Poison any driver calls that must never execute after timeout/device loss.
	vulkan.QueueSubmit = nil
	vulkan.AllocateCommandBuffers = nil
	vulkan.CreateFence = nil
	vulkan.CreateSemaphore = nil
	vulkan.ResetFences = nil
	vulkan.CmdDispatch = nil
	vulkan.CmdDispatchIndirect = nil

	for want_result, want_err in ([2]struct{res: vulkan.Result, err: Vk_Error}{
		{.TIMEOUT, .Submit_Timed_Out},
		{.ERROR_DEVICE_LOST, .Device_Lost},
	}) {
		vulkan.WaitForFences = proc "system" (
			_: vulkan.Device, _: u32, _: [^]vulkan.Fence, _: b32, _: u64,
		) -> vulkan.Result {
			return .TIMEOUT
		}
		if want_result.res == .ERROR_DEVICE_LOST {
			vulkan.WaitForFences = proc "system" (
				_: vulkan.Device, _: u32, _: [^]vulkan.Fence, _: b32, _: u64,
			) -> vulkan.Result {
				return .ERROR_DEVICE_LOST
			}
		}

		owner := Compute_Context{last_submission_ns = 42_000_000}
		borrowed := Compute_Context{submission_owner = &owner}
		borrowed.caps.timeline_semaphore = true
		slot := Command_Resources{
			buffer    = cast(vulkan.CommandBuffer)&owner,
			fence     = 1,
			layer     = 17,
			phase     = .Experts,
			in_flight = true,
		}
		testing.expect_value(t, cmd_wait_reuse(&borrowed, &slot), want_result.err)
		testing.expect_value(t, submission_status(&owner), want_result.err)
		testing.expect_value(t, submission_status(&borrowed), want_result.err)
		testing.expect_value(t, owner.last_result, want_result.res)
		testing.expect_value(t, owner.last_submission_label, "experts")
		testing.expect_value(t, owner.last_submission_layer.?, 17)
		testing.expect_value(t, owner.last_submission_phase.?, Submission_Phase.Experts)

		// All subsequent allocate/record/submit paths must fail fast without calling Vulkan.
		_, begin_err := cmd_begin(&borrowed)
		testing.expect_value(t, begin_err, want_result.err)
		_, begin_reuse_err := cmd_begin_reuse(&borrowed, &slot)
		testing.expect_value(t, begin_reuse_err, want_result.err)
		empty_slot: Command_Resources
		testing.expect_value(t, create_command_resources(&borrowed, &empty_slot), want_result.err)
		_, sem_err := create_timeline_semaphore(&borrowed)
		testing.expect_value(t, sem_err, want_result.err)
		owner.device = cast(vulkan.Device)&owner
		borrowed.device = owner.device
		testing.expect_value(t, submit_guard_begin(&borrowed), want_result.err)

		idle_slot := Command_Resources{buffer = cast(vulkan.CommandBuffer)&owner, fence = 2}
		cmd := Command{ctx = &borrowed, buffer = idle_slot.buffer, active = true}
		cmd_dispatch(&cmd, 1, 1, 1)
		buf := Buffer{}
		cmd_dispatch_indirect(&cmd, &buf, 0)
		testing.expect_value(t, cmd_end_reuse(&borrowed, &cmd, &idle_slot), want_result.err)
		testing.expect_value(t, cmd_end_and_submit(&cmd), want_result.err)
		testing.expect_value(t, cmd_submit_reuse(&borrowed, &idle_slot), want_result.err)
		chain := [1]vulkan.CommandBuffer{idle_slot.buffer}
		testing.expect_value(t, cmd_submit_reuse_chain(&borrowed, chain[:], &idle_slot), want_result.err)
		testing.expect_value(t, cmd_submit_reuse_sync(&borrowed, &idle_slot, 1, 1), want_result.err)
		fence: vulkan.Fence = 3
		testing.expect_value(t, cmd_submit_chain_wait(&borrowed, chain[:], &fence, "chain"), want_result.err)
		testing.expect_value(t, wait_timeline_semaphore(&borrowed, 1, 1), want_result.err)
		testing.expect_value(t, wait_queued_work(&borrowed, "drain"), want_result.err)
		_ = want_err
	}

	// Argument validation on submit helpers (nil lead / nil chain buffer).
	fresh: Compute_Context
	res := Command_Resources{buffer = cast(vulkan.CommandBuffer)&fresh, fence = 1}
	nil_lead := Command_Resources{fence = 2}
	testing.expect_value(t, cmd_submit_reuse(&fresh, &res, &nil_lead, 1, 1), Vk_Error.Command_Record_Failed)
	bad_chain := [2]vulkan.CommandBuffer{nil, res.buffer}
	testing.expect_value(t, cmd_submit_reuse_chain(&fresh, bad_chain[:], &res), Vk_Error.Command_Record_Failed)
	fence: vulkan.Fence = 3
	testing.expect_value(t, cmd_submit_chain_wait(&fresh, bad_chain[:], &fence), Vk_Error.Command_Record_Failed)
}

@(private = "file")
Captured_Submit :: struct {
	calls:          int,
	count:          u32,
	infos:          [4]vulkan.SubmitInfo,
	wait_sems:      [4]vulkan.Semaphore,
	wait_vals:      [4]u64,
	wait_stages:    [4]vulkan.PipelineStageFlags,
	has_timeline:   [4]bool,
	ret_result:     vulkan.Result,
}

@(private = "file")
captured_submit: Captured_Submit

@(test)
test_queue_submit_batch_merges_or_falls_back_transfer_wait :: proc(t: ^testing.T) {
	test_exclusive()
	saved_submit := vulkan.QueueSubmit
	defer vulkan.QueueSubmit = saved_submit

	vulkan.QueueSubmit = proc "system" (
		_: vulkan.Queue, count: u32, infos: [^]vulkan.SubmitInfo, _: vulkan.Fence,
	) -> vulkan.Result {
		captured_submit.calls += 1
		captured_submit.count = count
		for i in 0 ..< min(int(count), len(captured_submit.infos)) {
			info := infos[i]
			captured_submit.infos[i] = info
			if info.waitSemaphoreCount > 0 && info.pWaitSemaphores != nil {
				captured_submit.wait_sems[i] = info.pWaitSemaphores[0]
			}
			if info.waitSemaphoreCount > 0 && info.pWaitDstStageMask != nil {
				captured_submit.wait_stages[i] = info.pWaitDstStageMask[0]
			}
			if info.pNext != nil {
				tl := (^vulkan.TimelineSemaphoreSubmitInfo)(info.pNext)
				if tl.sType == .TIMELINE_SEMAPHORE_SUBMIT_INFO {
					captured_submit.has_timeline[i] = true
					if tl.waitSemaphoreValueCount > 0 && tl.pWaitSemaphoreValues != nil {
						captured_submit.wait_vals[i] = tl.pWaitSemaphoreValues[0]
					}
				}
			}
		}
		return captured_submit.ret_result
	}

	fake_queue := cast(vulkan.Queue)&captured_submit
	fake_cmd := cast(vulkan.CommandBuffer)&captured_submit
	expected_stage: vulkan.PipelineStageFlags = {.COMPUTE_SHADER, .TRANSFER, .DRAW_INDIRECT}

	// 1. Merged path: infos[0] has no waits, no signals, no pNext.
	ctx := Compute_Context{queue = fake_queue, transfer_acquire = {semaphore = 11, value = 77}}
	orig := [1]vulkan.SubmitInfo{{sType = .SUBMIT_INFO, commandBufferCount = 1, pCommandBuffers = &fake_cmd}}
	captured_submit = {ret_result = .SUCCESS}
	testing.expect_value(t, queue_submit_batch(&ctx, fake_queue, orig[:], 0), vulkan.Result.SUCCESS)
	testing.expect_value(t, captured_submit.calls, 1)
	testing.expect_value(t, captured_submit.count, u32(1))
	testing.expect_value(t, captured_submit.infos[0].commandBufferCount, u32(1))
	testing.expect_value(t, captured_submit.infos[0].waitSemaphoreCount, u32(1))
	testing.expect_value(t, captured_submit.wait_sems[0], vulkan.Semaphore(11))
	testing.expect_value(t, captured_submit.wait_vals[0], u64(77))
	testing.expect_value(t, captured_submit.wait_stages[0], expected_stage)
	testing.expect(t, captured_submit.has_timeline[0])
	// Caller's SubmitInfo must not be mutated.
	testing.expect_value(t, orig[0].waitSemaphoreCount, u32(0))
	testing.expect(t, orig[0].pNext == nil)
	// transfer_acquire clears on SUCCESS.
	testing.expect_value(t, ctx.transfer_acquire, Timeline_Point{})

	// 2. Fallback path: infos[0] already has a wait semaphore.
	existing_sem: vulkan.Semaphore = 22
	existing_stage: vulkan.PipelineStageFlags = {.COMPUTE_SHADER}
	ctx.transfer_acquire = {semaphore = 12, value = 88}
	with_wait := [1]vulkan.SubmitInfo{{
		sType = .SUBMIT_INFO,
		waitSemaphoreCount = 1,
		pWaitSemaphores = &existing_sem,
		pWaitDstStageMask = &existing_stage,
		commandBufferCount = 1,
		pCommandBuffers = &fake_cmd,
	}}
	captured_submit = {ret_result = .SUCCESS}
	testing.expect_value(t, queue_submit_batch(&ctx, fake_queue, with_wait[:], 0), vulkan.Result.SUCCESS)
	testing.expect_value(t, captured_submit.count, u32(2))
	testing.expect_value(t, captured_submit.infos[0].commandBufferCount, u32(0))
	testing.expect_value(t, captured_submit.wait_sems[0], vulkan.Semaphore(12))
	testing.expect_value(t, captured_submit.wait_vals[0], u64(88))
	testing.expect_value(t, captured_submit.infos[1].commandBufferCount, u32(1))
	testing.expect_value(t, captured_submit.wait_sems[1], vulkan.Semaphore(22))
	testing.expect_value(t, ctx.transfer_acquire, Timeline_Point{})

	// 3. Fallback path: infos[0] already has pNext timeline info.
	signal_val: u64 = 99
	existing_tl := vulkan.TimelineSemaphoreSubmitInfo{
		sType = .TIMELINE_SEMAPHORE_SUBMIT_INFO,
		signalSemaphoreValueCount = 1,
		pSignalSemaphoreValues = &signal_val,
	}
	ctx.transfer_acquire = {semaphore = 13, value = 55}
	with_pnext := [1]vulkan.SubmitInfo{{
		sType = .SUBMIT_INFO,
		pNext = &existing_tl,
		commandBufferCount = 1,
		pCommandBuffers = &fake_cmd,
	}}
	captured_submit = {ret_result = .SUCCESS}
	testing.expect_value(t, queue_submit_batch(&ctx, fake_queue, with_pnext[:], 0), vulkan.Result.SUCCESS)
	testing.expect_value(t, captured_submit.count, u32(2))
	testing.expect_value(t, captured_submit.infos[0].commandBufferCount, u32(0))
	testing.expect_value(t, captured_submit.wait_sems[0], vulkan.Semaphore(13))
	testing.expect_value(t, captured_submit.infos[1].commandBufferCount, u32(1))
	testing.expect(t, captured_submit.infos[1].pNext == &existing_tl)

	// 4. Fallback path: infos[0] has signalSemaphoreCount > 0 with nil pNext.
	sig_sem: vulkan.Semaphore = 33
	ctx.transfer_acquire = {semaphore = 14, value = 66}
	with_sig := [1]vulkan.SubmitInfo{{
		sType = .SUBMIT_INFO,
		commandBufferCount = 1,
		pCommandBuffers = &fake_cmd,
		signalSemaphoreCount = 1,
		pSignalSemaphores = &sig_sem,
	}}
	captured_submit = {ret_result = .SUCCESS}
	testing.expect_value(t, queue_submit_batch(&ctx, fake_queue, with_sig[:], 0), vulkan.Result.SUCCESS)
	testing.expect_value(t, captured_submit.count, u32(2))
	testing.expect_value(t, captured_submit.infos[0].commandBufferCount, u32(0))
	testing.expect_value(t, captured_submit.infos[1].signalSemaphoreCount, u32(1))

	// 5. Fallback path: empty infos slice.
	ctx.transfer_acquire = {semaphore = 15, value = 44}
	captured_submit = {ret_result = .SUCCESS}
	testing.expect_value(t, queue_submit_batch(&ctx, fake_queue, nil, 0), vulkan.Result.SUCCESS)
	testing.expect_value(t, captured_submit.count, u32(1))
	testing.expect_value(t, captured_submit.infos[0].commandBufferCount, u32(0))
	testing.expect_value(t, captured_submit.wait_sems[0], vulkan.Semaphore(15))

	// 6. Failure keeps transfer_acquire intact for retry.
	ctx.transfer_acquire = {semaphore = 16, value = 70}
	captured_submit = {ret_result = .ERROR_OUT_OF_HOST_MEMORY}
	testing.expect_value(t, queue_submit_batch(&ctx, fake_queue, orig[:], 0), vulkan.Result.ERROR_OUT_OF_HOST_MEMORY)
	testing.expect_value(t, ctx.transfer_acquire, Timeline_Point{semaphore = 16, value = 70})
}

@(private = "file")
Host_Reset_Counters :: struct {
	host_resets:      int,
	last_host_first:  u32,
	last_host_count:  u32,
	cmd_resets:       int,
	timestamps:       int,
	barriers:         int,
	dispatches:       int,
}

@(private = "file")
host_reset_counters: Host_Reset_Counters

@(test)
test_host_query_reset_and_dispatch_counter_cap :: proc(t: ^testing.T) {
	test_exclusive()
	saved_host_reset := vulkan.ResetQueryPool
	saved_cmd_reset := vulkan.CmdResetQueryPool
	saved_ts := vulkan.CmdWriteTimestamp
	saved_barrier := vulkan.CmdPipelineBarrier
	saved_dispatch := vulkan.CmdDispatch
	saved_create_pool := vulkan.CreateQueryPool
	saved_results := vulkan.GetQueryPoolResults
	defer {
		vulkan.ResetQueryPool = saved_host_reset
		vulkan.CmdResetQueryPool = saved_cmd_reset
		vulkan.CmdWriteTimestamp = saved_ts
		vulkan.CmdPipelineBarrier = saved_barrier
		vulkan.CmdDispatch = saved_dispatch
		vulkan.CreateQueryPool = saved_create_pool
		vulkan.GetQueryPoolResults = saved_results
	}

	vulkan.ResetQueryPool = proc "system" (_: vulkan.Device, _: vulkan.QueryPool, first: u32, count: u32) {
		host_reset_counters.host_resets += 1
		host_reset_counters.last_host_first = first
		host_reset_counters.last_host_count = count
	}
	vulkan.CmdResetQueryPool = proc "system" (_: vulkan.CommandBuffer, _: vulkan.QueryPool, _: u32, _: u32) {
		host_reset_counters.cmd_resets += 1
	}
	vulkan.CmdWriteTimestamp = proc "system" (_: vulkan.CommandBuffer, _: vulkan.PipelineStageFlags, _: vulkan.QueryPool, _: u32) {
		host_reset_counters.timestamps += 1
	}
	vulkan.CmdPipelineBarrier = proc "system" (_: vulkan.CommandBuffer, _, _: vulkan.PipelineStageFlags, _: vulkan.DependencyFlags,
		_: u32, _: [^]vulkan.MemoryBarrier, _: u32, _: [^]vulkan.BufferMemoryBarrier, _: u32, _: [^]vulkan.ImageMemoryBarrier) {
		host_reset_counters.barriers += 1
	}
	vulkan.CmdDispatch = proc "system" (_: vulkan.CommandBuffer, _, _, _: u32) {
		host_reset_counters.dispatches += 1
	}
	vulkan.CreateQueryPool = proc "system" (_: vulkan.Device, _: ^vulkan.QueryPoolCreateInfo, _: ^vulkan.AllocationCallbacks, pool: ^vulkan.QueryPool) -> vulkan.Result {
		pool^ = 99
		return .SUCCESS
	}
	vulkan.GetQueryPoolResults = proc "system" (_: vulkan.Device, _: vulkan.QueryPool, _: u32, count: u32, _: int, data: rawptr, _: vulkan.DeviceSize, _: vulkan.QueryResultFlags) -> vulkan.Result {
		values := ([^]u64)(data)
		for i in 0 ..< count {
			values[i] = u64(100 + i)
		}
		return .SUCCESS
	}

	// Host query reset enabled: create resets once, record emits no CmdResetQueryPool,
	// retire resets the dirty prefix, next begin needs zero resets.
	histogram: Latency_Histogram
	dispatches_hist: Latency_Histogram
	metrics := Metrics{submissions = &histogram, dispatches = &dispatches_hist}
	defer delete(metrics.slots)
	defer delete(metrics.scratch)
	ctx := Compute_Context{
		metrics = &metrics,
		compute_timestamp_bits = 64,
		timestamp_period_ns = 1,
		caps = {timestamp_supported = true, host_query_reset = true},
	}
	fake_buf := cast(vulkan.CommandBuffer)&host_reset_counters
	host_reset_counters = {}
	metrics_cmd_begin(&ctx, fake_buf)
	testing.expect_value(t, host_reset_counters.host_resets, 1)
	testing.expect_value(t, host_reset_counters.last_host_count, u32(METRICS_QUERY_COUNT))
	testing.expect_value(t, host_reset_counters.cmd_resets, 0)
	cmd := Command{ctx = &ctx, buffer = fake_buf, active = true}
	cmd_dispatch(&cmd, 1)
	testing.expect_value(t, host_reset_counters.cmd_resets, 0)
	testing.expect_value(t, host_reset_counters.timestamps, 3)
	metrics_cmd_end(&ctx, fake_buf)
	metrics_cmd_retire(&ctx, fake_buf)
	testing.expect_value(t, host_reset_counters.host_resets, 2)
	testing.expect_value(t, host_reset_counters.last_host_first, u32(0))
	testing.expect_value(t, host_reset_counters.last_host_count, u32(4))

	// Re-beginning the retired slot requires neither host nor command-buffer reset.
	host_reset_counters = {}
	metrics_cmd_begin(&ctx, fake_buf)
	testing.expect_value(t, host_reset_counters.host_resets, 0)
	testing.expect_value(t, host_reset_counters.cmd_resets, 0)
	// Discard preserves queries_dirty, so the next begin resets on the host.
	metrics_cmd_discard(&ctx, fake_buf)
	metrics_cmd_begin(&ctx, fake_buf)
	testing.expect_value(t, host_reset_counters.host_resets, 1)
	testing.expect_value(t, host_reset_counters.last_host_count, u32(2))
	metrics_cmd_discard(&ctx, fake_buf)

	// P1 dispatch counter drift: at slot.dispatches == 8191 (index 16384 >= 16384),
	// neither timestamp nor dispatch counter may advance.
	slot := &metrics.slots[0]
	slot.buffer = fake_buf
	slot.dispatches = (METRICS_QUERY_COUNT - 2) / 2
	host_reset_counters = {}
	cmd_dispatch(&cmd, 1)
	testing.expect_value(t, host_reset_counters.timestamps, 0)
	testing.expect_value(t, host_reset_counters.barriers, 0)
	testing.expect_value(t, host_reset_counters.dispatches, 1)
	testing.expect_value(t, slot.dispatches, u32((METRICS_QUERY_COUNT - 2) / 2))

	// Submission_Sample with host_query_reset skips CmdResetQueryPool when already reset.
	host_reset_counters = {}
	queries, q_err := create_timestamp_queries(&ctx, 2)
	testing.expect_value(t, q_err, Vk_Error.None)
	testing.expect(t, queries.host_reset)
	testing.expect_value(t, host_reset_counters.host_resets, 1)
	sample := Submission_Sample{queries = queries}
	cmd_begin_submission_sample(&cmd, &sample)
	testing.expect_value(t, host_reset_counters.cmd_resets, 0)
	testing.expect(t, !sample.queries.host_reset)
	cmd_end_submission_sample(&cmd, &sample)
	collect_submission_sample(&ctx, &sample, ctx.compute_timestamp_bits)
	testing.expect_value(t, host_reset_counters.host_resets, 2)
	testing.expect(t, sample.queries.host_reset)

	// Fallback when host_query_reset == false emits CmdResetQueryPool.
	ctx.caps.host_query_reset = false
	host_reset_counters = {}
	sample.queries.host_reset = false
	cmd_begin_submission_sample(&cmd, &sample)
	testing.expect_value(t, host_reset_counters.host_resets, 0)
	testing.expect_value(t, host_reset_counters.cmd_resets, 1)
}
