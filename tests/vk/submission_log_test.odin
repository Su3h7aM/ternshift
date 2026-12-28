package vk

import "core:testing"
import "vendor:vulkan"

// Fake_Gpu runs a submission at once and writes its two timestamps. The buffer
// and its query pool have the same number.
@(private = "file")
Fake_Gpu :: struct {
	pools:    int,
	recorded: [4]vulkan.QueryPool,
	ticks:    [4][2]u64,
	written:  [4]bool,
	// Writes to a query that was not reset.
	stale:    int,
	now:      u64,
	cost:     u64,
}

@(private = "file")
gpu: Fake_Gpu

// The log keeps the longest submission of all contexts that share a queue. A
// cached buffer that is submitted again gives a new duration each time.
@(test)
submission_log_keeps_longest_of_cached_submissions :: proc(t: ^testing.T) {
	test_exclusive()
	create, destroy, reset := vulkan.CreateQueryPool, vulkan.DestroyQueryPool, vulkan.ResetQueryPool
	results, write, submit := vulkan.GetQueryPoolResults, vulkan.CmdWriteTimestamp, vulkan.QueueSubmit
	defer vulkan.CreateQueryPool, vulkan.DestroyQueryPool, vulkan.ResetQueryPool = create, destroy, reset
	defer vulkan.GetQueryPoolResults, vulkan.CmdWriteTimestamp, vulkan.QueueSubmit = results, write, submit
	gpu = {}
	vulkan.CreateQueryPool = proc "system" (_: vulkan.Device, _: ^vulkan.QueryPoolCreateInfo, _: ^vulkan.AllocationCallbacks, pool: ^vulkan.QueryPool) -> vulkan.Result {
		gpu.pools += 1
		pool^ = vulkan.QueryPool(gpu.pools)
		return .SUCCESS
	}
	vulkan.DestroyQueryPool = proc "system" (_: vulkan.Device, _: vulkan.QueryPool, _: ^vulkan.AllocationCallbacks) {
		gpu.pools -= 1
	}
	vulkan.ResetQueryPool = proc "system" (_: vulkan.Device, pool: vulkan.QueryPool, _: u32, _: u32) {
		gpu.written[int(pool)] = false
	}
	vulkan.CmdWriteTimestamp = proc "system" (buffer: vulkan.CommandBuffer, _: vulkan.PipelineStageFlags, pool: vulkan.QueryPool, _: u32) {
		gpu.recorded[int(uintptr(buffer))] = pool
	}
	vulkan.GetQueryPoolResults = proc "system" (_: vulkan.Device, pool: vulkan.QueryPool, first: u32, _: u32, _: int, data: rawptr, _: vulkan.DeviceSize, _: vulkan.QueryResultFlags) -> vulkan.Result {
		if !gpu.written[int(pool)] {
			return .NOT_READY
		}
		(^u64)(data)^ = gpu.ticks[int(pool)][min(first, 1)]
		return .SUCCESS
	}
	vulkan.QueueSubmit = proc "system" (_: vulkan.Queue, count: u32, infos: [^]vulkan.SubmitInfo, _: vulkan.Fence) -> vulkan.Result {
		for info in infos[:count] {
			for buffer in info.pCommandBuffers[:info.commandBufferCount] {
				start := gpu.now
				gpu.now += gpu.cost
				pool := int(gpu.recorded[int(uintptr(buffer))])
				if pool == 0 {
					continue
				}
				gpu.stale += int(gpu.written[pool])
				gpu.written[pool] = true
				gpu.ticks[pool] = {start, gpu.now}
			}
		}
		return .SUCCESS
	}

	owner := Compute_Context{
		device = vulkan.Device(rawptr(uintptr(1))),
		compute_timestamp_bits = 64, timestamp_period_ns = 1,
		caps = {timestamp_supported = true, host_query_reset = true},
	}
	defer submission_log_destroy(&owner)
	borrowed := owner
	borrowed.submission_owner = &owner
	run :: proc(ctx: ^Compute_Context, buffers: []vulkan.CommandBuffer, cost: u64) {
		gpu.cost = cost
		info := vulkan.SubmitInfo{commandBufferCount = u32(len(buffers)), pCommandBuffers = raw_data(buffers)}
		queue_submit(ctx, nil, &info, 0)
	}
	buffers: [3]vulkan.CommandBuffer
	for &buffer, index in buffers {
		buffer = vulkan.CommandBuffer(rawptr(uintptr(index + 1)))
	}
	for ctx, index in ([2]^Compute_Context{&owner, &borrowed}) {
		submission_sample_begin(ctx, buffers[index], .Split, 6 + index)
		submission_sample_end(ctx, buffers[index])
	}

	run(&owner, buffers[:1], 20)
	for cost in ([3]u64{10, 30, 25}) {
		run(&borrowed, buffers[1:2], cost)
	}
	report := submission_report(&borrowed)
	testing.expect_value(t, report, Submission_Report{longest = {30, "split", .Split, 7}, samples = 4})

	// One batch is one job: its duration is that of all its buffers. The third
	// buffer has no timestamps.
	run(&owner, buffers[:2], 16)
	run(&owner, buffers[2:], 90)
	report = submission_report(&owner)
	testing.expect_value(t, report, Submission_Report{longest = {32, "split", .Split, 7}, samples = 6, unsampled = 1})
	testing.expect_value(t, gpu.stale, 0)
}
