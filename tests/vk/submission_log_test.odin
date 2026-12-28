package vk

import "core:testing"
import "vendor:vulkan"

// Fake_Gpu runs a submission at once and writes its two timestamps. The buffer
// and its query pool have the same number.
@(private = "file")
Fake_Gpu :: struct {
	pools:    int,
	recorded: [8]vulkan.QueryPool,
	// The query of the last timestamp of a buffer.
	last:     [8]u32,
	ticks:    [8][2]u64,
	written:  [8]bool,
	lost:     bool,
	reads, resets, submits: int,
	// Writes to a query that was not reset.
	stale:    int,
	now:      u64,
	cost:     u64,
}

@(private = "file")
gpu: Fake_Gpu

@(private = "file")
Saved_Gpu :: struct {
	create:  vulkan.ProcCreateQueryPool,
	destroy: vulkan.ProcDestroyQueryPool,
	reset:   vulkan.ProcResetQueryPool,
	results: vulkan.ProcGetQueryPoolResults,
	write:   vulkan.ProcCmdWriteTimestamp,
	submit:  vulkan.ProcQueueSubmit,
}

@(private = "file")
stub_gpu :: proc() -> Saved_Gpu {
	saved := Saved_Gpu{
		vulkan.CreateQueryPool, vulkan.DestroyQueryPool, vulkan.ResetQueryPool,
		vulkan.GetQueryPoolResults, vulkan.CmdWriteTimestamp, vulkan.QueueSubmit,
	}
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
		gpu.resets += 1
		gpu.written[int(pool)] = false
	}
	vulkan.CmdWriteTimestamp = proc "system" (buffer: vulkan.CommandBuffer, _: vulkan.PipelineStageFlags, pool: vulkan.QueryPool, query: u32) {
		gpu.recorded[int(uintptr(buffer))] = pool
		gpu.last[int(uintptr(buffer))] = query
	}
	vulkan.GetQueryPoolResults = proc "system" (_: vulkan.Device, pool: vulkan.QueryPool, first: u32, count: u32, _: int, data: rawptr, _: vulkan.DeviceSize, _: vulkan.QueryResultFlags) -> vulkan.Result {
		gpu.reads += 1
		if gpu.lost {
			return .ERROR_DEVICE_LOST
		}
		if !gpu.written[int(pool)] {
			return .NOT_READY
		}
		for i in 0 ..< count {
			([^]u64)(data)[i] = gpu.ticks[int(pool)][min(first+i, 1)]
		}
		return .SUCCESS
	}
	vulkan.QueueSubmit = proc "system" (_: vulkan.Queue, count: u32, infos: [^]vulkan.SubmitInfo, _: vulkan.Fence) -> vulkan.Result {
		gpu.submits += 1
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
	return saved
}

@(private = "file")
restore_gpu :: proc(saved: Saved_Gpu) {
	vulkan.CreateQueryPool, vulkan.DestroyQueryPool, vulkan.ResetQueryPool = saved.create, saved.destroy, saved.reset
	vulkan.GetQueryPoolResults, vulkan.CmdWriteTimestamp, vulkan.QueueSubmit = saved.results, saved.write, saved.submit
}

@(private = "file")
fake_context :: proc() -> Compute_Context {
	return {
		device = vulkan.Device(rawptr(uintptr(1))),
		compute_timestamp_bits = 64, transfer_timestamp_bits = 64, timestamp_period_ns = 1,
		caps = {timestamp_supported = true, host_query_reset = true},
		submission_log = {timed = true},
	}
}

@(private = "file")
fake_buffers :: proc() -> (buffers: [3]vulkan.CommandBuffer) {
	for &buffer, index in buffers {
		buffer = vulkan.CommandBuffer(rawptr(uintptr(index + 1)))
	}
	return
}

@(private = "file")
fake_record :: proc(ctx: ^Compute_Context, buffer: vulkan.CommandBuffer, layer: int, transfer := false) {
	submission_sample_begin(ctx, buffer, .Split, layer, transfer = transfer)
	submission_sample_end(ctx, buffer)
}

@(private = "file")
fake_run :: proc(ctx: ^Compute_Context, buffers: []vulkan.CommandBuffer, cost: u64) -> vulkan.Result {
	gpu.cost = cost
	info := vulkan.SubmitInfo{commandBufferCount = u32(len(buffers)), pCommandBuffers = raw_data(buffers)}
	return queue_submit(ctx, nil, &info, 0)
}

// The log keeps the longest submission of all contexts that share a queue. A
// cached buffer that is submitted again gives a new duration each time.
@(test)
submission_log_keeps_longest_of_cached_submissions :: proc(t: ^testing.T) {
	test_exclusive()
	saved := stub_gpu()
	defer restore_gpu(saved)
	owner := fake_context()
	defer submission_log_destroy(&owner)
	borrowed := owner
	borrowed.submission_owner = &owner
	buffers := fake_buffers()
	for ctx, index in ([2]^Compute_Context{&owner, &borrowed}) {
		fake_record(ctx, buffers[index], 6 + index)
	}

	fake_run(&owner, buffers[:1], 20)
	for cost in ([3]u64{10, 30, 25}) {
		fake_run(&borrowed, buffers[1:2], cost)
	}
	report := submission_report(&borrowed)
	testing.expect_value(t, report, Submission_Report{longest = {30, "split", .Split, 7}, samples = 4})

	// One batch is one job: its duration is that of all its buffers. The third
	// buffer has no timestamps.
	fake_run(&owner, buffers[:2], 16)
	fake_run(&owner, buffers[2:], 90)
	report = submission_report(&owner)
	testing.expect_value(t, report, Submission_Report{longest = {32, "split", .Split, 7}, samples = 6, unsampled = 1})
	testing.expect_value(t, gpu.stale, 0)
}

// A batch keeps its start after the caller releases its first buffer, or submits
// that buffer again, before the other buffers are settled.
@(test)
submission_batch_keeps_its_start_after_the_first_buffer :: proc(t: ^testing.T) {
	test_exclusive()
	saved := stub_gpu()
	defer restore_gpu(saved)
	for release in ([2]bool{true, false}) {
		gpu = {now = 5}
		owner := fake_context()
		defer submission_log_destroy(&owner)
		buffers := fake_buffers()
		fake_record(&owner, buffers[0], 0)
		fake_record(&owner, buffers[1], 1)
		fake_run(&owner, buffers[:2], 60_000_000)
		if release {
			submission_sample_release(&owner, buffers[0])
		} else {
			fake_run(&owner, buffers[:1], 1)
		}
		submission_sample_retire(&owner, buffers[1])
		report := submission_report(&owner)
		testing.expect_value(t, report.longest, Submission_Peak{120_000_000, "split", .Split, 1})
		testing.expect_value(t, report.unsampled, u64(0))
		testing.expect_value(t, len(owner.submission_log.open), 0)
	}
}

// The compute queue uses one read for a sample. A transfer queue needs 32 bytes
// between the results. Two zeros are not a sample.
@(test)
submission_samples_fit_their_queue :: proc(t: ^testing.T) {
	test_exclusive()
	saved := stub_gpu()
	defer restore_gpu(saved)
	owner := fake_context()
	defer submission_log_destroy(&owner)
	buffers := fake_buffers()
	fake_run(&owner, buffers[2:], 7)
	// A transfer buffer gets the queries that a compute buffer gave back.
	for transfer, index in ([2]bool{false, true}) {
		fake_record(&owner, buffers[index], index, transfer)
		fake_run(&owner, buffers[index:][:1], 10)
		gpu.reads = 0
		submission_sample_release(&owner, buffers[index])
		testing.expect_value(t, gpu.last[index+1], transfer ? 4 : 1)
		testing.expect_value(t, gpu.reads, transfer ? 2 : 1)
	}
	testing.expect_value(t, gpu.pools, 1)
	testing.expect_value(t, submission_report(&owner).samples, u64(2))

	gpu.now = 0
	fake_record(&owner, buffers[0], 0)
	fake_run(&owner, buffers[:1], 0)
	report := submission_report(&owner)
	testing.expect_value(t, report.samples, u64(2))
	testing.expect_value(t, report.unsampled, u64(2))
}

// A timestamp read can be the first call that sees a lost device. No reset and no
// submission follows it, on any context of the queue.
@(test)
device_loss_in_a_timestamp_read_stops_all_work :: proc(t: ^testing.T) {
	test_exclusive()
	saved := stub_gpu()
	defer restore_gpu(saved)
	Reader :: enum {Next_Submission, Budget, Recording, Timestamp}
	for reader in Reader {
		gpu = {}
		owner := fake_context()
		defer submission_log_destroy(&owner)
		borrowed := owner
		borrowed.submission_owner = &owner
		buffers := fake_buffers()
		budget: Submission_Sample
		budget.queries, _ = create_timestamp_queries(&owner, 2)
		defer destroy_timestamp_queries(&owner, &budget.queries)

		// A result that is not ready is not a loss.
		collect_submission_sample(&borrowed, &budget, 64)
		testing.expect_value(t, submission_status(&owner), Vk_Error.None)

		fake_record(&borrowed, buffers[0], 0)
		testing.expect_value(t, fake_run(&borrowed, buffers[:1], 10), vulkan.Result.SUCCESS)
		gpu.lost = true
		resets, last := gpu.resets, gpu.last
		switch reader {
		case .Next_Submission:
		case .Budget:
			collect_submission_sample(&borrowed, &budget, 64)
		case .Recording:
			fake_record(&borrowed, buffers[0], 0, true)
		case .Timestamp:
			_, err := read_timestamp(&borrowed, budget.queries, 0)
			testing.expect_value(t, err, Vk_Error.Device_Lost)
		}
		testing.expect_value(t, fake_run(&borrowed, buffers[:1], 10), vulkan.Result.ERROR_DEVICE_LOST)
		testing.expect_value(t, submission_status(&owner), Vk_Error.Device_Lost)
		reads := gpu.reads
		testing.expect_value(t, fake_run(&owner, buffers[1:2], 10), vulkan.Result.ERROR_DEVICE_LOST)
		submission_sample_release(&owner, buffers[0])
		testing.expect_value(t, submission_report(&owner).unsampled, u64(1))
		testing.expect_value(t, gpu.reads, reads)
		testing.expect_value(t, gpu.resets, resets)
		testing.expect_value(t, gpu.last, last)
		testing.expect_value(t, gpu.submits, 1)
	}
}
