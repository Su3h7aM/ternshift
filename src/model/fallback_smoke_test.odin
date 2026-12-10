package model

import "core:mem"
import "core:slice"
import "core:testing"
import vk "../vk"

@(test)
test_qwen4_gpu_forced_ring_fallback_smoke :: proc(t: ^testing.T) {
	for mode in 0 ..< 3 {
		fixture: Qwen4_Vk_Hybrid_Fixture
		if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fixture)) {
			return
		}
		executor: Qwen4_Vk_Hybrid_Executor
		if !qwen4_vk_hybrid_test_init(t, &executor, &fixture, {vram_total_bytes = 1 << 30, slab_limit = 4}) {
			qwen4_vk_hybrid_fixture_destroy(&fixture)
			return
		}
		if mode != 2 {
			testing.expect_value(t, vk.transfer_ring_destroy(&executor.ctx, &executor.promotion_ring), vk.Vk_Error.None)
		} else if !testing.expect(t, executor.promotion_ring.timeline != 0, "normal ring must be available") {
			qwen4_vk_hybrid_destroy(&executor)
			qwen4_vk_hybrid_fixture_destroy(&fixture)
			return
		}
		fixture.weights.cfg.expert_used_count = 1
		executor.decode_max_promotions_per_token = 1
		executor.residency.max_promotions_per_step = 1
		slab := -1
		if mode == 1 {
			old_slabs: [8]i32
			for &value in old_slabs {
				value = -1
			}
			readback := [6]u32{0, 0, 0, 0, 0, 2}
			layers: [1]Qwen4_Vk_Verify_Layer
			batch: Qwen4_Vk_Hybrid_Batch
			batch.verify_graph = {
				tokens = 1,
				layers = layers[:],
				readback_stride = 6,
				readback = {mapped = raw_data(readback[:])},
				residency = {mapped = raw_data(old_slabs[:])},
				account_epoch = 1,
			}
			saved_batch := executor.batch
			executor.batch = &batch
			err := qwen4_vk_verify_graph_commit_residency(&executor, 1, 1)
			executor.batch = saved_batch
			testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None)
			slab = residency_slab_for(&executor.residency, 0, 2)
		} else {
			readback := [5]u32{1, 0, 0, 0, 2}
			layers: [1]Qwen4_Vk_Decode_Layer
			saved_graph := executor.decode_graph
			executor.decode_graph = {layers = layers[:], route_readback = {mapped = raw_data(readback[:])}}
			promotions: [QWEN4_VK_HYBRID_MAX_ASYNC_PROMOTIONS_PER_TOKEN]int
			count := qwen4_vk_decode_graph_account_residency(&executor, promotions[:])
			executor.decode_graph = saved_graph
			if testing.expect_value(t, count, 1) {
				slab = promotions[0]
				testing.expect_value(t, qwen4_vk_hybrid_queue_promotion(&executor, slab), Qwen4_Vk_Hybrid_Error.None)
				testing.expect_value(t, qwen4_vk_hybrid_drain_promotions(&executor), Qwen4_Vk_Hybrid_Error.None)
			}
		}
		if testing.expectf(t, slab >= 0, "mode %d must publish the promoted slab", mode) {
			testing.expect_value(t, residency_slab_for(&executor.residency, 0, 2), slab)
			testing.expect_value(t, executor.counters.uploads, u64(1))
			readback, err := vk.create_buffer(&executor.ctx, executor.slab_stride, .Readback)
			if testing.expect_value(t, err, vk.Vk_Error.None) {
				data := executor.slabs[slab]
				copy_err := vk.copy_buffer(
					&executor.ctx, &readback, &executor.slab_pool[data.chunk],
					executor.slab_stride, 0, data.offset,
				)
				testing.expect_value(t, copy_err, vk.Vk_Error.None)
				expected := make([]u8, int(executor.slab_stride))
				testing.expect_value(t, qwen4_vk_hybrid_stage_expert(&executor, 0, 2, raw_data(expected)), Qwen4_Vk_Hybrid_Error.None)
				actual := slice.from_ptr((^u8)(readback.mapped), len(expected))
				testing.expect_value(t, mem.compare(actual, expected), 0)
				delete(expected)
				vk.destroy_buffer(&executor.ctx, &readback)
			}
		}
		testing.expect_value(t, qwen4_vk_hybrid_destroy(&executor), Qwen4_Vk_Hybrid_Error.None)
		qwen4_vk_hybrid_fixture_destroy(&fixture)
	}
}
