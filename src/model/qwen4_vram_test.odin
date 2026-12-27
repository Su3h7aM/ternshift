package model

import "core:fmt"
import "core:slice"
import "core:testing"
import "core:time"
import vk "../vk"

@(test)
test_qwen4_vram_slab_target :: proc(t: ^testing.T) {
	// Ten units of card, one kept free, two used by others, one by our own
	// fixed buffers, one still to be allocated: five are left for slabs.
	testing.expect_value(t, qwen4_vram_slab_target(10, 1, 3, 0, 1), u64(5))
	// The pool's own memory is not somebody else's.
	testing.expect_value(t, qwen4_vram_slab_target(10, 1, 7, 4, 1), u64(5))
	// Another program takes three: the pool has to give memory back.
	testing.expect_value(t, qwen4_vram_slab_target(10, 1, 10, 4, 1), u64(2))
	testing.expect_value(t, qwen4_vram_slab_target(10, 1, 10, 0, 5), u64(0))
}

// The pool loses most of its memory in the middle of a generation and gets it
// back later. The output must not change, and the experts kept must be the ones
// worth the most.
@(test)
test_qwen4_vram_pool_follows_budget :: proc(t: ^testing.T) {
	TOKENS :: 18
	expected: [TOKENS][]f32
	defer for row in expected {
		delete(row)
	}
	for resize in ([2]bool{false, true}) {
		fx: Qwen4_Vk_Hybrid_Fixture
		if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
			return
		}
		defer qwen4_vk_hybrid_fixture_destroy(&fx)
		executor: Qwen4_Vk_Hybrid_Executor
		if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {
			vram_total_bytes = 1 << 30, dynamic_vram = resize, vram_block_bytes = 64 << 10,
		}) {
			return
		}
		defer qwen4_vk_hybrid_destroy(&executor)
		manager := &executor.residency
		if resize && len(executor.sparse_slabs) == 0 {
			fmt.println("skipping: this device cannot follow free VRAM")
			return
		}
		full := executor.plan_budget_bytes
		handle := executor.slab_pool[0].handle
		for index in 0 ..< TOKENS {
			// The real card's use is not part of this test.
			executor.vram_follow.checked = time.tick_now()
			if resize && (index == 6 || index == 12) {
				testing.expect_value(t, qwen4_vk_hybrid_wait_pending(&executor), Qwen4_Vk_Hybrid_Error.None)
				testing.expect_value(t, qwen4_vk_hybrid_drain_promotions(&executor), Qwen4_Vk_Hybrid_Error.None)
				ledger := vk.vram_usage().vram_allocated_bytes
				backed := qwen4_vram_backed_bytes(&executor)
				budget := index == 6 ? qwen4_vram_reserved_bytes(manager)+3*executor.slab_stride : full
				executor.plan_budget_bytes = budget
				testing.expect_value(t, qwen4_vram_fit(&executor), Qwen4_Vk_Hybrid_Error.None)
				now := qwen4_vram_backed_bytes(&executor)
				testing.expect_value(t, vk.vram_usage().vram_allocated_bytes, ledger-backed+now)
				online := len(manager.slabs)-manager.offline_slabs
				if index == 6 {
					testing.expect(t, now <= 3*executor.slab_stride && online >= 1 && online <= 3)
				} else {
					testing.expect_value(t, manager.offline_slabs, 0)
				}
				executor.counters.gpu_experts = 0
			}
			logits, err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, i32(index%5+1), index)
			if !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
				return
			}
			for slab, at in manager.slabs {
				testing.expect(t, !slab.occupant || !residency_slab_offline(manager, at), "an expert sits on a slab without memory")
			}
			if !resize {
				expected[index] = slice.clone(logits)
				continue
			}
			scale, worst: f32
			for value, at in logits {
				scale = max(scale, abs(expected[index][at]))
				worst = max(worst, abs(value-expected[index][at]))
			}
			testing.expectf(t, worst <= 1e-2*scale, "token %d differs by %v of %v", index, worst, scale)
		}
		if resize {
			testing.expect_value(t, executor.slab_pool[0].handle, handle)
			testing.expect(t, executor.counters.gpu_experts > 0)
		}
	}
}

@(test)
test_qwen4_vram_detach_keeps_hot_experts :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {
		vram_total_bytes = 1 << 30, dynamic_vram = true, vram_block_bytes = 64 << 10,
	}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if len(executor.sparse_slabs) == 0 {
		fmt.println("skipping: this device cannot follow free VRAM")
		return
	}
	manager := &executor.residency
	for expert in 0 ..< manager.expert_count {
		residency_place_expert(manager, expert, 0, expert)
		// The last ones placed are the hottest, unlike a cut from the tail.
		manager.access[expert].hits = u32(1+100*expert)
	}
	executor.plan_budget_bytes = qwen4_vram_reserved_bytes(manager)+2*executor.slab_stride
	testing.expect_value(t, qwen4_vram_fit(&executor), Qwen4_Vk_Hybrid_Error.None)
	testing.expect(t, residency_slab_for(manager, 0, manager.expert_count-1) >= 0, "the hottest expert was evicted")
	testing.expect_value(t, residency_slab_for(manager, 0, 0), -1)
}

@(test)
test_qwen4_vram_reserve_reacts_to_new_evictions_only :: proc(t: ^testing.T) {
	BLOCK :: vk.SPARSE_BLOCK_BYTES
	follow := Qwen4_Vram_Follow{total_bytes = 256*BLOCK, reserve_bytes = 40*BLOCK, floor_bytes = 39*BLOCK}
	qwen4_vram_adapt_reserve(&follow, 4096, 0)
	testing.expect_value(t, follow.reserve_bytes, u64(41*BLOCK))
	// The same few KiB stay evicted while the engine is idle.
	for _ in 0 ..< 10 {
		qwen4_vram_adapt_reserve(&follow, 4096, time.Second)
	}
	testing.expect_value(t, follow.reserve_bytes, u64(41*BLOCK))
	for _ in 0 ..< 10 {
		qwen4_vram_adapt_reserve(&follow, 4096, 2*QWEN4_VRAM_CALM_INTERVAL)
	}
	testing.expect_value(t, follow.reserve_bytes, u64(39*BLOCK))
	qwen4_vram_adapt_reserve(&follow, 3*BLOCK, 0)
	testing.expect(t, follow.reserve_bytes > 41*BLOCK)
}
