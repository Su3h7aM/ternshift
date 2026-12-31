package model

import "core:fmt"
import "core:slice"
import "core:testing"
import "core:time"
import "../quant"
import vk "../vk"

// The pool loses most of its memory in the middle of a generation and gets it
// back later, and the KV cache grows in place. The output must not change, and the
// experts kept must be the ones worth the most. The raw indexer keys, in system
// memory for the second run only, must give the same pool keys after growth and
// after a rewind into the middle of a pool. A new sequence starts from an
// empty cache of the first size.
@(test)
test_qwen4_vram_pool_follows_budget :: proc(t: ^testing.T) {
	TOKENS :: 18
	FIRST_ROWS :: 8
	expect_close :: proc(t: ^testing.T, logits, expected: []f32, token: int) {
		scale, worst: f32
		for value, at in logits {
			scale = max(scale, abs(expected[at]))
			worst = max(worst, abs(value-expected[at]))
		}
		testing.expectf(t, worst <= 1e-2*scale, "token %d differs by %v of %v", token, worst, scale)
	}
	POOL_VALUES :: 4*QWEN4_VK_HYBRID_BATCH_SHAPE.indexer_key
	expected_pools: [POOL_VALUES]f32
	expected: [TOKENS][]f32
	defer for row in expected {
		delete(row)
	}
	for resize in ([2]bool{false, true}) {
		fx: Qwen4_Vk_Hybrid_Fixture
		shape := QWEN4_VK_HYBRID_BATCH_SHAPE
		shape.seq = 8192
		if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx, shape)) {
			return
		}
		defer qwen4_vk_hybrid_fixture_destroy(&fx)
		executor: Qwen4_Vk_Hybrid_Executor
		if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {
			vram_total_bytes = 1 << 30, dynamic_vram = resize, vram_block_bytes = 64 << 10,
			max_seq = shape.seq, kv_initial_rows = FIRST_ROWS,
		}) {
			return
		}
		defer qwen4_vk_hybrid_destroy(&executor)
		if !resize {
			executor.kv_kinds = {}
		}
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
				// Other tests allocate at the same time, so vk.vram_usage() is not stable here.
				held := executor.ctx.vram_allocated_bytes
				backed := qwen4_vram_backed_bytes(&executor)
				budget := index == 6 ? qwen4_vram_reserved_bytes(manager)+3*executor.slab_stride : full
				executor.plan_budget_bytes = budget
				testing.expect_value(t, qwen4_vram_fit(&executor), Qwen4_Vk_Hybrid_Error.None)
				now := qwen4_vram_backed_bytes(&executor)
				testing.expect_value(t, executor.ctx.vram_allocated_bytes, held-backed+now)
				online := len(manager.slabs)-manager.offline_slabs
				if index == 6 {
					testing.expect(t, now <= 3*executor.slab_stride && online >= 1 && online <= 3)
				} else {
					testing.expect_value(t, manager.offline_slabs, 0)
				}
				executor.counters.gpu_experts = 0
			}
			logits, err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, i32(index%5+1), index < 16 ? index : index-2)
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
			expect_close(t, logits, expected[index], index)
		}
		packed: [POOL_VALUES]f16
		pools: [POOL_VALUES]f32
		testing.expect_value(t, vk.download_bytes(&executor.ctx, &executor.trunk_bind.idx_pool, slice.to_bytes(packed[:])), vk.Vk_Error.None)
		for value, at in packed {
			pools[at] = f32(value)
		}
		if resize {
			expect_close(t, pools[:], expected_pools[:], TOKENS)
		} else {
			expected_pools = pools
		}
		if resize {
			testing.expect_value(t, executor.slab_pool[0].handle, handle)
			testing.expect(t, executor.trunk_bind.paged && len(executor.trunk_bind.pages) == 2 && executor.trunk_bind.pages[1].memory[0].size > 0)
			if executor.kv_kinds[.Index_Raw] == .Device_GTT {
				raw := executor.trunk_bind.pages[1].memory[1]
				testing.expect(t, raw.size > 0 && raw.vram_bytes == 0)
				planned := qwen4_kv_plan_bytes(&executor, 4096)
				kinds := executor.kv_kinds
				executor.kv_kinds = {}
				testing.expect_value(t, qwen4_kv_plan_bytes(&executor, 4096)-planned, u64(4096*shape.indexer_key*size_of(f16)))
				executor.kv_kinds = kinds
			}
			held := executor.ctx.vram_allocated_bytes
			grown := executor.trunk_bind.pages[1].memory[0].size
			backed := qwen4_vram_backed_bytes(&executor)
			qwen4_state_reset(&fx.state)
			executor.vram_follow.checked = time.tick_now()
			logits, err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, 1, 0)
			testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None)
			testing.expect_value(t, executor.trunk_bind.max_seq, FIRST_ROWS)
			testing.expect(t, executor.ctx.vram_allocated_bytes+grown <= held+qwen4_vram_backed_bytes(&executor)-backed, "the memory of the long sequence is still held")
			expect_close(t, logits, expected[0], 0)
			testing.expect(t, executor.counters.gpu_experts > 0)
		}
	}
}

// K and V in system memory must give the results of K and V in VRAM: in prefill
// from the staging buffer and in place, after two growths, after a rewind, in
// decode and in a verify round. The small workspace of decode has no staging
// buffer, and the plan counts it only while the large one exists.
@(test)
test_qwen4_kv_ram_matches_vram :: proc(t: ^testing.T) {
	shape := QWEN4_VK_HYBRID_BATCH_SHAPE
	shape.seq = 8192
	shape.heads, shape.v_heads, shape.indexer_heads = 8, 16, 16
	prompt: [3000]i32
	for &token, at in prompt {
		token = i32((at*7 + 3) % shape.vocab)
	}
	// Tokens and first position of each batch. The third grows the caches past
	// 4096 positions and the last one rewinds.
	batches := [?][2]int{{3000, 0}, {100, 3000}, {1010, 3100}, {513, 3590}}
	verify := [4]i32{5, 11, 17, 23}
	for dtype in ([2]quant.KV_Cache_Type{.F16, .Q8_0}) {
		expected: [dynamic]f32
		defer delete(expected)
		for kv_ram in ([2]bool{false, true}) {
			fx: Qwen4_Vk_Hybrid_Fixture
			if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx, shape)) {
				return
			}
			defer qwen4_vk_hybrid_fixture_destroy(&fx)
			executor: Qwen4_Vk_Hybrid_Executor
			if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {
				vram_total_bytes = 6 << 30, dynamic_vram = true, vram_block_bytes = 64 << 10, max_seq = shape.seq,
				kv_initial_rows = 1024, cache_type_k = dtype, cache_type_v = dtype, kv_ram = kv_ram,
			}) {
				return
			}
			defer qwen4_vk_hybrid_destroy(&executor)
			if len(executor.sparse_slabs) == 0 || (kv_ram && !qwen4_vk_hybrid_kv_in_ram(&executor)) {
				fmt.println("skipping: this device cannot follow free VRAM or keep the KV cache in system memory")
				return
			}
			qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
			got: [dynamic]f32
			defer delete(got)
			for batch in batches {
				executor.vram_follow.checked = time.tick_now()
				count, first := batch[0], batch[1]
				logits, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:count], first)
				if !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
					return
				}
				append(&got, ..logits)
				large := count > QWEN4_VK_HYBRID_BATCH_TIGHT_TOKENS
				testing.expect_value(t, executor.batch.kv_stage_b.handle != 0, kv_ram && large)
				if kv_ram && large {
					staged, cached: [4096]u8
					testing.expect_value(t, vk.download_bytes(&executor.ctx, &executor.batch.kv_stage_b, staged[:]), vk.Vk_Error.None)
					testing.expect_value(t, vk.download_bytes(&executor.ctx, &executor.trunk_bind.k_cache, cached[:]), vk.Vk_Error.None)
					testing.expect(t, staged == cached && staged != {}, "the staging buffer was not used")
				}
				_, state_bytes := qwen4_vk_hybrid_state_sizes(&fx.weights, executor.trunk_bind.max_seq, executor.alignment, dtype, dtype, executor.kv_kinds)
				testing.expect(t, executor.residency.kv_ssm_bytes >= state_bytes+executor.batch.kv_stage_b.size)
			}
			testing.expect_value(t, len(executor.trunk_bind.pages), 3)
			testing.expect_value(t, executor.trunk_bind.k_cache.kind, vk.Buffer_Kind.Device_GTT if kv_ram else vk.Buffer_Kind.Device_Local)
			for token in verify {
				logits, err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, token, fx.state.pos)
				if !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
					return
				}
				append(&got, ..logits)
			}
			rows: [4*QWEN4_VK_HYBRID_BATCH_SHAPE.vocab]f32
			_, err := qwen4_vk_hybrid_verify_batch(&executor, &fx.state, verify[:], rows[:], nil, &fx.scratch, &fx.pool)
			testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None)
			append(&got, ..rows[:])
			if !kv_ram {
				expected, got = got, expected
				continue
			}
			worst: f32
			for value, at in got {
				worst = max(worst, abs(value-expected[at]))
			}
			testing.expectf(t, worst < 5.0e-5, "%v: K and V in system memory change the logits by %v", dtype, worst)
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

// Linux 7.4 reported no eviction while 4 GiB of this process were in system memory.
@(test)
test_qwen4_vram_counts_memory_that_is_not_in_vram :: proc(t: ^testing.T) {
	bytes, ok := qwen4_vram_evicted_from(
		"drm-resident-gtt:\t4370972 KiB\ndrm-resident-vram:\t6985560 KiB\namd-evicted-vram:\t0 KiB\namd-requested-vram:\t11217520 KiB\n",
	)
	testing.expect(t, ok)
	testing.expect_value(t, bytes, u64(11217520-6985560)*1024)
	bytes, ok = qwen4_vram_evicted_from("amd-evicted-vram:\t12 KiB\n")
	testing.expect(t, ok && bytes == 12*1024)
	_, ok = qwen4_vram_evicted_from("drm-driver:\ti915\n")
	testing.expect(t, !ok)
}
