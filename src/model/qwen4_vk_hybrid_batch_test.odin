package model

// Tests for the batched hybrid path (QW4-I3): synthetic trunk-enabled parity
// and rollback run by default; the real 35B parity/benchmark run is gated
// behind TERNSHIFT_TEST_QWEN4_BATCH_FULL=1 and must run once standalone
// under `-o:speed -microarch:native` with ODIN_TEST_THREADS=1.

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:slice"
import "core:testing"
import "vendor:vulkan"
import modeldir "../modeldir"
import "core:time"
import gguf "../gguf"
import cpu "../cpu"
import quant "../quant"
import tensor "../tensor"
import vk "../vk"

QWEN4_VK_HYBRID_BATCH_RESERVE_BYTES_PER_512 :: u64(192) << 20

qwen4_vk_hybrid_batch_reserve_bytes :: proc(tokens: int) -> u64 {
	return QWEN4_VK_HYBRID_BATCH_RESERVE_BYTES_PER_512 * u64(tokens) / 512
}

@(test)
test_qwen4_batch_device_budget :: proc(t: ^testing.T) {
	testing.expect_value(t, qwen4_vk_hybrid_batch_chunk_tokens(false, (5 << 30)-1), 512)
	testing.expect_value(t, qwen4_vk_hybrid_batch_chunk_tokens(false, 5 << 30), 2048)
	testing.expect_value(t, qwen4_vk_hybrid_batch_chunk_tokens(true, 8 << 30), 512)
	ratios := [1]i32{16}
	weights := Qwen4_Weights{cfg = {
		embedding_length = 2048, hc_count = 4, hc_low_rank = 64,
		head_count = 16, head_count_kv = 2, key_length = 256,
		indexer_head_count = 16, indexer_key_length = 128,
		ssm_state_size = 128, ssm_time_step_rank = 32, compress_ratios = ratios[:],
		expert_count = 256, expert_used_count = 8, expert_ff_len = 512, shared_ff_len = 512,
		vocab_size = 151936,
	}}
	executor := Qwen4_Vk_Hybrid_Executor{weights = &weights, slab_stride = 1152 << 10, hadamard_enabled = true}
	for budget in ([?]u64{2560 << 20, 3328 << 20, 8 << 30}) {
		executor.plan_budget_bytes = budget
		executor.ctx.low_priority = budget == 2560 << 20
		executor.kv_initial_rows = qwen4_vk_hybrid_kv_initial_rows(8192, 0, budget)
		tokens := qwen4_vk_hybrid_prefill_chunk(&executor)
		slots := qwen4_vk_hybrid_batch_offload_scratch_slots(executor.slab_stride, budget)
		testing.expect_value(t, slots, QWEN4_VK_HYBRID_BATCH_OFFLOAD_SCRATCH_MAX_SLOTS)
		batch: Qwen4_Vk_Hybrid_Batch
		actual := u64(slots)*executor.slab_stride
		for spec in qwen4_vk_hybrid_batch_specs(&executor, &batch, executor.kv_initial_rows, true, tokens) {
			if spec.kind == .Device_Local || spec.kind == .Device_Mapped {
				actual += u64(spec.elems)*size_of(f32)
			}
		}
		reserve := qwen4_vk_hybrid_batch_device_bytes_at(&executor, tokens)
		testing.expect(t, qwen4_vk_hybrid_batch_device_bytes_at(&executor, tokens/2) < reserve)
		testing.expect_value(t, reserve, actual + (8 << 20))
		testing.expect(t, reserve < qwen4_vk_hybrid_batch_reserve_bytes(tokens))
	}
}

@(test)
test_qwen4_borrow_carve :: proc(t: ^testing.T) {
	chunks := [?]vk.Buffer{{handle = 1, size = 1024}, {handle = 2, size = 768}}
	slabs := [?]Qwen4_Vk_Hybrid_Slab{
		{chunk = 0}, {chunk = 0, offset = 512}, {chunk = 1}, {chunk = 1, offset = 384},
	}
	sizes: [36]u64
	sizes[0], sizes[2], sizes[35] = 200, 512, 500
	windows, head, ok := qwen4_borrow_carve(chunks[:], slabs[:], sizes)
	testing.expect(t, ok && head == 1)
	for window, index in windows.buffers {
		testing.expect_value(t, window.size, sizes[index])
		if window.size == 0 {
			continue
		}
		testing.expect(t, window.base%256 == 0 && window.vram_bytes == 0 && window.memory == 0)
		testing.expect(t, window.base+window.size <= chunks[int(window.handle)-1].size)
		testing.expect(t, window.handle != 1 || window.base >= 512)
		for other in windows.buffers[:index] {
			testing.expect(t, window.handle != other.handle || window.base >= other.base+other.size || other.base >= window.base+window.size)
		}
	}
	sizes = {}
	sizes[0] = 256
	windows, head, ok = qwen4_borrow_carve(chunks[:], slabs[:], sizes, 384, 768)
	testing.expect(t, ok && head == 2 && windows.buffers[0].base == 0)
	windows, head, ok = qwen4_borrow_carve(chunks[:], slabs[:], sizes, 256, 768)
	testing.expect(t, ok && head == 3 && windows.buffers[0].base == 512)
	sizes[0] = 1025
	_, _, ok = qwen4_borrow_carve(chunks[:], slabs[:], sizes)
	testing.expect(t, !ok)
}

@(test)
test_qwen4_borrow_slab_limit :: proc(t: ^testing.T) {
	layout := Residency_Layout{expert_slab_bytes = 1024, total_experts = 4, vram_budget_bytes = RESIDENCY_HEADROOM_BYTES+4096}
	manager: Residency_Manager
	if !testing.expect(t, residency_manager_init(&manager, layout, 1, 4) == .None) {
		return
	}
	defer residency_manager_destroy(&manager)
	manager.promote_min_hits = 1
	manager.promote_cooldown_steps = 0
	for expert in 0 ..< 4 {
		testing.expect_value(t, residency_record_access(&manager, 0, expert, u64(expert)), Residency_Access.Promoted)
	}
	testing.expect_value(t, residency_set_slab_limit(&manager, 2), 2)
	testing.expect(t, manager.used_slabs == 2 && manager.total_slabs == 2)
	testing.expect_value(t, manager.vram_budget_bytes, layout.vram_budget_bytes)
	residency_set_slab_limit(&manager, residency_total_for_budget(&manager, manager.vram_budget_bytes))
	testing.expect(t, manager.total_slabs == 4 && manager.used_slabs == 2)
	executor := Qwen4_Vk_Hybrid_Executor{borrow_active = true, borrow_saved_slabs = 4, borrow_head_slabs = 2}
	executor.residency = manager
	executor.residency.vram_budget_bytes -= 1024
	residency_set_slab_limit(&executor.residency, 2)
	qwen4_vk_hybrid_borrow_restore(&executor)
	testing.expect(t, !executor.borrow_active && executor.residency.total_slabs == 3)
}

@(test)
test_qwen4_shrunk_slab_pool_cannot_regrow_past_released_chunks :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	manager := &executor.residency
	if !testing.expect(t, manager.total_slabs > 0) {
		return
	}
	// A budget that leaves room for zero slabs releases every physical chunk.
	discard_budget := manager.dense_bytes + manager.kv_ssm_bytes + RESIDENCY_HEADROOM_BYTES
	_, shrink_err := qwen4_vk_hybrid_shrink_slab_pool(&executor, discard_budget)
	testing.expect_value(t, shrink_err, Qwen4_Vk_Hybrid_Error.None)
	testing.expect_value(t, manager.total_slabs, 0)
	testing.expect_value(t, manager.slab_cap, 0)
	testing.expect_value(t, len(executor.slabs), 0)
	testing.expect_value(t, len(executor.slab_pool), 0)

	// If the budget later grows, the manager must not raise total_slabs past
	// the storage that was left allocated.
	residency_shrink_to_budget(manager, discard_budget+u64(4)*executor.slab_stride)
	testing.expect_value(t, manager.total_slabs, 0)
}

// The whole pool fits in one chunk here, as on a card whose storage buffer
// range exceeds the pool. Shrinking must still give memory back, and the pool
// must come back at the size the budget allows, with usable descriptors.
@(test)
test_qwen4_slab_pool_regrows_partial_chunk :: proc(t: ^testing.T) {
	KEEP :: 3
	TOKENS :: 12
	SPLIT :: 6
	expected: [TOKENS][]f32
	defer for row in expected {
		delete(row)
	}
	for shrink in ([2]bool{false, true}) {
		fx: Qwen4_Vk_Hybrid_Fixture
		if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
			return
		}
		defer qwen4_vk_hybrid_fixture_destroy(&fx)
		executor: Qwen4_Vk_Hybrid_Executor
		if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30}) {
			return
		}
		defer qwen4_vk_hybrid_destroy(&executor)
		manager := &executor.residency
		if !testing.expect(t, manager.total_slabs > KEEP && len(executor.slab_pool) == 1) {
			return
		}
		for index in 0 ..< TOKENS {
			if shrink && index == SPLIT {
				testing.expect_value(t, qwen4_vk_hybrid_wait_pending(&executor), Qwen4_Vk_Hybrid_Error.None)
				used := executor.vram_accounted_bytes
				pool_bytes := executor.slab_pool[0].size
				held := manager.used_slabs
				manager.kv_ssm_bytes = executor.plan_budget_bytes - manager.dense_bytes - RESIDENCY_HEADROOM_BYTES - KEEP*executor.slab_stride
				_, err := qwen4_vk_hybrid_shrink_slab_pool(&executor, executor.plan_budget_bytes)
				testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None)
				testing.expect_value(t, len(executor.slab_pool), 0)
				testing.expect(t, executor.vram_accounted_bytes <= used-pool_bytes)
				qwen4_vk_hybrid_regrow_slab_pool(&executor)
				testing.expect_value(t, manager.total_slabs, KEEP)
				testing.expect_value(t, len(executor.slabs), KEEP)
				if !testing.expect_value(t, len(executor.slab_pool), 1) {
					return
				}
				testing.expect_value(t, executor.slab_pool[0].size, KEEP*executor.slab_stride)
				testing.expect_value(t, manager.borrow_refill_len, held)
				executor.counters.gpu_experts = 0
			}
			logits, err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, i32(index%5+1), index)
			if !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
				return
			}
			if !shrink {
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
		testing.expect(t, executor.counters.gpu_experts > 0)
	}
}

@(test)
test_qwen4_bind_trunk_force_sync_keeps_grown_capacity :: proc(t: ^testing.T) {
	shape := QWEN4_VK_HYBRID_BATCH_SHAPE
	shape.seq = 8192
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx, shape)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	all_experts := fx.cfg.trunk_block_count*fx.shape.experts
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {max_seq = shape.seq, vram_total_bytes = 1 << 30, slab_limit = all_experts}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !testing.expect_value(t, qwen4_vk_hybrid_bind_trunk(&executor, &fx.state, true), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	initial := executor.trunk_bind.max_seq
	if !testing.expect(t, initial < shape.seq) {
		return
	}
	needed := min(shape.seq, initial+1)
	if !testing.expect_value(t, qwen4_vk_hybrid_ensure_capacity(&executor, needed, 0), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	grown := executor.trunk_bind.max_seq
	handle := executor.trunk_bind.k_cache.handle
	if !testing.expect(t, grown > initial && handle != 0) {
		return
	}
	// A position-zero restart re-uploads the host state but keeps the grown
	// caches instead of resetting them to the initial window.
	qwen4_state_reset(&fx.state)
	if !testing.expect_value(t, qwen4_vk_hybrid_bind_trunk(&executor, &fx.state, true), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	testing.expect_value(t, executor.trunk_bind.max_seq, grown)
	testing.expect_value(t, executor.trunk_bind.k_cache.handle, handle)
}

@(test)
test_qwen4_borrow_refill_backpressure :: proc(t: ^testing.T) {
	executor: Qwen4_Vk_Hybrid_Executor
	manager := &executor.residency
	layout := Residency_Layout{expert_slab_bytes = 1024, total_experts = 2, vram_budget_bytes = RESIDENCY_HEADROOM_BYTES+2048}
	if !testing.expect(t, residency_manager_init(manager, layout, 1, 2) == .None) {
		return
	}
	defer residency_manager_destroy(manager)
	manager.borrow_refill[0] = {layer = 0, expert = 1}
	manager.borrow_refill_len = 1
	executor.promotion_ring.timeline = 1
	executor.promotion_ring.submitted = vk.TRANSFER_RING_SLOTS
	count, err := qwen4_vk_hybrid_drain_borrow_refill(&executor)
	testing.expect(t, err == .None && count == 0)
	testing.expect(t, manager.borrow_refill_cursor == 0 && manager.used_slabs == 0)
	testing.expect_value(t, manager.promotions_this_step, 0)
}

@(test)
test_qwen4_offload_wave_wrap_and_limits :: proc(t: ^testing.T) {
	buckets: [12]Qwen4_Route_Bucket
	for &bucket, index in buckets {
		bucket = {expert_id = i32(index), slab_index = -1, offset = i32(500-index*32), count = 32}
	}
	wave: [4]Qwen4_Vk_Hybrid_Grouped_Entry
	count, rows := qwen4_vk_hybrid_batch_offload_wave(wave[:], buckets[:], 7, 900, 8, 512, 512, 2048, 4096)
	testing.expect_value(t, count, 4)
	testing.expect_value(t, rows, 128)
	for entry, index in wave {
		testing.expect_value(t, entry.offset, u64((7+index)%8)*4096)
		testing.expect_value(t, entry.chunk, 0)
		testing.expect_value(t, entry.gpu_offset, 900+32*index)
		testing.expect_value(t, entry.bucket, buckets[7+index])
	}
	for bounds in ([][4]int{{7, 6, 512, 3}, {7, 8, 65, 2}, {11, 8, 512, 1}, {7, 2, 512, 1}, {7, 8, 31, 0}}) {
		count, rows = qwen4_vk_hybrid_batch_offload_wave(wave[:], buckets[:], bounds[0], 900, bounds[1], bounds[2], 512, 2048, 4096)
		testing.expect_value(t, count, bounds[3])
		testing.expect_value(t, rows, count*32)
	}
	buckets[0].count = 192
	buckets[1].count = 64
	count, rows = qwen4_vk_hybrid_batch_offload_wave(wave[:], buckets[:], 0, 0, 8, 512, 512, 2048, 4096)
	testing.expect_value(t, count, 2)
	testing.expect_value(t, rows, 256)
	buckets[1].count = QWEN4_VK_HYBRID_BATCH_MAX_VERIFY
	count, rows = qwen4_vk_hybrid_batch_offload_wave(wave[:], buckets[:], 0, 0, 8, 512, 512, 2048, 4096)
	testing.expect_value(t, count, 1)
	testing.expect_value(t, rows, 192)
}

@(test)
test_qwen4_vk_hybrid_batch_iq_offload_selection :: proc(t: ^testing.T) {
	batch: Qwen4_Vk_Hybrid_Batch
	batch.offload_slots = 1
	batch.gemm_pipes[int(Qwen4_Vk_Hybrid_Gemv.IQ2_S)].pipeline = 1
	batch.gemm_pipes[int(Qwen4_Vk_Hybrid_Gemv.IQ3_S)].pipeline = 1
	batch.gemm_pipes[int(Qwen4_Vk_Hybrid_Gemv.Q4_K)].pipeline = 1
	testing.expect(t, qwen4_vk_hybrid_batch_offload_capable(&batch, .IQ2_S, .IQ2_S, .IQ3_S, 2048, 512))
	testing.expect(t, qwen4_vk_hybrid_batch_offload_capable(&batch, .IQ3_S, .IQ3_S, .Q4_K, 2048, 512))
	testing.expect(t, !qwen4_vk_hybrid_batch_offload_capable(&batch, .IQ3_S, .IQ3_S, .IQ3_XXS, 2048, 512))
	testing.expect(t, !qwen4_vk_hybrid_batch_offload_capable(&batch, .IQ2_S, .IQ2_S, .IQ3_S, 2048, 513))
	testing.expect(t, qwen4_vk_hybrid_batch_use_batched_mat(&batch, .IQ3_S, 2048, 32))
	testing.expect(t, !qwen4_vk_hybrid_batch_use_batched_mat(&batch, .IQ3_S, 2048, 2))
	RESIDENT_MIN :: QWEN4_VK_HYBRID_BATCH_MAX_VERIFY+1
	testing.expect(t, qwen4_vk_hybrid_batch_group_resident_bucket({count = RESIDENT_MIN-1}, RESIDENT_MIN))
	testing.expect(t, !qwen4_vk_hybrid_batch_group_resident_bucket({count = RESIDENT_MIN}, RESIDENT_MIN))
	testing.expect(t, qwen4_vk_hybrid_batch_group_resident_bucket({count = RESIDENT_MIN}, 0))
	batch.gemm_pipes[int(Qwen4_Vk_Hybrid_Gemv.IQ3_S)].pipeline = 0
	testing.expect(t, !qwen4_vk_hybrid_batch_offload_capable(&batch, .IQ2_S, .IQ2_S, .IQ3_S, 2048, 512))
	testing.expect(t, !qwen4_vk_hybrid_batch_use_batched_mat(&batch, .IQ3_S, 2048, 32))
	batch.offload_slots = 0
	testing.expect(t, !qwen4_vk_hybrid_batch_offload_capable(&batch, .IQ2_S, .IQ2_S, .IQ2_S, 2048, 512))
}

// test_qwen4_vk_hybrid_batch_offload_cutoff_policy pins the row cutoff
// of both offload policies. A dedicated SDMA transfer queue overlaps its PCIe
// copies with GPU compute, so it streams small buckets. The compute-queue
// fallback serializes them with compute, so it keeps the 32-row cutoff for
// every kernel, as does verification on either queue.
@(test)
test_qwen4_vk_hybrid_batch_offload_cutoff_policy :: proc(t: ^testing.T) {
	kernels := [?][3]Qwen4_Vk_Hybrid_Gemv{
		{.Q8_0, .Q8_0, .Q8_0},
		{.Q4_K, .Q6_K, .Q5_K},
		{.IQ3_S, .IQ2_XXS, .IQ3_S},
		{.IQ1_M, .IQ1_M, .IQ1_M},
		{.Q8_0, .Q8_0, .IQ4_XS},
	}
	sdma_min := QWEN4_VK_HYBRID_BATCH_OFFLOAD_SDMA_IQ_MIN_ENTRIES
	sdma_max := QWEN4_VK_HYBRID_BATCH_OFFLOAD_SDMA_DENSE_MIN_ENTRIES
	fallback := QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES
	testing.expect(t, sdma_min < fallback && sdma_max < fallback)
	for trio, index in kernels {
		iq := index >= 2
		got := qwen4_vk_hybrid_batch_offload_min_entries(trio[0], trio[1], trio[2], true, true)
		testing.expectf(t, got == (iq ? sdma_min : sdma_max), "sdma kernels %v: cutoff %d", trio, got)
		got = qwen4_vk_hybrid_batch_offload_min_entries(trio[0], trio[1], trio[2], false, true)
		testing.expectf(t, got == fallback, "fallback kernels %v: cutoff %d", trio, got)
		queues := [2]bool{true, false}
		for sdma in queues {
			got = qwen4_vk_hybrid_batch_offload_min_entries(trio[0], trio[1], trio[2], sdma, false)
			testing.expectf(t, got == fallback, "verify sdma=%v kernels %v: cutoff %d", sdma, trio, got)
		}
	}
}

@(test)
test_qwen4_vk_hybrid_batch_routed_tile_limits :: proc(t: ^testing.T) {
	caps := vk.Device_Caps {
		max_compute_workgroup_invocations = 256,
		max_compute_workgroup_size = {256, 1, 1},
	}
	grid_sizes := [?]u32{16, 256, 512, 1024, 2048}
	for words in grid_sizes {
		caps.max_compute_shared_memory_size = 17_408 + words * size_of(u32)
		testing.expect(t, qwen4_vk_hybrid_batch_iq_tiled_supported(&caps, words, routed = true))
		testing.expect(t, !qwen4_vk_hybrid_batch_iq_tiled_supported(&caps, words))
		caps.max_compute_shared_memory_size -= 1
		testing.expect(t, !qwen4_vk_hybrid_batch_iq_tiled_supported(&caps, words, routed = true))
	}
}

@(test)
test_qwen4_vk_hybrid_batch_routed_only :: proc(t: ^testing.T) {
	blocks := [1]Qwen4_Block_Weights{{
		ffn_gate_exps = {dtype = .IQ2_S},
		ffn_up_exps = {dtype = .IQ2_S},
		ffn_down_exps = {dtype = .IQ3_S},
	}}
	weights := Qwen4_Weights{cfg = {embedding_length = 2048, expert_ff_len = 512}, blocks = blocks[:]}
	executor := Qwen4_Vk_Hybrid_Executor{weights = &weights}
	batch := Qwen4_Vk_Hybrid_Batch{max_tokens = 32, offload_slots = 1}
	batch.indexed_pipes[Qwen4_Vk_Hybrid_Gemv.IQ2_S].pipeline = 1
	batch.indexed_pipes[Qwen4_Vk_Hybrid_Gemv.IQ3_S].pipeline = 1
	testing.expect(t, !qwen4_vk_hybrid_batch_offload_capable(&batch, .IQ2_S, .IQ2_S, .IQ3_S, 2048, 512))
	batch.offload_indexed_ready = true
	testing.expect(t, qwen4_vk_hybrid_batch_offload_capable(&batch, .IQ2_S, .IQ2_S, .IQ3_S, 2048, 512))
	testing.expect(t, qwen4_vk_hybrid_batch_indexed_usable(&executor, &batch, .IQ2_S, .IQ2_S, .IQ3_S, 32))
	testing.expect(t, !qwen4_vk_hybrid_batch_indexed_usable(&executor, &batch, .IQ2_S, .IQ2_S, .IQ3_S, 33))
	testing.expect(t, !qwen4_vk_hybrid_batch_indexed_usable(&executor, &batch, .IQ2_S, .IQ2_S, .IQ3_S, 5))
	batch.grouped_pipes = batch.indexed_pipes
	batch.indexed_pipes[Qwen4_Vk_Hybrid_Gemv.IQ3_S].pipeline = 0
	batch.gemm_pipes[Qwen4_Vk_Hybrid_Gemv.IQ3_S].pipeline = 1
	testing.expect(t, !qwen4_vk_hybrid_batch_offload_capable(&batch, .IQ2_S, .IQ2_S, .IQ3_S, 2048, 512))

	sets: [1][3][2]vulkan.DescriptorSet
	batch.grouped_sets = sets[:]
	batch.grouped_tiles.mapped = &sets
	batch.row_ids_b.mapped = &sets
	testing.expect_value(t, qwen4_vk_hybrid_batch_resident_gemm_min(&executor, &batch, 0), 0)
	batch.offload_stream = {dedicated = true, transfer_timeline = 1, compute_timeline = 1, slot_count = 1}
	batch.offload_scratch_slots = 1
	testing.expect_value(t, qwen4_vk_hybrid_batch_resident_gemm_min(&executor, &batch, 0), QWEN4_VK_HYBRID_BATCH_MAX_VERIFY+1)
	batch.grouped_disabled = true
	testing.expect_value(t, qwen4_vk_hybrid_batch_resident_gemm_min(&executor, &batch, 0), 0)
}

@(test)
test_qwen4_vk_hybrid_batch_gsq_tiled_selection :: proc(t: ^testing.T) {
	caps := vk.Device_Caps {
		max_compute_workgroup_invocations = 256,
		max_compute_workgroup_size = {256, 1, 1},
		max_compute_shared_memory_size = 30_208,
	}
	testing.expect(t, qwen4_vk_hybrid_batch_iq_tiled_supported(&caps, 1024))
	caps.max_compute_shared_memory_size -= 1
	testing.expect(t, !qwen4_vk_hybrid_batch_iq_tiled_supported(&caps, 1024))
	testing.expect(t, qwen4_vk_hybrid_batch_iq_tiled_supported(&caps, 512))
	caps.max_compute_workgroup_size[0] = 128
	testing.expect(t, !qwen4_vk_hybrid_batch_iq_tiled_supported(&caps, 256))
	caps.max_compute_workgroup_size[0] = 256
	caps.max_compute_workgroup_invocations = 128
	testing.expect(t, !qwen4_vk_hybrid_batch_iq_tiled_supported(&caps, 256))

	batch := Qwen4_Vk_Hybrid_Batch{offload_slots = 1}
	pairs := [?][2]Qwen4_Vk_Hybrid_Gemv{
		{.IQ3_S, .IQ3_S}, {.IQ3_S, .IQ2_S},
		{.IQ2_S, .IQ3_S}, {.IQ2_S, .IQ2_S}, {.IQ2_S, .IQ3_XXS},
		{.IQ2_XXS, .IQ3_S}, {.IQ2_XXS, .IQ2_XS},
		{.IQ2_XS, .IQ3_S}, {.IQ2_XS, .IQ2_S}, {.IQ2_XS, .IQ3_XXS},
		{.IQ3_XXS, .IQ3_S}, {.IQ3_XXS, .IQ3_XXS},
		{.IQ1_S, .IQ1_S}, {.IQ1_S, .IQ2_S},
		{.IQ1_M, .IQ2_XXS}, {.IQ1_M, .IQ1_M},
	}
	for pair in pairs {
		batch.gemm_pipes[pair[0]].pipeline = 1
		batch.gemm_pipes[pair[1]].pipeline = 1
	}
	for pair in pairs {
		gate, down := pair[0], pair[1]
		testing.expect(t, qwen4_vk_hybrid_batch_offload_capable(&batch, gate, gate, down, 2048, 512))
		testing.expect(t, qwen4_vk_hybrid_batch_use_batched_mat(&batch, gate, 2048, 32))
		testing.expect(t, qwen4_vk_hybrid_batch_use_batched_mat(&batch, down, 512, 32))
		testing.expect(t, !qwen4_vk_hybrid_batch_use_batched_mat(&batch, down, 512, QWEN4_VK_HYBRID_BATCH_MAX_VERIFY))
		batch.gemm_pipes[down].pipeline = 0
		testing.expect(t, !qwen4_vk_hybrid_batch_offload_capable(&batch, gate, gate, down, 2048, 512))
		batch.gemm_pipes[down].pipeline = 1
	}
}

@(test)
test_qwen4_vk_hybrid_batch_rejects_oversized_expert_bucket :: proc(t: ^testing.T) {
	TOKENS :: QWEN4_VK_HYBRID_BATCH_MAX_TOKENS
	TOP_K :: 8
	blocks := [1]Qwen4_Block_Weights{{
		ffn_gate_exps = {dtype = .IQ3_S},
		ffn_up_exps = {dtype = .IQ3_S},
		ffn_down_exps = {dtype = .IQ3_S},
	}}
	weights := Qwen4_Weights {
		cfg = {embedding_length = 2048, expert_ff_len = 512, expert_count = 256, expert_used_count = TOP_K},
		blocks = blocks[:],
	}
	executor := Qwen4_Vk_Hybrid_Executor{weights = &weights}
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&executor.residency, 1, 1, weights.cfg.expert_count)) {
		return
	}
	defer residency_manager_destroy(&executor.residency)
	residency_place_expert(&executor.residency, 0, 0, 0)
	batch := Qwen4_Vk_Hybrid_Batch{max_tokens = TOKENS}
	if !testing.expect(t, qwen4_batch_routes_init(&batch.routes, TOKENS, weights.cfg.expert_count, TOP_K)) {
		return
	}
	defer qwen4_batch_routes_destroy(&batch.routes)
	ids: [TOKENS*TOP_K]i32
	route_weights: [TOKENS*TOP_K]f32
	for &id, index in ids {
		id = i32(index%TOP_K)
	}
	if !testing.expect(t, qwen4_batch_routes_build(&batch.routes, TOKENS, ids[:], route_weights[:])) {
		return
	}
	gpu_entries, _, valid_err := qwen4_vk_hybrid_batch_moe_split(&executor, &batch, 0, false)
	testing.expect_value(t, valid_err, Qwen4_Vk_Hybrid_Error.None)
	testing.expect_value(t, gpu_entries, TOKENS)

	logits: [256]f32
	logits[0] = math.QNAN_F32
	selected: [TOP_K]int
	probabilities: [256]f32
	cpu.qwen4_moe_route(selected[:], route_weights[:TOP_K], logits[:], probabilities[:])
	for expert, slot in selected {
		ids[slot] = i32(expert)
	}
	if !testing.expect(t, qwen4_batch_routes_build(&batch.routes, TOKENS, ids[:], route_weights[:])) {
		return
	}
	testing.expect_value(t, batch.routes.bucket_offsets[1], i32(TOKENS+TOP_K-1))
	oversized_gpu_entries, _, err := qwen4_vk_hybrid_batch_moe_split(&executor, &batch, 0, false)
	testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.Unsupported_Weights)
	testing.expect_value(t, oversized_gpu_entries, 0)
}

@(test)
test_qwen4_vk_hybrid_batch_iq_mixed_staging :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	block := &fx.weights.blocks[0]
	views := [3]Tensor_View{block.ffn_gate_exps, block.ffn_up_exps, block.ffn_down_exps}
	views[0].dtype = .IQ2_S
	views[1].dtype = .IQ2_S
	views[2].dtype = .IQ3_S
	for &view, index in views {
		view.data = make([]u8, expert_slice_bytes(view)*expert_slice_count(view))
		for &value, pos in view.data {
			value = u8((index*31+pos*17)%256)
		}
	}
	defer for view in views { delete(view.data) }
	block.ffn_gate_exps = views[0]
	block.ffn_up_exps = views[1]
	block.ffn_down_exps = views[2]
	executor := Qwen4_Vk_Hybrid_Executor{weights = &fx.weights}
	executor.gate_capacity = u64(expert_slice_bytes(views[0])+4)
	executor.up_capacity = u64(expert_slice_bytes(views[1])+4)
	executor.down_capacity = u64(expert_slice_bytes(views[2])+4)
	executor.up_offset = executor.gate_capacity
	executor.down_offset = executor.up_offset+executor.up_capacity
	executor.slab_stride = executor.down_offset+executor.down_capacity
	staging := make([]u8, int(2*executor.slab_stride)+1)
	defer delete(staging)
	staging[len(staging)-1] = 0xa5
	testing.expect_value(t, qwen4_vk_hybrid_batch_stage_expert(&executor, 0, 1, raw_data(staging), executor.slab_stride), Qwen4_Vk_Hybrid_Error.None)
	offsets := [3]u64{0, executor.up_offset, executor.down_offset}
	for view, index in views {
		payload := expert_slice(view, 1)
		start := int(executor.slab_stride+offsets[index])
		testing.expect_value(t, mem.compare(staging[start:][:len(payload)], payload), 0)
		testing.expect_value(t, mem.compare(staging[start+len(payload):][:4], []u8{0, 0, 0, 0}), 0)
	}
	testing.expect_value(t, staging[len(staging)-1], u8(0xa5))
	executor.down_capacity = u64(expert_slice_bytes(views[2])-1)
	_, ok := qwen4_vk_hybrid_batch_expert_payload(&executor, 0, 1)
	testing.expect(t, !ok)
}

@(test)
test_qwen4_vk_hybrid_batch_expert_rows_preserve_router_slots :: proc(t: ^testing.T) {
	entries := [5]Qwen4_Route_Entry{
		{0, 1, 0.25},
		{1, 0, 0.50},
		{1, 2, 0.75},
		{0, 0, 0.125},
		{1, 1, 0.375},
	}
	resident := [2]Qwen4_Route_Bucket{
		{slab_index = 7, offset = 0, count = 2},
		{slab_index = 1, offset = 2, count = 1},
	}
	offload := [1]Qwen4_Route_Bucket{{slab_index = -1, offset = 3, count = 2}}
	routes := Qwen4_Batch_Routes{
		entries = entries[:],
		gpu_buckets = resident[:],
		offload_buckets = offload[:],
	}
	combine: [6]Qwen4_Vk_Hybrid_Batch_Combine_Route
	slabs, slots: [6]int
	resident_count := qwen4_vk_hybrid_batch_plan_outputs(&routes, 3, combine[:], slabs[:], slots[:])
	testing.expect_value(t, resident_count, 3)
	testing.expect_value(t, combine, [6]Qwen4_Vk_Hybrid_Batch_Combine_Route{
		{0.125, 3}, {0.25, 0}, {0, max(u32)}, {0.50, 1}, {0.375, 4}, {0.75, 2},
	})
	table: [6]Qwen4_Vk_Hybrid_Batched_Entry
	groups: [6]Qwen4_Vk_Hybrid_Batched_Group
	entry_count, group_count, ok := qwen4_vk_hybrid_batched_plan(slabs[:], slots[:], 3, 4096, 1024, 2048, table[:], groups[:], 3)
	testing.expect(t, ok)
	testing.expect_value(t, entry_count, 3)
	testing.expect_value(t, group_count, 2)
	testing.expect_value(t, table[0].slot, u32(2))
	testing.expect_value(t, table[0].input_row, u32(1))
	testing.expect_value(t, table[1].slot, u32(0))
	testing.expect_value(t, table[1].input_row, u32(0))
	testing.expect_value(t, table[2].slot, u32(1))
	testing.expect_value(t, table[2].input_row, u32(1))

	testing.expect_value(t, qwen4_vk_hybrid_batch_plan_outputs(&routes, 3, combine[:], slabs[:], slots[:], 2), 3)
	testing.expect_value(t, slabs, [6]int{-1, -1, -1, -1, -1, 1})
	testing.expect_value(t, combine[1].output_index, u32(0))
	testing.expect_value(t, combine[3].output_index, u32(1))
	testing.expect_value(t, combine[5].output_index, u32(2))

	resident[0].promoted = true
	testing.expect_value(t, qwen4_vk_hybrid_batch_plan_outputs(&routes, 3, combine[:], slabs[:], slots[:]), 3)
	testing.expect_value(t, slabs, [6]int{-1, -1, -1, -1, -1, 1})
	testing.expect_value(t, combine[1].output_index, u32(0))
	testing.expect_value(t, combine[5].output_index, u32(2))
}

// Grouped expert GEMM waves compute each expert row as the per-bucket GEMM
// does (same tile, same K order), so prefill logits must match closely across
// IQ formats, with the down rows landing at each bucket's own output slot.
// Small buckets take GEMV-M instead, whose FMA association differs slightly.
@(test)
test_qwen4_vk_hybrid_grouped_expert_gemm_matches_per_bucket :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	shape := fx.shape
	formats := [2][2]tensor.DType{{.IQ3_S, .IQ2_S}, {.IQ2_XXS, .IQ3_XXS}}
	for &block, layer in fx.weights.blocks {
		gate_dtype, down_dtype := formats[layer][0], formats[layer][1]
		rng := Qwen4_Vk_Hybrid_Rng{state = 0x5EED_6E0B+u64(layer)*0x100}
		block.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, gate_dtype)
		block.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, gate_dtype)
		block.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, down_dtype)
	}
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !qwen4_vk_hybrid_test_make_resident(t, &executor) ||
	   !testing.expect_value(t, qwen4_vk_hybrid_bind_trunk(&executor, &fx.state, true), Qwen4_Vk_Hybrid_Error.None) ||
	   !testing.expect_value(t, qwen4_vk_hybrid_batch_ensure(&executor, &fx.state), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	if !qwen4_vk_hybrid_batch_sdma_active(executor.batch) {
		fmt.println("skipping grouped expert GEMM test: no dedicated transfer queue")
		return
	}
	prompt := [?]i32{1, 2, 3, 5, 8, 13, 21, 34, 55, 4, 7, 11, 1, 8, 32, 17, 5, 20}
	want := make([]f32, fx.cfg.vocab_size)
	defer delete(want)
	for grouped in ([2]bool{false, true}) {
		executor.batch.grouped_disabled = !grouped
		qwen4_state_reset(&fx.state)
		before := executor.counters.prefill_grouped_gemm_rows
		logits, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:], 0, true)
		if !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		rows := executor.counters.prefill_grouped_gemm_rows-before
		if grouped {
			testing.expectf(t, rows > 0, "grouped path must run, got %d rows", rows)
			// Small IQ buckets now run through GEMV-M / gemm8 / gemm16, whose
			// per-lane FMA association differs slightly from grouped GEMM.
			testing.expectf(t, qwen4_vk_hybrid_max_error(logits, want) < 5.0e-5, "grouped logits differ by %v", qwen4_vk_hybrid_max_error(logits, want))
		} else {
			testing.expect_value(t, rows, u64(0))
			copy(want, logits)
		}
	}
	executor.batch.grouped_disabled = false
}

@(test)
test_qwen4_vk_hybrid_mixed_iq_prefill_verify_rollback_and_decode :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	shape := fx.shape
	formats := [2][2]tensor.DType{{.IQ1_S, .IQ1_M}, {.IQ3_S, .IQ2_S}}
	for &block, layer in fx.weights.blocks {
		gate_dtype, down_dtype := formats[layer][0], formats[layer][1]
		rng := Qwen4_Vk_Hybrid_Rng{state = 0xA92C_53D1+u64(layer)*0x100}
		block.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, gate_dtype)
		block.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, gate_dtype)
		block.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, down_dtype)
	}
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !testing.expect(t, executor.batched_experts) ||
	   !qwen4_vk_hybrid_test_make_resident(t, &executor) ||
	   !testing.expect_value(t, qwen4_vk_hybrid_bind_trunk(&executor, &fx.state, true), Qwen4_Vk_Hybrid_Error.None) ||
	   !testing.expect_value(t, qwen4_vk_hybrid_batch_ensure(&executor, &fx.state), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	prompt := [?]i32{1, 2, 3, 5, 8, 13, 21, 34, 55, 4, 7, 11, 1, 8, 32, 17, 5, 20}
	drafts := [3]i32{9, 12, 16}
	want_prefill := make([]f32, fx.cfg.vocab_size)
	defer delete(want_prefill)
	want_verify := make([]f32, len(drafts)*fx.cfg.vocab_size)
	defer delete(want_verify)
	got_verify := make([]f32, len(want_verify))
	defer delete(got_verify)
	verify_res := make([]f32, len(drafts)*fx.state.hidden)
	defer delete(verify_res)
	want_decode := make([]f32, fx.cfg.vocab_size)
	defer delete(want_decode)
	snap: Qwen4_Vk_Hybrid_Snapshot
	if !testing.expect_value(t, qwen4_vk_hybrid_snapshot_init(&snap, &executor, &fx.state), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	defer qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
	for batched in ([2]bool{false, true}) {
		executor.batched_experts = batched
		qwen4_state_reset(&fx.state)
		before := executor.counters
		logits, prefill_err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:], 0, true)
		if !testing.expect_value(t, prefill_err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		if batched {
			grouped := executor.counters.prefill_grouped_rows-before.prefill_grouped_rows
			gemm := executor.counters.prefill_slab_iq_gemm_rows-before.prefill_slab_iq_gemm_rows
			rows_per_layer := u64(len(prompt)*fx.shape.top_k)
			testing.expect(t, gemm > 0)
			testing.expect_value(t, grouped+gemm, rows_per_layer*u64(fx.cfg.trunk_block_count))
			testing.expect(t, qwen4_vk_hybrid_max_error(logits, want_prefill) < 1.0e-5)
		} else {
			copy(want_prefill, logits)
		}
		verify_out := got_verify if batched else want_verify
		_, verify_err := qwen4_vk_hybrid_verify_batch(&executor, &fx.state, drafts[:], verify_out, verify_res, &fx.scratch, &fx.pool, &snap)
		if !testing.expect_value(t, verify_err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		commit_err := qwen4_vk_hybrid_commit_or_rollback(&executor, &fx.state, &snap, len(prompt), 1, drafts[:], &fx.scratch, &fx.pool)
		if !testing.expect_value(t, commit_err, Qwen4_Vk_Hybrid_Error.None) ||
		   !testing.expect_value(t, fx.state.pos, len(prompt)+1) {
			return
		}
		executor.residency_phase = .Decode
		next_logits, decode_err := qwen4_vk_hybrid_forward_token(
			&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, 7, len(prompt)+1,
		)
		if !testing.expect_value(t, decode_err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		if batched {
			testing.expect(t, qwen4_vk_hybrid_max_error(next_logits, want_decode) < 1.0e-5)
			if executor.ctx.caps.timeline_semaphore {
				testing.expect_value(t, executor.batch.verify_graph.ready_value, u64(fx.cfg.trunk_block_count))
				testing.expect_value(t, executor.batch.combine_routes_b.kind, vk.Buffer_Kind.Host_Visible)
				testing.expect_value(t, executor.batch.row_ids_b.kind, vk.Buffer_Kind.Host_Visible)
				testing.expect_value(t, executor.decode_graph.residency.kind, vk.Buffer_Kind.Host_Visible)
				testing.expect_value(t, executor.batch.verify_graph.residency.kind, vk.Buffer_Kind.Host_Visible)
				testing.expect_value(t, executor.decode_graph.route_readback.kind, vk.Buffer_Kind.Readback)
				testing.expect_value(t, executor.batch.verify_graph.readback.kind, vk.Buffer_Kind.Readback)
				if !executor.decode_graph.predicated {
					testing.expect_value(t, executor.decode_graph.ready_value, u64(fx.cfg.trunk_block_count))
				}
			}
		} else {
			copy(want_decode, next_logits)
		}
	}
	testing.expect(t, qwen4_vk_hybrid_max_error(got_verify, want_verify) < 1.0e-5)
}

@(private)
QWEN4_VK_HYBRID_BATCH_SHAPE :: Qwen4_Vk_Hybrid_Shape {
	width         = 256,
	streams       = 4,
	low_rank      = 128,
	heads         = 2,
	kv_heads      = 1,
	head_dim      = 256,
	rope_dim      = 64,
	experts       = 4,
	top_k         = 2,
	ff            = 256,
	shared_ff     = 256,
	ssm_state     = 128,
	v_heads       = 4,
	indexer_heads = 4,
	indexer_key   = 128,
	vocab         = 64,
	seq           = 32,
}

@(private)
qwen4_vk_hybrid_batch_fixture_init :: proc(
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	shape := QWEN4_VK_HYBRID_BATCH_SHAPE,
) -> bool {
	fx.shape = shape
	inner := shape.v_heads*shape.ssm_state
	cfg := Qwen4_Config {
		block_count             = 2,
		trunk_block_count       = 2,
		nextn_predict_layers    = 0,
		context_length          = shape.seq,
		embedding_length        = shape.width,
		head_count              = shape.heads,
		head_count_kv           = shape.kv_heads,
		key_length              = shape.head_dim,
		value_length            = shape.head_dim,
		rope_dim                = shape.rope_dim,
		rope_sections           = {1, 1, 0, 0},
		rope_freq_base          = 1.0e4,
		rms_epsilon             = 1.0e-5,
		expert_count            = shape.experts,
		expert_used_count       = shape.top_k,
		expert_ff_len           = shape.ff,
		shared_ff_len           = shape.shared_ff,
		ssm_conv_kernel         = 4,
		ssm_state_size          = shape.ssm_state,
		ssm_group_count         = shape.heads,
		ssm_time_step_rank      = shape.v_heads,
		ssm_inner_size          = inner,
		hc_count                = shape.streams,
		hc_low_rank             = shape.low_rank,
		indexer_head_count      = shape.indexer_heads,
		indexer_key_length      = shape.indexer_key,
		indexer_top_k           = 8,
		full_attention_interval = 2,
		vocab_size              = shape.vocab,
	}
	recurrent, recurrent_err := make([]bool, cfg.block_count)
	if recurrent_err != nil {
		return false
	}
	recurrent[0] = true
	ratios, ratios_err := make([]i32, cfg.block_count)
	if ratios_err != nil {
		delete(recurrent)
		return false
	}
	ratios[1] = 4
	cfg.recurrent_layers = recurrent
	cfg.compress_ratios = ratios
	fx.cfg = cfg

	blocks, blocks_err := make([]Qwen4_Block_Weights, cfg.trunk_block_count)
	if blocks_err != nil {
		return false
	}
	fx.weights.blocks = blocks
	fx.weights.cfg = cfg
	hidden := shape.streams*shape.width
	qk_dim := shape.heads*shape.ssm_state
	v_dim := shape.v_heads*shape.ssm_state
	q_dim := shape.heads*shape.head_dim
	kv_dim := shape.kv_heads*shape.head_dim
	fx.weights.token_embd = qwen4_vk_hybrid_fixture_tensor(fx, &Qwen4_Vk_Hybrid_Rng{state = 11}, cfg.vocab_size, shape.width, .F32, -0.2, 0.2)
	fx.weights.output = qwen4_vk_hybrid_fixture_tensor(fx, &Qwen4_Vk_Hybrid_Rng{state = 12}, cfg.vocab_size, shape.width, .Q8_0, -0.2, 0.2)
	fx.weights.output_hc_norm = qwen4_vk_hybrid_fixture_tensor(fx, &Qwen4_Vk_Hybrid_Rng{state = 13}, 1, hidden, .F32, 0.5, 1.5)
	fx.weights.output_hc_down = qwen4_vk_hybrid_fixture_tensor(fx, &Qwen4_Vk_Hybrid_Rng{state = 14}, shape.low_rank, hidden, .Q8_0, -0.1, 0.1)
	fx.weights.output_hc_up = qwen4_vk_hybrid_fixture_tensor(fx, &Qwen4_Vk_Hybrid_Rng{state = 15}, hidden, shape.low_rank, .Q8_0, -0.1, 0.1)

	rng := Qwen4_Vk_Hybrid_Rng{state = 0xB17C4E33}
	for &block, layer_index in fx.weights.blocks {
		if layer_index == 0 {
			block.kind = .Recurrent
		} else {
			block.kind = .Full_Attention
		}
		block.hc_attn_norm = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, hidden, .F32, 0.5, 1.5)
		block.hc_ffn_norm = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, hidden, .F32, 0.5, 1.5)
		block.hc_attn_down_inject = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.low_rank+shape.streams, hidden, .Q8_0, -0.1, 0.1)
		block.hc_ffn_down_inject = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.low_rank+shape.streams, hidden, .Q8_0, -0.1, 0.1)
		block.hc_attn_up = qwen4_vk_hybrid_fixture_tensor(fx, &rng, hidden, shape.low_rank, .Q8_0, -0.1, 0.1)
		block.hc_ffn_up = qwen4_vk_hybrid_fixture_tensor(fx, &rng, hidden, shape.low_rank, .Q8_0, -0.1, 0.1)
		block.ffn_gate_inp = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.experts, shape.width, .F32, -0.1, 0.1)
		block.ffn_gate_inp_shexp = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, shape.width, .F32, -0.1, 0.1)
		block.ffn_gate_exps = qwen4_vk_hybrid_fixture_expert(fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .Q8_0, -0.1, 0.1)
		block.ffn_up_exps = qwen4_vk_hybrid_fixture_expert(fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .Q8_0, -0.1, 0.1)
		block.ffn_down_exps = qwen4_vk_hybrid_fixture_expert(fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, .Q8_0, -0.1, 0.1)
		block.ffn_gate_shexp = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.shared_ff, shape.width, .Q8_0, -0.1, 0.1)
		block.ffn_up_shexp = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.shared_ff, shape.width, .Q8_0, -0.1, 0.1)
		block.ffn_down_shexp = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.width, shape.shared_ff, .Q8_0, -0.1, 0.1)
		if block.kind == .Recurrent {
			block.attn_qkv_gate = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 2*qk_dim+2*v_dim, shape.width, .Q8_0, -0.1, 0.1)
			block.ssm_beta_alpha = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 2*shape.v_heads, shape.width, .Q8_0, -0.1, 0.1)
			block.ssm_out = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.width, v_dim, .Q8_0, -0.1, 0.1)
			block.ssm_conv1d = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 2*inner, cfg.ssm_conv_kernel, .F32, -0.2, 0.2)
			block.ssm_a = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, shape.v_heads, .F32, -1.0, -0.1)
			block.ssm_dt_bias = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, shape.v_heads, .F32, -0.05, 0.05)
			block.ssm_norm = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, shape.ssm_state, .F32, 0.5, 1.5)
		} else {
			block.attn_q = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 2*q_dim, shape.width, .Q8_0, -0.1, 0.1)
			block.attn_k = qwen4_vk_hybrid_fixture_tensor(fx, &rng, kv_dim, shape.width, .Q8_0, -0.1, 0.1)
			block.attn_v = qwen4_vk_hybrid_fixture_tensor(fx, &rng, kv_dim, shape.width, .Q8_0, -0.1, 0.1)
			block.attn_output = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.width, q_dim, .Q8_0, -0.1, 0.1)
			block.attn_q_norm = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, shape.head_dim, .F32, 0.5, 1.5)
			block.attn_k_norm = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, shape.head_dim, .F32, 0.5, 1.5)
			block.indexer_q_proj = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.indexer_heads*shape.indexer_key, shape.width, .Q8_0, -0.1, 0.1)
			block.indexer_k_proj = qwen4_vk_hybrid_fixture_tensor(fx, &rng, shape.indexer_key, shape.width, .Q8_0, -0.1, 0.1)
			block.indexer_q_norm = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, shape.indexer_key, .F32, 0.5, 1.5)
			block.indexer_k_norm = qwen4_vk_hybrid_fixture_tensor(fx, &rng, 1, shape.indexer_key, .F32, 0.5, 1.5)
		}
	}

	state, state_err := qwen4_state_init(&fx.weights, shape.seq)
	if state_err != .None {
		fmt.printfln("batch fixture state init: %s", qwen4_error_string(state_err))
		return false
	}
	fx.state = state
	if scratch_err := cpu.scratch_init(&fx.scratch, hidden); scratch_err != nil {
		return false
	}
	if pool_err := tensor.thread_pool_init(&fx.pool, 2); pool_err != tensor.Pool_Error.None {
		return false
	}
	return true
}

@(private)
qwen4_vk_hybrid_batch_test_executor :: proc(
	t: ^testing.T,
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	executor: ^Qwen4_Vk_Hybrid_Executor,
) -> bool {
	all_experts := fx.cfg.trunk_block_count*fx.shape.experts
	if !qwen4_vk_hybrid_test_init(t, executor, fx, {vram_total_bytes = 1 << 30, slab_limit = all_experts}) {
		return false
	}
	if !testing.expectf(t, executor.trunk_enabled, "synthetic batch fixture must enable the GPU trunk") {
		return false
	}
	// Exact-parity fixtures keep every expert row on the GPU; the prefill CPU
	// share is covered by the dedicated split-policy test.
	executor.prefill_cpu_fixed = true
	executor.prefill_cpu_permille = 0
	return true
}

@(private)
qwen4_vk_hybrid_batch_max_diff :: proc(got, want: []f32) -> f32 {
	worst: f32
	for value, index in got {
		worst = max(worst, math.abs(value-want[index]))
	}
	return worst
}

@(test)
test_qwen4_vk_hybrid_q8_router_parity :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30, slab_limit = 1, quantized_router = true}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !testing.expect_value(t, executor.router_mode, Qwen4_Router_Mode.Q8_0_GPU) {
		return
	}
	testing.expect_value(t, len(executor.router_quantized), 0)
	if !testing.expect_value(t, qwen4_vk_hybrid_bind_trunk(&executor, &fx.state, true), Qwen4_Vk_Hybrid_Error.None) ||
	   !testing.expect_value(t, qwen4_vk_hybrid_batch_ensure(&executor, &fx.state), Qwen4_Vk_Hybrid_Error.None) {
		return
	}

	WIDTH :: QWEN4_VK_HYBRID_BATCH_SHAPE.width
	EXPERTS :: QWEN4_VK_HYBRID_BATCH_SHAPE.experts
	TOP_K :: QWEN4_VK_HYBRID_BATCH_SHAPE.top_k
	TOKENS :: QWEN4_VK_HYBRID_BATCH_MAX_VERIFY+2
	input: [TOKENS*WIDTH]f32
	for &value, index in input {
		code := (index*19+index/WIDTH*41)%251-125
		if index%32 == 0 {
			code = 127
		}
		value = f32(code)/256
	}
	gate, gate_ok := tensor_view_f32(fx.weights.blocks[0].ffn_gate_inp)
	if !testing.expect(t, gate_ok) {
		return
	}
	host, host_err := qwen4_router_cpu_quantized_init(gate, WIDTH, EXPERTS)
	if !testing.expect_value(t, host_err, nil) {
		return
	}
	defer qwen4_router_cpu_quantized_destroy(&host)
	scratch: cpu.Scratch
	if !testing.expect_value(t, cpu.scratch_init(&scratch, WIDTH, TOKENS), nil) {
		return
	}
	defer cpu.scratch_destroy(&scratch)
	ids: [TOKENS*TOP_K]i32
	weights: [TOKENS*TOP_K]f32
	logits: [TOKENS*EXPERTS]f32
	if !testing.expect(t, qwen4_router_cpu_quantized_route_batch(
		&host, input[:], TOKENS, TOP_K, ids[:], weights[:], logits[:], &scratch, &fx.pool,
	)) {
		return
	}

	batch := executor.batch
	token_counts := [3]int{1, 3, TOKENS}
	for tokens in token_counts {
		activation := &batch.ffn_mixed_b
		out_ids := &batch.router_ids_b
		out_weights := &batch.router_weights_b
		if tokens == 1 {
			activation = &executor.trunk_buffers.ffn_mixed
			out_ids = &executor.buffers.selected_ids
			out_weights = &executor.buffers.selected_weights
		}
		bytes := mem.slice_to_bytes(input[:tokens*WIDTH])
		if !testing.expect_value(t, qwen4_vk_hybrid_transfer_dense(&executor, activation, bytes, u64(len(bytes))), Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		cmd, cmd_err := vk.cmd_begin(&executor.ctx)
		if !testing.expect_value(t, cmd_err, vk.Vk_Error.None) {
			return
		}
		defer vk.cmd_cancel(&cmd)
		record_err: Qwen4_Vk_Hybrid_Error
		if tokens == 1 {
			set := executor.layers[0].sets[int(Qwen4_Vk_Hybrid_Dense.Router)]
			record_err = qwen4_vk_hybrid_dispatch_gemv(&executor, &cmd, qwen4_vk_hybrid_router_kernel(&executor, 0), set, EXPERTS, WIDTH, 0)
			vk.cmd_barrier_compute(&cmd)
			qwen4_vk_hybrid_dispatch_route(&executor, &cmd, executor.route_set, 1)
		} else {
			record_err = qwen4_vk_hybrid_batch_record_route(&executor, batch, &cmd, 0, tokens)
		}
		if !testing.expect_value(t, record_err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		vk.cmd_barrier_host_read(&cmd)
		if !testing.expect_value(t, vk.cmd_end_and_submit(&cmd), vk.Vk_Error.None) {
			return
		}
		gpu_ids: [TOKENS*TOP_K]i32
		gpu_weights: [TOKENS*TOP_K]f32
		mem.copy(&gpu_ids[0], out_ids.mapped, tokens*TOP_K*size_of(i32))
		mem.copy(&gpu_weights[0], out_weights.mapped, tokens*TOP_K*size_of(f32))
		for slot in 0 ..< tokens*TOP_K {
			testing.expectf(t, gpu_ids[slot] == ids[slot], "M=%d slot %d GPU expert %d, host %d", tokens, slot, gpu_ids[slot], ids[slot])
			delta := math.abs(gpu_weights[slot]-weights[slot])
			testing.expectf(t, delta <= 1.0e-5, "M=%d slot %d GPU route weight delta %g", tokens, slot, delta)
		}
	}
}

@(test)
test_qwen4_vk_hybrid_rejects_mid_token_retry :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)

	route := &fx.weights.blocks[0].ffn_gate_inp
	// The GPU router keeps ffn_gate_inp in VRAM, so force the host-read path
	// that the nil-ed weight data below makes fail.
	executor.router_mode = .F32_Host
	route_data := route.data
	tokens := [2]i32{5, 9}
	modes := [2]bool{false, true}
	for batched in modes {
		qwen4_state_reset(&fx.state)
		_, start_err := qwen4_vk_hybrid_forward_token(
			&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, 3, 0,
		)
		if !testing.expect_value(t, start_err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		count := executor.counters.tokens
		route.data = nil
		failure: Qwen4_Vk_Hybrid_Error
		if batched {
			_, failure = qwen4_vk_hybrid_verify_batch(&executor, &fx.state, tokens[:], scratch = &fx.scratch, pool = &fx.pool)
		} else {
			_, failure = qwen4_vk_hybrid_forward_token(
				&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, tokens[0], 1,
			)
		}
		route.data = route_data
		testing.expect_value(t, failure, Qwen4_Vk_Hybrid_Error.Unsupported_Weights)
		testing.expect_value(t, executor.counters.tokens, count)
		testing.expect_value(t, fx.state.pos, 1)
		_, retry_err := qwen4_vk_hybrid_forward_token(
			&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, tokens[0], 1,
		)
		testing.expect_value(t, retry_err, Qwen4_Vk_Hybrid_Error.Invalid_Argument)
	}
	qwen4_state_reset(&fx.state)
	_, reset_err := qwen4_vk_hybrid_forward_token(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, 3, 0,
	)
	testing.expect_value(t, reset_err, Qwen4_Vk_Hybrid_Error.None)
}

@test
test_qwen4_vk_hybrid_batch_invalid_arguments :: proc(t: ^testing.T) {
	state: Qwen4_State
	result, err := qwen4_vk_hybrid_verify_batch(nil, &state, []i32{1})
	testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.Invalid_Argument)
	testing.expect_value(t, result.count, 0)
	snap: Qwen4_Vk_Hybrid_Snapshot
	testing.expect_value(t, qwen4_vk_hybrid_snapshot_save(nil, &state, &snap), Qwen4_Vk_Hybrid_Error.Invalid_Argument)
	testing.expect_value(t, qwen4_vk_hybrid_commit_or_rollback(nil, &state, &snap, 0, 0, nil), Qwen4_Vk_Hybrid_Error.Invalid_Argument)
	_, batch_err := qwen4_vk_hybrid_forward_batch(nil, &state, nil, nil, nil, []i32{0}, 0)
	testing.expect_value(t, batch_err, Qwen4_Vk_Hybrid_Error.Invalid_Argument)
	qwen4_vk_hybrid_snapshot_destroy(&snap)
	qwen4_vk_hybrid_snapshot_destroy(&snap)
}

@test
test_qwen4_vk_hybrid_batch_matches_sequential :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx), "batch fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	cfg := &fx.weights.cfg
	vocab := cfg.vocab_size
	hidden := fx.state.hidden
	tokens := [4]i32{3, 5, 9, 17}
	seq_logits := make([]f32, 4*vocab)
	defer delete(seq_logits)
	seq_res := make([]f32, 4*hidden)
	defer delete(seq_res)
	seq_argmax: [4]i32
	qwen4_state_reset(&fx.state)
	for token, index in tokens {
		step_logits, step_err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, token, index)
		if !testing.expectf(t, step_err == .None, "sequential step %d: %s", index, qwen4_vk_hybrid_error_string(step_err)) {
			return
		}
		copy(seq_logits[index*vocab:][:vocab], step_logits)
		copy(seq_res[index*hidden:][:hidden], fx.state.res_hc[:hidden])
		seq_argmax[index] = i32(qwen4_argmax(step_logits))
	}
	qwen4_state_reset(&fx.state)
	batch_logits := make([]f32, 4*vocab)
	defer delete(batch_logits)
	batch_h := make([]f32, 4*hidden)
	defer delete(batch_h)
	result, verify_err := qwen4_vk_hybrid_verify_batch(&executor, &fx.state, tokens[:], batch_logits, batch_h, &fx.scratch, &fx.pool)
	if !testing.expectf(t, verify_err == .None, "verify batch: %s", qwen4_vk_hybrid_error_string(verify_err)) {
		return
	}
	testing.expect_value(t, result.count, 4)
	testing.expect_value(t, fx.state.pos, 4)
	testing.expect_value(t, executor.counters.tokens, u64(2*len(tokens)))
	for index in 0 ..< 4 {
		testing.expect_value(t, result.tokens[index], seq_argmax[index])
		check := qwen4_check_logits(batch_logits[index*vocab:][:vocab], seq_logits[index*vocab:][:vocab])
		testing.expectf(t, check.cosine >= 0.9999, "position %d logits cosine %.9f", index, check.cosine)
		h_cos := qwen4_cosine(batch_h[index*hidden:][:hidden], seq_res[index*hidden:][:hidden])
		testing.expectf(t, h_cos >= 0.9999, "position %d h_trunk cosine %.9f", index, h_cos)
	}
	// Chunked prefill through two forward_batch calls vs token-by-token.
	prompt := [8]i32{1, 2, 3, 5, 8, 13, 21, 34}
	seq_all_logits := make([]f32, len(prompt)*vocab)
	defer delete(seq_all_logits)
	qwen4_state_reset(&fx.state)
	seq_last: []f32
	for token, index in prompt {
		step_logits, step_err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, token, index)
		if !testing.expectf(t, step_err == .None, "prefill sequential step %d failed", index) {
			return
		}
		copy(seq_all_logits[index*vocab:][:vocab], step_logits)
		seq_last = step_logits
	}
	want_logits := make([]f32, vocab)
	defer delete(want_logits)
	copy(want_logits, seq_last)
	want_next := make([]f32, vocab)
	defer delete(want_next)
	next_logits, next_err := qwen4_vk_hybrid_forward_token(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, 7, len(prompt),
	)
	if !testing.expect_value(t, next_err, Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	copy(want_next, next_logits)
	batch_all_logits := make([]f32, len(prompt)*vocab)
	defer delete(batch_all_logits)
	buffer := executor.batch.submit.buffer
	fence := executor.batch.submit.fence
	grouped_recordings: u64
	for low_priority in ([2]bool{false, true}) {
		executor.ctx.low_priority = low_priority
		qwen4_state_reset(&fx.state)
		recordings := executor.batch.submit.reuse_count
		split_recordings := u64(0)
		for slot in executor.batch.split_submits {
			split_recordings += slot.reuse_count
		}
		got_logits, prefill_err := qwen4_vk_hybrid_forward_batch(
			&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:], 0,
			all_logits = batch_all_logits, max_chunk_tokens = 4,
		)
		if !testing.expect_value(t, prefill_err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		testing.expect_value(t, executor.batch.submit.buffer, buffer)
		testing.expect_value(t, executor.batch.submit.fence, fence)
		prefill_recordings := executor.batch.submit.reuse_count - recordings
		split_used := u64(0)
		for slot in executor.batch.split_submits {
			split_used += slot.reuse_count
		}
		split_used -= split_recordings
		// One submission per layer and head per chunk would be this many.
		grouped_recordings = u64(2*(cfg.trunk_block_count+1))
		if low_priority {
			testing.expectf(t, prefill_recordings+split_used > grouped_recordings, "Balanced prefill must split dense submissions")
			testing.expectf(t, split_used > 0, "Balanced prefill must rotate across split_submit instead of self-fencing")
		} else {
			// Performance scoring prefill splits too, so token-sliced QSA work
			// never shares one long submission.
			testing.expectf(t, prefill_recordings+split_used > grouped_recordings, "Performance scoring prefill must split dense submissions")
			testing.expectf(t, split_used > 0, "Performance scoring prefill must rotate across split_submit")
		}
		testing.expect_value(t, qwen4_vk_hybrid_batch_max_diff(got_logits, batch_all_logits[(len(prompt)-1)*vocab:]), 0)
		for index in 0 ..< len(prompt) {
			row_check := qwen4_check_logits(
				batch_all_logits[index*vocab:][:vocab],
				seq_all_logits[index*vocab:][:vocab],
			)
			testing.expectf(t, row_check.cosine >= 0.9999, "all logits position %d cosine %.9f", index, row_check.cosine)
		}
		check := qwen4_check_logits(got_logits, want_logits)
		testing.expectf(t, check.cosine >= 0.9999, "chunked prefill cosine %.9f", check.cosine)
		testing.expect_value(t, check.argmax, check.want_argmax)
		testing.expect_value(t, fx.state.pos, 8)
		got_next, decode_err := qwen4_vk_hybrid_forward_token(
			&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, 7, len(prompt),
		)
		if testing.expect_value(t, decode_err, Qwen4_Vk_Hybrid_Error.None) {
			followup := qwen4_check_logits(got_next, want_next)
			testing.expectf(t, followup.cosine >= 0.9999, "decode after prefill cosine %.9f", followup.cosine)
			testing.expect_value(t, followup.argmax, followup.want_argmax)
		}
	}

	executor.ctx.low_priority = false
	qwen4_state_reset(&fx.state)
	split_recordings := u64(0)
	for slot in executor.batch.split_submits {
		split_recordings += slot.reuse_count
	}
	got_logits, prefill_err := qwen4_vk_hybrid_forward_batch(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:], 0, max_chunk_tokens = 4,
	)
	if testing.expect_value(t, prefill_err, Qwen4_Vk_Hybrid_Error.None) {
		split_after := u64(0)
		for slot in executor.batch.split_submits {
			split_after += slot.reuse_count
		}
		testing.expect(t, split_after > split_recordings)
		check := qwen4_check_logits(got_logits, want_logits)
		testing.expectf(t, check.cosine >= 0.9999, "split prefill cosine %.9f", check.cosine)
		testing.expect_value(t, check.argmax, check.want_argmax)
	}
}

@(test)
test_qwen4_vk_hybrid_batch_resident_experts_and_fences :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	shape := fx.shape
	rng := Qwen4_Vk_Hybrid_Rng{state = 0xBA7C_4ED0}
	for &block in fx.weights.blocks {
		block.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ4_XS)
		block.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ4_XS)
		block.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, .Q5_K)
	}
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	prompt := [?]i32{1, 2, 3, 5, 8, 13, 21, 34}
	_, prefill_err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:], 0, false)
	if !testing.expect_value(t, prefill_err, Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
	snap: Qwen4_Vk_Hybrid_Snapshot
	if !testing.expect_value(t, qwen4_vk_hybrid_snapshot_init(&snap, &executor, &fx.state), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	defer qwen4_vk_hybrid_snapshot_destroy(&snap)
	if !testing.expect_value(t, qwen4_vk_hybrid_snapshot_save(&executor, &fx.state, &snap), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	tokens := [?]i32{4, 8, 11, 19, 23}
	want := make([]f32, len(tokens)*shape.vocab)
	defer delete(want)
	executor.batched_experts = false
	_, want_err := qwen4_vk_hybrid_verify_batch(&executor, &fx.state, tokens[:], want, scratch = &fx.scratch, pool = &fx.pool)
	if !testing.expect_value(t, want_err, Qwen4_Vk_Hybrid_Error.None) ||
	   !testing.expect_value(t, qwen4_vk_hybrid_snapshot_restore(&executor, &fx.state, &snap), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	executor.batched_experts = true
	got := make([]f32, len(want))
	defer delete(got)
	submissions, dispatches: vk.Latency_Histogram
	metrics := vk.Metrics{submissions = &submissions, dispatches = &dispatches}
	executor.ctx.metrics = &metrics
	defer {
		executor.ctx.metrics = nil
		vk.metrics_destroy(&executor.ctx, &metrics)
	}
	before := executor.counters.batched_blocks
	_, got_err := qwen4_vk_hybrid_verify_batch(&executor, &fx.state, tokens[:], got, scratch = &fx.scratch, pool = &fx.pool)
	if !testing.expect_value(t, got_err, Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	testing.expect(t, executor.counters.batched_blocks > before)
	if executor.ctx.caps.timeline_semaphore {
		testing.expect_value(t, metrics.step.fence_waits, u64(1))
		testing.expect_value(t, metrics.step.submits, u64(fx.cfg.trunk_block_count+1))
		testing.expect(t, metrics.step.untimed_dispatches >= u64(2*len(executor.batch.batched_sets)*fx.cfg.trunk_block_count))
	} else {
		testing.expect_value(t, metrics.step.fence_waits, u64(fx.cfg.trunk_block_count+1))
	}
	for index in 0 ..< len(tokens) {
		row := index*shape.vocab
		check := qwen4_check_logits(got[row:][:shape.vocab], want[row:][:shape.vocab])
		testing.expectf(t, check.cosine >= 0.99999, "row %d cosine %.9f", index, check.cosine)
	}
}

@(test)
test_qwen4_vk_verify_graph_mixed_residency :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	shape := fx.shape
	rng := Qwen4_Vk_Hybrid_Rng{state = 0x1245ab13}
	for &block in fx.weights.blocks {
		block.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .Q4_K)
		block.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .Q4_K)
		block.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, .Q5_K)
		mem.zero(raw_data(block.ffn_gate_inp.data), len(block.ffn_gate_inp.data))
	}
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30, slab_limit = 3}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !executor.ctx.caps.timeline_semaphore {
		fmt.println("skipping verify graph test: timeline semaphores unavailable")
		return
	}
	placements := [?][2]int{{0, 0}, {1, 0}, {1, 1}}
	for placement, slab in placements {
		layer, expert := placement[0], placement[1]
		if !testing.expect_value(t, qwen4_vk_hybrid_upload_expert(&executor, layer, expert, slab), Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		residency_place_expert(&executor.residency, slab, layer, expert)
	}
	qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
	snaps: [2]Qwen4_Vk_Hybrid_Snapshot
	defer for &snap in snaps {
		qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
	}
	for &snap in snaps {
		if !testing.expect_value(t, qwen4_vk_hybrid_snapshot_init(&snap, &executor, &fx.state), Qwen4_Vk_Hybrid_Error.None) {
			return
		}
	}
	tokens := [?]i32{5, 9, 3, 12, 4, 8, 11, 19, 23, 29, 31, 2, 7, 3}
	windows := [?]int{4, 4, 3, 3}
	want := make([]f32, len(tokens)*shape.vocab)
	defer delete(want)
	want_res := make([]f32, len(tokens)*fx.state.hidden)
	defer delete(want_res)
	executor.ctx.caps.timeline_semaphore = false
	pos := 0
	for count in windows {
		_, err := qwen4_vk_hybrid_verify_batch(
			&executor, &fx.state, tokens[pos:][:count],
			want[pos*shape.vocab:][:count*shape.vocab], want_res[pos*fx.state.hidden:][:count*fx.state.hidden],
			&fx.scratch, &fx.pool, &snaps[0],
		)
		if !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		pos += count
	}
	qwen4_state_reset(&fx.state)
	executor.ctx.caps.timeline_semaphore = true
	before := executor.counters
	want_ppl, got_ppl: Perplexity_Acc
	total_kld: f64
	pos = 0
	for count, round in windows {
		got: [4*QWEN4_VK_HYBRID_BATCH_SHAPE.vocab]f32
		got_res: [4*QWEN4_VK_HYBRID_BATCH_SHAPE.width*QWEN4_VK_HYBRID_BATCH_SHAPE.streams]f32
		snap := &snaps[round == len(windows)-1 ? 1 : 0]
		result, err := qwen4_vk_hybrid_verify_batch(
			&executor, &fx.state, tokens[pos:][:count], got[:count*shape.vocab], got_res[:count*fx.state.hidden],
			&fx.scratch, &fx.pool, snap,
		)
		if !testing.expectf(t, err == .None, "graph verify round %d: %v (%v)", round, err, executor.last_vk_error) {
			return
		}
		for token in 0 ..< count {
			row := got[token*shape.vocab:][:shape.vocab]
			ref := want[(pos+token)*shape.vocab:][:shape.vocab]
			testing.expect_value(t, result.tokens[token], i32(qwen4_batch_argmax(ref)))
			qwen4_verify_expect_logits(t, row, ref, count, token)
			if pos+token+1 < len(tokens) {
				want_loss, got_loss, kld := qwen4_spec_quality_row(ref, row, tokens[pos+token+1])
				add(&want_ppl, want_loss)
				add(&got_ppl, got_loss)
				total_kld += kld
			}
			qwen4_verify_expect_close(t,
				got_res[token*fx.state.hidden:][:fx.state.hidden],
				want_res[(pos+token)*fx.state.hidden:][:fx.state.hidden], count, token, "residual")
		}
		pos += count
	}
	relative_ppl := ppl(&got_ppl)/ppl(&want_ppl)-1
	mean_kld := total_kld/f64(len(tokens)-1)
	testing.expectf(t, math.abs(relative_ppl) <= 1e-3, "relative PPL difference: %g", relative_ppl)
	testing.expectf(t, math.abs(mean_kld) <= 1e-5, "mean KL divergence: %g", mean_kld)
	graph := &executor.batch.verify_graph
	if !testing.expect_value(t, graph.ready_value, u64(len(windows)*fx.cfg.trunk_block_count)) {
		return
	}
	testing.expect_value(t, executor.counters.gpu_experts-before.gpu_experts, u64(len(tokens)*len(placements)))
	testing.expect_value(t, executor.counters.cpu_experts-before.cpu_experts, u64(len(tokens)))
	testing.expect_value(t, graph.layers[0].route.reuse_count, u64(3))
	testing.expect_value(t, graph.layers[1].route.reuse_count, u64(len(windows)))
	for &layer in graph.layers {
		testing.expect_value(t, layer.experts.reuse_count, u64(2))
	}
}

@(test)
test_qwen4_vk_verify_graph_mixed_rows_m2_m5 :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	shape := fx.shape
	rng := Qwen4_Vk_Hybrid_Rng{state = 0x1245ab13}
	for &block in fx.weights.blocks {
		block.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .Q4_K)
		block.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .Q4_K)
		block.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, .Q5_K)
		mem.zero(raw_data(block.ffn_gate_inp.data), len(block.ffn_gate_inp.data))
	}
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30, slab_limit = 3}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !executor.ctx.caps.timeline_semaphore {
		fmt.println("skipping verify graph test: timeline semaphores unavailable")
		return
	}
	placements := [?][2]int{{0, 0}, {1, 0}, {1, 1}}
	for placement, slab in placements {
		layer, expert := placement[0], placement[1]
		if !testing.expect_value(t, qwen4_vk_hybrid_upload_expert(&executor, layer, expert, slab), Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		residency_place_expert(&executor.residency, slab, layer, expert)
	}
	qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
	tokens := [?]i32{5, 9, 3, 12, 4, 8, 11, 19, 23, 29, 31, 2, 7, 3}
	windows := [?]int{2, 3, 4, 5}
	want := make([]f32, len(tokens)*shape.vocab)
	defer delete(want)
	want_res := make([]f32, len(tokens)*fx.state.hidden)
	defer delete(want_res)
	want_tokens: [14]i32
	executor.ctx.caps.timeline_semaphore = false
	pos := 0
	for count in windows {
		result, err := qwen4_vk_hybrid_verify_batch(
			&executor, &fx.state, tokens[pos:][:count],
			want[pos*shape.vocab:][:count*shape.vocab], want_res[pos*fx.state.hidden:][:count*fx.state.hidden],
			&fx.scratch, &fx.pool,
		)
		if !testing.expectf(t, err == .None, "fallback M=%d: %v (%v)", count, err, executor.last_vk_error) {
			return
		}
		for token in 0 ..< count {
			want_tokens[pos+token] = result.tokens[token]
		}
		pos += count
	}
	qwen4_state_reset(&fx.state)
	executor.ctx.caps.timeline_semaphore = true
	before := executor.counters
	pos = 0
	for count, round in windows {
		got: [5*QWEN4_VK_HYBRID_BATCH_SHAPE.vocab]f32
		got_res: [5*QWEN4_VK_HYBRID_BATCH_SHAPE.width*QWEN4_VK_HYBRID_BATCH_SHAPE.streams]f32
		result, err := qwen4_vk_hybrid_verify_batch(
			&executor, &fx.state, tokens[pos:][:count], got[:count*shape.vocab], got_res[:count*fx.state.hidden],
			&fx.scratch, &fx.pool,
		)
		if !testing.expectf(t, err == .None, "graph M=%d round %d: %v (%v)", count, round, err, executor.last_vk_error) {
			return
		}
		for token in 0 ..< count {
			testing.expect_value(t, result.tokens[token], want_tokens[pos+token])
			row := got[token*shape.vocab:][:shape.vocab]
			ref := want[(pos+token)*shape.vocab:][:shape.vocab]
			qwen4_verify_expect_logits(t, row, ref, count, token)
			qwen4_verify_expect_close(t,
				got_res[token*fx.state.hidden:][:fx.state.hidden],
				want_res[(pos+token)*fx.state.hidden:][:fx.state.hidden], count, token, "residual")
		}
		pos += count
	}
	graph := &executor.batch.verify_graph
	if !testing.expect_value(t, graph.ready_value, u64(len(windows)*fx.cfg.trunk_block_count)) {
		return
	}
	testing.expect_value(t, executor.counters.gpu_experts-before.gpu_experts, u64(len(tokens)*len(placements)))
	testing.expect_value(t, executor.counters.cpu_experts-before.cpu_experts, u64(len(tokens)))

	// Reuse the verify graph and snapshot across partial-accept rollbacks of
	// the M=5 mixed window.
	prefix := tokens[:4]
	verify_tokens := tokens[4:9]
	next_token: i32 = 27
	vocab := shape.vocab
	snap: Qwen4_Vk_Hybrid_Snapshot
	if !testing.expect_value(t, qwen4_vk_hybrid_snapshot_init(&snap, &executor, &fx.state), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	defer qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
	for accepted in ([]int{0, 2, 4}) {
		qwen4_state_reset(&fx.state)
		if _, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prefix, 0, false); !testing.expectf(t, err == .None, "accepted %d prefix: %v", accepted, err) {
			return
		}
		if accepted > 0 {
			if _, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, verify_tokens[:accepted], 4, false); !testing.expectf(t, err == .None, "accepted %d replay: %v", accepted, err) {
				return
			}
		}
		clean_logits, clean_err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, next_token, 4+accepted)
		if !testing.expectf(t, clean_err == .None, "accepted %d clean next: %v", accepted, clean_err) {
			return
		}
		want_logits := make([]f32, vocab)
		copy(want_logits, clean_logits)
		qwen4_state_reset(&fx.state)
		if _, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prefix, 0, false); !testing.expectf(t, err == .None, "accepted %d rollback prefix: %v", accepted, err) {
			delete(want_logits)
			return
		}
		if save_err := qwen4_vk_hybrid_snapshot_save(&executor, &fx.state, &snap); !testing.expectf(t, save_err == .None, "accepted %d save: %v", accepted, save_err) {
			delete(want_logits)
			return
		}
		verify_snap: ^Qwen4_Vk_Hybrid_Snapshot = nil
		if accepted > 0 {
			verify_snap = &snap
		}
		result, err := qwen4_vk_hybrid_verify_batch(&executor, &fx.state, verify_tokens, nil, nil, &fx.scratch, &fx.pool, verify_snap)
		if !testing.expectf(t, err == .None, "accepted %d verify: %v", accepted, err) || !testing.expect_value(t, result.count, 5) {
			delete(want_logits)
			return
		}
		if commit_err := qwen4_vk_hybrid_commit_or_rollback(&executor, &fx.state, &snap, 4, accepted, verify_tokens, &fx.scratch, &fx.pool); !testing.expectf(t, commit_err == .None, "accepted %d commit: %v", accepted, commit_err) {
			delete(want_logits)
			return
		}
		testing.expect_value(t, fx.state.pos, 4+accepted)
		got_logits, got_err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, next_token, 4+accepted)
		if !testing.expectf(t, got_err == .None, "accepted %d next: %v", accepted, got_err) {
			delete(want_logits)
			return
		}
		worst := qwen4_vk_hybrid_batch_max_diff(got_logits, want_logits)
		testing.expectf(t, worst <= 1.0e-5, "accepted %d rollback max diff %g", accepted, worst)
		testing.expect_value(t, qwen4_argmax(got_logits), qwen4_argmax(want_logits))
		delete(want_logits)
	}
}

@(test)
test_qwen4_vk_verify_graph_all_gpu_m5 :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	shape := fx.shape
	rng := Qwen4_Vk_Hybrid_Rng{state = 0x1245ab13}
	for &block in fx.weights.blocks {
		block.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .Q4_K)
		block.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .Q4_K)
		block.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, .Q5_K)
		mem.zero(raw_data(block.ffn_gate_inp.data), len(block.ffn_gate_inp.data))
	}
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !executor.ctx.caps.timeline_semaphore {
		fmt.println("skipping verify graph test: timeline semaphores unavailable")
		return
	}
	if !qwen4_vk_hybrid_test_make_resident(t, &executor) {
		return
	}
	tokens := [5]i32{5, 9, 3, 12, 4}
	want := make([]f32, 5*shape.vocab)
	defer delete(want)
	want_res := make([]f32, 5*fx.state.hidden)
	defer delete(want_res)
	want_tokens: [5]i32
	executor.ctx.caps.timeline_semaphore = false
	result, err := qwen4_vk_hybrid_verify_batch(&executor, &fx.state, tokens[:], want, want_res, &fx.scratch, &fx.pool)
	if !testing.expectf(t, err == .None, "all-GPU fallback M=5: %v (%v)", err, executor.last_vk_error) {
		return
	}
	copy(want_tokens[:], result.tokens[:])
	qwen4_state_reset(&fx.state)
	executor.ctx.caps.timeline_semaphore = true
	before := executor.counters
	got := make([]f32, 5*shape.vocab)
	defer delete(got)
	got_res := make([]f32, 5*fx.state.hidden)
	defer delete(got_res)
	result, err = qwen4_vk_hybrid_verify_batch(&executor, &fx.state, tokens[:], got, got_res, &fx.scratch, &fx.pool)
	if !testing.expectf(t, err == .None, "all-GPU graph M=5: %v (%v)", err, executor.last_vk_error) {
		return
	}
	for token in 0 ..< 5 {
		testing.expect_value(t, result.tokens[token], want_tokens[token])
		qwen4_verify_expect_logits(t, got[token*shape.vocab:][:shape.vocab], want[token*shape.vocab:][:shape.vocab], 5, token)
		qwen4_verify_expect_close(t,
			got_res[token*fx.state.hidden:][:fx.state.hidden],
			want_res[token*fx.state.hidden:][:fx.state.hidden], 5, token, "residual")
	}
	testing.expect_value(t, executor.counters.cpu_experts-before.cpu_experts, u64(0))
	testing.expect_value(t, executor.counters.gpu_experts-before.gpu_experts,
		u64(5*shape.top_k*fx.cfg.trunk_block_count))
}

// test_qwen4_vk_hybrid_batch_prefill_promotes_resident checks that a prefill
// chunk fills L1 from its own routing: a cold executor must promote its active
// experts, upload exactly those it promoted, and then run them on the GPU
// without changing a byte of the output.
@(test)
test_qwen4_vk_hybrid_batch_prefill_promotes_resident :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx), "batch fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	all_experts := fx.cfg.trunk_block_count*fx.shape.experts
	vocab := fx.weights.cfg.vocab_size
	prompt := [12]i32{1, 2, 3, 5, 8, 13, 21, 34, 55, 4, 7, 11}

	// Reference: the M=1 driver promotes and uploads the prompt's experts
	// through `qwen4_vk_hybrid_plan_routes`, then the batched prefill runs on
	// that placement, the path batch forwards took before resident prefill.
	reference: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &reference) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&reference)
	reference.residency.promote_min_hits = 1
	qwen4_state_reset(&fx.state)
	if _, warm_err := qwen4_vk_hybrid_forward_tokens(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &reference, prompt[:], 0); !testing.expectf(t, warm_err == .None, "warmup: %s", qwen4_vk_hybrid_error_string(warm_err)) {
		return
	}
	qwen4_state_reset(&fx.state)
	reference_logits, reference_err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &reference, prompt[:], 0, true)
	if !testing.expectf(t, reference_err == .None, "reference prefill: %s", qwen4_vk_hybrid_error_string(reference_err)) {
		return
	}
	reference_stats := qwen4_vk_hybrid_stats(&reference)
	want := make([]f32, vocab)
	defer delete(want)
	copy(want, reference_logits)

	// Promoted path: a cold executor has every slab empty, so the chunk has to
	// promote its own hot experts and upload them before the expert submission
	// reads the slabs.
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	executor.residency.promote_min_hits = 1
	qwen4_state_reset(&fx.state)
	counters_before := qwen4_vk_hybrid_counters(&executor)
	stats_before := qwen4_vk_hybrid_stats(&executor)
	output, prefill_err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:], 0, true)
	if !testing.expectf(t, prefill_err == .None, "prefill: %s", qwen4_vk_hybrid_error_string(prefill_err)) {
		return
	}
	counters := qwen4_vk_hybrid_counters(&executor)
	stats := qwen4_vk_hybrid_stats(&executor)
	gpu_experts := int(counters.gpu_experts-counters_before.gpu_experts)
	promotions := int(stats.promotions-stats_before.promotions)
	uploads := int(counters.uploads-counters_before.uploads)
	testing.expectf(t, gpu_experts > 0, "prefill must run resident experts on the GPU")
	testing.expectf(t, promotions > 0, "a cold prefill chunk must promote its hot experts")
	testing.expectf(t, uploads == promotions, "uploads %d do not match %d promotions", uploads, promotions)
	// With enough slabs for every expert the two runs dispatch the same GPU
	// work, so the outputs must agree byte for byte; a missing or stale upload
	// would read the evicted occupant's weights here instead.
	testing.expect_value(t, stats.used_slabs, all_experts)
	testing.expect_value(t, reference_stats.used_slabs, all_experts)
	testing.expect_value(t, mem.compare(mem.slice_to_bytes(want), mem.slice_to_bytes(output)), 0)
}

// test_qwen4_vk_hybrid_batch_offload_split_accounts checks the third MoE tier of
// `qwen4_vk_hybrid_batch_moe_split`: a non-resident bucket with at least
// as many entries as the active cutoff (32, or less over a dedicated SDMA
// transfer queue) becomes an offload bucket (counted on the GPU tier), a
// smaller one keeps the CPU tier, and turning the tier off leaves exactly the
// offloaded entries back on the CPU. Both policies are then applied to the
// same routes: SDMA streams from its own cutoff and ignores the staging cap,
// the compute-queue fallback keeps the 32-row cutoff and the cap.
@(test)
test_qwen4_vk_hybrid_batch_offload_split_accounts :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx), "batch fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	// Frozen and cold: no expert owns a slab, so every bucket is a miss and the
	// split alone decides where it runs.
	qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
	// The original split contract is the pinned all-offload policy; the CPU
	// balance is covered separately below.
	executor.prefill_cpu_fixed = true
	executor.prefill_cpu_permille = 0
	// One short chunk builds the batch workspace and binds the trunk; the
	// routes below replace its routing, and a frozen cold executor leaves every
	// slab empty either way.
	warmup := [4]i32{1, 2, 3, 4}
	if _, warm_err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, warmup[:], 0, true); !testing.expectf(t, warm_err == .None, "warmup: %s", qwen4_vk_hybrid_error_string(warm_err)) {
		return
	}
	qwen4_state_reset(&fx.state)
	batch := executor.batch
	if !testing.expectf(t, batch.offload_slots > 0, "a slotted executor must keep offload staging") {
		return
	}
	cfg := &fx.weights.cfg
	top_k := cfg.expert_used_count
	block := &fx.weights.blocks[0]
	gate_k, _ := qwen4_vk_hybrid_dtype_kernel(block.ffn_gate_exps.dtype)
	up_k, _ := qwen4_vk_hybrid_dtype_kernel(block.ffn_up_exps.dtype)
	down_k, _ := qwen4_vk_hybrid_dtype_kernel(block.ffn_down_exps.dtype)
	min_entries := qwen4_vk_hybrid_batch_offload_min_entries(gate_k, up_k, down_k, qwen4_vk_hybrid_batch_sdma_active(batch), true)
	tokens := min_entries
	ids := make([]i32, tokens*top_k)
	defer delete(ids)
	weights := make([]f32, tokens*top_k)
	defer delete(weights)
	// Two experts, half the assignments each: both buckets land exactly on the
	// threshold, so both offload.
	build := proc(batch: ^Qwen4_Vk_Hybrid_Batch, tokens, top_k: int, ids: []i32, weights: []f32) -> bool {
		for token in 0 ..< tokens {
			for slot in 0 ..< top_k {
				ids[token*top_k+slot] = i32(slot%2)
				weights[token*top_k+slot] = 1.0
			}
		}
		return qwen4_batch_routes_build(&batch.routes, tokens, ids[:tokens*top_k], weights[:tokens*top_k])
	}
	if !testing.expect(t, build(batch, tokens, top_k, ids, weights), "routes must build") {
		return
	}
	gpu_on, cpu_on, split_err := qwen4_vk_hybrid_batch_moe_split(&executor, batch, 0, true)
	if !testing.expectf(t, split_err == .None, "split: %s", qwen4_vk_hybrid_error_string(split_err)) {
		return
	}
	testing.expect_value(t, len(batch.routes.offload_buckets), 2)
	testing.expect_value(t, cpu_on, 0)
	testing.expect_value(t, gpu_on, tokens*top_k)
	offloaded := 0
	for bucket in batch.routes.offload_buckets {
		testing.expectf(t, int(bucket.count) >= min_entries, "offloaded bucket of %d entries is below the threshold %d", bucket.count, min_entries)
		testing.expect_value(t, int(bucket.slab_index), -1)
		offloaded += int(bucket.count)
	}
	// Without the tier the same routes put every entry back on the CPU, so the
	// CPU count drops by exactly the offloaded entries.
	slots := batch.offload_slots
	batch.offload_slots = 0
	gpu_off, cpu_off, off_split_err := qwen4_vk_hybrid_batch_moe_split(&executor, batch, 0, true)
	batch.offload_slots = slots
	if !testing.expectf(t, off_split_err == .None, "split with the tier off: %s", qwen4_vk_hybrid_error_string(off_split_err)) {
		return
	}
	testing.expect_value(t, len(batch.routes.offload_buckets), 0)
	testing.expect_value(t, gpu_off, 0)
	testing.expect_value(t, cpu_off-cpu_on, offloaded)
	testing.expect_value(t, gpu_on-gpu_off, offloaded)
	// One entry short of the threshold changes nothing: the buckets stay on the
	// CPU tier.
	tokens = min_entries-1
	if !testing.expect(t, build(batch, tokens, top_k, ids, weights), "small routes must build") {
		return
	}
	small_gpu, small_cpu, small_err := qwen4_vk_hybrid_batch_moe_split(&executor, batch, 0, true)
	if !testing.expectf(t, small_err == .None, "small split: %s", qwen4_vk_hybrid_error_string(small_err)) {
		return
	}
	testing.expect_value(t, len(batch.routes.offload_buckets), 0)
	testing.expect_value(t, small_gpu, 0)
	testing.expect_value(t, small_cpu, tokens*top_k)


	// The same routes under both placement policies. Once a transfer stream
	// exists, `dedicated` is what separates the two policies, so flipping it
	// selects one on any device. A device without a transfer stream only has
	// the fallback.
	stream_active := vk.transfer_stream_active(&batch.offload_stream)
	stream_dedicated := batch.offload_stream.dedicated
	defer batch.offload_stream.dedicated = stream_dedicated
	full_slots := batch.offload_slots
	defer batch.offload_slots = full_slots
	sdma_rows := qwen4_vk_hybrid_batch_offload_min_entries(gate_k, up_k, down_k, true, true)
	cutoff_rows := QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES
	wide_ids := make([]i32, cutoff_rows*top_k)
	defer delete(wide_ids)
	wide_weights := make([]f32, cutoff_rows*top_k)
	defer delete(wide_weights)
	Case :: struct {rows, slots, offloaded: int}
	policies := [2]bool{true, false}
	for sdma in policies {
		if sdma && !stream_active {
			continue
		}
		label := sdma ? "sdma" : "fallback"
		batch.offload_stream.dedicated = sdma
		testing.expect_value(t, qwen4_vk_hybrid_batch_sdma_active(batch), sdma)
		// Each bucket holds `rows` entries. `slots` of 0 keeps the executor's
		// own staging slots. SDMA streams both experts from its own cutoff and
		// ignores the slot cap; the fallback streams nothing below 32 rows and
		// then only as many experts as there are staging slots.
		cases := [?]Case{
			{sdma_rows, 0, sdma ? 2 : 0},
			{cutoff_rows - 1, 0, sdma ? 2 : 0},
			{cutoff_rows, 0, 2},
			{cutoff_rows, 1, sdma ? 2 : 1},
		}
		for c in cases {
			batch.offload_slots = c.slots > 0 ? c.slots : full_slots
			if !testing.expectf(t, build(batch, c.rows, top_k, wide_ids, wide_weights), "%s routes of %d rows must build", label, c.rows) {
				continue
			}
			gpu, cpu, err := qwen4_vk_hybrid_batch_moe_split(&executor, batch, 0, true)
			if !testing.expectf(t, err == .None, "%s split at %d rows: %s", label, c.rows, qwen4_vk_hybrid_error_string(err)) {
				continue
			}
			testing.expectf(t,
				len(batch.routes.offload_buckets) == c.offloaded &&
				gpu == c.rows*c.offloaded && cpu == c.rows*(2-c.offloaded),
				"%s rows=%d slots=%d: %d offloaded, gpu %d, cpu %d; want %d offloaded, gpu %d, cpu %d",
				label, c.rows, batch.offload_slots,
				len(batch.routes.offload_buckets), gpu, cpu,
				c.offloaded, c.rows*c.offloaded, c.rows*(2-c.offloaded))
		}
	}

	// A pinned half share keeps the largest bucket on the offload tier (a bucket
	// is indivisible, so the first one may overshoot the row budget) and moves
	// the next one to the CPU. This exercises the split decision without relying
	// on the timing feedback.
	if stream_active {
		batch.offload_stream.dedicated = true
		executor.prefill_cpu_permille = 500
		rows := cutoff_rows
		if !testing.expect(t, build(batch, rows, top_k, wide_ids, wide_weights), "half-share routes must build") {
			return
		}
		half_gpu, half_cpu, half_err := qwen4_vk_hybrid_batch_moe_split(&executor, batch, 0, true)
		if testing.expectf(t, half_err == .None, "half-share split: %s", qwen4_vk_hybrid_error_string(half_err)) {
			testing.expect_value(t, len(batch.routes.offload_buckets), 1)
			testing.expect_value(t, len(batch.routes.cpu_buckets), 1)
			testing.expect_value(t, half_gpu, rows)
			testing.expect_value(t, half_cpu, rows)
			testing.expect_value(t, int(batch.prefill_offload_rows), rows)
			testing.expect_value(t, int(batch.prefill_cpu_policy_rows), rows)
		}
	}
}

// test_qwen4_vk_hybrid_batch_offload_matches_resident checks that the offload
// tier computes what the resident tier computes: the same buckets run from a
// scratch slab staged out of host memory as from a promoted slab, byte for byte.
@(test)
test_qwen4_vk_hybrid_batch_offload_matches_resident :: proc(t: ^testing.T) {
	// Every token visits every expert. Each bucket reaches the offload
	// threshold and six buckets wrap the two staging regions within one layer.
	shape := QWEN4_VK_HYBRID_BATCH_SHAPE
	shape.experts = 6
	shape.top_k = 6
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx, shape), "batch fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	all_experts := fx.cfg.trunk_block_count*shape.experts
	vocab := fx.weights.cfg.vocab_size
	prompt: [32]i32
	for &token, index in prompt {
		token = i32(index%7+1)
	}

	// Resident reference: a cold chunk promotes its active experts into slabs
	// and runs every bucket from there.
	resident: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &resident) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&resident)
	resident.residency.promote_min_hits = 1
	qwen4_state_reset(&fx.state)
	want_output, resident_err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &resident, prompt[:], 0, true)
	if !testing.expectf(t, resident_err == .None, "resident prefill: %s", qwen4_vk_hybrid_error_string(resident_err)) {
		return
	}
	resident_stats := qwen4_vk_hybrid_stats(&resident)
	testing.expect_value(t, resident_stats.used_slabs, all_experts)
	want := make([]f32, vocab)
	defer delete(want)
	copy(want, want_output)
	non_zero := false
	for value in want {
		if value != 0 {
			non_zero = true
			break
		}
	}
	if !testing.expectf(t, non_zero, "the reference prefill must produce real logits") {
		return
	}

	// Offload: a frozen cold executor owns no slab, so the same buckets have to
	// stage their experts into the scratch slab instead.
	offload: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &offload) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&offload)
	qwen4_vk_hybrid_set_freeze_promotions(&offload, true)
	qwen4_state_reset(&fx.state)
	counters_before := qwen4_vk_hybrid_counters(&offload)
	got_output, offload_err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &offload, prompt[:], 0, true)
	if !testing.expectf(t, offload_err == .None, "offload prefill: %s", qwen4_vk_hybrid_error_string(offload_err)) {
		return
	}
	counters := qwen4_vk_hybrid_counters(&offload)
	offload_stats := qwen4_vk_hybrid_stats(&offload)
	gpu_experts := int(counters.gpu_experts-counters_before.gpu_experts)
	cpu_experts := int(counters.cpu_experts-counters_before.cpu_experts)
	testing.expect_value(t, offload_stats.used_slabs, 0)
	testing.expect_value(t, cpu_experts, 0)
	testing.expect_value(t, gpu_experts, len(prompt)*shape.top_k*fx.cfg.trunk_block_count)
	testing.expect_value(t, offload.batch.expert_submits[0].reuse_count, u64(2*fx.cfg.trunk_block_count))
	testing.expect_value(t, offload.batch.expert_submits[1].reuse_count, u64(2*fx.cfg.trunk_block_count))
	testing.expect(t, !offload.batch.expert_submits[0].in_flight && !offload.batch.expert_submits[1].in_flight)
	testing.expect_value(t, mem.compare(mem.slice_to_bytes(want), mem.slice_to_bytes(got_output)), 0)
}

@test
test_qwen4_vk_hybrid_batch_rollback_exact :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx), "batch fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
	prefix := [4]i32{6, 10, 15, 22}
	verify_tokens := [4]i32{3, 7, 11, 19}
	next_token: i32 = 27
	vocab := fx.weights.cfg.vocab_size
	for accepted in 0 ..= 3 {
		// Clean branch: prefix + accepted prefix, then the next token.
		qwen4_state_reset(&fx.state)
		if _, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prefix[:], 0, false); !testing.expectf(t, err == .None, "accepted %d clean prefix: %s", accepted, qwen4_vk_hybrid_error_string(err)) {
			return
		}
		if accepted > 0 {
			if _, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, verify_tokens[:accepted], 4, false); !testing.expectf(t, err == .None, "accepted %d clean replay: %s", accepted, qwen4_vk_hybrid_error_string(err)) {
				return
			}
		}
		clean_logits, clean_err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, next_token, 4+accepted)
		if !testing.expectf(t, clean_err == .None, "accepted %d clean next: %s", accepted, qwen4_vk_hybrid_error_string(clean_err)) {
			return
		}
		want := make([]f32, vocab)
		copy(want, clean_logits)
		// Rollback branch: prefix, snapshot, verify all four, roll back.
		qwen4_state_reset(&fx.state)
		if _, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prefix[:], 0, false); !testing.expectf(t, err == .None, "accepted %d prefix: %s", accepted, qwen4_vk_hybrid_error_string(err)) {
			delete(want)
			return
		}
		snap: Qwen4_Vk_Hybrid_Snapshot
		if snap_err := qwen4_vk_hybrid_snapshot_init(&snap, &executor, &fx.state); !testing.expectf(t, snap_err == .None, "snapshot init: %s", qwen4_vk_hybrid_error_string(snap_err)) {
			delete(want)
			return
		}
		test_ok := true
		if save_err := qwen4_vk_hybrid_snapshot_save(&executor, &fx.state, &snap); !testing.expectf(t, save_err == .None, "snapshot save: %s", qwen4_vk_hybrid_error_string(save_err)) {
			test_ok = false
		}
		if test_ok {
			if _, verify_err := qwen4_vk_hybrid_verify_batch(&executor, &fx.state, verify_tokens[:], nil, nil, &fx.scratch, &fx.pool); !testing.expectf(t, verify_err == .None, "verify: %s", qwen4_vk_hybrid_error_string(verify_err)) {
				test_ok = false
			}
		}
		if test_ok {
			commit_err := qwen4_vk_hybrid_commit_or_rollback(&executor, &fx.state, &snap, 4, accepted, verify_tokens[:], &fx.scratch, &fx.pool)
			if !testing.expectf(t, commit_err == .None, "commit %d: %s", accepted, qwen4_vk_hybrid_error_string(commit_err)) {
				test_ok = false
			}
		}
		qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
		if !test_ok {
			delete(want)
			return
		}
		testing.expect_value(t, fx.state.pos, 4+accepted)
		got_logits, next_err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, next_token, 4+accepted)
		if !testing.expectf(t, next_err == .None, "accepted %d next: %s", accepted, qwen4_vk_hybrid_error_string(next_err)) {
			delete(want)
			return
		}
		worst := qwen4_vk_hybrid_batch_max_diff(got_logits, want)
		testing.expectf(t, worst <= 1.0e-5, "accepted %d: rollback max diff %g exceeds 1e-5", accepted, worst)
		testing.expect_value(t, qwen4_argmax(got_logits), qwen4_argmax(want))
		delete(want)
	}
}

@test
test_qwen4_vk_hybrid_batch_snap_after_first_commit :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx), "batch fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
	prefix := [4]i32{6, 10, 15, 22}
	verify_tokens := [QWEN4_VK_HYBRID_BATCH_MAX_VERIFY]i32{3, 7, 11, 19, 25}
	next_token: i32 = 27
	vocab := fx.weights.cfg.vocab_size
	hidden := fx.state.hidden
	h_rows := make([]f32, len(verify_tokens)*hidden)
	defer delete(h_rows)
	snap: Qwen4_Vk_Hybrid_Snapshot
	if snap_err := qwen4_vk_hybrid_snapshot_init(&snap, &executor, &fx.state); !testing.expectf(t, snap_err == .None, "snapshot init: %s", qwen4_vk_hybrid_error_string(snap_err)) {
		return
	}
	defer qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
	for accepted in 1 ..= len(verify_tokens) {
		// Clean branch: prefix + accepted prefix, then the next token.
		qwen4_state_reset(&fx.state)
		if _, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prefix[:], 0, false); !testing.expectf(t, err == .None, "accepted %d clean prefix: %s", accepted, qwen4_vk_hybrid_error_string(err)) {
			return
		}
		if _, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, verify_tokens[:accepted], 4, false); !testing.expectf(t, err == .None, "accepted %d clean replay: %s", accepted, qwen4_vk_hybrid_error_string(err)) {
			return
		}
		clean_logits, clean_err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, next_token, 4+accepted)
		if !testing.expectf(t, clean_err == .None, "accepted %d clean next: %s", accepted, qwen4_vk_hybrid_error_string(clean_err)) {
			return
		}
		want := make([]f32, vocab)
		copy(want, clean_logits)
		qwen4_state_reset(&fx.state)
		if _, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prefix[:], 0, false); !testing.expectf(t, err == .None, "accepted %d prefix: %s", accepted, qwen4_vk_hybrid_error_string(err)) {
			delete(want)
			return
		}
		proposals := verify_tokens
		for &token in proposals[accepted:] {
			token = 29
		}
		verify_result, verify_err := qwen4_vk_hybrid_verify_batch(&executor, &fx.state, proposals[:], nil, h_rows, &fx.scratch, &fx.pool, &snap)
		if !testing.expectf(t, verify_err == .None, "accepted %d verify: %s", accepted, qwen4_vk_hybrid_error_string(verify_err)) {
			delete(want)
			return
		}
		testing.expect_value(t, verify_result.count, len(proposals))
		testing.expect_value(t, snap.valid, true)
		testing.expect_value(t, snap.pos, 5)
		testing.expect_value(t, snap.verified_count, len(proposals))
		testing.expect_value(t, snap.verified_tokens, proposals)
		if accepted == 1 {
			// A post-token-0 image cannot serve a zero acceptance.
			testing.expect_value(t, qwen4_vk_hybrid_commit_or_rollback(&executor, &fx.state, &snap, 4, 0, verify_tokens[:], &fx.scratch, &fx.pool), Qwen4_Vk_Hybrid_Error.Invalid_Argument)
			testing.expect_value(t, fx.state.pos, 4+len(proposals))
		}
		decode_before := executor.decode_tokens
		commit_err := qwen4_vk_hybrid_commit_or_rollback(&executor, &fx.state, &snap, 4, accepted, verify_tokens[:], &fx.scratch, &fx.pool)
		if !testing.expectf(t, commit_err == .None, "accepted %d commit: %s", accepted, qwen4_vk_hybrid_error_string(commit_err)) {
			delete(want)
			return
		}
		testing.expect_value(t, fx.state.pos, 4+accepted)
		testing.expect_value(t, executor.decode_tokens, decode_before)
		testing.expect_value(t, qwen4_vk_hybrid_batch_max_diff(fx.state.res_hc[:hidden], h_rows[(accepted-1)*hidden:][:hidden]), 0)
		testing.expect_value(t, qwen4_vk_hybrid_commit_or_rollback(&executor, &fx.state, &snap, 4, accepted, verify_tokens[:], &fx.scratch, &fx.pool), Qwen4_Vk_Hybrid_Error.Invalid_Argument)
		got_logits, next_err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, next_token, 4+accepted)
		if !testing.expectf(t, next_err == .None, "accepted %d next: %s", accepted, qwen4_vk_hybrid_error_string(next_err)) {
			delete(want)
			return
		}
		worst := qwen4_vk_hybrid_batch_max_diff(got_logits, want)
		testing.expectf(t, worst <= 1.0e-5, "accepted %d: snap-after-first max diff %g exceeds 1e-5", accepted, worst)
		testing.expect_value(t, qwen4_argmax(got_logits), qwen4_argmax(want))
		delete(want)
	}
}

@(private)
qwen4_vk_hybrid_batch_full_enabled :: proc() -> bool {
	value, found := os.lookup_env("TERNSHIFT_TEST_QWEN4_BATCH_FULL", context.allocator)
	if !found {
		return false
	}
	defer delete(value)
	return value != "" && value != "0"
}

@test
test_qwen4_vk_hybrid_batch_full :: proc(t: ^testing.T) {
	if !qwen4_vk_hybrid_batch_full_enabled() {
		return
	}
	qwen4_full_model_path := modeldir.resolve(QWEN4_FULL_MODEL_REL)
	if qwen4_full_model_path == "" {
		return
	}
	file, open_err := gguf.open(qwen4_full_model_path, .Auto)
	if !testing.expectf(t, open_err == .None, "open %s: %v", qwen4_full_model_path, open_err) {
		return
	}
	defer gguf.close(file)
	weights, load_err := qwen4_weights_load(file, {mtp = .Skip})
	if !testing.expectf(t, load_err == .None, "load weights: %s", qwen4_error_string(load_err)) {
		return
	}
	defer qwen4_weights_destroy(&weights)
	STATE_SLOTS :: 640
	state, state_err := qwen4_state_init(&weights, STATE_SLOTS)
	if !testing.expectf(t, state_err == .None, "state init: %s", qwen4_error_string(state_err)) {
		return
	}
	defer qwen4_state_destroy(&state)
	scratch: cpu.Scratch
	if scratch_err := cpu.scratch_init(&scratch, state.hidden); scratch_err != nil {
		testing.expect(t, false, "matmul scratch init failed")
		return
	}
	defer cpu.scratch_destroy(&scratch)
	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, 8); pool_err != tensor.Pool_Error.None {
		testing.expectf(t, false, "thread pool init: %v", pool_err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)
	executor: Qwen4_Vk_Hybrid_Executor
	vram_before := qwen4_vk_hybrid_vram_used_bytes()
	init_err := qwen4_vk_hybrid_init(&executor, &weights, {profile = true})
	if init_err == .Vulkan || init_err == .Unsupported_Device {
		fmt.printfln("skipping batch full run: %s (%v)", qwen4_vk_hybrid_error_string(init_err), executor.last_vk_error)
		return
	}
	if !testing.expectf(t, init_err == .None, "hybrid init: %s", qwen4_vk_hybrid_error_string(init_err)) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	testing.expectf(t, executor.trunk_enabled, "35B model must enable the GPU trunk")
	if warmup_err := qwen4_vk_hybrid_warmup(&executor); warmup_err != .None {
		testing.expectf(t, false, "warmup: %s", qwen4_vk_hybrid_error_string(warmup_err))
		return
	}
	// c1/c2 parity: sequential M=1 reference per prompt (also warms the L1
	// slabs), then the batched prefill against the llama.cpp artifacts.
	fixtures := [2]Qwen4_Full_Fixture{{"c1", "qwen_hybrid_c1"}, {"c2", "qwen_hybrid_c2"}}
	for fixture in fixtures {
		tokens_path := fmt.tprintf("%s/%s/%s-tokens.bin", QWEN4_FULL_LOGITS_ROOT, fixture.directory, QWEN4_FULL_REFERENCE_STEM)
		tokens, tokens_ok := qwen4_read_i32_file(tokens_path)
		if !testing.expectf(t, tokens_ok, "%s: missing tokens", fixture.name) {
			continue
		}
		// One sequential warmup pass first: it promotes the prompt's hot
		// experts into L1, so the batched parity below starts from the
		// residency the M=1 driver itself reaches on this prompt (a prefill
		// chunk also promotes, see qwen4_vk_hybrid_batch_moe_split).
		qwen4_state_reset(&state)
		if _, warm_err := qwen4_vk_hybrid_forward_tokens(&weights, &state, &scratch, &pool, &executor, tokens, 0); !testing.expectf(t, warm_err == .None, "%s warmup: %s", fixture.name, qwen4_vk_hybrid_error_string(warm_err)) {
			delete(tokens)
			continue
		}
		qwen4_state_reset(&state)
		seq_logits, seq_err := qwen4_vk_hybrid_forward_tokens(&weights, &state, &scratch, &pool, &executor, tokens, 0)
		if !testing.expectf(t, seq_err == .None, "%s sequential: %s", fixture.name, qwen4_vk_hybrid_error_string(seq_err)) {
			delete(tokens)
			continue
		}
		seq_copy := make([]f32, len(seq_logits))
		copy(seq_copy, seq_logits)
		qwen4_state_reset(&state)
		batch_logits, batch_err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, tokens, 0, true)
		if !testing.expectf(t, batch_err == .None, "%s batch: %s", fixture.name, qwen4_vk_hybrid_error_string(batch_err)) {
			delete(seq_copy)
			delete(tokens)
			continue
		}
		batch_copy := make([]f32, len(batch_logits))
		copy(batch_copy, batch_logits)
		vs_seq := qwen4_check_logits(batch_copy, seq_copy)
		fmt.printf("[qwen4-batch] %s batch-vs-M1 cosine=%.9f argmax=%d seq_argmax=%d max_diff=%.6f\n", fixture.name, vs_seq.cosine, vs_seq.argmax, vs_seq.want_argmax, vs_seq.max_diff)
		reference_path := fmt.tprintf("%s/%s/%s.bin", QWEN4_FULL_LOGITS_ROOT, fixture.directory, QWEN4_FULL_REFERENCE_STEM)
		reference, reference_ok := qwen4_read_f32_file(reference_path)
		if testing.expectf(t, reference_ok, "%s: reference unreadable", fixture.name) {
			check := qwen4_check_logits(batch_copy, reference)
			floor := QWEN4_VK_HYBRID_MIN_COSINE_C2
			if fixture.name == "c1" {
				floor = QWEN4_VK_HYBRID_MIN_COSINE_C1
			}
			fmt.printf("[qwen4-batch] %s baseline cosine=%.9f argmax=%d floor=%.3f\n", fixture.name, check.cosine, check.argmax, floor)
			testing.expectf(t, check.cosine > floor, "%s baseline cosine %.9f below %.3f", fixture.name, check.cosine, floor)
			testing.expectf(t, check.argmax == check.want_argmax, "%s argmax %d does not match the reference %d", fixture.name, check.argmax, check.want_argmax)
			delete(reference)
		}
		testing.expect_value(t, vs_seq.argmax, vs_seq.want_argmax)
		delete(seq_copy)
		delete(batch_copy)
		delete(tokens)
	}
	qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
	c2_path := fmt.tprintf("%s/%s/%s-tokens.bin", QWEN4_FULL_LOGITS_ROOT, "qwen_hybrid_c2", QWEN4_FULL_REFERENCE_STEM)
	c2_tokens, c2_ok := qwen4_read_i32_file(c2_path)
	if !testing.expectf(t, c2_ok, "c2 tokens for verify/benchmarks") {
		return
	}
	defer delete(c2_tokens)
	snap: Qwen4_Vk_Hybrid_Snapshot
	if snap_err := qwen4_vk_hybrid_snapshot_init(&snap, &executor, &state); !testing.expectf(t, snap_err == .None, "snapshot init: %s", qwen4_vk_hybrid_error_string(snap_err)) {
		return
	}
	defer qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
	// M=4 verify parity vs 4x M=1, and per-accepted rollback exactness.
	verify_tokens := c2_tokens[16:20]
	{
		qwen4_state_reset(&state)
		if _, err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, c2_tokens[:16], 0, false); !testing.expectf(t, err == .None, "verify prefix batch: %s", qwen4_vk_hybrid_error_string(err)) {
			return
		}
		seq_arg: [4]i32
		seq_ok := true
		for token, index in verify_tokens {
			step_logits, step_err := qwen4_vk_hybrid_forward_token(&weights, &state, &scratch, &pool, &executor, token, 16+index)
			if !testing.expectf(t, step_err == .None, "verify sequential step %d failed", index) {
				seq_ok = false
				break
			}
			seq_arg[index] = i32(qwen4_argmax(step_logits))
		}
		if !seq_ok {
			return
		}
		qwen4_state_reset(&state)
		if _, err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, c2_tokens[:16], 0, false); !testing.expectf(t, err == .None, "verify prefix batch 2: %s", qwen4_vk_hybrid_error_string(err)) {
			return
		}
		if save_err := qwen4_vk_hybrid_snapshot_save(&executor, &state, &snap); !testing.expectf(t, save_err == .None, "snapshot save: %s", qwen4_vk_hybrid_error_string(save_err)) {
			return
		}
		vocab := weights.cfg.vocab_size
		hidden := state.hidden
		logits_out := make([]f32, 4*vocab)
		defer delete(logits_out)
		h_out := make([]f32, 4*hidden)
		defer delete(h_out)
		result, verify_err := qwen4_vk_hybrid_verify_batch(&executor, &state, verify_tokens, logits_out, h_out, &scratch, &pool)
		if !testing.expectf(t, verify_err == .None, "verify batch: %s", qwen4_vk_hybrid_error_string(verify_err)) {
			return
		}
		for index in 0 ..< 4 {
			testing.expectf(t, result.tokens[index] == seq_arg[index], "verify position %d argmax %d != sequential %d", index, result.tokens[index], seq_arg[index])
		}
		fmt.printf("[qwen4-batch] M=4 verify tokens=%v sequential=%v\n", result.tokens, seq_arg)
		next_token := c2_tokens[20]
		for trial in ([]struct{width, accepted: int, capture: bool}{
			{4, 0, false}, {4, 1, false}, {4, 2, false}, {4, 3, false},
			{3, 1, false}, {3, 2, false}, {3, 1, true}, {3, 2, true},
		}) {
			accepted := trial.accepted
			window := verify_tokens[:trial.width]
			qwen4_state_reset(&state)
			if _, err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, c2_tokens[:16], 0, false); err != .None {
				testing.expectf(t, false, "rollback %d clean prefix failed", accepted)
				return
			}
			want := make([]f32, vocab)
			defer delete(want)
			want_hidden := make([]f32, hidden)
			defer delete(want_hidden)
			continuation := [4]i32{next_token, window[0], window[1], window[2]}
			if trial.capture {
				clean := [4]i32{}
				copy(clean[:accepted], window[:accepted])
				copy(clean[accepted:trial.width], continuation[:trial.width-accepted])
				if _, err := qwen4_vk_hybrid_verify_batch(&executor, &state, clean[:trial.width], logits_out, h_out, &scratch, &pool); err != .None {
					testing.expectf(t, false, "rollback %v clean verify failed: %v", trial, err)
					return
				}
				copy(want, logits_out[accepted*vocab:][:vocab])
				copy(want_hidden, h_out[accepted*hidden:][:hidden])
			} else {
				for token, index in window[:accepted] {
					if _, err := qwen4_vk_hybrid_forward_token(&weights, &state, &scratch, &pool, &executor, token, 16+index, false); err != .None {
						testing.expectf(t, false, "rollback %v clean decode %d failed: %v", trial, index, err)
						return
					}
				}
				clean_logits, clean_err := qwen4_vk_hybrid_forward_token(&weights, &state, &scratch, &pool, &executor, next_token, 16+accepted)
				if !testing.expectf(t, clean_err == .None, "rollback %v clean next failed: %v", trial, clean_err) {
					return
				}
				copy(want, clean_logits)
				copy(want_hidden, state.res_hc[:hidden])
			}
			qwen4_state_reset(&state)
			if _, err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, c2_tokens[:16], 0, false); err != .None {
				testing.expectf(t, false, "rollback %d prefix failed", accepted)
				return
			}
			snap_arg := &snap if trial.capture else nil
			if !trial.capture {
				if save_err := qwen4_vk_hybrid_snapshot_save(&executor, &state, &snap); save_err != .None {
					testing.expectf(t, false, "rollback %v save failed: %v", trial, save_err)
					return
				}
			}
			if _, verr := qwen4_vk_hybrid_verify_batch(&executor, &state, window, nil, nil, &scratch, &pool, snap_arg); verr != .None {
				testing.expectf(t, false, "rollback %v verify failed: %v", trial, verr)
				return
			}
			if trial.capture {
				testing.expect_value(t, snap.pos, 17)
				testing.expect_value(t, snap.verified_count, trial.width)
				testing.expect(t, snap.verify_epoch != 0 && snap.verify_epoch == executor.verify_epoch)
			}
			decode_before := executor.decode_tokens
			forwards_before := executor.counters.tokens
			if cerr := qwen4_vk_hybrid_commit_or_rollback(&executor, &state, &snap, 16, accepted, window, &scratch, &pool); cerr != .None {
				testing.expectf(t, false, "rollback %v commit failed: %v", trial, cerr)
				return
			}
			testing.expect_value(t, state.pos, 16+accepted)
			replayed := 0 if trial.capture else accepted
			testing.expect_value(t, executor.counters.tokens, forwards_before+u64(replayed))
			accounted := accepted if !trial.capture || qwen4_vk_verify_graph_supported(&executor, trial.width) else 0
			testing.expect_value(t, executor.decode_tokens, decode_before+u64(accounted))
			got_logits, got_hidden: []f32
			if trial.capture {
				committed := h_out[(accepted-1)*hidden:][:hidden]
				for value, index in state.res_hc[:hidden] {
					if !testing.expectf(t, math.abs(value-committed[index]) <= 1.0e-5, "rollback %v committed hidden[%d] got %g expected %g", trial, index, value, committed[index]) {
						return
					}
				}
				if _, err := qwen4_vk_hybrid_verify_batch(&executor, &state, continuation[:trial.width], logits_out, h_out, &scratch, &pool); err != .None {
					testing.expectf(t, false, "rollback %v next verify failed: %v", trial, err)
					return
				}
				got_logits = logits_out[:vocab]
				got_hidden = h_out[:hidden]
				testing.expect_value(t, state.pos, 16+accepted+trial.width)
			} else {
				next_err: Qwen4_Vk_Hybrid_Error
				got_logits, next_err = qwen4_vk_hybrid_forward_token(&weights, &state, &scratch, &pool, &executor, next_token, 16+accepted)
				if !testing.expectf(t, next_err == .None, "rollback %v next failed: %v", trial, next_err) {
					return
				}
				got_hidden = state.res_hc[:hidden]
				testing.expect_value(t, state.pos, 17+accepted)
			}
			for row in ([]struct{label: string, got, expected: []f32}{
				{"logits", got_logits, want}, {"hidden", got_hidden, want_hidden},
			}) {
				if !testing.expect_value(t, len(row.got), len(row.expected)) {
					return
				}
				for value, index in row.got {
					reference := row.expected[index]
					if math.is_nan(value) || math.is_inf(value) || math.is_nan(reference) || math.is_inf(reference) {
						testing.expectf(t, false, "rollback %v %s[%d] got %g expected %g", trial, row.label, index, value, reference)
						return
					}
				}
				worst := qwen4_vk_hybrid_batch_max_diff(row.got, row.expected)
				testing.expectf(t, worst <= 1.0e-5, "rollback %v %s max diff %g exceeds 1e-5", trial, row.label, worst)
			}
			logit_diff := qwen4_vk_hybrid_batch_max_diff(got_logits, want)
			fmt.printf("[qwen4-batch] rollback accepted=%d max_diff=%.3g argmax_match=%v M=%d capture=%v\n", accepted, logit_diff, qwen4_argmax(got_logits) == qwen4_argmax(want), trial.width, trial.capture)
		}
	}
	// Benchmarks: pp128 + warm tg32, then pp512, then M=2/M=4 verify timing.
	prompt128 := make([]i32, 128)
	defer delete(prompt128)
	prompt512 := make([]i32, 512)
	defer delete(prompt512)
	for &token, index in prompt128 {
		token = c2_tokens[index%len(c2_tokens)]
	}
	for &token, index in prompt512 {
		token = c2_tokens[index%len(c2_tokens)]
	}
	// Warm the L1 slabs with one sequential M=1 pp128 pass (the only path
	// that promotes), then freeze: the batched benchmarks below measure the
	// steady state tg32 also runs in, with the batch routing consuming the
	// warmed residency.
	qwen4_vk_hybrid_set_freeze_promotions(&executor, false)
	qwen4_state_reset(&state)
	if _, warm_err := qwen4_vk_hybrid_forward_tokens(&weights, &state, &scratch, &pool, &executor, prompt128, 0); !testing.expectf(t, warm_err == .None, "pp128 M1 warmup: %s", qwen4_vk_hybrid_error_string(warm_err)) {
		return
	}
	qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
	qwen4_vk_hybrid_profile_reset(&executor)
	counters_before := qwen4_vk_hybrid_counters(&executor)
	qwen4_state_reset(&state)
	pp128_start := time.now()
	pp128_logits, pp128_err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, prompt128, 0, true)
	pp128_seconds := time.duration_seconds(time.since(pp128_start))
	if !testing.expectf(t, pp128_err == .None, "pp128: %s", qwen4_vk_hybrid_error_string(pp128_err)) {
		return
	}
	next_tok := i32(qwen4_argmax(pp128_logits))
	tg_start := time.now()
	first_step_seconds := f64(0)
	for step in 0 ..< 32 {
		step_logits, step_err := qwen4_vk_hybrid_forward_token(&weights, &state, &scratch, &pool, &executor, next_tok, 128+step)
		if !testing.expectf(t, step_err == .None, "tg32 step %d failed", step) {
			break
		}
		if step == 0 {
			first_step_seconds = time.duration_seconds(time.since(tg_start))
		}
		next_tok = i32(qwen4_argmax(step_logits))
	}
	tg_seconds := time.duration_seconds(time.since(tg_start))
	qwen4_state_reset(&state)
	pp512_start := time.now()
	_, pp512_err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, prompt512, 0, true)
	pp512_seconds := time.duration_seconds(time.since(pp512_start))
	if !testing.expectf(t, pp512_err == .None, "pp512: %s", qwen4_vk_hybrid_error_string(pp512_err)) {
		return
	}
	profile := qwen4_vk_hybrid_profile(&executor)
	counters := qwen4_vk_hybrid_counters(&executor)
	fmt.printf(
		"[qwen4-batch] pp profile trunk=%.1f ms route=%.1f ms gpu=%.1f ms cpu=%.1f ms wait=%.1f ms combine=%.1f ms moe=%.1f ms gpu_exp=%d cpu_exp=%d uploads=%d\n",
		f64(profile.trunk_ns)/1.0e6, f64(profile.route_ns)/1.0e6, f64(profile.gpu_experts_ns)/1.0e6,
		f64(profile.cpu_experts_ns)/1.0e6, f64(profile.wait_ns)/1.0e6, f64(profile.combine_ns)/1.0e6,
		f64(profile.moe_ns)/1.0e6,
		counters.gpu_experts-counters_before.gpu_experts, counters.cpu_experts-counters_before.cpu_experts,
		counters.uploads-counters_before.uploads,
	)
	verify_ms := [2]f64{}
	for mcount, trial in ([2]int{2, 4}) {
		qwen4_state_reset(&state)
		if _, err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, prompt128, 0, false); err != .None {
			testing.expectf(t, false, "verify timing prefix failed")
			return
		}
		if save_err := qwen4_vk_hybrid_snapshot_save(&executor, &state, &snap); save_err != .None {
			testing.expectf(t, false, "verify timing save failed")
			return
		}
		vtoks := prompt512[128:128+mcount]
		total: f64
		reps :: 4
		for _ in 0 ..< reps {
			vstart := time.now()
			if _, verr := qwen4_vk_hybrid_verify_batch(&executor, &state, vtoks, nil, nil, &scratch, &pool); verr != .None {
				testing.expectf(t, false, "verify timing M=%d failed", mcount)
				return
			}
			total += time.duration_seconds(time.since(vstart))
			if cerr := qwen4_vk_hybrid_commit_or_rollback(&executor, &state, &snap, 128, 0, vtoks, &scratch, &pool); cerr != .None {
				testing.expectf(t, false, "verify timing rollback failed")
				return
			}
		}
		verify_ms[trial] = total/f64(reps)*1000.0
	}
	pp128_rate := f64(0)
	if pp128_seconds > 0 {
		pp128_rate = 128.0/pp128_seconds
	}
	pp512_rate := f64(0)
	if pp512_seconds > 0 {
		pp512_rate = 512.0/pp512_seconds
	}
	tg_rate := f64(0)
	if tg_seconds > 0 {
		tg_rate = 32.0/tg_seconds
	}
	vram_delta := (f64(qwen4_vk_hybrid_vram_used_bytes())-f64(vram_before))/(1 << 20)
	accounted := f64(qwen4_vk_hybrid_vram_accounted_bytes(&executor))/(1 << 20)
	fmt.printf(
		"[qwen4-batch] pp128=%.3f tok/s pp512=%.3f tok/s tg32=%.3f tok/s ttft=%.1f ms M2=%.3f ms/batch M4=%.3f ms/batch vram_delta=%.1f MiB accounted=%.1f MiB peak_rss=%.1f MiB\n",
		pp128_rate, pp512_rate, tg_rate, (pp128_seconds+first_step_seconds)*1000.0,
		verify_ms[0], verify_ms[1], vram_delta, accounted, f64(qwen4_peak_rss_kib())/1024.0,
	)
	testing.expectf(t, accounted < 4750.0, "accounted VRAM %.1f MiB exceeds 4750 MiB", accounted)
}

@(private)
qwen4_verify_expect_close :: proc(t: ^testing.T, got, reference: []f32, tokens, position: int, label: string) {
	tolerance: f32 = 1.0e-5
	if tokens > 1 && !QWEN4_VK_F32_KV {
		scale: f32
		for value in reference {
			scale = max(scale, math.abs(value))
		}
		tolerance = max(tolerance, math.F16_EPSILON * scale)
	}
	difference := qwen4_vk_hybrid_batch_max_diff(got, reference)
	testing.expectf(t, difference <= tolerance, "M=%d position %d %s differ from decode by %g (limit %g)",
		tokens, position, label, difference, tolerance)
}

@(private)
qwen4_verify_expect_logits :: proc(t: ^testing.T, got, reference: []f32, tokens, position: int) {
	qwen4_verify_expect_close(t, got, reference, tokens, position, "logits")
	testing.expect_value(t, qwen4_argmax(got), qwen4_argmax(reference))
	got_values := [5]f32{-math.INF_F32, -math.INF_F32, -math.INF_F32, -math.INF_F32, -math.INF_F32}
	reference_values := got_values
	got_top, reference_top: [5]int
	for value, index in got {
		qwen4_insert_top(got_values[:], got_top[:], value, index)
		qwen4_insert_top(reference_values[:], reference_top[:], reference[index], index)
	}
	slice.sort(got_top[:])
	slice.sort(reference_top[:])
	testing.expect_value(t, got_top, reference_top)
}

// Decode and batched GDN reduce in different FP32 orders. Small input changes
// can round to adjacent values in the packed FP16 KV cache, so multi-token
// comparisons allow one binary16 epsilon at the reference row's scale and
// require the same argmax and top-five set. QWEN4_VK_F32_KV restores the 1e-5
// tolerance for every row without the cache rounding step.
@(test)
test_qwen4_vk_hybrid_batch_verify_matches_decode_within_tolerance :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx), "batch fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !qwen4_vk_hybrid_test_make_resident(t, &executor) {
		return
	}
	cfg := &fx.weights.cfg
	vocab := cfg.vocab_size
	hidden := fx.state.hidden
	tokens := [5]i32{4, 8, 11, 19, 23}
	seq_logits := make([]f32, 5*vocab)
	defer delete(seq_logits)
	seq_res := make([]f32, 5*hidden)
	defer delete(seq_res)
	qwen4_state_reset(&fx.state)
	for token, index in tokens {
		step_logits, step_err := qwen4_vk_hybrid_forward_token(
			&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, token, index,
		)
		if !testing.expectf(t, step_err == .None, "sequential step %d: %s", index, qwen4_vk_hybrid_error_string(step_err)) {
			return
		}
		copy(seq_logits[index*vocab:][:vocab], step_logits)
		copy(seq_res[index*hidden:][:hidden], fx.state.res_hc[:hidden])
	}
	next_logits := make([]f32, vocab)
	defer delete(next_logits)
	next_reference, next_err := qwen4_vk_hybrid_forward_token(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, 29, 5,
	)
	if !testing.expectf(t, next_err == .None, "sequential next: %s", qwen4_vk_hybrid_error_string(next_err)) {
		return
	}
	copy(next_logits, next_reference)
	qwen4_state_reset(&fx.state)
	batch_logits := make([]f32, 5*vocab)
	defer delete(batch_logits)
	batch_res := make([]f32, 5*hidden)
	defer delete(batch_res)
	snap: Qwen4_Vk_Hybrid_Snapshot
	if snap_err := qwen4_vk_hybrid_snapshot_init(&snap, &executor, &fx.state); !testing.expectf(t, snap_err == .None, "snapshot init: %s", qwen4_vk_hybrid_error_string(snap_err)) {
		return
	}
	defer qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
	verify_counts := [2]int{1, 3}
	for verify_count in verify_counts {
		qwen4_state_reset(&fx.state)
		short_result, short_err := qwen4_vk_hybrid_verify_batch(
			&executor, &fx.state, tokens[:verify_count],
			batch_logits[:verify_count*vocab], batch_res[:verify_count*hidden], &fx.scratch, &fx.pool,
		)
		if !testing.expectf(t, short_err == .None, "batched M=%d verify: %s", verify_count, qwen4_vk_hybrid_error_string(short_err)) {
			return
		}
		for index in 0 ..< verify_count {
			row := batch_logits[index*vocab:][:vocab]
			testing.expect_value(t, short_result.tokens[index], i32(qwen4_batch_argmax(row)))
			qwen4_verify_expect_logits(t, row, seq_logits[index*vocab:][:vocab], verify_count, index)
			qwen4_verify_expect_close(t,
				batch_res[index*hidden:][:hidden], seq_res[index*hidden:][:hidden], verify_count, index, "residual")
		}
	}
	qwen4_state_reset(&fx.state)
	_, verify_err := qwen4_vk_hybrid_verify_batch(
		&executor, &fx.state, tokens[:], batch_logits, batch_res, &fx.scratch, &fx.pool, &snap,
	)
	if !testing.expectf(t, verify_err == .None, "verify: %s", qwen4_vk_hybrid_error_string(verify_err)) {
		return
	}
	for index in 0 ..< len(tokens) {
		qwen4_verify_expect_logits(t, batch_logits[index*vocab:][:vocab], seq_logits[index*vocab:][:vocab], len(tokens), index)
		qwen4_verify_expect_close(t,
			batch_res[index*hidden:][:hidden], seq_res[index*hidden:][:hidden], len(tokens), index, "residual")
	}
	// A full-accept commit keeps the verified state as-is, so the next token's
	// logits must stay within the same tolerance as the verified rows.
	if commit_err := qwen4_vk_hybrid_commit_or_rollback(
		&executor, &fx.state, &snap, 0, len(tokens), tokens[:], &fx.scratch, &fx.pool,
	); !testing.expectf(t, commit_err == .None, "commit: %s", qwen4_vk_hybrid_error_string(commit_err)) {
		return
	}
	got_next, got_err := qwen4_vk_hybrid_forward_token(
		&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, 29, 5,
	)
	if !testing.expectf(t, got_err == .None, "next: %s", qwen4_vk_hybrid_error_string(got_err)) {
		return
	}
	qwen4_verify_expect_logits(t, got_next, next_logits, len(tokens), len(tokens))
	testing.expect_value(t, executor.counters.cpu_experts, u64(0))
}

// test_qwen4_vk_hybrid_batch_gemv_m_pipelines_use_the_context_cache checks that
// the GEMV-M pipelines are built through the context pipeline cache: every
// pipeline a batch build creates has to be counted in ctx.pipelines_created, so
// the cache is written back on shutdown and reused by the next run.
@(test)
test_qwen4_vk_hybrid_batch_gemv_m_pipelines_use_the_context_cache :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx), "batch fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)

	// One M=1 step binds the trunk buffers the batch workspace is built on.
	qwen4_state_reset(&fx.state)
	if _, step_err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, 3, 0); !testing.expectf(t, step_err == .None, "warmup step: %s", qwen4_vk_hybrid_error_string(step_err)) {
		return
	}
	before := executor.ctx.pipelines_created
	prompt := [4]i32{3, 5, 9, 17}
	if _, batch_err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:], 0, true); !testing.expectf(t, batch_err == .None, "batch build: %s", qwen4_vk_hybrid_error_string(batch_err)) {
		return
	}
	built := 0
	for pipeline in executor.batch.gemv_m_pipes {
		if pipeline.pipeline != 0 {
			built += 1
		}
	}
	spec_built := 0
	for pipeline in executor.batch.gemv_m_spec {
		if pipeline.pipeline != 0 {
			spec_built += 1
		}
	}
	if executor.batch.gemv_m_q8_small.pipeline != 0 {
		spec_built += 1
	}
	fixed_built := 0
	for widths in executor.batch.gemv_m_fixed {
		for pipeline in widths {
			if pipeline.pipeline != 0 {
				fixed_built += 1
			}
		}
	}
	expected := 0
	for names, kernel in VK_GEMV_M_SHADERS {
		if names.variable != "" && executor.pipelines.gemv[int(kernel)].pipeline != 0 {
			expected += 1
		}
	}
	testing.expect_value(t, built, expected)
	testing.expect_value(t, spec_built, 5)
	testing.expect_value(t, fixed_built, expected * 4)
	testing.expect_value(t, executor.batch.gemv_m_fixed[.Q8_0][4].profile_name, "gemv_q8_0_m4.spv")
	testing.expect_value(t, executor.batch.gemv_m_fixed[.IQ4_XS][3].profile_name, "gemv_iq4_xs_m3.spv")
	testing.expect_value(t, executor.batch.gemv_m_fixed[.Q6_K][4].profile_name, "gemv_q6_k_lds_m4.spv")
	small_gemm_built := 0
	for pipeline in executor.batch.gemm8_pipes {
		if pipeline.pipeline != 0 {
			small_gemm_built += 1
		}
	}
	for pipeline in executor.batch.gemm16_pipes {
		if pipeline.pipeline != 0 {
			small_gemm_built += 1
		}
	}
	for pipeline in executor.batch.gemm8_gate_up_pipes {
		if pipeline.pipeline != 0 {
			small_gemm_built += 1
		}
	}
	for pipeline in executor.batch.gemm16_gate_up_pipes {
		if pipeline.pipeline != 0 {
			small_gemm_built += 1
		}
	}
	for pipeline in executor.batch.gemm_gate_up_pipes {
		if pipeline.pipeline != 0 {
			small_gemm_built += 1
		}
	}
	// Seven GEMM pipelines, argmax, GDN prefill and the batch combine come from the shared creator.
	created := executor.ctx.pipelines_created - before
	total := 10+built+spec_built+fixed_built+small_gemm_built
	testing.expectf(t, created == total, "batch build created %d cached pipelines, want %d", created, total)
}

@(test)
test_qwen4_verify_iq4_xs_fixed_width :: proc(t: ^testing.T) {
	batch: Qwen4_Vk_Hybrid_Batch
	batch.gemv_m_pipes[.IQ4_XS].pipeline = 1
	prefer_single :: qwen4_vk_hybrid_batch_prefer_per_token
	for tokens in 2 ..= QWEN4_VK_HYBRID_BATCH_MAX_VERIFY {
		batch.mode = .Verify
		testing.expect(t, prefer_single(.IQ4_XS, tokens, &batch))
		batch.gemv_m_fixed[.IQ4_XS][tokens].pipeline = 1
		testing.expect(t, !prefer_single(.IQ4_XS, tokens, &batch))
		testing.expect(t, qwen4_vk_hybrid_batch_use_batched_mat(&batch, .IQ4_XS, 2048, tokens))
		testing.expect(t, !qwen4_vk_hybrid_batch_use_batched_mat(&batch, .IQ4_XS, 2047, tokens))
		batch.mode = .Prefill
		testing.expect(t, prefer_single(.IQ4_XS, tokens, &batch))
	}
}

@(test)
test_qwen4_batch_quantized_mat_dispatch :: proc(t: ^testing.T) {
	batch: Qwen4_Vk_Hybrid_Batch
	kernels := [?]Qwen4_Vk_Hybrid_Gemv{.Q8_0, .BF16, .IQ4_XS, .Q4_0, .Q4_1, .Q5_0, .Q5_1, .Q2_K, .Q3_K, .IQ4_NL, .F16}
	for kernel in kernels {
		testing.expect_value(t, VK_GEMV_M_SHADERS[kernel].variable, qwen4_matrix_shader("gemv_m", kernel))
		batch.gemv_m_pipes[kernel].pipeline = 1
		testing.expect(t, !qwen4_vk_hybrid_batch_gemv_m_capable(&batch, kernel, 2047, 2))
		testing.expect_value(t, qwen4_vk_hybrid_batch_use_batched_mat(&batch, kernel, 2048, 1), false)
		for tokens in 2 ..= 8 {
			testing.expect_value(t, qwen4_vk_hybrid_batch_gemv_m_capable(&batch, kernel, 2048, tokens), true)
		}
	}
	batch.gemv_m_pipes[.Q6_K].pipeline = 1
	testing.expect_value(t, qwen4_vk_hybrid_batch_gemv_m_capable(&batch, .Q6_K, 2048, 1), true)
}

@(test)
test_qwen4_prefill_expert_group_limits :: proc(t: ^testing.T) {
	buckets: [9]Qwen4_Route_Bucket
	for &bucket in buckets {
		bucket.count = 7
	}
	group_count :: qwen4_vk_hybrid_batch_prefill_expert_group_count
	testing.expect_value(t, group_count(nil, 1, offloaded = false, balanced = true), 0)
	testing.expect_value(t, group_count(buckets[:], 1, offloaded = false, balanced = true), 8)
	testing.expect_value(t, group_count(buckets[:], 2, offloaded = false, balanced = false), 9)

	buckets[0].count = 65
	testing.expect_value(t, group_count(buckets[:], 1, offloaded = false, balanced = true), 7)
	buckets[0].count = 512
	testing.expect_value(t, group_count(buckets[:], 1, offloaded = false, balanced = true), 1)
	testing.expect_value(t, group_count(buckets[:], 2, offloaded = false, balanced = false), 1)

	buckets[0].count = 32
	buckets[1].count = 32
	buckets[0].promoted = true
	buckets[2].promoted = true
	testing.expect_value(t, group_count(buckets[:], 1, offloaded = false, balanced = true), 2)
	testing.expect_value(t, group_count(buckets[:], 1, offloaded = true, balanced = true), 1)
	testing.expect_value(t, group_count(buckets[:], 2, offloaded = true, balanced = false), 2)
}

@(test)
test_qwen4_vk_hybrid_batch_defers_staging_promoted_experts :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	cfg := &fx.weights.cfg
	executor := Qwen4_Vk_Hybrid_Executor{weights = &fx.weights}
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&executor.residency, 2, cfg.trunk_block_count, cfg.expert_count)) {
		return
	}
	defer residency_manager_destroy(&executor.residency)
	slabs: [2]Qwen4_Vk_Hybrid_Slab
	slab_pool: [1]vk.Buffer
	executor.slabs = slabs[:]
	executor.slab_pool = slab_pool[:]
	block := &fx.weights.blocks[0]
	tensors := [3]Tensor_View{block.ffn_gate_exps, block.ffn_up_exps, block.ffn_down_exps}
	offsets: [3]u64
	capacities: [3]u64
	for weights, index in tensors {
		offsets[index] = executor.slab_stride
		capacities[index] = u64(qwen4_vk_hybrid_gpu_expert_slice_bytes(weights))+4
		executor.slab_stride += capacities[index]
	}
	executor.gate_capacity = capacities[0]
	executor.up_capacity = capacities[1]
	executor.down_capacity = capacities[2]
	executor.up_offset = offsets[1]
	executor.down_offset = offsets[2]
	staging := make([]u8, int(executor.slab_stride)*len(slabs))
	defer delete(staging)
	for &value in staging {
		value = 0xff
	}
	batch := Qwen4_Vk_Hybrid_Batch{max_tokens = QWEN4_VK_HYBRID_BATCH_MAX_TOKENS}
	batch.offload_staging.mapped = raw_data(staging)
	if !testing.expect(t, qwen4_batch_routes_init(&batch.routes, 1, cfg.expert_count, cfg.expert_used_count)) {
		return
	}
	defer qwen4_batch_routes_destroy(&batch.routes)
	if !testing.expect(t, qwen4_batch_routes_build(&batch.routes, 1, []i32{1, 3}, []f32{0.25, 0.75})) {
		return
	}
	residency_sketch_add(&executor.residency, 0, 1)
	residency_sketch_add(&executor.residency, 0, 3)
	gpu_entries, cpu_entries, err := qwen4_vk_hybrid_batch_moe_split(&executor, &batch, 0, true)
	testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None)
	testing.expect_value(t, gpu_entries, 2)
	testing.expect_value(t, cpu_entries, 0)
	testing.expect_value(t, executor.counters.uploads, u64(0))
	if !testing.expect_value(t, len(batch.routes.gpu_buckets), 2) ||
	   !testing.expect_value(t, executor.pending_upload_count, 0) {
		return
	}
	for bucket, slot in batch.routes.gpu_buckets {
		expert := int(bucket.expert_id)
		slab_base := slot*int(executor.slab_stride)
		testing.expect_value(t, residency_slab_for(&executor.residency, 0, expert), -1)
		testing.expect(t, bucket.promoted)
		testing.expect_value(t, staging[slab_base], 0xff)
		testing.expect_value(t, qwen4_vk_hybrid_batch_stage_expert(&executor, 0, expert, batch.offload_staging.mapped, u64(slab_base)), Qwen4_Vk_Hybrid_Error.None)
		for weights, index in tensors {
			raw := expert_slice(weights, expert)
			want := raw
			want_gpu: []u8
			if weights.dtype == .Q8_0 {
				gpu_len := qwen4_vk_hybrid_gpu_expert_slice_bytes(weights)
				want_gpu = make([]u8, gpu_len)
				defer delete(want_gpu)
				if !testing.expect(t, quant.repack_q8_0_for_gpu_into(want_gpu, raw), "repack fixture Q8_0 expert") {
					return
				}
				want = want_gpu
			}
			start := slab_base+int(offsets[index])
			testing.expect_value(t, mem.compare(staging[start:][:len(want)], want), 0)
			testing.expect_value(t, mem.compare(staging[start+len(want):][:4], []u8{0, 0, 0, 0}), 0)
		}
		qwen4_vk_hybrid_finish_upload(&executor, int(bucket.slab_index), false)
	}
	testing.expect_value(t, executor.residency.used_slabs, 0)
}

@(test)
test_qwen4_vk_hybrid_batch_prefill_preserves_decode_heat :: proc(t: ^testing.T) {
	manager: Residency_Manager
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&manager, 2, 2, 8), "manager must build") {
		return
	}
	defer residency_manager_destroy(&manager)
	manager.promote_min_hits = 2
	manager.max_promotions_per_step = 4

	routes: Qwen4_Batch_Routes
	if !testing.expect(t, qwen4_batch_routes_init(&routes, 32, 8, 2), "routes must init") {
		return
	}
	defer qwen4_batch_routes_destroy(&routes)

	// Seed a full warm pool: layer 0 expert 5 (hits=20) and layer 1 expert 0 (hits=12).
	scores := make([]f32, 16, context.temp_allocator)
	scores[5] = 20
	scores[8] = 12
	testing.expect(t, residency_profile_seed_table(&manager, scores, 1) == .None, "seed must succeed")
	testing.expect_value(t, residency_preload_into_manager(&manager, scores), 2)

	ids := [8]i32{1, 5, 1, 5, 1, 5, 1, 5}
	weights := [8]f32{0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5}
	testing.expect(t, qwen4_batch_routes_build(&routes, 4, ids[:], weights[:]), "build must succeed")
	qwen4_vk_hybrid_batch_plan_buckets(
		&manager, &routes, 0, true, QWEN4_VK_HYBRID_DEFAULT_PROMOTE_HYSTERESIS_MARGIN,
	)
	testing.expect_value(t, manager.promotions, u64(0))
	testing.expect_value(t, manager.evictions, u64(0))
	testing.expect(t, !routes.gpu_storage[0].promoted, "cold expert 1 must not promote")
	testing.expect_value(t, residency_slab_for(&manager, 0, 1), -1)
	testing.expect(t, residency_slab_for(&manager, 0, 5) >= 0, "hot expert 5 must stay resident")
	testing.expect(t, residency_slab_for(&manager, 1, 0) >= 0, "victim layer 1 expert 0 must stay resident")
	testing.expect_value(t, manager.max_promotions_per_step, 4)

	hot_ids := [24]i32{
		1, 5, 1, 5, 1, 5, 1, 5, 1, 5, 1, 5,
		1, 5, 1, 5, 1, 5, 1, 5, 1, 5, 1, 5,
	}
	hot_weights: [24]f32
	for &w in hot_weights {
		w = 0.5
	}
	testing.expect(t, qwen4_batch_routes_build(&routes, 12, hot_ids[:], hot_weights[:]), "build must succeed")
	qwen4_vk_hybrid_batch_plan_buckets(
		&manager, &routes, 0, true, QWEN4_VK_HYBRID_DEFAULT_PROMOTE_HYSTERESIS_MARGIN,
	)
	testing.expect_value(t, manager.promotions, u64(0))
	testing.expect_value(t, manager.evictions, u64(0))
	testing.expect_value(t, residency_slab_for(&manager, 0, 1), -1)
	testing.expect(t, residency_slab_for(&manager, 0, 5) >= 0)
	testing.expect(t, residency_slab_for(&manager, 1, 0) >= 0)
	testing.expect_value(t, manager.access[1].hits, u32(0))
	testing.expect_value(t, manager.access[5].hits, u32(20))
	testing.expect_value(t, manager.access[8].hits, u32(12))
}

@(test)
test_qwen4_vk_hybrid_batch_prefill_hysteresis_fills_cold_slabs_and_protects_same_layer :: proc(t: ^testing.T) {
	manager: Residency_Manager
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&manager, 2, 1, 8), "manager must build") {
		return
	}
	defer residency_manager_destroy(&manager)
	manager.promote_min_hits = 2

	routes: Qwen4_Batch_Routes
	if !testing.expect(t, qwen4_batch_routes_init(&routes, 32, 8, 2), "routes must init") {
		return
	}
	defer qwen4_batch_routes_destroy(&routes)

	// Cold start (free slabs available): hysteresis must not block filling slabs.
	cold_ids := [4]i32{2, 6, 2, 6}
	cold_weights := [4]f32{0.5, 0.5, 0.5, 0.5}
	testing.expect(t, qwen4_batch_routes_build(&routes, 2, cold_ids[:], cold_weights[:]), "build must succeed")
	qwen4_vk_hybrid_batch_plan_buckets(
		&manager, &routes, 0, true, QWEN4_VK_HYBRID_DEFAULT_PROMOTE_HYSTERESIS_MARGIN,
	)
	testing.expect_value(t, manager.used_slabs, 2)
	testing.expect_value(t, manager.promotions, u64(2))
	testing.expect(t, residency_slab_for(&manager, 0, 2) >= 0, "cold expert 2 must fill slab")
	testing.expect(t, residency_slab_for(&manager, 0, 6) >= 0, "cold expert 6 must fill slab")

	mix_ids := [16]i32{1, 2, 1, 2, 1, 2, 1, 2, 1, 6, 1, 6, 1, 6, 6, 6}
	mix_weights: [16]f32
	for &w in mix_weights {
		w = 0.5
	}
	testing.expect(t, qwen4_batch_routes_build(&routes, 8, mix_ids[:], mix_weights[:]), "build must succeed")
	qwen4_vk_hybrid_batch_plan_buckets(
		&manager, &routes, 0, true, QWEN4_VK_HYBRID_DEFAULT_PROMOTE_HYSTERESIS_MARGIN,
	)
	testing.expect_value(t, manager.evictions, u64(0))
	testing.expect_value(t, residency_slab_for(&manager, 0, 1), -1)
	testing.expect(t, residency_slab_for(&manager, 0, 2) >= 0, "active resident expert 2 must stay")
	testing.expect(t, residency_slab_for(&manager, 0, 6) >= 0, "active resident expert 6 must stay")

	// Non-promoting path (verify/frozen): never promotes even with high hits.
	qwen4_vk_hybrid_batch_plan_buckets(
		&manager, &routes, 0, false, QWEN4_VK_HYBRID_DEFAULT_PROMOTE_HYSTERESIS_MARGIN,
	)
	testing.expect_value(t, manager.promotions, u64(2))
	testing.expect_value(t, manager.evictions, u64(0))
}

@(test)
test_qwen4_vk_hybrid_warm_prefill_uses_largest_buckets_within_quota :: proc(t: ^testing.T) {
	manager: Residency_Manager
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&manager, 4, 2, 4)) {
		return
	}
	defer residency_manager_destroy(&manager)
	scores := [8]f32{10, 0, 0, 0, 10, 0, 0, 0}
	testing.expect_value(t, residency_preload_into_manager(&manager, scores[:]), 2)
	manager.warm_start = true

	routes: Qwen4_Batch_Routes
	if !testing.expect(t, qwen4_batch_routes_init(&routes, 3, 4, 1)) {
		return
	}
	defer qwen4_batch_routes_destroy(&routes)
	for layer in 0 ..< 2 {
		testing.expect(t, qwen4_batch_routes_build(&routes, 3, []i32{1, 2, 2}, []f32{1, 1, 1}))
		qwen4_vk_hybrid_batch_plan_buckets(&manager, &routes, layer, true, 3)
		testing.expect(t, residency_slab_for(&manager, layer, 0) >= 0)
		testing.expect_value(t, residency_slab_for(&manager, layer, 1), -1)
		testing.expect(t, residency_slab_for(&manager, layer, 2) >= 0)
		testing.expect_value(t, manager.decode_layers[layer].transient_slabs, 1)
	}
}

@(test)
test_qwen4_vk_hybrid_warm_prefill_bounds_replacement_uploads :: proc(t: ^testing.T) {
	manager: Residency_Manager
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&manager, 4, 1, 8)) {
		return
	}
	defer residency_manager_destroy(&manager)
	residency_place_expert(&manager, 0, 0, 0)
	for expert in 1 ..< 4 {
		residency_place_expert(&manager, expert, 0, expert, 1)
	}
	manager.warm_start = true

	routes: Qwen4_Batch_Routes
	if !testing.expect(t, qwen4_batch_routes_init(&routes, 15, 8, 1)) {
		return
	}
	defer qwen4_batch_routes_destroy(&routes)
	ids := [15]i32{4, 4, 4, 4, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6}
	weights: [15]f32
	for &weight in weights {
		weight = 1
	}
	testing.expect(t, qwen4_batch_routes_build(&routes, len(ids), ids[:], weights[:]))
	qwen4_vk_hybrid_batch_plan_buckets(&manager, &routes, 0, true, 3)
	testing.expect_value(t, manager.promotions, u64(QWEN4_VK_HYBRID_WARM_PREFILL_UPLOADS_PER_LAYER))
	testing.expect_value(t, residency_slab_for(&manager, 0, 0), 0)
	testing.expect_value(t, residency_slab_for(&manager, 0, 4), -1)
	testing.expect(t, residency_slab_for(&manager, 0, 5) >= 0)
	testing.expect(t, residency_slab_for(&manager, 0, 6) >= 0)
}

@(test)
test_qwen4_vk_hybrid_batch_res_read_plan_prefill_and_verify :: proc(t: ^testing.T) {
	hidden := 4 * 2048
	off_p, bytes_p, rows_p := qwen4_vk_hybrid_batch_res_read_plan(.Prefill, 512, hidden)
	testing.expect_value(t, off_p, u64(511*hidden)*size_of(f32))
	testing.expect_value(t, bytes_p, u64(hidden)*size_of(f32))
	testing.expect_value(t, rows_p, 1)

	off_p1, bytes_p1, rows_p1 := qwen4_vk_hybrid_batch_res_read_plan(.Prefill, 1, hidden)
	testing.expect_value(t, off_p1, u64(0))
	testing.expect_value(t, bytes_p1, u64(hidden)*size_of(f32))
	testing.expect_value(t, rows_p1, 1)

	off_v, bytes_v, rows_v := qwen4_vk_hybrid_batch_res_read_plan(.Verify, 4, hidden)
	testing.expect_value(t, off_v, u64(0))
	testing.expect_value(t, bytes_v, u64(4*hidden)*size_of(f32))
	testing.expect_value(t, rows_v, 4)
}

@(test)
test_qwen4_vk_hybrid_batch_qsa_interleaved_and_idx_copy :: proc(t: ^testing.T) {
	for op in u32(0) ..< 5 {
		flags := qwen4_vk_hybrid_batch_qsa_operation_flags(op, 128)
		testing.expect_value(t, flags & 0x1fffffff, op)
		testing.expect_value(t, (flags & QWEN4_VK_HYBRID_QSA_KV_F16_FLAG) != 0, !QWEN4_VK_F32_KV)
		testing.expect(t, (flags & QWEN4_VK_HYBRID_QSA_INTERLEAVED_FLAG) != 0, "interleaved Q|gate flag must be set")
		testing.expect(t, (flags & QWEN4_VK_HYBRID_QSA_INDEX_F16_FLAG) != 0)
		odd_flags := qwen4_vk_hybrid_batch_qsa_operation_flags(op, 127)
		testing.expect(t, (odd_flags & QWEN4_VK_HYBRID_QSA_INDEX_F16_FLAG) == 0)
	}
	stride := u64(1 << 20)
	dst_offset, copy_bytes := qwen4_vk_hybrid_batch_qsa_idx_copy(3, stride, 64, 512, 128)
	testing.expect_value(t, dst_offset, u64(3)*stride + u64(64*128)*size_of(f32))
	testing.expect_value(t, copy_bytes, u64(512*128)*size_of(f32))
}

@(test)
test_qwen4_vk_hybrid_batch_qsa_op2_grid_respects_caps :: proc(t: ^testing.T) {
	caps := vk.Device_Caps{
		max_compute_shared_memory_size    = 32 * 1024,
		max_compute_workgroup_invocations = 256,
		max_compute_workgroup_size        = {256, 64, 64},
		max_compute_workgroup_count       = {65535, 65535, 65535},
	}
	check_grid :: proc(
		t: ^testing.T,
		caps: ^vk.Device_Caps,
		pool_total, token_count, idx_heads, idx_dim: int,
		expect_tiled: bool,
		min_total_wgs: u32,
	) {
		gx, gy := qwen4_vk_hybrid_batch_qsa_op2_grid(caps, pool_total, token_count, idx_heads, idx_dim)
		testing.expect(t, gx >= 1 && gy >= 1, "grid dimensions must be positive")
		if caps != nil {
			if caps.max_compute_workgroup_count[0] > 0 {
				testing.expect(t, gx <= caps.max_compute_workgroup_count[0], "gx exceeds device cap")
			}
			if caps.max_compute_workgroup_count[1] > 0 {
				testing.expect(t, gy <= caps.max_compute_workgroup_count[1], "gy exceeds device cap")
			}
		}
		pools_per_wg := (pool_total + int(gx) - 1) / int(gx)
		tokens_per_wg := (token_count + int(gy) - 1) / int(gy)
		testing.expect(t, int(gx)*pools_per_wg >= pool_total, "grid must cover every pool")
		testing.expect(t, int(gy)*tokens_per_wg >= token_count, "grid must cover every token")
		testing.expect(t, gx*gy >= min_total_wgs, "grid must expose enough workgroup parallelism")
		if expect_tiled {
			if idx_heads*idx_dim <= QWEN4_VK_HYBRID_QSA_OP2_WIDE_TILE_MAX_Q {
				testing.expect(t, tokens_per_wg <= QWEN4_VK_HYBRID_QSA_OP2_TOKEN_TILE, "wide tile must stay within token tile limit")
			} else {
				testing.expect(t, tokens_per_wg*idx_heads*idx_dim <= QWEN4_VK_HYBRID_QSA_OP2_QUERY_FLOATS, "tile queries must fit shared cache")
			}
			testing.expect(t, pools_per_wg <= QWEN4_VK_HYBRID_QSA_OP2_POOLS_PER_WG, "pools per workgroup must stay bounded")
		} else {
			testing.expect_value(t, pools_per_wg, 1)
			testing.expect_value(t, tokens_per_wg, 1)
		}
	}

	// M=1 and M=2 stay on 1-pool-per-WG for decode/small-M occupancy; M>=4 tile with >=256 WGs.
	check_grid(t, &caps, 16384, 1, 4, 128, false, 16384)
	check_grid(t, &caps, 16384, 2, 4, 128, false, 16384)
	check_grid(t, &caps, 16384, 4, 4, 128, true, 256)
	check_grid(t, &caps, 16384, 16, 4, 128, true, 256)
	check_grid(t, &caps, 16384, 282, 4, 128, true, 256)

	// idx_heads * idx_dim <= 1024 uses token tile 8 to halve pool_keys traffic.
	_, gy_512 := qwen4_vk_hybrid_batch_qsa_op2_grid(&caps, 16384, 64, 4, 128)
	testing.expect_value(t, gy_512, u32(8))
	_, gy_1024 := qwen4_vk_hybrid_batch_qsa_op2_grid(&caps, 16384, 64, 8, 128)
	testing.expect_value(t, gy_1024, u32(8))
	_, gy_2048 := qwen4_vk_hybrid_batch_qsa_op2_grid(&caps, 16384, 64, 16, 128)
	testing.expect_value(t, gy_2048, u32(64))

	low_shared := caps
	low_shared.max_compute_shared_memory_size = 8 * 1024
	check_grid(t, &low_shared, 16384, 282, 4, 128, false, 16384)

	check_grid(t, &caps, 1024, 16, 16, 256, false, 1024)
	check_grid(t, nil, 1024, 16, 4, 128, false, 1024)

	z_x, z_y := qwen4_vk_hybrid_batch_qsa_op2_grid(&caps, 0, 16, 4, 128)
	testing.expect_value(t, z_x, u32(0))
	testing.expect_value(t, z_y, u32(0))
}

@(test)
test_qwen4_vk_hybrid_batch_qsa_tiled_rank_rows :: proc(t: ^testing.T) {
	// Small pool counts keep single-workgroup op=3.
	testing.expect_value(t, qwen4_vk_hybrid_batch_qsa_tiled_rank_rows(4, 16, 1024, 1 << 20), 0)
	testing.expect_value(t, qwen4_vk_hybrid_batch_qsa_tiled_rank_rows(8, 0, 2048, 1 << 20), 0)
	testing.expect_value(t, qwen4_vk_hybrid_batch_qsa_tiled_rank_rows(8, 16, 0, 1 << 20), 0)

	// 8 tiles -> row_stride = 8*256 + 2 = 2050 words.
	row_stride := u64(8*QWEN4_VK_HYBRID_QSA_RANK_TILE + 2)
	scores := u64(64 * 2048)
	testing.expect_value(t, qwen4_vk_hybrid_batch_qsa_tiled_rank_rows(8, 64, 2048, scores), 0)
	testing.expect_value(t, qwen4_vk_hybrid_batch_qsa_tiled_rank_rows(8, 64, 2048, scores + row_stride - 1), 0)
	testing.expect_value(t, qwen4_vk_hybrid_batch_qsa_tiled_rank_rows(8, 64, 2048, scores + row_stride), 1)
	testing.expect_value(t, qwen4_vk_hybrid_batch_qsa_tiled_rank_rows(8, 64, 2048, scores + 10*row_stride), 10)
	testing.expect_value(t, qwen4_vk_hybrid_batch_qsa_tiled_rank_rows(8, 64, 2048, scores + 10*row_stride, max_wg_x = 7), 0)
	testing.expect_value(t, qwen4_vk_hybrid_batch_qsa_tiled_rank_rows(8, 64, 2048, scores + 10*row_stride, max_wg_x = 8, max_wg_y = 4), 4)
}

@(test)
test_qwen4_vk_qsa_decode_op2_groups :: proc(t: ^testing.T) {
	caps := vk.Device_Caps{
		max_compute_shared_memory_size    = 16 * 1024,
		max_compute_workgroup_invocations = 64,
		max_compute_workgroup_size        = {64, 64, 64},
		max_compute_workgroup_count       = {65535, 65535, 65535},
	}
	for pools in 511..=513 {
		testing.expect_value(t, qwen4_vk_hybrid_qsa_decode_op2_groups(&caps, pools, 4, 128), u32(pools))
	}
	for pair in ([?][2]int{{0, 0}, {1023, 1023}, {1024, 256}, {1025, 257}, {2048, 512}, {2049, 513}, {2304, 576}}) {
		testing.expect_value(t, qwen4_vk_hybrid_qsa_decode_op2_groups(&caps, pair[0], 4, 128), u32(pair[1]))
	}
	testing.expect_value(t, qwen4_vk_hybrid_qsa_decode_op2_groups(nil, 2304, 4, 128), u32(2304))
	testing.expect_value(t, qwen4_vk_hybrid_qsa_decode_op2_groups(&caps, 2304, 17, 128), u32(2304))
	caps.max_compute_shared_memory_size -= 1
	testing.expect_value(t, qwen4_vk_hybrid_qsa_decode_op2_groups(&caps, 2304, 4, 128), u32(2304))
	caps.max_compute_shared_memory_size += 1
	caps.max_compute_workgroup_invocations = 32
	testing.expect_value(t, qwen4_vk_hybrid_qsa_decode_op2_groups(&caps, 2304, 4, 128), u32(2304))
}

// test_qwen4_vk_hybrid_gdn_prefill_parity verifies `shaders/qwen4_gdn_prefill.comp`
// (three dispatches over the whole prompt) against `shaders/qwen4_gdn_trunk.comp`
// run one token at a time, on the output rows, the final `conv_state` and the
// final recurrent state, for M = 1, 5, 7 and 64 at the full 16/32/128 geometry.
// Skips cleanly without a Wave64 GPU.
@(test)
test_qwen4_vk_hybrid_gdn_prefill_parity :: proc(t: ^testing.T) {
	ctx: vk.Compute_Context
	if err := vk.vk_init(&ctx); err != .None {
		fmt.printfln("skipping GDN prefill parity test: %v", err)
		return
	}
	defer vk.vk_destroy(&ctx)
	trunk_shader, trunk_shader_err := vk.load_shader("gdn_verify.spv", ctx = &ctx)
	if trunk_shader_err != .None {
		fmt.printfln("skipping GDN prefill parity test: %v", trunk_shader_err)
		return
	}
	defer vk.destroy_shader(&trunk_shader)
	prefill_shader, prefill_shader_err := vk.load_shader("gdn_prefill.spv", ctx = &ctx)
	if prefill_shader_err != .None {
		fmt.printfln("skipping GDN prefill parity test: %v", prefill_shader_err)
		return
	}
	defer vk.destroy_shader(&prefill_shader)
	trunk_pipe, trunk_err := vk.create_compute_pipeline(&ctx, trunk_shader, 10, u32(size_of(Qwen4_Vk_Hybrid_Gdn_Trunk_Params)))
	if !testing.expect_value(t, trunk_err, vk.Vk_Error.None) {
		return
	}
	defer vk.destroy_compute_pipeline(&ctx, &trunk_pipe)
	prefill_pipe, prefill_err := vk.create_compute_pipeline(&ctx, prefill_shader, 10, u32(size_of(Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params)))
	if !testing.expect_value(t, prefill_err, vk.Vk_Error.None) {
		return
	}
	defer vk.destroy_compute_pipeline(&ctx, &prefill_pipe)

	N_QK :: 16
	N_V :: 32
	HEAD_DIM :: 128
	KERNEL :: 4
	MAX_M :: 64
	QK_DIM :: N_QK * HEAD_DIM
	V_DIM :: N_V * HEAD_DIM
	CONV_IN :: 2*QK_DIM + 2*V_DIM
	CONV_CH :: 2*QK_DIM + V_DIM
	CONV_HIST :: (KERNEL - 1) * CONV_CH
	STATE_ELEMS :: N_V * HEAD_DIM * HEAD_DIM

	rng := Qwen4_Vk_Hybrid_Rng{state = 0x51AB_17E9_0C3D}
	fill_random :: proc(dst: []f32, rng: ^Qwen4_Vk_Hybrid_Rng, low, high: f32) {
		for &v in dst {
			v = qwen4_vk_hybrid_rand(rng, low, high)
		}
	}
	conv_in_init := make([]f32, MAX_M*CONV_IN)
	defer delete(conv_in_init)
	conv_state_init := make([]f32, CONV_HIST)
	defer delete(conv_state_init)
	conv_weight := make([]f32, CONV_CH*KERNEL)
	defer delete(conv_weight)
	beta_alpha := make([]f32, MAX_M*2*N_V)
	defer delete(beta_alpha)
	ssm_a := make([]f32, N_V)
	defer delete(ssm_a)
	dt_bias := make([]f32, N_V)
	defer delete(dt_bias)
	rec_init := make([]f32, STATE_ELEMS)
	defer delete(rec_init)
	norm_w := make([]f32, HEAD_DIM)
	defer delete(norm_w)
	fill_random(conv_in_init, &rng, -0.5, 0.5)
	fill_random(conv_state_init, &rng, -0.5, 0.5)
	fill_random(conv_weight, &rng, -0.3, 0.3)
	fill_random(beta_alpha, &rng, -1.0, 1.0)
	fill_random(ssm_a, &rng, -0.5, -0.05)
	fill_random(dt_bias, &rng, -0.5, 0.5)
	fill_random(rec_init, &rng, -0.2, 0.2)
	fill_random(norm_w, &rng, 0.5, 1.5)

	make_buf :: proc(t: ^testing.T, ctx: ^vk.Compute_Context, elems: int) -> (buf: vk.Buffer, ok: bool) {
		b, err := vk.create_buffer(ctx, u64(elems)*size_of(f32), .Host_Visible, {.STORAGE_BUFFER})
		if !testing.expect_value(t, err, vk.Vk_Error.None) {
			return {}, false
		}
		return b, true
	}
	b_conv_in, ok0 := make_buf(t, &ctx, MAX_M*CONV_IN)
	b_conv_state, ok1 := make_buf(t, &ctx, CONV_HIST)
	b_conv_w, ok2 := make_buf(t, &ctx, len(conv_weight))
	b_beta, ok3 := make_buf(t, &ctx, MAX_M*2*N_V)
	b_ssm_a, ok4 := make_buf(t, &ctx, N_V)
	b_dt_bias, ok5 := make_buf(t, &ctx, N_V)
	b_rec, ok6 := make_buf(t, &ctx, STATE_ELEMS)
	b_norm, ok7 := make_buf(t, &ctx, HEAD_DIM)
	b_out, ok8 := make_buf(t, &ctx, MAX_M*V_DIM)
	b_snap, ok9 := make_buf(t, &ctx, STATE_ELEMS)
	defer vk.destroy_buffer(&ctx, &b_conv_in)
	defer vk.destroy_buffer(&ctx, &b_conv_state)
	defer vk.destroy_buffer(&ctx, &b_conv_w)
	defer vk.destroy_buffer(&ctx, &b_beta)
	defer vk.destroy_buffer(&ctx, &b_ssm_a)
	defer vk.destroy_buffer(&ctx, &b_dt_bias)
	defer vk.destroy_buffer(&ctx, &b_rec)
	defer vk.destroy_buffer(&ctx, &b_norm)
	defer vk.destroy_buffer(&ctx, &b_out)
	defer vk.destroy_buffer(&ctx, &b_snap)
	if !(ok0 && ok1 && ok2 && ok3 && ok4 && ok5 && ok6 && ok7 && ok8 && ok9) {
		return
	}
	mem.copy(b_conv_w.mapped, raw_data(conv_weight), len(conv_weight)*size_of(f32))
	mem.copy(b_ssm_a.mapped, raw_data(ssm_a), len(ssm_a)*size_of(f32))
	mem.copy(b_dt_bias.mapped, raw_data(dt_bias), len(dt_bias)*size_of(f32))
	mem.copy(b_norm.mapped, raw_data(norm_w), len(norm_w)*size_of(f32))

	arena, arena_err := vk.descriptor_arena_create(&ctx, 2, 20)
	if !testing.expect_value(t, arena_err, vk.Vk_Error.None) {
		return
	}
	defer vk.descriptor_arena_destroy(&ctx, &arena)
	bufs := [10]^vk.Buffer{&b_conv_in, &b_conv_state, &b_conv_w, &b_beta, &b_ssm_a, &b_dt_bias, &b_rec, &b_norm, &b_out, &b_snap}
	set, set_err := vk.descriptor_arena_bind(&ctx, &arena, &trunk_pipe, bufs[:])
	if !testing.expect_value(t, set_err, vk.Vk_Error.None) {
		return
	}

	counts := [4]int{1, 5, 7, 64}
	for count in counts {
		// Reference: trunk, one token per submission (inputs copied into slot 0).
		want_out := make([]f32, count*V_DIM)
		defer delete(want_out)
		want_conv := make([]f32, CONV_HIST)
		defer delete(want_conv)
		want_rec := make([]f32, STATE_ELEMS)
		defer delete(want_rec)
		mem.copy(b_conv_state.mapped, raw_data(conv_state_init), CONV_HIST*size_of(f32))
		mem.copy(b_rec.mapped, raw_data(rec_init), STATE_ELEMS*size_of(f32))
		for token in 0 ..< count {
			mem.copy(b_conv_in.mapped, raw_data(conv_in_init[token*CONV_IN:]), CONV_IN*size_of(f32))
			mem.copy(b_beta.mapped, raw_data(beta_alpha[token*2*N_V:]), 2*N_V*size_of(f32))
			cmd, cmd_err := vk.cmd_begin(&ctx)
			if !testing.expect_value(t, cmd_err, vk.Vk_Error.None) {
				return
			}
			params := Qwen4_Vk_Hybrid_Gdn_Trunk_Params{base = {
				n_qk_heads = N_QK, n_v_heads = N_V, head_dim = HEAD_DIM, kernel_size = KERNEL,
				n_tokens = 1, eps = 1.0e-5,
			}}
			vk.cmd_bind_pipeline(&cmd, &trunk_pipe)
			qwen4_vk_hybrid_bind_set(&cmd, &trunk_pipe, set)
			vk.cmd_push_constants(&cmd, &trunk_pipe, &params, u32(size_of(params)))
			vk.cmd_dispatch(&cmd, N_QK)
			vk.cmd_barrier_host_read(&cmd)
			if !testing.expect_value(t, vk.cmd_end_and_submit(&cmd), vk.Vk_Error.None) {
				return
			}
			mem.copy(raw_data(want_out[token*V_DIM:]), b_out.mapped, V_DIM*size_of(f32))
		}
		mem.copy(raw_data(want_conv), b_conv_state.mapped, CONV_HIST*size_of(f32))
		mem.copy(raw_data(want_rec), b_rec.mapped, STATE_ELEMS*size_of(f32))

		// Candidate: prefill, the whole window in three dispatches.
		mem.copy(b_conv_in.mapped, raw_data(conv_in_init), count*CONV_IN*size_of(f32))
		mem.copy(b_beta.mapped, raw_data(beta_alpha), count*2*N_V*size_of(f32))
		mem.copy(b_conv_state.mapped, raw_data(conv_state_init), CONV_HIST*size_of(f32))
		mem.copy(b_rec.mapped, raw_data(rec_init), STATE_ELEMS*size_of(f32))
		{
			cmd, cmd_err := vk.cmd_begin(&ctx)
			if !testing.expect_value(t, cmd_err, vk.Vk_Error.None) {
				return
			}
			vk.cmd_bind_pipeline(&cmd, &prefill_pipe)
			qwen4_vk_hybrid_bind_set(&cmd, &prefill_pipe, set)
			groups := [3][2]u32{{N_QK+N_V, 1}, {4, N_V}, {N_V, u32(count+1)/2}}
			for op in 0 ..< 3 {
				params := Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params{
					base = {
						n_qk_heads = N_QK, n_v_heads = N_V, head_dim = HEAD_DIM, kernel_size = KERNEL,
						n_tokens = u32(count), eps = 1.0e-5,
					},
					operation = u32(op),
				}
				vk.cmd_push_constants(&cmd, &prefill_pipe, &params, u32(size_of(params)))
				vk.cmd_dispatch(&cmd, groups[op][0], groups[op][1])
				if op < 2 {
					vk.cmd_barrier_compute(&cmd)
				}
			}
			vk.cmd_barrier_host_read(&cmd)
			if !testing.expect_value(t, vk.cmd_end_and_submit(&cmd), vk.Vk_Error.None) {
				return
			}
		}
		got_out := make([]f32, count*V_DIM)
		defer delete(got_out)
		got_conv := make([]f32, CONV_HIST)
		defer delete(got_conv)
		got_rec := make([]f32, STATE_ELEMS)
		defer delete(got_rec)
		mem.copy(raw_data(got_out), b_out.mapped, count*V_DIM*size_of(f32))
		mem.copy(raw_data(got_conv), b_conv_state.mapped, CONV_HIST*size_of(f32))
		mem.copy(raw_data(got_rec), b_rec.mapped, STATE_ELEMS*size_of(f32))
		out_err := qwen4_vk_hybrid_max_error(got_out, want_out)
		conv_err := qwen4_vk_hybrid_max_error(got_conv, want_conv)
		rec_err := qwen4_vk_hybrid_max_error(got_rec, want_rec)
		testing.expectf(t, out_err <= 1.0e-5, "M=%d gdn_prefill output max err %g", count, out_err)
		testing.expectf(t, conv_err <= 1.0e-6, "M=%d gdn_prefill conv_state max err %g", count, conv_err)
		testing.expectf(t, rec_err <= 1.0e-5, "M=%d gdn_prefill recurrent_state max err %g", count, rec_err)
	}
}

@(test)
test_qwen4_vk_hybrid_batch_gsq_verify_matches_decode :: proc(t: ^testing.T) {
	shape := QWEN4_VK_HYBRID_BATCH_SHAPE
	shape.width = 2048
	shape.ff = 512
	shape.shared_ff = 512
	shape.heads = 8
	shape.v_heads = 16
	shape.seq = 32
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx, shape)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	rng := Qwen4_Vk_Hybrid_Rng{state = 0x51A2_7C3D}
	qk_dim := shape.heads*shape.ssm_state
	v_dim := shape.v_heads*shape.ssm_state
	q_dim := shape.heads*shape.head_dim
	kv_dim := shape.kv_heads*shape.head_dim

	make_2d := proc(fx: ^Qwen4_Vk_Hybrid_Fixture, rng: ^Qwen4_Vk_Hybrid_Rng, rows, cols: int, dtype: tensor.DType) -> Tensor_View {
		view := qwen4_vk_hybrid_fixture_random_expert(fx, rng, rows, cols, rows, 1, dtype)
		view.info.dims = {u64(cols), u64(rows), 0, 0}
		view.info.n_dims = 2
		return view
	}
	make_q6_k := proc(fx: ^Qwen4_Vk_Hybrid_Fixture, rng: ^Qwen4_Vk_Hybrid_Rng, rows, cols: int) -> Tensor_View {
		row_bytes := tensor.dtype_byte_size(.Q6_K, cols)
		payload := make([]u8, rows*row_bytes)
		for &b in payload {
			b = u8(qwen4_vk_hybrid_rand(rng, 0, 256))
		}
		for off := 0; off < len(payload); off += 210 {
			payload[off+208] = 0x00
			payload[off+209] = 0x0c
		}
		append(&fx.payloads, payload)
		info := new(gguf.Tensor)
		info.dims = {u64(cols), u64(rows), 0, 0}
		info.n_dims = 2
		info.type = .Q6_K
		info.nbytes = u64(len(payload))
		append(&fx.infos, info)
		return Tensor_View{info = info, data = payload, dtype = .Q6_K, rows = rows, cols = cols}
	}

	make_bf16 := proc(fx: ^Qwen4_Vk_Hybrid_Fixture, rng: ^Qwen4_Vk_Hybrid_Rng, rows, cols: int) -> Tensor_View {
		payload := make([]u8, rows*cols*2)
		words := slice.reinterpret([]u16, payload)
		for &w in words {
			v := qwen4_vk_hybrid_rand(rng, -0.1, 0.1)
			w = u16(transmute(u32)v >> 16)
		}
		append(&fx.payloads, payload)
		info := new(gguf.Tensor)
		info.dims = {u64(cols), u64(rows), 0, 0}
		info.n_dims = 2
		info.type = .BF16
		info.nbytes = u64(len(payload))
		append(&fx.infos, info)
		return Tensor_View{info = info, data = payload, dtype = .BF16, rows = rows, cols = cols}
	}

	fx.weights.output = make_q6_k(&fx, &rng, shape.vocab, shape.width)
	b0 := &fx.weights.blocks[0]
	b0.attn_qkv_gate = make_2d(&fx, &rng, 2*qk_dim+2*v_dim, shape.width, .Q4_K)
	b0.ssm_beta_alpha = make_bf16(&fx, &rng, 2*shape.v_heads, shape.width)
	b0.ssm_out = make_q6_k(&fx, &rng, shape.width, v_dim)
	b0.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ2_XXS)
	b0.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ2_XXS)
	b0.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, .IQ3_S)

	b1 := &fx.weights.blocks[1]
	b1.attn_q = make_2d(&fx, &rng, 2*q_dim, shape.width, .IQ4_XS)
	b1.attn_k = make_bf16(&fx, &rng, kv_dim, shape.width)
	b1.attn_v = make_bf16(&fx, &rng, kv_dim, shape.width)
	b1.attn_output = make_2d(&fx, &rng, shape.width, q_dim, .Q5_K)
	b1.indexer_q_proj = make_bf16(&fx, &rng, shape.indexer_heads*shape.indexer_key, shape.width)
	b1.indexer_k_proj = make_bf16(&fx, &rng, shape.indexer_key, shape.width)
	b1.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ2_S)
	b1.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ2_S)
	b1.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, .IQ2_S)

	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30, slab_limit = 4}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	placements := [?][2]int{{0, 0}, {0, 1}, {1, 0}, {1, 1}}
	for placement, slab in placements {
		if !testing.expect_value(t, qwen4_vk_hybrid_upload_expert(&executor, placement[0], placement[1], slab), Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		residency_place_expert(&executor.residency, slab, placement[0], placement[1])
	}
	qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
	snap: Qwen4_Vk_Hybrid_Snapshot
	if !testing.expect_value(t, qwen4_vk_hybrid_snapshot_init(&snap, &executor, &fx.state), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	defer qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)

	prompt := make([]i32, 20)
	defer delete(prompt)
	for i in 0 ..< len(prompt) {
		prompt[i] = i32((i*7 + 3) % shape.vocab)
	}
	start := 8
	rows := len(prompt) - start
	vocab := shape.vocab
	ref_logits := make([]f32, rows*vocab)
	defer delete(ref_logits)
	got_logits := make([]f32, 4*vocab)
	defer delete(got_logits)

	qwen4_state_reset(&fx.state)
	if _, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:start], 0, false); !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	for r in 0 ..< rows {
		logits, err := qwen4_vk_hybrid_forward_token(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[start+r], start+r)
		if !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		copy(ref_logits[r*vocab:][:vocab], logits)
	}

	qwen4_state_reset(&fx.state)
	if _, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:start], 0, false); !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	for r := 0; r < rows; r += 4 {
		count := min(4, rows-r)
		inputs := prompt[start+r:][:count]
		_, err := qwen4_vk_hybrid_verify_batch(&executor, &fx.state, inputs, got_logits[:count*vocab], nil, &fx.scratch, &fx.pool, &snap)
		if !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		if count > 1 {
			if cerr := qwen4_vk_hybrid_commit_or_rollback(&executor, &fx.state, &snap, start+r, count, inputs, &fx.scratch, &fx.pool); !testing.expect_value(t, cerr, Qwen4_Vk_Hybrid_Error.None) {
				return
			}
		}
		for k in 0 ..< count {
			diff := qwen4_vk_hybrid_max_error(got_logits[k*vocab:][:vocab], ref_logits[(r+k)*vocab:][:vocab])
			testing.expectf(t, diff < 1.0e-3, "pos=%d max_diff=%g", start+r+k, diff)
		}
	}
}

// qwen4_hybrid_batch_test_sdma_active builds the lazily allocated batch
// workspace of a frozen executor with a short prefill and reports whether the
// executor streams miss experts over a dedicated SDMA transfer queue.
@(private)
qwen4_vk_hybrid_batch_test_sdma_active :: proc(
	t: ^testing.T,
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	executor: ^Qwen4_Vk_Hybrid_Executor,
) -> bool {
	warmup := [4]i32{1, 2, 3, 4}
	_, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, executor, warmup[:], 0, true)
	if !testing.expectf(t, err == .None, "warmup: %s", qwen4_vk_hybrid_error_string(err)) {
		return false
	}
	qwen4_state_reset(&fx.state)
	return qwen4_vk_hybrid_batch_sdma_active(executor.batch)
}

// qwen4_hybrid_batch_expect_offload_policy runs one frozen prefill through a
// cold executor and checks where the offload policy placed the routed experts.
// The fixture must route every token to every expert, so each bucket holds as
// many rows as the prompt. With `sdma`, a dedicated SDMA transfer queue
// streams every miss from `QWEN4_VK_HYBRID_BATCH_OFFLOAD_SDMA_DENSE_MIN_ENTRIES`
// rows on with no per-layer cap. Without one the copies share the compute
// queue, so only buckets of at least `QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES`
// rows are streamed and at most `offload_slots` of them per layer; the rest
// run on the CPU. `want` is the resident reference for the same prompt.
@(private)
qwen4_vk_hybrid_batch_expect_offload_policy :: proc(
	t: ^testing.T,
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	prompt: []i32,
	want: []f32,
	sdma: bool,
) {
	experts := fx.cfg.expert_count
	blocks := fx.cfg.trunk_block_count
	streamed := 0
	if sdma {
		streamed = experts
	} else if len(prompt) >= QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES {
		streamed = min(executor.batch.offload_slots, experts)
	}
	label := sdma ? "sdma" : "fallback"
	qwen4_state_reset(&fx.state)
	before := qwen4_vk_hybrid_counters(executor)
	got, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, executor, prompt, 0, true)
	if !testing.expectf(t, err == .None, "%s offload: %s", label, qwen4_vk_hybrid_error_string(err)) {
		return
	}
	after := qwen4_vk_hybrid_counters(executor)
	testing.expectf(t, qwen4_vk_hybrid_batch_sdma_active(executor.batch) == sdma,
		"%s rows=%d: sdma_active must stay %v", label, len(prompt), sdma)
	gpu := int(after.gpu_experts-before.gpu_experts)
	cpu := int(after.cpu_experts-before.cpu_experts)
	testing.expectf(t, gpu == len(prompt)*streamed*blocks,
		"%s rows=%d: %d streamed experts per layer, want %d", label, len(prompt), gpu/max(len(prompt)*blocks, 1), streamed)
	testing.expectf(t, cpu == len(prompt)*(experts-streamed)*blocks,
		"%s rows=%d: %d CPU experts per layer, want %d", label, len(prompt), cpu/max(len(prompt)*blocks, 1), experts-streamed)
	if streamed == experts {
		// Every expert ran the same GPU grouped GEMMs as the resident run.
		testing.expect_value(t, mem.compare(mem.slice_to_bytes(want), mem.slice_to_bytes(got)), 0)
	} else {
		// The CPU tier dequantizes and accumulates in another order, so only
		// the logits of a fully streamed run are byte for byte the reference.
		// A run that kept misses on the CPU must still produce real logits.
		finite, non_zero := true, false
		for value in got {
			finite = finite && !math.is_nan(value) && !math.is_inf(value)
			non_zero = non_zero || value != 0
		}
		testing.expectf(t, finite && non_zero, "%s rows=%d: logits must be finite and non-zero", label, len(prompt))
	}
}

// test_qwen4_vk_hybrid_batch_sdma_offload_and_fallback checks both offload
// policies of `qwen4_vk_hybrid_batch_moe_split` on the same routes. A
// dedicated SDMA transfer queue streams every miss expert from 8 rows on with
// no per-layer cap. The compute-queue fallback (no dedicated transfer queue)
// streams only from 32 rows and at most `offload_slots` experts per layer;
// smaller misses stay on the CPU.
@(test)
test_qwen4_vk_hybrid_batch_sdma_offload_and_fallback :: proc(t: ^testing.T) {
	// 12 experts with top_k=12: every token visits every expert, so each bucket
	// holds as many rows as the prompt. The experts outnumber the staging cap
	// (`offload_slots` is at most 8), and both policies wrap the staging ring
	// within each layer.
	shape := QWEN4_VK_HYBRID_BATCH_SHAPE
	shape.experts = 12
	shape.top_k = 12
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx, shape), "batch fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	experts := fx.cfg.expert_count
	blocks := fx.cfg.trunk_block_count
	vocab := fx.weights.cfg.vocab_size
	// At the SDMA dense cutoff, between the two cutoffs, and at the fallback
	// cutoff.
	lengths := [3]int{
		QWEN4_VK_HYBRID_BATCH_OFFLOAD_SDMA_DENSE_MIN_ENTRIES,
		(QWEN4_VK_HYBRID_BATCH_OFFLOAD_SDMA_DENSE_MIN_ENTRIES + QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES)/2,
		QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES,
	}
	prompt: [QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES]i32
	for &token, index in prompt {
		token = i32(index%7+1)
	}
	want := make([]f32, vocab*len(lengths))
	defer delete(want)

	// Resident reference: a cold chunk promotes its active experts into slabs
	// and runs every bucket from there.
	resident: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &resident) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&resident)
	resident.residency.promote_min_hits = 1
	for rows, index in lengths {
		qwen4_state_reset(&fx.state)
		ref_out, ref_err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &resident, prompt[:rows], 0, true)
		if !testing.expectf(t, ref_err == .None, "resident ref rows=%d: %s", rows, qwen4_vk_hybrid_error_string(ref_err)) {
			return
		}
		copy(want[index*vocab:][:vocab], ref_out)
	}

	// Path A: the policy of the device's own queues. Only a device with a
	// dedicated transfer queue and timeline semaphores streams over SDMA;
	// another device follows the fallback policy here as well.
	device: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &device) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&device)
	qwen4_vk_hybrid_set_freeze_promotions(&device, true)
	sdma := qwen4_vk_hybrid_batch_test_sdma_active(t, &fx, &device)
	for rows, index in lengths {
		qwen4_vk_hybrid_batch_expect_offload_policy(t, &fx, &device, prompt[:rows], want[index*vocab:][:vocab], sdma)
	}
	if sdma {
		testing.expectf(t, device.batch.offload_slots > 0 && device.batch.offload_slots < experts,
			"the fixture must outrun the %d staging slots", device.batch.offload_slots)
		testing.expect(t, device.batch.offload_stream.submitted >= u64(len(lengths)*experts*blocks))

		for layer in 0 ..< blocks {
			slab := residency_next_slab(&device.residency, layer)
			if !testing.expect_value(t, qwen4_vk_hybrid_upload_expert(&device, layer, 0, slab), Qwen4_Vk_Hybrid_Error.None) {
				return
			}
			residency_place_expert(&device.residency, slab, layer, 0)
		}
		device.residency.warm_start = true
		qwen4_vk_hybrid_set_freeze_promotions(&device, false)
		device.ctx.low_priority = false
		stream := &device.batch.offload_stream
		promotions := QWEN4_VK_HYBRID_WARM_PREFILL_UPLOADS_PER_LAYER
		misses := experts-1-promotions
		if !testing.expect(t, misses > max(stream.slot_count, device.batch.offload_scratch_slots),
			"mixed residency must wrap both SDMA rings within a layer") {
			return
		}
		qwen4_state_reset(&fx.state)
		before := qwen4_vk_hybrid_counters(&device)
		transfers, refills := stream.submitted, stream.compute_submitted
		rows := lengths[1]
		got, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &device, prompt[:rows], 0, true)
		if !testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		after := qwen4_vk_hybrid_counters(&device)
		testing.expect_value(t, after.uploads-before.uploads, u64(promotions*blocks))
		testing.expect_value(t, after.gpu_experts-before.gpu_experts, u64(rows*experts*blocks))
		testing.expect_value(t, after.cpu_experts-before.cpu_experts, u64(0))
		testing.expect_value(t, stream.submitted-transfers, u64((experts-1)*blocks))
		testing.expect(t, stream.compute_submitted-refills >= u64(blocks))
		testing.expect_value(t, mem.compare(mem.slice_to_bytes(want[vocab:][:vocab]), mem.slice_to_bytes(got)), 0)
	}

	// Path B: the fallback on a device that does have a dedicated transfer
	// queue. The flag is cleared before the first forward allocates the batch,
	// so no transfer stream exists, as on a device without one.
	fallback: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &fallback) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&fallback)
	fallback.ctx.has_dedicated_transfer = false
	qwen4_vk_hybrid_set_freeze_promotions(&fallback, true)
	for rows, index in lengths {
		qwen4_vk_hybrid_batch_expect_offload_policy(t, &fx, &fallback, prompt[:rows], want[index*vocab:][:vocab], false)
	}
	testing.expectf(t, fallback.batch.offload_slots > 0 && fallback.batch.offload_slots < experts,
		"the fixture must outrun the %d staging slots", fallback.batch.offload_slots)
}
@(test)
test_qwen4_vk_hybrid_batch_mixed_iq_sdma_parity :: proc(t: ^testing.T) {
	// Exercises mixed IQ expert dtypes (IQ2_XXS, IQ3_S, IQ4_XS, IQ1_M) through
	// both <=16-token and <=32-token tiled GEMM paths and SDMA offload streaming.
	// Every expert fits the staging cap, so the compute-queue fallback can also
	// stream the whole layer once a prompt reaches its 32-row cutoff.
	shape := QWEN4_VK_HYBRID_BATCH_SHAPE
	shape.width = 256
	shape.ff = 256
	shape.shared_ff = 256
	shape.experts = 6
	shape.top_k = 6
	shape.seq = 64
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx, shape), "mixed iq fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	rng := Qwen4_Vk_Hybrid_Rng{state = 0x9e3779b97f4a7c15}
	b0 := &fx.weights.blocks[0]
	b0.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ2_XXS)
	b0.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ2_XXS)
	b0.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, .IQ3_S)
	b1 := &fx.weights.blocks[1]
	b1.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ4_XS)
	b1.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .IQ4_XS)
	b1.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fx, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, .IQ1_M)

	resident: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &resident) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&resident)
	resident.residency.promote_min_hits = 1

	offload: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &offload) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&offload)
	qwen4_vk_hybrid_set_freeze_promotions(&offload, true)
	qwen4_vk_hybrid_batch_test_sdma_active(t, &fx, &offload)

	// SDMA covers both small-tile branches in
	// qwen4_gemm_accumulate_128x64.glsl: <=16 tokens (10) and <=32 tokens (24).
	// The fallback only streams from its 32-row cutoff, so it covers the <=32
	// and >32 tiles instead.
	if !testing.expectf(t, offload.batch.offload_slots >= shape.experts, "the fixture must fit the %d staging slots", offload.batch.offload_slots) {
		return
	}
	lengths := [2]int{10, 24}
	if !qwen4_vk_hybrid_batch_sdma_active(offload.batch) {
		lengths = {
			QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES,
			QWEN4_VK_HYBRID_BATCH_OFFLOAD_MIN_ENTRIES*3/2,
		}
	}
	vocab := fx.weights.cfg.vocab_size
	want := make([]f32, vocab)
	defer delete(want)
	for n_tokens in lengths {
		prompt := make([]i32, n_tokens)
		defer delete(prompt)
		for i in 0 ..< n_tokens {
			prompt[i] = i32((i*5+1)%shape.vocab)
		}
		qwen4_state_reset(&fx.state)
		ref_out, ref_err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &resident, prompt, 0, true)
		if !testing.expectf(t, ref_err == .None, "iq resident n=%d: %s", n_tokens, qwen4_vk_hybrid_error_string(ref_err)) {
			return
		}
		copy(want, ref_out)

		qwen4_state_reset(&fx.state)
		got_out, got_err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &offload, prompt, 0, true)
		if !testing.expectf(t, got_err == .None, "iq offload n=%d: %s", n_tokens, qwen4_vk_hybrid_error_string(got_err)) {
			return
		}
		// Offload streams per-bucket through gemm8/gemm16 while resident uses
		// grouped GEMM, so FMA reduction order differs slightly in FP32.
		max_err := qwen4_vk_hybrid_max_error(got_out, want)
		testing.expectf(t, max_err < 5.0e-5, "iq offload n=%d differs by %v", n_tokens, max_err)
	}
}

@(test)
test_qwen4_vk_hybrid_batch_qsa_op3_radix_edge_cases :: proc(t: ^testing.T) {
	ctx: vk.Compute_Context
	if err := vk.vk_init(&ctx); err != .None {
		fmt.printfln("skipping QSA op3 radix edge test: %v", err)
		return
	}
	defer vk.vk_destroy(&ctx)

	shader, shader_err := vk.load_shader("attn_qsa.spv", ctx = &ctx)
	if shader_err != .None {
		fmt.printfln("skipping QSA op3 radix edge test: %v", shader_err)
		return
	}
	defer vk.destroy_shader(&shader)

	pipe, pipe_err := vk.create_compute_pipeline(&ctx, shader, 16, u32(size_of(Qwen4_Vk_Hybrid_Qsa_Params)))
	if !testing.expect_value(t, pipe_err, vk.Vk_Error.None) {
		return
	}
	defer vk.destroy_compute_pipeline(&ctx, &pipe)

	run_op3_case :: proc(
		t: ^testing.T,
		ctx: ^vk.Compute_Context,
		pipe: ^vk.Compute_Pipeline,
		name: string,
		scores: []f32,
		kpool, top_k, pool_top_k, seq_len: int,
	) {
		pool_count := seq_len / kpool
		list_stride := top_k + kpool
		scores_buf, s_err := vk.create_buffer(ctx, u64(len(scores))*size_of(f32), .Host_Visible, {.STORAGE_BUFFER})
		if !testing.expect_value(t, s_err, vk.Vk_Error.None) {
			return
		}
		defer vk.destroy_buffer(ctx, &scores_buf)
		mem.copy(scores_buf.mapped, raw_data(scores), len(scores)*size_of(f32))

		list_buf, l_err := vk.create_buffer(ctx, u64(list_stride)*size_of(u32), .Readback, {.STORAGE_BUFFER})
		if !testing.expect_value(t, l_err, vk.Vk_Error.None) {
			return
		}
		defer vk.destroy_buffer(ctx, &list_buf)

		bindings: [16]^vk.Buffer
		for &b in bindings {
			b = &scores_buf
		}
		bindings[13] = &list_buf

		arena, arena_err := vk.descriptor_arena_create(ctx, 1, 16)
		if !testing.expect_value(t, arena_err, vk.Vk_Error.None) {
			return
		}
		defer vk.descriptor_arena_destroy(ctx, &arena)
		set, set_err := vk.descriptor_arena_bind(ctx, &arena, pipe, bindings[:])
		if !testing.expect_value(t, set_err, vk.Vk_Error.None) {
			return
		}

		cmd, cmd_err := vk.cmd_begin(ctx)
		if !testing.expect_value(t, cmd_err, vk.Vk_Error.None) {
			return
		}
		vk.cmd_bind_pipeline(&cmd, pipe)
		qwen4_vk_hybrid_bind_set(&cmd, pipe, set)
		params := Qwen4_Vk_Hybrid_Qsa_Params{
			operation   = 3,
			seq_len     = u32(seq_len),
			pos_offset  = u32(seq_len - 1),
			token_count = 1,
			max_seq     = u32(seq_len),
			n_head      = 1,
			n_head_kv   = 1,
			head_dim    = 128,
			idx_heads   = 4,
			idx_dim     = 128,
			kpool       = u32(kpool),
			top_k       = u32(top_k),
			pool_top_k  = u32(pool_top_k),
		}
		vk.cmd_push_constants(&cmd, pipe, &params, u32(size_of(params)))
		vk.cmd_dispatch(&cmd, 1, 1)
		vk.cmd_barrier_host_read(&cmd)
		if !testing.expect_value(t, vk.cmd_end_and_submit(&cmd), vk.Vk_Error.None) {
			return
		}

		working := make([]f32, pool_count)
		defer delete(working)
		selected := make([]int, pool_top_k)
		defer delete(selected)
		count := cpu.qwen4_qsa_select_pools(selected, scores, working, nil, pool_count, top_k, kpool)

		expected := make([]bool, seq_len)
		defer delete(expected)
		for pool in selected[:count] {
			for pos in pool*kpool ..< (pool+1)*kpool {
				expected[pos] = true
			}
		}
		for pos in pool_count*kpool ..< seq_len {
			expected[pos] = true
		}

		actual := slice.from_ptr((^u32)(list_buf.mapped), list_stride)
		expected_count := 0
		for keep, pos in expected {
			if keep {
				if !testing.expectf(t, actual[expected_count+1] == u32(pos), "%s slot %d: got %d, want %d", name, expected_count, actual[expected_count+1], pos) {
					return
				}
				expected_count += 1
			}
		}
		testing.expectf(t, actual[0] == u32(expected_count), "%s count: got %d, want %d", name, actual[0], expected_count)
	}

	KPOOL :: 64
	TOP_K :: 2048
	POOL_TOP_K :: 32

	// 1) Many equal scores at cutoff: 10 above (2.0), 100 tied at cutoff (1.0), rest below.
	{
		pools :: 512
		scores := make([]f32, pools)
		defer delete(scores)
		for i in 0 ..< pools {
			switch {
			case i >= 200 && i < 210:
				scores[i] = 2.0
			case i%4 == 1 && i < 400:
				scores[i] = 1.0
			case:
				scores[i] = -0.5 + f32(i%7)*0.1
			}
		}
		run_op3_case(t, &ctx, &pipe, "equal-ties-at-cutoff", scores, KPOOL, TOP_K, POOL_TOP_K, pools*KPOOL)
	}

	// 2) NaN, -inf, +inf scores, including fewer valid pools than select_count (cutoff == 0u).
	{
		pools :: 300
		scores := make([]f32, pools)
		defer delete(scores)
		nan := transmute(f32)u32(0x7fc0_0000)
		for i in 0 ..< pools {
			switch {
			case i == 17 || i == 255:
				scores[i] = math.INF_F32
			case i%3 == 0:
				scores[i] = nan
			case i%3 == 1:
				scores[i] = -math.INF_F32
			case i < 30:
				scores[i] = f32(i) * 0.25
			case:
				scores[i] = -math.INF_F32
			}
		}
		run_op3_case(t, &ctx, &pipe, "nan-neginf-posinf", scores, KPOOL, TOP_K, POOL_TOP_K, pools*KPOOL)
	}

	// 3) select_count == pool_count (visible > top_k via 1 tail token).
	{
		pools :: 32
		scores := make([]f32, pools)
		defer delete(scores)
		for i in 0 ..< pools {
			scores[i] = f32(pools - i) * 0.1
		}
		run_op3_case(t, &ctx, &pipe, "select-all-pools", scores, KPOOL, TOP_K, POOL_TOP_K, pools*KPOOL + 1)
	}

	// 4) select_count == 1 with top-score ties.
	{
		pools :: 300
		scores := make([]f32, pools)
		defer delete(scores)
		for i in 0 ..< pools {
			scores[i] = (i == 42 || i == 199) ? 9.5 : f32(i%10) * 0.5
		}
		run_op3_case(t, &ctx, &pipe, "select-single-pool-tie", scores, KPOOL, KPOOL, POOL_TOP_K, pools*KPOOL + 1)
	}
}

// Prefill must be bitwise reproducible: the same prompt on the same
// executor gives the same logits and residual every time, with the router on
// the host (F32) or batched on the GPU (BF16), with every expert resident and
// with half of them on the CPU tier.
@(test)
test_qwen4_vk_hybrid_prefill_is_deterministic :: proc(t: ^testing.T) {
	REPEATS :: 5
	for router_bf16 in ([2]bool{false, true}) {
		for all_resident in ([2]bool{true, false}) {
			fx: Qwen4_Vk_Hybrid_Fixture
			if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx)) {
				return
			}
			defer qwen4_vk_hybrid_fixture_destroy(&fx)
			all_experts := fx.cfg.trunk_block_count*fx.shape.experts
			slab_limit := all_experts if all_resident else all_experts/2
			executor: Qwen4_Vk_Hybrid_Executor
			if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {vram_total_bytes = 1 << 30, slab_limit = slab_limit, router_bf16 = router_bf16}) {
				return
			}
			defer qwen4_vk_hybrid_destroy(&executor)
			if !executor.trunk_enabled {
				fmt.println("skipping prefill determinism test: GPU trunk unavailable")
				return
			}
			for &layer in executor.layers {
				if !testing.expect(t, layer.shared_gpu, "prefill fixture must run shared experts on the GPU") {
					return
				}
			}
			if all_resident && !qwen4_vk_hybrid_test_make_resident(t, &executor) {
				return
			}
			qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
			prompt := [?]i32{1, 2, 3, 5, 8, 13, 21, 34, 55, 4, 7, 11, 1, 8, 32, 17, 5, 20, 9, 14, 23, 6, 2, 30, 12, 19, 27, 3}
			trace_rows := len(prompt)*fx.cfg.trunk_block_count
			trace_ids := make([]u32, trace_rows*fx.cfg.expert_used_count)
			defer delete(trace_ids)
			trace_recorded := make([]bool, trace_rows)
			defer delete(trace_recorded)
			trace := Qwen4_Route_Trace{
				ids = trace_ids, recorded = trace_recorded, rows = len(prompt),
				layers = fx.cfg.trunk_block_count, top_k = fx.cfg.expert_used_count, record = true,
			}
			executor.route_trace = &trace
			defer executor.route_trace = nil
			want_logits := make([]f32, fx.cfg.vocab_size)
			defer delete(want_logits)
			want_res := make([]f32, len(fx.state.res_hc))
			defer delete(want_res)
			for repeat in 0 ..< REPEATS {
				qwen4_state_reset(&fx.state)
				logits, err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:], 0, true)
				if !testing.expectf(t, err == .None, "bf16=%v resident=%v repeat %d: %v", router_bf16, all_resident, repeat, err) {
					return
				}
				for &slot in executor.batch.expert_submits {
					testing.expect(t, !slot.in_flight, "prefill must retire expert submissions")
				}
				if repeat == 0 {
					for layer in 0 ..< trace.layers {
						testing.expect(t, trace_recorded[layer*trace.rows], "prefill must record the first route in each layer")
					}
					copy(want_logits, logits)
					copy(want_res, fx.state.res_hc)
					continue
				}
				for value, index in logits {
					if !testing.expectf(t, transmute(u32)value == transmute(u32)want_logits[index],
						"bf16=%v resident=%v repeat %d: logit %d is %v, first run %v", router_bf16, all_resident, repeat, index, value, want_logits[index]) {
						return
					}
				}
				for value, index in fx.state.res_hc {
					if !testing.expectf(t, transmute(u32)value == transmute(u32)want_res[index],
						"bf16=%v resident=%v repeat %d: residual %d differs", router_bf16, all_resident, repeat, index) {
						return
					}
				}
			}
		}
	}
}

@(test)
test_qwen4_vk_hybrid_batch_sparse_qsa_over_2048 :: proc(t: ^testing.T) {
	shape := QWEN4_VK_HYBRID_BATCH_SHAPE
	shape.seq = 6800
	shape.heads = 8
	shape.kv_heads = 1
	shape.v_heads = 16
	shape.indexer_heads = 16
	prompt := make([]i32, 6554)
	defer delete(prompt)
	for &tok, i in prompt {
		tok = i32((i*7 + 3) % shape.vocab)
	}
	for all_resident in ([2]bool{true, false}) {
		fx: Qwen4_Vk_Hybrid_Fixture
		if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx, shape)) {
			return
		}
		defer qwen4_vk_hybrid_fixture_destroy(&fx)
		all_experts := fx.cfg.trunk_block_count*fx.shape.experts
		slab_limit := all_experts if all_resident else all_experts/2
		executor: Qwen4_Vk_Hybrid_Executor
		if !qwen4_vk_hybrid_test_init(t, &executor, &fx, {max_seq = shape.seq, vram_total_bytes = 1 << 30, slab_limit = slab_limit}) {
			return
		}
		defer qwen4_vk_hybrid_destroy(&executor)
		if !executor.trunk_enabled {
			fmt.println("skipping sparse QSA >2048 test: GPU trunk unavailable")
			return
		}
		if all_resident && !qwen4_vk_hybrid_test_make_resident(t, &executor) {
			return
		}
		qwen4_vk_hybrid_set_freeze_promotions(&executor, true)

		// Prefill across op=3 (2049..4096) and op=7..9 (>4096 with kpool=4 -> rank_tiles > 4).
		all_stops := [?]int{3196, 4769, 5461, 6554}
		half_stops := [?]int{4769, 6554}
		stops := all_resident ? all_stops[:] : half_stops[:]
		for stop in stops {
			qwen4_state_reset(&fx.state)
			logits, prefill_err := qwen4_vk_hybrid_forward_batch(&fx.weights, &fx.state, &fx.scratch, &fx.pool, &executor, prompt[:stop], 0, true)
			if !testing.expectf(t, prefill_err == .None, "resident=%v prefill to %d failed: %v", all_resident, stop, prefill_err) {
				return
			}
			testing.expectf(t, qwen4_first_nonfinite(logits) < 0, "resident=%v prefill logits must be finite at pos %d", all_resident, stop)
			testing.expectf(t, qwen4_first_nonfinite(fx.state.res_hc) < 0, "resident=%v prefill residual must be finite at pos %d", all_resident, stop)

			snap: Qwen4_Vk_Hybrid_Snapshot
			if !testing.expect_value(t, qwen4_vk_hybrid_snapshot_init(&snap, &executor, &fx.state), Qwen4_Vk_Hybrid_Error.None) {
				return
			}
			defer qwen4_vk_hybrid_snapshot_destroy(&snap)
			verify_tokens := [4]i32{5, 11, 17, 23}
			verify_logits := make([]f32, len(verify_tokens)*fx.cfg.vocab_size)
			defer delete(verify_logits)
			res, verify_err := qwen4_vk_hybrid_verify_batch(&executor, &fx.state, verify_tokens[:], verify_logits, nil, &fx.scratch, &fx.pool, &snap)
			if !testing.expectf(t, verify_err == .None, "resident=%v verify at %d failed: %v", all_resident, stop, verify_err) {
				return
			}
			testing.expect_value(t, res.count, len(verify_tokens))
			testing.expectf(t, qwen4_first_nonfinite(verify_logits) < 0, "resident=%v verify logits must be finite at pos %d", all_resident, stop)
		}
	}
}

@(test)
test_qwen4_vk_hybrid_batch_qsa_nonfinite_and_zero_count_guards :: proc(t: ^testing.T) {
	ctx: vk.Compute_Context
	if err := vk.vk_init(&ctx); err != .None {
		fmt.printfln("skipping QSA nonfinite guard test: %v", err)
		return
	}
	defer vk.vk_destroy(&ctx)

	shader, shader_err := vk.load_shader("attn_qsa.spv", ctx = &ctx)
	if shader_err != .None {
		fmt.printfln("skipping QSA nonfinite guard test: %v", shader_err)
		return
	}
	defer vk.destroy_shader(&shader)

	pipe, pipe_err := vk.create_compute_pipeline(&ctx, shader, 16, u32(size_of(Qwen4_Vk_Hybrid_Qsa_Params)))
	if !testing.expect_value(t, pipe_err, vk.Vk_Error.None) {
		return
	}
	defer vk.destroy_compute_pipeline(&ctx, &pipe)

	HEADS :: 4
	HEAD_DIM :: 256
	KPOOL :: 16
	TOP_K :: 2048
	SEQ_LEN :: 2064
	LIST_WORDS :: TOP_K + KPOOL
	MAX_SPLITS :: 65
	SCRATCH_WORDS :: MAX_SPLITS * HEADS * (HEAD_DIM + 2)
	OUT_FLOATS :: HEADS * HEAD_DIM

	q_buf, q_err := vk.create_buffer(&ctx, u64(2*OUT_FLOATS)*size_of(f32), .Host_Visible, {.STORAGE_BUFFER})
	if !testing.expect_value(t, q_err, vk.Vk_Error.None) {
		return
	}
	defer vk.destroy_buffer(&ctx, &q_buf)
	mem.zero(q_buf.mapped, int(q_buf.size))

	scratch_buf, sc_err := vk.create_buffer(&ctx, u64(SCRATCH_WORDS)*size_of(f32), .Host_Visible, {.STORAGE_BUFFER})
	if !testing.expect_value(t, sc_err, vk.Vk_Error.None) {
		return
	}
	defer vk.destroy_buffer(&ctx, &scratch_buf)

	list_buf, l_err := vk.create_buffer(&ctx, u64(LIST_WORDS)*size_of(u32), .Host_Visible, {.STORAGE_BUFFER})
	if !testing.expect_value(t, l_err, vk.Vk_Error.None) {
		return
	}
	defer vk.destroy_buffer(&ctx, &list_buf)

	out_buf, o_err := vk.create_buffer(&ctx, u64(OUT_FLOATS)*size_of(f32), .Readback, {.STORAGE_BUFFER})
	if !testing.expect_value(t, o_err, vk.Vk_Error.None) {
		return
	}
	defer vk.destroy_buffer(&ctx, &out_buf)

	bindings: [16]^vk.Buffer
	for &b in bindings {
		b = &q_buf
	}
	bindings[12] = &scratch_buf
	bindings[13] = &list_buf
	bindings[14] = &out_buf

	arena, arena_err := vk.descriptor_arena_create(&ctx, 1, 16)
	if !testing.expect_value(t, arena_err, vk.Vk_Error.None) {
		return
	}
	defer vk.descriptor_arena_destroy(&ctx, &arena)
	set, set_err := vk.descriptor_arena_bind(&ctx, &arena, &pipe, bindings[:])
	if !testing.expect_value(t, set_err, vk.Vk_Error.None) {
		return
	}

	nan := transmute(f32)u32(0x7fc0_0000)

	// 1) op=10 (non-split) with token_list count == 0 must overwrite stale NaN in attn_out with 0.
	{
		out_vals := slice.from_ptr((^f32)(out_buf.mapped), OUT_FLOATS)
		for &v in out_vals {
			v = nan
		}
		list_vals := slice.from_ptr((^u32)(list_buf.mapped), LIST_WORDS)
		list_vals[0] = 0
		cmd, cmd_err := vk.cmd_begin(&ctx)
		if !testing.expect_value(t, cmd_err, vk.Vk_Error.None) {
			return
		}
		vk.cmd_bind_pipeline(&cmd, &pipe)
		qwen4_vk_hybrid_bind_set(&cmd, &pipe, set)
		params := Qwen4_Vk_Hybrid_Qsa_Params{
			operation   = qwen4_vk_hybrid_batch_qsa_operation_flags(10, 128),
			seq_len     = SEQ_LEN,
			pos_offset  = SEQ_LEN - 1,
			token_count = 1,
			max_seq     = SEQ_LEN,
			n_head      = HEADS,
			n_head_kv   = 1,
			head_dim    = HEAD_DIM,
			idx_heads   = 4,
			idx_dim     = 128,
			kpool       = KPOOL,
			top_k       = TOP_K,
			pool_top_k  = 128,
			scale       = 1.0 / 16.0,
		}
		vk.cmd_push_constants(&cmd, &pipe, &params, u32(size_of(params)))
		vk.cmd_dispatch(&cmd, 1, 1)
		vk.cmd_barrier_host_read(&cmd)
		if !testing.expect_value(t, vk.cmd_end_and_submit(&cmd), vk.Vk_Error.None) {
			return
		}
		for v, i in out_vals {
			if !testing.expectf(t, v == 0.0, "op=10 zero-count left non-zero at %d: %v", i, v) {
				return
			}
		}
	}

	// 2) op=14 merge with NaN payload in a zero-mass split and finite payload in another must remain finite.
	{
		sc_vals := slice.from_ptr((^f32)(scratch_buf.mapped), SCRATCH_WORDS)
		for h in 0 ..< HEADS {
			// Split 0: valid finite partial.
			b0 := h * (HEAD_DIM + 2)
			for d in 0 ..< HEAD_DIM {
				sc_vals[b0 + d] = 1.0
			}
			sc_vals[b0 + HEAD_DIM] = 0.0
			sc_vals[b0 + HEAD_DIM + 1] = 2.0
			// Split 1: mass == 0 with poisoned NaN payload.
			b1 := (HEADS + h) * (HEAD_DIM + 2)
			for d in 0 ..< HEAD_DIM {
				sc_vals[b1 + d] = nan
			}
			sc_vals[b1 + HEAD_DIM] = -math.INF_F32
			sc_vals[b1 + HEAD_DIM + 1] = 0.0
		}
		list_vals := slice.from_ptr((^u32)(list_buf.mapped), LIST_WORDS)
		list_vals[0] = 64 // 2 splits
		out_vals := slice.from_ptr((^f32)(out_buf.mapped), OUT_FLOATS)
		for &v in out_vals {
			v = nan
		}
		cmd, cmd_err := vk.cmd_begin(&ctx)
		if !testing.expect_value(t, cmd_err, vk.Vk_Error.None) {
			return
		}
		vk.cmd_bind_pipeline(&cmd, &pipe)
		qwen4_vk_hybrid_bind_set(&cmd, &pipe, set)
		params := Qwen4_Vk_Hybrid_Qsa_Params{
			operation   = qwen4_vk_hybrid_batch_qsa_operation_flags(14, 128),
			seq_len     = SEQ_LEN,
			pos_offset  = SEQ_LEN - 1,
			token_count = 1,
			max_seq     = SEQ_LEN,
			n_head      = HEADS,
			n_head_kv   = 1,
			head_dim    = HEAD_DIM,
			idx_heads   = 4,
			idx_dim     = 128,
			kpool       = KPOOL,
			top_k       = TOP_K,
			pool_top_k  = 128,
			scale       = 1.0 / 16.0,
		}
		vk.cmd_push_constants(&cmd, &pipe, &params, u32(size_of(params)))
		vk.cmd_dispatch(&cmd, HEADS, 1, 4)
		vk.cmd_barrier_host_read(&cmd)
		if !testing.expect_value(t, vk.cmd_end_and_submit(&cmd), vk.Vk_Error.None) {
			return
		}
		testing.expect(t, qwen4_first_nonfinite(out_vals) < 0, "op=14 must ignore NaN payload in zero-mass split")
		for v, i in out_vals {
			if !testing.expectf(t, math.abs(v - 0.25) < 1e-5, "op=14 out[%d]=%v want 0.25", i, v) {
				return
			}
		}
	}
}
