package model

import "core:mem"
import "core:testing"

@(private = "file")
slab_test_record :: proc(total: u64) -> Qwen4_Expert_Record {
	return {
		gate = {0, 4},
		up   = {16, 4},
		down = {32, 4},
		total = total,
	}
}

@(private = "file")
slab_test_manager_init :: proc(
	manager: ^Residency_Manager, records: []Qwen4_Expert_Record,
	layer_count, experts, per_chunk: int, budget: u64, expandable := false,
) -> Qwen4_Error {
	largest: u64
	for record in records {
		largest = max(largest, record.total)
	}
	layout := residency_layout_for({
		expert_slab_bytes = largest,
		total_experts     = layer_count*experts,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES+budget,
	})
	return residency_manager_init(
		manager, layout, layer_count, experts,
		packing = {records, 16, 0, per_chunk, expandable},
	)
}

@(test)
test_qwen4_slab_accounting_unequal_sizes :: proc(t: ^testing.T) {
	KiB := u64(1024)
	sizes := [6]u64{588*KiB, 972*KiB, 1548*KiB, 600*KiB, 972*KiB, 1500*KiB}
	records: [6]Qwen4_Expert_Record
	for size, index in sizes {
		records[index] = slab_test_record(size)
	}
	manager: Residency_Manager
	err := residency_manager_init(
		&manager,
		residency_layout_for({
			expert_slab_bytes = 1600*KiB,
			total_experts     = 6,
			vram_budget_bytes = RESIDENCY_HEADROOM_BYTES+10000*KiB,
		}),
		2, 3,
		packing = {records[:], 16, 0, 1, true},
	)
	if !testing.expect_value(t, err, Qwen4_Error.None) {
		return
	}
	defer residency_manager_destroy(&manager)
	testing.expect_value(t, len(manager.pools), 4)
	real: u64
	slots: u64
	for record, index in records {
		stride := qwen4_slab_round(sizes[index])
		testing.expect_value(t, record.stride, stride)
		testing.expect_value(t, manager.pools[record.class].stride, stride)
		real += record.total
		slots += stride
	}
	testing.expect(t, slots-real < real/10, "rounded classes must waste little")
	testing.expect_value(t, manager.total_slabs, 6)
	testing.expect_value(t, manager.total_capacity, 6)
	testing.expect_value(t, manager.pool_chunks, 6)
	inv := slab_test_record(700 * KiB)
	inv.fused_gate_up = true
	inv.gate_up = {0, 64}
	inv.down = {128, 64}
	inv.total = 192
	testing.expect(t, qwen4_record_valid(inv))
}

@(test)
test_qwen4_slab_evict_refill_shrink_grow :: proc(t: ^testing.T) {
	KB := QWEN4_SLAB_CLASS_BYTES
	small := 10 * KB
	large := 23 * KB
	records: [10]Qwen4_Expert_Record
	for index in 0 ..< 5 {
		records[index] = slab_test_record(small)
		records[5+index] = slab_test_record(large)
	}
	manager: Residency_Manager
	budget := 2*(small+large)
	if !testing.expect_value(t, slab_test_manager_init(&manager, records[:], 2, 5, 4, budget), Qwen4_Error.None) {
		return
	}
	defer residency_manager_destroy(&manager)
	testing.expect_value(t, manager.total_slabs, 4)
	testing.expect_value(t, manager.pools[0].count, 2)
	testing.expect_value(t, manager.pools[1].count, 2)
	scores := [10]f32{40, 30, 20, 10, 0, 8, 7, 6, 5, 0}
	testing.expect_value(t, residency_preload_into_manager(&manager, scores[:]), 4)
	testing.expect_value(t, residency_stats(&manager).l1_bytes, budget)
	manager.promote_min_hits = 1
	manager.access[5+4].hits = 100
	testing.expect_value(t, residency_record_decode(&manager, 1, 4, 1, 8, 0, nil), Residency_Access.Promoted)
	testing.expect_value(t, residency_slab_for(&manager, 1, 1), -1)
	testing.expect(t, residency_slab_for(&manager, 1, 4) >= 0)
	testing.expect_value(t, residency_stats(&manager).l1_bytes, budget)
	testing.expect_value(t, residency_shrink_to_budget(&manager, RESIDENCY_HEADROOM_BYTES+2*small), 2)
	testing.expect_value(t, manager.total_slabs, 2)
	testing.expect_value(t, manager.pools[0].count, 2)
	testing.expect_value(t, manager.pools[1].count, 0)
	testing.expect_value(t, residency_stats(&manager).l1_bytes, 2*small)
	testing.expect_value(t, residency_shrink_to_budget(&manager, RESIDENCY_HEADROOM_BYTES+budget), 0)
	testing.expect_value(t, manager.total_slabs, 4)
	testing.expect_value(t, manager.pools[1].count, 2)
	scores[9] = 100
	testing.expect_value(t, residency_preload_into_manager(&manager, scores[:]), 2)
	testing.expect_value(t, residency_stats(&manager).l1_bytes, budget)
}

@(test)
test_qwen4_slab_uniform_stride_and_count :: proc(t: ^testing.T) {
	KiB := u64(1024)
	records := make([]Qwen4_Expert_Record, 40*256)
	defer delete(records)
	for &record, index in records {
		record = slab_test_record((700 if index < 20*256 else 900)*KiB)
	}
	manager: Residency_Manager
	budget := u64(50)*20*(700+900)*KiB
	plan := residency_layout_for({
		expert_slab_bytes = 900*KiB,
		total_experts     = len(records),
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES+budget,
	})
	if !testing.expect_value(
		t,
		residency_manager_init(
			&manager, plan, 40, 256,
			packing = {records, 16, 0, 256, false},
		),
		Qwen4_Error.None,
	) {
		return
	}
	defer residency_manager_destroy(&manager)
	testing.expect_value(t, len(manager.pools), 2)
	testing.expect_value(t, manager.pools[0].stride, u64(700*KiB))
	testing.expect_value(t, manager.pools[1].stride, u64(900*KiB))
	testing.expect(t, manager.pools[0].stride != qwen4_slab_round(700*KiB))
	testing.expect(t, plan.total_slabs < 2000)
	testing.expect_value(t, manager.total_slabs, 2000)
	testing.expect_value(t, manager.total_capacity, 2000)
}

@(test)
test_qwen4_slab_two_promotions_different_size :: proc(t: ^testing.T) {
	KB := QWEN4_SLAB_CLASS_BYTES
	records: [8]Qwen4_Expert_Record
	for index in 0 ..< 4 {
		records[index] = slab_test_record(10*KB)
		records[4+index] = slab_test_record(23*KB)
	}
	executor: Qwen4_Vk_Hybrid_Executor
	if !testing.expect_value(
		t,
		slab_test_manager_init(&executor.residency, records[:], 2, 4, 4, 2*(10*KB+23*KB)),
		Qwen4_Error.None,
	) {
		return
	}
	defer residency_manager_destroy(&executor.residency)
	manager := &executor.residency
	residency_place_expert(manager, 0, 0, 0)
	residency_place_expert(manager, 2, 1, 0)
	residency_reserve_upload(manager, 0)
	residency_reserve_upload(manager, 2)
	testing.expect(t, residency_slab_upload_pending(manager, manager.slabs[0]))
	testing.expect(t, residency_slab_upload_pending(manager, manager.slabs[2]))
	snapshot: [8]i32
	qwen4_slab_snapshot(manager, &snapshot)
	testing.expect_value(t, snapshot[0], i32(-2))
	testing.expect_value(t, snapshot[4], i32(-2))
	qwen4_vk_hybrid_finish_upload(&executor, 0, true)
	qwen4_vk_hybrid_finish_upload(&executor, 2, true)
	qwen4_slab_snapshot(manager, &snapshot)
	testing.expect_value(t, snapshot[0], i32(0+manager.pools[0].bias))
	testing.expect_value(t, snapshot[4], i32(2+manager.pools[1].bias))
	testing.expect_value(t, executor.counters.upload_bytes, 10*KB+23*KB)
}

@(test)
test_qwen4_slab_miss_during_eviction_skips_pending :: proc(t: ^testing.T) {
	KB := QWEN4_SLAB_CLASS_BYTES
	records: [8]Qwen4_Expert_Record
	for index in 0 ..< 4 {
		records[index] = slab_test_record(10*KB)
		records[4+index] = slab_test_record(23*KB)
	}
	manager: Residency_Manager
	if !testing.expect_value(t, slab_test_manager_init(&manager, records[:], 2, 4, 4, 2*(10*KB+23*KB)), Qwen4_Error.None) {
		return
	}
	defer residency_manager_destroy(&manager)
	manager.promote_min_hits = 1
	residency_place_expert(&manager, 0, 0, 0)
	residency_place_expert(&manager, 1, 0, 1)
	residency_place_expert(&manager, 2, 1, 1)
	residency_place_expert(&manager, 3, 1, 2)
	residency_reserve_upload(&manager, 2)
	manager.access[4+1].hits = 1
	manager.access[4+2].hits = 10
	manager.access[4+3].hits = 50
	testing.expect_value(t, residency_record_decode(&manager, 1, 3, 1, 8, 0, nil), Residency_Access.Promoted)
	testing.expect(t, residency_slab_upload_pending(&manager, manager.slabs[2]))
	testing.expect_value(t, residency_slab_for(&manager, 1, 1), -1)
	testing.expect(t, residency_slab_for(&manager, 1, 3) == 3)
	snapshot: [8]i32
	qwen4_slab_snapshot(&manager, &snapshot)
	testing.expect_value(t, snapshot[4+1], i32(-2))
	testing.expect_value(t, snapshot[4+2], i32(-1))
}

@(test)
test_qwen4_slab_vram_follow_class_counts :: proc(t: ^testing.T) {
	KB := QWEN4_SLAB_CLASS_BYTES
	records: [6]Qwen4_Expert_Record
	for index in 0 ..< 3 {
		records[index] = slab_test_record(10*KB)
		records[3+index] = slab_test_record(23*KB)
	}
	manager: Residency_Manager
	if !testing.expect_value(t, slab_test_manager_init(&manager, records[:], 2, 3, 1, 200*KB, true), Qwen4_Error.None) {
		return
	}
	defer residency_manager_destroy(&manager)
	offline, offline_err := make([]bool, len(manager.slabs), manager.allocator)
	if !testing.expect(t, offline_err == nil) {
		return
	}
	for &value in offline {
		value = true
	}
	manager.offline = offline
	manager.offline_slabs = manager.total_slabs
	for index in 3 ..< 6 {
		manager.access[index].hits = 100
	}
	residency_sync_counts(&manager, 2*10*KB)
	testing.expect_value(t, manager.pools[0].count, 2)
	testing.expect_value(t, manager.pools[1].count, 0)
	testing.expect_value(t, manager.offline_slabs, 2)
	residency_sync_counts(&manager, 2*10*KB+2*23*KB)
	testing.expect_value(t, manager.pools[0].count, 2)
	testing.expect_value(t, manager.pools[1].count, 2)
	testing.expect_value(t, manager.offline_slabs, 4)
	testing.expect_value(t, manager.total_slabs, 4)
}

@(test)
test_qwen4_slab_mixed :: proc(t: ^testing.T) {
	fixture: Qwen4_Vk_Hybrid_Fixture
	defer qwen4_vk_hybrid_fixture_destroy(&fixture)
	rng := Qwen4_Vk_Hybrid_Rng{state = 91}
	small := qwen4_vk_hybrid_fixture_random_expert(&fixture, &rng, 1024, 256, 256, 4, .IQ3_XXS)
	large := qwen4_vk_hybrid_fixture_random_expert(&fixture, &rng, 1024, 256, 256, 4, .Q5_K)
	blocks := [2]Qwen4_Block_Weights{
		{ffn_gate_exps = large, ffn_up_exps = large, ffn_down_exps = large},
		{ffn_gate_exps = small, ffn_up_exps = small, ffn_down_exps = small},
	}
	weights := Qwen4_Weights{blocks = blocks[:]}
	weights.cfg.trunk_block_count = 2
	weights.cfg.expert_count = 4
	executor := Qwen4_Vk_Hybrid_Executor{weights = &weights}
	manager := &executor.residency
	large_bytes := u64(expert_slice_bytes(large))
	small_bytes := u64(expert_slice_bytes(small))
	executor.scratch_layout = qwen4_slab_layout(large_bytes, large_bytes, large_bytes, 256)
	records, records_err := qwen4_expert_records_from_weights(&weights, 256)
	if !testing.expect_value(t, records_err, Qwen4_Error.None) {
		return
	}
	defer delete(records)
	large_stride := records[0].total
	small_stride := records[4].total
	packed := qwen4_slab_layout(small_bytes, small_bytes, small_bytes, 256)
	budget := 2*(large_stride+small_stride)
	plan := residency_layout_for({
		expert_slab_bytes = large_stride, total_experts = 8,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES+budget,
	})
	err := residency_manager_init(manager, plan, 2, 4, packing = {records, 256, 0, 3, false})
	if !testing.expect_value(t, err, Qwen4_Error.None) {
		return
	}
	defer residency_manager_destroy(manager)
	testing.expect_value(t, plan.total_slabs, 3)
	testing.expect_value(t, manager.total_slabs, 4)
	testing.expect_value(t, manager.pool_chunks, 2)
	layout := qwen4_layer_slab(&executor, 1)
	testing.expect_value(t, layout.slab_stride, small_stride)
	testing.expect_value(t, layout.up_offset, packed.up_offset)
	testing.expect_value(t, layout.down_offset, packed.down_offset)
	scores := [8]f32{1, 2, 0, 0, 10, 20, 30, 40}
	testing.expect_value(t, residency_preload_into_manager(manager, scores[:]), 4)
	testing.expect_value(t, residency_stats(manager).l1_bytes, budget)
	snapshot: [8]i32
	qwen4_slab_snapshot(manager, &snapshot)
	testing.expect_value(t, snapshot[7], i32(3))
	testing.expect_value(t, snapshot[6], i32(4))
	testing.expect_value(t, snapshot[5], i32(-1))
	entries: [1]Qwen4_Vk_Hybrid_Batched_Entry
	groups: [1]Qwen4_Vk_Hybrid_Batched_Group
	_, _, ok := qwen4_vk_hybrid_batched_plan(
		[]int{residency_slab_for(manager, 1, 2)}, []int{0}, 3, small_stride,
		packed.up_offset, packed.down_offset, entries[:], groups[:], 1, qwen4_slab_bias(manager, 1),
	)
	testing.expect(t, ok)
	testing.expect_value(t, groups[0].chunk, 1)
	testing.expect_value(t, u64(entries[0].down)*16, small_stride+packed.down_offset)
	staging := make([]u8, int(large_stride))
	defer delete(staging)
	staging[records[4].total] = 0xab
	testing.expect_value(t, qwen4_vk_hybrid_stage_expert(&executor, 1, 2, raw_data(staging)), Qwen4_Vk_Hybrid_Error.None)
	offsets := [3]u64{records[4].gate.offset, records[4].up.offset, records[4].down.offset}
	for offset in offsets {
		testing.expect_value(t, mem.compare(staging[offset:][:small_bytes], expert_slice(small, 2)), 0)
	}
	testing.expect_value(t, staging[records[4].total], u8(0xab))
	qwen4_vk_hybrid_finish_upload(&executor, residency_slab_for(manager, 1, 2), true)
	testing.expect_value(t, executor.counters.upload_bytes, records[4].total)
	manager.promote_min_hits = 1
	testing.expect_value(t, residency_record_decode(manager, 1, 0, 1, 1, 0, nil), Residency_Access.Promoted)
	testing.expect_value(t, residency_record_decode(manager, 1, 0, 2, 1, 0, nil), Residency_Access.Hit)
	testing.expect(t, residency_slab_for(manager, 1, 0) >= 2)
	testing.expect(t, residency_slab_for(manager, 0, 0) >= 0)
	testing.expect_value(t, manager.evictions, u64(1))
	testing.expect_value(t, residency_shrink_to_budget(manager, RESIDENCY_HEADROOM_BYTES+2*large_stride), 2)
	testing.expect_value(t, residency_decode_free_slab(manager, 1), -1)
	testing.expect_value(t, residency_shrink_to_budget(manager, plan.vram_budget_bytes), 0)
	testing.expect(t, residency_decode_free_slab(manager, 0) >= 0)
}

@(test)
test_qwen4_slab_budget :: proc(t: ^testing.T) {
	KB := QWEN4_SLAB_CLASS_BYTES
	records := make([]Qwen4_Expert_Record, 40*256)
	defer delete(records)
	for layer in 0 ..< 40 {
		size := 14 * KB if layer >= 10 else 23 * KB
		for expert in 0 ..< 256 {
			records[layer*256+expert] = slab_test_record(size)
		}
	}
	manager: Residency_Manager
	budget := u64(50)*(10*23+30*14)*KB
	if !testing.expect_value(
		t,
		residency_manager_init(
			&manager,
			Residency_Layout{expert_slab_bytes = 23*KB, total_experts = 40*256, vram_budget_bytes = RESIDENCY_HEADROOM_BYTES+budget},
			40, 256,
			packing = {records, 16, 0, 256, false},
		),
		Qwen4_Error.None,
	) {
		return
	}
	defer residency_manager_destroy(&manager)
	testing.expect_value(t, manager.total_slabs, 2000)
	testing.expect_value(t, manager.pool_chunks, 8)
	testing.expect_value(t, manager.pools[0].count, 500)
	testing.expect_value(t, manager.pools[1].count, 1500)
	testing.expect_value(t, manager.pools[1].first+manager.pools[1].bias, 512)
	testing.expect_value(t, budget/manager.pools[0].stride, u64(1413))
	manager2: Residency_Manager
	if !testing.expect_value(
		t,
		residency_manager_init(
			&manager2,
			Residency_Layout{expert_slab_bytes = 23*KB, total_experts = 40*256, vram_budget_bytes = RESIDENCY_HEADROOM_BYTES+budget},
			40, 256,
			packing = {records, 16, 401, 256, false},
		),
		Qwen4_Error.None,
	) {
		return
	}
	defer residency_manager_destroy(&manager2)
	testing.expect_value(t, manager2.total_slabs, 401)
	manager3: Residency_Manager
	if !testing.expect_value(
		t,
		residency_manager_init(
			&manager3,
			Residency_Layout{expert_slab_bytes = 23*KB, total_experts = 40*256, vram_budget_bytes = RESIDENCY_HEADROOM_BYTES+14*KB},
			40, 256,
			packing = {records, 16, 0, 256, false},
		),
		Qwen4_Error.None,
	) {
		return
	}
	defer residency_manager_destroy(&manager3)
	testing.expect_value(t, manager3.total_slabs, 1)
	testing.expect_value(t, manager3.pools[1].count, 1)
}

@(test)
test_qwen4_slab_layer_chunks_cover_growth :: proc(t: ^testing.T) {
	KB := QWEN4_SLAB_CLASS_BYTES
	records: [16]Qwen4_Expert_Record
	for index in 0 ..< 8 {
		records[index] = slab_test_record(10*KB)
		records[8+index] = slab_test_record(23*KB)
	}
	executor: Qwen4_Vk_Hybrid_Executor
	executor.slab_stride = QWEN4_VK_HYBRID_SLAB_CHUNK_BYTES/4
	manager := &executor.residency
	if !testing.expect_value(t, slab_test_manager_init(manager, records[:], 2, 8, 4, 2*(10*KB+23*KB), expandable = true), Qwen4_Error.None) {
		return
	}
	defer residency_manager_destroy(manager)
	testing.expect_value(t, qwen4_vk_hybrid_slabs_per_chunk(&executor), manager.slabs_per_chunk)
	// A cached command keeps the range of a small pool. It must include every
	// slab that the class can hold after the budget grows.
	first, count: [2]int
	for layer in 0 ..< 2 {
		first[layer], count[layer] = qwen4_slab_layer_chunks(&executor, layer)
		testing.expect(t, manager.layer_pools[layer].count < 8)
	}
	residency_shrink_to_budget(manager, RESIDENCY_HEADROOM_BYTES+8*(10*KB+23*KB))
	for layer in 0 ..< 2 {
		pool := manager.layer_pools[layer]
		testing.expect_value(t, pool.count, 8)
		last := (pool.first+pool.count-1+pool.bias)/manager.slabs_per_chunk
		testing.expect_value(t, (pool.first+pool.bias)/manager.slabs_per_chunk, first[layer])
		testing.expect(t, last < first[layer]+count[layer])
	}
}
