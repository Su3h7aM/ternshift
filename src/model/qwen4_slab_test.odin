package model

import "core:mem"
import "core:testing"

@(test)
test_qwen4_slab_marginal_heat :: proc(t: ^testing.T) {
	classes: [2]Qwen4_Slab_Class
	classes[0].layers = 1
	classes[0].slab_stride = 3
	classes[1].layers = 1
	classes[1].slab_stride = 2
	layers := [2]^Qwen4_Slab_Class{&classes[0], &classes[1]}
	scores: [24]f32
	for expert in 0 ..< 12 {
		scores[expert] = expert >= 8 ? 28 : 1
		scores[12+expert] = 10
	}
	profile := Residency_Profile{layer_count = 2, expert_count = 12, scores = scores[:]}
	uniform, _ := qwen4_slab_partition(classes[:], 2, 12, 16, 4, 40)
	testing.expect_value(t, uniform, 16)
	baseline := 112 + classes[0].count-4 + classes[1].count*10
	total, chunks := qwen4_slab_partition(classes[:], 2, 12, 16, 4, 40, &profile, layers[:])
	testing.expect_value(t, total, 16)
	testing.expect_value(t, chunks, 4)
	testing.expect_value(t, classes[0].count, 4)
	testing.expect_value(t, classes[1].count, 12)
	testing.expect_value(t, classes[1].first, 4)
	testing.expect(t, classes[0].count*3+classes[1].count*2 <= 40)
	testing.expect(t, 112+classes[1].count*10 > baseline)
	scores[0] = -1
	_, _ = qwen4_slab_partition(classes[:], 2, 12, 16, 4, 40, &profile, layers[:])
	testing.expect_value(t, classes[0].count, 8)
	scores[0] = 1
	total, _ = qwen4_slab_partition(classes[:], 2, 12, 0, 4, 27, &profile, layers[:])
	testing.expect_value(t, total, 11)
	testing.expect_value(t, classes[1].count, 7)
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
	executor := Qwen4_Vk_Hybrid_Executor{weights = &weights}
	manager := &executor.residency
	large_bytes := u64(expert_slice_bytes(large))
	small_bytes := u64(expert_slice_bytes(small))
	executor.scratch_layout = qwen4_slab_layout(large_bytes, large_bytes, large_bytes, 256)
	packed := qwen4_slab_layout(small_bytes, small_bytes, small_bytes, 256)
	budget := 2*(executor.slab_stride+packed.slab_stride)
	plan := residency_layout_for({
		expert_slab_bytes = executor.slab_stride, total_experts = 8,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES+budget,
	})
	err := residency_manager_init(manager, plan, 2, 4, packing = {blocks[:], 256, 0, 3})
	if !testing.expect_value(t, err, Qwen4_Error.None) {
		return
	}
	defer residency_manager_destroy(manager)
	testing.expect_value(t, plan.total_slabs, 3)
	testing.expect_value(t, manager.total_slabs, 4)
	testing.expect_value(t, manager.pool_chunks, 2)
	testing.expect_value(t, qwen4_layer_slab(&executor, 1)^, packed)
	testing.expect_value(t, (packed.up_offset|packed.down_offset|packed.slab_stride)%256, u64(0))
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
		[]int{residency_slab_for(manager, 1, 2)}, []int{0}, 3, packed.slab_stride,
		packed.up_offset, packed.down_offset, entries[:], groups[:], 1, qwen4_slab_bias(manager, 1),
	)
	testing.expect(t, ok)
	testing.expect_value(t, groups[0].chunk, 1)
	testing.expect_value(t, u64(entries[0].down)*16, packed.slab_stride+packed.down_offset)
	staging := make([]u8, int(executor.slab_stride))
	defer delete(staging)
	staging[packed.slab_stride] = 0xab
	testing.expect_value(t, qwen4_vk_hybrid_stage_expert(&executor, 1, 2, raw_data(staging)), Qwen4_Vk_Hybrid_Error.None)
	offsets := [3]u64{0, packed.up_offset, packed.down_offset}
	for offset in offsets {
		testing.expect_value(t, mem.compare(staging[offset:][:small_bytes], expert_slice(small, 2)), 0)
	}
	testing.expect_value(t, staging[packed.slab_stride], u8(0xab))
	qwen4_vk_hybrid_finish_upload(&executor, residency_slab_for(manager, 1, 2), true)
	testing.expect_value(t, executor.counters.upload_bytes, packed.slab_stride)
	manager.promote_min_hits = 1
	testing.expect_value(t, residency_record_decode(manager, 1, 0, 1, 1, 0, nil), Residency_Access.Promoted)
	testing.expect_value(t, residency_record_decode(manager, 1, 0, 2, 1, 0, nil), Residency_Access.Hit)
	testing.expect(t, residency_slab_for(manager, 1, 0) >= 2)
	testing.expect(t, residency_slab_for(manager, 0, 0) >= 0)
	testing.expect_value(t, manager.evictions, u64(1))
	testing.expect_value(t, residency_shrink_to_budget(manager, RESIDENCY_HEADROOM_BYTES+2*executor.slab_stride), 2)
	testing.expect_value(t, residency_decode_free_slab(manager, 1), -1)
	testing.expect_value(t, residency_shrink_to_budget(manager, plan.vram_budget_bytes), 0)
	testing.expect_value(t, residency_decode_free_slab(manager, 1), 2)
}

@(test)
test_qwen4_slab_budget :: proc(t: ^testing.T) {
	classes := [2]Qwen4_Slab_Class{
		{layout = {slab_stride = 1456*1024}, layers = 10},
		{layout = {slab_stride = 856*1024}, layers = 30},
	}
	budget := u64(40*1006*1024*50)
	total, chunks := qwen4_slab_partition(classes[:], 40, 256, 0, 256, budget)
	testing.expect_value(t, total, 2000)
	testing.expect_value(t, chunks, 8)
	testing.expect_value(t, classes[0].count, 500)
	testing.expect_value(t, classes[1].count, 1500)
	testing.expect_value(t, classes[1].first+classes[1].bias, 512)
	testing.expect_value(t, budget/classes[0].slab_stride, u64(1381))
	total, _ = qwen4_slab_partition(classes[:], 40, 256, 401, 256, budget)
	testing.expect_value(t, total, 401)
	total, _ = qwen4_slab_partition(classes[:], 40, 256, 0, 256, 856*1024)
	testing.expect_value(t, total, 1)
	testing.expect_value(t, classes[1].count, 1)
}

@(test)
test_qwen4_slab_uniform :: proc(t: ^testing.T) {
	executor: Qwen4_Vk_Hybrid_Executor
	executor.scratch_layout = qwen4_slab_layout(98_304, 98_304, 98_304, 256)
	manager := &executor.residency
	layout := Residency_Layout{
		expert_slab_bytes = executor.slab_stride,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES+3*executor.slab_stride,
	}
	if !testing.expect_value(t, residency_manager_init(manager, layout, 2, 4), Qwen4_Error.None) {
		return
	}
	defer residency_manager_destroy(manager)
	testing.expect_value(t, len(manager.pools), 0)
	testing.expect_value(t, manager.total_slabs, 3)
	testing.expect(t, qwen4_layer_slab(&executor, 1) == &executor.scratch_layout)
	residency_place_expert(manager, 0, 1, 2)
	snapshot: [8]i32
	qwen4_slab_snapshot(manager, &snapshot)
	for slab, index in snapshot {
		testing.expect_value(t, slab, manager.slab_for_expert[index])
	}
}
