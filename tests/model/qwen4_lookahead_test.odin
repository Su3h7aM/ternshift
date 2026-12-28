package model

import vk "../vk"
import "core:testing"

// Layers 0, 1 and 4 have two experts in VRAM, and VRAM is full. The last token
// used expert 2 of layer 3, which is not in VRAM. Layer 1 runs on the GPU.
@(test)
test_qwen4_lookahead_loads_before_use :: proc(t: ^testing.T) {
	LAYERS :: 5
	EXPERTS :: 3
	SLABS :: 6
	weights := Qwen4_Weights{cfg = {expert_used_count = 1, expert_count = EXPERTS}}
	history := [LAYERS]u32{0, 0, 0, 2, 0}
	slabs: [SLABS]Qwen4_Vk_Hybrid_Slab
	pool: [1]vk.Buffer
	executor := Qwen4_Vk_Hybrid_Executor{
		weights = &weights, decode_tokens = 10, slabs = slabs[:], slab_pool = pool[:],
		promotion_ring = {timeline = 1, slots = vk.TRANSFER_RING_MAX_SLOTS},
		lookahead = {history = history[:]},
	}
	manager := &executor.residency
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(manager, SLABS, LAYERS, EXPERTS)) {
		return
	}
	defer residency_manager_destroy(manager)
	// The coldest slabs belong to the layers that the GPU can read. The last
	// token used expert 0 of layer 4, so only expert 1 of layer 4 can leave.
	resident := [SLABS][2]int{{0, 0}, {0, 1}, {1, 0}, {1, 1}, {4, 0}, {4, 1}}
	hits := [SLABS]u32{1, 1, 1, 1, 1, 2}
	for expert, slab in resident {
		residency_place_expert(manager, slab, expert[0], expert[1])
		manager.access[expert[0]*EXPERTS+expert[1]] = {hits = hits[slab], last_step = 5, touched = true}
	}
	manager.access[4*EXPERTS].last_step = 9
	manager.access[3*EXPERTS+2] = {hits = 4, last_step = 9, touched = true}
	placement: [LAYERS*EXPERTS]i32
	copy(placement[:], manager.slab_for_expert)
	budget := Qwen4_Move_Budget{allowance_ns = 1e9, ns_per_byte = 1e-9}

	testing.expect_value(t, qwen4_lookahead_plan(&executor, &budget, placement[:], 1), Qwen4_Vk_Hybrid_Error.None)
	if !testing.expect_value(t, qwen4_lookahead_pending(&executor.lookahead), 1) {
		return
	}
	job := executor.lookahead.jobs[0]
	testing.expect_value(t, [3]int{job.layer, job.expert, job.slab}, [3]int{3, 2, 5})
	testing.expect_value(t, placement[4*EXPERTS+1], -1)

	ring := &executor.promotion_ring
	ring.tags[0] = job.slab
	ring.submitted = 1
	qwen4_lookahead_retire(&executor, &budget, placement[:], 3, 0)
	testing.expect_value(t, placement[3*EXPERTS+2], -1)
	late := executor
	qwen4_lookahead_retire(&executor, &budget, placement[:], 3, 1)
	testing.expect_value(t, placement[3*EXPERTS+2], 5)
	testing.expect_value(t, budget.late, 0)

	// The layer is already submitted: later tokens get the expert, this one does not.
	placement[3*EXPERTS+2] = -1
	qwen4_lookahead_retire(&late, &budget, placement[:], 4, 1)
	testing.expect_value(t, placement[3*EXPERTS+2], -1)
	testing.expect_value(t, budget.late, 1)
	testing.expect_value(t, residency_slab_for(manager, 3, 2), 5)
}
