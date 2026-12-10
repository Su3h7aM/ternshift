package model

import "core:testing"
import vk "../vk"

@(test)
qwen4_prediction_learns_and_retracts :: proc(t: ^testing.T) {
	cell: Qwen4_Expert_Prediction_Cell
	first := [?]u32{7, 9}
	reordered := [?]u32{9, 7}
	changed := [?]u32{11, 12}
	for _ in 0 ..< QWEN4_PREDICTION_CONFIDENCE-1 {
		_, confident := qwen4_prediction_estimate(cell, 5)
		testing.expect(t, !confident)
		qwen4_prediction_observe(&cell, 5, first[:])
	}
	qwen4_prediction_observe(&cell, 5, reordered[:])
	expert, confident := qwen4_prediction_estimate(cell, 5)
	testing.expect(t, confident)
	testing.expect_value(t, expert, u32(7))
	_, collision := qwen4_prediction_estimate(cell, 5+QWEN4_PREDICTION_BUCKETS)
	testing.expect(t, !collision)

	qwen4_prediction_observe(&cell, 5, changed[:])
	_, confident = qwen4_prediction_estimate(cell, 5)
	testing.expect(t, !confident)
	for _ in 0 ..< QWEN4_PREDICTION_CONFIDENCE {
		qwen4_prediction_observe(&cell, 5, changed[:])
	}
	expert, confident = qwen4_prediction_estimate(cell, 5)
	testing.expect(t, confident)
	testing.expect_value(t, expert, u32(11))
}

@(test)
qwen4_prediction_respects_admission_and_upload_state :: proc(t: ^testing.T) {
	manager: Residency_Manager
	layout := Residency_Layout{expert_slab_bytes = 1024, vram_budget_bytes = RESIDENCY_HEADROOM_BYTES+2048}
	if !testing.expect_value(t, residency_manager_init(&manager, layout, 2, 4), Qwen4_Error.None) {
		return
	}
	defer residency_manager_destroy(&manager)
	manager.promote_min_hits = 1
	route := [?]u32{1}
	residency_touch_decode(&manager, 1, 1, 2)
	_, stale := qwen4_prediction_admit(&manager, 1, 1, 4, 1, 3, route[:], true)
	testing.expect(t, !stale)
	capped, checked_cap := qwen4_prediction_admit(&manager, 1, 1, 4, 0, 3, route[:], false)
	testing.expect(t, checked_cap)
	testing.expect_value(t, capped, -1)
	slab, considered := qwen4_prediction_admit(&manager, 1, 1, 4, 1, 3, route[:], false)
	if !testing.expect(t, considered && slab >= 0) {
		return
	}
	testing.expect_value(t, residency_slab_for(&manager, 1, 1), -1)
	_, pending := qwen4_prediction_admit(&manager, 1, 1, 5, 1, 3, route[:], false)
	testing.expect(t, !pending)
	testing.expect_value(t, manager.promotions, u64(1))
	testing.expect_value(t, manager.expert_hits+manager.expert_misses, u64(0))

	executor := Qwen4_Vk_Hybrid_Executor{residency = manager}
	qwen4_vk_hybrid_finish_upload(&executor, slab, false)
	testing.expect_value(t, executor.residency.slab_for_expert[5], i32(-1))
	testing.expect_value(t, executor.residency.used_slabs, 0)
	slab, considered = qwen4_prediction_admit(&executor.residency, 1, 1, 5, 1, 3, route[:], false)
	if !testing.expect(t, considered && slab >= 0) {
		return
	}
	qwen4_vk_hybrid_finish_upload(&executor, slab, true)
	testing.expect_value(t, residency_slab_for(&executor.residency, 1, 1), slab)
	_, resident := qwen4_prediction_admit(&executor.residency, 1, 1, 6, 1, 3, route[:], false)
	testing.expect(t, !resident)

	// Demoted expert on cooldown is filtered out before victim search.
	executor.residency.access[6] = {hits = 4, last_step = 6, demote_step = 5, touched = true, demoted = true}
	_, cooled := qwen4_prediction_candidate_hits(&executor.residency, 1, 2, 6, false)
	testing.expect(t, !cooled)
}

@(test)
qwen4_prediction_accounts_for_ready_late_wrong_and_interrupted :: proc(t: ^testing.T) {
	predictor: Qwen4_Expert_Predictor
	state: Qwen4_State
	prediction := Qwen4_Expert_Prediction_Transfer{true, 1, 7, 3}
	hit := [?]u32{5, 7}
	miss := [?]u32{5, 6}
	predictor.transfer = prediction
	qwen4_prediction_settle(&predictor, hit[:], 3, 10)
	testing.expect_value(t, predictor.miss_streak, u8(0))
	predictor.transfer = prediction
	qwen4_prediction_settle(&predictor, hit[:], RESIDENCY_UPLOAD_PENDING, 11)
	testing.expect_value(t, predictor.miss_streak, u8(1))
	predictor.transfer = prediction
	qwen4_prediction_settle(&predictor, miss[:], 3, 13)
	testing.expect_value(t, predictor.miss_streak, u8(2))
	predictor.transfer = prediction
	predictor.state = &state
	qwen4_prediction_interrupt(&predictor)
	qwen4_prediction_interrupt(&predictor)
	testing.expect_value(t, predictor.stats.ready_hits, u64(1))
	testing.expect_value(t, predictor.stats.unavailable, u64(1))
	testing.expect_value(t, predictor.stats.wrong_route, u64(1))
	testing.expect_value(t, predictor.stats.interrupted, u64(1))
	testing.expect_value(t, predictor.miss_streak, u8(2))
	testing.expect(t, predictor.state == nil && !predictor.transfer.valid)
}

@(test)
qwen4_prediction_progresses_under_saturated_demand_and_preserves_ring_headroom :: proc(t: ^testing.T) {
	executor: Qwen4_Vk_Hybrid_Executor
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&executor.residency, 3, 4, 4)) {
		return
	}
	defer residency_manager_destroy(&executor.residency)
	executor.residency.promote_min_hits = 1
	executor.decode_max_promotions_per_token = QWEN4_VK_HYBRID_DEFAULT_DECODE_MAX_PROMOTIONS_PER_TOKEN
	executor.promotion_ring = {timeline = 1, submitted = 0, retired = 0}

	// Simulate reactive demand consuming its full default budget (1/1) on step 1.
	route0 := [?]u32{0}
	testing.expect_value(t, residency_record_decode(&executor.residency, 0, 0, 1, 1, 0, route0[:]), Residency_Access.Promoted)
	executor.promotion_ring.submitted = 1
	testing.expect_value(t, executor.residency.promotions_this_step, 1)

	// Speculative prefetch still gets 1 slot on the same step (total <= MAX_ASYNC_PROMOTIONS_PER_TOKEN).
	cap, ok := qwen4_prediction_step_cap(&executor, 1)
	testing.expect(t, ok)
	testing.expect_value(t, cap, 2)
	testing.expect(t, vk.transfer_ring_available(&executor.promotion_ring) >= QWEN4_PREDICTION_MIN_RING_HEADROOM)

	residency_touch_decode(&executor.residency, 1, 2, 1)
	route1 := [?]u32{1}
	slab, considered := qwen4_prediction_admit(&executor.residency, 1, 2, 1, cap, 0, route1[:], false)
	testing.expect(t, considered && slab >= 0)
	testing.expect_value(t, executor.residency.promotions_this_step, 2)

	// A second speculative prefetch on the same step is blocked by the async ceiling.
	_, second_ok := qwen4_prediction_step_cap(&executor, 1)
	testing.expect(t, !second_ok)

	// With 2 transfers in flight on a 3-slot ring, 1 slot stays reserved for next step's real demand.
	executor.promotion_ring.submitted = 2
	testing.expect_value(t, vk.transfer_ring_available(&executor.promotion_ring), 1)
	testing.expect(t, vk.transfer_ring_available(&executor.promotion_ring) < QWEN4_PREDICTION_MIN_RING_HEADROOM)
	testing.expect_value(t, qwen4_vk_hybrid_async_promotion_cap(&executor, 2), 1)

	// Verify after_decode skips due to ring headroom without touching slabs.
	weights := Qwen4_Weights{cfg = {expert_used_count = 1, expert_count = 4}}
	layers: [2]Qwen4_Vk_Decode_Layer
	readbacks := [2][5]u32{{0, 1, 0, 0, 0}, {0, 1, 0, 0, 0}}
	snapshot: [12]i32
	for &s in snapshot {
		s = -1
	}
	state := Qwen4_State{max_seq = 16}
	executor.weights = &weights
	executor.decode_graph = {
		layers = layers[:],
		route_readback = {mapped = &readbacks[0][0]},
		residency = {mapped = &snapshot[0]},
	}
	executor.decode_tokens = 2
	executor.expert_predictor.enabled = true
	testing.expect_value(t, qwen4_prediction_after_decode(&executor, &state, 2), Qwen4_Vk_Hybrid_Error.None)
	testing.expect_value(t, executor.expert_predictor.stats.skipped_ring, u64(1))
	testing.expect_value(t, executor.expert_predictor.stats.submitted, u64(0))
}

@(test)
qwen4_prediction_backs_off_on_waste_and_recovers_on_ready_hit :: proc(t: ^testing.T) {
	// Performance profile: exponential backoff 2 -> 4 -> 8 -> 16, immediate reset on ready_hit.
	perf: Qwen4_Expert_Predictor
	pred := Qwen4_Expert_Prediction_Transfer{true, 1, 3, 0}
	hit := [?]u32{3}
	miss := [?]u32{1}

	perf.transfer = pred
	qwen4_prediction_settle(&perf, miss[:], 0, 10)
	testing.expect_value(t, perf.next_submit_step, u64(12))

	perf.transfer = pred
	qwen4_prediction_settle(&perf, miss[:], 0, 12)
	testing.expect_value(t, perf.next_submit_step, u64(16))

	perf.transfer = pred
	qwen4_prediction_settle(&perf, hit[:], RESIDENCY_UPLOAD_PENDING, 16)
	testing.expect_value(t, perf.next_submit_step, u64(24))

	perf.transfer = pred
	qwen4_prediction_settle(&perf, miss[:], 0, 24)
	testing.expect_value(t, perf.next_submit_step, u64(40))

	perf.transfer = pred
	qwen4_prediction_settle(&perf, miss[:], 0, 40)
	testing.expect_value(t, perf.next_submit_step, u64(56)) // capped at 1 << 4 = 16

	perf.transfer = pred
	qwen4_prediction_settle(&perf, hit[:], 0, 56)
	testing.expect_value(t, perf.miss_streak, u8(0))

	// Balanced profile: base interval 4 -> backoff 8 -> 16 -> 32 (capped).
	bal := Qwen4_Expert_Predictor{balanced = true}
	bal.transfer = pred
	qwen4_prediction_settle(&bal, miss[:], 0, 10)
	testing.expect_value(t, bal.next_submit_step, u64(18))

	bal.transfer = pred
	qwen4_prediction_settle(&bal, miss[:], 0, 18)
	testing.expect_value(t, bal.next_submit_step, u64(34))

	bal.transfer = pred
	qwen4_prediction_settle(&bal, miss[:], 0, 34)
	testing.expect_value(t, bal.next_submit_step, u64(66)) // capped at 32

	bal.transfer = pred
	qwen4_prediction_settle(&bal, miss[:], 0, 66)
	testing.expect_value(t, bal.next_submit_step, u64(98)) // stays capped at 32
}

@(test)
qwen4_prediction_enforces_limits_and_fallback :: proc(t: ^testing.T) {
	executor: Qwen4_Vk_Hybrid_Executor
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&executor.residency, 2, 4, 2)) {
		return
	}
	defer residency_manager_destroy(&executor.residency)
	executor.decode_max_promotions_per_token = 1

	// Freeze disables speculative prefetch.
	executor.freeze_promotions = true
	_, ok := qwen4_prediction_step_cap(&executor, 1)
	testing.expect(t, !ok)
	executor.freeze_promotions = false

	// Zero decode promotion cap disables speculative prefetch.
	executor.decode_max_promotions_per_token = 0
	_, ok = qwen4_prediction_step_cap(&executor, 1)
	testing.expect(t, !ok)
	executor.decode_max_promotions_per_token = 1

	// Manager max_promotions_per_step = 1 is never exceeded once demand used it.
	executor.residency.max_promotions_per_step = 1
	executor.residency.step = 1
	executor.residency.promotions_this_step = 1
	cap, ok2 := qwen4_prediction_step_cap(&executor, 1)
	testing.expect_value(t, cap, 1)
	testing.expect(t, !ok2)
	executor.residency.max_promotions_per_step = RESIDENCY_DEFAULT_MAX_PROMOTIONS_PER_STEP

	// Without timeline semaphore, prediction reports disabled and ring has 0 headroom.
	executor.expert_predictor.enabled = true
	executor.promotion_ring.timeline = 0
	_, _, enabled := qwen4_expert_prediction_stats(&executor)
	testing.expect(t, !enabled)
	testing.expect_value(t, vk.transfer_ring_available(&executor.promotion_ring), 0)

	// End of sequence (pos+1 >= max_seq) does not submit or count as a skip.
	weights := Qwen4_Weights{cfg = {expert_used_count = 1, expert_count = 4}}
	layers: [2]Qwen4_Vk_Decode_Layer
	readbacks := [2][5]u32{{0, 1, 0, 0, 0}, {0, 1, 0, 0, 0}}
	snapshot: [8]i32
	state := Qwen4_State{max_seq = 4}
	executor.weights = &weights
	executor.decode_graph = {
		layers = layers[:],
		route_readback = {mapped = &readbacks[0][0]},
		residency = {mapped = &snapshot[0]},
	}
	executor.promotion_ring = {timeline = 1}
	executor.decode_tokens = 3
	testing.expect_value(t, qwen4_prediction_after_decode(&executor, &state, 3), Qwen4_Vk_Hybrid_Error.None)
	testing.expect_value(t, executor.expert_predictor.stats.submitted, u64(0))
	testing.expect_value(t, executor.expert_predictor.stats.skipped_cap, u64(0))
	testing.expect_value(t, executor.expert_predictor.stats.skipped_ring, u64(0))
	testing.expect_value(t, executor.expert_predictor.stats.skipped_backoff, u64(0))
}

@(test)
qwen4_prediction_selects_highest_benefit_candidate_past_ineligible_layers :: proc(t: ^testing.T) {
	executor: Qwen4_Vk_Hybrid_Executor
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&executor.residency, 4, 4, 4)) {
		return
	}
	defer residency_manager_destroy(&executor.residency)
	executor.residency.promote_min_hits = 2
	executor.residency.promote_cooldown_steps = 10
	layers: [4]Qwen4_Vk_Decode_Layer
	executor.decode_graph.layers = layers[:]

	// Layer 1: confident but on demotion cooldown (must not block layers 2 and 3).
	executor.expert_predictor.anchors[1] = 1
	executor.expert_predictor.table[1][1] = {anchor = 1, expert = 0, confidence = QWEN4_PREDICTION_CONFIDENCE}
	executor.residency.access[1*4+0] = {hits = 8, last_step = 5, demote_step = 4, touched = true, demoted = true}

	// Layer 2: confident and eligible with 3 hits.
	executor.expert_predictor.anchors[2] = 2
	executor.expert_predictor.table[2][2] = {anchor = 2, expert = 1, confidence = QWEN4_PREDICTION_CONFIDENCE}
	executor.residency.access[2*4+1] = {hits = 3, last_step = 5, touched = true}

	// Layer 3: confident and eligible with 6 hits (higher benefit, must win).
	executor.expert_predictor.anchors[3] = 3
	executor.expert_predictor.table[3][3] = {anchor = 3, expert = 2, confidence = QWEN4_PREDICTION_CONFIDENCE}
	executor.residency.access[3*4+2] = {hits = 6, last_step = 5, touched = true}

	layer, expert, confident := qwen4_prediction_select_best(&executor, 5)
	testing.expect_value(t, confident, u64(3))
	testing.expect_value(t, layer, 3)
	testing.expect_value(t, expert, 2)
}
