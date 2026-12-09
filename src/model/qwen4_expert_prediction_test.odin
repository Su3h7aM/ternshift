package model

import "core:testing"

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
}

@(test)
qwen4_prediction_accounts_for_ready_late_wrong_and_interrupted :: proc(t: ^testing.T) {
	predictor: Qwen4_Expert_Predictor
	state: Qwen4_State
	prediction := Qwen4_Expert_Prediction_Transfer{true, 1, 7, 3}
	hit := [?]u32{5, 7}
	miss := [?]u32{5, 6}
	predictor.transfer = prediction
	qwen4_prediction_settle(&predictor, hit[:], 3)
	predictor.transfer = prediction
	qwen4_prediction_settle(&predictor, hit[:], RESIDENCY_UPLOAD_PENDING)
	predictor.transfer = prediction
	qwen4_prediction_settle(&predictor, miss[:], 3)
	predictor.transfer = prediction
	predictor.state = &state
	qwen4_prediction_interrupt(&predictor)
	qwen4_prediction_interrupt(&predictor)
	testing.expect_value(t, predictor.stats.ready_hits, u64(1))
	testing.expect_value(t, predictor.stats.unavailable, u64(1))
	testing.expect_value(t, predictor.stats.wrong_route, u64(1))
	testing.expect_value(t, predictor.stats.interrupted, u64(1))
	testing.expect(t, predictor.state == nil && !predictor.transfer.valid)
}
