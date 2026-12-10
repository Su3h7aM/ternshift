package model

import "core:slice"
import vk "../vk"

@(private)
QWEN4_PREDICTION_MAX_LAYERS :: 64
@(private)
QWEN4_PREDICTION_BUCKETS :: 32
@(private)
QWEN4_PREDICTION_CONFIDENCE :: 3
@(private)
QWEN4_PREDICTION_MAX_PER_STEP :: 1
// Leave at least one transfer-ring slot free so speculative prefetches never
// starve the next token's demand-driven promotion.
@(private)
QWEN4_PREDICTION_MIN_RING_HEADROOM :: 2
@(private)
QWEN4_PREDICTION_BALANCED_INTERVAL :: 4
@(private)
QWEN4_PREDICTION_MAX_BACKOFF_SHIFT :: 4
@(private)
QWEN4_PREDICTION_MAX_BACKOFF_STEPS :: u64(32)

#assert(QWEN4_PREDICTION_MIN_RING_HEADROOM <= vk.TRANSFER_RING_SLOTS)

@(private)
Qwen4_Expert_Prediction_Cell :: struct {
	anchor, expert: u32,
	confidence:     u8,
}

@(private)
Qwen4_Expert_Prediction_Transfer :: struct {
	valid: bool,
	layer, expert, slab: int,
}

Qwen4_Expert_Prediction_Stats :: struct {
	submitted, bytes: u64,
	ready_hits, unavailable, wrong_route, interrupted: u64,
	confident, skipped_cap, skipped_ring, skipped_backoff, skipped_admit: u64,
}

@(private)
Qwen4_Expert_Predictor :: struct {
	enabled, balanced: bool,
	state: ^Qwen4_State,
	next_pos: int,
	next_submit_step: u64,
	miss_streak: u8,
	anchors: [QWEN4_PREDICTION_MAX_LAYERS]u32,
	table: [QWEN4_PREDICTION_MAX_LAYERS][QWEN4_PREDICTION_BUCKETS]Qwen4_Expert_Prediction_Cell,
	transfer: Qwen4_Expert_Prediction_Transfer,
	stats: Qwen4_Expert_Prediction_Stats,
}

@(private)
qwen4_prediction_observe :: proc(cell: ^Qwen4_Expert_Prediction_Cell, anchor: u32, route: []u32) {
	if cell.confidence == 0 || cell.anchor != anchor {
		cell^ = {anchor, route[0], 1}
	} else if slice.contains(route, cell.expert) {
		cell.confidence = min(cell.confidence+1, QWEN4_PREDICTION_CONFIDENCE+1)
	} else if cell.confidence <= 2 {
		cell^ = {anchor, route[0], 1}
	} else {
		cell.confidence -= 2
	}
}

@(private)
qwen4_prediction_estimate :: proc(cell: Qwen4_Expert_Prediction_Cell, anchor: u32) -> (u32, bool) {
	return cell.expert, cell.anchor == anchor && cell.confidence >= QWEN4_PREDICTION_CONFIDENCE
}

@(private)
qwen4_prediction_interrupt :: proc(predictor: ^Qwen4_Expert_Predictor) {
	if predictor.transfer.valid {
		predictor.stats.interrupted += 1
		predictor.transfer = {}
	}
	predictor.state = nil
}

@(private)
qwen4_prediction_backoff :: proc(predictor: ^Qwen4_Expert_Predictor, step: u64) {
	predictor.miss_streak = min(predictor.miss_streak+1, QWEN4_PREDICTION_MAX_BACKOFF_SHIFT)
	base := u64(predictor.balanced ? QWEN4_PREDICTION_BALANCED_INTERVAL : 1)
	delay := min(base << predictor.miss_streak, QWEN4_PREDICTION_MAX_BACKOFF_STEPS)
	predictor.next_submit_step = max(predictor.next_submit_step, step+delay)
}

@(private)
qwen4_prediction_settle :: proc(
	predictor: ^Qwen4_Expert_Predictor, route: []u32, snapshot_slab: i32, step: u64,
) {
	transfer := predictor.transfer
	if !slice.contains(route, u32(transfer.expert)) {
		predictor.stats.wrong_route += 1
		qwen4_prediction_backoff(predictor, step)
	} else if int(snapshot_slab) == transfer.slab {
		predictor.stats.ready_hits += 1
		predictor.miss_streak = 0
	} else {
		predictor.stats.unavailable += 1
		qwen4_prediction_backoff(predictor, step)
	}
	predictor.transfer = {}
}

@(private)
qwen4_prediction_step_cap :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, step: u64) -> (cap: int, ok: bool) {
	manager := &executor.residency
	demand_cap := min(manager.max_promotions_per_step, executor.decode_max_promotions_per_token)
	if executor.freeze_promotions || demand_cap <= 0 || manager.total_slabs == 0 {
		return 0, false
	}
	cap = min(
		manager.max_promotions_per_step,
		QWEN4_VK_HYBRID_MAX_ASYNC_PROMOTIONS_PER_TOKEN,
		demand_cap+QWEN4_PREDICTION_MAX_PER_STEP,
	)
	used := manager.step == step ? manager.promotions_this_step : 0
	return cap, used < cap
}

@(private)
qwen4_prediction_candidate_hits :: proc(
	manager: ^Residency_Manager, layer, expert: int, step: u64, balanced: bool,
) -> (hits: u32, ok: bool) {
	if layer < 0 || layer >= manager.layer_count || expert < 0 || expert >= manager.expert_count {
		return 0, false
	}
	index := layer*manager.expert_count+expert
	stat := manager.access[index]
	if manager.slab_for_expert[index] != -1 || !stat.touched ||
	   (balanced && (stat.last_step > step || step-stat.last_step > 1)) ||
	   (stat.demoted && step-min(step, stat.demote_step) < manager.promote_cooldown_steps) {
		return 0, false
	}
	hits = residency_decode_hits(stat, step)
	return hits, hits >= manager.promote_min_hits
}

@(private)
qwen4_prediction_admit :: proc(
	manager: ^Residency_Manager, layer, expert: int, step: u64, cap: int, margin: u32,
	selected: []u32, balanced: bool,
) -> (slab: int, considered: bool) {
	hits, ok := qwen4_prediction_candidate_hits(manager, layer, expert, step, balanced)
	if !ok {
		return -1, false
	}
	if residency_admit_decode(manager, layer, expert, step, cap, margin, selected, hits) != .Promoted {
		return -1, true
	}
	slab = residency_slab_for(manager, layer, expert)
	residency_reserve_upload(manager, slab)
	return slab, true
}

@(private)
qwen4_prediction_select_best :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, step: u64,
) -> (best_layer, best_expert: int, confident_count: u64) {
	predictor := &executor.expert_predictor
	manager := &executor.residency
	best_layer = -1
	best_expert = -1
	best_benefit := -1.0
	best_confidence := u8(0)
	targets := len(executor.decode_graph.layers)-1
	for offset in 0 ..< targets {
		layer := 1+(int(step%u64(targets))+offset)%targets
		anchor := predictor.anchors[layer]
		cell := predictor.table[layer][anchor%QWEN4_PREDICTION_BUCKETS]
		expert, confident := qwen4_prediction_estimate(cell, anchor)
		if !confident {
			continue
		}
		confident_count += 1
		if int(expert) >= manager.expert_count ||
		   (predictor.balanced && !qwen4_moe_cpu_is_warm(&executor.moe_cpu, layer, int(expert))) {
			continue
		}
		hits, eligible := qwen4_prediction_candidate_hits(manager, layer, int(expert), step, predictor.balanced)
		if !eligible {
			continue
		}
		benefit := residency_decode_benefit(manager, layer, f64(hits))
		if best_layer < 0 || benefit > best_benefit ||
		   (benefit == best_benefit && cell.confidence > best_confidence) {
			best_layer = layer
			best_expert = int(expert)
			best_benefit = benefit
			best_confidence = cell.confidence
		}
	}
	return best_layer, best_expert, confident_count
}

@(private)
qwen4_prediction_after_decode :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, state: ^Qwen4_State, pos: int,
) -> Qwen4_Vk_Hybrid_Error {
	predictor := &executor.expert_predictor
	graph := &executor.decode_graph
	manager := &executor.residency
	top_k := executor.weights.cfg.expert_used_count
	step := executor.decode_tokens
	if predictor.state != state || predictor.next_pos != pos {
		qwen4_prediction_interrupt(predictor)
	} else if predictor.transfer.valid {
		transfer := predictor.transfer
		route := qwen4_vk_decode_graph_readback(executor, transfer.layer)[2+2*top_k:]
		snapshot := slice.from_ptr((^i32)(graph.residency.mapped), len(manager.slab_for_expert))
		qwen4_prediction_settle(predictor, route, snapshot[transfer.layer*manager.expert_count+transfer.expert], step)
	}
	for layer in 1 ..< len(graph.layers) {
		route := qwen4_vk_decode_graph_readback(executor, layer)[2+2*top_k:]
		if predictor.state != nil {
			anchor := predictor.anchors[layer]
			qwen4_prediction_observe(&predictor.table[layer][anchor%QWEN4_PREDICTION_BUCKETS], anchor, route)
		}
		prior_route := qwen4_vk_decode_graph_readback(executor, layer-1)[2+2*top_k:]
		predictor.anchors[layer] = prior_route[0]
	}
	predictor.state = state
	predictor.next_pos = pos+1

	if pos+1 >= state.max_seq {
		return .None
	}
	cap, cap_ok := qwen4_prediction_step_cap(executor, step)
	if !cap_ok {
		predictor.stats.skipped_cap += 1
		return .None
	}
	if step < predictor.next_submit_step {
		predictor.stats.skipped_backoff += 1
		return .None
	}
	if vk.transfer_ring_available(&executor.promotion_ring) < QWEN4_PREDICTION_MIN_RING_HEADROOM {
		predictor.stats.skipped_ring += 1
		return .None
	}
	best_layer, best_expert, confident_count := qwen4_prediction_select_best(executor, step)
	predictor.stats.confident += confident_count
	if best_layer < 0 {
		if confident_count > 0 {
			predictor.stats.skipped_admit += 1
		}
		return .None
	}
	route := qwen4_vk_decode_graph_readback(executor, best_layer)[2+2*top_k:]
	slab, _ := qwen4_prediction_admit(manager, best_layer, best_expert, step, cap,
		executor.promote_hysteresis_margin, route, predictor.balanced)
	if slab < 0 {
		predictor.stats.skipped_admit += 1
		return .None
	}
	before := executor.promotion_ring.submitted
	qwen4_vk_hybrid_queue_promotion(executor, slab) or_return
	if executor.promotion_ring.submitted != before {
		predictor.transfer = {true, best_layer, best_expert, slab}
		interval := u64(predictor.balanced ? QWEN4_PREDICTION_BALANCED_INTERVAL : 1)
		predictor.next_submit_step = step+interval
		predictor.stats.submitted += 1
		predictor.stats.bytes += executor.promotion_ring.slot_bytes
	}
	return .None
}

qwen4_expert_prediction_account :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	predictor := &executor.expert_predictor
	predictor.stats = {}
	predictor.transfer = {}
	predictor.miss_streak = 0
	predictor.next_submit_step = 0
}

qwen4_expert_prediction_stats :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> (
	stats: Qwen4_Expert_Prediction_Stats, pending, enabled: bool,
) {
	predictor := &executor.expert_predictor
	enabled = predictor.enabled && executor.promotion_ring.timeline != 0 && qwen4_vk_decode_graph_supported(executor)
	return predictor.stats, predictor.transfer.valid, enabled
}
