package model

import "core:slice"

@(private)
QWEN4_PREDICTION_MAX_LAYERS :: 64
@(private)
QWEN4_PREDICTION_BUCKETS :: 32
@(private)
QWEN4_PREDICTION_CONFIDENCE :: 3
@(private)
QWEN4_PREDICTION_BALANCED_INTERVAL :: 4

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
}

@(private)
Qwen4_Expert_Predictor :: struct {
	enabled, balanced, account: bool,
	state: ^Qwen4_State,
	next_pos: int,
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
qwen4_prediction_settle :: proc(predictor: ^Qwen4_Expert_Predictor, route: []u32, snapshot_slab: i32) {
	transfer := predictor.transfer
	if !slice.contains(route, u32(transfer.expert)) {
		predictor.stats.wrong_route += 1
	} else if int(snapshot_slab) == transfer.slab {
		predictor.stats.ready_hits += 1
	} else {
		predictor.stats.unavailable += 1
	}
	predictor.transfer = {}
}

@(private)
qwen4_prediction_admit :: proc(
	manager: ^Residency_Manager, layer, expert: int, step: u64, cap: int, margin: u32,
	selected: []u32, balanced: bool,
) -> (slab: int, considered: bool) {
	index := layer*manager.expert_count+expert
	stat := manager.access[index]
	if manager.slab_for_expert[index] != -1 || !stat.touched ||
	   (balanced && (stat.last_step > step || step-stat.last_step > 1)) {
		return -1, false
	}
	hits := residency_decode_hits(stat, step)
	if hits < manager.promote_min_hits {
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
qwen4_prediction_after_decode :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, state: ^Qwen4_State, pos: int,
) -> Qwen4_Vk_Hybrid_Error {
	predictor := &executor.expert_predictor
	graph := &executor.decode_graph
	manager := &executor.residency
	top_k := executor.weights.cfg.expert_used_count
	if predictor.state != state || predictor.next_pos != pos {
		qwen4_prediction_interrupt(predictor)
	} else if predictor.transfer.valid {
		transfer := predictor.transfer
		route := qwen4_vk_decode_graph_readback(executor, transfer.layer)[2+2*top_k:]
		snapshot := slice.from_ptr((^i32)(graph.residency.mapped), len(manager.slab_for_expert))
		qwen4_prediction_settle(predictor, route, snapshot[transfer.layer*manager.expert_count+transfer.expert])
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

	step := executor.decode_tokens
	cap := min(manager.max_promotions_per_step, qwen4_vk_hybrid_async_promotion_cap(executor, step))
	if manager.promotions_this_step >= cap || pos+1 >= state.max_seq ||
	   (predictor.balanced && step%QWEN4_PREDICTION_BALANCED_INTERVAL != 0) {
		return .None
	}
	targets := len(graph.layers)-1
	for offset in 0 ..< targets {
		layer := 1+(int(step%u64(targets))+offset)%targets
		anchor := predictor.anchors[layer]
		expert, confident := qwen4_prediction_estimate(predictor.table[layer][anchor%QWEN4_PREDICTION_BUCKETS], anchor)
		if !confident || int(expert) >= manager.expert_count ||
		   (predictor.balanced && !qwen4_moe_cpu_is_warm(&executor.moe_cpu, layer, int(expert))) {
			continue
		}
		route := qwen4_vk_decode_graph_readback(executor, layer)[2+2*top_k:]
		slab, considered := qwen4_prediction_admit(manager, layer, int(expert), step, cap,
			executor.promote_hysteresis_margin, route, predictor.balanced)
		if !considered {
			continue
		}
		if slab < 0 {
			break
		}
		before := executor.promotion_ring.submitted
		qwen4_vk_hybrid_queue_promotion(executor, slab) or_return
		if predictor.account && executor.promotion_ring.submitted != before {
			predictor.transfer = {true, layer, int(expert), slab}
			predictor.stats.submitted += 1
			predictor.stats.bytes += executor.promotion_ring.slot_bytes
		}
		break
	}
	return .None
}

qwen4_expert_prediction_account :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	predictor := &executor.expert_predictor
	predictor.account = true
	predictor.stats = {}
	predictor.transfer = {}
}

qwen4_expert_prediction_stats :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> (
	stats: Qwen4_Expert_Prediction_Stats, pending, enabled: bool,
) {
	predictor := &executor.expert_predictor
	enabled = predictor.enabled && executor.promotion_ring.timeline != 0 && qwen4_vk_decode_graph_supported(executor)
	return predictor.stats, predictor.transfer.valid, enabled
}
