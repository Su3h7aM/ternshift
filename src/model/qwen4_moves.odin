package model

import "../tracy"
import vk "../vk"

// QWEN4_MOVE_INITIAL_NS_PER_BYTE is the staging cost before the first measurement.
QWEN4_MOVE_INITIAL_NS_PER_BYTE :: 0.2

// Qwen4_Move_Budget sets how long one token can stage experts for upload.
// Plain decode and verification each own one, because their slack is different.
@(private)
Qwen4_Move_Budget :: struct {
	allowance_ns: f64,
	ns_per_byte:  f64,
	late:         int, // uploads that were not complete before their layer
	moved:        int, // uploads that started
}

@(private)
Qwen4_Move :: struct {
	layer, expert: int,
	value:         f64,
	selected:      []u32,
}

@(private)
Qwen4_Moves :: struct {
	budget:     ^Qwen4_Move_Budget,
	candidates: [vk.TRANSFER_RING_MAX_SLOTS]Qwen4_Move,
	count:      int,
	bytes:      u64,
}

// qwen4_move_feedback raises the budget slowly while time is free after the
// staging, and halves it when many uploads were late or no time was free. Without a
// move, the cost estimate goes back to the initial value, so that one slow page
// read cannot stop the moves permanently.
@(private)
qwen4_move_feedback :: proc(budget: ^Qwen4_Move_Budget, bytes: u64, elapsed_ns, slack_ns: f64) {
	sample := bytes != 0 ? elapsed_ns/f64(bytes) : QWEN4_MOVE_INITIAL_NS_PER_BYTE
	budget.ns_per_byte += (sample-budget.ns_per_byte)/8
	if budget.late*8 > budget.moved || (bytes != 0 && slack_ns < elapsed_ns/16) {
		budget.allowance_ns *= 0.5
	} else if slack_ns > elapsed_ns/4 {
		budget.allowance_ns = min(budget.allowance_ns+slack_ns/8, elapsed_ns+slack_ns)
	}
	tracy.plot("qwen4.move_budget_ns", budget.allowance_ns)
	tracy.plot("qwen4.move_late", f64(budget.late))
	tracy.plot("qwen4.move_slack_ns", slack_ns)
	tracy.plot("qwen4.move_stage_ns", elapsed_ns)
	budget.late = 0
	budget.moved = 0
}

@(private)
qwen4_move_begin :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, budget: ^Qwen4_Move_Budget) -> Qwen4_Moves {
	if executor.freeze_promotions || executor.promotion_ring.slots <= vk.TRANSFER_RING_SLOTS ||
	   executor.decode_max_promotions_per_token <= 0 || executor.stream_decode_misses {
		return {}
	}
	if budget.ns_per_byte == 0 {
		budget.ns_per_byte = QWEN4_MOVE_INITIAL_NS_PER_BYTE
	}
	return {budget = budget}
}

// qwen4_move_offer keeps the most valuable missed experts of the token, in order.
@(private)
qwen4_move_offer :: proc(
	moves: ^Qwen4_Moves, manager: ^Residency_Manager, layer, expert: int, selected: []u32, step: u64,
) {
	index := layer*manager.expert_count+expert
	if manager.slab_for_expert[index] == RESIDENCY_UPLOAD_PENDING {
		moves.budget.late += 1
		return
	}
	stat := manager.access[index]
	if stat.hits < manager.promote_min_hits ||
	   (stat.demoted && step-min(step, stat.demote_step) < manager.promote_cooldown_steps) {
		return
	}
	value := residency_decode_benefit(manager, layer, f64(stat.hits))/residency_rank_bytes(manager, layer, expert)
	insert := moves.count
	for insert > 0 && moves.candidates[insert-1].value < value {
		insert -= 1
	}
	if insert == len(moves.candidates) {
		return
	}
	moves.count = min(moves.count+1, len(moves.candidates))
	for slot := moves.count-1; slot > insert; slot -= 1 {
		moves.candidates[slot] = moves.candidates[slot-1]
	}
	moves.candidates[insert] = {layer, expert, value, selected}
}

// qwen4_move_admit reserves a slab for each candidate that fits in the budget and
// is worth more than its victim and its move.
@(private)
qwen4_move_admit :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, moves: ^Qwen4_Moves, step: u64, promotions: []int,
) -> (count: int) {
	manager := &executor.residency
	budget := moves.budget
	for candidate in moves.candidates[:moves.count] {
		if count == len(promotions) {
			break
		}
		bytes := residency_expert_total(manager, candidate.layer, candidate.expert)
		if f64(moves.bytes+bytes)*budget.ns_per_byte > budget.allowance_ns {
			continue
		}
		access := residency_admit_decode(
			manager, candidate.layer, candidate.expert, step, manager.max_promotions_per_step,
			executor.promote_hysteresis_margin, candidate.selected, len(promotions),
			move_ns = f64(bytes)*budget.ns_per_byte,
		)
		if access == .Promoted {
			slab := residency_slab_for(manager, candidate.layer, candidate.expert)
			residency_reserve_upload(manager, slab)
			promotions[count] = slab
			count += 1
			moves.bytes += bytes
			budget.moved += 1
		}
	}
	return
}
