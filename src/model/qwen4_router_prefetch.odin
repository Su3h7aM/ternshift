package model

import "core:os"
import "core:slice"
import "core:time"
import quant "../quant"
import vk "../vk"

@(private)
QWEN4_PREFETCH_TAG :: -1

Qwen4_Router_Prefetch_Stats :: struct {
	tokens, predictions, proposed, admitted, published: u64,
	ready_hits, late, wrong, busy, bytes: u64,
	promotions, late_promotions, evictions, reuse_hits, normal_bytes: u64,
	predict_ns, stage_submit_ns, poll_ns: u64,
}

Qwen4_Router_Prefetch :: struct {
	enabled, published, matched, hit: bool,
	first, attempts, target, expert, spare_plus_one: int,
	ticket: u64,
	cost_ns: u64,
	stats: Qwen4_Router_Prefetch_Stats,
}

@(private)
qwen4_prefetch_supported :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> bool {
	cfg := &executor.weights.cfg
	return executor.trunk_enabled && !executor.freeze_promotions &&
	       executor.router_mode == .F32_GPU && !executor.router_bf16 &&
	       cfg.embedding_length%quant.QK8_0 == 0 && cfg.trunk_block_count > 1 &&
	       cfg.expert_used_count <= QWEN4_ROUTER_CPU_MAX_TOP_K &&
	       executor.residency.total_slabs > 1 && executor.residency.total_slabs < len(executor.residency.slab_for_expert) &&
	       executor.promotion_ring.timeline != 0 && executor.promotion_ring.queue != executor.ctx.queue &&
	       qwen4_vk_decode_graph_supported(executor) &&
	       !(executor.ctx.caps.conditional_rendering && !executor.verify_route &&
	         os.get_env(QWEN4_DECODE_PREDICATED_ENV, context.temp_allocator) != "")
}

@(private)
qwen4_prefetch_begin :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	state := &executor.router_prefetch
	state.ticket = 0
	state.published = false
	state.matched = false
	state.spare_plus_one = 0
	state.hit = false
	state.attempts = 0
	layers := len(executor.decode_graph.layers)
	state.first = layers
	if executor.freeze_promotions || executor.decode_graph.predicated ||
	   executor.decode_max_promotions_per_token <= 0 || executor.residency.spare_plus_one <= 0 ||
	   executor.residency.spare_plus_one > executor.residency.total_slabs || layers < 2 {
		return
	}
	state.first = 1 + int(executor.decode_tokens%u64(layers-1))
	state.stats.tokens += 1
}

@(private)
qwen4_prefetch_reset :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	state := &executor.router_prefetch
	state.ticket = 0
	state.published = false
	state.matched = false
	state.hit = false
	state.target = 0
	state.expert = 0
	state.spare_plus_one = 0
	state.attempts = 0
	state.cost_ns = 0
	state.first = len(executor.decode_graph.layers)
}

@(private)
qwen4_prefetch_completed :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> bool {
	state := &executor.router_prefetch
	ring := &executor.promotion_ring
	manager := &executor.residency
	spare := state.spare_plus_one
	if !state.enabled || executor.freeze_promotions ||
	   state.ticket == 0 || state.ticket != ring.submitted || state.ticket != ring.retired ||
	   spare != manager.spare_plus_one || spare <= 0 || spare > manager.total_slabs ||
	   spare > len(manager.slabs) || manager.slabs[spare-1].occupant {
		return false
	}
	if state.target < 0 || state.expert < 0 || state.expert >= manager.expert_count {
		return false
	}
	index := state.target*manager.expert_count + state.expert
	if index < 0 || index >= len(manager.slab_for_expert) || manager.slab_for_expert[index] != -1 {
		return false
	}
	if len(executor.slabs) > 0 {
		if spare > len(executor.slabs) {
			return false
		}
		chunk := executor.slabs[spare-1].chunk
		if chunk < 0 || chunk >= len(executor.slab_pool) {
			return false
		}
	}
	return true
}

@(private)
qwen4_prefetch_poll :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	start := time.tick_now()
	defer executor.router_prefetch.stats.poll_ns += u64(time.tick_since(start))
	return qwen4_vk_hybrid_poll_promotions(executor)
}

@(private)
qwen4_prefetch_rank :: proc(logits: []f32, ids: []i32) {
	count := 0
	for value, expert in logits {
		if count == len(ids) && value <= logits[ids[count-1]] {
			continue
		}
		slot := min(count, len(ids)-1)
		for slot > 0 && value > logits[ids[slot-1]] {
			ids[slot] = ids[slot-1]
			slot -= 1
		}
		ids[slot] = i32(expert)
		count = min(count+1, len(ids))
	}
}

@(private)
qwen4_prefetch_candidate :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, target: int, ids: []i32) -> int {
	manager := &executor.residency
	placement := manager.slab_for_expert[target*manager.expert_count:][:manager.expert_count]
	layer := &executor.decode_graph.layers[target]
	step := executor.decode_tokens
	best := -1
	best_score: u64
	for id, rank in ids {
		expert := int(id)
		if expert < 0 || expert >= len(placement) || placement[expert] != -1 {
			continue
		}
		executor.router_prefetch.stats.proposed += 1
		if layer.prefetch_last_plus_one == expert+1 || !qwen4_moe_cpu_is_warm(&executor.moe_cpu, target, expert) {
			continue
		}
		stat := manager.access[target*manager.expert_count+expert]
		hits := residency_decode_hits(stat, step)
		age := step-min(step, stat.last_step)
		if !stat.touched || hits < max(manager.promote_min_hits, 2)-1 ||
		   age > 8 || (stat.demoted && step-min(step, stat.demote_step) < manager.promote_cooldown_steps) {
			continue
		}
		score := u64(hits)*u64(len(ids)-rank)*(9-age)
		if score > best_score {
			best, best_score = expert, score
		}
	}
	return best
}

@(private)
qwen4_prefetch_try :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, target: int, mixed: []f32) -> Qwen4_Vk_Hybrid_Error {
	state := &executor.router_prefetch
	if state.ticket != 0 || target < state.first || target >= len(executor.decode_graph.layers) || state.attempts >= 2 {
		return .None
	}
	manager := &executor.residency
	if len(manager.pools) > 0 {
		if target >= len(manager.layer_pools) {
			return .None
		}
		pool := manager.layer_pools[target]
		if manager.spare_plus_one <= pool.first || manager.spare_plus_one > pool.first+pool.count {
			return .None
		}
	}
	if target >= len(executor.router_quantized) {
		return .None
	}
	layer := &executor.decode_graph.layers[target]
	if executor.decode_tokens < layer.prefetch_retry {
		return .None
	}
	ring := &executor.promotion_ring
	if ring.submitted != ring.retired {
		qwen4_prefetch_poll(executor) or_return
	}
	if vk.transfer_ring_available(ring) != vk.TRANSFER_RING_SLOTS {
		state.stats.busy += 1
		state.first = len(executor.decode_graph.layers)
		return .None
	}
	state.attempts += 1
	start := time.tick_now()
	router := &executor.router_quantized[target]
	ids := executor.router_ids_host[:(len(executor.router_ids_host)+1)/2]
	ok := qwen4_router_cpu_quantized_project(
		router, mixed, 1, executor.router_logits_host, &executor.router_scratch, nil,
	)
	if !ok {
		return .None
	}
	qwen4_prefetch_rank(executor.router_logits_host, ids)
	state.cost_ns = u64(time.tick_since(start))
	state.stats.predict_ns += state.cost_ns
	state.stats.predictions += 1
	expert := qwen4_prefetch_candidate(executor, target, ids)
	if expert < 0 {
		layer.prefetch_last_plus_one = 0
		layer.prefetch_retry = executor.decode_tokens+u64(len(executor.decode_graph.layers))
		return .None
	}
	spare := executor.residency.spare_plus_one
	if spare <= 0 || spare > executor.residency.total_slabs ||
	   spare > len(executor.residency.slabs) || spare > len(executor.slabs) ||
	   executor.residency.slabs[spare-1].occupant {
		return .None
	}
	slab := &executor.slabs[spare-1]
	if slab.chunk < 0 || slab.chunk >= len(executor.slab_pool) {
		return .None
	}
	start = time.tick_now()
	defer {
		stage_ns := u64(time.tick_since(start))
		state.stats.stage_submit_ns += stage_ns
		state.cost_ns += stage_ns
	}
	staging := vk.transfer_ring_staging(ring)
	if staging == nil || qwen4_vk_hybrid_stage_expert(executor, target, expert, staging) != .None {
		return .None
	}
	bytes := qwen4_layer_slab(executor, target).slab_stride
	if err := vk.transfer_ring_submit(
		&executor.ctx, ring, &executor.slab_pool[slab.chunk], slab.offset, QWEN4_PREFETCH_TAG, target, bytes,
	); err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	state.target = target
	state.expert = expert
	state.ticket = ring.submitted
	state.spare_plus_one = spare
	state.stats.admitted += 1
	state.stats.bytes += bytes
	return .None
}

@(private)
qwen4_prefetch_publish :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	state := &executor.router_prefetch
	qwen4_prefetch_poll(executor) or_return
	if qwen4_prefetch_completed(executor) && executor.decode_graph.residency.mapped != nil {
		manager := &executor.residency
		index := state.target*manager.expert_count + state.expert
		placement := slice.from_ptr((^i32)(executor.decode_graph.residency.mapped), len(manager.slab_for_expert))
		if index >= 0 && index < len(placement) && placement[index] == -1 {
			placement[index] = i32(manager.spare_plus_one-1+qwen4_slab_bias(manager, state.target))
			state.published = true
			state.stats.published += 1
		}
	}
	return .None
}

@(private)
qwen4_prefetch_score :: proc(state: ^Qwen4_Router_Prefetch, ids: []u32) {
	state.matched = slice.contains(ids, u32(state.expert))
	state.hit = state.matched && state.published
	if !state.matched {
		state.stats.wrong += 1
	} else if state.hit {
		state.stats.ready_hits += 1
	} else {
		state.stats.late += 1
	}
}

@(private)
qwen4_prefetch_feedback :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	state := &executor.router_prefetch
	if state.target < 0 || state.target >= len(executor.decode_graph.layers) {
		return
	}
	layer := &executor.decode_graph.layers[state.target]
	saved := state.hit ? residency_cpu_cost(&executor.residency, state.target) : 0
	layer.prefetch_credit_ns = layer.prefetch_credit_ns*0.75 + saved-f64(state.cost_ns)
	layer.prefetch_last_plus_one = state.expert+1
	if layer.prefetch_credit_ns < 0 || !state.hit {
		rounds := layer.prefetch_credit_ns < 0 ? 2 : 1
		layer.prefetch_retry = executor.decode_tokens+u64(rounds*len(executor.decode_graph.layers))
	}
}

@(private)
qwen4_prefetch_commit :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	state := &executor.router_prefetch
	manager := &executor.residency
	if !state.matched || executor.decode_graph.pending != nil || !qwen4_prefetch_completed(executor) {
		return
	}
	was_late := !state.hit
	state.matched = false
	state.hit = false
	evictions := manager.evictions
	if residency_admit_decode(
		manager, state.target, state.expert, executor.decode_tokens, manager.max_promotions_per_step,
		max(1, executor.promote_hysteresis_margin), nil, from_spare = true,
	) == .Promoted {
		state.stats.promotions += 1
		if was_late {
			state.stats.late_promotions += 1
		}
		state.stats.evictions += manager.evictions-evictions
	}
}
