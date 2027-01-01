package model

import "../tracy"
import "core:os"
import "core:slice"
import "core:sync"
import "core:thread"
import "core:time"
import vk "../vk"

// QWEN4_LOOKAHEAD_LAYERS is how many layers before its use an expert is staged.
QWEN4_LOOKAHEAD_LAYERS :: 2

// QWEN4_LOOKAHEAD_MIN_HITS rejects experts that only one recent token used.
QWEN4_LOOKAHEAD_MIN_HITS :: u32(2)

@(private)
Qwen4_Lookahead_Job :: struct {
	layer, expert, slab: int,
	target:              rawptr,
	ok:                  bool,
}

// Qwen4_Lookahead uploads experts that the last token used and that are not in
// VRAM, before the next token gets to their layer. A worker thread copies the
// weights to the staging ring. The decode thread does all other work: it owns
// the residency tables, the ring and the queue.
@(private)
Qwen4_Lookahead :: struct {
	history:   []u32, // top_k experts for each layer, from the last token
	worker:    ^thread.Thread,
	wake:      sync.Sema,
	stop:      bool,
	jobs:      [vk.TRANSFER_RING_MAX_SLOTS]Qwen4_Lookahead_Job,
	queued:    u64, // jobs given to the worker
	staged:    u64, // jobs that the worker completed (atomic)
	submitted: u64, // jobs whose upload the decode thread submitted
	stage_ns:  i64, // worker time since the last budget update (atomic)
	first:     u64, // ring value before the first upload of this token
	bytes:     u64,
}

// qwen4_lookahead_begin prepares a pass over the layers. It returns nil when
// this executor or this machine cannot use the lookahead.
@(private)
qwen4_lookahead_begin :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, budget: ^Qwen4_Move_Budget, threads: int) -> ^Qwen4_Lookahead {
	state := &executor.lookahead
	if qwen4_move_begin(executor, budget).budget == nil {
		return nil
	}
	if state.worker == nil {
		// Without a free logical core the worker would take one from the CPU experts.
		if state.stop || os.get_processor_core_count() <= threads {
			return nil
		}
		// The worker and the history live as long as the executor. The caller can
		// have an allocator that lives only for one request.
		context.allocator = executor.allocator
		if state.history == nil {
			history, alloc_err := make([]u32, executor.residency.layer_count*executor.weights.cfg.expert_used_count)
			if alloc_err != nil {
				return nil
			}
			slice.fill(history, max(u32))
			state.history = history
		}
		state.worker = thread.create_and_start_with_poly_data(executor, qwen4_lookahead_worker)
		if state.worker == nil {
			state.stop = true
			return nil
		}
	}
	state.first = executor.promotion_ring.submitted
	return state
}

@(private)
qwen4_lookahead_worker :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	tracy.thread_name("qwen4.lookahead")
	state := &executor.lookahead
	for index := u64(0); ; index += 1 {
		sync.sema_wait(&state.wake)
		if sync.atomic_load(&state.stop) {
			return
		}
		job := &state.jobs[index%len(state.jobs)]
		start := time.tick_now()
		job.ok = qwen4_vk_hybrid_stage_expert(executor, job.layer, job.expert, job.target) == .None
		sync.atomic_add(&state.stage_ns, i64(time.tick_since(start)))
		sync.atomic_store_explicit(&state.staged, index+1, .Release)
	}
}

@(private)
qwen4_lookahead_destroy :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) {
	state := &executor.lookahead
	if state.worker != nil {
		sync.atomic_store(&state.stop, true)
		sync.sema_post(&state.wake)
		thread.join(state.worker)
		thread.destroy(state.worker)
	}
	if state.history != nil {
		delete(state.history, executor.allocator)
	}
	state^ = {}
}

@(private)
qwen4_lookahead_pending :: proc(state: ^Qwen4_Lookahead) -> int {
	return int(state.queued-state.submitted)
}

// qwen4_lookahead_submit sends the staged experts to the transfer queue.
@(private)
qwen4_lookahead_submit :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	state := &executor.lookahead
	staged := sync.atomic_load_explicit(&state.staged, .Acquire)
	for state.submitted < staged {
		job := state.jobs[state.submitted%len(state.jobs)]
		state.submitted += 1
		// A job that was not submitted moves the ring slots of the jobs after it.
		if !job.ok || job.target != vk.transfer_ring_staging(&executor.promotion_ring) {
			qwen4_vk_hybrid_finish_upload(executor, job.slab, false)
			continue
		}
		qwen4_vk_hybrid_submit_promotion(executor, job.slab) or_return
	}
	return .None
}

// qwen4_lookahead_drain waits for the worker, so that the caller can use the ring.
@(private)
qwen4_lookahead_drain :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	state := &executor.lookahead
	for sync.atomic_load_explicit(&state.staged, .Acquire) < state.queued {
		time.sleep(20*time.Microsecond)
	}
	return qwen4_lookahead_submit(executor)
}

// qwen4_lookahead_publish makes completed uploads visible to the layers from
// `next`, which are not submitted. The CPU computes an expert that comes later.
@(private)
qwen4_lookahead_publish :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, budget: ^Qwen4_Move_Budget, placement: []i32, next: int,
) -> Qwen4_Vk_Hybrid_Error {
	completed, err := vk.transfer_ring_poll(&executor.ctx, &executor.promotion_ring)
	if err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	qwen4_lookahead_retire(executor, budget, placement, next, completed)
	return .None
}

@(private)
qwen4_lookahead_retire :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, budget: ^Qwen4_Move_Budget, placement: []i32, next: int, completed: u64,
) {
	ring := &executor.promotion_ring
	manager := &executor.residency
	for {
		slab, ready := vk.transfer_ring_retire(&executor.ctx, ring, completed)
		if !ready {
			return
		}
		qwen4_vk_hybrid_finish_upload(executor, slab, true)
		occupant := manager.slabs[slab]
		if layer := int(occupant.layer); layer >= next {
			placement[layer*manager.expert_count+int(occupant.expert)] = i32(slab+qwen4_slab_bias(manager, layer))
		} else if ring.retired > executor.lookahead.first {
			budget.late += 1
		}
	}
}

// qwen4_lookahead_plan gives the worker one expert for the layer that is
// QWEN4_LOOKAHEAD_LAYERS after `current`, the last submitted layer.
@(private)
qwen4_lookahead_plan :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, budget: ^Qwen4_Move_Budget, placement: []i32, current: int,
) -> Qwen4_Vk_Hybrid_Error {
	qwen4_lookahead_submit(executor) or_return
	tracy.zone("qwen4.lookahead_plan")
	state := &executor.lookahead
	manager := &executor.residency
	layer := current+QWEN4_LOOKAHEAD_LAYERS
	pending := qwen4_lookahead_pending(state)
	if layer >= manager.layer_count || vk.transfer_ring_available(&executor.promotion_ring) <= pending {
		return .None
	}
	top_k := executor.weights.cfg.expert_used_count
	step := executor.decode_tokens
	for id in state.history[layer*top_k:][:top_k] {
		expert := int(id)
		if expert >= manager.expert_count || manager.slab_for_expert[layer*manager.expert_count+expert] != -1 {
			continue
		}
		hits := residency_expert_score(manager.access[layer*manager.expert_count+expert], step)
		if hits < f64(QWEN4_LOOKAHEAD_MIN_HITS) {
			continue
		}
		bytes := residency_expert_total(manager, layer, expert)
		if f64(state.bytes+bytes)*budget.ns_per_byte > budget.allowance_ns {
			return .None
		}
		slab := residency_decode_free_slab_expert(manager, layer, expert)
		if slab < 0 {
			// The GPU can read the slabs of the two last submitted layers.
			// `cold_only` keeps each expert that the last token used.
			slab = residency_decode_victim(
				manager, layer, expert, step, hits, 0, nil, cold_only = true, busy = {current-1, current},
			)
		}
		if slab < 0 || executor.slabs[slab].chunk < 0 || executor.slabs[slab].chunk >= len(executor.slab_pool) {
			return .None
		}
		if victim := manager.slabs[slab]; victim.occupant {
			if int(victim.layer) > current {
				placement[int(victim.layer)*manager.expert_count+int(victim.expert)] = -1
			}
			residency_evict_slab(manager, slab, step)
		}
		residency_place_expert(manager, slab, layer, expert)
		residency_reserve_upload(manager, slab)
		manager.access[layer*manager.expert_count+expert].demoted = false
		manager.promotions += 1
		state.jobs[state.queued%len(state.jobs)] = {
			layer = layer, expert = expert, slab = slab, target = vk.transfer_ring_staging(&executor.promotion_ring, pending),
		}
		state.queued += 1
		state.bytes += bytes
		budget.moved += 1
		sync.sema_post(&state.wake)
		return .None
	}
	return .None
}

// qwen4_lookahead_record keeps the route of a token for the next token.
@(private)
qwen4_lookahead_record :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer: int, experts: []u32) {
	if history := executor.lookahead.history; history != nil {
		copy(history[layer*len(experts):][:len(experts)], experts)
	}
}

// qwen4_lookahead_spent returns the bytes and the worker time since the last call.
@(private)
qwen4_lookahead_spent :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> (bytes: u64, ns: f64) {
	state := &executor.lookahead
	bytes = state.bytes
	state.bytes = 0
	return bytes, f64(sync.atomic_exchange(&state.stage_ns, 0))
}
