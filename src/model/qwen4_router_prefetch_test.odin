package model

import "core:mem"
import "core:testing"
import "vendor:vulkan"
import cpu "../cpu"
import vk "../vk"

@(test)
test_qwen4_prefetch_next_router :: proc(t: ^testing.T) {
	gates: [2][64]f32
	gates[0][0] = 1
	gates[1][32] = 2
	original := gates
	blocks: [2]Qwen4_Block_Weights
	for &block, layer in blocks {
		block.ffn_gate_inp.data = mem.slice_to_bytes(gates[layer][:])
	}
	weights := Qwen4_Weights{
		cfg = {embedding_length = 32, trunk_block_count = 2, expert_count = 2, expert_used_count = 1},
		blocks = blocks[:],
	}
	layers: [2]Qwen4_Vk_Decode_Layer
	placement := [4]i32{-1, -1, -1, -1}
	ids: [1]i32
	logits: [2]f32
	executor := Qwen4_Vk_Hybrid_Executor{
		weights = &weights, allocator = context.allocator, router_mode = .F32_GPU,
		decode_graph = {layers = layers[:]}, promotion_ring = {timeline = 1},
		residency = {expert_count = 2, slab_for_expert = placement[:], total_slabs = 2, spare_plus_one = 2},
		router_prefetch = {enabled = true}, decode_max_promotions_per_token = 1,
		router_ids_host = ids[:], router_logits_host = logits[:],
	}
	defer {
		for &router in executor.router_quantized {
			qwen4_router_cpu_quantized_destroy(&router)
		}
		delete(executor.router_quantized)
		cpu.scratch_destroy(&executor.router_scratch)
	}
	if !testing.expect_value(t, qwen4_vk_hybrid_init_quantized_router(&executor), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	mixed: [32]f32
	mixed[0] = 1
	qwen4_prefetch_begin(&executor)
	testing.expect_value(t, qwen4_prefetch_try(&executor, 1, mixed[:]), Qwen4_Vk_Hybrid_Error.None)
	testing.expect_value(t, ids[0], i32(1))
	testing.expect_value(t, executor.router_mode, Qwen4_Router_Mode.F32_GPU)
	testing.expect(t, gates == original)
	testing.expect_value(t, executor.router_prefetch.stats.proposed, u64(1))
	testing.expect_value(t, executor.router_prefetch.stats.admitted, u64(0))
	executor.promotion_ring.timeline = 0
	executor.decode_tokens = 2
	qwen4_prefetch_begin(&executor)
	testing.expect_value(t, qwen4_prefetch_try(&executor, 1, mixed[:]), Qwen4_Vk_Hybrid_Error.None)
	testing.expect_value(t, executor.router_prefetch.stats.busy, u64(1))
	executor.freeze_promotions = true
	qwen4_prefetch_begin(&executor)
	testing.expect_value(t, qwen4_prefetch_try(&executor, 1, mixed[:]), Qwen4_Vk_Hybrid_Error.None)
	testing.expect_value(t, executor.router_prefetch.stats.predictions, u64(1))
}

@(test)
test_qwen4_prefetch_supported :: proc(t: ^testing.T) {
	weights := Qwen4_Weights{cfg = {embedding_length = 32, trunk_block_count = 2, expert_count = 2, expert_used_count = 1}}
	layers := [2]Qwen4_Vk_Hybrid_Layer{{shared_gpu = true, routed_batch = .IQ}, {shared_gpu = true, routed_batch = .IQ}}
	placement: [4]i32
	executor := Qwen4_Vk_Hybrid_Executor{
		weights = &weights, layers = layers[:], trunk_enabled = true, batched_experts = true,
		ctx = {caps = {timeline_semaphore = true}}, router_mode = .F32_GPU,
		promotion_ring = {timeline = 1, queue = cast(vulkan.Queue)&weights},
		residency = {total_slabs = 2, slab_for_expert = placement[:]},
	}
	testing.expect(t, qwen4_prefetch_supported(&executor))
	executor.router_mode = .Q8_0_GPU
	testing.expect(t, !qwen4_prefetch_supported(&executor))
	executor.router_mode = .F32_GPU
	executor.freeze_promotions = true
	testing.expect(t, !qwen4_prefetch_supported(&executor))
	executor.freeze_promotions = false
	executor.promotion_ring.queue = executor.ctx.queue
	testing.expect(t, !qwen4_prefetch_supported(&executor))
	testing.expect(t, qwen4_vk_decode_graph_supported(&executor))
}

@(test)
test_qwen4_prefetch_graph_ownership :: proc(t: ^testing.T) {
	placement := [8]i32{-1, -1, -1, -1, 0, RESIDENCY_UPLOAD_PENDING, -1, -1}
	graph := placement
	slabs: [3]Expert_Slab
	warm: [1]u64
	layers: [2]Qwen4_Vk_Decode_Layer
	access: [8]Expert_Access_Stat
	access[7] = {touched = true, hits = 4}
	executor := Qwen4_Vk_Hybrid_Executor{
		residency = {expert_count = 4, slab_for_expert = placement[:], spare_plus_one = 3, access = access[:], total_slabs = 3, slabs = slabs[:]},
		decode_graph = {residency = {mapped = &graph[0]}, layers = layers[:]},
		promotion_ring = {timeline = 1, submitted = 1, tags = {QWEN4_PREFETCH_TAG, 0, 0}},
		router_prefetch = {enabled = true, target = 1, ticket = 1, spare_plus_one = 3},
		moe_cpu = {warm = warm[:], warm_experts = 4},
	}
	for expert in ([]int{0, 1, 3}) {
		qwen4_moe_cpu_mark_warm(&executor.moe_cpu, 1, expert)
	}
	state := &executor.router_prefetch
	state.expert = qwen4_prefetch_candidate(&executor, 1, []i32{0, 1, 2, 3})
	testing.expect_value(t, state.expert, 3)
	testing.expect_value(t, state.stats.proposed, u64(2))
	qwen4_vk_hybrid_retire_promotions(&executor, 0)
	qwen4_prefetch_score(state, []u32{3})
	testing.expect_value(t, state.stats.late, u64(1))
	testing.expect(t, state.matched && !state.hit)
	testing.expect(t, graph == placement)
	qwen4_vk_hybrid_retire_promotions(&executor, 1)
	qwen4_vk_hybrid_retire_promotions(&executor, 1)
	testing.expect_value(t, executor.counters.uploads, u64(1))
	testing.expect_value(t, executor.ctx.transfer_acquire.value, u64(1))
	testing.expect_value(t, qwen4_prefetch_publish(&executor), Qwen4_Vk_Hybrid_Error.None)
	testing.expect_value(t, graph[7], i32(2))
	testing.expect_value(t, placement[7], i32(-1))
	testing.expect_value(t, graph[4], i32(0))
	testing.expect_value(t, graph[5], RESIDENCY_UPLOAD_PENDING)
	qwen4_prefetch_score(state, []u32{3})
	qwen4_prefetch_score(state, []u32{1})
	testing.expect_value(t, state.stats.ready_hits, u64(1))
	testing.expect_value(t, state.stats.wrong, u64(1))
}

@(test)
test_qwen4_prefetch_heat_and_feedback :: proc(t: ^testing.T) {
	ids: [4]i32
	qwen4_prefetch_rank([]f32{2, -1, 3, 3, 1, 0}, ids[:])
	testing.expect(t, ids == [4]i32{2, 3, 0, 4})
	layers: [2]Qwen4_Vk_Decode_Layer
	costs: [2]Residency_Decode_Layer
	costs[1].cpu_ns_per_miss = 100
	placement := [12]i32{0 ..< 12 = -1}
	access: [12]Expert_Access_Stat
	access[8] = {hits = 2, touched = true, last_step = 16}
	access[9] = {hits = 5, touched = true, last_step = 19}
	access[6] = {hits = 100, touched = true, last_step = 10}
	access[10] = {hits = 100, touched = true, last_step = 19, demoted = true, demote_step = 19}
	warm := [1]u64{max(u64)}
	executor := Qwen4_Vk_Hybrid_Executor{
		decode_tokens = 20, decode_graph = {layers = layers[:]},
		moe_cpu = {warm = warm[:], warm_experts = 6},
		residency = {expert_count = 6, slab_for_expert = placement[:], access = access[:],
		             decode_layers = costs[:], promote_min_hits = 3, promote_cooldown_steps = 10},
		router_prefetch = {target = 1, expert = 3, cost_ns = 60},
	}
	testing.expect_value(t, qwen4_prefetch_candidate(&executor, 1, ids[:]), 3)
	qwen4_prefetch_score(&executor.router_prefetch, []u32{3})
	qwen4_prefetch_feedback(&executor)
	testing.expect_value(t, layers[1].prefetch_credit_ns, f64(-60))
	testing.expect_value(t, layers[1].prefetch_retry, u64(24))
	testing.expect_value(t, qwen4_prefetch_candidate(&executor, 1, ids[:]), 2)
	executor.decode_tokens = 24
	executor.router_prefetch.published = true
	executor.router_prefetch.cost_ns = 30
	qwen4_prefetch_score(&executor.router_prefetch, []u32{3})
	qwen4_prefetch_feedback(&executor)
	testing.expect_value(t, layers[1].prefetch_credit_ns, f64(25))
	testing.expect_value(t, layers[1].prefetch_retry, u64(24))
}

@(test)
test_qwen4_prefetch_protect_hot_transient :: proc(t: ^testing.T) {
	manager: Residency_Manager
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&manager, 2, 1, 3)) {
		return
	}
	defer residency_manager_destroy(&manager)
	manager.spare_plus_one = 1
	residency_place_expert(&manager, 1, 0, 0)
	manager.slabs[1].prefill_hits = 1
	manager.decode_layers[0].protected_slabs = 0
	manager.decode_layers[0].transient_slabs = 1
	manager.access[0].hits = 10
	testing.expect_value(t, residency_decode_victim(&manager, 0, 20, 5, 1, nil, cold_only = true), -1)
	testing.expect_value(t, residency_decode_victim(&manager, 0, 20, 5, 1, nil), 1)
}

@(test)
test_qwen4_prefetch_persistent_swap :: proc(t: ^testing.T) {
	weights := Qwen4_Weights{cfg = {expert_used_count = 1}}
	layers: [2]Qwen4_Vk_Decode_Layer
	readbacks := [2][5]u32{{0, 1, 0, 0, 0}, {0, 1, 0, 0, 1}}
	accesses: [1]Residency_Access
	slabs: [1]int
	executor := Qwen4_Vk_Hybrid_Executor{
		weights = &weights, decode_tokens = 10, decode_max_promotions_per_token = 1,
		decode_graph = {layers = layers[:], route_readback = {mapped = &readbacks[0][0]}},
		promotion_ring = {timeline = 1, submitted = 1, retired = 1},
		router_prefetch = {enabled = true, published = true, ticket = 1, target = 1, expert = 1, spare_plus_one = 1},
		accesses = accesses[:], slab_indices = slabs[:],
	}
	manager := &executor.residency
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(manager, 5, 2, 5)) {
		return
	}
	defer residency_manager_destroy(manager)
	manager.spare_plus_one = 1
	residency_place_expert(manager, 1, 0, 0)
	residency_place_expert(manager, 2, 1, 3)
	residency_place_expert(manager, 3, 1, 0)
	residency_place_expert(manager, 4, 1, 2)
	residency_reserve_upload(manager, 4)
	manager.access[5].hits = 100
	manager.access[6].hits = 8
	promotions: [3]int
	executor.decode_graph.pending = &executor.decode_graph.tail
	testing.expect_value(t, qwen4_vk_decode_graph_account_residency(&executor, promotions[:]), 0)
	testing.expect_value(t, manager.expert_hits, u64(2))
	testing.expect_value(t, manager.access[6].hits, u32(9))
	qwen4_prefetch_commit(&executor)
	testing.expect_value(t, manager.slab_for_expert[6], i32(-1))
	executor.decode_graph.pending = nil
	qwen4_prefetch_commit(&executor)
	state := &executor.router_prefetch
	testing.expect_value(t, state.stats.promotions, u64(1))
	testing.expect_value(t, state.stats.evictions, u64(1))
	testing.expect_value(t, executor.counters.uploads, u64(0))
	testing.expect_value(t, manager.spare_plus_one, 3)
	testing.expect_value(t, manager.slab_for_expert[0], i32(1))
	testing.expect_value(t, manager.slab_for_expert[8], i32(-1))
	testing.expect(t, manager.access[8].demoted && !manager.slabs[2].occupant)
	testing.expect_value(t, manager.slab_for_expert[5], i32(3))
	testing.expect_value(t, manager.slab_for_expert[6], i32(0))
	testing.expect_value(t, manager.slab_for_expert[7], RESIDENCY_UPLOAD_PENDING)
	testing.expect_value(t, residency_stats(manager).used_slabs, 4)
	executor.decode_tokens = 11
	qwen4_prefetch_begin(&executor)
	testing.expect_value(t, qwen4_vk_decode_graph_account_residency(&executor, promotions[:]), 0)
	testing.expect_value(t, state.stats.reuse_hits, u64(1))
	testing.expect_value(t, manager.expert_hits, u64(4))
	testing.expect_value(t, residency_decode_free_slab(manager, 1), -1)
	testing.expect(t, !residency_prefill_admit(manager, 1, 4, 20, 1))
	testing.expect_value(t, residency_record_decode(manager, 1, 4, 11, 1, 0, nil), Residency_Access.Promoted)
	testing.expect(t, !manager.slabs[2].occupant)
	testing.expect(t, !manager.access[6].prefetched)
}

@(test)
test_qwen4_prefetch_first_hit :: proc(t: ^testing.T) {
	warm: [1]u64
	layers: [1]Qwen4_Vk_Decode_Layer
	executor := Qwen4_Vk_Hybrid_Executor{
		decode_graph = {layers = layers[:]},
		decode_tokens = 1, decode_max_promotions_per_token = 1,
		promotion_ring = {submitted = 1, retired = 1},
		router_prefetch = {enabled = true, ticket = 1, published = true, spare_plus_one = 1},
		moe_cpu = {warm = warm[:], warm_experts = 4},
	}
	manager := &executor.residency
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(manager, 3, 1, 4)) {
		return
	}
	defer residency_manager_destroy(manager)
	manager.promote_min_hits = RESIDENCY_DEFAULT_PROMOTE_MIN_HITS
	manager.spare_plus_one = 1
	qwen4_moe_cpu_mark_warm(&executor.moe_cpu, 0, 1)
	state := &executor.router_prefetch
	testing.expect_value(t, qwen4_prefetch_candidate(&executor, 0, []i32{0, 1}), -1)
	residency_touch_decode(manager, 0, 1, 0)
	residency_touch_decode(manager, 0, 1, 1)
	state.expert = qwen4_prefetch_candidate(&executor, 0, []i32{0, 1})
	testing.expect_value(t, state.expert, 1)
	manager.access[1] = {}
	qwen4_prefetch_score(state, []u32{2})
	qwen4_prefetch_commit(&executor)
	testing.expect_value(t, state.stats.wrong, u64(1))
	testing.expect_value(t, manager.slab_for_expert[1], i32(-1))
	testing.expect_value(t, manager.spare_plus_one, 1)
	testing.expect(t, !manager.slabs[0].occupant)
	testing.expect_value(t, residency_record_decode(manager, 0, 2, 1, 1, 1, nil), Residency_Access.Miss)

	executor.decode_tokens += 1
	residency_touch_decode(manager, 0, 1, executor.decode_tokens)
	qwen4_prefetch_score(state, []u32{1})
	qwen4_prefetch_commit(&executor)
	testing.expect_value(t, manager.access[1].hits, u32(1))
	testing.expect_value(t, manager.slab_for_expert[1], i32(0))
	testing.expect_value(t, manager.spare_plus_one, 2)
	testing.expect(t, manager.access[1].prefetched && !manager.slabs[1].occupant)
	testing.expect_value(t, state.stats.promotions, u64(1))
}

@(test)
test_qwen4_prefetch_fill_and_rejection :: proc(t: ^testing.T) {
	executor := Qwen4_Vk_Hybrid_Executor{
		decode_tokens = 20, decode_max_promotions_per_token = 1,
		promotion_ring = {timeline = 1, submitted = 1, retired = 1},
		router_prefetch = {enabled = true, ticket = 1, expert = 1},
	}
	manager := &executor.residency
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(manager, 3, 1, 5)) {
		return
	}
	defer residency_manager_destroy(manager)
	manager.spare_plus_one = 1
	manager.promote_min_hits = 3
	state := &executor.router_prefetch
	for expert in 1 ..= 2 {
		state.expert = expert
		state.spare_plus_one = manager.spare_plus_one
		manager.access[expert].hits = 3
		state.published = false
		executor.promotion_ring.retired = 0
		qwen4_prefetch_score(state, []u32{u32(expert)})
		qwen4_prefetch_commit(&executor)
		executor.promotion_ring.retired = 1
		state.published = true
		qwen4_prefetch_score(state, []u32{0})
		qwen4_prefetch_commit(&executor)
		testing.expect_value(t, manager.spare_plus_one, expert)
		testing.expect_value(t, manager.slab_for_expert[expert], i32(-1))
		qwen4_prefetch_score(state, []u32{u32(expert)})
		qwen4_prefetch_commit(&executor)
		testing.expect_value(t, manager.slab_for_expert[expert], i32(expert-1))
		executor.decode_tokens += 1
	}
	testing.expect_value(t, state.stats.promotions, u64(2))
	testing.expect_value(t, state.stats.evictions, u64(0))
	state.expert = 3
	state.spare_plus_one = manager.spare_plus_one
	manager.access[3].hits = 3
	qwen4_prefetch_score(state, []u32{3})
	qwen4_prefetch_commit(&executor)
	testing.expect_value(t, manager.slab_for_expert[3], i32(-1))
	testing.expect_value(t, manager.spare_plus_one, 3)
	testing.expect_value(t, residency_shrink_to_budget(manager, RESIDENCY_HEADROOM_BYTES+manager.slab_bytes), 1)
	testing.expect_value(t, residency_shrink_to_budget(manager, RESIDENCY_HEADROOM_BYTES+3*manager.slab_bytes), 0)
	testing.expect_value(t, residency_decode_free_slab(manager, 0), 1)
	residency_place_expert(manager, 1, 0, 4)
	testing.expect_value(t, residency_decode_free_slab(manager, 0), -1)
}

@(test)
test_qwen4_prefetch_late_retired :: proc(t: ^testing.T) {
	weights := Qwen4_Weights{cfg = {expert_used_count = 2}}
	layers: [1]Qwen4_Vk_Decode_Layer
	readback := [8]u32{2, 1, 1, 0, 2, 0, 1, 2}
	accesses: [2]Residency_Access
	slabs, promotions: [2]int
	executor := Qwen4_Vk_Hybrid_Executor{
		weights = &weights, decode_tokens = 10, decode_max_promotions_per_token = 1,
		decode_graph = {layers = layers[:], route_readback = {mapped = &readback[0]}},
		promotion_ring = {timeline = 1, submitted = 1, tags = {QWEN4_PREFETCH_TAG, 0, 0}},
		router_prefetch = {enabled = true, ticket = 1, expert = 1, spare_plus_one = 1, cost_ns = 60},
		accesses = accesses[:], slab_indices = slabs[:],
	}
	manager := &executor.residency
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(manager, 3, 1, 4)) {
		return
	}
	defer residency_manager_destroy(manager)
	manager.spare_plus_one = 1
	manager.decode_layers[0].cpu_ns_per_miss = 100
	state := &executor.router_prefetch
	qwen4_vk_hybrid_retire_promotions(&executor, 0)
	testing.expect(t, !qwen4_prefetch_completed(&executor))
	executor.decode_graph.pending = &executor.decode_graph.tail
	qwen4_vk_hybrid_retire_promotions(&executor, 1)
	testing.expect_value(t, qwen4_vk_decode_graph_account_residency(&executor, promotions[:]), 1)
	testing.expect_value(t, promotions[0], 1)
	testing.expect_value(t, manager.slab_for_expert[2], RESIDENCY_UPLOAD_PENDING)
	testing.expect_value(t, accesses[0], Residency_Access.Miss)
	testing.expect_value(t, manager.expert_misses, u64(2))
	testing.expect_value(t, manager.expert_hits, u64(0))
	testing.expect_value(t, manager.access[1].hits, u32(1))
	testing.expect_value(t, executor.counters.cpu_experts, u64(2))
	testing.expect_value(t, executor.counters.gpu_experts, u64(0))
	testing.expect_value(t, layers[0].prefetch_credit_ns, f64(-60))
	testing.expect(t, state.matched && !state.hit && !state.published)
	qwen4_prefetch_commit(&executor)
	testing.expect_value(t, manager.slab_for_expert[1], i32(-1))
	executor.decode_graph.pending = nil
	qwen4_prefetch_commit(&executor)
	testing.expect_value(t, manager.slab_for_expert[1], i32(0))
	testing.expect_value(t, manager.spare_plus_one, 3)
	testing.expect_value(t, executor.counters.uploads, u64(1))
	testing.expect_value(t, state.stats.late, u64(1))
	testing.expect_value(t, state.stats.ready_hits, u64(0))
	testing.expect_value(t, state.stats.late_promotions, u64(1))
	executor.decode_tokens += 1
	qwen4_prefetch_begin(&executor)
	readback = {1, 1, 2, 0, 0, 0, 1, 2}
	testing.expect_value(t, qwen4_vk_decode_graph_account_residency(&executor, promotions[:]), 0)
	testing.expect_value(t, state.stats.reuse_hits, u64(1))
	testing.expect_value(t, manager.expert_hits, u64(1))
}

@(test)
test_qwen4_prefetch_late_spare_guard :: proc(t: ^testing.T) {
	executor := Qwen4_Vk_Hybrid_Executor{
		promotion_ring = {submitted = 1, retired = 1},
		router_prefetch = {enabled = true, ticket = 1, expert = 1, spare_plus_one = 3},
	}
	manager := &executor.residency
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(manager, 3, 1, 4)) {
		return
	}
	defer residency_manager_destroy(manager)
	manager.spare_plus_one = 3
	state := &executor.router_prefetch
	qwen4_prefetch_score(state, []u32{1})
	residency_shrink_to_budget(manager, RESIDENCY_HEADROOM_BYTES+2*manager.slab_bytes)
	qwen4_prefetch_commit(&executor)
	testing.expect_value(t, manager.slab_for_expert[1], i32(-1))
	manager.spare_plus_one = 2
	qwen4_prefetch_commit(&executor)
	testing.expect_value(t, manager.slab_for_expert[1], i32(-1))
	qwen4_prefetch_begin(&executor)
	testing.expect(t, !state.matched && !state.hit && state.ticket == 0)
	residency_shrink_to_budget(manager, RESIDENCY_HEADROOM_BYTES+3*manager.slab_bytes)
	manager.spare_plus_one = 3
	qwen4_prefetch_commit(&executor)
	testing.expect_value(t, manager.promotions, u64(0))
}

@(test)
test_qwen4_prefetch_shrink_and_oob_guards :: proc(t: ^testing.T) {
	slabs: [2]Qwen4_Vk_Hybrid_Slab
	slabs[0] = {chunk = 0, offset = 0}
	slabs[1] = {chunk = 1, offset = 0}
	pool: [1]vk.Buffer
	layers: [2]Qwen4_Vk_Decode_Layer
	executor := Qwen4_Vk_Hybrid_Executor{
		slabs = slabs[:],
		slab_pool = pool[:],
		decode_graph = {layers = layers[:]},
		promotion_ring = {timeline = 1, submitted = 1, retired = 1},
		router_prefetch = {enabled = true, ticket = 1, target = 1, expert = 1, spare_plus_one = 2, published = true, matched = true, hit = true},
	}
	manager := &executor.residency
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(manager, 2, 2, 4)) {
		return
	}
	defer residency_manager_destroy(manager)
	manager.spare_plus_one = 2
	// `slabs[1].chunk == 1` is past `len(slab_pool) == 1`, so completion must fail closed.
	testing.expect(t, !qwen4_prefetch_completed(&executor))
	// OOB target in feedback is a safe no-op.
	executor.router_prefetch.target = 99
	qwen4_prefetch_feedback(&executor)
	// Publish with nil mapped pointer is a safe no-op.
	executor.router_prefetch.target = 1
	testing.expect_value(t, qwen4_prefetch_publish(&executor), Qwen4_Vk_Hybrid_Error.None)
	testing.expect_value(t, executor.router_prefetch.stats.published, u64(0))
	// `qwen4_prefetch_reset` clears transient fields while preserving stats and enabled.
	qwen4_prefetch_reset(&executor)
	testing.expect(t, executor.router_prefetch.enabled)
	testing.expect_value(t, executor.router_prefetch.ticket, u64(0))
	testing.expect(t, !executor.router_prefetch.published && !executor.router_prefetch.matched && !executor.router_prefetch.hit)
	testing.expect_value(t, executor.router_prefetch.spare_plus_one, 0)
}
