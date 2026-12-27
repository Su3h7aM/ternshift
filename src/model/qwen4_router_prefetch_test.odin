package model

import "core:mem"
import "core:testing"
import cpu "../cpu"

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
