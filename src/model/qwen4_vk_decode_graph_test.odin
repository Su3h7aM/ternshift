package model

import "core:fmt"
import "core:math"
import "core:mem"
import "core:slice"
import "core:testing"
import "vendor:vulkan"
import tensor "../tensor"
import vk "../vk"

@(test)
test_qwen4_missing_gpu_route :: proc(t: ^testing.T) {
	weights := Qwen4_Weights{cfg = {expert_used_count = 1, expert_count = 2}}
	layers: [1]Qwen4_Vk_Decode_Layer
	readback := [5]u32{0, 0, 0, 0, max(u32)}
	verify_layers: [1]Qwen4_Vk_Verify_Layer
	verify := [10]u32{0, 0, 0, 0, 0, 0, 0, 0, 0, max(u32)}
	batch := Qwen4_Vk_Hybrid_Batch{
		verify_graph = {layers = verify_layers[:], readback = {mapped = &verify[0]}, readback_stride = len(verify)},
	}
	executor := Qwen4_Vk_Hybrid_Executor{
		weights = &weights,
		batch = &batch,
		decode_graph = {layers = layers[:], route_readback = {mapped = &readback[0]}},
	}
	testing.expect_value(t, qwen4_gpu_route_check([]u32{0}, 2), Qwen4_Vk_Hybrid_Error.None)
	executor.decode_graph.pending = &executor.decode_graph.tail
	testing.expect_value(t, qwen4_vk_decode_graph_resume(&executor, 0, nil, nil, nil), Qwen4_Vk_Hybrid_Error.Non_Finite_Logits)
	testing.expect(t, executor.decode_graph.pending == nil && executor.trunk_bind.poisoned)
	testing.expect_value(t, qwen4_vk_verify_graph_cpu(&executor, 0, 2, nil), Qwen4_Vk_Hybrid_Error.Non_Finite_Logits)
	readback[4] = 0
	testing.expect_value(t, qwen4_vk_decode_graph_cpu(&executor, 0, nil, nil, nil), Qwen4_Vk_Hybrid_Error.Unsupported_Weights)

	ids := [2]i32{0, -1}
	mtp := Qwen4_Mtp_Vk_State{
		router_mode = .Q8_0_GPU,
		dims = {experts = 2, top_k_experts = 2},
		bufs = {router_ids = {mapped = &ids[0]}},
	}
	testing.expect_value(t, qwen4_mtp_vk_host_experts(&mtp, nil), Qwen4_Mtp_Vk_Error.Non_Finite_Logits)
}

@(test)
test_qwen4_vk_decode_graph_tail_reuse :: proc(t: ^testing.T) {
	executor := Qwen4_Vk_Hybrid_Executor{ctx = {device_lost = true}}
	graph := &executor.decode_graph
	key := Qwen4_Vk_Decode_Tail_Key{hidden = 128, compute_logits = true}
	graph.tail_key = key
	graph.tail_cached = true
	testing.expect_value(t, qwen4_vk_decode_graph_record_tail(&executor, 128, true, false), Qwen4_Vk_Hybrid_Error.None)

	metrics: vk.Metrics
	requests := [?]Qwen4_Vk_Decode_Tail_Key{
		{64, true, false, false},
		{128, false, false, false},
		{128, true, true, false},
		{128, true, false, true},
		key,
	}
	for request, index in requests {
		graph.tail_cached = true
		graph.predicated = request.predicated
		executor.ctx.metrics = request == key ? &metrics : nil
		err := qwen4_vk_decode_graph_record_tail(&executor, request.hidden, request.compute_logits, request.argmax)
		testing.expectf(t, err == .Vulkan && executor.last_vk_error == .Device_Lost, "expected a new recording for case %d", index)
		testing.expect(t, !graph.tail_cached)
	}
}

@(test)
test_qwen4_vk_decode_graph_rotates_the_single_promotion :: proc(t: ^testing.T) {
	weights := Qwen4_Weights{cfg = {expert_used_count = 1}}
	layers: [3]Qwen4_Vk_Decode_Layer
	readbacks := [3][5]u32{{1, 1, 0, 0, 0}, {1, 1, 0, 0, 0}, {0, 1, 0, 0, 0}}
	accesses: [1]Residency_Access
	slabs: [1]int
	executor := Qwen4_Vk_Hybrid_Executor{
		weights = &weights,
		decode_graph = {layers = layers[:], route_readback = {mapped = &readbacks[0][0]}},
		decode_tokens = 1,
		decode_max_promotions_per_token = 1,
		promotion_ring = {timeline = 1},
		accesses = accesses[:],
		slab_indices = slabs[:],
	}
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&executor.residency, 3, 3, 2)) {
		return
	}
	defer residency_manager_destroy(&executor.residency)
	manager := &executor.residency
	manager.promote_min_hits = 1
	residency_place_expert(manager, 0, 0, 1)
	residency_place_expert(manager, 1, 1, 1)
	residency_place_expert(manager, 2, 2, 0)

	promotions: [QWEN4_VK_HYBRID_MAX_ASYNC_PROMOTIONS_PER_TOKEN]int
	testing.expect_value(t, qwen4_vk_decode_graph_account_residency(&executor, promotions[:]), 1)
	testing.expect_value(t, promotions[0], 1)
	testing.expect_value(t, manager.slab_for_expert[2], RESIDENCY_UPLOAD_PENDING)
	testing.expect_value(t, residency_slab_for(manager, 1, 0), -1)
	testing.expect_value(t, residency_slab_for(manager, 1, 1), -1)
	testing.expect_value(t, residency_slab_for(manager, 0, 1), 0)
	testing.expect_value(t, manager.promotions_this_step, 1)
	testing.expect_value(t, manager.fills_this_step, 0)
	testing.expect_value(t, manager.evictions, u64(1))
	testing.expect_value(t, executor.counters.gpu_experts, u64(1))
	testing.expect_value(t, executor.counters.cpu_experts, u64(2))
	testing.expect_value(t, executor.counters.last_gpu_experts, 1)
	testing.expect_value(t, executor.counters.last_cpu_experts, 0)

	qwen4_vk_hybrid_finish_upload(&executor, 1, true)
	testing.expect_value(t, residency_slab_for(manager, 1, 0), 1)

	executor.decode_tokens = 2
	readbacks[1] = {0, 1, 0, 0, 0}
	readbacks[2] = {1, 1, 0, 0, 1}
	testing.expect_value(t, qwen4_vk_decode_graph_account_residency(&executor, promotions[:]), 1)
	testing.expect_value(t, promotions[0], 2)
	testing.expect_value(t, manager.slab_for_expert[5], RESIDENCY_UPLOAD_PENDING)
	testing.expect_value(t, residency_slab_for(manager, 2, 1), -1)
	testing.expect_value(t, residency_slab_for(manager, 2, 0), -1)
	testing.expect_value(t, residency_slab_for(manager, 0, 1), 0)
	testing.expect_value(t, residency_slab_for(manager, 0, 0), -1)
	testing.expect_value(t, manager.promotions_this_step, 1)
	testing.expect_value(t, manager.fills_this_step, 0)
	testing.expect_value(t, manager.evictions, u64(2))
	qwen4_vk_hybrid_finish_upload(&executor, 2, true)
	testing.expect_value(t, residency_slab_for(manager, 2, 1), 2)
}

@(test)
test_qwen4_async_promotion_protects_slab_until_timeline_completion :: proc(t: ^testing.T) {
	executor: Qwen4_Vk_Hybrid_Executor
	manager := &executor.residency
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(manager, 1, 1, 3)) {
		return
	}
	defer residency_manager_destroy(manager)
	residency_place_expert(manager, 0, 0, 0)
	residency_reserve_upload(manager, 0)
	executor.promotion_ring = {timeline = 1, submitted = 1, tags = {0, 0, 0}}
	executor.decode_max_promotions_per_token = 9
	manager.promote_min_hits = 1

	qwen4_vk_hybrid_retire_promotions(&executor, 0)
	testing.expect_value(t, executor.counters.uploads, u64(0))
	testing.expect_value(t, residency_slab_for(manager, 0, 0), -1)
	testing.expect_value(t, qwen4_vk_hybrid_async_promotion_cap(&executor, 1), 2)
	executor.promotion_ring.submitted = vk.TRANSFER_RING_SLOTS
	testing.expect_value(t, qwen4_vk_hybrid_async_promotion_cap(&executor, 1), 0)
	executor.promotion_ring.submitted = 1
	testing.expect_value(t, residency_record_decode(manager, 0, 0, 1, 2, 0, nil), Residency_Access.Miss)
	testing.expect_value(t, residency_record_decode(manager, 0, 1, 1, 2, 0, nil), Residency_Access.Miss)
	testing.expect_value(t, residency_record_access(manager, 0, 1, 1), Residency_Access.Miss)
	testing.expect(t, !residency_prefill_admit(manager, 0, 0, 1, 0))
	testing.expect(t, !residency_prefill_admit(manager, 0, 1, 1, 0))
	testing.expect_value(t, residency_shrink_to_budget(manager, 0), 0)

	qwen4_vk_hybrid_retire_promotions(&executor, 1)
	qwen4_vk_hybrid_retire_promotions(&executor, 1)
	testing.expect_value(t, executor.counters.uploads, u64(1))
	testing.expect_value(t, residency_slab_for(manager, 0, 0), 0)
	testing.expect_value(t, residency_record_decode(manager, 0, 0, 2, 2, 0, nil), Residency_Access.Hit)
	testing.expect_value(t, residency_record_decode(manager, 0, 1, 2, 2, 0, nil), Residency_Access.Promoted)
}

@(test)
test_qwen4_disabled_ring_promotion_failure_releases_slab :: proc(t: ^testing.T) {
	executor := Qwen4_Vk_Hybrid_Executor{decode_max_promotions_per_token = 1}
	manager := &executor.residency
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(manager, 1, 1, 1)) {
		return
	}
	defer residency_manager_destroy(manager)
	testing.expect_value(t, qwen4_vk_hybrid_async_promotion_cap(&executor, 1), 1)
	residency_place_expert(manager, 0, 0, 0)
	residency_reserve_upload(manager, 0)
	testing.expect_value(t, qwen4_vk_hybrid_queue_promotion(&executor, 0), Qwen4_Vk_Hybrid_Error.Invalid_Argument)
	testing.expect_value(t, residency_slab_for(manager, 0, 0), -1)
	testing.expect_value(t, manager.used_slabs, 0)
	testing.expect_value(t, executor.counters.uploads, u64(0))
}

@(test)
test_qwen4_decode_graph_accounts_with_disabled_ring :: proc(t: ^testing.T) {
	weights := Qwen4_Weights{cfg = {expert_used_count = 1}}
	layers: [1]Qwen4_Vk_Decode_Layer
	readback := [5]u32{1, 0, 0, 0, 0}
	accesses: [1]Residency_Access
	slabs: [1]int
	executor := Qwen4_Vk_Hybrid_Executor{
		weights = &weights,
		decode_graph = {layers = layers[:], route_readback = {mapped = &readback[0]}},
		decode_max_promotions_per_token = 1,
		accesses = accesses[:],
		slab_indices = slabs[:],
	}
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&executor.residency, 1, 1, 1)) {
		return
	}
	defer residency_manager_destroy(&executor.residency)
	executor.residency.promote_min_hits = 1
	promotions: [QWEN4_VK_HYBRID_MAX_ASYNC_PROMOTIONS_PER_TOKEN]int
	testing.expect_value(t, qwen4_vk_decode_graph_account_residency(&executor, promotions[:]), 1)
	testing.expect_value(t, promotions[0], 0)
	testing.expect_value(t, residency_slab_for(&executor.residency, 0, 0), -1)
	qwen4_vk_hybrid_finish_upload(&executor, promotions[0], false)
	testing.expect_value(t, executor.residency.used_slabs, 0)
}

@(test)
test_qwen4_cold_fill_budget_splits_from_eviction_cap :: proc(t: ^testing.T) {
	manager: Residency_Manager
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&manager, 5, 1, 8)) {
		return
	}
	defer residency_manager_destroy(&manager)
	manager.promote_min_hits = 1

	// With free slabs available, cold fills use `fill_cap` (4) rather than the
	// steady-state eviction `promotion_cap` (1), and do not consume eviction budget.
	for expert in 0 ..< 4 {
		testing.expect_value(
			t,
			residency_record_decode(&manager, 0, expert, 1, 1, 3, nil, 4),
			Residency_Access.Promoted,
		)
	}
	testing.expect_value(t, manager.used_slabs, 4)
	testing.expect_value(t, manager.fills_this_step, 4)
	testing.expect_value(t, manager.promotions_this_step, 0)
	testing.expect_value(t, manager.evictions, u64(0))
	testing.expect_value(t, residency_record_decode(&manager, 0, 6, 1, 1, 3, nil, 4), Residency_Access.Miss)
	testing.expect_value(t, residency_slab_for(&manager, 0, 6), -1)
	testing.expect_value(t, manager.used_slabs, 4)
	testing.expect_value(t, residency_record_decode(&manager, 0, 6, 2, 1, 3, nil, 4), Residency_Access.Promoted)
	testing.expect_value(t, residency_slab_for(&manager, 0, 6), 4)

	// Once slabs are full, replacements obey `promotion_cap` (1) and hysteresis.
	for _ in 0 ..< 5 {
		_ = residency_record_decode(&manager, 0, 4, 2, 0, 3, nil, 4)
		_ = residency_record_decode(&manager, 0, 5, 2, 0, 3, nil, 4)
	}
	testing.expect_value(t, residency_record_decode(&manager, 0, 4, 3, 1, 3, nil, 4), Residency_Access.Promoted)
	testing.expect_value(t, manager.promotions_this_step, 1)
	testing.expect_value(t, manager.evictions, u64(1))
	testing.expect_value(t, residency_record_decode(&manager, 0, 5, 3, 1, 3, nil, 4), Residency_Access.Miss)

	// Async fill cap scales with transfer ring slots and honors freeze_promotions.
	executor := Qwen4_Vk_Hybrid_Executor{
		decode_max_promotions_per_token = 1,
		promotion_ring = {timeline = 1},
	}
	testing.expect_value(t, qwen4_vk_hybrid_async_fill_cap(&executor, 1), min(QWEN4_VK_HYBRID_UPLOAD_RING_SLOTS, vk.TRANSFER_RING_SLOTS))
	executor.freeze_promotions = true
	testing.expect_value(t, qwen4_vk_hybrid_async_fill_cap(&executor, 1), 0)
}

@(test)
test_qwen4_vk_decode_graph_mixed_residency :: proc(t: ^testing.T) {
	run_qwen4_vk_decode_graph_mixed_residency(t, per_layer = true)
}

// The predicated schedule must match the host-planned forward exactly while
// stopping and resuming once per token at the layer with a CPU expert.
@(test)
test_qwen4_vk_decode_graph_predicated_mixed_residency :: proc(t: ^testing.T) {
	run_qwen4_vk_decode_graph_mixed_residency(t, per_layer = false)
}

// A miss in the last layer leaves only the tail to resubmit.
@(test)
test_qwen4_vk_decode_graph_predicated_last_layer_miss :: proc(t: ^testing.T) {
	run_qwen4_vk_decode_graph_mixed_residency(t, per_layer = false, last_layer_miss = true)
}

@(private = "file")
qwen4_vk_decode_graph_randomize_experts :: proc(fixture: ^Qwen4_Vk_Hybrid_Fixture) {
	shape := fixture.shape
	rng := Qwen4_Vk_Hybrid_Rng{state = 0x1245ab13}
	for &block, layer in fixture.weights.blocks {
		gate_dtype := tensor.DType.IQ4_XS if layer == 0 else tensor.DType.Q4_K
		block.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(fixture, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, gate_dtype)
		block.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(fixture, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, gate_dtype)
		block.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(fixture, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, .Q5_K)
		mem.zero(raw_data(block.ffn_gate_inp.data), len(block.ffn_gate_inp.data))
	}
}

@(private = "file")
run_qwen4_vk_decode_graph_mixed_residency :: proc(t: ^testing.T, per_layer: bool, last_layer_miss := false) {
	fixture: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fixture)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fixture)
	shape := fixture.shape
	qwen4_vk_decode_graph_randomize_experts(&fixture)
	executor: Qwen4_Vk_Hybrid_Executor
	SLAB_LIMIT :: 4
	if !qwen4_vk_hybrid_test_init(t, &executor, &fixture, {vram_total_bytes = 1 << 30, slab_limit = SLAB_LIMIT, stream_decode_misses = per_layer}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !executor.ctx.caps.timeline_semaphore {
		fmt.println("skipping device decode graph test: timeline semaphores unavailable")
		return
	}
	placements := [?][2]int{{0, 0}, {1, 0}, {1, 1}}
	if last_layer_miss {
		placements = {{0, 0}, {0, 1}, {1, 0}}
	}
	miss_layer := last_layer_miss ? 1 : 0
	executor.residency.spare_plus_one = executor.residency.layer_pools[miss_layer].first+1
	for placement in placements {
		layer, expert := placement[0], placement[1]
		slab := residency_next_slab(&executor.residency, layer)
		if !testing.expect_value(t, qwen4_vk_hybrid_upload_expert(&executor, layer, expert, slab), Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		residency_place_expert(&executor.residency, slab, layer, expert)
	}
	qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
	if !testing.expect(t, qwen4_vk_decode_graph_supported(&executor), "fixture must exercise the device planner") {
		return
	}
	if !per_layer && !executor.ctx.caps.conditional_rendering {
		fmt.println("skipping predicated decode graph test: conditional rendering unavailable")
		return
	}
	executor.decode_graph.predicated_opt_in = !per_layer
	// The per-layer schedule streams misses to the GPU, so compare it with an
	// all-resident GPU run instead of the CPU-miss host path.
	all_gpu: Qwen4_Vk_Hybrid_Executor
	if per_layer {
		all_experts := len(fixture.weights.blocks)*shape.experts
		if !qwen4_vk_hybrid_test_init(t, &all_gpu, &fixture, {vram_total_bytes = 1 << 30, slab_limit = all_experts}) {
			return
		}
		for layer in 0 ..< len(fixture.weights.blocks) {
			for expert in 0 ..< shape.experts {
				slab := residency_next_slab(&all_gpu.residency, layer)
				if !testing.expect_value(t, qwen4_vk_hybrid_upload_expert(&all_gpu, layer, expert, slab), Qwen4_Vk_Hybrid_Error.None) {
					return
				}
				residency_place_expert(&all_gpu.residency, slab, layer, expert)
			}
		}
		qwen4_vk_hybrid_set_freeze_promotions(&all_gpu, true)
	}
	defer if per_layer {
		qwen4_vk_hybrid_destroy(&all_gpu)
	}

	reference, state_err := qwen4_state_init(&fixture.weights, shape.seq)
	if !testing.expect_value(t, state_err, Qwen4_Error.None) {
		return
	}
	defer qwen4_state_destroy(&reference)
	tokens: [QWEN4_VK_HYBRID_BATCH_SHAPE.seq]i32
	for &token, pos in tokens {
		token = i32((pos*17+5)%shape.vocab)
	}
	device_logits: [len(tokens)][QWEN4_VK_HYBRID_BATCH_SHAPE.vocab]f32
	device_residual: [len(tokens)][QWEN4_VK_HYBRID_BATCH_SHAPE.width*QWEN4_VK_HYBRID_BATCH_SHAPE.streams]f32
	before := executor.counters
	for token, pos in tokens {
		logits, err := qwen4_vk_hybrid_forward_token_gpu(
			&fixture.weights, &fixture.state, &fixture.scratch, &fixture.pool, &executor, token, pos, true,
		)
		if !testing.expectf(t, err == .None, "device forward: %v (%v)", err, executor.last_vk_error) {
			return
		}
		copy(device_logits[pos][:], logits)
		copy(device_residual[pos][:], fixture.state.res_hc)
	}
	testing.expect_value(t, executor.decode_graph.predicated, !per_layer)
	testing.expect(t, executor.decode_graph.direct_ffn_mixed, "fixture must exercise direct_ffn_mixed barrier path")
	if per_layer {
		testing.expect_value(t, executor.decode_graph.ready_value, u64(len(tokens)*len(fixture.weights.blocks)))
	} else {
		testing.expect_value(t, executor.decode_graph.ready_value, u64(0))
		testing.expect_value(t, executor.decode_graph.resumes, 1)
	}
	expected_gpu := len(tokens)*(len(placements)+(per_layer ? 1 : 0))
	testing.expect_value(t, executor.counters.gpu_experts-before.gpu_experts, u64(expected_gpu))
	testing.expect_value(t, executor.counters.cpu_experts-before.cpu_experts, u64(per_layer ? 0 : len(tokens)))
	testing.expect_value(t, executor.decode_graph.layers[0].route.reuse_count, u64(1))
	testing.expect_value(t, executor.decode_graph.tail.reuse_count, u64(1))
	if last_layer_miss {
		testing.expect_value(t, executor.decode_graph.resumes, 1)
	}
	testing.expect_value(t, executor.decode_graph.layers[1].route.reuse_count, u64(len(tokens)))
	for &layer in executor.decode_graph.layers {
		testing.expect_value(t, layer.experts.reuse_count, u64(1))
	}

	if !per_layer {
		executor.ctx.caps.timeline_semaphore = false
	}
	ref_executor := &executor
	if per_layer {
		ref_executor = &all_gpu
	}
	for token, pos in tokens {
		want, want_err := qwen4_vk_hybrid_forward_token_gpu(
			&fixture.weights, &reference, &fixture.scratch, &fixture.pool, ref_executor, token, pos, true,
		)
		if !testing.expectf(t, want_err == .None, "reference forward: %v (%v)", want_err, ref_executor.last_vk_error) {
			return
		}
		testing.expectf(t, qwen4_vk_hybrid_max_error(device_logits[pos][:], want) <= 1e-6, "logits differ at token %d", pos)
		testing.expectf(t, qwen4_vk_hybrid_max_error(device_residual[pos][:], reference.res_hc) <= 1e-6, "residual differs at token %d", pos)
	}
	if !per_layer {
		executor.ctx.caps.timeline_semaphore = true
	}
	testing.expect_value(t, executor.last_vk_error, vk.Vk_Error.None)
	if executor.promotion_ring.timeline == 0 {
		fmt.println("skipping decode graph promotion stress: promotion ring unavailable")
		return
	}

	qwen4_vk_hybrid_set_freeze_promotions(&executor, false)
	initial_evictions := executor.residency.evictions
	initial_uploads := executor.counters.uploads
	promoted_placements: [len(tokens)][SLAB_LIMIT][2]int
	qwen4_state_reset(&fixture.state)
	for token, pos in tokens {
		winner: i32
		_, err := qwen4_vk_hybrid_forward_token_gpu(
			&fixture.weights, &fixture.state, &fixture.scratch, &fixture.pool, &executor, token, pos, true, &winner,
		)
		if !testing.expectf(t, err == .None, "device forward during promotion churn: %v (%v)", err, executor.last_vk_error) {
			return
		}
		logits := slice.from_ptr((^f32)(executor.trunk_buffers.logits_buf.mapped), shape.vocab)
		for value, index in logits {
			if !testing.expectf(t, !math.is_nan(value) && !math.is_inf(value), "non-finite logit %d during promotion at token %d", index, pos) {
				return
			}
		}
		if !testing.expectf(t, winner >= 0 && int(winner) < len(logits), "invalid device argmax at token %d: %d", pos, winner) {
			return
		}
		testing.expect_value(t, logits[winner], logits[qwen4_argmax(logits)])
		copy(device_logits[pos][:], logits)
		copy(device_residual[pos][:], fixture.state.res_hc)
		for &placement in promoted_placements[pos] {
			placement = {-1, -1}
		}
		snapshot := slice.from_ptr((^i32)(executor.decode_graph.residency.mapped), len(executor.residency.slab_for_expert))
		for device_slab, index in snapshot {
			if device_slab >= 0 {
				layer := index/shape.experts
				slab := int(device_slab)-qwen4_slab_bias(&executor.residency, layer)
				promoted_placements[pos][slab] = {layer, index%shape.experts}
			}
		}
		if pos%2 == 0 && !testing.expect_value(t, vk.transfer_ring_wait(&executor.ctx, &executor.promotion_ring), vk.Vk_Error.None) {
			return
		}
	}
	testing.expect(t, executor.residency.evictions > initial_evictions, "decode must evict a resident expert")
	testing.expect(t, executor.counters.uploads-initial_uploads > vk.TRANSFER_RING_SLOTS, "decode must retire promotions after reusing a ring slot")

	qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
	qwen4_state_reset(&reference)
	for token, pos in tokens {
		for placement, index in promoted_placements[pos] {
			slab := executor.residency.slabs[index]
			if int(slab.layer) != placement[0] || int(slab.expert) != placement[1] {
				residency_clear_slab(&executor.residency, index)
			}
		}
		for placement, index in promoted_placements[pos] {
			if placement[0] < 0 || executor.residency.slabs[index].occupant {
				continue
			}
			layer, expert := placement[0], placement[1]
			if !testing.expect_value(t, qwen4_vk_hybrid_upload_expert(&executor, layer, expert, index), Qwen4_Vk_Hybrid_Error.None) {
				return
			}
			residency_place_expert(&executor.residency, index, layer, expert)
		}
		logits, err := qwen4_vk_hybrid_forward_token_gpu(
			&fixture.weights, &reference, &fixture.scratch, &fixture.pool, &executor, token, pos, true,
		)
		if !testing.expectf(t, err == .None, "device forward with replayed placement: %v (%v)", err, executor.last_vk_error) {
			return
		}
		for value, index in logits {
			if !testing.expectf(t, math.abs(value-device_logits[pos][index]) <= 1e-6, "async upload changed logit %d at token %d", index, pos) {
				return
			}
		}
		for value, index in reference.res_hc {
			if !testing.expectf(t, math.abs(value-device_residual[pos][index]) <= 1e-6, "async upload changed residual %d at token %d", index, pos) {
				return
			}
		}
	}
}


@(test)
test_qwen4_vk_decode_graph_streams_multiple_misses :: proc(t: ^testing.T) {
	fixture: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fixture)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fixture)
	shape := fixture.shape
	qwen4_vk_decode_graph_randomize_experts(&fixture)
	all_experts := len(fixture.weights.blocks)*shape.experts
	token := i32(5)
	hidden := shape.width*shape.streams
	want_logits: [QWEN4_VK_HYBRID_BATCH_SHAPE.vocab]f32
	want_residual: [QWEN4_VK_HYBRID_BATCH_SHAPE.width*QWEN4_VK_HYBRID_BATCH_SHAPE.streams]f32

	all_gpu: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &all_gpu, &fixture, {vram_total_bytes = 1 << 30, slab_limit = all_experts}) {
		return
	}
	for layer in 0 ..< len(fixture.weights.blocks) {
		for expert in 0 ..< shape.experts {
			slab := residency_next_slab(&all_gpu.residency, layer)
			if !testing.expect_value(t, qwen4_vk_hybrid_upload_expert(&all_gpu, layer, expert, slab), Qwen4_Vk_Hybrid_Error.None) {
				qwen4_vk_hybrid_destroy(&all_gpu)
				return
			}
			residency_place_expert(&all_gpu.residency, slab, layer, expert)
		}
	}
	qwen4_vk_hybrid_set_freeze_promotions(&all_gpu, true)
	qwen4_state_reset(&fixture.state)
	reference_logits, reference_err := qwen4_vk_hybrid_forward_token_gpu(
		&fixture.weights, &fixture.state, &fixture.scratch, &fixture.pool, &all_gpu, token, 0, true,
	)
	if !testing.expectf(t, reference_err == .None, "all-GPU reference: %v (%v)", reference_err, all_gpu.last_vk_error) {
		qwen4_vk_hybrid_destroy(&all_gpu)
		return
	}
	copy(want_logits[:], reference_logits)
	copy(want_residual[:], fixture.state.res_hc[:hidden])
	qwen4_vk_hybrid_destroy(&all_gpu)

	scratch: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &scratch, &fixture, {vram_total_bytes = 1 << 30, slab_limit = 4, stream_decode_misses = true}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&scratch)
	if !scratch.ctx.caps.timeline_semaphore {
		fmt.println("skipping device decode graph streaming test: timeline semaphores unavailable")
		return
	}
	if !testing.expect(t, qwen4_vk_decode_graph_supported(&scratch), "fixture must exercise the device planner") {
		return
	}
	qwen4_vk_hybrid_set_freeze_promotions(&scratch, true)
	qwen4_state_reset(&fixture.state)
	before := scratch.counters
	got, err := qwen4_vk_hybrid_forward_token_gpu(
		&fixture.weights, &fixture.state, &fixture.scratch, &fixture.pool, &scratch, token, 0, true,
	)
	if !testing.expectf(t, err == .None, "scratch stream forward: %v (%v)", err, scratch.last_vk_error) {
		return
	}
	testing.expect_value(t, scratch.counters.gpu_experts-before.gpu_experts, u64(shape.top_k*len(fixture.weights.blocks)))
	testing.expect_value(t, scratch.counters.cpu_experts-before.cpu_experts, u64(0))
	testing.expect(t, scratch.decode_graph.stream_used, "two misses per layer must take the stream path")
	testing.expect_value(t, scratch.decode_graph.layers[0].stream_promoted, 0)
	testing.expect_value(t, scratch.decode_graph.layers[1].stream_promoted, 0)
	testing.expectf(t, qwen4_vk_hybrid_max_error(got, want_logits[:]) <= 1e-6, "scratch stream logits differ")
	testing.expectf(t, qwen4_vk_hybrid_max_error(fixture.state.res_hc[:hidden], want_residual[:]) <= 1e-6, "scratch stream residual differs")

	direct: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &direct, &fixture, {vram_total_bytes = 1 << 30, slab_limit = 4, stream_decode_misses = true}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&direct)
	if !testing.expect(t, qwen4_vk_decode_graph_supported(&direct), "direct stream fixture must exercise the device planner") {
		return
	}
	qwen4_vk_hybrid_set_freeze_promotions(&direct, false)
	qwen4_state_reset(&fixture.state)
	direct_before := direct.counters
	promotions_before := direct.residency.promotions
	got_direct, direct_err := qwen4_vk_hybrid_forward_token_gpu(
		&fixture.weights, &fixture.state, &fixture.scratch, &fixture.pool, &direct, token, 0, true,
	)
	if !testing.expectf(t, direct_err == .None, "direct stream forward: %v (%v)", direct_err, direct.last_vk_error) {
		return
	}
	testing.expect_value(t, direct.counters.gpu_experts-direct_before.gpu_experts, u64(shape.top_k*len(fixture.weights.blocks)))
	testing.expect_value(t, direct.counters.cpu_experts-direct_before.cpu_experts, u64(0))
	testing.expect_value(t, direct.residency.promotions-promotions_before, u64(shape.top_k*len(fixture.weights.blocks)))
	testing.expect_value(t, direct.counters.uploads-direct_before.uploads, u64(shape.top_k*len(fixture.weights.blocks)))
	testing.expect(t, direct.decode_graph.predicated == false)
	testing.expect(t, direct.decode_graph.stream_used, "direct promos must stream and publish slabs")
	testing.expect_value(t, direct.decode_graph.layers[0].stream_promoted, shape.top_k)
	testing.expect_value(t, direct.decode_graph.layers[1].stream_promoted, shape.top_k)
	testing.expect_value(t, direct.residency.used_slabs, shape.top_k*len(fixture.weights.blocks))
	placement := slice.from_ptr((^i32)(direct.decode_graph.residency.mapped), len(direct.residency.slab_for_expert))
	for slab, index in direct.residency.slab_for_expert {
		expected := slab < 0 ? slab : slab+i32(qwen4_slab_bias(&direct.residency, index/shape.experts))
		testing.expect_value(t, placement[index], expected)
	}
	testing.expectf(t, qwen4_vk_hybrid_max_error(got_direct, want_logits[:]) <= 1e-6, "direct stream logits differ")
	testing.expectf(t, qwen4_vk_hybrid_max_error(fixture.state.res_hc[:hidden], want_residual[:]) <= 1e-6, "direct stream residual differs")
}

// Lane overrides parse per scope and kernel; malformed or out-of-range
// entries are ignored and the zero value keeps the automatic choice.
@(test)
test_qwen4_gemv_lane_overrides_parse :: proc(t: ^testing.T) {
	executor: Qwen4_Vk_Hybrid_Executor
	qwen4_vk_hybrid_parse_gemv_lanes(&executor, "moe:IQ3_S=4, dense:Q8_0=5,bogus,moe:IQ2_S=9,moe:Q5_K=x")
	testing.expect_value(t, executor.gemv_lanes_moe[.IQ3_S]-1, 4)
	testing.expect_value(t, executor.gemv_lanes_dense[.Q8_0]-1, 5)
	testing.expect_value(t, executor.gemv_lanes_moe[.IQ2_S], 0)
	testing.expect_value(t, executor.gemv_lanes_moe[.Q5_K], 0)
	testing.expect_value(t, executor.gemv_lanes_dense[.IQ3_S], 0)
	auto, _, auto_ok := qwen4_vk_hybrid_gemv_plan(.IQ3_S, 512, 2048, 0)
	forced, _, forced_ok := qwen4_vk_hybrid_gemv_plan(.IQ3_S, 512, 2048, 0, lanes_override = 4)
	testing.expect(t, auto_ok && forced_ok)
	testing.expect_value(t, auto.lanes_per_row_log2, u32(6))
	testing.expect_value(t, forced.lanes_per_row_log2, u32(4))
}

@(test)
test_qwen4_vk_decode_graph_pack_stream_targets_groups_by_chunk :: proc(t: ^testing.T) {
	table: [16]Qwen4_Vk_Hybrid_Batched_Entry
	entries := [7]Qwen4_Vk_Hybrid_Batched_Entry{
		{slot = 0, gate = 10}, // chunk -1 (scratch)
		{slot = 1, gate = 20}, // chunk 2
		{slot = 2, gate = 30}, // chunk 0
		{slot = 3, gate = 40}, // chunk 2
		{slot = 4, gate = 50}, // chunk -3 (normalized to scratch -1)
		{slot = 5, gate = 60}, // chunk 1
		{slot = 6, gate = 70}, // chunk 0
	}
	chunks := [7]int{-1, 2, 0, 2, -3, 1, 0}
	targets: [7]Qwen4_Vk_Decode_Stream_Target

	base :: 4
	groups, ok := qwen4_vk_decode_graph_pack_stream_targets(table[:], base, entries[:], chunks[:], targets[:])
	testing.expect(t, ok)
	testing.expect_value(t, groups, 4)

	want_chunks := [7]int{0, 0, 1, 2, 2, -1, -1}
	want_slots := [7]u32{2, 6, 5, 1, 3, 0, 4}
	for i in 0 ..< len(targets) {
		testing.expect_value(t, targets[i].chunk, want_chunks[i])
		testing.expect_value(t, targets[i].entry, u32(base+i))
		testing.expect_value(t, table[base+i].slot, want_slots[i])
		testing.expect_value(t, table[base+i].gate, u32((int(want_slots[i])+1)*10))
	}

	// Verify run boundaries match the 4 chunk groups.
	runs: [4][2]int
	run_count := 0
	for start := 0; start < len(targets); {
		end := qwen4_vk_decode_graph_stream_run_end(targets[:], start)
		runs[run_count] = {start, end}
		run_count += 1
		start = end
	}
	testing.expect_value(t, run_count, 4)
	testing.expect_value(t, runs, [4][2]int{{0, 2}, {2, 3}, {3, 5}, {5, 7}})

	// All same direct chunk collapses into 1 dispatch pair.
	same_chunks := [3]int{2, 2, 2}
	same_groups, same_ok := qwen4_vk_decode_graph_pack_stream_targets(table[:], 0, entries[:3], same_chunks[:], targets[:3])
	testing.expect(t, same_ok)
	testing.expect_value(t, same_groups, 1)

	// All scratch collapses into 1 dispatch pair.
	scratch_chunks := [3]int{-1, -2, -1}
	scratch_groups, scratch_ok := qwen4_vk_decode_graph_pack_stream_targets(table[:], 0, entries[:3], scratch_chunks[:], targets[:3])
	testing.expect(t, scratch_ok)
	testing.expect_value(t, scratch_groups, 1)
	testing.expect_value(t, targets[0].chunk, -1)
	testing.expect_value(t, targets[1].chunk, -1)
	testing.expect_value(t, targets[2].chunk, -1)

	// Empty input is a valid no-op.
	empty_groups, empty_ok := qwen4_vk_decode_graph_pack_stream_targets(table[:], 0, nil, nil, nil)
	testing.expect(t, empty_ok)
	testing.expect_value(t, empty_groups, 0)

	// Bounds checks reject overflowing table_base, undersized targets, and > MAX_SLOTS.
	_, bad_base := qwen4_vk_decode_graph_pack_stream_targets(table[:], 14, entries[:3], same_chunks[:], targets[:3])
	testing.expect(t, !bad_base)
	_, bad_targets := qwen4_vk_decode_graph_pack_stream_targets(table[:], 0, entries[:3], same_chunks[:], targets[:2])
	testing.expect(t, !bad_targets)
	too_many_chunks: [vk.TRANSFER_STREAM_MAX_SLOTS+1]int
	too_many_entries: [vk.TRANSFER_STREAM_MAX_SLOTS+1]Qwen4_Vk_Hybrid_Batched_Entry
	too_many_targets: [vk.TRANSFER_STREAM_MAX_SLOTS+1]Qwen4_Vk_Decode_Stream_Target
	_, bad_count := qwen4_vk_decode_graph_pack_stream_targets(table[:], 0, too_many_entries[:], too_many_chunks[:], too_many_targets[:])
	testing.expect(t, !bad_count)

	// Non-contiguous entry indices with the same chunk split into separate runs.
	gapped := [3]Qwen4_Vk_Decode_Stream_Target{
		{entry = 4, chunk = 1},
		{entry = 5, chunk = 1},
		{entry = 7, chunk = 1},
	}
	testing.expect_value(t, qwen4_vk_decode_graph_stream_run_end(gapped[:], 0), 2)
	testing.expect_value(t, qwen4_vk_decode_graph_stream_run_end(gapped[:], 2), 3)
}

@(test)
test_qwen4_vk_verify_graph_invalidates_on_bind_change :: proc(t: ^testing.T) {
	blocks: [1]Qwen4_Block_Weights
	weights := Qwen4_Weights{
		cfg = {embedding_length = 64, expert_used_count = 1},
		blocks = blocks[:],
	}
	layers: [1]Qwen4_Vk_Verify_Layer
	layers[0] = {route_cached = true, experts_cached = true}
	batch := Qwen4_Vk_Hybrid_Batch{
		verify_graph = {
			layers = layers[:],
			ready = 1,
			tokens = 2,
			bind_width = 64,
			bind_rec = 10,
			bind_conv = 20,
			bind_ple_conv = 30,
			bind_ple_weight = 40,
		},
	}
	executor := Qwen4_Vk_Hybrid_Executor{
		weights = &weights,
		batch = &batch,
		ctx = {device_lost = true},
		trunk_bind = {
			recurrent = {handle = 99},
			conv = {handle = 20},
			ple_conv = {handle = 30},
			ple_conv_weight = {handle = 40},
		},
	}
	// Run fails during recording because device_lost=true, after invalidating stale route_cached.
	_ = qwen4_vk_verify_graph_run(&executor, nil, 0, 2, nil)
	testing.expect(t, !batch.verify_graph.layers[0].route_cached)
	testing.expect(t, batch.verify_graph.layers[0].experts_cached)
	testing.expect(t, batch.verify_graph.bind_rec == 99)

	// Changing embedding_length also invalidates experts_cached.
	batch.verify_graph.layers[0] = {route_cached = true, experts_cached = true}
	weights.cfg.embedding_length = 128
	_ = qwen4_vk_verify_graph_run(&executor, nil, 0, 2, nil)
	testing.expect(t, !batch.verify_graph.layers[0].route_cached)
	testing.expect(t, !batch.verify_graph.layers[0].experts_cached)
	testing.expect_value(t, batch.verify_graph.bind_width, 128)
}

@(private = "file")
test_waited_fences: [2]vulkan.Fence
@(private = "file")
test_waited_count: int

@(test)
test_qwen4_vk_decode_graph_wait_drains_in_flight_stream_experts :: proc(t: ^testing.T) {
	vk.test_exclusive()
	layers: [1]Qwen4_Vk_Decode_Layer
	layers[0].experts = {fence = 1, in_flight = true}
	layers[0].stream_experts = {fence = 2, in_flight = true}
	executor := Qwen4_Vk_Hybrid_Executor{
		decode_graph = {
			layers = layers[:],
			pending = &layers[0].experts,
			submitted = 1,
		},
	}
	// Stub fence waits: record which fence handles were waited on so we prove
	// stream_experts is waited explicitly when pending is not graph.tail.
	test_waited_fences = {}
	test_waited_count = 0
	prev_wait := vulkan.WaitForFences
	defer vulkan.WaitForFences = prev_wait
	vulkan.WaitForFences = proc "system" (_: vulkan.Device, _: u32, pFences: [^]vulkan.Fence, _: b32, _: u64) -> vulkan.Result {
		if test_waited_count < len(test_waited_fences) {
			test_waited_fences[test_waited_count] = pFences[0]
		}
		test_waited_count += 1
		return .SUCCESS
	}
	err := qwen4_vk_decode_graph_wait(&executor)
	testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None)
	testing.expect_value(t, test_waited_count, 2)
	testing.expect(t, test_waited_fences[0] == 1 && test_waited_fences[1] == 2)
	testing.expect(t, !executor.decode_graph.layers[0].experts.in_flight)
	testing.expect(t, !executor.decode_graph.layers[0].stream_experts.in_flight)
}

@(test)
test_qwen4_vk_decode_graph_stream_misses_rolls_back_on_error :: proc(t: ^testing.T) {
	weights := Qwen4_Weights{cfg = {expert_count = 2, expert_used_count = 1}}
	layers: [1]Qwen4_Vk_Decode_Layer
	slabs: [1]Qwen4_Vk_Hybrid_Slab
	slabs[0] = {chunk = -1}
	placement := [2]i32{-1, -1}
	protected: [1]int
	targets: [1]Qwen4_Vk_Decode_Stream_Target
	misses := [5]u32{1, 1, 0, 0, 0}
	table: [1]Qwen4_Vk_Hybrid_Batched_Entry
	executor := Qwen4_Vk_Hybrid_Executor{
		weights = &weights,
		slab_stride = 64,
		slabs = slabs[:],
		decode_max_promotions_per_token = 1,
		decode_graph = {
			layers = layers[:],
			stream_slots = 1,
			residency = {mapped = &placement[0]},
			token_protected = protected[:],
			stream_targets = targets[:],
		},
		buffers = {
			batched_table = {mapped = &table[0], size = size_of(table)},
		},
	}
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&executor.residency, 2, 1, 1)) {
		return
	}
	defer residency_manager_destroy(&executor.residency)
	executor.residency.promote_min_hits = 1
	executor.decode_tokens = 1

	err := qwen4_vk_decode_graph_stream_misses(&executor, 0, misses[:])
	testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.Invalid_Argument)
	testing.expect(t, !executor.residency.slabs[0].occupant)
	testing.expect_value(t, residency_slab_for(&executor.residency, 0, 0), -1)
	testing.expect_value(t, placement[0], i32(-1))
	testing.expect_value(t, executor.residency.used_slabs, 0)
	testing.expect_value(t, executor.decode_graph.layers[0].stream_promoted, 0)
}

@(test)
test_qwen4_vk_decode_graph_route_fused_top_k_limit :: proc(t: ^testing.T) {
	cases := [?]struct {
		top_k: int,
		want:  bool,
	}{
		{63, true},
		{64, true},
		{65, false},
		{256, false},
	}
	for tc in cases {
		weights := Qwen4_Weights{cfg = {expert_used_count = tc.top_k}}
		executor := Qwen4_Vk_Hybrid_Executor{
			weights = &weights,
			allocator = context.allocator,
			router_mode = .Q8_0_GPU,
			ctx = {device_lost = true},
			pipelines = {route = {pipeline = 1}},
		}
		testing.expectf(
			t,
			qwen4_vk_decode_graph_route_fused_supported(&executor) == tc.want,
			"top_k=%d expected supported=%v", tc.top_k, tc.want,
		)
		err := qwen4_vk_decode_graph_init_route_fused(&executor)
		if tc.want {
			testing.expectf(t, err == .Vulkan && executor.last_vk_error != .None, "top_k=%d should enter fused pipeline creation, got err=%v vk_err=%v", tc.top_k, err, executor.last_vk_error)
		} else {
			testing.expectf(t, err == .None && executor.decode_graph.route_fused.pipeline == 0, "top_k=%d should fall back to tiled moe_plan", tc.top_k)
		}
	}
}
