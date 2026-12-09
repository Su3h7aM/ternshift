package model

import "core:fmt"
import "core:mem"
import "core:testing"
import vk "../vk"

@(test)
test_qwen4_vk_decode_graph_mixed_residency :: proc(t: ^testing.T) {
	fixture: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fixture)) {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fixture)
	shape := fixture.shape
	rng := Qwen4_Vk_Hybrid_Rng{state = 0x1245ab13}
	for &block in fixture.weights.blocks {
		block.ffn_gate_exps = qwen4_vk_hybrid_fixture_random_expert(&fixture, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .Q4_K)
		block.ffn_up_exps = qwen4_vk_hybrid_fixture_random_expert(&fixture, &rng, shape.ff*shape.experts, shape.width, shape.ff, shape.experts, .Q4_K)
		block.ffn_down_exps = qwen4_vk_hybrid_fixture_random_expert(&fixture, &rng, shape.width*shape.experts, shape.ff, shape.width, shape.experts, .Q5_K)
		mem.zero(raw_data(block.ffn_gate_inp.data), len(block.ffn_gate_inp.data))
	}
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_test_init(t, &executor, &fixture, {vram_total_bytes = 1 << 30, slab_limit = 3}) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	if !executor.ctx.caps.timeline_semaphore {
		fmt.println("skipping device decode graph test: timeline semaphores unavailable")
		return
	}
	placements := [?][2]int{{0, 0}, {1, 0}, {1, 1}}
	for placement, slab in placements {
		layer, expert := placement[0], placement[1]
		if !testing.expect_value(t, qwen4_vk_hybrid_upload_expert(&executor, layer, expert, slab), Qwen4_Vk_Hybrid_Error.None) {
			return
		}
		residency_place_expert(&executor.residency, slab, layer, expert)
	}
	qwen4_vk_hybrid_set_freeze_promotions(&executor, true)
	if !testing.expect(t, qwen4_vk_decode_graph_supported(&executor), "fixture must exercise the device planner") {
		return
	}

	reference, state_err := qwen4_state_init(&fixture.weights, shape.seq)
	if !testing.expect_value(t, state_err, Qwen4_Error.None) {
		return
	}
	defer qwen4_state_destroy(&reference)
	tokens :: [?]i32{5, 9, 3, 12, 4}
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
	testing.expect_value(t, executor.decode_graph.ready_value, u64(len(tokens)*len(fixture.weights.blocks)))
	testing.expect_value(t, executor.counters.gpu_experts-before.gpu_experts, u64(len(tokens)*len(placements)))
	testing.expect_value(t, executor.counters.cpu_experts-before.cpu_experts, u64(len(tokens)))
	testing.expect_value(t, executor.decode_graph.layers[0].route.reuse_count, u64(1))
	testing.expect_value(t, executor.decode_graph.layers[1].route.reuse_count, u64(len(tokens)))
	for &layer in executor.decode_graph.layers {
		testing.expect_value(t, layer.experts.reuse_count, u64(1))
	}

	executor.ctx.caps.timeline_semaphore = false
	for token, pos in tokens {
		want, want_err := qwen4_vk_hybrid_forward_token_gpu(
			&fixture.weights, &reference, &fixture.scratch, &fixture.pool, &executor, token, pos, true,
		)
		if !testing.expectf(t, want_err == .None, "host-planned forward: %v (%v)", want_err, executor.last_vk_error) {
			return
		}
		testing.expectf(t, qwen4_vk_hybrid_max_error(device_logits[pos][:], want) <= 1e-6, "logits differ at token %d", pos)
		testing.expectf(t, qwen4_vk_hybrid_max_error(device_residual[pos][:], reference.res_hc) <= 1e-6, "residual differs at token %d", pos)
	}
	executor.ctx.caps.timeline_semaphore = true
	testing.expect_value(t, executor.last_vk_error, vk.Vk_Error.None)
}
