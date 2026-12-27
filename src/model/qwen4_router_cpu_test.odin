package model

import "core:math"
import "core:mem"
import "core:slice"
import "core:testing"
import cpu "../cpu"
import tensor "../tensor"

@(test)
test_qwen4_vk_host_router_tiled :: proc(t: ^testing.T) {
	TOKENS :: 67
	WIDTH :: 19
	EXPERTS :: 257
	TOP :: 8
	gate: [EXPERTS*WIDTH]f32
	input: [TOKENS*WIDTH]f32
	qwen4_router_cpu_test_fill(gate[:], 1)
	qwen4_router_cpu_test_fill(input[:(TOKENS-1)*WIDTH], 2)
	blocks := [1]Qwen4_Block_Weights{
		{ffn_gate_inp = {rows = EXPERTS, cols = WIDTH, dtype = .F32, data = mem.slice_to_bytes(gate[:])}},
	}
	weights := Qwen4_Weights{blocks = blocks[:], cfg = {expert_used_count = TOP}}
	executor := Qwen4_Vk_Hybrid_Executor{weights = &weights, router_mode = .F32_Host}
	want_ids, got_ids: [TOKENS*TOP]i32
	want_weights, got_weights: [TOKENS*TOP]f32
	want_logits, got_logits: [TOKENS*EXPERTS]f32
	pool: tensor.Thread_Pool
	if !testing.expect_value(t, tensor.thread_pool_init(&pool, 4), tensor.Pool_Error.None) {
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	if !testing.expect_value(t, qwen4_vk_hybrid_route_host(
		&executor, 0, input[:], TOKENS, want_ids[:], want_weights[:], want_logits[:], nil, nil,
	), Qwen4_Vk_Hybrid_Error.None) {
		return
	}
	testing.expect_value(t, qwen4_vk_hybrid_route_host(
		&executor, 0, input[:], TOKENS, got_ids[:], got_weights[:], got_logits[:], nil, &pool,
	), Qwen4_Vk_Hybrid_Error.None)
	testing.expect(t, slice.equal(got_ids[:], want_ids[:]))
	testing.expect(t, slice.equal(got_weights[:], want_weights[:]))
	testing.expect(t, slice.equal(got_logits[:], want_logits[:]))
	testing.expect(t, slice.equal(got_ids[(TOKENS-1)*TOP:], []i32{0, 1, 2, 3, 4, 5, 6, 7}))

	input[(TOKENS-1)*WIDTH] = math.QNAN_F32
	testing.expect_value(t, qwen4_vk_hybrid_route_host(
		&executor, 0, input[:], TOKENS, got_ids[:], got_weights[:], got_logits[:], nil, &pool,
	), Qwen4_Vk_Hybrid_Error.Non_Finite_Logits)
}

// Parity, allocation and timing tests for the CPU Qwen4 router
// (`qwen4_router_cpu_route_batch`). The reference path is always
// `cpu.qwen4_moe_route` over scalar-order logits: the CPU router must pick
// exactly the same experts and agree on the renormalized weights to 1e-6.

// qwen4_router_cpu_test_value is one deterministic pseudo-random value in
// [-0.05, 0.05) derived from its flat index and a per-buffer salt. The small
// magnitude keeps the reference logits O(0.1), the scale a normalized hidden
// row dotted with a trained router row actually produces.
@(private)
qwen4_router_cpu_test_value :: proc(index: int, salt: u32) -> f32 {
	h := u32(index) * 0x9E3779B1 + salt * 0x85EBCA6B + 0x27D4EB2F
	h = h ~ (h >> 15)
	h *= 0x2C1B3C6D
	h = h ~ (h >> 12)
	h *= 0x297A2D39
	h = h ~ (h >> 15)
	unit := f32(h >> 8) / f32(u32(1 << 24))
	return (unit * 2 - 1) * 0.05
}

// qwen4_router_cpu_test_fill overwrites `dst` with the deterministic values
// for `salt`.
@(private)
qwen4_router_cpu_test_fill :: proc(dst: []f32, salt: u32) {
	for &value, index in dst {
		value = qwen4_router_cpu_test_value(index, salt)
	}
}

// qwen4_router_cpu_test_reference routes every token through the scalar
// reference: ascending-order dots for the logits, then `cpu.qwen4_moe_route`.
// The caller owns the returned token-major ids and weights.
@(private)
qwen4_router_cpu_test_reference :: proc(
	gate_w: []f32,
	x_batch: []f32,
	token_count: int,
	dim: int,
	n_experts: int,
	top_k: int,
) -> ([]i32, []f32) {
	ids := make([]i32, token_count * top_k)
	weights := make([]f32, token_count * top_k)
	logits := make([]f32, n_experts)
	defer delete(logits)
	probabilities := make([]f32, n_experts)
	defer delete(probabilities)
	selected := make([]int, top_k)
	defer delete(selected)
	for token in 0..<token_count {
		for expert in 0..<n_experts {
			sum := f32(0)
			for d in 0..<dim {
				sum += gate_w[expert * dim + d] * x_batch[token * dim + d]
			}
			logits[expert] = sum
		}
		cpu.qwen4_moe_route(selected, weights[token * top_k:][:top_k], logits, probabilities)
		for slot in 0..<top_k {
			ids[token * top_k + slot] = i32(selected[slot])
		}
	}
	return ids, weights
}

// qwen4_router_cpu_test_compare counts expert-id mismatches between two
// token-major routings and returns the largest absolute weight error.
@(private)
qwen4_router_cpu_test_compare :: proc(got_ids: []i32, got_weights: []f32, want_ids: []i32, want_weights: []f32) -> (int, f32) {
	mismatches := 0
	max_err := f32(0)
	for index in 0..<len(want_ids) {
		if got_ids[index] != want_ids[index] {
			mismatches += 1
		}
		max_err = max(max_err, math.abs(got_weights[index] - want_weights[index]))
	}
	return mismatches, max_err
}

@(test)
test_qwen4_router_cpu_odd_shapes_and_invalid :: proc(t: ^testing.T) {
	cases := []struct {
		tokens: int,
		dim: int,
		experts: int,
		top_k: int,
	}{
		{3, 13, 5, 3},
		{2, 16, 4, 4},
		{5, 7, 1, 1},
		{4, 9, 7, 2},
		{2, 2048, 256, 8},
		{1, 2601, 27, 8},
	}

	pool: tensor.Thread_Pool
	testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)

	for c in cases {
		gate_storage := make([]f32, 1 + c.experts * c.dim)
		x_storage := make([]f32, 1 + c.tokens * c.dim)
		gate_w := gate_storage[1:]
		x_batch := x_storage[1:]
		qwen4_router_cpu_test_fill(gate_w, 3)
		qwen4_router_cpu_test_fill(x_batch, 4)
		want_ids, want_weights := qwen4_router_cpu_test_reference(gate_w, x_batch, c.tokens, c.dim, c.experts, c.top_k)

		logits := make([]f32, c.tokens * c.experts)
		pooled_ids := make([]i32, c.tokens * c.top_k)
		pooled_weights := make([]f32, c.tokens * c.top_k)
		ok := qwen4_router_cpu_route_batch(
			gate_w, x_batch, c.tokens, c.dim, c.experts, c.top_k,
			pooled_ids, pooled_weights, logits, &pool,
		)
		testing.expectf(t, ok, "tokens=%d dim=%d experts=%d: pooled route failed", c.tokens, c.dim, c.experts)
		mismatches, max_err := qwen4_router_cpu_test_compare(pooled_ids, pooled_weights, want_ids, want_weights)
		testing.expectf(t, mismatches == 0, "tokens=%d dim=%d experts=%d: %d index mismatches", c.tokens, c.dim, c.experts, mismatches)
		testing.expectf(t, max_err <= 1e-6, "tokens=%d dim=%d experts=%d: max_abs_err %v exceeds 1e-6", c.tokens, c.dim, c.experts, max_err)

		// The inline (nil pool) path runs the same kernels and must agree bit
		// for bit: no output element's arithmetic depends on the chunking.
		inline_ids := make([]i32, c.tokens * c.top_k)
		inline_weights := make([]f32, c.tokens * c.top_k)
		ok = qwen4_router_cpu_route_batch(
			gate_w, x_batch, c.tokens, c.dim, c.experts, c.top_k,
			inline_ids, inline_weights, logits, nil,
		)
		testing.expectf(t, ok, "tokens=%d dim=%d experts=%d: inline route failed", c.tokens, c.dim, c.experts)
		for index in 0..<len(want_ids) {
			if !testing.expect_value(t, inline_ids[index], pooled_ids[index]) {
				break
			}
			if !testing.expect_value(t, inline_weights[index], pooled_weights[index]) {
				break
			}
		}
		delete(inline_ids)
		delete(inline_weights)
		delete(pooled_ids)
		delete(pooled_weights)
		delete(logits)
		delete(want_ids)
		delete(want_weights)
		delete(gate_storage)
		delete(x_storage)
	}

	// Invalid geometry and short buffers are rejected, never written through.
	gate_w := make([]f32, 5 * 13)
	defer delete(gate_w)
	x_batch := make([]f32, 3 * 13)
	defer delete(x_batch)
	logits := make([]f32, 3 * 5)
	defer delete(logits)
	ids := make([]i32, 3 * 3)
	defer delete(ids)
	weights := make([]f32, 3 * 3)
	defer delete(weights)
	testing.expect_value(t, qwen4_router_cpu_route_batch(gate_w, x_batch, 3, 13, 5, 6, ids, weights, logits, &pool), false)
	testing.expect_value(t, qwen4_router_cpu_route_batch(gate_w, x_batch, 3, 0, 5, 3, ids, weights, logits, &pool), false)
	testing.expect_value(t, qwen4_router_cpu_route_batch(gate_w, x_batch, -1, 13, 5, 3, ids, weights, logits, &pool), false)
	testing.expect_value(t, qwen4_router_cpu_route_batch(gate_w[:len(gate_w) - 1], x_batch, 3, 13, 5, 3, ids, weights, logits, &pool), false)
	testing.expect_value(t, qwen4_router_cpu_route_batch(gate_w, x_batch[:len(x_batch) - 1], 3, 13, 5, 3, ids, weights, logits, &pool), false)
	testing.expect_value(t, qwen4_router_cpu_route_batch(gate_w, x_batch, 3, 13, 5, 3, ids, weights[:len(weights) - 1], logits, &pool), false)
	testing.expect_value(t, qwen4_router_cpu_route_batch(gate_w, x_batch, 3, 13, 5, 3, ids, weights, logits[:len(logits) - 1], &pool), false)
	testing.expect_value(t, qwen4_router_cpu_route_batch(gate_w, x_batch, 0, 13, 5, 3, ids, weights, logits, &pool), true)

	// The selected-expert scratch of the routing pass is a stack buffer, so a
	// top-k past it is rejected instead of silently truncated, while the widest
	// supported top-k still routes. An expert count that is not a multiple of the
	// four-row tile also drives the shared F32 kernel on the last tile.
	wide_experts := QWEN4_ROUTER_CPU_MAX_TOP_K + 1
	wide_gate := make([]f32, wide_experts * 13)
	defer delete(wide_gate)
	wide_x := make([]f32, 13)
	defer delete(wide_x)
	wide_logits := make([]f32, wide_experts)
	defer delete(wide_logits)
	wide_ids := make([]i32, wide_experts)
	defer delete(wide_ids)
	wide_weights := make([]f32, wide_experts)
	defer delete(wide_weights)
	testing.expect_value(
		t,
		qwen4_router_cpu_route_batch(
			wide_gate,
			wide_x,
			1,
			13,
			wide_experts,
			wide_experts,
			wide_ids,
			wide_weights,
			wide_logits,
			&pool,
		),
		false,
	)
	testing.expect_value(
		t,
		qwen4_router_cpu_route_batch(
			wide_gate,
			wide_x,
			1,
			13,
			wide_experts,
			QWEN4_ROUTER_CPU_MAX_TOP_K,
			wide_ids[:QWEN4_ROUTER_CPU_MAX_TOP_K],
			wide_weights[:QWEN4_ROUTER_CPU_MAX_TOP_K],
			wide_logits,
			&pool,
		),
		true,
	)
}
