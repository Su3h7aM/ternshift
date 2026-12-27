package model

import "core:math"
import "core:testing"
import cpu "../cpu"

// These tests pin the observable behavior of qwen4_forward_tokens on the tiny
// synthetic model: a prompt fed as a batch, in split chunks or one token at a
// time must leave identical recurrent, attention and PLE state and produce
// identical logits. Any layer-major batching of CPU prefill must keep them green.

@(private = "file")
Prefill_Fixture :: struct {
	model:   Tiny_Qwen4,
	state:   Qwen4_State,
	scratch: cpu.Scratch,
}

@(test)
qwen4_multimodal_prefill :: proc(t: ^testing.T) {
	batch, single: Prefill_Fixture
	batch.state = prefill_fixture_init(&batch.model, &batch.scratch) or_else {}
	defer prefill_fixture_destroy(&batch.model, &batch.state, &batch.scratch)
	single.state = prefill_fixture_init(&single.model, &single.scratch) or_else {}
	defer prefill_fixture_destroy(&single.model, &single.state, &single.scratch)
	tokens := []u32{1, 2, 2, 2, 2, 2, 2, 3, 4}
	rows: [6*TINY_W]f32
	for &value, index in rows {
		value = f32(index%13-6)*0.05
	}
	coords: [9][4]int
	next, valid := build_mrope_positions(coords[:], tokens, {{1, 2, 3}}, 0)
	testing.expect(t, valid)
	input := Multimodal_Input{tokens, {{1, 6, rows[:], nil, 0}}, coords[:], next}
	logits, ok := qwen4_forward_multimodal(&batch.model.weights, &batch.state, &batch.scratch, nil, input)
	testing.expect(t, ok)
	for index in 0 ..< 7 {
		chunk, sliced := slice_multimodal_input(input, index, 1)
		defer delete(chunk.embed_spans)
		testing.expect(t, sliced)
		_, step_ok := qwen4_forward_multimodal(&single.model.weights, &single.state, &single.scratch, nil, chunk, false)
		testing.expect(t, step_ok)
		if index == 4 {
			expect_slice_equal(t, "injected row", single.state.scratch.embd, rows[3*TINY_W:][:TINY_W])
		}
	}
	testing.expect_value(t, single.state.rope_pos_delta, -3)
	testing.expect_value(t, single.state.rope_pool.coords, coords[4])
	testing.expect_value(t, single.state.pos, 7)
	executor := Qwen4_Vk_Hybrid_Executor{weights = &single.model.weights}
	snapshot: Qwen4_Vk_Hybrid_Snapshot
	testing.expect_value(t, qwen4_vk_hybrid_snapshot_init(&snapshot, &executor, &single.state), .None)
	defer qwen4_vk_hybrid_snapshot_destroy(&snapshot)
	testing.expect_value(t, qwen4_vk_hybrid_snapshot_save(&executor, &single.state, &snapshot), .None)
	single.state.rope_pos_delta = 0
	single.state.rope_pool = {}
	testing.expect_value(t, qwen4_vk_hybrid_snapshot_restore(&executor, &single.state, &snapshot), .None)
	testing.expect_value(t, single.state.rope_pos_delta, -3)
	testing.expect_value(t, qwen4_rope_coords(&single.state, 4), coords[4])
	for index in 7 ..< len(tokens) {
		result, decoded := qwen4_forward_token(&single.model.weights, &single.state, &single.scratch, nil, i32(tokens[index]), index)
		testing.expect(t, decoded)
		if index+1 == len(tokens) {
			expect_slice_equal(t, "multimodal logits", result, logits)
		}
	}
	expect_state_equal(t, &batch.state, &single.state)
	qwen4_state_reset(&single.state)
	testing.expect_value(t, single.state.rope_pos_delta, 0)
	testing.expect(t, !single.state.rope_pool.valid)
}

@(private = "file")
prefill_fixture_init :: proc(model: ^Tiny_Qwen4, scratch: ^cpu.Scratch) -> (state: Qwen4_State, ok: bool) {
	if !tiny_init(model) {
		return {}, false
	}
	err: Qwen4_Error
	state, err = qwen4_state_init(&model.weights, TINY_SEQ)
	if err != .None {
		tiny_destroy(model)
		return {}, false
	}
	if cpu.scratch_init(scratch, TINY_HIDDEN) != nil {
		qwen4_state_destroy(&state)
		tiny_destroy(model)
		return {}, false
	}
	return state, true
}

@(private = "file")
prefill_fixture_destroy :: proc(model: ^Tiny_Qwen4, state: ^Qwen4_State, scratch: ^cpu.Scratch) {
	cpu.scratch_destroy(scratch)
	qwen4_state_destroy(state)
	tiny_destroy(model)
}

@(private = "file")
expect_slice_equal :: proc(t: ^testing.T, what: string, a, b: []$T, loc := #caller_location) {
	if !testing.expectf(t, len(a) == len(b), "%s: length %d vs %d", what, len(a), len(b), loc = loc) {
		return
	}
	for value, index in a {
		if value != b[index] {
			testing.expectf(t, false, "%s differs at %d: %v vs %v", what, index, value, b[index], loc = loc)
			return
		}
	}
}

// expect_state_equal compares every piece of per-sequence state the forward
// owns: position, residual, recurrent matrices and conv columns, attention and
// indexer caches, PLE history and convolution history.
@(private = "file")
expect_state_equal :: proc(t: ^testing.T, a, b: ^Qwen4_State, loc := #caller_location) {
	testing.expect_value(t, a.pos, b.pos, loc = loc)
	testing.expect_value(t, a.ple.history, b.ple.history, loc = loc)
	expect_slice_equal(t, "res_hc", a.res_hc, b.res_hc, loc)
	expect_slice_equal(t, "ple conv_hist", a.ple.conv_hist, b.ple.conv_hist, loc)
	for layer in 0 ..< len(a.recurrent) {
		expect_slice_equal(t, "recurrent conv", a.recurrent[layer].conv, b.recurrent[layer].conv, loc)
		expect_slice_equal(t, "recurrent state", a.recurrent[layer].state, b.recurrent[layer].state, loc)
		expect_slice_equal(t, "attention k", a.attention[layer].k, b.attention[layer].k, loc)
		expect_slice_equal(t, "attention v", a.attention[layer].v, b.attention[layer].v, loc)
		expect_slice_equal(t, "indexer raw", a.attention[layer].idx_raw, b.attention[layer].idx_raw, loc)
		expect_slice_equal(t, "indexer pooled", a.attention[layer].idx_pooled, b.attention[layer].idx_pooled, loc)
	}
}

@(test)
test_qwen4_cpu_prefill_attention_excludes_invalid_scores :: proc(t: ^testing.T) {
	cells :: QWEN4_ATTENTION_SIMD_MIN_ROWS+3
	kpool :: 2
	heads :: 4
	kv_heads :: 2
	head_dim :: 3
	kv_width :: kv_heads*head_dim
	invalid_scores := [?]f32{math.nan_f32(), -math.INF_F32}
	for invalid, trial in invalid_scores {
		pool_scores: [cells/kpool]f32
		pool_scores[1] = invalid
		pool_scores[len(pool_scores)-1] = invalid_scores[1-trial]
		mask_storage: [cells]bool
		mask := qwen4_cpu_prefill_attention_mask(mask_storage[:], pool_scores[:], kpool)
		if !testing.expect_value(t, len(mask), cells) {
			return
		}

		keys, values: [cells*kv_width]f32
		for visible, cell in mask {
			excluded := cell/kpool == 1 || cell/kpool == len(pool_scores)-1
			testing.expect_value(t, visible, !excluded)
			for offset in 0 ..< kv_width {
				index := cell*kv_width+offset
				keys[index] = math.nan_f32() if excluded else f32(index%19-9)/7
				values[index] = math.nan_f32() if excluded else f32(index%23-11)/5
			}
		}
		query: [heads*head_dim]f32
		for &value, index in query {
			value = f32(index-5)/3
		}
		packed: [cells/4*kv_width]Qwen4_Attention_Key_Lanes
		qwen4_attention_pack_keys(packed[:], keys[:], kv_heads, head_dim)
		scores, reference_scores: [cells]f32
		got, reference: [heads*head_dim]f32
		qwen4_attention_cells(
			got[:], query[:], scores[:], keys[:], values[:], mask, cells, heads, kv_heads, head_dim, packed[:],
		)
		qwen4_attention_cells(
			reference[:], query[:], reference_scores[:], keys[:], values[:], mask, cells, heads, kv_heads, head_dim,
		)
		expect_slice_equal(t, "attention output", got[:], reference[:])
		expect_slice_equal(t, "attention score scratch", scores[:], reference_scores[:])
	}
}
