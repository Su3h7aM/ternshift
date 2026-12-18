package model

import "core:testing"

@(test)
multimodal_coordinates_and_slices :: proc(t: ^testing.T) {
	tokens := []u32{1, 2, 2, 2, 2, 2, 2, 3, 2, 2, 4}
	coords: [11][4]int
	next, ok := build_mrope_positions(coords[:], tokens, {{1, 2, 3}, {8, 2, 1}}, 10)
	testing.expect(t, ok)
	testing.expect_value(t, next, 18)
	expected := [11][4]int{
		{10, 10, 10, 10}, {11, 11, 11, 0}, {11, 11, 12, 0}, {11, 11, 13, 0},
		{11, 12, 11, 0}, {11, 12, 12, 0}, {11, 12, 13, 0}, {14, 14, 14, 14},
		{15, 15, 15, 0}, {15, 16, 15, 0}, {17, 17, 17, 17},
	}
	testing.expect_value(t, coords, expected)
	rows: [16]f32
	for &value, index in rows {
		value = f32(index)
	}
	input := Multimodal_Input{tokens, {{1, 6, rows[:12], nil, 0}, {8, 2, rows[12:], nil, 0}}, coords[:], next}
	chunk, sliced := slice_multimodal_input(input, 4, 5)
	defer delete(chunk.embed_spans)
	testing.expect(t, sliced)
	testing.expect_value(t, chunk.next_rope_pos, 15)
	testing.expect_value(t, len(chunk.embed_spans), 2)
	testing.expect_value(t, chunk.positions[0], expected[4])
	testing.expect_value(t, chunk.embed_spans[0].count, 3)
	testing.expect_value(t, chunk.embed_spans[1].count, 1)
	for index in 0 ..< 5 {
		row, found := resolve_embed_row(chunk.embed_spans, index, 2)
		testing.expect_value(t, found, index != 3)
		if found {
			testing.expect_value(t, &row[0], &rows[index == 4 ? 12 : 6+2*index])
		}
	}
	_, overlap := build_mrope_positions(coords[:], tokens, {{1, 2, 3}, {4, 1, 1}}, 0)
	testing.expect(t, !overlap)
	_, outside := slice_multimodal_input(input, 10, 2)
	testing.expect(t, !outside)
}

@(test)
multimodal_failure_resets_partial_state :: proc(t: ^testing.T) {
	coords := [][4]int{{4, 4, 4, 4}, {5, 5, 6, 0}, {7, 7, 7, 7}}
	tokens := []u32{1, 2, 3}

	// Execution started and failed even before state.pos advanced: GDN/Vulkan
	// may already have mutated recurrent state, so the whole state is reset.
	state: Qwen4_State
	state.pos = 4
	state.rope_pos_delta = 3
	state.rope_pool = {4, {1, 2, 3, 0}, true}
	state.multimodal = {tokens = tokens, positions = coords, next_rope_pos = 8}
	state.multimodal_start = 4
	qwen4_end_multimodal(&state, false)
	testing.expect_value(t, state.pos, 0)
	testing.expect_value(t, state.rope_pos_delta, 0)
	testing.expect(t, !state.rope_pool.valid)
	testing.expect_value(t, len(state.multimodal.tokens), 0)
	testing.expect_value(t, state.multimodal_start, 0)

	// A chunk was committed before the failure: also resets cleanly.
	state.pos = 6
	state.rope_pos_delta = 3
	state.rope_pool = {4, {1, 2, 3, 0}, true}
	state.multimodal = {tokens = tokens, positions = coords, next_rope_pos = 8}
	state.multimodal_start = 4
	qwen4_end_multimodal(&state, false)
	testing.expect_value(t, state.pos, 0)
	testing.expect_value(t, state.rope_pos_delta, 0)
	testing.expect(t, !state.rope_pool.valid)
	testing.expect_value(t, len(state.multimodal.tokens), 0)
	testing.expect_value(t, state.multimodal_start, 0)
}

@(test)
multimodal_mtp_alignment_gate :: proc(t: ^testing.T) {
	state: Qwen4_State
	mtp: Qwen4_Mtp_Vk_State
	testing.expect(t, qwen4_vk_hybrid_mtp_aligned(&mtp, &state))
	testing.expect(t, !qwen4_vk_hybrid_mtp_aligned(nil, &state))
	state.rope_pos_delta = -2
	testing.expect(t, !qwen4_vk_hybrid_mtp_aligned(&mtp, &state), "image rotary offset")
	state.rope_pos_delta = 0
	mtp.prefill_skipped = true
	testing.expect(t, !qwen4_vk_hybrid_mtp_aligned(&mtp, &state), "skipped MTP prefill")
	mtp.prefill_skipped = false
	state.multimodal.tokens = []u32{1}
	testing.expect(t, !qwen4_vk_hybrid_mtp_aligned(&mtp, &state), "image rows in flight")
}
