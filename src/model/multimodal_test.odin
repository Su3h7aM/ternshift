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
		{10, 10, 10, 0}, {11, 11, 11, 0}, {11, 11, 12, 0}, {11, 11, 13, 0},
		{11, 12, 11, 0}, {11, 12, 12, 0}, {11, 12, 13, 0}, {14, 14, 14, 0},
		{15, 15, 15, 0}, {15, 16, 15, 0}, {17, 17, 17, 0},
	}
	testing.expect_value(t, coords, expected)
	rows: [16]f32
	for &value, index in rows {
		value = f32(index)
	}
	input := Multimodal_Input{tokens, {{1, 6, rows[:12]}, {8, 2, rows[12:]}}, coords[:], next}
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
