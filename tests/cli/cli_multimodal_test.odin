package main

import "core:slice"
import "core:strings"
import "core:testing"
import mmproj "./mmproj"

@(test)
inkling2_image_prompt_physical_positions :: proc(t: ^testing.T) {
	images := []mmproj.Encoded_Image{{n_tokens = 3, n_embd = 1, embeddings = []f32{1, 2, 3}}}
	input, failure := expand_image_prompt([]i32{1, 9, 2}, 9, images, 0, .Inkling2)
	defer multimodal_input_destroy(&input)
	testing.expect_value(t, failure, "")
	testing.expect(t, slice.equal(input.tokens, []u32{1, 9, 9, 9, 2}))
	testing.expect(t, input.positions == nil && input.next_rope_pos == 0)
	if testing.expect_value(t, len(input.embed_spans), 1) {
		testing.expect_value(t, input.embed_spans[0].start, 1)
		testing.expect_value(t, input.embed_spans[0].count, 3)
	}
	text := chat_format_template_prompt(.Inkling2, "describe", images = []string{"photo.png"})
	defer delete(text)
	testing.expect(t, strings.has_suffix(text, "<|message_user|><|content_image|><|unused_200054|><|end_message|>"+
		"<|message_user|><|content_text|>describe<|end_message|>"))
}

@(test)
image_prompt_expands_rows_and_rotary_positions :: proc(t: ^testing.T) {
	images := []mmproj.Encoded_Image {
		{grid_h = 2, grid_w = 2, n_tokens = 4, n_embd = 1, embeddings = []f32{1, 2, 3, 4}},
		{grid_h = 1, grid_w = 2, n_tokens = 2, n_embd = 1, embeddings = []f32{5, 6}},
	}
	tokens := []i32{1, 9, 2, 9, 3}
	input, failure := expand_image_prompt(tokens, 9, images, 5)
	defer multimodal_input_destroy(&input)
	if !testing.expect_value(t, failure, "") {
		return
	}
	testing.expect(t, slice.equal(input.tokens, []u32{1, 9, 9, 9, 9, 2, 9, 9, 3}))
	if testing.expect_value(t, len(input.embed_spans), 2) {
		for span, index in input.embed_spans {
			testing.expect_value(t, span.start, index == 0 ? 1 : 6)
			testing.expect_value(t, span.count, images[index].n_tokens)
			testing.expect(t, raw_data(span.rows) == raw_data(images[index].embeddings))
		}
	}
	testing.expect(t, slice.equal(input.positions, [][4]int{
		{5,5,5,5}, {6,6,6,0}, {6,6,7,0}, {6,7,6,0}, {6,7,7,0},
		{8,8,8,8}, {9,9,9,0}, {9,9,10,0}, {11,11,11,11},
	}))
	testing.expect_value(t, input.next_rope_pos, 12)
	_, missing := expand_image_prompt(tokens, 9, images[:1], 0)
	_, extra := expand_image_prompt(tokens[:2], 9, images, 0)
	testing.expect(t, missing != "" && extra != "")
}
