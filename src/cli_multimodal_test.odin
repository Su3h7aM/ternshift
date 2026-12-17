package main

import "core:net"
import "core:slice"
import "core:strings"
import "core:sync"
import "core:testing"
import "core:thread"
import http "./http"
import client "./http/client"
import mmproj "./mmproj"

@(test)
image_options_preserve_order :: proc(t: ^testing.T) {
	run := run_options([]string{"model.gguf", "--image", "first.png", "--mmproj=vision.gguf", "--image=second.jpg"})
	defer options_destroy(&run)
	testing.expect(t, slice.equal(run.images[:], []string{"first.png", "second.jpg"}))
	testing.expect(t, "image" not_in run.named)
	testing.expect_value(t, session_options(&run).mmproj_path, "vision.gguf")
	serve := serve_options([]string{"model.gguf", "--mmproj", "vision.gguf"})
	defer options_destroy(&serve)
	testing.expect_value(t, session_options(&serve).mmproj_path, "vision.gguf")
}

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

@(test)
serve_rejects_images_without_projector :: proc(t: ^testing.T) {
	Fixture :: struct {
		state: Serve_State,
		ready: sync.Sema,
		endpoint: net.Endpoint,
	}
	session := Session{arch = .Qwen4}
	fixture: Fixture
	fixture.state.session = &session
	fixture.state.config.template = .Qwen4
	server := thread.create_and_start_with_poly_data(&fixture, proc(fixture: ^Fixture) {
		state := &fixture.state
		opts := http.Default_Server_Opts
		opts.thread_count = 1
		if err := http.listen(&state.server, {address = net.IP4_Loopback, port = 0}, opts); err != nil {
			sync.sema_post(&fixture.ready)
			return
		}
		fixture.endpoint, _ = net.bound_endpoint(state.server.tcp_socket)
		sync.sema_post(&fixture.ready)
		_ = http.serve(&state.server, {user_data = state, handle = serve_handle})
	})
	if !testing.expect(t, server != nil) {
		return
	}
	defer thread.destroy(server)
	defer thread.join(server)
	sync.sema_wait(&fixture.ready)
	defer http.server_shutdown(&fixture.state.server)
	if !testing.expect(t, fixture.endpoint.port != 0) {
		return
	}
	body := `{"stream":true,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,QQ=="}}]}]}`
	Result :: struct {
		status: int,
		body: [dynamic]u8,
	}
	result: Result
	defer delete(result.body)
	err := client.request(fixture.endpoint, "POST", "/v1/chat/completions", nil, transmute([]u8)body, {
		user_data = &result,
		head = proc(data: rawptr, status: int, _: []client.Header) -> bool {
			(^Result)(data).status = status
			return true
		},
		body = proc(data: rawptr, chunk: []u8) -> bool {
			append(&(^Result)(data).body, ..chunk)
			return true
		},
	})
	testing.expect_value(t, err, client.Error.None)
	testing.expect_value(t, result.status, 400)
	testing.expect(t, strings.contains(string(result.body[:]), "image input requires --mmproj with a vision-capable model"))
}

@(test)
serve_timings_report_vision_breakdown :: proc(t: ^testing.T) {
	text_builder := strings.builder_make()
	defer strings.builder_destroy(&text_builder)
	serve_write_usage(&text_builder, {
		prompt_tokens     = 10,
		completion_tokens = 5,
		prompt_seconds    = 0.1,
		decode_seconds    = 0.2,
	})
	text_json := strings.to_string(text_builder)
	testing.expect(t, !strings.contains(text_json, "image_encode_ms"))

	vision_builder := strings.builder_make()
	defer strings.builder_destroy(&vision_builder)
	serve_write_usage(&vision_builder, {
		prompt_tokens        = 74,
		completion_tokens    = 5,
		prompt_seconds       = 0.1,
		decode_seconds       = 0.2,
		image_count          = 1,
		image_decode_seconds = 0.012,
		image_encode_seconds = 0.345,
	})
	vision_json := strings.to_string(vision_builder)
	testing.expect(t, strings.contains(vision_json, `"image_n":1`))
	testing.expect(t, strings.contains(vision_json, `"image_decode_ms":12.000`))
	testing.expect(t, strings.contains(vision_json, `"image_encode_ms":345.000`))
}
