package model

import "core:fmt"
import "core:math"
import "core:testing"
import "../gguf"
import "../mmproj"
import "../modeldir"
import "../vk"

// VK_SUBMIT_BUDGET_MS is the per-submission fence latency ceiling (RX 580
// scale) used by the submit-guard test to keep every command buffer well below
// GPU ring timeouts.
VK_SUBMIT_BUDGET_MS :: 50.0

@(test)
vk_submit_slice_layers_bounds :: proc(t: ^testing.T) {
	testing.expect_value(t, vk.cmd_slice_layers(17, 3, 14), 3)
	testing.expect_value(t, vk.cmd_slice_layers(17, 4, 14), 4)
	testing.expect_value(t, vk.cmd_slice_layers(24, 8, 16), vk.MAX_LAYERS_PER_SUBMIT)
	testing.expect_value(t, vk.cmd_slice_layers(8, 4, 16), 4)
	testing.expect_value(t, vk.cmd_slice_layers(64, 4, 8), 8)

	cmd: vk.Command
	for _ in 0 ..< vk.MAX_LAYERS_PER_SUBMIT {
		vk.cmd_record_layer(&cmd, label = "unit")
	}
	testing.expect_value(t, cmd.layer_count, vk.MAX_LAYERS_PER_SUBMIT)
}

@(private = "file")
expect_submit_budget :: proc(t: ^testing.T, ctx: ^vk.Compute_Context, path_name: string) {
	max_ms := f64(ctx.submit_guard.max_ns) / 1e6
	fmt.printfln(
		"submit guard [%s]: %d submits, max %.3f ms (label %q, budget %.1f ms)",
		path_name, ctx.submit_guard.submits, max_ms, ctx.submit_guard.max_label, VK_SUBMIT_BUDGET_MS,
	)
	testing.expect(t, ctx.submit_guard.submits > 0, fmt.tprintf("%s recorded no submits", path_name))
	testing.expectf(
		t, max_ms <= VK_SUBMIT_BUDGET_MS,
		"%s max submit %.3f ms (%q) exceeded %.1f ms budget",
		path_name, max_ms, ctx.submit_guard.max_label, VK_SUBMIT_BUDGET_MS,
	)
}

@(test)
test_vk_submit_guard_lfm3_audio_paths :: proc(t: ^testing.T) {
	if !#config(TERNSHIFT_MODEL_TESTS, false) {
		return
	}
	model_path := modeldir.lfm3_audio_path()
	mmproj_path := modeldir.lfm3_audio_mmproj_path()
	if model_path == "" || mmproj_path == "" {
		fmt.println("skipping test_vk_submit_guard_lfm3_audio_paths: LFM3-Audio paths not configured")
		return
	}
	raw_llm, gerr := gguf.open(model_path)
	if !testing.expectf(t, gerr == .None, "gguf.open: %v", gerr) {
		return
	}
	defer gguf.close(raw_llm)
	weights, werr := lfm3_weights_load(raw_llm)
	if !testing.expectf(t, werr == .None, "lfm3_weights_load: %v", werr) {
		return
	}
	defer lfm3_weights_destroy(&weights)

	ex: LFM3_Vk_Executor
	options := LFM3_Vk_Options{max_seq = 1024, max_batch = 256, score_batch = 64}
	if !testing.expect_value(t, lfm3_vk_init(&ex, &weights, options), LFM3_Vk_Error.None) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	proj, perr := mmproj.open(mmproj_path)
	if !testing.expect_value(t, perr, mmproj.Error.None) {
		return
	}
	defer mmproj.close(&proj)

	depth, derr := mmproj.lfm3a_depth_load(&proj)
	if !testing.expect_value(t, derr, mmproj.Error.None) {
		return
	}
	defer mmproj.lfm3a_depth_destroy(&depth)

	if !testing.expect_value(t, lfm3a_vk_init_audio(&ex, &proj), LFM3_Vk_Error.None) {
		return
	}
	speech: LFM3A_Vk_Engine
	if !testing.expect_value(t, lfm3a_vk_init(&speech, &ex.ctx, &proj, &depth), vk.Vk_Error.None) {
		return
	}
	defer lfm3a_vk_destroy(&speech)

	if !testing.expect_value(t, vk.submit_guard_begin(&ex.ctx), vk.Vk_Error.None) {
		return
	}
	defer vk.submit_guard_end(&ex.ctx)

	// 1. LLM prefill (128 tokens)
	prompt := make([]u32, 128, context.temp_allocator)
	for &tok, i in prompt {
		tok = u32((i % 100) + 1)
	}
	vk.submit_guard_reset(&ex.ctx)
	_, prefill_err := lfm3_vk_forward_multimodal(&ex, {tokens = prompt}, 0, true)
	if !testing.expect_value(t, prefill_err, LFM3_Vk_Error.None) {
		return
	}
	expect_submit_budget(t, &ex.ctx, "llm_prefill_128")

	// 2. LLM single-token decode
	vk.submit_guard_reset(&ex.ctx)
	_, decode_err := lfm3_vk_forward_multimodal(&ex, {tokens = []u32{42}}, 128, true)
	if !testing.expect_value(t, decode_err, LFM3_Vk_Error.None) {
		return
	}
	expect_submit_budget(t, &ex.ctx, "llm_decode_1")

	// 3. Audio encoder (1500 frames)
	frames := 1500
	mel := make([]f32, frames * mmproj.MEL_BINS)
	defer delete(mel)
	for &v, i in mel {
		v = math.sin(f32(i) * 0.01)
	}
	vk.submit_guard_reset(&ex.ctx)
	_, enc_err := lfm3a_vk_encode_mel_device(&ex, mel, frames)
	if !testing.expect_value(t, enc_err, LFM3_Vk_Error.None) {
		return
	}
	expect_submit_budget(t, &ex.ctx, "audio_encoder_1500")

	// 4. Depthformer (12 codebook rows)
	hidden := make([]f32, depth.n_llm)
	defer delete(hidden)
	for &v, i in hidden {
		v = math.sin(f32(i) * 0.37)
	}
	codes := [mmproj.LFM3A_DEPTH_CODEBOOKS]i32{11, -1, 300, -1, -1, 77, -1, -1, -1, 1000, -1, 5}
	logits := make([]f32, depth.n_cb * depth.n_vocab)
	defer delete(logits)
	vk.submit_guard_reset(&ex.ctx)
	if !testing.expect_value(t, lfm3a_vk_depth_logits(&speech, hidden, codes[:], logits), vk.Vk_Error.None) {
		return
	}
	expect_submit_budget(t, &ex.ctx, "depthformer")

	// 5. Codec chunk (5 frames, sliced)
	codec_codes := make([]i32, 5 * mmproj.LFM3A_CODEC_CODEBOOKS)
	defer delete(codec_codes)
	for &c, i in codec_codes {
		c = i32((i * 7 + 3) % mmproj.FSQ_N_CODES)
	}
	polar := make([]f32, 5 * mmproj.LFM3A_CODEC_FRAME_STACK * 2 * mmproj.ISTFT_BINS)
	defer delete(polar)
	vk.submit_guard_reset(&ex.ctx)
	if !testing.expect_value(t, lfm3a_vk_codec_reset(&speech), vk.Vk_Error.None) {
		return
	}
	if !testing.expect_value(t, lfm3a_vk_codec_chunk(&speech, codec_codes, polar), vk.Vk_Error.None) {
		return
	}
	expect_submit_budget(t, &ex.ctx, "codec_chunk_5")
}

@(test)
test_vk_submit_guard_d1_and_vit_paths :: proc(t: ^testing.T) {
	if !#config(TERNSHIFT_MODEL_TESTS, false) {
		return
	}
	d1_path := modeldir.d1_path()
	mmproj_path := modeldir.d1_mmproj_path()
	if d1_path == "" || mmproj_path == "" {
		fmt.println("skipping test_vk_submit_guard_d1_and_vit_paths: d1 paths not configured")
		return
	}
	raw_d1, gerr := gguf.open(d1_path)
	if !testing.expectf(t, gerr == .None, "gguf.open d1: %v", gerr) {
		return
	}
	defer gguf.close(raw_d1)
	weights, werr := lfm3_weights_load(raw_d1)
	if !testing.expectf(t, werr == .None, "lfm3_weights_load: %v", werr) {
		return
	}
	defer lfm3_weights_destroy(&weights)
	weights.cfg.causal = false

	ex: LFM3_Vk_Executor
	options := LFM3_Vk_Options{max_seq = 1024, max_batch = 512, score_batch = 64}
	if !testing.expect_value(t, lfm3_vk_init(&ex, &weights, options), LFM3_Vk_Error.None) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	proj, perr := mmproj.open(mmproj_path)
	if !testing.expect_value(t, perr, mmproj.Error.None) {
		return
	}
	defer mmproj.close(&proj)

	vision: Vision_Vk
	if !testing.expect_value(t, vision_vk_init(&vision, &ex.ctx, &proj), LFM3_Vk_Error.None) {
		return
	}
	defer vision_vk_destroy(&vision)

	if !testing.expect_value(t, vk.submit_guard_begin(&ex.ctx), vk.Vk_Error.None) {
		return
	}
	defer vk.submit_guard_end(&ex.ctx)

	// 1. d1 decision pass (64 tokens)
	tokens := make([]i32, 64, context.temp_allocator)
	scopes := make([]i32, 64, context.temp_allocator)
	for i in 0 ..< 64 {
		tokens[i] = i32((i % 100) + 1)
		scopes[i] = i32(i / 16)
	}
	positions := []i32{15, 31, 47, 63}
	vk.submit_guard_reset(&ex.ctx)
	rows, derr := lfm3_vk_decision_forward(&ex, tokens, scopes, positions)
	if !testing.expect_value(t, derr, LFM3_Vk_Error.None) {
		return
	}
	delete(rows)
	expect_submit_budget(t, &ex.ctx, "d1_decision_64")

	// 2. ViT encode (sliced, single final fence wait)
	img := mmproj.Image_RGB{
		width  = 224,
		height = 224,
		pixels = make([]u8, 224 * 224 * 3),
	}
	defer delete(img.pixels)
	vk.submit_guard_reset(&ex.ctx)
	out, v_err := vision_vk_encode(&vision, &proj, img)
	if testing.expect_value(t, v_err, LFM3_Vk_Error.None) {
		vision_vk_output_destroy(&vision, &out)
		expect_submit_budget(t, &ex.ctx, "vit_encode_224")
	}
}
