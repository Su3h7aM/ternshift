package model

import "core:fmt"
import "core:testing"
import "../gguf"
import "../mmproj"
import "../modeldir"
import "../tensor"
import "../vk"

@(private = "file")
expect_gguf_dtype :: proc(
	t: ^testing.T,
	file: ^gguf.File,
	name: string,
	cpu_dtype: tensor.DType,
	vk_dtype: tensor.DType,
) {
	info, found := gguf.find_tensor(file, name)
	if !testing.expectf(t, found, "GGUF tensor %q missing", name) {
		return
	}
	want, want_ok := dtype_from_ggml(info.type)
	if !testing.expectf(t, want_ok, "%s unsupported GGML type %v", name, info.type) {
		return
	}
	testing.expectf(t, cpu_dtype == want, "%s CPU dtype %v != GGUF %v", name, cpu_dtype, want)
	testing.expectf(t, vk_dtype == want, "%s VK dtype %v != GGUF %v", name, vk_dtype, want)
}

@(test)
test_weights_keep_gguf_dtype_lfm3_audio :: proc(t: ^testing.T) {
	if !#config(TERNSHIFT_MODEL_TESTS, false) {
		return
	}
	model_path := modeldir.lfm3_audio_path()
	mmproj_path := modeldir.lfm3_audio_mmproj_path()
	if model_path == "" || mmproj_path == "" {
		fmt.println("skipping test_weights_keep_gguf_dtype_lfm3_audio: paths not configured")
		return
	}
	raw_llm, gerr := gguf.open(model_path)
	if !testing.expectf(t, gerr == .None, "gguf.open llm: %v", gerr) {
		return
	}
	defer gguf.close(raw_llm)

	weights, werr := lfm3_weights_load(raw_llm)
	if !testing.expectf(t, werr == .None, "lfm3_weights_load: %v", werr) {
		return
	}
	defer lfm3_weights_destroy(&weights)

	ex: LFM3_Vk_Executor
	options := LFM3_Vk_Options{max_seq = 512, max_batch = 128, score_batch = 32}
	if !testing.expect_value(t, lfm3_vk_init(&ex, &weights, options), LFM3_Vk_Error.None) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	// LLM backbone matrices.
	expect_gguf_dtype(t, raw_llm, "token_embd.weight", weights.token_embd.dtype, ex.token_embd.dtype)
	if len(weights.output.data) > 0 {
		out_name := "output.weight"
		if _, found := gguf.find_tensor(raw_llm, out_name); !found {
			out_name = "token_embd.weight"
		}
		expect_gguf_dtype(t, raw_llm, out_name, weights.output.dtype, ex.output.dtype)
	}
	buf: [96]u8
	for i in 0 ..< len(weights.layers) {
		wl := &weights.layers[i]
		vl := &ex.layers[i]
		if wl.kind == .ShortConv {
			expect_gguf_dtype(t, raw_llm, fmt.bprintf(buf[:], "blk.%d.shortconv.in_proj.weight", i), wl.shortconv_in_proj.dtype, vl.shortconv_in_proj.dtype)
			expect_gguf_dtype(t, raw_llm, fmt.bprintf(buf[:], "blk.%d.shortconv.out_proj.weight", i), wl.shortconv_out_proj.dtype, vl.shortconv_out_proj.dtype)
		} else {
			expect_gguf_dtype(t, raw_llm, fmt.bprintf(buf[:], "blk.%d.attn_q.weight", i), wl.attn_q.dtype, vl.attn_q.dtype)
			expect_gguf_dtype(t, raw_llm, fmt.bprintf(buf[:], "blk.%d.attn_k.weight", i), wl.attn_k.dtype, vl.attn_k.dtype)
			expect_gguf_dtype(t, raw_llm, fmt.bprintf(buf[:], "blk.%d.attn_v.weight", i), wl.attn_v.dtype, vl.attn_v.dtype)
			expect_gguf_dtype(t, raw_llm, fmt.bprintf(buf[:], "blk.%d.attn_output.weight", i), wl.attn_output.dtype, vl.attn_output.dtype)
		}
		expect_gguf_dtype(t, raw_llm, fmt.bprintf(buf[:], "blk.%d.ffn_gate.weight", i), wl.ffn_gate.dtype, vl.ffn_gate.dtype)
		expect_gguf_dtype(t, raw_llm, fmt.bprintf(buf[:], "blk.%d.ffn_up.weight", i), wl.ffn_up.dtype, vl.ffn_up.dtype)
		expect_gguf_dtype(t, raw_llm, fmt.bprintf(buf[:], "blk.%d.ffn_down.weight", i), wl.ffn_down.dtype, vl.ffn_down.dtype)
	}

	// Audio encoder, depthformer, and codec matrices.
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

	// Audio encoder.
	expect_gguf_dtype(t, proj.file, "a.pre_encode.out.weight", proj.lfm3a.pre_out.dtype, ex.audio.pre_out.dtype)
	expect_gguf_dtype(t, proj.file, "mm.a.mlp.1.weight", proj.lfm3a.mm1.dtype, ex.audio.mm1.dtype)
	expect_gguf_dtype(t, proj.file, "mm.a.mlp.3.weight", proj.lfm3a.mm3.dtype, ex.audio.mm3.dtype)
	for i in 0 ..< len(proj.lfm3a.blocks) {
		sb := &proj.lfm3a.blocks[i]
		vb := &ex.audio.blocks[i]
		if sb.is_conv {
			expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.blk.%d.conv_pw1.weight", i), sb.conv_pw1.dtype, vb.conv_pw1.dtype)
			expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.blk.%d.conv_pw2.weight", i), sb.conv_pw2.dtype, vb.conv_pw2.dtype)
		} else {
			expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.blk.%d.attn_q.weight", i), sb.attn_q.dtype, vb.attn_q.dtype)
			expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.blk.%d.attn_k.weight", i), sb.attn_k.dtype, vb.attn_k.dtype)
			expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.blk.%d.attn_v.weight", i), sb.attn_v.dtype, vb.attn_v.dtype)
			expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.blk.%d.attn_out.weight", i), sb.attn_out.dtype, vb.attn_out.dtype)
		}
		expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.blk.%d.ffn_gate.weight", i), sb.ffn_gate.dtype, vb.ffn_gate.dtype)
		expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.blk.%d.ffn_up.weight", i), sb.ffn_up.dtype, vb.ffn_up.dtype)
		expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.blk.%d.ffn_down.weight", i), sb.ffn_down.dtype, vb.ffn_down.dtype)
	}

	// Depthformer.
	expect_gguf_dtype(t, proj.file, "a.gen.code.proj_in.weight", depth.proj_in.dtype, speech.proj_in.dtype)
	expect_gguf_dtype(t, proj.file, "a.gen.code.embd.weight", depth.embd.dtype, speech.embd_table.dtype)
	for i in 0 ..< len(depth.blocks) {
		sb := &depth.blocks[i]
		vb := &speech.depth_blocks[i]
		expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.gen.code.blk.%d.attn_q.weight", i), sb.attn_q.dtype, vb.attn_q.dtype)
		expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.gen.code.blk.%d.attn_k.weight", i), sb.attn_k.dtype, vb.attn_k.dtype)
		expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.gen.code.blk.%d.attn_v.weight", i), sb.attn_v.dtype, vb.attn_v.dtype)
		expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.gen.code.blk.%d.attn_out.weight", i), sb.attn_out.dtype, vb.attn_out.dtype)
		expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.gen.code.blk.%d.attn_gate.weight", i), sb.attn_gate.dtype, vb.attn_gate.dtype)
		expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.gen.code.blk.%d.ffn_gate.weight", i), sb.ffn_gate.dtype, vb.ffn_gate.dtype)
		expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.gen.code.blk.%d.ffn_up.weight", i), sb.ffn_up.dtype, vb.ffn_up.dtype)
		expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.gen.code.blk.%d.ffn_down.weight", i), sb.ffn_down.dtype, vb.ffn_down.dtype)
	}

	// Codec.
	expect_gguf_dtype(t, proj.file, "a.gen.wav.tfm.out_proj.weight", proj.lfm3a_codec.out_proj.dtype, speech.out_proj.dtype)
	for i in 0 ..< len(proj.lfm3a_codec.blocks) {
		sb := &proj.lfm3a_codec.blocks[i]
		vb := &speech.codec_blocks[i]
		if sb.is_conv {
			expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.gen.wav.tfm.blk.%d.conv_pw1.weight", i), sb.conv_pw1.dtype, vb.conv_pw1.dtype)
			expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.gen.wav.tfm.blk.%d.conv_pw2.weight", i), sb.conv_pw2.dtype, vb.conv_pw2.dtype)
		} else {
			expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.gen.wav.tfm.blk.%d.attn_q.weight", i), sb.attn_q.dtype, vb.attn_q.dtype)
			expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.gen.wav.tfm.blk.%d.attn_k.weight", i), sb.attn_k.dtype, vb.attn_k.dtype)
			expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.gen.wav.tfm.blk.%d.attn_v.weight", i), sb.attn_v.dtype, vb.attn_v.dtype)
			expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.gen.wav.tfm.blk.%d.attn_out.weight", i), sb.attn_out.dtype, vb.attn_out.dtype)
			expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.gen.wav.tfm.blk.%d.attn_gate.weight", i), sb.attn_gate.dtype, vb.attn_gate.dtype)
		}
		expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.gen.wav.tfm.blk.%d.ffn_gate.weight", i), sb.ffn_gate.dtype, vb.ffn_gate.dtype)
		expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.gen.wav.tfm.blk.%d.ffn_up.weight", i), sb.ffn_up.dtype, vb.ffn_up.dtype)
		expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "a.gen.wav.tfm.blk.%d.ffn_down.weight", i), sb.ffn_down.dtype, vb.ffn_down.dtype)
	}
}

@(test)
test_weights_keep_gguf_dtype_d1_vit :: proc(t: ^testing.T) {
	if !#config(TERNSHIFT_MODEL_TESTS, false) {
		return
	}
	mmproj_path := modeldir.d1_mmproj_path()
	if mmproj_path == "" {
		fmt.println("skipping test_weights_keep_gguf_dtype_d1_vit: d1 mmproj path not configured")
		return
	}
	ctx: vk.Compute_Context
	if !testing.expect_value(t, vk.vk_init(&ctx), vk.Vk_Error.None) {
		return
	}
	defer vk.vk_destroy(&ctx)

	proj, perr := mmproj.open(mmproj_path)
	if !testing.expect_value(t, perr, mmproj.Error.None) {
		return
	}
	defer mmproj.close(&proj)

	vision: Vision_Vk
	if !testing.expect_value(t, vision_vk_init(&vision, &ctx, &proj), LFM3_Vk_Error.None) {
		return
	}
	defer vision_vk_destroy(&vision)

	expect_gguf_dtype(t, proj.file, "v.patch_embd.weight", proj.lfm3vl.patch_w0.dtype, vision.weights.patch_w0.dtype)
	if proj.lfm3vl.has_patch_w1 {
		expect_gguf_dtype(t, proj.file, "v.patch_embd.weight.1", proj.lfm3vl.patch_w1.dtype, vision.weights.patch_w1.dtype)
	}
	expect_gguf_dtype(t, proj.file, "mm.0.weight", proj.lfm3vl.mm0.dtype, vision.weights.mm0.dtype)
	expect_gguf_dtype(t, proj.file, "mm.2.weight", proj.lfm3vl.mm2.dtype, vision.weights.mm2.dtype)
	buf: [96]u8
	for i in 0 ..< len(proj.lfm3vl.blocks) {
		sb := &proj.lfm3vl.blocks[i]
		vb := &vision.blocks[i]
		if sb.is_conv {
			expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "v.blk.%d.conv2d_in_proj.weight", i), sb.conv_in.dtype, vb.conv_in.dtype)
			expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "v.blk.%d.conv2d_out_proj.weight", i), sb.conv_out.dtype, vb.conv_out.dtype)
		} else {
			expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "v.blk.%d.attn_q.weight", i), sb.attn_q.dtype, vb.attn_q.dtype)
			expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "v.blk.%d.attn_k.weight", i), sb.attn_k.dtype, vb.attn_k.dtype)
			expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "v.blk.%d.attn_v.weight", i), sb.attn_v.dtype, vb.attn_v.dtype)
			expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "v.blk.%d.attn_out.weight", i), sb.attn_out.dtype, vb.attn_out.dtype)
		}
		expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "v.blk.%d.ffn_gate.weight", i), sb.ffn_gate.dtype, vb.ffn_gate.dtype)
		expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "v.blk.%d.ffn_up.weight", i), sb.ffn_up.dtype, vb.ffn_up.dtype)
		expect_gguf_dtype(t, proj.file, fmt.bprintf(buf[:], "v.blk.%d.ffn_down.weight", i), sb.ffn_down.dtype, vb.ffn_down.dtype)
	}
}
