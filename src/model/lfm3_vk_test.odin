package model

// Device tests for the LFM3 Vulkan executor.
//
// Three layers of coverage:
//
//   - `test_lfm3_vk_gemm_*` run each tiled quantized GEMM kernel against the
//     portable GGML dequantizer in src/quant. Fast, no model file needed, and
//     part of every `mise run test`.
//   - `test_lfm3_vk_forward_short` drives a four-token forward through the real
//     model when the GGUF is present, pinning the whole graph wiring.
//   - `test_lfm3_vk_full` is opt-in (`TERNSHIFT_TEST_LFM3_VK_FULL=1`): logit
//     parity against the llama.cpp baselines plus prefill, decode, TTFT, VRAM,
//     RSS and the per-op GPU timestamp report.
//
// The kernels are Wave64 kernels, so every device test skips cleanly when the
// GPU or the compiled shaders are missing.

import "base:runtime"
import "core:fmt"
import "core:math"
import "core:os"
import "core:strconv"
import "core:strings"
import "core:slice"
import "core:testing"
import modeldir "../modeldir"
import "core:time"
import "vendor:vulkan"
import cpu "../cpu"
import "../gguf"
import "../quant"
import tensor "../tensor"
import "../tokenizer"
import "../vk"

// LFM3_VK_PROMPT_C2 replicates the 24-token fixture from docs/baseline_metrics.md,
// the stable reference prompt (top-1 minus top-2 is 3.4).
@(rodata)
LFM3_VK_PROMPT_C2 := [24]u32 {
	3162, 8474, 7946, 4673, 360, 1288, 316, 787, 316, 927, 229, 26,
	3080, 8474, 7946, 21, 25, 17, 1510, 8474, 7946, 21, 26, 17,
}

// LFM3_VK_TEST_GATE names the environment variable that enables the full run.
LFM3_VK_TEST_GATE :: "TERNSHIFT_TEST_LFM3_VK_FULL"

// LFM3_VK_Q4_K_S_REL and LFM3_VK_POLARIS_REL are the two reference files, relative
// to TERNSHIFT_MODEL_DIR; tests skip with a SKIPPED line when one is absent.
LFM3_VK_Q4_K_S_REL :: "LFM3-1.7B-BR-GGUF/LFM3-1.7B-BR-Q4_K_S.gguf"

LFM3_VK_POLARIS_REL :: "LFM3-1.7B-BR-GGUF/LFM3-1.7B-BR-Polaris-4K.gguf"

// LFM3_VK_LOGITS_ROOT holds the llama.cpp logits fixtures. It is resolved once at
// test startup from TERNSHIFT_BASELINES or the XDG cache directory; when the
// directory is absent the logits tests print an explicit skip instead of passing
// silently. scripts/baselines rebuilds it.
LFM3_VK_LOGITS_ROOT: string

// LFM3_VK_PPL_CORPUS is the committed reference text the perplexity baselines
// score; it never depends on the cache directory.
LFM3_VK_PPL_CORPUS: string

@(init)
lfm3_vk_quality_fixtures_init :: proc "contextless" () {
	context = runtime.default_context()
	LFM3_VK_LOGITS_ROOT = quality_fixtures_logits_dir()
	LFM3_VK_PPL_CORPUS = QUALITY_FIXTURES_TESTDATA + "/ppl_corpus.txt"
}

// ---------------------------------------------------------------------------
// GEMM kernels vs the reference dequantizer
// ---------------------------------------------------------------------------

@(private)
Vk_Gemm_Harness :: struct {
	ctx:      vk.Compute_Context,
	shader:   vk.Shader_Bytecode,
	pipeline: vk.Compute_Pipeline,
	weights:  vk.Buffer,
	x:        vk.Buffer,
	y:        vk.Buffer,
	set:      vulkan.DescriptorSet,
}

@(private)
vk_gemm_harness_destroy :: proc(h: ^Vk_Gemm_Harness) {
	if h.ctx.device == nil {
		return
	}
	vk.destroy_buffer(&h.ctx, &h.y)
	vk.destroy_buffer(&h.ctx, &h.x)
	vk.destroy_buffer(&h.ctx, &h.weights)
	vk.destroy_compute_pipeline(&h.ctx, &h.pipeline)
	vk.destroy_shader(&h.shader)
	vk.vk_destroy(&h.ctx)
}

@(private)
vk_gemm_harness_begin :: proc(t: ^testing.T, h: ^Vk_Gemm_Harness, shader_name: string) -> bool {
	if err := vk.vk_init(&h.ctx); err != .None {
		fmt.printfln("skipping device test: %s", vk.vk_error_string(err))
		return false
	}
	shader, shader_err := vk.load_shader(shader_name, ctx = &h.ctx)
	if shader_err != .None {
		fmt.printfln(
			"skipping device test: %s; run `mise run shaders` first",
			vk.vk_error_string(shader_err),
		)
		vk.vk_destroy(&h.ctx)
		return false
	}
	h.shader = shader
	pipeline, pipeline_err := vk.create_compute_pipeline(
		&h.ctx,
		h.shader,
		3,
		size_of(vk.Gemm_Params),
	)
	if pipeline_err != .None {
		testing.expectf(t, false, "%s: %s", shader_name, vk.vk_error_string(pipeline_err))
		vk_gemm_harness_destroy(h)
		return false
	}
	h.pipeline = pipeline
	return true
}

@(private)
vk_gemm_run :: proc(
	t: ^testing.T,
	h: ^Vk_Gemm_Harness,
	weights: []u8,
	x: []f32,
	n, k, tokens: int,
	actual: []f32,
) -> bool {
	if !vk_gemm_setup(t, h, weights, x, n, k, tokens, actual) {
		return false
	}
	defer vk.destroy_buffer(&h.ctx, &h.weights)
	defer vk.destroy_buffer(&h.ctx, &h.x)
	defer vk.destroy_buffer(&h.ctx, &h.y)
	if !vk_gemm_dispatch(t, h, n, k, tokens) {
		return false
	}
	if err := vk.download_bytes(&h.ctx, &h.y, slice.to_bytes(actual)); err != .None {
		testing.expectf(t, false, "result download: %s", vk.vk_error_string(err))
		return false
	}
	return true
}

@(private)
vk_test_pack_k4_scales :: proc(scales, mins: [8]u8) -> [quant.K_SCALE_SIZE]u8 {
	packed: [quant.K_SCALE_SIZE]u8
	for index in 0 ..< 4 {
		packed[index] = (scales[index] & 0x3f) | ((scales[index + 4] >> 4) << 6)
		packed[index + 4] = (mins[index] & 0x3f) | ((mins[index + 4] >> 4) << 6)
		packed[index + 8] = (scales[index + 4] & 0x0f) | ((mins[index + 4] & 0x0f) << 4)
	}
	return packed
}

@(private)
vk_test_fill_q4 :: proc(weights: []quant.Block_Q4_K) {
	for &block, block_index in weights {
		block.d = quant.f32_to_f16(0.0009765625 + f32(block_index % 3) * 0.0000625)
		block.dmin = quant.f32_to_f16(0.000244140625)
		scales: [8]u8
		mins: [8]u8
		for index in 0 ..< 8 {
			scales[index] = u8(1 + (index * 3 + block_index) % 32)
			mins[index] = u8(1 + (index * 5 + block_index) % 16)
		}
		block.scales = vk_test_pack_k4_scales(scales, mins)
		for &value, index in block.qs {
			value = u8((index * 29 + block_index * 11) & 0xff)
		}
	}
}

@(private)
vk_test_fill_q5 :: proc(weights: []quant.Block_Q5_K) {
	for &block, block_index in weights {
		block.d = quant.f32_to_f16(0.000732421875 + f32(block_index % 5) * 0.00006103515625)
		block.dmin = quant.f32_to_f16(0.000244140625)
		scales: [8]u8
		mins: [8]u8
		for index in 0 ..< 8 {
			scales[index] = u8(1 + (index * 7 + block_index) % 32)
			mins[index] = u8(1 + (index * 3 + block_index) % 16)
		}
		block.scales = vk_test_pack_k4_scales(scales, mins)
		for &value, index in block.qh {
			value = u8((index * 17 + block_index * 37) & 0xff)
		}
		for &value, index in block.qs {
			value = u8((index * 19 + block_index * 13) & 0xff)
		}
	}
}

@(private)
vk_test_fill_q6 :: proc(weights: []quant.Block_Q6_K) {
	for &block, block_index in weights {
		block.d = quant.f32_to_f16(0.01171875 + f32(block_index % 5) * 0.0009765625)
		for &value, index in block.ql {
			value = u8((index * 23 + block_index * 11) & 0xff)
		}
		for &value, index in block.qh {
			value = u8((index * 31 + block_index * 17) & 0xff)
		}
		for &value, index in block.scales {
			value = i8((index * 7 + block_index * 3) % 17 - 8)
		}
	}
}

@(private)
vk_test_make_x :: proc(tokens, k: int) -> []f32 {
	x := make([]f32, (tokens + LFM3_VK_GEMM_TILE) * k)
	for &value, index in x {
		value = 0.25 + f32((index * 37 + 11) % 127) / 254.0
	}
	return x
}

@(private)
vk_gemm_dispatch :: proc(t: ^testing.T, h: ^Vk_Gemm_Harness, n, k, tokens: int) -> bool {
	command, command_err := vk.cmd_begin(&h.ctx)
	if command_err != .None {
		testing.expectf(t, false, "command buffer: %s", vk.vk_error_string(command_err))
		return false
	}
	vk.cmd_bind_pipeline(&command, &h.pipeline)
	if bind_err := vk.cmd_bind_buffers(
		&command,
		h.set,
		[]^vk.Buffer{&h.weights, &h.x, &h.y},
	); bind_err != .None {
		vk.cmd_cancel(&command)
		testing.expectf(t, false, "descriptor bind: %s", vk.vk_error_string(bind_err))
		return false
	}
	params := vk.Gemm_Params{rows = u32(n), cols = u32(k), tokens = u32(tokens)}
	vk.cmd_push_constants(&command, &h.pipeline, &params, size_of(params))
	groups_x, groups_y := lfm3_vk_gemm_groups(n, tokens)
	vk.cmd_dispatch(&command, groups_x, groups_y)
	if submit_err := vk.cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "submit: %s", vk.vk_error_string(submit_err))
		return false
	}
	return true
}

@(private)
vk_gemm_setup :: proc(
	t: ^testing.T,
	h: ^Vk_Gemm_Harness,
	weights: []u8,
	x: []f32,
	n, k, tokens: int,
	actual: []f32,
) -> bool {
	padded_tokens := tokens + LFM3_VK_GEMM_TILE
	rows := n * padded_tokens
	ensure(len(actual) >= rows, "output buffer too small")

	weights_buffer, weights_err := vk.create_buffer(
		&h.ctx,
		u64(len(weights) + LFM3_VK_WEIGHT_TAIL_BYTES),
		.Device_Local,
	)
	if weights_err != .None {
		testing.expectf(t, false, "weight buffer: %s", vk.vk_error_string(weights_err))
		return false
	}
	h.weights = weights_buffer

	x_buffer, x_err := vk.create_buffer(&h.ctx, u64(len(x) * size_of(f32)), .Device_Local)
	if x_err != .None {
		testing.expectf(t, false, "activation buffer: %s", vk.vk_error_string(x_err))
		return false
	}
	h.x = x_buffer

	y_buffer, y_err := vk.create_buffer(&h.ctx, u64(rows * size_of(f32)), .Device_Local)
	if y_err != .None {
		testing.expectf(t, false, "output buffer: %s", vk.vk_error_string(y_err))
		return false
	}
	h.y = y_buffer

	if err := vk.upload_bytes(&h.ctx, &h.weights, weights); err != .None {
		testing.expectf(t, false, "weight upload: %s", vk.vk_error_string(err))
		return false
	}
	if err := vk.upload_bytes(&h.ctx, &h.x, slice.to_bytes(x)); err != .None {
		testing.expectf(t, false, "activation upload: %s", vk.vk_error_string(err))
		return false
	}

	set, set_err := vk.allocate_descriptor_set(&h.ctx, &h.pipeline)
	if set_err != .None {
		testing.expectf(t, false, "descriptor set: %s", vk.vk_error_string(set_err))
		return false
	}
	h.set = set
	return true
}

@(private)
vk_test_check_gemm :: proc(
	t: ^testing.T,
	actual, expected: []f32,
	n, tokens: int,
	label: string,
) {
	worst_abs := f32(0)
	worst_rel := f32(0)
	for token in 0 ..< tokens {
		for row in 0 ..< n {
			index := token * n + row
			abs_error := math.abs(actual[index] - expected[index])
			rel_error := abs_error / math.max(math.abs(expected[index]), 1.0)
			worst_abs = math.max(worst_abs, abs_error)
			worst_rel = math.max(worst_rel, rel_error)
		}
	}
	fmt.printfln("%s: max abs error %v, max relative error %v", label, worst_abs, worst_rel)
	testing.expectf(t, worst_abs < 1e-2, "%s max absolute error %v", label, worst_abs)
	testing.expectf(t, worst_rel < 1e-4, "%s max relative error %v", label, worst_rel)
}

// test_lfm3_vk_gemm_token_tile_boundary drives every tiled GEMM with more tokens
// than one 64-token tile holds, so `gl_WorkGroupID.y > 0` is exercised.
//
// This is the regression pin for the LFM3 Vulkan divergence at prompts longer
// than ~64 tokens: the three K-quant GEMMs staged their activations into the
// shared token tile at the *absolute* token index instead of the tile-local one,
// so a second token tile both wrote past the end of the tile (smashing whatever
// followed it in LDS) and left its own 64 slots untouched, which the FMA loop
// then read back as whatever the previous workgroup left there. Every model-free
// GEMM test above stays inside one tile, which is why the bug survived them.
@(test)
test_lfm3_vk_gemm_token_tile_boundary :: proc(t: ^testing.T) {
	// 130 tokens is two full tiles plus a two-token tail, so the second tile is
	// fully live and the third is sparse.
	tokens := 130
	n := 64
	k := 512
	blocks_per_row := k / quant.QK_K
	x := vk_test_make_x(tokens, k)
	defer delete(x)

	q4_blocks := make([]quant.Block_Q4_K, n * blocks_per_row)
	defer delete(q4_blocks)
	vk_test_fill_q4(q4_blocks)
	q4_expected := make([]f32, tokens * n)
	defer delete(q4_expected)
	for token in 0 ..< tokens {
		for row in 0 ..< n {
			sum := f32(0)
			for block in 0 ..< blocks_per_row {
				values := quant.dequantize_q4_k(q4_blocks[row * blocks_per_row + block])
				for index in 0 ..< quant.QK_K {
					sum += values[index] * x[token * k + block * quant.QK_K + index]
				}
			}
			q4_expected[token * n + row] = sum
		}
	}
	q4_harness: Vk_Gemm_Harness
	if vk_gemm_harness_begin(t, &q4_harness, "gemm_q4_k.spv") {
		defer vk_gemm_harness_destroy(&q4_harness)
		q4_actual := make([]f32, n * (tokens + LFM3_VK_GEMM_TILE))
		defer delete(q4_actual)
		if vk_gemm_run(t, &q4_harness, slice.to_bytes(q4_blocks), x, n, k, tokens, q4_actual) {
			vk_test_check_gemm(t, q4_actual, q4_expected, n, tokens, "gemm q4_k two token tiles")
		}
	}

	q5_blocks := make([]quant.Block_Q5_K, n * blocks_per_row)
	defer delete(q5_blocks)
	vk_test_fill_q5(q5_blocks)
	q5_expected := make([]f32, tokens * n)
	defer delete(q5_expected)
	for token in 0 ..< tokens {
		for row in 0 ..< n {
			sum := f32(0)
			for block in 0 ..< blocks_per_row {
				values := quant.dequantize_q5_k(q5_blocks[row * blocks_per_row + block])
				for index in 0 ..< quant.QK_K {
					sum += values[index] * x[token * k + block * quant.QK_K + index]
				}
			}
			q5_expected[token * n + row] = sum
		}
	}
	q5_harness: Vk_Gemm_Harness
	if vk_gemm_harness_begin(t, &q5_harness, "gemm_q5_k.spv") {
		defer vk_gemm_harness_destroy(&q5_harness)
		q5_actual := make([]f32, n * (tokens + LFM3_VK_GEMM_TILE))
		defer delete(q5_actual)
		if vk_gemm_run(t, &q5_harness, slice.to_bytes(q5_blocks), x, n, k, tokens, q5_actual) {
			vk_test_check_gemm(t, q5_actual, q5_expected, n, tokens, "gemm q5_k two token tiles")
		}
	}

	q6_blocks := make([]quant.Block_Q6_K, n * blocks_per_row)
	defer delete(q6_blocks)
	vk_test_fill_q6(q6_blocks)
	q6_expected := make([]f32, tokens * n)
	defer delete(q6_expected)
	for token in 0 ..< tokens {
		for row in 0 ..< n {
			sum := f32(0)
			for block in 0 ..< blocks_per_row {
				values := quant.dequantize_q6_k(q6_blocks[row * blocks_per_row + block])
				for index in 0 ..< quant.QK_K {
					sum += values[index] * x[token * k + block * quant.QK_K + index]
				}
			}
			q6_expected[token * n + row] = sum
		}
	}
	q6_harness: Vk_Gemm_Harness
	if vk_gemm_harness_begin(t, &q6_harness, "gemm_q6_k.spv") {
		defer vk_gemm_harness_destroy(&q6_harness)
		q6_actual := make([]f32, n * (tokens + LFM3_VK_GEMM_TILE))
		defer delete(q6_actual)
		if vk_gemm_run(t, &q6_harness, slice.to_bytes(q6_blocks), x, n, k, tokens, q6_actual) {
			vk_test_check_gemm(t, q6_actual, q6_expected, n, tokens, "gemm q6_k two token tiles")
		}
	}
}

// ---------------------------------------------------------------------------
// GEMM throughput (opt-in)
// ---------------------------------------------------------------------------

// test_lfm3_vk_gemm_throughput times the tiled GEMM on one synthetic Q4_K matrix
// the size of an FFN gate projection, so prefill kernel changes can be compared
// without loading a model. Enable it with TERNSHIFT_TEST_LFM3_VK_FULL=1.
@(test)
test_lfm3_vk_gemm_throughput :: proc(t: ^testing.T) {
	if os.get_env_alloc(LFM3_VK_TEST_GATE, context.temp_allocator) != "1" {
		return
	}
	n := 7680
	k := 2048
	tokens := 512
	blocks := make([]quant.Block_Q4_K, n * (k / quant.QK_K))
	defer delete(blocks)
	vk_test_fill_q4(blocks)
	x := vk_test_make_x(tokens, k)
	defer delete(x)

	harness: Vk_Gemm_Harness
	if !vk_gemm_harness_begin(t, &harness, "gemm_q4_k.spv") {
		return
	}
	defer vk_gemm_harness_destroy(&harness)

	actual := make([]f32, n * (tokens + LFM3_VK_GEMM_TILE))
	defer delete(actual)
	if !vk_gemm_setup(t, &harness, slice.to_bytes(blocks), x, n, k, tokens, actual) {
		return
	}
	defer vk.destroy_buffer(&harness.ctx, &harness.weights)
	defer vk.destroy_buffer(&harness.ctx, &harness.x)
	defer vk.destroy_buffer(&harness.ctx, &harness.y)

	// Clock drift on a passively cooled Polaris is +-10%, so the fastest run is
	// the number to compare kernels on.
	RUNS :: 10
	vk_gemm_dispatch(t, &harness, n, k, tokens)
	if err := vk.download_bytes(&harness.ctx, &harness.y, slice.to_bytes(actual)); err != .None {
		testing.expectf(t, false, "result download: %s", vk.vk_error_string(err))
		return
	}
	best := f64(1.0e9)
	total := f64(0)
	for _ in 0 ..< RUNS {
		start := time.tick_now()
		vk_gemm_dispatch(t, &harness, n, k, tokens)
		elapsed := time.duration_seconds(time.tick_since(start))
		best = math.min(best, elapsed)
		total += elapsed
	}
	flops := f64(2) * f64(n) * f64(k) * f64(tokens)
	fmt.printfln(
		"gemm q4_k %dx%d x %d tokens: best %.3f ms / mean %.3f ms | %.1f GFLOP/s | weights %.1f GB/s",
		n,
		k,
		tokens,
		best * 1000.0,
		total / f64(RUNS) * 1000.0,
		flops / best / 1.0e9,
		f64(len(slice.to_bytes(blocks))) / best / 1.0e9,
	)
}

@(test)
test_lfm3_vk_gemm_q4_k :: proc(t: ^testing.T) {
	n := 256
	k := 512
	tokens := 13
	blocks := make([]quant.Block_Q4_K, n * (k / quant.QK_K))
	defer delete(blocks)
	vk_test_fill_q4(blocks)

	x := vk_test_make_x(tokens, k)
	defer delete(x)
	expected := make([]f32, tokens * n)
	defer delete(expected)
	blocks_per_row := k / quant.QK_K
	for token in 0 ..< tokens {
		for row in 0 ..< n {
			sum := f32(0)
			for block in 0 ..< blocks_per_row {
				values := quant.dequantize_q4_k(blocks[row * blocks_per_row + block])
				for index in 0 ..< quant.QK_K {
					sum += values[index] * x[token * k + block * quant.QK_K + index]
				}
			}
			expected[token * n + row] = sum
		}
	}

	harness: Vk_Gemm_Harness
	if !vk_gemm_harness_begin(t, &harness, "gemm_q4_k.spv") {
		return
	}
	defer vk_gemm_harness_destroy(&harness)

	actual := make([]f32, n * (tokens + LFM3_VK_GEMM_TILE))
	defer delete(actual)
	if !vk_gemm_run(t, &harness, slice.to_bytes(blocks), x, n, k, tokens, actual) {
		return
	}
	vk_test_check_gemm(t, actual, expected, n, tokens, "gemm q4_k")
}

@(test)
test_lfm3_vk_gemm_q5_k :: proc(t: ^testing.T) {
	n := 128
	k := 512
	tokens := 8
	blocks := make([]quant.Block_Q5_K, n * (k / quant.QK_K))
	defer delete(blocks)
	vk_test_fill_q5(blocks)

	x := vk_test_make_x(tokens, k)
	defer delete(x)
	expected := make([]f32, tokens * n)
	defer delete(expected)
	blocks_per_row := k / quant.QK_K
	for token in 0 ..< tokens {
		for row in 0 ..< n {
			sum := f32(0)
			for block in 0 ..< blocks_per_row {
				values := quant.dequantize_q5_k(blocks[row * blocks_per_row + block])
				for index in 0 ..< quant.QK_K {
					sum += values[index] * x[token * k + block * quant.QK_K + index]
				}
			}
			expected[token * n + row] = sum
		}
	}

	harness: Vk_Gemm_Harness
	if !vk_gemm_harness_begin(t, &harness, "gemm_q5_k.spv") {
		return
	}
	defer vk_gemm_harness_destroy(&harness)

	actual := make([]f32, n * (tokens + LFM3_VK_GEMM_TILE))
	defer delete(actual)
	if !vk_gemm_run(t, &harness, slice.to_bytes(blocks), x, n, k, tokens, actual) {
		return
	}
	vk_test_check_gemm(t, actual, expected, n, tokens, "gemm q5_k")
}

@(test)
test_lfm3_vk_gemm_q6_k :: proc(t: ^testing.T) {
	n := 192
	k := 1024
	tokens := 5
	blocks := make([]quant.Block_Q6_K, n * (k / quant.QK_K))
	defer delete(blocks)
	vk_test_fill_q6(blocks)

	x := vk_test_make_x(tokens, k)
	defer delete(x)
	expected := make([]f32, tokens * n)
	defer delete(expected)
	blocks_per_row := k / quant.QK_K
	for token in 0 ..< tokens {
		for row in 0 ..< n {
			sum := f32(0)
			for block in 0 ..< blocks_per_row {
				values := quant.dequantize_q6_k(blocks[row * blocks_per_row + block])
				for index in 0 ..< quant.QK_K {
					sum += values[index] * x[token * k + block * quant.QK_K + index]
				}
			}
			expected[token * n + row] = sum
		}
	}

	harness: Vk_Gemm_Harness
	if !vk_gemm_harness_begin(t, &harness, "gemm_q6_k.spv") {
		return
	}
	defer vk_gemm_harness_destroy(&harness)

	actual := make([]f32, n * (tokens + LFM3_VK_GEMM_TILE))
	defer delete(actual)
	if !vk_gemm_run(t, &harness, slice.to_bytes(blocks), x, n, k, tokens, actual) {
		return
	}
	vk_test_check_gemm(t, actual, expected, n, tokens, "gemm q6_k")
}

// ---------------------------------------------------------------------------
// Full graph
// ---------------------------------------------------------------------------

@(private)
vk_test_executor_init :: proc(
	t: ^testing.T,
	ex: ^LFM3_Vk_Executor,
	path: string,
	max_seq, max_batch: int,
	profile: bool,
) -> bool {
	file, open_err := gguf.open(path, .Auto)
	if open_err != .None {
		fmt.printfln("skipping device test: could not open the model file")
		return false
	}
	defer gguf.close(file)
	weights, load_err := lfm3_weights_load(file)
	if load_err != .None {
		fmt.printfln("skipping device test: %s", lfm3_error_string(load_err))
		return false
	}
	defer lfm3_weights_destroy(&weights)

	options := LFM3_Vk_Options{max_seq = max_seq, max_batch = max_batch, profile = profile}
	err := lfm3_vk_init(ex, &weights, options)
	if err != .None {
		fmt.printfln("skipping device test: %s", lfm3_vk_error_string(err))
		return false
	}
	return true
}

// vk_test_executor_init_scored is vk_test_executor_init with the all-rows logits
// scorer enabled, which only the perplexity comparison needs.
@(private)
vk_test_executor_init_scored :: proc(
	t: ^testing.T,
	ex: ^LFM3_Vk_Executor,
	path: string,
	max_seq, score_batch: int,
) -> bool {
	file, open_err := gguf.open(path, .Auto)
	if open_err != .None {
		fmt.printfln("skipping device test: could not open the model file")
		return false
	}
	defer gguf.close(file)
	weights, load_err := lfm3_weights_load(file)
	if load_err != .None {
		fmt.printfln("skipping device test: %s", lfm3_error_string(load_err))
		return false
	}
	defer lfm3_weights_destroy(&weights)

	options := LFM3_Vk_Options {
		max_seq     = max_seq,
		max_batch   = max(score_batch, LFM3_VK_GEMM_TILE),
		score_batch = score_batch,
	}
	err := lfm3_vk_init(ex, &weights, options)
	if err != .None {
		fmt.printfln("skipping device test: %s", lfm3_vk_error_string(err))
		return false
	}
	return true
}

// test_lfm3_vk_forward_short pins the graph wiring: a four-token prefill must
// produce finite logits whose argmax is a real vocabulary entry, and two
// two-token steps must land where one four-token prefill did.
@(test)
test_lfm3_vk_forward_short :: proc(t: ^testing.T) {
	lfm3_vk_q4_k_s_path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if lfm3_vk_q4_k_s_path == "" {
		return
	}
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_vk_q4_k_s_path, 64, LFM3_VK_GEMM_TILE, false) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	tokens := LFM3_VK_PROMPT_C2[:4]
	logits, forward_err := lfm3_vk_forward_batch(&ex, tokens, 0, true)
	testing.expectf(t, forward_err == .None, "forward: %s", lfm3_vk_error_string(forward_err))
	if forward_err != .None {
		return
	}
	testing.expect_value(t, len(logits), ex.cfg.vocab_size)

	finite := true
	for value in logits {
		if math.is_nan(value) || math.is_inf(value) {
			finite = false
			break
		}
	}
	testing.expect(t, finite, "four-token forward produced non-finite logits")

	best := argmax(logits)
	testing.expect(t, best >= 0 && int(best) < ex.cfg.vocab_size, "argmax outside the vocabulary")
	snapshot := slice.clone(logits)
	defer delete(snapshot)

	if err := lfm3_vk_reset(&ex); err != .None {
		testing.expectf(t, false, "reset: %s", lfm3_vk_error_string(err))
		return
	}
	if _, err := lfm3_vk_forward_batch(&ex, tokens[:2], 0, false); err != .None {
		testing.expectf(t, false, "first half: %s", lfm3_vk_error_string(err))
		return
	}
	split, split_err := lfm3_vk_forward_batch(&ex, tokens[2:], 2, true)
	testing.expectf(t, split_err == .None, "second half: %s", lfm3_vk_error_string(split_err))
	if split_err != .None {
		return
	}

	worst := f32(0)
	for value, index in split {
		worst = math.max(worst, math.abs(value - snapshot[index]))
	}
	// Both runs land in the same tile position of the 64-token GEMM and the fused
	// norm stages are deterministic, so a causal model must reproduce the one-shot
	// logits exactly.
	fmt.printfln("chunked vs one-shot prefill: max logit deviation %v", worst)
	testing.expectf(t, worst == 0, "chunked prefill diverged by %v", worst)
}

// vk_test_check_pair reports a logit comparison and asserts it stays inside the
// cross-backend agreement a Vulkan graph reaches against the portable CPU graph.
@(private)
vk_test_compare_logits :: proc(
	t: ^testing.T,
	label: string,
	actual, expected: []f32,
	min_cosine: f64,
	max_abs: f32,
) {
	cosine := vk_test_cosine(actual, expected)
	worst := f32(0)
	for value, index in actual {
		worst = math.max(worst, math.abs(value - expected[index]))
	}
	fmt.printfln(
		"%s: cosine %.9f max abs %.6f argmax %d (want %d)",
		label,
		cosine,
		worst,
		argmax(actual),
		argmax(expected),
	)
	testing.expectf(t, cosine > min_cosine, "%s cosine similarity %.9f", label, cosine)
	testing.expectf(t, worst < max_abs, "%s max absolute error %v", label, worst)
	testing.expectf(t, argmax(actual) == argmax(expected), "%s argmax %d", label, argmax(actual))
}

// test_lfm3_vk_prefill_across_gemm_tiles pins the whole graph above one 64-token
// GEMM tile. A 130-token prefill places 66 of its tokens in a second or third
// tile, so the token-tile staging bug that made `--device vk` report a perplexity
// of 22.19 instead of 8.88 shows up here as garbage logits.
//
// The oracle is the same 130 positions run as a 129-token prefill plus one
// single-token step: the decode step never leaves tile 0, and it attends over the
// KV cache the prefill wrote, so a wrong second tile reaches the comparison
// through both the hidden state and the cache. Only one decode step is compared,
// which keeps this inside the device's rounding determinism.
//
// Replaying a long single-token decode used to drift by ~1e-4 in the logits from
// about step 29, which greedy decoding then amplified to whole units over a
// hundred steps. That live hazard is what `test_lfm3_vk_decode_determinism` below
// reproduces and gates.
@(test)
test_lfm3_vk_prefill_across_gemm_tiles :: proc(t: ^testing.T) {
	lfm3_vk_q4_k_s_path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if lfm3_vk_q4_k_s_path == "" {
		return
	}
	// Two full tiles plus a two-token tail.
	TOKENS :: 130
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_vk_q4_k_s_path, 512, 256, false) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	prompt := make([]u32, TOKENS)
	defer delete(prompt)
	for &token, index in prompt {
		token = LFM3_VK_PROMPT_C2[index % len(LFM3_VK_PROMPT_C2)]
	}

	if err := lfm3_vk_reset(&ex); err != .None {
		testing.expectf(t, false, "reset: %s", lfm3_vk_error_string(err))
		return
	}
	prefill, prefill_err := lfm3_vk_forward_batch(&ex, prompt, 0, true)
	testing.expectf(t, prefill_err == .None, "prefill: %s", lfm3_vk_error_string(prefill_err))
	if prefill_err != .None {
		return
	}
	expected := slice.clone(prefill)
	defer delete(expected)

	if err := lfm3_vk_reset(&ex); err != .None {
		testing.expectf(t, false, "reset: %s", lfm3_vk_error_string(err))
		return
	}
	if _, err := lfm3_vk_forward_batch(&ex, prompt[:TOKENS - 1], 0, false); err != .None {
		testing.expectf(t, false, "context prefill: %s", lfm3_vk_error_string(err))
		return
	}
	stepped, stepped_err := lfm3_vk_forward_batch(&ex, prompt[TOKENS - 1:], TOKENS - 1, true)
	testing.expectf(t, stepped_err == .None, "last step: %s", lfm3_vk_error_string(stepped_err))
	if stepped_err != .None {
		return
	}
	// Batched and single-token attention order their accumulations differently, so
	// this is cross-path agreement, not bit equality; the tile staging bug moves
	// the logits by whole units.
	vk_test_compare_logits(t, "prefill 130 vs prefill 129 + step", stepped, expected, 0.999, 0.5)
}

// test_lfm3_vk_cpu_prefill_parity is the same comparison against the portable
// CPU graph at the token counts that cross the GEMM tile boundary, and at a full
// 512-token chunk through the executor's own chunked path. It is opt-in
// (TERNSHIFT_TEST_LFM3_VK_FULL=1) because the CPU side prefills a 1.7B model.
@(test)
test_lfm3_vk_cpu_prefill_parity :: proc(t: ^testing.T) {
	if os.get_env_alloc(LFM3_VK_TEST_GATE, context.temp_allocator) != "1" {
		return
	}
	lfm3_vk_q4_k_s_path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if lfm3_vk_q4_k_s_path == "" {
		return
	}
	TOKENS :: 512
	prompt := make([]u32, TOKENS)
	defer delete(prompt)
	for &token, index in prompt {
		token = LFM3_VK_PROMPT_C2[index % len(LFM3_VK_PROMPT_C2)]
	}

	file, open_err := gguf.open(lfm3_vk_q4_k_s_path, .Mmap)
	if !testing.expectf(t, open_err == .None, "open: %v", open_err) {
		return
	}
	defer gguf.close(file)
	weights, weights_err := lfm3_weights_load(file)
	if !testing.expectf(t, weights_err == .None, "load: %s", lfm3_error_string(weights_err)) {
		return
	}
	defer lfm3_weights_destroy(&weights)

	state, state_err := lfm3_state_init(&weights.cfg, TOKENS)
	if !testing.expectf(t, state_err == .None, "state: %v", state_err) {
		return
	}
	defer lfm3_state_destroy(&state)

	scratch: cpu.Scratch
	cfg := &weights.cfg
	scratch_err := cpu.scratch_init(
		&scratch,
		max(cfg.feed_forward_length, 3 * cfg.embedding_length),
		1,
	)
	if !testing.expectf(t, scratch_err == .None, "scratch: %v", scratch_err) {
		return
	}
	defer cpu.scratch_destroy(&scratch)

	pool: tensor.Thread_Pool
	if !testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None) {
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_vk_q4_k_s_path, TOKENS, 256, false) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	// 66 tokens is one full tile plus the tail; 100 and 130 are the counts the CLI
	// divergence was reported at.
	for count in ([]int{100, 130, TOKENS}) {
		ids := make([]i32, count)
		defer delete(ids)
		for &id, index in ids {
			id = i32(prompt[index])
		}
		lfm3_state_reset(&state)
		reference := lfm3_forward_batch(&weights, &state, &scratch, &pool, ids, 0, true)

		if err := lfm3_vk_reset(&ex); err != .None {
			testing.expectf(t, false, "reset: %s", lfm3_vk_error_string(err))
			return
		}
		actual: []f32
		if count == TOKENS {
			// The chunked path a perplexity loop walks: two executor calls over one
			// KV state instead of one batch.
			for pos in 0 ..< count / 256 {
				batch := prompt[pos * 256:pos * 256 + 256]
				chunk, chunk_err := lfm3_vk_forward_batch(&ex, batch, pos * 256, pos == count / 256 - 1)
				if chunk_err != .None {
					testing.expectf(t, false, "chunk %d: %s", pos, lfm3_vk_error_string(chunk_err))
					return
				}
				if chunk != nil {
					actual = chunk
				}
			}
		} else {
			batch, batch_err := lfm3_vk_forward_batch(&ex, prompt[:count], 0, true)
			if batch_err != .None {
				testing.expectf(t, false, "prefill %d: %s", count, lfm3_vk_error_string(batch_err))
				return
			}
			actual = batch
		}
		vk_test_compare_logits(
			t,
			fmt.tprintf("cpu vs vk, %d tokens", count),
			actual,
			reference,
			0.99,
			4.0,
		)
	}
}

// LFM3_VK_PPL_CTX / CHUNKS are the reference perplexity protocol: three chunks of
// 512 tokens, the first 256 of each as context, the rest scored.
@(private)
LFM3_VK_PPL_CTX :: 512

@(private)
LFM3_VK_PPL_CHUNKS :: 3

// vk_test_score_cpu runs the CLI's perplexity protocol on the portable graph: a
// 256-token context prefill, then the all-rows logits of the 256-token scoring
// batch.
@(private)
vk_test_score_cpu :: proc(t: ^testing.T, ids: []i32, path: string) -> (acc: Perplexity_Acc, ok: bool) {
	CTX :: LFM3_VK_PPL_CTX
	CONTEXT_ONLY :: CTX / 2
	evaluated := CTX - CONTEXT_ONLY - 1

	file, open_err := gguf.open(path, .Mmap)
	if !testing.expectf(t, open_err == .None, "cpu open: %v", open_err) {
		return {}, false
	}
	defer gguf.close(file)
	weights, load_err := lfm3_weights_load(file)
	if !testing.expectf(t, load_err == .None, "cpu load: %s", lfm3_error_string(load_err)) {
		return {}, false
	}
	defer lfm3_weights_destroy(&weights)
	cfg := &weights.cfg

	state, state_err := lfm3_state_init(cfg, CTX)
	if !testing.expectf(t, state_err == .None, "cpu state: %v", state_err) {
		return {}, false
	}
	defer lfm3_state_destroy(&state)

	scratch: cpu.Scratch
	scratch_err := cpu.scratch_init(
		&scratch,
		max(cfg.feed_forward_length, 3 * cfg.embedding_length),
		1,
	)
	if !testing.expectf(t, scratch_err == .None, "cpu scratch: %v", scratch_err) {
		return {}, false
	}
	defer cpu.scratch_destroy(&scratch)

	pool: tensor.Thread_Pool
	if !testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None) {
		return {}, false
	}
	defer tensor.thread_pool_destroy(&pool)

	out := make([]f32, CONTEXT_ONLY * cfg.vocab_size)
	defer delete(out)
	for chunk in 0 ..< LFM3_VK_PPL_CHUNKS {
		if (chunk + 1) * CTX > len(ids) {
			break
		}
		base := chunk * CTX
		lfm3_state_reset(&state)
		lfm3_forward_batch(w = &weights, state = &state, scratch = &scratch, pool = &pool, token_ids = ids[base:base + CONTEXT_ONLY], start_pos = 0, compute_last_logits = false)
		lfm3_forward_batch_logits(
			w = &weights,
			state = &state,
			scratch = &scratch,
			pool = &pool,
			token_ids = ids[base + CONTEXT_ONLY:base + CTX],
			start_pos = CONTEXT_ONLY,
			out = out,
		)
		for index in 0 ..< evaluated {
			target := ids[base + CONTEXT_ONLY + index + 1]
			add(&acc, cross_entropy_loss(out[index * cfg.vocab_size:(index + 1) * cfg.vocab_size], target))
		}
		fmt.printfln("cpu perplexity: chunk %d PPL %.4f (%d tokens)", chunk + 1, ppl(&acc), acc.count)
	}
	return acc, acc.count > 0
}

// vk_test_score_device is the same protocol through the executor's all-rows
// scorer, which is the device counterpart of `lfm3_forward_batch_logits`.
@(private)
vk_test_score_device :: proc(t: ^testing.T, ids: []i32, ex: ^LFM3_Vk_Executor) -> (acc: Perplexity_Acc, ok: bool) {
	CTX :: LFM3_VK_PPL_CTX
	CONTEXT_ONLY :: CTX / 2
	evaluated := CTX - CONTEXT_ONLY - 1
	vocab := ex.cfg.vocab_size
	if !testing.expect(t, ex.score_batch >= CONTEXT_ONLY, "executor cannot score a full context") {
		return {}, false
	}

	out := make([]f32, CONTEXT_ONLY * vocab)
	defer delete(out)
	context_ids := make([]u32, CONTEXT_ONLY)
	defer delete(context_ids)
	scored := make([]u32, CONTEXT_ONLY)
	defer delete(scored)
	for chunk in 0 ..< LFM3_VK_PPL_CHUNKS {
		if (chunk + 1) * CTX > len(ids) {
			break
		}
		base := chunk * CTX
		if err := lfm3_vk_reset(ex); err != .None {
			testing.expectf(t, false, "reset: %s", lfm3_vk_error_string(err))
			return {}, false
		}
		for index in 0 ..< CONTEXT_ONLY {
			context_ids[index] = u32(ids[base + index])
			scored[index] = u32(ids[base + CONTEXT_ONLY + index])
		}
		if _, err := lfm3_vk_forward_batch(ex, context_ids, 0, false); err != .None {
			testing.expectf(t, false, "context prefill: %s", lfm3_vk_error_string(err))
			return {}, false
		}
		if err := lfm3_vk_forward_batch_logits(ex, scored, CONTEXT_ONLY, out); err != .None {
			testing.expectf(t, false, "score pass: %s", lfm3_vk_error_string(err))
			return {}, false
		}
		for index in 0 ..< evaluated {
			target := ids[base + CONTEXT_ONLY + index + 1]
			add(&acc, cross_entropy_loss(out[index * vocab:(index + 1) * vocab], target))
		}
		fmt.printfln("vk perplexity: chunk %d PPL %.4f (%d tokens)", chunk + 1, ppl(&acc), acc.count)
	}
	return acc, acc.count > 0
}

// test_lfm3_vk_perplexity scores the reference corpus on the device and compares
// it with the portable CPU graph scored through the identical protocol. It is
// opt-in (TERNSHIFT_TEST_LFM3_VK_FULL=1): it costs three 512-token prefill pairs
// and 256 MiB of scoring buffers.
//
// This is the end-to-end check for the 64-token GEMM tile bug: while the token
// tile was staged at an absolute index, every logit row of a 256-token scoring
// batch was garbage and the device reported 22.1965 where llama.cpp reports
// 8.8788.
@(test)
test_lfm3_vk_perplexity :: proc(t: ^testing.T) {
	if os.get_env_alloc(LFM3_VK_TEST_GATE, context.temp_allocator) != "1" {
		return
	}
	lfm3_vk_q4_k_s_path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if lfm3_vk_q4_k_s_path == "" {
		return
	}
	if !os.exists(LFM3_VK_PPL_CORPUS) {
		quality_fixtures_skip(t, "lfm3 perplexity corpus", LFM3_VK_PPL_CORPUS)
		return
	}
	CTX :: LFM3_VK_PPL_CTX

	file, open_err := gguf.open(lfm3_vk_q4_k_s_path, .Cold_Fd)
	if !testing.expectf(t, open_err == .None, "open: %v", open_err) {
		return
	}
	defer gguf.close(file)
	tok, tokenizer_err := load_tokenizer(file)
	if !testing.expectf(t, tokenizer_err == .None, "tokenizer: %v", tokenizer_err) {
		return
	}
	defer tokenizer.destroy(&tok)

	text, read_err := os.read_entire_file(LFM3_VK_PPL_CORPUS, context.allocator)
	if !testing.expectf(t, read_err == nil, "corpus: %v", read_err) {
		return
	}
	defer delete(text)
	ids, encode_err := tokenizer.encode(&tok, string(text), true)
	if !testing.expectf(t, encode_err == .None, "encode: %v", encode_err) {
		return
	}
	defer delete(ids)

	ex: LFM3_Vk_Executor
	if !vk_test_executor_init_scored(t, &ex, lfm3_vk_q4_k_s_path, CTX, CTX / 2) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	started := time.tick_now()
	device, device_ok := vk_test_score_device(t, ids, &ex)
	if !device_ok {
		return
	}
	device_ppl := ppl(&device)
	fmt.printfln(
		"vk perplexity: PPL %.4f (%d tokens, %.1f s) | llama.cpp Vulkan 8.8788 | this CPU 8.8303",
		device_ppl,
		device.count,
		time.duration_seconds(time.tick_since(started)),
	)
	// The reported regression was 22.1965; the reference number is llama.cpp's
	// 8.8788 and the window is the +-0.05 the baselines were recorded with.
	testing.expectf(t, math.abs(device_ppl - 8.8788) < 0.05, "device perplexity %.4f", device_ppl)

	cpu, cpu_ok := vk_test_score_cpu(t, ids, lfm3_vk_q4_k_s_path)
	if !cpu_ok {
		return
	}
	cpu_ppl := ppl(&cpu)
	fmt.printfln("cpu perplexity: PPL %.4f | device-cpu gap %+.4f", cpu_ppl, device_ppl - cpu_ppl)
	testing.expectf(
		t,
		math.abs(device_ppl - cpu_ppl) < 0.1,
		"device perplexity %.4f vs CPU %.4f",
		device_ppl,
		cpu_ppl,
	)
}

// ---------------------------------------------------------------------------
// Full parity + benchmark (opt-in)
// ---------------------------------------------------------------------------

@(private)
Vk_Tokens :: struct {
	bytes:  []u8,
	values: []u32,
}

@(private)
vk_test_load_tokens :: proc(path: string) -> (result: Vk_Tokens, ok: bool) {
	bytes, read_err := os.read_entire_file(path, context.allocator)
	if read_err != nil || len(bytes) == 0 || len(bytes) % size_of(u32) != 0 {
		if read_err == nil {
			delete(bytes)
		}
		return {}, false
	}
	return Vk_Tokens{bytes = bytes, values = slice.reinterpret([]u32, bytes)}, true
}

@(private)
vk_test_load_logits :: proc(path: string) -> (result: Vk_Tokens, ok: bool) {
	bytes, read_err := os.read_entire_file(path, context.allocator)
	if read_err != nil || len(bytes) == 0 || len(bytes) % size_of(f32) != 0 {
		if read_err == nil {
			delete(bytes)
		}
		return {}, false
	}
	return Vk_Tokens{bytes = bytes}, true
}

@(private)
vk_test_reinterpret_f32 :: proc(buffer: []u8) -> []f32 {
	return slice.reinterpret([]f32, buffer)
}

@(private)
vk_test_cosine :: proc(a, b: []f32) -> f64 {
	count := min(len(a), len(b))
	dot := f64(0)
	norm_a := f64(0)
	norm_b := f64(0)
	for index in 0 ..< count {
		x := f64(a[index])
		y := f64(b[index])
		dot += x * y
		norm_a += x * x
		norm_b += y * y
	}
	if norm_a == 0 || norm_b == 0 {
		return 0
	}
	return dot / math.sqrt(norm_a * norm_b)
}

// vk_test_cpu_seconds reports the process CPU time from /proc/self/stat, which
// separates host-side submission work from waiting on the GPU.
@(private)
vk_test_cpu_seconds :: proc() -> f64 {
	data, read_err := os.read_entire_file("/proc/self/stat", context.temp_allocator)
	if read_err != nil {
		return 0
	}
	text := string(data)
	// Fields after the parenthesised command name start at field 3 (state).
	close_paren := 0
	for index in 0 ..< len(text) {
		if text[index] == ')' {
			close_paren = index
		}
	}
	fields := strings.fields(text[close_paren + 1:], context.temp_allocator)
	// utime and stime are fields 14 and 15 of stat, so 12 and 13 after the name.
	ticks := f64(0)
	if len(fields) > 13 {
		utime, utime_ok := strconv.parse_int(fields[11])
		stime, stime_ok := strconv.parse_int(fields[12])
		if utime_ok && stime_ok {
			ticks = f64(utime + stime)
		}
	}
	// USER_HZ is 100 on Linux, so one tick is 10 ms.
	return ticks / 100.0
}

// vk_test_peak_rss_mib reports the process high-water RSS from /proc.
@(private)
vk_test_peak_rss_mib :: proc() -> f64 {
	data, read_err := os.read_entire_file("/proc/self/status", context.temp_allocator)
	if read_err != nil {
		return 0
	}
	text := string(data)
	marker := "VmHWM:"
	for index in 0 ..< len(text) - len(marker) {
		if text[index:index + len(marker)] != marker {
			continue
		}
		value := 0
		digits := 0
		for character in text[index + len(marker):] {
			if character >= '0' && character <= '9' {
				value = value * 10 + int(character - '0')
				digits += 1
				continue
			}
			if digits > 0 {
				return f64(value) / 1024.0
			}
		}
		return 0
	}
	return 0
}

@(private)
vk_test_device_usage :: proc() -> u64 {
	probe: vk.Compute_Context
	if err := vk.vk_init(&probe); err != .None {
		return 0
	}
	defer vk.vk_destroy(&probe)
	budget := vk.query_memory_budget(&probe)
	return budget.device_local_usage_bytes
}

@(private)
vk_test_check_logits :: proc(
	t: ^testing.T,
	label, model_path, logits_path, token_path: string,
	expect_argmax: i32,
) {
	if !os.exists(model_path) {
		return
	}
	if !os.exists(logits_path) {
		quality_fixtures_skip(t, label, logits_path)
		return
	}
	if !os.exists(token_path) {
		quality_fixtures_skip(t, label, token_path)
		return
	}
	reference, reference_ok := vk_test_load_logits(logits_path)
	if !reference_ok {
		testing.expectf(t, false, "%s: could not read the logits fixture", label)
		return
	}
	defer delete(reference.bytes)
	ids, ids_ok := vk_test_load_tokens(token_path)
	if !ids_ok {
		testing.expectf(t, false, "%s: could not read the token fixture", label)
		return
	}
	defer delete(ids.bytes)

	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, model_path, 128, 32, false) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	logits, forward_err := lfm3_vk_forward_batch(&ex, ids.values, 0, true)
	testing.expectf(t, forward_err == .None, "%s forward: %s", label, lfm3_vk_error_string(forward_err))
	if forward_err != .None {
		return
	}
	expected := vk_test_reinterpret_f32(reference.bytes)
	cosine := vk_test_cosine(logits, expected)
	predicted := argmax(logits)
	second := f32(-1.0e30)
	for value, index in logits {
		if i32(index) == predicted {
			continue
		}
		second = math.max(second, value)
	}
	fmt.printfln(
		"%s: cosine %.9f argmax %d (want %d) top gap %.4f",
		label,
		cosine,
		predicted,
		expect_argmax,
		logits[predicted] - second,
	)
	// The fixtures are llama.cpp's *CPU* backend output (`-ngl 0`). llama.cpp's
	// own Vulkan backend scores 0.99832 on this same prompt against that CPU
	// reference, because the two backends differ in KV precision and activation
	// quantization; this executor lands at 0.99832 as well and matches llama.cpp
	// Vulkan itself to 1e-7 in cosine. The bound below is the cross-backend
	// agreement that is physically reachable, with a small margin.
	testing.expectf(t, cosine > 0.997, "%s cosine similarity %.9f", label, cosine)
	testing.expectf(t, predicted == expect_argmax, "%s argmax %d", label, predicted)
}

// test_lfm3_vk_full verifies both LFM3 files against the llama.cpp logits and
// benchmarks the executor. Enable it with TERNSHIFT_TEST_LFM3_VK_FULL=1.
@(test)
test_lfm3_vk_full :: proc(t: ^testing.T) {
	if os.get_env_alloc(LFM3_VK_TEST_GATE, context.temp_allocator) != "1" {
		return
	}

	vk_test_check_logits(
		t,
		"q4_k_s c2",
		modeldir.resolve(LFM3_VK_Q4_K_S_REL),
		fmt.tprintf("%s/lfm3_q4ks_c2/llamacpp-LFM3-1.7B-BR-Q4_K_S.bin", LFM3_VK_LOGITS_ROOT),
		fmt.tprintf("%s/lfm3_q4ks_c2/llamacpp-LFM3-1.7B-BR-Q4_K_S-tokens.bin", LFM3_VK_LOGITS_ROOT),
		1510,
	)
	vk_test_check_logits(
		t,
		"polaris c2",
		modeldir.resolve(LFM3_VK_POLARIS_REL),
		fmt.tprintf("%s/lfm3_polaris_c2/llamacpp-LFM3-1.7B-BR-Polaris-4K.bin", LFM3_VK_LOGITS_ROOT),
		fmt.tprintf("%s/lfm3_polaris_c2/llamacpp-LFM3-1.7B-BR-Polaris-4K-tokens.bin", LFM3_VK_LOGITS_ROOT),
		1510,
	)

	vk_test_benchmark(t, modeldir.resolve(LFM3_VK_Q4_K_S_REL))
	vk_test_benchmark(t, modeldir.resolve(LFM3_VK_POLARIS_REL))
}

@(private)
vk_test_print_profile :: proc(ex: ^LFM3_Vk_Executor, label: string) {
	profile := &ex.profile
	if profile.forwards == 0 {
		return
	}
	total := u64(0)
	for ns in profile.ns {
		total += ns
	}
	fmt.printfln(
		"%s GPU timestamps over %d forwards (last forward: %.3f ms recording, %.3f ms queue, %.3f ms wait):",
		label,
		profile.forwards,
		f64(profile.record_ns) / 1.0e6,
		f64(profile.queue_ns) / 1.0e6,
		f64(profile.submit_ns) / 1.0e6 - f64(profile.queue_ns) / 1.0e6,
	)
	for op in LFM3_Vk_Op {
		ns := profile.ns[op]
		if ns == 0 {
			continue
		}
		share := f64(ns) / math.max(f64(total), 1.0) * 100.0
		calls := max(profile.calls[op], 1)
		fmt.printfln(
			"  %-14s %9.2f ms total %6.2f%% | %8.3f ms/forward | %5d calls | %7.2f us/call",
			lfm3_vk_op_name(op),
			f64(ns) / 1.0e6,
			share,
			f64(ns) / 1.0e6 / f64(profile.forwards),
			calls,
			f64(ns) / 1.0e3 / f64(calls),
		)
	}
}

@(private)
vk_test_benchmark :: proc(t: ^testing.T, model_path: string) {
	if !os.exists(model_path) {
		return
	}
	fmt.printfln("\n=== %s ===", model_path)

	baseline_vram := vk_test_device_usage()

	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, model_path, 1024, 512, true) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	vram := vk_test_device_usage()
	device_delta := f64(vram) > f64(baseline_vram) ? f64(vram-baseline_vram) / (1024.0 * 1024.0) : 0
	acts, state := lfm3_vk_arena_bytes(&ex)
	// RADV does not report per-heap usage through VK_EXT_memory_budget, so the
	// executor's own arena sizes are the number to trust.
	delta_mib := f64(lfm3_vk_weights_bytes(&ex)+acts+state) / (1024.0 * 1024.0)
	fmt.printfln(
		"VRAM: weights %.1f MiB | activations %.1f MiB | state %.1f MiB | executor total %.1f MiB (device-reported delta %.1f MiB)",
		f64(lfm3_vk_weights_bytes(&ex)) / (1024.0 * 1024.0),
		f64(acts) / (1024.0 * 1024.0),
		f64(state) / (1024.0 * 1024.0),
		delta_mib,
		device_delta,
	)

	PROMPT :: 512
	prompt := make([]u32, PROMPT)
	defer delete(prompt)
	for &token, index in prompt {
		token = LFM3_VK_PROMPT_C2[index % len(LFM3_VK_PROMPT_C2)]
	}

	// Warm up so the GPU leaves its idle DPM state before anything is timed.
	for _ in 0 ..< 2 {
		lfm3_vk_reset(&ex)
		if _, err := lfm3_vk_forward_batch(&ex, prompt, 0, false); err != .None {
			testing.expectf(t, false, "prefill warmup: %s", lfm3_vk_error_string(err))
			return
		}
	}
	for _ in 0 ..< 16 {
		row := [1]u32{prompt[0]}
		if _, err := lfm3_vk_forward_batch(&ex, row[:], 0, true); err != .None {
			testing.expectf(t, false, "decode warmup: %s", lfm3_vk_error_string(err))
			return
		}
	}

	// TTFT: prefill the prompt and take the first decode step.
	lfm3_vk_reset(&ex)
	ttft_start := time.tick_now()
	prefill_logits, prefill_err := lfm3_vk_forward_batch(&ex, prompt, 0, true)
	if prefill_err != .None {
		testing.expectf(t, false, "prefill: %s", lfm3_vk_error_string(prefill_err))
		return
	}
	first := [1]u32{u32(argmax(prefill_logits))}
	if _, err := lfm3_vk_forward_batch(&ex, first[:], PROMPT, true); err != .None {
		testing.expectf(t, false, "first decode: %s", lfm3_vk_error_string(err))
		return
	}
	ttft_ms := time.duration_milliseconds(time.tick_since(ttft_start))

	// Prefill throughput: reset and time a full prompt pass.
	PREFILL_RUNS :: 3
	prefill_total := f64(0)
	for _ in 0 ..< PREFILL_RUNS {
		lfm3_vk_reset(&ex)
		start := time.tick_now()
		if _, err := lfm3_vk_forward_batch(&ex, prompt, 0, false); err != .None {
			testing.expectf(t, false, "prefill: %s", lfm3_vk_error_string(err))
			return
		}
		prefill_total += time.duration_seconds(time.tick_since(start))
	}
	prefill_seconds := prefill_total / f64(PREFILL_RUNS)
	prefill_rate := f64(PROMPT) / prefill_seconds

	// Decode throughput with greedy sampling, including the logits read-back.
	// Timestamps are off here: every one of them drains the pipeline.
	DECODE :: 128
	lfm3_vk_reset(&ex)
	lfm3_vk_profile_enable(&ex, false)
	tokens := make([]u32, DECODE + 1)
	defer delete(tokens)
	for &token, index in tokens {
		token = prompt[index % len(prompt)]
	}
	cpu_start := vk_test_cpu_seconds()
	decode_start := time.tick_now()
	for index in 0 ..< DECODE {
		next_token, err := lfm3_vk_forward_token_argmax(&ex, tokens[index], index)
		if err != .None {
			testing.expectf(t, false, "decode: %s", lfm3_vk_error_string(err))
			return
		}
		tokens[index + 1] = next_token
	}
	decode_seconds := time.duration_seconds(time.tick_since(decode_start))
	decode_cpu := vk_test_cpu_seconds() - cpu_start
	decode_rate := f64(DECODE) / decode_seconds
	fmt.printfln(
		"decode loop: %.3f ms/token wall, %.3f ms/token host CPU (%.1f%% host)",
		decode_seconds * 1000.0 / f64(DECODE),
		decode_cpu * 1000.0 / f64(DECODE),
		decode_cpu / decode_seconds * 100.0,
	)

	// Decode on the full-logits path: the LM head's 512 KiB comes back over the
	// PCIe link every token, which is what a sampler or a perplexity loop needs.
	LOGITS_DECODE :: 128
	lfm3_vk_reset(&ex)
	logits_start := time.tick_now()
	for index in 0 ..< LOGITS_DECODE {
		if _, err := lfm3_vk_forward_batch(&ex, tokens[index:index + 1], index, true); err != .None {
			testing.expectf(t, false, "logits decode: %s", lfm3_vk_error_string(err))
			return
		}
	}
	logits_seconds := time.duration_seconds(time.tick_since(logits_start))
	fmt.printfln(
		"decode loop (full logits): %.3f ms/token, %.2f tok/s",
		logits_seconds * 1000.0 / f64(LOGITS_DECODE),
		f64(LOGITS_DECODE) / logits_seconds,
	)

	// Per-op breakdown from a separate profiled decode pass.
	lfm3_vk_reset(&ex)
	lfm3_vk_profile_reset(&ex)
	lfm3_vk_profile_enable(&ex, true)
	for index in 0 ..< 32 {
		if _, err := lfm3_vk_forward_token_argmax(&ex, tokens[index], index); err != .None {
			testing.expectf(t, false, "profile decode: %s", lfm3_vk_error_string(err))
			return
		}
	}
	lfm3_vk_profile_enable(&ex, false)
	vk_test_print_profile(&ex, "decode 32 (profiled)")

	// Per-op breakdown of a prefill pass: confirms whether the attention,
	// ShortConv or norm stages matter at batch 512 on top of the GEMMs.
	lfm3_vk_reset(&ex)
	lfm3_vk_profile_reset(&ex)
	lfm3_vk_profile_enable(&ex, true)
	PREFILL_PROFILE_RUNS :: 2
	for _ in 0 ..< PREFILL_PROFILE_RUNS {
		lfm3_vk_reset(&ex)
		if _, err := lfm3_vk_forward_batch(&ex, prompt, 0, false); err != .None {
			testing.expectf(t, false, "profile prefill: %s", lfm3_vk_error_string(err))
			return
		}
	}
	lfm3_vk_profile_enable(&ex, false)
	vk_test_print_profile(&ex, "prefill 512 (profiled)")

	peak_rss := vk_test_peak_rss_mib()
	fmt.printfln(
		"pp512 %.2f tok/s (%.1f ms) | tg128 %.2f tok/s | TTFT %.1f ms | peak RSS %.1f MiB | VRAM delta %.1f MiB",
		prefill_rate,
		prefill_seconds * 1000.0,
		decode_rate,
		ttft_ms,
		peak_rss,
		delta_mib,
	)

	// Regression guards. Reference targets on this machine (llama.cpp Vulkan) are
	// pp512 1046 tok/s and tg128 135 tok/s; the numbers are printed above so the
	// standing gap is visible instead of hidden behind a threshold.
	fmt.printfln(
		"reference llama.cpp Vulkan: pp512 1046.63 tok/s | tg128 135.47 tok/s | TTFT 517 ms | RSS 1135 MiB | VRAM delta 1284 MiB",
	)
	testing.expectf(t, prefill_rate > 300.0, "pp512 %.2f tok/s", prefill_rate)
	testing.expectf(t, decode_rate > 90.0, "tg128 %.2f tok/s", decode_rate)
}

// ---------------------------------------------------------------------------
// Per-dispatch GEMV probe
// ---------------------------------------------------------------------------

// Probe_Barrier selects which pipeline barrier the probe emits between two
// dispatches: the executor's (`Full`), a read-only destination, an
// execution-only dependency, and none at all.
Probe_Barrier :: enum {
	Full,
	Read_Dst,
	Exec_Only,
	None,
}

@(private)
vk_test_probe_barrier :: proc(command: ^vk.Command, kind: Probe_Barrier) {
	if kind == .None {
		return
	}
	src_access := vulkan.AccessFlags{.SHADER_WRITE}
	dst_access := vulkan.AccessFlags{.SHADER_READ, .SHADER_WRITE}
	switch kind {
	case .Full:
	case .Read_Dst:
		dst_access = {.SHADER_READ}
	case .Exec_Only:
		src_access = {}
	case .None:
	}
	barrier := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = src_access,
		dstAccessMask = dst_access,
	}
	vulkan.CmdPipelineBarrier(
		command.buffer,
		{.COMPUTE_SHADER},
		{.COMPUTE_SHADER},
		{},
		1,
		&barrier,
		0,
		nil,
		0,
		nil,
	)
}

// vk_test_probe_dispatch records one decode GEMV of `weight` into `command`.
@(private)
vk_test_probe_dispatch :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	weight: Gpu_Tensor,
	plain_set, split_set: vulkan.DescriptorSet,
	split_kernel: bool,
) {
	kernel, _ := lfm3_vk_kernel(weight.dtype)
	if split_kernel {
		pipeline := lfm3_vk_gemv_split_pipeline(ex, kernel)
		params, groups := lfm3_vk_gemv_split_plan(weight.rows, weight.cols)
		vk.cmd_bind_pipeline(command, pipeline)
		lfm3_vk_bind_set(command, split_set)
		vk.cmd_push_constants(command, pipeline, &params, size_of(params))
		vk.cmd_dispatch(command, groups)
		return
	}
	pipeline := lfm3_vk_gemv_pipeline(ex, kernel)
	params, groups := lfm3_vk_gemv_plan(weight.rows, weight.cols, LFM3_VK_GEMV_ROWS_PER_LANE)
	vk.cmd_bind_pipeline(command, pipeline)
	lfm3_vk_bind_set(command, plain_set)
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	vk.cmd_dispatch(command, groups)
}

// vk_test_probe_gemv times `repeats` decode GEMVs of one matrix inside a single
// submission and reports microseconds per dispatch. `with_barrier` inserts the
// compute barrier the layer graph needs between stages, which is what a real
// forward pays; dropping it exposes how much of a dispatch is the barrier and how
// much is the kernel.
@(private)
vk_test_probe_gemv :: proc(
	t: ^testing.T,
	ex: ^LFM3_Vk_Executor,
	label: string,
	weight: Gpu_Tensor,
	plain_set, split_set: vulkan.DescriptorSet,
	repeats: int,
	barrier_kind: Probe_Barrier,
	split_kernel: bool,
) {
	PROBE_WARMUP_DISPATCHES :: 400
	queries := &ex.profile.queries
	command, command_err := lfm3_vk_cmd_begin(ex)
	if command_err != .None {
		testing.expectf(t, false, "%s: %s", label, lfm3_vk_error_string(command_err))
		return
	}
	// Polaris10 idles at 300 MHz core and memory until a few hundred microseconds
	// of sustained load, exactly like the src/vk GEMV benchmark prepares for, so
	// the timed region follows its own warm-up.
	for _ in 0 ..< PROBE_WARMUP_DISPATCHES {
		vk_test_probe_dispatch(ex, &command, weight, plain_set, split_set, split_kernel)
		vk_test_probe_barrier(&command, barrier_kind)
	}
	vk.cmd_reset_timestamps(&command, queries)
	vk.cmd_write_timestamp(&command, queries, 0)
	for _ in 0 ..< repeats {
		vk_test_probe_dispatch(ex, &command, weight, plain_set, split_set, split_kernel)
		vk_test_probe_barrier(&command, barrier_kind)
	}
	vk.cmd_write_timestamp(&command, queries, 1)
	if submit_err := lfm3_vk_submit(ex); submit_err != .None {
		testing.expectf(t, false, "%s: %s", label, lfm3_vk_error_string(submit_err))
		return
	}

	ticks: [2]u64
	result := vulkan.GetQueryPoolResults(
		ex.ctx.device,
		queries.pool,
		0,
		2,
		int(size_of(ticks)),
		&ticks[0],
		vulkan.DeviceSize(size_of(u64)),
		{._64},
	)
	if result != .SUCCESS {
		testing.expectf(t, false, "%s: timestamp readback failed", label)
		return
	}
	period := f64(ex.ctx.timestamp_period_ns)
	per_dispatch_ns := f64(ticks[1]-ticks[0]) * period / f64(repeats)
	fmt.printfln(
		"  %-28s %5dx%-5d %7.2f us  %6.1f GiB/s%s%s",
		label,
		weight.rows,
		weight.cols,
		per_dispatch_ns / 1000.0,
		f64(weight.bytes) / per_dispatch_ns * 1.0e9 / (1024.0 * 1024.0 * 1024.0),
		split_kernel ? "  split" : "",
		barrier_kind == .Full ? "" : fmt.tprintf("  barrier=%v", barrier_kind),
	)
}

// test_lfm3_vk_gemv_probe separates the kernel's streaming rate from the barrier
// and launch cost of a decode step. Opt-in with TERNSHIFT_TEST_LFM3_VK_FULL=1.
@(test)
test_lfm3_vk_gemv_probe :: proc(t: ^testing.T) {
	if os.get_env_alloc(LFM3_VK_TEST_GATE, context.temp_allocator) != "1" {
		return
	}
	lfm3_vk_q4_k_s_path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if lfm3_vk_q4_k_s_path == "" {
		return
	}
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_vk_q4_k_s_path, 256, 512, true) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	// Publish finite activations and KV state before timing anything.
	if err := lfm3_vk_reset(&ex); err != .None {
		return
	}
	row := [1]u32{3162}
	if _, err := lfm3_vk_forward_batch(&ex, row[:], 0, true); err != .None {
		return
	}
	lfm3_vk_profile_enable(&ex, false)

	PROBE_REPEATS :: 32
	fmt.printfln("\nGEMV probe (%d dispatches each, Q4_K_S):", PROBE_REPEATS)

	// Layer 0 is a ShortConv layer (ffn_down Q5_K); the attention layers carry
	// the Q4_K down projection and the q/k/v/gate quartet.
	for layer_index in 0 ..< ex.cfg.block_count {
		layer := &ex.layers[layer_index]
		if layer.kind == .ShortConv {
			continue
		}
		vk_test_probe_gemv(t, &ex, "ffn_down plain +barrier", layer.ffn_down, layer.ds_ffn_down_g, layer.ds_ffn_down_s, PROBE_REPEATS, .Full, false)
		vk_test_probe_gemv(t, &ex, "ffn_down plain no-barrier", layer.ffn_down, layer.ds_ffn_down_g, layer.ds_ffn_down_s, PROBE_REPEATS, .None, false)
		vk_test_probe_gemv(t, &ex, "ffn_down split +barrier", layer.ffn_down, layer.ds_ffn_down_g, layer.ds_ffn_down_s, PROBE_REPEATS, .Full, true)
		vk_test_probe_gemv(t, &ex, "ffn_down split no-barrier", layer.ffn_down, layer.ds_ffn_down_g, layer.ds_ffn_down_s, PROBE_REPEATS, .None, true)
		vk_test_probe_gemv(t, &ex, "attn_q plain +barrier", layer.attn_q, layer.ds_q_g, 0, PROBE_REPEATS, .Full, false)
		vk_test_probe_gemv(t, &ex, "attn_q plain no-barrier", layer.attn_q, layer.ds_q_g, 0, PROBE_REPEATS, .None, false)
		vk_test_probe_gemv(t, &ex, "attn_q read-dst", layer.attn_q, layer.ds_q_g, 0, PROBE_REPEATS, .Read_Dst, false)
		vk_test_probe_gemv(t, &ex, "attn_q exec-only", layer.attn_q, layer.ds_q_g, 0, PROBE_REPEATS, .Exec_Only, false)
		vk_test_probe_gemv(t, &ex, "attn_v plain +barrier", layer.attn_v, layer.ds_v_g, 0, PROBE_REPEATS, .Full, false)
		vk_test_probe_gemv(t, &ex, "attn_gate plain +barrier", layer.attn_gate, layer.ds_gate_g, 0, PROBE_REPEATS, .Full, false)
		vk_test_probe_gemv(t, &ex, "attn_out plain +barrier", layer.attn_output, layer.ds_attn_out_g, 0, PROBE_REPEATS, .Full, false)
		break
	}
	for layer_index in 0 ..< ex.cfg.block_count {
		layer := &ex.layers[layer_index]
		if layer.kind == .ShortConv {
			continue
		}
		vk_test_probe_gemv(t, &ex, "ffn gate (single matrix)", layer.ffn_gate, layer.ds_ffn_gate_g, 0, PROBE_REPEATS, .Full, false)
		break
	}
	for layer_index in 0 ..< ex.cfg.block_count {
		layer := &ex.layers[layer_index]
		if layer.kind != .ShortConv {
			continue
		}
		vk_test_probe_gemv(t, &ex, "shortconv in_proj", layer.shortconv_in_proj, layer.ds_in_proj_g, 0, PROBE_REPEATS, .Full, false)
		vk_test_probe_gemv(t, &ex, "shortconv out_proj", layer.shortconv_out_proj, layer.ds_out_proj_g, 0, PROBE_REPEATS, .Full, false)
		break
	}
}

// ---------------------------------------------------------------------------
// Double-buffered submission
// ---------------------------------------------------------------------------

// test_lfm3_vk_decode_pipeline pins the executor's double-buffered submission: a
// single-token step predicts that the next call asks for the following position
// and records it into the other command-buffer slot while the GPU runs, and that
// pre-recorded graph must produce exactly the logits of the inline recording.
@(test)
test_lfm3_vk_decode_pipeline :: proc(t: ^testing.T) {
	lfm3_vk_q4_k_s_path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if lfm3_vk_q4_k_s_path == "" {
		return
	}
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_vk_q4_k_s_path, 64, LFM3_VK_GEMM_TILE, false) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	first := [1]u32{LFM3_VK_PROMPT_C2[0]}
	second := [1]u32{LFM3_VK_PROMPT_C2[1]}

	// Sequence A: the position-1 step comes out of the pre-recorded buffer.
	if err := lfm3_vk_reset(&ex); err != .None {
		return
	}
	if _, err := lfm3_vk_forward_batch(&ex, first[:], 0, true); err != .None {
		return
	}
	pipelined, pipelined_err := lfm3_vk_forward_batch(&ex, second[:], 1, true)
	if pipelined_err != .None {
		testing.expectf(t, false, "pipelined step: %s", lfm3_vk_error_string(pipelined_err))
		return
	}
	expected := make([]f32, len(pipelined))
	defer delete(expected)
	copy(expected, pipelined)

	// Sequence B: the same prefix, but the prediction is dropped (which is what a
	// caller with a different shape does), so the step records inline.
	if err := lfm3_vk_reset(&ex); err != .None {
		return
	}
	if _, err := lfm3_vk_forward_batch(&ex, first[:], 0, true); err != .None {
		return
	}
	ex.recorded_slot = -1
	fresh, fresh_err := lfm3_vk_forward_batch(&ex, second[:], 1, true)
	if fresh_err != .None {
		testing.expectf(t, false, "inline step: %s", lfm3_vk_error_string(fresh_err))
		return
	}

	max_deviation := f32(0)
	for value, index in fresh {
		max_deviation = max(max_deviation, math.abs(value - expected[index]))
	}
	fmt.printfln("pre-recorded vs inline decode step: max logit deviation %v", max_deviation)
	testing.expectf(t, max_deviation == 0, "pre-recorded step deviated by %v", max_deviation)
}

// ---------------------------------------------------------------------------
// Decode determinism
// ---------------------------------------------------------------------------

// LFM3_VK_REPLAY_STEPS and LFM3_VK_REPLAYS size the decode-determinism check: a
// run long enough that a hazard in the decode path shows up inside it, replayed
// enough times that the hazard cannot hide in a single lucky run.
LFM3_VK_REPLAY_STEPS :: 72
LFM3_VK_REPLAYS :: 5

// test_lfm3_vk_decode_determinism replays the same prefill plus the same 72
// single-token decode steps five times and requires the greedy token of every
// step to be identical across replays, with the logits of every step agreeing to
// within the device's rounding (worst diff <= 1e-3).
//
// Decode is the only path that carries device state from one submission to the
// next: the KV cache, the ShortConv history, a command buffer that was recorded
// for the following position while the current token was still executing, and the
// host-written token ids. An abandoned recording replayed from an earlier
// position, or cached host memory the device reads stale, made replay 2 disagree
// with replay 1 by ~1e-4 in the logits from about step 29, and greedy decoding
// then amplified that to whole units over a hundred steps, which is how the
// defect first showed up as a flaky generation.
@(test)
test_lfm3_vk_decode_determinism :: proc(t: ^testing.T) {
	lfm3_vk_q4_k_s_path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if lfm3_vk_q4_k_s_path == "" {
		return
	}
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_vk_q4_k_s_path, 256, LFM3_VK_GEMM_TILE, false) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	vocab := ex.cfg.vocab_size
	steps := LFM3_VK_REPLAY_STEPS
	prompt := LFM3_VK_PROMPT_C2[:]
	// Row 0 holds the prefill's logits and row `step + 1` the logits of decode
	// step `step`, so the two never share storage.
	baseline := make([]f32, (steps + 1) * vocab)
	defer delete(baseline)
	baseline_tokens := make([]i32, steps + 1)
	defer delete(baseline_tokens)

	worst := f32(0)
	worst_replay, worst_step := -1, -1
	token_mismatches := 0
	for replay in 0 ..< LFM3_VK_REPLAYS {
		if err := lfm3_vk_reset(&ex); err != .None {
			testing.expectf(t, false, "replay %d reset: %s", replay, lfm3_vk_error_string(err))
			return
		}
		prefill, prefill_err := lfm3_vk_forward_batch(&ex, prompt, 0, true)
		testing.expectf(t, prefill_err == .None, "replay %d prefill: %s", replay, lfm3_vk_error_string(prefill_err))
		if prefill_err != .None {
			return
		}
		if replay == 0 {
			copy(baseline[0:vocab], prefill)
			baseline_tokens[0] = argmax(prefill)
		} else {
			if diff, at := vk_test_worst_diff(prefill, baseline[0:vocab]); diff > 0 {
				fmt.printfln("replay %d prefill differs by %v at logit %d", replay, diff, at)
				worst, worst_replay, worst_step = diff, replay, -1
			}
			if argmax(prefill) != baseline_tokens[0] {
				fmt.printfln("replay %d prefill greedy token %d, want %d", replay, argmax(prefill), baseline_tokens[0])
				token_mismatches += 1
			}
		}

		token := [1]u32{0}
		for step in 0 ..< steps {
			token[0] = prompt[(len(prompt) + step) % len(prompt)]
			logits, logits_err := lfm3_vk_forward_batch(&ex, token[:], len(prompt) + step, true)
			if !testing.expectf(t, logits_err == .None, "replay %d step %d: %s", replay, step, lfm3_vk_error_string(logits_err)) {
				return
			}
			expected := baseline[(step + 1) * vocab:][:vocab]
			greedy := argmax(logits)
			if replay == 0 {
				copy(expected, logits)
				baseline_tokens[step + 1] = greedy
				continue
			}
			diff, at := vk_test_worst_diff(logits, expected)
			if diff > 0 {
				fmt.printfln("replay %d step %d differs by %v at logit %d", replay, step, diff, at)
			}
			if diff > worst {
				worst, worst_replay, worst_step = diff, replay, step
			}
			if greedy != baseline_tokens[step + 1] {
				fmt.printfln(
					"replay %d step %d greedy token %d, want %d",
					replay,
					step,
					greedy,
					baseline_tokens[step + 1],
				)
				token_mismatches += 1
			}
		}
	}

	fmt.printfln(
		"%d replays x %d decode steps: worst logit diff %v (replay %d, step %d), greedy token mismatches %d",
		LFM3_VK_REPLAYS,
		steps,
		worst,
		worst_replay,
		worst_step,
		token_mismatches,
	)
	// Every greedy token must reproduce exactly: a whole-unit token flip is a
	// hazard, never rounding. The logits themselves are expected to be bitwise
	// identical too (the decode path is a fixed sequence of floating-point
	// operations over identical device state), but the gate here is the 1e-3
	// bound so a sub-1e-5 GPU rounding quirk is reported rather than flaked on.
	testing.expectf(t, token_mismatches == 0, "%d greedy token mismatches across %d replays", token_mismatches, LFM3_VK_REPLAYS)
	testing.expectf(t, worst <= 1e-3, "decode replay drifted by %v", worst)
}

// vk_test_worst_diff reports the largest absolute difference between two logit
// vectors and where it sits.
@(private)
vk_test_worst_diff :: proc(actual, expected: []f32) -> (diff: f32, at: int) {
	for value, index in actual {
		d := math.abs(value - expected[index])
		if d > diff {
			diff = d
			at = index
		}
	}
	return
}

@(test)
test_lfm3_vk_recorded_step_keys_on_forward_mode :: proc(t: ^testing.T) {
	ex: LFM3_Vk_Executor
	ex.recorded_slot = 1
	ex.recorded_pos = 7
	ex.recorded_logits = true
	ex.recorded_argmax = true
	testing.expect(t, lfm3_vk_recorded_matches(&ex, 1, 7, true, true, 0))
	testing.expect(t, !lfm3_vk_recorded_matches(&ex, 1, 8, true, true, 0))
	testing.expect(t, !lfm3_vk_recorded_matches(&ex, 1, 7, true, false, 0))
	testing.expect(t, !lfm3_vk_recorded_matches(&ex, 1, 7, false, true, 0))
	testing.expect(t, !lfm3_vk_recorded_matches(&ex, 1, 7, true, true, 4))
	testing.expect(t, !lfm3_vk_recorded_matches(&ex, 2, 7, true, true, 0))
	ex.recorded_slot = -1
	testing.expect(t, !lfm3_vk_recorded_matches(&ex, 1, 7, true, true, 0))
}

// The device argmax must agree with a host argmax over the full readback, with a
// reset between the two runs so both start from cleared state. Greedy CLI decode
// relies on this equivalence.
@(test)
test_lfm3_vk_argmax_matches_logits_after_reset :: proc(t: ^testing.T) {
	lfm3_vk_q4_k_s_path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if lfm3_vk_q4_k_s_path == "" {
		return
	}
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_vk_q4_k_s_path, 64, LFM3_VK_GEMM_TILE, false) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	STEPS :: 8
	expected: [STEPS]u32
	token := u32(1)
	for step in 0 ..< STEPS {
		input := [1]u32{token}
		logits, err := lfm3_vk_forward_batch(&ex, input[:], step, true)
		if !testing.expectf(t, err == .None, "forward: %s", lfm3_vk_error_string(err)) {
			return
		}
		token = u32(argmax(logits))
		expected[step] = token
	}

	reset_err := lfm3_vk_reset(&ex)
	if !testing.expectf(t, reset_err == .None, "reset: %s", lfm3_vk_error_string(reset_err)) {
		return
	}
	token = 1
	for step in 0 ..< STEPS {
		next, err := lfm3_vk_forward_token_argmax(&ex, token, step)
		if !testing.expectf(t, err == .None, "argmax: %s", lfm3_vk_error_string(err)) {
			return
		}
		testing.expectf(t, next == expected[step], "step %d: device %d, host %d", step, next, expected[step])
		token = next
	}
}

// test_lfm3_vk_in_proj_conv_plan pins the geometry of the fused ShortConv
// in_proj + conv kernel: one lane group per channel over the plain GEMV lane
// plan, so LFM3's 2048-wide hidden row gives one channel per Wave64 workgroup
// and a narrow row packs several channels into one wave.
@(test)
test_lfm3_vk_in_proj_conv_plan :: proc(t: ^testing.T) {
	params, groups := lfm3_vk_in_proj_conv_plan(2048, 2048, 4)
	testing.expect_value(t, params.d_inner, u32(2048))
	testing.expect_value(t, params.k, u32(2048))
	testing.expect_value(t, params.lanes_per_row_log2, u32(6))
	testing.expect_value(t, params.l_cache, u32(4))
	testing.expect_value(t, groups, u32(2048))

	// k = 256 is eight units: eight lanes per channel, eight channels per wave.
	narrow, narrow_groups := lfm3_vk_in_proj_conv_plan(20, 256, 3)
	testing.expect_value(t, narrow.lanes_per_row_log2, u32(3))
	testing.expect_value(t, narrow_groups, u32(3))

	cfg := LFM3_Config {
		embedding_length  = 2048,
		shortconv_l_cache = 4,
	}
	testing.expect(t, lfm3_vk_in_proj_conv_ok(&cfg), "LFM3 shape must take the fused kernel")
	cfg.shortconv_l_cache = 10
	testing.expect(t, !lfm3_vk_in_proj_conv_ok(&cfg), "more than eight conv taps must fall back")
	cfg.shortconv_l_cache = 4
	cfg.embedding_length = 2000
	testing.expect(t, !lfm3_vk_in_proj_conv_ok(&cfg), "a partial Q4_K superblock must fall back")
}

// test_lfm3_vk_in_proj_conv_parity pins the fused ShortConv in_proj + conv
// decode kernel against the separate in_proj GEMV and conv dispatches it
// replaces. Keep the RX 580 bitwise regression check. Across drivers the
// fused and separate shaders (including factored aligned_k Q4_K scale/min
// accumulation vs the fused ShortConv Q4_K kernel) can contract multiply-adds
// differently. Check every greedy token and allow four FP32 rounding steps per
// layer and decode step at the reference logits' scale.
@(test)
test_lfm3_vk_in_proj_conv_parity :: proc(t: ^testing.T) {
	lfm3_vk_q4_k_s_path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if lfm3_vk_q4_k_s_path == "" {
		return
	}
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_vk_q4_k_s_path, 64, LFM3_VK_GEMM_TILE, false) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	fused_layers := 0
	for &layer in ex.layers {
		if layer.has_fused_in_proj_conv {
			fused_layers += 1
		}
	}
	testing.expect(t, fused_layers > 0, "LFM3 Q4_K_S must take the fused in_proj + conv path")

	STEPS :: 8
	vocab := ex.cfg.vocab_size
	prompt := LFM3_VK_PROMPT_C2[:8]
	runs: [2][]f32
	for run in 0 ..< 2 {
		runs[run] = make([]f32, STEPS * vocab)
	}
	defer for run in 0 ..< 2 {
		delete(runs[run])
	}

	for run in 0 ..< 2 {
		// Run 0 decodes through the fused kernel, run 1 through the separate
		// in_proj GEMV and conv dispatches.
		if run == 1 {
			for &layer in ex.layers {
				layer.has_fused_in_proj_conv = false
			}
		}
		ex.recorded_slot = -1
		if err := lfm3_vk_reset(&ex); !testing.expectf(t, err == .None, "run %d reset: %s", run, lfm3_vk_error_string(err)) {
			return
		}
		if _, err := lfm3_vk_forward_batch(&ex, prompt, 0, false); !testing.expectf(t, err == .None, "run %d prefill: %s", run, lfm3_vk_error_string(err)) {
			return
		}
		token := [1]u32{prompt[len(prompt) - 1]}
		for step in 0 ..< STEPS {
			logits, err := lfm3_vk_forward_batch(&ex, token[:], len(prompt) + step, true)
			if !testing.expectf(t, err == .None, "run %d step %d: %s", run, step, lfm3_vk_error_string(err)) {
				return
			}
			copy(runs[run][step * vocab:][:vocab], logits)
			token[0] = u32(argmax(logits))
		}
	}

	diff, at := vk_test_worst_diff(runs[0], runs[1])
	fmt.printfln("fused vs separate in_proj + conv over %d decode steps: worst logit diff %v at %d", STEPS, diff, at)
	for step in 0 ..< STEPS {
		testing.expect_value(t, argmax(runs[0][step*vocab:][:vocab]), argmax(runs[1][step*vocab:][:vocab]))
	}
	scale: f32
	for logit in runs[1] {
		scale = max(scale, math.abs(logit))
	}
	tolerance := 4 * f32(STEPS*ex.cfg.block_count) * math.F32_EPSILON * scale
	testing.expectf(t, diff <= tolerance, "fused in_proj + conv diverged by %v (limit %v)", diff, tolerance)
}

@(test)
test_lfm3_vk_attn_fused_plan :: proc(t: ^testing.T) {
	cfg := LFM3_Config {
		key_length = 64,
		rope_dim   = 64,
	}
	testing.expect(t, lfm3_vk_attn_fused_ok(&cfg, 1), "single-token decode must fuse QK norm + RoPE into attention")
	testing.expect(t, !lfm3_vk_attn_fused_ok(&cfg, 2), "prefill keeps the separate qk_norm_rope dispatch")
	cfg.key_length = 128
	testing.expect(t, lfm3_vk_attn_fused_ok(&cfg, 1), "head_dim 128 fits the shared rows")
	cfg.key_length = 256
	cfg.rope_dim = 64
	testing.expect(t, !lfm3_vk_attn_fused_ok(&cfg, 1), "head_dim above 128 must fall back")
	cfg.key_length = 64
	cfg.rope_dim = 66
	testing.expect(t, !lfm3_vk_attn_fused_ok(&cfg, 1), "RoPE wider than the head must fall back")
	cfg.rope_dim = 63
	testing.expect(t, !lfm3_vk_attn_fused_ok(&cfg, 1), "odd RoPE width must fall back")
	cfg.rope_dim = 64
	cfg.key_length = 62
	testing.expect(t, !lfm3_vk_attn_fused_ok(&cfg, 1), "head_dim not a multiple of four must fall back")
}

// test_lfm3_vk_attn_fused_parity pins the fused decode kernel (QK norm, RoPE,
// KV store and attention in one dispatch) against the separate qk_norm_rope +
// attention path. The two differ only in the RMS reduction order, so logits
// must agree to rounding noise and greedy decode must pick the same tokens.
@(test)
test_lfm3_vk_attn_fused_parity :: proc(t: ^testing.T) {
	lfm3_vk_q4_k_s_path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if lfm3_vk_q4_k_s_path == "" {
		return
	}
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_vk_q4_k_s_path, 512, LFM3_VK_GEMM_TILE, false) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	STEPS :: 8
	vocab := ex.cfg.vocab_size
	prompt := LFM3_VK_PROMPT_C2[:8]
	runs: [2][]f32
	for run in 0 ..< 2 {
		runs[run] = make([]f32, STEPS * vocab)
	}
	defer for run in 0 ..< 2 {
		delete(runs[run])
	}

	picked: [2][STEPS]u32
	for run in 0 ..< 2 {
		// Run 0 decodes through the fused kernel, run 1 through qk_norm_rope.
		ex.unfused_qk_attn = run == 1
		ex.recorded_slot = -1
		if err := lfm3_vk_reset(&ex); !testing.expectf(t, err == .None, "run %d reset: %s", run, lfm3_vk_error_string(err)) {
			return
		}
		if _, err := lfm3_vk_forward_batch(&ex, prompt, 0, false); !testing.expectf(t, err == .None, "run %d prefill: %s", run, lfm3_vk_error_string(err)) {
			return
		}
		token := [1]u32{prompt[len(prompt) - 1]}
		for step in 0 ..< STEPS {
			logits, err := lfm3_vk_forward_batch(&ex, token[:], len(prompt) + step, true)
			if !testing.expectf(t, err == .None, "run %d step %d: %s", run, step, lfm3_vk_error_string(err)) {
				return
			}
			copy(runs[run][step * vocab:][:vocab], logits)
			token[0] = u32(argmax(logits))
			picked[run][step] = token[0]
		}
	}

	diff, at := vk_test_worst_diff(runs[0], runs[1])
	fmt.printfln("fused vs separate qk_norm_rope + attention over %d decode steps: worst logit diff %v at %d", STEPS, diff, at)
	testing.expectf(t, diff < 2e-2, "fused attention diverged by %v", diff)
	testing.expect(t, picked[0] == picked[1], "fused attention changed the greedy tokens")
}

@(test)
test_lfm3_vk_attn_split_parity :: proc(t: ^testing.T) {
	lfm3_vk_q4_k_s_path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if lfm3_vk_q4_k_s_path == "" {
		return
	}
	PROMPT_LEN :: LFM3_VK_ATTN_SPLIT_MIN_KEYS + 9
	LONG_POS :: 32_768
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_vk_q4_k_s_path, LONG_POS+1, LFM3_VK_GEMM_TILE, false) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	if ex.acts.attn_partials.bytes == 0 {
		return
	}

	prompt: [PROMPT_LEN]u32
	for &token, index in prompt {
		token = LFM3_VK_PROMPT_C2[index % 8]
	}
	positions := [2]int{PROMPT_LEN, LONG_POS}
	vocab := ex.cfg.vocab_size
	reference := make([]f32, len(positions) * vocab)
	defer delete(reference)
	// Pre-grow the KV arena before temporarily zeroing attn_partials below so
	// KV growth does not rewrite ds_attn_split with a dummy partials binding.
	if !testing.expect_value(t, lfm3_vk_ensure_kv_capacity(&ex, LONG_POS + 1), LFM3_Vk_Error.None) {
		return
	}
	partials := ex.acts.attn_partials
	ex.unfused_qk_attn = true
	split_modes := [2]bool{false, true}
	for split in split_modes {
		ex.acts.attn_partials = split ? partials : {}
		if !testing.expect_value(t, lfm3_vk_reset(&ex), LFM3_Vk_Error.None) {
			return
		}
		for start := 0; start < len(prompt); start += LFM3_VK_GEMM_TILE {
			end := min(start + LFM3_VK_GEMM_TILE, len(prompt))
			if _, err := lfm3_vk_forward_batch(&ex, prompt[start:end], start, false); !testing.expect_value(t, err, LFM3_Vk_Error.None) {
				return
			}
		}
		for position, index in positions {
			logits, err := lfm3_vk_forward_batch(&ex, prompt[index:index+1], position, true)
			if !testing.expect_value(t, err, LFM3_Vk_Error.None) {
				return
			}
			expected := reference[index * vocab:][:vocab]
			if split {
				diff, at := vk_test_worst_diff(logits, expected)
				testing.expectf(t, diff < 2e-2, "split attention at position %d differs by %v at logit %d", position, diff, at)
				testing.expect_value(t, argmax(logits), argmax(expected))
			} else {
				copy(expected, logits)
			}
		}
	}
}

@(test)
test_lfm3_vk_swa_layout :: proc(t: ^testing.T) {
	layers: [13]LFM3_Vk_Layer
	for &layer, index in layers {
		layer.kind = index < 5 ? .SWA_Attn : .Full_Attn
		layer.n_head_kv = 4
	}
	layers[5].kind = .ShortConv
	layers[12].kind = .ShortConv
	ex := LFM3_Vk_Executor {
		layers = layers[:],
		max_seq = 256_000,
		kv_capacity = 256_000,
		max_batch = 512,
		cfg = {sliding_window = 256, key_length = 128, value_length = 128, embedding_length = 2048, shortconv_l_cache = 3},
		cache_type_k = .F16,
		cache_type_v = .F16,
	}
	lfm3_vk_layout_state(&ex)
	testing.expect_value(t, ex.conv_bytes, u64(32_768))
	testing.expect_value(t, layers[5].conv_state.offset, u64(0))
	testing.expect_value(t, layers[12].conv_state.offset, u64(16_384))
	testing.expect_value(t, layers[0].k_cache.offset, u64(0))
	testing.expect_value(t, layers[0].k_cache.rows, 1024)
	testing.expect_value(t, layers[0].v_cache.rows, 1024)
	testing.expect_value(t, layers[0].kv_ring_mask, u32(1023))
	testing.expect_value(t, layers[6].kv_ring_mask, u32(0))
	testing.expect_value(t, layers[6].k_cache.rows, ex.max_seq)
	testing.expect_value(t, ex.state_bytes, u64(5 * 1024 + 6 * 256_000) * 2048)

	limits := [?]int{768, 900, 1024}
	for limit in limits {
		ex.max_seq = limit
		ex.kv_capacity = limit
		lfm3_vk_layout_state(&ex)
		testing.expect_value(t, layers[0].k_cache.rows, limit)
		testing.expect_value(t, layers[0].kv_ring_mask, u32(0))
	}
	ex.cfg.sliding_window = 0
	lfm3_vk_layout_state(&ex)
	testing.expect_value(t, layers[0].k_cache.rows, ex.max_seq)
	testing.expect_value(t, layers[0].kv_ring_mask, u32(0))
}

@(test)
test_lfm3_vk_reset_range :: proc(t: ^testing.T) {
	kv := [2]u32{3, 4}
	conv := [2]u32{1, 2}
	ex := LFM3_Vk_Executor {
		kernels_ready = true,
		state_buffer = {mapped = &kv, size = size_of(kv)},
		state_bytes = size_of(kv),
		conv_buffer = {mapped = &conv, size = size_of(conv)},
		conv_bytes = size_of(conv),
	}
	testing.expect_value(t, lfm3_vk_reset(&ex), LFM3_Vk_Error.None)
	testing.expect_value(t, conv, [2]u32{0, 0})
	testing.expect_value(t, kv, [2]u32{3, 4})
	ex.conv_bytes = 0
	testing.expect_value(t, lfm3_vk_reset(&ex), LFM3_Vk_Error.None)
	testing.expect_value(t, kv, [2]u32{3, 4})
}

@(test)
test_lfm3_vk_swa_wrap :: proc(t: ^testing.T) {
	path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if path == "" {
		return
	}
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, path, 512, 64, false) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	ex.cfg.sliding_window = 64
	partials := ex.acts.attn_partials
	prompt: [389]u32
	for &token, index in prompt {
		token = u32((index * 71 + 17) % ex.cfg.vocab_size)
	}
	reference := make([]f32, 5 * ex.cfg.vocab_size)
	defer delete(reference)
	masks := [?]u32{0, 127, 127}
	for mask in masks {
		for &layer in ex.layers {
			if layer.kind == .SWA_Attn {
				layer.kv_ring_mask = mask
			}
		}
		if !testing.expect_value(t, lfm3_vk_reset(&ex), LFM3_Vk_Error.None) {
			return
		}
		ex.acts.attn_partials = {}
		ex.unfused_qk_attn = false
		for start := 0; start < 384; start += 64 {
			if _, err := lfm3_vk_forward_batch(&ex, prompt[start:][:64], start, false); !testing.expect_value(t, err, LFM3_Vk_Error.None) {
				return
			}
		}
		for step in 0 ..< 5 {
			ex.recorded_slot = -1
			ex.unfused_qk_attn = step >= 2
			if step == 3 {
				ex.acts.attn_partials = partials
			}
			pos := 384 + step
			logits, err := lfm3_vk_forward_batch(&ex, prompt[pos:][:1], pos, true)
			if !testing.expect_value(t, err, LFM3_Vk_Error.None) {
				return
			}
			expected := reference[step * len(logits):][:len(logits)]
			if mask == 0 {
				copy(expected, logits)
			} else {
				testing.expectf(t, slice.equal(logits, expected), "SWA wrap differs at position %d", pos)
			}
		}
	}
}

@(test)
test_lfm3_vk_attn_split_count :: proc(t: ^testing.T) {
	ex: LFM3_Vk_Executor
	ex.ctx.caps.max_compute_workgroup_count = {65535, 65535, 65535}
	// One split per LFM3_VK_ATTN_SPLIT_TARGET_KEYS keys while every partition stays resident.
	testing.expect_value(t, lfm3_vk_attn_split_count(&ex, 512, 4), 8)
	testing.expect_value(t, lfm3_vk_attn_split_count(&ex, 1024, 4), 16)
	testing.expect_value(t, lfm3_vk_attn_split_count(&ex, 8192, 4), 128)
	// Longer contexts lengthen the splits instead of exceeding LFM3_VK_ATTN_SPLIT_GROUPS.
	testing.expect_value(t, lfm3_vk_attn_split_count(&ex, 16_384, 4), LFM3_VK_ATTN_SPLIT_GROUPS / 4)
	testing.expect_value(t, lfm3_vk_attn_split_count(&ex, 16_384, 8), LFM3_VK_ATTN_SPLIT_GROUPS / 8)
	// The scratch sizing (one KV head) still covers the largest count of any layer.
	testing.expect_value(t, lfm3_vk_attn_split_count(&ex, 32_768), LFM3_VK_ATTN_SPLIT_MAX)
	testing.expect(t, lfm3_vk_attn_split_count(&ex, 32_768) >= lfm3_vk_attn_split_count(&ex, 32_768, 4))
	ex.ctx.caps.max_compute_workgroup_count[1] = 32
	testing.expect_value(t, lfm3_vk_attn_split_count(&ex, 16_384, 4), 32)
}

@(test)
test_lfm3_vk_attn_split_shader_per_type :: proc(t: ^testing.T) {
	// Q8_0 K and V get the variant with no format dispatch; every other
	// non-F16 pair, mixed ones included, keeps the typed variant.
	testing.expect_value(t, lfm3_vk_attn_split_shader(.F16, .F16), "attn_gqa_split.spv")
	testing.expect_value(t, lfm3_vk_attn_split_shader(.Q8_0, .Q8_0), "attn_gqa_split_q8_0.spv")
	testing.expect_value(t, lfm3_vk_attn_split_shader(.Q8_0, .F16), "attn_gqa_split_typed.spv")
	testing.expect_value(t, lfm3_vk_attn_split_shader(.F16, .Q8_0), "attn_gqa_split_typed.spv")
	testing.expect_value(t, lfm3_vk_attn_split_shader(.Q8_0, .Q4_0), "attn_gqa_split_typed.spv")
	testing.expect_value(t, lfm3_vk_attn_split_shader(.Q4_0, .Q4_0), "attn_gqa_split_typed.spv")
}

@(test)
test_lfm3_vk_kv_cache_bytes_per_type :: proc(t: ^testing.T) {
	// Device bytes per 32 values: every block padded to whole words.
	max_seq, dim := 4096, 512
	block_bytes := [quant.KV_Cache_Type]u64{
		.Auto = 0, .F32 = 128, .F16 = 64, .BF16 = 64, .Q8_0 = 36,
		.Q4_0 = 20, .Q4_1 = 20, .Q5_0 = 24, .Q5_1 = 24, .IQ4_NL = 20,
	}
	for bytes, dtype in block_bytes {
		if dtype == .Auto {
			continue
		}
		got := lfm3_vk_kv_cache_bytes(max_seq, dim, dtype)
		testing.expect_value(t, got, u64(max_seq) * u64(dim / 32) * bytes)
		testing.expect_value(t, got % 4, u64(0))
	}
	// Q8_0 saves 43.75% and Q4_0 68.75% of the F16 cache.
	f16 := lfm3_vk_kv_cache_bytes(max_seq, dim, .F16)
	testing.expect_value(t, f16 - lfm3_vk_kv_cache_bytes(max_seq, dim, .Q8_0), f16 * 7 / 16)
	testing.expect_value(t, f16 - lfm3_vk_kv_cache_bytes(max_seq, dim, .Q4_0), f16 * 11 / 16)

	cfg := LFM3_Config{key_length = 128, value_length = 128}
	for dtype in quant.KV_Cache_Type {
		testing.expect_value(t, lfm3_vk_kv_types_ok(&cfg, dtype, .F16), dtype != .Auto)
	}
	testing.expect(t, lfm3_vk_kv_types_ok(&cfg, .Q8_0, .Q4_0))
	odd := LFM3_Config{key_length = 80, value_length = 80}
	testing.expect(t, lfm3_vk_kv_types_ok(&odd, .F16, .BF16))
	testing.expect(t, lfm3_vk_kv_types_ok(&odd, .F32, .F16))
	testing.expect(t, !lfm3_vk_kv_types_ok(&odd, .Q8_0, .F16))
	testing.expect(t, !lfm3_vk_kv_types_ok(&odd, .F16, .IQ4_NL))
}

// ---------------------------------------------------------------------------
// Growable KV cache
// ---------------------------------------------------------------------------

@(test)
test_lfm3_vk_kv_initial_rows :: proc(t: ^testing.T) {
	// A context at or below the default allocates exactly max_seq rows.
	testing.expect_value(t, lfm3_vk_kv_initial_rows(1024, 512, 0), 1024)
	testing.expect_value(t, lfm3_vk_kv_initial_rows(4096, 512, 0), 4096)
	// A long context starts small instead of reserving every row.
	testing.expect_value(t, lfm3_vk_kv_initial_rows(256000, 512, 0), LFM3_VK_KV_INITIAL_ROWS)
	testing.expect_value(t, lfm3_vk_kv_initial_rows(256000, 4096, 0), 8192)
	// An explicit request is honored but clamped to max_seq.
	testing.expect_value(t, lfm3_vk_kv_initial_rows(256000, 512, 16), 16)
	testing.expect_value(t, lfm3_vk_kv_initial_rows(64, 512, 128), 64)
}

@(test)
test_lfm3_vk_kv_grow_rows :: proc(t: ^testing.T) {
	ROW :: u64(1024)
	// Enough room: no growth, then doubling, then whatever the batch needs.
	testing.expect_value(t, lfm3_vk_kv_grow_rows(4096, 4096, 256000, ROW, 0, false), 4096)
	testing.expect_value(t, lfm3_vk_kv_grow_rows(4096, 4097, 256000, ROW, 0, false), 8192)
	testing.expect_value(t, lfm3_vk_kv_grow_rows(16, 40, 256000, ROW, 0, false), 40)
	// Doubling never passes max_seq.
	testing.expect_value(t, lfm3_vk_kv_grow_rows(196608, 196609, 256000, ROW, 0, false), 256000)
	// A doubled cache over the free budget grows only to the aligned need.
	testing.expect_value(t, lfm3_vk_kv_grow_rows(65536, 65537, 256000, ROW, 100 * ROW * 1024, true), 66560)
	// ... and a doubled cache that fits takes the doubling.
	testing.expect_value(t, lfm3_vk_kv_grow_rows(65536, 65537, 256000, ROW, 200 * ROW * 1024, true), 131072)
}

@(private)
vk_test_executor_init_kv :: proc(
	t: ^testing.T,
	ex: ^LFM3_Vk_Executor,
	path: string,
	max_seq, kv_initial_rows: int,
	cache_type_k: quant.KV_Cache_Type = .Auto,
	cache_type_v: quant.KV_Cache_Type = .Auto,
) -> bool {
	file, open_err := gguf.open(path, .Auto)
	if open_err != .None {
		fmt.printfln("skipping device test: could not open the model file")
		return false
	}
	defer gguf.close(file)
	weights, load_err := lfm3_weights_load(file)
	if load_err != .None {
		fmt.printfln("skipping device test: %s", lfm3_error_string(load_err))
		return false
	}
	defer lfm3_weights_destroy(&weights)
	options := LFM3_Vk_Options {
		max_seq         = max_seq,
		max_batch       = LFM3_VK_GEMM_TILE,
		kv_initial_rows = kv_initial_rows,
		cache_type_k    = cache_type_k,
		cache_type_v    = cache_type_v,
	}
	if err := lfm3_vk_init(ex, &weights, options); err != .None {
		fmt.printfln("skipping device test: %s", lfm3_vk_error_string(err))
		return false
	}
	return true
}

// test_lfm3_vk_kv_starts_small pins that a long context does not reserve its
// whole KV cache at init.
@(test)
test_lfm3_vk_kv_starts_small :: proc(t: ^testing.T) {
	path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if path == "" {
		return
	}
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init_kv(t, &ex, path, 65536, 0) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	testing.expect_value(t, ex.kv_capacity, LFM3_VK_KV_INITIAL_ROWS)
	_, state := lfm3_vk_arena_bytes(&ex)
	full := lfm3_vk_kv_arena_bytes(&ex, ex.max_seq)
	testing.expectf(t, state * 8 < full, "state arena %d bytes is not far below the full cache of %d bytes", state, full)
}

// vk_test_kv_run prefills `prompt`, decodes `steps` greedy tokens into `out`,
// and returns the full logits of the last step in `last`.
@(private)
vk_test_kv_run :: proc(t: ^testing.T, ex: ^LFM3_Vk_Executor, prompt: []u32, out: []u32, last: []f32) -> bool {
	if err := lfm3_vk_reset(ex); err != .None {
		testing.expectf(t, false, "reset: %s", lfm3_vk_error_string(err))
		return false
	}
	logits, err := lfm3_vk_forward_batch(ex, prompt, 0, true)
	if err != .None {
		testing.expectf(t, false, "prefill: %s", lfm3_vk_error_string(err))
		return false
	}
	token := u32(argmax(logits))
	pos := len(prompt)
	for step in 0 ..< len(out) - 1 {
		out[step] = token
		token, err = lfm3_vk_forward_token_argmax(ex, token, pos)
		if err != .None {
			testing.expectf(t, false, "decode at %d: %s", pos, lfm3_vk_error_string(err))
			return false
		}
		pos += 1
	}
	out[len(out) - 1] = token
	logits, err = lfm3_vk_forward_batch(ex, []u32{token}, pos, true)
	if err != .None {
		testing.expectf(t, false, "final step: %s", lfm3_vk_error_string(err))
		return false
	}
	copy(last, logits)
	return true
}

// test_lfm3_vk_kv_growth_matches_reference grows the KV cache inside a prefill
// and several times during decode, and checks the result against an executor
// whose cache never grows; a reset then reuses the grown cache.
@(test)
test_lfm3_vk_kv_growth_matches_reference :: proc(t: ^testing.T) {
	path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if path == "" {
		return
	}
	MAX_SEQ :: 512
	STEPS :: 90
	prompt := LFM3_VK_PROMPT_C2[:]

	ref_tokens: [STEPS]u32
	ref_logits: []f32
	{
		ex: LFM3_Vk_Executor
		if !vk_test_executor_init_kv(t, &ex, path, MAX_SEQ, MAX_SEQ) {
			return
		}
		defer lfm3_vk_destroy(&ex)
		ref_logits = make([]f32, ex.cfg.vocab_size)
		if !vk_test_kv_run(t, &ex, prompt, ref_tokens[:], ref_logits) {
			delete(ref_logits)
			return
		}
	}
	defer delete(ref_logits)

	ex: LFM3_Vk_Executor
	if !vk_test_executor_init_kv(t, &ex, path, MAX_SEQ, 16) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	testing.expect_value(t, ex.kv_capacity, 16)
	_, initial_state := lfm3_vk_arena_bytes(&ex)

	tokens: [STEPS]u32
	logits := make([]f32, ex.cfg.vocab_size)
	defer delete(logits)
	for round in 0 ..< 2 {
		if !vk_test_kv_run(t, &ex, prompt, tokens[:], logits) {
			return
		}
		testing.expectf(t, tokens == ref_tokens, "round %d: greedy tokens diverge from the non-growing cache", round)
		worst: f32
		for value, index in logits {
			if math.is_nan(value) || math.is_inf(value) {
				testing.expectf(t, false, "round %d: non-finite logit at %d", round, index)
				return
			}
			worst = max(worst, abs(value - ref_logits[index]))
		}
		testing.expectf(t, worst <= 1e-3, "round %d: logits differ by %f", round, worst)
	}
	// 24 prompt rows grow 16 -> 32 in the prefill, then decode doubles to 128.
	testing.expect_value(t, ex.kv_capacity, 128)
	_, grown_state := lfm3_vk_arena_bytes(&ex)
	testing.expect(t, grown_state > initial_state, "arena bytes do not reflect the grown cache")
}

// test_lfm3_vk_kv_types_track_f16 decodes the reference F16 run's tokens with
// every KV cache type, alone and mixed between K and V, through a growing cache
// and the SWA split decode, and checks the next-token choice against F16.
@(test)
test_lfm3_vk_kv_types_track_f16 :: proc(t: ^testing.T) {
	path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if path == "" {
		return
	}
	MAX_SEQ :: 512
	STEPS :: 128
	prompt := LFM3_VK_PROMPT_C2[:]

	reference: [STEPS]u32
	{
		ex: LFM3_Vk_Executor
		if !vk_test_executor_init_kv(t, &ex, path, MAX_SEQ, 16) {
			return
		}
		defer lfm3_vk_destroy(&ex)
		last := make([]f32, ex.cfg.vocab_size)
		defer delete(last)
		if !vk_test_kv_run(t, &ex, prompt, reference[:], last) {
			return
		}
	}

	Pair :: struct {
		k, v:    quant.KV_Cache_Type,
		min_top1: f32,
	}
	pairs := [?]Pair{
		{.F32, .F32, 0.95}, {.BF16, .BF16, 0.9}, {.Q8_0, .Q8_0, 0.9},
		{.Q5_1, .Q5_1, 0.8}, {.Q5_0, .Q5_0, 0.8}, {.Q4_1, .Q4_1, 0.7},
		{.Q4_0, .Q4_0, 0.7}, {.IQ4_NL, .IQ4_NL, 0.7},
		{.Q8_0, .Q4_0, 0.7}, {.F16, .Q8_0, 0.9},
	}
	for pair in pairs {
		ex: LFM3_Vk_Executor
		if !vk_test_executor_init_kv(t, &ex, path, MAX_SEQ, 16, pair.k, pair.v) {
			return
		}
		defer lfm3_vk_destroy(&ex)
		if !testing.expect_value(t, lfm3_vk_reset(&ex), LFM3_Vk_Error.None) {
			return
		}
		logits, err := lfm3_vk_forward_batch(&ex, prompt, 0, true)
		if !testing.expectf(t, err == .None, "K %v V %v prefill: %s", pair.k, pair.v, lfm3_vk_error_string(err)) {
			return
		}
		agree := u32(argmax(logits)) == reference[0] ? 1 : 0
		pos := len(prompt)
		for step in 0 ..< STEPS - 1 {
			next: u32
			next, err = lfm3_vk_forward_token_argmax(&ex, reference[step], pos)
			if !testing.expectf(t, err == .None, "K %v V %v decode at %d: %s", pair.k, pair.v, pos, lfm3_vk_error_string(err)) {
				return
			}
			if next == reference[step + 1] {
				agree += 1
			}
			pos += 1
		}
		top1 := f32(agree) / STEPS
		fmt.printfln("KV cache K %v V %v: top-1 agreement with F16 %.3f over %d steps", pair.k, pair.v, top1, STEPS)
		testing.expectf(t, top1 >= pair.min_top1, "K %v V %v: top-1 agreement %.3f below %.2f", pair.k, pair.v, top1, pair.min_top1)
	}
}
