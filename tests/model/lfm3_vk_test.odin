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
import "core:slice"
import "core:testing"
import modeldir "../modeldir"
import "../gguf"
import "../quant"

// LFM3_VK_PROMPT_C2 replicates the 24-token fixture testdata/baselines/prompts/c2.txt,
// the reference prompt (top-1 minus top-2 is 0.45).
@(rodata)
LFM3_VK_PROMPT_C2 := [24]u32 {
	3162, 8474, 7946, 4673, 360, 1288, 316, 787, 316, 927, 229, 26,
	3080, 8474, 7946, 21, 25, 17, 1510, 8474, 7946, 21, 26, 17,
}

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

// test_lfm3_vk_forward_short pins the graph wiring: a four-token prefill must
// produce finite logits whose argmax is a real vocabulary entry, and two
// two-token steps must land where one four-token prefill did.
@(test)
test_lfm3_vk_forward_short :: proc(t: ^testing.T) {
	lfm3_path := modeldir.path(.Lfm3)
	if lfm3_path == "" {
		return
	}
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_path, 64, LFM3_VK_GEMM_TILE, false) {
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
	lfm3_path := modeldir.path(.Lfm3)
	if lfm3_path == "" {
		return
	}
	// Two full tiles plus a two-token tail.
	TOKENS :: 130
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_path, 512, 256, false) {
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

// ---------------------------------------------------------------------------
// Full parity + benchmark (opt-in)
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Per-dispatch GEMV probe
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Double-buffered submission
// ---------------------------------------------------------------------------

// test_lfm3_vk_decode_pipeline pins the executor's double-buffered submission: a
// single-token step predicts that the next call asks for the following position
// and records it into the other command-buffer slot while the GPU runs, and that
// pre-recorded graph must produce exactly the logits of the inline recording.
@(test)
test_lfm3_vk_decode_pipeline :: proc(t: ^testing.T) {
	lfm3_path := modeldir.path(.Lfm3)
	if lfm3_path == "" {
		return
	}
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_path, 64, LFM3_VK_GEMM_TILE, false) {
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
	lfm3_path := modeldir.path(.Lfm3)
	if lfm3_path == "" {
		return
	}
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_path, 256, LFM3_VK_GEMM_TILE, false) {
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

// The device argmax must agree with a host argmax over the full readback, with a
// reset between the two runs so both start from cleared state. Greedy CLI decode
// relies on this equivalence.
@(test)
test_lfm3_vk_argmax_matches_logits_after_reset :: proc(t: ^testing.T) {
	lfm3_path := modeldir.path(.Lfm3)
	if lfm3_path == "" {
		return
	}
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_path, 64, LFM3_VK_GEMM_TILE, false) {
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

// test_lfm3_vk_in_proj_conv_parity pins the fused ShortConv in_proj + conv
// decode kernel against the separate in_proj GEMV and conv dispatches it
// replaces. Keep the RX 580 bitwise regression check. Across drivers the
// fused and separate shaders (including factored aligned_k Q4_K scale/min
// accumulation vs the fused ShortConv Q4_K kernel) can contract multiply-adds
// differently. Check every greedy token and allow eight FP32 rounding steps per
// layer and decode step at the reference logits' scale.
@(test)
test_lfm3_vk_in_proj_conv_parity :: proc(t: ^testing.T) {
	lfm3_path := modeldir.path(.D1) // Q4_K uses the fused path, Q4_0 does not.
	if lfm3_path == "" {
		return
	}
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_path, 64, LFM3_VK_GEMM_TILE, false) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	fused_layers := 0
	for &layer in ex.layers {
		if layer.has_fused_in_proj_conv {
			fused_layers += 1
		}
	}
	testing.expect(t, fused_layers > 0, "LFM3 Q4_K must take the fused in_proj + conv path")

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
	tolerance := 8 * f32(STEPS*ex.cfg.block_count) * math.F32_EPSILON * scale
	testing.expectf(t, diff <= tolerance, "fused in_proj + conv diverged by %v (limit %v)", diff, tolerance)
}

// test_lfm3_vk_attn_fused_parity pins the fused decode kernel (QK norm, RoPE,
// KV store and attention in one dispatch) against the separate qk_norm_rope +
// attention path. The two differ only in the RMS reduction order, so logits
// must agree to rounding noise and greedy decode must pick the same tokens.
@(test)
test_lfm3_vk_attn_fused_parity :: proc(t: ^testing.T) {
	lfm3_path := modeldir.path(.Lfm3)
	if lfm3_path == "" {
		return
	}
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_path, 512, LFM3_VK_GEMM_TILE, false) {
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
	lfm3_path := modeldir.path(.Lfm3)
	if lfm3_path == "" {
		return
	}
	PROMPT_LEN :: LFM3_VK_ATTN_SPLIT_MIN_KEYS + 9
	LONG_POS :: 32_768
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_path, LONG_POS+1, LFM3_VK_GEMM_TILE, false) {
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
test_lfm3_vk_swa_wrap :: proc(t: ^testing.T) {
	path := modeldir.path(.Lfm3)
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
				// Two equal prefill runs of Q4_0 already differ by about 1e-3.
				diff, _ := vk_test_worst_diff(logits, expected)
				testing.expectf(t, diff <= 1e-2, "SWA wrap differs by %v at position %d", diff, pos)
				testing.expect_value(t, argmax(logits), argmax(expected))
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

// ---------------------------------------------------------------------------
// Growable KV cache
// ---------------------------------------------------------------------------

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
	path := modeldir.path(.Lfm3)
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
	path := modeldir.path(.Lfm3)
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
	path := modeldir.path(.Lfm3)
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
