package model

// Device tests for lossless n-gram speculative decoding on the Vulkan executor.
//
//   - `test_lfm3_vk_spec_greedy_parity` pins the guarantee: 32 speculative
//     steps must produce the exact token stream of 32 single-token
//     `lfm3_vk_forward_token_argmax` steps over the same reset-and-prefill
//     state. The prompt is the 24-token fixture once through: its internal
//     repetitions make the drafter propose on most steps, and its greedy
//     continuation diverges from those proposals often enough that the run
//     exercises accepting drafts, rejecting drafts (the conv rollback) and
//     the no-draft fallback alike. It runs in the
//     default `odin test src/model` (and under ASAN) whenever the reference
//     model file is present, and skips cleanly when it is not.
//   - `test_lfm3_vk_spec_bench` is opt-in (`TERNSHIFT_TEST_LFM3_SPEC=1`,
//     build with `-o:speed`): it times 128-token Track A (M=1) and Track B
//     (speculative, M-row GEMV_M verify) runs on a realistic non-looping
//     code-refactoring prompt and on an open prose prompt, verifying 0
//     token differences over all 128 steps and reporting both token rates,
//     the acceptance rate and E[L] (average tokens per verified step). The
//     0-diff requirement is also the guard against the GEMV_M verify path
//     drifting from the M=1 decode path (fused gate/up, K-split down) by
//     enough to flip a greedy argmax.

import "core:fmt"
import "core:os"
import "core:testing"
import modeldir "../modeldir"
import "core:time"
import "../gguf"
import "../tokenizer"

// LFM3_VK_SPEC_BENCH_GATE enables the tg128 speculative benchmark.
LFM3_VK_SPEC_BENCH_GATE :: "TERNSHIFT_TEST_LFM3_SPEC"

// spec_test_init prepares an executor and a spec state against the Q4_K_S
// reference file. False means "skipped", never "failed": the executor init
// prints its own skip reason.
@(private)
spec_test_init :: proc(
	t: ^testing.T,
	ex: ^LFM3_Vk_Executor,
	spec: ^LFM3_Vk_Spec_State,
	max_seq: int = 1024,
	disable_gate := false,
) -> bool {
	lfm3_vk_q4_k_s_path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if lfm3_vk_q4_k_s_path == "" {
		return false
	}
	if !vk_test_executor_init(t, ex, lfm3_vk_q4_k_s_path, max_seq, 512, false) {
		return false
	}
	err := lfm3_vk_spec_init(spec, ex, 4096, 4, disable_gate = disable_gate)
	testing.expectf(t, err == .None, "spec init: %s", lfm3_vk_error_string(err))
	if err != .None {
		lfm3_vk_destroy(ex)
		return false
	}
	return true
}

// spec_test_prefill resets the executor, prefills `prompt` and returns the
// greedy seed token of the decode phase.
@(private)
spec_test_prefill :: proc(t: ^testing.T, ex: ^LFM3_Vk_Executor, prompt: []u32) -> (seed: i32, ok: bool) {
	if err := lfm3_vk_reset(ex); err != .None {
		testing.expectf(t, false, "reset: %s", lfm3_vk_error_string(err))
		return 0, false
	}
	logits: []f32
	for start := 0; start < len(prompt); start += ex.max_batch {
		end := min(start + ex.max_batch, len(prompt))
		row, prefill_err := lfm3_vk_forward_batch(ex, prompt[start:end], start, end == len(prompt))
		if prefill_err != .None {
			testing.expectf(t, false, "prefill: %s", lfm3_vk_error_string(prefill_err))
			return 0, false
		}
		logits = row
	}
	return i32(argmax(logits)), true
}

// spec_test_m1 runs `count` plain single-token greedy steps starting fed at
// `start_pos` with `seed`, the reference stream the spec runs must match.
@(private)
spec_test_m1 :: proc(
	t: ^testing.T,
	ex: ^LFM3_Vk_Executor,
	seed: i32,
	start_pos: int,
	out: []i32,
) -> bool {
	token := seed
	for index in 0 ..< len(out) {
		next, step_err := lfm3_vk_forward_token_argmax(ex, u32(token), start_pos + index)
		if step_err != .None {
			testing.expectf(t, false, "step %d: %s", index, lfm3_vk_error_string(step_err))
			return false
		}
		out[index] = i32(next)
		token = i32(next)
	}
	return true
}

// test_lfm3_vk_spec_greedy_parity drives 32 greedy tokens through pure M=1
// decoding and through the speculative loop over the same prefetched state
// and demands token-for-token equality, with drafts actually proposed.
@(test)
test_lfm3_vk_spec_greedy_parity :: proc(t: ^testing.T) {
	ex: LFM3_Vk_Executor
	spec: LFM3_Vk_Spec_State
	if !spec_test_init(t, &ex, &spec, disable_gate = true) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	defer lfm3_vk_spec_destroy(&spec)

	STEPS :: 32
	PROMPT :: 24
	prompt := make([]u32, PROMPT)
	defer delete(prompt)
	prompt_i32 := make([]i32, PROMPT)
	defer delete(prompt_i32)
	for &token, index in prompt {
		token = CHAIN_PROMPT_TOKENS[index % len(CHAIN_PROMPT_TOKENS)]
		prompt_i32[index] = i32(token)
	}

	// Reference track: plain M=1 decode.
	seed, ok := spec_test_prefill(t, &ex, prompt)
	if !ok {
		return
	}
	expected := make([]i32, STEPS)
	defer delete(expected)
	if !spec_test_m1(t, &ex, seed, PROMPT, expected) {
		return
	}

	// Speculative track over a fresh, identical prefill.
	spec_seed, spec_ok := spec_test_prefill(t, &ex, prompt)
	if !spec_ok {
		return
	}
	testing.expectf(t, spec_seed == seed, "prefill not reproducible: %d vs %d", spec_seed, seed)

	got := make([]i32, STEPS)
	defer delete(got)
	generated, stats, gen_err := lfm3_vk_generate_speculative(&ex, &spec, prompt_i32, spec_seed, PROMPT, got)
	testing.expectf(t, gen_err == .None, "speculative: %s", lfm3_vk_error_string(gen_err))
	if gen_err != .None {
		return
	}
	testing.expectf(t, generated == STEPS, "speculative generated %d of %d", generated, STEPS)
	if generated != STEPS {
		return
	}

	mismatches := 0
	for index in 0 ..< STEPS {
		if got[index] != expected[index] {
			mismatches += 1
			fmt.printfln("step %d: speculative %d vs M=1 %d", index, got[index], expected[index])
		}
	}
	fmt.printfln(
		"speculative vs M=1: %d/%d tokens identical | steps %d drafted %d accepted %d acceptance %.3f E[L] %.3f",
		STEPS - mismatches,
		STEPS,
		stats.steps,
		stats.drafted,
		stats.accepted,
		stats.acceptance_rate,
		stats.avg_tokens_per_step,
	)
	testing.expectf(t, mismatches == 0, "speculative diverged from M=1 at %d of %d tokens", mismatches, STEPS)
	// A parity pass with no drafts would prove nothing: the fixture prompt
	// must make the drafter propose, accept and reject over 32 steps.
	testing.expectf(t, stats.drafted > 0, "drafter never proposed over %d steps", STEPS)
	testing.expectf(t, stats.accepted > 0, "drafter never accepted over %d steps", STEPS)
	testing.expectf(t, stats.accepted < stats.drafted, "drafter never rejected over %d steps", STEPS)
}

@(test)
test_lfm3_vk_spec_split_attention_parity :: proc(t: ^testing.T) {
	PROMPT :: LFM3_VK_ATTN_SPLIT_MIN_KEYS + 16
	ex: LFM3_Vk_Executor
	spec: LFM3_Vk_Spec_State
	if !spec_test_init(t, &ex, &spec, PROMPT + LFM3_VK_SPEC_MAX_M) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	defer lfm3_vk_spec_destroy(&spec)

	prompt: [PROMPT]u32
	for &token, index in prompt {
		token = CHAIN_PROMPT_TOKENS[index % len(CHAIN_PROMPT_TOKENS)]
	}
	seed, ok := spec_test_prefill(t, &ex, prompt[:])
	if !ok {
		return
	}
	expected: [LFM3_VK_SPEC_MAX_M]i32
	if !spec_test_m1(t, &ex, seed, PROMPT, expected[:]) {
		return
	}
	verify_seed, verify_ok := spec_test_prefill(t, &ex, prompt[:])
	if !verify_ok {
		return
	}
	inputs: [LFM3_VK_SPEC_MAX_M]i32
	inputs[0] = verify_seed
	copy(inputs[1:], expected[:])
	got: [LFM3_VK_SPEC_MAX_M]i32
	verify_err := lfm3_vk_spec_verify(&ex, &spec, inputs[:], PROMPT, got[:])
	testing.expectf(t, verify_err == .None, "verify: %s", lfm3_vk_error_string(verify_err))
	testing.expect_value(t, got, expected)

	replay_seed, replay_ok := spec_test_prefill(t, &ex, prompt[:])
	if !replay_ok {
		return
	}
	first, first_err := lfm3_vk_forward_token_argmax(&ex, u32(replay_seed), PROMPT)
	if !testing.expect_value(t, first_err, LFM3_Vk_Error.None) {
		return
	}
	testing.expect_value(t, i32(first), inputs[1])
	if !testing.expect_value(t, ex.recording_slot, ex.active_slot ~ 1) {
		return
	}
	verify_err = lfm3_vk_spec_verify(&ex, &spec, inputs[1:], PROMPT + 1, got[1:])
	testing.expect_value(t, verify_err, LFM3_Vk_Error.None)
	testing.expect_value(t, got, expected)
}

// spec_bench_case runs one timed M=1 vs speculative comparison over `prompt`
// and asserts the two token streams are identical.
@(private)
spec_bench_case :: proc(
	t: ^testing.T,
	ex: ^LFM3_Vk_Executor,
	spec: ^LFM3_Vk_Spec_State,
	label: string,
	prompt_u32: []u32,
	prompt_i32: []i32,
	decode: int,
) {
	// Warm-up so the GPU leaves its idle DPM state before anything is timed.
	if _, ok := spec_test_prefill(t, ex, prompt_u32); !ok {
		return
	}

	seed, ok := spec_test_prefill(t, ex, prompt_u32)
	if !ok {
		return
	}
	reference := make([]i32, decode)
	defer delete(reference)
	m1_start := time.tick_now()
	if !spec_test_m1(t, ex, seed, len(prompt_u32), reference) {
		return
	}
	m1_seconds := time.duration_seconds(time.tick_since(m1_start))

	spec_seed, spec_ok := spec_test_prefill(t, ex, prompt_u32)
	if !spec_ok {
		return
	}
	testing.expectf(t, spec_seed == seed, "%s: prefill not reproducible: %d vs %d", label, spec_seed, seed)

	speculative := make([]i32, decode)
	defer delete(speculative)
	spec_start := time.tick_now()
	generated, stats, gen_err := lfm3_vk_generate_speculative(
		ex,
		spec,
		prompt_i32,
		spec_seed,
		len(prompt_u32),
		speculative,
	)
	spec_seconds := time.duration_seconds(time.tick_since(spec_start))
	testing.expectf(t, gen_err == .None, "%s: speculative: %s", label, lfm3_vk_error_string(gen_err))
	if gen_err != .None {
		return
	}
	testing.expectf(t, generated == decode, "%s: generated %d of %d", label, generated, decode)
	if generated != decode {
		return
	}

	mismatches := 0
	for index in 0 ..< decode {
		if speculative[index] != reference[index] {
			mismatches += 1
		}
	}
	m1_rate := f64(decode) / m1_seconds
	spec_rate := f64(decode) / spec_seconds
	fmt.printfln(
		"%s: Track A (M=1) %.1f tok/s | Track B (speculative) %.1f tok/s (%.2fx) | acceptance %.3f (%d/%d) | E[L] %.3f over %d steps | tokens identical %d/%d",
		label,
		m1_rate,
		spec_rate,
		spec_rate / m1_rate,
		stats.acceptance_rate,
		stats.accepted,
		stats.drafted,
		stats.avg_tokens_per_step,
		stats.steps,
		decode - mismatches,
		decode,
	)
	testing.expectf(t, mismatches == 0, "%s: speculative diverged from M=1 at %d of %d tokens", label, mismatches, decode)
}

// test_lfm3_vk_spec_bench times tg128 Track A (M=1) versus Track B
// (speculative) decoding on a realistic code-refactoring prompt and on an
// open prose prompt, re-verifying 0 token differences at scale and reporting
// Track A/B tok/s, acceptance rate and E[L] for both. Opt-in with
// TERNSHIFT_TEST_LFM3_SPEC=1 on a speed build.
@(test)
test_lfm3_vk_spec_bench :: proc(t: ^testing.T) {
	if os.get_env_alloc(LFM3_VK_SPEC_BENCH_GATE, context.temp_allocator) != "1" {
		return
	}
	ex: LFM3_Vk_Executor
	spec: LFM3_Vk_Spec_State
	if !spec_test_init(t, &ex, &spec, 4096) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	defer lfm3_vk_spec_destroy(&spec)

	file, open_err := gguf.open(modeldir.resolve(LFM3_VK_Q4_K_S_REL), .Cold_Fd)
	if !testing.expectf(t, open_err == .None, "open: %v", open_err) {
		return
	}
	defer gguf.close(file)
	tok, tokenizer_err := load_tokenizer(file)
	if !testing.expectf(t, tokenizer_err == .None, "tokenizer: %v", tokenizer_err) {
		return
	}
	defer tokenizer.destroy(&tok)

	// (a) Realistic code refactoring: a sequence of distinct, non-looping
	// edits — renames, an extracted helper, a clamped input — of the shape a
	// developer actually writes, not one line repeated. Repeated `fn`
	// signatures and comment markers still give prompt-lookup drafting
	// something to match, while the prose case below drafts rarely.
	code_text := "fn total_price(items: []f32) -> f32 { sum := f32(0); for v in items { sum += v }; return sum }\n// rename `sum` to `running_total` for clarity in total_price\nfn clamp_total(values: []f32, lo: f32, hi: f32) -> f32 { total := total_price(values); return min(max(total, lo), hi) }\n// extract the empty-input guard into its own helper and call it first\nfn has_items(items: []f32) -> bool { return len(items) > 0 }\nfn average_price(items: []f32) -> f32 { if !has_items(items) { return 0 }; return total_price(items) / f32(len(items)) }\n// TODO: teach average_price to ignore negative line items before totalling\nfn discounted_total(items: []f32, rate: f32) -> f32 { return total_price(items) * (1.0 - rate) }\n"
	code_ids, code_err := tokenizer.encode(&tok, code_text, true)
	if !testing.expectf(t, code_err == .None, "encode code: %v", code_err) {
		return
	}
	defer delete(code_ids)

	// (b) Open prose: a prose paragraph with no repeated phrasing.
	prose_text := "The harbour town kept its boats close to the shore in winter, because the north wind rolled in off the water most afternoons and pushed spray across the promenade. Marta walked the length of the pier each morning before opening her bakery, listening to gulls quarrel over the fishing crates, and she liked the hour when the light came pale through the mist and the whole street smelled of salt and warm bread."
	prose_ids, prose_err := tokenizer.encode(&tok, prose_text, true)
	if !testing.expectf(t, prose_err == .None, "encode prose: %v", prose_err) {
		return
	}
	defer delete(prose_ids)

	testing.expectf(t, len(code_ids) > 16, "code prompt too short: %d tokens", len(code_ids))
	testing.expectf(t, len(prose_ids) > 16, "prose prompt too short: %d tokens", len(prose_ids))

	code_u32 := make([]u32, len(code_ids))
	defer delete(code_u32)
	for &token, index in code_u32 {
		token = u32(code_ids[index])
	}
	prose_u32 := make([]u32, len(prose_ids))
	defer delete(prose_u32)
	for &token, index in prose_u32 {
		token = u32(prose_ids[index])
	}

	DECODE :: 128
	spec_bench_case(t, &ex, &spec, "code-refactoring", code_u32, code_ids, DECODE)
	spec_bench_case(t, &ex, &spec, "prose-open", prose_u32, prose_ids, DECODE)
}

@(test)
test_lfm3_vk_spec_eos_inside_accepted_draft_is_kept :: proc(t: ^testing.T) {
	draft := []i32{5, 9, 7}
	result := Spec_Verify_Result {
		accepted_count = 3,
		committed_len  = 4,
		bonus_token    = 42,
	}
	written, accepted, stop := lfm3_vk_spec_eos_truncate(draft, result, []i32{7, 9})
	testing.expect_value(t, written, 2)
	testing.expect_value(t, accepted, 2)
	testing.expect(t, stop)

	written, accepted, stop = lfm3_vk_spec_eos_truncate(draft, result, []i32{42})
	testing.expect_value(t, written, 4)
	testing.expect_value(t, accepted, 3)
	testing.expect(t, stop)

	written, accepted, stop = lfm3_vk_spec_eos_truncate(draft, result, []i32{-1})
	testing.expect_value(t, written, 4)
	testing.expect_value(t, accepted, 3)
	testing.expect(t, !stop)
}

// A predicted verify window is keyed on its spec owner, width and position,
// and a plain single-token decode step never submits it (nor the reverse).
@(test)
test_lfm3_vk_spec_prediction_keys_on_width :: proc(t: ^testing.T) {
	ex: LFM3_Vk_Executor
	spec_a, spec_b: LFM3_Vk_Spec_State
	ex.recorded_slot = 1
	ex.recorded_pos = 7
	ex.recorded_verify_width = 3
	ex.recorded_spec_owner = &spec_a
	testing.expect(t, lfm3_vk_spec_prediction_matches(&ex, &spec_a, 3, 7))
	testing.expect(t, !lfm3_vk_spec_prediction_matches(&ex, &spec_b, 3, 7))
	testing.expect(t, !lfm3_vk_spec_prediction_matches(&ex, nil, 3, 7))
	testing.expect(t, !lfm3_vk_spec_prediction_matches(&ex, &spec_a, 2, 7))
	testing.expect(t, !lfm3_vk_spec_prediction_matches(&ex, &spec_a, 3, 8))
	testing.expect(t, !lfm3_vk_recorded_matches(&ex, 1, 7, false, false, 0))
	testing.expect(t, !lfm3_vk_recorded_matches(&ex, 3, 7, false, false, 0))

	// Width-1 verify prediction must not match plain single-token decode.
	ex.recorded_verify_width = 1
	testing.expect(t, lfm3_vk_spec_prediction_matches(&ex, &spec_a, 1, 7))
	testing.expect(t, !lfm3_vk_recorded_matches(&ex, 1, 7, false, false, 0))

	// Profiling must not consume a pre-recorded verify buffer.
	ex.profile.enabled = true
	testing.expect(t, !lfm3_vk_spec_prediction_matches(&ex, &spec_a, 1, 7))
	ex.profile.enabled = false

	ex.recorded_verify_width = 0
	ex.recorded_spec_owner = nil
	ex.recorded_logits = true
	ex.recorded_argmax = true
	testing.expect(t, lfm3_vk_recorded_matches(&ex, 1, 7, true, true, 0))
	testing.expect(t, !lfm3_vk_spec_prediction_matches(&ex, &spec_a, 1, 7))
	testing.expect(t, !lfm3_vk_spec_prediction_matches(&ex, &spec_a, 0, 7))

	ex.recorded_verify_width = 3
	ex.recorded_spec_owner = &spec_a
	ex.recorded_slot = -1
	testing.expect(t, !lfm3_vk_spec_prediction_matches(&ex, &spec_a, 3, 7))
}
