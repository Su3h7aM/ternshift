package model

// Device tests for the LFM3 greedy decode chain.
//
//   - `test_lfm3_vk_chain_greedy_parity` pins the core property: 8 chained
//     steps in one command buffer must produce the exact token stream of 8
//     individual `lfm3_vk_forward_token_argmax` calls.
//   - `test_lfm3_vk_chain_eos_truncation` pins the EOS early exit and the
//     reported `generated` count and continuation logits.
//   - `test_lfm3_vk_chain_bench` is opt-in
//     (`TERNSHIFT_TEST_LFM3_VK_CHAIN_BENCH=1`) and times tg128 chained versus
//     step-by-step, including a 128-token full-scale parity check.
//
// Every device test skips cleanly when the model file, GPU or compiled
// shaders are missing, so it runs in the default `odin test src/model` and
// under ASAN like the rest of the device suite.

import "core:fmt"
import "core:os"
import "core:testing"
import modeldir "../modeldir"
import "core:time"
import vk "../vk"

// LFM3_VK_CHAIN_BENCH_GATE enables the tg128 benchmark comparison.
LFM3_VK_CHAIN_BENCH_GATE :: "TERNSHIFT_TEST_LFM3_VK_CHAIN_BENCH"

// Reference prompt fixture: the same 24 tokens as docs/baseline_metrics.md
// (top-1 minus top-2 is 3.4), seeded the same way the executor benchmark does.
@(rodata)
CHAIN_PROMPT_TOKENS := [24]u32 {
	3162, 8474, 7946, 4673, 360, 1288, 316, 787, 316, 927, 229, 26,
	3080, 8474, 7946, 21, 25, 17, 1510, 8474, 7946, 21, 26, 17,
}

// chain_test_init prepares an executor and a chain against the Q4_K_S
// reference file. False means "skipped", never "failed": the executor init
// prints its own skip reason.
@(private)
chain_test_init :: proc(
	t: ^testing.T,
	ex: ^LFM3_Vk_Executor,
	chain: ^LFM3_Vk_Chain,
	max_seq: int = 64,
	max_batch: int = LFM3_VK_GEMM_TILE,
) -> bool {
	lfm3_vk_q4_k_s_path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if lfm3_vk_q4_k_s_path == "" {
		return false
	}
	if !vk_test_executor_init(t, ex, lfm3_vk_q4_k_s_path, max_seq, max_batch, false) {
		return false
	}
	err := lfm3_vk_chain_init(ex, chain)
	testing.expectf(t, err == .None, "chain init: %s", lfm3_vk_error_string(err))
	if err != .None {
		lfm3_vk_destroy(ex)
		return false
	}
	return true
}

// chain_test_prefill runs the benchmark prompt through the executor once and
// returns the greedy seed token of the decode phase.
@(private)
chain_test_prefill :: proc(t: ^testing.T, ex: ^LFM3_Vk_Executor, prompt: []u32) -> (seed: i32, ok: bool) {
	if err := lfm3_vk_reset(ex); err != .None {
		testing.expectf(t, false, "reset: %s", lfm3_vk_error_string(err))
		return 0, false
	}
	logits, prefill_err := lfm3_vk_forward_batch(ex, prompt, 0, true)
	if prefill_err != .None {
		testing.expectf(t, false, "prefill: %s", lfm3_vk_error_string(prefill_err))
		return 0, false
	}
	return i32(argmax(logits)), true
}

// test_lfm3_vk_chain_greedy_parity drives 8 greedy steps through one command
// buffer and through 8 single-token forwards over the same reset state and
// demands the same 8 tokens.
@(test)
test_lfm3_vk_chain_greedy_parity :: proc(t: ^testing.T) {
	ex: LFM3_Vk_Executor
	chain: LFM3_Vk_Chain
	if !chain_test_init(t, &ex, &chain) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	defer lfm3_vk_chain_destroy(&ex, &chain)

	STEPS :: 8
	seed := i32(CHAIN_PROMPT_TOKENS[0])

	chained := make([]i32, STEPS)
	defer delete(chained)
	if err := lfm3_vk_reset(&ex); err != .None {
		testing.expectf(t, false, "reset: %s", lfm3_vk_error_string(err))
		return
	}
	generated, chain_err := lfm3_vk_forward_greedy_chain(&ex, &chain, seed, 0, chained)
	testing.expectf(t, chain_err == .None, "chain: %s", lfm3_vk_error_string(chain_err))
	if chain_err != .None {
		return
	}
	testing.expectf(t, generated == STEPS, "chain generated %d of %d", generated, STEPS)
	if generated != STEPS {
		return
	}

	steps := make([]i32, STEPS)
	defer delete(steps)
	if err := lfm3_vk_reset(&ex); err != .None {
		testing.expectf(t, false, "reset: %s", lfm3_vk_error_string(err))
		return
	}
	token := seed
	for index in 0 ..< STEPS {
		next, step_err := lfm3_vk_forward_token_argmax(&ex, u32(token), index)
		testing.expectf(t, step_err == .None, "step %d: %s", index, lfm3_vk_error_string(step_err))
		if step_err != .None {
			return
		}
		steps[index] = i32(next)
		token = i32(next)
	}

	mismatches := 0
	for index in 0 ..< STEPS {
		if chained[index] != steps[index] {
			mismatches += 1
			fmt.printfln("step %d: chained %d vs step-by-step %d", index, chained[index], steps[index])
		}
	}
	fmt.printfln(
		"greedy chain vs step-by-step: %d/%d tokens identical (%v vs %v)",
		STEPS - mismatches,
		STEPS,
		chained,
		steps,
	)
	testing.expectf(t, mismatches == 0, "chain diverged from step-by-step at %d of %d tokens", mismatches, STEPS)
}

// test_lfm3_vk_chain_eos_truncation asks the chain to stop at a token that is
// known to be generated first, then compares continuation logits to a
// single-step reference. EOS disabled must still give the full stream.
@(test)
test_lfm3_vk_chain_eos_truncation :: proc(t: ^testing.T) {
	ex: LFM3_Vk_Executor
	chain: LFM3_Vk_Chain
	if !chain_test_init(t, &ex, &chain) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	defer lfm3_vk_chain_destroy(&ex, &chain)

	STEPS :: 8
	seed := i32(CHAIN_PROMPT_TOKENS[0])

	// Discover the first generated token with the single-step path.
	if err := lfm3_vk_reset(&ex); err != .None {
		testing.expectf(t, false, "reset: %s", lfm3_vk_error_string(err))
		return
	}
	first, first_err := lfm3_vk_forward_token_argmax(&ex, u32(seed), 0)
	testing.expectf(t, first_err == .None, "probe step: %s", lfm3_vk_error_string(first_err))
	if first_err != .None {
		return
	}
	ref_logits, ref_err := lfm3_vk_forward_batch(&ex, []u32{first}, 1, true)
	if !testing.expectf(t, ref_err == .None, "reference continuation: %s", lfm3_vk_error_string(ref_err)) {
		return
	}
	expected := make([]f32, len(ref_logits))
	defer delete(expected)
	copy(expected, ref_logits)

	chained := make([]i32, STEPS)
	defer delete(chained)
	if err := lfm3_vk_reset(&ex); err != .None {
		testing.expectf(t, false, "reset: %s", lfm3_vk_error_string(err))
		return
	}
	other_stop := i32((first + 1) % u32(ex.cfg.vocab_size))
	generated, chain_err := lfm3_vk_forward_greedy_chain_stops(
		&ex, &chain, seed, 0, chained, []i32{other_stop, i32(first)}, STEPS,
	)
	testing.expectf(t, chain_err == .None, "chain: %s", lfm3_vk_error_string(chain_err))
	if chain_err != .None {
		return
	}
	testing.expectf(
		t,
		generated == 1 && chained[0] == i32(first),
		"eos truncation: generated %d, first token %d (want 1 and %d)",
		generated,
		chained[0],
		first,
	)
	if generated != 1 {
		return
	}
	got, continuation_err := lfm3_vk_forward_batch(&ex, []u32{u32(chained[0])}, generated, true)
	if !testing.expectf(t, continuation_err == .None, "chain continuation: %s", lfm3_vk_error_string(continuation_err)) {
		return
	}
	for value, index in got {
		if value != expected[index] {
			testing.expectf(t, false, "continuation logit %d: got %g, want %g", index, value, expected[index])
			break
		}
	}

	if err := lfm3_vk_reset(&ex); err != .None {
		testing.expectf(t, false, "reset: %s", lfm3_vk_error_string(err))
		return
	}
	generated, chain_err = lfm3_vk_forward_greedy_chain(&ex, &chain, seed, 0, chained)
	testing.expectf(t, chain_err == .None, "chain: %s", lfm3_vk_error_string(chain_err))
	if chain_err != .None {
		return
	}
	testing.expectf(
		t,
		generated == STEPS && chained[0] == i32(first),
		"no-eos run: generated %d, first token %d (want %d and %d)",
		generated,
		chained[0],
		STEPS,
		first,
	)
}

// test_lfm3_vk_chain_bench times tg128 step-by-step versus chained on the
// reference model and re-checks the 128-token streams for bit equality at
// scale: the chained run needs 16 submissions instead of 128. Opt-in with
// TERNSHIFT_TEST_LFM3_VK_CHAIN_BENCH=1.
@(test)
test_lfm3_vk_chain_bench :: proc(t: ^testing.T) {
	if os.get_env_alloc(LFM3_VK_CHAIN_BENCH_GATE, context.temp_allocator) != "1" {
		return
	}
	ex: LFM3_Vk_Executor
	chain: LFM3_Vk_Chain
	if !chain_test_init(t, &ex, &chain, 1024, 512) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	defer lfm3_vk_chain_destroy(&ex, &chain)

	PROMPT :: 512
	DECODE :: 128
	prompt := make([]u32, PROMPT)
	defer delete(prompt)
	for &token, index in prompt {
		token = CHAIN_PROMPT_TOKENS[index % len(CHAIN_PROMPT_TOKENS)]
	}

	// Warm-up so the GPU leaves its idle DPM state before anything is timed.
	for _ in 0 ..< 2 {
		if _, ok := chain_test_prefill(t, &ex, prompt); !ok {
			return
		}
	}

	// Step-by-step reference: 128 individual single-token forwards.
	seed, ok := chain_test_prefill(t, &ex, prompt)
	if !ok {
		return
	}
	steps := make([]i32, DECODE)
	defer delete(steps)
	step_start := time.tick_now()
	token := seed
	for index in 0 ..< DECODE {
		next, step_err := lfm3_vk_forward_token_argmax(&ex, u32(token), PROMPT + index)
		if step_err != .None {
			testing.expectf(t, false, "step %d: %s", index, lfm3_vk_error_string(step_err))
			return
		}
		steps[index] = i32(next)
		token = i32(next)
	}
	step_seconds := time.duration_seconds(time.tick_since(step_start))

	// Chained: the same 128 greedy steps, re-prefilled over a fresh state.
	chain_seed, chain_ok := chain_test_prefill(t, &ex, prompt)
	if !chain_ok {
		return
	}
	testing.expectf(t, chain_seed == seed, "prefill not reproducible: %d vs %d", chain_seed, seed)
	chained := make([]i32, DECODE)
	defer delete(chained)
	chain_start := time.tick_now()
	generated, chain_err := lfm3_vk_forward_greedy_chain(&ex, &chain, seed, PROMPT, chained)
	if chain_err != .None {
		testing.expectf(t, false, "chain: %s", lfm3_vk_error_string(chain_err))
		return
	}
	chain_seconds := time.duration_seconds(time.tick_since(chain_start))
	testing.expectf(t, generated == DECODE, "chain generated %d of %d", generated, DECODE)
	if generated != DECODE {
		return
	}

	mismatches := 0
	for index in 0 ..< DECODE {
		if chained[index] != steps[index] {
			mismatches += 1
		}
	}
	step_rate := f64(DECODE) / step_seconds
	chain_rate := f64(DECODE) / chain_seconds
	fmt.printfln(
		"tg128 step-by-step: %.3f ms/tok (%.1f tok/s) | chained: %.3f ms/tok (%.1f tok/s) | %.2fx | tokens identical %d/%d",
		step_seconds * 1000.0 / f64(DECODE),
		step_rate,
		chain_seconds * 1000.0 / f64(DECODE),
		chain_rate,
		chain_rate / step_rate,
		DECODE - mismatches,
		DECODE,
	)
	testing.expectf(t, mismatches == 0, "128-token chain diverged at %d positions", mismatches)
	testing.expectf(t, chain_rate > 90.0, "chained tg128 %.2f tok/s", chain_rate)
}

// test_lfm3_vk_chain_balanced_depth_parity decodes the same 8 tokens with the
// Balanced chain depth (four chunks of two steps, each handing its last argmax
// to the next chunk through the host) and with one 8-step chunk, and demands
// the same stream.
@(test)
test_lfm3_vk_chain_balanced_depth_parity :: proc(t: ^testing.T) {
	ex: LFM3_Vk_Executor
	chain: LFM3_Vk_Chain
	if !chain_test_init(t, &ex, &chain) {
		return
	}
	defer lfm3_vk_destroy(&ex)
	defer lfm3_vk_chain_destroy(&ex, &chain)

	STEPS :: 8
	seed := i32(CHAIN_PROMPT_TOKENS[0])
	streams: [2][STEPS]i32
	depths := [2]int{lfm3_vk_chain_steps(.Balanced), LFM3_VK_CHAIN_MAX_STEPS}
	for depth, run in depths {
		if err := lfm3_vk_reset(&ex); err != .None {
			testing.expectf(t, false, "reset: %s", lfm3_vk_error_string(err))
			return
		}
		generated, err := lfm3_vk_forward_greedy_chain(&ex, &chain, seed, 0, streams[run][:], max_steps = depth)
		testing.expectf(t, err == .None, "chain depth %d: %s", depth, lfm3_vk_error_string(err))
		testing.expectf(t, generated == STEPS, "chain depth %d generated %d of %d", depth, generated, STEPS)
		if err != .None || generated != STEPS {
			return
		}
	}
	testing.expectf(t, streams[0] == streams[1], "depth %d %v vs depth %d %v", depths[0], streams[0], depths[1], streams[1])
}

// test_lfm3_vk_chain_steps_by_profile pins the per-profile chain depth: a
// Balanced submission stays short, Performance takes the deepest chain, and
// neither exceeds what the token sink and the recorder plan for.
@(test)
test_lfm3_vk_chain_steps_by_profile :: proc(t: ^testing.T) {
	balanced := lfm3_vk_chain_steps(.Balanced)
	performance := lfm3_vk_chain_steps(.Performance)
	testing.expect_value(t, balanced, LFM3_VK_CHAIN_BALANCED_STEPS)
	testing.expect_value(t, performance, LFM3_VK_CHAIN_MAX_STEPS)
	testing.expect(t, balanced >= 1 && balanced <= 2, "a balanced chain keeps submissions short")
	testing.expect(t, balanced < performance)
}

@(test)
test_lfm3_vk_chain_budget_uses_measured_token_time :: proc(t: ^testing.T) {
	balanced := vk.submit_policy(true)
	performance := vk.submit_policy(false)
	testing.expect_value(t, lfm3_vk_chain_budget_steps(8, 0, performance.target_ns), 1)
	testing.expect_value(t, lfm3_vk_chain_budget_steps(8, 14_500_000, performance.target_ns), 3)
	testing.expect_value(t, lfm3_vk_chain_budget_steps(8, 14_500_000, balanced.target_ns), 1)
	testing.expect_value(t, lfm3_vk_chain_budget_steps(8, 5_000_000, balanced.target_ns), 2)
	testing.expect_value(t, lfm3_vk_chain_budget_steps(8, 1_000_000, performance.target_ns), 8)
	testing.expect_value(t, lfm3_vk_chain_budget_steps(2, 1_000_000, performance.target_ns), 2)
	testing.expect_value(t, lfm3_vk_chain_budget_steps(8, 70_000_000, performance.target_ns), 1)
}

// test_lfm3_vk_chain_forward_rejects_unready checks the argument guards that
// run before any device work, so it needs no GPU.
@(test)
test_lfm3_vk_chain_forward_rejects_unready :: proc(t: ^testing.T) {
	ex: LFM3_Vk_Executor
	chain: LFM3_Vk_Chain
	out: [4]i32
	generated, err := lfm3_vk_forward_greedy_chain(&ex, &chain, 0, 0, out[:])
	testing.expect_value(t, err, LFM3_Vk_Error.Invalid_Argument)
	testing.expect_value(t, generated, 0)
	_, nil_err := lfm3_vk_forward_greedy_chain(nil, &chain, 0, 0, out[:])
	testing.expect_value(t, nil_err, LFM3_Vk_Error.Invalid_Argument)
}
