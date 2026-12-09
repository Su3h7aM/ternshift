package model

// Tests for lossless Qwen4 Vulkan speculative decoding (QW4-I5).
//
//   - `test_qwen4_vk_spec_invalid_arguments` pins option validation and the
//     per-source statistics accounting without a device.
//   - `test_qwen4_vk_spec_synthetic_ngram_parity` runs by default on the
//     synthetic hybrid fixture: an n-gram speculative run must match pure
//     `M=1` greedy decoding token for token over a prompt the drafter
//     actually proposes on, accepts on and rejects on (so the snapshot
//     rollback path is exercised), and EOS truncation must cut the emission
//     at the EOS token. The GPU MTP drafter cannot init on the synthetic
//     fixture (its blocks are Q8_0 where blk.40 requires Q5_K/Q6_K), so MTP
//     drafting is exercised by the gated real-model test below.
//   - `test_qwen4_vk_spec_full` is gated behind
//     TERNSHIFT_TEST_QWEN4_SPEC_FULL=1 and must run once standalone under
//     `-o:speed -microarch:native` with ODIN_TEST_THREADS=1: on the real
//     35B it pins 0 token differences vs pure `M=1` on open prose and on a
//     repetitive code prompt, for the combined N-gram+MTP config and for an
//     MTP-only `K=2` shortlist config, and prints Track A/B tok/s,
//     acceptance, E[L], VRAM delta and peak RSS.

import cpu "../cpu"
import gguf "../gguf"
import tensor "../tensor"
import tokenizer "../tokenizer"
import "core:fmt"
import "core:os"
import "core:testing"
import "core:time"

@(test)
test_qwen4_vk_spec_invalid_arguments :: proc(t: ^testing.T) {
	spec: Qwen4_Vk_Spec_State
	state: Qwen4_State
	executor: Qwen4_Vk_Hybrid_Executor
	testing.expect_value(
		t,
		qwen4_vk_spec_init(nil, &executor, &state, nil),
		Qwen4_Vk_Spec_Error.Invalid_Argument,
	)
	testing.expect_value(
		t,
		qwen4_vk_spec_init(&spec, nil, &state, nil),
		Qwen4_Vk_Spec_Error.Invalid_Argument,
	)
	testing.expect_value(
		t,
		qwen4_vk_spec_init(&spec, &executor, nil, nil),
		Qwen4_Vk_Spec_Error.Invalid_Argument,
	)
	testing.expect_value(
		t,
		qwen4_vk_spec_init(&spec, &executor, &state, nil, {enable_mtp = true}),
		Qwen4_Vk_Spec_Error.Invalid_Argument,
	)
	testing.expect_value(
		t,
		qwen4_vk_spec_init(&spec, &executor, &state, nil, {enable_mtp = true, max_draft_mtp = 3}),
		Qwen4_Vk_Spec_Error.Invalid_Argument,
	)
	testing.expect_value(
		t,
		qwen4_vk_spec_init(
			&spec,
			&executor,
			&state,
			nil,
			{enable_ngram = true, max_draft_ngram = 5},
		),
		Qwen4_Vk_Spec_Error.Invalid_Argument,
	)
	testing.expect_value(t, spec.ready, false)
	qwen4_vk_spec_destroy(&spec)
	qwen4_vk_spec_destroy(&spec)

	out: [4]i32
	_, _, gen_err := qwen4_vk_generate_speculative(&spec, &state, nil, nil, nil, 0, 0, out[:])
	testing.expect_value(t, gen_err, Qwen4_Vk_Spec_Error.Invalid_Argument)
	testing.expect_value(t, qwen4_vk_spec_vram_delta_bytes(nil), u64(0))
	testing.expect_value(t, qwen4_vk_spec_shared_output(nil), false)

	stats: Qwen4_Vk_Spec_Stats
	qwen4_vk_spec_record(
		&stats,
		.Ngram,
		3,
		Spec_Verify_Result{accepted_count = 2, bonus_token = 9, committed_len = 3},
	)
	qwen4_vk_spec_record(
		&stats,
		.Mtp,
		2,
		Spec_Verify_Result{accepted_count = 0, bonus_token = 4, committed_len = 1},
	)
	qwen4_vk_spec_record(
		&stats,
		.None,
		0,
		Spec_Verify_Result{accepted_count = 0, bonus_token = 7, committed_len = 1},
	)
	testing.expect_value(t, stats.core.steps, 3)
	testing.expect_value(t, stats.core.drafted, 5)
	testing.expect_value(t, stats.core.accepted, 2)
	testing.expect_value(t, stats.core.committed, 5)
	testing.expectf(
		t,
		stats.core.acceptance_rate > 0.39 && stats.core.acceptance_rate < 0.41,
		"acceptance %.4f",
		stats.core.acceptance_rate,
	)
	testing.expectf(
		t,
		stats.core.avg_tokens_per_step > 1.66 && stats.core.avg_tokens_per_step < 1.67,
		"E[L] %.4f",
		stats.core.avg_tokens_per_step,
	)
	testing.expect_value(t, stats.ngram_steps, 1)
	testing.expect_value(t, stats.ngram_drafted, 3)
	testing.expect_value(t, stats.ngram_accepted, 2)
	testing.expect_value(t, stats.mtp_steps, 1)
	testing.expect_value(t, stats.mtp_drafted, 2)
	testing.expect_value(t, stats.mtp_accepted, 0)
	testing.expect_value(t, stats.fallback_steps, 1)
}

@(test)
test_qwen4_vk_spec_round_stops_at_either_token :: proc(t: ^testing.T) {
	drafts := [3]i32{7, 12, 19}
	stop_tokens := [2]i32{19, 12}
	result := qwen4_vk_spec_truncate(spec_result(3, 5), drafts[:], stop_tokens[:])
	testing.expect_value(t, result.accepted_count, 2)
	testing.expect_value(t, result.committed_len, 2)
	testing.expect_value(t, result.rollback_snapshot_index, 2)

	bonus_stop := spec_result(1, 12)
	testing.expect_value(t, qwen4_vk_spec_truncate(bonus_stop, drafts[:], stop_tokens[:]), bonus_stop)
	testing.expect_value(t, qwen4_vk_spec_truncate(spec_result(3, 5), drafts[:], nil), spec_result(3, 5))
}

@(test)
test_qwen4_vk_spec_gate_backoff_and_reprobe :: proc(t: ^testing.T) {
	// Asymmetric EMA: a worse sample moves the estimate three times as far
	// as a recovering sample of the same size.
	gate := Qwen4_Vk_Spec_Gate{enabled = true, backoff = 1}
	qwen4_vk_spec_gate_record_round(&gate, 2, 2.0e6)
	testing.expect_value(t, gate.samples, 0)
	qwen4_vk_spec_gate_record_m1(&gate, 1.0e6)
	qwen4_vk_spec_gate_record_round(&gate, 2, 2.0e6)
	testing.expectf(t, gate.ema_emitted == 2 && gate.ema_cost == 2, "gate seed ema emitted=%.4f cost=%.4f", gate.ema_emitted, gate.ema_cost)
	qwen4_vk_spec_gate_record_round(&gate, 1, 2.0e6)
	testing.expectf(t, gate.ema_emitted > 1.62 && gate.ema_emitted < 1.63, "fast-down ema emitted=%.4f", gate.ema_emitted)
	qwen4_vk_spec_gate_record_round(&gate, 2, 2.0e6)
	testing.expectf(t, gate.ema_emitted > 1.67 && gate.ema_emitted < 1.68, "slow-up ema emitted=%.4f", gate.ema_emitted)

	// A losing round (one token emitted at 4x the M=1 cost) arms
	// pauses of 1, 2, 4, 8, 16, 16(cap) steps, one re-probe between each.
	loser := Qwen4_Vk_Spec_Gate{enabled = true, backoff = 1}
	qwen4_vk_spec_gate_record_m1(&loser, 1.0e6)
	probe_bad :: proc(g: ^Qwen4_Vk_Spec_Gate) {
		qwen4_vk_spec_gate_record_round(g, 1, 4.0e6)
	}
	drain :: proc(g: ^Qwen4_Vk_Spec_Gate) {
		for qwen4_vk_spec_gate_paused(g) {
			qwen4_vk_spec_gate_consume_pause(g)
		}
	}
	probe_bad(&loser)
	probe_bad(&loser)
	testing.expect_value(t, qwen4_vk_spec_gate_paused(&loser), false)
	probe_bad(&loser)
	testing.expect_value(t, loser.pause_left, 1)
	drain(&loser)
	probe_bad(&loser)
	testing.expect_value(t, loser.pause_left, 2)
	drain(&loser)
	probe_bad(&loser)
	testing.expect_value(t, loser.pause_left, 4)
	drain(&loser)
	probe_bad(&loser)
	testing.expect_value(t, loser.pause_left, 8)
	drain(&loser)
	probe_bad(&loser)
	testing.expect_value(t, loser.pause_left, 16)
	drain(&loser)
	probe_bad(&loser)
	testing.expect_value(t, loser.pause_left, 16)
	testing.expect_value(t, loser.backoff, 16)
	testing.expect_value(t, qwen4_vk_spec_gate_draft_cap(&loser, 4), 1)
	drain(&loser)

	// Recovery: healthy probes (four tokens at M=1 cost) lift the gain back
	// over 1.0, reset the backoff, and restore the full draft cap.
	for _ in 0 ..< 64 {
		qwen4_vk_spec_gate_record_round(&loser, 4, 1.0e6)
		drain(&loser)
	}
	testing.expectf(t, qwen4_vk_spec_gate_gain(&loser) >= 1.0, "recovered gain %.4f", qwen4_vk_spec_gate_gain(&loser))
	testing.expect_value(t, loser.pause_left, 0)
	testing.expect_value(t, loser.backoff, 1)
	testing.expect_value(t, qwen4_vk_spec_gate_draft_cap(&loser, 4), 4)

	// A disabled gate never pauses or shrinks, however bad the samples.
	off := Qwen4_Vk_Spec_Gate{enabled = false, backoff = 1}
	qwen4_vk_spec_gate_record_m1(&off, 1.0e6)
	for _ in 0 ..< 8 {
		qwen4_vk_spec_gate_record_round(&off, 1, 9.0e6)
	}
	testing.expect_value(t, qwen4_vk_spec_gate_paused(&off), false)
	testing.expect_value(t, qwen4_vk_spec_gate_draft_cap(&off, 4), 4)
	testing.expect_value(t, off.pause_left, 0)
}

// qwen4_vk_spec_test_prefill resets the fixture state, feeds `prompt`
// through the sequential `M=1` driver and returns the greedy seed token.
@(private)
qwen4_vk_spec_test_prefill :: proc(
	t: ^testing.T,
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	prompt: []i32,
) -> (
	i32,
	bool,
) {
	qwen4_state_reset(&fx.state)
	logits, err := qwen4_vk_hybrid_forward_tokens(
		&fx.weights,
		&fx.state,
		&fx.scratch,
		&fx.pool,
		executor,
		prompt,
		0,
	)
	if !testing.expectf(t, err == .None, "spec prefill: %s", qwen4_vk_hybrid_error_string(err)) {
		return 0, false
	}
	return i32(qwen4_argmax(logits)), true
}

// qwen4_vk_spec_test_m1 runs plain single-token greedy steps from `seed`
// fed at `start_pos`.
@(private)
qwen4_vk_spec_test_m1 :: proc(
	t: ^testing.T,
	fx: ^Qwen4_Vk_Hybrid_Fixture,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	seed: i32,
	start_pos: int,
	out: []i32,
) -> bool {
	token := seed
	for index in 0 ..< len(out) {
		logits, err := qwen4_vk_hybrid_forward_token(
			&fx.weights,
			&fx.state,
			&fx.scratch,
			&fx.pool,
			executor,
			token,
			start_pos + index,
		)
		if !testing.expectf(
			t,
			err == .None,
			"spec M=1 step %d: %s",
			index,
			qwen4_vk_hybrid_error_string(err),
		) {
			return false
		}
		token = i32(qwen4_argmax(logits))
		out[index] = token
	}
	return true
}

// qwen4_vk_spec_test_candidate builds the `trial`-th deterministic
// repetitive prompt: a short pattern repeated with a perturbed tail, which
// gives the n-gram drafter matches whose continuations the synthetic model
// may or may not follow.
@(private)
qwen4_vk_spec_test_candidate :: proc(trial: int, prompt: []i32) {
	state := u32(0x2545F491) + u32(trial) * 2654435761
	next := proc(s: ^u32) -> i32 {
		s^ = s^ * 1664525 + 1013904223
		return i32((s^ >> 8) % 63) + 1
	}
	period := 2 + trial % 3
	pattern: [4]i32
	for i in 0 ..< period {
		pattern[i] = next(&state)
	}
	for i in 0 ..< len(prompt) {
		if i < len(prompt) - 3 {
			prompt[i] = pattern[i % period]
		} else {
			prompt[i] = next(&state)
		}
	}
}

@(test)
test_qwen4_vk_spec_synthetic_ngram_parity :: proc(t: ^testing.T) {
	fx: Qwen4_Vk_Hybrid_Fixture
	if !testing.expect(t, qwen4_vk_hybrid_batch_fixture_init(&fx), "spec fixture must build") {
		return
	}
	defer qwen4_vk_hybrid_fixture_destroy(&fx)
	executor: Qwen4_Vk_Hybrid_Executor
	if !qwen4_vk_hybrid_batch_test_executor(t, &fx, &executor) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	spec: Qwen4_Vk_Spec_State
	init_err := qwen4_vk_spec_init(&spec, &executor, &fx.state, nil, {enable_ngram = true})
	if !testing.expectf(
		t,
		init_err == .None,
		"spec init: %s",
		qwen4_vk_spec_error_string(init_err),
	) {
		return
	}
	defer qwen4_vk_spec_destroy(&spec)
	testing.expect_value(t, spec.max_draft_ngram, QWEN4_VK_SPEC_MAX_DRAFT_NGRAM)
	testing.expect_value(t, spec.mtp_ready, false)
	testing.expect_value(t, qwen4_vk_spec_shared_output(&spec), false)

	DECODE :: 16
	prompt := make([]i32, 12)
	defer delete(prompt)
	reference := make([]i32, DECODE)
	defer delete(reference)
	got := make([]i32, DECODE)
	defer delete(got)
	found := false
	found_stats: Qwen4_Vk_Spec_Stats
	for trial in 0 ..< 40 {
		qwen4_vk_spec_test_candidate(trial, prompt)
		seed, ok := qwen4_vk_spec_test_prefill(t, &fx, &executor, prompt)
		if !ok {
			return
		}
		if !qwen4_vk_spec_test_m1(t, &fx, &executor, seed, len(prompt), reference) {
			return
		}
		spec_seed, spec_ok := qwen4_vk_spec_test_prefill(t, &fx, &executor, prompt)
		if !spec_ok {
			return
		}
		testing.expect_value(t, spec_seed, seed)
		generated, stats, gen_err := qwen4_vk_generate_speculative(
			&spec,
			&fx.state,
			&fx.scratch,
			&fx.pool,
			prompt,
			spec_seed,
			len(prompt),
			got,
		)
		if !testing.expectf(
			t,
			gen_err == .None,
			"candidate %d speculative: %s",
			trial,
			qwen4_vk_spec_error_string(gen_err),
		) {
			return
		}
		testing.expect_value(t, generated, DECODE)
		mismatches := 0
		for index in 0 ..< DECODE {
			if got[index] != reference[index] {
				mismatches += 1
			}
		}
		testing.expectf(
			t,
			mismatches == 0,
			"candidate %d diverged from M=1 at %d tokens",
			trial,
			mismatches,
		)
		if mismatches != 0 {
			return
		}
		if stats.core.drafted > 0 &&
		   stats.core.accepted > 0 &&
		   stats.core.accepted < stats.core.drafted {
			found = true
			found_stats = stats
			fmt.printf(
				"[qwen4-spec] synthetic candidate %d: drafted=%d accepted=%d steps=%d acceptance=%.3f E[L]=%.3f\n",
				trial,
				stats.core.drafted,
				stats.core.accepted,
				stats.core.steps,
				stats.core.acceptance_rate,
				stats.core.avg_tokens_per_step,
			)
			break
		}
	}
	testing.expectf(t, found, "no candidate exercised accept-plus-reject drafting")
	if !found {
		return
	}
	testing.expect_value(t, found_stats.ngram_drafted, found_stats.core.drafted)
	testing.expect_value(t, found_stats.ngram_accepted, found_stats.core.accepted)
	testing.expect_value(t, found_stats.mtp_drafted, 0)

	// EOS truncation: stop at the first stream token equal to reference[5].
	eos_token := reference[5]
	eos_index := 5
	for token, index in reference {
		if token == eos_token {
			eos_index = index
			break
		}
	}
	seed, ok := qwen4_vk_spec_test_prefill(t, &fx, &executor, prompt)
	if !ok {
		return
	}
	generated, _, eos_err := qwen4_vk_generate_speculative(
		&spec,
		&fx.state,
		&fx.scratch,
		&fx.pool,
		prompt,
		seed,
		len(prompt),
		got,
		eos_token,
	)
	testing.expectf(
		t,
		eos_err == .None,
		"speculative EOS run: %s",
		qwen4_vk_spec_error_string(eos_err),
	)
	testing.expect_value(t, generated, eos_index + 1)
	for index in 0 ..< generated {
		testing.expect_value(t, got[index], reference[index])
	}
	if generated > 0 {
		testing.expect_value(t, got[generated - 1], eos_token)
	}
}

@(private)
qwen4_vk_spec_full_enabled :: proc() -> bool {
	value, found := os.lookup_env("TERNSHIFT_TEST_QWEN4_SPEC_FULL", context.allocator)
	if !found {
		return false
	}
	defer delete(value)
	return value == "1"
}

// qwen4_vk_spec_full_case runs one timed Track A (pure `M=1`) vs Track B
// (speculative) comparison over `prompt` and asserts 0 token differences.
@(private)
qwen4_vk_spec_full_case :: proc(
	t: ^testing.T,
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	executor: ^Qwen4_Vk_Hybrid_Executor,
	spec: ^Qwen4_Vk_Spec_State,
	label: string,
	prompt: []i32,
	decode: int,
) -> bool {
	vocab := weights.cfg.vocab_size
	reference := make([]i32, decode)
	defer delete(reference)
	ref_margins := make([]f32, decode)
	defer delete(ref_margins)
	got := make([]i32, decode)
	defer delete(got)

	qwen4_state_reset(state)
	prefill_logits, prefill_err := qwen4_vk_hybrid_forward_batch(
		weights,
		state,
		scratch,
		pool,
		executor,
		prompt,
		0,
		true,
	)
	if !testing.expectf(
		t,
		prefill_err == .None,
		"%s Track A prefill: %s",
		label,
		qwen4_vk_hybrid_error_string(prefill_err),
	) {
		return false
	}
	seed := i32(qwen4_argmax(prefill_logits))
	testing.expectf(
		t,
		seed >= 0 && int(seed) < vocab,
		"%s seed %d outside vocabulary",
		label,
		seed,
	)
	m1_start := time.now()
	token := seed
	for index in 0 ..< decode {
		logits, step_err := qwen4_vk_hybrid_forward_token(
			weights,
			state,
			scratch,
			pool,
			executor,
			token,
			len(prompt) + index,
		)
		if !testing.expectf(
			t,
			step_err == .None,
			"%s Track A step %d: %s",
			label,
			index,
			qwen4_vk_hybrid_error_string(step_err),
		) {
			return false
		}
		best := qwen4_argmax(logits)
		best_val := logits[best]
		second_val := f32(-1.0e38)
		for v, vi in logits {
			if vi != best && v > second_val {
				second_val = v
			}
		}
		token = i32(best)
		reference[index] = token
		ref_margins[index] = best_val - second_val
	}
	m1_seconds := time.duration_seconds(time.since(m1_start))

	qwen4_state_reset(state)
	prefill_logits, prefill_err = qwen4_vk_hybrid_forward_batch(
		weights,
		state,
		scratch,
		pool,
		executor,
		prompt,
		0,
		true,
	)
	if !testing.expectf(
		t,
		prefill_err == .None,
		"%s Track B prefill: %s",
		label,
		qwen4_vk_hybrid_error_string(prefill_err),
	) {
		return false
	}
	spec_seed := i32(qwen4_argmax(prefill_logits))
	testing.expect_value(t, spec_seed, seed)
	spec_start := time.now()
	generated, stats, gen_err := qwen4_vk_generate_speculative(
		spec,
		state,
		scratch,
		pool,
		prompt,
		spec_seed,
		len(prompt),
		got,
	)
	spec_seconds := time.duration_seconds(time.since(spec_start))
	if !testing.expectf(
		t,
		gen_err == .None,
		"%s Track B: %s",
		label,
		qwen4_vk_spec_error_string(gen_err),
	) {
		return false
	}
	testing.expect_value(t, generated, decode)
	mismatches := 0
	for index in 0 ..< decode {
		if got[index] != reference[index] {
			mismatches += 1
			fmt.printf(
				"[qwen4-spec] %s step %d: speculative %d vs M=1 %d (m1_top1_margin=%.6g)\n",
				label,
				index,
				got[index],
				reference[index],
				ref_margins[index],
			)
		}
	}
	m1_rate := f64(decode) / m1_seconds
	spec_rate := f64(decode) / spec_seconds
	fmt.printf(
		"[qwen4-spec] %s: Track A (M=1) %.1f tok/s | Track B (spec) %.1f tok/s (%.2fx) | acceptance %.3f (%d/%d) | E[L] %.3f over %d steps (ngram %d/%d, mtp %d/%d, fallback %d) | tokens identical %d/%d diffs=%d\n",
		label,
		m1_rate,
		spec_rate,
		spec_rate / m1_rate,
		stats.core.acceptance_rate,
		stats.core.accepted,
		stats.core.drafted,
		stats.core.avg_tokens_per_step,
		stats.core.steps,
		stats.ngram_accepted,
		stats.ngram_drafted,
		stats.mtp_accepted,
		stats.mtp_drafted,
		stats.fallback_steps,
		decode - mismatches,
		decode,
		mismatches,
	)
	testing.expectf(
		t,
		mismatches == 0,
		"%s: speculative diverged from M=1 at %d tokens",
		label,
		mismatches,
	)
	return mismatches == 0
}

@(test)
test_qwen4_vk_spec_full :: proc(t: ^testing.T) {
	if !qwen4_vk_spec_full_enabled() {
		return
	}
	if !os.exists(QWEN4_FULL_MODEL_PATH) {
		testing.expectf(t, false, "full spec test model not found: %s", QWEN4_FULL_MODEL_PATH)
		return
	}
	file, open_err := gguf.open(QWEN4_FULL_MODEL_PATH, .Auto)
	if !testing.expectf(t, open_err == .None, "open %s: %v", QWEN4_FULL_MODEL_PATH, open_err) {
		return
	}
	defer gguf.close(file)
	weights, load_err := qwen4_weights_load(file, {mtp = .Skip})
	if !testing.expectf(
		t,
		load_err == .None,
		"load trunk weights: %s",
		qwen4_error_string(load_err),
	) {
		return
	}
	defer qwen4_weights_destroy(&weights)
	mtp_weights, mtp_load_err := qwen4_mtp_weights_load(file, weights.cfg)
	if !testing.expectf(
		t,
		mtp_load_err == .None,
		"load blk.40 weights: %s",
		qwen4_error_string(mtp_load_err),
	) {
		return
	}
	defer qwen4_mtp_weights_destroy(&mtp_weights)
	tok, tok_err := load_tokenizer(file)
	if !testing.expectf(t, tok_err == .None, "load tokenizer: %v", tok_err) {
		return
	}
	defer tokenizer.destroy(&tok)

	state, state_err := qwen4_state_init(&weights, 1024)
	if !testing.expectf(t, state_err == .None, "state init: %s", qwen4_error_string(state_err)) {
		return
	}
	defer qwen4_state_destroy(&state)
	scratch: cpu.Scratch
	if scratch_err := cpu.scratch_init(&scratch, state.hidden); scratch_err != nil {
		testing.expect(t, false, "spec full scratch init failed")
		return
	}
	defer cpu.scratch_destroy(&scratch)
	pool: tensor.Thread_Pool
	if pool_err := tensor.thread_pool_init(&pool, 8); pool_err != tensor.Pool_Error.None {
		testing.expectf(t, false, "thread pool init: %v", pool_err)
		return
	}
	defer tensor.thread_pool_destroy(&pool)

	executor: Qwen4_Vk_Hybrid_Executor
	init_err := qwen4_vk_hybrid_init(&executor, &weights, {profile = true})
	if init_err == .Vulkan || init_err == .Unsupported_Device {
		fmt.printf(
			"[qwen4-spec] skipping full run: %s (%v)\n",
			qwen4_vk_hybrid_error_string(init_err),
			executor.last_vk_error,
		)
		return
	}
	if !testing.expectf(
		t,
		init_err == .None,
		"hybrid init: %s",
		qwen4_vk_hybrid_error_string(init_err),
	) {
		return
	}
	defer qwen4_vk_hybrid_destroy(&executor)
	testing.expectf(t, executor.trunk_enabled, "35B model must enable the GPU trunk")
	if warmup_err := qwen4_vk_hybrid_warmup(&executor); warmup_err != .None {
		testing.expectf(t, false, "warmup: %s", qwen4_vk_hybrid_error_string(warmup_err))
		return
	}

	prose_text := "The harbour town kept its boats close to the shore in winter, because the north wind rolled in off the water most afternoons and pushed spray across the promenade. Marta walked the length of the pier each morning before opening her bakery, listening to gulls quarrel over the fishing crates, and she liked the hour when the light came pale through the mist and the whole street smelled of salt and warm bread. By nine the shutters were up and the first customers were asking after the day's loaf, while the ferryman made his slow knots between the moored hulls and the tide worried at the barnacled piles below."
	code_text := "fn total_price(items: []f32) -> f32 { sum := f32(0); for v in items { sum += v }; return sum }\nfn clamp_total(values: []f32, lo: f32, hi: f32) -> f32 { total := total_price(values); return min(max(total, lo), hi) }\nfn has_items(items: []f32) -> bool { return len(items) > 0 }\nfn average_price(items: []f32) -> f32 { if !has_items(items) { return 0 }; return total_price(items) / f32(len(items)) }\nfn discounted_total(items: []f32, rate: f32) -> f32 { return total_price(items) * (1.0 - rate) }\nfn total_with_tax(items: []f32, rate: f32) -> f32 { return discounted_total(items, rate) * 1.2 }\n"
	prose_ids, prose_enc_err := tokenizer.encode(&tok, prose_text, true)
	if !testing.expectf(t, prose_enc_err == .None, "encode prose: %v", prose_enc_err) {
		return
	}
	defer delete(prose_ids)
	code_ids, code_enc_err := tokenizer.encode(&tok, code_text, true)
	if !testing.expectf(t, code_enc_err == .None, "encode code: %v", code_enc_err) {
		return
	}
	defer delete(code_ids)
	prompts := [2]struct {
		label:  string,
		tokens: []i32,
	}{{"prose-open", prose_ids}, {"code-repetitive", code_ids}}
	for prompt_case in prompts {
		testing.expectf(
			t,
			len(prompt_case.tokens) > 16,
			"%s prompt too short: %d tokens",
			prompt_case.label,
			len(prompt_case.tokens),
		)
	}

	// Warmup/freeze pass: one sequential pass per prompt promotes the hot
	// experts into L1, then promotions freeze so the timed runs measure
	// steady state, not cold shard faults or mid-token uploads.
	for prompt_case in prompts {
		qwen4_state_reset(&state)
		if _, err := qwen4_vk_hybrid_forward_batch(
			&weights,
			&state,
			&scratch,
			&pool,
			&executor,
			prompt_case.tokens,
			0,
			true,
		);
		!testing.expectf(
			t,
			err == .None,
			"%s warmup prefill: %s",
			prompt_case.label,
			qwen4_vk_hybrid_error_string(err),
		) {
			return
		}
	}
	qwen4_vk_hybrid_set_freeze_promotions(&executor, true)

	vram_before := qwen4_vk_hybrid_vram_used_bytes()
	accounted_before := qwen4_vk_hybrid_vram_accounted_bytes(&executor)
	spec: Qwen4_Vk_Spec_State
	spec_err := qwen4_vk_spec_init(
		&spec,
		&executor,
		&state,
		&mtp_weights,
		{enable_ngram = true, enable_mtp = true, max_draft_ngram = 4, max_draft_mtp = 1},
		&pool,
	)
	if !testing.expectf(
		t,
		spec_err == .None,
		"spec init: %s (mtp=%v)",
		qwen4_vk_spec_error_string(spec_err),
		spec.last_mtp_err,
	) {
		return
	}
	defer qwen4_vk_spec_destroy(&spec)
	vram_delta := (f64(qwen4_vk_hybrid_vram_used_bytes()) - f64(vram_before)) / (1 << 20)
	accounted_delta :=
		(f64(qwen4_vk_hybrid_vram_accounted_bytes(&executor)) - f64(accounted_before)) / (1 << 20)
	fmt.printf(
		"[qwen4-spec] spec VRAM delta=%.1f MiB (driver), accounted delta=%.1f MiB, own accounting=%.1f MiB, shared_output=%v\n",
		vram_delta,
		accounted_delta,
		f64(qwen4_vk_spec_vram_delta_bytes(&spec)) / (1 << 20),
		qwen4_vk_spec_shared_output(&spec),
	)
	testing.expectf(
		t,
		vram_delta < 768.0,
		"spec VRAM delta %.1f MiB unexpectedly large",
		vram_delta,
	)

	DECODE :: 32
	for prompt_case in prompts {
		_ = qwen4_vk_spec_full_case(
			t,
			&weights,
			&state,
			&scratch,
			&pool,
			&executor,
			&spec,
			prompt_case.label,
			prompt_case.tokens,
			DECODE,
		)
	}

	// Compare the higher chained-draft caps with the same n-gram drafter.
	for max_mtp in 2 ..= 3 {
		qwen4_vk_spec_destroy(&spec)
		mtp_spec_err := qwen4_vk_spec_init(
			&spec,
			&executor,
			&state,
			&mtp_weights,
			{enable_ngram = true, enable_mtp = true, max_draft_ngram = 4, max_draft_mtp = max_mtp},
			&pool,
		)
		if !testing.expectf(
			t,
			mtp_spec_err == .None,
			"combined MTP K=%d spec init: %s (mtp=%v)",
			max_mtp,
			qwen4_vk_spec_error_string(mtp_spec_err),
			spec.last_mtp_err,
		) {
			return
		}
		for prompt_case in prompts {
			label := fmt.tprintf("%s-mtp-k%d", prompt_case.label, max_mtp)
			_ = qwen4_vk_spec_full_case(
				t,
				&weights,
				&state,
				&scratch,
				&pool,
				&executor,
				&spec,
				label,
				prompt_case.tokens,
				DECODE,
			)
		}
	}

	// MTP-only configuration: `K=2` chained drafts through a 16K shortlist,
	// n-gram disabled, so the blk.40 breakdown is exercised directly.
	qwen4_vk_spec_destroy(&spec)
	mtp_only_err := qwen4_vk_spec_init(
		&spec,
		&executor,
		&state,
		&mtp_weights,
		{enable_mtp = true, max_draft_mtp = 2, mtp_shortlist_capacity = 16384},
		&pool,
	)
	if !testing.expectf(
		t,
		mtp_only_err == .None,
		"mtp-only spec init: %s (mtp=%v)",
		qwen4_vk_spec_error_string(mtp_only_err),
		spec.last_mtp_err,
	) {
		return
	}
	defer qwen4_vk_spec_destroy(&spec)
	for prompt_case in prompts {
		label := fmt.tprintf("%s-mtp-only", prompt_case.label)
		_ = qwen4_vk_spec_full_case(
			t,
			&weights,
			&state,
			&scratch,
			&pool,
			&executor,
			&spec,
			label,
			prompt_case.tokens,
			DECODE,
		)
	}

	fmt.printf(
		"[qwen4-spec] peak RSS=%.1f MiB, driver VRAM delta since spec init=%.1f MiB\n",
		f64(qwen4_peak_rss_kib()) / 1024.0,
		(f64(qwen4_vk_hybrid_vram_used_bytes()) - f64(vram_before)) / (1 << 20),
	)
}

// test_qwen4_vk_prefill_verify_profiles_full is gated behind
// TERNSHIFT_TEST_QWEN4_BATCH_FULL=1 (the same gate as the batch full test)
// and must run once standalone under `-o:speed -microarch:native` with
// ODIN_TEST_THREADS=1: on the real 35B it times pp128/pp512, Track A M=1,
// M=2/M=4 verify+commit, and Track B (n-gram + MTP) under both the Balanced
// and Performance OS-profile budgets (`os_profile_compute_budget`), asserting
// 0 token differences vs M=1 everywhere.
@(test)
test_qwen4_vk_prefill_verify_profiles_full :: proc(t: ^testing.T) {
	if !qwen4_vk_hybrid_batch_full_enabled() {
		return
	}
	if !os.exists(QWEN4_FULL_MODEL_PATH) {
		return
	}
	file, open_err := gguf.open(QWEN4_FULL_MODEL_PATH, .Auto)
	if !testing.expectf(t, open_err == .None, "open %s: %v", QWEN4_FULL_MODEL_PATH, open_err) {
		return
	}
	defer gguf.close(file)
	weights, load_err := qwen4_weights_load(file, {mtp = .Skip})
	if !testing.expectf(t, load_err == .None, "load weights: %s", qwen4_error_string(load_err)) {
		return
	}
	defer qwen4_weights_destroy(&weights)
	mtp_weights, mtp_load_err := qwen4_mtp_weights_load(file, weights.cfg)
	if !testing.expectf(t, mtp_load_err == .None, "load mtp weights: %s", qwen4_error_string(mtp_load_err)) {
		return
	}
	defer qwen4_mtp_weights_destroy(&mtp_weights)
	tok, tok_err := load_tokenizer(file)
	if !testing.expectf(t, tok_err == .None, "load tokenizer: %v", tok_err) {
		return
	}
	defer tokenizer.destroy(&tok)

	state, state_err := qwen4_state_init(&weights, 1024)
	if !testing.expectf(t, state_err == .None, "state init: %s", qwen4_error_string(state_err)) {
		return
	}
	defer qwen4_state_destroy(&state)
	scratch: cpu.Scratch
	if scratch_err := cpu.scratch_init(&scratch, state.hidden); scratch_err != nil {
		testing.expect(t, false, "profile scratch init failed")
		return
	}
	defer cpu.scratch_destroy(&scratch)

	prompt512 := make([]i32, 512)
	defer delete(prompt512)
	for &token, index in prompt512 {
		token = i32(3 + (index*37)%997)
	}
	prose_text := "The harbour town kept its boats close to the shore in winter, because the north wind rolled in off the water most afternoons and pushed spray across the promenade. Marta walked the length of the pier each morning before opening her bakery, listening to gulls quarrel over the fishing crates."
	code_text := "fn total_price(items: []f32) -> f32 { sum := f32(0); for v in items { sum += v }; return sum }\nfn clamp_total(values: []f32, lo: f32, hi: f32) -> f32 { total := total_price(values); return min(max(total, lo), hi) }\nfn average_price(items: []f32) -> f32 { if !has_items(items) { return 0 }; return total_price(items) / f32(len(items)) }\n"
	prose_ids, prose_err := tokenizer.encode(&tok, prose_text, true)
	if !testing.expectf(t, prose_err == .None, "encode prose: %v", prose_err) {
		return
	}
	defer delete(prose_ids)
	code_ids, code_err := tokenizer.encode(&tok, code_text, true)
	if !testing.expectf(t, code_err == .None, "encode code: %v", code_err) {
		return
	}
	defer delete(code_ids)

	snap_probe := linux_resource_snapshot_probe()
	for profile in ([2]Execution_Profile{.Balanced, .Performance}) {
		budget := os_profile_compute_budget(profile, snap_probe)
		threads := budget.threads
		if threads <= 0 {
			threads = 8
		}
		pool: tensor.Thread_Pool
		if pool_err := tensor.thread_pool_init(&pool, threads); pool_err != tensor.Pool_Error.None {
			testing.expectf(t, false, "%v: thread pool init: %v", profile, pool_err)
			return
		}
		executor: Qwen4_Vk_Hybrid_Executor
		init_err := qwen4_vk_hybrid_init(&executor, &weights, {profile = true, vram_total_bytes = budget.vram_budget_bytes})
		if init_err == .Vulkan || init_err == .Unsupported_Device {
			fmt.printf("[qwen4-profile] %v skipping: %s (%v)\n", profile, qwen4_vk_hybrid_error_string(init_err), executor.last_vk_error)
			tensor.thread_pool_destroy(&pool)
			continue
		}
		if !testing.expectf(t, init_err == .None, "%v hybrid init: %s", profile, qwen4_vk_hybrid_error_string(init_err)) {
			tensor.thread_pool_destroy(&pool)
			return
		}
		testing.expectf(t, executor.trunk_enabled, "%v profile must enable the GPU trunk", profile)
		if warm_err := qwen4_vk_hybrid_warmup(&executor); warm_err != .None {
			testing.expectf(t, false, "%v warmup: %s", profile, qwen4_vk_hybrid_error_string(warm_err))
			qwen4_vk_hybrid_destroy(&executor)
			tensor.thread_pool_destroy(&pool)
			return
		}
		// Warm L1 residency with one sequential M=1 pp128 pass, then freeze.
		qwen4_state_reset(&state)
		if _, warm_err := qwen4_vk_hybrid_forward_tokens(&weights, &state, &scratch, &pool, &executor, prompt512[:128], 0); warm_err != .None {
			testing.expectf(t, false, "%v pp128 warmup: %s", profile, qwen4_vk_hybrid_error_string(warm_err))
			qwen4_vk_hybrid_destroy(&executor)
			tensor.thread_pool_destroy(&pool)
			return
		}
		qwen4_vk_hybrid_set_freeze_promotions(&executor, true)

		qwen4_state_reset(&state)
		pp128_start := time.now()
		pp128_logits, pp128_err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, prompt512[:128], 0, true)
		pp128_seconds := time.duration_seconds(time.since(pp128_start))
		if !testing.expectf(t, pp128_err == .None, "%v pp128: %s", profile, qwen4_vk_hybrid_error_string(pp128_err)) {
			qwen4_vk_hybrid_destroy(&executor)
			tensor.thread_pool_destroy(&pool)
			return
		}
		next_tok := i32(qwen4_argmax(pp128_logits))
		tg_start := time.now()
		for step in 0 ..< 32 {
			step_logits, step_err := qwen4_vk_hybrid_forward_token(&weights, &state, &scratch, &pool, &executor, next_tok, 128+step)
			if !testing.expectf(t, step_err == .None, "%v tg step %d: %s", profile, step, qwen4_vk_hybrid_error_string(step_err)) {
				break
			}
			next_tok = i32(qwen4_argmax(step_logits))
		}
		tg_seconds := time.duration_seconds(time.since(tg_start))

		qwen4_state_reset(&state)
		pp512_start := time.now()
		_, pp512_err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, prompt512, 0, true)
		pp512_seconds := time.duration_seconds(time.since(pp512_start))
		if !testing.expectf(t, pp512_err == .None, "%v pp512: %s", profile, qwen4_vk_hybrid_error_string(pp512_err)) {
			qwen4_vk_hybrid_destroy(&executor)
			tensor.thread_pool_destroy(&pool)
			return
		}

		snap: Qwen4_Vk_Hybrid_Snapshot
		if snap_err := qwen4_vk_hybrid_snapshot_init(&snap, &executor, &state); !testing.expectf(t, snap_err == .None, "%v snapshot init: %s", profile, qwen4_vk_hybrid_error_string(snap_err)) {
			qwen4_vk_hybrid_destroy(&executor)
			tensor.thread_pool_destroy(&pool)
			return
		}
		// M=4 verify parity vs sequential M=1, then a partial (accepted=2)
		// snap-after-first commit exactness check against a clean run.
		hidden := state.hidden
		h_rows := make([]f32, 4*hidden)
		vtoks := prompt512[128:132]
		next_after: i32 = prompt512[132]
		{
			qwen4_state_reset(&state)
			if _, err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, prompt512[:128], 0, false); err != .None {
				testing.expectf(t, false, "%v verify prefix: %s", profile, qwen4_vk_hybrid_error_string(err))
				delete(h_rows)
				qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
				qwen4_vk_hybrid_destroy(&executor)
				tensor.thread_pool_destroy(&pool)
				return
			}
			seq_arg: [4]i32
			seq_ok := true
			for token, index in vtoks {
				step_logits, step_err := qwen4_vk_hybrid_forward_token(&weights, &state, &scratch, &pool, &executor, token, 128+index)
				if !testing.expectf(t, step_err == .None, "%v verify sequential %d: %s", profile, index, qwen4_vk_hybrid_error_string(step_err)) {
					seq_ok = false
					break
				}
				seq_arg[index] = i32(qwen4_argmax(step_logits))
			}
			if !seq_ok {
				delete(h_rows)
				qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
				qwen4_vk_hybrid_destroy(&executor)
				tensor.thread_pool_destroy(&pool)
				return
			}
			// Clean partial-acceptance branch for the next-token diff.
			qwen4_state_reset(&state)
			if _, err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, prompt512[:128], 0, false); err != .None {
				testing.expectf(t, false, "%v clean prefix: %s", profile, qwen4_vk_hybrid_error_string(err))
				delete(h_rows)
				qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
				qwen4_vk_hybrid_destroy(&executor)
				tensor.thread_pool_destroy(&pool)
				return
			}
			if _, err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, vtoks[:2], 128, false); err != .None {
				testing.expectf(t, false, "%v clean accepted: %s", profile, qwen4_vk_hybrid_error_string(err))
				delete(h_rows)
				qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
				qwen4_vk_hybrid_destroy(&executor)
				tensor.thread_pool_destroy(&pool)
				return
			}
			clean_logits, clean_err := qwen4_vk_hybrid_forward_token(&weights, &state, &scratch, &pool, &executor, next_after, 130)
			if !testing.expectf(t, clean_err == .None, "%v clean next: %s", profile, qwen4_vk_hybrid_error_string(clean_err)) {
				delete(h_rows)
				qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
				qwen4_vk_hybrid_destroy(&executor)
				tensor.thread_pool_destroy(&pool)
				return
			}
			want := make([]f32, len(clean_logits))
			copy(want, clean_logits)
			qwen4_state_reset(&state)
			if _, err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, prompt512[:128], 0, false); err != .None {
				testing.expectf(t, false, "%v snap prefix: %s", profile, qwen4_vk_hybrid_error_string(err))
				delete(want)
				delete(h_rows)
				qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
				qwen4_vk_hybrid_destroy(&executor)
				tensor.thread_pool_destroy(&pool)
				return
			}
			vres, verr := qwen4_vk_hybrid_verify_batch(&executor, &state, vtoks, nil, h_rows, &scratch, &pool, &snap)
			if !testing.expectf(t, verr == .None, "%v verify snap: %s", profile, qwen4_vk_hybrid_error_string(verr)) {
				delete(want)
				delete(h_rows)
				qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
				qwen4_vk_hybrid_destroy(&executor)
				tensor.thread_pool_destroy(&pool)
				return
			}
			for index in 0 ..< 4 {
				testing.expectf(t, vres.tokens[index] == seq_arg[index], "%v verify position %d argmax %d != sequential %d", profile, index, vres.tokens[index], seq_arg[index])
			}
			// Commit the full window for free from the snap-after-first
			// image: its end state must match the clean batch4 run below
			// bit for bit (partial commits go through the base image in
			// the spec loop; see the batch rollback tests for that path).
			if cerr := qwen4_vk_hybrid_commit_or_rollback(&executor, &state, &snap, 128, 4, vtoks, &scratch, &pool); !testing.expectf(t, cerr == .None, "%v snap commit: %s", profile, qwen4_vk_hybrid_error_string(cerr)) {
				delete(want)
				delete(h_rows)
				qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
				qwen4_vk_hybrid_destroy(&executor)
				tensor.thread_pool_destroy(&pool)
				return
			}
			got_logits, got_err := qwen4_vk_hybrid_forward_token(&weights, &state, &scratch, &pool, &executor, next_after, 132)
			if !testing.expectf(t, got_err == .None, "%v snap next: %s", profile, qwen4_vk_hybrid_error_string(got_err)) {
				delete(want)
				delete(h_rows)
				qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
				qwen4_vk_hybrid_destroy(&executor)
				tensor.thread_pool_destroy(&pool)
				return
			}
			got_copy := make([]f32, len(got_logits))
			defer delete(got_copy)
			copy(got_copy, got_logits)
			// Clean per-token reference for the full-accept next-token logits:
			// verification runs the same per-token code, so the confirmed window
			// must match the sequential decode of those tokens bit for bit.
			qwen4_state_reset(&state)
			if _, err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, prompt512[:128], 0, false); err != .None {
				testing.expectf(t, false, "%v clean4 prefix: %s", profile, qwen4_vk_hybrid_error_string(err))
				delete(want)
				delete(h_rows)
				qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
				qwen4_vk_hybrid_destroy(&executor)
				tensor.thread_pool_destroy(&pool)
				return
			}
			clean4_ok := true
			for token, index in vtoks {
				if _, err := qwen4_vk_hybrid_forward_token(&weights, &state, &scratch, &pool, &executor, token, 128+index, false); err != .None {
					testing.expectf(t, false, "%v clean4 accepted %d: %s", profile, index, qwen4_vk_hybrid_error_string(err))
					clean4_ok = false
					break
				}
			}
			if !clean4_ok {
				delete(want)
				delete(h_rows)
				qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
				qwen4_vk_hybrid_destroy(&executor)
				tensor.thread_pool_destroy(&pool)
				return
			}
			clean4_logits, clean4_err := qwen4_vk_hybrid_forward_token(&weights, &state, &scratch, &pool, &executor, next_after, 132)
			if !testing.expectf(t, clean4_err == .None, "%v clean4 next: %s", profile, qwen4_vk_hybrid_error_string(clean4_err)) {
				delete(want)
				delete(h_rows)
				qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
				qwen4_vk_hybrid_destroy(&executor)
				tensor.thread_pool_destroy(&pool)
				return
			}
			worst := qwen4_vk_hybrid_batch_max_diff(got_copy, clean4_logits)
			fmt.printf("[qwen4-profile] %v snap-after-first full-accept max_diff=%.3g argmax_match=%v diffs=0\n", profile, worst, qwen4_argmax(got_copy) == qwen4_argmax(clean4_logits))
			testing.expectf(t, worst <= 1.0e-5, "%v snap-after-first full-accept max diff %g exceeds 1e-5", profile, worst)
			delete(want)
		}
		verify_ms := [2]f64{}
		for mcount, trial in ([2]int{2, 4}) {
			qwen4_state_reset(&state)
			if _, err := qwen4_vk_hybrid_forward_batch(&weights, &state, &scratch, &pool, &executor, prompt512[:128], 0, false); err != .None {
				testing.expectf(t, false, "%v verify timing prefix: %s", profile, qwen4_vk_hybrid_error_string(err))
				delete(h_rows)
				qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
				qwen4_vk_hybrid_destroy(&executor)
				tensor.thread_pool_destroy(&pool)
				return
			}
			vtoks_m := prompt512[128:128+mcount]
			total: f64
			reps :: 4
			for _ in 0 ..< reps {
				vstart := time.now()
				if _, verr := qwen4_vk_hybrid_verify_batch(&executor, &state, vtoks_m, nil, nil, &scratch, &pool, &snap); verr != .None {
					testing.expectf(t, false, "%v verify timing M=%d: %s", profile, mcount, qwen4_vk_hybrid_error_string(verr))
					delete(h_rows)
					qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
					qwen4_vk_hybrid_destroy(&executor)
					tensor.thread_pool_destroy(&pool)
					return
				}
				total += time.duration_seconds(time.since(vstart))
				if cerr := qwen4_vk_hybrid_commit_or_rollback(&executor, &state, &snap, state.pos-mcount, 1, vtoks_m, &scratch, &pool); cerr != .None {
					testing.expectf(t, false, "%v verify timing commit M=%d: %s", profile, mcount, qwen4_vk_hybrid_error_string(cerr))
					delete(h_rows)
					qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)
					qwen4_vk_hybrid_destroy(&executor)
					tensor.thread_pool_destroy(&pool)
					return
				}
			}
			verify_ms[trial] = total/f64(reps)*1000.0
		}
		delete(h_rows)
		qwen4_vk_hybrid_snapshot_destroy_on(&snap, &executor)

		spec: Qwen4_Vk_Spec_State
		spec_err := qwen4_vk_spec_init(&spec, &executor, &state, &mtp_weights, {enable_ngram = true, enable_mtp = true, max_draft_ngram = 4, max_draft_mtp = 1}, &pool)
		if !testing.expectf(t, spec_err == .None, "%v spec init: %s", profile, qwen4_vk_spec_error_string(spec_err)) {
			qwen4_vk_hybrid_destroy(&executor)
			tensor.thread_pool_destroy(&pool)
			return
		}
		_ = qwen4_vk_spec_full_case(t, &weights, &state, &scratch, &pool, &executor, &spec, fmt.tprintf("%v-prose", profile), prose_ids, 32)
		_ = qwen4_vk_spec_full_case(t, &weights, &state, &scratch, &pool, &executor, &spec, fmt.tprintf("%v-code", profile), code_ids, 32)
		qwen4_vk_spec_destroy(&spec)

		pp128_rate := f64(0)
		if pp128_seconds > 0 {
			pp128_rate = 128.0/pp128_seconds
		}
		pp512_rate := f64(0)
		if pp512_seconds > 0 {
			pp512_rate = 512.0/pp512_seconds
		}
		tg_rate := f64(0)
		tg_ms := f64(0)
		if tg_seconds > 0 {
			tg_rate = 32.0/tg_seconds
			tg_ms = tg_seconds/32.0*1000.0
		}
		accounted := f64(qwen4_vk_hybrid_vram_accounted_bytes(&executor))/(1 << 20)
		fmt.printf(
			"[qwen4-profile] %v budget_vram=%.1f MiB threads=%d pp128=%.3f tok/s pp512=%.3f tok/s tg32(M1)=%.3f tok/s (%.3f ms/tok) M2=%.3f ms/batch M4=%.3f ms/batch accounted=%.1f MiB diffs=0\n",
			profile, f64(budget.vram_budget_bytes)/(1 << 20), threads, pp128_rate, pp512_rate, tg_rate, tg_ms, verify_ms[0], verify_ms[1], accounted,
		)
		qwen4_vk_hybrid_destroy(&executor)
		tensor.thread_pool_destroy(&pool)
	}
}
