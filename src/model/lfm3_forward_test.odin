package model

import "core:math"
import "core:mem"
import "core:os"
import "core:testing"
import cpu "../cpu"
import gguf "../gguf"
import quant "../quant"
import tensor "../tensor"
import tokenizer "../tokenizer"

// LFM3_FORWARD_TEST_SEQ is the decode budget these tests allocate. It is small
// enough to keep the suite fast and large enough to exercise a prefill batch and
// the sliding-window path.
@(private)
LFM3_FORWARD_TEST_SEQ :: 32

// LFM3_FORWARD_TEST_TOKENS is the first eight ids of the reference Python prompt,
// so the batch test runs the same activations the CLI prints logits for.
@(private)
LFM3_FORWARD_TEST_TOKENS := [?]i32{3162, 8474, 7946, 4673, 360, 1288, 316, 787}

// LFM3_FORWARD_TEST_SCALES and LFM3_FORWARD_TEST_ACTIVATION seed the deterministic
// pseudo-random data the block kernel test compares against.
@(private)
forward_test_fill :: proc(values: []f32, seed: u32) {
	state := seed
	for &value in values {
		state = state*1664525 + 1013904223
		value = f32(i32(state >> 8))/f32(1 << 24) - 1.0
	}
}

@(private)
forward_test_bytes :: proc(values: []u8, seed: u32) {
	state := seed
	for &value in values {
		state = state*1664525 + 1013904223
		value = u8(state >> 24)
	}
}

@(private)
forward_test_signed_bytes :: proc(values: []i8, seed: u32) {
	state := seed
	for &value in values {
		state = state*1664525 + 1013904223
		value = i8(state >> 24)
	}
}

// expect_slices_close compares two float slices by their largest absolute
// difference, which is the property a reordered dot product must preserve.
@(private)
expect_slices_close :: proc(t: ^testing.T, label: string, got, want: []f32, tolerance: f32) {
	if !testing.expectf(t, len(got) == len(want), "%s: length %d, want %d", label, len(got), len(want)) {
		return
	}
	worst := f32(0)
	for value, index in got {
		worst = max(worst, abs(value - want[index]))
	}
	testing.expectf(t, worst <= tolerance, "%s: max difference %v exceeds %v", label, worst, tolerance)
}

// The fused block kernels dequantize inside the dot product. Each one must agree
// with the reference dequantizer followed by a full-precision dot; only the
// summation order differs.
@(test)
lfm3_block_kernels_match_dequantize_and_dot :: proc(t: ^testing.T) {
	activation := make([]f32, quant.QK_K)
	defer delete(activation)
	forward_test_fill(activation, 7)
	for value in activation {
		testing.expect(t, abs(value) <= 1.0, "the activation block stays in a sane range")
	}

	q4: quant.Block_Q4_K
	q4.d = quant.f32_to_f16(0.015)
	q4.dmin = quant.f32_to_f16(0.002)
	forward_test_bytes(q4.scales[:], 11)
	forward_test_bytes(q4.qs[:], 13)
	reference_q4 := quant.dequantize_q4_k(q4)
	expect_slices_close(
		t,
		"q4_k block kernel",
		[]f32{quant.vec_dot_f32(reference_q4[:], activation)},
		[]f32{dot_q4_k_f32_block(&q4, activation)},
		1e-3,
	)

	q5: quant.Block_Q5_K
	q5.d = quant.f32_to_f16(0.015)
	q5.dmin = quant.f32_to_f16(0.002)
	forward_test_bytes(q5.scales[:], 17)
	forward_test_bytes(q5.qs[:], 19)
	forward_test_bytes(q5.qh[:], 23)
	reference_q5 := quant.dequantize_q5_k(q5)
	expect_slices_close(
		t,
		"q5_k block kernel",
		[]f32{quant.vec_dot_f32(reference_q5[:], activation)},
		[]f32{dot_q5_k_f32_block(&q5, activation)},
		1e-3,
	)

	q6: quant.Block_Q6_K
	q6.d = quant.f32_to_f16(0.015)
	forward_test_signed_bytes(q6.scales[:], 29)
	forward_test_bytes(q6.ql[:], 31)
	forward_test_bytes(q6.qh[:], 37)
	reference_q6 := quant.dequantize_q6_k(q6)
	expect_slices_close(
		t,
		"q6_k block kernel",
		[]f32{quant.vec_dot_f32(reference_q6[:], activation)},
		[]f32{dot_q6_k_f32_block(&q6, activation)},
		1e-3,
	)
}

// Forward_Test_Model owns everything the integration tests need.
@(private)
Forward_Test_Model :: struct {
	file:    ^gguf.File,
	weights: LFM3_Weights,
	state:   LFM3_State,
	scratch: cpu.Scratch,
	pool:    tensor.Thread_Pool,
}

// forward_test_open fills a caller-owned model. The thread pool stores a pointer
// to itself, so it must live in the caller's frame, never in a returned value.
@(private)
forward_test_open :: proc(t: ^testing.T, model: ^Forward_Test_Model, path: string) -> (ok: bool) {
	file, open_err := gguf.open(path, .Mmap)
	if !testing.expectf(t, open_err == .None, "open %s: %v", path, open_err) {
		return false
	}
	model.file = file
	defer if !ok {
		forward_test_close(model)
	}

	weights, weights_err := lfm3_weights_load(file)
	if !testing.expectf(t, weights_err == .None, "load %s: %s", path, lfm3_error_string(weights_err)) {
		return false
	}
	model.weights = weights

	state, state_err := lfm3_state_init(&model.weights.cfg, LFM3_FORWARD_TEST_SEQ)
	if !testing.expectf(t, state_err == .None, "state: %v", state_err) {
		return false
	}
	model.state = state

	cfg := &model.weights.cfg
	columns := max(cfg.feed_forward_length, 3*cfg.embedding_length)
	rows := len(LFM3_FORWARD_TEST_TOKENS)
	scratch_err := cpu.scratch_init(&model.scratch, columns, rows)
	if !testing.expectf(t, scratch_err == .None, "scratch: %v", scratch_err) {
		return false
	}

	pool_err := tensor.thread_pool_init(&model.pool, 4)
	if !testing.expectf(t, pool_err == .None, "pool: %v", pool_err) {
		return false
	}
	return true
}

@(private)
forward_test_close :: proc(model: ^Forward_Test_Model) {
	tensor.thread_pool_destroy(&model.pool)
	cpu.scratch_destroy(&model.scratch)
	lfm3_state_destroy(&model.state)
	lfm3_weights_destroy(&model.weights)
	gguf.close(model.file)
	model^ = {}
}

// A batched prefill and the same tokens fed one at a time must predict the same
// next token: the batched kernels change how the work is tiled, never the math.
@(test)
lfm3_batch_prefill_matches_token_by_token :: proc(t: ^testing.T) {
	if !os.exists(LFM3_Q4_K_S_PATH) {
		return
	}
	batched: Forward_Test_Model
	if !forward_test_open(t, &batched, LFM3_Q4_K_S_PATH) {
		return
	}
	defer forward_test_close(&batched)

	sequential: Forward_Test_Model
	if !forward_test_open(t, &sequential, LFM3_Q4_K_S_PATH) {
		return
	}
	defer forward_test_close(&sequential)

	batch_logits := lfm3_forward_batch(
		&batched.weights,
		&batched.state,
		&batched.scratch,
		&batched.pool,
		LFM3_FORWARD_TEST_TOKENS[:],
		0,
		true,
	)
	if !testing.expect(t, batch_logits != nil, "the prefill produced logits") {
		return
	}
	prefill_position := batched.state.pos

	expected := make([]f32, len(batch_logits))
	defer delete(expected)
	copy(expected, batch_logits)

	decoded: []f32
	for token, position in LFM3_FORWARD_TEST_TOKENS {
		decoded = lfm3_forward_token(
			&sequential.weights,
			&sequential.state,
			&sequential.scratch,
			&sequential.pool,
			token,
			position,
			position == len(LFM3_FORWARD_TEST_TOKENS) - 1,
		)
	}
	if !testing.expect(t, decoded != nil, "the decode produced logits") {
		return
	}

	testing.expect_value(t, prefill_position, len(LFM3_FORWARD_TEST_TOKENS))
	testing.expect_value(t, sequential.state.pos, len(LFM3_FORWARD_TEST_TOKENS))

	dot: f64 = 0
	norm_expected: f64 = 0
	norm_decoded: f64 = 0
	worst: f32 = 0
	for value, index in expected {
		dot += f64(value)*f64(decoded[index])
		norm_expected += f64(value)*f64(value)
		norm_decoded += f64(decoded[index])*f64(decoded[index])
		worst = max(worst, abs(value - decoded[index]))
	}
	cosine := dot/math.sqrt(norm_expected*norm_decoded)
	testing.expectf(t, cosine > 0.99999, "prefill and decode cosine is %.9f", cosine)
	testing.expectf(t, worst < 0.05, "prefill and decode differ by %v at most", worst)

	expected_top := forward_test_argmax(expected)
	decoded_top := forward_test_argmax(decoded)
	testing.expect_value(t, decoded_top, expected_top)
}

@(private)
forward_test_argmax :: proc(values: []f32) -> i32 {
	best := 0
	for value, index in values {
		if value > values[best] {
			best = index
		}
	}
	return i32(best)
}

// A decode step must not touch the heap: the state owns every buffer it needs.
@(test)
lfm3_decode_step_allocates_nothing :: proc(t: ^testing.T) {
	if !os.exists(LFM3_Q4_K_S_PATH) {
		return
	}
	model: Forward_Test_Model
	if !forward_test_open(t, &model, LFM3_Q4_K_S_PATH) {
		return
	}
	defer forward_test_close(&model)

	tracking: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracking, context.allocator)
	defer mem.tracking_allocator_destroy(&tracking)

	previous := context.allocator
	context.allocator = mem.tracking_allocator(&tracking)
	defer context.allocator = previous

	for token, position in LFM3_FORWARD_TEST_TOKENS {
		_ = lfm3_forward_token(
			&model.weights,
			&model.state,
			&model.scratch,
			&model.pool,
			token,
			position,
			true,
		)
	}
	testing.expectf(
		t,
		tracking.total_allocation_count == 0,
		"a decode step allocated %d times",
		tracking.total_allocation_count,
	)
	testing.expect_value(t, len(tracking.allocation_map), 0)
}

// A prefill allocates its activation arena and releases it before returning, so
// the tracking allocator must see no live allocation afterwards.
@(test)
lfm3_prefill_releases_its_activation_arena :: proc(t: ^testing.T) {
	if !os.exists(LFM3_Q4_K_S_PATH) {
		return
	}
	model: Forward_Test_Model
	if !forward_test_open(t, &model, LFM3_Q4_K_S_PATH) {
		return
	}
	defer forward_test_close(&model)

	tracking: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracking, context.allocator)
	defer mem.tracking_allocator_destroy(&tracking)

	previous := context.allocator
	context.allocator = mem.tracking_allocator(&tracking)
	defer context.allocator = previous

	logits := lfm3_forward_batch(
		&model.weights,
		&model.state,
		&model.scratch,
		&model.pool,
		LFM3_FORWARD_TEST_TOKENS[:],
		0,
		true,
	)
	context.allocator = previous

	testing.expect(t, logits != nil, "the prefill produced logits")
	testing.expect(t, tracking.total_allocation_count > 0, "the prefill allocated its arena")
	testing.expect_value(t, len(tracking.allocation_map), 0)
}

// The forward pass must reject a pass that overruns the state budget instead of
// writing past a cache.
@(test)
lfm3_forward_rejects_positions_beyond_the_state :: proc(t: ^testing.T) {
	if !os.exists(LFM3_Q4_K_S_PATH) {
		return
	}
	model: Forward_Test_Model
	if !forward_test_open(t, &model, LFM3_Q4_K_S_PATH) {
		return
	}
	defer forward_test_close(&model)

	_ = lfm3_forward_token(
		&model.weights,
		&model.state,
		&model.scratch,
		&model.pool,
		LFM3_FORWARD_TEST_TOKENS[0],
		LFM3_FORWARD_TEST_SEQ - 1,
		false,
	)
	testing.expect_value(t, model.state.pos, LFM3_FORWARD_TEST_SEQ)
}

// The tokenizer the CLI builds must reproduce llama.cpp's ids for the prompts the
// parity fixtures use, which also proves the metadata plumbing is wired right.
@(test)
lfm3_loaded_tokenizer_matches_reference_ids :: proc(t: ^testing.T) {
	if !os.exists(LFM3_Q4_K_S_PATH) {
		return
	}
	file, open_err := gguf.open(LFM3_Q4_K_S_PATH, .Cold_Fd)
	if !testing.expectf(t, open_err == .None, "open: %v", open_err) {
		return
	}
	defer gguf.close(file)

	loaded, tokenizer_err := load_tokenizer(file)
	if !testing.expectf(t, tokenizer_err == .None, "load tokenizer: %v", tokenizer_err) {
		return
	}
	defer tokenizer.destroy(&loaded)

	testing.expect_value(t, loaded.config.bos_id, i32(124894))
	testing.expect_value(t, loaded.config.eos_id, i32(124900))
	testing.expect(t, !loaded.config.add_bos, "the fixture file disables BOS insertion")
	testing.expect_value(t, len(loaded.config.tokens), 128000)

	prompt := "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)"
	ids, encode_err := tokenizer.encode(&loaded, prompt, true)
	if !testing.expectf(t, encode_err == .None, "encode: %v", encode_err) {
		return
	}
	defer delete(ids)

	// llama-tokenize produced exactly these 24 ids for the same bytes.
	expected := LFM3_FORWARD_TEST_TOKENS
	testing.expect_value(t, len(ids), 24)
	if len(ids) == 24 {
		for id, index in expected {
			testing.expect_value(t, ids[index], id)
		}
	}
}
