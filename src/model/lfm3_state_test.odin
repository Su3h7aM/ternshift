package model

import "core:mem"
import "core:os"
import "core:slice"
import "core:testing"
import gguf "../gguf"

// LFM3_TEST_MAX_SEQ is the decode budget the state integration tests allocate.
@(private)
LFM3_TEST_MAX_SEQ :: 512

// SMALL_KV_HEADS and SMALL_PATTERN back the unit test config. They are globals
// because a slice literal is a stack temporary: a config that outlives the
// expression returning it must point at storage that outlives that expression.
@(rodata)
SMALL_KV_HEADS := [3]i32{0, 2, 2}

@(rodata)
SMALL_PATTERN := [3]bool{false, false, true}

// small_lfm3_config builds a three layer model whose kinds cover ShortConv, full
// attention and sliding-window attention, small enough to keep unit tests cheap.
@(private)
small_lfm3_config :: proc() -> LFM3_Config {
	return LFM3_Config {
		block_count            = 3,
		context_length         = 32,
		embedding_length       = 4,
		feed_forward_length    = 8,
		head_count             = 2,
		head_count_kv          = SMALL_KV_HEADS[:],
		key_length             = 4,
		value_length           = 4,
		rope_dim               = 4,
		rope_freq_base         = 1.0e6,
		rope_freq_base_swa     = 1.0e4,
		rms_epsilon            = 1.0e-5,
		sliding_window         = 4,
		sliding_window_pattern = SMALL_PATTERN[:],
		shortconv_l_cache      = 3,
		vocab_size             = 16,
	}
}

@(test)
test_state_shapes_for_each_layer_kind :: proc(t: ^testing.T) {
	cfg := small_lfm3_config()
	state, err := lfm3_state_init(&cfg, 8)
	if !testing.expectf(t, err == nil, "state init: %v", err) {
		return
	}
	defer lfm3_state_destroy(&state)

	testing.expect_value(t, state.max_seq, 8)
	testing.expect_value(t, state.pos, 0)
	testing.expect_value(t, len(state.kv), 3)
	testing.expect_value(t, len(state.conv), 3)

	// Layer 0 is ShortConv: no KV cache, two retained columns of four channels.
	testing.expect(t, state.kv[0].k == nil, "a ShortConv layer has no KV cache")
	testing.expect_value(t, state.conv[0].taps, 3)
	testing.expect_value(t, state.conv[0].channels, 4)
	testing.expect_value(t, len(state.conv[0].state), 2 * 4)

	// Layer 1 is full attention: one slot per position, no wrapping.
	testing.expect_value(t, state.kv[1].slots, 8)
	testing.expect_value(t, state.kv[1].dim, 2 * 4)
	testing.expect(t, !state.kv[1].ring, "full attention must not wrap")
	testing.expect_value(t, len(state.kv[1].k), 8 * 8)
	testing.expect_value(t, len(state.kv[1].v), 8 * 8)
	testing.expect(t, state.conv[1].state == nil, "an attention layer has no conv history")

	// Layer 2 is sliding-window attention: the window is 4, so four ring slots.
	testing.expect_value(t, state.kv[2].slots, 4)
	testing.expect_value(t, state.kv[2].dim, 8)
	testing.expect(t, state.kv[2].ring, "sliding-window attention must wrap")
	testing.expect_value(t, len(state.kv[2].k), 4 * 8)

	// Scratch is sized for one token of every width the step needs.
	testing.expect_value(t, len(state.scratch.x), 4)
	testing.expect_value(t, len(state.scratch.q), 2 * 4)
	testing.expect_value(t, len(state.scratch.k), 2 * 4)
	testing.expect_value(t, len(state.scratch.attn_gate), 2)
	testing.expect_value(t, len(state.scratch.attn_scores), 8)
	testing.expect_value(t, len(state.scratch.bcx), 3 * 4)
	testing.expect_value(t, len(state.scratch.conv_out), 4)
	testing.expect_value(t, len(state.scratch.ffn_gate), 8)
	testing.expect_value(t, len(state.scratch.ffn_up), 8)
	testing.expect_value(t, len(state.scratch.ffn_buf), 8)
	testing.expect_value(t, len(state.scratch.logits), 16)
}

@(test)
test_state_kv_cache_round_trip :: proc(t: ^testing.T) {
	cfg := small_lfm3_config()
	state, err := lfm3_state_init(&cfg, 8)
	if !testing.expectf(t, err == nil, "state init: %v", err) {
		return
	}
	defer lfm3_state_destroy(&state)

	key := []f32{1, 2, 3, 4, 5, 6, 7, 8}
	value := []f32{9, 10, 11, 12, 13, 14, 15, 16}

	// Full attention keeps the position itself as the slot.
	full := &state.kv[1]
	lfm3_kv_store(full, 5, key, value)
	testing.expect_value(t, lfm3_kv_slot(full, 5), 5)
	stored_k, stored_v := lfm3_kv_rows(full, 5)
	testing.expect_value(t, slice.equal(stored_k, key), true)
	testing.expect_value(t, slice.equal(stored_v, value), true)

	// Ring attention wraps: slot 4 of an eight slot window is a new position, and
	// position 13 overwrites the row position 5 wrote.
	ring := &state.kv[2]
	testing.expect_value(t, lfm3_kv_slot(ring, 4), 0)
	testing.expect_value(t, lfm3_kv_slot(ring, 13), 1)
	lfm3_kv_store(ring, 1, key, value)
	first_k, _ := lfm3_kv_rows(ring, 1)
	testing.expect_value(t, slice.equal(first_k, key), true)

	replacement := []f32{-1, -2, -3, -4, -5, -6, -7, -8}
	lfm3_kv_store(ring, 5, replacement, replacement)
	testing.expect_value(t, lfm3_kv_slot(ring, 5), 1)
	wrapped_k, wrapped_v := lfm3_kv_rows(ring, 1)
	testing.expect_value(t, slice.equal(wrapped_k, replacement), true)
	testing.expect_value(t, slice.equal(wrapped_v, replacement), true)
}

@(test)
test_state_conv_history_order :: proc(t: ^testing.T) {
	cfg := small_lfm3_config()
	state, err := lfm3_state_init(&cfg, 8)
	if !testing.expectf(t, err == nil, "state init: %v", err) {
		return
	}
	defer lfm3_state_destroy(&state)

	conv := &state.conv[0]
	testing.expect_value(t, len(lfm3_conv_history(conv)), 2 * 4)
	testing.expect_value(t, is_zero_f32(lfm3_conv_history(conv)), true)

	// Two commits fill the six retained columns, oldest column first.
	lfm3_conv_commit(conv, []f32{1, 2, 3, 4})
	testing.expect_value(t, slice.equal(conv.state, []f32{0, 0, 0, 0, 1, 2, 3, 4}), true)

	lfm3_conv_commit(conv, []f32{5, 6, 7, 8})
	testing.expect_value(t, slice.equal(conv.state, []f32{1, 2, 3, 4, 5, 6, 7, 8}), true)

	// A third commit slides the window again.
	lfm3_conv_commit(conv, []f32{9, 10, 11, 12})
	testing.expect_value(t, slice.equal(conv.state, []f32{5, 6, 7, 8, 9, 10, 11, 12}), true)
}

@(test)
test_state_reset_clears_history :: proc(t: ^testing.T) {
	cfg := small_lfm3_config()
	state, err := lfm3_state_init(&cfg, 8)
	if !testing.expectf(t, err == nil, "state init: %v", err) {
		return
	}
	defer lfm3_state_destroy(&state)

	key := []f32{1, 2, 3, 4, 5, 6, 7, 8}
	lfm3_kv_store(&state.kv[1], 3, key, key)
	lfm3_kv_store(&state.kv[2], 6, key, key)
	lfm3_conv_commit(&state.conv[0], []f32{1, 2, 3, 4})
	state.pos = 7

	lfm3_state_reset(&state)
	testing.expect_value(t, state.pos, 0)
	testing.expect_value(t, is_zero_f32(state.kv[1].k), true)
	testing.expect_value(t, is_zero_f32(state.kv[1].v), true)
	testing.expect_value(t, is_zero_f32(state.kv[2].k), true)
	testing.expect_value(t, is_zero_f32(state.conv[0].state), true)

	// The caches keep their geometry, so the state stays usable after a reset.
	testing.expect_value(t, state.kv[1].slots, 8)
	testing.expect_value(t, len(state.kv[2].k), 4 * 8)
	testing.expect_value(t, len(state.conv[0].state), 2 * 4)
}

// is_zero_f32 reports whether every element is exactly zero.
@(private)
is_zero_f32 :: proc(values: []f32) -> bool {
	for value in values {
		if value != 0 {
			return false
		}
	}
	return true
}

@(test)
test_state_destroy_is_idempotent :: proc(t: ^testing.T) {
	cfg := small_lfm3_config()
	state, err := lfm3_state_init(&cfg, 8)
	if !testing.expectf(t, err == nil, "state init: %v", err) {
		return
	}
	lfm3_state_destroy(&state)
	testing.expect(t, state.kv == nil, "destroy must release the KV table")
	testing.expect(t, state.conv == nil, "destroy must release the conv table")
	testing.expect(t, state.scratch.logits == nil, "destroy must release the scratch")
	lfm3_state_destroy(&state)
	lfm3_state_destroy(nil)
}

@(test)
test_state_step_helpers_allocate_nothing :: proc(t: ^testing.T) {
	cfg := small_lfm3_config()
	state, err := lfm3_state_init(&cfg, 8)
	if !testing.expectf(t, err == nil, "state init: %v", err) {
		return
	}
	defer lfm3_state_destroy(&state)

	key := []f32{1, 2, 3, 4, 5, 6, 7, 8}
	column := []f32{1, 2, 3, 4}

	tracking: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracking, context.allocator)
	defer mem.tracking_allocator_destroy(&tracking)

	previous := context.allocator
	context.allocator = mem.tracking_allocator(&tracking)
	defer context.allocator = previous

	// The full-attention cache holds eight positions, and the ring cache wraps
	// every four, so the same eight steps exercise both paths.
	for step in 0 ..< 8 {
		for _, index in column {
			column[index] = f32(step * 4 + index)
		}
		lfm3_kv_store(&state.kv[1], step, key, key)
		lfm3_kv_store(&state.kv[2], step * 3, key, key)
		_, _ = lfm3_kv_rows(&state.kv[2], lfm3_kv_slot(&state.kv[2], step * 3))
		lfm3_conv_commit(&state.conv[0], column)
		_ = lfm3_conv_history(&state.conv[0])
	}
	lfm3_state_reset(&state)
	testing.expect_value(t, len(tracking.allocation_map), 0)
}

@(test)
test_lfm3_state_q4_k_s :: proc(t: ^testing.T) {
	if !os.exists(LFM3_Q4_K_S_PATH) {
		return
	}
	check_lfm3_state(t, LFM3_Q4_K_S_PATH)
}

@(test)
test_lfm3_state_polaris :: proc(t: ^testing.T) {
	if !os.exists(LFM3_POLARIS_PATH) {
		return
	}
	check_lfm3_state(t, LFM3_POLARIS_PATH)
}

// check_lfm3_state loads one real model and builds the inference state for a 512
// position decode, then verifies the cache split, the convolution history sizes
// and the scratch widths before tearing everything down.
@(private)
check_lfm3_state :: proc(t: ^testing.T, path: string) {
	file, open_err := gguf.open(path, .Mmap)
	if !testing.expectf(t, open_err == .None, "open %s: %v", path, open_err) {
		return
	}
	defer gguf.close(file)

	weights, load_err := lfm3_weights_load(file)
	if !testing.expectf(t, load_err == .None, "load %s: %s", path, lfm3_error_string(load_err)) {
		return
	}
	defer lfm3_weights_destroy(&weights)

	state, state_err := lfm3_state_init(&weights.cfg, LFM3_TEST_MAX_SEQ)
	if !testing.expectf(t, state_err == nil, "state init: %v", state_err) {
		return
	}
	defer lfm3_state_destroy(&state)

	testing.expect_value(t, state.max_seq, LFM3_TEST_MAX_SEQ)
	testing.expect_value(t, len(state.kv), 24)
	testing.expect_value(t, len(state.conv), 24)

	full, swa, shortconv := 0, 0, 0
	for layer in 0 ..< weights.cfg.block_count {
		kind := lfm3_layer_kind(&weights.cfg, layer)
		switch kind {
		case .ShortConv:
			shortconv += 1
			testing.expect_value(t, len(state.conv[layer].state), 2048 * (7 - 1))
			testing.expect_value(t, state.conv[layer].channels, 2048)
			testing.expect(t, state.kv[layer].k == nil, "a ShortConv layer has no KV cache")
		case .Full_Attn:
			full += 1
			testing.expect_value(t, state.kv[layer].slots, LFM3_TEST_MAX_SEQ)
			testing.expect_value(t, state.kv[layer].dim, 4 * 128)
			testing.expect(t, !state.kv[layer].ring, "a full attention layer must not wrap")
			testing.expect_value(t, len(state.kv[layer].k), LFM3_TEST_MAX_SEQ * 512)
			testing.expect(t, state.conv[layer].state == nil, "an attention layer has no conv history")
		case .SWA_Attn:
			swa += 1
			testing.expect_value(t, state.kv[layer].slots, weights.cfg.sliding_window)
			testing.expect(t, state.kv[layer].ring, "an SWA layer must wrap")
			testing.expect_value(t, len(state.kv[layer].k), 256 * 512)
		}
	}
	testing.expect_value(t, shortconv, LFM3_EXPECTED_SHORTCONV_LAYERS)
	testing.expect_value(t, full, LFM3_EXPECTED_FULL_LAYERS)
	testing.expect_value(t, swa, LFM3_EXPECTED_SWA_LAYERS)

	// A decode step's scratch covers the whole vocabulary and every activation.
	scratch := &state.scratch
	testing.expect_value(t, len(scratch.x), 2048)
	testing.expect_value(t, len(scratch.xin), 2048)
	testing.expect_value(t, len(scratch.h), 2048)
	testing.expect_value(t, len(scratch.q), 16 * 128)
	testing.expect_value(t, len(scratch.k), 4 * 128)
	testing.expect_value(t, len(scratch.v), 4 * 128)
	testing.expect_value(t, len(scratch.attn_out), 16 * 128)
	testing.expect_value(t, len(scratch.attn_gate), 16)
	testing.expect_value(t, len(scratch.attn_scores), LFM3_TEST_MAX_SEQ)
	testing.expect_value(t, len(scratch.bcx), 3 * 2048)
	testing.expect_value(t, len(scratch.conv_out), 2048)
	testing.expect_value(t, len(scratch.ffn_gate), 7680)
	testing.expect_value(t, len(scratch.ffn_up), 7680)
	testing.expect_value(t, len(scratch.ffn_buf), 7680)
	testing.expect_value(t, len(scratch.logits), 128000)
	testing.expect_value(t, is_zero_f32(scratch.logits), true)

	// A position far past the SWA window still round-trips through the ring, and a
	// position inside a full-attention cache lands in its own slot.
	key := make([]f32, 512)
	defer delete(key)
	for &value, index in key {
		value = f32(index) * 0.5
	}
	lfm3_kv_store(&state.kv[4], 300, key, key)
	swa_slot := lfm3_kv_slot(&state.kv[4], 300)
	testing.expect_value(t, swa_slot, 300 % 256)
	stored_k, stored_v := lfm3_kv_rows(&state.kv[4], swa_slot)
	testing.expect_value(t, slice.equal(stored_k, key), true)
	testing.expect_value(t, slice.equal(stored_v, key), true)

	lfm3_kv_store(&state.kv[2], 511, key, key)
	testing.expect_value(t, lfm3_kv_slot(&state.kv[2], 511), 511)

	lfm3_state_reset(&state)
	testing.expect_value(t, state.pos, 0)
	testing.expect_value(t, is_zero_f32(state.kv[4].k), true)
	testing.expect_value(t, is_zero_f32(state.kv[2].k), true)
}
