package model

import "core:mem"

// Qwen4_Mtp_Snapshot owns one pre-sized copy of the mutable recurrent state.
// Attention KV/QSA writes are append-only at state.pos, so their shared cursor
// and the caller's MTP cursor are sufficient to discard a rejected suffix.
Qwen4_Mtp_Snapshot :: struct {
	allocator:          mem.Allocator,
	pos:                int,
	mtp_kv_cursor:      int,
	ple_history:        [2]i32,
	res_hc:             []f32,
	recurrent_conv:     []f32,
	recurrent_state:    []f32,
	ple_conv_hist:      []f32,
	valid:              bool,
}

// qwen4_mtp_snapshot_init allocates reusable storage sized for `state`. Capture
// and restore then perform no allocations. Destroy the snapshot with
// qwen4_mtp_snapshot_destroy.
qwen4_mtp_snapshot_init :: proc(
	state: ^Qwen4_State,
	allocator := context.allocator,
	loc := #caller_location,
) -> (snapshot: Qwen4_Mtp_Snapshot, err: mem.Allocator_Error) #optional_allocator_error {
	ensure(state != nil, "state must not be nil")
	snapshot.allocator = allocator
	defer if err != nil {
		qwen4_mtp_snapshot_destroy(&snapshot, loc)
	}

	conv_count := 0
	state_count := 0
	for recurrent in state.recurrent {
		conv_count += len(recurrent.conv)
		state_count += len(recurrent.state)
	}
	snapshot.res_hc = make([]f32, len(state.res_hc), allocator, loc) or_return
	snapshot.recurrent_conv = make([]f32, conv_count, allocator, loc) or_return
	snapshot.recurrent_state = make([]f32, state_count, allocator, loc) or_return
	snapshot.ple_conv_hist = make([]f32, len(state.ple.conv_hist), allocator, loc) or_return
	return
}

// qwen4_mtp_snapshot_destroy releases the reusable copies. A zero snapshot and
// a second destroy are safe.
qwen4_mtp_snapshot_destroy :: proc(snapshot: ^Qwen4_Mtp_Snapshot, loc := #caller_location) {
	if snapshot == nil {
		return
	}
	allocator := snapshot.allocator
	delete(snapshot.res_hc, allocator, loc)
	delete(snapshot.recurrent_conv, allocator, loc)
	delete(snapshot.recurrent_state, allocator, loc)
	delete(snapshot.ple_conv_hist, allocator, loc)
	snapshot^ = {}
}

// qwen4_mtp_snapshot_capture copies the pre-window recurrent state and stores
// both cache cursors. Its buffers were allocated by snapshot_init.
qwen4_mtp_snapshot_capture :: proc(snapshot: ^Qwen4_Mtp_Snapshot, state: ^Qwen4_State, mtp_kv_cursor: int) {
	ensure(snapshot != nil && state != nil, "snapshot and state must not be nil")
	ensure(len(snapshot.res_hc) == len(state.res_hc), "snapshot geometry changed")
	ensure(len(snapshot.ple_conv_hist) == len(state.ple.conv_hist), "snapshot PLE geometry changed")
	copy(snapshot.res_hc, state.res_hc)
	copy(snapshot.ple_conv_hist, state.ple.conv_hist)
	snapshot.ple_history = state.ple.history
	snapshot.pos = state.pos
	snapshot.mtp_kv_cursor = mtp_kv_cursor

	conv_offset, state_offset := 0, 0
	for recurrent, _ in state.recurrent {
		ensure(conv_offset+len(recurrent.conv) <= len(snapshot.recurrent_conv), "snapshot recurrent convolution geometry changed")
		ensure(state_offset+len(recurrent.state) <= len(snapshot.recurrent_state), "snapshot recurrent matrix geometry changed")
		copy(snapshot.recurrent_conv[conv_offset:conv_offset+len(recurrent.conv)], recurrent.conv)
		copy(snapshot.recurrent_state[state_offset:state_offset+len(recurrent.state)], recurrent.state)
		conv_offset += len(recurrent.conv)
		state_offset += len(recurrent.state)
	}
	ensure(conv_offset == len(snapshot.recurrent_conv) && state_offset == len(snapshot.recurrent_state), "snapshot recurrent geometry changed")
	snapshot.valid = true
}

// qwen4_mtp_snapshot_restore restores recurrent caches and cursors exactly.
// Attention KV/QSA entries written after the saved `pos` remain outside the
// logical sequence and are overwritten before use; attention data before `pos`
// is never touched by an append-only decode.
qwen4_mtp_snapshot_restore :: proc(snapshot: ^Qwen4_Mtp_Snapshot, state: ^Qwen4_State, mtp_kv_cursor: ^int) {
	ensure(snapshot != nil && state != nil && mtp_kv_cursor != nil, "snapshot, state, and MTP cursor must not be nil")
	ensure(snapshot.valid, "snapshot must be captured before restore")
	ensure(len(snapshot.res_hc) == len(state.res_hc), "snapshot geometry changed")
	copy(state.res_hc, snapshot.res_hc)
	copy(state.ple.conv_hist, snapshot.ple_conv_hist)
	state.ple.history = snapshot.ple_history
	state.pos = snapshot.pos
	mtp_kv_cursor^ = snapshot.mtp_kv_cursor

	conv_offset, state_offset := 0, 0
	for recurrent in state.recurrent {
		copy(recurrent.conv, snapshot.recurrent_conv[conv_offset:conv_offset+len(recurrent.conv)])
		copy(recurrent.state, snapshot.recurrent_state[state_offset:state_offset+len(recurrent.state)])
		conv_offset += len(recurrent.conv)
		state_offset += len(recurrent.state)
	}
	ensure(conv_offset == len(snapshot.recurrent_conv) && state_offset == len(snapshot.recurrent_state), "snapshot recurrent geometry changed")
}

QWEN4_MTP_MAX_DRAFTS :: 3

// Qwen4_Mtp_Verify_Result contains up to three accepted drafts and one
// correction or bonus token. `committed_count` selects the live prefix of the
// fixed storage; `commit_pos_delta` is that prefix's length.
Qwen4_Mtp_Verify_Result :: struct {
	committed_tokens: [QWEN4_MTP_MAX_DRAFTS+1]i32,
	committed_count:  int,
	accepted_count:   int,
	commit_pos_delta: int,
	rollback_needed:  bool,
}

// qwen4_mtp_verify_greedy accepts the matching draft prefix, emits the target
// argmax at the first mismatch, or emits the bonus argmax after all drafts.
// target_argmax contains one item per draft plus the bonus item.
qwen4_mtp_verify_greedy :: proc(draft_tokens, target_argmax: []i32, eos_token: i32) -> Qwen4_Mtp_Verify_Result {
	ensure(len(draft_tokens) <= QWEN4_MTP_MAX_DRAFTS, "MTP draft window exceeds supported maximum")
	ensure(len(target_argmax) >= len(draft_tokens)+1, "target argmax must include every draft position and the bonus")
	result: Qwen4_Mtp_Verify_Result
	for draft, i in draft_tokens {
		if draft != target_argmax[i] {
			result.committed_tokens[result.committed_count] = target_argmax[i]
			result.committed_count += 1
			result.rollback_needed = true
			break
		}
		result.committed_tokens[result.committed_count] = draft
		result.committed_count += 1
		result.accepted_count += 1
		if draft == eos_token {
			result.rollback_needed = i+1 < len(draft_tokens)
			break
		}
	}
	if result.accepted_count == len(draft_tokens) && (result.committed_count == 0 || result.committed_tokens[result.committed_count-1] != eos_token) {
		bonus := target_argmax[len(draft_tokens)]
		result.committed_tokens[result.committed_count] = bonus
		result.committed_count += 1
		result.rollback_needed = false
	}
	result.commit_pos_delta = result.committed_count
	return result
}

// qwen4_mtp_verify_sampled performs Leviathan rejection sampling. Probability
// slices are row-major: q has K vocabulary rows; p has K+1 rows, the last being
// the bonus distribution. Each row has the same vocabulary size. It allocates
// nothing and uses the sampler's existing random stream.
qwen4_mtp_verify_sampled :: proc(
	draft_tokens: []i32,
	draft_probs, target_probs: []f32,
	rng: ^Sampler,
	eos_token: i32,
) -> Qwen4_Mtp_Verify_Result {
	ensure(rng != nil, "sampler must not be nil")
	ensure(len(draft_tokens) <= QWEN4_MTP_MAX_DRAFTS, "MTP draft window exceeds supported maximum")
	ensure(len(draft_tokens) == 0 || len(draft_probs)%len(draft_tokens) == 0, "draft probabilities must contain whole vocabulary rows")
	vocab := 0
	if len(draft_tokens) > 0 {
		vocab = len(draft_probs)/len(draft_tokens)
	}
	ensure(vocab > 0 || len(draft_tokens) == 0, "draft probability rows must not be empty")
	ensure(len(target_probs) == (len(draft_tokens)+1)*vocab, "target probabilities must contain K+1 vocabulary rows")
	result: Qwen4_Mtp_Verify_Result
	for draft, i in draft_tokens {
		ensure(draft >= 0 && int(draft) < vocab, "draft token is outside probability vocabulary")
		q := draft_probs[i*vocab:(i+1)*vocab]
		p := target_probs[i*vocab:(i+1)*vocab]
		q_token := q[draft]
		p_token := p[draft]
		ensure(q_token > 0, "draft token must have positive draft probability")
		accept := p_token >= q_token || next_uniform(rng) < f64(p_token/q_token)
		if accept {
			result.committed_tokens[result.committed_count] = draft
			result.committed_count += 1
			result.accepted_count += 1
			if draft == eos_token {
				result.rollback_needed = i+1 < len(draft_tokens)
				break
			}
			continue
		}

		draw := next_uniform(rng)
		residual_total: f64 = 0
		for token in 0 ..< vocab {
			residual_total += f64(max(p[token]-q[token], 0))
		}
		ensure(residual_total > 0, "rejected token must have non-zero residual mass")
		threshold := draw*residual_total
		mass: f64 = 0
		replacement := vocab-1
		for token in 0 ..< vocab {
			mass += f64(max(p[token]-q[token], 0))
			if threshold < mass {
				replacement = token
				break
			}
		}
		result.committed_tokens[result.committed_count] = i32(replacement)
		result.committed_count += 1
		result.rollback_needed = true
		break
	}
	if result.accepted_count == len(draft_tokens) && (result.committed_count == 0 || result.committed_tokens[result.committed_count-1] != eos_token) {
		bonus_row := target_probs[len(draft_tokens)*vocab:(len(draft_tokens)+1)*vocab]
		bonus := qwen4_mtp_sample_distribution(bonus_row, rng)
		result.committed_tokens[result.committed_count] = i32(bonus)
		result.committed_count += 1
		result.rollback_needed = false
	}
	result.commit_pos_delta = result.committed_count
	return result
}

@(private)
qwen4_mtp_sample_distribution :: proc(probabilities: []f32, rng: ^Sampler) -> int {
	total: f64 = 0
	for probability in probabilities {
		ensure(probability >= 0, "probabilities must be non-negative")
		total += f64(probability)
	}
	ensure(total > 0, "probability distribution must have positive mass")
	threshold := next_uniform(rng)*total
	mass: f64 = 0
	for probability, token in probabilities {
		mass += f64(probability)
		if threshold < mass {
			return token
		}
	}
	return len(probabilities)-1
}
