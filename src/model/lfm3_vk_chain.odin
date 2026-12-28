package model

// GPU-resident greedy decode chaining for the LFM3 Vulkan executor.
//
// `lfm3_vk_forward_token_argmax` runs one decode step per submission: about
// 6.7 ms of GPU work followed by a ~0.5 ms host gap (fence wait, partial
// read-back, record, submit). `lfm3_vk_forward_greedy_chain` records up to
// `LFM3_VK_CHAIN_MAX_STEPS` of those steps into ONE command buffer, so that
// host gap is paid once per chunk instead of once per token.
//
// The chain is closed on the device: step s's `argmax_partial` leaves its
// per-workgroup candidates in `argmax_partials`, and step s + 1's indirect
// embed (indirect gather) finishes that reduction on the GPU,
// publishes the winner into a host-visible token sink and looks up its
// embedding row. The host only finishes the argmax of each chunk's last step
// (a 1 KiB scan that also produces the next chunk's input token) and copies
// the sink after the single fence wait.
//
// Bit-exactness: the indirect embed dequantizes with the exact lane math of
// the direct gather, both argmax finishes compare the same ordered-bit
// keys with the same lowest-index tie-break, and every layer dispatch between
// the two paths issues the same pipelines, descriptor sets and push constants
// at the same positions. The chain therefore reproduces the step-by-step
// token stream bit for bit (pinned by `lfm3_vk_chain_test.odin`).
//
// State: for EOS-aware chunks, the chain saves ShortConv history between steps
// and restores the checkpoint at the returned position on early EOS. KV slots
// past that position are overwritten by continuation before they are attended.
// The executor invalidates its step-by-step prefetch after a chain run.
//
// This file only adds objects; the executor itself is untouched. A chain owns
// a pipeline, one descriptor set, a host-visible sink and ShortConv checkpoints and must be
// initialized with `lfm3_vk_chain_init` before its first forward.

import "core:fmt"
import "core:strings"
import "core:time"
import "vendor:vulkan"
import tracy "../tracy"
import vk "../vk"

// LFM3_VK_CHAIN_MAX_STEPS is the deepest greedy chain one submission records.
// Eight steps amortize the host gap enough to leave the token GPU-bound while
// keeping the recorded command buffer (8 * ~200 dispatches) cheap to re-record.
LFM3_VK_CHAIN_MAX_STEPS :: 8

// LFM3_VK_CHAIN_BALANCED_STEPS is the chain depth of a Balanced run: two decode
// steps keep each submission near 14 ms, short enough for the compositor to
// interleave, while still halving the per-token host gap.
LFM3_VK_CHAIN_BALANCED_STEPS :: 2

// lfm3_vk_chain_steps is the chain depth an execution profile allows per
// submission. Performance owns the machine and takes the deepest chain.
lfm3_vk_chain_steps :: proc(profile: Execution_Profile) -> int {
	switch profile {
	case .Balanced:
		return LFM3_VK_CHAIN_BALANCED_STEPS
	case .Performance:
		return LFM3_VK_CHAIN_MAX_STEPS
	}
	return LFM3_VK_CHAIN_BALANCED_STEPS
}

@(private)
lfm3_vk_chain_budget_steps :: proc(limit: int, token_ns, target_ns: u64) -> int {
	if token_ns == 0 {
		return 1
	}
	headroom := target_ns - target_ns / 8
	return int(clamp(headroom / token_ns, 1, u64(limit)))
}

// Push constants of the indirect entry in `gather.bento`. The indirect embed
// of chunk-local step s publishes the token that feeds it (the argmax result
// of step s - 1) into sink[s].
@(private)
Lfm3_Vk_Chain_Params :: struct #packed {
	n_embd:   u32,
	groups:   u32,
	slot:     u32,
	reserved: u32,
}

#assert(size_of(Lfm3_Vk_Chain_Params) == 16)

// LFM3_Vk_Chain holds the extra device objects the greedy chain needs. It
// borrows the executor's context and descriptor pool; destroy it before (or
// with) the executor.
LFM3_Vk_Chain :: struct {
	// The indirect embed pipeline: argmax finish + embedding lookup in one dispatch.
	embed_indirect:    vk.Compute_Pipeline,
	embed_name:        [64]u8,
	// Binds the embedding table, the argmax partial buffer, the token sink
	// and row 0 of the hidden-state arena, in that binding order.
	ds_embed_indirect: vulkan.DescriptorSet,
	// Host-visible u32 sink; sink[s] receives the token fed into chunk-local
	// step s, which the host copies out after the fence wait.
	out_tokens:        vk.Buffer,
	conv_checkpoints:  vk.Buffer,
	conv_state_bytes:  u64,
	timing:            vk.Submission_Sample,
	token_ns:          u64,
	next_position:     int,
	ready:             bool,
}

// lfm3_vk_chain_init builds the chain's pipeline, descriptor set and token
// sink from the executor's existing objects. One chain per executor; a chain
// that is already ready is rejected.
lfm3_vk_chain_init :: proc(
	ex: ^LFM3_Vk_Executor,
	chain: ^LFM3_Vk_Chain,
	loc := #caller_location,
) -> (
	err: LFM3_Vk_Error,
) {
	vk.mem_use(.Compute)
	if ex == nil || chain == nil {
		return .Invalid_Argument
	}
	if !ex.kernels_ready {
		return .Invalid_Argument
	}
	if chain.ready {
		return .Invalid_Argument
	}
	chain^ = {}
	defer if err != .None {
		lfm3_vk_chain_destroy(ex, chain)
	}

	name := lfm3_vk_shader_name(chain.embed_name[:], "gather", ex.token_embd.dtype, "_indirect")
	lfm3_vk_load_pipeline(ex, name, 4, size_of(Lfm3_Vk_Chain_Params), &chain.embed_indirect) or_return

	// Host-visible so the post-fence read-back is a plain memcpy.
	buffer, buffer_err := vk.create_buffer(
		&ex.ctx,
		u64(ex.max_batch) * u64(size_of(u32)),
		.Host_Visible,
	)
	if buffer_err != .None {
		return .Buffer_Failed
	}
	chain.out_tokens = buffer
	for layer in ex.layers {
		if layer.kind == .ShortConv && layer.conv_state.rows > 0 {
			chain.conv_state_bytes += layer.conv_state.bytes
		}
	}
	checkpoints := min(LFM3_VK_CHAIN_MAX_STEPS, ex.max_batch) - 1
	if checkpoints > 0 && chain.conv_state_bytes > 0 {
		checkpoint_buffer, checkpoint_err := vk.create_buffer(
			&ex.ctx, u64(checkpoints) * chain.conv_state_bytes, .Device_Local,
			{.TRANSFER_SRC, .TRANSFER_DST},
		)
		if checkpoint_err != .None {
			return .Buffer_Failed
		}
		chain.conv_checkpoints = checkpoint_buffer
	}

	slice := lfm3_vk_gpu_slice
	if set_err := lfm3_vk_make_set_into(
		ex,
		&chain.embed_indirect,
		&chain.ds_embed_indirect,
		slice(ex, ex.token_embd),
		lfm3_vk_host_slice(&ex.argmax_partials),
		slice(ex, ex.acts.x_a),
		lfm3_vk_host_slice(&chain.out_tokens),
	); set_err != .None {
		return set_err
	}

	chain.timing.queries, _ = vk.create_timestamp_queries(&ex.ctx, 2)
	chain.ready = true
	return .None
}

// lfm3_vk_chain_destroy releases the chain's pipeline and buffers. The
// descriptor set dies with the executor's pool. A zeroed chain destroys
// cleanly, and so does a second call.
lfm3_vk_chain_destroy :: proc(ex: ^LFM3_Vk_Executor, chain: ^LFM3_Vk_Chain) {
	if chain == nil {
		return
	}
	if ex != nil && ex.ctx.device != nil {
		vk.destroy_compute_pipeline(&ex.ctx, &chain.embed_indirect)
		vk.destroy_buffer(&ex.ctx, &chain.out_tokens)
		vk.destroy_buffer(&ex.ctx, &chain.conv_checkpoints)
		vk.destroy_timestamp_queries(&ex.ctx, &chain.timing.queries)
	}
	chain^ = {}
}

@(private)
lfm3_vk_chain_copy_conv :: proc(
	ex: ^LFM3_Vk_Executor,
	chain: ^LFM3_Vk_Chain,
	command: ^vk.Command,
	checkpoint: int,
	restore: bool,
) {
	barrier := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_WRITE, .TRANSFER_WRITE},
		dstAccessMask = {.TRANSFER_READ, .TRANSFER_WRITE},
	}
	vulkan.CmdPipelineBarrier(
		command.buffer, {.COMPUTE_SHADER, .TRANSFER}, {.TRANSFER}, {},
		1, &barrier, 0, nil, 0, nil,
	)
	offset := u64(checkpoint) * chain.conv_state_bytes
	for layer, layer_index in ex.layers {
		if layer.kind != .ShortConv || layer.conv_state.rows == 0 {
			continue
		}
		state := layer.conv_state
		vk.cmd_trace_layer(command, layer_index)
		if restore {
			lfm3_vk_spec_copy(command, ex.conv_buffer.handle, chain.conv_checkpoints.handle, state.bytes, state.offset, offset)
		} else {
			lfm3_vk_spec_copy(command, chain.conv_checkpoints.handle, ex.conv_buffer.handle, state.bytes, offset, state.offset)
		}
		offset += state.bytes
	}
	vk.cmd_trace_layer(command, nil)
	if restore {
		lfm3_vk_spec_barrier_from_transfer(command)
	} else {
		lfm3_vk_spec_barrier_from_transfer_and_compute(command)
	}
}

// ---------------------------------------------------------------------------
// Recording
// ---------------------------------------------------------------------------

// lfm3_vk_chain_record_step records one greedy decode step at absolute
// position `pos` into `command`: embedding, every layer, final norm, LM
// head and argmax.
//
// `indirect` selects the embedding source. Step 0 of a chunk (and of the whole
// chain) reads the token id the host wrote into `token_buffer`; every later
// step takes the previous step's argmax straight from the partial buffer and
// publishes it into `sink[slot]`. The layers and the head are recorded by
// `lfm3_vk_record_trunk` and `lfm3_vk_record_head`, which `lfm3_vk_record`
// uses at `tokens == 1` too, which is what makes the chain bit-identical to the
// step-by-step path.
//
// The caller inserts the barrier between steps (argmax writes must be
// published before the next step's indirect embed reads the partials) and
// after the embedding.
@(private)
lfm3_vk_chain_record_step :: proc(
	ex: ^LFM3_Vk_Executor,
	chain: ^LFM3_Vk_Chain,
	command: ^vk.Command,
	pos: int,
	indirect: bool,
	slot: int,
) -> LFM3_Vk_Error {
	cfg := &ex.cfg

	if indirect {
		params := Lfm3_Vk_Chain_Params {
			n_embd = u32(cfg.embedding_length),
			groups = u32(ex.argmax_groups),
			slot   = u32(slot),
		}
		vk.cmd_bind_pipeline(command, &chain.embed_indirect)
		lfm3_vk_bind_set(command, chain.ds_embed_indirect)
		vk.cmd_push_constants(command, &chain.embed_indirect, &params, size_of(params))
		values := lfm3_vk_embed_values_per_block(ex.token_embd.dtype)
		vk.cmd_dispatch(command, u32(cfg.embedding_length / values))
	} else {
		lfm3_vk_dispatch_embed(ex, command, 1)
	}
	vk.cmd_barrier_compute(command)

	// The layers and the logits head are recorded by the same procedures as
	// `lfm3_vk_record`, so the two paths issue an
	// identical dispatch stream.
	lfm3_vk_record_trunk(ex, command, 1, pos) or_return
	lfm3_vk_record_head(ex, command) or_return
	vk.cmd_barrier_compute(command)
	lfm3_vk_dispatch_argmax(ex, command)
	return .None
}

// lfm3_vk_chain_finish_partials reduces the argmax candidates on the host,
// exactly like the finish in `lfm3_vk_forward_token_argmax`: ordered-bit keys
// compare as unsigned integers, ascending scan breaks ties toward the lowest
// token index.
@(private)
lfm3_vk_chain_finish_partials :: proc(ex: ^LFM3_Vk_Executor) -> i32 {
	partials := (cast([^]u32)ex.argmax_partials.mapped)[:ex.argmax_groups * 2]
	best_key := u32(0)
	best_index := u32(0)
	for group in 0 ..< ex.argmax_groups {
		key := partials[group * 2 + 0]
		if key > best_key {
			best_key = key
			best_index = partials[group * 2 + 1]
		}
	}
	return i32(best_index)
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------

// lfm3_vk_forward_greedy_chain greedily decodes `len(out_tokens)` tokens in
// one Vulkan command buffer per chunk of up to `max_steps` steps (clamped to
// 1 ..= `LFM3_VK_CHAIN_MAX_STEPS`), writing the generated tokens into `out_tokens` and returning how
// many were generated.
//
// `initial_token` seeds the chain and is processed at absolute position
// `start_pos`; the token produced at step s lands in `out_tokens[s]` and feeds
// step s + 1 on the device. When `eos_token` is non-negative and appears at
// index e, the chain returns e + 1. The caller can continue at
// `start_pos + generated` with the last generated token. The chain restores
// the ShortConv checkpoint if EOS occurred before the end of the chunk.
//
// One fence wait per chunk and one extra wait if a checkpoint is restored.
// No host or device allocation. On error, the executor state may have advanced
// past the returned tokens.
lfm3_vk_forward_greedy_chain :: proc(
	ex: ^LFM3_Vk_Executor,
	chain: ^LFM3_Vk_Chain,
	initial_token: i32,
	start_pos: int,
	out_tokens: []i32,
	eos_token: i32 = -1,
	max_steps: int = LFM3_VK_CHAIN_MAX_STEPS,
) -> (
	generated: int,
	err: LFM3_Vk_Error,
) {
	stop_tokens := [1]i32{eos_token}
	return lfm3_vk_forward_greedy_chain_stops(
		ex, chain, initial_token, start_pos, out_tokens, stop_tokens[:] if eos_token >= 0 else nil, max_steps,
	)
}

@(private)
lfm3_vk_forward_greedy_chain_stops :: proc(
	ex: ^LFM3_Vk_Executor,
	chain: ^LFM3_Vk_Chain,
	initial_token: i32,
	start_pos: int,
	out_tokens, stop_tokens: []i32,
	max_steps: int,
) -> (
	generated: int,
	err: LFM3_Vk_Error,
) {
	tracy.zone("lfm3.chain")
	generated = 0
	if ex == nil || chain == nil {
		return 0, .Invalid_Argument
	}
	defer vk.mem_sample(&ex.ctx)
	if !ex.kernels_ready || !chain.ready {
		return 0, .Invalid_Argument
	}
	if len(out_tokens) == 0 {
		return 0, .Invalid_Argument
	}
	if initial_token < 0 || u64(initial_token) >= u64(ex.cfg.vocab_size) {
		return 0, .Invalid_Argument
	}
	if start_pos < 0 || chain.out_tokens.mapped == nil || ex.argmax_partials.mapped == nil {
		return 0, .Invalid_Argument
	}

	// The token sink holds one slot per step, sized by the executor's batch.
	step_limit := clamp(max_steps, 1, min(LFM3_VK_CHAIN_MAX_STEPS, ex.max_batch))
	policy := vk.submit_policy(ex.ctx.low_priority)
	if start_pos != chain.next_position {
		chain.token_ns = 0
	}

	for generated < len(out_tokens) {
		chunk_start := generated
		steps := lfm3_vk_chain_budget_steps(step_limit, chain.token_ns, policy.target_ns)
		chunk := min(steps, len(out_tokens) - chunk_start)
		// Never plan past the context end: a short final chunk still runs.
		chunk = min(chunk, ex.max_seq - (start_pos + chunk_start))
		if chunk <= 0 {
			break
		}

		// The token feeding the chunk's first step is known on the host: the
		// seed for the first chunk, the previous chunk's last argmax otherwise.
		feed := initial_token
		if chunk_start > 0 {
			feed = out_tokens[chunk_start - 1]
		}
		// Stop cleanly at the context end rather than erroring out.
		if feed < 0 || u64(feed) >= u64(ex.cfg.vocab_size) {
			break
		}
		if start_pos + chunk_start + chunk > ex.max_seq {
			break
		}
		// The chunk writes K/V rows for every step it records, not just the
		// first one `lfm3_vk_prepare` validates.
		if grow_err := lfm3_vk_ensure_kv_capacity(ex, start_pos + chunk_start + chunk); grow_err != .None {
			return generated, grow_err
		}

		if prepare_err := lfm3_vk_prepare(ex, []u32{u32(feed)}, start_pos + chunk_start); prepare_err != .None {
			return generated, prepare_err
		}
		// A prefill may have left the final norm pointing at its last row.
		lfm3_vk_bind_final_row(ex, 0)

		slot := ex.active_slot
		command, command_err := lfm3_vk_cmd_begin(ex, slot)
		if command_err != .None {
			return generated, command_err
		}

		chain.timing.duration = {}
		vk.cmd_begin_submission_sample(&command, &chain.timing)
		checkpoint_conv := len(stop_tokens) > 0 && chain.conv_checkpoints.handle != 0
		if record_err := lfm3_vk_chain_record_step(
			ex, chain, &command, start_pos + chunk_start, false, 0,
		); record_err != .None {
			_ = lfm3_vk_discard_recording(ex)
			return generated, record_err
		}
		// The dispatches of the buffer at the end of each step.
		when tracy.ENABLED {
			step_ends: [LFM3_VK_CHAIN_MAX_STEPS]u32
			step_ends[0] = vk.cmd_traced_dispatches(&command)
		}
		for step in 1 ..< chunk {
			if checkpoint_conv {
				lfm3_vk_chain_copy_conv(ex, chain, &command, step - 1, false)
			} else {
				// Publishes the previous step's argmax writes before the next
				// step's indirect embed reads the candidate buffer.
				vk.cmd_barrier_compute(&command)
			}
			if record_err := lfm3_vk_chain_record_step(
				ex, chain, &command, start_pos + chunk_start + step, true, step,
			); record_err != .None {
				_ = lfm3_vk_discard_recording(ex)
				return generated, record_err
			}
			when tracy.ENABLED {
				step_ends[step] = vk.cmd_traced_dispatches(&command)
			}
		}
		// Make the sink and the final argmax partials visible to the host.
		vk.cmd_barrier_host_read(&command)
		vk.cmd_end_submission_sample(&command, &chain.timing)

		submit_start := time.tick_now()
		if submit_err := lfm3_vk_submit_async(ex, slot); submit_err != .None {
			return generated, submit_err
		}
		when tracy.ENABLED {
			if tracy.connected() {
				lfm3_vk_chain_trace(start_pos + chunk_start, step_ends[:chunk])
			}
		}
		if wait_err := lfm3_vk_wait(ex, slot, sample = &chain.timing, label = "LFM3 decode"); wait_err != .None {
			return generated, wait_err
		}
		elapsed_ns := chain.timing.duration.gpu_ns
		if elapsed_ns == 0 {
			elapsed_ns = u64(time.duration_nanoseconds(time.tick_since(submit_start)))
		}
		chain.token_ns = (elapsed_ns + u64(chunk) - 1) / u64(chunk)
		chain.next_position = start_pos + chunk_start + chunk

		// The chain invalidates any step-by-step prefetch and keeps the
		// submission slots alternating for the next caller.
		ex.recorded_slot = -1
		ex.active_slot = slot ~ 1

		// The device wrote the chunk's feeding tokens into the sink: slot s
		// holds the token that fed chunk-local step s, which is the argmax
		// result of step s - 1 and therefore out_tokens[chunk_start + s - 1].
		// The host finishes the last step's argmax over the 1 KiB partial
		// buffer, which is also the next chunk's input token.
		sink := (cast([^]u32)chain.out_tokens.mapped)[:ex.max_batch]
		for step in 1 ..< chunk {
			out_tokens[chunk_start + step - 1] = i32(sink[step])
		}
		out_tokens[chunk_start + chunk - 1] = lfm3_vk_chain_finish_partials(ex)
		generated = chunk_start + chunk

		if len(stop_tokens) > 0 {
			for index in chunk_start ..< generated {
				if !lfm3_vk_is_stop_token(out_tokens[index], stop_tokens) {
					continue
				}
				if checkpoint_conv && index + 1 < generated {
					restore_slot := ex.active_slot
					restore, restore_err := lfm3_vk_cmd_begin(ex, restore_slot)
					if restore_err != .None {
						return index + 1, restore_err
					}
					lfm3_vk_chain_copy_conv(ex, chain, &restore, index - chunk_start, true)
					if submit_err := lfm3_vk_submit_async(ex, restore_slot); submit_err != .None {
						return index + 1, submit_err
					}
					if wait_err := lfm3_vk_wait(ex, restore_slot); wait_err != .None {
						return index + 1, wait_err
					}
					ex.active_slot = restore_slot ~ 1
				}
				return index + 1, .None
			}
		}
	}
	return generated, .None
}

// The message of one submitted chain. `step_ends[s]` is the number of dispatches
// of the buffer at the end of step s. The message gives one number when all the
// steps have it, else one number for each step.
@(private)
lfm3_vk_chain_trace :: proc(first: int, step_ends: []u32) {
	same := true
	for end, step in step_ends {
		same &&= end == step_ends[0] * u32(step + 1)
	}
	buffer: [256]u8
	text := strings.builder_from_bytes(buffer[:])
	fmt.sbprintf(&text, "lfm3.chain first=%d steps=%d dispatches=%d", first, len(step_ends), step_ends[0])
	if !same {
		for step in 1 ..< len(step_ends) {
			fmt.sbprintf(&text, ",%d", step_ends[step] - step_ends[step - 1])
		}
	}
	tracy.message(strings.to_string(text))
}

@(private)
lfm3_vk_is_stop_token :: proc(token: i32, stop_tokens: []i32) -> bool {
	for stop in stop_tokens {
		if stop >= 0 && token == stop {
			return true
		}
	}
	return false
}
