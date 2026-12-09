package model

// GPU-resident greedy decode chaining for the LFM3 Vulkan executor.
//
// `lfm3_vk_forward_token_argmax` runs one decode step per submission: about
// 6.7 ms of GPU work followed by a ~0.5 ms host gap (fence wait, partial
// read-back, record, submit). `lfm3_vk_forward_greedy_chain` records up to
// `LFM3_VK_CHAIN_MAX_STEPS` of those steps into ONE command buffer, so that
// host gap is paid once per chunk instead of once per token.
//
// The chain is closed on the device: step s's `lfm3_argmax` leaves its
// per-workgroup candidates in `argmax_partials`, and step s + 1's indirect
// embed (`lfm3_embed_indirect_q6_k.comp`) finishes that reduction on the GPU,
// publishes the winner into a host-visible token sink and looks up its
// embedding row. The host only finishes the argmax of each chunk's last step
// (a 1 KiB scan that also produces the next chunk's input token) and copies
// the sink after the single fence wait.
//
// Bit-exactness: the indirect embed dequantizes with the exact lane math of
// `lfm3_embed_q6_k.comp`, both argmax finishes compare the same ordered-bit
// keys with the same lowest-index tie-break, and every layer dispatch between
// the two paths issues the same pipelines, descriptor sets and push constants
// at the same positions. The chain therefore reproduces the step-by-step
// token stream bit for bit (pinned by `lfm3_vk_chain_test.odin`).
//
// State: a chunk writes KV slots and ShortConv history for every position it
// covers, including positions past an EOS truncation, which are simply never
// attended (attention is causal). The executor's step-by-step prefetch is
// invalidated after a chain run, so the two paths can be mixed freely.
//
// This file only adds objects; the executor itself is untouched. A chain owns
// a pipeline, one descriptor set and one host-visible sink and must be
// initialized with `lfm3_vk_chain_init` before its first forward.

import "core:time"
import "vendor:vulkan"
import vk "../vk"

// LFM3_VK_CHAIN_MAX_STEPS is the deepest greedy chain one submission records.
// Eight steps amortize the host gap enough to leave the token GPU-bound while
// keeping the recorded command buffer (8 * ~200 dispatches) cheap to re-record.
LFM3_VK_CHAIN_MAX_STEPS :: 8

// Push constants of shaders/lfm3_embed_indirect_q6_k.comp. The indirect embed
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
	// The indirect embed pipeline: argmax finish + Q6_K lookup in one dispatch.
	embed_indirect:    vk.Compute_Pipeline,
	// Binds the embedding table, the argmax partial buffer, the token sink
	// and row 0 of the hidden-state arena, in that binding order.
	ds_embed_indirect: vulkan.DescriptorSet,
	// Host-visible u32 sink; sink[s] receives the token fed into chunk-local
	// step s, which the host copies out after the fence wait.
	out_tokens:        vk.Buffer,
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

	shader, shader_err := vk.load_shader("lfm3_embed_indirect_q6_k.spv", ex.allocator)
	if shader_err != .None {
		return .Shader_Missing
	}
	defer vk.destroy_shader(&shader, ex.allocator)
	pipeline, pipeline_err := vk.create_compute_pipeline(
		&ex.ctx,
		shader.words,
		4,
		size_of(Lfm3_Vk_Chain_Params),
	)
	if pipeline_err != .None {
		return .Pipeline_Failed
	}
	chain.embed_indirect = pipeline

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

	slice := lfm3_vk_gpu_slice
	if set_err := lfm3_vk_make_set_into(
		ex,
		&chain.embed_indirect,
		&chain.ds_embed_indirect,
		slice(ex, ex.token_embd),
		lfm3_vk_host_slice(&ex.argmax_partials),
		lfm3_vk_host_slice(&chain.out_tokens),
		slice(ex, ex.acts.x_a),
	); set_err != .None {
		return set_err
	}

	chain.ready = true
	return .None
}

// lfm3_vk_chain_destroy releases the chain's pipeline and buffer. The
// descriptor set dies with the executor's pool. A zeroed chain destroys
// cleanly, and so does a second call.
lfm3_vk_chain_destroy :: proc(ex: ^LFM3_Vk_Executor, chain: ^LFM3_Vk_Chain) {
	if chain == nil {
		return
	}
	if ex != nil && ex.ctx.device != nil {
		vk.destroy_compute_pipeline(&ex.ctx, &chain.embed_indirect)
		vk.destroy_buffer(&ex.ctx, &chain.out_tokens)
	}
	chain^ = {}
}

// ---------------------------------------------------------------------------
// Recording
// ---------------------------------------------------------------------------

// lfm3_vk_chain_record_step records one greedy decode step at absolute
// position `pos` into `command`: embedding, every layer, final norm, tied LM
// head and argmax.
//
// `indirect` selects the embedding source. Step 0 of a chunk (and of the whole
// chain) reads the token id the host wrote into `token_buffer`; every later
// step takes the previous step's argmax straight from the partial buffer and
// publishes it into `sink[slot]`. The dispatch sequence otherwise mirrors
// `lfm3_vk_record` at `tokens == 1` exactly, which is what makes the chain
// bit-identical to the step-by-step path.
//
// The caller inserts the barrier between steps (argmax writes must be
// published before the next step's indirect embed reads the partials) and
// after the embedding. The GPU timestamp pass is not recorded here: a chain
// is a throughput path and each timestamp drains the pipeline.
@(private)
lfm3_vk_chain_record_step :: proc(
	ex: ^LFM3_Vk_Executor,
	chain: ^LFM3_Vk_Chain,
	command: ^vk.Command,
	pos: int,
	indirect: bool,
	slot: int,
) {
	cfg := &ex.cfg
	ff := cfg.feed_forward_length

	if indirect {
		params := Lfm3_Vk_Chain_Params {
			n_embd = u32(cfg.embedding_length),
			groups = u32(ex.argmax_groups),
			slot   = u32(slot),
		}
		vk.cmd_bind_pipeline(command, &chain.embed_indirect)
		lfm3_vk_bind_set(command, chain.ds_embed_indirect)
		vk.cmd_push_constants(command, &chain.embed_indirect, &params, size_of(params))
		// One workgroup per (token, 256-element embedding block), token 0.
		vk.cmd_dispatch(command, u32(cfg.embedding_length / 256))
	} else {
		lfm3_vk_dispatch_embed(ex, command, 1)
	}
	vk.cmd_barrier_compute(command)

	for layer_index in 0 ..< cfg.block_count {
		layer := &ex.layers[layer_index]

		// The first layer's attention norm; later layers take their norm input
		// from the previous layer's fused tail.
		if layer_index == 0 {
			lfm3_vk_dispatch_norm(ex, command, layer.ds_norm, 1)
			vk.cmd_barrier_compute(command)
		}

		switch layer.kind {
		case .ShortConv:
			lfm3_vk_dispatch_matmul(ex, command, layer.ds_in_proj_g, layer.ds_in_proj_m, layer.shortconv_in_proj, 1)
			vk.cmd_barrier_compute(command)
			lfm3_vk_dispatch_conv(ex, command, layer.ds_conv, 1)
			vk.cmd_barrier_compute(command)
			lfm3_vk_dispatch_matmul(ex, command, layer.ds_out_proj_g, layer.ds_out_proj_m, layer.shortconv_out_proj, 1)
			vk.cmd_barrier_compute(command)
		case .Full_Attn, .SWA_Attn:
			// q, k, v and the gate are independent: one barrier covers all four.
			lfm3_vk_dispatch_matmul(ex, command, layer.ds_q_g, layer.ds_q_m, layer.attn_q, 1)
			lfm3_vk_dispatch_matmul(ex, command, layer.ds_k_g, layer.ds_k_m, layer.attn_k, 1)
			lfm3_vk_dispatch_matmul(ex, command, layer.ds_v_g, layer.ds_v_m, layer.attn_v, 1)
			lfm3_vk_dispatch_matmul(ex, command, layer.ds_gate_g, layer.ds_gate_m, layer.attn_gate, 1)
			vk.cmd_barrier_compute(command)

			lfm3_vk_dispatch_qk_norm(ex, command, layer, 1, pos)
			vk.cmd_barrier_compute(command)
			lfm3_vk_dispatch_attn(ex, command, layer, 1, pos)
			vk.cmd_barrier_compute(command)
			lfm3_vk_dispatch_matmul(ex, command, layer.ds_attn_out_g, layer.ds_attn_out_m, layer.attn_output, 1)
			vk.cmd_barrier_compute(command)
		}

		// Post attention norm, attention residual and FFN norm in one dispatch.
		lfm3_vk_dispatch_res_norm(ex, command, layer.ds_res_mid, 1, layer.has_post_attention_norm, true)
		vk.cmd_barrier_compute(command)

		if layer.has_fused_gate_up {
			lfm3_vk_dispatch_gate_up(ex, command, layer)
		} else {
			lfm3_vk_dispatch_matmul(ex, command, layer.ds_ffn_gate_g, layer.ds_ffn_gate_m, layer.ffn_gate, 1)
			lfm3_vk_dispatch_matmul(ex, command, layer.ds_ffn_up_g, layer.ds_ffn_up_m, layer.ffn_up, 1)
			vk.cmd_barrier_compute(command)
			lfm3_vk_dispatch_swiglu(ex, command, layer.ds_swiglu, ff)
		}
		vk.cmd_barrier_compute(command)

		lfm3_vk_dispatch_matmul(
			ex,
			command,
			layer.ds_ffn_down_g,
			layer.ds_ffn_down_m,
			layer.ffn_down,
			1,
			layer.ds_ffn_down_s,
		)
		vk.cmd_barrier_compute(command)

		// Post FFN norm, FFN residual and the next layer's attention norm.
		lfm3_vk_dispatch_res_norm(
			ex,
			command,
			layer.ds_res_tail,
			1,
			layer.has_post_ffw_norm,
			layer_index + 1 < cfg.block_count,
		)
		vk.cmd_barrier_compute(command)
	}

	// Final RMSNorm of row 0, then the tied LM head and the argmax. The
	// final-norm descriptor may still point at a prefill's last row, so the
	// caller re-binds row 0 before recording.
	lfm3_vk_dispatch_norm(ex, command, ex.ds_final_norm, 1)
	vk.cmd_barrier_compute(command)

	kernel, supported := lfm3_vk_kernel(ex.token_embd.dtype)
	ensure(supported, "LM head dtype has no LFM3 kernel")
	pipeline := lfm3_vk_gemv_pipeline(ex, kernel)
	params, groups := lfm3_vk_gemv_plan(
		ex.token_embd.rows,
		ex.token_embd.cols,
		LFM3_VK_GEMV_ROWS_PER_LANE,
	)
	vk.cmd_bind_pipeline(command, pipeline)
	lfm3_vk_bind_set(command, ex.ds_lm_head)
	vk.cmd_push_constants(command, pipeline, &params, size_of(params))
	vk.cmd_dispatch(command, groups)
	vk.cmd_barrier_compute(command)
	lfm3_vk_dispatch_argmax(ex, command)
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
// one Vulkan command buffer per chunk of up to `LFM3_VK_CHAIN_MAX_STEPS`
// steps, writing the generated tokens into `out_tokens` and returning how
// many were generated.
//
// `initial_token` seeds the chain and is processed at absolute position
// `start_pos`; the token produced at step s lands in `out_tokens[s]` and feeds
// step s + 1 on the device. When `eos_token` is non-negative and appears at
// index e, the chain stops submitting further chunks and returns e + 1. The
// caller should treat `start_pos + generated` as the sequence end: KV slots
// past the truncation point hold phantom steps but are never attended
// (attention is causal), so no cache cleanup is needed.
//
// One fence wait per chunk; no host or device allocation. On an error the
// tokens generated so far stay valid and are counted in `generated`, but the
// executor's decode state has advanced past them.
lfm3_vk_forward_greedy_chain :: proc(
	ex: ^LFM3_Vk_Executor,
	chain: ^LFM3_Vk_Chain,
	initial_token: i32,
	start_pos: int,
	out_tokens: []i32,
	eos_token: i32 = -1,
) -> (
	generated: int,
	err: LFM3_Vk_Error,
) {
	generated = 0
	if ex == nil || chain == nil {
		return 0, .Invalid_Argument
	}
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

	for chunk_start := 0; chunk_start < len(out_tokens); chunk_start += LFM3_VK_CHAIN_MAX_STEPS {
		chunk := min(LFM3_VK_CHAIN_MAX_STEPS, len(out_tokens) - chunk_start)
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

		if prepare_err := lfm3_vk_prepare(ex, []u32{u32(feed)}, start_pos + chunk_start); prepare_err != .None {
			return generated, prepare_err
		}
		// A prefill may have left the final norm pointing at its last row.
		lfm3_vk_bind_final_row(ex, 0)

		record_start := time.tick_now()
		slot := ex.active_slot
		command, command_err := lfm3_vk_cmd_begin(ex, slot)
		if command_err != .None {
			return generated, command_err
		}

		lfm3_vk_chain_record_step(ex, chain, &command, start_pos + chunk_start, false, 0)
		for step in 1 ..< chunk {
			// Publishes the previous step's argmax writes before the next
			// step's indirect embed reads the candidate buffer.
			vk.cmd_barrier_compute(&command)
			lfm3_vk_chain_record_step(ex, chain, &command, start_pos + chunk_start + step, true, step)
		}
		// Make the sink and the final argmax partials visible to the host.
		vk.cmd_barrier_host_read(&command)
		ex.profile.record_ns = u64(time.duration_nanoseconds(time.tick_diff(record_start, time.tick_now())))

		if submit_err := lfm3_vk_submit_async(ex, slot); submit_err != .None {
			return generated, submit_err
		}
		if wait_err := lfm3_vk_wait(ex, slot); wait_err != .None {
			return generated, wait_err
		}
		ex.profile.submit_ns = u64(time.duration_nanoseconds(time.tick_since(record_start)))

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

		if eos_token >= 0 {
			for index in chunk_start ..< generated {
				if out_tokens[index] == eos_token {
					return index + 1, .None
				}
			}
		}
	}
	return generated, .None
}
