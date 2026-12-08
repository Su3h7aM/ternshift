package model

// Lossless n-gram speculative decoding for the LFM3 Vulkan executor.
//
// `lfm3_vk_generate_speculative` drafts up to `max_draft` tokens with the
// prompt-lookup drafter in `spec_ngram.odin` (about 0.144 µs per draft, no
// allocation), then verifies the draft in ONE Vulkan submission and commits
// `accepted + 1` tokens per step. Drafts are only ever committed after the
// target model itself produced them, so the greedy token stream is identical
// to pure single-token decoding — the test suite pins 0 token differences.
//
// Verification records `draft_len + 1` ordinary decode steps back to back in
// one command buffer, the same trick `lfm3_vk_chain.odin` uses for greedy
// chaining: step k feeds the known token k (the last committed token, then
// the drafts) through the regular `tokens == 1` GEMV graph at position
// `pos + k`, and the argmax candidates of every step are copied into the
// state's per-step partial slots before the next step overwrites the shared
// candidate buffer. Recording the M=1 graph unchanged — rather than the tiled
// GEMM batch path, whose different accumulation order is only cross-path
// agreement, not bit equality — is what makes the output bit-identical to
// `lfm3_vk_forward_token_argmax` by construction. The price is honest: a
// verify pass streams the weights once per drafted token like any decode
// step, so the win over M=1 is the amortised host gap per submission plus
// every accepted token that never pays a fence wait of its own, and rejected
// drafts cost their passes. The benchmark test reports both rates.
//
// Rollback needs no KV work: KV slots are addressed by absolute position, so
// rewinding `pos` abandons the rejected suffix (it is never attended again,
// because attention is causal) and the bonus token overwrites its slot when
// it is fed. ShortConv state is the exception — it is a rolling history, not
// position-addressed — so the verify pass snapshots every layer's conv state
// after each input (13 layers x 3 taps x 2048 floats is about 312 KiB per
// snapshot, 1.5 MiB for a draft of 4) into one device-local buffer, and a
// partial rejection restores the snapshot taken after the last accepted
// input with one copy per ShortConv layer in a follow-up submission.
//
// The executor must already hold the prompt's state: the caller prefills it
// (reset + `lfm3_vk_forward_batch`) exactly as for the greedy chain, and
// `first_token` — usually the prefill's argmax — is fed at `start_pos`. The
// prompt tokens themselves are only ingested into the drafter here. Destroy
// the spec state before (or with) the executor: its descriptor sets live in
// the executor's pool.

import "core:mem"
import "vendor:vulkan"
import vk "../vk"

// LFM3_Vk_Spec_State is the pre-allocated speculative decoding state: the
// n-gram drafter, one tiny host-visible token buffer and embed descriptor set
// per verify step (step k reads its token from buffer k at offset zero, so no
// descriptor is ever rewritten), the per-step argmax candidate slots, the
// per-step ShortConv snapshots and the host scratch the loop reuses. Nothing
// allocates after init.
LFM3_Vk_Spec_State :: struct {
	exec:            ^LFM3_Vk_Executor,
	allocator:       mem.Allocator,
	drafter:         Ngram_Drafter,
	max_draft:       int,

	token_buffers:   []vk.Buffer,
	embed_sets:      []vulkan.DescriptorSet,
	argmax_slots:    vk.Buffer,
	conv_snapshots:  vk.Buffer,
	conv_offsets:    []u64,
	conv_slot_bytes: u64,

	draft:           []i32,
	inputs:          []i32,
	targets:         []i32,
	ready:           bool,
}

// lfm3_vk_spec_init prepares a spec state for `exec`: a drafter over a window
// of `max_tokens` tokens drafting up to `max_draft` tokens, `max_draft + 1`
// verify steps of token buffers, candidate slots and ShortConv snapshots.
// The executor must already be initialised. Destroy with
// `lfm3_vk_spec_destroy` before the executor.
lfm3_vk_spec_init :: proc(
	s: ^LFM3_Vk_Spec_State,
	exec: ^LFM3_Vk_Executor,
	max_tokens: int,
	max_draft: int = 4,
) -> (
	err: LFM3_Vk_Error,
) {
	if s == nil || exec == nil || !exec.kernels_ready {
		return .Invalid_Argument
	}
	if max_tokens < NGRAM_MIN_WINDOW || max_draft < 1 {
		return .Invalid_Argument
	}
	if s.ready {
		return .Invalid_Argument
	}
	steps := max_draft + 1
	s^ = {}
	s.exec = exec
	s.allocator = exec.allocator
	if s.allocator.procedure == nil {
		s.allocator = context.allocator
	}
	s.max_draft = max_draft
	defer if err != .None {
		lfm3_vk_spec_destroy(s)
	}

	if !ngram_drafter_init(&s.drafter, max_tokens, max_draft, s.allocator) {
		return .Out_Of_Memory
	}

	s.token_buffers = make([]vk.Buffer, steps, s.allocator)
	s.embed_sets = make([]vulkan.DescriptorSet, steps, s.allocator)
	if s.token_buffers == nil || s.embed_sets == nil {
		return .Out_Of_Memory
	}
	for step in 0 ..< steps {
		buffer, buffer_err := vk.create_buffer(&exec.ctx, u64(size_of(u32)), .Host_Visible)
		if buffer_err != .None {
			return .Buffer_Failed
		}
		s.token_buffers[step] = buffer
		if set_err := lfm3_vk_make_set_into(
			exec,
			&exec.pipes.embed,
			&s.embed_sets[step],
			lfm3_vk_gpu_slice(exec, exec.token_embd),
			lfm3_vk_host_slice(&s.token_buffers[step]),
			lfm3_vk_gpu_slice(exec, exec.acts.x_a),
		); set_err != .None {
			return set_err
		}
	}

	partials, partials_err := lfm3_vk_create_cached_buffer(
		exec,
		u64(steps) * u64(exec.argmax_groups) * 2 * u64(size_of(u32)),
	)
	if partials_err != .None {
		return .Buffer_Failed
	}
	s.argmax_slots = partials

	// ShortConv snapshot layout: the live conv_state range of every ShortConv
	// layer, packed in layer order. Non-conv layers keep a zero offset and
	// contribute nothing.
	s.conv_offsets = make([]u64, len(exec.layers), s.allocator)
	if s.conv_offsets == nil {
		return .Out_Of_Memory
	}
	live_bytes: u64 = 0
	for layer, index in exec.layers {
		if layer.kind == .ShortConv {
			s.conv_offsets[index] = lfm3_vk_align_up(live_bytes, 16)
			live_bytes = s.conv_offsets[index] + u64(layer.conv_state.rows * layer.conv_state.cols * size_of(f32))
		}
	}
	s.conv_slot_bytes = lfm3_vk_align_up(live_bytes, 16)
	if s.conv_slot_bytes > 0 {
		snapshots, snapshots_err := vk.create_buffer(
			&exec.ctx,
			s.conv_slot_bytes * u64(steps),
			.Device_Local,
		)
		if snapshots_err != .None {
			return .Buffer_Failed
		}
		s.conv_snapshots = snapshots
	}

	s.draft = make([]i32, max_draft, s.allocator)
	s.inputs = make([]i32, steps, s.allocator)
	s.targets = make([]i32, steps, s.allocator)
	if s.draft == nil || s.inputs == nil || s.targets == nil {
		return .Out_Of_Memory
	}

	s.ready = true
	return .None
}

// lfm3_vk_spec_destroy releases the drafter, buffers and host scratch. The
// embed descriptor sets belong to the executor's pool and die with it, so the
// spec state must be destroyed before (or with) the executor that created it.
// A zeroed state and a second call are no-ops.
lfm3_vk_spec_destroy :: proc(s: ^LFM3_Vk_Spec_State) {
	if s == nil {
		return
	}
	allocator := s.allocator
	if allocator.procedure == nil {
		allocator = context.allocator
	}
	if s.exec != nil && s.exec.ctx.device != nil {
		ctx := &s.exec.ctx
		for &buffer in s.token_buffers {
			vk.destroy_buffer(ctx, &buffer)
		}
		vk.destroy_buffer(ctx, &s.argmax_slots)
		vk.destroy_buffer(ctx, &s.conv_snapshots)
	}
	ngram_drafter_destroy(&s.drafter)
	if len(s.token_buffers) > 0 {
		delete(s.token_buffers, allocator)
	}
	if len(s.embed_sets) > 0 {
		delete(s.embed_sets, allocator)
	}
	if len(s.conv_offsets) > 0 {
		delete(s.conv_offsets, allocator)
	}
	if len(s.draft) > 0 {
		delete(s.draft, allocator)
	}
	if len(s.inputs) > 0 {
		delete(s.inputs, allocator)
	}
	if len(s.targets) > 0 {
		delete(s.targets, allocator)
	}
	s^ = {}
}

// ---------------------------------------------------------------------------
// Recording
// ---------------------------------------------------------------------------

// lfm3_vk_spec_barrier_to_transfer publishes shader writes to the transfer
// stage so the per-step captures can copy them out of the state arena.
@(private)
lfm3_vk_spec_barrier_to_transfer :: proc(command: ^vk.Command) {
	barrier := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_WRITE},
		dstAccessMask = {.TRANSFER_READ},
	}
	vulkan.CmdPipelineBarrier(
		command.buffer,
		{.COMPUTE_SHADER},
		{.TRANSFER},
		{},
		1,
		&barrier,
		0,
		nil,
		0,
		nil,
	)
}

// lfm3_vk_spec_barrier_from_transfer publishes the capture copies before the
// next verify step's embedding reads the activation arena again.
@(private)
lfm3_vk_spec_barrier_from_transfer :: proc(command: ^vk.Command) {
	barrier := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.TRANSFER_WRITE},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	vulkan.CmdPipelineBarrier(
		command.buffer,
		{.TRANSFER},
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

// lfm3_vk_spec_copy records one buffer-to-buffer region copy.
@(private)
lfm3_vk_spec_copy :: proc(
	command: ^vk.Command,
	dst, src: vulkan.Buffer,
	size, dst_offset, src_offset: u64,
) {
	region := vulkan.BufferCopy {
		srcOffset = vulkan.DeviceSize(src_offset),
		dstOffset = vulkan.DeviceSize(dst_offset),
		size      = vulkan.DeviceSize(size),
	}
	vulkan.CmdCopyBuffer(command.buffer, src, dst, 1, &region)
}

// lfm3_vk_spec_record_step records one verify step at absolute position
// `pos`: the embed dispatch of step `step` differs from the chain's only in
// the token source (this step's own token buffer, holding an input the host
// already knows), and the step closes by capturing its argmax candidates and
// the ShortConv state it just produced. Every other dispatch mirrors
// `lfm3_vk_chain_record_step`, which is the `tokens == 1` record of
// `lfm3_vk_record`, so a verify pass reproduces M=1 logits bit for bit.
@(private)
lfm3_vk_spec_record_step :: proc(
	ex: ^LFM3_Vk_Executor,
	spec: ^LFM3_Vk_Spec_State,
	command: ^vk.Command,
	pos: int,
	step: int,
) {
	cfg := &ex.cfg
	ff := cfg.feed_forward_length

	params := Lfm3_Vk_Embed_Params {
		n_tokens = 1,
		n_embd   = u32(cfg.embedding_length),
	}
	vk.cmd_bind_pipeline(command, &ex.pipes.embed)
	lfm3_vk_bind_set(command, spec.embed_sets[step])
	vk.cmd_push_constants(command, &ex.pipes.embed, &params, size_of(params))
	vk.cmd_dispatch(command, u32(cfg.embedding_length / 256))
	vk.cmd_barrier_compute(command)

	for layer_index in 0 ..< cfg.block_count {
		layer := &ex.layers[layer_index]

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

	lfm3_vk_dispatch_norm(ex, command, ex.ds_final_norm, 1)
	vk.cmd_barrier_compute(command)

	kernel, supported := lfm3_vk_kernel(ex.token_embd.dtype)
	ensure(supported, "LM head dtype has no LFM3 kernel")
	pipeline := lfm3_vk_gemv_pipeline(ex, kernel)
	lm_params, lm_groups := lfm3_vk_gemv_plan(
		ex.token_embd.rows,
		ex.token_embd.cols,
		LFM3_VK_GEMV_ROWS_PER_LANE,
	)
	vk.cmd_bind_pipeline(command, pipeline)
	lfm3_vk_bind_set(command, ex.ds_lm_head)
	vk.cmd_push_constants(command, pipeline, &lm_params, size_of(lm_params))
	vk.cmd_dispatch(command, lm_groups)
	vk.cmd_barrier_compute(command)
	lfm3_vk_dispatch_argmax(ex, command)

	// Capture this step's candidates and conv state before the next step
	// overwrites both. Snapshot `step` is the state after the first
	// `step + 1` verify inputs were consumed, which is exactly the state a
	// rollback to `accepted_count == step` needs.
	lfm3_vk_spec_barrier_to_transfer(command)
	partials_bytes := u64(ex.argmax_groups) * 2 * u64(size_of(u32))
	lfm3_vk_spec_copy(
		command,
		spec.argmax_slots.handle,
		ex.argmax_partials.handle,
		partials_bytes,
		u64(step) * partials_bytes,
		0,
	)
	if spec.conv_snapshots.handle != 0 {
		for layer, index in ex.layers {
			if layer.kind != .ShortConv {
				continue
			}
			size := u64(layer.conv_state.rows * layer.conv_state.cols * size_of(f32))
			if size == 0 {
				continue
			}
			lfm3_vk_spec_copy(
				command,
				spec.conv_snapshots.handle,
				ex.state_buffer.handle,
				size,
				u64(step) * spec.conv_slot_bytes + spec.conv_offsets[index],
				layer.conv_state.offset,
			)
		}
	}
	lfm3_vk_spec_barrier_from_transfer(command)
}

// lfm3_vk_spec_finish_slot reduces one captured step's argmax candidates on
// the host exactly like `lfm3_vk_chain_finish_partials`: ordered-bit keys
// compare as unsigned integers, ascending scan breaks ties toward the lowest
// token index.
@(private)
lfm3_vk_spec_finish_slot :: proc(ex: ^LFM3_Vk_Executor, spec: ^LFM3_Vk_Spec_State, step: int) -> i32 {
	groups := ex.argmax_groups
	base := step * groups * 2
	partials := (cast([^]u32)spec.argmax_slots.mapped)[base:base + groups * 2]
	best_key := u32(0)
	best_index := u32(0)
	for group in 0 ..< groups {
		key := partials[group * 2 + 0]
		if key > best_key {
			best_key = key
			best_index = partials[group * 2 + 1]
		}
	}
	return i32(best_index)
}

// lfm3_vk_spec_verify feeds `inputs` at positions `pos ..< pos + len(inputs)`
// in one submission and writes each step's greedy argmax into `out_targets`.
// `out_targets[i]` is the target's token after the first i inputs beyond the
// first — the layout `spec_verify_greedy` expects.
@(private)
lfm3_vk_spec_verify :: proc(
	ex: ^LFM3_Vk_Executor,
	spec: ^LFM3_Vk_Spec_State,
	inputs: []i32,
	pos: int,
	out_targets: []i32,
) -> LFM3_Vk_Error {
	ensure(len(out_targets) == len(inputs), "one target per verify input")
	for token, step in inputs {
		ids := (cast([^]u32)spec.token_buffers[step].mapped)[:1]
		ids[0] = u32(token)
	}
	lfm3_vk_bind_final_row(ex, 0)

	slot := ex.active_slot
	command, command_err := lfm3_vk_cmd_begin(ex, slot)
	if command_err != .None {
		return command_err
	}
	for step in 0 ..< len(inputs) {
		lfm3_vk_spec_record_step(ex, spec, &command, pos + step, step)
	}
	if submit_err := lfm3_vk_submit_async(ex, slot); submit_err != .None {
		return submit_err
	}
	if wait_err := lfm3_vk_wait(ex, slot); wait_err != .None {
		return wait_err
	}
	// The verify pass invalidates any step-by-step prefetch, as the chain does.
	ex.recorded_slot = -1
	ex.active_slot = slot ~ 1

	for step in 0 ..< len(inputs) {
		out_targets[step] = lfm3_vk_spec_finish_slot(ex, spec, step)
	}
	return .None
}

// lfm3_vk_spec_restore_conv copies snapshot `accepted` — the ShortConv state
// after the first `accepted + 1` verify inputs — back over the live conv
// ranges. KV needs no restore: rewinding the position abandons the rejected
// suffix, which causal attention never reads again.
@(private)
lfm3_vk_spec_restore_conv :: proc(
	ex: ^LFM3_Vk_Executor,
	spec: ^LFM3_Vk_Spec_State,
	accepted: int,
) -> LFM3_Vk_Error {
	if spec.conv_snapshots.handle == 0 {
		return .None
	}
	slot := ex.active_slot
	command, command_err := lfm3_vk_cmd_begin(ex, slot)
	if command_err != .None {
		return command_err
	}
	for layer, index in ex.layers {
		if layer.kind != .ShortConv {
			continue
		}
		size := u64(layer.conv_state.rows * layer.conv_state.cols * size_of(f32))
		if size == 0 {
			continue
		}
		lfm3_vk_spec_copy(
			&command,
			ex.state_buffer.handle,
			spec.conv_snapshots.handle,
			size,
			layer.conv_state.offset,
			u64(accepted) * spec.conv_slot_bytes + spec.conv_offsets[index],
		)
	}
	if submit_err := lfm3_vk_submit_async(ex, slot); submit_err != .None {
		return submit_err
	}
	if wait_err := lfm3_vk_wait(ex, slot); wait_err != .None {
		return wait_err
	}
	ex.recorded_slot = -1
	ex.active_slot = slot ~ 1
	return .None
}

// ---------------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------------

// lfm3_vk_generate_speculative greedily generates up to `len(out_tokens)`
// tokens with n-gram speculative decoding and returns how many were written.
//
// The executor must already hold the prompt's state ending just before
// `start_pos` (the caller prefills it); `first_token` is fed at `start_pos` —
// typically the prefill's argmax. `prompt` is ingested into the drafter only
// (plus `first_token`), so it should be the token sequence the executor
// prefilled. Each step drafts with the drafter, falls back to a plain
// `lfm3_vk_forward_token_argmax` when there is no draft, and otherwise
// verifies `[cur, drafts...]` in one submission, commits the accepted prefix
// plus the target's bonus token, restores the exact ShortConv state on a
// partial rejection and ingests the committed tokens into the drafter.
//
// The token stream is bit-identical to pure M=1 greedy decoding. `eos_token`
// stops generation after the token that equals it is written; a negative
// value disables the check. On an error the tokens written so far stay valid
// and are counted in `generated`, but the executor's decode state has
// advanced past them. `stats` accumulates acceptance over the call: steps,
// drafted and accepted counts, committed tokens, acceptance rate and average
// tokens per step (E[L]).
lfm3_vk_generate_speculative :: proc(
	ex: ^LFM3_Vk_Executor,
	spec: ^LFM3_Vk_Spec_State,
	prompt: []i32,
	first_token: i32,
	start_pos: int,
	out_tokens: []i32,
	eos_token: i32 = -1,
) -> (
	generated: int,
	stats: Spec_Stats,
	err: LFM3_Vk_Error,
) {
	if ex == nil || spec == nil || !spec.ready || !ex.kernels_ready {
		return 0, {}, .Invalid_Argument
	}
	if len(out_tokens) == 0 {
		return 0, {}, .Invalid_Argument
	}
	if first_token < 0 || u64(first_token) >= u64(ex.cfg.vocab_size) {
		return 0, {}, .Invalid_Argument
	}
	if start_pos < 0 || spec.argmax_slots.mapped == nil {
		return 0, {}, .Invalid_Argument
	}
	for token in prompt {
		if token < 0 || u64(token) >= u64(ex.cfg.vocab_size) {
			return 0, {}, .Invalid_Argument
		}
	}

	ngram_drafter_reset(&spec.drafter)
	ngram_drafter_ingest(&spec.drafter, prompt)
	ngram_drafter_ingest(&spec.drafter, []i32{first_token})

	targets := spec.targets
	pos := start_pos
	cur := first_token

	for generated < len(out_tokens) {
		room := ex.max_seq - pos
		if room <= 0 {
			break
		}

		draft_len := ngram_drafter_draft(&spec.drafter, spec.draft)
		// The bonus token needs a slot in `out_tokens` and every verify input
		// needs a sequence position; clamp the draft to both.
		draft_len = min(draft_len, len(out_tokens) - generated - 1)
		draft_len = min(draft_len, room - 1)

		if draft_len <= 0 {
			next, step_err := lfm3_vk_forward_token_argmax(ex, u32(cur), pos)
			if step_err != .None {
				return generated, stats, step_err
			}
			result := spec_result(0, i32(next))
			spec_stats_record(&stats, 0, result)
			out_tokens[generated] = i32(next)
			generated += 1
			ngram_drafter_ingest(&spec.drafter, []i32{i32(next)})
			cur = i32(next)
			pos += 1
			if i32(next) == eos_token && eos_token >= 0 {
				break
			}
			continue
		}

		inputs := spec.inputs[:draft_len + 1]
		inputs[0] = cur
		copy(inputs[1:], spec.draft[:draft_len])
		for token in inputs {
			if token < 0 || u64(token) >= u64(ex.cfg.vocab_size) {
				return generated, stats, .Invalid_Argument
			}
		}
		if verify_err := lfm3_vk_spec_verify(ex, spec, inputs, pos, targets[:draft_len + 1]); verify_err != .None {
			return generated, stats, verify_err
		}

		result := spec_verify_greedy(spec.draft[:draft_len], targets[:draft_len + 1])
		accepted := result.accepted_count
		if accepted < draft_len {
			if restore_err := lfm3_vk_spec_restore_conv(ex, spec, accepted); restore_err != .None {
				return generated, stats, restore_err
			}
		}

		// An EOS inside the committed block truncates the output write (and
		// the stats) at the EOS token; the restored state already matches
		// the accepted prefix the caller asked to keep.
		written := result.committed_len
		written_accepted := accepted
		stop := false
		if eos_token >= 0 {
			for j in 0 ..< accepted {
				if spec.draft[j] == eos_token {
					written = j + 1
					written_accepted = j
					stop = true
					break
				}
			}
			if !stop && result.bonus_token == eos_token {
				stop = true
			}
		}

		adjusted := result
		adjusted.accepted_count = written_accepted
		adjusted.committed_len = written
		spec_stats_record(&stats, draft_len, adjusted)

		copy(out_tokens[generated:], spec.draft[:written_accepted])
		if written > written_accepted {
			out_tokens[generated + written_accepted] = result.bonus_token
		}
		if written_accepted > 0 {
			ngram_drafter_ingest(&spec.drafter, spec.draft[:written_accepted])
		}
		if written > written_accepted {
			ngram_drafter_ingest(&spec.drafter, []i32{result.bonus_token})
		}
		generated += written
		cur = result.bonus_token
		pos += result.committed_len
		if stop {
			break
		}
	}
	return generated, stats, .None
}
