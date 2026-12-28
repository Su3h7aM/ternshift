package model

import "core:mem"
import "vendor:vulkan"
import tracy "../tracy"
import vk "../vk"

// lfm3_vk_decision_forward is the Vulkan `lfm3_decision_forward`: one packed
// decision set through a noncausal LFM3, returning `len(readout_positions)`
// logit rows (row-major, `vocab_size` wide) owned by `allocator`.
//
// The whole set is one pass from position 0: ShortConv layers start from zero
// state and stay causal, SWA layers stay causal, and full-attention layers see
// the whole set through the scope mask (`attn_gqa` PrefillSpec.Mask Scope).
// Full attention cannot be split across query chunks, so a set larger than the
// executor's batch (`options.max_batch`) is rejected with `.Batch_Too_Large`,
// as are more readouts than `options.score_batch`. Only the readout rows are
// gathered, normed and projected through the LM head.
lfm3_vk_decision_forward :: proc(
	ex: ^LFM3_Vk_Executor,
	tokens, scopes, readout_positions: []i32,
	embed_spans: []Embedding_Span = nil,
	allocator := context.allocator,
) -> (
	logits: []f32,
	err: LFM3_Vk_Error,
) {
	view, run_err := lfm3_vk_decision_run(ex, tokens, scopes, readout_positions, embed_spans)
	if run_err != .None {
		return nil, run_err
	}
	output, alloc_err := make([]f32, len(view), allocator)
	if alloc_err != nil {
		return nil, .Out_Of_Memory
	}
	tracy.zone("lfm3.logits_copy")
	mem.copy(raw_data(output), raw_data(view), len(output) * size_of(f32))
	return output, .None
}

// lfm3_vk_decision_forward_borrow runs the same pass and returns the logits in
// the executor's mapped readback buffer. The view stays valid until the next
// forward pass on `ex`.
lfm3_vk_decision_forward_borrow :: proc(
	ex: ^LFM3_Vk_Executor,
	tokens, scopes, readout_positions: []i32,
	embed_spans: []Embedding_Span = nil,
) -> (
	logits: []f32,
	err: LFM3_Vk_Error,
) {
	return lfm3_vk_decision_run(ex, tokens, scopes, readout_positions, embed_spans)
}

@(private)
lfm3_vk_decision_run :: proc(
	ex: ^LFM3_Vk_Executor,
	tokens, scopes, readout_positions: []i32,
	embed_spans: []Embedding_Span = nil,
) -> (
	logits: []f32,
	err: LFM3_Vk_Error,
) {
	tracy.zone("lfm3.decision")
	if ex == nil || !ex.kernels_ready || ex.cfg.causal || ex.scope_buffer.mapped == nil {
		return nil, .Invalid_Argument
	}
	count := len(tokens)
	readouts := len(readout_positions)
	if count == 0 || len(scopes) != count || readouts == 0 || readouts > count {
		return nil, .Invalid_Argument
	}
	if count > ex.max_batch || readouts > ex.score_batch {
		return nil, .Batch_Too_Large
	}
	if count > 1 &&
	   (ex.pipes.attn_prefill_scope.pipeline == 0 || !lfm3_vk_attn_prefill_ok(ex, &ex.cfg)) {
		return nil, .Unsupported_Device
	}
	ids := make([]u32, count, context.temp_allocator)
	for token, index in tokens {
		if token < 0 || int(token) >= ex.token_embd.rows || scopes[index] < 0 {
			return nil, .Invalid_Argument
		}
		ids[index] = u32(token)
	}
	for position in readout_positions {
		if position < 0 || int(position) >= count {
			return nil, .Invalid_Argument
		}
	}
	width := ex.cfg.embedding_length
	span_end := 0
	for span in embed_spans {
		if width <= 0 ||
		   span.start < span_end ||
		   span.count <= 0 ||
		   span.start > count - span.count {
			return nil, .Invalid_Argument
		}
		if span.device_buffer == nil &&
		   (len(span.rows) % width != 0 || len(span.rows) / width != span.count) {
			return nil, .Invalid_Argument
		}
		span_end = span.start + span.count
	}
	if len(embed_spans) > 0 && ex.overlay_buffer.handle == 0 {
		vk.mem_use(.Staging)
		ex.overlay_buffer = lfm3_vk_create_cached_buffer(
			ex,
			u64(ex.max_batch) * u64(width) * size_of(f32),
		) or_return
	}

	lfm3_vk_reset_sequence(ex) or_return
	lfm3_vk_discard_recording(ex) or_return
	lfm3_vk_prepare(ex, ids, 0) or_return
	copy((cast([^]i32)ex.scope_buffer.mapped)[:count], scopes)
	lfm3_vk_stage_overlay(
		ex,
		Multimodal_Input{tokens = ids, embed_spans = embed_spans},
		0,
		count,
		0,
	) or_return
	defer {
		clear(&ex.overlay_regions)
		clear(&ex.overlay_sources)
		ex.overlay_tokens = 0
	}
	ex.decision_pass = true
	defer ex.decision_pass = false
	defer vk.mem_sample(&ex.ctx)

	// Record the whole pass, including the ShortConv reset and the readout
	// gather/norm/LM head, as a chain of short layer-slice submissions.
	balanced := ex.ctx.low_priority
	preferred := balanced ? LFM3_VK_BALANCED_GENERATION_LAYERS : LFM3_VK_PERFORMANCE_PASS_LAYERS
	slice_layers := vk.cmd_slice_layers(ex.cfg.block_count, preferred, LFM3_VK_PASS_SLICE_MAX)
	slice_count := (ex.cfg.block_count + slice_layers - 1) / slice_layers
	submitted: [LFM3_VK_PASS_SLICE_MAX]vulkan.CommandBuffer
	ended := 0
	record_failed: LFM3_Vk_Error = .None
	for slice in 0 ..< slice_count {
		first_layer := slice * slice_layers
		end_layer := min(first_layer + slice_layers, ex.cfg.block_count)
		command, command_err := lfm3_vk_pass_cmd_begin(ex, slice, first_layer)
		if command_err != .None {
			record_failed = command_err
			break
		}
		if slice == 0 {
			lfm3_vk_record_conv_reset(ex, &command)
		}
		if record_err := lfm3_vk_record(ex, &command, count, 0, false, false, 0, first_layer, end_layer); record_err != .None {
			record_failed = record_err
			break
		}
		if end_layer == ex.cfg.block_count {
			if readout_err := lfm3_vk_record_decision_readout(
				ex, &command, readout_positions, readouts,
			); readout_err != .None {
				record_failed = readout_err
				break
			}
		}
		if end_err := lfm3_vk_pass_cmd_end(ex, &command); end_err != .None {
			record_failed = end_err
			break
		}
		submitted[ended] = command.buffer
		ended += 1
	}
	if record_failed != .None {
		ex.submission_failed = true
		return nil, record_failed
	}
	if err := vk.cmd_submit_chain_wait(
		&ex.ctx,
		submitted[:ended],
		&ex.pass_fence,
		"LFM3 decision",
	); err != .None {
		ex.submission_failed = true
		return nil, .Submit_Failed
	}
	for buffer in submitted[:ended] {
		vk.gpu_trace_retire(&ex.ctx, buffer)
	}

	vocab := ex.cfg.vocab_size
	count_out := readouts * vocab
	view := (cast([^]f32)ex.score_staging.mapped)[:count_out]
	return view, .None
}

// lfm3_vk_record_conv_reset records the ShortConv history clear in the first
// slice of a decision pass, replacing a separate one-shot fill submission.
@(private)
lfm3_vk_record_conv_reset :: proc(ex: ^LFM3_Vk_Executor, command: ^vk.Command) {
	if ex.conv_bytes == 0 {
		return
	}
	before := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.MEMORY_WRITE},
		dstAccessMask = {.TRANSFER_WRITE},
	}
	vulkan.CmdPipelineBarrier(
		command.buffer,
		{.ALL_COMMANDS},
		{.TRANSFER},
		{},
		1,
		&before,
		0,
		nil,
		0,
		nil,
	)
	_ = vk.cmd_fill_buffer(command, &ex.conv_buffer)
	after := vulkan.MemoryBarrier {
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
		&after,
		0,
		nil,
		0,
		nil,
	)
}

// lfm3_vk_record_decision_readout gathers the readout rows of the last hidden
// state into `h`, normalizes and projects only those rows, and publishes the
// logits to the host-visible staging buffer, all inside the last pass slice.
@(private)
lfm3_vk_record_decision_readout :: proc(
	ex: ^LFM3_Vk_Executor,
	command: ^vk.Command,
	readout_positions: []i32,
	readouts: int,
) -> LFM3_Vk_Error {
	row_bytes := u64(ex.cfg.embedding_length) * size_of(f32)
	regions := make([]vulkan.BufferCopy, readouts, context.temp_allocator)
	for position, index in readout_positions {
		regions[index] = {
			srcOffset = vulkan.DeviceSize(ex.final_x.offset + u64(position) * row_bytes),
			dstOffset = vulkan.DeviceSize(ex.acts.h.offset + u64(index) * row_bytes),
			size      = vulkan.DeviceSize(row_bytes),
		}
	}
	to_transfer := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_WRITE},
		dstAccessMask = {.TRANSFER_READ, .TRANSFER_WRITE},
	}
	vulkan.CmdPipelineBarrier(
		command.buffer,
		{.COMPUTE_SHADER},
		{.TRANSFER},
		{},
		1,
		&to_transfer,
		0,
		nil,
		0,
		nil,
	)
	{
		vk.gpu_zone(&ex.ctx, command.buffer, "copy.readout", u64(readouts) * u64(row_bytes))
		vulkan.CmdCopyBuffer(
			command.buffer,
			ex.act_buffer.handle,
			ex.act_buffer.handle,
			u32(readouts),
			raw_data(regions),
		)
	}
	to_compute := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.TRANSFER_WRITE},
		dstAccessMask = {.SHADER_READ},
	}
	vulkan.CmdPipelineBarrier(
		command.buffer,
		{.TRANSFER},
		{.COMPUTE_SHADER},
		{},
		1,
		&to_compute,
		0,
		nil,
		0,
		nil,
	)
	return lfm3_vk_record_score(ex, command, ex.ds_decision_norm, readouts)
}
