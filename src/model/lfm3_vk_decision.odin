package model

import "core:mem"
import vulkan "vendor:vulkan"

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
) -> (logits: []f32, err: LFM3_Vk_Error) {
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
	if count > 1 && (ex.pipes.attn_prefill_scope.pipeline == 0 || !lfm3_vk_attn_prefill_ok(ex, &ex.cfg)) {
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
		if width <= 0 || span.start < span_end || span.count <= 0 || span.start > count-span.count {
			return nil, .Invalid_Argument
		}
		if span.device_buffer == nil &&
		   (len(span.rows)%width != 0 || len(span.rows)/width != span.count) {
			return nil, .Invalid_Argument
		}
		span_end = span.start+span.count
	}
	if len(embed_spans) > 0 && ex.overlay_buffer.handle == 0 {
		ex.overlay_buffer = lfm3_vk_create_cached_buffer(ex, u64(ex.max_batch) * u64(width) * size_of(f32)) or_return
	}

	lfm3_vk_reset(ex) or_return
	lfm3_vk_prepare(ex, ids, 0) or_return
	copy((cast([^]i32)ex.scope_buffer.mapped)[:count], scopes)
	lfm3_vk_stage_overlay(ex, Multimodal_Input{tokens = ids, embed_spans = embed_spans}, 0, count, 0) or_return
	defer {
		clear(&ex.overlay_regions)
		clear(&ex.overlay_sources)
		ex.overlay_tokens = 0
	}
	ex.decision_pass = true
	defer ex.decision_pass = false
	lfm3_vk_run_step(ex, count, 0, false, false, prefill = true) or_return

	// Gather the readout rows of the last hidden state into `h`, then norm and
	// project only those.
	command := lfm3_vk_cmd_begin(ex, ex.active_slot) or_return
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
	vulkan.CmdPipelineBarrier(command.buffer, {.COMPUTE_SHADER}, {.TRANSFER}, {}, 1, &to_transfer, 0, nil, 0, nil)
	vulkan.CmdCopyBuffer(command.buffer, ex.act_buffer.handle, ex.act_buffer.handle, u32(readouts), raw_data(regions))
	to_compute := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.TRANSFER_WRITE},
		dstAccessMask = {.SHADER_READ},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &to_compute, 0, nil, 0, nil)
	lfm3_vk_record_score(ex, &command, ex.ds_decision_norm, readouts)
	lfm3_vk_submit(ex) or_return

	vocab := ex.cfg.vocab_size
	output, alloc_err := make([]f32, readouts * vocab, allocator)
	if alloc_err != nil {
		return nil, .Out_Of_Memory
	}
	mem.copy(raw_data(output), ex.score_staging.mapped, len(output) * size_of(f32))
	return output, .None
}
