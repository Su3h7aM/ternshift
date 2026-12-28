package model

import "core:mem"
import tracy "../tracy"
import vk "../vk"
import vulkan "vendor:vulkan"

// lfm3_vk_record_overlay copies the staged span rows over the gathered token
// embeddings in `x_a`. A plain buffer copy, so every embedding format and model
// width shares it with no extra shader.
@(private)
lfm3_vk_record_overlay :: proc(ex: ^LFM3_Vk_Executor, command: ^vk.Command) {
	to_transfer := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.SHADER_WRITE},
		dstAccessMask = {.TRANSFER_READ, .TRANSFER_WRITE},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.COMPUTE_SHADER}, {.TRANSFER}, {}, 1, &to_transfer, 0, nil, 0, nil)
	for &region, index in ex.overlay_regions {
		{
			vk.gpu_zone(command.ctx, command.buffer, "copy.overlay", u64(region.size))
			vulkan.CmdCopyBuffer(
				command.buffer,
				ex.overlay_sources[index],
				ex.act_buffer.handle,
				1,
				&region,
			)
		}
	}
	to_compute := vulkan.MemoryBarrier {
		sType         = .MEMORY_BARRIER,
		srcAccessMask = {.TRANSFER_WRITE},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &to_compute, 0, nil, 0, nil)
}

// lfm3_vk_stage_overlay writes the span rows that fall in the chunk
// [first, first+count) of `input` into the overlay buffer and builds one copy
// region per contiguous run. The step at (`count`, `pos`) then applies them.
@(private)
lfm3_vk_stage_overlay :: proc(ex: ^LFM3_Vk_Executor, input: Multimodal_Input, first, count, pos: int) -> LFM3_Vk_Error {
	clear(&ex.overlay_regions)
	clear(&ex.overlay_sources)
	width := ex.cfg.embedding_length
	row_bytes := u64(width) * size_of(f32)
	staged := 0
	for span in input.embed_spans {
		lo := max(span.start, first)
		hi := min(span.start+span.count, first+count)
		if lo >= hi {
			continue
		}
		dst_offset := vulkan.DeviceSize(ex.acts.x_a.offset + u64(lo-first)*row_bytes)
		size := vulkan.DeviceSize(u64(hi-lo) * row_bytes)
		region: vulkan.BufferCopy
		source: vulkan.Buffer
		if span.device_buffer != nil {
			buf := (^vk.Buffer)(span.device_buffer)
			if buf == nil || buf.handle == 0 {
				return .Invalid_Argument
			}
			src_offset := span.device_offset + u64(lo-span.start)*row_bytes
			if src_offset > buf.size || u64(size) > buf.size-src_offset {
				return .Invalid_Argument
			}
			region = vulkan.BufferCopy {
				srcOffset = vulkan.DeviceSize(src_offset),
				dstOffset = dst_offset,
				size      = size,
			}
			source = buf.handle
		} else {
			rows := span.rows[(lo-span.start)*width:(hi-span.start)*width]
			mem.copy(rawptr(uintptr(ex.overlay_buffer.mapped) + uintptr(u64(staged)*row_bytes)), raw_data(rows), len(rows)*size_of(f32))
			region = vulkan.BufferCopy {
				srcOffset = vulkan.DeviceSize(u64(staged) * row_bytes),
				dstOffset = dst_offset,
				size      = size,
			}
			source = ex.overlay_buffer.handle
			staged += hi-lo
		}
		if _, err := append(&ex.overlay_regions, region); err != nil {
			return .Out_Of_Memory
		}
		if _, err := append(&ex.overlay_sources, source); err != nil {
			return .Out_Of_Memory
		}
	}
	ex.overlay_tokens = count
	ex.overlay_pos = pos
	return .None
}

// lfm3_vk_forward_multimodal runs `input` from `pos` on the device: rows of
// `input.embed_spans` replace the token embedding at their positions, exactly as
// `lfm3_forward_multimodal` does on the CPU. Spans may cross prefill chunk
// boundaries. When `last_hidden` is non-nil it receives the post-`output_norm`
// row of the last token. The logits borrow the executor's host buffer; they are
// nil when `compute_logits` is false.
lfm3_vk_forward_multimodal :: proc(
	ex: ^LFM3_Vk_Executor,
	input: Multimodal_Input,
	pos: int,
	compute_logits := true,
	last_hidden: []f32 = nil,
) -> (logits: []f32, err: LFM3_Vk_Error) {
	if ex == nil || !ex.kernels_ready || len(input.tokens) == 0 || input.positions != nil || input.next_rope_pos != 0 ||
	   (last_hidden != nil && len(last_hidden) != ex.cfg.embedding_length) ||
	   !valid_embedding_spans(input, ex.cfg.embedding_length) {
		return nil, .Invalid_Argument
	}
	for token in input.tokens {
		if int(token) >= ex.cfg.vocab_size {
			return nil, .Invalid_Argument
		}
	}
	if ex.submission_failed {
		return nil, .Submit_Failed
	}
	if pos < 0 || pos > ex.max_seq - len(input.tokens) {
		return nil, .Sequence_Too_Long
	}
	width := u64(ex.cfg.embedding_length)
	if len(input.embed_spans) > 0 && ex.overlay_buffer.handle == 0 {
		vk.mem_use(.Staging)
		ex.overlay_buffer = lfm3_vk_create_cached_buffer(ex, u64(ex.max_batch) * width * size_of(f32)) or_return
	}
	if last_hidden != nil && ex.hidden_buffer.handle == 0 {
		hidden, hidden_err := vk.create_buffer(&ex.ctx, width * size_of(f32), .Readback)
		if hidden_err != .None {
			return nil, .Buffer_Failed
		}
		ex.hidden_buffer = hidden
	}
	// A pre-recorded decode step carries no overlay or hidden copy.
	ex.recorded_slot = -1
	defer {
		clear(&ex.overlay_regions)
		clear(&ex.overlay_sources)
		ex.copy_hidden = false
		// The predicted next decode step may carry this call's hidden copy.
		ex.recorded_slot = -1
	}

	tokens := input.tokens
	want_head := compute_logits
	prefill := len(tokens) > 1
	for offset := 0; offset < len(tokens); {
		count := prefill ? lfm3_vk_prefill_rows(ex, len(tokens) - offset, pos + offset, false) : 1
		lfm3_vk_prepare(ex, tokens[offset:offset + count], pos + offset) or_return
		lfm3_vk_stage_overlay(ex, input, offset, count, pos + offset) or_return
		last := offset + count == len(tokens)
		head := want_head && last
		want_hidden := last_hidden != nil && last
		if head || want_hidden {
			lfm3_vk_bind_final_row(ex, count - 1)
			ex.copy_hidden = want_hidden
		}
		lfm3_vk_run_step(ex, count, pos + offset, head, false, prefill = prefill, compute_last_hidden = want_hidden, prerecord = false) or_return
		offset += count
	}
	if last_hidden != nil {
		tracy.zone("lfm3.readback")
		mem.copy(raw_data(last_hidden), ex.hidden_buffer.mapped, len(last_hidden) * size_of(f32))
	}
	if !compute_logits {
		return nil, .None
	}
	if ex.logits_staging.mapped != nil {
		tracy.zone("lfm3.logits_copy")
		mem.copy(raw_data(ex.host_logits), ex.logits_staging.mapped, ex.cfg.vocab_size * size_of(f32))
	}
	return ex.host_logits[:ex.cfg.vocab_size], .None
}
