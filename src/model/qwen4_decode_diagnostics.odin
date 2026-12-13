package model

import "core:fmt"
import "core:math"
import "core:slice"
import "vendor:vulkan"
import vk "../vk"

@(private)
qwen4_vk_decode_failure :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, pos: int, logits: []f32, device_argmax: bool,
) {
	cfg := &executor.weights.cfg
	last_layer := cfg.trunk_block_count-1
	fmt.eprintfln("Qwen4 decode diagnostics: position=%d final_trunk_layer=%d", pos, last_layer)
	if device_argmax {
		buffers := &executor.trunk_buffers
		hidden := cfg.embedding_length*cfg.hc_count
		checkpoints := [?]struct {name: string, buffer: ^vk.Buffer, elements: int}{
			{"embedding", &buffers.embd_buf, cfg.embedding_length},
			{"final_layer_ffn_input", &buffers.ffn_readback, cfg.embedding_length},
			{"final_residual", &buffers.res_readback, hidden},
			{"logits", &buffers.logits_buf, cfg.vocab_size},
		}
		found := false
		for checkpoint in checkpoints {
			values := qwen4_diagnostic_row(checkpoint.buffer, 0, checkpoint.elements)
			found = qwen4_decode_check_buffer(checkpoint.name, values, !found) || found
		}
		if !found {
			fmt.eprintln("Qwen4 decode diagnostics: no non-finite value found in available checkpoints")
		}
	} else {
		qwen4_decode_check_buffer("host_logits", logits, true)
	}

	ring := &executor.promotion_ring
	completed, poll_err := vk.transfer_ring_poll(&executor.ctx, ring)
	fmt.eprintfln("  promotion timeline=%v submitted=%d retired=%d completed=%d poll=%v",
		ring.timeline, ring.submitted, ring.retired, completed, poll_err)
	for point in ring.retired ..< ring.submitted {
		slot := point % len(ring.tags)
		fmt.eprintfln("  pending point=%d staging_slot=%d expert_slot=%d layer=%v", point+1, slot, ring.tags[slot], ring.layers[slot])
	}

	manager := &executor.residency
	for index in manager.event_count-min(manager.event_count, len(manager.recent_events)) ..< manager.event_count {
		event := manager.recent_events[index % len(manager.recent_events)]
		fmt.eprintfln("  residency %v step=%d layer=%d expert=%d slot=%d",
			event.kind, event.step, event.layer, event.expert, event.slot)
	}
	qwen4_decode_print_slots("current residency", manager.slab_for_expert, manager.expert_count)
	graph := &executor.decode_graph
	if device_argmax && graph.residency.mapped != nil {
		snapshot := slice.from_ptr((^i32)(graph.residency.mapped), len(manager.slab_for_expert))
		qwen4_decode_print_slots("decode graph residency snapshot", snapshot, manager.expert_count)
	}
}

@(private)
qwen4_diagnostic_offset :: proc(capacity, stride, size: u64, slot: int) -> (u64, bool) {
	if slot < 0 || size == 0 || stride < size || size > capacity || u64(slot) > (capacity-size)/stride {
		return 0, false
	}
	return u64(slot)*stride, true
}

@(private)
qwen4_diagnostic_row :: proc(buffer: ^vk.Buffer, row, width: int) -> []f32 {
	if buffer.mapped == nil || row < 0 || width <= 0 || u64(row) >= buffer.size/size_of(f32)/u64(width) {
		return nil
	}
	return slice.from_ptr((^f32)(buffer.mapped), (row+1)*width)[row*width:]
}

@(private)
qwen4_first_nonfinite :: proc(values: []f32) -> int {
	for value, index in values {
		if math.is_nan(value) || math.is_inf(value) {
			return index
		}
	}
	return -1
}

@(private)
qwen4_decode_check_buffer :: proc(name: string, values: []f32, first: bool) -> bool {
	if len(values) == 0 {
		fmt.eprintfln("  checkpoint=%s unavailable", name)
		return false
	}
	if index := qwen4_first_nonfinite(values); index >= 0 {
		fmt.eprintfln("  checkpoint=%s first_bad_index=%d value=%v first_bad_checkpoint=%v", name, index, values[index], first)
		return true
	}
	fmt.eprintfln("  checkpoint=%s finite (%d elements)", name, len(values))
	return false
}

@(private)
qwen4_read_gdn_layer :: proc(ctx: ^vk.Compute_Context, src, dst: ^vk.Buffer, offset, size: u64) -> vk.Vk_Error {
	command := vk.cmd_begin(ctx) or_return
	barrier := vulkan.MemoryBarrier{
		sType = .MEMORY_BARRIER, srcAccessMask = {.MEMORY_WRITE}, dstAccessMask = {.TRANSFER_READ},
	}
	vulkan.CmdPipelineBarrier(command.buffer, {.ALL_COMMANDS}, {.TRANSFER}, {}, 1, &barrier, 0, nil, 0, nil)
	qwen4_vk_hybrid_cmd_copy_raw(&command, src, offset, dst, 0, size)
	vk.cmd_barrier_host_read(&command)
	return vk.cmd_end_and_submit(&command)
}

@(private)
qwen4_vk_verify_failure :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, base_pos, row, count: int, snap: ^Qwen4_Vk_Hybrid_Snapshot,
) {
	fmt.eprintfln("Qwen4 verification has no finite logits. position=%d row=%d count=%d", base_pos+row, row, count)
	cfg := &executor.weights.cfg
	batch := executor.batch
	residual := qwen4_diagnostic_row(&batch.res_read_b, row, cfg.embedding_length*cfg.hc_count)
	found := qwen4_decode_check_buffer("final_residual", residual, true)
	qwen4_decode_check_buffer("logits", qwen4_diagnostic_row(&batch.logits_b, row, cfg.vocab_size), !found)

	bind := &executor.trunk_bind
	rec := u64(cfg.ssm_time_step_rank*cfg.ssm_state_size*cfg.ssm_state_size)*size_of(f32)
	conv := u64((cfg.ssm_conv_kernel-1)*2*cfg.ssm_inner_size)*size_of(f32)
	if rec == 0 || bind.recurrent.handle == 0 {
		return
	}
	ctx := &executor.ctx
	readback, err := vk.create_buffer(ctx, max(rec, conv), .Readback, {.TRANSFER_DST})
	if err != .None {
		fmt.eprintfln("  GDN readback unavailable: %v", err)
		return
	}
	defer vk.destroy_buffer(ctx, &readback)
	checkpoints := [?]struct {name: string, buffer: ^vk.Buffer, stride, size: u64}{
		{"bind.recurrent", &bind.recurrent, rec, rec},
		{"bind.conv", &bind.conv, bind.conv_stride, conv},
		{"snap.recurrent", snap != nil ? &snap.recurrent : nil, rec, rec},
		{"snap.conv", snap != nil ? &snap.conv : nil, bind.conv_stride, conv},
	}
	checkpoint_loop: for item in checkpoints {
		if item.buffer == nil || item.size == 0 {
			continue
		}
		for &block, layer in executor.weights.blocks[:cfg.trunk_block_count] {
			if block.kind != .Recurrent {
				continue
			}
			offset, ok := qwen4_diagnostic_offset(item.buffer.size, item.stride, item.size, executor.layers[layer].rec_slot)
			if item.buffer.handle == 0 || !ok {
				fmt.eprintfln("  state=%s unavailable at layer=%d", item.name, layer)
				continue checkpoint_loop
			}
			if submit_err := qwen4_read_gdn_layer(ctx, item.buffer, &readback, offset, item.size); submit_err != .None {
				fmt.eprintfln("  GDN readback failed: %v", submit_err)
				return
			}
			values := slice.from_ptr((^f32)(readback.mapped), int(item.size/size_of(f32)))
			if index := qwen4_first_nonfinite(values); index >= 0 {
				fmt.eprintfln("  state=%s first_bad_layer=%d index=%d value=%v", item.name, layer, index, values[index])
				continue checkpoint_loop
			}
		}
		fmt.eprintfln("  state=%s finite", item.name)
	}
}

@(private)
qwen4_decode_print_slots :: proc(label: string, slots: []i32, experts: int) {
	fmt.eprintfln("  %s (expert, slot; -2 means upload reserved)", label)
	for offset := 0; offset < len(slots); offset += experts {
		fmt.eprintf("  layer=%d", offset / experts)
		for slot, expert in slots[offset:][:experts] {
			if slot >= 0 || slot == RESIDENCY_UPLOAD_PENDING {
				fmt.eprintf(" %d:%d", expert, slot)
			}
		}
		fmt.eprintln()
	}
}
