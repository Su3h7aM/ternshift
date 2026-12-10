package model

import "core:fmt"
import "core:math"
import "core:slice"
import vk "../vk"

@(private)
qwen4_vk_decode_failure :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, token: i32, pos: int, logits: []f32, device_argmax: bool,
) {
	cfg := &executor.weights.cfg
	last_layer := cfg.trunk_block_count-1
	fmt.eprintfln("Qwen4 decode diagnostics: position=%d input_token=%d final_trunk_layer=%d", pos, token, last_layer)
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
			values := slice.from_ptr((^f32)(checkpoint.buffer.mapped), checkpoint.elements)
			found = qwen4_decode_check_buffer(checkpoint.name, values, !found) || found
		}
		if !found {
			fmt.eprintln("Qwen4 decode diagnostics: saved float checkpoints are finite; inspect argmax partials")
		}
		partials := slice.from_ptr((^u32)(executor.argmax_partials.mapped), min(16, executor.argmax_groups*2))
		fmt.eprintfln("  argmax partial words (first 16): %v", partials)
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
qwen4_decode_check_buffer :: proc(name: string, values: []f32, first: bool) -> bool {
	for value, index in values {
		if math.is_nan(value) || math.is_inf(value) {
			fmt.eprintfln("  checkpoint=%s first_bad_index=%d value=%v first_bad_checkpoint=%v", name, index, value, first)
			return true
		}
	}
	fmt.eprintfln("  checkpoint=%s finite (%d elements)", name, len(values))
	return false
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
