package model

import "core:slice"
import "core:time"
import "../tracy"
import "../vk"

// inkling2_vk_dflash_round drafts up to len(output)-1 tokens after `anchor`
// (on the GPU when the DFlash Vulkan engine is ready, else on the CPU) and
// verifies anchor and drafts in one trunk chunk. A shorter `output` caps the
// draft length: fewer verified tokens route fewer unique experts per layer.
inkling2_vk_dflash_round :: proc(engine: ^Inkling2_Vk_Engine, anchor: i32, output, stops: []i32) -> (written: int, err: vk.Vk_Error) {
	state := engine.host.draft
	start := engine.host.position
	count := min(DFLASH_BLOCK, len(output), len(engine.host.tokens)-start)
	if state == nil || start < 1 || count < 1 || anchor < 0 || int(anchor) >= state.weights.vocab {
		return 0, .Invalid_Buffer_Size
	}
	round_start := time.tick_now()
	gated := state.spec_gate.enabled && count > 1
	paused := gated && qwen4_vk_spec_gate_paused(&state.spec_gate)
	if gated {
		drafts := 0
		if !paused {
			drafts = qwen4_vk_spec_gate_draft_len(&state.spec_gate, .Mtp, min(count-1, QWEN4_VK_SPEC_MAX_DRAFT))
			if drafts == 0 {
				qwen4_vk_spec_gate_decline(&state.spec_gate)
				paused = qwen4_vk_spec_gate_paused(&state.spec_gate)
			}
		}
		count = 1+drafts
	}
	tokens: [DFLASH_BLOCK]i32
	tokens[0] = anchor
	if count > 1 {
		if engine.dflash_ready {
			dflash_vk_draft(&engine.dflash, anchor, start, tokens[1:count]) or_return
		} else if !dflash_draft(state, anchor, start, tokens[1:count]) {
			return 0, .Invalid_Buffer_Size
		}
	}
	when tracy.ENABLED {
		drafted_at := time.tick_now()
		accepted := state.accepted
	}

	{
		tracy.zone("inkling2.verify")
		when tracy.ENABLED {
			engine.trace_phase = "verify"
			defer engine.trace_phase = ""
		}
		ink_vk_chunk(engine, tokens[:count], true, true) or_return
	}
	state.drafted += count-1
	accepted_this := 0
	for index in 0..<count {
		next := ink_vk_winner(engine, index)
		if next < 0 {
			inkling2_vk_rollback(engine, start) or_return
			return 0, .Invalid_Buffer_Size
		}
		output[index] = next
		written += 1
		match := written < count && next == tokens[written]
		state.accepted += int(match)
		accepted_this += int(match)
		if !match || slice.contains(stops, next) {
			break
		}
	}
	when tracy.ENABLED {
		verified_at := time.tick_now()
	}
	inkling2_vk_rollback(engine, start+written) or_return
	if gated {
		round_ns := f64(time.tick_since(round_start))
		if count == 1 {
			qwen4_vk_spec_gate_record_m1(&state.spec_gate, round_ns)
			if paused {
				qwen4_vk_spec_gate_consume_pause(&state.spec_gate)
			}
		} else {
			qwen4_vk_spec_gate_record_round(&state.spec_gate, .Mtp, count-1, accepted_this, round_ns)
		}
	}
	when tracy.ENABLED {
		dspark_trace(count, state.accepted-accepted, written, round_start, drafted_at, verified_at)
	}
	return written, .None
}
