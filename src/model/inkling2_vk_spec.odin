package model

import "core:mem"
import "core:slice"
import "../vk"

inkling2_vk_dflash_round :: proc(engine: ^Inkling2_Vk_Engine, anchor: i32, output, stops: []i32) -> (written: int, err: vk.Vk_Error) {
	state := engine.host.draft
	start := engine.host.position
	count := min(DFLASH_BLOCK, len(output), len(engine.host.tokens)-start)
	if state == nil || start < 1 || count < 1 || anchor < 0 || int(anchor) >= state.weights.vocab {
		return 0, .Invalid_Buffer_Size
	}
	tokens: [DFLASH_BLOCK]i32
	tokens[0] = anchor
	if count > 1 {
		if engine.dflash_ready {
			dflash_vk_draft(&engine.dflash, anchor, start, tokens[1:count]) or_return
		} else {
			dflash_block(state, anchor, start)
			width := state.weights.width
			mem.zero_slice(state.joint[:state.weights.rank])
			copy(state.joint[len(state.joint)-width:], dflash_context(state, start-1))
			for slot in 1..<count {
				tokens[slot] = dflash_markov(state, tokens[slot-1], state.block[slot*width:][:width])
				if tokens[slot] < 0 {
					return 0, .Invalid_Buffer_Size
				}
			}
		}
	}
	ink_vk_chunk(engine, tokens[:count], true, true) or_return
	state.drafted += count-1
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
		if !match || slice.contains(stops, next) {
			break
		}
	}
	return written, inkling2_vk_rollback(engine, start+written)
}
