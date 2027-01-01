package main

import "base:runtime"
import "core:fmt"
import "core:os"
import "core:time"
import model "./model"
import tokenizer "./tokenizer"
import tracy "./tracy"

// KV_CACHE_RAM_OPTION and KV_CACHE_DISK_OPTION are the sizes, in MiB, of the tiers that
// keep past prompts. 0 turns a tier off.
KV_CACHE_RAM_OPTION :: "kv-cache-ram-mib"
KV_CACHE_DISK_OPTION :: "kv-cache-disk-mib"

// SERVE_TIER_RAM_MIB is less than in other servers: the experts use the same RAM.
@(private)
SERVE_TIER_RAM_MIB :: 2048
@(private)
SERVE_TIER_DISK_MIB :: 16384

// SERVE_TIER_INTERVAL is the time between two saves of an engine state, which for
// Qwen4-35B-A3B is 63 MiB. Blocks are small and written one time, thus they do not
// wait. A crash loses at most the states of this interval, and the next start reads
// again only the tokens after the last saved state.
@(private)
SERVE_TIER_INTERVAL :: 2 * time.Minute

// SERVE_TIER_MIN_GAIN is how many more tokens a saved state must give than the engine
// has. Below it, a restore is not clearly faster than the prefill.
@(private)
SERVE_TIER_MIN_GAIN :: 128

// SERVE_TIER_READ_AHEAD is how many blocks the SSD reads before the GPU needs them.
@(private)
SERVE_TIER_READ_AHEAD :: 8

// Serve_Tiers connects the prefix cache of the server to the RAM and SSD tiers. Only
// the worker of the server uses it.
@(private)
Serve_Tiers :: struct {
	active:     bool,
	store:      model.KV_Tiers,
	engine:     model.Qwen4_Kv_Tier,
	// stored is how many blocks of `cached`, from its start, are in the store.
	stored:     int,
	last_state: time.Tick,
	// flushed is set when the states of the last request are in the store.
	flushed:    bool,
}

// serve_tiers_open starts the tiers for a Qwen4 model on Vulkan. Other engines have no
// snapshot of their full state.
@(private)
serve_tiers_open :: proc(state: ^Serve_State, options: ^Options) {
	tiers := &state.tiers
	session := state.session
	ram := option_int(options, KV_CACHE_RAM_OPTION, SERVE_TIER_RAM_MIB)
	disk := option_int(options, KV_CACHE_DISK_OPTION, SERVE_TIER_DISK_MIB)
	if ram < 0 || disk < 0 || ram > max(int)>>20 || disk > max(int)>>20 {
		fail(fmt.tprintf("options --%s and --%s need a number of MiB, or 0", KV_CACHE_RAM_OPTION, KV_CACHE_DISK_OPTION))
	}
	engine, supported := session.engine.(^Qwen4_Vk_Engine)
	if !supported || ram == 0 && disk == 0 {
		return
	}
	paths := make([dynamic]string, context.temp_allocator)
	for shard in session.file.shards {
		append(&paths, shard.path)
	}
	fingerprint, fingerprint_err := model.residency_profile_fingerprint(paths[:])
	if fingerprint_err != .None {
		return
	}
	dir := ""
	if !model.residency_profile_disk_cache_disabled() {
		dir = model.tier_cache_dir(
			"kv", os.get_env("XDG_CACHE_HOME", context.temp_allocator), os.get_env("HOME", context.temp_allocator),
			context.temp_allocator,
		)
	}
	heap := runtime.heap_allocator()
	if !model.qwen4_kv_tier_init(&tiers.engine, &engine.exec, &engine.state, session.spec, model.KV_TIER_BLOCK_TOKENS, heap) {
		log_line("saved sessions are off: the engine cannot copy its state")
		return
	}
	root := model.qwen4_kv_tier_root(&tiers.engine, fingerprint)
	if !model.kv_tiers_open(&tiers.store, root, ram<<20, u64(disk)<<20, dir, allocator = heap) {
		model.qwen4_kv_tier_destroy(&tiers.engine)
		return
	}
	tiers.active = true
	tiers.flushed = true
	tiers.last_state = time.tick_now()
	if tiers.store.disk_budget > 0 {
		log_line("saved sessions: up to %d MiB in RAM and %d MiB in %s", ram, disk, dir)
	} else {
		log_line("saved sessions: up to %d MiB in RAM, none on disk", ram)
	}
}

@(private)
serve_tiers_close :: proc(state: ^Serve_State) {
	tiers := &state.tiers
	if !tiers.active {
		return
	}
	serve_tiers_flush(state)
	model.kv_tiers_close(&tiers.store)
	model.qwen4_kv_tier_destroy(&tiers.engine)
	tiers^ = {}
}

// serve_tiers_usable reports whether the tokens of `cached` name the state of the engine.
// An adapter changes the state for the same tokens, so its sessions are not saved.
@(private)
serve_tiers_usable :: proc(state: ^Serve_State) -> bool {
	return state.tiers.active && state.session.lora == nil && session_submission_failure(state.session) == ""
}

// serve_tiers_keep records that the engine now holds other tokens after `common`.
@(private)
serve_tiers_keep :: proc(state: ^Serve_State, common: int) {
	state.tiers.stored = min(state.tiers.stored, common/model.KV_TIER_BLOCK_TOKENS)
	state.tiers.flushed = false
}

// serve_tiers_note saves the blocks that are complete at `position`, and now and then
// the state there, so that a crash in a long prompt or answer does not lose it.
@(private)
serve_tiers_note :: proc(state: ^Serve_State, position: int) {
	tiers := &state.tiers
	if !tiers.active {
		return
	}
	due := position >= SERVE_PREFIX_TOKENS && time.tick_since(tiers.last_state) >= SERVE_TIER_INTERVAL
	if !due && position/model.KV_TIER_BLOCK_TOKENS <= tiers.stored || !serve_tiers_usable(state) || position > len(state.cached) {
		return
	}
	serve_tiers_save_blocks(state, position)
	if due && tiers.engine.state.pos == position {
		if model.qwen4_kv_tier_rows(&tiers.engine) < position && !model.qwen4_vk_spec_settle(state.session.spec) {
			return
		}
		if serve_tiers_save_state(state, state.cached[:position], nil, tiers.engine.state.res_hc, nil) {
			tiers.last_state = time.tick_now()
		}
	}
}

// serve_tiers_save_blocks saves the whole blocks of cached[:end] that are not in the store.
@(private)
serve_tiers_save_blocks :: proc(state: ^Serve_State, end: int) -> (key: u128, ok: bool) {
	tiers := &state.tiers
	size := model.KV_TIER_BLOCK_TOKENS
	rows := min(end, model.qwen4_kv_tier_rows(&tiers.engine))
	key = tiers.store.root
	for block in 0 ..< end/size {
		tokens := state.cached[block*size:][:size]
		next := model.kv_tiers_key(key, .Rows, tokens)
		if block >= tiers.stored {
			if !model.kv_tiers_has(&tiers.store, next) {
				first := block*size
				if first+size > rows {
					return key, false
				}
				write := model.kv_tiers_reserve(
					&tiers.store, key, .Rows, first, tokens, model.qwen4_kv_tier_block_bytes(&tiers.engine, first, first+size),
				) or_return
				if !model.qwen4_kv_tier_save_block(&tiers.engine, first, first+size, write.payload) {
					model.kv_tiers_discard(&tiers.store, write)
					return key, false
				}
				model.kv_tiers_commit(&tiers.store, write)
			}
			tiers.stored = block+1
		}
		key = next
	}
	return key, true
}

// serve_tiers_save_state saves the state at the end of `tokens`, which start `cached`.
// With `snap` nil it is the state of the engine.
@(private)
serve_tiers_save_state :: proc(
	state: ^Serve_State, tokens: []i32, snap: ^model.Qwen4_Vk_Hybrid_Snapshot, res_hc, logits: []f32,
) -> bool {
	tiers := &state.tiers
	if len(tokens) == 0 || len(tokens) > len(state.cached) {
		return false
	}
	// The last block stays in the state, so a state always has at least one token.
	first := (len(tokens)-1)/model.KV_TIER_BLOCK_TOKENS*model.KV_TIER_BLOCK_TOKENS
	parent := serve_tiers_save_blocks(state, first) or_return
	kind: model.KV_Entry_Kind = len(logits) > 0 ? .Prompt : .State
	key := model.kv_tiers_key(parent, kind, tokens[first:])
	if model.kv_tiers_has(&tiers.store, key) {
		model.kv_tiers_touch(&tiers.store, key)
		return true
	}
	write := model.kv_tiers_reserve(
		&tiers.store, parent, kind, first, tokens[first:],
		model.qwen4_kv_tier_state_bytes(&tiers.engine, first, len(tokens), len(logits)),
	) or_return
	if !model.qwen4_kv_tier_save_state(&tiers.engine, snap, first, res_hc, logits, write.payload) {
		model.kv_tiers_discard(&tiers.store, write)
		return false
	}
	model.kv_tiers_commit(&tiers.store, write)
	return true
}

// serve_tiers_flush saves the states that a later request can resume: the prompt marks,
// the end of the last prompt and the end of its answer.
@(private)
serve_tiers_flush :: proc(state: ^Serve_State) {
	tiers := &state.tiers
	if !tiers.active || tiers.flushed {
		return
	}
	tiers.flushed = true
	if !serve_tiers_usable(state) || len(state.cached) == 0 {
		return
	}
	tracy.zone("kv_tier.flush")
	for &mark in state.marks.prefix[:state.marks.prefix_count] {
		if mark.snap.pos <= len(state.cached) {
			serve_tiers_save_state(state, state.cached[:mark.snap.pos], &mark.snap, mark.res_hc[:], nil)
		}
	}
	checkpoint := &state.checkpoint
	if checkpoint.ready && serve_checkpoint_usable(checkpoint, state.cached[:]) {
		serve_tiers_save_state(state, state.cached[:len(checkpoint.tokens)], &checkpoint.snap, checkpoint.res_hc[:], checkpoint.logits[:])
	}
	if !state.cached_ahead && tiers.engine.state.pos == len(state.cached) && len(state.cached) > len(checkpoint.tokens) {
		serve_tiers_save_state(state, state.cached[:], nil, tiers.engine.state.res_hc, nil)
	}
	tiers.last_state = time.tick_now()
}

// serve_tiers_flush_due runs between requests. Turns that follow each other fast share
// one save.
@(private)
serve_tiers_flush_due :: proc(state: ^Serve_State) {
	if state.tiers.active && !state.tiers.flushed && time.tick_since(state.tiers.last_state) >= SERVE_TIER_INTERVAL {
		serve_tiers_flush(state)
	}
}

// serve_tiers_switch saves the last session before a prompt that leaves it after
// `common` tokens. A prompt that goes on from the last one will give a better state.
@(private)
serve_tiers_switch :: proc(state: ^Serve_State, common: int) {
	if common < len(state.checkpoint.tokens) {
		serve_tiers_flush(state)
	}
}

// serve_tiers_align gives the prompt the tokens of a saved answer that spells the same
// text, as serve_prefill does with the tokens that the engine holds.
@(private)
serve_tiers_align :: proc(state: ^Serve_State, job: ^Serve_Job) {
	if !serve_tiers_usable(state) {
		return
	}
	saved := model.kv_tiers_continuation(&state.tiers.store, job.prompt, context.temp_allocator)
	aligned := tokenizer.align(&state.session.tokenizer, job.prompt, saved, job.allocator)
	held := serve_common_prefix(job.prompt, state.cached[:])
	if len(aligned) < state.session.ctx && serve_common_prefix(aligned, state.cached[:]) >= held {
		job.prompt = aligned
		job.max_tokens = min(job.max_tokens, state.session.ctx-len(aligned))
	}
}

// serve_tiers_restore puts the engine at the longest saved state that starts `prompt`
// when it is better than the state at `held`, the best that the engine has itself. The
// first `common` tokens of the prompt are on the device. It returns 0 when it restored
// nothing; the engine can then still use its own state.
@(private)
serve_tiers_restore :: proc(state: ^Serve_State, prompt: []i32, common, held: int) -> (pos: int, logits: []f32) {
	tiers := &state.tiers
	if !serve_tiers_usable(state) {
		return
	}
	store, engine := &tiers.store, &tiers.engine
	match := model.kv_tiers_find(store, prompt, context.temp_allocator)
	if match.pos < held+SERVE_TIER_MIN_GAIN {
		return
	}
	tracy.zone("kv_tier.restore", u64(match.pos))
	size := model.KV_TIER_BLOCK_TOKENS
	live := min(common, model.qwen4_kv_tier_rows(engine))
	if !model.qwen4_kv_tier_reserve(engine, live, match.pos) {
		return
	}
	// Blocks that the engine holds stay as they are.
	skip := min(live/size, len(match.blocks))
	for index in skip ..< len(match.blocks) {
		model.kv_tiers_prefetch(store, match.blocks[index:min(index+SERVE_TIER_READ_AHEAD, len(match.blocks))])
		payload := model.kv_tiers_acquire(store, match.blocks[index])
		if payload == nil {
			return
		}
		loaded := model.qwen4_kv_tier_load_block(engine, index*size, (index+1)*size, payload)
		model.kv_tiers_release(store, match.blocks[index])
		if !loaded {
			return
		}
	}
	payload := model.kv_tiers_acquire(store, match.state)
	if payload == nil {
		return
	}
	saved, ok := model.qwen4_kv_tier_load_state(engine, len(match.blocks)*size, match.pos, payload)
	if ok {
		pos = match.pos
		if pos == len(prompt) {
			logits = make([]f32, len(saved))
			copy(logits, saved)
		}
	}
	model.kv_tiers_release(store, match.state)
	if ok {
		model.kv_tiers_touch(store, match.state)
		tiers.stored = len(match.blocks)
	}
	return
}
