package model

import "core:hash/xxhash"
import "core:mem"
import "core:slice"
import quant "../quant"
import tracy "../tracy"
import vk "../vk"

// The Qwen4 Vulkan adapter of `KV_Tiers`. An entry holds the bytes of the device
// caches as they are: nothing is converted, so a restored state is exact.
//
// A block has, for its positions, the K and V rows and the pooled indexer keys of each
// attention layer, and the same of the MTP drafter. The raw indexer keys are not in
// it, because the engine reads them only to make a pool key: a state has those of its
// last, incomplete pool. A state has also the recurrent, convolution and PLE buffers,
// the last hidden row, which the drafter pairs with the next token, and the logits if
// the caller has them.
//
// Row p of the drafter needs the token at p+1, so its rows are one behind those of the
// trunk in each entry: an entry depends only on the tokens of its key.

QWEN4_KV_TIER_STAGING_BYTES :: vk.TRANSFER_CHUNK_BYTES

// QWEN4_KV_TIER_LAYOUT changes when the meaning of the bytes of an entry changes.
@(private)
QWEN4_KV_TIER_LAYOUT :: 1

// Qwen4_Kv_Tier is the engine side of the cache. The caller owns the engine, which
// must outlive it.
Qwen4_Kv_Tier :: struct {
	executor: ^Qwen4_Vk_Hybrid_Executor,
	state:    ^Qwen4_State,
	spec:     ^Qwen4_Vk_Spec_State,
	staging:  vk.Buffer,
	ranges:   [dynamic]vk.Buffer_Range,
}

@(private)
Qwen4_Kv_Tier_Tail :: struct {
	ple_history: [2]i32,
	logits:      u32,
	reserved:    u32,
}

// qwen4_kv_tier_init prepares the transfers of `executor`. It fails when the GPU does
// not run the trunk. `spec` can be nil.
qwen4_kv_tier_init :: proc(
	tier: ^Qwen4_Kv_Tier, executor: ^Qwen4_Vk_Hybrid_Executor, state: ^Qwen4_State, spec: ^Qwen4_Vk_Spec_State,
	block_tokens: int, allocator := context.allocator,
) -> bool {
	ratio := qwen4_state_compress_ratio(&executor.weights.cfg)
	if !executor.trunk_enabled || ratio > 1 && block_tokens%ratio != 0 {
		return false
	}
	tier^ = {executor = executor, state = state, spec = spec}
	if mtp := executor.mtp_prefill; mtp != nil && mtp.dims.kpool > 1 && block_tokens%mtp.dims.kpool != 0 {
		return false
	}
	vk.mem_use(.Staging)
	err: vk.Vk_Error
	tier.staging, err = vk.create_buffer(&executor.ctx, QWEN4_KV_TIER_STAGING_BYTES, .Readback, {.TRANSFER_SRC, .TRANSFER_DST})
	if err != .None {
		return false
	}
	tier.ranges.allocator = allocator
	return true
}

qwen4_kv_tier_destroy :: proc(tier: ^Qwen4_Kv_Tier) {
	if tier.executor != nil {
		vk.destroy_buffer(&tier.executor.ctx, &tier.staging)
	}
	delete(tier.ranges)
	tier^ = {}
}

// qwen4_kv_tier_root names everything that decides what the bytes of an entry mean:
// the model files (`model`, see residency_profile_fingerprint), the cache formats, the
// shape of the caches, and whether the drafter has rows in them.
qwen4_kv_tier_root :: proc(tier: ^Qwen4_Kv_Tier, model: u64) -> u128 {
	executor := tier.executor
	cfg := &executor.weights.cfg
	words := make([dynamic]u64, context.temp_allocator)
	append(
		&words, QWEN4_KV_TIER_LAYOUT, model,
		qwen4_vk_hybrid_kv_row_size(cfg, executor.cache_type_k), qwen4_vk_hybrid_kv_row_size(cfg, executor.cache_type_v),
		u64(executor.cache_type_k == .Auto ? quant.KV_Cache_Type.F16 : executor.cache_type_k),
		u64(executor.cache_type_v == .Auto ? quant.KV_Cache_Type.F16 : executor.cache_type_v),
		qwen4_kv_index_row(cfg), u64(qwen4_state_compress_ratio(cfg)),
		u64(cfg.hc_count*cfg.embedding_length), u64(cfg.vocab_size),
		u64(cfg.ssm_time_step_rank), u64(cfg.ssm_state_size), u64(cfg.ssm_conv_kernel), u64(cfg.ssm_inner_size),
	)
	for &block in executor.weights.blocks {
		append(&words, u64(block.kind)<<1 | u64(block.has_ple))
	}
	if mtp := executor.mtp_prefill; mtp != nil {
		append(&words, 1, qwen4_kv_mtp_row(mtp), u64(mtp.dims.idx_dim), u64(mtp.dims.kpool))
	}
	return xxhash.XXH3_128(slice.to_bytes(words[:]))
}

// qwen4_kv_tier_rows is how many positions from 0 have all their rows, also those of
// the drafter.
qwen4_kv_tier_rows :: proc(tier: ^Qwen4_Kv_Tier) -> int {
	rows := tier.state.pos
	if mtp := tier.executor.mtp_prefill; mtp != nil {
		if tier.spec.mtp_origin != 0 || !qwen4_vk_hybrid_mtp_aligned(mtp, tier.state) {
			return 0
		}
		rows = min(rows, mtp.pos+1)
	}
	return rows
}

// qwen4_kv_tier_block_bytes is the payload of the block of positions first ..< end.
qwen4_kv_tier_block_bytes :: proc(tier: ^Qwen4_Kv_Tier, first, end: int) -> int {
	clear(&tier.ranges)
	qwen4_kv_add_rows(tier, first, end)
	return qwen4_kv_ranges_bytes(tier.ranges[:])
}

// qwen4_kv_tier_save_block reads a block from the device into `dst`.
qwen4_kv_tier_save_block :: proc(tier: ^Qwen4_Kv_Tier, first, end: int, dst: []u8) -> bool {
	tracy.zone("kv_tier.save_block")
	clear(&tier.ranges)
	qwen4_kv_add_rows(tier, first, end)
	return qwen4_kv_read(tier, dst)
}

// qwen4_kv_tier_load_block writes a block to the device. Call qwen4_kv_tier_reserve
// before. It changes no row before `first` and not the position of the engine.
qwen4_kv_tier_load_block :: proc(tier: ^Qwen4_Kv_Tier, first, end: int, src: []u8) -> bool {
	tracy.zone("kv_tier.load_block")
	clear(&tier.ranges)
	qwen4_kv_add_rows(tier, first, end)
	return qwen4_kv_write(tier, src)
}

// qwen4_kv_tier_state_bytes is the payload of the state at `pos` with the rows from
// `first`. `logits` is 0 or the size of the vocabulary.
qwen4_kv_tier_state_bytes :: proc(tier: ^Qwen4_Kv_Tier, first, pos, logits: int) -> int {
	clear(&tier.ranges)
	qwen4_kv_add_state(tier, nil, first, pos)
	return qwen4_kv_ranges_bytes(tier.ranges[:]) + qwen4_kv_tail_bytes(tier, logits)
}

// qwen4_kv_tier_save_state reads the state at the end of `snap`, or of the engine when
// `snap` is nil. The engine must still hold the rows before that position. `res_hc` is
// the last hidden row there.
qwen4_kv_tier_save_state :: proc(
	tier: ^Qwen4_Kv_Tier, snap: ^Qwen4_Vk_Hybrid_Snapshot, first: int, res_hc, logits: []f32, dst: []u8,
) -> bool {
	tracy.zone("kv_tier.save_state")
	pos := tier.state.pos
	tail := Qwen4_Kv_Tier_Tail{ple_history = tier.state.ple.history, logits = u32(len(logits))}
	if snap != nil {
		pos = snap.pos
		tail.ple_history = snap.ple_history
	}
	if !qwen4_kv_state_ready(tier, pos) || len(res_hc) != len(tier.state.res_hc) {
		return false
	}
	clear(&tier.ranges)
	qwen4_kv_add_state(tier, snap, first, pos)
	device := qwen4_kv_ranges_bytes(tier.ranges[:])
	if len(dst) != device+qwen4_kv_tail_bytes(tier, len(logits)) || !qwen4_kv_read(tier, dst[:device]) {
		return false
	}
	host := dst[device:]
	copy(host, mem.ptr_to_bytes(&tail))
	host = host[size_of(tail):]
	copy(host, slice.to_bytes(res_hc))
	copy(host[len(res_hc)*size_of(f32):], slice.to_bytes(logits))
	return true
}

// qwen4_kv_tier_load_state puts the engine at `pos`. All the blocks before `first` must
// be on the device. `logits` points into `src` and is empty when the state has none.
// After a failure the engine is as before, or its next forward at a position above 0
// fails.
qwen4_kv_tier_load_state :: proc(tier: ^Qwen4_Kv_Tier, first, pos: int, src: []u8) -> (logits: []f32, ok: bool) {
	tracy.zone("kv_tier.load_state")
	executor, state := tier.executor, tier.state
	clear(&tier.ranges)
	qwen4_kv_add_state(tier, nil, first, pos)
	device := qwen4_kv_ranges_bytes(tier.ranges[:])
	tail: Qwen4_Kv_Tier_Tail
	if len(src) < device+size_of(tail) {
		return nil, false
	}
	host := src[device:]
	copy(mem.ptr_to_bytes(&tail), host)
	if len(src) != device+qwen4_kv_tail_bytes(tier, int(tail.logits)) {
		return nil, false
	}
	host = host[size_of(tail):]
	executor.verify_epoch += 1
	if !qwen4_kv_write(tier, src[:device]) {
		executor.trunk_bind.poisoned = true
		return nil, false
	}
	hidden := len(state.res_hc)*size_of(f32)
	copy(slice.to_bytes(state.res_hc), host[:hidden])
	state.ple.history = tail.ple_history
	state.pos = pos
	state.rope_pos_delta = 0
	state.rope_pool = {}
	state.multimodal = {}
	state.multimodal_start = 0
	if tier.spec != nil {
		qwen4_vk_spec_reset(tier.spec)
	}
	if mtp := executor.mtp_prefill; mtp != nil {
		if !qwen4_mtp_vk_lora_cache_begin(mtp) {
			return nil, false
		}
		mtp.pos = qwen4_kv_mtp_end(pos)
	}
	return slice.reinterpret([]f32, host[hidden:]), true
}

// qwen4_kv_tier_reserve makes room on the device for `rows` positions and keeps the
// first `live` ones.
qwen4_kv_tier_reserve :: proc(tier: ^Qwen4_Kv_Tier, live, rows: int) -> bool {
	tracy.zone("kv_tier.reserve")
	executor, state := tier.executor, tier.state
	if rows > state.max_seq || qwen4_vk_hybrid_drain_promotions(executor) != .None ||
	   qwen4_vk_hybrid_bind_trunk(executor, state, false) != .None ||
	   qwen4_vk_hybrid_ensure_capacity(executor, rows, live) != .None {
		return false
	}
	if mtp := executor.mtp_prefill; mtp != nil {
		return qwen4_mtp_vk_ensure_capacity(mtp, rows) == .None
	}
	return true
}

@(private)
qwen4_kv_index_row :: proc(cfg: ^Qwen4_Config) -> u64 {
	return u64(cfg.indexer_key_length)*qwen4_vk_hybrid_qsa_index_bytes(cfg.indexer_key_length)
}

@(private)
qwen4_kv_mtp_row :: proc(mtp: ^Qwen4_Mtp_Vk_State) -> u64 {
	return u64(mtp.dims.kv_dim)*QWEN4_VK_HYBRID_KV_BYTES_PER_ELEMENT
}

// qwen4_kv_mtp_end is how many drafter rows the tokens before `pos` make.
@(private)
qwen4_kv_mtp_end :: proc(pos: int) -> int {
	return max(pos-1, 0)
}

@(private)
qwen4_kv_state_ready :: proc(tier: ^Qwen4_Kv_Tier, pos: int) -> bool {
	bind := &tier.executor.trunk_bind
	if pos <= 0 || pos > tier.state.pos || !bind.bound || bind.poisoned || bind.state != tier.state ||
	   tier.state.rope_pos_delta != 0 {
		return false
	}
	return qwen4_kv_tier_rows(tier) >= pos
}

// qwen4_kv_add_rows lists the rows of positions first ..< end, with the pool keys that
// they complete.
@(private)
qwen4_kv_add_rows :: proc(tier: ^Qwen4_Kv_Tier, first, end: int) {
	executor := tier.executor
	cfg := &executor.weights.cfg
	bind := &executor.trunk_bind
	k_row, v_row := qwen4_vk_hybrid_kv_row_size(cfg, executor.cache_type_k), qwen4_vk_hybrid_kv_row_size(cfg, executor.cache_type_v)
	slot: u64
	for &block in executor.weights.blocks[:cfg.trunk_block_count] {
		if block.kind == .Recurrent {
			continue
		}
		qwen4_kv_add_range(tier, &bind.k_cache, slot*bind.k_stride, k_row, first, end)
		qwen4_kv_add_range(tier, &bind.v_cache, slot*bind.v_stride, v_row, first, end)
		if ratio := qwen4_state_compress_ratio(cfg); ratio > 1 {
			qwen4_kv_add_range(tier, &bind.idx_pool, slot*bind.idx_pool_stride, qwen4_kv_index_row(cfg), first/ratio, end/ratio)
		}
		slot += 1
	}
	if mtp := executor.mtp_prefill; mtp != nil {
		mtp_first, mtp_end := qwen4_kv_mtp_end(first), qwen4_kv_mtp_end(end)
		qwen4_kv_add_range(tier, &mtp.bufs.k_cache, 0, qwen4_kv_mtp_row(mtp), mtp_first, mtp_end)
		qwen4_kv_add_range(tier, &mtp.bufs.v_cache, 0, qwen4_kv_mtp_row(mtp), mtp_first, mtp_end)
		if ratio := mtp.dims.kpool; ratio > 1 {
			qwen4_kv_add_range(tier, &mtp.bufs.pool_keys, 0, u64(mtp.dims.idx_dim)*size_of(f32), mtp_first/ratio, mtp_end/ratio)
		}
	}
}

// qwen4_kv_add_state lists the device bytes of the state at `pos`. The rows come from
// the live caches, and the rest from `snap` when it is given.
@(private)
qwen4_kv_add_state :: proc(tier: ^Qwen4_Kv_Tier, snap: ^Qwen4_Vk_Hybrid_Snapshot, first, pos: int) {
	executor := tier.executor
	cfg := &executor.weights.cfg
	bind := &executor.trunk_bind
	recurrent := [3]^vk.Buffer{&bind.recurrent, &bind.conv, &bind.ple_conv}
	sizes := [3]u64{bind.recurrent.size, bind.conv.size, bind.ple_conv.size}
	if snap != nil {
		recurrent = {&snap.recurrent, &snap.conv, &snap.ple_conv}
	}
	for buffer, index in recurrent {
		qwen4_kv_add_range(tier, buffer, 0, sizes[index], 0, 1)
	}
	qwen4_kv_add_rows(tier, first, pos)
	if ratio := qwen4_state_compress_ratio(cfg); ratio > 1 {
		slot: u64
		for &block in executor.weights.blocks[:cfg.trunk_block_count] {
			if block.kind != .Recurrent {
				qwen4_kv_add_range(tier, &bind.idx_raw, slot*bind.idx_raw_stride, qwen4_kv_index_row(cfg), pos/ratio*ratio, pos)
				slot += 1
			}
		}
	}
	if mtp := executor.mtp_prefill; mtp != nil && mtp.dims.kpool > 1 {
		ratio, mtp_end := mtp.dims.kpool, qwen4_kv_mtp_end(pos)
		qwen4_kv_add_range(tier, &mtp.bufs.index_keys, 0, u64(mtp.dims.idx_dim)*size_of(f32), mtp_end/ratio*ratio, mtp_end)
	}
}

@(private)
qwen4_kv_add_range :: proc(tier: ^Qwen4_Kv_Tier, buffer: ^vk.Buffer, base, row: u64, first, end: int) {
	if end > first && row > 0 {
		append(&tier.ranges, vk.Buffer_Range{buffer, base+u64(first)*row, u64(end-first)*row})
	}
}

@(private)
qwen4_kv_ranges_bytes :: proc(ranges: []vk.Buffer_Range) -> (bytes: int) {
	for range in ranges {
		bytes += int(range.size)
	}
	return
}

@(private)
qwen4_kv_tail_bytes :: proc(tier: ^Qwen4_Kv_Tier, logits: int) -> int {
	return size_of(Qwen4_Kv_Tier_Tail) + (len(tier.state.res_hc)+logits)*size_of(f32)
}

// qwen4_kv_read and qwen4_kv_write move the listed ranges. The engine can have work on
// the queue: the copy runs after it.
@(private)
qwen4_kv_read :: proc(tier: ^Qwen4_Kv_Tier, dst: []u8) -> bool {
	vk.copy_scope("copy.kv_tier_readback")
	if qwen4_vk_hybrid_wait_pending(tier.executor) != .None {
		return false
	}
	err := vk.read_ranges(&tier.executor.ctx, &tier.staging, tier.ranges[:], dst)
	return err == .None || qwen4_vk_hybrid_vk_failure(tier.executor, err) == .None
}

@(private)
qwen4_kv_write :: proc(tier: ^Qwen4_Kv_Tier, src: []u8) -> bool {
	vk.copy_scope("copy.kv_tier_upload")
	if qwen4_vk_hybrid_wait_pending(tier.executor) != .None {
		return false
	}
	err := vk.write_ranges(&tier.executor.ctx, &tier.staging, tier.ranges[:], src)
	return err == .None || qwen4_vk_hybrid_vk_failure(tier.executor, err) == .None
}
