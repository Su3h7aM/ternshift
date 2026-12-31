package model

import "../tracy"
import "core:fmt"
import "core:os"
import "core:slice"
import "core:strings"
import "core:sync"
import "core:time"
import vk "../vk"

// The expert pool follows the card. Every slab the card could hold has a fixed
// address in a sparse buffer; memory blocks are attached while VRAM is free and
// detached, coldest first, when the KV cache or another program needs it.

@(private)
QWEN4_VRAM_CHECK_INTERVAL :: 250 * time.Millisecond

// How long nothing may be evicted before the reserve shrinks by one block.
@(private)
QWEN4_VRAM_CALM_INTERVAL :: 5 * time.Second

// Blocks attached per check, so one step never stalls decoding for long.
@(private)
QWEN4_VRAM_GROW_BLOCKS :: 8

@(private)
Qwen4_Vram_Follow :: struct {
	card:          int,
	total_bytes:   u64,
	reserve_bytes: u64,
	floor_bytes:   u64,
	block_bytes:   u64,
	// fdinfo is where the kernel reports what it evicted from this process.
	fdinfo:        [64]u8,
	fdinfo_len:    int,
	checked:       time.Tick,
	reserve_moved: time.Tick,
	evicted_bytes: u64,
}

// qwen4_vram_follow_init reports whether the pool can follow free VRAM: the
// queue must support sparse buffers and exactly one card must match the device.
@(private)
qwen4_vram_follow_init :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, options: Qwen4_Vk_Hybrid_Options) -> bool {
	if !options.dynamic_vram || options.slab_limit > 0 || !executor.ctx.caps.sparse_buffers {
		return false
	}
	card := -1
	for index in 0 ..< QWEN4_VK_HYBRID_DRM_CARDS {
		if _, match, found := qwen4_vk_hybrid_drm_card(index, &executor.ctx); found && match {
			if card >= 0 {
				return false
			}
			card = index
		}
	}
	if card < 0 {
		return false
	}
	path: [160]u8
	total, ok := qwen4_vk_hybrid_read_u64_file(
		fmt.bprintf(path[:], "%s/card%d/device/mem_info_vram_total", QWEN4_VK_HYBRID_DRM_ROOT, card),
	)
	if !ok || total == 0 {
		return false
	}
	now := time.tick_now()
	executor.vram_follow = {
		card = card, total_bytes = total, checked = now, reserve_moved = now,
		reserve_bytes = options.vram_reserve.start_bytes, floor_bytes = options.vram_reserve.floor_bytes,
		block_bytes = options.vram_block_bytes > 0 ? options.vram_block_bytes : vk.SPARSE_BLOCK_BYTES,
	}
	return true
}

@(private)
qwen4_vram_backed_bytes :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> (bytes: u64) {
	for sparse in executor.sparse_slabs {
		bytes += sparse.backed_bytes
	}
	return
}

// qwen4_vram_reserved_bytes is the part of the plan that is not expert slabs.
@(private)
qwen4_vram_reserved_bytes :: proc(manager: ^Residency_Manager) -> u64 {
	return saturating_add(saturating_add(manager.dense_bytes, manager.kv_ssm_bytes), RESIDENCY_HEADROOM_BYTES)
}

// qwen4_vram_fit attaches or detaches blocks until the pool fills what
// `plan_budget_bytes` leaves for it. Detaching needs an idle GPU and no pending
// promotion. Running out of memory while attaching is not an error: the pool
// stays smaller and the reserve grows.
@(private)
qwen4_vram_fit :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	manager := &executor.residency
	reserved := qwen4_vram_reserved_bytes(manager)
	available := executor.plan_budget_bytes - min(executor.plan_budget_bytes, reserved)
	backed := qwen4_vram_backed_bytes(executor)
	defer executor.vram_accounted_bytes = executor.vram_accounted_bytes - min(executor.vram_accounted_bytes, backed) +
		qwen4_vram_backed_bytes(executor)
	if backed > available {
		return qwen4_vram_detach(executor, backed-available)
	}
	err := qwen4_vram_attach(executor, available-backed)
	residency_borrow_refill_prepare(manager)
	return err
}

// qwen4_vram_detach frees at least `bytes`, taking the blocks whose experts are
// worth the least first. The evicted experts are remembered for refill.
@(private)
qwen4_vram_detach :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, bytes: u64) -> Qwen4_Vk_Hybrid_Error {
	manager := &executor.residency
	fitq := qwen4_vram_fitq_pool(executor)
	if fitq != nil {
		// No promotion can take a block while it leaves.
		qwen4_vk_fitq_pool_drain(fitq)
		sync.mutex_lock(&fitq.promo_mu)
	}
	defer if fitq != nil {
		sync.mutex_unlock(&fitq.promo_mu)
	}
	heat := make([][]f64, len(executor.sparse_slabs), context.temp_allocator)
	leaving := make([][dynamic]int, len(executor.sparse_slabs), context.temp_allocator)
	for sparse, chunk in executor.sparse_slabs {
		heat[chunk] = make([]f64, len(sparse.blocks), context.temp_allocator)
		slice.fill(heat[chunk], f64(0))
		leaving[chunk] = make([dynamic]int, context.temp_allocator)
	}
	for slab, index in manager.slabs {
		if index >= len(executor.slabs) || !slab.occupant {
			continue
		}
		place := executor.slabs[index]
		chunk := place.chunk
		if chunk < 0 || chunk >= len(executor.sparse_slabs) {
			continue
		}
		first, last := qwen4_vram_slab_blocks(executor, index)
		if residency_slab_upload_pending(manager, slab) {
			for block in first ..= last {
				if block >= 0 && block < len(heat[chunk]) {
					heat[chunk][block] = max(f64)
				}
			}
			continue
		}
		layer := int(slab.layer)
		stat_index := layer*manager.expert_count+int(slab.expert)
		hits := residency_decode_hits(manager.access[stat_index], manager.step)+1
		value := residency_decode_benefit(manager, layer, f64(hits))/residency_rank_bytes(manager, layer, int(slab.expert))
		for block in first ..= last {
			if block >= 0 && block < len(heat[chunk]) {
				heat[chunk][block] += value
			}
		}
	}
	if fitq != nil {
		qwen4_vk_fitq_arena_heat(fitq, heat, executor.sparse_slabs[0].block_bytes)
	}
	freed: u64
	for freed < bytes {
		best_chunk, best_block := -1, -1
		for &sparse, chunk in executor.sparse_slabs {
			for block, index in sparse.blocks {
				if block.memory == 0 || heat[chunk][index] >= max(f64) {
					continue
				}
				if best_chunk < 0 || heat[chunk][index] < heat[best_chunk][best_block] ||
				   (heat[chunk][index] == heat[best_chunk][best_block] &&
				    (chunk < best_chunk || (chunk == best_chunk && index < best_block))) {
					best_chunk, best_block = chunk, index
				}
			}
		}
		if best_chunk < 0 {
			break
		}
		heat[best_chunk][best_block] = max(f64)
		append(&leaving[best_chunk], best_block)
		freed += vk.sparse_block_size(&executor.sparse_slabs[best_chunk], best_block)
	}
	residency_refill_keep_pending(manager)
	for chunk_leaving, chunk in leaving {
		if len(chunk_leaving) == 0 {
			continue
		}
		if fitq != nil {
			for block in chunk_leaving {
				qwen4_vk_fitq_arena_set_offline(fitq, chunk, block, executor.sparse_slabs[chunk].block_bytes, true)
			}
		}
		for &slab, index in executor.slabs {
			if slab.chunk != chunk || manager.offline[index] {
				continue
			}
			first, last := qwen4_vram_slab_blocks(executor, index)
			for block in chunk_leaving {
				if block < first || block > last {
					continue
				}
				if manager.slabs[index].occupant {
					if residency_slab_upload_pending(manager, manager.slabs[index]) {
						break
					}
					residency_record_refill(manager, manager.slabs[index])
					residency_evict_slab(manager, index, manager.step, for_borrow = true)
				}
				residency_set_offline(manager, index, true)
				break
			}
		}
		if err := vk.sparse_set_backed(&executor.ctx, &executor.sparse_slabs[chunk], chunk_leaving[:], false); err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
	}
	residency_borrow_refill_prepare(manager)
	return .None
}

// qwen4_vram_attach backs up to `bytes` more, keeping the slab classes filled in
// the proportions the layout gave them.
@(private)
qwen4_vram_attach :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, bytes: u64) -> Qwen4_Vk_Hybrid_Error {
	manager := &executor.residency
	joining := make([][dynamic]int, len(executor.sparse_slabs), context.temp_allocator)
	filled := make([]u64, len(executor.sparse_slabs), context.temp_allocator)
	cursor := make([]int, len(executor.sparse_slabs), context.temp_allocator)
	active_bytes := make([]u64, len(executor.sparse_slabs), context.temp_allocator)
	for slab, index in executor.slabs {
		if slab.chunk < 0 || slab.chunk >= len(executor.sparse_slabs) ||
		   !residency_slab_active(manager, index) {
			continue
		}
		end := slab.offset+qwen4_slab_stride(executor, index)
		if end > active_bytes[slab.chunk] {
			active_bytes[slab.chunk] = end
		}
	}
	fitq := qwen4_vram_fitq_pool(executor)
	for sparse, chunk in executor.sparse_slabs {
		if fitq != nil {
			active_bytes[chunk] = sparse.size
		}
		joining[chunk] = make([dynamic]int, context.temp_allocator)
		filled[chunk] = sparse.backed_bytes
	}
	left := bytes
	for {
		best := -1
		best_ratio: f64
		for &sparse, chunk in executor.sparse_slabs {
			if active_bytes[chunk] == 0 {
				continue
			}
			for cursor[chunk] < len(sparse.blocks) && sparse.blocks[cursor[chunk]].memory != 0 {
				cursor[chunk] += 1
			}
			if cursor[chunk] >= len(sparse.blocks) ||
			   u64(cursor[chunk])*sparse.block_bytes >= active_bytes[chunk] {
				continue
			}
			ratio := f64(filled[chunk])/f64(max(active_bytes[chunk], 1))
			if vk.sparse_block_size(&sparse, cursor[chunk]) <= left &&
			   (best < 0 || ratio < best_ratio) {
				best, best_ratio = chunk, ratio
			}
		}
		if best < 0 {
			break
		}
		size := vk.sparse_block_size(&executor.sparse_slabs[best], cursor[best])
		append(&joining[best], cursor[best])
		cursor[best] += 1
		filled[best] += size
		left -= size
	}
	for chunk_joining, chunk in joining {
		if len(chunk_joining) == 0 {
			continue
		}
		sparse := &executor.sparse_slabs[chunk]
		err := vk.sparse_set_backed(&executor.ctx, sparse, chunk_joining[:], true)
		if err != .None && err != .Memory_Allocate_Failed {
			return qwen4_vk_hybrid_vk_failure(executor, err)
		}
		if fitq != nil {
			sync.mutex_lock(&fitq.promo_mu)
			for block in chunk_joining {
				if sparse.blocks[block].memory != 0 {
					qwen4_vk_fitq_arena_set_offline(fitq, chunk, block, sparse.block_bytes, false)
				}
			}
			sync.mutex_unlock(&fitq.promo_mu)
		}
		for slab, index in executor.slabs {
			if slab.chunk != chunk || !manager.offline[index] {
				continue
			}
			if !residency_slab_active(manager, index) {
				continue
			}
			first, last := qwen4_vram_slab_blocks(executor, index)
			whole := true
			for block in sparse.blocks[first:last+1] {
				whole &&= block.memory != 0
			}
			if whole {
				residency_set_offline(manager, index, false)
			}
		}
		if err != .None {
			qwen4_vram_raise_reserve(&executor.vram_follow, vk.SPARSE_BLOCK_BYTES*QWEN4_VRAM_GROW_BLOCKS)
			return .None
		}
	}
	return .None
}

// qwen4_vram_slab_blocks is the inclusive range of blocks a slab lies on.
@(private)
qwen4_vram_slab_blocks :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, slab: int) -> (first, last: int) {
	place := executor.slabs[slab]
	block_bytes := executor.sparse_slabs[place.chunk].block_bytes
	stride := qwen4_slab_stride(executor, slab)
	return int(place.offset/block_bytes), int((place.offset+stride-1)/block_bytes)
}

@(private)
qwen4_vram_raise_reserve :: proc(follow: ^Qwen4_Vram_Follow, bytes: u64) {
	follow.reserve_bytes = min(follow.reserve_bytes+bytes, follow.total_bytes/2)
	follow.reserve_moved = time.tick_now()
}

// qwen4_vram_adapt_reserve raises the reserve when the driver evicted more of
// this process than at the last check, and lowers it step by step while nothing
// is. An eviction that only persists is old news: buffers an idle engine does
// not touch never come back, and must not shrink the pool again and again.
@(private)
qwen4_vram_adapt_reserve :: proc(follow: ^Qwen4_Vram_Follow, evicted: u64, since_moved: time.Duration) {
	grown := evicted - min(evicted, follow.evicted_bytes)
	follow.evicted_bytes = evicted
	if grown > 0 {
		// The pool already gives back what was evicted. The reserve only learns
		// that the margin was too small.
		qwen4_vram_raise_reserve(follow, clamp(grown, vk.SPARSE_BLOCK_BYTES, QWEN4_VRAM_GROW_BLOCKS*vk.SPARSE_BLOCK_BYTES))
	} else if evicted < vk.SPARSE_BLOCK_BYTES && since_moved > QWEN4_VRAM_CALM_INTERVAL && follow.reserve_bytes > follow.floor_bytes {
		follow.reserve_bytes = max(follow.floor_bytes, follow.reserve_bytes-min(follow.reserve_bytes, vk.SPARSE_BLOCK_BYTES))
		follow.reserve_moved = time.tick_now()
	}
}

// qwen4_vram_slab_target is how many bytes the pool should hold. `used` is the
// whole card's use, `backed` the pool's share of it, and `pending` what the plan
// reserves but has not allocated yet.
@(private)
qwen4_vram_slab_target :: proc(total, reserve, used, backed, pending: u64) -> u64 {
	limit := total - min(total, reserve)
	others := saturating_add(used-min(used, backed), pending)
	return limit - min(limit, others)
}

// qwen4_vram_fitq_pool is the FITQ expert pool, which places its experts in the
// sparse blocks itself, or nil for the formats with slabs.
@(private)
qwen4_vram_fitq_pool :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> ^Qwen4_Vk_Fitq_Pool {
	return &executor.fitq_vk.pool if executor.fitq_vk != nil else nil
}

// qwen4_vram_pool_full reports that no block without memory can join the pool.
@(private)
qwen4_vram_pool_full :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> bool {
	if executor.fitq_vk == nil {
		return executor.residency.offline_slabs == 0
	}
	for sparse in executor.sparse_slabs {
		if sparse.backed_bytes < sparse.size {
			return false
		}
	}
	return true
}

// qwen4_vram_free_target is qwen4_vram_slab_target for the present use of the card
// and the limit of the process.
@(private)
qwen4_vram_free_target :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, used, backed: u64) -> u64 {
	follow := &executor.vram_follow
	reserved := qwen4_vram_reserved_bytes(&executor.residency)
	ledger := vk.vram_usage()
	fixed := ledger.vram_allocated_bytes - min(ledger.vram_allocated_bytes, backed)
	pending := reserved - min(reserved, fixed)
	target := qwen4_vram_slab_target(follow.total_bytes, follow.reserve_bytes, used, backed, pending)
	if ledger.vram_hard_limit_bytes > 0 {
		target = min(target, qwen4_vram_slab_target(ledger.vram_hard_limit_bytes, 0, ledger.vram_allocated_bytes, backed, pending))
	}
	return target
}

// qwen4_vram_rebalance resizes the pool to the card's current use. The GPU must
// be idle. It does nothing between checks.
@(private)
qwen4_vram_rebalance :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	follow := &executor.vram_follow
	if len(executor.sparse_slabs) == 0 || executor.freeze_promotions ||
	   time.tick_since(follow.checked) < QWEN4_VRAM_CHECK_INTERVAL {
		return .None
	}
	follow.checked = time.tick_now()
	used, match, found := qwen4_vk_hybrid_drm_card(follow.card, &executor.ctx)
	if !found || !match {
		return .None
	}
	evicted := qwen4_vram_evicted_bytes(follow)
	qwen4_vram_adapt_reserve(follow, evicted, time.tick_since(follow.reserve_moved))
	// The card is full at most. Without the part that the kernel moved out, a pool
	// that is too large looks as if it fits, and grows again.
	used = saturating_add(used, evicted)
	backed := qwen4_vram_backed_bytes(executor)
	reserved := qwen4_vram_reserved_bytes(&executor.residency)
	target := qwen4_vram_free_target(executor, used, backed)
	if target < backed {
		qwen4_vk_hybrid_drain_promotions(executor) or_return
	} else if target < backed+2*vk.SPARSE_BLOCK_BYTES || qwen4_vram_pool_full(executor) {
		executor.plan_budget_bytes = reserved+backed
		return .None
	} else {
		target = min(target, backed+QWEN4_VRAM_GROW_BLOCKS*vk.SPARSE_BLOCK_BYTES)
	}
	executor.plan_budget_bytes = reserved+target
	return qwen4_vram_fit(executor)
}

// qwen4_vk_hybrid_follow_vram resizes the pool between requests, so an idle
// engine also makes room for other programs.
qwen4_vk_hybrid_follow_vram :: proc(executor: ^Qwen4_Vk_Hybrid_Executor) -> Qwen4_Vk_Hybrid_Error {
	tracy.zone("qwen4.vram_follow")
	if executor == nil || len(executor.sparse_slabs) == 0 {
		return .None
	}
	qwen4_vk_hybrid_wait_pending(executor) or_return
	return qwen4_vram_rebalance(executor)
}

// qwen4_vram_evicted_bytes is how much of this process's VRAM the kernel moved
// to system memory. Zero when the driver does not report it.
@(private)
qwen4_vram_evicted_bytes :: proc(follow: ^Qwen4_Vram_Follow) -> u64 {
	if follow.fdinfo_len == 0 {
		entries, err := os.read_all_directory_by_path("/proc/self/fdinfo", context.temp_allocator)
		if err != nil {
			return 0
		}
		for entry in entries {
			path := fmt.bprintf(follow.fdinfo[:], "/proc/self/fdinfo/%s", entry.name)
			if _, ok := qwen4_vram_parse_evicted(path); ok {
				follow.fdinfo_len = len(path)
				break
			}
		}
	}
	bytes, _ := qwen4_vram_parse_evicted(string(follow.fdinfo[:follow.fdinfo_len]))
	return bytes
}

// qwen4_vram_parse_evicted reads the fdinfo file at `path`. Some kernels report no
// eviction for memory that may also live in system memory, so what the process
// asked for and does not have in VRAM counts too.
@(private)
qwen4_vram_parse_evicted :: proc(path: string) -> (bytes: u64, ok: bool) {
	data, err := os.read_entire_file(path, context.temp_allocator)
	if err != nil {
		return 0, false
	}
	return qwen4_vram_evicted_from(string(data))
}

@(private)
qwen4_vram_evicted_from :: proc(fdinfo: string) -> (bytes: u64, ok: bool) {
	field :: proc(text, key: string) -> (bytes: u64, ok: bool) {
		at := strings.index(text, key)
		if at < 0 {
			return 0, false
		}
		line := text[at+len(key):]
		if end := strings.index_byte(line, '\n'); end >= 0 {
			line = line[:end]
		}
		kib, parsed := linux_parse_decimal_u64(strings.trim_space(line), " KiB")
		return kib*1024, parsed
	}
	bytes = field(fdinfo, "amd-evicted-vram:") or_return
	requested, has_requested := field(fdinfo, "amd-requested-vram:")
	resident, has_resident := field(fdinfo, "drm-resident-vram:")
	if has_requested && has_resident {
		bytes = max(bytes, requested-min(requested, resident))
	}
	return bytes, true
}
