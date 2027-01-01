package model

import "core:fmt"
import "core:testing"
import "core:time"
import vk "../vk"

@(test)
test_fitq_mtp_promote_only_hot_misses_that_fit :: proc(t: ^testing.T) {
	bank: Qwen4_Mtp_Vk_Fitq
	bank.expert_sizes = []u64{64, 128, 128, 256}
	bank.slot_bytes[0] = 64
	bank.slot_bytes[1] = 128
	bank.route_heat[1] = 2
	bank.route_heat[2] = 2
	bank.route_heat[3] = 20
	misses := []Qwen4_Moe_Cpu_Expert_Ref{{expert_id = 3}, {expert_id = 2}}
	incoming, victim := qwen4_mtp_vk_fitq_replacement(&bank, misses)
	testing.expect(t, incoming == -1 && victim == -1)
	bank.route_heat[2] += 1
	incoming, victim = qwen4_mtp_vk_fitq_replacement(&bank, misses)
	testing.expect(t, incoming == 2 && victim == 1)

	ctx: vk.Compute_Context
	if vk.vk_init(&ctx) != .None {
		return
	}
	defer vk.vk_destroy(&ctx)
	stage, stage_err := vk.create_buffer(&ctx, 128, .Staging)
	if !testing.expect(t, stage_err == .None) {
		return
	}
	defer vk.destroy_buffer(&ctx, &stage)
	device, device_err := vk.create_buffer(&ctx, 192, .Device_Local)
	if !testing.expect(t, device_err == .None) {
		return
	}
	defer vk.destroy_buffer(&ctx, &device)
	readback, read_err := vk.create_buffer(&ctx, 4, .Readback)
	if !testing.expect(t, read_err == .None) {
		return
	}
	defer vk.destroy_buffer(&ctx, &readback)
	bank.experts_buf, bank.promo_stage = device, stage
	bank.expert_offs = []u64{0, 64, max(u64), max(u64)}
	bank.expert_meta = []Qwen4_Vk_Fitq_Expert_Meta{{}, {}, {gu_streams_size = 4}, {}}
	entry := Fitq_Entry{streams = []u8{13, 17, 19, 23}}
	pairs := []Fitq_Expert_Pair{{}, {}, {&entry, &entry}, {}}
	qwen4_mtp_vk_fitq_stage_miss(&bank, pairs, misses)
	command, cmd_err := vk.cmd_begin(&ctx)
	if !testing.expect(t, cmd_err == .None) {
		return
	}
	qwen4_mtp_vk_fitq_record_promotion(&bank, &command)
	testing.expect(t, vk.cmd_end_and_submit(&command) == .None)
	testing.expect(t, bank.expert_offs[1] == max(u64) && bank.expert_offs[2] == 64)
	testing.expect(t, vk.copy_buffer(&ctx, &readback, &device, 4, 0, 64) == .None)
	testing.expect(t, (^u32)(readback.mapped)^ == 0x1713110d)
}

@(test)
test_fitq_residency_record_stat_preserves_slots :: proc(t: ^testing.T) {
	layout := Residency_Layout{
		dense_vram_bytes  = 0,
		kv_ssm_vram_bytes = 0,
		expert_slab_bytes = 1024,
		vram_budget_bytes = 2048,
	}
	manager: Residency_Manager
	err := residency_manager_init(&manager, layout, 1, 4, context.allocator)
	testing.expect(t, err == .None, "residency_manager_init failed")
	defer residency_manager_destroy(&manager)

	for step in u64(1) ..< 16 {
		residency_record_stat(&manager, 0, 0, step)
		residency_record_stat(&manager, 0, 1, step)
		residency_record_stat(&manager, 0, 2, step)
		residency_record_stat(&manager, 0, 3, step)
	}
	for eid in 0 ..< 4 {
		testing.expect_value(t, manager.slab_for_expert[eid], i32(-1))
		testing.expect(t, manager.access[eid].touched, "expected access stat touched")
		testing.expect_value(t, manager.access[eid].hits, u32(15))
	}
	for s in manager.slabs {
		testing.expect(t, !s.occupant, "residency_record_stat must not place experts")
	}
}

@(private)
check_arena_invariants :: proc(t: ^testing.T, p: ^Qwen4_Vk_Fitq_Pool, chunk_granules: []u32, total_experts: int) -> bool {
	seen_count := make([]int, total_experts, context.temp_allocator)
	for ci in 0 ..< len(p.arena_segs) {
		segs := p.arena_segs[ci]
		cursor: u32 = 0
		for seg in segs {
			if seg.start_g != cursor || seg.len_g == 0 {
				testing.expectf(t, false, "chunk %d seg gap/overlap: start=%d len=%d expected=%d", ci, seg.start_g, seg.len_g, cursor)
				return false
			}
			cursor += seg.len_g
			if seg.owner >= 0 {
				ow := int(seg.owner)
				if ow >= total_experts {
					testing.expectf(t, false, "owner out of range: %d", ow)
					return false
				}
				seen_count[ow] += 1
				if int(p.expert_chunk[ow]) != ci || p.expert_start_g[ow] != seg.start_g || p.expert_len_g[ow] != seg.len_g {
					testing.expectf(t, false, "owner %d mismatch: seg=(%d,%d,%d) tbl=(%d,%d,%d)", ow, ci, seg.start_g, seg.len_g, p.expert_chunk[ow], p.expert_start_g[ow], p.expert_len_g[ow])
					return false
				}
				if p.expert_in_flight[ow] != seg.inflight {
					testing.expectf(t, false, "owner %d inflight mismatch: seg=%v tbl=%v", ow, seg.inflight, p.expert_in_flight[ow])
					return false
				}
			}
		}
		if cursor != chunk_granules[ci] {
			testing.expectf(t, false, "chunk %d total=%d expected=%d", ci, cursor, chunk_granules[ci])
			return false
		}
	}
	for e in 0 ..< total_experts {
		if p.uploaded[e] || p.expert_in_flight[e] {
			if seen_count[e] != 1 {
				testing.expectf(t, false, "active expert %d seen %d times (up=%v inf=%v)", e, seen_count[e], p.uploaded[e], p.expert_in_flight[e])
				return false
			}
		} else {
			if seen_count[e] != 0 {
				testing.expectf(t, false, "inactive expert %d still in arena (%d times)", e, seen_count[e])
				return false
			}
		}
	}
	return true
}

@(test)
test_fitq_arena_randomized_invariants :: proc(t: ^testing.T) {
	total_experts :: 512
	chunk_granules := [2]u32{1600, 1600} // ~200 MiB simulated pool in 64 KiB granules
	p: Qwen4_Vk_Fitq_Pool
	p.arena_segs = make([][dynamic]Qwen4_Vk_Fitq_Arena_Seg, len(chunk_granules))
	defer {
		for &s in p.arena_segs { delete(s) }
		delete(p.arena_segs)
		delete(p.expert_chunk)
		delete(p.expert_start_g)
		delete(p.expert_len_g)
		delete(p.expert_in_use_pos)
		delete(p.uploaded)
		delete(p.expert_in_flight)
		delete(p.last_use)
		delete(p.heat)
	}
	for ci in 0 ..< len(chunk_granules) {
		p.arena_segs[ci] = make([dynamic]Qwen4_Vk_Fitq_Arena_Seg, 0, 256)
		append(&p.arena_segs[ci], Qwen4_Vk_Fitq_Arena_Seg{start_g = 0, len_g = chunk_granules[ci], owner = -1})
	}
	p.expert_chunk = make([]i32, total_experts)
	for &v in p.expert_chunk { v = -1 }
	p.expert_start_g = make([]u32, total_experts)
	p.expert_len_g = make([]u32, total_experts)
	p.expert_in_use_pos = make([]u64, total_experts)
	p.uploaded = make([]bool, total_experts)
	p.expert_in_flight = make([]bool, total_experts)
	p.last_use = make([]u64, total_experts)
	p.lru_tick = 1
	p.heat = make([]f32, total_experts)

	sizes: [total_experts]u32
	rng: u64 = 0x9e3779b97f4a7c15
	next_rng :: proc(s: ^u64) -> u64 {
		x := s^
		x ~= x << 13
		x ~= x >> 7
		x ~= x << 17
		s^ = x
		return x
	}
	for e in 0 ..< total_experts {
		sizes[e] = 10 + u32(next_rng(&rng) % 16) // 640..1600 KiB in 64 KiB granules
	}

	// Preload via find_free.
	for e in 0 ..< total_experts {
		ci, start_g, ok := qwen4_vk_fitq_arena_find_free(&p, sizes[e], i32(e))
		if !ok {
			break
		}
		p.expert_chunk[e] = i32(ci)
		p.expert_start_g[e] = start_g
		p.expert_len_g[e] = sizes[e]
		p.uploaded[e] = true
	}
	testing.expect(t, check_arena_invariants(t, &p, chunk_granules[:], total_experts), "initial preload invariants failed")

	Inflight_Item :: struct { chunk: int, start_g: u32, flat: int }
	inflight: [dynamic]Inflight_Item
	defer delete(inflight)

	BLOCK_BYTES :: 100*FITQ_ARENA_GRANULE
	offline: [2][16]bool
	epoch: u64 = 1
	alloc_calls := 0
	alloc_ns: i64 = 0
	for step in 0 ..< 4000 {
		free_all(context.temp_allocator)
		if step % 25 == 0 {
			epoch += 1
		}
		if step % 40 == 0 {
			// The coldest block leaves the pool, or a block comes back.
			heat := [][]f64{make([]f64, 16, context.temp_allocator), make([]f64, 16, context.temp_allocator)}
			qwen4_vk_fitq_arena_heat(&p, heat, BLOCK_BYTES)
			chunk, block := int(next_rng(&rng) % 2), 0
			for value, at in heat[chunk] {
				if value < heat[chunk][block] { block = at }
			}
			if step % 80 == 0 { block = int(next_rng(&rng) % 16) }
			if offline[chunk][block] || heat[chunk][block] < max(f64) {
				offline[chunk][block] = !offline[chunk][block]
				qwen4_vk_fitq_arena_set_offline(&p, chunk, block, BLOCK_BYTES, offline[chunk][block])
			}
		}
		op := next_rng(&rng) % 10
		if op < 3 && len(inflight) > 0 {
			idx := int(next_rng(&rng) % u64(len(inflight)))
			item := inflight[idx]
			unordered_remove(&inflight, idx)
			ok_done := (next_rng(&rng) % 5) != 0 // 80% success, 20% failure
			qwen4_vk_fitq_arena_clear_inflight(&p, item.chunk, item.start_g, item.flat, ok_done)
		} else if op < 6 {
			e := int(next_rng(&rng) % total_experts)
			if p.uploaded[e] && !p.expert_in_flight[e] {
				p.expert_in_use_pos[e] = epoch
				qwen4_vk_fitq_pool_touch(&p, e)
			}
		} else {
			e := int(next_rng(&rng) % total_experts)
			if !p.uploaded[e] && !p.expert_in_flight[e] {
				mark := (next_rng(&rng) % 2) == 0
				// Snapshot protected experts before alloc.
				t0 := time.tick_now()
				ci, start_g, ok := qwen4_vk_fitq_arena_alloc(&p, sizes[e], e, epoch, mark)
				alloc_ns += i64(time.tick_diff(t0, time.tick_now()))
				alloc_calls += 1
				if ok && mark {
					append(&inflight, Inflight_Item{ci, start_g, e})
				}
				// Verify every in-flight item is still present and untouched.
				for item in inflight {
					testing.expect(t, p.expert_in_flight[item.flat], "inflight expert evicted")
					testing.expect_value(t, int(p.expert_chunk[item.flat]), item.chunk)
					testing.expect_value(t, p.expert_start_g[item.flat], item.start_g)
				}
			}
		}
		if !check_arena_invariants(t, &p, chunk_granules[:], total_experts) {
			break
		}
		covered := 0
		for segs in p.arena_segs {
			for seg in segs {
				if seg.owner == FITQ_ARENA_OFFLINE { covered += int(seg.len_g) }
			}
		}
		for blocks in offline {
			for gone in blocks {
				if gone { covered -= 100 }
			}
		}
		if !testing.expectf(t, covered == 0, "step %d: an expert is in a block with no memory", step) {
			break
		}
	}
	if alloc_calls > 0 {
		fmt.eprintfln("fitq-arena test: %d allocs, avg=%.2f us/alloc", alloc_calls, f64(alloc_ns)/f64(alloc_calls)/1000.0)
	}
}

@(test)
test_fitq_offload_prefetch_match_and_peek :: proc(t: ^testing.T) {
	// Verify non_resident skips uploaded and non-inflight experts without touching LRU or heat state.
	uploaded := [6]bool{true, false, true, false, false, true}
	inflight := [6]bool{false, false, true, false, false, false}
	last_use := [6]u64{10, 20, 30, 40, 50, 60}
	in_use_pos := [6]u64{1, 2, 3, 4, 5, 6}
	heat := [6]f32{1.0, 2.0, 3.0, 4.0, 5.0, 6.0}
	p := Qwen4_Vk_Fitq_Pool{
		layer_count       = 1,
		expert_count      = 6,
		uploaded          = uploaded[:],
		expert_in_flight  = inflight[:],
		last_use          = last_use[:],
		lru_tick          = 60,
		heat              = heat[:],
		heat_window       = 42,
		expert_in_use_pos = in_use_pos[:],
	}
	picked: [4]i32
	n := qwen4_vk_fitq_pool_non_resident(&p, 0, picked[:])
	testing.expect_value(t, n, 4)
	testing.expect_value(t, picked, [4]i32{1, 2, 3, 4})
	testing.expect_value(t, last_use, [6]u64{10, 20, 30, 40, 50, 60})
	testing.expect_value(t, p.lru_tick, u64(60))
	testing.expect_value(t, heat, [6]f32{1.0, 2.0, 3.0, 4.0, 5.0, 6.0})
	testing.expect_value(t, p.heat_window, u64(42))
	testing.expect_value(t, in_use_pos, [6]u64{1, 2, 3, 4, 5, 6})

	// Verify consume_offload_prefetch swaps hits to their matching scratch slot
	// index, handles misses and out-of-order entries, and transfers state to seed.
	batch := Qwen4_Vk_Hybrid_Batch{
		offload_prefetch = {
			layer   = 3,
			count   = 4,
			experts = {0 = 10, 1 = 99, 2 = 20, 3 = 30},
			values  = {0 = 11, 1 = 12, 2 = 13, 3 = 14},
		},
	}
	executor := Qwen4_Vk_Hybrid_Executor{}
	buckets := [5]Qwen4_Route_Bucket{
		{expert_id = 30, count = 8},
		{expert_id = 5, count = 7},
		{expert_id = 10, count = 6},
		{expert_id = 7, count = 5},
		{expert_id = 20, count = 4},
	}
	err := qwen4_vk_hybrid_batch_consume_offload_prefetch(&executor, &batch, 3, buckets[:])
	testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None)
	testing.expect_value(t, buckets[0].expert_id, i32(10))
	testing.expect_value(t, buckets[2].expert_id, i32(20))
	testing.expect_value(t, buckets[3].expert_id, i32(30))

	seed: Qwen4_Vk_Hybrid_Sdma_Seed
	qwen4_vk_hybrid_batch_take_offload_prefetch(&batch, 3, &seed)
	testing.expect_value(t, batch.offload_prefetch.count, 0)
	testing.expect(t, seed.prefilled[0] && seed.scratch[0] == 11, "slot 0 hit must stay bound")
	testing.expect(t, !seed.prefilled[1] && seed.scratch[1] == 0, "slot 1 miss must stay clear")
	testing.expect(t, seed.prefilled[2] && seed.scratch[2] == 13, "slot 2 hit must stay bound")
	testing.expect(t, seed.prefilled[3] && seed.scratch[3] == 14, "slot 3 hit must stay bound")

	// A prefetch for a different layer must be discarded on consume.
	batch.offload_prefetch = {layer = 2, count = 1, experts = {0 = 10}, values = {0 = 20}}
	err = qwen4_vk_hybrid_batch_consume_offload_prefetch(&executor, &batch, 4, buckets[:])
	testing.expect_value(t, err, Qwen4_Vk_Hybrid_Error.None)
	testing.expect_value(t, batch.offload_prefetch.count, 0)
}

@(private)
init_test_fitq_arena :: proc(p: ^Qwen4_Vk_Fitq_Pool, chunk_g: u32, total_experts: int) {
	p.arena_segs = make([][dynamic]Qwen4_Vk_Fitq_Arena_Seg, 1)
	p.arena_segs[0] = make([dynamic]Qwen4_Vk_Fitq_Arena_Seg, 0, 16)
	append(&p.arena_segs[0], Qwen4_Vk_Fitq_Arena_Seg{start_g = 0, len_g = chunk_g, owner = FITQ_ARENA_HOLE})
	p.expert_chunk = make([]i32, total_experts)
	for &v in p.expert_chunk { v = -1 }
	p.expert_start_g = make([]u32, total_experts)
	p.expert_len_g = make([]u32, total_experts)
	p.expert_in_use_pos = make([]u64, total_experts)
	p.uploaded = make([]bool, total_experts)
	p.expert_in_flight = make([]bool, total_experts)
	p.last_use = make([]u64, total_experts)
	p.lru_tick = 1
	p.heat = make([]f32, total_experts)
}

@(private)
destroy_test_fitq_arena :: proc(p: ^Qwen4_Vk_Fitq_Pool) {
	for &s in p.arena_segs { delete(s) }
	delete(p.arena_segs)
	delete(p.expert_chunk)
	delete(p.expert_start_g)
	delete(p.expert_len_g)
	delete(p.expert_in_use_pos)
	delete(p.uploaded)
	delete(p.expert_in_flight)
	delete(p.last_use)
	delete(p.heat)
}

@(test)
test_fitq_heat_per_byte_eviction_protects_small_hot :: proc(t: ^testing.T) {
	// Chunk holds 10-granule hot expert 0 and 20-granule colder expert 1.
	// Expert 1 has higher total heat (12 vs 10) and a newer LRU tick, but
	// lower heat-per-granule (0.6 vs 1.0). Admitting expert 2 must evict 1.
	p: Qwen4_Vk_Fitq_Pool
	init_test_fitq_arena(&p, 30, 3)
	defer destroy_test_fitq_arena(&p)

	_, _, ok0 := qwen4_vk_fitq_arena_alloc(&p, 10, 0, 1, false)
	_, _, ok1 := qwen4_vk_fitq_arena_alloc(&p, 20, 1, 1, false)
	testing.expect(t, ok0 && ok1, "initial placements must succeed")

	// Bring expert 0 to heat 10 (density 1.0) at older ticks.
	for _ in 0 ..< 9 {
		qwen4_vk_fitq_pool_touch(&p, 0)
	}
	// Bring expert 1 to heat 12 (density 0.6) at newer ticks.
	for _ in 0 ..< 11 {
		qwen4_vk_fitq_pool_touch(&p, 1)
	}
	testing.expect_value(t, p.heat[0], f32(10))
	testing.expect_value(t, p.heat[1], f32(12))
	testing.expect(t, p.last_use[1] > p.last_use[0], "expert 1 must be more recent")

	_, _, ok2 := qwen4_vk_fitq_arena_alloc(&p, 20, 2, 2, false)
	testing.expect(t, ok2, "evicting expert 1 must admit expert 2")
	testing.expect(t, p.uploaded[0], "small hot expert 0 must remain resident")
	testing.expect(t, !p.uploaded[1], "large lower-density expert 1 must be evicted")
	testing.expect(t, p.uploaded[2], "new expert 2 must be resident")
}

@(test)
test_fitq_heat_decay_ages_out_stale_hot_experts :: proc(t: ^testing.T) {
	// Chunk holds two 10-granule experts: 0 starts much hotter than 1,
	// then stops receiving touches while a new working set runs across
	// multiple decay windows. Expert 0 must age out and be evicted first.
	p: Qwen4_Vk_Fitq_Pool
	init_test_fitq_arena(&p, 20, 3)
	defer destroy_test_fitq_arena(&p)

	_, _, ok0 := qwen4_vk_fitq_arena_alloc(&p, 10, 0, 1, false)
	_, _, ok1 := qwen4_vk_fitq_arena_alloc(&p, 10, 1, 1, false)
	testing.expect(t, ok0 && ok1, "initial placements must succeed")

	for _ in 0 ..< 31 {
		qwen4_vk_fitq_pool_touch(&p, 0)
	}
	testing.expect_value(t, p.heat[0], f32(32))

	// Run 4 full decay windows touching only expert 1.
	for _ in 0 ..< 4 * int(FITQ_HEAT_DECAY_TICKS) {
		qwen4_vk_fitq_pool_touch(&p, 1)
	}
	testing.expect(t, p.heat[0] < p.heat[1], "stale expert 0 must decay below active expert 1")

	_, _, ok2 := qwen4_vk_fitq_arena_alloc(&p, 10, 2, 2, false)
	testing.expect(t, ok2, "evicting stale expert 0 must admit expert 2")
	testing.expect(t, !p.uploaded[0], "stale expert 0 must be evicted")
	testing.expect(t, p.uploaded[1], "active expert 1 must stay resident")
	testing.expect(t, p.uploaded[2], "new expert 2 must be resident")
}
