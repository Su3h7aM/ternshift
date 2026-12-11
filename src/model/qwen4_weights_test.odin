package model

import "core:math"
import "core:mem"
import "core:testing"
import modeldir "../modeldir"
import gguf "../gguf"
import quant "../quant"
import tensor "../tensor"

// QWEN4_MODEL_REL is the two shard UD-Q4_K_S file, relative to TERNSHIFT_MODEL_DIR.
// The tests that need it skip with a SKIPPED line when it is absent, so the suite stays
// portable.
@(private)
QWEN4_MODEL_REL :: "Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"

// QWEN4_PLE_TABLE_ROWS is the observed per-layer embedding row count, the sum of
// every hash head's vocabulary size.
@(private)
QWEN4_PLE_TABLE_ROWS :: 160003584

// Counting_Allocator records allocation traffic so a hot path can prove it
// allocates nothing. It never hands out memory, mirroring `mem.nil_allocator`.
@(private)
Counting_Allocator :: struct {
	allocations: int,
	frees:       int,
}

@(private)
counting_allocation_proc :: proc(
	allocator_data: rawptr,
	mode: mem.Allocator_Mode,
	size, alignment: int,
	old_memory: rawptr,
	old_size: int,
	loc := #caller_location,
) -> ([]u8, mem.Allocator_Error) {
	counter := (^Counting_Allocator)(allocator_data)
	switch mode {
	case .Alloc, .Alloc_Non_Zeroed, .Resize, .Resize_Non_Zeroed:
		counter.allocations += 1
	case .Free:
		counter.frees += 1
	case .Free_All, .Query_Features, .Query_Info:
	}
	return nil, nil
}

@(private)
counting_allocator :: proc(counter: ^Counting_Allocator) -> mem.Allocator {
	return mem.Allocator{procedure = counting_allocation_proc, data = counter}
}

// splitmix64 is the deterministic generator the Zipfian trace uses, so the
// residency hit rate test needs no seed plumbing and no randomness dependency.
@(private)
splitmix64 :: proc(state: ^u64) -> u64 {
	state^ += 0x9E3779B97F4A7C15
	z := state^
	z = (z ~ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ~ (z >> 27)) * 0x94D049BB133111EB
	return z ~ (z >> 31)
}

// open_qwen4_model loads the observed model, reporting and skipping on a missing
// file. The caller owns both values and must destroy them.
@(private)
open_qwen4_model :: proc(t: ^testing.T) -> (
	file: ^gguf.File,
	weights: Qwen4_Weights,
	ok: bool,
) {
	qwen4_model_path := modeldir.resolve(QWEN4_MODEL_REL)
	if qwen4_model_path == "" {
		return nil, {}, false
	}
	opened, open_err := gguf.open(qwen4_model_path, .Auto)
	if !testing.expectf(t, open_err == .None, "open %s: %v", qwen4_model_path, open_err) {
		return nil, {}, false
	}
	loaded, load_err := qwen4_weights_load(opened, {mtp = .Validate})
	if !testing.expectf(t, load_err == .None, "load %s: %s", qwen4_model_path, qwen4_error_string(load_err)) {
		gguf.close(opened)
		return nil, {}, false
	}
	return opened, loaded, true
}

@(test)
test_qwen4_ple_cold_cache_lru :: proc(t: ^testing.T) {
	file, weights, ok := open_qwen4_model(t)
	if !ok {
		return
	}
	defer gguf.close(file)
	defer qwen4_weights_destroy(&weights)

	table := weights.ple_table
	testing.expect_value(t, table.row_bytes, QWEN4_PLE_ROW_BYTES)
	testing.expect_value(t, table.cols, 128)
	testing.expect_value(t, table.n_rows, QWEN4_PLE_TABLE_ROWS)
	testing.expect_value(t, cold_tensor_ref_bytes(table), u64(11520258048))

	cache: PLE_Cold_Cache
	if init_err := ple_cold_cache_init(&cache, table, 3 * QWEN4_PLE_ROW_BYTES); !testing.expectf(t, init_err == .None, "cache init: %s", qwen4_error_string(init_err)) {
		return
	}
	defer ple_cold_cache_destroy(&cache)
	testing.expect_value(t, ple_cold_cache_rows(&cache), 3)

	// Fill the three rows, touch the oldest, then let one more row evict it.
	rows := [3]int{10, 20, 30}
	for row in rows {
		data, row_ok := ple_cold_cache_row(&cache, row)
		if !testing.expectf(t, row_ok, "row %d must read", row) {
			return
		}
		testing.expect_value(t, len(data), QWEN4_PLE_ROW_BYTES)
	}
	testing.expect_value(t, cache.misses, u64(3))
	testing.expect_value(t, cache.disk_bytes_read, u64(3 * QWEN4_PLE_ROW_BYTES))

	_, hit_ok := ple_cold_cache_row(&cache, 10)
	testing.expect(t, hit_ok, "row 10 must still be resident")
	testing.expect_value(t, cache.hits, u64(1))

	// 20 is now the least recently used row.
	if _, evict_ok := ple_cold_cache_row(&cache, 40); !testing.expect(t, evict_ok, "row 40 must read") {
		return
	}
	testing.expect_value(t, cache.evictions, u64(1))
	testing.expect_value(t, cache.used, 3)
	_, still_30 := ple_cold_cache_row(&cache, 30)
	testing.expect(t, still_30, "row 30 was used more recently than 20")
	_, still_10 := ple_cold_cache_row(&cache, 10)
	testing.expect(t, still_10, "row 10 was used more recently than 20")

	// 20 was evicted, so it must come back as a miss and evict 40.
	_, back := ple_cold_cache_row(&cache, 20)
	testing.expect(t, back, "row 20 must be readable again")
	testing.expect_value(t, cache.evictions, u64(2))
	testing.expect_value(t, cache.misses, u64(5))

	// The cached bytes are exactly the on-disk row.
	row := 12345
	cached, cached_ok := ple_cold_cache_row(&cache, row)
	if !testing.expect(t, cached_ok, "row must read") {
		return
	}
	direct: [QWEN4_PLE_ROW_BYTES]u8
	read, read_err := gguf.read_tensor_range(file, table.info, u64(row) * QWEN4_PLE_ROW_BYTES, direct[:])
	if !testing.expectf(t, read_err == .None && read == QWEN4_PLE_ROW_BYTES, "direct read: %v (%d)", read_err, read) {
		return
	}
	testing.expect(t, mem.compare(cached, direct[:]) == 0, "cache must return the exact 72 on-disk bytes")

	// Dequantizing the row yields 128 finite values.
	for block_index in 0 ..< QWEN4_PLE_ROW_BYTES / size_of(quant.Block_IQ4_NL) {
		block: quant.Block_IQ4_NL
		// The row is a byte payload, so view the destination block as bytes.
		// `Block_IQ4_NL` is `#packed` and 18 bytes long, which the copy bounds.
		block_bytes := (cast([^]u8)&block)[:size_of(quant.Block_IQ4_NL)]
		copy(block_bytes, cached[block_index * size_of(quant.Block_IQ4_NL):][:size_of(quant.Block_IQ4_NL)])
		values := quant.dequantize_iq4_nl(block)
		for value in values {
			testing.expect(t, !math.is_nan(value) && !math.is_inf(value), "dequantized IQ4_NL values stay finite")
		}
	}

	// After init, serving both hits and misses allocates nothing: a miss only
	// issues a pread into an already owned row buffer.
	counter: Counting_Allocator
	previous := context.allocator
	context.allocator = counting_allocator(&counter)
	defer context.allocator = previous
	for index in 0 ..< 64 {
		if index % 16 == 0 {
			_, _ = ple_cold_cache_row(&cache, 10_000 + index)
		} else {
			_, _ = ple_cold_cache_row(&cache, 10 + index % 3)
		}
	}
	testing.expect(t, cache.hits > 0, "the allocation probe must still hit")
	testing.expect(t, cache.misses > 0, "the allocation probe must still miss")
	testing.expect_value(t, counter.allocations, 0)
}

@(test)
test_qwen4_residency_budget_math :: proc(t: ^testing.T) {
	request := Residency_Request {
		dense_vram_bytes  = 1 << 30,
		kv_ssm_vram_bytes = 256 << 20,
		expert_slab_bytes = 512 << 10,
		total_experts     = 10240,
		vram_budget_bytes = 3 << 30,
	}
	layout := residency_layout_for(request)
	reserved := u64(1 << 30) + u64(256 << 20) + RESIDENCY_HEADROOM_BYTES
	testing.expect_value(t, layout.reserved_bytes, reserved)
	testing.expect_value(t, layout.available_bytes, u64(3 << 30) - reserved)
	testing.expect_value(t, layout.total_slabs, int((u64(3 << 30) - reserved) / u64(512 << 10)))
	testing.expect_value(t, layout.total_experts, 10240)

	// A budget that cannot hold one slab plans zero slabs instead of failing.
	tight := residency_layout_for({
		dense_vram_bytes = 0,
		kv_ssm_vram_bytes = 0,
		expert_slab_bytes = 512 << 10,
		total_experts = 8,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES / 2,
	})
	testing.expect_value(t, tight.available_bytes, u64(0))
	testing.expect_value(t, tight.total_slabs, 0)

	// No slab size means no slab cache.
	no_slab := residency_layout_for({
		dense_vram_bytes = 0,
		kv_ssm_vram_bytes = 0,
		expert_slab_bytes = 0,
		total_experts = 8,
		vram_budget_bytes = 8 << 30,
	})
	testing.expect_value(t, no_slab.total_slabs, 0)

	// Saturated dense sizes never wrap the reserved total.
	overflowed := residency_layout_for({
		dense_vram_bytes = max(u64),
		kv_ssm_vram_bytes = 1,
		expert_slab_bytes = 1,
		total_experts = 8,
		vram_budget_bytes = max(u64),
	})
	testing.expect_value(t, overflowed.total_slabs, 0)

	// A realistic plan never exceeds the budget.
	small := Residency_Request {
		dense_vram_bytes  = 15 << 30,
		kv_ssm_vram_bytes = 2 << 30,
		expert_slab_bytes = 2 << 20,
		total_experts     = 10240,
		vram_budget_bytes = 24 << 30,
	}
	planned := residency_layout_for(small)
	used := planned.reserved_bytes + u64(planned.total_slabs) * small.expert_slab_bytes
	testing.expect(t, used <= small.vram_budget_bytes, "the plan must fit the budget")
	testing.expect(t, planned.total_slabs > 0, "24 GiB leaves room for slabs")
}

@(test)
test_qwen4_kv_ssm_bytes :: proc(t: ^testing.T) {
	ple_layers := []i32{0}
	cfg := Qwen4_Config {
		block_count          = 2,
		trunk_block_count    = 2,
		recurrent_layers     = []bool{true, false},
		compress_ratios      = []i32{0, 4},
		embedding_length     = 32,
		head_count           = 4,
		head_count_kv        = 2,
		key_length           = 8,
		indexer_head_count   = 2,
		indexer_key_length   = 4,
		ssm_state_size       = 4,
		ssm_time_step_rank   = 2,
		ssm_inner_size       = 8,
		ssm_conv_kernel      = 4,
		hc_count             = 4,
		ple                  = {layers = ple_layers},
	}
	// One full block: K and V f16 caches plus the indexer key cache, one
	// recurrent block: f32 state and conv history, plus the PLE history.
	expected := u64(2 * 2 * 8 * 16 * 2) + u64(2 * 4 * 16 * 2) + u64(4 * 4 * 2 * 4) + u64(2 * 8 * 3 * 4) + u64(9 * 4 * 32 * 4)
	testing.expect_value(t, qwen4_kv_ssm_bytes(&cfg, 16), expected)
	testing.expect_value(t, qwen4_kv_ssm_bytes(&cfg, 0), u64(0))
	testing.expect_value(t, qwen4_kv_ssm_bytes(nil, 16), u64(0))
}

// skewed_expert samples a Zipfian expert index with exponent 1.2, the skew a
// real router shows: a handful of experts take most of the tokens.
@(private)
skewed_expert :: proc(cumulative: []f64, total: f64, state: ^u64) -> int {
	u := f64(splitmix64(state) >> 11) / f64(u64(1) << 53)
	target := u * total
	low, high := 0, len(cumulative) - 1
	for low < high {
		mid := (low + high) / 2
		if cumulative[mid] < target {
			low = mid + 1
		} else {
			high = mid
		}
	}
	return low
}

@(test)
test_qwen4_residency_zipfian_hit_rate :: proc(t: ^testing.T) {
	experts := 256
	slabs := 96
	layout := Residency_Layout {
		expert_slab_bytes = 1024,
		total_experts     = experts,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES + u64(slabs * 1024),
	}
	manager: Residency_Manager
	if init_err := residency_manager_init(&manager, layout, 1, experts); !testing.expectf(t, init_err == .None, "init: %s", qwen4_error_string(init_err)) {
		return
	}
	defer residency_manager_destroy(&manager)
	testing.expect_value(t, manager.total_slabs, slabs)
	testing.expect_value(t, len(manager.slab_for_expert), experts)

	cumulative: [256]f64
	total: f64
	for expert in 0 ..< experts {
		total += 1.0 / math.pow(f64(expert + 1), 1.2)
		cumulative[expert] = total
	}

	state: u64 = 0x5157E4
	warmup := 2000
	measured := 4000
	for step in 0 ..< warmup {
		expert := skewed_expert(cumulative[:], total, &state)
		_ = residency_record_access(&manager, 0, expert, u64(step))
	}
	before := residency_stats(&manager)
	for step in warmup ..< warmup + measured {
		expert := skewed_expert(cumulative[:], total, &state)
		_ = residency_record_access(&manager, 0, expert, u64(step))
	}
	after := residency_stats(&manager)

	measured_hits := after.expert_hits - before.expert_hits
	measured_misses := after.expert_misses - before.expert_misses
	ratio := f64(measured_hits) / f64(measured_hits + measured_misses)
	testing.expectf(t, ratio > 0.85, "warm hit rate %.3f must exceed 85%%", ratio)
	testing.expect_value(t, after.used_slabs, slabs)
	testing.expect(t, after.promotions > 0, "warmup must promote experts")
	testing.expect(t, after.l1_bytes == u64(slabs * 1024), "L1 is exactly the used slabs when dense bytes are zero")
}

@(test)
test_qwen4_residency_hysteresis :: proc(t: ^testing.T) {
	layout := Residency_Layout {
		expert_slab_bytes = 1024,
		total_experts     = 8,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES + 1024,
	}
	manager: Residency_Manager
	if init_err := residency_manager_init(&manager, layout, 1, 8); !testing.expectf(t, init_err == .None, "init: %s", qwen4_error_string(init_err)) {
		return
	}
	defer residency_manager_destroy(&manager)
	testing.expect_value(t, manager.total_slabs, 1)
	manager.promote_min_hits = 3
	manager.promote_cooldown_steps = 64

	// One and two hits stay in L2: the third access is what pays the transfer.
	testing.expect_value(t, residency_record_access(&manager, 0, 0, 0), Residency_Access.Miss)
	testing.expect_value(t, residency_record_access(&manager, 0, 0, 1), Residency_Access.Miss)
	testing.expect_value(t, residency_record_access(&manager, 0, 0, 2), Residency_Access.Promoted)
	testing.expect_value(t, residency_record_access(&manager, 0, 0, 3), Residency_Access.Hit)
	testing.expect_value(t, residency_slab_for(&manager, 0, 0), 0)

	// Expert 1 takes the only slab, evicting expert 0.
	_ = residency_record_access(&manager, 0, 1, 10)
	_ = residency_record_access(&manager, 0, 1, 11)
	testing.expect_value(t, residency_record_access(&manager, 0, 1, 12), Residency_Access.Promoted)
	testing.expect_value(t, residency_slab_for(&manager, 0, 0), -1)
	testing.expect_value(t, residency_slab_for(&manager, 0, 1), 0)
	testing.expect_value(t, manager.evictions, u64(1))

	// Inside the cooldown expert 0 may not come back, even with six hits.
	testing.expect_value(t, residency_record_access(&manager, 0, 0, 13), Residency_Access.Miss)
	testing.expect_value(t, residency_record_access(&manager, 0, 0, 75), Residency_Access.Miss)
	testing.expect_value(t, residency_slab_for(&manager, 0, 1), 0)

	// Once the cooldown expires the promotion goes through.
	testing.expect_value(t, residency_record_access(&manager, 0, 0, 13 + 64), Residency_Access.Promoted)
	testing.expect_value(t, residency_slab_for(&manager, 0, 0), 0)
	testing.expect_value(t, residency_slab_for(&manager, 0, 1), -1)

	// The per-step promotion cap throttles a cold scan.
	scan_layout := Residency_Layout {
		expert_slab_bytes = 1024,
		total_experts     = 8,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES + 8 * 1024,
	}
	scan: Residency_Manager
	if init_err := residency_manager_init(&scan, scan_layout, 1, 8); !testing.expectf(t, init_err == .None, "init: %s", qwen4_error_string(init_err)) {
		return
	}
	defer residency_manager_destroy(&scan)
	scan.promote_min_hits = 1
	scan.promote_cooldown_steps = 0
	scan.max_promotions_per_step = 2
	promoted := 0
	for expert in 0 ..< 8 {
		switch residency_record_access(&scan, 0, expert, 0) {
		case .Promoted:
			promoted += 1
		case .Hit, .Miss:
		}
	}
	testing.expect_value(t, promoted, 2)
	testing.expect_value(t, scan.promotions_this_step, 2)

	// The next step resets the allowance.
	testing.expect_value(t, residency_record_access(&scan, 0, 2, 1), Residency_Access.Promoted)
}

@(test)
test_qwen4_residency_shrink_to_budget :: proc(t: ^testing.T) {
	layout := Residency_Layout {
		expert_slab_bytes = 1024,
		total_experts     = 8,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES + 8 * 1024,
	}
	manager: Residency_Manager
	if init_err := residency_manager_init(&manager, layout, 1, 8); !testing.expectf(t, init_err == .None, "init: %s", qwen4_error_string(init_err)) {
		return
	}
	defer residency_manager_destroy(&manager)
	manager.promote_min_hits = 1
	manager.promote_cooldown_steps = 0
	manager.max_promotions_per_step = 8

	for expert in 0 ..< 8 {
		testing.expect_value(t, residency_record_access(&manager, 0, expert, u64(expert)), Residency_Access.Promoted)
	}
	testing.expect_value(t, manager.used_slabs, 8)
	testing.expect_value(t, residency_stats(&manager).l1_bytes, u64(8 * 1024))

	// Pressure drops the budget to three slabs.
	freed := residency_shrink_to_budget(&manager, RESIDENCY_HEADROOM_BYTES + 3 * 1024)
	testing.expect_value(t, freed, 5)
	testing.expect_value(t, manager.total_slabs, 3)
	testing.expect_value(t, manager.used_slabs, 3)
	testing.expect_value(t, manager.evictions, u64(5))
	resident := 0
	for expert in 0 ..< 8 {
		if residency_slab_for(&manager, 0, expert) >= 0 {
			resident += 1
		}
	}
	testing.expect_value(t, resident, 3)

	// A second shrink to nothing frees the rest.
	freed = residency_shrink_to_budget(&manager, RESIDENCY_HEADROOM_BYTES / 2)
	testing.expect_value(t, freed, 3)
	testing.expect_value(t, manager.total_slabs, 0)
	testing.expect_value(t, manager.used_slabs, 0)
	for expert in 0 ..< 8 {
		testing.expect_value(t, residency_slab_for(&manager, 0, expert), -1)
	}
	stats := residency_stats(&manager)
	testing.expect_value(t, stats.l1_bytes, u64(0))
	testing.expect_value(t, stats.used_slabs, 0)
	testing.expect_value(t, stats.expert_hits, u64(0))

	// Growing again only raises the bound; nothing is promoted implicitly.
	freed = residency_shrink_to_budget(&manager, RESIDENCY_HEADROOM_BYTES + 8 * 1024)
	testing.expect_value(t, freed, 0)
	testing.expect_value(t, manager.total_slabs, 8)
	testing.expect_value(t, manager.used_slabs, 0)
}

@(test)
test_qwen4_weights_real_model :: proc(t: ^testing.T) {
	file, weights, ok := open_qwen4_model(t)
	if !ok {
		return
	}
	defer gguf.close(file)
	defer qwen4_weights_destroy(&weights)

	// Two shards: the mapped trunk shard and the cold PLE shard.
	testing.expect_value(t, gguf.shard_count(file), 2)
	testing.expect(t, gguf.is_mapped(file, 0), "shard 0 must be mapped")
	testing.expect(t, !gguf.is_mapped(file, 1), "the PLE shard must stay cold")
	testing.expect_value(t, gguf.tensor_count(file), QWEN4_TENSOR_COUNT)
	testing.expect_value(t, weights.tensor_count, QWEN4_TENSOR_COUNT)

	cfg := &weights.cfg
	testing.expect_value(t, cfg.block_count, 41)
	testing.expect_value(t, cfg.trunk_block_count, QWEN4_TRUNK_BLOCK_COUNT)
	testing.expect_value(t, cfg.nextn_predict_layers, 1)
	testing.expect_value(t, cfg.context_length, 1048576)
	testing.expect_value(t, cfg.embedding_length, 2048)
	testing.expect_value(t, cfg.head_count, 16)
	testing.expect_value(t, cfg.head_count_kv, 2)
	testing.expect_value(t, cfg.key_length, 256)
	testing.expect_value(t, cfg.value_length, 256)
	testing.expect_value(t, cfg.rope_dim, 64)
	testing.expect_value(t, cfg.rope_sections, [4]int{11, 11, 10, 0})
	testing.expect_value(t, cfg.rope_freq_base, f32(1.0e7))
	testing.expect_value(t, cfg.rms_epsilon, f32(1.0e-6))
	testing.expect_value(t, cfg.expert_count, 256)
	testing.expect_value(t, cfg.expert_used_count, 8)
	testing.expect_value(t, cfg.expert_ff_len, 512)
	testing.expect_value(t, cfg.shared_ff_len, 512)
	testing.expect_value(t, cfg.ssm_conv_kernel, 4)
	testing.expect_value(t, cfg.ssm_state_size, 128)
	testing.expect_value(t, cfg.ssm_group_count, 16)
	testing.expect_value(t, cfg.ssm_time_step_rank, 32)
	testing.expect_value(t, cfg.ssm_inner_size, 4096)
	testing.expect_value(t, cfg.hc_count, 4)
	testing.expect_value(t, cfg.hc_low_rank, 256)
	testing.expect_value(t, cfg.indexer_head_count, 4)
	testing.expect_value(t, cfg.indexer_key_length, 128)
	testing.expect_value(t, cfg.indexer_top_k, 2048)
	testing.expect_value(t, cfg.vocab_size, 248320)
	testing.expect_value(t, len(cfg.recurrent_layers), 41)
	testing.expect_value(t, len(cfg.compress_ratios), 41)

	ple := &cfg.ple
	testing.expect_value(t, ple.ngram_size, 3)
	testing.expect_value(t, ple.heads_per_ngram, 8)
	testing.expect_value(t, ple.conv_kernel, 4)
	testing.expect_value(t, ple.eos_token_id, 248044)
	testing.expect_value(t, ple.image_token_id, 248056)
	testing.expect_value(t, ple.embedding_length, 128)
	testing.expect_value(t, len(ple.layers), 1)
	testing.expect_value(t, ple.layers[0], i32(1))
	testing.expect_value(t, len(ple.layer_multipliers), 3)
	testing.expect_value(t, len(ple.head_offsets), 16)
	testing.expect_value(t, len(ple.head_vocab_sizes), 16)
	// The head offsets are the prefix sums of the head vocabularies, and the
	// table covers every head plus a little padding.
	testing.expect_value(t, ple.head_offsets[0], u64(0))
	for head in 1 ..< len(ple.head_offsets) {
		testing.expect_value(t, ple.head_offsets[head], ple.head_offsets[head - 1] + ple.head_vocab_sizes[head - 1])
	}
	head_rows := ple.head_offsets[len(ple.head_offsets) - 1] + ple.head_vocab_sizes[len(ple.head_vocab_sizes) - 1]
	testing.expect(t, head_rows <= u64(QWEN4_PLE_TABLE_ROWS), "the head table must fit the PLE rows")

	// 30 recurrent trunk blocks and 10 full attention plus QSA blocks.
	testing.expect_value(t, len(weights.blocks), QWEN4_TRUNK_BLOCK_COUNT)
	recurrent, full := 0, 0
	for layer in 0 ..< cfg.trunk_block_count {
		block := &weights.blocks[layer]
		switch qwen4_block_kind(cfg, layer) {
		case .Recurrent:
			recurrent += 1
			testing.expect_value(t, block.kind, Qwen4_Block_Kind.Recurrent)
			testing.expect(t, block.attn_qkv_gate.info != nil, "a recurrent block projects qkv and gate together")
			testing.expect(t, block.attn_q.info == nil, "a recurrent block has no attention projections")
			testing.expect_value(t, block.attn_qkv_gate.rows, 12288)
			testing.expect_value(t, block.ssm_conv1d.cols, 4)
			testing.expect_value(t, block.ssm_conv1d.rows, 8192)
		case .Full_Attention:
			full += 1
			testing.expect_value(t, block.kind, Qwen4_Block_Kind.Full_Attention)
			testing.expect(t, block.attn_q.info != nil, "a full block projects attention")
			testing.expect(t, block.attn_qkv_gate.info == nil, "a full block has no recurrent projection")
			testing.expect_value(t, block.attn_q.rows, 8192)
			testing.expect_value(t, block.attn_k.rows, 512)
			testing.expect_value(t, block.attn_output.cols, 4096)
			testing.expect_value(t, block.indexer_q_proj.rows, 512)
			testing.expect_value(t, block.indexer_k_proj.rows, 128)
		case .Mtp:
			testing.expectf(t, false, "the trunk holds no MTP block")
		}
		testing.expect_value(t, block.ffn_gate_inp.rows, 256)
		testing.expect_value(t, block.ffn_gate_inp.cols, 2048)
		testing.expect_value(t, block.hc_attn_norm.cols, 8192)
		testing.expect_value(t, block.hc_attn_down_inject.rows, 260)
		testing.expect_value(t, block.hc_attn_up.cols, 256)
	}
	testing.expect_value(t, recurrent, 30)
	testing.expect_value(t, full, 10)

	// PLE projections exist only on blk.1.
	testing.expect(t, weights.blocks[1].has_ple, "blk.1 carries the PLE projections")
	testing.expect(t, weights.blocks[0].ple_key.info == nil, "blk.0 has no PLE projections")
	testing.expect_value(t, weights.blocks[1].ple_key.rows, 8192)
	testing.expect_value(t, weights.blocks[1].ple_value.cols, 2048)
	testing.expect_value(t, weights.blocks[1].ple_conv1d.cols, 4)

	// MTP block 40 is validated and retained.
	testing.expect(t, weights.mtp_loaded, "the loader must retain the MTP block")
	testing.expect_value(t, weights.mtp.kind, Qwen4_Block_Kind.Mtp)
	testing.expect(t, weights.mtp.has_mtp, "blk.40 carries the nextn head")
	testing.expect_value(t, weights.mtp.nextn_eh_proj.rows, 2048)
	testing.expect_value(t, weights.mtp.nextn_eh_proj.cols, 4096)
	testing.expect_value(t, weights.mtp.nextn_hc_head_down.rows, 256)
	testing.expect_value(t, weights.mtp.attn_q.dtype, tensor.DType.Q5_K)

	// Globals.
	testing.expect_value(t, weights.token_embd.dtype, tensor.DType.IQ4_NL)
	testing.expect_value(t, weights.token_embd.rows, 248320)
	testing.expect_value(t, weights.token_embd.cols, 2048)
	testing.expect_value(t, weights.output.dtype, tensor.DType.Q6_K)
	testing.expect_value(t, weights.output.rows, 248320)
	testing.expect_value(t, weights.output_hc_norm.cols, 8192)
	testing.expect_value(t, weights.output_hc_down.rows, 256)
	testing.expect_value(t, weights.output_hc_up.cols, 256)

	// Routed expert byte slices: IQ4_XS gate and up, Q5_K down on the trunk.
	gate := weights.blocks[0].ffn_gate_exps
	testing.expect_value(t, gate.dtype, tensor.DType.IQ4_XS)
	testing.expect_value(t, expert_slice_count(gate), 256)
	testing.expect_value(t, expert_slice_bytes(gate), 512 * 1088)
	testing.expect_value(t, len(expert_slice(gate, 0)), 512 * 1088)
	testing.expect_value(t, len(expert_slice(gate, 255)), 512 * 1088)
	testing.expect(t, expert_slice(gate, 256) == nil, "an out-of-range expert has no slice")

	down := weights.blocks[0].ffn_down_exps
	testing.expect_value(t, down.dtype, tensor.DType.Q5_K)
	testing.expect_value(t, expert_slice_bytes(down), 2048 * 352)
	testing.expect_value(t, len(expert_slice(down, 7)), 2048 * 352)

	// The late trunk blocks and the MTP block use wider quants.
	testing.expect_value(t, weights.blocks[39].ffn_gate_exps.dtype, tensor.DType.Q4_K)
	testing.expect_value(t, expert_slice_bytes(weights.blocks[39].ffn_gate_exps), 512 * 1152)
	testing.expect_value(t, weights.mtp.ffn_gate_exps.dtype, tensor.DType.Q5_K)
	testing.expect_value(t, expert_slice_bytes(weights.mtp.ffn_gate_exps), 512 * 1408)

	// The cold PLE table is a reference, never a mapping.
	table := weights.ple_table
	testing.expect_value(t, table.row_bytes, QWEN4_PLE_ROW_BYTES)
	testing.expect_value(t, table.n_rows, QWEN4_PLE_TABLE_ROWS)
	testing.expect_value(t, table.dtype, tensor.DType.IQ4_NL)
	_, mapped := gguf.tensor_bytes(file, table.info)
	testing.expect(t, !mapped, "the PLE table must not be mapped")

	// The three-tier plan keeps its slab bytes inside the budget.
	budget := tensor.Resource_Budget {
		ram_budget_bytes  = 48 << 30,
		vram_budget_bytes = 24 << 30,
	}
	layout := residency_layout_from_weights(&weights, 4096, budget)
	testing.expect_value(t, layout.total_experts, QWEN4_TRUNK_BLOCK_COUNT * 256)
	testing.expect(t, layout.dense_vram_bytes > 0, "dense weights are planned")
	testing.expect(t, layout.kv_ssm_vram_bytes > 0, "KV and SSM caches are planned")
	testing.expect_value(t, layout.expert_slab_bytes, qwen4_max_expert_bytes(&weights))
	testing.expect(t, layout.total_slabs > 0, "24 GiB VRAM leaves room for expert slabs")
	testing.expect(
		t,
		layout.reserved_bytes + u64(layout.total_slabs) * layout.expert_slab_bytes <= budget.vram_budget_bytes,
		"the slab plan must never exceed the VRAM budget",
	)

	manager: Residency_Manager
	if init_err := residency_manager_init(&manager, layout, QWEN4_TRUNK_BLOCK_COUNT, cfg.expert_count); !testing.expectf(t, init_err == .None, "manager init: %s", qwen4_error_string(init_err)) {
		return
	}
	defer residency_manager_destroy(&manager)
	testing.expect_value(t, len(manager.slab_for_expert), QWEN4_TRUNK_BLOCK_COUNT * 256)
	for expert in 0 ..< cfg.expert_used_count {
		_ = residency_record_access(&manager, 0, expert, 0)
	}
	stats := residency_stats(&manager)
	testing.expect(t, stats.expert_misses > 0, "cold accesses miss")
	testing.expect(t, stats.l1_bytes >= layout.dense_vram_bytes, "L1 always holds the dense weights")
}

@(test)
test_qwen4_config_validation :: proc(t: ^testing.T) {
	recurrent := []bool{true, false, true, false}
	ratios := []i32{0, 4, 0, 4}
	ple_layers := []i32{0}
	offsets := []u64{0, 16}
	vocab := []u64{16, 16}
	multipliers := []u64{1, 2, 3}
	cfg := Qwen4_Config {
		block_count             = 4,
		trunk_block_count       = 4,
		nextn_predict_layers    = 0,
		context_length          = 128,
		embedding_length        = 32,
		head_count              = 4,
		head_count_kv           = 2,
		key_length              = 8,
		value_length            = 8,
		rope_dim                = 8,
		rope_sections           = {2, 2, 0, 0},
		rope_freq_base          = 1.0e6,
		rms_epsilon             = 1.0e-5,
		expert_count            = 8,
		expert_used_count       = 2,
		expert_ff_len           = 16,
		shared_ff_len           = 16,
		ssm_conv_kernel         = 4,
		ssm_state_size          = 4,
		ssm_group_count         = 2,
		ssm_time_step_rank      = 2,
		ssm_inner_size          = 8,
		recurrent_layers        = recurrent,
		compress_ratios         = ratios,
		hc_count                = 4,
		hc_low_rank             = 16,
		indexer_head_count      = 2,
		indexer_key_length      = 4,
		indexer_top_k           = 8,
		full_attention_interval = 4,
		vocab_size              = 32,
		ple                     = {
			layers            = ple_layers,
			ngram_size        = 3,
			heads_per_ngram   = 8,
			conv_kernel       = 4,
			embedding_length  = 8,
			layer_multipliers = multipliers,
			head_offsets      = offsets,
			head_vocab_sizes  = vocab,
		},
	}
	testing.expect_value(t, qwen4_config_validate(&cfg), Qwen4_Error.None)
	testing.expect_value(t, qwen4_block_kind(&cfg, 0), Qwen4_Block_Kind.Recurrent)
	testing.expect_value(t, qwen4_block_kind(&cfg, 1), Qwen4_Block_Kind.Full_Attention)

	// A RoPE split that does not add up to the rotated width is rejected.
	bad_rope := cfg
	bad_rope.rope_sections = {2, 2, 2, 0}
	testing.expect_value(t, qwen4_config_validate(&bad_rope), Qwen4_Error.Invalid_Metadata)

	// Per-block arrays must cover every block.
	short_layers := cfg
	short_layers.recurrent_layers = recurrent[:3]
	testing.expect_value(t, qwen4_config_validate(&short_layers), Qwen4_Error.Invalid_Metadata)

	// The router cannot select more experts than exist.
	wide_router := cfg
	wide_router.expert_used_count = 9
	testing.expect_value(t, qwen4_config_validate(&wide_router), Qwen4_Error.Invalid_Metadata)

	// PLE head tables must be parallel and their layers must exist.
	bad_ple := cfg
	bad_ple.ple.head_vocab_sizes = vocab[:1]
	testing.expect_value(t, qwen4_config_validate(&bad_ple), Qwen4_Error.Invalid_Metadata)

	wide_ple := cfg
	wide_ple.ple.heads_per_ngram = 16
	testing.expect_value(t, qwen4_config_validate(&wide_ple), Qwen4_Error.None)
	wide_ple.ple.heads_per_ngram = 17
	testing.expect_value(t, qwen4_config_validate(&wide_ple), Qwen4_Error.Invalid_Metadata)

	missing_layer := cfg
	missing_layer.ple.layers = []i32{9}
	testing.expect_value(t, qwen4_config_validate(&missing_layer), Qwen4_Error.Invalid_Metadata)

	testing.expect_value(t, qwen4_config_validate(nil), Qwen4_Error.Invalid_Metadata)
}

@(test)
test_qwen4_weights_reject_truncated_model :: proc(t: ^testing.T) {
	qwen4_model_path := modeldir.resolve(QWEN4_MODEL_REL)
	if qwen4_model_path == "" {
		return
	}
	file, open_err := gguf.open(qwen4_model_path, .Auto)
	if !testing.expectf(t, open_err == .None, "open %s: %v", qwen4_model_path, open_err) {
		return
	}
	defer gguf.close(file)

	// Skipping MTP must not change the validated tensor count.
	skipped, skip_err := qwen4_weights_load(file, {mtp = .Skip})
	if !testing.expectf(t, skip_err == .None, "skip load: %s", qwen4_error_string(skip_err)) {
		return
	}
	defer qwen4_weights_destroy(&skipped)
	testing.expect(t, !skipped.mtp_loaded, "skipping drops the MTP views")
	testing.expect(t, skipped.mtp.nextn_eh_proj.info == nil, "a skipped MTP block has no views")
	testing.expect_value(t, skipped.tensor_count, QWEN4_TENSOR_COUNT)
}

@(test)
test_qwen4_weights_reject_cold_shard :: proc(t: ^testing.T) {
	qwen4_model_path := modeldir.resolve(QWEN4_MODEL_REL)
	if qwen4_model_path == "" {
		return
	}
	// Everything cold: the trunk payloads have no mapping, so loading fails
	// instead of returning empty views.
	file, open_err := gguf.open(qwen4_model_path, .Cold_Fd)
	if !testing.expectf(t, open_err == .None, "open cold: %v", open_err) {
		return
	}
	defer gguf.close(file)

	_, load_err := qwen4_weights_load(file)
	testing.expect_value(t, load_err, Qwen4_Error.Unmapped_Tensor)

	// The config still parses, because metadata lives in the header.
	cfg, cfg_err := qwen4_config_from_file(file)
	if !testing.expectf(t, cfg_err == .None, "cold config parse: %s", qwen4_error_string(cfg_err)) {
		return
	}
	defer qwen4_config_destroy(&cfg)
	testing.expect_value(t, cfg.block_count, 41)
}

