package model

import "core:mem"
import "core:testing"

// batch_routes_make_routing builds deterministic token-major routing for
// `token_count` tokens: expert ids follow a fixed mixing formula (or a single
// skewed expert when `skew_expert` is non-negative) and weights are a fixed
// repeating pattern. Both slices are caller-owned.
@(private)
batch_routes_make_routing :: proc(
	token_count: int,
	top_k: int,
	n_experts: int,
	skew_expert := -1,
) -> ([]i32, []f32) {
	ids := make([]i32, token_count * top_k)
	weights := make([]f32, token_count * top_k)
	for token in 0 ..< token_count {
		for slot in 0 ..< top_k {
			index := token * top_k + slot
			if skew_expert >= 0 {
				ids[index] = i32(skew_expert)
			} else {
				ids[index] = i32((token * 37 + slot * 91 + token * slot * 7 + 13) % n_experts)
			}
			weights[index] = f32(index % 13 + 1) * 0.25
		}
	}
	return ids, weights
}

// batch_routes_check_invariant verifies the exact bucketing contract of a
// built workspace against the routing inputs that produced it: every
// `(token, slot)` appears in exactly one bucket, buckets are ascending expert
// runs with matching CSR offsets and counts, entries are stable in token
// order, and every stored weight matches the router input.
@(private)
batch_routes_check_invariant :: proc(
	t: ^testing.T,
	br: ^Qwen4_Batch_Routes,
	token_count: int,
	expert_ids: []i32,
	expert_weights: []f32,
) -> bool {
	total := token_count * br.top_k
	if !testing.expect_value(t, len(br.entries), total) {
		return false
	}
	if !testing.expect_value(t, len(br.bucket_offsets), len(br.active_experts) + 1) {
		return false
	}
	if !testing.expect_value(t, br.bucket_offsets[0], i32(0)) {
		return false
	}
	if !testing.expect_value(t, br.bucket_offsets[len(br.active_experts)], i32(total)) {
		return false
	}
	seen := make([]bool, total)
	defer delete(seen)
	for expert_index, bucket_index in br.active_experts {
		if bucket_index > 0 {
			previous := br.active_experts[bucket_index - 1]
			if !testing.expectf(t, expert_index > previous, "active experts not ascending at bucket %d", bucket_index) {
				return false
			}
		}
		count := br.bucket_offsets[bucket_index + 1] - br.bucket_offsets[bucket_index]
		if !testing.expectf(t, count > 0, "active expert %d has an empty bucket", expert_index) {
			return false
		}
		if !testing.expect_value(t, br.counts[expert_index], count) {
			return false
		}
		previous_token: i32 = -1
		previous_slot: i32 = -1
		for entry_index in int(br.bucket_offsets[bucket_index]) ..< int(br.bucket_offsets[bucket_index + 1]) {
			entry := br.entries[entry_index]
			token := int(entry.token_idx)
			slot := int(entry.slot)
			if !testing.expectf(t, token >= 0 && token < token_count, "entry token %d out of range", token) {
				return false
			}
			if !testing.expectf(t, slot >= 0 && slot < br.top_k, "entry slot %d out of range", slot) {
				return false
			}
			assignment := token * br.top_k + slot
			if !testing.expect_value(t, expert_ids[assignment], expert_index) {
				return false
			}
			if !testing.expect_value(t, entry.weight, expert_weights[assignment]) {
				return false
			}
			if !testing.expectf(t, !seen[assignment], "assignment (%d, %d) appears twice", token, slot) {
				return false
			}
			seen[assignment] = true
			if entry.token_idx < previous_token {
				return testing.expectf(t, false, "bucket %d is not in stable token order at entry %d", bucket_index, entry_index)
			}
			if entry.token_idx == previous_token && entry.slot <= previous_slot {
				return testing.expectf(t, false, "bucket %d slot order broken at entry %d", bucket_index, entry_index)
			}
			previous_token = entry.token_idx
			previous_slot = entry.slot
		}
	}
	for seen_value, index in seen {
		if !testing.expectf(t, seen_value, "assignment %d is missing from every bucket", index) {
			return false
		}
	}
	return true
}

// batch_routes_expert_value is the deterministic expert output used by the
// scatter tests: one signed pattern per `(token, slot, dim)` triple.
@(private)
batch_routes_expert_value :: proc(token: int, slot: int, d: int) -> f32 {
	raw := (token * 31 + slot * 17 + d * 13 + token * slot * 3) % 23
	return f32(raw - 11) / 7
}

@(test)
test_qwen4_batch_routes_stable_bucketing :: proc(t: ^testing.T) {
	br: Qwen4_Batch_Routes
	if !testing.expect(t, qwen4_batch_routes_init(&br, 8, 4, 2), "init failed") {
		return
	}
	defer qwen4_batch_routes_destroy(&br)

	ids := []i32{2, 0, 1, 2, 0, 2}
	weights := []f32{10, 11, 12, 13, 14, 15}
	if !testing.expect(t, qwen4_batch_routes_build(&br, 3, ids, weights), "build failed") {
		return
	}

	want_active := [3]i32{0, 1, 2}
	for expert, index in want_active {
		testing.expect_value(t, br.active_experts[index], expert)
	}
	want_offsets := [4]i32{0, 2, 3, 6}
	for offset, index in want_offsets {
		testing.expect_value(t, br.bucket_offsets[index], offset)
	}
	want_tokens := [6]i32{0, 2, 1, 0, 1, 2}
	want_slots := [6]i32{1, 0, 0, 0, 1, 1}
	want_weights := [6]f32{11, 14, 12, 10, 13, 15}
	for token, index in want_tokens {
		entry := br.entries[index]
		testing.expect_value(t, entry.token_idx, token)
		testing.expect_value(t, entry.slot, want_slots[index])
		testing.expect_value(t, entry.weight, want_weights[index])
	}
	testing.expect_value(t, br.token_count, 3)
}

@(test)
test_qwen4_batch_routes_invariant_many_shapes :: proc(t: ^testing.T) {
	br: Qwen4_Batch_Routes
	if !testing.expect(t, qwen4_batch_routes_init(&br, QWEN4_BATCH_ROUTES_DEFAULT_MAX_TOKENS, QWEN4_BATCH_ROUTES_DEFAULT_EXPERTS, QWEN4_BATCH_ROUTES_DEFAULT_TOP_K), "init failed") {
		return
	}
	defer qwen4_batch_routes_destroy(&br)

	token_counts := [7]int{1, 2, 3, 4, 5, 128, 512}
	failed := false
	for token_count in token_counts {
		ids, weights := batch_routes_make_routing(token_count, br.top_k, br.n_experts)
		if !testing.expectf(t, qwen4_batch_routes_build(&br, token_count, ids, weights), "build failed for T=%d", token_count) {
			failed = true
		} else if !batch_routes_check_invariant(t, &br, token_count, ids, weights) {
			failed = true
		}
		delete(ids)
		delete(weights)
	}
	testing.expect(t, !failed, "bucketing invariant broke for some batch shape")
}

@(test)
test_qwen4_batch_routes_skewed_single_expert :: proc(t: ^testing.T) {
	br: Qwen4_Batch_Routes
	if !testing.expect(t, qwen4_batch_routes_init(&br, 128, QWEN4_BATCH_ROUTES_DEFAULT_EXPERTS, QWEN4_BATCH_ROUTES_DEFAULT_TOP_K), "init failed") {
		return
	}
	defer qwen4_batch_routes_destroy(&br)

	ids, weights := batch_routes_make_routing(128, br.top_k, br.n_experts, 42)
	defer delete(ids)
	defer delete(weights)
	if !testing.expect(t, qwen4_batch_routes_build(&br, 128, ids, weights), "build failed") {
		return
	}
	if !testing.expect_value(t, len(br.active_experts), 1) {
		return
	}
	testing.expect_value(t, br.active_experts[0], i32(42))
	testing.expect_value(t, br.bucket_offsets[0], i32(0))
	testing.expect_value(t, br.bucket_offsets[1], i32(128 * 8))
	for entry, index in br.entries {
		if entry.token_idx != i32(index / 8) || entry.slot != i32(index % 8) {
			testing.expectf(t, false, "skewed entry %d is (%d, %d), want stable token order", index, entry.token_idx, entry.slot)
			break
		}
	}
}

@(test)
test_qwen4_batch_routes_rejects_invalid_and_rebuilds :: proc(t: ^testing.T) {
	zero: Qwen4_Batch_Routes
	qwen4_batch_routes_destroy(&zero)
	qwen4_batch_routes_destroy(&zero)
	testing.expect(t, !qwen4_batch_routes_init(nil, 4, 4, 2), "nil workspace must be rejected")
	testing.expect(t, !qwen4_batch_routes_init(&zero, 0, 4, 2), "zero tokens must be rejected")
	testing.expect(t, !qwen4_batch_routes_init(&zero, 4, 0, 2), "zero experts must be rejected")
	testing.expect(t, !qwen4_batch_routes_init(&zero, 4, 4, 0), "zero top-k must be rejected")

	br: Qwen4_Batch_Routes
	if !testing.expect(t, qwen4_batch_routes_init(&br, 4, 4, 2), "init failed") {
		return
	}
	defer qwen4_batch_routes_destroy(&br)

	big_ids := make([]i32, 10)
	big_weights := make([]f32, 10)
	defer delete(big_ids)
	defer delete(big_weights)
	testing.expect(t, !qwen4_batch_routes_build(&br, 5, big_ids, big_weights), "token_count over capacity must fail")
	testing.expect_value(t, len(br.entries), 0)

	short_ids := []i32{0, 1, 2}
	short_weights := []f32{1, 2, 3}
	testing.expect(t, !qwen4_batch_routes_build(&br, 2, short_ids, short_weights), "wrong input length must fail")

	edge_ids := []i32{0, 4, 1, 2}
	edge_weights := []f32{1, 2, 3, 4}
	testing.expect(t, !qwen4_batch_routes_build(&br, 2, edge_ids, edge_weights), "expert id at the bound must fail")
	testing.expect_value(t, len(br.active_experts), 0)
	edge_ids[1] = -1
	testing.expect(t, !qwen4_batch_routes_build(&br, 2, edge_ids, edge_weights), "negative expert id must fail")

	// An empty batch is valid and buckets nothing.
	testing.expect(t, qwen4_batch_routes_build(&br, 0, nil, nil), "empty build must succeed")
	testing.expect_value(t, len(br.active_experts), 0)
	testing.expect_value(t, len(br.bucket_offsets), 1)
	testing.expect_value(t, br.bucket_offsets[0], i32(0))
	testing.expect_value(t, len(br.entries), 0)

	// A rebuild fully replaces the previous routing.
	first_ids := []i32{3, 3, 3, 3}
	first_weights := []f32{1, 1, 1, 1}
	testing.expect(t, qwen4_batch_routes_build(&br, 2, first_ids, first_weights), "first build failed")
	testing.expect_value(t, len(br.active_experts), 1)
	second_ids := []i32{0, 1, 2, 3}
	testing.expect(t, qwen4_batch_routes_build(&br, 2, second_ids, first_weights), "second build failed")
	batch_routes_check_invariant(t, &br, 2, second_ids, first_weights)
}

@(test)
test_qwen4_batch_routes_residency_partition :: proc(t: ^testing.T) {
	br: Qwen4_Batch_Routes
	if !testing.expect(t, qwen4_batch_routes_init(&br, 8, QWEN4_BATCH_ROUTES_DEFAULT_EXPERTS, QWEN4_BATCH_ROUTES_DEFAULT_TOP_K), "init failed") {
		return
	}
	defer qwen4_batch_routes_destroy(&br)

	ids := make([]i32, 32)
	weights := make([]f32, 32)
	defer delete(ids)
	defer delete(weights)
	for &id, index in ids {
		id = 17
		weights[index] = 1
	}
	ids[0] = 3
	ids[8] = 17
	ids[16] = 42
	ids[24] = 200
	if !testing.expect(t, qwen4_batch_routes_build(&br, 4, ids, weights), "build failed") {
		return
	}
	if !testing.expect_value(t, len(br.active_experts), 4) {
		return
	}

	layout := residency_layout_for({
		dense_vram_bytes  = 0,
		kv_ssm_vram_bytes = 0,
		expert_slab_bytes = 1024,
		total_experts     = br.n_experts,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES + 16 * 1024,
	})
	manager: Residency_Manager
	manager_err := residency_manager_init(&manager, layout, 1, br.n_experts)
	if !testing.expectf(t, manager_err == .None, "manager init: %v", manager_err) {
		return
	}
	defer residency_manager_destroy(&manager)
	promoted := [2]i32{17, 42}
	for expert in promoted {
		for step in 1 ..= 3 {
			residency_record_access(&manager, 0, int(expert), u64(step))
		}
	}
	testing.expect_value(t, residency_slab_for(&manager, 0, 17) >= 0, true)
	testing.expect_value(t, residency_slab_for(&manager, 0, 42) >= 0, true)
	testing.expect_value(t, residency_slab_for(&manager, 0, 3), -1)

	if !testing.expect(t, qwen4_batch_routes_split_by_residency(&br, &manager, 0), "residency split failed") {
		return
	}
	testing.expect_value(t, len(br.gpu_buckets), 2)
	testing.expect_value(t, len(br.cpu_buckets), 2)
	if len(br.gpu_buckets) == 2 {
		testing.expect_value(t, br.gpu_buckets[0].expert_id, i32(17))
		testing.expect_value(t, br.gpu_buckets[1].expert_id, i32(42))
		testing.expect_value(t, br.gpu_buckets[0].slab_index, i32(residency_slab_for(&manager, 0, 17)))
		testing.expect_value(t, br.gpu_buckets[1].slab_index, i32(residency_slab_for(&manager, 0, 42)))
		testing.expect_value(t, br.gpu_buckets[0].bucket_index, i32(1))
		testing.expect_value(t, br.gpu_buckets[1].bucket_index, i32(2))
		for bucket in br.gpu_buckets {
			b := int(bucket.bucket_index)
			testing.expect_value(t, bucket.offset, br.bucket_offsets[b])
			testing.expect_value(t, bucket.count, br.bucket_offsets[b + 1] - br.bucket_offsets[b])
		}
	}
	if len(br.cpu_buckets) == 2 {
		testing.expect_value(t, br.cpu_buckets[0].expert_id, i32(3))
		testing.expect_value(t, br.cpu_buckets[1].expert_id, i32(200))
		testing.expect_value(t, br.cpu_buckets[0].slab_index, i32(-1))
		testing.expect_value(t, br.cpu_buckets[1].slab_index, i32(-1))
	}
	testing.expect(t, !qwen4_batch_routes_split_by_residency(&br, &manager, 1), "out-of-range layer must fail")

	// All-VRAM and all-RAM slab tables through the slice split.
	slabs := make([]i32, br.n_experts)
	defer delete(slabs)
	for &slab, index in slabs {
		slab = i32(index)
	}
	testing.expect(t, qwen4_batch_routes_split_by_slabs(&br, slabs), "all-VRAM split failed")
	testing.expect_value(t, len(br.gpu_buckets), len(br.active_experts))
	testing.expect_value(t, len(br.cpu_buckets), 0)
	for bucket in br.gpu_buckets {
		testing.expect_value(t, bucket.slab_index, bucket.expert_id)
	}
	for &slab in slabs {
		slab = -1
	}
	testing.expect(t, qwen4_batch_routes_split_by_slabs(&br, slabs), "all-RAM split failed")
	testing.expect_value(t, len(br.gpu_buckets), 0)
	testing.expect_value(t, len(br.cpu_buckets), len(br.active_experts))

	// A nil manager sends every bucket to the CPU tier.
	testing.expect(t, qwen4_batch_routes_split_by_residency(&br, nil, 0), "nil-manager split failed")
	testing.expect_value(t, len(br.gpu_buckets), 0)
	testing.expect_value(t, len(br.cpu_buckets), len(br.active_experts))

	testing.expect(t, !qwen4_batch_routes_split_by_slabs(&br, slabs[:10]), "short slab table must fail")
	testing.expect_value(t, len(br.gpu_buckets), 0)
}

@(test)
test_qwen4_batch_routes_scatter_combine_matches_naive :: proc(t: ^testing.T) {
	// Hand-checked grouped entries: expert_outs rows are entry-major.
	entries := []Qwen4_Route_Entry {
		{token_idx = 0, slot = 0, weight = 0.5},
		{token_idx = 1, slot = 0, weight = 2},
		{token_idx = 0, slot = 1, weight = -1},
	}
	outs := []f32{2, 4, 10, 20, 3, 5}
	dst := []f32{999, 999, 999, 999}
	qwen4_batch_routes_scatter_combine(dst, 2, 2, entries, outs)
	want := [4]f32{-2, -3, 20, 40}
	for value, index in want {
		testing.expect_value(t, dst[index], value)
	}
	// Undersized outputs are a no-op, never a panic.
	small := []f32{7, 7}
	qwen4_batch_routes_scatter_combine(small, 2, 2, entries, outs)
	testing.expect_value(t, small[0], f32(7))

	br: Qwen4_Batch_Routes
	if !testing.expect(t, qwen4_batch_routes_init(&br, QWEN4_BATCH_ROUTES_DEFAULT_MAX_TOKENS, QWEN4_BATCH_ROUTES_DEFAULT_EXPERTS, QWEN4_BATCH_ROUTES_DEFAULT_TOP_K), "init failed") {
		return
	}
	defer qwen4_batch_routes_destroy(&br)

	token_counts := [3]int{5, 128, 512}
	failed := false
	for token_count in token_counts {
		dim := 13
		ids, weights := batch_routes_make_routing(token_count, br.top_k, br.n_experts)
		if !testing.expect(t, qwen4_batch_routes_build(&br, token_count, ids, weights), "build failed") {
			failed = true
			delete(ids)
			delete(weights)
			continue
		}
		grouped := make([]f32, len(br.entries) * dim)
		for entry, index in br.entries {
			for d in 0 ..< dim {
				grouped[index * dim + d] = batch_routes_expert_value(int(entry.token_idx), int(entry.slot), d)
			}
		}
		reference := make([]f32, token_count * dim)
		for token in 0 ..< token_count {
			for slot in 0 ..< br.top_k {
				weight := weights[token * br.top_k + slot]
				for d in 0 ..< dim {
					reference[token * dim + d] += weight * batch_routes_expert_value(token, slot, d)
				}
			}
		}
		got := make([]f32, token_count * dim)
		for &value in got {
			value = 999
		}
		qwen4_batch_routes_scatter_combine(got, token_count, dim, br.entries, grouped)
		max_err: f32 = 0
		for value, index in got {
			diff := value - reference[index]
			if diff < 0 {
				diff = -diff
			}
			if diff > max_err {
				max_err = diff
			}
		}
		if !testing.expectf(t, max_err <= 1e-6, "scatter max_abs_err %v exceeds 1e-6 at T=%d", max_err, token_count) {
			failed = true
		}
		delete(ids)
		delete(weights)
		delete(grouped)
		delete(reference)
		delete(got)
		qwen4_batch_routes_scatter_combine(nil, 0, dim, nil, nil)
	}
	testing.expect(t, !failed, "scatter-combine diverged from the naive reference")
}

@(test)
test_qwen4_batch_routes_zero_allocations :: proc(t: ^testing.T) {
	br: Qwen4_Batch_Routes
	if !testing.expect(t, qwen4_batch_routes_init(&br, QWEN4_BATCH_ROUTES_DEFAULT_MAX_TOKENS, QWEN4_BATCH_ROUTES_DEFAULT_EXPERTS, QWEN4_BATCH_ROUTES_DEFAULT_TOP_K), "init failed") {
		return
	}

	ids128, weights128 := batch_routes_make_routing(128, br.top_k, br.n_experts)
	ids64, weights64 := batch_routes_make_routing(64, br.top_k, br.n_experts)
	testing.expect(t, qwen4_batch_routes_build(&br, 128, ids128, weights128), "warm-up build failed")
	dim := 8
	grouped := make([]f32, 64 * br.top_k * dim)
	dst := make([]f32, 64 * dim)
	slabs := make([]i32, br.n_experts)
	for &slab in slabs {
		slab = -1
	}
	layout := residency_layout_for({
		dense_vram_bytes  = 0,
		kv_ssm_vram_bytes = 0,
		expert_slab_bytes = 1024,
		total_experts     = br.n_experts,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES + 4 * 1024,
	})
	manager: Residency_Manager
	testing.expect(t, residency_manager_init(&manager, layout, 1, br.n_experts) == .None, "manager init failed")

	tracker: mem.Tracking_Allocator
	mem.tracking_allocator_init(&tracker, context.allocator)
	previous := context.allocator
	context.allocator = mem.tracking_allocator(&tracker)
	ok_build := qwen4_batch_routes_build(&br, 64, ids64, weights64)
	ok_split := qwen4_batch_routes_split_by_residency(&br, &manager, 0)
	ok_slabs := qwen4_batch_routes_split_by_slabs(&br, slabs)
	qwen4_batch_routes_scatter_combine(dst, 64, dim, br.entries, grouped)
	allocations := tracker.total_allocation_count
	tracked := len(tracker.allocation_map)
	context.allocator = previous
	mem.tracking_allocator_destroy(&tracker)

	testing.expect(t, ok_build, "tracked build failed")
	testing.expect(t, ok_split, "tracked residency split failed")
	testing.expect(t, ok_slabs, "tracked slab split failed")
	testing.expect_value(t, allocations, 0)
	testing.expect_value(t, tracked, 0)

	residency_manager_destroy(&manager)
	delete(ids128)
	delete(weights128)
	delete(ids64)
	delete(weights64)
	delete(grouped)
	delete(dst)
	delete(slabs)
	qwen4_batch_routes_destroy(&br)
}
