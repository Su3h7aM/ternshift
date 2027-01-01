package model

import gguf "../gguf"
import "core:fmt"
import "core:os"
import "core:testing"
import "../vk"

// profile_test_dir returns a fresh scratch directory under $TMPDIR (or /tmp).
@(private = "file")
profile_test_dir :: proc(t: ^testing.T, name: string) -> string {
	base := os.get_env("TMPDIR", context.temp_allocator)
	if base == "" {
		base = "/tmp"
	}
	dir := fmt.tprintf("%s/ternshift-residency-profile-test-%d-%s", base, os.get_pid(), name)
	os.remove_all(dir)
	testing.expect(t, residency_profile_ensure_dir(dir) == .None, "scratch dir must be created")
	return dir
}

// profile_test_write_bytes writes `bytes` to `path` and reports a failed write.
@(private = "file")
profile_test_write_bytes :: proc(t: ^testing.T, path: string, bytes: []u8) {
	err := os.write_entire_file(path, bytes)
	testing.expect(t, err == nil, "test fixture write must succeed")
}

@(test)
residency_profile_regenerates_rejected_mixed_heat :: proc(t: ^testing.T) {
	vk.test_exclusive()
	dir := profile_test_dir(t, "mixed-heat")
	defer os.remove_all(dir)
	old_cache, had_cache := os.lookup_env("XDG_CACHE_HOME", context.temp_allocator)
	os.set_env("XDG_CACHE_HOME", dir)
	defer if had_cache {
		os.set_env("XDG_CACHE_HOME", old_cache)
	} else {
		os.unset_env("XDG_CACHE_HOME")
	}
	model_path := fmt.tprintf("%s/model.gguf", dir)
	profile_test_write_bytes(t, model_path, {1})
	file := gguf.File{}
	append(&file.shards, gguf.Shard{path = model_path})
	defer delete(file.shards)
	fresh, path, missing_err := residency_profile_open_for_model(&file, 2, 4)
	defer delete(path)
	defer residency_profile_destroy(&fresh)
	if !testing.expect_value(t, missing_err, Residency_Profile_Error.Not_Found) {
		return
	}
	fresh.scores[7] = 9
	residency_profile_record_tokens(&fresh, 9)
	wrote_legacy, legacy_save_err := residency_profile_save_atomic(path, &fresh)
	if !testing.expect(t, wrote_legacy && legacy_save_err == .None) {
		return
	}
	legacy, legacy_read_err := os.read_entire_file(path, context.temp_allocator)
	if !testing.expect(t, legacy_read_err == nil && len(legacy) >= RESIDENCY_PROFILE_HEADER_BYTES) {
		return
	}
	legacy[4] = u8(RESIDENCY_PROFILE_MIXED_HEAT_VERSION)
	profile_test_write_bytes(t, path, legacy)

	profile, save_path, load_err := residency_profile_open_for_model(&file, 2, 4)
	defer residency_profile_destroy(&profile)
	defer delete(save_path)
	if !testing.expect_value(t, load_err, Residency_Profile_Error.Legacy_Mixed_Heat) {
		return
	}
	testing.expect_value(t, profile.total_tokens, u64(0))
	testing.expect_value(t, len(profile.scores), 8)
	for score in profile.scores {
		testing.expect_value(t, score, f32(0))
	}

	manager: Residency_Manager
	layout := Residency_Layout{expert_slab_bytes = 1 << 20, vram_budget_bytes = RESIDENCY_HEADROOM_BYTES}
	if !testing.expect_value(t, residency_manager_init(&manager, layout, 2, 4), Qwen4_Error.None) {
		return
	}
	defer residency_manager_destroy(&manager)
	residency_record_decode(&manager, 1, 3, 0, 0, 3, nil)
	residency_profile_record_tokens(&profile, 1)
	wrote, save_err := residency_profile_flush(save_path, &profile, &manager)
	testing.expect(t, wrote && save_err == .None)
	saved, read_err := os.read_entire_file(path, context.temp_allocator)
	if testing.expect(t, read_err == nil && len(saved) >= 8) {
		testing.expect_value(t, saved[4], u8(RESIDENCY_PROFILE_VERSION))
	}
	updated, updated_path, update_err := residency_profile_open_for_model(&file, 2, 4)
	defer residency_profile_destroy(&updated)
	defer delete(updated_path)
	if testing.expect_value(t, update_err, Residency_Profile_Error.None) {
		testing.expect_value(t, updated.total_tokens, u64(1))
		// One access adds 1 to the long half and 1 to the recent half (weight 8).
		testing.expect_value(t, updated.scores[7], f32(9))
	}
}

@(test)
residency_profile_persists_ple_rows :: proc(t: ^testing.T) {
	vk.test_exclusive()
	dir := profile_test_dir(t, "ple-rows")
	defer os.remove_all(dir)
	old_cache, had_cache := os.lookup_env("XDG_CACHE_HOME", context.temp_allocator)
	os.set_env("XDG_CACHE_HOME", dir)
	defer if had_cache {
		os.set_env("XDG_CACHE_HOME", old_cache)
	} else {
		os.unset_env("XDG_CACHE_HOME")
	}
	model_path := fmt.tprintf("%s/model.gguf", dir)
	profile_test_write_bytes(t, model_path, {1})
	file := gguf.File{}
	append(&file.shards, gguf.Shard{path = model_path})
	defer delete(file.shards)

	fresh, path, missing_err := residency_profile_open_for_model(&file, 1, 2)
	defer delete(path)
	defer residency_profile_destroy(&fresh)
	if !testing.expect_value(t, missing_err, Residency_Profile_Error.Not_Found) {
		return
	}
	fresh.scores[0] = 4
	rows, rows_err := make([]Tier_Heat_Row, 2)
	if !testing.expect(t, rows_err == nil) {
		return
	}
	rows[0] = {row = 900, score = 7}
	rows[1] = {row = 12, score = 2}
	fresh.ple_rows = rows
	residency_profile_record_tokens(&fresh, 1)
	wrote, save_err := residency_profile_save_atomic(path, &fresh)
	if !testing.expect(t, wrote && save_err == .None) {
		return
	}

	loaded, loaded_path, load_err := residency_profile_open_for_model(&file, 1, 2)
	defer residency_profile_destroy(&loaded)
	defer delete(loaded_path)
	if !testing.expect_value(t, load_err, Residency_Profile_Error.None) {
		return
	}
	testing.expect_value(t, len(loaded.ple_rows), 2)
	if len(loaded.ple_rows) == 2 {
		testing.expect_value(t, loaded.ple_rows[0], Tier_Heat_Row{row = 900, score = 7})
		testing.expect_value(t, loaded.ple_rows[1], Tier_Heat_Row{row = 12, score = 2})
	}

	// A version 2 file has expert scores only and still loads with no PLE rows.
	legacy, legacy_err := os.read_entire_file(path, context.temp_allocator)
	if testing.expect(t, legacy_err == nil && len(legacy) > RESIDENCY_PROFILE_HEADER_BYTES) {
		legacy[4] = 2
		profile_test_write_bytes(t, path, legacy[:RESIDENCY_PROFILE_HEADER_BYTES + 2 * 4])
		old, old_path, old_err := residency_profile_open_for_model(&file, 1, 2)
		defer residency_profile_destroy(&old)
		defer delete(old_path)
		testing.expect_value(t, old_err, Residency_Profile_Error.None)
		testing.expect_value(t, len(old.ple_rows), 0)
		testing.expect_value(t, old.scores[0], f32(4))
	}
}

@(test)
residency_borrow_refill_heat_and_cooldown :: proc(t: ^testing.T) {
	manager: Residency_Manager
	layout := Residency_Layout {
		expert_slab_bytes = 1 << 20,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES + (4 << 20),
	}
	if !testing.expect_value(t, residency_manager_init(&manager, layout, 2, 4), Qwen4_Error.None) {
		return
	}
	defer residency_manager_destroy(&manager)
	scores := [?]f32{2, 9, 0, 0, 4, 1, 0, 0}
	testing.expect_value(t, residency_preload_into_manager(&manager, scores[:]), 4)
	manager.borrow_profile = scores[:]
	manager.decode_layers[0].cpu_ns_per_miss = 1
	manager.decode_layers[1].cpu_ns_per_miss = 2
	manager.access[1].hits = 0
	manager.access[5].hits = 3
	manager.step = 7
	manager.record_shrink = true
	testing.expect_value(t, residency_set_slab_limit(&manager, 0, for_borrow = true), 4)
	manager.record_shrink = false
	for stat in manager.access {
		testing.expect(t, !stat.demoted && stat.demote_step == 0)
	}
	residency_set_slab_limit(&manager, 4)
	residency_borrow_refill_prepare(&manager)
	testing.expect_value(t, manager.borrow_refill_len, 4)
	for expected, index in ([?]int{4, 5, 0, 1}) {
		layer, expert, ok := residency_borrow_refill_next(&manager)
		testing.expect(t, ok)
		testing.expect_value(t, int(layer)*4+int(expert), expected)
		if index > 0 {
			testing.expect(t, manager.borrow_refill[index-1].score > manager.borrow_refill[index].score)
		}
	}
	residency_borrow_refill_prepare(&manager)
	residency_place_expert(&manager, 0, 0, 1)
	residency_place_expert(&manager, 1, 1, 0)
	residency_reserve_upload(&manager, 1)
	layer, expert, ok := residency_borrow_refill_next(&manager)
	testing.expect(t, ok && layer == 1 && expert == 1)
}

@(test)
residency_verify_graph_learns_only_committed_unfrozen_routes :: proc(t: ^testing.T) {
	weights: Qwen4_Weights
	weights.cfg.expert_used_count = 1
	batch: Qwen4_Vk_Hybrid_Batch
	executor := Qwen4_Vk_Hybrid_Executor{weights = &weights, batch = &batch}
	layout := Residency_Layout {
		expert_slab_bytes = 1024,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES+1024,
	}
	manager := &executor.residency
	if !testing.expect_value(t, residency_manager_init(manager, layout, 1, 3), Qwen4_Error.None) {
		return
	}
	defer residency_manager_destroy(manager)
	residency_place_expert(manager, 0, 0, 0)
	original_slabs := [3]i32{0, -1, -1}
	readback: [14]u32
	copy(readback[11:], []u32{0, 1, 2})
	layers := [1]Qwen4_Vk_Verify_Layer{{cpu_ns_per_miss = 1000}}
	graph := &batch.verify_graph
	graph.tokens = 3
	graph.layers = layers[:]
	graph.readback_stride = len(readback)
	graph.readback.mapped = raw_data(readback[:])
	graph.residency.mapped = raw_data(original_slabs[:])
	graph.account_epoch = 1
	testing.expect_value(t, qwen4_vk_verify_graph_commit_residency(&executor, 1, 2), Qwen4_Vk_Hybrid_Error.None)
	testing.expect_value(t, manager.expert_hits, u64(1))
	testing.expect_value(t, manager.expert_misses, u64(1))
	testing.expect_value(t, manager.access[0].hits, u32(1))
	testing.expect_value(t, manager.access[1].hits, u32(1))
	testing.expect_value(t, manager.access[2].hits, u32(0))
	testing.expect_value(t, executor.decode_tokens, u64(2))

	executor.freeze_promotions = true
	executor.decode_max_promotions_per_token = 1
	manager.promote_min_hits = 1
	layers[0].cpu_ns_per_miss = 2000
	graph.account_epoch = 2
	testing.expect_value(t, qwen4_vk_verify_graph_commit_residency(&executor, 2, 2), Qwen4_Vk_Hybrid_Error.None)
	testing.expect_value(t, manager.expert_hits, u64(2))
	testing.expect_value(t, manager.expert_misses, u64(2))
	testing.expect_value(t, manager.access[1].hits, u32(1))
	testing.expect_value(t, manager.decode_layers[0].cpu_ns_per_miss, f64(1000))
	testing.expect_value(t, manager.promotions, u64(0))
	testing.expect_value(t, executor.pending_upload_count, 0)
	testing.expect_value(t, residency_slab_for(manager, 0, 0), 0)
	testing.expect_value(t, qwen4_vk_verify_graph_commit_residency(&executor, 2, 2), Qwen4_Vk_Hybrid_Error.None)
	testing.expect_value(t, executor.decode_tokens, u64(4))
}

@(test)
residency_prefill_resists_scan :: proc(t: ^testing.T) {
	manager: Residency_Manager
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&manager, 2, 1, 64)) {
		return
	}
	defer residency_manager_destroy(&manager)
	manager.promote_min_hits = 1
	testing.expect_value(t, residency_record_access(&manager, 0, 0, 1), Residency_Access.Promoted)
	testing.expect_value(t, residency_sketch_count(&manager, 0, 0), u32(1))
	for expert in 1 ..< 64 {
		_ = residency_prefill_lookup(&manager, 0, expert, 1)
		testing.expect(t, !residency_prefill_admit(&manager, 0, expert, 1, 0))
	}
	for expert in 1 ..< 3 {
		_ = residency_prefill_lookup(&manager, 0, expert, 1)
		testing.expect(t, residency_prefill_admit(&manager, 0, expert, 1, 0))
	}
	testing.expect_value(t, manager.evictions, u64(1))
	testing.expect(t, residency_slab_for(&manager, 0, 0) >= 0)
}

// residency_profile_loads_legacy_versions covers the version 2 (expert scores
// only) and version 3 (expert scores plus PLE rows) files. Both still load
// into the version 4 table.
@(test)
residency_profile_loads_old_versions :: proc(t: ^testing.T) {
	vk.test_exclusive()
	dir := profile_test_dir(t, "legacy-versions")
	defer os.remove_all(dir)
	old_cache, had_cache := os.lookup_env("XDG_CACHE_HOME", context.temp_allocator)
	os.set_env("XDG_CACHE_HOME", dir)
	defer if had_cache {
		os.set_env("XDG_CACHE_HOME", old_cache)
	} else {
		os.unset_env("XDG_CACHE_HOME")
	}
	model_path := fmt.tprintf("%s/model.gguf", dir)
	profile_test_write_bytes(t, model_path, {1})
	file := gguf.File{}
	append(&file.shards, gguf.Shard{path = model_path})
	defer delete(file.shards)
	fresh, path, missing_err := residency_profile_open_for_model(&file, 1, 2)
	defer delete(path)
	defer residency_profile_destroy(&fresh)
	if !testing.expect_value(t, missing_err, Residency_Profile_Error.Not_Found) {
		return
	}
	fresh.scores[0] = 4
	fresh.scores[1] = 1
	rows, rows_err := make([]Tier_Heat_Row, 1)
	if !testing.expect(t, rows_err == nil) {
		return
	}
	rows[0] = {row = 7, score = 3}
	fresh.ple_rows = rows
	residency_profile_record_tokens(&fresh, 5)
	wrote, save_err := residency_profile_save_atomic(path, &fresh)
	if !testing.expect(t, wrote && save_err == .None) {
		return
	}
	// Rewrite the version field to the version 3 layout and load it.
	original, read_err := os.read_entire_file(path, context.temp_allocator)
	if !testing.expect(t, read_err == nil && len(original) > RESIDENCY_PROFILE_HEADER_BYTES) {
		return
	}
	original[4] = u8(RESIDENCY_PROFILE_LEGACY_PLE_VERSION)
	profile_test_write_bytes(t, path, original)
	v3, v3_path, v3_err := residency_profile_open_for_model(&file, 1, 2)
	defer residency_profile_destroy(&v3)
	defer delete(v3_path)
	if testing.expect_value(t, v3_err, Residency_Profile_Error.None) {
		testing.expect_value(t, v3.scores[0], f32(4))
		testing.expect_value(t, len(v3.ple_rows), 1)
	}
}

@(test)
residency_sync_writes_snapshot_in_background :: proc(t: ^testing.T) {
	vk.test_exclusive()
	dir := profile_test_dir(t, "sync")
	defer os.remove_all(dir)
	old_cache, had_cache := os.lookup_env("XDG_CACHE_HOME", context.temp_allocator)
	os.set_env("XDG_CACHE_HOME", dir)
	defer if had_cache {
		os.set_env("XDG_CACHE_HOME", old_cache)
	} else {
		os.unset_env("XDG_CACHE_HOME")
	}
	model_path := fmt.tprintf("%s/model.gguf", dir)
	profile_test_write_bytes(t, model_path, {1})
	file := gguf.File{}
	append(&file.shards, gguf.Shard{path = model_path})
	defer delete(file.shards)

	profile, path, missing_err := residency_profile_open_for_model(&file, 1, 2)
	defer delete(path)
	defer residency_profile_destroy(&profile)
	if !testing.expect_value(t, missing_err, Residency_Profile_Error.Not_Found) {
		return
	}
	manager: Residency_Manager
	layout := Residency_Layout{expert_slab_bytes = 1 << 20, vram_budget_bytes = RESIDENCY_HEADROOM_BYTES}
	if !testing.expect_value(t, residency_manager_init(&manager, layout, 1, 2), Qwen4_Error.None) {
		return
	}
	defer residency_manager_destroy(&manager)
	residency_record_decode(&manager, 0, 1, 0, 0, 0, nil)
	manager.promote_min_hits = 1

	sync: Residency_Sync
	if !testing.expect(t, residency_sync_init(&sync, &profile, path), "writer must start") {
		return
	}
	defer residency_sync_destroy(&sync)
	if !testing.expect(t, residency_sync_request(&sync, &manager, nil), "request must snapshot") {
		return
	}
	residency_sync_wait(&sync)

	loaded, loaded_path, load_err := residency_profile_open_for_model(&file, 1, 2)
	defer residency_profile_destroy(&loaded)
	defer delete(loaded_path)
	if testing.expect_value(t, load_err, Residency_Profile_Error.None) {
		testing.expect_value(t, loaded.scores[1], f32(9))
	}
}

@(test)
residency_sync_respects_min_interval :: proc(t: ^testing.T) {
	vk.test_exclusive()
	dir := profile_test_dir(t, "sync-interval")
	defer os.remove_all(dir)
	model_path := fmt.tprintf("%s/model.gguf", dir)
	profile_test_write_bytes(t, model_path, {1})
	path := fmt.tprintf("%s/p.tsprof", dir)
	profile: Residency_Profile
	if !testing.expect_value(t, residency_profile_init(&profile, 1, 1, 1), Residency_Profile_Error.None) {
		return
	}
	defer residency_profile_destroy(&profile)
	manager: Residency_Manager
	layout := Residency_Layout{expert_slab_bytes = 1 << 20, vram_budget_bytes = RESIDENCY_HEADROOM_BYTES}
	if !testing.expect_value(t, residency_manager_init(&manager, layout, 1, 1), Qwen4_Error.None) {
		return
	}
	defer residency_manager_destroy(&manager)
	sync: Residency_Sync
	if !testing.expect(t, residency_sync_init(&sync, &profile, path), "writer must start") {
		return
	}
	defer residency_sync_destroy(&sync)
	testing.expect(t, residency_sync_request(&sync, &manager, nil), "first request")
	residency_sync_wait(&sync)
	testing.expect(t, !residency_sync_request(&sync, &manager, nil), "second request inside the interval drops")
}
