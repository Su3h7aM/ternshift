package model

import gguf "../gguf"
import "core:fmt"
import "core:os"
import "core:slice"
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

// profile_test_fixture returns a 2 x 4 profile with distinct scores, saved to
// `path`, and the bytes it wrote.
@(private = "file")
profile_test_fixture :: proc(t: ^testing.T, path: string) -> []u8 {
	profile: Residency_Profile
	testing.expect(t, residency_profile_init(&profile, 0xabcd, 2, 4) == .None, "init must succeed")
	defer residency_profile_destroy(&profile)
	for &score, index in profile.scores {
		score = f32(index) + 0.5
	}
	residency_profile_record_tokens(&profile, 9)
	_, err := residency_profile_save_atomic(path, &profile)
	testing.expect(t, err == .None, "fixture save must succeed")
	data, read_err := os.read_entire_file(path, context.temp_allocator)
	testing.expect(t, read_err == nil, "fixture must be readable")
	return data
}

// profile_test_expect_load_error writes a mutated profile and checks the error
// that loading it returns.
@(private = "file")
profile_test_expect_load_error :: proc(
	t: ^testing.T,
	dir, name: string,
	bytes: []u8,
	fingerprint: u64,
	layer_count, expert_count: int,
	want: Residency_Profile_Error,
) {
	path := fmt.tprintf("%s/%s.tsprof", dir, name)
	profile_test_write_bytes(t, path, bytes)
	profile, err := residency_profile_load(path, fingerprint, layer_count, expert_count)
	defer residency_profile_destroy(&profile)
	testing.expectf(t, err == want, "%s: got %v, want %v", name, err, want)
	testing.expect(t, profile.scores == nil, "rejected profile must not keep scores")
}

@(test)
residency_profile_round_trip_preserves_scores :: proc(t: ^testing.T) {
	dir := profile_test_dir(t, "roundtrip")
	defer os.remove_all(dir)
	path := fmt.tprintf("%s/profile.tsprof", dir)

	profile: Residency_Profile
	testing.expect(t, residency_profile_init(&profile, 0xfeedbeef, 3, 4) == .None, "init must succeed")
	defer residency_profile_destroy(&profile)
	for &score, index in profile.scores {
		score = f32(index) * 0.25
	}
	residency_profile_record_tokens(&profile, 42)

	wrote, err := residency_profile_save_atomic(path, &profile)
	testing.expect_value(t, err, Residency_Profile_Error.None)
	testing.expect(t, wrote, "first save with dirty tokens must write")
	testing.expect_value(t, profile.dirty_tokens, u64(0))

	loaded, load_err := residency_profile_load(path, 0xfeedbeef, 3, 4)
	defer residency_profile_destroy(&loaded)
	testing.expect_value(t, load_err, Residency_Profile_Error.None)
	testing.expect_value(t, loaded.total_tokens, u64(42))
	testing.expect_value(t, loaded.fingerprint, u64(0xfeedbeef))
	testing.expect_value(t, loaded.layer_count, 3)
	testing.expect_value(t, loaded.expert_count, 4)
	testing.expect_value(t, len(loaded.scores), 12)
	for score, index in loaded.scores {
		testing.expect_value(t, score, profile.scores[index])
	}
}

@(test)
residency_profile_save_skips_zero_dirty_tokens :: proc(t: ^testing.T) {
	dir := profile_test_dir(t, "zero-dirty")
	defer os.remove_all(dir)
	path := fmt.tprintf("%s/profile.tsprof", dir)

	profile: Residency_Profile
	testing.expect(t, residency_profile_init(&profile, 7, 2, 4) == .None, "init must succeed")
	defer residency_profile_destroy(&profile)

	wrote, err := residency_profile_save_atomic(path, &profile)
	testing.expect_value(t, err, Residency_Profile_Error.None)
	testing.expect(t, !wrote, "save with no dirty tokens must not write")
	testing.expect(t, !os.exists(path), "no file may appear without dirty tokens")

	residency_profile_record_tokens(&profile, 7)
	wrote, err = residency_profile_save_atomic(path, &profile)
	testing.expect(t, wrote && err == .None, "save with dirty tokens must write")

	sentinel := transmute([]u8)string("sentinel")
	profile_test_write_bytes(t, path, sentinel)
	wrote, err = residency_profile_save_atomic(path, &profile)
	testing.expect_value(t, err, Residency_Profile_Error.None)
	testing.expect(t, !wrote, "clean save must not write")
	data, read_err := os.read_entire_file(path, context.temp_allocator)
	testing.expect(t, read_err == nil, "file must stay readable")
	testing.expect(t, string(data) == "sentinel", "clean save must leave the file untouched")
}

@(test)
residency_profile_load_reports_missing_file_as_not_found :: proc(t: ^testing.T) {
	dir := profile_test_dir(t, "missing")
	defer os.remove_all(dir)

	profile, err := residency_profile_load(fmt.tprintf("%s/none.tsprof", dir), 1, 2, 4)
	defer residency_profile_destroy(&profile)
	testing.expect_value(t, err, Residency_Profile_Error.Not_Found)
}

@(test)
residency_profile_load_rejects_bad_files :: proc(t: ^testing.T) {
	dir := profile_test_dir(t, "corrupt")
	defer os.remove_all(dir)
	good := profile_test_fixture(t, fmt.tprintf("%s/good.tsprof", dir))
	fp := u64(0xabcd)

	profile_test_expect_load_error(t, dir, "wrong-fingerprint", good, fp + 1, 2, 4, .Fingerprint_Mismatch)
	profile_test_expect_load_error(t, dir, "wrong-dims", good, fp, 4, 2, .Dimension_Mismatch)
	profile_test_expect_load_error(t, dir, "short-header", good[:10], fp, 2, 4, .Truncated)
	profile_test_expect_load_error(t, dir, "truncated-body", good[:len(good) - 4], fp, 2, 4, .Truncated)

	trailing := make([]u8, len(good) + 4, context.temp_allocator)
	copy(trailing, good)
	profile_test_expect_load_error(t, dir, "trailing-bytes", trailing, fp, 2, 4, .Corrupt)

	bad_magic := slice.clone(good, context.temp_allocator)
	bad_magic[0] = 'X'
	profile_test_expect_load_error(t, dir, "bad-magic", bad_magic, fp, 2, 4, .Bad_Magic)

	bad_version := slice.clone(good, context.temp_allocator)
	bad_version[4] = u8(RESIDENCY_PROFILE_VERSION+1)
	profile_test_expect_load_error(t, dir, "bad-version", bad_version, fp, 2, 4, .Bad_Version)

	nan_score := slice.clone(good, context.temp_allocator)
	nan_bits := u32(0x7fc00000)
	nan_score[len(nan_score) - 4] = u8(nan_bits)
	nan_score[len(nan_score) - 3] = u8(nan_bits >> 8)
	nan_score[len(nan_score) - 2] = u8(nan_bits >> 16)
	nan_score[len(nan_score) - 1] = u8(nan_bits >> 24)
	profile_test_expect_load_error(t, dir, "nan-score", nan_score, fp, 2, 4, .Invalid_Score)

	negative_score := slice.clone(good, context.temp_allocator)
	negative_bits := u32(0xbf800000)
	negative_score[32] = u8(negative_bits)
	negative_score[33] = u8(negative_bits >> 8)
	negative_score[34] = u8(negative_bits >> 16)
	negative_score[35] = u8(negative_bits >> 24)
	profile_test_expect_load_error(t, dir, "negative-score", negative_score, fp, 2, 4, .Invalid_Score)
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
		testing.expect_value(t, updated.scores[7], f32(1))
	}
}

@(test)
residency_profile_top_experts_orders_descending_with_stable_ties :: proc(t: ^testing.T) {
	scores := []f32{0, 3, 3, 1, 5, 0, 2, 4}

	top, err := residency_profile_top_experts(scores, 2, 4, 4)
	defer delete(top)
	testing.expect_value(t, err, Residency_Profile_Error.None)
	testing.expect_value(t, len(top), 4)
	expected := [4]Expert_Heat{{1, 0, 5}, {1, 3, 4}, {0, 1, 3}, {0, 2, 3}}
	for want, index in expected {
		testing.expect_value(t, top[index], want)
	}

	all, all_err := residency_profile_top_experts(scores, 2, 4, 100)
	defer delete(all)
	testing.expect_value(t, all_err, Residency_Profile_Error.None)
	testing.expect_value(t, len(all), 6)
	for index in 1 ..< len(all) {
		testing.expect(t, all[index - 1].score >= all[index].score, "top experts must be sorted descending")
	}

	none, none_err := residency_profile_top_experts(scores, 2, 4, 0)
	defer delete(none)
	testing.expect_value(t, none_err, Residency_Profile_Error.None)
	testing.expect_value(t, len(none), 0)

	_, bad_err := residency_profile_top_experts(scores, 3, 4, 2)
	testing.expect_value(t, bad_err, Residency_Profile_Error.Invalid_Argument)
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
	for expected, index in ([?]int{1, 4, 5, 0}) {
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
residency_profile_seed_blends_with_live_hits :: proc(t: ^testing.T) {
	manager: Residency_Manager
	layout := Residency_Layout {
		expert_slab_bytes = 1 << 20,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES + (4 << 20),
	}
	testing.expect(t, residency_manager_init(&manager, layout, 2, 4) == .None, "manager init must succeed")
	defer residency_manager_destroy(&manager)

	for _ in 0 ..< 4 {
		residency_record_access(&manager, 0, 1, 0)
	}

	scores := make([]f32, 8, context.temp_allocator)
	scores[1] = 10
	testing.expect(t, residency_profile_seed_table(&manager, scores, 0.5) == .None, "seed must succeed")

	out := make([]f32, 8, context.temp_allocator)
	testing.expect(t, residency_profile_export_table(&manager, out) == .None, "export must succeed")
	testing.expect_value(t, out[1], f32(7))
	testing.expect_value(t, out[0], f32(0))

	residency_record_access(&manager, 0, 1, 1)
	testing.expect(t, residency_profile_export_table(&manager, out) == .None, "export must succeed")
	testing.expect_value(t, out[1], f32(8))
}

@(test)
residency_profile_seed_warm_starts_l1_on_first_access :: proc(t: ^testing.T) {
	manager: Residency_Manager
	layout := Residency_Layout {
		expert_slab_bytes = 1 << 20,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES + (4 << 20),
	}
	testing.expect(t, residency_manager_init(&manager, layout, 2, 4) == .None, "manager init must succeed")
	defer residency_manager_destroy(&manager)

	scores := make([]f32, 8, context.temp_allocator)
	scores[6] = 8
	testing.expect(t, residency_profile_seed_table(&manager, scores) == .None, "seed must succeed")

	testing.expect_value(t, residency_record_access(&manager, 1, 2, 0), Residency_Access.Promoted)
	testing.expect_value(t, residency_record_access(&manager, 0, 0, 0), Residency_Access.Miss)
}

@(test)
residency_profile_seed_rejects_invalid_input_without_changes :: proc(t: ^testing.T) {
	manager: Residency_Manager
	layout := Residency_Layout {
		expert_slab_bytes = 1 << 20,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES + (4 << 20),
	}
	testing.expect(t, residency_manager_init(&manager, layout, 2, 4) == .None, "manager init must succeed")
	defer residency_manager_destroy(&manager)

	scores := make([]f32, 8, context.temp_allocator)
	scores[2] = 9
	scores[3] = -1
	testing.expect_value(t, residency_profile_seed_table(&manager, scores), Residency_Profile_Error.Invalid_Score)
	testing.expect_value(t, manager.access[2].hits, u32(0))

	testing.expect_value(t, residency_profile_seed_table(&manager, scores[:4]), Residency_Profile_Error.Invalid_Argument)
}

@(test)
residency_profile_flush_exports_table_and_skips_idle_runs :: proc(t: ^testing.T) {
	dir := profile_test_dir(t, "flush")
	defer os.remove_all(dir)
	path := fmt.tprintf("%s/profile.tsprof", dir)

	manager: Residency_Manager
	layout := Residency_Layout {
		expert_slab_bytes = 1 << 20,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES + (4 << 20),
	}
	testing.expect(t, residency_manager_init(&manager, layout, 2, 4) == .None, "manager init must succeed")
	defer residency_manager_destroy(&manager)

	profile: Residency_Profile
	testing.expect(t, residency_profile_init(&profile, 99, 2, 4) == .None, "init must succeed")
	defer residency_profile_destroy(&profile)

	wrote, err := residency_profile_flush(path, &profile, &manager)
	testing.expect(t, !wrote && err == .None, "idle flush must not write")
	testing.expect(t, !os.exists(path), "idle flush must not create a file")

	residency_record_access(&manager, 1, 3, 0)
	residency_record_access(&manager, 1, 3, 1)
	residency_profile_record_tokens(&profile, 2)
	wrote, err = residency_profile_flush(path, &profile, &manager)
	testing.expect(t, wrote && err == .None, "flush with dirty tokens must write")

	loaded, load_err := residency_profile_load(path, 99, 2, 4)
	defer residency_profile_destroy(&loaded)
	testing.expect_value(t, load_err, Residency_Profile_Error.None)
	testing.expect_value(t, loaded.scores[7], f32(2))
	testing.expect_value(t, loaded.total_tokens, u64(2))
}

@(test)
residency_profile_save_skips_when_frozen :: proc(t: ^testing.T) {
	dir := profile_test_dir(t, "save_frozen")
	defer os.remove_all(dir)
	path := fmt.tprintf("%s/profile.tsprof", dir)

	executor: Qwen4_Vk_Hybrid_Executor
	layout := Residency_Layout {
		expert_slab_bytes = 1 << 20,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES + (4 << 20),
	}
	testing.expect(t, residency_manager_init(&executor.residency, layout, 2, 4) == .None, "manager init must succeed")
	defer residency_manager_destroy(&executor.residency)

	profile: Residency_Profile
	testing.expect(t, residency_profile_init(&profile, 77, 2, 4) == .None, "profile init must succeed")
	defer residency_profile_destroy(&profile)

	residency_record_access(&executor.residency, 0, 1, 0)
	executor.residency_profile = &profile
	executor.profile_path = path
	executor.decode_tokens = 4
	executor.freeze_promotions = true

	qwen4_vk_hybrid_save_residency_profile(&executor)
	testing.expect(t, !os.exists(path), "frozen executor must not write residency profile")
	testing.expect_value(t, profile.total_tokens, u64(0))

	executor.freeze_promotions = false
	qwen4_vk_hybrid_save_residency_profile(&executor)
	testing.expect(t, os.exists(path), "unfrozen executor must write residency profile")
}

@(test)
residency_preload_fills_expected_slabs_from_synthetic_profile :: proc(t: ^testing.T) {
	manager: Residency_Manager
	layout := Residency_Layout {
		expert_slab_bytes = 1 << 20,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES + (2 << 20),
	}
	testing.expect(t, residency_manager_init(&manager, layout, 2, 4) == .None, "manager init must succeed")
	defer residency_manager_destroy(&manager)
	testing.expect_value(t, manager.total_slabs, 2)

	scores := make([]f32, 8, context.temp_allocator)
	scores[1] = 3
	scores[6] = 9
	scores[4] = 100

	filled := residency_preload_into_manager(&manager, scores)
	testing.expect_value(t, filled, 2)
	testing.expect_value(t, manager.used_slabs, 2)
	testing.expect(t, residency_slab_for(&manager, 1, 0) >= 0, "layer1 expert0 must be preloaded")
	testing.expect(t, residency_slab_for(&manager, 0, 1) >= 0, "layer0 expert1 must be preloaded")
	testing.expect_value(t, residency_slab_for(&manager, 1, 2), -1)
	testing.expect_value(t, manager.access[4].hits, u32(100))
}

@(test)
residency_preload_ranks_remaining_slabs_globally :: proc(t: ^testing.T) {
	manager: Residency_Manager
	layout := Residency_Layout {
		expert_slab_bytes = 1 << 20,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES + (5 << 20),
	}
	testing.expect(t, residency_manager_init(&manager, layout, 2, 4) == .None, "manager init must succeed")
	defer residency_manager_destroy(&manager)
	testing.expect_value(t, manager.total_slabs, 5)

	scores := make([]f32, 8, context.temp_allocator)
	for index in 0 ..< 8 {
		scores[index] = f32(index + 1)
	}
	filled := residency_preload_into_manager(&manager, scores)
	testing.expect_value(t, filled, 5)
	testing.expect_value(t, manager.used_slabs, 5)
	testing.expect_value(t, manager.decode_layers[0].protected_slabs, 2)
	testing.expect_value(t, manager.decode_layers[1].protected_slabs, 3)
	testing.expect(t, residency_slab_for(&manager, 1, 1) >= 0)
	testing.expect_value(t, residency_slab_for(&manager, 0, 1), -1)
}

@(test)
residency_skewed_preload_and_decay :: proc(t: ^testing.T) {
	manager: Residency_Manager
	layout := Residency_Layout{expert_slab_bytes = 1024, vram_budget_bytes = RESIDENCY_HEADROOM_BYTES+16*1024}
	if !testing.expect_value(t, residency_manager_init(&manager, layout, 2, 12), Qwen4_Error.None) {
		return
	}
	defer residency_manager_destroy(&manager)
	scores: [24]f32
	for index in 0 ..< 12 {
		scores[index] = 2
		scores[12+index] = 20
	}
	testing.expect_value(t, residency_profile_seed_table(&manager, scores[:]), Residency_Profile_Error.None)
	testing.expect_value(t, residency_preload_into_manager(&manager, scores[:]), 16)
	testing.expect_value(t, manager.decode_layers[0].protected_slabs, 4)
	testing.expect_value(t, manager.decode_layers[1].protected_slabs, 12)
	covered: f32
	for slab, index in manager.slab_for_expert {
		if slab >= 0 {
			covered += scores[index]
		}
	}
	testing.expect(t, covered > 8*(2+20))
	victim := residency_decode_victim(&manager, 1, 1, 100, 1, nil)
	testing.expect(t, victim >= 0 && manager.slabs[victim].layer == 1)
	manager.step = RESIDENCY_DECAY_INTERVAL
	testing.expect_value(t, residency_profile_export_table(&manager, scores[:]), Residency_Profile_Error.None)
	testing.expect_value(t, scores[12], f32(5))
	testing.expect_value(t, scores[0], f32(0))
}

@(test)
residency_decode_global_floor_hysteresis_and_cooldown :: proc(t: ^testing.T) {
	manager: Residency_Manager
	layout := Residency_Layout {
		expert_slab_bytes = 1024,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES+17*1024,
	}
	if !testing.expect_value(t, residency_manager_init(&manager, layout, 2, 12), Qwen4_Error.None) {
		return
	}
	defer residency_manager_destroy(&manager)
	manager.promote_cooldown_steps = 4
	scores: [24]f32
	for expert in 0 ..< 9 {
		scores[expert] = 20
	}
	for expert in 0 ..< 8 {
		scores[12+expert] = 40
	}
	testing.expect_value(t, residency_preload_into_manager(&manager, scores[:]), 17)
	testing.expect_value(t, manager.decode_layers[0].protected_slabs, 9)
	testing.expect_value(t, manager.decode_layers[1].protected_slabs, 8)

	manager.access[20].hits = 23
	testing.expect_value(t, residency_record_decode(&manager, 1, 8, 1, 1, 3, nil), Residency_Access.Miss)
	testing.expect_value(t, residency_record_decode(&manager, 1, 8, 2, 1, 3, nil), Residency_Access.Promoted)
	testing.expect_value(t, manager.decode_layers[0].protected_slabs, 8)
	testing.expect_value(t, manager.decode_layers[1].protected_slabs, 9)
	selected := []u32{0, 1, 2, 3, 4, 5, 6, 7, 8}
	for expert in 0 ..< 9 {
		if residency_slab_for(&manager, 0, expert) < 0 {
			manager.access[expert].hits = 100
			testing.expect_value(t, residency_record_decode(&manager, 0, expert, 5, 1, 3, selected), Residency_Access.Miss)
			testing.expect_value(t, residency_record_decode(&manager, 0, expert, 6, 1, 3, selected), Residency_Access.Promoted)
		}
	}
	testing.expect_value(t, manager.decode_layers[0].protected_slabs, 9)
	testing.expect_value(t, manager.decode_layers[1].protected_slabs, 8)
	testing.expect_value(t, manager.used_slabs, 17)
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
residency_verify_disabled_ring_releases_failed_promotion :: proc(t: ^testing.T) {
	weights := Qwen4_Weights{cfg = {expert_used_count = 1}}
	batch: Qwen4_Vk_Hybrid_Batch
	executor := Qwen4_Vk_Hybrid_Executor{
		weights = &weights,
		batch = &batch,
		decode_max_promotions_per_token = 1,
	}
	manager := &executor.residency
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(manager, 1, 1, 1)) {
		return
	}
	defer residency_manager_destroy(manager)
	manager.promote_min_hits = 1
	old_slabs := [1]i32{-1}
	readback: [6]u32
	layers: [1]Qwen4_Vk_Verify_Layer
	graph := &batch.verify_graph
	graph.tokens = 1
	graph.layers = layers[:]
	graph.readback_stride = len(readback)
	graph.readback.mapped = raw_data(readback[:])
	graph.residency.mapped = raw_data(old_slabs[:])
	graph.account_epoch = 1
	testing.expect_value(t, qwen4_vk_verify_graph_commit_residency(&executor, 1, 1), Qwen4_Vk_Hybrid_Error.Invalid_Argument)
	testing.expect_value(t, manager.promotions, u64(1))
	testing.expect_value(t, manager.used_slabs, 0)
	testing.expect_value(t, residency_slab_for(manager, 0, 0), -1)
}

@(test)
residency_cache_budget :: proc(t: ^testing.T) {
	testing.expect_value(t, ple_cold_cache_bytes_for(0), int(PLE_COLD_CACHE_DEFAULT_BYTES))
	testing.expect_value(t, ple_cold_cache_bytes_for(1), 64 << 20)
	testing.expect_value(t, ple_cold_cache_bytes_for(4 << 30), 128 << 20)
	testing.expect_value(t, ple_cold_cache_bytes_for(8 << 30), 256 << 20)
	testing.expect_value(t, ple_cold_cache_bytes_for(max(u64)), 256 << 20)
}

@(test)
residency_sketch_decay :: proc(t: ^testing.T) {
	manager: Residency_Manager
	if !testing.expect(t, qwen4_vk_hybrid_test_manager(&manager, 2, 1, 8)) {
		return
	}
	defer residency_manager_destroy(&manager)
	residency_sketch_add(&manager, 0, 0, 31)
	residency_sketch_add(&manager, 0, 1, 5)
	testing.expect_value(t, residency_sketch_count(&manager, 0, 0), u32(15))
	testing.expect_value(t, residency_sketch_count(&manager, 0, 1), u32(5))
	residency_sketch_add(&manager, 0, 2, u32(RESIDENCY_SKETCH_HALVE_WINDOW) - 35)
	testing.expect_value(t, residency_sketch_count(&manager, 0, 0), u32(7))
	testing.expect_value(t, residency_sketch_count(&manager, 0, 1), u32(2))
	testing.expect_value(t, residency_sketch_count(&manager, 0, 2), u32(8))
	testing.expect_value(t, manager.sketch_window, u64(1))
	testing.expect_value(t, manager.sketch_total, RESIDENCY_SKETCH_HALVE_WINDOW + 1)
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

@(test)
residency_decode_adopts_prefill_slabs_within_layer_floor :: proc(t: ^testing.T) {
	manager: Residency_Manager
	layout := Residency_Layout {
		expert_slab_bytes = 1024,
		vram_budget_bytes = RESIDENCY_HEADROOM_BYTES+2048,
	}
	if !testing.expect_value(t, residency_manager_init(&manager, layout, 2, 3), Qwen4_Error.None) {
		return
	}
	defer residency_manager_destroy(&manager)
	manager.promote_min_hits = 2
	_ = residency_prefill_lookup(&manager, 0, 0, 10)
	_ = residency_prefill_lookup(&manager, 0, 1, 10)
	testing.expect(t, residency_prefill_admit(&manager, 0, 0, 10, 3))
	testing.expect(t, residency_prefill_admit(&manager, 0, 1, 10, 3))
	testing.expect_value(t, manager.access[0].hits, u32(0))

	experts := [2]u32{0, 1}
	for step in u64(0) ..< u64(2) {
		for expert in experts {
			access := residency_record_decode(&manager, 0, int(expert), step, 1, 3, experts[:])
			testing.expect_value(t, access, Residency_Access.Hit)
		}
	}
	testing.expect_value(t, manager.decode_layers[0].protected_slabs, 1)
	testing.expect_value(t, manager.promotions, u64(2))
	testing.expect_value(t, manager.evictions, u64(0))

	selected := [1]u32{2}
	testing.expect_value(t, residency_record_decode(&manager, 1, 2, 2, 1, 3, selected[:]), Residency_Access.Miss)
	testing.expect_value(t, residency_record_decode(&manager, 1, 2, 3, 1, 3, selected[:]), Residency_Access.Promoted)
	testing.expect(t, residency_slab_for(&manager, 0, 0) >= 0)
	testing.expect(t, residency_slab_for(&manager, 1, 2) >= 0)
	testing.expect_value(t, residency_slab_for(&manager, 0, 1), -1)
	testing.expect(t, !residency_prefill_admit(&manager, 0, 1, 1000, 3))
}

@(test)
residency_profile_fingerprint_tracks_model_files :: proc(t: ^testing.T) {
	dir := profile_test_dir(t, "fingerprint")
	defer os.remove_all(dir)
	small := fmt.tprintf("%s/model-a.gguf", dir)
	large := fmt.tprintf("%s/model-b.gguf", dir)
	profile_test_write_bytes(t, small, transmute([]u8)string("abc"))
	profile_test_write_bytes(t, large, transmute([]u8)string("abcdef"))

	first, first_err := residency_profile_fingerprint({small})
	again, again_err := residency_profile_fingerprint({small})
	testing.expect(t, first_err == .None && again_err == .None, "stat of an existing file must succeed")
	testing.expect_value(t, first, again)

	other, other_err := residency_profile_fingerprint({large})
	testing.expect(t, other_err == .None, "stat of a second file must succeed")
	testing.expect(t, other != first, "a different file must change the fingerprint")

	sharded, sharded_err := residency_profile_fingerprint({small, large})
	testing.expect(t, sharded_err == .None && sharded != first, "shard list must change the fingerprint")

	_, missing_err := residency_profile_fingerprint({fmt.tprintf("%s/absent.gguf", dir)})
	testing.expect_value(t, missing_err, Residency_Profile_Error.Stat_Failed)
	_, empty_err := residency_profile_fingerprint(nil)
	testing.expect_value(t, empty_err, Residency_Profile_Error.Invalid_Argument)
}

@(test)
residency_profile_cache_dir_prefers_xdg_then_home :: proc(t: ^testing.T) {
	xdg := residency_profile_cache_dir("/xdg", "/home/user", context.temp_allocator)
	testing.expect_value(t, xdg, "/xdg/ternshift/profiles")

	home := residency_profile_cache_dir("", "/home/user", context.temp_allocator)
	testing.expect_value(t, home, "/home/user/.cache/ternshift/profiles")

	relative := residency_profile_cache_dir("relative/cache", "/home/user", context.temp_allocator)
	testing.expect_value(t, relative, "/home/user/.cache/ternshift/profiles")

	fallback := residency_profile_cache_dir("", "", context.temp_allocator)
	testing.expect_value(t, fallback, "/tmp/ternshift-profiles")
}

@(test)
residency_profile_ensure_dir_accepts_existing_directory :: proc(t: ^testing.T) {
	dir := profile_test_dir(t, "ensure")
	defer os.remove_all(dir)

	testing.expect_value(t, residency_profile_ensure_dir(dir), Residency_Profile_Error.None)
	nested := fmt.tprintf("%s/a/b", dir)
	testing.expect_value(t, residency_profile_ensure_dir(nested), Residency_Profile_Error.None)
	testing.expect_value(t, residency_profile_ensure_dir(nested), Residency_Profile_Error.None)
	testing.expect_value(t, residency_profile_ensure_dir(""), Residency_Profile_Error.Invalid_Argument)
}
