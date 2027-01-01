package model

import gguf "../gguf"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"
import "core:time"

// RESIDENCY_PROFILE_MAGIC opens every profile file.
RESIDENCY_PROFILE_MAGIC :: "TSRP"

RESIDENCY_PROFILE_VERSION :: u32(3)
RESIDENCY_PROFILE_LEGACY_VERSION :: u32(2)
RESIDENCY_PROFILE_MIXED_HEAT_VERSION :: u32(1)
RESIDENCY_PROFILE_PRIOR_WEIGHT :: f32(0.5)

// RESIDENCY_PROFILE_HEADER_BYTES is the fixed header: magic, version,
// fingerprint, layer and expert counts, and the token total. All integers are
// little endian. The f32 score table follows it.
RESIDENCY_PROFILE_HEADER_BYTES :: 32

// RESIDENCY_PROFILE_MAX_EXPERTS bounds layer_count * expert_count so a corrupt
// header can never request an absurd allocation. A 40 x 256 model is 10240.
RESIDENCY_PROFILE_MAX_EXPERTS :: 1 << 24

// RESIDENCY_PROFILE_MAX_PLE_ROWS bounds the sparse PLE heat section so a long
// run cannot grow the profile without limit. Each entry is 12 bytes.
RESIDENCY_PROFILE_MAX_PLE_ROWS :: 1 << 14
RESIDENCY_PROFILE_PLE_ENTRY_BYTES :: 12

// RESIDENCY_PROFILE_EXTENSION is the suffix of a profile in the cache directory.
RESIDENCY_PROFILE_EXTENSION :: ".tsprof"

// RESIDENCY_PROFILE_FALLBACK_DIR is used when neither XDG_CACHE_HOME nor HOME is set.
RESIDENCY_PROFILE_FALLBACK_DIR :: "/tmp/ternshift-profiles"

// Residency_Profile_Error says why a profile operation failed. `None` means
// success; `Not_Found` on load is the normal first-run result.
Residency_Profile_Error :: enum u8 {
	None,
	Invalid_Argument,
	Not_Found,
	Unreadable,
	Truncated,
	Corrupt,
	Bad_Magic,
	Bad_Version,
	Fingerprint_Mismatch,
	Dimension_Mismatch,
	Invalid_Score,
	Out_Of_Memory,
	Stat_Failed,
	Write_Failed,
	Rename_Failed,
	Legacy_Mixed_Heat,
}

// Residency_Profile is the one persisted tier usage table: one f32 score per
// routed expert, laid out as `scores[layer * expert_count + expert]`, plus the
// sparse hottest PLE rows in `ple_rows`. Version 2 files have no PLE section
// and still load; every save writes version 3.
//
// `dirty_tokens` counts tokens recorded since the last successful save. Saves
// with no dirty tokens write nothing, so an idle or read-only run never touches
// the SSD. `total_tokens` is persisted and keeps growing across runs.
Residency_Profile :: struct {
	allocator:    mem.Allocator,
	fingerprint:  u64,
	layer_count:  int,
	expert_count: int,
	total_tokens: u64,
	dirty_tokens: u64,
	scores:       []f32,
	ple_rows:     []Tier_Heat_Row,
}

// Expert_Heat is one ranked expert from `residency_profile_top_experts`.
Expert_Heat :: struct {
	layer:  int,
	expert: int,
	score:  f32,
}

// residency_profile_init allocates a zeroed score table for a model with the
// given dimensions. The profile owns the table until `residency_profile_destroy`.
residency_profile_init :: proc(
	profile: ^Residency_Profile,
	fingerprint: u64,
	layer_count, expert_count: int,
	allocator := context.allocator,
	loc := #caller_location,
) -> Residency_Profile_Error {
	if profile == nil || !residency_profile_dims_valid(layer_count, expert_count) {
		return .Invalid_Argument
	}
	scores, err := make([]f32, layer_count * expert_count, allocator, loc)
	if err != nil {
		return .Out_Of_Memory
	}
	profile^ = Residency_Profile {
		allocator    = allocator,
		fingerprint  = fingerprint,
		layer_count  = layer_count,
		expert_count = expert_count,
		scores       = scores,
	}
	return .None
}

// residency_profile_destroy releases the score table. A zero profile and a
// second call are no-ops.
residency_profile_destroy :: proc(profile: ^Residency_Profile, loc := #caller_location) {
	if profile == nil {
		return
	}
	if profile.scores != nil {
		delete(profile.scores, profile.allocator, loc)
	}
	if profile.ple_rows != nil {
		delete(profile.ple_rows, profile.allocator, loc)
	}
	profile^ = {}
}

// residency_profile_record_tokens counts decoded tokens toward the next save.
// Nothing is written here: persistence happens only in the save calls.
residency_profile_record_tokens :: proc(profile: ^Residency_Profile, tokens: u64) {
	if profile == nil || tokens == 0 {
		return
	}
	profile.total_tokens = profile_sat_add(profile.total_tokens, tokens)
	profile.dirty_tokens = profile_sat_add(profile.dirty_tokens, tokens)
}

// residency_profile_fingerprint hashes the basename, byte size and mtime of every
// model file, in order. A model that is re-quantized, re-downloaded or touched
// gets a new fingerprint, so a stale profile is rejected rather than reused.
//
// Any file that cannot be stat'd yields `.Stat_Failed`.
residency_profile_fingerprint :: proc(paths: []string) -> (fingerprint: u64, err: Residency_Profile_Error) {
	if len(paths) == 0 {
		return 0, .Invalid_Argument
	}
	hash := profile_fnv_offset
	for path in paths {
		info, stat_err := os.stat(path, context.temp_allocator)
		if stat_err != nil {
			return 0, .Stat_Failed
		}
		name := filepath.base(path)
		hash = profile_fnv_bytes(hash, transmute([]u8)name)
		hash = profile_fnv_u64(hash, u64(info.size))
		hash = profile_fnv_u64(hash, u64(time.time_to_unix_nano(info.modification_time)))
		os.file_info_delete(info, context.temp_allocator)
	}
	return hash, .None
}

// residency_profile_cache_dir picks the profile directory from the two
// environment values it depends on. A relative XDG_CACHE_HOME is ignored, as the
// XDG spec requires.
residency_profile_cache_dir :: proc(xdg_cache_home, home: string, allocator := context.allocator) -> string {
	if strings.has_prefix(xdg_cache_home, "/") {
		return fmt.aprintf("%s/ternshift/profiles", xdg_cache_home, allocator = allocator)
	}
	if strings.has_prefix(home, "/") {
		return fmt.aprintf("%s/.cache/ternshift/profiles", home, allocator = allocator)
	}
	return strings.clone(RESIDENCY_PROFILE_FALLBACK_DIR, allocator)
}

// residency_profile_path returns `<cache dir>/<hex16>.tsprof` for a fingerprint
// and creates the directory. An existing directory is not an error.
residency_profile_path :: proc(fingerprint: u64, allocator := context.allocator) -> (path: string, err: Residency_Profile_Error) {
	dir := residency_profile_cache_dir(
		os.get_env("XDG_CACHE_HOME", context.temp_allocator),
		os.get_env("HOME", context.temp_allocator),
		context.temp_allocator,
	)
	if dir_err := residency_profile_ensure_dir(dir); dir_err != .None {
		return "", dir_err
	}
	path = fmt.aprintf("%s/%016x%s", dir, fingerprint, RESIDENCY_PROFILE_EXTENSION, allocator = allocator)
	return path, .None
}

// residency_profile_ensure_dir creates `dir` and its parents. `.Exist` from the
// OS means the directory is already there, which is the normal case.
residency_profile_ensure_dir :: proc(dir: string) -> Residency_Profile_Error {
	if dir == "" {
		return .Invalid_Argument
	}
	if err := os.make_directory_all(dir); err != nil && err != os.General_Error.Exist {
		return .Write_Failed
	}
	return .None
}

// residency_profile_load reads and validates a profile. It checks, in order:
// the header size, magic, version, fingerprint, dimensions, the exact body
// length, and that every score is finite and non-negative. Any failure returns
// an error and no profile, so a bad file is never half-used.
residency_profile_load :: proc(
	path: string,
	expected_fingerprint: u64,
	layer_count, expert_count: int,
	allocator := context.allocator,
	loc := #caller_location,
) -> (profile: Residency_Profile, err: Residency_Profile_Error) {
	if !residency_profile_dims_valid(layer_count, expert_count) {
		return {}, .Invalid_Argument
	}
	if !os.exists(path) {
		return {}, .Not_Found
	}
	data, read_err := os.read_entire_file(path, context.temp_allocator)
	if read_err != nil {
		return {}, .Unreadable
	}
	defer delete(data, context.temp_allocator)

	if len(data) < RESIDENCY_PROFILE_HEADER_BYTES {
		return {}, .Truncated
	}
	if string(data[:4]) != RESIDENCY_PROFILE_MAGIC {
		return {}, .Bad_Magic
	}
	version := profile_get_u32(data[4:8])
	if version == RESIDENCY_PROFILE_MIXED_HEAT_VERSION {
		return {}, .Legacy_Mixed_Heat
	}
	if version != RESIDENCY_PROFILE_VERSION && version != RESIDENCY_PROFILE_LEGACY_VERSION {
		return {}, .Bad_Version
	}
	fingerprint := profile_get_u64(data[8:16])
	layers := int(profile_get_u32(data[16:20]))
	experts := int(profile_get_u32(data[20:24]))
	total_tokens := profile_get_u64(data[24:32])
	if fingerprint != expected_fingerprint {
		return {}, .Fingerprint_Mismatch
	}
	if layers != layer_count || experts != expert_count {
		return {}, .Dimension_Mismatch
	}

	count := layer_count * expert_count
	body := len(data) - RESIDENCY_PROFILE_HEADER_BYTES
	if body < count * 4 {
		return {}, .Truncated
	}
	ple_count := 0
	if version == RESIDENCY_PROFILE_VERSION {
		if body < count * 4 + 4 {
			return {}, .Truncated
		}
		ple_count = int(profile_get_u32(data[RESIDENCY_PROFILE_HEADER_BYTES + count * 4:]))
		if ple_count > RESIDENCY_PROFILE_MAX_PLE_ROWS {
			return {}, .Corrupt
		}
	}
	want_body := count * 4
	if version == RESIDENCY_PROFILE_VERSION {
		want_body += 4 + ple_count * RESIDENCY_PROFILE_PLE_ENTRY_BYTES
	}
	if body < want_body {
		return {}, .Truncated
	}
	if body > want_body {
		return {}, .Corrupt
	}

	init_err := residency_profile_init(&profile, fingerprint, layer_count, expert_count, allocator, loc)
	if init_err != .None {
		return {}, init_err
	}
	for index in 0 ..< count {
		offset := RESIDENCY_PROFILE_HEADER_BYTES + index * 4
		value := transmute(f32)profile_get_u32(data[offset:offset + 4])
		if !profile_score_valid(value) {
			residency_profile_destroy(&profile, loc)
			return {}, .Invalid_Score
		}
		profile.scores[index] = value
	}
	if ple_count > 0 {
		rows, rows_err := make([]Tier_Heat_Row, ple_count, allocator, loc)
		if rows_err != nil {
			residency_profile_destroy(&profile, loc)
			return {}, .Out_Of_Memory
		}
		for index in 0 ..< ple_count {
			offset := RESIDENCY_PROFILE_HEADER_BYTES + count * 4 + 4 + index * RESIDENCY_PROFILE_PLE_ENTRY_BYTES
			row := profile_get_u64(data[offset:offset + 8])
			value := transmute(f32)profile_get_u32(data[offset + 8:offset + 12])
			if !profile_score_valid(value) {
				delete(rows, allocator, loc)
				residency_profile_destroy(&profile, loc)
				return {}, .Invalid_Score
			}
			rows[index] = {row = row, score = value}
		}
		profile.ple_rows = rows
	}
	profile.total_tokens = total_tokens
	return profile, .None
}

// residency_profile_open_for_model resolves the profile for every GGUF shard
// in order. On a load error it returns a fresh table for subsequent saves and
// preserves the error for the caller. The caller owns both the table and path.
residency_profile_open_for_model :: proc(
	file: ^gguf.File,
	layer_count, expert_count: int,
	allocator := context.allocator,
) -> (profile: Residency_Profile, path: string, err: Residency_Profile_Error) {
	if file == nil || len(file.shards) == 0 {
		return {}, "", .Invalid_Argument
	}
	paths, alloc_err := make([]string, len(file.shards), context.temp_allocator)
	if alloc_err != nil {
		return {}, "", .Out_Of_Memory
	}
	defer delete(paths, context.temp_allocator)
	for shard, index in file.shards {
		paths[index] = shard.path
	}
	fingerprint := residency_profile_fingerprint(paths) or_return
	path = residency_profile_path(fingerprint, allocator) or_return
	profile, err = residency_profile_load(path, fingerprint, layer_count, expert_count, allocator)
	if err != .None {
		if init_err := residency_profile_init(&profile, fingerprint, layer_count, expert_count, allocator); init_err != .None {
			err = init_err
		}
	}
	return
}

// residency_profile_save_atomic writes the profile to `path` and returns whether
// it wrote anything. It is the only write path, and it is meant for clean
// shutdown or an explicit flush, never per token or per layer.
//
// With zero dirty tokens it returns `(false, .None)` without touching the file.
// Otherwise it writes `<path>.tmp.<pid>`, fsyncs it, and renames it over `path`,
// so a crash leaves either the old profile or the new one, never a mix. A
// successful save clears `dirty_tokens`.
residency_profile_save_atomic :: proc(path: string, profile: ^Residency_Profile) -> (wrote: bool, err: Residency_Profile_Error) {
	if profile == nil || path == "" || !residency_profile_dims_valid(profile.layer_count, profile.expert_count) {
		return false, .Invalid_Argument
	}
	count := profile.layer_count * profile.expert_count
	if len(profile.scores) != count {
		return false, .Invalid_Argument
	}
	if profile.dirty_tokens == 0 {
		return false, .None
	}
	for value in profile.scores {
		if !profile_score_valid(value) {
			return false, .Invalid_Score
		}
	}
	if len(profile.ple_rows) > RESIDENCY_PROFILE_MAX_PLE_ROWS {
		return false, .Invalid_Argument
	}
	for entry in profile.ple_rows {
		if !profile_score_valid(entry.score) {
			return false, .Invalid_Score
		}
	}

	body_bytes := count * 4 + 4 + len(profile.ple_rows) * RESIDENCY_PROFILE_PLE_ENTRY_BYTES
	buf, buf_err := make([]u8, RESIDENCY_PROFILE_HEADER_BYTES + body_bytes, context.temp_allocator)
	if buf_err != nil {
		return false, .Out_Of_Memory
	}
	defer delete(buf, context.temp_allocator)

	copy(buf[:4], transmute([]u8)string(RESIDENCY_PROFILE_MAGIC))
	profile_put_u32(buf[4:8], RESIDENCY_PROFILE_VERSION)
	profile_put_u64(buf[8:16], profile.fingerprint)
	profile_put_u32(buf[16:20], u32(profile.layer_count))
	profile_put_u32(buf[20:24], u32(profile.expert_count))
	profile_put_u64(buf[24:32], profile.total_tokens)
	for value, index in profile.scores {
		offset := RESIDENCY_PROFILE_HEADER_BYTES + index * 4
		profile_put_u32(buf[offset:offset + 4], transmute(u32)value)
	}
	ple_offset := RESIDENCY_PROFILE_HEADER_BYTES + count * 4
	profile_put_u32(buf[ple_offset:ple_offset + 4], u32(len(profile.ple_rows)))
	for entry, index in profile.ple_rows {
		offset := ple_offset + 4 + index * RESIDENCY_PROFILE_PLE_ENTRY_BYTES
		profile_put_u64(buf[offset:offset + 8], entry.row)
		profile_put_u32(buf[offset + 8:offset + 12], transmute(u32)entry.score)
	}

	temp_path := fmt.aprintf("%s.tmp.%d", path, os.get_pid(), allocator = context.temp_allocator)
	file, open_err := os.open(temp_path, {.Write, .Create, .Trunc})
	if open_err != nil {
		return false, .Write_Failed
	}
	written, write_err := os.write(file, buf)
	sync_err := os.sync(file)
	close_err := os.close(file)
	if write_err != nil || written != len(buf) || sync_err != nil || close_err != nil {
		os.remove(temp_path)
		return false, .Write_Failed
	}
	if rename_err := os.rename(temp_path, path); rename_err != nil {
		os.remove(temp_path)
		return false, .Rename_Failed
	}
	profile.dirty_tokens = 0
	return true, .None
}

// residency_profile_export_table copies the live hit counts of every expert into
// `out_scores`, which must hold exactly one slot per expert. It does not change
// the table.
residency_profile_export_table :: proc(table: ^Residency_Manager, out_scores: []f32) -> Residency_Profile_Error {
	if table == nil || len(table.access) == 0 || len(out_scores) != len(table.access) {
		return .Invalid_Argument
	}
	for stat, index in table.access {
		out_scores[index] = f32(residency_decode_hits(stat, table.step))
	}
	return .None
}

// residency_profile_flush exports the table's hit counts into the profile and
// saves it atomically. It is the explicit flush for clean shutdown.
residency_profile_flush :: proc(path: string, profile: ^Residency_Profile, table: ^Residency_Manager) -> (wrote: bool, err: Residency_Profile_Error) {
	if profile == nil {
		return false, .Invalid_Argument
	}
	if profile.dirty_tokens == 0 {
		return false, .None
	}
	if export_err := residency_profile_export_table(table, profile.scores); export_err != .None {
		return false, export_err
	}
	return residency_profile_save_atomic(path, profile)
}

// residency_profile_export_ple replaces the profile's sparse PLE heat with the
// hottest rows of `cache`, newest first among equal scores. The table holds at
// most RESIDENCY_PROFILE_MAX_PLE_ROWS entries.
residency_profile_export_ple :: proc(cache: ^PLE_Cold_Cache, profile: ^Residency_Profile) -> Residency_Profile_Error {
	if cache == nil || profile == nil {
		return .Invalid_Argument
	}
	if profile.ple_rows != nil {
		delete(profile.ple_rows, profile.allocator)
		profile.ple_rows = nil
	}
	if len(cache.slots) == 0 {
		return .None
	}
	capacity := min(len(cache.slots), RESIDENCY_PROFILE_MAX_PLE_ROWS)
	if capacity <= 0 {
		return .None
	}
	worst_first, alloc_err := make([]Ple_Heat_Candidate, capacity, context.temp_allocator)
	if alloc_err != nil {
		return .Out_Of_Memory
	}
	defer delete(worst_first, context.temp_allocator)
	count := 0
	rank := 0
	index := cache.lru_head
	for index >= 0 {
		slot := &cache.slots[index]
		score := f32(tier_heat_decayed(slot.heat, cache.step))
		if slot.row >= 0 && score > 0 {
			candidate := Ple_Heat_Candidate{row = u64(slot.row), score = score, rank = rank}
			if count < capacity {
				worst_first[count] = candidate
				ple_heat_sift_up(worst_first[:count + 1], count)
				count += 1
			} else if ple_heat_better(candidate, worst_first[0]) {
				worst_first[0] = candidate
				ple_heat_sift_down(worst_first, 0, count)
			}
		}
		index = slot.next
		rank += 1
	}
	if count == 0 {
		return .None
	}
	slice.sort_by(worst_first[:count], proc(left, right: Ple_Heat_Candidate) -> bool {
		return ple_heat_better(left, right)
	})
	rows, rows_err := make([]Tier_Heat_Row, count, profile.allocator)
	if rows_err != nil {
		return .Out_Of_Memory
	}
	for candidate, slot in worst_first[:count] {
		rows[slot] = {row = candidate.row, score = candidate.score}
	}
	profile.ple_rows = rows
	return .None
}

@(private)
Ple_Heat_Candidate :: struct {
	row:   u64,
	score: f32,
	rank:  int,
}

// ple_heat_better orders candidates by score, then by recency (smaller rank).
@(private)
ple_heat_better :: proc(left, right: Ple_Heat_Candidate) -> bool {
	if left.score != right.score {
		return left.score > right.score
	}
	return left.rank < right.rank
}

// The heap keeps its worst candidate at index 0.
@(private)
ple_heat_worse :: proc(left, right: Ple_Heat_Candidate) -> bool {
	return ple_heat_better(right, left)
}

@(private)
ple_heat_sift_up :: proc(heap: []Ple_Heat_Candidate, position: int) {
	cursor := position
	for cursor > 0 {
		parent := (cursor - 1) / 2
		if !ple_heat_worse(heap[cursor], heap[parent]) {
			return
		}
		heap[cursor], heap[parent] = heap[parent], heap[cursor]
		cursor = parent
	}
}

@(private)
ple_heat_sift_down :: proc(heap: []Ple_Heat_Candidate, position, count: int) {
	cursor := position
	for {
		left := 2*cursor + 1
		if left >= count {
			return
		}
		worst := left
		if right := left + 1; right < count && ple_heat_worse(heap[right], heap[left]) {
			worst = right
		}
		if !ple_heat_worse(heap[worst], heap[cursor]) {
			return
		}
		heap[cursor], heap[worst] = heap[worst], heap[cursor]
		cursor = worst
	}
}

// residency_profile_flush_with_ple exports the expert table and the PLE row
// heat into the one shared profile and saves it atomically.
residency_profile_flush_with_ple :: proc(
	path: string,
	profile: ^Residency_Profile,
	table: ^Residency_Manager,
	cache: ^PLE_Cold_Cache,
) -> (wrote: bool, err: Residency_Profile_Error) {
	if profile == nil {
		return false, .Invalid_Argument
	}
	if profile.dirty_tokens == 0 {
		return false, .None
	}
	if export_err := residency_profile_export_table(table, profile.scores); export_err != .None {
		return false, export_err
	}
	if ple_err := residency_profile_export_ple(cache, profile); ple_err != .None {
		return false, ple_err
	}
	return residency_profile_save_atomic(path, profile)
}

// residency_profile_seed_table warm-starts the table from saved scores. Each
// expert's hit count becomes `current * (1 - blend_weight) + score * blend_weight`,
// rounded and clamped to u32. Live online counting then continues from there, so
// the decaying-LFU victim policy keeps adapting.
//
// An expert whose seeded count reaches `promote_min_hits` is promoted on its
// first routed access. `blend_weight` is clamped to [0, 1]. NaN weights and
// invalid scores are rejected before the table changes.
residency_profile_seed_table :: proc(table: ^Residency_Manager, scores: []f32, blend_weight: f32 = 0.5) -> Residency_Profile_Error {
	if table == nil || len(table.access) == 0 || len(scores) != len(table.access) {
		return .Invalid_Argument
	}
	if math.is_nan(blend_weight) {
		return .Invalid_Argument
	}
	for value in scores {
		if !profile_score_valid(value) {
			return .Invalid_Score
		}
	}
	weight := min(max(blend_weight, 0), 1)
	for &stat, index in table.access {
		blended := f32(stat.hits) * (1 - weight) + scores[index] * weight
		stat.hits = profile_hits_from_f32(blended)
		stat.decay_epoch = table.step / RESIDENCY_DECAY_INTERVAL
	}
	return .None
}

// residency_profile_top_experts returns the `limit` hottest experts with a
// positive score, highest first. Ties keep the lower layer-major index first, so
// the order is deterministic. Fewer than `limit` entries come back when fewer
// experts are warm. The caller deletes the slice with `allocator`.
residency_profile_top_experts :: proc(
	scores: []f32,
	layer_count, expert_count: int,
	limit: int,
	allocator := context.allocator,
) -> (top: []Expert_Heat, err: Residency_Profile_Error) {
	if !residency_profile_dims_valid(layer_count, expert_count) || len(scores) != layer_count * expert_count {
		return nil, .Invalid_Argument
	}
	capacity := min(max(limit, 0), len(scores))
	buffer, buf_err := make([]Expert_Heat, capacity, allocator)
	if buf_err != nil {
		return nil, .Out_Of_Memory
	}
	filled := 0
	for value, index in scores {
		if !profile_score_valid(value) || value == 0 || capacity == 0 {
			continue
		}
		if filled == capacity && value <= buffer[filled - 1].score {
			continue
		}
		slot := filled == capacity ? filled - 1 : filled
		if filled < capacity {
			filled += 1
		}
		for slot > 0 && buffer[slot - 1].score < value {
			buffer[slot] = buffer[slot - 1]
			slot -= 1
		}
		buffer[slot] = Expert_Heat {
			layer  = index / expert_count,
			expert = index % expert_count,
			score  = value,
		}
	}
	return buffer[:filled], .None
}

@(private)
residency_profile_marginals :: proc(profile: ^Residency_Profile, floor: int) -> []Expert_Heat {
	for score in profile.scores {
		if !profile_score_valid(score) {
			return nil
		}
	}
	before :: proc(left, right: Expert_Heat) -> bool {
		if left.score != right.score {
			return left.score > right.score
		}
		return left.layer < right.layer || (left.layer == right.layer && left.expert < right.expert)
	}
	width := profile.expert_count
	ranked, err := make([]Expert_Heat, profile.layer_count*(width-floor))
	if err != nil {
		return nil
	}
	row, row_err := make([]Expert_Heat, width)
	if row_err != nil {
		delete(ranked)
		return nil
	}
	defer delete(row)
	for layer in 0 ..< profile.layer_count {
		for &entry, expert in row {
			entry = {layer, expert, profile.scores[layer*width+expert]}
		}
		slice.sort_by(row, before)
		copy(ranked[layer*(width-floor):], row[floor:])
	}
	slice.sort_by(ranked, before)
	return ranked
}

// residency_profile_disk_cache_disabled reports whether TERNSHIFT_NO_DISK_CACHE=1
// (the pipeline-cache switch) also suppresses profile loads and saves.
residency_profile_disk_cache_disabled :: proc() -> bool {
	value, found := os.lookup_env("TERNSHIFT_NO_DISK_CACHE", context.temp_allocator)
	return found && value == "1"
}

// residency_preload_into_manager fills free slabs by marginal heat,
// prioritizing layers below the decode floor.
// Seeding alone only promotes an expert on its first routed access; preloading
// places it in a slab before token 1 (the caller uploads each newly placed
// expert). Returns the slabs filled. Invalid scores or a bad shape fill nothing.
// Placement is direct, bypassing the per-step promotion cap and hit threshold,
// which govern online routing.
residency_preload_into_manager :: proc(manager: ^Residency_Manager, scores: []f32) -> int {
	if manager == nil || len(manager.slab_for_expert) == 0 || len(manager.slabs) == 0 ||
		len(scores) != len(manager.access) {
		return 0
	}
	for value in scores {
		if !profile_score_valid(value) {
			return 0
		}
	}
	filled := 0
	for {
		best := residency_preload_candidate(manager, scores)
		if best < 0 {
			break
		}
		layer := best/manager.expert_count
		expert := best%manager.expert_count
		slab := residency_next_slab(manager, layer, expert)
		if slab < 0 || (len(manager.pools) == 0 && slab >= manager.total_slabs) {
			break
		}
		residency_place_expert(manager, slab, layer, expert)
		stat := &manager.access[best]
		if stat.hits == 0 {
			stat.hits = profile_hits_from_f32(scores[best])
			stat.decay_epoch = manager.step / RESIDENCY_DECAY_INTERVAL
		}
		stat.last_step = manager.step
		stat.demoted = false
		filled += 1
	}
	return filled
}

@(private)
residency_preload_candidate :: proc(manager: ^Residency_Manager, scores: []f32) -> int {
	floor := residency_decode_floor(manager)
	shared_space := residency_shared_space(manager, floor)
	best := -1
	best_value: f64
	best_below_floor := false
	for score, index in scores {
		if score <= 0 || manager.slab_for_expert[index] != -1 {
			continue
		}
		layer := index / manager.expert_count
		if !residency_has_open_slot(manager, layer, index%manager.expert_count) {
			continue
		}
		below_floor := manager.decode_layers[layer].protected_slabs < floor
		if !below_floor && !shared_space {
			continue
		}
		value := f64(score)/residency_rank_bytes(manager, layer, index%manager.expert_count)
		if (below_floor && !best_below_floor) || (below_floor == best_below_floor && value > best_value) {
			best = index
			best_value = value
			best_below_floor = below_floor
		}
	}
	return best
}

@(private)
residency_has_open_slot :: proc(manager: ^Residency_Manager, layer, expert: int) -> bool {
	if len(manager.pools) > 0 {
		class := residency_expert_class(manager, layer, expert)
		if class < 0 || class >= len(manager.pools) {
			return false
		}
		pool := manager.pools[class]
		if pool.count <= 0 {
			return false
		}
		slab := residency_next_slab(manager, layer, expert)
		return slab >= 0 && slab < pool.first+pool.count
	}
	capacity := min(manager.total_slabs, len(manager.slabs))
	return residency_next_slab(manager, layer, expert) < capacity
}

// residency_profile_dims_valid rejects empty and oversized tables.
@(private = "file")
residency_profile_dims_valid :: proc(layer_count, expert_count: int) -> bool {
	if layer_count <= 0 || expert_count <= 0 {
		return false
	}
	if layer_count > RESIDENCY_PROFILE_MAX_EXPERTS / expert_count {
		return false
	}
	return layer_count * expert_count <= RESIDENCY_PROFILE_MAX_EXPERTS
}

@(private = "file")
profile_score_valid :: proc(value: f32) -> bool {
	return !math.is_nan(value) && !math.is_inf(value) && value >= 0
}

@(private = "file")
profile_hits_from_f32 :: proc(value: f32) -> u32 {
	if value <= 0 {
		return 0
	}
	if value >= f32(max(u32)) {
		return max(u32)
	}
	return u32(value + 0.5)
}

@(private = "file")
profile_sat_add :: proc(a, b: u64) -> u64 {
	if b > max(u64) - a {
		return max(u64)
	}
	return a + b
}

@(private = "file")
profile_fnv_offset :: u64(14695981039346656037)

@(private = "file")
profile_fnv_bytes :: proc(hash: u64, data: []u8) -> u64 {
	h := hash
	for b in data {
		h = (h ~ u64(b)) * 1099511628211
	}
	return h
}

@(private = "file")
profile_fnv_u64 :: proc(hash: u64, value: u64) -> u64 {
	bytes: [8]u8
	profile_put_u64(bytes[:], value)
	return profile_fnv_bytes(hash, bytes[:])
}

@(private = "file")
profile_put_u32 :: proc(dst: []u8, value: u32) {
	dst[0] = u8(value)
	dst[1] = u8(value >> 8)
	dst[2] = u8(value >> 16)
	dst[3] = u8(value >> 24)
}

@(private = "file")
profile_put_u64 :: proc(dst: []u8, value: u64) {
	for i in 0 ..< 8 {
		dst[i] = u8(value >> (uint(i) * 8))
	}
}

@(private = "file")
profile_get_u32 :: proc(src: []u8) -> u32 {
	return u32(src[0]) | u32(src[1]) << 8 | u32(src[2]) << 16 | u32(src[3]) << 24
}

@(private = "file")
profile_get_u64 :: proc(src: []u8) -> u64 {
	value: u64
	for i in 0 ..< 8 {
		value |= u64(src[i]) << (uint(i) * 8)
	}
	return value
}
