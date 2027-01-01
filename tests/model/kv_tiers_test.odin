package model

import "core:os"
import "core:slice"
import "core:sync"
import "core:testing"

@(private = "file")
BLOCK :: 4

// The payload of a test entry is its last token, repeated.
@(private = "file")
put :: proc(tiers: ^KV_Tiers, tokens: []i32, kind: KV_Entry_Kind, size := 64) -> u128 {
	first := (len(tokens)-1)/BLOCK*BLOCK
	parent := kv_tiers_block_key(tiers, tokens, first/BLOCK)
	write, ok := kv_tiers_reserve(tiers, parent, kind, first, tokens[first:], size)
	assert(ok)
	slice.fill(write.payload, u8(tokens[len(tokens)-1]))
	key := write.entry.key
	kv_tiers_commit(tiers, write)
	return key
}

@(private = "file")
put_session :: proc(tiers: ^KV_Tiers, tokens: []i32, kind := KV_Entry_Kind.State) {
	for end := BLOCK; end < len(tokens); end += BLOCK {
		put(tiers, tokens[:end], .Rows)
	}
	put(tiers, tokens, kind)
}

@(private = "file")
expect_payload :: proc(t: ^testing.T, tiers: ^KV_Tiers, key: u128, value: i32, loc := #caller_location) {
	payload := kv_tiers_acquire(tiers, key)
	if testing.expect(t, payload != nil, "the entry must load", loc = loc) {
		testing.expect(t, slice.all_of(payload, u8(value)), "the payload must not change", loc = loc)
		kv_tiers_release(tiers, key)
	}
}

// A session is found again after a restart, by the longest saved start of a prompt, and
// only for the same model and layout.
@(test)
kv_tiers_survive_a_restart :: proc(t: ^testing.T) {
	dir := profile_test_dir(t, "kv")
	defer os.remove_all(dir)
	tokens := [?]i32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
	tiers: KV_Tiers
	if !testing.expect(t, kv_tiers_open(&tiers, 7, 1 << 20, 1 << 20, dir, BLOCK)) {
		return
	}
	put_session(&tiers, tokens[:6])
	put_session(&tiers, tokens[:], .Prompt)
	kv_tiers_close(&tiers)

	files, _ := os.read_directory_by_path(dir, -1, context.temp_allocator)
	testing.expect_value(t, len(files), 4)
	for file in files {
		testing.expect_value(t, file.mode, os.Permissions{.Read_User, .Write_User})
	}

	testing.expect(t, kv_tiers_open(&tiers, 7, 0, 1 << 20, dir, BLOCK))
	longer := [?]i32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}
	match := kv_tiers_find(&tiers, longer[:], context.temp_allocator)
	testing.expect_value(t, match.pos, 11)
	if testing.expect_value(t, len(match.blocks), 2) {
		kv_tiers_prefetch(&tiers, match.blocks)
		expect_payload(t, &tiers, match.blocks[0], 4)
		expect_payload(t, &tiers, match.blocks[1], 8)
		expect_payload(t, &tiers, match.state, 11)
	}
	// Only a state with logits answers a prompt that ends where it ends.
	testing.expect_value(t, kv_tiers_find(&tiers, tokens[:], context.temp_allocator).pos, 11)
	testing.expect_value(t, kv_tiers_find(&tiers, tokens[:6], context.temp_allocator).pos, 0)
	// A prompt that changes in the second block uses the state before the change.
	branch := [?]i32{1, 2, 3, 4, 5, 6, 99, 8, 9, 10}
	testing.expect_value(t, kv_tiers_find(&tiers, branch[:], context.temp_allocator).pos, 6)
	testing.expect(t, slice.equal(kv_tiers_continuation(&tiers, branch[:], context.temp_allocator), tokens[:]))
	kv_tiers_close(&tiers)

	testing.expect(t, kv_tiers_open(&tiers, 8, 0, 1 << 20, dir, BLOCK))
	testing.expect_value(t, kv_tiers_find(&tiers, longer[:], context.temp_allocator).pos, 0)
	kv_tiers_close(&tiers)
}

// A file that a crash or the disk damaged is not used, and the search then gives
// what remains.
@(test)
kv_tiers_reject_a_damaged_file :: proc(t: ^testing.T) {
	dir := profile_test_dir(t, "kv-damage")
	defer os.remove_all(dir)
	tokens := [?]i32{1, 2, 3, 4, 5, 6, 7}
	tiers: KV_Tiers
	if !testing.expect(t, kv_tiers_open(&tiers, 7, 0, 1 << 20, dir, BLOCK)) {
		return
	}
	put_session(&tiers, tokens[:6])
	put_session(&tiers, tokens[:])
	kv_tiers_wait(&tiers)
	match := kv_tiers_find(&tiers, {1, 2, 3, 4, 5, 6, 7, 8}, context.temp_allocator)
	testing.expect_value(t, match.pos, 7)
	path := kv_path(&tiers, match.state)
	data, _ := os.read_entire_file(path, context.temp_allocator)
	data[len(data)-1] ~= 1
	profile_test_write_bytes(t, path, data)
	testing.expect(t, kv_tiers_acquire(&tiers, match.state) == nil)
	testing.expect_value(t, kv_tiers_find(&tiers, {1, 2, 3, 4, 5, 6, 7, 8}, context.temp_allocator).pos, 6)
	kv_tiers_wait(&tiers)
	testing.expect(t, !os.exists(path))
	kv_tiers_close(&tiers)
}

// Both tiers stay in their budgets. The session that was not used for the longest time
// goes first, and from its end, so what remains can still be used.
@(test)
kv_tiers_stay_in_their_budgets :: proc(t: ^testing.T) {
	dir := profile_test_dir(t, "kv-budget")
	defer os.remove_all(dir)
	first := [?]i32{1, 2, 3, 4, 5, 6, 7, 8, 9}
	second := [?]i32{20, 21, 22, 23, 24, 25, 26, 27, 28}
	tiers: KV_Tiers
	// An entry of 64 bytes of payload has 192 bytes: room for five.
	if !testing.expect(t, kv_tiers_open(&tiers, 7, 2*192, 5*192, dir, BLOCK)) {
		return
	}
	defer kv_tiers_close(&tiers)
	put_session(&tiers, first[:2])
	put_session(&tiers, first[:])
	kv_tiers_wait(&tiers)
	put_session(&tiers, second[:])
	kv_tiers_wait(&tiers)
	if sync.guard(&tiers.lock) {
		testing.expect(t, tiers.ram_bytes <= tiers.ram_budget)
	}
	files, _ := os.read_directory_by_path(dir, -1, context.temp_allocator)
	testing.expect_value(t, len(files), 5)
	testing.expect_value(t, kv_tiers_find(&tiers, {20, 21, 22, 23, 24, 25, 26, 27, 28, 1}, context.temp_allocator).pos, 9)
	match := kv_tiers_find(&tiers, {1, 2, 3, 4, 5, 6, 7, 8, 9, 1}, context.temp_allocator)
	testing.expect_value(t, match.pos, 0)

	// One long session keeps a bounded number of states, with its first one.
	ram: KV_Tiers
	testing.expect(t, kv_tiers_open(&ram, 7, 1 << 20, 0, "", BLOCK))
	defer kv_tiers_close(&ram)
	long: [80]i32
	for &token, index in long {
		token = i32(index%50)
	}
	for end in 2 ..= len(long) {
		put(&ram, long[:end], end%BLOCK == 0 ? .Rows : .State)
	}
	states := 0
	for _, entry in ram.entries {
		states += int(entry.kind != .Rows)
	}
	testing.expect_value(t, states, KV_TIER_CHAIN_STATES)
	testing.expect_value(t, kv_tiers_find(&ram, long[:4], context.temp_allocator).pos, 2)
}
