package model

import "base:runtime"
import "core:fmt"
import "core:hash/xxhash"
import "core:mem"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:sync"
import "core:sys/posix"
import "core:thread"
import "core:time"
import tracy "../tracy"

// KV_Tiers keeps the state of past prompts below VRAM: in RAM, and on the SSD, where
// it survives the process. It does not know the engine: an entry is a byte image
// that the adapter of an engine fills and reads (`qwen4_kv_tiers.odin`).
//
// There are two kinds of entry. A block (`Rows`) has the cache rows of
// `block_tokens` positions. It never changes, so it is written one time and all the
// prompts with the same start use it. A state (`State`, `Prompt`) has what an engine
// cannot rewind, such as recurrent layers, and the rows after the last block.
//
// The key of an entry is the hash of its tokens and of the key of the block before
// it, thus a key names all the tokens from position 0. The first key, `root`, names
// the model file, the cache format and the layout: a file of another root is never
// read. The search compares the tokens also, not only the hash.
//
// One worker thread writes, reads and removes the files. The engine thread only
// copies bytes to RAM. A full write queue refuses new entries, which the caller
// offers again later: the engine never waits for the SSD to save.
//
// Sources: the hash chain of blocks is from the prefix cache of vLLM
// (https://docs.vllm.ai/en/latest/design/prefix_caching/); the RAM and storage tiers
// with write-through are from SGLang HiCache
// (https://lmsys.org/blog/2025-09-10-sglang-hicache/); recurrent states at the ends
// of requests are from Marconi (https://arxiv.org/abs/2411.19379); the RAM budget is
// like `--cache-ram` of llama.cpp (https://github.com/ggml-org/llama.cpp/pull/16391).
// No code is copied.

KV_TIER_MAGIC :: [4]u8{'T', 'S', 'K', 'V'}
KV_TIER_VERSION :: 1
KV_TIER_EXTENSION :: ".tskv"
KV_TIER_BLOCK_TOKENS :: 1024

// KV_TIER_CHAIN_STATES is how many states one sequence of tokens keeps.
KV_TIER_CHAIN_STATES :: 8

// KV_TIER_QUEUE_BYTES is the most that waits in RAM for the SSD, above the budget.
KV_TIER_QUEUE_BYTES :: 768 * mem.Megabyte

// KV_TIER_DISK_SHARE is the part, 1/N, of the space that the cache may fill of what it
// has now and what the file system has free.
KV_TIER_DISK_SHARE :: 4

@(private)
KV_TIER_MAX_TOKENS :: 1 << 16

@(private)
KV_TIER_ALIGN :: 64

KV_Entry_Kind :: enum u8 {
	Rows,
	State,
	// Prompt is a state with the logits of its last token: it can also answer a
	// prompt that ends there.
	Prompt,
}

// KV_Entry_Header starts each file. The tokens follow it, then, at a multiple of
// KV_TIER_ALIGN, the payload. `checksum` covers the tokens and the payload.
KV_Entry_Header :: struct {
	magic:           [4]u8,
	version:         u32le,
	kind:            u32le,
	first:           u32le,
	end:             u32le,
	reserved:        u32le,
	root:            [2]u64le,
	parent:          [2]u64le,
	key:             [2]u64le,
	payload:         u64le,
	checksum:        u64le,
	header_checksum: u64le,
}
#assert(size_of(KV_Entry_Header) == 96)

KV_Entry :: struct {
	key, parent: u128,
	kind:        KV_Entry_Kind,
	// The entry covers the positions first ..< end.
	first, end:  int,
	tokens:      []i32,
	bytes:       int,
	// image is the whole file. It is nil when the entry is only on the SSD.
	image:       []u8,
	on_disk:     bool,
	writing:     bool,
	loading:     bool,
	pins:        int,
	// used is the time of the last use, in nanoseconds since 1970. An entry is
	// never newer than the block before it.
	used:        i64,
}

@(private)
KV_Job_Op :: enum u8 {
	Write,
	Load,
	Remove,
	Touch,
}

@(private)
KV_Job :: struct {
	op:  KV_Job_Op,
	key: u128,
}

KV_Tiers :: struct {
	allocator:    mem.Allocator,
	root:         u128,
	block_tokens: int,
	dir:          string,
	ram_budget:   int,
	disk_budget:  u64,
	lock:         sync.Mutex,
	work, done:   sync.Cond,
	worker:       ^thread.Thread,
	jobs:         [dynamic]KV_Job,
	entries:      map[u128]^KV_Entry,
	ram_bytes:    int,
	queued_bytes: int,
	scanned:      bool,
	stop:         bool,
}

// KV_Match is the longest saved state that starts a prompt.
KV_Match :: struct {
	pos:    int,
	kind:   KV_Entry_Kind,
	state:  u128,
	blocks: []u128,
}

// KV_Write is an entry that the caller fills before kv_tiers_commit.
KV_Write :: struct {
	entry:   ^KV_Entry,
	payload: []u8,
}

// kv_tiers_open starts the cache. `dir` is the directory of the files; with "" or a
// `disk_budget` of 0 there is no SSD tier. It reports false when both tiers are off.
kv_tiers_open :: proc(
	tiers: ^KV_Tiers, root: u128, ram_budget: int, disk_budget: u64, dir: string,
	block_tokens := KV_TIER_BLOCK_TOKENS, allocator := context.allocator,
) -> bool {
	tiers^ = {
		allocator    = allocator,
		root         = root,
		block_tokens = block_tokens,
		ram_budget   = ram_budget,
		disk_budget  = disk_budget,
	}
	if disk_budget > 0 && dir != "" && kv_private_dir(dir) {
		tiers.dir = strings.clone(dir, allocator)
	} else {
		tiers.disk_budget = 0
	}
	if ram_budget <= 0 && tiers.disk_budget == 0 {
		return false
	}
	tiers.jobs.allocator = allocator
	tiers.entries.allocator = allocator
	tiers.worker = thread.create_and_start_with_data(tiers, kv_tiers_worker)
	if tiers.worker == nil {
		delete(tiers.dir, allocator)
		tiers^ = {}
		return false
	}
	return true
}

// kv_tiers_close writes what waits in the queue and frees the cache.
kv_tiers_close :: proc(tiers: ^KV_Tiers) {
	if tiers.worker == nil {
		return
	}
	sync.lock(&tiers.lock)
	tiers.stop = true
	sync.cond_broadcast(&tiers.work)
	sync.unlock(&tiers.lock)
	thread.join(tiers.worker)
	thread.destroy(tiers.worker)
	for _, entry in tiers.entries {
		kv_entry_free(tiers, entry)
	}
	delete(tiers.entries)
	delete(tiers.jobs)
	delete(tiers.dir, tiers.allocator)
	tiers^ = {}
}

// kv_tiers_wait returns when the worker has nothing to do.
kv_tiers_wait :: proc(tiers: ^KV_Tiers) {
	sync.guard(&tiers.lock)
	for !tiers.scanned || len(tiers.jobs) > 0 {
		sync.cond_wait(&tiers.done, &tiers.lock)
	}
}

// kv_tiers_key is the key of the tokens that follow the block `parent`.
kv_tiers_key :: proc(parent: u128, kind: KV_Entry_Kind, tokens: []i32) -> u128 {
	seed := parent
	salt := [3]u64{u64(seed), u64(seed >> 64), u64(kind != .Rows)}
	head := xxhash.XXH3_128(slice.to_bytes(salt[:]))
	return xxhash.XXH3_128(slice.to_bytes(tokens), u64(head)) ~ (head >> 64)
}

// kv_tiers_block_key is the key of the last of `blocks` whole blocks of `tokens`.
kv_tiers_block_key :: proc(tiers: ^KV_Tiers, tokens: []i32, blocks: int) -> u128 {
	key := tiers.root
	for block in 0 ..< blocks {
		key = kv_tiers_key(key, .Rows, tokens[block*tiers.block_tokens:][:tiers.block_tokens])
	}
	return key
}

// kv_tiers_has reports whether the entry is in a tier.
kv_tiers_has :: proc(tiers: ^KV_Tiers, key: u128) -> bool {
	sync.guard(&tiers.lock)
	kv_wait_scan(tiers)
	return key in tiers.entries
}

// kv_tiers_reserve makes an entry of `payload_bytes` for `tokens`, which start at
// position `first` after the block `parent`. It fails when the SSD is too far behind.
kv_tiers_reserve :: proc(
	tiers: ^KV_Tiers, parent: u128, kind: KV_Entry_Kind, first: int, tokens: []i32, payload_bytes: int,
) -> (write: KV_Write, ok: bool) {
	start := kv_payload_offset(len(tokens))
	bytes := start + payload_bytes
	if sync.guard(&tiers.lock) {
		if tiers.queued_bytes > 0 && tiers.queued_bytes+bytes > KV_TIER_QUEUE_BYTES {
			return {}, false
		}
	}
	image, image_err := mem.make_aligned([]u8, bytes, KV_TIER_ALIGN, tiers.allocator)
	if image_err != nil {
		return {}, false
	}
	entry, entry_err := new(KV_Entry, tiers.allocator)
	if entry_err != nil {
		delete(image, tiers.allocator)
		return {}, false
	}
	entry^ = {
		key    = kv_tiers_key(parent, kind, tokens),
		parent = parent,
		kind   = kind,
		first  = first,
		end    = first+len(tokens),
		bytes  = bytes,
		image  = image,
		tokens = slice.clone(tokens, tiers.allocator),
	}
	copy(image[size_of(KV_Entry_Header):], slice.to_bytes(tokens))
	return {entry, image[start:]}, true
}

// kv_tiers_discard drops an entry that the caller could not fill.
kv_tiers_discard :: proc(tiers: ^KV_Tiers, write: KV_Write) {
	kv_entry_free(tiers, write.entry)
}

// kv_tiers_commit puts a filled entry in the RAM tier and in the write queue.
kv_tiers_commit :: proc(tiers: ^KV_Tiers, write: KV_Write) {
	entry := write.entry
	sync.guard(&tiers.lock)
	kv_wait_scan(tiers)
	if entry.key in tiers.entries {
		kv_entry_free(tiers, entry)
		return
	}
	tiers.entries[entry.key] = entry
	tiers.ram_bytes += entry.bytes
	if tiers.disk_budget > 0 {
		entry.writing = true
		tiers.queued_bytes += entry.bytes
		append(&tiers.jobs, KV_Job{.Write, entry.key})
	}
	kv_touch(tiers, entry)
	if entry.kind != .Rows {
		kv_thin_states(tiers, entry)
	}
	kv_trim_ram(tiers)
	sync.cond_signal(&tiers.work)
}

// kv_tiers_find returns the longest saved state that starts `tokens`, with its
// blocks. `blocks` uses `allocator`.
kv_tiers_find :: proc(tiers: ^KV_Tiers, tokens: []i32, allocator := context.allocator) -> (match: KV_Match) {
	tracy.zone("kv_tier.find")
	sync.guard(&tiers.lock)
	kv_wait_scan(tiers)
	blocks := kv_matching_blocks(tiers, tokens, allocator)
	for key, entry in tiers.entries {
		if entry.kind == .Rows || entry.end <= match.pos || entry.end > len(tokens) ||
		   entry.end == len(tokens) && entry.kind != .Prompt {
			continue
		}
		depth := entry.first/tiers.block_tokens
		parent := depth == 0 ? tiers.root : depth <= len(blocks) ? blocks[depth-1] : 0
		if entry.parent == parent && slice.equal(entry.tokens, tokens[entry.first:entry.end]) {
			match = {entry.end, entry.kind, key, blocks[:depth]}
		}
	}
	return
}

// kv_tiers_continuation returns the saved tokens that start as `tokens` does and go on
// with what was used last. The caller can find in it the tokens of an answer that
// came back as text. It is nil when nothing starts as `tokens` does.
kv_tiers_continuation :: proc(tiers: ^KV_Tiers, tokens: []i32, allocator := context.allocator) -> []i32 {
	sync.guard(&tiers.lock)
	kv_wait_scan(tiers)
	blocks := kv_matching_blocks(tiers, tokens, context.temp_allocator)
	parent := len(blocks) > 0 ? blocks[len(blocks)-1] : tiers.root
	result := make([dynamic]i32, allocator)
	append(&result, ..tokens[:len(blocks)*tiers.block_tokens])
	for {
		best: ^KV_Entry
		for _, entry in tiers.entries {
			if entry.parent != parent || entry.first != len(result) {
				continue
			}
			if best == nil || entry.used > best.used || entry.used == best.used && entry.end > best.end {
				best = entry
			}
		}
		if best == nil {
			break
		}
		append(&result, ..best.tokens)
		if best.kind != .Rows {
			break
		}
		parent = best.key
	}
	if len(result) == 0 {
		delete(result)
		return nil
	}
	return result[:]
}

// kv_tiers_prefetch starts to read entries from the SSD.
kv_tiers_prefetch :: proc(tiers: ^KV_Tiers, keys: []u128) {
	sync.guard(&tiers.lock)
	#reverse for key in keys {
		kv_request_load(tiers, tiers.entries[key] or_else nil)
	}
}

// kv_tiers_acquire returns the payload of an entry and holds it in RAM until
// kv_tiers_release. It waits for the SSD. It is nil when the entry is gone or bad.
kv_tiers_acquire :: proc(tiers: ^KV_Tiers, key: u128) -> []u8 {
	sync.guard(&tiers.lock)
	entry := tiers.entries[key] or_else nil
	if entry == nil {
		return nil
	}
	entry.pins += 1
	if entry.image == nil {
		tracy.zone("kv_tier.wait")
		kv_request_load(tiers, entry)
		for entry.loading {
			sync.cond_wait(&tiers.done, &tiers.lock)
		}
	}
	if entry.image == nil {
		entry.pins -= 1
		kv_drop(tiers, entry)
		return nil
	}
	return entry.image[kv_payload_offset(len(entry.tokens)):]
}

kv_tiers_release :: proc(tiers: ^KV_Tiers, key: u128) {
	sync.guard(&tiers.lock)
	if entry := tiers.entries[key] or_else nil; entry != nil {
		entry.pins -= 1
		kv_trim_ram(tiers)
	}
}

// kv_tiers_touch marks an entry and all the blocks before it as used now.
kv_tiers_touch :: proc(tiers: ^KV_Tiers, key: u128) {
	sync.guard(&tiers.lock)
	if entry := tiers.entries[key] or_else nil; entry != nil {
		kv_touch(tiers, entry)
		if tiers.disk_budget > 0 {
			append(&tiers.jobs, KV_Job{.Touch, key})
			sync.cond_signal(&tiers.work)
		}
	}
}

// The procedures below need the lock, except where a comment says otherwise.

@(private)
kv_wait_scan :: proc(tiers: ^KV_Tiers) {
	for !tiers.scanned {
		sync.cond_wait(&tiers.done, &tiers.lock)
	}
}

@(private)
kv_matching_blocks :: proc(tiers: ^KV_Tiers, tokens: []i32, allocator: mem.Allocator) -> []u128 {
	blocks := make([dynamic]u128, allocator)
	key := tiers.root
	for first := 0; first+tiers.block_tokens <= len(tokens); first += tiers.block_tokens {
		part := tokens[first:][:tiers.block_tokens]
		key = kv_tiers_key(key, .Rows, part)
		entry := tiers.entries[key] or_else nil
		if entry == nil || entry.first != first || !slice.equal(entry.tokens, part) {
			break
		}
		append(&blocks, key)
	}
	return blocks[:]
}

@(private)
kv_request_load :: proc(tiers: ^KV_Tiers, entry: ^KV_Entry) {
	if entry == nil || entry.image != nil || entry.loading || !entry.on_disk {
		return
	}
	entry.loading = true
	// A read goes before the writes that wait.
	inject_at(&tiers.jobs, 0, KV_Job{.Load, entry.key})
	sync.cond_signal(&tiers.work)
}

@(private)
kv_touch :: proc(tiers: ^KV_Tiers, entry: ^KV_Entry) {
	now := time.to_unix_nanoseconds(time.now())
	for at := entry; at != nil; at = tiers.entries[at.parent] or_else nil {
		at.used = now
	}
}

@(private)
kv_entry_free :: proc(tiers: ^KV_Tiers, entry: ^KV_Entry) {
	delete(entry.image, tiers.allocator)
	delete(entry.tokens, tiers.allocator)
	free(entry, tiers.allocator)
}

// kv_drop removes an entry from the cache. An entry in use stays.
@(private)
kv_drop :: proc(tiers: ^KV_Tiers, entry: ^KV_Entry) -> bool {
	if entry.pins > 0 || entry.writing || entry.loading {
		return false
	}
	if entry.image != nil {
		tiers.ram_bytes -= entry.bytes
	}
	if entry.on_disk {
		append(&tiers.jobs, KV_Job{.Remove, entry.key})
		sync.cond_signal(&tiers.work)
	}
	delete_key(&tiers.entries, entry.key)
	kv_entry_free(tiers, entry)
	return true
}

// kv_trim_ram takes the entries that were not used for the longest time out of RAM.
// The end of a sequence goes before its start.
@(private)
kv_trim_ram :: proc(tiers: ^KV_Tiers) {
	for tiers.ram_bytes > tiers.ram_budget {
		oldest: ^KV_Entry
		for _, entry in tiers.entries {
			if entry.image == nil || entry.pins > 0 || entry.writing {
				continue
			}
			if oldest == nil || entry.used < oldest.used || entry.used == oldest.used && entry.end > oldest.end {
				oldest = entry
			}
		}
		if oldest == nil {
			return
		}
		if oldest.on_disk {
			delete(oldest.image, tiers.allocator)
			oldest.image = nil
			tiers.ram_bytes -= oldest.bytes
		} else {
			kv_drop(tiers, oldest)
		}
	}
}

// kv_thin_states keeps KV_TIER_CHAIN_STATES states of the sequence that ends with
// `last`. It drops the state whose neighbours are closest, but not the first one, which
// other prompts can share, and not the two newest ones.
@(private)
kv_thin_states :: proc(tiers: ^KV_Tiers, last: ^KV_Entry) {
	// The parts of the sequence, from the last one to the first one.
	parts := make([dynamic]^KV_Entry, context.temp_allocator)
	for at := last; at != nil; at = tiers.entries[at.parent] or_else nil {
		append(&parts, at)
	}
	states := make([dynamic]^KV_Entry, context.temp_allocator)
	for _, entry in tiers.entries {
		if entry.kind == .Rows || entry.end > last.end {
			continue
		}
		for part in parts {
			if part.parent == entry.parent && len(part.tokens) >= len(entry.tokens) &&
			   slice.equal(part.tokens[:len(entry.tokens)], entry.tokens) {
				append(&states, entry)
				break
			}
		}
	}
	slice.sort_by(states[:], proc(a, b: ^KV_Entry) -> bool {return a.end < b.end})
	for len(states) > KV_TIER_CHAIN_STATES {
		drop, gap := 1, max(int)
		for index in 1 ..< len(states)-2 {
			if width := states[index+1].end-states[index-1].end; width < gap {
				drop, gap = index, width
			}
		}
		kv_drop(tiers, states[drop])
		ordered_remove(&states, drop)
	}
}

@(private)
kv_payload_offset :: proc(tokens: int) -> int {
	return mem.align_forward_int(size_of(KV_Entry_Header)+tokens*size_of(i32), KV_TIER_ALIGN)
}

@(private)
kv_split :: proc(key: u128) -> [2]u64le {
	return {u64le(key), u64le(key >> 64)}
}

@(private)
kv_join :: proc(key: [2]u64le) -> u128 {
	return u128(key[0]) | u128(key[1]) << 64
}

@(private)
kv_header_checksum :: proc(header: ^KV_Entry_Header) -> u64le {
	return u64le(xxhash.XXH3_64(mem.ptr_to_bytes(header)[:offset_of(KV_Entry_Header, header_checksum)]))
}

// kv_path needs no lock. It uses the temporary allocator.
@(private)
kv_path :: proc(tiers: ^KV_Tiers, key: u128) -> string {
	return fmt.tprintf("%s/%016x%016x%s", tiers.dir, u64(key >> 64), u64(key), KV_TIER_EXTENSION)
}

// kv_private_dir makes a directory that only the user can read: the files contain
// prompts. It needs no lock.
@(private)
kv_private_dir :: proc(dir: string) -> bool {
	private := os.Permissions{.Read_User, .Write_User, .Execute_User}
	if err := os.make_directory_all(dir, private); err != nil && err != os.General_Error.Exist {
		return false
	}
	return os.change_mode(dir, private) == nil
}

@(private)
kv_tiers_worker :: proc(data: rawptr) {
	tiers := (^KV_Tiers)(data)
	when tracy.ENABLED {
		tracy.thread_name("kv_tier.worker")
	}
	defer runtime.default_temp_allocator_destroy((^runtime.Default_Temp_Allocator)(context.temp_allocator.data))
	if tiers.disk_budget > 0 {
		kv_scan(tiers)
	}
	sync.guard(&tiers.lock)
	tiers.scanned = true
	sync.cond_broadcast(&tiers.done)
	for {
		for len(tiers.jobs) == 0 && !tiers.stop {
			sync.cond_wait(&tiers.work, &tiers.lock)
		}
		if len(tiers.jobs) == 0 {
			return
		}
		// The job stays in the queue until its end, for kv_tiers_wait.
		job := tiers.jobs[0]
		entry := tiers.entries[job.key] or_else nil
		switch job.op {
		case .Write:
			kv_run_write(tiers, entry)
		case .Load:
			kv_run_load(tiers, entry)
		case .Touch:
			kv_run_touch(tiers, entry)
		case .Remove:
			if entry == nil || !entry.on_disk {
				os.remove(kv_path(tiers, job.key))
			}
		}
		for queued, index in tiers.jobs {
			if queued == job {
				ordered_remove(&tiers.jobs, index)
				break
			}
		}
		sync.cond_broadcast(&tiers.done)
		free_all(context.temp_allocator)
	}
}

// kv_run_write releases the lock while it writes. `writing` keeps the entry alive.
@(private)
kv_run_write :: proc(tiers: ^KV_Tiers, entry: ^KV_Entry) {
	if entry == nil || !entry.writing {
		return
	}
	mtime := kv_mtime(entry)
	sync.unlock(&tiers.lock)
	saved := false
	{
		zone := tracy.zone("io.kv_write")
		tracy.zone_bytes(zone, u64(entry.bytes))
		header := (^KV_Entry_Header)(raw_data(entry.image))
		header^ = {
			magic    = KV_TIER_MAGIC,
			version  = KV_TIER_VERSION,
			kind     = u32le(entry.kind),
			first    = u32le(entry.first),
			end      = u32le(entry.end),
			root     = kv_split(tiers.root),
			parent   = kv_split(entry.parent),
			key      = kv_split(entry.key),
			payload  = u64le(entry.bytes-kv_payload_offset(len(entry.tokens))),
			checksum = u64le(xxhash.XXH3_64(entry.image[size_of(KV_Entry_Header):])),
		}
		header.header_checksum = kv_header_checksum(header)
		kv_trim_disk(tiers, u64(entry.bytes))
		saved = tier_file_save_atomic(
			kv_path(tiers, entry.key), {entry.image}, {.Read_User, .Write_User}, mtime, drop_cache = true,
		) == .None
	}
	sync.lock(&tiers.lock)
	entry.writing = false
	entry.on_disk = saved
	tiers.queued_bytes -= entry.bytes
	// The blocks before it must not look older than it.
	kv_run_touch(tiers, entry)
	kv_trim_ram(tiers)
}

// kv_run_load releases the lock while it reads. `loading` keeps the entry alive.
@(private)
kv_run_load :: proc(tiers: ^KV_Tiers, entry: ^KV_Entry) {
	if entry == nil || !entry.loading {
		return
	}
	sync.unlock(&tiers.lock)
	image: []u8
	{
		zone := tracy.zone("io.kv_read")
		tracy.zone_bytes(zone, u64(entry.bytes))
		image = kv_read_image(tiers, entry)
	}
	sync.lock(&tiers.lock)
	entry.loading = false
	if image == nil {
		// The file is gone or bad: the waiter drops the entry, or the next search.
		entry.on_disk = false
		os.remove(kv_path(tiers, entry.key))
		kv_drop(tiers, entry)
		return
	}
	entry.image = image
	tiers.ram_bytes += entry.bytes
}

@(private)
kv_read_image :: proc(tiers: ^KV_Tiers, entry: ^KV_Entry) -> []u8 {
	file, open_err := os.open(kv_path(tiers, entry.key))
	if open_err != nil {
		return nil
	}
	defer os.close(file)
	image, image_err := mem.make_aligned([]u8, entry.bytes, KV_TIER_ALIGN, tiers.allocator)
	if image_err != nil {
		return nil
	}
	count, _ := os.read_full(file, image)
	tier_file_drop_cache(os.fd(file))
	trace_read_bytes(u64(count))
	header := (^KV_Entry_Header)(raw_data(image))
	body := image[size_of(KV_Entry_Header):]
	if count != len(image) || !kv_header_ok(tiers, header, i64(len(image))) || kv_join(header.key) != entry.key ||
	   u64(header.checksum) != xxhash.XXH3_64(body) ||
	   !slice.equal(slice.reinterpret([]i32, body[:len(entry.tokens)*size_of(i32)]), entry.tokens) {
		delete(image, tiers.allocator)
		return nil
	}
	return image
}

@(private)
kv_header_ok :: proc(tiers: ^KV_Tiers, header: ^KV_Entry_Header, size: i64) -> bool {
	tokens := int(header.end)-int(header.first)
	return header.magic == KV_TIER_MAGIC && header.version == KV_TIER_VERSION &&
		header.header_checksum == kv_header_checksum(header) && kv_join(header.root) == tiers.root &&
		header.kind <= u32le(max(KV_Entry_Kind)) && tokens > 0 && tokens <= KV_TIER_MAX_TOKENS &&
		u64(size) == u64(kv_payload_offset(tokens))+u64(header.payload)
}

// kv_mtime gives the start of a sequence a later time than its end, so that the
// oldest files are always ends, also for another process.
@(private)
kv_mtime :: proc(entry: ^KV_Entry) -> time.Time {
	return time.from_nanoseconds(entry.used-i64(entry.end))
}

@(private)
kv_run_touch :: proc(tiers: ^KV_Tiers, entry: ^KV_Entry) {
	File_Time :: struct {
		key:   u128,
		mtime: time.Time,
	}
	files := make([dynamic]File_Time, context.temp_allocator)
	for at := entry; at != nil; at = tiers.entries[at.parent] or_else nil {
		if at.on_disk {
			append(&files, File_Time{at.key, kv_mtime(at)})
		}
	}
	sync.unlock(&tiers.lock)
	for file in files {
		_ = os.change_times(kv_path(tiers, file.key), file.mtime, file.mtime)
	}
	sync.lock(&tiers.lock)
}

// kv_scan lists the files of this root. It runs before any other use of the cache.
@(private)
kv_scan :: proc(tiers: ^KV_Tiers) {
	tracy.zone("kv_tier.scan")
	files, err := os.read_directory_by_path(tiers.dir, -1, context.temp_allocator)
	if err != nil {
		return
	}
	for info in files {
		if strings.contains(info.name, TIER_FILE_TEMP_MARK) {
			// A process that stopped in a write left it, if no process writes it now.
			if time.since(info.modification_time) > time.Hour {
				os.remove(info.fullpath)
			}
			continue
		}
		key, is_entry := kv_name_key(info.name)
		if !is_entry {
			continue
		}
		file, open_err := os.open(info.fullpath)
		if open_err != nil {
			continue
		}
		defer os.close(file)
		header: KV_Entry_Header
		if count, _ := os.read_at(file, mem.ptr_to_bytes(&header), 0); count != size_of(header) ||
		   !kv_header_ok(tiers, &header, info.size) || kv_join(header.key) != key {
			continue
		}
		entry := new(KV_Entry, tiers.allocator)
		entry^ = {
			key     = key,
			parent  = kv_join(header.parent),
			kind    = KV_Entry_Kind(header.kind),
			first   = int(header.first),
			end     = int(header.end),
			bytes   = int(info.size),
			tokens  = make([]i32, int(header.end-header.first), tiers.allocator),
			on_disk = true,
			used    = time.to_unix_nanoseconds(info.modification_time)+i64(header.end),
		}
		tokens := slice.to_bytes(entry.tokens)
		if count, _ := os.read_at(file, tokens, size_of(header)); count != len(tokens) {
			kv_entry_free(tiers, entry)
			continue
		}
		tiers.entries[key] = entry
	}
	free_all(context.temp_allocator)
}

@(private)
kv_name_key :: proc(name: string) -> (key: u128, ok: bool) {
	if len(name) != 32+len(KV_TIER_EXTENSION) || !strings.has_suffix(name, KV_TIER_EXTENSION) {
		return 0, false
	}
	return strconv.parse_u128_of_base(name[:32], 16)
}

// kv_trim_disk removes the oldest files, of all models and processes, until `incoming`
// more bytes fit in the budget. It runs without the lock.
@(private)
kv_trim_disk :: proc(tiers: ^KV_Tiers, incoming: u64) {
	tracy.zone("kv_tier.trim_disk")
	files, err := os.read_directory_by_path(tiers.dir, -1, context.temp_allocator)
	if err != nil {
		return
	}
	total := incoming
	for info in files {
		total += u64(info.size)
	}
	budget := tiers.disk_budget
	stat: posix.statvfs_t
	if posix.statvfs(strings.clone_to_cstring(tiers.dir, context.temp_allocator), &stat) == .OK {
		free_bytes := u64(stat.f_bavail)*u64(stat.f_frsize)
		budget = min(budget, (free_bytes+total)/KV_TIER_DISK_SHARE)
	}
	if total <= budget {
		return
	}
	slice.sort_by(files, proc(a, b: os.File_Info) -> bool {
		return time.diff(a.modification_time, b.modification_time) > 0
	})
	for info in files {
		if total <= budget {
			break
		}
		key, is_entry := kv_name_key(info.name)
		if !is_entry {
			continue
		}
		os.remove(info.fullpath)
		total -= u64(info.size)
		sync.guard(&tiers.lock)
		if entry := tiers.entries[key] or_else nil; entry != nil {
			entry.on_disk = false
			if entry.image == nil {
				kv_drop(tiers, entry)
			}
		}
	}
}
