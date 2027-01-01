package model

@(require) import "core:fmt"
import "core:mem"
import "core:slice"
import gguf "../gguf"
import tensor "../tensor"
import tracy "../tracy"

// PLE_COLD_CACHE_DEFAULT_BYTES is the default bound of the L3 per-layer
// embedding row cache: 64 MiB, i.e. 932067 IQ4_NL rows of 72 bytes.
PLE_COLD_CACHE_DEFAULT_BYTES :: u64(64 << 20)
PLE_COLD_CACHE_MIN_BYTES :: u64(64 << 20)
PLE_COLD_CACHE_MAX_BYTES :: u64(256 << 20)

ple_cold_cache_bytes_for :: proc(ram_budget_bytes: u64) -> int {
	if ram_budget_bytes == 0 {
		return int(PLE_COLD_CACHE_DEFAULT_BYTES)
	}
	return int(clamp(ram_budget_bytes / 32, PLE_COLD_CACHE_MIN_BYTES, PLE_COLD_CACHE_MAX_BYTES))
}

RESIDENCY_SKETCH_COUNTERS :: 16384
RESIDENCY_SKETCH_HALVE_WINDOW :: u64(8192)
RESIDENCY_PREFILL_MIN_SKETCH :: u32(2)

// RESIDENCY_HEADROOM_BYTES is held back from the VRAM budget on top of the dense
// weights and the KV/SSM caches, so allocator fragmentation and driver
// bookkeeping never push a slab allocation over the budget.
RESIDENCY_HEADROOM_BYTES :: u64(64 << 20)

// RESIDENCY_DEFAULT_PROMOTE_MIN_HITS is how many accesses an expert needs before
// it may enter a slab. A single hit never pays a PCIe transfer.
RESIDENCY_DEFAULT_PROMOTE_MIN_HITS :: u32(3)

// RESIDENCY_DEFAULT_PROMOTE_COOLDOWN_STEPS is how long a demoted expert waits
// before it may come back, so a scan cannot ping-pong one slab.
RESIDENCY_DEFAULT_PROMOTE_COOLDOWN_STEPS :: u64(256)

// RESIDENCY_DEFAULT_MAX_PROMOTIONS_PER_STEP caps slab churn per decode step: at
// most eight experts may enter L1 per token.
RESIDENCY_DEFAULT_MAX_PROMOTIONS_PER_STEP :: 8

// RESIDENCY_DECAY_INTERVAL is the number of steps after which an expert's
// accumulated hit count halves. Combined with recency it turns the slab victim
// search into decaying LFU rather than a permanent popularity ranking.
RESIDENCY_DECAY_INTERVAL :: u64(64)

RESIDENCY_DECODE_INITIAL_CPU_NS :: 50_000.0
RESIDENCY_DECODE_SLABS_PER_LAYER_FLOOR :: 4

// PLE_COLD_SLOT_BUCKETS_MIN is the smallest hash bucket count. The table is
// always a power of two so the bucket index is a mask.
PLE_COLD_SLOT_BUCKETS_MIN :: 8

// PLE_EVICTION_SAMPLE is the number of least-recently-used slots the cache
// compares when it must evict a row. The lowest decaying hit count wins, and
// the least recently used slot breaks ties.
PLE_EVICTION_SAMPLE :: 8

// Ple_Cold_Slot is one pre-allocated cache line group: a row number, its LRU and
// hash links, and the row bytes it owns inside the cache's single storage block.
//
// `row` is -1 for a slot that holds nothing.
Ple_Cold_Slot :: struct {
	row:       i64,
	prev:      i32,
	next:      i32,
	hash_next: i32,
	heat:      Tier_Heat,
	dirty:     bool,
	data:      []u8,
}

// PLE_Cold_Cache is a bounded LRU over the rows of a `Cold_Tensor_Ref`, normally
// the 18 GiB `per_layer_token_embd.weight` IQ4_NL table.
//
// Every slot, every row buffer and the bucket table are allocated once by
// `ple_cold_cache_init`; a lookup allocates nothing, hits touch only the LRU
// links, and misses issue one `pread` through `gguf.read_tensor_range`.
//
// The zero value is valid and holds no rows. `ple_cold_cache_destroy` releases
// everything the cache owns and never touches the file.
PLE_Cold_Cache :: struct {
	allocator:       mem.Allocator,
	table:           Cold_Tensor_Ref,
	max_bytes:       int,
	row_bytes:       int,
	slots:           []Ple_Cold_Slot,
	storage:         []u8,
	buckets:         []i32,
	bucket_mask:     u64,
	free_head:       i32,
	lru_head:        i32,
	lru_tail:        i32,
	used:            int,
	// step counts decode steps or batches, so heat decays per token and not
	// per table row lookup.
	step:            u64,
	// dirty lists the slots whose heat changed since the last profile export.
	dirty:           [dynamic]i32,
	hits:            u64,
	misses:          u64,
	disk_bytes_read: u64,
	evictions:       u64,
}

// ple_cold_cache_init sizes the cache to at most `max_bytes` of rows, which is
// `max_bytes / row_bytes` slots clamped to the table's row count.
//
// The table must be a rank 2 view with a positive row size; anything else is
// `.Invalid_Cold_Tensor`. A bound smaller than one row is `.Invalid_Argument`.
// On failure the cache is left zeroed and holds nothing.
ple_cold_cache_init :: proc(
	cache: ^PLE_Cold_Cache,
	table: Cold_Tensor_Ref,
	max_bytes := int(PLE_COLD_CACHE_DEFAULT_BYTES),
	allocator := context.allocator,
	loc := #caller_location,
) -> (err: Qwen4_Error) {
	if cache == nil {
		return .Invalid_Argument
	}
	cache^ = {}
	if table.file == nil || table.info == nil || table.row_bytes <= 0 || table.n_rows <= 0 {
		return .Invalid_Cold_Tensor
	}
	if max_bytes < table.row_bytes {
		return .Invalid_Argument
	}
	capacity := max_bytes / table.row_bytes
	if capacity > table.n_rows {
		capacity = table.n_rows
	}
	if capacity <= 0 || capacity > max(int) / table.row_bytes {
		return .Invalid_Argument
	}

	built: PLE_Cold_Cache
	built.allocator = allocator
	built.table = table
	built.max_bytes = max_bytes
	built.row_bytes = table.row_bytes
	defer if err != .None {
		ple_cold_cache_destroy(&built)
	}

	slots, slots_err := make([]Ple_Cold_Slot, capacity, allocator, loc)
	if slots_err != nil {
		return .Out_Of_Memory
	}
	built.slots = slots
	storage, storage_err := make([]u8, capacity * table.row_bytes, allocator, loc)
	if storage_err != nil {
		return .Out_Of_Memory
	}
	built.storage = storage

	bucket_count := PLE_COLD_SLOT_BUCKETS_MIN
	for bucket_count < capacity * 2 {
		bucket_count <<= 1
	}
	buckets, buckets_err := make([]i32, bucket_count, allocator, loc)
	if buckets_err != nil {
		return .Out_Of_Memory
	}
	built.buckets = buckets
	built.bucket_mask = u64(bucket_count - 1)

	for &bucket in built.buckets {
		bucket = -1
	}
	for &slot, index in built.slots {
		slot.row = -1
		slot.prev = -1
		slot.next = i32(index + 1)
		slot.hash_next = -1
		slot.heat = {}
		slot.dirty = false
		slot.data = built.storage[index * table.row_bytes:(index + 1) * table.row_bytes]
	}
	built.slots[capacity - 1].next = -1
	built.free_head = 0
	built.lru_head = -1
	built.lru_tail = -1
	built.dirty = make([dynamic]i32, 0, min(capacity, 65536), allocator)

	cache^ = built
	return .None
}

// ple_cold_cache_destroy releases the slot pool, the row storage and the bucket
// table. A zero cache and a second call are no-ops.
ple_cold_cache_destroy :: proc(cache: ^PLE_Cold_Cache, loc := #caller_location) {
	if cache == nil {
		return
	}
	allocator := cache.allocator
	delete(cache.storage, allocator, loc)
	delete(cache.slots, allocator, loc)
	delete(cache.buckets, allocator, loc)
	delete(cache.dirty)
	cache^ = {}
}

// ple_cold_cache_row returns the 72 IQ4_NL bytes of `row`, reading them from
// disk on a miss and evicting the least recently used row when the cache is
// full.
//
// The returned slice borrows the cache's storage and stays valid until the next
// `ple_cold_cache_row` call on the same cache. A row outside the table or a
// failed read returns nil.
ple_cold_cache_row :: proc(cache: ^PLE_Cold_Cache, row: int) -> (data: []u8, ok: bool) {
	if cache == nil || row < 0 || row >= cache.table.n_rows || len(cache.slots) == 0 {
		return nil, false
	}
	bucket := u64(row) & cache.bucket_mask
	index := cache.buckets[bucket]
	for index >= 0 {
		slot := &cache.slots[index]
		if slot.row == i64(row) {
			cache.hits += 1
			tier_heat_record(&slot.heat, cache.step)
			ple_cold_cache_mark_dirty(cache, index)
			ple_cold_cache_touch(cache, index)
			when tracy.ENABLED {
				move := tracy.zone("tier.move")
				text: [160]u8
				tracy.zone_text(
					move,
					fmt.bprintf(
						text[:],
						"move=RAM->CPU purpose=ple_row mechanism=lru label= bytes=%d qd=1 hit=1",
						cache.row_bytes,
					),
				)
			}
			return slot.data, true
		}
		index = slot.hash_next
	}

	cache.misses += 1
	from_pool := cache.free_head >= 0
	if from_pool {
		index = cache.free_head
		cache.free_head = cache.slots[index].next
	} else {
		index = ple_cold_cache_victim(cache)
		if index < 0 {
			return nil, false
		}
		ple_cold_cache_index_remove(cache, index)
		ple_cold_cache_lru_remove(cache, index)
		cache.evictions += 1
	}

	slot := &cache.slots[index]
	miss_zone := tracy.zone_begin_manual("tier.move")
	defer tracy.zone_end_manual(miss_zone)
	when tracy.ENABLED {
		text: [160]u8
		tracy.zone_text(
			miss_zone,
			fmt.bprintf(
				text[:],
				"move=SSD->RAM purpose=ple_row mechanism=pread label= bytes=%d qd=1 hit=0",
				cache.row_bytes,
			),
		)
	}
	offset := u64(row) * u64(cache.row_bytes)
	read, read_err := gguf.read_tensor_range(cache.table.file, cache.table.info, offset, slot.data)
	if read_err != .None || read != cache.row_bytes {
		slot.row = -1
		slot.next = cache.free_head
		cache.free_head = index
		if !from_pool {
			cache.used -= 1
		}
		return nil, false
	}
	cache.disk_bytes_read += u64(read)
	slot.row = i64(row)
	slot.hash_next = cache.buckets[bucket]
	cache.buckets[bucket] = index
	slot.heat = tier_heat_new(cache.step)
	slot.dirty = false
	ple_cold_cache_mark_dirty(cache, index)
	cache.slots[index].prev = -1
	cache.slots[index].next = -1
	ple_cold_cache_lru_push_front(cache, index)
	if from_pool {
		cache.used += 1
	}
	return slot.data, true
}

// ple_cold_cache_admit puts `data` in the cache as `row`, evicting the coldest
// candidate when the cache is full. A row that is already resident only has
// its heat and LRU position refreshed. `count_stats` is false for a warm-start
// load that must not appear as a decode miss.
ple_cold_cache_admit :: proc(cache: ^PLE_Cold_Cache, row: i64, data: []u8, count_stats := true) -> bool {
	if cache == nil || len(cache.slots) == 0 || row < 0 || row >= i64(cache.table.n_rows) ||
	   len(data) != cache.row_bytes {
		return false
	}
	bucket := u64(row) & cache.bucket_mask
	for index := cache.buckets[bucket]; index >= 0; {
		slot := &cache.slots[index]
		if slot.row == row {
			tier_heat_record(&slot.heat, cache.step)
			ple_cold_cache_mark_dirty(cache, index)
			ple_cold_cache_touch(cache, index)
			return true
		}
		index = slot.hash_next
	}
	from_pool := cache.free_head >= 0
	index := cache.free_head
	if index >= 0 {
		cache.free_head = cache.slots[index].next
	} else {
		index = ple_cold_cache_victim(cache)
		if index < 0 {
			return false
		}
		ple_cold_cache_index_remove(cache, index)
		ple_cold_cache_lru_remove(cache, index)
		cache.evictions += 1
	}
	slot := &cache.slots[index]
	copy(slot.data, data)
	slot.row = row
	slot.hash_next = cache.buckets[bucket]
	cache.buckets[bucket] = index
	slot.heat = tier_heat_new(cache.step)
	slot.dirty = false
	ple_cold_cache_mark_dirty(cache, index)
	ple_cold_cache_lru_push_front(cache, index)
	if from_pool {
		cache.used += 1
	}
	if count_stats {
		cache.misses += 1
		cache.disk_bytes_read += u64(len(data))
	}
	return true
}

// ple_cold_cache_mark_dirty records a slot whose heat changed, at most one
// time until the next export. The index list is bounded by the cache slots.
@(private)
ple_cold_cache_mark_dirty :: proc(cache: ^PLE_Cold_Cache, index: i32) {
	if index < 0 || int(index) >= len(cache.slots) {
		return
	}
	slot := &cache.slots[index]
	if slot.dirty {
		return
	}
	slot.dirty = true
	append(&cache.dirty, index)
}

// ple_cold_cache_victim finds the coldest slot among the least recently used
// candidates, with recency breaking equal heat. It returns -1 for an empty
// cache.
@(private)
ple_cold_cache_victim :: proc(cache: ^PLE_Cold_Cache) -> i32 {
	best := cache.lru_tail
	if best < 0 {
		return -1
	}
	best_hits := tier_heat_score(cache.slots[best].heat, cache.step)
	index := cache.slots[best].prev
	for _ in 1 ..< PLE_EVICTION_SAMPLE {
		if index < 0 {
			break
		}
		hits := tier_heat_score(cache.slots[index].heat, cache.step)
		if hits < best_hits {
			best = index
			best_hits = hits
		}
		index = cache.slots[index].prev
	}
	return best
}

// ple_cold_cache_hit_ratio is `hits / (hits + misses)`, or 0 before any lookup.
ple_cold_cache_hit_ratio :: proc(cache: ^PLE_Cold_Cache) -> f64 {
	if cache == nil {
		return 0
	}
	lookups := cache.hits + cache.misses
	if lookups == 0 {
		return 0
	}
	return f64(cache.hits) / f64(lookups)
}

// ple_cold_cache_rows is the number of rows the cache can hold.
ple_cold_cache_rows :: proc(cache: ^PLE_Cold_Cache) -> int {
	if cache == nil {
		return 0
	}
	return len(cache.slots)
}

// ple_cold_cache_begin_step advances the decay clock once for one token or one
// batch, before its PLE rows are looked up.
ple_cold_cache_begin_step :: proc(cache: ^PLE_Cold_Cache) {
	if cache != nil {
		cache.step += 1
	}
}

// ple_cold_cache_touch moves a resident slot to the most recently used end.
@(private)
ple_cold_cache_touch :: proc(cache: ^PLE_Cold_Cache, index: i32) {
	if cache.lru_head == index {
		return
	}
	ple_cold_cache_lru_remove(cache, index)
	ple_cold_cache_lru_push_front(cache, index)
}

// ple_cold_cache_lru_remove unlinks a slot from the LRU list.
@(private)
ple_cold_cache_lru_remove :: proc(cache: ^PLE_Cold_Cache, index: i32) {
	slot := &cache.slots[index]
	if slot.prev >= 0 {
		cache.slots[slot.prev].next = slot.next
	} else if cache.lru_head == index {
		cache.lru_head = slot.next
	}
	if slot.next >= 0 {
		cache.slots[slot.next].prev = slot.prev
	} else if cache.lru_tail == index {
		cache.lru_tail = slot.prev
	}
	slot.prev = -1
	slot.next = -1
}

// ple_cold_cache_lru_push_front makes a slot the most recently used one.
@(private)
ple_cold_cache_lru_push_front :: proc(cache: ^PLE_Cold_Cache, index: i32) {
	slot := &cache.slots[index]
	slot.prev = -1
	slot.next = cache.lru_head
	if cache.lru_head >= 0 {
		cache.slots[cache.lru_head].prev = index
	}
	cache.lru_head = index
	if cache.lru_tail < 0 {
		cache.lru_tail = index
	}
}

// ple_cold_cache_index_remove unlinks a slot from its hash bucket.
@(private)
ple_cold_cache_index_remove :: proc(cache: ^PLE_Cold_Cache, index: i32) {
	if cache.slots[index].row < 0 {
		return
	}
	bucket := u64(cache.slots[index].row) & cache.bucket_mask
	cursor := cache.buckets[bucket]
	previous: i32 = -1
	for cursor >= 0 {
		if cursor == index {
			if previous >= 0 {
				cache.slots[previous].hash_next = cache.slots[cursor].hash_next
			} else {
				cache.buckets[bucket] = cache.slots[cursor].hash_next
			}
			cache.slots[index].hash_next = -1
			return
		}
		previous = cursor
		cursor = cache.slots[cursor].hash_next
	}
}

// Expert_Slab is one L1 expert slot. `prefill_hits` is positive for transient
// placements and zero for slabs protected by the decode policy.
Expert_Slab :: struct {
	occupant:     bool,
	layer:        i32,
	expert:       i32,
	prefill_hits: u32,
}

@(private)
RESIDENCY_UPLOAD_PENDING :: i32(-2)

@(private)
residency_slab_upload_pending :: proc(manager: ^Residency_Manager, slab: Expert_Slab) -> bool {
	return slab.occupant &&
	       manager.slab_for_expert[int(slab.layer)*manager.expert_count+int(slab.expert)] == RESIDENCY_UPLOAD_PENDING
}

@(private)
residency_reserve_upload :: proc(manager: ^Residency_Manager, slab: int) {
	occupant := manager.slabs[slab]
	manager.slab_for_expert[int(occupant.layer)*manager.expert_count+int(occupant.expert)] = RESIDENCY_UPLOAD_PENDING
}

// Expert_Access_Stat is the per-expert history the residency decisions use.
//
// `hits` is a decaying LFU counter, `last_step` drives the recency half of the
// victim score, and `demoted` plus `demote_step` implement the promotion
// cooldown so an evicted expert cannot immediately take its slab back.
Expert_Access_Stat :: struct {
	hits:        u32,
	last_step:   u64,
	decay_epoch: u64,
	// long_hits is the long-term frequency half of the shared Tier_Heat score.
	// It halves every TIER_HEAT_LONG_INTERVAL steps.
	long_hits:   u32,
	long_epoch:  u64,
	touched:     bool,
	demoted:     bool,
	demote_step: u64,
}

@(private)
Residency_Decode_Layer :: struct {
	protected_slabs: int,
	transient_slabs: int,
	cpu_ns_per_miss: f64,
}

// Residency_Access is what one routed expert access did to the L1 slab cache.
Residency_Access :: enum {
	// Hit means the expert was already resident.
	Hit,
	// Promoted means the expert was copied into a slab, possibly evicting one.
	Promoted,
	// Miss means the expert stayed in L2/L3: below the hysteresis threshold,
	// inside the promotion cooldown, or over the per-step promotion cap.
	Miss,
}

// Residency_Request is the input of the pure budget computation.
//
// `expert_slab_bytes` is the encoded size of one expert: gate, up and down
// matrices together. `vram_budget_bytes` is the whole device budget for this
// model, typically `tensor.Resource_Budget.vram_budget_bytes`.
Residency_Request :: struct {
	dense_vram_bytes:  u64,
	kv_ssm_vram_bytes: u64,
	expert_slab_bytes: u64,
	total_experts:     int,
	vram_budget_bytes: u64,
}

// Residency_Layout is the exact three-tier plan: what must stay in L1, how many
// uniform expert slabs still fit beside it, and how much room is left over.
//
// `reserved_bytes` is dense + KV/SSM + headroom, and `available_bytes` is the
// part of the budget the slab cache may claim.
Residency_Layout :: struct {
	dense_vram_bytes:  u64,
	kv_ssm_vram_bytes: u64,
	expert_slab_bytes: u64,
	reserved_bytes:    u64,
	available_bytes:   u64,
	total_experts:     int,
	total_slabs:       int,
	vram_budget_bytes: u64,
}

// residency_layout_for turns a request into a plan. It is pure integer math, so
// callers can test a synthetic budget without opening a model.
//
// The slab count is clamped to `total_experts` and is zero when the dense
// weights and caches already consume the budget: a model that does not fit still
// plans, it simply routes every expert through L2/L3.
residency_layout_for :: proc(request: Residency_Request) -> Residency_Layout {
	layout := Residency_Layout {
		dense_vram_bytes  = request.dense_vram_bytes,
		kv_ssm_vram_bytes = request.kv_ssm_vram_bytes,
		expert_slab_bytes = request.expert_slab_bytes,
		total_experts     = max(request.total_experts, 0),
		vram_budget_bytes = request.vram_budget_bytes,
	}
	reserved := saturating_add(request.dense_vram_bytes, request.kv_ssm_vram_bytes)
	reserved = saturating_add(reserved, RESIDENCY_HEADROOM_BYTES)
	layout.reserved_bytes = reserved
	if request.vram_budget_bytes > reserved {
		layout.available_bytes = request.vram_budget_bytes - reserved
	}
	if request.expert_slab_bytes == 0 {
		return layout
	}
	fitting := layout.available_bytes / request.expert_slab_bytes
	layout.total_slabs = int(min(u64(layout.total_experts), fitting))
	return layout
}

// residency_layout_from_weights plans a real model: the dense bytes come from the
// loaded views, the KV/SSM bytes from the config and a context length, and the
// slab size from the largest routed expert.
//
// A `context_length` of 0 or less is clamped to the model's trained length.
residency_layout_from_weights :: proc(
	weights: ^Qwen4_Weights,
	context_length: int,
	budget: tensor.Resource_Budget,
) -> Residency_Layout {
	if weights == nil {
		return {}
	}
	length := context_length
	if length <= 0 {
		length = weights.cfg.context_length
	}
	return residency_layout_for({
		dense_vram_bytes = qwen4_dense_bytes(weights),
		kv_ssm_vram_bytes = qwen4_kv_ssm_bytes(&weights.cfg, length),
		expert_slab_bytes = qwen4_max_expert_bytes(weights),
		total_experts = qwen4_total_experts(weights),
		vram_budget_bytes = budget.vram_budget_bytes,
	})
}

// QWEN4_KV_BYTES_PER_ELEMENT is the KV cache element width: the decode path
// keeps keys and values as f16.
QWEN4_KV_BYTES_PER_ELEMENT :: u64(2)

// QWEN4_STATE_BYTES_PER_ELEMENT is the SSM state and conv history width: those
// buffers stay f32.
QWEN4_STATE_BYTES_PER_ELEMENT :: u64(4)

// QWEN4_PLE_HISTORY_COLUMNS is the nine-column PLE history the spec caches per
// sequence and PLE layer, so chunked prefill keeps its convolution context.
QWEN4_PLE_HISTORY_COLUMNS :: u64(9)

// qwen4_kv_ssm_bytes is the exact size of the per-sequence caches that must sit
// in L1 beside the dense weights: for every full-attention block a f16 K and V
// cache plus the QSA indexer key cache, and for every recurrent block the
// `[128,128,32]` f32 state, the f32 conv history and the PLE history.
qwen4_kv_ssm_bytes :: proc(cfg: ^Qwen4_Config, context_length: int) -> u64 {
	if cfg == nil || context_length <= 0 {
		return 0
	}
	positions := u64(context_length)
	kv_per_full_block := u64(2) * u64(cfg.head_count_kv) * u64(cfg.key_length) * positions * QWEN4_KV_BYTES_PER_ELEMENT
	indexer_per_full_block := u64(cfg.indexer_head_count) * u64(cfg.indexer_key_length) * positions * QWEN4_KV_BYTES_PER_ELEMENT
	ssm_state := u64(cfg.ssm_state_size) * u64(cfg.ssm_state_size) * u64(cfg.ssm_time_step_rank) * QWEN4_STATE_BYTES_PER_ELEMENT
	conv_history := u64(2) * u64(cfg.ssm_inner_size) * u64(cfg.ssm_conv_kernel - 1) * QWEN4_STATE_BYTES_PER_ELEMENT
	ple_history := QWEN4_PLE_HISTORY_COLUMNS * u64(cfg.hc_count) * u64(cfg.embedding_length) * QWEN4_STATE_BYTES_PER_ELEMENT

	total: u64
	for layer in 0 ..< cfg.trunk_block_count {
		if layer < len(cfg.recurrent_layers) && cfg.recurrent_layers[layer] {
			total = saturating_add(total, ssm_state)
			total = saturating_add(total, conv_history)
			for ple_layer in cfg.ple.layers {
				if int(ple_layer) == layer {
					total = saturating_add(total, ple_history)
				}
			}
		} else {
			total = saturating_add(total, kv_per_full_block)
			total = saturating_add(total, indexer_per_full_block)
		}
	}
	return total
}

// Residency_Stats is the observable state of the three tiers.
//
// `l1_bytes` is what actually sits in VRAM: the dense weights plus every used
// slab. `l2_bytes` counts the routed experts that have been touched but are not
// slabbed, and `l3_bytes` the ones never touched; both are multiplied by the
// slab size because that is what promoting one would cost.
Residency_Stats :: struct {
	l1_bytes:      u64,
	l2_bytes:      u64,
	l3_bytes:      u64,
	total_slabs:   int,
	used_slabs:    int,
	expert_hits:   u64,
	expert_misses: u64,
	promotions:    u64,
	evictions:     u64,
	hits_ratio:    f64,
}

@(private)
Residency_Event :: struct {
	step: u64,
	slot, layer, expert: i32,
	kind: enum { Admission, Eviction },
}

Borrow_Refill_Entry :: struct {
	layer, expert: u32,
	score:         f64,
	prefill_hits:  u32,
}

// Residency_Manager is the three-tier placement state: a global dynamic slab
// cache over every routed expert of the model, plus the promotion policy that
// decides which experts deserve L1.
//
// `slab_for_expert[layer * expert_count + expert]` is the published L1 index.
// Negative entries route to L2 RAM or L3 disk. `RESIDENCY_UPLOAD_PENDING`
// reserves a slab while a transfer is in flight. The zero value owns nothing.
Residency_Manager :: struct {
	allocator:               mem.Allocator,
	layer_count:             int,
	expert_count:            int,
	slab_bytes:              u64,
	total_capacity:          int,
	variable_sizes:          bool,
	records:                 []Qwen4_Expert_Record,
	layer_layouts:           []Qwen4_Slab_Layout,
	layer_class:             []i32,
	pools:                   [dynamic]Qwen4_Slab_Class,
	layer_pools:             []^Qwen4_Slab_Class,
	pool_chunks:             int,
	slabs_per_chunk:         int,
	dense_bytes:             u64,
	kv_ssm_bytes:            u64,
	vram_budget_bytes:       u64,
	total_slabs:             int,
	used_slabs:              int,
	slab_for_expert:         []i32,
	access:                  []Expert_Access_Stat,
	sketch:                  []u8,
	sketch_window:           u64,
	sketch_total:            u64,
	slabs:                   []Expert_Slab,
	// slab_cap is the highest slab index the executor has backing device
	// storage for. Physical shrinking can lower it below len(slabs); no later
	// budget increase may raise total_slabs past it until chunks are recreated.
	slab_cap:                int,
	// offline marks slabs whose memory was given back; nil when every slab
	// below total_slabs is always backed.
	offline:                 []bool,
	offline_slabs:           int,
	borrow_refill:           []Borrow_Refill_Entry,
	borrow_refill_len:       int,
	borrow_refill_cursor:    int,
	borrow_profile:          []f32,
	record_shrink:           bool,
	decode_layers:           []Residency_Decode_Layer,
	warm_start:              bool,
	promote_min_hits:        u32,
	promote_cooldown_steps:  u64,
	max_promotions_per_step: int,
	promotions_this_step:    int,
	fills_this_step:         int,
	step:                    u64,
	expert_hits:             u64,
	expert_misses:           u64,
	promotions:              u64,
	evictions:               u64,
	recent_events:           [16]Residency_Event,
	event_count:             u64,
}

// residency_manager_init allocates the expert table and the slab table for the
// budget in `layout`. `layer_count` and `expert_count` describe the routed
// experts the manager covers, normally 40 trunk blocks of 256 experts; the slab
// count is recomputed from those counts so a hand-built layout and the manager
// can never disagree.
//
// The promotion policy starts at its defaults and callers may widen or tighten
// the three policy fields afterwards. On failure the manager is left zeroed.
residency_manager_init :: proc(
	manager: ^Residency_Manager,
	layout: Residency_Layout,
	layer_count, expert_count: int,
	allocator := context.allocator,
	loc := #caller_location,
	packing: Qwen4_Slab_Packing = {},
	profile: ^Residency_Profile = nil,
) -> (err: Qwen4_Error) {
	if manager == nil {
		return .Invalid_Argument
	}
	manager^ = {}
	if layer_count <= 0 || expert_count <= 0 {
		return .Invalid_Argument
	}
	if layer_count > max(int) / expert_count {
		return .Invalid_Argument
	}
	plan := residency_layout_for({
		dense_vram_bytes = layout.dense_vram_bytes,
		kv_ssm_vram_bytes = layout.kv_ssm_vram_bytes,
		expert_slab_bytes = layout.expert_slab_bytes,
		total_experts = layer_count * expert_count,
		vram_budget_bytes = layout.vram_budget_bytes,
	})

	built: Residency_Manager
	built.allocator = allocator
	built.layer_count = layer_count
	built.expert_count = expert_count
	built.slab_bytes = plan.expert_slab_bytes
	built.dense_bytes = plan.dense_vram_bytes
	built.kv_ssm_bytes = plan.kv_ssm_vram_bytes
	built.vram_budget_bytes = plan.vram_budget_bytes
	built.total_slabs = plan.total_slabs
	built.total_capacity = plan.total_slabs
	built.promote_min_hits = RESIDENCY_DEFAULT_PROMOTE_MIN_HITS
	built.promote_cooldown_steps = RESIDENCY_DEFAULT_PROMOTE_COOLDOWN_STEPS
	built.max_promotions_per_step = RESIDENCY_DEFAULT_MAX_PROMOTIONS_PER_STEP
	defer if err != .None {
		residency_manager_destroy(&built)
	}

	experts := layer_count * expert_count
	placement, placement_err := make([]i32, experts, allocator, loc)
	if placement_err != nil {
		return .Out_Of_Memory
	}
	built.slab_for_expert = placement
	access, access_err := make([]Expert_Access_Stat, experts, allocator, loc)
	if access_err != nil {
		return .Out_Of_Memory
	}
	built.access = access
	sketch, sketch_err := make([]u8, RESIDENCY_SKETCH_COUNTERS / 2, allocator, loc)
	if sketch_err != nil {
		return .Out_Of_Memory
	}
	built.sketch = sketch
	decode_layers, layer_err := make([]Residency_Decode_Layer, layer_count, allocator, loc)
	if layer_err != nil {
		return .Out_Of_Memory
	}
	built.decode_layers = decode_layers
	if len(packing.records) > 0 {
		qwen4_slab_init(&built, packing, plan.available_bytes, loc, profile) or_return
	}
	if built.total_capacity > 0 {
		slabs, slabs_err := make([]Expert_Slab, built.total_capacity, allocator, loc)
		if slabs_err != nil {
			return .Out_Of_Memory
		}
		built.slabs = slabs
		built.slab_cap = built.total_capacity
		refill, refill_err := make([]Borrow_Refill_Entry, built.total_capacity, allocator, loc)
		if refill_err != nil {
			return .Out_Of_Memory
		}
		built.borrow_refill = refill
	}
	for &slot in built.slab_for_expert {
		slot = -1
	}

	manager^ = built
	return .None
}

// residency_manager_destroy releases the expert and slab tables. A zero manager
// and a second call are no-ops.
residency_manager_destroy :: proc(manager: ^Residency_Manager, loc := #caller_location) {
	if manager == nil {
		return
	}
	allocator := manager.allocator
	delete(manager.slab_for_expert, allocator, loc)
	delete(manager.access, allocator, loc)
	delete(manager.sketch, allocator, loc)
	delete(manager.slabs, allocator, loc)
	delete(manager.offline, allocator, loc)
	delete(manager.borrow_refill, allocator, loc)
	delete(manager.decode_layers, allocator, loc)
	delete(manager.pools, loc)
	delete(manager.layer_pools, allocator, loc)
	delete(manager.layer_layouts, allocator, loc)
	delete(manager.layer_class, allocator, loc)
	manager^ = {}
}

@(private)
residency_sketch_slot :: proc(manager: ^Residency_Manager, layer, expert: int) -> (slot: int, shift: uint) {
	index := (layer * manager.expert_count + expert) & (RESIDENCY_SKETCH_COUNTERS - 1)
	return index >> 1, uint(index & 1) * 4
}

residency_sketch_count :: proc(manager: ^Residency_Manager, layer, expert: int) -> u32 {
	slot, shift := residency_sketch_slot(manager, layer, expert)
	return u32(manager.sketch[slot] >> shift) & 15
}

residency_sketch_add :: proc(manager: ^Residency_Manager, layer, expert: int, count: u32 = 1) {
	slot, shift := residency_sketch_slot(manager, layer, expert)
	manager.sketch_total += u64(count)
	remaining := u64(count)
	for remaining > 0 {
		step := min(remaining, RESIDENCY_SKETCH_HALVE_WINDOW - manager.sketch_window)
		current := (manager.sketch[slot] >> shift) & 15
		manager.sketch[slot] += u8(min(step, u64(15 - current))) << shift
		manager.sketch_window += step
		remaining -= step
		if manager.sketch_window < RESIDENCY_SKETCH_HALVE_WINDOW {
			break
		}
		for &packed in manager.sketch {
			packed = (packed >> 1) & 0x77
		}
		manager.sketch_window = 0
	}
}

// residency_record_stat updates only frequency/recency statistics for disk
// profile persistence. Unlike `residency_record_access`, it never places or
// evicts experts in `slab_for_expert` or `slabs`, so an external slot owner
// (such as the FITQ LRU pool) stays authoritative.
residency_record_stat :: proc(
	manager: ^Residency_Manager,
	layer, expert: int,
	step: u64,
) {
	if manager == nil || manager.access == nil {
		return
	}
	if layer < 0 || layer >= manager.layer_count || expert < 0 || expert >= manager.expert_count {
		return
	}
	residency_sketch_add(manager, layer, expert)
	if step != manager.step {
		manager.step = step
		manager.promotions_this_step = 0
		manager.fills_this_step = 0
	}
	index := layer * manager.expert_count + expert
	stat := &manager.access[index]
	if stat.hits < max(u32) {
		stat.hits += 1
	}
	stat.touched = true
	stat.last_step = step
}

// residency_record_access feeds one routed expert selection into the placement
// policy and reports whether it hit, was promoted, or stayed below L1.
//
// Promotion requires `promote_min_hits` accesses, respect of
// `promote_cooldown_steps` since the expert was last evicted, and a free slot in
// the per-step promotion allowance. When every slab is taken the victim is the
// resident expert with the lowest decaying-LFU-plus-recency score.
residency_record_access :: proc(
	manager: ^Residency_Manager,
	layer, expert: int,
	step: u64,
) -> Residency_Access {
	if manager == nil || manager.slab_for_expert == nil {
		return .Miss
	}
	if layer < 0 || layer >= manager.layer_count || expert < 0 || expert >= manager.expert_count {
		return .Miss
	}
	residency_sketch_add(manager, layer, expert)
	if step != manager.step {
		manager.step = step
		manager.promotions_this_step = 0
		manager.fills_this_step = 0
	}
	index := layer * manager.expert_count + expert
	stat := &manager.access[index]
	if stat.hits < max(u32) {
		stat.hits += 1
	}
	stat.touched = true
	stat.last_step = step

	if manager.slab_for_expert[index] >= 0 {
		manager.expert_hits += 1
		return .Hit
	}
	manager.expert_misses += 1

	if manager.slab_for_expert[index] == RESIDENCY_UPLOAD_PENDING ||
	   manager.total_slabs <= 0 || len(manager.slabs) == 0 {
		return .Miss
	}
	if manager.promotions_this_step >= manager.max_promotions_per_step {
		return .Miss
	}
	if stat.hits < manager.promote_min_hits {
		return .Miss
	}
	if stat.demoted && step < stat.demote_step + manager.promote_cooldown_steps {
		return .Miss
	}

	slab_index := residency_choose_slab(manager, step, layer, expert)
	if slab_index < 0 {
		return .Miss
	}
	residency_place_expert(manager, slab_index, layer, expert)
	manager.promotions += 1
	manager.promotions_this_step += 1
	return .Promoted
}

// residency_slab_for is the slab index an expert occupies, or -1 when it lives
// outside L1. Out-of-range experts report -1.
residency_slab_for :: proc(manager: ^Residency_Manager, layer, expert: int) -> int {
	if manager == nil || manager.slab_for_expert == nil {
		return -1
	}
	if layer < 0 || layer >= manager.layer_count || expert < 0 || expert >= manager.expert_count {
		return -1
	}
	return max(-1, int(manager.slab_for_expert[layer * manager.expert_count + expert]))
}

@(private)
residency_packed :: #force_inline proc(manager: ^Residency_Manager) -> bool {
	return len(manager.pools) > 0
}

@(private)
residency_expert_class :: proc(manager: ^Residency_Manager, layer, expert: int) -> int {
	return manager.records[layer*manager.expert_count+expert].class
}

@(private)
residency_expert_stride :: proc(manager: ^Residency_Manager, layer, expert: int) -> u64 {
	if len(manager.records) > 0 {
		return manager.records[layer*manager.expert_count+expert].stride
	}
	return manager.slab_bytes
}

@(private)
residency_expert_total :: proc(manager: ^Residency_Manager, layer, expert: int) -> u64 {
	if len(manager.records) > 0 {
		return manager.records[layer*manager.expert_count+expert].total
	}
	return manager.slab_bytes
}

@(private)
residency_rank_bytes :: proc(manager: ^Residency_Manager, layer, expert: int) -> f64 {
	if !manager.variable_sizes {
		return 1
	}
	return max(f64(residency_expert_stride(manager, layer, expert)), 1)
}

@(private)
residency_slab_active :: proc(manager: ^Residency_Manager, slab: int) -> bool {
	class := qwen4_slab_class_of(manager, slab)
	if class < 0 {
		return slab >= 0 && slab < manager.total_slabs
	}
	pool := manager.pools[class]
	return slab >= pool.first && slab < pool.first+pool.count
}

// residency_shrink_to_budget lowers the slab count to what `new_vram_budget`
// allows and frees every slab above the new bound, oldest first from the tail of
// the slab table. It returns how many slabs were released.
//
// A budget that grows the slab count only raises `total_slabs`; the caller
// promotes experts again through `residency_record_access`. This is the hook a
// run uses when the compositor or another process raises VRAM pressure.
residency_shrink_to_budget :: proc(manager: ^Residency_Manager, new_vram_budget: u64) -> (freed: int) {
	if manager == nil || manager.slab_for_expert == nil {
		return 0
	}
	manager.vram_budget_bytes = new_vram_budget
	return residency_set_slab_limit(manager, residency_total_for_budget(manager, new_vram_budget))
}

@(private)
residency_slab_cap :: proc(manager: ^Residency_Manager) -> int {
	cap := len(manager.slabs)
	if manager.slab_cap < cap {
		cap = manager.slab_cap
	}
	return cap
}

residency_total_for_budget :: proc(manager: ^Residency_Manager, new_vram_budget: u64) -> int {
	reserved := saturating_add(manager.dense_bytes, manager.kv_ssm_bytes)
	reserved = saturating_add(reserved, RESIDENCY_HEADROOM_BYTES)
	available := u64(0)
	if new_vram_budget > reserved {
		available = new_vram_budget - reserved
	}
	if len(manager.pools) > 0 {
		targets := make([]int, len(manager.pools), context.temp_allocator)
		total := residency_target_counts(manager, available, 0, targets)
		return min(total, residency_slab_cap(manager))
	} else if manager.slab_bytes > 0 {
		fitting := available / manager.slab_bytes
		total := int(min(u64(manager.layer_count * manager.expert_count), fitting))
		return min(total, residency_slab_cap(manager))
	}
	return 0
}

// residency_target_counts fills `out` with the slot count for each size class
// that fits `available` bytes. Scores order the experts by value for each byte
// when the table holds heat; with no heat, the smallest classes fill first.
@(private)
residency_target_counts :: proc(manager: ^Residency_Manager, available: u64, limit: int, out: []int) -> int {
	for &value in out {
		value = 0
	}
	total := 0
	if len(manager.pools) == 1 {
		pool := manager.pools[0]
		count := int(available/pool.stride) if pool.stride > 0 else 0
		count = min(count, pool.capacity)
		if limit > 0 {
			count = min(count, limit)
		}
		out[0] = count
		return count
	}
	candidates := make([dynamic]Qwen4_Slab_Rank, 0, len(manager.records), context.temp_allocator)
	defer delete(candidates)
	for &stat, index in manager.access {
		score := f32(residency_expert_score(stat, manager.step))
		if score <= 0 && !hot_placeholder(stat) {
			score = 1
		}
		layer := index/manager.expert_count
		class := manager.records[index].class
		if class < 0 || manager.pools[class].capacity == 0 {
			continue
		}
		append(&candidates, {
			index, layer, index%manager.expert_count, score,
			u64(residency_rank_bytes(manager, layer, index%manager.expert_count)), 0,
		})
	}
	slice.sort_by(candidates[:], proc(left, right: Qwen4_Slab_Rank) -> bool {
		left_ratio := f64(left.score)/f64(left.stride)
		right_ratio := f64(right.score)/f64(right.stride)
		if left_ratio != right_ratio {
			return left_ratio > right_ratio
		}
		return left.index < right.index
	})
	remaining := available
	for entry in candidates {
		if limit > 0 && total == limit {
			break
		}
		class := manager.records[entry.index].class
		pool := &manager.pools[class]
		if out[class] >= pool.capacity || pool.stride > remaining {
			continue
		}
		out[class] += 1
		remaining -= pool.stride
		total += 1
	}
	return total
}

@(private)
hot_placeholder :: proc(stat: Expert_Access_Stat) -> bool {
	return stat.touched
}

@(private)
residency_apply_counts :: proc(
	manager: ^Residency_Manager, targets: []int, for_borrow := false,
) -> (freed: int) {
	old_total := manager.total_slabs
	for &pool, class in manager.pools {
		if class >= len(targets) {
			continue
		}
		wanted := clamp(targets[class], 0, pool.capacity)
		if wanted < pool.count {
			new_count := pool.count
			for local := pool.count-1; local >= wanted; local -= 1 {
				slab := pool.first+local
				occupant := manager.slabs[slab]
				if occupant.occupant {
					if residency_slab_upload_pending(manager, occupant) {
						break
					}
					if manager.record_shrink {
						residency_record_refill(manager, occupant)
					}
					residency_evict_slab(manager, slab, manager.step, for_borrow)
				}
				if residency_slab_offline(manager, slab) {
					manager.offline_slabs -= 1
				}
				if len(manager.offline) > 0 {
					manager.offline[slab] = true
				}
				new_count = local
			}
			pool.count = new_count
		} else if wanted > pool.count {
			for local in pool.count ..< wanted {
				slab := pool.first+local
				if residency_slab_offline(manager, slab) {
					manager.offline_slabs += 1
				}
			}
			pool.count = wanted
		}
		pool.next = clamp(pool.next, pool.first, pool.first+pool.count)
	}
	total := 0
	for pool in manager.pools {
		total += pool.count
	}
	manager.total_slabs = total
	return max(old_total-total, 0)
}

@(private)
residency_sync_counts :: proc(manager: ^Residency_Manager, available: u64) {
	if len(manager.pools) == 0 {
		return
	}
	targets := make([]int, len(manager.pools), context.temp_allocator)
	residency_target_counts(manager, available, 0, targets)
	residency_apply_counts(manager, targets)
}

residency_set_slab_limit :: proc(manager: ^Residency_Manager, limit: int, for_borrow := false) -> (freed: int) {
	if manager == nil || manager.slab_for_expert == nil {
		return 0
	}
	if len(manager.pools) > 0 {
		capacity := 0
		for pool in manager.pools {
			capacity += pool.capacity
		}
		cap_limit := clamp(limit, 0, capacity)
		if len(manager.pools) == 1 {
			pool := manager.pools[0]
			available := u64(0)
			reserved := saturating_add(manager.dense_bytes, manager.kv_ssm_bytes)
			reserved = saturating_add(reserved, RESIDENCY_HEADROOM_BYTES)
			if manager.vram_budget_bytes > reserved {
				available = manager.vram_budget_bytes-reserved
			}
			fitting := int(available/pool.stride) if pool.stride > 0 else 0
			targets := make([]int, 1, context.temp_allocator)
			targets[0] = min(cap_limit, min(fitting, pool.capacity))
			return residency_apply_counts(manager, targets)
		}
		available := u64(0)
		reserved := saturating_add(manager.dense_bytes, manager.kv_ssm_bytes)
		reserved = saturating_add(reserved, RESIDENCY_HEADROOM_BYTES)
		if manager.vram_budget_bytes > reserved {
			available = manager.vram_budget_bytes-reserved
		}
		targets := make([]int, len(manager.pools), context.temp_allocator)
		residency_target_counts(manager, available, cap_limit, targets)
		return residency_apply_counts(manager, targets)
	}
	cap := residency_slab_cap(manager)
	total := clamp(limit, 0, cap)
	for slab, index in manager.slabs[:manager.used_slabs] {
		if index >= total && residency_slab_upload_pending(manager, slab) {
			total = min(index+1, cap)
		}
	}
	if total >= manager.total_slabs {
		manager.total_slabs = total
		return 0
	}
	manager.total_slabs = total
	for &pool in manager.pools {
		pool.next = max(pool.first, min(pool.next, total))
	}
	for manager.used_slabs > manager.total_slabs {
		manager.used_slabs -= 1
		slab := &manager.slabs[manager.used_slabs]
		if !slab.occupant {
			continue
		}
		if manager.record_shrink {
			residency_record_refill(manager, slab^)
		}
		residency_evict_slab(manager, manager.used_slabs, manager.step, for_borrow)
		freed += 1
	}
	return freed
}

// residency_record_refill remembers an expert about to lose its slab, so it can
// return once there is room.
@(private)
residency_record_refill :: proc(manager: ^Residency_Manager, slab: Expert_Slab) {
	if manager.borrow_refill_len >= len(manager.borrow_refill) {
		return
	}
	layer := int(slab.layer)
	index := layer*manager.expert_count + int(slab.expert)
	hits := residency_expert_score(manager.access[index], manager.step)
	if hits == 0 && index < len(manager.borrow_profile) {
		hits = f64(manager.borrow_profile[index])
	}
	manager.borrow_refill[manager.borrow_refill_len] = {
		u32(slab.layer), u32(slab.expert), residency_decode_benefit(manager, layer, hits), slab.prefill_hits,
	}
	manager.borrow_refill_len += 1
}

// residency_refill_keep_pending drops the refill entries already handled, so
// evictions recorded next join the ones still waiting.
residency_refill_keep_pending :: proc(manager: ^Residency_Manager) {
	pending := manager.borrow_refill[manager.borrow_refill_cursor:manager.borrow_refill_len]
	copy(manager.borrow_refill, pending)
	manager.borrow_refill_cursor = 0
	manager.borrow_refill_len = len(pending)
}

residency_borrow_refill_prepare :: proc(manager: ^Residency_Manager) {
	before :: proc(left, right: Borrow_Refill_Entry) -> bool {
		if left.score != right.score {
			return left.score > right.score
		}
		return left.layer < right.layer || (left.layer == right.layer && left.expert < right.expert)
	}
	slice.sort_by(manager.borrow_refill[:manager.borrow_refill_len], before)
	manager.borrow_refill_cursor = 0
}

residency_borrow_refill_next :: proc(manager: ^Residency_Manager) -> (layer, expert: u32, ok: bool) {
	for manager.borrow_refill_cursor < manager.borrow_refill_len {
		entry := manager.borrow_refill[manager.borrow_refill_cursor]
		manager.borrow_refill_cursor += 1
		if manager.slab_for_expert[int(entry.layer)*manager.expert_count + int(entry.expert)] == -1 {
			return entry.layer, entry.expert, true
		}
	}
	return 0, 0, false
}

// residency_stats snapshots the tiers and the hit accounting.
residency_stats :: proc(manager: ^Residency_Manager) -> Residency_Stats {
	if manager == nil {
		return {}
	}
	stats := Residency_Stats {
		total_slabs   = manager.total_slabs-manager.offline_slabs,
		used_slabs    = manager.used_slabs,
		expert_hits   = manager.expert_hits,
		expert_misses = manager.expert_misses,
		promotions    = manager.promotions,
		evictions     = manager.evictions,
	}
	slabbed := u64(stats.used_slabs) * manager.slab_bytes
	if len(manager.records) > 0 {
		slabbed = 0
		stats.used_slabs = 0
		for slab in manager.slabs {
			if !slab.occupant {
				continue
			}
			stats.used_slabs += 1
			slabbed = saturating_add(slabbed, residency_expert_stride(manager, int(slab.layer), int(slab.expert)))
		}
	}
	stats.l1_bytes = saturating_add(manager.dense_bytes, slabbed)

	for stat, index in manager.access {
		if manager.slab_for_expert[index] >= 0 {
			continue
		}
		bytes := manager.slab_bytes
		if len(manager.records) > 0 {
			bytes = manager.records[index].stride
		}
		if stat.touched || stat.hits > 0 {
			stats.l2_bytes += bytes
		} else {
			stats.l3_bytes += bytes
		}
	}
	lookups := manager.expert_hits + manager.expert_misses
	if lookups > 0 {
		stats.hits_ratio = f64(manager.expert_hits) / f64(lookups)
	}
	return stats
}

@(private)
residency_next_slab :: proc(manager: ^Residency_Manager, layer: int, expert := 0) -> int {
	if len(manager.pools) > 0 {
		class := residency_expert_class(manager, layer, expert)
		if class < 0 || class >= len(manager.pools) {
			return -1
		}
		pool := manager.pools[class]
		index := max(pool.next, pool.first)
		end := pool.first+pool.count
		for index < end && residency_slab_offline(manager, index) {
			index += 1
		}
		return index < end ? index : -1
	}
	index := manager.used_slabs
	end := manager.total_slabs
	for index < end && residency_slab_offline(manager, index) {
		index += 1
	}
	return index < end ? index : manager.total_slabs
}

@(private)
residency_slab_offline :: #force_inline proc(manager: ^Residency_Manager, slab: int) -> bool {
	return slab < len(manager.offline) && manager.offline[slab]
}

// residency_open_slab is an empty backed slab `layer` may use, or -1.
@(private)
residency_open_slab :: proc(manager: ^Residency_Manager, layer: int, expert := 0) -> int {
	if len(manager.pools) > 0 {
		class := residency_expert_class(manager, layer, expert)
		if class < 0 || class >= len(manager.pools) {
			return -1
		}
		pool := manager.pools[class]
		for slab in pool.first ..< pool.first+pool.count {
			if !manager.slabs[slab].occupant && !residency_slab_offline(manager, slab) {
				return slab
			}
		}
		return -1
	}
	if next := residency_next_slab(manager, layer, expert); next < manager.total_slabs {
		return next
	}
	first, end := residency_slab_range(manager, layer, expert)
	for slab in first ..< min(end, manager.total_slabs) {
		if !manager.slabs[slab].occupant && !residency_slab_offline(manager, slab) {
			return slab
		}
	}
	return -1
}

// residency_set_offline takes an empty slab out of service or puts it back.
@(private)
residency_set_offline :: proc(manager: ^Residency_Manager, slab: int, offline: bool) {
	if manager.offline[slab] == offline {
		return
	}
	assert(!manager.slabs[slab].occupant)
	manager.offline[slab] = offline
	if len(manager.records) == 0 || residency_slab_active(manager, slab) {
		manager.offline_slabs += offline ? 1 : -1
	}
}

@(private)
residency_slab_range :: proc(manager: ^Residency_Manager, layer: int, expert := 0) -> (first, end: int) {
	if len(manager.pools) > 0 {
		class := residency_expert_class(manager, layer, expert)
		if class < 0 || class >= len(manager.pools) {
			return 0, 0
		}
		pool := manager.pools[class]
		return pool.first, pool.first+pool.count
	}
	return 0, min(manager.used_slabs, len(manager.slabs))
}

@(private)
residency_capacity :: proc(manager: ^Residency_Manager) -> int {
	return manager.total_slabs-manager.offline_slabs
}

// residency_choose_slab reserves a slab for a promotion: the first unused slot
// while the table fills, otherwise the lowest scoring resident expert, which is
// evicted so the newcomer can take its place.
@(private)
residency_choose_slab :: proc(manager: ^Residency_Manager, step: u64, layer: int, expert := 0) -> int {
	if len(manager.pools) > 0 {
		if index := residency_open_slab(manager, layer, expert); index >= 0 {
			return index
		}
		first, limit := residency_slab_range(manager, layer, expert)
		victim := -1
		victim_score := max(f64)
		victim_step := max(u64)
		for index in first ..< limit {
			if residency_slab_offline(manager, index) ||
			   residency_slab_upload_pending(manager, manager.slabs[index]) {
				continue
			}
			score := residency_slab_score(manager, index, step)
			slab := manager.slabs[index]
			stat := manager.access[int(slab.layer)*manager.expert_count+int(slab.expert)]
			if score < victim_score || (score == victim_score && stat.last_step < victim_step) {
				victim = index
				victim_score = score
				victim_step = stat.last_step
			}
		}
		if victim < 0 {
			return -1
		}
		residency_evict_slab(manager, victim, step)
		return victim
	}
	if index := residency_next_slab(manager, layer, expert); index < min(manager.total_slabs, len(manager.slabs)) {
		return index
	}
	if len(manager.slabs) == 0 {
		return -1
	}
	first, limit := residency_slab_range(manager, layer, expert)
	victim := -1
	victim_score := max(f64)
	victim_step := max(u64)
	for index in first ..< limit {
		if residency_slab_offline(manager, index) ||
		   residency_slab_upload_pending(manager, manager.slabs[index]) {
			continue
		}
		score := residency_slab_score(manager, index, step)
		slab := manager.slabs[index]
		stat := manager.access[int(slab.layer)*manager.expert_count+int(slab.expert)]
		if score < victim_score || (score == victim_score && stat.last_step < victim_step) {
			victim = index
			victim_score = score
			victim_step = stat.last_step
		}
	}
	if victim < 0 {
		return -1
	}
	residency_evict_slab(manager, victim, step)
	return victim
}

@(private)
residency_place_expert :: proc(manager: ^Residency_Manager, slab, layer, expert: int, prefill_hits: u32 = 0) {
	if len(manager.pools) > 0 {
		class := residency_expert_class(manager, layer, expert)
		if class >= 0 && class < len(manager.pools) {
			pool := &manager.pools[class]
			pool.next = max(pool.next, slab+1)
			pool.next = min(pool.next, pool.first+pool.count)
		}
		manager.used_slabs = max(manager.used_slabs, slab+1)
		manager.slab_for_expert[layer*manager.expert_count+expert] = i32(slab)
		manager.slabs[slab] = {true, i32(layer), i32(expert), prefill_hits}
		residency_record_event(manager, {manager.step, i32(slab), i32(layer), i32(expert), .Admission})
		if prefill_hits == 0 {
			manager.decode_layers[layer].protected_slabs += 1
		} else {
			manager.decode_layers[layer].transient_slabs += 1
		}
		return
	}
	manager.used_slabs = max(manager.used_slabs, slab+1)
	manager.slab_for_expert[layer*manager.expert_count+expert] = i32(slab)
	manager.slabs[slab] = {true, i32(layer), i32(expert), prefill_hits}
	residency_record_event(manager, {manager.step, i32(slab), i32(layer), i32(expert), .Admission})
	if prefill_hits == 0 {
		manager.decode_layers[layer].protected_slabs += 1
	} else {
		manager.decode_layers[layer].transient_slabs += 1
	}
}

@(private)
residency_clear_slab :: proc(manager: ^Residency_Manager, slab_index: int) {
	slab := &manager.slabs[slab_index]
	if !slab.occupant {
		return
	}
	layer := int(slab.layer)
	index := layer*manager.expert_count+int(slab.expert)
	manager.slab_for_expert[index] = -1
	if slab.prefill_hits == 0 {
		manager.decode_layers[layer].protected_slabs -= 1
	} else {
		manager.decode_layers[layer].transient_slabs -= 1
	}
	slab^ = {}
}

@(private)
residency_evict_slab :: proc(manager: ^Residency_Manager, slab_index: int, step: u64, for_borrow := false) {
	tracy.zone("residency.evict")
	slab := &manager.slabs[slab_index]
	if !slab.occupant {
		return
	}
	if !for_borrow && slab.prefill_hits == 0 {
		stat := &manager.access[int(slab.layer)*manager.expert_count+int(slab.expert)]
		stat.demoted = true
		stat.demote_step = step
	}
	residency_record_event(manager, {step, i32(slab_index), slab.layer, slab.expert, .Eviction})
	residency_clear_slab(manager, slab_index)
	manager.evictions += 1
}

@(private)
residency_record_event :: proc(manager: ^Residency_Manager, event: Residency_Event) {
	manager.recent_events[manager.event_count % len(manager.recent_events)] = event
	manager.event_count += 1
}

@(private)
residency_decode_floor :: proc(manager: ^Residency_Manager) -> int {
	return min(RESIDENCY_DECODE_SLABS_PER_LAYER_FLOOR, residency_capacity(manager) / manager.layer_count)
}

@(private)
residency_shared_space :: proc(manager: ^Residency_Manager, floor: int, include_transient := false) -> bool {
	reserved := 0
	for layer in manager.decode_layers {
		occupied := layer.protected_slabs
		if include_transient {
			occupied += layer.transient_slabs
		}
		reserved += max(floor, occupied)
	}
	return reserved < residency_capacity(manager)
}

@(private)
residency_decode_hits :: proc(stat: Expert_Access_Stat, step: u64) -> u32 {
	epoch := step / RESIDENCY_DECAY_INTERVAL
	shifts := epoch - min(epoch, stat.decay_epoch)
	return stat.hits >> shifts if shifts < 32 else 0
}

// residency_long_hits returns the long-term frequency half of an expert score.
@(private)
residency_long_hits :: proc(stat: Expert_Access_Stat, step: u64) -> u32 {
	epoch := step / TIER_HEAT_LONG_INTERVAL
	shifts := epoch - min(epoch, stat.long_epoch)
	return stat.long_hits >> shifts if shifts < 32 else 0
}

// residency_expert_score returns the shared long-and-recent score of an expert.
@(private)
residency_expert_score :: proc(stat: Expert_Access_Stat, step: u64) -> f64 {
	return f64(residency_long_hits(stat, step)) +
		f64(TIER_HEAT_RECENT_WEIGHT)*f64(residency_decode_hits(stat, step))
}

@(private)
residency_cpu_cost :: proc(manager: ^Residency_Manager, layer: int) -> f64 {
	cost := manager.decode_layers[layer].cpu_ns_per_miss
	return cost > 0 ? cost : RESIDENCY_DECODE_INITIAL_CPU_NS
}

@(private)
residency_decode_benefit :: proc(manager: ^Residency_Manager, layer: int, hits: f64) -> f64 {
	return hits * residency_cpu_cost(manager, layer)
}

@(private)
residency_decode_victim :: proc(
	manager: ^Residency_Manager,
	layer, expert: int,
	step: u64,
	incoming_hits: f64,
	margin: u32,
	selected: []u32,
	cold_only := false,
	move_ns := 0.0,
	busy := [2]int{-1, -1},
) -> int {
	floor := residency_decode_floor(manager)
	can_grow := manager.decode_layers[layer].protected_slabs < floor ||
	            residency_shared_space(manager, floor)
	if len(manager.pools) > 0 {
		if next := residency_open_slab(manager, layer, expert); can_grow && next >= 0 {
			return next
		}
	} else if next := residency_next_slab(manager, layer, expert); can_grow && next < manager.total_slabs {
		return next
	}
	victim := -1
	victim_value := max(f64)
	victim_step := max(u64)
	transient := -1
	transient_value := max(f64)
	incoming_stride := residency_rank_bytes(manager, layer, expert)
	incoming_benefit := residency_decode_benefit(manager, layer, incoming_hits)
	incoming_value := max(incoming_benefit-move_ns, 0)/max(incoming_stride, 1)
	first, end := residency_slab_range(manager, layer, expert)
	for slab_index in first ..< end {
		slab := manager.slabs[slab_index]
		if !slab.occupant {
			if can_grow && !residency_slab_offline(manager, slab_index) {
				return slab_index
			}
			continue
		}
		victim_layer := int(slab.layer)
		if victim_layer == busy[0] || victim_layer == busy[1] {
			continue
		}
		stat_index := victim_layer*manager.expert_count+int(slab.expert)
		victim_stride := residency_rank_bytes(manager, victim_layer, int(slab.expert))
		victim_hits := residency_expert_score(manager.access[stat_index], step)
		victim_per_byte := residency_decode_benefit(manager, victim_layer, victim_hits) /
			max(victim_stride, 1)
		if cold_only {
			stat := manager.access[stat_index]
			if (stat.touched && stat.last_step >= step-min(step, 1)) ||
			   victim_per_byte >= incoming_value {
				continue
			}
		}
		if manager.slab_for_expert[stat_index] < 0 ||
		   (margin > 0 && victim_layer == layer && slice.contains(selected, u32(slab.expert))) {
			continue
		}
		if slab.prefill_hits > 0 {
			better := victim_per_byte < transient_value ||
				(victim_per_byte == transient_value &&
				 slab.prefill_hits < manager.slabs[transient].prefill_hits)
			if !manager.variable_sizes {
				better = transient < 0 || slab.prefill_hits < manager.slabs[transient].prefill_hits
			}
			if can_grow && better {
				transient = slab_index
				transient_value = victim_per_byte
			}
			continue
		}
		if victim_layer != layer && manager.decode_layers[victim_layer].protected_slabs <= floor {
			continue
		}
		stat := manager.access[stat_index]
		if victim_per_byte < victim_value ||
		   (victim_per_byte == victim_value && stat.last_step < victim_step) {
			victim = slab_index
			victim_value = victim_per_byte
			victim_step = stat.last_step
		}
	}
	if transient >= 0 {
		if move_ns > 0 {
			if !manager.variable_sizes {
				if incoming_benefit <= transient_value+move_ns {
					return -1
				}
			} else if incoming_value <= transient_value {
				return -1
			}
		}
		return transient
	}
	margin_value := residency_decode_benefit(manager, layer, f64(margin)) / max(incoming_stride, 1)
	if margin > 0 {
		if manager.variable_sizes {
			if incoming_value < victim_value + max(margin_value, victim_value/4) {
				return -1
			}
		} else if incoming_benefit < victim_value + max(margin_value, victim_value/4, move_ns) {
			return -1
		}
	}
	return victim
}

@(private)
residency_touch_decode :: proc(manager: ^Residency_Manager, layer, expert: int, step: u64) {
	stat := &manager.access[layer*manager.expert_count+expert]
	aged_hits := residency_decode_hits(stat^, step)
	stat.hits = min(aged_hits, max(u32)-1)+1
	long_epoch := step / TIER_HEAT_LONG_INTERVAL
	long := residency_long_hits(stat^, step)
	stat.long_hits = min(long, max(u32)-1)+1
	stat.long_epoch = long_epoch
	stat.last_step = step
	stat.decay_epoch = step / RESIDENCY_DECAY_INTERVAL
	stat.touched = true
}

@(private)
residency_decode_free_slab :: proc(manager: ^Residency_Manager, layer: int) -> int {
	return residency_decode_free_slab_expert(manager, layer, 0)
}

@(private)
residency_decode_free_slab_expert :: proc(manager: ^Residency_Manager, layer, expert: int) -> int {
	floor := residency_decode_floor(manager)
	can_grow := manager.decode_layers[layer].protected_slabs < floor ||
	            residency_shared_space(manager, floor)
	if !can_grow {
		return -1
	}
	return residency_open_slab(manager, layer, expert)
}

@(private)
residency_admit_decode :: proc(
	manager: ^Residency_Manager,
	layer, expert: int,
	step: u64,
	promotion_cap: int,
	margin: u32,
	selected: []u32,
	fill_cap := -1,
	move_ns := 0.0,
) -> Residency_Access {
	tracy.zone("residency.admit_decode")
	if step != manager.step {
		manager.step = step
		manager.promotions_this_step = 0
		manager.fills_this_step = 0
	}
	index := layer*manager.expert_count+expert
	stat := &manager.access[index]
	slab := int(manager.slab_for_expert[index])
	if slab >= 0 {
		floor := residency_decode_floor(manager)
		if manager.slabs[slab].prefill_hits > 0 && promotion_cap > 0 &&
		   stat.hits >= manager.promote_min_hits &&
		   (manager.decode_layers[layer].protected_slabs < floor ||
		    residency_shared_space(manager, floor)) {
			manager.slabs[slab].prefill_hits = 0
			manager.decode_layers[layer].protected_slabs += 1
			manager.decode_layers[layer].transient_slabs -= 1
		}
		return .Hit
	}
	if slab == int(RESIDENCY_UPLOAD_PENDING) ||
	   manager.total_slabs == 0 ||
	   stat.hits < manager.promote_min_hits ||
	   (stat.demoted && step-min(step, stat.demote_step) < manager.promote_cooldown_steps) {
		return .Miss
	}
	slab = residency_decode_free_slab_expert(manager, layer, expert)
	if slab >= 0 && fill_cap >= 0 {
		if manager.fills_this_step >= fill_cap {
			return .Miss
		}
		manager.fills_this_step += 1
	} else {
		if manager.promotions_this_step >= promotion_cap {
			return .Miss
		}
		if slab < 0 {
		slab = residency_decode_victim(manager, layer, expert, step, residency_expert_score(stat^, step), margin, selected, move_ns = move_ns)
			if slab < 0 {
				return .Miss
			}
			residency_evict_slab(manager, slab, step)
		}
		manager.promotions_this_step += 1
	}
	residency_place_expert(manager, slab, layer, expert)
	stat.demoted = false
	manager.promotions += 1
	return .Promoted
}

@(private)
residency_record_decode :: proc(
	manager: ^Residency_Manager,
	layer, expert: int,
	step: u64,
	promotion_cap: int,
	margin: u32,
	selected: []u32,
	fill_cap := -1,
) -> Residency_Access {
	if layer < 0 || layer >= manager.layer_count || expert < 0 || expert >= manager.expert_count {
		return .Miss
	}
	residency_touch_decode(manager, layer, expert, step)
	if residency_slab_for(manager, layer, expert) >= 0 {
		manager.expert_hits += 1
	} else {
		manager.expert_misses += 1
	}
	return residency_admit_decode(manager, layer, expert, step, promotion_cap, margin, selected, fill_cap)
}

@(private)
residency_prefill_lookup :: proc(manager: ^Residency_Manager, layer, expert: int, count: u32) -> Residency_Access {
	if layer < 0 || layer >= manager.layer_count || expert < 0 || expert >= manager.expert_count || count == 0 {
		return .Miss
	}
	residency_sketch_add(manager, layer, expert, count)
	manager.access[layer*manager.expert_count+expert].touched = true
	slab := residency_slab_for(manager, layer, expert)
	if slab < 0 {
		manager.expert_misses += u64(count)
		return .Miss
	}
	manager.expert_hits += u64(count)
	if manager.slabs[slab].prefill_hits > 0 {
		manager.slabs[slab].prefill_hits = count
	}
	return .Hit
}

@(private)
residency_prefill_admit :: proc(
	manager: ^Residency_Manager,
	layer, expert: int,
	count, margin: u32,
	selected: []i32 = nil,
) -> bool {
	tracy.zone("residency.admit_prefill")
	if count == 0 || count < manager.promote_min_hits || manager.total_slabs == 0 {
		return false
	}
	full_residency := residency_capacity(manager) >= len(manager.slab_for_expert)
	if manager.slab_for_expert[layer*manager.expert_count+expert] != -1 ||
	   (!full_residency && residency_sketch_count(manager, layer, expert) < RESIDENCY_PREFILL_MIN_SKETCH) {
		return false
	}
	floor := manager.warm_start ? residency_decode_floor(manager) : 0
	layer_state := &manager.decode_layers[layer]
	can_grow := floor == 0 || layer_state.protected_slabs+layer_state.transient_slabs < floor ||
	            residency_shared_space(manager, floor, include_transient = true)
	slab_index := residency_next_slab(manager, layer, expert)
	if !can_grow || slab_index < 0 || (len(manager.pools) == 0 && slab_index >= manager.total_slabs) {
		slab_index = -1
		victim_hits := max(u32)
		first, end := residency_slab_range(manager, layer, expert)
		for index in first ..< end {
			slab := manager.slabs[index]
			if !slab.occupant {
				if !can_grow || residency_slab_offline(manager, index) {
					continue
				}
				slab_index = index
				victim_hits = 0
				break
			}
			if residency_slab_upload_pending(manager, slab) ||
			   (int(slab.layer) == layer && slice.contains(selected, slab.expert)) {
				continue
			}
			victim_layer := &manager.decode_layers[slab.layer]
			if int(slab.layer) != layer && victim_layer.protected_slabs+victim_layer.transient_slabs <= floor {
				continue
			}
			if slab.prefill_hits > 0 && (slab_index < 0 || slab.prefill_hits < victim_hits) {
				slab_index = index
				victim_hits = slab.prefill_hits
			}
		}
		if slab_index < 0 || (margin > 0 && u64(count) < u64(victim_hits)+u64(max(margin, victim_hits/4))) {
			return false
		}
	}
	residency_evict_slab(manager, slab_index, manager.step)
	residency_place_expert(manager, slab_index, layer, expert, count)
	manager.promotions += 1
	return true
}

// residency_slab_score ranks a resident expert by decayed value for each byte.
@(private)
residency_slab_score :: proc(manager: ^Residency_Manager, slab_index: int, step: u64) -> f64 {
	slab := &manager.slabs[slab_index]
	if !slab.occupant {
		return 0
	}
	index := int(slab.layer) * manager.expert_count + int(slab.expert)
	if index < 0 || index >= len(manager.access) {
		return 0
	}
	stat := &manager.access[index]
	benefit := residency_decode_benefit(manager, int(slab.layer), residency_expert_score(stat^, step))
	return benefit / residency_rank_bytes(manager, int(slab.layer), int(slab.expert))
}

// residency_decayed_hits halves a hit count every RESIDENCY_DECAY_INTERVAL
// steps, so an expert that was hot a thousand steps ago no longer outranks one
// that is hot now.
@(private)
residency_decayed_hits :: proc(hits: u32, age_steps: u64) -> u64 {
	shifts := age_steps / RESIDENCY_DECAY_INTERVAL
	if shifts >= 32 {
		return 0
	}
	return u64(hits) >> u32(shifts)
}

// saturating_add adds two u64 values without wrapping.
@(private)
saturating_add :: proc(a, b: u64) -> u64 {
	sum := a + b
	if sum < a {
		return max(u64)
	}
	return sum
}
