package model

import "core:mem"
import tracy "../tracy"

Expert_Key :: struct {
	layer, expert: u32,
}

Warm_Expert_Slot :: struct {
	key: Expert_Key,
	data: []u8,
	pins: int,
	recent, promoted: bool,
}

// One scheduler owns mutations. Consumers borrow pinned bytes until release.
Warm_Expert_Cache :: struct {
	allocator: mem.Allocator,
	arena: []u8,
	slots: []Warm_Expert_Slot,
	directory: []int,
	experts, stride, hand: int,
	hits, misses, admits, evictions, promoted_evictions: u64,
	bytes_read_cold, used_bytes, capacity_bytes: u64,
}

warm_expert_cache_init :: proc(
	cache: ^Warm_Expert_Cache,
	ram_budget_bytes, dense_bytes, runtime_bytes, os_margin_bytes, expert_bytes: u64,
	layers, experts: int,
	allocator := context.allocator,
) -> (ok: bool) {
	if layers <= 0 || experts <= 0 || layers > max(int) / size_of(int) / experts ||
	   expert_bytes == 0 || expert_bytes > u64(max(int)) {
		return false
	}
	cache^ = {allocator = allocator, experts = experts, stride = int(expert_bytes)}
	remaining := ram_budget_bytes
	for cost in ([4]u64{dense_bytes, runtime_bytes, os_margin_bytes, u64(layers * experts * size_of(int))}) {
		remaining -= min(remaining, cost)
	}
	count := int(min(u64(layers * experts), min(remaining, u64(max(int))) / (expert_bytes + size_of(Warm_Expert_Slot))))
	if count == 0 {
		return true
	}
	defer if !ok {
		warm_expert_cache_destroy(cache)
	}
	err: mem.Allocator_Error
	cache.directory, err = make([]int, layers * experts, allocator)
	if err != nil {
		return false
	}
	cache.slots, err = make([]Warm_Expert_Slot, count, allocator)
	if err != nil {
		return false
	}
	cache.arena, err = make([]u8, count * cache.stride, allocator)
	cache.capacity_bytes = u64(len(cache.arena))
	return err == nil
}

warm_expert_cache_destroy :: proc(cache: ^Warm_Expert_Cache) {
	for slot in cache.slots {
		assert(slot.pins == 0)
	}
	delete(cache.arena, cache.allocator)
	delete(cache.slots, cache.allocator)
	delete(cache.directory, cache.allocator)
	cache^ = {}
}

// Zero is unseen, -1 is a single touch, positive values are slot index + 1.
@(private)
warm_directory_entry :: proc(cache: ^Warm_Expert_Cache, key: Expert_Key) -> ^int {
	if u64(key.expert) >= u64(cache.experts) || u64(key.layer) >= u64(len(cache.directory) / cache.experts) {
		return nil
	}
	return &cache.directory[int(key.layer) * cache.experts + int(key.expert)]
}

warm_expert_cache_pin :: proc(cache: ^Warm_Expert_Cache, key: Expert_Key) -> ^Warm_Expert_Slot {
	entry := warm_directory_entry(cache, key)
	if entry == nil || entry^ <= 0 {
		cache.misses += 1
		return nil
	}
	slot := &cache.slots[entry^ - 1]
	slot.pins += 1
	slot.recent = true
	cache.hits += 1
	return slot
}

@(private)
warm_clear_slot :: proc(cache: ^Warm_Expert_Cache, slot: ^Warm_Expert_Slot) {
	cache.used_bytes -= u64(len(slot.data))
	slot^ = {}
}

warm_expert_cache_unpin :: proc(cache: ^Warm_Expert_Cache, slot: ^Warm_Expert_Slot) {
	assert(slot.pins > 0)
	slot.pins -= 1
	if slot.pins == 0 && slot.promoted {
		warm_clear_slot(cache, slot)
	}
}

// Call once per completed miss. A rejected admission leaves the caller's
// scratch as the streaming source. No incomplete fill is ever published.
warm_expert_cache_admit :: proc(cache: ^Warm_Expert_Cache, key: Expert_Key, data: []u8) -> ^Warm_Expert_Slot {
	tracy.zone("cache.warm_admit")
	entry := warm_directory_entry(cache, key)
	if entry == nil || entry^ > 0 || len(data) == 0 || len(data) > cache.stride {
		return nil
	}
	if entry^ == 0 {
		entry^ = -1
		return nil
	}
	for _ in 0 ..< 2 * len(cache.slots) {
		index := cache.hand
		cache.hand = (index + 1) % len(cache.slots)
		slot := &cache.slots[index]
		if slot.pins > 0 {
			continue
		}
		if slot.recent {
			slot.recent = false
			continue
		}
		if len(slot.data) > 0 {
			warm_directory_entry(cache, slot.key)^ = 0
			cache.evictions += 1
			warm_clear_slot(cache, slot)
		}
		start := index * cache.stride
		slot^ = {key = key, data = cache.arena[start:start + len(data)], pins = 1, recent = true}
		copy(slot.data, data)
		entry^ = index + 1
		cache.admits += 1
		cache.used_bytes += u64(len(data))
		return slot
	}
	return nil
}

// Only the owner of a successful persistent VRAM promotion calls this.
warm_expert_cache_evict_promoted :: proc(cache: ^Warm_Expert_Cache, key: Expert_Key) {
	entry := warm_directory_entry(cache, key)
	if entry == nil {
		return
	}
	index := entry^ - 1
	entry^ = 0
	if index >= 0 {
		slot := &cache.slots[index]
		slot.promoted = true
		cache.promoted_evictions += 1
		if slot.pins == 0 {
			warm_clear_slot(cache, slot)
		}
	}
}
