package model

import "core:testing"

@(test)
warm_expert_cache_policy :: proc(t: ^testing.T) {
	cache: Warm_Expert_Cache
	budget := u64(96 + 64 * size_of(int) + 2 * (16 + size_of(Warm_Expert_Slot)))
	testing.expect(t, warm_expert_cache_init(&cache, budget, 32, 32, 32, 16, 2, 32))
	defer warm_expert_cache_destroy(&cache)
	testing.expect(t, cache.capacity_bytes == 32)
	data := [4]u8{1, 2, 3, 4}
	for layer in 0 ..< 2 {
		for expert in 0 ..< 32 {
			key := Expert_Key{u32(layer), u32(expert)}
			testing.expect(t, warm_expert_cache_pin(&cache, key) == nil)
			testing.expect(t, warm_expert_cache_admit(&cache, key, data[:]) == nil)
		}
	}
	testing.expect(t, cache.misses == 64 && cache.admits == 0 && cache.used_bytes == 0)
	first := warm_expert_cache_admit(&cache, {0, 0}, data[:])
	second := warm_expert_cache_admit(&cache, {1, 0}, data[:])
	testing.expect(t, first != nil && second != nil && first != second)
	testing.expect(t, warm_expert_cache_admit(&cache, {0, 1}, data[:]) == nil)
	warm_expert_cache_unpin(&cache, second)
	third := warm_expert_cache_admit(&cache, {0, 1}, data[:])
	testing.expect(t, third == second && cache.evictions == 1 && cache.used_bytes == 8)
	testing.expect(t, warm_expert_cache_pin(&cache, {1, 0}) == nil)
	counter: Counting_Allocator
	{
		context.allocator = counting_allocator(&counter)
		for _ in 0 ..< 1000 {
			slot := warm_expert_cache_pin(&cache, {0, 0})
			warm_expert_cache_unpin(&cache, slot)
		}
	}
	testing.expect(t, counter.allocations == 0 && cache.hits == 1000 && first.pins == 1)
	other := warm_expert_cache_pin(&cache, {0, 0})
	warm_expert_cache_evict_promoted(&cache, {0, 0})
	warm_expert_cache_unpin(&cache, first)
	testing.expect(t, warm_expert_cache_pin(&cache, {0, 0}) == nil && other.data[2] == 3)
	testing.expect(t, cache.used_bytes == 8 && cache.promoted_evictions == 1)
	warm_expert_cache_unpin(&cache, other)
	warm_expert_cache_unpin(&cache, third)
	testing.expect(t, cache.used_bytes == 4)
	warm_expert_cache_evict_promoted(&cache, {0, 1})
	testing.expect(t, cache.used_bytes == 0 && cache.promoted_evictions == 2)
}

@(test)
warm_expert_cache_no_headroom :: proc(t: ^testing.T) {
	cache: Warm_Expert_Cache
	testing.expect(t, warm_expert_cache_init(&cache, 128, 100, 100, 100, 16, 1, 1))
	defer warm_expert_cache_destroy(&cache)
	testing.expect(t, cache.capacity_bytes == 0 && warm_expert_cache_pin(&cache, {}) == nil)
}
