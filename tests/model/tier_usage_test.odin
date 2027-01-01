package model

import "core:testing"

@(test)
tier_heat_decays_once_per_interval :: proc(t: ^testing.T) {
	heat := tier_heat_new(0)
	testing.expect_value(t, heat.hits, u16(1))
	testing.expect_value(t, tier_heat_decayed(heat, 0), u32(1))
	testing.expect_value(t, tier_heat_decayed(heat, 2 * TIER_HEAT_DECAY_INTERVAL), u32(0))

	tier_heat_record(&heat, TIER_HEAT_DECAY_INTERVAL)
	tier_heat_record(&heat, TIER_HEAT_DECAY_INTERVAL)
	testing.expect_value(t, heat.hits, u16(2))
	testing.expect_value(t, tier_heat_decayed(heat, 2 * TIER_HEAT_DECAY_INTERVAL), u32(1))
}

@(test)
tier_heat_epoch_wraps_without_underflow :: proc(t: ^testing.T) {
	wrap := u64(max(u16)) + 1
	heat := Tier_Heat{hits = 8, epoch = u16(wrap - 1)}
	testing.expect_value(t, tier_heat_decayed(heat, wrap*TIER_HEAT_DECAY_INTERVAL), u32(4))
}

// tier_heat_policy_sequence runs a small LRU cache over `sequence` under the
// named policy and returns its hit rate. `mode` selects "lru", "recent" (a
// single decaying window, the old policy) or "combined" (long plus recent).
@(private = "file")
tier_heat_policy_sequence :: proc(sequence: []int, capacity: int, mode: string) -> f64 {
	cache: [dynamic]int = make([dynamic]int, 0, capacity)
	defer delete(cache)
	heat := make([]Tier_Heat, 60)
	defer delete(heat)
	last := make([]int, 60)
	defer delete(last)
	hits := 0
	for value, step_index in sequence {
		step := u64(step_index)
		hit := false
		for entry in cache {
			if entry == value {
				hit = true
				break
			}
		}
		if hit {
			hits += 1
		} else if len(cache) < capacity {
			append(&cache, value)
		} else {
			victim := 0
			for index in 1 ..< len(cache) {
				candidate := cache[index]
				best := cache[victim]
				if mode == "lru" {
					if last[candidate] < last[best] {
						victim = index
					}
					continue
				}
				value_candidate := mode == "recent" ? f32(tier_heat_decayed(heat[candidate], step)) : tier_heat_score(heat[candidate], step)
				value_best := mode == "recent" ? f32(tier_heat_decayed(heat[best], step)) : tier_heat_score(heat[best], step)
				if value_candidate < value_best ||
				   (value_candidate == value_best && last[candidate] < last[best]) {
					victim = index
				}
			}
			cache[victim] = value
		}
		last[value] = step_index
		if mode != "lru" {
			if mode == "recent" {
				heat[value].hits = u16(min(u32(heat[value].hits)+1, u32(max(u16))))
				heat[value].epoch = u16(step / TIER_HEAT_DECAY_INTERVAL)
			} else {
				tier_heat_record(&heat[value], step)
			}
		}
	}
	return f64(hits) / f64(len(sequence))
}

// tier_heat_lcg is the deterministic generator of the behavior sequence.
@(private = "file")
tier_heat_lcg :: proc(state: ^u64) -> int {
	state^ = (state^*1103515245+12345) & 0x7fffffff
	return int(state^)
}

// tier_heat_build_sequence makes a programming task of 3000 accesses over
// experts 0..11, a 300-access research task over experts 20..31, and a
// programming task of 3000 accesses again. Each access picks a hot expert with
// probability `percent`, else a random expert from 0..59.
@(private = "file")
tier_heat_build_sequence :: proc(percent: int) -> []int {
	sequence := make([]int, 6300)
	state: u64 = 2
	for index in 0 ..< len(sequence) {
		hot_base := 0
		hot_count := 12
		if index >= 3000 && index < 3300 {
			hot_base = 20
		}
		expert := 0
		if tier_heat_lcg(&state) % 100 < percent {
			expert = hot_base + tier_heat_lcg(&state) % hot_count
		} else {
			expert = tier_heat_lcg(&state) % 60
		}
		sequence[index] = expert
	}
	return sequence
}

// tier_heat_mixes_long_and_recent_use runs a programming task, a short
// research task and a programming task again against a cache smaller than the
// combined hot set. The combined long-plus-recent policy keeps the long-term
// programming experts and learns the research experts fast, so it beats LRU
// and does not lose to the single-window recent policy.
@(test)
tier_heat_mixes_long_and_recent_use :: proc(t: ^testing.T) {
	sequence := tier_heat_build_sequence(35)
	defer delete(sequence)
	lru := tier_heat_policy_sequence(sequence, 11, "lru")
	recent := tier_heat_policy_sequence(sequence, 11, "recent")
	combined := tier_heat_policy_sequence(sequence, 11, "combined")
	testing.expectf(t, combined >= recent, "combined %.4f must not lose to recent %.4f", combined, recent)
	testing.expectf(t, combined > lru, "combined %.4f must beat LRU %.4f", combined, lru)
}
