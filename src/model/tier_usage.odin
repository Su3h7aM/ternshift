package model

// TIER_HEAT_DECAY_INTERVAL is the number of accesses between two halvings of
// a tier entry's hit count. Experts and PLE rows use the same rule, so a
// popular entry ages out at the same rate in both tiers.
TIER_HEAT_DECAY_INTERVAL :: u64(64)

// Tier_Heat_Row is one sparse persisted heat entry for a PLE table row.
// `score` uses the same decaying-hit scale as the expert profile.
Tier_Heat_Row :: struct {
	row:   u64,
	score: f32,
}

// Tier_Heat is the compact in-cache heat of one PLE row. The epoch counts
// decay intervals modulo 65536, which is enough for over four million
// accesses between wraps.
Tier_Heat :: struct {
	hits:  u16,
	epoch: u16,
}

// tier_heat_decayed_u32 returns the hit count of an entry after the halvings
// between `stored_epoch` and `epoch`. Counts that would decay to zero do.
tier_heat_decayed_u32 :: proc(hits: u32, stored_epoch, epoch: u64) -> u32 {
	shifts := epoch - min(epoch, stored_epoch)
	return hits >> shifts if shifts < 32 else 0
}

// tier_heat_epoch returns the decay epoch of an access counter.
tier_heat_epoch :: proc(step: u64) -> u64 {
	return step / TIER_HEAT_DECAY_INTERVAL
}

// tier_heat_decayed returns the current score of a compact PLE heat value.
tier_heat_decayed :: proc(heat: Tier_Heat, step: u64) -> u32 {
	epoch := u16(tier_heat_epoch(step))
	delta := (u64(epoch) + (1 << 16) - u64(heat.epoch)) & ((1 << 16) - 1)
	return u32(heat.hits) >> delta if delta < 32 else 0
}

// tier_heat_new returns the heat of an entry recorded for the first time.
tier_heat_new :: proc(step: u64) -> Tier_Heat {
	return {hits = 1, epoch = u16(tier_heat_epoch(step))}
}

// tier_heat_record adds `weight` to an entry after applying the decay since its
// stored epoch.
tier_heat_record :: proc(heat: ^Tier_Heat, step: u64, weight: u32 = 1) {
	hits := tier_heat_decayed(heat^, step) + weight
	heat^ = {
		hits  = u16(min(hits, u32(max(u16)))),
		epoch = u16(tier_heat_epoch(step)),
	}
}
