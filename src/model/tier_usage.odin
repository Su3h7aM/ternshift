package model

// TIER_HEAT_RECENT_INTERVAL is the number of accesses between two halvings of
// the recent half of a tier entry's score. TIER_HEAT_LONG_INTERVAL is the
// number for the long half. The combined score is
// `long + TIER_HEAT_RECENT_WEIGHT * recent`: a short task changes `recent`
// fast, and hours of use stay in `long`. This is the frequency-and-recency
// split of W-TinyLFU (Einziger, Friedman and Manes, "TinyLFU: A Highly
// Efficient Cache Admission Policy", 2014) and ARC (Megiddo and Modha, "ARC:
// A Self-Tuning, Low Overhead Replacement Cache", FAST 2003), applied to an
// eviction score with exponential halving instead of a fixed window.
TIER_HEAT_RECENT_INTERVAL :: u64(64)
TIER_HEAT_LONG_INTERVAL :: u64(1024)
TIER_HEAT_RECENT_WEIGHT :: f32(8)

// TIER_HEAT_ACCESS_INTERVAL is how many routed expert accesses pass between
// two checks of the periodic profile save. A save happens only when this many
// accesses were recorded, so the SSD write volume stays bounded.
TIER_HEAT_ACCESS_INTERVAL :: u64(4096)

// TIER_HEAT_DECAY_INTERVAL is the former single-window interval, kept for
// the PLE row cache and for readers of the old profile scores.
TIER_HEAT_DECAY_INTERVAL :: u64(64)

// Tier_Heat_Row is one sparse persisted heat entry for a PLE table row.
// `score` uses the same decaying-hit scale as the expert profile.
Tier_Heat_Row :: struct {
	row:   u64,
	score: f32,
}

// Tier_Heat is the compact in-cache heat of one PLE row. `hits` and `epoch`
// are the recent half. `long_hits` and `long_epoch` are the long half.
Tier_Heat :: struct {
	hits:        u16,
	epoch:       u16,
	long_hits:   u16,
	long_epoch:  u16,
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

// tier_heat_record adds `weight` to an entry after applying the decay since its
// stored epoch.
tier_heat_record :: proc(heat: ^Tier_Heat, step: u64, weight: u32 = 1) {
	recent := tier_heat_decayed(heat^, step) + weight
	long_epoch := step / TIER_HEAT_LONG_INTERVAL
	long := tier_heat_decayed_u32(u32(heat.long_hits), u64(heat.long_epoch), long_epoch) + weight
	heat^ = {
		hits       = u16(min(recent, u32(max(u16)))),
		epoch      = u16(tier_heat_epoch(step)),
		long_hits  = u16(min(long, u32(max(u16)))),
		long_epoch = u16(long_epoch),
	}
}

// tier_heat_score returns the combined long-and-recent score of an entry.
tier_heat_score :: proc(heat: Tier_Heat, step: u64) -> f32 {
	recent := tier_heat_decayed(heat, step)
	long := tier_heat_decayed_u32(u32(heat.long_hits), u64(heat.long_epoch), step/TIER_HEAT_LONG_INTERVAL)
	return f32(long) + TIER_HEAT_RECENT_WEIGHT*f32(recent)
}

// tier_heat_new returns the heat of an entry recorded for the first time.
tier_heat_new :: proc(step: u64) -> Tier_Heat {
	return {
		hits       = 1,
		epoch      = u16(tier_heat_epoch(step)),
		long_hits  = 1,
		long_epoch = u16(step/TIER_HEAT_LONG_INTERVAL),
	}
}
