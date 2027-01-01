package model

import "core:testing"

@(test)
tier_heat_decays_once_per_interval :: proc(t: ^testing.T) {
	heat := tier_heat_new(0)
	testing.expect_value(t, heat.hits, u16(1))
	testing.expect_value(t, tier_heat_decayed(heat, 0), u32(1))
	testing.expect_value(t, tier_heat_decayed(heat, TIER_HEAT_DECAY_INTERVAL), u32(0))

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
