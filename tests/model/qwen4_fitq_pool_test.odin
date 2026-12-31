package model

import "core:testing"

@(test)
test_fitq_residency_record_stat_preserves_slots :: proc(t: ^testing.T) {
	layout := Residency_Layout{
		dense_vram_bytes  = 0,
		kv_ssm_vram_bytes = 0,
		expert_slab_bytes = 1024,
		vram_budget_bytes = 2048,
	}
	manager: Residency_Manager
	err := residency_manager_init(&manager, layout, 1, 4, context.allocator)
	testing.expect(t, err == .None, "residency_manager_init failed")
	defer residency_manager_destroy(&manager)

	// Record repeated accesses to experts that are not resident: stats must
	// update for disk profile persistence, but slot tables must stay untouched.
	for step in u64(1) ..< 16 {
		residency_record_stat(&manager, 0, 0, step)
		residency_record_stat(&manager, 0, 1, step)
		residency_record_stat(&manager, 0, 2, step)
		residency_record_stat(&manager, 0, 3, step)
	}
	for eid in 0 ..< 4 {
		testing.expect_value(t, manager.slab_for_expert[eid], i32(-1))
		testing.expect(t, manager.access[eid].touched, "expected access stat touched")
		testing.expect_value(t, manager.access[eid].hits, u32(15))
	}
	for s in manager.slabs {
		testing.expect(t, !s.occupant, "residency_record_stat must not place experts")
	}
}

@(test)
test_fitq_lru_victim_monotonic_epoch_on_rewind :: proc(t: ^testing.T) {
	p: Qwen4_Vk_Fitq_Pool
	append(&p.residency.pools, Qwen4_Slab_Class{first = 0, count = 2, capacity = 2, stride = 1024})
	defer delete(p.residency.pools)
	owners := [2]i32{0, 1}
	inflight := [2]bool{false, false}
	epochs := [2]u64{100, 100} // used at high pos/epoch earlier
	last_use := [2]u64{10, 20}
	p.slot_owner = owners[:]
	p.slot_in_flight = inflight[:]
	p.slot_in_use_pos = epochs[:]
	p.last_use = last_use[:]

	// If a caller pinned by raw pos and rewound to pos=5, every slot would be
	// blocked. With monotonic epoch 101 > 100, LRU victim selection still works.
	testing.expect_value(t, qwen4_vk_fitq_pool_lru_victim(&p, 0, max(u64), 5), -1)
	testing.expect_value(t, qwen4_vk_fitq_pool_lru_victim(&p, 0, max(u64), 101), 0)
}
