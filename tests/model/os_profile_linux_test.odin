package model

import "core:testing"

@(private = "file")
OS_TEST_GIB :: u64(1) << 30

@(private = "file")
OS_TEST_MIB :: u64(1) << 20

@(test)
os_profile_simulated_capacities :: proc(t: ^testing.T) {
	host := os_test_rx580_host()
	snap := os_profile_limit_snapshot(host, 4096 * OS_TEST_MIB, 8192 * OS_TEST_MIB)
	testing.expect_value(t, snap.vram_total_bytes, 4 * OS_TEST_GIB)
	testing.expect_value(t, snap.mem_available_bytes, 8 * OS_TEST_GIB)
	testing.expect_value(t, os_profile_compute_budget(.Balanced, snap).vram_budget_bytes, 2560 * OS_TEST_MIB)
	testing.expect_value(t, os_profile_compute_budget(.Performance, snap).vram_budget_bytes, 2816 * OS_TEST_MIB)
	testing.expect_value(t, os_profile_limit_snapshot(host, 0, 0), host)
	testing.expect_value(t, os_profile_limit_snapshot(host, 16 * OS_TEST_GIB, 64 * OS_TEST_GIB), host)
	host.vram_used_bytes = 2 * OS_TEST_GIB
	busy := os_profile_limit_snapshot(host, 4 * OS_TEST_GIB, 0)
	testing.expect_value(t, busy.vram_total_bytes, 4 * OS_TEST_GIB)
	testing.expect_value(t, busy.vram_used_bytes, u64(0))
	host.vram_used_bytes = 5 * OS_TEST_GIB
	tight := os_profile_limit_snapshot(host, 4 * OS_TEST_GIB, 0)
	testing.expect_value(t, tight.vram_total_bytes, 4 * OS_TEST_GIB)
	testing.expect_value(t, tight.vram_used_bytes, 1 * OS_TEST_GIB)
	host.vram_used_bytes = 8 * OS_TEST_GIB
	full := os_profile_limit_snapshot(host, 4 * OS_TEST_GIB, 0)
	testing.expect_value(t, full.vram_used_bytes, full.vram_total_bytes)
}

// os_test_rx580_host is an 8 GiB RX 580 on a 31 GiB Ryzen 5700X (8c/16t) with
// 18 GiB of RAM available and nothing else using VRAM.
@(private = "file")
os_test_rx580_host :: proc() -> Linux_Resource_Snapshot {
	return Linux_Resource_Snapshot {
		mem_total_bytes = u64(31) * OS_TEST_GIB,
		mem_available_bytes = u64(18) * OS_TEST_GIB,
		vram_total_bytes = u64(8) * OS_TEST_GIB,
		vram_used_bytes = 0,
		physical_cores = 8,
		logical_cores = 16,
	}
}

@(test)
os_profile_vram_budget_never_crosses_the_total_used_ceiling :: proc(t: ^testing.T) {
	snap := Linux_Resource_Snapshot {
		mem_available_bytes = u64(24) * OS_TEST_GIB,
		vram_total_bytes    = u64(12) * OS_TEST_GIB,
		vram_used_bytes     = u64(1) * OS_TEST_GIB,
		physical_cores      = 8,
		logical_cores       = 16,
	}
	for profile in Execution_Profile {
		budget := os_profile_compute_budget(profile, snap)
		ceiling := os_profile_vram_total_used_ceiling(profile, snap.vram_total_bytes)
		testing.expect(
			t,
			snap.vram_used_bytes + budget.vram_budget_bytes <= ceiling,
			"total VRAM use cannot cross the profile ceiling",
		)
		testing.expect(
			t,
			ceiling <= snap.vram_total_bytes,
			"the profile ceiling cannot exceed the card",
		)
	}
}

@(test)
os_profile_balanced_vram_shrinks_with_live_use :: proc(t: ^testing.T) {
	snap := os_test_rx580_host()
	snap.vram_used_bytes = u64(6) * OS_TEST_GIB
	budget := os_profile_compute_budget(.Balanced, snap)
	// Free VRAM is 2 GiB; the 1 GiB margin would leave 1 GiB, but the 6.5 GiB
	// ceiling on an 8 GiB card leaves only 0.5 GiB on top of the 6 GiB already in
	// use.
	testing.expect_value(t, budget.vram_budget_bytes, OS_TEST_GIB / 2)

	snap.vram_used_bytes = u64(8) * OS_TEST_GIB
	budget = os_profile_compute_budget(.Balanced, snap)
	testing.expect_value(t, budget.vram_budget_bytes, u64(0))
}

@(test)
os_profile_small_host_budgets_never_go_negative :: proc(t: ^testing.T) {
	low_ram := Linux_Resource_Snapshot {
		mem_total_bytes     = u64(4) * OS_TEST_GIB,
		mem_available_bytes = u64(1) * OS_TEST_GIB,
		physical_cores      = 2,
		logical_cores       = 4,
	}
	balanced := os_profile_compute_budget(.Balanced, low_ram)
	testing.expect_value(t, balanced.ram_budget_bytes, u64(0))
	testing.expect_value(t, balanced.vram_budget_bytes, u64(0))
	testing.expect_value(t, balanced.threads, 2)

	performance := os_profile_compute_budget(.Performance, low_ram)
	testing.expect_value(t, performance.ram_budget_bytes, u64(512) * OS_TEST_MIB)
	testing.expect_value(t, performance.threads, 2)

	empty := os_profile_compute_budget(.Balanced, Linux_Resource_Snapshot{})
	testing.expect_value(t, empty.threads, 1)
	testing.expect_value(t, empty.ram_budget_bytes, u64(0))
}

@(test)
linux_resource_snapshot_probe_reads_live_host :: proc(t: ^testing.T) {
	snap := linux_resource_snapshot_probe()
	testing.expect(t, snap.mem_total_bytes > 0, "MemTotal must be read from /proc/meminfo")
	testing.expect(t, snap.mem_available_bytes > 0, "MemAvailable must be read from /proc/meminfo")
	testing.expect(
		t,
		snap.mem_available_bytes <= snap.mem_total_bytes,
		"available RAM cannot exceed total",
	)
	testing.expect(t, snap.logical_cores > 0, "at least one logical CPU is required")
	testing.expect(
		t,
		snap.physical_cores > 0 && snap.physical_cores <= snap.logical_cores,
		"physical cores must fit in logical CPUs",
	)

	budget := os_profile_compute_budget(.Balanced, snap)
	testing.expect(
		t,
		budget.threads >= 1 && budget.threads <= snap.logical_cores,
		"balanced threads must be in range",
	)
	testing.expect(
		t,
		budget.ram_budget_bytes <= snap.mem_available_bytes,
		"balanced RAM budget cannot exceed available RAM",
	)
	testing.expect(
		t,
		budget.vram_budget_bytes <= os_profile_vram_total_used_ceiling(
			.Balanced,
			snap.vram_total_bytes,
		),
		"VRAM budget cannot cross the profile ceiling",
	)
}
