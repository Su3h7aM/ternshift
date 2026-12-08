package model

import "core:fmt"
import "core:strings"
import "core:sys/posix"
import "core:testing"

@(private = "file")
OS_TEST_GIB :: u64(1) << 30

@(private = "file")
OS_TEST_MIB :: u64(1) << 20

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
os_profile_defaults_to_desktop :: proc(t: ^testing.T) {
	testing.expect_value(t, Execution_Profile(0), Execution_Profile.Desktop)
	testing.expect_value(t, Resource_Budget{}.profile, Execution_Profile.Desktop)
}

@(test)
os_profile_desktop_budget_leaves_headroom_on_rx580 :: proc(t: ^testing.T) {
	budget := os_profile_compute_budget(.Desktop, os_test_rx580_host())
	testing.expect_value(t, budget.profile, Execution_Profile.Desktop)
	testing.expect_value(t, budget.threads, 6)
	testing.expect_value(t, budget.vram_budget_bytes, u64(4600) * OS_TEST_MIB)
	testing.expect_value(t, budget.ram_budget_bytes, u64(16) * OS_TEST_GIB)
	testing.expect(t, budget.apply_batch_scheduling, "desktop runs must request batch scheduling")
}

@(test)
os_profile_server_budget_uses_the_whole_rx580 :: proc(t: ^testing.T) {
	budget := os_profile_compute_budget(.Server, os_test_rx580_host())
	testing.expect_value(t, budget.profile, Execution_Profile.Server)
	testing.expect_value(t, budget.threads, 8)
	testing.expect_value(t, budget.vram_budget_bytes, u64(8192 - 768) * OS_TEST_MIB)
	testing.expect_value(t, budget.ram_budget_bytes, u64(17) * OS_TEST_GIB)
	testing.expect(t, !budget.apply_batch_scheduling, "server runs must not request batch scheduling")
}

@(test)
os_profile_desktop_vram_shrinks_to_keep_compositor_headroom :: proc(t: ^testing.T) {
	snap := os_test_rx580_host()
	snap.vram_used_bytes = u64(6) * OS_TEST_GIB
	budget := os_profile_compute_budget(.Desktop, snap)
	testing.expect_value(t, budget.vram_budget_bytes, u64(256) * OS_TEST_MIB)

	snap.vram_used_bytes = u64(8) * OS_TEST_GIB
	budget = os_profile_compute_budget(.Desktop, snap)
	testing.expect_value(t, budget.vram_budget_bytes, u64(0))
}

@(test)
os_profile_desktop_thread_count_follows_core_topology :: proc(t: ^testing.T) {
	smt_4c8t := Linux_Resource_Snapshot{physical_cores = 4, logical_cores = 8}
	testing.expect_value(t, os_profile_compute_budget(.Desktop, smt_4c8t).threads, 2)

	no_smt_4c := Linux_Resource_Snapshot{physical_cores = 4, logical_cores = 4}
	testing.expect_value(t, os_profile_compute_budget(.Desktop, no_smt_4c).threads, 2)

	single := Linux_Resource_Snapshot{physical_cores = 1, logical_cores = 1}
	testing.expect_value(t, os_profile_compute_budget(.Desktop, single).threads, 1)
	testing.expect_value(t, os_profile_compute_budget(.Server, single).threads, 1)
}

@(test)
os_profile_small_host_budgets_never_go_negative :: proc(t: ^testing.T) {
	low_ram := Linux_Resource_Snapshot {
		mem_total_bytes     = u64(4) * OS_TEST_GIB,
		mem_available_bytes = u64(1) * OS_TEST_GIB,
		physical_cores      = 2,
		logical_cores       = 4,
	}
	desktop := os_profile_compute_budget(.Desktop, low_ram)
	testing.expect_value(t, desktop.ram_budget_bytes, u64(0))
	testing.expect_value(t, desktop.vram_budget_bytes, u64(0))
	testing.expect_value(t, desktop.threads, 1)

	server := os_profile_compute_budget(.Server, low_ram)
	testing.expect_value(t, server.ram_budget_bytes, u64(0))
	testing.expect_value(t, server.threads, 2)

	empty := os_profile_compute_budget(.Desktop, Linux_Resource_Snapshot{})
	testing.expect_value(t, empty.threads, 1)
	testing.expect_value(t, empty.ram_budget_bytes, u64(0))
}

@(test)
os_profile_explicit_overrides_win_over_every_profile :: proc(t: ^testing.T) {
	snap := os_test_rx580_host()
	for profile in Execution_Profile {
		budget := os_profile_compute_budget(profile, snap, u64(2) * OS_TEST_GIB, u64(1) * OS_TEST_GIB, 3)
		testing.expect_value(t, budget.vram_budget_bytes, u64(2) * OS_TEST_GIB)
		testing.expect_value(t, budget.ram_budget_bytes, u64(1) * OS_TEST_GIB)
		testing.expect_value(t, budget.threads, 3)
	}
}

@(test)
linux_parse_meminfo_reads_named_totals :: proc(t: ^testing.T) {
	text := "MemTotal:       32768576 kB\nMemFree:           12345 kB\nMemAvailable:   18874368 kB\n"

	total, total_ok := linux_parse_meminfo_bytes(text, "MemTotal:")
	testing.expect(t, total_ok, "MemTotal must parse")
	testing.expect_value(t, total, u64(32768576) * 1024)

	available, available_ok := linux_parse_meminfo_bytes(text, "MemAvailable:")
	testing.expect(t, available_ok, "MemAvailable must parse")
	testing.expect_value(t, available, u64(18874368) * 1024)

	_, missing_ok := linux_parse_meminfo_bytes(text, "SwapTotal:")
	testing.expect(t, !missing_ok, "absent keys must not parse")

	_, garbage_ok := linux_parse_meminfo_bytes("MemTotal: nope kB\n", "MemTotal:")
	testing.expect(t, !garbage_ok, "non-numeric values must not parse")
}

@(test)
linux_parse_decimal_accepts_sysfs_values_only :: proc(t: ^testing.T) {
	value, ok := linux_parse_decimal_u64("  8589934592\n")
	testing.expect(t, ok, "sysfs byte count must parse")
	testing.expect_value(t, value, u64(8589934592))

	kib, kib_ok := linux_parse_decimal_u64("   1024 kB", " kB")
	testing.expect(t, kib_ok, "suffixed value must parse")
	testing.expect_value(t, kib, u64(1024))

	_, trailing_ok := linux_parse_decimal_u64("12x")
	testing.expect(t, !trailing_ok, "trailing junk must be rejected")
	_, empty_ok := linux_parse_decimal_u64("   ")
	testing.expect(t, !empty_ok, "empty input must be rejected")
	_, sign_ok := linux_parse_decimal_u64("-5")
	testing.expect(t, !sign_ok, "negative values must be rejected")
}

@(test)
linux_parse_cpu_topology_counts_smt_pairs :: proc(t: ^testing.T) {
	builder := strings.builder_make(context.temp_allocator)
	for cpu in 0 ..< 16 {
		fmt.sbprintf(&builder, "processor\t: %d\nphysical id\t: 0\ncore id\t\t: %d\n\n", cpu, cpu / 2)
	}
	physical, logical := linux_parse_cpu_topology(strings.to_string(builder))
	testing.expect_value(t, physical, 8)
	testing.expect_value(t, logical, 16)

	two_packages := "processor\t: 0\nphysical id\t: 0\ncore id\t: 0\n\nprocessor\t: 1\nphysical id\t: 1\ncore id\t: 0\n\n"
	physical, logical = linux_parse_cpu_topology(two_packages)
	testing.expect_value(t, physical, 2)
	testing.expect_value(t, logical, 2)

	no_topology := "processor : 0\n\nprocessor : 1\n"
	physical, logical = linux_parse_cpu_topology(no_topology)
	testing.expect_value(t, physical, 2)
	testing.expect_value(t, logical, 2)
}

@(test)
linux_resource_snapshot_probe_reads_live_host :: proc(t: ^testing.T) {
	snap := linux_resource_snapshot_probe()
	testing.expect(t, snap.mem_total_bytes > 0, "MemTotal must be read from /proc/meminfo")
	testing.expect(t, snap.mem_available_bytes > 0, "MemAvailable must be read from /proc/meminfo")
	testing.expect(t, snap.mem_available_bytes <= snap.mem_total_bytes, "available RAM cannot exceed total")
	testing.expect(t, snap.logical_cores > 0, "at least one logical CPU is required")
	testing.expect(t, snap.physical_cores > 0 && snap.physical_cores <= snap.logical_cores, "physical cores must fit in logical CPUs")

	budget := os_profile_compute_budget(.Desktop, snap)
	testing.expect(t, budget.threads >= 1 && budget.threads <= snap.logical_cores, "desktop threads must be in range")
	testing.expect(t, budget.ram_budget_bytes <= snap.mem_available_bytes, "desktop RAM budget cannot exceed available RAM")
}

@(test)
os_profile_apply_thread_policy_is_best_effort :: proc(t: ^testing.T) {
	testing.expect(t, os_profile_apply_thread_policy(.Server), "server policy requests no change")

	before := int(posix.getpriority(.PROCESS, 0))
	applied := os_profile_apply_thread_policy(.Desktop)
	after := int(posix.getpriority(.PROCESS, 0))
	testing.expect(t, after >= before, "desktop policy must never raise CPU priority")
	if applied && before < LINUX_NICE_MAX {
		testing.expect(t, after > before, "an accepted desktop policy must lower CPU priority")
	}
}
