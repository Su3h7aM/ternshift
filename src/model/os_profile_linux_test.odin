package model

import "core:fmt"
import "core:strings"
import "core:sys/posix"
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
os_profile_defaults_to_balanced :: proc(t: ^testing.T) {
	testing.expect_value(t, Execution_Profile(0), Execution_Profile.Balanced)
	testing.expect_value(t, Resource_Budget{}.profile, Execution_Profile.Balanced)
}

@(test)
os_profile_balanced_budget_cooperates_on_rx580 :: proc(t: ^testing.T) {
	snap := os_test_rx580_host()
	snap.vram_used_bytes = u64(2) * OS_TEST_GIB
	budget := os_profile_compute_budget(.Balanced, snap)
	testing.expect_value(t, budget.profile, Execution_Profile.Balanced)
	testing.expect_value(t, budget.threads, 8)
	// Free VRAM is 6 GiB, so the 1 GiB balanced margin leaves 5 GiB, but the
	// 6.5 GiB ceiling on an 8 GiB card leaves only 4.5 GiB on top of the 2 GiB
	// already in use.
	testing.expect_value(t, budget.vram_budget_bytes, u64(9) * OS_TEST_GIB / 2)
	testing.expect(t, budget.vram_known, "a board with a VRAM counter is a known reading")
	testing.expect_value(t, budget.ram_budget_bytes, u64(17) * OS_TEST_GIB)
	testing.expect_value(t, budget.schedule.nice_delta, BALANCED_NICE_DELTA)
	testing.expect(t, budget.schedule.batch, "balanced runs must request batch scheduling")
	testing.expect_value(t, budget.schedule.ioprio_class, LINUX_IOPRIO_CLASS_BE)
	testing.expect_value(t, budget.schedule.ioprio_level, BALANCED_IOPRIO_LEVEL)
	testing.expect(t, budget.gpu.low_priority, "balanced runs must ask for a low queue priority")
}

@(test)
os_profile_performance_budget_uses_the_whole_rx580 :: proc(t: ^testing.T) {
	budget := os_profile_compute_budget(.Performance, os_test_rx580_host())
	testing.expect_value(t, budget.profile, Execution_Profile.Performance)
	testing.expect_value(t, budget.threads, 8)
	// Free VRAM is 8 GiB; the 768 MiB margin plus 512 MiB slack keeps a
	// 6.75 GiB ceiling so scanout and driver allocations never hit -ENOMEM.
	testing.expect_value(
		t,
		budget.vram_budget_bytes,
		u64(8) * OS_TEST_GIB - PERFORMANCE_VRAM_MARGIN_BYTES - PERFORMANCE_VRAM_SLACK_BYTES,
	)
	testing.expect_value(t, budget.ram_budget_bytes, u64(17) * OS_TEST_GIB + OS_TEST_GIB / 2)
	testing.expect_value(t, budget.schedule, Scheduling_Hints{})
	testing.expect_value(t, budget.gpu, Gpu_Hints{})
}

@(test)
os_profile_performance_keeps_a_tighter_vram_margin :: proc(t: ^testing.T) {
	snap := os_test_rx580_host()
	snap.vram_total_bytes = u64(6) * OS_TEST_GIB
	snap.vram_used_bytes = u64(1) * OS_TEST_GIB
	balanced := os_profile_compute_budget(.Balanced, snap)
	performance := os_profile_compute_budget(.Performance, snap)
	// The 6 GiB card's balanced ceiling is 4.5 GiB, so 1 GiB in use leaves 3.5
	// GiB; Performance's ceiling is 4.75 GiB, so 1 GiB in use leaves 3.75 GiB.
	testing.expect_value(t, balanced.vram_budget_bytes, u64(4) * OS_TEST_GIB - OS_TEST_GIB / 2)
	testing.expect_value(
		t,
		performance.vram_budget_bytes,
		u64(6) * OS_TEST_GIB - PERFORMANCE_VRAM_MARGIN_BYTES - PERFORMANCE_VRAM_SLACK_BYTES - u64(1) * OS_TEST_GIB,
	)
	testing.expect(
		t,
		performance.vram_budget_bytes > balanced.vram_budget_bytes,
		"performance must claim more of the same free VRAM",
	)
}

@(test)
os_profile_vram_ceiling_follows_the_card_size :: proc(t: ^testing.T) {
	// Both profiles reserve a fixed margin plus slack below the card size so
	// 8 GiB, 16 GiB, and 32 GiB+ cards scale cleanly without percentage waste.
	balanced_reserve := BALANCED_VRAM_MARGIN_BYTES + BALANCED_VRAM_SLACK_BYTES
	perf_reserve := PERFORMANCE_VRAM_MARGIN_BYTES + PERFORMANCE_VRAM_SLACK_BYTES
	testing.expect(t, perf_reserve < balanced_reserve, "performance keeps more usable VRAM than balanced")
	for card_gib in ([?]u64{8, 16, 24, 32}) {
		total := card_gib * OS_TEST_GIB
		bal_ceil := os_profile_vram_total_used_ceiling(.Balanced, total)
		perf_ceil := os_profile_vram_total_used_ceiling(.Performance, total)
		testing.expect_value(t, bal_ceil, total - balanced_reserve)
		testing.expect_value(t, perf_ceil, total - perf_reserve)
		testing.expect(t, perf_ceil > bal_ceil, "performance ceiling must exceed balanced")
		testing.expect(t, perf_ceil < total, "performance ceiling must leave scanout/driver headroom")
		for used in ([?]u64{0, 256 * OS_TEST_MIB, 1 * OS_TEST_GIB, 2 * OS_TEST_GIB}) {
			snap := Linux_Resource_Snapshot {
				mem_available_bytes = u64(32) * OS_TEST_GIB,
				vram_total_bytes    = total,
				vram_used_bytes     = used,
				physical_cores      = 8,
				logical_cores       = 16,
			}
			bal := os_profile_compute_budget(.Balanced, snap)
			perf := os_profile_compute_budget(.Performance, snap)
			testing.expect(t, used + bal.vram_budget_bytes <= bal_ceil, "balanced total use must stay under ceiling")
			testing.expect(t, used + perf.vram_budget_bytes <= perf_ceil, "performance total use must stay under ceiling")
			testing.expect(t, perf.vram_budget_bytes >= bal.vram_budget_bytes, "performance budget must be >= balanced")
		}
	}

	// A card smaller than the margin and a missing reading both yield zero.
	testing.expect_value(t, os_profile_vram_total_used_ceiling(.Balanced, OS_TEST_MIB), u64(0))
	testing.expect_value(t, os_profile_vram_total_used_ceiling(.Performance, OS_TEST_MIB), u64(0))
	testing.expect_value(t, os_profile_vram_total_used_ceiling(.Performance, 0), u64(0))
	testing.expect_value(t, os_profile_vram_total_used_ceiling(.Balanced, 0), u64(0))
}

@(test)
os_profile_separates_unknown_vram_from_a_full_card :: proc(t: ^testing.T) {
	unknown := Linux_Resource_Snapshot {
		mem_available_bytes = u64(16) * OS_TEST_GIB,
		physical_cores      = 8,
		logical_cores       = 16,
	}
	for profile in Execution_Profile {
		budget := os_profile_compute_budget(profile, unknown)
		testing.expect(t, !budget.vram_known, "a snapshot without a VRAM counter is unknown")
		testing.expect_value(t, budget.vram_budget_bytes, u64(0))
	}

	full := os_test_rx580_host()
	full.vram_used_bytes = full.vram_total_bytes
	for profile in Execution_Profile {
		budget := os_profile_compute_budget(profile, full)
		testing.expect(t, budget.vram_known, "a measured full card is a known reading")
		testing.expect_value(t, budget.vram_budget_bytes, u64(0))
	}

	explicit := os_profile_compute_budget(.Balanced, unknown, u64(2) * OS_TEST_GIB)
	testing.expect(t, explicit.vram_known, "an explicit VRAM override is a known budget")
	testing.expect_value(t, explicit.vram_budget_bytes, u64(2) * OS_TEST_GIB)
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
os_profile_thread_count_is_physical_cores_in_both_profiles :: proc(t: ^testing.T) {
	smt_4c8t := Linux_Resource_Snapshot {
		physical_cores = 4,
		logical_cores  = 8,
	}
	testing.expect_value(t, os_profile_compute_budget(.Balanced, smt_4c8t).threads, 4)
	testing.expect_value(t, os_profile_compute_budget(.Performance, smt_4c8t).threads, 4)

	no_smt_4c := Linux_Resource_Snapshot {
		physical_cores = 4,
		logical_cores  = 4,
	}
	testing.expect_value(t, os_profile_compute_budget(.Balanced, no_smt_4c).threads, 4)
	testing.expect_value(t, os_profile_compute_budget(.Performance, no_smt_4c).threads, 4)

	single := Linux_Resource_Snapshot {
		physical_cores = 1,
		logical_cores  = 1,
	}
	testing.expect_value(t, os_profile_compute_budget(.Balanced, single).threads, 1)
	testing.expect_value(t, os_profile_compute_budget(.Performance, single).threads, 1)
}

@(test)
os_profile_balanced_is_os_cooperative :: proc(t: ^testing.T) {
	balanced := os_profile_scheduling_hints(.Balanced)
	testing.expect_value(t, balanced.nice_delta, BALANCED_NICE_DELTA)
	testing.expect(t, balanced.batch, "balanced must ask for SCHED_BATCH")
	testing.expect_value(t, balanced.ioprio_class, LINUX_IOPRIO_CLASS_BE)
	testing.expect_value(t, balanced.ioprio_level, BALANCED_IOPRIO_LEVEL)

	performance := os_profile_scheduling_hints(.Performance)
	testing.expect_value(t, performance, Scheduling_Hints{})

	gpu_balanced := os_profile_gpu_hints(.Balanced)
	testing.expect(t, gpu_balanced.low_priority, "balanced must ask for a low GPU queue priority")
	testing.expect_value(t, os_profile_gpu_hints(.Performance), Gpu_Hints{})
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
os_profile_explicit_overrides_win_over_every_profile :: proc(t: ^testing.T) {
	snap := os_test_rx580_host()
	for profile in Execution_Profile {
		budget := os_profile_compute_budget(
			profile,
			snap,
			u64(2) * OS_TEST_GIB,
			u64(1) * OS_TEST_GIB,
			3,
		)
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
		fmt.sbprintf(
			&builder,
			"processor\t: %d\nphysical id\t: 0\ncore id\t\t: %d\n\n",
			cpu,
			cpu / 2,
		)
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

@(test)
os_profile_apply_scheduling_is_best_effort :: proc(t: ^testing.T) {
	testing.expect(
		t,
		os_profile_apply_scheduling(.Performance),
		"performance policy requests no change",
	)

	before := int(posix.getpriority(.PROCESS, 0))
	applied := os_profile_apply_scheduling(.Balanced)
	after := int(posix.getpriority(.PROCESS, 0))
	testing.expect(t, after >= before, "balanced policy must never raise CPU priority")
	if applied && before < LINUX_NICE_MAX {
		testing.expect(t, after > before, "an accepted balanced policy must lower CPU priority")
	}
}
