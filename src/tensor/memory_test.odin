package tensor

import "core:testing"

@(test)
read_system_memory_reports_usable_totals :: proc(t: ^testing.T) {
	when ODIN_OS == .Linux {
		info, err := read_system_memory()
		testing.expect_value(t, err, Memory_Info_Error.None)
		testing.expect(t, info.total_bytes > 0, "total memory must be positive")
		testing.expect(t, info.available_bytes > 0, "available memory must be positive")
		testing.expect(t, info.available_bytes <= info.total_bytes, "available exceeds total")
		testing.expect_value(t, info.used_bytes, info.total_bytes - info.available_bytes)
	}
}

@(test)
meminfo_kib_parses_named_fields :: proc(t: ^testing.T) {
	text := "MemTotal:       32768576 kB\nMemFree:           12345 kB\nMemAvailable:   24320000 kB\n"

	total, total_ok := meminfo_kib(text, "MemTotal:")
	testing.expect(t, total_ok)
	testing.expect_value(t, total, u64(32768576))

	available, available_ok := meminfo_kib(text, "MemAvailable:")
	testing.expect(t, available_ok)
	testing.expect_value(t, available, u64(24320000))

	_, missing_ok := meminfo_kib(text, "SwapTotal:")
	testing.expect(t, !missing_ok)
}

@(test)
meminfo_kib_rejects_garbage :: proc(t: ^testing.T) {
	_, ok := meminfo_kib("MemTotal: no digits kB\n", "MemTotal:")
	testing.expect(t, !ok)
}

@(test)
resource_budget_reserves_os_memory :: proc(t: ^testing.T) {
	total_bytes := u64(32 << 30)
	available_bytes := u64(16 << 30)
	vram_total_bytes := u64(8 << 30)
	system := System_Memory_Info {
		total_bytes     = total_bytes,
		available_bytes = available_bytes,
	}
	budget := resource_budget_from(system, vram_total_bytes, 8)

	expected_reserve := u64(f64(total_bytes) * OS_RESERVE_FRACTION)
	testing.expect_value(t, budget.os_reserve_bytes, expected_reserve)
	testing.expect_value(t, budget.ram_budget_bytes, available_bytes - expected_reserve)
	testing.expect_value(t, budget.vram_budget_bytes, u64(f64(vram_total_bytes) * VRAM_BUDGET_FRACTION))
	testing.expect_value(t, budget.thread_count, 8)
}

@(test)
resource_budget_never_exceeds_available_ram :: proc(t: ^testing.T) {
	system := System_Memory_Info {
		total_bytes     = u64(64 << 30),
		available_bytes = u64(128 << 20),
	}
	budget := resource_budget_from(system, 0, 0)

	testing.expect(t, budget.ram_budget_bytes <= system.available_bytes)
	testing.expect(t, budget.thread_count >= 1)
	testing.expect_value(t, budget.vram_budget_bytes, u64(0))
}

@(test)
default_resource_budget_reads_host_memory :: proc(t: ^testing.T) {
	budget := default_resource_budget(u64(8 << 30))
	when ODIN_OS == .Linux {
		testing.expect(t, budget.ram_budget_bytes > 0)
		testing.expect(t, budget.thread_count >= 1)
	}
	testing.expect(t, budget.vram_budget_bytes > 0)
}
