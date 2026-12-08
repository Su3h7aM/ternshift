package tensor

import "core:os"
import "core:strconv"
import "core:strings"

// Host memory available to the process, as reported by the OS.
System_Memory_Info :: struct {
	total_bytes:     u64,
	available_bytes: u64,
	used_bytes:      u64,
}

// Why reading host memory telemetry failed. `None` means success.
Memory_Info_Error :: enum u8 {
	None,
	Unsupported_Platform,
	Unreadable,
	Missing_Mem_Total,
	Missing_Mem_Available,
}

// Reads host memory totals. Linux reads /proc/meminfo (`MemTotal`,
// `MemAvailable`); other platforms report `Unsupported_Platform`.
read_system_memory :: proc() -> (info: System_Memory_Info, err: Memory_Info_Error) {
	when ODIN_OS == .Linux {
		data, file_err := os.read_entire_file("/proc/meminfo", context.temp_allocator)
		if file_err != nil {
			return {}, .Unreadable
		}
		text := strings.string_from_ptr(raw_data(data), len(data))
		total_kib, total_ok := meminfo_kib(text, "MemTotal:")
		if !total_ok {
			return {}, .Missing_Mem_Total
		}
		available_kib, available_ok := meminfo_kib(text, "MemAvailable:")
		if !available_ok {
			return {}, .Missing_Mem_Available
		}
		info.total_bytes = total_kib * 1024
		info.available_bytes = available_kib * 1024
		if info.total_bytes >= info.available_bytes {
			info.used_bytes = info.total_bytes - info.available_bytes
		}
		return info, .None
	} else {
		return {}, .Unsupported_Platform
	}
}

// Fraction of physical RAM held back from tensor budgets so the OS, page cache
// and other processes keep breathing room.
OS_RESERVE_FRACTION :: 0.15

// Fraction of VRAM budgets a model may claim; the remainder covers the
// compositor, driver bookkeeping and allocator fragmentation.
VRAM_BUDGET_FRACTION :: 0.90

// Floor for the RAM budget so a small host still gets a usable plan.
MIN_RAM_BUDGET_BYTES :: u64(256 << 20)

// How much memory and parallelism a run may use.
Resource_Budget :: struct {
	ram_budget_bytes:  u64,
	vram_budget_bytes: u64,
	os_reserve_bytes:  u64,
	thread_count:      int,
}

// Converts raw totals into usable budgets. Pure: neither result reads the OS, so
// callers can test with synthetic totals.
//
// RAM keeps OS_RESERVE_FRACTION of the reported total free, and never exceeds
// what is currently available. VRAM is capped at VRAM_BUDGET_FRACTION of the
// total. A `thread_count` of 0 asks for one thread per logical core.
resource_budget_from :: proc(
	system: System_Memory_Info,
	vram_total_bytes: u64,
	thread_count: int,
) -> Resource_Budget {
	budget := Resource_Budget {
		os_reserve_bytes = u64(f64(system.total_bytes) * OS_RESERVE_FRACTION),
	}
	usable_ram := system.available_bytes
	if usable_ram > budget.os_reserve_bytes {
		usable_ram -= budget.os_reserve_bytes
	} else {
		usable_ram = 0
	}
	budget.ram_budget_bytes = min(max(usable_ram, MIN_RAM_BUDGET_BYTES), system.available_bytes)
	budget.vram_budget_bytes = u64(f64(vram_total_bytes) * VRAM_BUDGET_FRACTION)
	budget.thread_count = thread_count > 0 ? thread_count : os.get_processor_core_count()
	return budget
}

// Reads host telemetry and builds a budget for a GPU with `vram_total_bytes` of
// dedicated memory. A failed telemetry read contributes zero RAM, so the result
// is always safe to inspect.
default_resource_budget :: proc(vram_total_bytes: u64) -> Resource_Budget {
	system, _ := read_system_memory()
	return resource_budget_from(system, vram_total_bytes, 0)
}

// Parses a `Key: <kib> kB` line out of /proc/meminfo content without allocating.
@(private)
meminfo_kib :: proc(text: string, key: string) -> (kib: u64, ok: bool) {
	remaining := text
	for line in strings.split_lines_iterator(&remaining) {
		if !strings.has_prefix(line, key) {
			continue
		}
		rest := strings.trim_space(line[len(key):])
		digits := 0
		for digits < len(rest) && rest[digits] >= '0' && rest[digits] <= '9' {
			digits += 1
		}
		if digits == 0 {
			return 0, false
		}
		value, parse_ok := strconv.parse_u64(rest[:digits])
		if !parse_ok {
			return 0, false
		}
		return value, true
	}
	return 0, false
}
