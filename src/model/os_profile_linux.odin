package model

import "core:c"
import "core:fmt"
import "core:os"
import "core:strconv"
import "core:strings"
import "core:sys/linux"
import "core:sys/posix"

// Execution_Profile says whether this process shares the machine or owns it.
// `.Desktop` is the default: a compositor and a browser are running, so the run
// leaves headroom for them. `.Server` owns the box and uses it fully.
Execution_Profile :: enum {
	Desktop,
	Server,
}

// DESKTOP_VRAM_CAP_BYTES caps the VRAM a desktop run may claim.
DESKTOP_VRAM_CAP_BYTES :: u64(4600 << 20)

// DESKTOP_VRAM_HEADROOM_BYTES is the free VRAM a desktop run leaves for the
// compositor and browser. It is the whole reason the desktop cap is not "all of
// it" on an 8 GiB card.
DESKTOP_VRAM_HEADROOM_BYTES :: u64(1792 << 20)

// DESKTOP_RAM_RESERVE_BYTES is the available RAM a desktop run never touches, so
// the run cannot push the session into swap.
DESKTOP_RAM_RESERVE_BYTES :: u64(2 << 30)

// SERVER_VRAM_RESERVE_BYTES is the VRAM a dedicated run leaves for the driver and
// display scanout.
SERVER_VRAM_RESERVE_BYTES :: u64(768 << 20)

// SERVER_RAM_RESERVE_BYTES is the available RAM a dedicated run leaves for the OS.
SERVER_RAM_RESERVE_BYTES :: u64(1 << 30)

// DESKTOP_NICE_DELTA lowers a desktop run's CPU priority so input and the
// compositor win contention.
DESKTOP_NICE_DELTA :: 5

// LINUX_NICE_MAX is the lowest CPU priority Linux accepts.
LINUX_NICE_MAX :: 19

// LINUX_SCHED_BATCH is SCHED_BATCH, which the posix binding does not name.
LINUX_SCHED_BATCH :: 3

// LINUX_DRM_CARD_SCAN_LIMIT bounds the /sys/class/drm/card<N> probe.
LINUX_DRM_CARD_SCAN_LIMIT :: 16

// Linux_Resource_Snapshot is what the host reports. Every field is zero when its
// source is missing, so a partial snapshot still yields a safe budget.
//
// `vram_*` describe the largest DRM card; `physical_cores` counts unique
// (package, core) pairs and `logical_cores` counts hardware threads.
Linux_Resource_Snapshot :: struct {
	mem_total_bytes:     u64,
	mem_available_bytes: u64,
	vram_total_bytes:    u64,
	vram_used_bytes:     u64,
	physical_cores:      int,
	logical_cores:       int,
}

// Resource_Budget is what one run may use: worker threads, VRAM, and RAM for the
// slab cache, plus whether to ask the kernel for batch scheduling.
//
// A zero budget means the host reported nothing usable, not "unlimited".
Resource_Budget :: struct {
	profile:                Execution_Profile,
	threads:                int,
	vram_budget_bytes:      u64,
	ram_budget_bytes:       u64,
	apply_batch_scheduling: bool,
}

// linux_resource_snapshot_probe reads the live host. Missing or unparseable
// sources leave their fields at zero instead of failing the run.
linux_resource_snapshot_probe :: proc() -> Linux_Resource_Snapshot {
	snap: Linux_Resource_Snapshot
	if data, err := os.read_entire_file("/proc/meminfo", context.temp_allocator); err == nil {
		text := string(data)
		if total, ok := linux_parse_meminfo_bytes(text, "MemTotal:"); ok {
			snap.mem_total_bytes = total
		}
		if available, ok := linux_parse_meminfo_bytes(text, "MemAvailable:"); ok {
			snap.mem_available_bytes = available
		}
	}

	for card in 0 ..< LINUX_DRM_CARD_SCAN_LIMIT {
		device := fmt.tprintf("/sys/class/drm/card%d/device", card)
		total_data, total_err := os.read_entire_file(fmt.tprintf("%s/mem_info_vram_total", device), context.temp_allocator)
		if total_err != nil {
			continue
		}
		total, total_ok := linux_parse_decimal_u64(string(total_data))
		if !total_ok || total <= snap.vram_total_bytes {
			continue
		}
		snap.vram_total_bytes = total
		snap.vram_used_bytes = 0
		if used_data, used_err := os.read_entire_file(fmt.tprintf("%s/mem_info_vram_used", device), context.temp_allocator); used_err == nil {
			used, used_ok := linux_parse_decimal_u64(string(used_data))
			if used_ok {
				snap.vram_used_bytes = used
			}
		}
	}

	if data, err := os.read_entire_file("/proc/cpuinfo", context.temp_allocator); err == nil {
		snap.physical_cores, snap.logical_cores = linux_parse_cpu_topology(string(data))
	}
	if snap.logical_cores <= 0 {
		snap.logical_cores = os.get_processor_core_count()
	}
	if snap.physical_cores <= 0 {
		snap.physical_cores = snap.logical_cores
	}
	return snap
}

// linux_parse_meminfo_bytes reads a `Key: <kib> kB` line and returns bytes.
linux_parse_meminfo_bytes :: proc(text: string, key: string) -> (bytes: u64, ok: bool) {
	remaining := text
	for line in strings.split_lines_iterator(&remaining) {
		if !strings.has_prefix(line, key) {
			continue
		}
		kib, kib_ok := linux_parse_decimal_u64(line[len(key):], " kB")
		if !kib_ok {
			return 0, false
		}
		return kib * 1024, true
	}
	return 0, false
}

// linux_parse_decimal_u64 parses an unsigned decimal, ignoring surrounding
// whitespace and the optional `suffix`. Anything else is rejected.
linux_parse_decimal_u64 :: proc(text: string, suffix := "") -> (value: u64, ok: bool) {
	rest := strings.trim_space(text)
	if suffix != "" {
		if !strings.has_suffix(rest, suffix) {
			return 0, false
		}
		rest = strings.trim_space(rest[:len(rest) - len(suffix)])
	}
	if rest == "" {
		return 0, false
	}
	for c in rest {
		if c < '0' || c > '9' {
			return 0, false
		}
	}
	return strconv.parse_u64(rest, 10)
}

// linux_parse_cpu_topology counts physical cores and logical CPUs in /proc/cpuinfo.
//
// Logical CPUs are the `processor` entries. Physical cores are the unique
// (`physical id`, `core id`) pairs. A cpuinfo with no `core id` lines (some VMs
// and ARM kernels) reports physical == logical rather than guessing.
linux_parse_cpu_topology :: proc(text: string) -> (physical, logical: int) {
	pairs := make([dynamic][2]i64, context.temp_allocator)
	block_package: i64 = 0
	block_core: i64 = -1
	saw_core := false

	remaining := text
	for line in strings.split_lines_iterator(&remaining) {
		colon := strings.index_byte(line, ':')
		if colon < 0 {
			continue
		}
		key := strings.trim_space(line[:colon])
		value := strings.trim_space(line[colon + 1:])
		switch key {
		case "processor":
			linux_add_core_pair(&pairs, block_package, block_core)
			block_package = 0
			block_core = -1
			logical += 1
		case "physical id":
			if id, ok := strconv.parse_i64(value, 10); ok {
				block_package = id
			}
		case "core id":
			if id, ok := strconv.parse_i64(value, 10); ok {
				block_core = id
				saw_core = true
			}
		}
	}
	linux_add_core_pair(&pairs, block_package, block_core)

	if saw_core {
		physical = len(pairs)
	} else {
		physical = logical
	}
	return physical, logical
}

// os_profile_compute_budget turns a snapshot into a budget for one profile.
// It is pure: it reads nothing, so synthetic snapshots test the same code.
//
// Explicit positive overrides replace the computed value for their field.
os_profile_compute_budget :: proc(
	profile: Execution_Profile,
	snap: Linux_Resource_Snapshot,
	explicit_vram_bytes: u64 = 0,
	explicit_ram_bytes: u64 = 0,
	explicit_threads: int = 0,
) -> Resource_Budget {
	budget := Resource_Budget {
		profile = profile,
	}
	switch profile {
	case .Desktop:
		budget.threads = desktop_thread_count(snap)
		free_vram := profile_sat_sub(snap.vram_total_bytes, snap.vram_used_bytes)
		budget.vram_budget_bytes = min(profile_sat_sub(free_vram, DESKTOP_VRAM_HEADROOM_BYTES), DESKTOP_VRAM_CAP_BYTES)
		budget.ram_budget_bytes = profile_sat_sub(snap.mem_available_bytes, DESKTOP_RAM_RESERVE_BYTES)
		budget.apply_batch_scheduling = true
	case .Server:
		budget.threads = server_thread_count(snap)
		budget.vram_budget_bytes = profile_sat_sub(snap.vram_total_bytes, SERVER_VRAM_RESERVE_BYTES)
		budget.ram_budget_bytes = profile_sat_sub(snap.mem_available_bytes, SERVER_RAM_RESERVE_BYTES)
		budget.apply_batch_scheduling = false
	}
	if explicit_vram_bytes > 0 {
		budget.vram_budget_bytes = explicit_vram_bytes
	}
	if explicit_ram_bytes > 0 {
		budget.ram_budget_bytes = explicit_ram_bytes
	}
	if explicit_threads > 0 {
		budget.threads = explicit_threads
	}
	return budget
}

// os_profile_apply_thread_policy lowers a desktop run's CPU priority (nice +5)
// and asks for SCHED_BATCH, so the compositor and browser win contention. A
// server run changes nothing.
//
// Both calls act on the calling thread on Linux, so call this before starting
// the worker pool and the workers inherit the policy. A refused call, such as
// EPERM, is ignored. The result is true when every requested change was
// accepted; a server run requests none and returns true.
os_profile_apply_thread_policy :: proc(profile: Execution_Profile) -> (applied: bool) {
	switch profile {
	case .Server:
		return true
	case .Desktop:
		current := int(posix.getpriority(.PROCESS, 0))
		target := min(current + DESKTOP_NICE_DELTA, LINUX_NICE_MAX)
		nice_ok := posix.setpriority(.PROCESS, 0, c.int(target)) == .OK
		param := linux.Sched_Param{}
		batch_ok := linux.sched_setscheduler(0, LINUX_SCHED_BATCH, &param) == .NONE
		return nice_ok && batch_ok
	}
	return false
}

// linux_add_core_pair records a (package, core) pair once. A block without a
// core id contributes nothing.
@(private = "file")
linux_add_core_pair :: proc(pairs: ^[dynamic][2]i64, package_id, core_id: i64) {
	if core_id < 0 {
		return
	}
	pair := [2]i64{package_id, core_id}
	for existing in pairs^ {
		if existing == pair {
			return
		}
	}
	append(pairs, pair)
}

// desktop_thread_count leaves two physical cores for the compositor and browser,
// never fewer than one, and never more than two fewer than the logical CPUs.
@(private = "file")
desktop_thread_count :: proc(snap: Linux_Resource_Snapshot) -> int {
	physical, logical := profile_core_counts(snap)
	upper := max(1, logical - 2)
	return min(max(physical - 2, 1), upper)
}

// server_thread_count uses every physical core of a dedicated machine.
@(private = "file")
server_thread_count :: proc(snap: Linux_Resource_Snapshot) -> int {
	physical, _ := profile_core_counts(snap)
	return physical
}

// profile_core_counts fills in whichever core count is missing from the other,
// and never returns less than one.
@(private = "file")
profile_core_counts :: proc(snap: Linux_Resource_Snapshot) -> (physical, logical: int) {
	physical = snap.physical_cores
	logical = snap.logical_cores
	if logical <= 0 {
		logical = physical
	}
	if physical <= 0 {
		physical = logical
	}
	physical = max(physical, 1)
	logical = max(logical, physical)
	return physical, logical
}

@(private = "file")
profile_sat_sub :: proc(a, b: u64) -> u64 {
	if a <= b {
		return 0
	}
	return a - b
}
