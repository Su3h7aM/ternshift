package model

import "base:intrinsics"
import "core:c"
import "core:fmt"
import "core:os"
import "core:strconv"
import "core:strings"
import "core:sys/linux"
import "core:sys/posix"

// Execution_Profile selects how a run cooperates with the rest of the machine.
//
// `.Balanced` is the default: the run uses every physical core and as much of the
// hardware as it can, but asks the kernel for a lower CPU and I/O priority and
// keeps Vulkan submissions short enough that the compositor keeps the GPU. The
// OS arbitrates between the run and interactive applications; the engine does not
// impose percentage caps.
//
// `.Performance` owns the machine: full CPU priority, default I/O priority, no
// GPU slicing. Benchmarks always run in Performance.
Execution_Profile :: enum {
	Balanced,
	Performance,
}

// BALANCED_VRAM_MARGIN_BYTES is free VRAM a balanced run leaves for the
// compositor, driver bookkeeping and allocator fragmentation.
BALANCED_VRAM_MARGIN_BYTES :: u64(1024 << 20)

// BALANCED_VRAM_SLACK_BYTES is the extra room a balanced run keeps between its
// planned VRAM use and the card's full size, on top of the free-VRAM margin. On
// the measured 8 GiB card total use above roughly 7.4 GiB thrashes the driver
// and compositor, and a 7 GiB budget alone reached a ~7.2-7.3 GiB peak, so this
// slack fixes the balanced ceiling at the known-safe 6.5 GiB there while still
// following a larger card.
BALANCED_VRAM_SLACK_BYTES :: u64(512 << 20)

// PERFORMANCE_VRAM_MARGIN_BYTES leaves free VRAM for driver bookkeeping,
// scanout pinning and allocator fragmentation.
PERFORMANCE_VRAM_MARGIN_BYTES :: u64(768 << 20)

// PERFORMANCE_VRAM_SLACK_BYTES is the extra room a performance run keeps
// between its planned VRAM use and the card's full size, on top of the
// free-VRAM margin. On the measured 8 GiB card total use above roughly 7.4 GiB
// thrashes the driver and fails framebuffer pinning (-ENOMEM), so this slack
// fixes the performance ceiling at a safe 6.75 GiB there while scaling cleanly
// with larger cards (14.75 GiB on 16 GiB, 30.75 GiB on 32 GiB).
PERFORMANCE_VRAM_SLACK_BYTES :: u64(512 << 20)

// BALANCED_RAM_MARGIN_BYTES is MemAvailable a balanced run never touches, so
// expert and cache traffic cannot push the session into swap.
BALANCED_RAM_MARGIN_BYTES :: u64(1 << 30)

// PERFORMANCE_RAM_MARGIN_BYTES is the smaller OS reserve a dedicated run keeps.
PERFORMANCE_RAM_MARGIN_BYTES :: u64(512 << 20)

// BALANCED_NICE_DELTA lowers a balanced run below interactive tasks. The kernel
// still schedules it whenever nothing else wants the CPU, so an idle machine runs
// at full speed.
BALANCED_NICE_DELTA :: 5

// LINUX_NICE_MAX is the lowest CPU priority Linux accepts.
LINUX_NICE_MAX :: 19

// LINUX_SCHED_BATCH is SCHED_BATCH, which the posix binding does not name.
LINUX_SCHED_BATCH :: 3

// LINUX_IOPRIO_WHO_PROCESS asks ioprio_set to act on the calling process.
LINUX_IOPRIO_WHO_PROCESS :: 1

// Linux I/O priority classes. Balanced uses best-effort at the lowest level:
// disk reads for experts yield to interactive I/O but still get service.
LINUX_IOPRIO_CLASS_BE :: 2

// BALANCED_IOPRIO_LEVEL is the lowest best-effort level (7 of 0..7).
BALANCED_IOPRIO_LEVEL :: 7

// LINUX_DRM_CARD_SCAN_LIMIT bounds the /sys/class/drm/card<N> probe.
LINUX_DRM_CARD_SCAN_LIMIT :: 16

// Linux_Resource_Snapshot is what the host reports. Every field is zero when its
// source is missing, so a partial snapshot still yields a safe budget.
//
// `vram_*` describe the largest DRM card; `physical_cores` counts unique
// (package, core) pairs and `logical_cores` counts hardware threads. A zero
// `vram_total_bytes` means the host reported no VRAM at all, which is not the
// same as a card with no room left.
Linux_Resource_Snapshot :: struct {
	mem_total_bytes:     u64,
	mem_available_bytes: u64,
	vram_total_bytes:    u64,
	vram_used_bytes:     u64,
	physical_cores:      int,
	logical_cores:       int,
}

// Scheduling_Hints is the CPU and I/O priority a profile asks the kernel for.
// Zero values mean "leave the default".
Scheduling_Hints :: struct {
	nice_delta:   int,
	batch:        bool,
	ioprio_class: int,
	ioprio_level: int,
}

// Gpu_Hints is the device side of a profile. `low_priority` requests a low
// global queue priority when the family supports it.
Gpu_Hints :: struct {
	low_priority: bool,
}

// Resource_Budget is what one run may use: worker threads, VRAM, and RAM for the
// slab cache, plus the scheduling and GPU hints that make the profile concrete.
//
// A zero budget means the host reported nothing usable, not "unlimited".
// `vram_known` separates "the card has no free VRAM left" (true) from "the host
// exposed no VRAM counter" (false), which callers that auto-detect a device
// budget must not conflate.
Resource_Budget :: struct {
	profile:           Execution_Profile,
	threads:           int,
	vram_budget_bytes: u64,
	vram_known:        bool,
	ram_budget_bytes:  u64,
	schedule:          Scheduling_Hints,
	gpu:               Gpu_Hints,
}

// os_profile_scheduling_hints is the pure CPU/I/O decision for one profile. The
// syscall wrapper is separate so tests can pin the decision without changing the
// test process's priority.
os_profile_scheduling_hints :: proc(profile: Execution_Profile) -> Scheduling_Hints {
	switch profile {
	case .Balanced:
		return {
			nice_delta = BALANCED_NICE_DELTA,
			batch = true,
			ioprio_class = LINUX_IOPRIO_CLASS_BE,
			ioprio_level = BALANCED_IOPRIO_LEVEL,
		}
	case .Performance:
		return {}
	}
	return {}
}

// os_profile_gpu_hints is the pure GPU decision for one profile.
os_profile_gpu_hints :: proc(profile: Execution_Profile) -> Gpu_Hints {
	switch profile {
	case .Balanced:
		return {low_priority = true}
	case .Performance:
		return {}
	}
	return {}
}

// os_profile_vram_query is the canonical DRM sysfs VRAM reader: the total and
// used bytes of the card with the largest `mem_info_vram_total` under
// `/sys/class/drm/card<N>/device`. A host that exposes no counter yields
// (0, 0); an unreadable `mem_info_vram_used` yields used = 0.
os_profile_vram_query :: proc() -> (total_bytes, used_bytes: u64) {
	for card in 0 ..< LINUX_DRM_CARD_SCAN_LIMIT {
		device := fmt.tprintf("/sys/class/drm/card%d/device", card)
		total_data, total_err := os.read_entire_file(
			fmt.tprintf("%s/mem_info_vram_total", device),
			context.temp_allocator,
		)
		if total_err != nil {
			continue
		}
		total, total_ok := linux_parse_decimal_u64(string(total_data))
		if !total_ok || total <= total_bytes {
			continue
		}
		total_bytes = total
		used_bytes = 0
		if used_data, used_err := os.read_entire_file(
			fmt.tprintf("%s/mem_info_vram_used", device),
			context.temp_allocator,
		); used_err == nil {
			if used, used_ok := linux_parse_decimal_u64(string(used_data)); used_ok {
				used_bytes = used
			}
		}
	}
	return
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

	snap.vram_total_bytes, snap.vram_used_bytes = os_profile_vram_query()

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

os_profile_limit_snapshot :: proc(host: Linux_Resource_Snapshot, vram, ram: u64) -> Linux_Resource_Snapshot {
	snap := host
	if vram > 0 {
		free_real := profile_sat_sub(host.vram_total_bytes, host.vram_used_bytes)
		snap.vram_total_bytes = min(host.vram_total_bytes, vram)
		if snap.vram_total_bytes > free_real {
			snap.vram_used_bytes = snap.vram_total_bytes - free_real
		} else {
			snap.vram_used_bytes = 0
		}
	}
	if ram > 0 {
		snap.mem_available_bytes = min(host.mem_available_bytes, ram)
	}
	return snap
}

// os_profile_vram_total_used_ceiling is the total VRAM use (other clients plus
// this run's budget) a profile tolerates on a card of `vram_total_bytes`.
// Both profiles reserve their margin plus slack below the card's full size so
// scanout pinning and driver allocations never hit -ENOMEM or evict active
// compute buffers to GTT. Balanced holds back an extra slice for interactive
// compositor work. A missing reading (zero total) yields zero, so nothing is
// planned.
os_profile_vram_total_used_ceiling :: proc(profile: Execution_Profile, vram_total_bytes: u64) -> u64 {
	switch profile {
	case .Balanced:
		return profile_sat_sub(
			vram_total_bytes,
			BALANCED_VRAM_MARGIN_BYTES + BALANCED_VRAM_SLACK_BYTES,
		)
	case .Performance:
		return profile_sat_sub(
			vram_total_bytes,
			PERFORMANCE_VRAM_MARGIN_BYTES + PERFORMANCE_VRAM_SLACK_BYTES,
		)
	}
	return 0
}

// Vram_Reserve is the VRAM a run that follows free memory leaves unused.
Vram_Reserve :: struct {
	// start is kept from the first token on.
	start_bytes: u64,
	// floor is as far as the reserve shrinks while nothing is being evicted.
	floor_bytes: u64,
}

// os_profile_vram_reserve starts at the profile's planning ceiling. Its slack is
// only a guess about the desktop, so a calm card gives it back; the margin is
// what the driver needs to pin scanout buffers and stays.
os_profile_vram_reserve :: proc(profile: Execution_Profile) -> Vram_Reserve {
	switch profile {
	case .Balanced:
		return {BALANCED_VRAM_MARGIN_BYTES + BALANCED_VRAM_SLACK_BYTES, BALANCED_VRAM_MARGIN_BYTES}
	case .Performance:
		return {PERFORMANCE_VRAM_MARGIN_BYTES + PERFORMANCE_VRAM_SLACK_BYTES, PERFORMANCE_VRAM_MARGIN_BYTES}
	}
	return {}
}

// os_profile_compute_budget turns a snapshot into a budget for one profile.
// It is pure: it reads nothing, so synthetic snapshots test the same code.
//
// VRAM is sized from the free VRAM the sysfs counters report (Vulkan's
// VK_EXT_memory_budget reports zero on this RADV) minus the profile's margin,
// and never lets total VRAM use (already used plus this budget) cross the
// profile's ceiling for that card size: both profiles keep their margin plus
// slack free below the card's full size so scanout and driver allocations
// never hit -ENOMEM or spill active buffers into GTT.
// RAM is sized from MemAvailable minus the profile's margin. Neither profile
// reserves a fixed percentage of the machine: an idle host runs at full speed in
// both.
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
		profile  = profile,
		threads  = profile_thread_count(snap),
		schedule = os_profile_scheduling_hints(profile),
		gpu      = os_profile_gpu_hints(profile),
	}
	free_vram := profile_sat_sub(snap.vram_total_bytes, snap.vram_used_bytes)
	ceiling := os_profile_vram_total_used_ceiling(profile, snap.vram_total_bytes)
	total_room := profile_sat_sub(ceiling, snap.vram_used_bytes)
	budget.vram_known = snap.vram_total_bytes > 0 || explicit_vram_bytes > 0
	switch profile {
	case .Balanced:
		budget.vram_budget_bytes = min(
			profile_sat_sub(free_vram, BALANCED_VRAM_MARGIN_BYTES),
			total_room,
		)
		budget.ram_budget_bytes = profile_sat_sub(
			snap.mem_available_bytes,
			BALANCED_RAM_MARGIN_BYTES,
		)
	case .Performance:
		budget.vram_budget_bytes = min(
			profile_sat_sub(free_vram, PERFORMANCE_VRAM_MARGIN_BYTES),
			total_room,
		)
		budget.ram_budget_bytes = profile_sat_sub(
			snap.mem_available_bytes,
			PERFORMANCE_RAM_MARGIN_BYTES,
		)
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

// os_profile_apply_scheduling applies a profile's CPU and I/O hints to the
// calling thread. A balanced run becomes SCHED_BATCH at nice +5 and asks for
// best-effort I/O at the lowest level; a performance run changes nothing.
//
// Every call is best effort: a refusal such as EPERM in a container is ignored.
// The result is true when every requested change was accepted; a performance run
// requests none and returns true.
//
// Both CPU calls act on the calling thread, so call this before starting the
// worker pool and the workers inherit the policy.
os_profile_apply_scheduling :: proc(profile: Execution_Profile) -> (applied: bool) {
	hints := os_profile_scheduling_hints(profile)
	if !profile_scheduling_requested(hints) {
		return true
	}
	applied = true

	if hints.nice_delta != 0 {
		current := int(posix.getpriority(.PROCESS, 0))
		target := min(current + hints.nice_delta, LINUX_NICE_MAX)
		if posix.setpriority(.PROCESS, 0, c.int(target)) != .OK {
			applied = false
		}
	}
	if hints.batch {
		param := linux.Sched_Param{}
		if linux.sched_setscheduler(0, LINUX_SCHED_BATCH, &param) != .NONE {
			applied = false
		}
	}
	if hints.ioprio_class != 0 {
		priority := uintptr((hints.ioprio_class << 13) | (hints.ioprio_level & 0x1fff))
		result := int(
			intrinsics.syscall(
				linux.SYS_ioprio_set,
				uintptr(LINUX_IOPRIO_WHO_PROCESS),
				0,
				priority,
			),
		)
		if result < 0 {
			applied = false
		}
	}
	return applied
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

// profile_thread_count uses every physical core in both profiles. Balanced does
// not give cores away: it lowers priority and lets the kernel arbitrate, so the
// CPU MoE phase keeps all workers when the machine is idle.
@(private = "file")
profile_thread_count :: proc(snap: Linux_Resource_Snapshot) -> int {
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
profile_scheduling_requested :: proc(hints: Scheduling_Hints) -> bool {
	return hints.nice_delta != 0 || hints.batch || hints.ioprio_class != 0
}

@(private = "file")
profile_sat_sub :: proc(a, b: u64) -> u64 {
	if a <= b {
		return 0
	}
	return a - b
}
