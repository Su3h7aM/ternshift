#+build linux

// ternshift tier-bench: measures the tier moves of the cache design, without a
// model. It runs only in a Tracy build, because Tracy is the source of the
// numbers: every operation sends a `tier.move` zone and the disk sizes send
// `tier.disk` messages. `mise run trace -- tier-bench ...` reads them with
// `transfers`.
package main

import "base:intrinsics"
import "core:c"
import "core:fmt"
import "core:mem"
import "core:strconv"
import "core:strings"
import "core:sys/linux"
import "core:sys/linux/uring"
import "core:sys/posix"
import tensor "./tensor"
import tracy "./tracy"
import vk "./vk"

TIER_BENCH_OPTIONS :: []string{"default-file", "none-file", "mib", "reps"}
TIER_BENCH_ALIGN :: 4096
TIER_BENCH_PAGE :: 4096
TIER_BENCH_MAX_BATCH :: 128

@(private)
tier_bench_sink: u64

@(private)
tier_bench_last_error: i64

Tier_Op :: struct {
	zone:                   tracy.Zone,
	move, purpose:          string,
	mechanism, label:       string,
	bytes:                  u64,
	qd:                     int,
	hit:                    int,
	rep:                    int,
	cpu0, major0, minor0:   u64,
}

tier_bench_cpu_ns :: proc() -> u64 {
	ts, err := linux.clock_gettime(.PROCESS_CPUTIME_ID)
	if err != .NONE {
		return 0
	}
	return u64(ts.time_sec)*1_000_000_000 + u64(ts.time_nsec)
}

tier_bench_faults :: proc() -> (major, minor: u64) {
	usage: linux.RUsage
	if linux.getrusage(.SELF, &usage) == .NONE {
		return u64(usage.majflt_word), u64(usage.minflt_word)
	}
	return 0, 0
}

tier_bench_drop_cache :: proc(fd: linux.Fd) {
	when ODIN_ARCH == .amd64 {
		SYS_FADVISE64 :: uintptr(221)
	} else when ODIN_ARCH == .arm64 {
		SYS_FADVISE64 :: uintptr(223)
	} else {
		return
	}
	POSIX_FADV_DONTNEED :: uintptr(4)
	_ = intrinsics.syscall(SYS_FADVISE64, uintptr(fd), uintptr(0), uintptr(0), POSIX_FADV_DONTNEED)
}

tier_bench_file_size :: proc(fd: linux.Fd) -> (size, allocated: u64) {
	stat: linux.Stat
	if linux.fstat(fd, &stat) == .NONE {
		return u64(stat.size), u64(stat.blocks)*512
	}
	return 0, 0
}

tier_bench_open :: proc(path: cstring, direct: bool) -> (fd: linux.Fd, ok: bool) {
	flags: linux.Open_Flags = {.CLOEXEC}
	if direct {
		flags += {.DIRECT}
	}
	handle, err := linux.open(path, flags)
	if err != .NONE {
		fmt.eprintfln("tier-bench: cannot open %s: %v", path, err)
		return handle, false
	}
	return handle, true
}

tier_bench_op_begin :: proc(
	move, purpose, mechanism, label: string,
	bytes: u64,
	qd, hit: int,
	rep := -1,
) -> (op: Tier_Op) {
	op.zone = tracy.zone_begin_manual("tier.move")
	op.move = move
	op.purpose = purpose
	op.mechanism = mechanism
	op.label = label
	op.bytes = bytes
	op.qd = qd
	op.hit = hit
	op.rep = rep
	op.cpu0 = tier_bench_cpu_ns()
	op.major0, op.minor0 = tier_bench_faults()
	return
}

tier_bench_op_end :: proc(op: Tier_Op) {
	when tracy.ENABLED {
		cpu := tier_bench_cpu_ns() - op.cpu0
		major, _ := tier_bench_faults()
		text: [320]u8
		tracy.zone_text(
			op.zone,
			fmt.bprintf(
				text[:],
				"move=%s purpose=%s mechanism=%s label=%s bytes=%d qd=%d hit=%d rep=%d cpu_ns=%d faults=%d",
				op.move, op.purpose, op.mechanism, op.label, op.bytes, op.qd, op.hit, op.rep, cpu, major - op.major0,
			),
		)
	}
	tracy.zone_end_manual(op.zone)
}

Tier_Pread_Job :: struct {
	fd:      linux.Fd,
	offsets: []u64,
	sizes:   []int,
	dst:     []u8,
	stride:  int,
	ok:      bool,
}

tier_bench_pread_full :: proc(fd: linux.Fd, buf: []u8, offset: u64) -> bool {
	done := 0
	for done < len(buf) {
		count, err := linux.pread(fd, buf[done:], i64(offset) + i64(done))
		if count > 0 {
			done += count
			continue
		}
		if err == .EINTR {
			continue
		}
		return false
	}
	return true
}

tier_bench_pread_body :: proc(start, end, thread_idx: int, user_data: rawptr) {
	job := cast(^Tier_Pread_Job)user_data
	for index in start ..< end {
		buf := job.dst[index*job.stride:][:job.sizes[index]]
		if !tier_bench_pread_full(job.fd, buf, job.offsets[index]) {
			job.ok = false
			return
		}
	}
}

tier_bench_pread :: proc(
	fd: linux.Fd,
	offsets: []u64,
	sizes: []int,
	dst: []u8,
	stride: int,
	pool: ^tensor.Thread_Pool,
) -> bool {
	job := Tier_Pread_Job {
		fd      = fd,
		offsets = offsets,
		sizes   = sizes,
		dst     = dst,
		stride  = stride,
		ok      = true,
	}
	if pool == nil {
		tier_bench_pread_body(0, len(offsets), 0, &job)
	} else {
		tensor.parallel_for(pool, len(offsets), rawptr(&job), tier_bench_pread_body)
	}
	return job.ok
}

tier_bench_uring_read :: proc(
	ring: ^uring.Ring,
	fd: linux.Fd,
	offsets: []u64,
	sizes: []int,
	dst: []u8,
	stride: int,
) -> bool {
	count := len(offsets)
	if count <= 0 || count > TIER_BENCH_MAX_BATCH {
		return false
	}
	for index in 0 ..< count {
		buf := dst[index*stride:][:sizes[index]]
		if _, queued := uring.read(ring, u64(index), fd, buf, offsets[index]); !queued {
			tier_bench_last_error = -1
			return false
		}
	}
	for uring.sq_ready(ring) > 0 {
		submitted, err := uring.submit(ring)
		if err == .EINTR {
			continue
		}
		if err != .NONE || submitted == 0 {
			tier_bench_last_error = -i64(int(err))
			return false
		}
	}
	pending := count
	events: [TIER_BENCH_MAX_BATCH]linux.IO_Uring_CQE
	for pending > 0 {
		ready, err := uring.copy_cqes(ring, events[:pending], 1)
		if err == .EINTR {
			continue
		}
		if err != .NONE || ready == 0 {
			tier_bench_last_error = -i64(int(err))
			return false
		}
		for event in events[:ready] {
			if event.res <= 0 || int(event.res) > sizes[event.user_data] {
				tier_bench_last_error = i64(event.res)
				return false
			}
		}
		pending -= int(ready)
	}
	return true
}

tier_bench_touch_mmap :: proc(mapped: []u8, start, length: int) {
	for offset := start; offset < start + length; offset += TIER_BENCH_PAGE {
		value := intrinsics.volatile_load(&mapped[offset])
		tier_bench_sink += u64(value)
	}
}

tier_bench_map :: proc(fd: linux.Fd, file_size: u64) -> (mapped: []u8, raw: rawptr, ok: bool) {
	raw = posix.mmap(nil, c.size_t(file_size), {.READ}, {.PRIVATE}, posix.FD(fd), 0)
	if raw == nil || raw == posix.MAP_FAILED {
		return nil, raw, false
	}
	return (cast([^]u8)raw)[:int(file_size)], raw, true
}

tier_bench_offsets :: proc(count: int, span: u64, limit: u64, out: []u64) {
	available := limit / span
	if available == 0 {
		available = 1
	}
	for index in 0 ..< count {
		hash := u64(index + 1) * u64(0x9E3779B97F4A7C15)
		out[index] = (hash % available) * span
	}
}

tier_bench_disk_one :: proc(
	path: string,
	label: string,
	ring: ^uring.Ring,
	pool8: ^tensor.Thread_Pool,
	mib: int,
	reps: int,
) {
	c_path := strings.clone_to_cstring(path, context.temp_allocator)
	fd, ok := tier_bench_open(c_path, direct = false)
	if !ok {
		return
	}
	defer linux.close(fd)
	direct_fd, direct_ok := tier_bench_open(c_path, direct = true)
	defer if direct_ok {
		linux.close(direct_fd)
	}
	file_size, allocated := tier_bench_file_size(fd)
	if file_size == 0 {
		return
	}
	tracy.message(fmt.tprintf("tier.disk label=%s path=%s bytes=%d allocated=%d", label, path, file_size, allocated))

	row_bytes :: 72
	row_count :: 64
	slice_bytes :: u64(1 << 20)
	slice_count :: 8
	bulk_bytes := min(u64(mib) << 20, file_size)
	bulk_bytes -= bulk_bytes % TIER_BENCH_PAGE
	bulk_bytes = min(bulk_bytes, u64(row_count)*u64(1 << 20))

	row_dst, _ := mem.alloc_bytes(TIER_BENCH_ALIGN + row_count*row_bytes, TIER_BENCH_ALIGN)
	defer delete(row_dst)
	row_dst_aligned := row_dst[TIER_BENCH_ALIGN:]
	direct_dst, _ := mem.alloc_bytes(row_count*TIER_BENCH_ALIGN, TIER_BENCH_ALIGN)
	defer delete(direct_dst)
	slice_dst, _ := mem.alloc_bytes(slice_count*int(slice_bytes), TIER_BENCH_ALIGN)
	defer delete(slice_dst)
	bulk_dst, _ := mem.alloc_bytes(int(bulk_bytes), TIER_BENCH_ALIGN)
	defer delete(bulk_dst)

	row_offsets: [row_count]u64
	row_sizes: [row_count]int
	aligned_offsets: [row_count]u64
	aligned_sizes: [row_count]int
	tier_bench_offsets(row_count, row_bytes, file_size, row_offsets[:])
	if file_size > TIER_BENCH_ALIGN {
		tier_bench_offsets(row_count, TIER_BENCH_ALIGN, file_size - TIER_BENCH_ALIGN, aligned_offsets[:])
	}
	for index in 0 ..< row_count {
		row_sizes[index] = row_bytes
		aligned_sizes[index] = TIER_BENCH_ALIGN
	}

	slice_offsets: [slice_count]u64
	slice_sizes: [slice_count]int
	tier_bench_offsets(slice_count, slice_bytes, file_size, slice_offsets[:])
	for index in 0 ..< slice_count {
		slice_sizes[index] = int(slice_bytes)
	}

	bulk_offsets: [row_count]u64
	bulk_sizes: [row_count]int
	chunk := u64(1 << 20)
	bulk_count := int(bulk_bytes / chunk)
	for index in 0 ..< bulk_count {
		bulk_offsets[index] = u64(index)*chunk
		bulk_sizes[index] = int(chunk)
	}

	run_disk_case :: proc(
		fd, direct_fd: linux.Fd,
		direct_ok: bool,
		ring: ^uring.Ring,
		pool8: ^tensor.Thread_Pool,
		purpose, label, mechanism: string,
		offsets: []u64,
		sizes: []int,
		dst: []u8,
		stride: int,
		cold: bool,
		drop_fd: linux.Fd,
		rep := -1,
	) {
		if cold {
			tier_bench_drop_cache(drop_fd)
		}
		use_direct := mechanism == "io_uring_direct"
		use_fd := use_direct ? direct_fd : fd
		if use_direct && !direct_ok {
			return
		}
		total := u64(0)
		for index in 0 ..< len(sizes) {
			total += u64(sizes[index])
		}
		qd := 1
		if mechanism == "io_uring" || mechanism == "io_uring_direct" {
			qd = len(offsets)
		} else if mechanism == "pread8" {
			qd = 8
		}
		hit := cold ? 0 : 1
		op := tier_bench_op_begin("SSD->RAM", purpose, mechanism, label, total, qd, hit, rep)
		success := true
		switch mechanism {
		case "pread1":
			success = tier_bench_pread(fd, offsets, sizes, dst, stride, nil)
		case "pread8":
			success = tier_bench_pread(fd, offsets, sizes, dst, stride, pool8)
		case "io_uring", "io_uring_direct":
			success = tier_bench_uring_read(ring, use_fd, offsets, sizes, dst, stride)
		}
		tier_bench_op_end(op)
		if !success {
			fmt.eprintfln("tier-bench: %s %s failed: %d", purpose, mechanism, tier_bench_last_error)
		}
	}

	// PLE rows: 72 bytes from random offsets, `reps` samples of each.
	for mechanism in ([]string{"pread1", "pread8", "io_uring", "io_uring_direct"}) {
		for cold in ([]bool{true, false}) {
			for rep in 0 ..< reps {
				if mechanism == "io_uring_direct" {
					run_disk_case(
						fd, direct_fd, direct_ok, ring, pool8, "ple_row", label, mechanism,
						aligned_offsets[:], aligned_sizes[:], direct_dst, TIER_BENCH_ALIGN, cold, fd, rep,
					)
				} else {
					run_disk_case(
						fd, direct_fd, direct_ok, ring, pool8, "ple_row", label, mechanism,
						row_offsets[:], row_sizes[:], row_dst_aligned, row_bytes, cold, fd, rep,
					)
				}
			}
		}
	}

	// Expert slices: eight 1 MiB slices, `reps` samples of each.
	for mechanism in ([]string{"pread1", "pread8", "io_uring", "io_uring_direct"}) {
		for cold in ([]bool{true, false}) {
			for rep in 0 ..< reps {
				run_disk_case(
					fd, direct_fd, direct_ok, ring, pool8, "expert", label, mechanism,
					slice_offsets[:], slice_sizes[:], slice_dst, int(slice_bytes), cold, fd, rep,
				)
			}
		}
	}
	{
		for cold in ([]bool{true, false}) {
			for rep in 0 ..< reps {
				if cold {
					tier_bench_drop_cache(fd)
				}
				mapped, mapped_raw, mapped_ok := tier_bench_map(fd, file_size)
				if mapped_ok {
					op := tier_bench_op_begin("SSD->RAM", "expert", "mmap", label, u64(slice_count)*slice_bytes, 1, cold ? 0 : 1, rep)
					for index in 0 ..< slice_count {
						tier_bench_touch_mmap(mapped, int(slice_offsets[index]), int(slice_bytes))
					}
					tier_bench_op_end(op)
					posix.munmap(mapped_raw, c.size_t(file_size))
				}
			}
		}
	}
	// MADV_WILLNEED returns when the request is queued, not when the pages
	// arrive. The request zone is not a transfer speed; the faulting scan
	// after it is the move.
	for rep in 0 ..< reps {
		tier_bench_drop_cache(fd)
		mapped, mapped_raw, mapped_ok := tier_bench_map(fd, file_size)
		if mapped_ok {
			op := tier_bench_op_begin("SSD->RAM", "expert", "madvise_request", label, u64(slice_count)*slice_bytes, 1, 0, rep)
			for index in 0 ..< slice_count {
				addr := rawptr(uintptr(raw_data(mapped)) + uintptr(slice_offsets[index]))
				_ = linux.madvise(addr, uint(slice_bytes), .WILLNEED)
			}
			tier_bench_op_end(op)
			op2 := tier_bench_op_begin("SSD->RAM", "expert", "mmap_after_madvise", label, u64(slice_count)*slice_bytes, 1, 0, rep)
			for index in 0 ..< slice_count {
				tier_bench_touch_mmap(mapped, int(slice_offsets[index]), int(slice_bytes))
			}
			tier_bench_op_end(op2)
			posix.munmap(mapped_raw, c.size_t(file_size))
		}
	}

	// Bulk sequential read.
	bulk_direct_offsets: [row_count]u64
	bulk_direct_sizes: [row_count]int
	direct_chunk := u64(2 << 20)
	bulk_direct_count := int(bulk_bytes / direct_chunk)
	for index in 0 ..< bulk_direct_count {
		bulk_direct_offsets[index] = u64(index)*direct_chunk
		bulk_direct_sizes[index] = int(direct_chunk)
	}
	if bulk_count > 0 {
		for mechanism in ([]string{"pread1", "pread8", "io_uring"}) {
			for cold in ([]bool{true, false}) {
				for rep in 0 ..< reps {
					run_disk_case(
						fd, direct_fd, direct_ok, ring, pool8, "bulk", label, mechanism,
						bulk_offsets[:bulk_count], bulk_sizes[:bulk_count], bulk_dst, int(chunk), cold, fd, rep,
					)
				}
			}
		}
		if bulk_direct_count > 0 {
			for cold in ([]bool{true, false}) {
				for rep in 0 ..< reps {
					run_disk_case(
						fd, direct_fd, direct_ok, ring, pool8, "bulk", label, "io_uring_direct",
						bulk_direct_offsets[:bulk_direct_count], bulk_direct_sizes[:bulk_direct_count],
						bulk_dst, int(direct_chunk), cold, fd, rep,
					)
				}
			}
		}
		for cold in ([]bool{true, false}) {
			for rep in 0 ..< reps {
				if cold {
					tier_bench_drop_cache(fd)
				}
				bulk_mapped, bulk_raw, bulk_ok := tier_bench_map(fd, file_size)
				if bulk_ok {
					op := tier_bench_op_begin("SSD->RAM", "bulk", "mmap", label, bulk_bytes, 1, cold ? 0 : 1, rep)
					tier_bench_touch_mmap(bulk_mapped, 0, int(bulk_bytes))
					tier_bench_op_end(op)
					posix.munmap(bulk_raw, c.size_t(file_size))
				}
			}
		}
	}

	// Btrfs comparison: sequential reads on this sample.
	if bulk_count > 0 {
		for mechanism in ([]string{"pread1", "pread8", "io_uring"}) {
			for rep in 0 ..< reps {
				run_disk_case(
					fd, direct_fd, direct_ok, ring, pool8, "btrfs", label, mechanism,
					bulk_offsets[:bulk_count], bulk_sizes[:bulk_count], bulk_dst, int(chunk), true, fd, rep,
				)
			}
		}
	}
}

tier_bench_vk_size :: proc(
	ctx: ^vk.Compute_Context,
	size: int,
	reps: int,
) -> bool {
	src, _ := mem.alloc_bytes(size, TIER_BENCH_ALIGN)
	defer delete(src)
	dst_host, _ := mem.alloc_bytes(size, TIER_BENCH_ALIGN)
	defer delete(dst_host)
	for index in 0 ..< size {
		src[index] = u8((index*31 + 7) & 0xFF)
	}
	bytes := u64(size)

	device, err := vk.create_buffer(ctx, bytes, .Device_Local)
	if err != .None {
		fmt.eprintfln("tier-bench: cannot allocate device buffer of %d bytes: %v", size, err)
		return false
	}
	defer vk.destroy_buffer(ctx, &device)
	staging, stage_err := vk.create_buffer(ctx, bytes, .Staging_GTT)
	if stage_err != .None {
		fmt.eprintfln("tier-bench: cannot allocate staging buffer: %v", stage_err)
		return false
	}
	defer vk.destroy_buffer(ctx, &staging)
	bar, bar_err := vk.create_buffer(ctx, bytes, .Device_Mapped)
	if bar_err != .None {
		fmt.eprintfln("tier-bench: cannot allocate BAR buffer: %v", bar_err)
		return false
	}
	defer vk.destroy_buffer(ctx, &bar)
	readback, read_err := vk.create_buffer(ctx, bytes, .Readback)
	if read_err != .None {
		fmt.eprintfln("tier-bench: cannot allocate readback buffer: %v", read_err)
		return false
	}
	defer vk.destroy_buffer(ctx, &readback)

	for rep in 0 ..< reps {
		// RAM -> VRAM through a staging buffer and the transfer queue.
		op := tier_bench_op_begin("RAM->VRAM", "expert", "staging_sdma", "", bytes, 1, 1, rep)
		mem.copy(staging.mapped, raw_data(src), size)
		{
			vk.copy_scope("copy.tier_upload")
			wait := tracy.zone("tier.wait")
			tracy.zone_text(wait, "move=RAM->VRAM purpose=expert mechanism=staging_sdma")
			if copy_err := vk.copy_buffer(ctx, &device, &staging, bytes); copy_err != .None {
				fmt.eprintfln("tier-bench: staging upload failed: %v", copy_err)
			}
		}
		tier_bench_op_end(op)

		// RAM -> VRAM written directly into the BAR mapping.
		op_bar := tier_bench_op_begin("RAM->VRAM", "expert", "bar_write", "", bytes, 1, 1, rep)
		mem.copy(bar.mapped, raw_data(src), size)
		tier_bench_op_end(op_bar)

		// VRAM -> RAM through a readback buffer.
		op_down := tier_bench_op_begin("VRAM->RAM", "expert", "staging_sdma", "", bytes, 1, 1, rep)
		{
			vk.copy_scope("copy.tier_readback")
			wait := tracy.zone("tier.wait")
			tracy.zone_text(wait, "move=VRAM->RAM purpose=expert mechanism=staging_sdma")
			if copy_err := vk.copy_buffer(ctx, &readback, &device, bytes); copy_err != .None {
				fmt.eprintfln("tier-bench: readback failed: %v", copy_err)
			}
		}
		mem.copy(raw_data(dst_host), readback.mapped, size)
		tier_bench_op_end(op_down)

		// VRAM -> RAM read directly from the BAR mapping.
		op_read := tier_bench_op_begin("VRAM->RAM", "expert", "bar_read", "", bytes, 1, 1, rep)
		mem.copy(raw_data(dst_host), bar.mapped, size)
		tier_bench_op_end(op_read)
	}
	vk.mem_sample(ctx)
	return true
}

tier_bench_option_int :: proc(options: ^Options, name: string, fallback: int) -> int {
	value, found := options.named[name]
	if !found {
		return fallback
	}
	parsed, ok := strconv.parse_int(value)
	if !ok || parsed <= 0 {
		fail(fmt.tprintf("option --%s needs a positive number", name))
	}
	return parsed
}

// cmd_tier_bench runs the tier-move benchmark. It prints no numbers: the
// numbers are in the Tracy trace.
cmd_tier_bench :: proc(args: []string) -> int {
	options := options_parse(args, TIER_BENCH_OPTIONS)
	defer options_destroy(&options)
	default_path, has_default := options.named["default-file"]
	none_path, has_none := options.named["none-file"]
	if !has_default {
		fail("tier-bench needs --default-file <path>")
	}
	if !has_none {
		fail("tier-bench needs --none-file <path>")
	}
	mib := tier_bench_option_int(&options, "mib", 64)
	reps := tier_bench_option_int(&options, "reps", 3)

	vk.mem_sample()

	pool8: tensor.Thread_Pool
	if err := tensor.thread_pool_init(&pool8, 8); err != .None {
		fail(fmt.tprintf("tier-bench: cannot start the thread pool: %v", err))
	}
	defer tensor.thread_pool_destroy(&pool8)

	ring: uring.Ring
	params := uring.DEFAULT_PARAMS
	if err := uring.init(&ring, &params, 128); err != nil {
		fail(fmt.tprintf("tier-bench: io_uring is not available: %v", err))
	}
	defer uring.destroy(&ring)

	vk.mem_sample()
	tier_bench_disk_one(default_path, "default", &ring, &pool8, mib, reps)
	tier_bench_disk_one(none_path, "none", &ring, &pool8, mib, reps)
	vk.mem_sample()

	ctx: vk.Compute_Context
	if err := vk.vk_init(&ctx); err != .None {
		fmt.eprintfln("tier-bench: Vulkan init failed: %v", err)
	} else {
		vk.mem_sample(&ctx)
		for size in ([]int{72, 4096, 1 << 20, 64 << 20}) {
			if !tier_bench_vk_size(&ctx, size, reps) {
				break
			}
		}
		vk.mem_sample(&ctx)
		vk.vk_destroy(&ctx)
	}
	vk.mem_sample()
	return 0
}
