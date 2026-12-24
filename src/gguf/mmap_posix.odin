#+build linux, darwin, netbsd, openbsd, freebsd

package gguf

import "base:intrinsics"
import "core:c"
import "core:os"
import "core:sys/posix"

when ODIN_OS == .Linux {
	@(private)
	open_direct :: proc(path: cstring, name: string) -> ^os.File {
		O_DIRECT :: 1 << 16 when ODIN_ARCH == .arm64 || ODIN_ARCH == .arm32 else 1 << 14
		flags := posix.O_Flags{.CLOEXEC} + transmute(posix.O_Flags)c.int(O_DIRECT)
		fd := posix.open(path, flags)
		if fd < 0 {
			return nil
		}
		return os.new_file(uintptr(fd), name)
	}
}

// fadvise64 syscall numbers from core:sys/linux. That package is not imported
// because this file also builds for BSD and Darwin, where it does not exist.
when ODIN_OS == .Linux && ODIN_ARCH == .amd64 {
	@(private)
	SYS_FADVISE64 :: uintptr(221)
} else when ODIN_OS == .Linux && ODIN_ARCH == .arm64 {
	@(private)
	SYS_FADVISE64 :: uintptr(223)
}

// map_read_only maps `size` bytes of `file` read-only and lazily. It never
// prefaults: there is no MAP_POPULATE, so touching a header does not pull
// tensor payload pages into memory. It also leaves the readahead advice alone:
// MADV_RANDOM here would disable the kernel's sequential readahead for the
// fault stream, which is the only prefetching a mapped shard gets.
@(private)
map_read_only :: proc(file: ^os.File, size: u64) -> ([]u8, Error) {
	return map_at(file, 0, size)
}

map_shard_range :: proc(shard: ^Shard, offset, size: u64) -> ([]u8, Error) {
	if offset > shard.size || size > shard.size - offset {
		return nil, .Tensor_Out_Of_Bounds
	}
	return map_at(shard.file, offset, size)
}

@(private)
map_at :: proc(file: ^os.File, offset, size: u64) -> ([]u8, Error) {
	if size == 0 {
		return nil, .None
	}
	if size > u64(max(int)) {
		return nil, .Unsupported
	}
	length := c.size_t(size)
	addr := posix.mmap(nil, length, {.READ}, {.PRIVATE}, posix.FD(os.fd(file)), posix.off_t(offset))
	if addr == nil || addr == posix.MAP_FAILED {
		return nil, .Open_Failed
	}
	return (cast([^]u8)addr)[:int(size)], .None
}

// unmap_read_only drops a mapping created by map_read_only.
unmap_read_only :: proc(mapped: []u8) {
	if len(mapped) == 0 {
		return
	}
	posix.munmap(raw_data(mapped), c.size_t(len(mapped)))
}

// advise_random_access tells the kernel that reads from `file` are random, so
// os.read_at does not trigger sequential readahead on every tensor read. Only
// cold shards get this: they never map their payload and pread it in random
// tensor order (the PLE shard is the one that matters), while mapped shards
// keep the default readahead so the kernel prefetches ahead of the fault
// stream. The advice is only a hint: a failing call is ignored, which covers
// special files that reject it. Other platforms and architectures keep the
// kernel default.
@(private)
advise_random_access :: proc(file: ^os.File) {
	when ODIN_OS == .Linux && (ODIN_ARCH == .amd64 || ODIN_ARCH == .arm64) {
		POSIX_FADV_RANDOM :: 1
		_ = intrinsics.syscall(SYS_FADVISE64, uintptr(os.fd(file)), 0, 0, POSIX_FADV_RANDOM)
	}
}
