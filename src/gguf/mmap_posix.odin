#+build linux, darwin, netbsd, openbsd, freebsd

package gguf

import "core:c"
import "core:os"
import "core:sys/posix"

// map_read_only maps `size` bytes of `file` read-only and lazily. It never
// prefaults: there is no MAP_POPULATE, and MADV_RANDOM tells the kernel the
// access pattern is not a sequential stream, so touching a header does not pull
// tensor payload pages into memory.
@(private)
map_read_only :: proc(file: ^os.File, size: u64) -> ([]u8, Error) {
	if size == 0 {
		return nil, .None
	}
	if size > u64(max(int)) {
		return nil, .Unsupported
	}
	length := c.size_t(size)
	addr := posix.mmap(nil, length, {.READ}, {.PRIVATE}, posix.FD(os.fd(file)), 0)
	if addr == nil || addr == posix.MAP_FAILED {
		return nil, .Open_Failed
	}
	posix.posix_madvise(addr, length, .RANDOM)
	return (cast([^]u8)addr)[:int(size)], .None
}

// unmap_read_only drops a mapping created by map_read_only.
@(private)
unmap_read_only :: proc(mapped: []u8) {
	if len(mapped) == 0 {
		return
	}
	posix.munmap(raw_data(mapped), c.size_t(len(mapped)))
}
