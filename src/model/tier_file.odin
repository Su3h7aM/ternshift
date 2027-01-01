package model

import "base:intrinsics"
import "core:fmt"
import "core:os"
import "core:strings"
import "core:time"

// Files of the SSD tiers: the learned heat profile and the saved KV state.

Tier_File_Error :: enum u8 {
	None,
	Write_Failed,
	Rename_Failed,
}

// TIER_FILE_TEMP_MARK is in the name of each file that is not complete.
TIER_FILE_TEMP_MARK :: ".tmp."

// tier_cache_dir returns `<user cache>/ternshift/<name>`, or "" when the environment
// gives no cache directory. A relative XDG_CACHE_HOME is ignored, as the XDG
// specification requires.
tier_cache_dir :: proc(name, xdg_cache_home, home: string, allocator := context.allocator) -> string {
	if strings.has_prefix(xdg_cache_home, "/") {
		return fmt.aprintf("%s/ternshift/%s", xdg_cache_home, name, allocator = allocator)
	}
	if strings.has_prefix(home, "/") {
		return fmt.aprintf("%s/.cache/ternshift/%s", home, name, allocator = allocator)
	}
	return ""
}

// tier_file_save_atomic writes `parts` to `<path>.tmp.<pid>`, syncs it and renames
// it over `path`, so a crash leaves the old file or the new one, never a mix.
// `mtime` sets the modification time when it is not zero. With `drop_cache` the
// pages of the file do not stay in the page cache.
tier_file_save_atomic :: proc(
	path: string, parts: [][]u8, perm := os.Permissions_Default_File, mtime := time.Time{}, drop_cache := false,
) -> Tier_File_Error {
	temp_path := fmt.aprintf("%s%s%d", path, TIER_FILE_TEMP_MARK, os.get_pid(), allocator = context.temp_allocator)
	file, open_err := os.open(temp_path, {.Write, .Create, .Trunc}, perm)
	if open_err != nil {
		return .Write_Failed
	}
	ok := true
	for part in parts {
		written, write_err := os.write(file, part)
		ok &&= write_err == nil && written == len(part)
	}
	ok = os.sync(file) == nil && ok
	if mtime != {} {
		ok = os.fchange_times(file, mtime, mtime) == nil && ok
	}
	if drop_cache {
		tier_file_drop_cache(os.fd(file))
	}
	ok = os.close(file) == nil && ok
	if !ok {
		os.remove(temp_path)
		return .Write_Failed
	}
	if os.rename(temp_path, path) != nil {
		os.remove(temp_path)
		return .Rename_Failed
	}
	return .None
}

// tier_file_drop_cache removes the clean pages of the file `fd` from the page cache, which
// the experts need more.
tier_file_drop_cache :: proc(fd: uintptr) {
	when ODIN_OS == .Linux {
		when ODIN_ARCH == .amd64 {
			SYS_FADVISE64 :: uintptr(221)
		} else when ODIN_ARCH == .arm64 {
			SYS_FADVISE64 :: uintptr(223)
		} else {
			SYS_FADVISE64 :: uintptr(0)
		}
		POSIX_FADV_DONTNEED :: uintptr(4)
		when SYS_FADVISE64 != 0 {
			_ = intrinsics.syscall(SYS_FADVISE64, fd, 0, 0, POSIX_FADV_DONTNEED)
		}
	}
}
