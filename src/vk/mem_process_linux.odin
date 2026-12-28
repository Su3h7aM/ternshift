package vk

import "../tracy"
@(require) import "core:sys/linux"
@(require) import "core:sys/posix"

// The resident bytes and the page faults of the process.
@(private)
process_memory :: proc() -> (rss, major, minor: u64) {
	when tracy.ENABLED {
		usage: linux.RUsage
		if linux.getrusage(.SELF, &usage) == .NONE {
			major, minor = u64(usage.majflt_word), u64(usage.minflt_word)
		}
		file, err := linux.open("/proc/self/statm", {})
		if err == .NONE {
			defer linux.close(file)
			data: [128]u8
			count, _ := linux.read(file, data[:])
			// The second field is the number of resident pages.
			field := 0
			pages: u64
			for byte in data[:max(count, 0)] {
				if byte == ' ' {
					field += 1
					if field > 1 {
						break
					}
				} else if field == 1 {
					pages = pages * 10 + u64(byte - '0')
				}
			}
			rss = pages * u64(posix.sysconf(._PAGESIZE))
		}
	}
	return
}
