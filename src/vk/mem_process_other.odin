#+build !linux
package vk

// Not measured on this platform.
@(private)
process_memory :: proc() -> (rss, major, minor: u64) {
	return
}
