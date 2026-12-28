#+build linux
package vk

@(require) import "core:sys/posix"

// AddressSanitizer test builds keep one library, RADV, loaded.
// Mesa allocates the CPU topology once and never frees it (get_cpu_topology in
// util/u_cpu_detect.c). The Vulkan loader unloads the driver, so LeakSanitizer reports
// that memory, without symbols. A loaded driver keeps it reachable. RADV leaks that
// nothing can reach are still reported.
when ODIN_TEST && .Address in ODIN_SANITIZER_FLAGS {
	@(init)
	asan_keep_radv_loaded :: proc "contextless" () {
		RTLD_NODELETE :: posix.RTLD_Flag_Bits(12)
		posix.dlopen("libvulkan_radeon.so", {.NOW, RTLD_NODELETE})
	}
}
