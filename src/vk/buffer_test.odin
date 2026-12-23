package vk

import "core:testing"

@(test)
buffer_vram_ledger :: proc(t: ^testing.T) {
	usage := VRAM_Usage{vram_hard_limit_bytes = 1024}
	ledger_add(&usage, 768)
	testing.expect_value(t, vram_remaining(usage), u64(256))
	ledger_add(&usage, 256)
	testing.expect_value(t, vram_remaining(usage), u64(0))
	ledger_release(&usage, 768)
	testing.expect_value(t, usage.vram_allocated_bytes, u64(256))
	testing.expect_value(t, usage.vram_peak_bytes, u64(1024))
	usage.vram_hard_limit_bytes = 128
	testing.expect_value(t, vram_remaining(usage), u64(0))
	ledger_release(&usage, 256)
	usage.vram_hard_limit_bytes = 0
	testing.expect_value(t, vram_remaining(usage), max(u64))
}
