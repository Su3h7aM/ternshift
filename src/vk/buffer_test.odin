package vk

import "core:testing"
import "vendor:vulkan"

@(test)
buffer_window_range :: proc(t: ^testing.T) {
	buffer := Buffer{handle = 1, base = 1024, size = 512}
	caps := Device_Caps{min_storage_buffer_offset_alignment = 256}
	size, err := resolve_buffer_range({buffer = &buffer, offset = 256}, caps)
	testing.expect(t, err == .None && size == 256)
	ctx := Compute_Context{caps = caps}
	infos: [1]vulkan.DescriptorBufferInfo
	ranges := [?]Buffer_Range{{buffer = &buffer, offset = 256}}
	testing.expect(t, prepare_descriptor_infos(&ctx, ranges[:], infos[:]) == .None)
	testing.expect(t, infos[0].offset == 1280 && infos[0].range == 256)
	_, err = resolve_buffer_range({buffer = &buffer, offset = 256, size = 257}, caps)
	testing.expect(t, err == .Buffer_Too_Small)
	buffer.base += 1
	_, err = resolve_buffer_range({buffer = &buffer}, caps)
	testing.expect(t, err == .Misaligned_Buffer_Offset)
}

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
