package vk

import "core:slice"
import "core:testing"
import "../quant"

@(private)
lora_delta_test_put_u16 :: proc(bytes: []u8, offset: int, value: u16) {
	bytes[offset] = u8(value)
	bytes[offset + 1] = u8(value >> 8)
}

@(private)
lora_delta_test_fill_q4_k_row :: proc(row: []u8, seed: int) {
	assert(len(row) > 0 && len(row) % LORA_DELTA_Q4_K_BLOCK_BYTES == 0)
	for base := 0; base < len(row); base += LORA_DELTA_Q4_K_BLOCK_BYTES {
		block := base / LORA_DELTA_Q4_K_BLOCK_BYTES
		d := f32(1 + (seed + block)%5)/1024.0
		dmin := f32(1 + (seed + 2*block)%3)/2048.0
		lora_delta_test_put_u16(row, base, quant.f32_to_f16(d))
		lora_delta_test_put_u16(row, base + 2, quant.f32_to_f16(dmin))
		for index in 0 ..< 12 {
			row[base + 4 + index] = u8((seed*13 + block*7 + index*11) % 64)
		}
		for index in 0 ..< 128 {
			row[base + 16 + index] = u8((seed*17 + block*31 + index*29) % 256)
		}
	}
}

@(private)
lora_delta_test_fill_q8_0_row :: proc(row: []u8, seed: int) {
	assert(len(row) > 0 && len(row) % LORA_DELTA_Q8_0_HOST_BLOCK_BYTES == 0)
	for base := 0; base < len(row); base += LORA_DELTA_Q8_0_HOST_BLOCK_BYTES {
		block := base / LORA_DELTA_Q8_0_HOST_BLOCK_BYTES
		d := f32(1 + (seed + block)%4)/512.0
		lora_delta_test_put_u16(row, base, quant.f32_to_f16(d))
		for index in 0 ..< 32 {
			row[base + 2 + index] = u8((seed*5 + block*13 + index*7) % 256)
		}
	}
}

@(test)
lora_delta_quantized_layout_and_prepare :: proc(t: ^testing.T) {
	sizes := []struct {
		format: LoRA_Delta_Format,
		elements, host, device: int,
	}{
		{.Q4_K, 256, 144, 144},
		{.Q4_K, 512, 288, 288},
		{.Q8_0, 32, 34, 36},
		{.Q8_0, 64, 68, 72},
	}
	for entry in sizes {
		host, host_ok := lora_delta_operand_host_bytes(entry.format, entry.elements)
		device, device_ok := lora_delta_operand_device_bytes(entry.format, entry.elements)
		if !testing.expectf(
			t, host_ok && device_ok, "%v size helpers must accept %d elements",
			entry.format, entry.elements,
		) {
			return
		}
		testing.expect_value(t, host, entry.host)
		testing.expect_value(t, device, entry.device)
	}
	_, q4_ok := lora_delta_operand_host_bytes(.Q4_K, 255)
	_, q8_ok := lora_delta_operand_host_bytes(.Q8_0, 33)
	testing.expect(t, !q4_ok && !q8_ok, "partial quantized rows must be rejected")

	testing.expect(t, lora_delta_operand_valid(.Q4_K, 256, 144, 256))
	testing.expect(t, lora_delta_operand_valid(.Q8_0, 32, 34, 32))
	testing.expect(t, !lora_delta_operand_valid(.Q8_0, 32, 36, 32))
	testing.expect(t, !lora_delta_operand_valid(.Q8_0, 32, 0, 32))
	testing.expect(t, !lora_delta_operand_valid(.Q4_K, 256, 0, 256))

	q8_raw := make([]u8, 34)
	defer delete(q8_raw)
	lora_delta_test_fill_q8_0_row(q8_raw, 7)
	q8_device := make([]u8, 36)
	defer delete(q8_device)
	testing.expect(t, lora_delta_prepare_operand(.Q8_0, q8_raw, nil, 32, q8_device))
	testing.expect(t, slice.equal(q8_device[:2], q8_raw[:2]) && slice.equal(q8_device[4:], q8_raw[2:]))
	testing.expect(t, !lora_delta_prepare_operand(.Q8_0, q8_raw[:33], nil, 32, q8_device))
	testing.expect(t, q8_device[2] == 0 && q8_device[3] == 0, "Q8_0 block padding must be zero")

	q4_raw := make([]u8, 144)
	defer delete(q4_raw)
	lora_delta_test_fill_q4_k_row(q4_raw, 11)
	q4_device := make([]u8, 144)
	defer delete(q4_device)
	testing.expect(t, lora_delta_prepare_operand(.Q4_K, q4_raw, nil, 256, q4_device))
	testing.expect(t, slice.equal(q4_device, q4_raw), "Q4_K prepare must preserve the GGML superblock")
}
