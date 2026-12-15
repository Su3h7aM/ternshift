package quant

import "core:testing"

@(test)
kv_row_round_trip :: proc(t: ^testing.T) {
	sizes := [KV_Cache_Type]int{
		.Auto = 0, .F32 = 128, .F16 = 64, .BF16 = 64, .Q8_0 = 34,
		.Q4_0 = 18, .Q4_1 = 20, .Q5_0 = 22, .Q5_1 = 24, .IQ4_NL = 18,
	}
	tolerance := [KV_Cache_Type]f32{
		.Auto = 0, .F32 = 0, .F16 = 0.001, .BF16 = 0.005, .Q8_0 = 0.005,
		.Q4_0 = 0.126, .Q4_1 = 0.068, .Q5_0 = 0.064, .Q5_1 = 0.034, .IQ4_NL = 0.112,
	}
	for dtype in KV_Cache_Type {
		if dtype == .Auto {
			continue
		}
		src, dst: [256]f32
		for &value, index in src {
			switch index/32 {
			case 0: value = 0
			case 1: value = -0.75
			case 2: value = 1
			case: value = f32((index*71)%201 - 100)/100
			}
		}
		for dim in ([]int{128, 256}) {
			count := kv_row_bytes(dtype, dim)
			testing.expect_value(t, count, sizes[dtype]*(dim/32))
			storage: [1024]u8
			quantize_kv_row(dtype, src[:dim], storage[:count])
			dequantize_kv_row(dtype, storage[:count], dst[:dim])
			for value, index in dst[:dim] {
				testing.expectf(t, abs(value-src[index]) <= tolerance[dtype], "%v[%d] %v vs %v", dtype, index, value, src[index])
			}
		}
		if dtype >= .Q8_0 {
			testing.expect_value(t, kv_row_bytes(dtype, 33), 0)
		}
	}
}

@(test)
kv_device_row_round_trip :: proc(t: ^testing.T) {
	device := [KV_Cache_Type]int{
		.Auto = 0, .F32 = 128, .F16 = 64, .BF16 = 64, .Q8_0 = 36,
		.Q4_0 = 20, .Q4_1 = 20, .Q5_0 = 24, .Q5_1 = 24, .IQ4_NL = 20,
	}
	src: [128]f32
	for &value, index in src {
		value = f32((index*37)%101 - 50)/40
	}
	for dtype in KV_Cache_Type {
		if dtype == .Auto {
			continue
		}
		size := kv_device_row_bytes(dtype, len(src))
		testing.expect_value(t, size, device[dtype]*len(src)/32)
		testing.expect_value(t, size%4, 0)
		ggml, back: [512]u8
		on_device: [576]u8
		count := kv_row_bytes(dtype, len(src))
		quantize_kv_row(dtype, src[:], ggml[:count])
		kv_row_to_device(dtype, ggml[:count], on_device[:size])
		kv_row_from_device(dtype, on_device[:size], back[:count])
		testing.expectf(t, ggml == back, "%v device layout round trip", dtype)
		if dtype >= .Q8_0 {
			testing.expect_value(t, kv_device_row_bytes(dtype, 48), 0)
		}
	}
	// Q8_0 keeps 36 of F16's 64 bytes per 32 values, Q4_0 20.
	testing.expect_value(t, kv_device_row_bytes(.Q8_0, 128)*16, kv_device_row_bytes(.F16, 128)*9)
	testing.expect_value(t, kv_device_row_bytes(.Q4_0, 128)*16, kv_device_row_bytes(.F16, 128)*5)
}
