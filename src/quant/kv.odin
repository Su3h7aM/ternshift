package quant

import "core:math"
import "core:slice"
import "core:strings"

KV_Cache_Type :: enum u8 {
	Auto,
	F32,
	F16,
	BF16,
	Q8_0,
	Q4_0,
	Q4_1,
	Q5_0,
	Q5_1,
	IQ4_NL,
}

KV_CACHE_TYPES :: "f32, f16, bf16, q8_0, q4_0, q4_1, q5_0, q5_1, iq4_nl"

parse_kv_cache_type :: proc(name: string) -> (KV_Cache_Type, bool) {
	names := [KV_Cache_Type]string{
		.Auto = "", .F32 = "f32", .F16 = "f16", .BF16 = "bf16", .Q8_0 = "q8_0",
		.Q4_0 = "q4_0", .Q4_1 = "q4_1", .Q5_0 = "q5_0", .Q5_1 = "q5_1", .IQ4_NL = "iq4_nl",
	}
	for label, dtype in names {
		if dtype != .Auto && strings.equal_fold(name, label) {
			return dtype, true
		}
	}
	return .Auto, false
}

kv_row_bytes :: proc(dtype: KV_Cache_Type, dim: int) -> int {
	if dim <= 0 {
		return 0
	}
	blocks := dim / QK8_0 if dim % QK8_0 == 0 else 0
	switch dtype {
	case .Auto:   return 0
	case .F32:    return dim * size_of(f32)
	case .F16, .BF16: return dim * size_of(u16)
	case .Q8_0:   return blocks * size_of(Block_Q8_0)
	case .Q4_0:   return blocks * size_of(Block_Q4_0)
	case .Q4_1:   return blocks * size_of(Block_Q4_1)
	case .Q5_0:   return blocks * size_of(Block_Q5_0)
	case .Q5_1:   return blocks * size_of(Block_Q5_1)
	case .IQ4_NL: return blocks * size_of(Block_IQ4_NL)
	}
	unreachable()
}

@(private)
iq4_code :: proc(value: f32) -> int {
	low, high := 0, 15
	for low < high {
		mid := (low + high)/2
		if 2*value > f32(KVALUES_IQ4NL[mid]) + f32(KVALUES_IQ4NL[mid+1]) {
			low = mid + 1
		} else {
			high = mid
		}
	}
	return low
}

@(private)
quantize_kv_block :: proc(dtype: KV_Cache_Type, src: []f32, dst: []u8) {
	low, high := src[0], src[0]
	for value in src[1:] {
		low, high = min(low, value), max(high, value)
	}
	peak := low if abs(low) > abs(high) else high
	levels := 32 if dtype == .Q5_0 || dtype == .Q5_1 else 16
	bias := levels/2
	scale := -peak/f32(bias)
	offset: f32
	if dtype == .Q4_1 || dtype == .Q5_1 {
		bias = 0
		offset = low
		scale = (high-low)/f32(levels-1)
	} else if dtype == .IQ4_NL {
		scale = -peak/127
	}
	packed: [16]u8
	upper: u32
	if scale != 0 {
		for value, index in src {
			scaled := (value-offset)/scale
			code := iq4_code(scaled) if dtype == .IQ4_NL else clamp(int(math.round_f32(scaled))+bias, 0, levels-1)
			packed[index%16] |= u8(code & 15) << uint(4*(index/16))
			upper |= u32(code >> 4) << uint(index)
		}
	}
	step, minimum := f32_to_f16(scale), f32_to_f16(offset)
	#partial switch dtype {
	case .Q4_0:   slice.reinterpret([]Block_Q4_0, dst)[0] = {step, packed}
	case .Q4_1:   slice.reinterpret([]Block_Q4_1, dst)[0] = {step, minimum, packed}
	case .Q5_0:   slice.reinterpret([]Block_Q5_0, dst)[0] = {step, upper, packed}
	case .Q5_1:   slice.reinterpret([]Block_Q5_1, dst)[0] = {step, minimum, upper, packed}
	case .IQ4_NL: slice.reinterpret([]Block_IQ4_NL, dst)[0] = {step, packed}
	case: unreachable()
	}
}

quantize_kv_row :: proc(dtype: KV_Cache_Type, src: []f32, dst: []u8) {
	assert(len(dst) > 0 && len(dst) == kv_row_bytes(dtype, len(src)))
	switch dtype {
	case .Auto: unreachable()
	case .F32:
		copy(dst, slice.reinterpret([]u8, src))
	case .F16, .BF16:
		words := slice.reinterpret([]u16, dst)
		for value, index in src {
			words[index] = f32_to_f16(value) if dtype == .F16 else f32_to_bf16(value)
		}
	case .Q8_0:
		quantize_row_q8_0(src, slice.reinterpret([]Block_Q8_0, dst))
	case .Q4_0, .Q4_1, .Q5_0, .Q5_1, .IQ4_NL:
		stride := kv_row_bytes(dtype, QK8_0)
		for block in 0..<len(src)/QK8_0 {
			quantize_kv_block(dtype, src[block*QK8_0:][:QK8_0], dst[block*stride:][:stride])
		}
	}
}

dequantize_kv_row :: proc(dtype: KV_Cache_Type, src: []u8, dst: []f32) {
	assert(len(src) > 0 && len(src) == kv_row_bytes(dtype, len(dst)))
	switch dtype {
	case .Auto: unreachable()
	case .F32: copy(slice.reinterpret([]u8, dst), src)
	case .F16: dequantize_row_f16(slice.reinterpret([]u16, src), dst)
	case .BF16: dequantize_row_bf16(slice.reinterpret([]u16, src), dst)
	case .Q8_0: dequantize_row_q8_0(slice.reinterpret([]Block_Q8_0, src), dst)
	case .IQ4_NL: dequantize_row_iq4_nl(slice.reinterpret([]Block_IQ4_NL, src), dst)
	case .Q4_0, .Q4_1, .Q5_0, .Q5_1:
		for block in 0..<len(dst)/QK8_0 {
			values: [QK8_0]f32
			#partial switch dtype {
			case .Q4_0: values = dequantize_q4_0(slice.reinterpret([]Block_Q4_0, src)[block])
			case .Q4_1: values = dequantize_q4_1(slice.reinterpret([]Block_Q4_1, src)[block])
			case .Q5_0: values = dequantize_q5_0(slice.reinterpret([]Block_Q5_0, src)[block])
			case .Q5_1: values = dequantize_q5_1(slice.reinterpret([]Block_Q5_1, src)[block])
			}
			copy(dst[block*QK8_0:], values[:])
		}
	}
}
