package quant

QK8_0 :: 32
QK4_NL :: 32
QK_PTQ1 :: 128
QK_K :: 256
K_SCALE_SIZE :: 12

@(rodata)
KVALUES_IQ4NL := [16]i8{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}

Block_Q8_0 :: struct #packed {
	d:  u16,
	qs: [QK8_0]i8,
}

Block_Q4_0 :: struct #packed { d: u16, qs: [QK8_0 / 2]u8 }
Block_Q4_1 :: struct #packed { d, m: u16, qs: [QK8_0 / 2]u8 }
Block_Q5_0 :: struct #packed { d: u16, qh: u32, qs: [QK8_0 / 2]u8 }
Block_Q5_1 :: struct #packed { d, m: u16, qh: u32, qs: [QK8_0 / 2]u8 }
Block_Q8_1 :: struct #packed { d, sum: u16, qs: [QK8_0]i8 }
Block_Q1_0 :: struct #packed { d: u16, qs: [16]u8 }
Block_Q2_0 :: struct #packed { d: u16, qs: [16]u8 }
Block_TQ1_0 :: struct #packed { qs: [48]u8, qh: [4]u8, d: u16 }
Block_TQ2_0 :: struct #packed { qs: [64]u8, d: u16 }
Block_PTQ1_0 :: struct #packed { qs: [24]u8, qh: [2]u8, d: u16 }
Block_PTQ1_S :: struct #packed { qs: [24]u8, qh: [2]u8, d: u16, st: [8]u8 }
Block_MXFP4 :: struct #packed { exponent: u8, qs: [16]u8 }
Block_NVFP4 :: struct #packed { scales: [4]u8, qs: [32]u8 }

Block_Q2_K :: struct #packed {
	scales: [QK_K / 16]u8,
	qs: [QK_K / 4]u8,
	d: u16,
	dmin: u16,
}

Block_Q3_K :: struct #packed {
	hmask: [QK_K / 8]u8,
	qs: [QK_K / 4]u8,
	scales: [K_SCALE_SIZE]u8,
	d: u16,
}

Block_Q4_K :: struct #packed {
	d:      u16,
	dmin:   u16,
	scales: [K_SCALE_SIZE]u8,
	qs:     [QK_K / 2]u8,
}

Block_Q5_K :: struct #packed {
	d:      u16,
	dmin:   u16,
	scales: [K_SCALE_SIZE]u8,
	qh:     [QK_K / 8]u8,
	qs:     [QK_K / 2]u8,
}

Block_Q6_K :: struct #packed {
	ql:     [QK_K / 2]u8,
	qh:     [QK_K / 4]u8,
	scales: [QK_K / 16]i8,
	d:      u16,
}

Block_Q8_K :: struct #packed {
	d:     f32,
	qs:    [QK_K]i8,
	bsums: [QK_K / 16]i16,
}

Block_IQ4_NL :: struct #packed {
	d:  u16,
	qs: [QK4_NL / 2]u8,
}

Block_IQ4_XS :: struct #packed {
	d:        u16,
	scales_h: u16,
	scales_l: [QK_K / 64]u8,
	qs:       [QK_K / 2]u8,
}

Block_IQ2_XXS :: struct #packed {
	d:  u16,
	qs: [QK_K / 8]u16,
}

Block_IQ2_XS :: struct #packed {
	d:      u16,
	qs:     [QK_K / 8]u16,
	scales: [QK_K / 32]u8,
}

Block_IQ2_S :: struct #packed {
	d:      u16,
	qs:     [QK_K / 4]u8,
	qh:     [QK_K / 32]u8,
	scales: [QK_K / 32]u8,
}

Block_IQ3_XXS :: struct #packed {
	d:  u16,
	qs: [3 * QK_K / 8]u8,
}

Block_IQ3_S :: struct #packed {
	d:      u16,
	qs:     [QK_K / 4]u8,
	qh:     [QK_K / 32]u8,
	signs:  [QK_K / 8]u8,
	scales: [QK_K / 64]u8,
}

Block_IQ1_S :: struct #packed {
	d:  u16,
	qs: [QK_K / 8]u8,
	qh: [QK_K / 32]u16,
}

Block_IQ1_M :: struct #packed {
	qs:     [QK_K / 8]u8,
	qh:     [QK_K / 16]u8,
	scales: [QK_K / 32]u8,
}

#assert(size_of(Block_Q8_0) == 34)
#assert(size_of(Block_Q4_0) == 18)
#assert(size_of(Block_Q4_1) == 20)
#assert(size_of(Block_Q4_1) == 20)
#assert(size_of(Block_Q5_0) == 22)
#assert(size_of(Block_Q5_1) == 24)
#assert(size_of(Block_Q8_1) == 36)
#assert(size_of(Block_Q2_K) == 84)
#assert(size_of(Block_Q3_K) == 110)
#assert(offset_of(Block_Q8_0, d) == 0)
#assert(offset_of(Block_Q8_0, qs) == 2)

#assert(size_of(Block_Q4_K) == 144)
#assert(offset_of(Block_Q4_K, d) == 0)
#assert(offset_of(Block_Q4_K, dmin) == 2)
#assert(offset_of(Block_Q4_K, scales) == 4)
#assert(offset_of(Block_Q4_K, qs) == 16)

#assert(size_of(Block_Q5_K) == 176)
#assert(offset_of(Block_Q5_K, d) == 0)
#assert(offset_of(Block_Q5_K, dmin) == 2)
#assert(offset_of(Block_Q5_K, scales) == 4)
#assert(offset_of(Block_Q5_K, qh) == 16)
#assert(offset_of(Block_Q5_K, qs) == 48)

#assert(size_of(Block_Q6_K) == 210)
#assert(offset_of(Block_Q6_K, ql) == 0)
#assert(offset_of(Block_Q6_K, qh) == 128)
#assert(offset_of(Block_Q6_K, scales) == 192)
#assert(offset_of(Block_Q6_K, d) == 208)

#assert(size_of(Block_Q8_K) == 292)
#assert(offset_of(Block_Q8_K, d) == 0)
#assert(offset_of(Block_Q8_K, qs) == 4)
#assert(offset_of(Block_Q8_K, bsums) == 260)

#assert(size_of(Block_IQ4_NL) == 18)
#assert(offset_of(Block_IQ4_NL, d) == 0)
#assert(offset_of(Block_IQ4_NL, qs) == 2)

#assert(size_of(Block_IQ4_XS) == 136)
#assert(offset_of(Block_IQ4_XS, d) == 0)
#assert(offset_of(Block_IQ4_XS, scales_h) == 2)
#assert(offset_of(Block_IQ4_XS, scales_l) == 4)
#assert(offset_of(Block_IQ4_XS, qs) == 8)

#assert(size_of(Block_IQ2_XXS) == 66)
#assert(offset_of(Block_IQ2_XXS, d) == 0)
#assert(offset_of(Block_IQ2_XXS, qs) == 2)

#assert(size_of(Block_IQ2_XS) == 74)
#assert(offset_of(Block_IQ2_XS, d) == 0)
#assert(offset_of(Block_IQ2_XS, qs) == 2)
#assert(offset_of(Block_IQ2_XS, scales) == 66)

#assert(size_of(Block_IQ2_S) == 82)
#assert(offset_of(Block_IQ2_S, d) == 0)
#assert(offset_of(Block_IQ2_S, qs) == 2)
#assert(offset_of(Block_IQ2_S, qh) == 66)
#assert(offset_of(Block_IQ2_S, scales) == 74)

#assert(size_of(Block_IQ3_XXS) == 98)
#assert(offset_of(Block_IQ3_XXS, d) == 0)
#assert(offset_of(Block_IQ3_XXS, qs) == 2)

#assert(size_of(Block_IQ3_S) == 110)
#assert(offset_of(Block_IQ3_S, d) == 0)
#assert(offset_of(Block_IQ3_S, qs) == 2)
#assert(offset_of(Block_IQ3_S, qh) == 66)
#assert(offset_of(Block_IQ3_S, signs) == 74)
#assert(offset_of(Block_IQ3_S, scales) == 106)

#assert(size_of(Block_IQ1_S) == 50)
#assert(offset_of(Block_IQ1_S, d) == 0)
#assert(offset_of(Block_IQ1_S, qs) == 2)
#assert(offset_of(Block_IQ1_S, qh) == 34)

#assert(size_of(Block_IQ1_M) == 56)
#assert(offset_of(Block_IQ1_M, qs) == 0)
#assert(offset_of(Block_IQ1_M, qh) == 32)
#assert(offset_of(Block_IQ1_M, scales) == 48)

#assert(size_of(Block_PTQ1_0) == 28)
#assert(offset_of(Block_PTQ1_0, qs) == 0)
#assert(offset_of(Block_PTQ1_0, qh) == 24)
#assert(offset_of(Block_PTQ1_0, d) == 26)

#assert(size_of(Block_PTQ1_S) == 36)
#assert(offset_of(Block_PTQ1_S, qs) == 0)
#assert(offset_of(Block_PTQ1_S, qh) == 24)
#assert(offset_of(Block_PTQ1_S, d) == 26)
#assert(offset_of(Block_PTQ1_S, st) == 28)

// The cast to f16 performs IEEE-754 binary16 rounding, including subnormals.
f16_to_f32 :: proc "contextless" (value: u16) -> f32 {
	return f32(transmute(f16)value)
}

f32_to_f16 :: proc "contextless" (value: f32) -> u16 {
	return transmute(u16)f16(value)
}

// BF16 values are the high 16 bits of an IEEE-754 binary32 value.
bf16_to_f32 :: proc "contextless" (value: u16) -> f32 {
	return transmute(f32)(u32(value) << 16)
}

f32_to_bf16 :: proc "contextless" (value: f32) -> u16 {
	return u16(transmute(u32)value >> 16)
}
