package ir

import "core:math/bits"

@(private)
Float_Format :: struct {fraction, exponent: int, bias: int}
@(private)
BINARY16 :: Float_Format{10, 5, 15}
@(private)
BINARY32 :: Float_Format{23, 8, 127}
@(private)
BINARY64 :: Float_Format{52, 11, 1023}

@(private)
Float_Parts :: struct {sign: bool, power: int, significand: u128, class: Float_Class}
@(private)
Float_Class :: enum {Finite, Infinity, NaN}

Float_Op :: enum {Add, Sub, Mul, Div, Rem, Sqrt, Fma, Neg, Abs, Trunc, Floor, Ceil, Round, Round_Even}
Float_Order :: enum {Less, Equal, Greater, Unordered}

// Floating-point inputs and results use raw IEEE encodings. Arithmetic uses
// round-to-nearest, ties-to-even and preserves the first NaN's sign and payload.
float_eval :: proc(op: Float_Op, width: Scalar, left: u64, right: u64 = 0, addend: u64 = 0) -> (u64, bool) {
	if op < min(Float_Op) || op > max(Float_Op) { return 0, false }
	format, ok := binary_format(width)
	if !ok { return 0, false }
	return float_eval_bits(op, format, left, right, addend), true
}

// Compares IEEE encodings with signed zeros equal and NaNs unordered.
float_compare :: proc(width: Scalar, left, right: u64) -> (Float_Order, bool) {
	format, ok := binary_format(width)
	if !ok { return .Unordered, false }
	first, second := unpack_float(format, left), unpack_float(format, right)
	if first.class == .NaN || second.class == .NaN { return .Unordered, true }
	sign := u64(1) << uint(format.fraction + format.exponent)
	left_mag, right_mag := left & (sign-1), right & (sign-1)
	if left_mag == 0 && right_mag == 0 { return .Equal, true }
	if first.sign == second.sign && left_mag == right_mag { return .Equal, true }
	less := first.sign if first.sign != second.sign else (left_mag < right_mag) != first.sign
	return (.Less if less else .Greater), true
}

@(private)
binary_format :: proc(width: Scalar) -> (Float_Format, bool) {
	#partial switch width {
	case .F16: return BINARY16, true
	case .F32: return BINARY32, true
	case .F64: return BINARY64, true
	}
	return {}, false
}

f16_to_f32_bits :: proc(value: u16) -> u32 {
	input := unpack_float(BINARY16, u64(value))
	if input.class == .NaN {
		return u32(infinity_bits(BINARY32, input.sign) | u64(input.significand) << 13)
	}
	if input.class == .Infinity { return u32(infinity_bits(BINARY32, input.sign)) }
	return u32(round_float(BINARY32, input))
}

f32_to_f16_bits :: proc(value: u32) -> u16 {
	input := unpack_float(BINARY32, u64(value))
	if input.class == .NaN {
		payload := u64(input.significand) >> 13
		if payload == 0 { payload = 0x200 }
		return u16(infinity_bits(BINARY16, input.sign) | payload)
	}
	if input.class == .Infinity { return u16(infinity_bits(BINARY16, input.sign)) }
	return u16(round_float(BINARY16, input))
}

f16_to_f32 :: proc(value: u16) -> f32 { return transmute(f32)f16_to_f32_bits(value) }
f32_to_f16 :: proc(value: f32) -> u16 { return f32_to_f16_bits(transmute(u32)value) }

pack_half2x16 :: proc(value: [2]f32) -> u32 {
	return u32(f32_to_f16(value[0])) | u32(f32_to_f16(value[1])) << 16
}

unpack_half2x16 :: proc(value: u32) -> [2]f32 {
	return {f16_to_f32(u16(value)), f16_to_f32(u16(value >> 16))}
}

@(private)
unpack_float :: proc(format: Float_Format, raw: u64) -> Float_Parts {
	max_exponent := (u64(1) << uint(format.exponent)) - 1
	exponent := (raw >> uint(format.fraction)) & max_exponent
	hidden := u64(1) << uint(format.fraction)
	fraction := raw & (hidden - 1)
	result := Float_Parts{
		sign = (raw >> uint(format.fraction + format.exponent)) & 1 != 0,
		power = 1 - format.bias - format.fraction,
		significand = u128(fraction),
	}
	if exponent == max_exponent {
		result.class = .Infinity if fraction == 0 else .NaN
	} else if exponent != 0 {
		result.power = int(exponent) - format.bias - format.fraction
		result.significand |= u128(hidden)
	}
	return result
}

@(private)
infinity_bits :: proc(format: Float_Format, sign: bool) -> u64 {
	exponent := (u64(1) << uint(format.exponent)) - 1
	return (u64(sign) << uint(format.fraction + format.exponent)) | (exponent << uint(format.fraction))
}

@(private)
nan_bits :: proc(format: Float_Format, value: Float_Parts) -> u64 {
	return infinity_bits(format, value.sign) | (u64(1) << uint(format.fraction - 1)) | u64(value.significand)
}

@(private)
top_bit :: proc(value: u128) -> int {
	high := u64(value >> 64)
	if high != 0 { return 127 - int(bits.leading_zeros(high)) }
	return 63 - int(bits.leading_zeros(u64(value)))
}

@(private)
round_float :: proc(format: Float_Format, value: Float_Parts) -> u64 {
	sign := u64(value.sign) << uint(format.fraction + format.exponent)
	if value.significand == 0 { return sign }
	leading := top_bit(value.significand)
	biased := leading + value.power + format.bias
	shift := leading - format.fraction + max(0, 1 - biased)
	sig := value.significand
	if shift >= 128 { return sign }
	if shift > 0 {
		half := u128(1) << uint(shift - 1)
		remainder := sig & ((half << 1) - 1)
		sig >>= uint(shift)
		if remainder > half || (remainder == half && sig & 1 != 0) { sig += 1 }
	} else {
		sig <<= uint(-shift)
	}
	hidden := u128(1) << uint(format.fraction)
	biased = max(1, biased)
	if sig >= hidden << 1 {
		sig >>= 1
		biased += 1
	}
	if biased >= (1 << uint(format.exponent)) - 1 { return infinity_bits(format, value.sign) }
	if sig < hidden { return sign | u64(sig) }
	return sign | u64(biased) << uint(format.fraction) | u64(sig - hidden)
}

@(private)
normalize_float :: proc(value: Float_Parts, position: int) -> Float_Parts {
	value := value
	shift := position - top_bit(value.significand)
	value.significand <<= uint(shift)
	value.power -= shift
	return value
}

@(private)
shift_sticky :: proc(value: u128, shift: int) -> u128 {
	if shift == 0 { return value }
	if shift >= 128 { return u128(value != 0) }
	return (value >> uint(shift)) | u128(value & ((u128(1) << uint(shift)) - 1) != 0)
}

@(private)
add_float :: proc(first, second: Float_Parts) -> Float_Parts {
	if first.significand == 0 && second.significand == 0 { return {sign = first.sign && second.sign} }
	if first.significand == 0 { return second }
	if second.significand == 0 { return first }
	left := normalize_float(first, 126)
	right := normalize_float(second, 126)
	if left.power < right.power || (left.power == right.power && left.significand < right.significand) {
		left, right = right, left
	}
	small := shift_sticky(right.significand, left.power - right.power)
	if left.sign == right.sign {
		left.significand += small
	} else {
		left.significand -= small
		if left.significand == 0 { left.sign = false }
	}
	return left
}

@(private)
sqrt_float :: proc(value: Float_Parts) -> Float_Parts {
	if value.significand == 0 { return value }
	position := top_bit(value.significand)
	shift := 124 - position
	if (value.power - shift) & 1 != 0 { shift += 1 }
	remainder := value.significand << uint(shift)
	root: u128
	digit := u128(1) << 124
	for digit != 0 {
		trial := root + digit
		root >>= 1
		if remainder >= trial {
			remainder -= trial
			root += digit
		}
		digit >>= 2
	}
	return {significand = (root << 1) | u128(remainder != 0), power = (value.power - shift) / 2 - 1}
}

@(private)
remainder_float :: proc(left, right: Float_Parts, width: int) -> Float_Parts {
	if left.significand == 0 || right.class == .Infinity { return left }
	first := normalize_float(left, width)
	second := normalize_float(right, width)
	distance := first.power - second.power
	if distance < 0 { return left }
	remainder := first.significand % second.significand
	for distance > 0 && remainder != 0 {
		shift := min(distance, 64)
		remainder = (remainder << uint(shift)) % second.significand
		distance -= shift
	}
	return {sign = first.sign, power = second.power, significand = remainder}
}

@(private)
round_to_integer :: proc(op: Float_Op, format: Float_Format, raw: u64, value: Float_Parts) -> u64 {
	if value.class != .Finite || value.significand == 0 || value.power >= 0 { return raw }
	shift := -value.power
	whole := value.significand >> uint(shift)
	remainder := value.significand - (whole << uint(shift))
	if remainder == 0 { return raw }
	#partial switch op {
	case .Floor: whole += u128(value.sign)
	case .Ceil: whole += u128(!value.sign)
	case .Round, .Round_Even:
		if shift <= format.fraction + 1 {
			half := u128(1) << uint(shift-1)
			if remainder > half || (remainder == half && (op == .Round || whole & 1 != 0)) { whole += 1 }
		}
	}
	return round_float(format, {sign = value.sign, significand = whole})
}

@(private)
float_eval_bits :: proc(op: Float_Op, format: Float_Format, input, right, addend: u64) -> u64 {
	sign := u64(1) << uint(format.fraction + format.exponent)
	left := input & (sign | (sign-1))
	first := unpack_float(format, left)
	#partial switch op {
	case .Neg: return left ~ sign
	case .Abs: return left & (sign-1)
	case .Trunc, .Floor, .Ceil, .Round, .Round_Even: return round_to_integer(op, format, left, first)
	}
	second := unpack_float(format, right)
	third := unpack_float(format, addend)
	invalid := nan_bits(format, {sign = true})
	if first.class == .NaN { return nan_bits(format, first) }
	if op == .Sqrt {
		if first.sign && (first.class == .Infinity || first.significand != 0) { return invalid }
		if first.class == .Infinity { return infinity_bits(format, false) }
		return round_float(format, sqrt_float(first))
	}
	if second.class == .NaN { return nan_bits(format, second) }
	first_inf := first.class == .Infinity
	second_inf := second.class == .Infinity
	first_zero := !first_inf && first.significand == 0
	second_zero := !second_inf && second.significand == 0
	product_sign := first.sign != second.sign
	switch op {
	case .Add, .Sub:
		second.sign = second.sign != (op == .Sub)
		if first_inf && second_inf && first.sign != second.sign { return invalid }
		if first_inf { return infinity_bits(format, first.sign) }
		if second_inf { return infinity_bits(format, second.sign) }
		return round_float(format, add_float(first, second))
	case .Mul, .Fma:
		if (first_inf && second_zero) || (second_inf && first_zero) { return invalid }
		if op == .Fma && third.class == .NaN { return nan_bits(format, third) }
		if first_inf || second_inf {
			if op == .Fma && third.class == .Infinity && third.sign != product_sign { return invalid }
			return infinity_bits(format, product_sign)
		}
		product := Float_Parts{sign = product_sign, power = first.power + second.power, significand = first.significand * second.significand}
		if op == .Fma {
			if third.class == .Infinity { return infinity_bits(format, third.sign) }
			product = add_float(product, third)
		}
		return round_float(format, product)
	case .Div:
		if (first_inf && second_inf) || (first_zero && second_zero) { return invalid }
		if first_inf || second_zero { return infinity_bits(format, product_sign) }
		if first_zero || second_inf { return round_float(format, {sign = product_sign}) }
		first = normalize_float(first, format.fraction)
		second = normalize_float(second, format.fraction)
		dividend := first.significand << 64
		quotient := (dividend / second.significand) | u128(dividend % second.significand != 0)
		return round_float(format, {sign = product_sign, significand = quotient, power = first.power - second.power - 64})
	case .Rem:
		if first_inf || second_zero { return invalid }
		return round_float(format, remainder_float(first, second, format.fraction))
	case .Sqrt, .Neg, .Abs, .Trunc, .Floor, .Ceil, .Round, .Round_Even:
		unreachable()
	}
	return invalid
}
