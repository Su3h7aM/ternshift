package cpu

import "core:math"
import "core:mem"
import "core:testing"
import "../tensor"

// Deterministic pseudo-random floats in [-1, 1) so the suite is reproducible
// without depending on core:math/rand state.
@(private)
test_rand :: proc(state: ^u32) -> f32 {
	state^ = state^*1664525 + 1013904223
	return f32(state^ >> 8)*(2.0/f32(1 << 24)) - 1.0
}

@(private)
fill_random :: proc(data: []f32, seed: u32) {
	state := seed
	for &value in data {
		value = test_rand(&state)
	}
}

@(private)
expect_close :: proc(t: ^testing.T, got, want: []f32, tol: f32, label: string) {
	if len(got) < len(want) {
		testing.expectf(t, false, "%s: got %d elements, want %d", label, len(got), len(want))
		return
	}
	for i in 0..<len(want) {
		diff := math.abs(got[i]-want[i])
		limit := tol*(1.0 + math.abs(want[i]))
		if diff > limit {
			testing.expectf(
				t,
				false,
				"%s: index %d got %v want %v (diff %v > %v)",
				label,
				i,
				got[i],
				want[i],
				diff,
				limit,
			)
			return
		}
	}
}

@(private)
expect_exact :: proc(t: ^testing.T, got, want: []f32, label: string) {
	if len(got) < len(want) {
		testing.expectf(t, false, "%s: got %d elements, want %d", label, len(got), len(want))
		return
	}
	for i in 0..<len(want) {
		if got[i] != want[i] {
			testing.expectf(
				t,
				false,
				"%s: index %d got %v want %v",
				label,
				i,
				got[i],
				want[i],
			)
			return
		}
	}
}

// Packs a slice of POD blocks/elements into a byte payload, mirroring how a
// loader hands GGUF tensor bytes to the kernels.
@(private)
pack_bytes :: proc(values: []$T) -> []u8 {
	bytes := make([]u8, len(values)*size_of(T))
	for i in 0..<len(values) {
		mem.copy(rawptr(&bytes[i*size_of(T)]), rawptr(&values[i]), size_of(T))
	}
	return bytes
}

// Weight dtypes the backend must cover.
@(private)
TEST_DTYPES := []tensor.DType {
	.F32,
	.F16,
	.BF16,
	.Q8_0,
	.Q4_0,
	.Q4_1,
	.Q5_0,
	.Q5_1,
	.Q4_K,
	.Q5_K,
	.Q6_K,
	.IQ4_XS,
	.IQ4_NL,
	.IQ2_XXS,
	.IQ2_XS,
	.IQ2_S,
	.IQ3_XXS,
	.IQ3_S,
	.IQ1_S,
	.IQ1_M,
}
