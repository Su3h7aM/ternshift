package cpu

import "core:fmt"
import "core:testing"
import "../quant"
import "../tensor"

@(private = "file")
check_low_bit_tiles :: proc(
	t: ^testing.T,
	dtype: tensor.DType,
	$decode: proc(block: $Weight) -> [$Width]f32,
) {
	ROWS :: 7
	TOKENS :: 11
	COLS :: 3*Width
	weights: [ROWS][3]Weight
	data := ([^]u8)(&weights[0][0])[:size_of(weights)]
	for &value, index in data {
		value = u8((index*131 + index/7*29 + index/13*71) % 256)
	}
	for &row, index in weights {
		for &block, part in row {
			block.d = quant.f32_to_f16(f32(index+part+1)*0.00137)
			when Weight == quant.Block_Q2_K {
				block.dmin = quant.f32_to_f16(f32(index+part+2)*0.00219)
			}
		}
	}
	input: [TOKENS*COLS]f32
	for &value, index in input {
		value = f32((index*37+index/11*73)%257-128)*0.0073
	}
	scratch: Scratch
	testing.expect_value(t, scratch_init(&scratch, COLS, TOKENS), nil)
	defer scratch_destroy(&scratch)
	max_error: f64
	for tokens in ([]int{1, 2, 3, 4, 7, 8, 11}) {
		for rows in ([]int{1, 4, 5, 6, 7}) {
			stride := size_of(weights[0])
			weight := Mat_Weight{data = data[:rows*stride], dtype = dtype, rows = rows, cols = COLS}
			output: [ROWS*TOKENS]f32
			testing.expect_value(t, mat_mul(output[:tokens*rows], weight, input[:tokens*COLS], tokens, &scratch), .None)
			for token in 0..<tokens {
				act := input[token*COLS:][:COLS]
				encoded := scratch.q8_k[token*3:][:3] if dtype != .Q2_0 else nil
				for row in 0..<rows {
					want: f64
					for block, part in weights[row] {
						values := decode(block)
						for value, lane in values {
							when Weight == quant.Block_Q2_0 {
								want += f64(value)*f64(act[part*Width+lane])
							} else {
								want += f64(value)*f64(encoded[part].d)*f64(encoded[part].qs[lane])
							}
						}
					}
					got := output[token*rows+row]
					single := row_dot(weight, stride, row, act, encoded, nil)
					testing.expect_value(t, got, single)
					delta := abs(f64(got)-want)
					max_error = max(max_error, delta)
					testing.expectf(t, delta < 2e-5 + 2e-6*abs(want), "%v got %v want %v", dtype, got, want)
				}
			}
		}
	}
	fmt.printf("%v AVX2=%v max absolute error %.9f\n", dtype, AVX2_KERNELS, max_error)
}

@(test)
low_bit_tiles_match_decoded :: proc(t: ^testing.T) {
	check_low_bit_tiles(t, .Q2_K, quant.dequantize_q2_k)
	check_low_bit_tiles(t, .Q3_K, quant.dequantize_q3_k)
	check_low_bit_tiles(t, .Q2_0, quant.dequantize_q2_0)
}
