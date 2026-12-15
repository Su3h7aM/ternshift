package cpu

import "core:testing"
import "../quant"

// The 8-lane IQ kernel shares one unpack across eight activation rows. Every
// lane must match the single-row kernel for each IQ format.

@(private = "file")
iq_multi_check :: proc(
	t: ^testing.T,
	$W: typeid,
	single, scalar: proc(weights: []W, acts: []quant.Block_Q8_K) -> f32,
) {
	when AVX2_KERNELS {
		NB :: 3
		weights: [4][NB]W
		activations: [8][NB]quant.Block_Q8_K
		weight_ptrs: [4][^]W
		act_ptrs: [8][^]quant.Block_Q8_K
		for &row, r in weights {
			weight_ptrs[r] = &row[0]
			bytes := ([^]u8)(&row[0])[:size_of(row)]
			for &b, i in bytes {
				b = u8((i*131 + r*977 + i/7*29) % 256)
			}
			for &block, bi in row {
				block.d = quant.f32_to_f16(f32(r+bi+1)*0.0137)
			}
		}
		for &row, lane in activations {
			act_ptrs[lane] = &row[0]
			for &block, bi in row {
				block.d = f32(lane+bi+1)*0.00317
				for &value, index in block.qs {
					value = i8((index*37+lane*11+bi)%256-128)
				}
			}
		}
		out: [4][8]f32
		dot_iq_multi_avx2(weight_ptrs, NB, act_ptrs, &out[0][0])
		for start := 0; start < 8; start += 2 {
			pair: [4][2]f32
			dot_iq_multi_avx2(weight_ptrs, NB, [2][^]quant.Block_Q8_K{act_ptrs[start], act_ptrs[start+1]}, &pair[0][0])
			for row in 0..<4 {
				for offset in 0..<2 {
					lane := start+offset
					got := single(weights[row][:], activations[lane][:])
					want := scalar(weights[row][:], activations[lane][:])
					testing.expectf(t, abs(got-want) <= 1e-4 + 1e-6*abs(want), "%v got %v, want %v", typeid_of(W), got, want)
					testing.expect_value(t, transmute(u32)pair[row][offset], transmute(u32)got)
					testing.expect_value(t, out[row][lane], got)
				}
			}
		}
		// Narrow tiles must be unchanged.
		narrow: [32]f32
		dot_iq_multi_avx2(weight_ptrs, NB, [4][^]quant.Block_Q8_K{act_ptrs[0], act_ptrs[1], act_ptrs[2], act_ptrs[3]}, &narrow[0])
		for r in 0..<4 {
			for lane in 0..<4 {
				testing.expect_value(t, narrow[r*4+lane], out[r][lane])
			}
		}
	}
}

@(test)
iq_multi_eight_lanes_match_single :: proc(t: ^testing.T) {
	when AVX2_KERNELS {
		iq_multi_check(t, quant.Block_IQ2_XXS, dot_iq2_xs_q8_k_avx2, dot_iq2_xxs_q8_k)
		iq_multi_check(t, quant.Block_IQ2_XS, dot_iq2_xs_q8_k_avx2, dot_iq2_xs_q8_k)
		iq_multi_check(t, quant.Block_IQ2_S, dot_iq2_s_q8_k_avx2, dot_iq2_s_q8_k)
		iq_multi_check(t, quant.Block_IQ3_XXS, dot_iq3_xxs_q8_k_avx2, dot_iq3_xxs_q8_k)
		iq_multi_check(t, quant.Block_IQ3_S, dot_iq3_s_q8_k_avx2, dot_iq3_s_q8_k)
	}
}
