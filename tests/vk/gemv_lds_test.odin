package vk

import "core:fmt"
import "core:math"
import "core:strings"
import "core:testing"
import "../cpu"
import "../quant"
import "../tensor"

// gemv_lds_test_weights fills `rows x cols` weights of `dtype`, skipping the
// first `skip` rows of the generated pattern, and returns the bytes to upload
// (Q8_0 repacked to the GPU block layout) with the decoded row-major values.
// The caller deletes both.
@(private)
gemv_lds_test_weights :: proc(t: ^testing.T, dtype: tensor.DType, rows, cols, skip: int) -> (upload: []u8, decoded: []f32) {
	all := make([]u8, tensor.dtype_byte_size(dtype, (rows+skip)*cols))
	defer delete(all)
	matrix_test_weights(dtype, all)
	weights := all[tensor.dtype_byte_size(dtype, skip*cols):]
	decoded = make([]f32, rows*cols)
	for row in 0 ..< rows {
		cpu.embed_row(weights, dtype, row, cols, decoded[row*cols:][:cols])
	}
	if dtype == .Q8_0 {
		repacked, ok := quant.repack_q8_0_for_gpu(weights)
		testing.expect(t, ok, "Q8_0 weights must repack")
		return repacked, decoded
	}
	upload = make([]u8, len(weights))
	copy(upload, weights)
	return upload, decoded
}

// The LDS-staged GEMV-M kernels (16 rows per workgroup, K in 256-value
// blocks) and the 4-row ones match the CPU decode for every format and width, including a
// partial last workgroup and more than one K block.
@(test)
gemv_lds_matches_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping GEMV-M LDS correctness: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	ROWS :: 19
	COLS :: 512
	MAX_TOKENS :: 5
	activations: [MAX_TOKENS*COLS]f32
	state := u32(0x2c9b7e41)
	for &value in activations {
		value = f32(i32(lfm3_rand_u32(&state) >> 28)-8) / 32
	}
	input, input_ok := qwen4_upload_f32(t, &ctx, activations[:])
	if !input_ok {
		return
	}
	defer destroy_buffer(&ctx, &input)

	for dtype in ([6]tensor.DType{.Q4_K, .Q5_K, .Q6_K, .Q8_0, .IQ4_XS, .IQ3_XXS}) {
		upload, decoded := gemv_lds_test_weights(t, dtype, ROWS, COLS, 0)
		defer delete(upload)
		defer delete(decoded)
		weights, uploaded := qwen4_upload_raw(t, &ctx, upload, GEMV_WEIGHT_TAIL_BYTES)
		if !uploaded {
			return
		}
		defer destroy_buffer(&ctx, &weights)
		products: [MAX_TOKENS*ROWS]f32
		for token in 0 ..< MAX_TOKENS {
			for row in 0 ..< ROWS {
				sum: f64
				for col in 0 ..< COLS {
					sum += f64(decoded[row*COLS+col]) * f64(activations[token*COLS+col])
				}
				products[token*ROWS+row] = f32(sum)
			}
		}
		name := strings.to_lower(tensor.dtype_name(dtype))
		defer delete(name)
		for tokens in 2 ..= MAX_TOKENS {
			params := Gemv_Params{n = ROWS, k = COLS, lanes_per_row_log2 = 4, reserved = {u32(tokens), 0}}
			for layout in ([2]string{"_lds", ""}) {
				matrix_test_dispatch(t, &ctx, fmt.tprintf("gemv_%s%s_m%d.spv", name, layout, tokens), &weights, &input,
					&params, size_of(params), (ROWS+15)/16, products[:tokens*ROWS])
			}
		}
	}

	gate_bytes, gate := gemv_lds_test_weights(t, .Q4_K, ROWS, COLS, 0)
	defer delete(gate_bytes)
	defer delete(gate)
	up_bytes, up := gemv_lds_test_weights(t, .Q4_K, ROWS, COLS, 3)
	defer delete(up_bytes)
	defer delete(up)
	gate_buffer, gate_ok := qwen4_upload_raw(t, &ctx, gate_bytes, GEMV_WEIGHT_TAIL_BYTES)
	if !gate_ok {
		return
	}
	defer destroy_buffer(&ctx, &gate_buffer)
	up_buffer, up_ok := qwen4_upload_raw(t, &ctx, up_bytes, GEMV_WEIGHT_TAIL_BYTES)
	if !up_ok {
		return
	}
	defer destroy_buffer(&ctx, &up_buffer)
	fused: [MAX_TOKENS*ROWS]f32
	for token in 0 ..< MAX_TOKENS {
		for row in 0 ..< ROWS {
			g, u: f64
			for col in 0 ..< COLS {
				x := f64(activations[token*COLS+col])
				g += f64(gate[row*COLS+col]) * x
				u += f64(up[row*COLS+col]) * x
			}
			fused[token*ROWS+row] = f32(g / (1 + math.exp(-g)) * u)
		}
	}
	for tokens in 2 ..= MAX_TOKENS {
		shader := fmt.tprintf("gemv_gate_up_q4_k_lds_m%d.spv", tokens)
		pipeline, ready := qwen4_pipeline_create(t, &ctx, shader, 4, size_of(Gemv_Params))
		if !ready {
			return
		}
		defer qwen4_pipeline_destroy(&ctx, &pipeline)
		output, allocated := qwen4_buffer_create(t, &ctx, u64(tokens*ROWS*size_of(f32)), .Device_Local)
		if !allocated {
			return
		}
		defer destroy_buffer(&ctx, &output)
		params := Gemv_Params{n = ROWS, k = COLS, reserved = {u32(tokens), 0}}
		if !qwen4_dispatch_single(t, &ctx, &pipeline, {&gate_buffer, &input, &output, &up_buffer}, &params, size_of(params), (ROWS+7)/8) {
			return
		}
		got, downloaded := qwen4_download_f32(t, &ctx, &output, tokens*ROWS)
		if !downloaded {
			return
		}
		defer delete(got)
		for want, index in fused[:tokens*ROWS] {
			if !(math.abs(got[index]-want) <= 1e-5 * max(1, math.abs(want))) {
				testing.expectf(t, false, "%s output[%d] = %v, CPU expected %v", shader, index, got[index], want)
				break
			}
		}
	}
}
