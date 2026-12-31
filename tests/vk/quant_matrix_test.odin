package vk

import "core:fmt"
import "core:math"
import "core:slice"
import "core:strings"
import "core:testing"
import "../cpu"
import "../quant"
import "../tensor"

@(private)
matrix_test_weights :: proc(dtype: tensor.DType, weights: []u8) {
	state := u32(0x713ba049)
	stride := tensor.dtype_block_bytes(dtype)
	for offset := 0; offset < len(weights); offset += stride {
		block := weights[offset:offset+stride]
		for &value in block {
			value = u8(lfm3_rand_u32(&state) >> 24)
		}
		scale := f32(1 + block[0]%7) / 1024
		sample := f32(i8(block[0])) / 128
		#partial switch dtype {
		case .F32:
			slice.reinterpret([]f32, block)[0] = sample
		case .F16:
			slice.reinterpret([]u16, block)[0] = quant.f32_to_f16(sample)
		case .BF16:
			slice.reinterpret([]u16, block)[0] = quant.f32_to_bf16(sample)
		case .F8_E4M3:
			block[0] = (block[0] & 0x87) | ((3 + (block[0] >> 3)%5) << 3)
		case .MXFP4:
			block[0] = 121 + block[0]%6
		case .NVFP4:
			for &value in block[:4] {
				value = 24 + value%32
			}
		case .Q8_K:
			slice.reinterpret([]f32, block[:4])[0] = scale
		case .IQ1_M:
			bits := quant.f32_to_f16(scale)
			for part in 0..<4 {
				index := 49 + 2*part
				block[index] = (block[index] & 15) | u8(bits >> u32(4*part)) << 4
			}
		case .Q2_K:
			slice.reinterpret([]u16, block[stride-4:])[0] = quant.f32_to_f16(scale)
			slice.reinterpret([]u16, block[stride-2:])[0] = quant.f32_to_f16(scale*2)
		case .Q3_K, .Q6_K, .TQ1_0, .TQ2_0, .PTQ1_0:
			slice.reinterpret([]u16, block[stride-2:])[0] = quant.f32_to_f16(scale)
		case .PTQ1_S:
			slice.reinterpret([]u16, block[26:28])[0] = quant.f32_to_f16(scale)
		case .Q4_1, .Q5_1, .Q4_K, .Q5_K:
			header := slice.reinterpret([]u16, block[:4])
			header[0] = quant.f32_to_f16(scale)
			header[1] = quant.f32_to_f16(scale*2)
		case .Q8_0, .Q8_1, .Q4_0, .Q5_0, .Q1_0, .Q2_0,
		     .IQ4_XS, .IQ4_NL, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S, .IQ1_S:
			slice.reinterpret([]u16, block[:2])[0] = quant.f32_to_f16(scale)
		case .I32, .U32:
			panic("integer indices are not matrix weights")
		}
	}
}

@(private)
matrix_test_dispatch :: proc(
	t: ^testing.T, ctx: ^Compute_Context, shader: string,
	weights, input: ^Buffer, params: rawptr, size, groups: u32, expected: []f32,
	gate: ^Buffer = nil, groups_y: u32 = 1, splits: u32 = 1,
) {
	bindings := [4]^Buffer{gate, weights, input, nil}
	first := gate == nil ? 1 : 0
	pipeline, ready := qwen4_pipeline_create(t, ctx, shader, len(bindings)-first, size)
	if !ready {
		return
	}
	defer qwen4_pipeline_destroy(ctx, &pipeline)
	output, allocated := qwen4_buffer_create(t, ctx, u64(splits)*u64(len(expected)*size_of(f32)), .Device_Local)
	if !allocated {
		return
	}
	defer destroy_buffer(ctx, &output)
	bindings[3] = &output
	if !qwen4_dispatch_single(t, ctx, &pipeline, bindings[first:], params, size, groups, groups_y, splits) {
		return
	}
	if splits > 1 {
		merge, merge_ready := qwen4_pipeline_create(t, ctx, "gemm_merge.spv", 3, size)
		if !merge_ready {
			return
		}
		defer qwen4_pipeline_destroy(ctx, &merge)
		merge_params := (^Gemm_Params)(params)^
		merge_params.row_id_base = splits
		if !qwen4_dispatch_single(t, ctx, &merge, bindings[1:], &merge_params, size, u32(len(expected)+GEMM_MERGE_VALUES-1)/GEMM_MERGE_VALUES) {
			return
		}
	}
	got, downloaded := qwen4_download_f32(t, ctx, &output, len(expected))
	if !downloaded {
		return
	}
	defer delete(got)
	for want, index in expected {
		if math.is_inf(want) || !(math.abs(got[index]-want) <= 1e-5 * max(1, math.abs(want))) {
			testing.expectf(t, false, "%s output[%d] = %v, CPU expected %v", shader, index, got[index], want)
			return
		}
	}
}

@(test)
quant_matrix_shaders_match_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)

	// More rows than one GEMM row tile: a full tile and a tile with few rows.
	rows :: 135
	cols :: 512
	tokens :: 3
	indices := [tokens]u32{rows-1, 0, 3}
	ids, ids_ok := qwen4_upload_raw(t, &ctx, slice.to_bytes(indices[:]))
	if !ids_ok {
		return
	}
	defer destroy_buffer(&ctx, &ids)
	activations: [tokens*cols]f32
	state := u32(0x598bd312)
	for &value in activations {
		value = f32(i32(lfm3_rand_u32(&state) >> 28)-8) / 32
	}
	input, input_ok := qwen4_upload_f32(t, &ctx, activations[:])
	if !input_ok {
		return
	}
	defer destroy_buffer(&ctx, &input)

	for dtype in tensor.DType {
		if dtype == .I32 || dtype == .U32 || dtype == .FQ2P5 || dtype == .FQ3 {
			continue
		}
		name := strings.to_lower(tensor.dtype_name(dtype))
		defer delete(name)
		weights := make([]u8, tensor.dtype_byte_size(dtype, rows*cols))
		defer delete(weights)
		matrix_test_weights(dtype, weights)
		// GPU Q8_0 kernels read the 36-byte block layout; CPU expectations
		// below decode the raw 34-byte weights, so this also proves the
		// repack is exact.
		upload_weights := weights
		if dtype == .Q8_0 {
			repacked, repacked_ok := quant.repack_q8_0_for_gpu(weights)
			testing.expect(t, repacked_ok, "Q8_0 matrix weights must repack")
			defer delete(repacked)
			upload_weights = repacked
		}
		weight_buffer, uploaded := qwen4_upload_raw(t, &ctx, upload_weights, GEMV_WEIGHT_TAIL_BYTES)
		if !uploaded {
			return
		}
		defer destroy_buffer(&ctx, &weight_buffer)

		decoded := make([]f32, rows*cols)
		defer delete(decoded)
		gathered: [tokens*cols]f32
		products := make([]f32, tokens*rows)
		defer delete(products)
		for row in 0..<rows {
			cpu.embed_row(weights, dtype, row, cols, decoded[row*cols:][:cols])
		}
		for id, token in indices {
			copy(gathered[token*cols:][:cols], decoded[int(id)*cols:][:cols])
			for row in 0..<rows {
				sum: f64
				for col in 0..<cols {
					sum += f64(decoded[row*cols+col]) * f64(activations[token*cols+col])
				}
				products[token*rows+row] = f32(sum)
			}
		}

		gather := Lfm3_Embed_Params{tokens, cols}
		groups := u32(tokens*cols / max(32, tensor.dtype_block_elements(dtype)))
		matrix_test_dispatch(t, &ctx, fmt.tprintf("gather_%s.spv", name), &weight_buffer, &ids,
			&gather, size_of(gather), groups, gathered[:])
		gemv := Gemv_Params{n = rows, k = cols, lanes_per_row_log2 = dtype == .F32 ? 0 : 6}
		matrix_test_dispatch(t, &ctx, fmt.tprintf("gemv_%s.spv", name), &weight_buffer, &input,
			&gemv, size_of(gemv), (rows+3)/4, products[:rows])
		#partial switch dtype {
		case .Q4_0, .Q4_1, .Q5_0, .Q5_1, .Q2_0, .Q2_K, .Q3_K, .IQ4_NL, .F16:
			gemv.reserved[0] = tokens
			matrix_test_dispatch(t, &ctx, fmt.tprintf("gemv_%s_m%d.spv", name, tokens), &weight_buffer, &input,
				&gemv, size_of(gemv), (rows+3)/4, products[:])
			matrix_test_dispatch(t, &ctx, fmt.tprintf("gemv_m_%s.spv", name), &weight_buffer, &input,
				&gemv, size_of(gemv), (rows+3)/4, products[:])
			if dtype == .Q2_0 {
				// LDS-staged activations: 16 rows per workgroup, K a multiple of 256.
				matrix_test_dispatch(t, &ctx, fmt.tprintf("gemv_%s_lds_m%d.spv", name, tokens), &weight_buffer, &input,
					&gemv, size_of(gemv), (rows+15)/16, products[:])
			}
		}
		gemm := Gemm_Params{rows = rows, cols = cols, tokens = tokens}
		matrix_test_dispatch(t, &ctx, fmt.tprintf("gemm_%s.spv", name), &weight_buffer, &input,
			&gemm, size_of(gemm), (rows+127)/128, products[:])
		#partial switch dtype {
		case .Q4_0, .Q4_1, .Q5_0, .Q5_1, .Q2_0, .Q2_K, .Q3_K, .IQ4_NL, .F16, .Q8_1, .Q4_K, .Q5_K:
			row_bytes := len(weights) / rows
			reversed := make([]u8, len(weights))
			defer delete(reversed)
			for row in 0..<rows {
				copy(reversed[row*row_bytes:][:row_bytes], weights[(rows-1-row)*row_bytes:][:row_bytes])
			}
			gate, gate_ok := qwen4_upload_raw(t, &ctx, reversed, GEMV_WEIGHT_TAIL_BYTES)
			if !gate_ok {
				return
			}
			defer destroy_buffer(&ctx, &gate)
			fused := make([]f32, tokens*rows)
			defer delete(fused)
			for value, index in products {
				gate_value := products[index/rows*rows + rows-1-index%rows]
				fused[index] = gate_value / (1 + math.exp(-gate_value)) * value
			}
			for width in ([2]int{8, 16}) {
				matrix_test_dispatch(t, &ctx, fmt.tprintf("gemm%d_%s.spv", width, name),
					&weight_buffer, &input, &gemm, size_of(gemm), (rows+63)/64, products[:])
				matrix_test_dispatch(t, &ctx, fmt.tprintf("gemm%d_gate_up_%s.spv", width, name),
					&weight_buffer, &input, &gemm, size_of(gemm), (rows+31)/32, fused[:], &gate)
			}
		}
	}
}

// A dense GEMM with several token tiles, whole and with its columns split
// between workgroups. The last row tile has only a few live rows.
@(test)
gemm_column_splits_match_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)
	rows, cols, tokens :: 132, 1792, 137
	activations := make([]f32, tokens*cols)
	defer delete(activations)
	state := u32(0x2f6e2b1)
	for &value in activations {
		value = f32(i32(lfm3_rand_u32(&state) >> 28)-8) / 32
	}
	input, input_ok := qwen4_upload_f32(t, &ctx, activations)
	if !input_ok {
		return
	}
	defer destroy_buffer(&ctx, &input)
	decoded := make([]f32, rows*cols)
	defer delete(decoded)
	expected := make([]f32, tokens*rows)
	defer delete(expected)
	Case :: struct {
		dtype:  tensor.DType,
		shader: string,
	}
	for entry in ([]Case{{.Q8_0, "gemm_q8_0.spv"}, {.Q4_K, "gemm_q4_k_reuse_header.spv"}}) {
		weights := make([]u8, tensor.dtype_byte_size(entry.dtype, rows*cols))
		defer delete(weights)
		matrix_test_weights(entry.dtype, weights)
		for row in 0..<rows {
			cpu.embed_row(weights, entry.dtype, row, cols, decoded[row*cols:][:cols])
			for token in 0..<tokens {
				sum: f64
				for value, col in decoded[row*cols:][:cols] {
					sum += f64(value) * f64(activations[token*cols+col])
				}
				expected[token*rows+row] = f32(sum)
			}
		}
		upload := weights
		if entry.dtype == .Q8_0 {
			upload, _ = quant.repack_q8_0_for_gpu(weights)
		}
		defer if entry.dtype == .Q8_0 { delete(upload) }
		weight_buffer, uploaded := qwen4_upload_raw(t, &ctx, upload, GEMV_WEIGHT_TAIL_BYTES)
		if !uploaded {
			return
		}
		defer destroy_buffer(&ctx, &weight_buffer)
		params := Gemm_Params{rows = rows, cols = cols, tokens = tokens}
		for splits in ([]u32{1, 3}) {
			matrix_test_dispatch(t, &ctx, entry.shader, &weight_buffer, &input, &params, size_of(params),
				(rows+127)/128, expected, groups_y = (tokens+63)/64, splits = splits)
		}
	}
}
