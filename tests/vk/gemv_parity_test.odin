package vk

import "core:testing"
import "../quant"
import "vendor:vulkan"

GEMV_WORKGROUP_INVOCATIONS :: 64
GEMV_UNIT_Q6_K :: 32

// Rows each lane folds into its activation registers, matching ROWS_PER_LANE in
// the shaders. Activation traffic, not weight traffic, limits GEMV, so this is
// the main lever.
GEMV_ROWS_PER_LANE :: 4

// Trailing bytes a shader may speculatively read past the last weight byte when
// it folds an odd-width block header into a 32-bit word.
GEMV_WEIGHT_TAIL_BYTES :: 16

Gemv_Params :: struct {
	n:                  u32,
	k:                  u32,
	output_offset:      u32,
	lanes_per_row_log2: u32,
	reserved:           [2]u32,
}

// How a dispatch splits rows across one Wave64 workgroup. A workgroup always
// covers whole rows: `lanes_per_row` lanes share one row (each lane owns one
// unit and strides over the row when it does not fit in one pass), so a
// workgroup covers `rows_per_group` rows. Powers of two only, so the shader can
// address lanes with shifts.
Gemv_Plan :: struct {
	lanes_per_row_log2: u32,
	lanes_per_row:      int,
	rows_per_group:     int,
	groups:             int,
}

create_gemv_pipeline :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	shader_name: string,
) -> (pipeline: Compute_Pipeline, descriptor_set: vulkan.DescriptorSet) {
	shader, shader_err := load_shader(shader_name, ctx = ctx)
	testing.expectf(t, shader_err == .None, "%s: %s", shader_name, vk_error_string(shader_err))
	if shader_err != .None {
		return {}, {}
	}
	defer destroy_shader(&shader)

	created_pipeline, pipeline_err := create_compute_pipeline(ctx, shader, 3, size_of(Gemv_Params))
	testing.expectf(t, pipeline_err == .None, "%s pipeline: %s", shader_name, vk_error_string(pipeline_err))
	if pipeline_err != .None {
		return {}, {}
	}

	set, set_err := allocate_descriptor_set(ctx, &created_pipeline)
	testing.expectf(t, set_err == .None, "%s descriptor set: %s", shader_name, vk_error_string(set_err))
	if set_err != .None {
		destroy_compute_pipeline(ctx, &created_pipeline)
		return {}, {}
	}
	return created_pipeline, set
}

// Picks how many lanes of a Wave64 workgroup share one row: the most lanes that
// still keep the idle-lane fraction at or below 1/8, which maximises the length
// of each contiguous run of weight bytes a wave reads.
gemv_plan :: proc(n, k, unit, rows_per_lane: int) -> (plan: Gemv_Plan) {
	units_per_row := k / unit
	ensure(units_per_row > 0, "GEMV unit must divide k")
	log2_lanes := 6
	for ; log2_lanes >= 0; log2_lanes -= 1 {
		lanes_per_row := 1 << uint(log2_lanes)
		units_per_lane := (units_per_row + lanes_per_row - 1) / lanes_per_row
		used := units_per_lane*lanes_per_row
		if (used - units_per_row) * 8 <= used {
			break
		}
	}
	lanes_per_row := 1 << uint(log2_lanes)
	plan = Gemv_Plan {
		lanes_per_row_log2 = u32(log2_lanes),
		lanes_per_row      = lanes_per_row,
	}
	plan.rows_per_group = GEMV_WORKGROUP_INVOCATIONS / plan.lanes_per_row * rows_per_lane
	plan.groups = (n + plan.rows_per_group - 1) / plan.rows_per_group
	return
}

gemv_params :: proc(n, k, unit, rows_per_lane, output_offset: int) -> (params: Gemv_Params, groups: u32) {
	plan := gemv_plan(n, k, unit, rows_per_lane)
	ensure(plan.groups > 0, "GEMV plan must dispatch at least one workgroup")
	params = Gemv_Params {
		n                  = u32(n),
		k                  = u32(k),
		output_offset      = u32(output_offset),
		lanes_per_row_log2 = plan.lanes_per_row_log2,
	}
	return params, u32(plan.groups)
}

gemv_dispatch :: proc(
	command: ^Command,
	ctx: ^Compute_Context,
	pipeline: ^Compute_Pipeline,
	n, k, unit, rows_per_lane, output_offset: int,
) {
	params, groups := gemv_params(n, k, unit, rows_per_lane, output_offset)
	cmd_push_constants(command, pipeline, &params, size_of(params))
	cmd_dispatch(command, groups)
}

make_gemv_activations :: proc(k, seed: int) -> []f32 {
	x := make([]f32, k)
	for &value, i in x {
		value = 0.25 + f32((i * 37 + seed) % 127) / 254.0
	}
	return x
}

gemv_pack_k4_scales :: proc(scales, mins: [8]u8) -> [quant.K_SCALE_SIZE]u8 {
	packed: [quant.K_SCALE_SIZE]u8
	for i in 0..<4 {
		packed[i] = (scales[i] & 0x3f) | ((scales[i+4] >> 4) << 6)
		packed[i+4] = (mins[i] & 0x3f) | ((mins[i+4] >> 4) << 6)
		packed[i+8] = (scales[i+4] & 0x0f) | ((mins[i+4] & 0x0f) << 4)
	}
	return packed
}

fill_gemv_q4 :: proc(weights: []quant.Block_Q4_K) {
	for &block, block_index in weights {
		block.d = quant.f32_to_f16(0.0009765625 + f32(block_index % 3) * 0.0000625)
		block.dmin = quant.f32_to_f16(0.000244140625)
		scales: [8]u8
		mins: [8]u8
		for i in 0..<8 {
			scales[i] = u8(1 + (i*3+block_index)%32)
			mins[i] = u8(1 + (i*5+block_index)%16)
		}
		block.scales = gemv_pack_k4_scales(scales, mins)
		for &value, i in block.qs {
			value = u8((i*29+block_index*11)&0xff)
		}
	}
}

fill_gemv_q5 :: proc(weights: []quant.Block_Q5_K) {
	for &block, block_index in weights {
		block.d = quant.f32_to_f16(0.000732421875 + f32(block_index % 5) * 0.00006103515625)
		block.dmin = quant.f32_to_f16(0.000244140625)
		scales: [8]u8
		mins: [8]u8
		for i in 0..<8 {
			scales[i] = u8(1 + (i*7+block_index)%32)
			mins[i] = u8(1 + (i*3+block_index)%16)
		}
		block.scales = gemv_pack_k4_scales(scales, mins)
		for &value, i in block.qh {
			value = u8((i*17+block_index*37)&0xff)
		}
		for &value, i in block.qs {
			value = u8((i*19+block_index*13)&0xff)
		}
	}
}

fill_gemv_q6 :: proc(weights: []quant.Block_Q6_K) {
	for &block, block_index in weights {
		block.d = quant.f32_to_f16(0.01171875 + f32(block_index % 5) * 0.0009765625)
		for &value, i in block.ql {
			value = u8((i*23+block_index*11)&0xff)
		}
		for &value, i in block.qh {
			value = u8((i*31+block_index*17)&0xff)
		}
		for &value, i in block.scales {
			value = i8((i*7+block_index*3)%17-8)
		}
	}
}

reference_gemv_q4 :: proc(weights: []quant.Block_Q4_K, x: []f32, n, k: int, expected: []f32) {
	blocks_per_row := k / quant.QK_K
	for row in 0..<n {
		sum: f32
		for block_index in 0..<blocks_per_row {
			values := quant.dequantize_q4_k(weights[row*blocks_per_row+block_index])
			for i in 0..<quant.QK_K {
				sum += values[i] * x[block_index*quant.QK_K+i]
			}
		}
		expected[row] = sum
	}
}

reference_gemv_q5 :: proc(weights: []quant.Block_Q5_K, x: []f32, n, k: int, expected: []f32) {
	blocks_per_row := k / quant.QK_K
	for row in 0..<n {
		sum: f32
		for block_index in 0..<blocks_per_row {
			values := quant.dequantize_q5_k(weights[row*blocks_per_row+block_index])
			for i in 0..<quant.QK_K {
				sum += values[i] * x[block_index*quant.QK_K+i]
			}
		}
		expected[row] = sum
	}
}
