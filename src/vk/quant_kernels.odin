package vk

import "core:fmt"
import "core:strings"
import "../tensor"

// Shared scalar-kernel naming and dispatch geometry for dense quantized weights.

// Workgroups of the dense prefill GEMM shader (`gemm_<format>.spv`).
GEMM_DENSE_ROWS_PER_WORKGROUP :: 128
GEMM_DENSE_TOKENS_PER_WORKGROUP :: 64

// quant_shader_name_into builds `<family>_<dtype><suffix>.spv` in `storage`.
quant_shader_name_into :: proc(storage: []u8, family: string, dtype: tensor.DType, suffix := "") -> string {
	format := strings.to_lower(tensor.dtype_name(dtype), context.temp_allocator)
	return fmt.bprintf(storage, "%s_%s%s.spv", family, format, suffix)
}

// quant_shader_name builds `<family>_<dtype><suffix>.spv` in the temp allocator.
quant_shader_name :: proc(family: string, dtype: tensor.DType, suffix := "") -> string {
	format := strings.to_lower(tensor.dtype_name(dtype), context.temp_allocator)
	return fmt.tprintf("%s_%s%s.spv", family, format, suffix)
}

gemv_shader_name :: proc(dtype: tensor.DType) -> string {
	return quant_shader_name("gemv", dtype)
}

gemm_shader_name :: proc(dtype: tensor.DType) -> string {
	return quant_shader_name("gemm", dtype)
}

// gemm_dense_plan returns the workgroup grid of a dense prefill GEMM dispatch:
// one workgroup for each 128 weight rows and each 64 token columns.
gemm_dense_plan :: proc(rows, tokens: int) -> (x, y: u32) {
	x = u32((rows + GEMM_DENSE_ROWS_PER_WORKGROUP - 1) / GEMM_DENSE_ROWS_PER_WORKGROUP)
	y = u32((tokens + GEMM_DENSE_TOKENS_PER_WORKGROUP - 1) / GEMM_DENSE_TOKENS_PER_WORKGROUP)
	return
}

// gemv_lanes_log2 picks how many lanes of one 64-lane workgroup share a weight
// row, keeping the idle-lane fraction at or below one eighth.
gemv_lanes_log2 :: proc(units_per_row: int, subgroup_size: u32 = 64) -> (log2_lanes: int, ok: bool) {
	if units_per_row <= 0 {
		return 0, false
	}
	log2_lanes = gemv_max_lanes_log2(subgroup_size)
	for ; log2_lanes >= 0; log2_lanes -= 1 {
		lanes_per_row := 1 << uint(log2_lanes)
		units_per_lane := (units_per_row + lanes_per_row - 1) / lanes_per_row
		used := units_per_lane*lanes_per_row
		if (used - units_per_row)*8 <= used {
			return log2_lanes, true
		}
	}
	return 0, false
}

// gemv_plan_standard is the GEMV plan for the 32-element GEMV unit and an
// explicit rows-per-lane count.
gemv_plan_standard :: proc(n, k, rows_per_lane: int, subgroup_size: u32 = 64) -> (lanes_log2: u32, groups: u32) {
	log2_lanes, _ := gemv_lanes_log2(k / 32, subgroup_size)
	lanes_per_row := 1 << uint(log2_lanes)
	rows_per_group := 64 / lanes_per_row * rows_per_lane
	return u32(log2_lanes), u32((n + rows_per_group - 1) / rows_per_group)
}

// gemv_plan_for_dtype builds the shared push constants and grid for a dense
// GEMV shader of `dtype`. F32 uses its row-per-workgroup plan. The other
// formats use the shared Wave64 lane planner with the column-width check of
// their block layout.
gemv_plan_for_dtype :: proc(
	dtype: tensor.DType,
	n, k, output_offset: int,
	max_group_count := [3]u32{max(u32), max(u32), max(u32)},
	lanes_override := -1,
	subgroup_size: u32 = 64,
	rows_per_lane := 4,
) -> (
	params: Gemv_Dispatch_Params,
	plan: Gemv_Dispatch_Plan,
	ok: bool,
) {
	if n <= 0 || k <= 0 || output_offset < 0 || output_offset + n > int(max(u32)) {
		return {}, {}, false
	}
	unit_width := 32
	#partial switch dtype {
	case .F32:
		unit_width = 4
	case .BF16:
		unit_width = 8
	}
	if k % unit_width != 0 {
		return {}, {}, false
	}
	params = Gemv_Dispatch_Params {
		n             = u32(n),
		k             = u32(k),
		output_offset = u32(output_offset),
	}
	if dtype == .F32 {
		rows := gemv_f32_rows_per_workgroup(n, k)
		params.single_row = u32(rows == 1)
		f32_plan, err := gemv_plan_make(u32(n), u32(rows), 1, max_group_count)
		if err != .None {
			return {}, {}, false
		}
		return params, f32_plan, true
	}
	log2_lanes, lanes_ok := gemv_lanes_log2(k / 32, subgroup_size)
	if !lanes_ok {
		return {}, {}, false
	}
	if lanes_override >= 0 && lanes_override <= 6 {
		log2_lanes = lanes_override
	}
	lanes_per_row := 1 << uint(log2_lanes)
	rows_per_group := 64 / lanes_per_row * rows_per_lane
	row_plan, plan_err := gemv_plan_make(u32(n), u32(rows_per_group), 1, max_group_count)
	if plan_err != .None {
		return {}, {}, false
	}
	params.lanes_per_row_log2 = u32(log2_lanes)
	return params, row_plan, true
}
