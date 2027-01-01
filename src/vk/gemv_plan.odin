package vk

// Gemv_Dispatch_Params mirrors `Params` in `shaders/kernels/gemv.bento`.
Gemv_Dispatch_Params :: struct #packed {
	n:                  u32,
	k:                  u32,
	output_offset:      u32,
	lanes_per_row_log2: u32,
	single_row:         u32,
	reserved:           u32,
}

#assert(size_of(Gemv_Dispatch_Params) == 24)

Gemv_Plan_Error :: enum u8 {
	None,
	Invalid_Shape,
	Grid_Exceeds_Limit,
}

// Workgroup grid for a GEMV-style kernel: one workgroup covers
// `rows_per_workgroup` output rows, `batch` independent vectors go on Y.
Gemv_Dispatch_Plan :: struct {
	rows:               u32,
	rows_per_workgroup: u32,
	batch:              u32,
	groups:             [3]u32,
}

gemv_f32_rows_per_workgroup :: proc(rows, cols: int) -> int {
	return 1 if rows <= 256 && cols >= 512 else 4
}

// Maximum log2(lanes_per_row) that keeps a row reduction inside one subgroup
// of a 64-lane workgroup. A zero (unknown) subgroup size keeps the Wave64 cap.
gemv_max_lanes_log2 :: proc(subgroup_size: u32) -> int {
	if subgroup_size == 0 || subgroup_size >= 64 {
		return 6
	}
	max_log2 := 0
	for max_log2 < 6 && (u32(1) << uint(max_log2 + 1)) <= subgroup_size {
		max_log2 += 1
	}
	return max_log2
}

// Computes the grid and checks every axis against `max_group_count`.
gemv_plan_make :: proc(
	rows: u32,
	rows_per_workgroup: u32,
	batch: u32,
	max_group_count: [3]u32,
) -> (plan: Gemv_Dispatch_Plan, err: Gemv_Plan_Error) {
	if rows == 0 || rows_per_workgroup == 0 || batch == 0 {
		return {}, .Invalid_Shape
	}
	// Overflow-safe ceil division.
	groups_x := rows / rows_per_workgroup
	if rows % rows_per_workgroup != 0 {
		groups_x += 1
	}
	if groups_x > max_group_count[0] || batch > max_group_count[1] {
		return {}, .Grid_Exceeds_Limit
	}
	return Gemv_Dispatch_Plan {
			rows = rows,
			rows_per_workgroup = rows_per_workgroup,
			batch = batch,
			groups = {groups_x, batch, 1},
		},
		.None
}

// Plans against the device's own limit.
gemv_plan_for_device :: proc(
	ctx: ^Compute_Context,
	rows: u32,
	rows_per_workgroup: u32,
	batch: u32 = 1,
) -> (Gemv_Dispatch_Plan, Gemv_Plan_Error) {
	return gemv_plan_make(rows, rows_per_workgroup, batch, ctx.caps.max_compute_workgroup_count)
}

// `cols` and `bytes` (size of the stored weights) are only for the GPU trace.
cmd_dispatch_gemv :: proc(command: ^Command, plan: Gemv_Dispatch_Plan, cols: u32 = 0, bytes: u64 = 0) {
	cmd_describe_dispatch(command, plan.rows, cols, plan.batch, bytes)
	cmd_dispatch(command, plan.groups[0], plan.groups[1], plan.groups[2])
}
