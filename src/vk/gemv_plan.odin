package vk

import "vendor:vulkan"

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

// Reads maxComputeWorkGroupCount from the physical device.
query_max_workgroup_count :: proc(ctx: ^Compute_Context) -> [3]u32 {
	properties: vulkan.PhysicalDeviceProperties
	vulkan.GetPhysicalDeviceProperties(ctx.physical_device, &properties)
	return properties.limits.maxComputeWorkGroupCount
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
	return gemv_plan_make(rows, rows_per_workgroup, batch, query_max_workgroup_count(ctx))
}

cmd_dispatch_gemv :: proc(command: ^Command, plan: Gemv_Dispatch_Plan) {
	cmd_dispatch(command, plan.groups[0], plan.groups[1], plan.groups[2])
}
