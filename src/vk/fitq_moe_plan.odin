package vk

import "../quant"

// The FITQ 2.0 MoE layer of a plan that the GPU writes: `moe_route_fused_coded`
// (one token) or `moe_plan_batch_coded` (a verify window) gives each matrix a row of the plan table, grouped by
// code. One recording then runs all routes of the layer: each code has one indirect
// dispatch, and its rows select the pool buffer and the offsets of the matrix.
// `route_plan::plan_coded_tile` describes the table.

FITQ_MOE_PLAN_POOLS :: 9
FITQ_MOE_PLAN_BINDINGS :: FITQ_MOE_PLAN_POOLS + 5
FITQ_MOE_PLAN_CLASSES :: len(quant.Fitq_Code)
// Every planned GEMV workgroup covers four 16-row tiles.
FITQ_MOE_PLAN_ROWS_PER_WORKGROUP :: 64

Fitq_Code_Set :: bit_set[quant.Fitq_Code]

// Fitq_Moe_Plan_Row mirrors `route_plan::PlanEntry` and `fitq_decode::PlannedMatrix`.
Fitq_Moe_Plan_Row :: struct #packed {
	streams, s_row: u32,
	unit:           f32,
	slot:           u32,
	input_row:      u32,
}

// Fitq_Moe_Plan_Codes is the record of one expert that the planner reads.
Fitq_Moe_Plan_Codes :: struct #packed {
	gate_streams, gate_s_row: u32, // words from the start of the expert
	gate_unit:                f32,
	down_streams, down_s_row: u32,
	down_unit:                f32,
	codes:                    u32, // gate | down << 8
	reserved:                 u32,
}

#assert(size_of(Fitq_Moe_Plan_Codes) == 32)

@(private)
Fitq_Planned_Params :: struct #packed {
	n, k, a8_block_size: u32,
	centre:              f32,
	table_base:          u32,
	a_q_row_words:       u32,
	out_stride:          u32,
	reserved:            u32,
}

#assert(size_of(Fitq_Planned_Params) == 32)

Fitq_Moe_Plan_Pipelines :: struct {
	gemv:            [quant.Fitq_Code]Compute_Pipeline,
	swiglu, combine: Compute_Pipeline,
}

// Fitq_Moe_Plan is one MoE layer. The sign buffers have a row for each expert of the model.
Fitq_Moe_Plan :: struct {
	pipelines:         ^Fitq_Moe_Plan_Pipelines,
	pools:             []Buffer,
	table:             ^Buffer,
	indirect:          ^Buffer,
	top_k, tokens:     int,
	width, hidden:     int,
	block_size:        int,
	gate_codes:        Fitq_Code_Set,
	down_codes:        Fitq_Code_Set,
	gate_up_out_signs: ^Buffer,
	down_in_signs:     ^Buffer,
	down_out_signs:    ^Buffer,
}

// fitq_moe_plan_table_rows is the size of the plan table: gate/up and down rows for
// each code, then one row for each slot. A plan has at most 128 routes.
fitq_moe_plan_table_rows :: proc(routes: int) -> int {
	return (2*FITQ_MOE_PLAN_CLASSES + 1) * routes
}

// fitq_moe_plan_indirect_bytes is the size of the dispatch arguments of a plan.
fitq_moe_plan_indirect_bytes :: proc() -> u64 {
	return 2*FITQ_MOE_PLAN_CLASSES * 12
}

fitq_moe_plan_pipelines_init :: proc(ctx: ^Compute_Context, p: ^Fitq_Moe_Plan_Pipelines, codes: Fitq_Code_Set) -> Vk_Error {
	create :: proc(ctx: ^Compute_Context, name: string, bindings: int, push_size: u32) -> (pipeline: Compute_Pipeline, err: Vk_Error) {
		shader := load_shader(name, ctx = ctx) or_return
		defer destroy_shader(&shader)
		pipeline = create_compute_pipeline(ctx, shader, bindings, push_size, push_descriptors = true) or_return
		if !pipeline.push_descriptors {
			destroy_compute_pipeline(ctx, &pipeline)
			return {}, .Device_Unsupported
		}
		return
	}
	for code in codes {
		name: [40]u8
		length := copy(name[:], "fitq_gemv_")
		length += copy(name[length:], quant.FITQ_SPECS[code].name)
		length += copy(name[length:], "_planned.spv")
		p.gemv[code] = create(ctx, string(name[:length]), FITQ_MOE_PLAN_BINDINGS, size_of(Fitq_Planned_Params)) or_return
	}
	p.swiglu = create(ctx, "fitq_swiglu_a8_planned.spv", FITQ_MOE_SWIGLU_BINDINGS + 1, size_of(Fitq_Swiglu_A8_Params)) or_return
	p.combine = create(ctx, "fitq_moe_combine_planned.spv", FITQ_MOE_COMBINE_BINDINGS + 1, size_of(Fitq_Moe_Combine_Params)) or_return
	return .None
}

fitq_moe_plan_pipelines_destroy :: proc(ctx: ^Compute_Context, p: ^Fitq_Moe_Plan_Pipelines) {
	for &pipeline in p.gemv {
		destroy_compute_pipeline(ctx, &pipeline)
	}
	destroy_compute_pipeline(ctx, &p.swiglu)
	destroy_compute_pipeline(ctx, &p.combine)
}

@(private)
fitq_moe_plan_gemv :: proc(
	command: ^Command, plan: ^Fitq_Moe_Plan, codes: Fitq_Code_Set, first_class, n, k: int,
	a_q, a_scales, a_sums, output: Buffer_Range, argument: u64,
) -> Vk_Error {
	ensure(len(plan.pools) > 0 && len(plan.pools) <= FITQ_MOE_PLAN_POOLS, "a FITQ plan has 1 to 9 pool buffers")
	ranges: [FITQ_MOE_PLAN_BINDINGS]Buffer_Range
	for &range, index in ranges[:FITQ_MOE_PLAN_POOLS] {
		range.buffer = &plan.pools[min(index, len(plan.pools)-1)]
	}
	ranges[FITQ_MOE_PLAN_POOLS+0] = a_q
	ranges[FITQ_MOE_PLAN_POOLS+1] = a_scales
	ranges[FITQ_MOE_PLAN_POOLS+2] = a_sums
	ranges[FITQ_MOE_PLAN_POOLS+3] = output
	ranges[FITQ_MOE_PLAN_POOLS+4] = {buffer = plan.table}
	for code in fitq_moe_code_order {
		if code not_in codes {
			continue
		}
		pipeline := &plan.pipelines.gemv[code]
		cmd_bind_pipeline(command, pipeline)
		cmd_push_descriptor_ranges(command, pipeline, ranges[:]) or_return
		params := Fitq_Planned_Params{
			n             = u32(n),
			k             = u32(k),
			a8_block_size = u32(plan.block_size),
			centre        = quant.FITQ_SPECS[code].centre,
			table_base    = u32((first_class + int(code)) * plan.top_k * plan.tokens),
			a_q_row_words = u32(k / 4),
			out_stride    = u32(n),
		}
		cmd_push_constants(command, pipeline, &params, size_of(params))
		cmd_describe_dispatch(command, rows = u32(n), cols = u32(k))
		cmd_dispatch_indirect(command, plan.indirect, u64(code)*24 + argument)
	}
	return .None
}

// The four stages of a planned layer. The caller puts a barrier after each one, and
// can record independent work beside it.
cmd_fitq_moe_plan_gate_up :: proc(command: ^Command, plan: ^Fitq_Moe_Plan, s: ^Fitq_Moe_Scratch) -> Vk_Error {
	return fitq_moe_plan_gemv(
		command, plan, plan.gate_codes, 0, 2*plan.hidden, plan.width,
		s.a_q_in, s.a_scales_in, s.a_sums_in, s.gate_up_out, 0,
	)
}

cmd_fitq_moe_plan_swiglu :: proc(command: ^Command, plan: ^Fitq_Moe_Plan, s: ^Fitq_Moe_Scratch) -> Vk_Error {
	pipeline := &plan.pipelines.swiglu
	cmd_bind_pipeline(command, pipeline)
	ranges := [FITQ_MOE_SWIGLU_BINDINGS + 1]Buffer_Range{
		s.gate_up_out, {buffer = plan.gate_up_out_signs}, {buffer = plan.down_in_signs},
		s.a_q_hidden, s.a_scales_hidden, s.a_sums_hidden, {buffer = plan.table},
	}
	cmd_push_descriptor_ranges(command, pipeline, ranges[:]) or_return
	params := Fitq_Swiglu_A8_Params{
		hidden = u32(plan.hidden), experts = u32(plan.top_k*plan.tokens), gate_splits = 1,
		slots = u32(2*FITQ_MOE_PLAN_CLASSES*plan.top_k*plan.tokens),
	}
	cmd_push_constants(command, pipeline, &params, size_of(params))
	cmd_dispatch(command, u32(plan.hidden / plan.block_size), u32(plan.top_k*plan.tokens))
	return .None
}

cmd_fitq_moe_plan_down :: proc(command: ^Command, plan: ^Fitq_Moe_Plan, s: ^Fitq_Moe_Scratch) -> Vk_Error {
	return fitq_moe_plan_gemv(
		command, plan, plan.down_codes, FITQ_MOE_PLAN_CLASSES, plan.width, plan.hidden,
		s.a_q_hidden, s.a_scales_hidden, s.a_sums_hidden, s.down_out, 12,
	)
}

cmd_fitq_moe_plan_combine :: proc(command: ^Command, plan: ^Fitq_Moe_Plan, s: ^Fitq_Moe_Scratch) -> Vk_Error {
	pipeline := &plan.pipelines.combine
	cmd_bind_pipeline(command, pipeline)
	// The plan has the weights, and there is no shared expert and no residual.
	ranges := [FITQ_MOE_COMBINE_BINDINGS + 1]Buffer_Range{
		s.down_out, {buffer = plan.down_out_signs}, {buffer = plan.table}, {buffer = plan.table},
		s.output, s.output, {buffer = plan.table},
	}
	cmd_push_descriptor_ranges(command, pipeline, ranges[:]) or_return
	params := Fitq_Moe_Combine_Params{
		width = u32(plan.width), experts = u32(plan.top_k), down_splits = 1,
		slots = u32(2*FITQ_MOE_PLAN_CLASSES*plan.top_k*plan.tokens),
	}
	cmd_push_constants(command, pipeline, &params, size_of(params))
	cmd_dispatch(command, u32(plan.width / plan.block_size), u32(plan.tokens))
	return .None
}
