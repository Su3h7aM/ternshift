package vk

import "../quant"

FITQ_MOE_SWIGLU_SHADER :: "fitq_swiglu_a8.spv"
FITQ_MOE_COMBINE_SHADER :: "fitq_moe_combine.spv"
FITQ_MOE_SWIGLU_BINDINGS :: 6
FITQ_MOE_COMBINE_BINDINGS :: 6
FITQ_MOE_BATCH_BINDINGS :: 22

// Fitq_Swiglu_A8_Params mirrors `Params` in `fitq_swiglu_a8.bento`.
Fitq_Swiglu_A8_Params :: struct #packed {
	hidden:      u32,
	experts:     u32,
	gate_splits: u32,
	slots:       u32,
	up_signs:    u32,
}

#assert(size_of(Fitq_Swiglu_A8_Params) == 20)

// Fitq_Moe_Combine_Params mirrors `Params` in `fitq_moe_combine.bento`.
Fitq_Moe_Combine_Params :: struct #packed {
	width:       u32,
	experts:     u32,
	has_shared:  u32,
	residual:    u32,
	down_splits: u32,
	slots:       u32,
	reserved2:   u32,
	reserved3:   u32,
}

#assert(size_of(Fitq_Moe_Combine_Params) == 32)

// Fitq_Moe_Batch_Params mirrors `Batch_Params` in the batched
// `fitq_gemv_<code>.bento` entry points. Each `expert_offset*` and `unit*`
// belongs to one 9-slot group, and `expert_ids0`/`expert_ids1` pack the nine
// four-bit routed-expert indices.
Fitq_Moe_Batch_Params :: struct #packed {
	n:                u32,
	k:                u32,
	a8_block_size:    u32,
	centre:           f32,
	a_q_token_words:  u32,
	a_q_expert_words: u32,
	token_stride_out: u32,
	split_shift:      u32,
	expert_offset0:   u32,
	expert_offset1:   u32,
	expert_offset2:   u32,
	expert_offset3:   u32,
	expert_offset4:   u32,
	expert_offset5:   u32,
	expert_offset6:   u32,
	expert_offset7:   u32,
	expert_offset8:   u32,
	unit0:            f32,
	unit1:            f32,
	unit2:            f32,
	unit3:            f32,
	unit4:            f32,
	unit5:            f32,
	unit6:            f32,
	unit7:            f32,
	unit8:            f32,
	expert_ids0:      u32,
	expert_ids1:      u32,
}

#assert(size_of(Fitq_Moe_Batch_Params) == 112)

@(private)
fitq_moe_split_shift :: proc(splits: int) -> u32 {
	switch splits {
	case 1: return 0
	case 2: return 1
	case 4: return 2
	}
	ensure(false, "FITQ MoE split count must be 1, 2 or 4")
	return 0
}

@(private)
fitq_moe_batch_params :: proc(
	n, k, block_size: int,
	centre: f32,
	a_q_token_words, a_q_expert_words, token_stride_out: int,
	split_shift: u32,
	offsets: [9]u32,
	units: [9]f32,
	ids0, ids1: u32,
) -> Fitq_Moe_Batch_Params {
	return Fitq_Moe_Batch_Params{
		n                = u32(n),
		k                = u32(k),
		a8_block_size    = u32(block_size),
		centre           = centre,
		a_q_token_words  = u32(a_q_token_words),
		a_q_expert_words = u32(a_q_expert_words),
		token_stride_out = u32(token_stride_out),
		split_shift      = split_shift,
		expert_offset0   = offsets[0],
		expert_offset1   = offsets[1],
		expert_offset2   = offsets[2],
		expert_offset3   = offsets[3],
		expert_offset4   = offsets[4],
		expert_offset5   = offsets[5],
		expert_offset6   = offsets[6],
		expert_offset7   = offsets[7],
		expert_offset8   = offsets[8],
		unit0            = units[0],
		unit1            = units[1],
		unit2            = units[2],
		unit3            = units[3],
		unit4            = units[4],
		unit5            = units[5],
		unit6            = units[6],
		unit7            = units[7],
		unit8            = units[8],
		expert_ids0      = ids0,
		expert_ids1      = ids1,
	}
}

// Fitq_Moe_Expert holds the FITQ 2.0 matrices of one expert. `gate_streams`
// and `gate_s_row` cover the fused [gate ; up] matrix of 2 * hidden rows.
Fitq_Moe_Expert :: struct {
	gate_code:    quant.Fitq_Code,
	gate_streams: Buffer_Range,
	gate_s_row:   Buffer_Range,
	gate_unit:    f32,
	down_code:    quant.Fitq_Code,
	down_streams: Buffer_Range,
	down_s_row:   Buffer_Range,
	down_unit:    f32,
}

// Fitq_Moe_Layer describes one Qwen4 MoE layer. `experts` holds the routed
// experts in route-weight order; `shared`, when `has_shared`, follows them in
// every packed sign vector.
//
// `gate_splits` and `down_splits` divide the layer A8 blocks into independent
// column ranges (1, 2 or 4). The consumers sum the partial outputs. Zero
// selects one.
//
// Packed sign vectors are contiguous expert-major bitvectors:
//   gate_up_in_signs  ceil(width / 32) words (shared by all gate_up matrices)
//   gate_up_out_signs ceil(total_experts * 2 * hidden / 32) words
//   down_in_signs     ceil(total_experts * hidden / 32) words
//   down_out_signs    ceil(total_experts * width / 32) words
Fitq_Moe_Layer :: struct {
	width:            int,
	hidden:           int,
	block_size:       int,
	experts:          []Fitq_Moe_Expert,
	shared:           Fitq_Moe_Expert,
	has_shared:       bool,
	gate_splits:      int,
	down_splits:      int,
	gate_up_in_signs:  Buffer_Range,
	gate_up_out_signs: Buffer_Range,
	down_in_signs:     Buffer_Range,
	down_out_signs:    Buffer_Range,
}

// Fitq_Moe_Scratch is the activation workspace of one recorded MoE layer.
// Row order is [token][expert], with routed experts first and the shared
// expert last; `gate_up_out` and `down_out` add a split index before the row
// width.
Fitq_Moe_Scratch :: struct {
	x:               Buffer_Range, // [rows][width] f32
	a_q_in:          Buffer_Range, // [rows][width / 4] u32
	a_scales_in:     Buffer_Range, // [rows][width / block_size] f32
	a_sums_in:       Buffer_Range, // [rows][width / block_size] i32
	gate_up_out:     Buffer_Range, // [rows][experts][gate_splits][2 * hidden] f32
	a_q_hidden:      Buffer_Range, // [rows * experts][hidden / 4] u32
	a_scales_hidden: Buffer_Range, // [rows * experts][hidden / block_size] f32
	a_sums_hidden:   Buffer_Range, // [rows * experts][hidden / block_size] i32
	down_out:        Buffer_Range, // [rows][experts][down_splits][width] f32
	route_weights:   Buffer_Range, // [rows][routed] f32
	shared_gates:    Buffer_Range, // [rows] f32
	residual:        Buffer_Range, // [rows][width] f32, bound when use_residual
	output:          Buffer_Range, // [rows][width] f32
}

@(private)
fitq_runtime_ensure_swiglu :: proc(rt: ^Fitq_Runtime) -> (pipeline: ^Compute_Pipeline, err: Vk_Error) {
	if !rt.swiglu_ok {
		p, create_err := fitq_runtime_create_push_pipeline(
			rt, FITQ_MOE_SWIGLU_SHADER, FITQ_MOE_SWIGLU_BINDINGS, u32(size_of(Fitq_Swiglu_A8_Params)),
		)
		if create_err != .None {
			return nil, create_err
		}
		rt.swiglu = p
		rt.swiglu_ok = true
	}
	return &rt.swiglu, .None
}

@(private)
fitq_runtime_ensure_combine :: proc(rt: ^Fitq_Runtime) -> (pipeline: ^Compute_Pipeline, err: Vk_Error) {
	if !rt.combine_ok {
		p, create_err := fitq_runtime_create_push_pipeline(
			rt, FITQ_MOE_COMBINE_SHADER, FITQ_MOE_COMBINE_BINDINGS, u32(size_of(Fitq_Moe_Combine_Params)),
		)
		if create_err != .None {
			return nil, create_err
		}
		rt.combine = p
		rt.combine_ok = true
	}
	return &rt.combine, .None
}

@(private)
fitq_moe_batch_supported :: proc(code: quant.Fitq_Code) -> bool {
	#partial switch code {
	case .FQ2, .FQ2P5, .FQ3, .FQ5:
		return true
	}
	return false
}

@(private)
fitq_moe_batch_shader_name :: proc(code: quant.Fitq_Code) -> string {
	#partial switch code {
	case .FQ2:   return "fitq_gemv_fq2_batch.spv"
	case .FQ2P5: return "fitq_gemv_fq2p5_batch.spv"
	case .FQ3:   return "fitq_gemv_fq3_batch.spv"
	case .FQ5:   return "fitq_gemv_fq5_batch.spv"
	}
	return ""
}

@(private)
fitq_runtime_ensure_gemv_batch :: proc(
	rt: ^Fitq_Runtime,
	code: quant.Fitq_Code,
) -> (
	pipeline: ^Compute_Pipeline,
	err: Vk_Error,
) {
	if !fitq_moe_batch_supported(code) {
		return nil, .Device_Unsupported
	}
	if !rt.gemv_batch_ok[code] {
		p, create_err := fitq_runtime_create_push_pipeline(
			rt, fitq_moe_batch_shader_name(code), FITQ_MOE_BATCH_BINDINGS,
			u32(size_of(Fitq_Moe_Batch_Params)),
		)
		if create_err != .None {
			return nil, create_err
		}
		rt.gemv_batch[code] = p
		rt.gemv_batch_ok[code] = true
	}
	return &rt.gemv_batch[code], .None
}

@(private)
fitq_moe_barrier_ranges :: proc(command: ^Command, ranges: []Buffer_Range) {
	buffers: [6]^Buffer
	count := 0
	for range in ranges {
		if range.buffer == nil || range.buffer.handle == 0 {
			continue
		}
		seen := false
		for i in 0 ..< count {
			if buffers[i] == range.buffer {
				seen = true
				break
			}
		}
		if !seen {
			buffers[count] = range.buffer
			count += 1
		}
	}
	cmd_barrier_compute_buffers(command, buffers[:count])
}

@(private)
fitq_moe_slice :: proc(range: Buffer_Range, byte_offset, byte_size: u64) -> Buffer_Range {
	out := range
	out.offset += byte_offset
	out.size = byte_size
	return out
}

@(private)
fitq_moe_total_experts :: proc(layer: ^Fitq_Moe_Layer) -> int {
	return len(layer.experts) + (1 if layer.has_shared else 0)
}

@(private)
fitq_moe_expert :: proc(layer: ^Fitq_Moe_Layer, index: int) -> ^Fitq_Moe_Expert {
	if index < len(layer.experts) {
		return &layer.experts[index]
	}
	return &layer.shared
}

// fitq_moe_code_order starts the slowest decode paths first, so their
// tail workgroups overlap the smaller code groups before the phase barrier.
@(private)
fitq_moe_code_order := [15]quant.Fitq_Code{
	.FQ5, .FQ2P5, .FQ3, .FQ2, .FQ6, .FQ5P5, .FQ4P5, .FQ4, .FQ3P5,
	.FQ1P75, .FQ1P5, .FQ1P25, .FQ1, .FQ0P75, .FQ0P5,
}

fitq_moe_record_gate_up :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	layer: ^Fitq_Moe_Layer,
	scratch: ^Fitq_Moe_Scratch,
	rows: int,
) -> Vk_Error {
	total := fitq_moe_total_experts(layer)
	output_rows := 2 * layer.hidden
	a_q_row_bytes := u64(layer.width / 4) * 4
	scale_row_bytes := u64(layer.width / layer.block_size) * 4
	splits := layer.gate_splits > 0 ? layer.gate_splits : 1
	width_blocks := layer.width / layer.block_size
	ensure(width_blocks % splits == 0, "gate_up split count must divide the A8 block count")
	blocks_per_split := width_blocks / splits
	k_part := blocks_per_split * layer.block_size
	for code in fitq_moe_code_order {
		group: [9]int
		group_count := 0
		for e in 0 ..< total {
			expert := fitq_moe_expert(layer, e)
			if expert.gate_code == code {
				group[group_count] = e
				group_count += 1
			}
		}
		if group_count == 0 {
			continue
		}
		spec := quant.FITQ_SPECS[code]
		block_tile_words := (layer.block_size / 16) * (output_rows / 16) * spec.words_per_tile
		if fitq_moe_batch_supported(code) {
			pipeline, err := fitq_runtime_ensure_gemv_batch(rt, code)
			if err != .None {
				return err
			}
			cmd_bind_pipeline(command, pipeline)
			// Every batch GEMV workgroup covers four 16-row tiles (64 rows).
			groups := u32((output_rows + 63) / 64)
			streams: [9]Buffer_Range
			srows: [9]Buffer_Range
			offsets: [9]u32
			units: [9]f32
			ids0, ids1: u32
			for slot in 0 ..< 9 {
				use_slot := min(slot, group_count - 1)
				e := group[use_slot]
				expert := fitq_moe_expert(layer, e)
				streams[slot] = expert.gate_streams
				srows[slot] = expert.gate_s_row
				offsets[slot] = u32(e * splits * output_rows)
				units[slot] = expert.gate_unit
				if slot < group_count {
					if slot < 8 {
						ids0 |= u32(e) << uint(slot * 4)
					} else {
						ids1 |= u32(e) << uint((slot - 8) * 4)
					}
				}
			}
			ranges := [FITQ_MOE_BATCH_BINDINGS]Buffer_Range{
				streams[0], streams[1], streams[2], streams[3], streams[4],
				streams[5], streams[6], streams[7], streams[8],
				srows[0], srows[1], srows[2], srows[3], srows[4],
				srows[5], srows[6], srows[7], srows[8],
				scratch.a_q_in, scratch.a_scales_in, scratch.a_sums_in,
				scratch.gate_up_out,
			}
			if push_err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); push_err != .None {
				return push_err
			}
			params := fitq_moe_batch_params(
				output_rows, k_part, layer.block_size, spec.centre,
				layer.width / 4, 0, total * splits * output_rows,
				fitq_moe_split_shift(splits),
				offsets, units, ids0, ids1,
			)
			cmd_push_constants(command, pipeline, &params, size_of(params))
			cmd_dispatch(command, groups, u32(group_count), u32(rows * splits))
		} else {
			for e in 0 ..< total {
				expert := fitq_moe_expert(layer, e)
				if expert.gate_code != code {
					continue
				}
				for split in 0 ..< splits {
					first_block := split * blocks_per_split
					streams := fitq_moe_slice(
						expert.gate_streams,
						u64(first_block * block_tile_words) * 4,
						u64(blocks_per_split * block_tile_words) * 4,
					)
					for token in 0 ..< rows {
						a_q := fitq_moe_slice(
							fitq_moe_slice(scratch.a_q_in, u64(token) * a_q_row_bytes, a_q_row_bytes),
							u64(first_block * layer.block_size), u64(blocks_per_split * layer.block_size),
						)
						a_scales := fitq_moe_slice(
							fitq_moe_slice(scratch.a_scales_in, u64(token) * scale_row_bytes, scale_row_bytes),
							u64(first_block) * 4, u64(blocks_per_split) * 4,
						)
						a_sums := fitq_moe_slice(
							fitq_moe_slice(scratch.a_sums_in, u64(token) * scale_row_bytes, scale_row_bytes),
							u64(first_block) * 4, u64(blocks_per_split) * 4,
						)
						out_offset := ((token * total + e) * splits + split) * output_rows
						if err := cmd_fitq_gemv_a8(
							command, rt, code,
							streams, expert.gate_s_row,
							a_q, a_scales, a_sums, scratch.gate_up_out,
							output_rows, k_part, layer.block_size, out_offset,
							expert.gate_unit, spec.centre,
						); err != .None {
							return err
						}
					}
				}
			}
		}
	}
	return .None
}

fitq_moe_record_swiglu :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	layer: ^Fitq_Moe_Layer,
	scratch: ^Fitq_Moe_Scratch,
	rows: int,
) -> Vk_Error {
	return cmd_fitq_swiglu_a8(
		command, rt, scratch.gate_up_out, layer.gate_up_out_signs, layer.down_in_signs,
		scratch.a_q_hidden, scratch.a_scales_hidden, scratch.a_sums_hidden,
		layer.hidden, fitq_moe_total_experts(layer), rows, layer.gate_splits > 0 ? layer.gate_splits : 1,
	)
}

// cmd_fitq_swiglu_a8 records the stage between the projections of FITQ experts: it
// removes the output rotation of gate and up, multiplies them (SwiGLU), and rotates
// and quantizes the result for down. `gate_up` has [rows][experts][splits][gate, up]. With
// `up_offset`, it has all gate rows and, from that value, all up rows.
cmd_fitq_swiglu_a8 :: proc(
	command: ^Command, rt: ^Fitq_Runtime,
	gate_up, gate_up_signs, down_in_signs, a_q, a_scales, a_sums: Buffer_Range,
	hidden, experts, rows: int, splits := 1, up_offset := 0,
	up_signs := 0, // one expert: bits from the gate signs to the up signs; 0: directly after them
) -> Vk_Error {
	ensure(up_signs == 0 || experts == 1, "separate FITQ up signs need one expert")
	pipeline, err := fitq_runtime_ensure_swiglu(rt)
	if err != .None {
		return err
	}
	cmd_bind_pipeline(command, pipeline)
	ranges := [FITQ_MOE_SWIGLU_BINDINGS]Buffer_Range{
		gate_up, gate_up_signs, down_in_signs, a_q, a_scales, a_sums,
	}
	if push_err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); push_err != .None {
		return push_err
	}
	params := Fitq_Swiglu_A8_Params {
		hidden      = u32(hidden),
		experts     = u32(experts),
		gate_splits = u32(splits),
		slots       = u32(up_offset),
		up_signs    = u32(up_signs),
	}
	cmd_push_constants(command, pipeline, &params, size_of(params))
	cmd_dispatch(command, u32(hidden / FITQ_DENSE_BLOCK), u32(experts), u32(rows))
	return .None
}

fitq_moe_record_down :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	layer: ^Fitq_Moe_Layer,
	scratch: ^Fitq_Moe_Scratch,
	rows: int,
) -> Vk_Error {
	total := fitq_moe_total_experts(layer)
	a_q_row_bytes := u64(layer.hidden / 4) * 4
	scale_row_bytes := u64(layer.hidden / layer.block_size) * 4
	splits := layer.down_splits > 0 ? layer.down_splits : 1
	width_blocks := layer.hidden / layer.block_size
	ensure(width_blocks % splits == 0, "down split count must divide the A8 block count")
	blocks_per_split := width_blocks / splits
	k_part := blocks_per_split * layer.block_size
	for code in fitq_moe_code_order {
		group: [9]int
		group_count := 0
		for e in 0 ..< total {
			expert := fitq_moe_expert(layer, e)
			if expert.down_code == code {
				group[group_count] = e
				group_count += 1
			}
		}
		if group_count == 0 {
			continue
		}
		spec := quant.FITQ_SPECS[code]
		centre := spec.centre
		block_tile_words := (layer.block_size / 16) * (layer.width / 16) * spec.words_per_tile
		if fitq_moe_batch_supported(code) {
			pipeline, err := fitq_runtime_ensure_gemv_batch(rt, code)
			if err != .None {
				return err
			}
			cmd_bind_pipeline(command, pipeline)
			groups := u32((layer.width + 63) / 64)
			streams: [9]Buffer_Range
			srows: [9]Buffer_Range
			offsets: [9]u32
			units: [9]f32
			ids0, ids1: u32
			for slot in 0 ..< 9 {
				use_slot := min(slot, group_count - 1)
				e := group[use_slot]
				expert := fitq_moe_expert(layer, e)
				streams[slot] = expert.down_streams
				srows[slot] = expert.down_s_row
				offsets[slot] = u32(e * splits * layer.width)
				units[slot] = expert.down_unit
				if slot < group_count {
					if slot < 8 {
						ids0 |= u32(e) << uint(slot * 4)
					} else {
						ids1 |= u32(e) << uint((slot - 8) * 4)
					}
				}
			}
			ranges := [FITQ_MOE_BATCH_BINDINGS]Buffer_Range{
				streams[0], streams[1], streams[2], streams[3], streams[4],
				streams[5], streams[6], streams[7], streams[8],
				srows[0], srows[1], srows[2], srows[3], srows[4],
				srows[5], srows[6], srows[7], srows[8],
				scratch.a_q_hidden, scratch.a_scales_hidden, scratch.a_sums_hidden,
				scratch.down_out,
			}
			if push_err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); push_err != .None {
				return push_err
			}
			params := fitq_moe_batch_params(
				layer.width, k_part, layer.block_size, centre,
				total * (layer.hidden / 4), layer.hidden / 4, total * splits * layer.width,
				fitq_moe_split_shift(splits),
				offsets, units, ids0, ids1,
			)
			cmd_push_constants(command, pipeline, &params, size_of(params))
			cmd_dispatch(command, groups, u32(group_count), u32(rows * splits))
		} else {
			for e in 0 ..< total {
				expert := fitq_moe_expert(layer, e)
				if expert.down_code != code {
					continue
				}
				for split in 0 ..< splits {
					first_block := split * blocks_per_split
					streams := fitq_moe_slice(
						expert.down_streams,
						u64(first_block * block_tile_words) * 4,
						u64(blocks_per_split * block_tile_words) * 4,
					)
					for token in 0 ..< rows {
						row_index := token * total + e
						a_q := fitq_moe_slice(
							fitq_moe_slice(scratch.a_q_hidden, u64(row_index) * a_q_row_bytes, a_q_row_bytes),
							u64(first_block * layer.block_size), u64(blocks_per_split * layer.block_size),
						)
						a_scales := fitq_moe_slice(
							fitq_moe_slice(scratch.a_scales_hidden, u64(row_index) * scale_row_bytes, scale_row_bytes),
							u64(first_block) * 4, u64(blocks_per_split) * 4,
						)
						a_sums := fitq_moe_slice(
							fitq_moe_slice(scratch.a_sums_hidden, u64(row_index) * scale_row_bytes, scale_row_bytes),
							u64(first_block) * 4, u64(blocks_per_split) * 4,
						)
						out_offset := (row_index * splits + split) * layer.width
						if err := cmd_fitq_gemv_a8(
							command, rt, code,
							streams, expert.down_s_row,
							a_q, a_scales, a_sums, scratch.down_out,
							layer.width, k_part, layer.block_size, out_offset,
							expert.down_unit, centre,
						); err != .None {
							return err
						}
					}
				}
			}
		}
	}
	return .None
}

fitq_moe_record_combine :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	layer: ^Fitq_Moe_Layer,
	scratch: ^Fitq_Moe_Scratch,
	rows: int,
	use_residual: bool,
) -> Vk_Error {
	pipeline, err := fitq_runtime_ensure_combine(rt)
	if err != .None {
		return err
	}
	cmd_bind_pipeline(command, pipeline)
	residual := scratch.residual
	if !use_residual {
		residual = scratch.output
	}
	ranges := [FITQ_MOE_COMBINE_BINDINGS]Buffer_Range{
		scratch.down_out,
		layer.down_out_signs,
		scratch.route_weights,
		scratch.shared_gates,
		residual,
		scratch.output,
	}
	if push_err := cmd_push_descriptor_ranges(command, pipeline, ranges[:]); push_err != .None {
		return push_err
	}
	params := Fitq_Moe_Combine_Params {
		width       = u32(layer.width),
		experts     = u32(len(layer.experts)),
		has_shared  = layer.has_shared ? u32(1) : u32(0),
		residual    = use_residual ? u32(1) : u32(0),
		down_splits = u32(layer.down_splits > 0 ? layer.down_splits : 1),
	}
	cmd_push_constants(command, pipeline, &params, size_of(params))
	cmd_dispatch(command, u32(layer.width / layer.block_size), u32(rows), 1)
	return .None
}

// fitq_moe_record_layer records one complete FITQ 2.0 MoE layer with four
// compute barriers:
//   rotate + quantize once -> all gate_up GEMVs -> SwiGLU + down quantize
//   -> all down GEMVs -> combine (with optional residual add).
// The output barrier is the caller's responsibility. When `timestamps` is not
// nil, it writes six timestamps at `timestamp_base`: before rotate, after each
// barrier, and after combine.
fitq_moe_record_layer :: proc(
	command: ^Command,
	rt: ^Fitq_Runtime,
	layer: ^Fitq_Moe_Layer,
	scratch: ^Fitq_Moe_Scratch,
	rows: int,
	use_residual := false,
	timestamps: ^Timestamp_Queries = nil,
	timestamp_base: u32 = 0,
) -> Vk_Error {
	ensure(rows > 0 && layer.width > 0 && layer.hidden > 0 && layer.block_size == 128, "invalid FITQ MoE layer shape")
	ensure(layer.width % layer.block_size == 0 && layer.hidden % layer.block_size == 0, "FITQ MoE width must divide by the block size")
	ensure(len(layer.experts) > 0 && len(layer.experts) <= 8, "FITQ MoE supports up to eight routed experts")
	if timestamps != nil {
		cmd_write_timestamp(command, timestamps, timestamp_base)
	}
	if err := cmd_fitq_rotate_quantize_a8(
		command, rt, scratch.x, layer.gate_up_in_signs,
		scratch.a_q_in, scratch.a_scales_in, scratch.a_sums_in,
		layer.width, rows,
	); err != .None {
		return err
	}
	fitq_moe_barrier_ranges(command, {scratch.a_q_in, scratch.a_scales_in, scratch.a_sums_in})
	if timestamps != nil {
		cmd_write_timestamp(command, timestamps, timestamp_base + 1)
	}
	if err := fitq_moe_record_gate_up(command, rt, layer, scratch, rows); err != .None {
		return err
	}
	fitq_moe_barrier_ranges(command, {scratch.gate_up_out})
	if timestamps != nil {
		cmd_write_timestamp(command, timestamps, timestamp_base + 2)
	}
	if err := fitq_moe_record_swiglu(command, rt, layer, scratch, rows); err != .None {
		return err
	}
	fitq_moe_barrier_ranges(command, {scratch.a_q_hidden, scratch.a_scales_hidden, scratch.a_sums_hidden})
	if timestamps != nil {
		cmd_write_timestamp(command, timestamps, timestamp_base + 3)
	}
	if err := fitq_moe_record_down(command, rt, layer, scratch, rows); err != .None {
		return err
	}
	fitq_moe_barrier_ranges(command, {scratch.down_out})
	if timestamps != nil {
		cmd_write_timestamp(command, timestamps, timestamp_base + 4)
	}
	if err := fitq_moe_record_combine(command, rt, layer, scratch, rows, use_residual); err != .None {
		return err
	}
	if timestamps != nil {
		cmd_write_timestamp(command, timestamps, timestamp_base + 5)
	}
	return .None
}
