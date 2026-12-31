package vk

import "core:math"
import "core:mem"
import "core:testing"
import "../cpu"
import "../quant"

@(private)
moe_fill_words :: proc(dst: []u32, seed: u32) {
	state := seed
	for &word in dst {
		state = state * 1664525 + 1013904223
		word = state
	}
}

@(private)
moe_cpu_expert :: struct {
	gate_code:    quant.Fitq_Code,
	gate_streams: []u32,
	gate_s_row:   []f32,
	gate_unit:    f32,
	down_code:    quant.Fitq_Code,
	down_streams: []u32,
	down_s_row:   []f32,
	down_unit:    f32,
}

@(private)
moe_run_cpu_expert :: proc(
	out: []f32,
	a_q_in: []i8,
	blocks_in: []quant.Fitq_A8_Block,
	expert: ^moe_cpu_expert,
	gate_up_out_bits, down_in_bits, down_out_bits: []u32,
	expert_index: int,
	work: []f32,
	sign_scratch: []f32,
) {
	width :: 2048
	hidden :: 512
	block_size :: 128
	gate_bits_base := expert_index * (2 * hidden / 32)
	down_in_base := expert_index * (hidden / 32)
	down_out_base := expert_index * (width / 32)

	gate_mat := quant.Fitq_Matrix {
		code          = expert.gate_code,
		n             = 2 * hidden,
		k             = width,
		unit          = expert.gate_unit,
		rot_in        = 1,
		rot_out       = 1,
		a8_block_size = block_size,
		streams       = expert.gate_streams,
		s_row         = expert.gate_s_row,
	}
	gate_rot := work[:2*hidden]
	quant.fitq_matvec_a8_ref(&gate_mat, a_q_in, blocks_in, block_size, gate_rot)

	down_a_q := make([]i8, hidden)
	defer delete(down_a_q)
	down_blocks := make([]quant.Fitq_A8_Block, hidden / block_size)
	defer delete(down_blocks)
	for block in 0 ..< hidden / block_size {
		base := block * block_size
		cpu.fitq_unrotate_out(
			work[width : width + block_size],
			gate_rot[base : base + block_size],
			block_size, 128,
			gate_up_out_bits[gate_bits_base + base/32:], sign_scratch,
		)
		cpu.fitq_unrotate_out(
			work[width + block_size : width + 2*block_size],
			gate_rot[hidden + base : hidden + base + block_size],
			block_size, 128,
			gate_up_out_bits[gate_bits_base + (hidden + base)/32:], sign_scratch,
		)
		hidden_block := work[:block_size]
		for i in 0 ..< block_size {
			gate := work[width + i]
			up := work[width + block_size + i]
			hidden_block[i] = (gate / (1.0 + math.exp(-gate))) * up
		}
		rotated := work[2*width : 2*width + block_size]
		cpu.fitq_rotate_in(
			rotated, hidden_block, block_size, 128,
			down_in_bits[down_in_base + base/32:], sign_scratch,
		)
		quant.fitq_quantize_a8(
			rotated, down_a_q[base : base + block_size],
			down_blocks[block : block + 1], block_size,
		)
	}
	down_mat := quant.Fitq_Matrix {
		code          = expert.down_code,
		n             = width,
		k             = hidden,
		unit          = expert.down_unit,
		rot_in        = 1,
		rot_out       = 1,
		a8_block_size = block_size,
		streams       = expert.down_streams,
		s_row         = expert.down_s_row,
	}
	down_rot := work[:width]
	quant.fitq_matvec_a8_ref(&down_mat, down_a_q, down_blocks, block_size, down_rot)
	cpu.fitq_unrotate_out(
		out, down_rot, width, 128,
		down_out_bits[down_out_base:], sign_scratch,
	)
}

@(private)
moe_entry_for :: proc(
	index: int,
	cpu_experts: []moe_cpu_expert,
	weight_buf: ^Buffer,
	word_offsets: [][4]u64,
) -> Fitq_Moe_Expert {
	width :: 2048
	hidden :: 512
	expert := cpu_experts[index]
	return Fitq_Moe_Expert{
		gate_code    = expert.gate_code,
		gate_streams = {buffer = weight_buf, offset = word_offsets[index][0], size = u64(len(expert.gate_streams)) * 4},
		gate_s_row   = {buffer = weight_buf, offset = word_offsets[index][1], size = u64(2 * hidden) * 4},
		gate_unit    = expert.gate_unit,
		down_code    = expert.down_code,
		down_streams = {buffer = weight_buf, offset = word_offsets[index][2], size = u64(len(expert.down_streams)) * 4},
		down_s_row   = {buffer = weight_buf, offset = word_offsets[index][3], size = u64(width) * 4},
		down_unit    = expert.down_unit,
	}
}

@(test)
test_fitq_moe_layer_vk_parity :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)

	rt: Fitq_Runtime
	fitq_runtime_init(&rt, &ctx)
	defer fitq_runtime_destroy(&rt, &ctx)

	width :: 2048
	hidden :: 512
	block_size :: 128
	routed :: 8
	total :: routed + 1
	max_rows :: 3
	gate_splits :: 4
	down_splits :: 2

	gate_codes := [routed]quant.Fitq_Code{.FQ2, .FQ2P5, .FQ2P5, .FQ2P5, .FQ2P5, .FQ3, .FQ3, .FQ3}
	down_codes := [routed]quant.Fitq_Code{.FQ2, .FQ2, .FQ2P5, .FQ2P5, .FQ2P5, .FQ3, .FQ3, .FQ3}
	shared_code := quant.Fitq_Code.FQ5

	cpu_experts := make([]moe_cpu_expert, total)
	defer {
		for expert in cpu_experts {
			delete(expert.gate_streams)
			delete(expert.gate_s_row)
			delete(expert.down_streams)
			delete(expert.down_s_row)
		}
		delete(cpu_experts)
	}
	slab_sizes := make([dynamic]u64)
	defer delete(slab_sizes)
	word_offsets := make([][4]u64, total)
	defer delete(word_offsets)
	for e in 0 ..< total {
		code := shared_code if e == routed else gate_codes[e]
		down_code := shared_code if e == routed else down_codes[e]
		gate_words := (width / 16) * (2 * hidden / 16) * quant.FITQ_SPECS[code].words_per_tile
		down_words := (hidden / 16) * (width / 16) * quant.FITQ_SPECS[down_code].words_per_tile
		gate_streams := make([]u32, gate_words)
		moe_fill_words(gate_streams, 0x9E3779B9 + u32(e) * 101)
		gate_s_row := make([]f32, 2 * hidden)
		for row in 0 ..< 2 * hidden {
			gate_s_row[row] = 0.04 + f32((row * 7 + e * 13) % 23) * 0.004
		}
		down_streams := make([]u32, down_words)
		moe_fill_words(down_streams, 0x7F4A7C15 + u32(e) * 211)
		down_s_row := make([]f32, width)
		for row in 0 ..< width {
			down_s_row[row] = 0.03 + f32((row * 5 + e * 17) % 19) * 0.005
		}
		cpu_experts[e] = moe_cpu_expert{
			gate_code    = code,
			gate_streams = gate_streams,
			gate_s_row   = gate_s_row,
			gate_unit    = quant.FITQ_SPECS[code].default_unit,
			down_code    = down_code,
			down_streams = down_streams,
			down_s_row   = down_s_row,
			down_unit    = quant.FITQ_SPECS[down_code].default_unit,
		}
		append(&slab_sizes, u64(gate_words) * 4)
		append(&slab_sizes, u64(2 * hidden) * 4)
		append(&slab_sizes, u64(down_words) * 4)
		append(&slab_sizes, u64(width) * 4)
	}
	slab_offsets, slab_total := fitq_slab_layout(slab_sizes[:], 256)
	defer delete(slab_offsets)
	slab := make([]u8, int(slab_total))
	defer delete(slab)
	for e in 0 ..< total {
		part := 4 * e
		word_offsets[e] = [4]u64{slab_offsets[part], slab_offsets[part+1], slab_offsets[part+2], slab_offsets[part+3]}
		copy(slab[int(slab_offsets[part]):], mem.slice_to_bytes(cpu_experts[e].gate_streams))
		copy(slab[int(slab_offsets[part+1]):], mem.slice_to_bytes(cpu_experts[e].gate_s_row))
		copy(slab[int(slab_offsets[part+2]):], mem.slice_to_bytes(cpu_experts[e].down_streams))
		copy(slab[int(slab_offsets[part+3]):], mem.slice_to_bytes(cpu_experts[e].down_s_row))
	}
	weight_buf, _ := create_buffer(&ctx, slab_total, .Device_Local)
	defer destroy_buffer(&ctx, &weight_buf)
	upload_bytes(&ctx, &weight_buf, slab)

	gate_in_bits := make([]u32, width / 32)
	gate_out_bits := make([]u32, total * 2 * hidden / 32)
	down_in_bits := make([]u32, total * hidden / 32)
	down_out_bits := make([]u32, total * width / 32)
	defer delete(gate_in_bits)
	defer delete(gate_out_bits)
	defer delete(down_in_bits)
	defer delete(down_out_bits)
	moe_fill_words(gate_in_bits, 0x11111111)
	moe_fill_words(gate_out_bits, 0x22222222)
	moe_fill_words(down_in_bits, 0x33333333)
	moe_fill_words(down_out_bits, 0x44444444)
	gate_in_buf, _ := create_buffer(&ctx, u64(len(gate_in_bits)) * 4, .Device_Local)
	gate_out_buf, _ := create_buffer(&ctx, u64(len(gate_out_bits)) * 4, .Device_Local)
	down_in_buf, _ := create_buffer(&ctx, u64(len(down_in_bits)) * 4, .Device_Local)
	down_out_buf, _ := create_buffer(&ctx, u64(len(down_out_bits)) * 4, .Device_Local)
	defer destroy_buffer(&ctx, &gate_in_buf)
	defer destroy_buffer(&ctx, &gate_out_buf)
	defer destroy_buffer(&ctx, &down_in_buf)
	defer destroy_buffer(&ctx, &down_out_buf)
	upload_bytes(&ctx, &gate_in_buf, mem.slice_to_bytes(gate_in_bits))
	upload_bytes(&ctx, &gate_out_buf, mem.slice_to_bytes(gate_out_bits))
	upload_bytes(&ctx, &down_in_buf, mem.slice_to_bytes(down_in_bits))
	upload_bytes(&ctx, &down_out_buf, mem.slice_to_bytes(down_out_bits))

	x_buf, _ := create_buffer(&ctx, u64(max_rows * width) * 4, .Device_Local)
	route_buf, _ := create_buffer(&ctx, u64(max_rows * routed) * 4, .Device_Local)
	shared_buf, _ := create_buffer(&ctx, u64(max_rows) * 4, .Device_Local)
	residual_buf, _ := create_buffer(&ctx, u64(max_rows * width) * 4, .Device_Local)
	out_buf, _ := create_buffer(&ctx, u64(max_rows * width) * 4, .Device_Local)
	defer destroy_buffer(&ctx, &x_buf)
	defer destroy_buffer(&ctx, &route_buf)
	defer destroy_buffer(&ctx, &shared_buf)
	defer destroy_buffer(&ctx, &residual_buf)
	defer destroy_buffer(&ctx, &out_buf)

	work_sizes := [8]u64{
		u64(max_rows * width / 4) * 4,
		u64(max_rows * width / block_size) * 4,
		u64(max_rows * width / block_size) * 4,
		u64(max_rows * total * gate_splits * 2 * hidden) * 4,
		u64(max_rows * total * hidden / 4) * 4,
		u64(max_rows * total * hidden / block_size) * 4,
		u64(max_rows * total * hidden / block_size) * 4,
		u64(max_rows * total * down_splits * width) * 4,
	}
	work_offsets, work_total := fitq_slab_layout(work_sizes[:], 256)
	defer delete(work_offsets)
	work_buf, _ := create_buffer(&ctx, work_total, .Device_Local)
	defer destroy_buffer(&ctx, &work_buf)
	scratch := Fitq_Moe_Scratch {
		x               = {buffer = &x_buf, size = u64(max_rows * width) * 4},
		a_q_in          = {buffer = &work_buf, offset = work_offsets[0], size = work_sizes[0]},
		a_scales_in     = {buffer = &work_buf, offset = work_offsets[1], size = work_sizes[1]},
		a_sums_in       = {buffer = &work_buf, offset = work_offsets[2], size = work_sizes[2]},
		gate_up_out     = {buffer = &work_buf, offset = work_offsets[3], size = work_sizes[3]},
		a_q_hidden      = {buffer = &work_buf, offset = work_offsets[4], size = work_sizes[4]},
		a_scales_hidden = {buffer = &work_buf, offset = work_offsets[5], size = work_sizes[5]},
		a_sums_hidden   = {buffer = &work_buf, offset = work_offsets[6], size = work_sizes[6]},
		down_out        = {buffer = &work_buf, offset = work_offsets[7], size = work_sizes[7]},
		route_weights   = {buffer = &route_buf, size = u64(max_rows * routed) * 4},
		shared_gates    = {buffer = &shared_buf, size = u64(max_rows) * 4},
		residual        = {buffer = &residual_buf, size = u64(max_rows * width) * 4},
		output          = {buffer = &out_buf, size = u64(max_rows * width) * 4},
	}

	expert_entries := make([]Fitq_Moe_Expert, routed)
	defer delete(expert_entries)
	for e in 0 ..< routed {
		expert_entries[e] = moe_entry_for(e, cpu_experts, &weight_buf, word_offsets)
	}
	layer := Fitq_Moe_Layer {
		width             = width,
		hidden            = hidden,
		block_size        = block_size,
		experts           = expert_entries,
		shared            = moe_entry_for(routed, cpu_experts, &weight_buf, word_offsets),
		has_shared        = true,
		gate_splits       = gate_splits,
		down_splits       = down_splits,
		gate_up_in_signs  = {buffer = &gate_in_buf, size = u64(len(gate_in_bits)) * 4},
		gate_up_out_signs = {buffer = &gate_out_buf, size = u64(len(gate_out_bits)) * 4},
		down_in_signs     = {buffer = &down_in_buf, size = u64(len(down_in_bits)) * 4},
		down_out_signs    = {buffer = &down_out_buf, size = u64(len(down_out_bits)) * 4},
	}

	work := make([]f32, 2 * width + block_size)
	defer delete(work)
	sign_scratch := make([]f32, width)
	defer delete(sign_scratch)
	x_rot := make([]f32, width)
	defer delete(x_rot)
	a_q_in := make([]i8, width)
	defer delete(a_q_in)
	blocks_in := make([]quant.Fitq_A8_Block, width / block_size)
	defer delete(blocks_in)

	for rows in ([2]int{1, 3}) {
		use_residual := rows == 3
		x := make([]f32, rows * width)
		route_weights := make([]f32, rows * routed)
		shared_gates := make([]f32, rows)
		shared_weights := make([]f32, rows)
		residual := make([]f32, rows * width)
		for &value, i in x {
			value = math.sin(f32(i) * 0.13) * 2.5
		}
		for token in 0 ..< rows {
			sum: f32
			for e in 0 ..< routed {
				value := 0.5 + f32((token * 11 + e * 7) % 13) * 0.1
				route_weights[token * routed + e] = value
				sum += value
			}
			for e in 0 ..< routed {
				route_weights[token * routed + e] /= sum
			}
			dot: f32
			for i in 0 ..< width {
				gate_weight := 0.001 * f32((i * 3 + token) % 17 - 8)
				dot += gate_weight * x[token * width + i]
			}
			shared_gates[token] = dot
			shared_weights[token] = 1.0 / (1.0 + math.exp(-dot))
		}
		for &value, i in residual {
			value = math.cos(f32(i) * 0.17) * 0.75
		}

		cpu_out := make([]f32, rows * width)
		for token in 0 ..< rows {
			row := x[token * width : (token + 1) * width]
			cpu.fitq_rotate_in(x_rot, row, width, 128, gate_in_bits, sign_scratch)
			quant.fitq_quantize_a8(x_rot, a_q_in, blocks_in, block_size)
			down_unrot := make([]f32, total * width)
			defer delete(down_unrot)
			for e in 0 ..< total {
				moe_run_cpu_expert(
					down_unrot[e * width : (e + 1) * width],
					a_q_in, blocks_in, &cpu_experts[e],
					gate_out_bits, down_in_bits, down_out_bits, e,
					work, sign_scratch,
				)
			}
			for i in 0 ..< width {
				sum: f32
				for e in 0 ..< total {
					weight := shared_weights[token] if e == routed else route_weights[token * routed + e]
					sum += weight * down_unrot[e * width + i]
				}
				if use_residual {
					sum += residual[token * width + i]
				}
				cpu_out[token * width + i] = sum
			}
		}

		upload_bytes(&ctx, &x_buf, mem.slice_to_bytes(x))
		upload_bytes(&ctx, &route_buf, mem.slice_to_bytes(route_weights))
		upload_bytes(&ctx, &shared_buf, mem.slice_to_bytes(shared_gates))
		upload_bytes(&ctx, &residual_buf, mem.slice_to_bytes(residual))

		cmd, cmd_err := cmd_begin(&ctx)
		testing.expectf(t, cmd_err == .None, "cmd_begin: %s", vk_error_string(cmd_err))
		record_err := fitq_moe_record_layer(&cmd, &rt, &layer, &scratch, rows, use_residual)
		testing.expectf(t, record_err == .None, "rows=%d record: %s", rows, vk_error_string(record_err))
		testing.expectf(t, cmd_end_and_submit(&cmd) == .None, "rows=%d submit failed", rows)

		gpu_out := make([]f32, rows * width)
		defer delete(gpu_out)
		testing.expect(t, download_bytes(&ctx, &out_buf, mem.slice_to_bytes(gpu_out)) == .None)
		failures := 0
		for value, i in gpu_out {
			want := cpu_out[i]
			tol := f32(5e-2) * (1.0 + math.abs(want))
			if math.abs(value - want) > tol {
				if failures < 4 {
					testing.expectf(t, false, "rows=%d index %d: gpu=%e cpu=%e", rows, i, value, want)
				}
				failures += 1
			}
		}
		delete(x)
		delete(route_weights)
		delete(shared_gates)
		delete(shared_weights)
		delete(residual)
		delete(cpu_out)
	}
}
