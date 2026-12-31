package main

import "core:fmt"
import "core:mem"
import "../../src/quant"
import vk "../../src/vk"

MOE_WIDTH :: 2048
MOE_HIDDEN :: 512
MOE_BLOCK :: 128
MOE_ROUTED :: 8
MOE_TOTAL :: MOE_ROUTED + 1
MOE_WARMUP :: 8
MOE_ITERS :: 16
MOE_PHASES :: 5

Moe_Case :: struct {
	label:      string,
	gate_codes: [MOE_ROUTED]quant.Fitq_Code,
	down_codes: [MOE_ROUTED]quant.Fitq_Code,
	shared:     quant.Fitq_Code,
}

MOE_MIXED_CASE :: Moe_Case{
	label      = "mixed",
	gate_codes = {.FQ2, .FQ2P5, .FQ2P5, .FQ2P5, .FQ2P5, .FQ3, .FQ3, .FQ3},
	down_codes = {.FQ2, .FQ2, .FQ2P5, .FQ2P5, .FQ2P5, .FQ3, .FQ3, .FQ3},
	shared     = .FQ5,
}

MOE_FQ2P5_CASE :: Moe_Case{
	label      = "fq2p5-only",
	gate_codes = {.FQ2P5, .FQ2P5, .FQ2P5, .FQ2P5, .FQ2P5, .FQ2P5, .FQ2P5, .FQ2P5},
	down_codes = {.FQ2P5, .FQ2P5, .FQ2P5, .FQ2P5, .FQ2P5, .FQ2P5, .FQ2P5, .FQ2P5},
	shared     = .FQ5,
}

MOE_FQ3_CASE :: Moe_Case{
	label      = "fq3-only",
	gate_codes = {.FQ3, .FQ3, .FQ3, .FQ3, .FQ3, .FQ3, .FQ3, .FQ3},
	down_codes = {.FQ3, .FQ3, .FQ3, .FQ3, .FQ3, .FQ3, .FQ3, .FQ3},
	shared     = .FQ5,
}

Q3K_Block_Copy :: struct #packed {
	gate:      u32,
	up:        u32,
	down:      u32,
	slot:      u32,
	input_row: u32,
}

Q3K_Gemv_Params :: struct #packed {
	n:    u32,
	k:    u32,
	arg2: u32,
	arg3: u32,
	arg4: u32,
	arg5: u32,
}

#assert(size_of(Q3K_Gemv_Params) == 24)
#assert(size_of(Q3K_Block_Copy) == 20)

Q3K_Combine_Params :: struct #packed {
	width:           u32,
	experts:         u32,
	has_cpu_partial: u32,
	batch_cpu:       u32,
}

#assert(size_of(Q3K_Combine_Params) == 16)

@(private)
moe_bench_fill :: proc(dst: []u32, seed: u32) {
	state := seed
	for &word in dst {
		state = state * 1664525 + 1013904223
		word = state
	}
}

@(private)
moe_layout :: proc(sizes: []u64, align: u64) -> (offsets: []u64, total: u64) {
	offsets = make([]u64, len(sizes))
	for size, i in sizes {
		total = (total + align - 1) / align * align
		offsets[i] = total
		total += size
	}
	total = (total + align - 1) / align * align
	return
}

@(private)
moe_create_push_pipeline :: proc(
	ctx: ^vk.Compute_Context,
	shader_name: string,
	bindings: int,
	push_size: u32,
) -> (pipeline: vk.Compute_Pipeline, ok: bool) {
	shader, shader_err := vk.load_shader(shader_name, ctx = ctx)
	if shader_err != .None {
		fmt.printf("  %s load failed: %s\n", shader_name, vk.vk_error_string(shader_err))
		return {}, false
	}
	defer vk.destroy_shader(&shader)
	created, err := vk.create_compute_pipeline(ctx, shader, bindings, push_size, push_descriptors = true)
	if err != .None || !created.push_descriptors {
		if err == .None {
			vk.destroy_compute_pipeline(ctx, &created)
		}
		fmt.printf("  %s pipeline failed\n", shader_name)
		return {}, false
	}
	return created, true
}

@(private)
bench_fitq_moe_layer :: proc(
	ctx: ^vk.Compute_Context,
	rows: int,
	gate_splits: int,
	down_splits: int,
	mo: Moe_Case,
) {

	gate_streams: [MOE_TOTAL][]u32
	gate_s_row: [MOE_TOTAL][]f32
	down_streams: [MOE_TOTAL][]u32
	down_s_row: [MOE_TOTAL][]f32
	gate_codes_all: [MOE_TOTAL]quant.Fitq_Code
	down_codes_all: [MOE_TOTAL]quant.Fitq_Code
	gate_units: [MOE_TOTAL]f32
	down_units: [MOE_TOTAL]f32
	defer {
		for e in 0 ..< MOE_TOTAL {
			delete(gate_streams[e])
			delete(gate_s_row[e])
			delete(down_streams[e])
			delete(down_s_row[e])
		}
	}
	slab_sizes := make([dynamic]u64)
	defer delete(slab_sizes)
	gate_weight_bytes, down_weight_bytes: u64
	for e in 0 ..< MOE_TOTAL {
		code := mo.shared if e == MOE_ROUTED else mo.gate_codes[e]
		down_code := mo.shared if e == MOE_ROUTED else mo.down_codes[e]
		gate_words := (MOE_WIDTH / 16) * (2 * MOE_HIDDEN / 16) * quant.FITQ_SPECS[code].words_per_tile
		down_words := (MOE_HIDDEN / 16) * (MOE_WIDTH / 16) * quant.FITQ_SPECS[down_code].words_per_tile
		gate_streams[e] = make([]u32, gate_words)
		moe_bench_fill(gate_streams[e], 0x9E3779B9 + u32(e) * 101)
		gate_s_row[e] = make([]f32, 2 * MOE_HIDDEN)
		for row in 0 ..< 2 * MOE_HIDDEN {
			gate_s_row[e][row] = 0.04 + f32((row * 7 + e * 13) % 23) * 0.004
		}
		down_streams[e] = make([]u32, down_words)
		moe_bench_fill(down_streams[e], 0x7F4A7C15 + u32(e) * 211)
		down_s_row[e] = make([]f32, MOE_WIDTH)
		for row in 0 ..< MOE_WIDTH {
			down_s_row[e][row] = 0.03 + f32((row * 5 + e * 17) % 19) * 0.005
		}
		gate_codes_all[e] = code
		down_codes_all[e] = down_code
		gate_units[e] = quant.FITQ_SPECS[code].default_unit
		down_units[e] = quant.FITQ_SPECS[down_code].default_unit
		append(&slab_sizes, u64(gate_words) * 4)
		append(&slab_sizes, u64(2 * MOE_HIDDEN) * 4)
		append(&slab_sizes, u64(down_words) * 4)
		append(&slab_sizes, u64(MOE_WIDTH) * 4)
		gate_weight_bytes += u64(gate_words) * 4 + u64(2 * MOE_HIDDEN) * 4
		down_weight_bytes += u64(down_words) * 4 + u64(MOE_WIDTH) * 4
	}
	weight_offsets, weight_total := moe_layout(slab_sizes[:], 256)
	defer delete(weight_offsets)
	weight_slab := make([]u8, int(weight_total))
	defer delete(weight_slab)
	for e in 0 ..< MOE_TOTAL {
		part := 4 * e
		copy(weight_slab[int(weight_offsets[part]):], mem.slice_to_bytes(gate_streams[e]))
		copy(weight_slab[int(weight_offsets[part+1]):], mem.slice_to_bytes(gate_s_row[e]))
		copy(weight_slab[int(weight_offsets[part+2]):], mem.slice_to_bytes(down_streams[e]))
		copy(weight_slab[int(weight_offsets[part+3]):], mem.slice_to_bytes(down_s_row[e]))
	}
	weight_buf, _ := vk.create_buffer(ctx, weight_total, .Device_Local)
	defer vk.destroy_buffer(ctx, &weight_buf)
	vk.upload_bytes(ctx, &weight_buf, weight_slab)

	gate_in_bits := make([]u32, MOE_WIDTH / 32)
	gate_out_bits := make([]u32, MOE_TOTAL * 2 * MOE_HIDDEN / 32)
	down_in_bits := make([]u32, MOE_TOTAL * MOE_HIDDEN / 32)
	down_out_bits := make([]u32, MOE_TOTAL * MOE_WIDTH / 32)
	defer delete(gate_in_bits)
	defer delete(gate_out_bits)
	defer delete(down_in_bits)
	defer delete(down_out_bits)
	moe_bench_fill(gate_in_bits, 0x11111111)
	moe_bench_fill(gate_out_bits, 0x22222222)
	moe_bench_fill(down_in_bits, 0x33333333)
	moe_bench_fill(down_out_bits, 0x44444444)
	gate_in_buf, _ := vk.create_buffer(ctx, u64(len(gate_in_bits)) * 4, .Device_Local)
	gate_out_buf, _ := vk.create_buffer(ctx, u64(len(gate_out_bits)) * 4, .Device_Local)
	down_in_buf, _ := vk.create_buffer(ctx, u64(len(down_in_bits)) * 4, .Device_Local)
	down_out_buf, _ := vk.create_buffer(ctx, u64(len(down_out_bits)) * 4, .Device_Local)
	defer vk.destroy_buffer(ctx, &gate_in_buf)
	defer vk.destroy_buffer(ctx, &gate_out_buf)
	defer vk.destroy_buffer(ctx, &down_in_buf)
	defer vk.destroy_buffer(ctx, &down_out_buf)
	vk.upload_bytes(ctx, &gate_in_buf, mem.slice_to_bytes(gate_in_bits))
	vk.upload_bytes(ctx, &gate_out_buf, mem.slice_to_bytes(gate_out_bits))
	vk.upload_bytes(ctx, &down_in_buf, mem.slice_to_bytes(down_in_bits))
	vk.upload_bytes(ctx, &down_out_buf, mem.slice_to_bytes(down_out_bits))

	x_bytes := u64(rows * MOE_WIDTH) * 4
	route_bytes := u64(rows * MOE_ROUTED) * 4
	shared_bytes := u64(rows) * 4
	x_buf, _ := vk.create_buffer(ctx, x_bytes, .Device_Local)
	route_buf, _ := vk.create_buffer(ctx, route_bytes, .Device_Local)
	shared_buf, _ := vk.create_buffer(ctx, shared_bytes, .Device_Local)
	residual_buf, _ := vk.create_buffer(ctx, x_bytes, .Device_Local)
	out_buf, _ := vk.create_buffer(ctx, x_bytes, .Device_Local)
	defer vk.destroy_buffer(ctx, &x_buf)
	defer vk.destroy_buffer(ctx, &route_buf)
	defer vk.destroy_buffer(ctx, &shared_buf)
	defer vk.destroy_buffer(ctx, &residual_buf)
	defer vk.destroy_buffer(ctx, &out_buf)
	x_values := make([]f32, rows * MOE_WIDTH)
	route_values := make([]f32, rows * MOE_ROUTED)
	shared_values := make([]f32, rows)
	residual_values := make([]f32, rows * MOE_WIDTH)
	defer delete(x_values)
	defer delete(route_values)
	defer delete(shared_values)
	defer delete(residual_values)
	for &value, i in x_values {
		value = 1.0 if (i % 7) == 0 else 0.01
	}
	for &value, i in route_values {
		value = 0.125 + f32(i % 5) * 0.01
	}
	for &value, i in shared_values {
		value = 0.25 + f32(i) * 0.1
	}
	for &value in residual_values {
		value = 0.5
	}
	vk.upload_bytes(ctx, &x_buf, mem.slice_to_bytes(x_values))
	vk.upload_bytes(ctx, &route_buf, mem.slice_to_bytes(route_values))
	vk.upload_bytes(ctx, &shared_buf, mem.slice_to_bytes(shared_values))
	vk.upload_bytes(ctx, &residual_buf, mem.slice_to_bytes(residual_values))

	work_sizes := [8]u64{
		u64(rows * MOE_WIDTH / 4) * 4,
		u64(rows * MOE_WIDTH / MOE_BLOCK) * 4,
		u64(rows * MOE_WIDTH / MOE_BLOCK) * 4,
		u64(rows * MOE_TOTAL * gate_splits * 2 * MOE_HIDDEN) * 4,
		u64(rows * MOE_TOTAL * MOE_HIDDEN / 4) * 4,
		u64(rows * MOE_TOTAL * MOE_HIDDEN / MOE_BLOCK) * 4,
		u64(rows * MOE_TOTAL * MOE_HIDDEN / MOE_BLOCK) * 4,
		u64(rows * MOE_TOTAL * down_splits * MOE_WIDTH) * 4,
	}
	work_offsets, work_total := moe_layout(work_sizes[:], 256)
	defer delete(work_offsets)
	work_buf, _ := vk.create_buffer(ctx, work_total, .Device_Local)
	defer vk.destroy_buffer(ctx, &work_buf)
	scratch := vk.Fitq_Moe_Scratch{
		x               = {buffer = &x_buf, size = x_bytes},
		a_q_in          = {buffer = &work_buf, offset = work_offsets[0], size = work_sizes[0]},
		a_scales_in     = {buffer = &work_buf, offset = work_offsets[1], size = work_sizes[1]},
		a_sums_in       = {buffer = &work_buf, offset = work_offsets[2], size = work_sizes[2]},
		gate_up_out     = {buffer = &work_buf, offset = work_offsets[3], size = work_sizes[3]},
		a_q_hidden      = {buffer = &work_buf, offset = work_offsets[4], size = work_sizes[4]},
		a_scales_hidden = {buffer = &work_buf, offset = work_offsets[5], size = work_sizes[5]},
		a_sums_hidden   = {buffer = &work_buf, offset = work_offsets[6], size = work_sizes[6]},
		down_out        = {buffer = &work_buf, offset = work_offsets[7], size = work_sizes[7]},
		route_weights   = {buffer = &route_buf, size = route_bytes},
		shared_gates    = {buffer = &shared_buf, size = shared_bytes},
		residual        = {buffer = &residual_buf, size = x_bytes},
		output          = {buffer = &out_buf, size = x_bytes},
	}

	experts := make([]vk.Fitq_Moe_Expert, MOE_ROUTED)
	defer delete(experts)
	for e in 0 ..< MOE_ROUTED {
		part := 4 * e
		experts[e] = vk.Fitq_Moe_Expert{
			gate_code    = gate_codes_all[e],
			gate_streams = {buffer = &weight_buf, offset = weight_offsets[part], size = u64(len(gate_streams[e])) * 4},
			gate_s_row   = {buffer = &weight_buf, offset = weight_offsets[part+1], size = u64(2 * MOE_HIDDEN) * 4},
			gate_unit    = gate_units[e],
			down_code    = down_codes_all[e],
			down_streams = {buffer = &weight_buf, offset = weight_offsets[part+2], size = u64(len(down_streams[e])) * 4},
			down_s_row   = {buffer = &weight_buf, offset = weight_offsets[part+3], size = u64(MOE_WIDTH) * 4},
			down_unit    = down_units[e],
		}
	}
	shared_part := 4 * MOE_ROUTED
	shared := vk.Fitq_Moe_Expert{
		gate_code    = gate_codes_all[MOE_ROUTED],
		gate_streams = {buffer = &weight_buf, offset = weight_offsets[shared_part], size = u64(len(gate_streams[MOE_ROUTED])) * 4},
		gate_s_row   = {buffer = &weight_buf, offset = weight_offsets[shared_part+1], size = u64(2 * MOE_HIDDEN) * 4},
		gate_unit    = gate_units[MOE_ROUTED],
		down_code    = down_codes_all[MOE_ROUTED],
		down_streams = {buffer = &weight_buf, offset = weight_offsets[shared_part+2], size = u64(len(down_streams[MOE_ROUTED])) * 4},
		down_s_row   = {buffer = &weight_buf, offset = weight_offsets[shared_part+3], size = u64(MOE_WIDTH) * 4},
		down_unit    = down_units[MOE_ROUTED],
	}
	layer := vk.Fitq_Moe_Layer{
		width             = MOE_WIDTH,
		hidden            = MOE_HIDDEN,
		block_size        = MOE_BLOCK,
		experts           = experts,
		shared            = shared,
		has_shared        = true,
		gate_splits       = gate_splits,
		down_splits       = down_splits,
		gate_up_in_signs  = {buffer = &gate_in_buf, size = u64(len(gate_in_bits)) * 4},
		gate_up_out_signs = {buffer = &gate_out_buf, size = u64(len(gate_out_bits)) * 4},
		down_in_signs     = {buffer = &down_in_buf, size = u64(len(down_in_bits)) * 4},
		down_out_signs    = {buffer = &down_out_buf, size = u64(len(down_out_bits)) * 4},
	}

	rt: vk.Fitq_Runtime
	vk.fitq_runtime_init(&rt, ctx)
	defer vk.fitq_runtime_destroy(&rt, ctx)

	timed := BENCH_PASSES * MOE_ITERS
	queries, q_err := vk.create_timestamp_queries(ctx, u32(6 * timed))
	if q_err != .None || !queries.valid {
		fmt.printf("  FITQ MoE rows=%d: timestamp queries failed\n", rows)
		return
	}
	defer vk.destroy_timestamp_queries(ctx, &queries)
	cmd, cmd_err := vk.cmd_begin(ctx)
	if cmd_err != .None {
		fmt.printf("  FITQ MoE rows=%d: cmd_begin failed\n", rows)
		return
	}
	vk.cmd_reset_timestamps(&cmd, &queries)
	for _ in 0 ..< MOE_WARMUP {
		if err := vk.fitq_moe_record_layer(&cmd, &rt, &layer, &scratch, rows); err != .None {
			fmt.printf("  FITQ MoE rows=%d: record failed: %s\n", rows, vk.vk_error_string(err))
			return
		}
		vk.cmd_barrier_compute(&cmd)
	}
	for iter in 0 ..< timed {
		if err := vk.fitq_moe_record_layer(&cmd, &rt, &layer, &scratch, rows, timestamps = &queries, timestamp_base = u32(6 * iter)); err != .None {
			fmt.printf("  FITQ MoE rows=%d: record failed: %s\n", rows, vk.vk_error_string(err))
			return
		}
		vk.cmd_barrier_compute(&cmd)
	}
	if vk.cmd_end_and_submit(&cmd) != .None {
		fmt.printf("  FITQ MoE rows=%d: submit failed\n", rows)
		return
	}

	phase_samples: [MOE_PHASES][]f64
	total_samples := make([]f64, timed)
	defer delete(total_samples)
	for phase in 0 ..< MOE_PHASES {
		phase_samples[phase] = make([]f64, timed)
	}
	defer {
		for phase in 0 ..< MOE_PHASES {
			delete(phase_samples[phase])
		}
	}
	for iter in 0 ..< timed {
		base := u32(6 * iter)
		for phase in 0 ..< MOE_PHASES {
			ns, _ := vk.elapsed_ns(ctx, queries, base + u32(phase), base + u32(phase) + 1)
			phase_samples[phase][iter] = f64(ns) / 1000.0
		}
		total_ns, _ := vk.elapsed_ns(ctx, queries, base, base + 5)
		total_samples[iter] = f64(total_ns) / 1000.0
	}
	fmt.printf("  FITQ MoE %s rows=%d gate_splits=%d down_splits=%d:\n", mo.label, rows, gate_splits, down_splits)
	for phase in 0 ..< MOE_PHASES {
		us := median_f64(phase_samples[phase])
		bytes: u64
		switch phase {
		case 0:
			bytes = u64(rows * MOE_WIDTH) * 4 + u64(len(gate_in_bits) * 4) +
				u64(rows * MOE_WIDTH) + u64(rows * MOE_WIDTH / MOE_BLOCK) * 8
		case 1:
			bytes = gate_weight_bytes +
				u64(rows * MOE_TOTAL * gate_splits) * (u64(MOE_WIDTH) + u64(MOE_WIDTH / MOE_BLOCK) * 8)
		case 2:
			bytes = u64(rows * MOE_TOTAL * gate_splits * 2 * MOE_HIDDEN) * 4 +
				u64(len(gate_out_bits) * 4 + len(down_in_bits) * 4) +
				u64(rows * MOE_TOTAL) * (u64(MOE_HIDDEN) + u64(MOE_HIDDEN / MOE_BLOCK) * 8)
		case 3:
			bytes = down_weight_bytes +
				u64(rows * MOE_TOTAL * down_splits) * (u64(MOE_HIDDEN) + u64(MOE_HIDDEN / MOE_BLOCK) * 8)
		case:
			bytes = u64(rows * MOE_TOTAL * down_splits * MOE_WIDTH) * 4 +
				u64(len(down_out_bits) * 4) + u64(rows * MOE_TOTAL * MOE_WIDTH) * 4
		}
		gbs := f64(bytes) / (us * 1000.0)
		fmt.printf("    %-10s %7.2f us  %7.1f KB  %6.2f GB/s (%5.1f%% peak)\n",
			moe_phase_labels[phase], us, f64(bytes) / 1024.0, gbs, 100.0 * gbs / PEAK_VRAM_GBS)
	}
	fmt.printf("    %-10s %7.2f us\n", "total", median_f64(total_samples))
}

@(private)
bench_q3k_moe_layer :: proc(ctx: ^vk.Compute_Context) {
	block_bytes := size_of(quant.Block_Q3_K)
	gate_rows_bytes := (MOE_HIDDEN * MOE_WIDTH / 256) * block_bytes
	down_rows_bytes := (MOE_WIDTH * MOE_HIDDEN / 256) * block_bytes
	sizes := make([dynamic]u64)
	defer delete(sizes)
	for _ in 0 ..< MOE_TOTAL {
		append(&sizes, u64(gate_rows_bytes))
		append(&sizes, u64(gate_rows_bytes))
		append(&sizes, u64(down_rows_bytes))
	}
	weight_offsets, weight_total := moe_layout(sizes[:], 256)
	defer delete(weight_offsets)
	weight_slab := make([]u8, int(weight_total))
	defer delete(weight_slab)
	aux_table := make([]Q3K_Block_Copy, MOE_TOTAL)
	defer delete(aux_table)
	seed := u32(0x2468ACE1)
	for &byte in weight_slab {
		seed = seed * 1664525 + 1013904223
		byte = u8(seed >> 24)
	}
	for e in 0 ..< MOE_TOTAL {
		base := 3 * e
		aux_table[e] = Q3K_Block_Copy{
			gate      = u32(weight_offsets[base] / 16),
			up        = u32(weight_offsets[base+1] / 16),
			down      = u32(weight_offsets[base+2] / 16),
			slot      = u32(e),
			input_row = 0,
		}
	}
	weight_buf, _ := vk.create_buffer(ctx, weight_total, .Device_Local)
	defer vk.destroy_buffer(ctx, &weight_buf)
	vk.upload_bytes(ctx, &weight_buf, weight_slab)
	aux_buf, _ := vk.create_buffer(ctx, u64(len(aux_table)) * size_of(Q3K_Block_Copy), .Device_Local)
	defer vk.destroy_buffer(ctx, &aux_buf)
	vk.upload_bytes(ctx, &aux_buf, mem.slice_to_bytes(aux_table))

	x_values := make([]f32, MOE_WIDTH)
	defer delete(x_values)
	for &value, i in x_values {
		value = 1.0 if (i % 7) == 0 else 0.01
	}
	route_values := make([]f32, MOE_ROUTED)
	defer delete(route_values)
	for &value, i in route_values {
		value = 0.125 + f32(i % 5) * 0.01
	}
	shared_values := make([]f32, 1)
	defer delete(shared_values)
	shared_values[0] = 0.25
	sign_values := make([]f32, MOE_WIDTH)
	defer delete(sign_values)
	for &value in sign_values {
		value = 1.0
	}
	x_buf, _ := vk.create_buffer(ctx, u64(MOE_WIDTH) * 4, .Device_Local)
	xrot_buf, _ := vk.create_buffer(ctx, u64(MOE_WIDTH) * 4, .Device_Local)
	swiglu_buf, _ := vk.create_buffer(ctx, u64(MOE_TOTAL * MOE_HIDDEN) * 4, .Device_Local)
	down_out_buf, _ := vk.create_buffer(ctx, u64(MOE_TOTAL * MOE_WIDTH) * 4, .Device_Local)
	shared_buf, _ := vk.create_buffer(ctx, 4, .Device_Local)
	meta_buf, _ := vk.create_buffer(ctx, u64(MOE_ROUTED) * 4, .Device_Local)
	sign_buf, _ := vk.create_buffer(ctx, u64(MOE_WIDTH) * 4, .Device_Local)
	out_buf, _ := vk.create_buffer(ctx, u64(MOE_WIDTH) * 4, .Device_Local)
	defer vk.destroy_buffer(ctx, &x_buf)
	defer vk.destroy_buffer(ctx, &xrot_buf)
	defer vk.destroy_buffer(ctx, &swiglu_buf)
	defer vk.destroy_buffer(ctx, &down_out_buf)
	defer vk.destroy_buffer(ctx, &shared_buf)
	defer vk.destroy_buffer(ctx, &meta_buf)
	defer vk.destroy_buffer(ctx, &sign_buf)
	defer vk.destroy_buffer(ctx, &out_buf)
	meta_words: [MOE_ROUTED]u32
	for value, i in route_values {
		meta_words[i] = transmute(u32)value
	}
	vk.upload_bytes(ctx, &x_buf, mem.slice_to_bytes(x_values))
	vk.upload_bytes(ctx, &shared_buf, mem.slice_to_bytes(shared_values))
	vk.upload_bytes(ctx, &meta_buf, mem.slice_to_bytes(meta_words[:]))
	vk.upload_bytes(ctx, &sign_buf, mem.slice_to_bytes(sign_values))

	gate_pipe, gate_ok := moe_create_push_pipeline(ctx, "gemv_expert_q3_k_gate_up.spv", 4, size_of(Q3K_Gemv_Params))
	if !gate_ok { return }
	defer vk.destroy_compute_pipeline(ctx, &gate_pipe)
	down_pipe, down_ok := moe_create_push_pipeline(ctx, "gemv_expert_q3_k_down.spv", 4, size_of(Q3K_Gemv_Params))
	if !down_ok { return }
	defer vk.destroy_compute_pipeline(ctx, &down_pipe)
	ham_pipe, ham_ok := moe_create_push_pipeline(ctx, "hadamard_block.spv", 3, size_of(vk.Hadamard_Params))
	if !ham_ok { return }
	defer vk.destroy_compute_pipeline(ctx, &ham_pipe)
	combine_pipe, combine_ok := moe_create_push_pipeline(ctx, "moe_combine.spv", 6, size_of(Q3K_Combine_Params))
	if !combine_ok { return }
	defer vk.destroy_compute_pipeline(ctx, &combine_pipe)

	gate_groups, gate_lanes_log2 := ggml_gemv_plan(MOE_HIDDEN, MOE_WIDTH, 32)
	down_groups, down_lanes_log2 := ggml_gemv_plan(MOE_WIDTH, MOE_HIDDEN, 32)
	gate_params := Q3K_Gemv_Params{n = MOE_HIDDEN, k = MOE_WIDTH, arg2 = 0, arg3 = MOE_HIDDEN, arg4 = gate_lanes_log2, arg5 = 0}
	down_params := Q3K_Gemv_Params{n = MOE_WIDTH, k = MOE_HIDDEN, arg2 = 0, arg3 = MOE_HIDDEN, arg4 = down_lanes_log2, arg5 = MOE_WIDTH}
	ham_in_params := vk.Hadamard_Params{rows = 1, width = MOE_WIDTH, block_size = MOE_BLOCK, sign_mode = 0}
	ham_sw_params := vk.Hadamard_Params{rows = MOE_TOTAL, width = MOE_HIDDEN, block_size = MOE_BLOCK, sign_mode = 0}
	combine_params := Q3K_Combine_Params{width = MOE_WIDTH, experts = MOE_ROUTED}
	gate_ranges := [4]vk.Buffer_Range{
		{buffer = &weight_buf}, {buffer = &xrot_buf}, {buffer = &swiglu_buf}, {buffer = &aux_buf},
	}
	down_ranges := [4]vk.Buffer_Range{
		{buffer = &weight_buf}, {buffer = &swiglu_buf}, {buffer = &down_out_buf}, {buffer = &aux_buf},
	}
	ham_in_ranges := [3]vk.Buffer_Range{
		{buffer = &x_buf}, {buffer = &xrot_buf}, {buffer = &sign_buf},
	}
	ham_sw_ranges := [3]vk.Buffer_Range{
		{buffer = &swiglu_buf}, {buffer = &swiglu_buf}, {buffer = &sign_buf},
	}
	combine_ranges := [6]vk.Buffer_Range{
		{buffer = &down_out_buf},
		{buffer = &meta_buf},
		{buffer = &down_out_buf, offset = u64(MOE_ROUTED * MOE_WIDTH) * 4, size = u64(MOE_WIDTH) * 4},
		{buffer = &shared_buf},
		{buffer = &out_buf},
		{buffer = &out_buf},
	}
	record_q3k_layer :: proc(
		command: ^vk.Command,
		pipes: [4]^vk.Compute_Pipeline,
		gate_params: ^Q3K_Gemv_Params, down_params: ^Q3K_Gemv_Params,
		ham_in_params: ^vk.Hadamard_Params, ham_sw_params: ^vk.Hadamard_Params,
		combine_params: ^Q3K_Combine_Params,
		gate_ranges: []vk.Buffer_Range, down_ranges: []vk.Buffer_Range,
		ham_in_ranges: []vk.Buffer_Range, ham_sw_ranges: []vk.Buffer_Range,
		combine_ranges: []vk.Buffer_Range,
		gate_groups, gate_count: u32, down_groups: u32,
		timestamps: ^vk.Timestamp_Queries, base: u32,
	) {
		if timestamps != nil { vk.cmd_write_timestamp(command, timestamps, base) }
		vk.cmd_bind_pipeline(command, pipes[2])
		vk.cmd_push_descriptor_ranges(command, pipes[2], ham_in_ranges)
		vk.cmd_push_constants(command, pipes[2], ham_in_params, size_of(ham_in_params^))
		vk.cmd_dispatch(command, MOE_WIDTH / MOE_BLOCK)
		vk.cmd_barrier_compute(command)
		if timestamps != nil { vk.cmd_write_timestamp(command, timestamps, base + 1) }
		vk.cmd_bind_pipeline(command, pipes[0])
		vk.cmd_push_descriptor_ranges(command, pipes[0], gate_ranges)
		vk.cmd_push_constants(command, pipes[0], gate_params, size_of(gate_params^))
		vk.cmd_dispatch(command, gate_groups, gate_count)
		vk.cmd_barrier_compute(command)
		if timestamps != nil { vk.cmd_write_timestamp(command, timestamps, base + 2) }
		vk.cmd_bind_pipeline(command, pipes[2])
		vk.cmd_push_descriptor_ranges(command, pipes[2], ham_sw_ranges)
		vk.cmd_push_constants(command, pipes[2], ham_sw_params, size_of(ham_sw_params^))
		vk.cmd_dispatch(command, MOE_HIDDEN / MOE_BLOCK, MOE_TOTAL)
		vk.cmd_barrier_compute(command)
		if timestamps != nil { vk.cmd_write_timestamp(command, timestamps, base + 3) }
		vk.cmd_bind_pipeline(command, pipes[1])
		vk.cmd_push_descriptor_ranges(command, pipes[1], down_ranges)
		vk.cmd_push_constants(command, pipes[1], down_params, size_of(down_params^))
		vk.cmd_dispatch(command, down_groups, gate_count)
		vk.cmd_barrier_compute(command)
		if timestamps != nil { vk.cmd_write_timestamp(command, timestamps, base + 4) }
		vk.cmd_bind_pipeline(command, pipes[3])
		vk.cmd_push_descriptor_ranges(command, pipes[3], combine_ranges)
		vk.cmd_push_constants(command, pipes[3], combine_params, size_of(combine_params^))
		vk.cmd_dispatch(command, MOE_WIDTH / 64)
		if timestamps != nil { vk.cmd_write_timestamp(command, timestamps, base + 5) }
		vk.cmd_barrier_compute(command)
	}
	pipes := [4]^vk.Compute_Pipeline{&gate_pipe, &down_pipe, &ham_pipe, &combine_pipe}

	timed := BENCH_PASSES * MOE_ITERS
	queries, q_err := vk.create_timestamp_queries(ctx, u32(6 * timed))
	if q_err != .None || !queries.valid {
		fmt.printf("  Q3_K MoE: timestamp queries failed\n")
		return
	}
	defer vk.destroy_timestamp_queries(ctx, &queries)
	cmd, cmd_err := vk.cmd_begin(ctx)
	if cmd_err != .None {
		fmt.printf("  Q3_K MoE: cmd_begin failed\n")
		return
	}
	vk.cmd_reset_timestamps(&cmd, &queries)
	for _ in 0 ..< MOE_WARMUP {
		record_q3k_layer(&cmd, pipes, &gate_params, &down_params, &ham_in_params, &ham_sw_params, &combine_params,
			gate_ranges[:], down_ranges[:], ham_in_ranges[:], ham_sw_ranges[:], combine_ranges[:],
			gate_groups, MOE_TOTAL, down_groups, nil, 0)
	}
	for iter in 0 ..< timed {
		record_q3k_layer(&cmd, pipes, &gate_params, &down_params, &ham_in_params, &ham_sw_params, &combine_params,
			gate_ranges[:], down_ranges[:], ham_in_ranges[:], ham_sw_ranges[:], combine_ranges[:],
			gate_groups, MOE_TOTAL, down_groups, &queries, u32(6 * iter))
	}
	if vk.cmd_end_and_submit(&cmd) != .None {
		fmt.printf("  Q3_K MoE: submit failed\n")
		return
	}
	phase_samples: [MOE_PHASES][]f64
	total_samples := make([]f64, timed)
	defer delete(total_samples)
	for phase in 0 ..< MOE_PHASES {
		phase_samples[phase] = make([]f64, timed)
	}
	defer {
		for phase in 0 ..< MOE_PHASES {
			delete(phase_samples[phase])
		}
	}
	for iter in 0 ..< timed {
		base := u32(6 * iter)
		for phase in 0 ..< MOE_PHASES {
			ns, _ := vk.elapsed_ns(ctx, queries, base + u32(phase), base + u32(phase) + 1)
			phase_samples[phase][iter] = f64(ns) / 1000.0
		}
		total_ns, _ := vk.elapsed_ns(ctx, queries, base, base + 5)
		total_samples[iter] = f64(total_ns) / 1000.0
	}
	q3k_gate_bytes := u64(MOE_TOTAL) * u64(2 * gate_rows_bytes)
	q3k_down_bytes := u64(MOE_TOTAL) * u64(down_rows_bytes)
	labels := [MOE_PHASES]string{"hadamard", "gate_up", "hadamard", "down", "combine"}
	fmt.printf("  Q3_K MoE (gemv_expert_*):\n")
	for phase in 0 ..< MOE_PHASES {
		us := median_f64(phase_samples[phase])
		switch phase {
		case 1:
			gbs := f64(q3k_gate_bytes) / (us * 1000.0)
			fmt.printf("    %-10s %7.2f us  %6.2f GB/s (%5.1f%% peak)\n", labels[phase], us, gbs, 100.0 * gbs / PEAK_VRAM_GBS)
		case 3:
			gbs := f64(q3k_down_bytes) / (us * 1000.0)
			fmt.printf("    %-10s %7.2f us  %6.2f GB/s (%5.1f%% peak)\n", labels[phase], us, gbs, 100.0 * gbs / PEAK_VRAM_GBS)
		case:
			fmt.printf("    %-10s %7.2f us\n", labels[phase], us)
		}
	}
	fmt.printf("    %-10s %7.2f us\n", "total", median_f64(total_samples))
}

@(private)
moe_phase_labels := [MOE_PHASES]string{"rotate+a8", "gate_up", "swiglu+a8", "down", "combine"}
