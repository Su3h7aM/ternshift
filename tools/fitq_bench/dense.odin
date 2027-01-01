package main

import "core:fmt"
import "core:mem"
import "core:slice"
import quant "../../src/quant"
import vk "../../src/vk"

DENSE_WARMUP :: 16
DENSE_PASSES :: 5

DENSE_WIDTH :: 2048
DENSE_HC_STREAMS :: 4
DENSE_HC_HIDDEN :: 8192
DENSE_HC_LOW_RANK :: 256

Dense_Record_Proc :: #type proc(
	ctx: ^vk.Compute_Context,
	command: ^vk.Command,
	data: rawptr,
) -> bool

Dense_Code_Count :: struct {
	code:  quant.Fitq_Code,
	count: int,
}

Dense_Attn_Out_Count :: struct {
	code:  quant.Fitq_Code,
	plain8: bool,
	count: int,
}

DENSE_GDN_IN_COUNTS := [?]Dense_Code_Count {
	{.FQ4, 7},
	{.FQ4P5, 15},
	{.FQ5, 7},
	{.FQ5P5, 1},
}

DENSE_GDN_OUT_COUNTS := [?]Dense_Code_Count {
	{.FQ4P5, 1},
	{.FQ5, 8},
	{.FQ5P5, 11},
	{.FQ6, 10},
}

DENSE_ATTN_IN_COUNTS := [?]Dense_Code_Count {
	{.FQ4P5, 3},
	{.FQ5, 3},
	{.FQ5P5, 3},
	{.FQ6, 1},
}

DENSE_ATTN_OUT_COUNTS := [?]Dense_Attn_Out_Count {
	{code = .FQ6, plain8 = true, count = 4},
	{code = .FQ5, plain8 = false, count = 1},
	{code = .FQ6, plain8 = false, count = 5},
}

dense_range :: proc(buffer: ^vk.Buffer) -> vk.Buffer_Range {
	return vk.Buffer_Range{buffer = buffer}
}

dense_device_buffer :: proc(
	ctx: ^vk.Compute_Context,
	bytes: int,
	fill: u8,
) -> vk.Buffer {
	staging := make([]u8, bytes)
	defer delete(staging)
	mem.set(raw_data(staging), fill, bytes)
	buffer, _ := vk.create_buffer(ctx, u64(bytes), .Device_Local)
	vk.upload_bytes(ctx, &buffer, staging)
	return buffer
}

dense_f32_buffer :: proc(
	ctx: ^vk.Compute_Context,
	values: []f32,
	value: f32,
) -> vk.Buffer {
	for &entry in values {
		entry = value
	}
	buffer, _ := vk.create_buffer(ctx, u64(len(values) * 4), .Device_Local)
	vk.upload_bytes(ctx, &buffer, mem.slice_to_bytes(values))
	return buffer
}

dense_scratch :: proc(ctx: ^vk.Compute_Context, bytes: int) -> vk.Buffer {
	buffer, _ := vk.create_buffer(ctx, u64(bytes), .Device_Local)
	return buffer
}

DENSE_COLD_BUDGET :: 8 * 1024 * 1024

dense_copies :: proc(bytes: int) -> int {
	if bytes >= 16 * 1024 * 1024 {
		return 1
	}
	copies := (DENSE_COLD_BUDGET + max(bytes, 1) - 1) / max(bytes, 1)
	if copies < 2 {
		return 2
	}
	if copies > 8 {
		return 8
	}
	return copies
}

dense_weight_buffer :: proc(ctx: ^vk.Compute_Context, bytes: int, fill: u8) -> vk.Buffer {
	total := bytes * dense_copies(bytes)
	staging := make([]u8, total)
	defer delete(staging)
	mem.set(raw_data(staging), fill, total)
	buffer, _ := vk.create_buffer(ctx, u64(total), .Device_Local)
	vk.upload_bytes(ctx, &buffer, staging)
	return buffer
}

dense_cycle_range :: proc(buffer: ^vk.Buffer, bytes: int, index: u32) -> vk.Buffer_Range {
	copies := u32(dense_copies(bytes))
	return vk.Buffer_Range {
		buffer = buffer,
		offset = u64(index % copies) * u64(bytes),
		size   = u64(bytes),
	}
}

dense_bench_record :: proc(
	ctx: ^vk.Compute_Context,
	iters: int,
	record: Dense_Record_Proc,
	data: rawptr,
) -> (
	us: f64,
	ok: bool,
) {
	queries, query_err := vk.create_timestamp_queries(ctx, u32(2 * DENSE_PASSES))
	if query_err != .None || !queries.valid {
		return 0, false
	}
	defer vk.destroy_timestamp_queries(ctx, &queries)

	command, command_err := vk.cmd_begin(ctx)
	if command_err != .None {
		return 0, false
	}
	vk.cmd_reset_timestamps(&command, &queries)
	for _ in 0 ..< DENSE_WARMUP {
		if !record(ctx, &command, data) {
			return 0, false
		}
	}
	for pass in 0 ..< DENSE_PASSES {
		vk.cmd_write_timestamp(&command, &queries, u32(2 * pass))
		for _ in 0 ..< iters {
			if !record(ctx, &command, data) {
				return 0, false
			}
		}
		vk.cmd_write_timestamp(&command, &queries, u32(2 * pass + 1))
	}
	if vk.cmd_end_and_submit(&command) != .None {
		return 0, false
	}
	samples: [DENSE_PASSES]f64
	for pass in 0 ..< DENSE_PASSES {
		ns, elapsed_err := vk.elapsed_ns(ctx, queries, u32(2 * pass), u32(2 * pass + 1))
		if elapsed_err != .None {
			return 0, false
		}
		samples[pass] = f64(ns) / f64(iters) / 1000.0
	}
	slice.sort(samples[:])
	return samples[DENSE_PASSES / 2], true
}

Dense_Fitq_Matrix :: struct {
	code:          quant.Fitq_Code,
	n:             int,
	k:             int,
	unit:          f32,
	centre:        f32,
	streams_bytes: int,
	s_row_bytes:   int,
	streams_buf:   vk.Buffer,
	s_row_buf:     vk.Buffer,
}

dense_fitq_matrix_create :: proc(
	ctx: ^vk.Compute_Context,
	code: quant.Fitq_Code,
	n, k: int,
) -> Dense_Fitq_Matrix {
	spec := quant.FITQ_SPECS[code]
	n_tiles := n / quant.FITQ_TILE_SIDE
	k_tiles := k / quant.FITQ_TILE_SIDE
	streams := k_tiles * n_tiles * spec.words_per_tile
	s_row_values := make([]f32, n)
	defer delete(s_row_values)
	m := Dense_Fitq_Matrix {
		code   = code,
		n      = n,
		k      = k,
		unit   = spec.default_unit,
		centre = spec.centre,
	}
	m.streams_bytes = streams * 4
	m.s_row_bytes = len(s_row_values) * 4
	m.streams_buf = dense_weight_buffer(ctx, m.streams_bytes, 0x38)
	m.s_row_buf, _ = vk.create_buffer(ctx, u64(m.s_row_bytes * dense_copies(m.s_row_bytes)), .Device_Local)
	s_row_staging := make([]u8, m.s_row_bytes * dense_copies(m.s_row_bytes))
	defer delete(s_row_staging)
	mem.set(raw_data(s_row_staging), 0x3D, len(s_row_staging))
	vk.upload_bytes(ctx, &m.s_row_buf, s_row_staging)
	return m
}

dense_fitq_matrix_destroy :: proc(ctx: ^vk.Compute_Context, m: ^Dense_Fitq_Matrix) {
	vk.destroy_buffer(ctx, &m.streams_buf)
	vk.destroy_buffer(ctx, &m.s_row_buf)
}

dense_fitq_matrix_desc :: proc(m: ^Dense_Fitq_Matrix, index: u32 = 0) -> vk.Fitq_Dense_Matrix {
	return vk.Fitq_Dense_Matrix {
		code    = m.code,
		n       = m.n,
		k       = m.k,
		unit    = m.unit,
		centre  = m.centre,
		streams = dense_cycle_range(&m.streams_buf, m.streams_bytes, index),
		s_row   = dense_cycle_range(&m.s_row_buf, m.s_row_bytes, index),
	}
}

Dense_Fitq_GDN_In_State :: struct {
	rt:     ^vk.Fitq_Dense_Runtime,
	params: vk.Fitq_Dense_GDN_In_Params,
	qkv:    ^Dense_Fitq_Matrix,
	z:      ^Dense_Fitq_Matrix,
	step:   u32,
}

dense_record_fitq_gdn_in :: proc(ctx: ^vk.Compute_Context, command: ^vk.Command, data: rawptr) -> bool {
	state := cast(^Dense_Fitq_GDN_In_State)data
	params := state.params
	params.qkv.mat = dense_fitq_matrix_desc(state.qkv, state.step)
	params.z.mat = dense_fitq_matrix_desc(state.z, state.step)
	state.step += 1
	return vk.cmd_fitq_dense_gdn_in(command, state.rt, params) == .None
}

dense_bench_fitq_gdn_in :: proc(
	ctx: ^vk.Compute_Context,
	rt: ^vk.Fitq_Dense_Runtime,
	code: quant.Fitq_Code,
) -> (
	us: f64,
	ok: bool,
) {
	qkv := dense_fitq_matrix_create(ctx, code, 8192, DENSE_WIDTH)
	defer dense_fitq_matrix_destroy(ctx, &qkv)
	z := dense_fitq_matrix_create(ctx, code, 4096, DENSE_WIDTH)
	defer dense_fitq_matrix_destroy(ctx, &z)
	x := dense_f32_buffer(ctx, make([]f32, DENSE_WIDTH), 0.1)
	defer vk.destroy_buffer(ctx, &x)
	in_signs := dense_device_buffer(ctx, (DENSE_WIDTH / 32) * 4, 0xA5)
	defer vk.destroy_buffer(ctx, &in_signs)
	qkv_out_signs := dense_device_buffer(ctx, (8192 / 32) * 4, 0x5A)
	defer vk.destroy_buffer(ctx, &qkv_out_signs)
	z_out_signs := dense_device_buffer(ctx, (4096 / 32) * 4, 0x5A)
	defer vk.destroy_buffer(ctx, &z_out_signs)
	a_q := dense_scratch(ctx, DENSE_WIDTH)
	a_scales := dense_scratch(ctx, (DENSE_WIDTH / 128) * 4)
	a_sums := dense_scratch(ctx, (DENSE_WIDTH / 128) * 4)
	qkv_raw := dense_scratch(ctx, 8192 * 4)
	qkv_out := dense_scratch(ctx, 8192 * 4)
	z_raw := dense_scratch(ctx, 4096 * 4)
	z_out := dense_scratch(ctx, 4096 * 4)
	defer vk.destroy_buffer(ctx, &a_q)
	defer vk.destroy_buffer(ctx, &a_scales)
	defer vk.destroy_buffer(ctx, &a_sums)
	defer vk.destroy_buffer(ctx, &qkv_raw)
	defer vk.destroy_buffer(ctx, &qkv_out)
	defer vk.destroy_buffer(ctx, &z_raw)
	defer vk.destroy_buffer(ctx, &z_out)
	state := Dense_Fitq_GDN_In_State {
		rt = rt,
		qkv = &qkv,
		z = &z,
		params = {
			width       = DENSE_WIDTH,
			qk_dim      = 2048,
			v_dim       = 4096,
			num_k_heads = 16,
			v_per_k     = 2,
			head_dim    = 128,
			x           = dense_range(&x),
			in_signs    = dense_range(&in_signs),
			a_q         = dense_range(&a_q),
			a_scales    = dense_range(&a_scales),
			a_sums      = dense_range(&a_sums),
			qkv = {
				mat = dense_fitq_matrix_desc(&qkv),
				raw = dense_range(&qkv_raw),
				out = dense_range(&qkv_out),
				out_signs = dense_range(&qkv_out_signs),
				scale = 1.0,
			},
			z = {
				mat = dense_fitq_matrix_desc(&z),
				raw = dense_range(&z_raw),
				out = dense_range(&z_out),
				out_signs = dense_range(&z_out_signs),
				scale = 1.0,
			},
		},
	}
	return dense_bench_record(ctx, 16, dense_record_fitq_gdn_in, &state)
}

Dense_Fitq_GDN_Out_State :: struct {
	rt:     ^vk.Fitq_Dense_Runtime,
	params: vk.Fitq_Dense_GDN_Out_Params,
	proj:   ^Dense_Fitq_Matrix,
	step:   u32,
}

dense_record_fitq_gdn_out :: proc(ctx: ^vk.Compute_Context, command: ^vk.Command, data: rawptr) -> bool {
	state := cast(^Dense_Fitq_GDN_Out_State)data
	params := state.params
	params.proj.mat = dense_fitq_matrix_desc(state.proj, state.step)
	state.step += 1
	return vk.cmd_fitq_dense_gdn_out(command, state.rt, params) == .None
}

dense_bench_fitq_gdn_out :: proc(
	ctx: ^vk.Compute_Context,
	rt: ^vk.Fitq_Dense_Runtime,
	code: quant.Fitq_Code,
) -> (
	us: f64,
	ok: bool,
) {
	proj := dense_fitq_matrix_create(ctx, code, 2048, 4096)
	defer dense_fitq_matrix_destroy(ctx, &proj)
	x := dense_f32_buffer(ctx, make([]f32, 4096), 0.1)
	defer vk.destroy_buffer(ctx, &x)
	in_signs := dense_device_buffer(ctx, (4096 / 32) * 4, 0xA5)
	defer vk.destroy_buffer(ctx, &in_signs)
	out_signs := dense_device_buffer(ctx, (2048 / 32) * 4, 0x5A)
	defer vk.destroy_buffer(ctx, &out_signs)
	a_q := dense_scratch(ctx, 4096)
	a_scales := dense_scratch(ctx, (4096 / 128) * 4)
	a_sums := dense_scratch(ctx, (4096 / 128) * 4)
	raw := dense_scratch(ctx, 2048 * 4)
	out := dense_scratch(ctx, 2048 * 4)
	defer vk.destroy_buffer(ctx, &a_q)
	defer vk.destroy_buffer(ctx, &a_scales)
	defer vk.destroy_buffer(ctx, &a_sums)
	defer vk.destroy_buffer(ctx, &raw)
	defer vk.destroy_buffer(ctx, &out)
	state := Dense_Fitq_GDN_Out_State {
		rt = rt,
		proj = &proj,
		params = {
			width       = 2048,
			v_dim       = 4096,
			num_k_heads = 16,
			v_per_k     = 2,
			head_dim    = 128,
			x           = dense_range(&x),
			in_signs    = dense_range(&in_signs),
			a_q         = dense_range(&a_q),
			a_scales    = dense_range(&a_scales),
			a_sums      = dense_range(&a_sums),
			proj = {
				mat = dense_fitq_matrix_desc(&proj),
				raw = dense_range(&raw),
				out = dense_range(&out),
				out_signs = dense_range(&out_signs),
				scale = 1.0,
			},
		},
	}
	return dense_bench_record(ctx, 16, dense_record_fitq_gdn_out, &state)
}

Dense_Fitq_Attn_In_State :: struct {
	rt:     ^vk.Fitq_Dense_Runtime,
	params: vk.Fitq_Dense_Attention_In_Params,
	mats:   ^[4]Dense_Fitq_Matrix,
	step:   u32,
}

dense_record_fitq_attn_in :: proc(ctx: ^vk.Compute_Context, command: ^vk.Command, data: rawptr) -> bool {
	state := cast(^Dense_Fitq_Attn_In_State)data
	params := state.params
	for &projection, index in params.projections {
		projection.mat = dense_fitq_matrix_desc(&state.mats[index], state.step)
	}
	state.step += 1
	return vk.cmd_fitq_dense_attention_in(command, state.rt, params) == .None
}

dense_bench_fitq_attn_in :: proc(
	ctx: ^vk.Compute_Context,
	rt: ^vk.Fitq_Dense_Runtime,
	code: quant.Fitq_Code,
) -> (
	us: f64,
	ok: bool,
) {
	rows := [4]int{8192, 512, 512, 640}
	matrices: [4]Dense_Fitq_Matrix
	for row, index in rows {
		matrices[index] = dense_fitq_matrix_create(ctx, code, row, DENSE_WIDTH)
	}
	defer for &m in matrices { dense_fitq_matrix_destroy(ctx, &m) }
	x := dense_f32_buffer(ctx, make([]f32, DENSE_WIDTH), 0.1)
	defer vk.destroy_buffer(ctx, &x)
	in_signs := dense_device_buffer(ctx, (DENSE_WIDTH / 32) * 4, 0xA5)
	defer vk.destroy_buffer(ctx, &in_signs)
	a_q := dense_scratch(ctx, DENSE_WIDTH)
	a_scales := dense_scratch(ctx, (DENSE_WIDTH / 128) * 4)
	a_sums := dense_scratch(ctx, (DENSE_WIDTH / 128) * 4)
	defer vk.destroy_buffer(ctx, &a_q)
	defer vk.destroy_buffer(ctx, &a_scales)
	defer vk.destroy_buffer(ctx, &a_sums)
	raw_bufs, out_bufs, sign_bufs: [4]vk.Buffer
	defer for &buffer in raw_bufs { vk.destroy_buffer(ctx, &buffer) }
	defer for &buffer in out_bufs { vk.destroy_buffer(ctx, &buffer) }
	defer for &buffer in sign_bufs { vk.destroy_buffer(ctx, &buffer) }
	projections: [4]vk.Fitq_Dense_Projection
	for row, index in rows {
		raw_bufs[index] = dense_scratch(ctx, row * 4)
		out_bufs[index] = dense_scratch(ctx, row * 4)
		sign_bufs[index] = dense_device_buffer(ctx, (row / 32) * 4, 0x5A)
		projections[index] = vk.Fitq_Dense_Projection {
			mat = dense_fitq_matrix_desc(&matrices[index]),
			raw = dense_range(&raw_bufs[index]),
			out = dense_range(&out_bufs[index]),
			out_signs = dense_range(&sign_bufs[index]),
			scale = 1.0,
		}
	}
	state := Dense_Fitq_Attn_In_State {
		rt = rt,
		mats = &matrices,
		params = {
			width       = DENSE_WIDTH,
			x           = dense_range(&x),
			in_signs    = dense_range(&in_signs),
			a_q         = dense_range(&a_q),
			a_scales    = dense_range(&a_scales),
			a_sums      = dense_range(&a_sums),
			projections = projections[:],
		},
	}
	return dense_bench_record(ctx, 16, dense_record_fitq_attn_in, &state)
}

Dense_Fitq_Attn_Out_State :: struct {
	rt:           ^vk.Fitq_Dense_Runtime,
	params:       vk.Fitq_Dense_Attention_Out_Params,
	mat:          ^Dense_Fitq_Matrix,
	weight_buf:   ^vk.Buffer,
	weight_bytes: int,
	step:         u32,
}

dense_record_fitq_attn_out :: proc(ctx: ^vk.Compute_Context, command: ^vk.Command, data: rawptr) -> bool {
	state := cast(^Dense_Fitq_Attn_Out_State)data
	params := state.params
	if state.mat != nil {
		params.proj.mat = dense_fitq_matrix_desc(state.mat, state.step)
	} else {
		params.proj.weights = dense_cycle_range(state.weight_buf, state.weight_bytes, state.step)
	}
	state.step += 1
	return vk.cmd_fitq_dense_attention_out(command, state.rt, params) == .None
}

dense_bench_fitq_attn_out :: proc(
	ctx: ^vk.Compute_Context,
	rt: ^vk.Fitq_Dense_Runtime,
	code: quant.Fitq_Code,
	plain8: bool,
) -> (
	us: f64,
	ok: bool,
) {
	x := dense_f32_buffer(ctx, make([]f32, 4096), 0.1)
	defer vk.destroy_buffer(ctx, &x)
	in_signs := dense_device_buffer(ctx, (4096 / 32) * 4, 0xA5)
	defer vk.destroy_buffer(ctx, &in_signs)
	out_signs := dense_device_buffer(ctx, (2048 / 32) * 4, 0x5A)
	defer vk.destroy_buffer(ctx, &out_signs)
	raw := dense_scratch(ctx, 2048 * 4)
	out := dense_scratch(ctx, 2048 * 4)
	defer vk.destroy_buffer(ctx, &raw)
	defer vk.destroy_buffer(ctx, &out)

	proj := vk.Fitq_Dense_Projection {
		raw = dense_range(&raw),
		out = dense_range(&out),
		out_signs = dense_range(&out_signs),
		scale = 1.0,
	}
	a_q := dense_scratch(ctx, 4096)
	a_scales := dense_scratch(ctx, (4096 / 128) * 4)
	a_sums := dense_scratch(ctx, (4096 / 128) * 4)
	x_rot := dense_scratch(ctx, 4096 * 4)
	defer vk.destroy_buffer(ctx, &a_q)
	defer vk.destroy_buffer(ctx, &a_scales)
	defer vk.destroy_buffer(ctx, &a_sums)
	defer vk.destroy_buffer(ctx, &x_rot)
	if plain8 {
		weights := dense_weight_buffer(ctx, 2048 * 4096, 0x80)
		scales_values := make([]f32, 2048)
		defer delete(scales_values)
		scales := dense_f32_buffer(ctx, scales_values, 0.03)
		defer vk.destroy_buffer(ctx, &weights)
		defer vk.destroy_buffer(ctx, &scales)
		proj.plain8 = true
		proj.weights = dense_range(&weights)
		proj.scales = dense_range(&scales)
		proj.mat = vk.Fitq_Dense_Matrix {
			code = .FQ6, n = 2048, k = 4096, unit = 0.0, centre = 0.0,
			streams = dense_range(&weights), s_row = dense_range(&scales),
		}
		state := Dense_Fitq_Attn_Out_State {
			rt = rt,
			weight_buf = &weights,
			weight_bytes = 2048 * 4096,
			params = {
				input_dim = 4096,
				x = dense_range(&x),
				in_signs = dense_range(&in_signs),
				a_q = dense_range(&a_q),
				a_scales = dense_range(&a_scales),
				a_sums = dense_range(&a_sums),
				x_rot = dense_range(&x_rot),
				proj = proj,
			},
		}
		return dense_bench_record(ctx, 16, dense_record_fitq_attn_out, &state)
	}
	mat := dense_fitq_matrix_create(ctx, code, 2048, 4096)
	defer dense_fitq_matrix_destroy(ctx, &mat)
	proj.mat = dense_fitq_matrix_desc(&mat)
	state := Dense_Fitq_Attn_Out_State {
		rt = rt,
		mat = &mat,
		params = {
			input_dim = 4096,
			x = dense_range(&x),
			in_signs = dense_range(&in_signs),
			a_q = dense_range(&a_q),
			a_scales = dense_range(&a_scales),
			a_sums = dense_range(&a_sums),
			x_rot = dense_range(&x_rot),
			proj = proj,
		},
	}
	return dense_bench_record(ctx, 16, dense_record_fitq_attn_out, &state)
}

Dense_Fitq_Head_State :: struct {
	rt:     ^vk.Fitq_Dense_Runtime,
	params: vk.Fitq_Dense_Head_Params,
	mat:    ^Dense_Fitq_Matrix,
	step:   u32,
}

dense_record_fitq_head :: proc(ctx: ^vk.Compute_Context, command: ^vk.Command, data: rawptr) -> bool {
	state := cast(^Dense_Fitq_Head_State)data
	params := state.params
	params.proj = dense_fitq_matrix_desc(state.mat, state.step)
	state.step += 1
	return vk.cmd_fitq_dense_head(command, state.rt, params) == .None
}

dense_bench_fitq_head :: proc(
	ctx: ^vk.Compute_Context,
	rt: ^vk.Fitq_Dense_Runtime,
	code: quant.Fitq_Code,
) -> (
	us: f64,
	ok: bool,
) {
	mat := dense_fitq_matrix_create(ctx, code, 248320, DENSE_WIDTH)
	defer dense_fitq_matrix_destroy(ctx, &mat)
	x := dense_f32_buffer(ctx, make([]f32, DENSE_WIDTH), 0.1)
	defer vk.destroy_buffer(ctx, &x)
	in_signs := dense_device_buffer(ctx, (DENSE_WIDTH / 32) * 4, 0xA5)
	defer vk.destroy_buffer(ctx, &in_signs)
	a_q := dense_scratch(ctx, DENSE_WIDTH)
	a_scales := dense_scratch(ctx, (DENSE_WIDTH / 128) * 4)
	a_sums := dense_scratch(ctx, (DENSE_WIDTH / 128) * 4)
	out := dense_scratch(ctx, 248320 * 4)
	defer vk.destroy_buffer(ctx, &a_q)
	defer vk.destroy_buffer(ctx, &a_scales)
	defer vk.destroy_buffer(ctx, &a_sums)
	defer vk.destroy_buffer(ctx, &out)
	state := Dense_Fitq_Head_State {
		rt = rt,
		mat = &mat,
		params = {
			width = DENSE_WIDTH,
			x = dense_range(&x),
			in_signs = dense_range(&in_signs),
			a_q = dense_range(&a_q),
			a_scales = dense_range(&a_scales),
			a_sums = dense_range(&a_sums),
			proj = dense_fitq_matrix_desc(&mat),
			out = dense_range(&out),
		},
	}
	return dense_bench_record(ctx, 8, dense_record_fitq_head, &state)
}

Dense_Fitq_HC_State :: struct {
	rt:           ^vk.Fitq_Dense_Runtime,
	params:       vk.Fitq_Dense_HC_Params,
	down_weights: ^vk.Buffer,
	up_weights:   ^vk.Buffer,
	down_bytes:   int,
	up_bytes:     int,
	step:         u32,
}

dense_record_fitq_hc :: proc(ctx: ^vk.Compute_Context, command: ^vk.Command, data: rawptr) -> bool {
	state := cast(^Dense_Fitq_HC_State)data
	params := state.params
	params.down_weights = dense_cycle_range(state.down_weights, state.down_bytes, state.step)
	params.up_weights = dense_cycle_range(state.up_weights, state.up_bytes, state.step)
	state.step += 1
	return vk.cmd_fitq_dense_hc(command, state.rt, params) == .None
}

dense_bench_fitq_hc_stage :: proc(
	ctx: ^vk.Compute_Context,
	rt: ^vk.Fitq_Dense_Runtime,
	stage: u32,
) -> (
	us: f64,
	ok: bool,
) {
	return dense_bench_fitq_hc_impl(ctx, rt, stage)
}

dense_bench_fitq_hc :: proc(
	ctx: ^vk.Compute_Context,
	rt: ^vk.Fitq_Dense_Runtime,
) -> (
	us: f64,
	ok: bool,
) {
	return dense_bench_fitq_hc_impl(ctx, rt, 0)
}

// dense_bench_fitq_hc_window measures one HC mixer over `tokens` rows with the
// inject and quantize stages that the decode graph uses.
dense_bench_fitq_hc_window :: proc(
	ctx: ^vk.Compute_Context,
	rt: ^vk.Fitq_Dense_Runtime,
	tokens: int,
	inject: bool,
	quantize: bool,
) -> (
	down_us: f64,
	total_us: f64,
	ok: bool,
) {
	hidden := DENSE_HC_STREAMS * DENSE_WIDTH
	blocks := DENSE_WIDTH / vk.FITQ_DENSE_BLOCK
	residual_values := make([]f32, tokens * hidden)
	defer delete(residual_values)
	down_scales_values := make([]f32, DENSE_HC_LOW_RANK)
	defer delete(down_scales_values)
	up_scales_values := make([]f32, hidden)
	defer delete(up_scales_values)
	block_values := make([]f32, tokens * DENSE_WIDTH)
	defer delete(block_values)
	residual := dense_f32_buffer(ctx, residual_values, 0.1)
	down_scales := dense_f32_buffer(ctx, down_scales_values, 0.02)
	up_scales := dense_f32_buffer(ctx, up_scales_values, 0.02)
	block_output := dense_f32_buffer(ctx, block_values, 0.1)
	norm_weight := dense_device_buffer(ctx, hidden * 2, 0x38)
	block_inject := dense_device_buffer(ctx, DENSE_HC_STREAMS * hidden * 2, 0x38)
	down_weights := dense_weight_buffer(ctx, DENSE_HC_LOW_RANK * hidden, 0x80)
	up_weights := dense_weight_buffer(ctx, hidden * DENSE_HC_LOW_RANK, 0x80)
	down_in_signs := dense_device_buffer(ctx, (hidden / 32) * 4, 0xA5)
	down_out_signs := dense_device_buffer(ctx, (DENSE_HC_LOW_RANK / 32) * 4, 0x5A)
	up_in_signs := dense_device_buffer(ctx, (DENSE_HC_LOW_RANK / 32) * 4, 0xA5)
	up_out_signs := dense_device_buffer(ctx, (hidden / 32) * 4, 0x5A)
	block_signs := dense_device_buffer(ctx, (DENSE_WIDTH / 32) * 4, 0x3C)
	next_signs := dense_device_buffer(ctx, (DENSE_WIDTH / 32) * 4, 0xC3)
	injected := dense_scratch(ctx, tokens * hidden * 4)
	down_partials := dense_scratch(
		ctx, tokens * vk.fitq_dense_hc_partial_words(DENSE_HC_LOW_RANK) * 4)
	mixed_out := dense_scratch(ctx, tokens * DENSE_WIDTH * 4)
	inject_logits := dense_scratch(ctx, tokens * DENSE_HC_STREAMS * 4)
	a_q := dense_scratch(ctx, tokens * DENSE_WIDTH)
	a_scales := dense_scratch(ctx, tokens * blocks * 4)
	a_sums := dense_scratch(ctx, tokens * blocks * 4)
	defer vk.destroy_buffer(ctx, &residual)
	defer vk.destroy_buffer(ctx, &down_scales)
	defer vk.destroy_buffer(ctx, &up_scales)
	defer vk.destroy_buffer(ctx, &block_output)
	defer vk.destroy_buffer(ctx, &norm_weight)
	defer vk.destroy_buffer(ctx, &block_inject)
	defer vk.destroy_buffer(ctx, &down_weights)
	defer vk.destroy_buffer(ctx, &up_weights)
	defer vk.destroy_buffer(ctx, &down_in_signs)
	defer vk.destroy_buffer(ctx, &down_out_signs)
	defer vk.destroy_buffer(ctx, &up_in_signs)
	defer vk.destroy_buffer(ctx, &up_out_signs)
	defer vk.destroy_buffer(ctx, &block_signs)
	defer vk.destroy_buffer(ctx, &next_signs)
	defer vk.destroy_buffer(ctx, &injected)
	defer vk.destroy_buffer(ctx, &down_partials)
	defer vk.destroy_buffer(ctx, &mixed_out)
	defer vk.destroy_buffer(ctx, &inject_logits)
	defer vk.destroy_buffer(ctx, &a_q)
	defer vk.destroy_buffer(ctx, &a_scales)
	defer vk.destroy_buffer(ctx, &a_sums)
	base_params := vk.Fitq_Dense_HC_Params {
		tokens = tokens,
		streams = DENSE_HC_STREAMS,
		width = DENSE_WIDTH,
		low_rank = DENSE_HC_LOW_RANK,
		eps = 1e-5,
		residual = dense_range(&residual),
		norm_weight = dense_range(&norm_weight),
		down_weights = dense_range(&down_weights),
		down_scales = dense_range(&down_scales),
		down_in_signs = dense_range(&down_in_signs),
		down_out_signs = dense_range(&down_out_signs),
		block_inject = dense_range(&block_inject),
		up_weights = dense_range(&up_weights),
		up_scales = dense_range(&up_scales),
		up_in_signs = dense_range(&up_in_signs),
		up_out_signs = dense_range(&up_out_signs),
		injected = dense_range(&injected),
		down_partials = dense_range(&down_partials),
		mixed_out = dense_range(&mixed_out),
		inject_logits = dense_range(&inject_logits),
		a_q = dense_range(&a_q),
		a_scales = dense_range(&a_scales),
		a_sums = dense_range(&a_sums),
	}
	if inject {
		base_params.block_output = dense_range(&block_output)
		base_params.block_signs = dense_range(&block_signs)
	}
	if quantize {
		base_params.next_signs = dense_range(&next_signs)
	}
	state := Dense_Fitq_HC_State {
		rt = rt,
		down_weights = &down_weights,
		up_weights = &up_weights,
		down_bytes = DENSE_HC_LOW_RANK * hidden,
		up_bytes = hidden * DENSE_HC_LOW_RANK,
		params = base_params,
	}
	state.params.stage = 1
	down_t, down_ok := dense_bench_record(ctx, 16, dense_record_fitq_hc, &state)
	if !down_ok {
		return 0, 0, false
	}
	state.step = 0
	state.params.stage = 0
	total_t, total_ok := dense_bench_record(ctx, 16, dense_record_fitq_hc, &state)
	return down_t, total_t, total_ok
}

bench_hc_section :: proc(ctx: ^vk.Compute_Context) {
	rt: vk.Fitq_Dense_Runtime
	vk.fitq_dense_runtime_init(&rt, ctx)
	defer vk.fitq_dense_runtime_destroy(&rt, ctx)
	fmt.printf("\nFITQ HC mixer windows: inject=true quantize=true, us\n")
	for tokens in 1 ..= vk.FITQ_DENSE_MAX_WINDOW {
		down, total, ok := dense_bench_fitq_hc_window(ctx, &rt, tokens, true, true)
		if !ok {
			fmt.printf("  HC M=%d failed\n", tokens)
			continue
		}
		fmt.printf("  HC M=%d down=%7.2f up=%7.2f total=%7.2f\n",
			tokens, down, total - down, total)
	}
}

dense_bench_fitq_hc_impl :: proc(
	ctx: ^vk.Compute_Context,
	rt: ^vk.Fitq_Dense_Runtime,
	stage: u32,
) -> (
	us: f64,
	ok: bool,
) {
	residual_values := make([]f32, DENSE_HC_HIDDEN)
	defer delete(residual_values)
	down_scales_values := make([]f32, DENSE_HC_LOW_RANK)
	defer delete(down_scales_values)
	up_scales_values := make([]f32, DENSE_HC_HIDDEN)
	defer delete(up_scales_values)
	residual := dense_f32_buffer(ctx, residual_values, 0.1)
	down_scales := dense_f32_buffer(ctx, down_scales_values, 0.02)
	up_scales := dense_f32_buffer(ctx, up_scales_values, 0.02)
	norm_weight := dense_device_buffer(ctx, DENSE_HC_HIDDEN * 2, 0x38)
	block_inject := dense_device_buffer(ctx, DENSE_HC_STREAMS * DENSE_HC_HIDDEN * 2, 0x38)
	down_weights := dense_weight_buffer(ctx, DENSE_HC_LOW_RANK * DENSE_HC_HIDDEN, 0x80)
	up_weights := dense_weight_buffer(ctx, DENSE_HC_HIDDEN * DENSE_HC_LOW_RANK, 0x80)
	down_in_signs := dense_device_buffer(ctx, (DENSE_HC_HIDDEN / 32) * 4, 0xA5)
	down_out_signs := dense_device_buffer(ctx, (DENSE_HC_LOW_RANK / 32) * 4, 0x5A)
	up_in_signs := dense_device_buffer(ctx, (DENSE_HC_LOW_RANK / 32) * 4, 0xA5)
	up_out_signs := dense_device_buffer(ctx, (DENSE_HC_HIDDEN / 32) * 4, 0x5A)
	injected := dense_scratch(ctx, DENSE_HC_HIDDEN * 4)
	down_partials := dense_scratch(ctx, vk.fitq_dense_hc_partial_words(DENSE_HC_LOW_RANK) * 4)
	mixed_out := dense_scratch(ctx, DENSE_WIDTH * 4)
	inject_logits := dense_scratch(ctx, DENSE_HC_STREAMS * 4)
	defer vk.destroy_buffer(ctx, &residual)
	defer vk.destroy_buffer(ctx, &down_scales)
	defer vk.destroy_buffer(ctx, &up_scales)
	defer vk.destroy_buffer(ctx, &norm_weight)
	defer vk.destroy_buffer(ctx, &block_inject)
	defer vk.destroy_buffer(ctx, &down_weights)
	defer vk.destroy_buffer(ctx, &up_weights)
	defer vk.destroy_buffer(ctx, &down_in_signs)
	defer vk.destroy_buffer(ctx, &down_out_signs)
	defer vk.destroy_buffer(ctx, &up_in_signs)
	defer vk.destroy_buffer(ctx, &up_out_signs)
	defer vk.destroy_buffer(ctx, &injected)
	defer vk.destroy_buffer(ctx, &down_partials)
	defer vk.destroy_buffer(ctx, &mixed_out)
	defer vk.destroy_buffer(ctx, &inject_logits)
	state := Dense_Fitq_HC_State {
		rt = rt,
		down_weights = &down_weights,
		up_weights = &up_weights,
		down_bytes = DENSE_HC_LOW_RANK * DENSE_HC_HIDDEN,
		up_bytes = DENSE_HC_HIDDEN * DENSE_HC_LOW_RANK,
		params = {
			streams = DENSE_HC_STREAMS,
			width = DENSE_WIDTH,
			low_rank = DENSE_HC_LOW_RANK,
			eps = 1e-5,
			residual = dense_range(&residual),
			norm_weight = dense_range(&norm_weight),
			down_weights = dense_range(&down_weights),
			down_scales = dense_range(&down_scales),
			down_in_signs = dense_range(&down_in_signs),
			down_out_signs = dense_range(&down_out_signs),
			block_inject = dense_range(&block_inject),
			up_weights = dense_range(&up_weights),
			up_scales = dense_range(&up_scales),
			up_in_signs = dense_range(&up_in_signs),
			up_out_signs = dense_range(&up_out_signs),
			injected = dense_range(&injected),
			down_partials = dense_range(&down_partials),
			mixed_out = dense_range(&mixed_out),
			inject_logits = dense_range(&inject_logits),
			stage = stage,
		},
	}
	return dense_bench_record(ctx, 16, dense_record_fitq_hc, &state)
}

Dense_Present_Op_Spec :: struct {
	shader: string,
	n:      int,
	k:      int,
	unit:   int,
}

Dense_Present_Op :: struct {
	pipeline:     vk.Compute_Pipeline,
	weights:      vk.Buffer,
	x:            vk.Buffer,
	out:          vk.Buffer,
	params:       QB_Gemv_Params,
	groups:       u32,
	weight_bytes: int,
}

Dense_Plain8_State :: struct {
	pipeline:  vk.Compute_Pipeline,
	weights:   vk.Buffer,
	scales:    vk.Buffer,
	x:         vk.Buffer,
	out:       vk.Buffer,
	params:    vk.Fitq_Dense_Plain8_Params,
	rows_per_wg: u32,
	weight_bytes: int,
	step:      u32,
	barrier:   bool,
}

dense_record_plain8 :: proc(ctx: ^vk.Compute_Context, command: ^vk.Command, data: rawptr) -> bool {
	state := cast(^Dense_Plain8_State)data
	vk.cmd_bind_pipeline(command, &state.pipeline)
	ranges := [4]vk.Buffer_Range {
		dense_cycle_range(&state.weights, state.weight_bytes, state.step),
		dense_range(&state.scales), dense_range(&state.x), dense_range(&state.out),
	}
	state.step += 1
	if vk.cmd_push_descriptor_ranges(command, &state.pipeline, ranges[:]) != .None {
		return false
	}
	vk.cmd_push_constants(command, &state.pipeline, &state.params, size_of(state.params))
	vk.cmd_dispatch(command, u32((state.params.n + state.rows_per_wg - 1) / state.rows_per_wg))
	if state.barrier {
		vk.cmd_barrier_compute_buffers(command, []^vk.Buffer{&state.out})
	}
	return true
}

dense_bench_plain8 :: proc(
	ctx: ^vk.Compute_Context,
	n, k: int,
	iters := 32,
	barrier := false,
) -> (
	us: f64,
	ok: bool,
) {
	small := k <= 256 && k % 128 == 0
	shader, shader_err := vk.load_shader(
		vk.FITQ_DENSE_PLAIN8_SMALL_SHADER if small else vk.FITQ_DENSE_PLAIN8_SHADER, ctx = ctx,
	)
	if shader_err != .None {
		return 0, false
	}
	defer vk.destroy_shader(&shader)
	pipeline, pipe_err := vk.create_compute_pipeline(
		ctx, shader, 4, u32(size_of(vk.Fitq_Dense_Plain8_Params)), push_descriptors = true,
	)
	if pipe_err != .None || !pipeline.push_descriptors {
		return 0, false
	}
	defer vk.destroy_compute_pipeline(ctx, &pipeline)
	x_values := make([]f32, k)
	defer delete(x_values)
	scales_values := make([]f32, n)
	defer delete(scales_values)
	state := Dense_Plain8_State {
		pipeline = pipeline,
		weights  = dense_weight_buffer(ctx, n * k, 0x80),
		scales   = dense_f32_buffer(ctx, scales_values, 0.03),
		x        = dense_f32_buffer(ctx, x_values, 0.1),
		out      = dense_scratch(ctx, n * 4),
		params   = {n = u32(n), k = u32(k)},
		rows_per_wg = u32(32) if small else u32(4),
		weight_bytes = n * k,
		barrier  = barrier,
	}
	defer vk.destroy_buffer(ctx, &state.weights)
	defer vk.destroy_buffer(ctx, &state.scales)
	defer vk.destroy_buffer(ctx, &state.x)
	defer vk.destroy_buffer(ctx, &state.out)
	return dense_bench_record(ctx, iters, dense_record_plain8, &state)
}

Dense_Rotate_State :: struct {
	pipeline: vk.Compute_Pipeline,
	x:        vk.Buffer,
	signs:    vk.Buffer,
	out:      vk.Buffer,
	params:   vk.Fitq_Dense_Input_Params,
	rotate:   bool,
	barrier:  bool,
}

dense_record_rotate :: proc(ctx: ^vk.Compute_Context, command: ^vk.Command, data: rawptr) -> bool {
	state := cast(^Dense_Rotate_State)data
	vk.cmd_bind_pipeline(command, &state.pipeline)
	ranges := [3]vk.Buffer_Range {
		dense_range(&state.x), dense_range(&state.signs), dense_range(&state.out),
	}
	if vk.cmd_push_descriptor_ranges(command, &state.pipeline, ranges[:]) != .None {
		return false
	}
	if state.rotate {
		params := vk.Fitq_Dense_Input_Params {
			k = state.params.k, rows = state.params.rows,
		}
		vk.cmd_push_constants(command, &state.pipeline, &params, size_of(params))
		vk.cmd_dispatch(command, u32((state.params.k + 255) / 256), state.params.rows)
	} else {
		params := vk.Fitq_Unrotate_M_Params {
			width = state.params.rows, num_rows = 1, scale = 1.0,
		}
		vk.cmd_push_constants(command, &state.pipeline, &params, size_of(params))
		vk.cmd_dispatch(command, u32((state.params.rows + 255) / 256))
	}
	if state.barrier {
		vk.cmd_barrier_compute_buffers(command, []^vk.Buffer{&state.out})
	}
	return true
}

dense_bench_rotate :: proc(
	ctx: ^vk.Compute_Context,
	k, rows: int,
	rotate: bool,
	barrier := false,
) -> (
	us: f64,
	ok: bool,
) {
	shader_name := rotate ? vk.FITQ_DENSE_ROTATE_SHADER : vk.FITQ_DENSE_UNROTATE_SHADER
	shader, shader_err := vk.load_shader(shader_name, ctx = ctx)
	if shader_err != .None {
		return 0, false
	}
	defer vk.destroy_shader(&shader)
	push_size := rotate ? u32(size_of(vk.Fitq_Dense_Input_Params)) : u32(size_of(vk.Fitq_Unrotate_M_Params))
	pipeline, pipe_err := vk.create_compute_pipeline(ctx, shader, 3, push_size, push_descriptors = true)
	if pipe_err != .None || !pipeline.push_descriptors {
		return 0, false
	}
	defer vk.destroy_compute_pipeline(ctx, &pipeline)
	x_values := make([]f32, rows * k)
	defer delete(x_values)
	state := Dense_Rotate_State {
		pipeline = pipeline,
		x        = dense_f32_buffer(ctx, x_values, 0.1),
		signs    = dense_device_buffer(ctx, (k / 32) * 4, 0xA5),
		out      = dense_scratch(ctx, rows * k * 4),
		params   = {k = u32(k), rows = u32(rows)},
		rotate   = rotate,
		barrier  = barrier,
	}
	defer vk.destroy_buffer(ctx, &state.x)
	defer vk.destroy_buffer(ctx, &state.signs)
	defer vk.destroy_buffer(ctx, &state.out)
	return dense_bench_record(ctx, 64, dense_record_rotate, &state)
}

Dense_Present_State :: struct {
	ops:   [5]Dense_Present_Op,
	count: int,
	step:  u32,
	barrier: bool,
}

dense_present_op_create :: proc(
	ctx: ^vk.Compute_Context,
	spec: Dense_Present_Op_Spec,
) -> (
	op: Dense_Present_Op,
	ok: bool,
) {
	shader, shader_err := vk.load_shader(spec.shader, ctx = ctx)
	if shader_err != .None {
		fmt.printf("  present %s load failed: %s\n", spec.shader, vk.vk_error_string(shader_err))
		return {}, false
	}
	defer vk.destroy_shader(&shader)
	pipeline, pipe_err := vk.create_compute_pipeline(
		ctx, shader, 3, u32(size_of(QB_Gemv_Params)), push_descriptors = true,
	)
	if pipe_err != .None || !pipeline.push_descriptors {
		fmt.printf("  present %s pipeline failed: %s\n", spec.shader, vk.vk_error_string(pipe_err))
		return {}, false
	}
	weight_bytes: int
	switch spec.unit {
	case 256:
		weight_bytes = spec.n * (spec.k / 256) * 176
	case:
		if spec.shader == "gemv_bf16.spv" {
			weight_bytes = spec.n * spec.k * 2
		} else {
			weight_bytes = spec.n * (spec.k / 32) * 36
		}
	}
	groups, lanes_log2 := ggml_gemv_plan(spec.n, spec.k, spec.unit)
	op = Dense_Present_Op {
		pipeline = pipeline,
		weights = dense_weight_buffer(ctx, weight_bytes, 0x38),
		weight_bytes = weight_bytes,
		x = dense_f32_buffer(ctx, make([]f32, spec.k), 0.1),
		out = dense_scratch(ctx, spec.n * 4),
		params = {
			n = u32(spec.n),
			k = u32(spec.k),
			output_offset = 0,
			lanes_per_row_log2 = lanes_log2,
		},
		groups = groups,
	}
	return op, true
}

dense_record_present_ops :: proc(ctx: ^vk.Compute_Context, command: ^vk.Command, data: rawptr) -> bool {
	state := cast(^Dense_Present_State)data
	outs: [5]^vk.Buffer
	for index in 0 ..< state.count {
		op := &state.ops[index]
		vk.cmd_bind_pipeline(command, &op.pipeline)
		ranges := [3]vk.Buffer_Range {
			dense_cycle_range(&op.weights, op.weight_bytes, state.step),
			dense_range(&op.x), dense_range(&op.out),
		}
		if vk.cmd_push_descriptor_ranges(command, &op.pipeline, ranges[:]) != .None {
			return false
		}
		vk.cmd_push_constants(command, &op.pipeline, &op.params, size_of(op.params))
		vk.cmd_dispatch(command, op.groups)
		outs[index] = &op.out
	}
	state.step += 1
	if state.barrier {
		vk.cmd_barrier_compute_buffers(command, outs[:state.count])
	}
	return true
}

dense_present_state_destroy :: proc(ctx: ^vk.Compute_Context, state: ^Dense_Present_State) {
	for index in 0 ..< state.count {
		op := &state.ops[index]
		vk.destroy_buffer(ctx, &op.weights)
		vk.destroy_buffer(ctx, &op.x)
		vk.destroy_buffer(ctx, &op.out)
		vk.destroy_compute_pipeline(ctx, &op.pipeline)
	}
}

dense_bench_present_ops :: proc(
	ctx: ^vk.Compute_Context,
	specs: []Dense_Present_Op_Spec,
	iters: int,
	barrier := true,
) -> (
	us: f64,
	ok: bool,
) {
	state: Dense_Present_State
	state.barrier = barrier
	for spec, index in specs {
		op, op_ok := dense_present_op_create(ctx, spec)
		if !op_ok {
			dense_present_state_destroy(ctx, &state)
			return 0, false
		}
		state.ops[index] = op
		state.count += 1
	}
	defer dense_present_state_destroy(ctx, &state)
	return dense_bench_record(ctx, iters, dense_record_present_ops, &state)
}

Dense_HC_Down_Params :: struct #packed {
	inject:     u32,
	width:      u32,
	low_rank:   u32,
	rows:       u32,
	lanes_log2: u32,
}

Dense_HC_Up_Params :: struct #packed {
	inject:     u32,
	width:      u32,
	low_rank:   u32,
	lanes_log2: u32,
	logits:     u32,
	eps:        f32,
}

Dense_Present_HC_State :: struct {
	down_pipeline: ^vk.Compute_Pipeline,
	up_pipeline:   ^vk.Compute_Pipeline,
	residual:      ^vk.Buffer,
	norm:          ^vk.Buffer,
	norm_scaled:   ^vk.Buffer,
	partials:      ^vk.Buffer,
	down_weights:  ^vk.Buffer,
	up_weights:    ^vk.Buffer,
	projection:    ^vk.Buffer,
	inject_input:  ^vk.Buffer,
	mixed_out:     ^vk.Buffer,
	down_bytes:    int,
	up_bytes:      int,
	step:          u32,
}

dense_record_present_hc :: proc(ctx: ^vk.Compute_Context, command: ^vk.Command, data: rawptr) -> bool {
	s := cast(^Dense_Present_HC_State)data
	down_params := Dense_HC_Down_Params {
		width = DENSE_WIDTH,
		low_rank = DENSE_HC_LOW_RANK,
		rows = DENSE_HC_LOW_RANK + DENSE_HC_STREAMS,
		lanes_log2 = 6,
	}
	vk.cmd_bind_pipeline(command, s.down_pipeline)
	down_ranges := [6]vk.Buffer_Range {
		dense_range(s.residual), dense_range(s.norm_scaled), dense_range(s.partials),
		dense_cycle_range(s.down_weights, s.down_bytes, s.step), dense_range(s.projection), dense_range(s.inject_input),
	}
	if vk.cmd_push_descriptor_ranges(command, s.down_pipeline, down_ranges[:]) != .None {
		return false
	}
	vk.cmd_push_constants(command, s.down_pipeline, &down_params, size_of(down_params))
	vk.cmd_dispatch(command, DENSE_HC_STREAMS, 17, 1)
	vk.cmd_barrier_compute(command)

	up_params := Dense_HC_Up_Params {
		width = DENSE_WIDTH,
		low_rank = DENSE_HC_LOW_RANK,
		lanes_log2 = 3,
		eps = 1e-5,
	}
	vk.cmd_bind_pipeline(command, s.up_pipeline)
	up_ranges := [7]vk.Buffer_Range {
		dense_range(s.residual), dense_range(s.norm), dense_range(s.partials),
		dense_cycle_range(s.up_weights, s.up_bytes, s.step), dense_range(s.projection), dense_range(s.mixed_out),
		dense_range(s.inject_input),
	}
	if vk.cmd_push_descriptor_ranges(command, s.up_pipeline, up_ranges[:]) != .None {
		return false
	}
	vk.cmd_push_constants(command, s.up_pipeline, &up_params, size_of(up_params))
	vk.cmd_dispatch(command, DENSE_WIDTH / 8, 1, 1)
	vk.cmd_barrier_compute(command)
	s.step += 1
	return true
}

dense_bench_present_hc :: proc(ctx: ^vk.Compute_Context) -> (us: f64, ok: bool) {
	down_shader, down_err := vk.load_shader("hc_premix_down_q8_0.spv", ctx = ctx)
	if down_err != .None {
		return 0, false
	}
	defer vk.destroy_shader(&down_shader)
	down_pipeline, down_pipe_err := vk.create_compute_pipeline(
		ctx, down_shader, 6, u32(size_of(Dense_HC_Down_Params)), push_descriptors = true,
	)
	if down_pipe_err != .None || !down_pipeline.push_descriptors {
		return 0, false
	}
	defer vk.destroy_compute_pipeline(ctx, &down_pipeline)
	up_shader, up_err := vk.load_shader("hc_premix_up_q8_0.spv", ctx = ctx)
	if up_err != .None {
		return 0, false
	}
	defer vk.destroy_shader(&up_shader)
	up_pipeline, up_pipe_err := vk.create_compute_pipeline(
		ctx, up_shader, 7, u32(size_of(Dense_HC_Up_Params)), push_descriptors = true,
	)
	if up_pipe_err != .None || !up_pipeline.push_descriptors {
		return 0, false
	}
	defer vk.destroy_compute_pipeline(ctx, &up_pipeline)

	residual_values := make([]f32, DENSE_HC_HIDDEN)
	defer delete(residual_values)
	norm_values := make([]f32, DENSE_HC_HIDDEN)
	defer delete(norm_values)
	norm_scaled_values := make([]f32, DENSE_HC_HIDDEN)
	defer delete(norm_scaled_values)
	inject_values := make([]f32, DENSE_WIDTH)
	defer delete(inject_values)
	down_weight_bytes := (DENSE_HC_LOW_RANK + DENSE_HC_STREAMS) * (DENSE_HC_HIDDEN / 32) * 36
	up_weight_bytes := DENSE_HC_HIDDEN * (DENSE_HC_LOW_RANK / 32) * 36
	residual := dense_f32_buffer(ctx, residual_values, 0.1)
	norm := dense_f32_buffer(ctx, norm_values, 0.1)
	norm_scaled := dense_f32_buffer(ctx, norm_scaled_values, 0.1)
	partials := dense_scratch(ctx, (6 + DENSE_HC_LOW_RANK) * 16)
	down_weights := dense_weight_buffer(ctx, down_weight_bytes, 0x38)
	up_weights := dense_weight_buffer(ctx, up_weight_bytes, 0x38)
	projection := dense_scratch(ctx, (DENSE_HC_LOW_RANK + DENSE_HC_STREAMS) * 4)
	inject_input := dense_f32_buffer(ctx, inject_values, 0.1)
	mixed_out := dense_scratch(ctx, DENSE_WIDTH * 4)
	defer vk.destroy_buffer(ctx, &residual)
	defer vk.destroy_buffer(ctx, &norm)
	defer vk.destroy_buffer(ctx, &norm_scaled)
	defer vk.destroy_buffer(ctx, &partials)
	defer vk.destroy_buffer(ctx, &down_weights)
	defer vk.destroy_buffer(ctx, &up_weights)
	defer vk.destroy_buffer(ctx, &projection)
	defer vk.destroy_buffer(ctx, &inject_input)
	defer vk.destroy_buffer(ctx, &mixed_out)
	state := Dense_Present_HC_State {
		down_bytes = down_weight_bytes,
		up_bytes = up_weight_bytes,
		down_pipeline = &down_pipeline,
		up_pipeline = &up_pipeline,
		residual = &residual,
		norm = &norm,
		norm_scaled = &norm_scaled,
		partials = &partials,
		down_weights = &down_weights,
		up_weights = &up_weights,
		projection = &projection,
		inject_input = &inject_input,
		mixed_out = &mixed_out,
	}
	return dense_bench_record(ctx, 16, dense_record_present_hc, &state)
}

bench_dense_section :: proc(ctx: ^vk.Compute_Context) {
	rt: vk.Fitq_Dense_Runtime
	vk.fitq_dense_runtime_init(&rt, ctx)
	defer vk.fitq_dense_runtime_destroy(&rt, ctx)

	fmt.printf("\nDense decode token: Qwen4 40 layers = 30 GDN, 10 attention, 80 HC, 1 head\n")
	fmt.printf("FITQ layer-code counts follow Qwen4-35B-A3B-FITQ2-2.75bpw; baseline follows Q3_K_XXS GGUF\n")
	for barrier in ([2]bool{false, true}) {
		for shape in ([5]struct {n, k: int}{{8, 4096}, {256, 8192}, {8192, 256}, {2048, 512}, {2048, 4096}}) {
			us, ok := dense_bench_plain8(ctx, shape.n, shape.k, 32, barrier)
			fmt.printf("  plain8 %dx%d barrier=%v: %s%.2f us\n",
				shape.n, shape.k, barrier, ok ? "" : "failed ", us)
		}
		for shape in ([3]struct {n, k: int}{{256, 8192}, {8192, 256}, {2048, 4096}}) {
			q8_us, q8_ok := dense_bench_present_ops(
				ctx, []Dense_Present_Op_Spec{{"gemv_q8_0.spv", shape.n, shape.k, 32}}, 32, barrier,
			)
			fmt.printf("  q8_0   %dx%d barrier=%v: %s%.2f us\n",
				shape.n, shape.k, barrier, q8_ok ? "" : "failed ", q8_us)
		}
	}
	for barrier in ([2]bool{false, true}) {
		rot_us, rot_ok := dense_bench_rotate(ctx, 4096, 1, true, barrier)
		fmt.printf("  rotate 4096 barrier=%v: %s%.2f us\n",
			barrier, rot_ok ? "" : "failed ", rot_us)
	}

	{
		hc_s, hc_s_ok := dense_bench_fitq_hc_stage(ctx, &rt, 1)
		fmt.printf("  HC FITQ down pass: %s%.2f us\n", hc_s_ok ? "" : "failed ", hc_s)
	}
	hc_fitq, hc_ok := dense_bench_fitq_hc(ctx, &rt)
	if !hc_ok {
		fmt.printf("  HC FITQ failed\n")
	}
	hc_base, hc_base_ok := dense_bench_present_hc(ctx)
	if !hc_base_ok {
		fmt.printf("  HC present failed\n")
	}

	gdn_in_fitq: f64
	fmt.printf("  GDN in variants (us/call):")
	for entry in DENSE_GDN_IN_COUNTS {
		us, ok := dense_bench_fitq_gdn_in(ctx, &rt, entry.code)
		if !ok {
			fmt.printf(" %s=failed", quant.FITQ_SPECS[entry.code].name)
			continue
		}
		fmt.printf(" %s(%d)=%.2f", quant.FITQ_SPECS[entry.code].name, entry.count, us)
		gdn_in_fitq += us * f64(entry.count) / 30.0
	}
	fmt.printf("\n")
	gdn_in_base, gdn_in_base_ok := dense_bench_present_ops(ctx, []Dense_Present_Op_Spec{
		{"gemv_q8_0.spv", 12288, DENSE_WIDTH, 32},
	}, 16)
	if !gdn_in_base_ok {
		fmt.printf("  GDN in present failed\n")
	}

	gdn_out_fitq: f64
	fmt.printf("  GDN out variants (us/call):")
	for entry in DENSE_GDN_OUT_COUNTS {
		us, ok := dense_bench_fitq_gdn_out(ctx, &rt, entry.code)
		if !ok {
			fmt.printf(" %s=failed", quant.FITQ_SPECS[entry.code].name)
			continue
		}
		fmt.printf(" %s(%d)=%.2f", quant.FITQ_SPECS[entry.code].name, entry.count, us)
		gdn_out_fitq += us * f64(entry.count) / 30.0
	}
	fmt.printf("\n")
	gdn_out_base, gdn_out_base_ok := dense_bench_present_ops(ctx, []Dense_Present_Op_Spec{
		{"gemv_q8_0.spv", DENSE_WIDTH, 4096, 32},
	}, 16)
	if !gdn_out_base_ok {
		fmt.printf("  GDN out present failed\n")
	}

	attn_in_fitq: f64
	fmt.printf("  attention in variants (us/call):")
	for entry in DENSE_ATTN_IN_COUNTS {
		us, ok := dense_bench_fitq_attn_in(ctx, &rt, entry.code)
		if !ok {
			fmt.printf(" %s=failed", quant.FITQ_SPECS[entry.code].name)
			continue
		}
		fmt.printf(" %s(%d)=%.2f", quant.FITQ_SPECS[entry.code].name, entry.count, us)
		attn_in_fitq += us * f64(entry.count) / 10.0
	}
	fmt.printf("\n")
	attn_in_base, attn_in_base_ok := dense_bench_present_ops(ctx, []Dense_Present_Op_Spec{
		{"gemv_q8_0.spv", 8192, DENSE_WIDTH, 32},
		{"gemv_bf16.spv", 512, DENSE_WIDTH, 32},
		{"gemv_bf16.spv", 512, DENSE_WIDTH, 32},
		{"gemv_bf16.spv", 512, DENSE_WIDTH, 32},
		{"gemv_bf16.spv", 128, DENSE_WIDTH, 32},
	}, 16)
	if !attn_in_base_ok {
		fmt.printf("  attention in present failed\n")
	}

	attn_out_fitq: f64
	fmt.printf("  attention out variants (us/call):")
	for entry in DENSE_ATTN_OUT_COUNTS {
		label := entry.plain8 ? "plain8" : quant.FITQ_SPECS[entry.code].name
		us, ok := dense_bench_fitq_attn_out(ctx, &rt, entry.code, entry.plain8)
		if !ok {
			fmt.printf(" %s=failed", label)
			continue
		}
		fmt.printf(" %s(%d)=%.2f", label, entry.count, us)
		attn_out_fitq += us * f64(entry.count) / 10.0
	}
	fmt.printf("\n")
	attn_out_base, attn_out_base_ok := dense_bench_present_ops(ctx, []Dense_Present_Op_Spec{
		{"gemv_q8_0.spv", DENSE_WIDTH, 4096, 32},
	}, 16)
	if !attn_out_base_ok {
		fmt.printf("  attention out present failed\n")
	}

	head_fitq, head_ok := dense_bench_fitq_head(ctx, &rt, .FQ5)
	if !head_ok {
		fmt.printf("  head FITQ failed\n")
	}
	head_base, head_base_ok := dense_bench_present_ops(ctx, []Dense_Present_Op_Spec{
		{"gemv_q5_k.spv", 248320, DENSE_WIDTH, 256},
	}, 8)
	if !head_base_ok {
		fmt.printf("  head present failed\n")
	}

	fmt.printf("\n%-14s %12s %16s %8s %12s\n",
		"block", "FITQ us", "Q3_K_XXS us", "ratio", "FITQ token")
	dense_print_row :: proc(label: string, fitq, base: f64, count: int) {
		ratio := fitq > 0.0 ? base / fitq : 0.0
		fmt.printf("%-14s %12.2f %16.2f %7.2fx %12.1f\n",
			label, fitq, base, ratio, fitq * f64(count))
	}
	dense_print_row("HC mixer", hc_fitq, hc_base, 80)
	dense_print_row("GDN in", gdn_in_fitq, gdn_in_base, 30)
	dense_print_row("GDN out", gdn_out_fitq, gdn_out_base, 30)
	dense_print_row("attention in", attn_in_fitq, attn_in_base, 10)
	dense_print_row("attention out", attn_out_fitq, attn_out_base, 10)
	dense_print_row("head", head_fitq, head_base, 1)
	fitq_sum := 80.0 * hc_fitq + 30.0 * gdn_in_fitq + 30.0 * gdn_out_fitq +
		10.0 * attn_in_fitq + 10.0 * attn_out_fitq + head_fitq
	base_sum := 80.0 * hc_base + 30.0 * gdn_in_base + 30.0 * gdn_out_base +
		10.0 * attn_in_base + 10.0 * attn_out_base + head_base
	ratio := fitq_sum > 0.0 ? base_sum / fitq_sum : 0.0
	fmt.printf("%-14s %12.2f %16.2f %7.2fx %12.1f\n",
		"token sum", fitq_sum, base_sum, ratio, fitq_sum)
}
