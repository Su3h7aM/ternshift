package vk

import "core:math"
import "core:mem"
import "core:slice"
import "core:testing"
import "../quant"

@(private)
fitq_multi_test_streams :: proc(n, k: int, words: int, seed: u32) -> []u32 {
	n_tiles := n / quant.FITQ_TILE_SIDE
	k_tiles := k / quant.FITQ_TILE_SIDE
	streams := make([]u32, k_tiles * n_tiles * words)
	state := seed
	for &word in streams {
		state = state * 1664525 + 1013904223
		word = state
	}
	return streams
}

@(private)
fitq_multi_test_quantize_tokens :: proc(
	tokens, k, block_size: int,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
) {
	n_blocks := k / block_size
	x := make([]f32, k)
	defer delete(x)
	for token in 0 ..< tokens {
		for i in 0 ..< k {
			x[i] = math.sin(f32(i + token * 7) * 0.19) * 2.5 + math.cos(f32(i * 3 - token) * 0.07)
		}
		quant.fitq_quantize_a8(
			x,
			a_q[token * k:(token + 1) * k],
			a_blocks[token * n_blocks:(token + 1) * n_blocks],
			block_size,
		)
	}
}

@(private)
fitq_multi_test_expect :: proc(
	t: ^testing.T,
	got: []f32,
	out_offset: int,
	ref: []f32,
	label: string,
) {
	for value, index in ref {
		tol := f32(1e-4) * (1.0 + math.abs(value))
		g := got[out_offset + index]
		testing.expectf(t, math.abs(g - value) <= tol,
			"%s index %d: gpu=%f cpu=%f", label, index, g, value)
	}
}

@(private)
run_fitq_multi_code_case :: proc(t: ^testing.T, ctx: ^Compute_Context, code: quant.Fitq_Code) {
	n :: 80
	k :: 256
	block_size :: 128
	max_tokens :: 67
	n_blocks := k / block_size
	spec := quant.FITQ_SPECS[code]
	unit := spec.default_unit
	centre := spec.centre

	streams := fitq_multi_test_streams(n, k, spec.words_per_tile, u32(0x13579BDF) + u32(code) * 977)
	defer delete(streams)
	s_row := make([]f32, n)
	defer delete(s_row)
	for row in 0 ..< n {
		s_row[row] = 0.05 + f32((row * 5) % 17) * 0.01
	}

	a_q := make([]i8, max_tokens * k)
	defer delete(a_q)
	a_blocks := make([]quant.Fitq_A8_Block, max_tokens * n_blocks)
	defer delete(a_blocks)
	fitq_multi_test_quantize_tokens(max_tokens, k, block_size, a_q, a_blocks)

	a_scales := make([]f32, max_tokens * n_blocks)
	defer delete(a_scales)
	a_sums := make([]i32, max_tokens * n_blocks)
	defer delete(a_sums)
	for token in 0 ..< max_tokens {
		for block in 0 ..< n_blocks {
			index := token * n_blocks + block
			a_scales[index] = a_blocks[index].scale
			a_sums[index] = a_blocks[index].sum
		}
	}

	prefill_offset := 2
	small_offsets: [4]int
	next_offset := prefill_offset
	for count in 1 ..= 4 {
		small_offsets[count - 1] = next_offset
		next_offset += count * n
	}
	small8_counts := [2]int{5, 8}
	small8_offsets: [2]int
	for count, index in small8_counts {
		small8_offsets[index] = next_offset
		next_offset += count * n
	}
	small16_count :: 16
	small16_offset := next_offset
	next_offset += small16_count * n
	row_small_offsets: [4]int
	for count in 1 ..= 4 {
		row_small_offsets[count - 1] = next_offset
		next_offset += count * n
	}
	row_small8_offsets: [2]int
	for count, index in small8_counts {
		row_small8_offsets[index] = next_offset
		next_offset += count * n
	}
	row_small16_offset := next_offset
	next_offset += small16_count * n
	prefill_out_offset := next_offset
	next_offset += max_tokens * n
	out_values := next_offset + 3

	streams_buf, _ := create_buffer(ctx, u64(len(streams) * 4), .Device_Local)
	s_row_buf, _ := create_buffer(ctx, u64(len(s_row) * 4), .Device_Local)
	a_q_buf, _ := create_buffer(ctx, u64(len(a_q)), .Device_Local)
	a_scales_buf, _ := create_buffer(ctx, u64(len(a_scales) * 4), .Device_Local)
	a_sums_buf, _ := create_buffer(ctx, u64(len(a_sums) * 4), .Device_Local)
	out_buf, _ := create_buffer(ctx, u64(out_values * 4), .Device_Local)
	defer destroy_buffer(ctx, &streams_buf)
	defer destroy_buffer(ctx, &s_row_buf)
	defer destroy_buffer(ctx, &a_q_buf)
	defer destroy_buffer(ctx, &a_scales_buf)
	defer destroy_buffer(ctx, &a_sums_buf)
	defer destroy_buffer(ctx, &out_buf)

	upload_bytes(ctx, &streams_buf, mem.slice_to_bytes(streams))
	upload_bytes(ctx, &s_row_buf, mem.slice_to_bytes(s_row))
	upload_bytes(ctx, &a_q_buf, mem.slice_to_bytes(a_q))
	upload_bytes(ctx, &a_scales_buf, mem.slice_to_bytes(a_scales))
	upload_bytes(ctx, &a_sums_buf, mem.slice_to_bytes(a_sums))
	sentinel := make([]f32, out_values)
	defer delete(sentinel)
	for &value in sentinel {
		value = -7.25
	}
	upload_bytes(ctx, &out_buf, mem.slice_to_bytes(sentinel))

	small_pipeline, small_err := create_fitq_multi_small_pipeline(ctx, code)
	testing.expectf(t, small_err == .None, "%s small pipeline: %s", spec.name, vk_error_string(small_err))
	if small_err != .None {
		return
	}
	defer destroy_compute_pipeline(ctx, &small_pipeline)
	small8_pipeline, small8_err := create_fitq_multi_small8_pipeline(ctx, code)
	testing.expectf(t, small8_err == .None, "%s small8 pipeline: %s",
		spec.name, vk_error_string(small8_err))
	if small8_err != .None {
		return
	}
	defer destroy_compute_pipeline(ctx, &small8_pipeline)
	small16_pipeline, small16_err := create_fitq_multi_small16_pipeline(ctx, code)
	testing.expectf(t, small16_err == .None, "%s small16 pipeline: %s",
		spec.name, vk_error_string(small16_err))
	if small16_err != .None {
		return
	}
	defer destroy_compute_pipeline(ctx, &small16_pipeline)
	small_row_pipeline, small_row_err := create_fitq_multi_small_row_pipeline(ctx, code)
	testing.expectf(t, small_row_err == .None, "%s small-row pipeline: %s",
		spec.name, vk_error_string(small_row_err))
	if small_row_err != .None {
		return
	}
	defer destroy_compute_pipeline(ctx, &small_row_pipeline)
	small8_row_pipeline, small8_row_err := create_fitq_multi_small8_row_pipeline(ctx, code)
	testing.expectf(t, small8_row_err == .None, "%s small8-row pipeline: %s",
		spec.name, vk_error_string(small8_row_err))
	if small8_row_err != .None {
		return
	}
	defer destroy_compute_pipeline(ctx, &small8_row_pipeline)
	small16_row_pipeline, small16_row_err := create_fitq_multi_small16_row_pipeline(ctx, code)
	testing.expectf(t, small16_row_err == .None, "%s small16-row pipeline: %s",
		spec.name, vk_error_string(small16_row_err))
	if small16_row_err != .None {
		return
	}
	defer destroy_compute_pipeline(ctx, &small16_row_pipeline)
	prefill_pipeline, prefill_err := create_fitq_multi_pipeline(ctx, code)
	testing.expectf(t, prefill_err == .None, "%s prefill pipeline: %s", spec.name, vk_error_string(prefill_err))
	if prefill_err != .None {
		return
	}
	defer destroy_compute_pipeline(ctx, &prefill_pipeline)

	ranges := [FITQ_MULTI_BINDING_COUNT]Buffer_Range{
		{buffer = &streams_buf, offset = 0, size = u64(len(streams) * 4)},
		{buffer = &s_row_buf, offset = 0, size = u64(len(s_row) * 4)},
		{buffer = &a_q_buf, offset = 0, size = u64(len(a_q))},
		{buffer = &a_scales_buf, offset = 0, size = u64(len(a_scales) * 4)},
		{buffer = &a_sums_buf, offset = 0, size = u64(len(a_sums) * 4)},
		{buffer = &out_buf, offset = 0, size = u64(out_values * 4)},
	}

	cmd, cmd_err := cmd_begin(ctx)
	testing.expect(t, cmd_err == .None)
	for count in 1 ..= 4 {
		params, plan := fitq_multi_small_params(
			n, k, block_size, count, small_offsets[count - 1], 0, unit, centre)
		err := cmd_fitq_multi_small(&cmd, &small_pipeline, code, ranges[:], params, plan)
		testing.expectf(t, err == .None, "%s small M=%d: %s", spec.name, count, vk_error_string(err))
	}
	for count, index in small8_counts {
		params, plan := fitq_multi_small8_params(
			n, k, block_size, count, small8_offsets[index], 0, unit, centre)
		err := cmd_fitq_multi_small8(&cmd, &small8_pipeline, code, ranges[:], params, plan)
		testing.expectf(t, err == .None, "%s small8 M=%d: %s", spec.name, count, vk_error_string(err))
	}
	small16_params, small16_plan := fitq_multi_small16_params(
		n, k, block_size, small16_count, small16_offset, 0, unit, centre)
	err := cmd_fitq_multi_small16(&cmd, &small16_pipeline, code, ranges[:], small16_params, small16_plan)
	testing.expectf(t, err == .None, "%s small16: %s", spec.name, vk_error_string(err))
	for count in 1 ..= 4 {
		params, plan := fitq_multi_small_row_params(
			n, k, block_size, count, row_small_offsets[count - 1], 0, unit, centre)
		err = cmd_fitq_multi_small(&cmd, &small_row_pipeline, code, ranges[:], params, plan)
		testing.expectf(t, err == .None, "%s small-row M=%d: %s", spec.name, count, vk_error_string(err))
	}
	for count, index in small8_counts {
		params, plan := fitq_multi_small8_row_params(
			n, k, block_size, count, row_small8_offsets[index], 0, unit, centre)
		err = cmd_fitq_multi_small8(&cmd, &small8_row_pipeline, code, ranges[:], params, plan)
		testing.expectf(t, err == .None, "%s small8-row M=%d: %s", spec.name, count, vk_error_string(err))
	}
	row_small16_params, row_small16_plan := fitq_multi_small16_row_params(
		n, k, block_size, small16_count, row_small16_offset, 0, unit, centre)
	err = cmd_fitq_multi_small16(&cmd, &small16_row_pipeline, code, ranges[:], row_small16_params, row_small16_plan)
	testing.expectf(t, err == .None, "%s small16-row: %s", spec.name, vk_error_string(err))
	prefill_params, prefill_plan := fitq_multi_params(
		n, k, block_size, max_tokens, prefill_out_offset, 0, unit, centre)
	err = cmd_fitq_multi(&cmd, &prefill_pipeline, code, ranges[:], prefill_params, prefill_plan)
	testing.expectf(t, err == .None, "%s prefill: %s", spec.name, vk_error_string(err))
	testing.expect(t, cmd_end_and_submit(&cmd) == .None)

	got := make([]f32, out_values)
	defer delete(got)
	testing.expect(t, download_bytes(ctx, &out_buf, mem.slice_to_bytes(got)) == .None)

	mat := quant.Fitq_Matrix {
		code          = code,
		n             = n,
		k             = k,
		unit          = unit,
		rot_in        = 1,
		rot_out       = 1,
		a8_block_size = block_size,
		streams       = streams,
		s_row         = s_row,
	}
	ref := make([]f32, max_tokens * n)
	defer delete(ref)

	for token in 0 ..< max_tokens {
		quant.fitq_matvec_generic_a8_ref(
			&mat,
			a_q[token * k:(token + 1) * k],
			a_blocks[token * n_blocks:(token + 1) * n_blocks],
			block_size,
			ref[token * n:(token + 1) * n],
		)
	}

	for count in 1 ..= 4 {
		got_slice := got[small_offsets[count - 1]:small_offsets[count - 1] + count * n]
		ref_slice := ref[:count * n]
		for value, index in ref_slice {
			tol := f32(1e-4) * (1.0 + math.abs(value))
			testing.expectf(t, math.abs(got_slice[index] - value) <= tol,
				"%s small M=%d index %d: gpu=%f cpu=%f",
				spec.name, count, index, got_slice[index], value)
		}
	}

	for count, index in small8_counts {
		got_slice := got[small8_offsets[index]:small8_offsets[index] + count * n]
		ref_slice := ref[:count * n]
		for value, ref_index in ref_slice {
			tol := f32(1e-4) * (1.0 + math.abs(value))
			testing.expectf(t, math.abs(got_slice[ref_index] - value) <= tol,
				"%s small8 M=%d index %d: gpu=%f cpu=%f",
				spec.name, count, ref_index, got_slice[ref_index], value)
		}
	}

	got_small16 := got[small16_offset:small16_offset + small16_count * n]
	for value, index in ref[:small16_count * n] {
		tol := f32(1e-4) * (1.0 + math.abs(value))
		testing.expectf(t, math.abs(got_small16[index] - value) <= tol,
			"%s small16 index %d: gpu=%f cpu=%f", spec.name, index, got_small16[index], value)
	}

	for count in 1 ..= 4 {
		got_slice := got[row_small_offsets[count - 1]:row_small_offsets[count - 1] + count * n]
		for value, index in ref[:count * n] {
			tol := f32(1e-4) * (1.0 + math.abs(value))
			testing.expectf(t, math.abs(got_slice[index] - value) <= tol,
				"%s small-row M=%d index %d: gpu=%f cpu=%f",
				spec.name, count, index, got_slice[index], value)
		}
	}
	for count, index in small8_counts {
		got_slice := got[row_small8_offsets[index]:row_small8_offsets[index] + count * n]
		for value, ref_index in ref[:count * n] {
			tol := f32(1e-4) * (1.0 + math.abs(value))
			testing.expectf(t, math.abs(got_slice[ref_index] - value) <= tol,
				"%s small8-row M=%d index %d: gpu=%f cpu=%f",
				spec.name, count, ref_index, got_slice[ref_index], value)
		}
	}
	got_row_small16 := got[row_small16_offset:row_small16_offset + small16_count * n]
	for value, index in ref[:small16_count * n] {
		tol := f32(1e-4) * (1.0 + math.abs(value))
		testing.expectf(t, math.abs(got_row_small16[index] - value) <= tol,
			"%s small16-row index %d: gpu=%f cpu=%f",
			spec.name, index, got_row_small16[index], value)
	}

	got_prefill := got[prefill_out_offset:prefill_out_offset + max_tokens * n]
	for value, index in ref[:max_tokens * n] {
		tol := f32(1e-4) * (1.0 + math.abs(value))
		testing.expectf(t, math.abs(got_prefill[index] - value) <= tol,
			"%s prefill index %d: gpu=%f cpu=%f",
			spec.name, index, got_prefill[index], value)
	}
	testing.expectf(t, got[prefill_out_offset + max_tokens * n] == -7.25,
		"%s prefill wrote past its range", spec.name)
}

@(test)
fitq_multi_vk_all_codes :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)
	if !ctx.caps.push_descriptor || ctx.cmd_push_descriptor_set == nil {
		return
	}
	for code in quant.Fitq_Code {
		run_fitq_multi_code_case(t, &ctx, code)
	}
}

@(private)
fitq_multi_align_up :: proc(value, alignment: u64) -> u64 {
	return (value + alignment - 1) / alignment * alignment
}

@(private)
fitq_multi_reference_into :: proc(
	mat: ^quant.Fitq_Matrix,
	a_q: []i8,
	a_blocks: []quant.Fitq_A8_Block,
	block_size, tokens: int,
	dst: []f32,
) {
	n_blocks := mat.k / block_size
	for token in 0 ..< tokens {
		quant.fitq_matvec_generic_a8_ref(
			mat,
			a_q[token * mat.k:(token + 1) * mat.k],
			a_blocks[token * n_blocks:(token + 1) * n_blocks],
			block_size,
			dst[token * mat.n:(token + 1) * mat.n],
		)
	}
}

@(test)
fitq_multi_vk_push_descriptors_and_offsets :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)
	if !ctx.caps.push_descriptor || ctx.cmd_push_descriptor_set == nil {
		return
	}
	Code :: quant.Fitq_Code.FQ3
	n :: 64
	k :: 256
	block_size :: 128
	tokens :: 4
	n_blocks := k / block_size
	spec := quant.FITQ_SPECS[Code]
	align := max(u64(ctx.caps.min_storage_buffer_offset_alignment), 1)

	streams_a := fitq_multi_test_streams(n, k, spec.words_per_tile, 0x11112222)
	defer delete(streams_a)
	streams_b := fitq_multi_test_streams(n, k, spec.words_per_tile, 0xAAAABBBB)
	defer delete(streams_b)
	s_row_a := make([]f32, n)
	defer delete(s_row_a)
	s_row_b := make([]f32, n)
	defer delete(s_row_b)
	for row in 0 ..< n {
		s_row_a[row] = 0.03 + f32(row % 9) * 0.01
		s_row_b[row] = 0.07 + f32((row * 3) % 11) * 0.01
	}

	a_q := make([]i8, tokens * k)
	defer delete(a_q)
	a_blocks := make([]quant.Fitq_A8_Block, tokens * n_blocks)
	defer delete(a_blocks)
	fitq_multi_test_quantize_tokens(tokens, k, block_size, a_q, a_blocks)
	a_scales := make([]f32, tokens * n_blocks)
	defer delete(a_scales)
	a_sums := make([]i32, tokens * n_blocks)
	defer delete(a_sums)
	for token in 0 ..< tokens {
		for block in 0 ..< n_blocks {
			index := token * n_blocks + block
			a_scales[index] = a_blocks[index].scale
			a_sums[index] = a_blocks[index].sum
		}
	}

	aidx := make([]f32, tokens * n)
	defer delete(aidx)
	bidx := make([]f32, tokens * n)
	defer delete(bidx)
	fitq_multi_reference_into(&quant.Fitq_Matrix{
		code = Code, n = n, k = k, unit = spec.default_unit, rot_in = 1, rot_out = 1,
		a8_block_size = block_size, streams = streams_a, s_row = s_row_a,
	}, a_q, a_blocks, block_size, tokens, aidx)
	fitq_multi_reference_into(&quant.Fitq_Matrix{
		code = Code, n = n, k = k, unit = spec.default_unit, rot_in = 1, rot_out = 1,
		a8_block_size = block_size, streams = streams_b, s_row = s_row_b,
	}, a_q, a_blocks, block_size, tokens, bidx)

	weight_prefix_words :: 4
	weight_off_a := align
	weight_size_a := u64((weight_prefix_words + len(streams_a)) * 4)
	weight_off_b := fitq_multi_align_up(weight_off_a + weight_size_a, align)
	weight_size_b := u64(len(streams_b) * 4)
	weight_bytes := make([]u8, int(weight_off_b + weight_size_b))
	defer delete(weight_bytes)
	copy(weight_bytes[weight_off_a + u64(weight_prefix_words * 4):weight_off_a + weight_size_a],
		mem.slice_to_bytes(streams_a))
	copy(weight_bytes[weight_off_b:weight_off_b + weight_size_b],
		mem.slice_to_bytes(streams_b))
	weight_buf, _ := create_buffer(&ctx, u64(len(weight_bytes)), .Device_Local)
	defer destroy_buffer(&ctx, &weight_buf)
	upload_bytes(&ctx, &weight_buf, weight_bytes)

	s_off_a := align
	s_size := u64(n * 4)
	s_off_b := fitq_multi_align_up(s_off_a + s_size, align)
	s_bytes := make([]u8, int(s_off_b + s_size))
	defer delete(s_bytes)
	copy(s_bytes[s_off_a:s_off_a + s_size], mem.slice_to_bytes(s_row_a))
	copy(s_bytes[s_off_b:s_off_b + s_size], mem.slice_to_bytes(s_row_b))
	s_buf, _ := create_buffer(&ctx, u64(len(s_bytes)), .Device_Local)
	defer destroy_buffer(&ctx, &s_buf)
	upload_bytes(&ctx, &s_buf, s_bytes)

	a_q_buf, _ := create_buffer(&ctx, u64(len(a_q)), .Device_Local)
	a_scales_buf, _ := create_buffer(&ctx, u64(len(a_scales) * 4), .Device_Local)
	a_sums_buf, _ := create_buffer(&ctx, u64(len(a_sums) * 4), .Device_Local)
	defer destroy_buffer(&ctx, &a_q_buf)
	defer destroy_buffer(&ctx, &a_scales_buf)
	defer destroy_buffer(&ctx, &a_sums_buf)
	upload_bytes(&ctx, &a_q_buf, mem.slice_to_bytes(a_q))
	upload_bytes(&ctx, &a_scales_buf, mem.slice_to_bytes(a_scales))
	upload_bytes(&ctx, &a_sums_buf, mem.slice_to_bytes(a_sums))

	out_off_a := align
	out_size_a := u64(tokens * n * 4)
	out_off_b := fitq_multi_align_up(out_off_a + out_size_a, align)
	out_size_b := u64((3 + tokens * n) * 4)
	out_bytes := make([]u8, int(out_off_b + out_size_b))
	defer delete(out_bytes)
	out_buf, _ := create_buffer(&ctx, u64(len(out_bytes)), .Device_Local)
	defer destroy_buffer(&ctx, &out_buf)
	upload_bytes(&ctx, &out_buf, out_bytes)

	pipeline, pipe_err := create_fitq_multi_pipeline(&ctx, Code)
	testing.expectf(t, pipe_err == .None, "pipeline: %s", vk_error_string(pipe_err))
	if pipe_err != .None {
		return
	}
	defer destroy_compute_pipeline(&ctx, &pipeline)

	aq_range := Buffer_Range{buffer = &a_q_buf, size = u64(len(a_q))}
	scales_range := Buffer_Range{buffer = &a_scales_buf, size = u64(len(a_scales) * 4)}
	sums_range := Buffer_Range{buffer = &a_sums_buf, size = u64(len(a_sums) * 4)}
	ranges_a := [FITQ_MULTI_BINDING_COUNT]Buffer_Range{
		{buffer = &weight_buf, offset = weight_off_a, size = weight_size_a},
		{buffer = &s_buf, offset = s_off_a, size = s_size},
		aq_range, scales_range, sums_range,
		{buffer = &out_buf, offset = out_off_a, size = out_size_a},
	}
	ranges_b := [FITQ_MULTI_BINDING_COUNT]Buffer_Range{
		{buffer = &weight_buf, offset = weight_off_b, size = weight_size_b},
		{buffer = &s_buf, offset = s_off_b, size = s_size},
		aq_range, scales_range, sums_range,
		{buffer = &out_buf, offset = out_off_b, size = out_size_b},
	}
	params_a, plan := fitq_multi_params(
		n, k, block_size, tokens, 0, weight_prefix_words, spec.default_unit, spec.centre)
	params_b, _ := fitq_multi_params(
		n, k, block_size, tokens, 3, 0, spec.default_unit, spec.centre)

	cmd, cmd_err := cmd_begin(&ctx)
	testing.expect(t, cmd_err == .None)
	err_a := cmd_fitq_multi(&cmd, &pipeline, Code, ranges_a[:], params_a, plan)
	testing.expectf(t, err_a == .None, "first dispatch: %s", vk_error_string(err_a))
	err_b := cmd_fitq_multi(&cmd, &pipeline, Code, ranges_b[:], params_b, plan)
	testing.expectf(t, err_b == .None, "second dispatch: %s", vk_error_string(err_b))
	testing.expect(t, cmd_end_and_submit(&cmd) == .None)

	got := make([]u8, len(out_bytes))
	defer delete(got)
	testing.expect(t, download_bytes(&ctx, &out_buf, got) == .None)
	got_a := slice.reinterpret([]f32, got[int(out_off_a):int(out_off_a + out_size_a)])
	got_b := slice.reinterpret([]f32, got[int(out_off_b):int(out_off_b + out_size_b)])
	fitq_multi_test_expect(t, got_a, 0, aidx, "offset dispatch A")
	fitq_multi_test_expect(t, got_b, 3, bidx, "offset dispatch B")
	for value in got_b[:3] {
		testing.expectf(t, value == 0.0, "offset dispatch B wrote its prefix")
	}
}

@(test)
test_fitq_plain8_multi_and_rotate_parity :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)
	if !ctx.caps.push_descriptor || ctx.cmd_push_descriptor_set == nil {
		return
	}

	plain8_pipe, p_err := create_fitq_plain8_multi_pipeline(&ctx)
	testing.expectf(t, p_err == .None, "plain8 pipeline: %s", vk_error_string(p_err))
	if p_err != .None {
		return
	}
	defer destroy_compute_pipeline(&ctx, &plain8_pipe)

	rot_pipe, r_err := create_fitq_rotate_m_pipeline(&ctx)
	testing.expectf(t, r_err == .None, "rotate_m pipeline: %s", vk_error_string(r_err))
	if r_err != .None {
		return
	}
	defer destroy_compute_pipeline(&ctx, &rot_pipe)

	unrot_pipe, u_err := create_fitq_unrotate_m_pipeline(&ctx)
	testing.expectf(t, u_err == .None, "unrotate_m pipeline: %s", vk_error_string(u_err))
	if u_err != .None {
		return
	}
	defer destroy_compute_pipeline(&ctx, &unrot_pipe)

	shapes := [4][3]int{
		{256, 8192, 5},
		{8192, 256, 9},
		{2048, 4096, 3},
		{2040, 384, 12}, // Partial row and token tiles, odd block count.
	}
	for shape in shapes {
		n, k, tokens := shape[0], shape[1], shape[2]
		weights := make([]u8, n * k)
		scales := make([]f32, n)
		x := make([]f32, tokens * k)
		ref := make([]f32, tokens * n)
		got := make([]f32, tokens * n)
		defer delete(weights)
		defer delete(scales)
		defer delete(x)
		defer delete(ref)
		defer delete(got)

		state: u32 = 0x9E3779B9 + u32(n * 31 + k)
		for &w in weights {
			state = state * 1664525 + 1013904223
			w = u8((state >> 24) & 0xFF)
		}
		for &s, i in scales {
			s = 0.01 + f32((i * 7) % 13) * 0.005
		}
		for &v, i in x {
			v = math.sin(f32(i) * 0.13) * 0.75 + math.cos(f32(i) * 0.03) * 0.25
		}
		for tok in 0 ..< tokens {
			for row in 0 ..< n {
				acc: f32 = 0.0
				wbase := row * k
				xbase := tok * k
				for col in 0 ..< k {
					acc += (f32(weights[wbase + col]) - 128.0) * x[xbase + col]
				}
				ref[tok * n + row] = scales[row] * acc
			}
		}

		w_buf, _ := create_buffer(&ctx, u64(len(weights)), .Device_Local)
		s_buf, _ := create_buffer(&ctx, u64(len(scales) * 4), .Device_Local)
		x_buf, _ := create_buffer(&ctx, u64(len(x) * 4), .Device_Local)
		o_buf, _ := create_buffer(&ctx, u64(len(got) * 4), .Device_Local)
		defer destroy_buffer(&ctx, &w_buf)
		defer destroy_buffer(&ctx, &s_buf)
		defer destroy_buffer(&ctx, &x_buf)
		defer destroy_buffer(&ctx, &o_buf)
		testing.expect(t, upload_bytes(&ctx, &w_buf, weights) == .None)
		testing.expect(t, upload_bytes(&ctx, &s_buf, slice.reinterpret([]u8, scales)) == .None)
		testing.expect(t, upload_bytes(&ctx, &x_buf, slice.reinterpret([]u8, x)) == .None)

		cmd, cmd_err := cmd_begin(&ctx)
		testing.expect(t, cmd_err == .None)
		d_err := cmd_fitq_plain8_multi(
			&cmd, &plain8_pipe,
			Buffer_Range{buffer = &w_buf, size = u64(len(weights))},
			Buffer_Range{buffer = &s_buf, size = u64(len(scales) * 4)},
			Buffer_Range{buffer = &x_buf, size = u64(len(x) * 4)},
			Buffer_Range{buffer = &o_buf, size = u64(len(got) * 4)},
			n, k, tokens, 0,
		)
		testing.expectf(t, d_err == .None, "plain8 %dx%d: %s", n, k, vk_error_string(d_err))
		testing.expect(t, cmd_end_and_submit(&cmd) == .None)
		testing.expect(t, download_bytes(&ctx, &o_buf, slice.reinterpret([]u8, got)) == .None)
		max_err: f32 = 0.0
		for v, i in ref {
			e := math.abs(got[i] - v)
			tol := f32(2e-3) * (1.0 + math.abs(v))
			if e > max_err {
				max_err = e
			}
			testing.expectf(t, e <= tol, "plain8 %dx%d idx %d: gpu=%f cpu=%f", n, k, i, got[i], v)
			if e > tol {
				break
			}
		}
	}

	// Verify multi-row rotate + unrotate round-trip with V-head permutation.
	width :: 1024
	rows :: 4
	x := make([]f32, rows * width)
	signs := make([]u32, width / 32)
	got := make([]f32, rows * width)
	defer delete(x)
	defer delete(signs)
	defer delete(got)
	for &v, i in x {
		v = math.sin(f32(i) * 0.17) + math.cos(f32(i) * 0.05) * 0.5
	}
	for &w, i in signs {
		w = u32(0xA55A3CC3) ~ (u32(i) * 0x10204081)
	}
	x_buf, _ := create_buffer(&ctx, u64(len(x) * 4), .Device_Local)
	mid_buf, _ := create_buffer(&ctx, u64(len(x) * 4), .Device_Local)
	out_buf, _ := create_buffer(&ctx, u64(len(x) * 4), .Device_Local)
	s_buf, _ := create_buffer(&ctx, u64(len(signs) * 4), .Device_Local)
	defer destroy_buffer(&ctx, &x_buf)
	defer destroy_buffer(&ctx, &mid_buf)
	defer destroy_buffer(&ctx, &out_buf)
	defer destroy_buffer(&ctx, &s_buf)
	testing.expect(t, upload_bytes(&ctx, &x_buf, slice.reinterpret([]u8, x)) == .None)
	testing.expect(t, upload_bytes(&ctx, &s_buf, slice.reinterpret([]u8, signs)) == .None)

	cmd, cmd_err := cmd_begin(&ctx)
	testing.expect(t, cmd_err == .None)
	xr := Buffer_Range{buffer = &x_buf, size = u64(len(x) * 4)}
	mr := Buffer_Range{buffer = &mid_buf, size = u64(len(x) * 4)}
	or := Buffer_Range{buffer = &out_buf, size = u64(len(x) * 4)}
	sr := Buffer_Range{buffer = &s_buf, size = u64(len(signs) * 4)}
	testing.expect(t, cmd_fitq_rotate_m(&cmd, &rot_pipe, xr, sr, mr, width, rows, 4, 2, 0) == .None)
	cmd_barrier_compute_buffers(&cmd, {&mid_buf})
	testing.expect(t, cmd_fitq_unrotate_m(&cmd, &unrot_pipe, mr, sr, or, width, rows, 1.0, false, 4, 2, 0) == .None)
	cmd_barrier_compute_buffers(&cmd, {&out_buf})
	testing.expect(t, cmd_fitq_unrotate_m(&cmd, &unrot_pipe, mr, sr, or, width, rows, 0.5, true, 4, 2, 0) == .None)
	testing.expect(t, cmd_end_and_submit(&cmd) == .None)
	testing.expect(t, download_bytes(&ctx, &out_buf, slice.reinterpret([]u8, got)) == .None)
	for v, i in x {
		want := v * 1.5
		testing.expectf(t, math.abs(got[i] - want) <= 1e-4 * (1.0 + math.abs(want)),
			"rot/unrot idx %d: gpu=%f want=%f", i, got[i], want)
	}
}

@(test)
fitq_multi_trace_batch_bounds :: proc(t: ^testing.T) {
	testing.expect_value(t, fitq_multi_trace_batch(3, 1), 3)
	testing.expect_value(t, fitq_multi_trace_batch(16, 1), 16)
	testing.expect_value(t, fitq_multi_trace_batch(17, 1), 64)
	testing.expect_value(t, fitq_multi_trace_batch(300, 5), 320)
}

@(test)
fitq_gather_rows_copies_each_bucket :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)
	if !ctx.caps.push_descriptor || ctx.cmd_push_descriptor_set == nil {
		return
	}
	// The scales of one row have 256 bytes, the largest alignment that a device can need.
	K :: 1024
	BLOCK :: 16
	SRC_ROWS :: 9
	DST_ROWS :: 8
	WORDS := [3]int{K / 4, K / BLOCK, K / BLOCK}
	ids := [?]u32{7, 0, 3, 8, 8, 1}
	buckets := [?]Fitq_Gather_Bucket{{0, 1, 2}, {2, 4, 4}}

	pipeline, pipe_err := create_fitq_gather_rows_pipeline(&ctx)
	testing.expect_value(t, pipe_err, Vk_Error.None)
	defer destroy_compute_pipeline(&ctx, &pipeline)
	ids_buf, _ := create_buffer(&ctx, size_of(ids), .Device_Local)
	defer destroy_buffer(&ctx, &ids_buf)
	testing.expect(t, upload_bytes(&ctx, &ids_buf, slice.reinterpret([]u8, ids[:])) == .None)
	src, dst: [3]Buffer
	defer for i in 0 ..< 3 {
		destroy_buffer(&ctx, &src[i])
		destroy_buffer(&ctx, &dst[i])
	}
	for words, i in WORDS {
		src[i], _ = create_buffer(&ctx, u64(SRC_ROWS * words * 4), .Device_Local)
		dst[i], _ = create_buffer(&ctx, u64(DST_ROWS * words * 4), .Device_Local)
		data := make([]u32, max(SRC_ROWS, DST_ROWS) * words, context.temp_allocator)
		testing.expect(t, upload_bytes(&ctx, &dst[i], slice.reinterpret([]u8, data[:DST_ROWS*words])) == .None)
		for &v, j in data {
			v = u32((i + 1) << 24 + j + 1)
		}
		testing.expect(t, upload_bytes(&ctx, &src[i], slice.reinterpret([]u8, data[:SRC_ROWS*words])) == .None)
	}
	command, cmd_err := cmd_begin(&ctx)
	testing.expect_value(t, cmd_err, Vk_Error.None)
	testing.expect_value(t, cmd_fitq_gather_rows(
		&command, &pipeline, {buffer = &ids_buf},
		{{buffer = &src[0]}, {buffer = &src[1]}, {buffer = &src[2]}},
		{{buffer = &dst[0]}, {buffer = &dst[1]}, {buffer = &dst[2]}},
		K, BLOCK, buckets[:],
	), Vk_Error.None)
	testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.None)
	rows := [DST_ROWS]int{-1, 7, 0, -1, 3, 8, 8, 1}
	for words, i in WORDS {
		got := make([]u32, DST_ROWS * words, context.temp_allocator)
		testing.expect(t, download_bytes(&ctx, &dst[i], slice.reinterpret([]u8, got)) == .None)
		for v, j in got {
			row := rows[j/words]
			want := row < 0 ? 0 : u32((i + 1) << 24 + row*words + j%words + 1)
			testing.expectf(t, v == want, "part %d row %d word %d: %x, want %x", i, j/words, j%words, v, want)
		}
	}
}
