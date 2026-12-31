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
