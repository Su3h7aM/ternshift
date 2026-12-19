package vk

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import "../quant"

// Numeric parity for the generic LoRA delta kernel: every A/B dtype
// combination is dispatched on the GPU and checked against a CPU reference
// that reads the same stored F32/F16/BF16 bytes through arbitrary byte offsets
// and row strides.

@(private)
LoRA_Delta_Test_Pipelines :: struct {
	a:     [3]Compute_Pipeline,
	b:     [3]Compute_Pipeline,
	a_ok:  [3]bool,
	b_ok:  [3]bool,
}

@(private)
lora_delta_test_pipeline_create :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	shader_name: string,
) -> (pipeline: Compute_Pipeline, ok: bool) {
	return lora_delta_test_pipeline_create_n(t, ctx, shader_name, 5)
}

@(private)
lora_delta_test_pipeline_create_n :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	shader_name: string,
	bindings: int,
) -> (pipeline: Compute_Pipeline, ok: bool) {
	shader, shader_err := load_shader(shader_name, ctx = ctx)
	if shader_err != .None {
		fmt.printfln("skipping LoRA delta test: %s; run `mise run shaders` first", vk_error_string(shader_err))
		return {}, false
	}
	defer destroy_shader(&shader)
	created, pipeline_err := create_compute_pipeline(
		ctx, shader, bindings, u32(size_of(LoRA_Delta_Params)), true,
	)
	if pipeline_err != .None {
		testing.expectf(t, false, "%s pipeline: %s", shader_name, vk_error_string(pipeline_err))
		return {}, false
	}
	return created, true
}

@(private)
lora_delta_test_pipelines_destroy :: proc(ctx: ^Compute_Context, pipelines: ^LoRA_Delta_Test_Pipelines) {
	for index in 0 ..< len(pipelines.a) {
		if pipelines.a_ok[index] {
			destroy_compute_pipeline(ctx, &pipelines.a[index])
		}
		if pipelines.b_ok[index] {
			destroy_compute_pipeline(ctx, &pipelines.b[index])
		}
	}
	pipelines^ = {}
}

@(private)
lora_delta_test_pipelines_load :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
) -> (pipelines: LoRA_Delta_Test_Pipelines, ok: bool) {
	formats := [3]string{"f32", "f16", "bf16"}
	for format, index in formats {
		a_pipeline, a_ok := lora_delta_test_pipeline_create(
			t, ctx, fmt.tprintf("lora_delta_a_%s.spv", format),
		)
		if !a_ok {
			lora_delta_test_pipelines_destroy(ctx, &pipelines)
			return {}, false
		}
		pipelines.a[index] = a_pipeline
		pipelines.a_ok[index] = true
		b_pipeline, b_ok := lora_delta_test_pipeline_create(
			t, ctx, fmt.tprintf("lora_delta_b_%s.spv", format),
		)
		if !b_ok {
			lora_delta_test_pipelines_destroy(ctx, &pipelines)
			return {}, false
		}
		pipelines.b[index] = b_pipeline
		pipelines.b_ok[index] = true
	}
	return pipelines, true
}

@(private)
lora_delta_test_elem_bytes :: proc(format: LoRA_Delta_Format) -> int {
	switch format {
	case .F32:
		return 4
	case .F16, .BF16:
		return 2
	}
	return 0
}

@(private)
lora_delta_test_put_u16 :: proc(bytes: []u8, offset: int, value: u16) {
	bytes[offset] = u8(value)
	bytes[offset + 1] = u8(value >> 8)
}

@(private)
lora_delta_test_put_u32 :: proc(bytes: []u8, offset: int, value: u32) {
	bytes[offset] = u8(value)
	bytes[offset + 1] = u8(value >> 8)
	bytes[offset + 2] = u8(value >> 16)
	bytes[offset + 3] = u8(value >> 24)
}

@(private)
lora_delta_test_get_u16 :: proc(bytes: []u8, offset: int) -> u16 {
	return u16(bytes[offset]) | (u16(bytes[offset + 1]) << 8)
}

@(private)
lora_delta_test_get_u32 :: proc(bytes: []u8, offset: int) -> u32 {
	return u32(bytes[offset]) |
		(u32(bytes[offset + 1]) << 8) |
		(u32(bytes[offset + 2]) << 16) |
		(u32(bytes[offset + 3]) << 24)
}

@(private)
lora_delta_test_read_f32 :: proc(bytes: []u8, offset: int, format: LoRA_Delta_Format) -> f32 {
	switch format {
	case .F32:
		return transmute(f32)lora_delta_test_get_u32(bytes, offset)
	case .F16:
		return quant.f16_to_f32(lora_delta_test_get_u16(bytes, offset))
	case .BF16:
		return quant.bf16_to_f32(lora_delta_test_get_u16(bytes, offset))
	}
	return 0
}

@(private)
lora_delta_test_write_f32 :: proc(bytes: []u8, offset: int, value: f32) {
	lora_delta_test_put_u32(bytes, offset, transmute(u32)value)
}

@(private)
lora_delta_test_encode_matrix :: proc(
	bytes: []u8,
	offset, row_stride, rows, cols: int,
	format: LoRA_Delta_Format,
	values: []f32,
) {
	elem := lora_delta_test_elem_bytes(format)
	for row in 0 ..< rows {
		for col in 0 ..< cols {
			value := values[row*cols + col]
			at := offset + row*row_stride + col*elem
			switch format {
			case .F32:
				lora_delta_test_put_u32(bytes, at, transmute(u32)value)
			case .F16:
				lora_delta_test_put_u16(bytes, at, quant.f32_to_f16(value))
			case .BF16:
				lora_delta_test_put_u16(bytes, at, quant.f32_to_bf16(value))
			}
		}
	}
}

@(private)
lora_delta_test_cpu_reference :: proc(
	a_values, b_values: []f32,
	src_bytes: []u8,
	src_offset, src_stride: int,
	dst_bytes: []u8,
	dst_offset, dst_stride: int,
	tokens, rows, cols, rank: int,
	scale: f32,
	rounds: int,
) {
	tmp := make([]f32, rank)
	defer delete(tmp)
	for _ in 0 ..< rounds {
		for token in 0 ..< tokens {
			for r in 0 ..< rank {
				sum: f32 = 0
				for col in 0 ..< cols {
					src_value := lora_delta_test_read_f32(
						src_bytes, src_offset + token*src_stride + col*4, .F32,
					)
					sum += a_values[r*cols + col] * src_value
				}
				tmp[r] = sum
			}
			for row in 0 ..< rows {
				sum: f32 = 0
				for r in 0 ..< rank {
					sum += b_values[row*rank + r] * tmp[r]
				}
				at := dst_offset + token*dst_stride + row*4
				before := lora_delta_test_read_f32(dst_bytes, at, .F32)
				lora_delta_test_write_f32(dst_bytes, at, before + scale * sum)
			}
		}
	}
}

@(private)
lora_delta_test_upload :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	bytes: []u8,
) -> (buffer: Buffer, ok: bool) {
	created, create_err := create_buffer(ctx, u64(len(bytes)), .Device_Local)
	if create_err != .None {
		testing.expectf(t, false, "LoRA delta create buffer: %s", vk_error_string(create_err))
		return {}, false
	}
	if upload_err := upload_bytes(ctx, &created, bytes); upload_err != .None {
		testing.expectf(t, false, "LoRA delta upload buffer: %s", vk_error_string(upload_err))
		destroy_buffer(ctx, &created)
		return {}, false
	}
	return created, true
}

@(private)
lora_delta_test_case :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline_a, pipeline_b: ^Compute_Pipeline,
	a_format, b_format: LoRA_Delta_Format,
	a_seed, b_seed: int,
	tokens, rows, cols, rank: int,
	scale: f32,
	rounds: int,
) -> bool {
	a_elem := lora_delta_test_elem_bytes(a_format)
	b_elem := lora_delta_test_elem_bytes(b_format)
	a_offset := 3 + a_seed*2
	a_stride := cols*a_elem + 7 + a_seed
	b_offset := 5 + b_seed*2
	b_stride := rank*b_elem + 11 + b_seed
	src_offset := 3
	src_stride := cols*4 + 5
	dst_offset := 12
	dst_stride := rows*4 + 16
	tmp_offset := 8
	tmp_stride := rank*4 + 8

	a_values := make([]f32, rank*cols)
	defer delete(a_values)
	b_values := make([]f32, rows*rank)
	defer delete(b_values)
	src_values := make([]f32, tokens*cols)
	defer delete(src_values)
	dst_values := make([]f32, tokens*rows)
	defer delete(dst_values)
	for index in 0 ..< len(src_values) {
		src_values[index] = f32((index*5)%13 - 6)*0.25 + f32(index%7)*0.03125
	}
	for index in 0 ..< len(dst_values) {
		dst_values[index] = f32((index*3)%11 - 5)*0.375 + 1.25
	}

	a_size := a_offset + rank*a_stride + 64
	b_size := b_offset + rows*b_stride + 64
	src_size := src_offset + tokens*src_stride + 64
	dst_size := dst_offset + tokens*dst_stride + 64
	tmp_size := tmp_offset + tokens*tmp_stride + 64

	a_bytes := make([]u8, a_size)
	defer delete(a_bytes)
	b_bytes := make([]u8, b_size)
	defer delete(b_bytes)
	src_bytes := make([]u8, src_size)
	defer delete(src_bytes)
	dst_bytes := make([]u8, dst_size)
	defer delete(dst_bytes)
	for &byte in a_bytes {
		byte = 0x5A
	}
	for &byte in b_bytes {
		byte = 0xA5
	}
	for &byte in src_bytes {
		byte = 0x3F
	}
	for index in 0 ..< len(dst_bytes) {
		dst_bytes[index] = u8((index*13 + 7) % 251)
	}
	for token in 0 ..< tokens {
		for col in 0 ..< cols {
			lora_delta_test_write_f32(
				src_bytes, src_offset + token*src_stride + col*4,
				src_values[token*cols + col],
			)
		}
		for row in 0 ..< rows {
			lora_delta_test_write_f32(
				dst_bytes, dst_offset + token*dst_stride + row*4,
				dst_values[token*rows + row],
			)
		}
	}
	for index in 0 ..< len(a_values) {
		a_values[index] = f32((index*7)%19 - 9)*0.125 + f32(index%5)*0.0625
	}
	lora_delta_test_encode_matrix(
		a_bytes, a_offset, a_stride, rank, cols, a_format, a_values,
	)
	for row in 0 ..< rank {
		for col in 0 ..< cols {
			a_values[row*cols + col] = lora_delta_test_read_f32(
				a_bytes, a_offset + row*a_stride + col*a_elem, a_format,
			)
		}
	}
	for index in 0 ..< len(b_values) {
		b_values[index] = f32((index*11)%17 - 8)*0.125 - f32(index%3)*0.0625
	}
	lora_delta_test_encode_matrix(
		b_bytes, b_offset, b_stride, rows, rank, b_format, b_values,
	)
	for row in 0 ..< rows {
		for col in 0 ..< rank {
			b_values[row*rank + col] = lora_delta_test_read_f32(
				b_bytes, b_offset + row*b_stride + col*b_elem, b_format,
			)
		}
	}

	expected := make([]u8, dst_size)
	defer delete(expected)
	copy(expected, dst_bytes)
	lora_delta_test_cpu_reference(
		a_values, b_values,
		src_bytes, src_offset, src_stride,
		expected, dst_offset, dst_stride,
		tokens, rows, cols, rank, scale, rounds,
	)

	a_buffer, a_ok := lora_delta_test_upload(t, ctx, a_bytes)
	if !a_ok {
		return false
	}
	defer destroy_buffer(ctx, &a_buffer)
	b_buffer, b_ok := lora_delta_test_upload(t, ctx, b_bytes)
	if !b_ok {
		return false
	}
	defer destroy_buffer(ctx, &b_buffer)
	src_buffer, src_ok := lora_delta_test_upload(t, ctx, src_bytes)
	if !src_ok {
		return false
	}
	defer destroy_buffer(ctx, &src_buffer)
	dst_buffer, dst_ok := lora_delta_test_upload(t, ctx, dst_bytes)
	if !dst_ok {
		return false
	}
	defer destroy_buffer(ctx, &dst_buffer)
	tmp_init := make([]f32, tmp_size / size_of(f32))
	defer delete(tmp_init)
	for &value in tmp_init {
		value = 1.75
	}
	tmp_buffer, tmp_ok := lora_delta_test_upload(t, ctx, slice.to_bytes(tmp_init))
	if !tmp_ok {
		return false
	}
	defer destroy_buffer(ctx, &tmp_buffer)

	params := LoRA_Delta_Params{
		tokens     = u32(tokens),
		rows       = u32(rows),
		cols       = u32(cols),
		rank       = u32(rank),
		a_offset   = u32(a_offset),
		b_offset   = u32(b_offset),
		src_offset = u32(src_offset),
		dst_offset = u32(dst_offset),
		tmp_offset = u32(tmp_offset),
		a_stride   = u32(a_stride),
		b_stride   = u32(b_stride),
		src_stride = u32(src_stride),
		dst_stride = u32(dst_stride),
		tmp_stride = u32(tmp_stride),
		scale      = scale,
	}
	bindings := [5]Buffer_Range{
		{buffer = &a_buffer},
		{buffer = &b_buffer},
		{buffer = &src_buffer},
		{buffer = &dst_buffer},
		{buffer = &tmp_buffer},
	}
	command, command_err := cmd_begin(ctx)
	if command_err != .None {
		testing.expectf(t, false, "LoRA delta cmd_begin: %s", vk_error_string(command_err))
		return false
	}
	for _ in 0 ..< rounds {
		if dispatch_err := lora_delta_dispatch(
			&command, pipeline_a, pipeline_b, bindings[:], params,
		); dispatch_err != .None {
			cmd_cancel(&command)
			testing.expectf(t, false, "LoRA delta dispatch: %s", vk_error_string(dispatch_err))
			return false
		}
	}
	if submit_err := cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "LoRA delta submit: %s", vk_error_string(submit_err))
		return false
	}

	got := make([]u8, dst_size)
	defer delete(got)
	if download_err := download_bytes(ctx, &dst_buffer, got); download_err != .None {
		testing.expectf(t, false, "LoRA delta download: %s", vk_error_string(download_err))
		return false
	}

	written := make([]bool, dst_size)
	defer delete(written)
	for token in 0 ..< tokens {
		for row in 0 ..< rows {
			at := dst_offset + token*dst_stride + row*4
			got_value := lora_delta_test_read_f32(got, at, .F32)
			want_value := lora_delta_test_read_f32(expected, at, .F32)
			tolerance := f32(1e-4) * max(f32(1), math.abs(want_value))
			if !testing.expectf(
				t, math.abs(got_value - want_value) <= tolerance,
				"LoRA delta A=%v B=%v %dx%d rank %d tokens %d dst[%d,%d] = %v, want %v",
				a_format, b_format, rows, cols, rank, tokens, token, row, got_value, want_value,
			) {
				return false
			}
			if scale == 0.0 && !testing.expectf(
				t, got_value == dst_values[token*rows + row],
				"LoRA delta A=%v B=%v zero scale changed dst[%d,%d]: %v, want %v",
				a_format, b_format, token, row, got_value, dst_values[token*rows + row],
			) {
				return false
			}
			for byte_index in 0 ..< 4 {
				written[at + byte_index] = true
			}
		}
	}
	for index in 0 ..< len(got) {
		if !written[index] && !testing.expectf(
			t, got[index] == dst_bytes[index],
			"LoRA delta A=%v B=%v wrote outside dst at byte %d: %d, want %d",
			a_format, b_format, index, got[index], dst_bytes[index],
		) {
			return false
		}
	}
	return true
}

@(test)
lora_delta_matches_cpu_for_all_operand_dtypes :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping LoRA delta GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	if !ctx.caps.push_descriptor {
		fmt.printfln("skipping LoRA delta GPU test: device has no push descriptors")
		return
	}
	pipelines, ok := lora_delta_test_pipelines_load(t, &ctx)
	if !ok {
		return
	}
	defer lora_delta_test_pipelines_destroy(&ctx, &pipelines)

	formats := [3]LoRA_Delta_Format{.F32, .F16, .BF16}
	for a_format, a_index in formats {
		for b_format, b_index in formats {
			if !lora_delta_test_case(
				t, &ctx, &pipelines.a[a_index], &pipelines.b[b_index],
				a_format, b_format, a_index, b_index,
				70, 7, 11, 3, -0.375, 1,
			) {
				return
			}
		}
	}
}

@(test)
lora_delta_accumulates_prefilled_output_over_repeated_dispatches :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping LoRA delta GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	if !ctx.caps.push_descriptor {
		fmt.printfln("skipping LoRA delta GPU test: device has no push descriptors")
		return
	}
	pipelines, ok := lora_delta_test_pipelines_load(t, &ctx)
	if !ok {
		return
	}
	defer lora_delta_test_pipelines_destroy(&ctx, &pipelines)
	_ = lora_delta_test_case(
		t, &ctx, &pipelines.a[1], &pipelines.b[2],
		.F16, .BF16, 2, 4,
		3, 5, 7, 2, 0.625, 2,
	)
}

@(private)
lora_delta_test_indexed_case :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	a_pipeline, b_indexed_pipeline: ^Compute_Pipeline,
	a_format, b_format: LoRA_Delta_Format,
	seed: int,
) -> bool {
	tokens := 3
	b_rows := 10
	cols := 11
	rank := 4
	scale := f32(-0.375)
	indices := [7]u32{9, 0, 4, 2, 8, 1, 6}
	indices_count := len(indices)
	a_elem := lora_delta_test_elem_bytes(a_format)
	b_elem := lora_delta_test_elem_bytes(b_format)
	a_offset := 3 + seed*4
	a_stride := cols*a_elem + 7 + seed
	b_offset := 5 + seed*2
	b_stride := rank*b_elem + 11 + seed
	src_offset := 3
	src_stride := cols*4 + 8
	dst_offset := 12
	dst_stride := (indices_count+5)*4
	tmp_stride := rank*4 + 8
	src_values := make([]f32, tokens*cols)
	defer delete(src_values)
	a_values := make([]f32, rank*cols)
	defer delete(a_values)
	b_values := make([]f32, b_rows*rank)
	defer delete(b_values)
	dst_values := make([]f32, tokens*(indices_count+5))
	defer delete(dst_values)
	for index in 0 ..< len(src_values) {
		src_values[index] = f32((index*5)%13 - 6)*0.25 + f32(index%7)*0.03125
	}
	for index in 0 ..< len(dst_values) {
		dst_values[index] = f32((index*3)%11 - 5)*0.375 + 1.25
	}
	a_size := a_offset + rank*a_stride + 64
	b_size := b_offset + b_rows*b_stride + 64
	src_size := src_offset + tokens*src_stride + 64
	dst_size := dst_offset + tokens*dst_stride + 64
	tmp_size := tokens*tmp_stride + 64
	a_bytes := make([]u8, a_size)
	defer delete(a_bytes)
	b_bytes := make([]u8, b_size)
	defer delete(b_bytes)
	src_bytes := make([]u8, src_size)
	defer delete(src_bytes)
	dst_bytes := make([]u8, dst_size)
	defer delete(dst_bytes)
	indices_bytes := make([]u8, indices_count*size_of(u32))
	defer delete(indices_bytes)
	for &byte in a_bytes {
		byte = 0x5A
	}
	for &byte in b_bytes {
		byte = 0xA5
	}
	for &byte in src_bytes {
		byte = 0x3F
	}
	for &byte in dst_bytes {
		byte = 0xA5
	}
	for token in 0 ..< tokens {
		for col in 0 ..< cols {
			lora_delta_test_write_f32(
				src_bytes, src_offset + token*src_stride + col*4,
				src_values[token*cols + col],
			)
		}
		for slot in 0 ..< indices_count+5 {
			lora_delta_test_write_f32(
				dst_bytes, dst_offset + token*dst_stride + slot*4,
				dst_values[token*(indices_count+5) + slot],
			)
		}
	}
	for index in 0 ..< len(a_values) {
		a_values[index] = f32((index*7)%19 - 9)*0.125 + f32(index%5)*0.0625
	}
	lora_delta_test_encode_matrix(a_bytes, a_offset, a_stride, rank, cols, a_format, a_values)
	for row in 0 ..< rank {
		for col in 0 ..< cols {
			a_values[row*cols + col] = lora_delta_test_read_f32(
				a_bytes, a_offset + row*a_stride + col*a_elem, a_format,
			)
		}
	}
	for index in 0 ..< len(b_values) {
		b_values[index] = f32((index*11)%17 - 8)*0.125 - f32(index%3)*0.0625
	}
	lora_delta_test_encode_matrix(b_bytes, b_offset, b_stride, b_rows, rank, b_format, b_values)
	for row in 0 ..< b_rows {
		for col in 0 ..< rank {
			b_values[row*rank + col] = lora_delta_test_read_f32(
				b_bytes, b_offset + row*b_stride + col*b_elem, b_format,
			)
		}
	}
	for id, index in indices {
		lora_delta_test_put_u32(indices_bytes, index*size_of(u32), id)
	}
	expected := make([]u8, dst_size)
	defer delete(expected)
	copy(expected, dst_bytes)
	tmp := make([]f32, rank)
	defer delete(tmp)
	for token in 0 ..< tokens {
		for r in 0 ..< rank {
			sum: f32
			for col in 0 ..< cols {
				src_value := lora_delta_test_read_f32(
					src_bytes, src_offset + token*src_stride + col*4, .F32,
				)
				sum += a_values[r*cols + col] * src_value
			}
			tmp[r] = sum
		}
		for slot in 0 ..< indices_count {
			row := int(indices[slot])
			sum: f32
			for r in 0 ..< rank {
				sum += b_values[row*rank + r] * tmp[r]
			}
			at := dst_offset + token*dst_stride + slot*4
			before := lora_delta_test_read_f32(expected, at, .F32)
			lora_delta_test_write_f32(expected, at, before + scale*sum)
		}
	}
	a_buffer, a_ok := lora_delta_test_upload(t, ctx, a_bytes)
	if !a_ok {
		return false
	}
	defer destroy_buffer(ctx, &a_buffer)
	b_buffer, b_ok := lora_delta_test_upload(t, ctx, b_bytes)
	if !b_ok {
		return false
	}
	defer destroy_buffer(ctx, &b_buffer)
	src_buffer, src_ok := lora_delta_test_upload(t, ctx, src_bytes)
	if !src_ok {
		return false
	}
	defer destroy_buffer(ctx, &src_buffer)
	dst_buffer, dst_ok := lora_delta_test_upload(t, ctx, dst_bytes)
	if !dst_ok {
		return false
	}
	defer destroy_buffer(ctx, &dst_buffer)
	indices_buffer, indices_ok := lora_delta_test_upload(t, ctx, indices_bytes)
	if !indices_ok {
		return false
	}
	defer destroy_buffer(ctx, &indices_buffer)
	tmp_init := make([]f32, tmp_size / size_of(f32))
	defer delete(tmp_init)
	for &value in tmp_init {
		value = 1.75
	}
	tmp_buffer, tmp_ok := lora_delta_test_upload(t, ctx, slice.to_bytes(tmp_init))
	if !tmp_ok {
		return false
	}
	defer destroy_buffer(ctx, &tmp_buffer)
	params := LoRA_Delta_Params{
		tokens     = u32(tokens),
		rows       = u32(indices_count),
		cols       = u32(cols),
		rank       = u32(rank),
		a_offset   = u32(a_offset),
		b_offset   = u32(b_offset),
		src_offset = u32(src_offset),
		dst_offset = u32(dst_offset),
		tmp_offset = 0,
		a_stride   = u32(a_stride),
		b_stride   = u32(b_stride),
		src_stride = u32(src_stride),
		dst_stride = u32(dst_stride),
		tmp_stride = u32(tmp_stride),
		scale      = scale,
	}
	bindings := [6]Buffer_Range{
		{buffer = &a_buffer},
		{buffer = &b_buffer},
		{buffer = &src_buffer},
		{buffer = &dst_buffer},
		{buffer = &tmp_buffer},
		{buffer = &indices_buffer},
	}
	command, command_err := cmd_begin(ctx)
	if command_err != .None {
		testing.expectf(t, false, "indexed LoRA delta cmd_begin: %s", vk_error_string(command_err))
		return false
	}
	if dispatch_err := lora_delta_dispatch_indexed_b(
		&command, a_pipeline, b_indexed_pipeline, bindings[:], params,
	); dispatch_err != .None {
		cmd_cancel(&command)
		testing.expectf(t, false, "indexed LoRA delta dispatch: %s", vk_error_string(dispatch_err))
		return false
	}
	if submit_err := cmd_end_and_submit(&command); submit_err != .None {
		testing.expectf(t, false, "indexed LoRA delta submit: %s", vk_error_string(submit_err))
		return false
	}
	got := make([]u8, dst_size)
	defer delete(got)
	if download_err := download_bytes(ctx, &dst_buffer, got); download_err != .None {
		testing.expectf(t, false, "indexed LoRA delta download: %s", vk_error_string(download_err))
		return false
	}
	written := make([]bool, dst_size)
	defer delete(written)
	for token in 0 ..< tokens {
		for slot in 0 ..< indices_count {
			at := dst_offset + token*dst_stride + slot*4
			got_value := lora_delta_test_read_f32(got, at, .F32)
			want_value := lora_delta_test_read_f32(expected, at, .F32)
			tolerance := f32(1e-4) * max(f32(1), math.abs(want_value))
			if !testing.expectf(
				t, math.abs(got_value-want_value) <= tolerance,
				"indexed B A=%v B=%v slot %d token %d = %v, want %v",
				a_format, b_format, slot, token, got_value, want_value,
			) {
				return false
			}
			for byte_index in 0 ..< 4 {
				written[at + byte_index] = true
			}
		}
	}
	for index in 0 ..< len(got) {
		if !written[index] && !testing.expectf(
			t, got[index] == dst_bytes[index],
			"indexed B A=%v B=%v wrote outside shortlist slots at byte %d: %d, want %d",
			a_format, b_format, index, got[index], dst_bytes[index],
		) {
			return false
		}
	}
	return true
}

@(test)
lora_delta_indexed_b_matches_cpu_and_leaves_other_slots :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping indexed LoRA delta GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	if !ctx.caps.push_descriptor {
		fmt.printfln("skipping indexed LoRA delta GPU test: device has no push descriptors")
		return
	}
	formats := [3]struct {
		format: LoRA_Delta_Format,
		name:   string,
	}{
		{.F32, "f32"},
		{.F16, "f16"},
		{.BF16, "bf16"},
	}
	a_pipes: [3]Compute_Pipeline
	b_pipes: [3]Compute_Pipeline
	defer {
		for index in 0 ..< 3 {
			if a_pipes[index].pipeline != 0 {
				destroy_compute_pipeline(&ctx, &a_pipes[index])
			}
			if b_pipes[index].pipeline != 0 {
				destroy_compute_pipeline(&ctx, &b_pipes[index])
			}
		}
	}
	all_ok := true
	for format, index in formats {
		a_pipe, a_ok := lora_delta_test_pipeline_create_n(
			t, &ctx, fmt.tprintf("lora_delta_a_%s.spv", format.name), 5,
		)
		b_pipe, b_ok := lora_delta_test_pipeline_create_n(
			t, &ctx, fmt.tprintf("lora_delta_b_indexed_%s.spv", format.name), 6,
		)
		a_pipes[index] = a_pipe
		b_pipes[index] = b_pipe
		if !a_ok || !b_ok {
			all_ok = false
		}
	}
	if !all_ok {
		return
	}
	for a_format, a_index in formats {
		for b_format, b_index in formats {
			if !lora_delta_test_indexed_case(
				t, &ctx, &a_pipes[a_index], &b_pipes[b_index],
				a_format.format, b_format.format, a_index*3+b_index,
			) {
				return
			}
		}
	}
	// Binding-count validation rejects a generic B pipeline on the indexed path.
	params := LoRA_Delta_Params{tokens = 1, rows = 1, cols = 1, rank = 1}
	dummy, dummy_err := create_buffer(&ctx, 64, .Device_Local)
	if dummy_err != .None {
		testing.expectf(t, false, "indexed LoRA delta validation buffer: %s", vk_error_string(dummy_err))
		return
	}
	defer destroy_buffer(&ctx, &dummy)
	ranges := [6]Buffer_Range{
		{buffer = &dummy}, {buffer = &dummy}, {buffer = &dummy},
		{buffer = &dummy}, {buffer = &dummy}, {buffer = &dummy},
	}
	command, command_err := cmd_begin(&ctx)
	if command_err != .None {
		testing.expectf(t, false, "indexed LoRA delta validation cmd_begin: %s", vk_error_string(command_err))
		return
	}
	defer cmd_cancel(&command)
	generic_b, generic_ok := lora_delta_test_pipeline_create_n(
		t, &ctx, "lora_delta_b_f32.spv", 5,
	)
	if !generic_ok {
		testing.expect(t, false, "generic B pipeline must load")
		return
	}
	defer destroy_compute_pipeline(&ctx, &generic_b)
	testing.expect_value(
		t,
		lora_delta_dispatch_indexed_b(&command, &a_pipes[0], &generic_b, ranges[:], params),
		Vk_Error.Invalid_Binding_Count,
	)
}
