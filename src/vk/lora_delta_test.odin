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
	a:     [LORA_DELTA_FORMAT_COUNT]Compute_Pipeline,
	b:     [LORA_DELTA_FORMAT_COUNT]Compute_Pipeline,
	a_ok:  [LORA_DELTA_FORMAT_COUNT]bool,
	b_ok:  [LORA_DELTA_FORMAT_COUNT]bool,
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
	formats := [LORA_DELTA_FORMAT_COUNT]string{"f32", "f16", "bf16", "q4_k", "q8_0"}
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
	case .Q4_K, .Q8_0:
		return 0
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
	case .Q4_K, .Q8_0:
		return 0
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
			case .Q4_K, .Q8_0:
				unreachable()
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

@(private)
lora_delta_test_fill_q4_k_row :: proc(row: []u8, seed: int) {
	assert(len(row) > 0 && len(row) % LORA_DELTA_Q4_K_BLOCK_BYTES == 0)
	for base := 0; base < len(row); base += LORA_DELTA_Q4_K_BLOCK_BYTES {
		block := base / LORA_DELTA_Q4_K_BLOCK_BYTES
		d := f32(1 + (seed + block)%5)/1024.0
		dmin := f32(1 + (seed + 2*block)%3)/2048.0
		lora_delta_test_put_u16(row, base, quant.f32_to_f16(d))
		lora_delta_test_put_u16(row, base + 2, quant.f32_to_f16(dmin))
		for index in 0 ..< 12 {
			row[base + 4 + index] = u8((seed*13 + block*7 + index*11) % 64)
		}
		for index in 0 ..< 128 {
			row[base + 16 + index] = u8((seed*17 + block*31 + index*29) % 256)
		}
	}
}

@(private)
lora_delta_test_fill_q8_0_row :: proc(row: []u8, seed: int) {
	assert(len(row) > 0 && len(row) % LORA_DELTA_Q8_0_HOST_BLOCK_BYTES == 0)
	for base := 0; base < len(row); base += LORA_DELTA_Q8_0_HOST_BLOCK_BYTES {
		block := base / LORA_DELTA_Q8_0_HOST_BLOCK_BYTES
		d := f32(1 + (seed + block)%4)/512.0
		lora_delta_test_put_u16(row, base, quant.f32_to_f16(d))
		for index in 0 ..< 32 {
			row[base + 2 + index] = u8((seed*5 + block*13 + index*7) % 256)
		}
	}
}

@(private)
lora_delta_test_encode_quantized_matrix :: proc(
	bytes: []u8,
	rows, cols: int,
	format: LoRA_Delta_Format,
	seed: int,
) -> bool {
	host_row, host_ok := lora_delta_operand_host_bytes(format, cols)
	if !host_ok || rows <= 0 || len(bytes) != rows*host_row {
		return false
	}
	for row in 0 ..< rows {
		row_bytes := bytes[row*host_row:][:host_row]
		switch format {
		case .Q4_K:
			lora_delta_test_fill_q4_k_row(row_bytes, seed + row*17)
		case .Q8_0:
			lora_delta_test_fill_q8_0_row(row_bytes, seed + row*17)
		case .F32, .F16, .BF16:
			return false
		}
	}
	return true
}

@(private)
lora_delta_test_decode_quantized_matrix :: proc(
	bytes: []u8,
	rows, cols: int,
	format: LoRA_Delta_Format,
	values: []f32,
) -> bool {
	host_row, host_ok := lora_delta_operand_host_bytes(format, cols)
	if !host_ok || rows <= 0 || cols <= 0 ||
	   len(bytes) != rows*host_row || len(values) != rows*cols {
		return false
	}
	for row in 0 ..< rows {
		row_bytes := bytes[row*host_row:][:host_row]
		dst := values[row*cols:][:cols]
		switch format {
		case .Q4_K:
			quant.dequantize_row_q4_k(slice.reinterpret([]quant.Block_Q4_K, row_bytes), dst)
		case .Q8_0:
			quant.dequantize_row_q8_0(slice.reinterpret([]quant.Block_Q8_0, row_bytes), dst)
		case .F32, .F16, .BF16:
			return false
		}
	}
	return true
}

@(private)
LoRA_Delta_Test_Matrix :: struct {
	host_bytes:   []u8,
	device_bytes: []u8,
	values:       []f32,
	offset:       int,
	stride:       int,
}

@(private)
lora_delta_test_matrix_destroy :: proc(m: ^LoRA_Delta_Test_Matrix) {
	delete(m.host_bytes)
	delete(m.device_bytes)
	delete(m.values)
	m^ = {}
}

@(private)
lora_delta_test_matrix_build :: proc(
	rows, cols: int,
	format: LoRA_Delta_Format,
	seed: int,
	offset_pad: int,
	stride_pad: int,
) -> (m: LoRA_Delta_Test_Matrix, ok: bool) {
	if rows <= 0 || cols <= 0 || offset_pad < 0 || stride_pad < 0 {
		return {}, false
	}
	host_row, host_ok := lora_delta_operand_host_bytes(format, cols)
	device_row, device_ok := lora_delta_operand_device_bytes(format, cols)
	if !host_ok || !device_ok || stride_pad > max(int)-device_row ||
	   rows > max(int)/host_row || rows*cols > max(int)/size_of(f32) {
		return {}, false
	}
	m.offset = offset_pad
	m.stride = device_row + stride_pad
	if rows-1 > (max(int)-offset_pad-device_row-64)/m.stride {
		return {}, false
	}
	device_tail := offset_pad + (rows-1)*m.stride + device_row + 64
	m.host_bytes = make([]u8, rows*host_row)
	m.device_bytes = make([]u8, device_tail)
	m.values = make([]f32, rows*cols)
	committed := false
	defer if !committed {
		lora_delta_test_matrix_destroy(&m)
	}
	for &byte in m.device_bytes {
		byte = 0x5A
	}
	switch format {
	case .F32, .F16, .BF16:
		for index in 0 ..< len(m.values) {
			m.values[index] =
				f32((index*7 + seed*3)%19 - 9)*0.125 +
				f32((index + seed)%5)*0.0625
		}
		lora_delta_test_encode_matrix(
			m.host_bytes, 0, host_row, rows, cols, format, m.values,
		)
		elem := lora_delta_test_elem_bytes(format)
		for row in 0 ..< rows {
			for col in 0 ..< cols {
				m.values[row*cols + col] = lora_delta_test_read_f32(
					m.host_bytes, row*host_row + col*elem, format,
				)
			}
		}
	case .Q4_K, .Q8_0:
		if !lora_delta_test_encode_quantized_matrix(
			m.host_bytes, rows, cols, format, seed,
		) || !lora_delta_test_decode_quantized_matrix(
			m.host_bytes, rows, cols, format, m.values,
		) {
			return {}, false
		}
	}
	for row in 0 ..< rows {
		raw_row := m.host_bytes[row*host_row:][:host_row]
		dst_row := m.device_bytes[m.offset + row*m.stride:][:device_row]
		if !lora_delta_prepare_operand(format, raw_row, nil, cols, dst_row) {
			return {}, false
		}
	}
	committed = true
	return m, true
}

@(private)
LoRA_Delta_Test_Quantized_Case :: struct {
	a_format, b_format:        LoRA_Delta_Format,
	a_seed, b_seed:            int,
	tokens, rows, cols, rank:  int,
	scale:                     f32,
	rounds:                    int,
}

@(private)
lora_delta_test_quantized_case :: proc(
	t: ^testing.T,
	ctx: ^Compute_Context,
	pipeline_a, pipeline_b: ^Compute_Pipeline,
	test_case: LoRA_Delta_Test_Quantized_Case,
) -> bool {
	a_matrix, a_ok := lora_delta_test_matrix_build(
		test_case.rank, test_case.cols, test_case.a_format, test_case.a_seed,
		4 + test_case.a_seed, 8 + test_case.a_seed*4,
	)
	if !testing.expectf(t, a_ok, "build quantized A %v", test_case.a_format) {
		return false
	}
	defer lora_delta_test_matrix_destroy(&a_matrix)
	b_matrix, b_ok := lora_delta_test_matrix_build(
		test_case.rows, test_case.rank, test_case.b_format, test_case.b_seed,
		8 + test_case.b_seed*4, 4 + test_case.b_seed,
	)
	if !testing.expectf(t, b_ok, "build quantized B %v", test_case.b_format) {
		return false
	}
	defer lora_delta_test_matrix_destroy(&b_matrix)

	tokens := test_case.tokens
	rows := test_case.rows
	cols := test_case.cols
	rank := test_case.rank
	src_offset := 3
	src_stride := cols*4 + 5
	dst_offset := 12
	dst_stride := rows*4 + 16
	tmp_offset := 8
	tmp_stride := rank*4 + 8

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

	src_size := src_offset + tokens*src_stride + 64
	dst_size := dst_offset + tokens*dst_stride + 64
	tmp_size := tmp_offset + tokens*tmp_stride + 64
	src_bytes := make([]u8, src_size)
	defer delete(src_bytes)
	dst_bytes := make([]u8, dst_size)
	defer delete(dst_bytes)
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

	expected := make([]u8, dst_size)
	defer delete(expected)
	copy(expected, dst_bytes)
	lora_delta_test_cpu_reference(
		a_matrix.values, b_matrix.values,
		src_bytes, src_offset, src_stride,
		expected, dst_offset, dst_stride,
		tokens, rows, cols, rank, test_case.scale, test_case.rounds,
	)

	a_buffer, a_ok_upload := lora_delta_test_upload(t, ctx, a_matrix.device_bytes)
	if !a_ok_upload {
		return false
	}
	defer destroy_buffer(ctx, &a_buffer)
	b_buffer, b_ok_upload := lora_delta_test_upload(t, ctx, b_matrix.device_bytes)
	if !b_ok_upload {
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
	tmp_init := make([]f32, tmp_size/size_of(f32))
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
		a_offset   = u32(a_matrix.offset),
		b_offset   = u32(b_matrix.offset),
		src_offset = u32(src_offset),
		dst_offset = u32(dst_offset),
		tmp_offset = u32(tmp_offset),
		a_stride   = u32(a_matrix.stride),
		b_stride   = u32(b_matrix.stride),
		src_stride = u32(src_stride),
		dst_stride = u32(dst_stride),
		tmp_stride = u32(tmp_stride),
		scale      = test_case.scale,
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
	for _ in 0 ..< test_case.rounds {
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
				test_case.a_format, test_case.b_format, rows, cols, rank, tokens,
				token, row, got_value, want_value,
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
			test_case.a_format, test_case.b_format, index, got[index], dst_bytes[index],
		) {
			return false
		}
	}
	return true
}

@(test)
lora_delta_quantized_matches_cpu_and_mixed_dtypes :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping quantized LoRA delta GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	if !ctx.caps.push_descriptor {
		fmt.printfln("skipping quantized LoRA delta GPU test: device has no push descriptors")
		return
	}
	pipelines, ok := lora_delta_test_pipelines_load(t, &ctx)
	if !ok {
		return
	}
	defer lora_delta_test_pipelines_destroy(&ctx, &pipelines)

	cases := []LoRA_Delta_Test_Quantized_Case{
		{.Q4_K, .F16, 1, 2, 3, 5, 512, 32, -0.375, 1},
		{.Q8_0, .Q8_0, 3, 4, 3, 7, 96, 32, 0.625, 1},
		{.Q4_K, .Q8_0, 4, 1, 2, 5, 256, 32, -0.5, 1},
		{.F16, .Q8_0, 1, 3, 3, 5, 37, 32, -0.375, 1},
		{.Q8_0, .F16, 4, 2, 3, 5, 64, 32, 0.25, 2},
		{.F16, .Q4_K, 1, 2, 3, 5, 512, 256, -0.375, 1},
	}
	for test_case in cases {
		if !lora_delta_test_quantized_case(
			t, &ctx,
			&pipelines.a[int(test_case.a_format)],
			&pipelines.b[int(test_case.b_format)],
			test_case,
		) {
			return
		}
	}
}

@(test)
lora_delta_quantized_layout_and_prepare :: proc(t: ^testing.T) {
	sizes := []struct {
		format: LoRA_Delta_Format,
		elements, host, device: int,
	}{
		{.Q4_K, 256, 144, 144},
		{.Q4_K, 512, 288, 288},
		{.Q8_0, 32, 34, 36},
		{.Q8_0, 64, 68, 72},
	}
	for entry in sizes {
		host, host_ok := lora_delta_operand_host_bytes(entry.format, entry.elements)
		device, device_ok := lora_delta_operand_device_bytes(entry.format, entry.elements)
		if !testing.expectf(
			t, host_ok && device_ok, "%v size helpers must accept %d elements",
			entry.format, entry.elements,
		) {
			return
		}
		testing.expect_value(t, host, entry.host)
		testing.expect_value(t, device, entry.device)
	}
	_, q4_ok := lora_delta_operand_host_bytes(.Q4_K, 255)
	_, q8_ok := lora_delta_operand_host_bytes(.Q8_0, 33)
	testing.expect(t, !q4_ok && !q8_ok, "partial quantized rows must be rejected")

	testing.expect(t, lora_delta_operand_valid(.Q4_K, 256, 144, 256))
	testing.expect(t, lora_delta_operand_valid(.Q8_0, 32, 34, 32))
	testing.expect(t, !lora_delta_operand_valid(.Q8_0, 32, 36, 32))
	testing.expect(t, !lora_delta_operand_valid(.Q8_0, 32, 0, 32))
	testing.expect(t, !lora_delta_operand_valid(.Q4_K, 256, 0, 256))

	q8_raw := make([]u8, 34)
	defer delete(q8_raw)
	lora_delta_test_fill_q8_0_row(q8_raw, 7)
	q8_device := make([]u8, 36)
	defer delete(q8_device)
	testing.expect(t, lora_delta_prepare_operand(.Q8_0, q8_raw, nil, 32, q8_device))
	q8_want, q8_want_ok := quant.repack_q8_0_for_gpu(q8_raw)
	if !testing.expect(t, q8_want_ok, "Q8_0 GPU repack fixture must succeed") {
		return
	}
	defer delete(q8_want)
	testing.expect(t, slice.equal(q8_device, q8_want), "Q8_0 prepare must write the GPU block layout")
	testing.expect(t, !lora_delta_prepare_operand(.Q8_0, q8_raw[:33], nil, 32, q8_device))
	testing.expect(t, q8_device[2] == 0 && q8_device[3] == 0, "Q8_0 block padding must be zero")

	q4_raw := make([]u8, 144)
	defer delete(q4_raw)
	lora_delta_test_fill_q4_k_row(q4_raw, 11)
	q4_device := make([]u8, 144)
	defer delete(q4_device)
	testing.expect(t, lora_delta_prepare_operand(.Q4_K, q4_raw, nil, 256, q4_device))
	testing.expect(t, slice.equal(q4_device, q4_raw), "Q4_K prepare must preserve the GGML superblock")
}

@(test)
lora_delta_quantized_upload_repacks_q8_0 :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping quantized LoRA upload GPU test: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	target, target_err := create_buffer(&ctx, 256, .Device_Local)
	if !testing.expectf(t, target_err == .None, "create LoRA operand buffer: %s", vk_error_string(target_err)) {
		return
	}
	defer destroy_buffer(&ctx, &target)
	pattern := make([]u8, 256)
	defer delete(pattern)
	for &byte in pattern {
		byte = 0xA5
	}
	if err := upload_bytes(&ctx, &target, pattern); err != .None {
		testing.expectf(t, false, "seed LoRA operand buffer: %s", vk_error_string(err))
		return
	}

	q8_raw := make([]u8, 68)
	defer delete(q8_raw)
	lora_delta_test_fill_q8_0_row(q8_raw, 5)
	q8_want, q8_want_ok := quant.repack_q8_0_for_gpu(q8_raw)
	if !testing.expect(t, q8_want_ok, "Q8_0 upload repack fixture must succeed") {
		return
	}
	defer delete(q8_want)
	q8_staging, q8_staging_err := create_buffer(&ctx, 36, .Staging, {.TRANSFER_SRC})
	if !testing.expectf(
		t, q8_staging_err == .None, "create Q8_0 staging: %s", vk_error_string(q8_staging_err),
	) {
		return
	}
	defer destroy_buffer(&ctx, &q8_staging)
	if err := lora_delta_upload_operand(&ctx, &target, &q8_staging, 8, .Q8_0, q8_raw, nil, 64); err != .None {
		testing.expectf(t, false, "Q8_0 chunked upload: %s", vk_error_string(err))
		return
	}
	expected := make([]u8, 256)
	defer delete(expected)
	copy(expected, pattern)
	copy(expected[8:], q8_want)
	got := make([]u8, 256)
	defer delete(got)
	if err := download_bytes(&ctx, &target, got); err != .None {
		testing.expectf(t, false, "download Q8_0 upload: %s", vk_error_string(err))
		return
	}
	testing.expect(t, slice.equal(got, expected), "Q8_0 upload must repack blocks at the offset only")

	q4_raw := make([]u8, 144)
	defer delete(q4_raw)
	lora_delta_test_fill_q4_k_row(q4_raw, 13)
	q4_staging, q4_staging_err := create_buffer(&ctx, 144, .Staging, {.TRANSFER_SRC})
	if !testing.expectf(
		t, q4_staging_err == .None, "create Q4_K staging: %s", vk_error_string(q4_staging_err),
	) {
		return
	}
	defer destroy_buffer(&ctx, &q4_staging)
	testing.expect_value(
		t,
		lora_delta_upload_operand(&ctx, &target, &q8_staging, 96, .Q4_K, q4_raw, nil, 256),
		Vk_Error.Buffer_Too_Small,
	)
	if err := lora_delta_upload_operand(&ctx, &target, &q4_staging, 96, .Q4_K, q4_raw, nil, 256); err != .None {
		testing.expectf(t, false, "Q4_K upload: %s", vk_error_string(err))
		return
	}
	copy(expected[96:], q4_raw)
	if err := download_bytes(&ctx, &target, got); err != .None {
		testing.expectf(t, false, "download Q4_K upload: %s", vk_error_string(err))
		return
	}
	testing.expect(t, slice.equal(got, expected), "Q4_K upload must copy stored blocks unchanged")
}
