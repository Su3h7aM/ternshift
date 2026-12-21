package vk

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import "../quant"

@(private)
lora_delta_test_pipeline_create :: proc(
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
	indices: []u32,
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
			for slot in 0 ..< rows {
				row := int(indices[slot]) if len(indices) > 0 else slot
				sum: f32 = 0
				for r in 0 ..< rank {
					sum += b_values[row*rank + r] * tmp[r]
				}
				at := dst_offset + token*dst_stride + slot*4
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
LoRA_Delta_Test_Case :: struct {
	a_format, b_format:        LoRA_Delta_Format,
	a_seed, b_seed:            int,
	tokens, rows, cols, rank:  int,
	scale:                     f32,
	rounds:                    int,
}

@(private)
lora_delta_test_float_matrix :: proc(
	rows, cols: int, format: LoRA_Delta_Format, seed: int, is_b, indexed: bool,
) -> LoRA_Delta_Test_Matrix {
	elem := lora_delta_test_elem_bytes(format)
	offset := 5 + seed*2 if is_b else 3 + seed*(4 if indexed else 2)
	stride := cols*elem + (11 if is_b else 7) + seed
	bytes := make([]u8, offset + rows*stride + 64)
	for &byte in bytes {
		byte = 0xA5 if is_b else 0x5A
	}
	values := make([]f32, rows*cols)
	for &value, index in values {
		if is_b {
			value = f32((index*11)%17 - 8)*0.125 - f32(index%3)*0.0625
		} else {
			value = f32((index*7)%19 - 9)*0.125 + f32(index%5)*0.0625
		}
	}
	lora_delta_test_encode_matrix(bytes, offset, stride, rows, cols, format, values)
	for &value, index in values {
		at := offset + index/cols*stride + index%cols*elem
		value = lora_delta_test_read_f32(bytes, at, format)
	}
	return {device_bytes = bytes, values = values, offset = offset, stride = stride}
}

@(private)
lora_delta_test_case :: proc(
	t: ^testing.T, ctx: ^Compute_Context,
	pipeline_a, pipeline_b: ^Compute_Pipeline,
	test_case: LoRA_Delta_Test_Case, indices: []u32,
) -> bool {
	tokens, rows := test_case.tokens, test_case.rows
	cols, rank := test_case.cols, test_case.rank
	indexed := len(indices) > 0
	b_rows := 10 if indexed else rows
	a_matrix, b_matrix: LoRA_Delta_Test_Matrix
	defer lora_delta_test_matrix_destroy(&a_matrix)
	defer lora_delta_test_matrix_destroy(&b_matrix)
	if lora_delta_test_elem_bytes(test_case.a_format) == 0 || lora_delta_test_elem_bytes(test_case.b_format) == 0 {
		ok: bool
		a_matrix, ok = lora_delta_test_matrix_build(
			test_case.rank, test_case.cols, test_case.a_format, test_case.a_seed,
			4 + test_case.a_seed, 8 + test_case.a_seed*4,
		)
		if !testing.expectf(t, ok, "build quantized A %v", test_case.a_format) {
			return false
		}
		b_matrix, ok = lora_delta_test_matrix_build(
			test_case.rows, test_case.rank, test_case.b_format, test_case.b_seed,
			8 + test_case.b_seed*4, 4 + test_case.b_seed,
		)
		if !testing.expectf(t, ok, "build quantized B %v", test_case.b_format) {
			return false
		}
	} else {
		a_matrix = lora_delta_test_float_matrix(rank, cols, test_case.a_format, test_case.a_seed, false, indexed)
		b_matrix = lora_delta_test_float_matrix(b_rows, rank, test_case.b_format, test_case.b_seed, true, indexed)
	}
	src_offset := 3
	src_stride := cols*4 + (8 if indexed else 5)
	dst_offset := 12
	slots := rows + 5 if indexed else rows
	dst_stride := slots*4 if indexed else rows*4 + 16
	tmp_offset := 0 if indexed else 8
	tmp_stride := rank*4 + 8
	src_bytes := make([]u8, src_offset + tokens*src_stride + 64)
	defer delete(src_bytes)
	dst_size := dst_offset + tokens*dst_stride + 64
	dst_bytes := make([]u8, dst_size)
	defer delete(dst_bytes)
	for &byte in src_bytes {
		byte = 0x3F
	}
	for &byte, index in dst_bytes {
		byte = 0xA5 if indexed else u8((index*13 + 7) % 251)
	}
	for token in 0 ..< tokens {
		for col in 0 ..< cols {
			index := token*cols + col
			value := f32((index*5)%13 - 6)*0.25 + f32(index%7)*0.03125
			lora_delta_test_write_f32(src_bytes, src_offset + token*src_stride + col*4, value)
		}
		for slot in 0 ..< slots {
			index := token*slots + slot
			value := f32((index*3)%11 - 5)*0.375 + 1.25
			lora_delta_test_write_f32(dst_bytes, dst_offset + token*dst_stride + slot*4, value)
		}
	}
	expected := make([]u8, dst_size)
	defer delete(expected)
	copy(expected, dst_bytes)
	lora_delta_test_cpu_reference(
		a_matrix.values, b_matrix.values,
		src_bytes, src_offset, src_stride,
		expected, dst_offset, dst_stride,
		tokens, rows, cols, rank, test_case.scale, test_case.rounds, indices,
	)

	tmp_init := make([]f32, (tmp_offset + tokens*tmp_stride + 64)/4)
	defer delete(tmp_init)
	for &value in tmp_init {
		value = 1.75
	}
	inputs := [6][]u8{
		a_matrix.device_bytes, b_matrix.device_bytes, src_bytes, dst_bytes,
		slice.to_bytes(tmp_init), slice.to_bytes(indices),
	}
	buffers: [6]Buffer
	defer {
		for &buffer in buffers {
			destroy_buffer(ctx, &buffer)
		}
	}
	bindings: [6]Buffer_Range
	count := 6 if indexed else 5
	for bytes, index in inputs[:count] {
		buffer, ok := lora_delta_test_upload(t, ctx, bytes)
		if !ok {
			return false
		}
		buffers[index] = buffer
		bindings[index].buffer = &buffers[index]
	}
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
	command, command_err := cmd_begin(ctx)
	if command_err != .None {
		testing.expectf(t, false, "LoRA delta cmd_begin: %s", vk_error_string(command_err))
		return false
	}
	dispatch := lora_delta_dispatch_indexed_b if indexed else lora_delta_dispatch
	for _ in 0 ..< test_case.rounds {
		if dispatch_err := dispatch(
			&command, pipeline_a, pipeline_b, bindings[:count], params,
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
	if download_err := download_bytes(ctx, &buffers[3], got); download_err != .None {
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

@(private)
lora_delta_test_run :: proc(t: ^testing.T, cases: []LoRA_Delta_Test_Case, indices: []u32 = nil) {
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
	names := [LORA_DELTA_FORMAT_COUNT]string{"f32", "f16", "bf16", "q4_k", "q8_0"}
	a_pipes, b_pipes: [LORA_DELTA_FORMAT_COUNT]Compute_Pipeline
	defer {
		for index in 0 ..< len(names) {
			destroy_compute_pipeline(&ctx, &a_pipes[index])
			destroy_compute_pipeline(&ctx, &b_pipes[index])
		}
	}
	indexed := len(indices) > 0
	for entry in cases {
		a_index, b_index := int(entry.a_format), int(entry.b_format)
		if a_pipes[a_index].pipeline == 0 {
			ok: bool
			a_pipes[a_index], ok = lora_delta_test_pipeline_create(
				t, &ctx, fmt.tprintf("lora_delta_a_%s.spv", names[a_index]), 5,
			)
			if !ok {
				return
			}
		}
		if b_pipes[b_index].pipeline == 0 {
			ok: bool
			prefix := "b_indexed" if indexed else "b"
			b_pipes[b_index], ok = lora_delta_test_pipeline_create(
				t, &ctx, fmt.tprintf("lora_delta_%s_%s.spv", prefix, names[b_index]), 6 if indexed else 5,
			)
			if !ok {
				return
			}
		}
		if !lora_delta_test_case(t, &ctx, &a_pipes[a_index], &b_pipes[b_index], entry, indices) {
			return
		}
	}
	if !indexed {
		return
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
	generic_b, generic_ok := lora_delta_test_pipeline_create(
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

@(test)
lora_delta_matches_cpu_for_all_operand_dtypes :: proc(t: ^testing.T) {
	lora_delta_test_run(t, {
		{.F32, .F16, 0, 1, 70, 7, 11, 3, -0.375, 1},
		{.F32, .BF16, 0, 2, 70, 7, 11, 3, -0.375, 1},
		{.F16, .BF16, 1, 2, 70, 7, 11, 3, -0.375, 1},
		{.BF16, .F32, 2, 0, 70, 7, 11, 3, -0.375, 1},
		{.F16, .BF16, 2, 4, 3, 5, 7, 2, 0.625, 2},
		{.Q4_K, .F16, 1, 2, 3, 5, 512, 32, -0.375, 1},
		{.Q8_0, .Q8_0, 3, 4, 3, 7, 96, 32, 0.625, 1},
		{.Q4_K, .Q8_0, 4, 1, 2, 5, 256, 32, -0.5, 1},
		{.F16, .Q8_0, 1, 3, 3, 5, 37, 32, -0.375, 1},
		{.Q8_0, .F16, 4, 2, 3, 5, 64, 32, 0.25, 2},
		{.F16, .Q4_K, 1, 2, 3, 5, 512, 256, -0.375, 1},
	})
}

@(test)
lora_delta_indexed_b_matches_cpu_and_leaves_other_slots :: proc(t: ^testing.T) {
	lora_delta_test_run(t, {
		{.F32, .F32, 0, 0, 3, 7, 11, 4, -0.375, 1},
		{.F32, .F16, 1, 1, 3, 7, 11, 4, -0.375, 1},
		{.F16, .F32, 3, 3, 3, 7, 11, 4, -0.375, 1},
		{.F16, .F16, 4, 4, 3, 7, 11, 4, -0.375, 1},
		{.F16, .BF16, 5, 5, 3, 7, 11, 4, -0.375, 1},
		{.BF16, .F16, 7, 7, 3, 7, 11, 4, -0.375, 1},
		{.BF16, .BF16, 8, 8, 3, 7, 11, 4, -0.375, 1},
	}, {9, 0, 4, 2, 8, 1, 6})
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
	testing.expect(t, slice.equal(q8_device[:2], q8_raw[:2]) && slice.equal(q8_device[4:], q8_raw[2:]))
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

	pattern := make([]u8, 256)
	defer delete(pattern)
	for &byte in pattern {
		byte = 0xA5
	}
	target, ok := lora_delta_test_upload(t, &ctx, pattern)
	if !ok {
		return
	}
	defer destroy_buffer(&ctx, &target)

	q8_raw := make([]u8, 68)
	defer delete(q8_raw)
	lora_delta_test_fill_q8_0_row(q8_raw, 5)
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
	for block in 0 ..< 2 {
		raw := q8_raw[block*34:][:34]
		device := expected[8 + block*36:][:36]
		copy(device[:2], raw[:2])
		device[2], device[3] = 0, 0
		copy(device[4:], raw[2:])
	}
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
