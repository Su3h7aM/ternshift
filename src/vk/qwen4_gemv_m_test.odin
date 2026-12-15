package vk

import "core:math"
import "core:fmt"
import "core:slice"
import "core:testing"
import "../quant"

@(test)
qwen4_gemv_m_matches_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 GEMV-M correctness: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	ROWS :: 13
	MAX_TOKENS :: 8
	INPUT_OFFSET :: 4
	OUTPUT_OFFSET :: 3
	for shape in ([10]struct{format: enum{Q8_0, BF16, IQ4_XS, Q6_K, F32}, cols: int, lanes_log2: u32}{
		{.Q8_0, 288, 0}, {.Q8_0, 2048, 6},
		{.BF16, 24, 2}, {.BF16, 2048, 6},
		{.IQ4_XS, 768, 3}, {.IQ4_XS, 2048, 6},
		{.Q6_K, 256, 3}, {.Q6_K, 2048, 6},
		{.F32, 64, 6}, {.F32, 2048, 6},
	}) {
		cols := shape.cols
		x := make([]f32, INPUT_OFFSET+cols*MAX_TOKENS)
		defer delete(x)
		qwen4_fill_activations(x)
		for value, index in x[INPUT_OFFSET:] {
			x[INPUT_OFFSET+index] = value * f32(index/cols+1)
		}
		want := make([]f32, ROWS*MAX_TOKENS)
		defer delete(want)

		bytes: []u8
		shader_name: string
		switch shape.format {
		case .Q8_0:
			shader_name = "qwen4_gemv_m_q8_0.spv"
			weights := make([]quant.Block_Q8_0, ROWS*cols/quant.QK8_0)
			defer delete(weights)
			for &block, index in weights {
				block.d = transmute(u16)f16(f32(index%7+1)/128)
				for &value, element in block.qs {
					value = i8((index*7+element*23)%256-128)
				}
			}
			for token in 0 ..< MAX_TOKENS {
				qwen4_reference_gemv_q8_0(weights, x[INPUT_OFFSET+token*cols:][:cols], want[token*ROWS:][:ROWS], ROWS, cols)
			}
			bytes = qwen4_gpu_q8_bytes(t, weights)
		case .BF16:
			shader_name = "qwen4_gemv_m_bf16.spv"
			weights := make([]u16, ROWS*cols)
			defer delete(weights)
			qwen4_fill_bf16_weights(weights)
			for token in 0 ..< MAX_TOKENS {
				qwen4_reference_gemv_bf16(weights, x[INPUT_OFFSET+token*cols:][:cols], want[token*ROWS:][:ROWS], ROWS, cols)
			}
			bytes = slice.clone(slice.to_bytes(weights))
		case .IQ4_XS:
			shader_name = "qwen4_gemv_m_iq4_xs.spv"
			weights := make([]quant.Block_IQ4_XS, ROWS*cols/quant.QK_K)
			defer delete(weights)
			qwen4_gemm_iq4_xs_fill_weights(weights)
			for token in 0 ..< MAX_TOKENS {
				qwen4_reference_gemv_iq4_xs(weights, x[INPUT_OFFSET+token*cols:][:cols], want[token*ROWS:][:ROWS], ROWS, cols)
			}
			bytes = slice.clone(slice.to_bytes(weights))
		case .Q6_K:
			shader_name = "lfm3_gemv_m_q6_k.spv"
			weights := make([]quant.Block_Q6_K, ROWS*cols/quant.QK_K)
			defer delete(weights)
			fill_gemv_q6(weights)
			for token in 0 ..< MAX_TOKENS {
				reference_gemv_q6(weights, x[INPUT_OFFSET+token*cols:][:cols], ROWS, cols, want[token*ROWS:][:ROWS])
			}
			bytes = slice.clone(slice.to_bytes(weights))
		case .F32:
			shader_name = "qwen4_gemv_m_f32.spv"
			weights := make([]f32, ROWS*cols)
			defer delete(weights)
			qwen4_gemv_m_f32_fixture(weights, x[INPUT_OFFSET:], want, ROWS, cols)
			bytes = slice.clone(slice.to_bytes(weights))
		}
		defer delete(bytes)

		Params :: struct #packed {
			n, k, output_offset, lanes_per_row_log2, m, x_offset: u32,
		}
		pipeline, ok := qwen4_pipeline_create(t, &ctx, shader_name, 3, size_of(Params))
		if !ok {
			return
		}
		defer qwen4_pipeline_destroy(&ctx, &pipeline)
		weight_buffer, weight_ok := qwen4_upload_raw(t, &ctx, bytes, GEMV_WEIGHT_TAIL_BYTES)
		if !weight_ok {
			return
		}
		defer destroy_buffer(&ctx, &weight_buffer)
		x_buffer, x_ok := qwen4_upload_f32(t, &ctx, x)
		if !x_ok {
			return
		}
		defer destroy_buffer(&ctx, &x_buffer)
		for tokens in 1 ..= MAX_TOKENS {
			active := &pipeline
			fixed: Qwen4_Test_Pipeline
			defer if active == &fixed {
				qwen4_pipeline_destroy(&ctx, &fixed)
			}
			if 2 <= tokens && tokens <= 5 && (shape.format == .Q8_0 || shape.format == .IQ4_XS) {
				buffer: [64]u8
				format := "q8_0" if shape.format == .Q8_0 else "iq4_xs"
				name := fmt.bprintf(buffer[:], "gemv_%s_m%d.spv", format, tokens)
				fixed_ok: bool
				fixed, fixed_ok = qwen4_pipeline_create(t, &ctx, name, 3, size_of(Params))
				if !fixed_ok {
					return
				}
				active = &fixed
			}
			out: [OUTPUT_OFFSET+ROWS*MAX_TOKENS+1]f32
			for &value in out {
				value = 12345
			}
			y_buffer, y_ok := qwen4_upload_f32(t, &ctx, out[:])
			if !y_ok {
				return
			}
			defer destroy_buffer(&ctx, &y_buffer)
			command, begin_err := cmd_begin(&ctx)
			if !testing.expect_value(t, begin_err, Vk_Error.None) {
				return
			}
			cmd_bind_pipeline(&command, &active.pipeline)
			bind_err := cmd_bind_buffers(&command, active.set, {&weight_buffer, &x_buffer, &y_buffer})
			if !testing.expect_value(t, bind_err, Vk_Error.None) {
				cmd_cancel(&command)
				return
			}
			params := Params{ROWS, u32(cols), OUTPUT_OFFSET, shape.lanes_log2, u32(tokens), INPUT_OFFSET/4}
			if active == &fixed && shape.format == .IQ4_XS {
				params.m = 0
			}
			cmd_push_constants(&command, &active.pipeline, &params, size_of(params))
			rows_per_group := 256 >> shape.lanes_log2
			if shape.format == .F32 {
				rows_per_group = gemv_f32_rows_per_workgroup(ROWS, cols)
			}
			cmd_dispatch(&command, u32((ROWS+rows_per_group-1)/rows_per_group))
			if !testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.None) {
				return
			}
			got, got_ok := qwen4_download_f32(t, &ctx, &y_buffer, len(out))
			if !got_ok {
				return
			}
			defer delete(got)
			for value, index in got {
				if index < OUTPUT_OFFSET || index >= OUTPUT_OFFSET+ROWS*tokens {
					testing.expect_value(t, value, out[index])
					continue
				}
				expected := want[index-OUTPUT_OFFSET]
				error := math.abs(value-expected)/max(math.abs(expected), 1)
				if !testing.expectf(t, error <= 1e-4, "%s K=%d M=%d output %d: got %v, want %v",
					shader_name, cols, tokens, index-OUTPUT_OFFSET, value, expected) {
					return
				}
			}
		}
	}
}

@(private)
qwen4_gemv_m_f32_fixture :: proc(weights, x, want: []f32, rows, cols: int) {
	for &value, index in weights {
		value = f32((index*13+7)%29-14) * 0.0625
	}
	for &expected, index in want {
		token, row := index/rows, index%rows
		sum: f32
		for col in 0 ..< cols {
			sum += weights[row*cols+col] * x[token*cols+col]
		}
		expected = sum
	}
}

@(test)
qwen4_gemv_m_lds_matches_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping Qwen4 GEMV-M LDS correctness: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	ROWS :: 19
	MAX_TOKENS :: 5
	INPUT_OFFSET :: 4
	OUTPUT_OFFSET :: 3
	Params :: struct #packed {
		n, k, output_offset, lanes_per_row_log2, m, x_offset: u32,
	}
	for shape in ([9]struct{format: enum{Q8_0_LDS, Q8_0_Small, BF16, Q6_K, F32}, cols, rows_per_group: int}{
		{.Q8_0_LDS, 256, 4}, {.Q8_0_LDS, 2048, 4},
		{.Q8_0_Small, 288, 1}, {.Q8_0_Small, 2080, 1},
		{.BF16, 256, 16}, {.BF16, 2048, 16},
		{.Q6_K, 256, 16}, {.Q6_K, 2048, 16},
		{.F32, 2048, 1},
	}) {
		cols := shape.cols
		x := make([]f32, INPUT_OFFSET+cols*MAX_TOKENS)
		defer delete(x)
		qwen4_fill_activations(x)
		for value, index in x[INPUT_OFFSET:] {
			x[INPUT_OFFSET+index] = value * f32(index/cols+1)
		}
		want := make([]f32, ROWS*MAX_TOKENS)
		defer delete(want)

		bytes: []u8
		shader_name: string
		switch shape.format {
		case .Q8_0_LDS, .Q8_0_Small:
			shader_name = shape.format == .Q8_0_LDS ? "qwen4_gemv_m_q8_0_lds.spv" : "qwen4_gemv_m_q8_0_small.spv"
			weights := make([]quant.Block_Q8_0, ROWS*cols/quant.QK8_0)
			defer delete(weights)
			for &block, index in weights {
				block.d = transmute(u16)f16(f32(index%7+1)/128)
				for &value, element in block.qs {
					value = i8((index*7+element*23)%256-128)
				}
			}
			for token in 0 ..< MAX_TOKENS {
				qwen4_reference_gemv_q8_0(weights, x[INPUT_OFFSET+token*cols:][:cols], want[token*ROWS:][:ROWS], ROWS, cols)
			}
			bytes = qwen4_gpu_q8_bytes(t, weights)
		case .BF16:
			shader_name = "qwen4_gemv_m_bf16_lds.spv"
			weights := make([]u16, ROWS*cols)
			defer delete(weights)
			qwen4_fill_bf16_weights(weights)
			for token in 0 ..< MAX_TOKENS {
				qwen4_reference_gemv_bf16(weights, x[INPUT_OFFSET+token*cols:][:cols], want[token*ROWS:][:ROWS], ROWS, cols)
			}
			bytes = slice.clone(slice.to_bytes(weights))
		case .Q6_K:
			shader_name = "qwen4_gemv_m_q6_k_lds.spv"
			weights := make([]quant.Block_Q6_K, ROWS*cols/quant.QK_K)
			defer delete(weights)
			fill_gemv_q6(weights)
			for token in 0 ..< MAX_TOKENS {
				reference_gemv_q6(weights, x[INPUT_OFFSET+token*cols:][:cols], ROWS, cols, want[token*ROWS:][:ROWS])
			}
			bytes = slice.clone(slice.to_bytes(weights))
		case .F32:
			shader_name = "qwen4_gemv_m_f32.spv"
			weights := make([]f32, ROWS*cols)
			defer delete(weights)
			qwen4_gemv_m_f32_fixture(weights, x[INPUT_OFFSET:], want, ROWS, cols)
			bytes = slice.clone(slice.to_bytes(weights))
		}
		defer delete(bytes)

		weight_buffer, weight_ok := qwen4_upload_raw(t, &ctx, bytes, GEMV_WEIGHT_TAIL_BYTES)
		if !weight_ok {
			return
		}
		defer destroy_buffer(&ctx, &weight_buffer)
		x_buffer, x_ok := qwen4_upload_f32(t, &ctx, x)
		if !x_ok {
			return
		}
		defer destroy_buffer(&ctx, &x_buffer)

		shader, shader_err := load_shader(shader_name, context.allocator, &ctx)
		if !testing.expect_value(t, shader_err, Vk_Error.None) {
			return
		}
		defer destroy_shader(&shader)

		for tokens in 1 ..= MAX_TOKENS {
			spec_shader := shader
			spec_shader.specialized_m = u32(tokens)
			pipeline, pipe_err := create_compute_pipeline(&ctx, spec_shader, 3, size_of(Params))
			if !testing.expect_value(t, pipe_err, Vk_Error.None) {
				return
			}
			defer destroy_compute_pipeline(&ctx, &pipeline)
			arena, arena_err := descriptor_arena_create(&ctx, 1, 3)
			if !testing.expect_value(t, arena_err, Vk_Error.None) {
				return
			}
			defer descriptor_arena_destroy(&ctx, &arena)
			set, set_err := descriptor_arena_allocate(&ctx, &arena, &pipeline)
			if !testing.expect_value(t, set_err, Vk_Error.None) {
				return
			}

			out: [OUTPUT_OFFSET+ROWS*MAX_TOKENS+1]f32
			for &value in out {
				value = 12345
			}
			y_buffer, y_ok := qwen4_upload_f32(t, &ctx, out[:])
			if !y_ok {
				return
			}
			defer destroy_buffer(&ctx, &y_buffer)
			command, begin_err := cmd_begin(&ctx)
			if !testing.expect_value(t, begin_err, Vk_Error.None) {
				return
			}
			cmd_bind_pipeline(&command, &pipeline)
			bind_err := cmd_bind_buffers(&command, set, {&weight_buffer, &x_buffer, &y_buffer})
			if !testing.expect_value(t, bind_err, Vk_Error.None) {
				cmd_cancel(&command)
				return
			}
			params := Params{ROWS, u32(cols), OUTPUT_OFFSET, 3, u32(tokens), INPUT_OFFSET/4}
			cmd_push_constants(&command, &pipeline, &params, size_of(params))
			cmd_dispatch(&command, u32((ROWS+shape.rows_per_group-1)/shape.rows_per_group))
			if !testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.None) {
				return
			}
			got, got_ok := qwen4_download_f32(t, &ctx, &y_buffer, len(out))
			if !got_ok {
				return
			}
			defer delete(got)
			for value, index in got {
				if index < OUTPUT_OFFSET || index >= OUTPUT_OFFSET+ROWS*tokens {
					testing.expect_value(t, value, out[index])
					continue
				}
				out_index := index-OUTPUT_OFFSET
				expected := want[out_index]
				error := math.abs(value-expected)/max(math.abs(expected), 1)
				if !testing.expectf(t, error <= 1e-4, "%s K=%d M=%d output %d: got %v, want %v",
					shader_name, cols, tokens, out_index, value, expected) {
					return
				}
			}
		}
	}
}
@(test)
qwen4_gemv_m_iq_generic_matches_cpu :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping IQ GEMV-M correctness: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	ROWS :: 13
	MAX_TOKENS :: 8
	INPUT_OFFSET :: 4
	OUTPUT_OFFSET :: 3
	Params :: struct #packed {
		n, k, output_offset, lanes_per_row_log2, m, x_offset: u32,
	}
	Shape :: struct {
		format:      string,
		lanes_log2:  u32,
		cols:        int,
		fixed_names: [4]string,
		dyn:          string,
	}
	shapes := [8]Shape{
		{"IQ3_XXS", 3, 512, {"gemv_iq3_xxs_m2.spv", "gemv_iq3_xxs_m3.spv", "gemv_iq3_xxs_m4.spv", "gemv_iq3_xxs_m5.spv"}, "qwen4_gemv_m_iq3_xxs.spv"},
		{"IQ3_XXS", 6, 2048, {"gemv_iq3_xxs_m2.spv", "gemv_iq3_xxs_m3.spv", "gemv_iq3_xxs_m4.spv", "gemv_iq3_xxs_m5.spv"}, "qwen4_gemv_m_iq3_xxs.spv"},
		{"IQ3_S", 3, 256, {"gemv_iq3_s_m2.spv", "gemv_iq3_s_m3.spv", "gemv_iq3_s_m4.spv", "gemv_iq3_s_m5.spv"}, "qwen4_gemv_m_iq3_s.spv"},
		{"IQ2_XXS", 4, 768, {"gemv_iq2_xxs_m2.spv", "gemv_iq2_xxs_m3.spv", "gemv_iq2_xxs_m4.spv", "gemv_iq2_xxs_m5.spv"}, "qwen4_gemv_m_iq2_xxs.spv"},
		{"IQ2_XS", 5, 1024, {"gemv_iq2_xs_m2.spv", "gemv_iq2_xs_m3.spv", "gemv_iq2_xs_m4.spv", "gemv_iq2_xs_m5.spv"}, "qwen4_gemv_m_iq2_xs.spv"},
		{"IQ2_S", 6, 2048, {"gemv_iq2_s_m2.spv", "gemv_iq2_s_m3.spv", "gemv_iq2_s_m4.spv", "gemv_iq2_s_m5.spv"}, "qwen4_gemv_m_iq2_s.spv"},
		{"IQ1_S", 4, 512, {"gemv_iq1_s_m2.spv", "gemv_iq1_s_m3.spv", "gemv_iq1_s_m4.spv", "gemv_iq1_s_m5.spv"}, "qwen4_gemv_m_iq1_s.spv"},
		{"IQ1_M", 3, 768, {"gemv_iq1_m_m2.spv", "gemv_iq1_m_m3.spv", "gemv_iq1_m_m4.spv", "gemv_iq1_m_m5.spv"}, "qwen4_gemv_m_iq1_m.spv"},
	}
	for shape in shapes {
		cols := shape.cols
		raw, decoded, _ := quant_decode_build_weights(shape.format, ROWS, cols)
		defer delete(raw)
		defer delete(decoded)

		x := make([]f32, INPUT_OFFSET+cols*MAX_TOKENS)
		defer delete(x)
		qwen4_fill_activations(x)
		for value, index in x[INPUT_OFFSET:] {
			x[INPUT_OFFSET+index] = value * f32(index/cols+1)
		}
		want := make([]f32, ROWS*MAX_TOKENS)
		defer delete(want)
		for token in 0 ..< MAX_TOKENS {
			for row in 0 ..< ROWS {
				sum: f32
				for col in 0 ..< cols {
					sum += decoded[row*cols+col] * x[INPUT_OFFSET+token*cols+col]
				}
				want[token*ROWS+row] = sum
			}
		}

		weight_buffer, weight_ok := qwen4_upload_raw(t, &ctx, raw, GEMV_WEIGHT_TAIL_BYTES)
		if !weight_ok {
			return
		}
		defer destroy_buffer(&ctx, &weight_buffer)
		x_buffer, x_ok := qwen4_upload_f32(t, &ctx, x)
		if !x_ok {
			return
		}
		defer destroy_buffer(&ctx, &x_buffer)

		for tokens in 1 ..= MAX_TOKENS {
			fixed := tokens >= 2 && tokens <= 5
			active_name := shape.dyn
			if fixed {
				active_name = shape.fixed_names[tokens-2]
			}
			pipeline, ok := qwen4_pipeline_create(t, &ctx, active_name, 3, size_of(Params))
			if !ok {
				return
			}
			out: [OUTPUT_OFFSET+ROWS*MAX_TOKENS+1]f32
			for &value in out {
				value = 12345
			}
			y_buffer, y_ok := qwen4_upload_f32(t, &ctx, out[:])
			if !y_ok {
				qwen4_pipeline_destroy(&ctx, &pipeline)
				return
			}
			command, begin_err := cmd_begin(&ctx)
			if !testing.expect_value(t, begin_err, Vk_Error.None) {
				destroy_buffer(&ctx, &y_buffer)
				qwen4_pipeline_destroy(&ctx, &pipeline)
				return
			}
			cmd_bind_pipeline(&command, &pipeline.pipeline)
			bind_err := cmd_bind_buffers(&command, pipeline.set, {&weight_buffer, &x_buffer, &y_buffer})
			if !testing.expect_value(t, bind_err, Vk_Error.None) {
				cmd_cancel(&command)
				destroy_buffer(&ctx, &y_buffer)
				qwen4_pipeline_destroy(&ctx, &pipeline)
				return
			}
			params := Params{ROWS, u32(cols), OUTPUT_OFFSET, shape.lanes_log2, u32(tokens), INPUT_OFFSET/4}
			cmd_push_constants(&command, &pipeline.pipeline, &params, size_of(params))
			rows_per_group := 256 >> shape.lanes_log2
			cmd_dispatch(&command, u32((ROWS+rows_per_group-1)/rows_per_group))
			if !testing.expect_value(t, cmd_end_and_submit(&command), Vk_Error.None) {
				destroy_buffer(&ctx, &y_buffer)
				qwen4_pipeline_destroy(&ctx, &pipeline)
				return
			}
			got, got_ok := qwen4_download_f32(t, &ctx, &y_buffer, len(out))
			destroy_buffer(&ctx, &y_buffer)
			qwen4_pipeline_destroy(&ctx, &pipeline)
			if !got_ok {
				return
			}
			for value, index in got {
				if index < OUTPUT_OFFSET || index >= OUTPUT_OFFSET+ROWS*tokens {
					testing.expect_value(t, value, out[index])
					continue
				}
				expected := want[index-OUTPUT_OFFSET]
				error := math.abs(value-expected)/max(math.abs(expected), 1)
				if !testing.expectf(t, error <= 1e-4, "%s K=%d M=%d output %d: got %v, want %v",
					active_name, cols, tokens, index-OUTPUT_OFFSET, value, expected) {
					delete(got)
					return
				}
			}
			delete(got)
		}
	}
}
