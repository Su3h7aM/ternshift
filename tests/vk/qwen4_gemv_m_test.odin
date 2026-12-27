package vk

import "core:math"
import "core:fmt"
import "core:testing"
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
		{"IQ3_XXS", 3, 512, {"gemv_iq3_xxs_m2.spv", "gemv_iq3_xxs_m3.spv", "gemv_iq3_xxs_m4.spv", "gemv_iq3_xxs_m5.spv"}, "gemv_m_iq3_xxs.spv"},
		{"IQ3_XXS", 6, 2048, {"gemv_iq3_xxs_m2.spv", "gemv_iq3_xxs_m3.spv", "gemv_iq3_xxs_m4.spv", "gemv_iq3_xxs_m5.spv"}, "gemv_m_iq3_xxs.spv"},
		{"IQ3_S", 3, 256, {"gemv_iq3_s_m2.spv", "gemv_iq3_s_m3.spv", "gemv_iq3_s_m4.spv", "gemv_iq3_s_m5.spv"}, "gemv_m_iq3_s.spv"},
		{"IQ2_XXS", 4, 768, {"gemv_iq2_xxs_m2.spv", "gemv_iq2_xxs_m3.spv", "gemv_iq2_xxs_m4.spv", "gemv_iq2_xxs_m5.spv"}, "gemv_m_iq2_xxs.spv"},
		{"IQ2_XS", 5, 1024, {"gemv_iq2_xs_m2.spv", "gemv_iq2_xs_m3.spv", "gemv_iq2_xs_m4.spv", "gemv_iq2_xs_m5.spv"}, "gemv_m_iq2_xs.spv"},
		{"IQ2_S", 6, 2048, {"gemv_iq2_s_m2.spv", "gemv_iq2_s_m3.spv", "gemv_iq2_s_m4.spv", "gemv_iq2_s_m5.spv"}, "gemv_m_iq2_s.spv"},
		{"IQ1_S", 4, 512, {"gemv_iq1_s_m2.spv", "gemv_iq1_s_m3.spv", "gemv_iq1_s_m4.spv", "gemv_iq1_s_m5.spv"}, "gemv_m_iq1_s.spv"},
		{"IQ1_M", 3, 768, {"gemv_iq1_m_m2.spv", "gemv_iq1_m_m3.spv", "gemv_iq1_m_m4.spv", "gemv_iq1_m_m5.spv"}, "gemv_m_iq1_m.spv"},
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
