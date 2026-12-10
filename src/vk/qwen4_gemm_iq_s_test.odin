package vk

import "core:math"
import "core:slice"
import "core:testing"
import "../quant"

@(test)
qwen4_gemm_iq_s_matches_dequantized :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)
	rows, cols := 5, 512
	for kind in 0..<2 {
		blocks3 := make([]quant.Block_IQ3_S, rows*cols/256)
		blocks2 := make([]quant.Block_IQ2_S, rows*cols/256)
		decoded := make([]f32, rows*cols)
		for &block, index in blocks3 {
			block.d = quant.f32_to_f16(0.015625)
			for &value, i in block.qs { value = u8((index*31+i*37)%256) }
			for &value, i in block.qh { value = u8((index*17+i*73)%256) }
			for &value, i in block.signs { value = u8((index*43+i*41)%256) }
			for &value, i in block.scales { value = u8((index*19+i*59)%256) }
		}
		for &block, index in blocks2 {
			block.d = quant.f32_to_f16(0.015625)
			for &value, i in block.qs { value = u8((index*31+i*37)%256) }
			for &value, i in block.qh { value = u8((index*17+i*73)%256) }
			for &value, i in block.scales { value = u8((index*19+i*59)%256) }
		}
		name := "qwen4_gemm_iq3_s.spv"
		bytes := slice.to_bytes(blocks3)
		quant.dequantize_row_iq3_s(blocks3, decoded)
		if kind == 1 {
			name = "qwen4_gemm_iq2_s.spv"
			bytes = slice.to_bytes(blocks2)
			quant.dequantize_row_iq2_s(blocks2, decoded)
		}
		pipeline, ok := qwen4_pipeline_create(t, &ctx, name, 3, u32(size_of(Qwen4_GEMM_IQ4_XS_Params)))
		if ok {
			weight_buffer, weight_ok := qwen4_upload_raw(t, &ctx, bytes, GEMV_WEIGHT_TAIL_BYTES)
			if weight_ok {
				token_counts := [?]int{1, 3, 4, 5, 32}
				for tokens in token_counts {
					x := make([]f32, tokens*cols)
					qwen4_fill_activations(x)
					x_buffer, x_ok := qwen4_upload_f32(t, &ctx, x)
					y_buffer, y_ok := qwen4_buffer_create(t, &ctx, u64(tokens*rows*size_of(f32)), .Device_Local)
					if x_ok && y_ok {
						command, err := cmd_begin(&ctx)
						if err == .None {
							cmd_bind_pipeline(&command, &pipeline.pipeline)
							if cmd_bind_buffers(&command, pipeline.set, []^Buffer{&weight_buffer, &x_buffer, &y_buffer}) == .None {
								params := Qwen4_GEMM_IQ4_XS_Params{u32(rows), u32(cols), u32(tokens)}
								cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
								cmd_dispatch(&command, u32(rows), u32((tokens+3)/4))
								testing.expect(t, cmd_end_and_submit(&command) == .None)
								got, got_ok := qwen4_download_f32(t, &ctx, &y_buffer, tokens*rows)
								if got_ok {
									for token in 0..<tokens {
										for row in 0..<rows {
											want: f32
											for col in 0..<cols {
												want += decoded[row*cols+col]*x[token*cols+col]
											}
											testing.expectf(t, math.abs(got[token*rows+row]-want) <= 0.0001*max(1, math.abs(want)), "%s token=%d row=%d", name, token, row)
										}
									}
									delete(got)
								}
							} else {
								cmd_cancel(&command)
								testing.expect(t, false, "binding failed")
							}
						} else {
							testing.expect(t, false, "command begin failed")
						}
					}
					if x_ok { destroy_buffer(&ctx, &x_buffer) }
					if y_ok { destroy_buffer(&ctx, &y_buffer) }
					delete(x)
				}
				destroy_buffer(&ctx, &weight_buffer)
			}
			qwen4_pipeline_destroy(&ctx, &pipeline)
		}
		delete(decoded)
		delete(blocks2)
		delete(blocks3)
	}
}
