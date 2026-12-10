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
				token_counts := [?]int{1, 3, 4, 5, 32, 65}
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
								cmd_dispatch(&command, u32((rows+127)/128), u32((tokens+63)/64))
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

@(test)
qwen4_gemm_iq_tiled_matches_dequantized :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)

	Case :: struct {
		name:        string,
		shader:      string,
		block_bytes: int,
		grid_words:  u32,
		is_iq1_m:    bool,
	}
	cases := [5]Case{
		{"IQ1_S",   "qwen4_gemm_iq1_s.spv",   size_of(quant.Block_IQ1_S),   1024, false},
		{"IQ1_M",   "qwen4_gemm_iq1_m.spv",   size_of(quant.Block_IQ1_M),   1024, true},
		{"IQ2_XXS", "qwen4_gemm_iq2_xxs.spv", size_of(quant.Block_IQ2_XXS),  512, false},
		{"IQ2_XS",  "qwen4_gemm_iq2_xs.spv",  size_of(quant.Block_IQ2_XS),  1024, false},
		{"IQ3_XXS", "qwen4_gemm_iq3_xxs.spv", size_of(quant.Block_IQ3_XXS),  256, false},
	}
	shapes := [3][2]int{
		{5, 256},
		{129, 512},
		{131, 768},
	}
	token_counts := [?]int{1, 3, 4, 5, 32, 65}
	tile_bytes := u32((128 + 64) * 17 * size_of([2]f32))

	for entry in cases {
		if ctx.caps.max_compute_workgroup_invocations < 256 ||
		   ctx.caps.max_compute_workgroup_size[0] < 256 ||
		   ctx.caps.max_compute_shared_memory_size < tile_bytes + entry.grid_words * size_of(u32) {
			continue
		}
		pipeline, ok := qwen4_pipeline_create(t, &ctx, entry.shader, 3, u32(size_of(Qwen4_GEMM_IQ4_XS_Params)))
		if !ok {
			continue
		}
		defer qwen4_pipeline_destroy(&ctx, &pipeline)

		for shape in shapes {
			rows := shape[0]
			cols := shape[1]
			total_blocks := rows * (cols / quant.QK_K)
			raw := make([]u8, total_blocks * entry.block_bytes)
			defer delete(raw)
			for bi in 0 ..< total_blocks {
				base := bi * entry.block_bytes
				if entry.is_iq1_m {
					for j in 0 ..< 32 {
						raw[base+j] = u8((bi*31 + j*37 + 13) & 0xff)
					}
					for j in 0 ..< 16 {
						raw[base+32+j] = u8((bi*19 + j*53 + 7) & 0xff)
					}
					sc := [4]u16{
						u16((bi*17 + 0x0123) & 0x0fff),
						u16((bi*23 + 0x0456) & 0x0fff),
						u16(0x8000 | ((bi*29 + 0x0789) & 0x0fff)),
						u16(0x2000 | ((bi*31 + 0x0abc) & 0x0fff)),
					}
					for s_idx in 0 ..< 4 {
						raw[base+48+2*s_idx+0] = u8(sc[s_idx] & 0xff)
						raw[base+48+2*s_idx+1] = u8(sc[s_idx] >> 8)
					}
				} else {
					d := quant.f32_to_f16(0.015625 + 0.00390625 * f32(bi % 5))
					raw[base+0] = u8(d & 0xff)
					raw[base+1] = u8(d >> 8)
					for j in 2 ..< entry.block_bytes {
						raw[base+j] = u8((bi*41 + j*37 + 19) & 0xff)
					}
				}
			}

			decoded := make([]f32, rows * cols)
			defer delete(decoded)
			switch entry.name {
			case "IQ1_S":
				quant.dequantize_row_iq1_s(slice.reinterpret([]quant.Block_IQ1_S, raw), decoded)
			case "IQ1_M":
				quant.dequantize_row_iq1_m(slice.reinterpret([]quant.Block_IQ1_M, raw), decoded)
			case "IQ2_XXS":
				quant.dequantize_row_iq2_xxs(slice.reinterpret([]quant.Block_IQ2_XXS, raw), decoded)
			case "IQ2_XS":
				quant.dequantize_row_iq2_xs(slice.reinterpret([]quant.Block_IQ2_XS, raw), decoded)
			case "IQ3_XXS":
				quant.dequantize_row_iq3_xxs(slice.reinterpret([]quant.Block_IQ3_XXS, raw), decoded)
			}

			weight_buffer, weight_ok := qwen4_upload_raw(t, &ctx, raw, GEMV_WEIGHT_TAIL_BYTES)
			if !weight_ok {
				continue
			}
			defer destroy_buffer(&ctx, &weight_buffer)

			for tokens in token_counts {
				x := make([]f32, tokens * cols)
				defer delete(x)
				qwen4_fill_activations(x)
				x_buffer, x_ok := qwen4_upload_f32(t, &ctx, x)
				y_buffer, y_ok := qwen4_buffer_create(t, &ctx, u64(tokens * rows * size_of(f32)), .Device_Local)
				defer if x_ok { destroy_buffer(&ctx, &x_buffer) }
				defer if y_ok { destroy_buffer(&ctx, &y_buffer) }
				if !x_ok || !y_ok {
					continue
				}

				command, err := cmd_begin(&ctx)
				if err != .None {
					testing.expect(t, false, "command begin failed")
					continue
				}
				cmd_bind_pipeline(&command, &pipeline.pipeline)
				if cmd_bind_buffers(&command, pipeline.set, []^Buffer{&weight_buffer, &x_buffer, &y_buffer}) != .None {
					cmd_cancel(&command)
					testing.expect(t, false, "binding failed")
					continue
				}
				params := Qwen4_GEMM_IQ4_XS_Params{u32(rows), u32(cols), u32(tokens)}
				cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
				cmd_dispatch(&command, u32((rows + 127) / 128), u32((tokens + 63) / 64))
				if !testing.expect(t, cmd_end_and_submit(&command) == .None) {
					continue
				}
				got, got_ok := qwen4_download_f32(t, &ctx, &y_buffer, tokens * rows)
				if !got_ok {
					continue
				}
				defer delete(got)

				for token in 0 ..< tokens {
					for row in 0 ..< rows {
						want: f32
						for col in 0 ..< cols {
							want += decoded[row*cols+col] * x[token*cols+col]
						}
						actual := got[token*rows+row]
						testing.expectf(
							t,
							math.abs(actual - want) <= 0.0001 * max(1, math.abs(want)),
							"%s rows=%d cols=%d tokens=%d token=%d row=%d got=%v want=%v",
							entry.shader, rows, cols, tokens, token, row, actual, want,
						)
					}
				}
			}
		}
	}
}
