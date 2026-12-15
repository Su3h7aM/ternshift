package vk

import "core:fmt"
import "core:math"
import "core:mem"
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
		name := "gemm_iq3_s.spv"
		bytes := slice.to_bytes(blocks3)
		quant.dequantize_row_iq3_s(blocks3, decoded)
		if kind == 1 {
			name = "gemm_iq2_s.spv"
			bytes = slice.to_bytes(blocks2)
			quant.dequantize_row_iq2_s(blocks2, decoded)
		}
		pipeline, ok := qwen4_pipeline_create(t, &ctx, name, 3, u32(size_of(Gemm_Params)))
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
								params := Gemm_Params{rows = u32(rows), cols = u32(cols), tokens = u32(tokens)}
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
		{"IQ1_S",   "gemm_iq1_s.spv",   size_of(quant.Block_IQ1_S),   1024, false},
		{"IQ1_M",   "gemm_iq1_m.spv",   size_of(quant.Block_IQ1_M),   1024, true},
		{"IQ2_XXS", "gemm_iq2_xxs.spv", size_of(quant.Block_IQ2_XXS),  512, false},
		{"IQ2_XS",  "gemm_iq2_xs.spv",  size_of(quant.Block_IQ2_XS),  1024, false},
		{"IQ3_XXS", "gemm_iq3_xxs.spv", size_of(quant.Block_IQ3_XXS),  256, false},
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
		pipeline, ok := qwen4_pipeline_create(t, &ctx, entry.shader, 3, u32(size_of(Gemm_Params)))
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
				params := Gemm_Params{rows = u32(rows), cols = u32(cols), tokens = u32(tokens)}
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

// The per-bucket IQ GEMMs must be bitwise reproducible at expert shapes and
// prefill bucket sizes: the same weights and activations, dispatched again,
// give the same bits. Weight bytes are arbitrary; only repeatability counts.
@(test)
qwen4_gemm_iq_is_deterministic :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)
	Case :: struct {
		shader:      string,
		block_bytes: int,
	}
	cases := [4]Case{
		{"gemm_iq2_xs.spv", size_of(quant.Block_IQ2_XS)},
		{"gemm_iq2_s.spv", size_of(quant.Block_IQ2_S)},
		{"gemm_iq3_xxs.spv", size_of(quant.Block_IQ3_XXS)},
		{"gemm_iq3_s.spv", size_of(quant.Block_IQ3_S)},
	}
	shapes := [2][2]int{{512, 2048}, {2048, 512}}
	token_counts := [3]int{65, 336, 575}
	REPEATS :: 16
	for entry in cases {
		pipeline, ok := qwen4_pipeline_create(t, &ctx, entry.shader, 3, u32(size_of(Gemm_Params)))
		if !ok {
			continue
		}
		defer qwen4_pipeline_destroy(&ctx, &pipeline)
		for shape in shapes {
			rows, cols := shape[0], shape[1]
			raw := make([]u8, rows*(cols/quant.QK_K)*entry.block_bytes)
			defer delete(raw)
			for &value, index in raw {
				value = u8((index*41 + (index>>7)*37 + 19) & 0xff)
			}
			// Keep every block's f16 scale finite and small.
			for base := 0; base+1 < len(raw); base += entry.block_bytes {
				d := quant.f32_to_f16(0.015625 + 0.00390625*f32((base/entry.block_bytes)%5))
				raw[base], raw[base+1] = u8(d & 0xff), u8(d >> 8)
			}
			weight_buffer, weight_ok := qwen4_upload_raw(t, &ctx, raw, GEMV_WEIGHT_TAIL_BYTES)
			if !weight_ok {
				continue
			}
			defer destroy_buffer(&ctx, &weight_buffer)
			for tokens in token_counts {
				x := make([]f32, tokens*cols)
				defer delete(x)
				qwen4_fill_activations(x)
				x_buffer, x_ok := qwen4_upload_f32(t, &ctx, x)
				y_buffer, y_ok := qwen4_buffer_create(t, &ctx, u64(tokens*rows*size_of(f32)), .Device_Local)
				defer if x_ok { destroy_buffer(&ctx, &x_buffer) }
				defer if y_ok { destroy_buffer(&ctx, &y_buffer) }
				if !x_ok || !y_ok {
					continue
				}
				first: []f32
				defer delete(first)
				for repeat in 0 ..< REPEATS {
					command, err := cmd_begin(&ctx)
					if !testing.expect(t, err == .None) {
						break
					}
					cmd_bind_pipeline(&command, &pipeline.pipeline)
					if cmd_bind_buffers(&command, pipeline.set, []^Buffer{&weight_buffer, &x_buffer, &y_buffer}) != .None {
						cmd_cancel(&command)
						testing.expect(t, false, "binding failed")
						break
					}
					params := Gemm_Params{rows = u32(rows), cols = u32(cols), tokens = u32(tokens)}
					cmd_push_constants(&command, &pipeline.pipeline, &params, u32(size_of(params)))
					cmd_dispatch(&command, u32((rows+127)/128), u32((tokens+63)/64))
					if !testing.expect(t, cmd_end_and_submit(&command) == .None) {
						break
					}
					got, got_ok := qwen4_download_f32(t, &ctx, &y_buffer, tokens*rows)
					if !got_ok {
						break
					}
					if repeat == 0 {
						first = got
						continue
					}
					mismatches, first_bad := 0, -1
					for value, index in got {
						if transmute(u32)value != transmute(u32)first[index] {
							mismatches += 1
							if first_bad < 0 {
								first_bad = index
							}
						}
					}
					delete(got)
					if !testing.expectf(t, mismatches == 0, "%s rows=%d cols=%d tokens=%d repeat %d: %d values differ, first at token %d row %d",
						entry.shader, rows, cols, tokens, repeat, mismatches, first_bad/max(rows, 1), first_bad%max(rows, 1)) {
						break
					}
				}
			}
		}
	}
}

// The same repeatability check for the gemm_k family (K-quants, Q8_0, BF16),
// which shares the software-pipelined LDS tiling, at many token tiles.
@(test)
qwen4_gemm_k_is_deterministic :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)
	Fix :: enum {Kquant_Front, Q6_K, Q8_0, BF16}
	Case :: struct {
		shader:      string,
		block_bytes: int,
		block_elems: int,
		fix:         Fix,
	}
	cases := [5]Case{
		{"gemm_q4_k.spv", 144, 256, .Kquant_Front},
		{"gemm_q5_k.spv", 176, 256, .Kquant_Front},
		{"gemm_q6_k.spv", 210, 256, .Q6_K},
		{"gemm_q8_0.spv", 36, 32, .Q8_0},
		{"gemm_bf16.spv", 2, 1, .BF16},
	}
	shapes := [2][2]int{{512, 2048}, {2048, 512}}
	token_counts := [3]int{65, 336, 575}
	REPEATS :: 16
	for entry in cases {
		pipeline, ok := qwen4_pipeline_create(t, &ctx, entry.shader, 3, size_of(Gemm_Params))
		if !ok {
			continue
		}
		defer qwen4_pipeline_destroy(&ctx, &pipeline)
		for shape in shapes {
			rows, cols := shape[0], shape[1]
			raw := make([]u8, rows*(cols/entry.block_elems)*entry.block_bytes)
			defer delete(raw)
			for &value, index in raw {
				value = u8((index*41 + (index>>7)*37 + 19) & 0xff)
			}
			small_f16 :: proc(raw: []u8, at, seed: int) {
				d := quant.f32_to_f16(0.015625 + 0.00390625*f32(seed%5))
				raw[at], raw[at+1] = u8(d & 0xff), u8(d >> 8)
			}
			switch entry.fix {
			case .Kquant_Front:
				for base, block := 0, 0; base < len(raw); base, block = base+entry.block_bytes, block+1 {
					small_f16(raw, base, block)
					small_f16(raw, base+2, block+1)
				}
			case .Q6_K:
				for base, block := 0, 0; base < len(raw); base, block = base+entry.block_bytes, block+1 {
					small_f16(raw, base+208, block)
				}
			case .Q8_0:
				for base, block := 0, 0; base < len(raw); base, block = base+entry.block_bytes, block+1 {
					small_f16(raw, base, block)
				}
			case .BF16:
				// Sign and low mantissa bits vary; the exponent stays near 1.
				for i := 1; i < len(raw); i += 2 {
					raw[i] = (raw[i] & 0x80) | 0x3f
				}
			}
			weight_buffer, weight_ok := qwen4_upload_raw(t, &ctx, raw, GEMV_WEIGHT_TAIL_BYTES)
			if !weight_ok {
				continue
			}
			defer destroy_buffer(&ctx, &weight_buffer)
			for tokens in token_counts {
				x := make([]f32, tokens*cols)
				defer delete(x)
				qwen4_fill_activations(x)
				x_buffer, x_ok := qwen4_upload_f32(t, &ctx, x)
				y_buffer, y_ok := qwen4_buffer_create(t, &ctx, u64(tokens*rows*size_of(f32)), .Device_Local)
				defer if x_ok { destroy_buffer(&ctx, &x_buffer) }
				defer if y_ok { destroy_buffer(&ctx, &y_buffer) }
				if !x_ok || !y_ok {
					continue
				}
				first: []f32
				defer delete(first)
				for repeat in 0 ..< REPEATS {
					command, err := cmd_begin(&ctx)
					if !testing.expect(t, err == .None) {
						break
					}
					cmd_bind_pipeline(&command, &pipeline.pipeline)
					if cmd_bind_buffers(&command, pipeline.set, []^Buffer{&weight_buffer, &x_buffer, &y_buffer}) != .None {
						cmd_cancel(&command)
						testing.expect(t, false, "binding failed")
						break
					}
					params := Gemm_Params{rows = u32(rows), cols = u32(cols), tokens = u32(tokens)}
					cmd_push_constants(&command, &pipeline.pipeline, &params, size_of(params))
					cmd_dispatch(&command, u32((rows+127)/128), u32((tokens+63)/64))
					if !testing.expect(t, cmd_end_and_submit(&command) == .None) {
						break
					}
					got, got_ok := qwen4_download_f32(t, &ctx, &y_buffer, tokens*rows)
					if !got_ok {
						break
					}
					if repeat == 0 {
						first = got
						continue
					}
					mismatches, first_bad := 0, -1
					for value, index in got {
						if transmute(u32)value != transmute(u32)first[index] {
							mismatches += 1
							if first_bad < 0 {
								first_bad = index
							}
						}
					}
					delete(got)
					if !testing.expectf(t, mismatches == 0, "%s rows=%d cols=%d tokens=%d repeat %d: %d values differ, first at token %d row %d",
						entry.shader, rows, cols, tokens, repeat, mismatches, first_bad/max(rows, 1), first_bad%max(rows, 1)) {
						break
					}
				}
			}
		}
	}
}

// The indexed and grouped IQ GEMMs must match the plain GEMM on the same
// gathered rows and leave output rows outside the write window untouched.
@(test)
qwen4_gemm_iq_indexed_matches_gathered :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)
	Case :: struct {
		format:      string,
		block_bytes: int,
		rows, cols:  int,
	}
	cases := [?]Case{
		{"iq2_xs", size_of(quant.Block_IQ2_XS), 512, 1024},
		{"iq2_s", size_of(quant.Block_IQ2_S), 512, 1024},
		{"iq3_xxs", size_of(quant.Block_IQ3_XXS), 512, 1024},
		{"iq3_s", size_of(quant.Block_IQ3_S), 512, 1024},
		{"iq3_s", size_of(quant.Block_IQ3_S), 65, 768},
	}
	SOURCE_ROWS :: 700
	COUNT :: 337
	ROW_BASE :: 11
	OUT_OFFSET :: 5
	for entry in cases {
		rows, cols := entry.rows, entry.cols
		plain, plain_ok := qwen4_pipeline_create(t, &ctx, fmt.tprintf("gemm_%s.spv", entry.format), 3, u32(size_of(Gemm_Params)))
		if !plain_ok {
			continue
		}
		defer qwen4_pipeline_destroy(&ctx, &plain)
		indexed, indexed_ok := qwen4_pipeline_create(t, &ctx, fmt.tprintf("gemm_indexed_%s.spv", entry.format), 4, u32(size_of(Gemm_Params)))
		if !testing.expectf(t, indexed_ok, "indexed pipeline for %s", entry.format) {
			continue
		}
		defer qwen4_pipeline_destroy(&ctx, &indexed)
		grouped, grouped_ok := qwen4_pipeline_create(t, &ctx, fmt.tprintf("gemm_grouped_%s.spv", entry.format), 5, u32(size_of(Gemm_Params)))
		if !testing.expectf(t, grouped_ok, "grouped pipeline for %s", entry.format) {
			continue
		}
		defer qwen4_pipeline_destroy(&ctx, &grouped)
		raw := make([]u8, rows*(cols/quant.QK_K)*entry.block_bytes)
		defer delete(raw)
		for &value, index in raw {
			value = u8((index*29 + (index>>9)*53 + 7) & 0xff)
		}
		for base, block := 0, 0; base < len(raw); base, block = base+entry.block_bytes, block+1 {
			d := quant.f32_to_f16(0.015625 + 0.00390625*f32(block%5))
			raw[base], raw[base+1] = u8(d & 0xff), u8(d >> 8)
		}
		source := make([]f32, SOURCE_ROWS*cols)
		defer delete(source)
		qwen4_fill_activations(source)
		row_ids := make([]u32, ROW_BASE+COUNT)
		defer delete(row_ids)
		gathered := make([]f32, COUNT*cols)
		defer delete(gathered)
		for i in 0 ..< COUNT {
			row := (i*389 + 17) % SOURCE_ROWS
			row_ids[ROW_BASE+i] = u32(row)
			copy(gathered[i*cols:][:cols], source[row*cols:][:cols])
		}
		weights, w_ok := qwen4_upload_raw(t, &ctx, raw, GEMV_WEIGHT_TAIL_BYTES)
		src_buf, s_ok := qwen4_upload_f32(t, &ctx, source)
		gat_buf, g_ok := qwen4_upload_f32(t, &ctx, gathered)
		ids_buf, i_ok := qwen4_upload_raw(t, &ctx, mem.slice_to_bytes(row_ids), 0)
		sentinel := make([]f32, (COUNT+2*OUT_OFFSET)*rows)
		defer delete(sentinel)
		for &value in sentinel {
			value = -7.25
		}
		out_plain, p_ok := qwen4_buffer_create(t, &ctx, u64(COUNT*rows*size_of(f32)), .Device_Local)
		out_indexed, o_ok := qwen4_upload_f32(t, &ctx, sentinel)
		out_grouped, grouped_out_ok := qwen4_upload_f32(t, &ctx, sentinel)
		defer if w_ok { destroy_buffer(&ctx, &weights) }
		defer if s_ok { destroy_buffer(&ctx, &src_buf) }
		defer if g_ok { destroy_buffer(&ctx, &gat_buf) }
		defer if i_ok { destroy_buffer(&ctx, &ids_buf) }
		defer if p_ok { destroy_buffer(&ctx, &out_plain) }
		defer if o_ok { destroy_buffer(&ctx, &out_indexed) }
		defer if grouped_out_ok { destroy_buffer(&ctx, &out_grouped) }
		if !(w_ok && s_ok && g_ok && i_ok && p_ok && o_ok && grouped_out_ok) {
			continue
		}
		WEIGHT_BASE :: 16
		TILE_BASE :: 1
		TOKEN_BASE :: 23
		row_tiles := (rows+127)/128
		TOKEN_TILES :: (COUNT+63)/64
		raw_grouped := make([]u8, WEIGHT_BASE+len(raw))
		defer delete(raw_grouped)
		copy(raw_grouped[WEIGHT_BASE:], raw)
		grouped_weights, grouped_weights_ok := qwen4_upload_raw(t, &ctx, raw_grouped, GEMV_WEIGHT_TAIL_BYTES)
		defer if grouped_weights_ok { destroy_buffer(&ctx, &grouped_weights) }
		tiles := make([][8]u32, TILE_BASE+TOKEN_TILES*row_tiles)
		defer delete(tiles)
		for token_tile in 0 ..< TOKEN_TILES {
			for row_tile in 0 ..< row_tiles {
				tiles[TILE_BASE+token_tile*row_tiles+row_tile] = {
					WEIGHT_BASE, u32(row_tile), u32(TOKEN_BASE+token_tile*64), TOKEN_BASE+COUNT,
					~u32(TOKEN_BASE-OUT_OFFSET-1), ~u32(TOKEN_BASE-ROW_BASE-1), 0, 0,
				}
			}
		}
		tiles_buffer, tiles_ok := qwen4_upload_raw(t, &ctx, mem.slice_to_bytes(tiles), 0)
		defer if tiles_ok { destroy_buffer(&ctx, &tiles_buffer) }
		if !grouped_weights_ok || !tiles_ok {
			continue
		}
		command, err := cmd_begin(&ctx)
		if !testing.expect(t, err == .None) {
			continue
		}
		cmd_bind_pipeline(&command, &plain.pipeline)
		testing.expect(t, cmd_bind_buffers(&command, plain.set, []^Buffer{&weights, &gat_buf, &out_plain}) == .None)
		plain_params := Gemm_Params{rows = u32(rows), cols = u32(cols), tokens = COUNT}
		cmd_push_constants(&command, &plain.pipeline, &plain_params, u32(size_of(plain_params)))
		cmd_dispatch(&command, u32(row_tiles), TOKEN_TILES)
		cmd_bind_pipeline(&command, &indexed.pipeline)
		testing.expect(t, cmd_bind_buffers(&command, indexed.set, []^Buffer{&weights, &src_buf, &out_indexed, &ids_buf}) == .None)
		indexed_params := plain_params
		indexed_params.row_id_base = ROW_BASE
		indexed_params.output_offset = OUT_OFFSET
		cmd_push_constants(&command, &indexed.pipeline, &indexed_params, u32(size_of(indexed_params)))
		cmd_dispatch(&command, u32((rows+63)/64), TOKEN_TILES)
		cmd_bind_pipeline(&command, &grouped.pipeline)
		testing.expect(t, cmd_bind_buffers(&command, grouped.set, []^Buffer{&grouped_weights, &src_buf, &out_grouped, &tiles_buffer, &ids_buf}) == .None)
		grouped_params := plain_params
		grouped_params.tokens = TILE_BASE
		cmd_push_constants(&command, &grouped.pipeline, &grouped_params, u32(size_of(grouped_params)))
		cmd_dispatch(&command, u32(2*row_tiles*TOKEN_TILES))
		if !testing.expect(t, cmd_end_and_submit(&command) == .None) {
			continue
		}
		want, want_ok := qwen4_download_f32(t, &ctx, &out_plain, COUNT*rows)
		got, got_ok := qwen4_download_f32(t, &ctx, &out_indexed, len(sentinel))
		got_grouped, got_grouped_ok := qwen4_download_f32(t, &ctx, &out_grouped, len(sentinel))
		defer delete(want)
		defer delete(got)
		defer delete(got_grouped)
		if !want_ok || !got_ok || !got_grouped_ok {
			continue
		}
		mismatches := 0
		for value, index in want {
			mismatches += int(transmute(u32)value != transmute(u32)got[OUT_OFFSET*rows+index])
		}
		untouched := 0
		for value in got[:OUT_OFFSET*rows] {
			untouched += int(value == -7.25)
		}
		for value in got[(OUT_OFFSET+COUNT)*rows:] {
			untouched += int(value == -7.25)
		}
		testing.expectf(t, mismatches == 0, "%s: %d of %d indexed values differ from the gathered GEMM", entry.format, mismatches, len(want))
		testing.expectf(t, untouched == 2*OUT_OFFSET*rows, "%s: indexed GEMM wrote outside its rows", entry.format)
		grouped_mismatches := 0
		for value, index in got {
			grouped_mismatches += int(transmute(u32)value != transmute(u32)got_grouped[index])
		}
		testing.expectf(t, grouped_mismatches == 0, "%s: %d grouped values differ from the indexed GEMM", entry.format, grouped_mismatches)
	}
}

@(test)
qwen4_gemm_grouped_iq3_xxs_wrapped_slots :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("SKIPPED: qwen4_gemm_grouped_iq3_xxs_wrapped_slots: vk_init failed: %v", err)
		return
	}
	defer vk_destroy(&ctx)
	grouped, ok := qwen4_pipeline_create(t, &ctx, "gemm_grouped_iq3_xxs.spv", 5, u32(size_of(Gemm_Params)))
	if !ok {
		return
	}
	defer qwen4_pipeline_destroy(&ctx, &grouped)

	ROWS :: 128
	COLS :: quant.QK_K
	GUARD :: 2
	SENTINEL :: -12345.0
	counts := [?]int{65, 64, 63, 6}
	slots := [?]int{7, 0, 1, 2}
	total := 0
	for count in counts {
		total += count
	}
	blocks := make([]quant.Block_IQ3_XXS, 8*ROWS)
	defer delete(blocks)
	for &block, index in blocks {
		block.d = quant.f32_to_f16(f32(1+index/ROWS)/128)
		for &value, byte in block.qs {
			value = u8((index*31 + byte*37 + 17) & 255)
		}
	}
	source := make([]f32, total*COLS)
	defer delete(source)
	for &value, index in source {
		value = f32((index*17 + index/41)%7 - 3)/16
	}
	ids := make([]u32, total)
	defer delete(ids)
	for &id, index in ids {
		id = u32((index*73 + 17)%total)
	}
	tiles: [dynamic][8]u32
	defer delete(tiles)
	start := 0
	for count, bucket in counts {
		end := start+count
		for token := start; token < end; token += 64 {
			append(&tiles, [8]u32{
				u32(slots[bucket]*ROWS*size_of(quant.Block_IQ3_XXS)), 0, u32(token), u32(end),
				GUARD, u32(total-end)-u32(start), 0, 0,
			})
		}
		start = end
	}
	initial := make([]f32, (total+2*GUARD)*ROWS)
	defer delete(initial)
	for &value in initial {
		value = SENTINEL
	}
	weights, weights_ok := qwen4_upload_raw(t, &ctx, slice.to_bytes(blocks), GEMV_WEIGHT_TAIL_BYTES)
	if !weights_ok { return }
	defer destroy_buffer(&ctx, &weights)
	input, input_ok := qwen4_upload_f32(t, &ctx, source)
	if !input_ok { return }
	defer destroy_buffer(&ctx, &input)
	output, output_ok := qwen4_upload_f32(t, &ctx, initial)
	if !output_ok { return }
	defer destroy_buffer(&ctx, &output)
	table, table_ok := qwen4_upload_raw(t, &ctx, slice.to_bytes(tiles[:]))
	if !table_ok { return }
	defer destroy_buffer(&ctx, &table)
	routes, routes_ok := qwen4_upload_raw(t, &ctx, slice.to_bytes(ids))
	if !routes_ok { return }
	defer destroy_buffer(&ctx, &routes)

	command, err := cmd_begin(&ctx)
	if !testing.expect(t, err == .None) {
		return
	}
	cmd_bind_pipeline(&command, &grouped.pipeline)
	buffers := []^Buffer{&weights, &input, &output, &table, &routes}
	if !testing.expect(t, cmd_bind_buffers(&command, grouped.set, buffers) == .None) {
		cmd_cancel(&command)
		return
	}
	params := Gemm_Params{rows = ROWS, cols = COLS, tokens = 0}
	cmd_push_constants(&command, &grouped.pipeline, &params, u32(size_of(params)))
	cmd_dispatch(&command, u32(2*len(tiles)))
	if !testing.expect(t, cmd_end_and_submit(&command) == .None) {
		return
	}
	got, got_ok := qwen4_download_f32(t, &ctx, &output, len(initial))
	defer delete(got)
	if !got_ok {
		return
	}
	for index in 0 ..< GUARD*ROWS {
		if !testing.expect(t, got[index] == SENTINEL && got[len(got)-1-index] == SENTINEL, "grouped GEMM changed a guard row") {
			return
		}
	}
	start = 0
	for count, bucket in counts {
		slot := slots[bucket]
		for row in 0 ..< ROWS {
			decoded := quant.dequantize_iq3_xxs(blocks[slot*ROWS+row])
			for local in 0 ..< count {
				route := int(ids[total-start-count+local])
				want: f32
				for weight, col in decoded {
					want += weight*source[route*COLS+col]
				}
				actual := got[(GUARD+start+local)*ROWS+row]
				if !testing.expectf(t, actual == want, "slot=%d token=%d route=%d row=%d got=%g want=%g", slot, local, route, row, actual, want) {
					return
				}
			}
		}
		start += count
	}
}
