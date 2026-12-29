package vk

import "core:fmt"
import "core:mem"
import "core:testing"
import "../quant"

// The indexed and grouped GEMMs must match the plain GEMM on the same gathered rows
// and leave output rows outside the write window untouched. The tiles of 16 rows add
// in another order, thus they match only up to the rounding of the sums.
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
		scales:      int, // offset of the F16 scale in a block
	}
	cases := [?]Case{
		{"iq2_xs", size_of(quant.Block_IQ2_XS), 512, 1024, 0},
		{"iq2_s", size_of(quant.Block_IQ2_S), 512, 1024, 0},
		{"iq3_xxs", size_of(quant.Block_IQ3_XXS), 512, 1024, 0},
		{"iq3_s", size_of(quant.Block_IQ3_S), 512, 1024, 0},
		{"iq3_s", size_of(quant.Block_IQ3_S), 65, 768, 0},
		{"q2_k", size_of(quant.Block_Q2_K), 512, 1024, 80},
		{"q2_k", size_of(quant.Block_Q2_K), 65, 768, 80},
		{"q3_k", size_of(quant.Block_Q3_K), 512, 1024, 108},
		{"q4_k", size_of(quant.Block_Q4_K), 512, 1024, 0},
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
		small, small_ok := qwen4_pipeline_create(t, &ctx, fmt.tprintf("gemm_grouped16_%s.spv", entry.format), 5, u32(size_of(Gemm_Params)))
		if !testing.expectf(t, small_ok, "grouped16 pipeline for %s", entry.format) {
			continue
		}
		defer qwen4_pipeline_destroy(&ctx, &small)
		raw := make([]u8, rows*(cols/quant.QK_K)*entry.block_bytes)
		defer delete(raw)
		for &value, index in raw {
			value = u8((index*29 + (index>>9)*53 + 7) & 0xff)
		}
		for base, block := 0, 0; base < len(raw); base, block = base+entry.block_bytes, block+1 {
			d := quant.f32_to_f16(0.015625 + 0.00390625*f32(block%5))
			raw[base+entry.scales], raw[base+entry.scales+1] = u8(d & 0xff), u8(d >> 8)
			if entry.format == "q2_k" || entry.format == "q4_k" {
				raw[base+entry.scales+2], raw[base+entry.scales+3] = u8(d & 0xff), u8(d >> 8)
			}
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
		out_small, small_out_ok := qwen4_upload_f32(t, &ctx, sentinel)
		defer if small_out_ok { destroy_buffer(&ctx, &out_small) }
		defer if w_ok { destroy_buffer(&ctx, &weights) }
		defer if s_ok { destroy_buffer(&ctx, &src_buf) }
		defer if g_ok { destroy_buffer(&ctx, &gat_buf) }
		defer if i_ok { destroy_buffer(&ctx, &ids_buf) }
		defer if p_ok { destroy_buffer(&ctx, &out_plain) }
		defer if o_ok { destroy_buffer(&ctx, &out_indexed) }
		defer if grouped_out_ok { destroy_buffer(&ctx, &out_grouped) }
		if !(w_ok && s_ok && g_ok && i_ok && p_ok && o_ok && grouped_out_ok && small_out_ok) {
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
		SMALL_TILES :: (COUNT+15)/16
		small_base := TILE_BASE+TOKEN_TILES*row_tiles
		tiles := make([][8]u32, small_base+SMALL_TILES*row_tiles)
		defer delete(tiles)
		for token_tile in 0 ..< TOKEN_TILES {
			for row_tile in 0 ..< row_tiles {
				tiles[TILE_BASE+token_tile*row_tiles+row_tile] = {
					WEIGHT_BASE, u32(row_tile), u32(TOKEN_BASE+token_tile*64), TOKEN_BASE+COUNT,
					~u32(TOKEN_BASE-OUT_OFFSET-1), ~u32(TOKEN_BASE-ROW_BASE-1), 0, 0,
				}
			}
		}
		for token_tile in 0 ..< SMALL_TILES {
			for row_tile in 0 ..< row_tiles {
				tiles[small_base+token_tile*row_tiles+row_tile] = {
					WEIGHT_BASE, u32(row_tile), u32(TOKEN_BASE+token_tile*16), TOKEN_BASE+COUNT,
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
		cmd_bind_pipeline(&command, &small.pipeline)
		testing.expect(t, cmd_bind_buffers(&command, small.set, []^Buffer{&grouped_weights, &src_buf, &out_small, &tiles_buffer, &ids_buf}) == .None)
		grouped_params.tokens = u32(small_base)
		cmd_push_constants(&command, &small.pipeline, &grouped_params, u32(size_of(grouped_params)))
		cmd_dispatch(&command, u32(2*row_tiles*SMALL_TILES))
		if !testing.expect(t, cmd_end_and_submit(&command) == .None) {
			continue
		}
		want, want_ok := qwen4_download_f32(t, &ctx, &out_plain, COUNT*rows)
		got, got_ok := qwen4_download_f32(t, &ctx, &out_indexed, len(sentinel))
		got_grouped, got_grouped_ok := qwen4_download_f32(t, &ctx, &out_grouped, len(sentinel))
		got_small, got_small_ok := qwen4_download_f32(t, &ctx, &out_small, len(sentinel))
		defer delete(got_small)
		defer delete(want)
		defer delete(got)
		defer delete(got_grouped)
		if !want_ok || !got_ok || !got_grouped_ok || !got_small_ok {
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
		peak, worst: f32
		for value in want {
			peak = max(peak, abs(value))
		}
		for value, index in got {
			worst = max(worst, abs(value-got_small[index]))
		}
		testing.expectf(t, peak > 0 && worst <= 1e-5*peak, "%s: tiles of 16 rows differ by %v of %v", entry.format, worst, peak)
		testing.expectf(t, grouped_mismatches == 0, "%s: %d grouped values differ from the indexed GEMM", entry.format, grouped_mismatches)
	}
}
