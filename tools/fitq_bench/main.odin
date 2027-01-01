// FITQ 2.0 load generator for the GEMV and multi-column GEMM kernels
// (`fq0p5`..`fq6`) and their Q2_K, Q3_K and Q4_K reference kernels. It uses
// synthetic deterministic weights in memory and reads no model files. Build
// `scripts/fitq-bench --tracy` and capture `build/fitq_bench-tracy` with
// `mise run trace`, then read all numbers from the trace.
package main

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import cpu "../../src/cpu"
import quant "../../src/quant"
import "../../src/tracy"
import vk "../../src/vk"

Bench_Shape :: struct {
	label: string,
	n:     int,
	k:     int,
	iters: int,
}

BENCH_SHAPES := [?]Bench_Shape{
	{label = "expert_down", n = 2048, k = 512, iters = 80},
	{label = "expert_down_wide", n = 512, k = 2048, iters = 80},
	{label = "expert_gate", n = 640, k = 2048, iters = 80},
	{label = "expert_gate_mid", n = 1024, k = 2048, iters = 48},
	{label = "expert_gate_up", n = 2048, k = 4096, iters = 24},
	{label = "attn_proj", n = 4096, k = 2048, iters = 24},
	{label = "attn_proj_wide", n = 8192, k = 2048, iters = 16},
	{label = "large_proj", n = 4096, k = 4096, iters = 24},
	{label = "dense_proj", n = 12288, k = 2048, iters = 16},
	{label = "head", n = 248320, k = 2048, iters = 4},
}

ROW8_SHAPES := [?]Bench_Shape{
	{label = "mixer_down", n = 256, k = 8192, iters = 64},
	{label = "mixer_up", n = 8192, k = 256, iters = 64},
	{label = "expert_down", n = 2048, k = 512, iters = 80},
	{label = "dense_proj", n = 2048, k = 4096, iters = 32},
}

BENCH_WARMUP :: 24
BENCH_PASSES :: 5
bench_multi_m := [10]int{2, 3, 4, 5, 6, 7, 8, 9, 16, 67}
// Theoretical GDDR5 peak for RX 580: 256-bit bus at 8000 MT/s = 256 GB/s.
PEAK_VRAM_GBS :: 256.0

QB_Gemv_Params :: struct #packed {
	n:                  u32,
	k:                  u32,
	output_offset:      u32,
	lanes_per_row_log2: u32,
	single_row:         u32,
	reserved:           u32,
}

make_streams :: proc(n, k, words_per_tile: int) -> []u32 {
	n_tiles := n / quant.FITQ_TILE_SIDE
	k_tiles := k / quant.FITQ_TILE_SIDE
	streams := make([]u32, k_tiles * n_tiles * words_per_tile)
	seed := u32(0x9E3779B9)
	for &w in streams {
		seed = seed * 1664525 + 1013904223
		w = seed
	}
	return streams
}

ggml_gemv_plan :: proc(n, k, unit: int) -> (groups: u32, lanes_log2: u32) {
	units_per_row := k / unit
	log2_lanes := 6
	for ; log2_lanes >= 0; log2_lanes -= 1 {
		lanes_per_row := 1 << uint(log2_lanes)
		units_per_lane := (units_per_row + lanes_per_row - 1) / lanes_per_row
		used := units_per_lane * lanes_per_row
		if (used - units_per_row) * 8 <= used {
			break
		}
	}
	lanes_per_row := 1 << uint(log2_lanes)
	rows_per_group := (64 / lanes_per_row) * 4
	return u32((n + rows_per_group - 1) / rows_per_group), u32(log2_lanes)
}

bench_ggml_gemv :: proc(
	ctx: ^vk.Compute_Context,
	label: string,
	shader_name: string,
	block_bytes: int,
	block_elements: int,
	unit: int,
	n, k, iters: int,
) -> bool {
	blocks := (n * k) / block_elements
	weight_bytes := blocks * block_bytes
	weights := make([]u8, weight_bytes + 16)
	defer delete(weights)
	seed := u32(0x2468ACE1)
	for &b in weights {
		seed = seed * 1664525 + 1013904223
		b = u8(seed >> 24)
	}
	x := make([]f32, k)
	defer delete(x)
	for i in 0 ..< k {
		x[i] = math.sin(f32(i) * 0.13) * 2.0
	}

	shader, shader_err := vk.load_shader(shader_name, ctx = ctx)
	if shader_err != .None {
		fmt.printf("  %-8s load_shader failed: %s\n", label, vk.vk_error_string(shader_err))
		return false
	}
	defer vk.destroy_shader(&shader)
	pipeline, pipe_err := vk.create_compute_pipeline(ctx, shader, 3, size_of(QB_Gemv_Params))
	if pipe_err != .None {
		fmt.printf("  %-8s pipeline failed: %s\n", label, vk.vk_error_string(pipe_err))
		return false
	}
	defer vk.destroy_compute_pipeline(ctx, &pipeline)
	set, set_err := vk.allocate_descriptor_set(ctx, &pipeline)
	if set_err != .None {
		return false
	}

	w_buf, _ := vk.create_buffer(ctx, u64(len(weights)), .Device_Local)
	x_buf, _ := vk.create_buffer(ctx, u64(k * size_of(f32)), .Device_Local)
	y_count := n * (BENCH_WARMUP + BENCH_PASSES * iters)
	y_buf, _ := vk.create_buffer(ctx, u64(y_count * size_of(f32)), .Device_Local)
	defer vk.destroy_buffer(ctx, &w_buf)
	defer vk.destroy_buffer(ctx, &x_buf)
	defer vk.destroy_buffer(ctx, &y_buf)

	vk.upload_bytes(ctx, &w_buf, weights)
	vk.upload_bytes(ctx, &x_buf, mem.slice_to_bytes(x))

	groups, lanes_log2 := ggml_gemv_plan(n, k, unit)
	bufs := [3]^vk.Buffer{&w_buf, &x_buf, &y_buf}
	params := QB_Gemv_Params {
		n                  = u32(n),
		k                  = u32(k),
		lanes_per_row_log2 = lanes_log2,
	}

	warmup, warmup_err := vk.cmd_begin(ctx)
	if warmup_err != .None {
		return false
	}
	vk.cmd_bind_pipeline(&warmup, &pipeline)
	vk.cmd_bind_buffers(&warmup, set, bufs[:])
	for i in 0 ..< BENCH_WARMUP {
		params.output_offset = u32(i * n)
		vk.cmd_push_constants(&warmup, &pipeline, &params, size_of(params))
		vk.cmd_dispatch(&warmup, groups)
	}
	if vk.cmd_end_and_submit(&warmup) != .None {
		return false
	}

	cmd, cmd_err := vk.cmd_begin(ctx)
	if cmd_err != .None {
		return false
	}
	vk.cmd_bind_pipeline(&cmd, &pipeline)
	vk.cmd_bind_buffers(&cmd, set, bufs[:])
	{
		zone_name: string
		when tracy.ENABLED {
			zone_name = fmt.tprintf("fitq.bench.gemv.%s.%dx%d", label, n, k)
		}
		tracy.zone_dynamic(zone_name)
		for pass in 0 ..< BENCH_PASSES {
			for i in 0 ..< iters {
				params.output_offset = u32((BENCH_WARMUP + pass * iters + i) * n)
				vk.cmd_push_constants(&cmd, &pipeline, &params, size_of(params))
				vk.cmd_dispatch(&cmd, groups)
			}
		}
		if err := vk.cmd_end_and_submit(&cmd); err != .None {
			return false
		}
	}
	return true
}

bench_multi_iters :: proc(shape: Bench_Shape, m: int) -> int {
	return max(3, shape.iters / m)
}

bench_q3k_multi_ref :: proc(ctx: ^vk.Compute_Context, shape: Bench_Shape) {
	n := shape.n
	k := shape.k
	max_tokens := bench_multi_m[len(bench_multi_m) - 1]
	blocks := (n * k) / quant.QK_K
	weights := make([]u8, blocks * size_of(quant.Block_Q3_K) + 16)
	defer delete(weights)
	seed := u32(0x2468ACE1)
	for &value in weights {
		seed = seed * 1664525 + 1013904223
		value = u8(seed >> 24)
	}
	x := make([]f32, max_tokens * k)
	defer delete(x)
	for &value, index in x {
		value = math.sin(f32(index) * 0.017 + f32(index / k) * 0.11) * 2.0
	}

	w_buf, _ := vk.create_buffer(ctx, u64(len(weights)), .Device_Local)
	x_buf, _ := vk.create_buffer(ctx, u64(len(x) * size_of(f32)), .Device_Local)
	out_count := 2 * max_tokens * n
	y_buf, _ := vk.create_buffer(ctx, u64(out_count * size_of(f32)), .Device_Local)
	defer vk.destroy_buffer(ctx, &w_buf)
	defer vk.destroy_buffer(ctx, &x_buf)
	defer vk.destroy_buffer(ctx, &y_buf)
	vk.upload_bytes(ctx, &w_buf, weights)
	vk.upload_bytes(ctx, &x_buf, mem.slice_to_bytes(x))

	for m in bench_multi_m {
		iters := bench_multi_iters(shape, m)
		shader_name := "gemm64_q3_k.spv"
		if m <= 4 {
			shader_name = fmt.tprintf("gemv_q3_k_m%d.spv", m)
		} else if m <= 8 {
			shader_name = "gemm8_q3_k.spv"
		} else if m <= 16 {
			shader_name = "gemm16_q3_k.spv"
		}
		shader, shader_err := vk.load_shader(shader_name, ctx = ctx)
		if shader_err != .None {
			fmt.printf("  Q3_K M=%d load failed: %s\n", m, vk.vk_error_string(shader_err))
			continue
		}
		param_size := m <= 4 ? u32(size_of(QB_Gemv_Params)) : u32(size_of(vk.Gemm_Params))
		pipeline, pipe_err := vk.create_compute_pipeline(ctx, shader, 3, param_size)
		vk.destroy_shader(&shader)
		if pipe_err != .None {
			fmt.printf("  Q3_K M=%d pipeline failed: %s\n", m, vk.vk_error_string(pipe_err))
			continue
		}
		set, set_err := vk.allocate_descriptor_set(ctx, &pipeline)
		if set_err != .None {
			vk.destroy_compute_pipeline(ctx, &pipeline)
			fmt.printf("  Q3_K M=%d descriptor set failed: %s\n", m, vk.vk_error_string(set_err))
			continue
		}
		bufs := [3]^vk.Buffer{&w_buf, &x_buf, &y_buf}
		params: QB_Gemv_Params
		plan_groups, lanes_log2 := ggml_gemv_plan(n, k, 32)
		gemm_x, gemm_y, _ := vk.gemm_small_plan(n, k, m, false)
		if m > 16 {
			gemm_x = u32((n + 63) / 64)
			gemm_y = u32((m + 63) / 64)
		}
		dispatch_index := 0
		warmup, warmup_err := vk.cmd_begin(ctx)
		if warmup_err != .None {
			vk.destroy_compute_pipeline(ctx, &pipeline)
			continue
		}
		vk.cmd_bind_pipeline(&warmup, &pipeline)
		_ = vk.cmd_bind_buffers(&warmup, set, bufs[:])
		for _ in 0 ..< 4 {
			offset := u32((dispatch_index & 1) * m * n)
			if m <= 4 {
				params = QB_Gemv_Params {
					n                  = u32(n),
					k                  = u32(k),
					output_offset      = offset,
					lanes_per_row_log2 = lanes_log2,
					single_row         = u32(m),
				}
				vk.cmd_push_constants(&warmup, &pipeline, &params, size_of(params))
				vk.cmd_dispatch(&warmup, plan_groups)
			} else {
				gp := vk.Gemm_Params {
					rows = u32(n), cols = u32(k), tokens = u32(m), output_offset = offset,
				}
				vk.cmd_push_constants(&warmup, &pipeline, &gp, size_of(gp))
				vk.cmd_dispatch(&warmup, gemm_x, gemm_y, 1)
			}
			dispatch_index += 1
		}
		if vk.cmd_end_and_submit(&warmup) != .None {
			vk.destroy_compute_pipeline(ctx, &pipeline)
			continue
		}
		cmd, cmd_err := vk.cmd_begin(ctx)
		if cmd_err != .None {
			vk.destroy_compute_pipeline(ctx, &pipeline)
			continue
		}
		vk.cmd_bind_pipeline(&cmd, &pipeline)
		_ = vk.cmd_bind_buffers(&cmd, set, bufs[:])
		{
			zone_name: string
			when tracy.ENABLED {
				zone_name = fmt.tprintf("fitq.bench.q3k.%dx%d.m%d", n, k, m)
			}
			tracy.zone_dynamic(zone_name)
			for pass in 0 ..< BENCH_PASSES {
				for _ in 0 ..< iters {
					offset := u32((dispatch_index & 1) * m * n)
					if m <= 4 {
						params.output_offset = offset
						vk.cmd_push_constants(&cmd, &pipeline, &params, size_of(params))
						vk.cmd_dispatch(&cmd, plan_groups)
					} else {
						gp := vk.Gemm_Params {
							rows = u32(n), cols = u32(k), tokens = u32(m), output_offset = offset,
						}
						vk.cmd_push_constants(&cmd, &pipeline, &gp, size_of(gp))
						vk.cmd_dispatch(&cmd, gemm_x, gemm_y, 1)
					}
					dispatch_index += 1
				}
			}
			if vk.cmd_end_and_submit(&cmd) != .None {
				vk.destroy_compute_pipeline(ctx, &pipeline)
				continue
			}
		}
		vk.destroy_compute_pipeline(ctx, &pipeline)
	}
}

bench_fitq_code :: proc(
	ctx: ^vk.Compute_Context,
	has_vk: bool,
	code: quant.Fitq_Code,
	shape: Bench_Shape,
) {
	n := shape.n
	k := shape.k
	block_size :: 128
	n_blocks := k / block_size
	spec := quant.FITQ_SPECS[code]

	streams := make_streams(n, k, spec.words_per_tile)
	defer delete(streams)
	s_row := make([]f32, n)
	defer delete(s_row)
	for r in 0 ..< n {
		s_row[r] = 0.05 + f32(r % 17) * 0.01
	}
	x := make([]f32, k)
	defer delete(x)
	for i in 0 ..< k {
		x[i] = math.sin(f32(i) * 0.13) * 2.0
	}

	mat := quant.Fitq_Matrix {
		code          = code,
		n             = n,
		k             = k,
		unit          = spec.default_unit,
		rot_in        = 1,
		rot_out       = 1,
		a8_block_size = block_size,
		streams       = streams,
		s_row         = s_row,
	}

	x_rot := make([]f32, k)
	defer delete(x_rot)
	a_q := make([]i8, k)
	defer delete(a_q)
	a_blocks := make([]quant.Fitq_A8_Block, n_blocks)
	defer delete(a_blocks)
	y_cpu := make([]f32, n)
	defer delete(y_cpu)

	if n > 12288 {
		quant.fitq_quantize_a8(x, a_q, a_blocks, block_size)
	} else {
		cpu.fitq_gemv(&mat, x, y_cpu, x_rot, a_q, a_blocks)
	}

	if !has_vk {
		return
	}

	a_scales := make([]f32, n_blocks)
	defer delete(a_scales)
	a_sums := make([]i32, n_blocks)
	defer delete(a_sums)
	for b in 0 ..< n_blocks {
		a_scales[b] = a_blocks[b].scale
		a_sums[b] = a_blocks[b].sum
	}

	shader_name := vk.fitq_gemv_shader_name(code)
	pipeline, set, pipe_err := vk.create_fitq_gemv_pipeline(ctx, shader_name)
	if pipe_err != .None {
		fmt.printf("  %-8s pipeline failed: %s\n", spec.name, vk.vk_error_string(pipe_err))
		return
	}
	defer vk.destroy_compute_pipeline(ctx, &pipeline)

	streams_buf, _ := vk.create_buffer(ctx, u64(len(streams) * 4), .Device_Local)
	s_row_buf, _ := vk.create_buffer(ctx, u64(len(s_row) * 4), .Device_Local)
	a_q_buf, _ := vk.create_buffer(ctx, u64(len(a_q)), .Device_Local)
	a_scales_buf, _ := vk.create_buffer(ctx, u64(len(a_scales) * 4), .Device_Local)
	a_sums_buf, _ := vk.create_buffer(ctx, u64(len(a_sums) * 4), .Device_Local)
	y_count := n * (BENCH_WARMUP + BENCH_PASSES * shape.iters)
	out_buf, _ := vk.create_buffer(ctx, u64(y_count * size_of(f32)), .Device_Local)
	defer vk.destroy_buffer(ctx, &streams_buf)
	defer vk.destroy_buffer(ctx, &s_row_buf)
	defer vk.destroy_buffer(ctx, &a_q_buf)
	defer vk.destroy_buffer(ctx, &a_scales_buf)
	defer vk.destroy_buffer(ctx, &a_sums_buf)
	defer vk.destroy_buffer(ctx, &out_buf)

	vk.upload_bytes(ctx, &streams_buf, mem.slice_to_bytes(streams))
	vk.upload_bytes(ctx, &s_row_buf, mem.slice_to_bytes(s_row))
	vk.upload_bytes(ctx, &a_q_buf, mem.slice_to_bytes(a_q))
	vk.upload_bytes(ctx, &a_scales_buf, mem.slice_to_bytes(a_scales))
	vk.upload_bytes(ctx, &a_sums_buf, mem.slice_to_bytes(a_sums))

	bufs := [6]^vk.Buffer{&streams_buf, &s_row_buf, &a_q_buf, &a_scales_buf, &a_sums_buf, &out_buf}
	params, groups := vk.fitq_gemv_params(code, n, k, block_size, 0, spec.default_unit, spec.centre)

	warmup, warmup_err := vk.cmd_begin(ctx)
	if warmup_err != .None {
		return
	}
	vk.cmd_bind_pipeline(&warmup, &pipeline)
	vk.cmd_bind_buffers(&warmup, set, bufs[:])
	for i in 0 ..< BENCH_WARMUP {
		params.out_offset = u32(i * n)
		vk.cmd_fitq_gemv(&warmup, &pipeline, code, params, groups)
	}
	if vk.cmd_end_and_submit(&warmup) != .None {
		return
	}

	cmd, cmd_err := vk.cmd_begin(ctx)
	if cmd_err != .None {
		return
	}
	vk.cmd_bind_pipeline(&cmd, &pipeline)
	vk.cmd_bind_buffers(&cmd, set, bufs[:])
	{
		zone_name: string
		when tracy.ENABLED {
			zone_name = fmt.tprintf("fitq.bench.gemv.%s.%dx%d", spec.name, n, k)
		}
		tracy.zone_dynamic(zone_name)
		for pass in 0 ..< BENCH_PASSES {
			for i in 0 ..< shape.iters {
				params.out_offset = u32((BENCH_WARMUP + pass * shape.iters + i) * n)
				vk.cmd_fitq_gemv(&cmd, &pipeline, code, params, groups)
			}
		}
		if err := vk.cmd_end_and_submit(&cmd); err != .None {
			fmt.printf("  %-8s submit failed: %s\n", spec.name, vk.vk_error_string(err))
			return
		}
	}

	if n <= 12288 {
		y_all := make([]f32, y_count)
		defer delete(y_all)
		vk.download_bytes(ctx, &out_buf, mem.slice_to_bytes(y_all))
		max_err: f32
		for r in 0 ..< n {
			diff := math.abs(y_all[r] - y_cpu[r])
			if diff > max_err {
				max_err = diff
			}
		}
		fmt.printf("  %-8s %dx%d max_err=%.2e\n", spec.name, n, k, max_err)
	}

	max_tokens := bench_multi_m[len(bench_multi_m) - 1]
	multi_a_q := make([]i8, max_tokens * k)
	defer delete(multi_a_q)
	multi_a_scales := make([]f32, max_tokens * n_blocks)
	defer delete(multi_a_scales)
	multi_a_sums := make([]i32, max_tokens * n_blocks)
	defer delete(multi_a_sums)
	copy(multi_a_q[:k], a_q)
	copy(multi_a_scales[:n_blocks], a_scales)
	copy(multi_a_sums[:n_blocks], a_sums)
	for index in k ..< len(multi_a_q) {
		multi_a_q[index] = i8((index * 37 + 11) % 255 - 127)
	}
	for index in n_blocks ..< len(multi_a_scales) {
		multi_a_scales[index] = 0.01 + f32(index % 7) * 0.003
		multi_a_sums[index] = i32((index * 13) % 2001 - 1000)
	}

	multi_aq_buf, _ := vk.create_buffer(ctx, u64(len(multi_a_q)), .Device_Local)
	multi_scales_buf, _ := vk.create_buffer(ctx, u64(len(multi_a_scales) * 4), .Device_Local)
	multi_sums_buf, _ := vk.create_buffer(ctx, u64(len(multi_a_sums) * 4), .Device_Local)
	multi_out_count := 2 * max_tokens * n
	multi_out_buf, _ := vk.create_buffer(ctx, u64(multi_out_count * size_of(f32)), .Device_Local)
	defer vk.destroy_buffer(ctx, &multi_aq_buf)
	defer vk.destroy_buffer(ctx, &multi_scales_buf)
	defer vk.destroy_buffer(ctx, &multi_sums_buf)
	defer vk.destroy_buffer(ctx, &multi_out_buf)
	vk.upload_bytes(ctx, &multi_aq_buf, mem.slice_to_bytes(multi_a_q))
	vk.upload_bytes(ctx, &multi_scales_buf, mem.slice_to_bytes(multi_a_scales))
	vk.upload_bytes(ctx, &multi_sums_buf, mem.slice_to_bytes(multi_a_sums))

	small_pipe, small_err := vk.create_fitq_multi_small_pipeline(ctx, code)
	small8_pipe, small8_err := vk.create_fitq_multi_small8_pipeline(ctx, code)
	small16_pipe, small16_err := vk.create_fitq_multi_small16_pipeline(ctx, code)
	gemm_pipe, gemm_err := vk.create_fitq_multi_pipeline(ctx, code)
	row4_pipe, row4_err := vk.create_fitq_multi_small_row_pipeline(ctx, code)
	row8_pipe, row8_err := vk.create_fitq_multi_small8_row_pipeline(ctx, code)
	row16_pipe, row16_err := vk.create_fitq_multi_small16_row_pipeline(ctx, code)
	if small_err != .None || small8_err != .None || small16_err != .None || gemm_err != .None ||
	   row4_err != .None || row8_err != .None || row16_err != .None {
		fmt.printf("  %-8s multi pipeline failed: small=%s small8=%s small16=%s gemm=%s\n",
			spec.name, vk.vk_error_string(small_err),
			vk.vk_error_string(small8_err), vk.vk_error_string(small16_err),
			vk.vk_error_string(gemm_err))
		return
	}
	defer vk.destroy_compute_pipeline(ctx, &small_pipe)
	defer vk.destroy_compute_pipeline(ctx, &small8_pipe)
	defer vk.destroy_compute_pipeline(ctx, &small16_pipe)
	defer vk.destroy_compute_pipeline(ctx, &gemm_pipe)
	defer vk.destroy_compute_pipeline(ctx, &row4_pipe)
	defer vk.destroy_compute_pipeline(ctx, &row8_pipe)
	defer vk.destroy_compute_pipeline(ctx, &row16_pipe)
	ranges := [vk.FITQ_MULTI_BINDING_COUNT]vk.Buffer_Range{
		{buffer = &streams_buf},
		{buffer = &s_row_buf},
		{buffer = &multi_aq_buf},
		{buffer = &multi_scales_buf},
		{buffer = &multi_sums_buf},
		{buffer = &multi_out_buf},
	}
	for m in bench_multi_m {
		iters := bench_multi_iters(shape, m)
		multi_params: vk.Fitq_Multi_Params
		plan: vk.Fitq_Multi_Plan
		if m <= 4 {
			multi_params, plan = vk.fitq_multi_small_params(
				n, k, block_size, m, 0, 0, spec.default_unit, spec.centre)
		} else if m <= 8 {
			multi_params, plan = vk.fitq_multi_small8_params(
				n, k, block_size, m, 0, 0, spec.default_unit, spec.centre)
		} else if m <= 16 {
			multi_params, plan = vk.fitq_multi_small16_params(
				n, k, block_size, m, 0, 0, spec.default_unit, spec.centre)
		} else {
			multi_params, plan = vk.fitq_multi_params(
				n, k, block_size, m, 0, 0, spec.default_unit, spec.centre)
		}
		dispatch_index := 0
		warmup, warmup_err := vk.cmd_begin(ctx)
		if warmup_err != .None {
			continue
		}
		for _ in 0 ..< 4 {
			multi_params.out_offset = u32((dispatch_index & 1) * m * n)
			if m <= 4 {
				_ = vk.cmd_fitq_multi_small(&warmup, &small_pipe, code, ranges[:], multi_params, plan)
			} else if m <= 8 {
				_ = vk.cmd_fitq_multi_small8(&warmup, &small8_pipe, code, ranges[:], multi_params, plan)
			} else if m <= 16 {
				_ = vk.cmd_fitq_multi_small16(
					&warmup, &small16_pipe, code, ranges[:], multi_params, plan)
			} else {
				_ = vk.cmd_fitq_multi(&warmup, &gemm_pipe, code, ranges[:], multi_params, plan)
			}
			dispatch_index += 1
		}
		if vk.cmd_end_and_submit(&warmup) != .None {
			continue
		}
		cmd, multi_cmd_err := vk.cmd_begin(ctx)
		if multi_cmd_err != .None {
			continue
		}
		{
			zone_name: string
			when tracy.ENABLED {
				zone_name = fmt.tprintf("fitq.bench.multi.%s.%dx%d.m%d", spec.name, n, k, m)
			}
			tracy.zone_dynamic(zone_name)
			for pass in 0 ..< BENCH_PASSES {
				for _ in 0 ..< iters {
					multi_params.out_offset = u32((dispatch_index & 1) * m * n)
					if m <= 4 {
						_ = vk.cmd_fitq_multi_small(&cmd, &small_pipe, code, ranges[:], multi_params, plan)
					} else if m <= 8 {
						_ = vk.cmd_fitq_multi_small8(
							&cmd, &small8_pipe, code, ranges[:], multi_params, plan)
					} else if m <= 16 {
						_ = vk.cmd_fitq_multi_small16(
							&cmd, &small16_pipe, code, ranges[:], multi_params, plan)
					} else {
						_ = vk.cmd_fitq_multi(&cmd, &gemm_pipe, code, ranges[:], multi_params, plan)
					}
					dispatch_index += 1
				}
			}
			if vk.cmd_end_and_submit(&cmd) != .None {
				continue
			}
		}
		if m > 16 {
			continue
		}
		if m <= 4 {
			multi_params, plan = vk.fitq_multi_small_row_params(
				n, k, block_size, m, 0, 0, spec.default_unit, spec.centre)
		} else if m <= 8 {
			multi_params, plan = vk.fitq_multi_small8_row_params(
				n, k, block_size, m, 0, 0, spec.default_unit, spec.centre)
		} else {
			multi_params, plan = vk.fitq_multi_small16_row_params(
				n, k, block_size, m, 0, 0, spec.default_unit, spec.centre)
		}
		row_index := 0
		row_warmup, row_warmup_err := vk.cmd_begin(ctx)
		if row_warmup_err != .None {
			continue
		}
		for _ in 0 ..< 4 {
			multi_params.out_offset = u32((row_index & 1) * m * n)
			if m <= 4 {
				_ = vk.cmd_fitq_multi_small(&row_warmup, &row4_pipe, code, ranges[:], multi_params, plan)
			} else if m <= 8 {
				_ = vk.cmd_fitq_multi_small8(&row_warmup, &row8_pipe, code, ranges[:], multi_params, plan)
			} else {
				_ = vk.cmd_fitq_multi_small16(&row_warmup, &row16_pipe, code, ranges[:], multi_params, plan)
			}
			row_index += 1
		}
		if vk.cmd_end_and_submit(&row_warmup) != .None {
			continue
		}
		row_cmd, row_cmd_err := vk.cmd_begin(ctx)
		if row_cmd_err != .None {
			continue
		}
		{
			zone_name: string
			when tracy.ENABLED {
				zone_name = fmt.tprintf("fitq.bench.multirow.%s.%dx%d.m%d", spec.name, n, k, m)
			}
			tracy.zone_dynamic(zone_name)
			for pass in 0 ..< BENCH_PASSES {
				for _ in 0 ..< iters {
					multi_params.out_offset = u32((row_index & 1) * m * n)
					if m <= 4 {
						_ = vk.cmd_fitq_multi_small(&row_cmd, &row4_pipe, code, ranges[:], multi_params, plan)
					} else if m <= 8 {
						_ = vk.cmd_fitq_multi_small8(&row_cmd, &row8_pipe, code, ranges[:], multi_params, plan)
					} else {
						_ = vk.cmd_fitq_multi_small16(&row_cmd, &row16_pipe, code, ranges[:], multi_params, plan)
					}
					row_index += 1
				}
			}
			if vk.cmd_end_and_submit(&row_cmd) != .None {
				continue
			}
		}
	}
}

bench_shape :: proc(
	ctx: ^vk.Compute_Context,
	has_vk: bool,
	shape: Bench_Shape,
	code_filter: string,
) {
	fmt.printf("\nshape=%s (%dx%d)\n", shape.label, shape.n, shape.k)
	if has_vk && code_filter == "" {
		_ = bench_ggml_gemv(ctx, "Q3_K", "gemv_q3_k.spv", size_of(quant.Block_Q3_K), 256, 32, shape.n, shape.k, shape.iters)
		bench_q3k_multi_ref(ctx, shape)
	}
	for code in quant.Fitq_Code {
		if code_filter == "" || quant.FITQ_SPECS[code].name == code_filter {
			bench_fitq_code(ctx, has_vk, code, shape)
		}
	}
	if !has_vk {
		return
	}
	_ = bench_ggml_gemv(ctx, "Q2_K", "gemv_q2_k.spv", size_of(quant.Block_Q2_K), 256, 32, shape.n, shape.k, shape.iters)
	_ = bench_ggml_gemv(ctx, "Q4_K", "gemv_q4_k.spv", size_of(quant.Block_Q4_K), 256, 32, shape.n, shape.k, shape.iters)
}

bench_row_i8 :: proc(
	ctx: ^vk.Compute_Context, shape: Bench_Shape, iters: int,
) -> bool {
	n := shape.n
	k := shape.k
	weights := make([]u8, n * k)
	defer delete(weights)
	seed := u32(0x2468ACE1)
	for &b in weights {
		seed = seed * 1664525 + 1013904223
		b = u8(seed >> 24)
	}
	s_row := make([]f32, n)
	defer delete(s_row)
	for &v, r in s_row {
		v = 0.03 + f32((r * 5) % 17) * 0.002
	}
	x := make([]f32, k)
	defer delete(x)
	for &v, i in x {
		v = math.sin(f32(i) * 0.13) * 2.0
	}

	rt: vk.Fitq_Runtime
	vk.fitq_runtime_init(&rt, ctx)
	defer vk.fitq_runtime_destroy(&rt, ctx)

	w_buf, _ := vk.create_buffer(ctx, u64(len(weights)), .Device_Local)
	srow_buf, _ := vk.create_buffer(ctx, u64(len(s_row) * 4), .Device_Local)
	x_buf, _ := vk.create_buffer(ctx, u64(k * 4), .Device_Local)
	y_count := n * (BENCH_WARMUP + BENCH_PASSES * iters)
	out_buf, _ := vk.create_buffer(ctx, u64(y_count * 4), .Device_Local)
	defer vk.destroy_buffer(ctx, &w_buf)
	defer vk.destroy_buffer(ctx, &srow_buf)
	defer vk.destroy_buffer(ctx, &x_buf)
	defer vk.destroy_buffer(ctx, &out_buf)
	vk.upload_bytes(ctx, &w_buf, weights)
	vk.upload_bytes(ctx, &srow_buf, mem.slice_to_bytes(s_row))
	vk.upload_bytes(ctx, &x_buf, mem.slice_to_bytes(x))

	w_range := vk.Buffer_Range{buffer = &w_buf}
	sc_range := vk.Buffer_Range{buffer = &srow_buf}
	x_range := vk.Buffer_Range{buffer = &x_buf}
	out_range := vk.Buffer_Range{buffer = &out_buf}

	warmup, warmup_err := vk.cmd_begin(ctx)
	if warmup_err != .None {
		return false
	}
	for i in 0 ..< BENCH_WARMUP {
		out_range.offset = u64(i * n) * 4
		out_range.size = u64(n * 4)
		if vk.cmd_fitq_row_i8_gemv(&warmup, &rt, w_range, sc_range, x_range, out_range, n, k, 0, false) != .None {
			return false
		}
	}
	if vk.cmd_end_and_submit(&warmup) != .None {
		return false
	}
	cmd, cmd_err := vk.cmd_begin(ctx)
	if cmd_err != .None {
		return false
	}
	{
		zone_name: string
		when tracy.ENABLED {
			zone_name = fmt.tprintf("fitq.bench.row8.%dx%d", n, k)
		}
		tracy.zone_dynamic(zone_name)
		for pass in 0 ..< BENCH_PASSES {
			for i in 0 ..< iters {
				out_range.offset = u64((BENCH_WARMUP + pass * iters + i) * n) * 4
				out_range.size = u64(n * 4)
				if vk.cmd_fitq_row_i8_gemv(&cmd, &rt, w_range, sc_range, x_range, out_range, n, k, 0, false) != .None {
					return false
				}
			}
		}
		if vk.cmd_end_and_submit(&cmd) != .None {
			return false
		}
	}
	return true
}

bench_quantize_a8 :: proc(
	ctx: ^vk.Compute_Context, k: int, iters: int,
) -> bool {
	block_size :: 128
	n_blocks := k / block_size
	x := make([]f32, k)
	defer delete(x)
	for &v, i in x {
		v = math.sin(f32(i) * 0.37) * 11.0
	}
	rt: vk.Fitq_Runtime
	vk.fitq_runtime_init(&rt, ctx)
	defer vk.fitq_runtime_destroy(&rt, ctx)
	x_buf, _ := vk.create_buffer(ctx, u64(k * 4), .Device_Local)
	aq_buf, _ := vk.create_buffer(ctx, u64(k), .Device_Local)
	asc_buf, _ := vk.create_buffer(ctx, u64(n_blocks * 4), .Device_Local)
	asum_buf, _ := vk.create_buffer(ctx, u64(n_blocks * 4), .Device_Local)
	defer vk.destroy_buffer(ctx, &x_buf)
	defer vk.destroy_buffer(ctx, &aq_buf)
	defer vk.destroy_buffer(ctx, &asc_buf)
	defer vk.destroy_buffer(ctx, &asum_buf)
	vk.upload_bytes(ctx, &x_buf, mem.slice_to_bytes(x))
	x_range := vk.Buffer_Range{buffer = &x_buf}
	aq_range := vk.Buffer_Range{buffer = &aq_buf}
	asc_range := vk.Buffer_Range{buffer = &asc_buf}
	asum_range := vk.Buffer_Range{buffer = &asum_buf}
	warmup, warmup_err := vk.cmd_begin(ctx)
	if warmup_err != .None {
		return false
	}
	for _ in 0 ..< BENCH_WARMUP {
		if vk.cmd_fitq_quantize_a8(&warmup, &rt, x_range, aq_range, asc_range, asum_range, k, block_size) != .None {
			return false
		}
	}
	if vk.cmd_end_and_submit(&warmup) != .None {
		return false
	}
	cmd, cmd_err := vk.cmd_begin(ctx)
	if cmd_err != .None {
		return false
	}
	{
		zone_name: string
		when tracy.ENABLED {
			zone_name = fmt.tprintf("fitq.bench.quantize_a8.k%d", k)
		}
		tracy.zone_dynamic(zone_name)
		for pass in 0 ..< BENCH_PASSES {
			for _ in 0 ..< iters {
				if vk.cmd_fitq_quantize_a8(&cmd, &rt, x_range, aq_range, asc_range, asum_range, k, block_size) != .None {
					return false
				}
			}
		}
		if vk.cmd_end_and_submit(&cmd) != .None {
			return false
		}
	}
	return true
}

bench_rotate_128 :: proc(
	ctx: ^vk.Compute_Context, k, rows, iters: int,
) -> bool {
	pipeline, pipe_err := vk.create_fitq_rotate_pipeline(ctx)
	if pipe_err != .None {
		return false
	}
	defer vk.destroy_compute_pipeline(ctx, &pipeline)
	src := make([]f32, rows * k)
	defer delete(src)
	dst := make([]f32, rows * k)
	defer delete(dst)
	signs := make([]f32, k)
	defer delete(signs)
	for &v, i in src {
		v = math.sin(f32(i) * 0.07)
	}
	for &v, i in signs {
		v = (i % 5 == 0) ? -1.0 : 1.0
	}
	src_buf, _ := vk.create_buffer(ctx, u64(len(src) * 4), .Device_Local)
	dst_buf, _ := vk.create_buffer(ctx, u64(len(dst) * 4), .Device_Local)
	signs_buf, _ := vk.create_buffer(ctx, u64(len(signs) * 4), .Device_Local)
	defer vk.destroy_buffer(ctx, &src_buf)
	defer vk.destroy_buffer(ctx, &dst_buf)
	defer vk.destroy_buffer(ctx, &signs_buf)
	vk.upload_bytes(ctx, &src_buf, mem.slice_to_bytes(src))
	vk.upload_bytes(ctx, &signs_buf, mem.slice_to_bytes(signs))
	warmup, warmup_err := vk.cmd_begin(ctx)
	if warmup_err != .None {
		return false
	}
	for _ in 0 ..< BENCH_WARMUP {
		if vk.fitq_rotate_apply(&warmup, &pipeline, &src_buf, &dst_buf, &signs_buf, rows, k, 128, false) != .None {
			return false
		}
	}
	if vk.cmd_end_and_submit(&warmup) != .None {
		return false
	}
	cmd, cmd_err := vk.cmd_begin(ctx)
	if cmd_err != .None {
		return false
	}
	{
		zone_name: string
		when tracy.ENABLED {
			zone_name = fmt.tprintf("fitq.bench.rotate.k%d.rows%d", k, rows)
		}
		tracy.zone_dynamic(zone_name)
		for pass in 0 ..< BENCH_PASSES {
			for _ in 0 ..< iters {
				if vk.fitq_rotate_apply(&cmd, &pipeline, &src_buf, &dst_buf, &signs_buf, rows, k, 128, false) != .None {
					return false
				}
			}
		}
		if vk.cmd_end_and_submit(&cmd) != .None {
			return false
		}
	}
	return true
}

bench_fused_rotate_quantize :: proc(
	ctx: ^vk.Compute_Context, k, rows, iters: int,
) -> bool {
	block_size :: 128
	n_blocks := k / block_size
	x := make([]f32, rows * k)
	defer delete(x)
	for &v, i in x {
		v = math.sin(f32(i) * 0.07) * 3.0
	}
	signs := make([]u32, k / 32)
	defer delete(signs)
	for &v, i in signs {
		v = u32(0xAAAAAAAA) ~ (u32(i) * 0x01010101)
	}
	rt: vk.Fitq_Runtime
	vk.fitq_runtime_init(&rt, ctx)
	defer vk.fitq_runtime_destroy(&rt, ctx)
	x_buf, _ := vk.create_buffer(ctx, u64(len(x) * 4), .Device_Local)
	signs_buf, _ := vk.create_buffer(ctx, u64(len(signs) * 4), .Device_Local)
	aq_buf, _ := vk.create_buffer(ctx, u64(rows * k), .Device_Local)
	asc_buf, _ := vk.create_buffer(ctx, u64(rows * n_blocks * 4), .Device_Local)
	asum_buf, _ := vk.create_buffer(ctx, u64(rows * n_blocks * 4), .Device_Local)
	defer vk.destroy_buffer(ctx, &x_buf)
	defer vk.destroy_buffer(ctx, &signs_buf)
	defer vk.destroy_buffer(ctx, &aq_buf)
	defer vk.destroy_buffer(ctx, &asc_buf)
	defer vk.destroy_buffer(ctx, &asum_buf)
	vk.upload_bytes(ctx, &x_buf, mem.slice_to_bytes(x))
	vk.upload_bytes(ctx, &signs_buf, mem.slice_to_bytes(signs))
	x_range := vk.Buffer_Range{buffer = &x_buf}
	signs_range := vk.Buffer_Range{buffer = &signs_buf}
	aq_range := vk.Buffer_Range{buffer = &aq_buf}
	asc_range := vk.Buffer_Range{buffer = &asc_buf}
	asum_range := vk.Buffer_Range{buffer = &asum_buf}
	warmup, warmup_err := vk.cmd_begin(ctx)
	if warmup_err != .None {
		return false
	}
	for _ in 0 ..< BENCH_WARMUP {
		if vk.cmd_fitq_rotate_quantize_a8(&warmup, &rt, x_range, signs_range, aq_range, asc_range, asum_range, k, rows) != .None {
			return false
		}
	}
	if vk.cmd_end_and_submit(&warmup) != .None {
		return false
	}
	cmd, cmd_err := vk.cmd_begin(ctx)
	if cmd_err != .None {
		return false
	}
	{
		zone_name: string
		when tracy.ENABLED {
			zone_name = fmt.tprintf("fitq.bench.rotate_quantize.k%d.rows%d", k, rows)
		}
		tracy.zone_dynamic(zone_name)
		for pass in 0 ..< BENCH_PASSES {
			for _ in 0 ..< iters {
				if vk.cmd_fitq_rotate_quantize_a8(&cmd, &rt, x_range, signs_range, aq_range, asc_range, asum_range, k, rows) != .None {
					return false
				}
			}
		}
		if vk.cmd_end_and_submit(&cmd) != .None {
			return false
		}
	}
	return true
}

bench_row8_section :: proc(ctx: ^vk.Compute_Context) {
	for shape in ROW8_SHAPES {
		fmt.printf("\nshape=%s (%dx%d)\n", shape.label, shape.n, shape.k)
		if !bench_row_i8(ctx, shape, shape.iters) {
			fmt.printf("  %-11s failed\n", "plain8-A16")
		}
		_ = bench_ggml_gemv(ctx, "Q8_0", "gemv_q8_0.spv", 36, 32, 32, shape.n, shape.k, shape.iters)
	}
	fmt.printf("\nquantize_a8 (block 128, rows 1)\n")
	for k in ([3]int{512, 2048, 8192}) {
		if !bench_quantize_a8(ctx, k, 256) {
			fmt.printf("  k=%-5d failed\n", k)
		}
	}
	fmt.printf("\nrotate (block 128) vs fused rotate+quantize\n")
	for k in ([3]int{512, 2048, 8192}) {
		for rows in ([2]int{1, 128}) {
			rot_ok := bench_rotate_128(ctx, k, rows, 256)
			fused_ok := bench_fused_rotate_quantize(ctx, k, rows, 256)
			if !rot_ok || !fused_ok {
				fmt.printf("  k=%-5d rows=%-3d failed\n", k, rows)
			}
		}
	}
}

main :: proc() {
	defer tracy.end(0)
	ctx: vk.Compute_Context
	has_vk := vk.vk_init(&ctx) == .None
	defer if has_vk {
		vk.vk_destroy(&ctx)
	}
	if has_vk {
		fmt.printf("FITQ microbench: GPU=%s int8=%v idp=%v dp4a_s8=%v\n",
			ctx.caps.name,
			ctx.caps.shader_int8,
			ctx.caps.shader_integer_dot_product,
			ctx.caps.integer_dot_product_4x8_signed_accelerated)
		fmt.printf("Theoretical VRAM roofline: %.1f GB/s (256-bit GDDR5 at 8000 MT/s)\n", PEAK_VRAM_GBS)
	} else {
		fmt.printf("FITQ microbench: GPU unavailable, CPU only\n")
	}
	only_row8 := false
	only_moe := false
	only_dense := false
	only_hc := false
	code_filter := ""
	only_gemm, gemm_packed := false, false
	args := os.args[1:]
	for index := 0; index < len(args); index += 1 {
		arg := args[index]
		if arg == "--row8" {
			only_row8 = true
		} else if arg == "--moe" {
			only_moe = true
		} else if arg == "--dense" {
			only_dense = true
		} else if arg == "--gemm" || arg == "--gemm-packed" {
			only_gemm, gemm_packed = true, arg == "--gemm-packed"
		} else if arg == "--hc" {
			only_hc = true
		} else if arg == "--code" && index + 1 < len(args) {
			index += 1
			code_filter = args[index]
		}
	}
	if only_hc {
		if has_vk {
			bench_hc_section(&ctx)
		}
		return
	}
	if only_moe {
		if has_vk {
			bench_fitq_moe_layer(&ctx, 1, 2, 1, MOE_MIXED_CASE)
			bench_fitq_moe_layer(&ctx, 3, 2, 1, MOE_MIXED_CASE)
			bench_fitq_moe_layer(&ctx, 1, 2, 1, MOE_FQ2P5_CASE)
			bench_fitq_moe_layer(&ctx, 1, 2, 1, MOE_FQ3_CASE)
			bench_q3k_moe_layer(&ctx)
		}
		return
	}
	if only_gemm {
		if has_vk {
			bench_gemm_section(&ctx, gemm_packed)
		}
		return
	}
	if only_dense {
		if has_vk {
			bench_dense_section(&ctx)
		}
		return
	}
	if !only_row8 {
		for shape in BENCH_SHAPES {
			bench_shape(&ctx, has_vk, shape, code_filter)
		}
	}
	if has_vk {
		bench_row8_section(&ctx)
	}
}
