// Focused microbenchmark for all 15 FITQ 2.0 GEMV kernels (`fq0p5`..`fq6`)
// against Ternshift Q2_K, Q3_K and Q4_K GEMV kernels. It uses synthetic
// deterministic weights in memory and reads no model files. Run with:
//   odin run tools/fitq_bench -o:speed -define:TERNSHIFT_RUNTIME_SHADERS=true
package main

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:slice"
import "core:time"
import cpu "../../src/cpu"
import quant "../../src/quant"
import vk "../../src/vk"

Bench_Shape :: struct {
	label: string,
	n:     int,
	k:     int,
	iters: int,
}

BENCH_SHAPES := [?]Bench_Shape{
	{label = "expert_down", n = 2048, k = 512, iters = 80},
	{label = "large_proj", n = 4096, k = 4096, iters = 24},
	{label = "dense_proj", n = 12288, k = 2048, iters = 16},
}

ROW8_SHAPES := [?]Bench_Shape{
	{label = "mixer_down", n = 256, k = 8192, iters = 64},
	{label = "mixer_up", n = 8192, k = 256, iters = 64},
	{label = "expert_down", n = 2048, k = 512, iters = 80},
	{label = "dense_proj", n = 2048, k = 4096, iters = 32},
}

BENCH_WARMUP :: 24
BENCH_PASSES :: 5
bench_multi_m := [6]int{2, 3, 4, 8, 16, 67}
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

median_f64 :: proc(values: []f64) -> f64 {
	slice.sort(values)
	return values[len(values) / 2]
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
) -> (us: f64, ok: bool) {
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
		return 0, false
	}
	defer vk.destroy_shader(&shader)
	pipeline, pipe_err := vk.create_compute_pipeline(ctx, shader, 3, size_of(QB_Gemv_Params))
	if pipe_err != .None {
		fmt.printf("  %-8s pipeline failed: %s\n", label, vk.vk_error_string(pipe_err))
		return 0, false
	}
	defer vk.destroy_compute_pipeline(ctx, &pipeline)
	set, set_err := vk.allocate_descriptor_set(ctx, &pipeline)
	if set_err != .None {
		return 0, false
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

	queries, q_err := vk.create_timestamp_queries(ctx, u32(2 * BENCH_PASSES))
	if q_err != .None || !queries.valid {
		return 0, false
	}
	defer vk.destroy_timestamp_queries(ctx, &queries)

	groups, lanes_log2 := ggml_gemv_plan(n, k, unit)
	cmd, cmd_err := vk.cmd_begin(ctx)
	if cmd_err != .None {
		return 0, false
	}
	vk.cmd_reset_timestamps(&cmd, &queries)
	vk.cmd_bind_pipeline(&cmd, &pipeline)
	bufs := [3]^vk.Buffer{&w_buf, &x_buf, &y_buf}
	vk.cmd_bind_buffers(&cmd, set, bufs[:])

	params := QB_Gemv_Params {
		n                  = u32(n),
		k                  = u32(k),
		lanes_per_row_log2 = lanes_log2,
	}
	for i in 0 ..< BENCH_WARMUP {
		params.output_offset = u32(i * n)
		vk.cmd_push_constants(&cmd, &pipeline, &params, size_of(params))
		vk.cmd_dispatch(&cmd, groups)
	}
	for pass in 0 ..< BENCH_PASSES {
		vk.cmd_write_timestamp(&cmd, &queries, u32(2 * pass))
		for i in 0 ..< iters {
			params.output_offset = u32((BENCH_WARMUP + pass * iters + i) * n)
			vk.cmd_push_constants(&cmd, &pipeline, &params, size_of(params))
			vk.cmd_dispatch(&cmd, groups)
		}
		vk.cmd_write_timestamp(&cmd, &queries, u32(2 * pass + 1))
	}
	if err := vk.cmd_end_and_submit(&cmd); err != .None {
		return 0, false
	}

	samples: [BENCH_PASSES]f64
	for pass in 0 ..< BENCH_PASSES {
		ns, elapsed_err := vk.elapsed_ns(ctx, queries, u32(2 * pass), u32(2 * pass + 1))
		if elapsed_err != .None {
			return 0, false
		}
		samples[pass] = (f64(ns) / f64(iters)) / 1000.0
	}
	us = median_f64(samples[:])
	gbs := f64(weight_bytes) / (us * 1000.0)
	fmt.printf("  %-8s %7.2f us/iter  %6.2f GB/s (%5.1f%% peak)  %6.2f GW/s  (%.2f MiB)\n",
		label, us, gbs, 100.0 * gbs / PEAK_VRAM_GBS, f64(n) * f64(k) / (us * 1000.0),
		f64(weight_bytes) / (1024.0 * 1024.0))
	return us, true
}

Q3K_Multi_Times :: struct {
	per_token: [len(bench_multi_m)]f64,
	ok:        [len(bench_multi_m)]bool,
}

bench_multi_iters :: proc(shape: Bench_Shape, m: int) -> int {
	return max(3, shape.iters / m)
}

bench_q3k_multi_ref :: proc(ctx: ^vk.Compute_Context, shape: Bench_Shape) -> (times: Q3K_Multi_Times) {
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

	queries, q_err := vk.create_timestamp_queries(ctx, u32(2 * BENCH_PASSES))
	if q_err != .None || !queries.valid {
		return
	}
	defer vk.destroy_timestamp_queries(ctx, &queries)

	for m, mi in bench_multi_m {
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
		cmd, cmd_err := vk.cmd_begin(ctx)
		if cmd_err != .None {
			vk.destroy_compute_pipeline(ctx, &pipeline)
			continue
		}
		vk.cmd_reset_timestamps(&cmd, &queries)
		vk.cmd_bind_pipeline(&cmd, &pipeline)
		bufs := [3]^vk.Buffer{&w_buf, &x_buf, &y_buf}
		_ = vk.cmd_bind_buffers(&cmd, set, bufs[:])
		params: QB_Gemv_Params
		plan_groups, lanes_log2 := ggml_gemv_plan(n, k, 32)
		gemm_x, gemm_y, _ := vk.gemm_small_plan(n, k, m, false)
		if m > 16 {
			gemm_x = u32((n + 63) / 64)
			gemm_y = u32((m + 63) / 64)
		}
		dispatch_index := 0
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
		for pass in 0 ..< BENCH_PASSES {
			vk.cmd_write_timestamp(&cmd, &queries, u32(2 * pass))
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
			vk.cmd_write_timestamp(&cmd, &queries, u32(2 * pass + 1))
		}
		if vk.cmd_end_and_submit(&cmd) != .None {
			vk.destroy_compute_pipeline(ctx, &pipeline)
			continue
		}
		samples: [BENCH_PASSES]f64
		valid := true
		for pass in 0 ..< BENCH_PASSES {
			ns, elapsed_err := vk.elapsed_ns(ctx, queries, u32(2 * pass), u32(2 * pass + 1))
			if elapsed_err != .None {
				valid = false
				break
			}
			samples[pass] = (f64(ns) / f64(iters)) / 1000.0 / f64(m)
		}
		vk.destroy_compute_pipeline(ctx, &pipeline)
		if valid {
			times.per_token[mi] = median_f64(samples[:])
			times.ok[mi] = true
			kind := "gemm64"
			if m <= 4 {
				kind = "gemv"
			} else if m <= 8 {
				kind = "gemm8"
			} else if m <= 16 {
				kind = "gemm16"
			}
			fmt.printf("  Q3_K-M%-2d %7.2f us/tok  (%s)\n",
				m, times.per_token[mi], kind)
		}
	}
	return
}

bench_fitq_code :: proc(
	ctx: ^vk.Compute_Context,
	has_vk: bool,
	code: quant.Fitq_Code,
	shape: Bench_Shape,
	q3_ref: Q3K_Multi_Times,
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

	weight_bytes := f64(len(streams) * 4 + len(s_row) * 4)
	cpu.fitq_gemv(&mat, x, y_cpu, x_rot, a_q, a_blocks)
	cpu_iters := max(1, shape.iters / 16)
	t0 := time.now()
	for _ in 0 ..< cpu_iters {
		cpu.fitq_gemv(&mat, x, y_cpu, x_rot, a_q, a_blocks)
	}
	cpu_ns := f64(time.duration_nanoseconds(time.since(t0))) / f64(cpu_iters)
	fmt.printf("  cpu-%-4s %7.2f us/iter  %6.2f GB/s  (%.2f MiB, CPU 1T ref)\n",
		spec.name, cpu_ns / 1000.0, weight_bytes / cpu_ns, weight_bytes / (1024.0 * 1024.0))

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

	queries, q_err := vk.create_timestamp_queries(ctx, u32(2 * BENCH_PASSES))
	if q_err != .None || !queries.valid {
		return
	}
	defer vk.destroy_timestamp_queries(ctx, &queries)

	bufs := [6]^vk.Buffer{&streams_buf, &s_row_buf, &a_q_buf, &a_scales_buf, &a_sums_buf, &out_buf}
	params, groups := vk.fitq_gemv_params(code, n, k, block_size, 0, spec.default_unit, spec.centre)

	cmd, cmd_err := vk.cmd_begin(ctx)
	if cmd_err != .None {
		return
	}
	vk.cmd_reset_timestamps(&cmd, &queries)
	vk.cmd_bind_pipeline(&cmd, &pipeline)
	vk.cmd_bind_buffers(&cmd, set, bufs[:])
	for i in 0 ..< BENCH_WARMUP {
		params.out_offset = u32(i * n)
		vk.cmd_fitq_gemv(&cmd, &pipeline, code, params, groups)
	}
	for pass in 0 ..< BENCH_PASSES {
		vk.cmd_write_timestamp(&cmd, &queries, u32(2 * pass))
		for i in 0 ..< shape.iters {
			params.out_offset = u32((BENCH_WARMUP + pass * shape.iters + i) * n)
			vk.cmd_fitq_gemv(&cmd, &pipeline, code, params, groups)
		}
		vk.cmd_write_timestamp(&cmd, &queries, u32(2 * pass + 1))
	}
	if err := vk.cmd_end_and_submit(&cmd); err != .None {
		fmt.printf("  %-8s submit failed: %s\n", spec.name, vk.vk_error_string(err))
		return
	}

	samples: [BENCH_PASSES]f64
	for pass in 0 ..< BENCH_PASSES {
		ns, elapsed_err := vk.elapsed_ns(ctx, queries, u32(2 * pass), u32(2 * pass + 1))
		if elapsed_err != .None {
			return
		}
		samples[pass] = (f64(ns) / f64(shape.iters)) / 1000.0
	}
	fq_us := median_f64(samples[:])
	fq_gbs := weight_bytes / (fq_us * 1000.0)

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
	fmt.printf("  %-8s %7.2f us/iter  %6.2f GB/s (%5.1f%% peak)  %6.2f GW/s  (%.2f MiB, max_err=%.2e)\n",
		spec.name, fq_us, fq_gbs, 100.0 * fq_gbs / PEAK_VRAM_GBS,
		f64(n) * f64(k) / (fq_us * 1000.0), weight_bytes / (1024.0 * 1024.0), max_err)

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
	if small_err != .None || small8_err != .None || small16_err != .None || gemm_err != .None {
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
	ranges := [vk.FITQ_MULTI_BINDING_COUNT]vk.Buffer_Range{
		{buffer = &streams_buf},
		{buffer = &s_row_buf},
		{buffer = &multi_aq_buf},
		{buffer = &multi_scales_buf},
		{buffer = &multi_sums_buf},
		{buffer = &multi_out_buf},
	}
	for m, mi in bench_multi_m {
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
		cmd, multi_cmd_err := vk.cmd_begin(ctx)
		if multi_cmd_err != .None {
			continue
		}
		vk.cmd_reset_timestamps(&cmd, &queries)
		dispatch_index := 0
		for _ in 0 ..< 4 {
			multi_params.out_offset = u32((dispatch_index & 1) * m * n)
			if m <= 4 {
				_ = vk.cmd_fitq_multi_small(&cmd, &small_pipe, code, ranges[:], multi_params, plan)
			} else if m <= 8 {
				_ = vk.cmd_fitq_multi_small8(&cmd, &small8_pipe, code, ranges[:], multi_params, plan)
			} else if m <= 16 {
				_ = vk.cmd_fitq_multi_small16(
					&cmd, &small16_pipe, code, ranges[:], multi_params, plan)
			} else {
				_ = vk.cmd_fitq_multi(&cmd, &gemm_pipe, code, ranges[:], multi_params, plan)
			}
			dispatch_index += 1
		}
		for pass in 0 ..< BENCH_PASSES {
			vk.cmd_write_timestamp(&cmd, &queries, u32(2 * pass))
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
			vk.cmd_write_timestamp(&cmd, &queries, u32(2 * pass + 1))
		}
		if vk.cmd_end_and_submit(&cmd) != .None {
			continue
		}
		mux_samples: [BENCH_PASSES]f64
		valid := true
		for pass in 0 ..< BENCH_PASSES {
			ns, elapsed_err := vk.elapsed_ns(ctx, queries, u32(2 * pass), u32(2 * pass + 1))
			if elapsed_err != .None {
				valid = false
				break
			}
			mux_samples[pass] = (f64(ns) / f64(iters)) / 1000.0 / f64(m)
		}
		if !valid {
			continue
		}
		us_token := median_f64(mux_samples[:])
		us_dispatch := us_token * f64(m)
		vs_gemv := (fq_us * f64(m)) / us_dispatch
		if q3_ref.ok[mi] {
			vs_q3 := q3_ref.per_token[mi] / us_token
			fmt.printf("  %-8s M=%-2d %7.2f us/tok  %5.2fx vs MxGEMV  %5.2fx vs Q3_K\n",
				spec.name, m, us_token, vs_gemv, vs_q3)
		} else {
			fmt.printf("  %-8s M=%-2d %7.2f us/tok  %5.2fx vs MxGEMV\n",
				spec.name, m, us_token, vs_gemv)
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
	q3_ref: Q3K_Multi_Times
	if has_vk && code_filter == "" {
		_, _ = bench_ggml_gemv(ctx, "Q3_K", "gemv_q3_k.spv", size_of(quant.Block_Q3_K), 256, 32, shape.n, shape.k, shape.iters)
		q3_ref = bench_q3k_multi_ref(ctx, shape)
	}
	for code in quant.Fitq_Code {
		if code_filter == "" || quant.FITQ_SPECS[code].name == code_filter {
			bench_fitq_code(ctx, has_vk, code, shape, q3_ref)
		}
	}
	if !has_vk {
		return
	}
	bench_ggml_gemv(ctx, "Q2_K", "gemv_q2_k.spv", size_of(quant.Block_Q2_K), 256, 32, shape.n, shape.k, shape.iters)
	bench_ggml_gemv(ctx, "Q4_K", "gemv_q4_k.spv", size_of(quant.Block_Q4_K), 256, 32, shape.n, shape.k, shape.iters)
}

bench_row_i8 :: proc(
	ctx: ^vk.Compute_Context, shape: Bench_Shape, iters: int,
) -> (us: f64, gbs: f64, ok: bool) {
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

	queries, q_err := vk.create_timestamp_queries(ctx, u32(2 * BENCH_PASSES))
	if q_err != .None || !queries.valid {
		return 0, 0, false
	}
	defer vk.destroy_timestamp_queries(ctx, &queries)
	w_range := vk.Buffer_Range{buffer = &w_buf}
	sc_range := vk.Buffer_Range{buffer = &srow_buf}
	x_range := vk.Buffer_Range{buffer = &x_buf}
	out_range := vk.Buffer_Range{buffer = &out_buf}

	cmd, cmd_err := vk.cmd_begin(ctx)
	if cmd_err != .None {
		return 0, 0, false
	}
	vk.cmd_reset_timestamps(&cmd, &queries)
	for i in 0 ..< BENCH_WARMUP {
		out_range.offset = u64(i * n) * 4
		out_range.size = u64(n * 4)
		if vk.cmd_fitq_row_i8_gemv(&cmd, &rt, w_range, sc_range, x_range, out_range, n, k, 0, false) != .None {
			return 0, 0, false
		}
	}
	for pass in 0 ..< BENCH_PASSES {
		vk.cmd_write_timestamp(&cmd, &queries, u32(2 * pass))
		for i in 0 ..< iters {
			out_range.offset = u64((BENCH_WARMUP + pass * iters + i) * n) * 4
			out_range.size = u64(n * 4)
			if vk.cmd_fitq_row_i8_gemv(&cmd, &rt, w_range, sc_range, x_range, out_range, n, k, 0, false) != .None {
				return 0, 0, false
			}
		}
		vk.cmd_write_timestamp(&cmd, &queries, u32(2 * pass + 1))
	}
	if vk.cmd_end_and_submit(&cmd) != .None {
		return 0, 0, false
	}
	samples: [BENCH_PASSES]f64
	for pass in 0 ..< BENCH_PASSES {
		ns, elapsed_err := vk.elapsed_ns(ctx, queries, u32(2 * pass), u32(2 * pass + 1))
		if elapsed_err != .None {
			return 0, 0, false
		}
		samples[pass] = (f64(ns) / f64(iters)) / 1000.0
	}
	us = median_f64(samples[:])
	weight_bytes := f64(len(weights) + len(s_row) * 4)
	gbs = weight_bytes / (us * 1000.0)
	return us, gbs, true
}

bench_quantize_a8 :: proc(
	ctx: ^vk.Compute_Context, k: int, iters: int,
) -> (us: f64, ok: bool) {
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
	queries, q_err := vk.create_timestamp_queries(ctx, u32(2 * BENCH_PASSES))
	if q_err != .None || !queries.valid {
		return 0, false
	}
	defer vk.destroy_timestamp_queries(ctx, &queries)
	x_range := vk.Buffer_Range{buffer = &x_buf}
	aq_range := vk.Buffer_Range{buffer = &aq_buf}
	asc_range := vk.Buffer_Range{buffer = &asc_buf}
	asum_range := vk.Buffer_Range{buffer = &asum_buf}
	cmd, cmd_err := vk.cmd_begin(ctx)
	if cmd_err != .None {
		return 0, false
	}
	vk.cmd_reset_timestamps(&cmd, &queries)
	for _ in 0 ..< BENCH_WARMUP {
		if vk.cmd_fitq_quantize_a8(&cmd, &rt, x_range, aq_range, asc_range, asum_range, k, block_size) != .None {
			return 0, false
		}
	}
	for pass in 0 ..< BENCH_PASSES {
		vk.cmd_write_timestamp(&cmd, &queries, u32(2 * pass))
		for _ in 0 ..< iters {
			if vk.cmd_fitq_quantize_a8(&cmd, &rt, x_range, aq_range, asc_range, asum_range, k, block_size) != .None {
				return 0, false
			}
		}
		vk.cmd_write_timestamp(&cmd, &queries, u32(2 * pass + 1))
	}
	if vk.cmd_end_and_submit(&cmd) != .None {
		return 0, false
	}
	samples: [BENCH_PASSES]f64
	for pass in 0 ..< BENCH_PASSES {
		ns, elapsed_err := vk.elapsed_ns(ctx, queries, u32(2 * pass), u32(2 * pass + 1))
		if elapsed_err != .None {
			return 0, false
		}
		samples[pass] = (f64(ns) / f64(iters)) / 1000.0
	}
	return median_f64(samples[:]), true
}

bench_rotate_128 :: proc(
	ctx: ^vk.Compute_Context, k, rows, iters: int,
) -> (us: f64, ok: bool) {
	pipeline, pipe_err := vk.create_fitq_rotate_pipeline(ctx)
	if pipe_err != .None {
		return 0, false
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
	queries, q_err := vk.create_timestamp_queries(ctx, u32(2 * BENCH_PASSES))
	if q_err != .None || !queries.valid {
		return 0, false
	}
	defer vk.destroy_timestamp_queries(ctx, &queries)
	cmd, cmd_err := vk.cmd_begin(ctx)
	if cmd_err != .None {
		return 0, false
	}
	vk.cmd_reset_timestamps(&cmd, &queries)
	for _ in 0 ..< BENCH_WARMUP {
		if vk.fitq_rotate_apply(&cmd, &pipeline, &src_buf, &dst_buf, &signs_buf, rows, k, 128, false) != .None {
			return 0, false
		}
	}
	for pass in 0 ..< BENCH_PASSES {
		vk.cmd_write_timestamp(&cmd, &queries, u32(2 * pass))
		for _ in 0 ..< iters {
			if vk.fitq_rotate_apply(&cmd, &pipeline, &src_buf, &dst_buf, &signs_buf, rows, k, 128, false) != .None {
				return 0, false
			}
		}
		vk.cmd_write_timestamp(&cmd, &queries, u32(2 * pass + 1))
	}
	if vk.cmd_end_and_submit(&cmd) != .None {
		return 0, false
	}
	samples: [BENCH_PASSES]f64
	for pass in 0 ..< BENCH_PASSES {
		ns, elapsed_err := vk.elapsed_ns(ctx, queries, u32(2 * pass), u32(2 * pass + 1))
		if elapsed_err != .None {
			return 0, false
		}
		samples[pass] = (f64(ns) / f64(iters)) / 1000.0
	}
	return median_f64(samples[:]), true
}

bench_fused_rotate_quantize :: proc(
	ctx: ^vk.Compute_Context, k, rows, iters: int,
) -> (us: f64, ok: bool) {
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
	queries, q_err := vk.create_timestamp_queries(ctx, u32(2 * BENCH_PASSES))
	if q_err != .None || !queries.valid {
		return 0, false
	}
	defer vk.destroy_timestamp_queries(ctx, &queries)
	x_range := vk.Buffer_Range{buffer = &x_buf}
	signs_range := vk.Buffer_Range{buffer = &signs_buf}
	aq_range := vk.Buffer_Range{buffer = &aq_buf}
	asc_range := vk.Buffer_Range{buffer = &asc_buf}
	asum_range := vk.Buffer_Range{buffer = &asum_buf}
	cmd, cmd_err := vk.cmd_begin(ctx)
	if cmd_err != .None {
		return 0, false
	}
	vk.cmd_reset_timestamps(&cmd, &queries)
	for _ in 0 ..< BENCH_WARMUP {
		if vk.cmd_fitq_rotate_quantize_a8(&cmd, &rt, x_range, signs_range, aq_range, asc_range, asum_range, k, rows) != .None {
			return 0, false
		}
	}
	for pass in 0 ..< BENCH_PASSES {
		vk.cmd_write_timestamp(&cmd, &queries, u32(2 * pass))
		for _ in 0 ..< iters {
			if vk.cmd_fitq_rotate_quantize_a8(&cmd, &rt, x_range, signs_range, aq_range, asc_range, asum_range, k, rows) != .None {
				return 0, false
			}
		}
		vk.cmd_write_timestamp(&cmd, &queries, u32(2 * pass + 1))
	}
	if vk.cmd_end_and_submit(&cmd) != .None {
		return 0, false
	}
	samples: [BENCH_PASSES]f64
	for pass in 0 ..< BENCH_PASSES {
		ns, elapsed_err := vk.elapsed_ns(ctx, queries, u32(2 * pass), u32(2 * pass + 1))
		if elapsed_err != .None {
			return 0, false
		}
		samples[pass] = (f64(ns) / f64(iters)) / 1000.0
	}
	return median_f64(samples[:]), true
}

bench_row8_section :: proc(ctx: ^vk.Compute_Context) {
	for shape in ROW8_SHAPES {
		fmt.printf("\nshape=%s (%dx%d)\n", shape.label, shape.n, shape.k)
		us, gbs, ok := bench_row_i8(ctx, shape, shape.iters)
		if !ok {
			fmt.printf("  %-11s failed\n", "plain8-A16")
		} else {
			fmt.printf("  %-11s %7.2f us/iter  %6.2f GB/s  (%.2f MiB)\n",
				"plain8-A16", us, gbs, f64(shape.n * shape.k) / (1024.0 * 1024.0))
		}
		bench_ggml_gemv(ctx, "Q8_0", "gemv_q8_0.spv", 36, 32, 32, shape.n, shape.k, shape.iters)
	}
	fmt.printf("\nquantize_a8 (block 128, rows 1)\n")
	for k in ([3]int{512, 2048, 8192}) {
		us, ok := bench_quantize_a8(ctx, k, 256)
		if !ok {
			fmt.printf("  k=%-5d failed\n", k)
		} else {
			fmt.printf("  k=%-5d %7.2f us/iter\n", k, us)
		}
	}
	fmt.printf("\nrotate (block 128) vs fused rotate+quantize\n")
	for k in ([3]int{512, 2048, 8192}) {
		for rows in ([2]int{1, 128}) {
			rot_us, rot_ok := bench_rotate_128(ctx, k, rows, 256)
			fused_us, fused_ok := bench_fused_rotate_quantize(ctx, k, rows, 256)
			if !rot_ok || !fused_ok {
				fmt.printf("  k=%-5d rows=%-3d failed\n", k, rows)
			} else {
				fmt.printf("  k=%-5d rows=%-3d rotate=%7.2f us  fused=%7.2f us\n", k, rows, rot_us, fused_us)
			}
		}
	}
}

main :: proc() {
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
