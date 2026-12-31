package main

import "core:fmt"
import quant "../../src/quant"
import vk "../../src/vk"

GEMM_ROWS := [?]int{1, 4, 8, 16, 32, 64, 128}

Gemm_State :: struct {
	pipeline:     vk.Compute_Pipeline,
	code:         quant.Fitq_Code,
	tier:         int, // Largest row count of the packed kernel. 0 selects plain8.
	weight_bytes: int,
	n, k, rows:   int,
	step:         u32,
	weights, scales, x, x_scales, x_sums, out: vk.Buffer,
}

gemm_record :: proc(ctx: ^vk.Compute_Context, command: ^vk.Command, data: rawptr) -> bool {
	s := cast(^Gemm_State)data
	weights := dense_cycle_range(&s.weights, s.weight_bytes, s.step)
	s.step += 1
	err: vk.Vk_Error
	if s.tier == 0 {
		err = vk.cmd_fitq_plain8_multi(
			command, &s.pipeline, weights, dense_range(&s.scales), dense_range(&s.x), dense_range(&s.out),
			s.n, s.k, s.rows, 0,
		)
	} else {
		spec := quant.FITQ_SPECS[s.code]
		ranges := [vk.FITQ_MULTI_BINDING_COUNT]vk.Buffer_Range{
			weights, dense_range(&s.scales), dense_range(&s.x), dense_range(&s.x_scales),
			dense_range(&s.x_sums), dense_range(&s.out),
		}
		params, plan := vk.fitq_multi_params(s.n, s.k, 128, s.rows, 0, 0, spec.default_unit, spec.centre)
		if s.tier < 64 {
			plan.y = 1
		}
		err = vk.cmd_fitq_multi(command, &s.pipeline, s.code, ranges[:], params, plan)
	}
	vk.cmd_barrier_compute_buffers(command, []^vk.Buffer{&s.out})
	return err == .None
}

gemm_bench :: proc(ctx: ^vk.Compute_Context, code: quant.Fitq_Code, tier, n, k: int) {
	s := Gemm_State{code = code, tier = tier, n = n, k = k, weight_bytes = n * k}
	err: vk.Vk_Error
	switch tier {
	case 0:  s.pipeline, err = vk.create_fitq_plain8_multi_pipeline(ctx)
	case 4:  s.pipeline, err = vk.create_fitq_multi_small_pipeline(ctx, code)
	case 8:  s.pipeline, err = vk.create_fitq_multi_small8_pipeline(ctx, code)
	case 16: s.pipeline, err = vk.create_fitq_multi_small16_pipeline(ctx, code)
	case:    s.pipeline, err = vk.create_fitq_multi_pipeline(ctx, code)
	}
	if err != .None {
		fmt.printf("  pipeline failed: %s\n", vk.vk_error_string(err))
		return
	}
	defer vk.destroy_compute_pipeline(ctx, &s.pipeline)
	if tier != 0 {
		s.weight_bytes = n / 16 * (k / 16) * quant.FITQ_SPECS[code].words_per_tile * 4
	}
	max_rows := GEMM_ROWS[len(GEMM_ROWS) - 1]
	s.weights = dense_weight_buffer(ctx, s.weight_bytes, 0x91)
	s.scales = dense_device_buffer(ctx, n * 4, 0x3C)
	s.x = dense_device_buffer(ctx, max_rows * k * 4, 0x3C)
	s.x_scales = dense_device_buffer(ctx, max_rows * k / 128 * 4, 0x3C)
	s.x_sums = dense_device_buffer(ctx, max_rows * k / 128 * 4, 0)
	s.out = dense_scratch(ctx, max_rows * n * 4)
	defer for buffer in ([]^vk.Buffer{&s.weights, &s.scales, &s.x, &s.x_scales, &s.x_sums, &s.out}) {
		vk.destroy_buffer(ctx, buffer)
	}
	label := "plain8" if tier == 0 else quant.FITQ_SPECS[code].name
	for rows in GEMM_ROWS {
		if tier != 0 && tier < 64 && rows > tier {
			break
		}
		s.rows = rows
		us, ok := dense_bench_record(ctx, 8, gemm_record, &s)
		if !ok {
			fmt.printf("  %s %dx%d rows=%d failed\n", label, n, k, rows)
			continue
		}
		fmt.printf("  %-6s tier=%-2d %5dx%-5d rows=%-3d %8.1f us  %7.2f us/row  %6.1f GB/s weights  %6.0f GMAC/s\n",
			label, tier, n, k, rows, us, us / f64(rows), f64(s.weight_bytes) / us / 1000.0,
			f64(n * k * rows) / us / 1000.0)
	}
}

// bench_gemm_section prints the time of the prefill kernels for each row count, with
// the matrix shapes of Qwen4-35B-A3B. The packed codes run in each kernel that accepts
// the row count, which shows where the next kernel becomes faster.
bench_gemm_section :: proc(ctx: ^vk.Compute_Context, packed: bool) {
	if !packed {
		for shape in ([3][2]int{{256, 8192}, {8192, 256}, {2048, 4096}}) {
			gemm_bench(ctx, .FQ6, 0, shape[0], shape[1])
		}
		return
	}
	for code in ([2]quant.Fitq_Code{.FQ2P5, .FQ3}) {
		for shape in ([2][2]int{{1024, 2048}, {2048, 512}}) {
			for tier in ([4]int{4, 8, 16, 64}) {
				gemm_bench(ctx, code, tier, shape[0], shape[1])
			}
		}
	}
}
