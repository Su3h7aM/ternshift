package main

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import tensor "./tensor"

// Tests for the hardware quantization benchmark module: the recommendation
// ranking on synthetic result sets, the deterministic weight builders, the
// GEMV dispatch plan mirror, and a small smoke run of both the CPU and the
// Vulkan bench paths end to end.

// quant_bench_test_row builds one synthetic result row for the ranking tests.
// `tflops` of 0 means the format has no GEMM measurement (F32 on the GPU).
quant_bench_test_row :: proc(
	device: Quant_Bench_Device,
	shape: Quant_Bench_Shape_Kind,
	format: Quant_Bench_Format,
	mwps: f64,
	tflops: f64,
) -> Quant_Bench_Row {
	row := Quant_Bench_Row{
		device    = device,
		shape     = shape,
		format    = format,
		rows      = 4096,
		cols      = 2048,
		bpw       = quant_bench_format_bpw(format),
		gemv_us   = 1000,
		gemv_gb_s = 100,
		gemv_mwps = mwps,
	}
	if tflops > 0 {
		row.gemm_m = 128
		row.gemm_ms = 1
		row.gemm_flops = tflops*1e12
	}
	return row
}

// quant_bench_test_rows fills both shapes with the same synthetic rates, the
// Quant_Bench_Test_Rate is one synthetic per-format rate for the ranking tests.
Quant_Bench_Test_Rate :: struct {
	format: Quant_Bench_Format,
	mwps:   f64,
	tflops: f64,
}

// shape a Polaris10-class GPU shows: Q5_K and Q6_K decode visibly slower per
// weight than the 4-bit formats, BF16 and F32 are bandwidth-crippled.
@(private)
quant_bench_test_polaris_rows :: proc() -> []Quant_Bench_Row {
	rates := [7]Quant_Bench_Test_Rate{
		{format = .Q4_K, mwps = 182000, tflops = 3.0},
		{format = .Q5_K, mwps = 148000, tflops = 2.2},
		{format = .Q6_K, mwps = 128000, tflops = 2.0},
		{format = .IQ4_XS, mwps = 190000, tflops = 3.1},
		{format = .Q8_0, mwps = 96000, tflops = 2.4},
		{format = .BF16, mwps = 51000, tflops = 2.8},
		{format = .F32, mwps = 25000, tflops = 0},
	}
	rows := make([]Quant_Bench_Row, len(rates)*QUANT_BENCH_SHAPE_COUNT)
	for rate, format_index in rates {
		for shape_index in 0 ..< QUANT_BENCH_SHAPE_COUNT {
			rows[format_index*QUANT_BENCH_SHAPE_COUNT + shape_index] = quant_bench_test_row(
				.Gpu,
				shape_index == 0 ? .Dense : .Expert,
				rate.format,
				rate.mwps,
				rate.tflops,
			)
		}
	}
	return rows
}

@(test)
quant_bench_recommend_polaris_like :: proc(t: ^testing.T) {
	rows := quant_bench_test_polaris_rows()
	defer delete(rows)

	rec := quant_bench_recommend(rows)
	testing.expect_value(t, rec.dense, .IQ4_XS)
	testing.expect_value(t, rec.moe, .IQ4_XS)
	testing.expect_value(t, rec.norms, .Q8_0)
	testing.expect_value(t, rec.lm_head, .Q6_K)

	// Every format a smaller one beats by more than 15% per weight is flagged;
	// the 4-bit formats themselves never are.
	testing.expect_value(t, rec.flag_count, 5)
	testing.expect(t, quant_bench_rec_flagged(rec, .Q5_K), "Q5_K must be flagged on Polaris-like rates")
	testing.expect(t, quant_bench_rec_flagged(rec, .Q6_K), "Q6_K must be flagged on Polaris-like rates")
	testing.expect(t, quant_bench_rec_flagged(rec, .Q8_0), "Q8_0 must be flagged on Polaris-like rates")
	testing.expect(t, quant_bench_rec_flagged(rec, .BF16), "BF16 must be flagged on Polaris-like rates")
	testing.expect(t, quant_bench_rec_flagged(rec, .F32), "F32 must be flagged on Polaris-like rates")
	testing.expect(t, !quant_bench_rec_flagged(rec, .Q4_K), "Q4_K must not be flagged")
	testing.expect(t, !quant_bench_rec_flagged(rec, .IQ4_XS), "IQ4_XS must not be flagged")

	// The flagged Q5_K entry points at the strongest smaller rival.
	for i in 0 ..< rec.flag_count {
		if rec.flags[i].format == .Q5_K {
			testing.expect_value(t, rec.flags[i].better, .IQ4_XS)
			testing.expect(t, rec.flags[i].ratio < 0.85, "Q5_K must sit below the 15% margin")
		}
	}
}

@(test)
quant_bench_recommend_generic_results :: proc(t: ^testing.T) {
	// A balanced device: per-weight decode rates rise with bit width, so no
	// format is materially slower than a smaller one. Dense rows only, on the
	// CPU, so the MoE pick falls back to the dense GEMV ranking.
	rates := [7]Quant_Bench_Test_Rate{
		{format = .Q4_K, mwps = 98000, tflops = 0.125},
		{format = .Q5_K, mwps = 95000, tflops = 0.115},
		{format = .Q6_K, mwps = 92000, tflops = 0.11},
		{format = .IQ4_XS, mwps = 100000, tflops = 0.12},
		{format = .Q8_0, mwps = 90000, tflops = 0.15},
		{format = .BF16, mwps = 88000, tflops = 0.12},
		{format = .F32, mwps = 85000, tflops = 0.08},
	}
	rows := make([]Quant_Bench_Row, len(rates))
	for rate, i in rates {
		rows[i] = quant_bench_test_row(.Cpu, .Dense, rate.format, rate.mwps, rate.tflops)
	}
	defer delete(rows)

	rec := quant_bench_recommend(rows)
	testing.expect_value(t, rec.dense, .Q8_0)
	testing.expect_value(t, rec.moe, .IQ4_XS)
	testing.expect_value(t, rec.norms, .Q8_0)
	testing.expect_value(t, rec.lm_head, .Q6_K)
	testing.expect_value(t, rec.flag_count, 0)
	testing.expect_value(t, rec.note_count, 0)
}

@(test)
quant_bench_recommend_empty_results :: proc(t: ^testing.T) {
	rec := quant_bench_recommend(nil)
	testing.expect_value(t, rec.note_count, 1)
	testing.expect_value(t, rec.flag_count, 0)
}

@(test)
quant_bench_weights_fill_deterministic :: proc(t: ^testing.T) {
	for format in quant_bench_formats {
		dtype := quant_bench_format_dtype(format)
		expected := tensor.dtype_byte_size(dtype, 512)*4
		a := quant_bench_fill_weights(dtype, 4, 512)
		defer delete(a)
		b := quant_bench_fill_weights(dtype, 4, 512)
		defer delete(b)

		testing.expectf(t, len(a) == expected, "%s payload is %d bytes, want %d", quant_bench_format_name(format), len(a), expected)
		testing.expectf(
			t,
			slice.equal(a, b),
			"%s weight build must be deterministic",
			quant_bench_format_name(format),
		)
	}
}

@(test)
quant_bench_gemv_plan_lanes :: proc(t: ^testing.T) {
	// 2048 columns of Q4_K give 64 units per row, so a full wave shares one row.
	groups, lanes_log2 := quant_bench_gemv_dispatch_plan(4096, 2048, .Q4_K)
	testing.expect_value(t, lanes_log2, u32(6))
	testing.expect_value(t, groups, u32(1024))

	// BF16 counts units of eight elements and packs 64 lanes per row the same.
	groups_bf16, lanes_bf16 := quant_bench_gemv_dispatch_plan(4096, 2048, .BF16)
	testing.expect_value(t, lanes_bf16, u32(6))
	testing.expect_value(t, groups_bf16, u32(1024))

	// The F32 GEMV shader assigns four rows per workgroup itself.
	groups_f32, lanes_f32 := quant_bench_gemv_dispatch_plan(4096, 2048, .F32)
	testing.expect_value(t, lanes_f32, u32(0))
	testing.expect_value(t, groups_f32, u32(1024))

	groups_router, lanes_router := quant_bench_gemv_dispatch_plan(256, 2048, .F32)
	testing.expect_value(t, lanes_router, u32(0))
	testing.expect_value(t, groups_router, u32(256))
}

@(test)
quant_bench_format_table :: proc(t: ^testing.T) {
	testing.expectf(t, math.abs(quant_bench_format_bpw(.Q4_K) - 4.5) < 1e-9, "Q4_K bpw")
	testing.expectf(t, math.abs(quant_bench_format_bpw(.Q5_K) - 5.5) < 1e-9, "Q5_K bpw")
	testing.expectf(t, math.abs(quant_bench_format_bpw(.Q6_K) - 6.5625) < 1e-9, "Q6_K bpw")
	testing.expectf(t, math.abs(quant_bench_format_bpw(.IQ4_XS) - 4.25) < 1e-9, "IQ4_XS bpw")
	testing.expectf(t, math.abs(quant_bench_format_bpw(.Q8_0) - 8.5) < 1e-9, "Q8_0 bpw")
	testing.expectf(t, math.abs(quant_bench_format_bpw(.BF16) - 16.0) < 1e-9, "BF16 bpw")
	testing.expectf(t, math.abs(quant_bench_format_bpw(.F32) - 32.0) < 1e-9, "F32 bpw")

	for format in quant_bench_formats {
		_, supported := quant_bench_format_gemm_shader(format)
		testing.expectf(t, supported == (format != .F32), "%s GEMM support", quant_bench_format_name(format))
	}
}

// Small end-to-end smoke run: both the CPU and the Vulkan bench paths on a
// tiny 256x256 matrix, one iteration each, every buffer freed again. The GPU
// half skips gracefully when no Wave64 device or compiled shader is available.
@(test)
quant_bench_smoke_cpu_and_vk :: proc(t: ^testing.T) {
	cfg := Quant_Bench_Config{
		threads     = 2,
		iters       = 1,
		dense_rows  = 256,
		cols        = 256,
		expert_rows = 64,
	}

	cpu_rows := make([]Quant_Bench_Row, len(quant_bench_formats)*QUANT_BENCH_SHAPE_COUNT)
	defer delete(cpu_rows)
	testing.expect(t, quant_bench_cpu_run(cfg, cpu_rows), "the CPU bench path must run")
	testing.expect(t, quant_bench_rows_measured(cpu_rows), "the CPU bench path must measure")
	for &row in cpu_rows {
		label := fmt.tprintf("%s %v GEMV", quant_bench_format_name(row.format), row.shape)
		testing.expectf(t, row.gemv_us > 0, "%s did not run", label)
		testing.expectf(t, row.gemv_gb_s > 0, "%s has no bandwidth", label)
		testing.expectf(t, row.gemv_mwps > 0, "%s has no decode rate", label)
		if row.format != .F32 {
			testing.expectf(t, row.gemm_ms > 0, "%s GEMM did not run", label)
			testing.expectf(t, row.gemm_flops > 0, "%s GEMM has no rate", label)
		} else {
			// The host kernels take F32 directly, so the CPU path measures it too.
			testing.expect_value(t, row.gemm_m, QUANT_BENCH_GEMM_TOKENS_CPU)
		}
	}

	cpu_rec := quant_bench_recommend(cpu_rows)
	testing.expect_value(t, cpu_rec.note_count, 0)

	gpu_rows := make([]Quant_Bench_Row, len(quant_bench_formats)*QUANT_BENCH_SHAPE_COUNT)
	defer delete(gpu_rows)
	info: Quant_Bench_Gpu_Info
	if quant_bench_gpu_run(cfg, gpu_rows, &info) {
		testing.expect(t, quant_bench_rows_measured(gpu_rows), "the Vulkan bench path must measure")
		for &row in gpu_rows {
			label := fmt.tprintf("%s %v GEMV", quant_bench_format_name(row.format), row.shape)
			testing.expectf(t, row.gemv_us > 0, "%s did not run on the GPU", label)
			testing.expectf(t, row.gemv_gb_s > 0, "%s has no GPU bandwidth", label)
			if row.format != .F32 {
				testing.expectf(t, row.gemm_ms > 0, "%s GEMM did not run on the GPU", label)
			} else {
				testing.expect_value(t, row.gemm_m, 0)
			}
		}
		gpu_rec := quant_bench_recommend(gpu_rows)
		testing.expect_value(t, gpu_rec.note_count, 0)
	} else {
		fmt.printfln("skipping quant-bench Vulkan smoke: no Wave64 device or shaders")
	}
}
