package vk

import "core:fmt"
import "core:testing"

@(test)
gemv_iq_m_bandwidth :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping IQ GEMV-M bench: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)

	Spec :: struct {
		label: string,
		m1:    string,
		m5:    string,
		bytes: int,
	}
	specs := []Spec{
		{"IQ3_XXS", "gemv_iq3_xxs.spv", "gemv_iq3_xxs_m5.spv", 98},
		{"IQ3_S", "gemv_iq3_s.spv", "gemv_iq3_s_m5.spv", 110},
		{"IQ2_XXS", "gemv_iq2_xxs.spv", "gemv_iq2_xxs_m5.spv", 66},
		{"IQ2_XS", "gemv_iq2_xs.spv", "gemv_iq2_xs_m5.spv", 74},
		{"IQ2_S", "gemv_iq2_s.spv", "gemv_iq2_s_m5.spv", 82},
		{"IQ1_S", "gemv_iq1_s.spv", "gemv_iq1_s_m5.spv", 50},
		{"IQ1_M", "gemv_iq1_m.spv", "gemv_iq1_m_m5.spv", 56},
	}
	n, k := 512, 2048
	TOKENS :: 5
	ROUNDS :: 200
	lanes_log2: u32 = 6
	groups := u32((n + 3) / 4)

	for spec in specs {
		weights := make([]u8, n*k/256*spec.bytes)
		defer delete(weights)
		iq_bench_fill(weights, 777)
		x := make([]f32, TOKENS*k)
		defer delete(x)
		qwen4_fill_activations(x)

		timed := proc(t: ^testing.T, ctx: ^Compute_Context, shader_name: string, multi: bool, weights: []u8, x: []f32, n, k: int, groups: u32, lanes_log2: u32) -> f64 {
			Params :: struct #packed {
				n, k, output_offset, lanes_per_row_log2, m, x_offset: u32,
			}
			pipeline, ok := qwen4_pipeline_create(t, ctx, shader_name, 3, size_of(Params))
			if !ok {
				return 0
			}
			defer qwen4_pipeline_destroy(ctx, &pipeline)
			wbuf, wok := qwen4_upload_raw(t, ctx, weights, GEMV_WEIGHT_TAIL_BYTES)
			if !wok {
				return 0
			}
			defer destroy_buffer(ctx, &wbuf)
			xbuf, xok := qwen4_upload_f32(t, ctx, x)
			if !xok {
				return 0
			}
			defer destroy_buffer(ctx, &xbuf)
			y := make([]f32, TOKENS*n)
			defer delete(y)
			ybuf, yok := qwen4_upload_f32(t, ctx, y)
			if !yok {
				return 0
			}
			defer destroy_buffer(ctx, &ybuf)
			queries, qok := create_timestamp_queries(ctx, 2)
			if qok != .None {
				return 0
			}
			defer destroy_timestamp_queries(ctx, &queries)

			emit := proc(cmd: ^Command, pipeline: ^Qwen4_Test_Pipeline, multi: bool, n, k: int, groups: u32, lanes_log2: u32) {
				Params :: struct #packed {
					n, k, output_offset, lanes_per_row_log2, m, x_offset: u32,
				}
				if multi {
					p := Params{u32(n), u32(k), 0, lanes_log2, TOKENS, 0}
					cmd_push_constants(cmd, &pipeline.pipeline, &p, size_of(p))
					cmd_dispatch(cmd, groups)
				} else {
					for tok in 0 ..< TOKENS {
						p := Params{u32(n), u32(k), u32(tok*n), lanes_log2, 1, u32(tok*k/4)}
						cmd_push_constants(cmd, &pipeline.pipeline, &p, size_of(p))
						cmd_dispatch(cmd, groups)
					}
				}
			}
			// Warmup submission (also raises DPM clocks).
			{
				cmd, _ := cmd_begin(ctx)
				cmd_bind_pipeline(&cmd, &pipeline.pipeline)
				if cmd_bind_buffers(&cmd, pipeline.set, {&wbuf, &xbuf, &ybuf}) != .None {
					cmd_cancel(&cmd)
					return 0
				}
				for _ in 0 ..< 50 {
					emit(&cmd, &pipeline, multi, n, k, groups, lanes_log2)
				}
				if cmd_end_and_submit(&cmd) != .None {
					return 0
				}
			}
			best: u64
			for _ in 0 ..< 3 {
				cmd, _ := cmd_begin(ctx)
				cmd_bind_pipeline(&cmd, &pipeline.pipeline)
				if cmd_bind_buffers(&cmd, pipeline.set, {&wbuf, &xbuf, &ybuf}) != .None {
					cmd_cancel(&cmd)
					return 0
				}
				cmd_reset_timestamps(&cmd, &queries)
				cmd_write_timestamp(&cmd, &queries, 0)
				for _ in 0 ..< ROUNDS {
					emit(&cmd, &pipeline, multi, n, k, groups, lanes_log2)
				}
				cmd_write_timestamp(&cmd, &queries, 1)
				if cmd_end_and_submit(&cmd) != .None {
					return 0
				}
				ns, nerr := elapsed_ns(ctx, queries, 0, 1)
				if nerr != .None {
					return 0
				}
				if best == 0 || ns < best {
					best = ns
				}
			}
			return f64(best) / f64(ROUNDS) / 1e6
		}

		m1_ms := timed(t, &ctx, spec.m1, false, weights, x, n, k, groups, lanes_log2)
		m5_ms := timed(t, &ctx, spec.m5, true, weights, x, n, k, groups, lanes_log2)
		if m1_ms > 0 && m5_ms > 0 {
			b := f64(len(weights))
			fmt.printfln("%s gate %dx%d x%dtok: M1x5 %.4f ms/round (%.1f GB/s), M5 %.4f ms/round (%.1f GB/s), speedup %.2fx",
				spec.label, n, k, TOKENS, m1_ms, b*TOKENS/(m1_ms*1e6), m5_ms, b/(m5_ms*1e6), m1_ms/m5_ms)
		}
	}
}
