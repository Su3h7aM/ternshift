package vk

import "core:fmt"
import "core:testing"

// IQ-format M1 GEMV bandwidth, same harness as gemv_bench_test.
// Weights are pseudo-random bytes: timing only needs the right byte count.

iq_bench_fill :: proc(weights: []u8, seed: u32) {
	state := seed | 1
	for &b in weights {
		state = state*1664525 + 1013904223
		b = u8(state >> 24)
	}
}

@(test)
gemv_iq_bandwidth :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if err := vk_init(&ctx); err != .None {
		fmt.printfln("skipping IQ GEMV bench: %s", vk_error_string(err))
		return
	}
	defer vk_destroy(&ctx)
	fmt.printfln("IQ GEMV bench device: %s, subgroup size %d", device_name(&ctx), ctx.caps.subgroup_size)

	specs := []struct {
		label: string,
		shader: string,
		block_bytes: int,
	}{
		{"IQ3_XXS", "gemv_iq3_xxs.spv", 98},
		{"IQ3_S", "gemv_iq3_s.spv", 110},
		{"IQ2_XXS", "gemv_iq2_xxs.spv", 66},
		{"IQ2_XS", "gemv_iq2_xs.spv", 74},
		{"IQ2_S", "gemv_iq2_s.spv", 82},
		{"IQ4_XS", "gemv_iq4_xs.spv", 136},
		{"Q4_K", "gemv_q4_k.spv", 144},
		{"Q6_K", "gemv_q6_k.spv", 210},
	}
	n, k := 4096, 2048
	for spec in specs {
		pipeline, set := create_gemv_pipeline(t, &ctx, spec.shader)
		if pipeline.pipeline == 0 {
			continue
		}
		weights := make([]u8, n*k/256*spec.block_bytes)
		defer delete(weights)
		iq_bench_fill(weights, 12345)
		x := make_gemv_activations(k, 3)
		defer delete(x)
		benchmark_gemv(t, &ctx, &pipeline, set, weights, x, n, k, 32, spec.label)
		destroy_compute_pipeline(&ctx, &pipeline)
	}
}
