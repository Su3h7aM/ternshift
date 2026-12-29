package vk

import "core:fmt"
import "core:math"
import "core:testing"
import "../cpu"
import "../quant"
import "../tensor"

// The two fused HC pre-mix passes give the mix, the injected residual and the
// inject logits of the scalar definition, for each stored format and M = 1..4.
@(test)
qwen4_hc_premix_passes_match_scalar :: proc(t: ^testing.T) {
	ctx: Compute_Context
	if vk_init(&ctx) != .None {
		return
	}
	defer vk_destroy(&ctx)

	streams :: 4
	width :: 256
	hidden :: streams*width
	low_rank :: 128
	rows :: low_rank+streams
	max_tokens :: 4
	eps :: f32(1e-5)
	Down_Params :: struct #packed { inject, width, low_rank, rows, lanes_log2: u32 }
	Up_Params :: struct #packed { inject, width, low_rank, lanes_log2, logits: u32, eps: f32 }

	residual: [max_tokens*hidden]f32
	norm, norm_scaled: [hidden]f32
	input: [max_tokens*width]f32
	projection_m1: [rows]f32
	inject_m: [max_tokens*streams]f32
	qwen4_fill_random(residual[:], 11)
	qwen4_fill_random(norm[:], 12)
	qwen4_fill_random(norm_scaled[:], 13, 0.1)
	qwen4_fill_random(input[:], 14)
	qwen4_fill_random(projection_m1[:], 15)
	for s in 0..<streams {
		inject_m[s] = projection_m1[low_rank+s]
	}
	qwen4_fill_random(inject_m[streams:], 16)
	sigmoid :: proc(x: f64) -> f64 { return 1/(1+math.exp(-x)) }

	for dtype in ([3]tensor.DType{.F32, .BF16, .Q8_0}) {
		name := dtype == .F32 ? "f32" : dtype == .BF16 ? "bf16" : "q8_0"
		// Down and up weights: the same storage, decoded for the reference.
		weights: [2]Buffer
		decoded: [2][]f32
		defer for i in 0..<2 {
			destroy_buffer(&ctx, &weights[i])
			delete(decoded[i])
		}
		for shape, i in ([2][2]int{{rows, hidden}, {hidden, low_rank}}) {
			raw := make([]u8, tensor.dtype_byte_size(dtype, shape[0]*shape[1]))
			defer delete(raw)
			matrix_test_weights(dtype, raw)
			decoded[i] = make([]f32, shape[0]*shape[1])
			for row in 0..<shape[0] {
				cpu.embed_row(raw, dtype, row, shape[1], decoded[i][row*shape[1]:][:shape[1]])
			}
			upload := raw
			if dtype == .Q8_0 {
				upload, _ = quant.repack_q8_0_for_gpu(raw)
			}
			defer if dtype == .Q8_0 { delete(upload) }
			ok: bool
			weights[i], ok = qwen4_upload_raw(t, &ctx, upload, GEMV_WEIGHT_TAIL_BYTES)
			if !ok { return }
		}

		want_residual: [max_tokens*hidden]f32
		want_mixed: [max_tokens*width]f32
		want_logits: [max_tokens*streams]f32
		for tok in 0..<max_tokens {
			normed: [hidden]f64
			want_proj: [rows]f64
			for s in 0..<streams {
				injection := 2*sigmoid(f64(inject_m[tok*streams+s]))
				squares: f64
				for i in 0..<width {
					idx := tok*hidden+s*width+i
					value := f64(residual[idx]) + f64(input[tok*width+i])*injection
					want_residual[idx] = f32(value)
					squares += value*value
				}
				inv := 1/math.sqrt(squares/width + f64(eps))
				for i in 0..<width {
					normed[s*width+i] = f64(want_residual[tok*hidden+s*width+i])*inv
				}
			}
			for row in 0..<rows {
				for value, i in normed {
					want_proj[row] += f64(decoded[0][row*hidden+i])*value*f64(norm_scaled[i])
				}
				if row < low_rank {
					want_proj[row] *= sigmoid(want_proj[row])
				}
			}
			for channel in 0..<width {
				sum: f64
				for s in 0..<streams {
					gate: f64
					index := s*width+channel
					for i in 0..<low_rank {
						gate += f64(decoded[1][index*low_rank+i])*want_proj[i]
					}
					sum += normed[index]*f64(norm[index])*sigmoid(gate)
				}
				want_mixed[tok*width+channel] = f32(sum/streams)
			}
			for s in 0..<streams {
				want_logits[tok*streams+s] = f32(want_proj[low_rank+s])
			}
		}

		for m in 1..=max_tokens {
			m_suffix := m == 1 ? "" : fmt.tprintf("_m%d", m)
			for suffix in ([2]string{"", "_portable"}) {
				buffers: [6]Buffer // residual, norm, norm_scaled, input, projection, partials
				defer for &buffer in buffers { destroy_buffer(&ctx, &buffer) }
				zero: [max_tokens*hidden]f32
				proj_in := m == 1 ? projection_m1[:] : inject_m[:m*streams]
				ok := true
				for values, i in ([6][]f32{residual[:m*hidden], norm[:], norm_scaled[:], input[:m*width], proj_in, zero[:m*hidden]}) {
					buffers[i], ok = qwen4_upload_f32(t, &ctx, values)
					if !ok { return }
				}
				mixed, mixed_ok := qwen4_upload_f32(t, &ctx, zero[:m*width])
				if !mixed_ok { return }
				defer destroy_buffer(&ctx, &mixed)

				// Fewer lanes than 64 for each row group, except for F32.
				down := Down_Params{1, width, low_rank, rows, 3}
				up := Up_Params{1, width, low_rank, 2, 1, eps}
				down_pipe, down_ok := qwen4_pipeline_create(t, &ctx, fmt.tprintf("hc_premix_down_%s%s%s.spv", name, m_suffix, suffix), 6, size_of(down))
				if !down_ok { return }
				defer qwen4_pipeline_destroy(&ctx, &down_pipe)
				up_pipe, up_ok := qwen4_pipeline_create(t, &ctx, fmt.tprintf("hc_premix_up_%s%s%s.spv", name, m_suffix, suffix), 7, size_of(up))
				if !up_ok { return }
				defer qwen4_pipeline_destroy(&ctx, &up_pipe)
				down_groups := u32(dtype == .F32 ? (rows+15)/16 : (rows+127)/128)
				up_groups := u32(dtype == .F32 ? width : width/16)
				if !qwen4_dispatch_single(t, &ctx, &down_pipe,
					{&buffers[0], &buffers[2], &buffers[5], &weights[0], &buffers[4], &buffers[3]},
					&down, size_of(down), streams, down_groups) { return }
				if !qwen4_dispatch_single(t, &ctx, &up_pipe,
					{&buffers[0], &buffers[1], &buffers[5], &weights[1], &buffers[4], &mixed, &buffers[3]},
					&up, size_of(up), up_groups) { return }

				logit_skip := m == 1 ? low_rank : 0
				for check in ([3]struct { buffer: ^Buffer, label: string, skip: int, want: []f32 }{
					{&buffers[0], "residual", 0, want_residual[:m*hidden]},
					{&buffers[4], "logits", logit_skip, want_logits[:m*streams]},
					{&mixed, "mix", 0, want_mixed[:m*width]},
				}) {
					got, got_ok := qwen4_download_f32(t, &ctx, check.buffer, check.skip+len(check.want))
					if !got_ok { return }
					defer delete(got)
					for want, i in check.want {
						if !(math.abs(got[check.skip+i]-want) <= 2e-5*max(1, math.abs(want))) {
							testing.expectf(t, false, "%s%s%s %s[%d] = %v, expected %v", name, m_suffix, suffix, check.label, i, got[check.skip+i], want)
							break
						}
					}
				}
			}
		}
	}
}
