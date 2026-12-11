package model

import "core:fmt"
import "core:testing"
import modeldir "../modeldir"
import "vendor:vulkan"
import "../vk"

// LFM3_VK_HW_STRESS opts into test_lfm3_vk_hw_load_step_stress. It keeps the
// GPU at full load for about 40 s, so the default gates leave it off; run it with
// `-define:LFM3_VK_HW_STRESS=true` when `test_lfm3_vk_decode_determinism` flakes,
// to tell a device fault from an engine regression.
LFM3_VK_HW_STRESS :: #config(LFM3_VK_HW_STRESS, false)

// LFM3_VK_HW_STRESS_REPS is how many times each submission repeats the pattern
// over every layer; LFM3_VK_HW_STRESS_ROUNDS is how many submissions are queued.
LFM3_VK_HW_STRESS_REPS :: 6
LFM3_VK_HW_STRESS_ROUNDS :: 1500

// test_lfm3_vk_hw_load_step_stress replays the decode trunk's load profile on
// constant inputs: a saturating split-K GEMV, a one-workgroup RMSNorm that leaves
// the GPU nearly idle, then the fused gate/up/SwiGLU kernel of every layer.
//
// Nothing a dispatch reads changes between repetitions (`h2` and the weights are
// written once, and no kernel here feeds another one that is checked), the
// kernels use no atomics and write disjoint rows, and submissions are
// double-buffered so the GPU never idles between them. Every gate_up output
// must therefore be bitwise identical to the first round's. A mismatch here
// cannot come from engine state; it is the device returning a different result
// for the same work.
//
// On the RX 580 that showed the decode-determinism flake, this test fails the
// same way the decode test does: one workgroup's rows come out wrong (from a few
// ulp to ~1e17), almost always in the first heavy dispatches after a queue
// submission starts, about 25-45 times per 216000 calls, on the graphics queue
// and on the async compute queue alike. The same kernels run back to back with
// no idle dip are clean over 288000 calls.
@(test)
test_lfm3_vk_hw_load_step_stress :: proc(t: ^testing.T) {
	when !LFM3_VK_HW_STRESS {
		return
	}
	lfm3_vk_q4_k_s_path := modeldir.resolve(LFM3_VK_Q4_K_S_REL)
	if lfm3_vk_q4_k_s_path == "" {
		return
	}
	ex: LFM3_Vk_Executor
	if !vk_test_executor_init(t, &ex, lfm3_vk_q4_k_s_path, 256, LFM3_VK_GEMM_TILE, false) {
		return
	}
	defer lfm3_vk_destroy(&ex)

	// One prefill and one decode step leave realistic activations in `h2` and
	// `buf`; nothing below writes `h2` again.
	prompt := LFM3_VK_PROMPT_C2[:]
	if err := lfm3_vk_reset(&ex); err != .None {
		testing.expectf(t, false, "reset: %s", lfm3_vk_error_string(err))
		return
	}
	if _, err := lfm3_vk_forward_batch(&ex, prompt, 0, true); err != .None {
		testing.expectf(t, false, "prefill: %s", lfm3_vk_error_string(err))
		return
	}
	token := [1]u32{prompt[0]}
	if _, err := lfm3_vk_forward_batch(&ex, token[:], len(prompt), true); err != .None {
		testing.expectf(t, false, "decode: %s", lfm3_vk_error_string(err))
		return
	}
	// The stress records its own submissions into both slots.
	ex.recorded_slot = -1
	for layer in ex.layers {
		if !layer.has_fused_gate_up {
			return
		}
	}

	layers := ex.cfg.block_count
	ff := ex.cfg.feed_forward_length
	row_bytes := u64(ff) * u64(size_of(f32))
	slot_bytes := u64(LFM3_VK_HW_STRESS_REPS * layers) * row_bytes
	out, out_err := vk.create_buffer(&ex.ctx, 2 * slot_bytes, .Readback)
	if !testing.expectf(t, out_err == .None, "readback buffer: %v", out_err) {
		return
	}
	defer vk.destroy_buffer(&ex.ctx, &out)

	reference := make([]u32, layers * ff)
	defer delete(reference)

	bad_outputs, bad_at_start, calls := 0, 0, 0
	if !lfm3_vk_hw_stress_submit(&ex, 0, &out, 0, row_bytes) {
		testing.expect(t, false, "first stress submission failed")
		return
	}
	for round in 0 ..< LFM3_VK_HW_STRESS_ROUNDS {
		slot := round % 2
		if round + 1 < LFM3_VK_HW_STRESS_ROUNDS {
			next := 1 - slot
			if !lfm3_vk_hw_stress_submit(&ex, next, &out, u64(next) * slot_bytes, row_bytes) {
				testing.expectf(t, false, "stress submission %d failed", round + 1)
				_ = lfm3_vk_wait(&ex, slot)
				return
			}
		}
		if err := lfm3_vk_wait(&ex, slot); err != .None {
			testing.expectf(t, false, "round %d wait: %s", round, lfm3_vk_error_string(err))
			return
		}
		words := (cast([^]u32)(uintptr(out.mapped) + uintptr(u64(slot) * slot_bytes)))[:LFM3_VK_HW_STRESS_REPS * layers * ff]
		if round == 0 {
			copy(reference, words[:layers * ff])
		}
		for rep in 0 ..< LFM3_VK_HW_STRESS_REPS {
			for layer in 0 ..< layers {
				got := words[(rep * layers + layer) * ff:][:ff]
				want := reference[layer * ff:][:ff]
				calls += 1
				first := -1
				for word, index in got {
					if word != want[index] {
						first = index
						break
					}
				}
				if first < 0 {
					continue
				}
				if bad_outputs < 8 {
					fmt.printfln(
						"round %d rep %d layer %d row %d: %v, want %v",
						round,
						rep,
						layer,
						first,
						transmute(f32)got[first],
						transmute(f32)want[first],
					)
				}
				bad_outputs += 1
				if rep == 0 && layer == 0 {
					bad_at_start += 1
				}
			}
		}
	}
	fmt.printfln(
		"%d gate_up calls on constant inputs: %d differ (%d in the first layer of a submission)",
		calls,
		bad_outputs,
		bad_at_start,
	)
	testing.expectf(
		t,
		bad_outputs == 0,
		"the device returned %d different results for identical work: a hardware or driver fault, not engine state",
		bad_outputs,
	)
}

// lfm3_vk_hw_stress_submit records one stress submission into `slot` and queues
// it without waiting. Each gate_up output is copied into `out` at `base`.
@(private)
lfm3_vk_hw_stress_submit :: proc(ex: ^LFM3_Vk_Executor, slot: int, out: ^vk.Buffer, base, row_bytes: u64) -> bool {
	command, begin_err := lfm3_vk_cmd_begin(ex, slot)
	if begin_err != .None {
		return false
	}
	layers := ex.cfg.block_count
	for rep in 0 ..< LFM3_VK_HW_STRESS_REPS {
		for layer_index in 0 ..< layers {
			layer := &ex.layers[layer_index]
			// Saturating GEMV: reads `buf`, writes `m2`, which nothing checks.
			lfm3_vk_dispatch_matmul(ex, &command, layer.ds_ffn_down_g, layer.ds_ffn_down_m, layer.ffn_down, 1, layer.ds_ffn_down_s)
			vk.cmd_barrier_compute(&command)
			// One workgroup: the GPU drops to nearly idle. Writes `h` only.
			lfm3_vk_dispatch_norm(ex, &command, ex.layers[0].ds_norm, 1)
			vk.cmd_barrier_compute(&command)
			// Full-width fused kernel straight after the dip: `h2` -> `buf`.
			lfm3_vk_dispatch_gate_up(ex, &command, layer)

			to_copy := vulkan.MemoryBarrier {
				sType         = .MEMORY_BARRIER,
				srcAccessMask = {.SHADER_WRITE},
				dstAccessMask = {.TRANSFER_READ},
			}
			vulkan.CmdPipelineBarrier(command.buffer, {.COMPUTE_SHADER}, {.TRANSFER}, {}, 1, &to_copy, 0, nil, 0, nil)
			region := vulkan.BufferCopy {
				srcOffset = vulkan.DeviceSize(ex.acts.buf.offset),
				dstOffset = vulkan.DeviceSize(base + u64(rep * layers + layer_index) * row_bytes),
				size      = vulkan.DeviceSize(row_bytes),
			}
			vulkan.CmdCopyBuffer(command.buffer, ex.act_buffer.handle, out.handle, 1, &region)
			// The next GEMV reads `buf` and the next gate_up overwrites it.
			after_copy := vulkan.MemoryBarrier {
				sType         = .MEMORY_BARRIER,
				srcAccessMask = {.TRANSFER_READ},
				dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
			}
			vulkan.CmdPipelineBarrier(command.buffer, {.TRANSFER}, {.COMPUTE_SHADER}, {}, 1, &after_copy, 0, nil, 0, nil)
		}
	}
	vk.cmd_barrier_host_read(&command)
	return lfm3_vk_submit_async(ex, slot) == .None
}
