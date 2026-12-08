package model

import "base:intrinsics"
import "core:math"
import "core:simd"
import cpu "../cpu"
import tensor "../tensor"

// Zero-stall CPU MoE router for Qwen4: gate projection, softmax, top-k and
// renormalization on the host, without a Vulkan submission or fence wait.
//
// The router weight of one layer is only `n_experts * dim` F32 values
// (256 x 2048 = 2 MiB for the observed model), so the projection is a small
// GEMM: `logits[t, e] = dot(gate_w[e], x[t])`. Running it on the CPU lets the
// routed-expert selection overlap the GPU shared-expert and trunk work instead
// of stalling every layer on a synchronous GPU round trip.
//
// `qwen4_router_cpu_route_batch` computes those logits with a fused 4-row,
// 8-wide AVX2+FMA dot kernel spread over `pool`, then applies exactly the
// softmax, stable top-k selection and denominator-floored renormalization of
// `cpu.qwen4_moe_route` (and `shaders/qwen4_moe_route.comp`): probabilities
// are the max-subtracted softmax of all logits, slots are filled by repeated
// argmax scans where the lowest expert index wins a tie, and the selected
// probabilities are divided by `max(sum, cpu.QWEN4_MOE_RENORM_FLOOR)`.
//
// Layouts are token-major throughout: `gate_w[e*dim + d]`, `x_batch[t*dim + d]`,
// `logits_scratch[t*n_experts + e]`, `out_ids[t*top_k + s]`. The call allocates
// nothing; every buffer is caller-owned. `logits_scratch` is overwritten in
// place: on return it holds the per-token probabilities with the selected
// experts already marked consumed (-1), mirroring the probability scratch of
// `cpu.qwen4_moe_route`. Each output element is computed by exactly one dot
// product whose summation order is fixed by the kernel, never by the thread
// count, so results do not depend on the pool shape. A nil or single-threaded
// pool runs the same arithmetic inline on the calling thread.

@(private)
QWEN4_ROUTER_CPU_ROWS_PER_TILE :: 4

// Dispatching to the pool costs a futex wake-up of the helper threads, so the
// logits pass only fans out when the gate weight streamed per token is at
// least this large, mirroring the threshold of the quantized matmul kernels.
@(private)
QWEN4_ROUTER_CPU_MIN_PARALLEL_BYTES :: 1 << 18

// The softmax/top-k pass fans out over tokens once the batch holds at least
// this many expert probabilities; below it the calling thread's serial pass is
// cheaper than a second dispatch (the M=1 decode case takes exactly one).
@(private)
QWEN4_ROUTER_CPU_MIN_SOFTMAX_WORK :: 1 << 14

// The AVX2+FMA build of the dot kernels, mirroring the feature test in
// `../cpu`. Builds without those target features fold the same 8-wide
// accumulators with a separate multiply and add instead of `simd.fma`.
@(private)
QWEN4_ROUTER_CPU_AVX2 :: ODIN_ARCH == .amd64 &&
	intrinsics.has_target_feature("avx2") &&
	intrinsics.has_target_feature("fma")

@(private)
Qwen4_Router_Lanes :: #simd[8]f32

// qwen4_router_cpu_route_batch routes `token_count` token rows of `dim` values
// through the `n_experts` rows of `gate_w` (each `dim` values), writing the
// selected expert ids and renormalized weights token-major into `out_ids` and
// `out_weights`. It returns false, writing nothing the caller may rely on,
// when `top_k` is outside `1..=n_experts`, any dimension is non-positive, a
// product of dimensions overflows, or a slice is shorter than its layout
// requires. `token_count` of 0 is a successful no-op once the geometry is
// valid. Allocates nothing.
qwen4_router_cpu_route_batch :: proc(
	gate_w: []f32,
	x_batch: []f32,
	token_count: int,
	dim: int,
	n_experts: int,
	top_k: int,
	out_ids: []i32,
	out_weights: []f32,
	logits_scratch: []f32,
	pool: ^tensor.Thread_Pool,
) -> bool {
	if dim <= 0 || n_experts <= 0 || top_k <= 0 || top_k > n_experts || token_count < 0 {
		return false
	}
	if n_experts > int(max(i32)) {
		return false
	}
	if dim > max(int) / n_experts {
		return false
	}
	gate_elems := n_experts * dim
	if len(gate_w) < gate_elems {
		return false
	}
	if token_count == 0 {
		return true
	}
	if dim > max(int) / token_count || n_experts > max(int) / token_count || top_k > max(int) / token_count {
		return false
	}
	if len(x_batch) < token_count * dim || len(logits_scratch) < token_count * n_experts ||
		len(out_ids) < token_count * top_k || len(out_weights) < token_count * top_k {
		return false
	}

	tiles_per_token := (n_experts + QWEN4_ROUTER_CPU_ROWS_PER_TILE - 1) / QWEN4_ROUTER_CPU_ROWS_PER_TILE
	job := Qwen4_Router_Cpu_Logits_Job {
		gate_w          = gate_w,
		x_batch         = x_batch,
		logits          = logits_scratch,
		dim             = dim,
		n_experts       = n_experts,
		token_count     = token_count,
	}
	tiles := token_count * tiles_per_token
	streamed_bytes := gate_elems * size_of(f32)
	if token_count > 1 && streamed_bytes <= max(int) / token_count {
		streamed_bytes *= token_count
	} else if token_count > 1 {
		streamed_bytes = max(int)
	}
	if qwen4_router_cpu_pool_parallel(pool, tiles) && streamed_bytes >= QWEN4_ROUTER_CPU_MIN_PARALLEL_BYTES {
		tensor.parallel_for(pool, tiles, rawptr(&job), qwen4_router_cpu_logits_body)
	} else {
		qwen4_router_cpu_logits_body(0, tiles, 0, rawptr(&job))
	}

	select_job := Qwen4_Router_Cpu_Select_Job {
		logits      = logits_scratch,
		out_ids     = out_ids,
		out_weights = out_weights,
		n_experts   = n_experts,
		top_k       = top_k,
	}
	if qwen4_router_cpu_pool_parallel(pool, token_count) && token_count * n_experts >= QWEN4_ROUTER_CPU_MIN_SOFTMAX_WORK {
		tensor.parallel_for(pool, token_count, rawptr(&select_job), qwen4_router_cpu_select_body)
	} else {
		qwen4_router_cpu_select_body(0, token_count, 0, rawptr(&select_job))
	}
	return true
}

// qwen4_router_cpu_pool_parallel reports whether `pool` can take a dispatch of
// `tiles` items: it exists, runs more than one thread, and has at least one
// item per thread. `tensor.parallel_for` re-checks the pool state and falls
// back to running inline when a dispatch is already in flight.
@(private)
qwen4_router_cpu_pool_parallel :: proc(pool: ^tensor.Thread_Pool, tiles: int) -> bool {
	return pool != nil && pool.num_threads > 1 && tiles >= pool.num_threads
}

@(private)
Qwen4_Router_Cpu_Logits_Job :: struct {
	gate_w:          []f32,
	x_batch:         []f32,
	logits:          []f32,
	dim:             int,
	n_experts:   int,
	token_count: int,
}

// Computes logits for a contiguous range of `(row_tile, token)` items. The
// tile-major ordering keeps a thread's chunk inside a slice of four-row
// weight tiles while it sweeps the tokens, so the weight rows a chunk reads
// repeatedly stay in L2 across the sweep.
@(private)
qwen4_router_cpu_logits_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Qwen4_Router_Cpu_Logits_Job)(user_data)
	dim := job.dim
	for item in start..<end {
		tile := item / job.token_count
		token := item % job.token_count
		expert0 := tile * QWEN4_ROUTER_CPU_ROWS_PER_TILE
		count := min(QWEN4_ROUTER_CPU_ROWS_PER_TILE, job.n_experts - expert0)
		x := job.x_batch[token * dim:][:dim]
		dst := token * job.n_experts + expert0
		if count == QWEN4_ROUTER_CPU_ROWS_PER_TILE {
			dots := qwen4_router_cpu_dot4(
				job.gate_w[expert0 * dim:][:dim],
				job.gate_w[(expert0 + 1) * dim:][:dim],
				job.gate_w[(expert0 + 2) * dim:][:dim],
				job.gate_w[(expert0 + 3) * dim:][:dim],
				x,
			)
			job.logits[dst] = dots[0]
			job.logits[dst + 1] = dots[1]
			job.logits[dst + 2] = dots[2]
			job.logits[dst + 3] = dots[3]
		} else {
			for r in 0..<count {
				expert := expert0 + r
				job.logits[dst + r] = qwen4_router_cpu_dot(job.gate_w[expert * dim:][:dim], x)
			}
		}
	}
}

// Folds one 8-wide multiply-add into `acc`: a fused `simd.fma` on AVX2+FMA
// targets, a separate multiply and add everywhere else.
@(private)
qwen4_router_cpu_lanes_fma :: #force_inline proc(acc, a, b: Qwen4_Router_Lanes) -> Qwen4_Router_Lanes {
	when QWEN4_ROUTER_CPU_AVX2 {
		return simd.fma(a, b, acc)
	} else {
		return acc + a * b
	}
}

// Dot product of two rows of `dim` values. The kernel accumulates two 8-lane
// partials per row and reduces them at the end; the elements past the last
// full eight are folded in scalar ascending order.
@(private)
qwen4_router_cpu_dot :: proc(w, x: []f32) -> f32 {
	acc0 := Qwen4_Router_Lanes(0)
	acc1 := Qwen4_Router_Lanes(0)
	d := 0
	for ; d + 16 <= len(x); d += 16 {
		acc0 = qwen4_router_cpu_lanes_fma(acc0, simd.from_slice(Qwen4_Router_Lanes, w[d:]), simd.from_slice(Qwen4_Router_Lanes, x[d:]))
		acc1 = qwen4_router_cpu_lanes_fma(acc1, simd.from_slice(Qwen4_Router_Lanes, w[d + 8:]), simd.from_slice(Qwen4_Router_Lanes, x[d + 8:]))
	}
	if d + 8 <= len(x) {
		acc0 = qwen4_router_cpu_lanes_fma(acc0, simd.from_slice(Qwen4_Router_Lanes, w[d:]), simd.from_slice(Qwen4_Router_Lanes, x[d:]))
		d += 8
	}
	sum := simd.reduce_add_bisect(acc0 + acc1)
	for ; d < len(x); d += 1 {
		sum += w[d] * x[d]
	}
	return sum
}

// Fused dot products of four gate rows against one activation row. One pass
// over the activation values serves all four rows: each 16-wide step loads
// the two activation vectors once and folds them into two accumulators per
// row, and each row reduces its own pair at the end, so a row's result is the
// same whether it is computed here or by `qwen4_router_cpu_dot`.
@(private)
qwen4_router_cpu_dot4 :: proc(w0, w1, w2, w3, x: []f32) -> [4]f32 {
	r0a := Qwen4_Router_Lanes(0)
	r0b := Qwen4_Router_Lanes(0)
	r1a := Qwen4_Router_Lanes(0)
	r1b := Qwen4_Router_Lanes(0)
	r2a := Qwen4_Router_Lanes(0)
	r2b := Qwen4_Router_Lanes(0)
	r3a := Qwen4_Router_Lanes(0)
	r3b := Qwen4_Router_Lanes(0)
	d := 0
	for ; d + 16 <= len(x); d += 16 {
		xv0 := simd.from_slice(Qwen4_Router_Lanes, x[d:])
		xv1 := simd.from_slice(Qwen4_Router_Lanes, x[d + 8:])
		r0a = qwen4_router_cpu_lanes_fma(r0a, simd.from_slice(Qwen4_Router_Lanes, w0[d:]), xv0)
		r1a = qwen4_router_cpu_lanes_fma(r1a, simd.from_slice(Qwen4_Router_Lanes, w1[d:]), xv0)
		r2a = qwen4_router_cpu_lanes_fma(r2a, simd.from_slice(Qwen4_Router_Lanes, w2[d:]), xv0)
		r3a = qwen4_router_cpu_lanes_fma(r3a, simd.from_slice(Qwen4_Router_Lanes, w3[d:]), xv0)
		r0b = qwen4_router_cpu_lanes_fma(r0b, simd.from_slice(Qwen4_Router_Lanes, w0[d + 8:]), xv1)
		r1b = qwen4_router_cpu_lanes_fma(r1b, simd.from_slice(Qwen4_Router_Lanes, w1[d + 8:]), xv1)
		r2b = qwen4_router_cpu_lanes_fma(r2b, simd.from_slice(Qwen4_Router_Lanes, w2[d + 8:]), xv1)
		r3b = qwen4_router_cpu_lanes_fma(r3b, simd.from_slice(Qwen4_Router_Lanes, w3[d + 8:]), xv1)
	}
	if d + 8 <= len(x) {
		xv := simd.from_slice(Qwen4_Router_Lanes, x[d:])
		r0a = qwen4_router_cpu_lanes_fma(r0a, simd.from_slice(Qwen4_Router_Lanes, w0[d:]), xv)
		r1a = qwen4_router_cpu_lanes_fma(r1a, simd.from_slice(Qwen4_Router_Lanes, w1[d:]), xv)
		r2a = qwen4_router_cpu_lanes_fma(r2a, simd.from_slice(Qwen4_Router_Lanes, w2[d:]), xv)
		r3a = qwen4_router_cpu_lanes_fma(r3a, simd.from_slice(Qwen4_Router_Lanes, w3[d:]), xv)
		d += 8
	}
	s0 := simd.reduce_add_bisect(r0a + r0b)
	s1 := simd.reduce_add_bisect(r1a + r1b)
	s2 := simd.reduce_add_bisect(r2a + r2b)
	s3 := simd.reduce_add_bisect(r3a + r3b)
	for ; d < len(x); d += 1 {
		s0 += w0[d] * x[d]
		s1 += w1[d] * x[d]
		s2 += w2[d] * x[d]
		s3 += w3[d] * x[d]
	}
	return {s0, s1, s2, s3}
}

@(private)
Qwen4_Router_Cpu_Select_Job :: struct {
	logits:      []f32,
	out_ids:     []i32,
	out_weights: []f32,
	n_experts:   int,
	top_k:       int,
}

@(private)
qwen4_router_cpu_select_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Qwen4_Router_Cpu_Select_Job)(user_data)
	for token in start..<end {
		qwen4_router_cpu_select_token(job.logits, job.out_ids, job.out_weights, token, job.n_experts, job.top_k)
	}
}

// Softmaxes one token's logits in place, selects its top-k experts by
// repeated argmax over the probabilities, and renormalizes the selected
// weights. The arithmetic mirrors `cpu.qwen4_moe_route` step for step: the
// same maximum, the same sequential `exp_f32` sum and divisions, the same
// strict-greater scan (lowest index wins a tie, consumed slots become -1),
// and the same floored renormalization.
@(private)
qwen4_router_cpu_select_token :: proc(
	logits: []f32,
	out_ids: []i32,
	out_weights: []f32,
	token: int,
	n_experts: int,
	top_k: int,
) {
	probabilities := logits[token * n_experts:][:n_experts]
	max_logit := -math.INF_F32
	for value in probabilities {
		max_logit = max(max_logit, value)
	}
	sum := f32(0)
	for i in 0..<n_experts {
		p := math.exp_f32(probabilities[i] - max_logit)
		probabilities[i] = p
		sum += p
	}
	for i in 0..<n_experts {
		probabilities[i] /= sum
	}
	ids := out_ids[token * top_k:][:top_k]
	weights := out_weights[token * top_k:][:top_k]
	for slot in 0..<top_k {
		best_index := 0
		best_probability := probabilities[0]
		for expert in 1..<n_experts {
			if probabilities[expert] > best_probability {
				best_probability = probabilities[expert]
				best_index = expert
			}
		}
		ids[slot] = i32(best_index)
		weights[slot] = best_probability
		probabilities[best_index] = -1.0
	}
	cpu.qwen4_moe_renormalize_selected(weights)
}
