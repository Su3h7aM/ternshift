package model

import "base:intrinsics"
import "core:mem"
import "core:simd"
import "core:sync"
import cpu "../cpu"
import quant "../quant"
import tensor "../tensor"

// Zero-stall CPU MoE router for Qwen4: gate projection, softmax, top-k and
// renormalization on the host, without a Vulkan submission or fence wait.
//
// The router weight of one layer is `n_experts * dim` values (256 x 2048
// = 2 MiB in F32 for the observed model). The projection is a small GEMM:
// `logits[t, e] = dot(gate_w[e], x[t])`. Running it on the CPU lets the
// routed-expert selection overlap the GPU shared-expert and trunk work instead
// of stalling every layer on a synchronous GPU round trip.
//
// The selection is `cpu.qwen4_moe_route`, the same reduction as
// `shaders/qwen4_moe_route.comp`: the max-subtracted softmax of all logits, slots
// filled by repeated argmax scans where the lowest expert index wins a tie, and
// the selected probabilities divided by `max(sum, cpu.QWEN4_MOE_RENORM_FLOOR)`.
// Both weight formats share this selection arithmetic. Quantization can change
// the logits and therefore the selected experts.
//
// The F32 projection keeps a fused four-row kernel instead of calling
// `cpu.mat_mul`. `mat_mul` reads its quantized-activation workspace even for F32
// weights, and this signature carries no caller-owned `cpu.Scratch`, so the only
// way to hand it one would be an allocation inside a per-layer hot path. The
// four-row dot instead keeps one activation row in registers for four gate rows,
// which is the shape of the M=1 decode case that dominates this call.
//
// Layouts are token-major throughout: `gate_w[e*dim + d]`, `x_batch[t*dim + d]`,
// `logits_scratch[t*n_experts + e]`, `out_ids[t*top_k + s]`. The call allocates
// nothing; every buffer is caller-owned. `logits_scratch` is overwritten in
// place: on return it holds the per-token probabilities with the selected
// experts already marked consumed (-1), mirroring the probability scratch of
// `cpu.qwen4_moe_route`. Each token's logit row is passed to that route as both
// its logits and its probability scratch, which is safe because it reads each
// logit before writing the same slot, and the parity test holds it to the
// separate-buffer reference. Each output element is computed by exactly one dot
// product whose summation order is fixed by the kernel, never by the thread
// count, so results do not depend on the pool shape. A nil or single-threaded
// pool runs the same arithmetic inline on the calling thread.

@(private)
QWEN4_ROUTER_CPU_ROWS_PER_TILE :: 4

@(private)
QWEN4_ROUTER_CPU_TOKENS_PER_TILE :: 16

@(private)
Qwen4_Router_Stored_Job :: struct {
	logits: []f32,
	gate:   Tensor_View,
	input:  []f32,
}

@(private)
qwen4_router_project_stored_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Qwen4_Router_Stored_Job)(user_data)
	rows := job.gate.rows
	cols := job.gate.cols
	qwen4_router_project_stored(
		job.logits[start*rows:end*rows],
		job.gate,
		job.input[start*cols:end*cols],
		end-start,
	)
}

@(private)
qwen4_router_project_stored :: proc(
	logits: []f32,
	gate: Tensor_View,
	input: []f32,
	tokens: int,
	pool: ^tensor.Thread_Pool = nil,
) {
	if tokens <= 0 || gate.rows <= 0 || gate.cols <= 0 {
		return
	}
	if pool != nil && tokens > 1 {
		if gate.dtype == .F32 {
			if gate_w, ok := tensor_view_f32(gate); ok {
				tiles_per_token := 1 + (gate.rows - 1) / QWEN4_ROUTER_CPU_ROWS_PER_TILE
				tiles := tokens * tiles_per_token
				gate_elems := gate.rows * gate.cols
				logits_job := Qwen4_Router_Cpu_Logits_Job {
					gate_w      = gate_w,
					x_batch     = input,
					logits      = logits,
					dim         = gate.cols,
					n_experts   = gate.rows,
					token_count = tokens,
				}
				if tiles > 1 && gate_elems > (QWEN4_ROUTER_CPU_MIN_PARALLEL_ELEMS - 1) / tokens {
					tensor.parallel_for(pool, tiles, rawptr(&logits_job), qwen4_router_cpu_logits_body)
				} else {
					qwen4_router_cpu_logits_body(0, tiles, 0, rawptr(&logits_job))
				}
				return
			}
		} else if qwen4_router_cpu_pool_parallel(pool, tokens) && tokens*gate.rows >= QWEN4_ROUTER_CPU_MIN_SOFTMAX_WORK {
			job := Qwen4_Router_Stored_Job{logits = logits, gate = gate, input = input}
			tensor.parallel_for(pool, tokens, rawptr(&job), qwen4_router_project_stored_body)
			return
		}
	}
	values: [quant.QK_K]f32
	data := gate.data
	for expert in 0..<gate.rows {
		for token in 0..<tokens {
			logits[token*gate.rows+expert] = 0
		}
		for start := 0; start < gate.cols; start += len(values) {
			count := min(len(values), gate.cols-start)
			cpu.embed_row(data, gate.dtype, 0, count, values[:count])
			data = data[tensor.dtype_byte_size(gate.dtype, count):]
			for token in 0..<tokens {
				logits[token*gate.rows+expert] += quant.vec_dot_f32(values[:count], input[token*gate.cols+start:][:count])
			}
		}
	}
}

@(private)
qwen4_router_route_stored :: proc(
	gate: Tensor_View, input: []f32, tokens, top: int, ids: []i32, weights, logits: []f32,
	pool: ^tensor.Thread_Pool, non_finite: ^bool,
) -> bool {
	if gate.dtype == .F32 {
		data, ok := tensor_view_f32(gate)
		return ok && qwen4_router_cpu_route_batch(data, input, tokens, gate.cols, gate.rows, top, ids, weights, logits, pool, non_finite)
	}
	if !qwen4_router_cpu_valid_batch(tokens, gate.cols, gate.rows, top, len(input), len(ids), len(weights), len(logits)) ||
	   !qwen4_matrix_dtype(gate.dtype) || gate.cols%tensor.dtype_block_elements(gate.dtype) != 0 ||
	   len(gate.data) != gate.rows*tensor_view_row_bytes(gate) {
		return false
	}
	qwen4_router_project_stored(logits, gate, input, tokens)
	return qwen4_router_cpu_select_batch(logits[:tokens*gate.rows], ids, weights, tokens, gate.rows, top, pool, non_finite)
}

// Dispatching to the pool costs a futex wake-up of the helper threads, so the
// logits pass only fans out when the gate weight streamed per token is at
// least this large, mirroring the threshold of the quantized matmul kernels.
@(private)
QWEN4_ROUTER_CPU_MIN_PARALLEL_ELEMS :: (1 << 18) / size_of(f32)

// The softmax/top-k pass fans out over tokens once the batch holds at least
// this many expert probabilities; below it the calling thread's serial pass is
// cheaper than a second dispatch (the M=1 decode case takes exactly one).
@(private)
QWEN4_ROUTER_CPU_MIN_SOFTMAX_WORK :: 1 << 14

// QWEN4_ROUTER_CPU_MAX_TOP_K bounds the per-token selected-expert scratch, which
// stays on the stack so the batch call needs no allocation of its own. The
// observed model activates 8 of 256 experts; a wider router is rejected instead
// of silently truncated.
QWEN4_ROUTER_CPU_MAX_TOP_K :: 64

// The AVX2+FMA build of the dot kernel, mirroring the feature test in `../cpu`.
// Builds without those target features fold the same 8-wide accumulators with a
// separate multiply and add instead of `simd.fma`.
@(private)
QWEN4_ROUTER_CPU_AVX2 :: ODIN_ARCH == .amd64 &&
	intrinsics.has_target_feature("avx2") &&
	intrinsics.has_target_feature("fma")

@(private)
Qwen4_Router_Lanes :: #simd[8]f32

@(private)
qwen4_router_finite :: proc(values: []f32, non_finite: ^bool = nil) -> bool {
	largest: u32
	for value in values {
		largest = max(largest, transmute(u32)value & 0x7fff_ffff)
	}
	if largest >= 0x7f80_0000 {
		if non_finite != nil {
			non_finite^ = true
		}
		return false
	}
	return true
}

// qwen4_router_cpu_route_batch routes `token_count` token rows of `dim` values
// through the `n_experts` rows of `gate_w` (each `dim` values), writing the
// selected expert ids and renormalized weights token-major into `out_ids` and
// `out_weights`. It returns false, writing nothing the caller may rely on, when
// `top_k` is outside `1..=min(n_experts, QWEN4_ROUTER_CPU_MAX_TOP_K)`, any
// dimension is non-positive, a product of dimensions overflows, or a slice is
// shorter than its layout requires, or an active logit is non-finite.
// `token_count` of 0 is a successful no-op
// once the geometry is valid. Allocates nothing.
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
	non_finite: ^bool = nil,
) -> bool {
	if !qwen4_router_cpu_valid_batch(
		token_count, dim, n_experts, top_k, len(x_batch), len(out_ids), len(out_weights), len(logits_scratch),
	) {
		return false
	}
	gate_elems := n_experts * dim
	if len(gate_w) < gate_elems {
		return false
	}
	if token_count == 0 {
		return true
	}
	logits := logits_scratch[:token_count * n_experts]
	tiles_per_token := 1 + (n_experts - 1) / QWEN4_ROUTER_CPU_ROWS_PER_TILE
	logits_job := Qwen4_Router_Cpu_Logits_Job {
		gate_w      = gate_w,
		x_batch     = x_batch,
		logits      = logits,
		dim         = dim,
		n_experts   = n_experts,
		token_count = token_count,
	}
	token_tiles := 1 + (token_count - 1) / QWEN4_ROUTER_CPU_TOKENS_PER_TILE
	if token_count * n_experts >= QWEN4_ROUTER_CPU_MIN_SOFTMAX_WORK &&
	   qwen4_router_cpu_pool_parallel(pool, token_tiles) {
		job := Qwen4_Router_Cpu_Batch_Job {
			projection = logits_job,
			selection  = {logits, out_ids, out_weights, n_experts, top_k},
		}
		tensor.parallel_for(pool, token_tiles, rawptr(&job), qwen4_router_cpu_batch_body)
		if sync.atomic_load_explicit(&job.non_finite, .Relaxed) != 0 {
			if non_finite != nil {
				non_finite^ = true
			}
			return false
		}
		return true
	}
	tiles := token_count * tiles_per_token
	if pool != nil && tiles > 1 && gate_elems > (QWEN4_ROUTER_CPU_MIN_PARALLEL_ELEMS - 1) / token_count {
		tensor.parallel_for(pool, tiles, rawptr(&logits_job), qwen4_router_cpu_logits_body)
	} else {
		qwen4_router_cpu_logits_body(0, tiles, 0, rawptr(&logits_job))
	}

	return qwen4_router_cpu_select_batch(logits, out_ids, out_weights, token_count, n_experts, top_k, pool, non_finite)
}

@(private)
Qwen4_Router_Cpu_Batch_Job :: struct {
	projection: Qwen4_Router_Cpu_Logits_Job,
	selection: Qwen4_Router_Cpu_Select_Job,
	non_finite: u32,
}

@(private)
qwen4_router_cpu_batch_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Qwen4_Router_Cpu_Batch_Job)(user_data)
	source := &job.projection
	experts := source.n_experts
	expert_tiles := 1 + (experts - 1) / QWEN4_ROUTER_CPU_ROWS_PER_TILE
	for tile in start..<end {
		first := tile * QWEN4_ROUTER_CPU_TOKENS_PER_TILE
		count := min(source.token_count - first, QWEN4_ROUTER_CPU_TOKENS_PER_TILE)
		projection := source^
		projection.token_count = count
		projection.x_batch = source.x_batch[first * source.dim:][:count * source.dim]
		projection.logits = source.logits[first * experts:][:count * experts]
		qwen4_router_cpu_logits_body(0, expert_tiles * count, 0, rawptr(&projection))
		if !qwen4_router_finite(projection.logits) {
			sync.atomic_store_explicit(&job.non_finite, 1, .Relaxed)
			return
		}
		qwen4_router_cpu_select_body(first, first + count, 0, rawptr(&job.selection))
	}
}

// Owns the Q8_0 gate weights for one layer. Activation scratch is supplied
// separately so a forward pass can reuse it across layers.
Qwen4_Router_Cpu_Quantized :: struct {
	blocks:    []quant.Block_Q8_0,
	dim:       int,
	n_experts: int,
	allocator: mem.Allocator,
}

// Copies the gate weights into a quantized table. Each expert row must contain
// whole Q8_0 blocks. The table can outlive the source F32 weights.
qwen4_router_cpu_quantized_init :: proc(
	gate_w: []f32,
	dim, n_experts: int,
	allocator := context.allocator,
) -> (router: Qwen4_Router_Cpu_Quantized, err: mem.Allocator_Error) {
	if dim <= 0 || dim % quant.QK8_0 != 0 || n_experts <= 0 || n_experts > int(max(i32)) ||
		dim > len(gate_w) / n_experts {
		return {}, .Invalid_Argument
	}
	gate_elems := dim * n_experts
	if !qwen4_router_finite(gate_w[:gate_elems]) {
		return {}, .Invalid_Argument
	}
	blocks := make([]quant.Block_Q8_0, gate_elems / quant.QK8_0, allocator) or_return
	quant.quantize_row_q8_0(gate_w[:gate_elems], blocks)
	return {blocks, dim, n_experts, allocator}, nil
}

qwen4_router_cpu_quantized_destroy :: proc(router: ^Qwen4_Router_Cpu_Quantized) {
	delete(router.blocks, router.allocator)
	router^ = {}
}

// Uses the same output layouts as qwen4_router_cpu_route_batch. For a nonempty
// batch, scratch must be initialized for at least (router.dim, token_count).
// Concurrent calls can share the table with separate scratch and outputs.
qwen4_router_cpu_quantized_route_batch :: proc(
	router: ^Qwen4_Router_Cpu_Quantized,
	x_batch: []f32,
	token_count, top_k: int,
	out_ids: []i32,
	out_weights, logits_scratch: []f32,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	non_finite: ^bool = nil,
) -> bool {
	dim, n_experts := router.dim, router.n_experts
	if !qwen4_router_cpu_valid_batch(
		token_count, dim, n_experts, top_k, len(x_batch), len(out_ids), len(out_weights), len(logits_scratch),
	) {
		return false
	}
	if token_count == 0 {
		return true
	}
	if scratch == nil || scratch.max_cols < dim || scratch.max_rows < token_count {
		return false
	}

	logits := logits_scratch[:token_count * n_experts]
	if !qwen4_router_finite(x_batch[:token_count * dim], non_finite) ||
	   !qwen4_router_cpu_quantized_project(router, x_batch, token_count, logits, scratch, pool) {
		return false
	}
	return qwen4_router_cpu_select_batch(logits, out_ids, out_weights, token_count, n_experts, top_k, pool, non_finite)
}

@(private)
qwen4_router_cpu_quantized_project :: proc(
	router: ^Qwen4_Router_Cpu_Quantized,
	x_batch: []f32,
	token_count: int,
	logits: []f32,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
) -> bool {
	gate_w := cpu.Mat_Weight {
		data  = mem.slice_to_bytes(router.blocks),
		dtype = .Q8_0,
		rows  = router.n_experts,
		cols  = router.dim,
	}
	return cpu.mat_mul(logits, gate_w, x_batch, token_count, scratch, pool) == .None
}

@(private)
qwen4_router_cpu_valid_batch :: proc(
	token_count, dim, n_experts, top_k, x_len, ids_len, weights_len, logits_len: int,
) -> bool {
	if dim <= 0 || n_experts <= 0 || n_experts > int(max(i32)) || dim > max(int) / n_experts ||
		top_k <= 0 || top_k > min(n_experts, QWEN4_ROUTER_CPU_MAX_TOP_K) || token_count < 0 {
		return false
	}
	return token_count <= min(x_len / dim, logits_len / n_experts, ids_len / top_k, weights_len / top_k)
}

@(private)
qwen4_router_cpu_select_batch :: proc(
	logits: []f32,
	out_ids: []i32,
	out_weights: []f32,
	token_count, n_experts, top_k: int,
	pool: ^tensor.Thread_Pool,
	non_finite: ^bool,
) -> bool {
	if !qwen4_router_finite(logits, non_finite) {
		return false
	}
	select_job := Qwen4_Router_Cpu_Select_Job {
		logits      = logits,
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
	gate_w:      []f32,
	x_batch:     []f32,
	logits:      []f32,
	dim:         int,
	n_experts:   int,
	token_count: int,
}

// Computes logits for a contiguous range of `(row_tile, token)` items. The
// tile-major ordering keeps a thread's chunk inside a slice of four-row weight
// tiles while it sweeps the tokens, so the gate rows a chunk reads repeatedly
// stay in L2 across the sweep.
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
			// A partial tile takes the shared F32 kernel: it only runs for a
			// router whose expert count is not a multiple of four.
			for row in 0..<count {
				expert := expert0 + row
				job.logits[dst + row] = quant.vec_dot_f32(job.gate_w[expert * dim:][:dim], x)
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

@(private)
qwen4_router_cpu_load_lanes :: #force_inline proc(values: [^]f32, offset: int) -> Qwen4_Router_Lanes {
	return intrinsics.unaligned_load(cast(^Qwen4_Router_Lanes)&values[offset])
}

// Fused dot products of four gate rows against one activation row. One pass
// over the activation values serves all four rows: each 16-wide step loads the
// two activation vectors once and folds them into two accumulators per row, and
// each row reduces its own pair at the end.
@(private)
qwen4_router_cpu_dot4 :: proc(w0, w1, w2, w3, x: []f32) -> [4]f32 {
	assert(len(w0) == len(x) && len(w1) == len(x) && len(w2) == len(x) && len(w3) == len(x))
	activation := raw_data(x)
	row0 := raw_data(w0)
	row1 := raw_data(w1)
	row2 := raw_data(w2)
	row3 := raw_data(w3)
	r0a := Qwen4_Router_Lanes(0)
	r0b := Qwen4_Router_Lanes(0)
	r1a := Qwen4_Router_Lanes(0)
	r1b := Qwen4_Router_Lanes(0)
	r2a := Qwen4_Router_Lanes(0)
	r2b := Qwen4_Router_Lanes(0)
	r3a := Qwen4_Router_Lanes(0)
	r3b := Qwen4_Router_Lanes(0)
	d := 0
	for ; d <= len(x) - 16; d += 16 {
		xv0 := qwen4_router_cpu_load_lanes(activation, d)
		xv1 := qwen4_router_cpu_load_lanes(activation, d + 8)
		r0a = qwen4_router_cpu_lanes_fma(r0a, qwen4_router_cpu_load_lanes(row0, d), xv0)
		r1a = qwen4_router_cpu_lanes_fma(r1a, qwen4_router_cpu_load_lanes(row1, d), xv0)
		r2a = qwen4_router_cpu_lanes_fma(r2a, qwen4_router_cpu_load_lanes(row2, d), xv0)
		r3a = qwen4_router_cpu_lanes_fma(r3a, qwen4_router_cpu_load_lanes(row3, d), xv0)
		r0b = qwen4_router_cpu_lanes_fma(r0b, qwen4_router_cpu_load_lanes(row0, d + 8), xv1)
		r1b = qwen4_router_cpu_lanes_fma(r1b, qwen4_router_cpu_load_lanes(row1, d + 8), xv1)
		r2b = qwen4_router_cpu_lanes_fma(r2b, qwen4_router_cpu_load_lanes(row2, d + 8), xv1)
		r3b = qwen4_router_cpu_lanes_fma(r3b, qwen4_router_cpu_load_lanes(row3, d + 8), xv1)
	}
	if d <= len(x) - 8 {
		xv := qwen4_router_cpu_load_lanes(activation, d)
		r0a = qwen4_router_cpu_lanes_fma(r0a, qwen4_router_cpu_load_lanes(row0, d), xv)
		r1a = qwen4_router_cpu_lanes_fma(r1a, qwen4_router_cpu_load_lanes(row1, d), xv)
		r2a = qwen4_router_cpu_lanes_fma(r2a, qwen4_router_cpu_load_lanes(row2, d), xv)
		r3a = qwen4_router_cpu_lanes_fma(r3a, qwen4_router_cpu_load_lanes(row3, d), xv)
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
	selected: [QWEN4_ROUTER_CPU_MAX_TOP_K]int
	for token in start..<end {
		logits := job.logits[token * job.n_experts:][:job.n_experts]
		weights := job.out_weights[token * job.top_k:][:job.top_k]
		ids := job.out_ids[token * job.top_k:][:job.top_k]
		cpu.qwen4_moe_route(selected[:job.top_k], weights, logits, logits)
		for slot in 0..<job.top_k {
			ids[slot] = i32(selected[slot])
		}
	}
}
