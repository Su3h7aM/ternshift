package model

import "core:math"
import "core:mem"
import "vendor:vulkan"
import cpu "../cpu"
import quant "../quant"
import vk "../vk"

// Qwen4_Vk_Fitq_Batch owns the multi-row FITQ 2.0 compute pipelines and
// device-local scratch buffers used by batched prefill.
Qwen4_Vk_Fitq_Batch :: struct {
	allocator: mem.Allocator,
	max_rows:  int,
	max_k:     int,
	max_n:     int,

	gemm:          [quant.Fitq_Code]vk.Compute_Pipeline,
	gemm_ok:       [quant.Fitq_Code]bool,
	gemm16:        [quant.Fitq_Code]vk.Compute_Pipeline,
	gemm16_ok:     [quant.Fitq_Code]bool,
	gemm8:         [quant.Fitq_Code]vk.Compute_Pipeline,
	gemm8_ok:      [quant.Fitq_Code]bool,
	gemm4:         [quant.Fitq_Code]vk.Compute_Pipeline,
	gemm4_ok:      [quant.Fitq_Code]bool,
	plain8:        vk.Compute_Pipeline,
	plain8_ok:     bool,
	rotate_m:      vk.Compute_Pipeline,
	rotate_m_ok:   bool,
	unrotate_m:    vk.Compute_Pipeline,
	unrotate_m_ok: bool,

	// Reusable scratch buffers for packed A8 and rotated/unrotated rows.
	a_q:      vk.Buffer, // [max_rows * max_k] u8
	a_scales: vk.Buffer, // [max_rows * (max_k / 128)] f32
	a_sums:   vk.Buffer, // [max_rows * (max_k / 128)] i32
	rot:      vk.Buffer, // [max_rows * max_k] f32
	y:        vk.Buffer, // [max_rows * max_n] f32
	// Dense staging buffers for split GDN qkv/z and QSA indexer qk outputs.
	gdn_qkv:  vk.Buffer, // [max_rows * (2*qk_dim + v_dim)] f32
	gdn_z:    vk.Buffer, // [max_rows * v_dim] f32
	idx_qk:   vk.Buffer, // [max_rows * (idx_heads*idx_dim + idx_dim)] f32
}

qwen4_vk_fitq_batch_destroy :: proc(ctx: ^vk.Compute_Context, fb: ^Qwen4_Vk_Fitq_Batch) {
	if fb == nil {
		return
	}
	for code in quant.Fitq_Code {
		if fb.gemm_ok[code] {
			vk.destroy_compute_pipeline(ctx, &fb.gemm[code])
		}
		if fb.gemm16_ok[code] {
			vk.destroy_compute_pipeline(ctx, &fb.gemm16[code])
		}
		if fb.gemm8_ok[code] {
			vk.destroy_compute_pipeline(ctx, &fb.gemm8[code])
		}
		if fb.gemm4_ok[code] {
			vk.destroy_compute_pipeline(ctx, &fb.gemm4[code])
		}
	}
	if fb.plain8_ok {
		vk.destroy_compute_pipeline(ctx, &fb.plain8)
	}
	if fb.rotate_m_ok {
		vk.destroy_compute_pipeline(ctx, &fb.rotate_m)
	}
	if fb.unrotate_m_ok {
		vk.destroy_compute_pipeline(ctx, &fb.unrotate_m)
	}
	vk.destroy_buffer(ctx, &fb.a_q)
	vk.destroy_buffer(ctx, &fb.a_scales)
	vk.destroy_buffer(ctx, &fb.a_sums)
	vk.destroy_buffer(ctx, &fb.rot)
	vk.destroy_buffer(ctx, &fb.y)
	vk.destroy_buffer(ctx, &fb.gdn_qkv)
	vk.destroy_buffer(ctx, &fb.gdn_z)
	vk.destroy_buffer(ctx, &fb.idx_qk)
	alloc := fb.allocator
	fb^ = {}
	if alloc.procedure != nil {
		free(fb, alloc)
	}
}

// qwen4_vk_fitq_batch_alloc_scratch allocates reusable scratch buffers for up to
// `rows` activations of width `k` and output width `n`. Call before command
// recording; never call while a command buffer referencing `fb` is open.
qwen4_vk_fitq_batch_alloc_scratch :: proc(
	ctx: ^vk.Compute_Context,
	fb: ^Qwen4_Vk_Fitq_Batch,
	rows, k, n: int,
) -> Qwen4_Vk_Hybrid_Error {
	if rows <= 0 || k <= 0 || n <= 0 {
		return .Invalid_Argument
	}
	if fb.a_q.handle != 0 && rows <= fb.max_rows && k <= fb.max_k && n <= fb.max_n {
		return .None
	}
	need_rows := max(fb.max_rows, rows)
	need_k := max(fb.max_k, k)
	need_n := max(fb.max_n, n)
	aq_bytes := u64(need_rows) * u64(need_k)
	blocks := u64((need_k + 127) / 128)
	as_bytes := u64(need_rows) * blocks * size_of(f32)
	am_bytes := u64(need_rows) * blocks * size_of(i32)
	rot_bytes := u64(need_rows) * u64(need_k) * size_of(f32)
	y_bytes := u64(need_rows) * u64(need_n) * size_of(f32)

	recreate := proc(ctx: ^vk.Compute_Context, buf: ^vk.Buffer, bytes: u64) -> Qwen4_Vk_Hybrid_Error {
		if buf.size >= bytes && buf.handle != 0 {
			return .None
		}
		if buf.handle != 0 {
			vk.destroy_buffer(ctx, buf)
		}
		next, err := vk.create_buffer(ctx, bytes, .Device_Local)
		if err != .None {
			return .Vulkan
		}
		buf^ = next
		return .None
	}

	recreate(ctx, &fb.a_q, aq_bytes) or_return
	recreate(ctx, &fb.a_scales, as_bytes) or_return
	recreate(ctx, &fb.a_sums, am_bytes) or_return
	recreate(ctx, &fb.rot, rot_bytes) or_return
	recreate(ctx, &fb.y, y_bytes) or_return
	fb.max_rows = need_rows
	fb.max_k = need_k
	fb.max_n = need_n
	return .None
}

@(private)
qwen4_vk_fitq_batch_check_scratch :: proc(
	fb: ^Qwen4_Vk_Fitq_Batch,
	rows, k, n: int,
) -> Qwen4_Vk_Hybrid_Error {
	if fb == nil || fb.a_q.handle == 0 {
		return .Invalid_Argument
	}
	if rows > fb.max_rows || k > fb.max_k || n > fb.max_n {
		return .Invalid_Argument
	}
	return .None
}

@(private)
qwen4_vk_fitq_batch_ensure_gemm :: proc(
	ctx: ^vk.Compute_Context,
	fb: ^Qwen4_Vk_Fitq_Batch,
	code: quant.Fitq_Code,
	tokens: int,
) -> (
	pipeline: ^vk.Compute_Pipeline,
	tier: int,
	err: vk.Vk_Error,
) {
	if tokens <= vk.FITQ_MULTI_SMALL_MAX_TOKENS {
		if !fb.gemm4_ok[code] {
			p := vk.create_fitq_multi_small_pipeline(ctx, code) or_return
			fb.gemm4[code] = p
			fb.gemm4_ok[code] = true
		}
		return &fb.gemm4[code], 4, .None
	}
	if tokens <= vk.FITQ_MULTI_SMALL8_MAX_TOKENS {
		if !fb.gemm8_ok[code] {
			p := vk.create_fitq_multi_small8_pipeline(ctx, code) or_return
			fb.gemm8[code] = p
			fb.gemm8_ok[code] = true
		}
		return &fb.gemm8[code], 8, .None
	}
	if tokens <= vk.FITQ_MULTI_SMALL16_MAX_TOKENS {
		if !fb.gemm16_ok[code] {
			p := vk.create_fitq_multi_small16_pipeline(ctx, code) or_return
			fb.gemm16[code] = p
			fb.gemm16_ok[code] = true
		}
		return &fb.gemm16[code], 16, .None
	}
	if !fb.gemm_ok[code] {
		p := vk.create_fitq_multi_pipeline(ctx, code) or_return
		fb.gemm[code] = p
		fb.gemm_ok[code] = true
	}
	return &fb.gemm[code], 64, .None
}

@(private)
qwen4_vk_fitq_batch_ensure_plain8 :: proc(ctx: ^vk.Compute_Context, fb: ^Qwen4_Vk_Fitq_Batch) -> (pipeline: ^vk.Compute_Pipeline, err: vk.Vk_Error) {
	if !fb.plain8_ok {
		p := vk.create_fitq_plain8_multi_pipeline(ctx) or_return
		fb.plain8 = p
		fb.plain8_ok = true
	}
	return &fb.plain8, .None
}

@(private)
qwen4_vk_fitq_batch_ensure_rotate :: proc(ctx: ^vk.Compute_Context, fb: ^Qwen4_Vk_Fitq_Batch) -> (pipeline: ^vk.Compute_Pipeline, err: vk.Vk_Error) {
	if !fb.rotate_m_ok {
		p := vk.create_fitq_rotate_m_pipeline(ctx) or_return
		fb.rotate_m = p
		fb.rotate_m_ok = true
	}
	return &fb.rotate_m, .None
}

@(private)
qwen4_vk_fitq_batch_ensure_unrotate :: proc(ctx: ^vk.Compute_Context, fb: ^Qwen4_Vk_Fitq_Batch) -> (pipeline: ^vk.Compute_Pipeline, err: vk.Vk_Error) {
	if !fb.unrotate_m_ok {
		p := vk.create_fitq_unrotate_m_pipeline(ctx) or_return
		fb.unrotate_m = p
		fb.unrotate_m_ok = true
	}
	return &fb.unrotate_m, .None
}

// Qwen4_Vk_Fitq_Perm selects an optional block-128 V-head permutation for
// multi-row rotation or unrotation.
Qwen4_Vk_Fitq_Perm :: struct {
	heads:  u32,
	stride: u32,
	start:  u32,
}

// qwen4_vk_fitq_batch_quantize_rows rotates (if `rot_in > 1`) and A8-quantizes
// `rows` activations of width `k` into `fb`'s shared A8 scratch buffers.
// Scratch (`a_q`, `a_scales`, `a_sums`, `rot`) is shared across calls, so the
// caller must insert a compute barrier before any call that overwrites it.
// Requires `qwen4_vk_fitq_batch_alloc_scratch` before recording.
qwen4_vk_fitq_batch_quantize_rows :: proc(
	ctx: ^vk.Compute_Context,
	command: ^vk.Command,
	rt: ^vk.Fitq_Runtime,
	fb: ^Qwen4_Vk_Fitq_Batch,
	src_r: vk.Buffer_Range,
	in_signs_packed: vk.Buffer_Range,
	k, rows, rot_in, block_size: int,
	perm: Qwen4_Vk_Fitq_Perm = {},
) -> Qwen4_Vk_Hybrid_Error {
	if rows <= 0 || k <= 0 || k % block_size != 0 {
		return .Invalid_Argument
	}
	qwen4_vk_fitq_batch_check_scratch(fb, rows, k, 0) or_return
	nb := k / block_size
	aq_r := vk.Buffer_Range{buffer = &fb.a_q, size = u64(rows) * u64(k)}
	as_r := vk.Buffer_Range{buffer = &fb.a_scales, size = u64(rows) * u64(nb) * size_of(f32)}
	am_r := vk.Buffer_Range{buffer = &fb.a_sums, size = u64(rows) * u64(nb) * size_of(i32)}

	if rot_in > 1 && perm.heads != 0 {
		rot_pipe, r_err := qwen4_vk_fitq_batch_ensure_rotate(ctx, fb)
		if r_err != .None {
			return .Vulkan
		}
		rot_r := vk.Buffer_Range{buffer = &fb.rot, size = u64(rows) * u64(k) * size_of(f32)}
		if err := vk.cmd_fitq_rotate_m(
			command, rot_pipe, src_r, in_signs_packed, rot_r,
			k, rows, perm.heads, perm.stride, perm.start,
		); err != .None {
			return .Vulkan
		}
		qwen4_vk_fitq_barrier_bufs(command, {&fb.rot})
		if err := vk.cmd_fitq_quantize_a8(
			command, rt, rot_r, aq_r, as_r, am_r, k * rows, block_size,
		); err != .None {
			return .Vulkan
		}
	} else if rot_in > 1 {
		if err := vk.cmd_fitq_rotate_quantize_a8(
			command, rt, src_r, in_signs_packed, aq_r, as_r, am_r, k, rows,
		); err != .None {
			return .Vulkan
		}
	} else {
		if err := vk.cmd_fitq_quantize_a8(
			command, rt, src_r, aq_r, as_r, am_r, k * rows, block_size,
		); err != .None {
			return .Vulkan
		}
	}
	qwen4_vk_fitq_barrier_bufs(command, {&fb.a_q, &fb.a_scales, &fb.a_sums})
	return .None
}

// qwen4_vk_fitq_batch_gemm_packed dispatches the packed-code FITQ GEMM for
// `rows` pre-quantized activations stored in `fb.a_q/a_scales/a_sums`, and
// unrotates into `dst_r` when `rot_out > 1`. Scratch (`y`) is shared across
// calls; insert a compute barrier before reusing `fb` if `rot_out > 1`.
// Requires `qwen4_vk_fitq_batch_alloc_scratch` before recording.
qwen4_vk_fitq_batch_gemm_packed :: proc(
	ctx: ^vk.Compute_Context,
	command: ^vk.Command,
	fb: ^Qwen4_Vk_Fitq_Batch,
	ref: Qwen4_Vk_Fitq_Ref,
	dst_r: vk.Buffer_Range,
	rows, block_size: int,
	weight_offset: int = 0,
	out_offset: int = 0,
	scale: f32 = 1.0,
	accumulate: bool = false,
	perm_out: Qwen4_Vk_Fitq_Perm = {},
) -> Qwen4_Vk_Hybrid_Error {
	n := ref.n
	k := ref.k
	if rows <= 0 || n <= 0 || k <= 0 {
		return .Invalid_Argument
	}
	qwen4_vk_fitq_batch_check_scratch(fb, rows, k, n) or_return
	nb := k / block_size
	aq_r := vk.Buffer_Range{buffer = &fb.a_q, size = u64(rows) * u64(k)}
	as_r := vk.Buffer_Range{buffer = &fb.a_scales, size = u64(rows) * u64(nb) * size_of(f32)}
	am_r := vk.Buffer_Range{buffer = &fb.a_sums, size = u64(rows) * u64(nb) * size_of(i32)}

	need_unrot := ref.rot_out > 1
	y_r := vk.Buffer_Range{buffer = &fb.y, size = u64(rows) * u64(n) * size_of(f32)} if need_unrot else dst_r
	y_off := 0 if need_unrot else out_offset

	pipe, tier, p_err := qwen4_vk_fitq_batch_ensure_gemm(ctx, fb, ref.code, rows)
	if p_err != .None {
		return .Vulkan
	}
	spec := quant.FITQ_SPECS[ref.code]
	ranges := [vk.FITQ_MULTI_BINDING_COUNT]vk.Buffer_Range{
		ref.weights_range, ref.s_row_range, aq_r, as_r, am_r, y_r,
	}
	params: vk.Fitq_Multi_Params
	plan: vk.Fitq_Multi_Plan
	vk_err: vk.Vk_Error
	switch tier {
	case 4:
		params, plan = vk.fitq_multi_small_params(n, k, block_size, rows, y_off, weight_offset, ref.unit, spec.centre)
		vk_err = vk.cmd_fitq_multi_small(command, pipe, ref.code, ranges[:], params, plan)
	case 8:
		params, plan = vk.fitq_multi_small8_params(n, k, block_size, rows, y_off, weight_offset, ref.unit, spec.centre)
		vk_err = vk.cmd_fitq_multi_small8(command, pipe, ref.code, ranges[:], params, plan)
	case 16:
		params, plan = vk.fitq_multi_small16_params(n, k, block_size, rows, y_off, weight_offset, ref.unit, spec.centre)
		vk_err = vk.cmd_fitq_multi_small16(command, pipe, ref.code, ranges[:], params, plan)
	case:
		params, plan = vk.fitq_multi_params(n, k, block_size, rows, y_off, weight_offset, ref.unit, spec.centre)
		vk_err = vk.cmd_fitq_multi(command, pipe, ref.code, ranges[:], params, plan)
	}
	if vk_err != .None {
		return .Vulkan
	}
	if need_unrot {
		qwen4_vk_fitq_barrier_bufs(command, {&fb.y})
		unrot_pipe, u_err := qwen4_vk_fitq_batch_ensure_unrotate(ctx, fb)
		if u_err != .None {
			return .Vulkan
		}
		out_target := dst_r
		if out_offset > 0 {
			out_target.offset += u64(out_offset) * size_of(f32)
			out_target.size -= u64(out_offset) * size_of(f32)
		}
		if err := vk.cmd_fitq_unrotate_m(
			command, unrot_pipe, y_r, ref.out_signs_packed, out_target,
			n, rows, scale, accumulate, perm_out.heads, perm_out.stride, perm_out.start,
		); err != .None {
			return .Vulkan
		}
	}
	return .None
}

// qwen4_vk_fitq_batch_project_rows projects `rows` FP32 activations through
// one FITQ matrix (`Packed` or `Plain8`), handling optional input rotation,
// A8 quantization, GEMM tier selection, and optional output unrotation.
// Scratch (`a_q`, `a_scales`, `a_sums`, `rot`, `y`) is shared across calls;
// insert a compute barrier between consecutive calls on the same `fb`.
// Requires `qwen4_vk_fitq_batch_alloc_scratch` before recording.
qwen4_vk_fitq_batch_project_rows :: proc(
	ctx: ^vk.Compute_Context,
	command: ^vk.Command,
	rt: ^vk.Fitq_Runtime,
	fb: ^Qwen4_Vk_Fitq_Batch,
	ref: Qwen4_Vk_Fitq_Ref,
	src_r, dst_r: vk.Buffer_Range,
	rows, block_size: int,
	out_offset: int = 0,
	scale: f32 = 1.0,
	accumulate: bool = false,
	perm_in: Qwen4_Vk_Fitq_Perm = {},
	perm_out: Qwen4_Vk_Fitq_Perm = {},
) -> Qwen4_Vk_Hybrid_Error {
	n := ref.n
	k := ref.k
	if rows <= 0 || n <= 0 || k <= 0 {
		return .Invalid_Argument
	}
	qwen4_vk_fitq_batch_check_scratch(fb, rows, k, n) or_return

	if ref.kind == .Plain8 {
		act_r := src_r
		if ref.rot_in > 1 {
			rot_pipe, r_err := qwen4_vk_fitq_batch_ensure_rotate(ctx, fb)
			if r_err != .None {
				return .Vulkan
			}
			rot_r := vk.Buffer_Range{buffer = &fb.rot, size = u64(rows) * u64(k) * size_of(f32)}
			if err := vk.cmd_fitq_rotate_m(
				command, rot_pipe, src_r, ref.in_signs_packed, rot_r,
				k, rows, perm_in.heads, perm_in.stride, perm_in.start,
			); err != .None {
				return .Vulkan
			}
			qwen4_vk_fitq_barrier_bufs(command, {&fb.rot})
			act_r = rot_r
		}
		need_unrot := ref.rot_out > 1
		y_r := vk.Buffer_Range{buffer = &fb.y, size = u64(rows) * u64(n) * size_of(f32)} if need_unrot else dst_r
		y_off := 0 if need_unrot else out_offset
		p8_pipe, p_err := qwen4_vk_fitq_batch_ensure_plain8(ctx, fb)
		if p_err != .None {
			return .Vulkan
		}
		if err := vk.cmd_fitq_plain8_multi(
			command, p8_pipe, ref.weights_range, ref.s_row_range, act_r, y_r,
			n, k, rows, y_off,
		); err != .None {
			return .Vulkan
		}
		if need_unrot {
			qwen4_vk_fitq_barrier_bufs(command, {&fb.y})
			unrot_pipe, u_err := qwen4_vk_fitq_batch_ensure_unrotate(ctx, fb)
			if u_err != .None {
				return .Vulkan
			}
			out_target := dst_r
			if out_offset > 0 {
				out_target.offset += u64(out_offset) * size_of(f32)
				out_target.size -= u64(out_offset) * size_of(f32)
			}
			if err := vk.cmd_fitq_unrotate_m(
				command, unrot_pipe, y_r, ref.out_signs_packed, out_target,
				n, rows, scale, accumulate, perm_out.heads, perm_out.stride, perm_out.start,
			); err != .None {
				return .Vulkan
			}
		}
		return .None
	}

	qwen4_vk_fitq_batch_quantize_rows(
		ctx, command, rt, fb, src_r, ref.in_signs_packed, k, rows, ref.rot_in, block_size, perm_in,
	) or_return
	return qwen4_vk_fitq_batch_gemm_packed(
		ctx, command, fb, ref, dst_r, rows, block_size, 0, out_offset, scale, accumulate, perm_out,
	)
}

// qwen4_vk_fitq_batch_alloc_dense sizes the scratch and split-output staging
// buffers for one FITQ batch executor before recording starts.
qwen4_vk_fitq_batch_alloc_dense :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	max_tokens: int,
) -> Qwen4_Vk_Hybrid_Error {
	if executor == nil || executor.fitq_vk == nil || batch == nil || max_tokens <= 0 {
		return .Invalid_Argument
	}
	cfg := &executor.weights.cfg
	width := cfg.embedding_length
	hidden := cfg.hc_count * width
	qk_dim := cfg.head_count * cfg.ssm_state_size
	v_dim := cfg.ssm_time_step_rank * cfg.ssm_state_size
	q_dim := cfg.head_count * cfg.key_length
	idx_q := cfg.indexer_head_count * cfg.indexer_key_length
	idx_k := cfg.indexer_key_length
	ple_in := 2 * cfg.ple.heads_per_ngram * cfg.ple.embedding_length if cfg.ple.embedding_length > 0 else 0
	max_k := max(hidden, max(v_dim, max(q_dim, max(cfg.expert_ff_len, ple_in))))
	max_n := max(hidden, max(2*qk_dim+v_dim, max(2*q_dim, max(2*cfg.expert_ff_len, idx_q+idx_k))))
	if batch.fitq_batch == nil {
		fb, alloc_err := new(Qwen4_Vk_Fitq_Batch, executor.allocator)
		if alloc_err != nil {
			return .Out_Of_Memory
		}
		fb.allocator = executor.allocator
		batch.fitq_batch = fb
	}
	fb := batch.fitq_batch
	qwen4_vk_fitq_batch_alloc_scratch(&executor.ctx, fb, max_tokens, max_k, max_n) or_return
	ensure_buf := proc(ctx: ^vk.Compute_Context, buf: ^vk.Buffer, bytes: u64) -> Qwen4_Vk_Hybrid_Error {
		if bytes == 0 || (buf.handle != 0 && buf.size >= bytes) {
			return .None
		}
		if buf.handle != 0 {
			vk.destroy_buffer(ctx, buf)
		}
		next, err := vk.create_buffer(ctx, bytes, .Device_Local)
		if err != .None {
			return .Vulkan
		}
		buf^ = next
		return .None
	}
	ensure_buf(&executor.ctx, &fb.gdn_qkv, u64(max_tokens) * u64(2*qk_dim+v_dim) * size_of(f32)) or_return
	ensure_buf(&executor.ctx, &fb.gdn_z, u64(max_tokens) * u64(v_dim) * size_of(f32)) or_return
	ensure_buf(&executor.ctx, &fb.idx_qk, u64(max_tokens) * u64(idx_q+idx_k) * size_of(f32)) or_return
	return .None
}

// qwen4_vk_fitq_batch_record_premix records one multi-row HC pre-mix using the
// existing hc_norm/hc_silu/hc_mix/hc_post ops and FITQ down/up projections.
qwen4_vk_fitq_batch_record_premix :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	mixer: Qwen4_Vk_Hybrid_Batch_Mixer,
	down_ref: Qwen4_Vk_Fitq_Ref,
	up_ref: Qwen4_Vk_Fitq_Ref,
	mixed_out: ^vk.Buffer,
	tokens: int,
	inject := false,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	fv := executor.fitq_vk
	fb := batch.fitq_batch
	streams := cfg.hc_count
	width := cfg.embedding_length
	hidden := streams * width
	low := cfg.hc_low_rank
	bs := fv.a8_block_size
	if inject {
		post_idx := mixer.set_index - 1
		qwen4_vk_hybrid_batch_dispatch_hc_fused(executor, command, batch.hc_post[post_idx], 1, tokens)
		vk.cmd_barrier_compute(command)
	}
	norm_op, norm_x, norm_y := qwen4_vk_hybrid_batch_hc_norm_dispatch(streams, tokens)
	qwen4_vk_hybrid_batch_dispatch_hc_op(executor, command, batch.hc_norm[mixer.set_index], norm_op, streams, low, norm_x, norm_y)
	vk.cmd_barrier_compute(command)

	normed_r := vk.Buffer_Range{buffer = &batch.normed_down_b, size = u64(tokens * hidden) * size_of(f32)}
	proj_low_r := vk.Buffer_Range{buffer = &batch.proj_low_b, size = u64(tokens * low) * size_of(f32)}
	qwen4_vk_fitq_batch_project_rows(&executor.ctx, command, &fv.rt, fb, down_ref, normed_r, proj_low_r, tokens, bs) or_return
	if mixer.has_inject && batch.hc_down_inj[mixer.set_index] != 0 {
		batch.gemm_merge_count = 0
		qwen4_vk_hybrid_batch_dispatch_gemm_or_gemv_m(
			executor, batch, command, mixer.down_kernel,
			batch.hc_down_inj[mixer.set_index], streams, hidden, tokens, &batch.inject_b,
		) or_return
		qwen4_vk_hybrid_batch_merge_gemms(batch, command)
	}
	vk.cmd_barrier_compute(command)
	qwen4_vk_hybrid_batch_dispatch_swiglu(executor, command, batch.hc_silu_set, tokens * low)
	vk.cmd_barrier_compute(command)

	gate_r := vk.Buffer_Range{buffer = &batch.gate_b, size = u64(tokens * hidden) * size_of(f32)}
	qwen4_vk_fitq_batch_project_rows(&executor.ctx, command, &fv.rt, fb, up_ref, proj_low_r, gate_r, tokens, bs) or_return
	vk.cmd_barrier_compute(command)

	mix_groups := u32(qwen4_vk_hybrid_batch_ceil(width, 64))
	qwen4_vk_hybrid_batch_dispatch_hc_op(
		executor, command, batch.hc_mix[mixer.set_index],
		5, streams, 1, mix_groups, u32(tokens),
	)
	vk.cmd_barrier_compute(command)
	_ = mixed_out
	return .None
}

// qwen4_vk_fitq_batch_record_ple records multi-row FITQ PLE projections and
// reuses the existing PLE ops (5, 2, 3).
qwen4_vk_fitq_batch_record_ple :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer: int,
	tokens: int,
	snap: ^Qwen4_Vk_Hybrid_Snapshot,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	fv := executor.fitq_vk
	fl := &fv.layers[layer]
	fb := batch.fitq_batch
	bs := fv.a8_block_size
	width := cfg.embedding_length
	hidden := cfg.hc_count * width
	ple_in := 2 * cfg.ple.heads_per_ngram * cfg.ple.embedding_length
	emb_r := vk.Buffer_Range{buffer = &batch.ple_emb_b, size = u64(tokens * ple_in) * size_of(f32)}
	key_r := vk.Buffer_Range{buffer = &batch.ple_key_b, size = u64(tokens * hidden) * size_of(f32)}
	val_r := vk.Buffer_Range{buffer = &batch.ple_val_b, size = u64(tokens * width) * size_of(f32)}
	qwen4_vk_fitq_batch_project_rows(&executor.ctx, command, &fv.rt, fb, fl.ple_key, emb_r, key_r, tokens, bs) or_return
	vk.cmd_barrier_compute(command)
	qwen4_vk_fitq_batch_project_rows(&executor.ctx, command, &fv.rt, fb, fl.ple_value, emb_r, val_r, tokens, bs) or_return
	vk.cmd_barrier_compute(command)
	for operation in ([?]u32{5, 2, 3}) {
		save_prefixes := u32(2) if snap != nil && operation == 2 else u32(0)
		qwen4_vk_hybrid_batch_dispatch_ple_op(executor, command, batch.ple_set[layer], operation, tokens, save_prefixes)
		vk.cmd_barrier_compute(command)
	}
	return .None
}

// qwen4_vk_fitq_batch_record_gdn records multi-row FITQ GDN projections and
// reuses the existing batched GDN walk (ops 0, 1, 2).
qwen4_vk_fitq_batch_record_gdn :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer: int,
	tokens: int,
	snap: ^Qwen4_Vk_Hybrid_Snapshot,
	split_dense: bool = false,
	trunk_submitted: ^bool = nil,
	dense_slot: ^int = nil,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	fv := executor.fitq_vk
	fl := &fv.layers[layer]
	fb := batch.fitq_batch
	layer_data := &executor.layers[layer]
	bs := fv.a8_block_size
	nk := cfg.head_count
	nv := cfg.ssm_time_step_rank
	sd := cfg.ssm_state_size
	qk_dim := nk * sd
	v_dim := nv * sd
	v_per_k := nv / nk
	width := cfg.embedding_length
	qkv_n := 2*qk_dim + v_dim
	row_stride := qkv_n + v_dim

	act_r := vk.Buffer_Range{buffer = &batch.attn_mixed_b, size = u64(tokens * width) * size_of(f32)}
	qkv_r := vk.Buffer_Range{buffer = &fb.gdn_qkv, size = u64(tokens * qkv_n) * size_of(f32)}
	z_r := vk.Buffer_Range{buffer = &fb.gdn_z, size = u64(tokens * v_dim) * size_of(f32)}
	perm_qkv := Qwen4_Vk_Fitq_Perm{heads = u32(nk), stride = u32(v_per_k), start = u32((2 * qk_dim) / 128)}
	perm_v := Qwen4_Vk_Fitq_Perm{heads = u32(nk), stride = u32(v_per_k), start = 0}

	qwen4_vk_fitq_batch_quantize_rows(&executor.ctx, command, &fv.rt, fb, act_r, fl.attn_qkv.in_signs_packed, width, tokens, fl.attn_qkv.rot_in, bs) or_return
	qwen4_vk_fitq_batch_gemm_packed(&executor.ctx, command, fb, fl.attn_qkv, qkv_r, tokens, bs, 0, 0, 1.0, false, perm_qkv) or_return
	vk.cmd_barrier_compute(command)
	qwen4_vk_fitq_batch_gemm_packed(&executor.ctx, command, fb, fl.attn_z, z_r, tokens, bs, 0, 0, 1.0, false, perm_v) or_return
	qwen4_vk_fitq_barrier_bufs(command, {&fb.gdn_qkv, &fb.gdn_z})

	qkv_bytes := u64(qkv_n) * size_of(f32)
	z_bytes := u64(v_dim) * size_of(f32)
	stride_bytes := u64(row_stride) * size_of(f32)
	qkv_copies := make([]vulkan.BufferCopy, tokens, context.temp_allocator)
	z_copies := make([]vulkan.BufferCopy, tokens, context.temp_allocator)
	for t in 0 ..< tokens {
		qkv_copies[t] = vulkan.BufferCopy{
			srcOffset = vulkan.DeviceSize(fb.gdn_qkv.base + u64(t) * qkv_bytes),
			dstOffset = vulkan.DeviceSize(batch.gdn_conv_in_b.base + u64(t) * stride_bytes),
			size      = vulkan.DeviceSize(qkv_bytes),
		}
		z_copies[t] = vulkan.BufferCopy{
			srcOffset = vulkan.DeviceSize(fb.gdn_z.base + u64(t) * z_bytes),
			dstOffset = vulkan.DeviceSize(batch.gdn_conv_in_b.base + u64(t) * stride_bytes + qkv_bytes),
			size      = vulkan.DeviceSize(z_bytes),
		}
	}
	vulkan.CmdCopyBuffer(command.buffer, fb.gdn_qkv.handle, batch.gdn_conv_in_b.handle, u32(tokens), raw_data(qkv_copies))
	vulkan.CmdCopyBuffer(command.buffer, fb.gdn_z.handle, batch.gdn_conv_in_b.handle, u32(tokens), raw_data(z_copies))
	qwen4_vk_fitq_barrier_bufs(command, {&batch.gdn_conv_in_b})

	ts := &layer_data.trunk_sets
	tb := &executor.trunk_buffers
	qwen4_vk_hybrid_batch_project(
		executor, batch, command, layer_data.gdn_beta_kernel,
		batch.proj_beta[layer], ts[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Beta_Alpha)],
		&tb.attn_mixed, &tb.gdn_beta_alpha, &batch.attn_mixed_b, &batch.gdn_beta_b,
		2*nv, width, tokens, layer, .Ssm_Beta_Alpha,
	) or_return
	vk.cmd_barrier_compute(command)
	qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return

	n_qk := u32(nk)
	n_v := u32(nv)
	rec_elems := nv * sd * sd
	state_offset := u32(layer_data.rec_slot * rec_elems)
	pipeline := &batch.gdn_prefill_pipe
	groups := [3][2]u32{{n_qk + n_v, 1}, {4, n_v}, {n_v, (u32(tokens) + 1) / 2}}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, batch.gdn_sets[layer])
	for op in 0 ..< 3 {
		if op > 0 && split_dense {
			qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return
			vk.cmd_bind_pipeline(command, pipeline)
			qwen4_vk_hybrid_bind_set(command, pipeline, batch.gdn_sets[layer])
		}
		params := Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params{
			base = {
				n_qk_heads = n_qk, n_v_heads = n_v, head_dim = u32(sd),
				kernel_size = u32(cfg.ssm_conv_kernel), n_tokens = u32(tokens),
				snapshot_enabled = 0, state_offset = state_offset, eps = cfg.rms_epsilon,
			},
			operation = u32(op), window_start = 0,
		}
		vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
		qwen4_trace_gdn(command, cfg, op, tokens)
		vk.cmd_dispatch(command, groups[op][0], groups[op][1])
		vk.cmd_barrier_compute(command)
	}
	_ = snap
	qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return
	gdn_out_r := vk.Buffer_Range{buffer = &batch.gdn_out_b, size = u64(tokens * v_dim) * size_of(f32)}
	layer_out_r := vk.Buffer_Range{buffer = &batch.layer_out_b, size = u64(tokens * width) * size_of(f32)}
	return qwen4_vk_fitq_batch_project_rows(
		&executor.ctx, command, &fv.rt, fb, fl.ssm_out,
		gdn_out_r, layer_out_r, tokens, bs, 0, 1.0, false, perm_v,
	)
}

// qwen4_vk_fitq_batch_record_qsa records multi-row FITQ Q/K/V/indexer
// projections and reuses the existing QSA RoPE, append, score, select, and
// attention passes.
qwen4_vk_fitq_batch_record_qsa :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	batch: ^Qwen4_Vk_Hybrid_Batch,
	command: ^vk.Command,
	layer: int,
	pos: int,
	tokens: int,
	split_dense: bool = false,
	trunk_submitted: ^bool = nil,
	dense_slot: ^int = nil,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	fv := executor.fitq_vk
	fl := &fv.layers[layer]
	fb := batch.fitq_batch
	layer_data := &executor.layers[layer]
	bind := &executor.trunk_bind
	bs := fv.a8_block_size
	width := cfg.embedding_length
	key_length := cfg.key_length
	kv_dim := cfg.head_count_kv * key_length
	q_dim := cfg.head_count * key_length
	idx_heads := cfg.indexer_head_count
	idx_dim := cfg.indexer_key_length
	idx_q := idx_heads * idx_dim
	kpool := qwen4_state_compress_ratio(cfg)
	if kpool <= 0 {
		return .Unsupported_Weights
	}
	act_r := vk.Buffer_Range{buffer = &batch.attn_mixed_b, size = u64(tokens * width) * size_of(f32)}
	q_r := vk.Buffer_Range{buffer = &batch.q_packed_b, size = u64(tokens * 2 * q_dim) * size_of(f32)}
	k_r := vk.Buffer_Range{buffer = &batch.k_buf_b, size = u64(tokens * kv_dim) * size_of(f32)}
	v_r := vk.Buffer_Range{buffer = &batch.v_buf_b, size = u64(tokens * kv_dim) * size_of(f32)}
	idx_qk_r := vk.Buffer_Range{buffer = &fb.idx_qk, size = u64(tokens * (idx_q + idx_dim)) * size_of(f32)}

	qwen4_vk_fitq_batch_quantize_rows(&executor.ctx, command, &fv.rt, fb, act_r, fl.attn_q.in_signs_packed, width, tokens, fl.attn_q.rot_in, bs) or_return
	qwen4_vk_fitq_batch_gemm_packed(&executor.ctx, command, fb, fl.attn_q, q_r, tokens, bs) or_return
	vk.cmd_barrier_compute(command)
	qwen4_vk_fitq_batch_gemm_packed(&executor.ctx, command, fb, fl.attn_k, k_r, tokens, bs) or_return
	vk.cmd_barrier_compute(command)
	qwen4_vk_fitq_batch_gemm_packed(&executor.ctx, command, fb, fl.attn_v, v_r, tokens, bs) or_return
	vk.cmd_barrier_compute(command)
	qwen4_vk_fitq_batch_gemm_packed(&executor.ctx, command, fb, fl.indexer_qk, idx_qk_r, tokens, bs) or_return
	qwen4_vk_fitq_barrier_bufs(command, {&fb.idx_qk})

	iq_bytes := u64(idx_q) * size_of(f32)
	ik_bytes := u64(idx_dim) * size_of(f32)
	iqk_stride := iq_bytes + ik_bytes
	iq_copies := make([]vulkan.BufferCopy, tokens, context.temp_allocator)
	ik_copies := make([]vulkan.BufferCopy, tokens, context.temp_allocator)
	for t in 0 ..< tokens {
		iq_copies[t] = vulkan.BufferCopy{
			srcOffset = vulkan.DeviceSize(fb.idx_qk.base + u64(t) * iqk_stride),
			dstOffset = vulkan.DeviceSize(batch.idx_q_b.base + u64(t) * iq_bytes),
			size      = vulkan.DeviceSize(iq_bytes),
		}
		ik_copies[t] = vulkan.BufferCopy{
			srcOffset = vulkan.DeviceSize(fb.idx_qk.base + u64(t) * iqk_stride + iq_bytes),
			dstOffset = vulkan.DeviceSize(batch.idx_k_b.base + u64(t) * ik_bytes),
			size      = vulkan.DeviceSize(ik_bytes),
		}
	}
	vulkan.CmdCopyBuffer(command.buffer, fb.idx_qk.handle, batch.idx_q_b.handle, u32(tokens), raw_data(iq_copies))
	vulkan.CmdCopyBuffer(command.buffer, fb.idx_qk.handle, batch.idx_k_b.handle, u32(tokens), raw_data(ik_copies))
	qwen4_vk_fitq_barrier_bufs(command, {&batch.q_packed_b, &batch.k_buf_b, &batch.v_buf_b, &batch.idx_q_b, &batch.idx_k_b})

	append_groups := cfg.head_count + cfg.head_count_kv
	if qwen4_vk_hybrid_qsa_index_bytes(idx_dim) == size_of(u16) {
		append_groups += 1
	} else {
		qwen4_vk_hybrid_cmd_copy_begin(command)
		idx_offset, idx_bytes := qwen4_vk_hybrid_batch_qsa_idx_copy(layer_data.attn_slot, bind.idx_raw_stride, pos, tokens, idx_dim)
		vk.copy_scope("copy.qsa_index")
		qwen4_vk_hybrid_cmd_copy_raw(command, &batch.idx_k_b, 0, &bind.idx_raw, idx_offset, idx_bytes)
		qwen4_vk_hybrid_cmd_copy_end(command, false)
	}
	seq_len := pos + tokens
	pool_total := seq_len / kpool
	new_pools := pool_total - pos / kpool
	params := Qwen4_Vk_Hybrid_Qsa_Params{
		operation   = 0,
		seq_len     = u32(seq_len),
		pos_offset  = u32(pos),
		token_count = u32(tokens),
		max_seq     = u32(bind.max_seq),
		n_head      = u32(cfg.head_count),
		n_head_kv   = u32(cfg.head_count_kv),
		head_dim    = u32(key_length),
		idx_heads   = u32(idx_heads),
		idx_dim     = u32(idx_dim),
		kpool       = u32(kpool),
		top_k       = u32(cpu.QWEN4_QSA_TOP_K),
		pool_top_k  = u32(cpu.QWEN4_QSA_POOL_TOP_K),
		n_rot       = u32(cfg.rope_dim),
		freq_base   = cfg.rope_freq_base,
		eps         = cfg.rms_epsilon,
		scale       = 1.0 / math.sqrt_f32(f32(key_length)),
	}
	qwen4_vk_qsa_rope(command, bind.state, &batch.idx_k_b, &params, batch.max_tokens, layer_data.attn_slot)
	pipeline := &executor.pipelines.qsa
	sparse_needed := seq_len > cpu.QWEN4_QSA_TOP_K
	max_splits := qwen4_vk_hybrid_qsa_decode_splits(min(seq_len, cpu.QWEN4_QSA_TOP_K+kpool-1))
	use_split_attn := tokens <= QWEN4_VK_HYBRID_BATCH_MAX_VERIFY && !QWEN4_VK_F32_KV && key_length == 256 && max_splits > 1
	for operation in 0 ..< 2 {
		params.operation = qwen4_vk_hybrid_batch_qsa_operation_flags(u32(operation), idx_dim)
		groups_x := u32(append_groups) if operation == 0 else u32(idx_heads + new_pools)
		qwen4_vk_hybrid_batch_dispatch_qsa_op(executor, command, pipeline, batch.qsa_set[layer], &params, groups_x, u32(tokens))
		if operation == 0 {
			vk.cmd_barrier_compute_buffers(command, {&batch.q_packed_b, &bind.k_cache, &bind.v_cache, &bind.idx_raw})
		} else {
			vk.cmd_barrier_compute_buffers(command, {&batch.idx_q_b, &bind.idx_pool})
		}
	}
	attn_groups_x, attn_full_op, attn_split_op := qwen4_vk_qsa_dispatch_shape(cfg, key_length, tokens <= QWEN4_VK_HYBRID_BATCH_MAX_VERIFY)
	score_rows := min(tokens, int(batch.score_b.size/size_of(u32))/max(pool_total, 1))
	lane_score := qwen4_vk_qsa_lane_score(idx_heads, idx_dim)
	slice_rows := tokens
	if split_dense && !use_split_attn && batch.qsa_slice_work > 0 {
		qsa_seed := executor.ctx.low_priority ? QWEN4_QSA_SLICE_WORK_LOW : QWEN4_QSA_SLICE_WORK_HIGH
		effective_work := qwen4_vk_hybrid_qsa_effective_slice_work(batch.qsa_slice_work, qsa_seed, pos, tokens)
		slice_rows = qwen4_vk_hybrid_qsa_slice_rows(effective_work, pos, tokens, kpool, lane_score)
		if sparse_needed && !lane_score && pool_total >= QWEN4_QSA_FALLBACK_RANK_SPLIT_POOLS {
			slice_rows = min(slice_rows, QWEN4_QSA_FALLBACK_RANK_MAX_ROWS)
		}
	}
	if sparse_needed {
		slice_rows = min(slice_rows, score_rows)
	}
	split_qsa_stages := split_dense && sparse_needed && pool_total >= QWEN4_QSA_PROACTIVE_SPLIT_POOLS
	qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return
	attn_set := batch.qsa_set[layer]
	if split_dense && !use_split_attn && batch.kv_stage_b.handle != 0 && qwen4_kv_stage_pays(seq_len, tokens) {
		qwen4_kv_record_stage(executor, command, layer, layer_data.attn_slot, seq_len, trunk_submitted, dense_slot) or_return
		attn_set = batch.qsa_stage_set[layer]
	}
	for base := 0; base < tokens; base += slice_rows {
		rows := min(slice_rows, tokens - base)
		params.token_base = u32(base)
		params.slice_rows = u32(rows)
		params.score_row = u32(base)
		if base > 0 {
			qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return
		}
		if sparse_needed && pool_total > 0 {
			params.operation = qwen4_vk_hybrid_batch_qsa_operation_flags(2, idx_dim)
			score_pipeline := pipeline
			groups_x, groups_y := qwen4_vk_hybrid_batch_qsa_op2_grid(&executor.ctx.caps, pool_total, rows, idx_heads, idx_dim)
			if lane_score {
				row_tile := 16 if rows >= 16 else 4
				score_pipeline = &executor.pipelines.qsa_score_prefill if row_tile == 16 else &executor.pipelines.qsa_score
				groups_x, groups_y = qwen4_vk_qsa_lane_score_grid(pool_total, rows, row_tile)
			}
			qwen4_vk_hybrid_batch_dispatch_qsa_op(executor, command, score_pipeline, batch.qsa_set[layer], &params, groups_x, groups_y)
			vk.cmd_barrier_compute_buffers(command, {&batch.score_b})
			if split_qsa_stages {
				qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return
			}
		}
		if sparse_needed {
			params.operation = qwen4_vk_hybrid_batch_qsa_operation_flags(3, idx_dim)
			qwen4_vk_hybrid_batch_dispatch_qsa_op(executor, command, &executor.pipelines.qsa_select, batch.qsa_set[layer], &params, 1, u32(rows))
			if use_split_attn || base+rows < tokens {
				vk.cmd_barrier_compute_buffers(command, {&batch.score_b, &batch.list_b})
			} else {
				vk.cmd_barrier_compute_buffers(command, {&batch.list_b})
			}
			if split_qsa_stages {
				qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return
			}
		}
		if use_split_attn {
			params.operation = qwen4_vk_hybrid_batch_qsa_operation_flags(attn_split_op, idx_dim)
			split_pipeline := &executor.pipelines.qsa_split if attn_split_op == QWEN4_VK_HYBRID_QSA_SPLIT_OP else pipeline
			qwen4_vk_hybrid_batch_dispatch_qsa_op(executor, command, split_pipeline, batch.qsa_set[layer], &params, attn_groups_x, u32(rows), u32(max_splits))
			vk.cmd_barrier_compute_buffers(command, {&batch.score_b})
			params.operation = qwen4_vk_hybrid_batch_qsa_operation_flags(14, idx_dim)
			qwen4_vk_hybrid_batch_dispatch_qsa_op(executor, command, pipeline, batch.qsa_set[layer], &params, u32(cfg.head_count), u32(rows), 4)
			vk.cmd_barrier_compute_buffers(command, {&batch.attn_out_b})
		} else {
			attn_pipeline := pipeline
			if attn_full_op == 10 && executor.pipelines.qsa_prefill.pipeline != 0 {
				attn_pipeline = &executor.pipelines.qsa_prefill
			}
			params.operation = qwen4_vk_hybrid_batch_qsa_operation_flags(attn_full_op, idx_dim)
			qwen4_vk_hybrid_batch_dispatch_qsa_op(executor, command, attn_pipeline, attn_set, &params, attn_groups_x, u32(rows))
			vk.cmd_barrier_compute_buffers(command, {&batch.attn_out_b})
		}
	}
	qwen4_vk_hybrid_batch_split_dense(executor, command, split_dense, trunk_submitted, dense_slot, layer) or_return
	attn_out_r := vk.Buffer_Range{buffer = &batch.attn_out_b, size = u64(tokens * q_dim) * size_of(f32)}
	layer_out_r := vk.Buffer_Range{buffer = &batch.layer_out_b, size = u64(tokens * width) * size_of(f32)}
	return qwen4_vk_fitq_batch_project_rows(
		&executor.ctx, command, &fv.rt, fb, fl.attn_output,
		attn_out_r, layer_out_r, tokens, bs,
	)
}
