package model

import "core:math"
import "core:slice"
import "vendor:vulkan"
import quant "../quant"
import tensor "../tensor"
import tracy "../tracy"
import vk "../vk"

@(private)
qwen4_vk_fitq_range :: #force_inline proc "contextless" (buf: ^vk.Buffer, off, size: u64) -> vk.Buffer_Range {
	return vk.Buffer_Range{buffer = buf, offset = off, size = size}
}

@(private)
qwen4_vk_fitq_buf_range :: #force_inline proc "contextless" (buf: ^vk.Buffer, elems: int, elem_size: u64) -> vk.Buffer_Range {
	return vk.Buffer_Range{buffer = buf, offset = 0, size = u64(elems) * elem_size}
}

// qwen4_vk_fitq_cmd_reorder_v_heads copies `nv` head blocks of `elem_bytes`
// bytes from `src+src_off` to `dst+dst_off`, applying either the grouped->tiled
// V-head permutation (`inverse == false`) or its inverse (`inverse == true`).
@(private)
qwen4_vk_fitq_cmd_reorder_v_heads :: proc(
	command: ^vk.Command,
	src: ^vk.Buffer, src_off: u64,
	dst: ^vk.Buffer, dst_off: u64,
	nk, nv: int,
	elem_bytes: u64,
	inverse: bool,
) {
	v_per_k := nv / nk
	regions := make([]vulkan.BufferCopy, nv, context.temp_allocator)
	idx := 0
	for vki in 0 ..< v_per_k {
		for kh in 0 ..< nk {
			grouped := kh * v_per_k + vki
			tiled := vki * nk + kh
			sh := tiled if inverse else grouped
			dh := grouped if inverse else tiled
			regions[idx] = vulkan.BufferCopy{
				srcOffset = vulkan.DeviceSize(src_off + u64(sh) * elem_bytes),
				dstOffset = vulkan.DeviceSize(dst_off + u64(dh) * elem_bytes),
				size      = vulkan.DeviceSize(elem_bytes),
			}
			idx += 1
		}
	}
	vulkan.CmdCopyBuffer(command.buffer, src.handle, dst.handle, u32(nv), raw_data(regions))
}

@(private)
qwen4_vk_fitq_barrier_bufs :: proc(command: ^vk.Command, bufs: []^vk.Buffer) {
	vk.cmd_barrier_buffers(
		command, bufs,
		{.SHADER_WRITE, .TRANSFER_WRITE}, {.SHADER_READ, .TRANSFER_READ},
		{.COMPUTE_SHADER, .TRANSFER}, {.COMPUTE_SHADER, .TRANSFER},
	)
}

// qwen4_vk_fitq_record_dense_proj records one standalone FITQ projection
// (`Packed` or `Plain8`) from `src[src_off:src_off+k]` into `dst[dst_off:dst_off+n]`
// inside `command`.
@(private)
qwen4_vk_fitq_record_dense_proj :: proc(
	command: ^vk.Command,
	fv: ^Qwen4_Vk_Fitq,
	ref: Qwen4_Vk_Fitq_Ref,
	src: ^vk.Buffer, src_off: u64,
	dst: ^vk.Buffer, dst_off: u64,
) -> Qwen4_Vk_Hybrid_Error {
	n := ref.n
	k := ref.k
	bs := fv.a8_block_size
	nb := k / bs
	src_r := qwen4_vk_fitq_range(src, src_off, u64(k) * size_of(f32))
	dst_r := qwen4_vk_fitq_range(dst, dst_off, u64(n) * size_of(f32))

	if ref.kind == .Plain8 {
		act_r := src_r
		if ref.rot_in > 1 {
			rot_r := qwen4_vk_fitq_buf_range(&fv.rot_buf, k, size_of(f32))
			if err := vk.cmd_fitq_rotate_in(command, &fv.rt, src_r, rot_r, ref.in_signs, k, ref.rot_in); err != .None {
				return .Vulkan
			}
			qwen4_vk_fitq_barrier_bufs(command, {&fv.rot_buf})
			act_r = rot_r
		}
		y_target := qwen4_vk_fitq_buf_range(&fv.y_buf, n, size_of(f32)) if ref.rot_out > 1 else dst_r
		if err := vk.cmd_fitq_row_i8_gemv(
			command, &fv.rt,
			ref.weights_range, ref.s_row_range, act_r, y_target,
			n, k, 0, false,
		); err != .None {
			return .Vulkan
		}
		if ref.rot_out > 1 {
			qwen4_vk_fitq_barrier_bufs(command, {&fv.y_buf})
			if err := vk.cmd_fitq_rotate_out(command, &fv.rt, y_target, dst_r, ref.out_signs, n, ref.rot_out); err != .None {
				return .Vulkan
			}
		}
		return .None
	}

	aq_r := qwen4_vk_fitq_buf_range(&fv.a_q_buf, k, 1)
	as_r := qwen4_vk_fitq_buf_range(&fv.a_scales_buf, nb, size_of(f32))
	am_r := qwen4_vk_fitq_buf_range(&fv.a_sums_buf, nb, size_of(i32))
	if ref.rot_in > 1 {
		if err := vk.cmd_fitq_rotate_quantize_a8(command, &fv.rt, src_r, ref.in_signs, aq_r, as_r, am_r, k, 1); err != .None {
			return .Vulkan
		}
	} else {
		if err := vk.cmd_fitq_quantize_a8(command, &fv.rt, src_r, aq_r, as_r, am_r, k, bs); err != .None {
			return .Vulkan
		}
	}
	qwen4_vk_fitq_barrier_bufs(command, {&fv.a_q_buf, &fv.a_scales_buf, &fv.a_sums_buf})
	y_target := qwen4_vk_fitq_buf_range(&fv.y_buf, n, size_of(f32)) if ref.rot_out > 1 else dst_r
	spec := quant.FITQ_SPECS[ref.code]
	if err := vk.cmd_fitq_gemv_a8(
		command, &fv.rt, ref.code,
		ref.weights_range, ref.s_row_range,
		aq_r, as_r, am_r, y_target,
		n, k, bs, 0, ref.unit, spec.centre,
	); err != .None {
		return .Vulkan
	}
	if ref.rot_out > 1 {
		qwen4_vk_fitq_barrier_bufs(command, {&fv.y_buf})
		if err := vk.cmd_fitq_rotate_out(command, &fv.rt, y_target, dst_r, ref.out_signs, n, ref.rot_out); err != .None {
			return .Vulkan
		}
	}
	return .None
}

// qwen4_vk_fitq_record_hc_premix records an HC pre-mix for FITQ layers:
// dual/inject RMSNorm -> plain8 down + exact BF16 inject -> SiLU -> plain8 up -> mix.
@(private)
qwen4_vk_fitq_record_hc_premix :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	sets: Qwen4_Vk_Hybrid_Hc_Sets,
	inject_set: vulkan.DescriptorSet,
	inject_kernel: Qwen4_Vk_Hybrid_Gemv,
	down_ref: Qwen4_Vk_Fitq_Ref,
	up_ref: Qwen4_Vk_Fitq_Ref,
	inject: bool,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	fv := executor.fitq_vk
	tb := &executor.trunk_buffers
	streams := cfg.hc_count
	width := cfg.embedding_length
	hidden := streams * width
	low_rank := cfg.hc_low_rank

	qwen4_vk_hybrid_dispatch_hc(executor, command, sets.norm, QWEN4_VK_HC_INJECT_NORM if inject else QWEN4_VK_HC_DUAL_NORM, u32(low_rank), u32(streams))
	normed := [3]^vk.Buffer{&tb.normed_down, &tb.normed_mix, &tb.res_hc}
	qwen4_vk_hybrid_barrier_compute_buffers(command, normed[:(inject ? 3 : 2)])

	if err := qwen4_vk_fitq_record_dense_proj(command, fv, down_ref, &tb.normed_down, 0, &tb.proj, 0); err != .None {
		return err
	}
	// Exact BF16 block_inject_weight writes into tb.proj[low_rank:low_rank+streams]
	// because its descriptor binds tb.proj at offset low_rank * size_of(f32).
	if err := qwen4_vk_hybrid_dispatch_gemv(executor, command, inject_kernel, inject_set, streams, hidden, 0); err != .None {
		return err
	}
	qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.proj})

	pipeline := &executor.pipelines.swiglu
	params := Qwen4_Vk_Hybrid_SwiGLU_Params{count = u32(low_rank)}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, executor.hc_silu_set)
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	vk.cmd_describe_dispatch(command, cols = u32(low_rank), bytes = u64(low_rank) * 12)
	vk.cmd_dispatch(command, u32((low_rank + 63) / 64))
	qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.proj})

	if err := qwen4_vk_fitq_record_dense_proj(command, fv, up_ref, &tb.proj, 0, &tb.gate, 0); err != .None {
		return err
	}
	qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.gate, &tb.normed_mix, &tb.proj, &tb.res_hc})
	qwen4_vk_hybrid_dispatch_hc(executor, command, sets.mix, 2, 1, u32((width + 63) / 64))
	return .None
}

// qwen4_vk_fitq_record_gdn records one Gated DeltaNet mixer for FITQ layers.
@(private)
qwen4_vk_fitq_record_gdn :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	layer: int,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	fv := executor.fitq_vk
	fl := &fv.layers[layer]
	layer_data := &executor.layers[layer]
	tb := &executor.trunk_buffers
	bind := &executor.trunk_bind
	nk := cfg.head_count
	nv := cfg.ssm_time_step_rank
	sd := cfg.ssm_state_size
	qk_dim := nk * sd
	v_dim := nv * sd
	width := cfg.embedding_length
	bs := fv.a8_block_size
	nb := width / bs

	// Shared input rotation + A8 quantize for qkv and z.
	src_r := qwen4_vk_fitq_buf_range(&tb.attn_mixed, width, size_of(f32))
	aq_r := qwen4_vk_fitq_buf_range(&fv.a_q_buf, width, 1)
	as_r := qwen4_vk_fitq_buf_range(&fv.a_scales_buf, nb, size_of(f32))
	am_r := qwen4_vk_fitq_buf_range(&fv.a_sums_buf, nb, size_of(i32))
	if err := vk.cmd_fitq_rotate_quantize_a8(command, &fv.rt, src_r, fl.attn_qkv.in_signs, aq_r, as_r, am_r, width, 1); err != .None {
		return .Vulkan
	}
	// Run exact ssm_beta_alpha concurrently with rotate+quantize.
	if err := qwen4_vk_hybrid_dispatch_gemv(
		executor, command, layer_data.gdn_beta_kernel,
		layer_data.trunk_sets[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Beta_Alpha)],
		2 * nv, width, 0,
	); err != .None {
		return err
	}
	qwen4_vk_fitq_barrier_bufs(command, {&fv.a_q_buf, &fv.a_scales_buf, &fv.a_sums_buf})

	qkv_n := fl.attn_qkv.n
	z_n := fl.attn_z.n
	y_qkv := qwen4_vk_fitq_buf_range(&fv.y_buf, qkv_n, size_of(f32))
	y_z := qwen4_vk_fitq_range(&fv.y_buf, u64(qkv_n) * size_of(f32), u64(z_n) * size_of(f32))
	if err := vk.cmd_fitq_gemv_a8(
		command, &fv.rt, fl.attn_qkv.code,
		fl.attn_qkv.weights_range, fl.attn_qkv.s_row_range,
		aq_r, as_r, am_r, y_qkv,
		qkv_n, width, bs, 0, fl.attn_qkv.unit, quant.FITQ_SPECS[fl.attn_qkv.code].centre,
	); err != .None {
		return .Vulkan
	}
	if err := vk.cmd_fitq_gemv_a8(
		command, &fv.rt, fl.attn_z.code,
		fl.attn_z.weights_range, fl.attn_z.s_row_range,
		aq_r, as_r, am_r, y_z,
		z_n, width, bs, 0, fl.attn_z.unit, quant.FITQ_SPECS[fl.attn_z.code].centre,
	); err != .None {
		return .Vulkan
	}
	qwen4_vk_fitq_barrier_bufs(command, {&fv.y_buf})

	yr_qkv := qwen4_vk_fitq_buf_range(&fv.y_rot_buf, qkv_n, size_of(f32))
	yr_z := qwen4_vk_fitq_range(&fv.y_rot_buf, u64(qkv_n) * size_of(f32), u64(z_n) * size_of(f32))
	if err := vk.cmd_fitq_rotate_out(command, &fv.rt, y_qkv, yr_qkv, fl.attn_qkv.out_signs, qkv_n, fl.attn_qkv.rot_out); err != .None {
		return .Vulkan
	}
	if err := vk.cmd_fitq_rotate_out(command, &fv.rt, y_z, yr_z, fl.attn_z.out_signs, z_n, fl.attn_z.rot_out); err != .None {
		return .Vulkan
	}
	qwen4_vk_fitq_barrier_bufs(command, {&fv.y_rot_buf})

	// Copy Q, K straight into tb.gdn_conv_input and reorder V and Z heads.
	qk_bytes := u64(2 * qk_dim) * size_of(f32)
	v_bytes := u64(v_dim) * size_of(f32)
	qk_region := vulkan.BufferCopy{srcOffset = 0, dstOffset = 0, size = vulkan.DeviceSize(qk_bytes)}
	vulkan.CmdCopyBuffer(command.buffer, fv.y_rot_buf.handle, tb.gdn_conv_input.handle, 1, &qk_region)
	qwen4_vk_fitq_cmd_reorder_v_heads(command, &fv.y_rot_buf, qk_bytes, &tb.gdn_conv_input, qk_bytes, nk, nv, u64(sd) * size_of(f32), false)
	qwen4_vk_fitq_cmd_reorder_v_heads(command, &fv.y_rot_buf, u64(qkv_n) * size_of(f32), &tb.gdn_conv_input, qk_bytes + v_bytes, nk, nv, u64(sd) * size_of(f32), false)
	qwen4_vk_fitq_barrier_bufs(command, {&tb.gdn_conv_input, &tb.gdn_beta_alpha})

	{
		grid, grid_ok := qwen4_vk_hybrid_gdn_decode_grid(nk, nv, sd)
		if !grid_ok {
			return .Unsupported_Weights
		}
		pipeline := &executor.pipelines.gdn_decode
		params := Qwen4_Vk_Hybrid_Batch_Gdn_Prefill_Params{
			base = {
				n_qk_heads   = u32(nk),
				n_v_heads    = u32(nv),
				head_dim     = u32(sd),
				kernel_size  = u32(cfg.ssm_conv_kernel),
				n_tokens     = 1,
				state_offset = u32(layer_data.rec_slot * nv * sd * sd),
				eps          = cfg.rms_epsilon,
			},
		}
		vk.cmd_bind_pipeline(command, pipeline)
		qwen4_vk_hybrid_bind_set(command, pipeline, layer_data.gdn_set)
		vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
		qwen4_trace_gdn(command, cfg, 0, 1)
		vk.cmd_dispatch(command, grid.conv_groups)
		qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.gdn_conv_input, &bind.conv})

		params.operation = 1
		vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
		qwen4_trace_gdn(command, cfg, 1, 1)
		vk.cmd_dispatch(command, grid.state_x, grid.state_y)
		qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.gdn_out, &bind.recurrent})

		params.operation = 2
		vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
		qwen4_trace_gdn(command, cfg, 2, 1)
		vk.cmd_dispatch(command, grid.norm_groups)
	}
	qwen4_vk_fitq_barrier_bufs(command, {&tb.gdn_out})

	// Inverse V-head reorder before out_proj input rotation.
	qwen4_vk_fitq_cmd_reorder_v_heads(command, &tb.gdn_out, 0, &fv.rot_buf, 0, nk, nv, u64(sd) * size_of(f32), true)
	qwen4_vk_fitq_barrier_bufs(command, {&fv.rot_buf})
	return qwen4_vk_fitq_record_dense_proj(command, fv, fl.ssm_out, &fv.rot_buf, 0, &tb.layer_out, 0)
}

// qwen4_vk_fitq_record_qsa_proj records the Q/K/V and indexer QK input
// projections for one full-attention layer, sharing one input rotation + A8.
@(private)
qwen4_vk_fitq_record_qsa_proj :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	layer: int,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	fv := executor.fitq_vk
	fl := &fv.layers[layer]
	tb := &executor.trunk_buffers
	width := cfg.embedding_length
	idx_heads := cfg.indexer_head_count
	idx_dim := cfg.indexer_key_length
	idx_q := idx_heads * idx_dim
	bs := fv.a8_block_size
	nb := width / bs

	src_r := qwen4_vk_fitq_buf_range(&tb.attn_mixed, width, size_of(f32))
	aq_r := qwen4_vk_fitq_buf_range(&fv.a_q_buf, width, 1)
	as_r := qwen4_vk_fitq_buf_range(&fv.a_scales_buf, nb, size_of(f32))
	am_r := qwen4_vk_fitq_buf_range(&fv.a_sums_buf, nb, size_of(i32))
	if err := vk.cmd_fitq_rotate_quantize_a8(command, &fv.rt, src_r, fl.attn_q.in_signs, aq_r, as_r, am_r, width, 1); err != .None {
		return .Vulkan
	}
	qwen4_vk_fitq_barrier_bufs(command, {&fv.a_q_buf, &fv.a_scales_buf, &fv.a_sums_buf})

	off_q := u64(0)
	off_k := off_q + u64(fl.attn_q.n) * size_of(f32)
	off_v := off_k + u64(fl.attn_k.n) * size_of(f32)
	off_idx := off_v + u64(fl.attn_v.n) * size_of(f32)
	projs := [4]struct {
		ref: Qwen4_Vk_Fitq_Ref,
		off: u64,
		dst: ^vk.Buffer,
	}{
		{fl.attn_q, off_q, &tb.q_packed},
		{fl.attn_k, off_k, &tb.k_buf},
		{fl.attn_v, off_v, &tb.v_buf},
		{fl.indexer_qk, off_idx, &fv.y_rot_buf},
	}
	for p in projs {
		yr := qwen4_vk_fitq_range(&fv.y_buf, p.off, u64(p.ref.n) * size_of(f32))
		if err := vk.cmd_fitq_gemv_a8(
			command, &fv.rt, p.ref.code,
			p.ref.weights_range, p.ref.s_row_range,
			aq_r, as_r, am_r, yr,
			p.ref.n, width, bs, 0, p.ref.unit, quant.FITQ_SPECS[p.ref.code].centre,
		); err != .None {
			return .Vulkan
		}
	}
	qwen4_vk_fitq_barrier_bufs(command, {&fv.y_buf})

	for p in projs {
		yr := qwen4_vk_fitq_range(&fv.y_buf, p.off, u64(p.ref.n) * size_of(f32))
		dr := qwen4_vk_fitq_buf_range(p.dst, p.ref.n, size_of(f32))
		if err := vk.cmd_fitq_rotate_out(command, &fv.rt, yr, dr, p.ref.out_signs, p.ref.n, p.ref.rot_out); err != .None {
			return .Vulkan
		}
	}
	qwen4_vk_fitq_barrier_bufs(command, {&fv.y_rot_buf})

	iq_region := vulkan.BufferCopy{srcOffset = 0, dstOffset = 0, size = vulkan.DeviceSize(u64(idx_q) * size_of(f32))}
	ik_region := vulkan.BufferCopy{srcOffset = vulkan.DeviceSize(u64(idx_q) * size_of(f32)), dstOffset = 0, size = vulkan.DeviceSize(u64(idx_dim) * size_of(f32))}
	vulkan.CmdCopyBuffer(command.buffer, fv.y_rot_buf.handle, tb.idx_q_buf.handle, 1, &iq_region)
	vulkan.CmdCopyBuffer(command.buffer, fv.y_rot_buf.handle, tb.idx_k_buf.handle, 1, &ik_region)
	qwen4_vk_fitq_barrier_bufs(command, {&tb.q_packed, &tb.k_buf, &tb.v_buf, &tb.idx_q_buf, &tb.idx_k_buf})
	return .None
}

// qwen4_vk_fitq_record_ple records the layer-1 PLE projections for FITQ layers.
@(private)
qwen4_vk_fitq_record_ple :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	layer: int,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	fv := executor.fitq_vk
	fl := &fv.layers[layer]
	layer_data := &executor.layers[layer]
	tb := &executor.trunk_buffers
	width := cfg.embedding_length

	if err := qwen4_vk_fitq_record_dense_proj(command, fv, fl.ple_key, &tb.ple_emb_buf, 0, &tb.ple_key_buf, 0); err != .None {
		return err
	}
	if err := qwen4_vk_fitq_record_dense_proj(command, fv, fl.ple_value, &tb.ple_emb_buf, 0, &tb.ple_val_buf, 0); err != .None {
		return err
	}
	qwen4_vk_hybrid_barrier_compute_buffers(command, {&tb.ple_key_buf, &tb.ple_val_buf})
	pipeline := &executor.pipelines.ple
	params := Qwen4_Vk_Hybrid_Ple_Params{
		operation   = 4,
		streams     = u32(cfg.hc_count),
		width       = u32(width),
		kernel_size = u32(cfg.ple.conv_kernel),
		dilation    = u32(cfg.ple.ngram_size),
		tokens      = 1,
		eps         = cfg.rms_epsilon,
	}
	vk.cmd_bind_pipeline(command, pipeline)
	qwen4_vk_hybrid_bind_set(command, pipeline, layer_data.ple_set)
	vk.cmd_push_constants(command, pipeline, &params, u32(size_of(params)))
	vk.cmd_dispatch(command, u32(cfg.hc_count))
	return .None
}

// qwen4_vk_fitq_record_lm_head records the FITQ output projection (`rot_out == 1`,
// no unrotation) directly into `tb.logits_buf`.
@(private)
qwen4_vk_fitq_record_lm_head :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
) -> Qwen4_Vk_Hybrid_Error {
	fv := executor.fitq_vk
	tb := &executor.trunk_buffers
	return qwen4_vk_fitq_record_dense_proj(command, fv, fv.output, &tb.head_buf, 0, &tb.logits_buf, 0)
}

// qwen4_vk_fitq_graph_moe_record records one layer's streamed copies (when
// `!force_cpu`), fused GPU MoE hits, GPU shared expert, optional GPU combine,
// and VRAM-to-VRAM promotions directly into `command`.
@(private)
qwen4_vk_fitq_graph_moe_record :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	state: ^Qwen4_State,
	layer, pos: int,
	force_cpu := false,
) -> (n_misses: int, err: Qwen4_Vk_Hybrid_Error) {
	weights := executor.weights
	cfg := &weights.cfg
	block := &weights.blocks[layer]
	fv := executor.fitq_vk
	fp := &fv.pool
	tb := &executor.trunk_buffers
	s := &state.scratch
	width := cfg.embedding_length
	ff := cfg.expert_ff_len
	top := cfg.expert_used_count

	can_stream := !force_cpu && fp.stream_dev.handle != 0 && fp.stream_stage.handle != 0
	hits: [8]Fitq_Vk_Hit
	n_hits := 0
	n_stream := 0
	stream_eids: [8]int
	stream_bytes: [8]u64
	stream_total: [8]u64
	for slot in 0 ..< top {
		eid := int(executor.selected_ids_host[slot])
		w := executor.selected_weights_host[slot]
		buf, off, em, ok := qwen4_vk_fitq_pool_slot(fp, layer, eid)
		if ok && n_hits < len(hits) {
			_ = residency_record_access(&fp.residency, layer, eid, u64(pos))
			hits[n_hits] = {expert_id = eid, weight = w, buf = buf, slot_off = off, em = em}
			n_hits += 1
			fp.hits += 1
		} else if can_stream && n_hits < len(hits) {
			flat := layer * fp.expert_count + eid
			rec := &fp.records[flat]
			pair := block.fitq_experts[eid]
			em_m := &fp.meta[flat]
			s_off := u64(n_stream) * fp.stream_slot_stride
			dst_slice := (cast([^]u8)fp.stream_stage.mapped)[s_off : s_off + rec.total]
			qwen4_vk_fitq_pack_expert(dst_slice, pair.gate_up, pair.down, em_m)
			hits[n_hits] = {expert_id = eid, weight = w, buf = &fp.stream_dev, slot_off = s_off, em = em_m}
			stream_eids[n_stream] = eid
			stream_bytes[n_stream] = s_off
			stream_total[n_stream] = rec.total
			n_hits += 1
			n_stream += 1
			fp.misses += 1
			fp.streamed += 1
		} else {
			fv.expert_refs[n_misses] = {expert_id = eid, weight = w}
			n_misses += 1
			fp.misses += 1
			fp.cpu_misses += 1
		}
	}

	sh_gate_w := slice.reinterpret([]f32, block.ffn_gate_inp_shexp.data)
	sh_dot: f32 = 0
	for i in 0 ..< width {
		sh_dot += sh_gate_w[i] * s.mixed[i]
	}
	sh_gate := 1.0 / (1.0 + math.exp(-sh_dot))

	if n_stream > 0 {
		regions: [8]vulkan.BufferCopy
		for i in 0 ..< n_stream {
			regions[i] = vulkan.BufferCopy{
				srcOffset = vulkan.DeviceSize(stream_bytes[i]),
				dstOffset = vulkan.DeviceSize(stream_bytes[i]),
				size      = vulkan.DeviceSize(stream_total[i]),
			}
		}
		vulkan.CmdCopyBuffer(command.buffer, fp.stream_stage.handle, fp.stream_dev.handle, u32(n_stream), &regions[0])
		qwen4_vk_fitq_barrier_bufs(command, {&fp.stream_dev})
	}

	w_u := u64(width)
	ff_u := u64(ff)
	if n_hits > 0 {
		tracy.zone("qwen4.vk_fitq_graph_moe_hits", u64(layer))
		gu_os_bytes := (2 * ff) / 8
		dn_is_bytes := ff / 8
		dn_os_bytes := width / 8
		wt_dst := (cast([^]f32)fp.moe_weights.mapped)[:n_hits]
		gu_os_dst := (cast([^]u8)fp.moe_gu_os.mapped)[:n_hits * gu_os_bytes]
		dn_is_dst := (cast([^]u8)fp.moe_dn_is.mapped)[:n_hits * dn_is_bytes]
		dn_os_dst := (cast([^]u8)fp.moe_dn_os.mapped)[:n_hits * dn_os_bytes]

		moe_experts: [8]vk.Fitq_Moe_Expert
		for i in 0 ..< n_hits {
			h := hits[i]
			wt_dst[i] = h.weight
			copy(gu_os_dst[i * gu_os_bytes : (i + 1) * gu_os_bytes], h.em.gu_out_bits[:gu_os_bytes])
			copy(dn_is_dst[i * dn_is_bytes : (i + 1) * dn_is_bytes], h.em.dn_in_bits[:dn_is_bytes])
			copy(dn_os_dst[i * dn_os_bytes : (i + 1) * dn_os_bytes], h.em.dn_out_bits[:dn_os_bytes])
			moe_experts[i] = vk.Fitq_Moe_Expert{
				gate_code    = h.em.gu_code,
				gate_streams = {buffer = h.buf, offset = h.slot_off + h.em.gu_streams_off, size = h.em.gu_streams_size},
				gate_s_row   = {buffer = h.buf, offset = h.slot_off + h.em.gu_srow_off, size = h.em.gu_srow_size},
				gate_unit    = h.em.gu_unit,
				down_code    = h.em.dn_code,
				down_streams = {buffer = h.buf, offset = h.slot_off + h.em.dn_streams_off, size = h.em.dn_streams_size},
				down_s_row   = {buffer = h.buf, offset = h.slot_off + h.em.dn_srow_off, size = h.em.dn_srow_size},
				down_unit    = h.em.dn_unit,
			}
		}

		moe_layer := vk.Fitq_Moe_Layer{
			width             = width,
			hidden            = ff,
			block_size        = fv.a8_block_size,
			experts           = moe_experts[:n_hits],
			has_shared        = false,
			gate_splits       = 1,
			down_splits       = 1,
			gate_up_in_signs  = hits[0].em.gu_in_signs,
			gate_up_out_signs = {buffer = &fp.moe_gu_os, offset = 0, size = u64(n_hits * gu_os_bytes)},
			down_in_signs     = {buffer = &fp.moe_dn_is, offset = 0, size = u64(n_hits * dn_is_bytes)},
			down_out_signs    = {buffer = &fp.moe_dn_os, offset = 0, size = u64(n_hits * dn_os_bytes)},
		}
		nh := u64(n_hits)
		moe_scratch := vk.Fitq_Moe_Scratch{
			x               = {buffer = &tb.ffn_mixed, offset = 0, size = w_u * size_of(f32)},
			a_q_in          = {buffer = &fp.moe_aq_in, offset = 0, size = w_u},
			a_scales_in     = {buffer = &fp.moe_as_in, offset = 0, size = (w_u / 128) * size_of(f32)},
			a_sums_in       = {buffer = &fp.moe_am_in, offset = 0, size = (w_u / 128) * size_of(i32)},
			gate_up_out     = {buffer = &fp.moe_gu_out, offset = 0, size = nh * 2 * ff_u * size_of(f32)},
			a_q_hidden      = {buffer = &fp.moe_aq_h, offset = 0, size = nh * ff_u},
			a_scales_hidden = {buffer = &fp.moe_as_h, offset = 0, size = nh * (ff_u / 128) * size_of(f32)},
			a_sums_hidden   = {buffer = &fp.moe_am_h, offset = 0, size = nh * (ff_u / 128) * size_of(i32)},
			down_out        = {buffer = &fp.moe_dn_out, offset = 0, size = nh * w_u * size_of(f32)},
			route_weights   = {buffer = &fp.moe_weights, offset = 0, size = nh * size_of(f32)},
			shared_gates    = {buffer = &fp.moe_weights, offset = 0, size = size_of(f32)},
			residual        = {buffer = &executor.buffers.expert_outputs, offset = 0, size = w_u * size_of(f32)},
			output          = {buffer = &executor.buffers.expert_outputs, offset = 0, size = w_u * size_of(f32)},
		}

		// Interleave routed + shared expert inside the same compute phases so
		// independent dispatches overlap and share barriers.
		fl := &fv.layers[layer]
		sh_ff := cfg.shared_ff_len
		bs := fv.a8_block_size
		nb := width / bs
		sh_shared := fl.sh_gate.kind == fl.sh_up.kind && fl.sh_gate.rot_in == fl.sh_up.rot_in &&
			fl.sh_gate.in_signs.offset == fl.sh_up.in_signs.offset && fl.sh_gate.in_signs.size == fl.sh_up.in_signs.size
		sh_packed := sh_shared && fl.sh_gate.kind == .Packed
		sh_same_in := sh_packed && fl.sh_gate.rot_in == 128 &&
			fl.sh_gate.in_signs.buffer == hits[0].em.gu_in_signs.buffer &&
			fl.sh_gate.in_signs.offset == hits[0].em.gu_in_signs.offset

		// Phase 1: rotate+a8 input preparation (routed + shared together).
		if rec_err := vk.cmd_fitq_rotate_quantize_a8(
			command, &fv.rt, moe_scratch.x, moe_layer.gate_up_in_signs,
			moe_scratch.a_q_in, moe_scratch.a_scales_in, moe_scratch.a_sums_in,
			width, 1,
		); rec_err != .None {
			return n_misses, qwen4_vk_hybrid_vk_failure(executor, rec_err)
		}
		sh_aq_r := moe_scratch.a_q_in
		sh_as_r := moe_scratch.a_scales_in
		sh_am_r := moe_scratch.a_sums_in
		if sh_packed && !sh_same_in {
			src_r := qwen4_vk_fitq_buf_range(&tb.ffn_mixed, width, size_of(f32))
			sh_aq_r = qwen4_vk_fitq_buf_range(&fv.a_q_buf, width, 1)
			sh_as_r = qwen4_vk_fitq_buf_range(&fv.a_scales_buf, nb, size_of(f32))
			sh_am_r = qwen4_vk_fitq_buf_range(&fv.a_sums_buf, nb, size_of(i32))
			if fl.sh_gate.rot_in > 1 {
				if e := vk.cmd_fitq_rotate_quantize_a8(command, &fv.rt, src_r, fl.sh_gate.in_signs, sh_aq_r, sh_as_r, sh_am_r, width, 1); e != .None {
					return n_misses, .Vulkan
				}
			} else {
				if e := vk.cmd_fitq_quantize_a8(command, &fv.rt, src_r, sh_aq_r, sh_as_r, sh_am_r, width, bs); e != .None {
					return n_misses, .Vulkan
				}
			}
		}
		vk.cmd_barrier_compute(command)

		// Phase 2: routed gate_up + shared gate/up in parallel.
		if rec_err := vk.fitq_moe_record_gate_up(command, &fv.rt, &moe_layer, &moe_scratch, 1); rec_err != .None {
			return n_misses, qwen4_vk_hybrid_vk_failure(executor, rec_err)
		}
		yg_r := qwen4_vk_fitq_buf_range(&fv.y_buf, fl.sh_gate.n, size_of(f32))
		yu_r := qwen4_vk_fitq_range(&fv.y_buf, u64(fl.sh_gate.n) * size_of(f32), u64(fl.sh_up.n) * size_of(f32))
		if sh_packed {
			yg_dst := yg_r if fl.sh_gate.rot_out > 1 else qwen4_vk_fitq_buf_range(&executor.buffers.expert_gate, fl.sh_gate.n, size_of(f32))
			yu_dst := yu_r if fl.sh_up.rot_out > 1 else qwen4_vk_fitq_buf_range(&executor.buffers.expert_up, fl.sh_up.n, size_of(f32))
			if e := vk.cmd_fitq_gemv_a8(command, &fv.rt, fl.sh_gate.code, fl.sh_gate.weights_range, fl.sh_gate.s_row_range, sh_aq_r, sh_as_r, sh_am_r, yg_dst, fl.sh_gate.n, width, bs, 0, fl.sh_gate.unit, quant.FITQ_SPECS[fl.sh_gate.code].centre); e != .None {
				return n_misses, .Vulkan
			}
			if e := vk.cmd_fitq_gemv_a8(command, &fv.rt, fl.sh_up.code, fl.sh_up.weights_range, fl.sh_up.s_row_range, sh_aq_r, sh_as_r, sh_am_r, yu_dst, fl.sh_up.n, width, bs, 0, fl.sh_up.unit, quant.FITQ_SPECS[fl.sh_up.code].centre); e != .None {
				return n_misses, .Vulkan
			}
		}
		vk.cmd_barrier_compute(command)

		// Phase 3: routed swiglu+a8 + shared gate/up rotate_out (if any).
		if rec_err := vk.fitq_moe_record_swiglu(command, &fv.rt, &moe_layer, &moe_scratch, 1); rec_err != .None {
			return n_misses, qwen4_vk_hybrid_vk_failure(executor, rec_err)
		}
		if sh_packed {
			if fl.sh_gate.rot_out > 1 {
				if e := vk.cmd_fitq_rotate_out(command, &fv.rt, yg_r, qwen4_vk_fitq_buf_range(&executor.buffers.expert_gate, fl.sh_gate.n, size_of(f32)), fl.sh_gate.out_signs, fl.sh_gate.n, fl.sh_gate.rot_out); e != .None {
					return n_misses, .Vulkan
				}
			}
			if fl.sh_up.rot_out > 1 {
				if e := vk.cmd_fitq_rotate_out(command, &fv.rt, yu_r, qwen4_vk_fitq_buf_range(&executor.buffers.expert_up, fl.sh_up.n, size_of(f32)), fl.sh_up.out_signs, fl.sh_up.n, fl.sh_up.rot_out); e != .None {
					return n_misses, .Vulkan
				}
			}
		}
		vk.cmd_barrier_compute(command)

		// Phase 4: routed down + shared swiglu in parallel.
		if rec_err := vk.fitq_moe_record_down(command, &fv.rt, &moe_layer, &moe_scratch, 1); rec_err != .None {
			return n_misses, qwen4_vk_hybrid_vk_failure(executor, rec_err)
		}
		if !sh_packed {
			if e := qwen4_vk_fitq_record_dense_proj(command, fv, fl.sh_gate, &tb.ffn_mixed, 0, &executor.buffers.expert_gate, 0); e != .None {
				return n_misses, e
			}
			if e := qwen4_vk_fitq_record_dense_proj(command, fv, fl.sh_up, &tb.ffn_mixed, 0, &executor.buffers.expert_up, 0); e != .None {
				return n_misses, e
			}
			vk.cmd_barrier_compute(command)
		}
		sh_sw_pipe := &executor.pipelines.swiglu
		sh_sw_params := Qwen4_Vk_Hybrid_SwiGLU_Params{count = u32(sh_ff)}
		vk.cmd_bind_pipeline(command, sh_sw_pipe)
		qwen4_vk_hybrid_bind_set(command, sh_sw_pipe, executor.swiglu_set)
		vk.cmd_push_constants(command, sh_sw_pipe, &sh_sw_params, u32(size_of(sh_sw_params)))
		vk.cmd_dispatch(command, u32((sh_ff + 63) / 64))
		vk.cmd_barrier_compute(command)

		// Phase 5: routed combine + shared down in parallel.
		if rec_err := vk.fitq_moe_record_combine(command, &fv.rt, &moe_layer, &moe_scratch, 1, false); rec_err != .None {
			return n_misses, qwen4_vk_hybrid_vk_failure(executor, rec_err)
		}
		if e := qwen4_vk_fitq_record_dense_proj(command, fv, fl.sh_down, &executor.buffers.expert_swiglu, 0, &executor.buffers.shared_out, 0); e != .None {
			return n_misses, e
		}
		vk.cmd_barrier_compute(command)
	} else {
		fl := &fv.layers[layer]
		sh_ff := cfg.shared_ff_len
		if e := qwen4_vk_fitq_record_dense_proj(command, fv, fl.sh_gate, &tb.ffn_mixed, 0, &executor.buffers.expert_gate, 0); e != .None {
			return n_misses, e
		}
		if e := qwen4_vk_fitq_record_dense_proj(command, fv, fl.sh_up, &tb.ffn_mixed, 0, &executor.buffers.expert_up, 0); e != .None {
			return n_misses, e
		}
		vk.cmd_barrier_compute(command)
		sh_sw_pipe := &executor.pipelines.swiglu
		sh_sw_params := Qwen4_Vk_Hybrid_SwiGLU_Params{count = u32(sh_ff)}
		vk.cmd_bind_pipeline(command, sh_sw_pipe)
		qwen4_vk_hybrid_bind_set(command, sh_sw_pipe, executor.swiglu_set)
		vk.cmd_push_constants(command, sh_sw_pipe, &sh_sw_params, u32(size_of(sh_sw_params)))
		vk.cmd_dispatch(command, u32((sh_ff + 63) / 64))
		vk.cmd_barrier_compute(command)
		if e := qwen4_vk_fitq_record_dense_proj(command, fv, fl.sh_down, &executor.buffers.expert_swiglu, 0, &executor.buffers.shared_out, 0); e != .None {
			return n_misses, e
		}
		vk.cmd_barrier_compute(command)
	}

	// Write combine weights; `dispatch_combine` runs at the start of the next
	// layer's dense command buffer (or tail_cmd) so CPU misses can overlap `moe_cmd`.
	(cast([^]f32)executor.buffers.gpu_weights.mapped)[0] = 1.0 if n_hits > 0 else 0.0
	(cast([^]f32)executor.buffers.shared_gate.mapped)[0] = sh_dot
	_ = sh_gate

	if n_stream > 0 {
		promo_recorded := false
		for i in 0 ..< n_stream {
			eid := stream_eids[i]
			flat := layer * fp.expert_count + eid
			if residency_record_access(&fp.residency, layer, eid, u64(pos)) == .Promoted {
				slab := fp.residency.slab_for_expert[flat]
				if slab < 0 || int(slab) >= len(fp.slot_owner) {
					continue
				}
				if old := fp.slot_owner[slab]; old >= 0 && int(old) < len(fp.uploaded) {
					fp.uploaded[old] = false
				}
				rec := &fp.records[flat]
				cls := &fp.residency.pools[rec.class]
				local := int(slab) - cls.first
				slot_off := u64(local) * cls.stride
				if !promo_recorded {
					qwen4_vk_hybrid_barrier_all(command)
					promo_recorded = true
				}
				region := vulkan.BufferCopy{
					srcOffset = vulkan.DeviceSize(stream_bytes[i]),
					dstOffset = vulkan.DeviceSize(slot_off),
					size      = vulkan.DeviceSize(stream_total[i]),
				}
				vulkan.CmdCopyBuffer(command.buffer, fp.stream_dev.handle, fp.pool_bufs[rec.class].handle, 1, &region)
				fp.slot_owner[slab] = i32(flat)
				fp.uploaded[flat] = true
				fp.promotions += 1
			}
		}
	}
	return n_misses, .None
}

// qwen4_vk_fitq_graph_moe_step runs one layer's routed experts (GPU hits via
// `vk.fitq_moe_record_layer` + overlapped CPU AVX2 misses) and the shared
// expert on the GPU, writing the combined layer output into
// `executor.buffers.output`.
@(private)
qwen4_vk_fitq_graph_moe_step :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	state: ^Qwen4_State,
	pool: ^tensor.Thread_Pool,
	layer, pos: int,
) -> Qwen4_Vk_Hybrid_Error {
	weights := executor.weights
	cfg := &weights.cfg
	block := &weights.blocks[layer]
	fv := executor.fitq_vk
	fp := &fv.pool
	ctx := &executor.ctx
	tb := &executor.trunk_buffers
	s := &state.scratch
	width := cfg.embedding_length
	ff := cfg.expert_ff_len
	top := cfg.expert_used_count

	// Partition selected experts (from GPU router) into VRAM hits and misses.
	// When `fp.stream_dev` is available, every miss is streamed into it over
	// PCIe inside this same command buffer and executed by the fused GPU MoE
	// kernel alongside the resident experts (zero CPU misses, zero extra waits).
	can_stream := fp.stream_dev.handle != 0 && fp.stream_stage.handle != 0
	hits: [8]Fitq_Vk_Hit
	n_hits := 0
	n_stream := 0
	n_misses := 0
	stream_eids: [8]int
	stream_bytes: [8]u64
	stream_total: [8]u64
	for slot in 0 ..< top {
		eid := int(executor.selected_ids_host[slot])
		w := executor.selected_weights_host[slot]
		buf, off, em, ok := qwen4_vk_fitq_pool_slot(fp, layer, eid)
		if ok && n_hits < len(hits) {
			_ = residency_record_access(&fp.residency, layer, eid, u64(pos))
			hits[n_hits] = {expert_id = eid, weight = w, buf = buf, slot_off = off, em = em}
			n_hits += 1
			fp.hits += 1
		} else if can_stream && n_hits < len(hits) {
			flat := layer * fp.expert_count + eid
			rec := &fp.records[flat]
			pair := block.fitq_experts[eid]
			em_m := &fp.meta[flat]
			s_off := u64(n_stream) * fp.stream_slot_stride
			dst_slice := (cast([^]u8)fp.stream_stage.mapped)[s_off : s_off + rec.total]
			qwen4_vk_fitq_pack_expert(dst_slice, pair.gate_up, pair.down, em_m)
			hits[n_hits] = {expert_id = eid, weight = w, buf = &fp.stream_dev, slot_off = s_off, em = em_m}
			stream_eids[n_stream] = eid
			stream_bytes[n_stream] = s_off
			stream_total[n_stream] = rec.total
			n_hits += 1
			n_stream += 1
			fp.misses += 1
			fp.streamed += 1
		} else {
			fv.expert_refs[n_misses] = {expert_id = eid, weight = w}
			n_misses += 1
			fp.misses += 1
			fp.cpu_misses += 1
		}
	}

	// Compute shared expert gate scalar on host (1x2048 dot, ~200 ns).
	sh_gate_w := slice.reinterpret([]f32, block.ffn_gate_inp_shexp.data)
	sh_dot: f32 = 0
	for i in 0 ..< width {
		sh_dot += sh_gate_w[i] * s.mixed[i]
	}
	sh_gate := 1.0 / (1.0 + math.exp(-sh_dot))

	// Record streamed copies + MoE hits + shared expert + VRAM-to-VRAM
	// promotions in ONE command buffer.
	moe_slot := &executor.decode_submits[QWEN4_VK_HYBRID_EXPERTS_SLOT]
	moe_slot.layer = layer
	command, begin_err := vk.cmd_begin_reuse(ctx, moe_slot)
	if begin_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, begin_err)
	}
	qwen4_vk_hybrid_host_to_compute(&command)

	if n_stream > 0 {
		regions: [8]vulkan.BufferCopy
		for i in 0 ..< n_stream {
			regions[i] = vulkan.BufferCopy{
				srcOffset = vulkan.DeviceSize(stream_bytes[i]),
				dstOffset = vulkan.DeviceSize(stream_bytes[i]),
				size      = vulkan.DeviceSize(stream_total[i]),
			}
		}
		vulkan.CmdCopyBuffer(command.buffer, fp.stream_stage.handle, fp.stream_dev.handle, u32(n_stream), &regions[0])
		qwen4_vk_fitq_barrier_bufs(&command, {&fp.stream_dev})
	}

	if n_hits > 0 {
		tracy.zone("qwen4.vk_fitq_graph_moe_hits", u64(layer))
		gu_os_bytes := (2 * ff) / 8
		dn_is_bytes := ff / 8
		dn_os_bytes := width / 8
		wt_dst := (cast([^]f32)fp.moe_weights.mapped)[:n_hits]
		gu_os_dst := (cast([^]u8)fp.moe_gu_os.mapped)[:n_hits * gu_os_bytes]
		dn_is_dst := (cast([^]u8)fp.moe_dn_is.mapped)[:n_hits * dn_is_bytes]
		dn_os_dst := (cast([^]u8)fp.moe_dn_os.mapped)[:n_hits * dn_os_bytes]

		moe_experts: [8]vk.Fitq_Moe_Expert
		for i in 0 ..< n_hits {
			h := hits[i]
			wt_dst[i] = h.weight
			copy(gu_os_dst[i * gu_os_bytes : (i + 1) * gu_os_bytes], h.em.gu_out_bits[:gu_os_bytes])
			copy(dn_is_dst[i * dn_is_bytes : (i + 1) * dn_is_bytes], h.em.dn_in_bits[:dn_is_bytes])
			copy(dn_os_dst[i * dn_os_bytes : (i + 1) * dn_os_bytes], h.em.dn_out_bits[:dn_os_bytes])
			moe_experts[i] = vk.Fitq_Moe_Expert{
				gate_code    = h.em.gu_code,
				gate_streams = {buffer = h.buf, offset = h.slot_off + h.em.gu_streams_off, size = h.em.gu_streams_size},
				gate_s_row   = {buffer = h.buf, offset = h.slot_off + h.em.gu_srow_off, size = h.em.gu_srow_size},
				gate_unit    = h.em.gu_unit,
				down_code    = h.em.dn_code,
				down_streams = {buffer = h.buf, offset = h.slot_off + h.em.dn_streams_off, size = h.em.dn_streams_size},
				down_s_row   = {buffer = h.buf, offset = h.slot_off + h.em.dn_srow_off, size = h.em.dn_srow_size},
				down_unit    = h.em.dn_unit,
			}
		}

		moe_layer := vk.Fitq_Moe_Layer{
			width             = width,
			hidden            = ff,
			block_size        = fv.a8_block_size,
			experts           = moe_experts[:n_hits],
			has_shared        = false,
			gate_splits       = 1,
			down_splits       = 1,
			gate_up_in_signs  = hits[0].em.gu_in_signs,
			gate_up_out_signs = {buffer = &fp.moe_gu_os, offset = 0, size = u64(n_hits * gu_os_bytes)},
			down_in_signs     = {buffer = &fp.moe_dn_is, offset = 0, size = u64(n_hits * dn_is_bytes)},
			down_out_signs    = {buffer = &fp.moe_dn_os, offset = 0, size = u64(n_hits * dn_os_bytes)},
		}
		w_u := u64(width)
		ff_u := u64(ff)
		nh := u64(n_hits)
		moe_scratch := vk.Fitq_Moe_Scratch{
			x               = {buffer = &tb.ffn_mixed, offset = 0, size = w_u * size_of(f32)},
			a_q_in          = {buffer = &fp.moe_aq_in, offset = 0, size = w_u},
			a_scales_in     = {buffer = &fp.moe_as_in, offset = 0, size = (w_u / 128) * size_of(f32)},
			a_sums_in       = {buffer = &fp.moe_am_in, offset = 0, size = (w_u / 128) * size_of(i32)},
			gate_up_out     = {buffer = &fp.moe_gu_out, offset = 0, size = nh * 2 * ff_u * size_of(f32)},
			a_q_hidden      = {buffer = &fp.moe_aq_h, offset = 0, size = nh * ff_u},
			a_scales_hidden = {buffer = &fp.moe_as_h, offset = 0, size = nh * (ff_u / 128) * size_of(f32)},
			a_sums_hidden   = {buffer = &fp.moe_am_h, offset = 0, size = nh * (ff_u / 128) * size_of(i32)},
			down_out        = {buffer = &fp.moe_dn_out, offset = 0, size = nh * w_u * size_of(f32)},
			route_weights   = {buffer = &fp.moe_weights, offset = 0, size = nh * size_of(f32)},
			shared_gates    = {buffer = &fp.moe_weights, offset = 0, size = size_of(f32)},
			residual        = {buffer = &fp.moe_out, offset = 0, size = w_u * size_of(f32)},
			output          = {buffer = &fp.moe_out, offset = 0, size = w_u * size_of(f32)},
		}
		if rec_err := vk.fitq_moe_record_layer(&command, &fv.rt, &moe_layer, &moe_scratch, 1, false); rec_err != .None {
			vk.cmd_abandon_reuse(&command)
			return qwen4_vk_hybrid_vk_failure(executor, rec_err)
		}
	}

	// Shared expert on the GPU in the same command buffer (writes executor.buffers.shared_out).
	// Share input rotation (+ A8 quantize for Packed) between sh_gate and sh_up.
	fl := &fv.layers[layer]
	sh_ff := cfg.shared_ff_len
	sh_shared := fl.sh_gate.kind == fl.sh_up.kind && fl.sh_gate.rot_in == fl.sh_up.rot_in &&
		fl.sh_gate.in_signs.offset == fl.sh_up.in_signs.offset && fl.sh_gate.in_signs.size == fl.sh_up.in_signs.size
	if sh_shared && fl.sh_gate.kind == .Packed {
		bs := fv.a8_block_size
		nb := width / bs
		src_r := qwen4_vk_fitq_buf_range(&tb.ffn_mixed, width, size_of(f32))
		aq_r := qwen4_vk_fitq_buf_range(&fv.a_q_buf, width, 1)
		as_r := qwen4_vk_fitq_buf_range(&fv.a_scales_buf, nb, size_of(f32))
		am_r := qwen4_vk_fitq_buf_range(&fv.a_sums_buf, nb, size_of(i32))
		if fl.sh_gate.rot_in > 1 {
			if err := vk.cmd_fitq_rotate_quantize_a8(&command, &fv.rt, src_r, fl.sh_gate.in_signs, aq_r, as_r, am_r, width, 1); err != .None {
				vk.cmd_abandon_reuse(&command)
				return .Vulkan
			}
		} else {
			if err := vk.cmd_fitq_quantize_a8(&command, &fv.rt, src_r, aq_r, as_r, am_r, width, bs); err != .None {
				vk.cmd_abandon_reuse(&command)
				return .Vulkan
			}
		}
		qwen4_vk_fitq_barrier_bufs(&command, {&fv.a_q_buf, &fv.a_scales_buf, &fv.a_sums_buf})
		yg_r := qwen4_vk_fitq_buf_range(&fv.y_buf, fl.sh_gate.n, size_of(f32)) if fl.sh_gate.rot_out > 1 else qwen4_vk_fitq_buf_range(&executor.buffers.expert_gate, fl.sh_gate.n, size_of(f32))
		yu_r := qwen4_vk_fitq_range(&fv.y_buf, u64(fl.sh_gate.n) * size_of(f32), u64(fl.sh_up.n) * size_of(f32)) if fl.sh_up.rot_out > 1 else qwen4_vk_fitq_buf_range(&executor.buffers.expert_up, fl.sh_up.n, size_of(f32))
		if err := vk.cmd_fitq_gemv_a8(&command, &fv.rt, fl.sh_gate.code, fl.sh_gate.weights_range, fl.sh_gate.s_row_range, aq_r, as_r, am_r, yg_r, fl.sh_gate.n, width, bs, 0, fl.sh_gate.unit, quant.FITQ_SPECS[fl.sh_gate.code].centre); err != .None {
			vk.cmd_abandon_reuse(&command)
			return .Vulkan
		}
		if err := vk.cmd_fitq_gemv_a8(&command, &fv.rt, fl.sh_up.code, fl.sh_up.weights_range, fl.sh_up.s_row_range, aq_r, as_r, am_r, yu_r, fl.sh_up.n, width, bs, 0, fl.sh_up.unit, quant.FITQ_SPECS[fl.sh_up.code].centre); err != .None {
			vk.cmd_abandon_reuse(&command)
			return .Vulkan
		}
		if fl.sh_gate.rot_out > 1 || fl.sh_up.rot_out > 1 {
			qwen4_vk_fitq_barrier_bufs(&command, {&fv.y_buf})
		}
		if fl.sh_gate.rot_out > 1 {
			if err := vk.cmd_fitq_rotate_out(&command, &fv.rt, yg_r, qwen4_vk_fitq_buf_range(&executor.buffers.expert_gate, fl.sh_gate.n, size_of(f32)), fl.sh_gate.out_signs, fl.sh_gate.n, fl.sh_gate.rot_out); err != .None {
				vk.cmd_abandon_reuse(&command)
				return .Vulkan
			}
		}
		if fl.sh_up.rot_out > 1 {
			if err := vk.cmd_fitq_rotate_out(&command, &fv.rt, yu_r, qwen4_vk_fitq_buf_range(&executor.buffers.expert_up, fl.sh_up.n, size_of(f32)), fl.sh_up.out_signs, fl.sh_up.n, fl.sh_up.rot_out); err != .None {
				vk.cmd_abandon_reuse(&command)
				return .Vulkan
			}
		}
	} else {
		if err := qwen4_vk_fitq_record_dense_proj(&command, fv, fl.sh_gate, &tb.ffn_mixed, 0, &executor.buffers.expert_gate, 0); err != .None {
			vk.cmd_abandon_reuse(&command)
			return err
		}
		if err := qwen4_vk_fitq_record_dense_proj(&command, fv, fl.sh_up, &tb.ffn_mixed, 0, &executor.buffers.expert_up, 0); err != .None {
			vk.cmd_abandon_reuse(&command)
			return err
		}
	}
	qwen4_vk_hybrid_barrier_compute_buffers(&command, {&executor.buffers.expert_gate, &executor.buffers.expert_up})
	// Reuse existing swiglu pipeline: reads expert_gate + expert_up -> expert_swiglu.
	{
		pipeline := &executor.pipelines.swiglu
		params := Qwen4_Vk_Hybrid_SwiGLU_Params{count = u32(sh_ff)}
		vk.cmd_bind_pipeline(&command, pipeline)
		qwen4_vk_hybrid_bind_set(&command, pipeline, executor.swiglu_set)
		vk.cmd_push_constants(&command, pipeline, &params, u32(size_of(params)))
		vk.cmd_dispatch(&command, u32((sh_ff + 63) / 64))
	}
	qwen4_vk_hybrid_barrier_compute_buffers(&command, {&executor.buffers.expert_swiglu})
	if err := qwen4_vk_fitq_record_dense_proj(&command, fv, fl.sh_down, &executor.buffers.expert_swiglu, 0, &executor.buffers.shared_out, 0); err != .None {
		vk.cmd_abandon_reuse(&command)
		return err
	}
	// Promote hot streamed experts VRAM-to-VRAM inside this same command buffer
	// (zero extra PCIe copy, zero extra submission, zero blocking wait).
	// Safe because `fitq_moe_record_layer` already finished reading pool_bufs
	// before this barrier.
	if n_stream > 0 {
		promo_recorded := false
		for i in 0 ..< n_stream {
			eid := stream_eids[i]
			flat := layer * fp.expert_count + eid
			if residency_record_access(&fp.residency, layer, eid, u64(pos)) == .Promoted {
				slab := fp.residency.slab_for_expert[flat]
				if slab < 0 || int(slab) >= len(fp.slot_owner) {
					continue
				}
				if old := fp.slot_owner[slab]; old >= 0 && int(old) < len(fp.uploaded) {
					fp.uploaded[old] = false
				}
				rec := &fp.records[flat]
				cls := &fp.residency.pools[rec.class]
				local := int(slab) - cls.first
				slot_off := u64(local) * cls.stride
				if !promo_recorded {
					qwen4_vk_hybrid_barrier_all(&command)
					promo_recorded = true
				}
				region := vulkan.BufferCopy{
					srcOffset = vulkan.DeviceSize(stream_bytes[i]),
					dstOffset = vulkan.DeviceSize(slot_off),
					size      = vulkan.DeviceSize(stream_total[i]),
				}
				vulkan.CmdCopyBuffer(command.buffer, fp.stream_dev.handle, fp.pool_bufs[rec.class].handle, 1, &region)
				fp.slot_owner[slab] = i32(flat)
				fp.uploaded[flat] = true
				fp.promotions += 1
			}
		}
	}
	vk.cmd_barrier_host_read(&command)
	if sub_err := vk.cmd_end_and_submit_reuse(ctx, &command, moe_slot); sub_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, sub_err)
	}

	// Overlap CPU AVX2 misses while the GPU executes MoE hits + shared expert.
	if n_misses > 0 {
		tracy.zone("qwen4.vk_fitq_graph_moe_misses", u64(layer))
		qwen4_moe_cpu_run_decode_fitq(s.routed[:width], weights, state, block, s.mixed, fv.expert_refs[:n_misses], pool)
	}

	if wait_err := vk.cmd_wait_reuse(ctx, moe_slot); wait_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, wait_err)
	}

	// Combine GPU hits + shared expert + CPU misses into executor.buffers.output (Host_Visible).
	out_dst := (cast([^]f32)executor.buffers.output.mapped)[:width]
	sh_src := (cast([^]f32)executor.buffers.shared_out.mapped)[:width]
	if n_hits > 0 {
		hits_src := (cast([^]f32)fp.moe_out.mapped)[:width]
		for i in 0 ..< width {
			out_dst[i] = hits_src[i] + sh_gate * sh_src[i]
		}
	} else {
		for i in 0 ..< width {
			out_dst[i] = sh_gate * sh_src[i]
		}
	}
	if n_misses > 0 {
		for i in 0 ..< width {
			out_dst[i] += s.routed[i]
		}
	}

	// Dynamic promotion of missed experts into the variable VRAM slab pool.
	if n_misses > 0 && fp.promo_stage.handle != 0 && len(fp.pack_buf) > 0 {
		for m in 0 ..< n_misses {
			eid := fv.expert_refs[m].expert_id
			flat := layer * fp.expert_count + eid
			if residency_record_access(&fp.residency, layer, eid, u64(pos)) == .Promoted {
				slab := fp.residency.slab_for_expert[flat]
				if slab < 0 || int(slab) >= len(fp.slot_owner) {
					continue
				}
				if old := fp.slot_owner[slab]; old >= 0 && int(old) < len(fp.uploaded) {
					fp.uploaded[old] = false
				}
				rec := &fp.records[flat]
				cls := &fp.residency.pools[rec.class]
				local := int(slab) - cls.first
				slot_off := u64(local) * cls.stride
				pair := block.fitq_experts[eid]
				em := &fp.meta[flat]
				qwen4_vk_fitq_pack_expert(fp.pack_buf[:rec.total], pair.gate_up, pair.down, em)
				if qwen4_vk_fitq_stage_copy(ctx, &fp.pool_bufs[rec.class], &fp.promo_stage, fp.pack_buf[:rec.total], slot_off) == .None {
					fp.slot_owner[slab] = i32(flat)
					fp.uploaded[flat] = true
					fp.promotions += 1
				} else {
					fp.slot_owner[slab] = -1
					fp.uploaded[flat] = false
				}
			}
		}
	}
	return .None
}


@(private)
qwen4_vk_fitq_count_misses :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer: int) -> int {
	fp := &executor.fitq_vk.pool
	top := executor.weights.cfg.expert_used_count
	misses := 0
	for slot in 0 ..< top {
		eid := int(executor.selected_ids_host[slot])
		_, _, _, ok := qwen4_vk_fitq_pool_slot(fp, layer, eid)
		if !ok {
			misses += 1
		}
	}
	return misses
}

@(private)
qwen4_vk_fitq_ensure_dense_cmd :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	layer, pos: int,
) -> Qwen4_Vk_Hybrid_Error {
	fv := executor.fitq_vk
	block := &executor.weights.blocks[layer]
	cacheable := block.kind == .Recurrent && !block.has_ple
	if cacheable && fv.dense_cached[layer] {
		return .None
	}
	slot := &fv.dense_cmds[layer]
	slot.layer = layer
	cmd, err := vk.cmd_begin_reuse(&executor.ctx, slot)
	if err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	qwen4_vk_hybrid_host_to_compute(&cmd)
	if layer == 0 {
		vk.cmd_trace_layer(&cmd, nil)
		qwen4_vk_hybrid_dispatch_hc_fused(executor, &cmd, executor.expand_set, 2)
		vk.cmd_barrier_compute(&cmd)
	} else {
		qwen4_vk_hybrid_barrier_compute_buffers(&cmd, {&executor.buffers.expert_outputs, &executor.buffers.shared_out, &executor.buffers.cpu_partial})
		qwen4_vk_hybrid_dispatch_combine(executor, &cmd, executor.weights.cfg.embedding_length, 1, true) or_return
		qwen4_vk_hybrid_barrier_compute_buffers(&cmd, {&executor.buffers.output, &executor.trunk_buffers.res_hc, &executor.trunk_buffers.proj})
		if block.has_ple {
			qwen4_vk_hybrid_dispatch_hc_fused(executor, &cmd, executor.layers[layer-1].hc_ffn.post, 1)
			vk.cmd_barrier_compute(&cmd)
		}
	}
	inject_attn := layer != 0 && !block.has_ple
	if dense_err := qwen4_vk_hybrid_record_dense_block(executor, &cmd, layer, pos, inject_attn); dense_err != .None {
		vk.cmd_abandon_reuse(&cmd)
		return dense_err
	}
	vk.cmd_barrier_host_read(&cmd)
	if end_err := vk.cmd_end_reuse(&executor.ctx, &cmd, slot); end_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, end_err)
	}
	fv.dense_cached[layer] = cacheable
	return .None
}

@(private)
qwen4_vk_fitq_ensure_tail_cmd :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	hidden: int,
	compute_logits, argmax: bool,
) -> Qwen4_Vk_Hybrid_Error {
	fv := executor.fitq_vk
	if fv.tail_cached && fv.tail_hidden == hidden && fv.tail_logits == compute_logits && fv.tail_argmax == argmax {
		return .None
	}
	slot := &fv.tail_cmd
	slot.layer = len(executor.layers) - 1
	cmd, err := vk.cmd_begin_reuse(&executor.ctx, slot)
	if err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, err)
	}
	qwen4_vk_hybrid_host_to_compute(&cmd)
	qwen4_vk_hybrid_barrier_compute_buffers(&cmd, {&executor.buffers.expert_outputs, &executor.buffers.shared_out, &executor.buffers.cpu_partial})
	qwen4_vk_hybrid_dispatch_combine(executor, &cmd, executor.weights.cfg.embedding_length, 1, true) or_return
	qwen4_vk_hybrid_barrier_compute_buffers(&cmd, {&executor.buffers.output, &executor.trunk_buffers.res_hc, &executor.trunk_buffers.proj})
	qwen4_vk_hybrid_dispatch_hc_fused(executor, &cmd, executor.layers[len(executor.layers)-1].hc_ffn.post, 1)
	vk.cmd_barrier_compute(&cmd)
	if tail_err := qwen4_vk_hybrid_record_decode_tail(executor, &cmd, hidden, compute_logits, argmax); tail_err != .None {
		vk.cmd_abandon_reuse(&cmd)
		return tail_err
	}
	vk.cmd_barrier_host_read(&cmd)
	if end_err := vk.cmd_end_reuse(&executor.ctx, &cmd, slot); end_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, end_err)
	}
	fv.tail_cached = true
	fv.tail_hidden = hidden
	fv.tail_logits = compute_logits
	fv.tail_argmax = argmax
	return .None
}

// qwen4_vk_fitq_graph_decode_persistent runs one FITQ token using persistent
// command buffers for all 30 recurrent dense layers and the tail, chaining
// [moe(L), dense(L+1)] (or [moe(39), tail]) in one vkQueueSubmit per layer.
@(private)
qwen4_vk_fitq_graph_decode_persistent :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	state: ^Qwen4_State,
	pool: ^tensor.Thread_Pool,
	token_id: i32,
	pos: int,
	compute_logits, argmax: bool,
	trunk_submitted: ^bool,
) -> Qwen4_Vk_Hybrid_Error {
	weights := executor.weights
	cfg := &weights.cfg
	fv := executor.fitq_vk
	tb := &executor.trunk_buffers
	width := cfg.embedding_length
	n_layers := cfg.trunk_block_count

	if weights.blocks[0].has_ple {
		qwen4_vk_hybrid_compute_ple_emb(executor, state, token_id) or_return
	}
	qwen4_vk_fitq_ensure_dense_cmd(executor, 0, pos) or_return
	if sub_err := vk.cmd_submit_reuse(&executor.ctx, &fv.dense_cmds[0]); sub_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, sub_err)
	}
	trunk_submitted^ = true
	if wait_err := vk.cmd_wait_reuse(&executor.ctx, &fv.dense_cmds[0]); wait_err != .None {
		return qwen4_vk_hybrid_vk_failure(executor, wait_err)
	}
	copy(state.scratch.mixed[:width], (cast([^]f32)tb.ffn_readback.mapped)[:width])
	if qwen4_router_on_gpu(executor.router_mode) {
		qwen4_vk_hybrid_read_gpu_route(executor)
	}

	cpu_miss_list: [160]struct{layer, eid: int}
	n_cpu_miss_list := 0
	cpu_partial_dirty := true
	for layer in 0 ..< n_layers {
		last := layer + 1 == n_layers
		next_has_ple := !last && weights.blocks[layer+1].has_ple
		if next_has_ple {
			qwen4_vk_hybrid_compute_ple_emb(executor, state, token_id) or_return
		}
		if !last {
			qwen4_vk_fitq_ensure_dense_cmd(executor, layer+1, pos) or_return
		} else {
			qwen4_vk_fitq_ensure_tail_cmd(executor, state.hidden, compute_logits, argmax) or_return
		}

		layer_misses := qwen4_vk_fitq_count_misses(executor, layer)
		use_cpu := layer_misses > 0 && layer_misses <= 4

		fv.moe_cmd.layer = layer
		moe_cmd, m_err := vk.cmd_begin_reuse(&executor.ctx, &fv.moe_cmd)
		if m_err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, m_err)
		}
		qwen4_vk_hybrid_host_to_compute(&moe_cmd)
		n_miss, rec_err := qwen4_vk_fitq_graph_moe_record(executor, &moe_cmd, state, layer, pos, force_cpu = use_cpu)
		if rec_err != .None {
			vk.cmd_abandon_reuse(&moe_cmd)
			return rec_err
		}
		vk.cmd_barrier_compute(&moe_cmd)
		if end_err := vk.cmd_end_reuse(&executor.ctx, &moe_cmd, &fv.moe_cmd); end_err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, end_err)
		}

		next_slot := &fv.tail_cmd if last else &fv.dense_cmds[layer+1]
		if n_miss > 0 {
			for m in 0 ..< n_miss {
				if n_cpu_miss_list < len(cpu_miss_list) {
					cpu_miss_list[n_cpu_miss_list] = {layer = layer, eid = fv.expert_refs[m].expert_id}
					n_cpu_miss_list += 1
				}
			}
			// Submit GPU resident+shared FIRST, then run CPU misses while GPU executes!
			if sub_err := vk.cmd_submit_reuse(&executor.ctx, &fv.moe_cmd); sub_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, sub_err)
			}
			qwen4_moe_cpu_run_decode_fitq(
				state.scratch.routed[:width], weights, state, &weights.blocks[layer],
				state.scratch.mixed, fv.expert_refs[:n_miss], pool,
			)
			copy((cast([^]f32)executor.buffers.cpu_partial.mapped)[:width], state.scratch.routed[:width])
			cpu_partial_dirty = true
			if sub_err := vk.cmd_submit_reuse(&executor.ctx, next_slot); sub_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, sub_err)
			}
		} else {
			if cpu_partial_dirty {
				cp := (cast([^]f32)executor.buffers.cpu_partial.mapped)[:width]
				for &v in cp {
					v = 0
				}
				cpu_partial_dirty = false
			}
			pair := [2]vulkan.CommandBuffer{fv.moe_cmd.buffer, next_slot.buffer}
			if sub_err := vk.cmd_submit_reuse_chain(&executor.ctx, pair[:], next_slot); sub_err != .None {
				return qwen4_vk_hybrid_vk_failure(executor, sub_err)
			}
		}
		if wait_err := vk.cmd_wait_reuse(&executor.ctx, next_slot); wait_err != .None {
			return qwen4_vk_hybrid_vk_failure(executor, wait_err)
		}
		if !last {
			copy(state.scratch.mixed[:width], (cast([^]f32)tb.ffn_readback.mapped)[:width])
			if qwen4_router_on_gpu(executor.router_mode) {
				qwen4_vk_hybrid_read_gpu_route(executor)
			}
		}
	}

	// Record accesses and promote hot CPU misses after the token finishes
	// (GPU is idle, so pool_bufs can be updated without racing in-flight MoE work).
	// Batch up to 8 promotions directly into `fp.stream_stage` and one `moe_cmd` submit
	// to avoid per-expert pack_buf double-copy and synchronous round trips.
	fp := &fv.pool
	if n_cpu_miss_list > 0 && fp.stream_stage.handle != 0 && fp.stream_slot_stride > 0 {
		max_batch := min(8, int(fp.stream_stage.size / fp.stream_slot_stride))
		batch_dst_buf: [8]^vk.Buffer
		batch_dst_off: [8]u64
		batch_src_off: [8]u64
		batch_size:    [8]u64
		batch_slab:    [8]i32
		batch_flat:    [8]i32
		n_batch := 0

		flush_promo_batch :: proc(
			ctx: ^vk.Compute_Context,
			fv: ^Qwen4_Vk_Fitq,
			fp: ^Qwen4_Vk_Fitq_Pool,
			batch_dst_buf: []^vk.Buffer,
			batch_dst_off: []u64,
			batch_src_off: []u64,
			batch_size:    []u64,
			batch_slab:    []i32,
			batch_flat:    []i32,
			n: int,
		) {
			if n <= 0 {
				return
			}
			cmd, b_err := vk.cmd_begin_reuse(ctx, &fv.moe_cmd)
			if b_err != .None {
				for i in 0 ..< n {
					fp.slot_owner[batch_slab[i]] = -1
					fp.uploaded[batch_flat[i]] = false
				}
				return
			}
			for i in 0 ..< n {
				region := vulkan.BufferCopy{
					srcOffset = vulkan.DeviceSize(batch_src_off[i]),
					dstOffset = vulkan.DeviceSize(batch_dst_off[i]),
					size      = vulkan.DeviceSize(batch_size[i]),
				}
				vulkan.CmdCopyBuffer(cmd.buffer, fp.stream_stage.handle, batch_dst_buf[i].handle, 1, &region)
			}
			if sub_err := vk.cmd_end_and_submit_reuse_sync(ctx, &cmd, &fv.moe_cmd); sub_err != .None {
				for i in 0 ..< n {
					fp.slot_owner[batch_slab[i]] = -1
					fp.uploaded[batch_flat[i]] = false
				}
				return
			}
			if vk.cmd_wait_reuse(ctx, &fv.moe_cmd) != .None {
				for i in 0 ..< n {
					fp.slot_owner[batch_slab[i]] = -1
					fp.uploaded[batch_flat[i]] = false
				}
				return
			}
			for i in 0 ..< n {
				fp.slot_owner[batch_slab[i]] = batch_flat[i]
				fp.uploaded[batch_flat[i]] = true
				fp.promotions += 1
			}
		}

		for item in cpu_miss_list[:n_cpu_miss_list] {
			flat := item.layer * fp.expert_count + item.eid
			if residency_record_access(&fp.residency, item.layer, item.eid, u64(pos)) == .Promoted {
				slab := fp.residency.slab_for_expert[flat]
				if slab < 0 || int(slab) >= len(fp.slot_owner) {
					continue
				}
				// If this slab is already queued in the current batch, flush first
				// so copies preserve eviction order.
				for i in 0 ..< n_batch {
					if batch_slab[i] == slab {
						flush_promo_batch(&executor.ctx, fv, fp, batch_dst_buf[:], batch_dst_off[:], batch_src_off[:], batch_size[:], batch_slab[:], batch_flat[:], n_batch)
						n_batch = 0
						break
					}
				}
				if old := fp.slot_owner[slab]; old >= 0 && int(old) < len(fp.uploaded) {
					fp.uploaded[old] = false
				}
				rec := &fp.records[flat]
				cls := &fp.residency.pools[rec.class]
				local := int(slab) - cls.first
				slot_off := u64(local) * cls.stride
				pair := weights.blocks[item.layer].fitq_experts[item.eid]
				em := &fp.meta[flat]
				s_off := u64(n_batch) * fp.stream_slot_stride
				dst_slice := (cast([^]u8)fp.stream_stage.mapped)[s_off : s_off + rec.total]
				qwen4_vk_fitq_pack_expert(dst_slice, pair.gate_up, pair.down, em)
				batch_dst_buf[n_batch] = &fp.pool_bufs[rec.class]
				batch_dst_off[n_batch] = slot_off
				batch_src_off[n_batch] = s_off
				batch_size[n_batch] = rec.total
				batch_slab[n_batch] = slab
				batch_flat[n_batch] = i32(flat)
				n_batch += 1
				if n_batch >= max_batch {
					flush_promo_batch(&executor.ctx, fv, fp, batch_dst_buf[:], batch_dst_off[:], batch_src_off[:], batch_size[:], batch_slab[:], batch_flat[:], n_batch)
					n_batch = 0
				}
			}
		}
		if n_batch > 0 {
			flush_promo_batch(&executor.ctx, fv, fp, batch_dst_buf[:], batch_dst_off[:], batch_src_off[:], batch_size[:], batch_slab[:], batch_flat[:], n_batch)
		}
	}
	return .None
}
