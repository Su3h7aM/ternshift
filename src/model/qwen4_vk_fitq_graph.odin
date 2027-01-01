package model

import "core:sync"
import "vendor:vulkan"
import cpu "../cpu"
import quant "../quant"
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
Qwen4_Vk_Fitq_Projection_State :: struct {
	rt:            ^vk.Fitq_Runtime,
	dense_rt:      ^vk.Fitq_Dense_Runtime,
	a8_block_size: int,
	rot_buf:       ^vk.Buffer,
	a_q_buf:       ^vk.Buffer,
	a_scales_buf:  ^vk.Buffer,
	a_sums_buf:    ^vk.Buffer,
	y_buf:         ^vk.Buffer,
}

@(private)
qwen4_vk_fitq_projection_state :: #force_inline proc "contextless" (fv: ^Qwen4_Vk_Fitq) -> Qwen4_Vk_Fitq_Projection_State {
	return {
		rt = &fv.rt,
		dense_rt = &fv.dense_rt,
		a8_block_size = fv.a8_block_size,
		rot_buf = &fv.rot_buf,
		a_q_buf = &fv.a_q_buf,
		a_scales_buf = &fv.a_scales_buf,
		a_sums_buf = &fv.a_sums_buf,
		y_buf = &fv.y_buf,
	}
}

@(private)
qwen4_vk_fitq_record_dense_proj :: proc(
	command: ^vk.Command,
	state: Qwen4_Vk_Fitq_Projection_State,
	ref: Qwen4_Vk_Fitq_Ref,
	src: ^vk.Buffer, src_off: u64,
	dst: ^vk.Buffer, dst_off: u64,
	keep_rotation := false, // only when qwen4_vk_fitq_block_signs has the signs
) -> Qwen4_Vk_Hybrid_Error {
	n := ref.n
	k := ref.k
	bs := quant.fitq_a8_effective_block_size(k, state.a8_block_size)
	nb := k / bs
	src_r := qwen4_vk_fitq_range(src, src_off, u64(k) * size_of(f32))
	dst_r := qwen4_vk_fitq_range(dst, dst_off, u64(n) * size_of(f32))

	if state.dense_rt.ctx != nil && bs == 128 && ref.rot_in == bs && ref.rot_out == bs {
		params := vk.Fitq_Dense_Attention_Out_Params{
			input_dim = k,
			x         = src_r,
			in_signs  = ref.in_signs_packed,
			a_q       = qwen4_vk_fitq_buf_range(state.a_q_buf, k, 1),
			a_scales  = qwen4_vk_fitq_buf_range(state.a_scales_buf, nb, size_of(f32)),
			a_sums    = qwen4_vk_fitq_buf_range(state.a_sums_buf, nb, size_of(i32)),
			x_rot     = qwen4_vk_fitq_buf_range(state.rot_buf, k, size_of(f32)),
			proj      = {
				mat       = qwen4_vk_fitq_dense_matrix(ref),
				plain8    = ref.kind == .Plain8,
				weights   = ref.weights_range,
				scales    = ref.s_row_range,
				raw       = dst_r if keep_rotation else qwen4_vk_fitq_buf_range(state.y_buf, n, size_of(f32)),
				out       = {} if keep_rotation else dst_r,
				out_signs = ref.out_signs_packed,
				scale     = 1.0,
			},
		}
		return .None if vk.cmd_fitq_dense_attention_out(command, state.dense_rt, params) == .None else .Vulkan
	}

	if ref.kind == .Plain8 {
		act_r := src_r
		if ref.rot_in > 1 {
			rot_r := qwen4_vk_fitq_buf_range(state.rot_buf, k, size_of(f32))
			if err := vk.cmd_fitq_rotate_in(command, state.rt, src_r, rot_r, ref.in_signs, k, ref.rot_in); err != .None {
				return .Vulkan
			}
			qwen4_vk_fitq_barrier_bufs(command, {state.rot_buf})
			act_r = rot_r
		}
		y_target := qwen4_vk_fitq_buf_range(state.y_buf, n, size_of(f32)) if ref.rot_out > 1 else dst_r
		if err := vk.cmd_fitq_row_i8_gemv(
			command, state.rt,
			ref.weights_range, ref.s_row_range, act_r, y_target,
			n, k, 0, false,
		); err != .None {
			return .Vulkan
		}
		if ref.rot_out > 1 {
			qwen4_vk_fitq_barrier_bufs(command, {state.y_buf})
			if err := vk.cmd_fitq_rotate_out(command, state.rt, y_target, dst_r, ref.out_signs, n, ref.rot_out); err != .None {
				return .Vulkan
			}
		}
		return .None
	}

	if ref.rot_in <= 1 {
		spec := quant.FITQ_SPECS[ref.code]
		// Unrotated packed matrices execute in A16 (no A8 quantization).
		y_scratch := qwen4_vk_fitq_buf_range(state.y_buf, n, size_of(f32))
		err := vk.cmd_fitq_packed_a16_out(
			command, state.rt, ref.code,
			ref.weights_range, ref.s_row_range, ref.out_signs,
			src_r, dst_r, y_scratch, n, k, ref.rot_out, 1, ref.unit, spec.centre,
		)
		return .None if err == .None else .Vulkan
	}

	aq_r := qwen4_vk_fitq_buf_range(state.a_q_buf, k, 1)
	as_r := qwen4_vk_fitq_buf_range(state.a_scales_buf, nb, size_of(f32))
	am_r := qwen4_vk_fitq_buf_range(state.a_sums_buf, nb, size_of(i32))
	// cmd_fitq_linear selects fused block-128, generic A8-128 or non-128 A8 paths.
	// Fused rotate-quantize reads packed u32 signs; generic rotate_in reads f32 signs.
	err := vk.cmd_fitq_linear(
		command, state.rt, ref.code,
		ref.weights_range, ref.s_row_range, ref.in_signs_packed, ref.in_signs, ref.out_signs,
		src_r, qwen4_vk_fitq_buf_range(state.rot_buf, k, size_of(f32)),
		aq_r, as_r, am_r, dst_r, qwen4_vk_fitq_buf_range(state.y_buf, n, size_of(f32)),
		n, k, state.a8_block_size, ref.rot_in, ref.rot_out, ref.unit, quant.FITQ_SPECS[ref.code].centre,
	)
	return .None if err == .None else .Vulkan
}

@(private)
qwen4_vk_fitq_dense_matrix :: #force_inline proc "contextless" (ref: Qwen4_Vk_Fitq_Ref) -> vk.Fitq_Dense_Matrix {
	return vk.Fitq_Dense_Matrix{
		code    = ref.code,
		n       = ref.n,
		k       = ref.k,
		unit    = ref.unit,
		centre  = quant.FITQ_SPECS[ref.code].centre,
		streams = ref.weights_range,
		s_row   = ref.s_row_range,
	}
}

// qwen4_vk_fitq_block_signs gives the output signs of the last projection of a token
// mixer. Its output keeps the rotation, and the FFN pre-mix removes it. The buffer is
// nil when the projection has another rotation: then the output has none.
@(private)
qwen4_vk_fitq_block_signs :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer: int) -> vk.Buffer_Range {
	fl := &executor.fitq_vk.layers[layer]
	ref := fl.ssm_out if executor.weights.blocks[layer].kind == .Recurrent else fl.attn_output
	bs := quant.fitq_a8_effective_block_size(ref.k, executor.fitq_vk.a8_block_size)
	return ref.out_signs_packed if bs == 128 && ref.rot_in == 128 && ref.rot_out == 128 else {}
}

// qwen4_vk_fitq_mixed_signs gives the input signs of the matrices that read the output
// of a pre-mix: the token mixer of the layer, or its experts.
@(private)
qwen4_vk_fitq_mixed_signs :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer: int, kind: Qwen4_Vk_Hybrid_Hc_Mixer) -> vk.Buffer_Range {
	fv := executor.fitq_vk
	if kind == .Ffn {
		return fv.pool.meta[layer*executor.weights.cfg.expert_count].gu_in_signs
	}
	fl := &fv.layers[layer]
	return fl.attn_qkv.in_signs_packed if executor.weights.blocks[layer].kind == .Recurrent else fl.attn_q.in_signs_packed
}

// qwen4_vk_fitq_record_hc_premix records an HC pre-mix for FITQ layers via
// the fused `vk.cmd_fitq_dense_hc` sequence (packed u32 signs, BF16 norms with
// +1.0 offset, two dispatches).
@(private)
qwen4_vk_fitq_record_hc_premix :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
	layer: int,
	kind: Qwen4_Vk_Hybrid_Hc_Mixer,
	down_ref: Qwen4_Vk_Fitq_Ref,
	up_ref: Qwen4_Vk_Fitq_Ref,
	inject: bool,
	batch: ^Qwen4_Vk_Hybrid_Batch = nil, // the activations of a window of `tokens` rows
	tokens := 1,
) -> Qwen4_Vk_Hybrid_Error {
	cfg := &executor.weights.cfg
	fv := executor.fitq_vk
	fl := &fv.layers[layer]
	layer_data := &executor.layers[layer]
	tb := &executor.trunk_buffers
	streams := cfg.hc_count
	width := cfg.embedding_length
	hidden := streams * width
	low_rank := cfg.hc_low_rank

	norm_r := fl.hc_attn_norm_bf16 if kind == .Attn else fl.hc_ffn_norm_bf16
	inject_idx := int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Attn_Down) if kind == .Attn else int(Qwen4_Vk_Hybrid_Trunk_Weight.Hc_Ffn_Down)
	inject_buf := &layer_data.trunk_weights[inject_idx]
	mixed_buf := &tb.attn_mixed if kind == .Attn else &tb.ffn_mixed

	params := vk.Fitq_Dense_HC_Params{
		tokens         = tokens,
		streams        = streams,
		width          = width,
		low_rank       = low_rank,
		eps            = cfg.rms_epsilon,
		residual       = qwen4_vk_fitq_buf_range(&tb.res_hc, hidden, size_of(f32)),
		norm_weight    = norm_r,
		block_inject   = qwen4_vk_fitq_buf_range(inject_buf, streams * hidden, size_of(u16)),
		down_weights   = down_ref.weights_range,
		down_scales    = down_ref.s_row_range,
		down_in_signs  = down_ref.in_signs_packed,
		down_out_signs = down_ref.out_signs_packed,
		up_weights     = up_ref.weights_range,
		up_scales      = up_ref.s_row_range,
		up_in_signs    = up_ref.in_signs_packed,
		up_out_signs   = up_ref.out_signs_packed,
		injected       = qwen4_vk_fitq_buf_range(&tb.normed_mix, hidden, size_of(f32)),
		down_partials  = {buffer = &fv.hc_partials_buf},
		mixed_out      = qwen4_vk_fitq_buf_range(mixed_buf, width, size_of(f32)),
		inject_logits  = qwen4_vk_fitq_range(&tb.proj, u64(low_rank) * size_of(f32), u64(streams) * size_of(f32)),
	}
	block_output := &executor.buffers.output if kind == .Attn else &tb.layer_out
	fp := &fv.pool
	a8 := [3]^vk.Buffer{&fv.a_q_buf, &fv.a_scales_buf, &fv.a_sums_buf}
	if kind == .Ffn {
		a8 = {&fp.moe_aq_in, &fp.moe_as_in, &fp.moe_am_in}
	}
	if batch != nil {
		fb := batch.fitq_batch
		params.residual = {buffer = &batch.res_b}
		params.injected = {buffer = &batch.normed_mix_b}
		params.down_partials = {buffer = &batch.proj_low_b}
		params.inject_logits = {buffer = &batch.inject_b}
		if kind == .Attn {
			params.mixed_out, block_output = {buffer = &batch.attn_mixed_b}, &batch.moe_layer_b
			a8 = {&fb.a_q, &fb.a_scales, &fb.a_sums}
		} else {
			params.mixed_out, block_output = {buffer = &batch.ffn_mixed_b}, &batch.layer_out_b
			a8 = {&fb.moe_aq_all, &fb.moe_as_all, &fb.moe_am_all}
		}
	}
	if inject {
		params.block_output = {buffer = block_output}
		if kind == .Ffn {
			params.block_signs = qwen4_vk_fitq_block_signs(executor, layer)
		}
	}
	params.next_signs = qwen4_vk_fitq_mixed_signs(executor, layer, kind)
	params.a_q, params.a_scales, params.a_sums = {buffer = a8[0]}, {buffer = a8[1]}, {buffer = a8[2]}
	if err := vk.cmd_fitq_dense_hc(command, &fv.dense_rt, params); err != .None {
		return .Vulkan
	}
	return .None
}

// qwen4_vk_fitq_record_gdn records one Gated DeltaNet mixer for FITQ layers
// using `vk.cmd_fitq_dense_gdn_in` / `_gdn_out` with fused V-head permutation.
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
	v_per_k := nv / nk
	width := cfg.embedding_length
	bs := quant.fitq_a8_effective_block_size(width, fv.a8_block_size)
	nb := width / bs

	qkv_n := fl.attn_qkv.n
	z_n := fl.attn_z.n
	in_params := vk.Fitq_Dense_GDN_In_Params{
		width       = width,
		qk_dim      = qk_dim,
		v_dim       = v_dim,
		num_k_heads = nk,
		v_per_k     = v_per_k,
		head_dim    = sd,
		in_signs    = fl.attn_qkv.in_signs_packed,
		a_q         = qwen4_vk_fitq_buf_range(&fv.a_q_buf, width, 1),
		a_scales    = qwen4_vk_fitq_buf_range(&fv.a_scales_buf, nb, size_of(f32)),
		a_sums      = qwen4_vk_fitq_buf_range(&fv.a_sums_buf, nb, size_of(i32)),
		qkv = {
			mat       = qwen4_vk_fitq_dense_matrix(fl.attn_qkv),
			raw       = qwen4_vk_fitq_buf_range(&fv.y_buf, qkv_n, size_of(f32)),
			out       = qwen4_vk_fitq_buf_range(&tb.gdn_conv_input, qkv_n, size_of(f32)),
			out_signs = fl.attn_qkv.out_signs_packed,
			scale     = 1.0,
		},
		z = {
			mat       = qwen4_vk_fitq_dense_matrix(fl.attn_z),
			raw       = qwen4_vk_fitq_range(&fv.y_buf, u64(qkv_n) * size_of(f32), u64(z_n) * size_of(f32)),
			out       = qwen4_vk_fitq_range(&tb.gdn_conv_input, u64(qkv_n) * size_of(f32), u64(z_n) * size_of(f32)),
			out_signs = fl.attn_z.out_signs_packed,
			scale     = 1.0,
		},
	}
	// Exact ssm_beta_alpha projection, beside the other two.
	if err := qwen4_vk_hybrid_dispatch_gemv(
		executor, command, layer_data.gdn_beta_kernel,
		layer_data.trunk_sets[int(Qwen4_Vk_Hybrid_Trunk_Weight.Gdn_Beta_Alpha)],
		2 * nv, width, 0,
	); err != .None {
		return err
	}
	if err := vk.cmd_fitq_dense_gdn_in(command, &fv.dense_rt, in_params); err != .None {
		return .Vulkan
	}
	qwen4_vk_fitq_barrier_bufs(command, {&tb.gdn_beta_alpha})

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

	nb_v := v_dim / bs
	out_params := vk.Fitq_Dense_GDN_Out_Params{
		width       = width,
		v_dim       = v_dim,
		num_k_heads = nk,
		v_per_k     = v_per_k,
		head_dim    = sd,
		x           = qwen4_vk_fitq_buf_range(&tb.gdn_out, v_dim, size_of(f32)),
		in_signs    = fl.ssm_out.in_signs_packed,
		a_q         = qwen4_vk_fitq_buf_range(&fv.a_q_buf, v_dim, 1),
		a_scales    = qwen4_vk_fitq_buf_range(&fv.a_scales_buf, nb_v, size_of(f32)),
		a_sums      = qwen4_vk_fitq_buf_range(&fv.a_sums_buf, nb_v, size_of(i32)),
		proj = {
			mat       = qwen4_vk_fitq_dense_matrix(fl.ssm_out),
			raw       = qwen4_vk_fitq_buf_range(&tb.layer_out, width, size_of(f32)), // the FFN pre-mix removes the rotation
			out_signs = fl.ssm_out.out_signs_packed,
			scale     = 1.0,
		},
	}
	if err := vk.cmd_fitq_dense_gdn_out(command, &fv.dense_rt, out_params); err != .None {
		return .Vulkan
	}
	return .None
}

// qwen4_vk_fitq_record_qsa_proj records the Q/K/V and indexer QK input
// projections for one full-attention layer via `vk.cmd_fitq_dense_attention_in`.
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
	bs := quant.fitq_a8_effective_block_size(width, fv.a8_block_size)
	nb := width / bs

	off_q := u64(0)
	off_k := off_q + u64(fl.attn_q.n) * size_of(f32)
	off_v := off_k + u64(fl.attn_k.n) * size_of(f32)
	off_idx := off_v + u64(fl.attn_v.n) * size_of(f32)
	projs := [4]vk.Fitq_Dense_Projection{
		{
			mat       = qwen4_vk_fitq_dense_matrix(fl.attn_q),
			raw       = qwen4_vk_fitq_range(&fv.y_buf, off_q, u64(fl.attn_q.n) * size_of(f32)),
			out       = qwen4_vk_fitq_buf_range(&tb.q_packed, fl.attn_q.n, size_of(f32)),
			out_signs = fl.attn_q.out_signs_packed,
			scale     = 1.0,
		},
		{
			mat       = qwen4_vk_fitq_dense_matrix(fl.attn_k),
			raw       = qwen4_vk_fitq_range(&fv.y_buf, off_k, u64(fl.attn_k.n) * size_of(f32)),
			out       = qwen4_vk_fitq_buf_range(&tb.k_buf, fl.attn_k.n, size_of(f32)),
			out_signs = fl.attn_k.out_signs_packed,
			scale     = 1.0,
		},
		{
			mat       = qwen4_vk_fitq_dense_matrix(fl.attn_v),
			raw       = qwen4_vk_fitq_range(&fv.y_buf, off_v, u64(fl.attn_v.n) * size_of(f32)),
			out       = qwen4_vk_fitq_buf_range(&tb.v_buf, fl.attn_v.n, size_of(f32)),
			out_signs = fl.attn_v.out_signs_packed,
			scale     = 1.0,
		},
		{
			mat       = qwen4_vk_fitq_dense_matrix(fl.indexer_qk),
			raw       = qwen4_vk_fitq_range(&fv.y_buf, off_idx, u64(fl.indexer_qk.n) * size_of(f32)),
			out       = qwen4_vk_fitq_buf_range(&fv.y_rot_buf, fl.indexer_qk.n, size_of(f32)),
			out_signs = fl.indexer_qk.out_signs_packed,
			scale     = 1.0,
		},
	}
	params := vk.Fitq_Dense_Attention_In_Params{
		width       = width,
		in_signs    = fl.attn_q.in_signs_packed,
		a_q         = qwen4_vk_fitq_buf_range(&fv.a_q_buf, width, 1),
		a_scales    = qwen4_vk_fitq_buf_range(&fv.a_scales_buf, nb, size_of(f32)),
		a_sums      = qwen4_vk_fitq_buf_range(&fv.a_sums_buf, nb, size_of(i32)),
		projections = projs[:],
	}
	if err := vk.cmd_fitq_dense_attention_in(command, &fv.dense_rt, params); err != .None {
		return .Vulkan
	}

	iq_region := vulkan.BufferCopy{srcOffset = 0, dstOffset = 0, size = vulkan.DeviceSize(u64(idx_q) * size_of(f32))}
	ik_region := vulkan.BufferCopy{srcOffset = vulkan.DeviceSize(u64(idx_q) * size_of(f32)), dstOffset = 0, size = vulkan.DeviceSize(u64(idx_dim) * size_of(f32))}
	qwen4_vk_fitq_barrier_bufs(command, {&fv.y_rot_buf})
	vulkan.CmdCopyBuffer(command.buffer, fv.y_rot_buf.handle, tb.idx_q_buf.handle, 1, &iq_region)
	vulkan.CmdCopyBuffer(command.buffer, fv.y_rot_buf.handle, tb.idx_k_buf.handle, 1, &ik_region)
	qwen4_vk_fitq_barrier_bufs(command, {&tb.idx_q_buf, &tb.idx_k_buf})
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

	if err := qwen4_vk_fitq_record_dense_proj(command, qwen4_vk_fitq_projection_state(fv), fl.ple_key, &tb.ple_emb_buf, 0, &tb.ple_key_buf, 0); err != .None {
		return err
	}
	if err := qwen4_vk_fitq_record_dense_proj(command, qwen4_vk_fitq_projection_state(fv), fl.ple_value, &tb.ple_emb_buf, 0, &tb.ple_val_buf, 0); err != .None {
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
// no unrotation) directly into `tb.logits_buf` via `vk.cmd_fitq_dense_head`.
@(private)
qwen4_vk_fitq_record_lm_head :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor,
	command: ^vk.Command,
) -> Qwen4_Vk_Hybrid_Error {
	fv := executor.fitq_vk
	tb := &executor.trunk_buffers
	if fv.a8_block_size != quant.FITQ_A8_DEFAULT_BLOCK_SIZE || fv.output.kind != .Packed || fv.output.rot_in != 128 {
		// The generic path reads FP32 head rows and quantizes with `a8_block_size`.
		return qwen4_vk_fitq_record_dense_proj(command, qwen4_vk_fitq_projection_state(fv), fv.output, &tb.head_buf, 0, &tb.logits_buf, 0)
	}
	width := fv.output.k
	bs := quant.fitq_a8_effective_block_size(width, fv.a8_block_size)
	nb := width / bs
	params := vk.Fitq_Dense_Head_Params{
		width    = width,
		x        = qwen4_vk_fitq_buf_range(&tb.head_buf, width, size_of(f32)),
		in_signs = fv.output.in_signs_packed,
		a_q      = qwen4_vk_fitq_buf_range(&fv.a_q_buf, width, 1),
		a_scales = qwen4_vk_fitq_buf_range(&fv.a_scales_buf, nb, size_of(f32)),
		a_sums   = qwen4_vk_fitq_buf_range(&fv.a_sums_buf, nb, size_of(i32)),
		proj     = qwen4_vk_fitq_dense_matrix(fv.output),
		out      = qwen4_vk_fitq_buf_range(&tb.logits_buf, fv.output.n, size_of(f32)),
	}
	if err := vk.cmd_fitq_dense_head(command, &fv.dense_rt, params); err != .None {
		return .Vulkan
	}
	return .None
}

// qwen4_vk_fitq_plan_groups are the workgroups of one gate/up and one down matrix.
@(private)
qwen4_vk_fitq_plan_groups :: proc(cfg: ^Qwen4_Config) -> [2]u32 {
	rows := [2]int{2*cfg.expert_ff_len, cfg.embedding_length}
	return {
		u32((rows[0] + vk.FITQ_MOE_PLAN_ROWS_PER_WORKGROUP - 1) / vk.FITQ_MOE_PLAN_ROWS_PER_WORKGROUP),
		u32((rows[1] + vk.FITQ_MOE_PLAN_ROWS_PER_WORKGROUP - 1) / vk.FITQ_MOE_PLAN_ROWS_PER_WORKGROUP),
	}
}

// qwen4_vk_fitq_expert_plan gives the planned routed experts of a layer, for decode
// (one token) and for a verify window. `output` gets one row for each token.
@(private)
qwen4_vk_fitq_expert_plan :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, layer, tokens: int, indirect, output: ^vk.Buffer,
) -> (plan: vk.Fitq_Moe_Plan, scratch: vk.Fitq_Moe_Scratch) {
	cfg := &executor.weights.cfg
	fv := executor.fitq_vk
	fp := &fv.pool
	plan = {
		pipelines = &fv.plan_pipelines, pools = fp.arena_chunks, table = &fp.moe_plan, indirect = indirect,
		top_k = cfg.expert_used_count, tokens = tokens, width = cfg.embedding_length, hidden = cfg.expert_ff_len, block_size = quant.fitq_a8_effective_block_size(cfg.embedding_length, fv.a8_block_size),
		gate_codes = fp.layer_codes[layer][0], down_codes = fp.layer_codes[layer][1],
		gate_up_out_signs = &fp.moe_gu_os, down_in_signs = &fp.moe_dn_is, down_out_signs = &fp.moe_dn_os,
	}
	scratch = {
		a_q_in = {buffer = &fp.moe_aq_in}, a_scales_in = {buffer = &fp.moe_as_in}, a_sums_in = {buffer = &fp.moe_am_in},
		gate_up_out = {buffer = &fp.moe_gu_out},
		a_q_hidden = {buffer = &fp.moe_aq_h}, a_scales_hidden = {buffer = &fp.moe_as_h}, a_sums_hidden = {buffer = &fp.moe_am_h},
		down_out = {buffer = &fp.moe_dn_out},
		output = {buffer = output},
	}
	return
}

// qwen4_vk_fitq_route_params are the parameters of `moe_route_fused_coded`, which
// writes a plan with a class for each matrix code.
@(private)
qwen4_vk_fitq_route_params :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer: int) -> Qwen4_Vk_Decode_Route_Fused_Params {
	cfg := &executor.weights.cfg
	groups := qwen4_vk_fitq_plan_groups(cfg)
	return {
		experts      = u32(cfg.expert_count),
		top_k        = u32(cfg.expert_used_count),
		floor_bits   = transmute(u32)f32(cpu.QWEN4_MOE_RENORM_FLOOR),
		layer        = u32(layer),
		chunks       = vk.FITQ_MOE_PLAN_CLASSES,
		gate_groups  = groups[0],
		down_groups  = groups[1],
	}
}

// qwen4_vk_fitq_shared_staged tells if the shared expert of a layer can go through the
// stages of the routed ones: the model stores and rotates it like them. `signs` has the
// output signs of its gate, and those of its up `up_signs` bits later: each matrix has
// aligned signs, so they do not follow each other.
@(private)
qwen4_vk_fitq_shared_staged :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, layer: int) -> (staged: bool, signs: vk.Buffer_Range, up_signs: int) {
	same_input :: proc(shared, routed: ^Fitq_Entry) -> bool {
		return shared.kind == .Packed && shared.rot_in == routed.rot_in && shared.sign_in_id == routed.sign_in_id
	}
	block := &executor.weights.blocks[layer]
	fl := &executor.fitq_vk.layers[layer]
	bs := executor.fitq_vk.a8_block_size
	gate, up, down := fl.sh_gate, fl.sh_up, fl.sh_down
	first := block.fitq_experts[0].gate_up
	gate_signs, up_range := gate.out_signs_packed, up.out_signs_packed
	staged = bs == 128 && same_input(block.fitq_ffn_gate_shexp, first) && same_input(block.fitq_ffn_up_shexp, first) &&
		gate.kind == .Packed && gate.rot_in == bs && up.rot_in == bs &&
		down.kind == .Packed && gate.rot_out == bs && up.rot_out == bs && down.rot_in == bs && down.rot_out == bs &&
		gate.n == up.n && gate.n == down.k && gate_signs.buffer == up_range.buffer && up_range.offset > gate_signs.offset
	if staged {
		signs = gate_signs
		signs.size = up_range.offset + up_range.size - gate_signs.offset
		up_signs = int(up_range.offset - gate_signs.offset) * 8
	}
	return
}

// qwen4_vk_fitq_record_experts records the planned experts of a layer with the shared
// expert beside them, one barrier after each stage. `expert_outputs` gets one row: the
// weighted sum of the routed experts. The recording holds for all tokens.
@(private)
qwen4_vk_fitq_record_experts :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, command: ^vk.Command, layer: int) -> Qwen4_Vk_Hybrid_Error {
	check :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, err: vk.Vk_Error) -> Qwen4_Vk_Hybrid_Error {
		return .None if err == .None else qwen4_vk_hybrid_vk_failure(executor, err)
	}
	cfg := &executor.weights.cfg
	fv := executor.fitq_vk
	fl := &fv.layers[layer]
	width := cfg.embedding_length
	bs := quant.fitq_a8_effective_block_size(width, fv.a8_block_size)
	input := qwen4_vk_fitq_buf_range(&executor.trunk_buffers.ffn_mixed, width, size_of(f32))
	plan, scratch := qwen4_vk_fitq_expert_plan(executor, layer, 1, &executor.decode_graph.indirect, &executor.buffers.expert_outputs)

	// The shared expert goes through the stages of the routed ones when the model
	// stores and rotates it like them.
	gate, up, down := fl.sh_gate, fl.sh_up, fl.sh_down
	staged, gate_up_signs, up_signs := qwen4_vk_fitq_shared_staged(executor, layer)
	if !staged {
		qwen4_vk_fitq_record_dense_proj(command, qwen4_vk_fitq_projection_state(fv), gate, input.buffer, 0, &executor.buffers.expert_gate, 0) or_return
		vk.cmd_barrier_compute(command)
		qwen4_vk_fitq_record_dense_proj(command, qwen4_vk_fitq_projection_state(fv), up, input.buffer, 0, &executor.buffers.expert_up, 0) or_return
		vk.cmd_barrier_compute(command)
	}
	gemv :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, command: ^vk.Command, ref: Qwen4_Vk_Fitq_Ref, a_q, a_scales, a_sums, out: vk.Buffer_Range) -> Qwen4_Vk_Hybrid_Error {
		fv := executor.fitq_vk
		err := vk.cmd_fitq_gemv_a8(
			command, &fv.rt, ref.code, ref.weights_range, ref.s_row_range, a_q, a_scales, a_sums, out,
			ref.n, ref.k, quant.fitq_a8_effective_block_size(ref.k, fv.a8_block_size), 0, ref.unit, quant.FITQ_SPECS[ref.code].centre,
		)
		return .None if err == .None else qwen4_vk_hybrid_vk_failure(executor, err)
	}
	raw := qwen4_vk_fitq_buf_range(&fv.y_buf, gate.n + up.n, size_of(f32))
	a_q := qwen4_vk_fitq_buf_range(&fv.a_q_buf, down.k, 1)
	a_scales := qwen4_vk_fitq_buf_range(&fv.a_scales_buf, down.k/bs, size_of(f32))
	a_sums := qwen4_vk_fitq_buf_range(&fv.a_sums_buf, down.k/bs, size_of(i32))

	fp := &fv.pool
	// The FFN pre-mix made the quantized input.
	qwen4_vk_hybrid_dispatch_gemv(
		executor, command, Qwen4_Vk_Hybrid_Gemv.F32, executor.decode_graph.shared_sets[layer].bias, 1, width, 0,
	) or_return
	check(executor, vk.cmd_fitq_moe_plan_gate_up(command, &plan, &scratch)) or_return
	if staged {
		half := raw.size / 2
		gemv(executor, command, gate, scratch.a_q_in, scratch.a_scales_in, scratch.a_sums_in, qwen4_vk_fitq_range(raw.buffer, 0, half)) or_return
		gemv(executor, command, up, scratch.a_q_in, scratch.a_scales_in, scratch.a_sums_in, qwen4_vk_fitq_range(raw.buffer, half, half)) or_return
		vk.cmd_barrier_compute_buffers(command, {&fv.y_buf, &fp.moe_gu_out})
	} else {
		vk.cmd_barrier_compute(command)
	}

	check(executor, vk.cmd_fitq_moe_plan_swiglu(command, &plan, &scratch)) or_return
	if staged {
		check(executor, vk.cmd_fitq_swiglu_a8(command, &fv.rt, raw, gate_up_signs, down.in_signs_packed, a_q, a_scales, a_sums, down.k, 1, 1, up_signs = up_signs)) or_return
		// Include `fv.y_buf` for the WAR dependency before the shared down GEMV overwrites it.
		vk.cmd_barrier_buffers(
			command, {&fv.a_q_buf, &fv.a_scales_buf, &fv.a_sums_buf, &fp.moe_aq_h, &fp.moe_as_h, &fp.moe_am_h, &fv.y_buf},
			{.SHADER_READ, .SHADER_WRITE}, {.SHADER_READ, .SHADER_WRITE},
			{.COMPUTE_SHADER}, {.COMPUTE_SHADER},
		)
	} else {
		qwen4_vk_hybrid_dispatch_swiglu(executor, command, cfg.shared_ff_len)
		vk.cmd_barrier_compute(command)
	}

	check(executor, vk.cmd_fitq_moe_plan_down(command, &plan, &scratch)) or_return
	if staged {
		raw = qwen4_vk_fitq_buf_range(&fv.y_buf, down.n, size_of(f32))
		gemv(executor, command, down, a_q, a_scales, a_sums, raw) or_return
		vk.cmd_barrier_compute_buffers(command, {&fv.y_buf, &fp.moe_dn_out})
	} else {
		vk.cmd_barrier_compute(command)
	}

	check(executor, vk.cmd_fitq_moe_plan_combine(command, &plan, &scratch)) or_return
	if staged {
		return check(executor, vk.cmd_fitq_dense_unrotate(
			command, &fv.dense_rt, raw, down.out_signs_packed, qwen4_vk_fitq_buf_range(&executor.buffers.shared_out, down.n, size_of(f32)), down.n,
		))
	}
	return qwen4_vk_fitq_record_dense_proj(command, qwen4_vk_fitq_projection_state(fv), down, &executor.buffers.expert_swiglu, 0, &executor.buffers.shared_out, 0)
}

// qwen4_vk_fitq_window tells if `tokens` rows go through the recorders of plain decode
// with a row count, and not through the prefill projections.
@(private)
qwen4_vk_fitq_window :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, tokens: int) -> bool {
	return executor.fitq_vk != nil && tokens >= 1 && tokens <= vk.FITQ_DENSE_MAX_WINDOW
}

// qwen4_vk_fitq_record_window_project records the projections of a token mixer for a
// window. The pre-mix made the quantized input of the first ones. Projections with one
// input run together, then their unrotations. The last projection keeps its rotation,
// which the FFN pre-mix removes. All other targets are not done here.
@(private)
qwen4_vk_fitq_record_window_project :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, batch: ^Qwen4_Vk_Hybrid_Batch, command: ^vk.Command,
	layer: int, target: Qwen4_LoRA_Target, act, out: ^vk.Buffer, tokens: int,
) -> (done: bool, err: Qwen4_Vk_Hybrid_Error) {
	Output :: struct {
		ref:    Qwen4_Vk_Fitq_Ref,
		out:    ^vk.Buffer,
		first:  int, // column of `out`
		stride: int,
		perm:   Qwen4_Vk_Fitq_Perm,
	}
	stage :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, fb: ^Qwen4_Vk_Fitq_Batch, command: ^vk.Command, outputs: []Output, tokens: int) -> Qwen4_Vk_Hybrid_Error {
		raw :: proc(fb: ^Qwen4_Vk_Fitq_Batch, column, n, tokens: int) -> vk.Buffer_Range {
			return qwen4_vk_fitq_range(&fb.y, u64(column*tokens)*size_of(f32), u64(n*tokens)*size_of(f32))
		}
		ctx := &executor.ctx
		column := 0
		for o in outputs {
			qwen4_vk_fitq_batch_record_gemm(ctx, command, fb, o.ref, raw(fb, column, o.ref.n, tokens), tokens, 0, executor.fitq_vk.a8_block_size) or_return
			column += o.ref.n
		}
		vk.cmd_barrier_compute(command)
		column = 0
		for o in outputs {
			stride := o.stride if o.stride > 0 else o.ref.n
			dst := qwen4_vk_fitq_range(o.out, u64(o.first)*size_of(f32), u64((tokens-1)*stride + o.ref.n)*size_of(f32))
			qwen4_vk_fitq_batch_record_unrotate(ctx, command, fb, o.ref, raw(fb, column, o.ref.n, tokens), dst, tokens, perm = o.perm, out_stride = stride) or_return
			column += o.ref.n
		}
		vk.cmd_barrier_compute(command)
		return .None
	}
	cfg := &executor.weights.cfg
	fv := executor.fitq_vk
	if fv.a8_block_size != quant.FITQ_A8_DEFAULT_BLOCK_SIZE {
		// Window shortcut relies on block-128 dense input, unrotation and permutations.
		return false, .None
	}
	fl := &fv.layers[layer]
	fb := batch.fitq_batch
	heads, per_head := cfg.head_count, cfg.ssm_time_step_rank/cfg.head_count
	v_heads := Qwen4_Vk_Fitq_Perm{heads = u32(heads), stride = u32(per_head)}
	#partial switch target {
	case .Attn_Qkv_Gate:
		if fl.attn_qkv.kind != .Packed || fl.attn_z.kind != .Packed ||
		   fl.attn_qkv.rot_in != 128 || fl.attn_qkv.rot_out != 128 || fl.attn_z.rot_in != 128 || fl.attn_z.rot_out != 128 {
			return false, .None
		}
		row := fl.attn_qkv.n + fl.attn_z.n
		qkv_heads := v_heads
		qkv_heads.start = u32(2*heads*cfg.ssm_state_size/fv.a8_block_size)
		stage(executor, fb, command, {
			{ref = fl.attn_qkv, out = out, stride = row, perm = qkv_heads},
			{ref = fl.attn_z, out = out, first = fl.attn_qkv.n, stride = row, perm = v_heads},
		}, tokens) or_return
		return true, .None
	case .Attn_Q:
		if fl.attn_q.kind != .Packed || fl.attn_k.kind != .Packed || fl.attn_v.kind != .Packed || fl.indexer_qk.kind != .Packed ||
		   fl.attn_q.rot_in != 128 || fl.attn_q.rot_out != 128 || fl.attn_k.rot_in != 128 || fl.attn_k.rot_out != 128 ||
		   fl.attn_v.rot_in != 128 || fl.attn_v.rot_out != 128 || fl.indexer_qk.rot_in != 128 || fl.indexer_qk.rot_out != 128 {
			return false, .None
		}
		stage(executor, fb, command, {
			{ref = fl.attn_q, out = out},
			{ref = fl.attn_k, out = &batch.k_buf_b},
			{ref = fl.attn_v, out = &batch.v_buf_b},
			{ref = fl.indexer_qk, out = &fb.idx_qk},
		}, tokens) or_return
		q, n := cfg.indexer_head_count*cfg.indexer_key_length, fl.indexer_qk.n
		qwen4_vk_fitq_batch_copy_columns(command, &fb.idx_qk, &batch.idx_q_b, tokens, n, 0, q, 0, q)
		qwen4_vk_fitq_batch_copy_columns(command, &fb.idx_qk, &batch.idx_k_b, tokens, n, q, n-q, 0, n-q)
		return true, .None
	case .Attn_K, .Attn_V, .Indexer_Q, .Indexer_K:
		return true, .None // Attn_Q made these rows.
	case .Ssm_Out, .Attn_Output:
		if qwen4_vk_fitq_block_signs(executor, layer).buffer == nil {
			return
		}
		ref := fl.ssm_out if target == .Ssm_Out else fl.attn_output
		src := qwen4_vk_fitq_buf_range(act, tokens*ref.k, size_of(f32))
		dst := qwen4_vk_fitq_buf_range(out, tokens*ref.n, size_of(f32))
		perm := v_heads if target == .Ssm_Out else {}
		if ref.kind == .Plain8 {
			// `rot_out` is 1: the projection must not remove the rotation.
			ref.rot_out = 1
			qwen4_vk_fitq_batch_project_rows(&executor.ctx, command, &fv.rt, fb, ref, src, dst, tokens, fv.a8_block_size, perm_in = perm) or_return
			vk.cmd_barrier_compute(command)
			return true, .None
		}
		if ref.kind != .Packed {
			return false, .None
		}
		values, scales, sums := qwen4_vk_fitq_batch_a8_ranges(fb, ref.k, tokens, 0, fv.a8_block_size)
		if vk_err := vk.cmd_fitq_dense_input(
			command, &fv.dense_rt, src, ref.in_signs_packed, values, scales, sums, ref.k, tokens, int(perm.heads), int(perm.stride),
		); vk_err != .None {
			return false, qwen4_vk_hybrid_vk_failure(executor, vk_err)
		}
		vk.cmd_barrier_compute(command)
		qwen4_vk_fitq_batch_record_gemm(&executor.ctx, command, fb, ref, dst, tokens, 0, fv.a8_block_size) or_return
		vk.cmd_barrier_compute(command)
		return true, .None
	}
	return
}

// qwen4_vk_fitq_record_verify_experts records the planned experts of a verify window with
// the shared expert beside them, in the stages of qwen4_vk_fitq_record_experts.
// `moe_out_b` gets one row for each token.
@(private)
qwen4_vk_fitq_record_verify_experts :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, command: ^vk.Command, layer, tokens: int) -> Qwen4_Vk_Hybrid_Error {
	check :: proc(executor: ^Qwen4_Vk_Hybrid_Executor, err: vk.Vk_Error) -> Qwen4_Vk_Hybrid_Error {
		return .None if err == .None else qwen4_vk_hybrid_vk_failure(executor, err)
	}
	cfg := &executor.weights.cfg
	fv := executor.fitq_vk
	fl := &fv.layers[layer]
	batch := executor.batch
	fb := batch.fitq_batch
	bs := quant.fitq_a8_effective_block_size(cfg.embedding_length, fv.a8_block_size)
	vk.cmd_trace_layer(command, layer)
	plan, scratch := qwen4_vk_fitq_expert_plan(executor, layer, tokens, &batch.verify_graph.indirect, &batch.moe_out_b)
	// The FFN pre-mix made the quantized input.
	scratch.a_q_in, scratch.a_scales_in, scratch.a_sums_in = {buffer = &fb.moe_aq_all}, {buffer = &fb.moe_as_all}, {buffer = &fb.moe_am_all}
	staged, gate_up_signs, up_signs := qwen4_vk_fitq_shared_staged(executor, layer)
	gate, up, down := fl.sh_gate, fl.sh_up, fl.sh_down
	fp := &fv.pool
	half := tokens * gate.n
	if staged {
		// Launch the routed indirect dispatches first so the slowest code classes
		// overlap the smaller shared expert dispatches before the stage barrier.
		check(executor, vk.cmd_fitq_moe_plan_gate_up(command, &plan, &scratch)) or_return
		input := [3]vk.Buffer_Range{scratch.a_q_in, scratch.a_scales_in, scratch.a_sums_in}
		qwen4_vk_hybrid_batch_record_shared_bias(executor, batch, command, layer, tokens) or_return
		for ref, index in ([2]Qwen4_Vk_Fitq_Ref{gate, up}) {
			raw := qwen4_vk_fitq_range(&fb.y, u64(index*half)*size_of(f32), u64(half)*size_of(f32))
			qwen4_vk_fitq_batch_record_gemm(&executor.ctx, command, fb, ref, raw, tokens, 0, bs, input = &input) or_return
		}
		vk.cmd_barrier_compute_buffers(command, {&fb.y, &fp.moe_gu_out})
	} else {
		// Each projection of the shared expert ends with a barrier.
		qwen4_vk_hybrid_batch_record_shared_gate_up(executor, batch, command, layer, tokens, true) or_return
		check(executor, vk.cmd_fitq_moe_plan_gate_up(command, &plan, &scratch)) or_return
		vk.cmd_barrier_compute(command)
	}

	check(executor, vk.cmd_fitq_moe_plan_swiglu(command, &plan, &scratch)) or_return
	if staged {
		values, scales, sums := qwen4_vk_fitq_batch_a8_ranges(fb, down.k, tokens, 0, bs)
		check(executor, vk.cmd_fitq_swiglu_a8(
			command, &fv.rt, qwen4_vk_fitq_buf_range(&fb.y, 2*half, size_of(f32)), gate_up_signs, down.in_signs_packed,
			values, scales, sums, down.k, 1, tokens, up_offset = half, up_signs = up_signs,
		)) or_return
		// Include `fb.y` for the WAR dependency before the shared down GEMM overwrites it.
		vk.cmd_barrier_buffers(
			command, {&fb.a_q, &fb.a_scales, &fb.a_sums, &fp.moe_aq_h, &fp.moe_as_h, &fp.moe_am_h, &fb.y},
			{.SHADER_READ, .SHADER_WRITE}, {.SHADER_READ, .SHADER_WRITE},
			{.COMPUTE_SHADER}, {.COMPUTE_SHADER},
		)
	} else {
		qwen4_vk_hybrid_batch_dispatch_swiglu(executor, command, batch.sh_swiglu_set, tokens*cfg.shared_ff_len)
		vk.cmd_barrier_compute(command)
	}

	check(executor, vk.cmd_fitq_moe_plan_down(command, &plan, &scratch)) or_return
	down_raw := qwen4_vk_fitq_buf_range(&fb.y, tokens*down.n, size_of(f32))
	if staged {
		qwen4_vk_fitq_batch_record_gemm(&executor.ctx, command, fb, down, down_raw, tokens, 0, bs) or_return
		vk.cmd_barrier_compute_buffers(command, {&fb.y, &fp.moe_dn_out})
		check(executor, vk.cmd_fitq_moe_plan_combine(command, &plan, &scratch)) or_return
		return qwen4_vk_fitq_batch_record_unrotate(
			&executor.ctx, command, fb, down, down_raw, qwen4_vk_fitq_buf_range(&batch.combine_shared_b, tokens*down.n, size_of(f32)), tokens,
		)
	}
	qwen4_vk_hybrid_batch_record_shared_down(executor, batch, command, layer, tokens) or_return
	return check(executor, vk.cmd_fitq_moe_plan_combine(command, &plan, &scratch))
}

// qwen4_vk_fitq_account_routes counts the routes of `tokens` tokens and gives the
// missed experts a place in the pool. The caller uploads them with
// qwen4_vk_fitq_pool_flush. `readback` has `stride` words for each layer, the expert
// ids of the window from `ids_first`, and `places` the pool that the GPU planned with.
@(private)
qwen4_vk_fitq_account_routes :: proc(
	executor: ^Qwen4_Vk_Hybrid_Executor, places: [^]i32, readback: []u32, stride, ids_first, tokens, pos: int,
) -> (missed: u64) {
	tracy.zone("qwen4.residency")
	fp := &executor.fitq_vk.pool
	top_k := executor.weights.cfg.expert_used_count
	// First all hits: they must not lose their place to a miss.
	// Hold promo_mu once for the hits pass instead of locking per slot.
	lock_hits := fp.promo_thread != nil
	if lock_hits {
		sync.mutex_lock(&fp.promo_mu)
	}
	for layer in 0 ..< fp.layer_count {
		for id, index in readback[layer*stride + ids_first:][:tokens*top_k] {
			expert := int(id)
			flat := layer*fp.expert_count + expert
			resident := places[flat] >= 0
			residency_record_stat(&fp.residency, layer, expert, u64(pos + index/top_k))
			if resident {
				fp.hits += 1
				if lock_hits && fp.uploaded[flat] && !fp.expert_in_flight[flat] &&
				   fp.expert_chunk[flat] >= 0 && int(fp.expert_chunk[flat]) < len(fp.arena_chunks) {
					fp.expert_in_use_pos[flat] = fp.promo_cur_epoch
					qwen4_vk_fitq_pool_touch(fp, flat)
				}
			} else {
				missed += 1
			}
		}
	}
	if lock_hits {
		sync.mutex_unlock(&fp.promo_mu)
	}
	if !executor.freeze_promotions {
		for layer in 0 ..< fp.layer_count {
			for id in readback[layer*stride + ids_first:][:tokens*top_k] {
				expert := int(id)
				if places[layer*fp.expert_count + expert] < 0 {
					qwen4_vk_fitq_pool_place(fp, layer, expert)
				}
			}
		}
	}
	fp.misses += missed
	return
}
