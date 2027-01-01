package model

import "core:math"
import "core:simd"
import cpu "../cpu"
import quant "../quant"
import tensor "../tensor"
import tracy "../tracy"
import vk "../vk"

// qwen4_f32_tensor borrows an F32 tensor payload as float words. The loader only
// accepts F32 for the norm, gate and scale tensors this is used on, so a
// mismatch is a programming error rather than a runtime condition.
@(private)
qwen4_f32_tensor :: proc(view: Tensor_View) -> []f32 {
	values, ok := tensor_view_f32(view)
	ensure(ok, "Qwen4 tensor must be F32")
	return values
}

// qwen4_mat_weight views a tensor as a row-major weight matrix.
@(private)
qwen4_mat_weight :: proc(view: Tensor_View) -> cpu.Mat_Weight {
	return {data = view.data, dtype = view.dtype, rows = view.rows, cols = view.cols}
}

// qwen4_project_vec runs one matrix-vector projection and adds any active LoRA
// delta for that base tensor.
@(private)
qwen4_project_vec :: proc(
	weights: ^Qwen4_Weights,
	dst: []f32,
	view: Tensor_View,
	src: []f32,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
) {
	cpu.mat_vec(dst, qwen4_mat_weight(view), src, scratch, pool)
	lora_apply_view(weights.lora, dst, src, view, 1)
}

// qwen4_router_logits runs the MoE router projection for `tokens` rows and adds
// any active router LoRA delta in FP32 before the caller's softmax/top-k. The
// base router can use a stored quantized payload, but router LoRA always works
// from the materialized F32 logits instead of a fused quantized router path.
@(private)
qwen4_router_logits :: proc(
	weights: ^Qwen4_Weights,
	logits: []f32,
	block: ^Qwen4_Block_Weights,
	input: []f32,
	tokens: int,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	mat_scratch: ^cpu.Scratch = nil,
) -> bool {
	gate := block.ffn_gate_inp
	if tokens < 0 || gate.rows <= 0 || gate.cols <= 0 || gate.data == nil ||
	   len(logits) < tokens*gate.rows || len(input) < tokens*gate.cols ||
	   !qwen4_matrix_dtype(gate.dtype) || gate.cols%tensor.dtype_block_elements(gate.dtype) != 0 {
		return false
	}
	row_bytes := tensor_view_row_bytes(gate)
	if row_bytes <= 0 || gate.rows > max(int)/row_bytes || len(gate.data) != gate.rows*row_bytes {
		return false
	}
	if tokens == 0 {
		return true
	}
	if gate.dtype == .F32 {
		if mat_scratch != nil && mat_scratch.max_cols >= gate.cols && mat_scratch.max_rows >= tokens {
			if cpu.mat_mul(
				logits[:tokens*gate.rows],
				qwen4_mat_weight(gate),
				input[:tokens*gate.cols],
				tokens,
				mat_scratch,
				pool,
			) != .None {
				return false
			}
		} else {
			for token in 0 ..< tokens {
				if cpu.mat_mul(
					logits[token*gate.rows:][:gate.rows],
					qwen4_mat_weight(gate),
					input[token*gate.cols:][:gate.cols],
					1,
					scratch,
					pool,
				) != .None {
					return false
				}
			}
		}
	} else {
		qwen4_router_project_stored(logits, gate, input, tokens)
	}
	lora_apply_view(weights.lora, logits[:tokens*gate.rows], input[:tokens*gate.cols], gate, tokens)
	return true
}

// qwen4_expert_weight views one expert of a rank 3 routed-expert tensor as a
// row-major weight matrix of `rows` output rows.
@(private)
qwen4_expert_weight :: proc(view: Tensor_View, expert, rows: int) -> cpu.Mat_Weight {
	data := expert_slice(view, expert)
	ensure(data != nil, "Qwen4 routed expert slice is missing")
	return {data = data, dtype = view.dtype, rows = rows, cols = view.cols}
}

@(private)
Qwen4_Attention_Key_Lanes :: #simd[4]f32

@(private)
qwen4_attention_dot_keys :: #force_inline proc(
	query: []f32, keys: []Qwen4_Attention_Key_Lanes, scale: f32,
) -> [4]f32 {
	dots: Qwen4_Attention_Key_Lanes
	for value, dim in query {
		dots += Qwen4_Attention_Key_Lanes(value)*keys[dim]
	}
	return simd.to_array(dots*Qwen4_Attention_Key_Lanes(scale))
}

// qwen4_attention_cells runs the softmax attention of every query head over the
// cells the QSA mask keeps. The caller supplies the f16 cache or its widened
// f32 contents. `scores` stores the logits of the kept cells, then their
// softmax weights; one buffer of `n_cells` floats is enough.
@(private)
qwen4_attention_cells :: proc(
	dst, q, scores: []f32,
	keys, values: []$T,
	mask: []bool,
	n_cells, n_heads, n_kv_heads, head_dim: int,
	packed_keys: []Qwen4_Attention_Key_Lanes = nil,
) {
	ensure(len(dst) >= n_heads*head_dim, "attention output is too short")
	ensure(len(q) >= n_heads*head_dim, "attention query is too short")
	ensure(len(keys) >= n_cells*n_kv_heads*head_dim, "attention key cache is too short")
	ensure(len(values) >= n_cells*n_kv_heads*head_dim, "attention value cache is too short")
	has_mask := true
	when T == f32 {
		has_mask = mask != nil
	}
	ensure(len(scores) >= n_cells && (!has_mask || len(mask) >= n_cells), "attention score scratch is too short")
	ensure(n_kv_heads > 0 && n_heads%n_kv_heads == 0, "invalid attention head layout")
	head_group := n_heads/n_kv_heads
	scale := 1.0/math.sqrt_f32(f32(head_dim))
	kv_width := n_kv_heads*head_dim
	for head in 0 ..< n_heads {
		kv_head := head/head_group
		q_base := head*head_dim
		peak := -math.INF_F32
		cell := 0
		when T == f32 {
			if packed_keys != nil && n_cells >= QWEN4_ATTENTION_SIMD_MIN_ROWS {
				query := q[q_base:][:head_dim]
				for ; cell+4 <= n_cells; cell += 4 {
					k_base := (cell/4)*kv_width+kv_head*head_dim
					dots := qwen4_attention_dot_keys(query, packed_keys[k_base:][:head_dim], scale)
					#unroll for lane in 0 ..< 4 {
						if !has_mask || mask[cell+lane] {
							score := dots[lane]
							scores[cell+lane] = score
							peak = max(peak, score)
						}
					}
				}
			}
		}
		for ; cell < n_cells; cell += 1 {
			if has_mask && !mask[cell] {
				continue
			}
			k_base := cell*kv_width+kv_head*head_dim
			score := f32(0)
			for d in 0 ..< head_dim {
				score += q[q_base+d]*qwen4_attention_cache_value(keys[k_base+d])
			}
			score *= scale
			scores[cell] = score
			peak = max(peak, score)
		}
		ensure(peak > -math.INF_F32, "QSA mask hides every cell from the current token")
		sum := f32(0)
		for weight_cell in 0 ..< n_cells {
			if has_mask && !mask[weight_cell] {
				continue
			}
			weight := math.exp_f32(scores[weight_cell]-peak)
			scores[weight_cell] = weight
			sum += weight
		}
		inv_sum := 1.0/sum
		out_base := head*head_dim
		for d in 0 ..< head_dim {
			dst[out_base+d] = 0
		}
		for out_cell in 0 ..< n_cells {
			if has_mask && !mask[out_cell] {
				continue
			}
			weight := scores[out_cell]*inv_sum
			v_base := out_cell*kv_width+kv_head*head_dim
			for d in 0 ..< head_dim {
				dst[out_base+d] += weight*qwen4_attention_cache_value(values[v_base+d])
			}
		}
	}
}

@(private)
qwen4_attention_cache_value :: #force_inline proc(value: $T) -> f32 {
	when T == u16 {
		return quant.f16_to_f32(value)
	} else {
		return value
	}
}

// qwen4_store_f16 narrows an activation row into an f16 cache row.
@(private)
qwen4_store_f16 :: proc(dst: []u16, src: []f32) {
	ensure(len(dst) >= len(src), "Qwen4 f16 cache row is too short")
	for value, index in src {
		dst[index] = quant.f32_to_f16(value)
	}
}

// qwen4_load_f16 widens an f16 cache row into f32 scratch.
@(private)
qwen4_load_f16 :: proc(dst: []f32, src: []u16) {
	ensure(len(dst) >= len(src), "Qwen4 f32 scratch row is too short")
	for value, index in src {
		dst[index] = quant.f16_to_f32(value)
	}
}

// qwen4_forward_token runs one Qwen4exp trunk token at `pos` and returns the
// output logits, or nil when `compute_logits` is false.
// If a router logit is not finite, reset the state before you use it again.
//
// It touches no allocator: every buffer comes from the pre-allocated `state`,
// and `scratch` must have been sized for `state.hidden` columns. The `pos`
// sequence is the caller's; `state.pos` is updated to `pos + 1` and a step at
// position zero clears the PLE predecessor history. When `residency` is non-nil
// every routed expert selection is recorded as an L1 hit or miss.
//
// The token's activations overwrite the state's scratch buffers, so the returned
// logits stay valid only until the next forward call.
qwen4_forward_token :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	token_id: i32,
	pos: int,
	compute_logits := true,
	residency: ^Residency_Manager = nil,
) -> (logits: []f32, ok: bool) {
	tracy.zone("qwen4.token", u64(pos))
	defer vk.mem_sample()
	ensure(weights != nil && state != nil && scratch != nil, "Qwen4 forward needs weights, state and scratch")
	ensure(pos >= 0 && pos < state.max_seq, "Qwen4 position is outside the state")
	ensure(int(token_id) >= 0 && int(token_id) < weights.cfg.vocab_size, "Qwen4 token id is outside the vocabulary")
	ensure(scratch.max_cols >= state.hidden, "Qwen4 matmul scratch is narrower than the hidden width")
	cfg := &weights.cfg
	ensure(len(weights.blocks) == cfg.trunk_block_count, "Qwen4 weight table does not cover the trunk")

	if pos == 0 {
		state.ple.history = {-1, -1}
	}
	qwen4_embed_token(weights, state, token_id, pos, state.scratch.embd)
	for stream in 0 ..< state.streams {
		copy(state.res_hc[stream*state.width:(stream+1)*state.width], state.scratch.embd)
	}

	for layer in 0 ..< cfg.trunk_block_count {
		tracy.zone("qwen4.layer", u64(layer))
		block := &weights.blocks[layer]
		if block.has_ple {
			qwen4_ple_apply(weights, state, scratch, pool, token_id, layer, pos)
		}
		qwen4_hc_mix_layer(state, scratch, block, attn = true, pool = pool, lora = weights.lora, layer = layer, weights = weights)
		switch block.kind {
		case .Recurrent:
			qwen4_gdn_layer(weights, state, scratch, pool, block, layer)
		case .Full_Attention, .Mtp:
			qwen4_attention_layer(weights, state, scratch, pool, block, layer, pos)
		}
		cpu.qwen4_hc_inject(state.res_hc, state.scratch.layer_out, state.scratch.inject, state.streams, state.width)

		qwen4_hc_mix_layer(state, scratch, block, attn = false, pool = pool, lora = weights.lora, layer = layer, weights = weights)
		qwen4_moe_layer(weights, state, scratch, pool, block, layer, pos, residency) or_return
		cpu.qwen4_hc_inject(state.res_hc, state.scratch.layer_out, state.scratch.inject, state.streams, state.width)
	}

	qwen4_hc_head(weights, state, scratch, pool, lora = weights.lora)
	if state.ple.has_table {
		state.ple.history[0] = state.ple.history[1]
		state.ple.history[1] = token_id
	}
	state.pos = pos+1
	if !compute_logits {
		return nil, true
	}
	if weights.is_fitq {
		qwen4_fitq_project_vec(weights, state, state.scratch.logits, weights.fitq_output, state.scratch.head, pool)
	} else {
		qwen4_project_vec(weights, state.scratch.logits, weights.output, state.scratch.head, scratch, pool)
	}
	return state.scratch.logits, true
}

// qwen4_forward_tokens feeds `tokens` at positions `start_pos` onwards and
// returns the logits of the last token, or nil when `compute_logits` is false.
// Multi-token prefill batches projections and experts in bounded chunks.
// Residency tracking and models with multiple PLE blocks run in token order
// to preserve the global residency policy and shared convolution history.
// Reset the state before reusing it after a failed forward.
qwen4_forward_tokens :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	tokens: []i32,
	start_pos: int,
	compute_logits := true,
	residency: ^Residency_Manager = nil,
) -> (logits: []f32, ok: bool) {
	tracy.zone("qwen4.batch")
	if len(tokens) == 0 {
		return nil, true
	}
	if len(tokens) == 1 {
		return qwen4_forward_token(weights, state, scratch, pool, tokens[0], start_pos, compute_logits, residency)
	}
	ensure(weights != nil && state != nil && scratch != nil, "Qwen4 forward needs weights, state and scratch")
	ensure(start_pos >= 0 && start_pos < state.max_seq && len(tokens) <= state.max_seq-start_pos, "Qwen4 positions are outside the state")
	ensure(scratch.max_cols >= state.hidden, "Qwen4 matmul scratch is narrower than the hidden width")
	ensure(len(weights.blocks) == weights.cfg.trunk_block_count, "Qwen4 weight table does not cover the trunk")
	for token in tokens {
		ensure(token >= 0 && int(token) < weights.cfg.vocab_size, "Qwen4 token id is outside the vocabulary")
	}

	ple_layers := 0
	for block in weights.blocks {
		if block.has_ple {
			ple_layers += 1
		}
	}
	if !weights.is_fitq && residency == nil && ple_layers <= 1 {
		batch: Qwen4_Cpu_Prefill
		defer qwen4_cpu_prefill_destroy(&batch, state.allocator)
		if qwen4_cpu_prefill_init(&batch, state, pool, min(len(tokens), QWEN4_CPU_PREFILL_ROWS)) {
			qwen4_cpu_prefill_run(weights, state, &batch, tokens, start_pos) or_return
			qwen4_hc_head(weights, state, scratch, pool, lora = weights.lora)
			if !compute_logits {
				return nil, true
			}
			qwen4_project_vec(weights, state.scratch.logits, weights.output, state.scratch.head, scratch, pool)
			return state.scratch.logits, true
		}
	}

	result: []f32
	for token, index in tokens {
		last := index+1 == len(tokens)
		result = qwen4_forward_token(
			weights,
			state,
			scratch,
			pool,
			token,
			start_pos+index,
			compute_logits && last,
			residency,
		) or_return
	}
	return result, true
}

// qwen4_ple_apply runs the layer-1 per-layer embedding: hash the current token
// and its two predecessors into 16 table rows, gather and dequantize them, gate
// the value projection per stream, and add the gated value and its dilated
// convolution to the four-stream residual.
@(private)
qwen4_ple_apply :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	token_id: i32,
	layer: int,
	pos: int,
) {
	s := &state.scratch
	block := &weights.blocks[layer]
	qwen4_ple_embed(state, s.ple_emb, token_id, state.ple.history)
	if weights.is_fitq {
		qwen4_fitq_project_vec(weights, state, s.ple_key, block.fitq_ple_key, s.ple_emb, pool)
		qwen4_fitq_project_vec(weights, state, s.ple_value, block.fitq_ple_value, s.ple_emb, pool, reuse_prep = true)
	} else {
		qwen4_project_vec(weights, s.ple_key, block.ple_key, s.ple_emb, scratch, pool)
		qwen4_project_vec(weights, s.ple_value, block.ple_value, s.ple_emb, scratch, pool)
	}
	qwen4_ple_apply_projected(state, block, state.res_hc, s.ple_key, s.ple_value)
}

@(private)
qwen4_ple_embed :: proc(state: ^Qwen4_State, embedding: []f32, token_id: i32, predecessors: [2]i32) {
	cfg := &state.cfg
	ple := &state.ple
	s := &state.scratch
	ensure(ple.has_table, "Qwen4 PLE layer has no cold table cache")
	heads := 2*cfg.ple.heads_per_ngram
	dim := cfg.ple.embedding_length

	history := [2]i64{i64(predecessors[0]), i64(predecessors[1])}
	cpu.qwen4_ple_hash_token(
		s.ple_rows,
		i64(token_id),
		history[:],
		cfg.ple.layer_multipliers,
		ple.head_offsets,
		ple.head_vocab_sizes,
		cfg.ple.heads_per_ngram,
		i64(cfg.ple.eos_token_id),
		i64(cfg.ple.image_token_id),
	)
	dummy := [1]u32{0}
	ple_cold_cache_begin_step(&ple.cache)
	for head in 0 ..< heads {
		row := int(s.ple_rows[head])
		data, ok := ple_cold_cache_row(&ple.cache, row)
		ensure(ok, "Qwen4 PLE cold-table row read failed")
		cpu.qwen4_ple_embed_rows(embedding[head*dim:][:dim], data, ple.cache.table.dtype, dummy[:], 1, dim)
	}
}

@(private)
qwen4_ple_apply_projected :: proc(state: ^Qwen4_State, block: ^Qwen4_Block_Weights, residual, key, value: []f32) {
	cfg := &state.cfg
	ple := &state.ple
	s := &state.scratch
	cpu.qwen4_ple_gate_values(
		s.ple_gated,
		s.ple_gates,
		key,
		residual,
		value,
		qwen4_f32_tensor(block.ple_norm_key),
		qwen4_f32_tensor(block.ple_norm_query),
		s.ple_key_norm,
		s.ple_query_norm,
		state.streams,
		state.width,
		cfg.rms_epsilon,
	)
	cpu.qwen4_ple_finish(
		residual,
		residual,
		s.ple_gated,
		ple.conv_hist,
		ple.conv_weight,
		qwen4_f32_tensor(block.ple_norm_conv),
		s.ple_norm,
		s.ple_conv,
		state.streams,
		state.width,
		cfg.ple.conv_kernel,
		cfg.ple.ngram_size,
		cfg.rms_epsilon,
	)
}

// qwen4_hc_mix_layer collapses the four-stream residual through one of a
// layer's two mixers and leaves the mixed width-wide vector in `scratch.mixed`
// with the per-stream injection logits in `scratch.inject`.
@(private)
qwen4_hc_mix_layer :: proc(
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	block: ^Qwen4_Block_Weights,
	attn: bool,
	pool: ^tensor.Thread_Pool = nil,
	lora: ^LoRA_Adapter = nil,
	layer := -1,
	weights: ^Qwen4_Weights = nil,
) {
	cfg := &state.cfg
	s := &state.scratch
	norm := block.hc_ffn_norm
	down_inject := block.hc_ffn_down_inject
	up := block.hc_ffn_up
	fitq_down := block.fitq_hc_ffn_down
	fitq_up := block.fitq_hc_ffn_up
	inject_view := block.hc_ffn_inject
	hc_mixer := Qwen4_HC_Mixer.Ffn
	if attn {
		norm = block.hc_attn_norm
		down_inject = block.hc_attn_down_inject
		up = block.hc_attn_up
		fitq_down = block.fitq_hc_attn_down
		fitq_up = block.fitq_hc_attn_up
		inject_view = block.hc_attn_inject
		hc_mixer = .Attn
	}
	if weights != nil && fitq_down != nil && fitq_up != nil {
		width := state.width
		streams := state.streams
		low_rank := cfg.hc_low_rank
		flat_width := streams * width
		cpu.qwen4_rms_norm_streams(s.hc_normed, state.res_hc, qwen4_f32_tensor(norm), streams, width, cfg.rms_epsilon)
		qwen4_fitq_project_vec(weights, state, s.hc_projection[:low_rank], fitq_down, s.hc_normed[:flat_width], pool)
		cpu.mat_vec(s.inject[:streams], qwen4_mat_weight(inject_view), s.hc_normed[:flat_width], scratch, pool)
		for i in 0 ..< low_rank {
			s.hc_projection[i] = cpu.silu(s.hc_projection[i] / f32(streams))
		}
		for i in 0 ..< streams {
			s.inject[i] /= f32(streams)
		}
		qwen4_fitq_project_vec(weights, state, s.hc_gate[:flat_width], fitq_up, s.hc_projection[:low_rank], pool)
		for channel in 0 ..< width {
			acc := f32(0)
			for stream in 0 ..< streams {
				index := stream * width + channel
				acc += s.hc_normed[index] * cpu.sigmoid(s.hc_gate[index])
			}
			s.mixed[channel] = acc / f32(streams)
		}
		return
	}
	delta_ctx := Qwen4_HC_LoRA_Context {
		adapter  = lora,
		layer    = layer,
		mixer    = hc_mixer,
		low_rank = cfg.hc_low_rank,
		streams  = state.streams,
	}
	mixer := cpu.Qwen4_HC_Weights {
		norm        = qwen4_f32_tensor(norm),
		down_inject = qwen4_mat_weight(down_inject),
		up          = qwen4_mat_weight(up),
		width       = state.width,
		streams     = state.streams,
		low_rank    = cfg.hc_low_rank,
		eps         = cfg.rms_epsilon,
		delta       = qwen4_hc_lora_delta,
		delta_ctx   = rawptr(&delta_ctx),
	}
	if lora == nil || !lora.hc_active {
		mixer.delta = nil
		mixer.delta_ctx = nil
	}
	work := cpu.Qwen4_HC_Scratch {
		normed     = s.hc_normed,
		projection = s.hc_projection,
		gate       = s.hc_gate,
	}
	cpu.qwen4_hc_mix(s.mixed, s.inject, state.res_hc, mixer, work, scratch, pool)
}

// qwen4_hc_head runs the final stream mixer, which carries the output norm and
// has no injection projection.
@(private)
qwen4_hc_head :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool = nil,
	lora: ^LoRA_Adapter = nil,
) {
	cfg := &state.cfg
	s := &state.scratch
	delta_ctx := Qwen4_HC_LoRA_Context {
		adapter  = lora,
		layer    = -1,
		mixer    = .Attn,
		low_rank = cfg.hc_low_rank,
		streams  = state.streams,
		head     = true,
	}
	mixer := cpu.Qwen4_HC_Weights {
		norm     = qwen4_f32_tensor(weights.output_hc_norm),
		down     = qwen4_mat_weight(weights.output_hc_down),
		up       = qwen4_mat_weight(weights.output_hc_up),
		width    = state.width,
		streams  = state.streams,
		low_rank = cfg.hc_low_rank,
		eps      = cfg.rms_epsilon,
		delta    = qwen4_hc_lora_delta,
		delta_ctx = rawptr(&delta_ctx),
	}
	if lora == nil || !lora.hc_active {
		mixer.delta = nil
		mixer.delta_ctx = nil
	}
	work := cpu.Qwen4_HC_Scratch {
		normed     = s.hc_normed,
		projection = s.hc_projection,
		gate       = s.hc_gate,
	}
	cpu.qwen4_hc_mix(s.head, s.inject[:0], state.res_hc, mixer, work, scratch, pool)
}

// qwen4_gdn_layer runs one Gated DeltaNet token mixer and leaves its width-wide
// output in `scratch.layer_out`.
@(private)
qwen4_gdn_layer :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	block: ^Qwen4_Block_Weights,
	layer: int,
) {
	tracy.zone("qwen4.recurrent", u64(layer))
	s := &state.scratch
	cfg := &state.cfg
	if weights.is_fitq {
		nk := cfg.head_count
		nv := cfg.ssm_time_step_rank
		sd := cfg.ssm_state_size
		qk_dim := 2 * nk * sd
		v_dim := nv * sd
		qwen4_fitq_project_vec(weights, state, s.gdn_projected[:qk_dim + v_dim], block.fitq_attn_qkv, s.mixed, pool)
		qwen4_fitq_project_vec(weights, state, s.gdn_projected[qk_dim + v_dim:qk_dim + 2 * v_dim], block.fitq_attn_z, s.mixed, pool, reuse_prep = true)
		// FITQ stores V and Z in grouped order; reorder to tiled order for GDN kernels.
		copy(state.fitq.y_tmp[:v_dim], s.gdn_projected[qk_dim:qk_dim + v_dim])
		qwen4_fitq_reorder_v_heads(s.gdn_projected[qk_dim:qk_dim + v_dim], state.fitq.y_tmp[:v_dim], nk, nv, sd)
		copy(state.fitq.y_tmp[:v_dim], s.gdn_projected[qk_dim + v_dim:qk_dim + 2 * v_dim])
		qwen4_fitq_reorder_v_heads(s.gdn_projected[qk_dim + v_dim:qk_dim + 2 * v_dim], state.fitq.y_tmp[:v_dim], nk, nv, sd)
	} else {
		qwen4_project_vec(weights, s.gdn_projected, block.attn_qkv_gate, s.mixed, scratch, pool)
	}
	qwen4_project_vec(weights, s.gdn_beta_alpha, block.ssm_beta_alpha, s.mixed, scratch, pool)
	input := Qwen4_Gdn_Input{s.gdn_q, s.gdn_k, s.gdn_v, s.gdn_z, s.gdn_beta, s.gdn_decay}
	recurrent := &state.recurrent[layer]
	qwen4_gdn_prepare(state, block, recurrent, s.gdn_projected, s.gdn_beta_alpha, input)
	cpu.qwen4_gdn_recurrent_step(
		s.gdn_rec, recurrent.state, input.q, input.k, input.v, input.decay, input.beta,
		cfg.head_count, cfg.ssm_time_step_rank, cfg.ssm_state_size, pool, .Interleaved,
	)
	qwen4_gdn_finish(cfg, block, s.gdn_gated, s.gdn_rec, input.z)
	if weights.is_fitq {
		nk := cfg.head_count
		nv := cfg.ssm_time_step_rank
		sd := cfg.ssm_state_size
		v_dim := nv * sd
		qwen4_fitq_unreorder_v_heads(state.fitq.y_tmp[:v_dim], s.gdn_gated[:v_dim], nk, nv, sd)
		qwen4_fitq_project_vec(weights, state, s.layer_out, block.fitq_ssm_out, state.fitq.y_tmp[:v_dim], pool)
	} else {
		qwen4_project_vec(weights, s.layer_out, block.ssm_out, s.gdn_gated, scratch, pool)
	}
}

@(private)
Qwen4_Gdn_Input :: struct {
	q, k, v, z, beta, decay: []f32,
}

@(private)
qwen4_gdn_prepare :: proc(
	state: ^Qwen4_State,
	block: ^Qwen4_Block_Weights,
	recurrent: ^Qwen4_Recurrent_State,
	projected, beta_alpha: []f32,
	input: Qwen4_Gdn_Input,
) {
	cfg := &state.cfg
	s := &state.scratch
	qk_heads := cfg.head_count
	v_heads := cfg.ssm_time_step_rank
	head_dim := cfg.ssm_state_size
	channels := 2*cfg.ssm_inner_size
	ensure(recurrent.conv != nil && recurrent.state != nil, "Qwen4 recurrent layer has no cache")

	// The convolution covers Q, K and V only; the output gate keeps its raw
	// projection. Splitting the merged layout therefore needs the convolved
	// prefix followed by the untouched Z rows, which is what `gdn_conv` holds.
	copy(s.gdn_conv[channels:], projected[channels:])
	cpu.qwen4_gdn_conv_step(
		s.gdn_conv[:channels],
		recurrent.conv,
		qwen4_f32_tensor(block.ssm_conv1d),
		projected[:channels],
		channels,
		cfg.ssm_conv_kernel,
	)
	cpu.qwen4_gdn_split_qkv_gate(input.q, input.k, input.v, input.z, s.gdn_conv, qk_heads, v_heads, head_dim)
	cpu.qwen4_gdn_compute_gates(
		input.beta,
		input.decay,
		beta_alpha,
		qwen4_f32_tensor(block.ssm_a),
		qwen4_f32_tensor(block.ssm_dt_bias),
	)
	cpu.qwen4_gdn_l2_norm_heads(input.q, qk_heads, head_dim, cfg.rms_epsilon)
	cpu.qwen4_gdn_l2_norm_heads(input.k, qk_heads, head_dim, cfg.rms_epsilon)
}

@(private)
qwen4_gdn_finish :: proc(cfg: ^Qwen4_Config, block: ^Qwen4_Block_Weights, gated, output, z: []f32) {
	cpu.qwen4_gdn_norm_gate(
		gated,
		output,
		z,
		qwen4_f32_tensor(block.ssm_norm),
		cfg.ssm_time_step_rank,
		cfg.ssm_state_size,
		cfg.rms_epsilon,
	)
}

@(private)
Qwen4_Attention_Projected :: struct {
	q_packed, k, v, idx_q, idx_k: []f32,
}

// qwen4_attention_layer runs one full-attention token mixer with the QSA sparse
// selection and leaves its width-wide output in `scratch.layer_out`.
@(private)
qwen4_attention_layer :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	block: ^Qwen4_Block_Weights,
	layer: int,
	pos: int,
) {
	tracy.zone("qwen4.attention", u64(layer))
	s := &state.scratch
	projected := Qwen4_Attention_Projected{s.attn_q_packed, s.attn_k, s.attn_v, s.idx_q, s.idx_k_raw}
	if weights.is_fitq {
		qwen4_fitq_project_vec(weights, state, projected.q_packed, block.fitq_attn_q, s.mixed, pool)
		qwen4_fitq_project_vec(weights, state, projected.k, block.fitq_attn_k, s.mixed, pool, reuse_prep = true)
		qwen4_fitq_project_vec(weights, state, projected.v, block.fitq_attn_v, s.mixed, pool, reuse_prep = true)
		idx_q_dim := len(projected.idx_q)
		idx_k_dim := len(projected.idx_k)
		qwen4_fitq_project_vec(weights, state, state.fitq.y_tmp[:idx_q_dim + idx_k_dim], block.fitq_indexer_qk, s.mixed, pool, reuse_prep = true)
		copy(projected.idx_q, state.fitq.y_tmp[:idx_q_dim])
		copy(projected.idx_k, state.fitq.y_tmp[idx_q_dim:idx_q_dim + idx_k_dim])
	} else {
		qwen4_project_vec(weights, projected.q_packed, block.attn_q, s.mixed, scratch, pool)
		qwen4_project_vec(weights, projected.k, block.attn_k, s.mixed, scratch, pool)
		qwen4_project_vec(weights, projected.v, block.attn_v, s.mixed, scratch, pool)
		qwen4_project_vec(weights, projected.idx_q, block.indexer_q_proj, s.mixed, scratch, pool)
		qwen4_project_vec(weights, projected.idx_k, block.indexer_k_proj, s.mixed, scratch, pool)
	}
	qwen4_attention_step(state, block, layer, pos, projected, s.attn_out)
	if weights.is_fitq {
		qwen4_fitq_project_vec(weights, state, s.layer_out, block.fitq_attn_output, s.attn_out, pool)
	} else {
		qwen4_project_vec(weights, s.layer_out, block.attn_output, s.attn_out, scratch, pool)
	}
}

@(private)
qwen4_attention_step :: proc(
	state: ^Qwen4_State,
	block: ^Qwen4_Block_Weights,
	layer, pos: int,
	projected: Qwen4_Attention_Projected,
	out: []f32,
	pooled_prefix_ready := false,
) {
	cfg := &state.cfg
	s := &state.scratch
	attention := &state.attention[layer]
	ensure(attention.k != nil, "Qwen4 attention layer has no KV cache")
	n_heads := cfg.head_count
	n_kv_heads := cfg.head_count_kv
	head_dim := cfg.key_length
	kv_dim := qwen4_state_kv_dim(cfg)
	indexer_dim := qwen4_state_indexer_key_dim(cfg)
	kpool := qwen4_state_compress_ratio(cfg)
	ensure(kpool > 1, "Qwen4 full attention needs a QSA pool size")

	coords := qwen4_rope_coords(state, pos)
	qwen4_attention_prepare_qk(cfg, block, coords, s.attn_q, s.attn_gate, projected.q_packed, projected.k)

	// The current cell is written before the indexer and the attention read the
	// cache, exactly like the reference's copy-then-read order.
	qwen4_store_f16(attention.k[pos*kv_dim:][:kv_dim], projected.k)
	qwen4_store_f16(attention.v[pos*kv_dim:][:kv_dim], projected.v)

	qwen4_attention_prepare_index_query(cfg, qwen4_f32_tensor(block.indexer_q_norm), coords, projected.idx_q)
	qwen4_attention_store_index_key(state, block, attention, pos, kpool, projected.idx_k, pooled_prefix_ready)

	n_cells := pos+1
	n_pool := n_cells/kpool
	selected := 0
	if n_pool > 0 {
		if !pooled_prefix_ready {
			qwen4_load_f16(s.idx_pooled_f32[:n_pool*indexer_dim], attention.idx_pooled[:n_pool*indexer_dim])
		}
		cpu.qwen4_qsa_scores(s.idx_scores, projected.idx_q, s.idx_pooled_f32, nil, n_pool, cfg.indexer_head_count, indexer_dim)
		selected = cpu.qwen4_qsa_select_pools(
			s.idx_selected,
			s.idx_scores,
			s.idx_scores_work,
			nil,
			n_pool,
			cfg.indexer_top_k,
			kpool,
		)
	}
	tail_count := n_cells%kpool
	for cell in 0 ..< tail_count {
		s.idx_tail[cell] = n_cells-1-cell
	}
	cpu.qwen4_qsa_build_mask(
		s.attn_mask,
		s.idx_selected[:selected],
		s.idx_members,
		s.idx_tail[:tail_count],
		n_cells,
		kpool,
	)

	qwen4_attention_cells(
		out,
		s.attn_q,
		s.attn_scores,
		attention.k,
		attention.v,
		s.attn_mask,
		n_cells,
		n_heads,
		n_kv_heads,
		head_dim,
	)
	cpu.qwen4_full_attention_apply_gate(out, s.attn_gate, n_heads, head_dim)
}

@(private)
qwen4_attention_prepare_qk :: proc(
	cfg: ^Qwen4_Config,
	block: ^Qwen4_Block_Weights,
	coords: [4]int,
	query, gate, packed, key: []f32,
) {
	cpu.qwen4_full_attention_split_q_gate(query, gate, packed, cfg.head_count, cfg.key_length)
	cpu.qwen4_full_attention_prepare_qk(
		query, key, qwen4_f32_tensor(block.attn_q_norm), qwen4_f32_tensor(block.attn_k_norm),
		coords[0], cfg.head_count, cfg.head_count_kv, cfg.key_length, cfg.rope_dim, cfg.rope_freq_base, cfg.rms_epsilon,
		coords, cfg.rope_sections,
	)
}

@(private)
qwen4_attention_prepare_index_query :: proc(cfg: ^Qwen4_Config, norm: []f32, position: [4]int, query: []f32) {
	cpu.rms_norm_heads(query, norm, cfg.indexer_head_count, cfg.indexer_key_length, cfg.rms_epsilon)
	cpu.qwen4_rope_imrope(
		query, position, cfg.indexer_head_count, cfg.indexer_key_length, cfg.rope_dim, cfg.rope_sections, cfg.rope_freq_base,
	)
}

// Save every raw key and pool the group when its last member arrives.
@(private)
qwen4_attention_store_index_key :: proc(
	state: ^Qwen4_State,
	block: ^Qwen4_Block_Weights,
	attention: ^Qwen4_Attention_State,
	pos, kpool: int,
	key: []f32,
	pooled_prefix_ready: bool,
) {
	cfg := &state.cfg
	s := &state.scratch
	indexer_dim := qwen4_state_indexer_key_dim(cfg)
	qwen4_store_f16(attention.idx_raw[pos*indexer_dim:][:indexer_dim], key)
	if (pos+1)%kpool != 0 {
		return
	}
	pool_index := pos/kpool
	first_member := pool_index*kpool
	members := s.idx_members[first_member:][:kpool]
	raw := attention.idx_raw[first_member*indexer_dim:][:kpool*indexer_dim]
	pooled := s.idx_pooled_f32[pool_index*indexer_dim:][:indexer_dim]
	stored := attention.idx_pooled[pool_index*indexer_dim:][:indexer_dim]
	qwen4_load_f16(s.idx_raw_f32[:kpool*indexer_dim], raw)
	coords := [1][4]int{qwen4_rope_coords(state, first_member)}
	cpu.qwen4_qsa_pool_keys(
		pooled, s.idx_raw_f32[:kpool*indexer_dim], qwen4_f32_tensor(block.indexer_k_norm), members,
		1, kpool, cfg.indexer_key_length, cfg.rope_dim, cfg.rope_sections, cfg.rope_freq_base, cfg.rms_epsilon,
		coords[:],
	)
	qwen4_store_f16(stored, pooled)
	if pooled_prefix_ready {
		qwen4_load_f16(pooled, stored)
	}
}

// qwen4_moe_layer runs one Mixture-of-Experts block: route to the top experts,
// accumulate their SwiGLU outputs, add the sigmoid-gated shared expert, and leave
// the result in `scratch.layer_out`.
@(private)
qwen4_moe_layer :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	block: ^Qwen4_Block_Weights,
	layer: int,
	pos: int,
	residency: ^Residency_Manager,
) -> bool {
	tracy.zone("qwen4.moe", u64(layer))
	cfg := &state.cfg
	s := &state.scratch
	width := state.width

	qwen4_router_logits(weights, s.router_logits, block, s.mixed, 1, scratch, pool) or_return
	if !qwen4_router_finite(s.router_logits) {
		return false
	}
	had := &cfg.hadamard
	had_gate := qwen4_hadamard_layer_gate(had, layer)
	had_up := qwen4_hadamard_layer_up(had, layer)
	had_down := qwen4_hadamard_layer_down(had, layer)
	signs_after := had.sign_mode == .Explicit_Post
	moe_mixed := s.mixed
	if had_gate || had_up {
		in_signs, signs_ok := qwen4_hadamard_signs(had, width)
		if !signs_ok {
			return false
		}
		// `s.layer_out` is unused until the final copy from `s.routed`.
		cpu.hadamard_apply(s.layer_out, s.mixed, width, had.block_size, in_signs, signs_after)
		moe_mixed = s.layer_out
	}
	gate_in := moe_mixed if had_gate else s.mixed
	up_in := moe_mixed if had_up else s.mixed
	down_signs: []f32
	if had_down {
		ok_down: bool
		down_signs, ok_down = qwen4_hadamard_signs(had, cfg.expert_ff_len)
		if !ok_down {
			return false
		}
	}
	top := cpu.qwen4_moe_route(s.experts, s.expert_weights, s.router_logits, s.router_probs)
	if weights.is_fitq {
		ff := cfg.expert_ff_len
		state.fitq.last_sign_id = -2
		// Run shared expert gate/up first while s.mixed prep is cached, then routed experts.
		qwen4_fitq_project_vec(weights, state, s.shared_gate, block.fitq_ffn_gate_shexp, s.mixed, pool)
		qwen4_fitq_project_vec(weights, state, s.shared_up, block.fitq_ffn_up_shexp, s.mixed, pool, reuse_prep = true)
		cpu.swiglu(s.shared_buf, s.shared_gate, s.shared_up)
		qwen4_fitq_project_vec(weights, state, s.shared_out, block.fitq_ffn_down_shexp, s.shared_buf, pool)
		for slot in 0 ..< top {
			expert := s.experts[slot]
			pair := block.fitq_experts[expert]
			qwen4_fitq_project_vec(weights, state, state.fitq.y_tmp[:2 * ff], pair.gate_up, s.mixed, pool, reuse_prep = false)
			copy(s.expert_gate[:ff], state.fitq.y_tmp[:ff])
			copy(s.expert_up[:ff], state.fitq.y_tmp[ff:2 * ff])
			cpu.swiglu(s.expert_buf, s.expert_gate, s.expert_up)
			expert_output := s.expert_outputs[slot*width:(slot+1)*width]
			qwen4_fitq_project_vec(weights, state, expert_output, pair.down, s.expert_buf, pool)
			if residency != nil {
				_ = residency_record_access(residency, layer, expert, u64(pos))
			}
		}
		cpu.qwen4_moe_accumulate(s.routed, s.expert_outputs, s.expert_weights, top, width)
		cpu.qwen4_moe_add_shared(
			s.routed,
			s.shared_out,
			qwen4_f32_tensor(block.ffn_gate_inp_shexp),
			s.mixed,
		)
		copy(s.layer_out, s.routed)
		return true
	}
	for slot in 0 ..< top {
		expert := s.experts[slot]
		gate := qwen4_expert_weight(block.ffn_gate_exps, expert, cfg.expert_ff_len)
		up := qwen4_expert_weight(block.ffn_up_exps, expert, cfg.expert_ff_len)
		cpu.mat_vec(s.expert_gate, gate, gate_in, scratch, pool)
		cpu.mat_vec(s.expert_up, up, up_in, scratch, pool)
		if !lora_apply_expert_view(weights.lora, s.expert_gate, gate_in, block.ffn_gate_exps, expert, 1) ||
		   !lora_apply_expert_view(weights.lora, s.expert_up, up_in, block.ffn_up_exps, expert, 1) {
			return false
		}
		cpu.swiglu(s.expert_buf, s.expert_gate, s.expert_up)
		if had_down {
			cpu.hadamard_apply(s.expert_buf, s.expert_buf, cfg.expert_ff_len, had.block_size, down_signs, signs_after)
		}
		down := qwen4_expert_weight(block.ffn_down_exps, expert, width)
		expert_output := s.expert_outputs[slot*width:(slot+1)*width]
		cpu.mat_vec(expert_output, down, s.expert_buf, scratch, pool)
		if !lora_apply_expert_view(weights.lora, expert_output, s.expert_buf, block.ffn_down_exps, expert, 1) {
			return false
		}
		if residency != nil {
			_ = residency_record_access(residency, layer, expert, u64(pos))
		}
	}
	cpu.qwen4_moe_accumulate(s.routed, s.expert_outputs, s.expert_weights, top, width)

	qwen4_project_vec(weights, s.shared_gate, block.ffn_gate_shexp, s.mixed, scratch, pool)
	qwen4_project_vec(weights, s.shared_up, block.ffn_up_shexp, s.mixed, scratch, pool)
	cpu.swiglu(s.shared_buf, s.shared_gate, s.shared_up)
	qwen4_project_vec(weights, s.shared_out, block.ffn_down_shexp, s.shared_buf, scratch, pool)
	cpu.qwen4_moe_add_shared(
		s.routed,
		s.shared_out,
		qwen4_f32_tensor(block.ffn_gate_inp_shexp),
		s.mixed,
	)
	copy(s.layer_out, s.routed)
	return true
}
