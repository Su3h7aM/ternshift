package model

import "core:math"
import cpu "../cpu"
import quant "../quant"
import tensor "../tensor"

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

// qwen4_expert_weight views one expert of a rank 3 routed-expert tensor as a
// row-major weight matrix of `rows` output rows.
@(private)
qwen4_expert_weight :: proc(view: Tensor_View, expert, rows: int) -> cpu.Mat_Weight {
	data := expert_slice(view, expert)
	ensure(data != nil, "Qwen4 routed expert slice is missing")
	return {data = data, dtype = view.dtype, rows = rows, cols = view.cols}
}

// qwen4_gdn_step applies one recurrent Gated DeltaNet token to a value-head
// major `[n_v_heads, state_dim, state_dim]` state.
//
// Qwen4exp projects Q/K to `n_qk_heads` and V to `n_v_heads`, but does not
// expand Q/K to the value head count. The reference kernel pairs value head `h`
// with Q/K head `h % n_qk_heads`, and this stepper reproduces that exactly; the
// grouped stepper in `qwen4_ops.odin` implements the repeat-interleave pairing
// used by checkpoints that do expand Q/K.
@(private)
qwen4_gdn_step :: proc(
	out, state, q, k, v, decay, beta: []f32,
	n_qk_heads, n_v_heads, state_dim: int,
) {
	ensure(n_qk_heads > 0 && n_v_heads >= n_qk_heads, "invalid GDN head layout")
	ensure(state_dim > 0, "GDN state dimension must be positive")
	ensure(len(q) >= n_qk_heads*state_dim && len(k) >= n_qk_heads*state_dim, "GDN Q/K data is too short")
	ensure(len(v) >= n_v_heads*state_dim && len(out) >= n_v_heads*state_dim, "GDN V/output data is too short")
	ensure(len(state) >= n_v_heads*state_dim*state_dim, "GDN recurrent state is too short")
	ensure(len(decay) >= n_v_heads && len(beta) >= n_v_heads, "GDN gates are too short")
	inv_sqrt_dim := 1.0/math.sqrt_f32(f32(state_dim))
	for head in 0 ..< n_v_heads {
		qk_head := head%n_qk_heads
		q_base := qk_head*state_dim
		h_base := head*state_dim*state_dim
		v_base := head*state_dim
		decay_scale := math.exp_f32(decay[head])
		for i in 0 ..< state_dim {
			for j in 0 ..< state_dim {
				state[h_base+i*state_dim+j] *= decay_scale
			}
		}
		for j in 0 ..< state_dim {
			prediction := f32(0)
			for i in 0 ..< state_dim {
				prediction += state[h_base+i*state_dim+j]*k[q_base+i]
			}
			delta := (v[v_base+j]-prediction)*beta[head]
			for i in 0 ..< state_dim {
				state[h_base+i*state_dim+j] += k[q_base+i]*delta
			}
		}
		for j in 0 ..< state_dim {
			value := f32(0)
			for i in 0 ..< state_dim {
				value += state[h_base+i*state_dim+j]*q[q_base+i]
			}
			out[v_base+j] = value*inv_sqrt_dim
		}
	}
}

// qwen4_attention_cells runs the softmax attention of every query head over the
// cells the QSA mask keeps. `keys` and `values` are the f16 cache, widened on
// read. `scores` stores the logits of the kept cells, then their softmax
// weights; one buffer of `n_cells` floats is enough.
@(private)
qwen4_attention_cells :: proc(
	dst, q, scores: []f32,
	keys, values: []u16,
	mask: []bool,
	n_cells, n_heads, n_kv_heads, head_dim: int,
) {
	ensure(len(dst) >= n_heads*head_dim, "attention output is too short")
	ensure(len(q) >= n_heads*head_dim, "attention query is too short")
	ensure(len(keys) >= n_cells*n_kv_heads*head_dim, "attention key cache is too short")
	ensure(len(values) >= n_cells*n_kv_heads*head_dim, "attention value cache is too short")
	ensure(len(scores) >= n_cells && len(mask) >= n_cells, "attention score scratch is too short")
	ensure(n_kv_heads > 0 && n_heads%n_kv_heads == 0, "invalid attention head layout")
	head_group := n_heads/n_kv_heads
	scale := 1.0/math.sqrt_f32(f32(head_dim))
	kv_width := n_kv_heads*head_dim
	for head in 0 ..< n_heads {
		kv_head := head/head_group
		q_base := head*head_dim
		peak := -math.INF_F32
		for cell in 0 ..< n_cells {
			if !mask[cell] {
				continue
			}
			k_base := cell*kv_width+kv_head*head_dim
			score := f32(0)
			for d in 0 ..< head_dim {
				score += q[q_base+d]*quant.f16_to_f32(keys[k_base+d])
			}
			score *= scale
			scores[cell] = score
			peak = max(peak, score)
		}
		ensure(peak > -math.INF_F32, "QSA mask hides every cell from the current token")
		sum := f32(0)
		for cell in 0 ..< n_cells {
			if !mask[cell] {
				continue
			}
			weight := math.exp_f32(scores[cell]-peak)
			scores[cell] = weight
			sum += weight
		}
		inv_sum := 1.0/sum
		out_base := head*head_dim
		for d in 0 ..< head_dim {
			dst[out_base+d] = 0
		}
		for cell in 0 ..< n_cells {
			if !mask[cell] {
				continue
			}
			weight := scores[cell]*inv_sum
			v_base := cell*kv_width+kv_head*head_dim
			for d in 0 ..< head_dim {
				dst[out_base+d] += weight*quant.f16_to_f32(values[v_base+d])
			}
		}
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
) -> []f32 {
	ensure(weights != nil && state != nil && scratch != nil, "Qwen4 forward needs weights, state and scratch")
	ensure(pos >= 0 && pos < state.max_seq, "Qwen4 position is outside the state")
	ensure(int(token_id) >= 0 && int(token_id) < weights.cfg.vocab_size, "Qwen4 token id is outside the vocabulary")
	ensure(scratch.max_cols >= state.hidden, "Qwen4 matmul scratch is narrower than the hidden width")
	cfg := &weights.cfg
	ensure(len(weights.blocks) == cfg.trunk_block_count, "Qwen4 weight table does not cover the trunk")

	if pos == 0 {
		state.ple.history = {-1, -1}
	}
	cpu.embed_row(
		weights.token_embd.data,
		weights.token_embd.dtype,
		int(token_id),
		state.width,
		state.scratch.embd,
	)
	for stream in 0 ..< state.streams {
		copy(state.res_hc[stream*state.width:(stream+1)*state.width], state.scratch.embd)
	}

	for layer in 0 ..< cfg.trunk_block_count {
		block := &weights.blocks[layer]
		if block.has_ple {
			qwen4_ple_apply(weights, state, scratch, pool, token_id, layer, pos)
		}
		qwen4_hc_mix_layer(state, scratch, block, attn = true)
		switch block.kind {
		case .Recurrent:
			qwen4_gdn_layer(weights, state, scratch, pool, block, layer)
		case .Full_Attention, .Mtp:
			qwen4_attention_layer(weights, state, scratch, pool, block, layer, pos)
		}
		cpu.qwen4_hc_inject(state.res_hc, state.scratch.layer_out, state.scratch.inject, state.streams, state.width)

		qwen4_hc_mix_layer(state, scratch, block, attn = false)
		qwen4_moe_layer(weights, state, scratch, pool, block, layer, pos, residency)
		cpu.qwen4_hc_inject(state.res_hc, state.scratch.layer_out, state.scratch.inject, state.streams, state.width)
	}

	qwen4_hc_head(weights, state, scratch)
	if state.ple.has_table {
		state.ple.history[0] = state.ple.history[1]
		state.ple.history[1] = token_id
	}
	state.pos = pos+1
	if !compute_logits {
		return nil
	}
	cpu.mat_vec(state.scratch.logits, qwen4_mat_weight(weights.output), state.scratch.head, scratch, pool)
	return state.scratch.logits
}

// qwen4_forward_tokens feeds `tokens` at positions `start_pos` onwards and
// returns the logits of the last token, or nil when `compute_logits` is false.
//
// Earlier tokens run with `compute_logits = false`, so a prompt costs one output
// projection instead of one per token.
qwen4_forward_tokens :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	tokens: []i32,
	start_pos: int,
	compute_logits := true,
	residency: ^Residency_Manager = nil,
) -> []f32 {
	if len(tokens) == 0 {
		return nil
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
		)
	}
	return result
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
	cfg := &state.cfg
	ple := &state.ple
	s := &state.scratch
	block := &weights.blocks[layer]
	ensure(ple.has_table, "Qwen4 PLE layer has no cold table cache")
	heads := 2*cfg.ple.heads_per_ngram
	dim := cfg.ple.embedding_length

	history := [2]i64{i64(ple.history[0]), i64(ple.history[1])}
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
	for head in 0 ..< heads {
		row := int(s.ple_rows[head])
		data, ok := ple_cold_cache_row(&ple.cache, row)
		ensure(ok, "Qwen4 PLE cold-table row read failed")
		cpu.qwen4_ple_embed_rows_iq4_nl(s.ple_emb[head*dim:(head+1)*dim], data, dummy[:], 1, dim)
	}

	cpu.mat_vec(s.ple_key, qwen4_mat_weight(block.ple_key), s.ple_emb, scratch, pool)
	cpu.mat_vec(s.ple_value, qwen4_mat_weight(block.ple_value), s.ple_emb, scratch, pool)
	cpu.qwen4_ple_gate_values(
		s.ple_gated,
		s.ple_gates,
		s.ple_key,
		state.res_hc,
		s.ple_value,
		qwen4_f32_tensor(block.ple_norm_key),
		qwen4_f32_tensor(block.ple_norm_query),
		s.ple_key_norm,
		s.ple_query_norm,
		state.streams,
		state.width,
		cfg.rms_epsilon,
	)
	cpu.qwen4_ple_finish(
		state.res_hc,
		state.res_hc,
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
) {
	cfg := &state.cfg
	s := &state.scratch
	norm := block.hc_ffn_norm
	down_inject := block.hc_ffn_down_inject
	up := block.hc_ffn_up
	if attn {
		norm = block.hc_attn_norm
		down_inject = block.hc_attn_down_inject
		up = block.hc_attn_up
	}
	mixer := cpu.Qwen4_HC_Weights {
		norm        = qwen4_f32_tensor(norm),
		down_inject = qwen4_mat_weight(down_inject),
		up          = qwen4_mat_weight(up),
		width       = state.width,
		streams     = state.streams,
		low_rank    = cfg.hc_low_rank,
		eps         = cfg.rms_epsilon,
	}
	work := cpu.Qwen4_HC_Scratch {
		normed     = s.hc_normed,
		projection = s.hc_projection,
		gate       = s.hc_gate,
	}
	cpu.qwen4_hc_mix(s.mixed, s.inject, state.res_hc, mixer, work, scratch)
}

// qwen4_hc_head runs the final stream mixer, which carries the output norm and
// has no injection projection.
@(private)
qwen4_hc_head :: proc(
	weights: ^Qwen4_Weights,
	state: ^Qwen4_State,
	scratch: ^cpu.Scratch,
) {
	cfg := &state.cfg
	s := &state.scratch
	mixer := cpu.Qwen4_HC_Weights {
		norm     = qwen4_f32_tensor(weights.output_hc_norm),
		down     = qwen4_mat_weight(weights.output_hc_down),
		up       = qwen4_mat_weight(weights.output_hc_up),
		width    = state.width,
		streams  = state.streams,
		low_rank = cfg.hc_low_rank,
		eps      = cfg.rms_epsilon,
	}
	work := cpu.Qwen4_HC_Scratch {
		normed     = s.hc_normed,
		projection = s.hc_projection,
		gate       = s.hc_gate,
	}
	cpu.qwen4_hc_mix(s.head, s.inject[:0], state.res_hc, mixer, work, scratch)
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
	cfg := &state.cfg
	s := &state.scratch
	recurrent := &state.recurrent[layer]
	qk_heads := cfg.head_count
	v_heads := cfg.ssm_time_step_rank
	head_dim := cfg.ssm_state_size
	channels := 2*cfg.ssm_inner_size
	ensure(recurrent.conv != nil && recurrent.state != nil, "Qwen4 recurrent layer has no cache")

	cpu.mat_vec(s.gdn_projected, qwen4_mat_weight(block.attn_qkv_gate), s.mixed, scratch, pool)
	// The convolution covers Q, K and V only; the output gate keeps its raw
	// projection. Splitting the merged layout therefore needs the convolved
	// prefix followed by the untouched Z rows, which is what `gdn_conv` holds.
	copy(s.gdn_conv[channels:], s.gdn_projected[channels:])
	cpu.qwen4_gdn_conv_step(
		s.gdn_conv[:channels],
		recurrent.conv,
		qwen4_f32_tensor(block.ssm_conv1d),
		s.gdn_projected[:channels],
		channels,
		cfg.ssm_conv_kernel,
	)
	cpu.qwen4_gdn_split_qkv_gate(s.gdn_q, s.gdn_k, s.gdn_v, s.gdn_z, s.gdn_conv, qk_heads, v_heads, head_dim)
	cpu.mat_vec(s.gdn_beta_alpha, qwen4_mat_weight(block.ssm_beta_alpha), s.mixed, scratch, pool)
	cpu.qwen4_gdn_compute_gates(
		s.gdn_beta,
		s.gdn_decay,
		s.gdn_beta_alpha,
		qwen4_f32_tensor(block.ssm_a),
		qwen4_f32_tensor(block.ssm_dt_bias),
	)
	cpu.qwen4_gdn_l2_norm_heads(s.gdn_q, qk_heads, head_dim, cfg.rms_epsilon)
	cpu.qwen4_gdn_l2_norm_heads(s.gdn_k, qk_heads, head_dim, cfg.rms_epsilon)
	qwen4_gdn_step(s.gdn_rec, recurrent.state, s.gdn_q, s.gdn_k, s.gdn_v, s.gdn_decay, s.gdn_beta, qk_heads, v_heads, head_dim)
	cpu.qwen4_gdn_norm_gate(
		s.gdn_gated,
		s.gdn_rec,
		s.gdn_z,
		qwen4_f32_tensor(block.ssm_norm),
		v_heads,
		head_dim,
		cfg.rms_epsilon,
	)
	cpu.mat_vec(s.layer_out, qwen4_mat_weight(block.ssm_out), s.gdn_gated, scratch, pool)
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
	cfg := &state.cfg
	s := &state.scratch
	attention := &state.attention[layer]
	ensure(attention.k != nil, "Qwen4 attention layer has no KV cache")
	n_heads := cfg.head_count
	n_kv_heads := cfg.head_count_kv
	head_dim := cfg.key_length
	kv_dim := qwen4_state_kv_dim(cfg)
	indexer_dim := qwen4_state_indexer_key_dim(cfg)
	indexer_head_dim := cfg.indexer_key_length
	kpool := qwen4_state_compress_ratio(cfg)
	ensure(kpool > 1, "Qwen4 full attention needs a QSA pool size")

	// Q, the interleaved sigmoid gate, K and V, all from the same mixed input.
	cpu.mat_vec(s.attn_q_packed, qwen4_mat_weight(block.attn_q), s.mixed, scratch, pool)
	cpu.qwen4_full_attention_split_q_gate(s.attn_q, s.attn_gate, s.attn_q_packed, n_heads, head_dim)
	cpu.mat_vec(s.attn_k, qwen4_mat_weight(block.attn_k), s.mixed, scratch, pool)
	cpu.mat_vec(s.attn_v, qwen4_mat_weight(block.attn_v), s.mixed, scratch, pool)
	cpu.qwen4_full_attention_prepare_qk(
		s.attn_q,
		s.attn_k,
		qwen4_f32_tensor(block.attn_q_norm),
		qwen4_f32_tensor(block.attn_k_norm),
		pos,
		n_heads,
		n_kv_heads,
		head_dim,
		cfg.rope_dim,
		cfg.rope_freq_base,
		cfg.rms_epsilon,
	)

	// The current cell is written before the indexer and the attention read the
	// cache, exactly like the reference's copy-then-read order.
	qwen4_store_f16(attention.k[pos*kv_dim:(pos+1)*kv_dim], s.attn_k)
	qwen4_store_f16(attention.v[pos*kv_dim:(pos+1)*kv_dim], s.attn_v)

	// QSA indexer: project the raw key, and the query with norm and rotation.
	position := [4]int{pos, pos, pos, 0}
	cpu.qwen4_qsa_project_query(
		s.idx_q,
		s.mixed,
		qwen4_f32_tensor(block.indexer_q_norm),
		qwen4_mat_weight(block.indexer_q_proj),
		position,
		cfg.indexer_head_count,
		indexer_head_dim,
		cfg.rope_dim,
		cfg.rope_sections,
		cfg.rope_freq_base,
		cfg.rms_epsilon,
		scratch,
	)
	cpu.mat_vec(s.idx_k_raw, qwen4_mat_weight(block.indexer_k_proj), s.mixed, scratch, pool)
	qwen4_store_f16(attention.idx_raw[pos*indexer_dim:pos*indexer_dim+indexer_head_dim], s.idx_k_raw)

	// A pool is only readable once its last member exists, so it is pooled when
	// the current position completes it.
	if (pos+1)%kpool == 0 {
		pool_index := pos/kpool
		members := [4]int{pool_index*kpool, pool_index*kpool, pool_index*kpool, pool_index*kpool}
		raw := attention.idx_raw[pool_index*kpool*indexer_dim:(pool_index+1)*kpool*indexer_dim]
		qwen4_load_f16(s.idx_raw_f32[:kpool*indexer_dim], raw)
		cpu.qwen4_qsa_pool_keys(
			s.idx_pooled_f32[:indexer_dim],
			s.idx_raw_f32[:kpool*indexer_dim],
			qwen4_f32_tensor(block.indexer_k_norm),
			members[:],
			1,
			kpool,
			indexer_head_dim,
			cfg.rope_dim,
			cfg.rope_sections,
			cfg.rope_freq_base,
			cfg.rms_epsilon,
		)
		qwen4_store_f16(attention.idx_pooled[pool_index*indexer_dim:(pool_index+1)*indexer_dim], s.idx_pooled_f32[:indexer_dim])
	}

	n_cells := pos+1
	n_pool := n_cells/kpool
	selected := 0
	if n_pool > 0 {
		qwen4_load_f16(s.idx_pooled_f32[:n_pool*indexer_dim], attention.idx_pooled[:n_pool*indexer_dim])
		cpu.qwen4_qsa_scores(s.idx_scores, s.idx_q, s.idx_pooled_f32, nil, n_pool, cfg.indexer_head_count, indexer_head_dim)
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
		s.attn_out,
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
	cpu.qwen4_full_attention_apply_gate(s.attn_out, s.attn_gate, n_heads, head_dim)
	cpu.mat_vec(s.layer_out, qwen4_mat_weight(block.attn_output), s.attn_out, scratch, pool)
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
) {
	cfg := &state.cfg
	s := &state.scratch
	width := state.width

	cpu.mat_vec(s.router_logits, qwen4_mat_weight(block.ffn_gate_inp), s.mixed, scratch, pool)
	top := cpu.qwen4_moe_route(s.experts, s.expert_weights, s.router_logits, s.router_probs)
	for slot in 0 ..< top {
		expert := s.experts[slot]
		gate := qwen4_expert_weight(block.ffn_gate_exps, expert, cfg.expert_ff_len)
		up := qwen4_expert_weight(block.ffn_up_exps, expert, cfg.expert_ff_len)
		cpu.mat_vec(s.expert_gate, gate, s.mixed, scratch, pool)
		cpu.mat_vec(s.expert_up, up, s.mixed, scratch, pool)
		cpu.swiglu(s.expert_buf, s.expert_gate, s.expert_up)
		down := qwen4_expert_weight(block.ffn_down_exps, expert, width)
		cpu.mat_vec(s.expert_outputs[slot*width:(slot+1)*width], down, s.expert_buf, scratch, pool)
		if residency != nil {
			_ = residency_record_access(residency, layer, expert, u64(pos))
		}
	}
	cpu.qwen4_moe_accumulate(s.routed, s.expert_outputs, s.expert_weights, top, width)

	cpu.mat_vec(s.shared_gate, qwen4_mat_weight(block.ffn_gate_shexp), s.mixed, scratch, pool)
	cpu.mat_vec(s.shared_up, qwen4_mat_weight(block.ffn_up_shexp), s.mixed, scratch, pool)
	cpu.swiglu(s.shared_buf, s.shared_gate, s.shared_up)
	cpu.mat_vec(s.shared_out, qwen4_mat_weight(block.ffn_down_shexp), s.shared_buf, scratch, pool)
	cpu.qwen4_moe_add_shared(
		s.routed,
		s.shared_out,
		qwen4_f32_tensor(block.ffn_gate_inp_shexp),
		s.mixed,
	)
	copy(s.layer_out, s.routed)
}
