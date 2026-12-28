package model

import "core:mem"
import cpu "../cpu"
import tensor "../tensor"
import tracy "../tracy"
import vk "../vk"

@(private)
PREFILL_TOKEN_BLOCK :: 128

// LFM3_Logits_Mode selects how much of the vocabulary projection a forward pass
// produces.
//
//   - `None` skips the head entirely: prefill only needs hidden state, and the
//     next chunk continues from it.
//   - `Last` projects the last token of the pass, which is the decode step.
//   - `All` projects every token, which is what a perplexity sweep scores.
LFM3_Logits_Mode :: enum {
	None,
	Last,
	All,
}

// Rows is the activation workspace of one forward pass, sized for `count`
// tokens: every slice holds `count * width` floats in token-major order.
//
// The same struct backs both paths. A decode step points it at the pre-allocated
// `LFM3_State.scratch` vectors, so it allocates nothing; a prefill points it at a
// `Batch` arena. `x` is the residual stream, `h` the mixer output, and
// `conv_out` the mixer or FFN projection result that is added back next. `x` is
// dead after that add, so the FFN norm lands in it and the residual moves to `h`
// for the rest of the block, which is why one buffer serves both roles.
//
// `ffn_gate` holds the SwiGLU activation for every token. `ffn_up` holds
// a block of up projections and is reused across blocks.
@(private)
Rows :: struct {
	count:     int,
	x:         []f32,
	h:         []f32,
	q:         []f32,
	k:         []f32,
	v:         []f32,
	attn_out:  []f32,
	attn_gate: []f32,
	bcx:       []f32,
	conv_out:  []f32,
	ffn_gate:  []f32,
	ffn_up:    []f32,
}

// Batch owns the prefill activation arena, matmul workspace and sliding-window
// staging. The staging holds the retained prefix plus the new tokens.
@(private)
Batch :: struct {
	allocator: mem.Allocator,
	arena:     []f32,
	scratch:   cpu.Scratch,
	swa_k:     []f32,
	swa_v:     []f32,
	rows:      Rows,
}

// batch_make allocates the activation arena for `count` tokens and slices it into
// the `Rows` fields. Release it with `batch_destroy`.
@(private)
batch_make :: proc(
	cfg: ^LFM3_Config,
	count: int,
	allocator := context.allocator,
	loc := #caller_location,
) -> (
	batch: Batch,
	err: mem.Allocator_Error,
) #optional_allocator_error {
	ensure(cfg != nil, "config must not be nil")
	ensure(count > 0, "a batch needs at least one token")

	embedding := cfg.embedding_length
	feed_forward := cfg.feed_forward_length
	query_dim := cfg.head_count*cfg.key_length
	kv_dim := 0
	for heads in cfg.head_count_kv {
		kv_dim = max(kv_dim, int(heads)*cfg.value_length)
	}

	batch.allocator = allocator
	defer if err != nil {
		batch_destroy(&batch)
	}

	per_token := 6*embedding + 2*query_dim + 2*kv_dim + cfg.head_count + feed_forward
	block := min(count, PREFILL_TOKEN_BLOCK)
	up_length := block*feed_forward

	arena, arena_err := make([]f32, count*per_token + up_length, allocator, loc)
	if arena_err != nil {
		return {}, arena_err
	}
	batch.arena = arena

	if count > 1 {
		max_cols := max(embedding, feed_forward, query_dim)
		cpu.scratch_init(&batch.scratch, max_cols, block, allocator, loc) or_return
		staged := cfg.sliding_window - 1 + count
		batch.swa_k = make([]f32, staged*kv_dim, allocator, loc) or_return
		batch.swa_v = make([]f32, staged*kv_dim, allocator, loc) or_return
	}

	offset := 0
	rows := &batch.rows
	rows.count = count
	rows.x = carve(arena, &offset, count*embedding)
	rows.h = carve(arena, &offset, count*embedding)
	rows.q = carve(arena, &offset, count*query_dim)
	rows.attn_out = carve(arena, &offset, count*query_dim)
	rows.k = carve(arena, &offset, count*kv_dim)
	rows.v = carve(arena, &offset, count*kv_dim)
	rows.attn_gate = carve(arena, &offset, count*cfg.head_count)
	rows.bcx = carve(arena, &offset, count*3*embedding)
	rows.conv_out = carve(arena, &offset, count*embedding)
	rows.ffn_gate = carve(arena, &offset, count*feed_forward)
	rows.ffn_up = carve(arena, &offset, up_length)
	ensure(offset == len(arena), "the batch arena size must match the carved slices")
	return batch, nil
}

// carve hands out the next `length` floats of an arena and advances the cursor.
@(private)
carve :: proc(arena: []f32, offset: ^int, length: int) -> []f32 {
	part := arena[offset^:offset^ + length]
	offset^ += length
	return part
}

// batch_destroy releases the arena. A zero `Batch`, and a second call, are
// no-ops.
@(private)
batch_destroy :: proc(batch: ^Batch) {
	if batch == nil {
		return
	}
	allocator := batch.allocator
	delete(batch.arena, allocator)
	cpu.scratch_destroy(&batch.scratch)
	delete(batch.swa_k, allocator)
	delete(batch.swa_v, allocator)
	batch^ = {}
}

// decode_rows points a `Rows` at the single-token scratch of a state, so a decode
// step allocates nothing. The result borrows `state`.
@(private)
decode_rows :: proc(state: ^LFM3_State) -> Rows {
	s := &state.scratch
	return Rows {
		count = 1,
		x = s.x,
		h = s.h,
		q = s.q,
		k = s.k,
		v = s.v,
		attn_out = s.attn_out,
		attn_gate = s.attn_gate,
		bcx = s.bcx,
		conv_out = s.conv_out,
		ffn_gate = s.ffn_gate,
		ffn_up = s.ffn_up,
	}
}

// lfm3_forward_token runs one decode step for `token_id` at absolute position
// `pos`, advancing every KV cache and convolution history of `state`.
//
// When `compute_logits` is true the vocabulary projection of this token is
// computed and the returned slice borrows `state.scratch.logits`; otherwise nil
// is returned. The call allocates nothing and borrows every argument.
lfm3_forward_token :: proc(
	w: ^LFM3_Weights,
	state: ^LFM3_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	token_id: i32,
	pos: int,
	compute_logits := true,
	embed_spans: []Embedding_Span = nil,
	last_hidden: []f32 = nil,
) -> []f32 {
	ensure(w != nil && state != nil && scratch != nil, "forward needs a model, a state and a scratch")
	tokens := [1]i32{token_id}
	rows := decode_rows(state)
	mode := compute_logits ? LFM3_Logits_Mode.Last : LFM3_Logits_Mode.None
	logits, err := forward_pass(
		w = w,
		state = state,
		scratch = scratch,
		pool = pool,
		tokens = tokens[:],
		start_pos = pos,
		rows = &rows,
		mode = mode,
		embed_spans = embed_spans,
		last_hidden = last_hidden,
	)
	ensure(err == .None, "LFM3 forward: unsupported matrix weight dtype")
	return logits
}

// lfm3_forward_batch runs `token_ids` as one prefill batch starting at
// `start_pos`, using the batched matrix products, the batched ShortConv and the
// batched attention kernels.
//
// The vocabulary projection only runs for the last token, and only when
// `compute_last_logits` is true; the returned slice borrows
// `state.scratch.logits`. Every cache of `state` is advanced by the whole batch,
// so the next position is `start_pos + len(token_ids)`.
//
// The call allocates its activation arena once per batch with the ambient
// allocator and releases it before returning; a single-token batch therefore also
// allocates, which keeps the prefill path exercised even at one token.
lfm3_forward_batch :: proc(
	w: ^LFM3_Weights,
	state: ^LFM3_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	token_ids: []i32,
	start_pos: int,
	compute_last_logits := true,
	embed_spans: []Embedding_Span = nil,
	last_hidden: []f32 = nil,
) -> []f32 {
	ensure(w != nil && state != nil && scratch != nil, "forward needs a model, a state and a scratch")
	ensure(len(token_ids) > 0, "a batch needs at least one token")

	batch, batch_err := batch_make(&w.cfg, len(token_ids))
	ensure(batch_err == nil, "cannot allocate the prefill arena")
	defer batch_destroy(&batch)

	mode := compute_last_logits ? LFM3_Logits_Mode.Last : LFM3_Logits_Mode.None
	logits, err := forward_pass(
		w = w,
		state = state,
		scratch = scratch,
		pool = pool,
		tokens = token_ids,
		start_pos = start_pos,
		rows = &batch.rows,
		mode = mode,
		batch_scratch = &batch.scratch,
		embed_spans = embed_spans,
		last_hidden = last_hidden,
		swa_k = batch.swa_k,
		swa_v = batch.swa_v,
	)
	ensure(err == .None, "LFM3 forward: unsupported matrix weight dtype")
	return logits
}

// lfm3_forward_batch_logits runs `token_ids` as one prefill batch and writes the
// logits of every token into `out`, which must hold `len(token_ids) * vocab_size`
// floats in token-major order. The result borrows `out`.
//
// This is the perplexity entry point: scoring needs the prediction that precedes
// each target token, so the whole projection must be materialized.
lfm3_forward_batch_logits :: proc(
	w: ^LFM3_Weights,
	state: ^LFM3_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	token_ids: []i32,
	start_pos: int,
	out: []f32,
) -> []f32 {
	ensure(w != nil && state != nil && scratch != nil, "forward needs a model, a state and a scratch")
	ensure(len(token_ids) > 0, "a batch needs at least one token")

	batch, batch_err := batch_make(&w.cfg, len(token_ids))
	ensure(batch_err == nil, "cannot allocate the prefill arena")
	defer batch_destroy(&batch)

	logits, err := forward_pass(
		w = w,
		state = state,
		scratch = scratch,
		pool = pool,
		tokens = token_ids,
		start_pos = start_pos,
		rows = &batch.rows,
		mode = .All,
		all_logits = out,
		batch_scratch = &batch.scratch,
		swa_k = batch.swa_k,
		swa_v = batch.swa_v,
	)
	ensure(err == .None, "LFM3 forward: unsupported matrix weight dtype")
	return logits
}

// Kernels carries the projection workspace and dispatch parameters.
@(private)
Kernels :: struct {
	scratch: ^cpu.Scratch,
	pool:    ^tensor.Thread_Pool,
	count:   int,
	lora:    ^LoRA_Adapter,
}

// forward_pass is the whole LFM3 graph for `len(tokens)` tokens: embedding,
// 24 mixer/FFN blocks, the final RMSNorm and the
// tied vocabulary projection.
//
// Every operation writes into a buffer of `rows` and reads another one, so the
// pass allocates nothing. `state.pos` is advanced to `start_pos + count`.
@(private)
forward_pass :: proc(
	w: ^LFM3_Weights,
	state: ^LFM3_State,
	scratch: ^cpu.Scratch,
	pool: ^tensor.Thread_Pool,
	tokens: []i32,
	start_pos: int,
	rows: ^Rows,
	mode: LFM3_Logits_Mode,
	all_logits: []f32 = nil,
	batch_scratch: ^cpu.Scratch = nil,
	swa_k: []f32 = nil,
	swa_v: []f32 = nil,
	embed_spans: []Embedding_Span = nil,
	last_hidden: []f32 = nil,
	decision: ^Decision_Set = nil,
	verify: ^LFM3_Cpu_DFlash2_State = nil,
) -> (logits: []f32, err: cpu.Matmul_Error) {
	tracy.zone("lfm3.forward")
	defer vk.mem_sample()
	cfg := &w.cfg
	count := len(tokens)
	embedding := cfg.embedding_length
	head_dim := cfg.key_length
	heads := cfg.head_count
	epsilon := cfg.rms_epsilon
	rope_rot := cfg.rope_dim

	ensure(rows.count == count, "the activation rows must cover every token")
	if decision == nil {
		ensure(start_pos + count <= state.max_seq, "the pass exceeds the state sequence budget")
		ensure(len(state.kv) == cfg.block_count, "the state does not match the model")
	}

	kernels := Kernels{scratch = scratch, pool = pool, count = count, lora = w.lora}
	if count > 1 {
		kernels.scratch = batch_scratch
	}

	ensure(last_hidden == nil || len(last_hidden) == embedding, "last_hidden must hold one embedding row")

	// Embedding lookup for every token of the pass; `embed_spans` rows (indexed
	// from the first token of the pass) replace the token embedding.
	for token, t in tokens {
		ensure(int(token) >= 0 && int(token) < w.token_embd.rows, "token id is outside the vocabulary")
		row := rows.x[t*embedding:(t+1)*embedding]
		if span_row, found := resolve_embed_row(embed_spans, t, embedding); found {
			copy(row, span_row)
			continue
		}
		cpu.embed_row(w.token_embd.data, w.token_embd.dtype, int(token), w.token_embd.cols, row)
	}

	rope_factors: []f32
	if w.rope_freqs.info != nil {
		if factors, ok := tensor_view_f32(w.rope_freqs); ok {
			rope_factors = factors
		}
	}

	for layer_index in 0 ..< len(w.layers) {
		tracy.zone("lfm3.layer", u64(layer_index))
		layer := &w.layers[layer_index]
		ensure(layer.kind == lfm3_layer_kind(cfg, layer_index), "layer kind disagrees with the config")

		// Mixer norm: `h = rms_norm(x)`.
		attn_norm, attn_norm_ok := float_vector(layer.attn_norm)
		ensure(attn_norm_ok, "the mixer norm must be F32")
		rows_norm(pool, rows.h, rows.x, attn_norm, epsilon, count, embedding)

		switch layer.kind {
		case .ShortConv:
			tracy.zone("lfm3.shortconv")
			project(&kernels, rows.bcx, rows.h, layer.shortconv_in_proj) or_return
			kernel, kernel_ok := float_vector(layer.shortconv_conv)
			ensure(kernel_ok, "the ShortConv kernel must be F32")
			history, taps: []f32
			if decision != nil {
				history, taps = decision.history, decision.taps
				mem.zero_slice(history)
			} else {
				history, taps = state.conv[layer_index].state, state.scratch.conv_weight
			}
			if verify != nil {
				weight := layer.shortconv_conv_t
				if len(weight) == 0 {
					cpu.shortconv_transpose_weight(taps, kernel, embedding, cfg.shortconv_l_cache)
					weight = taps
				}
				lfm3_cpu_tree_conv(verify, layer_index, history, weight, rows)
			} else if len(layer.shortconv_conv_t) > 0 {
				cpu.shortconv_prefill(
					history,
					layer.shortconv_conv_t,
					rows.bcx,
					rows.conv_out,
					count,
					embedding,
					cfg.shortconv_l_cache,
				)
			} else {
				shortconv_rows(
					history,
					kernel,
					taps,
					rows.bcx,
					rows.conv_out,
					count,
					embedding,
					cfg.shortconv_l_cache,
				)
			}
			project(&kernels, rows.h, rows.conv_out, layer.shortconv_out_proj) or_return
		case .Full_Attn, .SWA_Attn:
			tracy.zone("lfm3.attention")
			kv_heads := int(cfg.head_count_kv[layer_index])
			kv_dim := kv_heads*cfg.value_length
			if count == 1 {
				cpu.mat_vec4(
					rows.q, rows.k[:kv_dim], rows.v[:kv_dim], rows.attn_gate,
					mat_weight(layer.attn_q), mat_weight(layer.attn_k),
					mat_weight(layer.attn_v), mat_weight(layer.attn_gate),
					rows.h, kernels.scratch, kernels.pool,
				) or_return
				lora_apply_view(kernels.lora, rows.q, rows.h, layer.attn_q, 1)
				lora_apply_view(kernels.lora, rows.k[:kv_dim], rows.h, layer.attn_k, 1)
				lora_apply_view(kernels.lora, rows.v[:kv_dim], rows.h, layer.attn_v, 1)
				lora_apply_view(kernels.lora, rows.attn_gate, rows.h, layer.attn_gate, 1)
			} else {
				project(&kernels, rows.q, rows.h, layer.attn_q) or_return
				project(&kernels, rows.k[:count*kv_dim], rows.h, layer.attn_k) or_return
				project(&kernels, rows.v[:count*kv_dim], rows.h, layer.attn_v) or_return
			}

			q_norm, q_norm_ok := float_vector(layer.attn_q_norm)
			k_norm, k_norm_ok := float_vector(layer.attn_k_norm)
			ensure(q_norm_ok && k_norm_ok, "the attention head norms must be F32")
			rows_head_norm(pool, rows.q, q_norm, heads, head_dim, epsilon, count)
			rows_head_norm(pool, rows.k, k_norm, kv_heads, head_dim, epsilon, count)

			// SWA layers rotate with the 1e4 base and no factors; full attention
			// layers use 1e6 with the partial-RoPE factor table.
			freq_base := cfg.rope_freq_base
			factors := rope_factors
			if layer.kind == .SWA_Attn {
				freq_base = cfg.rope_freq_base_swa
				factors = nil
			}
			depths: []i32
			if verify != nil {
				depths = verify.tree.depth[:count]
			}
			rows_rope(pool, rows.q, start_pos, heads, head_dim, rope_rot, freq_base, factors, count, depths)
			rows_rope(
				pool,
				rows.k[:count*kv_dim],
				start_pos,
				kv_heads,
				head_dim,
				rope_rot,
				freq_base,
				factors,
				count,
				depths,
			)

			cache: ^LFM3_KV_Cache
			scopes: []i32
			if decision != nil {
				scopes = decision.scopes
			} else {
				cache = &state.kv[layer_index]
			}
			attention_rows(
				cache = cache,
				scopes = scopes,
				q = rows.q,
				k = rows.k[:count*kv_dim],
				v = rows.v[:count*kv_dim],
				out = rows.attn_out,
				count = count,
				start_pos = start_pos,
				heads = heads,
				kv_heads = kv_heads,
				head_dim = head_dim,
				sliding_window = layer.kind == .SWA_Attn ? cfg.sliding_window : 0,
				staging_k = swa_k,
				staging_v = swa_v,
				pool = pool,
				verify = verify,
				layer_index = layer_index,
			)

			if count != 1 {
				project(&kernels, rows.attn_gate, rows.h, layer.attn_gate) or_return
			}
			rows_attn_gate(pool, rows.attn_out, rows.attn_gate, heads, head_dim, count)
			project(&kernels, rows.h, rows.attn_out, layer.attn_output) or_return
		}

		// Sandwich norms wrap the mixer and the FFN, and both residuals add the
		// pre-norm input back.
		if layer.has_post_attention_norm {
			post_attention, post_attention_ok := float_vector(layer.post_attention_norm)
			ensure(post_attention_ok, "post attention norm must be F32")
			rows_norm(pool, rows.h, rows.h, post_attention, epsilon, count, embedding)
		}
		rows_add(pool, rows.h, rows.h, rows.x, count, embedding)

		// `x` is dead once the residual add consumed it, so the FFN norm lands
		// there and the residual stream moves to `h` until the FFN result is
		// added back at the end of the block.
		{
			tracy.zone("lfm3.mlp")
			ffn_norm, ffn_norm_ok := float_vector(layer.ffn_norm)
			ensure(ffn_norm_ok, "the FFN norm must be F32")
			rows_norm(pool, rows.x, rows.h, ffn_norm, epsilon, count, embedding)
			project_pair_swiglu(&kernels, rows, layer.ffn_gate, layer.ffn_up) or_return
			project(&kernels, rows.conv_out, rows.ffn_gate, layer.ffn_down) or_return

			if layer.has_post_ffw_norm {
				post_ffw, post_ffw_ok := float_vector(layer.post_ffw_norm)
				ensure(post_ffw_ok, "post FFN norm must be F32")
				rows_norm(pool, rows.conv_out, rows.conv_out, post_ffw, epsilon, count, embedding)
			}
			rows_add(pool, rows.x, rows.conv_out, rows.h, count, embedding)
		}
		if state != nil && len(state.tap_layers) > 0 && len(state.tap_buf) > 0 {
			for layer_id, tap in state.tap_layers {
				if int(layer_id) == layer_index {
					for row in 0..<count {
						offset := (row*len(state.tap_layers) + tap)*embedding
						copy(state.tap_buf[offset:][:embedding], rows.x[row*embedding:][:embedding])
					}
				}
			}
		}
	}

	output_norm, output_norm_ok := float_vector(w.output_norm)
	ensure(output_norm_ok, "the output norm must be F32")

	switch mode {
	case .None:
		if last_hidden != nil {
			rows_norm(pool, last_hidden, rows.x[(count - 1)*embedding:][:embedding], output_norm, epsilon, 1, embedding)
		}
	case .Last:
		dst := state.scratch.logits
		last := rows.x[(count - 1)*embedding:][:embedding]
		rows_norm(pool, last, last, output_norm, epsilon, 1, embedding)
		if last_hidden != nil {
			copy(last_hidden, last)
		}
		kernels.count = 1
		kernels.scratch = scratch
		project(&kernels, dst, last, w.output) or_return
		logits = dst
	case .All:
		vocab := w.output.rows
		ensure(len(all_logits) >= count*vocab, "the logits buffer must cover every token")
		rows_norm(pool, rows.x, rows.x, output_norm, epsilon, count, embedding)
		if last_hidden != nil {
			copy(last_hidden, rows.x[(count - 1)*embedding:][:embedding])
		}
		dst := all_logits[:count*vocab]
		project(&kernels, dst, rows.x, w.output) or_return
		logits = dst
	}
	if state != nil && verify == nil {
		state.pos = start_pos + count
	}
	return logits, .None
}

// attention_rows updates the model's cache and passes contiguous rows to the
// CPU kernel. A multi-token ring pass stages history in chronological order.
@(private)
attention_rows :: proc(
	cache: ^LFM3_KV_Cache,
	q, k, v, out: []f32,
	count, start_pos, heads, kv_heads, head_dim: int,
	sliding_window: int,
	staging_k, staging_v: []f32,
	pool: ^tensor.Thread_Pool,
	scopes: []i32 = nil,
	verify: ^LFM3_Cpu_DFlash2_State = nil,
	layer_index: int = 0,
) {
	cfg := cpu.attention_config(heads, kv_heads, head_dim, sliding_window)
	if verify != nil {
		lfm3_cpu_tree_attention(verify, layer_index, cache, q, k, v, out, start_pos, cfg, staging_k, staging_v)
		return
	}
	if len(scopes) > 0 {
		cpu.gqa_attention_cached_f32(out, q, k, v, kv_heads*head_dim, 0, count, cfg, pool, scopes)
		return
	}
	kv_dim := cache.dim
	if cache.k_data != nil || cache.v_data != nil {
		keys := cpu.KV_Rows{cache.k_type, cache.k_data, cache.k}
		values := cpu.KV_Rows{cache.v_type, cache.v_data, cache.v}
		width := heads*head_dim
		for token in 0..<count {
			lfm3_kv_store(cache, start_pos + token, k[token*kv_dim:][:kv_dim], v[token*kv_dim:][:kv_dim])
			if cache.ring {
				cpu.gqa_attention_packed(
					out[token*width:][:width], q[token*width:][:width], keys, values,
					min(start_pos+token, cache.slots-1), 1, cfg, pool,
				)
			}
		}
		if !cache.ring {
			cpu.gqa_attention_packed(out, q, keys, values, start_pos, count, cfg, pool)
		}
		return
	}
	if !cache.ring || count == 1 {
		for token in 0..<count {
			lfm3_kv_store(cache, start_pos + token, k[token*kv_dim:][:kv_dim], v[token*kv_dim:][:kv_dim])
		}
		query_row := min(start_pos, cache.slots - 1)
		cpu.gqa_attention_cached_f32(out, q, cache.k, cache.v, kv_dim, query_row, count, cfg, pool)
		return
	}

	prefix := min(start_pos, cache.slots - 1)
	staged := prefix + count
	ensure(len(staging_k) >= staged*kv_dim, "the sliding-window staging buffer is too small")
	ensure(len(staging_v) >= staged*kv_dim, "the sliding-window staging buffer is too small")
	for index in 0..<prefix {
		position := start_pos - prefix + index
		key, value := lfm3_kv_rows(cache, lfm3_kv_slot(cache, position))
		copy(staging_k[index*kv_dim:][:kv_dim], key)
		copy(staging_v[index*kv_dim:][:kv_dim], value)
	}
	copy(staging_k[prefix*kv_dim:staged*kv_dim], k[:count*kv_dim])
	copy(staging_v[prefix*kv_dim:staged*kv_dim], v[:count*kv_dim])
	cpu.gqa_attention_cached_f32(out, q, staging_k, staging_v, kv_dim, prefix, count, cfg, pool)

	for token in max(0, count - cache.slots)..<count {
		lfm3_kv_store(cache, start_pos + token, k[token*kv_dim:][:kv_dim], v[token*kv_dim:][:kv_dim])
	}
}

@(private)
shortconv_rows :: proc(
	history, kernel, tap_major, bcx, out: []f32,
	count, channels, l_cache: int,
) {
	cpu.shortconv_transpose_weight(tap_major, kernel, channels, l_cache)
	cpu.shortconv_prefill(history, tap_major, bcx, out, count, channels, l_cache)
}

// Row_Op is the element-wise operation a `Row_Job` applies per token.
@(private)
Row_Op :: enum u8 {
	Norm,
	Head_Norm,
	Add,
	SwiGLU,
	Rope,
	Gate,
}

// Row_Job applies one element-wise kernel to every token row of a buffer. The
// same struct backs all of them so a pass needs one body instead of six; the
// fields a given operation does not read stay zero.
@(private)
Row_Job :: struct {
	depths: []i32,
	op:       Row_Op,
	count:    int,
	width:    int,
	dst:      []f32,
	src:      []f32,
	aux:      []f32,
	weight:   []f32,
	eps:      f32,
	heads:    int,
	head_dim: int,
	n_rot:    int,
	freq_base: f32,
	factors:  []f32,
	pos0:     int,
}

@(private)
row_op_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Row_Job)(user_data)
	width := job.width
	for t in start ..< end {
		row := t*width
		switch job.op {
		case .Norm:
			cpu.rms_norm(job.dst[row:row + width], job.src[row:row + width], job.weight, job.eps)
		case .Head_Norm:
			cpu.rms_norm_heads(job.dst[row:], job.weight, job.heads, job.head_dim, job.eps)
		case .Add:
			cpu.vec_add(job.dst[row:row + width], job.src[row:row + width], job.aux[row:row + width])
		case .SwiGLU:
			cpu.swiglu_simd(job.dst[row:row + width], job.src[row:row + width], job.aux[row:row + width])
		case .Rope:
			position := job.pos0 + (len(job.depths) > 0 ? int(job.depths[t]) : t)
			cpu.rope_neox_heads(
				job.dst[row:],
				position,
				job.heads,
				job.head_dim,
				job.n_rot,
				job.freq_base,
				job.factors,
			)
		case .Gate:
			cpu.sigmoid_mul_heads(job.dst[row:], job.aux[t*job.heads:], job.heads, job.head_dim)
		}
	}
}

// apply_rows runs one row operation over `count` tokens, spreading the rows over
// the pool once there is enough work to pay for the dispatch.
@(private)
apply_rows :: proc(pool: ^tensor.Thread_Pool, job: ^Row_Job) {
	if job.count <= 1 || job.count < 8 || pool == nil || pool.num_threads <= 1 {
		row_op_body(0, job.count, 0, rawptr(job))
		return
	}
	tensor.parallel_for(pool, job.count, rawptr(job), row_op_body)
}

@(private)
rows_norm :: proc(
	pool: ^tensor.Thread_Pool,
	dst, src, weight: []f32,
	eps: f32,
	count, width: int,
) {
	job := Row_Job {
		op     = .Norm,
		count  = count,
		width  = width,
		dst    = dst,
		src    = src,
		weight = weight,
		eps    = eps,
	}
	apply_rows(pool, &job)
}

@(private)
rows_head_norm :: proc(
	pool: ^tensor.Thread_Pool,
	x, weight: []f32,
	heads, head_dim: int,
	eps: f32,
	count: int,
) {
	job := Row_Job {
		op       = .Head_Norm,
		count    = count,
		width    = heads*head_dim,
		dst      = x,
		weight   = weight,
		eps      = eps,
		heads    = heads,
		head_dim = head_dim,
	}
	apply_rows(pool, &job)
}

@(private)
rows_add :: proc(
	pool: ^tensor.Thread_Pool,
	dst, a, b: []f32,
	count, width: int,
) {
	job := Row_Job {
		op    = .Add,
		count = count,
		width = width,
		dst   = dst,
		src   = a,
		aux   = b,
	}
	apply_rows(pool, &job)
}

@(private)
rows_rope :: proc(
	pool: ^tensor.Thread_Pool,
	x: []f32,
	pos0, heads, head_dim, n_rot: int,
	freq_base: f32,
	factors: []f32,
	count: int,
	depths: []i32 = nil,
) {
	job := Row_Job {
		depths   = depths,
		op        = .Rope,
		count     = count,
		width     = heads*head_dim,
		dst       = x,
		heads     = heads,
		head_dim  = head_dim,
		n_rot     = n_rot,
		freq_base = freq_base,
		factors   = factors,
		pos0      = pos0,
	}
	apply_rows(pool, &job)
}

@(private)
rows_attn_gate :: proc(
	pool: ^tensor.Thread_Pool,
	x, gate: []f32,
	heads, head_dim: int,
	count: int,
) {
	job := Row_Job {
		op       = .Gate,
		count    = count,
		width    = heads*head_dim,
		dst      = x,
		aux      = gate,
		heads    = heads,
		head_dim = head_dim,
	}
	apply_rows(pool, &job)
}

// mat_weight exposes a weight view as the kernel argument the CPU package takes.
@(private)
mat_weight :: proc(view: Tensor_View) -> cpu.Mat_Weight {
	return cpu.Mat_Weight{data = view.data, dtype = view.dtype, rows = view.rows, cols = view.cols}
}

// project multiplies token-major activation rows by one weight matrix.
@(private)
project :: proc(k: ^Kernels, dst, src: []f32, view: Tensor_View) -> cpu.Matmul_Error {
	ensure(len(dst) >= k.count*view.rows, "the projection destination is too small")
	ensure(len(src) >= k.count*view.cols, "the projection source is too short")
	weight := mat_weight(view)
	if k.count == 1 {
		mat_err := cpu.mat_vec(dst, weight, src, k.scratch, k.pool)
		if mat_err != .None {
			return mat_err
		}
		lora_apply_view(k.lora, dst, src, view, 1)
		return .None
	}
	block := k.scratch.max_rows
	ensure(block > 0, "the prefill projection needs matmul scratch")
	for first := 0; first < k.count; first += block {
		count := min(block, k.count - first)
		cpu.mat_mul(dst[first*view.rows:], weight, src[first*view.cols:], count, k.scratch, k.pool) or_return
	}
	if k.lora != nil {
		lora_apply_view(k.lora, dst, src, view, k.count)
	}
	return .None
}

// project_pair_swiglu writes the activated FFN gate in place.
@(private)
project_pair_swiglu :: proc(k: ^Kernels, rows: ^Rows, gate, up: Tensor_View) -> cpu.Matmul_Error {
	ensure(gate.rows == up.rows && gate.cols == up.cols, "the paired FFN weights must match")
	gate_weight := mat_weight(gate)
	up_weight := mat_weight(up)
	if k.count == 1 {
		gate_out := rows.ffn_gate[:gate.rows]
		up_out := rows.ffn_up[:up.rows]
		cpu.mat_vec_pair(gate_out, up_out, gate_weight, up_weight, rows.x, k.scratch, k.pool) or_return
		lora_apply_view(k.lora, gate_out, rows.x, gate, 1)
		lora_apply_view(k.lora, up_out, rows.x, up, 1)
		cpu.swiglu_simd(gate_out, gate_out, up_out)
		return .None
	}

	block := k.scratch.max_rows
	for first := 0; first < k.count; first += block {
		count := min(block, k.count - first)
		src := rows.x[first*gate.cols:]
		gate_out := rows.ffn_gate[first*gate.rows:][:count*gate.rows]
		up_out := rows.ffn_up[:count*up.rows]
		cpu.mat_mul(gate_out, gate_weight, src, count, k.scratch, k.pool) or_return
		cpu.mat_mul(up_out, up_weight, src, count, k.scratch, k.pool) or_return
		if k.lora != nil {
			lora_apply_view(k.lora, gate_out, src, gate, count)
			lora_apply_view(k.lora, up_out, src, up, count)
		}
		cpu.swiglu_simd(gate_out, gate_out, up_out)
	}
	return .None
}

// float_vector exposes an F32 tensor view as weights for a norm or convolution.
@(private)
float_vector :: proc(view: Tensor_View) -> ([]f32, bool) {
	return tensor_view_f32(view)
}
