package model

import "core:math"
import "core:mem"
import "core:simd"
import "core:slice"
import cpu "../cpu"
import quant "../quant"
import tensor "../tensor"

// MATMUL_ROWS_PER_TILE is how many output rows one batch tile keeps live so the
// activation block is loaded once for all of them.
MATMUL_ROWS_PER_TILE :: 4

// DEQUANT_ROW_CHUNK is the number of elements one dequantization step produces
// for the dtypes without a fixed block size (F16 and BF16). Every quantized block
// the model accepts holds at most 256 elements.
DEQUANT_ROW_CHUNK :: 256

// The matrix products use full-precision F32 activations, matching llama.cpp's
// CPU reference: its quantized weights are multiplied by the float activation
// row, so quantizing the activation to Q8_K first (as `cpu.mat_mul` does) shifts
// every logit by ~0.4% and loses the parity this model is verified against. The
// kernels below therefore dequantize one weight block at a time into a stack
// buffer and run a full-precision dot; the block is reused for every token of a
// batch so a prefill only dequantizes each weight once.
//
// The `cpu.Scratch` every entry point takes belongs to the backend contract. This
// path needs no quantized-activation workspace, so nothing reads it.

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
// `Batch` arena. `h` is also the mixer output and the FFN down projection output,
// because each of those is consumed before the next one is written, and it never
// aliases a projection source: the input to a matrix product is always a
// different buffer.
@(private)
Rows :: struct {
	count:     int,
	x:         []f32,
	xin:       []f32,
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
	ffn_buf:   []f32,
}

// Batch is the heap arena a prefill needs: the `Rows` of `count` tokens plus the
// linear sliding-window staging buffers.
//
// The staging buffers hold `sliding_window - 1 + count` rows, which is the prefix
// a ring cache contributes plus the tokens of this pass. A decode step never
// builds a `Batch`, so it never allocates.
@(private)
Batch :: struct {
	allocator: mem.Allocator,
	arena:     []f32,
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

	per_token := 4*embedding + 2*query_dim + 2*kv_dim + cfg.head_count + 3*embedding + 3*feed_forward
	arena, arena_err := make([]f32, count*per_token, allocator, loc)
	if arena_err != nil {
		return {}, arena_err
	}
	batch.arena = arena

	if count > 1 {
		staged := cfg.sliding_window - 1 + count
		batch.swa_k = make([]f32, staged*kv_dim, allocator, loc) or_return
		batch.swa_v = make([]f32, staged*kv_dim, allocator, loc) or_return
	}

	offset := 0
	rows := &batch.rows
	rows.count = count
	rows.x = carve(arena, &offset, count*embedding)
	rows.xin = carve(arena, &offset, count*embedding)
	rows.h = carve(arena, &offset, count*embedding)
	rows.conv_out = carve(arena, &offset, count*embedding)
	rows.q = carve(arena, &offset, count*query_dim)
	rows.attn_out = carve(arena, &offset, count*query_dim)
	rows.k = carve(arena, &offset, count*kv_dim)
	rows.v = carve(arena, &offset, count*kv_dim)
	rows.attn_gate = carve(arena, &offset, count*cfg.head_count)
	rows.bcx = carve(arena, &offset, count*3*embedding)
	rows.ffn_gate = carve(arena, &offset, count*feed_forward)
	rows.ffn_up = carve(arena, &offset, count*feed_forward)
	rows.ffn_buf = carve(arena, &offset, count*feed_forward)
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
		xin = s.xin,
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
		ffn_buf = s.ffn_buf,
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
) -> []f32 {
	ensure(w != nil && state != nil && scratch != nil, "forward needs a model, a state and a scratch")
	tokens := [1]i32{token_id}
	rows := decode_rows(state)
	mode := compute_logits ? LFM3_Logits_Mode.Last : LFM3_Logits_Mode.None
	return forward_pass(
		w = w,
		state = state,
		scratch = scratch,
		pool = pool,
		tokens = tokens[:],
		start_pos = pos,
		rows = &rows,
		mode = mode,
	)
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
) -> []f32 {
	ensure(w != nil && state != nil && scratch != nil, "forward needs a model, a state and a scratch")
	ensure(len(token_ids) > 0, "a batch needs at least one token")

	batch, batch_err := batch_make(&w.cfg, len(token_ids))
	ensure(batch_err == nil, "cannot allocate the prefill arena")
	defer batch_destroy(&batch)

	mode := compute_last_logits ? LFM3_Logits_Mode.Last : LFM3_Logits_Mode.None
	return forward_pass(
		w = w,
		state = state,
		scratch = scratch,
		pool = pool,
		tokens = token_ids,
		start_pos = start_pos,
		rows = &batch.rows,
		mode = mode,
		swa_k = batch.swa_k,
		swa_v = batch.swa_v,
	)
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

	return forward_pass(
		w = w,
		state = state,
		scratch = scratch,
		pool = pool,
		tokens = token_ids,
		start_pos = start_pos,
		rows = &batch.rows,
		mode = .All,
		all_logits = out,
		swa_k = batch.swa_k,
		swa_v = batch.swa_v,
	)
}

// forward_pass is the whole LFM3 graph for `len(tokens)` tokens: embedding,
// 24 mixer/FFN blocks in the order of `lfm3_spec.md`, the final RMSNorm and the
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
	swa_k: []f32 = nil,
	swa_v: []f32 = nil,
) -> []f32 {
	cfg := &w.cfg
	count := len(tokens)
	embedding := cfg.embedding_length
	feed_forward := cfg.feed_forward_length
	head_dim := cfg.key_length
	heads := cfg.head_count
	query_dim := heads*head_dim
	epsilon := cfg.rms_epsilon
	rope_rot := cfg.rope_dim

	ensure(rows.count == count, "the activation rows must cover every token")
	ensure(start_pos + count <= state.max_seq, "the pass exceeds the state sequence budget")
	ensure(len(state.kv) == cfg.block_count, "the state does not match the model")

	// Embedding lookup for every token of the pass.
	for token, t in tokens {
		ensure(int(token) >= 0 && int(token) < w.token_embd.rows, "token id is outside the vocabulary")
		row := rows.x[t*embedding:(t+1)*embedding]
		cpu.embed_row(w.token_embd.data, w.token_embd.dtype, int(token), w.token_embd.cols, row)
	}

	rope_factors: []f32
	if w.rope_freqs.info != nil {
		if factors, ok := tensor_view_f32(w.rope_freqs); ok {
			rope_factors = factors
		}
	}

	for layer_index in 0 ..< len(w.layers) {
		layer := &w.layers[layer_index]
		ensure(layer.kind == lfm3_layer_kind(cfg, layer_index), "layer kind disagrees with the config")

		// Residual copy, then the mixer norm.
		copy(rows.xin[:count*embedding], rows.x[:count*embedding])
		attn_norm, attn_norm_ok := float_vector(layer.attn_norm)
		ensure(attn_norm_ok, "the mixer norm must be F32")
		for t in 0 ..< count {
			cpu.rms_norm(
				rows.h[t*embedding:(t+1)*embedding],
				rows.x[t*embedding:(t+1)*embedding],
				attn_norm,
				epsilon,
			)
		}

		switch layer.kind {
		case .ShortConv:
			project(rows.bcx, rows.h, layer.shortconv_in_proj, count, pool)
			kernel, kernel_ok := float_vector(layer.shortconv_conv)
			ensure(kernel_ok, "the ShortConv kernel must be F32")
			shortconv_forward(
				state.conv[layer_index].state,
				kernel,
				rows.bcx,
				rows.conv_out,
				count,
				embedding,
				cfg.shortconv_l_cache,
			)
			project(rows.h, rows.conv_out, layer.shortconv_out_proj, count, pool)
		case .Full_Attn, .SWA_Attn:
			kv_heads := int(cfg.head_count_kv[layer_index])
			kv_dim := kv_heads*cfg.value_length
			project(rows.q, rows.h, layer.attn_q, count, pool)
			project(rows.k[:count*kv_dim], rows.h, layer.attn_k, count, pool)
			project(rows.v[:count*kv_dim], rows.h, layer.attn_v, count, pool)

			q_norm, q_norm_ok := float_vector(layer.attn_q_norm)
			k_norm, k_norm_ok := float_vector(layer.attn_k_norm)
			ensure(q_norm_ok && k_norm_ok, "the attention head norms must be F32")
			for t in 0 ..< count {
				cpu.rms_norm_heads(rows.q[t*query_dim:], q_norm, heads, head_dim, epsilon)
				cpu.rms_norm_heads(rows.k[t*kv_dim:], k_norm, kv_heads, head_dim, epsilon)
			}

			// SWA layers rotate with the 1e4 base and no factors; full attention
			// layers use 1e6 with the partial-RoPE factor table.
			freq_base := cfg.rope_freq_base
			factors := rope_factors
			if layer.kind == .SWA_Attn {
				freq_base = cfg.rope_freq_base_swa
				factors = nil
			}
			for t in 0 ..< count {
				position := start_pos + t
				cpu.rope_neox_heads(
					rows.q[t*query_dim:],
					position,
					heads,
					head_dim,
					rope_rot,
					freq_base,
					factors,
				)
				cpu.rope_neox_heads(
					rows.k[t*kv_dim:],
					position,
					kv_heads,
					head_dim,
					rope_rot,
					freq_base,
					factors,
				)
			}

			attention_rows(
				cache = &state.kv[layer_index],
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
			)

			project(rows.attn_gate, rows.h, layer.attn_gate, count, pool)
			for t in 0 ..< count {
				cpu.sigmoid_mul_heads(
					rows.attn_out[t*query_dim:],
					rows.attn_gate[t*heads:],
					heads,
					head_dim,
				)
			}
			project(rows.h, rows.attn_out, layer.attn_output, count, pool)
		}

		// Sandwich norms wrap the mixer and the FFN, and both residuals add the
		// pre-norm input back.
		if layer.has_post_attention_norm {
			post_attention, post_attention_ok := float_vector(layer.post_attention_norm)
			ensure(post_attention_ok, "post attention norm must be F32")
			for t in 0 ..< count {
				cpu.rms_norm(
					rows.h[t*embedding:(t+1)*embedding],
					rows.h[t*embedding:(t+1)*embedding],
					post_attention,
					epsilon,
				)
			}
		}
		for t in 0 ..< count {
			cpu.vec_add(
				rows.h[t*embedding:(t+1)*embedding],
				rows.h[t*embedding:(t+1)*embedding],
				rows.xin[t*embedding:(t+1)*embedding],
			)
		}

		ffn_norm, ffn_norm_ok := float_vector(layer.ffn_norm)
		ensure(ffn_norm_ok, "the FFN norm must be F32")
		for t in 0 ..< count {
			cpu.rms_norm(
				rows.xin[t*embedding:(t+1)*embedding],
				rows.h[t*embedding:(t+1)*embedding],
				ffn_norm,
				epsilon,
			)
		}
		project(rows.ffn_gate, rows.xin, layer.ffn_gate, count, pool)
		project(rows.ffn_up, rows.xin, layer.ffn_up, count, pool)
		for t in 0 ..< count {
			cpu.swiglu(
				rows.ffn_buf[t*feed_forward:(t+1)*feed_forward],
				rows.ffn_gate[t*feed_forward:(t+1)*feed_forward],
				rows.ffn_up[t*feed_forward:(t+1)*feed_forward],
			)
		}
		project(rows.conv_out, rows.ffn_buf, layer.ffn_down, count, pool)

		if layer.has_post_ffw_norm {
			post_ffw, post_ffw_ok := float_vector(layer.post_ffw_norm)
			ensure(post_ffw_ok, "post FFN norm must be F32")
			for t in 0 ..< count {
				cpu.rms_norm(
					rows.conv_out[t*embedding:(t+1)*embedding],
					rows.conv_out[t*embedding:(t+1)*embedding],
					post_ffw,
					epsilon,
				)
			}
		}
		for t in 0 ..< count {
			cpu.vec_add(
				rows.x[t*embedding:(t+1)*embedding],
				rows.conv_out[t*embedding:(t+1)*embedding],
				rows.h[t*embedding:(t+1)*embedding],
			)
		}
	}

	state.pos = start_pos + count

	output_norm, output_norm_ok := float_vector(w.output_norm)
	ensure(output_norm_ok, "the output norm must be F32")
	for t in 0 ..< count {
		cpu.rms_norm(
			rows.x[t*embedding:(t+1)*embedding],
			rows.x[t*embedding:(t+1)*embedding],
			output_norm,
			epsilon,
		)
	}

	logits := state.scratch.logits
	switch mode {
	case .None:
		return nil
	case .Last:
		f32_matmul(
			logits,
			rows.x[(count - 1)*embedding:],
			w.output,
			1,
			pool,
		)
		return logits
	case .All:
		vocab := w.output.rows
		ensure(len(all_logits) >= count*vocab, "the logits buffer must cover every token")
		f32_matmul(
			all_logits[:count*vocab],
			rows.x[:count*embedding],
			w.output,
			count,
			pool,
		)
		return all_logits[:count*vocab]
	}
	return nil
}

// attention_rows stores the batch key/value rows and computes grouped-query
// attention into `out`.
//
// A full-attention cache is a linear `[position][kv_dim]` table, so the CPU
// kernel indexes it directly. A sliding-window cache is a ring of exactly
// `sliding_window` rows: a single token scans the whole ring in slot order, which
// is the whole visible window once it wraps, and a batch rebuilds the same window
// linearly in `staging_k`/`staging_v` before handing the last rows back to the
// ring.
@(private)
attention_rows :: proc(
	cache: ^LFM3_KV_Cache,
	q, k, v, out: []f32,
	count, start_pos, heads, kv_heads, head_dim: int,
	sliding_window: int,
	staging_k, staging_v: []f32,
	pool: ^tensor.Thread_Pool,
) {
	scale := 1.0/math.sqrt_f32(f32(head_dim))
	if sliding_window <= 0 {
		view := cpu.KV_Cache {
			dtype   = .F32,
			max_seq = cache.slots,
			kv_dim  = cache.dim,
			k_data  = slice.reinterpret([]u8, cache.k),
			v_data  = slice.reinterpret([]u8, cache.v),
		}
		attention := cpu.attention_config(heads, kv_heads, head_dim)
		if count == 1 {
			cpu.gqa_attention_step(out, q, k, v, &view, start_pos, attention, pool)
		} else {
			cpu.gqa_attention_prefill(out, q, k, v, &view, start_pos, count, attention, pool)
		}
		return
	}

	kv_dim := cache.dim
	if count == 1 {
		lfm3_kv_store(cache, start_pos, k[:kv_dim], v[:kv_dim])
		// The ring holds the last `cache.slots` positions in slot order. A wrapped
		// ring is the whole visible window, so scanning every slot in slot order is
		// the same sum as scanning the window in position order.
		visible := min(start_pos + 1, cache.slots)
		job := Swa_Job {
			out       = out,
			q         = q,
			k         = cache.k,
			v         = cache.v,
			kv_dim    = kv_dim,
			heads     = heads,
			kv_heads  = kv_heads,
			head_dim  = head_dim,
			scale     = scale,
			window    = sliding_window,
			query_row = visible - 1,
			rows      = visible,
			tokens    = 1,
		}
		tensor.parallel_for(pool, heads, rawptr(&job), swa_attention_body)
		return
	}

	prefix := min(start_pos, cache.slots - 1)
	staged := prefix + count
	ensure(len(staging_k) >= staged*kv_dim, "the sliding-window staging buffer is too small")
	ensure(len(staging_v) >= staged*kv_dim, "the sliding-window staging buffer is too small")
	for index in 0 ..< prefix {
		position := start_pos - prefix + index
		source := lfm3_kv_slot(cache, position)*kv_dim
		copy(staging_k[index*kv_dim:(index+1)*kv_dim], cache.k[source:source + kv_dim])
		copy(staging_v[index*kv_dim:(index+1)*kv_dim], cache.v[source:source + kv_dim])
	}
	copy(staging_k[prefix*kv_dim:(prefix+count)*kv_dim], k[:count*kv_dim])
	copy(staging_v[prefix*kv_dim:(prefix+count)*kv_dim], v[:count*kv_dim])

	job := Swa_Job {
		out       = out,
		q         = q,
		k         = staging_k[:staged*kv_dim],
		v         = staging_v[:staged*kv_dim],
		kv_dim    = kv_dim,
		heads     = heads,
		kv_heads  = kv_heads,
		head_dim  = head_dim,
		scale     = scale,
		window    = sliding_window,
		query_row = prefix,
		rows      = staged,
		tokens    = count,
	}
	tensor.parallel_for(pool, count*heads, rawptr(&job), swa_attention_body)

	// Hand the newest window back to the ring for the next pass.
	keep := min(staged, cache.slots)
	for index in 0 ..< keep {
		row := staged - keep + index
		position := start_pos - prefix + row
		lfm3_kv_store(
			cache,
			position,
			staging_k[row*kv_dim:(row+1)*kv_dim],
			staging_v[row*kv_dim:(row+1)*kv_dim],
		)
	}
}

// Swa_Job is one sliding-window attention dispatch. `k`/`v` hold `rows` rows in
// increasing position order; `query_row` is the row that holds the position of
// the first token of this pass. For a ring the row order is the slot order, which
// a fully wrapped window makes equivalent.
@(private)
Swa_Job :: struct {
	out:       []f32,
	q:         []f32,
	k:         []f32,
	v:         []f32,
	kv_dim:    int,
	heads:     int,
	kv_heads:  int,
	head_dim:  int,
	scale:     f32,
	window:    int,
	query_row: int,
	rows:      int,
	tokens:    int,
}

// swa_attention_body computes every `(token, head)` pair of one sliding-window
// layer. Masking keeps a key when `0 <= query_pos - key_pos < window`, which
// bounds the scan to a suffix of the staged rows.
@(private)
swa_attention_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Swa_Job)(user_data)
	head_dim := job.head_dim
	for item in start ..< end {
		token := item/job.heads
		head := item%job.heads
		first := max(0, job.query_row + token - job.window + 1)
		last := job.query_row + token
		ensure(last >= first && last < job.rows, "the sliding window is outside the staged rows")

		kv_head := head*job.kv_heads/job.heads
		kv_offset := kv_head*head_dim
		query := job.q[(token*job.heads + head)*head_dim:][:head_dim]
		result := job.out[(token*job.heads + head)*head_dim:][:head_dim]

		peak := -math.INF_F32
		for row in first ..= last {
			base := row*job.kv_dim + kv_offset
			dot := f32(0)
			for dim in 0 ..< head_dim {
				dot += query[dim]*job.k[base + dim]
			}
			score := dot*job.scale
			if score > peak {
				peak = score
			}
		}

		for dim in 0 ..< head_dim {
			result[dim] = 0
		}
		total := f32(0)
		for row in first ..= last {
			base := row*job.kv_dim + kv_offset
			dot := f32(0)
			for dim in 0 ..< head_dim {
				dot += query[dim]*job.k[base + dim]
			}
			weight := math.exp_f32(dot*job.scale - peak)
			total += weight
			for dim in 0 ..< head_dim {
				result[dim] += weight*job.v[base + dim]
			}
		}
		inverse := 1.0/total
		for dim in 0 ..< head_dim {
			result[dim] *= inverse
		}
	}
}

// shortconv_forward runs the causal depthwise convolution of `count` consecutive
// tokens against the shared history of one ShortConv layer.
//
// `kernel` is the on-disk GGUF layout `kernel[channel*l_cache + tap]`, which the
// tap-major `cpu.shortconv_prefill` kernel would need transposed at load time for
// the benefit of six taps; reading it here keeps the decode step allocation free.
// `bcx` holds B, C and x in that order and `out` receives `C * conv1d(B * x)`.
@(private)
shortconv_forward :: proc(
	history: []f32,
	kernel: []f32,
	bcx: []f32,
	out: []f32,
	count, channels, l_cache: int,
) {
	taps := l_cache - 1
	ensure(l_cache >= 1 && taps >= 0, "the ShortConv kernel needs at least one tap")
	ensure(len(history) >= taps*channels, "the convolution history is too short")
	ensure(len(kernel) >= channels*l_cache, "the convolution kernel is too short")

	for token in 0 ..< count {
		row := bcx[token*3*channels:][:3*channels]
		result := out[token*channels:][:channels]
		for channel in 0 ..< channels {
			current := row[channel]*row[2*channels + channel]
			accumulator := current*kernel[channel*l_cache + taps]
			for tap in 0 ..< taps {
				accumulator += history[tap*channels + channel]*kernel[channel*l_cache + tap]
			}
			result[channel] = accumulator*row[channels + channel]
		}
		if taps > 0 {
			for index in 0 ..< (taps - 1)*channels {
				history[index] = history[index + channels]
			}
			for channel in 0 ..< channels {
				history[(taps - 1)*channels + channel] = row[channel]*row[2*channels + channel]
			}
		}
	}
}

// Matmul_Job is one dispatch of the F32-activation matrix product: every output
// row is an independent unit of work, and each dequantized weight block is
// multiplied by every activation row of the batch before it is dropped.
@(private)
Matmul_Job :: struct {
	dst:    []f32,
	x:      []f32,
	weight: Tensor_View,
	count:  int,
	cols:   int,
}

// project multiplies `view` by the `count` activation rows in `src` and writes
// `count * view.rows` floats into `dst`. Both slices are token-major.
@(private)
project :: proc(
	dst, src: []f32,
	view: Tensor_View,
	count: int,
	pool: ^tensor.Thread_Pool,
) {
	f32_matmul(dst, src, view, count, pool)
}

// f32_matmul multiplies `view` by full-precision activation rows and spreads the
// output rows over `pool`. `dst` is `[count][view.rows]` and `src` is
// `[count][view.cols]`, both token-major. Allocates nothing.
@(private)
f32_matmul :: proc(
	dst, src: []f32,
	view: Tensor_View,
	count: int,
	pool: ^tensor.Thread_Pool,
) {
	if count == 0 || view.rows == 0 || view.cols == 0 {
		return
	}
	ensure(len(dst) >= count*view.rows, "the projection destination is too small")
	ensure(len(src) >= count*view.cols, "the projection source is too short")
	job := Matmul_Job{dst = dst, x = src, weight = view, count = count, cols = view.cols}
	if count == 1 {
		tensor.parallel_for(pool, view.rows, rawptr(&job), matmul_body)
		return
	}
	tiles := (view.rows + MATMUL_ROWS_PER_TILE - 1)/MATMUL_ROWS_PER_TILE
	tensor.parallel_for(pool, tiles, rawptr(&job), matmul_tile_body)
}

@(private)
matmul_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Matmul_Job)(user_data)
	for row in start ..< end {
		matmul_row(job, row)
	}
}

// matmul_tile_body runs the batch path over output-row tiles, so a worker loads
// one activation block per token and multiplies it by every row of the tile
// instead of reloading the activations once per row.
@(private)
matmul_tile_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Matmul_Job)(user_data)
	for tile in start ..< end {
		row0 := tile*MATMUL_ROWS_PER_TILE
		row1 := min(row0 + MATMUL_ROWS_PER_TILE, job.weight.rows)
		matmul_batch_tile(job, row0, row1)
	}
}

// matmul_batch_tile computes `MATMUL_ROWS_PER_TILE` output rows for every token of
// the batch. Each quantized weight block is dequantized once per tile row and
// consumed by all tokens, which is what makes a prefill bandwidth bound instead
// of re-reading the activations per output row.
@(private)
matmul_batch_tile :: proc(job: ^Matmul_Job, row0, row1: int) {
	rows := job.weight.rows
	cols := job.cols
	count := job.count
	row_bytes := tensor.dtype_byte_size(job.weight.dtype, cols)
	tile_rows := row1 - row0

	dtype := job.weight.dtype
	if dtype == .F16 || dtype == .BF16 {
		for row in row0 ..< row1 {
			matmul_row(job, row)
		}
		return
	}

	for t in 0 ..< count {
		for row in row0 ..< row1 {
			job.dst[t*rows + row] = 0
		}
	}

	if dtype == .F32 {
		for row in row0 ..< row1 {
			weights := slice.reinterpret([]f32, job.weight.data[row*row_bytes:])[:cols]
			for t in 0 ..< count {
				job.dst[t*rows + row] = dot_f32_wide(weights, job.x[t*cols:][:cols])
			}
		}
		return
	}

	width := tensor.dtype_block_elements(dtype)
	values: [MATMUL_ROWS_PER_TILE][DEQUANT_ROW_CHUNK]f32
	for index in 0 ..< cols/width {
		for r in 0 ..< tile_rows {
			data := job.weight.data[(row0 + r)*row_bytes:][:row_bytes]
			block := matmul_dequantize_block(values[r][:], dtype, data, index)
			ensure(len(block) == width, "a dequantized block must match the dtype block width")
		}
		for t in 0 ..< count {
			act := job.x[t*cols + index*width:][:width]
			for r in 0 ..< tile_rows {
				job.dst[t*rows + row0 + r] += dot_f32_wide(values[r][:width], act)
			}
		}
	}
}

// The three block kernels below trade a scalar per-element loop for eight-lane
// dequantization: they unpack nibbles, widen and scale in vector registers, and
// FMA against the activation block, so one pass over the weight bytes both
// dequantizes and accumulates.
@(private)
Vec8u8 :: #simd[8]u8

@(private)
Vec8i32 :: #simd[8]i32

@(private)
Vec8f32 :: #simd[8]f32

// dot_q4_k_f32_block multiplies one Q4_K block by its 256 activation values.
@(private)
dot_q4_k_f32_block :: proc(block: ^quant.Block_Q4_K, act: []f32) -> f32 {
	ensure(len(act) >= quant.QK_K, "the activation block is too short")
	d := quant.f16_to_f32(block.d)
	dmin := quant.f16_to_f32(block.dmin)
	acc := Vec8f32(0)
	for chunk in 0 ..< 4 {
		scale0, min0 := quant.get_scale_min_k4(chunk*2, block.scales)
		scale1, min1 := quant.get_scale_min_k4(chunk*2 + 1, block.scales)
		spread_low := Vec8f32(d*f32(scale0))
		floor_low := Vec8f32(dmin*f32(min0))
		spread_high := Vec8f32(d*f32(scale1))
		floor_high := Vec8f32(dmin*f32(min1))
		for group in 0 ..< 4 {
			lane := group*8
			packed := simd.from_slice(Vec8u8, block.qs[chunk*32 + lane:])
			low := Vec8f32(Vec8i32(packed & Vec8u8(0x0f)))
			high := Vec8f32(Vec8i32(simd.shr(packed, 4)))
			act_low := simd.from_slice(Vec8f32, act[chunk*64 + lane:])
			act_high := simd.from_slice(Vec8f32, act[chunk*64 + lane + 32:])
			acc += (low*spread_low - floor_low)*act_low
			acc += (high*spread_high - floor_high)*act_high
		}
	}
	return simd.reduce_add_bisect(acc)
}

// dot_q5_k_f32_block multiplies one Q5_K block by its 256 activation values.
@(private)
dot_q5_k_f32_block :: proc(block: ^quant.Block_Q5_K, act: []f32) -> f32 {
	ensure(len(act) >= quant.QK_K, "the activation block is too short")
	d := quant.f16_to_f32(block.d)
	dmin := quant.f16_to_f32(block.dmin)
	acc := Vec8f32(0)
	for chunk in 0 ..< 4 {
		scale0, min0 := quant.get_scale_min_k4(chunk*2, block.scales)
		scale1, min1 := quant.get_scale_min_k4(chunk*2 + 1, block.scales)
		spread_low := Vec8f32(d*f32(scale0))
		floor_low := Vec8f32(dmin*f32(min0))
		spread_high := Vec8f32(d*f32(scale1))
		floor_high := Vec8f32(dmin*f32(min1))
		// The fifth bit contributes 16 more nibble steps, so it scales like the
		// nibble itself instead of going through the minimum.
		fifth_low := f32(16)*spread_low
		fifth_high := f32(16)*spread_high
		for group in 0 ..< 4 {
			lane := group*8
			packed := simd.from_slice(Vec8u8, block.qs[chunk*32 + lane:])
			fifth := simd.from_slice(Vec8u8, block.qh[lane:])
			low := Vec8f32(Vec8i32(packed & Vec8u8(0x0f)))
			high := Vec8f32(Vec8i32(simd.shr(packed, 4)))
			low_bit := Vec8f32(Vec8i32(simd.shr(fifth, Vec8u8(u8(2*chunk))) & Vec8u8(1)))
			high_bit := Vec8f32(Vec8i32(simd.shr(fifth, Vec8u8(u8(2*chunk + 1))) & Vec8u8(1)))
			act_low := simd.from_slice(Vec8f32, act[chunk*64 + lane:])
			act_high := simd.from_slice(Vec8f32, act[chunk*64 + lane + 32:])
			acc += ((low*spread_low - floor_low) + low_bit*fifth_low)*act_low
			acc += ((high*spread_high - floor_high) + high_bit*fifth_high)*act_high
		}
	}
	return simd.reduce_add_bisect(acc)
}

// dot_q6_k_f32_block multiplies one Q6_K block by its 256 activation values.
@(private)
dot_q6_k_f32_block :: proc(block: ^quant.Block_Q6_K, act: []f32) -> f32 {
	ensure(len(act) >= quant.QK_K, "the activation block is too short")
	d := quant.f16_to_f32(block.d)
	bias := Vec8f32(32)
	acc := Vec8f32(0)
	for half in 0 ..< 2 {
		qlbase := half*64
		qhbase := half*32
		scbase := half*8
		ybase := half*128
		for group in 0 ..< 4 {
			lane := group*8
			scale_index := group/2
			low := simd.from_slice(Vec8u8, block.ql[qlbase + lane:])
			far := simd.from_slice(Vec8u8, block.ql[qlbase + lane + 32:])
			high := simd.from_slice(Vec8u8, block.qh[qhbase + lane:])
			first := (low & Vec8u8(0x0f)) | simd.shl(high & Vec8u8(0x03), 4)
			second := (far & Vec8u8(0x0f)) | simd.shl(simd.shr(high, 2) & Vec8u8(0x03), 4)
			third := simd.shr(low, 4) | simd.shl(simd.shr(high, 4) & Vec8u8(0x03), 4)
			fourth := simd.shr(far, 4) | simd.shl(simd.shr(high, 6) & Vec8u8(0x03), 4)
			spread0 := Vec8f32(d*f32(block.scales[scbase + scale_index]))
			spread1 := Vec8f32(d*f32(block.scales[scbase + scale_index + 2]))
			spread2 := Vec8f32(d*f32(block.scales[scbase + scale_index + 4]))
			spread3 := Vec8f32(d*f32(block.scales[scbase + scale_index + 6]))
			acc += spread0*(Vec8f32(Vec8i32(first)) - bias)*simd.from_slice(Vec8f32, act[ybase + lane:])
			acc += spread1*(Vec8f32(Vec8i32(second)) - bias)*simd.from_slice(Vec8f32, act[ybase + lane + 32:])
			acc += spread2*(Vec8f32(Vec8i32(third)) - bias)*simd.from_slice(Vec8f32, act[ybase + lane + 64:])
			acc += spread3*(Vec8f32(Vec8i32(fourth)) - bias)*simd.from_slice(Vec8f32, act[ybase + lane + 96:])
		}
	}
	return simd.reduce_add_bisect(acc)
}

// matmul_row computes one output row from every activation row of the batch.
//
// A single token (the decode step) takes the fused block kernels, which
// dequantize inside the dot product and never materialize a weight block. A
// batch dequantizes each block once into a stack buffer and then multiplies it by
// every token's activation block, so a prefill pays the conversion once per weight
// block instead of once per token.
@(private)
matmul_row :: proc(job: ^Matmul_Job, row: int) {
	rows := job.weight.rows
	cols := job.cols
	count := job.count
	row_bytes := tensor.dtype_byte_size(job.weight.dtype, cols)
	data := job.weight.data[row*row_bytes:][:row_bytes]

	if count == 1 {
		matmul_row_single(job, row, data)
		return
	}

	switch job.weight.dtype {
	case .F32:
		weights := slice.reinterpret([]f32, data)[:cols]
		for t in 0 ..< count {
			job.dst[t*rows + row] = dot_f32_wide(weights, job.x[t*cols:][:cols])
		}
	case .F16, .BF16:
		source := slice.reinterpret([]u16, data)
		chunk: [DEQUANT_ROW_CHUNK]f32
		for t in 0 ..< count {
			job.dst[t*rows + row] = 0
		}
		for offset in 0 ..< cols/DEQUANT_ROW_CHUNK {
			part := source[offset*DEQUANT_ROW_CHUNK:][:DEQUANT_ROW_CHUNK]
			values := chunk[:]
			if job.weight.dtype == .F16 {
				quant.dequantize_row_f16(part, values)
			} else {
				quant.dequantize_row_bf16(part, values)
			}
			matmul_accumulate(job, row, values, offset*DEQUANT_ROW_CHUNK)
		}
	case .Q8_0, .IQ4_NL, .Q4_K, .Q5_K, .Q6_K, .IQ4_XS:
		chunk: [DEQUANT_ROW_CHUNK]f32
		width := tensor.dtype_block_elements(job.weight.dtype)
		for t in 0 ..< count {
			job.dst[t*rows + row] = 0
		}
		for index in 0 ..< cols/width {
			values := matmul_dequantize_block(chunk[:], job.weight.dtype, data, index)
			matmul_accumulate(job, row, values, index*width)
		}
	case .Q8_K, .I32, .U32:
		panic("model: unsupported weight dtype in the forward pass")
	}
}

// matmul_row_single is the decode specialization: one fused kernel call per block,
// so the weight bytes are read and converted exactly once.
@(private)
matmul_row_single :: proc(job: ^Matmul_Job, row: int, data: []u8) {
	row_index := row
	switch job.weight.dtype {
	case .F32:
		weights := slice.reinterpret([]f32, data)[:job.cols]
		job.dst[row_index] = dot_f32_wide(weights, job.x[:job.cols])
	case .F16, .BF16:
		source := slice.reinterpret([]u16, data)
		chunk: [DEQUANT_ROW_CHUNK]f32
		job.dst[row_index] = 0
		for offset in 0 ..< job.cols/DEQUANT_ROW_CHUNK {
			part := source[offset*DEQUANT_ROW_CHUNK:][:DEQUANT_ROW_CHUNK]
			values := chunk[:]
			if job.weight.dtype == .F16 {
				quant.dequantize_row_f16(part, values)
			} else {
				quant.dequantize_row_bf16(part, values)
			}
			job.dst[row_index] += dot_f32_wide(values, job.x[offset*DEQUANT_ROW_CHUNK:][:DEQUANT_ROW_CHUNK])
		}
	case .Q8_0:
		blocks := slice.reinterpret([]quant.Block_Q8_0, data)
		job.dst[row_index] = 0
		for block, index in blocks {
			values := quant.dequantize_q8_0(block)
			job.dst[row_index] += dot_f32_wide(values[:], job.x[index*quant.QK8_0:][:quant.QK8_0])
		}
	case .IQ4_NL:
		blocks := slice.reinterpret([]quant.Block_IQ4_NL, data)
		job.dst[row_index] = 0
		for block, index in blocks {
			values := quant.dequantize_iq4_nl(block)
			job.dst[row_index] += dot_f32_wide(values[:], job.x[index*quant.QK4_NL:][:quant.QK4_NL])
		}
	case .IQ4_XS:
		blocks := slice.reinterpret([]quant.Block_IQ4_XS, data)
		job.dst[row_index] = 0
		for block, index in blocks {
			values := quant.dequantize_iq4_xs(block)
			job.dst[row_index] += dot_f32_wide(values[:], job.x[index*quant.QK_K:][:quant.QK_K])
		}
	case .Q4_K:
		blocks := slice.reinterpret([]quant.Block_Q4_K, data)
		job.dst[row_index] = 0
		for index in 0 ..< len(blocks) {
			job.dst[row_index] += dot_q4_k_f32_block(&blocks[index], job.x[index*quant.QK_K:])
		}
	case .Q5_K:
		blocks := slice.reinterpret([]quant.Block_Q5_K, data)
		job.dst[row_index] = 0
		for index in 0 ..< len(blocks) {
			job.dst[row_index] += dot_q5_k_f32_block(&blocks[index], job.x[index*quant.QK_K:])
		}
	case .Q6_K:
		blocks := slice.reinterpret([]quant.Block_Q6_K, data)
		job.dst[row_index] = 0
		for index in 0 ..< len(blocks) {
			job.dst[row_index] += dot_q6_k_f32_block(&blocks[index], job.x[index*quant.QK_K:])
		}
	case .Q8_K, .I32, .U32:
		panic("model: unsupported weight dtype in the forward pass")
	}
}

// matmul_dequantize_block dequantizes block `index` of one weight row into `out`,
// which must hold at least DEQUANT_ROW_CHUNK floats. The result borrows `out`.
@(private)
matmul_dequantize_block :: proc(out: []f32, dtype: tensor.DType, data: []u8, index: int) -> []f32 {
	switch dtype {
	case .Q8_0:
		blocks := slice.reinterpret([]quant.Block_Q8_0, data)
		values := quant.dequantize_q8_0(blocks[index])
		copy(out[:quant.QK8_0], values[:])
		return out[:quant.QK8_0]
	case .IQ4_NL:
		blocks := slice.reinterpret([]quant.Block_IQ4_NL, data)
		values := quant.dequantize_iq4_nl(blocks[index])
		copy(out[:quant.QK4_NL], values[:])
		return out[:quant.QK4_NL]
	case .Q4_K:
		blocks := slice.reinterpret([]quant.Block_Q4_K, data)
		values := quant.dequantize_q4_k(blocks[index])
		copy(out[:quant.QK_K], values[:])
		return out[:quant.QK_K]
	case .Q5_K:
		blocks := slice.reinterpret([]quant.Block_Q5_K, data)
		values := quant.dequantize_q5_k(blocks[index])
		copy(out[:quant.QK_K], values[:])
		return out[:quant.QK_K]
	case .Q6_K:
		blocks := slice.reinterpret([]quant.Block_Q6_K, data)
		values := quant.dequantize_q6_k(blocks[index])
		copy(out[:quant.QK_K], values[:])
		return out[:quant.QK_K]
	case .IQ4_XS:
		blocks := slice.reinterpret([]quant.Block_IQ4_XS, data)
		values := quant.dequantize_iq4_xs(blocks[index])
		copy(out[:quant.QK_K], values[:])
		return out[:quant.QK_K]
	case .F32, .F16, .BF16, .Q8_K, .I32, .U32:
		panic("model: block dequantization is only used for quantized weights")
	}
	return nil
}

// dot_f32_wide is the eight-lane dot product the batch path accumulates with.
@(private)
dot_f32_wide :: proc(a, b: []f32) -> f32 {
	ensure(len(a) == len(b), "a dot product needs equally long operands")
	acc := Vec8f32(0)
	index := 0
	for ; index + 8 <= len(a); index += 8 {
		acc += simd.from_slice(Vec8f32, a[index:])*simd.from_slice(Vec8f32, b[index:])
	}
	sum := simd.reduce_add_bisect(acc)
	for ; index < len(a); index += 1 {
		sum += a[index]*b[index]
	}
	return sum
}

// matmul_accumulate multiplies one dequantized weight block by every activation
// block of the batch and adds the results into the output row.
@(private)
matmul_accumulate :: proc(job: ^Matmul_Job, row: int, values: []f32, offset: int) {
	rows := job.weight.rows
	cols := job.cols
	width := len(values)
	for t in 0 ..< job.count {
		job.dst[t*rows + row] += dot_f32_wide(values, job.x[t*cols + offset:][:width])
	}
}

// float_vector exposes an F32 tensor view as weights for a norm or convolution.
@(private)
float_vector :: proc(view: Tensor_View) -> ([]f32, bool) {
	return tensor_view_f32(view)
}
