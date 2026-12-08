package model

import "base:intrinsics"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:path/filepath"
import "core:simd"
import "core:time"
import cpu "../cpu"
import quant "../quant"
import tensor "../tensor"

// LFM3_AVX2 mirrors the feature test `../cpu` compiles its Zen 3 kernels under.
// A build without those features only has the portable kernels, so the prefill
// path falls back to `cpu.mat_mul`.
@(private)
LFM3_AVX2 :: ODIN_ARCH == .amd64 &&
	intrinsics.has_target_feature("avx2") &&
	intrinsics.has_target_feature("fma") &&
	intrinsics.has_target_feature("f16c")

// PREFILL_ROWS_PER_TILE is how many output rows one tile of the prefill matrix
// product computes, matching the four-row quantized kernels in `../cpu`.
@(private)
PREFILL_ROWS_PER_TILE :: 4

// PREFILL_TOKENS_PER_GROUP is how many activation rows share one weight pass.
// The quantized kernels keep one accumulator per (row, token) pair in vector
// registers, so eight is the widest group that still fits them.
@(private)
PREFILL_TOKENS_PER_GROUP :: 8

// PREFILL_TOKEN_BLOCK is how many tokens one dispatch sweeps before the row
// tiles are re-read. Keeping a block of activations in L2 while every weight row
// is streamed once makes a prefill compute bound; a whole batch of 512 rows
// spills the quantized activations to L3 and loses about 10%.
@(private)
PREFILL_TOKEN_BLOCK :: 128

// PREFILL_PORTABLE_ROWS is the token block the portable `cpu.mat_mul` fallback
// uses. It only bounds that path's scratch, so it is small enough to keep the
// workspace at about a megabyte.
@(private)
PREFILL_PORTABLE_ROWS :: 16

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
// `ffn_gate` holds the SwiGLU activation: the prefill projection fuses gate, up
// and the activation, so a prefill never materializes the up projection.
// `ffn_up` is only used by the decode path, which runs `mat_vec_pair` and then
// applies `swiglu` in place; a prefill leaves it nil.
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

// Batch is the heap arena a prefill needs: the `Rows` of `count` tokens, the
// quantized activation encoding every matrix product consumes, and the linear
// sliding-window staging buffers.
//
// The staging buffers hold `sliding_window - 1 + count` rows, which is the prefix
// a ring cache contributes plus the tokens of this pass. A decode step never
// builds a `Batch`, so it never allocates.
@(private)
Batch :: struct {
	allocator: mem.Allocator,
	arena:     []f32,
	q8:        []quant.Block_Q8_K,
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

	arena, arena_err := make([]f32, count*per_token, allocator, loc)
	if arena_err != nil {
		return {}, arena_err
	}
	batch.arena = arena

	// One quantized activation row per token, wide enough for the widest
	// projection input the model has (the FFN down projection reads n_ff).
	blocks := max(
		tensor.dtype_block_count(.Q8_K, embedding),
		tensor.dtype_block_count(.Q8_K, feed_forward),
	)
	batch.q8 = make([]quant.Block_Q8_K, count*blocks, allocator, loc) or_return

	if count > 1 {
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
	delete(batch.q8, allocator)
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
		q8 = batch.q8,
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
		q8 = batch.q8,
		swa_k = batch.swa_k,
		swa_v = batch.swa_v,
	)
}

// Kernels is the per-pass kernel workspace: the caller's quantized-activation
// scratch for decode, the batched Q8_K encoding for prefill, and the pool every
// kernel dispatches to.
@(private)
Kernels :: struct {
	weights: ^LFM3_Weights,
	scratch: ^cpu.Scratch,
	pool:    ^tensor.Thread_Pool,
	q8:      []quant.Block_Q8_K,
	count:   int,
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
	q8: []quant.Block_Q8_K = nil,
	swa_k: []f32 = nil,
	swa_v: []f32 = nil,
) -> []f32 {
	cfg := &w.cfg
	count := len(tokens)
	embedding := cfg.embedding_length
	head_dim := cfg.key_length
	heads := cfg.head_count
	epsilon := cfg.rms_epsilon
	rope_rot := cfg.rope_dim

	ensure(rows.count == count, "the activation rows must cover every token")
	ensure(start_pos + count <= state.max_seq, "the pass exceeds the state sequence budget")
	ensure(len(state.kv) == cfg.block_count, "the state does not match the model")

	kernels := Kernels{weights = w, scratch = scratch, pool = pool, q8 = q8, count = count}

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

		// Mixer norm: `h = rms_norm(x)`.
		attn_norm, attn_norm_ok := float_vector(layer.attn_norm)
		ensure(attn_norm_ok, "the mixer norm must be F32")
		rows_norm(pool, rows.h, rows.x, attn_norm, epsilon, count, embedding)

		switch layer.kind {
		case .ShortConv:
			project(&kernels, rows.bcx, rows.h, layer.shortconv_in_proj)
			kernel, kernel_ok := float_vector(layer.shortconv_conv)
			ensure(kernel_ok, "the ShortConv kernel must be F32")
			shortconv_rows(
				state.conv[layer_index].state,
				kernel,
				rows.bcx,
				rows.conv_out,
				count,
				embedding,
				cfg.shortconv_l_cache,
				pool,
			)
			project(&kernels, rows.h, rows.conv_out, layer.shortconv_out_proj)
		case .Full_Attn, .SWA_Attn:
			kv_heads := int(cfg.head_count_kv[layer_index])
			kv_dim := kv_heads*cfg.value_length
			project(&kernels, rows.q, rows.h, layer.attn_q)
			project(&kernels, rows.k[:count*kv_dim], rows.h, layer.attn_k)
			project(&kernels, rows.v[:count*kv_dim], rows.h, layer.attn_v)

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
			rows_rope(pool, rows.q, start_pos, heads, head_dim, rope_rot, freq_base, factors, count)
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
			)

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

			project(&kernels, rows.attn_gate, rows.h, layer.attn_gate)
			rows_attn_gate(pool, rows.attn_out, rows.attn_gate, heads, head_dim, count)
			project(&kernels, rows.h, rows.attn_out, layer.attn_output)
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
		ffn_norm, ffn_norm_ok := float_vector(layer.ffn_norm)
		ensure(ffn_norm_ok, "the FFN norm must be F32")
		rows_norm(pool, rows.x, rows.h, ffn_norm, epsilon, count, embedding)
		project_pair_swiglu(&kernels, rows, layer.ffn_gate, layer.ffn_up)
		project(&kernels, rows.conv_out, rows.ffn_gate, layer.ffn_down)

		if layer.has_post_ffw_norm {
			post_ffw, post_ffw_ok := float_vector(layer.post_ffw_norm)
			ensure(post_ffw_ok, "post FFN norm must be F32")
			rows_norm(pool, rows.conv_out, rows.conv_out, post_ffw, epsilon, count, embedding)
		}
		rows_add(pool, rows.x, rows.conv_out, rows.h, count, embedding)
	}

	state.pos = start_pos + count

	output_norm, output_norm_ok := float_vector(w.output_norm)
	ensure(output_norm_ok, "the output norm must be F32")

	logits := state.scratch.logits
	switch mode {
	case .None:
		return nil
	case .Last:
		last := rows.x[(count - 1)*embedding:][:embedding]
		rows_norm(pool, last, last, output_norm, epsilon, 1, embedding)
		f32_matmul(logits, last, w.output, 1, &kernels)
		return logits
	case .All:
		vocab := w.output.rows
		ensure(len(all_logits) >= count*vocab, "the logits buffer must cover every token")
		rows_norm(pool, rows.x, rows.x, output_norm, epsilon, count, embedding)
		f32_matmul(all_logits[:count*vocab], rows.x, w.output, count, &kernels)
		return all_logits[:count*vocab]
	}
	return nil
}

// attention_rows stores the batch key/value rows and computes grouped-query
// attention into `out`.
//
// A full-attention cache is a linear `[position][kv_dim]` table. A sliding-window
// cache is a ring of exactly `sliding_window` rows, which a single token scans in
// slot order: a fully wrapped ring is the whole visible window, and before it
// wraps the used prefix is in position order. A batch rebuilds the same window
// linearly in `staging_k`/`staging_v` and hands the newest rows back to the ring.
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
	kv_dim := cache.dim

	if sliding_window <= 0 {
		for t in 0 ..< count {
			lfm3_kv_store(cache, start_pos + t, k[t*kv_dim:][:kv_dim], v[t*kv_dim:][:kv_dim])
		}
		job := Attention_Job {
			out      = out,
			q        = q,
			k        = cache.k,
			v        = cache.v,
			kv_dim   = kv_dim,
			heads    = heads,
			kv_heads = kv_heads,
			head_dim = head_dim,
			scale    = scale,
			base     = start_pos,
			window   = 0,
			rows     = min(start_pos + count, cache.slots),
			tokens   = count,
		}
		tensor.parallel_for(pool, count*heads, rawptr(&job), attention_body)
		return
	}

	if count == 1 {
		lfm3_kv_store(cache, start_pos, k[:kv_dim], v[:kv_dim])
		// The ring holds the last `cache.slots` positions in slot order: before it
		// wraps that prefix is in position order, and after it wraps every slot is
		// inside the window, so rows 0..visible-1 are exactly the visible window
		// and need no extra mask.
		visible := min(start_pos + 1, cache.slots)
		job := Attention_Job {
			out      = out,
			q        = q,
			k        = cache.k,
			v        = cache.v,
			kv_dim   = kv_dim,
			heads    = heads,
			kv_heads = kv_heads,
			head_dim = head_dim,
			scale    = scale,
			base     = visible - 1,
			window   = 0,
			rows     = visible,
			tokens   = 1,
		}
		tensor.parallel_for(pool, heads, rawptr(&job), attention_body)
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

	// The staged rows are consecutive positions starting at `start_pos - prefix`,
	// so row `prefix + t` is the query's own position and the causal window mask
	// is the same one the ring scan applies.
	job := Attention_Job {
		out      = out,
		q        = q,
		k        = staging_k[:staged*kv_dim],
		v        = staging_v[:staged*kv_dim],
		kv_dim   = kv_dim,
		heads    = heads,
		kv_heads = kv_heads,
		head_dim = head_dim,
		scale    = scale,
		base     = prefix,
		window   = sliding_window,
		rows     = staged,
		tokens   = count,
	}
	tensor.parallel_for(pool, count*heads, rawptr(&job), attention_body)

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

// Attention_Job is one grouped-query attention dispatch over a linear key/value
// table. Keys are rows `0 ..< rows`; the query of token `t` sits on row
// `base + t` and sees `[max(0, row - window + 1), row]`, where `window == 0`
// means the plain causal mask.
@(private)
Attention_Job :: struct {
	out:      []f32,
	q:        []f32,
	k:        []f32,
	v:        []f32,
	kv_dim:   int,
	heads:    int,
	kv_heads: int,
	head_dim: int,
	scale:    f32,
	base:     int,
	window:   int,
	rows:     int,
	tokens:   int,
}

// Vec8f32 is the eight-lane float vector the attention kernel reduces with.
@(private)
Vec8f32 :: #simd[8]f32

// attention_body computes every `(token, head)` pair of one dispatch with a
// single pass over the visible keys: the running maximum rescales the accumulator
// when a key beats it, so each key costs one dot product and one accumulation
// instead of the two dots a max-then-normalize pass needs.
@(private)
attention_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Attention_Job)(user_data)
	head_dim := job.head_dim
	heads := job.heads
	for item in start ..< end {
		token := item/heads
		head := item%heads
		kv_head := head*job.kv_heads/heads
		kv_offset := kv_head*head_dim
		query := job.q[(token*heads + head)*head_dim:][:head_dim]
		result := job.out[(token*heads + head)*head_dim:][:head_dim]
		query_row := job.base + token
		first := 0
		if job.window > 0 {
			first = max(0, query_row - job.window + 1)
		}
		last := min(query_row, job.rows - 1)

		peak := -math.INF_F32
		total := f32(0)
		for d in 0 ..< head_dim {
			result[d] = 0
		}
		for row in first ..= last {
			key := job.k[row*job.kv_dim + kv_offset:][:head_dim]
			score := dot_f32x8(query, key)*job.scale
			if score > peak {
				rescale := math.exp_f32(peak - score)
				total *= rescale
				rescale_vec := Vec8f32(rescale)
				d := 0
				for ; d + 8 <= head_dim; d += 8 {
					scaled := simd.from_slice(Vec8f32, result[d:])*rescale_vec
					(cast(^Vec8f32)&result[d])^ = scaled
				}
				for ; d < head_dim; d += 1 {
					result[d] *= rescale
				}
				peak = score
			}
			weight := math.exp_f32(score - peak)
			total += weight
			value := job.v[row*job.kv_dim + kv_offset:][:head_dim]
			weight_vec := Vec8f32(weight)
			d := 0
			for ; d + 8 <= head_dim; d += 8 {
				updated := simd.from_slice(Vec8f32, result[d:]) + weight_vec*simd.from_slice(Vec8f32, value[d:])
				(cast(^Vec8f32)&result[d])^ = updated
			}
			for ; d < head_dim; d += 1 {
				result[d] += weight*value[d]
			}
		}
		inverse := 1.0/total
		inverse_vec := Vec8f32(inverse)
		d := 0
		for ; d + 8 <= head_dim; d += 8 {
			normalized := simd.from_slice(Vec8f32, result[d:])*inverse_vec
			(cast(^Vec8f32)&result[d])^ = normalized
		}
		for ; d < head_dim; d += 1 {
			result[d] *= inverse
		}
	}
}

// dot_f32x8 is the eight-lane dot product the attention kernel scores with.
@(private)
dot_f32x8 :: proc(a, b: []f32) -> f32 {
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

// shortconv_rows runs the causal depthwise convolution of `count` consecutive
// tokens against the shared history of one ShortConv layer.
//
// `kernel` is the on-disk GGUF layout `kernel[channel*l_cache + tap]`, which the
// tap-major `cpu.shortconv_prefill` kernel would need transposed at load time for
// the benefit of six taps; reading it channel-major here keeps the decode step
// allocation free. `bcx` holds B, C and x in that order and `out` receives
// `C * conv1d(B * x)`.
//
// The convolution reads the previous `taps` input columns of the batch and falls
// back to the persistent history before the batch starts, so no column moves
// between tokens. Only the newest `taps` columns are committed to the history
// afterwards.
@(private)
shortconv_rows :: proc(
	history: []f32,
	kernel: []f32,
	bcx: []f32,
	out: []f32,
	count, channels, l_cache: int,
	pool: ^tensor.Thread_Pool,
) {
	taps := max(l_cache - 1, 0)
	ensure(l_cache >= 1, "the ShortConv kernel needs at least one tap")
	ensure(len(history) >= taps*channels, "the convolution history is too short")
	ensure(len(kernel) >= channels*l_cache, "the convolution kernel is too short")
	ensure(len(bcx) >= count*3*channels, "the ShortConv input is too short")
	ensure(len(out) >= count*channels, "the ShortConv output is too short")

	job := ShortConv_Job {
		history  = history,
		kernel   = kernel,
		bcx      = bcx,
		out      = out,
		count    = count,
		channels = channels,
		taps     = taps,
		l_cache  = l_cache,
	}
	if count <= 1 || pool == nil || pool.num_threads <= 1 {
		shortconv_body(0, count, 0, rawptr(&job))
	} else {
		tensor.parallel_for(pool, count, rawptr(&job), shortconv_body)
	}

	// Column j of the history holds position `start + count - taps + j` once the
	// batch has been consumed. A batch at least `taps` long fills every column
	// from its own inputs; a shorter one keeps the oldest columns and shifts the
	// rest left by `count`, which reads a higher column than it writes, so the
	// copy can go in place in increasing order.
	for j in 0 ..< taps {
		index := count - taps + j
		if index >= 0 {
			row := bcx[index*3*channels:][:3*channels]
			for channel in 0 ..< channels {
				history[j*channels + channel] = row[channel]*row[2*channels + channel]
			}
		} else if count + j < taps {
			copy(
				history[j*channels:(j+1)*channels],
				history[(j+count)*channels:(j+count+1)*channels],
			)
		}
	}
}

// ShortConv_Job is one dispatch of the batched ShortConv.
@(private)
ShortConv_Job :: struct {
	history:  []f32,
	kernel:   []f32,
	bcx:      []f32,
	out:      []f32,
	count:    int,
	channels: int,
	taps:     int,
	l_cache:  int,
}

// shortconv_body convolves the tokens of its range. Every token reads the same
// read-only input columns and writes its own output row, so the split is safe.
@(private)
shortconv_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^ShortConv_Job)(user_data)
	channels := job.channels
	taps := job.taps
	l_cache := job.l_cache
	for token in start ..< end {
		row := job.bcx[token*3*channels:][:3*channels]
		result := job.out[token*channels:][:channels]
		for channel in 0 ..< channels {
			current := row[channel]*row[2*channels + channel]
			accumulator := current*job.kernel[channel*l_cache + taps]
			for tap in 0 ..< taps {
				index := token - taps + tap
				sample := row[channel]*row[2*channels + channel]
				if index < 0 {
					sample = job.history[(taps + index)*channels + channel]
				} else {
					earlier := job.bcx[index*3*channels:][:3*channels]
					sample = earlier[channel]*earlier[2*channels + channel]
				}
				accumulator += sample*job.kernel[channel*l_cache + tap]
			}
			result[channel] = accumulator*row[channels + channel]
		}
	}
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
			cpu.swiglu(job.dst[row:row + width], job.src[row:row + width], job.aux[row:row + width])
		case .Rope:
			cpu.rope_neox_heads(
				job.dst[row:],
				job.pos0 + t,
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
rows_swiglu :: proc(
	pool: ^tensor.Thread_Pool,
	dst, gate, up: []f32,
	count, width: int,
) {
	job := Row_Job {
		op    = .SwiGLU,
		count = count,
		width = width,
		dst   = dst,
		src   = gate,
		aux   = up,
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
) {
	job := Row_Job {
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

// project multiplies `view` by the `count` activation rows in `src` and writes
// `count * view.rows` floats into `dst`. Both slices are token-major.
@(private)
project :: proc(k: ^Kernels, dst, src: []f32, view: Tensor_View) {
	ensure(len(dst) >= k.count*view.rows, "the projection destination is too small")
	ensure(len(src) >= k.count*view.cols, "the projection source is too short")
	if k.count == 1 {
		cpu.mat_vec(dst[:view.rows], mat_weight(view), src[:view.cols], k.scratch, k.pool)
		return
	}
	if prefill_repacked(dst, src, view, k.count, k) {
		return
	}
	when LFM3_AVX2 {
		if prefill_native_supported(view.dtype) {
			prefill_native(dst, src, view, {}, false, k)
			return
		}
	}
	prefill_portable(dst, src, view, {}, false, k)
}

// project_f32 is the vocabulary projection: it is the only place a pass
// multiplies by the tied token embedding, whose dtype differs from the layer
// matrices.
@(private)
project_f32 :: proc(k: ^Kernels, dst, src: []f32, view: Tensor_View) {
	project(k, dst, src, view)
}

// project_pair_swiglu computes the FFN gate and up projections of every token and
// writes `swiglu(gate, up)` into `rows.ffn_gate`.
//
// A decode step runs the paired matrix-vector kernel, which quantizes the shared
// input once, and then applies the activation in place. A prefill fuses the
// activation into the tile epilogue, so it writes the up projection straight from
// registers instead of materializing a second buffer.
@(private)
project_pair_swiglu :: proc(k: ^Kernels, rows: ^Rows, gate, up: Tensor_View) {
	count := k.count
	ensure(gate.rows == up.rows && gate.cols == up.cols, "the paired FFN weights must match")
	ensure(len(rows.ffn_gate) >= count*gate.rows, "the FFN gate buffer is too short")
	if count == 1 {
		gate_out := rows.ffn_gate[:gate.rows]
		up_out := rows.ffn_up[:up.rows]
		cpu.mat_vec_pair(gate_out, up_out, mat_weight(gate), mat_weight(up), rows.x, k.scratch, k.pool)
		cpu.swiglu(gate_out, gate_out, up_out)
		return
	}
	when LFM3_AVX2 {
		if prefill_native_supported(gate.dtype) && prefill_native_supported(up.dtype) {
			prefill_native(rows.ffn_gate, rows.x, gate, up, true, k)
			return
		}
	}
	prefill_portable(rows.ffn_gate, rows.x, gate, up, true, k)
}

// prefill_native_supported reports whether the direct prefill tiling can consume
// a weight dtype. The others fall back to `cpu.mat_mul`, which handles every
// dtype the loader accepts.
@(private)
prefill_native_supported :: proc(dtype: tensor.DType) -> bool {
	switch dtype {
	case .Q4_K, .Q5_K, .Q6_K:
		return true
	case .F32, .F16, .BF16, .Q8_0, .IQ4_NL, .IQ4_XS, .Q8_K, .I32, .U32:
		return false
	}
	return false
}

// f32_matmul is the vocabulary projection helper. It takes the real matmul path
// so a prefill projects the whole batch when the mode asks for it.
@(private)
f32_matmul :: proc(dst, src: []f32, view: Tensor_View, count: int, k: ^Kernels) {
	if count == 0 || view.rows == 0 || view.cols == 0 {
		return
	}
	ensure(len(dst) >= count*view.rows, "the projection destination is too small")
	ensure(len(src) >= count*view.cols, "the projection source is too short")
	if count == 1 {
		cpu.mat_vec(dst[:view.rows], mat_weight(view), src[:view.cols], k.scratch, k.pool)
		return
	}
	if prefill_repacked(dst, src, view, count, k) {
		return
	}
	when LFM3_AVX2 {
		if prefill_native_supported(view.dtype) {
			prefill_native(dst, src, view, {}, false, k)
			return
		}
	}
	prefill_portable(dst, src, view, {}, false, k)
}

// Quantize_Job is one dispatch of the batched activation quantizer.
@(private)
Quantize_Job :: struct {
	src:  []f32,
	cols: int,
	nb:   int,
	rows: int,
	q8:   []quant.Block_Q8_K,
}

@(private)
quantize_rows_body :: proc(start, end, _: int, user_data: rawptr) {
	when LFM3_AVX2 {
		job := (^Quantize_Job)(user_data)
		for t in start ..< end {
			cpu.quantize_row_q8_k_avx2(
				job.src[t*job.cols:(t+1)*job.cols],
				job.q8[t*job.nb:(t+1)*job.nb],
			)
		}
	}
}

// Prefill_Job is one row-tile sweep of the quantized prefill matrix product.
@(private)
Prefill_Job :: struct {
	dst:      []f32,
	q8:       []quant.Block_Q8_K,
	weight:   cpu.Mat_Weight,
	up:       cpu.Mat_Weight,
	rows:     int,
	cols:     int,
	nb:       int,
	row_bytes: int,
	up_row_bytes: int,
	t0:       int,
	tb:       int,
	count:    int,
	swiglu:   bool,
}

@(private)
prefill_tile_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Prefill_Job)(user_data)
	rows := job.rows
	for tile in start ..< end {
		r0 := tile*PREFILL_ROWS_PER_TILE
		valid := min(PREFILL_ROWS_PER_TILE, rows - r0)

		pointers: [PREFILL_ROWS_PER_TILE]rawptr
		up_pointers: [PREFILL_ROWS_PER_TILE]rawptr
		for r in 0 ..< PREFILL_ROWS_PER_TILE {
			row := min(r0 + r, rows - 1)
			pointers[r] = rawptr(raw_data(job.weight.data[row*job.row_bytes:]))
			if job.swiglu {
				up_pointers[r] = rawptr(raw_data(job.up.data[row*job.up_row_bytes:]))
			}
		}

		production: [PREFILL_ROWS_PER_TILE*PREFILL_TOKENS_PER_GROUP]f32
		up_output: [PREFILL_ROWS_PER_TILE*PREFILL_TOKENS_PER_GROUP]f32

		group := 0
		for ; group*PREFILL_TOKENS_PER_GROUP < job.tb; group += 1 {
			first := group*PREFILL_TOKENS_PER_GROUP
			ys: [PREFILL_TOKENS_PER_GROUP][^]quant.Block_Q8_K
			for lane in 0 ..< PREFILL_TOKENS_PER_GROUP {
				// Past the last token the group repeats it: the arithmetic stays
				// valid and the duplicate results are simply not stored.
				token := job.t0 + min(first + lane, job.count - 1)
				ys[lane] = raw_data(job.q8[token*job.nb:])
			}
			gemm_group(job.weight.dtype, pointers, job.nb, ys, production[:])
			if job.swiglu {
				gemm_group(job.up.dtype, up_pointers, job.nb, ys, up_output[:])
			}
			lane_count := min(PREFILL_TOKENS_PER_GROUP, job.tb - first)
			for lane in 0 ..< lane_count {
				token := job.t0 + first + lane
				for r in 0 ..< valid {
					index := token*rows + r0 + r
					if job.swiglu {
						gate := production[r*PREFILL_TOKENS_PER_GROUP + lane]
						up := up_output[r*PREFILL_TOKENS_PER_GROUP + lane]
						job.dst[index] = cpu.silu(gate)*up
					} else {
						job.dst[index] = production[r*PREFILL_TOKENS_PER_GROUP + lane]
					}
				}
			}
		}
	}
}

// gemm_group runs one four-row, eight-token tile of the quantized kernels.
@(private)
gemm_group :: proc(
	dtype: tensor.DType,
	pointers: [PREFILL_ROWS_PER_TILE]rawptr,
	nb: int,
	ys: [PREFILL_TOKENS_PER_GROUP][^]quant.Block_Q8_K,
	out: []f32,
) {
	ensure(len(out) >= PREFILL_ROWS_PER_TILE*PREFILL_TOKENS_PER_GROUP, "the tile output is too short")
	when LFM3_AVX2 {
		switch dtype {
		case .Q4_K:
			rows: [PREFILL_ROWS_PER_TILE][^]quant.Block_Q4_K
			for r in 0 ..< PREFILL_ROWS_PER_TILE {
				rows[r] = cast([^]quant.Block_Q4_K)pointers[r]
			}
			cpu.dot_q4_k_avx2(rows, nb, ys, raw_data(out))
		case .Q5_K:
			rows: [PREFILL_ROWS_PER_TILE][^]quant.Block_Q5_K
			for r in 0 ..< PREFILL_ROWS_PER_TILE {
				rows[r] = cast([^]quant.Block_Q5_K)pointers[r]
			}
			cpu.dot_q5_k_avx2(rows, nb, ys, raw_data(out))
		case .Q6_K:
			rows: [PREFILL_ROWS_PER_TILE][^]quant.Block_Q6_K
			for r in 0 ..< PREFILL_ROWS_PER_TILE {
				rows[r] = cast([^]quant.Block_Q6_K)pointers[r]
			}
			cpu.dot_q6_k_avx2(rows, nb, ys, raw_data(out))
		case .F32, .F16, .BF16, .Q8_0, .IQ4_NL, .IQ4_XS, .Q8_K, .I32, .U32:
			panic("model: unsupported prefill weight dtype")
		}
	} else {
		panic("model: the quantized tile kernels need the AVX2 target features")
	}
}

// prefill_repacked multiplies `view` by `count` activation rows through the
// interleaved Q4_K sidecar and reports true. It reports false, writing nothing,
// when the view is not a repackable Q4_K matrix, the batch is a single row, or
// the sidecar cannot be opened; the caller then runs its existing kernel.
@(private)
prefill_repacked :: proc(dst, src: []f32, view: Tensor_View, count: int, k: ^Kernels) -> bool {
	if count < 2 || view.dtype != .Q4_K || view.rows%cpu.REPACK_Q4_K_ROWS != 0 || view.cols%quant.QK_K != 0 {
		return false
	}
	if os.get_env(LFM3_Q4_K_REPACK_ENV, context.temp_allocator) != "1" {
		return false
	}
	repacked, ok := lfm3_q4_k_sidecar_open(k, view)
	if !ok {
		return false
	}
	defer cpu.repacked_q4_k_destroy(&repacked)
	nb := view.cols/quant.QK_K
	ensure(len(k.q8) >= count*nb, "the prefill activation workspace is too small")
	ensure(len(dst) >= count*view.rows, "the projection destination is too small")
	cpu.repack_quantize_rows(src, count, view.cols, k.q8[:count*nb], k.pool)
	cpu.mat_mul_q4_k_repacked(dst[:count*view.rows], repacked, k.q8[:count*nb], count, k.pool)
	return true
}

// prefill_native multiplies `view` by `count` activation rows with the quantized
// tile kernels, writing `count * view.rows` floats into `dst`.
//
// The activation rows are quantized to Q8_K once per call, then each four-row
// weight tile is swept over a `PREFILL_TOKEN_BLOCK`-token block of activations.
// That ordering keeps the quantized input in L2 while every weight row streams
// once, which is what the kernels need to stay compute bound. With `swiglu` set,
// `up` is the paired FFN projection and the tile epilogue writes
// `silu(gate) * up` instead of the gate value alone.
@(private)
prefill_native :: proc(
	dst, src: []f32,
	view, up: Tensor_View,
	swiglu: bool,
	k: ^Kernels,
) {
	count := k.count
	rows := view.rows
	cols := view.cols
	nb := cols/quant.QK_K
	ensure(cols%quant.QK_K == 0, "a prefill projection must be a whole number of Q8_K blocks")
	ensure(len(k.q8) >= count*nb, "the prefill activation workspace is too small")
	ensure(len(dst) >= count*rows, "the projection destination is too small")
	ensure(len(src) >= count*cols, "the projection source is too short")
	if swiglu {
		ensure(up.rows == rows && up.cols == cols, "the paired FFN weights must match")
	}

	quantize := Quantize_Job {
		src  = src,
		cols = cols,
		nb   = nb,
		rows = count,
		q8   = k.q8,
	}
	if count > 1 && k.pool != nil && k.pool.num_threads > 1 && count >= 8 {
		tensor.parallel_for(k.pool, count, rawptr(&quantize), quantize_rows_body)
	} else {
		quantize_rows_body(0, count, 0, rawptr(&quantize))
	}

	job := Prefill_Job {
		dst          = dst,
		q8           = k.q8,
		weight       = mat_weight(view),
		rows         = rows,
		cols         = cols,
		nb           = nb,
		row_bytes    = tensor_view_row_bytes(view),
		t0           = 0,
		count        = count,
		swiglu       = swiglu,
	}
	if swiglu {
		job.up = mat_weight(up)
		job.up_row_bytes = tensor_view_row_bytes(up)
	}

	row_tiles := (rows + PREFILL_ROWS_PER_TILE - 1)/PREFILL_ROWS_PER_TILE
	block := min(count, PREFILL_TOKEN_BLOCK)
	for job.t0 < count {
		job.tb = min(block, count - job.t0)
		if k.pool != nil && k.pool.num_threads > 1 && row_tiles >= 2 {
			tensor.parallel_for(k.pool, row_tiles, rawptr(&job), prefill_tile_body)
		} else {
			prefill_tile_body(0, row_tiles, 0, rawptr(&job))
		}
		job.t0 += job.tb
	}
}

// LFM3_Q4_K_REPACK_ENV set to "1" routes multi-token Q4_K prefill projections
// through the interleaved sidecar. It is off by default: the AVX2 repacked kernel
// rounds its float fold differently from the prefill kernel, and the Q8_K
// requantization between projections turns that into a visible logit drift.
@(private)
LFM3_Q4_K_REPACK_ENV :: "TERNSHIFT_Q4_K_REPACK"

// lfm3_q4_k_sidecar_open reads or creates a model-locality-independent cache and
// maps its records for the duration of one projection. The map never outlives the
// call, so weight and state teardown cannot retain a mapping.
@(private)
lfm3_q4_k_sidecar_open :: proc(k: ^Kernels, view: Tensor_View) -> (weight: cpu.Repacked_Q4_K, ok: bool) {
	if view.info == nil || k == nil {
		return {}, false
	}
	w := k.weights
	if w == nil || w.file == nil || int(view.info.shard) >= len(w.file.shards) {
		return {}, false
	}
	shard := &w.file.shards[view.info.shard]
	mtime, mtime_err := os.modification_time_by_path(shard.path)
	if mtime_err != nil || shard.size == 0 {
		return {}, false
	}
	mtime_ns := time.time_to_unix_nano(mtime)
	cache_dir := lfm3_repack_cache_dir()
	if cache_dir == "" {
		return {}, false
	}
	if os.make_directory_all(cache_dir) != nil && !os.is_dir(cache_dir) {
		return {}, false
	}
	key_hash := lfm3_repack_hash(shard.path, view.info.name, view.info.offset)
	cache_path := fmt.tprintf("%s/%s-%x-%x-%x.tsrepack", cache_dir, filepath.base(shard.path), shard.size, mtime_ns, key_hash)
	mapped, open_err := cpu.repack_sidecar_mmap_open(cache_path, shard.size, mtime_ns)
	if open_err == .None && mapped.rows == view.rows && mapped.cols == view.cols {
		return mapped, true
	}
	cpu.repacked_q4_k_destroy(&mapped)

	built, build_err := cpu.repack_q4_k_from_raw(view.data, view.rows, view.cols)
	if build_err != .None {
		return {}, false
	}
	defer cpu.repacked_q4_k_destroy(&built)
	temp_path := fmt.tprintf("%s.tmp.%d.%d", cache_path, os.get_pid(), time.time_to_unix_nano(time.now()))
	if cpu.repack_sidecar_write(temp_path, built, shard.size, mtime_ns) != .None {
		os.remove(temp_path)
		return {}, false
	}
	if os.rename(temp_path, cache_path) != nil {
		os.remove(temp_path)
	}
	cpu.repacked_q4_k_destroy(&built)
	mapped, open_err = cpu.repack_sidecar_mmap_open(cache_path, shard.size, mtime_ns)
	if open_err != .None || mapped.rows != view.rows || mapped.cols != view.cols {
		cpu.repacked_q4_k_destroy(&mapped)
		return {}, false
	}
	return mapped, true
}

@(private)
lfm3_repack_cache_dir :: proc() -> string {
	if xdg := os.get_env("XDG_CACHE_HOME", context.temp_allocator); xdg != "" {
		return fmt.tprintf("%s/ternshift/repack", xdg)
	}
	if home := os.get_env("HOME", context.temp_allocator); home != "" {
		return fmt.tprintf("%s/.cache/ternshift/repack", home)
	}
	return "/tmp/ternshift-repack"
}

@(private)
lfm3_repack_hash :: proc(path, name: string, offset: u64) -> u64 {
	hash := u64(14695981039346656037)
	for byte in path {
		hash = (hash ~ u64(byte))*1099511628211
	}
	hash = hash*1099511628211
	for byte in name {
		hash = (hash ~ u64(byte))*1099511628211
	}
	return (hash ~ offset)*1099511628211
}

// prefill_portable is the fallback matrix product: `cpu.mat_mul` over a small
// token block so its quantized-activation workspace stays about a megabyte.
//
// It is the whole path on a target without the AVX2 kernels, and the path for a
// weight dtype the tile kernels do not consume. With `swiglu` set, the up
// projection goes through a block-sized staging buffer before the activation is
// applied in place.
@(private)
prefill_portable :: proc(
	dst, src: []f32,
	view, up: Tensor_View,
	swiglu: bool,
	k: ^Kernels,
) {
	count := k.count
	rows := view.rows
	cols := view.cols
	ensure(len(dst) >= count*rows, "the projection destination is too small")
	ensure(len(src) >= count*cols, "the projection source is too short")
	if swiglu {
		ensure(up.rows == rows && up.cols == cols, "the paired FFN weights must match")
	}

	block := min(count, PREFILL_PORTABLE_ROWS)
	scratch: cpu.Scratch
	scratch_err := cpu.scratch_init(&scratch, cols, block)
	ensure(scratch_err == nil, "cannot allocate the prefill fallback workspace")
	defer cpu.scratch_destroy(&scratch)

	up_staging: []f32
	if swiglu {
		up_staging = make([]f32, block*rows, context.allocator) or_else panic("out of memory")
	}
	defer if up_staging != nil {
		delete(up_staging, context.allocator)
	}

	weight := mat_weight(view)
	for t0 := 0; t0 < count; t0 += block {
		taken := min(block, count - t0)
		block_dst := dst[t0*rows:][:taken*rows]
		block_src := src[t0*cols:][:taken*cols]
		cpu.mat_mul(block_dst, weight, block_src, taken, &scratch, k.pool)
		if swiglu {
			block_up := up_staging[:taken*rows]
			cpu.mat_mul(block_up, mat_weight(up), block_src, taken, &scratch, k.pool)
			cpu.swiglu(block_dst, block_dst, block_up)
		}
	}
}

// float_vector exposes an F32 tensor view as weights for a norm or convolution.
@(private)
float_vector :: proc(view: Tensor_View) -> ([]f32, bool) {
	return tensor_view_f32(view)
}
