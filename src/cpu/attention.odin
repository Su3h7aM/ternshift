package cpu

import "base:intrinsics"
import "core:mem"
import "core:math"
import "core:slice"
import "../quant"
import "../tensor"
import "../tracy"

// Grouped-query attention matching LFM3: `n_head` query heads share `n_head_kv`
// key/value heads (heads map contiguously: head h reads kv head
// `h*n_head_kv/n_head`), optional causal sliding window, and a softmax computed
// with an online maximum and normalizer so it stays numerically stable without a
// per-key logit buffer.
//
// The cache is a contiguous `[max_seq][n_head_kv*head_dim]` row per token, in
// F32 for parity or F16 to halve memory. Positions are absolute and never wrap:
// the caller sizes `max_seq` to the context it will run.

// Per-head layout and masking parameters for one attention layer.
Attention_Config :: struct {
	n_head:     int,
	n_head_kv:  int,
	head_dim:   int,
	// Softmax scale. LFM3 uses 1/sqrt(head_dim); see attention_config.
	scale:      f32,
	// Sliding-window size in tokens. 0 disables the window (causal only).
	swa_window: int,
}

// Builds a config with the standard `1/sqrt(head_dim)` scale.
attention_config :: proc(
	n_head, n_head_kv, head_dim: int,
	swa_window := 0,
) -> Attention_Config {
	ensure(n_head > 0, "n_head must be positive")
	ensure(n_head_kv > 0, "n_head_kv must be positive")
	ensure(n_head >= n_head_kv, "n_head must cover n_head_kv")
	ensure(head_dim > 0, "head_dim must be positive")
	ensure(swa_window >= 0, "swa_window must be non-negative")
	return {
		n_head = n_head,
		n_head_kv = n_head_kv,
		head_dim = head_dim,
		scale = 1.0/math.sqrt_f32(f32(head_dim)),
		swa_window = swa_window,
	}
}

// The KV cache of one attention layer.
//
// `k_data` and `v_data` each hold `max_seq * kv_dim` elements in `dtype`
// (F32 or F16), laid out as consecutive per-token rows. kv_dim is
// `n_head_kv * head_dim`.
KV_Cache :: struct {
	dtype:     tensor.DType,
	max_seq:   int,
	kv_dim:    int,
	k_data:    []u8,
	v_data:    []u8,
	allocator: mem.Allocator,
}

// Allocates an empty cache for `max_seq` tokens. `dtype` must be F32 or F16.
// Memory comes from `allocator`, which kv_cache_destroy reuses.
kv_cache_init :: proc(
	cache: ^KV_Cache,
	max_seq, n_head_kv, head_dim: int,
	dtype: tensor.DType,
	allocator := context.allocator,
	loc := #caller_location,
) -> (err: mem.Allocator_Error) {
	ensure(cache != nil, "cache must not be nil")
	ensure(max_seq >= 0, "max_seq must be non-negative")
	ensure(n_head_kv > 0, "n_head_kv must be positive")
	ensure(head_dim > 0, "head_dim must be positive")
	ensure(
		dtype == .F32 || dtype == .F16,
		"KV cache dtype must be F32 or F16",
	)

	kv_cache_destroy(cache)
	cache.allocator = allocator
	cache.dtype = dtype
	cache.max_seq = max_seq
	cache.kv_dim = n_head_kv*head_dim

	element_bytes := dtype == .F32 ? size_of(f32) : size_of(u16)
	byte_size := max_seq*cache.kv_dim*element_bytes
	cache.k_data, err = make([]u8, byte_size, allocator, loc)
	if err != nil {
		kv_cache_destroy(cache)
		return
	}
	cache.v_data, err = make([]u8, byte_size, allocator, loc)
	if err != nil {
		kv_cache_destroy(cache)
		return
	}
	return nil
}

// Releases both cache buffers and zeroes the cache.
kv_cache_destroy :: proc(cache: ^KV_Cache) {
	if cache == nil {
		return
	}
	allocator := cache.allocator
	delete(cache.k_data, allocator)
	delete(cache.v_data, allocator)
	cache^ = {}
}

// Zeroes every cache slot, keeping the allocation. Use it between sequences.
kv_cache_clear :: proc(cache: ^KV_Cache) {
	for &byte in cache.k_data {
		byte = 0
	}
	for &byte in cache.v_data {
		byte = 0
	}
}

// Copies the key/value row for one token into slot `pos`. `k` and `v` each hold
// `kv_dim` elements.
kv_cache_store :: proc(cache: ^KV_Cache, pos: int, k, v: []f32) {
	assert(pos >= 0 && pos < cache.max_seq, "KV cache position is out of range")
	assert(len(k) >= cache.kv_dim, "k is shorter than kv_dim")
	assert(len(v) >= cache.kv_dim, "v is shorter than kv_dim")
	base := pos*cache.kv_dim
	#partial switch cache.dtype {
	case .F32:
		k_dst := slice.reinterpret([]f32, cache.k_data)
		v_dst := slice.reinterpret([]f32, cache.v_data)
		copy(k_dst[base:base+cache.kv_dim], k[:cache.kv_dim])
		copy(v_dst[base:base+cache.kv_dim], v[:cache.kv_dim])
	case .F16:
		k_dst := slice.reinterpret([]u16, cache.k_data)
		v_dst := slice.reinterpret([]u16, cache.v_data)
		for i in 0..<cache.kv_dim {
			k_dst[base+i] = quant.f32_to_f16(k[i])
			v_dst[base+i] = quant.f32_to_f16(v[i])
		}
	case .BF16, .Q8_0, .Q4_K, .Q5_K, .Q6_K, .Q8_K, .IQ4_XS, .IQ4_NL, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S, .IQ1_S, .IQ1_M, .I32, .U32:
		panic("cpu: unsupported KV cache dtype")
	}
}

// F32 and F16 cache reads; the generic attention kernel resolves the right
// member of the group for its storage type.
@(private)
kv_load_f32 :: proc "contextless" (value: f32) -> f32 {
	return value
}

@(private)
kv_load_f16 :: proc "contextless" (value: u16) -> f32 {
	return quant.f16_to_f32(value)
}

@(private)
kv_load :: proc{kv_load_f32, kv_load_f16}

// First key position visible at `pos` under the causal (and optional sliding)
// mask. Standard LFM3 masking keeps a key when `pos - key_pos < swa_window`.
@(private)
attention_window_start :: proc(pos, swa_window: int) -> int {
	if swa_window <= 0 {
		return 0
	}
	return max(0, pos - swa_window + 1)
}

// Query heads that share one KV head are computed together, so each key and
// value row is streamed once per group rather than once per head. A group
// wider than this is split into chunks; chunking only changes how often K and V
// are read, never the arithmetic of a head.
@(private)
ATTENTION_GROUP_MAX :: 8

@(private)
Attn_Lanes :: #simd[8]f32

// Loads eight elements of a F32 row, or eight F16 elements converted to F32.
@(private)
attention_load_lanes :: proc(p: []$T) -> Attn_Lanes {
	when T == f32 {
		return intrinsics.unaligned_load(cast(^Attn_Lanes)raw_data(p))
	} else {
		buf: [8]f32
		for i in 0..<8 {
			buf[i] = kv_load(p[i])
		}
		return transmute(Attn_Lanes)buf
	}
}

// Dot product of the first `n` elements of `q` and `k`. The AVX2 path sums
// eight lanes at a time; the portable path is the scalar reference order.
@(private)
attention_dot :: proc(q: []f32, k: []$T, n: int) -> f32 {
	when AVX2_KERNELS {
		acc := Attn_Lanes{}
		nv := n - n%8
		for d := 0; d < nv; d += 8 {
			acc += attention_load_lanes(q[d:]) * attention_load_lanes(k[d:])
		}
		sum := intrinsics.simd_reduce_add_bisect(acc)
		for d in nv..<n {
			sum += q[d]*kv_load(k[d])
		}
		return sum
	} else {
		sum := f32(0)
		for d in 0..<n {
			sum += q[d]*kv_load(k[d])
		}
		return sum
	}
}

// out[0:n] += w * v[0:n].
@(private)
attention_axpy :: proc(out: []f32, v: []$T, w: f32, n: int) {
	when AVX2_KERNELS {
		wv := Attn_Lanes(w)
		nv := n - n%8
		for d := 0; d < nv; d += 8 {
			acc := intrinsics.unaligned_load(cast(^Attn_Lanes)&out[d])
			intrinsics.unaligned_store(
				cast(^Attn_Lanes)&out[d],
				acc + wv*attention_load_lanes(v[d:]),
			)
		}
		for d in nv..<n {
			out[d] += w*kv_load(v[d])
		}
	} else {
		for d in 0..<n {
			out[d] += w*kv_load(v[d])
		}
	}
}

// First query head that maps to `kv_head`. Head h reads kv head
// `h*n_head_kv/n_head`, so the heads of one KV group are the contiguous range
// [attention_group_begin(kv), attention_group_begin(kv+1)).
@(private)
attention_group_begin :: proc(kv_head: int, cfg: Attention_Config) -> int {
	return (kv_head*cfg.n_head + cfg.n_head_kv - 1)/cfg.n_head_kv
}

KV_Rows :: struct {
	dtype: quant.KV_Cache_Type,
	data:  []u8,
	rows:  []f32,
}

@(private)
attention_slice :: #force_inline proc(cache: []$T, row, width: int) -> []T {
	return cache[row:][:width]
}

kv_decode_row :: proc(cache: KV_Rows, row, width: int) -> []f32 {
	if cache.data == nil {
		return cache.rows[row:][:width]
	}
	stride := quant.kv_row_bytes(cache.dtype, width)
	dst := cache.rows[row%len(cache.rows):][:width]
	quant.dequantize_kv_row(cache.dtype, cache.data[row/width*stride:][:stride], dst)
	return dst
}

@(private)
attention_row :: proc{attention_slice, kv_decode_row}

// Attention for query heads `h_begin..<h_end` of one token against keys
// `first_key...last_key`. `out` and `q` are the full `n_head*head_dim` rows of
// that token, and heads of the range all read kv head `kv_head`.
//
// Each key row is loaded once and dotted with every head of the chunk, and
// each value row is accumulated into every head of the chunk. The softmax is
// online: a running maximum and normalizer per head, with the head's output
// rescaled whenever the maximum grows. Every head's operations depend only on
// its own q and the shared rows, so a head gives the same bits whatever range
// it is computed in.
@(private)
attention_group_typed :: proc(
	out, q: []f32,
	k_cache, v_cache: $Cache,
	kv_dim, head_dim, kv_head, h_begin, h_end, first_key, last_key: int,
	scale: f32,
	$scoped: bool,
	scopes: []i32 = nil,
	query_scope: i32 = 0,
) {
	k_off := kv_head*head_dim
	for g0 := h_begin; g0 < h_end; g0 += ATTENTION_GROUP_MAX {
		g1 := min(g0+ATTENTION_GROUP_MAX, h_end)
		n := g1 - g0
		max_score: [ATTENTION_GROUP_MAX]f32
		sum: [ATTENTION_GROUP_MAX]f32
		for i in 0..<n {
			max_score[i] = -math.INF_F32
			for d in 0..<head_dim {
				out[(g0+i)*head_dim+d] = 0
			}
		}

		for key_pos in first_key..=last_key {
			when scoped {
				if query_scope != 0 && scopes[key_pos] != 0 && scopes[key_pos] != query_scope {
					continue
				}
			}
			row := key_pos*kv_dim + k_off
			k_row := attention_row(k_cache, row, head_dim)
			v_row := attention_row(v_cache, row, head_dim)
			scores: [ATTENTION_GROUP_MAX]f32
			for i in 0..<n {
				h := g0 + i
				scores[i] = attention_dot(q[h*head_dim:(h+1)*head_dim], k_row, head_dim)*scale
			}
			for i in 0..<n {
				h := g0 + i
				out_head := out[h*head_dim:(h+1)*head_dim]
				s := scores[i]
				if s > max_score[i] {
					if sum[i] > 0 {
						c := math.exp_f32(max_score[i] - s)
						sum[i] *= c
						for d in 0..<head_dim {
							out_head[d] *= c
						}
					}
					max_score[i] = s
				}
				w := math.exp_f32(s - max_score[i])
				sum[i] += w
				attention_axpy(out_head, v_row, w, head_dim)
			}
		}

		for i in 0..<n {
			h := g0 + i
			inv := 1.0/sum[i]
			for d in 0..<head_dim {
				out[h*head_dim+d] *= inv
			}
		}
	}
}

@(private)
Packed_Attention_Job :: struct {
	out, query: []f32,
	keys, values: KV_Rows,
	first, count: int,
	cfg: Attention_Config,
}

@(private)
packed_attention_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Packed_Attention_Job)(user_data)
	cfg := job.cfg
	width := cfg.n_head*cfg.head_dim
	for head in start..<end {
		for token in 0..<job.count {
			pos := job.first + token
			attention_group_typed(
				job.out[token*width:][:width], job.query[token*width:][:width],
				job.keys, job.values, cfg.n_head_kv*cfg.head_dim, cfg.head_dim, head,
				attention_group_begin(head, cfg), attention_group_begin(head+1, cfg),
				attention_window_start(pos, cfg.swa_window), pos, cfg.scale, false,
			)
		}
	}
}

gqa_attention_packed :: proc(
	out, query: []f32, keys, values: KV_Rows, first, count: int,
	cfg: Attention_Config, pool: ^tensor.Thread_Pool,
) {
	job := Packed_Attention_Job{out, query, keys, values, first, count, cfg}
	tensor.parallel_for(pool, cfg.n_head_kv, rawptr(&job), packed_attention_body)
}

@(private)
Attention_Step_Job :: struct {
	out:       []f32,
	q:         []f32,
	cache:     ^KV_Cache,
	pos:       int,
	first_key: int,
	cfg:       Attention_Config,
}

@(private)
attention_step_typed :: proc(
	job: ^Attention_Step_Job,
	k_cache, v_cache: []$T,
	start, end: int,
) {
	cfg := job.cfg
	for h in start..<end {
		kv_head := h*cfg.n_head_kv/cfg.n_head
		attention_group_typed(
			job.out,
			job.q,
			k_cache,
			v_cache,
			job.cache.kv_dim,
			cfg.head_dim,
			kv_head,
			h,
			h+1,
			job.first_key,
			job.pos,
			cfg.scale,
			false,
		)
	}
}

@(private)
attention_step_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Attention_Step_Job)(user_data)
	#partial switch job.cache.dtype {
	case .F32:
		attention_step_typed(
			job,
			slice.reinterpret([]f32, job.cache.k_data),
			slice.reinterpret([]f32, job.cache.v_data),
			start,
			end,
		)
	case .F16:
		attention_step_typed(
			job,
			slice.reinterpret([]u16, job.cache.k_data),
			slice.reinterpret([]u16, job.cache.v_data),
			start,
			end,
		)
	case .BF16, .Q8_0, .Q4_K, .Q5_K, .Q6_K, .Q8_K, .IQ4_XS, .IQ4_NL, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S, .IQ1_S, .IQ1_M, .I32, .U32:
		panic("cpu: unsupported KV cache dtype")
	}
}

// One decode step: stores the new key/value rows in `cache[pos]`, then computes
// attention for the single query token in `q`.
//
// `q` holds `n_head * head_dim` elements, `k`/`v` hold `n_head_kv * head_dim`,
// and `out` is overwritten with `n_head * head_dim` elements. Heads are spread
// over `pool`; a nil pool runs on the calling thread. Allocates nothing.
gqa_attention_step :: proc(
	out, q, k, v: []f32,
	cache: ^KV_Cache,
	pos: int,
	cfg: Attention_Config,
	pool: ^tensor.Thread_Pool = nil,
) {
	tracy.zone("cpu.attention_step")
	assert(cache != nil, "cache must not be nil")
	assert(cache.dtype == .F32 || cache.dtype == .F16, "unsupported KV dtype")
	assert(cache.kv_dim == cfg.n_head_kv*cfg.head_dim, "cache shape mismatch")
	assert(pos >= 0 && pos < cache.max_seq, "attention position is out of range")
	assert(len(q) >= cfg.n_head*cfg.head_dim, "q is too short")
	assert(len(k) >= cfg.n_head_kv*cfg.head_dim, "k is too short")
	assert(len(v) >= cfg.n_head_kv*cfg.head_dim, "v is too short")
	assert(len(out) >= cfg.n_head*cfg.head_dim, "out is too short")

	kv_cache_store(cache, pos, k, v)

	job := Attention_Step_Job {
		out       = out,
		q         = q,
		cache     = cache,
		pos       = pos,
		first_key = attention_window_start(pos, cfg.swa_window),
		cfg       = cfg,
	}
	tensor.parallel_for(pool, cfg.n_head, rawptr(&job), attention_step_body)
}

@(private)
Attention_Prefill_Job :: struct {
	scopes:    []i32,
	out:       []f32,
	q:         []f32,
	cache:     ^KV_Cache,
	start_pos: int,
	n_tokens:  int,
	cfg:       Attention_Config,
}

// Work items are `(kv head, token)` pairs; each one covers the whole query
// group of its kv head for that token. Items are kv-head major, so a thread's
// contiguous range sweeps the key/value rows of one kv head, which stay in L2.
@(private)
attention_prefill_typed :: proc(
	job: ^Attention_Prefill_Job,
	k_cache, v_cache: []$T,
	start, end: int,
) {
	cfg := job.cfg
	head_dim := cfg.head_dim
	q_dim := cfg.n_head*head_dim
	for item in start..<end {
		kv_head := item/job.n_tokens
		slot := item%job.n_tokens
		t := slot/2 if slot%2 == 0 else job.n_tokens-1-slot/2
		pos := job.start_pos + t
		if len(job.scopes) > 0 {
			attention_group_typed(
				job.out[t*q_dim:][:q_dim], job.q[t*q_dim:][:q_dim],
				k_cache, v_cache, job.cache.kv_dim, head_dim, kv_head,
				attention_group_begin(kv_head, cfg), attention_group_begin(kv_head+1, cfg),
				0, job.n_tokens-1, cfg.scale, true, job.scopes, job.scopes[t],
			)
			continue
		}
		attention_group_typed(
			job.out[t*q_dim:(t+1)*q_dim],
			job.q[t*q_dim:(t+1)*q_dim],
			k_cache,
			v_cache,
			job.cache.kv_dim,
			head_dim,
			kv_head,
			attention_group_begin(kv_head, cfg),
			attention_group_begin(kv_head+1, cfg),
			attention_window_start(pos, cfg.swa_window),
			pos,
			cfg.scale,
			false,
		)
	}
}

@(private)
attention_prefill_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Attention_Prefill_Job)(user_data)
	#partial switch job.cache.dtype {
	case .F32:
		attention_prefill_typed(
			job,
			slice.reinterpret([]f32, job.cache.k_data),
			slice.reinterpret([]f32, job.cache.v_data),
			start,
			end,
		)
	case .F16:
		attention_prefill_typed(
			job,
			slice.reinterpret([]u16, job.cache.k_data),
			slice.reinterpret([]u16, job.cache.v_data),
			start,
			end,
		)
	case .BF16, .Q8_0, .Q4_K, .Q5_K, .Q6_K, .Q8_K, .IQ4_XS, .IQ4_NL, .IQ2_XXS, .IQ2_XS, .IQ2_S, .IQ3_XXS, .IQ3_S, .IQ1_S, .IQ1_M, .I32, .U32:
		panic("cpu: unsupported KV cache dtype")
	}
}

// Prefill attention for `n_tokens` query rows starting at `start_pos`.
//
// `q` is `[n_tokens][n_head*head_dim]`; `k` and `v` are
// `[n_tokens][n_head_kv*head_dim]`. Every key/value row is stored before any
// query runs, so token t attends causally to positions `<= start_pos + t`
// (optionally limited by the sliding window). Work is spread over
// `(token, kv head)` pairs, each computing its whole query group; all writes
// are disjoint. Allocates nothing.
gqa_attention_prefill :: proc(
	out, q, k, v: []f32,
	cache: ^KV_Cache,
	start_pos, n_tokens: int,
	cfg: Attention_Config,
	pool: ^tensor.Thread_Pool = nil,
) {
	tracy.zone("cpu.attention_prefill")
	assert(cache != nil, "cache must not be nil")
	assert(cache.dtype == .F32 || cache.dtype == .F16, "unsupported KV dtype")
	assert(cache.kv_dim == cfg.n_head_kv*cfg.head_dim, "cache shape mismatch")
	assert(start_pos >= 0, "start_pos must be non-negative")
	assert(n_tokens >= 0, "n_tokens must be non-negative")
	assert(
		start_pos + n_tokens <= cache.max_seq,
		"prefill exceeds the KV cache",
	)
	assert(len(q) >= n_tokens*cfg.n_head*cfg.head_dim, "q is too short")
	assert(len(k) >= n_tokens*cfg.n_head_kv*cfg.head_dim, "k is too short")
	assert(len(v) >= n_tokens*cfg.n_head_kv*cfg.head_dim, "v is too short")
	assert(len(out) >= n_tokens*cfg.n_head*cfg.head_dim, "out is too short")
	if n_tokens == 0 {
		return
	}

	kv_dim := cfg.n_head_kv*cfg.head_dim
	for t in 0..<n_tokens {
		kv_cache_store(
			cache,
			start_pos+t,
			k[t*kv_dim:(t+1)*kv_dim],
			v[t*kv_dim:(t+1)*kv_dim],
		)
	}

	attention_cached(out, q, cache, start_pos, n_tokens, cfg, pool)
}

// Computes attention over existing contiguous F32 key/value rows without
// updating them. kv_dim is the row stride in elements and start_row is the
// cache row of the first query.
gqa_attention_cached_f32 :: proc(
	out, q, k, v: []f32,
	kv_dim, start_row, n_tokens: int,
	cfg: Attention_Config,
	pool: ^tensor.Thread_Pool = nil,
	bidirectional_scopes: []i32 = nil,
) {
	assert(len(bidirectional_scopes) == 0 || (start_row == 0 && len(bidirectional_scopes) == n_tokens))
	assert(kv_dim >= cfg.n_head_kv*cfg.head_dim, "cache row is too short")
	assert(start_row >= 0 && n_tokens >= 0, "invalid query range")
	assert(len(q) >= n_tokens*cfg.n_head*cfg.head_dim, "q is too short")
	assert(len(out) >= n_tokens*cfg.n_head*cfg.head_dim, "out is too short")
	assert(len(k) >= (start_row+n_tokens)*kv_dim, "k is too short")
	assert(len(v) >= (start_row+n_tokens)*kv_dim, "v is too short")
	if n_tokens == 0 {
		return
	}
	cache := KV_Cache {
		dtype   = .F32,
		max_seq = start_row + n_tokens,
		kv_dim  = kv_dim,
		k_data  = slice.reinterpret([]u8, k),
		v_data  = slice.reinterpret([]u8, v),
	}
	attention_cached(out, q, &cache, start_row, n_tokens, cfg, pool, bidirectional_scopes)
}

@(private)
attention_cached :: proc(
	out, q: []f32,
	cache: ^KV_Cache,
	start_pos, n_tokens: int,
	cfg: Attention_Config,
	pool: ^tensor.Thread_Pool,
	scopes: []i32 = nil,
) {
	job := Attention_Prefill_Job {
		scopes    = cfg.swa_window == 0 ? scopes : nil,
		out       = out,
		q         = q,
		cache     = cache,
		start_pos = start_pos,
		n_tokens  = n_tokens,
		cfg       = cfg,
	}
	tensor.parallel_for(pool, n_tokens*cfg.n_head_kv, rawptr(&job), attention_prefill_body)
}
