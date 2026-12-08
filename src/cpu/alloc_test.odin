package cpu

import "core:mem"
import "core:testing"
import "../tensor"

// Proves the hot kernels allocate nothing: the tracking allocator must see zero
// allocation requests across a full mix of decode and prefill operations.
@(test)
forward_kernels_allocate_nothing :: proc(t: ^testing.T) {
	cols :: 256
	rows :: 3
	n_tokens :: 2

	x := make([]f32, n_tokens*cols)
	defer delete(x)
	fill_random(x, 227)
	out := make([]f32, n_tokens*rows)
	defer delete(out)
	row := make([]f32, rows)
	defer delete(row)

	weight_q4, reference_q4 := make_test_weight(.Q4_K, rows, cols)
	defer delete(reference_q4)
	defer delete(weight_q4.data)
	weight_q8, reference_q8 := make_test_weight(.Q8_0, rows, cols)
	defer delete(reference_q8)
	defer delete(weight_q8.data)
	weight_f32, reference_f32 := make_test_weight(.F32, rows, cols)
	defer delete(reference_f32)
	defer delete(weight_f32.data)

	scratch: Scratch
	err := scratch_init(&scratch, cols, n_tokens)
	testing.expect_value(t, err, nil)
	defer scratch_destroy(&scratch)

	pool: tensor.Thread_Pool
	pool_err := tensor.thread_pool_init(&pool, 4)
	testing.expect_value(t, pool_err, tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)

	norm_weight := make([]f32, cols)
	defer delete(norm_weight)
	fill_random(norm_weight, 229)
	head_dim :: 32
	n_heads :: cols/head_dim
	gate := make([]f32, n_heads)
	defer delete(gate)
	fill_random(gate, 233)

	conv_d_inner :: 8
	conv_l_cache :: 7
	conv_state := make([]f32, (conv_l_cache-1)*conv_d_inner)
	defer delete(conv_state)
	conv_weight := make([]f32, conv_l_cache*conv_d_inner)
	defer delete(conv_weight)
	bcx := make([]f32, n_tokens*3*conv_d_inner)
	defer delete(bcx)
	conv_out := make([]f32, n_tokens*conv_d_inner)
	defer delete(conv_out)
	fill_random(conv_weight, 239)
	fill_random(bcx, 241)

	cfg := attention_config(n_head = 2, n_head_kv = 1, head_dim = 16)
	kv_dim := cfg.n_head_kv*cfg.head_dim
	q_dim := cfg.n_head*cfg.head_dim
	q := make([]f32, n_tokens*q_dim)
	defer delete(q)
	k := make([]f32, n_tokens*kv_dim)
	defer delete(k)
	v := make([]f32, n_tokens*kv_dim)
	defer delete(v)
	attn_out := make([]f32, n_tokens*q_dim)
	defer delete(attn_out)
	fill_random(q, 251)
	fill_random(k, 257)
	fill_random(v, 263)

	cache: KV_Cache
	cache_err := kv_cache_init(&cache, 8, cfg.n_head_kv, cfg.head_dim, .F32)
	testing.expect_value(t, cache_err, nil)
	defer kv_cache_destroy(&cache)

	// Warm up every path (thread pool wakeups, libm state) before tracking.
	run_mixed_forward(
		scratch = &scratch,
		pool = &pool,
		weight_q4 = weight_q4,
		weight_q8 = weight_q8,
		weight_f32 = weight_f32,
		x = x,
		n_tokens = n_tokens,
		row = row,
		out = out,
		norm_weight = norm_weight,
		head_dim = head_dim,
		n_heads = n_heads,
		gate = gate,
		conv_state = conv_state,
		conv_weight = conv_weight,
		conv_d_inner = conv_d_inner,
		conv_l_cache = conv_l_cache,
		bcx = bcx,
		conv_out = conv_out,
		cache = &cache,
		q = q,
		k = k,
		v = v,
		attn_out = attn_out,
		cfg = cfg,
	)

	track: mem.Tracking_Allocator
	mem.tracking_allocator_init(&track, context.allocator)
	defer mem.tracking_allocator_destroy(&track)
	previous_allocator := context.allocator
	context.allocator = mem.tracking_allocator(&track)

	run_mixed_forward(
		scratch = &scratch,
		pool = &pool,
		weight_q4 = weight_q4,
		weight_q8 = weight_q8,
		weight_f32 = weight_f32,
		x = x,
		n_tokens = n_tokens,
		row = row,
		out = out,
		norm_weight = norm_weight,
		head_dim = head_dim,
		n_heads = n_heads,
		gate = gate,
		conv_state = conv_state,
		conv_weight = conv_weight,
		conv_d_inner = conv_d_inner,
		conv_l_cache = conv_l_cache,
		bcx = bcx,
		conv_out = conv_out,
		cache = &cache,
		q = q,
		k = k,
		v = v,
		attn_out = attn_out,
		cfg = cfg,
	)

	context.allocator = previous_allocator
	testing.expectf(
		t,
		track.total_allocation_count == 0,
		"forward pass made %d allocations",
		track.total_allocation_count,
	)
}

@(private)
run_mixed_forward :: proc(
	scratch: ^Scratch,
	pool: ^tensor.Thread_Pool,
	weight_q4, weight_q8, weight_f32: Mat_Weight,
	x: []f32,
	n_tokens: int,
	row, out: []f32,
	norm_weight: []f32,
	head_dim, n_heads: int,
	gate: []f32,
	conv_state, conv_weight: []f32,
	conv_d_inner, conv_l_cache: int,
	bcx, conv_out: []f32,
	cache: ^KV_Cache,
	q, k, v, attn_out: []f32,
	cfg: Attention_Config,
) {
	cols := weight_q4.cols

	rms_norm(row, x, norm_weight[:weight_q4.rows], 1e-5)
	rms_norm_heads(x[:n_heads*head_dim], norm_weight[:head_dim], n_heads, head_dim, 1e-5)
	rope_neox_heads(x[:n_heads*head_dim], 3, n_heads, head_dim, head_dim, 1e6)
	swiglu(row, x, x)
	vec_add(row, row, x)
	sigmoid_mul_heads(x[:n_heads*head_dim], gate[:n_heads], n_heads, head_dim)

	embed_row(weight_q4.data, .Q4_K, 0, cols, x)
	mat_vec(out, weight_q4, x, scratch, pool)
	mat_mul(out, weight_q8, x, n_tokens, scratch, pool)
	mat_vec_pair(out, row, weight_q4, weight_f32, x, scratch, pool)

	shortconv_step(
		conv_state,
		conv_weight,
		bcx,
		conv_out,
		conv_d_inner,
		conv_l_cache,
	)
	shortconv_prefill(
		conv_state,
		conv_weight,
		bcx,
		conv_out,
		n_tokens,
		conv_d_inner,
		conv_l_cache,
	)

	gqa_attention_step(attn_out, q, k, v, cache, 0, cfg, pool)
	gqa_attention_prefill(attn_out, q, k, v, cache, 0, n_tokens, cfg, pool)
}
