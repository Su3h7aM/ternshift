package cpu

import "core:fmt"
import "core:math"
import "core:slice"
import "core:testing"
import "core:time"
import "../tensor"

// Naive causal/SWA attention oracle over a sequence starting at position 0.
@(private)
attention_ref :: proc(
	out, q, k, v: []f32,
	n_tokens: int,
	cfg: Attention_Config,
) {
	head_dim := cfg.head_dim
	for t in 0..<n_tokens {
		pos := t
		first := attention_window_start(pos, cfg.swa_window)
		for h in 0..<cfg.n_head {
			kv_head := h*cfg.n_head_kv/cfg.n_head
			q_off := (t*cfg.n_head+h)*head_dim
			max_score := -math.INF_F32
			for key_pos in first..=pos {
				k_off := (key_pos*cfg.n_head_kv+kv_head)*head_dim
				dot := f32(0)
				for d in 0..<head_dim {
					dot += q[q_off+d]*k[k_off+d]
				}
				score := dot*cfg.scale
				if score > max_score {
					max_score = score
				}
			}
			out_off := q_off
			for d in 0..<head_dim {
				out[out_off+d] = 0
			}
			sum := f32(0)
			for key_pos in first..=pos {
				k_off := (key_pos*cfg.n_head_kv+kv_head)*head_dim
				v_off := k_off
				dot := f32(0)
				for d in 0..<head_dim {
					dot += q[q_off+d]*k[k_off+d]
				}
				weight := math.exp_f32(dot*cfg.scale - max_score)
				sum += weight
				for d in 0..<head_dim {
					out[out_off+d] += weight*v[v_off+d]
				}
			}
			for d in 0..<head_dim {
				out[out_off+d] /= sum
			}
		}
	}
}

@(test)
gqa_attention_step_matches_reference :: proc(t: ^testing.T) {
	n_tokens :: 7
	cfg := attention_config(n_head = 4, n_head_kv = 2, head_dim = 8)
	kv_dim := cfg.n_head_kv*cfg.head_dim
	q_dim := cfg.n_head*cfg.head_dim

	q := make([]f32, n_tokens*q_dim)
	defer delete(q)
	k := make([]f32, n_tokens*kv_dim)
	defer delete(k)
	v := make([]f32, n_tokens*kv_dim)
	defer delete(v)
	fill_random(q, 103)
	fill_random(k, 107)
	fill_random(v, 109)

	want := make([]f32, n_tokens*q_dim)
	defer delete(want)
	attention_ref(want, q, k, v, n_tokens, cfg)

	cache: KV_Cache
	err := kv_cache_init(&cache, n_tokens, cfg.n_head_kv, cfg.head_dim, .F32)
	testing.expect_value(t, err, nil)
	defer kv_cache_destroy(&cache)

	got := make([]f32, n_tokens*q_dim)
	defer delete(got)
	for token in 0..<n_tokens {
		gqa_attention_step(
			got[token*q_dim:(token+1)*q_dim],
			q[token*q_dim:(token+1)*q_dim],
			k[token*kv_dim:(token+1)*kv_dim],
			v[token*kv_dim:(token+1)*kv_dim],
			&cache,
			token,
			cfg,
		)
	}
	expect_close(t, got, want, 1e-5, "gqa_attention_step")
}

@(test)
gqa_attention_prefill_equals_sequential_steps :: proc(t: ^testing.T) {
	n_tokens :: 9
	cfg := attention_config(n_head = 3, n_head_kv = 1, head_dim = 16)
	kv_dim := cfg.n_head_kv*cfg.head_dim
	q_dim := cfg.n_head*cfg.head_dim

	q := make([]f32, n_tokens*q_dim)
	defer delete(q)
	k := make([]f32, n_tokens*kv_dim)
	defer delete(k)
	v := make([]f32, n_tokens*kv_dim)
	defer delete(v)
	fill_random(q, 113)
	fill_random(k, 127)
	fill_random(v, 131)

	step_cache: KV_Cache
	err := kv_cache_init(&step_cache, n_tokens, cfg.n_head_kv, cfg.head_dim, .F32)
	testing.expect_value(t, err, nil)
	defer kv_cache_destroy(&step_cache)
	step_out := make([]f32, n_tokens*q_dim)
	defer delete(step_out)
	for token in 0..<n_tokens {
		gqa_attention_step(
			step_out[token*q_dim:(token+1)*q_dim],
			q[token*q_dim:(token+1)*q_dim],
			k[token*kv_dim:(token+1)*kv_dim],
			v[token*kv_dim:(token+1)*kv_dim],
			&step_cache,
			token,
			cfg,
		)
	}

	prefill_cache: KV_Cache
	err = kv_cache_init(&prefill_cache, n_tokens, cfg.n_head_kv, cfg.head_dim, .F32)
	testing.expect_value(t, err, nil)
	defer kv_cache_destroy(&prefill_cache)
	prefill_out := make([]f32, n_tokens*q_dim)
	defer delete(prefill_out)
	gqa_attention_prefill(prefill_out, q, k, v, &prefill_cache, 0, n_tokens, cfg)

	expect_exact(t, prefill_out, step_out, "attention prefill vs steps")
}

@(test)
gqa_attention_prefill_continues_from_existing_cache :: proc(t: ^testing.T) {
	prefix_tokens :: 3
	chunk_tokens :: 4
	total_tokens :: prefix_tokens + chunk_tokens
	cfg := attention_config(n_head = 2, n_head_kv = 2, head_dim = 8)
	kv_dim := cfg.n_head_kv*cfg.head_dim
	q_dim := cfg.n_head*cfg.head_dim

	q := make([]f32, total_tokens*q_dim)
	defer delete(q)
	k := make([]f32, total_tokens*kv_dim)
	defer delete(k)
	v := make([]f32, total_tokens*kv_dim)
	defer delete(v)
	fill_random(q, 269)
	fill_random(k, 271)
	fill_random(v, 277)

	step_cache: KV_Cache
	err := kv_cache_init(&step_cache, total_tokens, cfg.n_head_kv, cfg.head_dim, .F32)
	testing.expect_value(t, err, nil)
	defer kv_cache_destroy(&step_cache)
	step_out := make([]f32, total_tokens*q_dim)
	defer delete(step_out)
	for token in 0..<total_tokens {
		gqa_attention_step(
			step_out[token*q_dim:(token+1)*q_dim],
			q[token*q_dim:(token+1)*q_dim],
			k[token*kv_dim:(token+1)*kv_dim],
			v[token*kv_dim:(token+1)*kv_dim],
			&step_cache,
			token,
			cfg,
		)
	}

	prefill_cache: KV_Cache
	err = kv_cache_init(&prefill_cache, total_tokens, cfg.n_head_kv, cfg.head_dim, .F32)
	testing.expect_value(t, err, nil)
	defer kv_cache_destroy(&prefill_cache)
	prefill_out := make([]f32, total_tokens*q_dim)
	defer delete(prefill_out)
	for token in 0..<prefix_tokens {
		gqa_attention_step(
			prefill_out[token*q_dim:(token+1)*q_dim],
			q[token*q_dim:(token+1)*q_dim],
			k[token*kv_dim:(token+1)*kv_dim],
			v[token*kv_dim:(token+1)*kv_dim],
			&prefill_cache,
			token,
			cfg,
		)
	}
	gqa_attention_prefill(
		prefill_out[prefix_tokens*q_dim:],
		q[prefix_tokens*q_dim:],
		k[prefix_tokens*kv_dim:],
		v[prefix_tokens*kv_dim:],
		&prefill_cache,
		prefix_tokens,
		chunk_tokens,
		cfg,
	)
	expect_exact(t, prefill_out, step_out, "attention prefill continuation")
}

@(test)
gqa_attention_swa_boundary_includes_distance_255 :: proc(t: ^testing.T) {
	n_tokens :: 600
	head_dim :: 4
	cfg_256 := attention_config(n_head = 1, n_head_kv = 1, head_dim = head_dim, swa_window = 256)
	cfg_255 := attention_config(n_head = 1, n_head_kv = 1, head_dim = head_dim, swa_window = 255)
	q_dim := cfg_256.n_head*head_dim
	kv_dim := cfg_256.n_head_kv*head_dim

	q := make([]f32, n_tokens*q_dim)
	defer delete(q)
	k := make([]f32, n_tokens*kv_dim)
	defer delete(k)
	v := make([]f32, n_tokens*kv_dim)
	defer delete(v)
	fill_random(q, 137)
	fill_random(k, 139)
	fill_random(v, 149)

	want_256 := make([]f32, n_tokens*q_dim)
	defer delete(want_256)
	attention_ref(want_256, q, k, v, n_tokens, cfg_256)
	want_255 := make([]f32, n_tokens*q_dim)
	defer delete(want_255)
	attention_ref(want_255, q, k, v, n_tokens, cfg_255)

	// The two windows must produce measurably different outputs, otherwise the
	// boundary assertion below would be vacuous.
	max_diff := f32(0)
	for i in 0..<n_tokens*q_dim {
		max_diff = max(max_diff, math.abs(want_256[i]-want_255[i]))
	}
	testing.expectf(t, max_diff > 1e-4, "window 255 and 256 outputs are identical")

	cache: KV_Cache
	err := kv_cache_init(&cache, n_tokens, 1, head_dim, .F32)
	testing.expect_value(t, err, nil)
	defer kv_cache_destroy(&cache)
	got_256 := make([]f32, n_tokens*q_dim)
	defer delete(got_256)
	gqa_attention_prefill(got_256, q, k, v, &cache, 0, n_tokens, cfg_256)
	expect_close(t, got_256, want_256, 1e-5, "attention window 256")

	kv_cache_clear(&cache)
	got_255 := make([]f32, n_tokens*q_dim)
	defer delete(got_255)
	gqa_attention_prefill(got_255, q, k, v, &cache, 0, n_tokens, cfg_255)
	expect_close(t, got_255, want_255, 1e-5, "attention window 255")
}

@(test)
gqa_attention_f16_cache_tracks_f32 :: proc(t: ^testing.T) {
	n_tokens :: 8
	cfg := attention_config(n_head = 2, n_head_kv = 1, head_dim = 16)
	kv_dim := cfg.n_head_kv*cfg.head_dim
	q_dim := cfg.n_head*cfg.head_dim

	q := make([]f32, n_tokens*q_dim)
	defer delete(q)
	k := make([]f32, n_tokens*kv_dim)
	defer delete(k)
	v := make([]f32, n_tokens*kv_dim)
	defer delete(v)
	fill_random(q, 151)
	fill_random(k, 157)
	fill_random(v, 163)

	want := make([]f32, n_tokens*q_dim)
	defer delete(want)
	attention_ref(want, q, k, v, n_tokens, cfg)

	cache: KV_Cache
	err := kv_cache_init(&cache, n_tokens, cfg.n_head_kv, cfg.head_dim, .F16)
	testing.expect_value(t, err, nil)
	defer kv_cache_destroy(&cache)
	got := make([]f32, n_tokens*q_dim)
	defer delete(got)
	gqa_attention_prefill(got, q, k, v, &cache, 0, n_tokens, cfg)
	expect_close(t, got, want, 1e-2, "attention F16 cache")
}

@(test)
gqa_attention_threaded_prefill_matches_inline :: proc(t: ^testing.T) {
	n_tokens :: 23
	cfg := attention_config(n_head = 6, n_head_kv = 2, head_dim = 16, swa_window = 11)
	kv_dim := cfg.n_head_kv*cfg.head_dim
	q_dim := cfg.n_head*cfg.head_dim

	q := make([]f32, n_tokens*q_dim)
	defer delete(q)
	k := make([]f32, n_tokens*kv_dim)
	defer delete(k)
	v := make([]f32, n_tokens*kv_dim)
	defer delete(v)
	fill_random(q, 167)
	fill_random(k, 173)
	fill_random(v, 179)

	inline_cache: KV_Cache
	err := kv_cache_init(&inline_cache, n_tokens, cfg.n_head_kv, cfg.head_dim, .F32)
	testing.expect_value(t, err, nil)
	defer kv_cache_destroy(&inline_cache)
	inline_out := make([]f32, n_tokens*q_dim)
	defer delete(inline_out)
	gqa_attention_prefill(inline_out, q, k, v, &inline_cache, 0, n_tokens, cfg)

	pool: tensor.Thread_Pool
	pool_err := tensor.thread_pool_init(&pool, 8)
	testing.expect_value(t, pool_err, tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)

	threaded_cache: KV_Cache
	err = kv_cache_init(&threaded_cache, n_tokens, cfg.n_head_kv, cfg.head_dim, .F32)
	testing.expect_value(t, err, nil)
	defer kv_cache_destroy(&threaded_cache)
	threaded_out := make([]f32, n_tokens*q_dim)
	defer delete(threaded_out)
	gqa_attention_prefill(threaded_out, q, k, v, &threaded_cache, 0, n_tokens, cfg, &pool)

	expect_exact(t, threaded_out, inline_out, "threaded attention prefill")
	testing.expect(
		t,
		slice.equal(threaded_cache.k_data, inline_cache.k_data),
		"threaded attention cache",
	)
}

// Largest absolute error between two equally long vectors.
@(private)
max_abs_error :: proc(got, want: []f32) -> f32 {
	worst := f32(0)
	for i in 0..<len(want) {
		worst = max(worst, math.abs(got[i]-want[i]))
	}
	return worst
}

@(private)
expect_max_abs_error :: proc(t: ^testing.T, got, want: []f32, tol: f32, label: string) {
	err := max_abs_error(got, want)
	testing.expectf(t, err <= tol, "%s: max_abs_err %v > %v", label, err, tol)
}

// Times the prefill of an LFM3-shaped attention layer stack: every layer owns
// its own KV cache, as in the model, and the best of several passes is kept.
// Skipped in `-debug` builds, where the timings say nothing about the kernel.
@(private)
bench_attention_prefill_layers :: proc(t: ^testing.T, dtype: tensor.DType) {
	n_tokens :: 512
	n_layers :: 11
	cfg := attention_config(n_head = 32, n_head_kv = 8, head_dim = 64)
	kv_dim := cfg.n_head_kv*cfg.head_dim
	q_dim := cfg.n_head*cfg.head_dim

	q := make([]f32, n_tokens*q_dim)
	defer delete(q)
	k := make([]f32, n_tokens*kv_dim)
	defer delete(k)
	v := make([]f32, n_tokens*kv_dim)
	defer delete(v)
	out := make([]f32, n_tokens*q_dim)
	defer delete(out)
	fill_random(q, 401)
	fill_random(k, 403)
	fill_random(v, 405)

	caches := make([]KV_Cache, n_layers)
	defer delete(caches)
	for layer in 0..<n_layers {
		err := kv_cache_init(&caches[layer], n_tokens, cfg.n_head_kv, cfg.head_dim, dtype)
		testing.expect_value(t, err, nil)
	}
	defer for &cache in caches {
		kv_cache_destroy(&cache)
	}

	pool: tensor.Thread_Pool
	testing.expect_value(t, tensor.thread_pool_init(&pool, 8), tensor.Pool_Error.None)
	defer tensor.thread_pool_destroy(&pool)

	// One untimed pass warms the pool and faults in the caches.
	for layer in 0..<n_layers {
		gqa_attention_prefill(out, q, k, v, &caches[layer], 0, n_tokens, cfg, &pool)
	}

	best := time.Duration(max(time.Duration))
	for _ in 0..<5 {
		start := time.tick_now()
		for layer in 0..<n_layers {
			gqa_attention_prefill(out, q, k, v, &caches[layer], 0, n_tokens, cfg, &pool)
		}
		best = min(best, time.tick_since(start))
	}
	fmt.printfln(
		"gqa_attention_prefill %v: %d layers T=%d n_head=%d n_head_kv=%d head_dim=%d: %.2f ms",
		dtype,
		n_layers,
		n_tokens,
		cfg.n_head,
		cfg.n_head_kv,
		cfg.head_dim,
		time.duration_seconds(best)*1e3,
	)
}

@(test)
gqa_attention_prefill_lfm3_layers_throughput :: proc(t: ^testing.T) {
	if ODIN_DEBUG {
		return
	}
	bench_attention_prefill_layers(t, .F32)
	bench_attention_prefill_layers(t, .F16)
}

// Prefill over a whole group must match the naive oracle in absolute terms, and
// must reproduce the decode-step bits exactly on both cache dtypes. The shapes
// cover uneven KV groups, a group wider than one chunk, a head_dim that is not
// a multiple of the vector width, sliding windows and the LFM3 layout.
@(private)
expect_grouped_attention_matches :: proc(
	t: ^testing.T,
	cfg: Attention_Config,
	n_tokens: int,
	seed: u32,
) {
	kv_dim := cfg.n_head_kv*cfg.head_dim
	q_dim := cfg.n_head*cfg.head_dim

	q := make([]f32, n_tokens*q_dim)
	defer delete(q)
	k := make([]f32, n_tokens*kv_dim)
	defer delete(k)
	v := make([]f32, n_tokens*kv_dim)
	defer delete(v)
	fill_random(q, seed)
	fill_random(k, seed+1)
	fill_random(v, seed+2)

	want := make([]f32, n_tokens*q_dim)
	defer delete(want)
	attention_ref(want, q, k, v, n_tokens, cfg)

	for dtype in ([2]tensor.DType{.F32, .F16}) {
		prefill_cache: KV_Cache
		err := kv_cache_init(&prefill_cache, n_tokens, cfg.n_head_kv, cfg.head_dim, dtype)
		testing.expect_value(t, err, nil)
		defer kv_cache_destroy(&prefill_cache)
		prefill_out := make([]f32, n_tokens*q_dim)
		defer delete(prefill_out)
		gqa_attention_prefill(prefill_out, q, k, v, &prefill_cache, 0, n_tokens, cfg)

		step_cache: KV_Cache
		err = kv_cache_init(&step_cache, n_tokens, cfg.n_head_kv, cfg.head_dim, dtype)
		testing.expect_value(t, err, nil)
		defer kv_cache_destroy(&step_cache)
		step_out := make([]f32, n_tokens*q_dim)
		defer delete(step_out)
		for token in 0..<n_tokens {
			gqa_attention_step(
				step_out[token*q_dim:(token+1)*q_dim],
				q[token*q_dim:(token+1)*q_dim],
				k[token*kv_dim:(token+1)*kv_dim],
				v[token*kv_dim:(token+1)*kv_dim],
				&step_cache,
				token,
				cfg,
			)
		}
		expect_exact(t, prefill_out, step_out, "grouped prefill vs steps")

		if dtype == .F32 {
			expect_max_abs_error(t, prefill_out, want, 1e-5, "grouped prefill F32 vs reference")
		} else {
			expect_close(t, prefill_out, want, 1e-2, "grouped prefill F16 vs reference")
		}
	}
}

@(test)
gqa_attention_grouped_prefill_matches_reference_and_steps :: proc(t: ^testing.T) {
	expect_grouped_attention_matches(
		t,
		attention_config(n_head = 32, n_head_kv = 8, head_dim = 64),
		40,
		601,
	)
	expect_grouped_attention_matches(
		t,
		attention_config(n_head = 5, n_head_kv = 2, head_dim = 12, swa_window = 7),
		23,
		611,
	)
	expect_grouped_attention_matches(
		t,
		attention_config(n_head = 10, n_head_kv = 1, head_dim = 20),
		19,
		621,
	)
	expect_grouped_attention_matches(
		t,
		attention_config(n_head = 16, n_head_kv = 4, head_dim = 128, swa_window = 256),
		33,
		631,
	)
}
