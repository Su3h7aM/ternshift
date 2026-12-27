package cpu

import "core:math"
import "core:testing"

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

// Largest absolute error between two equally long vectors.
@(private)
max_abs_error :: proc(got, want: []f32) -> f32 {
	worst := f32(0)
	for i in 0..<len(want) {
		worst = max(worst, math.abs(got[i]-want[i]))
	}
	return worst
}
