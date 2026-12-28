package mmproj

import "core:fmt"
import "core:math"
import "core:time"
import "core:mem"
import cpu "../cpu"
import tracy "../tracy"

// lfm3vl_sizes plans the `lfm3vl` preprocessing of a `w x h` image. When
// `input_max_pixels > 0` and the image is larger, it is first downscaled by
// `sqrt(input_max_pixels/(w*h))` (each side truncated, at least 1) to
// (`cap_w`, `cap_h`); then Qwen3-VL `smart_resize` with `factor` gives the
// encoder input (`out_w`, `out_h`). `capped` reports the first step.
lfm3vl_sizes :: proc(
	w, h, factor, min_pixels, max_pixels, input_max_pixels: int,
) -> (cap_w, cap_h, out_w, out_h: int, capped: bool, ok: bool) {
	if w <= 0 || h <= 0 || !pixels_fit(w, h, MAX_IMAGE_PIXELS) {
		return
	}
	cap_w, cap_h = w, h
	if input_max_pixels > 0 && !pixels_fit(w, h, input_max_pixels) {
		scale := math.sqrt(f64(input_max_pixels)/(f64(w)*f64(h)))
		cap_w = max(1, int(f64(w)*scale))
		cap_h = max(1, int(f64(h)*scale))
		capped = true
	}
	out_w, out_h, ok = smart_resize_dims(cap_w, cap_h, factor, min_pixels, max_pixels)
	return
}

// lfm3vl_rope_angles fills `cos_out`/`sin_out` (`gh*gw * head_dim/2` each)
// for patches in raster order, as ggml's vision RoPE with sections
// `[head_dim/4, head_dim/4]`: pair `d < head_dim/4` rotates by
// `y * theta^(-2d/(head_dim/2))` and the others by `x` with `d - head_dim/4`.
// Pairs are NeoX style `(d, d + head_dim/2)`.
@(private)
lfm3vl_rope_angles :: proc(cos_out, sin_out: []f32, gh, gw, head_dim: int, theta: f32) {
	half := head_dim/2
	quarter := head_dim/4
	assert(len(cos_out) >= gh*gw*half && len(sin_out) >= gh*gw*half)
	for t in 0..<gh*gw {
		y, x := t/gw, t%gw
		for d in 0..<half {
			k := d < quarter ? d : d - quarter
			pos := d < quarter ? y : x
			angle := f64(pos)*math.pow(f64(theta), -f64(2*k)/f64(half))
			cos_out[t*half + d] = f32(math.cos(angle))
			sin_out[t*half + d] = f32(math.sin(angle))
		}
	}
}

// lfm3vl_depthwise_conv3 runs a 3x3 depthwise cross-correlation with zero
// padding 1 over the `gh x gw` raster grid of `n`-channel rows. `kernel` is
// `[n][3][3]` (`kernel[(c*3 + ky)*3 + kx]`), the GGUF `[3, 3, 1, n]` layout.
@(private)
lfm3vl_depthwise_conv3 :: proc(dst, src, kernel: []f32, gh, gw, n: int) {
	cpu.depthwise_conv3x3(dst, src, kernel, gh, gw, n)
}

// lfm3vl_prepare_patches plans the resize, resizes the picture and writes the
// raster-order normalized patch matrix (`3*patch*patch` values per patch). It
// is shared by the CPU and Vulkan encoders.
lfm3vl_prepare_patches :: proc(
	p: ^Projector,
	img: Image_RGB,
	allocator := context.allocator,
) -> (patches: []f32, gh, gw: int, err: Error) {
	cfg := p.vision
	patch, merge := cfg.patch_size, cfg.spatial_merge_size
	if !rgb_buffer_fits(img.width, img.height, img.pixels) {
		return nil, 0, 0, .Bad_Image
	}
	cap_w, cap_h, out_w, out_h, capped, size_ok := lfm3vl_sizes(
		img.width, img.height, patch*merge, cfg.min_pixels, cfg.max_pixels, cfg.input_max_pixels,
	)
	if !size_ok {
		return nil, 0, 0, .Bad_Image
	}
	work := context.allocator
	src := img
	capped_img: Image_RGB
	defer image_destroy(&capped_img)
	if capped {
		capped_img = resize_bicubic_rgb(img, cap_w, cap_h, work) or_return
		src = capped_img
	}
	resized := resize_bicubic_rgb(src, out_w, out_h, work) or_return
	defer image_destroy(&resized)
	gh, gw = out_h/patch, out_w/patch
	cols := 3*patch*patch
	buf, alloc_err := make([]f32, gh*gw*cols, allocator)
	if alloc_err != nil {
		return nil, 0, 0, .Out_Of_Memory
	}
	inkling2v_patchify(buf, resized, out_w, out_h, patch, cfg.image_mean, cfg.image_std)
	return buf, gh, gw, .None
}

@(private)
encode_lfm3vl :: proc(
	p: ^Projector,
	img: Image_RGB,
	allocator: mem.Allocator,
) -> (result: Encoded_Image, err: Error) {
	tracy.zone("encoder.lfm3vl")
	cfg := p.vision
	w := &p.lfm3vl
	work := context.allocator
	patch, merge, n := cfg.patch_size, cfg.spatial_merge_size, cfg.n_embd
	prof := encoder_profile_begin()
	patches, gh, gw, prep_err := lfm3vl_prepare_patches(p, img, work)
	if prep_err != .None {
		return {}, prep_err
	}
	defer delete(patches, work)
	encoder_profile_mark(&prof, "prepare")
	n_tok := gh*gw
	n_head, n_head_kv := cfg.n_head, cfg.n_head_kv
	group := n_head/n_head_kv
	hd := n/n_head
	half := hd/2
	n_kv := n_head_kv*hd
	patch_cols := 3*patch*patch
	merged_cols := n*merge*merge
	mgh, mgw := gh/merge, gw/merge
	n_merged := mgh*mgw
	hidden := w.mm0.rows
	proj := w.mm2.rows

	enc := Encoder{pool = p.pool}
	max_cols := max(patch_cols, n, cfg.n_ff, merged_cols, hidden)
	if cpu.scratch_init(&enc.scratch, max_cols, LINEAR_CHUNK, work) != nil {
		return {}, .Out_Of_Memory
	}
	defer cpu.scratch_destroy(&enc.scratch)

	threads := 1
	if p.pool != nil {
		threads = max(1, p.pool.num_threads)
	}

	buffers: [dynamic][]f32
	buffers.allocator = work
	defer {
		for b in buffers {
			delete(b, work)
		}
		delete(buffers)
	}
	take :: proc(list: ^[dynamic][]f32, count: int, allocator: mem.Allocator) -> (buf: []f32, err: Error) {
		buf = alloc_f32(count, allocator) or_return
		if _, append_err := append(list, buf); append_err != nil {
			delete(buf, allocator)
			return nil, .Out_Of_Memory
		}
		return buf, .None
	}

	// Patches in raster order; a still image fills both temporal slices.
	x := take(&buffers, n_tok*n, work) or_return
	h := take(&buffers, n_tok*n, work) or_return
	{
		linear(&enc, x, w.patch_w0, patches, n_tok, nil) or_return
		if w.has_patch_w1 {
			linear(&enc, h, w.patch_w1, patches, n_tok, nil) or_return
			for i in 0..<len(x) {
				x[i] += h[i]
			}
		}
	}
	for t in 0..<n_tok {
		cpu.rms_norm(x[t*n:][:n], x[t*n:][:n], w.embd_norm_w, cfg.eps)
	}

	encoder_profile_mark(&prof, "patch")
	cos_t := take(&buffers, n_tok*half, work) or_return
	sin_t := take(&buffers, n_tok*half, work) or_return
	lfm3vl_rope_angles(cos_t, sin_t, gh, gw, hd, LFM3VL_ROPE_THETA)

	wide := take(&buffers, n_tok*max(3*n, cfg.n_ff), work) or_return
	gate := take(&buffers, n_tok*cfg.n_ff, work) or_return
	tmp := take(&buffers, n_tok*n, work) or_return
	q := take(&buffers, n_tok*n, work) or_return
	k := take(&buffers, n_tok*n, work) or_return
	v := take(&buffers, n_tok*n, work) or_return
	scores := take(&buffers, threads*ATTENTION_QUERY_BLOCK*n_tok, work) or_return
	k_t := take(&buffers, n_tok*n, work) or_return

	mix_block_ms, mix_ffn_ms, qkv_ms, qk_norm_ms, attn_ms, conv_ms, conv_lin_ms: f64
	for &b, layer in w.blocks {
		tracy.zone("encoder.lfm3vl_layer", u64(layer))
		block_start := time.tick_now()
		t0 := block_start
		for t in 0..<n_tok {
			cpu.rms_norm(h[t*n:][:n], x[t*n:][:n], b.ln1_w, cfg.eps)
		}
		if b.is_conv {
			// in_proj splits into (first, middle, third): first*third goes
			// through the depthwise conv, then gates middle.
			linear(&enc, wide, b.conv_in, h, n_tok, nil) or_return
			if prof.enabled {
				now := time.tick_now()
				conv_lin_ms += time.duration_seconds(time.tick_diff(t0, now))*1000
				t0 = now
			}
			for t in 0..<n_tok {
				row := wide[t*3*n:]
				for c in 0..<n {
					tmp[t*n + c] = row[c]*row[2*n + c]
				}
			}
			conv := tmp
			if b.conv_spatial != nil {
				lfm3vl_depthwise_conv3(q, tmp, b.conv_spatial, gh, gw, n)
				conv = q
			}
			for t in 0..<n_tok {
				row := wide[t*3*n:]
				for c in 0..<n {
					h[t*n + c] = row[n + c]*conv[t*n + c]
				}
			}
			if prof.enabled {
				now := time.tick_now()
				conv_ms += time.duration_seconds(time.tick_diff(t0, now))*1000
				t0 = now
			}
			linear(&enc, tmp, b.conv_out, h, n_tok, nil) or_return
			if prof.enabled {
				conv_lin_ms += time.duration_seconds(time.tick_diff(t0, time.tick_now()))*1000
			}
		} else {
			linear(&enc, tmp, b.attn_q, h, n_tok, nil) or_return
			if prof.enabled {
				now := time.tick_now()
				qkv_ms += time.duration_seconds(time.tick_diff(t0, now))*1000
				t0 = now
			}
			for t in 0..<n_tok {
				for head in 0..<n_head {
					out := q[(head*n_tok + t)*hd:][:hd]
					copy(out, tmp[t*n + head*hd:][:hd])
					if b.q_norm != nil {
						cpu.rms_norm(out, out, b.q_norm, cfg.eps)
					}
					rope_neox_apply(out, cos_t[t*half:][:half], sin_t[t*half:][:half])
				}
			}
			// K and V are expanded to every query head of their group.
			linear(&enc, wide, b.attn_k, h, n_tok, nil) or_return
			if prof.enabled {
				now := time.tick_now()
				qk_norm_ms += time.duration_seconds(time.tick_diff(t0, now))*1000
				t0 = now
			}
			for t in 0..<n_tok {
				for kvh in 0..<n_head_kv {
					head0 := kvh*group
					out := k[(head0*n_tok + t)*hd:][:hd]
					copy(out, wide[t*n_kv + kvh*hd:][:hd])
					if b.k_norm != nil {
						cpu.rms_norm(out, out, b.k_norm, cfg.eps)
					}
					rope_neox_apply(out, cos_t[t*half:][:half], sin_t[t*half:][:half])
					for g in 1..<group {
						copy(k[((head0 + g)*n_tok + t)*hd:][:hd], out)
					}
				}
			}
			linear(&enc, wide, b.attn_v, h, n_tok, nil) or_return
			if prof.enabled {
				now := time.tick_now()
				qk_norm_ms += time.duration_seconds(time.tick_diff(t0, now))*1000
				t0 = now
			}
			for t in 0..<n_tok {
				for head in 0..<n_head {
					copy(v[(head*n_tok + t)*hd:][:hd], wide[t*n_kv + (head/group)*hd:][:hd])
				}
			}
			if prof.enabled {
				now := time.tick_now()
				qk_norm_ms += time.duration_seconds(time.tick_diff(t0, now))*1000
				t0 = now
			}
			transpose_keys_heads(k_t, k, n_tok, n_head, hd)
			attention_full(h, q, k, v, k_t, scores, n_tok, n_head, hd, p.pool)
			if prof.enabled {
				now := time.tick_now()
				attn_ms += time.duration_seconds(time.tick_diff(t0, now))*1000
				t0 = now
			}
			linear(&enc, tmp, b.attn_out, h, n_tok, nil) or_return
			if prof.enabled {
				now := time.tick_now()
				qkv_ms += time.duration_seconds(time.tick_diff(t0, now))*1000
				t0 = now
			}
		}
		for i in 0..<len(x) {
			x[i] += tmp[i]
		}
		if prof.enabled {
			now := time.tick_now()
			mix_block_ms += time.duration_seconds(time.tick_diff(block_start, now))*1000
			block_start = now
		}

		for t in 0..<n_tok {
			cpu.rms_norm(h[t*n:][:n], x[t*n:][:n], b.ln2_w, cfg.eps)
		}
		ffn := wide[:n_tok*cfg.n_ff]
		linear(&enc, gate, b.ffn_gate, h, n_tok, nil) or_return
		linear(&enc, ffn, b.ffn_up, h, n_tok, nil) or_return
		cpu.swiglu_simd(ffn, gate, ffn)
		linear(&enc, tmp, b.ffn_down, ffn, n_tok, nil) or_return
		for i in 0..<len(x) {
			x[i] += tmp[i]
		}
		if prof.enabled {
			mix_ffn_ms += time.duration_seconds(time.tick_diff(block_start, time.tick_now()))*1000
		}
	}
	if prof.enabled {
		fmt.eprintfln("encoder %-12s %.1f ms", "blocks_mix", mix_block_ms)
		fmt.eprintfln("encoder %-12s %.1f ms", "blocks_ffn", mix_ffn_ms)
		fmt.eprintfln("encoder %-12s %.1f ms", "qkv_proj", qkv_ms)
		fmt.eprintfln("encoder %-12s %.1f ms", "qk_norm", qk_norm_ms)
		fmt.eprintfln("encoder %-12s %.1f ms", "attention", attn_ms)
		fmt.eprintfln("encoder %-12s %.1f ms", "conv_mix", conv_ms)
		fmt.eprintfln("encoder %-12s %.1f ms", "conv_lin", conv_lin_ms)
	}

	encoder_profile_mark(&prof, "blocks")
	// No post norm: projector LayerNorm, 2x2 merge, MLP.
	for t in 0..<n_tok {
		layer_norm(x[t*n:][:n], x[t*n:][:n], w.mm_norm_w, w.mm_norm_b, LFM3VL_PROJ_NORM_EPS)
	}
	merged := take(&buffers, n_merged*merged_cols, work) or_return
	inkling2v_merge(merged, x, gh, gw, merge, n)
	encoder_profile_mark(&prof, "ln_merge")
	mid := take(&buffers, n_merged*hidden, work) or_return
	linear(&enc, mid, w.mm0, merged, n_merged, w.mm0_b) or_return
	cpu.gelu_erf_simd_inplace(mid)
	encoder_profile_mark(&prof, "mm0_gelu")
	embeddings := alloc_f32(n_merged*proj, allocator) or_return
	if lerr := linear(&enc, embeddings, w.mm2, mid, n_merged, w.mm2_b); lerr != .None {
		delete(embeddings, allocator)
		return {}, lerr
	}
	encoder_profile_mark(&prof, "mm2")
	return Encoded_Image{
		embeddings = embeddings,
		n_tokens = n_merged,
		n_embd = proj,
		grid_h = mgh,
		grid_w = mgw,
		n_pos = n_merged,
		allocator = allocator,
	}, .None
}
