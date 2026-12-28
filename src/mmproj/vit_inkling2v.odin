package mmproj

import "core:math"
import "core:mem"
import cpu "../cpu"
import tracy "../tracy"

// inkling2v_sizes plans the `inkling2v` preprocessing of a `w x h` image with
// `align = patch*merge`. The image keeps its size unless padding it to
// multiples of `align` exceeds `max_pixels`; then it is resized to
// (`resize_w`, `resize_h`) with llama.cpp's `calc_size_preserved_ratio`:
// round each side to `align`, shrink by `beta = sqrt(h*w/max_pixels)` with
// floor rounding if still too large, then cut the long edge of a very thin
// image. (`pad_w`, `pad_h`) is the size after padding right and bottom.
inkling2v_sizes :: proc(
	w, h, align, max_pixels: int,
) -> (resize_w, resize_h, pad_w, pad_h: int, resize: bool, ok: bool) {
	if w <= 0 || h <= 0 || align <= 0 || max_pixels <= 0 ||
	   w > max(int)/2 - align || h > max(int)/2 - align {
		return
	}
	align_up :: proc(v, a: int) -> int {
		return (v + a - 1)/a*a
	}
	aw, ah := align_up(w, align), align_up(h, align)
	if pixels_fit(aw, ah, max_pixels) {
		if !pixels_fit(aw, ah, MAX_IMAGE_PIXELS) {
			return
		}
		return w, h, aw, ah, false, true
	}
	fa := f32(align)
	round_by :: proc(x, fa: f32, align: int) -> int {
		return max(align, int(math.round(x/fa))*align)
	}
	floor_by :: proc(x, fa: f32, align: int) -> int {
		return max(align, int(math.floor(x/fa))*align)
	}
	rw := round_by(f32(w), fa, align)
	rh := round_by(f32(h), fa, align)
	if !pixels_fit(rw, rh, max_pixels) {
		beta := math.sqrt(f32(h)*f32(w)/f32(max_pixels))
		rh = floor_by(f32(h)/beta, fa, align)
		rw = floor_by(f32(w)/beta, fa, align)
	}
	if !pixels_fit(rw, rh, max_pixels) {
		// A thin image whose short edge was raised to `align`: cut the long edge.
		if rw > rh {
			rw = max(align, max_pixels/rh/align*align)
		} else {
			rh = max(align, max_pixels/rw/align*align)
		}
	}
	if !pixels_fit(rw, rh, max(max_pixels, align*align)) || !pixels_fit(rw, rh, MAX_IMAGE_PIXELS) {
		return
	}
	return rw, rh, rw, rh, true, true
}

// inkling2v_pad_value is the normalized value of the padding: llama.cpp pads
// with a raw `-1` in 0..255 space before normalizing.
inkling2v_pad_value :: proc(mean, std: f32) -> f32 {
	return (-1.0 - mean*255)/(std*255)
}

// inkling2v_patchify writes one `3*patch*patch` row per patch of the
// `pad_w x pad_h` padded image, patches row-major. The image sits at the top
// left; pixels outside it take the pad value. Pixels are normalized as
// `(x - mean*255)/(std*255)` and each row is in CHW order
// `(c*patch + ky)*patch + kx`, matching the GGUF `[kw, kh, cin, cout]` kernel.
@(private)
inkling2v_patchify :: proc(
	dst: []f32,
	img: Image_RGB,
	pad_w, pad_h, patch: int,
	mean, std: [3]f32,
) {
	gw, gh := pad_w/patch, pad_h/patch
	cols := 3*patch*patch
	assert(len(dst) >= gw*gh*cols && img.width <= pad_w && img.height <= pad_h)
	m, s: [3]f32
	for c in 0..<3 {
		m[c] = mean[c]*255
		s[c] = std[c]*255
	}
	for py in 0..<gh {
		for px in 0..<gw {
			row := dst[(py*gw + px)*cols:][:cols]
			for c in 0..<3 {
				for ky in 0..<patch {
					y := py*patch + ky
					for kx in 0..<patch {
						x := px*patch + kx
						raw := f32(-1)
						if x < img.width && y < img.height {
							raw = f32(img.pixels[(y*img.width + x)*3 + c])
						}
						row[(c*patch + ky)*patch + kx] = (raw - m[c])/s[c]
					}
				}
			}
		}
	}
}

// inkling2v_interpolate_pos_embd bilinearly resamples a `grid x grid` table of
// `n_embd` rows (`table[(gy*grid + gx)*n_embd]`) to `gh x gw` without corner
// alignment, as ggml's bilinear `interpolate`: source coordinate
// `(i + 0.5)*grid/target - 0.5`, indices clamped to the grid and the fraction
// to `[0, 1]`. The result is added to `dst`, one row per patch, row-major.
@(private)
inkling2v_interpolate_pos_embd :: proc(dst, table: []f32, grid, n_embd, gh, gw: int) {
	assert(len(table) >= grid*grid*n_embd && len(dst) >= gh*gw*n_embd)
	coord :: proc(i, target, grid: int) -> (lo, hi: int, frac: f32) {
		sf := f32(target)/f32(grid)
		pos := (f32(i) + 0.5)/sf - 0.5
		lo = int(math.floor(pos))
		hi = lo + 1
		lo = clamp(lo, 0, grid - 1)
		hi = clamp(hi, 0, grid - 1)
		return lo, hi, clamp(pos - f32(lo), 0, 1)
	}
	for y in 0..<gh {
		y0, y1, dy := coord(y, gh, grid)
		for x in 0..<gw {
			x0, x1, dx := coord(x, gw, grid)
			w00 := (1 - dx)*(1 - dy)
			w01 := dx*(1 - dy)
			w10 := (1 - dx)*dy
			w11 := dx*dy
			r00 := table[(y0*grid + x0)*n_embd:]
			r01 := table[(y0*grid + x1)*n_embd:]
			r10 := table[(y1*grid + x0)*n_embd:]
			r11 := table[(y1*grid + x1)*n_embd:]
			out := dst[(y*gw + x)*n_embd:]
			for d in 0..<n_embd {
				out[d] += r00[d]*w00 + r01[d]*w01 + r10[d]*w10 + r11[d]*w11
			}
		}
	}
}

// inkling2v_rope_angles fills `cos_out`/`sin_out` (`(gh*gw + 1) * head_dim/2`
// each) with the axial 2D RoPE angles of the CLS token (row 0, position
// `(0, 0)`) followed by the patches, row-major, at `(x + 1, y + 1)`. Pair `d`
// of a head covers dims `(2d, 2d + 1)`; pairs `d < head_dim/4` rotate by
// `pos_w * theta^(-2d/(head_dim/2))` and the others by `pos_h` with
// `d - head_dim/4`.
@(private)
inkling2v_rope_angles :: proc(cos_out, sin_out: []f32, gh, gw, head_dim: int, theta: f32) {
	half := head_dim/2
	quarter := head_dim/4
	n := gh*gw + 1
	assert(len(cos_out) >= n*half && len(sin_out) >= n*half)
	for t in 0..<n {
		pos_w, pos_h := 0, 0
		if t > 0 {
			pos_w = (t - 1)%gw + 1
			pos_h = (t - 1)/gw + 1
		}
		for d in 0..<half {
			k := d < quarter ? d : d - quarter
			pos := d < quarter ? pos_w : pos_h
			freq := math.pow(f64(theta), -f64(2*k)/f64(half))
			angle := f64(pos)*freq
			cos_out[t*half + d] = f32(math.cos(angle))
			sin_out[t*half + d] = f32(math.sin(angle))
		}
	}
}

// rope_adjacent_apply rotates one head vector with normal (GPT-J) pairing
// `(2d, 2d + 1)` by the angle of `cos_row[d]`/`sin_row[d]`.
@(private)
rope_adjacent_apply :: proc(v, cos_row, sin_row: []f32) {
	for d in 0..<len(v)/2 {
		a := v[2*d]
		b := v[2*d + 1]
		c, s := cos_row[d], sin_row[d]
		v[2*d] = a*c - b*s
		v[2*d + 1] = a*s + b*c
	}
}

// inkling2v_merge concatenates each `merge x merge` window of the `gh x gw`
// patch rows into one `n_embd*merge*merge` row, windows row-major and the
// window's patches row-major inside each row.
@(private)
inkling2v_merge :: proc(dst, src: []f32, gh, gw, merge, n_embd: int) {
	mgh, mgw := gh/merge, gw/merge
	cols := n_embd*merge*merge
	assert(len(dst) >= mgh*mgw*cols && len(src) >= gh*gw*n_embd)
	for i in 0..<mgh {
		for j in 0..<mgw {
			row := dst[(i*mgw + j)*cols:][:cols]
			for dy in 0..<merge {
				for dx in 0..<merge {
					patch := (i*merge + dy)*gw + j*merge + dx
					copy(row[(dy*merge + dx)*n_embd:][:n_embd], src[patch*n_embd:][:n_embd])
				}
			}
		}
	}
}

// add_scaled adds `src * scale` (per channel, `scale` may be nil) to each
// `n`-wide row of `dst`.
@(private)
add_scaled :: proc(dst, src, scale: []f32, n: int) {
	assert(len(src) >= len(dst))
	if scale == nil {
		for i in 0..<len(dst) {
			dst[i] += src[i]
		}
		return
	}
	for i in 0..<len(dst) {
		dst[i] += src[i]*scale[i%n]
	}
}

@(private)
encode_inkling2v :: proc(
	p: ^Projector,
	img: Image_RGB,
	allocator: mem.Allocator,
) -> (result: Encoded_Image, err: Error) {
	tracy.zone("encoder.inkling2v")
	cfg := p.vision
	w := &p.inkling2v
	work := context.allocator
	patch, merge, n := cfg.patch_size, cfg.spatial_merge_size, cfg.n_embd
	if !rgb_buffer_fits(img.width, img.height, img.pixels) {
		return {}, .Bad_Image
	}

	align := patch*merge
	rw, rh, pad_w, pad_h, do_resize, size_ok := inkling2v_sizes(img.width, img.height, align, cfg.max_pixels)
	if !size_ok {
		return {}, .Bad_Image
	}
	src := img
	resized: Image_RGB
	defer image_destroy(&resized)
	if do_resize {
		resized = resize_bicubic_rgb(img, rw, rh, work) or_return
		src = resized
	}

	gh, gw := pad_h/patch, pad_w/patch
	n_patch := gh*gw
	n_pos := n_patch + 1
	n_head := cfg.n_head
	hd := n/n_head
	half := hd/2
	patch_cols := 3*patch*patch
	merged_cols := n*merge*merge
	mgh, mgw := gh/merge, gw/merge
	n_merged := mgh*mgw
	hidden := w.mm1_w.rows
	proj := w.mm2_w.rows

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

	// Row 0 is the CLS token, rows 1.. the patches.
	x := take(&buffers, n_pos*n, work) or_return
	{
		patches := take(&buffers, n_patch*patch_cols, work) or_return
		inkling2v_patchify(patches, src, pad_w, pad_h, patch, cfg.image_mean, cfg.image_std)
		linear(&enc, x[n:], w.patch_embd_w, patches, n_patch, w.patch_b) or_return
	}
	{
		grid := w.pos_grid
		table := take(&buffers, grid*grid*n, work) or_return
		for row in 0..<grid*grid {
			cpu.embed_row(w.pos_embd.data, w.pos_embd.dtype, row, n, table[row*n:][:n])
		}
		inkling2v_interpolate_pos_embd(x[n:], table, grid, n, gh, gw)
	}
	for i in 0..<n {
		x[i] = w.class_embd[i] + w.class_pos_embd[i]
	}
	for t in 0..<n_pos {
		layer_norm(x[t*n:][:n], x[t*n:][:n], w.pre_ln_w, w.pre_ln_b, cfg.eps)
	}

	cos_t := take(&buffers, n_pos*half, work) or_return
	sin_t := take(&buffers, n_pos*half, work) or_return
	inkling2v_rope_angles(cos_t, sin_t, gh, gw, hd, DEFAULT_ROPE_THETA)

	h := take(&buffers, n_pos*n, work) or_return
	tmp := take(&buffers, n_pos*n, work) or_return
	q := take(&buffers, n_pos*n, work) or_return
	k := take(&buffers, n_pos*n, work) or_return
	v := take(&buffers, n_pos*n, work) or_return
	attn := take(&buffers, n_pos*n, work) or_return
	ffn := take(&buffers, n_pos*cfg.n_ff, work) or_return
	scores := take(&buffers, threads*ATTENTION_QUERY_BLOCK*n_pos, work) or_return
	k_t := take(&buffers, n_pos*n, work) or_return

	// to_heads copies token-major `src` into head-major `dst`, rotating each
	// head when `rope` is set.
	to_heads :: proc(dst, src, cos_t, sin_t: []f32, n_pos, n_head, hd: int, rope: bool) {
		n := n_head*hd
		half := hd/2
		for t in 0..<n_pos {
			for head in 0..<n_head {
				out := dst[(head*n_pos + t)*hd:][:hd]
				copy(out, src[t*n + head*hd:][:hd])
				if rope {
					rope_adjacent_apply(out, cos_t[t*half:][:half], sin_t[t*half:][:half])
				}
			}
		}
	}

	for &b, layer in w.blocks {
		tracy.zone("encoder.inkling2v_layer", u64(layer))
		{
			tracy.zone("encoder.inkling2v_attention", u64(layer))
			for t in 0..<n_pos {
				layer_norm(h[t*n:][:n], x[t*n:][:n], b.ln1_w, b.ln1_b, cfg.eps)
			}
			linear(&enc, tmp, b.attn_q, h, n_pos, b.attn_q_b) or_return
			to_heads(q, tmp, cos_t, sin_t, n_pos, n_head, hd, true)
			linear(&enc, tmp, b.attn_k, h, n_pos, b.attn_k_b) or_return
			to_heads(k, tmp, cos_t, sin_t, n_pos, n_head, hd, true)
			linear(&enc, tmp, b.attn_v, h, n_pos, b.attn_v_b) or_return
			to_heads(v, tmp, cos_t, sin_t, n_pos, n_head, hd, false)
			transpose_keys_heads(k_t, k, n_pos, n_head, hd)
			attention_full(attn, q, k, v, k_t, scores, n_pos, n_head, hd, p.pool)
			linear(&enc, h, b.attn_out, attn, n_pos, b.attn_out_b) or_return
			add_scaled(x, h, b.ls1_w, n)
		}
		{
			tracy.zone("encoder.inkling2v_mlp", u64(layer))
			for t in 0..<n_pos {
				layer_norm(h[t*n:][:n], x[t*n:][:n], b.ln2_w, b.ln2_b, cfg.eps)
			}
			linear(&enc, ffn, b.ffn_up, h, n_pos, b.ffn_up_b) or_return
			for &value in ffn {
				value = gelu_erf(value)
			}
			linear(&enc, h, b.ffn_down, ffn, n_pos, b.ffn_down_b) or_return
			add_scaled(x, h, b.ls2_w, n)
		}
	}

	// Drop the CLS token (no post norm) and merge the patch windows.
	merged := take(&buffers, n_merged*merged_cols, work) or_return
	inkling2v_merge(merged, x[n:], gh, gw, merge, n)
	mid := take(&buffers, n_merged*hidden, work) or_return
	linear(&enc, mid, w.mm1_w, merged, n_merged, w.mm1_b) or_return
	for &value in mid {
		value = gelu_erf(value)
	}
	embeddings := alloc_f32(n_merged*proj, allocator) or_return
	if lerr := linear(&enc, embeddings, w.mm2_w, mid, n_merged, w.mm2_b); lerr != .None {
		delete(embeddings, allocator)
		return {}, lerr
	}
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
