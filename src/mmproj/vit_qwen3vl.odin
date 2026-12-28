package mmproj

import "core:fmt"
import "core:math"
import "core:mem"
import "core:os"
import "core:simd"
import "core:slice"
import "core:time"
import cpu "../cpu"
import tensor "../tensor"
import tracy "../tracy"

// LINEAR_CHUNK is the number of token rows one `cpu.mat_mul` call processes.
// It bounds the activation scratch independently of the image size.
@(private)
LINEAR_CHUNK :: 2048


// Encoder_Profile is the opt-in per-stage timing hook enabled by
// TERNSHIFT_ENCODER_PROFILE. It prints stage milliseconds to stderr when set;
// when unset it costs one environment lookup per encode.
@(private)
Encoder_Profile :: struct {
	enabled: bool,
	last:    time.Tick,
}

@(private)
encoder_profile_begin :: proc() -> Encoder_Profile {
	p: Encoder_Profile
	if os.get_env("TERNSHIFT_ENCODER_PROFILE", context.temp_allocator) != "" {
		p.enabled = true
		p.last = time.tick_now()
	}
	return p
}

@(private)
encoder_profile_mark :: proc(p: ^Encoder_Profile, label: string) {
	if !p.enabled {
		return
	}
	now := time.tick_now()
	ms := time.duration_seconds(time.tick_diff(p.last, now))*1000
	p.last = now
	fmt.eprintfln("encoder %-12s %.1f ms", label, ms)
}

// encoded_image_destroy releases the embeddings. Destroying a zero value is a
// no-op.
encoded_image_destroy :: proc(e: ^Encoded_Image) {
	if e == nil {
		return
	}
	if e.embeddings != nil {
		delete(e.embeddings, e.allocator)
	}
	e^ = {}
}

// layer_norm normalizes `src` to zero mean and unit variance (biased) and
// applies `weight` and `bias`. `dst` may alias `src`.
@(private)
layer_norm :: proc(dst, src, weight, bias: []f32, eps: f32) {
	n := len(src)
	assert(len(dst) >= n && len(weight) >= n && len(bias) >= n)
	mean := 0.0
	for v in src {
		mean += f64(v)
	}
	mean /= f64(n)
	variance := 0.0
	for v in src {
		d := f64(v) - mean
		variance += d*d
	}
	variance /= f64(n)
	inv := 1.0/math.sqrt(variance + f64(eps))
	for i in 0..<n {
		dst[i] = f32((f64(src[i]) - mean)*inv)*weight[i] + bias[i]
	}
}

// gelu_tanh is PyTorch's `gelu(approximate="tanh")`.
@(private)
gelu_tanh :: proc "contextless" (x: f32) -> f32 {
	SQRT_2_OVER_PI :: 0.7978845608028654
	return 0.5*x*(1 + math.tanh(f32(SQRT_2_OVER_PI)*(x + 0.044715*x*x*x)))
}

// gelu_erf is the exact GELU, `0.5 * x * (1 + erf(x / sqrt(2)))`.
@(private)
gelu_erf :: proc "contextless" (x: f32) -> f32 {
	return f32(0.5*f64(x)*(1 + math.erf(f64(x)/math.SQRT_TWO)))
}

// merge_order_position returns the patch-grid row and column of token `t` when
// a `gh x gw` grid is enumerated in spatial-merge window order: windows of
// `merge x merge` patches in row-major order, patches row-major inside each.
@(private)
merge_order_position :: proc(t, gw, merge: int) -> (y, x: int) {
	window := t/(merge*merge)
	inner := t%(merge*merge)
	windows_w := gw/merge
	by, bx := window/windows_w, window%windows_w
	sy, sx := inner/merge, inner%merge
	return by*merge + sy, bx*merge + sx
}

// patchify writes one `3*patch*patch` row per patch, in merge order, from a
// `w x h` RGB image normalized as `(x/255 - mean)/std`. Each row is in CHW
// order `(c*patch + py)*patch + px`, matching the GGUF `[kw, kh, cin, cout]`
// convolution kernel.
@(private)
patchify :: proc(
	dst: []f32,
	img: Image_RGB,
	patch, merge: int,
	mean, std: [3]f32,
) {
	gw := img.width/patch
	gh := img.height/patch
	cols := 3*patch*patch
	assert(len(dst) >= gh*gw*cols)
	for t in 0..<gh*gw {
		y, x := merge_order_position(t, gw, merge)
		row := dst[t*cols:][:cols]
		for c in 0..<3 {
			for py in 0..<patch {
				src := img.pixels[((y*patch + py)*img.width + x*patch)*3:]
				for px in 0..<patch {
					value := f32(src[px*3 + c])/255.0
					row[(c*patch + py)*patch + px] = (value - mean[c])/std[c]
				}
			}
		}
	}
}

// interpolate_pos_embd bilinearly resamples a `grid x grid` table of `n_embd`
// rows (row-major, `table[(gy*grid + gx)*n_embd]`) to `gh x gw` with corner
// alignment (`linspace(0, grid-1, target)`), and adds the result to `dst`, one
// row per token in merge order.
@(private)
interpolate_pos_embd :: proc(dst, table: []f32, grid, n_embd, gh, gw, merge: int) {
	assert(len(table) >= grid*grid*n_embd && len(dst) >= gh*gw*n_embd)
	coord :: proc(i, target, grid: int) -> (lo, hi: int, frac: f32) {
		pos := 0.0
		if target > 1 {
			pos = f64(i)*f64(grid - 1)/f64(target - 1)
		}
		lo = int(pos)
		hi = min(lo + 1, grid - 1)
		return lo, hi, f32(pos - f64(lo))
	}
	for t in 0..<gh*gw {
		y, x := merge_order_position(t, gw, merge)
		y0, y1, dy := coord(y, gh, grid)
		x0, x1, dx := coord(x, gw, grid)
		w00 := (1 - dy)*(1 - dx)
		w01 := (1 - dy)*dx
		w10 := dy*(1 - dx)
		w11 := dy*dx
		r00 := table[(y0*grid + x0)*n_embd:]
		r01 := table[(y0*grid + x1)*n_embd:]
		r10 := table[(y1*grid + x0)*n_embd:]
		r11 := table[(y1*grid + x1)*n_embd:]
		out := dst[t*n_embd:]
		for d in 0..<n_embd {
			out[d] += w00*r00[d] + w01*r01[d] + w10*r10[d] + w11*r11[d]
		}
	}
}

// rope_2d_angles fills `cos_out`/`sin_out` (`n_tokens * head_dim/2` each) with
// Qwen-VL's vision rotary angles. With `half = head_dim/2` and
// `inv_freq[k] = 1/theta^(2k/half)` for `k < half/2`, dimension `d < half/2`
// rotates by `y*inv_freq[d]` and `d >= half/2` by `x*inv_freq[d - half/2]`,
// where `(y, x)` is the token's patch row and column.
@(private)
rope_2d_angles :: proc(cos_out, sin_out: []f32, gh, gw, merge, head_dim: int, theta: f32) {
	half := head_dim/2
	quarter := half/2
	n := gh*gw
	assert(len(cos_out) >= n*half && len(sin_out) >= n*half)
	for t in 0..<n {
		y, x := merge_order_position(t, gw, merge)
		for d in 0..<half {
			k := d < quarter ? d : d - quarter
			pos := d < quarter ? y : x
			inv_freq := 1.0/math.pow(f64(theta), f64(2*k)/f64(half))
			angle := f64(pos)*inv_freq
			cos_out[t*half + d] = f32(math.cos(angle))
			sin_out[t*half + d] = f32(math.sin(angle))
		}
	}
}

// rope_neox_apply rotates one head vector with NeoX pairing `(d, d + half)`:
// `q*cos + rotate_half(q)*sin`.
@(private)
rope_neox_apply :: proc(v, cos_row, sin_row: []f32) {
	half := len(v)/2
	for d in 0..<half {
		a := v[d]
		b := v[d + half]
		c, s := cos_row[d], sin_row[d]
		v[d] = a*c - b*s
		v[d + half] = b*c + a*s
	}
}

// Attention_Job holds the head-major Q, K and V (`[n_head][n_tokens][head_dim]`),
// the dim-major transposed K (`[n_head][head_dim][n_tokens]`) and one score
// block per pool thread.
@(private)
Attention_Job :: struct {
	q, k, v:  []f32,
	k_t:      []f32,
	out:      []f32,
	scores:   []f32,
	n_tokens: int,
	n_head:   int,
	head_dim: int,
	scale:    f32,
}

// ATTENTION_QUERY_BLOCK is the number of query tokens a work item attends
// together for one head. Each K/V row is read once per block instead of once
// per query, which keeps the working set in L1/L2.
@(private)
ATTENTION_QUERY_BLOCK :: 8

@(private)
attention_block_count :: proc(n_tokens: int) -> int {
	return (n_tokens + ATTENTION_QUERY_BLOCK - 1)/ATTENTION_QUERY_BLOCK
}

// transpose_keys_heads converts head-major token-major K into
// [head][head_dim][n_tokens], so attention can evaluate eight keys per FMA.
@(private)
transpose_keys_heads :: proc(dst, src: []f32, n_tokens, n_head, head_dim: int) {
	assert(len(dst) >= n_tokens*n_head*head_dim && len(src) >= n_tokens*n_head*head_dim)
	for h in 0..<n_head {
		src_head := src[h*n_tokens*head_dim:]
		dst_head := dst[h*head_dim*n_tokens:][:head_dim*n_tokens]
		for t in 0..<n_tokens {
			row := src_head[t*head_dim:][:head_dim]
			for d in 0..<head_dim {
				dst_head[d*n_tokens + t] = row[d]
			}
		}
	}
}

@(private)
attention_body :: proc(start, end, thread_idx: int, user_data: rawptr) {
	job := (^Attention_Job)(user_data)
	n, hd := job.n_tokens, job.head_dim
	blocks := attention_block_count(n)
	scores := job.scores[thread_idx*ATTENTION_QUERY_BLOCK*n:][:ATTENTION_QUERY_BLOCK*n]
	fast := hd%8 == 0
	scale_vec := simd.f32x8(job.scale)
	for item in start..<end {
		h := item/blocks
		block := item%blocks
		i0 := block*ATTENTION_QUERY_BLOCK
		qb := min(ATTENTION_QUERY_BLOCK, n - i0)
		keys := job.k[h*n*hd:]
		values := job.v[h*n*hd:]
		kt := job.k_t[h*hd*n:][:hd*n]
		if fast {
			for j := 0; j < n; j += 8 {
				if j+8 <= n {
					acc: [ATTENTION_QUERY_BLOCK]simd.f32x8
					for d in 0..<hd {
						kv := simd.from_slice(simd.f32x8, kt[d*n + j:])
						for q in 0..<qb {
							qrow := job.q[(h*n + i0 + q)*hd:]
							acc[q] += kv * simd.f32x8(qrow[d])
						}
					}
					for q in 0..<qb {
						row := scores[q*n + j:][:8]
						out := simd.to_array(acc[q]*scale_vec)
						for lane in 0..<8 {
							row[lane] = out[lane]
						}
					}
				} else {
					for q in 0..<qb {
						qrow := job.q[(h*n + i0 + q)*hd:]
						for jj in j..<n {
							scores[q*n + jj] = cpu.vec_dot(qrow, keys[jj*hd:][:hd])*job.scale
						}
					}
				}
			}
		} else {
			for q in 0..<qb {
				qrow := job.q[(h*n + i0 + q)*hd:]
				srow := scores[q*n:][:n]
				for j in 0..<n {
					srow[j] = cpu.vec_dot(qrow, keys[j*hd:][:hd])*job.scale
				}
			}
		}
		for q in 0..<qb {
			srow := scores[q*n:][:n]
			total := cpu.exp_max_inplace(srow)
			inv := 1/total
			for j in 0..<n {
				srow[j] *= inv
			}
		}
		for q in 0..<qb {
			out := job.out[(i0+q)*job.n_head*hd + h*hd:][:hd]
			for d in 0..<hd {
				out[d] = 0
			}
		}
		if fast {
			for j in 0..<n {
				value := values[j*hd:][:hd]
				for q in 0..<qb {
					out := job.out[(i0+q)*job.n_head*hd + h*hd:][:hd]
					w := scores[q*n + j]
					wv := simd.f32x8(w)
					for d := 0; d < hd; d += 8 {
						ov := simd.from_slice(simd.f32x8, out[d:])
						vv := simd.from_slice(simd.f32x8, value[d:])
						res := simd.to_array(simd.fma(vv, wv, ov))
						for lane in 0..<8 {
							out[d+lane] = res[lane]
						}
					}
				}
			}
		} else {
			for j in 0..<n {
				value := values[j*hd:][:hd]
				for q in 0..<qb {
					out := job.out[(i0+q)*job.n_head*hd + h*hd:][:hd]
					cpu.vec_axpy(out, value, scores[q*n + j])
				}
			}
		}
	}
}

// attention_full runs bidirectional multi-head attention over all tokens.
// `q`, `k` and `v` are head-major; `out` is token-major `[n_tokens][n_head*head_dim]`.
// `k_t` holds head-dim-major transposed K from transpose_keys_heads.
// `scores` must hold `ATTENTION_QUERY_BLOCK * n_tokens` floats per pool thread.
@(private)
attention_full :: proc(
	out, q, k, v, k_t, scores: []f32,
	n_tokens, n_head, head_dim: int,
	pool: ^tensor.Thread_Pool,
) {
	job := Attention_Job {
		q = q, k = k, v = v, k_t = k_t, out = out, scores = scores,
		n_tokens = n_tokens, n_head = n_head, head_dim = head_dim,
		scale = 1/math.sqrt(f32(head_dim)),
	}
	tensor.parallel_for(pool, n_head*attention_block_count(n_tokens), rawptr(&job), attention_body)
}

// Encoder is the per-call workspace of one `encode_image`.
@(private)
Encoder :: struct {
	scratch: cpu.Scratch,
	pool:    ^tensor.Thread_Pool,
}

// linear computes `dst = x @ weight^T + bias` for `n_rows` rows in chunks of
// LINEAR_CHUNK. `bias` may be nil.
@(private)
linear :: proc(enc: ^Encoder, dst: []f32, weight: cpu.Mat_Weight, x: []f32, n_rows: int, bias: []f32) -> Error {
	for r := 0; r < n_rows; r += LINEAR_CHUNK {
		count := min(LINEAR_CHUNK, n_rows - r)
		out := dst[r*weight.rows:][:count*weight.rows]
		if cpu.mat_mul(out, weight, x[r*weight.cols:], count, &enc.scratch, enc.pool) != .None {
			return .Unsupported_Dtype
		}
		if bias != nil {
			for t in 0..<count {
				row := out[t*weight.rows:][:weight.rows]
				cpu.vec_add(row, row, bias[:weight.rows])
			}
		}
	}
	return .None
}

@(private)
alloc_f32 :: proc(n: int, allocator: mem.Allocator) -> ([]f32, Error) {
	if n == 0 {
		return nil, .None
	}
	raw, err := mem.alloc_bytes_non_zeroed(n*size_of(f32), align_of(f32), allocator)
	if err != nil {
		return nil, .Out_Of_Memory
	}
	return slice.reinterpret([]f32, raw), .None
}

// encode_image runs the projector's vision encoder on `img` and returns the
// projected embeddings, one row per merged token.
//
// `qwen3vl_merger` without deepstack layers, `inkling2v` and `lfm3vl` have encoders here; other
// families report `.Unsupported_Encoder`, and files without a vision encoder
// `.No_Vision_Encoder`.
encode_image :: proc(
	p: ^Projector,
	img: Image_RGB,
	allocator := context.allocator,
) -> (result: Encoded_Image, err: Error) {
	tracy.zone("encoder.image")
	if p == nil || .Vision not_in p.modalities {
		return {}, .No_Vision_Encoder
	}
	#partial switch p.vision.projector_type {
	case .Qwen3VL_Merger:
		if p.vision.deepstack_layers == 0 && p.qwen3vl.blocks != nil {
			return encode_qwen3vl(p, img, allocator)
		}
	case .Inkling2V:
		if p.inkling2v.blocks != nil {
			return encode_inkling2v(p, img, allocator)
		}
	case .LFM3VL:
		if p.lfm3vl.blocks != nil {
			return encode_lfm3vl(p, img, allocator)
		}
	}
	return {}, .Unsupported_Encoder
}

@(private)
encode_qwen3vl :: proc(
	p: ^Projector,
	img: Image_RGB,
	allocator: mem.Allocator,
) -> (result: Encoded_Image, err: Error) {
	tracy.zone("encoder.qwen3vl")
	cfg := p.vision
	w := &p.qwen3vl
	work := context.allocator
	patch, merge, n := cfg.patch_size, cfg.spatial_merge_size, cfg.n_embd
	if !rgb_buffer_fits(img.width, img.height, img.pixels) {
		return {}, .Bad_Image
	}

	factor := patch*merge
	out_w, out_h, size_ok := smart_resize_dims(img.width, img.height, factor, cfg.min_pixels, cfg.max_pixels)
	if !size_ok {
		return {}, .Bad_Image
	}
	resized := resize_bicubic_rgb(img, out_w, out_h, work) or_return
	defer image_destroy(&resized)

	gh, gw := out_h/patch, out_w/patch
	n_tok := gh*gw
	n_head := cfg.n_head
	hd := n/n_head
	half := hd/2
	patch_cols := 3*patch*patch
	merged_cols := n*merge*merge
	n_merged := n_tok/(merge*merge)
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

	// One arena-like set of buffers, freed together.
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

	x := take(&buffers, n_tok*n, work) or_return
	{
		patches := take(&buffers, n_tok*patch_cols, work) or_return
		patchify(patches, resized, patch, merge, cfg.image_mean, cfg.image_std)
		linear(&enc, x, w.patch_w0, patches, n_tok, w.patch_b) or_return
		if w.has_patch_w1 {
			second := take(&buffers, n_tok*n, work) or_return
			linear(&enc, second, w.patch_w1, patches, n_tok, nil) or_return
			for i in 0..<len(x) {
				x[i] += second[i]
			}
		}
	}
	{
		grid := w.pos_grid
		table := take(&buffers, grid*grid*n, work) or_return
		for row in 0..<grid*grid {
			cpu.embed_row(w.pos_embd.data, w.pos_embd.dtype, row, n, table[row*n:][:n])
		}
		interpolate_pos_embd(x, table, grid, n, gh, gw, merge)
	}

	cos_t := take(&buffers, n_tok*half, work) or_return
	sin_t := take(&buffers, n_tok*half, work) or_return
	rope_2d_angles(cos_t, sin_t, gh, gw, merge, hd, DEFAULT_ROPE_THETA)

	h := take(&buffers, n_tok*n, work) or_return
	qkv := take(&buffers, n_tok*3*n, work) or_return
	q := take(&buffers, n_tok*n, work) or_return
	k := take(&buffers, n_tok*n, work) or_return
	v := take(&buffers, n_tok*n, work) or_return
	attn := take(&buffers, n_tok*n, work) or_return
	ffn := take(&buffers, n_tok*cfg.n_ff, work) or_return
	scores := take(&buffers, threads*ATTENTION_QUERY_BLOCK*n_tok, work) or_return
	k_t := take(&buffers, n_tok*n, work) or_return

	for &b, layer in w.blocks {
		tracy.zone("encoder.qwen3vl_layer", u64(layer))
		{
			tracy.zone("encoder.qwen3vl_attention", u64(layer))
			for t in 0..<n_tok {
				layer_norm(h[t*n:][:n], x[t*n:][:n], b.ln1_w, b.ln1_b, cfg.eps)
			}
			linear(&enc, qkv, b.qkv, h, n_tok, b.qkv_b) or_return
			for t in 0..<n_tok {
				row := qkv[t*3*n:]
				for head in 0..<n_head {
					dst := (head*n_tok + t)*hd
					copy(q[dst:][:hd], row[head*hd:][:hd])
					copy(k[dst:][:hd], row[n + head*hd:][:hd])
					copy(v[dst:][:hd], row[2*n + head*hd:][:hd])
					rope_neox_apply(q[dst:][:hd], cos_t[t*half:][:half], sin_t[t*half:][:half])
					rope_neox_apply(k[dst:][:hd], cos_t[t*half:][:half], sin_t[t*half:][:half])
				}
			}
			transpose_keys_heads(k_t, k, n_tok, n_head, hd)
			attention_full(attn, q, k, v, k_t, scores, n_tok, n_head, hd, p.pool)
			linear(&enc, h, b.attn_out, attn, n_tok, b.attn_out_b) or_return
			for i in 0..<len(x) {
				x[i] += h[i]
			}
		}
		{
			tracy.zone("encoder.qwen3vl_mlp", u64(layer))
			for t in 0..<n_tok {
				layer_norm(h[t*n:][:n], x[t*n:][:n], b.ln2_w, b.ln2_b, cfg.eps)
			}
			linear(&enc, ffn, b.ffn_up, h, n_tok, b.ffn_up_b) or_return
			for &value in ffn {
				value = gelu_tanh(value)
			}
			linear(&enc, h, b.ffn_down, ffn, n_tok, b.ffn_down_b) or_return
			for i in 0..<len(x) {
				x[i] += h[i]
			}
		}
	}

	for t in 0..<n_tok {
		layer_norm(x[t*n:][:n], x[t*n:][:n], w.post_ln_w, w.post_ln_b, cfg.eps)
	}
	// Tokens are already in merge order, so each run of merge*merge rows is one
	// merged token of `n*merge*merge` features.
	mid := take(&buffers, n_merged*hidden, work) or_return
	linear(&enc, mid, w.mm0, x, n_merged, w.mm0_b) or_return
	for &value in mid {
		value = gelu_erf(value)
	}
	embeddings := alloc_f32(n_merged*proj, allocator) or_return
	if lerr := linear(&enc, embeddings, w.mm2, mid, n_merged, w.mm2_b); lerr != .None {
		delete(embeddings, allocator)
		return {}, lerr
	}
	grid_h, grid_w := gh/merge, gw/merge
	return Encoded_Image{
		embeddings = embeddings,
		n_tokens = n_merged,
		n_embd = proj,
		grid_h = grid_h,
		grid_w = grid_w,
		n_pos = max(grid_h, grid_w),
		allocator = allocator,
	}, .None
}
