package mmproj

import "core:fmt"
import "core:time"
import "core:mem"
import "core:simd"
import gguf "../gguf"
import cpu "../cpu"
import tensor "../tensor"
import tracy "../tracy"

// LFM3-Audio input encoder (`lfm3a`), following llama.cpp
// `tools/mtmd/models/lfm3a.cpp` at commit 2d69dd657e5e:
//
//	log-mel [frames, 128] -> 3 stride-2 conv stages (8x in time, 128 -> 16 mel)
//	-> pre_encode.out (256*16 -> n_embd) -> causal LFM stack (ShortConv or
//	sliding-window GQA, SwiGLU FFN) -> post_ln RMSNorm -> LayerNorm -> Linear
//	-> GELU(erf) -> Linear -> rows of `projection_dim`.
//
// llama.cpp encodes clips longer than LFM3A_MAX_FRAMES in pieces and carries
// the streaming state (conv left columns, ShortConv taps, attention window,
// position) between them. A zero state equals encoding from the clip start,
// so here only the downsampler, the one stage whose memory grows with the
// piece, runs per piece with its left columns carried; the block stack sees
// every row at once, which is the same arithmetic as carrying its state.

// LFM3A_MAX_FRAMES is llama.cpp's `mtmd_graph_lfm3a::max_frames` (30 s).
LFM3A_MAX_FRAMES :: 3000
// LFM3A_ROPE_THETA is fixed by the converter (llama.cpp hardcodes it).
LFM3A_ROPE_THETA :: f32(1e6)
@(private)
LFM3A_CONV_INDICES :: [5]int{0, 2, 3, 5, 6}

// lfm3a_output_rows is the number of encoder rows for `frames` mel frames:
// three stride-2 stages, each `ceil(n/2)`.
lfm3a_output_rows :: proc(frames: int) -> int {
	if frames <= 0 {
		return 0
	}
	return (((frames + 1)/2 + 1)/2 + 1)/2
}

// encoded_audio_destroy releases the embeddings. Destroying a zero value is a
// no-op.
encoded_audio_destroy :: proc(e: ^Encoded_Audio) {
	if e == nil {
		return
	}
	if e.embeddings != nil {
		delete(e.embeddings, e.allocator)
	}
	e^ = {}
}

// load_lfm3a validates the `lfm3a` config and builds its weight views.
@(private)
load_lfm3a :: proc(p: ^Projector) -> Error {
	file := p.file
	cfg := &p.audio
	a := p.allocator
	w := &p.lfm3a
	if cfg.num_mel_bins != MEL_BINS || cfg.n_embd <= 0 || cfg.n_ff <= 0 || cfg.n_layer <= 0 ||
	   cfg.n_head <= 0 || cfg.n_head_kv <= 0 || cfg.n_head%cfg.n_head_kv != 0 ||
	   cfg.n_embd%cfg.n_head != 0 || (cfg.n_embd/cfg.n_head)%2 != 0 || cfg.window_size <= 0 ||
	   cfg.n_layer > len(file.tensors) {
		return .Bad_Metadata
	}
	n := cfg.n_embd
	head_dim := n/cfg.n_head
	kv_dim := head_dim*cfg.n_head_kv

	info, found := gguf.find_tensor(file, "a.conv1d.0.weight")
	if !found {
		return .Missing_Tensor
	}
	if info.n_dims != 4 || info.dims[0] != 3 || info.dims[1] != 3 || info.dims[2] != 1 ||
	   info.dims[3] == 0 || info.dims[3] > 4096 {
		return .Bad_Tensor_Shape
	}
	ch := int(info.dims[3])
	w.n_ch = ch
	buf: [64]u8
	for index in LFM3A_CONV_INDICES {
		count := index == 3 || index == 6 ? ch*ch : 9*ch
		w.conv_w[index] = vector_f32(file, fmt.bprintf(buf[:], "a.conv1d.%d.weight", index), count, a) or_return
		w.conv_b[index] = vector_f32(file, fmt.bprintf(buf[:], "a.conv1d.%d.bias", index), ch, a) or_return
		if index == 0 || index == 2 || index == 5 {
			opt := alloc_f32(count, a) or_return
			for co in 0 ..< ch {
				for tap in 0 ..< 9 {
					opt[tap*ch + co] = w.conv_w[index][co*9 + tap]
				}
			}
			w.conv_w_t[index] = opt
		}
	}
	w.pre_out = matrix_view(file, "a.pre_encode.out.weight", n, ch*(MEL_BINS/8)) or_return
	w.pre_out_b = vector_f32(file, "a.pre_encode.out.bias", n, a) or_return

	blocks, alloc_err := make([]LFM3A_Block, cfg.n_layer, a)
	if alloc_err != nil {
		return .Out_Of_Memory
	}
	w.blocks = blocks
	for &b, i in w.blocks {
		name :: proc(buf: []u8, layer: int, suffix: string) -> string {
			return fmt.bprintf(buf, "a.blk.%d.%s", layer, suffix)
		}
		b.ln1 = vector_f32(file, name(buf[:], i, "ln1.weight"), n, a) or_return
		b.ln2 = vector_f32(file, name(buf[:], i, "ln2.weight"), n, a) or_return
		if dw, is_conv := gguf.find_tensor(file, name(buf[:], i, "conv_dw.weight")); is_conv {
			if dw.n_dims != 2 || dw.dims[1] != u64(n) || dw.dims[0] < 1 || dw.dims[0] > 16 ||
			   (w.l_cache != 0 && int(dw.dims[0]) != w.l_cache) {
				return .Bad_Tensor_Shape
			}
			w.l_cache = int(dw.dims[0])
			b.is_conv = true
			raw := vector_f32(file, name(buf[:], i, "conv_dw.weight"), n*w.l_cache, a) or_return
			defer delete(raw, a)
			b.conv_dw = alloc_f32(n*w.l_cache, a) or_return
			cpu.shortconv_transpose_weight(b.conv_dw, raw, n, w.l_cache)
			b.conv_pw1 = matrix_view(file, name(buf[:], i, "conv_pw1.weight"), 3*n, n) or_return
			b.conv_pw2 = matrix_view(file, name(buf[:], i, "conv_pw2.weight"), n, n) or_return
		} else {
			b.attn_q = matrix_view(file, name(buf[:], i, "attn_q.weight"), n, n) or_return
			b.attn_k = matrix_view(file, name(buf[:], i, "attn_k.weight"), kv_dim, n) or_return
			b.attn_v = matrix_view(file, name(buf[:], i, "attn_v.weight"), kv_dim, n) or_return
			b.attn_out = matrix_view(file, name(buf[:], i, "attn_out.weight"), n, n) or_return
			b.q_norm = vector_f32(file, name(buf[:], i, "attn_q_norm.weight"), head_dim, a) or_return
			b.k_norm = vector_f32(file, name(buf[:], i, "attn_k_norm.weight"), head_dim, a) or_return
		}
		b.ffn_gate = matrix_view(file, name(buf[:], i, "ffn_gate.weight"), cfg.n_ff, n) or_return
		b.ffn_up = matrix_view(file, name(buf[:], i, "ffn_up.weight"), cfg.n_ff, n) or_return
		b.ffn_down = matrix_view(file, name(buf[:], i, "ffn_down.weight"), n, cfg.n_ff) or_return
	}
	w.post_ln = vector_f32(file, "a.post_ln.weight", n, a) or_return
	w.mm0_w = vector_f32(file, "mm.a.mlp.0.weight", n, a) or_return
	w.mm0_b = vector_f32(file, "mm.a.mlp.0.bias", n, a) or_return

	mm1_info, mm1_found := gguf.find_tensor(file, "mm.a.mlp.1.weight")
	mm3_info, mm3_found := gguf.find_tensor(file, "mm.a.mlp.3.weight")
	if !mm1_found || !mm3_found {
		return .Missing_Tensor
	}
	if mm1_info.n_dims != 2 || mm3_info.n_dims != 2 ||
	   mm1_info.dims[1] == 0 || mm1_info.dims[1] > u64(max(i32)) ||
	   mm3_info.dims[1] == 0 || mm3_info.dims[1] > u64(max(i32)) {
		return .Bad_Tensor_Shape
	}
	hidden := int(mm1_info.dims[1])
	proj := int(mm3_info.dims[1])
	if cfg.projection_dim != 0 && proj != cfg.projection_dim {
		return .Bad_Tensor_Shape
	}
	w.mm1 = matrix_view(file, "mm.a.mlp.1.weight", hidden, n) or_return
	w.mm1_b = vector_f32(file, "mm.a.mlp.1.bias", hidden, a) or_return
	w.mm3 = matrix_view(file, "mm.a.mlp.3.weight", proj, hidden) or_return
	w.mm3_b = vector_f32(file, "mm.a.mlp.3.bias", proj, a) or_return
	cfg.projection_dim = proj
	return .None
}

@(private)
lfm3a_weights_destroy :: proc(w: ^LFM3A_Weights, allocator: mem.Allocator) {
	for &b in w.blocks {
		delete(b.ln1, allocator)
		delete(b.ln2, allocator)
		delete(b.conv_dw, allocator)
		delete(b.q_norm, allocator)
		delete(b.k_norm, allocator)
	}
	delete(w.blocks, allocator)
	for i in 0..<len(w.conv_w) {
		delete(w.conv_w[i], allocator)
		delete(w.conv_w_t[i], allocator)
		delete(w.conv_b[i], allocator)
	}
	delete(w.pre_out_b, allocator)
	delete(w.post_ln, allocator)
	delete(w.mm0_w, allocator)
	delete(w.mm0_b, allocator)
	delete(w.mm1_b, allocator)
	delete(w.mm3_b, allocator)
	w^ = {}
}

// lfm3a_conv_down runs one stride-2 3x3 conv stage of the downsampler, as
// llama.cpp's `conv_down`: the `left` column (the last input column of the
// previous piece, zero at clip start) goes in front of `src`, one zero column
// goes after it, and the frequency axis is zero-padded by one on both sides.
//
// Layouts are time-major with channels innermost: `src[(t*freq + f)*cin + c]`
// and `dst[(t*fo + f)*cout + c]` with `fo = (freq - 1)/2 + 1` and
// `ceil(frames/2)` output columns. `w` is the GGML kernel
// `[3 (time), 3 (freq), cin_or_1, cout]`; `depthwise` uses one input channel
// per output channel (`cin == cout`). `left` (`freq*cin`) is updated to the
// last column of `src`.
@(private)
lfm3a_conv_down :: proc(
	dst, src, left, w, b: []f32,
	frames, freq, cin, cout: int,
	depthwise: bool,
) {
	fo := (freq - 1)/2 + 1
	to := (frames + 1)/2
	col := freq*cin
	assert(len(src) >= frames*col && len(left) == col && len(dst) >= to*fo*cout)
	assert(!depthwise || cin == cout)
	// column returns padded input column `j` (0 = left, frames + 1 = zero).
	column :: proc(src, left: []f32, j, frames, col: int) -> []f32 {
		if j == 0 {
			return left
		}
		if j > frames {
			return nil
		}
		return src[(j - 1)*col:][:col]
	}
	for t in 0..<to {
		for f in 0..<fo {
			out := dst[(t*fo + f)*cout:][:cout]
			copy(out, b[:cout])
			for kt in 0..<3 {
				in_col := column(src, left, 2*t + kt, frames, col)
				if in_col == nil {
					continue
				}
				for kf in 0..<3 {
					fi := 2*f + kf - 1
					if fi < 0 || fi >= freq {
						continue
					}
					px := in_col[fi*cin:][:cin]
					tap := kf*3 + kt
					if depthwise {
						for c in 0..<cout {
							out[c] += w[c*9 + tap]*px[c]
						}
					} else {
						for co in 0..<cout {
							acc: f32
							for ci in 0..<cin {
								acc += w[(co*cin + ci)*9 + tap]*px[ci]
							}
							out[co] += acc
						}
					}
				}
			}
		}
	}
	if frames > 0 {
		copy(left, src[(frames - 1)*col:][:col])
	}
}

@(private)
Conv_Down_T_Job :: struct {
	dst, src, left, w_t, b: []f32,
	frames, freq, cin, ch: int,
	fo:                    int,
	depthwise:             bool,
}

@(private)
lfm3a_conv_down_t_body :: proc(start, end, _: int, user_data: rawptr) {
	job := (^Conv_Down_T_Job)(user_data)
	dst, src, left := job.dst, job.src, job.left
	w_t, b := job.w_t, job.b
	frames, freq, cin, ch := job.frames, job.freq, job.cin, job.ch
	fo := job.fo
	col := freq*cin
	SIMD :: 8
	for t in start..<end {
		for c := 0; c < ch; c += SIMD {
			weights: [9]simd.f32x8
			#unroll for tap in 0..<9 {
				weights[tap] = simd.from_slice(simd.f32x8, w_t[tap*ch + c:])
			}
			bias := simd.from_slice(simd.f32x8, b[c:])
			for f in 0..<fo {
				acc := bias
				for kt in 0..<3 {
					j := 2*t + kt - 1
					in_col: []f32
					if j == -1 {
						in_col = left
					} else if j >= 0 && j < frames {
						in_col = src[j*col:][:col]
					} else {
						continue
					}
					for kf in 0..<3 {
						fi := 2*f + kf - 1
						if fi < 0 || fi >= freq {
							continue
						}
						tap := kf*3 + kt
						if job.depthwise {
							px := in_col[fi*ch + c:][:SIMD]
							xv := simd.from_slice(simd.f32x8, px)
							acc = simd.fma(weights[tap], xv, acc)
						} else {
							x := in_col[fi*cin]
							acc = simd.fma(weights[tap], simd.f32x8(x), acc)
						}
					}
				}
				base := (t*fo + f)*ch + c
				out := simd.to_array(acc)
				#unroll for lane in 0..<SIMD {
					dst[base+lane] = out[lane]
				}
			}
		}
	}
}

// lfm3a_conv_down_t is the SIMD path for the downsampler's 3x3 stages: it
// takes the tap-major kernel `w_t[tap*ch + co]` and covers both the cin=1
// 1->ch projection and the ch->ch depthwise stages, vectorizing over channels.
@(private)
lfm3a_conv_down_t :: proc(
	dst, src, left, w_t, b: []f32,
	frames, freq, cin, ch: int,
	depthwise: bool,
	pool: ^tensor.Thread_Pool = nil,
) {
	fo := (freq - 1)/2 + 1
	to := (frames + 1)/2
	col := freq*cin
	assert(!depthwise || cin == ch)
	assert(len(src) >= frames*col && len(left) == col && len(dst) >= to*fo*ch)
	assert(len(w_t) >= 9*ch && len(b) >= ch)
	assert(ch%8 == 0)
	job := Conv_Down_T_Job {
		dst = dst, src = src, left = left, w_t = w_t, b = b,
		frames = frames, freq = freq, cin = cin, ch = ch, fo = fo, depthwise = depthwise,
	}
	tensor.parallel_for(pool, to, rawptr(&job), lfm3a_conv_down_t_body)
	if frames > 0 {
		copy(left, src[(frames - 1)*col:][:col])
	}
}

// lfm3a_encode_mel runs the encoder on a log-mel spectrogram laid out
// `mel[band*frames + frame]` (as `lfm3_audio_mel` writes it) and returns
// `lfm3a_output_rows(frames)` rows of `projection_dim`.
lfm3a_encode_mel :: proc(
	p: ^Projector,
	mel: []f32,
	frames: int,
	allocator := context.allocator,
) -> (result: Encoded_Audio, err: Error) {
	tracy.zone("encoder.audio_encoder")
	if p == nil || .Audio not_in p.modalities {
		return {}, .Unsupported_Encoder
	}
	if p.audio.projector_type != .LFM3A || p.lfm3a.blocks == nil {
		return {}, .Unsupported_Encoder
	}
	if frames <= 0 || len(mel) != frames*MEL_BINS {
		return {}, .Bad_Audio
	}
	cfg := p.audio
	w := &p.lfm3a
	work := context.allocator
	n := cfg.n_embd
	ch := w.n_ch
	n_rows := lfm3a_output_rows(frames)
	head_dim := n/cfg.n_head
	kv_dim := head_dim*cfg.n_head_kv
	hidden := w.mm1.rows
	proj := w.mm3.rows
	flat := ch*(MEL_BINS/8)

	enc := Encoder{pool = p.pool}
	if cpu.scratch_init(&enc.scratch, max(flat, n, cfg.n_ff, hidden, ch), LINEAR_CHUNK, work) != nil {
		return {}, .Out_Of_Memory
	}
	defer cpu.scratch_destroy(&enc.scratch)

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

	prof := encoder_profile_begin()
	// Downsampler, one piece of at most LFM3A_MAX_FRAMES frames at a time.
	x := take(&buffers, n_rows*n, work) or_return
	{
		piece := min(frames, LFM3A_MAX_FRAMES)
		t1, t2, t3 := (piece + 1)/2, (piece + 3)/4, (piece + 7)/8
		in0 := take(&buffers, piece*MEL_BINS, work) or_return
		s0 := take(&buffers, t1*(MEL_BINS/2)*ch, work) or_return
		d1 := take(&buffers, t2*(MEL_BINS/4)*ch, work) or_return
		s1 := take(&buffers, t2*(MEL_BINS/4)*ch, work) or_return
		d2 := take(&buffers, t3*(MEL_BINS/8)*ch, work) or_return
		s2 := take(&buffers, t3*(MEL_BINS/8)*ch, work) or_return
		row := take(&buffers, t3*flat, work) or_return
		left0 := take(&buffers, MEL_BINS, work) or_return
		left1 := take(&buffers, (MEL_BINS/2)*ch, work) or_return
		left2 := take(&buffers, (MEL_BINS/4)*ch, work) or_return
		for &v in left0 {
			v = 0
		}
		for &v in left1 {
			v = 0
		}
		for &v in left2 {
			v = 0
		}
		out_row := 0
		for off := 0; off < frames; off += LFM3A_MAX_FRAMES {
			cur := min(LFM3A_MAX_FRAMES, frames - off)
			c1, c2, c3 := (cur + 1)/2, (cur + 3)/4, (cur + 7)/8
			for t in 0..<cur {
				for f in 0..<MEL_BINS {
					in0[t*MEL_BINS + f] = mel[f*frames + off + t]
				}
			}
			lfm3a_conv_down_t(s0, in0, left0, w.conv_w_t[0], w.conv_b[0], cur, MEL_BINS, 1, ch, false, p.pool)
			encoder_profile_mark(&prof, "ds_conv0")
			cpu.silu_inplace_pooled(s0[:c1*(MEL_BINS/2)*ch], p.pool)
			encoder_profile_mark(&prof, "ds_silu0")
			lfm3a_conv_down_t(d1, s0, left1, w.conv_w_t[2], w.conv_b[2], c1, MEL_BINS/2, ch, ch, true, p.pool)
			encoder_profile_mark(&prof, "ds_conv1")
			pw3 := cpu.Mat_Weight{data = mem.slice_to_bytes(w.conv_w[3]), dtype = .F32, rows = ch, cols = ch}
			linear(&enc, s1, pw3, d1, c2*(MEL_BINS/4), w.conv_b[3]) or_return
			encoder_profile_mark(&prof, "ds_pw3")
			cpu.silu_inplace_pooled(s1[:c2*(MEL_BINS/4)*ch], p.pool)
			encoder_profile_mark(&prof, "ds_silu1")
			lfm3a_conv_down_t(d2, s1, left2, w.conv_w_t[5], w.conv_b[5], c2, MEL_BINS/4, ch, ch, true, p.pool)
			encoder_profile_mark(&prof, "ds_conv2")
			pw6 := cpu.Mat_Weight{data = mem.slice_to_bytes(w.conv_w[6]), dtype = .F32, rows = ch, cols = ch}
			linear(&enc, s2, pw6, d2, c3*(MEL_BINS/8), w.conv_b[6]) or_return
			encoder_profile_mark(&prof, "ds_pw6")
			cpu.silu_inplace_pooled(s2[:c3*(MEL_BINS/8)*ch], p.pool)
			encoder_profile_mark(&prof, "ds_silu2")
			// Flatten each time step channel-major: feature `c*16 + f`.
			F :: MEL_BINS/8
			for t in 0..<c3 {
				for f in 0..<F {
					for c in 0..<ch {
						row[t*flat + c*F + f] = s2[(t*F + f)*ch + c]
					}
				}
			}
			linear(&enc, x[out_row*n:], w.pre_out, row, c3, w.pre_out_b) or_return
			out_row += c3
		}
		assert(out_row == n_rows)
	}

	encoder_profile_mark(&prof, "downsample")
	h := take(&buffers, n_rows*n, work) or_return
	mix := take(&buffers, n_rows*n, work) or_return
	wide := take(&buffers, n_rows*max(3*n, cfg.n_ff), work) or_return
	up := take(&buffers, n_rows*cfg.n_ff, work) or_return
	k := take(&buffers, n_rows*kv_dim, work) or_return
	v := take(&buffers, n_rows*kv_dim, work) or_return
	conv_state := take(&buffers, max(w.l_cache - 1, 0)*n, work) or_return
	attn_cfg := cpu.attention_config(cfg.n_head, cfg.n_head_kv, head_dim, cfg.window_size)

	mix_block_ms, mix_ffn_ms: f64
	for &b, layer in w.blocks {
		tracy.zone("encoder.audio_layer", u64(layer))
		block_start := time.tick_now()
		for t in 0..<n_rows {
			cpu.rms_norm(h[t*n:][:n], x[t*n:][:n], b.ln1, cfg.eps)
		}
		{
			tracy.zone("encoder.audio_mixer", u64(layer))
			if b.is_conv {
				bcx := wide[:n_rows*3*n]
				linear(&enc, bcx, b.conv_pw1, h, n_rows, nil) or_return
				for &s in conv_state {
					s = 0
				}
				cpu.shortconv_prefill(conv_state, b.conv_dw, bcx, mix, n_rows, n, w.l_cache)
				linear(&enc, h, b.conv_pw2, mix, n_rows, nil) or_return
			} else {
				q := wide[:n_rows*n]
				linear(&enc, q, b.attn_q, h, n_rows, nil) or_return
				linear(&enc, k, b.attn_k, h, n_rows, nil) or_return
				linear(&enc, v, b.attn_v, h, n_rows, nil) or_return
				for t in 0..<n_rows {
					qt := q[t*n:][:n]
					kt := k[t*kv_dim:][:kv_dim]
					cpu.rms_norm_heads(qt, b.q_norm, cfg.n_head, head_dim, cfg.eps)
					cpu.rms_norm_heads(kt, b.k_norm, cfg.n_head_kv, head_dim, cfg.eps)
					cpu.rope_neox_heads(qt, t, cfg.n_head, head_dim, head_dim, LFM3A_ROPE_THETA)
					cpu.rope_neox_heads(kt, t, cfg.n_head_kv, head_dim, head_dim, LFM3A_ROPE_THETA)
				}
				cpu.gqa_attention_cached_f32(mix, q, k, v, kv_dim, 0, n_rows, attn_cfg, p.pool)
				linear(&enc, h, b.attn_out, mix, n_rows, nil) or_return
			}
			cpu.vec_add_inplace(x, h)
		}
		if prof.enabled {
			now := time.tick_now()
			mix_block_ms += time.duration_seconds(time.tick_diff(block_start, now))*1000
			block_start = now
		}

		{
			tracy.zone("encoder.audio_mlp", u64(layer))
			for t in 0..<n_rows {
				cpu.rms_norm(h[t*n:][:n], x[t*n:][:n], b.ln2, cfg.eps)
			}
			gate := wide[:n_rows*cfg.n_ff]
			linear(&enc, gate, b.ffn_gate, h, n_rows, nil) or_return
			linear(&enc, up, b.ffn_up, h, n_rows, nil) or_return
			cpu.swiglu_simd(gate, gate, up)
			linear(&enc, h, b.ffn_down, gate, n_rows, nil) or_return
			cpu.vec_add_inplace(x, h)
		}
		if prof.enabled {
			mix_ffn_ms += time.duration_seconds(time.tick_diff(block_start, time.tick_now()))*1000
		}
	}
	if prof.enabled {
		fmt.eprintfln("encoder %-12s %.1f ms", "blocks_mix", mix_block_ms)
		fmt.eprintfln("encoder %-12s %.1f ms", "blocks_ffn", mix_ffn_ms)
	}
	encoder_profile_mark(&prof, "blocks")

	LFM3A_PROJECTOR_EPS :: f32(1e-5)
	for t in 0..<n_rows {
		row := x[t*n:][:n]
		cpu.rms_norm(row, row, w.post_ln, cfg.eps)
		layer_norm(row, row, w.mm0_w, w.mm0_b, LFM3A_PROJECTOR_EPS)
	}
	encoder_profile_mark(&prof, "norms")
	mid := take(&buffers, n_rows*hidden, work) or_return
	linear(&enc, mid, w.mm1, x, n_rows, w.mm1_b) or_return
	cpu.gelu_erf_simd_inplace(mid)
	encoder_profile_mark(&prof, "mm1_gelu")
	embeddings := alloc_f32(n_rows*proj, allocator) or_return
	if lerr := linear(&enc, embeddings, w.mm3, mid, n_rows, w.mm3_b); lerr != .None {
		delete(embeddings, allocator)
		return {}, lerr
	}
	encoder_profile_mark(&prof, "mm3")
	return Encoded_Audio{embeddings = embeddings, n_tokens = n_rows, n_embd = proj, allocator = allocator}, .None
}

// encode_audio turns 16 kHz mono samples into encoder rows: the LFM3-Audio
// log-mel frontend, then `lfm3a_encode_mel`. Empty input is `.Bad_Audio`.
encode_audio :: proc(
	p: ^Projector,
	samples: []f32,
	allocator := context.allocator,
) -> (result: Encoded_Audio, err: Error) {
	tracy.zone("encoder.audio_input")
	if p == nil || .Audio not_in p.modalities || p.audio.projector_type != .LFM3A || p.lfm3a.blocks == nil {
		return {}, .Unsupported_Encoder
	}
	frames := mel_frame_count(len(samples))
	if frames == 0 {
		return {}, .Bad_Audio
	}
	mel := alloc_f32(frames*MEL_BINS, context.allocator) or_return
	defer delete(mel, context.allocator)
	mel_prof := encoder_profile_begin()
	if !lfm3_audio_mel_pooled(samples, mel, p.pool) {
		return {}, .Bad_Audio
	}
	encoder_profile_mark(&mel_prof, "mel")
	return lfm3a_encode_mel(p, mel, frames, allocator)
}

