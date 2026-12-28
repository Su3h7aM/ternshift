package mmproj

import "../tracy"
import "core:fmt"
import "core:math"
import "core:mem"
import "core:slice"
import gguf "../gguf"
import cpu "../cpu"

// LFM3-Audio speech-code head (`lfm3a_gen` depthformer), following llama.cpp
// `tools/mtmd/models/lfm3a-gen.cpp` (`build_gen_code`) and the MaskGIT loop of
// `lfm3a_gen_audio_pipeline::sample_frame` in `tools/mtmd/mtmd-helper-gen.cpp`
// at commit 2d69dd657e5e:
//
//	LLM hidden (2048) -> proj_in -> 12 positions x 1024, each + the embedding
//	of its revealed code or `mask_embd` -> 3 bidirectional pre-norm LFM blocks
//	(gated GQA, SwiGLU) -> output_norm -> per-codebook head_norm -> tied
//	`embd` logits [12][2017].
//
// A frame reveals the codebooks in a seeded random order, 4 per pass over 3
// passes. Code 2016 (the last) in any codebook ends the audio. The feedback
// embedding, the sum over codebooks of `out_embd[cb][code]`, is the next LLM
// input row.
//
// The random stream is bit-exact with llama.cpp built against libstdc++:
// `std::mt19937`, `std::shuffle` and `std::uniform_real_distribution<double>`.

LFM3A_DEPTH_CODEBOOKS :: 12
// LFM3A_DEPTH_SCHEDULE is the number of codebooks revealed per pass.
LFM3A_DEPTH_SCHEDULE :: [3]int{4, 4, 4}

// LFM3A_Depth_Sampling holds the speech-code sampling settings. llama.cpp
// reads them from `clip.gen.audio.sampling.*` over these built-in defaults.
LFM3A_Depth_Sampling :: struct {
	temp:           f32,
	top_k:          int,
	penalty_repeat: f32,
	// Repetition-penalty window in frames.
	penalty_last_n: int,
}

LFM3A_DEPTH_DEFAULT_SAMPLING :: LFM3A_Depth_Sampling{temp = 0.4, top_k = 0, penalty_repeat = 1.2, penalty_last_n = 64}

LFM3A_Depth_Block :: struct {
	ln1, ln2:                             []f32,
	attn_q, attn_k, attn_v, attn_out:     cpu.Mat_Weight,
	attn_gate:                            cpu.Mat_Weight,
	q_norm, k_norm:                       []f32,
	ffn_gate, ffn_up, ffn_down:           cpu.Mat_Weight,
}

// LFM3A_Depth is the loaded depthformer and its work buffers. Matrices borrow
// the projector's GGUF mapping, so the projector must outlive it. It is not
// safe for concurrent use. Release it with `lfm3a_depth_destroy`.
LFM3A_Depth :: struct {
	n_embd, n_ff, n_head, n_head_kv, head_dim: int,
	// Width of the LLM hidden state and of the feedback embedding.
	n_llm:                                     int,
	n_vocab, n_cb:                             int,
	eps:                                       f32,
	sampling:                                  LFM3A_Depth_Sampling,
	blocks:                                    []LFM3A_Depth_Block,
	proj_in:                                   cpu.Mat_Weight,
	proj_in_b:                                 []f32,
	// embd and out_embd are `[n_cb*n_vocab]` rows, codebook-major.
	embd:                                      cpu.Mat_Weight,
	out_embd:                                  cpu.Mat_Weight,
	mask_embd, output_norm:                    []f32,
	// head_norm is one `n_embd` weight per codebook.
	head_norm:                                 []f32,

	enc:                                       Encoder,
	proj:                                      []f32,
	x, h, q, k, v, mix, ffn_a, ffn_b, gate:    []f32,
	row:                                       []f32,
	scopes:                                    []i32,
	allocator:                                 mem.Allocator,
}

// lfm3a_depth_load builds the depthformer of a projector that carries
// `clip.has_gen_audio_encoder` with the `lfm3a_gen` type.
lfm3a_depth_load :: proc(p: ^Projector, allocator := context.allocator) -> (d: LFM3A_Depth, err: Error) {
	tracy.zone("load.lfm3a_depth")
	if p == nil || p.file == nil || .Gen_Audio not_in p.modalities {
		return {}, .Unsupported_Encoder
	}
	file := p.file
	gen_name := meta_string(file, "clip.gen.audio.projector_type") or_return
	if gen_name != "lfm3a_gen" {
		return {}, .Unsupported_Encoder
	}
	d.allocator = allocator
	d.enc.pool = p.pool
	defer if err != .None {
		lfm3a_depth_destroy(&d)
	}
	a := allocator

	n_layer := meta_int(file, "clip.gen.audio.block_count", 0) or_return
	d.n_head_kv = meta_int(file, "clip.gen.audio.attention.head_count_kv", 0) or_return
	d.eps = meta_f32(file, "clip.gen.audio.attention.layer_norm_epsilon", 1e-5) or_return
	s := LFM3A_DEPTH_DEFAULT_SAMPLING
	s.temp = meta_f32(file, "clip.gen.audio.sampling.temp", s.temp) or_return
	s.top_k = meta_int(file, "clip.gen.audio.sampling.top_k", s.top_k) or_return
	s.penalty_repeat = meta_f32(file, "clip.gen.audio.sampling.penalty_repeat", s.penalty_repeat) or_return
	s.penalty_last_n = meta_int(file, "clip.gen.audio.sampling.penalty_last_n", s.penalty_last_n) or_return
	d.sampling = s

	// Shapes come from the tensors; the metadata only has to agree.
	embd_info, embd_found := gguf.find_tensor(file, "a.gen.code.embd.weight")
	if !embd_found {
		return d, .Missing_Tensor
	}
	if embd_info.n_dims != 3 || embd_info.dims[2] != LFM3A_DEPTH_CODEBOOKS || embd_info.dims[0] == 0 ||
	   embd_info.dims[0] > 65536 || embd_info.dims[1] < 2 || embd_info.dims[1] > 65536 {
		return d, .Bad_Tensor_Shape
	}
	d.n_embd = int(embd_info.dims[0])
	d.n_vocab = int(embd_info.dims[1])
	d.n_cb = LFM3A_DEPTH_CODEBOOKS
	gate_info, gate_found := gguf.find_tensor(file, "a.gen.code.blk.0.attn_gate.weight")
	qn_info, qn_found := gguf.find_tensor(file, "a.gen.code.blk.0.attn_q_norm.weight")
	up_info, up_found := gguf.find_tensor(file, "a.gen.code.blk.0.ffn_up.weight")
	proj_info, proj_found := gguf.find_tensor(file, "a.gen.code.proj_in.weight")
	if !gate_found || !qn_found || !up_found || !proj_found {
		return d, .Missing_Tensor
	}
	if gate_info.n_dims != 2 || qn_info.n_dims != 1 || up_info.n_dims != 2 || proj_info.n_dims != 2 ||
	   gate_info.dims[1] == 0 || gate_info.dims[1] > 1024 || qn_info.dims[0] == 0 || up_info.dims[1] == 0 ||
	   up_info.dims[1] > 1 << 20 || proj_info.dims[0] == 0 || proj_info.dims[0] > 1 << 20 {
		return d, .Bad_Tensor_Shape
	}
	d.n_head = int(gate_info.dims[1])
	d.head_dim = int(qn_info.dims[0])
	d.n_ff = int(up_info.dims[1])
	d.n_llm = int(proj_info.dims[0])
	if n_layer <= 0 || n_layer > 64 || d.n_head_kv <= 0 || d.n_head%d.n_head_kv != 0 ||
	   d.n_head*d.head_dim != d.n_embd || d.head_dim%2 != 0 {
		return d, .Bad_Metadata
	}
	n := d.n_embd
	kv_dim := d.head_dim*d.n_head_kv

	blocks, alloc_err := make([]LFM3A_Depth_Block, n_layer, a)
	if alloc_err != nil {
		return d, .Out_Of_Memory
	}
	d.blocks = blocks
	buf: [96]u8
	for &b, i in d.blocks {
		name :: proc(buf: []u8, layer: int, suffix: string) -> string {
			return fmt.bprintf(buf, "a.gen.code.blk.%d.%s", layer, suffix)
		}
		b.ln1 = vector_f32(file, name(buf[:], i, "ln1.weight"), n, a) or_return
		b.ln2 = vector_f32(file, name(buf[:], i, "ln2.weight"), n, a) or_return
		b.attn_q = matrix_view(file, name(buf[:], i, "attn_q.weight"), n, n) or_return
		b.attn_k = matrix_view(file, name(buf[:], i, "attn_k.weight"), kv_dim, n) or_return
		b.attn_v = matrix_view(file, name(buf[:], i, "attn_v.weight"), kv_dim, n) or_return
		b.attn_out = matrix_view(file, name(buf[:], i, "attn_out.weight"), n, n) or_return
		b.attn_gate = matrix_view(file, name(buf[:], i, "attn_gate.weight"), d.n_head, n) or_return
		b.q_norm = vector_f32(file, name(buf[:], i, "attn_q_norm.weight"), d.head_dim, a) or_return
		b.k_norm = vector_f32(file, name(buf[:], i, "attn_k_norm.weight"), d.head_dim, a) or_return
		b.ffn_gate = matrix_view(file, name(buf[:], i, "ffn_gate.weight"), d.n_ff, n) or_return
		b.ffn_up = matrix_view(file, name(buf[:], i, "ffn_up.weight"), d.n_ff, n) or_return
		b.ffn_down = matrix_view(file, name(buf[:], i, "ffn_down.weight"), n, d.n_ff) or_return
	}
	rows := d.n_cb*d.n_vocab
	d.proj_in = matrix_view(file, "a.gen.code.proj_in.weight", d.n_cb*n, d.n_llm) or_return
	d.proj_in_b = vector_f32(file, "a.gen.code.proj_in.bias", d.n_cb*n, a) or_return
	d.embd = matrix_view(file, "a.gen.code.embd.weight", rows, n) or_return
	d.out_embd = matrix_view(file, "a.gen.code.out_embd.weight", rows, d.n_llm) or_return
	d.mask_embd = vector_f32(file, "a.gen.code.mask_embd", n, a) or_return
	d.output_norm = vector_f32(file, "a.gen.code.output_norm.weight", n, a) or_return
	d.head_norm = vector_f32(file, "a.gen.code.head_norm.weight", d.n_cb*n, a) or_return

	cb := d.n_cb
	wide := max(d.n_ff, n)
	if cpu.scratch_init(&d.enc.scratch, max(d.n_llm, wide), LINEAR_CHUNK, a) != nil {
		return d, .Out_Of_Memory
	}
	d.proj = alloc_f32(cb*n, a) or_return
	d.x = alloc_f32(cb*n, a) or_return
	d.h = alloc_f32(cb*n, a) or_return
	d.q = alloc_f32(cb*n, a) or_return
	d.k = alloc_f32(cb*kv_dim, a) or_return
	d.v = alloc_f32(cb*kv_dim, a) or_return
	d.mix = alloc_f32(cb*n, a) or_return
	d.ffn_a = alloc_f32(cb*wide, a) or_return
	d.ffn_b = alloc_f32(cb*wide, a) or_return
	d.gate = alloc_f32(cb*d.n_head, a) or_return
	d.row = alloc_f32(d.n_llm, a) or_return
	scopes, scope_err := make([]i32, cb, a)
	if scope_err != nil {
		return d, .Out_Of_Memory
	}
	d.scopes = scopes
	// One shared scope makes the 12 positions attend to each other both ways.
	slice.fill(d.scopes, 1)
	return d, .None
}

// lfm3a_depth_destroy releases the buffers. Destroying a zero value is a no-op.
lfm3a_depth_destroy :: proc(d: ^LFM3A_Depth) {
	if d == nil {
		return
	}
	a := d.allocator
	for &b in d.blocks {
		delete(b.ln1, a)
		delete(b.ln2, a)
		delete(b.q_norm, a)
		delete(b.k_norm, a)
	}
	delete(d.blocks, a)
	delete(d.proj_in_b, a)
	delete(d.mask_embd, a)
	delete(d.output_norm, a)
	delete(d.head_norm, a)
	if d.enc.scratch.max_cols != 0 {
		cpu.scratch_destroy(&d.enc.scratch)
	}
	for buf in ([]([]f32){d.proj, d.x, d.h, d.q, d.k, d.v, d.mix, d.ffn_a, d.ffn_b, d.gate, d.row}) {
		delete(buf, a)
	}
	delete(d.scopes, a)
	d^ = {}
}

// lfm3a_depth_eos is the end-of-audio code (the last code of every codebook).
lfm3a_depth_eos :: proc(d: ^LFM3A_Depth) -> i32 {
	return i32(d.n_vocab - 1)
}

// lfm3a_depth_project computes the per-frame `proj_in(hidden) + bias` once;
// the three MaskGIT passes reuse it.
@(private)
lfm3a_depth_project :: proc(d: ^LFM3A_Depth, hidden: []f32) -> Error {
	if d == nil || d.blocks == nil || len(hidden) != d.n_llm {
		return .Bad_Metadata
	}
	return linear(&d.enc, d.proj, d.proj_in, hidden, 1, d.proj_in_b)
}

// lfm3a_depth_pass runs the depthformer blocks and the logit heads of
// `selected` codebooks (all when `selected` is empty). `d.proj` must already
// hold the frame's projection.
@(private)
lfm3a_depth_pass :: proc(d: ^LFM3A_Depth, codes: []i32, logits: []f32, selected: []int) -> Error {
	n := d.n_embd
	cb := d.n_cb
	hd := d.head_dim
	kv_dim := hd*d.n_head_kv
	enc := &d.enc

	// proj_in(h) + bias, already cached, then + code embedding or mask
	// embedding per position.
	for i in 0..<cb {
		x := d.x[i*n:][:n]
		copy(x, d.proj[i*n:][:n])
		code := codes[i]
		if code >= 0 {
			if int(code) >= d.n_vocab {
				return .Bad_Metadata
			}
			cpu.embed_row(d.embd.data, d.embd.dtype, i*d.n_vocab + int(code), n, d.h[:n])
			cpu.vec_add(x, x, d.h[:n])
		} else {
			cpu.vec_add(x, x, d.mask_embd[:n])
		}
	}

	attn_cfg := cpu.attention_config(d.n_head, d.n_head_kv, hd)
	for &b in d.blocks {
		for t in 0..<cb {
			cpu.rms_norm(d.h[t*n:][:n], d.x[t*n:][:n], b.ln1, d.eps)
		}
		linear(enc, d.q, b.attn_q, d.h, cb, nil) or_return
		linear(enc, d.k, b.attn_k, d.h, cb, nil) or_return
		linear(enc, d.v, b.attn_v, d.h, cb, nil) or_return
		linear(enc, d.gate, b.attn_gate, d.h, cb, nil) or_return
		for t in 0..<cb {
			qt := d.q[t*n:][:n]
			kt := d.k[t*kv_dim:][:kv_dim]
			cpu.rms_norm_heads(qt, b.q_norm, d.n_head, hd, d.eps)
			cpu.rms_norm_heads(kt, b.k_norm, d.n_head_kv, hd, d.eps)
			cpu.rope_neox_heads(qt, t, d.n_head, hd, hd, LFM3A_ROPE_THETA)
			cpu.rope_neox_heads(kt, t, d.n_head_kv, hd, hd, LFM3A_ROPE_THETA)
		}
		cpu.gqa_attention_cached_f32(d.mix, d.q, d.k, d.v, kv_dim, 0, cb, attn_cfg, d.enc.pool, d.scopes)
		for t in 0..<cb {
			cpu.sigmoid_mul_heads(d.mix[t*n:][:n], d.gate[t*d.n_head:][:d.n_head], d.n_head, hd)
		}
		linear(enc, d.h, b.attn_out, d.mix, cb, nil) or_return
		cpu.vec_add(d.x[:cb*n], d.x[:cb*n], d.h[:cb*n])

		for t in 0..<cb {
			cpu.rms_norm(d.h[t*n:][:n], d.x[t*n:][:n], b.ln2, d.eps)
		}
		ga := d.ffn_a[:cb*d.n_ff]
		up := d.ffn_b[:cb*d.n_ff]
		linear(enc, ga, b.ffn_gate, d.h, cb, nil) or_return
		linear(enc, up, b.ffn_up, d.h, cb, nil) or_return
		cpu.swiglu(ga, ga, up)
		linear(enc, d.h, b.ffn_down, ga, cb, nil) or_return
		cpu.vec_add(d.x[:cb*n], d.x[:cb*n], d.h[:cb*n])
	}

	row_bytes := len(d.embd.data)/(cb*d.n_vocab)
	for i in 0..<cb {
		if len(selected) > 0 {
			found := false
			for s in selected {
				if s == i {
					found = true
					break
				}
			}
			if !found {
				continue
			}
		}
		x := d.x[i*n:][:n]
		cpu.rms_norm(x, x, d.output_norm, d.eps)
		cpu.rms_norm(x, x, d.head_norm[i*n:][:n], d.eps)
		head := d.embd
		head.rows = d.n_vocab
		head.data = d.embd.data[i*d.n_vocab*row_bytes:][:d.n_vocab*row_bytes]
		linear(enc, logits[i*d.n_vocab:][:d.n_vocab], head, x, 1, nil) or_return
	}
	return .None
}

// lfm3a_depth_logits runs one depthformer pass. `hidden` is the LLM's
// post-norm hidden state (`n_llm`), `codes` has one entry per codebook with -1
// for a masked one, and `logits` receives `n_cb*n_vocab` scores,
// codebook-major.
lfm3a_depth_logits :: proc(d: ^LFM3A_Depth, hidden: []f32, codes: []i32, logits: []f32) -> Error {
	if d == nil || d.blocks == nil || len(hidden) != d.n_llm || len(codes) != d.n_cb ||
	   len(logits) != d.n_cb*d.n_vocab {
		return .Bad_Metadata
	}
	lfm3a_depth_project(d, hidden) or_return
	return lfm3a_depth_pass(d, codes, logits, nil)
}

// lfm3a_depth_feedback writes the LLM input row of a frame: the sum over
// codebooks of `out_embd[cb][codes[cb]]`, accumulated in f64 as ggml's
// `sum_rows` does.
lfm3a_depth_feedback :: proc(d: ^LFM3A_Depth, codes: []i32, out: []f32) -> Error {
	if d == nil || len(codes) != d.n_cb || len(out) != d.n_llm {
		return .Bad_Metadata
	}
	acc, alloc_err := make([]f64, d.n_llm, context.temp_allocator)
	if alloc_err != nil {
		return .Out_Of_Memory
	}
	defer delete(acc, context.temp_allocator)
	for code, i in codes {
		if code < 0 || int(code) >= d.n_vocab {
			return .Bad_Metadata
		}
		cpu.embed_row(d.out_embd.data, d.out_embd.dtype, i*d.n_vocab + int(code), d.n_llm, d.row)
		cpu.vec_add_f64_from_f32(acc, d.row)
	}
	cpu.vec_f64_to_f32(out, acc)
	return .None
}

// ---------------------------------------------------------------------------
// MaskGIT frame sampling
// ---------------------------------------------------------------------------

// lfm3a_depth_rep_penalty applies the CTRL repetition penalty for codebook
// `cb` over the last `window` frames of `hist` (frame-major, `n_cb` per
// frame): each distinct code seen gets its score divided by `penalty` when
// positive and multiplied by it otherwise.
lfm3a_depth_rep_penalty :: proc(l: []f32, hist: []i32, n_cb, cb: int, penalty: f32, window: int) {
	if penalty <= 1 || window <= 0 || n_cb <= 0 {
		return
	}
	n_hist := len(hist)/n_cb
	n_win := min(n_hist, window)
	seen := make([]bool, len(l), context.temp_allocator)
	defer delete(seen, context.temp_allocator)
	for f in n_hist - n_win..<n_hist {
		c := hist[f*n_cb + cb]
		if c < 0 || int(c) >= len(l) || seen[c] {
			continue
		}
		seen[c] = true
		l[c] = l[c] > 0 ? l[c]/penalty : l[c]*penalty
	}
}

// lfm3a_depth_sample picks a code from `l`: argmax (first maximum) when
// `temp <= 0`, else softmax sampling over the codes scoring at least the
// `top_k`-th best (ties kept), as llama.cpp's helper `sample`.
lfm3a_depth_sample :: proc(rng: ^MT19937, l: []f32, temp: f32, top_k: int) -> i32 {
	n := len(l)
	assert(n > 0)
	if temp <= 0 {
		return i32(slice.max_index(l))
	}
	lmin := math.inf_f32(-1)
	if top_k > 0 && top_k < n {
		sorted := slice.clone(l, context.temp_allocator)
		defer delete(sorted, context.temp_allocator)
		slice.sort_by(sorted, proc(a, b: f32) -> bool {return a > b})
		lmin = sorted[top_k - 1]
	}
	lmax := slice.max(l)
	prob := make([]f64, n, context.temp_allocator)
	defer delete(prob, context.temp_allocator)
	sum := f64(0)
	for v in 0..<n {
		prob[v] = l[v] < lmin ? 0 : math.exp(f64(l[v] - lmax)/f64(temp))
		sum += prob[v]
	}
	r := mt19937_canonical(rng)*sum
	for v in 0..<n {
		r -= prob[v]
		if r <= 0 {
			return i32(v)
		}
	}
	return i32(n - 1)
}

// lfm3a_depth_sample_frame samples one frame of codes from the LLM hidden
// state. `hist` holds the codes of the previous non-EOS frames (frame-major).
// On an end-of-audio frame every code is the EOS code and `is_eos` is true.
// `feedback` (len `n_llm`, may be nil) receives the next LLM input row; it is
// skipped on an EOS frame unless `feedback_on_eos`, as in llama.cpp, which only
// builds it when the response continues.
lfm3a_depth_sample_frame :: proc(
	d: ^LFM3A_Depth,
	rng: ^MT19937,
	sampling: LFM3A_Depth_Sampling,
	hidden: []f32,
	hist: []i32,
	codes: []i32,
	feedback: []f32,
	feedback_on_eos := false,
) -> (is_eos: bool, err: Error) {
	if d == nil || rng == nil || len(codes) != d.n_cb || len(hist)%d.n_cb != 0 {
		return false, .Bad_Metadata
	}
	order: [LFM3A_DEPTH_CODEBOOKS]int
	for i in 0..<len(order) {
		order[i] = i
	}
	mt19937_shuffle(rng, order[:])
	slice.fill(codes, -1)

	logits := alloc_f32(d.n_cb*d.n_vocab, context.temp_allocator) or_return
	defer delete(logits, context.temp_allocator)
	lfm3a_depth_project(d, hidden) or_return
	k := 0
	for n_pick in LFM3A_DEPTH_SCHEDULE {
		selected := order[k:][:n_pick]
		lfm3a_depth_pass(d, codes, logits, selected) or_return
		for i in selected {
			l := logits[i*d.n_vocab:][:d.n_vocab]
			lfm3a_depth_rep_penalty(l, hist, d.n_cb, i, sampling.penalty_repeat, sampling.penalty_last_n)
			codes[i] = lfm3a_depth_sample(rng, l, sampling.temp, sampling.top_k)
		}
		k += n_pick
	}

	eos := lfm3a_depth_eos(d)
	is_eos = slice.contains(codes, eos)
	if is_eos {
		slice.fill(codes, eos)
		if !feedback_on_eos {
			return true, .None
		}
	}
	if feedback != nil {
		lfm3a_depth_feedback(d, codes, feedback) or_return
	}
	return is_eos, .None
}

// ---------------------------------------------------------------------------
// libstdc++-compatible random stream
// ---------------------------------------------------------------------------

// MT19937 is `std::mt19937` (32-bit Mersenne Twister).
MT19937 :: struct {
	state: [624]u32,
	index: int,
}

// mt19937_seed seeds as `std::mt19937::seed(value)`.
mt19937_seed :: proc(rng: ^MT19937, seed: u32) {
	rng.state[0] = seed
	for i in 1..<624 {
		prev := rng.state[i - 1]
		rng.state[i] = 1812433253*(prev ~ (prev >> 30)) + u32(i)
	}
	rng.index = 624
}

// mt19937_next returns the next 32-bit output.
mt19937_next :: proc(rng: ^MT19937) -> u32 {
	if rng.index >= 624 {
		for i in 0..<624 {
			y := (rng.state[i] & 0x80000000) | (rng.state[(i + 1)%624] & 0x7fffffff)
			v := rng.state[(i + 397)%624] ~ (y >> 1)
			if y & 1 != 0 {
				v ~= 0x9908b0df
			}
			rng.state[i] = v
		}
		rng.index = 0
	}
	y := rng.state[rng.index]
	rng.index += 1
	y ~= y >> 11
	y ~= (y << 7) & 0x9d2c5680
	y ~= (y << 15) & 0xefc60000
	y ~= y >> 18
	return y
}

// mt19937_below returns a uniform integer in `[0, range)` as libstdc++'s
// `uniform_int_distribution` does for a 32-bit engine (Lemire's method).
mt19937_below :: proc(rng: ^MT19937, range: u32) -> u32 {
	assert(range > 0)
	product := u64(mt19937_next(rng))*u64(range)
	low := u32(product)
	if low < range {
		threshold := (0 - range)%range
		for low < threshold {
			product = u64(mt19937_next(rng))*u64(range)
			low = u32(product)
		}
	}
	return u32(product >> 32)
}

// mt19937_shuffle permutes `items` as libstdc++'s `std::shuffle` does for a
// 32-bit engine and a range small enough to draw two swap positions at once.
mt19937_shuffle :: proc(rng: ^MT19937, items: []int) {
	n := len(items)
	if n < 2 {
		return
	}
	assert(u64(n)*u64(n) <= u64(max(u32)))
	i := 1
	if n%2 == 0 {
		j := int(mt19937_below(rng, 2))
		items[i], items[j] = items[j], items[i]
		i += 1
	}
	for i < n {
		swap_range := u32(i + 1)
		x := mt19937_below(rng, swap_range*(swap_range + 1))
		a := int(x/(swap_range + 1))
		b := int(x%(swap_range + 1))
		items[i], items[a] = items[a], items[i]
		i += 1
		items[i], items[b] = items[b], items[i]
		i += 1
	}
}

// mt19937_canonical is `std::uniform_real_distribution<double>(0, 1)`:
// libstdc++'s `generate_canonical<double, 53>` from two 32-bit outputs.
mt19937_canonical :: proc(rng: ^MT19937) -> f64 {
	for {
		lo := u64(mt19937_next(rng))
		hi := u64(mt19937_next(rng))
		r := f64(lo | hi << 32)/18446744073709551616.0
		if r < 1 {
			return r
		}
	}
}
