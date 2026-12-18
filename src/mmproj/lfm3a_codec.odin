package mmproj

import "core:fmt"
import "core:mem"
import gguf "../gguf"
import cpu "../cpu"

// LFM3-Audio speech decoder (`lfm3a_gen` GEN_WAV), following llama.cpp
// `tools/mtmd/models/lfm3a-gen.cpp` (`build_gen_wav`) at commit
// 2d69dd657e5e:
//
//	codes [frames][12] -> FSQ table lookup (48) -> out_proj (256)
//	-> in_proj (512), each frame repeated 6 times -> 8 pre-norm LFM blocks
//	(ShortConv 7-tap or sliding-window 30 gated GQA, sandwich post-norms)
//	-> output_norm -> out_proj [1282, 512] -> polar STFT frames
//	-> streaming Hann ISTFT (n_fft 1280, hop 320) -> 24 kHz mono PCM.
//
// The codec is streaming in llama.cpp (one 80 ms codec frame of six STFT
// positions per graph call, carrying ShortConv taps and a 29-position
// attention window). This runs the same frame-major pass with persistent
// per-layer state.

// Fixed LiquidCodec geometry (llama.cpp hparams for `PROJECTOR_TYPE_LFM3A_GEN`).
LFM3A_CODEC_CODEBOOKS :: 12
LFM3A_CODEC_EMBD :: 512
LFM3A_CODEC_FF :: 2304
LFM3A_CODEC_LAYER :: 8
LFM3A_CODEC_HEAD_DIM :: 64
LFM3A_CODEC_N_HEAD :: 8
LFM3A_CODEC_N_HEAD_KV :: 2
LFM3A_CODEC_KV_DIM :: LFM3A_CODEC_N_HEAD_KV*LFM3A_CODEC_HEAD_DIM
LFM3A_CODEC_L_CACHE :: 7
LFM3A_CODEC_FRAME_STACK :: 6
LFM3A_CODEC_SWA :: 30
LFM3A_CODEC_EPS :: f32(1e-5)
LFM3A_CODEC_ROPE_THETA :: f32(1e6)

// lfm3a_codec_stft_frames returns the number of 1280-point STFT frames a
// sequence of `frames` codec frames decodes to (6 per 12.5 Hz frame).
lfm3a_codec_stft_frames :: proc(frames: int) -> int {
	if frames <= 0 {
		return 0
	}
	return frames*LFM3A_CODEC_FRAME_STACK
}

// lfm3a_codec_pcm_samples returns the 24 kHz sample count of `frames` codec
// frames after the centered ISTFT trims (1920 samples per frame).
lfm3a_codec_pcm_samples :: proc(frames: int) -> int {
	if frames <= 0 {
		return 0
	}
	return frames*LFM3A_CODEC_FRAME_STACK*ISTFT_HOP
}

// load_lfm3a_codec validates the `lfm3a_gen` decoder tensors and builds their
// weight views. Matrices stay as stored; vectors are decoded exactly to f32.
@(private)
load_lfm3a_codec :: proc(p: ^Projector) -> Error {
	file := p.file
	a := p.allocator
	w := &p.lfm3a_codec
	n := LFM3A_CODEC_EMBD

	w.fsq_codebook = vector_f32(file, "a.gen.wav.quant.first.codebook.weight",
		FSQ_LEVELS*FSQ_N_CODES, a) or_return
	w.quant_out = matrix_view(file, "a.gen.wav.quant.first.out_proj.weight",
		256, LFM3A_CODEC_CODEBOOKS*FSQ_LEVELS) or_return
	w.quant_out_b = vector_f32(file, "a.gen.wav.quant.first.out_proj.bias", 256, a) or_return
	w.in_proj = matrix_view(file, "a.gen.wav.tfm.in_proj.weight", n, 256) or_return
	w.in_proj_b = vector_f32(file, "a.gen.wav.tfm.in_proj.bias", n, a) or_return

	blocks, alloc_err := make([]LFM3A_Codec_Block, LFM3A_CODEC_LAYER, a)
	if alloc_err != nil {
		return .Out_Of_Memory
	}
	w.blocks = blocks
	for &b, i in w.blocks {
		name :: proc(buf: []u8, layer: int, suffix: string) -> string {
			return fmt.bprintf(buf, "a.gen.wav.tfm.blk.%d.%s", layer, suffix)
		}
		buf: [80]u8
		b.ln1 = vector_f32(file, name(buf[:], i, "ln1.weight"), n, a) or_return
		b.attn_post_norm = vector_f32(file, name(buf[:], i, "attn_post_norm.weight"), n, a) or_return
		b.ln2 = vector_f32(file, name(buf[:], i, "ln2.weight"), n, a) or_return
		b.ffn_post_norm = vector_f32(file, name(buf[:], i, "ffn_post_norm.weight"), n, a) or_return
		if dw, has_conv := gguf.find_tensor(file, name(buf[:], i, "conv_dw.weight")); has_conv {
			if dw.n_dims != 2 || dw.dims[0] != LFM3A_CODEC_L_CACHE || dw.dims[1] != u64(n) {
				return .Bad_Tensor_Shape
			}
			b.is_conv = true
			raw := vector_f32(file, name(buf[:], i, "conv_dw.weight"),
				LFM3A_CODEC_L_CACHE*n, a) or_return
			defer delete(raw, a)
			b.conv_dw = alloc_f32(LFM3A_CODEC_L_CACHE*n, a) or_return
			cpu.shortconv_transpose_weight(b.conv_dw, raw, n, LFM3A_CODEC_L_CACHE)
			b.conv_pw1 = matrix_view(file, name(buf[:], i, "conv_pw1.weight"), 3*n, n) or_return
			b.conv_pw2 = matrix_view(file, name(buf[:], i, "conv_pw2.weight"), n, n) or_return
		} else {
			b.attn_q = matrix_view(file, name(buf[:], i, "attn_q.weight"), n, n) or_return
			b.attn_k = matrix_view(file, name(buf[:], i, "attn_k.weight"), LFM3A_CODEC_KV_DIM, n) or_return
			b.attn_v = matrix_view(file, name(buf[:], i, "attn_v.weight"), LFM3A_CODEC_KV_DIM, n) or_return
			b.attn_out = matrix_view(file, name(buf[:], i, "attn_out.weight"), n, n) or_return
			b.attn_gate = matrix_view(file, name(buf[:], i, "attn_gate.weight"), LFM3A_CODEC_N_HEAD, n) or_return
			b.q_norm = vector_f32(file, name(buf[:], i, "attn_q_norm.weight"), LFM3A_CODEC_HEAD_DIM, a) or_return
			b.k_norm = vector_f32(file, name(buf[:], i, "attn_k_norm.weight"), LFM3A_CODEC_HEAD_DIM, a) or_return
		}
		b.ffn_gate = matrix_view(file, name(buf[:], i, "ffn_gate.weight"), LFM3A_CODEC_FF, n) or_return
		b.ffn_up = matrix_view(file, name(buf[:], i, "ffn_up.weight"), LFM3A_CODEC_FF, n) or_return
		b.ffn_down = matrix_view(file, name(buf[:], i, "ffn_down.weight"), n, LFM3A_CODEC_FF) or_return
	}
	w.output_norm = vector_f32(file, "a.gen.wav.tfm.output_norm.weight", n, a) or_return
	w.out_proj = matrix_view(file, "a.gen.wav.tfm.out_proj.weight", 2*ISTFT_BINS, n) or_return
	w.out_proj_b = vector_f32(file, "a.gen.wav.tfm.out_proj.bias", 2*ISTFT_BINS, a) or_return
	return .None
}

@(private)
lfm3a_codec_weights_destroy :: proc(w: ^LFM3A_Codec_Weights, allocator: mem.Allocator) {
	for &b in w.blocks {
		delete(b.ln1, allocator)
		delete(b.attn_post_norm, allocator)
		delete(b.ln2, allocator)
		delete(b.ffn_post_norm, allocator)
		delete(b.conv_dw, allocator)
		delete(b.q_norm, allocator)
		delete(b.k_norm, allocator)
	}
	delete(w.blocks, allocator)
	delete(w.fsq_codebook, allocator)
	delete(w.quant_out_b, allocator)
	delete(w.in_proj_b, allocator)
	delete(w.output_norm, allocator)
	delete(w.out_proj_b, allocator)
	w^ = {}
}

// lfm3a_codec_polar decodes `codes` (frame-major, 12 codes per frame) through
// the LiquidCodec transformer and returns frame-major polar STFT frames
// `[n_stft_frames][2 * ISTFT_BINS]` (log-magnitude then phase).
//
// llama.cpp runs the decoder one 80 ms codec frame (six STFT positions) per
// graph call, carrying ShortConv state and the 29-position KV window between
// calls. The same frame-major pass with persistent per-layer state is kept
// here, which also bounds the working set independently of clip length.
lfm3a_codec_polar :: proc(
	p: ^Projector,
	codes: []i32,
	allocator := context.allocator,
) -> (polar: []f32, err: Error) {
	if p == nil || .Gen_Audio not_in p.modalities || p.lfm3a_codec.blocks == nil {
		return nil, .Unsupported_Encoder
	}
	w := &p.lfm3a_codec
	if len(codes) == 0 || len(codes)%LFM3A_CODEC_CODEBOOKS != 0 {
		return nil, .Bad_Audio
	}
	n_frames := len(codes)/LFM3A_CODEC_CODEBOOKS
	for code in codes {
		if code < 0 || code >= FSQ_N_CODES {
			return nil, .Bad_Audio
		}
	}
	n := LFM3A_CODEC_EMBD
	n_stft := lfm3a_codec_stft_frames(n_frames)
	frame_pos := LFM3A_CODEC_FRAME_STACK
	work := context.allocator

	enc := Encoder{pool = p.pool}
	if cpu.scratch_init(&enc.scratch, max(3*n, LFM3A_CODEC_FF), LINEAR_CHUNK, work) != nil {
		return nil, .Out_Of_Memory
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
	take :: proc(list: ^[dynamic][]f32, count: int, alloc: mem.Allocator) -> (buf: []f32, err: Error) {
		buf = alloc_f32(count, alloc) or_return
		if _, append_err := append(list, buf); append_err != nil {
			delete(buf, alloc)
			return nil, .Out_Of_Memory
		}
		return buf, .None
	}

	// FSQ lookup is frame-major: 12 codes -> 48 values per frame, projected to
	// the 512-wide codec input once per codec frame.
	q := take(&buffers, n_frames*LFM3A_CODEC_CODEBOOKS*FSQ_LEVELS, work) or_return
	for frame in 0..<n_frames {
		for cb in 0..<LFM3A_CODEC_CODEBOOKS {
			code := int(codes[frame*LFM3A_CODEC_CODEBOOKS + cb])
			copy(
				q[(frame*LFM3A_CODEC_CODEBOOKS + cb)*FSQ_LEVELS:][:FSQ_LEVELS],
				w.fsq_codebook[code*FSQ_LEVELS:][:FSQ_LEVELS],
			)
		}
	}
	z := take(&buffers, n_frames*256, work) or_return
	linear(&enc, z, w.quant_out, q, n_frames, w.quant_out_b) or_return
	proj := take(&buffers, n_frames*n, work) or_return
	linear(&enc, proj, w.in_proj, z, n_frames, w.in_proj_b) or_return

	// Per-block streaming state: ShortConv taps and causal K/V history. The
	// attention window is 30 positions, so older keys are never read.
	conv_states := take(&buffers, LFM3A_CODEC_LAYER*(LFM3A_CODEC_L_CACHE - 1)*n, work) or_return
	for &state in conv_states {
		state = 0
	}
	kv_hist := take(&buffers, 2*LFM3A_CODEC_LAYER*n_stft*LFM3A_CODEC_KV_DIM, work) or_return
	x := take(&buffers, frame_pos*n, work) or_return
	h := take(&buffers, frame_pos*n, work) or_return
	mix := take(&buffers, frame_pos*n, work) or_return
	bcx := take(&buffers, frame_pos*3*n, work) or_return
	gate := take(&buffers, frame_pos*LFM3A_CODEC_FF, work) or_return
	up := take(&buffers, frame_pos*LFM3A_CODEC_FF, work) or_return
	q_buf := take(&buffers, frame_pos*n, work) or_return
	k_buf := take(&buffers, frame_pos*LFM3A_CODEC_KV_DIM, work) or_return
	v_buf := take(&buffers, frame_pos*LFM3A_CODEC_KV_DIM, work) or_return
	gate_logits := take(&buffers, frame_pos*LFM3A_CODEC_N_HEAD, work) or_return
	attn_cfg := cpu.attention_config(LFM3A_CODEC_N_HEAD, LFM3A_CODEC_N_HEAD_KV,
		LFM3A_CODEC_HEAD_DIM, LFM3A_CODEC_SWA)

	polar_buf := take(&buffers, n_stft*2*ISTFT_BINS, work) or_return
	for frame in 0..<n_frames {
		base := frame*frame_pos
		for t in 0..<frame_pos {
			copy(x[t*n:][:n], proj[frame*n:][:n])
		}

		for &b, il in w.blocks {
			for t in 0..<frame_pos {
				cpu.rms_norm(h[t*n:][:n], x[t*n:][:n], b.ln1, LFM3A_CODEC_EPS)
			}
			if b.is_conv {
				linear(&enc, bcx, b.conv_pw1, h, frame_pos, nil) or_return
				state := conv_states[il*(LFM3A_CODEC_L_CACHE - 1)*n:][:(LFM3A_CODEC_L_CACHE - 1)*n]
				cpu.shortconv_prefill(state, b.conv_dw, bcx, mix, frame_pos, n,
					LFM3A_CODEC_L_CACHE)
				linear(&enc, h, b.conv_pw2, mix, frame_pos, nil) or_return
			} else {
				linear(&enc, q_buf, b.attn_q, h, frame_pos, nil) or_return
				linear(&enc, k_buf, b.attn_k, h, frame_pos, nil) or_return
				linear(&enc, v_buf, b.attn_v, h, frame_pos, nil) or_return
				linear(&enc, gate_logits, b.attn_gate, h, frame_pos, nil) or_return
				for t in 0..<frame_pos {
					pos := base + t
					qt := q_buf[t*n:][:n]
					kt := k_buf[t*LFM3A_CODEC_KV_DIM:][:LFM3A_CODEC_KV_DIM]
					cpu.rms_norm_heads(qt, b.q_norm, LFM3A_CODEC_N_HEAD,
						LFM3A_CODEC_HEAD_DIM, LFM3A_CODEC_EPS)
					cpu.rms_norm_heads(kt, b.k_norm, LFM3A_CODEC_N_HEAD_KV,
						LFM3A_CODEC_HEAD_DIM, LFM3A_CODEC_EPS)
					cpu.rope_neox_heads(qt, pos, LFM3A_CODEC_N_HEAD,
						LFM3A_CODEC_HEAD_DIM, LFM3A_CODEC_HEAD_DIM, LFM3A_CODEC_ROPE_THETA)
					cpu.rope_neox_heads(kt, pos, LFM3A_CODEC_N_HEAD_KV,
						LFM3A_CODEC_HEAD_DIM, LFM3A_CODEC_HEAD_DIM, LFM3A_CODEC_ROPE_THETA)
				}
				hist_base := 2*il*n_stft*LFM3A_CODEC_KV_DIM
				k_hist := kv_hist[hist_base:][:n_stft*LFM3A_CODEC_KV_DIM]
				v_hist := kv_hist[hist_base + n_stft*LFM3A_CODEC_KV_DIM:][:n_stft*LFM3A_CODEC_KV_DIM]
				copy(k_hist[base*LFM3A_CODEC_KV_DIM:], k_buf[:frame_pos*LFM3A_CODEC_KV_DIM])
				copy(v_hist[base*LFM3A_CODEC_KV_DIM:], v_buf[:frame_pos*LFM3A_CODEC_KV_DIM])
				cpu.gqa_attention_cached_f32(mix, q_buf,
					k_hist[:(base + frame_pos)*LFM3A_CODEC_KV_DIM],
					v_hist[:(base + frame_pos)*LFM3A_CODEC_KV_DIM],
					LFM3A_CODEC_KV_DIM, base, frame_pos, attn_cfg, p.pool)
				for t in 0..<frame_pos {
					cpu.sigmoid_mul_heads(mix[t*n:][:n],
						gate_logits[t*LFM3A_CODEC_N_HEAD:][:LFM3A_CODEC_N_HEAD],
						LFM3A_CODEC_N_HEAD, LFM3A_CODEC_HEAD_DIM)
				}
				linear(&enc, h, b.attn_out, mix, frame_pos, nil) or_return
			}
			for t in 0..<frame_pos {
				cpu.rms_norm(h[t*n:][:n], h[t*n:][:n], b.attn_post_norm, LFM3A_CODEC_EPS)
			}
			cpu.vec_add(x[:frame_pos*n], x[:frame_pos*n], h[:frame_pos*n])

			for t in 0..<frame_pos {
				cpu.rms_norm(h[t*n:][:n], x[t*n:][:n], b.ln2, LFM3A_CODEC_EPS)
			}
			linear(&enc, gate, b.ffn_gate, h, frame_pos, nil) or_return
			linear(&enc, up, b.ffn_up, h, frame_pos, nil) or_return
			cpu.swiglu(gate, gate, up)
			linear(&enc, h, b.ffn_down, gate, frame_pos, nil) or_return
			for t in 0..<frame_pos {
				cpu.rms_norm(h[t*n:][:n], h[t*n:][:n], b.ffn_post_norm, LFM3A_CODEC_EPS)
			}
			cpu.vec_add(x[:frame_pos*n], x[:frame_pos*n], h[:frame_pos*n])
		}

		for t in 0..<frame_pos {
			cpu.rms_norm(x[t*n:][:n], x[t*n:][:n], w.output_norm, LFM3A_CODEC_EPS)
		}
		linear(&enc, polar_buf[(base)*2*ISTFT_BINS:], w.out_proj, x, frame_pos,
			w.out_proj_b) or_return
	}
	polar = alloc_f32(n_stft*2*ISTFT_BINS, allocator) or_return
	copy(polar, polar_buf)
	return polar, .None
}

// lfm3a_codec_decode decodes `codes` (frame-major, 12 FSQ codes per 80 ms
// frame) into 24 kHz mono PCM via the LiquidCodec decoder and the shared
// streaming ISTFT. Out-of-range codes and malformed frame counts are
// `.Bad_Audio`; missing codec weights report `.Unsupported_Encoder`.
lfm3a_codec_decode :: proc(
	p: ^Projector,
	codes: []i32,
	allocator := context.allocator,
) -> (pcm: Pcm, err: Error) {
	polar := lfm3a_codec_polar(p, codes, context.allocator) or_return
	defer delete(polar, context.allocator)
	decoded, ok := lfm3a_istft(polar, allocator)
	if !ok {
		return {}, .Out_Of_Memory
	}
	return decoded, .None
}

// lfm3a_codec_decode_wav wraps `lfm3a_codec_decode` in a 24 kHz PCM16 WAV.
lfm3a_codec_decode_wav :: proc(
	p: ^Projector,
	codes: []i32,
	allocator := context.allocator,
) -> (wav: []u8, err: Error) {
	pcm, derr := lfm3a_codec_decode(p, codes, allocator)
	if derr != .None {
		return nil, derr
	}
	defer pcm_destroy(&pcm)
	data, aerr := encode_wav_pcm16(pcm.samples, pcm.sample_rate, allocator)
	if aerr != .None {
		return nil, .Out_Of_Memory if aerr == .Out_Of_Memory else .Bad_Audio
	}
	return data, .None
}

// LFM3A_Codec_Stream decodes codec frames one 80 ms frame at a time, keeping
// the ShortConv taps, the growing causal K/V history, the position counter and
// the ISTFT overlap state between calls. It produces the same PCM as
// `lfm3a_codec_decode` for the same frame sequence, so a streaming response can
// send each frame's audio as soon as the depthformer samples it.
LFM3A_Codec_Stream :: struct {
	p:            ^Projector,
	allocator:    mem.Allocator,
	enc:          Encoder,
	conv_states:  []f32,
	k_hist:       []^[dynamic]f32,
	v_hist:       []^[dynamic]f32,
	positions:    int,
	max_positions: int,
	// Scratch rows for one codec frame (6 STFT positions).
	qv:           []f32,
	z:            []f32,
	proj:         []f32,
	x:            []f32,
	h:            []f32,
	mix:          []f32,
	bcx:          []f32,
	gate:         []f32,
	up:           []f32,
	q_buf:        []f32,
	k_buf:        []f32,
	v_buf:        []f32,
	gate_logits:  []f32,
	polar:        []f32,
	istft:        Istft,
}

lfm3a_codec_stream_init :: proc(
	s: ^LFM3A_Codec_Stream,
	p: ^Projector,
	max_positions: int,
	allocator := context.allocator,
) -> Error {
	if p == nil || .Gen_Audio not_in p.modalities || p.lfm3a_codec.blocks == nil {
		return .Unsupported_Encoder
	}
	n := LFM3A_CODEC_EMBD
	frame_pos := LFM3A_CODEC_FRAME_STACK
	positions := max(max_positions, LFM3A_CODEC_FRAME_STACK)
	s.p = p
	s.allocator = allocator
	s.max_positions = positions
	s.positions = 0
	s.enc = Encoder{pool = p.pool}
	ok := false
	defer if !ok {
		lfm3a_codec_stream_destroy(s)
	}
	if cpu.scratch_init(&s.enc.scratch, max(3*n, LFM3A_CODEC_FF), LINEAR_CHUNK, allocator) != nil {
		return .Out_Of_Memory
	}
	s.conv_states = alloc_f32(LFM3A_CODEC_LAYER*(LFM3A_CODEC_L_CACHE - 1)*n, allocator) or_return
	ks, kerr := make([]^[dynamic]f32, LFM3A_CODEC_LAYER, allocator)
	if kerr != nil {
		return .Out_Of_Memory
	}
	s.k_hist = ks
	vs, verr := make([]^[dynamic]f32, LFM3A_CODEC_LAYER, allocator)
	if verr != nil {
		return .Out_Of_Memory
	}
	s.v_hist = vs
	for layer in 0..<LFM3A_CODEC_LAYER {
		kh, kh_err := new([dynamic]f32, allocator)
		if kh_err != nil {
			return .Out_Of_Memory
		}
		kh^ = make([dynamic]f32, 0, positions*LFM3A_CODEC_KV_DIM, allocator)
		s.k_hist[layer] = kh
		vh, vh_err := new([dynamic]f32, allocator)
		if vh_err != nil {
			return .Out_Of_Memory
		}
		vh^ = make([dynamic]f32, 0, positions*LFM3A_CODEC_KV_DIM, allocator)
		s.v_hist[layer] = vh
	}
	buffers := [?]struct {
		dst: ^[]f32,
		n:   int,
	}{
		{&s.qv, LFM3A_CODEC_CODEBOOKS*FSQ_LEVELS},
		{&s.z, 256},
		{&s.proj, n},
		{&s.x, frame_pos*n},
		{&s.h, frame_pos*n},
		{&s.mix, frame_pos*n},
		{&s.bcx, frame_pos*3*n},
		{&s.gate, frame_pos*LFM3A_CODEC_FF},
		{&s.up, frame_pos*LFM3A_CODEC_FF},
		{&s.q_buf, frame_pos*n},
		{&s.k_buf, frame_pos*LFM3A_CODEC_KV_DIM},
		{&s.v_buf, frame_pos*LFM3A_CODEC_KV_DIM},
		{&s.gate_logits, frame_pos*LFM3A_CODEC_N_HEAD},
		{&s.polar, frame_pos*2*ISTFT_BINS},
	}
	for entry in buffers {
		buf, err := make([]f32, entry.n, allocator)
		if err != nil {
			return .Out_Of_Memory
		}
		entry.dst^ = buf
	}
	ok = true
	istft_init(&s.istft)
	return .None
}

lfm3a_codec_stream_destroy :: proc(s: ^LFM3A_Codec_Stream) {
	if s == nil {
		return
	}
	allocator := s.allocator
	cpu.scratch_destroy(&s.enc.scratch)
	delete(s.conv_states, allocator)
	for layer in 0..<len(s.k_hist) {
		if s.k_hist[layer] != nil {
			delete(s.k_hist[layer]^)
			free(s.k_hist[layer], allocator)
		}
		if s.v_hist[layer] != nil {
			delete(s.v_hist[layer]^)
			free(s.v_hist[layer], allocator)
		}
	}
	delete(s.k_hist, allocator)
	delete(s.v_hist, allocator)
	for field in ([]^[]f32{
		&s.qv, &s.z, &s.proj, &s.x, &s.h, &s.mix, &s.bcx, &s.gate, &s.up,
		&s.q_buf, &s.k_buf, &s.v_buf, &s.gate_logits, &s.polar,
	}) {
		if field^ != nil {
			delete(field^, allocator)
		}
	}
	s^ = {}
}

// lfm3a_codec_stream_frame decodes one 12-code frame, writing up to
// ISTFT_HOP * LFM3A_CODEC_FRAME_STACK samples into `out`.
lfm3a_codec_stream_frame :: proc(
	s: ^LFM3A_Codec_Stream,
	codes: []i32,
	out: []f32,
) -> (written: int, err: Error) {
	if s == nil || s.p == nil || s.p.lfm3a_codec.blocks == nil {
		return 0, .Unsupported_Encoder
	}
	if len(codes) != LFM3A_CODEC_CODEBOOKS {
		return 0, .Bad_Audio
	}
	for code in codes {
		if code < 0 || code >= FSQ_N_CODES {
			return 0, .Bad_Audio
		}
	}
	frame_pos := LFM3A_CODEC_FRAME_STACK
	if s.positions + frame_pos > s.max_positions {
		return 0, .Out_Of_Memory
	}
	if len(out) < frame_pos*ISTFT_HOP {
		return 0, .Out_Of_Memory
	}
	w := &s.p.lfm3a_codec
	n := LFM3A_CODEC_EMBD
	enc := &s.enc
	base := s.positions

	for cb in 0..<LFM3A_CODEC_CODEBOOKS {
		code := int(codes[cb])
		copy(s.qv[cb*FSQ_LEVELS:][:FSQ_LEVELS], w.fsq_codebook[code*FSQ_LEVELS:][:FSQ_LEVELS])
	}
	linear(enc, s.z, w.quant_out, s.qv, 1, w.quant_out_b) or_return
	linear(enc, s.proj, w.in_proj, s.z, 1, w.in_proj_b) or_return
	for t in 0..<frame_pos {
		copy(s.x[t*n:][:n], s.proj[:n])
	}
	attn_cfg := cpu.attention_config(LFM3A_CODEC_N_HEAD, LFM3A_CODEC_N_HEAD_KV,
		LFM3A_CODEC_HEAD_DIM, LFM3A_CODEC_SWA)
	for &b, il in w.blocks {
		for t in 0..<frame_pos {
			cpu.rms_norm(s.h[t*n:][:n], s.x[t*n:][:n], b.ln1, LFM3A_CODEC_EPS)
		}
		if b.is_conv {
			linear(enc, s.bcx, b.conv_pw1, s.h, frame_pos, nil) or_return
			state := s.conv_states[il*(LFM3A_CODEC_L_CACHE - 1)*n:][:(LFM3A_CODEC_L_CACHE - 1)*n]
			cpu.shortconv_prefill(state, b.conv_dw, s.bcx, s.mix, frame_pos, n, LFM3A_CODEC_L_CACHE)
			linear(enc, s.h, b.conv_pw2, s.mix, frame_pos, nil) or_return
		} else {
			linear(enc, s.q_buf, b.attn_q, s.h, frame_pos, nil) or_return
			linear(enc, s.k_buf, b.attn_k, s.h, frame_pos, nil) or_return
			linear(enc, s.v_buf, b.attn_v, s.h, frame_pos, nil) or_return
			linear(enc, s.gate_logits, b.attn_gate, s.h, frame_pos, nil) or_return
			for t in 0..<frame_pos {
				pos := base + t
				qt := s.q_buf[t*n:][:n]
				kt := s.k_buf[t*LFM3A_CODEC_KV_DIM:][:LFM3A_CODEC_KV_DIM]
				cpu.rms_norm_heads(qt, b.q_norm, LFM3A_CODEC_N_HEAD, LFM3A_CODEC_HEAD_DIM, LFM3A_CODEC_EPS)
				cpu.rms_norm_heads(kt, b.k_norm, LFM3A_CODEC_N_HEAD_KV, LFM3A_CODEC_HEAD_DIM, LFM3A_CODEC_EPS)
				cpu.rope_neox_heads(qt, pos, LFM3A_CODEC_N_HEAD, LFM3A_CODEC_HEAD_DIM, LFM3A_CODEC_HEAD_DIM, LFM3A_CODEC_ROPE_THETA)
				cpu.rope_neox_heads(kt, pos, LFM3A_CODEC_N_HEAD_KV, LFM3A_CODEC_HEAD_DIM, LFM3A_CODEC_HEAD_DIM, LFM3A_CODEC_ROPE_THETA)
			}
			kh := s.k_hist[il]
			vh := s.v_hist[il]
			append(kh, ..s.k_buf[:frame_pos*LFM3A_CODEC_KV_DIM])
			append(vh, ..s.v_buf[:frame_pos*LFM3A_CODEC_KV_DIM])
			cpu.gqa_attention_cached_f32(s.mix, s.q_buf, kh[:], vh[:],
				LFM3A_CODEC_KV_DIM, base, frame_pos, attn_cfg, s.p.pool)
			for t in 0..<frame_pos {
				cpu.sigmoid_mul_heads(s.mix[t*n:][:n],
					s.gate_logits[t*LFM3A_CODEC_N_HEAD:][:LFM3A_CODEC_N_HEAD],
					LFM3A_CODEC_N_HEAD, LFM3A_CODEC_HEAD_DIM)
			}
			linear(enc, s.h, b.attn_out, s.mix, frame_pos, nil) or_return
		}
		for t in 0..<frame_pos {
			cpu.rms_norm(s.h[t*n:][:n], s.h[t*n:][:n], b.attn_post_norm, LFM3A_CODEC_EPS)
		}
		cpu.vec_add(s.x[:frame_pos*n], s.x[:frame_pos*n], s.h[:frame_pos*n])
		for t in 0..<frame_pos {
			cpu.rms_norm(s.h[t*n:][:n], s.x[t*n:][:n], b.ln2, LFM3A_CODEC_EPS)
		}
		linear(enc, s.gate, b.ffn_gate, s.h, frame_pos, nil) or_return
		linear(enc, s.up, b.ffn_up, s.h, frame_pos, nil) or_return
		cpu.swiglu(s.gate, s.gate, s.up)
		linear(enc, s.h, b.ffn_down, s.gate, frame_pos, nil) or_return
		for t in 0..<frame_pos {
			cpu.rms_norm(s.h[t*n:][:n], s.h[t*n:][:n], b.ffn_post_norm, LFM3A_CODEC_EPS)
		}
		cpu.vec_add(s.x[:frame_pos*n], s.x[:frame_pos*n], s.h[:frame_pos*n])
	}
	for t in 0..<frame_pos {
		cpu.rms_norm(s.x[t*n:][:n], s.x[t*n:][:n], w.output_norm, LFM3A_CODEC_EPS)
	}
	linear(enc, s.polar, w.out_proj, s.x, frame_pos, w.out_proj_b) or_return
	s.positions += frame_pos
	frame_values := 2*ISTFT_BINS
	for frame in 0..<frame_pos {
		count, processed := istft_process_polar_frame(&s.istft, s.polar[frame*frame_values:][:frame_values], out[written:])
		if !processed {
			return written, .Bad_Audio
		}
		written += count
	}
	return written, .None
}

// lfm3a_codec_stream_finish drains the ISTFT tail and writes the final
// `ISTFT_N_FFT - ISTFT_HOP - ISTFT_TRIM` samples into `out`.
lfm3a_codec_stream_finish :: proc(s: ^LFM3A_Codec_Stream, out: []f32) -> (written: int, ok: bool) {
	tail := ISTFT_N_FFT - ISTFT_HOP
	if s == nil || len(out) < tail {
		return 0, false
	}
	flushed, flush_ok := istft_flush(&s.istft, out)
	if !flush_ok {
		return 0, false
	}
	return max(flushed - ISTFT_TRIM, 0), true
}
