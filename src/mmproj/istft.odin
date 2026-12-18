package mmproj

import "core:math"
import "core:simd"

// LFM3-Audio speech output math: FSQ table lookup, polar STFT decoding and
// the host ISTFT of LiquidCodec, following llama.cpp
// `tools/mtmd/models/lfm3a-gen.cpp` (`build_gen_wav`), `mtmd_gen_wav_lfm3a`
// and `mtmd_audio_streaming_istft` in `tools/mtmd/mtmd.cpp` /
// `mtmd-audio.cpp` at commit 2d69dd657e5e.

// Sample rate of the speech decoder output.
AUDIO_OUT_SAMPLE_RATE :: 24000
// STFT geometry of the speech codec: 1280-point Hann frames, 320-sample hop
// (6 STFT frames per 12.5 Hz codec frame, 24 kHz / 320 = 75 frames/s).
ISTFT_N_FFT :: 1280
ISTFT_HOP :: 320
ISTFT_BINS :: ISTFT_N_FFT / 2 + 1
// Centered-STFT padding dropped from the head and the flushed tail.
ISTFT_TRIM :: (ISTFT_N_FFT - ISTFT_HOP) / 2
// FSQ level table: one shared table of `FSQ_N_CODES` code vectors of
// `FSQ_LEVELS` levels each (codes 0..2015; 2016 is end-of-audio).
FSQ_LEVELS :: 4
FSQ_N_CODES :: 2016

// lfm3a_fsq_dequant writes the 4-level vector of `code` from a
// `[FSQ_LEVELS, FSQ_N_CODES]` table (GGML ne order: 4 contiguous values per
// code, code-major). Out-of-range codes and wrong shapes are rejected.
lfm3a_fsq_dequant :: proc(codebook: []f32, code: int, dst: []f32) -> bool {
	if len(codebook) != FSQ_LEVELS * FSQ_N_CODES || len(dst) != FSQ_LEVELS {
		return false
	}
	if code < 0 || code >= FSQ_N_CODES {
		return false
	}
	copy(dst, codebook[code * FSQ_LEVELS:][:FSQ_LEVELS])
	return true
}

// lfm3a_fsq_frame dequantizes one frame of codes into `len(codes) * 4` values
// (12 codes -> 48 values per codec frame).
lfm3a_fsq_frame :: proc(codebook: []f32, codes: []int, dst: []f32) -> bool {
	if len(dst) != len(codes) * FSQ_LEVELS {
		return false
	}
	for code, index in codes {
		if !lfm3a_fsq_dequant(codebook, code, dst[index * FSQ_LEVELS:][:FSQ_LEVELS]) {
			return false
		}
	}
	return true
}

// lfm3a_polar_to_spectrum turns one codec output frame of `2 * ISTFT_BINS`
// values (log-magnitude bins followed by phase bins) into the complex positive
// half-spectrum `exp(mag) * exp(i * phase)`.
lfm3a_polar_to_spectrum :: proc(polar: []f32, spectrum: []complex128) -> bool {
	if len(polar) != 2 * ISTFT_BINS || len(spectrum) != ISTFT_BINS {
		return false
	}
	for bin in 0 ..< ISTFT_BINS {
		mag := math.exp(f64(polar[bin]))
		phase := f64(polar[ISTFT_BINS + bin])
		spectrum[bin] = complex(mag * math.cos(phase), mag * math.sin(phase))
	}
	return true
}

// Istft is the streaming overlap-add inverse STFT state, matching
// llama.cpp's `mtmd_audio_streaming_istft`. Repeat `istft_process_polar_frame`
// for each frame, then `istft_flush` for the tail; call `istft_reset` before
// reusing it for a new utterance.
//
// The FFT is a real inverse DFT of 1280 = 5 * 256 points in f32, split into
// five 256-point radix-2 transforms and a radix-5 combine. Twiddles,
// bit-reversal and the Hann window are precomputed once in `istft_init`; the
// spectral and spatial work arrays live in the state so a frame allocates
// nothing.
Istft :: struct {
	initialized: bool,
	overlap:     [ISTFT_N_FFT]f32,
	window_sum:  [ISTFT_N_FFT]f32,
	hann:        [ISTFT_N_FFT]f32,
	// Positive-exponent twiddles W_1280^j for the combine stage.
	twiddle_re:  [ISTFT_N_FFT]f32,
	twiddle_im:  [ISTFT_N_FFT]f32,
	// Positive-exponent W_256^j for the radix-2 transforms.
	w256_re:     [128]f32,
	w256_im:     [128]f32,
	// Radix-5 DFT matrix W_5^(n*k).
	w5_re:       [5][5]f32,
	w5_im:       [5][5]f32,
	bitrev:      [256]u16,
	// Scratch: full half-spectrum expanded to N points, split into the five
	// 256-point transforms, and the real time-domain frame.
	spectrum_re: [ISTFT_N_FFT]f32,
	spectrum_im: [ISTFT_N_FFT]f32,
	part_re:     [5 * 256]f32,
	part_im:     [5 * 256]f32,
	time:        [ISTFT_N_FFT]f32,
	padding:     int,
}

// istft_init prepares the periodic Hann window, twiddles and zero state.
istft_init :: proc(state: ^Istft) {
	state.initialized = true
	state.padding = ISTFT_TRIM
	for index in 0 ..< ISTFT_N_FFT {
		angle := 2 * math.PI * f64(index) / ISTFT_N_FFT
		state.hann[index] = f32(0.5 * (1 - math.cos(angle)))
		tw_angle := f32(2 * math.PI * f64(index) / ISTFT_N_FFT)
		state.twiddle_re[index] = math.cos_f32(tw_angle)
		state.twiddle_im[index] = math.sin_f32(tw_angle)
	}
	for index in 0 ..< 128 {
		angle := f32(2 * math.PI * f64(index) / 256)
		state.w256_re[index] = math.cos_f32(angle)
		state.w256_im[index] = math.sin_f32(angle)
	}
	for n0 in 0 ..< 5 {
		for k0 in 0 ..< 5 {
			angle := f32(2 * math.PI * f64(n0 * k0) / 5)
			state.w5_re[n0][k0] = math.cos_f32(angle)
			state.w5_im[n0][k0] = math.sin_f32(angle)
		}
	}
	for index in 0 ..< 256 {
		value := index
		reversed := 0
		for _ in 0 ..< 8 {
			reversed = (reversed << 1) | (value & 1)
			value >>= 1
		}
		state.bitrev[index] = u16(reversed)
	}
	istft_reset(state)
}

// istft_reset clears the overlap and window-sum buffers and restores the head
// padding counter.
istft_reset :: proc(state: ^Istft) {
	state.overlap = {}
	state.window_sum = {}
	state.padding = ISTFT_TRIM
}

@(private = "file")
istft_normalize :: proc(state: ^Istft, index: int) -> f32 {
	if state.window_sum[index] > 1e-8 {
		return state.overlap[index] / state.window_sum[index]
	}
	return state.overlap[index]
}

// istft_fft runs the inverse real DFT: expands the packed polar frame into the
// full 1280-point conjugate-symmetric spectrum, performs five 256-point
// radix-2 inverse transforms and a radix-5 combine, and writes the real time
// samples scaled by 1/N into `state.time`.
@(private = "file")
istft_ifft :: proc(state: ^Istft, polar: []f32) {
	// Polar frame -> full spectrum. Positive bins hold exp(mag) * e^(i phase);
	// negative bins are their conjugates; the Nyquist bin is self-contained.
	for bin in 0 ..< ISTFT_BINS {
		mag := math.exp_f32(polar[bin])
		phase := polar[ISTFT_BINS + bin]
		re := mag * math.cos_f32(phase)
		im := mag * math.sin_f32(phase)
		state.spectrum_re[bin] = re
		state.spectrum_im[bin] = im
		if bin > 0 && bin < ISTFT_BINS - 1 {
			state.spectrum_re[ISTFT_N_FFT - bin] = re
			state.spectrum_im[ISTFT_N_FFT - bin] = -im
		}
	}

	// Gather the five decimated sequences in bit-reversed order, then run a
	// length-256 inverse FFT on each. Positive exponent only: the caller takes
	// the real part.
	for k0 in 0 ..< 5 {
		base := k0 * 256
		for k1 in 0 ..< 256 {
			src := 5 * k1 + k0
			dst := base + int(state.bitrev[k1])
			state.part_re[dst] = state.spectrum_re[src]
			state.part_im[dst] = state.spectrum_im[src]
		}
		length := 2
		for length <= 256 {
			half := length >> 1
			step := 256 / length
			for start in 0 ..< 256 {
				if start & (length - 1) != 0 {
					continue
				}
				for j in 0 ..< half {
					a := base + start + j
					b := a + half
					wr := state.w256_re[j * step]
					wi := state.w256_im[j * step]
					vr, vi := state.part_re[b], state.part_im[b]
					tr := vr * wr - vi * wi
					ti := vr * wi + vi * wr
					ur, ui := state.part_re[a], state.part_im[a]
					state.part_re[a] = ur + tr
					state.part_im[a] = ui + ti
					state.part_re[b] = ur - tr
					state.part_im[b] = ui - ti
				}
			}
			length <<= 1
		}
	}

	inv_n := f32(1.0 / f64(ISTFT_N_FFT))
	// Combine stage: multiply each decimated spectrum by W_1280^(n1*k0),
	// then evaluate the five-point inverse DFT across k0 for each n0.
	for n1 in 0 ..< 256 {
		t_re, t_im: [5]f32
		t_re[0] = state.part_re[n1]
		t_im[0] = state.part_im[n1]
		for k0 in 1 ..< 5 {
			idx := n1 * k0
			wr, wi := state.twiddle_re[idx], state.twiddle_im[idx]
			ar, ai := state.part_re[k0 * 256 + n1], state.part_im[k0 * 256 + n1]
			t_re[k0] = ar * wr - ai * wi
			t_im[k0] = ar * wi + ai * wr
		}
		for n0 in 0 ..< 5 {
			yr: f32
			for k0 in 0 ..< 5 {
				c := state.w5_re[n0][k0]
				s := state.w5_im[n0][k0]
				yr += t_re[k0] * c - t_im[k0] * s
			}
			state.time[n1 + 256 * n0] = yr * inv_n
		}
	}
}

// istft_process_polar_frame consumes one `2 * ISTFT_BINS` polar frame and
// writes up to `ISTFT_HOP` output samples to `out` (which must hold at least
// `ISTFT_HOP`). The first frames return fewer samples while the centered-STFT
// head padding is removed. Returns the sample count and whether the arguments
// were valid.
istft_process_polar_frame :: proc(state: ^Istft, polar: []f32, out: []f32) -> (written: int, ok: bool) {
	if !state.initialized || len(polar) != 2 * ISTFT_BINS || len(out) < ISTFT_HOP {
		return 0, false
	}
	istft_ifft(state, polar)

	// Hann-windowed overlap-add and window-sum accumulation, four samples at
	// a time.
	i := 0
	for ; i + 4 <= ISTFT_N_FFT; i += 4 {
		h := simd.from_slice(simd.f32x4, state.hann[i:])
		o := simd.from_slice(simd.f32x4, state.overlap[i:])
		w := simd.from_slice(simd.f32x4, state.window_sum[i:])
		s := simd.from_slice(simd.f32x4, state.time[i:])
		w = w + h * h
		o = o + s * h
		wo := simd.to_array(o)
		ww := simd.to_array(w)
		for k in 0 ..< 4 {
			state.overlap[i + k] = wo[k]
			state.window_sum[i + k] = ww[k]
		}
	}

	remove := min(state.padding, ISTFT_HOP)
	state.padding -= remove
	for index in remove ..< ISTFT_HOP {
		out[written] = istft_normalize(state, index)
		written += 1
	}

	copy(state.overlap[:], state.overlap[ISTFT_HOP:])
	for index in ISTFT_N_FFT - ISTFT_HOP ..< ISTFT_N_FFT {
		state.overlap[index] = 0
	}
	copy(state.window_sum[:], state.window_sum[ISTFT_HOP:])
	for index in ISTFT_N_FFT - ISTFT_HOP ..< ISTFT_N_FFT {
		state.window_sum[index] = 0
	}
	return written, true
}

// istft_flush drains the remaining overlap tail in chunks of at most
// `ISTFT_HOP` samples (so `out` must hold `ISTFT_N_FFT - ISTFT_HOP`).
istft_flush :: proc(state: ^Istft, out: []f32) -> (written: int, ok: bool) {
	tail := ISTFT_N_FFT - ISTFT_HOP
	if !state.initialized || len(out) < tail {
		return 0, false
	}
	remaining := tail
	for remaining > 0 {
		chunk := min(remaining, ISTFT_HOP)
		for index in 0 ..< chunk {
			out[written] = istft_normalize(state, index)
			written += 1
		}
		copy(state.overlap[:], state.overlap[chunk:])
		for index in ISTFT_N_FFT - chunk ..< ISTFT_N_FFT {
			state.overlap[index] = 0
		}
		copy(state.window_sum[:], state.window_sum[chunk:])
		for index in ISTFT_N_FFT - chunk ..< ISTFT_N_FFT {
			state.window_sum[index] = 0
		}
		remaining -= chunk
	}
	return written, true
}

// lfm3a_istft decodes `n_frames` frame-major polar frames (`2 * ISTFT_BINS`
// values each) to 24 kHz mono PCM, removing the centered-STFT head padding
// during frames and the `ISTFT_TRIM` tail after flush, as llama.cpp's
// `mtmd_gen_wav_lfm3a`. The returned `Pcm` owns its buffer under `allocator`.
lfm3a_istft :: proc(polar: []f32, allocator := context.allocator) -> (pcm: Pcm, ok: bool) {
	frame_values := 2 * ISTFT_BINS
	if len(polar) == 0 || len(polar) % frame_values != 0 {
		return {}, false
	}
	frames := len(polar) / frame_values
	max_samples := frames * ISTFT_HOP + (ISTFT_N_FFT - ISTFT_HOP)
	buf, err := make([]f32, max_samples, allocator)
	if err != nil {
		return {}, false
	}
	state: Istft
	istft_init(&state)
	total := 0
	frame_buf: [ISTFT_HOP]f32
	for frame in 0 ..< frames {
		count, processed := istft_process_polar_frame(&state,
			polar[frame * frame_values:][:frame_values], frame_buf[:])
		if !processed {
			delete(buf, allocator)
			return {}, false
		}
		copy(buf[total:], frame_buf[:count])
		total += count
	}
	flush_buf: [ISTFT_N_FFT - ISTFT_HOP]f32
	count, flushed := istft_flush(&state, flush_buf[:])
	if !flushed {
		delete(buf, allocator)
		return {}, false
	}
	copy(buf[total:], flush_buf[:count])
	total += count
	total -= min(total, ISTFT_TRIM)
	samples := buf[:total]
	return Pcm{samples = samples, sample_rate = AUDIO_OUT_SAMPLE_RATE, allocator = allocator}, true
}
